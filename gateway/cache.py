"""Semantic cache: embed the last user message, return a stored answer if cosine >= threshold.

Safety rails (the part interviewers care about):
  * namespace = hash(system prompt)  -> never serve across different instructions
  * numbers must match exactly       -> "2+2" must not hit "2+3" (embeddings blur digits)
  * lexical embedder: same words in the same order -> "enable X" must not hit "disable X", nor "A to B" hit "B to A"
  * skip when temperature is high    -> caller wants variety, not a replay
  * TTL + one global LRU bound       -> staleness and memory are capped, however many namespaces callers create
  * very long queries are not cached -> embedding them would stall the event loop
"""
from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

MAX_QUERY_CHARS = 20_000
_NUM = re.compile(r"\d+(?:\.\d+)?")
# Word = Latin/any-script letters+digits PLUS combining marks. Indic vowel signs (matras) and viramas are
# category Mn/Mc, which plain \w does NOT match, so they would split every word into fragments.
_TOK = re.compile(r"[\w\u0300-\u036f\u0900-\u0DFF\u0600-\u06FF\u200c\u200d]+")


def normalize(text: str) -> str:
    """NFC + casefold + native digits -> ASCII (Hindi/Marathi ०-९, Bengali ০-৯, Tamil ௦-௯ ... all become 0-9),
    so '२ + २' and '2 + 2' are the same question and the numeric guard compares real values."""
    t = unicodedata.normalize("NFC", text).casefold()
    return "".join(str(unicodedata.digit(ch)) if ch.isdigit() and unicodedata.decimal(ch, None) is not None else ch
                   for ch in t)


_EDGE_PUNCT = ".,?;:'\"()[]\u0964\u0965\u060c\u061f\u2018\u2019\u201c\u201d"


def word_sequence(text: str) -> tuple[str, ...]:
    """The words in order, ignoring case, spacing and surrounding punctuation. Symbols such as < > + # are kept."""
    return tuple(w for w in (t.strip(_EDGE_PUNCT) for t in normalize(text).split()) if w)


class Embedder(Protocol):
    def embed(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Offline, deterministic embedder (feature hashing of word uni/bi-grams + char 3-grams).
    Catches near-duplicates/rephrasings of surface form. Swap for a real embedding model
    (e.g. text-embedding-3-small) by implementing `embed` — the cache doesn't change."""

    lexical = True   # similarity is about surface form, not meaning, so the cache also requires the same word sequence

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _h(self, s: str) -> tuple[int, float]:
        d = hashlib.md5(s.encode()).digest()
        return int.from_bytes(d[:4], "little") % self.dim, 1.0 if d[4] & 1 else -1.0

    def embed(self, text: str) -> np.ndarray:
        words = _TOK.findall(normalize(text))
        feats = [f"w:{w}" for w in words] + [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        flat = " ".join(words)
        feats += [f"c:{flat[i:i+3]}" for i in range(len(flat) - 2)]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            i, sgn = self._h(f)
            v[i] += sgn
        n = np.linalg.norm(v)
        return v / n if n else v


@dataclass
class CacheEntry:
    vec: np.ndarray
    numbers: tuple[str, ...]
    value: dict
    expires: float
    words: tuple[str, ...] = ()


class SemanticCache:
    def __init__(self, embedder: Embedder | None = None, threshold: float = 0.90,
                 ttl_s: float = 3600, max_entries: int = 1000,
                 clock: Callable[[], float] = time.monotonic):
        self.embedder = embedder or HashingEmbedder()
        self.threshold, self.ttl_s, self.max_entries, self.clock = threshold, ttl_s, max_entries, clock
        self._ns: dict[str, OrderedDict[int, CacheEntry]] = {}
        self._lru: OrderedDict[int, str] = OrderedDict()   # entry id -> namespace, oldest first, across all buckets
        self._next_id = 0

    def _drop(self, namespace: str, key: int) -> None:
        bucket = self._ns[namespace]
        del bucket[key], self._lru[key]
        if not bucket:
            del self._ns[namespace]

    def _purge_expired(self) -> None:
        now = self.clock()
        for namespace, key in [(n, k) for n, b in self._ns.items() for k, e in b.items() if e.expires < now]:
            self._drop(namespace, key)

    @staticmethod
    def cacheable(temperature: float | None) -> bool:
        return temperature is None or temperature <= 0.3

    def _words(self, query: str) -> tuple[str, ...]:
        return word_sequence(query) if getattr(self.embedder, "lexical", False) else ()

    @staticmethod
    def _namespace(system: str) -> str:
        return hashlib.sha256(system.encode()).hexdigest()[:16]

    def lookup(self, system: str, query: str) -> tuple[dict | None, float]:
        """Returns (value|None, best_similarity)."""
        namespace = self._namespace(system)
        if len(query) > MAX_QUERY_CHARS or namespace not in self._ns:
            return None, 0.0
        now = self.clock()
        for k in [k for k, e in self._ns[namespace].items() if e.expires < now]:
            self._drop(namespace, k)
        bucket = self._ns.get(namespace)
        if not bucket:
            return None, 0.0
        q = self.embedder.embed(query)
        nums = tuple(_NUM.findall(normalize(query)))
        ids = [k for k, e in bucket.items() if e.numbers == nums]  # numeric guard
        words = self._words(query)
        ids = [k for k in ids if bucket[k].words == words]  # word-order guard
        if not ids:
            return None, 0.0
        sims = np.stack([bucket[k].vec for k in ids]) @ q
        j = int(np.argmax(sims))
        best = float(sims[j])
        if best >= self.threshold:
            self._lru.move_to_end(ids[j])  # LRU touch
            return bucket[ids[j]].value, best
        return None, best

    def store(self, system: str, query: str, value: dict) -> None:
        if len(query) > MAX_QUERY_CHARS:
            return
        self._purge_expired()
        namespace = self._namespace(system)
        vec, nums = self.embedder.embed(query), tuple(_NUM.findall(normalize(query)))
        # Same question stored again (e.g. two concurrent identical misses): REPLACE, don't pile up. Otherwise duplicates
        # eat capacity and lookup's argmax tie-break would keep serving the older, staler answer.
        words = self._words(query)
        for k in [k for k, e in self._ns.get(namespace, {}).items()
                  if e.numbers == nums and e.words == words and float(e.vec @ vec) >= 0.9999]:
            self._drop(namespace, k)
        self._next_id += 1
        entry = CacheEntry(vec, nums, value, self.clock() + self.ttl_s, words)
        self._ns.setdefault(namespace, OrderedDict())[self._next_id] = entry
        self._lru[self._next_id] = namespace
        while len(self._lru) > self.max_entries:
            oldest = next(iter(self._lru))
            self._drop(self._lru[oldest], oldest)

    def size(self) -> int:
        return sum(len(b) for b in self._ns.values())
