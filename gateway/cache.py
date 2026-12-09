"""Semantic cache: embed the last user message, return a stored answer if cosine >= threshold.

Safety rails (the part interviewers care about):
  * namespace = hash(system prompt)  -> never serve across different instructions
  * numbers must match exactly       -> "2+2" must not hit "2+3" (embeddings blur digits)
  * skip when temperature is high    -> caller wants variety, not a replay
  * TTL + LRU bound                  -> staleness and memory are capped
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

_NUM = re.compile(r"\d+(?:\.\d+)?")
_TOK = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Offline, deterministic embedder (feature hashing of word uni/bi-grams + char 3-grams).
    Catches near-duplicates/rephrasings of surface form. Swap for a real embedding model
    (e.g. text-embedding-3-small) by implementing `embed` — the cache doesn't change."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _h(self, s: str) -> tuple[int, float]:
        d = hashlib.md5(s.encode()).digest()
        return int.from_bytes(d[:4], "little") % self.dim, 1.0 if d[4] & 1 else -1.0

    def embed(self, text: str) -> np.ndarray:
        t = text.lower()
        words = _TOK.findall(t)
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


class SemanticCache:
    def __init__(self, embedder: Embedder | None = None, threshold: float = 0.90,
                 ttl_s: float = 3600, max_entries: int = 1000,
                 clock: Callable[[], float] = time.monotonic):
        self.embedder = embedder or HashingEmbedder()
        self.threshold, self.ttl_s, self.max_entries, self.clock = threshold, ttl_s, max_entries, clock
        self._ns: dict[str, OrderedDict[int, CacheEntry]] = {}
        self._next_id = 0

    @staticmethod
    def cacheable(temperature: float | None) -> bool:
        return temperature is None or temperature <= 0.3

    @staticmethod
    def _namespace(system: str) -> str:
        return hashlib.sha256(system.encode()).hexdigest()[:16]

    def lookup(self, system: str, query: str) -> tuple[dict | None, float]:
        """Returns (value|None, best_similarity)."""
        bucket = self._ns.get(self._namespace(system))
        if not bucket:
            return None, 0.0
        now = self.clock()
        for k in [k for k, e in bucket.items() if e.expires < now]:
            del bucket[k]
        if not bucket:
            return None, 0.0
        q = self.embedder.embed(query)
        nums = tuple(_NUM.findall(query))
        ids = [k for k, e in bucket.items() if e.numbers == nums]  # numeric guard
        if not ids:
            return None, 0.0
        sims = np.stack([bucket[k].vec for k in ids]) @ q
        j = int(np.argmax(sims))
        best = float(sims[j])
        if best >= self.threshold:
            bucket.move_to_end(ids[j])  # LRU touch
            return bucket[ids[j]].value, best
        return None, best

    def store(self, system: str, query: str, value: dict) -> None:
        bucket = self._ns.setdefault(self._namespace(system), OrderedDict())
        self._next_id += 1
        bucket[self._next_id] = CacheEntry(self.embedder.embed(query), tuple(_NUM.findall(query)),
                                           value, self.clock() + self.ttl_s)
        while len(bucket) > self.max_entries:
            bucket.popitem(last=False)

    def size(self) -> int:
        return sum(len(b) for b in self._ns.values())
