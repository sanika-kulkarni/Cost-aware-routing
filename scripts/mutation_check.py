"""Do the reliability tests actually catch the bugs they claim to?  python scripts/mutation_check.py
Re-introduces each fixed bug (one at a time, in place), runs the relevant tests, expects them to FAIL, then restores the file.
A mutant that SURVIVES means a test is not really guarding that behaviour. Exit code 1 if any mutant survives."""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REL = "tests/test_reliability_{}.py"
CACHE, BRK, RTR = REL.format("cache"), REL.format("breaker"), REL.format("router")

# (name, file, kind, a, b_or_n, tests)   kind "replace": a -> b ;  kind "delete": remove the n-th line containing a
MUTANTS = [
    ("cache ignores history/max_tokens/tier", "gateway/models.py", "replace",
     'return json.dumps({"h": history,', 'return "" if True else json.dumps({"h": history,', [CACHE]),
    ("unexpected exception -> 500, no failover", "gateway/router.py", "replace",
     "except Exception as e:      # noqa", "except ZeroDivisionError as e:      # noqa", [RTR]),
    ("breaker stale-probe guard removed", "gateway/breaker.py", "replace",
     "and now - self._half_opened_at >= self.recovery_s):", "and False):", [BRK, RTR]),
    ("429 does not release half-open probe", "gateway/router.py", "delete", "dep.breaker.release_probe()", 0, [RTR]),
    ("own 4xx does not release half-open probe", "gateway/router.py", "delete", "dep.breaker.release_probe()", 1, [RTR]),
    ("cache store does not replace duplicates", "gateway/cache.py", "replace",
     "float(e.vec @ vec) >= 0.9999]", "float(e.vec @ vec) >= 9.9]", [CACHE, RTR]),
    ("cache numeric guard removed", "gateway/cache.py", "replace",
     "if e.numbers == nums]  # numeric guard", "]  # numeric guard", [CACHE]),
    ("cache word-order guard removed", "gateway/cache.py", "replace",
     "if bucket[k].words == words]  # word-order guard", "]  # word-order guard", ["tests/test_security_high.py"]),
]


def mutate(src: str, kind: str, a: str, b) -> str | None:
    if kind == "replace":
        return src.replace(a, b) if src.count(a) == 1 else None
    lines = src.split("\n")
    hits = [i for i, l in enumerate(lines) if a in l]
    return "\n".join(lines[:hits[b]] + lines[hits[b] + 1:]) if len(hits) > b else None


def main() -> int:
    survived = 0
    for name, f, kind, a, b, tests in MUTANTS:
        path = ROOT / f
        orig = path.read_text(encoding="utf-8")
        mutated = mutate(orig, kind, a, b)
        if mutated is None:
            print(f"BROKEN   {name}: mutation target not found (source changed? update this script)")
            survived += 1
            continue
        path.write_text(mutated, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
                               cwd=ROOT, capture_output=True, text=True, timeout=300)
            ok = r.returncode != 0
        except subprocess.TimeoutExpired:
            ok = True                                    # a hang is also a detection
        finally:
            path.write_text(orig, encoding="utf-8")
        survived += not ok
        print(("CAUGHT   " if ok else "SURVIVED ") + name, flush=True)
    print(f"\n{len(MUTANTS) - survived}/{len(MUTANTS)} mutants caught")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
