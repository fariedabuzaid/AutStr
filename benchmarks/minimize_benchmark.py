"""Worklist (Hopcroft) vs. Moore minimization of `SparseDFA`.

Times `SparseDFA.minimize` (worklist refinement) against `_minimize_moore` on

* chains / counters with 10^2 ... 10^max_exp states (`length_automaton`-like
  and a redundant mod-4 counter), where Moore needs one round per state, and
* the automata `minimize` receives while compiling the even-order query of
  the finite abelian groups (`abelian_group_benchmark.py`).

Reports wall time and the number of `NodeStore.apply1` calls (the unit of
work of both algorithms); the results are checked to be identical.
"""
import time

import numpy as np

import _bench_common as bench
from autstr.sparse_automata import SparseDFA, STORE
from autstr.utils.automata_tools import length_automaton

EVEN_ORDER = ('exists x.((not A(x,x,x)) and '
              '(exists z.(A(x,x,z) and A(z,z,z))))')


class _CountApply1:
    def __enter__(self):
        self.calls = 0
        self._orig = STORE.apply1

        def counted(f, fn, cache):
            self.calls += 1
            return self._orig(f, fn, cache)
        STORE.apply1 = counted
        return self

    def __exit__(self, *exc):
        del STORE.apply1                      # drop the instance override


def _measure(dfa, method, reps):
    best, calls, out = float("inf"), 0, None
    for _ in range(reps):
        with _CountApply1() as counter:
            t0 = time.perf_counter()
            out = getattr(dfa, method)()
            best = min(best, time.perf_counter() - t0)
            calls = counter.calls
    return best, calls, out


def compare(name, dfa, reps):
    t_new, c_new, new = _measure(dfa, "minimize", reps)
    t_old, c_old, old = _measure(dfa, "_minimize_moore", reps)
    same = (new.num_states == old.num_states
            and new.start_state == old.start_state
            and (new.nodes == old.nodes).all()
            and (new.is_accepting == old.is_accepting).all())
    assert same, f"{name}: results differ"
    print(f"  {name:<28} {dfa.num_states:>7} -> {new.num_states:<7} "
          f"worklist {t_new*1e3:9.1f} ms {c_new:>8} apply1 | "
          f"moore {t_old*1e3:9.1f} ms {c_old:>8} apply1")


def counter(n, mod):
    """n-state cycle accepting at multiples of `mod` (minimal size `mod`)."""
    return SparseDFA(n, [(q + 1) % n for q in range(n)],
                     is_accepting=[q % mod == 0 for q in range(n)],
                     start_state=0, symbol_arity=1, base_alphabet={0})


def recorded_automata():
    from autstr.groups import FiniteAbelianGroups
    seen = []
    original = SparseDFA.minimize

    def recording(self):
        seen.append(self)
        return original(self)
    SparseDFA.minimize = recording
    try:
        FiniteAbelianGroups().cls.evaluate(EVEN_ORDER)
    finally:
        SparseDFA.minimize = original
    return seen


def main():
    ap = bench.parser(__doc__)
    args = ap.parse_args()
    cfg = bench.settings(args)
    reps = max(1, min(cfg["reps"], 3))
    # Moore on 10^4 states takes ~90 s, so the light profile stops at 10^3;
    # the shared max_exp default is meant for other benchmarks, so only an
    # explicit --max-exp overrides this benchmark's own bound.
    max_exp = args.max_exp if args.max_exp is not None else \
        (4 if cfg["heavy"] else 3)
    print(f"chains and counters (10^2 .. 10^{max_exp} states)")
    for e in range(2, max_exp + 1):
        n = 10 ** e
        compare(f"length_automaton({n})", length_automaton(n, {0, 1}), reps)
        compare(f"counter mod 4, n={n}", counter(n, 4), reps)
    print("automata recorded in the abelian even-order compile")
    recorded = recorded_automata()
    recorded.sort(key=lambda d: -d.num_states)
    tot_new = tot_old = 0.0
    for d in recorded:
        t_new, _, _ = _measure(d, "minimize", 1)
        t_old, _, _ = _measure(d, "_minimize_moore", 1)
        tot_new += t_new
        tot_old += t_old
    print(f"  {len(recorded)} calls, total worklist {tot_new*1e3:.1f} ms, "
          f"moore {tot_old*1e3:.1f} ms")
    for d in recorded[:3]:
        compare("largest recorded", d, reps)


if __name__ == "__main__":
    main()
