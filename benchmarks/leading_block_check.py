"""Model checking sentences with a leading quantifier block.

`check` replaces a leading block of same-kind quantifiers by one emptiness
test of the matrix's automaton (see `autstr.utils.logic.leading_block_query`).
This script times that against the unoptimized route -- building the automaton
of the whole sentence, with one projection per quantifier -- on the word
engine (Buechi arithmetic on Z) and the tree engine (Skolem arithmetic), and
checks that both answer identically.

    python benchmarks/leading_block_check.py [--profile light|heavy]
"""
import argparse
import time

from nltk.sem import logic

from autstr.arithmetic import BuechiArithmeticZ
from autstr.tree_arithmetic import SkolemArithmetic

WORD = [
    'exists x.(exists y.(exists z.(A(x,y,z) & Lt(x,y) & Lt(y,z))))',
    'exists x.(exists y.(exists z.(A(x,y,z) & Lt(y,x) & Lt(z,y))))',
    'all x.(all y.(Lt(x,y) | Lt(y,x) | Eq(x,y)))',
    'all x.(all y.(all z.(-A(x,y,z) | A(y,x,z))))',
]
WORD_HEAVY = [
    'all x.(all y.(all z.((-A(x,y,z) | -Lt(x,y)) | Lt(x,z) | Eq(y,z))))',
]
TREE = [
    'exists x.(exists y.(exists z.(M(x,y,z) & -E(x,z) & -E(y,z))))',
    'all x.(all y.(all z.(-M(x,y,z) | M(y,x,z))))',
]


def _reference(pres, text):
    phi = logic.Expression.fromstring(text).simplify()
    pres._materialize_for(phi)
    return not pres._build_automaton(phi).is_empty()


def _best(fn, reps):
    best, value = float('inf'), None
    for _ in range(reps):
        start = time.perf_counter()
        value = fn()
        best = min(best, time.perf_counter() - start)
    return best, value


def _run(label, pres, sentences, reps):
    print(f"\n== {label} ==")
    print(f"{'sentence':<72} {'before(s)':>10} {'after(s)':>10}  answer")
    for text in sentences:
        before, ref = _best(lambda: _reference(pres, text), reps)
        after, new = _best(lambda: pres.check(text), reps)
        assert ref == new, f"answers differ on {text}"
        print(f"{text[:70]:<72} {before:>10.4f} {after:>10.4f}  {new}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', choices=('light', 'heavy'), default='light')
    ap.add_argument('--reps', type=int)
    args = ap.parse_args()
    reps = args.reps or (3 if args.profile == 'light' else 5)
    print(f"[profile: {args.profile}] reps={reps}")
    word = WORD + (WORD_HEAVY if args.profile == 'heavy' else [])
    _run('word engine: Buechi arithmetic on Z', BuechiArithmeticZ(), word, reps)
    _run('tree engine: Skolem arithmetic', SkolemArithmetic(max_states=500_000),
         TREE, reps)


if __name__ == '__main__':
    main()
