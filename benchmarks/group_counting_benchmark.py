"""Number of conjugacy classes k(G) of class-2 groups, three ways.

For the clique and matching forms of CutRankGroups (k = 1, r = 1, d = 1, so
G is an extraspecial-like p-group of order p^(n+1)) and growing n:

  1. the run-counting DP of `autstr.group_counting` (conjugacy_class_count):
     linear in the advice for fixed p, d, r;
  2. the standard class-2 algorithm: h -> [g,h] is a homomorphism into G' that
     depends only on gZ, so |C(g)| = |G| / |[g,G]| and
     k(G) = sum over g of 1/|[g,G]| (Burnside); |[g,G]| comes from the Smith
     normal form of the commutator map at g (`chain_ring.smith_normal_form`).
     The sum over g in G is taken over the quotient coordinates a in R^n (the
     centre coordinates only contribute the factor q^k): p^n Smith forms;
  3. brute force over all pairs (small n only): count the commuting pairs and
     divide by |G|.

All methods are checked to agree. Optionally (not in CI) if a `gap`
executable is on the PATH, GAP's NrConjugacyClasses of the same group as a pc
group is timed too (the general-purpose polycyclic method).

    python benchmarks/group_counting_benchmark.py            # light
    python benchmarks/group_counting_benchmark.py --profile heavy
"""
import argparse
import itertools as it
import shutil
import subprocess
import time
from fractions import Fraction

import numpy as np

from autstr.chain_ring import smith_normal_form
from autstr.cocycle_groups import CocycleRankWidthGroups, CocycleSites
from autstr.group_counting import GroupCounter
from autstr.groups import CutRankGroups
from autstr.sparse_tree_automata import Tree

PROFILES = {'light': dict(max_n=6, brute_max_n=4, p=3, running_ps=(2,)),
            'heavy': dict(max_n=10, brute_max_n=4, p=3, running_ps=(2, 3))}


def timed(fn):
    t0 = time.time()
    value = fn()
    return value, time.time() - t0


def commutator_matrix(form, n, a, p, d):
    """C[i, l] with [g,h]_l = sum_i b_i C[i, l] for g = (., a), h = (., b),
    [g,h] = g^-1 h^-1 g h = sum over (j,i) of label (a_j b_i - a_i b_j)."""
    k = len(next(iter(form.values()))) if form else 1
    q = p ** d
    C = np.zeros((n, k), dtype=np.int64)
    for (j, i), label in form.items():
        for l in range(k):
            C[i - 1, l] += label[l] * a[j - 1]
            C[j - 1, l] -= label[l] * a[i - 1]
    return C % q


def class2_algorithm(c, n, form):
    """k(G) = sum_g 1/|[g,G]|, |[g,G]| = prod p^(d - e) over the invariant
    factors e of the commutator map at g; the sum over the b coordinates of
    g contributes the factor q^k."""
    total = Fraction(0)
    for a in it.product(range(c.q), repeat=n):
        exps, _ = smith_normal_form(commutator_matrix(form, n, a, c.p, c.d),
                                    c.p, c.d)
        image = 1
        for e in exps:
            image *= c.p ** (c.d - e)
        total += Fraction(1, image)
    return int(total * c.q ** c.k)


def brute_force(c, n, form):
    elems = [(b, a) for b in it.product(range(c.q), repeat=c.k)
             for a in it.product(range(c.q), repeat=n)]
    pairs = sum(c.multiply(n, form, g, h) == c.multiply(n, form, h, g)
                for g in elems for h in elems)
    return pairs // len(elems)


def gap_classes(p, n, form):
    """NrConjugacyClasses of the extraspecial-like group as a pc group, or
    None without a `gap` executable. Generators a1..an, central z of order
    p; [a_j, a_i] = z^label (GAP's commutator convention: [x,y] = x^-1 y^-1 x y).
    """
    exe = shutil.which('gap')
    if exe is None:
        return None
    rels = [f"a{i}^{p}" for i in range(1, n + 1)] + [f"z^{p}"]
    rels += [f"Comm(z,a{i})" for i in range(1, n + 1)]
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            label = form.get((j, i), (0,))[0] % p
            rels.append(f"Comm(a{j},a{i})*z^{-label % p}")
    gens = ", ".join(f'"a{i}"' for i in range(1, n + 1)) + ', "z"'
    names = "; ".join(f"a{i}:=F.{i}" for i in range(1, n + 1)) + f"; z:=F.{n + 1}"
    prog = (f"F:=FreeGroup({gens}); {names}; "
            f"G:=F/[{', '.join(rels)}]; P:=Image(IsomorphismPcGroup(G)); "
            "Print(NrConjugacyClasses(P), \"\\n\"); QUIT;")
    out = subprocess.run([exe, '-q', '-b'], input=prog, capture_output=True,
                         text=True, timeout=600).stdout.split()
    return int(out[-1])


def running_example(p):
    """The paper's running example (d = 1, k(G) = 2p^3 - p, |G| = p^5) on
    `CocycleRankWidthGroups`: counter, advice and the multiplication."""
    shape = Tree('z', Tree('x', Tree('z', Tree('x'), None), Tree('x')), None)
    T = {(3, 1, 2): 1, (3, 1, 5): 1, (4, 1, 2): 1, (4, 3, 2): 1}
    sites = CocycleSites(p, shape)
    crw = CocycleRankWidthGroups(p)
    return (GroupCounter(crw, sites), crw.advice(sites, T),
            lambda g, h: sites.multiply(T, g, h), len(sites.Z), len(sites.X))


def running_class2(p, mul, nz, nx):
    """The class-2 algorithm on the running example: for g = (0, a), the map
    h -> [g,h] = (hg)^-1 (gh) is linear; its matrix is read off from the
    multiplication on unit vectors (the central part gh vs. hg), and
    k = p^|Z| * sum over a of 1/|[g,G]|."""
    total = Fraction(0)
    for a in it.product(range(p), repeat=nx):
        g = ((0,) * nz, a)
        rows = []
        for i in range(nx):
            h = ((0,) * nz, tuple(int(j == i) for j in range(nx)))
            gh, hg = mul(g, h), mul(h, g)
            assert gh[1] == hg[1]
            rows.append([(u - v) % p for u, v in zip(gh[0], hg[0])])
        exps, _ = smith_normal_form(np.array(rows, dtype=np.int64), p, 1)
        total += Fraction(1, p ** sum(1 - e for e in exps))
    return int(total * p ** nz)


def running_brute(p, mul, nz, nx):
    elems = [(b, a) for b in it.product(range(p), repeat=nz)
             for a in it.product(range(p), repeat=nx)]
    pairs = sum(mul(g, h) == mul(h, g) for g in elems for h in elems)
    return pairs // len(elems)


def bench_running_example(ps):
    """Honest comparison: on this member the DP pays a large constant (the
    cocycle advice has long instruction stretches and p^21 register states);
    it wins only where |G|^2 enumeration is out of reach."""
    print("\n== running example of the paper (CocycleRankWidthGroups, "
          "k = 2p^3 - p) ==")
    print(f"{'p':>3} {'|G|':>6} {'k(G)':>6} {'DP(s)':>9} {'class2(s)':>10} "
          f"{'brute(s)':>10}")
    for p in ps:
        G, advice, mul, nz, nx = running_example(p)
        k, t_dp = timed(lambda: G.conjugacy_class_count(advice))
        k2, t_c2 = timed(lambda: running_class2(p, mul, nz, nx))
        k3, t_b = timed(lambda: running_brute(p, mul, nz, nx))
        assert k == k2 == k3 == 2 * p ** 3 - p, (p, k, k2, k3)
        print(f"{p:>3} {p ** (nz + nx):>6} {k:>6} {t_dp:>9.3f} {t_c2:>10.3f} "
              f"{t_b:>10.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument('--profile', choices=sorted(PROFILES), default='light')
    ap.add_argument('--max-n', type=int, help="largest n (overrides profile)")
    ap.add_argument('--brute-max-n', type=int,
                    help="largest n for the brute force (overrides profile)")
    ap.add_argument('--p', type=int, help="the prime (overrides profile)")
    ap.add_argument('--running-ps', type=int, nargs='*',
                    help="primes for the running example, none to skip it "
                         "(overrides profile; p = 3 takes about 150 s)")
    args = ap.parse_args()
    prof = dict(PROFILES[args.profile])
    for key in ('max_n', 'brute_max_n', 'p', 'running_ps'):
        if getattr(args, key) is not None:
            prof[key] = getattr(args, key)
    print(f"[profile: {args.profile}] {prof}")
    c = CutRankGroups(prof['p'])
    G = GroupCounter(c)
    for name in ('clique', 'matching'):
        print(f"\n== {name} form, p={c.p} ==")
        print(f"{'n':>3} {'|advice|':>9} {'|G|':>10} {'k(G)':>9} "
              f"{'DP(s)':>9} {'class2(s)':>10} {'brute(s)':>10} {'gap(s)':>8}")
        for n in range(2, prof['max_n'] + 1, 2):
            form = getattr(c, f'{name}_form')(n)
            advice = c.advice(n, form)
            k, t_dp = timed(lambda: G.conjugacy_class_count(advice))
            k2, t_c2 = timed(lambda: class2_algorithm(c, n, form))
            assert k == k2, (name, n, k, k2)
            brute = gapk = None
            t_b = t_g = float('nan')
            if n <= prof['brute_max_n']:
                brute, t_b = timed(lambda: brute_force(c, n, form))
                assert brute == k, (name, n, k, brute)
            gapk, t_g = timed(lambda: gap_classes(c.p, n, form))
            if gapk is not None:
                assert gapk == k, (name, n, k, gapk)
            print(f"{n:>3} {len(advice):>9} {c.p ** (n + 1):>10} {k:>9} "
                  f"{t_dp:>9.3f} {t_c2:>10.3f} {t_b:>10.3f} "
                  f"{t_g if gapk is not None else float('nan'):>8.3f}")
    if prof['running_ps']:
        bench_running_example(prof['running_ps'])
    print("\nall methods agree" + ("" if shutil.which('gap')
                                   else " (gap not on PATH: not timed)"))


if __name__ == '__main__':
    main()
