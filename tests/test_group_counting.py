"""Counting toolkit for finite class-2 groups (autstr.group_counting).

References, all independent of the DP: brute force over the elements with the
classes' `multiply` (conjugacy classes by orbits, centralizers, centre, orders
by repeated multiplication, equations by enumerating tuples), the closed
formulas for the extraspecial groups (k = p^(2m) + p - 1,
|C(g)| = p^(2m+1) for central g and p^(2m) otherwise) and group identities.
"""
import itertools as it
from fractions import Fraction

import pytest

from autstr.cocycle_groups import CocycleRankWidthGroups, CocycleSites
from autstr.group_counting import GroupCounter, translate_equations
from autstr.groups import CutRankGroups
from autstr.sparse_tree_automata import Tree
from autstr.tree_groups import CutRankTreeGroups


# ------------------------------------------------------------ brute force

class Brute:
    """The finite group given by its elements and a multiplication."""

    def __init__(self, elems, mul):
        self.elems, self.mul = list(elems), mul
        self.e = next(g for g in self.elems
                      if all(mul(g, h) == h for h in self.elems[:6]))
        assert all(mul(self.e, h) == h for h in self.elems)
        self.inv = {g: next(h for h in self.elems if mul(g, h) == self.e)
                    for g in self.elems}

    def centralizer(self, g):
        return sum(self.mul(g, h) == self.mul(h, g) for h in self.elems)

    def classes(self):
        seen, out = set(), []
        for g in self.elems:
            if g in seen:
                continue
            cl = {self.mul(self.mul(self.inv[h], g), h) for h in self.elems}
            seen |= cl
            out.append(cl)
        return out

    def center(self):
        return sum(self.centralizer(g) == len(self.elems) for g in self.elems)

    def power(self, g, k):
        if k < 0:
            g, k = self.inv[g], -k
        r = self.e
        for _ in range(k):
            r = self.mul(r, g)
        return r

    def order(self, g):
        r, n = g, 1
        while r != self.e:
            r, n = self.mul(r, g), n + 1
        return n

    def order_statistics(self):
        out = {}
        for g in self.elems:
            out[self.order(g)] = out.get(self.order(g), 0) + 1
        return out

    def comm(self, a, b):                      # a^-1 b^-1 a b
        m = self.mul
        return m(m(m(self.inv[a], self.inv[b]), a), b)


def cutrank_elements(c, n):
    return [(b, a) for b in it.product(range(c.q), repeat=c.k)
            for a in it.product(range(c.q), repeat=n)]


def word_member(c, n, form):
    return (GroupCounter(c), c.advice(n, form),
            Brute(cutrank_elements(c, n), lambda g, h: c.multiply(n, form, g, h)))


def tree_member(c, n, form):
    shape = c.balanced(n)
    return (GroupCounter(c), c.advice(shape, form),
            Brute(cutrank_elements(c, n), lambda g, h: c.multiply(n, form, g, h)))


def cocycle_member():
    crw = CocycleRankWidthGroups(2)
    shape = Tree('x', Tree('x'), Tree('x', Tree('z'), None))
    sites = CocycleSites(2, shape)
    T = {(3, 1, 2): 1, (4, 1, 2): 1}
    elems = [(b, a) for b in it.product(range(2), repeat=len(sites.Z))
             for a in it.product(range(2), repeat=len(sites.X))]
    return (GroupCounter(crw, sites), crw.advice(sites, T),
            Brute(elems, lambda g, h: sites.multiply(T, g, h)))


def members():
    """(id, counter, advice, brute) for small members of every class."""
    out = []
    c = CutRankGroups(2)
    out.append(('word-clique3', *word_member(c, 3, c.clique_form(3))))
    out.append(('word-matching4', *word_member(c, 4, c.matching_form(4))))
    c3 = CutRankGroups(3)
    out.append(('word-p3-clique2', *word_member(c3, 2, c3.clique_form(2))))
    t = CutRankTreeGroups(2)
    out.append(('tree-clique4', *tree_member(t, 4, t.clique_form(4))))
    return out


MEMBERS = members()
IDS = [m[0] for m in MEMBERS]
COCYCLE = [('cocycle', *cocycle_member())]


# ------------------------------------------------------ brute-force checks

class _Checks:
    def test_order_classes_probability(self, name, G, advice, B):
        n = len(B.elems)
        assert G.group_order(advice) == n
        k = len(B.classes())
        assert G.conjugacy_class_count(advice) == k
        assert G.commuting_probability(advice) == Fraction(k, n)
        # Burnside: sum of centralizer sizes = k |G|
        assert sum(B.centralizer(g) for g in B.elems) == k * n

    def test_centralizers_classes_centre(self, name, G, advice, B):
        n = len(B.elems)
        for g in B.elems:
            c = B.centralizer(g)
            assert G.centralizer_size(g, advice) == c
            assert G.conjugacy_class_size(g, advice) == n // c
        assert G.center_size(advice) == B.center()
        assert G.identity(advice) == B.e

    def test_order_statistics(self, name, G, advice, B):
        stats = G.order_statistics(advice)
        assert stats == B.order_statistics()
        assert sum(stats.values()) == len(B.elems)
        assert G.exponent(advice) == max(B.order_statistics())

    def test_equation_systems(self, name, G, advice, B):
        E, m = B.elems, B.mul
        # fixed argument of a counted equation: the first non-identity element
        g = next(h for h in E if h != B.e)
        cases = [
            (["x*y = y*x"], {},
             sum(m(x, y) == m(y, x) for x, y in it.product(E, E))),
            (["[x,y] = z"], {},
             len(E) ** 2),
            (["[x,y] = 1"], {},
             sum(B.comm(x, y) == B.e for x, y in it.product(E, E))),
            (["x*y = y*x"], {'x': g},
             sum(m(g, y) == m(y, g) for y in E)),
            (["x^2 = y", "y*x = x*y"], {},
             len(E)),
            (["x^-1*y*x = y^-1"], {},
             sum(m(m(B.inv[x], y), x) == B.inv[y]
                 for x, y in it.product(E, E))),
            (["[x,y] = x^2"], {},
             sum(B.comm(x, y) == B.power(x, 2) for x, y in it.product(E, E))),
        ]
        if name == 'cocycle':
            # the instruction stretches of the cocycle advice are long: keep
            # to the systems with at most two open variables
            cases = [cases[3], (["x^2 = 1"], {},
                                sum(B.power(x, 2) == B.e for x in E)),
                     (["[x,y] = 1"], {'x': g},
                      sum(B.comm(g, y) == B.e for y in E))]
        elif name in ('word-p3-clique2', 'tree-clique4'):
            # |digits|^variables grows fast (the tree member's two last
            # systems take 2 s each; the word members cover them)
            cases = cases[:5]
        for eqs, fixed, expected in cases:
            assert G.count_equation_solutions(eqs, advice, **fixed) == expected, \
                (eqs, fixed)

    def test_commutator_convention_against_multiply(self, name, G, advice, B):
        """[x,y] = z holds exactly for z = x^-1 y^-1 x y (a^-1 b^-1 a b)."""
        pairs = list(it.product(B.elems, repeat=2))
        for x, y in pairs[:6 if name == 'cocycle' else 40]:
            z = B.comm(x, y)
            assert G.count_equation_solutions("[x,y] = z", advice,
                                              x=x, y=y, z=z) == 1
            wrong = next(h for h in B.elems if h != z)
            assert G.count_equation_solutions("[x,y] = z", advice,
                                              x=x, y=y, z=wrong) == 0


@pytest.mark.parametrize('name,G,advice,B', MEMBERS, ids=IDS)
class TestAgainstBruteForce(_Checks):
    pass


@pytest.mark.parametrize('name,G,advice,B', COCYCLE, ids=['cocycle'])
class TestCocycleMember(_Checks):
    """The cocycle class's advice has long instruction stretches, so each
    DP takes seconds: the full battery is in the SLOW set (conftest.py)."""


class TestRunningExample:
    """The running example of the paper (d = 1): x-sites 1, 3, 4, z-sites 2,
    5, [x3,x1] = z2 z5, [x4,x1] = z2, [x4,x3] = z2, |G| = p^5 and
    k(G) = 2p^3 - p. Only p = 2 is tested: for p = 3 (243 elements, brute
    force under a second) the DP takes about 150 s, far beyond the test tier
    (see the benchmark)."""

    @staticmethod
    def member(p=2):
        shape = Tree('z', Tree('x', Tree('z', Tree('x'), None), Tree('x')),
                     None)
        T = {(3, 1, 2): 1, (3, 1, 5): 1, (4, 1, 2): 1, (4, 3, 2): 1}
        sites = CocycleSites(p, shape)
        assert (sites.X, sites.Z) == ([1, 3, 4], [2, 5])
        crw = CocycleRankWidthGroups(p)
        elems = [(b, a) for b in it.product(range(p), repeat=2)
                 for a in it.product(range(p), repeat=3)]
        return (GroupCounter(crw, sites), crw.advice(sites, T),
                Brute(elems, lambda g, h: sites.multiply(T, g, h)))

    def test_classes_centre_centralizers(self):
        G, advice, B = self.member()
        assert G.group_order(advice) == len(B.elems) == 2 ** 5
        k = len(B.classes())
        assert k == 14 == 2 * 2 ** 3 - 2
        assert G.conjugacy_class_count(advice) == k
        assert G.center_size(advice) == B.center() == 2 ** 2
        for g in B.elems[::5]:
            assert G.centralizer_size(g, advice) == B.centralizer(g)

    def test_dead_states_are_merged(self):
        """Counting states that can no longer accept one by one made the
        per-node state sets (and the time) 20 times larger at p = 2."""
        G, advice, B = self.member()
        sols = G.klass.evaluate_implicit('M(x,y,z) and M(y,x,z)', G.sites,
                                         advice)
        sizes = [len(t) for t in sols._base._tables.values()]
        assert sols.count() == 14 * 32
        assert max(sizes) < 1000                  # 6043 without the merge


class TestProductDeadStates:
    """`ta_product` collapses states with an absorbing rejecting component;
    the counts must equal those of the same automata without the hint."""

    @staticmethod
    def count_on_shape(accept, hint):
        from autstr.implicit import TreeSolutionSet, ta_product
        shape = Tree('r', Tree('r', Tree('r'), None), Tree('r'))
        a = TestProductDeadStates.atom_for('u', 'b', hint)
        b = TestProductDeadStates.atom_for('v', 'a', hint)
        prod = ta_product(a, b, accept)
        sols = TreeSolutionSet(prod, {'w': shape}, ['u', 'v'],
                               lambda v: 'ab')
        return sols.count()

    @staticmethod
    def atom_for(tape, bad, hint):
        from autstr.implicit import ImplicitTA

        def step(sym, l, r):
            if 'x' in (l, r) or sym[tape] == bad:
                return 'x'
            return 'o'
        return ImplicitTA([tape, 'w'], step, lambda s: s == 'o', memo_size=0,
                          dead=(lambda s: s == 'x') if hint else None)

    @pytest.mark.parametrize('accept', [
        lambda x, y: x and y, lambda x, y: x or y,
        lambda x, y: x == y, lambda x, y: (not x) or y,
        lambda x, y: x != y])
    def test_same_counts(self, accept):
        assert self.count_on_shape(accept, True) == \
            self.count_on_shape(accept, False)


class TestCocycleFast:
    def test_counts(self):
        (name, G, advice, B), = COCYCLE
        assert G.group_order(advice) == len(B.elems)
        g = B.elems[3]
        assert G.centralizer_size(g, advice) == B.centralizer(g)
        assert G.count_equation_solutions("x*y = y*x", advice, x=g) == \
            B.centralizer(g)
        assert G.identity(advice) == B.e


class TestReviewRegressions:
    def test_counts_beyond_sys_maxsize(self):
        """`len` is limited to sys.maxsize; the counts are not."""
        c = CutRankGroups(3)
        n = 40                                    # |G| = 3^41 > 2^63
        advice, G = c.advice(n, c.clique_form(n)), GroupCounter(c)
        pairs = c.evaluate_implicit('M(x,y,z) and M(y,x,z)', advice)
        with pytest.raises(OverflowError):        # why `count` exists
            len(pairs)
        assert pairs.count() == (3 ** n + 2) * 3 ** (n + 1)
        assert G.group_order(advice) == 3 ** (n + 1)
        assert G.conjugacy_class_count(advice) == 3 ** n + 2
        assert G.commuting_probability(advice) == \
            Fraction(3 ** n + 2, 3 ** (n + 1))

    def test_tree_counts_beyond_sys_maxsize(self):
        c = CutRankTreeGroups(2)
        n = 64                                    # |G| = 2^65
        advice = c.advice(c.balanced(n), c.clique_form(n))
        assert GroupCounter(c).group_order(advice) == 2 ** (n + 1)

    def test_identity_of_a_deep_advice_tree(self):
        """No recursion over the advice: a layout deeper than the recursion
        limit works (the limit is lowered instead of building a huge one)."""
        import inspect
        import sys
        c = CutRankTreeGroups(2)
        shape = Tree('x')
        for _ in range(119):
            shape = Tree('x', shape, None)        # a chain of 120 sites
        advice, G = c.advice(shape, {}), GroupCounter(c)
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack(0)) + 80)
        try:
            sols = c.evaluate_implicit('M(u,u,u)', advice)
            with pytest.raises(RecursionError):   # the scenario is deep enough
                next(iter(sols))
            assert G.identity(advice) == ((0,), (0,) * 120)
            assert G.group_order(advice) == 2 ** 121
            assert G.count_equation_solutions("x^2 = 1", advice) == 2 ** 121
            assert G.order_statistics(advice) == {1: 1, 2: 2 ** 121 - 1}
        finally:
            sys.setrecursionlimit(old)

    def test_identity_of_a_long_word_advice(self):
        import inspect
        import sys
        c = CutRankGroups(3)
        advice, G = c.advice(80, c.clique_form(80)), GroupCounter(c)
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack(0)) + 45)
        try:
            with pytest.raises(RecursionError):   # the scenario is deep enough
                next(iter(c.evaluate_implicit('M(u,u,u)', advice)))
            assert G.identity(advice) == ((0,), (0,) * 80)
        finally:
            sys.setrecursionlimit(old)


# --------------------------------------------------- closed formulas

class TestClosedFormulas:
    @pytest.mark.parametrize('p,n', [(3, 2), (3, 4), (5, 2), (7, 2), (2, 4)])
    def test_extraspecial_word(self, p, n):
        c = CutRankGroups(p)
        advice, G = c.advice(n, c.clique_form(n)), GroupCounter(c)
        m = n // 2
        assert G.group_order(advice) == p ** (2 * m + 1)
        k = p ** (2 * m) + p - 1
        assert G.conjugacy_class_count(advice) == k
        assert G.commuting_probability(advice) == Fraction(k, p ** (2 * m + 1))
        assert G.center_size(advice) == p
        central = ((1,), (0,) * n)
        other = ((0,), (1,) + (0,) * (n - 1))
        assert G.centralizer_size(central, advice) == p ** (2 * m + 1)
        assert G.centralizer_size(other, advice) == p ** (2 * m)
        assert G.conjugacy_class_size(other, advice) == p

    @pytest.mark.parametrize('p,n', [(2, 4), (3, 2)])
    def test_extraspecial_tree(self, p, n):
        c = CutRankTreeGroups(p)
        advice = c.advice(c.balanced(n), c.clique_form(n))
        G, m = GroupCounter(c), n // 2
        assert G.conjugacy_class_count(advice) == p ** (2 * m) + p - 1

    def test_matching_form_is_a_direct_product(self):
        """matching_form(n) = n/2 copies of the same extraspecial pair: the
        centre is shared, so it is the extraspecial group again."""
        c = CutRankGroups(3)
        advice = c.advice(4, c.matching_form(4))
        G = GroupCounter(c)
        assert G.conjugacy_class_count(advice) == 3 ** 4 + 2


# ------------------------------------------------- heavy ring members

class TestRingMembers:
    """Z/8 and width-2 Z/4: automata cannot be built (`cls` raises); the
    counts agree with brute force where enumeration is still possible."""

    def check(self, c, n, form, equations, full=True):
        """`full` adds k(G) and |Z(G)|: their DP guesses three (resp. two
        quantified) element tapes per position, too much for the width-2
        member (memory), so there only order and centralizers are checked."""
        G, advice = GroupCounter(c), c.advice(n, form)
        B = Brute(cutrank_elements(c, n),
                  lambda g, h: c.multiply(n, form, g, h))
        if full:                      # Z/8: the automata cannot be built
            with pytest.raises(ValueError, match="check_implicit"):
                c.evaluate('M(x,y,z)')
        assert G.group_order(advice) == len(B.elems)
        if full:
            assert G.conjugacy_class_count(advice) == len(B.classes())
            assert G.center_size(advice) == B.center()
        for g in B.elems[::37 if full else 400]:
            assert G.centralizer_size(g, advice) == B.centralizer(g)
        for eq, expected in equations(B):
            assert G.count_equation_solutions(eq, advice) == expected

    def test_z8(self):
        c = CutRankGroups(2, d=3)
        form = {(2, 1): (3,)}
        self.check(c, 2, form, lambda B: [
            (["x*y = y*x"], sum(B.mul(x, y) == B.mul(y, x)
                                for x, y in it.product(B.elems, B.elems)))])

    def test_width_two_z4(self):
        c = CutRankGroups(2, r=2, d=2)
        assert c.factored
        form = {(3, 1): (1,), (4, 2): (1,), (2, 1): (2,)}
        self.check(c, 4, form, lambda B: [], full=False)

    def test_z4_order_statistics(self):
        c = CutRankGroups(2, d=2)
        form = {(2, 1): (1,)}
        G, advice = GroupCounter(c), c.advice(2, form)
        B = Brute(cutrank_elements(c, 2),
                  lambda g, h: c.multiply(2, form, g, h))
        assert G.order_statistics(advice) == B.order_statistics()


# ---------------------------------------------- degenerate and trivial

class TestDegenerate:
    def test_trivial_layout_is_the_cyclic_centre(self):
        """n = 0: the group is the centre Z/p^d (abelian, k = |G|)."""
        c = CutRankGroups(3)
        G, advice = GroupCounter(c), c.advice(0, {})
        assert G.group_order(advice) == 3
        assert G.conjugacy_class_count(advice) == 3
        assert G.commuting_probability(advice) == 1
        assert G.center_size(advice) == 3
        assert G.order_statistics(advice) == {1: 1, 3: 2}
        assert G.exponent(advice) == 3
        assert G.count_equation_solutions("x^3 = 1", advice) == 3
        assert G.count_equation_solutions("x = 1", advice) == 1

    def test_order_statistics_and_exponent_of_z9_centre(self):
        c = CutRankGroups(3, d=2)
        G, advice = GroupCounter(c), c.advice(0, {})
        assert G.count_equation_solutions("x^3 = 1", advice) == 3
        assert G.count_equation_solutions("x = 1", advice) == 1
        # x^9 needs four tapes over Z/9 (6561 > 729): documented heuristic
        # limit, so the chain stops with a clear error instead of running on
        with pytest.raises(ValueError, match="alphabet"):
            G.order_statistics(advice)

    def test_identity_word_and_trivial_equations(self):
        c = CutRankGroups(2)
        G, advice = GroupCounter(c), c.advice(2, c.clique_form(2))
        assert G.count_equation_solutions("x = x", advice) == 8
        assert G.count_equation_solutions("1 = 1", advice) == 1
        assert G.count_equation_solutions("x = 1", advice) == 1
        assert G.count_equation_solutions("x^0 = 1", advice) == 8
        assert G.count_equation_solutions("x^-1 = y", advice) == 8


# ---------------------------------------------------- variable capture

class TestFreshNames:
    def test_user_variables_named_like_auxiliaries(self):
        """Variables t0, t1, u that look like generated names, and a fixed
        element named like an auxiliary, do not capture."""
        c = CutRankGroups(2)
        advice = c.advice(3, c.clique_form(3))
        G = GroupCounter(c)
        B = Brute(cutrank_elements(c, 3),
                  lambda g, h: c.multiply(3, c.clique_form(3), g, h))
        expected = sum(B.comm(x, y) == B.power(x, 2)
                       for x, y in it.product(B.elems, B.elems))
        assert G.count_equation_solutions("[t0,t1] = t0^2", advice) == expected
        g = B.elems[5]
        want = sum(B.comm(g, y) == B.power(g, 2) for y in B.elems)
        assert G.count_equation_solutions("[t0,y] = t0^2", advice, t0=g) == want
        # the identity of the translation must not capture t0 / t1 either
        assert G.count_equation_solutions("t0^-1 = t1", advice) == len(B.elems)
        assert G.count_equation_solutions("t0^-1 = t1", advice, t1=g) == 1

    def test_auxiliaries_are_reported_and_avoid_user_names(self):
        formula, names, aux = translate_equations("[t0,t1] = t2^3")
        assert names == ['t0', 't1', 't2']
        assert aux and not set(aux) & set(names)


# -------------------------------------------------------- rejections

class TestRejections:
    @pytest.fixture
    def member(self):
        c = CutRankGroups(2)
        return GroupCounter(c), c.advice(2, c.clique_form(2))

    @pytest.mark.parametrize('eq,match', [
        ('x^n = 1', 'symbolic'),
        ('x^p = 1', 'symbolic'),
        ('x^(2) = 1', 'integer exponent'),
        ('x^1.5 = 1', 'unexpected'),
        ('x/y = 1', 'division'),
        ('x = y = z', 'exactly one'),
        ('x*y', 'exactly one'),
        ('x*y = ', 'cannot parse'),
        ('x y = 1', 'unexpected'),
        ('X = 1', 'not a variable name'),
        ('xy = 1', 'not a variable name'),
        ('e = 1', 'not a variable name'),
        ('x = 2', 'only constant'),
        ('[x] = 1', "expected"),
        ('(x*y = 1', 'expected'),
    ])
    def test_bad_equations(self, member, eq, match):
        G, advice = member
        with pytest.raises(ValueError, match=match):
            G.count_equation_solutions(eq, advice)

    @pytest.mark.parametrize('eqs', [[], '', [3], None])
    def test_bad_equation_lists(self, member, eqs):
        G, advice = member
        with pytest.raises(ValueError):
            G.count_equation_solutions(eqs, advice)

    def test_fixed_variable_not_in_equations(self, member):
        G, advice = member
        with pytest.raises(ValueError, match="occur in no equation"):
            G.count_equation_solutions("x = y", advice, z=((0,), (0, 0)))

    def test_bad_fixed_names_and_elements(self, member):
        G, advice = member
        with pytest.raises(ValueError, match="not a variable name"):
            G.count_satisfying('Eq(x,y)', advice, **{'xy': ((0,), (0, 0))})
        with pytest.raises(ValueError):
            G.centralizer_size(((5,), (0, 0)), advice)       # digit out of range
        with pytest.raises(ValueError):
            G.centralizer_size(((0,), (0,)), advice)         # wrong length

    @pytest.mark.parametrize('eq', ['x^2^3 = 1', 'x^-1^2 = 1', '(x^2)^3^2 = 1'])
    def test_chained_exponents_are_rejected(self, member, eq):
        G, advice = member
        with pytest.raises(ValueError, match="chained exponents"):
            G.count_equation_solutions(eq, advice)
        with pytest.raises(ValueError, match="chained exponents"):
            translate_equations(eq)

    def test_parenthesised_exponents_are_read_as_written(self, member):
        G, advice = member                       # order 8, exponent 4
        assert G.count_equation_solutions("(x^2)^3 = 1", advice) == 6
        assert G.count_equation_solutions("x^8 = 1", advice) == 8
        assert G.count_equation_solutions("(x^2)^-1 = 1", advice) == 6

    @pytest.mark.parametrize('bad', [
        ((True,), (False, True)), ((1.0,), (0, 0)), ((0,), (0.0, 1)),
        ((0,), (None, 1)), (0, (0, 0)), ((0,), (0, 0), (0,)), 'ab', None,
    ])
    def test_non_integer_elements_are_rejected(self, member, bad):
        G, advice = member
        with pytest.raises(ValueError):
            G.centralizer_size(bad, advice)
        with pytest.raises(ValueError):
            G.conjugacy_class_size(bad, advice)
        with pytest.raises(ValueError):
            G.count_equation_solutions("x*y = y*x", advice, x=bad)

    def test_lists_and_integral_elements_are_accepted(self, member):
        G, advice = member
        assert G.centralizer_size([[0], [1, 0]], advice) == \
            G.centralizer_size(((0,), (1, 0)), advice) == 4

    @pytest.mark.parametrize('advice', [['garbage'], [], ['0', 'garbage']])
    def test_invalid_advice_is_rejected(self, member, advice):
        G, _ = member
        for call in (G.group_order, G.conjugacy_class_count,
                     G.commuting_probability, G.identity,
                     G.order_statistics, G.exponent,
                     lambda a: G.count_equation_solutions("x^0 = 1", a)):
            with pytest.raises(ValueError, match="not a valid advice"):
                call(advice)
        with pytest.raises(ValueError):
            G.centralizer_size(((0,), (0, 0)), advice)
        with pytest.raises(ValueError, match="not a valid advice"):
            G.center_size(advice)
        with pytest.raises(ValueError, match="not a valid advice"):
            G.count_equation_solutions("x*y = y*x", advice)

    def test_alphabet_cap_uses_the_digit_ring(self):
        """Z/8 member: the digits lie in Z/8, so [x,y] = 1 (four tapes) needs
        8^4 = 4096 letters, not 2^4; it must raise before the DP."""
        c = CutRankGroups(2, d=3)
        G, adv = GroupCounter(c), c.advice(2, {(2, 1): (3,)})
        with pytest.raises(ValueError, match="alphabet"):
            G.count_equation_solutions("[x,y] = 1", adv)
        with pytest.raises(ValueError, match="alphabet"):
            G.count_equation_solutions("x^16 = 1", adv)

    def test_guard_covers_every_counting_method(self):
        """Z/16 member: k(G), commuting probability and the centre need three
        tapes (16^3 = 4096) and must raise, not run out of memory."""
        c = CutRankGroups(2, d=4)
        G, adv = GroupCounter(c), c.advice(2, {(2, 1): (1,)})
        for call in (G.conjugacy_class_count, G.commuting_probability,
                     G.center_size):
            with pytest.raises(ValueError, match="alphabet"):
                call(adv)

    def test_guard_depends_on_the_width(self):
        """Width-2 Z/4 member: the estimate is q^tapes * q^r (the width
        enlarges the state, not the alphabet), so x*y = y*x (3 tapes) and
        k(G) raise (they ran out of 5 GB); the centralizer (two tapes, 256)
        is allowed, see `test_width_two_below_the_cap_runs`."""
        c = CutRankGroups(2, r=2, d=2)
        G = GroupCounter(c)
        adv = c.advice(4, {(3, 1): (1,), (4, 2): (1,), (2, 1): (2,)})
        with pytest.raises(ValueError, match="alphabet"):
            G.count_equation_solutions("x*y = y*x", adv)
        with pytest.raises(ValueError, match="alphabet"):
            G.conjugacy_class_count(adv)
        with pytest.raises(ValueError, match="alphabet"):
            G.center_size(adv)

    def test_width_two_below_the_cap_runs(self):
        """The guard must not refuse cheap width-2 work: the Z/4 centralizer
        and [x,y] = 1 on a width-2 Z/3 member agree with brute force."""
        c = CutRankGroups(2, r=2, d=2)
        form = {(3, 1): (1,), (4, 2): (1,), (2, 1): (2,)}
        G, adv = GroupCounter(c), c.advice(4, form)
        B = Brute(cutrank_elements(c, 4),
                  lambda g, h: c.multiply(4, form, g, h))
        g = B.elems[400]
        assert G.centralizer_size(g, adv) == B.centralizer(g)

        c3 = CutRankGroups(3, r=2)
        form3 = {(3, 1): (1,), (4, 2): (1,), (2, 1): (1,)}
        G3, adv3 = GroupCounter(c3), c3.advice(4, form3)
        B3 = Brute(cutrank_elements(c3, 4),
                   lambda g, h: c3.multiply(4, form3, g, h))
        expected = sum(B3.mul(x, y) == B3.mul(y, x)
                       for x, y in it.product(B3.elems, B3.elems))
        assert G3.count_equation_solutions(["[x,y] = 1"], adv3) == expected

    def test_too_many_tapes_is_a_value_error_not_memory_exhaustion(self):
        """7^(1+2) (order 343): x^7 = 1 needs four open tapes over Z/7, an
        alphabet of 2401 that ran out of 5 GB; the check fires before the DP."""
        c = CutRankGroups(7)
        G, advice = GroupCounter(c), c.advice(2, c.clique_form(2))
        for call in (G.order_statistics, G.exponent):
            with pytest.raises(ValueError, match="alphabet"):
                call(advice)
        with pytest.raises(ValueError, match="alphabet"):
            G.count_equation_solutions("x^7 = 1", advice)

    def test_p5_order_statistics_still_work(self):
        c = CutRankGroups(5)
        G, advice = GroupCounter(c), c.advice(2, c.clique_form(2))
        assert G.order_statistics(advice) == {1: 1, 5: 124}
        assert G.exponent(advice) == 5

    def test_constructor(self):
        with pytest.raises(ValueError, match="needs the member's"):
            GroupCounter(CocycleRankWidthGroups(2))
        with pytest.raises(ValueError, match="only applies"):
            GroupCounter(CutRankGroups(2), sites=object())
        with pytest.raises(ValueError, match="klass must be"):
            GroupCounter(object())


def test_translation_is_wrapper_free_of_quantifiers():
    """The convenience formulas are quantifier-free (linear-time route);
    only center_size uses quantifiers."""
    for eq in ("[x,y] = z", "x^7 = 1", "x^-3*y = 1"):
        formula, _, _ = translate_equations(eq)
        assert 'exists' not in formula and 'all' not in formula
