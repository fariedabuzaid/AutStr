"""Soundness of the quantifiers against independent references.

Until v4.0.1 the word engine's universal quantifier complemented the
projection of the negated body without normalizing trailing padding. When
every counterexample y had a longer encoding than the remaining tuple x, the
projection accepted x+padding but not x itself, so ``all y.phi(x, y)`` held
wrongly: ``exists x.(all y.(not Lt(x,y)))`` -- "there is a greatest
element" -- was true in (N, <), (Z, <), MSO0 and the ordinals. The existing
tests missed it because almost all of them assert *true* universal
statements, and because the error needs an inner universal quantifier with
counterexamples longer than the other variables (the exists-forall pattern).

These tests check the quantifiers against references that do not share the
code path:

* known first-order facts (endpoints of orders), through the string API and
  the symbolic API, on both engines;
* brute force: random formulas with quantifier alternation whose quantifiers
  are relativized to a finite range of elements of *different encoding
  lengths*, evaluated by direct enumeration;
* the identity ``all y.phi == not exists y.not phi``, decided by the engine
  for random bodies (the exists branch normalizes padding independently).
"""
from __future__ import annotations

import itertools
import random

import pytest

from autstr.arithmetic import BuechiArithmetic, BuechiArithmeticZ
from autstr.ordinals import Ordinal, TreeOrdinal
from autstr.powerset import MSO0


# ----------------------------------------------------------------------
# known facts: endpoints
# ----------------------------------------------------------------------

GREATEST = 'exists x.(all y.(not Lt(x,y)))'
LEAST = 'exists x.(all y.(not Lt(y,x)))'

ORDERS = [
    # (factory, has a greatest element, has a least element)
    pytest.param(BuechiArithmetic, False, True, id='N'),
    pytest.param(BuechiArithmeticZ, False, False, id='Z'),
    pytest.param(lambda: Ordinal(1), False, True, id='omega'),
    pytest.param(lambda: Ordinal(2), False, True, id='omega^2'),
    pytest.param(lambda: TreeOrdinal(1), False, True, id='tree-omega^omega'),
]


@pytest.mark.parametrize('factory, greatest, least', ORDERS)
def test_endpoints_string_api(factory, greatest, least):
    structure = factory()
    assert structure.check(GREATEST) is greatest
    assert structure.check(LEAST) is least


@pytest.mark.parametrize('factory, greatest, least', ORDERS)
def test_endpoints_symbolic_api(factory, greatest, least):
    x, y = factory().symbolic().vars('x y')
    assert (~x.lt(y)).all(y).check() is greatest
    assert (~y.lt(x)).all(y).check() is least


def test_no_element_of_n_is_maximal():
    x, y = BuechiArithmetic().symbolic().vars('x y')
    maximal = (~x.lt(y)).all(y)
    # 1, 3, 7, 15, 31 (all-ones encodings) were reported maximal before
    assert [a for a in range(64) if (a,) in maximal] == []


def test_mso0_has_no_greatest_finite_set():
    m = MSO0()
    assert m.check('exists x.(all y.Subset(y,x))') is False
    assert m.check('exists x.(all y.Subset(x,y))') is True     # the empty set


# ----------------------------------------------------------------------
# brute force on relativized random formulas
# ----------------------------------------------------------------------

VARS = ('x', 'y', 'z')


def _random_formula(rng, free, depth, quantifiers_left):
    """A random formula as a small AST over the variables in `free`."""
    if depth == 0 or (rng.random() < 0.3 and quantifiers_left == 0):
        v, w = rng.choice(free), rng.choice(free)
        kind = rng.choice(['lt', 'eq', 'ltc', 'sum'])
        if kind == 'ltc':
            return ('ltc', v, rng.randrange(1, 12))
        if kind == 'sum':
            return ('sum', v, w, rng.choice(free))
        return (kind, v, w)
    options = ['not', 'and', 'or']
    unused = [v for v in VARS if v not in free]
    if quantifiers_left and unused:
        options += ['exists', 'forall'] * 2
    op = rng.choice(options)
    if op == 'not':
        return ('not', _random_formula(rng, free, depth - 1, quantifiers_left))
    if op in ('and', 'or'):
        return (op, _random_formula(rng, free, depth - 1, quantifiers_left),
                _random_formula(rng, free, depth - 1, quantifiers_left))
    v = unused[0]
    return (op, v, _random_formula(rng, free + [v], depth - 1, quantifiers_left - 1))


def _brute(node, env, domain):
    op = node[0]
    if op == 'lt':
        return env[node[1]] < env[node[2]]
    if op == 'eq':
        return env[node[1]] == env[node[2]]
    if op == 'ltc':
        return env[node[1]] < node[2]
    if op == 'sum':
        return env[node[1]] + env[node[2]] == env[node[3]]
    if op == 'not':
        return not _brute(node[1], env, domain)
    if op == 'and':
        return _brute(node[1], env, domain) and _brute(node[2], env, domain)
    if op == 'or':
        return _brute(node[1], env, domain) or _brute(node[2], env, domain)
    values = (_brute(node[2], {**env, node[1]: d}, domain) for d in domain)
    return any(values) if op == 'exists' else all(values)


def _symbolic(node, var, in_range):
    """Translate the AST; quantifiers are relativized by `in_range`."""
    op = node[0]
    if op == 'lt':
        return var[node[1]].lt(var[node[2]])
    if op == 'eq':
        return var[node[1]].eq(var[node[2]])
    if op == 'ltc':
        return var[node[1]].lt(node[2])
    if op == 'sum':
        return (var[node[1]] + var[node[2]]).eq(var[node[3]])
    if op == 'not':
        return ~_symbolic(node[1], var, in_range)
    if op in ('and', 'or'):
        left, right = (_symbolic(n, var, in_range) for n in node[1:])
        return left & right if op == 'and' else left | right
    v = var[node[1]]
    body = _symbolic(node[2], var, in_range)
    if op == 'exists':
        return (in_range(v) & body).drop(v)
    return (~in_range(v) | body).all(v)


def _free(node, bound=()):
    op = node[0]
    if op in ('exists', 'forall'):
        return _free(node[2], bound + (node[1],))
    if op in ('not', 'and', 'or'):
        return set().union(*(_free(n, bound) for n in node[1:]))
    names = [a for a in node[1:] if isinstance(a, str)]
    return {a for a in names if a not in bound}


STRUCTURES = [
    # (factory, finite range of elements with encodings of different lengths)
    pytest.param(BuechiArithmetic, list(range(12)),
                 lambda v: v.lt(12), id='N'),
    pytest.param(BuechiArithmeticZ, list(range(-6, 7)),
                 lambda v: v.gt(-7) & v.lt(7), id='Z'),
]


@pytest.mark.parametrize('factory, domain, in_range', STRUCTURES)
def test_relativized_random_formulas_against_brute_force(factory, domain, in_range):
    rng = random.Random(20261220)
    names = factory().symbolic().vars(' '.join(VARS))
    var = dict(zip(VARS, names))
    checked = with_forall = 0
    while checked < 40:
        node = _random_formula(rng, ['x'], depth=4, quantifiers_left=2)
        free = sorted(_free(node))
        if 'forall' not in repr(node):
            continue
        formula = _symbolic(node, var, in_range)
        for values in itertools.product(domain, repeat=len(free)):
            env = dict(zip(free, values))
            expected = _brute(node, env, domain)
            got = (tuple(values) in formula) if free else formula.check()
            assert got == expected, (node, env)
        checked += 1
        with_forall += 1
    assert with_forall == 40


# ----------------------------------------------------------------------
# all y.phi == not exists y.not phi, decided by the engine
# ----------------------------------------------------------------------

def _atoms(var, structure_kind):
    x, y = var['x'], var['y']
    atoms = [x.lt(y), y.lt(x), x.eq(y)]
    if structure_kind == 'arith':
        atoms += [(x + x).eq(y), (y + y).eq(x), y.lt(3), x.lt(5)]
    return atoms


IDENTITY_STRUCTURES = [
    pytest.param(BuechiArithmetic, 'arith', id='N'),
    pytest.param(BuechiArithmeticZ, 'arith', id='Z'),
    pytest.param(lambda: Ordinal(2), 'order', id='omega^2'),
    pytest.param(lambda: TreeOrdinal(1), 'order', id='tree-omega^omega'),
]


@pytest.mark.parametrize('factory, kind', IDENTITY_STRUCTURES)
def test_forall_equals_not_exists_not(factory, kind):
    rng = random.Random(4011)
    x, y = factory().symbolic().vars('x y')
    var = {'x': x, 'y': y}
    atoms = _atoms(var, kind)
    for _ in range(12):
        body = rng.choice(atoms)
        for _ in range(rng.randrange(1, 3)):
            other = rng.choice(atoms)
            body = rng.choice([body & other, body | ~other, ~body | other])
        forall = body.all(y)
        dual = ~((~body).drop(y))
        differ = (forall & ~dual) | (~forall & dual)
        assert not differ.check(), str(body)


# ----------------------------------------------------------------------
# "not all" in evaluate (crashed with RecursionError before v4.0.1)
# ----------------------------------------------------------------------

def test_evaluate_handles_negated_universal():
    n = BuechiArithmetic()
    x, y = n.symbolic().vars('x y')
    not_minimal = ~(~y.lt(x)).all(y)          # some y is smaller than x
    assert [a for a in range(8) if (a,) in not_minimal] == list(range(1, 8))
    dfa = n.evaluate('-(all y.(-Lt(y,x)))')
    assert not dfa.is_empty()


def test_tree_evaluate_handles_negated_universal():
    x, y = TreeOrdinal(1).symbolic().vars('x y')
    assert (~(~y.lt(x)).all(y)).check() is True      # some element is not least
