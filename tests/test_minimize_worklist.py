"""Worklist minimization (Hopcroft 1971) against the Moore reference."""
import itertools

import numpy as np
import pytest

from autstr.sparse_automata import SparseDFA
from autstr.utils.automata_tools import (k_longer_automaton, length_automaton,
                                         shortlex_order)


def _random_dfa(rng, n, arity, alphabet):
    k = len(alphabet)
    defaults = rng.integers(0, n, size=n)
    max_ex = 3
    ex_sym = rng.integers(-1, k ** arity, size=(n, max_ex))
    ex_tgt = rng.integers(0, n, size=(n, max_ex))
    acc = rng.random(n) < 0.3
    # many equivalent states: duplicate a block of states sometimes
    return SparseDFA(n, defaults, ex_sym, ex_tgt, is_accepting=acc,
                     start_state=0, symbol_arity=arity,
                     base_alphabet=set(alphabet))


def _same(a: SparseDFA, b: SparseDFA):
    assert a.num_states == b.num_states
    assert a.start_state == b.start_state
    assert (a.is_accepting == b.is_accepting).all()
    assert (a.nodes == b.nodes).all()


def _language(dfa, max_len):
    table = dfa.dense_next()
    out = []
    for length in range(max_len + 1):
        for word in itertools.product(range(table.shape[1]), repeat=length):
            q = dfa.start_state
            for s in word:
                q = table[q, s]
            out.append(bool(dfa.is_accepting[q]))
    return out


@pytest.mark.parametrize("arity,alphabet", [(1, [0, 1]), (2, [0, 1]),
                                            (3, [0, 1]), (1, [0, 1, 2])])
def test_random_matches_moore(arity, alphabet):
    rng = np.random.default_rng(arity * 7 + len(alphabet))
    for _ in range(25):
        n = int(rng.integers(1, 61))
        dfa = _random_dfa(rng, n, arity, alphabet)
        new, old = dfa.minimize(), dfa._minimize_moore()
        _same(new, old)
        if dfa.num_symbols ** 4 <= 5000:
            assert _language(dfa, 4) == _language(new, 4)


def test_structured_automata_match_moore():
    autos = [length_automaton(n, {0, 1}) for n in (1, 5, 40)]
    autos += [k_longer_automaton(3, 1, {0, 1}, 2),
              shortlex_order({0, 1}, 2)]
    for dfa in autos:
        _same(dfa.minimize(), dfa._minimize_moore())


def test_redundant_chain_collapses():
    # counter mod 4 written with 40 states: minimal automaton has 4
    n = 40
    dfa = SparseDFA(n, [(q + 1) % n for q in range(n)],
                    is_accepting=[q % 4 == 0 for q in range(n)],
                    start_state=0, symbol_arity=1, base_alphabet={0})
    new = dfa.minimize()
    assert new.num_states == 4
    _same(new, dfa._minimize_moore())


def test_single_class():
    dfa = SparseDFA(3, [1, 2, 0], is_accepting=[True] * 3, start_state=0,
                    symbol_arity=1, base_alphabet={0})
    assert dfa.minimize().num_states == 1
