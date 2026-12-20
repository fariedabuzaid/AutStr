"""Tuple letters are one letter on one tape, not a convolution (issue #65).

A presentation over a product alphabet -- `interpret(..., dimension=k)`,
`IntegerGrid(k)` -- has letters that are themselves tuples. References: the
word engine (membership of the same elements), the defining law of the
convolution (`Convolution` splits, a bare tuple on one tape does not), and the
codec round trip.
"""
import itertools

import pytest

from autstr.arithmetic import BuechiArithmeticZ
from autstr.infinite_graphs import IntegerGrid
from autstr.interpretations import interpret
from autstr.sparse_tree_automata import (
    Tree, convolve_trees, tree_to_arrays,
)
from autstr.symbolic.backends import StructureBackend, TreeStructureBackend
from autstr.transfer import MarkedChainCodec, to_tree_presentation
from autstr.utils.misc import Convolution, symbol_components
from autstr.utils.tree_automata_tools import string_chain, string_chain_word

POINTS = list(itertools.product(range(-2, 3), repeat=2))


@pytest.fixture(scope='module')
def interpreted():
    return interpret(
        BuechiArithmeticZ(),
        domain=('Eq(x0,x0) & Eq(x1,x1)', ['x0', 'x1']),
        relations={'Same': ('Eq(x0,y0) & Eq(x1,y1)',
                            ['x0', 'x1', 'y0', 'y1'])},
        dimension=2)


@pytest.fixture(scope='module')
def transferred(interpreted):
    return to_tree_presentation(interpreted)


_GRID = []


def _grid():
    if not _GRID:
        _GRID.append(IntegerGrid(2))
    return _GRID[0]


def point_word(point):
    """The element (a, b) of a 2-dimensional grid as a word of tuple letters."""
    return _grid().encode(point)


class TestSymbolComponents:
    def test_convolution_always_splits(self):
        alphabet = frozenset({('0', '0'), ('1', '0')})
        assert symbol_components(Convolution((('0', '0'),)), 1, alphabet) \
            == (('0', '0'),)

    def test_tuple_letter_on_one_tape_is_one_letter(self):
        alphabet = frozenset({('0', '0'), ('1', '0')})
        assert symbol_components(('0', '0'), 1, alphabet) == (('0', '0'),)

    def test_several_tapes_split_a_bare_tuple(self):
        assert symbol_components(('0', '1'), 2, frozenset('01')) == ('0', '1')

    def test_hand_built_one_tuple_still_reads_as_one_tape(self):
        assert symbol_components(('0',), 1, frozenset('01')) == ('0',)

    def test_convolution_is_equal_to_the_tuple(self):
        assert Convolution(('a', 'b')) == ('a', 'b')
        assert type(Convolution(('a',))) is Convolution


class TestTreeMembership:
    def test_reproduction(self, interpreted, transferred):
        marker = transferred.marker
        assert marker not in interpreted.automata['U'].base_alphabet_frozen
        tree = string_chain(point_word((1, 2)), marker)
        assert transferred.automata['U'].accepts(tree)

    def test_universe_agrees_with_word_engine(self, interpreted, transferred):
        word_u = interpreted.automata['U']
        tree_u = transferred.automata['U']
        for point in POINTS:
            word = point_word(point)
            assert word_u.accepts(word) is True
            assert tree_u.accepts(string_chain(word, transferred.marker))

    def test_non_elements_agree(self, interpreted, transferred):
        # words over the product alphabet that are not canonical elements
        word_u = interpreted.automata['U']
        tree_u = transferred.automata['U']
        letters = sorted(word_u.base_alphabet_frozen)
        pad = interpreted.padding_symbol
        for n in range(3):
            for word in itertools.product(letters, repeat=n):
                tree = string_chain(list(word), transferred.marker)
                assert tree_u.accepts(tree) == word_u.accepts(list(word)), word
        assert pad in word_u.base_alphabet_frozen

    def test_relation_agrees_with_word_engine(self, interpreted, transferred):
        pad = interpreted.padding_symbol
        word_rel = interpreted.automata['Same']
        tree_rel = transferred.automata['Same']
        for p, q in itertools.product(POINTS[::3], repeat=2):
            wp, wq = point_word(p), point_word(q)
            n = max(len(wp), len(wq))
            padded = [list(w) + [pad] * (n - len(w)) for w in (wp, wq)]
            want = word_rel.accepts([Convolution(c) for c in zip(*padded)])
            assert want == (p == q)
            got = tree_rel.accepts(string_chain(wp, transferred.marker),
                                   string_chain(wq, transferred.marker))
            assert got == want

    def test_backend_membership_agrees(self, interpreted, transferred):
        word_backend = StructureBackend(interpreted)
        tree_backend = TreeStructureBackend(transferred)
        tree_codec = MarkedChainCodec(transferred.marker)
        for p, q in itertools.product(POINTS[::4], repeat=2):
            want = word_backend.accepts(
                interpreted.automata['Same'], [point_word(p), point_word(q)],
                None)
            got = tree_backend.accepts(
                transferred.automata['Same'], [point_word(p), point_word(q)],
                tree_codec)
            assert want == got == (p == q)


class TestSingleTape:
    def test_tuple_labels_on_one_tape(self, transferred):
        sta = transferred.automata['U']
        tree = string_chain(point_word((0, 0)), transferred.marker)
        labels, _, _ = tree_to_arrays(tree, sta.base_alphabet_frozen, 1)
        assert len(labels) == len(point_word((0, 0))) + 1

    def test_convolve_then_encode_is_the_same_as_direct(self, transferred):
        sta = transferred.automata['U']
        tree = string_chain(point_word((3, -1)), transferred.marker)
        conv = convolve_trees([tree], sta.base_alphabet_frozen,
                              transferred.padding_symbol)
        a = tree_to_arrays(conv, sta.base_alphabet_frozen, 1)
        b = tree_to_arrays(tree, sta.base_alphabet_frozen, 1)
        for x, y in zip(a, b):
            assert list(x) == list(y)


class TestCodec:
    def test_round_trip_on_integer_grid(self):
        grid = _grid()
        tree = to_tree_presentation(grid.presentation)
        codec = MarkedChainCodec(tree.marker, _GridCodec(grid))
        for point in POINTS:
            t = codec.encode(point)
            assert isinstance(t, Tree)
            assert codec.decode(t) == point
            assert tree.automata['U'].accepts(t)

    def test_marker_is_a_tuple_letter_for_product_alphabets(self, transferred):
        assert isinstance(transferred.marker, tuple)
        assert len(transferred.marker) == 2

    def test_chain_word_round_trip(self, transferred):
        word = point_word((2, -2))
        tree = string_chain(word, transferred.marker)
        assert string_chain_word(tree, transferred.marker) == word


class _GridCodec:
    def __init__(self, grid):
        self.grid = grid

    def encode(self, value):
        return self.grid.encode(value)

    def decode(self, word):
        return self.grid.decode(word)
