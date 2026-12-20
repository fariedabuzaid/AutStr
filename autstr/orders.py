"""Automatic linear orders on the string engine: (ℚ, <), ω*, ζ.

* `RationalOrder` — the countable dense linear order without endpoints,
  presented on the words ``{0,1}*·1`` with the lexicographic order in which a
  proper prefix is smaller. Presentation as in Khoussainov–Minnes, *Three
  Lectures on Automatic Structures* (arXiv:0809.3430); by Cantor's isomorphism
  theorem it is isomorphic to (ℚ, <). The word ``w`` is read as the dyadic
  rational :math:`0.w` (binary fraction), and this value map is an order
  isomorphism onto the dyadic rationals in (0, 1), which the codec exposes.
  (The original construction is Khoussainov–Nerode 1995; not read here.)
* `OmegaStar` — (ω*, <), the naturals in reverse order. *New presentation,
  not taken from a source*: unary words with ``x < y`` iff ``y`` is a proper
  prefix of ``x``.
* `Zeta` — (ℤ, <), the restriction of Büchi arithmetic over ℤ
  (`autstr.arithmetic.BuechiArithmeticZ`) to the order.

(ω, <) is `autstr.ordinals.Ordinal` ``(1)``.

Elements are written as Python values (a bit string / `Fraction` for ℚ, an
integer for ω* and ζ); the strict order is ``.lt`` and equality ``.eq``.
"""
from __future__ import annotations

from fractions import Fraction
from typing import List, Union

from autstr.presentations import AutomaticPresentation
from autstr.symbolic import FunctionCodec, order_signature
from autstr.utils.automata_tools import partial_dfa

_PAD = '*'


class RationalOrder(AutomaticPresentation):
    """(ℚ, <) as a word-automatic presentation.

    Universe: the non-empty words over ``{0,1}`` ending in ``1``. Relations:
    ``Lt`` (lexicographic, a proper prefix is smaller) and ``Eq``. Between
    ``u < v`` there is always a word: ``u·1`` if ``u`` is not a prefix of
    ``v``; otherwise ``v = u·z`` and ``u·0^k·1`` with k large enough.
    Words ``w1 < w11`` and ``w01 < w1`` give no endpoints.

    Elements are written as bit strings (``'011'``), or as `Fraction`s
    that are dyadic rationals in (0, 1) via `encode`. The value of ``w`` is
    :math:`0.w` in binary, and it is strictly monotone for the order.
    """

    def __init__(self) -> None:
        alphabet = {'0', '1', _PAD}
        super().__init__(
            {'U': self._universe(alphabet),
             'Lt': self._less(alphabet),
             'Eq': self._equal(alphabet)},
            padding_symbol=_PAD)

    @staticmethod
    def _universe(alphabet):
        """Non-empty words ending in 1."""
        return partial_dfa(alphabet, 1,
                           {'e': {('0',): 'e', ('1',): 'ok'},
                            'ok': {('0',): 'e', ('1',): 'ok'}},
                           initial='e', final={'ok'})

    @staticmethod
    def _equal(alphabet):
        return partial_dfa(alphabet, 2,
                           {'s': {(a, a): 's' for a in '01'}},
                           initial='s', final={'s'})

    @staticmethod
    def _less(alphabet):
        """``x < y``: scan while equal; decided at the first difference
        (0 before 1) or when x runs out first (proper prefix)."""
        both = {(a, b): 'both' for a in '01' for b in '01'}
        xpad = {(_PAD, b): 'xpad' for b in '01'}
        ypad = {(a, _PAD): 'ypad' for a in '01'}
        table = {
            's': {**{(a, a): 's' for a in '01'},
                  ('0', '1'): 'both',
                  **xpad},
            # decided: the remaining tapes may do anything well-formed
            'both': {**both, **xpad, **ypad},
            'xpad': {(_PAD, b): 'xpad' for b in '01'},
            'ypad': {(a, _PAD): 'ypad' for a in '01'},
        }
        return partial_dfa(alphabet, 2, table, initial='s',
                           final={'both', 'xpad', 'ypad'})

    # -- element codec -------------------------------------------------
    def encode(self, value: Union[str, Fraction]) -> List[str]:
        """The word of an element: a bit string ending in 1, or a dyadic
        `Fraction` in (0, 1) (its binary expansion)."""
        if isinstance(value, Fraction):
            if not 0 < value < 1 or value.denominator & (value.denominator - 1):
                raise ValueError(f"{value} is not a dyadic rational in (0, 1)")
            bits = format(value.numerator, 'b').rjust(
                value.denominator.bit_length() - 1, '0')
            return list(bits)
        word = list(value)
        if not word or word[-1] != '1' or any(c not in '01' for c in word):
            raise ValueError(f"{value!r} is not a non-empty bit string ending in 1")
        return word

    def decode(self, word) -> str:
        """The bit string of an encoded element, padding dropped."""
        return ''.join(c for c in word if c != _PAD)

    @staticmethod
    def value(word: Union[str, List[str]]) -> Fraction:
        """The dyadic rational :math:`0.w` a word stands for."""
        return sum((Fraction(int(c), 2 ** (i + 1)) for i, c in enumerate(word)),
                   Fraction(0))

    def default_signature(self):
        """``.lt`` and ``.eq``, elements written as bit strings."""
        return order_signature(self.get_relation_symbols(), less='Lt',
                               codec=FunctionCodec(self.encode, self.decode))

    def is_dense_without_endpoints(self) -> bool:
        """Decide density and absence of endpoints by FO model checking."""
        return self.check(
            'all x.(all y.(Lt(x,y) -> exists z.(Lt(x,z) & Lt(z,y)))) & '
            'all x.(exists y.Lt(x,y)) & all x.(exists y.Lt(y,x))')

    def is_total_order(self) -> bool:
        """Whether ``Lt`` is a strict total order (first-order, decidable)."""
        return self.check(_TOTAL_ORDER)

    def __repr__(self):
        return "<RationalOrder (Q,<)>"


#: irreflexive, transitive and total
_TOTAL_ORDER = ('all x.(not Lt(x,x)) & '
                'all x.(all y.(all z.((Lt(x,y) & Lt(y,z)) -> Lt(x,z)))) & '
                'all x.(all y.(Lt(x,y) | Lt(y,x) | Eq(x,y)))')


class OmegaStar(AutomaticPresentation):
    """(ω*, <): the naturals in reverse order. *A presentation new to this
    library, not taken from a source.*

    The element n is the unary word ``0^n``; ``x < y`` iff ``y`` is a proper
    prefix of ``x``, so longer words are smaller and 0 (the empty word) is
    the greatest element. Elements are written as integers.
    """

    def __init__(self) -> None:
        alphabet = {'0', _PAD}
        lt = partial_dfa(alphabet, 2,
                         {'s': {('0', '0'): 's', ('0', _PAD): 'd'},
                          'd': {('0', _PAD): 'd'}},
                         initial='s', final={'d'})
        eq = partial_dfa(alphabet, 2, {'s': {('0', '0'): 's'}},
                         initial='s', final={'s'})
        universe = partial_dfa(alphabet, 1, {'s': {('0',): 's'}},
                               initial='s', final={'s'})
        super().__init__({'U': universe, 'Lt': lt, 'Eq': eq},
                         padding_symbol=_PAD)

    def encode(self, value: int) -> List[str]:
        if value < 0:
            raise ValueError("elements of omega* are naturals")
        return ['0'] * value

    def decode(self, word) -> int:
        return sum(1 for c in word if c != _PAD)

    def default_signature(self):
        return order_signature(self.get_relation_symbols(), less='Lt',
                               codec=FunctionCodec(self.encode, self.decode))

    def is_total_order(self) -> bool:
        return self.check(_TOTAL_ORDER)

    def __repr__(self):
        return "<OmegaStar (omega*,<)>"


class Zeta(AutomaticPresentation):
    """(ℤ, <): the integers' order, cut out of Büchi arithmetic over ℤ
    (`autstr.arithmetic.BuechiArithmeticZ`; Büchi 1960, Bruyère et al. 1994).
    Elements are written as integers."""

    def __init__(self) -> None:
        from autstr.arithmetic import BuechiArithmeticZ
        z = BuechiArithmeticZ()
        super().__init__({name: z.automata[name] for name in ('U', 'Lt', 'Eq')},
                         padding_symbol=z.padding_symbol)

    @staticmethod
    def encode(value: int) -> List[str]:
        """Sign symbol, then magnitude, least significant bit first."""
        from autstr.arithmetic import BuechiArithmeticZ
        return BuechiArithmeticZ.encode(value)

    @staticmethod
    def decode(word) -> int:
        from autstr.arithmetic import BuechiArithmeticZ
        return BuechiArithmeticZ.decode(word)

    def default_signature(self):
        return order_signature(self.get_relation_symbols(), less='Lt',
                               codec=FunctionCodec(self.encode, self.decode))

    def is_total_order(self) -> bool:
        return self.check(_TOTAL_ORDER)

    def __repr__(self):
        return "<Zeta (Z,<)>"
