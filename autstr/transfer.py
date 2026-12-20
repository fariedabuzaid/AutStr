"""Transfer between the word and the tree engine.

Every word-automatic structure is tree-automatic (Blumensath and Grädel,
*Automatic structures*, LICS 2000): read a word as a unary tree. This module
makes that a function, `to_tree_presentation`, from an `AutomaticPresentation`
to a `TreeAutomaticPresentation` that is an *isomorphic copy*: the same
elements, the same relations, the same answers to every first-order query.

**Encoding.** The word ``a1 ... an`` becomes the tree whose root carries a
fresh *marker* letter and whose left spine below it reads ``a1, ..., an``. The
marker is what makes the transfer total: the empty word, which encodes real
elements (the empty set in `autstr.powerset.MSO0`, zero in several numeral
systems, the identity in a free-group word encoding), becomes the single
marker node instead of having no tree at all. A bottom-up run reads the chain
from the last letter to the first, so each relation automaton is turned into
its reversal-determinization (`autstr.utils.tree_automata_tools.from_string_dfa`);
the marker costs one extra state per automaton.

Chain convolution aligns the letters from the root and pads at the bottom,
which is exactly the string convolution convention, so the convolution of
encoded elements is the encoding of the convolution of their words.
"""
from dataclasses import replace
from typing import Any, Dict, Iterable, Optional

from autstr.presentations import AutomaticPresentation
from autstr.sparse_tree_automata import Tree
from autstr.symbolic.signature import ElementCodec, Signature
from autstr.tree_presentations import TreeAutomaticPresentation
from autstr.utils.tree_automata_tools import (
    attach_padding, from_string_dfa, minimize, string_chain, string_chain_word,
)

_MARKER_CANDIDATES = ('#', '^', '~', '@', '$', '%', '&')


def fresh_marker(alphabet: Iterable, padding_symbol: Any = None) -> Any:
    """A letter for the chain root that is not in `alphabet`.

    `SparseTreeAutomaton.accepts` pads trees of unequal size with the *first*
    letter of the sorted alphabet, which is the presentation's padding symbol
    only because the padding symbol sorts first. The marker therefore must not
    sort before the alphabet's current first letter: a letter that does would
    become the pad and `accepts` would reject true pairs of unequal length.

    :param alphabet: the base alphabet of the word presentation.
    :param padding_symbol: the presentation's padding symbol; the marker must
        sort after it.
    :return: ``'#'`` (or another printable character) where that sorts after
        the first letter, the first letter extended by ``'#'`` for a string
        alphabet otherwise, and ``max + 1`` for an integer one.
    :raises ValueError: if the alphabet has no letter ordering to build on.
    """
    letters = set(alphabet)
    first = min(letters | ({padding_symbol} if padding_symbol is not None
                           else set()))
    if all(isinstance(x, tuple) for x in letters):
        # a product alphabet: a tuple that differs from every letter in each
        # component is no letter, and it sorts after `first` lexicographically
        # because its first component does
        width = len(first)
        if any(len(x) != width for x in letters):
            raise ValueError("cannot choose a marker for letters of "
                             "different widths; pass one explicitly")
        return tuple(fresh_marker({x[i] for x in letters},
                                  first[i] if padding_symbol is not None
                                  else None)
                     for i in range(width))
    if all(isinstance(x, int) for x in letters):
        return max(letters) + 1
    if all(isinstance(x, str) for x in letters):
        for candidate in _MARKER_CANDIDATES:
            if candidate not in letters and candidate > first:
                return candidate
        candidate = first + '#'
        while candidate in letters:
            candidate += '#'
        return candidate
    raise ValueError("cannot choose a marker for this alphabet; pass one that "
                     "is not a letter and sorts after the padding symbol")


class MarkedChainCodec(ElementCodec):
    """Elements as marked chain trees.

    Encodes a word to ``string_chain(word, marker)`` and decodes a tree back to
    its word, so it is a bijection between all words (the empty one included)
    and the marked chains. With an `inner` codec the elements are Python
    values: ``encode`` first applies ``inner.encode`` and ``decode`` ends with
    ``inner.decode`` -- this is how a word presentation's codec (naturals,
    sets, ...) carries over.

    :param marker: the chain root letter.
    :param inner: the word presentation's element codec, if any.
    """

    def __init__(self, marker: Any, inner: Optional[ElementCodec] = None):
        self.marker = marker
        self.inner = inner

    def encode(self, value: Any) -> Tree:
        word = value if self.inner is None else self.inner.encode(value)
        return string_chain(word, self.marker)

    def decode(self, tree: Tree) -> Any:
        word = string_chain_word(tree, self.marker)
        return word if self.inner is None else self.inner.decode(word)


class TransferredPresentation(TreeAutomaticPresentation):
    """A tree presentation obtained from a word presentation.

    Besides the tree presentation it records the `marker`, the `source`
    presentation and a `codec` (`MarkedChainCodec`) from words to trees.
    `default_signature` is the source's, with its codec carried over to trees.
    """

    def __init__(self, automata, marker: Any, source: AutomaticPresentation,
                 padding_symbol="*", **kwargs) -> None:
        super().__init__(automata, padding_symbol=padding_symbol, **kwargs)
        self.marker = marker
        self.source = source
        self.codec = MarkedChainCodec(marker)

    def _install_relation(self, name, definition):
        """Build a relation the source had deferred: `definition` converts the
        source's automaton (built now, if it still is not) with
        `from_string_dfa`. As in the eager transfer, the source automaton is
        already domain-restricted and saturated, so only the tree-side padding
        and minimization are applied."""
        if callable(definition):
            self.automata[name] = minimize(
                attach_padding(definition(), self.padding_symbol))
        else:
            super()._install_relation(name, definition)

    def default_signature(self):
        signature = self.source.default_signature()
        if signature is None:
            return None
        inner = signature.codec
        return replace(signature, codec=MarkedChainCodec(self.marker, inner))


def to_tree_presentation(presentation: AutomaticPresentation,
                         marker: Any = None,
                         relations: Optional[Iterable[str]] = None
                         ) -> TransferredPresentation:
    """Present a word-automatic structure by tree automata.

    The result is isomorphic to the source via ``word -> string_chain(word,
    marker)``: for every sentence, and every tuple of words, the tree engine
    answers as the word engine does -- also for the empty word (Blumensath and
    Grädel 2000; the marker root is this library's device to make the
    embedding total, see the module docstring). The construction is a
    reversal-determinization per automaton, so a relation automaton with n
    states may in the worst case cost 2^n tree states; it never materializes
    a dense transition table.

    :param presentation: the word presentation. Relations the source has not
        built yet (deferred, see `autstr.presentations.DeferredRelations`)
        stay deferred on the result: each is converted, building it on the
        source if need be, when a query first mentions it or `relation` /
        `materialize` is called. Their alphabet is assumed to be the domain's.
    :param marker: the chain root letter; by default `fresh_marker`. It must
        not be a letter of the presentation's alphabet and must not sort
        before the padding symbol.
    :param relations: restrict the transfer to these relation symbols (the
        domain ``'U'`` is always included); default all of them.
    :return: a `TransferredPresentation` over the alphabet plus the marker
        and the same padding symbol.
    :raises ValueError: for an unsuitable marker.

    Letters may themselves be tuples (a product alphabet, as of
    `autstr.interpretations.interpret` with ``dimension`` > 1): a single-tape
    tree label is always one letter, see `autstr.utils.misc.symbol_components`.
    """
    padding = presentation.padding_symbol
    names = list(presentation.get_relation_symbols()) if relations is None \
        else list(relations)
    if 'U' not in names:
        names.insert(0, 'U')
    pending = set(getattr(presentation, '_deferred', ())) \
        - set(presentation.automata)
    lazy = [name for name in names if name in pending]
    source = {name: presentation.relation(name) for name in names
              if name not in pending}
    # Relations of one presentation share the domain's alphabet, so the
    # deferred ones need not be built to know it.
    alphabet = set(presentation.automata['U'].base_alphabet_frozen)
    for dfa in source.values():
        alphabet |= set(dfa.base_alphabet_frozen)
    if marker is None:
        marker = fresh_marker(alphabet, padding)
    elif marker in alphabet:
        raise ValueError(f"marker {marker!r} is already a letter")
    elif marker < min(alphabet | {padding}):
        raise ValueError(f"marker {marker!r} sorts before the padding "
                         "symbol; SparseTreeAutomaton.accepts would pad "
                         "with it")
    automata = {name: from_string_dfa(dfa, marker=marker, alphabet=alphabet)
                for name, dfa in source.items()}
    # the word automata are already domain-restricted and saturated, and the
    # transfer preserves both
    result = TransferredPresentation(automata, marker, presentation,
                                     padding_symbol=padding,
                                     enforce_consistency=False)
    if lazy:
        result._declare_deferred({
            name: _DeferredConversion(presentation, name, marker,
                                      frozenset(alphabet))
            for name in lazy})
    return result


class _DeferredConversion:
    """The deferred definition of a transferred relation: builds the source
    relation if need be and converts it. A module-level class rather than a
    closure, so a transferred presentation pickles whenever its source does
    (before or after `materialize`)."""

    def __init__(self, source, name, marker, alphabet):
        self.source, self.name = source, name
        self.marker, self.alphabet = marker, alphabet

    def __call__(self):
        return from_string_dfa(self.source.relation(self.name),
                               marker=self.marker, alphabet=set(self.alphabet))
