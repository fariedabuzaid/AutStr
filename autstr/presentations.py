from nltk.sem import logic
from typing import Dict, Optional, Union, List

from autstr.sparse_automata import SparseDFA, SparseDFASerializer
from autstr.utils.automata_tools import pad, unpad, projection, expand, stack
from autstr.utils.automata_tools import zero, one
from autstr.utils.automata_tools import (
    canonical, check_n_max, count_tuples_by_norm, growth_class,
)
from autstr.utils.logic import (
    get_free_elementary_vars, leading_block_query, optimize_query,
)

from contextlib import contextmanager
import json
import re
import struct
import zlib

class AutomaticPresentationSerializer:
    MAGIC = b'APRS'
    VERSION = 1
    HEADER_FORMAT = "4sB3sII"  # Magic, version, reserved, checksum, payload_size
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
    
    @classmethod
    def serialize(cls, presentation, filename: str) -> None:
        """Serialize AutomaticPresentation to binary file"""
        # Prepare payload components
        payload = cls._create_payload(presentation)
        
        # Create header
        checksum = zlib.crc32(payload)
        header = struct.pack(
            cls.HEADER_FORMAT,
            cls.MAGIC,
            cls.VERSION,
            b'\0\0\0',  # Reserved
            checksum,
            len(payload)
        )
        
        # Write to file
        with open(filename, 'wb') as f:
            f.write(header)
            f.write(payload)
    
    @classmethod
    def deserialize(cls, filename: str):
        """Deserialize AutomaticPresentation from binary file"""
        with open(filename, 'rb') as f:
            # Read and validate header
            header = f.read(cls.HEADER_SIZE)
            magic, version, _, checksum, payload_size = struct.unpack(cls.HEADER_FORMAT, header)
            
            if magic != cls.MAGIC:
                raise ValueError("Invalid file format (bad magic number)")
            if version != cls.VERSION:
                raise ValueError(f"Unsupported version: {version}")
            
            # Read and validate payload
            payload = f.read(payload_size)
            if zlib.crc32(payload) != checksum:
                raise ValueError("Data corruption detected (checksum mismatch)")
            
            return cls._parse_payload(payload)
    
    @classmethod
    def _create_payload(cls, presentation) -> bytes:
        """Create binary payload from AutomaticPresentation"""
        # Serialize metadata
        metadata = {
            "padding_symbol": presentation.padding_symbol,
            "enforce_consistency": True  # Not used in deserialization
        }
        metadata_json = json.dumps(metadata).encode('utf-8')
        metadata_len = len(metadata_json)
        
        # Serialize automata dictionary
        automata_data = {}
        for name, dfa in presentation.automata.items():
            # Use SparseDFA serialization to bytes
            dfa_bytes = SparseDFASerializer.to_bytes(dfa)
            automata_data[name] = list(dfa_bytes)  # Convert to list for JSON
        
        automata_json = json.dumps(automata_data).encode('utf-8')
        automata_len = len(automata_json)
        
        # Pack components
        return struct.pack("II", metadata_len, automata_len) + metadata_json + automata_json
    
    @classmethod
    def _parse_payload(cls, payload: bytes):
        """Parse binary payload into AutomaticPresentation"""
        # Read lengths
        metadata_len, automata_len = struct.unpack("II", payload[:8])
        offset = 8
        
        # Decode metadata
        metadata_json = payload[offset:offset+metadata_len]
        metadata = json.loads(metadata_json.decode('utf-8'))
        offset += metadata_len
        
        # Decode automata
        automata_json = payload[offset:offset+automata_len]
        automata_data = json.loads(automata_json.decode('utf-8'))
        
        # Convert back to SparseDFA instances
        automata = {}
        for name, dfa_bytes_list in automata_data.items():
            dfa_bytes = bytes(dfa_bytes_list)
            automata[name] = SparseDFASerializer.from_bytes(dfa_bytes)
        
        # Reconstruct presentation. Over a product alphabet the padding symbol
        # is a tuple, and JSON has no tuples, so it comes back as a list.
        padding_symbol = metadata["padding_symbol"]
        if isinstance(padding_symbol, list):
            padding_symbol = tuple(padding_symbol)
        return AutomaticPresentation(
            automata,
            padding_symbol=padding_symbol,
            enforce_consistency=False
        )

class DeferredRelations:
    """Relations declared up front and built on first use.

    Equality is definable in most presentations here -- from ``Leq`` in a
    lattice, from ``Subset`` on set-valued elements, from the operation in a
    group -- but defining it costs an automaton construction that most queries
    never need, and for the wider graph classes that construction is
    expensive. So such a relation is *registered* rather than built, and
    materializes when something asks for it.

    `materialize()` forces the construction, which is what you want before
    pickling or otherwise reusing a structure, and every constructor that
    registers deferred relations takes an ``eager`` flag for the same purpose.

    Subclasses say where their relations live (`_relations`) and how to install
    one (`_install_relation`). A definition is either a formula string over the
    existing signature or a callable returning an automaton.
    """

    def _declare_deferred(self, definitions: Dict[str, object],
                          eager: bool = False) -> None:
        self._deferred = dict(definitions)
        if eager:
            self.materialize()

    @property
    def _relations(self) -> dict:
        return self.automata

    def _install_relation(self, name: str, definition) -> None:
        raise NotImplementedError

    def get_relation_symbols(self) -> List[str]:
        """All relation symbols, including any not yet built."""
        names = list(self._relations.keys())
        names += [n for n in getattr(self, '_deferred', ())
                  if n not in self._relations]
        return names

    def relation(self, name: str):
        """The automaton for `name`, building it if it was deferred."""
        deferred = getattr(self, '_deferred', {})
        if name not in self._relations and name in deferred:
            self._install_relation(name, deferred[name])
        return self._relations.get(name)

    def materialize(self, *names: str):
        """Build the named deferred relations now, or all of them. Returns
        self, so it chains onto a constructor."""
        for name in (names or tuple(getattr(self, '_deferred', ()))):
            self.relation(name)
        return self

    def _materialize_for(self, phi) -> None:
        """Build any deferred relation the formula mentions."""
        deferred = getattr(self, '_deferred', None)
        if not deferred:
            return
        text = str(phi)
        for name in list(deferred):
            if name not in self._relations and re.search(
                    rf'\b{re.escape(name)}\b', text):
                self.relation(name)


class AutomaticPresentation(DeferredRelations):
    """
    A presentation of a possibly infinite structure by finite state machines.
    """

    def __init__(self, automata: Dict[str, SparseDFA], padding_symbol: Optional[any] = "*", enforce_consistency: bool = True) -> None:
        """
        :param automata: dictionary containing the automata that recognize the domain and the relations of the structure.
            'U' is reserved key for the universe. All other keys are assumed to recognize relations over L(U)^k. They
            can be addressed by their keys in first-order queries.
        """
        self.padding_symbol = padding_symbol
        universe = pad(automata['U'], padding_symbol=self.padding_symbol).minimize()
        self.automata = {'U': universe}
        # Prepare relation automata
        for R in automata:
            if R != 'U': 
                if enforce_consistency:
                    self.automata[R] = self._prepare_automaton(automata[R])
                else:
                    self.automata[R] = pad(automata[R]).minimize()

        self.sigma = automata['U'].base_alphabet  # Use base_alphabet for sigma

    def automatic_presentation_to_file(self, filename: str) -> None:
        AutomaticPresentationSerializer.serialize(self, filename)

    @classmethod
    def automatic_presentation_from_file(cls, filename: str):
        return AutomaticPresentationSerializer.deserialize(filename)

    def _install_relation(self, name, definition):
        """Build a deferred relation: a formula over the current signature, or
        a callable returning an automaton."""
        self.update(**{name: definition() if callable(definition)
                       else definition})

    def symbolic(self, signature=None):
        """A symbolic interface to this structure: variables, relation and
        function symbols that build first-order expressions with Python
        operators instead of formula strings.

        :param signature: declared functions, operators and element codec.
            Relation arities are read from the automata, so a structure with
            no functions needs no signature at all.
        :return: a `autstr.symbolic.SymbolicContext`.
        """
        from autstr.symbolic.backends import StructureBackend
        from autstr.symbolic.context import SymbolicContext
        if signature is None:
            signature = self.default_signature()
        return SymbolicContext(StructureBackend(self), signature)

    def default_signature(self):
        """The signature `symbolic()` uses when none is given, or None for a
        structure that declares no operators and is addressed through its
        relation symbols. Structures that know their own vocabulary override
        this; see `autstr.symbolic.operation_signature`."""
        return None

    def update(self, **kwargs) -> None:
        for key in kwargs:
            if isinstance(kwargs[key], SparseDFA):
                self.automata[key] = self._prepare_automaton(kwargs[key])
            elif isinstance(kwargs[key], str):
                query = optimize_query(logic.Expression.fromstring(kwargs[key]))
                self._materialize_for(query)  # deferred relations it mentions
                self.automata[key] = self._prepare_automaton(self._build_automaton(query))

    def _prepare_automaton(self, dfa: SparseDFA) -> SparseDFA:
        """Restrict every tape to the universe, then saturate with padding.

        Every tape, not all but the last: a relation is a relation over L(U)^k,
        and quantifiers restrict a bound variable to `U`, so a relation that
        still holds of a non-element makes universal sentences come out false
        on encodings that are not elements at all."""
        arity = dfa.symbol_arity  # Get arity from symbol_arity attribute
        domain = self.automata['U']
        for i in range(arity):
            domain_i = expand(domain, new_arity=arity, pos=[i]).minimize()
            dfa = dfa.intersection(domain_i).minimize()
        return pad(dfa, self.padding_symbol).minimize()

    def _domain_product(self, arity: int) -> SparseDFA:
        """Universe automaton for `arity` tapes, built one tape at a time."""
        if arity <= 1:
            return self.automata['U']

        domain = expand(self.automata['U'], arity, [0]).minimize()
        for i in range(1, arity):
            domain = domain.intersection(
                expand(self.automata['U'], arity, [i]).minimize()
            ).minimize()
        return domain

    def _operand_automaton(self, psi, free_operand: List[str],
                           free_vars: List[str], verbose=False) -> SparseDFA:
        """A connective's operand, placed into the enclosing formula's tape
        order.

        A sentence has no tapes to place: it collapses to the all/none marker,
        whose single tape is a placeholder rather than a variable, so renaming
        it into the enclosing arity is meaningless (and, when the enclosing
        formula is itself a sentence, impossible — there is no tape to rename
        to). It is remade at the enclosing arity instead: false becomes the
        empty relation, true the full one, which over a structure is the
        product of universes rather than every word.
        """
        dfa = self._build_automaton(psi, verbose=verbose, init=False)
        arity = max(len(free_vars), 1)
        if free_operand:
            return expand(dfa, arity, [free_vars.index(v) for v in free_operand])
        if dfa.is_empty():
            return zero(symbol_arity=arity, base_alphabet=self.sigma)
        # a true sentence: the marker convention at arity 1, so that an
        # enclosing sentence stays a marker; the domain otherwise
        return one(base_alphabet=self.sigma) if not free_vars \
            else self._domain_product(arity)

    def check(self, phi: logic.Expression | str) -> bool:
        """Checks if a given first-order formula holds on the presented structure. Free variables are assumed be
        implicitly existentially quantified.

        :param phi: the first order formula
        :returns: the truth value of the formula, if the formula where all free variables are existentially quantified.
        """
        if isinstance(phi, str):
            phi = logic.Expression.fromstring(phi)
        phi = phi.simplify()
        self._materialize_for(phi)
        return self._check_simplified(phi)

    def _check_simplified(self, phi: logic.Expression) -> bool:
        """Truth of a simplified formula as one emptiness test: a leading block
        of same-kind quantifiers is not projected away (see
        `autstr.utils.logic.leading_block_query`)."""
        query, expect_empty = leading_block_query(phi)
        return self._build_automaton(query).is_empty() == expect_empty

    def check_updated(self, phi: logic.Expression,
                      updates: Optional[Dict[str, Union[SparseDFA, str]]] = None,
                      prepared_updates: Optional[Dict[str, SparseDFA]] = None
                      ) -> bool:
        """`check` with temporarily updated relations, as in `evaluate`; used by
        the symbolic layer. Only the emptiness of the automaton is needed, so
        no result automaton is built for a leading quantifier block."""
        phi = optimize_query(phi).simplify()
        self._materialize_for(phi)
        with self._temporary_relations(updates, prepared_updates):
            return self._check_simplified(phi)

    @contextmanager
    def _temporary_relations(self, updates, prepared_updates):
        """Install `updates` / `prepared_updates` for the duration of a query
        (see `evaluate` for their meaning)."""
        updates = dict(updates) if updates else None
        if prepared_updates:
            updates = dict(updates or {})
            for key, dfa in prepared_updates.items():
                updates[key] = pad(dfa, self.padding_symbol).minimize()
            prepared = set(prepared_updates)
        else:
            prepared = set()
        if updates is None:
            yield
            return
        for key in updates:
            if key in prepared:
                continue
            if isinstance(updates[key], str):
                query = optimize_query(logic.Expression.fromstring(updates[key]))
                self._materialize_for(query)  # deferred relations it mentions
                updates[key] = self._prepare_automaton(self._build_automaton(query))
            else:
                updates[key] = self._prepare_automaton(updates[key])
        automata_backup = self.automata
        self.automata = dict(self.automata, **updates)
        try:
            yield
        finally:
            # Restore even if the build raises: otherwise a failed query would
            # leave the spliced relations installed, and every later
            # evaluation would silently answer against them.
            self.automata = automata_backup

    def evaluate(self, phi: Union[str, logic.Expression],
                 updates: Optional[Dict[str, Union[SparseDFA, str]]] = None,
                 prepared_updates: Optional[Dict[str, SparseDFA]] = None) -> SparseDFA:
        """Evaluates a given first-order query on the presented structure. Returns a presentation of the set of all
        satisfying assignments.

        :param phi: the first order formula.
        :param updates: Temporarily update the relations for the evaluation
        :param prepared_updates: like `updates`, for automata already known to
            be restricted to the universe -- results this presentation produced
            itself. They are only re-padded, skipping the domain intersection
            that `_prepare_automaton` would otherwise redo on every tape.
        :returns: The truth value of the formula, if the formula where all free variables are existentially quantified.
        """
        if isinstance(phi, str):
            phi = logic.Expression.fromstring(phi)
        phi = optimize_query(phi)
        self._materialize_for(phi)
        with self._temporary_relations(updates, prepared_updates):
            if len(get_free_elementary_vars(phi)) > 0:
                dfa_phi = unpad(self._build_automaton(phi),
                                self.padding_symbol).minimize()
            else:
                dfa_phi = self._build_automaton(phi)

        return dfa_phi

    def count(self, phi: Union[str, logic.Expression], n_max: int) -> List[int]:
        """Counts the satisfying tuples of `phi` by norm.

        Entry ``n`` is the number of assignments of the free variables of
        `phi` (domain words, *not* equivalence classes: a quotient presentation
        counts representatives) whose longest component has length exactly
        ``n``, for ``n = 0..n_max``. Exact integers. The norm of a tuple (the
        maximum of its component lengths, i.e. the length of its canonical
        convolution) is this library's convention: it extends the element
        length ``‖a‖`` of Blumensath (arXiv:2505.22821, LMCS 22(1), 2026,
        Section 2), whose Def. 3.1 counts elements with ``‖a‖ <= n``, the
        cumulative sum of this count (for a unary relation). He writes ``‖ā‖``
        for tuples (Lemma 5.2) without defining it; ours, the maximum, is the
        length of the convolution (Def. 2.1(a)) and consistent with the paper.
        A sentence has no free variable: its single (empty) tuple has
        norm 0, so the result is ``[1, 0, ...]`` if it holds and all zeros
        otherwise.

        :param phi: the first-order formula.
        :param n_max: the largest norm, ``>= 0``.
        """
        n_max = check_n_max(n_max)
        if isinstance(phi, str):
            phi = logic.Expression.fromstring(phi)
        if not get_free_elementary_vars(phi):
            return [int(self.check(phi))] + [0] * n_max
        return self.count_relation(self.evaluate(phi), n_max)

    def growth(self, phi: Union[str, logic.Expression]):
        """The growth class of the relation defined by `phi`, counted by norm
        as in `count`: ``'finite'``, ``('polynomial', d)`` (the count by norm
        is O(n^d) and the cumulative count Theta(n^(d+1)); the count itself
        can be 0 for infinitely many n when cycles have period > 1) or
        ``'exponential'``. Krieger, Rampersad, Shallit, arXiv:0711.4990
        (an earlier three-author version of the DLT 2008 / IJFCS paper, which
        was not read), Thm. 5 and Section 3.1 (order
        Θ(m^(k-1)), k = most cycles on a start-to-accept path, so our
        ``d = k - 1``; the paper counts words of exactly length m) and
        Section 3.2 after Lemma 8 (the classes r = 0 / 1 / > 1 of the
        spectral radius; Lemma 8 itself is the Θ(r^m m^(d-1)) bound). See
        `growth_class` for the conventions. A sentence is ``'finite'``. Growth only *refutes*
        presentability claims; this method does not decide any.
        """
        if isinstance(phi, str):
            phi = logic.Expression.fromstring(phi)
        if not get_free_elementary_vars(phi):
            return 'finite'
        return self.growth_relation(self.evaluate(phi))

    def _well_formed(self, dfa: SparseDFA) -> SparseDFA:
        """Restrict a relation automaton to the well-formed convolutions of
        tuples of universe words. `evaluate` does not guarantee this: a
        disjunction expands its operands without a domain restriction, so its
        automaton may accept empty components or padding inside a tape."""
        # Tape by tape (U is stored padded): the product stays bounded by the
        # relation instead of building the |U|^k domain product.
        arity = dfa.symbol_arity
        for i in range(arity):
            domain_i = expand(self.automata['U'], new_arity=arity,
                              pos=[i]).minimize()
            dfa = dfa.intersection(domain_i).minimize()
        return dfa

    def count_relation(self, dfa: SparseDFA, n_max: int) -> List[int]:
        """`count` for an already evaluated relation automaton."""
        return count_tuples_by_norm(self._well_formed(dfa), check_n_max(n_max),
                                    self.padding_symbol)

    def growth_relation(self, dfa: SparseDFA):
        """`growth` for an already evaluated relation automaton."""
        return growth_class(canonical(self._well_formed(dfa),
                                      self.padding_symbol))

    def _build_automaton(self, phi: logic.Expression, verbose=False, init=True) -> SparseDFA:
        """
        Creates a padded presentation of the satisfying assignments of phi.

        :param phi: The formula
        :param free_vars: Variable dictionary. All variables that scope the current formula. The result will be
            len(free_vars)-ary. The dictionary maps each variable to it's position in the tuple.
        :return: Padded presentation of the satisfying assignments of phi
        """
        if init:
            if verbose:
                print(f'Building automaton for {str(phi)}')
            return self._build_automaton(phi, verbose=verbose, init=False)

        if isinstance(phi, str):
            phi = logic.Expression.fromstring(phi)

        if isinstance(phi, logic.AllExpression):
            variable = str(phi.variable)
            free_vars = get_free_elementary_vars(phi.term)

            if variable not in free_vars:
                return self._build_automaton(phi.term, verbose=verbose, init=False)

            psi = (phi.term.negate()).simplify()
            dfa_rec = self._build_automaton(psi, verbose=verbose, init=False).minimize()
            pos = free_vars.index(variable)

            if len(free_vars) > 1:
                domain = self._domain_product(len(free_vars) - 1)
                # Projecting the variable out can leave trailing padding: a
                # counterexample y longer than the other tapes makes the
                # projection accept x+padding but not the canonical word x.
                # Normalize as the `exists` branch does before complementing;
                # otherwise the complement accepts x and `all` holds wrongly
                # whenever every counterexample has a longer encoding.
                projected = projection(dfa_rec, pos).minimize()
                projected = pad(unpad(projected, self.padding_symbol).minimize(),
                                self.padding_symbol).minimize()
                result = projected.complement().minimize().intersection(domain).minimize()
            else:
                # A sentence collapses to the all/none marker, which must carry
                # this structure's alphabet: an enclosing connective intersects
                # it with the domain, and a size-1 default would mismatch any
                # product-alphabet presentation.
                result = one(base_alphabet=self.sigma) if dfa_rec.is_empty() \
                    else zero(base_alphabet=self.sigma)

            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result
        elif isinstance(phi, logic.ExistsExpression):
            psi = phi.term
            variable = str(phi.variable)
            free_vars = get_free_elementary_vars(psi)
            dfa_rec = self._build_automaton(psi, verbose=verbose, init=False)

            if variable in free_vars:
                pos = free_vars.index(variable)

                if len(free_vars) > 1:
                    result = projection(dfa_rec, pos).minimize()
                else:
                    if verbose:
                        print(f'{str(phi)}: 1 state')
                    return zero(base_alphabet=self.sigma) if dfa_rec.is_empty() \
                        else one(base_alphabet=self.sigma)
            else:
                result = dfa_rec

            result = pad(unpad(result, self.padding_symbol).minimize(), self.padding_symbol).minimize()

            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result
        elif isinstance(phi, logic.NegatedExpression):
            psi = phi.term
            # Skip double negation
            if isinstance(psi, logic.NegatedExpression):
                return self._build_automaton(psi.term, verbose=verbose, init=False)

            free_vars = get_free_elementary_vars(phi)
            domain = self._domain_product(len(free_vars))
            result = self._build_automaton(psi, verbose=verbose, init=False).complement()
            result = result.intersection(domain).minimize()

            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result
        elif isinstance(phi, logic.AndExpression):
            left = phi.first
            right = phi.second

            free_vars = get_free_elementary_vars(phi)
            free_l = get_free_elementary_vars(left)
            free_r = get_free_elementary_vars(right)

            dfa_l = self._operand_automaton(left, free_l, free_vars, verbose)
            dfa_r = self._operand_automaton(right, free_r, free_vars, verbose)

            result = dfa_l.intersection(dfa_r).minimize()
            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result

        elif isinstance(phi, logic.OrExpression):
            left = phi.first
            right = phi.second

            free_vars = get_free_elementary_vars(phi)
            free_l = get_free_elementary_vars(left)
            free_r = get_free_elementary_vars(right)

            dfa_l = self._operand_automaton(left, free_l, free_vars, verbose)
            dfa_r = self._operand_automaton(right, free_r, free_vars, verbose)

            result = dfa_l.union(dfa_r).minimize()
            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result
        elif isinstance(phi, logic.ImpExpression):
            return self._build_automaton(
                logic.OrExpression(logic.NegatedExpression(phi.first),
                                   phi.second),
                verbose=verbose, init=False)
        elif isinstance(phi, logic.IffExpression):
            return self._build_automaton(
                logic.AndExpression(
                    logic.OrExpression(logic.NegatedExpression(phi.first),
                                       phi.second),
                    logic.OrExpression(logic.NegatedExpression(phi.second),
                                       phi.first)),
                verbose=verbose, init=False)
        elif isinstance(phi, logic.ApplicationExpression):
            R = str(phi.pred)
            variables = get_free_elementary_vars(phi)

            result = expand(
                self.automata[R],
                len(variables),
                [variables.index(v) for v in [str(v) for v in phi.args]]
            ).minimize()

            if verbose:
                print(f'{str(phi)}: {result.num_states} states')
            return result

        raise ValueError(f"Unsupported expression type: {type(phi)}")


class CompiledPresentation(AutomaticPresentation):
    """A presentation whose automata are compiled by a builder function.

    Subclasses set `_BUILD` to that function and declare their vocabulary in
    `default_signature`, so the structure can be constructed with no arguments
    and addressed symbolically with no setup. The builder's automata are
    adopted as they are rather than passed to `AutomaticPresentation.__init__`,
    which would restrict and pad relations the builder already restricted and
    padded.
    """

    #: the builder, as a staticmethod on the subclass
    _BUILD = None

    def __init__(self) -> None:
        built = type(self)._BUILD()
        self.padding_symbol = built.padding_symbol
        self.automata = built.automata
        self.sigma = built.sigma
