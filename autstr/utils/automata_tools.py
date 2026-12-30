import heapq
import numpy as np
from collections import deque
from typing import Callable, Dict, Generator, List, Optional, Set, Tuple
import itertools as it

from autstr.mtbdd import NONE, var_tables
from autstr.sparse_automata import (
    SparseDFA, SparseNFA, _determinize_set_nfa, reduce_set_nfa,
)
from autstr.utils.misc import decode_symbol, encode_symbol, complement




# ====== Helper Functions ======
def _symbol_assignment(symbol: int, arity: int, m: int, bits: int) -> List[int]:
    """The binary variable assignment of a convolution symbol."""
    div, shift = var_tables(arity, m, bits)
    return [int((symbol // div[v]) % m) >> int(shift[v]) & 1
            for v in range(arity * bits)]


def pad(dfa: SparseDFA, padding_symbol: int = -1) -> SparseDFA:
    """Accept the language followed by any number of padding symbols.

    An accepting state may already have a transition on the padding symbol, so
    adding the padding loop makes the automaton nondeterministic: the padding
    symbol now leads both to the original target and into the padding loop.
    Only that one symbol changes, which on the diagrams is a single path
    rewrite; the subset construction then restores determinism.
    """
    arity = dfa.symbol_arity
    base_alphabet = dfa.base_alphabet
    if padding_symbol == -1:
        padding_symbol = sorted(base_alphabet)[0]
    pad_enc = encode_symbol((padding_symbol,) * arity, base_alphabet)

    if dfa.is_empty():
        return dfa

    store = dfa.store
    m, bits = dfa.m, dfa.bits
    n = dfa.num_states
    PAD, DEAD = n, n + 1
    pad_assignment = _symbol_assignment(pad_enc, arity, m, bits)

    subsets: List[int] = []                        # sets of states, as bitsets
    subset_ids: Dict[int, int] = {}

    def subset_id(mask: int) -> int:
        idx = subset_ids.get(mask)
        if idx is None:
            idx = subset_ids[mask] = len(subsets)
            subsets.append(mask)
        return idx

    def singleton(target: int) -> int:
        return subset_id(1 << target)

    singleton_cache: Dict[int, int] = {}
    nodes = []
    for q in range(n):
        node = store.apply1(int(dfa.nodes[q]), singleton, singleton_cache)
        if dfa.is_accepting[q]:
            current = int(store.eval_batch(np.array([node]),
                                           np.array([pad_enc], dtype=np.int64),
                                           arity, m, bits)[0])
            node = store.set_path(node, pad_assignment,
                                  subset_id(subsets[current] | (1 << PAD)))
        nodes.append(node)

    dead = store.const(singleton(DEAD), arity, m, bits)
    nodes.append(store.set_path(dead, pad_assignment, singleton(PAD)))
    nodes.append(dead)

    nfa = SparseNFA(
        n + 2, is_accepting=np.r_[dfa.is_accepting, True, False],
        start_state=dfa.start_state, symbol_arity=arity,
        base_alphabet=base_alphabet,
        nodes=np.array(nodes, dtype=np.int64), subsets=subsets)
    return nfa.determinize()

def unpad(dfa: SparseDFA, padding_symbol: int = -1) -> SparseDFA:
    """Remove trailing padding symbols from accepted words: a state becomes
    accepting iff reading padding from it can reach an accepting state. The
    padding successor is a function, so its orbit is closed by iterative
    doubling; the transition diagrams are untouched."""
    arity = dfa.symbol_arity
    base_alphabet = dfa.base_alphabet
    if padding_symbol == -1:
        padding_symbol = sorted(base_alphabet)[0]
    pad_enc = encode_symbol((padding_symbol,) * arity, base_alphabet)

    pad_next = dfa.store.eval_batch(
        dfa.nodes, np.full(dfa.num_states, pad_enc, dtype=np.int64),
        arity, dfa.m, dfa.bits)

    new_accepting = np.asarray(dfa.is_accepting, dtype=bool).copy()
    steps = 1
    while steps < dfa.num_states:
        new_accepting |= new_accepting[pad_next]
        pad_next = pad_next[pad_next]
        steps *= 2

    return SparseDFA(
        dfa.num_states, is_accepting=new_accepting,
        start_state=dfa.start_state, symbol_arity=arity,
        base_alphabet=base_alphabet, nodes=dfa.nodes).minimize()

def shortlex_order(base_alphabet, padding_symbol) -> SparseDFA:
    """The binary automaton for ``x <= y`` in shortlex order: shorter words
    first, ties broken by the alphabet's own order, trailing padding ignored.

    Shortlex is a well-order, so every non-empty set of elements has a unique
    least member -- which is exactly what picks the canonical representative of
    an equivalence class for a quotient interpretation.
    """
    letters = sorted(base_alphabet)
    frozen = frozenset(base_alphabet)
    pad = padding_symbol
    # Length is the primary key, so a lexicographic verdict on the common
    # prefix stays *provisional* -- a later length difference (one word padding
    # while the other runs on) overrides it. Hence five states, not three:
    # the two provisional verdicts are distinct from the two final ones.
    EQ, XLESS, XGREATER, ACCEPT, REJECT = range(5)
    default = [EQ, XLESS, XGREATER, ACCEPT, REJECT]

    def target(state, a, b):
        if state in (ACCEPT, REJECT):
            return state
        if a == pad and b == pad:                 # both ended: verdict stands
            return state
        if a == pad:                              # x shorter -> x < y, final
            return ACCEPT
        if b == pad:                              # x longer -> x > y, final
            return REJECT
        if state != EQ:                           # lex already decided
            return state
        return XLESS if a < b else XGREATER if a > b else EQ

    symbols = [[] for _ in range(5)]
    targets = [[] for _ in range(5)]
    for state in range(5):
        for a in letters:
            for b in letters:
                t = target(state, a, b)
                if t != default[state]:
                    symbols[state].append(encode_symbol((a, b), frozen))
                    targets[state].append(t)

    width = max(len(row) for row in symbols)
    def pad_row(row):
        return row + [-1] * (width - len(row))
    return SparseDFA(
        num_states=5,
        default_states=np.array(default, dtype=np.int64),
        exception_symbols=np.array([pad_row(r) for r in symbols],
                                   dtype=np.int64),
        exception_states=np.array([pad_row(r) for r in targets],
                                  dtype=np.int64),
        is_accepting=[True, True, False, True, False], start_state=EQ,
        symbol_arity=2, base_alphabet=set(base_alphabet))


def fold_tapes(dfa: SparseDFA, k: int) -> SparseDFA:
    """Group every `k` consecutive tapes of a convolution into one tape over
    the product alphabet Sigma^k.

    An automaton reading ``k * r`` tapes over Sigma becomes one reading ``r``
    tapes whose letters are k-tuples -- the fold that turns the many-tape
    output of a k-dimensional interpretation into a structure whose elements
    are k-tuples. The diagram is unchanged in spirit (no state is added); only
    the alphabet is regrouped, and lexicographic tuple order matches
    `encode_symbol`, so membership lines up.
    """
    import itertools
    if dfa.symbol_arity % k:
        raise ValueError(
            f"arity {dfa.symbol_arity} is not a multiple of k={k}")
    store = dfa.store
    product_alphabet = set(
        itertools.product(sorted(dfa.base_alphabet_frozen), repeat=k))
    nodes = [store.fold_tapes(int(node), dfa.symbol_arity, dfa.m, dfa.bits, k)
             for node in dfa.nodes.tolist()]
    return SparseDFA(
        dfa.num_states, is_accepting=dfa.is_accepting,
        start_state=dfa.start_state,
        symbol_arity=dfa.symbol_arity // k,
        base_alphabet=product_alphabet,
        nodes=np.array(nodes, dtype=np.int64))


def canonical(dfa: SparseDFA, padding_symbol: int = -1) -> SparseDFA:
    """Keep only the canonical convolution of each tuple: words in which no
    position is padding on *every* tape.

    `pad` and `unpad` deliberately leave the all-padding self-loops in place,
    so a relation automaton accepts every tuple in infinitely many spellings --
    the convolution followed by any number of all-padding columns. That is
    invisible to membership and to enumeration (`iterate_language` skips the
    all-padding symbol), but it makes every non-empty relation look infinite to
    a word-level cycle test. Restricting to canonical words first is what makes
    finiteness and counting questions about *tuples* rather than about words.
    """
    arity = dfa.symbol_arity
    base_alphabet = dfa.base_alphabet
    if padding_symbol == -1:
        padding_symbol = sorted(base_alphabet)[0]
    pad_enc = encode_symbol((padding_symbol,) * arity, base_alphabet)

    # State 0 accepts anything until the all-padding symbol drops it into the
    # non-accepting sink 1.
    no_padding = SparseDFA(
        num_states=2,
        default_states=np.array([0, 1], dtype=np.int64),
        exception_symbols=np.array([[pad_enc], [-1]], dtype=np.int64),
        exception_states=np.array([[1], [-1]], dtype=np.int64),
        is_accepting=np.array([True, False], dtype=bool),
        start_state=0,
        symbol_arity=arity,
        base_alphabet=base_alphabet,
    )
    return dfa.intersection(no_padding).minimize()


def product(dfa: SparseDFA, n: int) -> SparseDFA:
    """Create the n-fold Cartesian product of the automaton's language."""
    if n == 0:
        return one()
    if n == 1:
        return dfa
    else:
        result = dfa
        for _ in range(n-1):
            result = stack(result, dfa)
        return result

def stack(dfa1: SparseDFA, dfa2: SparseDFA) -> SparseDFA:
    """
    Creates a stacked automaton that recognizes the concatenation of two relations
    without explicitly generating all possible symbols.
    
    The new automaton accepts tuples (x1,...,xk,y1,...,yl) where:
        (x1,...,xk) is accepted by dfa1 and 
        (y1,...,yl) is accepted by dfa2
        
    Args:
        dfa1: First automaton of arity k
        dfa2: Second automaton of arity l
        
    Returns:
        SparseDFA of arity k+l recognizing the stacked relation
    """
    # Validate common base alphabet
    if dfa1.base_alphabet != dfa2.base_alphabet:
        raise ValueError("Automata must have the same base alphabet")
    
    dfa1 = pad(dfa1)
    dfa2 = pad(dfa2)
    
    # Get arities
    k = dfa1.symbol_arity
    l = dfa2.symbol_arity
    arity = k + l
    base_alphabet = dfa1.base_alphabet
    
    # Create product states
    n1 = dfa1.num_states
    n2 = dfa2.num_states
    num_states = n1 * n2
    
    # On-the-fly construction: only generate reachable states
    start_pair = (dfa1.start_state, dfa2.start_state)
    queue = deque([start_pair])
    state_map = {start_pair: 0}
    
    new_default_states_list = []
    new_exception_symbols_list = []
    new_exception_states_list = []
    new_is_accepting_list = []
    
    # Helper function to split symbol
    def split_symbol(full_symbol_enc):
        """Split encoded symbol into two components"""
        full_tuple = decode_symbol(full_symbol_enc, arity, base_alphabet)
        s1_tuple = full_tuple[:k]
        s2_tuple = full_tuple[k:]
        s1_enc = encode_symbol(s1_tuple, base_alphabet)
        s2_enc = encode_symbol(s2_tuple, base_alphabet)
        return s1_enc, s2_enc
    
    # Build product automaton
    idx_counter = 0
    while queue:
        current_pair = queue.popleft()
        i, j = current_pair
        current_idx = state_map[current_pair]
        
        # Add acceptance status
        new_is_accepting_list.append(bool(dfa1.is_accepting[i]) and bool(dfa2.is_accepting[j]))
        
        # Collect all unique symbols that cause an exception in either DFA
        # or are part of the full alphabet
        all_relevant_symbols = set()
        
        # Add symbols that are exceptions in dfa1
        for pos1 in range(dfa1.max_exceptions):
            s1_enc = int(dfa1.exception_symbols[i, pos1])
            if s1_enc == -1:
                continue
            # Generate corresponding symbols for the full arity
            for symbol_char in base_alphabet:
                base_tuple = decode_symbol(s1_enc, k, base_alphabet)
                full_tuple = base_tuple + (symbol_char,) * l
                full_enc = encode_symbol(full_tuple, base_alphabet)
                all_relevant_symbols.add(full_enc)
        
        # Add symbols that are exceptions in dfa2
        for pos2 in range(dfa2.max_exceptions):
            s2_enc = int(dfa2.exception_symbols[j, pos2])
            if s2_enc == -1:
                continue
            # Generate corresponding symbols for the full arity
            for symbol_char in base_alphabet:
                base_tuple = decode_symbol(s2_enc, l, base_alphabet)
                full_tuple = (symbol_char,) * k + base_tuple
                full_enc = encode_symbol(full_tuple, base_alphabet)
                all_relevant_symbols.add(full_enc)
        
        # Add all symbols from the combined alphabet to ensure all transitions are considered
        for symbol_tuple_chars in it.product(sorted(base_alphabet), repeat=arity):
            all_relevant_symbols.add(encode_symbol(symbol_tuple_chars, base_alphabet))

        # Determine default transition for the product state
        # The default transition for the product automaton is formed by the default transitions
        # of the individual automata.
        def_i = int(dfa1.default_states[i])
        def_j = int(dfa2.default_states[j])
        default_target_pair = (def_i, def_j)
        
        if default_target_pair not in state_map:
            state_map[default_target_pair] = len(state_map)
            queue.append(default_target_pair)
        new_default_states_list.append(state_map[default_target_pair])
        
        # Process exceptions for the current product state
        current_exceptions_symbols = []
        current_exceptions_states = []
        
        for full_enc in sorted(list(all_relevant_symbols)): # Sort for deterministic output
            s1_enc, s2_enc = split_symbol(full_enc)
            
            next_i = int(dfa1.transition(i, s1_enc))
            next_j = int(dfa2.transition(j, s2_enc))
            next_pair = (next_i, next_j)
            
            # Only add as an exception if it deviates from the default transition
            if next_pair != default_target_pair:
                if next_pair not in state_map:
                    state_map[next_pair] = len(state_map)
                    queue.append(next_pair)
                current_exceptions_symbols.append(full_enc)
                current_exceptions_states.append(state_map[next_pair])
        
        new_exception_symbols_list.append(current_exceptions_symbols)
        new_exception_states_list.append(current_exceptions_states)
        
        idx_counter += 1

    # Pad exceptions to uniform length
    num_new_states = len(state_map)
    max_exceptions = max(len(ex) for ex in new_exception_symbols_list) if new_exception_symbols_list else 0
    padded_ex_syms = np.full((num_new_states, max_exceptions), -1, dtype=np.int32)
    padded_ex_states = np.full((num_new_states, max_exceptions), -1, dtype=np.int32)

    for i in range(num_new_states):
        syms = new_exception_symbols_list[i]
        states = new_exception_states_list[i]
        if syms:
            padded_ex_syms[i, :len(syms)] = syms
            padded_ex_states[i, :len(states)] = states

    # Create and return the stacked automaton
    return SparseDFA(
        num_states=num_new_states,
        default_states=np.array(new_default_states_list, dtype=np.int32),
        exception_symbols=padded_ex_syms,
        exception_states=padded_ex_states,
        is_accepting=np.array(new_is_accepting_list, dtype=bool),
        start_state=0, # Start state is always 0 in the new mapping
        symbol_arity=arity,
        base_alphabet=base_alphabet
    )

def projection(dfa: SparseDFA, i: int) -> SparseDFA:
    """Existentially quantify tape i.

    The projected transition of a state is the union of the m cofactors of its
    diagram on tape i's variable block — a diagram over *sets* of states — and
    the subset construction then folds those over the members of each subset.
    Neither the source nor the projected alphabet is ever enumerated.

    Quantifying a tape coarsens the dynamics, so the resulting NFA is pruned
    and quotiented by forward bisimulation (`reduce_set_nfa`) before it is
    determinized: even a minimal source DFA usually has bisimilar states once
    a tape is existentially quantified, and every merged pair halves a
    dimension of the subset space.
    """
    arity = dfa.symbol_arity
    if arity < 2:
        raise ValueError("cannot project the only tape")
    store = dfa.store
    m, bits = dfa.m, dfa.bits
    new_arity = arity - 1

    subsets: List[int] = []                        # sets of states, as bitsets
    subset_ids: Dict[int, int] = {}

    def subset_id(mask: int) -> int:
        idx = subset_ids.get(mask)
        if idx is None:
            idx = subset_ids[mask] = len(subsets)
            subsets.append(mask)
        return idx

    def singleton(target: int) -> int:
        return subset_id(1 << target)

    def union(a: int, b: int) -> int:
        if a == NONE or b == NONE:
            return NONE
        return subset_id(subsets[a] | subsets[b])

    # drop tape i's variable block; the tapes below it move up one block
    varmap = [(v // bits - (1 if v // bits > i else 0)) * bits + v % bits
              for v in range(arity * bits)]
    singleton_cache: Dict[int, int] = {}
    union_cache: Dict[int, int] = {}
    rename_cache: Dict[int, int] = {}

    set_nodes = np.empty(dfa.num_states, dtype=np.int64)
    for q in range(dfa.num_states):
        node = store.apply1(int(dfa.nodes[q]), singleton, singleton_cache)
        node = store.quantify_letter(node, i, m, bits, union, union_cache)
        set_nodes[q] = store.rename(node, varmap, rename_cache)

    reduced = reduce_set_nfa(store, set_nodes, subsets, dfa.is_accepting,
                             dfa.start_state, new_arity, m, bits)
    if reduced is None:
        return SparseDFA(1, is_accepting=[False], start_state=0,
                         symbol_arity=new_arity,
                         base_alphabet=dfa.base_alphabet,
                         nodes=np.array([store.const(0, new_arity, m, bits)]))
    nodes, new_subsets, new_ids, accepting, start = reduced
    return _determinize_set_nfa(store, nodes, new_subsets, new_ids, accepting,
                                start, new_arity, m, bits, dfa.base_alphabet)


def expand(dfa, new_arity: int, pos: List[int]) -> SparseDFA:
    """Expand a DFA of arity k to new_arity by placing original tape t at new
    position pos[t]; the remaining positions accept any symbol.

    This is a variable renaming on the transition diagrams: the new tapes'
    variables simply do not occur. Repeated entries in `pos` identify tapes,
    which restricts the relation to their diagonal.
    """
    store = dfa.store
    m, bits = dfa.m, dfa.bits
    varmap = [pos[v // bits] * bits + v % bits
              for v in range(dfa.symbol_arity * bits)]
    valid = store.const(0, new_arity, m, bits)

    def keep_valid(target: int, ok: int) -> int:
        # the new tapes are unconstrained by the source, so their invalid
        # binary codes must be excluded explicitly
        return NONE if (target == NONE or ok == NONE) else target

    rename_cache: Dict[int, int] = {}
    mask_cache: Dict[int, int] = {}
    nodes = [store.apply2(store.rename(int(node), varmap, rename_cache),
                          valid, keep_valid, mask_cache)
             for node in dfa.nodes.tolist()]

    return SparseDFA(
        dfa.num_states, is_accepting=dfa.is_accepting,
        start_state=dfa.start_state, symbol_arity=new_arity,
        base_alphabet=dfa.base_alphabet,
        nodes=np.array(nodes, dtype=np.int64))


# We'll define a custom heap structure for length-lexicographic ordering
class LengthLexHeap:
    def __init__(self):
        self.heap = []
        
    def push(self, item):
        # item: (word_tuple, state)
        # word_tuple is tuple of strings
        # Priority: 1. Total length (sum of lengths), 2. Lex order
        total_length = max(len(comp) for comp in item[0])
        heapq.heappush(self.heap, (total_length, item[0], item[1]))
        
    def pop(self):
        _, word, state = heapq.heappop(self.heap)
        return (word, state)
        
    def __len__(self):
        return len(self.heap)

def iterate_language(dfa: SparseDFA, decoder: Callable = None, 
                    backward: bool = False, padding_symbol: int = -1) -> Generator:
    """
    Generator over the language of a SparseDFA. Yields words in length-lexicographic order.
    Note: The algorithm assumes minimality and optimal sparsity of the automaton.

    :param dfa: Sparse automaton
    :param decoder: Function to decode words to Python objects
    :param backward: If True, generate words in reverse order
    :param padding_symbol: Integer representing padding symbol
    :return: Generator of words (or decoded objects)
    """
    successors = {q: dfa.successors(q) for q in range(dfa.num_states)}
    nonempty = {q for q in range(dfa.num_states) if len(successors[q]) > 0 or q not in successors[q]}

    arity = dfa.symbol_arity
    
    # Build reversed transitions: state -> symbol -> set of previous states
    rev_transitions = {}
    for state in range(dfa.num_states):
        rev_transitions[state] = {}


    start_set = {dfa.start_state}
    final_set = set(np.flatnonzero(dfa.is_accepting).tolist())

    # Initialize heap with starting states
    heap = LengthLexHeap()
    for state in start_set:
        if state in nonempty:
            # One tape per argument, each a tuple of letters. Letters are
            # kept as they are rather than concatenated into a string: an
            # interpreted structure's alphabet is a product alphabet, whose
            # letters are themselves tuples, and str() would flatten them
            # into unparseable text.
            heap.push((tuple([() for _ in range(arity)]), state))

    def cat(word, symbol):
        """Extend a tape by one letter, on the side we are building from."""
        if backward:
            return (symbol,) + word
        else:
            return word + (symbol,)
        
    def push(heap, word_tuple, sym_enc, next_state):
        """Push a new word onto the heap with the given extension symbol and next state."""
        if encode_symbol((padding_symbol,) * arity, dfa.base_alphabet) == sym_enc:
            # Skip padding symbols
            return
        # Decode symbol
        symbol_tuple = decode_symbol(sym_enc, arity, dfa.base_alphabet)

        # Create new word components
        new_components = []
        for comp, sym in zip(word_tuple, symbol_tuple):
            if sym == padding_symbol:
                # Keep component unchanged
                new_components.append(comp)
            else:
                # Prepend symbol to component
                new_components.append(cat(comp, sym))

        new_word_tuple = tuple(new_components)

        # Add to heap
        heap.push((new_word_tuple, next_state))

    # Main loop
    visited_words = set()
    while heap:
        word_tuple, state = heap.pop()
        
        # Skip duplicates
        word_key = (state, word_tuple)
        if word_key in visited_words:
            continue
        visited_words.add(word_key)
        
        # Check if we've reached a final state
        if state in final_set:
            if decoder:
                yield decoder(word_tuple)
            else:
                yield word_tuple
        
        # process transitions
        ex_mask = dfa.exception_symbols[state] != -1
        ex_symbols = dfa.exception_symbols[state, ex_mask]
        ex_states = dfa.exception_states[state, ex_mask]
        for sym_enc, next_state in zip(ex_symbols, ex_states):
            sym_enc, next_state = int(sym_enc), int(next_state)
            if next_state not in nonempty:
                continue
            
            push(heap, word_tuple, sym_enc, next_state)
        
        default = int(dfa.default_states[state])
        if default in nonempty:
            # get all non-exception symbols
            default_symbols = complement(ex_symbols, 0, len(dfa.base_alphabet)**dfa.symbol_arity - 1)
            for sym_enc in default_symbols:
                push(heap, word_tuple, sym_enc, default)





def _transition_counts(dfa: SparseDFA) -> List[Dict[int, int]]:
    """For each state, the map target -> number of letters (convolution
    symbols) leading there, read off the dense next-state table.

    Every code below ``m ** arity`` is a genuine convolution symbol (the
    table has no invalid codes; codes that the diagrams' bit encoding could
    produce beyond ``m`` per tape are never enumerated), so the counts are
    exact. Raises ``ValueError`` when the table would exceed
    `SparseDFA.dense_next`'s size limit (about 16.7 million entries).
    """
    table = dfa.dense_next()
    counts: List[Dict[int, int]] = []
    for q in range(dfa.num_states):
        targets, mult = np.unique(table[q], return_counts=True)
        counts.append({int(t): int(c) for t, c in zip(targets, mult) if t >= 0})
    return counts


def check_n_max(n_max) -> int:
    """Validate the largest norm/length of a count: a non-negative ``int``
    (not a ``bool``, not a float)."""
    if isinstance(n_max, bool) or not isinstance(n_max, (int, np.integer)):
        raise ValueError(f"n_max must be an int, got {n_max!r}")
    if n_max < 0:
        raise ValueError(f"n_max must be non-negative, got {n_max}")
    return int(n_max)


def count_by_length(dfa: SparseDFA, n_max: int) -> List[int]:
    """The number of accepted words of each length ``0..n_max`` of the
    language of `dfa`, by dynamic programming over the letter-transition
    counts of the diagrams. Exact Python integers (no overflow).

    A word is a sequence of convolution symbols, so for a relation automaton
    this counts *spellings*; use `count_tuples_by_norm` to count tuples.
    Own construction (the standard transfer-matrix count of a regular
    language; see Krieger, Rampersad, Shallit, "Finding the growth rate of a
    regular language in polynomial time", arXiv:0711.4990 (2007), for the
    growth classes of these sequences).

    :param dfa: the automaton.
    :param n_max: largest length, ``>= 0``.
    :return: a list ``c`` with ``c[n]`` the number of accepted words of
        length ``n``.
    :raises ValueError: for negative `n_max`, or when the automaton is too
        wide for its dense transition table.
    """
    n_max = check_n_max(n_max)
    counts = _transition_counts(dfa)
    accepting = [bool(a) for a in dfa.is_accepting]
    # Paths into states that cannot reach acceptance never contribute; drop
    # them so that dead sinks do not accumulate huge big-integer counts.
    useful = _useful_states(dfa, counts)
    if dfa.start_state not in useful:
        return [0] * (n_max + 1)
    counts = [{t: m for t, m in counts[q].items() if t in useful}
              if q in useful else {} for q in range(dfa.num_states)]
    # paths[q] = number of words of the current length leading start -> q
    paths = {dfa.start_state: 1}
    result = []
    for n in range(n_max + 1):
        result.append(sum(c for q, c in paths.items() if accepting[q]))
        if n == n_max:
            break
        nxt: Dict[int, int] = {}
        for q, c in paths.items():
            for t, mult in counts[q].items():
                nxt[t] = nxt.get(t, 0) + c * mult
        paths = nxt
    return result


def _useful_states(dfa: SparseDFA, counts: List[Dict[int, int]]) -> Set[int]:
    """States that are reachable from the start and can reach acceptance."""
    reachable = {dfa.start_state}
    stack = [dfa.start_state]
    reverse: Dict[int, Set[int]] = {q: set() for q in range(dfa.num_states)}
    while stack:
        q = stack.pop()
        for t in counts[q]:
            reverse[t].add(q)
            if t not in reachable:
                reachable.add(t)
                stack.append(t)
    co = {q for q in reachable if dfa.is_accepting[q]}
    stack = list(co)
    while stack:
        q = stack.pop()
        for p in reverse[q]:
            if p in reachable and p not in co:
                co.add(p)
                stack.append(p)
    return co


def _strongly_connected_components(nodes: Set[int],
                                   graph: Dict[int, Set[int]]) -> List[List[int]]:
    """Tarjan's algorithm, iterative. Components come out in reverse
    topological order (a component before every component that reaches it)."""
    index: Dict[int, int] = {}
    low: Dict[int, int] = {}
    on_stack: Set[int] = set()
    stack: List[int] = []
    components: List[List[int]] = []
    counter = 0
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(sorted(graph[root])))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            v, it_v = work[-1]
            advanced = False
            for w in it_v:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(sorted(graph[w]))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                components.append(comp)
    return components


def growth_class(dfa: SparseDFA):
    """The growth class of the number of accepted words of length n.

    Returns ``'finite'`` (finitely many words), ``('polynomial', d)`` (the
    count is O(n^d), ``d >= 0``, and the cumulative count up to n is
    Theta(n^(d+1)); the count itself can vanish for infinitely many n when the
    cycles have period > 1, e.g. ``(aa)*``) or ``'exponential'``. After trimming to
    useful states (reachable and co-reachable), the language has polynomial
    growth iff every strongly connected component that contains a cycle is a
    single simple cycle (every state has exactly one letter leading inside
    the component); the degree is the maximal number of such cyclic
    components on a path from the start to an accepting state, minus one.
    Sources and conventions. Krieger, Rampersad, Shallit, "Finding the growth
    rate of a regular language in polynomial time", arXiv:0711.4990 (2007; an
    earlier three-author version, the DLT 2008 / IJFCS 2010 paper of
    Gawrychowski, Krieger, Rampersad, Shallit extends it and was not read):
    growth is the number of words of
    length *exactly* m; for a trim DFA (every state reachable and
    co-reachable, Section 2) of polynomial growth the order is
    Theta(m^(k-1)) with k the maximal number of cycles on a path from the
    start to an accepting state (Thm 5, Section 3.1), which is our degree
    ``d = k - 1``. The paper states Theta(m^(k-1)) without qualification; for
    the count of words of exactly length m this holds in general only as an
    upper bound, since the count can vanish at infinitely many m (``(aa)*``
    with only the start state accepting). So we state O(n^d) for the count
    by length and Theta(n^(d+1)) for the cumulative count. The paper does not state
    "polynomial iff every cyclic SCC is a simple cycle" as such: it derives
    disjoint simple cycles from commutativity of each L_q (Lemmas 3, 4);
    the SCC formulation is ours (a standard equivalent; the tests check it
    against the spectral radius of the transition matrix), and
    `growth_class` trims first. The three classes come from
    the spectral radius r = 0 / 1 / > 1 (Section 3.2 after Lemma 8, Lemma 8
    being the Theta(r^m m^(d-1)) bound with d the dominating Jordan block).
    Blumensath, "Simple Classes of Automatic Structures", LMCS 22(1), 2026,
    arXiv:2505.22821, Def. 3.1 defines polynomial growth *cumulatively*
    (words of length <= n bounded by a polynomial); a count by length that is
    O(n^d) gives a cumulative count O(n^(d+1)), the same notion.

    :param dfa: the automaton (for a relation use `AutomaticPresentation.growth`,
        which first restricts to canonical convolutions).
    :return: ``'finite'``, ``('polynomial', degree)`` or ``'exponential'``.
    """
    counts = _transition_counts(dfa)
    useful = _useful_states(dfa, counts)
    if not useful:
        return 'finite'
    graph = {q: {t for t in counts[q] if t in useful} for q in useful}
    components = _strongly_connected_components(useful, graph)
    comp_of = {q: i for i, comp in enumerate(components) for q in comp}
    cyclic = []
    for i, comp in enumerate(components):
        is_cyclic = len(comp) > 1 or comp[0] in graph[comp[0]]
        cyclic.append(is_cyclic)
        if is_cyclic:
            for q in comp:
                inside = sum(mult for t, mult in counts[q].items()
                             if t in useful and comp_of[t] == i)
                if inside != 1:
                    return 'exponential'
    # longest path in the condensation, counting cyclic components; Tarjan
    # emits successors first, so one pass in emission order suffices
    best = [0] * len(components)
    for i, comp in enumerate(components):
        tail = max((best[comp_of[t]] for q in comp for t in graph[q]
                    if comp_of[t] != i), default=0)
        best[i] = tail + (1 if cyclic[i] else 0)
    depth = best[comp_of[dfa.start_state]]
    return 'finite' if depth == 0 else ('polynomial', depth - 1)


def count_tuples_by_norm(dfa: SparseDFA, n_max: int,
                         padding_symbol: int = -1) -> List[int]:
    """The number of tuples of a padded relation automaton whose longest
    component has length ``n``, for ``n = 0..n_max``.

    A tuple has exactly one canonical convolution (no column that is padding
    on every tape), of length equal to its longest component, so the count is
    that of the accepted canonical words (`canonical`) of each length. This
    assumes the automaton accepts only well-formed convolutions of domain
    tuples (padding only as a suffix of each tape). The automata returned by
    `AutomaticPresentation.evaluate` do not guarantee that (a disjunction
    expands its operands without a domain restriction), so
    `AutomaticPresentation.count` intersects with the padded domain product
    first.
    The norm of a tuple (longest component, counted for exactly ``n``) is this
    library's convention. Blumensath, arXiv:2505.22821 (LMCS 22(1), 2026),
    defines only the length ``‖a‖`` of a single element (Section 2, after
    Def. 2.1) and counts elements with ``‖a‖ <= n`` (Def. 3.1, the cumulative
    sum of this result). He writes ``‖ā‖`` for tuples (Lemma 5.2) without
    defining it; the maximum of the component lengths, the convolution length
    of Def. 2.1(a) (``max |w_i|``), is the reading consistent with the paper
    (its proofs combine lengths with ``max``) and is our convention; a sum
    norm would give other counts.
    """
    return count_by_length(canonical(dfa, padding_symbol), n_max)


def permute_tapes(dfa: SparseDFA, perm: List[int]) -> SparseDFA:
    """Reorder the tapes of a multi-tape automaton: tape t of the result is
    tape perm[t] of the input — a permutation of the variable blocks."""
    k = dfa.symbol_arity
    if sorted(perm) != list(range(k)):
        raise ValueError(f"perm must be a permutation of range({k})")
    inverse = [0] * k
    for new_tape, old_tape in enumerate(perm):
        inverse[old_tape] = new_tape
    bits = dfa.bits
    varmap = [inverse[v // bits] * bits + v % bits for v in range(k * bits)]
    cache: Dict[int, int] = {}
    nodes = [dfa.store.rename(int(node), varmap, cache)
             for node in dfa.nodes.tolist()]
    return SparseDFA(
        dfa.num_states, is_accepting=dfa.is_accepting,
        start_state=dfa.start_state, symbol_arity=k,
        base_alphabet=dfa.base_alphabet,
        nodes=np.array(nodes, dtype=np.int64))


def word_automaton(word: List, base_alphabet: Set, padding_symbol=None) -> SparseDFA:
    """Automaton accepting exactly the given word, optionally followed by
    trailing padding symbols.

    :param word: sequence of symbols from base_alphabet
    :param base_alphabet: the base alphabet
    :param padding_symbol: if given, accept word followed by any number of
        padding symbols
    :return: SparseDFA of arity 1 recognizing {word}·{pad}*
    """
    n = len(word)
    # States 0..n-1 read the word, n accepts (with optional pad loop), n+1 dead
    num_states = n + 2
    dead = n + 1

    max_exc = 1
    default_states = np.full(num_states, dead, dtype=np.int32)
    exception_symbols = np.full((num_states, max_exc), -1, dtype=np.int32)
    exception_states = np.full((num_states, max_exc), -1, dtype=np.int32)

    for i, symbol in enumerate(word):
        exception_symbols[i, 0] = encode_symbol((symbol,), base_alphabet)
        exception_states[i, 0] = i + 1

    if padding_symbol is not None:
        exception_symbols[n, 0] = encode_symbol((padding_symbol,), base_alphabet)
        exception_states[n, 0] = n

    is_accepting = np.zeros(num_states, dtype=bool)
    is_accepting[n] = True

    return SparseDFA(
        num_states=num_states,
        default_states=default_states,
        exception_symbols=exception_symbols,
        exception_states=exception_states,
        is_accepting=is_accepting,
        start_state=0,
        symbol_arity=1,
        base_alphabet=base_alphabet
    )


def lsbf_Z_automaton(z: int) -> SparseDFA:
    """
    Creates a SparseDFA for LSB-first representation of integer z with sign bit
    and padding. Alphabet encoding::

        "*" = 0
        "0" = 1
        "1" = 2
    """
    # Handle special case for zero
    if z == 0:
        return SparseDFA(
            num_states=4,
            default_states=np.array([3, 3, 3, 3], dtype=np.int32),
            exception_symbols=np.array([[1], [1], [0], [-1]], dtype=np.int32),  # "0"=1, "*"=0
            exception_states=np.array([[1], [2], [2], [-1]], dtype=np.int32),
            is_accepting=np.array([False, False, True, False]),
            start_state=0,
            symbol_arity=1,
            base_alphabet={"*", "0", "1"}  # "*"=0, "0"=1, "1"=2
        )
    
    # Determine sign and magnitude
    sign_symbol = 1 if z >= 0 else 2  # "0"=1 for positive, "1"=2 for negative
    magnitude = abs(z)
    
    # Convert to LSB-first bits (without trailing zeros)
    bits = []
    while magnitude:
        bits.append(2 if magnitude & 1 else 1)  # 1→"0"=1, 2→"1"=2
        magnitude >>= 1
    
    # Create representation: [sign_symbol] + bits (LSB first)
    rep = [sign_symbol] + bits
    n = len(rep)
    
    # States: 
    # 0 to n-1: processing representation
    # n: accepting state (after full representation)
    # n+1: dead state
    num_states = n + 2
    
    # Create arrays with vectorized operations
    default_states = np.full(num_states, n+1, dtype=np.int32)  # Default to dead state

    # Exception symbols: rep for states 0..n-1, 0 ('*') for state n
    exception_symbols = np.full((num_states, 1), -1, dtype=np.int32)
    exception_symbols[:n, 0] = rep
    exception_symbols[n, 0] = 0  # '*' for accepting state

    # Exception states: next state for representation, self for padding
    exception_states = np.full((num_states, 1), -1, dtype=np.int32)
    exception_states[:n, 0] = np.arange(1, n+1)
    exception_states[n, 0] = n  # loop in accepting state

    # Accepting state is state n
    is_accepting = np.zeros(num_states, dtype=bool)
    is_accepting[n] = True
    
    return SparseDFA(
        num_states=num_states,
        default_states=default_states,
        exception_symbols=exception_symbols,
        exception_states=exception_states,
        is_accepting=is_accepting,
        start_state=0,
        symbol_arity=1,
        base_alphabet={"*", "0", "1"}  # "*"=0, "0"=1, "1"=2
    )

def partial_dfa(base_alphabet: Set, arity: int,
                transitions: Dict[str, Dict[tuple, str]],
                initial: str, final: Set[str]) -> SparseDFA:
    """A DFA over `arity` tapes from a *partial* transition table.

    Every symbol tuple a state does not list goes to a rejecting sink, which is
    what an automaton authored by hand almost always wants: the interesting
    transitions are few and the alphabet — a product of k copies of the base —
    is large, so spelling the table out in full costs ``|Σ|^k`` entries per
    state to say "reject" over and over.

    :param base_alphabet: the base alphabet, padding symbol included.
    :param arity: number of tapes; the automaton reads `arity`-tuples.
    :param transitions: ``{state: {symbol tuple: target state}}``. Its keys are
        the states, in the order they are numbered.
    :param initial: the start state.
    :param final: the accepting states.
    :return: a minimized `SparseDFA`.
    """
    states = list(transitions)
    if initial not in states:
        raise ValueError(f"the start state {initial!r} has no row in the table")
    unknown = {target for row in transitions.values() for target in row.values()}
    unknown |= set(final)
    unknown -= set(states)
    if unknown:
        raise ValueError(f"states without a row in the table: {sorted(unknown)}")

    sink = len(states)                       # the implicit rejecting state
    index = {state: i for i, state in enumerate(states)}
    rows = [sorted((encode_symbol(symbol, base_alphabet), index[target])
                   for symbol, target in transitions[state].items())
            for state in states]
    width = max([len(row) for row in rows], default=0)

    exception_symbols = np.full((sink + 1, width), -1, dtype=np.int32)
    exception_states = np.full((sink + 1, width), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        exception_symbols[i, :len(row)] = [symbol for symbol, _ in row]
        exception_states[i, :len(row)] = [target for _, target in row]

    is_accepting = np.zeros(sink + 1, dtype=bool)
    for state in final:
        is_accepting[index[state]] = True

    return SparseDFA(
        num_states=sink + 1,
        default_states=np.full(sink + 1, sink, dtype=np.int32),
        exception_symbols=exception_symbols,
        exception_states=exception_states,
        is_accepting=is_accepting,
        start_state=index[initial],
        symbol_arity=arity,
        base_alphabet=set(base_alphabet),
    ).minimize()


# --------------------------------------------------------------------------
# Basic automata the constructions above build on: fixed and relative word
# lengths, and the two constant languages.
# --------------------------------------------------------------------------

def length_automaton(n: int, base_alphabet: Set[int]) -> SparseDFA:
    """
    Creates an automaton that recognizes all words over base_alphabet with length exactly n.

    :param n: The exact word length
    :param base_alphabet: Set of integer symbols
    :return: SparseDFA recognizing words of length n
    """
    # States: 0 (start), 1, 2, ..., n (accepting), n+1 (dead)
    num_states = n + 2
    # Default transitions: move to next state or dead state
    default_states = np.array([i + 1 for i in range(n)] + [n + 1, n + 1], dtype=np.int32)
    # No exceptions needed (same behavior for all symbols)
    exception_symbols = np.full((num_states, 0), -1, dtype=np.int32)
    exception_states = np.full((num_states, 0), -1, dtype=np.int32)
    # Only state n is accepting
    is_accepting = np.array([False] * n + [True, False])
    start_state = 0

    return SparseDFA(
        num_states=num_states,
        default_states=default_states,
        exception_symbols=exception_symbols,
        exception_states=exception_states,
        is_accepting=is_accepting,
        start_state=start_state,
        symbol_arity=1,
        base_alphabet=base_alphabet
    )

def k_longer_automaton(k: int, r: int, base_alphabet: Set[int], padding_symbol: int) -> SparseDFA:
    """
    Creates an automaton recognizing (r+1)-tuples where the last word is at least k letters 
    longer than the other r words.

    :param k: Minimal length difference
    :param r: Number of reference words
    :param base_alphabet: Set of integer symbols
    :param padding_symbol: Padding symbol integer
    :return: SparseDFA for the k-longer condition
    """
    # State mapping: [-1, 0, 1, ..., k] -> [0, 1, 2, ..., k+1]
    state_mapping = {s: i for i, s in enumerate(range(-1, k+1))}
    num_states = len(state_mapping)
    sorted_alphabet = sorted(base_alphabet)
    arity = r + 1
    
    # Precompute all symbol tuples and their encodings
    symbol_tuples = list(it.product(sorted_alphabet, repeat=arity))
    symbol_encodings = [encode_symbol(t, base_alphabet) for t in symbol_tuples]
    
    # Initialize DFA components
    default_states = np.full(num_states, state_mapping[-1], dtype=np.int32)  # Default to dead state
    exception_list = [[] for _ in range(num_states)]
    
    # Build transitions
    for state in range(-1, k+1):
        state_idx = state_mapping[state]
        for t, enc in zip(symbol_tuples, symbol_encodings):
            # Compute next state
            if state == -1:
                next_state = -1  # Stay in dead state
            else:
                if all(x == padding_symbol for x in t[:-1]) and t[-1] != padding_symbol:
                    next_state = min(state + 1, k)  # Count extra length
                elif t[-1] == padding_symbol:
                    next_state = -1  # Reject if padding the last word
                elif state == 0:
                    next_state = 0  # Wait for other words to end
                else:
                    next_state = -1  # Reject otherwise
            
            next_state_idx = state_mapping[next_state]
            if next_state_idx != state_mapping[-1]:
                exception_list[state_idx].append((enc, next_state_idx))
    
    # Find max exceptions needed
    max_exceptions = max(len(ex_list) for ex_list in exception_list) if exception_list else 0
    
    # Build exception arrays
    exception_symbols = np.full((num_states, max_exceptions), -1, dtype=np.int32)
    exception_states = np.full((num_states, max_exceptions), -1, dtype=np.int32)

    for i, ex_list in enumerate(exception_list):
        if ex_list:
            syms, states = zip(*ex_list)
            exception_symbols[i, :len(syms)] = syms
            exception_states[i, :len(states)] = states
    
    # Final states: state k (meaning we've counted k extra symbols)
    is_accepting = np.array([i == state_mapping[k] for i in range(num_states)])
    
    return SparseDFA(
        num_states=num_states,
        default_states=default_states,
        exception_symbols=exception_symbols,
        exception_states=exception_states,
        is_accepting=is_accepting,
        start_state=state_mapping[0],
        symbol_arity=arity,
        base_alphabet=base_alphabet
    )


def exmod_automaton(dfa: SparseDFA, position: int, r: int, m: int,
                    padding_symbol: int = -1) -> SparseDFA:
    """The automaton for :math:`\\exists^{(r,m)} y.\\varphi`: the tuples of the
    other tapes whose set of witnesses on tape `position` is finite and has
    size congruent to `r` modulo `m`.

    Semantics of the quantifier: Khoussainov, Rubin, Stephan, *Definability and
    regularity in automatic structures* (STACS 2004); Kuske, Lohrey, *First-order
    and counting theories of omega-automatic structures* (FoSSaCS 2006);
    Klimmer, Kuske, Pfau, arXiv:2611.30944, Section 5. The construction below
    is this library's own counting subset construction (the cited papers do not
    spell it out for finite words); the brute-force tests validate it.

    The witnesses are counted as words, so the presentation must be injective
    (one word per element), which is the case for every presentation here.

    **Construction.** Read the remaining tapes column by column. A state is
    the set of pairs ``(q, flag)`` -- an automaton state reachable by some
    prefix of the witness, ``flag`` telling whether the witness has already
    ended (padded) -- together with, per pair, the number of distinct witness
    prefixes reaching it modulo `m`. Because `dfa` is deterministic, distinct
    prefixes are distinct runs. After the last column a witness that has not
    ended may still continue: ``t(q)`` is the number of continuations (words
    over the witness tape with the other tapes padded) that end in a state
    from which padding reaches acceptance; ``t(q)`` is infinite iff such a
    state is reachable from ``q`` through a cycle, and then the witness set is
    infinite. Accept iff no reached pair has infinite ``t`` and
    ``sum(count * t) = r (mod m)``.

    :param dfa: relation automaton (padded or unpadded), all tapes in the
        universe.
    :param position: the tape of the counted variable.
    :param r: the residue; reduced modulo `m`.
    :param m: the modulus, at least 1.
    :param padding_symbol: the padding symbol, ``-1`` for the smallest one.
    :return: a padded automaton of arity ``dfa.symbol_arity - 1``; for arity
        one the all/none marker of a sentence.
    """
    if m < 1:
        raise ValueError(f"the modulus must be at least 1, got {m}")
    r %= m
    arity = dfa.symbol_arity
    if not 0 <= position < arity:
        raise ValueError(f"no tape {position} in an automaton of arity {arity}")
    alphabet = dfa.base_alphabet
    if padding_symbol == -1:
        padding_symbol = sorted(alphabet)[0]
    letters = [a for a in sorted(alphabet) if a != padding_symbol]
    frozen = frozenset(alphabet)
    n = dfa.num_states
    table = dfa.dense_next()

    def enc(column, y):
        full = list(column)
        full.insert(position, y)
        return encode_symbol(tuple(full), frozen)

    # states from which some word reaches acceptance
    coreach = np.asarray(dfa.is_accepting, dtype=bool).copy()
    changed = True
    while changed:
        grown = coreach.copy()
        for q in range(n):
            if not grown[q] and coreach[table[q]].any():
                grown[q] = True
        changed = bool((grown != coreach).any())
        coreach = grown

    # F': padding from the state reaches acceptance
    pad_enc = encode_symbol((padding_symbol,) * arity, frozen)
    pad_next = table[:, pad_enc]
    in_f = np.asarray(dfa.is_accepting, dtype=bool).copy()
    steps = 1
    while steps < n:
        in_f |= in_f[pad_next]
        pad_next = pad_next[pad_next]
        steps *= 2

    # t(q): continuations over the witness tape, other tapes padded
    pad_column = (padding_symbol,) * (arity - 1)
    tail = [[int(table[q, enc(pad_column, b)]) for b in letters]
            for q in range(n)]
    good = in_f.copy()                      # tail-reachable F' states
    changed = True
    while changed:
        changed = False
        for q in range(n):
            if not good[q] and any(good[t] for t in tail[q]):
                good[q] = changed = True
    t_mod = {}                              # q -> t(q) mod m, absent = infinite
    pending = [q for q in range(n) if good[q]]
    for q in range(n):
        if not good[q]:
            t_mod[q] = 0
    progress = True
    while progress:
        progress = False
        for q in list(pending):
            successors = [t for t in tail[q] if good[t]]
            if all(t in t_mod for t in successors):
                t_mod[q] = (int(in_f[q]) + sum(t_mod[t] for t in successors)) % m
                pending.remove(q)
                progress = True

    def accepts(state) -> bool:
        total = 0
        for (q, flag), count in state:
            if flag:
                total += count * int(in_f[q])
            elif q in t_mod:
                total += count * t_mod[q]
            else:
                return False                # infinitely many witnesses
        return total % m == r

    start = (((dfa.start_state, 0), 1 % m),) if coreach[dfa.start_state] else ()
    states = {start: 0}
    queue = [start]
    transitions = {}
    columns = [c for c in it.product(sorted(alphabet), repeat=arity - 1)
               if any(a != padding_symbol for a in c)]
    while queue:
        state = queue.pop()
        row = transitions.setdefault(states[state], {})
        for column in columns:
            step = {}
            for (q, flag), count in state:
                ends = [(padding_symbol, 1)]
                if not flag:
                    ends += [(b, 0) for b in letters]
                for y, new_flag in ends:
                    target = int(table[q, enc(column, y)])
                    if coreach[target]:
                        key = (target, new_flag)
                        step[key] = (step.get(key, 0) + count) % m
            successor = tuple(sorted(step.items()))
            if successor not in states:
                states[successor] = len(states)
                queue.append(successor)
                transitions.setdefault(states[successor], {})
            row[column] = states[successor]

    final = {i for state, i in states.items() if accepts(state)}
    if arity == 1:
        return (one if 0 in final else zero)(base_alphabet=set(alphabet))
    result = partial_dfa(set(alphabet), arity - 1,
                         {i: transitions[i] for i in range(len(states))},
                         initial=0, final=final)
    return pad(result, padding_symbol).minimize()


def zero(symbol_arity: int = 1, base_alphabet: Optional[Set[int]] = None) -> SparseDFA:
    """Automaton that rejects all inputs."""
    base_alphabet = base_alphabet or {0}
    return SparseDFA(
        num_states=1,
        default_states=np.array([0], dtype=np.int32),
        exception_symbols=np.full((1, 0), -1, dtype=np.int32),
        exception_states=np.full((1, 0), -1, dtype=np.int32),
        is_accepting=np.array([False]),
        start_state=0,
        symbol_arity=symbol_arity,
        base_alphabet=base_alphabet
    )

def one(symbol_arity: int = 1, base_alphabet: Optional[Set[int]] = None) -> SparseDFA:
    """Automaton that accepts all inputs."""
    base_alphabet = base_alphabet or {0}
    return SparseDFA(
        num_states=1,
        default_states=np.array([0], dtype=np.int32),
        exception_symbols=np.full((1, 0), -1, dtype=np.int32),
        exception_states=np.full((1, 0), -1, dtype=np.int32),
        is_accepting=np.array([True]),
        start_state=0,
        symbol_arity=symbol_arity,
        base_alphabet=base_alphabet
    )


def create_sparse_dfa(states: List[str], input_symbols: Set[Tuple[str]], 
                     transitions: Dict[str, Dict[Tuple[str], str]], 
                     initial_state: str, final_states: Set[str]) -> SparseDFA:
    """Convert a traditional DFA description to a SparseDFA."""
    # Map states to integers
    state_to_index = {s: i for i, s in enumerate(states)}
    num_states = len(states)
    
    # Determine base alphabet and arity
    base_alphabet = set()
    for sym in input_symbols:
        for char in sym:
            base_alphabet.add(char)
    arity = len(next(iter(input_symbols))) if input_symbols else 0
    
    # Create state arrays
    default_states = []
    exception_symbols = []
    exception_states = []
    is_accepting = np.array([state in final_states for state in states], dtype=bool)
    
    # Build symbol mapping
    symbol_map = {}
    for symbol in input_symbols:
        symbol_map[symbol] = encode_symbol(symbol, frozenset(base_alphabet))
    
    # Process each state
    for state in states:
        # Find most common transition
        next_states = [transitions[state][sym] for sym in input_symbols]
        default_target = max(set(next_states), key=next_states.count)
        default_states.append(state_to_index[default_target])
        
        # Collect exceptions
        exceptions = []
        for symbol, next_state in transitions[state].items():
            if next_state != default_target:
                sym_enc = symbol_map[symbol]
                next_idx = state_to_index[next_state]
                exceptions.append((sym_enc, next_idx))
        
        # Sort exceptions by symbol for consistency
        exceptions.sort(key=lambda x: x[0])
        exception_symbols.append([e[0] for e in exceptions])
        exception_states.append([e[1] for e in exceptions])
    
    # Pad exceptions
    max_exceptions = max(len(e) for e in exception_symbols) if exception_symbols else 0
    padded_ex_syms = np.full((num_states, max_exceptions), -1, dtype=np.int32)
    padded_ex_states = np.full((num_states, max_exceptions), -1, dtype=np.int32)

    for i in range(num_states):
        if exception_symbols[i]:
            padded_ex_syms[i, :len(exception_symbols[i])] = exception_symbols[i]
            padded_ex_states[i, :len(exception_states[i])] = exception_states[i]

    return SparseDFA(
        num_states=num_states,
        default_states=np.array(default_states, dtype=np.int32),
        exception_symbols=padded_ex_syms,
        exception_states=padded_ex_states,
        is_accepting=is_accepting,
        start_state=state_to_index[initial_state],
        symbol_arity=arity,
        base_alphabet=base_alphabet
    ).minimize()
