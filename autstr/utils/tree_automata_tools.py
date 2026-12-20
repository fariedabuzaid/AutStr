"""The first-order pipeline for sparse tree automata: cylindrification
(expand), existential projection, padding closure, and minimization.

Design notes.

*Symbols are variable assignments.* Every transition is a multi-terminal BDD
over the binary digits of the convolution symbol, tape-major (see
`autstr.mtbdd`), which is what makes the pipeline affordable:

- `expand` renames variable blocks. The tapes it adds are simply never tested,
  so a k-tape transition widened to k+j tapes costs *nothing* — no row is
  duplicated once per letter of each new tape. Sending two source tapes to the
  same target block substitutes one variable block for the other, which is how
  a relation R(x, x) is formed.
- `project` quantifies one tape's variable block: the m cofactors of a
  transition are combined by set union, giving the nondeterministic transition
  as a diagram over *sets* of states, and the subset construction then folds
  those diagrams over the members of each child subset. No symbol is ever
  enumerated, and no "does this pair except all m preimages?" counting is
  needed — invalid binary codes carry the reserved NONE terminal.
- `minimize` refines over diagram identity: hash-consing means two states have
  the same behavior on a child pair exactly when the class-relabelled diagrams
  of that pair are the same integer.

*Padding has two directions.*

- `project` handles the *absent* direction: projecting away tape i turns the
  automaton nondeterministic **and** changes the domain semantics: the
  ∃-witness tree may extend below the remaining tapes' domains, leaving
  regions labelled all-padding that are trimmed from the projected
  convolution. In a bottom-up run of the trimmed tree an absent child may
  therefore correspond to any state reachable by some pure-padding tree (the
  padding closure P0), so the subset determinization runs with the
  absent-child subset S⊥ = {BOT} ∪ P0.
- `attach_padding` handles the *present* direction: it accepts every tree of
  the language with arbitrary all-padding regions attached below, by making
  such regions behave exactly like absent children (a single fresh PAD state,
  no subset construction — the source is deterministic). It must be applied
  before `expand` widens a relation to more tapes, because the wider
  convolution's domain is the union of all tapes' domains.

*Sparsity.* A child pair absent from the transition table sends every symbol
to the global default. Products, projections and minimization all drop a pair
again as soon as its diagram is the default constant, so the pair tables stay
driven by genuine deviations.
"""
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from autstr.mtbdd import NONE, ComputedTable, bits_of, num_bits, var_tables
from autstr.sparse_tree_automata import SparseTreeAutomaton, Tree
from autstr.utils.misc import encode_symbol


def _symbol_assignment(symbol: int, arity: int, m: int, bits: int) -> List[int]:
    """The binary variable assignment of a convolution symbol."""
    div, shift = var_tables(arity, m, bits)
    return [int((symbol // div[v]) % m) >> int(shift[v]) & 1
            for v in range(arity * bits)]


# ====================================================================
# Cylindrification
# ====================================================================

def expand(sta: SparseTreeAutomaton, new_arity: int, pos: List[int]
           ) -> SparseTreeAutomaton:
    """Expand a k-tape automaton to new_arity tapes, placing original tape t
    at position pos[t]; the remaining positions range over all letters.

    This is a variable renaming on the transition diagrams: the new tapes'
    variables do not occur, so the automaton ignores them. Repeated entries in
    `pos` identify tapes (the diagonal of the relation).

    Note: like the string `expand`, this widens only the *alphabet*; apply
    `attach_padding` first so regions contributed solely by the new tapes
    (all-padding on the original tapes) are accepted.
    """
    store = sta.store
    bits, m = sta.bits, sta.m
    varmap = [pos[v // bits] * bits + v % bits for v in range(sta.nvars)]
    valid = store.const(0, new_arity, m, bits)

    def keep_valid(target: int, ok: int) -> int:
        # the new tapes are unconstrained by the source, so restrict their
        # invalid binary codes explicitly
        return NONE if (target == NONE or ok == NONE) else target

    rename_cache: Dict[int, int] = {}
    mask_cache: Dict[int, int] = {}
    default_node = store.const(sta.default_state, new_arity, m, bits)

    keys, nodes = [], []
    for key, node in zip(sta.pair_keys.tolist(), sta.pair_nodes.tolist()):
        renamed = store.rename(node, varmap, rename_cache)
        renamed = store.apply2(renamed, valid, keep_valid, mask_cache)
        if renamed != default_node:
            keys.append(key)
            nodes.append(renamed)

    return SparseTreeAutomaton(
        sta.num_states, sta.default_state, is_accepting=sta.is_accepting,
        symbol_arity=new_arity, base_alphabet=sta.base_alphabet,
        pair_keys=np.array(keys, dtype=np.int64),
        pair_nodes=np.array(nodes, dtype=np.int64))


def permute_tapes(sta: SparseTreeAutomaton, perm: List[int]
                  ) -> SparseTreeAutomaton:
    """Reorder the tapes of a convolution automaton: new tape i carries what
    was tape perm[i]."""
    k = sta.symbol_arity
    if sorted(perm) != list(range(k)):
        raise ValueError(f"perm must be a permutation of range({k})")
    inverse = [0] * k
    for new_tape, old_tape in enumerate(perm):
        inverse[old_tape] = new_tape
    bits = sta.bits
    varmap = [inverse[v // bits] * bits + v % bits for v in range(sta.nvars)]
    cache: Dict[int, int] = {}
    nodes = [sta.store.rename(node, varmap, cache)
             for node in sta.pair_nodes.tolist()]
    return SparseTreeAutomaton(
        sta.num_states, sta.default_state, is_accepting=sta.is_accepting,
        symbol_arity=k, base_alphabet=sta.base_alphabet,
        pair_keys=sta.pair_keys, pair_nodes=np.array(nodes, dtype=np.int64))


def fold_tapes(sta: SparseTreeAutomaton, k: int) -> SparseTreeAutomaton:
    """Group every `k` consecutive tapes of a convolution into one tape over
    the product alphabet Sigma^k.

    An automaton reading ``k * r`` tapes over Sigma becomes one reading ``r``
    tapes whose letters are k-tuples — the fold that turns the many-tape output
    of a k-dimensional interpretation into a structure whose elements are
    k-tuples of trees. Since the convolution of k trees is one tree over
    k-tuples, an element of the interpreted structure *is* such a tree, and
    nothing about the shapes changes: the fold only regroups the alphabet.

    The regrouping is the same diagram surgery as in the string engine — the
    symbol diagrams are ordinary MTBDDs either way, so `NodeStore.fold_tapes`
    does the work here too, applied to each child pair's diagram. No state is
    added, and lexicographic tuple order matches `encode_symbol`, so encodings
    line up.
    """
    import itertools
    if sta.symbol_arity % k:
        raise ValueError(
            f"arity {sta.symbol_arity} is not a multiple of k={k}")
    if k == 1:
        return sta
    store = sta.store
    product_alphabet = set(
        itertools.product(sorted(sta.base_alphabet_frozen), repeat=k))
    nodes = [store.fold_tapes(int(node), sta.symbol_arity, sta.m, sta.bits, k)
             for node in sta.pair_nodes.tolist()]
    return SparseTreeAutomaton(
        sta.num_states, sta.default_state, is_accepting=sta.is_accepting,
        symbol_arity=sta.symbol_arity // k, base_alphabet=product_alphabet,
        pair_keys=sta.pair_keys, pair_nodes=np.array(nodes, dtype=np.int64))


# ====================================================================
# Existential projection
# ====================================================================

def project(sta: SparseTreeAutomaton, tape: int, padding_symbol,
            max_states: Optional[int] = None) -> SparseTreeAutomaton:
    """Existentially quantify one tape: accept the convolution of the
    remaining tapes iff some witness tree exists on the projected tape
    (including witnesses whose domain extends below the remaining tapes,
    which is what the padding closure of the absent-child set captures).

    Subset construction is worst-case exponential; `max_states` aborts with a
    clear error instead of exhausting memory."""
    k = sta.symbol_arity
    if k < 2:
        raise ValueError("cannot project the only tape")
    if not 0 <= tape < k:
        raise ValueError(f"tape must be in [0, {k})")

    store = sta.store
    m, bits = sta.m, sta.bits
    n, BOT = sta.num_states, sta.BOT
    new_arity = k - 1

    # ---- subsets of source states, as diagram terminals (integer bitsets:
    # every union result is interned, intermediates included) ----
    subsets: List[int] = []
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

    # ---- the nondeterministic transition of each source pair ----
    # relabel targets to singletons, union the quantified tape's m cofactors,
    # then drop the tape's variable block
    varmap = [(v // bits - (1 if v // bits > tape else 0)) * bits + v % bits
              for v in range(sta.nvars)]
    singleton_cache: Dict[int, int] = {}
    union_cache = ComputedTable(23)
    rename_cache: Dict[int, int] = {}

    def nondeterministic(node: int) -> int:
        node = store.apply1(node, singleton, singleton_cache)
        node = store.quantify_letter(node, tape, m, bits, union, union_cache)
        return store.rename(node, varmap, rename_cache)

    default_set_node = nondeterministic(sta.default_node)
    set_nodes = np.full((n + 1, n + 1), default_set_node, dtype=np.int64)
    for key, node in zip(sta.pair_keys.tolist(), sta.pair_nodes.tolist()):
        set_nodes[key // (n + 1), key % (n + 1)] = nondeterministic(node)

    # ---- the absent-child subset: BOT plus the padding closure ----
    pad_new = encode_symbol((padding_symbol,) * new_arity,
                            sta.base_alphabet_frozen)
    closure = 0                                    # bitset of the padding closure
    while True:
        available = np.array(bits_of(closure | (1 << BOT)), dtype=np.int64)
        left = np.repeat(available, len(available))
        right = np.tile(available, len(available))
        reached = store.eval_batch(set_nodes[left, right],
                                   np.full(len(left), pad_new, dtype=np.int64),
                                   new_arity, m, bits)
        grown = closure
        for sid in reached.tolist():
            grown |= subsets[sid]
        if grown == closure:
            break
        closure = grown
    absent = closure | (1 << BOT)

    # ---- subset construction over the new states ----
    state_subsets: List[int] = []
    state_ids: Dict[int, int] = {}
    fresh: List[int] = []

    def state_of(sid: int) -> int:
        mask = subsets[sid]
        idx = state_ids.get(mask)
        if idx is None:
            if max_states is not None and len(state_subsets) >= max_states:
                raise RuntimeError(
                    f"subset determinization exceeded max_states={max_states}")
            idx = state_ids[mask] = len(state_subsets)
            state_subsets.append(mask)
            fresh.append(idx)
        return idx

    default_id = state_of(singleton(sta.default_state))
    fresh.clear()                                  # the default is not a child
    default_node = store.const(default_id, new_arity, m, bits)
    state_cache: Dict[int, int] = {}

    member_cache: Dict[int, np.ndarray] = {}

    def members(option: int) -> np.ndarray:
        arr = member_cache.get(option)
        if arr is None:
            mask = absent if option < 0 else state_subsets[option]
            arr = member_cache[option] = np.array(bits_of(mask), dtype=np.int64)
        return arr

    keys: List[Tuple[int, int]] = []
    nodes: List[int] = []
    new_options = [-1, default_id]                 # -1 encodes the absent set
    all_options: List[int] = []

    while new_options:
        # each combo is enumerated exactly once, in the round where its later
        # member was discovered — no dedup set (whose quadratic growth would
        # dominate memory long before the state cap)
        round_new = new_options
        combos = [(x, y) for x in round_new for y in all_options]
        combos += [(y, x) for x in round_new for y in all_options]
        combos += [(x, y) for x in round_new for y in round_new]
        all_options.extend(round_new)
        fresh.clear()

        for left_option, right_option in combos:
            grid = set_nodes[np.ix_(members(left_option),
                                    members(right_option))]
            # hash-consing collapses most members onto the same diagram, and
            # `apply2` memoizes the folds, so only the distinct ones cost
            distinct = np.unique(grid).tolist()
            node = distinct[0]
            for other in distinct[1:]:
                node = store.apply2(node, other, union, union_cache)
            node = store.apply1(node, state_of, state_cache)
            if node != default_node:
                keys.append((left_option, right_option))
                nodes.append(node)
        new_options = list(fresh)

    num_states = len(state_subsets)
    accepting_mask = 0
    for q in np.flatnonzero(sta.is_accepting).tolist():
        accepting_mask |= 1 << q
    packed = [(num_states if l < 0 else l) * (num_states + 1) +
              (num_states if r < 0 else r) for l, r in keys]
    return SparseTreeAutomaton(
        num_states, default_id,
        is_accepting=[bool(mask & accepting_mask) for mask in state_subsets],
        symbol_arity=new_arity, base_alphabet=sta.base_alphabet,
        pair_keys=np.array(packed, dtype=np.int64),
        pair_nodes=np.array(nodes, dtype=np.int64))


# ====================================================================
# Orders and domains
# ====================================================================

def tree_order(base_alphabet, padding_symbol, strict: bool = False
               ) -> SparseTreeAutomaton:
    """The binary automaton for ``x <= y``: compare the two trees at the
    lexicographically least position where they differ, an *absent* position
    counting as larger than any letter.

    Positions are ordered as the traversal visits them — a node, then its left
    subtree, then its right — so the verdict of a node is its own letters', or,
    where those agree, its left subtree's, or, where that is equal too, its
    right subtree's.

    This is a linear order on trees, and it is **not well-founded**: growing a
    tree at the position where two differ makes it *smaller*, so an infinite
    descending chain is easy to write down and a set of trees need have no
    least member. That is the whole reason a quotient over trees cannot pick
    the least element of a class the way the string engine's shortlex order
    does; see `autstr.interpretations`.

    :param strict: accept ``x < y`` rather than ``x <= y``.
    """
    letters = sorted(base_alphabet)
    frozen = frozenset(base_alphabet)
    equal, less, greater = 0, 1, 2

    def verdict(left, right, a, b):
        if a == padding_symbol and b == padding_symbol:
            return equal                          # a region of pure padding
        if a == padding_symbol:                   # x stops here, so x is larger
            return greater
        if b == padding_symbol:
            return less
        if a != b:
            return less if a < b else greater
        return left if left != equal else right   # this node agrees: descend

    rows = [(left, right, (a, b),
             verdict(equal if left == 3 else left,
                     equal if right == 3 else right, a, b))
            for left in (equal, less, greater, 3)     # 3 is the absent child
            for right in (equal, less, greater, 3)
            for a in letters for b in letters]

    return minimize(SparseTreeAutomaton(
        3, equal,
        [row[0] for row in rows], [row[1] for row in rows],
        [encode_symbol(row[2], frozen) for row in rows],
        [row[3] for row in rows],
        [not strict, True, False], 2, set(base_alphabet)))


def domain_within(base_alphabet, padding_symbol, depth: int = 0
                  ) -> SparseTreeAutomaton:
    """The binary automaton for ``dom(x) ⊆ dom(y)·{1,2}^{≤depth}``: every
    position of `x` lies at most `depth` levels below a position of `y`.

    At ``depth = 0`` this is plain domain containment. Deeper, it is the
    "fringe" relation the tree quotient construction needs: a description of an
    equivalence class is a member that reaches only so far past the class's
    shadow.

    A tree's domain is prefix-closed, so `y`'s positions form a region hanging
    from the root, and every position of `x` outside it is a fixed number of
    levels below where that region stops. The automaton therefore carries, up
    from the leaves, how far the deepest still-uncovered position of `x` is.
    """
    if depth < 0:
        raise ValueError("depth must be >= 0")
    letters = sorted(base_alphabet)
    #: nothing of x is waiting to be covered, and y reaches into this subtree
    covered = 'covered'
    #: nothing of x is waiting, and neither is there any y here
    empty = 'empty'
    pending = [f'pending {i}' for i in range(depth + 1)]

    def waiting(state):
        """How far below this subtree's root its deepest uncovered position
        is, or None when there is none."""
        return pending.index(state) if state in pending else None

    table = {}
    for a in letters:
        for b in letters:
            for left in [None, covered, empty] + pending:
                for right in [None, covered, empty] + pending:
                    below = [waiting(child) for child in (left, right)
                             if child is not None]
                    below = [i + 1 for i in below if i is not None]
                    if b != padding_symbol:       # y is here: it covers below
                        if any(i > depth for i in below):
                            continue              # too far below the region
                        target = covered
                    else:
                        if covered in (left, right):
                            continue              # y's positions are not
                            # prefix-closed, so this is no convolution of trees
                        if a != padding_symbol:
                            below.append(0)       # x is here and uncovered
                        if not below:
                            target = empty
                        elif max(below) > depth:
                            continue              # no position above can cover
                        else:
                            target = pending[max(below)]
                    table[(left, right, (a, b))] = target

    return partial_tree_automaton(base_alphabet, 2, table, {covered, empty})


# ====================================================================
# Padding
# ====================================================================

def attach_padding(sta: SparseTreeAutomaton, padding_symbol,
                   max_states: Optional[int] = None) -> SparseTreeAutomaton:
    """Accept exactly the trees whose maximal all-padding subtrees, once
    trimmed away, the source accepts — the tree analog of the string
    pipeline's `pad`, required before `expand` widens the convolution (the
    wider convolution's domain is the union of all tapes' domains, so the
    original tapes see attached regions as padding).

    The source is deterministic, so no subset construction is needed: one
    fresh PAD state absorbs pure-padding regions, and every child pair with an
    absent child gains a copy with PAD in that position, making a padding
    region behave exactly like an absent child. Any native transitions the
    source had on all-padding leaves are overridden — canonical convolutions
    contain no all-padding node, so those transitions carry no meaning."""
    store = sta.store
    k, m, bits = sta.symbol_arity, sta.m, sta.bits
    n, old_bot = sta.num_states, sta.BOT
    PAD, BOT = n, n + 1
    old_base, base = n + 1, n + 2

    pad_assignment = _symbol_assignment(
        encode_symbol((padding_symbol,) * k, sta.base_alphabet_frozen),
        k, m, bits)

    pairs: Dict[int, int] = {}
    for key, node in zip(sta.pair_keys.tolist(), sta.pair_nodes.tolist()):
        left, right = key // old_base, key % old_base
        lefts = (BOT, PAD) if left == old_bot else (left,)
        rights = (BOT, PAD) if right == old_bot else (right,)
        for a in lefts:
            for b in rights:
                pairs[a * base + b] = node

    for a in (BOT, PAD):                           # pure padding starts here
        for b in (BOT, PAD):
            key = a * base + b
            pairs[key] = store.set_path(pairs.get(key, sta.default_node),
                                        pad_assignment, PAD)

    listed = [(key, node) for key, node in pairs.items()
              if node != sta.default_node]
    return SparseTreeAutomaton(
        n + 1, sta.default_state,
        is_accepting=np.r_[sta.is_accepting, False], symbol_arity=k,
        base_alphabet=sta.base_alphabet,
        pair_keys=np.array([p for p, _ in listed], dtype=np.int64),
        pair_nodes=np.array([node for _, node in listed], dtype=np.int64))


# ====================================================================
# Single-tree and string-language automata
# ====================================================================

def canonical(sta: SparseTreeAutomaton, padding_symbol) -> SparseTreeAutomaton:
    """Keep only the canonical convolution of each tuple: trees in which no
    node is padding on *every* tape.

    `attach_padding` deliberately accepts each tuple with arbitrary
    all-padding regions hanging below it, so the *tree* language of a
    saturated relation automaton is infinite as soon as the relation is
    non-empty. Restricting to canonical trees first is what makes finiteness
    and counting questions be about tuples rather than about trees -- the tree
    analog of `automata_tools.canonical`.
    """
    store = sta.store
    k, m, bits = sta.symbol_arity, sta.m, sta.bits
    CLEAN, DEAD, BOT = 0, 1, 2
    base = 3

    pad_assignment = _symbol_assignment(
        encode_symbol((padding_symbol,) * k, sta.base_alphabet_frozen),
        k, m, bits)

    # Stay clean on every symbol but the all-padding one; once dead, dead.
    clean = store.set_path(store.const(CLEAN, k, m, bits),
                           pad_assignment, DEAD)
    dead = store.const(DEAD, k, m, bits)

    keys, nodes = [], []
    for left in (CLEAN, DEAD, BOT):
        for right in (CLEAN, DEAD, BOT):
            keys.append(left * base + right)
            nodes.append(dead if DEAD in (left, right) else clean)

    no_padding = SparseTreeAutomaton(
        num_states=2, default_state=DEAD, is_accepting=[True, False],
        symbol_arity=k, base_alphabet=sta.base_alphabet,
        pair_keys=keys, pair_nodes=nodes)
    return minimize(sta.intersection(no_padding))


def k_deeper_automaton(k: int, references: int, base_alphabet,
                       padding_symbol) -> SparseTreeAutomaton:
    """Convolutions whose last tape runs at least `k` nodes below every
    reference tape: some root-to-leaf path carries `k` nodes at which all
    `references` reference tapes are padding and the last tape is not.

    The tree counterpart of `automata_tools.k_longer_automaton`, and it
    supports exists-infinity for the same pumping reason. A tree's domain is
    closed under parents, so the nodes outside every reference's domain form a
    suffix of each root-to-leaf path; `k` of them make a body automaton with
    fewer than `k` states repeat along that path, and the context between the
    two occurrences pumps without ever touching the references.

    Requiring the last tape to be present is what keeps this sound under
    `attach_padding`, which hangs all-padding regions below a tree: those
    nodes have every reference padded too, so counting them would manufacture
    depth that carries no witness.
    """
    alphabet = frozenset(base_alphabet)
    arity = references + 1
    num_states = k + 1                 # state s = run length so far, capped
    BOT = num_states

    # symbols with every reference padded and a real letter on the witness
    deepening = [
        encode_symbol((padding_symbol,) * references + (letter,), alphabet)
        for letter in sorted(alphabet) if letter != padding_symbol
    ]

    exc_left, exc_right, exc_symbol, exc_target = [], [], [], []
    pd_left, pd_right, pd_target = [], [], []
    for left in list(range(num_states)) + [BOT]:
        for right in list(range(num_states)) + [BOT]:
            lv = 0 if left == BOT else left
            rv = 0 if right == BOT else right
            if lv == k or rv == k:     # already achieved below: absorbing
                pd_left.append(left)
                pd_right.append(right)
                pd_target.append(k)
                continue
            target = min(1 + max(lv, rv), k)
            for symbol in deepening:
                exc_left.append(left)
                exc_right.append(right)
                exc_symbol.append(symbol)
                exc_target.append(target)

    return SparseTreeAutomaton(
        num_states=num_states, default_state=0,
        exc_left=exc_left, exc_right=exc_right,
        exc_symbol=exc_symbol, exc_target=exc_target,
        is_accepting=[s == k for s in range(num_states)],
        symbol_arity=arity, base_alphabet=alphabet,
        pd_left=pd_left, pd_right=pd_right, pd_target=pd_target)


def _shortlex_key(tree) -> tuple:
    """Canonical key ordering trees of equal size: labels in pre-order, with
    the absent child ordering before any present one."""
    if tree is None:
        return ()
    return (tree.label, _shortlex_key(tree.left), _shortlex_key(tree.right))


def _max_tree_size(sta: SparseTreeAutomaton, delta, live) -> int:
    """The node count of the largest accepted tree, for a finite language.

    Finite means the "child of" graph is acyclic, so the longest tree reaching
    each state is well defined: one plus the longest trees of the best child
    pair. Relaxing to a fixpoint settles in at most one round per state.
    """
    bot = sta.BOT
    longest = {bot: 0}                            # the absent child has no nodes
    for _ in range(sta.num_states + 1):
        changed = False
        for left in list(longest):
            for right in list(longest):
                row = delta[left, right]
                for target in live:
                    if not (row == target).any():
                        continue
                    candidate = 1 + longest[left] + longest[right]
                    if candidate > longest.get(target, -1):
                        longest[target] = candidate
                        changed = True
        if not changed:
            break
    sizes = [longest[q] for q in live
             if q in longest and sta.is_accepting[q]]
    return max(sizes, default=0)


def iterate_trees(sta: SparseTreeAutomaton, max_entries: int = 10 ** 7):
    """Generate the accepted trees in shortlex order: by node count, then by
    `_shortlex_key`.

    Size is the tree's own node count, which is the faithful analogue of the
    string engine's length-lexicographic order -- and, like it, says nothing
    about what the encoded *values* are. For Büchi arithmetic word length is
    ceil(log2|n|), so shortlex happens to enumerate integers by increasing
    absolute value; for Skolem arithmetic the tree size is instead the prime
    index plus the exponents' bit lengths, so 128 arrives before 7. Any
    value-ordering belongs to the codec, not here: for Skolem the magnitude
    order is not even recognizable, since `(N, *, <)` is undecidable while
    every tree-automatic structure has a decidable theory.

    Trees of every size below the one being yielded are retained, since they
    are the subtrees of the larger ones -- enumeration of an infinite language
    grows without bound by nature.
    """
    delta = sta.dense_delta(max_entries)
    bot = sta.BOT
    accepting = sta.is_accepting

    # Only states that can occur in an accepting run are worth building trees
    # for: a tree at a dead state can never become a witness, and enumerating
    # them dominates the cost.
    reachable = sta.reachable_states()
    usable = reachable & sta.co_reachable_states(reachable)
    live = {int(q) for q in np.flatnonzero(usable)}

    # A finite language has an acyclic "child of" graph, so the largest
    # accepted tree has a computable size; without this the generator would
    # climb sizes forever after having yielded everything.
    bound = _max_tree_size(sta, delta, live) if sta.is_finite() else None

    # by_size[s][q] = the trees of exactly s nodes whose root state is q
    by_size: List[Dict[int, List]] = [{}]        # index 0 unused: no 0-node tree

    size = 0
    while bound is None or size < bound:
        size += 1
        level: Dict[int, List] = {}

        if size == 1:
            for symbol in range(sta.num_symbols):
                target = int(delta[bot, bot, symbol])
                if target in live:
                    level.setdefault(target, []).append(Tree(symbol))
        else:
            for left_size in range(0, size):
                right_size = size - 1 - left_size
                lefts = ({bot: [None]} if left_size == 0
                         else by_size[left_size])
                rights = ({bot: [None]} if right_size == 0
                          else by_size[right_size])
                for left_state, left_trees in lefts.items():
                    for right_state, right_trees in rights.items():
                        row = delta[left_state, right_state]
                        for target in live:
                            symbols = np.flatnonzero(row == target)
                            if not len(symbols):
                                continue
                            bucket = level.setdefault(target, [])
                            for symbol in symbols.tolist():
                                for left in left_trees:
                                    for right in right_trees:
                                        bucket.append(
                                            Tree(symbol, left, right))

        for trees in level.values():
            trees.sort(key=_shortlex_key)
        by_size.append(level)

        # One sorted run per size: grouping by state first would order the
        # trees by their root state rather than shortlex.
        accepted = [tree for state, trees in level.items()
                    if state < sta.num_states and accepting[state]
                    for tree in trees]
        accepted.sort(key=_shortlex_key)
        yield from accepted


def restrict_alphabet(sta: SparseTreeAutomaton, base_alphabet
                      ) -> SparseTreeAutomaton:
    """The same automaton, read over a smaller alphabet.

    Every letter of `base_alphabet` must be one the automaton already has, and
    the automaton keeps its behaviour on exactly those; what it did on the
    letters being dropped simply goes away. That is what a construction wants
    once a scaffolding letter has served its purpose — an annotation the
    automaton was built to read and a projection has since quantified away
    leaves the alphabet wider than the structure it belongs to.

    The rewrite is one memoized pass over the diagrams: dropping letters
    narrows the digit blocks rather than rebuilding any transition table.
    """
    old_letters = sorted(sta.base_alphabet_frozen)
    new_letters = sorted(frozenset(base_alphabet))
    index = {letter: position for position, letter in enumerate(old_letters)}
    missing = [letter for letter in new_letters if letter not in index]
    if missing:
        raise ValueError(
            f"the automaton has no letter {missing[0]!r}; an alphabet can only "
            f"be restricted to letters it already reads")

    source = [index[letter] for letter in new_letters]
    new_m = len(new_letters)
    new_bits = num_bits(new_m)
    store = sta.store
    nodes = [store.map_letters(int(node), sta.symbol_arity, sta.m, sta.bits,
                               new_m, new_bits, source, sta.default_state)
             for node in sta.pair_nodes.tolist()]
    return SparseTreeAutomaton(
        sta.num_states, sta.default_state,
        is_accepting=sta.is_accepting, symbol_arity=sta.symbol_arity,
        base_alphabet=set(new_letters),
        pair_keys=sta.pair_keys, pair_nodes=np.array(nodes, dtype=np.int64))


def partial_tree_automaton(base_alphabet, symbol_arity: int,
                           transitions: Dict[tuple, str],
                           final: Set[str]) -> SparseTreeAutomaton:
    """A bottom-up tree automaton from a *partial* transition table — the tree
    counterpart of `autstr.utils.automata_tools.partial_dfa`.

    Everything the table does not list goes to a rejecting sink, which is what
    an automaton authored by hand almost always wants: a convolution alphabet
    is a product, so spelling out "reject" for every combination of child
    states and symbols would swamp the few transitions that carry the meaning.

    :param base_alphabet: the base alphabet, padding symbol included.
    :param symbol_arity: the number of tapes.
    :param transitions: ``{(left, right, symbol tuple): target}``, where a
        child is a state name or None for an absent child. States are numbered
        in order of first appearance.
    :param final: the accepting states.
    :return: a minimized `SparseTreeAutomaton`.
    """
    base = frozenset(base_alphabet)
    states: Dict[str, int] = {}

    def index(name: str) -> int:
        if name not in states:
            states[name] = len(states)
        return states[name]

    for (left, right, symbol), target in transitions.items():
        if len(symbol) != symbol_arity:
            raise ValueError(
                f"{symbol!r} is not a symbol of {symbol_arity} tape(s)")
        for name in (left, right, target):
            if name is not None:
                index(name)
    for name in final:
        index(name)

    sink = len(states)                       # the implicit rejecting state
    absent = sink + 1                        # SparseTreeAutomaton's BOT
    rows = sorted((absent if left is None else states[left],
                   absent if right is None else states[right],
                   encode_symbol(symbol, base), states[target])
                  for (left, right, symbol), target in transitions.items())

    is_accepting = np.zeros(sink + 1, dtype=bool)
    for name in final:
        is_accepting[states[name]] = True

    return minimize(SparseTreeAutomaton(
        sink + 1, sink,
        [row[0] for row in rows], [row[1] for row in rows],
        [row[2] for row in rows], [row[3] for row in rows],
        is_accepting, symbol_arity, set(base_alphabet)))


def tree_automaton(tree, base_alphabet, symbol_arity: int = 1
                   ) -> SparseTreeAutomaton:
    """Automaton accepting exactly the given tree. Subtrees are hash-consed
    (one state per distinct subtree), so equal keys always share a target and
    the exception table stays deterministic; state 0 is the dead default."""
    from autstr.sparse_tree_automata import tree_to_arrays
    base = frozenset(base_alphabet)
    labels, lefts, rights = tree_to_arrays(tree, base, symbol_arity)

    ids: Dict[tuple, int] = {}
    state_of: List[int] = []
    for i in range(len(labels)):
        l = state_of[lefts[i]] if lefts[i] >= 0 else -1
        r = state_of[rights[i]] if rights[i] >= 0 else -1
        key = (l, r, int(labels[i]))
        s = ids.get(key)
        if s is None:
            s = ids[key] = len(ids) + 1
        state_of.append(s)

    n = len(ids) + 1
    exc = sorted((n if l < 0 else l, n if r < 0 else r, sym, t)
                 for (l, r, sym), t in ids.items())
    acc = np.zeros(n, dtype=bool)
    acc[state_of[-1]] = True                    # root is last in post-order
    return SparseTreeAutomaton(
        n, 0,
        [e[0] for e in exc], [e[1] for e in exc],
        [e[2] for e in exc], [e[3] for e in exc],
        acc, symbol_arity, set(base_alphabet))


def string_chain(word, marker=None):
    """Embed a word as a unary left-spine tree: the first letter labels the
    root, each next letter its left child. Chain convolution then aligns
    positions from the root and pads at the bottom — exactly the string
    convolution convention.

    :param word: a sequence of letters.
    :param marker: if given, a letter outside the word's alphabet that labels
        an extra root above the chain, so that the empty word becomes the
        single marker node. Without a marker the empty word has no tree and
        raises `ValueError`.
    """
    node = None
    for letter in reversed(list(word)):
        node = Tree(letter, node, None)
    if marker is not None:
        return Tree(marker, node, None)
    if node is None:
        raise ValueError("cannot embed the empty word as a tree")
    return node


def string_chain_word(tree, marker=None) -> list:
    """Inverse of `string_chain`: the word of a (marked) chain tree.

    :raises ValueError: if the tree is not a left-spine chain, or its root is
        not the marker (or is, without one having been asked for).
    """
    node = tree
    if marker is not None:
        if node is None or node.label != marker:
            raise ValueError("a marked chain must start at the marker")
        if node.right is not None:
            raise ValueError("a marked chain has no right children")
        node = node.left
    word = []
    while node is not None:
        if node.right is not None:
            raise ValueError("a chain has no right children")
        if marker is not None and node.label == marker:
            raise ValueError("the marker occurs below the root")
        word.append(node.label)
        node = node.left
    return word


def from_string_dfa(dfa, marker=None, alphabet=None) -> SparseTreeAutomaton:
    """Embed a string DFA's language as chain trees (see `string_chain`).

    A bottom-up run reads the chain from the last letter to the first, so
    this is the reversal-determinization of the DFA: the tree state after a
    suffix v is the set {p : reading v from p reaches acceptance}. The root
    accepts iff the DFA's start state lies in the set (the construction behind
    "word-automatic implies tree-automatic", Blumensath and Grädel,
    *Automatic structures*, LICS 2000, where a word is read as a unary tree).

    The pre-image of a set T of DFA states is computed on the transition
    diagrams, never on a dense next-state table: each state's diagram has its
    terminals relabelled by "lies in T" and the per-state diagrams are united,
    so a symbol class is handled once however many symbols it contains. The
    sets of the accumulators are temporary; only completed pre-images that
    some transition actually reaches become tree states.

    :param dfa: a `SparseDFA` over convolution letters.
    :param marker: if given, a fresh letter that labels an extra root above
        the chain (see `string_chain`), so that the empty word is the single
        marker node and the embedding is total. The root is a dedicated
        accepting state, so the marker costs one state. The marker must lie
        outside the alphabet; to keep `SparseTreeAutomaton.accepts` padding
        with the right letter (it pads with the alphabet's first letter) it
        must also not sort before the padding letter.
    :param alphabet: the base alphabet of the result (marker excluded), if it
        is wider than the DFA's, so that several automata share one alphabet.
    :return: a `SparseTreeAutomaton` whose symbol arity is the DFA's. Letters
        that are themselves tuples are not supported (issue #65).
    """
    n = dfa.num_states
    arity = dfa.symbol_arity
    store = dfa.store
    old_letters = sorted(dfa.base_alphabet_frozen)
    target = set(alphabet) if alphabet is not None else set(old_letters)
    if not set(old_letters) <= target:
        raise ValueError("alphabet must contain the DFA's alphabet")
    if marker is not None:
        if marker in target:
            raise ValueError(f"marker {marker!r} is already a letter")
        target.add(marker)
    new_letters = sorted(target)
    new_m = len(new_letters)
    new_bits = num_bits(new_m)
    recode = new_letters != old_letters
    position = {letter: i for i, letter in enumerate(new_letters)}
    digit_map = [position[letter] for letter in old_letters]

    DEAD = 0
    ROOT = 1 if marker is not None else None
    # state_masks[s]: the tree state s as a bitmask of DFA states
    state_masks: List[int] = [0] + ([-1] if marker is not None else [])
    ids: Dict[int, int] = {0: DEAD}
    default_node = store.const(DEAD, arity, new_m, new_bits)
    marker_assignment = None
    if marker is not None:
        marker_assignment = _symbol_assignment(
            encode_symbol((marker,) * arity, frozenset(new_letters)),
            arity, new_m, new_bits)

    nodes = dfa.nodes.tolist()
    reaches = [store.terminals(node) for node in nodes]
    final_mask = sum(1 << q for q in np.flatnonzero(dfa.is_accepting).tolist())
    start = dfa.start_state

    def preimages(mask: int):
        """The diagram of symbol -> {p : delta(p, symbol) in mask}, its
        terminals temporary set ids, with the table of their masks."""
        set_masks = [0]
        set_ids = {0: 0}

        def intern(m: int) -> int:
            sid = set_ids.get(m)
            if sid is None:
                sid = set_ids[m] = len(set_masks)
                set_masks.append(m)
            return sid

        def union(a: int, b: int) -> int:
            return NONE if a < 0 or b < 0 else intern(set_masks[a]
                                                      | set_masks[b])

        shared: Dict[int, int] = {}
        result = None
        for p in range(n):
            if not any(mask >> t & 1 for t in reaches[p]):
                continue
            single = intern(1 << p)
            part = store.apply1(
                nodes[p], lambda t, s=single: s if mask >> t & 1 else 0, {})
            result = part if result is None \
                else store.apply2(result, part, union, shared)
        return result, set_masks

    pairs: List[Tuple[Optional[int], int]] = []
    frontier: List[Optional[int]] = [None]       # None: the leaf case
    while frontier:
        current = frontier.pop()
        mask = final_mask if current is None else state_masks[current]
        diagram, set_masks = preimages(mask)
        if diagram is None:
            node = default_node
        else:
            mapping = {0: DEAD}
            for sid in store.terminals(diagram):
                if sid in mapping:
                    continue
                completed = set_masks[sid]
                tid = ids.get(completed)
                if tid is None:                  # a completed pre-image
                    tid = ids[completed] = len(state_masks)
                    state_masks.append(completed)
                    frontier.append(tid)
                mapping[sid] = tid
            node = store.apply1(diagram, mapping.__getitem__, {})
            if recode:
                node = store.recode_letters(node, arity, dfa.m, dfa.bits,
                                            new_m, new_bits, digit_map, DEAD)
        if marker is not None and mask >> start & 1:
            node = store.set_path(node, marker_assignment, ROOT)
        if node != default_node:
            pairs.append((current, node))

    num_states = len(state_masks)
    BOT = num_states
    keys = [(BOT if c is None else c) * (BOT + 1) + BOT for c, _ in pairs]
    if marker is not None:
        is_acc = [s == ROOT for s in range(num_states)]
    else:
        is_acc = [m >> start & 1 == 1 for m in state_masks]
    return SparseTreeAutomaton(
        num_states, DEAD, is_accepting=is_acc, symbol_arity=arity,
        base_alphabet=set(new_letters),
        pair_keys=np.array(keys, dtype=np.int64),
        pair_nodes=np.array([node for _, node in pairs], dtype=np.int64))


# ====================================================================
# Minimization
# ====================================================================

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xC2B2AE3D27D4EB4F)
_M3 = np.uint64(0x165667B19E3779F9)


def _digest(values: np.ndarray, seed: int) -> np.ndarray:
    h = values.astype(np.uint64) * _M1 + np.uint64(seed)
    h ^= h >> np.uint64(33)
    h *= _M2
    h ^= h >> np.uint64(29)
    h *= _M3
    h ^= h >> np.uint64(32)
    return h


def _entry_hashes(side: np.ndarray, partner: np.ndarray,
                  node: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two independent 64-bit hashes of the refinement entries
    ``(side, partner, class-relabelled diagram)``."""
    packed = (node.astype(np.uint64) * _M1 +
              partner.astype(np.uint64) * _M2 +
              side.astype(np.uint64) * _M3)
    return _digest(packed, 0x5851F42D4C957F2D), _digest(packed, 0x14057B7EF767814F)


def minimize(sta: SparseTreeAutomaton) -> SparseTreeAutomaton:
    """Minimize by Moore refinement over class-relabelled transition diagrams.

    A state q is characterized by, for each side and each partner class c, the
    function symbol -> target class it induces together with any partner in c.
    Relabelling a pair's diagram by the current classes turns that function
    into a hash-consed node, so a state's signature is the *set* of triples
    ``(side, partner class, node)`` — one `apply1` per listed pair per round.
    Child pairs absent from the table contribute the default's class on every
    symbol, and are folded in by counting how much of each class a state has
    listed. Unreachable states are pruned first."""
    store = sta.store
    k, m, bits = sta.symbol_arity, sta.m, sta.bits

    reach = sta.reachable_states()
    keep = np.flatnonzero(reach)
    if len(keep) == 0:
        return SparseTreeAutomaton(1, 0, is_accepting=[False], symbol_arity=k,
                                   base_alphabet=sta.base_alphabet)

    old_base = sta.num_states + 1
    new_of_old = np.full(sta.num_states + 1, -1, dtype=np.int64)
    new_of_old[keep] = np.arange(len(keep))
    n = len(keep)
    accepting = sta.is_accepting[keep]
    default = int(new_of_old[sta.default_state])
    if default < 0:
        # the default was unreachable (every available pair is listed, so no
        # kept diagram mentions it): give it a fresh dead state
        default = n
        n += 1
        accepting = np.r_[accepting, False]
        new_of_old[sta.default_state] = default
    BOT = n
    new_of_old[sta.BOT] = BOT

    relabel_cache: Dict[int, int] = {}
    pair_left, pair_right, pair_nodes = [], [], []
    for key, node in zip(sta.pair_keys.tolist(), sta.pair_nodes.tolist()):
        left, right = new_of_old[key // old_base], new_of_old[key % old_base]
        if left < 0 or right < 0:
            continue
        pair_left.append(int(left))
        pair_right.append(int(right))
        pair_nodes.append(store.apply1(node, lambda t: int(new_of_old[t]),
                                       relabel_cache))
    pair_left = np.array(pair_left, dtype=np.int64)
    pair_right = np.array(pair_right, dtype=np.int64)
    pair_nodes = np.array(pair_nodes, dtype=np.int64)

    # entries: each listed pair is seen from both sides
    owner = np.concatenate([pair_left, pair_right])
    partner = np.concatenate([pair_right, pair_left])
    side = np.concatenate([np.zeros(len(pair_left), dtype=np.int64),
                           np.ones(len(pair_right), dtype=np.int64)])
    node_of_entry = np.concatenate([pair_nodes, pair_nodes])
    real = owner < BOT
    owner, partner, side, node_of_entry = (owner[real], partner[real],
                                           side[real], node_of_entry[real])

    classes = accepting.astype(np.int64)
    num_classes = len(np.unique(classes))
    while True:
        round_cache: Dict[int, int] = {}
        relabelled = np.array(
            [store.apply1(int(node), lambda t: int(classes[t]), round_cache)
             for node in pair_nodes], dtype=np.int64) if len(pair_nodes) \
            else np.empty(0, dtype=np.int64)
        entry_node = np.concatenate([relabelled, relabelled])[real]
        default_node = store.const(int(classes[default]), k, m, bits)

        # An entry names the *concrete* partner, not its class. Keying by the
        # partner's class and comparing the resulting sets is strictly weaker:
        # a state sending partner p to X and p' to Y (both of class c) would
        # get the same entry set as one that swaps them, and the refinement
        # can then stabilize on a partition that is not a congruence.
        # Pairs a state does not list, and listed pairs whose relabelled
        # diagram is the default constant, behave identically for every state,
        # so only the deviating entries carry information.
        sig1 = np.zeros(n, dtype=np.uint64)
        sig2 = np.zeros(n, dtype=np.uint64)
        with np.errstate(over='ignore'):
            deviates = entry_node != default_node
            if deviates.any():
                rows = np.unique(np.stack([owner[deviates], side[deviates],
                                           partner[deviates],
                                           entry_node[deviates]], axis=1),
                                 axis=0)
                h1, h2 = _entry_hashes(rows[:, 1], rows[:, 2], rows[:, 3])
                np.add.at(sig1, rows[:, 0], h1)
                np.bitwise_xor.at(sig2, rows[:, 0], h2)

        signature = np.stack([classes.astype(np.uint64), sig1, sig2], axis=1)
        _, refined = np.unique(signature, axis=0, return_inverse=True)
        refined = refined.astype(np.int64)
        stable = len(np.unique(refined)) == num_classes
        classes = refined
        num_classes = len(np.unique(classes))
        if stable:
            break

    # ---- rebuild on the classes ----
    P = num_classes
    classes_full = np.r_[classes, P]
    default_class = int(classes[default])
    default_node = store.const(default_class, k, m, bits)
    final_cache: Dict[int, int] = {}
    keys, nodes = [], []
    seen: Set[int] = set()
    for left, right, node in zip(pair_left.tolist(), pair_right.tolist(),
                                 pair_nodes.tolist()):
        key = int(classes_full[left]) * (P + 1) + int(classes_full[right])
        if key in seen:
            continue
        seen.add(key)
        node = store.apply1(node, lambda t: int(classes[t]), final_cache)
        if node != default_node:
            keys.append(key)
            nodes.append(node)

    new_accepting = np.zeros(P, dtype=bool)
    new_accepting[classes[np.flatnonzero(accepting)]] = True
    return SparseTreeAutomaton(
        P, default_class, is_accepting=new_accepting, symbol_arity=k,
        base_alphabet=sta.base_alphabet,
        pair_keys=np.array(keys, dtype=np.int64),
        pair_nodes=np.array(nodes, dtype=np.int64))


# ====================================================================
# Equivalence (exact, via boolean closure + emptiness)
# ====================================================================

def equivalent(a: SparseTreeAutomaton, b: SparseTreeAutomaton) -> bool:
    return a.intersection(b.complement()).is_empty() and \
        b.intersection(a.complement()).is_empty()
