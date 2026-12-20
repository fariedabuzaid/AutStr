import nltk
from nltk.sem.logic import Expression, AllExpression, ExistsExpression, NegatedExpression, ApplicationExpression, AndExpression, OrExpression
from typing import List, Tuple


def get_free_elementary_vars(phi: Expression) -> List[str]:
    """
    Get an ordered list of all free elementary variables of phi.

    :param phi: The formula
    :return: Ordered list with all elementary variable names
    """
    types = phi.typecheck()
    free_vars = [
        str(v) for v in [x for x in phi.free() if isinstance(types[str(x)], nltk.sem.logic.EntityType)]
    ]
    free_vars.sort()

    return free_vars

def leading_block_query(phi: Expression) -> Tuple[Expression, bool]:
    """Reduce model checking of ``phi`` to one emptiness test.

    Peels the maximal leading block of same-kind quantifiers. A block of
    existential quantifiers needs no projection: ``exists x1..xk psi`` holds
    iff the automaton of ``psi`` (over the tapes x1..xk) is non-empty, and free
    variables of ``phi`` are existentially closed anyway. A block of universal
    quantifiers over a sentence is the dual: ``forall x1..xk psi`` holds iff
    the automaton of ``not psi`` is empty. (With free variables outside a
    universal block, existential closure does not commute with the block, so
    ``phi`` is kept whole.) Own construction; no literature involved.

    :param phi: the formula (simplified).
    :returns: ``(query, expect_empty)``. ``phi`` holds iff the automaton of
        ``query`` is empty (``expect_empty``) or non-empty (otherwise).
    """
    matrix = phi
    if isinstance(phi, ExistsExpression):
        while isinstance(matrix, ExistsExpression):
            matrix = matrix.term
        return matrix, False
    if isinstance(phi, AllExpression) and not get_free_elementary_vars(phi):
        while isinstance(matrix, AllExpression):
            matrix = matrix.term
        return matrix.negate().simplify(), True
    return phi, False


def optimize_query(query: Expression) -> Expression:
    """
    Optimize a query for optimized automata construction.

    :param query: The query expression
    :return: Optimized query expression
    """
    if isinstance(query, AllExpression):
        query.term = optimize_query(query.term)
        if query.variable.name in get_free_elementary_vars(query):
            return query.term
        else:
            return query
    elif isinstance(query, ExistsExpression):
        query.term = optimize_query(query.term)
        if query.variable.name in get_free_elementary_vars(query):
            return query.term
        else:
            return query
    elif isinstance(query, NegatedExpression):
        if isinstance(query.term, AllExpression):
            # not all v.phi  ==  exists v.not phi. (Before v4.0.1 this recursed
            # on the unchanged expression and never terminated, so every
            # `evaluate` of a formula containing "not all" crashed.)
            term = optimize_query(NegatedExpression(query.term.term))
            return ExistsExpression(query.term.variable, term)
        elif isinstance(query.term, NegatedExpression):
            return optimize_query(query.term.term)
        else:
            return NegatedExpression(optimize_query(query.term))
    else:
        return query