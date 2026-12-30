"""What a release accepted that the compiler refuses.

A hop asks the compiler what the sources of a unit mean. Where the compiler
refuses a program that the release the sources are in accepted, this module
states the difference, so that the hop reads the program as that release
did. The compiler itself has one reading and always refuses such a program.
"""

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import Module, QiecCallComputation
from quivers.dsl.ast_nodes.let_expressions import LetExprCall, LetExprVar
from quivers.dsl.deduction_interface import DEDUCTION_INTERFACE
from quivers.dsl.modules.interpret import FlatProgram
from quivers.dsl.program_elaboration import CodomainFactor, CodomainRefusal

__all__: list[str] = []

SEARCH = "Certificate.search"
"""The certificate search, below its deduction."""

SEARCH_ORDER_FAMILY = "SearchOrder"
"""The orders of a search, below its deduction."""

EARLIEST_FIRST = f"{SEARCH_ORDER_FAMILY}.Earliest"
"""The order in which every release without an order argument searched."""

_INTERFACE_ARGUMENTS = next(
    len(member.parameters) for member in DEDUCTION_INTERFACE if member.name == SEARCH
)
"""How many arguments the search of a deduction bound takes, its order included."""

_UNORDERED_SEARCHES: frozenset[str] = frozenset({"v0.98.0"})
"""The releases at which a search took no order."""


def _finite_codomain(factor: CodomainFactor) -> bool:
    """A finite set, unless it is refused for its number of elements.

    Parameters
    ----------
    factor : CodomainFactor
        A compared codomain factor.

    Returns
    -------
    bool
        Whether the factor is a finite set and the value's elements are not
        the positions of a finite set of another size.
    """
    return factor.finite and not factor.counted


_ACCEPTED_CODOMAINS: Mapping[str, Callable[[CodomainFactor], bool]] = {
    "v0.98.0": _finite_codomain,
}
"""By release, the codomain factors at which it accepted any returned value."""


_SINGLE_NUMBER_LENGTHS: frozenset[str] = frozenset({"v0.98.0"})
"""The releases at which ``Real 1`` gave a returned vector one entry."""


def reads_single_number_lengths(revision: str | None) -> bool:
    """Whether a release sized a vector returned at a space of single numbers.

    Parameters
    ----------
    revision : str | None
        The release, or None for the compiler's own reading.

    Returns
    -------
    bool
        Whether an axis only the input data size had one entry there.
    """
    return revision in _SINGLE_NUMBER_LENGTHS


def accepts_codomain(revision: str | None, factor: CodomainFactor) -> bool:
    """Whether a release accepted any returned value at a codomain factor.

    Parameters
    ----------
    revision : str | None
        The release, or None for the compiler's own reading.
    factor : CodomainFactor
        The factor.

    Returns
    -------
    bool
        Whether the release did not compare the factor with the value.
    """
    accepted = None if revision is None else _ACCEPTED_CODOMAINS.get(revision)
    return accepted is not None and accepted(factor)


def release_reads(factor: CodomainFactor) -> bool:
    """Whether some release reads a codomain factor as the compiler does not.

    Parameters
    ----------
    factor : CodomainFactor
        A compared codomain factor.

    Returns
    -------
    bool
        Whether a release accepted any value at the factor, or sized a
        vector returned there by it.
    """
    single = factor.coordinate is not None and factor.number == 1
    return single or any(accepted(factor) for accepted in _ACCEPTED_CODOMAINS.values())


def reads_as_compiler(revision: str | None) -> bool:
    """Whether a check at a release is the compiler's own check.

    Parameters
    ----------
    revision : str | None
        The release, or None for the compiler's own reading.

    Returns
    -------
    bool
        Whether this module states no difference for the release.
    """
    return revision is None or revision not in _ACCEPTED_CODOMAINS


def refusal_at(
    revision: str | None, error: Exception, codomains: Sequence[CodomainRefusal]
) -> Exception | None:
    """The refusal a release gave of a program the compiler refuses.

    Parameters
    ----------
    revision : str | None
        The release, or None for the compiler's own reading.
    error : Exception
        The compiler's refusal.
    codomains : Sequence[CodomainRefusal]
        The refusals of a returned value the check met, and of a draw whose
        length only the codomain gives, in order; the check went on past
        each of them. A refusal of a draw has no factors: every release
        that is listed read the length from the codomain.

    Returns
    -------
    Exception | None
        The first codomain refusal the release gave too, else ``error``
        when it is not one of ``codomains``, else None: the release
        accepted the program.
    """
    for refusal in codomains:
        if revision not in _ACCEPTED_CODOMAINS or not all(
            accepts_codomain(revision, item) for item in refusal.factors
        ):
            return refusal.error
    return None if any(item.error is error for item in codomains) else error


def _searched(name: str) -> str | None:
    """The deduction whose certificate search a flat name is.

    Parameters
    ----------
    name : str
        The callee of a call in a flat program: ``main:D.Certificate.search``,
        or ``main.f#K:Certificate.search`` for a parameter's.

    Returns
    -------
    str | None
        The name up to the member and its separator, or None when the call
        is of something else.
    """
    head = name.removesuffix(SEARCH)
    return head if head != name and head.endswith((".", ":")) else None


def _ordered[T: dx.Model](node: T) -> T:
    """A syntax tree whose certificate searches state the released order.

    Parameters
    ----------
    node : T
        The tree.

    Returns
    -------
    T
        The tree with the order as the last argument of each search, or
        ``node`` itself when it holds none. Every place is kept.
    """
    changed = {}
    for field in type(node).__field_specs__:
        value = getattr(node, field)
        if isinstance(value, dx.Model):
            after = _ordered(value)
            if after is not value:
                changed[field] = after
        elif isinstance(value, tuple):
            items = tuple(
                _ordered(item) if isinstance(item, dx.Model) else item for item in value
            )
            if any(new is not old for new, old in zip(items, value, strict=True)):
                changed[field] = items
    result = node.with_(**changed) if changed else node
    match result:
        case QiecCallComputation(callee=name, arguments=arguments):
            field = "arguments"
        case LetExprCall(func=name, args=arguments):
            field = "args"
        case _:
            return result
    head = _searched(name)
    if head is None:
        return result
    if head.endswith(":") and len(arguments) == _INTERFACE_ARGUMENTS:
        # A witness that a bound's member has its type, made from the interface.
        return result
    order = LetExprVar(name=f"{head}{EARLIEST_FIRST}", line=result.line, col=result.col)
    return result.with_(**{field: (*arguments, order)})


def read_searches(revision: str | None, flat: FlatProgram) -> FlatProgram:
    """A flat program whose searches read as a release read them.

    Parameters
    ----------
    revision : str | None
        The release, or None for the compiler's own reading.
    flat : FlatProgram
        The program.

    Returns
    -------
    FlatProgram
        The program with the released order stated at each certificate
        search, when the release's searches took none; ``flat`` otherwise.
    """
    if revision not in _UNORDERED_SEARCHES:
        return flat
    module: Module = _ordered(flat.module)
    checking = None if flat.checking is None else _ordered(flat.checking)
    if module is flat.module and checking is flat.checking:
        return flat
    return flat.with_(module=module, checking=checking)


def release_searches(flat: FlatProgram) -> bool:
    """Whether some release reads a search of a program as the compiler does not.

    Parameters
    ----------
    flat : FlatProgram
        The program, as its sources state it.

    Returns
    -------
    bool
        Whether a release that gave its searches no order reads one of them.
    """
    return any(
        read_searches(release, flat) is not flat for release in _UNORDERED_SEARCHES
    )
