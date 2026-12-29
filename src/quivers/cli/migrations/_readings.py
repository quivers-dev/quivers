"""What a release accepted that the compiler refuses.

A hop asks the compiler what the sources of a unit mean. Where the compiler
refuses a program that the release the sources are in accepted, this module
states the difference, so that the hop reads the program as that release
did. The compiler itself has one reading and always refuses such a program.
"""

from collections.abc import Callable, Mapping, Sequence

from quivers.dsl.program_elaboration import CodomainFactor, CodomainRefusal

__all__: list[str] = []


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
