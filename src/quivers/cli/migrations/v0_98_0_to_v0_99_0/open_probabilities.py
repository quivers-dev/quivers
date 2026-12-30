"""A relaxed law written at the boundary of its probabilities is refused.

``RelaxedBernoulli``, ``ContinuousBernoulli`` and ``RelaxedOneHotCategorical``
have no density where a probability is zero or one: the mass then lies on the
boundary of the support. v0.98.0 accepted such a ``probs`` and scored the law
of a probability it had moved inside, by an amount the arithmetic's precision
fixed. The target refuses it.

No rewrite keeps the meaning, since the law v0.98.0 scored depends on the
precision the program ran in. The hop therefore refuses each closed number
written there, at its place, and asks for a probability inside.

A probability computed by the program or read from its data has no value in
the source. The hop keeps it, and the target refuses it where it is scored,
with the family, the parameter and the value.
"""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    refusal,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.simplex_literals import (
    _APPLICATIONS,
    _LISTS,
    _NAMED,
    _children,
    _value,
)

__all__: list[str] = []

RELAXED_FAMILIES = frozenset(
    {"ContinuousBernoulli", "RelaxedBernoulli", "RelaxedOneHotCategorical"}
)
"""The families whose ``probs`` v0.98.0 admitted at zero and one, though they
have no density there. The set states a fact of that release and is not read
from the current registry."""


def _entries(view: SchemaView, vid: str) -> Iterator[str]:
    """The entries of a written argument, those of nested lists included.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The argument's value.

    Yields
    ------
    str
        The value itself, or each entry of a list that is no list.
    """
    if view.kind(vid) not in _LISTS:
        yield vid
        return
    for entry in _children(view, vid):
        yield from _entries(view, entry)


def relaxed_boundaries(view: SchemaView) -> list[Edit]:
    """Refuse each relaxed law written with a probability of zero or one.

    Parameters
    ----------
    view : SchemaView
        The source revision's parse of the file.

    Returns
    -------
    list[Edit]
        Empty: the row rewrites nothing.

    Raises
    ------
    MigrationError
        At the first such probability.
    """
    applications = sorted(
        (v.id for v in view.schema.vertices if view.kind(v.id) in _APPLICATIONS),
        key=view.span,
    )
    for application in applications:
        applied = view.field(application, _APPLICATIONS[view.kind(application)])
        if applied is None or view.text(applied) not in RELAXED_FAMILIES:
            continue
        for argument in _children(view, application):
            if view.kind(argument) not in _NAMED:
                continue
            named = (
                "name" if view.kind(argument) == "let_named_argument" else "parameter"
            )
            parameter = view.field(argument, named)
            value = view.field(argument, "value")
            if parameter is None or value is None or view.text(parameter) != "probs":
                continue
            _refuse_boundaries(view, view.text(applied), value)
    return []


def _refuse_boundaries(view: SchemaView, family: str, value: str) -> None:
    """Refuse the closed numbers of one argument that lie on the boundary.

    Parameters
    ----------
    view : SchemaView
        The parse.
    family : str
        The family, for the message.
    value : str
        The argument's value.

    Raises
    ------
    MigrationError
        At the first entry that is zero, or that is one where the entry is a
        success probability or leaves the other categories none.
    """
    entries = tuple(_entries(view, value))
    if view.kind(value) in _LISTS and family == "RelaxedOneHotCategorical":
        # One category holds the whole mass by definition of the simplex; an
        # entry of one beside others shows as their zero.
        outside: tuple[Fraction, ...] = (Fraction(0),)
    else:
        outside = (Fraction(0), Fraction(1))
    for entry in entries:
        if _value(view, entry) not in outside:
            continue
        raise refusal(
            view,
            view.span(entry)[0],
            f"`{family}` has no density where a probability is zero or one, and "
            "the released density there was that of a probability moved inside "
            "by the rounding of the run",
            "a probability strictly between zero and one, or the law's `logits`,",
        )


_WRITTEN = b"""object One : FinSet 1
object Values : Real 1

program soft : One -> Values
    let x <- sample RelaxedBernoulli(temperature=0.5, probs=%s)
    return x
"""

FEATURE = Feature(
    name="open_probabilities",
    file_collectors=(relaxed_boundaries,),
    probes=(
        IdentityProbe(name="probability-inside", source=_WRITTEN % b"0.5"),
        IdentityProbe(
            name="closed-domain-at-its-boundary",
            source=_WRITTEN.replace(
                b"RelaxedBernoulli(temperature=0.5, probs=%s)", b"Bernoulli(probs=0.0)"
            ).replace(b"Real 1", b"FinSet 2"),
        ),
    ),
    cuts=(
        Cut(
            name="probability-at-its-boundary",
            source=_WRITTEN % b"1.0",
            line=5,
            column=61,
            replacement="a probability strictly between zero and one",
        ),
    ),
)
