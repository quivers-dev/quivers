"""Helper models shared by multiple ast_nodes submodules."""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel

# ---------------------------------------------------------------------------
# axis-role surface: per-distribution event / batch axis specification
# ---------------------------------------------------------------------------


class Statement(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Sum of top-level statement kinds."""


class AxisSpec(SettledModel):
    """Axis-role specification on a distribution clause.

    Surface form: ``over <axes> [iid over <axes>]``.

    ``over`` names the event axes, the axes on which the family's
    joint structure (an MVN covariance, a MatrixNormal Kronecker pair,
    a GP kernel) lives.  The axis count must match the family's
    declared event rank; the positional ordering corresponds
    positionally to the family's event-axis ordering.

    ``iid_over`` is an optional readability assertion naming the batch
    axes (the complement of ``over`` in the surrounding morphism's
    type signature).  Inconsistency with the type signature or with
    ``over`` is a compile-time error.

    Axis names resolve against the named factors of the surrounding
    morphism's dom/cod.  The reserved tokens ``dom`` and ``cod`` are
    legal shortcuts only when the corresponding side is a single
    unfactored object.
    """

    over: tuple[str, ...]
    iid_over: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


class RunArgument(SettledModel):
    """The runs one parameter of a site varies with.

    Parameters
    ----------
    parameter
        The parameter's name, as the site writes it.
    axes
        The positions of those runs among the site's run axes. They are the
        argument's leading axes, in this order.
    """

    parameter: str
    axes: tuple[int, ...] = ()


class RunAxes(SettledModel):
    """The leading axes of a site that are the runs of the program it is in.

    A program drawn over a plate runs at each of the plate's positions, and
    each of its sites holds every run's draw. The runs are the caller's, so
    they are no axes the program's own parameters can be over.

    Parameters
    ----------
    count
        How many leading axes of the site are runs.
    index
        How many axes after the runs are the program's own annotation of the
        site. A law is read at each of their elements, as it is at each run;
        an axis of the site's ``over`` clause is one the law has itself.
    arguments
        The runs each parameter varies with. A parameter it leaves out holds
        a law that varies with the run.
    """

    count: int
    index: int = 0
    arguments: tuple[RunArgument, ...] = ()

    def of(self, parameter: str) -> tuple[int, ...] | None:
        """The runs a parameter varies with.

        Parameters
        ----------
        parameter : str
            The parameter's name, as the site writes it.

        Returns
        -------
        tuple[int, ...] | None
            Their positions among the run axes, or ``None`` when the site
            does not state them.
        """
        return next(
            (entry.axes for entry in self.arguments if entry.parameter == parameter),
            None,
        )


# ---------------------------------------------------------------------------
# composition-level type alias used by CompositionDecl
# ---------------------------------------------------------------------------

type CompositionLevel = Literal["algebra", "semigroupoid", "magmoid", "rule"]
"""Algebraic level the file declares for its composition rule.

The four levels correspond to the
[`quivers.core.algebras.CompositionRule`][quivers.core.algebras.CompositionRule]-hierarchy:

* ``"algebra"`` requires a full `Algebra` (unit, zero,
  meet, negate, identity, dagger, cup/cap).
* ``"semigroupoid"`` requires a `Semigroupoid`
  (associative composition, no identity required); every `Semiring`
  algebra qualifies.
* ``"magmoid"`` requires a `Magmoid`, a rule declared to satisfy
  no composition law.
* ``"composition_rule"`` is permissive: any
  `CompositionRule` is accepted.
"""

# ---------------------------------------------------------------------------
# Option block: one ``[k=v, ...]`` syntax for every declaration
# ---------------------------------------------------------------------------


class OptionValue(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Value inhabiting one entry of an option block.

    Surface shapes:

    * Bare flag ``[role]`` -> `OptionFlag` (no value)
    * ``role=parameter`` -> `OptionName` (identifier)
    * ``depth=8`` / ``scale=0.1`` -> `OptionNumber`
    * ``path="lex.tsv"`` -> `OptionString`
    * ``over=[a, b]`` -> `OptionList`
    * ``via=product(a, b)`` -> `OptionCall`
    * ``type=D.Option[Int]`` -> `quivers.dsl.ast_nodes.qiec.OptionType`
    """


class OptionFlag(OptionValue):
    """A bare key with no value (e.g. ``[learnable]``)."""

    kind: Literal["option_flag"] = "option_flag"


class OptionName(OptionValue):
    """A key bound to a bare identifier (e.g. ``role=parameter``)."""

    value: str
    kind: Literal["option_name"] = "option_name"


class OptionNumber(OptionValue):
    """A key bound to a numeric literal (e.g. ``depth=8``, ``scale=0.1``)."""

    value: float
    kind: Literal["option_number"] = "option_number"


class OptionString(OptionValue):
    """A key bound to a string literal (e.g. ``path="lex.tsv"``)."""

    value: str
    kind: Literal["option_string"] = "option_string"


class OptionList(OptionValue):
    """A key bound to a list of identifiers / numbers / strings."""

    items: tuple[OptionValue, ...] = ()
    kind: Literal["option_list"] = "option_list"


class OptionTuple(OptionValue):
    """A key bound to a parenthesized tuple, such as ``words=(spelling, sound)``."""

    items: tuple[OptionValue, ...] = ()
    kind: Literal["option_tuple"] = "option_tuple"


class OptionCall(OptionValue):
    """A key bound to a function-call value (e.g. ``via=product(a, b)``)."""

    func: str
    args: tuple[OptionValue, ...] = ()
    kind: Literal["option_call"] = "option_call"


class OptionEntry(SettledModel):
    """One ``key=value`` (or bare ``key``) entry in an option block.

    The list-of-entries layout (rather than a dict) preserves source
    order; downstream code typically realises a dict on first use.
    """

    key: str
    value: OptionValue = dx.field(default_factory=OptionFlag)
    line: int = 0
    col: int = 0


class OpenedName(SettledModel):
    """A bare label that reads as an imported constructor or as a computation.

    Name resolution records it for each declaration whose labels it reads
    (`quivers.dsl.modules.resolve.pattern_label`); the compiler reads the
    label as that declaration unless the deduction's vocabulary has the
    name (`quivers.dsl.deduction_data`). A constructor's label is recorded
    when an ``open`` or a selection list brings it into scope, and a
    computation's wherever it is declared.

    Parameters
    ----------
    name : str
        The label as written.
    reference : str
        The flat name of the constructor or the computation it reads as.
    origin : str
        The flat name of the declaration that writes the label, whose
        module is the one the label is read in.
    """

    name: str
    reference: str
    origin: str


__all__ = [
    "OpenedName",
    "Statement",
    "AxisSpec",
    "CompositionLevel",
    "OptionCall",
    "OptionEntry",
    "OptionFlag",
    "OptionList",
    "OptionName",
    "OptionNumber",
    "OptionString",
    "OptionTuple",
    "OptionValue",
]
