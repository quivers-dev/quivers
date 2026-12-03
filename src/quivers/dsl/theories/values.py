"""The values the theory layer elaborates declarations to.

A `TheoryValue` is a presentation with its identity of origin: the flat
panproto theory, the presentations it includes, and the origin of every
symbol and law. A `CheckedView` is a theory morphism with one
`ObligationRecord` per equation of its domain. A `CheckedModel` is a
finite model of a theory. An `ExtensionRecord` classifies an inclusion as
definitional, conservative, or neither. `TheoryError` is a located
refusal.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx
import panproto

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.gat import (
    ComposedTheory,
    FiniteModel,
    MorphismRecord,
    UnitPair,
    Witness,
)

type MemberKind = Literal["sort", "op", "eq", "rule"]
"""The kinds of symbol and law a presentation has."""

type LawStatus = Literal["established", "assumed"]
"""How a law is known to hold: proved by the checker, or assumed.

A law that is assumed may still be checked in finite models; the models it
was checked in are recorded beside its status."""

type Classification = Literal["definitional", "conservative", "neither", "undetermined"]
"""What an extension of a theory is known to be."""


class TheoryError(ValueError):
    """A theory, view, or model declaration the checker refuses.

    Parameters
    ----------
    message : str
        What is wrong, naming the symbols, laws, and theories involved.
    line, col : int
        The source position of the offending declaration or entry.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col


class Member(dx.Model):
    """A sort, operation, equation, or rule of a presentation and its origin.

    Parameters
    ----------
    kind : MemberKind
        What it is.
    name : str
        Its name in the flat theory. A sort or operation keeps the name it
        was declared with; a law is qualified by its origin, as
        ``Monoid.assoc``.
    origin : str
        The theory that declares it.
    local : str
        Its name as declared.
    line, col : int
        Where it is declared.
    """

    kind: MemberKind
    name: str
    origin: str
    local: str
    line: int = 0
    col: int = 0


class TheoryParameter(dx.Model):
    """A parameter of a generic theory.

    Parameters
    ----------
    name : str
        The parameter's name.
    theory : str
        The origin of the theory it ranges over.
    """

    name: str
    theory: str


class RuleCheck(dx.Model):
    """What the checker found about a theory's rules.

    Parameters
    ----------
    termination : LawStatus
        ``"established"`` when panproto's lexicographic path ordering
        orients every rule, ``"assumed"`` when the theory assumes it.
    confluence : LawStatus
        ``"established"`` when every critical pair joins.
    """

    termination: LawStatus = "established"
    confluence: LawStatus = "established"


class TheoryValue(ValueModel):
    """A presentation with its identity of origin.

    Parameters
    ----------
    name : str
        The origin: the declaration's name, or the text of the theory
        expression that built it. Two values with one origin are the same
        theory.
    theory : panproto.Theory
        The flat presentation.
    own : panproto.Theory
        The flat signature with only the laws this origin declares.
    signature : panproto.Theory
        The flat signature without laws.
    members : tuple of Member
        Every sort, operation, equation, and rule, with its origin.
    includes : tuple of str
        The origins it includes directly.
    closure : tuple of str
        Every origin it includes, directly or not, each after the origins
        it includes.
    parameters : tuple of TheoryParameter
        The parameters of a generic theory.
    composition : ComposedTheory or None
        The colimit panproto computed, with its provenance and report.
    rules : RuleCheck
        What is known of its rules.
    line, col : int
        Where it is declared.
    """

    name: str
    theory: panproto.Theory = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    own: panproto.Theory = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    signature: panproto.Theory = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    members: tuple[Member, ...] = ()
    includes: tuple[str, ...] = ()
    closure: tuple[str, ...] = ()
    parameters: tuple[TheoryParameter, ...] = ()
    composition: ComposedTheory | None = None
    rules: RuleCheck = dx.field(default_factory=RuleCheck)
    line: int = 0
    col: int = 0

    def member(self, kind: MemberKind, name: str) -> Member | None:
        """The member of one kind with one flat name.

        Parameters
        ----------
        kind : MemberKind
            The kind.
        name : str
            The flat name.

        Returns
        -------
        Member or None
            The member, or ``None`` when there is none.
        """
        for member in self.members:
            if member.kind == kind and member.name == name:
                return member
        return None

    def names(self, *kinds: MemberKind) -> tuple[str, ...]:
        """The flat names of every member of the given kinds.

        Parameters
        ----------
        *kinds : MemberKind
            The kinds.

        Returns
        -------
        tuple of str
            The names, in member order.
        """
        return tuple(m.name for m in self.members if m.kind in kinds)

    def own_members(self) -> tuple[Member, ...]:
        """The members whose origin is this theory.

        Returns
        -------
        tuple of Member
            The members it declares itself.
        """
        return tuple(m for m in self.members if m.origin == self.name)

    def reaches(self, origin: str) -> bool:
        """Whether this theory is ``origin`` or includes it.

        Parameters
        ----------
        origin : str
            An origin.

        Returns
        -------
        bool
            Whether ``origin`` is this theory or in its closure.
        """
        return origin == self.name or origin in self.closure


class ObligationRecord(dx.Model):
    """One equation of a view's domain and what is known of its image.

    Parameters
    ----------
    equation : Member
        The equation in the domain.
    lhs, rhs : str
        Its two sides.
    image_lhs, image_rhs : str
        Their images in the codomain.
    status : LawStatus
        ``"established"`` when panproto derives the image from the
        codomain's laws, ``"assumed"`` when the view assumes it.
    witness : Witness or None
        The derivation, for an established obligation.
    reason : str
        Why the checker did not establish it, for an assumed obligation.
    checked_in : tuple of str
        The models of the codomain the image was checked in.
    """

    equation: Member
    lhs: str
    rhs: str
    image_lhs: str
    image_rhs: str
    status: LawStatus
    witness: Witness | None = None
    reason: str = ""
    checked_in: tuple[str, ...] = ()


class CheckedView(dx.Model):
    """A theory morphism and the status of every obligation it incurs.

    Parameters
    ----------
    name : str
        The view's name.
    domain : str
        The origin of its domain.
    codomain : str
        The origin of its codomain.
    morphism : MorphismRecord
        The morphism panproto checked.
    obligations : tuple of ObligationRecord
        One per equation of the domain, in declaration order.
    line, col : int
        Where it is declared.
    """

    name: str
    domain: str
    codomain: str
    morphism: MorphismRecord
    obligations: tuple[ObligationRecord, ...] = ()
    line: int = 0
    col: int = 0


class SymbolInterpretation(dx.Model):
    """What interprets one sort or operation in a model.

    Parameters
    ----------
    symbol : str
        The sort or operation.
    value : str
        The QIEC type or computation that interprets it.
    """

    symbol: str
    value: str


class CheckedModel(dx.Model):
    """A finite model of a theory, checked against its laws.

    Parameters
    ----------
    name : str
        The model's name.
    theory : str
        The origin of the theory it is a model of.
    model : FiniteModel
        Its carriers and operation tables.
    interpretations : tuple of SymbolInterpretation
        The QIEC type of each sort and computation of each operation, for
        a model given by them.
    construction : str
        ``""`` for a model given by interpretations, ``"reduct"`` or
        ``"free"`` for a constructed one.
    source : str
        The model a constructed model starts from.
    view : str
        The view it is constructed along.
    unit : tuple of UnitPair
        The unit of a free extension.
    line, col : int
        Where it is declared.
    """

    name: str
    theory: str
    model: FiniteModel
    interpretations: tuple[SymbolInterpretation, ...] = ()
    construction: Literal["", "reduct", "free"] = ""
    source: str = ""
    view: str = ""
    unit: tuple[UnitPair, ...] = ()
    line: int = 0
    col: int = 0


class ExtensionWitness(dx.Model):
    """A model of the included theory with no expansion to the extension.

    Parameters
    ----------
    model : str
        The model.
    sort : str
        A sort of the included theory.
    left, right : str
        Two distinct elements of the sort the extension identifies.
    """

    model: str
    sort: str
    left: str
    right: str


class ExtensionRecord(dx.Model):
    """The classification of one inclusion of a theory into another.

    Parameters
    ----------
    theory : str
        The extension.
    included : str
        The included theory.
    classification : Classification
        What the checker found: ``"definitional"`` (every model of the
        included theory has exactly one expansion), ``"conservative"``
        (every model has one), ``"neither"`` (some model has none), or
        ``"undetermined"``.
    declared : Classification or None
        The classification the declaration states, if any.
    status : LawStatus
        ``"established"`` for a classification the checker proved or
        refuted, ``"assumed"`` for a declared one it records unproved.
    reason : str
        The argument for the classification.
    witness : ExtensionWitness or None
        The model with no expansion, for ``"neither"``.
    search_bound : int or None
        The most elements per sort the model search tried, when the
        inclusion asked for one; an ``"undetermined"`` classification then
        holds within this bound only.
    searched_models : int
        The models of the included theory the search examined.
    line, col : int
        Where the inclusion is written.
    """

    theory: str
    included: str
    classification: Classification
    declared: Classification | None = None
    status: LawStatus = "established"
    reason: str = ""
    witness: ExtensionWitness | None = None
    search_bound: int | None = None
    searched_models: int = 0
    line: int = 0
    col: int = 0


__all__ = [
    "CheckedModel",
    "CheckedView",
    "Classification",
    "ExtensionRecord",
    "ExtensionWitness",
    "LawStatus",
    "Member",
    "MemberKind",
    "ObligationRecord",
    "RuleCheck",
    "SymbolInterpretation",
    "TheoryError",
    "TheoryParameter",
    "TheoryValue",
]
