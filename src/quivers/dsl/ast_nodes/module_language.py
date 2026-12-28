"""The module language: signatures, structures, functors, and instances.

A `SignatureDecl` declares a module type: its items are declarations, and
the specification forms `QiecFamilySpec`, `QiecComputationSpec`,
`DeductionSpec`, `ProgramSpec`, `DistributionSpec`, and `ModuleSpec` state an
item by its kind,
type, or header alone, and `SignatureInclude` makes another signature's
items its own. A `ModuleDecl`
declares a structure (a body), a functor (parameters and a body), or a
binding of a module expression, optionally ascribed a signature
transparently or sealed. An `ImplicitDecl` makes a module a candidate for
implicit module parameters.

Static interpretation of the module graph
([`quivers.dsl.modules`][quivers.dsl.modules]) consumes every statement of
this module and removes it from the flat program the compiler sees.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.declarations import OptionEntry, ProgramParam
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.modules import MODULE_STATEMENT_TYPES
from quivers.dsl.ast_nodes.objects import ObjectExpr
from quivers.dsl.ast_nodes.rows import QiecRecordType
from quivers.dsl.ast_nodes.semirings import DeductionSemiring
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.dsl.ast_nodes.qiec import (
    QiecBinder,
    QiecEffectRow,
    QiecIndexBinder,
    QiecKindExpr,
    QiecRelationTape,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
)


class SignatureConstraint(dx.TaggedUnion, discriminator="kind"):
    """A sharing constraint refining a signature."""


class SharingConstraint(SignatureConstraint):
    """``with family T = U``: an abstract family of a signature made manifest.

    Attributes
    ----------
    name : str
        The family item of the refined signature.
    type_expr : QiecTypeExpr
        The type it equals.
    line, col : int
        The location of the constraint.
    kind : str
        The discriminator; always ``"sharing_constraint"``.
    """

    name: str
    type_expr: QiecTypeExpr
    line: int = 0
    col: int = 0
    kind: Literal["sharing_constraint"] = "sharing_constraint"


class AlphabetSharing(SignatureConstraint):
    """``with alphabet A = B``: an alphabet of a signature made the alphabet a path names.

    Attributes
    ----------
    name : str
        The alphabet item of the refined signature.
    alphabet : str
        The path of the alphabet it equals, as written.
    line, col : int
        The location of the constraint.
    kind : str
        The discriminator; always ``"alphabet_sharing"``.
    """

    name: str
    alphabet: str
    line: int = 0
    col: int = 0
    kind: Literal["alphabet_sharing"] = "alphabet_sharing"


class SignatureExpr(dx.Model):
    """A signature reference refined by sharing constraints.

    Exactly one of ``base`` and ``core`` is given.

    Attributes
    ----------
    base : str
        The signature's name, as name resolution reads it; empty for
        ``Deduction extends S``.
    core : str
        For ``Deduction extends S``, the deduction signature ``S``; empty
        otherwise.
    semiring : DeductionSemiring | None
        For ``Deduction[W = I] extends S``, the semiring parameter fixing
        the weights; ``None`` otherwise.
    constraints : tuple[SignatureConstraint, ...]
        The ``with family`` and ``with alphabet`` constraints, in order.
    line, col : int
        The location of the reference.
    """

    base: str = ""
    core: str = ""
    semiring: DeductionSemiring | None = None
    constraints: tuple[SignatureConstraint, ...] = ()
    line: int = 0
    col: int = 0

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a named signature or a deduction bound, not both.

        Raises
        ------
        ValueError
            If both or neither of ``base`` and ``core`` are given, or a
            semiring parameter or a constraint is given with ``base`` or
            ``core`` respectively.
        """
        if bool(self.base) == bool(self.core):
            raise ValueError("a signature expression names a signature or a core")
        if self.base and self.semiring is not None:
            raise ValueError("only a deduction bound takes a semiring parameter")
        if self.core and self.constraints:
            raise ValueError("a deduction bound takes no sharing constraints")


class ModuleExpr(dx.TaggedUnion, discriminator="kind"):
    """A module expression: a path, an application, or a sealing."""


class ModulePath(ModuleExpr):
    """A module named by a path (an import, a declared module, a parameter).

    Attributes
    ----------
    name : str
        The path as written.
    line, col : int
        Its location.
    """

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["module_path"] = "module_path"


class ModuleApplication(ModuleExpr):
    """A functor applied to module arguments.

    Attributes
    ----------
    functor : str
        The functor's path as written.
    arguments : tuple[ModuleExpr, ...]
        The arguments, in parameter order.
    line, col : int
        Its location.
    """

    functor: str
    arguments: tuple[ModuleExpr, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["module_application"] = "module_application"


class ModuleSeal(ModuleExpr):
    """``M :> S``: a module sealed by a signature.

    Attributes
    ----------
    module : ModuleExpr
        The sealed module.
    signature : SignatureExpr
        The signature it is sealed by.
    line, col : int
        Its location.
    """

    module: ModuleExpr
    signature: SignatureExpr
    line: int = 0
    col: int = 0
    kind: Literal["module_seal"] = "module_seal"


class ModuleParameter(dx.Model):
    """One parameter of a functor or of a computation.

    Attributes
    ----------
    name : str
        The parameter's name.
    signature : SignatureExpr
        The signature its arguments must match.
    implicit : bool
        Whether calls leave the argument to instance resolution
        (``{module S : Sig}``).
    line, col : int
        Its location.
    """

    name: str
    signature: SignatureExpr
    implicit: bool = False
    line: int = 0
    col: int = 0


class LawDecl(dx.Model):
    """A law of a signature: ``name : lhs = rhs [when guard] [within tolerance]``.

    The sides, the guard and the tolerance are value expressions in the
    signature's scope. A bare name that no declaration in scope has is a
    variable of the law, which holds at every value of its variables that
    the guard admits. A law without a guard and a tolerance is an equation;
    one with a guard is a conditional equation; one with a tolerance states
    that the sides are close and no equation.

    Attributes
    ----------
    name : str
        The law's name.
    left, right : LetExprNode
        Its sides.
    guard : LetExprNode | None
        The truth value that admits an assignment of the variables, or
        ``None`` for a law that holds at every assignment.
    tolerance : LetExprNode | None
        The largest absolute difference of two corresponding numbers of the
        sides, or ``None`` for an equality.
    line, col : int
        The location of the law.
    """

    name: str
    left: LetExprNode
    right: LetExprNode
    guard: LetExprNode | None = None
    tolerance: LetExprNode | None = None
    line: int = 0
    col: int = 0


class SignatureDecl(Statement):
    """``signature S`` with items, or ``signature S = T with ...``.

    Attributes
    ----------
    name : str
        The signature's name.
    items : tuple[Statement, ...]
        Its items, in order.
    definition : SignatureExpr | None
        The refined signature it abbreviates, for the ``=`` form.
    equations : tuple[LawDecl, ...]
        The laws of its ``equations`` blocks.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    items: tuple[Statement, ...] = ()
    definition: SignatureExpr | None = None
    equations: tuple[LawDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["signature_decl"] = "signature_decl"


class ModuleDecl(Statement):
    """``module M[(params)] [: S | :> S]`` with a body or ``= E``.

    Attributes
    ----------
    name : str
        The module's name.
    parameters : tuple[ModuleParameter, ...]
        The functor parameters (empty for a structure or a binding).
    signature : SignatureExpr | None
        The ascribed signature, if any.
    sealed : bool
        Whether the ascription seals (``:>``) rather than being
        transparent (``:``).
    definition : ModuleExpr | None
        The bound module expression, for the ``=`` form.
    body : tuple[Statement, ...]
        The body's statements, for a structure or a functor.
    tests : tuple[TestDecl, ...]
        The tests the body declares, which run at each application of the
        module, and the examples in its doc comments, each with the
        declaration it documents as its `TestDecl.subject`.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    parameters: tuple[ModuleParameter, ...] = ()
    signature: SignatureExpr | None = None
    sealed: bool = False
    definition: ModuleExpr | None = None
    body: tuple[Statement, ...] = ()
    tests: tuple[TestDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["module_decl"] = "module_decl"


class ImplicitDecl(Statement):
    """``implicit module ...``: a module offered to implicit parameters.

    Attributes
    ----------
    declaration : ModuleDecl
        The module.
    line, col : int
        The location of ``implicit``.
    """

    declaration: ModuleDecl
    line: int = 0
    col: int = 0
    kind: Literal["implicit_decl"] = "implicit_decl"


class RelationSpec(Statement):
    """The ordered tapes, scalar algebra, and closed live weights of a relation.

    A signature exposes this boundary independently of where the relation's
    arcs come from. The weights are a closed record type, written out or
    named by a type that denotes one, such as a family of the signature.
    Omitting the weights specifies an empty record.
    """

    name: str
    algebra: Literal["markov", "logprob"]
    tapes: tuple[QiecRelationTape, ...]
    weights: QiecRecordType | QiecTypeName
    realization: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_spec"] = "relation_spec"


class AlphabetSpec(Statement):
    """``alphabet A`` specifies an enumerated object in a signature.

    Attributes
    ----------
    name : str
        The object's name.
    uniquely_decodable : bool
        Whether the signature requires raw text to have at most one decoding.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    uniquely_decodable: bool = False
    kind: Literal["alphabet_spec"] = "alphabet_spec"


class QiecFamilySpec(Statement):
    """``family T[params](indices) : Type [= U]``, a family without constructors.

    Inside a signature it specifies an abstract family, or, with ``= U``,
    a manifest one. In a module, the ``= U`` form declares ``T`` a name for
    the type ``U``.

    Attributes
    ----------
    name : str
        The family's name.
    parameters : tuple[QiecBinder, ...]
        Its static parameters.
    indices : tuple[QiecIndexBinder, ...]
        Its refinable indices.
    result_kind : QiecKindExpr
        Its kind.
    definition : QiecTypeExpr | None
        The type it equals, when manifest.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    parameters: tuple[QiecBinder, ...] = ()
    indices: tuple[QiecIndexBinder, ...] = ()
    result_kind: QiecKindExpr
    definition: QiecTypeExpr | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["family_spec"] = "family_spec"


class QiecComputationSpec(Statement):
    """``define f[binders](params) : T !{row}`` without a body.

    Attributes
    ----------
    name : str
        The computation's name.
    binders : tuple[QiecBinder, ...]
        The static telescope.
    parameters : tuple[QiecValueParameter, ...]
        The value parameters.
    result_type : QiecTypeExpr
        The result type.
    effects : QiecEffectRow
        The effect row.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecValueParameter, ...] = ()
    result_type: QiecTypeExpr
    effects: QiecEffectRow
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["computation_spec"] = "computation_spec"


class DistributionSpec(Statement):
    """``distribution NAME[binders](params) [options] : TYPE`` and its members.

    A signature specifies a distribution by its header: its static binders,
    its parameters with their constraints, the type of one value, and its
    support. The members are headers, each stating a computation the
    distribution must have besides its ``log_density``.

    Attributes
    ----------
    name : str
        The distribution's name.
    binders : tuple[QiecBinder, ...]
        The static telescope, which sizes tensor parameters and the event.
    parameters : tuple[QiecValueParameter, ...]
        The parameters, in positional order.
    result_type : QiecTypeExpr
        The type of one value the distribution samples.
    options : tuple[OptionEntry, ...]
        The support and each parameter's constraint, by name.
    members : tuple[QiecComputationSpec, ...]
        The headers of the required members.
    realization : str | None
        In a match's witness, the declared distribution compared with this
        header; ``None`` for a specification the source states.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecValueParameter, ...] = ()
    result_type: QiecTypeExpr
    options: tuple[OptionEntry, ...] = ()
    members: tuple[QiecComputationSpec, ...] = ()
    realization: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["distribution_spec"] = "distribution_spec"


class DeductionSpec(Statement):
    """``deduction G : A -> B`` without a body.

    Attributes
    ----------
    name : str
        The deduction's name.
    domain, codomain : ObjectExpr
        Its header objects.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    domain: ObjectExpr
    codomain: ObjectExpr
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["deduction_spec"] = "deduction_spec"


class ProgramSpec(Statement):
    """``program p[binders](params) : A -> B returns T [options]`` without a body.

    A signature specifies a program by its header: its static binders, its
    runtime value parameters, its domain and codomain, the type of the value
    it returns, and its options (the ``effects`` summary among them).

    Attributes
    ----------
    name : str
        The program's name.
    params : tuple[str, ...] | None
        Domain-factor names, for the untyped parameter form.
    type_params : tuple[ProgramParam, ...] | None
        Object, morphism, and scalar parameters.
    binders : tuple[QiecBinder, ...]
        The static telescope.
    value_parameters : tuple[QiecValueParameter, ...]
        The typed runtime value parameters.
    domain, codomain : ObjectExpr
        The program's header objects.
    result_type : QiecTypeExpr
        The type of the value the program returns.
    options : tuple[OptionEntry, ...]
        The header's option block.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    params: tuple[str, ...] | None = None
    type_params: tuple[ProgramParam, ...] | None = None
    binders: tuple[QiecBinder, ...] = ()
    value_parameters: tuple[QiecValueParameter, ...] = ()
    domain: ObjectExpr
    codomain: ObjectExpr
    result_type: QiecTypeExpr
    options: tuple[OptionEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["program_spec"] = "program_spec"


class ModuleSpec(Statement):
    """``module M : S`` without a body: a nested module specified by a signature.

    Attributes
    ----------
    name : str
        The nested module's name.
    signature : SignatureExpr
        The signature it must match.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the declaration.
    """

    name: str
    signature: SignatureExpr
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["module_spec"] = "module_spec"


class SignatureInclude(Statement):
    """``include S``: every item of ``S`` is an item of the enclosing signature.

    Attributes
    ----------
    signature : SignatureExpr
        The included signature, with any sharing constraints.
    line, col : int
        The location of ``include``.
    """

    signature: SignatureExpr
    line: int = 0
    col: int = 0
    kind: Literal["signature_include"] = "signature_include"


MODULE_LANGUAGE_STATEMENT_TYPES: tuple[type[Statement], ...] = (
    SignatureDecl,
    ModuleDecl,
    ImplicitDecl,
    AlphabetSpec,
    RelationSpec,
    QiecComputationSpec,
    DeductionSpec,
    DistributionSpec,
    ProgramSpec,
    ModuleSpec,
    SignatureInclude,
)
"""Module-language statements, which static interpretation consumes."""


CHECKING_STATEMENT_TYPES: tuple[type[Statement], ...] = (RelationSpec, DistributionSpec)
"""Specifications a checking program declares its abstract items by.

The run-time program has a declaration for each in their place."""


INTERPRETED_STATEMENT_TYPES: tuple[type[Statement], ...] = (
    *MODULE_STATEMENT_TYPES,
    *MODULE_LANGUAGE_STATEMENT_TYPES,
    QiecFamilySpec,
)
"""Every statement a flat run-time program is without.

A family with no constructors is among them: an abstract one is a
signature's item, and a defined one is a name for the type it equals."""


__all__ = [
    "AlphabetSpec",
    "RelationSpec",
    "DeductionSpec",
    "DistributionSpec",
    "ImplicitDecl",
    "CHECKING_STATEMENT_TYPES",
    "INTERPRETED_STATEMENT_TYPES",
    "MODULE_LANGUAGE_STATEMENT_TYPES",
    "ModuleApplication",
    "ModuleDecl",
    "ModuleExpr",
    "ModuleParameter",
    "ModulePath",
    "ModuleSeal",
    "ModuleSpec",
    "ProgramSpec",
    "QiecComputationSpec",
    "QiecFamilySpec",
    "AlphabetSharing",
    "SharingConstraint",
    "SignatureConstraint",
    "SignatureDecl",
    "SignatureExpr",
    "SignatureInclude",
]
