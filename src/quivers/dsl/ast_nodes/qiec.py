"""Typed source AST for the Quivers Indexed Effect Core surface.

These nodes describe authored QVR syntax, not stable QIEC identities.  Stable
nominal identifiers, lexical instance identifiers, static scopes, and source
provenance are derived by the QVR-to-QIEC lowerer from names and the source
locations carried by every node here.

The QIEC surface uses distinct nodes alongside the categorical-object and
structural-signature ASTs.  In particular, :class:`QiecEffectRef` is not
an ``ObjectEffectApply`` and :class:`QiecFamilyConstructor` is not the
structural-signature ``ConstructorDecl``.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry, OptionValue, Statement
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.semirings import DeductionSemiring


# ---------------------------------------------------------------------------
# Kinds, index terms, and heterogeneous telescopes
# ---------------------------------------------------------------------------


class QiecKindExpr(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A QIEC kind appearing in source."""


class QiecTypeKind(QiecKindExpr):
    """The kind ``Type`` of value types.

    Parameters
    ----------
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_type_kind"``.
    """

    line: int = 0
    col: int = 0
    kind: Literal["qiec_type_kind"] = "qiec_type_kind"


class QiecFiniteKind(QiecKindExpr):
    """The kind ``FinSet`` of the value types with finitely many values.

    A signature's ``family T : FinSet`` is matched by any type a tensor axis
    ranges over, so generic code uses ``T`` as an axis, a ``for`` range or a
    plate, its size known only where a module is given.

    Parameters
    ----------
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_finite_kind"``.
    """

    line: int = 0
    col: int = 0
    kind: Literal["qiec_finite_kind"] = "qiec_finite_kind"


class QiecEffectKind(QiecKindExpr):
    """The kind ``Effect`` of effect interfaces.

    Parameters
    ----------
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_effect_kind"``.
    """

    line: int = 0
    col: int = 0
    kind: Literal["qiec_effect_kind"] = "qiec_effect_kind"


class QiecIndexExpr(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A source-level term in a closed index sort."""


class QiecIndexName(QiecIndexExpr):
    """A reference to an index binder in scope.

    Parameters
    ----------
    name
        The binder's name.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_index_name"``.
    """

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_index_name"] = "qiec_index_name"


class QiecIndexLiteral(QiecIndexExpr):
    """A natural-number index literal.

    Parameters
    ----------
    value
        The literal's value.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_index_literal"``.
    """

    value: int
    line: int = 0
    col: int = 0
    kind: Literal["qiec_index_literal"] = "qiec_index_literal"


class QiecIndexApplication(QiecIndexExpr):
    """A user index-sort constructor applied to index arguments.

    Parameters
    ----------
    constructor
        The constructor's name.
    arguments
        The index arguments, in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_index_application"``.
    """

    constructor: str
    arguments: tuple[QiecIndexExpr, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_index_application"] = "qiec_index_application"


class QiecShapeIndex(QiecIndexExpr):
    """A shape written as a bracketed list of dimensions.

    Parameters
    ----------
    dimensions
        The dimension indices, outermost first.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_shape_index"``.
    """

    dimensions: tuple[QiecIndexExpr, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_shape_index"] = "qiec_shape_index"


class QiecIndexSort(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A closed index sort annotation."""


class QiecNatSort(QiecIndexSort):
    """The sort ``Nat`` of natural-number indices.

    Parameters
    ----------
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_nat_sort"``.
    """

    line: int = 0
    col: int = 0
    kind: Literal["qiec_nat_sort"] = "qiec_nat_sort"


class QiecShapeSort(QiecIndexSort):
    """The sort of shapes, of a fixed rank or of any rank.

    Parameters
    ----------
    rank
        The rank a shape must have, or ``None`` for any rank.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_shape_sort"``.
    """

    rank: int | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_shape_sort"] = "qiec_shape_sort"


class QiecContextSort(QiecIndexSort):
    """The sort of contexts over a structural signature.

    Parameters
    ----------
    signature
        The signature's name.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_context_sort"``.
    """

    signature: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_context_sort"] = "qiec_context_sort"


class QiecUserIndexSort(QiecIndexSort):
    """A reference to a user-declared closed index sort.

    Parameters
    ----------
    name
        The sort's name.
    scopes
        For a sort of a syntax written ``S[n, ...]``, the variables between
        the brackets, one for each sort of variables its terms can hold: the
        binder ranges over the terms whose free variables all lie below
        them. Empty when unscoped.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_user_index_sort"``.
    """

    name: str
    scopes: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_user_index_sort"] = "qiec_user_index_sort"


class QiecBinder(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """One entry in a heterogeneous static telescope."""


class QiecTypeBinder(QiecBinder):
    """A telescope binder of kind ``Type`` or ``Effect``.

    Parameters
    ----------
    name
        The binder's name.
    binder_kind
        The kind the binder ranges over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_type_binder"``.
    """

    name: str
    binder_kind: QiecKindExpr
    line: int = 0
    col: int = 0
    kind: Literal["qiec_type_binder"] = "qiec_type_binder"


class QiecIndexBinder(QiecBinder):
    """A telescope binder over a closed index sort.

    Parameters
    ----------
    name
        The binder's name.
    sort
        The sort the binder ranges over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_index_binder"``.
    """

    name: str
    sort: QiecIndexSort
    line: int = 0
    col: int = 0
    kind: Literal["qiec_index_binder"] = "qiec_index_binder"


class QiecEffectBinder(QiecBinder):
    """A telescope binder over effect interfaces.

    Parameters
    ----------
    name
        The binder's name.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_effect_binder"``.
    """

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_effect_binder"] = "qiec_effect_binder"


class QiecIndexConstructor(SettledModel):
    """One constructor of a closed user-defined index sort."""

    name: str
    arguments: tuple[QiecIndexSort, ...] = ()
    line: int = 0
    col: int = 0


# ---------------------------------------------------------------------------
# Static type and effect terms
# ---------------------------------------------------------------------------


class QiecTypeExpr(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A value type in the QIEC source stratum."""


type QiecStaticArgument = QiecTypeExpr | QiecIndexLiteral
"""A static argument: a type or effect written as type syntax, or an index literal."""


class QiecTypeName(QiecTypeExpr):
    """A reference to a type by name: a primitive, a binder, or a declared family without arguments.

    Parameters
    ----------
    name
        The type's name.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_type_name"``.
    """

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_type_name"] = "qiec_type_name"


class QiecTypeApplication(QiecTypeExpr):
    """A type constructor applied to static arguments and indices.

    Parameters
    ----------
    constructor
        The constructor's name.
    static_arguments
        The uniform type arguments, in order.
    indices
        The refinable index arguments, in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_type_application"``.
    """

    constructor: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    indices: tuple[QiecIndexExpr, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_type_application"] = "qiec_type_application"


class OptionType(OptionValue):
    """An option key bound to an applied type, such as ``type=D.Option[Int]``.

    Parameters
    ----------
    type
        The written type.
    kind
        The discriminator; always ``"option_type"``.
    """

    type: QiecTypeApplication
    kind: Literal["option_type"] = "option_type"


class QiecProductType(QiecTypeExpr):
    """A finite product ``A * B * C``, one component per factor of an unparenthesized chain.

    A parenthesized product is one component: ``(A * B) * C`` has two
    components, the first of them a product, while ``A * B * C`` has three.
    A component that is itself a product therefore always comes from
    parentheses. In a static argument the same node is the size product
    ``2 * n`` when the binder it instantiates is an index binder, so a
    component there may be an index literal; elsewhere a component is a
    type.

    Parameters
    ----------
    components
        The factors, in order: at least two.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_product_type"``.
    """

    components: tuple[QiecStaticArgument, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_product_type"] = "qiec_product_type"


class QiecSumType(QiecTypeExpr):
    """A positional sum ``A + B + C``, one summand per term of an unparenthesized chain.

    A parenthesized sum is one summand: ``(A + B) + C`` has two summands,
    the first of them a sum, while ``A + B + C`` has three. ``*`` binds
    tighter than ``+``, so a summand may be a product. In a static argument
    the same node is the size sum ``n + 1`` when the binder it instantiates
    is an index binder, so a summand there may be an index literal;
    elsewhere a summand is a type.

    Parameters
    ----------
    summands
        The summands, in order: at least two.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_sum_type"``.
    """

    summands: tuple[QiecStaticArgument, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_sum_type"] = "qiec_sum_type"


class DerivingClass(SettledModel):
    """One class of a ``deriving (...)`` clause, as in ``Quote[Term via q]``.

    Parameters
    ----------
    name
        The class, which names the meta computation that handles it.
    static_arguments
        The static arguments written in brackets before ``via``, in order.
    morphisms
        The meta computations named after ``via``, in order; each is
        evaluated at check time and its value passed to the handler.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    morphisms: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


class QiecEffectRef(SettledModel):
    """An applied effect interface such as ``State[Int]``."""

    name: str
    arguments: tuple[QiecStaticArgument, ...] = ()
    line: int = 0
    col: int = 0


# ---------------------------------------------------------------------------
# Effect rows and signature members
# ---------------------------------------------------------------------------


class QiecRowEntry(SettledModel):
    """A named lexical effect instance in an effect row."""

    instance: str
    line: int = 0
    col: int = 0


class QiecEffectRow(SettledModel):
    """Explicit row entries plus an optional constrained open tail."""

    entries: tuple[QiecRowEntry, ...] = ()
    tail: str | None = None
    lacks: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


class QiecFunctionType(QiecTypeExpr):
    """A function type between value types.

    Parameters
    ----------
    parameter
        The parameter type.
    result
        The result type.
    row
        The effect row an application performs, or None for a pure
        function.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_function_type"``.
    """

    parameter: QiecTypeExpr
    result: QiecTypeExpr
    row: QiecEffectRow | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_function_type"] = "qiec_function_type"


class QiecValueParameter(SettledModel):
    """One typed value parameter of a computation declaration.

    Parameters
    ----------
    name
        The parameter's name.
    type_expr
        The parameter's type.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    type_expr: QiecTypeExpr
    line: int = 0
    col: int = 0


class QiecModuleConstraint(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A sharing constraint on a module parameter's signature."""


class QiecModuleSharing(QiecModuleConstraint):
    """``with family T = U`` on a module parameter's signature.

    Parameters
    ----------
    name
        The family item of the signature.
    type_expr
        The type it equals.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_module_sharing"``.
    """

    name: str
    type_expr: QiecTypeExpr
    line: int = 0
    col: int = 0
    kind: Literal["qiec_module_sharing"] = "qiec_module_sharing"


class QiecModuleAlphabetSharing(QiecModuleConstraint):
    """``with alphabet A = B`` on a module parameter's signature.

    Parameters
    ----------
    name
        The alphabet item of the signature.
    alphabet
        The path of the alphabet it equals, as written.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_module_alphabet_sharing"``.
    """

    name: str
    alphabet: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_module_alphabet_sharing"] = "qiec_module_alphabet_sharing"


class QiecModuleBinder(SettledModel):
    """A module parameter of a computation.

    Parameters
    ----------
    name
        The parameter's name.
    signature
        The signature's name, as name resolution reads it; empty for a
        deduction parameter.
    constraints
        Its ``with family`` and ``with alphabet`` constraints, in order.
    core
        For ``module D : Deduction extends S``, the deduction signature
        ``S`` every deduction passed for it extends; empty otherwise.
    semiring
        For ``module D : Deduction[W = I] extends S``, the semiring
        instance every deduction passed for it runs in; ``None`` when the
        bound leaves the weights abstract.
    implicit
        Whether calls leave the argument to instance resolution.
    position
        Its index among all the computation's parameters.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    signature: str
    constraints: tuple[QiecModuleConstraint, ...] = ()
    implicit: bool = False
    position: int = 0
    line: int = 0
    col: int = 0
    core: str = ""
    semiring: DeductionSemiring | None = None


class QiecFamilyConstructor(SettledModel):
    """A GADT constructor with a local telescope and refined result."""

    name: str
    binders: tuple[QiecBinder, ...] = ()
    arguments: tuple[QiecTypeExpr, ...] = ()
    result: QiecTypeExpr
    line: int = 0
    col: int = 0


class QiecOperationDecl(SettledModel):
    """One operation of an effect interface declaration.

    Parameters
    ----------
    name
        The operation's name.
    binders
        The operation's own static telescope.
    arguments
        The argument types, in order.
    result
        The result type.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    arguments: tuple[QiecTypeExpr, ...] = ()
    result: QiecTypeExpr
    line: int = 0
    col: int = 0


type QiecResumptionGrade = Literal["0", "aff", "1", "omega", "interval"]
"""How many times an operation clause may resume its continuation.

``"0"`` never resumes, ``"aff"`` resumes at most once, ``"1"`` resumes
exactly once, and ``"omega"`` resumes any number of times. The
``"interval"`` form uses the clause's inclusive integer bounds.
"""


class QiecHandlerClause(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """One clause of a handler declaration.

    A handler answers a returning computation and each operation it
    covers, and those are different shapes: the return clause binds a
    value, an operation clause binds the operation's arguments and may
    resume.
    """


# ---------------------------------------------------------------------------
# Values and computations
# ---------------------------------------------------------------------------


QiecValue = LetExprNode
"""A QIEC value, which is the shared pure-expression tree.

Variables, literals, operators, tuples, and builtin applications are
the same nodes a ``program`` let step uses; constructor application
joins that tree, so there is one value language rather than two
isomorphic ones.
"""


class QiecConstructorValue(LetExprNode):
    """A constructor or function applied to explicit static arguments, ``C[..](..)``.

    An application without static arguments is an ordinary call,
    [`LetExprCall`][quivers.dsl.ast_nodes.LetExprCall], resolved to the
    constructor during elaboration. The head may also name a computation or
    a builtin that takes static arguments, as in ``inj[1](x)`` or
    ``reindex_axis[Fin 6](x, axis=0)``.

    Parameters
    ----------
    constructor
        The constructor's or function's name, qualified by its family as in
        ``Vec.Cons`` when the bare name is ambiguous.
    static_arguments
        The family parameters and constructor-local static arguments.
    fields
        The argument values, in the order written.
    field_names
        The names of named arguments, parallel to ``fields``, with an empty
        name for a positional argument; empty when every argument is
        positional, as for [`LetExprCall`][quivers.dsl.ast_nodes.LetExprCall].
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_constructor_value"``.
    """

    constructor: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    fields: tuple[QiecValue, ...] = ()
    field_names: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_constructor_value"] = "qiec_constructor_value"


class QiecAnnotatedValue(LetExprNode):
    """A value checked against a stated type, ``(e : T)``.

    Parameters
    ----------
    value
        The value checked.
    type_expr
        The type it is checked against.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_annotated_value"``.
    """

    value: QiecValue
    type_expr: QiecTypeExpr
    line: int = 0
    col: int = 0
    kind: Literal["qiec_annotated_value"] = "qiec_annotated_value"


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------


class QiecPattern(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A pattern in a ``case`` branch head or a destructuring ``let``."""


class QiecWildcardPattern(QiecPattern):
    """``_``, matching any value and binding nothing.

    Parameters
    ----------
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_wildcard_pattern"``.
    """

    line: int = 0
    col: int = 0
    kind: Literal["qiec_wildcard_pattern"] = "qiec_wildcard_pattern"


class QiecNamePattern(QiecPattern):
    """A bare name, ``x`` or ``x : T``.

    The name is a nullary constructor when the type the pattern is checked
    against declares one of that name, and a variable binding the matched
    value otherwise.

    Parameters
    ----------
    name
        The name written.
    type_expr
        The annotated type, or ``None``.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_name_pattern"``.
    """

    name: str
    type_expr: QiecTypeExpr | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_name_pattern"] = "qiec_name_pattern"


class QiecConstructorPattern(QiecPattern):
    """A constructor applied to sub-patterns, ``C[k](p, q)``.

    The name also resolves to a pattern synonym when one of that name is
    declared.

    Parameters
    ----------
    constructor
        The constructor or pattern synonym named.
    static_binders
        The names the constructor's own static telescope binds.
    positions
        The static positions written instead of binders, as in the
        injection ``inj[1](p)`` into the second summand of a sum; empty
        when the brackets bind names or are absent. At most one of
        ``static_binders`` and ``positions`` is non-empty.
    arguments
        The sub-patterns, one per field, in declaration order.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_constructor_pattern"``.
    """

    constructor: str
    static_binders: tuple[QiecTypeName, ...] = ()
    positions: tuple[int, ...] = ()
    arguments: tuple[QiecPattern, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_constructor_pattern"] = "qiec_constructor_pattern"


class QiecBinderPattern(QiecPattern):
    """``x y. p``, opening a constructor argument that binds variables.

    Legal only as a constructor argument whose declaration binds as many
    variables as there are names.

    Parameters
    ----------
    binders
        The names given to the bound variables, in binding order.
    body
        The pattern the argument's body is matched against.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_binder_pattern"``.
    """

    binders: tuple[str, ...]
    body: QiecPattern
    line: int = 0
    col: int = 0
    kind: Literal["qiec_binder_pattern"] = "qiec_binder_pattern"


class QiecLiteralPattern(QiecPattern):
    """A literal, ``3``, ``-1``, ``"name"``, ``true``, or ``unit``.

    Parameters
    ----------
    value
        The literal as an expression node.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_literal_pattern"``.
    """

    value: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["qiec_literal_pattern"] = "qiec_literal_pattern"


class QiecTuplePattern(QiecPattern):
    """``(p, q, ...)``, matching a product component by component.

    Parameters
    ----------
    items
        The component patterns, at least two.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_tuple_pattern"``.
    """

    items: tuple[QiecPattern, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_tuple_pattern"] = "qiec_tuple_pattern"


class QiecRecordFieldPattern(SettledModel):
    """One labelled component of a record pattern.

    Parameters
    ----------
    label
        The component's label.
    pattern
        The component's pattern, or ``None`` to bind it to its label.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    label: str
    pattern: QiecPattern | None = None
    line: int = 0
    col: int = 0


class QiecRecordPattern(QiecPattern):
    """``{l = p, m, ..}``, matching labelled components.

    Parameters
    ----------
    fields
        The labelled component patterns.
    open
        Whether a trailing ``..`` leaves the other labels unmatched.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_record_pattern"``.
    """

    fields: tuple[QiecRecordFieldPattern, ...] = ()
    open: bool = False
    line: int = 0
    col: int = 0
    kind: Literal["qiec_record_pattern"] = "qiec_record_pattern"


class QiecOrPattern(QiecPattern):
    """``p | q``, matching when either alternative does.

    Parameters
    ----------
    alternatives
        The alternatives, in order, at least two.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_or_pattern"``.
    """

    alternatives: tuple[QiecPattern, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_or_pattern"] = "qiec_or_pattern"


class QiecAsPattern(QiecPattern):
    """``p as x``, matching ``p`` and binding the whole value to ``x``.

    Parameters
    ----------
    pattern
        The pattern matched.
    name
        The name bound to the whole value.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_as_pattern"``.
    """

    pattern: QiecPattern
    name: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_as_pattern"] = "qiec_as_pattern"


class QiecLocalBinding(SettledModel):
    """A local name bound by a computation, with an optional type annotation.

    Parameters
    ----------
    name
        The local's name.
    type_expr
        The annotated type, or ``None`` when inferred.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    type_expr: QiecTypeExpr | None = None
    line: int = 0
    col: int = 0


class QiecEffectRequest(SettledModel):
    """A request of one operation on a lexical effect instance.

    Parameters
    ----------
    instance
        The instance's name.
    operation
        The operation's name.
    static_arguments
        The static arguments the operation's telescope takes.
    arguments
        The value arguments, in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    instance: str
    operation: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    arguments: tuple[QiecValue, ...] = ()
    line: int = 0
    col: int = 0


class QiecHandlerApplication(SettledModel):
    """A handler at its static arguments and its parameters' first values.

    Parameters
    ----------
    name
        The handler's name.
    static_arguments
        The static arguments, in order.
    values
        The values the handler's parameters start from, in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    values: tuple[QiecValue, ...] = ()
    line: int = 0
    col: int = 0


class QiecComputation(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A computation in the QIEC fine-grain call-by-value surface."""


class QiecCaseMotive(SettledModel):
    """The motive of a case analysis: the indices it abstracts and the result type they determine.

    Parameters
    ----------
    indices
        The index binders the motive abstracts over.
    result_type
        The result type under those binders.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    indices: tuple[QiecIndexBinder, ...]
    result_type: QiecTypeExpr
    line: int = 0
    col: int = 0


class QiecCaseBranch(SettledModel):
    """One branch of a case analysis: a pattern, a guard, and a body.

    Parameters
    ----------
    pattern
        The pattern the scrutinee is matched against.
    guard
        A pure Boolean value the branch also requires, or ``None``.
    body
        The branch body.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    pattern: QiecPattern
    guard: QiecValue | None = None
    body: QiecComputation
    line: int = 0
    col: int = 0


class QiecReturnComputation(QiecComputation):
    """``return VALUE``, the computation that performs nothing.

    Parameters
    ----------
    value
        The value returned.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_return_computation"``.
    """

    value: QiecValue
    line: int = 0
    col: int = 0
    kind: Literal["qiec_return_computation"] = "qiec_return_computation"


class QiecBindComputation(QiecComputation):
    """``let x <- FIRST`` followed by a computation reading ``x``.

    Parameters
    ----------
    binder
        The local the first computation's result is bound to.
    first
        The computation run first.
    then
        The computation the binding scopes over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_bind_computation"``.
    """

    binder: QiecLocalBinding
    first: QiecComputation
    then: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_bind_computation"] = "qiec_bind_computation"


class QiecSequenceComputation(QiecComputation):
    """Two computations run in order, the first result discarded.

    Parameters
    ----------
    first
        The computation run first.
    then
        The computation run after it.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_sequence_computation"``.
    """

    first: QiecComputation
    then: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_sequence_computation"] = "qiec_sequence_computation"


class QiecPerformComputation(QiecComputation):
    """``perform`` of one effect request.

    Parameters
    ----------
    request
        The request performed.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_perform_computation"``.
    """

    request: QiecEffectRequest
    line: int = 0
    col: int = 0
    kind: Literal["qiec_perform_computation"] = "qiec_perform_computation"


class QiecHandleComputation(QiecComputation):
    """A computation run under a handler installed for one instance.

    Parameters
    ----------
    instance
        The instance the handler is installed for.
    handler
        The handler applied.
    body
        The computation run under it.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_handle_computation"``.
    """

    instance: str
    handler: QiecHandlerApplication
    body: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_handle_computation"] = "qiec_handle_computation"


class QiecCaseComputation(QiecComputation):
    """Case analysis over an indexed family value.

    Parameters
    ----------
    scrutinee
        The value analysed.
    motive
        The motive the branches are checked against, or ``None`` when the
        case is checked against the type its position expects.
    branches
        The branches, in order; the first whose pattern and guard match
        is taken.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_case_computation"``.
    """

    scrutinee: QiecValue
    motive: QiecCaseMotive | None = None
    branches: tuple[QiecCaseBranch, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_case_computation"] = "qiec_case_computation"


class QiecIfComputation(QiecComputation):
    """``if COND then ... else ...``, branching on a Boolean value.

    Parameters
    ----------
    condition
        The Boolean value branched on.
    then
        The computation run when the condition holds.
    otherwise
        The computation run when it does not.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_if_computation"``.
    """

    condition: QiecValue
    then: QiecComputation
    otherwise: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_if_computation"] = "qiec_if_computation"


class QiecPureBinding(QiecComputation):
    """`let x = VALUE`, binding a pure expression.

    Separate from
    [`QiecBindComputation`][quivers.dsl.ast_nodes.QiecBindComputation],
    which binds a computation's result. The two have different typing
    rules and neither is sugar for the other.

    Parameters
    ----------
    binder
        The local the value is bound to.
    value
        The pure expression.
    then
        The computation the binding scopes over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_pure_binding"``.
    """

    binder: QiecLocalBinding
    value: QiecValue
    then: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_pure_binding"] = "qiec_pure_binding"


class QiecPatternBinding(QiecComputation):
    """``let p = VALUE``, destructuring a pure expression with a pattern.

    The pattern must match every value of the expression's type.

    Parameters
    ----------
    pattern
        The pattern the value is matched against.
    value
        The pure expression.
    then
        The computation the pattern's names scope over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_pattern_binding"``.
    """

    pattern: QiecPattern
    value: QiecValue
    then: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_pattern_binding"] = "qiec_pattern_binding"


class QiecPatternBind(QiecComputation):
    """``let p <- FIRST``, destructuring a computation's result.

    The pattern must match every value of the result type.

    Parameters
    ----------
    pattern
        The pattern the result is matched against.
    first
        The computation run first.
    then
        The computation the pattern's names scope over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_pattern_bind"``.
    """

    pattern: QiecPattern
    first: QiecComputation
    then: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_pattern_bind"] = "qiec_pattern_bind"


class QiecCallComputation(QiecComputation):
    """Application of a named computation.

    The callee is resolved against the module's signature table rather
    than against a local binding, so a call may precede the declaration
    it names and mutual recursion needs no forward declaration.
    """

    callee: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    arguments: tuple[QiecValue, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_call_computation"] = "qiec_call_computation"


class QiecResumeComputation(QiecComputation):
    """Invocation of the enclosing handler clause's continuation.

    The resumption is not a named local, so there is exactly one way to
    invoke it. A `value` of None resumes with unit. The `parameters` are
    the values the handler's parameters have while the continuation runs;
    an empty tuple keeps the clause's own.
    """

    value: QiecValue | None = None
    parameters: tuple[QiecValue, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["qiec_resume_computation"] = "qiec_resume_computation"


class QiecWeightedTotal(QiecComputation):
    """The bounded source bundles of an authored weighted operation clause."""

    index: str
    count: int
    weights: tuple[str, ...]
    weight_index: str
    responses: tuple[QiecValue, ...]
    response_index: str
    addition: str
    action: str
    line: int = 0
    col: int = 0
    addition_col: int = 0
    action_col: int = 0
    kind: Literal["qiec_weighted_total"] = "qiec_weighted_total"


class QiecInstanceComputation(QiecComputation):
    """`with instance x : E in`, allocating a lexically scoped instance.

    The binder is live only in `body`. Its identity is derived rather
    than generated, so the same allocation site yields the same instance
    on every run.
    """

    name: str
    effect: QiecEffectRef
    body: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_instance_computation"] = "qiec_instance_computation"


class QiecHandlerReturnClause(QiecHandlerClause):
    """What a handler does with the value its computation returns."""

    binder: QiecLocalBinding
    body: QiecComputation
    line: int = 0
    col: int = 0
    kind: Literal["qiec_handler_return_clause"] = "qiec_handler_return_clause"


class QiecHandlerOperationClause(QiecHandlerClause):
    """One operation a handler covers.

    A `body` of None is a signature rather than an implementation, and is
    legal only where the declaration says `implementation=foreign`.
    The interval grade carries its lower and upper endpoints in `bounds`.
    """

    operation: str
    grade: QiecResumptionGrade
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecLocalBinding, ...] = ()
    body: QiecComputation | None = None
    line: int = 0
    col: int = 0
    bounds: tuple[int, ...] = ()
    kind: Literal["qiec_handler_operation_clause"] = "qiec_handler_operation_clause"

    @dx.model_validator()
    def _validate_bounds(self) -> None:
        """Require two bounds for an interval and none for a legacy grade."""
        expected = 2 if self.grade == "interval" else 0
        if len(self.bounds) != expected:
            raise ValueError("only the interval grade takes two bounds")


# ---------------------------------------------------------------------------
# Top-level declarations
# ---------------------------------------------------------------------------


class QiecIndexDecl(Statement):
    """``index NAME = C1 | C2(...) | ...``, a closed user index sort.

    Parameters
    ----------
    name
        The sort's name.
    constructors
        The sort's constructors.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"index_decl"``.
    """

    name: str
    constructors: tuple[QiecIndexConstructor, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["index_decl"] = "index_decl"


class QiecIndexMapClause(SettledModel):
    """One constructor clause of an authored index map.

    Parameters
    ----------
    constructor
        The constructor of the source sort.
    parameters
        Names for the images of the constructor's arguments, in order.
    body
        The target index term.
    line, col
        The source position.
    """

    constructor: str
    parameters: tuple[str, ...]
    body: QiecIndexExpr
    line: int = 0
    col: int = 0


class QiecIndexMapDecl(Statement):
    """A constructor-by-constructor map between declared index sorts.

    Parameters
    ----------
    name
        The map's name.
    source
        The source index sort.
    target
        The target index sort.
    clauses
        The image of each source constructor.
    docs
        The attached doc comments.
    line, col
        The source position.
    kind
        The syntax discriminator.
    """

    name: str
    source: QiecUserIndexSort
    target: QiecUserIndexSort
    clauses: tuple[QiecIndexMapClause, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["index_map_decl"] = "index_map_decl"


class QiecPatternSynonymDecl(Statement):
    """``pattern P[k](x, y) = p``, naming a pattern.

    Parameters
    ----------
    name
        The synonym's name.
    static_binders
        The static names the definition's constructor patterns bind,
        exposed to a use's static binders.
    parameters
        The value names the definition binds, exposed to a use's
        sub-patterns, in order.
    pattern
        The definition.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"pattern_synonym_decl"``.
    """

    name: str
    static_binders: tuple[QiecTypeName, ...] = ()
    parameters: tuple[str, ...] = ()
    pattern: QiecPattern
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["pattern_synonym_decl"] = "pattern_synonym_decl"


class QiecFamilyDecl(Statement):
    """``family NAME[params](indices) : KIND`` with its GADT constructors.

    Parameters
    ----------
    name
        The family's name.
    parameters
        The uniform static parameters.
    indices
        The refinable index binders.
    result_kind
        The kind of the family's applications.
    constructors
        The family's constructors.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    deriving
        The classes of the header's ``deriving (...)`` clause, in order.
    kind
        The discriminator; always ``"indexed_family_decl"``.
    """

    name: str
    parameters: tuple[QiecBinder, ...] = ()
    indices: tuple[QiecIndexBinder, ...] = ()
    result_kind: QiecKindExpr
    constructors: tuple[QiecFamilyConstructor, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    deriving: tuple[DerivingClass, ...] = ()
    kind: Literal["indexed_family_decl"] = "indexed_family_decl"


class QiecEffectDecl(Statement):
    """``effect NAME[binders]`` declaring an operation interface.

    Parameters
    ----------
    name
        The interface's name.
    binders
        The interface's static telescope.
    operations
        The operations declared.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"effect_decl"``.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    operations: tuple[QiecOperationDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["effect_decl"] = "effect_decl"


class QiecEffectInstanceDecl(Statement):
    """``instance NAME : EFFECT``, a module-level lexical effect instance.

    Parameters
    ----------
    name
        The instance's name.
    effect
        The applied interface the instance carries.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"effect_instance_decl"``.
    """

    name: str
    effect: QiecEffectRef
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["effect_instance_decl"] = "effect_instance_decl"


class QiecScopedOperationDecl(Statement):
    """A named static computation argument and its ordinary elaborator.

    With empty ``body_effects`` the declaration instead elaborates every
    request to ``instance``: the instance's operations are higher-order,
    and each request is replaced by the elaborator's clause for it.
    """

    name: str
    instance: str
    elaborator: str
    body_effects: tuple[str, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["scoped_operation_decl"] = "scoped_operation_decl"


class QiecEffectLawDecl(Statement):
    """One authored nominal equation and its exact handler checks.

    The equation refers to existing named computations and a concrete
    effect instance. Each handler listed requests its own exact check.

    Parameters
    ----------
    name
        The equation's name within the nominal effect.
    instance
        The instance that scopes both equation sides.
    operations
        The interface operations named by the equation.
    left, right
        The names of the open checked computations on the two sides.
    handlers
        The handlers to check independently against the equation. Empty
        makes the law a local theory of the instance: every handler
        installed for the instance is checked against it.
    docs
        The declaration's doc comments.
    line, col
        The 1-based source line and 0-based column.
    kind
        The discriminator, always `"effect_law_decl"`.
    method
        The checking method requested for each listed handler.
    assumed
        Whether the author takes the law as an axiom: a law the method
        cannot decide is then recorded as assumed rather than refused. A
        law the method decides is decided either way.
    """

    name: str
    instance: str
    operations: tuple[str, ...]
    left: str
    right: str
    handlers: tuple[str, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["effect_law_decl"] = "effect_law_decl"
    method: Literal["finite", "polynomial", "rational"] = "finite"
    assumed: bool = False


class QiecBernoulliCompletionDecl(Statement):
    """Declare normalized inactive coordinates of a checked Bernoulli branch.

    Attributes
    ----------
    name : str
        The module-local name of the completion.
    computation : str
        The authored computation that owns the selector and two arms.
    sites : tuple of str
        The two original arm site labels.
    probabilities : tuple of float
        The corresponding fixed parsed Real probabilities.
    docs : tuple of str
        The attached doc comments.
    line, col : int
        The 1-based source line and 0-based column.
    kind : str
        The statement discriminator.
    """

    name: str
    computation: str
    sites: tuple[str, ...]
    probabilities: tuple[float, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["bernoulli_completion_decl"] = "bernoulli_completion_decl"


class QiecCheckpointDerivativeDecl(Statement):
    """A checkpoint request for a named finite scalar iteration.

    Attributes
    ----------
    name : str
        The module-local name of the request.
    primal, transition : str
        The iteration and the single computation called at each step.
    docs : tuple of str
        The attached doc comments.
    line, col : int
        The 1-based source line and 0-based column.
    kind : str
        The statement discriminator.
    """

    name: str
    primal: str
    transition: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["checkpoint_derivative_decl"] = "checkpoint_derivative_decl"


class QiecImplicitDerivativeDecl(Statement):
    """A named claim that a computation solves a scalar residual.

    Attributes
    ----------
    name : str
        The module-local name of the claim.
    primal, residual : str
        The computation that returns a root and the residual
        computation with the root argument in the first position.
    docs : tuple of str
        The attached doc comments.
    line, col : int
        The 1-based source line and 0-based column.
    kind : str
        The statement discriminator.
    """

    name: str
    primal: str
    residual: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["implicit_derivative_decl"] = "implicit_derivative_decl"


class QiecRationalDerivativeDecl(Statement):
    """A named claim about a closed scalar computation's derivative.

    Attributes
    ----------
    name : str
        The module-local name of the derivative claim.
    primal : str
        The authored scalar computation being differentiated.
    jvp : str or None
        The optional forward action's computation name.
    vjp : tuple of str or None
        Optional reverse action names in primal parameter order.
    docs : tuple of str
        The declaration's doc comments.
    line, col : int
        The 1-based source line and 0-based column.
    kind : str
        The statement discriminator.
    """

    name: str
    primal: str
    jvp: str | None = None
    vjp: tuple[str, ...] | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["rational_derivative_decl"] = "rational_derivative_decl"


class QiecSiteEstimatorDecl(SettledModel):
    """An estimator choice for one literal sample site in an authored computation.

    Attributes
    ----------
    name : str
        The module-local name of the assignment.
    site : str
        The literal label of the sample request's site value.
    estimator : str
        The named method to check on that request.
    line, col : int
        The 1-based source line and 0-based column.
    """

    name: str
    site: str
    estimator: str
    line: int = 0
    col: int = 0


class QiecSiteEstimatorsDecl(Statement):
    """Group site policies under the computation that owns their requests."""

    computation: str
    estimators: tuple[QiecSiteEstimatorDecl, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["site_estimators_decl"] = "site_estimators_decl"

    @dx.model_validator()
    def _validate_estimators(self) -> None:
        """Require an owner with at least one assignment."""
        if not self.estimators:
            raise ValueError(
                "an effect law owner group needs at least one site estimator"
            )


class QiecHandlerInterchangeDecl(Statement):
    """One named finite observation of two checked handler installation orders.

    The two sides are names of existing QVR computations. The finite
    interchange checker checks their exact installations and common call.

    Parameters
    ----------
    name
        The source name of the claim within this module.
    left, right
        The two checked wrapper computation names.
    docs
        The declaration's doc comments.
    line, col
        The 1-based source line and 0-based column.
    kind
        The discriminator, always `"handler_interchange_decl"`.
    assumed
        Whether the author takes the interchange as an axiom: one the
        finite method cannot decide is then recorded as assumed rather
        than refused. One the method decides is decided either way.
    """

    name: str
    left: str
    right: str
    nested: tuple[Statement, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["handler_interchange_decl"] = "handler_interchange_decl"
    assumed: bool = False


type QiecHandlerImplementation = Literal["authored", "foreign"]
"""Whether a handler's clause bodies are written in source.

An ``"authored"`` handler carries a body for every clause; a
``"foreign"`` handler may give clause signatures without bodies, which
the target runtime supplies.
"""


class QiecHandlerDecl(Statement):
    """``handler NAME[binders] for EFFECT : IN -> OUT with (params)``, with its clauses.

    Parameters
    ----------
    name
        The handler's name.
    binders
        The handler's static telescope.
    effect
        The applied interface the handler handles.
    input_type
        The type of the computation handled.
    output_type
        The type the handled computation yields.
    introduced
        The effect row the handler's clauses may perform.
    coverage
        Whether the clauses cover every operation (``total``) or forward the rest (``partial``).
    forwards_unknown
        Whether requests of operations without a clause are forwarded outward.
    implementation
        Whether the clause bodies are authored here or supplied by a runtime provider.
    parameters
        The handler's typed parameters, in order.
    clauses
        The return and operation clauses.
    duplicate_options
        The option names the source repeated, kept so the checker can report them.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"handler_decl"``.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    effect: QiecEffectRef
    input_type: QiecTypeExpr
    output_type: QiecTypeExpr
    introduced: QiecEffectRow = QiecEffectRow()
    coverage: Literal["total", "partial"] = "total"
    forwards_unknown: bool = False
    implementation: QiecHandlerImplementation = "authored"
    parameters: tuple[QiecValueParameter, ...] = ()
    clauses: tuple[QiecHandlerClause, ...] = ()
    duplicate_options: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["handler_decl"] = "handler_decl"


class QiecComputationDecl(Statement):
    """``define NAME[binders](params) : TYPE !ROW = BODY``, a named computation.

    Parameters
    ----------
    name
        The computation's name.
    binders
        The static telescope.
    parameters
        The value parameters.
    result_type
        The declared result type.
    effects
        The declared effect row.
    body
        The body.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"computation_decl"``.
    locals
        The local definitions of its ``where`` block, which its body and
        each other may call and use as function values.
    module_parameters
        Its module parameters (``module D : S`` and ``{module D : S}``),
        each with its position among all parameters. Static interpretation
        specializes the computation at every module argument and removes
        them, so no compiled computation has one.
    of_prelude
        Whether the meta-phase library generated the computation as a class
        instance at a builtin type, such as ``String.eq``. No module declares
        a builtin type, so none declares the instance: it belongs to the
        prelude, whichever program it is generated in and however often that
        program is expanded. No source form sets it.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecValueParameter, ...] = ()
    result_type: QiecTypeExpr
    effects: QiecEffectRow
    body: QiecComputation
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["computation_decl"] = "computation_decl"
    locals: tuple[QiecComputationDecl, ...] = ()
    module_parameters: tuple[QiecModuleBinder, ...] = ()
    of_prelude: bool = False


class QiecDistributionDecl(Statement):
    """``distribution NAME[binders](params) : TYPE [options]`` with its members.

    The declaration is a distribution family whose density, sampler, and
    optional tails, quantile, and moments are computations of the module.
    Its parameters are in scope in every member.

    Parameters
    ----------
    name
        The family's name.
    binders
        The static telescope, which sizes tensor parameters and the event.
    parameters
        The family's parameters, in positional order.
    result_type
        The type of one value the family samples.
    options
        The support and each parameter's constraint, by name.
    members
        The member computations: ``log_density``, ``sample``, and any of
        ``log_cdf``, ``log_ccdf``, ``quantile``, ``mean``, ``variance``.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"distribution_decl"``.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecValueParameter, ...] = ()
    result_type: QiecTypeExpr
    options: tuple[OptionEntry, ...] = ()
    members: tuple[QiecComputationDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["distribution_decl"] = "distribution_decl"


class QiecBijectorDecl(Statement):
    """``bijector NAME[binders](params) : DOMAIN -> CODOMAIN [options]``.

    The declaration is a bijector whose forward map, inverse, and log
    absolute Jacobian determinant are computations of the module. Its
    parameters are in scope in every member.

    Parameters
    ----------
    name
        The bijector's name.
    binders
        The static telescope, which sizes tensor parameters and values.
    parameters
        The bijector's parameters, in positional order.
    domain_type
        The type of one value the bijector maps.
    codomain_type
        The type of one value it returns.
    options
        The domain and codomain supports and each parameter's constraint.
    members
        The member computations ``forward``, ``inverse``, and
        ``log_abs_det_jacobian``.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"bijector_decl"``.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    parameters: tuple[QiecValueParameter, ...] = ()
    domain_type: QiecTypeExpr
    codomain_type: QiecTypeExpr
    options: tuple[OptionEntry, ...] = ()
    members: tuple[QiecComputationDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["bijector_decl"] = "bijector_decl"


class QiecInterpretationClause(SettledModel):
    """A computation assigned to one rule or axiom slot.

    Parameters
    ----------
    constructor_kind
        Whether the constructor is a rule or an input axiom slot.
    constructor
        The constructor's name in its deduction.
    operation
        The name of the checked computation that interprets it.
    line, col
        The source position.
    """

    constructor_kind: Literal["rule", "axiom"]
    constructor: str
    operation: str
    line: int = 0
    col: int = 0


class QiecInterpretationDecl(Statement):
    """A named computation that folds a checked deduction or structural proof.

    Parameters
    ----------
    name
        The computation's name.
    deduction
        The deduction or structural signature whose proof family it consumes.
    carrier
        The closed result type of the fold.
    clauses
        One computation assignment per rule or axiom slot.
    options
        Structural permissions or the index map used by the interpretation.
    docs
        The attached doc comments.
    line, col
        The source position.
    kind
        The syntax discriminator.
    """

    name: str
    deduction: str
    carrier: QiecTypeExpr
    clauses: tuple[QiecInterpretationClause, ...]
    options: tuple[OptionEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["interpretation_decl"] = "interpretation_decl"


class QiecRelationTape(SettledModel):
    """One typed input or output tape of an authored relation."""

    direction: Literal["input", "output"]
    alphabet: str


class QiecRelationTerm(SettledModel):
    """A label, an index, or a guard operand of a relation declaration.

    Parameters
    ----------
    form
        ``"integer"`` for an integer literal, ``"name"`` for a bare name
        (a schema variable when one is bound, otherwise a symbol),
        ``"symbol"`` for a quoted symbol, ``"eps"`` for the empty label.
    name
        The name or the decoded symbol.
    value
        The integer, or the offset added to a name (``k + 1``).
    arguments
        Operands of arithmetic, a call, a vector literal, or a projection.
        For an application, ``name`` is the operator or computation.
    """

    form: Literal[
        "integer", "name", "symbol", "eps", "binary", "call", "vector", "component"
    ]
    name: str = ""
    value: int = 0
    arguments: tuple[QiecRelationTerm, ...] = ()


class QiecRelationStateRef(SettledModel):
    """A state of a relation: an integer, a name, or a family member.

    Parameters
    ----------
    number
        The integer state, or None for a named state.
    name
        The state or family name.
    indices
        The index terms of a family member, in order.
    """

    number: int | None = None
    name: str = ""
    indices: tuple[QiecRelationTerm, ...] = ()


class QiecRelationWeight(SettledModel):
    """The weight of an arc or a boundary mark.

    Parameters
    ----------
    name
        The weight name, or empty for a constant.
    indices
        The index terms of an indexed weight, in order.
    constant
        The source text of a numeric constant, or None.
    """

    name: str = ""
    indices: tuple[QiecRelationTerm, ...] = ()
    constant: str | None = None


class QiecRelationDomain(SettledModel):
    """What a schema variable or a state index ranges over.

    Parameters
    ----------
    object
        The enumerated object whose symbols are enumerated, or None for a
        range.
    low, high
        The half-open integer range ``low..high`` when ``object`` is None.
    lower, upper
        A static parameter in place of a literal endpoint before specialization.
    width
        The number of coordinates of a vector over the alphabet, if any.
    """

    object: str | None = None
    low: int = 0
    high: int = 0
    lower: str | None = None
    upper: str | None = None
    width: int | str | None = None


class QiecRelationBinder(SettledModel):
    """A name bound over a domain, in a schema or a state family.

    Parameters
    ----------
    name
        The bound name.
    domain
        Its domain.
    line, col
        The source position.
    """

    name: str
    domain: QiecRelationDomain
    line: int = 0
    col: int = 0


class QiecRelationGuard(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A condition that selects the bindings of a schema."""


class QiecRelationGuardAny(QiecRelationGuard):
    """``left || right``."""

    left: QiecRelationGuard
    right: QiecRelationGuard
    kind: Literal["relation_guard_or"] = "relation_guard_or"


class QiecRelationGuardAll(QiecRelationGuard):
    """``left && right``."""

    left: QiecRelationGuard
    right: QiecRelationGuard
    kind: Literal["relation_guard_and"] = "relation_guard_and"


class QiecRelationGuardNot(QiecRelationGuard):
    """``not operand``."""

    operand: QiecRelationGuard
    kind: Literal["relation_guard_not"] = "relation_guard_not"


class QiecRelationGuardCompare(QiecRelationGuard):
    """A comparison of two symbols or two integers.

    Parameters
    ----------
    left, right
        The operands.
    operator
        One of ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``.
    line, col
        The source position.
    """

    left: QiecRelationTerm
    right: QiecRelationTerm
    operator: Literal["==", "!=", "<", "<=", ">", ">="]
    line: int = 0
    col: int = 0
    kind: Literal["relation_guard_compare"] = "relation_guard_compare"


class QiecRelationGuardMember(QiecRelationGuard):
    """``element in Object``: membership of a symbol in an enumerated object by name.

    Parameters
    ----------
    element
        The symbol tested.
    object
        The enumerated object.
    line, col
        The source position.
    """

    element: QiecRelationTerm
    object: str
    line: int = 0
    col: int = 0
    kind: Literal["relation_guard_member"] = "relation_guard_member"


class QiecRelationItem(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """One entry of a relation's body, in source order."""


class QiecRelationStates(QiecRelationItem):
    """``state q, s[x : A]``: named states and state families.

    Parameters
    ----------
    names
        The declared names, in order.
    binders
        The index binders of each name, empty for a single state.
    line, col
        The source position.
    """

    names: tuple[str, ...]
    binders: tuple[tuple[QiecRelationBinder, ...], ...]
    line: int = 0
    col: int = 0
    kind: Literal["relation_states"] = "relation_states"


class QiecRelationMark(QiecRelationItem):
    """One initial or final occurrence of a weight at a state."""

    boundary: Literal["initial", "final"]
    state: QiecRelationStateRef
    weight: QiecRelationWeight
    line: int = 0
    col: int = 0
    kind: Literal["relation_mark"] = "relation_mark"


class QiecRelationArc(QiecRelationItem):
    """One arc, with one label per tape."""

    source: QiecRelationStateRef
    target: QiecRelationStateRef
    labels: tuple[QiecRelationTerm, ...]
    weight: QiecRelationWeight
    line: int = 0
    col: int = 0
    kind: Literal["relation_arc"] = "relation_arc"


class QiecRelationSchema(QiecRelationItem):
    """``for x in A, y in B when GUARD``: entries repeated per binding.

    Parameters
    ----------
    binders
        The bound names, the first varying slowest.
    guard
        The condition a binding must satisfy, or None.
    body
        The repeated entries, in source order.
    line, col
        The source position.
    """

    binders: tuple[QiecRelationBinder, ...]
    guard: QiecRelationGuard | None = None
    body: tuple[QiecRelationItem, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_schema"] = "relation_schema"


class QiecRelationTable(QiecRelationItem):
    """``entries [...]`` or ``arcs [...]``: how the rows of the source file read.

    Parameters
    ----------
    form
        ``"entries"`` for one accepting path per row, ``"arcs"`` for one
        arc per row.
    options
        The column and reading options.
    line, col
        The source position.
    """

    form: Literal["entries", "arcs"]
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_table"] = "relation_table"


class QiecRelationDecl(Statement):
    """A primitive relation over typed string tapes.

    The body lists states, boundary marks, arcs, and schemata in source
    order; `quivers.dsl._relation_expansion` expands it into the sparse
    topology the runtime evaluates. Identical weight names denote one
    original parameter across the module.

    Parameters
    ----------
    name
        The authored relation name.
    algebra
        The shipped Markov or LogProb scalar algebra.
    n_states
        The number of integer states of a ``states=N`` header, or None when
        the body names its states.
    tapes
        Ordered direction and finite alphabet names.
    body
        The states, marks, arcs, schemata, and table clause, in source order.
    parameters
        The static natural numbers of a relation family.
    template, actuals
        For an application, the family and its static arguments.
    source
        The file a table-backed relation reads, relative to the module.
    pin
        The content pin written after the file, as ``@blake3:HEX``.
    docs
        The attached documentation comments.
    line, col
        The source position.
    kind
        The declaration discriminator.
    """

    name: str
    algebra: Literal["markov", "logprob"]
    n_states: int | None = None
    tapes: tuple[QiecRelationTape, ...] = ()
    body: tuple[QiecRelationItem, ...] = ()
    parameters: tuple[str, ...] = ()
    template: str | None = None
    actuals: tuple[int | str, ...] = ()
    source: str | None = None
    pin: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_decl"] = "relation_decl"


class QiecRelationComposeDecl(Statement):
    """A binary composition of two named authored sparse relations.

    Parameters
    ----------
    name
        The resulting relation name.
    left, right
        The ordered relation operands.
    nested
        The recipes written as operands, each lifted to a composition or
        transformation named ``NAME/k`` (``k`` counting from 1 in the
        order their recipes close), which the operands name in their place.
        A name with a slash cannot be written in source, so the lifted
        relations are reachable only through this declaration.
    docs
        The attached source doc comments.
    line, col
        The source position.
    kind
        The declaration discriminator.
    """

    name: str
    left: str
    right: str
    nested: tuple[Statement, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_compose_decl"] = "relation_compose_decl"


class QiecRelationTransformDecl(Statement):
    """An authored unary or binary sparse relation transformation.

    Parameters
    ----------
    name
        The resulting relation's name.
    operation
        The sparse transformation applied to the source operands.
    source, other
        Named operands in operation order.
    nested
        The recipes written as operands, each lifted to a composition or
        transformation named ``NAME/k`` (``k`` counting from 1 in the
        order their recipes close), which the operands name in their place.
        A name with a slash cannot be written in source, so the lifted
        relations are reachable only through this declaration.
    positions
        Original tape positions for projection, conditioning, equality, or join.
    word
        The fixed word of a conditioning operation, including empty.
    keep_shared
        Whether a join retains the synchronized tape.
    namespace
        The prefix of the live weight fields for an instance.
    docs
        The attached source documentation comments.
    line, col
        The source position.
    kind
        The declaration discriminator.
    """

    name: str
    operation: Literal[
        "invert",
        "trim",
        "closure",
        "project",
        "condition",
        "auto_intersect",
        "support",
        "union",
        "concatenate",
        "intersect",
        "join",
        "instantiate",
    ]
    source: str
    other: str | None = None
    positions: tuple[int, ...] = ()
    word: tuple[int, ...] | None = None
    keep_shared: bool = False
    namespace: str | None = None
    nested: tuple[Statement, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_transform_decl"] = "relation_transform_decl"


class QiecRelationScoreDecl(Statement):
    """A named score whose fixed relation request is supplied at runtime.

    Parameters
    ----------
    name
        The generated computation name.
    result_type
        The closed scalar type of the score.
    operation
        The relation objective the runtime attachment must implement.
    relation
        The optional authored topology required by the score.
    docs
        The attached source doc comments.
    line, col
        The source position.
    kind
        The declaration discriminator.
    """

    name: str
    result_type: QiecTypeExpr
    operation: Literal[
        "pair_weight", "conditional_log_prob", "path_entropy", "expected_path_cost"
    ]
    relation: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["relation_score_decl"] = "relation_score_decl"


class QiecStringGraphVariable(SettledModel):
    """One nominal string variable with an optional observed word.

    Parameters
    ----------
    name
        The variable.
    alphabet
        The object its words are over.
    observed
        The word the declaration fixes, each symbol an index into the
        alphabet or a symbol name, or None for a variable without one.
    """

    name: str
    alphabet: str
    observed: tuple[int | str, ...] | None = None


class QiecStringGraphFactor(SettledModel):
    """One ordered occurrence of an existing authored sparse relation."""

    relation: str
    scope: tuple[str, ...]


class QiecStringGraphDecl(Statement):
    """An ordered declaration of variables and sparse factor occurrences.

    Parameters
    ----------
    name
        The authored graph name.
    variables
        Nominally typed variables and their observed words.
    factors
        Ordered relation references and their variable scopes.
    docs
        Attached documentation comments.
    line, col
        The source position.
    kind
        The declaration discriminator.
    """

    name: str
    variables: tuple[QiecStringGraphVariable, ...]
    factors: tuple[QiecStringGraphFactor, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["string_graph_decl"] = "string_graph_decl"


class QiecStringGraphScoreDecl(Statement):
    """A named partition or normalized word score on a runtime string graph."""

    name: str
    result_type: QiecTypeExpr
    operation: Literal["tree_partition", "tree_log_prob"]
    graph: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["string_graph_score_decl"] = "string_graph_score_decl"


__all__ = [
    "QiecKindExpr",
    "QiecFiniteKind",
    "QiecTypeKind",
    "QiecEffectKind",
    "QiecIndexExpr",
    "QiecIndexName",
    "QiecIndexLiteral",
    "QiecIndexApplication",
    "QiecShapeIndex",
    "QiecIndexSort",
    "QiecNatSort",
    "QiecShapeSort",
    "QiecContextSort",
    "QiecUserIndexSort",
    "QiecBinder",
    "QiecTypeBinder",
    "QiecIndexBinder",
    "QiecModuleBinder",
    "QiecModuleAlphabetSharing",
    "QiecModuleConstraint",
    "QiecModuleSharing",
    "QiecEffectBinder",
    "QiecIndexConstructor",
    "QiecTypeExpr",
    "QiecStaticArgument",
    "QiecTypeName",
    "QiecTypeApplication",
    "QiecProductType",
    "QiecSumType",
    "QiecFunctionType",
    "QiecEffectRef",
    "QiecRowEntry",
    "QiecEffectRow",
    "QiecValueParameter",
    "QiecFamilyConstructor",
    "QiecOperationDecl",
    "QiecResumptionGrade",
    "QiecHandlerClause",
    "QiecValue",
    "QiecWeightedTotal",
    "QiecConstructorValue",
    "QiecAnnotatedValue",
    "QiecPattern",
    "QiecWildcardPattern",
    "QiecNamePattern",
    "QiecConstructorPattern",
    "QiecBinderPattern",
    "QiecLiteralPattern",
    "QiecTuplePattern",
    "QiecRecordFieldPattern",
    "QiecRecordPattern",
    "QiecOrPattern",
    "QiecAsPattern",
    "QiecPatternBinding",
    "QiecPatternBind",
    "QiecPatternSynonymDecl",
    "QiecLocalBinding",
    "QiecEffectRequest",
    "QiecHandlerApplication",
    "QiecComputation",
    "QiecCaseMotive",
    "QiecCaseBranch",
    "QiecReturnComputation",
    "QiecBindComputation",
    "QiecSequenceComputation",
    "QiecPerformComputation",
    "QiecHandleComputation",
    "QiecCaseComputation",
    "QiecIfComputation",
    "QiecPureBinding",
    "QiecCallComputation",
    "QiecResumeComputation",
    "QiecInstanceComputation",
    "QiecHandlerReturnClause",
    "QiecHandlerOperationClause",
    "QiecIndexDecl",
    "QiecIndexMapClause",
    "QiecIndexMapDecl",
    "QiecFamilyDecl",
    "QiecEffectDecl",
    "QiecEffectInstanceDecl",
    "QiecBernoulliCompletionDecl",
    "QiecEffectLawDecl",
    "QiecCheckpointDerivativeDecl",
    "QiecImplicitDerivativeDecl",
    "QiecRationalDerivativeDecl",
    "QiecSiteEstimatorDecl",
    "QiecSiteEstimatorsDecl",
    "QiecScopedOperationDecl",
    "QiecHandlerInterchangeDecl",
    "QiecHandlerImplementation",
    "QiecHandlerDecl",
    "QiecComputationDecl",
    "QiecInterpretationClause",
    "QiecInterpretationDecl",
    "QiecRelationArc",
    "QiecRelationBinder",
    "QiecRelationComposeDecl",
    "QiecRelationDecl",
    "QiecRelationDomain",
    "QiecRelationGuard",
    "QiecRelationGuardAll",
    "QiecRelationGuardAny",
    "QiecRelationGuardCompare",
    "QiecRelationGuardMember",
    "QiecRelationGuardNot",
    "QiecRelationItem",
    "QiecRelationMark",
    "QiecRelationSchema",
    "QiecRelationStateRef",
    "QiecRelationStates",
    "QiecRelationTable",
    "QiecRelationTape",
    "QiecRelationTerm",
    "QiecRelationWeight",
    "QiecRelationTransformDecl",
    "QiecRelationScoreDecl",
    "QiecStringGraphDecl",
    "QiecStringGraphFactor",
    "QiecStringGraphVariable",
    "QiecStringGraphScoreDecl",
]
