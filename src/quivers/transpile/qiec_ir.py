"""The checked QIEC graph and the structural projection read by renderers.

The checked IR reuses the kernel's immutable recursive records and their
canonical wire format. Renderers read a separate projection after scope
selection and target transformations.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from enum import Enum
from types import UnionType
from typing import Literal, Self, cast, overload

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue
from quivers.qiec.builtins import RANDOM, SCORE
from quivers.qiec.case_default import expanded_module
from quivers.qiec.checking import KernelError
from quivers.qiec.elimination import first_order_module
from quivers.qiec import QiecModule
from quivers.qiec.discharge import (
    DischargedModule,
    _discharge_module,
    _subterms,
    discharge_module,
)
from quivers.qiec._models import QiecModel
from quivers.qiec._json import JsonValue
from quivers.qiec import declarations as d
from quivers.qiec import effects as e
from quivers.qiec import evidence as ev
from quivers.qiec import foreign as fo
from quivers.qiec import identifiers as ids
from quivers.qiec import kinds as k
from quivers.qiec import module as m
from quivers.qiec import programs as pr
from quivers.qiec import terms as tm
from quivers.qiec import types as ty
from quivers.qiec._pure_application import _product_application
from quivers.qiec.identifiers import SourceOrigin, StableId
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.rules import RulePresentation
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.declared_families import DeclaredBijector, DeclaredFamily
from quivers.transpile._api import UnsupportedConstruct
from quivers.qiec.names import deduction_of, is_generated_by


type IRScalar = None | bool | int | float | str
type IRPathPart = str | int


class IRQiecId(dx.Model):
    """A stable QIEC identifier, split into namespace and digest."""

    namespace: str
    digest: str

    @property
    def text(self) -> str:
        """The identifier's ``qiec:<namespace>:<digest>`` spelling."""
        return f"qiec:{self.namespace}:{self.digest}"


class IRQiecSourceOrigin(dx.Model):
    """Mirror of a kernel source origin: a site's structural location.

    Line and column are diagnostic coordinates; the structural path alone
    locates the site.

    Parameters
    ----------
    module
        The module the site belongs to.
    structural_path
        The path of names and positions from the module root to the site.
    role
        What the site is, such as ``"sample"`` or ``"call"``.
    source_protocol
        The source language or protocol the path is expressed in.
    file
        The file the site was read from, if any.
    line
        The one-based line of the site, if known.
    column
        The one-based column of the site, if known.
    """

    module: str
    structural_path: tuple[IRPathPart, ...]
    role: str
    source_protocol: str
    file: str | None = None
    line: int | None = None
    column: int | None = None


class IRQiecDynamicAddressFrame(dx.Model):
    """One component of a dynamic effect address.

    Parameters
    ----------
    scope
        What kind of frame this is, such as a call, a handler clause, a
        resumption, or a local instance.
    key
        The frame's position within its scope: a name or an ordinal.
    """

    scope: str
    key: str | int


class IRQiecSiteProvenance(dx.Model):
    """Static and dynamic provenance of an effect request.

    Parameters
    ----------
    origin
        The source site the request was written at.
    dynamic_path
        The address frames entered to reach this occurrence of the site,
        outermost first.
    resumption_path
        The ordinal of each resumption taken to reach this occurrence.
    relation
        How this request relates to the source site: ``"preserve"`` for the
        request as written, ``"split"`` or ``"duplicate"`` for a request a
        handler derived from it, and ``"eliminate"`` for one it discharged.
    parents
        The static sites a derived request was generated from.
    """

    origin: IRQiecSourceOrigin
    dynamic_path: tuple[IRQiecDynamicAddressFrame, ...] = ()
    resumption_path: tuple[int, ...] = ()
    relation: Literal["preserve", "split", "duplicate", "eliminate"] = "preserve"
    parents: tuple[IRQiecId, ...] = ()


class IRQiecKind(dx.TaggedUnion, discriminator="kind"):
    """Kind in the QIEC static language."""


class IRQiecTypeKind(IRQiecKind):
    """The kind of types.

    Parameters
    ----------
    kind
        The discriminator; always ``"type"``.
    """

    kind: Literal["type"] = "type"


class IRQiecEffectKind(IRQiecKind):
    """The kind of effect interfaces.

    Parameters
    ----------
    kind
        The discriminator; always ``"effect"``.
    """

    kind: Literal["effect"] = "effect"


class IRQiecRowKind(IRQiecKind):
    """The kind of effect rows.

    Parameters
    ----------
    kind
        The discriminator; always ``"row"``.
    """

    kind: Literal["row"] = "row"


class IRQiecArrowKind(IRQiecKind):
    """The kind of a constructor from one kind to another.

    Parameters
    ----------
    domain
        The kind of the argument.
    codomain
        The kind of the result.
    kind
        The discriminator; always ``"arrow"``.
    """

    domain: IRQiecKind
    codomain: IRQiecKind
    kind: Literal["arrow"] = "arrow"


class IRQiecIndexSort(dx.TaggedUnion, discriminator="kind"):
    """Closed index sort."""


class IRQiecNatSort(IRQiecIndexSort):
    """The sort of natural-number indices.

    Parameters
    ----------
    kind
        The discriminator; always ``"nat"``.
    """

    kind: Literal["nat"] = "nat"


class IRQiecTextSort(IRQiecIndexSort):
    """The sort of string indices.

    Parameters
    ----------
    kind
        The discriminator; always ``"text"``.
    """

    kind: Literal["text"] = "text"


class IRQiecIntSort(IRQiecIndexSort):
    """The sort of integer indices.

    Parameters
    ----------
    kind
        The discriminator; always ``"int"``.
    """

    kind: Literal["int"] = "int"


class IRQiecShapeSort(IRQiecIndexSort):
    """The sort of shapes, optionally restricted to a fixed rank.

    Parameters
    ----------
    rank
        The number of dimensions, or ``None`` for any rank.
    kind
        The discriminator; always ``"shape"``.
    """

    rank: int | None = None
    kind: Literal["shape"] = "shape"


class IRQiecContextSort(IRQiecIndexSort):
    """The sort of logic-program contexts over a named signature.

    Parameters
    ----------
    signature
        The name of the signature whose contexts inhabit this sort.
    kind
        The discriminator; always ``"context"``.
    """

    signature: str
    kind: Literal["context"] = "context"


class IRQiecUserIndexSort(IRQiecIndexSort):
    """A closed user-defined index datatype.

    Parameters
    ----------
    name
        The sort's name, part of its identity.
    constructors
        The constructor names, part of the identity.
    arities
        The argument count of each constructor, aligned with
        ``constructors``.
    nat_fields
        Strictly increasing pairs of zero-based constructor and argument
        indices for natural-number fields.
    text_fields
        The same pairs for string fields.
    int_fields
        The same pairs for integer fields. Other fields recurse at this sort.
    variable_sorts
        The names of the sorts of variables the terms hold. Each numbers
        its variables on its own, and its position here is its space.
    binding_fields
        Quadruples of a constructor, a recursive argument, a space, and
        how many variables of that space the argument binds.
    variable_constructors
        Pairs of a constructor whose terms are variables and their space;
        each has one natural-number field, its de Bruijn index.
    reference_fields
        Triples of a constructor, a natural-number field whose value names
        a variable by its de Bruijn index, and the variable's space.
    kind
        The discriminator; always ``"user"``.
    """

    name: str
    constructors: tuple[str, ...]
    arities: tuple[int, ...]
    nat_fields: tuple[tuple[int, ...], ...] = ()
    text_fields: tuple[tuple[int, ...], ...] = ()
    int_fields: tuple[tuple[int, ...], ...] = ()
    variable_sorts: tuple[str, ...] = ()
    binding_fields: tuple[tuple[int, ...], ...] = ()
    variable_constructors: tuple[tuple[int, ...], ...] = ()
    reference_fields: tuple[tuple[int, ...], ...] = ()
    kind: Literal["user"] = "user"


class IRQiecBinder(dx.TaggedUnion, discriminator="kind"):
    """A telescope binder for a static argument.

    The subclasses distinguish type, index, and effect binders by the
    ``kind`` discriminator.

    Parameters
    ----------
    name
        The binder's display name.
    refinable
        Whether case analysis may refine the bound argument; true for a
        family's indices and false for its uniform parameters.
    """

    name: str
    refinable: bool = False


class IRQiecTypeBinder(IRQiecBinder):
    """A telescope binder for a type-kinded static argument.

    Inherits ``name`` and ``refinable`` from
    [`IRQiecBinder`][quivers.transpile.qiec_ir.IRQiecBinder].

    Parameters
    ----------
    type_kind
        The kind of the bound argument.
    kind
        The discriminator; always ``"type"``.
    """

    type_kind: IRQiecKind
    kind: Literal["type"] = "type"


class IRQiecIndexBinder(IRQiecBinder):
    """A telescope binder for an index argument.

    Inherits ``name`` and ``refinable`` from
    [`IRQiecBinder`][quivers.transpile.qiec_ir.IRQiecBinder].

    Parameters
    ----------
    sort
        The closed index sort of the bound argument.
    kind
        The discriminator; always ``"index"``.
    """

    sort: IRQiecIndexSort
    kind: Literal["index"] = "index"


class IRQiecEffectBinder(IRQiecBinder):
    """A telescope binder for an effect argument.

    Inherits ``name`` and ``refinable`` from
    [`IRQiecBinder`][quivers.transpile.qiec_ir.IRQiecBinder].

    Parameters
    ----------
    kind
        The discriminator; always ``"effect"``.
    """

    kind: Literal["effect"] = "effect"


class IRQiecStatic(dx.TaggedUnion, discriminator="kind"):
    """Type, index, or effect argument in the QIEC static language."""


class IRQiecIndexVariable(IRQiecStatic):
    """A variable standing for an index term.

    Parameters
    ----------
    name
        The variable's display name.
    sort
        The closed index sort of the terms it stands for.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    kind
        The discriminator; always ``"index-variable"``.
    """

    name: str
    sort: IRQiecIndexSort
    identity: IRQiecId | None = None
    kind: Literal["index-variable"] = "index-variable"


class IRQiecIndexLiteral(IRQiecStatic):
    """A closed index literal.

    Parameters
    ----------
    value
        A natural number for the nat sort, or a nullary constructor name for
        a user-defined index sort.
    sort
        The sort the literal inhabits.
    kind
        The discriminator; always ``"index-literal"``.
    """

    value: int | str
    sort: IRQiecIndexSort
    kind: Literal["index-literal"] = "index-literal"


class IRQiecIndexConstructor(IRQiecStatic):
    """A fully applied constructor of a user-defined index sort.

    Parameters
    ----------
    name
        The constructor's name, which belongs to ``sort``.
    arguments
        The constructor's index arguments, in order.
    sort
        The sort the constructor builds.
    kind
        The discriminator; always ``"index-constructor"``.
    """

    name: str
    arguments: tuple[IRQiecStatic, ...]
    sort: IRQiecIndexSort
    kind: Literal["index-constructor"] = "index-constructor"


class IRQiecIndexSum(IRQiecStatic):
    """A canonical natural-number sum in the portable checked core.

    Parameters
    ----------
    terms : tuple[IRQiecStatic, ...]
        Nominal Nat-variable summands, with repetitions retained.
    constant : int
        Nonnegative constant part.
    kind : str
        Discriminator, always ``"index-sum"``.
    """

    terms: tuple[IRQiecStatic, ...]
    constant: int = 0
    kind: Literal["index-sum"] = "index-sum"


class IRQiecIndexProduct(IRQiecStatic):
    """A canonical product of natural-number variables in the portable core.

    Parameters
    ----------
    factors : tuple[IRQiecStatic, ...]
        Nominal Nat-variable factors, at least two, with repetitions
        retained.
    kind : str
        Discriminator, always ``"index-product"``.
    """

    factors: tuple[IRQiecStatic, ...]
    kind: Literal["index-product"] = "index-product"


class IRQiecShapeIndex(IRQiecStatic):
    """A shape given by its dimensions.

    Parameters
    ----------
    dimensions
        One index term per dimension, outermost first.
    kind
        The discriminator; always ``"shape-index"``.
    """

    dimensions: tuple[IRQiecStatic, ...]
    kind: Literal["shape-index"] = "shape-index"


class IRQiecTypeVariable(IRQiecStatic):
    """A variable standing for a type-kinded static argument.

    Parameters
    ----------
    name
        The variable's display name.
    type_kind
        The kind of the arguments it stands for.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    kind
        The discriminator; always ``"type-variable"``.
    """

    name: str
    type_kind: IRQiecKind
    identity: IRQiecId | None = None
    kind: Literal["type-variable"] = "type-variable"


class IRQiecTypeConstructor(dx.Model):
    """A fully qualified type constructor and its kinding telescope.

    Parameters
    ----------
    id
        The constructor's stable identity, which alone determines equality.
    name
        The constructor's display name.
    telescope
        The binders the constructor's arguments instantiate, in order.
    """

    id: IRQiecId
    name: str
    telescope: tuple[IRQiecBinder, ...] = ()


class IRQiecTypeApplication(IRQiecStatic):
    """A type constructor applied to static arguments.

    Parameters
    ----------
    constructor
        The constructor applied.
    arguments
        The arguments instantiating the constructor's telescope, in order;
        empty for a nullary constructor.
    kind
        The discriminator; always ``"type-application"``.
    """

    constructor: IRQiecTypeConstructor
    arguments: tuple[IRQiecStatic, ...] = ()
    kind: Literal["type-application"] = "type-application"


class IRQiecFunctionType(IRQiecStatic):
    """A pure function type.

    An effectful codomain is a
    [`IRQiecComputationType`][quivers.transpile.qiec_ir.IRQiecComputationType],
    which keeps the value and computation strata apart.

    Parameters
    ----------
    parameter
        The argument type.
    result
        The result type.
    kind
        The discriminator; always ``"function-type"``.
    """

    parameter: IRQiecStatic
    result: IRQiecStatic
    kind: Literal["function-type"] = "function-type"


class IRQiecEqualityType(IRQiecStatic):
    """The proposition that two static arguments are equal.

    Parameters
    ----------
    classifier
        The kind or index sort both sides inhabit.
    left
        The left side of the equation.
    right
        The right side of the equation.
    kind
        The discriminator; always ``"equality-type"``.
    """

    classifier: IRQiecKind | IRQiecIndexSort
    left: IRQiecStatic
    right: IRQiecStatic
    kind: Literal["equality-type"] = "equality-type"


class IRQiecEffectVariable(IRQiecStatic):
    """A variable standing for an effect interface application.

    Parameters
    ----------
    name
        The variable's display name.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    kind
        The discriminator; always ``"effect-variable"``.
    """

    name: str
    identity: IRQiecId | None = None
    kind: Literal["effect-variable"] = "effect-variable"


class IRQiecEffectRef(IRQiecStatic):
    """One closed effect interface application.

    Parameters
    ----------
    id
        The stable identity of the interface declaration.
    name
        The interface's display name.
    arguments
        The arguments instantiating the interface's telescope, in order.
    kind
        The discriminator; always ``"effect-ref"``.
    """

    id: IRQiecId
    name: str
    arguments: tuple[IRQiecStatic, ...] = ()
    kind: Literal["effect-ref"] = "effect-ref"


class IRQiecLocal(dx.Model):
    """A typed binder for a runtime value.

    Parameters
    ----------
    name
        The binder's display name.
    type
        The type of every value bound to it.
    """

    name: str
    type: IRQiecStatic


class IRQiecRowVariable(dx.Model):
    """The open tail of an effect row, with the instances it excludes.

    Parameters
    ----------
    name
        The display name, used in diagnostics only.
    identity
        The stable identity, which equality is taken from.
    lacks
        The instances the tail is proven not to contain.
    """

    name: str
    identity: IRQiecId
    lacks: tuple[IRQiecId, ...] = ()


class IRQiecRowEntry(dx.Model):
    """One lexical effect instance and the interface it implements.

    Parameters
    ----------
    instance
        The lexical instance, which is the row's key.
    effect
        The interface application the instance implements.
    """

    instance: IRQiecId
    effect: IRQiecEffectRef


class IRQiecEffectRow(dx.Model):
    """A finite map from lexical instances to interfaces, plus a tail.

    Parameters
    ----------
    entries
        The instances the row names, each with its interface.
    tail
        A row variable standing for further entries, or ``None`` for a
        closed row.
    """

    entries: tuple[IRQiecRowEntry, ...] = ()
    tail: IRQiecRowVariable | None = None


class IRQiecComputationType(dx.Model):
    """The type of a computation: its effect row and result type.

    Parameters
    ----------
    effects
        The row of effect instances the computation may perform.
    result
        The type of the value it returns.
    """

    effects: IRQiecEffectRow
    result: IRQiecStatic


class IRQiecEvidence(dx.TaggedUnion, discriminator="kind"):
    """Kernel-issued equality evidence."""


class IRQiecReflexivity(IRQiecEvidence):
    """Evidence that an equality holds because both sides are the same term.

    Parameters
    ----------
    equality
        The proposition witnessed.
    kind
        The discriminator; always ``"reflexivity"``.
    """

    equality: IRQiecEqualityType
    kind: Literal["reflexivity"] = "reflexivity"


class IRQiecBranchGiven(IRQiecEvidence):
    """Evidence granted by a case branch's constructor refinement.

    Parameters
    ----------
    id
        The stable identity of the given, derived from the branch scope.
    equality
        The proposition the branch's constructor makes available.
    kind
        The discriminator; always ``"branch-given"``.
    """

    id: IRQiecId
    equality: IRQiecEqualityType
    kind: Literal["branch-given"] = "branch-given"


class IRQiecLiteral(dx.TaggedUnion, discriminator="kind"):
    """JSON-safe literal data, including bytes and nested tuples."""


class IRQiecNullLiteral(IRQiecLiteral):
    """The null literal.

    Parameters
    ----------
    kind
        The discriminator; always ``"null"``.
    """

    kind: Literal["null"] = "null"


class IRQiecBoolLiteral(IRQiecLiteral):
    """A Boolean literal.

    Parameters
    ----------
    value
        The Boolean.
    kind
        The discriminator; always ``"bool"``.
    """

    value: bool
    kind: Literal["bool"] = "bool"


class IRQiecIntLiteral(IRQiecLiteral):
    """An integer literal.

    Parameters
    ----------
    value
        The integer.
    kind
        The discriminator; always ``"int"``.
    """

    value: int
    kind: Literal["int"] = "int"


class IRQiecFloatLiteral(IRQiecLiteral):
    """A floating-point literal.

    Parameters
    ----------
    value
        The number.
    kind
        The discriminator; always ``"float"``.
    """

    value: float
    kind: Literal["float"] = "float"


class IRQiecStringLiteral(IRQiecLiteral):
    """A string literal.

    Parameters
    ----------
    value
        The string.
    kind
        The discriminator; always ``"string"``.
    """

    value: str
    kind: Literal["string"] = "string"


class IRQiecBytesLiteral(IRQiecLiteral):
    """A byte-string literal.

    Parameters
    ----------
    value
        The bytes, written as a hexadecimal string.
    kind
        The discriminator; always ``"bytes"``.
    """

    value: str
    kind: Literal["bytes"] = "bytes"


class IRQiecTupleLiteral(IRQiecLiteral):
    """A tuple of literals.

    Parameters
    ----------
    items
        The component literals, in order.
    kind
        The discriminator; always ``"tuple"``.
    """

    items: tuple[IRQiecLiteral, ...]
    kind: Literal["tuple"] = "tuple"


class IRQiecValue(dx.TaggedUnion, discriminator="kind"):
    """Stable value node consumed by QIEC-capable renderers."""


class IRQiecVar(IRQiecValue):
    """Reference to a bound local.

    Parameters
    ----------
    local
        The binder referenced.
    kind
        The discriminator; always ``"var"``.
    """

    local: IRQiecLocal
    kind: Literal["var"] = "var"


class IRQiecLiteralValue(IRQiecValue):
    """A literal host value at a primitive or tuple type.

    Parameters
    ----------
    value
        The literal's data.
    type
        The literal's type.
    kind
        The discriminator; always ``"literal"``.
    """

    value: IRQiecLiteral
    type: IRQiecStatic
    kind: Literal["literal"] = "literal"


class IRQiecConstructorValue(IRQiecValue):
    """Application of a declared constructor to static and value arguments.

    Parameters
    ----------
    constructor
        The stable identity of the constructor applied.
    static_arguments
        The constructor's telescope instantiation, in binder order.
    fields
        The field values, in declaration order.
    result_type
        The indexed family type the application inhabits.
    kind
        The discriminator; always ``"constructor"``.
    """

    constructor: IRQiecId
    static_arguments: tuple[IRQiecStatic, ...]
    fields: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    kind: Literal["constructor"] = "constructor"


class IRQiecEvidenceValue(IRQiecValue):
    """Kernel-checked equality evidence used as a value.

    Parameters
    ----------
    evidence
        The evidence term.
    kind
        The discriminator; always ``"evidence"``.
    """

    evidence: IRQiecEvidence
    kind: Literal["evidence"] = "evidence"


class IRQiecAttachmentRef(IRQiecValue):
    """A stable reference to a runtime-owned host value.

    Parameters
    ----------
    attachment
        The identity under which a runtime provider binds the host value.
    type
        The type the bound value inhabits.
    kind
        The discriminator; always ``"attachment"``.
    """

    attachment: IRQiecId
    type: IRQiecStatic
    kind: Literal["attachment"] = "attachment"


class IRQiecPrimitiveApplication(IRQiecValue):
    """Application of a pure primitive from the closed registry.

    Parameters
    ----------
    primitive
        The primitive's stable identity.
    name
        The primitive's nominal name.
    arguments
        The value arguments, in order.
    result_type
        The primitive's result type.
    origin
        The application's source location.
    kind
        The discriminator; always ``"primitive"``.
    """

    primitive: IRQiecId
    name: str
    arguments: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    origin: IRQiecSourceOrigin
    kind: Literal["primitive"] = "primitive"


class IRQiecTupleValue(IRQiecValue):
    """Construction of a finite product from its components.

    Parameters
    ----------
    items
        The component values, in order.
    result_type
        The product type.
    kind
        The discriminator; always ``"tuple"``.
    """

    items: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    kind: Literal["tuple"] = "tuple"


class IRQiecTensorValue(IRQiecValue):
    """Construction of a tensor from its entries along the outermost axis.

    Parameters
    ----------
    items
        The entries, each an element or a tensor one rank lower.
    result_type
        The ``Tensor`` type constructed.
    kind
        The discriminator; always ``"tensor"``.
    """

    items: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    kind: Literal["tensor"] = "tensor"


class IRQiecProjection(IRQiecValue):
    """Selection of one component of a finite product.

    Parameters
    ----------
    value
        The product value.
    position
        The zero-based component selected.
    result_type
        The component's type.
    kind
        The discriminator; always ``"projection"``.
    """

    value: IRQiecValue
    position: int
    result_type: IRQiecStatic
    kind: Literal["projection"] = "projection"


class IRQiecNamedArgument(dx.Model):
    """One named argument of a distribution construction.

    Parameters
    ----------
    name
        The family parameter supplied.
    value
        The value supplied for it.
    """

    name: str
    value: IRQiecValue


class IRQiecPlateAxis(dx.Model):
    """One axis of a plated distribution.

    Parameters
    ----------
    name
        The axis's source name.
    size
        Its extent, an index term.
    """

    name: str
    size: IRQiecStatic


class IRQiecPlateShape(dx.Model):
    """The plate a distribution is constructed over.

    Parameters
    ----------
    batch
        The independent replication axes, outermost first.
    event
        The joint axes, outermost first.
    """

    batch: tuple[IRQiecPlateAxis, ...] = ()
    event: tuple[IRQiecPlateAxis, ...] = ()


class IRQiecDistributionValue(IRQiecValue):
    """Construction of a distribution from a family of the registry.

    Parameters
    ----------
    family
        The family's stable identity.
    name
        The family's source name.
    arguments
        The named parameters, in source order.
    result_type
        The ``Sampleable`` type constructed.
    origin
        The construction's source location.
    plate
        The plate the construction ranges over; empty for one draw.
    kind
        The discriminator; always ``"distribution"``.
    """

    family: IRQiecId
    name: str
    arguments: tuple[IRQiecNamedArgument, ...]
    result_type: IRQiecStatic
    origin: IRQiecSourceOrigin
    plate: IRQiecPlateShape = IRQiecPlateShape()
    kind: Literal["distribution"] = "distribution"


class IRQiecBijectorValue(IRQiecValue):
    """A bijection of a registered or declared bijector.

    Parameters
    ----------
    bijector
        The bijector's name.
    arguments
        The named parameters, in source order.
    inverted
        Whether the value is the bijector's inverse.
    result_type
        The ``Bijection`` type constructed.
    kind
        The discriminator; always ``"bijector"``.
    """

    bijector: str
    arguments: tuple[IRQiecNamedArgument, ...]
    inverted: bool
    result_type: IRQiecStatic
    kind: Literal["bijector"] = "bijector"


class IRQiecConditionalValue(IRQiecValue):
    """One lazily selected pure value with a shared checked result type.

    Parameters
    ----------
    condition
        Scalar Boolean selecting the active branch.
    then, otherwise
        Equally typed branches; only the selected branch is evaluated.
    result_type
        Common branch type.
    kind
        Discriminator, always ``conditional_value``.
    """

    condition: IRQiecValue
    then: IRQiecValue
    otherwise: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["conditional_value"] = "conditional_value"


class IRQiecLogMass(IRQiecValue):
    """Total measure mass, retaining independent batch axes.

    Parameters
    ----------
    sampleable
        The measure queried.
    origin
        Query source location.
    batch
        Retained batch axes; empty for a scalar total log weight.
    kind
        Discriminator, always ``"log_mass"``.
    """

    sampleable: IRQiecValue
    origin: IRQiecSourceOrigin
    batch: tuple[IRQiecPlateAxis, ...] = ()
    kind: Literal["log_mass"] = "log_mass"


class IRQiecLogDensity(IRQiecValue):
    """Evaluation of a distribution's log density at a value.

    Parameters
    ----------
    sampleable
        The distribution.
    value
        The point evaluated.
    origin
        The evaluation's source location.
    batch
        The batch axes the weights are kept apart over; empty for one
        total weight.
    kind
        The discriminator; always ``"log_density"``.
    """

    sampleable: IRQiecValue
    value: IRQiecValue
    origin: IRQiecSourceOrigin
    batch: tuple[IRQiecPlateAxis, ...] = ()
    kind: Literal["log_density"] = "log_density"


class IRQiecGather(IRQiecValue):
    """Selection along a tensor's outermost axis.

    Parameters
    ----------
    value
        The tensor selected from.
    index
        An integer or a tensor of integers.
    result_type
        The selection's type.
    kind
        The discriminator; always ``"gather"``.
    """

    value: IRQiecValue
    index: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["gather"] = "gather"


class IRQiecWeightSum(IRQiecValue):
    """The total of a tensor of log weights.

    Parameters
    ----------
    value
        The weights.
    kind
        The discriminator; always ``"weight_sum"``.
    """

    value: IRQiecValue
    kind: Literal["weight_sum"] = "weight_sum"


class IRQiecSegmentSum(IRQiecValue):
    """Per-group totals of a vector of log weights.

    Parameters
    ----------
    value
        The weights.
    index
        Each entry's group.
    groups
        The number of groups.
    result_type
        The totals' type.
    kind
        The discriminator; always ``"segment_sum"``.
    """

    value: IRQiecValue
    index: IRQiecValue
    groups: IRQiecStatic
    result_type: IRQiecStatic
    kind: Literal["segment_sum"] = "segment_sum"


class IRQiecKernelMatrix(IRQiecValue):
    """A covariance matrix over input locations.

    Parameters
    ----------
    inputs
        The locations.
    kernel
        The kernel's name.
    length_scale
        Its length scale.
    amplitude
        Its amplitude, whose square scales the matrix.
    jitter
        The diagonal jitter.
    result_type
        The matrix type.
    kind
        The discriminator; always ``"kernel_matrix"``.
    """

    inputs: IRQiecValue
    kernel: str
    length_scale: IRQiecValue
    amplitude: IRQiecValue
    jitter: float
    result_type: IRQiecStatic
    kind: Literal["kernel_matrix"] = "kernel_matrix"


class IRQiecAffineMap(IRQiecValue):
    """One head of an affine parameter map.

    Parameters
    ----------
    weight
        The weight matrix.
    bias
        The bias vector.
    sources
        The conditioning row's factors in order.
    row_offset
        The first row of the head's block.
    rows
        The block's height.
    transform
        ``"identity"``, ``"exp"``, or ``"exp_floor"``.
    result_type
        The head's type.
    kind
        The discriminator; always ``"affine_map"``.
    """

    weight: IRQiecValue
    bias: IRQiecValue
    sources: tuple[IRQiecValue, ...]
    row_offset: int
    rows: int
    transform: Literal["identity", "exp", "exp_floor"]
    result_type: IRQiecStatic
    kind: Literal["affine_map"] = "affine_map"


class IRQiecTableMap(IRQiecValue):
    """One head of a table-indexed parameter map.

    Parameters
    ----------
    table
        The parameter table, one row per element of the domain.
    index
        The element of the domain.
    row_offset
        The first column of the head's block.
    rows
        The block's width.
    transform
        ``"identity"``, ``"exp"``, or ``"exp_floor"``.
    result_type
        The head's type.
    kind
        The discriminator; always ``"table_map"``.
    """

    table: IRQiecValue
    index: IRQiecValue
    row_offset: int
    rows: int
    transform: Literal["identity", "exp", "exp_floor"]
    result_type: IRQiecStatic
    kind: Literal["table_map"] = "table_map"


class IRQiecSiteValue(IRQiecValue):
    """A named sample site.

    Parameters
    ----------
    label
        The site's source name.
    result_type
        The ``Site`` type of the value it produces.
    kind
        The discriminator; always ``"site"``.
    """

    label: str
    result_type: IRQiecStatic
    kind: Literal["site"] = "site"


class IRQiecReduction(IRQiecValue):
    """A number summarizing every entry of a tensor.

    Parameters
    ----------
    operator
        The reduction.
    value
        The tensor.
    result_type
        The element type.
    kind
        The discriminator; always ``"reduction"``.
    """

    operator: str
    value: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["reduction"] = "reduction"


class IRQiecRowwise(IRQiecValue):
    """An operation along a tensor's last axis keeping its shape.

    Parameters
    ----------
    operator
        The operation.
    value
        The tensor.
    result_type
        The tensor's type.
    kind
        The discriminator; always ``"rowwise"``.
    """

    operator: str
    value: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["rowwise"] = "rowwise"


class IRQiecKernelOption(dx.Model):
    """One static option of a tensor-kernel application.

    Parameters
    ----------
    name
        The option's name.
    literal
        Its value when it is a literal, else ``None``.
    index
        Its value when it is an index term, else ``None``.
    """

    name: str
    literal: bool | int | float | str | None = None
    index: IRQiecStatic | None = None


class IRQiecTensorKernel(IRQiecValue):
    """The application of a registered tensor kernel.

    Parameters
    ----------
    kernel
        The kernel's registry name.
    arguments
        The runtime operands.
    options
        The static options, sorted by name.
    result_type
        The result's type: a tensor, a product, or a record.
    kind
        The discriminator; always ``"tensor_kernel"``.
    """

    kernel: str
    arguments: tuple[IRQiecValue, ...]
    options: tuple[IRQiecKernelOption, ...] = ()
    result_type: IRQiecStatic
    kind: Literal["tensor_kernel"] = "tensor_kernel"


class IRQiecComprehension(IRQiecValue):
    """A tensor built by evaluating a body at every index of an axis.

    Parameters
    ----------
    binder
        The index local.
    extent
        The axis's extent.
    body
        The entry at each index.
    result_type
        The tensor type.
    kind
        The discriminator; always ``"comprehension"``.
    """

    binder: IRQiecLocal
    extent: IRQiecStatic
    body: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["comprehension"] = "comprehension"


class IRQiecLetBinding(dx.Model):
    """One binding of an :class:`IRQiecLetValue`.

    Parameters
    ----------
    binder
        The local the bound value is read through.
    value
        The value bound, evaluated once.
    """

    binder: IRQiecLocal
    value: IRQiecValue


class IRQiecLetValue(IRQiecValue):
    """A pure value shared by name through sequential bindings.

    Parameters
    ----------
    bindings
        The bindings in evaluation order; each is in scope in the later
        ones and in the body.
    body
        The value the term denotes.
    result_type
        The body's type.
    kind
        The discriminator; always ``"let"``.
    """

    bindings: tuple[IRQiecLetBinding, ...]
    body: IRQiecValue
    result_type: IRQiecStatic
    kind: Literal["let"] = "let"


class IRQiecIndexFold(IRQiecValue):
    """A pure step applied at every index of an axis, threading a state.

    Parameters
    ----------
    state
        The local the step reads the current state through.
    index
        The ``Int`` local the step reads the current index through.
    extent
        The number of steps.
    initial
        The state before the first step.
    body
        The next state.
    collect
        Whether the value is the states after every step, stacked along
        a leading axis of the extent (a scan), rather than the last state
        (a fold).
    result_type
        The value's type.
    kind
        The discriminator; always ``"index-fold"``.
    """

    state: IRQiecLocal
    index: IRQiecLocal
    extent: IRQiecStatic
    initial: IRQiecValue
    body: IRQiecValue
    collect: bool
    result_type: IRQiecStatic
    kind: Literal["index-fold"] = "index-fold"


class IRQiecTransportValue(IRQiecValue):
    """Transport of a value along kernel-checked equality evidence.

    Parameters
    ----------
    evidence
        The equality the value is carried across.
    value
        The value at the equality's left type.
    target_type
        The type the transported value inhabits, which the equality's right
        side determines.
    kind
        The discriminator; always ``"transport"``.
    """

    evidence: IRQiecEvidence
    value: IRQiecValue
    target_type: IRQiecStatic
    kind: Literal["transport"] = "transport"


class IRQiecEffectRequest(dx.Model):
    """A typed request for one effect operation.

    Parameters
    ----------
    instance
        The effect instance the request is addressed to.
    effect
        The instance's interface application.
    operation
        The operation requested.
    static_arguments
        The operation's telescope instantiation, in binder order.
    arguments
        The value arguments, one per operation argument.
    result_type
        The type of the value the operation returns under the instantiation.
    origin
        Where the request was written and how it was reached.
    """

    instance: IRQiecId
    effect: IRQiecEffectRef
    operation: IRQiecId
    static_arguments: tuple[IRQiecStatic, ...]
    arguments: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    origin: IRQiecSiteProvenance


class IRQiecComputation(dx.TaggedUnion, discriminator="kind"):
    """Stable computation node consumed by QIEC-capable renderers."""


class IRQiecReturn(IRQiecComputation):
    """Return of a value with no effects.

    Parameters
    ----------
    value
        The value produced.
    kind
        The discriminator; always ``"return"``.
    """

    value: IRQiecValue
    kind: Literal["return"] = "return"


class IRQiecBindStep(dx.Model):
    """One step of a bind sequence: a computation and the local it binds.

    Parameters
    ----------
    binder
        The local the step's result is bound to.
    first
        The computation run at the step.
    """

    binder: IRQiecLocal
    first: IRQiecComputation


class IRQiecBind(IRQiecComputation):
    """A straight-line sequence of binds ending in a computation.

    A kernel ``Bind`` chain nests one bind inside the next; the mirror
    keeps the chain flat so a long straight-line body is a tuple of
    steps rather than a term as deep as it is long.

    Parameters
    ----------
    steps
        The binds, in evaluation order; each may read the binders before
        it.
    then
        The computation after the last step, which may read every binder.
    kind
        The discriminator; always ``"bind"``.
    """

    steps: tuple[IRQiecBindStep, ...]
    then: IRQiecComputation
    kind: Literal["bind"] = "bind"


class IRQiecPerform(IRQiecComputation):
    """Performance of one effect operation.

    Parameters
    ----------
    request
        The operation, its instance, arguments, and result type.
    kind
        The discriminator; always ``"perform"``.
    """

    request: IRQiecEffectRequest
    kind: Literal["perform"] = "perform"


class IRQiecHandle(IRQiecComputation):
    """A computation run under a handler installed for one effect instance.

    Parameters
    ----------
    instance
        The effect instance whose operations the handler intercepts.
    handler
        The stable identity of the handler installed.
    computation
        The handled computation.
    static_arguments
        The handler's telescope instantiation, in binder order.
    arguments
        The initial values of the handler's parameters.
    kind
        The discriminator; always ``"handle"``.
    """

    instance: IRQiecId
    handler: IRQiecId
    computation: IRQiecComputation
    static_arguments: tuple[IRQiecStatic, ...] = ()
    arguments: tuple[IRQiecValue, ...] = ()
    kind: Literal["handle"] = "handle"


class IRQiecCaseMotive(dx.Model):
    """The result family of an indexed case expression.

    Parameters
    ----------
    indices
        The binders abstracting the scrutinee's indices in ``result_type``.
    result_type
        The type every branch produces, over ``indices``.
    """

    indices: tuple[IRQiecBinder, ...]
    result_type: IRQiecStatic


class IRQiecCaseBranch(dx.Model):
    """One branch of an indexed case expression.

    Parameters
    ----------
    constructor
        The constructor this branch matches.
    static_arguments
        The constructor's static arguments as bound by the pattern, in
        binder order.
    fields
        The locals binding the constructor's fields, in declaration order.
    body
        The computation run when the branch is selected.
    scope
        The static scope identity under which the branch's skolems and
        equality evidence are minted.
    """

    constructor: IRQiecId
    static_arguments: tuple[IRQiecStatic, ...]
    fields: tuple[IRQiecLocal, ...]
    body: IRQiecComputation
    scope: IRQiecId


class IRQiecCase(IRQiecComputation):
    """Case analysis over an indexed family value.

    Parameters
    ----------
    scrutinee
        The value analyzed.
    motive
        The result family, over the scrutinee's indices.
    branches
        One branch per constructor considered.
    kind
        The discriminator; always ``"case"``.
    """

    scrutinee: IRQiecValue
    motive: IRQiecCaseMotive
    branches: tuple[IRQiecCaseBranch, ...]
    kind: Literal["case"] = "case"


class IRQiecIf(IRQiecComputation):
    """Branch on a Boolean value.

    Parameters
    ----------
    condition
        The Boolean value branched on.
    then
        The computation run when the condition holds.
    otherwise
        The computation run when it does not.
    kind
        The discriminator; always ``"if"``.
    """

    condition: IRQiecValue
    then: IRQiecComputation
    otherwise: IRQiecComputation
    kind: Literal["if"] = "if"


class IRQiecCall(IRQiecComputation):
    """Application of a named computation by stable identity.

    Parameters
    ----------
    callee
        The identity of the computation called.
    name
        The callee's display name.
    static_arguments
        The callee's telescope instantiation, in binder order.
    arguments
        The value arguments, one per callee parameter.
    result_type
        The callee's result type under the instantiation.
    effects
        The callee's effect row under the instantiation.
    origin
        The call site's source location.
    kind
        The discriminator; always ``"call"``.
    """

    callee: IRQiecId
    name: str
    static_arguments: tuple[IRQiecStatic, ...]
    arguments: tuple[IRQiecValue, ...]
    result_type: IRQiecStatic
    effects: IRQiecEffectRow
    origin: IRQiecSourceOrigin
    kind: Literal["call"] = "call"


class IRQiecResume(IRQiecComputation):
    """Invocation of the enclosing handler clause's continuation.

    Parameters
    ----------
    value
        The value returned to the suspended computation.
    origin
        The resumption's source location.
    arguments
        The values the handler's parameters have while the resumed
        computation runs.
    kind
        The discriminator; always ``"resume"``.
    """

    value: IRQiecValue
    origin: IRQiecSourceOrigin
    arguments: tuple[IRQiecValue, ...] = ()
    kind: Literal["resume"] = "resume"


class IRQiecNewInstance(IRQiecComputation):
    """Lexically scoped allocation of an effect instance.

    Parameters
    ----------
    instance
        The scope-derived identity of the allocated instance.
    effect
        The applied interface the instance provides.
    body
        The computation within which the instance is in scope.
    origin
        The allocation's source location.
    kind
        The discriminator; always ``"new_instance"``.
    """

    instance: IRQiecId
    effect: IRQiecEffectRef
    body: IRQiecComputation
    origin: IRQiecSourceOrigin
    kind: Literal["new_instance"] = "new_instance"


class IRQiecMask(IRQiecComputation):
    """Route one instance's requests past the innermost handler of it.

    Parameters
    ----------
    instance
        The masked instance.
    body
        The computation whose requests to the instance skip one handler.
    kind
        The discriminator; always ``"mask"``.
    """

    instance: IRQiecId
    body: IRQiecComputation
    kind: Literal["mask"] = "mask"


class IRQiecLoop(IRQiecComputation):
    """A computation run at every index of an axis, threading a state.

    Parameters
    ----------
    state
        The local the body reads the current state through.
    index
        The ``Int`` local the body reads the current index through.
    extent
        The number of steps.
    initial
        The state before the first step.
    body
        The step; it returns the next state, and its effects run in index
        order.
    collect
        Whether the result is the states after every step, stacked along a
        leading axis of the extent, rather than the last state.
    result_type
        The result's type.
    kind
        The discriminator; always ``"loop"``.
    """

    state: IRQiecLocal
    index: IRQiecLocal
    extent: IRQiecStatic
    initial: IRQiecValue
    body: IRQiecComputation
    collect: bool
    result_type: IRQiecStatic
    kind: Literal["loop"] = "loop"


class IRQiecFieldDef(dx.Model):
    """One named, typed field of a constructor.

    Parameters
    ----------
    name
        The field's display name.
    type
        The field's type, which may mention the constructor's telescope.
    """

    name: str
    type: IRQiecStatic


class IRQiecFamilyDecl(dx.Model):
    """A closed or opaque indexed data family.

    Parameters
    ----------
    id
        The family's stable identity.
    name
        The family's source name.
    parameters
        The binders uniform across every constructor.
    indices
        The binders a constructor result may refine.
    constructors
        The constructors the family declares.
    closed
        Whether the constructor list is exhaustive, which admits coverage
        checking.
    """

    id: IRQiecId
    name: str
    parameters: tuple[IRQiecBinder, ...]
    indices: tuple[IRQiecBinder, ...]
    constructors: tuple[IRQiecId, ...]
    closed: bool = True


class IRQiecConstructorDecl(dx.Model):
    """One constructor of an indexed data family.

    Parameters
    ----------
    id
        The constructor's stable identity.
    family
        The family the constructor belongs to.
    name
        The constructor's source name.
    telescope
        The binders local to the constructor, which are rigid while a
        branch matching it is checked.
    fields
        The values the constructor carries.
    result_indices
        What the constructor fixes the family's indices to, one per family
        index.
    """

    id: IRQiecId
    family: IRQiecId
    name: str
    telescope: tuple[IRQiecBinder, ...]
    fields: tuple[IRQiecFieldDef, ...]
    result_indices: tuple[IRQiecStatic, ...]


class IRQiecArgumentDef(dx.Model):
    """One named, typed value argument of an operation.

    Parameters
    ----------
    name
        The argument's display name.
    type
        The argument's type, which may mention the operation's telescope.
    """

    name: str
    type: IRQiecStatic


class IRQiecOperationDef(dx.Model):
    """One result-indexed request constructor of an effect interface.

    Parameters
    ----------
    id
        The operation's stable identity.
    name
        The operation's source name.
    telescope
        The static binders the operation adds to the interface's own.
    arguments
        The value arguments the request carries.
    result_type
        What resuming the request supplies.
    """

    id: IRQiecId
    name: str
    telescope: tuple[IRQiecBinder, ...]
    arguments: tuple[IRQiecArgumentDef, ...]
    result_type: IRQiecStatic


class IRQiecEffectDef(dx.Model):
    """An effect interface: its telescope and operations.

    Parameters
    ----------
    ref
        The declaration's own reference.
    telescope
        The static binders the interface takes.
    operations
        The declared operations.
    """

    ref: IRQiecEffectRef
    telescope: tuple[IRQiecBinder, ...]
    operations: tuple[IRQiecOperationDef, ...]


class IRQiecHandlerClauseDef(dx.Model):
    """One operation a handler covers, and how it may resume.

    Parameters
    ----------
    operation
        The operation the clause handles.
    grade
        How often the clause may invoke its continuation: never (``"0"``),
        at most once (``"aff"``), exactly once (``"1"``), or any number of
        times (``"omega"``).
    parameters
        The binders for the operation's value arguments, in declaration
        order.
    body
        What the clause does, or ``None`` for a clause whose implementation
        a runtime provider supplies.
    """

    operation: IRQiecId
    grade: Literal["0", "aff", "1", "omega"]
    parameters: tuple[IRQiecLocal, ...] = ()
    body: IRQiecComputation | None = None


class IRQiecHandlerReturnClauseDef(dx.Model):
    """What a handler does with a value its computation returns.

    Parameters
    ----------
    binder
        The local naming the returned value inside the body.
    body
        What the handler produces from it.
    """

    binder: IRQiecLocal
    body: IRQiecComputation


class IRQiecKernelSemiring(dx.Model):
    """A semiring of the algebra hierarchy on one kernel type.

    Parameters
    ----------
    algebra
        The qualified name of the semiring's class, the subject of its
        law claims.
    carrier
        The kernel type of its elements.
    """

    algebra: str
    carrier: IRQiecStatic


class IRQiecForeignSemantics(dx.TaggedUnion, discriminator="kind"):
    """What a foreign handler computes."""


class IRQiecSemiringSum(IRQiecForeignSemantics):
    """A search summing its shots in a semiring.

    Parameters
    ----------
    semiring
        The semiring.
    kind
        The discriminator; always ``"semiring-sum"``.
    """

    semiring: IRQiecKernelSemiring
    kind: Literal["semiring-sum"] = "semiring-sum"


class IRQiecSemiringProduct(IRQiecForeignSemantics):
    """A collector multiplying a scope's weights in a semiring.

    Parameters
    ----------
    semiring
        The semiring.
    forkable
        Whether a shot may continue from a copy of the product so far.
    kind
        The discriminator; always ``"semiring-product"``.
    """

    semiring: IRQiecKernelSemiring
    forkable: bool = False
    kind: Literal["semiring-product"] = "semiring-product"


class IRQiecEnumeration(IRQiecForeignSemantics):
    """An enumeration of a finite draw.

    Parameters
    ----------
    grouped
        Whether it answers one weight per group position.
    reduction
        How it aggregates its shots.
    kind
        The discriminator; always ``"enumeration"``.
    """

    grouped: bool = False
    reduction: Literal["logsumexp", "sum", "mean", "table"] = "logsumexp"
    kind: Literal["enumeration"] = "enumeration"


class IRQiecSettlement(IRQiecForeignSemantics):
    """The settlement of an iteration's stop.

    Parameters
    ----------
    semiring
        The semiring of the value.
    kind
        The discriminator; always ``"settlement"``.
    """

    semiring: IRQiecKernelSemiring
    kind: Literal["settlement"] = "settlement"


class IRQiecHandlerDef(dx.Model):
    """The type-and-coverage signature of a handler.

    Parameters
    ----------
    id
        The handler's stable identity.
    name
        The handler's display name.
    effect
        The interface application the handler handles.
    clauses
        One clause per operation the handler covers.
    input_type
        The result type of the computation the handler accepts.
    output_type
        The type of the handler's answer.
    introduced
        The effects the handler's own clauses perform.
    total
        Whether the clauses cover every operation of ``effect``.
    forwards_unknown
        Whether an operation no clause covers is forwarded outward rather
        than rejected.
    telescope
        The static parameters the handler abstracts over, in order.
    return_clause
        How the handler answers the computation's return, or ``None`` to
        return the value unchanged.
    implementation
        ``"authored"`` when every clause carries a body, ``"foreign"`` when
        a runtime provider supplies the behavior.
    parameters
        The handler's parameters, in declaration order.
    foreign
        What a foreign handler computes, when its declaration states it.
    """

    id: IRQiecId
    name: str
    effect: IRQiecEffectRef
    clauses: tuple[IRQiecHandlerClauseDef, ...]
    input_type: IRQiecStatic
    output_type: IRQiecStatic
    introduced: IRQiecEffectRow
    total: bool
    forwards_unknown: bool
    telescope: tuple[IRQiecBinder, ...]
    return_clause: IRQiecHandlerReturnClauseDef | None = None
    implementation: Literal["authored", "foreign"] = "foreign"
    parameters: tuple[IRQiecLocal, ...] = ()
    foreign: IRQiecForeignSemantics | None = None


class IRQiecNamedEffectInstance(dx.Model):
    """A source name for one lexical effect instance.

    Parameters
    ----------
    name
        The name requests resolve through.
    entry
        The allocated instance and its interface application.
    origin
        Where the instance was declared.
    """

    name: str
    entry: IRQiecRowEntry
    origin: IRQiecSourceOrigin


class IRQiecNamedComputation(dx.Model):
    """One named computation and its checked type.

    Parameters
    ----------
    id
        The computation's stable identity, which calls refer to.
    name
        The display name, unique within the module.
    telescope
        The static parameters the computation abstracts over, in order.
    parameters
        The value parameters, in order.
    body
        The computation's body, with the parameters in scope.
    type
        The checked effect row and result type of ``body``.
    origin
        Where the computation was declared.
    """

    id: IRQiecId
    name: str
    telescope: tuple[IRQiecBinder, ...]
    parameters: tuple[IRQiecLocal, ...]
    body: IRQiecComputation
    type: IRQiecComputationType
    origin: IRQiecSourceOrigin


class IRQiecProgramParameter(dx.Model):
    """One parameter of an elaborated program.

    Parameters
    ----------
    name
        The parameter's name.
    role
        How it is supplied.
    type
        Its type.
    axes
        The name of each dimension of a tensor-typed parameter.
    per_row
        Whether its leading axis is the plate of the draw it fills, so
        that a value without that axis is shared by every row.
    constraint
        A checked value restriction, retained through lowering and recovery.
    """

    name: str
    role: str
    type: IRQiecStatic
    axes: tuple[str, ...] = ()
    per_row: bool = False
    constraint: str | None = None


class IRQiecProgramSite(dx.Model):
    """One probabilistic step of an elaborated program.

    Parameters
    ----------
    name
        The site's label.
    kind
        ``"sample"``, ``"observe"``, or ``"marginal"``.
    family
        The family drawn from.
    batch
        The plate's batch axes.
    event
        The plate's event axes.
    """

    name: str
    kind: str
    family: str
    batch: tuple[IRQiecPlateAxis, ...] = ()
    event: tuple[IRQiecPlateAxis, ...] = ()


class IRQiecProgramEntry(dx.Model):
    """The typed entry point a program declaration elaborates to.

    Parameters
    ----------
    name
        The program's name.
    computation
        The identity of the computation holding its body.
    parameters
        The computation's parameters with their roles.
    return_names
        The names the program returns.
    return_labels
        The labels of a labelled return, or ``None``.
    sites
        The program's probabilistic steps.
    random_instance
        The ``Random`` instance the program samples on.
    score_instance
        The ``Score`` instance the program scores on.
    telescope
        The static index binders of the open input extents.
    """

    name: str
    computation: IRQiecId
    parameters: tuple[IRQiecProgramParameter, ...]
    return_names: tuple[str, ...]
    return_labels: tuple[str, ...] | None
    sites: tuple[IRQiecProgramSite, ...]
    random_instance: IRQiecId
    score_instance: IRQiecId
    telescope: tuple[IRQiecBinder, ...] = ()


class IRQiecObstacle(dx.Model):
    """Why a computation of a projection still installs handlers.

    Parameters
    ----------
    computation
        The computation's name.
    reason
        The obstacle, as a clause naming the handler and the clause, to
        follow "the computation".
    """

    computation: str
    reason: str


class IRQiecModule(dx.Model):
    """The renderer's structural projection of a QIEC module.

    The program plan reads the source-level structure declarations. The
    projection holds the declarations and computations used by the renderer.
    For a target without handler support, ``obstacles`` records why each
    computation that still installs a handler does so.
    """

    module: str
    source_protocol: str
    distribution_families: tuple[DistributionFamily, ...] = ()
    declared_families: tuple[DeclaredFamily, ...] = ()
    declared_bijectors: tuple[DeclaredBijector, ...] = ()
    index_sorts: tuple[IRQiecUserIndexSort, ...] = ()
    families: tuple[IRQiecFamilyDecl, ...] = ()
    constructors: tuple[IRQiecConstructorDecl, ...] = ()
    effects: tuple[IRQiecEffectDef, ...] = ()
    instances: tuple[IRQiecNamedEffectInstance, ...] = ()
    handlers: tuple[IRQiecHandlerDef, ...] = ()
    computations: tuple[IRQiecNamedComputation, ...] = ()
    entries: tuple[IRQiecProgramEntry, ...] = ()
    programs: tuple[IRQiecId, ...] = ()
    obstacles: tuple[IRQiecObstacle, ...] = ()
    gap: str = ""
    abi: str

    def program_computations(self) -> frozenset[str]:
        """The computations that hold programs and their marginal helpers.

        Returns
        -------
        frozenset[str]
            Identity texts of every entry point's computation and of
            every helper it calls, transitively, as the kernel module
            recorded them at lowering.
        """
        return frozenset(identity.text for identity in self.programs)


def _id(value: StableId) -> IRQiecId:
    return IRQiecId(namespace=value.namespace, digest=value.digest)


def _literal(value: object) -> IRQiecLiteral:
    if value is None:
        return IRQiecNullLiteral()
    if isinstance(value, bool):
        return IRQiecBoolLiteral(value=value)
    if isinstance(value, int):
        return IRQiecIntLiteral(value=value)
    if isinstance(value, float):
        return IRQiecFloatLiteral(value=value)
    if isinstance(value, str):
        return IRQiecStringLiteral(value=value)
    if isinstance(value, bytes):
        return IRQiecBytesLiteral(value=value.hex())
    if isinstance(value, tuple):
        return IRQiecTupleLiteral(items=tuple(_literal(item) for item in value))
    raise TypeError(f"unsupported QIEC literal {value!r}")


type IRFieldValue = (
    dx.Model | str | int | float | bool | None | tuple[IRFieldValue, ...]
)
"""A value of a structural IR field: a record, a scalar, or a tuple of them."""


def _convert(value: HeldValue) -> IRFieldValue:  # noqa: C901, PLR0911, PLR0912
    """Recursively project a checked kernel record into structural IR.

    Parameters
    ----------
    value : HeldValue
        A kernel record, identifier, enum, scalar, or tuple of them.

    Returns
    -------
    IRFieldValue
        Its structural IR projection.

    Raises
    ------
    UnsupportedConstruct
        If the value projects a field from a nominal record, converts
        between a position and an element of a named type, or builds or
        analyzes an element of a positional sum, which no target
        represents.
    TypeError
        If the value is of a kind the IR has no model for, or is a
        computation that states row predicates.
    """
    if isinstance(value, StableId):
        return _id(value)
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return tuple(_convert(item) for item in value)
    if isinstance(value, DistributionFamily | DeclaredFamily | DeclaredBijector):
        # Contracts and declarations are already structural: the plan reads
        # a declaration's members by their computation identities.
        return value
    if isinstance(value, ids.SourceOrigin):
        return IRQiecSourceOrigin(
            module=value.module,
            structural_path=value.structural_path,
            role=value.role,
            source_protocol=value.source_protocol,
            file=value.file,
            line=value.line,
            column=value.column,
        )
    if isinstance(value, ids.DynamicAddressFrame):
        return IRQiecDynamicAddressFrame(scope=value.scope, key=value.key)
    if isinstance(value, ids.SiteProvenance):
        return IRQiecSiteProvenance(
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
            dynamic_path=cast(
                tuple[IRQiecDynamicAddressFrame, ...], _convert(value.dynamic_path)
            ),
            resumption_path=value.resumption_path,
            relation=value.relation,
            parents=cast(tuple[IRQiecId, ...], _convert(value.parents)),
        )
    kind_map = {
        k.TypeKind: IRQiecTypeKind,
        k.EffectKind: IRQiecEffectKind,
        k.RowKind: IRQiecRowKind,
    }
    if type(value) in kind_map:
        return kind_map[type(value)]()
    if isinstance(value, k.ArrowKind):
        return IRQiecArrowKind(
            domain=cast(IRQiecKind, _convert(value.domain)),
            codomain=cast(IRQiecKind, _convert(value.codomain)),
        )
    sort_map = {
        k.NatSort: IRQiecNatSort,
        k.TextSort: IRQiecTextSort,
        k.IntSort: IRQiecIntSort,
    }
    if type(value) in sort_map:
        return sort_map[type(value)]()
    if isinstance(value, k.ShapeSort):
        return IRQiecShapeSort(rank=value.rank)
    if isinstance(value, k.ContextSort):
        return IRQiecContextSort(signature=value.signature)
    if isinstance(value, k.UserIndexSort):
        return IRQiecUserIndexSort(
            name=value.name,
            constructors=value.constructors,
            arities=value.arities,
            nat_fields=value.nat_fields,
            text_fields=value.text_fields,
            int_fields=value.int_fields,
            variable_sorts=value.variable_sorts,
            binding_fields=value.binding_fields,
            variable_constructors=value.variable_constructors,
            reference_fields=value.reference_fields,
        )
    if isinstance(value, k.TypeBinder):
        return IRQiecTypeBinder(
            name=value.name,
            type_kind=cast(IRQiecKind, _convert(value.kind)),
            refinable=value.refinable,
        )
    if isinstance(value, k.IndexBinder):
        return IRQiecIndexBinder(
            name=value.name,
            sort=cast(IRQiecIndexSort, _convert(value.sort)),
            refinable=value.refinable,
        )
    if isinstance(value, k.EffectBinder):
        return IRQiecEffectBinder(name=value.name, refinable=value.refinable)
    if isinstance(value, ty.IndexVariable):
        return IRQiecIndexVariable(
            name=value.name,
            sort=cast(IRQiecIndexSort, _convert(value.sort)),
            identity=cast(IRQiecId | None, _convert(value.identity)),
        )
    if isinstance(value, ty.IndexLiteral):
        return IRQiecIndexLiteral(
            value=value.value, sort=cast(IRQiecIndexSort, _convert(value.sort))
        )
    if isinstance(value, ty.IndexConstructor):
        return IRQiecIndexConstructor(
            name=value.name,
            arguments=cast(tuple[IRQiecStatic, ...], _convert(value.arguments)),
            sort=cast(IRQiecIndexSort, _convert(value.sort)),
        )
    if isinstance(value, ty.IndexSum):
        return IRQiecIndexSum(
            terms=cast(tuple[IRQiecStatic, ...], _convert(value.terms)),
            constant=value.constant,
        )
    if isinstance(value, ty.IndexProduct):
        return IRQiecIndexProduct(
            factors=cast(tuple[IRQiecStatic, ...], _convert(value.factors))
        )
    if isinstance(value, ty.ShapeIndex):
        return IRQiecShapeIndex(
            dimensions=cast(tuple[IRQiecStatic, ...], _convert(value.dimensions))
        )
    if isinstance(value, ty.TypeVariable):
        return IRQiecTypeVariable(
            name=value.name,
            type_kind=cast(IRQiecKind, _convert(value.kind)),
            identity=cast(IRQiecId | None, _convert(value.identity)),
        )
    if isinstance(value, ty.TypeConstructorRef):
        return IRQiecTypeConstructor(
            id=_id(value.id),
            name=value.name,
            telescope=cast(tuple[IRQiecBinder, ...], _convert(value.telescope)),
        )
    if isinstance(value, ty.TypeApplication):
        return IRQiecTypeApplication(
            constructor=cast(IRQiecTypeConstructor, _convert(value.constructor)),
            arguments=cast(tuple[IRQiecStatic, ...], _convert(value.arguments)),
        )
    if isinstance(value, ty.FunctionType):
        return IRQiecFunctionType(
            parameter=cast(IRQiecStatic, _convert(value.parameter)),
            result=cast(IRQiecStatic, _convert(value.result)),
        )
    if isinstance(value, ty.EqualityType):
        return IRQiecEqualityType(
            classifier=cast(IRQiecKind | IRQiecIndexSort, _convert(value.kind)),
            left=cast(IRQiecStatic, _convert(value.left)),
            right=cast(IRQiecStatic, _convert(value.right)),
        )
    if isinstance(value, ty.EffectVariable):
        return IRQiecEffectVariable(
            name=value.name, identity=cast(IRQiecId | None, _convert(value.identity))
        )
    if isinstance(value, ty.EffectRef):
        return IRQiecEffectRef(
            id=_id(value.id),
            name=value.name,
            arguments=cast(tuple[IRQiecStatic, ...], _convert(value.arguments)),
        )
    if isinstance(value, tm.Local):
        return IRQiecLocal(
            name=value.name, type=cast(IRQiecStatic, _convert(value.type))
        )
    if isinstance(value, e.RowVariable):
        return IRQiecRowVariable(
            name=value.name,
            identity=_id(value.identity),
            lacks=cast(tuple[IRQiecId, ...], _convert(value.lacks)),
        )
    if isinstance(value, e.RowEntry):
        return IRQiecRowEntry(
            instance=_id(value.instance),
            effect=cast(IRQiecEffectRef, _convert(value.effect)),
        )
    if isinstance(value, e.EffectRow):
        return IRQiecEffectRow(
            entries=cast(tuple[IRQiecRowEntry, ...], _convert(value.entries)),
            tail=cast(IRQiecRowVariable | None, _convert(value.tail)),
        )
    if isinstance(value, e.ComputationType):
        return IRQiecComputationType(
            effects=cast(IRQiecEffectRow, _convert(value.effects)),
            result=cast(IRQiecStatic, _convert(value.result)),
        )
    if isinstance(value, ev.Reflexivity):
        return IRQiecReflexivity(
            equality=cast(IRQiecEqualityType, _convert(value.equality))
        )
    if isinstance(value, ev.BranchGiven):
        return IRQiecBranchGiven(
            id=_id(value.id),
            equality=cast(IRQiecEqualityType, _convert(value.equality)),
        )
    if isinstance(value, tm.Var):
        return IRQiecVar(local=cast(IRQiecLocal, _convert(value.local)))
    if isinstance(value, tm.LiteralValue):
        return IRQiecLiteralValue(
            value=_literal(value.value), type=cast(IRQiecStatic, _convert(value.type))
        )
    if isinstance(value, tm.ParameterName):
        # A target reads a learned parameter under its spelled name.
        return IRQiecLiteralValue(
            value=_literal(value.spelled()),
            type=cast(IRQiecStatic, _convert(ty.STRING)),
        )
    if isinstance(value, tm.ConstructorValue):
        return IRQiecConstructorValue(
            constructor=_id(value.constructor),
            static_arguments=cast(
                tuple[IRQiecStatic, ...], _convert(value.static_arguments)
            ),
            fields=cast(tuple[IRQiecValue, ...], _convert(value.fields)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.EvidenceValue):
        return IRQiecEvidenceValue(
            evidence=cast(IRQiecEvidence, _convert(value.evidence))
        )
    if isinstance(value, tm.AttachmentRef):
        return IRQiecAttachmentRef(
            attachment=_id(value.attachment),
            type=cast(IRQiecStatic, _convert(value.type)),
        )
    if isinstance(value, tm.TransportValue):
        return IRQiecTransportValue(
            evidence=cast(IRQiecEvidence, _convert(value.evidence)),
            value=cast(IRQiecValue, _convert(value.value)),
            target_type=cast(IRQiecStatic, _convert(value.target_type)),
        )
    if isinstance(value, tm.PlateAxis):
        return IRQiecPlateAxis(
            name=value.name, size=cast(IRQiecStatic, _convert(value.size))
        )
    if isinstance(value, tm.PlateShape):
        return IRQiecPlateShape(
            batch=cast(tuple[IRQiecPlateAxis, ...], _convert(value.batch)),
            event=cast(tuple[IRQiecPlateAxis, ...], _convert(value.event)),
        )
    if isinstance(value, tm.DistributionValue):
        return IRQiecDistributionValue(
            family=_id(value.family),
            name=value.name,
            arguments=tuple(
                IRQiecNamedArgument(name=name, value=cast(IRQiecValue, _convert(item)))
                for name, item in value.arguments
            ),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
            plate=cast(IRQiecPlateShape, _convert(value.plate)),
        )
    if isinstance(value, tm.BijectorValue):
        return IRQiecBijectorValue(
            bijector=value.bijector,
            arguments=tuple(
                IRQiecNamedArgument(name=name, value=cast(IRQiecValue, _convert(item)))
                for name, item in value.arguments
            ),
            inverted=value.inverted,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.ConditionalValue):
        return IRQiecConditionalValue(
            condition=cast(IRQiecValue, _convert(value.condition)),
            then=cast(IRQiecValue, _convert(value.then)),
            otherwise=cast(IRQiecValue, _convert(value.otherwise)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.LogMass):
        return IRQiecLogMass(
            sampleable=cast(IRQiecValue, _convert(value.sampleable)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
            batch=cast(tuple[IRQiecPlateAxis, ...], _convert(value.batch)),
        )
    if isinstance(value, tm.LogDensity):
        return IRQiecLogDensity(
            sampleable=cast(IRQiecValue, _convert(value.sampleable)),
            value=cast(IRQiecValue, _convert(value.value)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
            batch=cast(tuple[IRQiecPlateAxis, ...], _convert(value.batch)),
        )
    if isinstance(value, tm.Gather):
        return IRQiecGather(
            value=cast(IRQiecValue, _convert(value.value)),
            index=cast(IRQiecValue, _convert(value.index)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.WeightSum):
        return IRQiecWeightSum(value=cast(IRQiecValue, _convert(value.value)))
    if isinstance(value, tm.SegmentSum):
        return IRQiecSegmentSum(
            value=cast(IRQiecValue, _convert(value.value)),
            index=cast(IRQiecValue, _convert(value.index)),
            groups=cast(IRQiecStatic, _convert(value.groups)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.KernelMatrix):
        return IRQiecKernelMatrix(
            inputs=cast(IRQiecValue, _convert(value.inputs)),
            kernel=value.kernel,
            length_scale=cast(IRQiecValue, _convert(value.length_scale)),
            amplitude=cast(IRQiecValue, _convert(value.amplitude)),
            jitter=value.jitter,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.Reduction):
        return IRQiecReduction(
            operator=value.operator,
            value=cast(IRQiecValue, _convert(value.value)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.Rowwise):
        return IRQiecRowwise(
            operator=value.operator,
            value=cast(IRQiecValue, _convert(value.value)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.TensorKernel):
        return IRQiecTensorKernel(
            kernel=value.kernel,
            arguments=tuple(
                cast(IRQiecValue, _convert(argument)) for argument in value.arguments
            ),
            options=tuple(
                IRQiecKernelOption(name=option.name, literal=option.value)
                if isinstance(option.value, bool | int | float | str)
                else IRQiecKernelOption(
                    name=option.name,
                    index=cast(IRQiecStatic, _convert(option.value)),
                )
                for option in value.options
            ),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.Comprehension):
        return IRQiecComprehension(
            binder=cast(IRQiecLocal, _convert(value.binder)),
            extent=cast(IRQiecStatic, _convert(value.extent)),
            body=cast(IRQiecValue, _convert(value.body)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.IndexFold | tm.IndexScan):
        state, index = value.binders
        return IRQiecIndexFold(
            state=cast(IRQiecLocal, _convert(state)),
            index=cast(IRQiecLocal, _convert(index)),
            extent=cast(IRQiecStatic, _convert(value.extent)),
            initial=cast(IRQiecValue, _convert(value.initial)),
            body=cast(IRQiecValue, _convert(value.body)),
            collect=isinstance(value, tm.IndexScan),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.LetValue):
        return IRQiecLetValue(
            bindings=tuple(
                IRQiecLetBinding(
                    binder=cast(IRQiecLocal, _convert(binding.binder)),
                    value=cast(IRQiecValue, _convert(binding.value)),
                )
                for binding in value.bindings
            ),
            body=cast(IRQiecValue, _convert(value.body)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.AffineMap):
        return IRQiecAffineMap(
            weight=cast(IRQiecValue, _convert(value.weight)),
            bias=cast(IRQiecValue, _convert(value.bias)),
            sources=cast(tuple[IRQiecValue, ...], _convert(value.sources)),
            row_offset=value.row_offset,
            rows=value.rows,
            transform=value.transform,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.TableMap):
        return IRQiecTableMap(
            table=cast(IRQiecValue, _convert(value.table)),
            index=cast(IRQiecValue, _convert(value.index)),
            row_offset=value.row_offset,
            rows=value.rows,
            transform=value.transform,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.SiteValue):
        return IRQiecSiteValue(
            label=value.label,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.PrimitiveApplication):
        return IRQiecPrimitiveApplication(
            primitive=_id(value.primitive),
            name=value.name,
            arguments=cast(tuple[IRQiecValue, ...], _convert(value.arguments)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
        )
    if isinstance(value, tm.TupleValue):
        return IRQiecTupleValue(
            items=cast(tuple[IRQiecValue, ...], _convert(value.items)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.TensorValue):
        return IRQiecTensorValue(
            items=cast(tuple[IRQiecValue, ...], _convert(value.items)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.Ordinal | tm.FromOrdinal):
        # Axis erasure holds an element of Fin e as its position and drops
        # both terms there; what remains converts between a position and an
        # element of a named type, a value the IR has no form for.
        raise UnsupportedConstruct(
            "qiec-ir", ["qiec:capability:named-type-position:module"]
        )
    if isinstance(value, tm.SumInjection | tm.SumCase):
        # An element of a positional sum is a summand's element with its
        # position, a value the IR has no form for.
        raise UnsupportedConstruct(
            "qiec-ir", ["qiec:capability:positional-sum-value:module"]
        )
    if isinstance(value, tm.Projection):
        if isinstance(value.value, tm.Var):
            source = value.value.local.type
            if isinstance(source, ty.TypeApplication) and not _product_application(
                source
            ):
                raise UnsupportedConstruct(
                    "qiec-ir", ["qiec:capability:nominal-record-projection:module"]
                )
        return IRQiecProjection(
            value=cast(IRQiecValue, _convert(value.value)),
            position=value.position,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, e.EffectRequest):
        return IRQiecEffectRequest(
            instance=_id(value.instance),
            effect=cast(IRQiecEffectRef, _convert(value.effect)),
            operation=_id(value.operation),
            static_arguments=cast(
                tuple[IRQiecStatic, ...], _convert(value.static_arguments)
            ),
            arguments=cast(tuple[IRQiecValue, ...], _convert(value.arguments)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
            origin=cast(IRQiecSiteProvenance, _convert(value.origin)),
        )
    if isinstance(value, tm.Return):
        return IRQiecReturn(value=cast(IRQiecValue, _convert(value.value)))
    if isinstance(value, tm.WithTraceAddresses):
        return _convert(value.body)
    if isinstance(value, tm.Bind):
        steps: list[IRQiecBindStep] = []
        current: tm.Computation = value
        while isinstance(current, tm.Bind):
            if isinstance(
                current.first,
                tm.CallAddress | tm.InstanceAddress | tm.HandlerReturnAddress,
            ):
                current = current.then
                continue
            steps.append(
                IRQiecBindStep(
                    binder=cast(IRQiecLocal, _convert(current.binder)),
                    first=cast(IRQiecComputation, _convert(current.first)),
                )
            )
            current = current.then
        if not steps:
            return _convert(current)
        return IRQiecBind(
            steps=tuple(steps),
            then=cast(IRQiecComputation, _convert(current)),
        )
    if isinstance(value, tm.Perform):
        return IRQiecPerform(request=cast(IRQiecEffectRequest, _convert(value.request)))
    if isinstance(value, tm.Handle):
        return IRQiecHandle(
            instance=_id(value.instance),
            handler=_id(value.handler),
            computation=cast(IRQiecComputation, _convert(value.computation)),
            static_arguments=cast(
                tuple[IRQiecStatic, ...], _convert(value.static_arguments)
            ),
            arguments=cast(tuple[IRQiecValue, ...], _convert(value.arguments)),
        )
    if isinstance(value, tm.CaseMotive):
        return IRQiecCaseMotive(
            indices=cast(tuple[IRQiecBinder, ...], _convert(value.indices)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.CaseBranch):
        return IRQiecCaseBranch(
            constructor=_id(value.constructor),
            static_arguments=cast(
                tuple[IRQiecStatic, ...], _convert(value.static_arguments)
            ),
            fields=cast(tuple[IRQiecLocal, ...], _convert(value.fields)),
            body=cast(IRQiecComputation, _convert(value.body)),
            scope=_id(value.scope),
        )
    if isinstance(value, tm.Case):
        if value.otherwise is not None:
            raise TypeError(
                "a case with a default reaches the target representation as "
                "its expansion"
            )
        return IRQiecCase(
            scrutinee=cast(IRQiecValue, _convert(value.scrutinee)),
            motive=cast(IRQiecCaseMotive, _convert(value.motive)),
            branches=cast(tuple[IRQiecCaseBranch, ...], _convert(value.branches)),
        )
    if isinstance(value, tm.If):
        return IRQiecIf(
            condition=cast(IRQiecValue, _convert(value.condition)),
            then=cast(IRQiecComputation, _convert(value.then)),
            otherwise=cast(IRQiecComputation, _convert(value.otherwise)),
        )
    if isinstance(value, tm.Call):
        return IRQiecCall(
            callee=_id(value.callee),
            name=value.name,
            static_arguments=cast(
                tuple[IRQiecStatic, ...], _convert(value.static_arguments)
            ),
            arguments=cast(tuple[IRQiecValue, ...], _convert(value.arguments)),
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
            effects=cast(IRQiecEffectRow, _convert(value.effects)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
        )
    if isinstance(value, tm.Resume):
        return IRQiecResume(
            value=cast(IRQiecValue, _convert(value.value)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
            arguments=cast(tuple[IRQiecValue, ...], _convert(value.arguments)),
        )
    if isinstance(value, tm.Loop):
        state, index = value.binders
        return IRQiecLoop(
            state=cast(IRQiecLocal, _convert(state)),
            index=cast(IRQiecLocal, _convert(index)),
            extent=cast(IRQiecStatic, _convert(value.extent)),
            initial=cast(IRQiecValue, _convert(value.initial)),
            body=cast(IRQiecComputation, _convert(value.body)),
            collect=value.collect,
            result_type=cast(IRQiecStatic, _convert(value.result_type)),
        )
    if isinstance(value, tm.Mask):
        return IRQiecMask(
            instance=_id(value.instance),
            body=cast(IRQiecComputation, _convert(value.body)),
        )
    if isinstance(value, tm.NewInstance):
        return IRQiecNewInstance(
            instance=_id(value.instance),
            effect=cast(IRQiecEffectRef, _convert(value.effect)),
            body=cast(IRQiecComputation, _convert(value.body)),
            origin=cast(IRQiecSourceOrigin, _convert(value.origin)),
        )
    if isinstance(value, fo.KernelSemiring):
        return IRQiecKernelSemiring(
            algebra=value.algebra.name,
            carrier=cast(IRQiecStatic, _convert(value.carrier)),
        )
    if not isinstance(value, QiecModel):
        raise TypeError(f"unsupported QIEC kernel value {value!r}")
    model_map: dict[type[object], type[dx.Model]] = {
        d.FieldDef: IRQiecFieldDef,
        d.FamilyDecl: IRQiecFamilyDecl,
        d.ConstructorDecl: IRQiecConstructorDecl,
        e.ArgumentDef: IRQiecArgumentDef,
        e.OperationDef: IRQiecOperationDef,
        e.EffectDef: IRQiecEffectDef,
        e.HandlerClauseDef: IRQiecHandlerClauseDef,
        e.HandlerReturnClauseDef: IRQiecHandlerReturnClauseDef,
        e.HandlerDef: IRQiecHandlerDef,
        fo.SemiringSum: IRQiecSemiringSum,
        fo.SemiringProduct: IRQiecSemiringProduct,
        fo.Enumeration: IRQiecEnumeration,
        fo.Settlement: IRQiecSettlement,
        m.NamedEffectInstance: IRQiecNamedEffectInstance,
        m.NamedComputation: IRQiecNamedComputation,
        m.QiecModule: IRQiecModule,
        pr.ProgramParameter: IRQiecProgramParameter,
        pr.ProgramSite: IRQiecProgramSite,
        pr.ProgramEntry: IRQiecProgramEntry,
    }
    weakened = isinstance(value, m._WeakenedComputation)
    record = m.NamedComputation if weakened else type(value)
    model = model_map.get(record)
    if model is None:
        raise TypeError(f"unsupported QIEC kernel record {type(value).__qualname__}")
    if isinstance(value, m.NamedComputation) and value.predicates:
        raise TypeError(
            f"computation {value.name!r} states row predicates; a target reads "
            "the first-order module, which has none"
        )
    values = {
        name: _convert(getattr(value, name))
        for name in record.__field_specs__
        if name not in ("tag", "predicates")
    }
    if weakened:
        values["type"] = _convert(value.type.with_(effects=value.body_effects))
    return _construct(model, values)


def _construct(model: type[dx.Model], values: Mapping[str, IRFieldValue]) -> dx.Model:
    """Build an IR record from fields converted one by one.

    The fields are typed only as IR values here, so the record's class
    checks each one against its declared type at construction.

    Parameters
    ----------
    model : type of dx.Model
        The IR record class.
    values : Mapping of str to IRFieldValue
        Its fields by name.

    Returns
    -------
    dx.Model
        The record.
    """
    return model(**values)


class IRQiecCheckedModule(QiecModel):
    """Target-independent IR for a checked module.

    The graph uses the same typed records as the checker and reference
    evaluator. The module is held by value. Its wire form is the versioned
    structural QIEC document. A draft graph can carry typed holes in memory.
    Only stable graphs can be serialized.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_module(self) -> None:
        """Check the graph, including the wiring of its program entries."""
        m.validate_module(self.module)
        _validate_entry_wiring(self.module)

    def to_data(self) -> dict[str, JsonValue]:
        """Encode the graph as a versioned document of records and fields."""
        from quivers.qiec.serialization import to_data

        return to_data(self.module)

    @classmethod
    def from_data(cls, data: object) -> Self:
        """Decode a stable graph and check the resulting module."""
        from quivers.qiec.serialization import SerializationError, from_data

        module = from_data(data)
        if not isinstance(module, QiecModule):
            raise SerializationError("the checked QIEC IR root must be a module")
        return cls(module=module)

    def model_dump(
        self,
        *,
        include: set[str] | None = None,
        exclude: set[str] | None = None,
        by_alias: bool = False,
        exclude_none: bool = False,
        exclude_defaults: bool = False,
    ) -> dict[str, JsonValue]:
        """Read the checked graph as a canonical QIEC document.

        Parameters
        ----------
        include, exclude : set of str or None
            Must be None: the document is the whole graph.
        by_alias : bool
            Ignored; the document's fields have no aliases.
        exclude_none, exclude_defaults : bool
            Must be False, for the same reason.

        Returns
        -------
        dict[str, JsonValue]
            The canonical document, as `to_data` writes it.

        Raises
        ------
        ValueError
            If a field selection is asked for.
        """
        if (
            include is not None
            or exclude is not None
            or exclude_none
            or exclude_defaults
        ):
            raise ValueError(
                "a checked QIEC module is read whole; its document selects no fields"
            )
        return self.to_data()

    @classmethod
    def model_validate(cls, payload: Mapping[str, object]) -> Self:
        """Read and check a canonical QIEC document."""
        return cls.from_data(dict(payload))

    def to_wire_dict(self, *, by_alias: bool = False) -> dict[str, JsonValue]:
        """Expose the QIEC document to Didactic's JSON writer."""
        return self.to_data()

    @classmethod
    def model_validate_json(cls, raw: str | bytes | bytearray) -> Self:
        """Read and check a module from a canonical QIEC wire envelope."""
        from quivers.qiec.serialization import SerializationError, loads

        module = loads(raw)
        if not isinstance(module, QiecModule):
            raise SerializationError("the checked QIEC IR root must be a module")
        return cls(module=module)


def _validate_entry_wiring(module: QiecModule, *, signatures: bool = True) -> None:
    """Check references the plan and program evaluator read from entries."""
    if not module.entries:
        return
    computations = {item.id: item for item in module.computations}
    instances = {item.entry.instance: item.entry.effect.id for item in module.instances}
    names: set[str] = set()
    for entry in module.entries:
        if entry.name in names:
            raise KernelError(
                f"duplicate QIEC program entry {entry.name!r}", "qiec-duplicate"
            )
        names.add(entry.name)
        computation = computations.get(entry.computation)
        if computation is None:
            raise KernelError(
                f"program entry {entry.name!r} names an undeclared computation",
                "qiec-unbound",
            )
        if signatures and (
            entry.telescope != computation.telescope
            or tuple((parameter.name, parameter.type) for parameter in entry.parameters)
            != tuple(
                (parameter.name, parameter.type) for parameter in computation.parameters
            )
        ):
            raise KernelError(
                f"program entry {entry.name!r} disagrees with its computation's parameters",
                "qiec-program",
            )
        if instances.get(entry.random_instance) != RANDOM.id:
            raise KernelError(
                f"program entry {entry.name!r} has an invalid Random instance",
                "qiec-program",
            )
        if instances.get(entry.score_instance) != SCORE.id:
            raise KernelError(
                f"program entry {entry.name!r} has an invalid Score instance",
                "qiec-program",
            )
        # The program wrapper handles the entry's particular instances.
        # An instance of the same effect can leave the actual request open.
        handled = {RANDOM.id: entry.random_instance, SCORE.id: entry.score_instance}
        for effect in computation.type.effects.entries:
            if (
                effect.effect.id in handled
                and effect.instance != handled[effect.effect.id]
            ):
                raise KernelError(
                    f"program entry {entry.name!r} disagrees with its computation's effect instances",
                    "qiec-program",
                )


def lower_qiec_ir(module: QiecModule) -> IRQiecCheckedModule:
    """Retain the complete checked module before target planning."""
    if any(isinstance(item, m._WeakenedComputation) for item in module.computations):
        m.validate_module(module)
    return IRQiecCheckedModule(module=module)


def _lower_target_ir(module: QiecModule) -> IRQiecModule:
    """Encode the selected renderer graph in the target node forms.

    Parameters
    ----------
    module : QiecModule
        The checked module a target renders.

    Returns
    -------
    IRQiecModule
        Its declarations and computations in the target node forms.

    Raises
    ------
    ValueError
        If the module is a checking program, which is checked and never
        run, so no target renders it.
    """
    if module.checking:
        raise ValueError(
            f"{module.module!r} is a checking program, which states abstract "
            "computations and is never run, so no target renders it"
        )
    if any(isinstance(item, m._WeakenedComputation) for item in module.computations):
        m.validate_module(module)
    # The target form of a case has a branch for each constructor.
    module = expanded_module(module)
    values = {
        name: _convert(getattr(module, name))
        for name in type(module).__field_specs__
        if name not in ("tag", "structures", "checking", "abstract", "erasure")
    }
    values["programs"] = tuple(
        _id(identity)
        for identity in sorted(
            m.program_computations(module), key=lambda identity: identity.digest
        )
    )
    lowered = _construct(IRQiecModule, values)
    assert isinstance(lowered, IRQiecModule)
    return lowered


def project_for_target(
    module: QiecModule,
    discharged: DischargedModule,
    target: str,
    *,
    capabilities: QiecTargetCapabilities | None = None,
) -> IRQiecModule:
    """Project a checked module as a target reads it.

    A target that renders no handlers gets a checked discharge, using
    bounded ordinary expansion in place of native pure applications.
    A handler-capable target uses the checked source by default. Pyro
    uses the checked tagged state projection for eligible abortable recursion.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    discharged : DischargedModule
        The module with its handlers discharged.
    target : str
        The target name.
    capabilities : QiecTargetCapabilities or None
        The target's feature set, else its registered one.

    Returns
    -------
    IRQiecModule
        The projection.

    Raises
    ------
    UnsupportedConstruct
        If the selected graph needs a native pure application with no target
        representation, a mask that evidence passing did not compile away
        on a target without handler frames, or an unsupported outcome
        operation.
    """
    supported = capabilities or capabilities_for_target(target)
    scoped = first_order_module(outcome_target_scope(module))
    refusals = outcome_capability_diagnostics(scoped, target)
    if refusals:
        raise UnsupportedConstruct(
            f"qvr-{target.removeprefix('qvr-')}", [item.kind for item in refusals]
        )
    if scoped is not module:
        discharged = discharge_module(scoped)
    selected = _target_discharge(scoped, discharged, target, supported)
    projected = _target_deduction_scope(scoped if selected is None else selected.module)
    _validate_target_dependencies(projected)
    unsupported = [
        *_pure_application_refusals(projected),
        *_tunnel_refusals(projected, supported),
    ]
    if unsupported:
        raise UnsupportedConstruct(f"qvr-{target.removeprefix('qvr-')}", unsupported)
    if selected is None:
        return _lower_target_ir(projected)
    return _lower_target_ir(projected).with_(
        obstacles=tuple(
            IRQiecObstacle(computation=item.computation, reason=item.reason)
            for item in selected.obstacles
        )
    )


def _pure_application_refusals(module: QiecModule) -> list[str]:
    """Name the owners of native pure applications in a target projection."""
    bodies = [(item.name, item.body) for item in module.computations]
    bodies.extend(
        (handler.name, item.body)
        for handler in module.handlers
        for item in (handler.return_clause, *handler.clauses)
        if item is not None and item.body is not None
    )
    return [
        f"qiec:capability:pure-application:{name}"
        for name, body in bodies
        if any(isinstance(term, tm.ApplyPure) for term in _subterms(body))
    ]


def _tunnel_refusals(
    module: QiecModule, capabilities: QiecTargetCapabilities
) -> list[str]:
    """Name the computations of a target projection that keep a mask it cannot render.

    A mask routes a request past the innermost handler of its instance.
    Evidence passing compiles a mask over a tail-resumptive handler away.
    A target whose runtime renders handler frames renders a remaining mask
    as a frame that skips one handler (the ``tunnel`` capability); a target
    without handler frames cannot.

    Parameters
    ----------
    module : QiecModule
        The projection.
    capabilities : QiecTargetCapabilities
        The target's feature set.

    Returns
    -------
    list[str]
        One ``qiec:capability:tunnel:<computation>`` kind per computation
        whose body keeps a mask.
    """
    if capabilities.supports("tunnel"):
        return []
    return [
        f"qiec:capability:tunnel:{item.name}"
        for item in module.computations
        if any(isinstance(term, tm.Mask) for term in _subterms(item.body))
    ]


def _target_discharge(
    module: QiecModule,
    discharged: DischargedModule,
    target: str,
    capabilities: QiecTargetCapabilities,
) -> DischargedModule | None:
    """Select the checked discharge rewrites actually rendered by a target."""
    if not capabilities.supports("handle"):
        return _bounded_pure_transition_projection(module, discharged)
    if target.removeprefix("qvr-") != "pyro" or not capabilities.supports("case"):
        return None
    abortable = {
        handler.id
        for handler in module.handlers
        if any(clause.grade is e.ResumptionGrade.ZERO for clause in handler.clauses)
    }
    owners = {
        computation.id
        for computation in module.computations
        if isinstance(computation.body, tm.Handle)
        and computation.body.handler in abortable
    }
    discharged = _bounded_pure_transition_projection(module, discharged, owners)
    rewrites = tuple(
        rewrite
        for rewrite in discharged.rewrites
        if rewrite.method == "recursive-state" and rewrite.computation in owners
    )
    if not rewrites:
        return None

    replacements = {rewrite.computation for rewrite in rewrites}
    companions = {identity for rewrite in rewrites for identity in rewrite.companions}
    staged = {
        item.id: item
        for item in discharged.module.computations
        if item.id in replacements or item.id in companions
    }
    families = {item.id for item in module.families}
    constructors = {item.id for item in module.constructors}
    selected = module.with_(
        computations=(
            *(staged.get(item.id, item) for item in module.computations),
            *(item for identity, item in staged.items() if identity in companions),
        ),
        families=(
            *module.families,
            *(item for item in discharged.module.families if item.id not in families),
        ),
        constructors=(
            *module.constructors,
            *(
                item
                for item in discharged.module.constructors
                if item.id not in constructors
            ),
        ),
    )
    return DischargedModule(module=selected, obstacles=(), rewrites=rewrites)


def _bounded_pure_transition_projection(
    module: QiecModule,
    discharged: DischargedModule,
    eligible: set[ids.ComputationId] | None = None,
) -> DischargedModule:
    """Use the ordinary bounded projection for a selected native pure rewrite."""
    companion_owners = {
        row.computation
        for row in discharged.rewrites
        if row.companions and (eligible is None or row.computation in eligible)
    }
    if any(
        item.id in companion_owners
        and any(isinstance(term, tm.ApplyPure) for term in _subterms(item.body))
        for item in discharged.module.computations
    ):
        return _discharge_module(module, share_pure_transitions=False)
    return discharged


def _is_deduction_origin(origin: SourceOrigin | IRQiecSourceOrigin) -> bool:
    """Whether an origin lies under a deduction's elaboration.

    Parameters
    ----------
    origin : SourceOrigin | IRQiecSourceOrigin
        The origin.

    Returns
    -------
    bool
        ``True`` when the structural path starts at ``deductions``.
    """
    path = origin.structural_path
    return bool(path) and path[0] == "deductions"


def _is_search_entry(name: str, origin: SourceOrigin | IRQiecSourceOrigin) -> bool:
    """Whether a computation is the search entry a deduction generates.

    Parameters
    ----------
    name : str
        The computation's name.
    origin : SourceOrigin | IRQiecSourceOrigin
        Its origin.

    Returns
    -------
    bool
        ``True`` when the origin lies under a deduction and the name is
        exactly that deduction's generated ``run`` member.
    """
    deduction = deduction_of(origin.structural_path)
    return deduction is not None and is_generated_by(name, deduction, "run")


type QiecFeature = Literal[
    "declarations",
    "return",
    "bind",
    "perform",
    "handle",
    "case",
    "if",
    "call",
    "recursion",
    "resume",
    "local-instance",
    "tunnel",
    "authored-handler",
    "arithmetic",
    "comparison",
    "strict-scalar-comparison",
    "structural-equality",
    "strict-scalar-division",
    "boolean",
    "string",
    "conversion",
    "math",
    "tuple",
    "tensor",
    "distribution",
    "native-family",
    "bijection",
    "plate",
    "log-density",
    "log-mass",
    "site",
    "gather",
    "segment-sum",
    "kernel-matrix",
    "affine-map",
    "table-map",
    "neural-attachment",
    "search",
    "deduction-outcomes",
    "deduction-linear-goal",
    "judgment-query",
    "text-relation-query",
    "string-graph-query",
    "deduction-rule-guard",
    "rule-log-weight",
    "bounded-index",
    "reduction",
    "projective-tree-partition",
    "dpp-log-prob",
    "symbolic-traverse",
    "loop",
    "directed-tree-log-partition",
    "rowwise",
    "tensor-kernel",
    "comprehension",
    "let",
    "special",
    "numerical-special",
    "complex",
    "activation",
    "weight",
    "probability",
    "evidence",
    "transport",
    "attachment",
    "structured-value",
    "effectful-row",
    "open-effect-row",
    "type-polymorphism",
    "index-polymorphism",
    "effect-polymorphism",
    "named-parameter",
    "non-scalar-result",
    "non-scalar-parameter",
    "zero-resumption",
    "affine-resumption",
    "linear-resumption",
    "unrestricted-resumption",
    "resumption-interval",
]
"""One QIEC construct a target may or may not preserve.

[`analyze_qiec_capabilities`][quivers.transpile.qiec_ir.analyze_qiec_capabilities]
names the features a module needs, and a
[`QiecTargetCapabilities`][quivers.transpile.qiec_ir.QiecTargetCapabilities]
names the ones a target has.
"""


class QiecTargetCapabilities(dx.Model):
    """Feature set one target can preserve without semantic erasure.

    Parameters
    ----------
    features
        The features the target preserves.
    """

    features: frozenset[QiecFeature] = frozenset({"declarations"})

    def supports(self, feature: QiecFeature) -> bool:
        """Whether the target preserves one feature.

        Parameters
        ----------
        feature
            The feature asked about.

        Returns
        -------
        bool
            ``True`` when ``feature`` is in the set.
        """
        return feature in self.features


class QiecCapabilityDiagnostic(dx.Model):
    """One precise target mismatch discovered before renderer dispatch.

    Parameters
    ----------
    code
        The diagnostic code; always ``"qiec-capability"``.
    target
        The target that lacks the feature.
    feature
        The feature the target lacks.
    computation
        The computation that needs the feature, or ``None`` for the module.
    origin
        Where the computation was declared, when known.
    detail
        Why the target cannot preserve the feature, phrased to follow the
        target's name, as in ``"has no semantics-preserving lowering"``.
    obstacle
        For a computation whose handlers the target would need discharged,
        why they are not, as a clause to follow "the computation"; empty
        otherwise.
    """

    code: Literal["qiec-capability"] = "qiec-capability"
    target: str
    feature: QiecFeature
    computation: str | None = None
    origin: IRQiecSourceOrigin | None = None
    detail: str
    obstacle: str = ""

    @property
    def kind(self) -> str:
        """The refusal identifier.

        ``qiec:capability:<feature>:<subject>``, with the obstacle after a
        colon and a space when there is one.
        """
        subject = self.computation or "module"
        kind = f"qiec:capability:{self.feature}:{subject}"
        return f"{kind}: {subject} {self.obstacle}" if self.obstacle else kind

    @property
    def message(self) -> str:
        """The diagnostic as one user-facing sentence."""
        subject = (
            f"QIEC computation `{self.computation}`"
            if self.computation is not None
            else "the QIEC module"
        )
        message = (
            f"{subject} requires `{self.feature}`, but {self.target} {self.detail}"
        )
        if not self.obstacle:
            return message
        return f"{message}; its handlers cannot be discharged: it {self.obstacle}"


_DECLARATION_ONLY = QiecTargetCapabilities()
_GENERIC_RUNTIME = QiecTargetCapabilities(
    features=frozenset(
        {
            "declarations",
            "return",
            "bind",
            "perform",
            "handle",
            "case",
            "if",
            "call",
            "recursion",
            "resume",
            "local-instance",
            "tunnel",
            "authored-handler",
            "arithmetic",
            "comparison",
            "boolean",
            "string",
            "conversion",
            "math",
            "tuple",
            "tensor",
            "distribution",
            "log-density",
            "log-mass",
            "site",
            "special",
            "activation",
            "weight",
            "probability",
            "gather",
            "segment-sum",
            "reduction",
            "rowwise",
            "comprehension",
            "loop",
            "let",
            "evidence",
            "transport",
            "attachment",
            "structured-value",
            "effectful-row",
            "open-effect-row",
            "type-polymorphism",
            "index-polymorphism",
            "effect-polymorphism",
            "named-parameter",
            "non-scalar-result",
            "non-scalar-parameter",
            "zero-resumption",
            "affine-resumption",
            "linear-resumption",
            "unrestricted-resumption",
        }
    )
)
_PYRO_RUNTIME = _GENERIC_RUNTIME.with_(
    features=_GENERIC_RUNTIME.features
    | {"strict-scalar-comparison", "strict-scalar-division", "complex"}
)
_COMPLEX_RUNTIME = _GENERIC_RUNTIME.with_(
    features=_GENERIC_RUNTIME.features | {"complex"}
)
_STAN_STATIC = QiecTargetCapabilities(
    features=frozenset(
        {
            "declarations",
            "return",
            "bind",
            "named-parameter",
            "arithmetic",
            "comparison",
            "boolean",
            "conversion",
            "math",
            "special",
            "numerical-special",
            "activation",
            "if",
            "call",
            "recursion",
            "let",
            "loop",
            "complex",
        }
    )
)
_GRAPH_STATIC = QiecTargetCapabilities(
    features=frozenset({"declarations", "return", "bind"})
)


def capabilities_for_target(target: str) -> QiecTargetCapabilities:
    """Return the registered QIEC capability set for ``target``.

    The eight host-language backends lower the shared core through the
    QIEC runtime ABI. Pyro additionally supports partial scalar comparison
    and division. Pyro, NumPyro, Stan, Turing and Gen, whose hosts have
    complex types, support complex numbers.
    Stan admits closed, monomorphic, effect-free scalar
    computations as user-defined functions: binds, shared value bindings,
    scalar primitives, conditionals, calls, and recursion. BUGS and JAGS admit only
    ``return``/``bind`` computations, which they inline. Unknown targets
    safely retain declaration metadata only.

    Parameters
    ----------
    target
        The target name, with or without the ``qvr-`` prefix.

    Returns
    -------
    QiecTargetCapabilities
        The features the target preserves.
    """
    normalized = target.removeprefix("qvr-").lower()
    if normalized == "pyro":
        return _PYRO_RUNTIME
    if normalized in {"numpyro", "turing", "gen"}:
        return _COMPLEX_RUNTIME
    if normalized in {
        "pymc",
        "edward2",
        "webppl",
        "church",
    }:
        return _GENERIC_RUNTIME
    if normalized == "stan":
        return _STAN_STATIC
    if normalized in {"bugs", "jags"}:
        return _GRAPH_STATIC
    return _DECLARATION_ONLY


def _required_features(computation: IRQiecNamedComputation) -> set[QiecFeature]:
    """The features a computation's signature and body need a target to have.

    Parameters
    ----------
    computation
        The named computation to inspect.

    Returns
    -------
    set[QiecFeature]
        Every feature the signature or body uses. Recursion is a property
        of the call graph rather than of one body, so it is added by
        :func:`analyze_qiec_capabilities`, which sees the whole module.
    """
    required: set[QiecFeature] = {"return"}
    if computation.parameters:
        required.add("named-parameter")
    if computation.type.effects.entries:
        required.add("effectful-row")
    if computation.type.effects.tail is not None:
        required.add("open-effect-row")
    for binder in computation.telescope:
        if isinstance(binder, IRQiecTypeBinder):
            required.add("type-polymorphism")
        elif isinstance(binder, IRQiecIndexBinder):
            required.add("index-polymorphism")
        else:
            required.add("effect-polymorphism")
    if not _is_scalar_type(computation.type.result):
        required.add("non-scalar-result")
    if any(not _is_scalar_type(parameter.type) for parameter in computation.parameters):
        required.add("non-scalar-parameter")
    required.update(_body_features(computation.body))
    return required


def _body_features(node: IRQiecComputation) -> set[QiecFeature]:
    """The features one computation body needs a target to have.

    Parameters
    ----------
    node
        The body to walk.

    Returns
    -------
    set[QiecFeature]
        Every feature a term in the body uses.
    """
    required: set[QiecFeature] = set()

    def value(item: IRQiecValue) -> None:
        if isinstance(item, IRQiecLiteralValue) and isinstance(
            item.value, IRQiecTupleLiteral
        ):
            required.add("structured-value")
        elif isinstance(item, IRQiecEvidenceValue):
            required.add("evidence")
        elif isinstance(item, IRQiecTransportValue):
            required.update(("evidence", "transport"))
            value(item.value)
        elif isinstance(item, IRQiecAttachmentRef):
            required.add("attachment")
        elif isinstance(item, IRQiecConstructorValue):
            required.add("structured-value")
            for field in item.fields:
                value(field)
        elif isinstance(item, IRQiecPrimitiveApplication):
            required.add(_primitive_feature(item.name))
            for argument in item.arguments:
                value(argument)
        elif isinstance(item, IRQiecTupleValue):
            required.add("tuple")
            for component in item.items:
                value(component)
        elif isinstance(item, IRQiecProjection):
            required.add("tuple")
            value(item.value)
        elif isinstance(item, IRQiecTensorValue):
            required.add("tensor")
            for entry in item.items:
                value(entry)
        elif isinstance(item, IRQiecDistributionValue):
            required.add("distribution")
            if item.name not in FAMILIES:
                required.add("native-family")
            if item.plate.batch or item.plate.event:
                required.add("plate")
            for argument in item.arguments:
                value(argument.value)
        elif isinstance(item, IRQiecBijectorValue):
            required.add("bijection")
            for argument in item.arguments:
                value(argument.value)
        elif isinstance(item, IRQiecConditionalValue):
            required.add("if")
            value(item.condition)
            value(item.then)
            value(item.otherwise)
        elif isinstance(item, IRQiecLogMass):
            required.add("log-mass")
            if item.batch:
                required.add("plate")
            value(item.sampleable)
        elif isinstance(item, IRQiecLogDensity):
            required.add("log-density")
            if item.batch:
                required.add("plate")
            value(item.sampleable)
            value(item.value)
        elif isinstance(item, IRQiecSiteValue):
            required.add("site")
        elif isinstance(item, IRQiecGather):
            required.add("gather")
            value(item.value)
            value(item.index)
        elif isinstance(item, IRQiecWeightSum):
            required.add("log-density")
            value(item.value)
        elif isinstance(item, IRQiecSegmentSum):
            required.add("segment-sum")
            value(item.value)
            value(item.index)
        elif isinstance(item, IRQiecKernelMatrix):
            required.add("kernel-matrix")
            value(item.inputs)
            value(item.length_scale)
            value(item.amplitude)
        elif isinstance(item, IRQiecAffineMap):
            required.add("affine-map")
            value(item.weight)
            value(item.bias)
            for source in item.sources:
                value(source)
        elif isinstance(item, IRQiecTableMap):
            required.add("table-map")
            value(item.table)
            value(item.index)
        elif isinstance(item, IRQiecReduction):
            required.add(
                "projective-tree-partition"
                if item.operator == "projective_tree_partition"
                else "reduction"
            )
            value(item.value)
        elif isinstance(item, IRQiecRowwise):
            required.add("rowwise")
            value(item.value)
        elif isinstance(item, IRQiecTensorKernel):
            required.add("tensor-kernel")
            for argument in item.arguments:
                value(argument)
        elif isinstance(item, IRQiecComprehension):
            required.add("comprehension")
            value(item.body)
        elif isinstance(item, IRQiecIndexFold):
            required.add("loop")
            if item.collect:
                required.add("tensor")
            if not _is_scalar_type(item.state.type):
                required.add("non-scalar-parameter")
            value(item.initial)
            value(item.body)
        elif isinstance(item, IRQiecLetValue):
            required.add("let")
            for binding in item.bindings:
                if not _is_scalar_type(binding.binder.type):
                    required.add("non-scalar-parameter")
                value(binding.value)
            value(item.body)

    def visit(item: IRQiecComputation) -> None:
        if isinstance(item, IRQiecReturn):
            value(item.value)
        elif isinstance(item, IRQiecBind):
            required.add("bind")
            for step in item.steps:
                if not _is_scalar_type(step.binder.type):
                    required.add("non-scalar-parameter")
                visit(step.first)
            visit(item.then)
        elif isinstance(item, IRQiecPerform):
            required.add("perform")
            if item.request.effect.name == "Compute":
                required.add("neural-attachment")
            for argument in item.request.arguments:
                value(argument)
        elif isinstance(item, IRQiecHandle):
            required.add("handle")
            for argument in item.arguments:
                value(argument)
            visit(item.computation)
        elif isinstance(item, IRQiecCase):
            required.add("case")
            value(item.scrutinee)
            for branch in item.branches:
                visit(branch.body)
        elif isinstance(item, IRQiecIf):
            required.add("if")
            value(item.condition)
            visit(item.then)
            visit(item.otherwise)
        elif isinstance(item, IRQiecCall):
            required.add("call")
            for argument in item.arguments:
                value(argument)
        elif isinstance(item, IRQiecResume):
            required.add("resume")
            value(item.value)
            for argument in item.arguments:
                value(argument)
        elif isinstance(item, IRQiecNewInstance):
            required.add("local-instance")
            visit(item.body)
        elif isinstance(item, IRQiecMask):
            required.add("tunnel")
            visit(item.body)
        elif isinstance(item, IRQiecLoop):
            required.add("loop")
            if item.collect:
                required.add("tensor")
            if not _is_scalar_type(item.state.type):
                required.add("non-scalar-parameter")
            value(item.initial)
            visit(item.body)

    visit(node)
    return required


def complex_computation(computation: IRQiecNamedComputation) -> bool:
    """Whether a computation applies a complex primitive.

    Parameters
    ----------
    computation
        The named computation.

    Returns
    -------
    bool
        True when its body needs the ``complex`` capability, so a static
        target defines the complex helpers beside it.
    """
    return "complex" in _required_features(computation)


def _primitive_feature(name: str) -> QiecFeature:
    """The capability feature a primitive's registry tag names.

    Parameters
    ----------
    name
        The primitive's nominal name.

    Returns
    -------
    QiecFeature
        The registry's capability for the primitive. An unknown name is
        reported as ``arithmetic`` here only so the analysis can name the
        computation; the kernel has already rejected the module if the
        name is not in the registry.
    """
    signature = PRIMITIVES.get(name)
    return cast(QiecFeature, signature.capability if signature else "arithmetic")


def _ir_term_dependencies(node: IRQiecComputation) -> tuple[set[str], set[str]]:
    """Find calls and handler installations in a renderer body."""
    callees: set[str] = set()
    handlers: set[str] = set()
    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, IRQiecCall):
            callees.add(item.callee.text)
        elif isinstance(item, IRQiecHandle):
            handlers.add(item.handler.text)
            pending.append(item.computation)
        elif isinstance(item, IRQiecBind):
            pending.extend(step.first for step in item.steps)
            pending.append(item.then)
        elif isinstance(item, IRQiecCase):
            pending.extend(branch.body for branch in item.branches)
        elif isinstance(item, IRQiecIf):
            pending.extend((item.then, item.otherwise))
        elif isinstance(item, IRQiecNewInstance | IRQiecMask | IRQiecLoop):
            pending.append(item.body)
    return callees, handlers


def _ir_dependencies(module: IRQiecModule) -> dict[str, set[str]]:
    """Build the renderer graph, including callbacks from handler clauses."""
    graph = {
        item.id.text: set.union(*_ir_term_dependencies(item.body))
        for item in module.computations
    }
    for handler in module.handlers:
        graph[handler.id.text] = {
            identity
            for clause in (*handler.clauses, handler.return_clause)
            if clause is not None and clause.body is not None
            for group in _ir_term_dependencies(clause.body)
            for identity in group
        }
    return graph


def _recursive_computations(graph: dict[str, set[str]]) -> frozenset[str]:
    """The computations on a cycle of the module's call graph.

    Parameters
    ----------
    graph
        The named computation and handler dependency graph.

    Returns
    -------
    frozenset[str]
        The identity of every computation that can reach itself through
        calls, directly or through other computations. Tarjan's algorithm
        finds the strongly connected components; a component is recursive
        when it has more than one member or its single member calls itself.
    """
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    recursive: set[str] = set()
    counter = 0

    def strongconnect(root: str) -> None:
        nonlocal counter
        # An explicit work list rather than recursion, so a long call chain
        # is bounded by memory rather than by the host's call depth.
        work: list[tuple[str, list[str]]] = [(root, sorted(graph.get(root, ())))]
        index[root] = lowlink[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, pending = work[-1]
            if pending:
                successor = pending.pop(0)
                if successor not in graph:
                    continue
                if successor not in index:
                    index[successor] = lowlink[successor] = counter
                    counter += 1
                    stack.append(successor)
                    on_stack.add(successor)
                    work.append((successor, sorted(graph[successor])))
                elif successor in on_stack:
                    lowlink[node] = min(lowlink[node], index[successor])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    recursive.update(component)

    for name in graph:
        if name not in index:
            strongconnect(name)
    return frozenset(recursive)


def _is_scalar_type(type_: IRQiecStatic) -> bool:
    """Whether the static PPL subset can bind ``type_`` as one scalar."""
    return (
        isinstance(type_, IRQiecTypeApplication)
        and not type_.arguments
        and type_.constructor.name in {"Bool", "Int", "Real"}
    )


def analyze_qiec_capabilities(
    module_or_ir: QiecModule | IRQiecCheckedModule | IRQiecModule | None,
    target: str,
    *,
    capabilities: QiecTargetCapabilities | None = None,
) -> tuple[QiecCapabilityDiagnostic, ...]:
    """Report every QIEC feature ``target`` cannot preserve.

    Parameters
    ----------
    module_or_ir
        The checked module or its IR projection; ``None`` reports nothing.
    target
        The target name.
    capabilities
        The feature set to check against, else the target's registered
        one.

    Returns
    -------
    tuple[QiecCapabilityDiagnostic, ...]
        One diagnostic per feature a computation or handler needs that
        the target lacks. Program computations and their marginal
        helpers are excluded: a renderer emits them from the program's
        target plan rather than through the host runtime.
    """
    if module_or_ir is None:
        return ()
    if isinstance(module_or_ir, IRQiecCheckedModule):
        module_or_ir = module_or_ir.module
    if isinstance(module_or_ir, QiecModule):
        module_or_ir = first_order_module(outcome_target_scope(module_or_ir))
        if native := host_runtime_capability_diagnostics(
            module_or_ir, target, capabilities=capabilities
        ):
            return native
    module = (
        module_or_ir
        if isinstance(module_or_ir, IRQiecModule)
        else project_for_target(
            module_or_ir,
            discharge_module(module_or_ir),
            target,
            capabilities=capabilities,
        )
    )
    obstacles = {item.computation: item.reason for item in module.obstacles}
    supported = capabilities or capabilities_for_target(target)
    diagnostics: list[QiecCapabilityDiagnostic] = list(
        host_runtime_capability_diagnostics(
            module,
            target,
            capabilities=supported,
        )
    )
    if not supported.supports("declarations") and (
        module.index_sorts or module.families or module.effects or module.handlers
    ):
        diagnostics.append(
            QiecCapabilityDiagnostic(
                target=target,
                feature="declarations",
                detail="cannot preserve its typed declarations",
            )
        )
    grade_features = {
        "0": "zero-resumption",
        "aff": "affine-resumption",
        "1": "linear-resumption",
        "omega": "unrestricted-resumption",
    }
    graph = _ir_dependencies(module)
    recursive = _recursive_computations(graph)
    # A program's computation and its marginal helpers are rendered from
    # the target plan the renderer builds for the program, and a program
    # another program draws from is planned in place, so the host
    # runtime is never asked to carry them.
    programs = module.program_computations()
    for computation in module.computations:
        if _is_search_entry(
            computation.name, computation.origin
        ) or _is_structural_origin(computation.origin):
            # These generated entrances have dedicated source diagnostics.
            continue
        if computation.id.text in programs:
            continue
        required = _required_features(computation)
        if computation.id.text in recursive:
            required.add("recursion")
        handler_ids = _dependency_closure(graph, {computation.id.text})
        for handler in module.handlers:
            if handler.id.text not in handler_ids:
                continue
            required.update(
                cast(QiecFeature, grade_features[clause.grade])
                for clause in handler.clauses
            )
            if handler.implementation == "authored":
                required.add("authored-handler")
                for clause in handler.clauses:
                    if clause.body is not None:
                        required.update(_body_features(clause.body))
                if handler.return_clause is not None:
                    required.update(_body_features(handler.return_clause.body))
        for feature in sorted(required):
            if supported.supports(feature):
                continue
            diagnostics.append(
                QiecCapabilityDiagnostic(
                    target=target,
                    feature=feature,
                    computation=computation.name,
                    origin=computation.origin,
                    detail="has no semantics-preserving lowering for that feature",
                    obstacle=(
                        obstacles.get(computation.name, "")
                        if feature == "handle"
                        else ""
                    ),
                )
            )
    return tuple(diagnostics)


def _is_structural_origin(origin: SourceOrigin | IRQiecSourceOrigin) -> bool:
    """Whether an origin belongs to a structural neural declaration."""

    path = origin.structural_path
    return bool(path) and path[0] == "structural"


def _dependency_closure[T](graph: dict[T, set[T]], roots: set[T]) -> frozenset[T]:
    """Close a set of declarations over calls and installed handlers."""
    found: set[T] = set()
    pending = list(roots)
    while pending:
        identity = pending.pop()
        if identity in found:
            continue
        found.add(identity)
        pending.extend(graph.get(identity, ()))
    return frozenset(found)


def _core_dependencies(module: QiecModule) -> dict[StableId, set[StableId]]:
    """Build the checked computation graph, including handler callbacks."""

    def references(body: tm.Computation) -> set[StableId]:
        return {*m.called_computations(body), *m.installed_handlers(body)}

    graph: dict[StableId, set[StableId]] = {
        item.id: references(item.body) for item in module.computations
    }
    for handler in module.handlers:
        dependencies = {
            identity
            for clause in (*handler.clauses, handler.return_clause)
            if clause is not None and clause.body is not None
            for identity in references(clause.body)
        }
        foreign = handler.foreign
        if isinstance(foreign, fo.DeductionProofs):
            foreign = foreign.chart
        if isinstance(
            foreign, fo.DeductionOutcomes | fo.DeductionWitness
        ) and isinstance(foreign.presentation, RulePresentation):
            dependencies.update(guard.id for guard in foreign.presentation.conditions)
        graph[handler.id] = dependencies
    return graph


def _declared_member_ids(module: QiecModule) -> set[StableId]:
    """The computations named by nominal distribution and bijector declarations."""
    return {
        member.computation
        for declaration in (*module.declared_families, *module.declared_bijectors)
        for member in declaration.members
    }


def _validate_target_dependencies(module: QiecModule) -> None:
    """Check that every reference in the renderer's graph resolves."""
    graph = _core_dependencies(module)
    names: dict[StableId, str] = {
        item.id: item.name for item in (*module.computations, *module.handlers)
    }
    for owner, dependencies in graph.items():
        if missing := dependencies - graph.keys():
            missing_text = ", ".join(sorted(str(item) for item in missing))
            raise KernelError(
                f"target computation {names[owner]!r} has unresolved dependencies {missing_text}",
                "qiec-unbound",
            )
    _validate_entry_wiring(module, signatures=False)
    if not _declared_member_ids(module) <= graph.keys():
        raise KernelError(
            "a target distribution or bijector has an undeclared member",
            "qiec-declared-law",
        )


@overload
def _runtime_roots(
    module: QiecModule, selected: str | None = None
) -> set[StableId]: ...


@overload
def _runtime_roots(module: IRQiecModule, selected: str | None = None) -> set[str]: ...


def _runtime_roots(
    module: QiecModule | IRQiecModule, selected: str | None = None
) -> set[StableId] | set[str]:
    """Find the computations the selected program and renderer can enter."""
    structural = {
        item.id for item in module.computations if _is_structural_origin(item.origin)
    }
    ordinary = {
        item.id
        for item in module.computations
        if not _is_deduction_origin(item.origin)
        and not _is_structural_origin(item.origin)
        and item.origin.structural_path[:1] != ("programs",)
    }
    entries = {
        item.computation
        for item in module.entries
        if selected is None or item.name == selected
    }
    if not module.entries:
        structural_losses = {
            item.id
            for item in module.computations
            if item.origin.structural_path[:2] == ("structural", "loss")
        }
        structural = structural_losses or structural
        entries.update(
            item.id
            for item in module.computations
            if _is_search_entry(item.name, item.origin)
        )
    roots = ordinary | entries | structural
    if isinstance(module, IRQiecModule):
        return {cast(IRQiecId, item).text for item in roots}
    return {cast(StableId, item) for item in roots} | _declared_member_ids(module)


def _host_runtime_root_ids(module: IRQiecModule) -> frozenset[str]:
    """The renderer's execution graph from the selected entries."""
    roots = _runtime_roots(module)
    reachable = _dependency_closure(_ir_dependencies(module), roots)
    return reachable - {
        item.id.text
        for item in module.computations
        if _is_structural_origin(item.origin) and item.id.text not in roots
    }


def _core_host_runtime_root_ids(module: QiecModule) -> frozenset[StableId]:
    """The checked execution graph from the selected entries."""
    roots = _runtime_roots(module)
    reachable = _dependency_closure(_core_dependencies(module), roots)
    return reachable - {
        item.id
        for item in module.computations
        if _is_structural_origin(item.origin) and item.id not in roots
    }


def _target_deduction_scope(module: QiecModule) -> QiecModule:
    """Omit unused deduction helpers while preserving every kept edge."""
    if not any(_is_deduction_origin(item.origin) for item in module.computations):
        return module
    roots = {
        *m.program_computations(module),
        *_declared_member_ids(module),
        *(item.id for item in module.handlers),
        *(
            item.id
            for item in module.computations
            if not _is_deduction_origin(item.origin)
            or not module.entries
            and _is_search_entry(item.name, item.origin)
        ),
    }
    retained = _dependency_closure(_core_dependencies(module), roots)
    computations = tuple(item for item in module.computations if item.id in retained)
    if len(computations) == len(module.computations):
        return module
    return module.with_(
        computations=computations, abstract=module.abstract_among(computations)
    )


_OUTCOME_SEMANTICS = (
    fo.DeductionOutcomes
    | fo.DeductionOutcomeGrouping
    | fo.DeductionOutcomeLaw
    | fo.DeductionProofs
    | fo.DeductionBooleanOutcomes
)


def _outcome_dependents(
    module: QiecModule,
    semantics: type | UnionType | None,
    computations: tuple[StableId, ...] = (),
) -> frozenset[StableId]:
    """Find computations and handlers depending on a native deduction path."""
    pending: list[StableId] = [
        handler.id
        for handler in module.handlers
        if semantics is not None and isinstance(handler.foreign, semantics)
    ]
    pending.extend(computations)
    if not pending:
        return frozenset()
    dependents: dict[StableId, set[StableId]] = defaultdict(set)
    for owner, dependencies in _core_dependencies(module).items():
        for dependency in dependencies:
            dependents[dependency].add(owner)
    found = set(pending)
    while pending:
        for dependent in dependents[pending.pop()] - found:
            found.add(dependent)
            pending.append(dependent)
    return frozenset(found)


def _contains_rule_weight_guard(body: tm.Computation) -> bool:
    """Whether a generated deduction path checks a computed application weight."""
    visited: set[int] = set()
    pending: list[object] = [body]
    while pending:
        node = pending.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, tm.PrimitiveApplication) and (
            node.name == "require_rule_log_weight"
        ):
            return True
        pending.extend(m._children(node))
    return False


def _guarded_deduction_bodies(module: QiecModule) -> dict[StableId, set[str]]:
    """Group guard names by the generated computation calling them."""
    guarded: dict[StableId, set[str]] = defaultdict(set)
    names = {item.id: item.name for item in module.computations}
    for computation in module.computations:
        if not _is_deduction_origin(computation.origin):
            continue
        pending: list[object] = [computation.body]
        visited: set[int] = set()
        while pending:
            node = pending.pop()
            if id(node) in visited:
                continue
            visited.add(id(node))
            if (
                isinstance(node, tm.Call | tm.ApplyPure)
                and node.origin.role == "deduction-rule-guard"
            ):
                guarded[computation.id].add(
                    node.name if isinstance(node, tm.Call) else names[node.callee]
                )
            pending.extend(m._children(node))
    return guarded


def _native_term_bodies(
    module: QiecModule, matches: Callable[[object], bool]
) -> tuple[StableId, ...]:
    """Find a native term in bodies without following named dependencies."""

    def contains(body: tm.Computation) -> bool:
        """Inspect the checked term without following its named dependencies."""
        pending: list[object] = [body]
        visited: set[int] = set()
        while pending:
            node = pending.pop()
            if id(node) in visited:
                continue
            visited.add(id(node))
            if matches(node):
                return True
            pending.extend(m._children(node))
        return False

    return (
        *(item.id for item in module.computations if contains(item.body)),
        *(
            handler.id
            for handler in module.handlers
            if any(
                clause.body is not None and contains(clause.body)
                for clause in handler.clauses
            )
            or handler.return_clause is not None
            and contains(handler.return_clause.body)
        ),
    )


def _projective_partition_bodies(module: QiecModule) -> tuple[StableId, ...]:
    """Find native projective reductions in computations and handlers."""
    return _native_term_bodies(
        module,
        lambda node: (
            isinstance(node, tm.Reduction)
            and node.operator == "projective_tree_partition"
        ),
    )


def _directed_tree_bodies(module: QiecModule) -> tuple[StableId, ...]:
    """Find native directed-tree log partitions in computations and handlers."""
    return _native_term_bodies(
        module, lambda node: isinstance(node, tm.DirectedTreeLogPartition)
    )


def _dpp_bodies(module: QiecModule) -> tuple[StableId, ...]:
    """Find checked finite inventory likelihoods in computations and handlers."""
    return _native_term_bodies(module, lambda node: isinstance(node, tm.DppLogProb))


def _traverse_bodies(module: QiecModule) -> tuple[StableId, ...]:
    """Find traversals over a symbolic extent in computations and handlers."""
    return _native_term_bodies(module, lambda node: isinstance(node, tm.Traverse))


def _interval_handlers(module: QiecModule) -> tuple[StableId, ...]:
    """Find the nominal native interval handlers in a checked module."""
    return tuple(
        handler.id for handler in module.handlers if e._has_resumption_interval(handler)
    )


def _omit_target_declarations(
    module: QiecModule, affected: frozenset[StableId]
) -> QiecModule:
    """Omit declarations outside the selected target scope."""
    computations = tuple(
        computation
        for computation in module.computations
        if computation.id not in affected
    )
    return module.with_(
        entries=tuple(
            entry for entry in module.entries if entry.computation not in affected
        ),
        computations=computations,
        abstract=module.abstract_among(computations),
        handlers=tuple(
            handler for handler in module.handlers if handler.id not in affected
        ),
    )


def _selected_program_scope(module: QiecModule, selected: str | None) -> QiecModule:
    """Retain the selected program and helper paths the renderer can enter."""
    if selected is None or len(module.entries) < 2:
        return module
    roots = _runtime_roots(module, selected)
    roots.update(handler.id for handler in module.handlers)
    reachable = _dependency_closure(_core_dependencies(module), roots)
    other_programs = m.program_computations(module) - reachable
    if not other_programs:
        return module
    return _omit_target_declarations(module, other_programs)


def _native_scope_roots(
    module: QiecModule, selected: str | None = None
) -> set[StableId]:
    """Find the native boundaries a selected target program must preserve."""
    if not module.entries:
        return _runtime_roots(module)
    return {
        *_declared_member_ids(module),
        *(
            entry.computation
            for entry in module.entries
            if selected is None or entry.name == selected
        ),
    }


def outcome_target_scope(module: QiecModule, selected: str | None = None) -> QiecModule:
    """Select one program for rendering and omit its unreachable native operations."""
    module = _selected_program_scope(module, selected)
    roots = _native_scope_roots(module, selected)
    intervals = _outcome_dependents(module, None, _interval_handlers(module))
    if intervals and roots.isdisjoint(intervals):
        module = _omit_target_declarations(module, intervals)
    computed_weights: tuple[StableId, ...] = (
        tuple(
            computation.id
            for computation in module.computations
            if _is_deduction_origin(computation.origin)
            and _contains_rule_weight_guard(computation.body)
        )
        if selected is not None
        else ()
    )
    affected = _outcome_dependents(
        module,
        _OUTCOME_SEMANTICS
        | fo.DeductionLinearGoal
        | fo.DeductionBooleanChart
        | fo.DeductionWitness
        | fo.DeductionQuotient
        | fo.TextRelationQuery
        | fo.JudgmentQuery
        | fo.TapeSymbols
        | fo.StringGraphQuery
        | fo.StringGraphBeliefQuery,
        (
            *computed_weights,
            *_guarded_deduction_bodies(module),
            *_projective_partition_bodies(module),
            *_dpp_bodies(module),
            *_directed_tree_bodies(module),
        ),
    )
    if not affected or not roots.isdisjoint(affected):
        return module
    return _omit_target_declarations(module, affected)


def outcome_capability_diagnostics(
    module: QiecModule, target: str
) -> tuple[QiecCapabilityDiagnostic, ...]:
    """Locate target entrances that reach native-only features."""

    def origin(
        computation: m.NamedComputation,
        affected: frozenset[StableId],
        feature: QiecFeature,
    ) -> SourceOrigin:
        """Find the first source call that leads to this native query."""
        pending: list[object] = [computation.body]
        visited: set[int] = set()
        while pending:
            node = pending.pop()
            if id(node) in visited:
                continue
            visited.add(id(node))
            if isinstance(node, tm.Call | tm.ApplyPure) and node.callee in affected:
                return node.origin
            if (
                feature == "resumption-interval"
                and isinstance(node, tm.Handle)
                and node.handler in affected
                and isinstance(node.computation, tm.Bind)
                and isinstance(node.computation.first, tm.Perform)
            ):
                return node.computation.first.request.origin.origin
            if feature == "directed-tree-log-partition" and isinstance(
                node, tm.DirectedTreeLogPartition
            ):
                return node.origin
            if feature == "dpp-log-prob" and isinstance(node, tm.DppLogProb):
                return node.origin
            pending.extend(reversed(m._children(node)))
        return computation.origin

    entries = _native_scope_roots(module)
    guards = _guarded_deduction_bodies(module)
    graph = _core_dependencies(module) if guards else {}

    def guard_detail(root: StableId, detail: str) -> str:
        reachable = _dependency_closure(graph, {root})
        names = sorted({name for body in reachable for name in guards.get(body, ())})
        return detail + " " + ", ".join(repr(name) for name in names)

    queries: tuple[tuple[frozenset[StableId], QiecFeature, str], ...] = (
        (
            _outcome_dependents(module, _OUTCOME_SEMANTICS),
            "deduction-outcomes",
            "has no checked runtime for packed deduction outcomes",
        ),
        (
            _outcome_dependents(module, fo.DeductionLinearGoal),
            "deduction-linear-goal",
            "has no checked runtime for certified linear deduction goals",
        ),
        (
            _outcome_dependents(module, fo.JudgmentQuery),
            "judgment-query",
            "has no checked runtime for structural judgment inference or checking",
        ),
        (
            _outcome_dependents(module, fo.TextRelationQuery | fo.TapeSymbols),
            "text-relation-query",
            "has no checked runtime for sparse text relations",
        ),
        (
            _outcome_dependents(
                module, fo.StringGraphQuery | fo.StringGraphBeliefQuery
            ),
            "string-graph-query",
            "has no checked runtime for string graph queries",
        ),
        (
            _outcome_dependents(module, fo.DeductionWitness),
            "deduction-outcomes",
            "has no checked runtime for finite deduction certificates",
        ),
        (
            _outcome_dependents(module, fo.DeductionBooleanChart),
            "deduction-outcomes",
            "has no checked runtime for indexed Boolean charts",
        ),
        (
            _outcome_dependents(module, fo.DeductionQuotient),
            "deduction-outcomes",
            "has no checked runtime for deductions taken modulo structural laws",
        ),
        (
            _outcome_dependents(module, None, tuple(guards)),
            "deduction-rule-guard",
            "has no checked runtime for deduction rule guards",
        ),
        (
            _outcome_dependents(module, None, _projective_partition_bodies(module)),
            "projective-tree-partition",
            "has no checked runtime for projective tree partitions",
        ),
        (
            _outcome_dependents(module, None, _dpp_bodies(module)),
            "dpp-log-prob",
            "has no checked runtime for finite DPP inventory likelihoods",
        ),
        (
            _outcome_dependents(module, None, _traverse_bodies(module)),
            "symbolic-traverse",
            "has no checked runtime for a traversal over a data-sized extent",
        ),
        (
            _outcome_dependents(module, None, _directed_tree_bodies(module)),
            "directed-tree-log-partition",
            "has no checked runtime for directed tree log partitions",
        ),
        (
            _outcome_dependents(module, None, _interval_handlers(module)),
            "resumption-interval",
            "has no checked runtime for finite resumption intervals",
        ),
    )
    diagnostics: list[QiecCapabilityDiagnostic] = []
    for affected, feature, detail in queries:
        roots = entries & affected
        diagnostics.extend(
            QiecCapabilityDiagnostic(
                target=target,
                feature=feature,
                computation=computation.name,
                origin=cast(
                    IRQiecSourceOrigin, _convert(origin(computation, affected, feature))
                ),
                detail=guard_detail(computation.id, detail)
                if feature == "deduction-rule-guard"
                else detail,
            )
            for computation in module.computations
            if computation.id in roots
        )
    return tuple(diagnostics)


def host_runtime_capability_diagnostics(
    module_or_ir: QiecModule | IRQiecCheckedModule | IRQiecModule,
    target: str,
    *,
    capabilities: QiecTargetCapabilities | None = None,
) -> tuple[QiecCapabilityDiagnostic, ...]:
    """Report unavailable search, tensor, and neural runtime boundaries.

    This is the shared entry-root policy used by transpilation, the CLI, the
    REPL, the TUI, and the language server. Keeping it beside the general
    capability analyzer prevents those surfaces from diagnosing different
    generated helpers for the same source declaration.

    Parameters
    ----------
    module_or_ir
        The checked module or its IR projection.
    target
        The target name.
    capabilities
        The feature set to check against, else the target's registered
        one.

    Returns
    -------
    tuple[QiecCapabilityDiagnostic, ...]
        One diagnostic per unavailable host-runtime boundary that an
        entry root reaches.
    """

    supported = capabilities or capabilities_for_target(target)
    if isinstance(module_or_ir, IRQiecCheckedModule):
        module_or_ir = module_or_ir.module
    if isinstance(module_or_ir, QiecModule):
        module_or_ir = first_order_module(module_or_ir)
        diagnostics = list(outcome_capability_diagnostics(module_or_ir, target))
        candidates = tuple(
            computation
            for computation in module_or_ir.computations
            if _is_deduction_origin(computation.origin)
            or _is_structural_origin(computation.origin)
        )
        if not candidates:
            return tuple(diagnostics)
        roots = _core_host_runtime_root_ids(module_or_ir)
        for computation in candidates:
            if computation.id not in roots:
                continue
            feature: QiecFeature | None = None
            detail = "has no semantics-preserving lowering for that feature"
            if _is_search_entry(computation.name, computation.origin):
                feature = "search"
                detail = "has no search runtime to enumerate its derivations"
            elif _is_structural_origin(computation.origin):
                feature = "neural-attachment"
            if feature is None or supported.supports(feature):
                continue
            diagnostics.append(
                QiecCapabilityDiagnostic(
                    target=target,
                    feature=feature,
                    computation=computation.name,
                    origin=cast(IRQiecSourceOrigin, _convert(computation.origin)),
                    detail=detail,
                )
            )
        return tuple(diagnostics)

    module = module_or_ir
    candidates = tuple(
        computation
        for computation in module.computations
        if _is_deduction_origin(computation.origin)
        or _is_structural_origin(computation.origin)
    )
    # Nearly every transpiled module has only ordinary QIEC computations.
    # Avoid decoding its (potentially large) Didactic term graph merely to
    # discover that no host-runtime boundary exists. This guard keeps the
    # shared CLI/LSP/transpiler check constant-time on that common path.
    if not candidates:
        return ()
    roots = _host_runtime_root_ids(module)
    diagnostics: list[QiecCapabilityDiagnostic] = []
    for computation in candidates:
        if computation.id.text not in roots:
            continue
        feature: QiecFeature | None = None
        detail = "has no semantics-preserving lowering for that feature"
        if _is_search_entry(computation.name, computation.origin):
            feature = "search"
            detail = "has no search runtime to enumerate its derivations"
        elif _is_structural_origin(computation.origin):
            feature = "neural-attachment"
        if feature is None or supported.supports(feature):
            continue
        diagnostics.append(
            QiecCapabilityDiagnostic(
                target=target,
                feature=feature,
                computation=computation.name,
                origin=computation.origin,
                detail=detail,
            )
        )
    return tuple(diagnostics)


__all__ = [
    "IRQiecId",
    "IRQiecSourceOrigin",
    "IRQiecDynamicAddressFrame",
    "IRQiecSiteProvenance",
    "IRQiecKind",
    "IRQiecTypeKind",
    "IRQiecEffectKind",
    "IRQiecRowKind",
    "IRQiecArrowKind",
    "IRQiecIndexSort",
    "IRQiecNatSort",
    "IRQiecTextSort",
    "IRQiecIntSort",
    "IRQiecShapeSort",
    "IRQiecContextSort",
    "IRQiecUserIndexSort",
    "IRQiecBinder",
    "IRQiecTypeBinder",
    "IRQiecIndexBinder",
    "IRQiecEffectBinder",
    "IRQiecStatic",
    "IRQiecIndexVariable",
    "IRQiecIndexLiteral",
    "IRQiecIndexConstructor",
    "IRQiecIndexProduct",
    "IRQiecIndexSum",
    "IRQiecShapeIndex",
    "IRQiecTypeVariable",
    "IRQiecTypeConstructor",
    "IRQiecTypeApplication",
    "IRQiecFunctionType",
    "IRQiecEqualityType",
    "IRQiecEffectVariable",
    "IRQiecEffectRef",
    "IRQiecLocal",
    "IRQiecRowVariable",
    "IRQiecRowEntry",
    "IRQiecEffectRow",
    "IRQiecComputationType",
    "IRQiecEvidence",
    "IRQiecReflexivity",
    "IRQiecBranchGiven",
    "IRQiecLiteral",
    "IRQiecNullLiteral",
    "IRQiecBoolLiteral",
    "IRQiecIntLiteral",
    "IRQiecFloatLiteral",
    "IRQiecStringLiteral",
    "IRQiecBytesLiteral",
    "IRQiecTupleLiteral",
    "IRQiecValue",
    "IRQiecVar",
    "IRQiecLiteralValue",
    "IRQiecConstructorValue",
    "IRQiecEvidenceValue",
    "IRQiecAttachmentRef",
    "IRQiecPrimitiveApplication",
    "IRQiecTupleValue",
    "IRQiecTensorValue",
    "IRQiecProjection",
    "IRQiecNamedArgument",
    "IRQiecPlateAxis",
    "IRQiecPlateShape",
    "IRQiecDistributionValue",
    "IRQiecLogDensity",
    "IRQiecLogMass",
    "IRQiecBijectorValue",
    "IRQiecConditionalValue",
    "IRQiecGather",
    "IRQiecWeightSum",
    "IRQiecSegmentSum",
    "IRQiecKernelMatrix",
    "IRQiecAffineMap",
    "IRQiecTableMap",
    "IRQiecSiteValue",
    "IRQiecReduction",
    "IRQiecRowwise",
    "IRQiecKernelOption",
    "IRQiecTensorKernel",
    "IRQiecComprehension",
    "IRQiecIndexFold",
    "IRQiecLoop",
    "IRQiecLetBinding",
    "IRQiecLetValue",
    "IRQiecTransportValue",
    "IRQiecEffectRequest",
    "IRQiecComputation",
    "IRQiecReturn",
    "IRQiecBindStep",
    "IRQiecBind",
    "IRQiecPerform",
    "IRQiecHandle",
    "IRQiecCaseMotive",
    "IRQiecCaseBranch",
    "IRQiecCase",
    "IRQiecCheckedModule",
    "IRQiecIf",
    "IRQiecCall",
    "IRQiecResume",
    "IRQiecMask",
    "IRQiecNewInstance",
    "IRQiecFieldDef",
    "IRQiecFamilyDecl",
    "IRQiecConstructorDecl",
    "IRQiecArgumentDef",
    "IRQiecOperationDef",
    "IRQiecEffectDef",
    "IRQiecHandlerClauseDef",
    "IRQiecHandlerReturnClauseDef",
    "IRQiecHandlerDef",
    "IRQiecKernelSemiring",
    "IRQiecSemiringSum",
    "IRQiecSemiringProduct",
    "IRQiecEnumeration",
    "IRQiecSettlement",
    "IRQiecForeignSemantics",
    "IRQiecNamedEffectInstance",
    "IRQiecNamedComputation",
    "IRQiecProgramParameter",
    "IRQiecProgramSite",
    "IRQiecProgramEntry",
    "IRQiecModule",
    "IRQiecObstacle",
    "QiecFeature",
    "QiecTargetCapabilities",
    "QiecCapabilityDiagnostic",
    "analyze_qiec_capabilities",
    "capabilities_for_target",
    "host_runtime_capability_diagnostics",
    "lower_qiec_ir",
    "project_for_target",
]
