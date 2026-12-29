"""Type-expression AST nodes (categorical objects).

The discrete-type and continuous-space families are unified
into one ``ObjectExpr`` family. Operators (``*`` product, ``+``
coproduct, ``/`` ``\\`` slash, ``T(X)`` effect-apply) cross the
discrete/continuous boundary syntactically; the compiler enforces
categorical validity downstream (e.g. slash is residuated-only).

Constructors split into two AST kinds so downstream walkers dispatch
without re-parsing the constructor name:

* `DiscreteConstructor` (currently only ``FinSet(N)``)
* `ContinuousConstructor` (a sized space of the
  [space catalogue][quivers.dsl.spaces.SPACES]: ``Real``, ``Complex``,
  ``Simplex``, ``Covariance``, ...)
"""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.spaces import SpaceName


class ObjectExpr(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Sum of type-expression node kinds."""


class TypeName(ObjectExpr):
    """A named type reference (identifier or integer literal)."""

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["type_name"] = "type_name"


class ObjectProduct(ObjectExpr):
    """Product type: ``A * B``."""

    components: tuple[ObjectExpr, ...]
    line: int = 0
    col: int = 0
    kind: Literal["object_product"] = "object_product"


class ObjectCoproduct(ObjectExpr):
    """Coproduct type: ``A + B``."""

    components: tuple[ObjectExpr, ...]
    line: int = 0
    col: int = 0
    kind: Literal["object_coproduct"] = "object_coproduct"


class ObjectSlash(ObjectExpr):
    """Residuated slash type: ``result / argument`` or ``result \\ argument``.

    Legal only when both operands inhabit a residuated universe
    (typically a ``FreeResiduated`` object). The compiler enforces
    this at use-site; the grammar accepts the slash on any pair of
    type expressions.
    """

    result: ObjectExpr
    argument: ObjectExpr
    direction: Literal["/", "\\"]
    line: int = 0
    col: int = 0
    kind: Literal["object_slash"] = "object_slash"


class ObjectEffectApply(ObjectExpr):
    """Effect-typed type-application: ``T(X)``.

    The ``effect`` field names the effect (a previously-declared
    effect or stdlib effect); ``args`` are its applied arguments.
    Legal only inside a ``FreeResiduated`` whose ``effects`` list
    mentions the named effect.
    """

    effect: str
    args: tuple[ObjectExpr, ...]
    line: int = 0
    col: int = 0
    kind: Literal["object_effect_apply"] = "object_effect_apply"


class ObjectSpine(ObjectExpr):
    """A slash spine ``head |slash argument ... length`` of a rule schema.

    The category ``head`` taking ``length`` arguments ``argument_1``
    through ``argument_length``, each through the slash ``slash``: a
    sequence pattern whose length is a schema parameter or a numeral.
    Instantiating the schema replaces it by the nested applications it
    stands for.
    """

    head: ObjectExpr
    slash: str
    argument: str
    length: str
    line: int = 0
    col: int = 0
    kind: Literal["object_spine"] = "object_spine"


class ObjectSequence(ObjectExpr):
    """A name sequence ``argument ... length``, an argument of an application in a rule schema.

    The names ``argument_1`` through ``argument_length``, the sequence
    variable's names as in a slash spine (`ObjectSpine`): an application whose
    argument it is stands for one application per name, nested to the
    right, ``e(z ... n, B)`` being ``B`` at ``n = 0`` and
    ``e(z_1, e(z_2, ... e(z_n, B)))`` otherwise. Instantiating the schema
    replaces the application by the nested applications it stands for, so
    ``Lam(z ... n, B)`` binds ``n`` names, which a spine ``G |App z ... n``
    over the same name applies ``G`` to in order.
    """

    argument: str
    length: str
    line: int = 0
    col: int = 0
    kind: Literal["object_sequence"] = "object_sequence"


class ObjectText(ObjectExpr):
    """A string literal written as an argument of a rule's term, ``Atom("p")``.

    It fills a slot that holds a `String`, and stands for that string.
    """

    value: str
    line: int = 0
    col: int = 0
    kind: Literal["object_text"] = "object_text"


class ObjectOffset(ObjectExpr):
    """A number of a deduction item written ``N + k``: a variable plus a numeral.

    It fills a slot that holds an ``Int``. In a premise it matches a number
    of at least ``k`` and binds the variable to the number less ``k``; in a
    conclusion it is the variable's number plus ``k``.
    """

    variable: str
    offset: int
    line: int = 0
    col: int = 0
    kind: Literal["object_offset"] = "object_offset"


class ObjectNegated(ObjectExpr):
    """A number taken from a sum: the ``J`` of ``I - J``, or a literal ``-1``.

    A difference ``I - J`` is the `ObjectCoproduct` of ``I`` and the
    negation of ``J``. It is written in an argument of a rule's conclusion,
    whose value the rule computes.
    """

    value: ObjectExpr
    line: int = 0
    col: int = 0
    kind: Literal["object_negated"] = "object_negated"


class ObjectScope(ObjectExpr):
    """A scope ``x y. body``: an argument of a constructor that binds variables.

    It is written where a constructor of a syntax binds variables in an
    argument, as in ``All(x. A[x])``, and names those variables in the
    body, innermost last. Typing records the sort of each bound
    variable, ``Sig.S``, in ``variables``.
    """

    names: tuple[str, ...]
    body: ObjectExpr
    variables: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["object_scope"] = "object_scope"


class ObjectInstantiation(ObjectExpr):
    """A pattern variable instantiated at terms, ``A[t]``, read at a syntax sort.

    The variable holds the body of a scope, a term with one free variable
    per value; the instantiation replaces them by the values, outermost
    first, avoiding capture. Typing reads ``A[t]`` this way at a position
    that holds a term of a syntax, where it is written as features, and
    a variable a scope encloses as the instantiation at no values, and
    records in ``parameters`` the label of the variable constructor of each
    value's type.
    """

    variable: str
    values: tuple[ObjectExpr, ...] = ()
    parameters: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["object_instantiation"] = "object_instantiation"


class ObjectFeatures(ObjectExpr):
    """An atom at feature values, ``NP[sg]`` or ``NP[n]``, in a refined deduction.

    The atom is declared with features (``atoms NP[num : Num]``); each
    feature is a member of the feature's category set or a variable over
    it. Expanding the deduction (`quivers.dsl.lexical`) replaces it by the
    atom the refinement declares for those values.
    """

    atom: str
    features: tuple[ObjectExpr, ...]
    line: int = 0
    col: int = 0
    kind: Literal["object_features"] = "object_features"


class DiscreteConstructor(ObjectExpr):
    """A discrete-type constructor call: currently ``FinSet(N)``."""

    constructor: Literal["FinSet"]
    args: tuple[str, ...] = ()
    kwargs: dict[str, float | int | str] = dx.field(default_factory=dict)
    line: int = 0
    col: int = 0
    kind: Literal["discrete_constructor"] = "discrete_constructor"


class ContinuousConstructor(ObjectExpr):
    """A continuous-space constructor call.

    The constructor is a name of the
    [space catalogue][quivers.dsl.spaces.SPACES], whose row states its
    size arguments, its options and the runtime model the compiler
    builds for it.
    """

    constructor: SpaceName
    args: tuple[str, ...] = ()
    kwargs: dict[str, float | int | str] = dx.field(default_factory=dict)
    line: int = 0
    col: int = 0
    kind: Literal["continuous_constructor"] = "continuous_constructor"


__all__ = [
    "ContinuousConstructor",
    "DiscreteConstructor",
    "ObjectCoproduct",
    "ObjectEffectApply",
    "ObjectExpr",
    "ObjectFeatures",
    "TypeName",
    "ObjectProduct",
    "ObjectSequence",
    "ObjectSlash",
    "ObjectSpine",
]
