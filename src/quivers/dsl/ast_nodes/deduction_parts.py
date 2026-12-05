"""Parts of composable deductions: extensions, lexicon references, schemata.

A deduction names the deduction signatures it extends
(`DeductionExtension`), the lexicon modules it takes
(`LexiconReference`), and the rule schemata it instantiates
(`RuleInstantiation`). A schema's parameters range over domains that
constraints narrow (`SchemaConstraint`). Composition records, on the
monolithic deduction it produces, where each symbol was declared
(`SymbolOrigin`) and which signatures it extends (`DeductionCore`).
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import DerivingClass


class SchemaConstraint(dx.TaggedUnion, discriminator="kind"):
    """A constraint on the parameters of a rule schema."""


class SchemaMembership(SchemaConstraint):
    """``p in Dir`` or ``p in {Fwd, Bwd}``: the values a parameter takes.

    Parameters
    ----------
    parameter
        The schema parameter.
    domain
        The index sort named after ``in``, or empty for an element set.
    elements
        The listed elements, for ``in {...}``.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"schema_membership"``.
    """

    parameter: str
    domain: str = ""
    elements: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["schema_membership"] = "schema_membership"


class SchemaCondition(SchemaConstraint):
    """A condition on the parameters, such as ``n <= 2``.

    Parameters
    ----------
    condition
        A Boolean expression over the schema's parameters.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"schema_condition"``.
    """

    condition: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["schema_condition"] = "schema_condition"


type WeightMode = Literal["unweighted", "shared", "per instance"]
"""How an extending deduction weighs what it takes from a signature or lexicon."""


class DeductionItemConstructor(dx.Model):
    """An explicit constructor of a deduction's generated Item family."""

    name: str
    slots: tuple[Literal["Int", "Item"], ...]
    line: int = 0
    col: int = 0


class DeductionExtension(dx.Model):
    """One entry of an ``extends`` line: a signature and its restriction.

    Parameters
    ----------
    name
        The deduction signature extended.
    constraints
        Constraints that keep only the instances of the signature's
        schemata whose parameters satisfy them.
    weights
        How the deduction weighs the rules and schemata it takes from the
        signature: ``shared`` gives each rule one learned weight, read by
        every instance of a schema; ``per instance`` gives each instance
        its own; ``unweighted`` (the default) learns none.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    constraints: tuple[SchemaConstraint, ...] = ()
    weights: WeightMode = "unweighted"
    line: int = 0
    col: int = 0


class LexiconReference(dx.Model):
    """One lexicon module a deduction takes its entries from.

    Parameters
    ----------
    name
        The lexicon module.
    weights
        How the deduction weighs the module's entries: ``shared`` gives a
        polymorphic entry one learned weight across its instances, ``per
        instance`` one per instance, and ``unweighted`` (the default)
        learns none.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    weights: WeightMode = "unweighted"
    line: int = 0
    col: int = 0


class RuleInstantiation(dx.Model):
    """``rules r[n <= 2, e in Dir] where c``: instances of one schema.

    Parameters
    ----------
    schema
        The rule schema instantiated.
    constraints
        The bracketed constraints on its parameters.
    condition
        The ``where`` condition, if any.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    schema: str
    constraints: tuple[SchemaConstraint, ...] = ()
    condition: LetExprNode | None = None
    line: int = 0
    col: int = 0


class SymbolOrigin(dx.Model):
    """Where a symbol or a rule of a composed deduction was declared.

    Parameters
    ----------
    symbol
        An atom of the deduction, or the name of one of its rules.
    origin
        The deduction signature, lexicon module, or deduction declaring it.
    """

    symbol: str
    origin: str


class DeductionCore(dx.Model):
    """A deduction signature a composed deduction extends.

    Parameters
    ----------
    name
        The signature.
    symbols
        Every symbol the signature declares or includes, in declaration
        order: the constructors of its item family.
    deriving
        The classes the signature derives for its item family; an
        extension deriving a class into the same target copairs the
        signature's algebra with its own.
    includes
        The signatures it includes, itself among them: the declarations
        whose atoms and rules are its language.
    """

    name: str
    symbols: tuple[str, ...] = ()
    deriving: tuple[DerivingClass, ...] = ()
    includes: tuple[str, ...] = ()


__all__ = [
    "DeductionCore",
    "DeductionExtension",
    "DeductionItemConstructor",
    "LexiconReference",
    "RuleInstantiation",
    "SchemaCondition",
    "SchemaConstraint",
    "SchemaMembership",
    "SymbolOrigin",
]
