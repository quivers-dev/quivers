"""Parts of composable deductions: extensions, lexicon references, schemata.

A deduction names the deduction signatures it extends
(`DeductionExtension`), the lexicon modules it takes
(`LexiconReference`), and the rule schemata it instantiates
(`RuleInstantiation`). A schema's parameters range over domains that
constraints narrow (`SchemaConstraint`). Composition records, on the
monolithic deduction it produces, where each symbol was declared
(`SymbolOrigin`), which signatures it extends (`DeductionCore`), and the
structural laws of each view it extends (`DeductionStructure`).
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.objects import ObjectExpr
from quivers.dsl.ast_nodes.qiec import DerivingClass, QiecTypeExpr
from quivers.qiec.names import split_module


class SchemaConstraint(dx.TaggedUnion, SettledModel, discriminator="kind"):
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


class ItemSlot(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A slot of an item constructor: a position, an item, or a data value."""


class NatSlot(ItemSlot):
    """A slot written ``Nat``, holding a natural number such as a chart position.

    An offset ``N + 1`` matches a natural number, so a rule writes one only
    in such a slot. A slot written ``Int`` is a `DataSlot`: it holds an
    integer, compared by equality.

    Parameters
    ----------
    kind
        The discriminator; always ``"nat_slot"``.
    """

    kind: Literal["nat_slot"] = "nat_slot"


class SubItemSlot(ItemSlot):
    """A slot written ``Item``, holding another item of the same deduction.

    Parameters
    ----------
    kind
        The discriminator; always ``"sub_item_slot"``.
    """

    kind: Literal["sub_item_slot"] = "sub_item_slot"


class BareTypeName(SettledModel):
    """The spelling of an unqualified type name before module resolution.

    Attributes
    ----------
    name : str
        The name as written.
    line, col : int
        Its source position.
    """

    name: str
    line: int
    col: int


class DataSlot(ItemSlot):
    """A slot holding a value of a first-order data type.

    Parameters
    ----------
    type
        The slot's type, such as ``Int``, ``String``, ``Formula`` or
        ``F.Formula``.
    bare_names
        The original spelling and source position of each unqualified type name
        resolved through a module. A deduction may inherit a sort of the same
        name, in which case the sort takes precedence.
    kind
        The discriminator; always ``"data_slot"``.
    """

    type: QiecTypeExpr
    bare_names: tuple[BareTypeName, ...] = ()
    kind: Literal["data_slot"] = "data_slot"


ITEM_SORT = "Item"
"""The sort of a deduction's items, which every deduction has."""


class FormerClause(SettledModel):
    """The term an index constructor denotes in a rule schema.

    Attributes
    ----------
    constructor
        The value of the index sort.
    parameters
        The names of the holes, in application order.
    body
        The term with those holes.
    line, col
        The position of the clause.
    """

    constructor: str
    parameters: tuple[str, ...]
    body: ObjectExpr
    line: int = 0
    col: int = 0


class DeductionFormers(SettledModel):
    """A finite index sort interpreted as a family of term formers.

    Attributes
    ----------
    sort
        The index sort.
    clauses
        One clause per value.
    line, col
        The position of the block.
    """

    sort: str
    clauses: tuple[FormerClause, ...]
    line: int = 0
    col: int = 0


class SortedAtom(SettledModel):
    """An atom declared with a sort: ``Star`` of ``atoms Star, Plain : Mode``.

    Parameters
    ----------
    atom
        The atom.
    sort
        The sort it is a term of, declared by the deduction or by a
        signature it extends.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    atom: str
    sort: str
    line: int = 0
    col: int = 0


class DeductionSort(SettledModel):
    """A sort a composed deduction declares or takes from a signature.

    Composition declares each sort as a family of the deduction, whose
    constructors are the sort's atoms and declared constructors, and types
    a slot of the sort by that family.

    Parameters
    ----------
    name
        The sort as declared, ``Mode``.
    family
        Its family in the flat program, ``G.Mode``.
    symbols
        Its atoms and declared constructors, in declaration order.
    origin
        The deduction signature or deduction declaring the sort.
    """

    name: str
    family: str
    symbols: tuple[str, ...] = ()
    origin: str = ""


class DeductionItemConstructor(SettledModel):
    """An explicit constructor of a sort of a deduction, `ITEM_SORT` or another.

    Parameters
    ----------
    name
        The constructor's name.
    slots
        Its slots in order: ``"Int"`` for a position, ``"Item"`` for an
        item, or the type of a first-order data value such as a declared
        family.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    options
        The bracketed options after the arity, such as ``terms=built``,
        which says how the terms its slots hold are told apart.
    result
        The sort of the terms it builds: ``Item``, or a declared sort.
    """

    name: str
    slots: tuple[ItemSlot, ...]
    line: int = 0
    col: int = 0
    options: tuple[OptionEntry, ...] = ()
    result: str = ITEM_SORT


NAT_FIELD = "Nat"
"""The key of a data constructor's field that holds a variable's de Bruijn
index, a natural number."""

INT_FIELD = "Int"
"""The key of an item slot or a data constructor's field that holds an
integer."""

TEXT_FIELD = "String"
"""The key of an item slot or a data constructor's field that holds a
string."""

ITEM_FIELD = "an item"
"""The key of a data constructor's field that holds an item of the deduction
itself; the space occurs in no type's key."""

SCALAR_FIELDS = (INT_FIELD, TEXT_FIELD)
"""The keys of the data without constructors, whose values are compared by
equality."""

LABEL_SEPARATOR = "::"
"""The separator between a data type's key and a constructor's name in the
label of the constructor's term; no identifier contains it."""


class DeductionDataConstructor(SettledModel):
    """A constructor of a data type that a deduction's item slots hold.

    Parameters
    ----------
    name
        The constructor's name, as the program spells it.
    fields
        The key of each field's type in order: ``"Int"``, ``"String"``,
        `ITEM_FIELD` for an item of the deduction,
        ``"Nat"`` for the de Bruijn index of a variable, or the key of
        another data type of the same deduction.
    binds
        For a constructor of a syntax, per field, the variable sorts of the
        variables the field binds, outermost first
        (`DeductionDataType.variable_sorts`); empty for a field that binds
        none, and empty throughout for a declared family.
    variable
        Whether its terms are the variables of its type: one ``Nat``
        field, a de Bruijn index.
    references
        For a constructor of a syntax with a field of an index sort, per
        field, that sort: the ``Nat`` field names a variable of the sort by
        its de Bruijn index, so shifting and substitution renumber it;
        empty for any other field, and empty throughout for a constructor
        without such a field.
    vocabularies
        For a constructor of a syntax with a field of a data sort that
        declares a vocabulary, per field, the values the vocabulary admits;
        empty for a field no vocabulary closes, and empty throughout for a
        constructor without such a field.
    """

    name: str
    fields: tuple[str, ...] = ()
    binds: tuple[tuple[str, ...], ...] = ()
    variable: bool = False
    references: tuple[str, ...] = ()
    vocabularies: tuple[tuple[int | str | float, ...], ...] = ()


class DeductionDataType(SettledModel):
    """A first-order data type that a deduction's item slots hold.

    Composition resolves each data slot of a deduction's item constructors
    to its declared family and records the family's constructors, closed
    under field types, so every engine reads the same description.

    Parameters
    ----------
    key
        The type written canonically, such as ``Formula`` or
        ``Pair[Formula]``; it names the type within the deduction.
    type
        The type, with the names of the flat program.
    constructors
        The family's constructors in declaration order, with their field
        types after substituting the type's arguments.
    syntax
        Whether the type is an object sort of a term syntax, whose terms
        are de Bruijn terms that a rule may bind in scopes and instantiate.
    variable_sorts
        For an object sort of a syntax, every sort of the syntax some
        argument binds a variable of, in the order the syntax declares
        them: an object sort by its key, and an index sort by its name in
        the syntax, ``Sig.S``. The variables of each are numbered on their
        own.
    """

    key: str
    type: QiecTypeExpr
    constructors: tuple[DeductionDataConstructor, ...] = ()
    syntax: bool = False
    variable_sorts: tuple[str, ...] = ()

    def variable(self) -> DeductionDataConstructor | None:
        """The type's variable constructor.

        Returns
        -------
        DeductionDataConstructor or None
            The constructor whose terms are variables, if the type has one.
        """
        return next(
            (constructor for constructor in self.constructors if constructor.variable),
            None,
        )

    def named(
        self, written: str, module: str | None
    ) -> DeductionDataConstructor | None:
        """The constructor a rule of a deduction names by a spelling.

        Parameters
        ----------
        written : str
            The head or atom as the rule writes it, after name resolution.
        module : str | None
            The module the deduction is declared in, ``None`` for the root.

        Returns
        -------
        DeductionDataConstructor or None
            The constructor `constructor_spellings` admits the spelling
            for, if the type has one.
        """
        return next(
            (
                constructor
                for constructor in self.constructors
                if written in constructor_spellings(constructor.name, self.key, module)
            ),
            None,
        )

    def label(self, constructor: str) -> str:
        """Name one of the type's constructors in the deduction's term sort.

        Parameters
        ----------
        constructor : str
            The constructor's name.

        Returns
        -------
        str
            ``KEY::NAME``. The separator occurs in no identifier, so a label
            never names an atom or an item constructor.
        """
        return f"{self.key}{LABEL_SEPARATOR}{constructor}"


def constructor_spellings(name: str, key: str, module: str | None) -> frozenset[str]:
    """The spellings by which a deduction's rules name a data constructor.

    A rule names a constructor as its module's code would: a constructor
    declared in the deduction's own module by its name there, ``Conj``, or
    through its type, ``Formula.Conj`` or ``Logic.Proof.Assumed``; one
    declared elsewhere through the import or through its imported type,
    ``K.Conj`` or ``K.Formula.Conj``, which name resolution rewrites to the
    flat name or to the flat name of the type with the constructor below
    it (`quivers.dsl.modules.resolve.pattern_label`). The flat program
    qualifies an imported module's declarations by the module and keeps a
    rule's labels as written, so the spelling is read in the module that
    writes it, not the program's.

    Parameters
    ----------
    name : str
        The constructor's flat name.
    key : str
        The key of its type.
    module : str | None
        The module the deduction is declared in, ``None`` for the root.

    Returns
    -------
    frozenset[str]
        The flat name and the flat name through the type; and the two
        spellings of the module when the constructor is declared there.
    """
    owner, local = split_module(name)
    if owner != module:
        return frozenset({name, f"{key}.{local}"})
    return frozenset({name, local, f"{split_module(key)[1]}.{local}"})


class DeductionDataSlot(SettledModel):
    """An item slot, declared or implicit, that holds data or a string.

    Parameters
    ----------
    symbol
        The item symbol.
    slot
        The slot's index, from zero.
    key
        The key of the data type it holds, or ``"String"``.
    """

    symbol: str
    slot: int
    key: str


class DeductionExtension(SettledModel):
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


class LexiconReference(SettledModel):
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


class RuleInstantiation(SettledModel):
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


class SymbolOrigin(SettledModel):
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


class DeductionCore(SettledModel):
    """A deduction signature a composed deduction extends.

    Parameters
    ----------
    name
        The signature.
    symbols
        Every symbol the signature declares or includes, in declaration
        order: the constructors of its item family. The symbols of its
        other sorts are in `DeductionSort.symbols`.
    deriving
        The classes the signature derives for its item family; an
        extension deriving a class into the same target copairs the
        signature's algebra with its own.
    includes
        The signatures it includes, itself among them: the declarations
        whose atoms and rules are its language.
    sorts
        The sorts it declares or includes beside ``Item``, in the order a
        class derived with one target per sort lists them.
    """

    name: str
    symbols: tuple[str, ...] = ()
    deriving: tuple[DerivingClass, ...] = ()
    includes: tuple[str, ...] = ()
    sorts: tuple[str, ...] = ()


class RuleAssertion(SettledModel):
    """``static assert VERDICT`` in a deduction body: an obligation of its rules.

    The condition is a value of the meta phase over ``rules``, the
    reflected rule set of a composed deduction. An assertion in the body of
    a deduction signature is an obligation of every deduction that extends
    the signature.

    Parameters
    ----------
    condition
        The asserted verdict. Calls of meta computations may occur in it.
    source
        The condition's source text, quoted by a failure diagnostic.
    origin
        The deduction signature that states it, recorded when a deduction
        takes it from one; empty for one the deduction states itself.
    docs
        The doc comment lines attached to the assertion.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    condition: LetExprNode
    source: str = ""
    origin: str = ""
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


class StructuralOperationDecl(SettledModel):
    """A theory operation and the item term a structural view sends it to.

    Parameters
    ----------
    name
        The operation.
    origin
        The theory that declares it.
    template
        Its image: an application of an atom of the view's codomain, with
        one variable per input of the operation; for a constant, an atom or
        an application without variables.
    holes
        The template's variables, in the order of the operation's inputs.
    line
        The 1-based source line of the view's mapping.
    col
        The 0-based source column of the view's mapping.
    """

    name: str
    origin: str
    template: ObjectExpr
    holes: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


class StructuralLawDecl(SettledModel):
    """An equation of a theory, as a law between a deduction's item terms.

    Parameters
    ----------
    name
        The equation's flat name, qualified by its origin.
    origin
        The theory that declares the equation.
    local
        Its name in that theory.
    variables
        Its variables, renamed apart from the deduction's atoms.
    lhs
        The image of its left side under the operations' templates.
    rhs
        The image of its right side.
    line
        The 1-based source line of the equation.
    col
        The 0-based source column of the equation.
    """

    name: str
    origin: str
    local: str
    variables: tuple[str, ...] = ()
    lhs: ObjectExpr
    rhs: ObjectExpr
    line: int = 0
    col: int = 0


class DeductionStructure(SettledModel):
    """The structural laws a deduction takes from one view it extends.

    Parameters
    ----------
    view
        The view, from a theory into a deduction signature.
    theory
        The origin of the view's domain.
    codomain
        The deduction signature the view maps into.
    operations
        Each operation of the domain and its template.
    laws
        Each equation of the domain, as a law.
    line
        The 1-based source line of the view.
    col
        The 0-based source column of the view.
    """

    view: str
    theory: str
    codomain: str
    operations: tuple[StructuralOperationDecl, ...] = ()
    laws: tuple[StructuralLawDecl, ...] = ()
    line: int = 0
    col: int = 0


__all__ = [
    "INT_FIELD",
    "ITEM_FIELD",
    "ITEM_SORT",
    "NAT_FIELD",
    "SCALAR_FIELDS",
    "TEXT_FIELD",
    "LABEL_SEPARATOR",
    "BareTypeName",
    "DataSlot",
    "DeductionCore",
    "DeductionStructure",
    "DeductionDataConstructor",
    "DeductionDataSlot",
    "DeductionDataType",
    "DeductionExtension",
    "DeductionItemConstructor",
    "DeductionSort",
    "NatSlot",
    "ItemSlot",
    "LexiconReference",
    "RuleInstantiation",
    "SchemaCondition",
    "SchemaConstraint",
    "SchemaMembership",
    "DeductionFormers",
    "FormerClause",
    "SortedAtom",
    "StructuralLawDecl",
    "StructuralOperationDecl",
    "SubItemSlot",
    "SymbolOrigin",
]
