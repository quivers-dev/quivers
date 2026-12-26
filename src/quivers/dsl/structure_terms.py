"""Structure terms: the declarations the compiled runtime reads, as checked core.

Every statement of a module that is not a computation of the checked core
(objects, morphisms, defines, exports, programs, deductions, syntax declarations,
encoders, decoders, losses, categories, rules, schemas, bundles,
contractions, compositions, judgments) and every relation, relation
composition, relation transform, and string graph becomes one
[`StructureDecl`][quivers.qiec.structures.StructureDecl] of the checked
module. A statement that declares several names at once (``object A, B :
FinSet 3``) declares each independently, so it becomes one structure
declaration per name.

The encoding is total and exact: every field of every record a statement
holds is either content or metadata, and decoding a structure term gives
back the statement it encodes. The compiled runtime and the transpile plans
read the decoded statements, so what they build is a function of the checked
core and nothing else.

Each string a statement holds plays one of five roles, which decide how it
enters the term and so its content identity:

- **metadata**: source positions and documentation, kept for diagnostics,
  never content;
- **declared**: the statement's own name, the structure declaration's name,
  which is metadata, except for the kinds in `NOMINAL_KINDS`, whose name is
  content;
- **binder**: a name the declaration binds (a deduction's atoms and rule
  names, a rule's schematic variables, the names its logical forms'
  binders bind, a program's locals and parameters, an encoder rule's
  variables), which scopes over the whole declaration;
- **literal**: a string literal, a field label, or a keyword argument name,
  always content;
- **identifier**: any other name. An identifier bound in the declaration is
  a bound name; one naming another declaration of the module is a reference
  to it by identity; any other identifier (a builtin family, a semiring, an
  operator) is content. In a program, a free variable is a data name of the
  program, which, like a program parameter of the checked core, is a free
  name rather than content.

A deduction rule's schematic variables are not declared by a binder field:
every identifier of a rule's premises and conclusion that is not one of the
deduction's atoms binds as a schematic variable of the deduction.
"""

from __future__ import annotations

import math
import typing
from collections.abc import Callable, Mapping
from functools import cache
from typing import Literal, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl.ast_nodes import (
    BundleDecl,
    CategoryDecl,
    CompositionDecl,
    ContractionDecl,
    DecoderDecl,
    DeductionDecl,
    DefineDecl,
    EncoderDecl,
    ExportDecl,
    LetExprCall,
    LetExprVar,
    LossDecl,
    Module,
    MorphismDecl,
    ObjectDecl,
    ProgramDecl,
    RuleDecl,
    SchemaDecl,
    SequentRule,
    SyntaxDecl,
    Statement,
    TypeName,
)
from quivers.dsl.ast_nodes.judgments import JudgmentDecl
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.structural.patterns import PatternSyntax
from quivers.dsl.ast_nodes.semirings import SemiringDecl
from quivers.dsl.ast_nodes.theories import (
    ModelDecl,
    TheoryDecl,
    TheoryRenaming,
    ViewDecl,
    ViewMappingDecl,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationTransformDecl,
    QiecStringGraphDecl,
)
from quivers.qiec._models import field_types
from quivers.qiec.module import QiecModule
from quivers.qiec.structures import (
    StructureDecl,
    StructureKind,
    StructureTarget,
    StructureTerm,
    TermBinder,
    TermBool,
    TermEntry,
    TermField,
    TermInt,
    TermMapping,
    TermName,
    TermNode,
    TermNonFinite,
    TermNone,
    TermReal,
    TermRef,
    TermSelf,
    TermSequence,
    TermText,
)

type _Role = Literal[
    "metadata", "declared", "binder", "literal", "identifier", "variable"
]
"""How a field's strings enter a structure term."""

type StructureStatement = (
    ObjectDecl
    | MorphismDecl
    | DefineDecl
    | ExportDecl
    | ProgramDecl
    | DeductionDecl
    | SyntaxDecl
    | EncoderDecl
    | DecoderDecl
    | LossDecl
    | CategoryDecl
    | RuleDecl
    | SchemaDecl
    | BundleDecl
    | ContractionDecl
    | CompositionDecl
    | JudgmentDecl
    | QiecRelationDecl
    | QiecRelationComposeDecl
    | QiecRelationTransformDecl
    | QiecStringGraphDecl
    | TheoryDecl
    | ViewDecl
    | ModelDecl
    | SemiringDecl
)
"""A statement recorded as a structure declaration."""

_KINDS: dict[type[Statement], StructureKind] = {
    ObjectDecl: "object",
    MorphismDecl: "morphism",
    DefineDecl: "define",
    ExportDecl: "export",
    ProgramDecl: "program",
    DeductionDecl: "deduction",
    SyntaxDecl: "syntax",
    EncoderDecl: "encoder",
    DecoderDecl: "decoder",
    LossDecl: "loss",
    CategoryDecl: "category",
    RuleDecl: "rule",
    SchemaDecl: "schema",
    BundleDecl: "bundle",
    ContractionDecl: "contraction",
    CompositionDecl: "composition",
    JudgmentDecl: "judgment",
    QiecRelationDecl: "relation",
    QiecRelationComposeDecl: "relation-composition",
    QiecRelationTransformDecl: "relation-transform",
    QiecStringGraphDecl: "string-graph",
    TheoryDecl: "theory",
    ViewDecl: "view",
    ModelDecl: "model",
    SemiringDecl: "semiring",
}
"""The structure kind of each statement class a structure declaration records."""

STRUCTURE_STATEMENT_TYPES: tuple[type[Statement], ...] = tuple(_KINDS)
"""The statement classes recorded as structure declarations."""

_MULTI_NAME: frozenset[type[Statement]] = frozenset(
    {ObjectDecl, MorphismDecl, CategoryDecl}
)
"""Statement classes whose ``names`` field declares several independent names."""

NOMINAL_KINDS: frozenset[StructureKind] = frozenset(
    {"category", "morphism", "encoder", "decoder", "relation", "theory"}
)
"""Structure kinds whose name is part of their meaning.

A category is an atom of a categorial calculus, distinct from every other
atom by its name alone; a morphism, encoder, decoder, or relation owns
learned parameters that the compiled runtime and its fit state key by the
declaration's name, outside the checked core. Two such declarations with the
same content are still different declarations, so their name is content. A
theory's name is content too: it is the theory's identity of origin, so two
theories with one presentation are different theories, which a colimit
keeps apart. A deduction is not nominal: its learned parameters are read
through `quivers.qiec.terms.ParameterName`, whose owner the core reads as a
name, so the deduction's name reaches the free names of every entry that
reads them, where fit keys see it, and the deduction itself is identified by
its content. Every other declaration is identified by its content, and its
name is metadata."""

_METADATA_FIELDS = frozenset({"line", "col", "docs"})
"""Fields of every record that only locate or document it."""

_ROLES: dict[str, dict[str, _Role]] = {
    # Statement provenance that does not change what the statement means.
    "DeductionDecl": {"deriving": "metadata", "atoms": "binder", "binders": "binder"},
    # A composed deduction's record of where each atom was declared and
    # which signatures it extends refers to its atoms by their binders.
    "SymbolOrigin": {"symbol": "variable"},
    "DeductionCore": {"symbols": "variable", "deriving": "metadata"},
    # A deduction's semiring parameter is a label: nothing refers to it.
    "DeductionSemiring": {"name": "metadata"},
    "SequentRule": {"name": "binder"},
    "RuleDecl": {"variables": "binder"},
    "SchemaParameter": {"names": "binder"},
    "ContractionInput": {"name": "binder"},
    "CompositionRuleEntry": {"params": "binder", "key": "literal"},
    # Programs: parameters, binders, and the names their steps bind.
    "ProgramDecl": {
        "params": "binder",
        "return_vars": "variable",
        "return_labels": "variable",
    },
    "ObjectParam": {"name": "binder"},
    "ScalarParam": {"name": "binder"},
    "MorphismParam": {"name": "binder"},
    "QiecTypeBinder": {"name": "binder"},
    "QiecIndexBinder": {"name": "binder"},
    "QiecEffectBinder": {"name": "binder"},
    "QiecValueParameter": {"name": "binder"},
    "LetStep": {"name": "binder"},
    "CallStep": {"name": "binder"},
    "ScoreStep": {"name": "binder"},
    "SampleStep": {"vars": "binder"},
    "ObserveStep": {"vars": "binder"},
    "DrawStep": {"vars": "binder"},
    "BindStep": {"vars": "binder"},
    "MarginalizeStep": {"var": "binder"},
    "PlateDrawStep": {"name": "binder"},
    "ReturnStep": {"vars": "variable", "labels": "variable"},
    "AxisSpec": {"over": "variable", "iid_over": "variable"},
    "LetExprVar": {"name": "variable"},
    "DrawArgName": {"text": "variable"},
    "DrawArgIndex": {"name": "variable"},
    "DrawArgNamed": {"parameter": "literal"},
    # An apply binding's label is an input label of the applied
    # definition, a key like a named argument's; its value is a reference.
    "ApplyBinding": {"label": "literal"},
    "LetExprLambda": {"param": "binder"},
    "LetFactorBinder": {"var": "binder"},
    "LetExprCaseBranch": {"binder": "binder", "label": "literal"},
    "LetExprCall": {"arg_names": "literal"},
    "LetExprMethodCall": {"method": "literal"},
    "LetExprProjection": {"label": "literal"},
    "LetExprInjection": {"label": "literal"},
    "LetExprRecordField": {"label": "literal"},
    "QiecRowField": {"label": "literal"},
    # Literal text.
    "LetExprString": {"value": "literal"},
    "OptionString": {"value": "literal"},
    "OptionEntry": {"key": "literal"},
    "LexiconEntry": {"words": "literal"},
    "IRQiecStringLiteral": {"value": "literal"},
    "IRQiecBytesLiteral": {"value": "literal"},
    # Encoders and decoders: the variables their rules bind.
    "EncoderRule": {"args": "binder", "state_var": "binder", "prefix_var": "binder"},
    "EncoderInitRule": {"arg": "binder"},
    "EncoderMessageRule": {"src": "binder", "tgt": "binder"},
    "EncoderUpdateRule": {"self_var": "binder", "msgs_var": "binder"},
    "DecoderDecl": {
        "structure_arg": "binder",
        "primitive_arg": "binder",
        "factor_arg": "binder",
        "binder_select_arg": "binder",
    },
    # Signatures and judgments: their members and the variables they bind.
    "SyntaxDecl": {"params": "binder"},
    "SortDecl": {"name": "binder"},
    # Which constructor or equation a member of an extending sort copies
    # follows from the sort's declaration.
    "ConstructorDecl": {"name": "binder", "copies": "metadata"},
    "VertexKindDecl": {"name": "binder"},
    "EdgeKindDecl": {"name": "binder"},
    # An unbound argument's label is what a bound variable's annotation
    # names; the core addresses the argument by position.
    # Its written spelling serves name resolution alone.
    "ArgumentDecl": {"label": "binder", "written": "metadata"},
    "BoundVariableDecl": {"name": "binder", "annotation": "variable"},
    "EquationDecl": {"name": "binder", "copies": "metadata"},
    "JudgmentArgumentDecl": {"name": "binder"},
    "JudgmentRuleDecl": {"name": "binder", "schematic": "binder"},
    "QiecStringGraphVariable": {"name": "binder"},
    # Theories, views, and models: a theory's own members, and the members of
    # other theories that renamings, hidings, instantiations, views, and
    # models name.
    "TheoryParameterDecl": {"name": "binder"},
    "TheorySortDecl": {"name": "binder"},
    "TheoryOperationDecl": {"name": "binder"},
    "TheoryBinderDecl": {"names": "binder"},
    "TheoryInputDecl": {"names": "binder"},
    "TheoryArgument": {"parameter": "literal"},
    "TheoryRename": {"source": "literal", "target": "literal"},
    "TheoryHiding": {"names": "literal"},
    "ViewAssumptionDecl": {"equation": "literal"},
    "ModelInterpretationDecl": {"symbol": "literal"},
}
"""The role of each field that is not an identifier, by record form and field.

A field absent from this table is metadata when it is a position or
documentation field, and an identifier otherwise."""

_DECLARED_FIELD: dict[type[Statement], str] = {
    statement: "names" if statement in _MULTI_NAME else "name"
    for statement in _KINDS
    if statement is not ExportDecl
}
"""The field holding each statement's own name."""


_NON_FINITE: dict[str, float] = {
    "infinity": math.inf,
    "negative-infinity": -math.inf,
    "nan": math.nan,
}
"""The real each non-finite term denotes."""


class StructureEncodingError(ValueError):
    """A statement holds a value no structure term represents."""


@cache
def _record_classes() -> dict[str, type[dx.Model]]:
    """Every record form a structure statement can hold, by head.

    Returns
    -------
    dict[str, type[dx.Model]]
        Each record class reachable from the structure statement classes
        through field annotations and subclasses, keyed by its qualified
        name.

    Raises
    ------
    StructureEncodingError
        If two reachable classes share a qualified name, which would make a
        head ambiguous.
    """
    found: dict[str, type[dx.Model]] = {}
    pending: list[type[dx.Model]] = list(STRUCTURE_STATEMENT_TYPES)
    while pending:
        current = pending.pop()
        known = found.get(current.__qualname__)
        if known is current:
            continue
        if known is not None:
            raise StructureEncodingError(
                f"two record forms are named {current.__qualname__!r}: "
                f"{known.__module__} and {current.__module__}"
            )
        found[current.__qualname__] = current
        pending.extend(current.__subclasses__())
        for annotation in field_types(current).values():
            pending.extend(_annotation_classes(annotation))
    return found


def _annotation_classes(annotation: HeldValue) -> list[type[dx.Model]]:
    """The record classes a field annotation mentions.

    Parameters
    ----------
    annotation : HeldValue
        A resolved field annotation.

    Returns
    -------
    list[type[dx.Model]]
        The model classes it names, through unions, tuples, mappings, and
        type aliases.
    """
    if isinstance(annotation, typing.TypeAliasType):
        return _annotation_classes(annotation.__value__)
    if isinstance(annotation, type) and issubclass(annotation, dx.Model):
        return [annotation]
    found: list[type[dx.Model]] = []
    for argument in typing.get_args(annotation):
        found.extend(_annotation_classes(argument))
    return found


def _role(record: type[dx.Model], field: str) -> _Role:
    """The role of one field of a record form.

    Parameters
    ----------
    record : type[dx.Model]
        The record class.
    field : str
        The field.

    Returns
    -------
    _Role
        Its role, from the table or the defaults.
    """
    for base in record.__mro__:
        role = _ROLES.get(base.__qualname__, {}).get(field)
        if role is not None:
            return role
    if field in _METADATA_FIELDS:
        return "metadata"
    return "identifier"


def rename_identifiers[T: dx.Model](node: T, renaming: Mapping[str, str]) -> T:
    """Replace names of declarations wherever a statement refers to them.

    Parameters
    ----------
    node : dx.Model
        A statement, or a record one holds.
    renaming : Mapping[str, str]
        The new name of each qualified name to replace.

    Returns
    -------
    dx.Model
        The node with every identifier or variable field that holds a key
        holding its value instead; the node itself when none does.
    """
    record = type(node)
    changes: dict[str, HeldValue] = {}
    for field in record.__field_specs__:
        value = getattr(node, field)
        renamed = _renamed_value(
            value, renaming, _role(record, field) in ("identifier", "variable")
        )
        if renamed is not value:
            changes[field] = renamed
    return node.with_(**changes) if changes else node


def _renamed_value(
    value: HeldValue, renaming: Mapping[str, str], named: bool
) -> HeldValue:
    """One field's value under `rename_identifiers`.

    Parameters
    ----------
    value : HeldValue
        The value.
    renaming : Mapping[str, str]
        The new name of each name to replace.
    named : bool
        Whether the field's strings are names of declarations.

    Returns
    -------
    HeldValue
        The value with its names replaced; the value itself when none is.
    """
    if isinstance(value, str):
        return renaming.get(value, value) if named else value
    if isinstance(value, dx.Model):
        return rename_identifiers(value, renaming)
    if isinstance(value, tuple):
        items = tuple(_renamed_value(item, renaming, named) for item in value)
        changed = any(new is not old for new, old in zip(items, value, strict=True))
        return items if changed else value
    return value


def _is_default(record: type[dx.Model], field: str, value: HeldValue) -> bool:
    """Whether a field holds its form's default value.

    Parameters
    ----------
    record : type[dx.Model]
        The record class.
    field : str
        The field.
    value : HeldValue
        Its value.

    Returns
    -------
    bool
        True when the field has a default and the value equals it, so the
        term may omit it.
    """
    spec = record.__field_specs__[field]
    if spec.is_required:
        return False
    default = spec.make_default()
    return type(default) is type(value) and default == value


def _form_binders(form: LetExprCall, binders: frozenset[str]) -> set[str]:
    """The name a deduction's logical form binds at one application.

    Parameters
    ----------
    form : LetExprCall
        An application in a lexicon entry's logical form.
    binders : frozenset[str]
        The deduction's binder constructors.

    Returns
    -------
    set[str]
        The name in the first argument of a binder, else nothing.
    """
    if form.func in binders and form.args and isinstance(form.args[0], LetExprVar):
        return {form.args[0].name}
    return set()


def _equation_variables(equation: EquationDecl) -> set[str]:
    """The variables of one equation of a syntax declaration.

    In a syntax declaration every operation an equation can name is one of
    the declaration's own constructors, which bind already, so a bare name
    in an equation's sides is either one of them or a variable of the
    equation, and both are names the declaration binds; so is the head of a
    metavariable instance ``M[x]``.

    Parameters
    ----------
    equation : EquationDecl
        The equation.

    Returns
    -------
    set[str]
        The bare names and metavariables of its sides and the names its
        abstractions bind.
    """
    found: set[str] = set()
    pending: list[PatternSyntax] = [equation.left, equation.right]
    while pending:
        pattern = pending.pop()
        if pattern.kind in ("name", "instance") and pattern.name:
            found.add(pattern.name)
        found.update(pattern.names)
        pending.extend(pattern.args)
    return found


def theory_operation_names(module: Module) -> frozenset[str]:
    """Every name a theory of a module may give an operation.

    A theory's equations may name the operations of the theories it
    includes, which only elaboration resolves, so a bare name in a theory
    equation is read as a variable only when no theory of the module
    declares an operation of that name or renames a symbol to it. The
    module is the flat program, so imported theories count.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    frozenset[str]
        The operation names its theories declare and the targets of every
        renaming written in it.
    """
    found: set[str] = set()
    pending: list[HeldValue] = list(module.statements)
    while pending:
        value = pending.pop()
        if isinstance(value, TheoryDecl):
            found.update(operation.name for operation in value.operations)
        if isinstance(value, TheoryRenaming):
            found.update(rename.target for rename in value.renames)
        if isinstance(value, dx.Model):
            pending.extend(getattr(value, f) for f in type(value).__field_specs__)
        elif isinstance(value, tuple):
            pending.extend(value)
    return frozenset(found)


def _theory_equation_variables(
    equation: EquationDecl, operations: frozenset[str]
) -> set[str]:
    """The variables of one equation of a theory declaration.

    Parameters
    ----------
    equation : EquationDecl
        The equation.
    operations : frozenset[str]
        Every name an operation of the module's theories may have, from
        `theory_operation_names`.

    Returns
    -------
    set[str]
        The bare names of its sides that no theory of the module uses as an
        operation: each is a variable of the equation, so renaming it leaves
        the equation's meaning, and its hash, unchanged. A bare name that is
        an operation of some theory stays content.
    """
    found: set[str] = set()
    pending: list[PatternSyntax] = [equation.left, equation.right]
    while pending:
        pattern = pending.pop()
        if pattern.kind == "name" and pattern.name not in operations:
            found.add(pattern.name)
        pending.extend(pattern.args)
    return found


def _mapping_variables(mapping: ViewMappingDecl) -> set[str]:
    """The variables a view's mapping of an operation binds.

    Parameters
    ----------
    mapping : ViewMappingDecl
        The mapping.

    Returns
    -------
    set[str]
        The names an applied source ``f(x, y)`` gives the operation's
        arguments.
    """
    if mapping.source.kind != "apply":
        return set()
    return {argument.name for argument in mapping.source.args}


def _rule_variables(rule: SequentRule, atoms: frozenset[str]) -> set[str]:
    """The schematic variables of one deduction rule.

    Parameters
    ----------
    rule : SequentRule
        The rule.
    atoms : frozenset[str]
        The deduction's atoms.

    Returns
    -------
    set[str]
        Every type name in its premises and conclusion that is no atom and
        no numeral.
    """
    found: set[str] = set()
    pending: list[HeldValue] = [*rule.premises, rule.conclusion]
    while pending:
        value = pending.pop()
        if isinstance(value, TypeName):
            if value.name not in atoms and not value.name.isdigit():
                found.add(value.name)
        elif isinstance(value, dx.Model):
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
        elif isinstance(value, tuple):
            pending.extend(value)
    return found


class _Encoder:
    """Encodes one structure statement as a structure term.

    Parameters
    ----------
    environment : Mapping[str, StructureTarget]
        The module's declarations by name, for references.
    name : str
        The declaration's own name.
    data_names : bool
        Whether a free variable is a data name of the declaration, as in a
        program.
    nominal : bool
        Whether the declaration's own name is content.
    operations : frozenset[str]
        The names the module's theories give operations, which a theory
        equation's bare names are read against.
    """

    def __init__(
        self,
        environment: Mapping[str, StructureTarget],
        name: str,
        *,
        data_names: bool,
        nominal: bool,
        operations: frozenset[str] = frozenset(),
    ) -> None:
        self._environment = environment
        self._name = name
        self._data_names = data_names
        self._nominal = nominal
        self._operations = operations
        self._bound: frozenset[str] = frozenset()

    def statement(self, statement: Statement, declared: str | None) -> StructureTerm:
        """Encode a statement whose own name sits in ``declared``.

        Parameters
        ----------
        statement : Statement
            The statement, holding only this declaration's name.
        declared : str or None
            The field naming the statement, None for an export.

        Returns
        -------
        StructureTerm
            Its term.
        """
        self._bound = frozenset(self._binders(statement, declared))
        return self._record(statement, declared)

    def _binders(self, root: Statement, declared: str | None) -> set[str]:
        """Collect every name the declaration binds.

        Parameters
        ----------
        root : Statement
            The statement.
        declared : str or None
            The field naming the statement, which binds nothing.

        Returns
        -------
        set[str]
            The spellings of its binder fields and of its deductions' rule
            variables.
        """
        found: set[str] = set()
        atoms = (
            frozenset(root.atoms) if isinstance(root, DeductionDecl) else frozenset()
        )
        binders = (
            frozenset(root.binders) if isinstance(root, DeductionDecl) else frozenset()
        )
        pending: list[tuple[HeldValue, bool]] = [(root, True)]
        while pending:
            value, top = pending.pop()
            if isinstance(value, SequentRule):
                found |= _rule_variables(value, atoms)
            if isinstance(value, LetExprCall):
                found |= _form_binders(value, binders)
            if isinstance(root, SyntaxDecl) and isinstance(value, EquationDecl):
                found |= _equation_variables(value)
            if isinstance(root, TheoryDecl) and isinstance(value, EquationDecl):
                found |= _theory_equation_variables(value, self._operations)
            if isinstance(value, ViewMappingDecl):
                found |= _mapping_variables(value)
            if isinstance(value, dx.Model):
                record = type(value)
                for field in record.__field_specs__:
                    held = getattr(value, field)
                    if top and field == declared:
                        continue
                    if _role(record, field) == "binder" or (
                        field == _DECLARED_FIELD.get(cast(type[Statement], record))
                    ):
                        found.update(_strings(held))
                    pending.append((held, False))
            elif isinstance(value, tuple):
                pending.extend((item, False) for item in value)
            elif isinstance(value, dict):
                pending.extend((item, False) for item in value.values())
        return found

    def _record(self, value: dx.Model, declared: str | None = None) -> TermNode:
        """Encode one record.

        Parameters
        ----------
        value : dx.Model
            The record.
        declared : str or None
            The field holding the declaration's own name, set only for the
            statement itself.

        Returns
        -------
        TermNode
            Its term.

        Raises
        ------
        StructureEncodingError
            If the record's form is not one a structure statement can hold.
        """
        record = type(value)
        if _record_classes().get(record.__qualname__) is not record:
            raise StructureEncodingError(
                f"{record.__module__}.{record.__qualname__} is not a record form "
                "of a structure statement"
            )
        fields: list[TermField] = []
        metadata: list[TermField] = []
        for field in record.__field_specs__:
            held = getattr(value, field)
            if _is_default(record, field, held):
                continue
            if field == declared:
                role: _Role = "declared"
            elif field == _DECLARED_FIELD.get(cast(type[Statement], record)):
                role = "binder"
            else:
                role = _role(record, field)
            term = TermField(label=field, value=self._value(held, role))
            (metadata if role == "metadata" else fields).append(term)
        return TermNode(
            head=record.__qualname__, fields=tuple(fields), metadata=tuple(metadata)
        )

    def _value(self, value: HeldValue, role: _Role) -> StructureTerm:
        """Encode one field value under its role.

        Parameters
        ----------
        value : HeldValue
            The value.
        role : _Role
            The field's role.

        Returns
        -------
        StructureTerm
            Its term.

        Raises
        ------
        StructureEncodingError
            If the value is of a type no structure term represents, or a
            mapping key is not text.
        """
        if value is None:
            return TermNone()
        if isinstance(value, bool):
            return TermBool(value=value)
        if isinstance(value, int):
            return TermInt(value=value)
        if isinstance(value, float):
            if math.isnan(value):
                return TermNonFinite(value="nan")
            if math.isinf(value):
                return TermNonFinite(
                    value="infinity" if value > 0 else "negative-infinity"
                )
            return TermReal(value=value)
        if isinstance(value, str):
            return self._string(value, role)
        if isinstance(value, tuple):
            return TermSequence(items=tuple(self._value(item, role) for item in value))
        if isinstance(value, dict):
            entries: list[TermEntry] = []
            for key in sorted(value):
                if not isinstance(key, str):
                    raise StructureEncodingError(f"mapping key {key!r} is not text")
                entries.append(TermEntry(key=key, value=self._value(value[key], role)))
            return TermMapping(entries=tuple(entries))
        if isinstance(value, dx.Model):
            return self._record(value)
        raise StructureEncodingError(
            f"a value of type {type(value).__qualname__} has no structure term"
        )

    def _string(self, value: str, role: _Role) -> StructureTerm:
        """Encode one string under its role.

        Parameters
        ----------
        value : str
            The string.
        role : _Role
            Its role.

        Returns
        -------
        StructureTerm
            The term the role gives it.
        """
        if role == "declared":
            return TermText(value=value) if self._nominal else TermSelf()
        if role == "binder":
            return TermBinder(spelling=value)
        if role in ("literal", "metadata"):
            return TermText(value=value)
        if value in self._bound:
            return TermName(spelling=value, bound=True)
        target = self._environment.get(value)
        if target is not None:
            return TermRef(target=target)
        if (
            role == "variable"
            and self._data_names
            and value
            and not any(character.isspace() for character in value)
        ):
            return TermName(spelling=value)
        return TermText(value=value)


def _strings(value: HeldValue) -> list[str]:
    """The strings directly in a binder field.

    Parameters
    ----------
    value : HeldValue
        A string, an optional string, or a tuple of them.

    Returns
    -------
    list[str]
        The strings.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, tuple):
        return [item for item in value if isinstance(item, str)]
    return []


def _declared_names(statement: Statement) -> tuple[str, ...]:
    """The names a structure statement declares.

    Parameters
    ----------
    statement : Statement
        The statement.

    Returns
    -------
    tuple[str, ...]
        Its names; empty for an export.
    """
    field = _DECLARED_FIELD.get(type(statement))
    if field is None:
        return ()
    held = getattr(statement, field)
    return tuple(held) if isinstance(held, tuple) else (cast(str, held),)


def split_statement(statement: Statement) -> tuple[Statement, ...]:
    """One statement per name a structure statement declares.

    Parameters
    ----------
    statement : Statement
        A structure statement.

    Returns
    -------
    tuple[Statement, ...]
        The statement itself, or, for a statement declaring several
        independent names, one copy per name.
    """
    if type(statement) in _MULTI_NAME:
        names = _declared_names(statement)
        if len(names) > 1:
            return tuple(statement.with_(names=(name,)) for name in names)
    return (statement,)


class StructureLayer(ValueModel):
    """A module's structure declarations with the names their references use.

    Parameters
    ----------
    structures : tuple of StructureDecl
        The declarations, in source order.
    names : Mapping[StructureTarget, str]
        The name each referenced declaration has in the module.
    """

    structures: tuple[StructureDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    names: Mapping[StructureTarget, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )


def structure_layer(module: Module, *, module_name: str) -> StructureLayer:
    """Encode a module's structure statements as structure declarations.

    Parameters
    ----------
    module : Module
        The parsed module.
    module_name : str
        The name every identity derives from.

    Returns
    -------
    StructureLayer
        One declaration per declared name of every structure statement, in
        source order, and the names of everything they refer to.

    Raises
    ------
    StructureEncodingError
        If a statement holds a value no structure term represents.
    """
    items: list[tuple[Statement, StructureKind, str]] = []
    exports = 0
    for statement in module.statements:
        kind = _KINDS.get(type(statement))
        if kind is None:
            continue
        for single in split_statement(statement):
            if kind == "export":
                items.append((single, kind, str(exports)))
                exports += 1
            else:
                items.append((single, kind, _declared_names(single)[0]))
    counts: dict[str, int] = {}
    for _, kind, name in items:
        if kind != "export":
            counts[name] = counts.get(name, 0) + 1
    occurrences: dict[tuple[str, str], int] = {}
    identities: list[tuple[Statement, StructureKind, str, int]] = []
    for statement, kind, name in items:
        occurrence = occurrences.get((kind, name), 0)
        occurrences[(kind, name)] = occurrence + 1
        identities.append((statement, kind, name, occurrence))
    environment: dict[str, StructureTarget] = {}
    names: dict[StructureTarget, str] = {}
    for statement, kind, name, occurrence in identities:
        if kind != "export" and counts[name] == 1:
            identity = StructureDecl.identity(module_name, kind, name, occurrence)
            environment[name] = identity
    names.update({target: name for name, target in environment.items()})
    operations = theory_operation_names(module)
    structures: list[StructureDecl] = []
    order = 0
    for statement, kind, name, occurrence in identities:
        encoder = _Encoder(
            environment,
            name,
            data_names=isinstance(statement, ProgramDecl),
            nominal=kind in NOMINAL_KINDS,
            operations=operations,
        )
        term = encoder.statement(statement, _DECLARED_FIELD.get(type(statement)))
        structures.append(
            StructureDecl(
                id=StructureDecl.identity(module_name, kind, name, occurrence),
                kind=kind,
                name=name,
                term=term,
                order=order if kind == "export" else None,
            )
        )
        if kind == "export":
            order += 1
    return StructureLayer(structures=tuple(structures), names=names)


class _Decoder:
    """Decodes structure terms back to statements.

    Parameters
    ----------
    names : Mapping[StructureTarget, str]
        The name of every declaration a reference may denote.
    """

    def __init__(self, names: Mapping[StructureTarget, str]) -> None:
        self._names = names
        self._self = ""

    def declaration(self, structure: StructureDecl) -> Statement:
        """Decode one structure declaration.

        Parameters
        ----------
        structure : StructureDecl
            The declaration.

        Returns
        -------
        Statement
            The statement it encodes.

        Raises
        ------
        StructureEncodingError
            If the term is not a statement record, names an unknown form or
            field, or refers to a declaration with no known name.
        """
        self._self = structure.name
        decoded = self._value(structure.term)
        if not isinstance(decoded, Statement):
            raise StructureEncodingError(
                f"structure {structure.kind} {structure.name!r} does not encode a "
                "statement"
            )
        return decoded

    def _value(self, term: StructureTerm) -> HeldValue:
        """Decode one term.

        Parameters
        ----------
        term : StructureTerm
            The term.

        Returns
        -------
        HeldValue
            The value it encodes.

        Raises
        ------
        StructureEncodingError
            If a record form or field is unknown, a record refuses its fields,
            or a reference has no name.
        """
        if isinstance(term, TermNone):
            return None
        if isinstance(term, TermBool | TermInt | TermReal | TermText):
            return term.value
        if isinstance(term, TermNonFinite):
            return _NON_FINITE[term.value]
        if isinstance(term, TermBinder | TermName):
            return term.spelling
        if isinstance(term, TermSelf):
            return self._self
        if isinstance(term, TermRef):
            name = self._names.get(term.target)
            if name is None:
                raise StructureEncodingError(
                    f"structure term refers to {term.target}, which has no name"
                )
            return name
        if isinstance(term, TermSequence):
            return tuple(self._value(item) for item in term.items)
        if isinstance(term, TermMapping):
            return {entry.key: self._value(entry.value) for entry in term.entries}
        record = _record_classes().get(term.head)
        if record is None:
            raise StructureEncodingError(f"unknown record form {term.head!r}")
        arguments: dict[str, HeldValue] = {}
        for field in (*term.fields, *term.metadata):
            if field.label not in record.__field_specs__:
                raise StructureEncodingError(
                    f"record form {term.head!r} has no field {field.label!r}"
                )
            arguments[field.label] = self._value(field.value)
        factory = cast(Callable[..., dx.Model], record)
        try:
            return factory(**arguments)
        except (dx.ValidationError, TypeError, ValueError) as error:
            raise StructureEncodingError(
                f"record form {term.head!r} does not accept its fields: {error}"
            ) from error


def decode_structures(layer: StructureLayer) -> tuple[Statement, ...]:
    """The statements a structure layer encodes, in order.

    Parameters
    ----------
    layer : StructureLayer
        The declarations and the names their references use.

    Returns
    -------
    tuple[Statement, ...]
        One statement per declaration.

    Raises
    ------
    StructureEncodingError
        If a term does not decode.
    """
    decoder = _Decoder(layer.names)
    return tuple(decoder.declaration(item) for item in layer.structures)


def module_structure_layer(module: QiecModule) -> StructureLayer:
    """A checked module's structure layer, with names read from the module.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    StructureLayer
        Its structure declarations, and the name of each.
    """
    return StructureLayer(
        structures=module.structures,
        names={item.id: item.name for item in module.structures},
    )


def structured_module(source: Module, layer: StructureLayer) -> Module:
    """A module whose structure statements are read from a structure layer.

    Parameters
    ----------
    source : Module
        The module the layer encodes, for the statements the layer does not
        record and for their order.
    layer : StructureLayer
        Its structure layer.

    Returns
    -------
    Module
        The module with every structure statement replaced by the
        statements its declarations decode to, in place; a statement that
        declares several names becomes one statement per name.

    Raises
    ------
    StructureEncodingError
        If the layer does not record exactly the module's structure
        statements in order.
    """
    decoded = iter(decode_structures(layer))
    statements: list[Statement] = []
    for statement in source.statements:
        if type(statement) not in _KINDS:
            statements.append(statement)
            continue
        for single in split_statement(statement):
            replacement = next(decoded, None)
            if replacement is None or type(replacement) is not type(single):
                raise StructureEncodingError(
                    "the structure layer does not record the module's structure "
                    f"statement at line {single.line}"
                )
            statements.append(replacement)
    if next(decoded, None) is not None:
        raise StructureEncodingError(
            "the structure layer records more statements than the module has"
        )
    return source.with_(statements=tuple(statements))


__all__ = [
    "NOMINAL_KINDS",
    "STRUCTURE_STATEMENT_TYPES",
    "StructureEncodingError",
    "StructureLayer",
    "StructureStatement",
    "decode_structures",
    "module_structure_layer",
    "split_statement",
    "structure_layer",
    "structured_module",
]
