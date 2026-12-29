"""Elaboration of the module language: signatures, functors, sealing, sharing.

The module language is elaborated following F-ing modules
[@rossberg2014fing]: a signature is an existential over its abstract
families, ascription is a coercion witnessed by generated code, sharing
instantiates the existential, and a functor is a function from a
parameter's existential to the body's. Modules are second class, so the
layer is then interpreted away statically [@elsman2018static]: every
module expression is evaluated to a module *identity*, and every name
resolves to a declaration of the flat program.

`ModuleSystem` does both. It checks every region of every file (a module
or signature body, a computation with module parameters) in the scope
around it, evaluates module expressions to `ModuleValue`\\ s, matches
modules against signatures, and *realizes* each name: a module's own
declaration is the flat-program declaration of its instance; an item of a
functor parameter or of a sealed module is, in the checking program, a
fresh declaration that only the signature describes (a skolem), and in the
run-time program the argument's or the sealed module's own declaration.

Generic code is checked once, at skolem arguments; each application is the
functor's body walked again with its parameters substituted. An
application of an applicative functor is identified by the functor and its
arguments, so ``F(X)`` written twice is one module; an application of a
generative one (see `quivers.dsl.modules.generativity`) is identified by
where it happens as well.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from functools import cached_property
from typing import Literal, TypeAlias

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    ITEM_SORT,
    MODULE_STATEMENT_TYPES,
    OptionName,
    QiecBinder,
    QiecEffectBinder,
    QiecEffectDecl,
    QiecIndexBinder,
    QiecInterpretationDecl,
    QiecTypeBinder,
    QiecFiniteKind,
    QiecTypeKind,
    QiecFunctionType,
    QiecProductType,
    QiecFamilyConstructor,
    DeductionBound,
    DeductionDecl,
    DeductionView,
    DataSlot,
    DeductionItemConstructor,
    DeductionSignatureDecl,
    Module,
    QiecUserIndexSort,
    AlphabetSpec,
    RelationSpec,
    ObjectDecl,
    TypeEnumSet,
    TypeFromExpr,
    TypeAbstractAlphabet,
    DeductionSpec,
    TypeName,
    ExportDecl,
    LetExprCall,
    LetExprNode,
    LetExprVar,
    ObjectEffectApply,
    QiecCallComputation,
    QiecComputationDecl,
    QiecComputationSpec,
    QiecFamilyDecl,
    QiecFamilySpec,
    QiecAnnotatedValue,
    QiecBindComputation,
    QiecConstructorValue,
    QiecPureBinding,
    LawDecl,
    LetExprBool,
    LetExprUnit,
    LetExprLiteral,
    LetExprString,
    QiecIndexApplication,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecStaticArgument,
    QiecTypeApplication,
    TEXT_FIELD,
    QiecTypeExpr,
    QiecTypeName,
    QiecIndexDecl,
    Statement,
    SyntaxDecl,
    CallStep,
    MarginalizeStep,
    MorphismParam,
    ObjectParam,
    ScalarParam,
    MorphismDecl,
    ObserveStep,
    ProgramDecl,
    ProgramSpec,
    DistributionSpec,
    QiecDistributionDecl,
    ProgramStep,
    QiecEffectRow,
    QiecReturnComputation,
    QiecValueParameter,
    SampleStep,
    ScoreStep,
    SemiringDecl,
)
from quivers.dsl._bound_certificates import SlotNames, certificate_slots
from quivers.dsl.bound_folds import (
    CARRIER,
    FOLD_MEMBER,
    fold_cases,
    fold_name,
    fold_parameters,
    has_fold,
    signature_probe,
)
from quivers.dsl.compiler._deduction_presentation import DeductionPresentationError
from quivers.dsl.compiler._options import get_program_effects
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.ast_nodes.experiments import ExperimentDecl
from quivers.dsl.ast_nodes.testing import TestDecl, TestInstance
from quivers.dsl.ast_nodes.theories import TheoryDecl, ViewDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.deduction_schemata import USES_OPTION
from quivers.dsl.deduction_reification import is_fixed_sort, sort_data_key
from quivers.dsl.deduction_symbols import (
    DeductionSymbols,
    deduction_signature_symbols,
    owned_types,
)
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.let_expr_traversal import walk_let_expr
from quivers.dsl.modules.errors import ModuleError, SourceLocation, module_error
from quivers.dsl.modules.generativity import PROGRAM_INSTANCES, allocation
from quivers.dsl.modules.generic_uses import (
    DeductionRequirement,
    infer_requirements,
    render_slots,
)
from quivers.dsl.modules.graph import LoadedModule, ModuleGraph, load_source
from quivers.dsl.modules.identity import (
    AppliedModule,
    HoleModule,
    ModuleArgument,
    ModuleIdentity,
    NestedModule,
    ParameterModule,
    SealedModule,
    StatedSignature,
    flat_name,
    module_display,
)
from quivers.dsl.modules.interface import (
    InterfaceEntry,
    ModuleInterface,
    WithheldName,
)
from quivers.dsl.modules.loader import ModuleSource
from quivers.dsl.modules.linking import linked_identity, unfilled
from quivers.dsl.ast_nodes.module import ScopeSpelling, Spellings, WrittenName
from quivers.dsl.modules.type_objects import type_initializer
from quivers.dsl.modules.signature_laws import (
    LawName,
    LawNameRole,
    SignatureLawText,
    implies,
)
from quivers.dsl.modules.theory_signatures import (
    STATED_NAME,
    StatedSource,
    state_theory,
    state_view,
    unstatable,
)
from quivers.dsl.theories import TheoryError, TheoryLayer
from quivers.dsl.theories.presentation import operations_of, sorts_of
from quivers.dsl.theories.values import TheoryValue
from quivers.dsl.modules.resolve import (
    CheckedModule,
    ModuleScope,
    Resolution,
    Symbol,
    check_module,
    check_region,
    file_scope,
    resolve_occurrence,
)
from quivers.dsl.parser._registry import NameUse, NameView, _Tree
from quivers.dsl.parser.core import walk_statements
from quivers.dsl.parser.module_language import walk_signature_law
from quivers.dsl.ast_nodes.notation import NotationDecl, OpenNotationDecl
from quivers.dsl.notation.scoping import ModuleNotations, scope_statement, scope_test
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.parser.qiec import _walk_type
from quivers.dsl.parser.scopes import CONSTRUCTOR_KINDS, FileNames, Region
from quivers.dsl.parser.scopes import top_level_statements as top_level
from quivers.qiec._deduction_witness import CERTIFICATE
from quivers.qiec.names import (
    MODULE_SEPARATOR,
    local_segment,
    member_name,
    module_qualified,
    split_member,
    split_module,
)
from quivers.qiec.foreign import KernelSemiring
from quivers.qiec.types import as_stored, render_static
from quivers.qiec.abstract_families import representative_name
from quivers.qiec._json import JsonValue
from quivers.dsl.deduction_interface import (
    DEDUCTION_INTERFACE,
    WEIGHT_SORT,
    InterfaceMember,
    MemberFunctionType,
    MemberProductType,
    MemberType,
    MemberTypeVariable,
    NamedMemberType,
    admits_witnesses,
    interface_members,
)
from quivers.dsl.semirings.instances import (
    ALGEBRAS,
    CARRIERS,
    LOG_SEMIRING,
    SemiringError,
    kernel_of,
)

__all__: list[str] = []

type Mode = Literal["runtime", "checking"]
"""Which flat program a name is realized for.

The *checking* program gives the abstract items of functor parameters and
sealed modules declarations of their own, so generic and client code is
checked against signatures alone; the *run-time* program realizes them by
the modules that implement them.
"""

MODULE_LANGUAGE_KINDS = frozenset(
    {
        "module_decl",
        "signature_decl",
        "implicit_decl",
        "alphabet_spec",
        "relation_spec",
        "family_spec",
        "computation_spec",
        "deduction_spec",
        "program_spec",
        "distribution_spec",
        "module_spec",
        "signature_include",
    }
)
"""Statement kinds elaboration consumes rather than walks into the program."""

SIGNATURE_KINDS = frozenset({"signature", "theory"})
"""The kinds of a declaration that states a signature."""

MODULE_KINDS = frozenset({"module", "model"})
"""The kinds of a declaration whose members code names below it."""

_MODULE_PARAMETER_KINDS = frozenset(
    {"qiec_module_parameter", "qiec_implicit_module_parameter"}
)

_SPECIFICATION_FORMS: Mapping[str, ItemForm] = {
    "alphabet_spec": "alphabet",
    "relation_spec": "relation",
    "family_spec": "abstract",
    "computation_spec": "value",
    "deduction_spec": "deduction",
    "program_spec": "program",
    "distribution_spec": "distribution",
    "module_spec": "module",
}
"""The statements that state a signature item by its kind, type, or header."""

_SPECIFICATION_WHATS: Mapping[str, str] = {
    "family_spec": "a family without constructors",
    "computation_spec": "a computation without a body",
    "deduction_spec": "a deduction without rules",
    "program_spec": "a program without a body",
    "distribution_spec": "a distribution without a density",
    "module_spec": "a module without a body",
}
"""The specification statements a module body refuses, as people read them."""

_IGNORED_FIELDS = frozenset({"line", "col", "docs"})

_DEDUCTION_STATEMENTS = frozenset({"deduction_decl", "deduction_signature_decl"})
"""Statements a ``Deduction extends S`` signature reads."""

PROGRAM_VALUE = "#value"
"""Suffix of the postulate a specified program's skolem returns the value of."""

PROGRAM_RESULT = "result"
"""The variable a program skolem or witness binds the specified value to."""

PROGRAM_DRAWN = "drawn"
"""The variable a program witness binds the matched program's value to."""

ALL_PROGRAM_EFFECTS = frozenset({"Sample", "Score", "Marginal"})
"""What a program may perform when nothing bounds its effects."""

_STEP_EFFECTS: tuple[tuple[type[ProgramStep], str], ...] = (
    (SampleStep, "Sample"),
    (ObserveStep, "Score"),
    (ScoreStep, "Score"),
    (MarginalizeStep, "Marginal"),
)
"""The program effect each kind of step performs."""

_INTERFACE_EFFECTS: Mapping[str, str] = {"Random": "Sample", "Score": "Score"}
"""The program effect a computation's request of each interface performs."""

_RESOLUTION_DEPTH = 32
"""How deep implicit resolution may nest before it is refused as unbounded."""

MODULE_MARK = "@module"
"""Prefix of the name a token reads as when it names a whole module."""

TYPE_MARK = "@type"
"""Prefix of the name a token reads as when it names a type alias."""

_ABSTRACT_NAME = re.compile(r"[A-Za-z0-9_.]#[A-Za-z_][A-Za-z0-9_]*:|:>")


def mentions_abstract_item(text: str) -> bool:
    """Whether a diagnostic names an abstract item of the checking program.

    The abstract items of a functor parameter are named ``F#W:item`` and
    those of a sealed module ``(M:>S)#site:item``; a generative
    application's own declarations (``F(A)#site:item``) are not abstract.

    Parameters
    ----------
    text : str
        A diagnostic message.

    Returns
    -------
    bool
        Whether it names one.
    """
    return _ABSTRACT_NAME.search(text) is not None


_ABSTRACT_OPENING = re.compile(
    r"\((\([^()]*:>[^()]*\)#[A-Za-z0-9_./]+)\)(?:\.[A-Za-z_][A-Za-z0-9_]*)+:"
    r"|(\([^()]*:>[^()]*\)#[A-Za-z0-9_./]+|[A-Za-z0-9_.]+#[A-Za-z_][A-Za-z0-9_]*):"
)


def abstract_openings(text: str) -> frozenset[str]:
    """The abstractions whose items a diagnostic names.

    An abstraction is a functor parameter, whose items are named
    ``F#W:item`` and which is named ``F#W``, or a sealed module, whose
    items are named ``(M:>S)#site:item``, those of its module items
    ``((M:>S)#site).Inner:item``, and which is named ``(M:>S)#site``.
    Items of one abstraction share its families; items of two are distinct
    families that an instantiation may or may not equate.

    Parameters
    ----------
    text : str
        A diagnostic message.

    Returns
    -------
    frozenset[str]
        The names of the abstractions it names an item of.
    """
    return frozenset(
        match.group(1) or match.group(2) for match in _ABSTRACT_OPENING.finditer(text)
    )


SITE_SEPARATOR = "/"
"""What separates a binding's display from the index of an inner site.

A binding's module expression stamps its generative applications and its
sealings in the order they are written, outermost first: the whole
expression is stamped with the binding's display, and each one inside it
with the display, this separator, and its index from 1.
"""

PROBE_SITE = "match"
"""Prefix of the site of a signature match's probe, before its index."""

BINDER_ITEM = "type"
"""The item a static type binder of a computation template is named by."""


def _top_level(text: str, separator: str) -> list[int]:
    """The offsets of ``separator`` in ``text`` outside every parenthesis.

    A quoted member (`quivers.qiec.names.quoted_member_name`) is read as a
    whole, so nothing inside its quotes is found or counted.

    Parameters
    ----------
    text : str
        A module display or a flat name.
    separator : str
        The text to find.

    Returns
    -------
    list[int]
        Each offset, in order.
    """
    found: list[int] = []
    depth = 0
    index = 0
    while index < len(text):
        if text[index] == '"':
            index += 1
            while index < len(text) and text[index] != '"':
                index += 2 if text[index] == "\\" else 1
            index += 1
            continue
        if depth == 0 and text.startswith(separator, index):
            found.append(index)
            if separator == "(":
                depth += 1
            index += len(separator)
            continue
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        index += 1
    return found


def _last_segment(path: str) -> str:
    """The last top-level dotted segment of a module display.

    Parameters
    ----------
    path : str
        A module display.

    Returns
    -------
    str
        What follows its last top-level ``.``, or the whole display.
    """
    dots = _top_level(path, ".")
    return path[dots[-1] + 1 :] if dots else path


def _enclosed(display: str) -> bool:
    """Whether a display is one parenthesized whole, ``(...)``.

    Parameters
    ----------
    display : str
        A module display.

    Returns
    -------
    bool
        Whether its first parenthesis closes at its last character.
    """
    if not display.startswith("("):
        return False
    depth = 0
    for index, character in enumerate(display):
        depth += {"(": 1, ")": -1}.get(character, 0)
        if depth == 0:
            return index == len(display) - 1
    return False


def _abstraction(display: str) -> bool:
    """Whether a display names a functor parameter, a sealing, or a module in one.

    Parameters
    ----------
    display : str
        A module display.

    Returns
    -------
    bool
        Whether the module is known by a signature alone: a parameter
        ``F#W``, a sealing ``(M:>S)#site``, or a module item of either.
    """
    marks = _top_level(display, "#")
    if marks:
        left = display[: marks[-1]]
        return _sealing(left) is not None or not left.endswith(")")
    dots = _top_level(display, ".")
    if dots:
        return _abstraction(display[: dots[-1]])
    return _enclosed(display) and _abstraction(display[1:-1])


def _sealing(display: str) -> tuple[str, str] | None:
    """The module and the signature of a sealing ``(M:>S)``.

    Parameters
    ----------
    display : str
        The text before a sealing's ``#site``.

    Returns
    -------
    tuple[str, str] | None
        The sealed module's display and the signature's, or None when
        ``display`` is not one parenthesized sealing.
    """
    if not _enclosed(display):
        return None
    inner = display[1:-1]
    seals = _top_level(inner, ":>")
    if len(seals) != 1:
        return None
    return inner[: seals[0]], inner[seals[0] + 2 :]


def written_module(display: str, scope: ScopeSpelling | None = None) -> str:
    """How source spells the module a display names.

    A scope that names the module writes it as it names it: by its own
    name for a module it declares or binds, by an import's alias or path,
    by a module parameter, and empty for the module whose items it
    declares. A module the scope does not name is spelled from its parts:
    a source module by its name, a functor's parameter ``F#W`` by the
    parameter ``W``, an application ``F(A,B)``, generative or not, by
    ``F(A, B)`` with each part spelled so, and a sealing ``(M:>S)#site``
    by the binding it is the whole expression of, or by ``(M :> S)`` when
    it is written inside a larger expression (its site then carries an
    index, see `SITE_SEPARATOR`) or is a signature match's probe. A nested
    module extends its parent's spelling, and a parenthesized parent
    ``(X#site).Inner`` is spelled as ``X#site`` is.

    Parameters
    ----------
    display : str
        A module display, as `module_display` renders an identity.
    scope : ScopeSpelling | None
        The scope the module is written in; None to spell it from its
        parts alone.

    Returns
    -------
    str
        Its spelling, empty for the scope's own module.
    """
    if scope is not None:
        named = scope.module(display)
        if named is not None:
            return named
    marks = _top_level(display, "#")
    if not marks:
        if _enclosed(display):
            return written_module(display[1:-1], scope)
        opening = _top_level(display, "(")
        dots = _top_level(display, ".")
        if dots and (not opening or dots[-1] > opening[-1]):
            parent = display[: dots[-1]]
            if opening or (scope is not None and scope.module(parent) is not None):
                return _member_path(
                    written_module(parent, scope), display[dots[-1] + 1 :]
                )
        if not opening:
            return _last_segment(display)
        head, arguments = display[: opening[0]], display[opening[0] + 1 : -1]
        commas = [-1, *_top_level(arguments, ","), len(arguments)]
        parts = [
            written_module(arguments[start + 1 : stop], scope)
            for start, stop in zip(commas, commas[1:], strict=False)
        ]
        functor = written_module(head, scope) or _last_segment(head)
        return f"{functor}({', '.join(parts)})"
    left, right = display[: marks[-1]], display[marks[-1] + 1 :]
    sealing = _sealing(left)
    if sealing is not None:
        module, signature = sealing
        if right.startswith(PROBE_SITE) or SITE_SEPARATOR in right:
            return f"({written_module(module, scope)} :> {_last_segment(signature)})"
        return _last_segment(right)
    if left.endswith(")"):
        return written_module(left, scope)
    return right


def _member_path(module: str, member: str) -> str:
    """A member written below a module's spelling.

    Parameters
    ----------
    module : str
        The module's spelling, empty for a scope's own module.
    member : str
        The member.

    Returns
    -------
    str
        ``module.member``, or the member alone below an empty spelling.
    """
    return f"{module}.{member}" if module else member


SLOT_POSITION = "."
"""What separates an atom from a slot's position in an open slot class's name."""


def slot_class(family: str, symbol: str, position: int) -> str:
    """The name of the abstract type of an open class of deduction slots.

    A class is a set of slots of a deduction signature that its rules
    connect by shared variables, whose sort only an extension fixes
    (`quivers.dsl.deduction_reification.slot_classes`). It is named by its
    first slot, in the order the signature declares its atoms.

    Parameters
    ----------
    family : str
        The item family of the deduction parameter, ``F#D:Item``.
    symbol : str
        The atom of the class's first slot.
    position : int
        That slot's position among the atom's, from 1.

    Returns
    -------
    str
        ``F#D:Item#symbol.position``.
    """
    return f"{family}#{symbol}{SLOT_POSITION}{position}"


def written_item(name: str, scope: ScopeSpelling | None = None) -> str:
    """How source spells a flat-program name of an item.

    The item's path as the use site's scope reaches it: bare when the
    scope declares the item, or a region around it does with no inner
    declaration of the name, or an import list or an open brings it in;
    otherwise its module written as the scope names it (`written_module`)
    and the item below it. A generated member ``G.Item`` is written
    through its head ``G`` likewise. The items of a functor parameter,
    named ``F#W:item``, are spelled ``W.item`` where the scope gives them
    no other spelling, and those of a sealed module ``(M:>S)#site:item``
    through the module's spelling, ``P.item`` for ``module P = M :> S``.
    A static type binder ``T`` of a computation template, named
    ``template#T:type``, is spelled ``T``; and the abstract type of an
    open class of a deduction parameter's slots, which source cannot
    spell, is described by the class's first slot (`slot_class`), ``the
    type of slot 1 of D.span``. A name with no module part, a root
    module's item or a builtin, is returned unchanged.

    Parameters
    ----------
    name : str
        A flat-program name.
    scope : ScopeSpelling | None
        The record of the scope the name is written in (`ScopeSpelling`);
        None to spell it from its module's parts alone.

    Returns
    -------
    str
        The name as source spells it.
    """
    separators = _top_level(name, MODULE_SEPARATOR)
    if not separators:
        return name
    display, item = name[: separators[-1]], name[separators[-1] + 1 :]
    if not item:
        return name
    if _abstraction(display):
        if item == BINDER_ITEM:
            return written_module(display, scope)
        _, mark, slot = item.partition("#")
        symbol, _, position = slot.rpartition(SLOT_POSITION)
        if mark and symbol.isidentifier() and position.isdigit():
            return (
                f"the type of slot {position} of "
                f"{_member_path(written_module(display, scope), symbol)}"
            )
    if scope is not None:
        bare = scope.item(name)
        if bare is not None:
            return bare
        head, dot, rest = item.partition(".")
        if dot:
            bare = scope.item(module_qualified(display, head))
            if bare is not None:
                return f"{bare}.{rest}"
    return _member_path(written_module(display, scope), item)


def written_text(
    text: str, spell: Callable[[str], str], spellings: Spellings | None
) -> str:
    """A message with each flat name in it written by a spelling.

    A flat name qualified by its module is spelled as no source spells
    one: an item the program's record lists, or a name qualified by a
    module parameter it lists (`Spellings.parameters`), whose items no
    region declares. Each occurrence of either is that item.

    Parameters
    ----------
    text : str
        The message.
    spell : Callable[[str], str]
        How a flat name is written.
    spellings : Spellings | None
        The program's scope spellings, which list its flat names.

    Returns
    -------
    str
        The message.
    """
    if spellings is None or ":" not in text:
        return text
    listed = sorted(
        (name for name in spellings.qualified_names() if name in text),
        key=len,
        reverse=True,
    )
    parameters = sorted(
        (display for display in spellings.parameters() if f"{display}:" in text),
        key=len,
        reverse=True,
    )
    named = [
        *map(re.escape, listed),
        *(rf"{re.escape(display)}:[A-Za-z_]\w*(?:\.\w+)*" for display in parameters),
    ]
    if not named:
        return text
    return re.sub(
        rf"(?<![\w.#])(?:{'|'.join(named)})(?!:?\w|#)",
        lambda match: spell(match.group()),
        text,
    )


def written_refusal(
    error: QiecDiagnosticError | CompileError, spellings: Spellings | None
) -> str:
    """A refusal's message, each name written as its line's scope writes it.

    Every reporter of a refusal of a flat program writes it here, so a
    refusal names an item as the source at the refused use would
    (`written_item` with the `ScopeSpelling` of the refusal's line):
    bare where the scope reaches it bare, and otherwise through the
    shortest path the scope has to its module. The names a QIEC refusal
    mentions are written from its phrase, and those a message holds as
    text by `written_text`. A refusal in generic code that names an item
    of one application of it ends with that application, since the names
    alone read the same at every one.

    Parameters
    ----------
    error : QiecDiagnosticError | CompileError
        The refusal, at a flat line.
    spellings : Spellings | None
        The program's scope spellings (`Module.spellings`); None for a
        module read alone, whose names are written from their modules'
        parts.

    Returns
    -------
    str
        The message.
    """
    render: Callable[[Callable[[str], str]], str] = (
        error.written
        if isinstance(error, QiecDiagnosticError)
        else lambda _spell: error.message
    )
    return _written_message(render, error.line, spellings)


def written_message(text: str, line: int, spellings: Spellings | None) -> str:
    """A message about a flat line, each name written as its scope writes it.

    What `written_refusal` does for a compile error, for a message that is
    not raised as one: a test's, or a report of a run.

    Parameters
    ----------
    text : str
        The message, with names as they are stored.
    line : int
        The flat line it concerns, or 0 for none.
    spellings : Spellings | None
        The program's scope spellings; None for a module read alone.

    Returns
    -------
    str
        The message.
    """
    return _written_message(lambda _spell: text, line, spellings)


def name_writer(spellings: Spellings | None) -> Callable[[str, int], str]:
    """How a program's reports write a name at a flat line.

    Parameters
    ----------
    spellings : Spellings | None
        The program's scope spellings; None for a module read alone.

    Returns
    -------
    Callable[[str, int], str]
        `written_item` in the scope of the line, given the stored name and
        the line, 0 for a report with no line.
    """

    def write(name: str, line: int) -> str:
        return written_item(name, None if spellings is None else spellings.at(line))

    return write


def _written_message(
    render: Callable[[Callable[[str], str]], str],
    line: int,
    spellings: Spellings | None,
) -> str:
    """A message rendered with the names its line's scope writes.

    Parameters
    ----------
    render : Callable[[Callable[[str], str]], str]
        Renders the message, given how to write a stored name it mentions.
    line : int
        The flat line it concerns.
    spellings : Spellings | None
        The program's scope spellings.

    Returns
    -------
    str
        The message, with the names its text holds written by `written_text`
        and the application it is about, when it is about one.
    """
    scope = spellings.at(line) if spellings is not None else None
    met: list[str] = []

    def spell(name: str) -> str:
        met.append(name.rpartition(":")[0])
        return written_item(name, scope)

    message = written_text(
        render(spell),
        spell,
        spellings,
    )
    instance = next(
        (display for display in met if scope and display in scope.instances), None
    )
    if instance is None:
        return message
    return f"{message} (in the instance {written_module(instance)})"


def merged_spellings(scopes: list[ScopeSpelling]) -> Spellings:
    """One record per region from the records of its instances.

    A functor's body is one region with an instance per application and
    the generic one; their records share the region's lines and name
    different modules, so the region's record is their union, the first
    record's spelling kept where two give one name two.

    Parameters
    ----------
    scopes : list[ScopeSpelling]
        Records in the order the instances were met.

    Returns
    -------
    Spellings
        The merged records.
    """
    by_span: dict[
        tuple[int, int], tuple[dict[str, str], dict[str, str], dict[str, None]]
    ] = {}
    for scope in scopes:
        items, modules, instances = by_span.setdefault(
            (scope.first_line, scope.last_line), ({}, {}, {})
        )
        instances.update(dict.fromkeys(scope.instances))
        for entry in scope.items:
            items.setdefault(entry.flat, entry.written)
        for entry in scope.modules:
            modules.setdefault(entry.flat, entry.written)
    return Spellings(
        scopes=tuple(
            ScopeSpelling(
                first_line=first,
                last_line=last,
                items=tuple(
                    WrittenName(flat=flat, written=written)
                    for flat, written in items.items()
                ),
                modules=tuple(
                    WrittenName(flat=flat, written=written)
                    for flat, written in modules.items()
                ),
                instances=tuple(instances),
            )
            for (first, last), (items, modules, instances) in by_span.items()
        )
    )


class RegionRef(dx.Model):
    """A region of a file: its body of declarations, or the file itself.

    Attributes
    ----------
    file : ModuleIdentity
        The file's module.
    vid : str
        The region node, ``""`` for the file.
    """

    file: ModuleIdentity
    vid: str = ""


class RegionNames:
    """A region's names, read from its file's names once.

    Parameters
    ----------
    file : FileNames
        The names of the region's file.
    names : FileNames
        The names of the region.
    statements : tuple[str, ...]
        The region's statement nodes, in order.
    """

    def __init__(
        self, file: FileNames, names: FileNames, statements: tuple[str, ...]
    ) -> None:
        self.file = file
        self.names = names
        self._statements = statements

    @cached_property
    def declaring(self) -> Mapping[str, str]:
        """The statement node that declares each name.

        A name declared as a constructor and as something else has the
        statement of the other declaration; of several, the first.
        """
        found: dict[str, str] = {}
        constructors: dict[str, str] = {}
        for declared in self.names.declarations:
            table = constructors if declared.kind in CONSTRUCTOR_KINDS else found
            table.setdefault(declared.name, self._statements[declared.statement])
        return {**constructors, **found}


class Realization(dx.TaggedUnion, discriminator="kind"):
    """What a name is in a flat program."""


class NamedRealization(Realization):
    """A declaration of the flat program (or a built-in), by name.

    Attributes
    ----------
    name : str
        The flat-program name.
    """

    name: str
    kind: Literal["named"] = "named"


class TypeRealization(Realization):
    """A type a family alias stands for.

    Attributes
    ----------
    type_expr : QiecTypeExpr
        The type, already in flat names.
    binders : tuple[str, ...]
        The alias's static parameters, which an application substitutes.
    """

    type_expr: QiecTypeExpr
    binders: tuple[str, ...] = ()
    kind: Literal["type"] = "type"


ItemForm: TypeAlias = Literal[
    "abstract",
    "alphabet",
    "relation",
    "alias",
    "manifest",
    "value",
    "deduction",
    "program",
    "distribution",
    "morphism",
    "module",
    "member",
    "items",
    "provided",
]
"""How a signature states one item (see `SignatureItem`)."""


class SignatureLaw(dx.Model):
    """One ``equations`` block of a signature, with the signature declaring it.

    Attributes
    ----------
    origin : ModuleIdentity
        The signature whose body holds the block.
    vid : str
        The block's node in that signature's tree.
    """

    origin: ModuleIdentity
    vid: str


class SignatureItem(dx.Model):
    """One item of a signature.

    Attributes
    ----------
    name : str
        The item's name.
    kind : str
        Its declaration kind (``family``, ``computation``, ``effect``...).
    form : ItemForm
        How the signature states it: an abstract family, an abstract
        enumerated object, a relation interface, a family that equals a
        type, a declaration given in full, a computation given by its
        type, a deduction, a program, or a morphism given by its header, a
        nested module given by its signature, a member (a constructor) of
        a manifest family or of a deduction's items, the item family of
        ``Deduction extends S``, or a member every deduction provides
        (`quivers.dsl.deduction_interface`).
    statement : str
        The declaring statement, a node of ``origin``'s tree.
    origin : ModuleIdentity | None
        The signature whose body declares the item, when another
        signature's ``include`` brought it in; ``None`` for the
        signature's own items.
    line, column : int
        The item's location.
    """

    name: str
    kind: str
    form: ItemForm
    statement: str
    origin: ModuleIdentity | None = None
    line: int = 0
    column: int = 0


class _SharedItem(dx.Model):
    """An item a theory states and the signature's item of its name.

    Attributes
    ----------
    kept : SignatureItem
        The item the signature has.
    theory : SignatureItem
        The theory's.
    location : SourceLocation
        Where the second of them enters the signature.
    """

    kept: SignatureItem
    theory: SignatureItem
    location: SourceLocation


class _Obligation(dx.Model):
    """A deduction passed for a parameter whose generic code is not yet read.

    Attributes
    ----------
    requirer : ParameterModule
        The parameter.
    deduction : NestedModule
        The deduction passed.
    location : SourceLocation
        The application.
    prefix : str
        The match's diagnostic prefix.
    classes : tuple[str, ...]
        The open classes of the signature the deduction instantiates.
    sorts : tuple[str, ...]
        The sort it gives each, in order.
    """

    requirer: ParameterModule
    deduction: NestedModule
    location: SourceLocation
    prefix: str
    classes: tuple[str, ...] = ()
    sorts: tuple[str, ...] = ()


SharingForm: TypeAlias = Literal["family", "alphabet"]
"""The kind of item a sharing constraint fixes (see `SharingSpec`)."""


class SharingSpec(dx.Model):
    """A sharing constraint, with where it is written.

    ``with family T = U`` makes a family item equal to a type;
    ``with alphabet A = P`` makes an alphabet item the alphabet a path
    names.

    Attributes
    ----------
    name : str
        The item it fixes.
    target_vid : str
        Its right side's node: the type of a family constraint, the path
        of an alphabet constraint.
    written_in : ModuleIdentity
        The module instance whose scope the right side is read in.
    form : SharingForm
        The kind of item it fixes, as its keyword spells it.
    line, column : int
        Its location.
    """

    name: str
    target_vid: str
    written_in: ModuleIdentity
    form: SharingForm = "family"
    line: int = 0
    column: int = 0


class BoundWeights(dx.Model):
    """The semiring ``Deduction[W = I] extends S`` fixes.

    Attributes
    ----------
    instance : str
        The instance as the bound writes it.
    algebra : str
        The shipped algebra realizing it (`quivers.dsl.semirings.ALGEBRAS`).
    carrier_name : str
        The kernel type holding its elements
        (`quivers.dsl.semirings.CARRIERS`).
    """

    instance: str
    algebra: str
    carrier_name: str

    @property
    def kernel(self) -> KernelSemiring:
        """The semiring a deduction the bound admits runs in.

        Returns
        -------
        KernelSemiring
            The algebra on the carrier.
        """
        return KernelSemiring.of(ALGEBRAS[self.algebra], CARRIERS[self.carrier_name])

    @property
    def carrier(self) -> QiecTypeExpr:
        """The type of the weights.

        Returns
        -------
        QiecTypeExpr
            The kernel type holding the semiring's elements.
        """
        return QiecTypeName(name=self.carrier_name)


class _Goal(dx.Model):
    """A requirement implicit resolution is solving.

    Attributes
    ----------
    key : str
        The requirement in stored names, which tells it from every other.
    written : str
        The requirement as the call's scope writes it, for a diagnostic.
    """

    key: str
    written: str


class SignatureValue(dx.Model):
    """A signature, possibly refined by sharing constraints.

    Attributes
    ----------
    identity : ModuleIdentity
        The declaring signature (its module and name).
    items : tuple[SignatureItem, ...]
        Its items.
    constraints : tuple[SharingSpec, ...]
        The sharing constraints refining it, the included signatures'
        among them.
    laws : tuple[SignatureLaw, ...]
        Its ``equations`` blocks and those of the signatures it includes:
        laws its computations satisfy.
    deduction : DeductionSymbols | None
        For ``Deduction extends S`` (``identity`` names ``S``), the core's
        constructors: a matching module is a deduction extending ``S``,
        whose item family ``Item`` has them and possibly more; ``None``
        for a declared signature.
    weights : BoundWeights | None
        For ``Deduction[W = I] extends S``, the semiring every deduction
        it admits runs in; ``None`` for ``Deduction extends S``, whose
        weights are abstract, and for a declared signature.
    withheld : tuple[WithheldName, ...]
        The members a deduction may provide that the signature does not,
        each with the reason (the finite witnesses of a bound whose
        semiring is not Boolean).
    """

    identity: ModuleIdentity
    items: tuple[SignatureItem, ...] = ()
    constraints: tuple[SharingSpec, ...] = ()
    laws: tuple[SignatureLaw, ...] = ()
    deduction: DeductionSymbols | None = None
    weights: BoundWeights | None = None
    withheld: tuple[WithheldName, ...] = ()

    @property
    def display(self) -> str:
        """The signature as people read it.

        Returns
        -------
        str
            Its declaring module and name, with its constraints.
        """
        if self.deduction is not None:
            bracket = "" if self.weights is None else f"[W = {self.weights.instance}]"
            core = (
                self.identity.name
                if isinstance(self.identity, NestedModule)
                else module_display(self.identity)
            )
            return f"Deduction{bracket} extends {core}"
        base = module_display(self.identity)
        return base + "".join(
            f" with {item.form} {item.name}" for item in self.constraints
        )

    def written(self, scope: ScopeSpelling | None) -> str:
        """The signature as the source at a scope writes it.

        Parameters
        ----------
        scope : ScopeSpelling | None
            The scope a diagnostic is written in (`ModuleSystem.spelling_at`).

        Returns
        -------
        str
            Its name as the scope reaches it (`written_module`), with its
            constraints; a deduction signature as `display` writes it.
        """
        if self.deduction is not None:
            return self.display
        display = module_display(self.identity)
        base = written_module(display, scope) or written_module(display)
        return base + "".join(
            f" with {item.form} {item.name}" for item in self.constraints
        )

    def item(self, name: str) -> SignatureItem | None:
        """The item of a name.

        Parameters
        ----------
        name : str
            The item's name.

        Returns
        -------
        SignatureItem | None
            The item, or ``None`` when the signature has none.
        """
        for item in self.items:
            if item.name == name:
                return item
        return None

    def constraint(self, name: str) -> SharingSpec | None:
        """The last sharing constraint on an item.

        Parameters
        ----------
        name : str
            The item's name.

        Returns
        -------
        SharingSpec | None
            The constraint, or ``None``.
        """
        found = None
        for item in self.constraints:
            if item.name == name:
                found = item
        return found


class LawOperation(dx.Model):
    """One computation of a signature read as an operation of its theory.

    A parameter or result whose type applies one of the signature's
    families has that family's sort; any other type is a sort of its own,
    named by its head (``Real`` for ``Real[Fin 2]``) or, for a type without
    one, by its source spelling. Sorts are compared by their heads, as the
    sorts of a theory with dependent sorts are.

    Attributes
    ----------
    name : str
        The computation, as a law applies it: ``rate`` for the signature's
        own, ``Base.rate`` for one of its nested module ``Base``.
    inputs : tuple[str, ...]
        The sorts of its parameters.
    output : str
        The sort of its result.
    binders : tuple[str, ...]
        The static binders of its telescope; a law applying it quantifies
        over them too.
    """

    name: str
    inputs: tuple[str, ...] = ()
    output: str
    binders: tuple[str, ...] = ()


class LawInterpretation(dx.Model):
    """What interprets one sort or operation of a signature's theory.

    Attributes
    ----------
    symbol : str
        The sort or operation.
    value : str
        The run-time program's type or computation.
    """

    symbol: str
    value: str


class LawObligation(dx.Model):
    """The laws of a signature that a matching module owes.

    A signature's ``equations`` are a theory over its abstract families
    (sorts) and its computations (operations); a module that matches the
    signature is a model of that theory, checked once the program is
    compiled (`quivers.dsl.check_signature_laws`).

    Attributes
    ----------
    signature : str
        The signature, as people read it.
    instance : str
        The matching module, as people read it.
    written_signature : str
        The signature as the source at ``location`` writes it.
    written_instance : str
        The matching module as the source at ``location`` writes it.
    sorts : tuple[str, ...]
        The signature's abstract and manifest families, and those of its
        nested modules as ``Base.Coupling``: the sorts the matching module
        interprets.
    types : tuple[str, ...]
        The sorts of the computations' other parameter and result types,
        each interpreted by those types themselves.
    operations : tuple[LawOperation, ...]
        Its computations and those of its nested modules.
    laws : tuple[SignatureLawText, ...]
        Its laws, each name it reads from the signature's scope with what
        realizes it in the run-time program.
    interpretations : tuple[LawInterpretation, ...]
        Each family sort's and operation's realization in the run-time
        program.
    location : SourceLocation
        Where the match is required.
    """

    signature: str
    instance: str
    written_signature: str
    written_instance: str
    sorts: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    operations: tuple[LawOperation, ...] = ()
    laws: tuple[SignatureLawText, ...] = ()
    interpretations: tuple[LawInterpretation, ...] = ()
    location: SourceLocation


_LITERAL_WORDS = ("true", "false", "unit")
"""The identifiers a value expression reads as literals."""


class _DeclaredModule(dx.Model):
    """A module a region instance declares.

    Attributes
    ----------
    name : str
        Its name.
    module : ModuleIdentity
        The module it denotes.
    location : SourceLocation
        Its declaration.
    """

    name: str
    module: ModuleIdentity
    location: SourceLocation


class _LawReference(dx.Model):
    """One token of a law that names a declaration in scope as a value.

    Attributes
    ----------
    name : str
        The name, as written.
    symbol : Symbol
        The declaration.
    role : {"computation", "constructor"}
        What it is as a value.
    location : SourceLocation
        The token's location.
    """

    name: str
    symbol: Symbol
    role: LawNameRole
    location: SourceLocation


class _LawPart(dx.Model):
    """The family sorts and operations one signature adds to a law theory.

    Attributes
    ----------
    sorts : tuple[str, ...]
        Its families and those of its nested modules, by path.
    operations : tuple[LawOperation, ...]
        Its computations and those of its nested modules.
    interpretations : tuple[LawInterpretation, ...]
        What realizes each of them in the run-time program.
    """

    sorts: tuple[str, ...] = ()
    operations: tuple[LawOperation, ...] = ()
    interpretations: tuple[LawInterpretation, ...] = ()


class ModuleValue(dx.Model):
    """What a module expression evaluates to.

    Attributes
    ----------
    identity : ModuleIdentity
        The module.
    interface : ModuleInterface
        The names it exports.
    form : Literal["structure", "functor", "parameter", "sealed", "deduction", "model"]
        A structure, a functor (whose members cannot be named until it is
        applied), a functor parameter, a sealed module, a deduction
        (passed for a ``Deduction extends S`` parameter; its members are
        its item family ``Item`` and its constructors, by atom), or a model
        of a theory (its members are what interprets each sort and
        operation).
    """

    identity: ModuleIdentity
    interface: ModuleInterface
    form: Literal["structure", "functor", "parameter", "sealed", "deduction", "model"]


class Context:
    """A region instance: the region and how its generic names are instantiated.

    Parameters
    ----------
    region : RegionRef
        The region.
    identity : ModuleIdentity
        The module the instance's declarations belong to.
    substitution : Mapping[ModuleIdentity, ModuleIdentity]
        Each generic identity of the region and of the regions around it
        mapped to the instance's.
    """

    def __init__(
        self,
        region: RegionRef,
        identity: ModuleIdentity,
        substitution: Mapping[ModuleIdentity, ModuleIdentity],
    ) -> None:
        self.region = region
        self.identity = identity
        self.substitution = dict(substitution)


class Seal:
    """A module seen through a signature: a sealing or a match.

    Parameters
    ----------
    signature : SignatureValue
        The signature.
    module : ModuleValue
        The module seen through it.
    realization : Mapping[str, Symbol]
        Each item mapped to the module's declaration of it.
    opaque : bool
        Whether the checking program hides the module behind fresh
        declarations (a sealing) or sees it (a match being witnessed).
    location : SourceLocation
        Where the sealing or match happens.
    """

    def __init__(
        self,
        signature: SignatureValue,
        module: ModuleValue,
        realization: Mapping[str, Symbol],
        *,
        opaque: bool,
        location: SourceLocation,
    ) -> None:
        self.signature = signature
        self.module = module
        self.realization = dict(realization)
        self.opaque = opaque
        self.location = location


class Witness:
    """Generated code whose checking proves a value item matches its spec.

    Parameters
    ----------
    statements : a computation, interpretation, relation, distribution, or tuple of statements
        The module boundary's realized computation, relation or distribution, an
        interpretation at a functor's argument, or the declarations a
        program item's witness consists of.
    message : str
        The mismatch it reports when it does not check.
    location : SourceLocation
        Where the match happens.
    """

    def __init__(
        self,
        statements: QiecComputationDecl
        | QiecInterpretationDecl
        | RelationSpec
        | DistributionSpec
        | tuple[QiecComputationDecl | ProgramDecl, ...],
        message: str,
        location: SourceLocation,
    ) -> None:
        self.statements: tuple[
            QiecComputationDecl
            | QiecInterpretationDecl
            | RelationSpec
            | DistributionSpec
            | ProgramDecl,
            ...,
        ] = statements if isinstance(statements, tuple) else (statements,)
        self.message = message
        self.location = location


def substitute(
    identity: ModuleIdentity, substitution: Mapping[ModuleIdentity, ModuleIdentity]
) -> ModuleIdentity:
    """Instantiate the generic identities inside an identity.

    Parameters
    ----------
    identity : ModuleIdentity
        An identity, possibly naming a functor's body or parameter.
    substitution : Mapping[ModuleIdentity, ModuleIdentity]
        Generic identities mapped to their instances.

    Returns
    -------
    ModuleIdentity
        The identity with every generic part replaced.
    """
    if not substitution:
        return identity
    found = substitution.get(identity)
    if found is not None:
        return found
    if isinstance(identity, NestedModule):
        return NestedModule(
            parent=substitute(identity.parent, substitution), name=identity.name
        )
    if isinstance(identity, ParameterModule):
        return ParameterModule(
            functor=substitute(identity.functor, substitution), name=identity.name
        )
    if isinstance(identity, AppliedModule):
        return AppliedModule(
            functor=substitute(identity.functor, substitution),
            arguments=tuple(
                ModuleArgument(
                    parameter=item.parameter,
                    module=substitute(item.module, substitution),
                )
                for item in identity.arguments
            ),
            instance=identity.instance,
        )
    if isinstance(identity, SealedModule):
        return SealedModule(
            module=substitute(identity.module, substitution),
            signature=identity.signature,
            instance=identity.instance,
        )
    return identity


def _denotation(realization: TypeRealization) -> str:
    """The type a realization denotes, without where it is written.

    Parameters
    ----------
    realization : TypeRealization
        A type alias's realization.

    Returns
    -------
    str
        Its binders and type as canonical JSON with every source position
        left out; two realizations denote one type exactly when these agree.
    """

    def unlocated(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {
                key: unlocated(item)
                for key, item in value.items()
                if key not in ("line", "col")
            }
        if isinstance(value, list):
            return [unlocated(item) for item in value]
        return value

    return json.dumps(
        unlocated(json.loads(realization.model_dump_json())), sort_keys=True
    )


def _identity_size(identity: ModuleIdentity) -> int:
    if isinstance(identity, NestedModule):
        return 1 + _identity_size(identity.parent)
    if isinstance(identity, ParameterModule):
        return 1 + _identity_size(identity.functor)
    if isinstance(identity, AppliedModule):
        return 1 + sum(_identity_size(item.module) for item in identity.arguments)
    if isinstance(identity, SealedModule):
        return 1 + _identity_size(identity.module)
    return 1


def ast_children(node: dx.Model) -> Iterator[dx.Model]:
    """The models directly inside a model's fields.

    Parameters
    ----------
    node : dx.Model
        Any AST model.

    Yields
    ------
    dx.Model
        Each model held by a field, or by a tuple field, in order.
    """
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        if isinstance(value, dx.Model):
            yield value
        elif isinstance(value, tuple):
            for item in value:
                if isinstance(item, dx.Model):
                    yield item


type _FieldValue = dx.Model | tuple[dx.Model, ...]


def map_statement(
    node: Statement, rewrite: Callable[[dx.Model], dx.Model | None]
) -> Statement:
    """Rebuild a statement bottom-up, replacing the nodes ``rewrite`` returns for.

    Parameters
    ----------
    node : Statement
        A walked statement.
    rewrite : Callable[[dx.Model], dx.Model | None]
        Called on every rebuilt node, children first; a returned model
        replaces the node.

    Returns
    -------
    Statement
        The rebuilt statement.

    Raises
    ------
    TypeError
        If ``rewrite`` replaces the statement itself by a non-statement.
    """
    result = _map_node(node, rewrite)
    if not isinstance(result, Statement):
        raise TypeError(f"a statement was rewritten to {type(result).__name__}")
    return result


def map_type(
    node: QiecTypeExpr, rewrite: Callable[[dx.Model], dx.Model | None]
) -> QiecTypeExpr:
    """Rebuild a type bottom-up, replacing the nodes ``rewrite`` returns for.

    Parameters
    ----------
    node : QiecTypeExpr
        A walked type.
    rewrite : Callable[[dx.Model], dx.Model | None]
        The replacement rule.

    Returns
    -------
    QiecTypeExpr
        The rebuilt type.

    Raises
    ------
    TypeError
        If ``rewrite`` replaces the type itself by a non-type.
    """
    result = _map_node(node, rewrite)
    if not isinstance(result, QiecTypeExpr):
        raise TypeError(f"a type was rewritten to {type(result).__name__}")
    return result


def at_line[S: Statement](statement: S, line: int) -> S:
    """A generated declaration with every node of it at one line.

    Parameters
    ----------
    statement : Statement
        The declaration.
    line : int
        The line that stands for what generated it.

    Returns
    -------
    Statement
        The declaration, whose refusal at any part is located at the line.
    """

    def moved(node: dx.Model) -> dx.Model | None:
        located = "line" in type(node).__field_specs__
        return node.with_(line=line) if located else None

    result = _map_node(statement, moved)
    if not isinstance(result, type(statement)):
        raise TypeError(
            f"a {type(statement).__name__} moved to {type(result).__name__}"
        )
    return result


def _alias_index(argument: QiecStaticArgument) -> QiecIndexExpr:
    """Interpret a bracket argument in an index position in an alias body."""
    if isinstance(argument, QiecIndexLiteral):
        return argument
    if isinstance(argument, QiecTypeName):
        return QiecIndexName(name=argument.name, line=argument.line, col=argument.col)
    if isinstance(argument, QiecTypeApplication):
        return QiecIndexApplication(
            constructor=argument.constructor,
            arguments=(
                *(_alias_index(item) for item in argument.static_arguments),
                *argument.indices,
            ),
            line=argument.line,
            col=argument.col,
        )
    raise module_error(
        "module-application",
        "the alias parameter is used as an index, but this argument is not an index",
        SourceLocation(file="<program>", line=argument.line, column=argument.col),
    )


def _map_node(
    node: dx.Model, rewrite: Callable[[dx.Model], dx.Model | None]
) -> dx.Model:
    """Rebuild one model bottom-up; the untyped worker of `ast_map`.

    Parameters
    ----------
    node : dx.Model
        The model.
    rewrite : Callable[[dx.Model], dx.Model | None]
        The replacement rule.

    Returns
    -------
    dx.Model
        The rebuilt model.
    """
    changes: dict[str, _FieldValue] = {}
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        if isinstance(value, dx.Model):
            mapped = _map_node(value, rewrite)
            if mapped is not value:
                changes[name] = mapped
        elif (
            isinstance(value, tuple)
            and value
            and all(isinstance(item, dx.Model) for item in value)
        ):
            items = tuple(_map_node(item, rewrite) for item in value)
            if any(new is not old for new, old in zip(items, value, strict=True)):
                changes[name] = items
    rebuilt = node.with_(**changes) if changes else node
    replaced = rewrite(rebuilt)
    return rebuilt if replaced is None else replaced


type _Json = dict[str, _Json] | list[_Json] | str | int | float | bool | None


def _scrub(value: _Json) -> _Json:
    """Drop positions and documentation from a JSON rendering of a model."""
    if isinstance(value, dict):
        return {
            key: _scrub(item)
            for key, item in sorted(value.items())
            if key not in _IGNORED_FIELDS
        }
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    return value


def comparable(node: dx.Model) -> str:
    """A model's content without positions and documentation.

    Parameters
    ----------
    node : dx.Model
        An AST model.

    Returns
    -------
    str
        A canonical rendering that two declarations share exactly when
        they agree on everything but where they are written.
    """
    return json.dumps(_scrub(json.loads(node.model_dump_json())), sort_keys=True)


def signature_interface(
    signature: SignatureValue, identity: ModuleIdentity
) -> ModuleInterface:
    """The interface a module known only by a signature has.

    A functor parameter, a sealed module, and (for linking) a hole export
    exactly the signature's items, each declared by the module itself, so
    the ordinary resolver reads ``W.holds`` through it.

    Parameters
    ----------
    signature : SignatureValue
        The signature.
    identity : ModuleIdentity
        The module seen through it.

    Returns
    -------
    ModuleInterface
        One entry per item, sorted by name.
    """
    entries = {
        item.name: InterfaceEntry(
            name=item.name,
            origin=identity,
            origin_name=item.name,
            kinds=(item.kind,),
        )
        for item in signature.items
    }
    return ModuleInterface(
        identity=identity,
        entries=tuple(entries[name] for name in sorted(entries)),
        withheld=signature.withheld,
    )


def _is_view(statement: QiecComputationSpec, abstract: Set[str]) -> bool:
    """Whether a signature's operation reads an abstract type as a declared family.

    Parameters
    ----------
    statement : QiecComputationSpec
        The operation, walked at the module parameter.
    abstract : Set of str
        The flat names of the types the signature leaves abstract.

    Returns
    -------
    bool
        Whether it is a pure operation of one value, an abstract type's, to
        a type the signature does not leave abstract.
    """
    if (
        statement.binders
        or len(statement.parameters) != 1
        or statement.effects.entries
        or statement.effects.tail is not None
    ):
        return False
    argument = statement.parameters[0].type_expr
    result = statement.result_type
    if not isinstance(argument, QiecTypeName) or argument.name not in abstract:
        return False
    if isinstance(result, QiecTypeApplication):
        return result.constructor not in abstract
    return isinstance(result, QiecTypeName) and result.name not in abstract


class ModuleSystem:
    """The module language of a loaded graph: values, realizations, programs.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded graph; its files' own names are already resolved.
    offsets : Mapping[ModuleIdentity, int]
        The line offset of each file in the flat program.
    judge_laws : bool
        Whether reading a signature refuses a law that writes a computation
        as a value. A tool that rewrites laws reads them unjudged.
    """

    def __init__(
        self,
        graph: ModuleGraph,
        offsets: Mapping[ModuleIdentity, int],
        *,
        judge_laws: bool = True,
    ) -> None:
        self.graph = graph
        self.judge_laws = judge_laws
        self.root = graph.root
        self.offsets = dict(offsets)
        self._scopes: dict[RegionRef, ModuleScope] = {}
        self._checked: dict[RegionRef, CheckedModule] = {}
        self._starts: dict[RegionRef, dict[int, Resolution]] = {}
        self._contexts: dict[ModuleIdentity, Context] = {}
        self._values: dict[ModuleIdentity, ModuleValue] = {}
        # The signatures written from theories and views into signatures,
        # each by the file its regions are of.
        self._stated: dict[ModuleIdentity, tuple[LoadedModule, StatedSource]] = {}
        self._region_names: dict[RegionRef, RegionNames] = {}
        self._signatures: dict[ModuleIdentity, SignatureValue] = {}
        self._signature_stack: list[ModuleIdentity] = []
        self._nested_signatures: dict[NestedModule, SignatureValue] = {}
        self._law_checked: set[ModuleIdentity] = set()
        self._deduction_signatures: dict[
            tuple[ModuleIdentity, str], SignatureValue
        ] = {}
        self._composed_cache: dict[ModuleIdentity, DeductionDecl] = {}
        self._views_cache: dict[
            tuple[ModuleIdentity, str], tuple[DeductionView, ...]
        ] = {}
        self._evaluating: list[ModuleIdentity] = []
        self._seals: dict[ModuleIdentity, Seal] = {}
        self._realized: dict[tuple[ModuleIdentity, str, Mode], Realization] = {}
        self._realizing: list[tuple[ModuleIdentity, str, Mode]] = []
        self._views: dict[tuple[ModuleIdentity, RegionRef, Mode], NameView] = {}
        self._markers: dict[ModuleIdentity, str] = {}
        self._marked: dict[str, ModuleIdentity] = {}
        self._types: dict[str, TypeRealization] = {}
        self._type_markers: dict[tuple[Mode, str], str] = {}
        self._type_origins: dict[str, str] = {}
        # The aliases an object position names, by the name each has there;
        # `_declare_type_objects` declares their objects.
        self._object_aliases: set[str] = set()
        self._named: dict[str, Symbol] = {}
        self._templates: dict[str, ModuleIdentity] = {}
        self._generative: dict[ModuleIdentity, str | None] = {}
        self._witnessed: set[ModuleIdentity] = set()
        self.created: list[ModuleIdentity] = []
        self.skolems: list[ModuleIdentity] = []
        # The computations the checking program states and does not define,
        # by flat name; `skolem_statements` fills it.
        self.abstract: list[str] = []
        # The checking program's families that stand for the ones a deduction
        # parameter generates, by flat name; `skolem_statements` fills it.
        self.deduction_families: list[str] = []
        # The computations of the run program that specialize generic code,
        # by flat name; `emit` fills it.
        self.specialized: list[str] = []
        self.checking_specialized: list[str] = []
        self.witnesses: list[Witness] = []
        # The region instances the programs emitted, whose scopes'
        # spellings `spellings` records; `emit` fills it.
        self.spelled: list[Context] = []
        # The checking program's interpretations over the deductions functors
        # are applied to, one per instance.
        self.interpretations: list[Witness] = []
        self._interpreted_instances: set[str] = set()
        # The bound of each deduction parameter an interpretation is over,
        # by the parameter's flat name, and the folds of those
        # interpretations, which the checking program states and does not
        # define.
        self.bounds: dict[str, DeductionBound] = {}
        self.bound_folds: list[str] = []
        # What each functor's interpretations cover beyond their bounds, as
        # its interface states it.
        self._covered: dict[tuple[ModuleIdentity, str], tuple[str, ...]] = {}
        self._slot_names: dict[NestedModule, SlotNames] = {}
        # The signatures whose folds generic code names below each deduction
        # parameter's items, by local name.
        self._written_folds: dict[ModuleIdentity, set[str]] = {}
        # Where each functor application is first written.
        self._sites: dict[ModuleIdentity, SourceLocation] = {}
        self.laws: list[LawObligation] = []
        self.tests: tuple[TestDecl, ...] = ()
        # The tests each region instance's body declares, filled by the walk
        # that emits it and rewritten by `emit`; and the modules each region
        # instance declares, whose applications the root's tests run at.
        self._declared_tests: dict[tuple[Mode, ModuleIdentity], tuple[TestDecl, ...]]
        self._declared_tests = {}
        self._declared_modules: dict[ModuleIdentity, list[_DeclaredModule]] = {}
        self.experiments: tuple[ExperimentDecl, ...] = ()
        self._solved: dict[str, ModuleIdentity] = {}
        self._region_active: dict[RegionRef, tuple[str, ...]] = {}
        self._solutions: dict[ModuleIdentity, dict[str, QiecTypeExpr]] = {}
        self._binder_skolems: dict[ModuleIdentity, dict[str, QiecTypeExpr]] = {}
        self._template_stack: list[AppliedModule] = []
        self._link_substitution: dict[ModuleIdentity, ModuleIdentity] | None = None
        self._requirements: (
            dict[ParameterModule, dict[str, DeductionRequirement]] | None
        ) = None
        self._obligations: list[_Obligation] = []

    # -- regions ----------------------------------------------------------

    def _loaded(self, file: ModuleIdentity) -> LoadedModule:
        """The source, tree, and names of a file, or of a stated signature.

        Parameters
        ----------
        file : ModuleIdentity
            A file of the graph, or a `StatedSignature` this elaboration
            wrote.

        Returns
        -------
        LoadedModule
            Its record.
        """
        found = self._stated.get(file)
        return self.graph.loaded[file] if found is None else found[0]

    def names(self, region: RegionRef) -> FileNames:
        """The names of a region.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        FileNames
            Its occurrences and declarations.
        """
        return self._names_of(region).names

    def _names_of(self, region: RegionRef) -> RegionNames:
        """The names of a region, kept for as long as its file's are the same.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        RegionNames
            Its names and the statement that declares each.
        """
        file = self._loaded(region.file).names
        found = self._region_names.get(region)
        if found is None or found.file is not file:
            found = RegionNames(file, file.region(region.vid), self.statements(region))
            self._region_names[region] = found
        return found

    def info(self, region: RegionRef) -> Region | None:
        """The record of a region, ``None`` for a file.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        Region | None
            Its record.
        """
        if not region.vid:
            return None
        return self._loaded(region.file).names.region_info(region.vid)

    def tree(self, region: RegionRef) -> _Tree:
        """The parse tree a region is part of.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        _Tree
            Its file's tree.
        """
        return self._loaded(region.file).tree

    def location(self, region: RegionRef, line: int, column: int) -> SourceLocation:
        """A location in a region's file.

        Parameters
        ----------
        region : RegionRef
            The region.
        line, column : int
            The position, as the parser counts it.

        Returns
        -------
        SourceLocation
            The location; in a stated signature, where the theory or the
            view it states declares what the line says.
        """
        stated = self._stated.get(region.file)
        if stated is not None:
            place = stated[1].place(line)
            return self._flat_location(place.line, place.col)
        return SourceLocation(
            file=self._loaded(region.file).source.label, line=line, column=column
        )

    def vertex_location(self, region: RegionRef, vid: str) -> SourceLocation:
        """The location of a node of a region.

        Parameters
        ----------
        region : RegionRef
            The region.
        vid : str
            The node.

        Returns
        -------
        SourceLocation
            Where it starts, in its file's own lines.
        """
        tree = self.tree(region)
        start = int(tree.consts(vid).get("start-byte", "0"))
        prefix = tree.source[:start]
        line = prefix.count(b"\n") + 1
        return self.location(region, line, start - prefix.rfind(b"\n") - 1)

    def generic(self, region: RegionRef) -> ModuleIdentity:
        """The identity a region's declarations have before instantiation.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        ModuleIdentity
            The file's identity, or the region's name below its parent's.
        """
        info = self.info(region)
        if info is None:
            return region.file
        return NestedModule(
            parent=self.generic(RegionRef(file=region.file, vid=info.parent)),
            name=info.name,
        )

    def child(self, region: RegionRef, name: str) -> RegionRef | None:
        """The region declared under a name directly inside a region.

        Parameters
        ----------
        region : RegionRef
            The enclosing region.
        name : str
            The declared name.

        Returns
        -------
        RegionRef | None
            The region, or ``None`` when no module, signature, or template
            of that name is declared there.
        """
        for info in self._loaded(region.file).names.children_of(region.vid):
            if info.name == name:
                return RegionRef(file=region.file, vid=info.vid)
        return None

    def statements(self, region: RegionRef) -> tuple[str, ...]:
        """The statements of a region, in order.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        tuple[str, ...]
            The statement nodes.
        """
        info = self.info(region)
        if info is not None:
            return info.statements
        tree = self.tree(region)
        return tuple(top_level(tree))

    def scope(self, region: RegionRef) -> ModuleScope:
        """The scope a region's names resolve in.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        ModuleScope
            The scope.

        Raises
        ------
        ModuleError
            If a name of the region does not resolve.
        """
        found = self._scopes.get(region)
        if found is not None:
            return found
        info = self.info(region)
        if info is None and region.file in self._stated:
            loaded = self._loaded(region.file)
            checked = check_module(loaded.source, loaded.names, (), {}, {})
            scope = file_scope(loaded.source, loaded.names, (), {}, {})
            self._scopes[region] = scope
            self._checked[region] = checked
            return scope
        if info is None:
            checked = self.graph.checked[region.file]
            interfaces = {
                item.module: self.graph.interface(item.module)
                for item in checked.imports
            }
            private = {
                item.module: (
                    frozenset()
                    if isinstance(item.module, HoleModule)
                    else frozenset(
                        declared.name
                        for declared in self.graph.loaded[
                            item.module
                        ].names.declarations
                    )
                    - frozenset(self.graph.checked[item.module].interface.names())
                )
                for item in checked.imports
            }
            scope = file_scope(
                checked.source, checked.names, checked.imports, interfaces, private
            )
            self._scopes[region] = scope
            self._checked[region] = checked
            return scope
        parent = RegionRef(file=region.file, vid=info.parent)
        parent_scope = self.scope(parent)
        generic = self.generic(region)
        parameters: dict[str, tuple[ModuleIdentity, ModuleInterface]] = {}
        for parameter in info.parameters:
            identity = ParameterModule(functor=generic, name=parameter.name)
            signature = self._parameter_base(region, parameter.signature, parent_scope)
            parameters[parameter.name] = (
                identity,
                signature_interface(signature, identity),
            )
        checked, scope = check_region(
            parent_scope,
            self.names(region),
            generic,
            parameters,
            region.vid,
            self._included_names(region, parent_scope)
            if info.kind == "signature"
            else None,
        )
        self._scopes[region] = scope
        self._checked[region] = checked
        return scope

    def checked(self, region: RegionRef) -> CheckedModule:
        """A region's resolutions and interface.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        CheckedModule
            Its resolved names, in generic identities.
        """
        self.scope(region)
        return self._checked[region]

    def resolution(self, region: RegionRef, vid: str) -> Resolution | None:
        """What the name token at a node resolved to.

        Parameters
        ----------
        region : RegionRef
            The region the token belongs to.
        vid : str
            The token's node.

        Returns
        -------
        Resolution | None
            Its resolution, or ``None`` for a token that names nothing at
            module level.
        """
        starts = self._starts.get(region)
        if starts is None:
            starts = {item.start: item for item in self.checked(region).resolutions}
            self._starts[region] = starts
        return starts.get(int(self.tree(region).consts(vid).get("start-byte", "-1")))

    def region_lines(self, region: RegionRef) -> tuple[int, int]:
        """The flat lines a region spans.

        Parameters
        ----------
        region : RegionRef
            The region.

        Returns
        -------
        tuple[int, int]
            Its first and last flat line, both included: the whole file
            for a file, the declaration that opens it for a region inside
            one.
        """
        text = self._loaded(region.file).source.text
        offset = self.offsets.get(region.file, 0)
        if not region.vid:
            return offset + 1, offset + max(1, text.count("\n") + 1)
        consts = self.tree(region).consts(region.vid)
        encoded = text.encode("utf-8")
        first = encoded[: int(consts["start-byte"])].count(b"\n") + 1
        last = encoded[: int(consts["end-byte"])].rstrip(b"\n").count(b"\n") + 1
        return offset + first, offset + last

    def scope_spelling(self, context: Context) -> ScopeSpelling:
        """How a region instance's scope writes the items and modules it reaches.

        The scope is read as resolution reads it, innermost region first:
        at each level its own declarations, then the items its import
        lists and opens bring in, then its import aliases and paths and
        its module parameters. A name a level binds shadows that name at
        every level around it, and an item two opens bring in under two
        origins is reached bare by neither. Each module and item is named
        in the instance's identities, so a functor body's record at an
        application names the argument where the generic record names the
        parameter.

        Parameters
        ----------
        context : Context
            The region instance.

        Returns
        -------
        ScopeSpelling
            The region's lines and the spelling of every item and module
            its scope reaches.
        """
        items: dict[str, str] = {}
        modules: dict[str, str] = {}
        taken: set[str] = set()
        level: ModuleScope | None = self.scope(context.region)
        innermost = True
        while level is not None:
            identity = substitute(level.identity, context.substitution)
            if innermost:
                modules.setdefault(module_display(identity), "")
            bound: set[str] = set()
            for name in (*level.own, *level.inherited):
                bound.add(name)
                if name in taken:
                    continue
                items.setdefault(self.flat(identity, name), name)
                if any(item.kind == "module" for item in level.own.get(name, ())):
                    nested = NestedModule(parent=identity, name=name)
                    modules.setdefault(module_display(nested), name)
                    value = self._values.get(nested)
                    if value is not None:
                        modules.setdefault(module_display(value.identity), name)
            for name, candidates in level.unqualified.items():
                if name in bound or name in taken:
                    bound.add(name)
                    continue
                bound.add(name)
                origins = {
                    (substitute(entry.origin, context.substitution), entry.origin_name)
                    for entry, _ in candidates
                }
                if len(origins) == 1:
                    ((origin, origin_name),) = origins
                    items.setdefault(self.flat(origin, origin_name), name)
            for alias, visible in level.aliases.items():
                bound.add(alias)
                if alias not in taken:
                    module = substitute(visible.module, context.substitution)
                    modules.setdefault(module_display(module), alias)
            for segments, visible in level.paths.items():
                bound.add(segments[0])
                if segments[0] not in taken:
                    module = substitute(visible.module, context.substitution)
                    modules.setdefault(module_display(module), ".".join(segments))
            taken |= bound
            innermost = False
            level = level.parent
        first, last = self.region_lines(context.region)
        return ScopeSpelling(
            first_line=first,
            last_line=last,
            items=tuple(
                WrittenName(flat=flat, written=written)
                for flat, written in items.items()
            ),
            modules=tuple(
                WrittenName(flat=flat, written=written)
                for flat, written in modules.items()
            ),
            instances=(
                (module_display(context.identity),)
                if self.is_generic(self.generic(context.region))
                and not self.is_generic(context.identity)
                else ()
            ),
        )

    def spellings(self) -> Spellings:
        """The scope spellings of every region instance the programs emitted.

        Read once both programs are built, so every module binding a
        scope names has its value.

        Returns
        -------
        Spellings
            One record per region (`merged_spellings`).
        """
        return merged_spellings(
            [self.scope_spelling(context) for context in self.spelled]
        )

    def spelling_at(self, location: SourceLocation) -> ScopeSpelling | None:
        """How the scope at a source location writes what it reaches.

        A module-level diagnostic is raised at a location of a file; its
        names are written as the innermost region spanning that line
        writes them, read in the region's own identities.

        Parameters
        ----------
        location : SourceLocation
            A location in one of the program's files.

        Returns
        -------
        ScopeSpelling | None
            The innermost region's record, or None for a location in no
            file of the program.
        """
        for identity, loaded in self.graph.loaded.items():
            if isinstance(identity, HoleModule) or loaded.source.label != location.file:
                continue
            line = self.offsets.get(identity, 0) + location.line
            regions = [
                RegionRef(file=identity),
                *(
                    RegionRef(file=identity, vid=item.vid)
                    for item in loaded.names.regions
                ),
            ]
            spans = {region: self.region_lines(region) for region in regions}
            spanning = [
                region
                for region in regions
                if spans[region][0] <= line <= spans[region][1]
            ]
            if not spanning:
                continue
            innermost = min(
                spanning, key=lambda region: spans[region][1] - spans[region][0]
            )
            return self.scope_spelling(self.context(self.generic(innermost)))
        return None

    def written_at(self, location: SourceLocation) -> Callable[[str], str]:
        """How a diagnostic at a location writes a flat name.

        Parameters
        ----------
        location : SourceLocation
            Where the diagnostic is raised.

        Returns
        -------
        Callable[[str], str]
            `written_item` in the scope at the location (`spelling_at`).
        """
        scope = self.spelling_at(location)
        return lambda name: written_item(name, scope)

    def written_module_at(
        self, identity: ModuleIdentity, location: SourceLocation
    ) -> str:
        """How a diagnostic at a location writes a module.

        Parameters
        ----------
        identity : ModuleIdentity
            The module.
        location : SourceLocation
            Where the diagnostic is raised.

        Returns
        -------
        str
            `written_module` in the scope at the location; a module whose
            items the scope declares is written by its own name.
        """
        display = module_display(identity)
        return written_module(display, self.spelling_at(location)) or written_module(
            display
        )

    def _included_names(
        self, region: RegionRef, parent: ModuleScope
    ) -> dict[str, tuple[str, ...]]:
        """The names a signature body has from the signatures it includes.

        Parameters
        ----------
        region : RegionRef
            The signature's region.
        parent : ModuleScope
            The scope around it, in which an included signature's name
            resolves.

        Returns
        -------
        dict[str, tuple[str, ...]]
            Each included item's name with its kinds.
        """
        tree = self.tree(region)
        found: dict[str, set[str]] = {}
        for vid in self.statements(region):
            if tree.kind(vid) != "signature_include":
                continue
            expression = tree.field(vid, "signature")
            if expression is None:
                continue
            included = self._parameter_base(region, expression, parent)
            for item in included.items:
                found.setdefault(item.name, set()).add(item.kind)
        return {name: tuple(sorted(kinds)) for name, kinds in found.items()}

    def _parameter_base(
        self, region: RegionRef, signature_vid: str, parent: ModuleScope
    ) -> SignatureValue:
        """The signature a parameter names, resolved in the enclosing scope."""
        tree = self.tree(region)
        core = tree.field(signature_vid, "core")
        base = tree.field(signature_vid, "base") if core is None else core
        if base is None:
            raise module_error(
                "signature-item",
                "a module parameter's signature names no signature",
                self.vertex_location(region, signature_vid),
            )
        start = int(tree.consts(base).get("start-byte", "0"))
        occurrence = next(
            (item for item in self.names(region).occurrences if item.start == start),
            None,
        )
        if occurrence is None:
            raise module_error(
                "signature-item",
                "a module parameter's signature names no signature",
                self.vertex_location(region, signature_vid),
            )
        resolution = resolve_occurrence(parent, occurrence)
        location = self.location(region, occurrence.line, occurrence.column)
        if resolution is None or resolution.symbol is None:
            raise module_error(
                "name-unknown",
                f"no signature {occurrence.text!r} is in scope",
                location,
            )
        symbol = resolution.symbol
        if core is not None:
            if "deduction_signature" not in symbol.kinds or resolution.path:
                raise module_error(
                    "signature-item",
                    f"{occurrence.text!r} is not a deduction signature",
                    location,
                )

            def instance_symbol(vid: str) -> Symbol | None:
                start = int(tree.consts(vid).get("start-byte", "0"))
                written = next(
                    (
                        item
                        for item in self.names(region).occurrences
                        if item.start == start
                    ),
                    None,
                )
                found = None if written is None else resolve_occurrence(parent, written)
                return None if found is None else found.symbol

            return self.deduction_signature_value(
                NestedModule(parent=symbol.module, name=symbol.name),
                self._bound_weights(region, signature_vid, instance_symbol),
            )
        if SIGNATURE_KINDS.isdisjoint(symbol.kinds) or resolution.path:
            raise module_error(
                "signature-item",
                f"{occurrence.text!r} is not a signature",
                location,
            )
        self._refuse_unstatable(symbol, location)
        return self.signature(NestedModule(parent=symbol.module, name=symbol.name))

    # -- contexts and values ------------------------------------------------

    def context(self, identity: ModuleIdentity) -> Context:
        """The region instance a module identity's declarations come from.

        Parameters
        ----------
        identity : ModuleIdentity
            A file, a module or signature declared in a module, or an
            application.

        Returns
        -------
        Context
            The region and the instantiation of its generic identities.

        Raises
        ------
        ModuleError
            If a nested identity names no declaration.
        TypeError
            If the identity has no region (a parameter or a sealing).
        """
        found = self._contexts.get(identity)
        if found is not None:
            return found
        if identity in self.graph.loaded:
            context = Context(RegionRef(file=identity), identity, {})
        elif isinstance(identity, NestedModule):
            parent = self.context(identity.parent)
            region = self.child(parent.region, identity.name)
            if region is None and self._names_theory(identity):
                self._contexts[identity] = self._state(
                    identity, self._theory_source(identity)
                )
                return self._contexts[identity]
            if region is None:
                raise module_error(
                    "name-unknown",
                    f"module {self.written_module_at(identity.parent, self.location(parent.region, 0, 0))} "
                    f"declares no module or signature {identity.name!r}",
                    self.location(parent.region, 0, 0),
                )
            generic = self.generic(region)
            substitution = dict(parent.substitution)
            if generic != identity:
                substitution[generic] = identity
            context = Context(region, identity, substitution)
        elif (
            isinstance(identity, AppliedModule)
            and identity.functor in self.graph.loaded
        ):
            # A file applied to the fillings of the holes it needs: a
            # linked module. Its holes are its fillers, and every module
            # it reaches that needs holes is that module linked.
            substitution = self.link_substitution()
            substitution[identity.functor] = identity
            context = Context(RegionRef(file=identity.functor), identity, substitution)
        elif isinstance(identity, AppliedModule):
            functor = self.context(identity.functor)
            generic = self.generic(functor.region)
            substitution = dict(functor.substitution)
            substitution[generic] = identity
            for argument in identity.arguments:
                substitution[
                    ParameterModule(functor=generic, name=argument.parameter)
                ] = argument.module
            context = Context(functor.region, identity, substitution)
        else:
            raise TypeError(f"module {module_display(identity)} has no declarations")
        self._contexts[identity] = context
        return context

    def value(self, identity: ModuleIdentity) -> ModuleValue:
        """What a module identity denotes.

        Parameters
        ----------
        identity : ModuleIdentity
            The identity.

        Returns
        -------
        ModuleValue
            Its value; a binding ``module A = E`` denotes the value of ``E``.

        Raises
        ------
        ModuleError
            If modules are defined in terms of themselves, or evaluating
            the module fails.
        """
        found = self._values.get(identity)
        if found is not None:
            return found
        if identity in self._evaluating:
            cycle = self._evaluating[self._evaluating.index(identity) :] + [identity]
            raise module_error(
                "module-recursion",
                "modules are defined in terms of themselves: "
                + " -> ".join(
                    self.written_module_at(item, self._identity_location(identity))
                    for item in cycle
                ),
                self._identity_location(identity),
            )
        self._evaluating.append(identity)
        try:
            value = self._evaluate_identity(identity)
        finally:
            self._evaluating.pop()
        self._values[identity] = value
        return value

    def _identity_location(self, identity: ModuleIdentity) -> SourceLocation:
        """Where a module identity is declared, as near as it can be said."""
        try:
            context = self.context(identity)
        except TypeError, ModuleError:
            return SourceLocation(file=module_display(identity))
        info = self.info(context.region)
        if info is None:
            return self.location(context.region, 1, 0)
        return self.location(context.region, info.line, info.column)

    def _evaluate_identity(self, identity: ModuleIdentity) -> ModuleValue:
        """Compute the value of an identity (see `value`)."""
        if identity in self.graph.checked:
            return ModuleValue(
                identity=identity,
                interface=self.graph.interface(identity),
                form="structure",
            )
        if isinstance(identity, NestedModule):
            deduction = self.deduction_value(identity)
            if deduction is not None:
                return deduction
            model = self.model_value(identity)
            if model is not None:
                return model
            revealed = self.reveal(identity, "checking")
            if revealed != identity:
                return self.value(revealed)
            nested = self.nested_signature(identity)
            if nested is not None:
                return ModuleValue(
                    identity=identity,
                    interface=signature_interface(nested, identity),
                    form="parameter",
                )
        if isinstance(identity, ParameterModule):
            signature = self.parameter_signature(identity)
            return ModuleValue(
                identity=identity,
                interface=signature_interface(signature, identity),
                form="parameter",
            )
        if isinstance(identity, HoleModule):
            return ModuleValue(
                identity=identity,
                interface=signature_interface(self.hole_signature(identity), identity),
                form="parameter",
            )
        if isinstance(identity, SealedModule):
            seal = self._seals.get(identity)
            if seal is None:
                raise TypeError(f"no sealing {module_display(identity)} was evaluated")
            return ModuleValue(
                identity=identity,
                interface=signature_interface(seal.signature, identity),
                form="sealed",
            )
        context = self.context(identity)
        info = self.info(context.region)
        if info is None or info.kind != "module":
            kind = (
                "a signature"
                if info is not None and info.kind == "signature"
                else ("a computation with module parameters")
            )
            raise module_error(
                "module-application",
                f"{self.written_module_at(identity, self._identity_location(identity))} is {kind}, "
                "not a module",
                self._identity_location(identity),
            )
        tree = self.tree(context.region)
        if isinstance(identity, AppliedModule):
            functor_vid = info.vid
            value = ModuleValue(
                identity=identity,
                interface=self.region_interface(context),
                form="structure",
            )
            return self._ascribe(value, context, functor_vid, identity)
        if info.parameters:
            self._ascribe_functor(identity)
            return ModuleValue(
                identity=identity,
                interface=self.region_interface(context),
                form="functor",
            )
        definition = tree.field(info.vid, "definition")
        if definition is not None:
            value = self.evaluate(definition, context, identity, [0])
        else:
            value = ModuleValue(
                identity=identity,
                interface=self.region_interface(context),
                form="structure",
            )
        return self._ascribe(value, context, info.vid, identity)

    def region_interface(self, context: Context) -> ModuleInterface:
        """The interface of a region instance.

        Parameters
        ----------
        context : Context
            The instance.

        Returns
        -------
        ModuleInterface
            The region's exported names, each origin instantiated.
        """
        interface = self.checked(context.region).interface
        entries: list[InterfaceEntry] = []
        for entry in interface.entries:
            origin = substitute(entry.origin, context.substitution)
            entries.append(entry.with_(origin=origin))
        return ModuleInterface(identity=context.identity, entries=tuple(entries))

    def _ascribe(
        self,
        value: ModuleValue,
        context: Context,
        declaration: str,
        site: ModuleIdentity,
    ) -> ModuleValue:
        """Apply a module declaration's ``: S`` or ``:> S`` to its value."""
        tree = self.tree(context.region)
        transparent = tree.field(declaration, "signature")
        sealed = tree.field(declaration, "sealed")
        if transparent is not None:
            signature = self.signature_expr(transparent, context)
            location = self.vertex_location(context.region, transparent)
            self.match(value, signature, location)
            return value.with_(
                interface=value.interface.with_(
                    entries=tuple(
                        entry
                        for entry in value.interface.entries
                        if signature.item(entry.name) is not None
                    )
                )
            )
        if sealed is not None:
            signature = self.signature_expr(sealed, context)
            location = self.vertex_location(context.region, sealed)
            return self.seal(value, signature, module_display(site), location)
        return value

    def _ascribe_functor(self, functor: ModuleIdentity) -> None:
        """Match a functor's body, at its own parameters, against its result signature.

        A functor's ``: S`` or ``:> S`` is part of the functor. Its body is
        matched against ``S`` where the functor is declared, with every
        parameter known by its signature alone, so a body that matches
        only some arguments is refused at the ascription. Matching commutes
        with instantiation (a realization of the parameters carries the
        generic match to each application's), so an application never
        refuses what this match accepts.

        Parameters
        ----------
        functor : ModuleIdentity
            The functor, as the checking program walks its body.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` or ``sharing-mismatch`` when
            the body does not match the signature.
        TypeError
            If the functor has no region.
        """
        context = self.context(functor)
        info = self.info(context.region)
        if info is None:
            raise TypeError(f"functor {module_display(functor)} has no declaration")
        tree = self.tree(context.region)
        for field in ("signature", "sealed"):
            vid = tree.field(info.vid, field)
            if vid is None:
                continue
            body = ModuleValue(
                identity=functor,
                interface=self.region_interface(context),
                form="structure",
            )
            self.match(
                body,
                self.signature_expr(vid, context),
                self.vertex_location(context.region, vid),
            )

    def evaluate(
        self,
        vid: str,
        context: Context,
        site: ModuleIdentity,
        counter: list[int],
    ) -> ModuleValue:
        """Evaluate a module expression.

        Parameters
        ----------
        vid : str
            The expression's node.
        context : Context
            The region instance it is written in.
        site : ModuleIdentity
            The binding it is part of, which stamps its generative
            applications and its sealings.
        counter : list[int]
            The number of applications and sealings of the binding so far.

        Returns
        -------
        ModuleValue
            The module it denotes.

        Raises
        ------
        ModuleError
            If a name names no module, a non-functor is applied, the
            arity is wrong, or an argument does not match its parameter's
            signature.
        """
        tree = self.tree(context.region)
        kind = tree.kind(vid)
        location = self.vertex_location(context.region, vid)
        if kind == "module_paren":
            inner = tree.field(vid, "module")
            if inner is None:
                raise module_error(
                    "module-application", "empty module expression", location
                )
            return self.evaluate(inner, context, site, counter)
        if kind == "module_path":
            name = tree.field(vid, "name")
            if name is None:
                raise module_error("module-application", "empty module path", location)
            return self.module_named(name, context)
        if kind == "module_seal":
            inner = tree.field(vid, "module")
            signature_vid = tree.field(vid, "signature")
            if inner is None or signature_vid is None:
                raise module_error("module-application", "malformed sealing", location)
            stamp = self._stamp(site, counter)
            value = self.evaluate(inner, context, site, counter)
            signature = self.signature_expr(signature_vid, context)
            return self.seal(value, signature, stamp, location)
        if kind == "module_application":
            functor_vid = tree.field(vid, "functor")
            if functor_vid is None:
                raise module_error(
                    "module-application", "malformed application", location
                )
            functor = self.module_named(functor_vid, context)
            stamp = self._stamp(site, counter)
            arguments = tuple(
                self._argument(item, context, site, counter)
                for item in tree.fields(vid, "arguments")
            )
            return self.apply(functor, arguments, stamp, location)
        raise module_error(
            "module-application", f"{kind!r} is not a module expression", location
        )

    def _argument(
        self,
        vid: str,
        context: Context,
        site: ModuleIdentity,
        counter: list[int],
    ) -> ModuleValue:
        """Evaluate an argument of a functor application.

        A functor's parameter may be bounded by a deduction signature, so an
        argument is a module expression or the name of a deduction, which is
        read as the module of its items (`deduction_value`). Whether the
        parameter takes the one or the other is its signature's to say
        (`match`). No other module expression names a deduction.

        Parameters
        ----------
        vid : str
            The argument's node.
        context : Context
            The region instance the application is written in.
        site : ModuleIdentity
            The binding the application is part of (see `evaluate`).
        counter : list[int]
            The number of applications and sealings of the binding so far.

        Returns
        -------
        ModuleValue
            The module or deduction.

        Raises
        ------
        ModuleError
            As `evaluate`.
        """
        tree = self.tree(context.region)
        kind = tree.kind(vid)
        if kind == "module_paren":
            inner = tree.field(vid, "module")
            if inner is not None:
                return self._argument(inner, context, site, counter)
        if kind == "module_path":
            name = tree.field(vid, "name")
            if name is not None:
                return self.module_named(name, context, deduction=True)
        return self.evaluate(vid, context, site, counter)

    def _stamp(self, site: ModuleIdentity, counter: list[int]) -> str:
        """The site stamp of the next application or sealing of a binding.

        Stamps are taken outermost first, so the binding's whole module
        expression has the binding's display (see `SITE_SEPARATOR`).

        Parameters
        ----------
        site : ModuleIdentity
            The binding.
        counter : list[int]
            The number of the binding's sites stamped so far; incremented.

        Returns
        -------
        str
            The stamp.
        """
        index = counter[0]
        counter[0] += 1
        display = module_display(site)
        return display if index == 0 else f"{display}{SITE_SEPARATOR}{index}"

    def module_named(
        self, vid: str, context: Context, *, deduction: bool = False
    ) -> ModuleValue:
        """The module a name token names.

        Parameters
        ----------
        vid : str
            The token's node.
        context : Context
            The region instance it is written in.
        deduction : bool
            Whether the token may name a deduction instead, as an argument
            of a functor does.

        Returns
        -------
        ModuleValue
            The module, or the deduction as the module of its items.

        Raises
        ------
        ModuleError
            If the token names neither.
        """
        resolution = self.resolution(context.region, vid)
        location = self.vertex_location(context.region, vid)
        text = (
            self.tree(context.region)
            .source[
                int(self.tree(context.region).consts(vid)["start-byte"]) : int(
                    self.tree(context.region).consts(vid)["end-byte"]
                )
            ]
            .decode("utf-8")
        )
        if resolution is None:
            raise module_error(
                "name-unknown", f"no module {text!r} is in scope", location
            )
        if resolution.module is not None:
            return self.value(substitute(resolution.module, context.substitution))
        if resolution.symbol is None:
            raise module_error("name-unknown", f"{text!r} names no module", location)
        symbol = self._instantiate(resolution.symbol, context)
        symbol, path = self.dereference(symbol, resolution.path, location)
        admitted = (
            {"module", "model", "deduction"} if deduction else {"module", "model"}
        )
        if path or not admitted & set(symbol.kinds):
            raise module_error(
                "module-application",
                f"{text!r} is a {', '.join(symbol.kinds) or 'name'}, not a module",
                location,
            )
        return self.value(NestedModule(parent=symbol.module, name=symbol.name))

    def _instantiate(self, symbol: Symbol, context: Context) -> Symbol:
        """A generic symbol as one region instance sees it."""
        return symbol.with_(module=substitute(symbol.module, context.substitution))

    def dereference(
        self, symbol: Symbol, path: tuple[str, ...], location: SourceLocation
    ) -> tuple[Symbol, tuple[str, ...]]:
        """Follow a path through nested modules to the declaration it names.

        Parameters
        ----------
        symbol : Symbol
            The symbol a token's head names.
        path : tuple[str, ...]
            The rest of the token.
        location : SourceLocation
            The token's location.

        Returns
        -------
        tuple[Symbol, tuple[str, ...]]
            The declaration reached and the path left after it (a member
            path of a generated declaration).

        Raises
        ------
        ModuleError
            If a module exports no such member, or a functor is named into
            before it is applied.
        """
        while path and not MODULE_KINDS.isdisjoint(symbol.kinds):
            value = self.value(NestedModule(parent=symbol.module, name=symbol.name))
            if value.form == "functor":
                raise module_error(
                    "module-application",
                    f"functor {self.written_module_at(value.identity, location)} must be applied "
                    f"before its members are named ({path[0]!r})",
                    location,
                )
            name, entry = value.interface.item_named(path)
            if not isinstance(entry, InterfaceEntry):
                raise module_error(
                    "name-unknown",
                    f"module {self.written_module_at(value.identity, location)} exports no {name!r}"
                    + ("" if entry is None else f": {entry.reason}"),
                    location,
                )
            symbol = Symbol(
                module=entry.origin, name=entry.origin_name, kinds=entry.kinds
            )
            path = path[len(name.split(".")) :]
        return symbol, path

    # -- functors -----------------------------------------------------------

    def apply(
        self,
        functor: ModuleValue,
        arguments: tuple[ModuleValue, ...],
        stamp: str,
        location: SourceLocation,
    ) -> ModuleValue:
        """Apply a functor to module arguments.

        Parameters
        ----------
        functor : ModuleValue
            The functor.
        arguments : tuple[ModuleValue, ...]
            The arguments, in parameter order.
        stamp : str
            The application site, which identifies the application of a
            generative functor.
        location : SourceLocation
            Where the application is written.

        Returns
        -------
        ModuleValue
            The application.

        Raises
        ------
        ModuleError
            If the module is not a functor, the arity is wrong, or an
            argument does not match its parameter's signature.
        """
        if functor.form != "functor":
            raise module_error(
                "module-application",
                f"module {self.written_module_at(functor.identity, location)} is not a functor and "
                "takes no arguments",
                location,
            )
        info = self.info(self.context(functor.identity).region)
        parameters = info.parameters if info is not None else ()
        if len(parameters) != len(arguments):
            raise module_error(
                "module-application",
                f"functor {self.written_module_at(functor.identity, location)} takes "
                f"{len(parameters)} module argument(s) "
                f"({', '.join(item.name for item in parameters)}); "
                f"{len(arguments)} given",
                location,
            )
        reason = self.generativity(functor.identity)
        applied = AppliedModule(
            functor=functor.identity,
            arguments=tuple(
                ModuleArgument(parameter=parameter.name, module=argument.identity)
                for parameter, argument in zip(parameters, arguments, strict=True)
            ),
            instance="" if reason is None else stamp,
        )
        self._sites.setdefault(applied, location)
        context = self.context(applied)
        for parameter, argument in zip(parameters, arguments, strict=True):
            signature = self.signature_expr(parameter.signature, context)
            self.match(
                argument,
                signature,
                location,
                parameter=parameter.name,
                requirer=ParameterModule(functor=functor.identity, name=parameter.name),
            )
        if applied not in self.created:
            self.created.append(applied)
        return self.value(applied)

    def generativity(self, functor: ModuleIdentity) -> str | None:
        """Whether applying a functor allocates, and what.

        Parameters
        ----------
        functor : ModuleIdentity
            The functor.

        Returns
        -------
        str | None
            What an application allocates (so each application is a module
            of its own), or ``None`` for an applicative functor.
        """
        if functor in self._generative:
            return self._generative[functor]
        self._generative[functor] = None
        statements: list[Statement] = []
        self.emit(self.context(functor), "checking", statements, set())
        reason = None
        for statement in statements:
            reason = allocation(statement, self.effect_of)
            if reason is not None:
                break
        self._generative[functor] = reason
        return reason

    def effect_of(self, instance: str) -> str:
        """The interface name of an effect instance named in a flat program.

        Parameters
        ----------
        instance : str
            The instance's flat name.

        Returns
        -------
        str
            Its interface's name, as declared (a prelude interface's own
            name for the built-in instances).
        """
        symbol = self._named.get(instance)
        if symbol is None:
            return PROGRAM_INSTANCES.get(instance, "")
        try:
            context = self.context(symbol.module)
        except TypeError, ModuleError:
            return ""
        vid = self.declaring_statement(context.region, symbol.name)
        if vid is None:
            return ""
        tree = self.tree(context.region)
        effect = tree.field(vid, "effect")
        name = tree.field(effect, "name") if effect is not None else None
        if name is None:
            return ""
        resolution = self.resolution(context.region, name)
        if resolution is None or resolution.symbol is None:
            return _raw(tree, name)
        return resolution.symbol.name

    def declaring_statement(self, region: RegionRef, name: str) -> str | None:
        """The statement of a region that declares a name.

        Parameters
        ----------
        region : RegionRef
            The region.
        name : str
            The declared name.

        Returns
        -------
        str | None
            The declaring statement (inside ``export`` and ``implicit``),
            or ``None``.
        """
        statement = self._names_of(region).declaring.get(name)
        return None if statement is None else _unwrap(self.tree(region), statement)

    # -- signatures ---------------------------------------------------------

    def signature(self, identity: ModuleIdentity) -> SignatureValue:
        """The signature a declared signature name denotes.

        Parameters
        ----------
        identity : ModuleIdentity
            The signature's identity (its module and name).

        Returns
        -------
        SignatureValue
            Its items, and the constraints of a ``signature S = T with ...``.

        Raises
        ------
        ModuleError
            If an item is not a form a signature can state.
        """
        value = self._stated_signature(identity)
        if self.judge_laws and identity not in self._law_checked:
            self._law_checked.add(identity)
            for law in value.laws:
                if law.origin == identity:
                    self._check_law_names(value, law)
        return value

    def _stated_signature(self, identity: ModuleIdentity) -> SignatureValue:
        """A declared signature, its laws' names not judged (see `signature`)."""
        found = self._signatures.get(identity)
        if found is not None:
            return found
        context = self.context(identity)
        info = self.info(context.region)
        location = self._identity_location(identity)
        if info is None or info.kind != "signature":
            raise module_error(
                "signature-item",
                f"{self.written_module_at(identity, location)} is not a signature",
                location,
            )
        tree = self.tree(context.region)
        definition = tree.field(info.vid, "definition")
        if definition is not None:
            value = self.signature_expr(definition, context)
            self._signatures[identity] = value
            return value
        if identity in self._signature_stack:
            cycle = self._signature_stack[self._signature_stack.index(identity) :]
            # The scope of a signature in the cycle has the names it includes,
            # which the cycle leaves unread, so no scope writes these.
            raise module_error(
                "module-recursion",
                "signatures include themselves: "
                + " -> ".join(
                    written_module(module_display(item)) for item in (*cycle, identity)
                ),
                location,
            )
        self._signature_stack.append(identity)
        try:
            value = self._declared_signature(identity, context)
        finally:
            self._signature_stack.pop()
        self._signatures[identity] = value
        return value

    def _declared_signature(
        self, identity: ModuleIdentity, context: Context
    ) -> SignatureValue:
        """Read a signature body: its includes, then its own items.

        Parameters
        ----------
        identity : ModuleIdentity
            The signature.
        context : Context
            Its region, uninstantiated.

        Returns
        -------
        SignatureValue
            The signature, its included items merged by the rules of
            `_merge_item`.

        Raises
        ------
        ModuleError
            If an item is not a form a signature can state, or two items
            of one name are neither the same item nor a refinement.
        """
        info = self.info(context.region)
        assert info is not None
        tree = self.tree(context.region)
        items: dict[str, SignatureItem] = {}
        constraints: list[SharingSpec] = []
        laws: list[SignatureLaw] = []
        shared: list[_SharedItem] = []
        for vid in self.statements(context.region):
            if tree.kind(vid) != "signature_include":
                continue
            expression = tree.field(vid, "signature")
            if expression is None:
                raise module_error(
                    "signature-item",
                    "`include` names no signature",
                    self.vertex_location(context.region, vid),
                )
            included = self.signature_expr(expression, context)
            if included.deduction is not None:
                raise module_error(
                    "signature-item",
                    f"`include {included.display}` names a deduction signature, whose "
                    "items are a deduction's; a signature includes declared signatures",
                    self.vertex_location(context.region, vid),
                )
            for item in included.items:
                origin = item.origin if item.origin is not None else included.identity
                self._merge_item(
                    items,
                    item.with_(origin=origin),
                    identity,
                    self.vertex_location(context.region, vid),
                    shared,
                )
            constraints.extend(included.constraints)
            laws.extend(law for law in included.laws if law not in laws)
        statements = self.statements(context.region)
        for declared in self.names(context.region).declarations:
            vid = statements[declared.statement]
            location = self.location(context.region, declared.line, declared.column)
            if tree.kind(vid) in ("exported_decl", "implicit_decl", "meta_decl"):
                raise module_error(
                    "signature-item",
                    f"signature item {declared.name!r} is written with "
                    f"`{tree.kind(vid).removesuffix('_decl')}`; a signature's items "
                    "are plain declarations, all of which a matching module exports",
                    location,
                )
            form = self._item_form(tree, vid, declared.kind, declared.name, location)
            self._merge_item(
                items,
                SignatureItem(
                    name=declared.name,
                    kind=declared.kind,
                    form=form,
                    statement=vid,
                    line=declared.line,
                    column=declared.column,
                ),
                identity,
                location,
                shared,
            )
        for repeated in shared:
            self._check_shared(identity, items, repeated)
        laws.extend(
            SignatureLaw(origin=identity, vid=vid)
            for vid in tree.fields(info.vid, "laws")
        )
        laws.extend(self._view_laws(identity, context.region, items))
        value = SignatureValue(
            identity=identity,
            items=tuple(items.values()),
            constraints=tuple(constraints),
            laws=tuple(laws),
        )
        return value

    @staticmethod
    def _item_form(
        tree: _Tree, vid: str, kind: str, name: str, location: SourceLocation
    ) -> ItemForm:
        """How a signature states one declared name.

        Parameters
        ----------
        tree : _Tree
            The signature's tree.
        vid : str
            The declaring statement.
        kind : str
            The declared name's kind.
        name : str
            The name.
        location : SourceLocation
            Where it is declared.

        Returns
        -------
        ItemForm
            The item's form. A specification states an item by its kind,
            type, or header; any other declaration is stated in full.

        Raises
        ------
        ModuleError
            For a module or a signature given with a body, which a
            signature states by its signature alone (`module M : S`).
        """
        statement = tree.kind(vid)
        if kind in CONSTRUCTOR_KINDS:
            return "member"
        if statement in _SPECIFICATION_FORMS:
            if statement == "family_spec":
                return (
                    "alias" if tree.field(vid, "definition") is not None else "abstract"
                )
            return _SPECIFICATION_FORMS[statement]
        if statement == "morphism_decl":
            return "morphism" if tree.field(vid, "init") is None else "manifest"
        if statement in ("module_decl", "signature_decl"):
            what = "module" if statement == "module_decl" else "signature"
            raise module_error(
                "signature-item",
                f"signature item {name!r} declares a {what} with a body; a signature "
                f"states a nested module by the signature it matches, `module {name} : "
                "S`",
                location,
            )
        return "manifest"

    def _merge_item(
        self,
        items: dict[str, SignatureItem],
        item: SignatureItem,
        signature: ModuleIdentity,
        location: SourceLocation,
        shared: list[_SharedItem],
    ) -> None:
        """Add one item to a signature's items, merging it with one of its name.

        An item reached twice through includes of one declaration is one
        item. Abstract families of one name and kind are one family, so two
        included signatures share it. A signature's own family of a type, or
        with constructors, refines an included abstract family of its name.
        A theory's sorts and operations are the signature's own families
        and computations of their names (`_check_shared`), so including a
        theory states its laws of them. Any other repetition of a name is
        refused.

        Parameters
        ----------
        items : dict[str, SignatureItem]
            The items so far, updated in place.
        item : SignatureItem
            The item to add.
        signature : ModuleIdentity
            The signature being read.
        location : SourceLocation
            Where the item enters the signature.
        shared : list[_SharedItem]
            Receives the pairs of a theory's item and another of its name,
            which must agree once every item is known.

        Raises
        ------
        ModuleError
            With code ``signature-item`` for a repeated name that is not
            one item, a shared abstract family, or a refinement.
        """
        found = items.get(item.name)
        if found is None:
            items[item.name] = item
            return
        if found.origin == item.origin and found.statement == item.statement:
            return
        if (
            found.form == "abstract"
            and item.form == "abstract"
            and self._family_kinds(signature, found)
            == self._family_kinds(signature, item)
        ):
            return
        if (
            found.form == "abstract"
            and found.origin is not None
            and item.origin is None
            and item.kind == "family"
            and item.form in ("alias", "manifest")
        ):
            items[item.name] = item
            return
        stated = self._names_theory(found.origin), self._names_theory(item.origin)
        if any(stated):
            kept, dropped = (found, item) if stated[1] else (item, found)
            items[item.name] = kept
            shared.append(_SharedItem(kept=kept, theory=dropped, location=location))
            return
        sources = sorted(
            {
                self.written_module_at(
                    signature if entry.origin is None else entry.origin, location
                )
                for entry in (found, item)
            }
        )
        raise module_error(
            "signature-item",
            f"signature {self.written_module_at(signature, location)} specifies {item.name!r} twice "
            f"(from {' and '.join(sources)}); only abstract families of one kind are "
            "shared, and only a signature's own family of a type or with constructors "
            "refines an included abstract family",
            location,
        )

    def _check_shared(
        self,
        signature: ModuleIdentity,
        items: Mapping[str, SignatureItem],
        shared: _SharedItem,
    ) -> None:
        """Refuse a theory's item another item of its name does not state.

        A sort is a family without parameters or indices, and an operation
        a pure computation of the operation's type. The types agree when
        they are equal once each family the signature defines as a type is
        read as that type.

        Parameters
        ----------
        signature : ModuleIdentity
            The signature that includes the theory.
        items : Mapping[str, SignatureItem]
            All its items.
        shared : _SharedItem
            The theory's item and the one that stands for it.

        Raises
        ------
        ModuleError
            With code ``signature-item``, where the two meet.
        """
        aliases = {
            item.name: self._alias_definition(signature, item)
            for item in items.values()
            if item.form == "alias"
        }

        def unfold(node: dx.Model) -> dx.Model | None:
            if isinstance(node, QiecTypeName) and node.name in aliases:
                return map_type(aliases[node.name], unfold)
            return None

        def stated(item: SignatureItem) -> str:
            walked = self.walk_item(signature, item)
            if isinstance(walked, QiecFamilySpec | QiecFamilyDecl):
                parameters = len(walked.parameters) + len(walked.indices)
                return (
                    "a family of types"
                    if not parameters
                    else f"a family with {parameters} parameter(s)"
                )
            if isinstance(walked, QiecComputationSpec) and not walked.binders:
                types = [
                    _display_type(map_type(part, unfold), str)
                    for part in (
                        *(parameter.type_expr for parameter in walked.parameters),
                        walked.result_type,
                    )
                ]
                row = walked.effects
                effects = " with effects" if row.entries or row.tail else ""
                return (
                    f"a computation ({', '.join(types[:-1])}) -> {types[-1]}{effects}"
                )
            return f"a {item.kind} of another form"

        required, given = stated(shared.theory), stated(shared.kept)
        if required == given:
            return
        origin = shared.theory.origin
        if origin is None:
            raise TypeError("a theory's item has the theory as its origin")
        name = shared.kept.name
        raise module_error(
            "signature-item",
            f"signature {self.written_module_at(signature, shared.location)} includes "
            f"theory {self.written_module_at(origin, shared.location)}, whose {name!r} "
            f"is {required}, and states {name!r} as {given}; a theory's laws are "
            "stated of the items of its names, so the two must agree",
            shared.location,
        )

    def _alias_definition(
        self, signature: ModuleIdentity, item: SignatureItem
    ) -> QiecTypeExpr:
        """The type a signature defines a family as, as written.

        Parameters
        ----------
        signature : ModuleIdentity
            The signature.
        item : SignatureItem
            A family item with a definition.

        Returns
        -------
        QiecTypeExpr
            The type.
        """
        walked = self.walk_item(signature, item)
        if not isinstance(walked, QiecFamilySpec) or walked.definition is None:
            raise TypeError(f"family item {item.name!r} walked to {walked.kind}")
        return walked.definition

    def _names_theory(self, identity: ModuleIdentity | None) -> bool:
        """Whether an identity names a declared theory.

        Parameters
        ----------
        identity : ModuleIdentity | None
            A name declared in a module, or None.

        Returns
        -------
        bool
            Whether a ``theory`` declares it.
        """
        return (
            identity is not None
            and self._declared_as(identity, frozenset({"theory_decl"})) is not None
        )

    def _state(self, identity: NestedModule, source: StatedSource) -> Context:
        """The region of the signature a theory or a view states.

        Parameters
        ----------
        identity : NestedModule
            The theory or the view.
        source : StatedSource
            The signature it states.

        Returns
        -------
        Context
            The signature's region, its generic identity instantiated as
            the theory or the view.
        """
        file = StatedSignature(declaration=identity)
        first = source.places[0]
        place = self._flat_location(first.line, first.col)
        loaded = load_source(
            ModuleSource(identity=file, text=source.text, label=place.file)
        )
        self._stated[file] = (loaded, source)
        region = self.child(RegionRef(file=file), STATED_NAME)
        if region is None:
            raise TypeError("a stated source declares one signature")
        return Context(region, identity, {self.generic(region): identity})

    def _theory_value(self, symbol: Symbol) -> TheoryValue:
        """A declared theory, elaborated.

        Parameters
        ----------
        symbol : Symbol
            The theory.

        Returns
        -------
        TheoryValue
            Its presentation, its sorts' and operations' names as written.

        Raises
        ------
        ModuleError
            With code ``signature-item``, where the theory layer refuses
            the theory.
        """
        found: dict[NestedModule, Statement] = {}
        self._theory_parts(symbol, found)
        layer = TheoryLayer()
        try:
            for statement in found.values():
                if not isinstance(statement, TheoryDecl | ViewDecl):
                    raise TypeError(f"a theory names {type(statement).__name__}")
                layer.declare(statement)
        except TheoryError as error:
            raise self._theory_refusal(error) from error
        last = found[NestedModule(parent=symbol.module, name=symbol.name)]
        if not isinstance(last, TheoryDecl):
            raise TypeError(f"{symbol.name!r} is not a theory")
        return layer.theory(last.name)

    def _theory_refusal(self, error: TheoryError) -> ModuleError:
        """A refusal of the theory layer, located in its file."""
        return module_error(
            "signature-item",
            error.message,
            self._flat_location(error.line, error.col),
        )

    def _refuse_unstatable(self, symbol: Symbol, location: SourceLocation) -> None:
        """Refuse a theory no signature states where one is used as one.

        Parameters
        ----------
        symbol : Symbol
            A signature or a theory.
        location : SourceLocation
            The use.

        Raises
        ------
        ModuleError
            With code ``signature-item``, for a theory whose sorts depend
            on the elements of other sorts.
        """
        if "theory" not in symbol.kinds:
            return
        reason = unstatable(self._theory_value(symbol), symbol.name)
        if reason is not None:
            raise module_error("signature-item", reason, location)

    def _theory_source(self, identity: NestedModule) -> StatedSource:
        """The signature a declared theory states.

        Parameters
        ----------
        identity : NestedModule
            The theory.

        Returns
        -------
        StatedSource
            The signature.

        Raises
        ------
        ModuleError
            With code ``signature-item``, if the theory is refused.
        """
        value = self._theory_value(
            Symbol(module=identity.parent, name=identity.name, kinds=("theory",))
        )
        return state_theory(value)

    def _view_signature(self, context: Context, vid: str) -> Symbol | None:
        """The signature a view maps a theory into, if its codomain is one.

        Parameters
        ----------
        context : Context
            The region instance that declares the view.
        vid : str
            A statement.

        Returns
        -------
        Symbol | None
            The signature; ``None`` for a view into a theory and for any
            other statement.
        """
        tree = self.tree(context.region)
        inner = _unwrap(tree, vid)
        if tree.kind(inner) != "view_decl":
            return None
        codomain = tree.field(inner, "codomain")
        if codomain is None:
            return None
        resolution = self.resolution(context.region, codomain)
        if resolution is None or resolution.symbol is None:
            return None
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context),
            resolution.path,
            self.vertex_location(context.region, codomain),
        )
        return symbol if "signature" in symbol.kinds and not path else None

    def _view_laws(
        self,
        signature: ModuleIdentity,
        region: RegionRef,
        items: Mapping[str, SignatureItem],
    ) -> Iterator[SignatureLaw]:
        """The laws the views into a signature state of it.

        A view into a signature is declared beside it, so the signature
        states the same laws wherever it is used.

        Parameters
        ----------
        signature : ModuleIdentity
            The signature.
        region : RegionRef
            Its region.
        items : Mapping[str, SignatureItem]
            Its items.

        Yields
        ------
        SignatureLaw
            The block of laws of each view, in source order.

        Raises
        ------
        ModuleError
            With code ``signature-item``, at the view, if it is not a
            morphism of the theory into the signature.
        """
        info = self.info(region)
        if info is None or not isinstance(signature, NestedModule):
            raise TypeError("a declared signature has a region inside a module")
        parent = self.context(signature.parent)
        for vid in self.statements(parent.region):
            symbol = self._view_signature(parent, vid)
            if symbol is None or signature != NestedModule(
                parent=symbol.module, name=symbol.name
            ):
                continue
            tree = self.tree(parent.region)
            inner = _unwrap(tree, vid)
            name_vid, domain_vid = (
                tree.field(inner, "name"),
                tree.field(inner, "domain"),
            )
            if name_vid is None or domain_vid is None:
                raise TypeError("a view has a name and a domain")
            theory = self._theory_symbol(parent, domain_vid, "theory")
            if theory is None:
                raise module_error(
                    "signature-item",
                    f"view {_raw(tree, name_vid)!r} maps {_raw(tree, domain_vid)!r}, "
                    "which is not a theory, into a signature",
                    self.vertex_location(parent.region, domain_vid),
                )
            value = self._theory_value(theory)
            families: list[str] = []
            computations: dict[str, QiecComputationSpec] = {}
            for item in items.values():
                if item.kind not in ("family", "computation"):
                    continue
                if item.form == "member":
                    continue
                walked = self.walk_item(signature, item)
                if isinstance(walked, QiecComputationSpec):
                    computations[item.name] = walked
                elif isinstance(walked, QiecFamilySpec | QiecFamilyDecl) and not (
                    walked.parameters or walked.indices
                ):
                    families.append(item.name)
            identity = NestedModule(parent=parent.identity, name=_raw(tree, name_vid))
            decl = self._walked_view(parent, vid)
            try:
                source = state_view(decl, value, theory.name, families, computations)
            except TheoryError as error:
                raise self._theory_refusal(error) from error
            if not source.laws:
                continue
            stated = self._state(identity, source)
            self._contexts[identity] = stated
            stated_info = self.info(stated.region)
            assert stated_info is not None
            for block in self.tree(stated.region).fields(stated_info.vid, "laws"):
                yield SignatureLaw(origin=identity, vid=block)

    def _walked_view(self, context: Context, vid: str) -> ViewDecl:
        """A view declaration, its names as written.

        Parameters
        ----------
        context : Context
            The region instance that declares it.
        vid : str
            Its statement.

        Returns
        -------
        ViewDecl
            The view, its lines counted through the whole program.
        """
        tree = self.tree(context.region)
        tree.set_view(NameView(line_offset=self.offsets.get(context.region.file, 0)))
        (walked,) = walk_statements(
            tree,
            self.names(context.region),
            ((self.statements(context.region).index(vid), vid),),
            self._loaded(context.region.file).source.label,
        ).statements
        if not isinstance(walked, ViewDecl):
            raise TypeError(f"a view walked to {type(walked).__name__}")
        return walked

    def _family_kinds(
        self, signature: ModuleIdentity, item: SignatureItem
    ) -> tuple[tuple[str, ...], int, str]:
        """The parameter kinds, index count and kind of an abstract family item."""
        spec = self.walk_item(signature, item)
        if not isinstance(spec, QiecFamilySpec):
            raise TypeError(f"family item {item.name!r} walked to {type(spec)}")
        return _kinds(spec.parameters), len(spec.indices), spec.result_kind.kind

    def item_region(self, signature: ModuleIdentity, item: SignatureItem) -> Context:
        """The signature region whose body declares an item.

        Parameters
        ----------
        signature : ModuleIdentity
            The signature the item belongs to.
        item : SignatureItem
            The item.

        Returns
        -------
        Context
            The uninstantiated region of the item's declaring signature:
            the signature itself, or the included signature it came from.
        """
        return self.context(item.origin if item.origin is not None else signature)

    def walk_item(self, signature: ModuleIdentity, item: SignatureItem) -> Statement:
        """An item's declaring statement, walked with no names resolved.

        Parameters
        ----------
        signature : ModuleIdentity
            The signature the item belongs to.
        item : SignatureItem
            The item.

        Returns
        -------
        Statement
            The walked statement, names spelled as written.

        Raises
        ------
        TypeError
            If the statement walks to nothing.
        """
        context = self.item_region(signature, item)
        tree = self.tree(context.region)
        tree.set_view(NameView())
        statements = self.statements(context.region)
        walked = walk_statements(
            tree,
            self.names(context.region),
            ((statements.index(item.statement), item.statement),),
            self._loaded(context.region.file).source.label,
        ).statements
        if not walked:
            raise TypeError(f"signature item {item.name!r} walks to no statement")
        return walked[0]

    def signature_expr(self, vid: str, context: Context) -> SignatureValue:
        """Evaluate a signature expression: a name refined by sharing.

        Parameters
        ----------
        vid : str
            The ``signature_expr`` node.
        context : Context
            The region instance it is written in.

        Returns
        -------
        SignatureValue
            The named signature with the constraints added.

        Raises
        ------
        ModuleError
            If the name is not a signature, or a constraint names an item
            that is not an abstract family of it.
        """
        tree = self.tree(context.region)
        core = tree.field(vid, "core")
        if core is not None:

            def instance_symbol(token: str) -> Symbol | None:
                resolution = self.resolution(context.region, token)
                if resolution is None or resolution.symbol is None:
                    return None
                symbol, path = self.dereference(
                    self._instantiate(resolution.symbol, context),
                    resolution.path,
                    self.vertex_location(context.region, token),
                )
                return None if path else symbol

            return self.deduction_signature_value(
                self._declaration_named(
                    context, core, "deduction_signature", "deduction signature"
                ),
                self._bound_weights(context.region, vid, instance_symbol),
            )
        base = tree.field(vid, "base")
        location = self.vertex_location(context.region, vid)
        if base is None:
            raise module_error("signature-item", "empty signature expression", location)
        resolution = self.resolution(context.region, base)
        if resolution is None or resolution.symbol is None:
            raise module_error(
                "name-unknown",
                f"no signature {_raw(tree, base)!r} is in scope",
                location,
            )
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context), resolution.path, location
        )
        if path or SIGNATURE_KINDS.isdisjoint(symbol.kinds):
            raise module_error(
                "signature-item", f"{_raw(tree, base)!r} is not a signature", location
            )
        self._refuse_unstatable(symbol, location)
        signature = self.signature(NestedModule(parent=symbol.module, name=symbol.name))
        constraints = list(signature.constraints)
        for constraint in tree.fields(vid, "constraints"):
            name_vid = tree.field(constraint, "name")
            alphabet_vid = tree.field(constraint, "alphabet")
            form: SharingForm = "family" if alphabet_vid is None else "alphabet"
            target_vid = (
                tree.field(constraint, "type") if alphabet_vid is None else alphabet_vid
            )
            if name_vid is None or target_vid is None:
                raise module_error(
                    "signature-item", "malformed sharing constraint", location
                )
            name = _raw(tree, name_vid)
            constraint_location = self.vertex_location(context.region, constraint)
            self._check_sharing_item(signature, name, form, constraint_location)
            if form == "alphabet":
                self._shared_alphabet(context, target_vid)
            constraints.append(
                SharingSpec(
                    name=name,
                    target_vid=target_vid,
                    written_in=context.identity,
                    form=form,
                    line=constraint_location.line,
                    column=constraint_location.column,
                )
            )
        return signature.with_(constraints=tuple(constraints))

    def _check_sharing_item(
        self,
        signature: SignatureValue,
        name: str,
        form: SharingForm,
        location: SourceLocation,
    ) -> None:
        """Check that a sharing constraint names an item of its form.

        A family constraint fixes an abstract family (or a family alias)
        and an alphabet constraint an alphabet; the refusal of either names
        the form the item has, when it has one.

        Parameters
        ----------
        signature : SignatureValue
            The signature the constraint refines.
        name : str
            The item it names.
        form : SharingForm
            Its keyword.
        location : SourceLocation
            The constraint.

        Raises
        ------
        ModuleError
            With code ``signature-item`` when the signature has no item of
            that name and form.
        """
        item = signature.item(name)
        forms = ("abstract", "alias") if form == "family" else ("alphabet",)
        if item is not None and item.form in forms:
            return
        what = "abstract family" if form == "family" else "alphabet"
        message = (
            f"`with {form} {name}` names no {what} of signature "
            f"{signature.written(self.spelling_at(location))}"
        )
        if item is not None and item.form == "alphabet":
            message += (
                f"; {name} is an alphabet, which `with alphabet {name} = ...` shares"
            )
        elif item is not None and item.form in ("abstract", "alias"):
            message += f"; {name} is a family, which `with family {name} = ...` fixes"
        raise module_error("signature-item", message, location)

    def _shared_alphabet(self, context: Context, vid: str) -> Symbol:
        """The alphabet the right side of an alphabet constraint names.

        The path names an alphabet item of a module known by its signature,
        or an alphabet a module declares (an enumerated object, or an index
        sort of constructors without arguments); an object declared as
        another object names that object's declaration.

        Parameters
        ----------
        context : Context
            The region instance the constraint is written in.
        vid : str
            The path's node.

        Returns
        -------
        Symbol
            The declaration of the alphabet.

        Raises
        ------
        ModuleError
            With code ``name-unknown`` when the path names nothing in
            scope, or ``signature-item`` when it names no alphabet.
        """
        tree = self.tree(context.region)
        location = self.vertex_location(context.region, vid)
        written = _raw(tree, vid)
        resolution = self.resolution(context.region, vid)
        if resolution is None or resolution.symbol is None:
            raise module_error(
                "name-unknown", f"no alphabet {written!r} is in scope", location
            )
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context), resolution.path, location
        )
        if path or self._alphabet(symbol) is None:
            raise module_error(
                "signature-item",
                f"{written} is not an alphabet; the right side of `with alphabet` "
                "names an alphabet: an alphabet item of a module parameter, or an "
                "enumerated object or an index sort of constructors without "
                "arguments",
                location,
            )
        return self._alphabet_declaration(symbol)

    def _alphabet_declaration(self, symbol: Symbol) -> Symbol:
        """The declaration an alphabet names, following object aliases.

        Parameters
        ----------
        symbol : Symbol
            An alphabet.

        Returns
        -------
        Symbol
            The declaration it names: itself, unless it is an object
            declared as another object.
        """
        seen: set[tuple[ModuleIdentity, str]] = set()
        while (key := (symbol.module, symbol.name)) not in seen:
            seen.add(key)
            declaration = self.declaration(symbol, "checking")
            if not (
                isinstance(declaration, ObjectDecl)
                and isinstance(declaration.init, TypeFromExpr)
                and isinstance(declaration.init.expr, TypeName)
            ):
                return symbol
            referenced = self._named.get(declaration.init.expr.name)
            if referenced is None:
                return symbol
            symbol = referenced
        return symbol

    def constraint_realization(
        self, constraint: SharingSpec, mode: Mode
    ) -> Realization:
        """What the right side of a sharing constraint realizes to.

        Parameters
        ----------
        constraint : SharingSpec
            The constraint.
        mode : Mode
            The program being built.

        Returns
        -------
        Realization
            The type a family constraint states, or the declaration of the
            alphabet an alphabet constraint names.
        """
        if constraint.form == "family":
            return self.realize_type(
                constraint.target_vid, constraint.written_in, constraint, mode
            )
        return self.realize(
            self._shared_alphabet(
                self.context(constraint.written_in), constraint.target_vid
            ),
            mode,
        )

    def item_realization(
        self, item: SignatureItem, symbol: Symbol, mode: Mode
    ) -> Realization:
        """What a module's realization of a signature item is, for sharing.

        An alphabet is the declaration it names, so an object declared as
        another object shares that object's alphabet; any other item is
        its realization.

        Parameters
        ----------
        item : SignatureItem
            The item.
        symbol : Symbol
            The module's declaration of it.
        mode : Mode
            The program being built.

        Returns
        -------
        Realization
            The realization a sharing constraint on the item compares.
        """
        if item.form == "alphabet":
            return self.realize(self._alphabet_declaration(symbol), mode)
        return self.realize(symbol, mode)

    # -- deductions as modules ----------------------------------------------

    def _declared_as(
        self, identity: ModuleIdentity, kinds: frozenset[str]
    ) -> tuple[Context, str] | None:
        """The region instance and statement declaring a nested name of a kind.

        Parameters
        ----------
        identity : ModuleIdentity
            A name declared in a module, as a nested identity.
        kinds : frozenset[str]
            The statement kinds accepted.

        Returns
        -------
        tuple[Context, str] | None
            The declaring module's instance and the statement, or ``None``
            when the identity names no such declaration.
        """
        if not isinstance(identity, NestedModule):
            return None
        try:
            context = self.context(identity.parent)
        except TypeError:
            return None
        vid = self.declaring_statement(context.region, identity.name)
        if vid is None or self.tree(context.region).kind(vid) not in kinds:
            return None
        return context, vid

    def _declaration_named(
        self, context: Context, vid: str, kind: str, what: str
    ) -> NestedModule:
        """The declaration a name token names, which must be of a kind.

        Parameters
        ----------
        context : Context
            The region instance the token is written in.
        vid : str
            The token.
        kind : str
            The declaration kind required.
        what : str
            The kind as people read it, for refusals.

        Returns
        -------
        NestedModule
            The declaration, as a nested identity of its module.

        Raises
        ------
        ModuleError
            If the token names nothing in scope or a declaration of
            another kind.
        """
        tree = self.tree(context.region)
        location = self.vertex_location(context.region, vid)
        resolution = self.resolution(context.region, vid)
        if resolution is None or resolution.symbol is None:
            raise module_error(
                "name-unknown", f"no {what} {_raw(tree, vid)!r} is in scope", location
            )
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context), resolution.path, location
        )
        if path or kind not in symbol.kinds:
            raise module_error(
                "signature-item", f"{_raw(tree, vid)!r} is not a {what}", location
            )
        return NestedModule(parent=symbol.module, name=symbol.name)

    def _names_view(self, context: Context, vid: str) -> bool:
        """Whether a name token names a view.

        Parameters
        ----------
        context : Context
            The region instance the token is written in.
        vid : str
            The token.

        Returns
        -------
        bool
            Whether it resolves to a ``view`` declaration.
        """
        resolution = self.resolution(context.region, vid)
        if resolution is None or resolution.symbol is None:
            return False
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context),
            resolution.path,
            self.vertex_location(context.region, vid),
        )
        return not path and "view" in symbol.kinds

    def deduction_closure(
        self, identity: NestedModule, path: tuple[NestedModule, ...] = ()
    ) -> tuple[NestedModule, ...]:
        """The deduction signatures a deduction or a signature includes.

        Parameters
        ----------
        identity : NestedModule
            A deduction or a deduction signature.
        path : tuple[NestedModule, ...]
            The signatures being included, to refuse a cycle.

        Returns
        -------
        tuple[NestedModule, ...]
            Every signature it extends, directly or not, bases first; a
            signature is included in its own closure.

        Raises
        ------
        ModuleError
            If an ``extends`` entry names no deduction signature, or the
            signatures extend one another in a cycle.
        """
        found = self._declared_as(identity, _DEDUCTION_STATEMENTS)
        if found is None:
            raise TypeError(f"{module_display(identity)} declares no deduction")
        context, vid = found
        if identity in path:
            raise module_error(
                "module-recursion",
                "deduction signatures extend one another in a cycle: "
                + " -> ".join(item.name for item in (*path, identity)),
                self.vertex_location(context.region, vid),
            )
        tree = self.tree(context.region)
        out: list[NestedModule] = []
        for child in tree.positional(vid):
            if tree.kind(child) != "deduction_extends":
                continue
            for extension in tree.fields(child, "signatures"):
                name = tree.field(extension, "name")
                if name is None or self._names_view(context, name):
                    # A view extends the deduction by structure, not by a
                    # signature's rules.
                    continue
                core = self._declaration_named(
                    context, name, "deduction_signature", "deduction signature"
                )
                for item in self.deduction_closure(core, (*path, identity)):
                    if item not in out:
                        out.append(item)
        if tree.kind(vid) == "deduction_signature_decl" and identity not in out:
            out.append(identity)
        return tuple(out)

    def _walked(self, identity: NestedModule, kind: str) -> Statement:
        """The walked declaration a nested identity names."""
        walked = self.declaration(
            Symbol(module=identity.parent, name=identity.name, kinds=(kind,)),
            "checking",
        )
        if walked is None:
            raise TypeError(f"{module_display(identity)} has no declaration")
        return walked

    def _composed(self, identity: NestedModule) -> DeductionDecl:
        """A deduction, or a signature, composed from the parts it names.

        The parts are walked as the checking program has them, so their
        names are flat, and composed by `compose_deductions` exactly as the
        program will be: a signature's schemata are instantiated, and a
        deduction takes its lexicon modules. A signature is composed as a
        deduction extending it with nothing of its own and no lexicon.

        Parameters
        ----------
        identity : NestedModule
            A deduction or a deduction signature.

        Returns
        -------
        DeductionDecl
            The composed deduction.

        Raises
        ------
        ModuleError
            If the parts do not compose.
        """
        found = self._composed_cache.get(identity)
        if found is not None:
            return found
        parts: list[Statement] = []
        for core in self.deduction_closure(identity):
            signature = self._walked(core, "deduction_signature")
            assert isinstance(signature, DeductionSignatureDecl)
            parts.append(signature.with_(deriving=()))
        declared = self._declared_as(identity, frozenset({"deduction_decl"}))
        if declared is None:
            signature = parts[-1]
            assert isinstance(signature, DeductionSignatureDecl)
            context, vid = self._declared_as(identity, _DEDUCTION_STATEMENTS) or (
                None,
                "",
            )
            assert context is not None
            deduction = signature_probe(signature.name)
        else:
            context, vid = declared
            tree = self.tree(context.region)
            for child in tree.positional(vid):
                if tree.kind(child) != "deduction_lexicon_modules":
                    continue
                for name in tree.fields(child, "lexicons"):
                    parts.append(
                        self._walked(
                            self._declaration_named(
                                context, name, "lexicon", "lexicon module"
                            ),
                            "lexicon",
                        )
                    )
            walked = self._walked(identity, "deduction")
            assert isinstance(walked, DeductionDecl)
            deduction = walked.with_(deriving=())
            # Slot types in a refinement depend on the sorts of its base,
            # including any sorts introduced by signatures the base extends.
            parents = {identity}
            owner, body = context, vid
            while True:
                source = self.tree(owner.region)
                base = next(
                    (
                        source.field(child, "base")
                        for child in source.positional(body)
                        if source.kind(child) == "deduction_refines"
                    ),
                    None,
                )
                if base is None:
                    break
                parent = self._declaration_named(owner, base, "deduction", "deduction")
                if parent in parents:
                    break
                parents.add(parent)
                for core in self.deduction_closure(parent):
                    inherited = self._walked(core, "deduction_signature")
                    assert isinstance(inherited, DeductionSignatureDecl)
                    parts.append(inherited.with_(deriving=()))
                base_decl = self._walked(parent, "deduction")
                assert isinstance(base_decl, DeductionDecl)
                parts.append(base_decl.with_(deriving=(), lexicons=()))
                located = self._declared_as(parent, frozenset({"deduction_decl"}))
                assert located is not None
                owner, body = located
        # A view the deduction or a signature it includes extends, with the
        # theories its domain is built from, composes its structure.
        structure: dict[NestedModule, Statement] = {}
        for part in (*self.deduction_closure(identity), identity):
            for view in self._extended_views(part):
                self._theory_parts(view, structure)
        parts.extend(structure.values())
        sorts: dict[str, Statement] = {}
        rules = [
            rule
            for part in (*parts, deduction)
            if isinstance(part, DeductionSignatureDecl | DeductionDecl)
            for rule in part.rules
        ]
        for rule in rules:
            for binder in rule.parameters:
                if isinstance(binder, QiecIndexBinder) and isinstance(
                    binder.sort, QiecUserIndexSort
                ):
                    symbol = self._named.get(binder.sort.name)
                    if symbol is not None and binder.sort.name not in sorts:
                        declaration = self.declaration(symbol, "checking")
                        if declaration is not None:
                            sorts[binder.sort.name] = declaration
        called = _called_names(
            part
            for part in (*parts, deduction)
            if isinstance(part, DeductionSignatureDecl | DeductionDecl)
        )
        computations = self._rule_computations(called)
        data = self._slot_data(
            (
                item
                for part in (*parts, deduction)
                if isinstance(part, DeductionSignatureDecl | DeductionDecl)
                for item in part.item_constructors
            ),
            computations,
            called,
        )
        try:
            module = compose_deductions(
                Module(
                    statements=(
                        *sorts.values(),
                        *data,
                        *computations,
                        *parts,
                        deduction,
                    )
                )
            )
        except CompositionError as error:
            raise module_error(
                "signature-item", str(error), self.vertex_location(context.region, vid)
            ) from error
        composed = next(
            statement
            for statement in module.statements
            if isinstance(statement, DeductionDecl) and statement.name == deduction.name
        )
        self._composed_cache[identity] = composed
        return composed

    def _extended_views(self, identity: NestedModule) -> tuple[Symbol, ...]:
        """The views a deduction or a deduction signature extends.

        Parameters
        ----------
        identity : NestedModule
            The deduction or the signature.

        Returns
        -------
        tuple[Symbol, ...]
            Each view its ``extends`` entries name, in order.
        """
        found = self._declared_as(identity, _DEDUCTION_STATEMENTS)
        if found is None:
            return ()
        context, vid = found
        tree = self.tree(context.region)
        views: list[Symbol] = []
        for child in tree.positional(vid):
            if tree.kind(child) != "deduction_extends":
                continue
            for extension in tree.fields(child, "signatures"):
                name = tree.field(extension, "name")
                if name is None or not self._names_view(context, name):
                    continue
                resolution = self.resolution(context.region, name)
                assert resolution is not None and resolution.symbol is not None
                views.append(self._instantiate(resolution.symbol, context))
        return tuple(views)

    def _theory_parts(
        self, symbol: Symbol, found: dict[NestedModule, Statement]
    ) -> None:
        """Add a theory or view, and the theories and views it names, first.

        Parameters
        ----------
        symbol : Symbol
            A theory or a view.
        found : dict[NestedModule, Statement]
            The walked declarations gathered so far, each after those it
            names; extended in place.
        """
        identity = NestedModule(parent=symbol.module, name=symbol.name)
        if identity in found:
            return
        declared = self._declared_as(identity, frozenset({"theory_decl", "view_decl"}))
        if declared is None:
            return
        context, vid = declared
        consts = self.tree(context.region).consts(vid)
        start, end = int(consts["start-byte"]), int(consts["end-byte"])
        for resolution in self.checked(context.region).resolutions:
            named = resolution.symbol
            if (
                start <= resolution.start < end
                and named is not None
                and {"theory", "view"} & set(named.kinds)
                and NestedModule(parent=named.module, name=named.name) != identity
            ):
                self._theory_parts(self._instantiate(named, context), found)
        statement = self.declaration(symbol, "checking")
        if statement is not None:
            found[identity] = statement

    def _rule_computations(
        self, called: Iterable[str]
    ) -> tuple[QiecComputationDecl, ...]:
        """The declarations of the computations that rules call.

        A rule's conclusion and its guard may call computations, which
        composing the rule tells from the deduction's symbols by their
        declarations.

        Parameters
        ----------
        called : Iterable[str]
            The names the rules apply (`_called_names`).

        Returns
        -------
        tuple[QiecComputationDecl, ...]
            Each computation a rule applies, once.
        """
        found: dict[str, QiecComputationDecl] = {}
        for name in called:
            symbol = self._named.get(name)
            if symbol is None:
                continue
            declaration = self.declaration(symbol, "checking")
            if isinstance(declaration, QiecComputationDecl):
                found[declaration.name] = declaration
        return tuple(found.values())

    def _slot_data(
        self,
        constructors: Iterable[DeductionItemConstructor],
        computations: Iterable[QiecComputationDecl],
        called: Iterable[str],
    ) -> tuple[QiecFamilyDecl | SyntaxDecl, ...]:
        """The declarations of the data a deduction's slots and calls hold.

        A slot's type is a declared family or an object sort of a term
        syntax, and the families its constructors' fields reach are data of
        the slot too, so composing the constructors needs each of them as
        the flat program declares it.

        Parameters
        ----------
        constructors : Iterable[DeductionItemConstructor]
            The item constructors, with flat names.
        computations : Iterable[QiecComputationDecl]
            The computations the rules call, whose arguments a rule may build.
        called : Iterable[str]
            The names the rules apply, among them members of families.

        Returns
        -------
        tuple[QiecFamilyDecl | SyntaxDecl, ...]
            The families and syntaxes that the data slots and the parameters
            reach, each once.
        """
        pending = [
            name
            for constructor in constructors
            for slot in constructor.slots
            if isinstance(slot, DataSlot)
            for name in _qiec_type_names(slot.type)
        ]
        pending.extend(
            name
            for computation in computations
            for parameter in computation.parameters
            for name in _qiec_type_names(parameter.type_expr)
        )
        pending.extend(name.rpartition(".")[0] for name in called if "." in name)
        found: dict[str, QiecFamilyDecl | SyntaxDecl] = {}
        seen: set[str] = set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            declaration = self._data_declaration(name)
            if declaration is None or declaration.name in found:
                continue
            found[declaration.name] = declaration
            if isinstance(declaration, QiecFamilyDecl):
                pending.extend(_qiec_type_names(declaration))
            else:
                pending.extend(declaration.extends)
        return tuple(found.values())

    def _data_declaration(self, name: str) -> QiecFamilyDecl | SyntaxDecl | None:
        """The declaration of a type a data slot may name.

        Parameters
        ----------
        name : str
            A flat type name: a family, or a sort ``Sig.S`` of a syntax.

        Returns
        -------
        QiecFamilyDecl | SyntaxDecl | None
            The family, or the syntax declaring the sort; ``None`` for a
            name that is neither, such as a type parameter, which the slot
            check then refuses with the reason.
        """
        symbol = self._named.get(name)
        if symbol is not None:
            declaration = self.declaration(symbol, "checking")
            if isinstance(declaration, QiecFamilyDecl | SyntaxDecl):
                return declaration
        parent = split_member(name)
        if parent is None:
            return None
        symbol = self._named.get(parent[0])
        if symbol is None:
            return None
        declaration = self.declaration(symbol, "checking")
        return declaration if isinstance(declaration, SyntaxDecl) else None

    def deduction_signature_value(
        self, identity: NestedModule, weights: BoundWeights | None = None
    ) -> SignatureValue:
        """The signature ``Deduction extends S`` of a deduction signature ``S``.

        Its items are the item family ``Item``, the family of each sort ``S``
        declares, and their constructors, one
        per atom and binder ``S`` declares or includes (and the bound
        variable item when it has binders), with the slot sorts ``S``'s own
        rules fix (`deduction_symbols`): a slot is a chart position or an item
        where they decide it, and otherwise belongs to an open class whose
        sort each extension fixes, so generic code holds such a slot
        abstractly. An atom the rules never mention is open: its arity is
        each extension's to fix, and generic code over the signature
        requires of it what its own uses fix (`deduction_requirements`).

        Its other items are the members every deduction provides
        (`quivers.dsl.deduction_interface`): the weight sort ``W`` and its
        semiring operations, abstract unless the bound fixes the semiring
        (``Deduction[W = I] extends S``); the weighted fact list and the
        queries over it; and, when the fixed semiring's algebra is Boolean,
        the finite witnesses, which are otherwise withheld with the reason.
        An atom of ``S`` is a value and a provided family a type, so an atom
        named as a family (``W``) leaves the family and every member below
        it stated; an atom named as a reserved provided value is refused
        where ``S`` declares it
        (`quivers.dsl.deduction_interface.vocabulary_refusal`).

        Parameters
        ----------
        identity : NestedModule
            The deduction signature.
        weights : BoundWeights | None
            The semiring the bound fixes, or ``None`` for abstract weights.

        Returns
        -------
        SignatureValue
            The signature.

        Raises
        ------
        ModuleError
            If ``S`` extends an unknown signature or extends itself, or its
            parts do not compose.
        """
        key = (identity, "" if weights is None else weights.instance)
        found = self._deduction_signatures.get(key)
        if found is not None:
            return found
        declared = self._declared_as(identity, frozenset({"deduction_signature_decl"}))
        if declared is None:
            raise TypeError(f"{module_display(identity)} is no deduction signature")
        context, vid = declared
        composed = self._composed(identity)
        symbols = deduction_signature_symbols(composed, signature=True)
        location = self.vertex_location(context.region, vid)
        witnesses = weights is not None and admits_witnesses(weights.kernel)
        provided = interface_members(witnesses=witnesses)
        value = SignatureValue(
            identity=identity,
            items=(
                *(
                    SignatureItem(
                        name=sort,
                        kind="family",
                        form="items",
                        statement=vid,
                        line=location.line,
                        column=location.column,
                    )
                    for sort in (ITEM_SORT, *symbols.sorts)
                ),
                *(
                    SignatureItem(
                        name=symbol.name,
                        kind="constructor",
                        form="member",
                        statement=vid,
                        line=location.line,
                        column=location.column,
                    )
                    for symbol in symbols.symbols
                ),
                *(
                    SignatureItem(
                        name=member.name,
                        kind=member.kind,
                        form="provided",
                        statement=vid,
                        line=location.line,
                        column=location.column,
                    )
                    for member in provided
                ),
            ),
            deduction=symbols,
            weights=weights,
            withheld=() if witnesses else _withheld_witnesses(identity.name, weights),
        )
        self._deduction_signatures[key] = value
        return value

    def _bound_weights(
        self,
        region: RegionRef,
        signature_vid: str,
        instance_symbol: Callable[[str], Symbol | None],
    ) -> BoundWeights | None:
        """The semiring a deduction bound's bracket fixes, if it has one.

        Parameters
        ----------
        region : RegionRef
            The region the bound is written in.
        signature_vid : str
            The ``signature_expr`` node of ``Deduction[W = I] extends S``.
        instance_symbol : Callable[[str], Symbol | None]
            What the instance token resolves to, in the scope the bound is
            read in.

        Returns
        -------
        BoundWeights | None
            The instance and its algebra on its carrier, or ``None`` when
            the bound has no bracket.

        Raises
        ------
        ModuleError
            If the bracket ranges over a theory or names no semiring
            instance.
        """
        tree = self.tree(region)
        parameter = tree.field(signature_vid, "semiring")
        if parameter is None:
            return None
        location = self.vertex_location(region, parameter)
        # The label is, as in a deduction's header, a label that names
        # nothing: the weights are the provided sort W whatever it reads.
        instance = tree.field(parameter, "instance")
        if instance is None:
            theory = tree.field(parameter, "theory")
            written = "" if theory is None else _raw(tree, theory)
            raise module_error(
                "signature-item",
                f"a deduction bound fixes the semiring of the deductions it admits "
                f"by an instance, [{WEIGHT_SORT} = I], or leaves their weights "
                f"abstract, with the operations of std.semiring.Semiring, when it "
                f"has no bracket; [{WEIGHT_SORT} : {written}] would admit every "
                f"instance of {written} with its own operations, which a bound "
                "does not provide",
                location,
            )
        symbol = instance_symbol(instance)
        if symbol is None:
            raise module_error(
                "name-unknown",
                f"no semiring instance {_raw(tree, instance)!r} is in scope",
                location,
            )
        kernel = self._semiring_named(symbol, location)
        return BoundWeights(
            instance=_raw(tree, instance),
            algebra=next(
                name for name, member in ALGEBRAS.items() if member == kernel.member
            ),
            carrier_name=render_static(kernel.carrier),
        )

    def _semiring_named(
        self, symbol: Symbol, location: SourceLocation
    ) -> KernelSemiring:
        """The algebra and carrier of the semiring instance a name declares.

        Parameters
        ----------
        symbol : Symbol
            The name.
        location : SourceLocation
            Where it is written, for diagnostics.

        Returns
        -------
        KernelSemiring
            The instance's algebra on its carrier.

        Raises
        ------
        ModuleError
            If the name declares no semiring instance, or the instance's
            algebra or carrier is not a shipped one.
        """
        declared = self._declared_as(
            NestedModule(parent=symbol.module, name=symbol.name),
            frozenset({"semiring_decl"}),
        )
        if declared is None:
            raise module_error(
                "signature-item",
                f"{symbol.name!r} is not a semiring instance",
                location,
            )
        context, vid = declared
        tree = self.tree(context.region)
        texts = {
            name: "" if node is None else _raw(tree, node)
            for name in ("theory", "algebra", "carrier")
            for node in [tree.field(vid, name)]
        }
        try:
            return kernel_of(
                SemiringDecl(
                    name=symbol.name,
                    theory=texts["theory"],
                    algebra=texts["algebra"],
                    carrier=texts["carrier"],
                )
            )
        except SemiringError as error:
            raise module_error("signature-item", error.message, location) from error

    def deduction_kernel(self, identity: NestedModule) -> KernelSemiring | None:
        """The semiring a declared deduction runs in.

        Parameters
        ----------
        identity : NestedModule
            The deduction.

        Returns
        -------
        KernelSemiring | None
            Its instance's algebra on its carrier; the log semiring for a
            header without a parameter; ``None`` for a deduction generic
            over a semiring theory, which runs in no instance.

        Raises
        ------
        ModuleError
            If the header's instance names no semiring instance.
        """
        declared = self._declared_as(identity, frozenset({"deduction_decl"}))
        if declared is None:
            raise TypeError(f"{module_display(identity)} is no deduction")
        context, vid = declared
        tree = self.tree(context.region)
        parameter = tree.field(vid, "semiring")
        if parameter is None:
            return LOG_SEMIRING
        instance = tree.field(parameter, "instance")
        if instance is None:
            return None
        location = self.vertex_location(context.region, instance)
        resolution = self.resolution(context.region, instance)
        if resolution is None or resolution.symbol is None:
            raise module_error(
                "name-unknown",
                f"no semiring instance {_raw(tree, instance)!r} is in scope",
                location,
            )
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context), resolution.path, location
        )
        if path:
            raise module_error(
                "signature-item",
                f"{_raw(tree, instance)!r} is not a semiring instance",
                location,
            )
        return self._semiring_named(symbol, location)

    def deduction_value(self, identity: NestedModule) -> ModuleValue | None:
        """A deduction seen as the module of its items, if the identity is one.

        Parameters
        ----------
        identity : NestedModule
            A name declared in a module.

        Returns
        -------
        ModuleValue | None
            The deduction's interface (``Item``, its declared sorts, and a
            constructor per atom, binder, and bound variable), or ``None`` when the name declares
            no deduction.
        """
        if self._declared_as(identity, frozenset({"deduction_decl"})) is None:
            return None
        symbols = deduction_signature_symbols(self._composed(identity), signature=False)
        names = {
            **dict.fromkeys((ITEM_SORT, *symbols.sorts), "family"),
            **{symbol.name: "constructor" for symbol in symbols.symbols},
        }
        return ModuleValue(
            identity=identity,
            interface=ModuleInterface(
                identity=identity,
                entries=tuple(
                    InterfaceEntry(
                        name=name, origin=identity, origin_name=name, kinds=(kind,)
                    )
                    for name, kind in sorted(names.items())
                ),
            ),
            form="deduction",
        )

    def model_value(self, identity: NestedModule) -> ModuleValue | None:
        """A model of a theory seen as the module of its interpretations.

        A sort or operation of an interpreted model names the declaration
        that interprets it, so the computation code calls through the model
        is the one the model's laws are checked of. A reduct names, for
        each symbol its view sends to a symbol, what the source model names
        for that one.

        Parameters
        ----------
        identity : NestedModule
            A name declared in a module.

        Returns
        -------
        ModuleValue | None
            The model's members, or ``None`` when the name declares no
            model. A member no declaration interprets is withheld with the
            reason.

        Raises
        ------
        ModuleError
            If a value is a member of a module that exports none of its
            name, or the source of a reduct names no model.
        """
        declared = self._declared_as(identity, frozenset({"model_decl"}))
        if declared is None:
            return None
        context, vid = declared
        vid = _unwrap(self.tree(context.region), vid)
        entries, withheld = (
            self._interpreted_members(identity, context, vid)
            if self.tree(context.region).field(vid, "theory") is not None
            else self._constructed_members(context, vid)
        )
        return ModuleValue(
            identity=identity,
            interface=ModuleInterface(
                identity=identity,
                entries=tuple(entries[name] for name in sorted(entries)),
                withheld=tuple(
                    WithheldName(name=name, reason=reason)
                    for name, reason in sorted(withheld.items())
                ),
            ),
            form="model",
        )

    def _interpreted_members(
        self, identity: NestedModule, context: Context, vid: str
    ) -> tuple[dict[str, InterfaceEntry], dict[str, str]]:
        """The members of a model given by its interpretations.

        Parameters
        ----------
        identity : NestedModule
            The model.
        context : Context
            The region instance that declares it.
        vid : str
            Its declaration.

        Returns
        -------
        tuple[dict[str, InterfaceEntry], dict[str, str]]
            The members by name, and the reason for each one withheld.
        """
        tree = self.tree(context.region)
        entries: dict[str, InterfaceEntry] = {}
        withheld: dict[str, str] = {}
        for interpretation in tree.fields(vid, "interpretations"):
            symbol_vid = tree.field(interpretation, "symbol")
            value_vid = tree.field(interpretation, "value")
            if symbol_vid is None or value_vid is None:
                raise TypeError("an interpretation has a symbol and a value")
            name, written = _raw(tree, symbol_vid), _raw(tree, value_vid)
            resolution = self.resolution(context.region, value_vid)
            if resolution is None or resolution.symbol is None:
                # A name nothing declares is a built-in type, which the
                # model's check refuses when there is none of it.
                entries[name] = InterfaceEntry(
                    name=name, origin=identity, origin_name=name, kinds=("family",)
                )
                continue
            symbol, path = self.dereference(
                self._instantiate(resolution.symbol, context),
                resolution.path,
                self.vertex_location(context.region, value_vid),
            )
            if path:
                withheld[name] = (
                    f"{written!r} interprets it, a member generated for "
                    f"{symbol.name!r}, which code names itself"
                )
                continue
            entries[name] = InterfaceEntry(
                name=name,
                origin=symbol.module,
                origin_name=symbol.name,
                kinds=symbol.kinds,
            )
        return entries, withheld

    def _interpreting(self, symbol: Symbol, model: NestedModule) -> Symbol | None:
        """The declaration that interprets a symbol of a model.

        Parameters
        ----------
        symbol : Symbol
            A sort or operation, as a member of the model.
        model : NestedModule
            The model.

        Returns
        -------
        Symbol | None
            The declaration, or ``None`` for a sort that a built-in type
            interprets.
        """
        value = self.model_value(model)
        entry = None if value is None else value.interface.get(symbol.name)
        if not isinstance(entry, InterfaceEntry):
            raise TypeError(f"{module_display(model)} has no member {symbol.name!r}")
        if entry.origin == model:
            return None
        return Symbol(module=entry.origin, name=entry.origin_name, kinds=entry.kinds)

    def _builtin_carrier(self, model: ModuleIdentity, sort: str) -> str:
        """The built-in type that interprets a sort of a model.

        Parameters
        ----------
        model : ModuleIdentity
            The model.
        sort : str
            The sort, which no declaration interprets.

        Returns
        -------
        str
            The type's name.
        """
        declared = self._declared_as(model, frozenset({"model_decl"}))
        if declared is None:
            raise TypeError(f"{module_display(model)} is not a model")
        context, vid = declared
        tree = self.tree(context.region)
        for interpretation in tree.fields(_unwrap(tree, vid), "interpretations"):
            symbol_vid = tree.field(interpretation, "symbol")
            value_vid = tree.field(interpretation, "value")
            if (
                symbol_vid is not None
                and value_vid is not None
                and _raw(tree, symbol_vid) == sort
            ):
                return _raw(tree, value_vid)
        raise TypeError(f"no sort {sort!r} of {module_display(model)}")

    def _constructed_members(
        self, context: Context, vid: str
    ) -> tuple[dict[str, InterfaceEntry], dict[str, str]]:
        """The members of a reduct or a free model.

        Parameters
        ----------
        context : Context
            The region instance that declares the model.
        vid : str
            Its declaration.

        Returns
        -------
        tuple[dict[str, InterfaceEntry], dict[str, str]]
            The members by name, and the reason for each one withheld.
        """
        tree = self.tree(context.region)
        construction = tree.field(vid, "construction")
        source_vid, view_vid = tree.field(vid, "source"), tree.field(vid, "view")
        if construction is None or source_vid is None or view_vid is None:
            raise TypeError("a constructed model has a source and a view")
        view = self._theory_symbol(context, view_vid, "view")
        if view is None:
            return {}, {}
        found: dict[NestedModule, Statement] = {}
        self._theory_parts(view, found)
        decl = found[NestedModule(parent=view.module, name=view.name)]
        if not isinstance(decl, ViewDecl):
            raise TypeError(f"{view.name!r} is not a view")
        free = _raw(tree, construction) == "free"
        theory = self._view_theory(view, "codomain" if free else "domain")
        if theory is None:
            return {}, {}
        value = self._theory_value(theory)
        names = (*sorts_of(value.theory), *operations_of(value.theory))
        if free:
            return {}, {
                name: "a free extension's elements are terms the theory layer "
                "generates, which no declaration of the program holds"
                for name in names
            }
        source = self.module_named(source_vid, context)
        images = {item.source.name: item.target for item in decl.mappings}
        entries: dict[str, InterfaceEntry] = {}
        withheld: dict[str, str] = {}
        for name in names:
            target = images.get(name)
            if target is not None and target.kind != "name":
                withheld[name] = (
                    f"view {view.name!r} sends it to a term, which no "
                    "declaration of the program computes"
                )
                continue
            # A symbol the view leaves unmapped is sent to itself.
            entry = source.interface.get(name if target is None else target.name)
            if isinstance(entry, InterfaceEntry):
                entries[name] = entry.with_(name=name)
            elif entry is not None:
                withheld[name] = entry.reason
        return entries, withheld

    def _theory_symbol(self, context: Context, vid: str, kind: str) -> Symbol | None:
        """The theory or view a token names.

        Parameters
        ----------
        context : Context
            The region instance it is written in.
        vid : str
            The token.
        kind : str
            ``theory`` or ``view``.

        Returns
        -------
        Symbol | None
            The declaration; ``None`` when the token names no such
            declaration, which the theory layer refuses.
        """
        resolution = self.resolution(context.region, vid)
        if resolution is None or resolution.symbol is None:
            return None
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context),
            resolution.path,
            self.vertex_location(context.region, vid),
        )
        return symbol if kind in symbol.kinds and not path else None

    def _view_theory(
        self, view: Symbol, side: Literal["domain", "codomain"]
    ) -> Symbol | None:
        """The theory on one side of a view.

        Parameters
        ----------
        view : Symbol
            The view.
        side : Literal["domain", "codomain"]
            The side.

        Returns
        -------
        Symbol | None
            The theory, or ``None`` when the side names none.
        """
        declared = self._declared_as(
            NestedModule(parent=view.module, name=view.name), frozenset({"view_decl"})
        )
        if declared is None:
            raise TypeError(f"{view.name!r} is not a view")
        context, vid = declared
        tree = self.tree(context.region)
        token = tree.field(_unwrap(tree, vid), side)
        if token is None:
            raise TypeError(f"view {view.name!r} has no {side}")
        return self._theory_symbol(context, token, "theory")

    def _deduction_skolem(
        self, signature: SignatureValue, module: ModuleIdentity
    ) -> tuple[Statement, ...]:
        """The checking program's families of a ``Deduction extends S`` parameter.

        They are its item family and that of each sort ``S`` declares. Each
        has the core's constructors and one more no code can name, the
        extension's constructors, so a case over it covers that one with a
        wildcard: generic code never assumes the core is all there is. A
        slot of an open class (`DeductionSymbols`) has an abstract type of its
        own, one per class, named by the class's first slot
        (`slot_class`), so generic code can pass such a slot on but not
        assume it is a position or an item. An open atom
        (`DeductionSymbol.open`) has the arity and slot sorts its uses
        require (`deduction_requirements`), and one no use names is left to
        the wildcard with the extension's constructors.

        Parameters
        ----------
        signature : SignatureValue
            The parameter's signature, ``Deduction extends S``.
        module : ModuleIdentity
            The parameter.

        Returns
        -------
        tuple[QiecFamilyDecl, ...]
            The item family first, then the family of each declared sort and
            one abstract family per open class.
        """
        required = (
            self.deduction_requirements(module)
            if isinstance(module, ParameterModule)
            else {}
        )
        family = flat_name(module, "Item")
        item = QiecTypeName(name=family)
        classes: dict[str, str] = {}
        core = signature.identity
        assert isinstance(core, NestedModule)
        types = owned_types(self._composed(core), lambda sort: flat_name(module, sort))
        stated = signature.deduction
        assert stated is not None

        def slot_type(sort: str) -> QiecTypeExpr:
            if sort == "int":
                return QiecTypeName(name="Int")
            if sort == "item":
                return item
            key = sort_data_key(sort)
            if key is not None:
                return (
                    QiecTypeName(name=TEXT_FIELD) if key == TEXT_FIELD else types[key]
                )
            symbol, position = first[sort]
            return QiecTypeName(
                name=classes.setdefault(sort, slot_class(family, symbol, position))
            )

        shapes = [
            (
                symbol.name,
                required[symbol.name].sorts if symbol.open else symbol.sorts,
                symbol.result,
            )
            for symbol in stated.symbols
            if not symbol.open or symbol.name in required
        ]
        first: dict[str, tuple[str, int]] = {}
        for name, sorts, _ in shapes:
            for position, sort in enumerate(sorts, start=1):
                first.setdefault(sort, (name, position))

        def sort_family(declared: str) -> QiecFamilyDecl:
            name = flat_name(module, declared)
            result = QiecTypeName(name=name)
            return QiecFamilyDecl(
                name=name,
                result_kind=QiecTypeKind(),
                constructors=(
                    *(
                        QiecFamilyConstructor(
                            name=flat_name(module, symbol),
                            arguments=tuple(slot_type(sort) for sort in sorts),
                            result=result,
                        )
                        for symbol, sorts, built in shapes
                        if built == declared
                    ),
                    QiecFamilyConstructor(
                        name=representative_name(name), result=result
                    ),
                ),
            )

        generated = tuple(sort_family(sort) for sort in (ITEM_SORT, *stated.sorts))
        provided = _provided(signature)
        families = {member.name for member in provided if member.kind == "family"}

        def interface_type(type_: MemberType) -> QiecTypeExpr:
            match type_:
                case NamedMemberType(name="Item"):
                    return item
                case NamedMemberType(name=name) if (
                    name == WEIGHT_SORT and signature.weights is not None
                ):
                    return signature.weights.carrier
                case NamedMemberType(name=name) if name in families:
                    return QiecTypeName(name=flat_name(module, name))
                case NamedMemberType(name=name) | MemberTypeVariable(name=name):
                    return QiecTypeName(name=name)
                case MemberProductType(components=components):
                    return QiecProductType(
                        components=tuple(map(interface_type, components))
                    )
                case MemberFunctionType(parameter=parameter, result=result):
                    return QiecFunctionType(
                        parameter=interface_type(parameter),
                        result=interface_type(result),
                    )
            raise TypeError(f"unknown member type {type_!r}")

        members: list[Statement] = []
        folds = self._bound_folds(module)
        for name in sorted(self._written_folds.get(module, ())):
            alone = self._composed(folds[name])
            members.append(
                _skolem(
                    QiecComputationSpec(
                        name=fold_name(family, name),
                        binders=(
                            QiecTypeBinder(name=CARRIER, binder_kind=QiecTypeKind()),
                        ),
                        parameters=fold_parameters(
                            fold_cases(alone),
                            item,
                            owned_types(alone, lambda sort: flat_name(module, sort)),
                        ),
                        result_type=QiecTypeName(name=CARRIER),
                        effects=QiecEffectRow(),
                    )
                )
            )
        for member in provided:
            name = flat_name(module, member.name)
            if member.kind == "computation":
                members.append(
                    _skolem(
                        QiecComputationSpec(
                            name=name,
                            binders=tuple(
                                QiecTypeBinder(name=binder, binder_kind=QiecTypeKind())
                                for binder in member.binders
                            ),
                            parameters=tuple(
                                QiecValueParameter(
                                    name=f"argument{position}",
                                    type_expr=interface_type(type_),
                                )
                                for position, type_ in enumerate(member.parameters)
                            ),
                            result_type=interface_type(member.result),
                            effects=QiecEffectRow(),
                        )
                    )
                )
            elif member.kind == "family" and member.abstract:
                if member.name != WEIGHT_SORT or signature.weights is None:
                    members.append(
                        _skolem(QiecFamilySpec(name=name, result_kind=QiecTypeKind()))
                    )
            elif member.kind == "family":
                members.append(
                    QiecFamilyDecl(
                        name=name,
                        result_kind=QiecTypeKind(),
                        constructors=tuple(
                            QiecFamilyConstructor(
                                name=flat_name(module, constructor.name),
                                arguments=tuple(
                                    map(interface_type, constructor.parameters)
                                ),
                                result=interface_type(member.result),
                            )
                            for constructor in provided
                            if constructor.kind == "constructor"
                            and constructor.result == member.result
                        ),
                    )
                )
        abstract = tuple(
            _skolem(QiecFamilySpec(name=name, result_kind=QiecTypeKind()))
            for name in classes.values()
        )
        assert all(isinstance(statement, QiecFamilyDecl) for statement in abstract)
        return (
            *generated,
            *(
                statement
                for statement in abstract
                if isinstance(statement, QiecFamilyDecl)
            ),
            *members,
        )

    def _match_deduction(
        self,
        value: ModuleValue,
        signature: SignatureValue,
        location: SourceLocation,
        prefix: str,
        requirer: ParameterModule | None,
    ) -> dict[str, Symbol]:
        """Check that a deduction extends a signature (see `match`).

        The deduction gives every atom the signature's rules apply the
        slot sorts they fix, and every open atom the generic code of
        ``requirer`` names what its uses require (`_require`): at once
        when that code is read, else once the checking program reads it.
        """
        core = signature.identity
        assert isinstance(core, NestedModule)
        realization = {
            item.name: Symbol(module=value.identity, name=item.name, kinds=(item.kind,))
            for item in signature.items
        }
        if isinstance(value.identity, ParameterModule):
            # Generic code passing on its own parameter: the parameter's
            # signature must extend the core asked for.
            given = self.parameter_signature(value.identity)
            given_core = given.identity
            if (
                given.deduction is None
                or not isinstance(given_core, NestedModule)
                or core not in self.deduction_closure(given_core)
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: Deduction extends {core.name} takes a deduction "
                    f"extending {core.name}, and {self.written_module_at(value.identity, location)} "
                    f"is known only by {given.written(self.spelling_at(location))}",
                    location,
                )
            if signature.weights is not None and (
                given.weights is None
                or given.weights.kernel != signature.weights.kernel
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {signature.display} takes a deduction that runs in "
                    f"{signature.weights.instance}, and "
                    f"{self.written_module_at(value.identity, location)} is known only by "
                    f"{given.display}",
                    location,
                )
            return realization
        if value.form != "deduction":
            raise module_error(
                "signature-mismatch",
                f"{prefix}: Deduction extends {core.name} takes a deduction, and "
                f"{self.written_module_at(value.identity, location)} is a module",
                location,
            )
        deduction = value.identity
        assert isinstance(deduction, NestedModule)
        if core not in self.deduction_closure(deduction):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: deduction {deduction.name} does not extend deduction "
                f"signature {core.name}" + self._missing_laws(core, deduction),
                location,
            )
        kernel = self.deduction_kernel(deduction)
        if kernel is None:
            raise module_error(
                "signature-mismatch",
                f"{prefix}: deduction {deduction.name} is generic over a semiring "
                "theory and runs in no instance, so it has no weights or queries "
                f"for code over {signature.display} to call",
                location,
            )
        if signature.weights is not None and kernel != signature.weights.kernel:
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {signature.display} takes a deduction that runs in "
                f"{signature.weights.instance}, the algebra "
                f"{_semiring_display(signature.weights.kernel)}, and deduction "
                f"{deduction.name} runs in the algebra {_semiring_display(kernel)}",
                location,
            )
        composed = self._composed(deduction)
        bounded = next(
            (
                (rule.name, option.value.value)
                for rule in composed.rules
                for option in rule.options
                if option.key == USES_OPTION and isinstance(option.value, OptionName)
            ),
            None,
        )
        if bounded is not None:
            rule_name, budget = bounded
            raise module_error(
                "signature-mismatch",
                f"{prefix}: rule {rule_name!r} of deduction {deduction.name} bounds "
                f"its uses per derivation branch by the budget {budget!r}, so only "
                "its certificate queries run it, each taking the budget's value, "
                "and code over "
                f"{signature.display} supplies none",
                location,
            )
        sorts = deduction_signature_symbols(composed, signature=False).slots()
        stated = signature.deduction
        assert stated is not None
        fixed: dict[str, str] = {}
        for symbol in stated.symbols:
            if symbol.open:
                continue
            actual = sorts.get(symbol.name, ())
            agrees = len(actual) == len(symbol.sorts)
            for given, required in zip(actual, symbol.sorts, strict=False):
                if is_fixed_sort(required):
                    agrees = agrees and given == required
                else:
                    agrees = agrees and fixed.setdefault(required, given) == given
            if not agrees:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: deduction {deduction.name} gives constructor "
                    f"{symbol.name!r} the slots {render_slots(actual)}, and "
                    f"Deduction extends {core.name} the slots "
                    f"{render_slots(symbol.sorts)}, where a slot of an open class "
                    "takes one sort in every slot of the class",
                    location,
                )
        if requirer is None or not any(symbol.open for symbol in stated.symbols):
            return realization
        obligation = _Obligation(
            requirer=requirer,
            deduction=deduction,
            location=location,
            prefix=prefix,
            classes=tuple(sorted(fixed)),
            sorts=tuple(fixed[name] for name in sorted(fixed)),
        )
        if self._requirements is not None:
            self._require(obligation)
        elif obligation not in self._obligations:
            self._obligations.append(obligation)
        return realization

    def _missing_laws(self, core: NestedModule, deduction: NestedModule) -> str:
        """Name the structural laws of a signature a deduction is not taken modulo.

        Parameters
        ----------
        core : NestedModule
            The deduction signature a bound names.
        deduction : NestedModule
            A deduction that does not extend it.

        Returns
        -------
        str
            A clause naming each law of the signature, or of a signature it
            includes, that the deduction does not take, each with the view
            stating it; empty when there is none.
        """
        taken = {
            law.name
            for structure in self._composed(deduction).structure
            for law in structure.laws
        }
        missing = [
            f"{law.local} of view {structure.view}"
            for structure in self._composed(core).structure
            for law in structure.laws
            if law.name not in taken
        ]
        if not missing:
            return ""
        return (
            ", and is not taken modulo the structural laws "
            + ", ".join(missing)
            + f" that deductions extending {core.name} carry"
        )

    def deduction_requirements(
        self, parameter: ParameterModule
    ) -> dict[str, DeductionRequirement]:
        """What a parameter's generic code requires of its signature's open atoms.

        Parameters
        ----------
        parameter : ParameterModule
            A ``Deduction extends S`` parameter.

        Returns
        -------
        dict[str, DeductionRequirement]
            The requirement on each open atom its generic code names, by
            atom; empty until the checking program is walked, the walk that
            reads the uses (`quivers.dsl.modules.generic_uses`).
        """
        if self._requirements is None:
            return {}
        return self._requirements.get(parameter, {})

    def _read_requirements(
        self, files: list[tuple[ModuleIdentity, list[Statement]]]
    ) -> None:
        """Read the requirements of generic code from the checking program.

        Every ``Deduction extends S`` parameter generic code names is read,
        each deduction already passed for one is checked against them
        (`_require`), and each generic computation's interface entry
        states them, so `qvr doc` shows them and the interface's digest
        covers them.

        Parameters
        ----------
        files : list[tuple[ModuleIdentity, list[Statement]]]
            The checking program's statements, by file.

        Raises
        ------
        ModuleError
            If generic code uses an open atom inconsistently
            (``module-abstraction``) or a deduction passed for it gives an
            open atom other slots (``signature-mismatch``).
        """
        parameters: dict[ParameterModule, DeductionSymbols] = {}
        for module in self.skolems:
            if not isinstance(module, ParameterModule):
                continue
            signature = self.parameter_signature(module)
            if signature.deduction is None:
                continue
            parameters[module] = signature.deduction
        self._requirements = infer_requirements(
            (statement for _, statements in files for statement in statements),
            parameters,
            self._flat_location,
        )
        for obligation in self._obligations:
            self._require(obligation)
        self._obligations = []
        self._state_requirements()

    def _require(self, obligation: _Obligation) -> None:
        """Check a deduction against what its parameter's generic code requires.

        Parameters
        ----------
        obligation : _Obligation
            The deduction, the parameter it is passed for, and where.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` at the application, naming the
            atom, the slots the generic code needs and the use fixing them,
            and the slots the deduction gives.
        """
        required = self.deduction_requirements(obligation.requirer)
        if not required:
            return
        sorts = deduction_signature_symbols(
            self._composed(obligation.deduction), signature=False
        ).slots()
        fixed = dict(zip(obligation.classes, obligation.sorts, strict=True))
        generic = module_display(obligation.requirer.functor)
        name = obligation.requirer.name
        for atom, requirement in required.items():
            actual = sorts.get(atom, ())
            needed = render_slots(requirement.sorts)
            if len(actual) != len(requirement.sorts):
                raise module_error(
                    "signature-mismatch",
                    f"{obligation.prefix}: {generic} needs {name}.{atom} with "
                    f"{len(requirement.sorts)} slot(s) {needed}, fixed by its use "
                    f"at {requirement.use.render()}, and deduction "
                    f"{obligation.deduction.name} gives {atom!r} the slots "
                    f"{render_slots(actual)}",
                    obligation.location,
                    related=(requirement.use,),
                )
            for position, (given, sort) in enumerate(
                zip(actual, requirement.sorts, strict=True)
            ):
                agrees = (
                    given == sort
                    if is_fixed_sort(sort)
                    else fixed.setdefault(sort, given) == given
                )
                if agrees:
                    continue
                use = requirement.fixes[position]
                raise module_error(
                    "signature-mismatch",
                    f"{obligation.prefix}: {generic} needs {name}.{atom} with the "
                    f"slots {needed}, slot {position + 1} fixed by its use at "
                    f"{use.render()}, and deduction {obligation.deduction.name} "
                    f"gives {atom!r} the slots {render_slots(actual)}, where the "
                    "slots of one class take one sort",
                    obligation.location,
                    related=(use,),
                )

    def _state_requirements(self) -> None:
        """Add what generic code requires and covers to its interface entries.

        An entry naming a generic computation or a functor, in its declaring
        module or in one re-exporting it, gets one ``requires D.atom(...)``
        line per requirement after its declaring line, and one
        ``interprets ...`` line per interpretation with clauses for rules,
        laws or leaves beyond its parameter's bound (`_cover`), since the
        functor applies only to deductions its interpretations cover.
        """
        stated: dict[tuple[ModuleIdentity, str], tuple[str, ...]] = {}
        for parameter, required in (self._requirements or {}).items():
            functor = parameter.functor
            if not isinstance(functor, NestedModule) or not required:
                continue
            key = (functor.parent, functor.name)
            stated[key] = (
                *stated.get(key, ()),
                *(
                    requirement.render(parameter.name)
                    for _, requirement in sorted(required.items())
                ),
            )
        for key, lines in self._covered.items():
            stated[key] = (*stated.get(key, ()), *lines)
        if not stated:
            return
        for identity, checked in list(self.graph.checked.items()):
            entries = tuple(
                _with_requirements(
                    entry, stated.get((entry.origin, entry.origin_name), ())
                )
                for entry in checked.interface.entries
            )
            if entries != checked.interface.entries:
                self.graph.checked[identity] = checked.with_(
                    interface=checked.interface.with_(entries=entries)
                )

    def _flat_location(self, line: int, column: int) -> SourceLocation:
        """The source location of a flat-program line.

        Each file's lines follow the files before it (``offsets``), so a
        line belongs to the file with the greatest offset below it.
        """
        files = [identity for identity, offset in self.offsets.items() if offset < line]
        if not files:
            raise TypeError(f"flat line {line} precedes every file")
        identity = max(files, key=lambda item: self.offsets[item])
        return self.location(
            RegionRef(file=identity), line - self.offsets[identity], column
        )

    def hole_signature(self, hole: HoleModule) -> SignatureValue:
        """The signature a hole of the package is checked against.

        Parameters
        ----------
        hole : HoleModule
            The hole.

        Returns
        -------
        SignatureValue
            The signature its ``hole`` statement names.
        """
        declared = self.graph.holes[hole]
        return self.signature(
            NestedModule(parent=declared.signature_module, name=declared.signature_name)
        )

    def link_substitution(self) -> dict[ModuleIdentity, ModuleIdentity]:
        """The instantiation a linked program reads every module through.

        Returns
        -------
        dict[ModuleIdentity, ModuleIdentity]
            Each filled hole mapped to its filler, and each module that
            needs holes mapped to the module linked with their fillers
            (`quivers.dsl.modules.linking.linked_identity`).
        """
        if self._link_substitution is None:
            closure = self.graph.hole_closure()
            fillings = self.graph.fillings()
            substitution: dict[ModuleIdentity, ModuleIdentity] = {
                hole: linked_identity(filler, closure, fillings)
                for hole, filler in fillings.items()
                if not unfilled(closure, fillings, filler)
            }
            for module in self.graph.order:
                if unfilled(closure, fillings, module):
                    continue
                linked = linked_identity(module, closure, fillings)
                if linked != module:
                    substitution[module] = linked
            self._link_substitution = substitution
        return dict(self._link_substitution)

    def parameter_signature(self, parameter: ParameterModule) -> SignatureValue:
        """The signature of a functor's or a template's module parameter.

        Parameters
        ----------
        parameter : ParameterModule
            The parameter.

        Returns
        -------
        SignatureValue
            Its signature, with its constraints read in the functor's
            instance.

        Raises
        ------
        ModuleError
            If the functor has no such parameter.
        """
        context = self.context(parameter.functor)
        info = self.info(context.region)
        for item in info.parameters if info is not None else ():
            if item.name == parameter.name:
                return self.signature_expr(item.signature, context)
        raise module_error(
            "name-unknown",
            f"{self.written_module_at(parameter.functor, self._identity_location(parameter.functor))} "
            f"has no module parameter {parameter.name!r}",
            self._identity_location(parameter.functor),
        )

    def known_signature(self, module: ModuleIdentity) -> SignatureValue | None:
        """The signature a module is known by, when a signature is all that is known.

        Parameters
        ----------
        module : ModuleIdentity
            A module.

        Returns
        -------
        SignatureValue | None
            The signature of a functor parameter, a hole, or a sealing (the
            caller decides whether the sealing is opaque), and of a nested
            module such a module's signature specifies by ``module M : S``;
            ``None`` for a module known by its declarations.
        """
        if isinstance(module, ParameterModule):
            return self.parameter_signature(module)
        if isinstance(module, HoleModule):
            return self.hole_signature(module)
        if isinstance(module, SealedModule):
            seal = self._seals.get(module)
            if seal is None:
                raise TypeError(f"no sealing {module_display(module)} was evaluated")
            return seal.signature
        if isinstance(module, NestedModule):
            return self.nested_signature(module)
        return None

    def nested_signature(self, module: NestedModule) -> SignatureValue | None:
        """The signature of a nested module a parent's signature specifies.

        Parameters
        ----------
        module : NestedModule
            A nested module.

        Returns
        -------
        SignatureValue | None
            The signature of ``module M : S`` in the signature its parent
            is known by, or in the signature its parent is, whose own body
            names its items; ``None`` when the parent is known by its
            declarations.
        """
        found = self._nested_signatures.get(module)
        if found is not None:
            return found
        parent = self._signatures.get(module.parent)
        if parent is None:
            parent = self.known_signature(module.parent)
        if parent is None or parent.deduction is not None:
            return None
        item = parent.item(module.name)
        if item is None or item.form != "module":
            return None
        origin = item.origin if item.origin is not None else parent.identity
        context = self.signature_context(origin, module.parent)
        expression = self.tree(context.region).field(item.statement, "signature")
        if expression is None:
            raise TypeError(f"module item {item.name!r} names no signature")
        signature = self.signature_expr(expression, context)
        self._nested_signatures[module] = signature
        return signature

    def reveal(self, module: ModuleIdentity, mode: Mode) -> ModuleIdentity:
        """A module with every transparent sealing on its path seen through.

        Parameters
        ----------
        module : ModuleIdentity
            A module, possibly nested in a sealing.
        mode : Mode
            The program being built; the run-time program sees through
            every sealing.

        Returns
        -------
        ModuleIdentity
            The module a nested module of a sealing stands for, when the
            sealing is transparent in ``mode``; ``module`` otherwise.
        """
        if not isinstance(module, NestedModule):
            return module
        parent = self.reveal(module.parent, mode)
        if isinstance(parent, SealedModule):
            seal = self._seals.get(parent)
            if seal is not None and (not seal.opaque or mode == "runtime"):
                target = seal.realization.get(module.name)
                if target is not None:
                    return self.reveal(
                        NestedModule(parent=target.module, name=target.name), mode
                    )
        return NestedModule(parent=parent, name=module.name)

    # -- sealing and matching ---------------------------------------------

    def seal(
        self,
        value: ModuleValue,
        signature: SignatureValue,
        stamp: str,
        location: SourceLocation,
    ) -> ModuleValue:
        """Seal a module by a signature.

        Parameters
        ----------
        value : ModuleValue
            The module.
        signature : SignatureValue
            The signature.
        stamp : str
            The sealing site.
        location : SourceLocation
            Where the sealing is written.

        Returns
        -------
        ModuleValue
            The sealed module, which exports the signature's items and
            hides what the signature leaves abstract.

        Raises
        ------
        ModuleError
            If the module does not match the signature.
        """
        realization = self.match(value, signature, location)
        identity = SealedModule(
            module=value.identity,
            signature=module_display(signature.identity),
            instance=stamp,
        )
        if identity not in self._seals:
            self._seals[identity] = Seal(
                signature, value, realization, opaque=True, location=location
            )
        return self.value(identity)

    def match(
        self,
        value: ModuleValue,
        signature: SignatureValue,
        location: SourceLocation,
        *,
        parameter: str = "",
        binders: tuple[frozenset[str], Mapping[str, QiecTypeExpr] | None] = (
            frozenset(),
            {},
        ),
        requirer: ParameterModule | None = None,
    ) -> dict[str, Symbol]:
        """Check that a module matches a signature.

        Abstract families must exist with the specified kind, families
        equal to a type and sharing constraints must hold, manifest items
        must agree with the module's declarations, and each computation
        item is witnessed by generated code that calls the module's
        computation at the specified type (checked with the rest of the
        checking program).

        Parameters
        ----------
        value : ModuleValue
            The module.
        signature : SignatureValue
            The signature.
        location : SourceLocation
            Where the match is required.
        parameter : str
            The functor parameter the module is an argument for, if any.
        binders : tuple[frozenset[str], Mapping[str, QiecTypeExpr] | None]
            The static binders a constraint of a computation's module
            parameter may mention, and what a call gives for them (``None``
            when it leaves them to inference; such a constraint is then
            checked with the instance).
        requirer : ParameterModule | None
            The parameter of generic code the module is passed for, whose
            uses fix what a ``Deduction extends S`` signature leaves open.

        Returns
        -------
        dict[str, Symbol]
            Each item mapped to the module's declaration of it.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` naming the missing or
            mismatched item, or ``sharing-mismatch`` naming the constraint.
        """
        if value.form == "functor":
            raise module_error(
                "signature-mismatch",
                f"functor {self.written_module_at(value.identity, location)} does not match "
                f"signature {signature.written(self.spelling_at(location))}: apply "
                "it to its arguments first",
                location,
            )
        subject = self.written_module_at(value.identity, location)
        written = signature.written(self.spelling_at(location))
        prefix = f"module {subject} does not match signature {written}" + (
            f" of parameter {parameter}" if parameter else ""
        )
        if signature.deduction is not None:
            return self._match_deduction(value, signature, location, prefix, requirer)
        realization: dict[str, Symbol] = {}
        for item in signature.items:
            entry = value.interface.get(item.name)
            if entry is None:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: it exports no {item.kind} {item.name!r}",
                    location,
                )
            if (
                item.kind not in entry.kinds
                and not (item.form == "alphabet" and "index" in entry.kinds)
                and not (
                    item.form == "abstract" and {"object", "index"} & set(entry.kinds)
                )
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} is a {', '.join(entry.kinds)}, and the "
                    f"signature specifies a {item.kind}",
                    location,
                )
            realization[item.name] = Symbol(
                module=entry.origin, name=entry.origin_name, kinds=entry.kinds
            )
        probe = SealedModule(
            module=value.identity,
            signature=module_display(signature.identity),
            instance=f"{PROBE_SITE}{len(self._seals)}",
        )
        self._seals[probe] = Seal(
            signature, value, realization, opaque=False, location=location
        )
        items = self.walk_items(signature, probe, "checking")
        for item in signature.items:
            constraint = signature.constraint(item.name)
            if constraint is not None:
                required = self.constraint_realization(constraint, "checking")
                names, given = binders
                mentioned = _type_names(required) & names
                if mentioned and given is None:
                    required = None
                elif mentioned and given is not None:
                    required = _substitute_names(required, given)
                actual = self.item_realization(item, realization[item.name], "checking")
                if required is not None and comparable(required) != comparable(actual):
                    spell = self.written_at(location)
                    raise module_error(
                        "sharing-mismatch",
                        f"{prefix}: the sharing constraint `with {constraint.form} "
                        f"{item.name} = {_display_realization(required, spell)}` does "
                        f"not hold, since {item.name} of {subject} is "
                        f"{_display_realization(actual, spell)}",
                        location,
                    )
            if item.form == "member":
                continue
            spec = items.get(item.name)
            if spec is None:
                raise TypeError(f"signature item {item.name!r} did not walk")
            self._match_item(
                item, spec, realization[item.name], prefix, location, probe
            )
        if signature.laws:
            self._owe_laws(signature, value, realization, probe, location, prefix)
        return realization

    def is_generic(self, identity: ModuleIdentity) -> bool:
        """Whether an identity names generic code, which has no run-time declarations.

        A functor's or a computation's module parameter and a hole are
        generic, and so is a functor's body at its own parameters, which
        the checking program alone holds. An application binds the
        functor's parameters, so it is generic exactly when an argument is
        or the functor is declared in generic code.

        Parameters
        ----------
        identity : ModuleIdentity
            A module identity.

        Returns
        -------
        bool
            True when the run-time program has each instance of the module
            instead of the module itself.
        """
        if isinstance(identity, ParameterModule | HoleModule):
            return True
        if isinstance(identity, SealedModule):
            return self.is_generic(identity.module)
        if isinstance(identity, AppliedModule):
            declared_in = (
                identity.functor.parent
                if isinstance(identity.functor, NestedModule)
                else identity.functor
            )
            return self.is_generic(declared_in) or any(
                self.is_generic(item.module) for item in identity.arguments
            )
        if isinstance(identity, NestedModule):
            if self.is_generic(identity.parent):
                return True
            if isinstance(identity.parent, SealedModule):
                return False
            region = self.child(self.context(identity.parent).region, identity.name)
            info = self.info(region) if region is not None else None
            return info is not None and bool(info.parameters)
        return False

    def _owe_laws(
        self,
        signature: SignatureValue,
        value: ModuleValue,
        realization: Mapping[str, Symbol],
        probe: ModuleIdentity,
        location: SourceLocation,
        prefix: str,
    ) -> None:
        """Settle the laws a match owes, where the matched module says they are settled.

        A module with run-time declarations owes the laws as an obligation,
        checked or tested on its realizations once the program is compiled.
        A module known by its signature alone inside generic code (a
        functor's or a computation's module parameter, a module item of
        one, a hole, a sealing of generic code) satisfies exactly the laws
        its signature states, by hypothesis: each law owed must be one of
        them, read through the realization, or the match is refused here,
        in the generic code. Any other generic module (a functor body, or
        an application at generic arguments) owes the laws at each of its
        instances, whose own matches record them; generic code has no
        values to test them on.

        Parameters
        ----------
        signature : SignatureValue
            The signature, which has laws.
        value : ModuleValue
            The matching module.
        realization : Mapping[str, Symbol]
            Each item of the signature mapped to the module's declaration.
        probe : ModuleIdentity
            The module as the match knows it.
        location : SourceLocation
            Where the match is required.
        prefix : str
            The match's diagnostic prefix.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` when a module known by its
            signature alone owes a law that signature neither states
            nor implies.
        """
        if not self.is_generic(value.identity):
            self.laws.append(
                self._law_obligation(signature, value, realization, probe, location)
            )
            return
        if value.form not in ("parameter", "sealed"):
            return
        known = self.known_signature(value.identity)
        if known is None:
            raise TypeError(
                f"module {module_display(value.identity)} has no signature it is "
                "known by"
            )
        stated = self._law_texts(known, value.identity, "checking")
        spelling = self.spelling_at(location)
        for text in self._law_texts(signature, probe, "checking"):
            if any(implies(item, text) for item in stated):
                continue
            raise module_error(
                "signature-mismatch",
                f"{prefix}: it owes the law {text.law.name!r} of "
                f"{signature.written(spelling)}, and "
                f"{self.written_module_at(value.identity, location)} is known by "
                f"{known.written(spelling)} alone, whose laws neither state nor "
                "imply it; a module known by its signature is known to satisfy the "
                "laws that signature states and no others",
                location,
            )

    def _law_texts(
        self, signature: SignatureValue, module: ModuleIdentity, mode: Mode
    ) -> tuple[SignatureLawText, ...]:
        """A signature's laws, their names read as a module's.

        Parameters
        ----------
        signature : SignatureValue
            The signature.
        module : ModuleIdentity
            The module whose items the signature's names are: one that
            matches it, or one known by it alone.
        mode : Mode
            The program the names are realized in.

        Returns
        -------
        tuple[SignatureLawText, ...]
            The laws, in order; one that reaches the signature along two
            includes is one law.
        """
        found: dict[str, SignatureLawText] = {}
        for law in signature.laws:
            context = self.signature_context(law.origin, module)
            for text in self._block_laws(law, context, mode):
                found.setdefault(comparable(text), text)
        return tuple(found.values())

    def _block_laws(
        self, block: SignatureLaw, context: Context, mode: Mode
    ) -> tuple[SignatureLawText, ...]:
        """The laws of one ``equations`` block.

        Parameters
        ----------
        block : SignatureLaw
            The block.
        context : Context
            The body of the signature declaring it, instantiated at the
            module whose items its names are.
        mode : Mode
            The program the names are realized in.

        Returns
        -------
        tuple[SignatureLawText, ...]
            The laws, each with the names it reads from the scope.
        """
        tree = self.tree(context.region)
        tree.set_view(NameView())
        laws = [
            (vid, walk_signature_law(tree, vid))
            for vid in tree.fields(block.vid, "laws")
        ]
        texts: list[SignatureLawText] = []
        for vid, law in laws:
            used = {item.name: item for item in self._law_references(context, vid)}
            texts.append(
                SignatureLawText(
                    law=self._stated_law(context.region, law),
                    names=tuple(
                        LawName(
                            name=name,
                            value=_display_realization(
                                self.realize(item.symbol, mode), as_stored
                            ),
                            role=item.role,
                        )
                        for name, item in used.items()
                    ),
                )
            )
        return tuple(texts)

    def _stated_law(self, region: RegionRef, law: LawDecl) -> LawDecl:
        """A law under the name and at the place diagnostics give it.

        Parameters
        ----------
        region : RegionRef
            The region that states it.
        law : LawDecl
            The law, as walked.

        Returns
        -------
        LawDecl
            The law itself, or, in a signature a theory or a view states,
            the law named by the theory that declares it, as
            ``Semilattice.idempotent``, and located there.
        """
        stated = self._stated.get(region.file)
        if stated is None:
            return law
        origin = stated[1].law(law.name)
        place = stated[1].place(law.line)
        name = f"{written_item(origin.origin)}.{origin.local}"
        return law.with_(
            name=f"{name} (by view {origin.via})" if origin.via else name,
            line=self._flat_location(place.line, place.col).line,
            col=place.col,
        )

    def _law_references(self, context: Context, vid: str) -> tuple[_LawReference, ...]:
        """The names a law reads from its scope, each token as written.

        Parameters
        ----------
        context : Context
            The region instance the law is written in.
        vid : str
            The law's node.

        Returns
        -------
        tuple[_LawReference, ...]
            Each token of the law that names a declaration in scope as a
            value, in source order.

        Raises
        ------
        ModuleError
            With code ``signature-item`` when a name read as a value is a
            declaration of another kind, such as a family.
        """
        tree = self.tree(context.region)
        consts = tree.consts(vid)
        start, end = int(consts["start-byte"]), int(consts["end-byte"])
        values = {
            item.start
            for item in self.names(context.region).occurrences
            if start <= item.start < end and item.position == "value"
        }
        found: list[_LawReference] = []
        for resolution in self.checked(context.region).resolutions:
            if resolution.start not in values or (
                resolution.symbol is None and resolution.module is None
            ):
                continue
            location = self.location(context.region, resolution.line, resolution.column)
            text = tree.source[resolution.start : resolution.end].decode("utf-8")
            kinds: tuple[str, ...] = ("module",)
            if resolution.symbol is not None:
                symbol, path = self.dereference(
                    self._instantiate(resolution.symbol, context),
                    resolution.path,
                    location,
                )
                kinds = symbol.kinds
                role: LawNameRole | None = (
                    "constructor"
                    if not CONSTRUCTOR_KINDS.isdisjoint(kinds)
                    else "computation"
                    if "computation" in kinds
                    else None
                )
                if role is not None and not path:
                    found.append(
                        _LawReference(
                            name=text, symbol=symbol, role=role, location=location
                        )
                    )
                    continue
            raise module_error(
                "signature-item",
                f"a law reads {text!r} as a value, and it names a "
                f"{', '.join(kinds)}; a law applies computations and constructors "
                "to variables, whose names no declaration in scope has",
                location,
            )
        return tuple(found)

    def _check_law_names(self, signature: SignatureValue, block: SignatureLaw) -> None:
        """Refuse a law that writes a computation where no value of it stands.

        A bare name is a value and never a call, so a computation's bare
        name is the function it is, which a law may pass to a parameter of
        function type and nowhere else; a computation without parameters is
        called, ``zero()``. A law's variable thus never has the name of a
        computation in scope.

        Parameters
        ----------
        signature : SignatureValue
            The signature declaring the block.
        block : SignatureLaw
            Its ``equations`` block.

        Raises
        ------
        ModuleError
            With code ``signature-item``, at the name, or as
            `_law_references` raises.
        """
        context = self.context(signature.identity)
        tree = self.tree(context.region)
        words = {
            word: count
            for word in _LITERAL_WORDS
            if (count := self.law_operation(signature, word)) is not None
        }

        def refused(
            law: LawDecl, name: str, count: int, location: SourceLocation
        ) -> ModuleError:
            call = f"{name}({', '.join(['...'] * count)})"
            return module_error(
                "signature-item",
                f"law {law.name!r} writes {name!r} as a value, and {name!r} is a "
                f"computation in scope, so it is no variable of the law; call it, "
                f"`{call}`, or give the variable another name",
                location,
            )

        for vid in tree.fields(block.vid, "laws"):
            computations = {
                (item.location.line, item.location.column): item
                for item in self._law_references(context, vid)
                if item.role == "computation"
            }
            if not computations and not words:
                continue
            tree.set_view(NameView())
            law = walk_signature_law(tree, vid)
            functions = {
                (argument.line, argument.col)
                for part in SignatureLawText(law=law).parts()
                for node in walk_let_expr(part)
                if isinstance(node, LetExprCall)
                and (node.line, node.col) in computations
                for argument in self._function_arguments(
                    computations[node.line, node.col].symbol, node
                )
                if isinstance(argument, LetExprVar)
            }
            for part in SignatureLawText(law=law).parts():
                for node in walk_let_expr(part):
                    if isinstance(node, LetExprBool | LetExprUnit):
                        word = (
                            "unit"
                            if isinstance(node, LetExprUnit)
                            else str(node.value).lower()
                        )
                        if word in words:
                            where = self.location(context.region, node.line, node.col)
                            raise refused(law, word, words[word], where)
                    if not isinstance(node, LetExprVar):
                        continue
                    at = (node.line, node.col)
                    if at not in computations or at in functions:
                        continue
                    used = computations[at]
                    count = len(self._parameter_types(used.symbol))
                    raise refused(law, node.name, count, used.location)

    def law_operation(self, signature: SignatureValue, name: str) -> int | None:
        """The computation of a signature a law names, by its parameter count.

        Parameters
        ----------
        signature : SignatureValue
            The signature.
        name : str
            A name as a law writes it: a computation of the signature, or
            the path to one of a nested module's signature.

        Returns
        -------
        int | None
            How many value parameters the computation has; ``None`` when the
            signature and its nested modules declare no such computation.
        """
        *path, last = name.split(".")
        module = signature.identity
        stated: SignatureValue | None = signature
        for segment in path:
            module = NestedModule(parent=module, name=segment)
            stated = self.nested_signature(module)
            if stated is None:
                return None
        item = stated.item(last)
        if item is None or item.form != "value":
            return None
        return len(self._parameter_types(Symbol(module=module, name=last)))

    def _function_arguments(
        self, symbol: Symbol, call: LetExprCall
    ) -> tuple[LetExprNode, ...]:
        """The arguments a call passes to parameters of function type.

        Parameters
        ----------
        symbol : Symbol
            The computation called.
        call : LetExprCall
            The call.

        Returns
        -------
        tuple[LetExprNode, ...]
            The arguments, in order.
        """
        types = self._parameter_types(symbol)
        positional = iter(types.values())
        found: list[LetExprNode] = []
        for name, argument in zip(
            call.arg_names or ("",) * len(call.args), call.args, strict=True
        ):
            type_ = types.get(name) if name else next(positional, None)
            if isinstance(type_, QiecFunctionType):
                found.append(argument)
        return tuple(found)

    def _parameter_types(self, symbol: Symbol) -> dict[str, QiecTypeExpr]:
        """The types of a computation's value parameters, by name.

        Parameters
        ----------
        symbol : Symbol
            The computation.

        Returns
        -------
        dict[str, QiecTypeExpr]
            Each parameter's type in order; empty when its declaration
            states no parameters of its own.
        """
        stated = self._signatures.get(symbol.module)
        if stated is None:
            stated = self.known_signature(symbol.module)
        item = None if stated is None else stated.item(symbol.name)
        declared = (
            self.declaration(symbol, "checking")
            if stated is None or item is None
            else self.walk_item(stated.identity, item)
        )
        if not isinstance(declared, QiecComputationDecl | QiecComputationSpec):
            return {}
        return {item.name: item.type_expr for item in declared.parameters}

    def _law_obligation(
        self,
        signature: SignatureValue,
        value: ModuleValue,
        realization: Mapping[str, Symbol],
        probe: ModuleIdentity,
        location: SourceLocation,
    ) -> LawObligation:
        """The laws a match owes, with the module's realizations.

        Every computation of the signature, and of the signatures of its
        nested modules, is an operation of the signature's theory (see
        `LawOperation` for the sorts of its parameters and result).

        Parameters
        ----------
        signature : SignatureValue
            The signature, which has laws.
        value : ModuleValue
            The matching module.
        realization : Mapping[str, Symbol]
            Each item of the signature mapped to the module's declaration.
        probe : ModuleIdentity
            The module as the match knows it, whose nested modules are known
            by the signature's nested signatures.
        location : SourceLocation
            Where the match is required.

        Returns
        -------
        LawObligation
            The laws, the theory's sorts and operations, and what realizes
            each family sort and operation in the run-time program.

        Raises
        ------
        TypeError
            If a nested module item names no signature, the matched module
            lacks an item the match already established, or a computation
            item walks to another statement.
        """
        part = self._law_part(signature, realization, probe, "", "runtime")
        families = set(part.sorts)
        types = tuple(
            dict.fromkeys(
                sort
                for operation in part.operations
                for sort in (*operation.inputs, operation.output)
                if sort not in families
            )
        )
        return LawObligation(
            signature=signature.display,
            instance=module_display(value.identity),
            written_signature=signature.written(self.spelling_at(location)),
            written_instance=self.written_module_at(value.identity, location),
            sorts=part.sorts,
            types=types,
            operations=part.operations,
            laws=self._law_texts(signature, probe, "runtime"),
            interpretations=part.interpretations,
            location=location,
        )

    def _law_part(
        self,
        signature: SignatureValue,
        realization: Mapping[str, Symbol],
        module: ModuleIdentity,
        prefix: str,
        mode: Mode,
    ) -> _LawPart:
        """The family sorts and operations one signature adds to a theory.

        Parameters
        ----------
        signature : SignatureValue
            The signature, the matched one or the signature of one of its
            nested modules.
        realization : Mapping[str, Symbol]
            Each of its items mapped to the module's declaration.
        module : ModuleIdentity
            The module as the match knows it.
        prefix : str
            The path of nested module items leading to it, as ``Base.``;
            empty for the matched signature.
        mode : Mode
            The program whose declarations interpret the sorts and
            operations: the run-time program, where an obligation is
            checked, or the checking program, where the laws of generic
            code are compared.

        Returns
        -------
        _LawPart
            Its families and computations and those of its nested modules,
            each named by its path from the matched signature.

        Raises
        ------
        TypeError
            If a nested module item names no signature, the matched module
            lacks an item the match already established, or a computation
            item walks to another statement.
        """
        own_families = tuple(
            item.name for item in signature.items if item.form == "abstract"
        )
        families = {name: prefix + name for name in own_families}
        definitions = {
            item.name: self._alias_definition(signature.identity, item)
            for item in signature.items
            if item.form == "alias"
        }
        nested_parts: list[_LawPart] = []
        for item in signature.items:
            if item.form != "module":
                continue
            inner = NestedModule(parent=module, name=item.name)
            nested = self.nested_signature(inner)
            if nested is None:
                raise TypeError(f"module item {item.name!r} has no signature")
            symbol = realization[item.name]
            nested_value = self.value(
                NestedModule(parent=symbol.module, name=symbol.name)
            )
            nested_realization: dict[str, Symbol] = {}
            for nested_item in nested.items:
                entry = nested_value.interface.get(nested_item.name)
                if entry is None:
                    raise TypeError(
                        f"nested module {item.name!r} matched without "
                        f"exporting {nested_item.name!r}"
                    )
                nested_realization[nested_item.name] = Symbol(
                    module=entry.origin, name=entry.origin_name, kinds=entry.kinds
                )
            part = self._law_part(
                nested, nested_realization, inner, f"{prefix}{item.name}.", mode
            )
            nested_parts.append(part)
            for sort in part.sorts:
                families[sort.removeprefix(prefix)] = sort
        # A family defined as a type is that type, so it has its sort.
        for name in definitions:
            reached = name
            seen: set[str] = set()
            while reached in definitions and reached not in seen:
                seen.add(reached)
                reached = _law_sort(definitions[reached], {})
            families[name] = families.get(reached, reached)
        operations: list[LawOperation] = []
        computations: list[str] = []
        for item in signature.items:
            if item.form != "value":
                continue
            spec = self.walk_item(signature.identity, item)
            if not isinstance(spec, QiecComputationSpec):
                raise TypeError(f"computation item {item.name!r} walked to {spec.kind}")
            sorts = [
                _law_sort(type_expr, families)
                for type_expr in (
                    *(parameter.type_expr for parameter in spec.parameters),
                    spec.result_type,
                )
            ]
            operations.append(
                LawOperation(
                    name=prefix + item.name,
                    inputs=tuple(sorts[:-1]),
                    output=sorts[-1],
                    binders=_binder_names(spec.binders),
                )
            )
            computations.append(item.name)
        interpretations = tuple(
            LawInterpretation(
                symbol=prefix + name,
                value=_display_realization(
                    self.realize(realization[name], mode), as_stored
                ),
            )
            for name in (*own_families, *computations)
        )
        return _LawPart(
            sorts=(
                *(prefix + name for name in own_families),
                *(sort for part in nested_parts for sort in part.sorts),
            ),
            operations=(
                *operations,
                *(operation for part in nested_parts for operation in part.operations),
            ),
            interpretations=(
                *interpretations,
                *(item for part in nested_parts for item in part.interpretations),
            ),
        )

    def _alphabet(self, symbol: Symbol) -> AlphabetSpec | TypeEnumSet | None:
        """Read the declared alphabet, following object aliases."""
        seen: set[tuple[ModuleIdentity, str]] = set()
        while (key := (symbol.module, symbol.name)) not in seen:
            seen.add(key)
            declaration = self.declaration(symbol, "checking")
            if isinstance(declaration, AlphabetSpec):
                return declaration
            if isinstance(declaration, QiecIndexDecl):
                if any(item.arguments for item in declaration.constructors):
                    return None
                return TypeEnumSet(
                    elements=tuple(
                        item.name.rsplit(":", 1)[-1]
                        for item in declaration.constructors
                    )
                )
            if not isinstance(declaration, ObjectDecl):
                return None
            if isinstance(declaration.init, TypeEnumSet):
                return declaration.init
            if not isinstance(declaration.init, TypeFromExpr):
                return None
            expr = declaration.init.expr
            if not isinstance(expr, TypeName):
                return None
            referenced = self._named.get(expr.name)
            if referenced is None:
                return None
            symbol = referenced

        return None

    def _match_item(
        self,
        item: SignatureItem,
        spec: Statement,
        symbol: Symbol,
        prefix: str,
        location: SourceLocation,
        probe: ModuleIdentity,
    ) -> None:
        """Check one item of a match (see `match`)."""
        if item.form == "value":
            if not isinstance(spec, QiecComputationSpec):
                raise TypeError(f"computation item {item.name!r} walked to {spec.kind}")
            callee = self.realize(symbol, "checking")
            if not isinstance(callee, NamedRealization):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} is not a computation",
                    location,
                )
            witness = QiecComputationDecl(
                name=flat_name(probe, item.name),
                binders=spec.binders,
                parameters=spec.parameters,
                result_type=spec.result_type,
                effects=spec.effects,
                body=QiecCallComputation(
                    callee=callee.name,
                    static_arguments=tuple(
                        QiecTypeName(name=name) for name in _binder_names(spec.binders)
                    ),
                    arguments=tuple(
                        LetExprVar(name=parameter.name) for parameter in spec.parameters
                    ),
                ),
            )
            self.witnesses.append(
                Witness(
                    witness,
                    f"{prefix}: computation {item.name!r} does not have the "
                    "specified type and effect row",
                    location,
                )
            )
            return
        if item.form == "alphabet":
            assert isinstance(spec, AlphabetSpec)
            alphabet = self._alphabet(symbol)
            if alphabet is None:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} must enumerate its symbols, as an "
                    "enumerated object or an index sort of constructors without "
                    "arguments",
                    location,
                )
            if spec.uniquely_decodable:
                problem = _decoding_problem(alphabet)
                if problem is not None:
                    raise module_error(
                        "signature-mismatch",
                        f"{prefix}: alphabet {item.name!r} must be uniquely "
                        f"decodable; {problem}",
                        location,
                    )
            return
        if item.form == "module":
            nested = self.nested_signature(NestedModule(parent=probe, name=item.name))
            if nested is None:
                raise TypeError(f"module item {item.name!r} has no signature")
            self.match(
                self.value(NestedModule(parent=symbol.module, name=symbol.name)),
                nested,
                location,
            )
            return

        declared = self.declaration(symbol, "checking")
        if item.form == "relation":
            assert isinstance(spec, RelationSpec)
            if isinstance(declared, RelationSpec):
                if (
                    comparable(spec.weights) != comparable(declared.weights)
                    or spec.tapes != declared.tapes
                    or spec.algebra != declared.algebra
                ):
                    raise module_error(
                        "signature-mismatch",
                        f"{prefix}: relation {item.name!r} has another interface",
                        location,
                    )
                return
            actual = self.realize(symbol, "checking")
            assert isinstance(actual, NamedRealization)
            self.witnesses.append(
                Witness(
                    spec.with_(
                        name=flat_name(probe, item.name), realization=actual.name
                    ),
                    f"{prefix}: relation {item.name!r} differs from the signature",
                    location,
                )
            )
            return
        if item.form == "alias":
            if not isinstance(spec, QiecFamilySpec) or spec.definition is None:
                raise TypeError(f"family item {item.name!r} walked to {spec.kind}")
            required = _type_realization(spec.definition, ())
            actual = self.realize(symbol, "checking")
            if comparable(required) != comparable(actual):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: family {item.name!r} is "
                    f"{_display_realization(actual, self.written_at(location))}, and "
                    "the signature says it is "
                    f"{_display_realization(required, self.written_at(location))}",
                    location,
                )
            return
        if item.form == "abstract":
            if not isinstance(spec, QiecFamilySpec):
                raise TypeError(f"family item {item.name!r} walked to {spec.kind}")
            if isinstance(declared, QiecFamilyDecl | QiecFamilySpec):
                if _kinds(declared.parameters) != _kinds(spec.parameters) or len(
                    declared.indices
                ) != len(spec.indices):
                    raise module_error(
                        "signature-mismatch",
                        f"{prefix}: family {item.name!r} takes "
                        f"{len(declared.parameters)} parameter(s) and "
                        f"{len(declared.indices)} index(es); the signature specifies "
                        f"{len(spec.parameters)} and {len(spec.indices)}",
                        location,
                    )
            elif spec.parameters or spec.indices:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} takes no parameters, and the signature "
                    "specifies a family with parameters",
                    location,
                )
            elif isinstance(declared, ObjectDecl) and self._alphabet(symbol) is None:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} is an object that is not a type of "
                    "values; a family item is matched by a type, such as a family, "
                    "an index sort, or an enumerated object",
                    location,
                )
            if isinstance(spec.result_kind, QiecFiniteKind):
                self._witness_finite(item, spec, symbol, prefix, location, probe)
            return
        if declared is None:
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {item.name!r} has no declaration to compare",
                location,
            )
        if item.form == "deduction":
            if not isinstance(spec, DeductionSpec) or not isinstance(
                declared, DeductionDecl | DeductionSpec
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} is not a deduction",
                    location,
                )
            if comparable(spec.domain) != comparable(declared.domain) or (
                comparable(spec.codomain) != comparable(declared.codomain)
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: deduction {item.name!r} has another header than the "
                    "signature specifies",
                    location,
                )
            return
        if item.form == "program":
            if not isinstance(spec, ProgramSpec):
                raise TypeError(f"program item {item.name!r} walked to {spec.kind}")
            self._match_program(item, spec, symbol, declared, prefix, location, probe)
            return
        if item.form == "distribution":
            if not isinstance(spec, DistributionSpec):
                raise TypeError(
                    f"distribution item {item.name!r} walked to {spec.kind}"
                )
            self._match_distribution(
                item, spec, symbol, declared, prefix, location, probe
            )
            return
        if item.form == "morphism":
            if not isinstance(spec, MorphismDecl) or not isinstance(
                declared, MorphismDecl
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: {item.name!r} is not a morphism",
                    location,
                )
            if comparable(spec.domain) != comparable(declared.domain) or (
                comparable(spec.codomain) != comparable(declared.codomain)
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: morphism {item.name!r} has another type than the "
                    "signature specifies",
                    location,
                )
            options = {option.key: comparable(option) for option in declared.options}
            for option in spec.options:
                if options.get(option.key) != comparable(option):
                    raise module_error(
                        "signature-mismatch",
                        f"{prefix}: morphism {item.name!r} does not have the option "
                        f"{option.key!r} the signature specifies",
                        location,
                    )
            return
        if comparable(spec) != comparable(declared):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {item.kind} {item.name!r} differs from the signature's "
                + _difference(spec, declared),
                location,
            )

    def _witness_finite(
        self,
        item: SignatureItem,
        spec: QiecFamilySpec,
        symbol: Symbol,
        prefix: str,
        location: SourceLocation,
        probe: ModuleIdentity,
    ) -> None:
        """Witness that the type matching a ``FinSet`` family item is finite.

        The witness computes with a table over the type, so it checks
        exactly when the type is one a tensor axis ranges over, at every
        value of the family's static parameters.

        Parameters
        ----------
        item : SignatureItem
            The item, specified ``family T : FinSet``.
        spec : QiecFamilySpec
            Its specification.
        symbol : Symbol
            The matching module's declaration.
        prefix : str
            The opening of a mismatch report.
        location : SourceLocation
            Where the match happens.
        probe : ModuleIdentity
            The identity the match's generated names belong to.
        """
        actual = self.realize(symbol, "checking")
        binders = spec.parameters
        if isinstance(actual, TypeRealization):
            binders = tuple(
                binder.with_(name=name)
                for binder, name in zip(binders, actual.binders, strict=True)
            )
            type_ = actual.type_expr
        elif isinstance(actual, NamedRealization):
            arguments = tuple(
                QiecTypeName(name=name) for name in _binder_names(binders)
            )
            type_ = (
                QiecTypeApplication(constructor=actual.name, static_arguments=arguments)
                if arguments
                else QiecTypeName(name=actual.name)
            )
        else:
            raise TypeError(f"family item {item.name!r} realized as {actual.kind}")
        table = QiecTypeApplication(constructor="Real", static_arguments=(type_,))
        self.witnesses.append(
            Witness(
                QiecComputationDecl(
                    name=flat_name(probe, item.name),
                    binders=binders,
                    parameters=(
                        QiecValueParameter(name=PROGRAM_RESULT, type_expr=table),
                    ),
                    result_type=table,
                    effects=QiecEffectRow(),
                    body=QiecReturnComputation(value=LetExprVar(name=PROGRAM_RESULT)),
                ),
                f"{prefix}: family {item.name!r} is not finite, and the signature "
                "specifies `FinSet`",
                location,
            )
        )

    def _match_program(
        self,
        item: SignatureItem,
        spec: ProgramSpec,
        symbol: Symbol,
        declared: Statement,
        prefix: str,
        location: SourceLocation,
        probe: ModuleIdentity,
    ) -> None:
        """Check a module's program against a signature's program item.

        The header must agree up to the names of its binders and
        parameters; every option the signature states other than
        ``effects`` must be the program's; the effects the program performs
        must be among those the signature's ``effects`` lists; and a
        generated witness program, which calls the module's program and
        passes its value to a computation taking the specified result
        type, must check.

        Parameters
        ----------
        item : SignatureItem
            The item.
        spec : ProgramSpec
            Its walked specification.
        symbol : Symbol
            The module's declaration of it.
        declared : Statement
            That declaration, walked.
        prefix : str
            The mismatch message's opening.
        location : SourceLocation
            Where the match is required.
        probe : ModuleIdentity
            The transparent sealing the match is checked through.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` for a declaration that is not
            a program, another header, a missing option, or an effect the
            signature does not list.
        """
        if not isinstance(declared, ProgramDecl | ProgramSpec):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {item.name!r} is not a program",
                location,
            )
        if _kinds(spec.binders) != _kinds(declared.binders) or _program_header(
            spec, spec
        ) != _program_header(declared, spec):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: program {item.name!r} has another header than the "
                "signature specifies (its static binders, parameters, domain, or "
                "codomain differ)",
                location,
            )
        options = {option.key: comparable(option) for option in declared.options}
        for option in spec.options:
            if option.key != "effects" and options.get(option.key) != comparable(
                option
            ):
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: program {item.name!r} does not have the option "
                    f"{option.key!r} the signature specifies",
                    location,
                )
        allowed = get_program_effects(spec.options, line=spec.line, col=spec.col)
        if allowed is not None:
            performed = self.program_effects(symbol, frozenset())
            extra = sorted(
                performed - {"Pure"} if "Pure" in allowed else performed - allowed
            )
            if extra:
                listed = ", ".join(sorted(allowed)) or "nothing"
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: program {item.name!r} performs {', '.join(extra)}, "
                    f"and the signature's effects list {listed}",
                    location,
                )
        callee = self.realize(symbol, "checking")
        if not isinstance(callee, NamedRealization):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {item.name!r} is not a program",
                location,
            )
        witness_name = flat_name(probe, item.name)
        returns_name = witness_name + PROGRAM_VALUE
        static_arguments = tuple(
            QiecTypeName(name=name) for name in _binder_names(spec.binders)
        )
        arguments = tuple(LetExprVar(name=name) for name in _program_arguments(spec))
        returns = QiecComputationDecl(
            name=returns_name,
            binders=spec.binders,
            parameters=(
                QiecValueParameter(name=PROGRAM_RESULT, type_expr=spec.result_type),
            ),
            result_type=spec.result_type,
            effects=QiecEffectRow(),
            body=QiecReturnComputation(value=LetExprVar(name=PROGRAM_RESULT)),
        )
        program = ProgramDecl(
            name=witness_name,
            params=spec.params,
            type_params=spec.type_params,
            binders=spec.binders,
            value_parameters=spec.value_parameters,
            domain=spec.domain,
            codomain=spec.codomain,
            options=tuple(option for option in spec.options if option.key != "effects"),
            draws=(
                CallStep(
                    name=PROGRAM_DRAWN,
                    call=QiecCallComputation(
                        callee=callee.name,
                        static_arguments=static_arguments,
                        arguments=arguments,
                    ),
                ),
                CallStep(
                    name=PROGRAM_RESULT,
                    call=QiecCallComputation(
                        callee=returns_name,
                        static_arguments=static_arguments,
                        arguments=(LetExprVar(name=PROGRAM_DRAWN),),
                    ),
                ),
            ),
            return_vars=(PROGRAM_RESULT,),
        )
        self.witnesses.append(
            Witness(
                (returns, program),
                f"{prefix}: program {item.name!r} does not return a value of the "
                "specified type",
                location,
            )
        )

    def _match_distribution(
        self,
        item: SignatureItem,
        spec: DistributionSpec,
        symbol: Symbol,
        declared: Statement,
        prefix: str,
        location: SourceLocation,
        probe: ModuleIdentity,
    ) -> None:
        """Check a module's distribution against a signature's distribution item.

        The parameters must have the specified names in the specified order,
        since a draw may give an argument by name. The distribution must
        have a ``log_density`` and every member the specification lists; each
        is witnessed by a computation that calls it at the specified type
        and row. The support and the constraints are compared by the
        contracts the two headers declare.

        Parameters
        ----------
        item : SignatureItem
            The item.
        spec : DistributionSpec
            Its walked specification.
        symbol : Symbol
            The module's declaration of it.
        declared : Statement
            That declaration, walked.
        prefix : str
            The mismatch message's opening.
        location : SourceLocation
            Where the match is required.
        probe : ModuleIdentity
            The transparent sealing the match is checked through.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch`` for a declaration that is not a
            distribution, another telescope or parameter list, or a missing
            member.
        """
        callee = self.realize(symbol, "checking")
        if not isinstance(
            declared, QiecDistributionDecl | DistributionSpec
        ) or not isinstance(callee, NamedRealization):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: {item.name!r} is not a distribution",
                location,
            )
        if _kinds(spec.binders) != _kinds(declared.binders):
            raise module_error(
                "signature-mismatch",
                f"{prefix}: distribution {item.name!r} has "
                f"{len(declared.binders)} static binder(s) and the signature "
                f"specifies {len(spec.binders)}, or their kinds differ",
                location,
            )
        names = tuple(parameter.name for parameter in spec.parameters)
        found = tuple(parameter.name for parameter in declared.parameters)
        if names != found:
            raise module_error(
                "signature-mismatch",
                f"{prefix}: distribution {item.name!r} takes the parameters "
                f"({', '.join(found)}), and the signature specifies "
                f"({', '.join(names)})",
                location,
            )
        members = _specified_members(spec)
        provided = {member.name for member in _declared_member_headers(declared)}
        required = ", ".join(repr(member.name) for member in members)
        for member in members:
            if member.name not in provided:
                raise module_error(
                    "signature-mismatch",
                    f"{prefix}: distribution {item.name!r} has no member "
                    f"{member.name!r}; the signature requires {required}"
                    + ("" if spec.members else " alone, as its header lists no member"),
                    location,
                )
        witness_name = flat_name(probe, item.name)
        for member in members:
            self.witnesses.append(
                Witness(
                    _member_call(
                        spec,
                        member,
                        member_name(witness_name, member.name),
                        member_name(callee.name, member.name),
                    ),
                    f"{prefix}: member {member.name!r} of distribution "
                    f"{item.name!r} does not have the specified type and effect row",
                    location,
                )
            )
        self.witnesses.append(
            Witness(
                spec.with_(name=witness_name, realization=callee.name),
                f"{prefix}: distribution {item.name!r} has another support or "
                "another parameter constraint than the signature specifies",
                location,
            )
        )

    def program_effects(
        self, symbol: Symbol, visiting: frozenset[str]
    ) -> frozenset[str]:
        """The effects a program performs, read from its steps.

        A program's steps contribute ``Sample`` for a sample, ``Score`` for
        an observation or a score, and ``Marginal`` for a marginalization;
        a call contributes what the callee performs: a program's effects,
        or a computation's row read as the program effects its instances'
        interfaces are (``Random`` as ``Sample``). A program known by its
        signature performs what the signature's ``effects`` lists, and
        every effect when it lists none.

        Parameters
        ----------
        symbol : Symbol
            The program.
        visiting : frozenset[str]
            The flat names of the programs whose effects are being read,
            which a recursive call adds nothing for.

        Returns
        -------
        frozenset[str]
            The effects, in the vocabulary of the ``effects`` option.
        """
        declared = self.declaration(symbol, "checking")
        if isinstance(declared, ProgramSpec):
            stated = get_program_effects(
                declared.options, line=declared.line, col=declared.col
            )
            return ALL_PROGRAM_EFFECTS if stated is None else stated
        if not isinstance(declared, ProgramDecl):
            return frozenset()
        visiting = visiting | {declared.name}
        effects: set[str] = set()
        stack: list[dx.Model] = list(declared.draws)
        while stack:
            node = stack.pop()
            effects.update(
                effect for step, effect in _STEP_EFFECTS if isinstance(node, step)
            )
            if isinstance(node, CallStep) and node.call.callee not in visiting:
                effects |= self._call_effects(node.call.callee, visiting)
            stack.extend(ast_children(node))
        return frozenset(effects)

    def _call_effects(self, callee: str, visiting: frozenset[str]) -> frozenset[str]:
        """The program effects a call of a flat name performs."""
        symbol = self._named.get(callee)
        if symbol is None:
            return frozenset()
        declared = self.declaration(symbol, "checking")
        if isinstance(declared, ProgramDecl | ProgramSpec):
            return self.program_effects(symbol, visiting)
        if isinstance(declared, QiecComputationDecl | QiecComputationSpec):
            return frozenset(
                _INTERFACE_EFFECTS.get(self.effect_of(entry.instance), entry.instance)
                for entry in declared.effects.entries
            )
        return frozenset()

    # -- realization ----------------------------------------------------------

    def flat(self, module: ModuleIdentity, name: str) -> str:
        """The flat-program name of a module's declaration.

        Parameters
        ----------
        module : ModuleIdentity
            The declaring module.
        name : str
            The declaration's name.

        Returns
        -------
        str
            The bare name for the root's own declaration (the root linked
            with fillings is still the root, of which a program has one
            instance), ``display:name`` otherwise.
        """
        return name if self._is_root(module) else flat_name(module, name)

    def _is_root(self, module: ModuleIdentity) -> bool:
        """Whether a module is the program's root, possibly linked.

        Parameters
        ----------
        module : ModuleIdentity
            A module.

        Returns
        -------
        bool
            True for the root and for the root applied to its hole
            fillings, of which a program has one instance.
        """
        return module == self.root or (
            isinstance(module, AppliedModule)
            and module.functor == self.root
            and not module.instance
        )

    def realize(self, symbol: Symbol, mode: Mode) -> Realization:
        """What a module-level name is in a flat program.

        Parameters
        ----------
        symbol : Symbol
            The name and the module that declares it.
        mode : Mode
            The program being built.

        Returns
        -------
        Realization
            The flat declaration it names, or the type a family alias stands
            for.

        Raises
        ------
        ModuleError
            If family aliases are defined in terms of themselves.
        """
        key = (symbol.module, symbol.name, mode)
        found = self._realized.get(key)
        if found is not None:
            return found
        if key in self._realizing:
            raise module_error(
                "module-recursion",
                f"family {symbol.name!r} of "
                f"{self.written_module_at(symbol.module, self._identity_location(symbol.module))} is "
                "defined in terms of itself",
                self._identity_location(symbol.module),
            )
        self._realizing.append(key)
        try:
            realization = self._realize(symbol, mode)
        finally:
            self._realizing.pop()
        self._realized[key] = realization
        if isinstance(realization, NamedRealization):
            self._named.setdefault(realization.name, symbol)
        return realization

    def _realize(self, symbol: Symbol, mode: Mode) -> Realization:
        """Compute a realization (see `realize`)."""
        module = symbol.module
        if isinstance(module, NestedModule):
            revealed = self.reveal(module, mode)
            if revealed != module:
                return self.realize(symbol.with_(module=revealed), mode)
            nested = self.nested_signature(module)
            if nested is not None:
                return self._abstract(module, nested, symbol.name, mode)
        if isinstance(module, SealedModule):
            seal = self._seals.get(module)
            if seal is None:
                raise TypeError(f"no sealing {module_display(module)} was evaluated")
            if not seal.opaque or mode == "runtime":
                target = seal.realization.get(symbol.name)
                if target is None:
                    raise TypeError(
                        f"{symbol.name!r} is no item of {seal.signature.display}"
                    )
                return self.realize(target, mode)
            return self._abstract(module, seal.signature, symbol.name, mode)
        if isinstance(module, ParameterModule):
            return self._abstract(
                module, self.parameter_signature(module), symbol.name, mode
            )
        if isinstance(module, HoleModule):
            return self._abstract(
                module, self.hole_signature(module), symbol.name, mode
            )
        if isinstance(module, NestedModule) and (
            self._declared_as(module, frozenset({"model_decl"})) is not None
        ):
            interpreting = self._interpreting(symbol, module)
            if interpreting is None:
                carrier = self._builtin_carrier(module, symbol.name)
                return TypeRealization(type_expr=QiecTypeName(name=carrier))
            return self.realize(interpreting, mode)
        declared = self._declared_as(module, frozenset({"deduction_decl"}))
        if declared is not None:
            assert isinstance(module, NestedModule)
            composed = self._composed(module)
            symbols = deduction_signature_symbols(composed, signature=False).slots()
            if symbol.name == WEIGHT_SORT and symbol.name not in symbols:
                # The weight sort the deduction provides, unless an atom of
                # the deduction takes its name.
                kernel = self.deduction_kernel(module)
                if kernel is None:
                    raise TypeError(
                        f"deduction {module.name} runs in no instance; a bound "
                        "admits only a deduction that runs in one"
                    )
                return TypeRealization(
                    type_expr=QiecTypeName(name=render_static(kernel.carrier))
                )
            provided = next(
                (
                    member
                    for member in DEDUCTION_INTERFACE
                    if member.name == symbol.name
                ),
                None,
            )
            if (
                provided is not None
                and provided.queries_facts
                and symbol.name not in symbols
                and (composed.lexicon or composed.lexicon_from_file is not None)
            ):
                raise module_error(
                    "signature-mismatch",
                    f"deduction {module.name} has a lexicon, so it reads its facts "
                    f"with a sentence and its query {symbol.name} takes the tokens "
                    "first; a deduction bound states the queries of a deduction "
                    f"that reads its facts alone, so generic code cannot call "
                    f"{symbol.name} on {module.name}",
                    self.vertex_location(declared[0].region, declared[1]),
                )
            return NamedRealization(
                name=self.flat(
                    module.parent, member_name(module.name, *symbol.name.split("."))
                )
            )
        context = self.context(module)
        vid = self.declaring_statement(context.region, symbol.name)
        tree = self.tree(context.region)
        if vid is not None and tree.kind(vid) == "family_spec":
            definition = tree.field(vid, "definition")
            if definition is None:
                raise module_error(
                    "signature-item",
                    f"family {symbol.name!r} of "
                    f"{self.written_module_at(module, self.vertex_location(context.region, vid))} has "
                    "neither constructors nor a definition; an abstract family "
                    "belongs in a signature",
                    self.vertex_location(context.region, vid),
                )
            binders = (
                tuple(
                    _raw(tree, name)
                    for binder in tree.fields(
                        tree.field(vid, "parameters") or "", "binders"
                    )
                    for name in [tree.field(binder, "name")]
                    if name is not None
                )
                if tree.field(vid, "parameters") is not None
                else ()
            )
            return _type_realization(
                self.realize_type(definition, module, None, mode), binders
            )
        name = self.flat(module, symbol.name)
        if (
            vid is not None
            and tree.kind(vid) == "computation_decl"
            and any(
                tree.kind(item) in _MODULE_PARAMETER_KINDS
                for item in tree.fields(vid, "parameters")
            )
        ):
            self._templates[name] = NestedModule(parent=module, name=symbol.name)
        return NamedRealization(name=name)

    def _abstract(
        self,
        module: ModuleIdentity,
        signature: SignatureValue,
        name: str,
        mode: Mode,
    ) -> Realization:
        """Realize an item of a module known by its signature alone."""
        if mode == "runtime":
            raise TypeError(
                f"{module_display(module)} has no run-time declarations; "
                "generic code is walked at its instances"
            )
        constraint = signature.constraint(name)
        if constraint is not None:
            realized = self.constraint_realization(constraint, mode)
            if isinstance(module, ParameterModule) and self._is_template(
                module.functor
            ):
                rigid = self.binder_skolems(module.functor)
                if rigid:
                    return _substitute_names(realized, rigid)
            return realized
        item = signature.item(name)
        if item is not None and item.form == "alias":
            origin = item.origin if item.origin is not None else signature.identity
            context = self.signature_context(origin, module)
            tree = self.tree(context.region)
            definition = tree.field(item.statement, "definition")
            if definition is None:
                raise TypeError(f"alias item {name!r} has no definition")
            return self.realize_type_in(definition, context, mode)
        if (
            item is not None
            and item.form == "provided"
            and signature.weights is not None
            and name == WEIGHT_SORT
        ):
            return TypeRealization(type_expr=signature.weights.carrier)
        if module not in self.skolems:
            self.skolems.append(module)
        return NamedRealization(name=flat_name(module, name))

    def realize_type(
        self,
        vid: str,
        written_in: ModuleIdentity,
        constraint: SharingSpec | None,
        mode: Mode,
    ) -> Realization:
        """Realize a type written in a module instance's scope.

        Parameters
        ----------
        vid : str
            The type's node.
        written_in : ModuleIdentity
            The module instance whose region holds it.
        constraint : SharingSpec | None
            The sharing constraint it belongs to, if any (for diagnostics).
        mode : Mode
            The program being built.

        Returns
        -------
        Realization
            The type, as a name when it is one.
        """
        return self.realize_type_in(vid, self.context(written_in), mode)

    def realize_type_in(self, vid: str, context: Context, mode: Mode) -> Realization:
        """Realize a type node of a region instance.

        Parameters
        ----------
        vid : str
            The type's node.
        context : Context
            The region instance.
        mode : Mode
            The program being built.

        Returns
        -------
        Realization
            The type, as a name when it is one.
        """
        tree = self.tree(context.region)
        consts = tree.consts(vid)
        view = self.view(
            context, mode, span=(int(consts["start-byte"]), int(consts["end-byte"]))
        )
        tree.set_view(view)
        walked = _walk_type(tree, vid)
        return _type_realization(self.expand_type(walked), ())

    # -- views and walks ------------------------------------------------------

    def view(
        self,
        context: Context,
        mode: Mode,
        *,
        span: tuple[int, int] | None = None,
    ) -> NameView:
        """How the walkers read a region instance's names.

        Parameters
        ----------
        context : Context
            The region instance.
        mode : Mode
            The program being built.
        span : tuple[int, int] | None
            Read only the tokens inside this byte span (a type being
            realized), so realizing one name never realizes the rest of
            the region.

        Returns
        -------
        NameView
            Each resolved token's flat name.
        """
        key = (context.identity, context.region, mode)
        found = self._views.get(key) if span is None else None
        if found is not None:
            return found
        uses: list[NameUse] = []
        opened: list[NameUse] = []
        tree = self.tree(context.region)
        for resolution in self.checked(context.region).resolutions:
            if resolution.role == "import":
                continue
            if span is not None and not (
                span[0] <= resolution.start and resolution.end <= span[1]
            ):
                continue
            use = self._name_use(resolution, context, mode, tree)
            if use is not None:
                (opened if resolution.opened else uses).append(use)
        view = NameView(
            uses=tuple(uses),
            line_offset=self.offsets.get(context.region.file, 0),
            opened=tuple(opened),
        )
        if span is None:
            self._views[key] = view
        return view

    def _name_use(
        self, resolution: Resolution, context: Context, mode: Mode, tree: _Tree
    ) -> NameUse | None:
        """How one resolved token reads in a region instance."""
        location = self.location(context.region, resolution.line, resolution.column)
        if resolution.module is not None:
            module = self.value(substitute(resolution.module, context.substitution))
            return NameUse(
                start=resolution.start,
                end=resolution.end,
                reference=self.module_marker(module.identity),
            )
        if resolution.symbol is None:
            original = tree.source[resolution.start : resolution.end].decode("utf-8")
            segments = original.split(".")
            return NameUse(
                start=resolution.start,
                end=resolution.end,
                reference=".".join(segments[: len(segments) - resolution.members]),
                members=resolution.members,
            )
        symbol, path = self.dereference(
            self._instantiate(resolution.symbol, context), resolution.path, location
        )
        if "signature" in symbol.kinds and not path:
            return None
        if "module" in symbol.kinds and not path:
            if resolution.role == "declaration":
                return None
            module = self.value(NestedModule(parent=symbol.module, name=symbol.name))
            return NameUse(
                start=resolution.start,
                end=resolution.end,
                reference=self.module_marker(module.identity),
            )
        if path:
            self._refuse_derived_member(symbol, path, location)
        if resolution.role == "declaration" and self._declares_alias(symbol):
            return NameUse(
                start=resolution.start,
                end=resolution.end,
                reference=flat_name(symbol.module, symbol.name),
            )
        realization = self.realize(symbol, mode)
        if isinstance(realization, TypeRealization):
            if path:
                raise module_error(
                    "name-unknown",
                    f"{symbol.name!r} stands for the type "
                    f"{_display_realization(realization, self.written_at(location))}, "
                    "which has no member "
                    f"{path[0]!r}",
                    location,
                )
            reference = self.type_marker(
                realization, flat_name(symbol.module, symbol.name), mode
            )
        elif isinstance(realization, NamedRealization):
            reference = (
                member_name(realization.name, *path) if path else realization.name
            )
        else:
            raise TypeError(f"unknown realization {type(realization).__name__}")
        return NameUse(
            start=resolution.start,
            end=resolution.end,
            reference=reference,
            members=resolution.members,
        )

    def _bound_folds(self, module: ModuleIdentity) -> dict[str, NestedModule]:
        """The folds generic code may name below a deduction parameter's items.

        Parameters
        ----------
        module : ModuleIdentity
            The parameter.

        Returns
        -------
        dict[str, NestedModule]
            Each signature of the bound that derives a fold, by its local
            name, which ``K.Item.fold.S`` writes. A name two of them share
            is absent: it says neither.
        """
        signature = self.known_signature(module)
        if signature is None or signature.deduction is None:
            return {}
        core = signature.identity
        assert isinstance(core, NestedModule)
        named: dict[str, list[NestedModule]] = {}
        for part in self.deduction_closure(core):
            declared = self._walked(part, "deduction_signature")
            assert isinstance(declared, DeductionSignatureDecl)
            if has_fold(declared.deriving):
                named.setdefault(part.name, []).append(part)
        return {name: parts[0] for name, parts in named.items() if len(parts) == 1}

    def _refuse_derived_member(
        self, symbol: Symbol, path: tuple[str, ...], location: SourceLocation
    ) -> None:
        """Refuse a member named below an abstract family of a parameter.

        A signature states an abstract family, the item family of a
        deduction bound, or an abstract family every deduction provides
        (its certificates), and nothing below it beyond what it states: a
        member derived for the family, such as its fold or its `show`, and
        a constructor of a provided abstract family, such as a rule node
        of a certificate, are each argument's own and may differ from
        another's. Generic code that names one is refused where it names
        it.

        Parameters
        ----------
        symbol : Symbol
            The declaration a token's head reaches.
        path : tuple[str, ...]
            The member path left below it.
        location : SourceLocation
            The token's location.

        Raises
        ------
        ModuleError
            With code ``module-abstraction``, if ``symbol`` is an abstract
            family, the item family, or a provided abstract family of a
            module parameter's signature.
        """
        bound = self.known_signature(symbol.module)
        if bound is None:
            return
        item = next((entry for entry in bound.items if entry.name == symbol.name), None)
        if item is None or item.form not in ("abstract", "items", "provided"):
            return
        family = written_item(flat_name(symbol.module, symbol.name))
        member = f"{family}.{'.'.join(path)}"
        if item.form == "provided":
            provided = next(
                (entry for entry in DEDUCTION_INTERFACE if entry.name == symbol.name),
                None,
            )
            if provided is None or provided.kind != "family" or not provided.abstract:
                return
            uses = [
                written_item(flat_name(symbol.module, entry.name))
                for entry in DEDUCTION_INTERFACE
                if entry.name != symbol.name
                and any(
                    entry.name == stated.name and stated.form == "provided"
                    for stated in bound.items
                )
                and (
                    entry.name.startswith(f"{symbol.name}.")
                    or _member_mentions(entry, symbol.name)
                )
            ]
            raise module_error(
                "module-abstraction",
                f"{member} is not a member of the bound {bound.display}: the bound "
                f"states {family} abstract, since its constructors are each "
                "deduction's own and an extension's differ from the core's, so "
                "generic code names none of them; it holds a value of "
                f"{family} and uses it through what the bound states with it, "
                + _listed(uses),
                location,
            )
        if item.form == "items":
            folds = self._bound_folds(symbol.module) if symbol.name == ITEM_SORT else {}
            if len(path) == 2 and path[0] == FOLD_MEMBER and path[1] in folds:
                self._written_folds.setdefault(symbol.module, set()).add(path[1])
                return
            stated = [f"{family}.{FOLD_MEMBER}.{name}" for name in folds]
            raise module_error(
                "module-abstraction",
                f"{member} is not a member of the bound {bound.display}: the bound "
                "admits items it does not name, the constructors an extension "
                f"adds, and a member derived for {symbol.name}, such as a fold "
                "with one case per constructor, is declared with each deduction; "
                "a generic operation cases on the item, with a case for each "
                "constructor the bound names and a case (`_ =>`) for the items it "
                "does not name"
                + (
                    f", or folds with {_listed(stated)}, which has the cases of the "
                    "signature it names and one for every other item"
                    if stated
                    else ""
                ),
                location,
            )
        raise module_error(
            "module-abstraction",
            f"{member} is not a member of the signature "
            f"{bound.written(self.spelling_at(location))}: the "
            f"signature states {symbol.name} abstract, and a member derived for it "
            "is declared with each module that gives the family; generic code "
            "reaches only what the signature states",
            location,
        )

    def _declares_alias(self, symbol: Symbol) -> bool:
        """Whether a declaration token declares a name for a type.

        Such a declaration is never walked into a program (its uses read
        the type), so its own token needs no realization; realizing it
        would read the type it is being realized for.
        """
        module = symbol.module
        signature = (
            self.known_signature(module)
            if isinstance(module, ParameterModule | SealedModule | NestedModule)
            else None
        )
        if signature is not None:
            item = signature.item(symbol.name)
            return signature.constraint(symbol.name) is not None or (
                item is not None and item.form == "alias"
            )
        try:
            context = self.context(module)
        except TypeError:
            return False
        vid = self.declaring_statement(context.region, symbol.name)
        return vid is not None and self.tree(context.region).kind(vid) == "family_spec"

    def module_marker(self, identity: ModuleIdentity) -> str:
        """The name a token reads as when it names a whole module.

        Parameters
        ----------
        identity : ModuleIdentity
            The module.

        Returns
        -------
        str
            A name source cannot spell, which a call of a computation with
            module parameters turns back into the module.
        """
        marker = self._markers.get(identity)
        if marker is None:
            marker = f"{MODULE_MARK}{len(self._markers)}"
            self._markers[identity] = marker
            self._marked[marker] = identity
        return marker

    def marked(self, name: str) -> ModuleIdentity | None:
        """The module a marker name stands for.

        Parameters
        ----------
        name : str
            A name read from a walked program.

        Returns
        -------
        ModuleIdentity | None
            The module, or ``None`` when the name is no marker.
        """
        return self._marked.get(name)

    def type_marker(self, realization: TypeRealization, origin: str, mode: Mode) -> str:
        """The name a token reads as when it names a type alias.

        A type alias denotes its type: every occurrence of one type in one
        program, however it is spelled and wherever it is written, reads as
        one marker. In a type position `expand` replaces the marker by the
        type; in an object position of a program, which names a declared
        object, by the alias the program first named the type by, so two
        object positions name one object exactly when they denote one type.

        Parameters
        ----------
        realization : TypeRealization
            The alias's type.
        origin : str
            The flat name of the alias the token names, which the program
            declares.
        mode : Mode
            The program the token is walked into.

        Returns
        -------
        str
            A name source cannot spell.
        """
        key = (mode, _denotation(realization))
        marker = self._type_markers.get(key)
        if marker is None:
            marker = f"{TYPE_MARK}{len(self._types)}"
            self._types[marker] = realization
            self._type_origins[marker] = origin
            self._type_markers[key] = marker
        return marker

    def expand_type(self, node: QiecTypeExpr) -> QiecTypeExpr:
        """Replace the alias markers of a type by the types they stand for.

        Parameters
        ----------
        node : QiecTypeExpr
            A walked type.

        Returns
        -------
        QiecTypeExpr
            The type with every alias expanded.
        """
        return map_type(node, self._expand_node)

    def expand(self, statement: Statement) -> Statement:
        """Replace the alias markers of a statement by the types they stand for.

        Parameters
        ----------
        statement : Statement
            A walked statement.

        Returns
        -------
        Statement
            The statement with every alias expanded.
        """
        return map_statement(statement, self._expand_node)

    def _expand_node(self, node: dx.Model) -> dx.Model | None:
        """Expand one alias marker node (see `expand`)."""
        if isinstance(node, TypeName):
            origin = self._type_origins.get(node.name)
            if origin is None:
                return None
            named = self._types[node.name]
            if named.binders:
                location = SourceLocation(
                    file="<program>", line=node.line, column=node.col
                )
                raise module_error(
                    "module-application",
                    f"family {written_item(origin)!r} "
                    f"takes {len(named.binders)} static argument(s), so it names no "
                    "object by itself",
                    location,
                )
            self._object_aliases.add(origin)
            return node.with_(name=origin)
        if isinstance(node, QiecTypeName):
            found = self._types.get(node.name)
            if found is None:
                return None
            if found.binders:
                location = SourceLocation(
                    file="<program>", line=node.line, column=node.col
                )
                raise module_error(
                    "module-application",
                    f"family {_display_realization(found, self.written_at(location))} "
                    f"takes {len(found.binders)} static argument(s)",
                    location,
                )
            return found.type_expr
        if isinstance(node, QiecTypeApplication):
            found = self._types.get(node.constructor)
            if found is None:
                return None
            if len(found.binders) != len(node.static_arguments) or node.indices:
                location = SourceLocation(
                    file="<program>", line=node.line, column=node.col
                )
                raise module_error(
                    "module-application",
                    f"family {_display_realization(found, self.written_at(location))} "
                    f"takes {len(found.binders)} static argument(s), "
                    f"{len(node.static_arguments)} given",
                    location,
                )
            arguments = dict(zip(found.binders, node.static_arguments, strict=True))

            def replace(inner: dx.Model) -> dx.Model | None:
                if isinstance(inner, QiecTypeName) and inner.name in arguments:
                    return arguments[inner.name]
                if isinstance(inner, QiecIndexName) and inner.name in arguments:
                    return _alias_index(arguments[inner.name])
                return None

            return map_type(found.type_expr, replace)
        return None

    def walk_region(
        self,
        context: Context,
        mode: Mode,
        statements: tuple[tuple[int, str], ...],
        uses: tuple[NameUse, ...] = (),
        *,
        collect: bool = False,
        span: tuple[int, int] | None = None,
    ) -> tuple[Statement, ...]:
        """Walk some statements of a region instance into flat statements.

        Parameters
        ----------
        context : Context
            The region instance.
        mode : Mode
            The program being built.
        statements : tuple[tuple[int, str], ...]
            The statements, each with its index in the region.
        uses : tuple[NameUse, ...]
            Further token readings (a template's own name).
        collect : bool
            Whether the walk is a program's emission of the statements, the
            one walk that keeps the region's tests, and in the run-time
            program the root's experiments. A walk that reads one
            declaration's type collects nothing, so each test is run once.
        span : tuple[int, int] | None
            Read only the names inside this byte span, the statements
            walked, so walking one declaration never reads, and so never
            evaluates, a module the rest of the region names.

        Returns
        -------
        tuple[Statement, ...]
            The walked statements, aliases expanded.
        """
        tree = self.tree(context.region)
        view = self.view(context, mode, span=span)
        if uses:
            view = view.with_(uses=(*view.uses, *uses))
        tree.set_view(view)
        walked = walk_statements(
            tree,
            self.names(context.region),
            statements,
            self._loaded(context.region.file).source.label,
        )
        if (
            collect
            and walked.tests
            and (context.identity == self.root or self.info(context.region) is not None)
        ):
            key = (mode, context.identity)
            self._declared_tests[key] = (
                *self._declared_tests.get(key, ()),
                *(self._expanded_test(test) for test in walked.tests),
            )
        # An experiment runs the run-time program, so it reads the names of
        # the root's run-time walk (the root linked with its fillings is
        # still the root), never the checking walk's skolems.
        if (
            collect
            and mode == "runtime"
            and walked.experiments
            and self._is_root(context.identity)
        ):
            self.experiments = (*self.experiments, *walked.experiments)
        statements = tuple(self.expand(statement) for statement in walked.statements)
        stated = self._stated.get(context.region.file)
        if stated is not None:
            source = stated[1]

            def placed(node: dx.Model) -> dx.Model | None:
                line = getattr(node, "line", 0)
                if not line:
                    return None
                place = source.place(line)
                return node.with_(line=place.line, col=place.col)

            statements = tuple(map_statement(item, placed) for item in statements)
        if not any(
            isinstance(statement, DeductionDecl | DeductionSignatureDecl)
            and statement.rules
            for statement in statements
        ):
            return statements
        views = self._deduction_views(context, mode)
        if not views:
            return statements
        return tuple(
            statement.with_(
                rules=tuple(rule.with_(readable=views) for rule in statement.rules)
            )
            if isinstance(statement, DeductionDecl | DeductionSignatureDecl)
            else statement
            for statement in statements
        )

    def _deduction_views(
        self, context: Context, mode: Mode
    ) -> tuple[DeductionView, ...]:
        """The views a rule written in a region instance may match through.

        A view is an operation of a module parameter's signature, in scope
        where the region is declared, from a type the signature leaves
        abstract to a family it does not: ``define view(a : Formula) :
        Shape[Formula]``. Only the signature's own declarations count, so
        the operations an argument module has beyond its signature never
        change which view a pattern reads through.

        Parameters
        ----------
        context : Context
            The region instance.
        mode : Mode
            The program being built.

        Returns
        -------
        tuple[DeductionView, ...]
            Each view of each parameter of the region and of the regions
            around it, named as the instance names it.
        """
        key = (context.identity, mode)
        found = self._views_cache.get(key)
        if found is not None:
            return found
        parameters: dict[ParameterModule, ModuleIdentity] = {
            generic: realized
            for generic, realized in context.substitution.items()
            if isinstance(generic, ParameterModule)
        }
        region: RegionRef | None = context.region
        identity: ModuleIdentity | None = next(
            (
                generic
                for generic, realized in context.substitution.items()
                if realized == context.identity
            ),
            context.identity,
        )
        while region is not None and identity is not None:
            info = self.info(region)
            if info is None:
                break
            for parameter in info.parameters:
                generic = ParameterModule(functor=identity, name=parameter.name)
                parameters.setdefault(
                    generic, context.substitution.get(generic, generic)
                )
            region = (
                RegionRef(file=region.file, vid=info.parent) if info.parent else None
            )
            identity = identity.parent if isinstance(identity, NestedModule) else None
        views: list[DeductionView] = []
        for generic, realized in parameters.items():
            signature = self.parameter_signature(generic)
            if signature.deduction is not None:
                continue
            # What the signature leaves abstract is read off its items at the
            # parameter itself, where no argument has given a type a meaning.
            stated = self.walk_items(signature, generic, "checking")
            abstract = {
                statement.name
                for statement in stated.values()
                if isinstance(statement, QiecFamilySpec)
                and statement.definition is None
            }
            names = [
                name
                for name, statement in stated.items()
                if isinstance(statement, QiecComputationSpec)
                and _is_view(statement, abstract)
            ]
            if not names:
                continue
            items = self.walk_items(signature, realized, mode)
            for name in names:
                statement = self.expand(items[name])
                assert isinstance(statement, QiecComputationSpec)
                views.append(
                    DeductionView(
                        type=statement.parameters[0].type_expr,
                        codomain=statement.result_type,
                        operation=statement.name,
                        member=name,
                    )
                )
        self._views_cache[key] = tuple(views)
        return self._views_cache[key]

    def walk_items(
        self, signature: SignatureValue, module: ModuleIdentity, mode: Mode
    ) -> dict[str, Statement]:
        """Walk a signature's items as a module's, by name.

        Each item is walked in the body of the signature that declares it
        (the signature itself, or one it includes), with that body's
        names read as the module's items.

        Parameters
        ----------
        signature : SignatureValue
            The signature.
        module : ModuleIdentity
            The module whose items the signature's names become.
        mode : Mode
            The program being built.

        Returns
        -------
        dict[str, Statement]
            Each item's walked declaration (constructors excluded); items
            declared by one statement share its walked form.
        """
        found: dict[str, Statement] = {}
        walked: dict[tuple[ModuleIdentity | None, str], Statement] = {}
        for item in signature.items:
            if item.form == "member":
                continue
            key = (item.origin, item.statement)
            statement = walked.get(key)
            if statement is None:
                origin = item.origin if item.origin is not None else signature.identity
                context = self.signature_context(origin, module)
                index = self.statements(context.region).index(item.statement)
                result = self.walk_region(context, mode, ((index, item.statement),))
                if not result:
                    raise TypeError(f"signature item {item.name!r} walked to nothing")
                statement = result[0]
                walked[key] = statement
            found[item.name] = statement
        return found

    def signature_context(
        self, origin: ModuleIdentity, module: ModuleIdentity
    ) -> Context:
        """A declared signature's body, instantiated so its items are a module's.

        Parameters
        ----------
        origin : ModuleIdentity
            The declared signature.
        module : ModuleIdentity
            The module whose items the body's names become.

        Returns
        -------
        Context
            The signature's region, with its generic identity mapped to
            ``module``.
        """
        declared = self.context(origin)
        substitution = dict(declared.substitution)
        substitution[self.generic(declared.region)] = module
        return Context(declared.region, module, substitution)

    def declaration(self, symbol: Symbol, mode: Mode) -> Statement | None:
        """The walked declaration of a module-level name.

        Parameters
        ----------
        symbol : Symbol
            The name and its declaring module.
        mode : Mode
            The program being built.

        Returns
        -------
        Statement | None
            The declaration as its instance has it, the skolem of an item
            of a parameter or a sealed module, or ``None`` for a constructor
            and for a sort of a model that a built-in type interprets.
        """
        module = symbol.module
        if isinstance(module, SealedModule):
            seal = self._seals[module]
            if not seal.opaque or mode == "runtime":
                return self.declaration(seal.realization[symbol.name], mode)
            return self.walk_items(seal.signature, module, mode).get(symbol.name)
        if isinstance(module, NestedModule):
            revealed = self.reveal(module, mode)
            if revealed != module:
                return self.declaration(symbol.with_(module=revealed), mode)
        if isinstance(module, ParameterModule | NestedModule):
            signature = self.known_signature(module)
            if signature is not None and signature.deduction is not None:
                if symbol.name not in (ITEM_SORT, *signature.deduction.sorts):
                    return None
                name = flat_name(module, symbol.name)
                return next(
                    statement
                    for statement in self._deduction_skolem(signature, module)
                    if isinstance(statement, QiecFamilyDecl) and statement.name == name
                )
            if signature is not None:
                return self.walk_items(signature, module, mode).get(symbol.name)
        if self._declared_as(module, frozenset({"deduction_decl"})) is not None:
            return None
        if isinstance(module, NestedModule) and (
            self._declared_as(module, frozenset({"model_decl"})) is not None
        ):
            interpreting = self._interpreting(symbol, module)
            return (
                None if interpreting is None else self.declaration(interpreting, mode)
            )
        context = self.context(module)
        vid = self.declaring_statement(context.region, symbol.name)
        if vid is None:
            return None
        statements = self.statements(context.region)
        index = next(
            position
            for position, item in enumerate(statements)
            if _unwrap(self.tree(context.region), item) == vid
        )
        consts = self.tree(context.region).consts(statements[index])
        walked = self.walk_region(
            context,
            mode,
            ((index, statements[index]),),
            span=(int(consts["start-byte"]), int(consts["end-byte"])),
        )
        return walked[0] if walked else None

    # -- programs -------------------------------------------------------------

    def is_module_language(self, region: RegionRef, vid: str) -> bool:
        """Whether a statement belongs to the module language.

        Parameters
        ----------
        region : RegionRef
            The region holding it.
        vid : str
            The statement.

        Returns
        -------
        bool
            Whether elaboration consumes it rather than walking it into the
            program: a module, signature, instance, or specification, or a
            computation with module parameters.
        """
        tree = self.tree(region)
        inner = _unwrap(tree, vid)
        kind = tree.kind(inner)
        if kind in MODULE_LANGUAGE_KINDS:
            return True
        if kind == "view_decl":
            context = self.context(self.generic(region))
            return self._view_signature(context, vid) is not None
        return kind == "computation_decl" and any(
            tree.kind(item) in _MODULE_PARAMETER_KINDS
            for item in tree.fields(inner, "parameters")
        )

    def emit(
        self,
        context: Context,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
        active: tuple[str, ...] | None = None,
    ) -> None:
        """Emit a region instance's declarations, and the instances it needs.

        Parameters
        ----------
        context : Context
            The region instance.
        mode : Mode
            The program being built.
        out : list[Statement]
            Receives the statements, each instance before its first use.
        emitted : set[ModuleIdentity]
            The instances already emitted into ``out``.
        active : tuple[str, ...] | None
            The notations active around the region (``open notation`` is
            lexically scoped: a body sees what is open where the module is
            declared, and its own opens end with it); those recorded at the
            region's declaration when omitted.

        Raises
        ------
        ModuleError
            If a module expression, a match, or a name fails.
        """
        if context.identity in emitted:
            return
        emitted.add(context.identity)
        if active is None:
            active = self._region_active.get(context.region, ())
        info = self.info(context.region)
        if info is not None and info.kind == "signature":
            return
        self.spelled.append(context)
        if info is not None and info.kind == "template":
            self._emit_template(context, mode, out, emitted, active)
            return
        tree = self.tree(context.region)
        chunk: list[tuple[int, str]] = []
        for index, vid in enumerate(self.statements(context.region)):
            if self.is_module_language(context.region, vid):
                active = self._flush(context, mode, tuple(chunk), out, emitted, active)
                chunk = []
                self._emit_nested(
                    context, _unwrap(tree, vid), mode, out, emitted, active
                )
            else:
                chunk.append((index, vid))
        active = self._flush(context, mode, tuple(chunk), out, emitted, active)
        key = (mode, context.identity)
        tests = self._declared_tests.get(key, ())
        if mode == "runtime":
            self._declared_tests[key] = tuple(
                scope_test(test, active) for test in tests
            )
        elif info is not None and info.parameters:
            out.extend(self._generic_variables(context.identity, tests))

    def _flush(
        self,
        context: Context,
        mode: Mode,
        chunk: tuple[tuple[int, str], ...],
        out: list[Statement],
        emitted: set[ModuleIdentity],
        active: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Walk and emit a run of ordinary statements of a region instance.

        Returns the notations active after the run.
        """
        if not chunk:
            return active
        is_root = context.identity == self.root
        for statement in self.walk_region(context, mode, chunk, collect=True):
            if isinstance(statement, MODULE_STATEMENT_TYPES):
                continue
            if isinstance(statement, ExportDecl) and not is_root:
                continue
            scoped, active = self._scope_notation(statement, context, active)
            if scoped is None:
                continue
            specialized = self.specialize(scoped, context, mode, out, emitted)
            self.check_markers(specialized, context)
            self._record_specialized(specialized, context, mode)
            if isinstance(specialized, QiecInterpretationDecl):
                interpreted = self._interpreted(specialized, context, mode)
                if interpreted is None:
                    continue
                specialized = interpreted
            out.append(specialized)
        return active

    def _interpreted(
        self, declaration: QiecInterpretationDecl, context: Context, mode: Mode
    ) -> QiecInterpretationDecl | None:
        """Read an interpretation whose deduction is a module.

        An interpretation over a functor's deduction parameter is checked
        at the parameter's bound, where its functor is. At an application
        it is the interpretation of the argument with the clauses whose
        rule, law or leaf the argument has, exactly as one written over
        the argument, and the checking program checks it with a refusal
        located at the application (`Witness`).

        Parameters
        ----------
        declaration : QiecInterpretationDecl
            The walked interpretation.
        context : Context
            The region instance it comes from.
        mode : Mode
            The program being built.

        Returns
        -------
        QiecInterpretationDecl or None
            The interpretation over its bound or its deduction, or None
            for one placed among the checking program's own statements.

        Raises
        ------
        ModuleError
            With code ``module-application`` if the module is no
            deduction, ``name-unknown`` if the parameter's bound states no
            certificates, or ``signature-mismatch`` if the argument has a
            rule, law or leaf without a clause.
        """
        module = self._marked.get(declaration.deduction)
        if module is None:
            return declaration
        location = self.location(
            context.region,
            declaration.line - self.offsets.get(context.region.file, 0),
            declaration.col,
        )
        application = self._application(context.identity)
        if isinstance(module, ParameterModule):
            signature = self.parameter_signature(module)
            core = signature.identity
            if signature.deduction is not None and isinstance(core, NestedModule):
                bound = self._bound(module, signature, location)
                read = declaration.with_(deduction=bound.name)
                if application is None:
                    self._cover(declaration, module, core)
                    self.bound_folds.append(declaration.name)
                    return read
                self._require_clauses(
                    declaration, module, self._slots_of(core), application
                )
                self.bound_folds.append(declaration.name)
                return self._witness_interpretation(read, module, application)
        elif isinstance(module, NestedModule) and (
            self._declared_as(module, frozenset({"deduction_decl"})) is not None
        ):
            slots = self._slots_of(module)
            if application is None:
                raise TypeError("only an application passes a deduction as a module")
            self._require_clauses(declaration, module, slots, application)
            held = frozenset(slots.slots())
            read = declaration.with_(
                deduction=self.flat(module.parent, module.name),
                clauses=tuple(
                    clause
                    for clause in declaration.clauses
                    if (clause.constructor_kind, clause.constructor) in held
                ),
            )
            if mode == "runtime":
                return read
            return self._witness_interpretation(read, module, application)
        raise module_error(
            "module-application",
            f"interpretation {local_segment(declaration.name)!r} folds the proofs of "
            "a deduction, "
            f"and {self.written_module_at(module, location)} is a module; it names a "
            "deduction or a "
            "parameter `K : Deduction extends S`",
            location,
        )

    def _application(self, identity: ModuleIdentity) -> AppliedModule | None:
        """The innermost functor application a region instance lies in.

        Parameters
        ----------
        identity : ModuleIdentity
            The instance.

        Returns
        -------
        AppliedModule or None
            The application, or None for code no application instantiates.
        """
        current = identity
        while isinstance(current, NestedModule):
            current = current.parent
        return current if isinstance(current, AppliedModule) else None

    def _slots_of(self, identity: NestedModule) -> SlotNames:
        """The clause slots of a deduction or a deduction signature.

        Parameters
        ----------
        identity : NestedModule
            Its identity.

        Returns
        -------
        SlotNames
            The slots an interpretation of its certificates fills.

        Raises
        ------
        ModuleError
            With code ``signature-item``, at its declaration, if its rules
            have no presentation.
        """
        found = self._slot_names.get(identity)
        if found is None:
            try:
                found = certificate_slots(self._composed(identity))
            except DeductionPresentationError as error:
                declared = self._declared_as(identity, _DEDUCTION_STATEMENTS)
                assert declared is not None
                context, vid = declared
                raise module_error(
                    "signature-item",
                    str(error),
                    self.vertex_location(context.region, vid),
                ) from error
            self._slot_names[identity] = found
        return found

    def _bound(
        self,
        parameter: ParameterModule,
        signature: SignatureValue,
        location: SourceLocation,
    ) -> DeductionBound:
        """The bound of a deduction parameter an interpretation is over.

        Parameters
        ----------
        parameter : ParameterModule
            The parameter.
        signature : SignatureValue
            Its signature, ``Deduction extends S``.
        location : SourceLocation
            The interpretation.

        Returns
        -------
        DeductionBound
            The bound, recorded in `bounds`.

        Raises
        ------
        ModuleError
            With code ``name-unknown``, if the bound states no
            certificates, with the reason.
        """
        for item in signature.withheld:
            if item.name == CERTIFICATE:
                raise module_error(
                    "name-unknown",
                    f"module {self.written_module_at(parameter, location)} exports "
                    f"no {CERTIFICATE!r}, which the interpretation folds: {item.reason}",
                    location,
                )
        core, weights = signature.identity, signature.weights
        # A bound that fixes no semiring states no certificates.
        assert isinstance(core, NestedModule) and weights is not None
        self._slots_of(core)
        name = module_display(parameter)
        return self.bounds.setdefault(
            name,
            DeductionBound(
                name=name,
                declaration=self._composed(core),
                algebra=weights.algebra,
                carrier_name=weights.carrier_name,
            ),
        )

    def _cover(
        self,
        declaration: QiecInterpretationDecl,
        parameter: ParameterModule,
        core: NestedModule,
    ) -> None:
        """Record what an interpretation covers beyond its parameter's bound.

        Parameters
        ----------
        declaration : QiecInterpretationDecl
            The interpretation.
        parameter : ParameterModule
            Its parameter.
        core : NestedModule
            The parameter's signature.
        """
        functor = parameter.functor
        if not isinstance(functor, NestedModule):
            return
        listed = frozenset(self._slots_of(core).slots())
        beyond = [
            f"{clause.constructor_kind} {clause.constructor}"
            for clause in declaration.clauses
            if (clause.constructor_kind, clause.constructor) not in listed
        ]
        if beyond:
            key = (functor.parent, functor.name)
            line = (
                f"interprets {', '.join(beyond)} of {parameter.name} beyond "
                f"{core.name}, in {local_segment(declaration.name)}"
            )
            if line not in self._covered.get(key, ()):
                self._covered[key] = (*self._covered.get(key, ()), line)

    def _require_clauses(
        self,
        declaration: QiecInterpretationDecl,
        argument: ModuleIdentity,
        slots: SlotNames,
        application: AppliedModule,
    ) -> None:
        """Check that an interpretation has a clause for each slot of an argument.

        Parameters
        ----------
        declaration : QiecInterpretationDecl
            The interpretation.
        argument : ModuleIdentity
            The deduction its functor is applied to, or another functor's
            parameter.
        slots : SlotNames
            The argument's slots, those of its bound for a parameter.
        application : AppliedModule
            The application.

        Raises
        ------
        ModuleError
            With code ``signature-mismatch``, at the application, naming
            the slots without a clause and the clauses that name no slot.
        """
        given = tuple(
            (clause.constructor_kind, clause.constructor)
            for clause in declaration.clauses
        )
        held = slots.slots()
        laws = {("rule", law.local): law.name for law in slots.laws}
        missing = [
            f"the structural law {laws[slot]!r} (`rule {slot[1]} = ...`)"
            if slot in laws
            else f"{slot[0]} {slot[1]!r}"
            for slot in held
            if slot not in given
        ]
        if not missing:
            return
        unread = [
            f"{kind} {name!r}" for kind, name in given if (kind, name) not in held
        ]
        shown = self.written_module_at(argument, self._sites[application])
        raise module_error(
            "signature-mismatch",
            f"{self._interpretation_at(declaration, argument, application)}: no clause "
            f"interprets {', '.join(missing)} of {shown}"
            + (
                f"; its clauses for {', '.join(unread)} name no rule, law or leaf "
                f"of {shown}"
                if unread
                else ""
            ),
            self._sites[application],
        )

    def _interpretation_at(
        self,
        declaration: QiecInterpretationDecl,
        argument: ModuleIdentity,
        application: AppliedModule,
    ) -> str:
        """How a diagnostic names an interpretation at an application.

        Parameters
        ----------
        declaration : QiecInterpretationDecl
            The interpretation.
        argument : ModuleIdentity
            The deduction it is over.
        application : AppliedModule
            The application.

        Returns
        -------
        str
            ``F(D): interpretation 'n' over D``.
        """
        site = self._sites[application]
        return (
            f"{self.written_module_at(application, site)}: interpretation "
            f"{local_segment(declaration.name)!r} over "
            f"{self.written_module_at(argument, site)}"
        )

    def _witness_interpretation(
        self,
        declaration: QiecInterpretationDecl,
        argument: ModuleIdentity,
        application: AppliedModule,
    ) -> None:
        """Place an interpretation at an argument in the checking program.

        A functor's body is walked more than once, to read what its
        application allocates and to emit it, and its interpretations are
        placed once.

        Parameters
        ----------
        declaration : QiecInterpretationDecl
            The interpretation over the argument.
        argument : ModuleIdentity
            The argument.
        application : AppliedModule
            The application.
        """
        if declaration.name in self._interpreted_instances:
            return
        self._interpreted_instances.add(declaration.name)
        self.interpretations.append(
            Witness(
                declaration,
                self._interpretation_at(declaration, argument, application),
                self._sites[application],
            )
        )

    def _record_specialized(
        self, statement: Statement, context: Context, mode: Mode
    ) -> None:
        """Record a concrete instance whose generic case analysis is checked.

        Generic code (a functor's body, a computation with module
        parameters) is checked once, in the checking program, at its
        parameters' signatures; a case analysis there is judged against
        the bound, which may admit constructors no instance has yet. Its
        concrete instances in either program are not judged again for coverage or
        redundancy (`quivers.dsl.ast_nodes.Module.specialized`); its
        ``where`` definitions are lowered with it.

        Parameters
        ----------
        statement : Statement
            A statement emitted into the program.
        context : Context
            The region instance it comes from.
        mode : Mode
            The program being built.
        """
        if not isinstance(statement, QiecComputationDecl) or not self.is_generic(
            self.generic(context.region)
        ):
            return
        if mode == "runtime":
            self.specialized.append(statement.name)
        elif not self.is_generic(context.identity):
            # An ordinary definition can call the template in the checking
            # program too. Its concrete copy has the same case analysis as
            # the generic declaration checked alongside it.
            self.checking_specialized.append(statement.name)

    def _notation_resolvers(self, context: Context) -> tuple[ModuleNotations, ...]:
        """Who resolves notation references in a region: it, then its file."""
        interfaces = {
            identity: self.graph.checked[identity].interface
            for identity in self.graph.order
        }
        region = self.checked(context.region).with_(module_identity=context.identity)
        resolvers = [ModuleNotations(region, interfaces, self.root)]
        if context.region.vid:
            resolvers.append(
                ModuleNotations(
                    self.graph.checked[context.region.file], interfaces, self.root
                )
            )
        return tuple(resolvers)

    def _scope_notation(
        self, statement: Statement, context: Context, active: tuple[str, ...]
    ) -> tuple[Statement | None, tuple[str, ...]]:
        """Scope one statement's notation: opens, relations, quotations.

        Returns the scoped statement (``None`` for an ``open notation`` that
        only a region other than the root file's own scope holds) and the
        notations active after it.
        """
        if isinstance(statement, OpenNotationDecl):
            found: tuple[str, ...] | None = None
            errors: list[QiecDiagnosticError] = []
            for resolver in self._notation_resolvers(context):
                try:
                    found = resolver.resolve(
                        statement.target, statement.line, statement.col
                    )
                    break
                except QiecDiagnosticError as error:
                    errors.append(error)
            if found is None:
                raise errors[0]
            active = (*active, *(name for name in found if name not in active))
            if context.identity != self.root:
                return None, active
            return statement.with_(notations=found), active
        if isinstance(statement, NotationDecl):
            resolver = self._notation_resolvers(context)[0]
            return (
                statement.with_(
                    relations=tuple(
                        resolver.relation(statement, relation)
                        for relation in statement.relations
                    )
                ),
                active,
            )
        return scope_statement(statement, active), active

    def _check_signature_view(self, context: Context, vid: str) -> None:
        """Check a view into a signature where it is declared.

        Parameters
        ----------
        context : Context
            The region instance that declares it.
        vid : str
            The view.

        Raises
        ------
        ModuleError
            With code ``signature-item``, if the signature is declared in
            another module, or the view is not a morphism of the theory
            into the signature.
        """
        symbol = self._view_signature(context, vid)
        if symbol is None:
            raise TypeError("the view maps into no signature")
        identity = NestedModule(parent=symbol.module, name=symbol.name)
        if symbol.module != context.identity:
            location = self.vertex_location(context.region, vid)
            raise module_error(
                "signature-item",
                f"the view states laws of {self.written_module_at(identity, location)}, "
                "a signature of another module; every use of a signature reads the "
                "same laws, so a view into it is declared beside it, or into a "
                "signature of this module that includes it",
                location,
            )
        self.signature(identity)

    def _emit_nested(
        self,
        context: Context,
        vid: str,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
        active: tuple[str, ...] = (),
    ) -> None:
        """Emit what one module-language statement of a region contributes."""
        tree = self.tree(context.region)
        kind = tree.kind(vid)
        location = self.vertex_location(context.region, vid)
        if kind == "implicit_decl":
            inner = tree.field(vid, "declaration")
            if inner is None:
                raise module_error(
                    "module-application", "empty implicit module", location
                )
            vid, kind = inner, tree.kind(inner)
        if kind == "view_decl":
            self._check_signature_view(context, vid)
            return
        name_vid = tree.field(vid, "name")
        name = _raw(tree, name_vid) if name_vid is not None else ""
        info = self.info(context.region)
        in_signature = info is not None and info.kind == "signature"
        if kind in _SPECIFICATION_WHATS and not in_signature:
            if kind == "family_spec" and tree.field(vid, "definition") is not None:
                return
            raise module_error(
                "signature-item",
                f"{name!r} is {_SPECIFICATION_WHATS[kind]}, which specifies an item "
                "abstractly; specifications belong in a `signature`",
                location,
            )
        identity = NestedModule(parent=context.identity, name=name)
        declared = self.child(context.region, name)
        if declared is not None:
            self._region_active.setdefault(declared, active)
        if kind == "signature_decl":
            if mode == "checking":
                self.signature(identity)
            return
        if kind == "computation_decl":
            if mode == "checking":
                template = self.info(self.context(identity).region)
                for parameter in template.parameters if template is not None else ():
                    self.parameter_signature(
                        ParameterModule(functor=identity, name=parameter.name)
                    )
                self.emit(self.context(identity), mode, out, emitted, active)
            return
        if kind != "module_decl":
            return
        region = self.child(context.region, name)
        region_info = self.info(region) if region is not None else None
        if region_info is not None and region_info.parameters:
            if mode == "checking":
                for parameter in region_info.parameters:
                    self.parameter_signature(
                        ParameterModule(functor=identity, name=parameter.name)
                    )
                self.emit(self.context(identity), mode, out, emitted, active)
                self.value(identity)
            return
        value = self.value(identity)
        if mode == "runtime":
            self._declared_modules.setdefault(context.identity, []).append(
                _DeclaredModule(name=name, module=value.identity, location=location)
            )
        if tree.field(vid, "definition") is None:
            self.emit(self.context(identity), mode, out, emitted, active)
        self.emit_value(value.identity, mode, out, emitted)

    def emit_value(
        self,
        identity: ModuleIdentity,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
    ) -> None:
        """Emit the declarations an evaluated module consists of.

        Parameters
        ----------
        identity : ModuleIdentity
            The module.
        mode : Mode
            The program being built.
        out : list[Statement]
            Receives the statements.
        emitted : set[ModuleIdentity]
            The instances already emitted.
        """
        if isinstance(identity, AppliedModule):
            for argument in identity.arguments:
                self.emit_value(argument.module, mode, out, emitted)
            self.emit(self.context(identity), mode, out, emitted)
        elif isinstance(identity, SealedModule):
            seal = self._seals.get(identity)
            if seal is None:
                return
            inner = seal.module
            if isinstance(inner.identity, NestedModule) and inner.form == "structure":
                # A body sealed where it is declared evaluates to the sealed
                # module, so its own identity leads back here.
                self.emit(self.context(inner.identity), mode, out, emitted)
            else:
                self.emit_value(inner.identity, mode, out, emitted)
        elif isinstance(identity, NestedModule):
            value = self.value(identity)
            if value.identity != identity:
                self.emit_value(value.identity, mode, out, emitted)
            elif value.form == "structure":
                self.emit(self.context(identity), mode, out, emitted)

    def _expanded_test(self, test: TestDecl) -> TestDecl:
        """A test with every alias replaced by the type it stands for.

        Parameters
        ----------
        test : TestDecl
            A walked test.

        Returns
        -------
        TestDecl
            The test, its aliases expanded.
        """
        expanded = _map_node(test, self._expand_node)
        if not isinstance(expanded, TestDecl):
            raise TypeError(f"a test was rewritten to {type(expanded).__name__}")
        return expanded

    def _generic_variables(
        self, functor: ModuleIdentity, tests: tuple[TestDecl, ...]
    ) -> tuple[QiecComputationDecl, ...]:
        """Computations whose parameters are a functor's properties' variables.

        The checking program checks them with the functor's body, so a
        variable's type is checked once, against the parameters' signatures.

        Parameters
        ----------
        functor : ModuleIdentity
            The functor.
        tests : tuple[TestDecl, ...]
            The tests its body declares.

        Returns
        -------
        tuple[QiecComputationDecl, ...]
            One computation per property.
        """
        return tuple(
            QiecComputationDecl(
                name=flat_name(functor, f"__variables_{index}"),
                parameters=tuple(
                    QiecValueParameter(
                        name=binder.name,
                        type_expr=binder.type,
                        line=binder.line,
                        col=binder.col,
                    )
                    for binder in test.binders
                ),
                result_type=QiecTypeName(name="Unit"),
                effects=QiecEffectRow(),
                body=QiecReturnComputation(value=LetExprUnit()),
                line=test.line,
                col=test.col,
            )
            for index, test in enumerate(tests)
            if test.binders
        )

    def _root_tests(
        self, out: list[Statement], emitted: set[ModuleIdentity]
    ) -> tuple[TestDecl, ...]:
        """The tests of the root file: its own, and its applications'.

        A test in a functor's body runs once for each application the root
        declares, at its top level or inside a module it declares or
        applies. An application is the functor and its arguments, so a
        second name of one runs nothing again.

        Parameters
        ----------
        out : list[Statement]
            The root's run-time statements; receives the instances of the
            computations with module parameters the tests call.
        emitted : set[ModuleIdentity]
            The instances already emitted.

        Returns
        -------
        tuple[TestDecl, ...]
            The tests, each of an application's named by it, as in
            ``EqualLaws: reflexivity``, and carrying where it is applied.
        """

        def declared(module: ModuleIdentity) -> tuple[TestDecl, ...]:
            context = self.context(module)
            return tuple(
                self.specialize_test(test, context, "runtime", out, emitted)
                for test in self._declared_tests.get(("runtime", module), ())
            )

        tests = list(declared(self.root))
        seen: set[ModuleIdentity] = {self.root}

        def visit(
            module: ModuleIdentity, path: str, outer: SourceLocation | None
        ) -> None:
            for item in self._declared_modules.get(module, ()):
                target = self._implementation(item.module)
                if target in seen:
                    continue
                seen.add(target)
                name = f"{path}.{item.name}" if path else item.name
                location = outer or item.location
                applied = isinstance(target, AppliedModule)
                if applied:
                    region = self.context(target).region
                    file = self._loaded(region.file).source.label
                    tests.extend(
                        self._located_test(test).with_(
                            name=f"{name}: {test.name}",
                            instance=TestInstance(
                                application=name,
                                file=file,
                                line=location.line,
                                col=location.column,
                                flat_line=test.line,
                            ),
                        )
                        for test in declared(target)
                    )
                visit(target, name, location if applied else outer)

        visit(self.root, "", None)
        return tuple(tests)

    def _located_test(self, test: TestDecl) -> TestDecl:
        """A test with each line counted in the file that declares it.

        Parameters
        ----------
        test : TestDecl
            A test, its lines counted through the whole program.

        Returns
        -------
        TestDecl
            The test, each of its nodes at the line its file has it.
        """

        def located(node: dx.Model) -> dx.Model | None:
            line = getattr(node, "line", 0)
            if not line:
                return None
            return node.with_(line=self._flat_location(line, 0).line)

        moved = _map_node(test, located)
        if not isinstance(moved, TestDecl):
            raise TypeError(f"a test was rewritten to {type(moved).__name__}")
        return moved

    def _implementation(self, module: ModuleIdentity) -> ModuleIdentity:
        """The module whose body a module's declarations come from.

        Parameters
        ----------
        module : ModuleIdentity
            An evaluated module's identity, possibly a sealing's.

        Returns
        -------
        ModuleIdentity
            The application or structure behind it.
        """
        while (seal := self._seals.get(module)) is not None:
            module = seal.module.identity
        return module

    def _emit_template(
        self,
        context: Context,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
        active: tuple[str, ...],
    ) -> None:
        """Emit one specialization of a computation with module parameters."""
        info = self.info(context.region)
        if info is None:
            raise TypeError("a template instance needs its region")
        tree = self.tree(context.region)
        name_vid = tree.field(info.vid, "name")
        if name_vid is None:
            raise TypeError("a template has a name")
        consts = tree.consts(name_vid)
        uses = (
            NameUse(
                start=int(consts["start-byte"]),
                end=int(consts["end-byte"]),
                reference=flat_name(context.identity, info.name),
            ),
        )
        solution = (
            self.binder_solution(context.identity)
            if isinstance(context.identity, AppliedModule)
            else self.binder_skolems(context.identity)
        )
        for statement in self.walk_region(context, mode, ((0, info.vid),), uses):
            if isinstance(statement, QiecComputationDecl):
                statement = statement.with_(module_parameters=())
                if solution:
                    statement = _solve_binders(statement, solution)
            scoped, _ = self._scope_notation(statement, context, active)
            if scoped is None:
                continue
            specialized = self.specialize(scoped, context, mode, out, emitted)
            self.check_markers(specialized, context)
            self._record_specialized(specialized, context, mode)
            out.append(specialized)

    def specialize(
        self,
        statement: Statement,
        context: Context,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
    ) -> Statement:
        """Specialize every call of a computation with module parameters.

        Each call passes modules for the explicit module parameters and
        leaves the implicit ones to instance resolution; it becomes a call
        of the computation's instance at those modules, which is emitted
        into ``out`` before the statement.

        Parameters
        ----------
        statement : Statement
            A walked statement.
        context : Context
            The region instance it comes from.
        mode : Mode
            The program being built.
        out : list[Statement]
            Receives the instances.
        emitted : set[ModuleIdentity]
            The instances already emitted.

        Returns
        -------
        Statement
            The statement, every such call rewritten.

        Raises
        ------
        ModuleError
            If a module argument is missing or is not a module, an argument
            does not match its parameter's signature, an implicit argument
            does not resolve, or specialization would not terminate.
        """
        rewritten = self._specialized(statement, statement, context, mode, out, emitted)
        if not isinstance(rewritten, Statement):
            raise TypeError(f"a statement was rewritten to {type(rewritten).__name__}")
        return rewritten

    def specialize_test(
        self,
        test: TestDecl,
        context: Context,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
    ) -> TestDecl:
        """Specialize every call of a computation with module parameters in a test.

        A test calls a generic computation as a declaration does, passing
        modules for its module parameters; each call becomes a call of the
        computation's instance at those modules, emitted into ``out``.

        Parameters
        ----------
        test : TestDecl
            A collected test.
        context : Context
            The region instance that declares it.
        mode : Mode
            The program being built.
        out : list[Statement]
            Receives the instances.
        emitted : set[ModuleIdentity]
            The instances already emitted.

        Returns
        -------
        TestDecl
            The test, every such call rewritten.

        Raises
        ------
        ModuleError
            As `specialize` does.
        """
        rewritten = self._specialized(test, test, context, mode, out, emitted)
        if not isinstance(rewritten, TestDecl):
            raise TypeError(f"a test was rewritten to {type(rewritten).__name__}")
        return rewritten

    def _specialized(
        self,
        node: dx.Model,
        enclosing: Statement | TestDecl,
        context: Context,
        mode: Mode,
        out: list[Statement],
        emitted: set[ModuleIdentity],
    ) -> dx.Model:
        """Rewrite the template calls of one declaration and emit their instances.

        Parameters
        ----------
        node : dx.Model
            The declaration, a statement or a test.
        enclosing : Statement | TestDecl
            The same declaration, whose parameters and bindings type the
            calls' arguments.
        context : Context
            The region instance it comes from.
        mode : Mode
            The program being built.
        out : list[Statement]
            Receives the instances.
        emitted : set[ModuleIdentity]
            The instances already emitted.

        Returns
        -------
        dx.Model
            The declaration, every template call rewritten.

        Raises
        ------
        ModuleError
            If a call's module arguments do not fit the computation's
            parameters, or specialization would not terminate.
        """
        pending: list[AppliedModule] = []

        def rewrite(node: dx.Model) -> dx.Model | None:
            if isinstance(node, QiecCallComputation):
                template = self._templates.get(node.callee)
                if template is None:
                    return None
                instance, values, statics = self.template_call(
                    template,
                    node.arguments,
                    node.static_arguments,
                    node.line,
                    node.col,
                    context,
                    enclosing,
                )
                pending.append(instance)
                return node.with_(
                    callee=flat_name(instance, template_name(template)),
                    arguments=values,
                    static_arguments=statics,
                )
            if isinstance(node, QiecConstructorValue):
                # ``f[n](S, x)`` written as a value, as a function value's
                # body is: the head is the computation, not a constructor.
                template = self._templates.get(node.constructor)
                if template is None:
                    return None
                instance, values, statics = self.template_call(
                    template,
                    node.fields,
                    node.static_arguments,
                    node.line,
                    node.col,
                    context,
                    enclosing,
                )
                pending.append(instance)
                return node.with_(
                    constructor=flat_name(instance, template_name(template)),
                    static_arguments=statics,
                    fields=values,
                )
            if isinstance(node, LetExprCall):
                template = self._templates.get(node.func)
                if template is None:
                    return None
                instance, values, _ = self.template_call(
                    template, node.args, (), node.line, node.col, context, enclosing
                )
                pending.append(instance)
                return node.with_(
                    func=flat_name(instance, template_name(template)),
                    args=values,
                    arg_names=(),
                )
            return None

        rewritten = _map_node(node, rewrite)
        for instance in pending:
            self._check_growth(instance)
            self._template_stack.append(instance)
            try:
                for argument in instance.arguments:
                    self.emit_value(argument.module, mode, out, emitted)
                self.emit(self.context(instance), mode, out, emitted)
            finally:
                self._template_stack.pop()
        return rewritten

    def _check_growth(self, instance: AppliedModule) -> None:
        """Refuse a specialization that would recurse at ever larger modules."""
        for earlier in self._template_stack:
            if earlier.functor == instance.functor and _identity_size(
                instance
            ) > _identity_size(earlier):
                recursion = self._identity_location(instance.functor)
                chain = [
                    self.written_module_at(item, recursion)
                    for item in (*self._template_stack, instance)
                    if item.functor == instance.functor
                ]
                raise module_error(
                    "module-recursion",
                    "computation "
                    f"{self.written_module_at(instance.functor, recursion)} calls "
                    "itself at ever larger module arguments ("
                    + " -> ".join(chain)
                    + "), so specializing it would not terminate",
                    recursion,
                )

    def check_markers(self, statement: Statement, context: Context) -> None:
        """Refuse a module named where a value is expected.

        Parameters
        ----------
        statement : Statement
            A specialized statement.
        context : Context
            The region instance it comes from.

        Raises
        ------
        ModuleError
            If a token naming a whole module survived specialization, that
            is, a module was used other than as a module argument.
        """
        stack: list[dx.Model] = [statement]
        while stack:
            node = stack.pop()
            if isinstance(node, LetExprVar):
                module = self._marked.get(node.name)
                if module is not None:
                    location = self.location(
                        context.region,
                        node.line - self.offsets.get(context.region.file, 0),
                        node.col,
                    )
                    raise module_error(
                        "module-application",
                        f"{self.written_module_at(module, location)} is a module, which only a module "
                        "parameter of a computation takes",
                        location,
                    )
            stack.extend(ast_children(node))

    def template_call(
        self,
        template: ModuleIdentity,
        arguments: tuple[LetExprNode, ...],
        static_arguments: tuple[QiecStaticArgument, ...],
        line: int,
        column: int,
        context: Context,
        enclosing: Statement | TestDecl,
    ) -> tuple[AppliedModule, tuple[LetExprNode, ...], tuple[QiecStaticArgument, ...]]:
        """The instance one call of a computation with module parameters needs.

        Parameters
        ----------
        template : ModuleIdentity
            The computation.
        arguments : tuple[LetExprNode, ...]
            The call's arguments, module arguments included.
        static_arguments : tuple[QiecStaticArgument, ...]
            The call's static arguments.
        line, column : int
            The call's location in the flat program.
        context : Context
            The region instance the call is written in.
        enclosing : Statement | TestDecl
            The declaration the call is written in, whose parameters and
            bindings type the call's arguments when its static arguments
            are left to inference.

        Returns
        -------
        tuple[AppliedModule, tuple[LetExprNode, ...], tuple[QiecStaticArgument, ...]]
            The instance, the call's value arguments, and its static
            arguments for the binders the module arguments leave open.

        Raises
        ------
        ModuleError
            If the arguments do not fit the parameters, a module argument
            does not match its signature, or an implicit one does not
            resolve.
        """
        location = self.location(
            context.region, line - self.offsets.get(context.region.file, 0), column
        )
        template_context = self.context(template)
        info = self.info(template_context.region)
        if info is None:
            raise TypeError("a template has a region")
        tree = self.tree(template_context.region)
        declared = {item.name: item for item in info.parameters}
        values: list[LetExprNode] = []
        modules: list[ModuleArgument] = []
        remaining = list(arguments)
        display = module_display(template)
        nodes = tree.fields(info.vid, "parameters")
        implicit_names: list[str] = []
        explicit: dict[str, LetExprNode] = {}
        written: dict[str, SourceLocation] = {}
        value_arguments: dict[str, LetExprNode] = {}
        for node in nodes:
            kind = tree.kind(node)
            name = _raw(tree, tree.field(node, "name") or node)
            if kind == "qiec_implicit_module_parameter":
                implicit_names.append(name)
                continue
            if not remaining:
                raise module_error(
                    "module-application",
                    f"{display} takes more arguments than the call gives",
                    location,
                )
            argument = remaining.pop(0)
            if kind == "qiec_module_parameter":
                explicit[name] = argument
            else:
                values.append(argument)
                value_arguments[name] = argument
        statics_for_goals = static_arguments
        if implicit_names and not static_arguments:
            statics_for_goals = self._infer_statics(
                template_context, value_arguments, enclosing, implicit_names, location
            )
        for node in nodes:
            kind = tree.kind(node)
            name = _raw(tree, tree.field(node, "name") or node)
            if kind == "qiec_implicit_module_parameter":
                modules.append(
                    ModuleArgument(
                        parameter=name,
                        module=self.resolve_implicit(
                            template, name, statics_for_goals, context, location
                        ),
                    )
                )
            elif kind == "qiec_module_parameter":
                parameter = declared[name]
                argument = explicit[name]
                module = self._module_argument(argument, context)
                if isinstance(argument, (LetExprCall, QiecConstructorValue)):
                    # An application is matched where it is written.
                    written[parameter.name] = self.location(
                        context.region,
                        argument.line - self.offsets.get(context.region.file, 0),
                        argument.col,
                    )
                if module is None:
                    raise module_error(
                        "module-application",
                        f"the argument for module parameter {parameter.name} of "
                        f"{display} is not a module",
                        location,
                    )
                modules.append(ModuleArgument(parameter=parameter.name, module=module))
        if remaining:
            raise module_error(
                "module-application",
                f"{display} takes fewer arguments than the call gives",
                location,
            )
        instance = AppliedModule(functor=template, arguments=tuple(modules))
        instance_context = self.context(instance)
        binders = self._static_substitution(template_context, statics_for_goals)
        for item in modules:
            parameter = declared[item.parameter]
            signature = self.signature_expr(parameter.signature, instance_context)
            self.match(
                self.value(item.module),
                signature,
                written.get(parameter.name, location),
                parameter=parameter.name,
                binders=binders,
                requirer=ParameterModule(functor=template, name=parameter.name),
            )
        solution = self.binder_solution(instance)
        statics = static_arguments
        if solution and static_arguments:
            names = self._binder_order(template_context)
            kept: list[QiecStaticArgument] = []
            for name, argument in zip(names, static_arguments, strict=False):
                solved = solution.get(name)
                if solved is None:
                    kept.append(argument)
                    continue
                if isinstance(argument, QiecTypeExpr) and comparable(
                    argument
                ) != comparable(solved):
                    raise module_error(
                        "signature-mismatch",
                        f"static argument {name} of {display} is "
                        f"{_display_type(argument, self.written_at(location))}, and "
                        "the module arguments make it "
                        f"{_display_type(solved, self.written_at(location))}",
                        location,
                    )
            statics = tuple(kept)
        return instance, tuple(values), statics

    def _module_argument(
        self, argument: LetExprNode, context: Context
    ) -> ModuleIdentity | None:
        """The module a call's argument names, or ``None`` for a value.

        A module argument is a module expression: a name of a module or a
        deduction, or a functor applied to module arguments, such as
        ``F(A)`` or ``F(G(A))``. An application is applied as ``module M =
        F(A)`` would be where the call is written, so a module parameter of
        the enclosing computation may be its argument, an applicative
        functor's application at the same arguments is one module wherever
        it is written, and a generative functor's is a module of its own at
        each place it is written.

        Parameters
        ----------
        argument : LetExprNode
            The argument as the call writes it.
        context : Context
            The region instance the call is written in.

        Returns
        -------
        ModuleIdentity | None
            The module, or ``None`` when the argument is no module
            expression.

        Raises
        ------
        ModuleError
            If an applied module is not a functor, the arity is wrong, an
            argument of the application is not a module, or it does not
            match its parameter's signature.
        """
        if isinstance(argument, LetExprVar):
            module = self._marked.get(argument.name)
            if module is not None:
                return module
            named = self._named.get(argument.name)
            if named is not None and not {"deduction", "model"}.isdisjoint(named.kinds):
                return NestedModule(parent=named.module, name=named.name)
            return None
        if isinstance(argument, LetExprCall):
            head, operands = argument.func, argument.args
        elif isinstance(argument, QiecConstructorValue):
            head, operands = argument.constructor, argument.fields
        else:
            return None
        functor = self._marked.get(head)
        if functor is None:
            return None
        location = self.location(
            context.region,
            argument.line - self.offsets.get(context.region.file, 0),
            argument.col,
        )
        modules: list[ModuleValue] = []
        for index, operand in enumerate(operands):
            module = self._module_argument(operand, context)
            if module is None:
                raise module_error(
                    "module-application",
                    f"argument {index + 1} of the application of "
                    f"{self.written_module_at(functor, location)} is not a module",
                    location,
                )
            modules.append(self.value(module))
        stamp = (
            f"{module_display(context.identity)}{SITE_SEPARATOR}"
            f"{location.line}:{location.column}"
        )
        return self.apply(self.value(functor), tuple(modules), stamp, location).identity

    def _is_template(self, identity: ModuleIdentity) -> bool:
        """Whether an identity names a computation with module parameters."""
        try:
            info = self.info(self.context(identity).region)
        except TypeError, ModuleError:
            return False
        return info is not None and info.kind == "template"

    def _infer_statics(
        self,
        template_context: Context,
        arguments: Mapping[str, LetExprNode],
        enclosing: Statement | TestDecl,
        implicit: list[str],
        location: SourceLocation,
    ) -> tuple[QiecStaticArgument, ...]:
        """Infer a template call's static arguments from its value arguments.

        Each value parameter's declared type is unified, first order, with
        the type of the argument passed for it, the binders of the
        template's telescope being the unknowns. An argument's type is
        read from what the call site states: a literal, an annotation, a
        parameter or a typed binding of the enclosing declaration, a
        constructor, or a call of a computation.

        Parameters
        ----------
        template_context : Context
            The template.
        arguments : Mapping[str, LetExprNode]
            Its value arguments by parameter name.
        enclosing : Statement | TestDecl
            The declaration the call is written in.
        implicit : list[str]
            The implicit module parameters whose constraints need the
            binders.
        location : SourceLocation
            The call's location.

        Returns
        -------
        tuple[QiecStaticArgument, ...]
            A static argument per binder, or none when the template has no
            binders.

        Raises
        ------
        ModuleError
            With code ``implicit-missing`` naming a binder that the
            arguments leave undetermined.
        """
        names = self._binder_order(template_context)
        if not names:
            return ()
        info = self.info(template_context.region)
        if info is None:
            return ()
        tree = self.tree(template_context.region)
        tree.set_view(self.view(template_context, "checking"))
        declaration = walk_statements(
            tree,
            self.names(template_context.region),
            ((0, info.vid),),
            self._loaded(template_context.region.file).source.label,
        ).statements[0]
        if not isinstance(declaration, QiecComputationDecl):
            raise TypeError("a template is a computation")
        environment = _surface_environment(enclosing)
        metavariables = {name: (name, name) for name in names}
        solution: dict[str, QiecTypeExpr] = {}
        for parameter in declaration.parameters:
            argument = arguments.get(parameter.name)
            if argument is None:
                continue
            pattern = parameter.type_expr
            if not (_type_names(_type_realization(pattern, ())) & frozenset(names)):
                continue
            found = self._surface_type(argument, environment)
            if found is None:
                continue
            if not _unify(pattern, found, metavariables, solution):
                raise module_error(
                    "signature-mismatch",
                    f"argument {parameter.name} of "
                    f"{self.written_module_at(template_context.identity, location)} "
                    f"is {_display_type(found, self.written_at(location))}, which "
                    "does not fit its declared type "
                    f"{_display_type(pattern, self.written_at(location))}",
                    location,
                )
        missing = [name for name in names if name not in solution]
        if missing:
            raise module_error(
                "implicit-missing",
                f"the static argument(s) {', '.join(missing)} of "
                f"{self.written_module_at(template_context.identity, location)} are not determined by the "
                "call's arguments, and the implicit module parameter(s) "
                f"{', '.join(implicit)} need them; write them in brackets",
                location,
            )
        return tuple(solution[name] for name in names)

    def _surface_type(
        self, node: LetExprNode, environment: Mapping[str, QiecTypeExpr]
    ) -> QiecTypeExpr | None:
        """The type a call site states for an argument, or ``None``."""
        if isinstance(node, LetExprLiteral):
            return QiecTypeName(name="Int" if node.integral else "Real")
        if isinstance(node, LetExprBool):
            return QiecTypeName(name="Bool")
        if isinstance(node, LetExprString):
            return QiecTypeName(name="String")
        if isinstance(node, QiecAnnotatedValue):
            return node.type_expr
        if isinstance(node, LetExprVar):
            return environment.get(node.name)
        if isinstance(node, QiecConstructorValue):
            return self._constructor_type(node.constructor, node.static_arguments)
        if isinstance(node, LetExprCall):
            return self._result_type(node.func)
        return None

    def _declared(self, name: str) -> Statement | None:
        """The run-time declaration a flat name was realized from."""
        symbol = self._named.get(name)
        if symbol is None:
            return None
        return self.declaration(symbol, "runtime")

    def _constructor_type(
        self, constructor: str, static_arguments: tuple[QiecStaticArgument, ...]
    ) -> QiecTypeExpr | None:
        """The type of a constructor's value, when its statics are known."""
        family = self._declared(constructor)
        if not isinstance(family, QiecFamilyDecl):
            return None
        if family.parameters and not static_arguments:
            return None
        if family.indices:
            return None
        if not family.parameters:
            return QiecTypeName(name=family.name)
        return QiecTypeApplication(
            constructor=family.name, static_arguments=static_arguments
        )

    def _result_type(self, callee: str) -> QiecTypeExpr | None:
        """The result type of a computation without static binders."""
        declared = self._declared(callee)
        if isinstance(declared, QiecComputationDecl) and not declared.binders:
            return declared.result_type
        return None

    def _binder_order(self, context: Context) -> tuple[str, ...]:
        """The static binder names of a template, in order."""
        info = self.info(context.region)
        if info is None:
            return ()
        tree = self.tree(context.region)
        telescope = tree.field(info.vid, "binders")
        return tuple(
            _raw(tree, name)
            for binder in (tree.fields(telescope, "binders") if telescope else [])
            for name in [tree.field(binder, "name")]
            if name is not None
        )

    def binder_solution(self, instance: ModuleIdentity) -> dict[str, QiecTypeExpr]:
        """The static binders a template instance's module arguments determine.

        A module parameter ``{module M : S with family T = A}`` makes the
        binder ``A`` whatever ``T`` is in the argument, so the instance is
        specialized at it and calls of the instance drop that static
        argument.

        Parameters
        ----------
        instance : ModuleIdentity
            A template applied to its module arguments.

        Returns
        -------
        dict[str, QiecTypeExpr]
            Each determined binder and its type.

        Raises
        ------
        ModuleError
            If two arguments determine a binder differently.
        """
        if not isinstance(instance, AppliedModule):
            return {}
        found = self._solutions.get(instance)
        if found is not None:
            return found
        template_context = self.context(instance.functor)
        names = frozenset(self._binder_order(template_context))
        solution: dict[str, QiecTypeExpr] = {}
        if names:
            info = self.info(template_context.region)
            declared = {item.name: item for item in (info.parameters if info else ())}
            instance_context = self.context(instance)
            metavariables = {name: (name, name) for name in names}
            for argument in instance.arguments:
                parameter = declared.get(argument.parameter)
                if parameter is None:
                    continue
                signature = self.signature_expr(parameter.signature, instance_context)
                value = self.value(argument.module)
                for constraint in signature.constraints:
                    required = _as_type(
                        self.constraint_realization(constraint, "checking")
                    )
                    entry = value.interface.get(constraint.name)
                    if entry is None or not (
                        _type_names(_type_realization(required, ())) & names
                    ):
                        continue
                    actual = _as_type(
                        self.realize(
                            Symbol(
                                module=entry.origin,
                                name=entry.origin_name,
                                kinds=entry.kinds,
                            ),
                            "checking",
                        )
                    )
                    if not _unify(required, actual, metavariables, solution):
                        location = self._identity_location(instance.functor)
                        spell = self.written_at(location)
                        raise module_error(
                            "signature-mismatch",
                            f"module {self.written_module_at(argument.module, location)} "
                            f"makes family {constraint.name} "
                            f"{_display_type(actual, spell)}, which does not fit "
                            f"{_display_type(required, spell)} in "
                            f"{self.written_module_at(instance.functor, location)}",
                            location,
                        )
        self._solutions[instance] = solution
        return solution

    def binder_skolems(self, template: ModuleIdentity) -> dict[str, QiecTypeExpr]:
        """The rigid types a template's generic check takes its fixed binders at.

        A static binder that a module parameter's constraint mentions is
        determined by the module argument, so the generic check takes it at
        a fresh abstract family of its own, as it takes the parameter's
        abstract families; every other binder stays a binder.

        Parameters
        ----------
        template : ModuleIdentity
            A computation with module parameters.

        Returns
        -------
        dict[str, QiecTypeExpr]
            Each such binder and the family that stands for it.
        """
        found = self._binder_skolems.get(template)
        if found is not None:
            return found
        context = self.context(template)
        names = frozenset(self._binder_order(context))
        info = self.info(context.region)
        mentioned: set[str] = set()
        if names and info is not None:
            tree = self.tree(context.region)
            for parameter in info.parameters:
                for constraint in tree.fields(parameter.signature, "constraints"):
                    type_vid = tree.field(constraint, "type")
                    if type_vid is None:
                        continue
                    stack = [type_vid]
                    while stack:
                        node = stack.pop()
                        if (
                            tree.kind(node) == "identifier"
                            and _raw(tree, node) in names
                        ):
                            mentioned.add(_raw(tree, node))
                        stack.extend(edge.tgt for edge in tree.children.get(node, []))
        result: dict[str, QiecTypeExpr] = {
            name: QiecTypeName(
                name=module_qualified(f"{module_display(template)}#{name}", BINDER_ITEM)
            )
            for name in sorted(mentioned)
        }
        self._binder_skolems[template] = result
        return result

    def _static_substitution(
        self, context: Context, static_arguments: tuple[QiecStaticArgument, ...]
    ) -> tuple[frozenset[str], Mapping[str, QiecTypeExpr] | None]:
        """A template's static binders, and a call's static arguments for them.

        The mapping is ``None`` when the call leaves them to inference, so
        a constraint that mentions them is checked with the instance.
        """
        info = self.info(context.region)
        if info is None:
            return frozenset(), {}
        tree = self.tree(context.region)
        telescope = tree.field(info.vid, "binders")
        names = [
            _raw(tree, name)
            for binder in (tree.fields(telescope, "binders") if telescope else [])
            for name in [tree.field(binder, "name")]
            if name is not None
        ]
        if not names:
            return frozenset(), {}
        if len(static_arguments) != len(names):
            return frozenset(names), None
        return frozenset(names), {
            name: argument
            for name, argument in zip(names, static_arguments, strict=True)
            if isinstance(argument, QiecTypeExpr)
        }

    def program(
        self, mode: Mode
    ) -> tuple[list[tuple[ModuleIdentity, list[Statement]]], list[Statement]]:
        """Build a flat program.

        Parameters
        ----------
        mode : Mode
            The run-time program, or the checking program (with skolems
            for the abstract items of parameters and sealed modules, and
            the witnesses of every match).

        Returns
        -------
        tuple[list[tuple[ModuleIdentity, list[Statement]]], list[Statement]]
            Each file's statements, dependencies first, and the checking
            program's own statements (skolems and witnesses; empty for the
            run-time program).

        Raises
        ------
        ModuleError
            If elaboration fails.
        """
        emitted: set[ModuleIdentity] = set()
        files: list[tuple[ModuleIdentity, list[Statement]]] = []
        closure = self.graph.hole_closure()
        fillings = self.graph.fillings()
        # An outside caller may combine a linked module with its concrete
        # filler. A module importing a hole still checks at the signature.
        root_file = self.graph.loaded[self.root].source.label
        linked_root = (
            any(link.location.file == root_file for link in self.graph.links.values())
            and not unfilled(closure, fillings, self.root)
            and not any(
                isinstance(identity, HoleModule)
                for identity in self.graph.imports_of(self.root)
            )
        )
        linked = self.link_substitution() if mode == "runtime" or linked_root else {}
        for identity in self.graph.order:
            if mode == "runtime" and unfilled(closure, fillings, identity):
                # Generic code whose holes are unfilled has no run-time
                # instance; the checking program checks it.
                continue
            out: list[Statement] = []
            if mode == "checking" and identity != self.root:
                self.emit(self.context(identity), mode, out, emitted)
            if mode == "runtime" or identity == self.root or identity in linked:
                self.emit(
                    self.context(linked.get(identity, identity)), mode, out, emitted
                )
            files.append((identity, out))
        declared: set[str] = set()
        if mode == "runtime":
            for identity, out in files:
                if identity == self.root:
                    self.tests = self._root_tests(out, emitted)
            return self._with_type_objects(files, mode, declared), []
        self._read_requirements(files)
        for hole, link in sorted(
            self.graph.links.items(), key=lambda item: item[0].path
        ):
            self.match(
                self.value(link.filler),
                self.hole_signature(hole),
                link.location,
                parameter=".".join(hole.path),
            )
        skolems = self._declare_type_objects(self.skolem_statements(), mode, declared)
        return self._with_type_objects(files, mode, declared), skolems

    def _with_type_objects(
        self,
        files: list[tuple[ModuleIdentity, list[Statement]]],
        mode: Mode,
        declared: set[str],
    ) -> list[tuple[ModuleIdentity, list[Statement]]]:
        """Declare the objects of the type aliases each file names as objects.

        Parameters
        ----------
        files : list[tuple[ModuleIdentity, list[Statement]]]
            Each file's statements, dependencies first.
        mode : Mode
            The program being built.
        declared : set[str]
            The aliases whose objects are declared already; gains those
            declared here.

        Returns
        -------
        list[tuple[ModuleIdentity, list[Statement]]]
            The files, with the declarations (`_declare_type_objects`).
        """
        return [
            (identity, self._declare_type_objects(statements, mode, declared))
            for identity, statements in files
        ]

    def _declare_type_objects(
        self, statements: list[Statement], mode: Mode, declared: set[str]
    ) -> list[Statement]:
        """Declare the object of each type alias named in an object position.

        A program's domain, codomain and step indices name objects, and an
        alias named there denotes the object whose elements are its type's
        values. The program declares that object under the alias's name,
        before the first statement that names it, so every later reader
        finds a declared object.

        Parameters
        ----------
        statements : list[Statement]
            Some statements of the program, aliases expanded.
        mode : Mode
            The program being built.
        declared : set[str]
            The aliases whose objects are declared already; gains those
            declared here.

        Returns
        -------
        list[Statement]
            The statements, each preceded by the objects it is the first
            to name, located at the statement.
        """
        types = {
            self._type_origins[marker]: self._types[marker].type_expr
            for (built, _denoted), marker in self._type_markers.items()
            if built == mode and self._type_origins[marker] in self._object_aliases
        }
        if not types:
            return statements
        result: list[Statement] = []
        for statement in statements:
            named: list[str] = []

            def collect(node: dx.Model) -> dx.Model | None:
                if isinstance(node, TypeName):
                    named.append(node.name)
                return None

            map_statement(statement, collect)
            for name in named:
                if name not in types or name in declared:
                    continue
                declared.add(name)
                result.append(
                    ObjectDecl(
                        names=(name,),
                        init=type_initializer(types[name]),
                        line=getattr(statement, "line", 0),
                        col=getattr(statement, "col", 0),
                    )
                )
            result.append(statement)
        return result

    def skolem_statements(self) -> list[Statement]:
        """The declarations of every abstract item the checking program names.

        Returns
        -------
        list[Statement]
            For each parameter and sealed module, its signature's items: an
            abstract family as a family of its own with no constructors, a
            computation as a postulate (a computation that calls itself, so
            it has its specified type and is never run), and every manifest
            item as stated. Families equal to a type and shared families
            are not declared: their names stand for the type. Each
            postulate's name is recorded in `abstract`, since the checking
            program states those computations and does not define them, and
            each family of a deduction parameter in `deduction_families`.
        """
        self.abstract = []
        self.deduction_families = []
        out: list[Statement] = [
            _skolem(QiecFamilySpec(name=rigid.name, result_kind=QiecTypeKind()))
            for rigids in self._binder_skolems.values()
            for rigid in rigids.values()
            if isinstance(rigid, QiecTypeName)
        ]
        done: set[ModuleIdentity] = set()
        while True:
            pending = [module for module in self.skolems if module not in done]
            if not pending:
                return out
            for module in pending:
                done.add(module)
                signature = self.known_signature(module)
                if signature is None:
                    continue
                if signature.deduction is not None:
                    generated = self._deduction_skolem(signature, module)
                    self.abstract.extend(
                        statement.name
                        for statement in generated
                        if isinstance(statement, QiecComputationDecl)
                    )
                    self.deduction_families.extend(
                        statement.name
                        for statement in generated
                        if isinstance(statement, QiecFamilyDecl)
                    )
                    out.extend(generated)
                    continue
                seen: set[int] = set()
                for name, statement in self.walk_items(
                    signature, module, "checking"
                ).items():
                    item = signature.item(name)
                    if (
                        item is None
                        or id(statement) in seen
                        or signature.constraint(name) is not None
                        or item.form in ("alias", "deduction", "member", "module")
                    ):
                        continue
                    seen.add(id(statement))
                    out.extend(_skolems(statement))
                    self.abstract.extend(_postulated(statement))

    # -- implicit modules -----------------------------------------------------

    def resolve_implicit(
        self,
        template: ModuleIdentity,
        parameter: str,
        static_arguments: tuple[QiecStaticArgument, ...],
        context: Context,
        location: SourceLocation,
    ) -> ModuleIdentity:
        """Resolve an implicit module parameter of a call.

        The parameter's signature, with its sharing constraints read at the
        call's static arguments, is the *goal*. The candidates are the
        implicit modules in scope at the call: those declared in the
        calling module and around it, and those exported by the modules it
        imports. A candidate solves the goal when its signature is the
        goal's and its families satisfy the goal's constraints; an implicit
        functor solves it when its result constraints unify with the goal's,
        and its own parameters resolve as subgoals. Resolution is coherent
        (two solutions are an error, never a choice) and tabled (a goal met
        again while it is being solved has no solution along that path, so
        recursive instances terminate).

        Parameters
        ----------
        template : ModuleIdentity
            The computation called.
        parameter : str
            Its implicit module parameter.
        static_arguments : tuple[QiecStaticArgument, ...]
            The call's static arguments.
        context : Context
            The region instance the call is written in.
        location : SourceLocation
            The call's location.

        Returns
        -------
        ModuleIdentity
            The resolved module.

        Raises
        ------
        ModuleError
            With code ``implicit-missing`` naming the requirement when no
            candidate solves it, or ``implicit-ambiguous`` naming two that
            do.
        """
        template_context = self.context(template)
        info = self.info(template_context.region)
        declared = {item.name: item for item in (info.parameters if info else ())}
        signature = self.signature_expr(declared[parameter].signature, template_context)
        names, given = self._static_substitution(template_context, static_arguments)
        goal: dict[str, QiecTypeExpr] = {}
        for constraint in signature.constraints:
            realized = self.constraint_realization(constraint, "checking")
            mentioned = _type_names(realized) & names
            if mentioned and given is None:
                raise module_error(
                    "implicit-missing",
                    f"the implicit module parameter {parameter} of "
                    f"{self.written_module_at(template, location)} requires `with {constraint.form} "
                    f"{constraint.name} = ...` at the call's static argument(s) "
                    f"{', '.join(sorted(mentioned))}; write them in brackets",
                    location,
                )
            if mentioned and given is not None:
                realized = _substitute_names(realized, given)
            goal[constraint.name] = _as_type(realized)
        return self.solve(signature.identity, goal, context, location, ())

    def solve(
        self,
        signature: ModuleIdentity,
        goal: Mapping[str, QiecTypeExpr],
        context: Context,
        location: SourceLocation,
        chain: tuple[_Goal, ...],
    ) -> ModuleIdentity:
        """Solve one goal of implicit resolution (see `resolve_implicit`).

        Parameters
        ----------
        signature : ModuleIdentity
            The goal's signature.
        goal : Mapping[str, QiecTypeExpr]
            Its constraints: each family item mapped to the type it must be.
        context : Context
            The region instance the resolution happens in.
        location : SourceLocation
            Where the resolution was required.
        chain : tuple[_Goal, ...]
            The goals being solved around this one.

        Returns
        -------
        ModuleIdentity
            The unique solution.

        Raises
        ------
        ModuleError
            If there is no solution or more than one, or the instances form
            an unbounded chain.
        """
        value = self.signature(signature)
        display = module_display(value.identity)
        scope = self.spelling_at(location)
        key = _render_goal(display, value, goal, as_stored)
        rendered = _render_goal(
            written_module(display, scope) or written_module(display),
            value,
            goal,
            lambda name: written_item(name, scope),
        )
        if key in self._solved:
            return self._solved[key]
        if len(chain) > _RESOLUTION_DEPTH:
            raise module_error(
                "implicit-missing",
                "implicit resolution does not terminate: "
                + " -> ".join([*(item.written for item in chain), rendered]),
                location,
            )
        solutions: dict[ModuleIdentity, str] = {}
        for candidate in self.candidates(context):
            solution = self._try_candidate(
                candidate,
                signature,
                goal,
                context,
                location,
                (*chain, _Goal(key=key, written=rendered)),
            )
            if solution is not None and solution not in solutions:
                solutions[solution] = self.written_module_at(candidate, location)
        if not solutions:
            raise module_error(
                "implicit-missing",
                f"no implicit module in scope matches the requirement {rendered}",
                location,
            )
        if len(solutions) > 1:
            first, second = sorted(solutions.values())[:2]
            raise module_error(
                "implicit-ambiguous",
                f"the requirement {rendered} is ambiguous: both {first} and {second} "
                "match it; resolution never chooses, so make one of them "
                "unavailable or pass the module explicitly",
                location,
            )
        (solution,) = solutions
        self._solved[key] = solution
        return solution

    def candidates(self, context: Context) -> tuple[ModuleIdentity, ...]:
        """The implicit modules in scope in a region instance.

        Parameters
        ----------
        context : Context
            The region instance.

        Returns
        -------
        tuple[ModuleIdentity, ...]
            Those declared in it and in the regions around it, and those
            exported by the modules its file imports directly.
        """
        found: list[ModuleIdentity] = []
        identity = context.identity
        region: RegionRef | None = context.region
        while region is not None:
            for info in self._loaded(region.file).names.children_of(region.vid):
                if info.implicit:
                    found.append(NestedModule(parent=identity, name=info.name))
            current = self.info(region)
            if current is None:
                region = None
            else:
                region = RegionRef(file=region.file, vid=current.parent)
                if isinstance(identity, NestedModule):
                    identity = identity.parent
                elif isinstance(identity, AppliedModule):
                    identity = self._parent_of_functor(identity.functor)
        for resolved in self.graph.checked[context.region.file].imports:
            interface = self.graph.interface(resolved.module)
            for entry in interface.entries:
                if "module" not in entry.kinds:
                    continue
                candidate = NestedModule(parent=entry.origin, name=entry.origin_name)
                try:
                    candidate_context = self.context(candidate)
                except ModuleError:
                    continue
                info = self.info(candidate_context.region)
                if info is not None and info.implicit and candidate not in found:
                    found.append(candidate)
        return tuple(found)

    def _parent_of_functor(self, functor: ModuleIdentity) -> ModuleIdentity:
        """The module a functor or template is declared in."""
        if isinstance(functor, NestedModule):
            return functor.parent
        return functor

    def _try_candidate(
        self,
        candidate: ModuleIdentity,
        signature: ModuleIdentity,
        goal: Mapping[str, QiecTypeExpr],
        context: Context,
        location: SourceLocation,
        chain: tuple[_Goal, ...],
    ) -> ModuleIdentity | None:
        """The solution a candidate gives a goal, or ``None``."""
        candidate_context = self.context(candidate)
        info = self.info(candidate_context.region)
        if info is None:
            return None
        tree = self.tree(candidate_context.region)
        ascription = tree.field(info.vid, "signature") or tree.field(info.vid, "sealed")
        if ascription is None:
            raise module_error(
                "implicit-missing",
                f"implicit module "
                f"{self.written_module_at(candidate, self._identity_location(candidate))} has no "
                "signature; an implicit module is declared "
                "`implicit module M : S ...`",
                self._identity_location(candidate),
            )
        offered = self.signature_expr(ascription, candidate_context)
        if offered.identity != signature:
            return None
        if not info.parameters:
            value = self.value(candidate)
            for name, required in goal.items():
                entry = value.interface.get(name)
                item = offered.item(name)
                if entry is None or item is None:
                    return None
                actual = _as_type(
                    self.item_realization(
                        item,
                        Symbol(
                            module=entry.origin,
                            name=entry.origin_name,
                            kinds=entry.kinds,
                        ),
                        "checking",
                    )
                )
                if comparable(actual) != comparable(required):
                    return None
            return value.identity
        metavariables = {
            flat_name(ParameterModule(functor=candidate, name=item.name), spec.name): (
                item.name,
                spec.name,
            )
            for item in info.parameters
            for spec in self.signature_expr(item.signature, candidate_context).items
        }
        solution: dict[str, QiecTypeExpr] = {}
        for name, required in goal.items():
            constraint = offered.constraint(name)
            if constraint is None:
                return None
            pattern = _as_type(self.constraint_realization(constraint, "checking"))
            if not _unify(pattern, required, metavariables, solution):
                return None
        arguments: list[ModuleValue] = []
        for item in info.parameters:
            subgoal = {
                spec: value
                for variable, value in solution.items()
                for parameter, spec in [metavariables[variable]]
                if parameter == item.name
            }
            parameter_signature = self.signature_expr(item.signature, candidate_context)
            if parameter_signature.constraints:
                raise module_error(
                    "implicit-missing",
                    f"implicit functor "
                    f"{self.written_module_at(candidate, self._identity_location(candidate))} "
                    f"constrains its parameter {item.name}; state the constraint in "
                    "its result "
                    "signature instead, where resolution reads it",
                    self._identity_location(candidate),
                )
            key = _render_goal(
                module_display(parameter_signature.identity),
                parameter_signature,
                subgoal,
                as_stored,
            )
            if any(item.key == key for item in chain):
                return None
            arguments.append(
                self.value(
                    self.solve(
                        parameter_signature.identity, subgoal, context, location, chain
                    )
                )
            )
        return self.apply(
            self.value(candidate), tuple(arguments), "", location
        ).identity


def template_name(identity: ModuleIdentity) -> str:
    """The computation name of a template identity.

    Parameters
    ----------
    identity : ModuleIdentity
        A computation with module parameters, ``NestedModule(M, name)``.

    Returns
    -------
    str
        Its name.

    Raises
    ------
    TypeError
        If the identity is not a declared template.
    """
    if not isinstance(identity, NestedModule):
        raise TypeError(f"{module_display(identity)} is not a computation")
    return identity.name


def _with_requirements(entry: InterfaceEntry, lines: tuple[str, ...]) -> InterfaceEntry:
    """An interface entry with requirement lines after its declaring line.

    Parameters
    ----------
    entry : InterfaceEntry
        A generic computation's entry.
    lines : tuple[str, ...]
        Its ``requires`` lines.

    Returns
    -------
    InterfaceEntry
        The entry, each line it lacks appended to its signature.
    """
    present = entry.signature.splitlines()
    missing = [line for line in lines if line not in present]
    if not missing:
        return entry
    return entry.with_(signature="\n".join((*present, *missing)))


def _unwrap(tree: _Tree, vid: str) -> str:
    """The declaration inside ``export`` and ``meta`` wrappers."""
    while tree.kind(vid) in ("exported_decl", "meta_decl"):
        inner = tree.field(vid, "declaration")
        if inner is None:
            return vid
        vid = inner
    return vid


def _type_realization(
    type_expr: QiecTypeExpr | Realization, binders: tuple[str, ...]
) -> Realization:
    """A realization for a type: a name when it is one."""
    if isinstance(type_expr, Realization):
        if binders and isinstance(type_expr, NamedRealization):
            return TypeRealization(
                type_expr=QiecTypeName(name=type_expr.name), binders=binders
            )
        if binders and isinstance(type_expr, TypeRealization):
            return type_expr.with_(binders=binders)
        return type_expr
    if not binders and isinstance(type_expr, QiecTypeName):
        return NamedRealization(name=type_expr.name)
    return TypeRealization(type_expr=type_expr, binders=binders)


def _display_realization(realization: Realization, spell: Callable[[str], str]) -> str:
    """A realization as people read it.

    Parameters
    ----------
    realization : Realization
        The realization.
    spell : Callable[[str], str]
        How a flat name is written (`ModuleSystem.written_at`), or kept
        as stored for a value a law compiles.

    Returns
    -------
    str
        The name it denotes, or the type a family alias stands for.
    """
    if isinstance(realization, NamedRealization):
        return spell(realization.name)
    if isinstance(realization, TypeRealization):
        return _display_type(realization.type_expr, spell)
    return type(realization).__name__


def _mentions(type_: MemberType, name: str) -> bool:
    """Whether a member type of the deduction interface mentions a family.

    Parameters
    ----------
    type_ : MemberType
        The type.
    name : str
        The family's name below the deduction.

    Returns
    -------
    bool
        Whether ``name`` occurs in ``type_``.
    """
    match type_:
        case NamedMemberType(name=named):
            return named == name
        case MemberProductType(components=components):
            return any(_mentions(component, name) for component in components)
        case MemberFunctionType(parameter=parameter, result=result):
            return _mentions(parameter, name) or _mentions(result, name)
        case _:
            return False


def _member_mentions(member: InterfaceMember, name: str) -> bool:
    """Whether an interface member takes or gives a value of a family.

    Parameters
    ----------
    member : InterfaceMember
        A member of the deduction interface.
    name : str
        The family's name below the deduction.

    Returns
    -------
    bool
        Whether a parameter or the result of ``member`` mentions ``name``.
    """
    return any(_mentions(parameter, name) for parameter in member.parameters) or (
        member.kind != "family" and _mentions(member.result, name)
    )


def _listed(names: list[str]) -> str:
    """Names joined as a sentence lists them: ``a``, ``a and b``, ``a, b and c``.

    Parameters
    ----------
    names : list[str]
        The names, at least one.

    Returns
    -------
    str
        The list.
    """
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _display_type(node: dx.Model, spell: Callable[[str], str]) -> str:
    """A rough rendering of a walked type for diagnostics.

    Parameters
    ----------
    node : dx.Model
        The type.
    spell : Callable[[str], str]
        How a flat name is written.

    Returns
    -------
    str
        The type, each name it mentions spelled.
    """
    if isinstance(node, QiecTypeName):
        return spell(node.name)
    if isinstance(node, QiecTypeApplication):
        arguments = ", ".join(
            _display_type(item, spell) for item in node.static_arguments
        )
        return f"{spell(node.constructor)}[{arguments}]"
    children = [_display_type(item, spell) for item in ast_children(node)]
    return f"{type(node).__name__.removeprefix('Qiec')}({', '.join(children)})"


def _type_names(realization: Realization) -> frozenset[str]:
    """The type names a realization mentions."""
    if isinstance(realization, NamedRealization):
        return frozenset({realization.name})
    if not isinstance(realization, TypeRealization):
        return frozenset()
    found: set[str] = set()
    stack: list[dx.Model] = [realization.type_expr]
    while stack:
        node = stack.pop()
        if isinstance(node, QiecTypeName):
            found.add(node.name)
        stack.extend(ast_children(node))
    return frozenset(found)


def _substitute_names(
    realization: Realization, given: Mapping[str, QiecTypeExpr]
) -> Realization:
    """Replace static binders in a realization by a call's static arguments."""
    if isinstance(realization, NamedRealization):
        found = given.get(realization.name)
        return realization if found is None else _type_realization(found, ())

    def replace(node: dx.Model) -> dx.Model | None:
        if isinstance(node, QiecTypeName) and node.name in given:
            return given[node.name]
        return None

    if isinstance(realization, TypeRealization):
        return _type_realization(map_type(realization.type_expr, replace), ())
    return realization


def _kinds(binders: tuple[QiecBinder, ...]) -> tuple[str, ...]:
    """The kinds of a telescope's binders, without their names."""
    return tuple(
        comparable(binder.with_(name=""))
        if isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder)
        else comparable(binder)
        for binder in binders
    )


def _difference(spec: Statement, declared: Statement) -> str:
    """A short account of how a manifest item and a declaration differ."""
    if isinstance(spec, QiecFamilyDecl) and isinstance(declared, QiecFamilyDecl):
        wanted = {
            item.name.rsplit(":", 1)[-1]: comparable(item.with_(name=""))
            for item in spec.constructors
        }
        found = {
            item.name.rsplit(":", 1)[-1]: comparable(item.with_(name=""))
            for item in declared.constructors
        }
        missing = sorted(set(wanted) - set(found))
        extra = sorted(set(found) - set(wanted))
        changed = sorted(
            name for name in set(wanted) & set(found) if wanted[name] != found[name]
        )
        parts = []
        if missing:
            parts.append("it lacks constructor(s) " + ", ".join(missing))
        if extra:
            parts.append("it has further constructor(s) " + ", ".join(extra))
        if changed:
            parts.append("constructor(s) " + ", ".join(changed) + " have other fields")
        return "; ".join(parts) or "declaration"
    if isinstance(spec, QiecEffectDecl) and isinstance(declared, QiecEffectDecl):
        wanted = {item.name: comparable(item) for item in spec.operations}
        found = {item.name: comparable(item) for item in declared.operations}
        missing = sorted(set(wanted) - set(found))
        changed = sorted(
            name for name in set(wanted) & set(found) if wanted[name] != found[name]
        )
        parts = []
        if missing:
            parts.append("it lacks operation(s) " + ", ".join(missing))
        if changed:
            parts.append("operation(s) " + ", ".join(changed) + " have another type")
        extra = sorted(set(found) - set(wanted))
        if extra:
            parts.append("it has further operation(s) " + ", ".join(extra))
        return "; ".join(parts) or "declaration"
    return "declaration"


def _decoding_problem(alphabet: AlphabetSpec | TypeEnumSet) -> str | None:
    """Explain why an alphabet cannot promise unique raw-text decoding."""
    from quivers.qiec._symbol_codes import ambiguous_spelling, render_spelling

    if isinstance(alphabet, AlphabetSpec):
        return (
            None
            if alphabet.uniquely_decodable
            else "its signature does not require uniquely decodable symbols"
        )
    symbols = alphabet.elements
    if len(symbols) != len(set(symbols)) or any(
        not symbol or any(character.isspace() for character in symbol)
        for symbol in symbols
    ):
        return "text symbols must be distinct, nonempty, and contain no whitespace"
    collision = ambiguous_spelling(symbols)
    if collision is None:
        return None
    first, second = collision
    return (
        f"{''.join(first)!r} reads as {render_spelling(first)} "
        f"and as {render_spelling(second)}"
    )


def _provided(signature: SignatureValue) -> tuple[InterfaceMember, ...]:
    """The members every deduction provides that a deduction bound states.

    Parameters
    ----------
    signature : SignatureValue
        ``Deduction extends S`` or ``Deduction[W = I] extends S``.

    Returns
    -------
    tuple[InterfaceMember, ...]
        Its provided items, in the interface's declaration order.
    """
    stated = {item.name for item in signature.items if item.form == "provided"}
    return tuple(member for member in DEDUCTION_INTERFACE if member.name in stated)


def _semiring_display(kernel: KernelSemiring) -> str:
    """A semiring as a diagnostic names it: its algebra on its carrier."""
    algebra = next(name for name, member in ALGEBRAS.items() if member == kernel.member)
    return f"{algebra} on {render_static(kernel.carrier)}"


def _withheld_witnesses(
    core: str, weights: BoundWeights | None
) -> tuple[WithheldName, ...]:
    """The finite-witness members a bound without a Boolean semiring withholds.

    Parameters
    ----------
    core : str
        The bound's deduction signature.
    weights : BoundWeights | None
        The semiring the bound fixes, or ``None`` for abstract weights.

    Returns
    -------
    tuple[WithheldName, ...]
        Each witness family, with why the bound does not provide it and the
        bound that does.
    """
    families = sorted(
        member.name
        for member in DEDUCTION_INTERFACE
        if member.part == "witness" and member.kind == "family"
    )
    given = (
        f"Deduction extends {core} leaves the weights abstract"
        if weights is None
        else f"Deduction[{WEIGHT_SORT} = {weights.instance}] extends {core} fixes "
        f"the algebra {_semiring_display(weights.kernel)}"
    )
    queries = [
        member.name
        for member in DEDUCTION_INTERFACE
        if member.part == "witness" and member.kind == "computation"
    ]
    reason = (
        f"the finite witnesses ({', '.join(families)} and the queries "
        f"{' and '.join(queries)}) are members of a deduction "
        f"whose semiring's algebra is Boolean, and {given}; bound the parameter "
        f"by Deduction[{WEIGHT_SORT} = std.semiring.Boolean] extends {core}"
    )
    return tuple(WithheldName(name=name, reason=reason) for name in families)


def _skolems(statement: Statement) -> tuple[Statement, ...]:
    """The checking program's declarations of one abstract item.

    Parameters
    ----------
    statement : Statement
        The item's walked declaration.

    Returns
    -------
    tuple[Statement, ...]
        A program item's skolem program and the postulate it returns the
        value of; the one declaration `_skolem` gives any other item.
    """
    if isinstance(statement, ProgramSpec):
        return _program_skolem(statement)
    return (_skolem(statement),)


def _postulated(statement: Statement) -> tuple[str, ...]:
    """The computations the checking declarations of one item postulate.

    Parameters
    ----------
    statement : Statement
        The item's walked declaration.

    Returns
    -------
    tuple[str, ...]
        The postulate of a specified computation or program, by name; none
        for an item declared as stated or for an abstract family.
    """
    if isinstance(statement, ProgramSpec):
        return (statement.name + PROGRAM_VALUE,)
    if isinstance(statement, QiecComputationSpec):
        return (statement.name,)
    if isinstance(statement, DistributionSpec):
        return tuple(
            member_name(statement.name, member.name)
            for member in _specified_members(statement)
        )
    return ()


def _specified_members(spec: DistributionSpec) -> tuple[QiecComputationSpec, ...]:
    """The members a distribution's specification requires.

    Parameters
    ----------
    spec : DistributionSpec
        The specification.

    Returns
    -------
    tuple[QiecComputationSpec, ...]
        The members it lists, after the ``log_density`` every distribution
        has when it does not list one.
    """
    if any(member.name == "log_density" for member in spec.members):
        return spec.members
    taken = {parameter.name for parameter in spec.parameters}
    value = "value"
    while value in taken:
        value += "'"
    density = QiecComputationSpec(
        name="log_density",
        parameters=(QiecValueParameter(name=value, type_expr=spec.result_type),),
        result_type=QiecTypeName(name="Real"),
        effects=QiecEffectRow(),
        line=spec.line,
        col=spec.col,
    )
    return (density, *spec.members)


def _declared_member_headers(
    declared: QiecDistributionDecl | DistributionSpec,
) -> tuple[QiecComputationDecl | QiecComputationSpec, ...]:
    """The members a distribution is known to have.

    Parameters
    ----------
    declared : QiecDistributionDecl | DistributionSpec
        The distribution, declared in full or known by its specification.

    Returns
    -------
    tuple[QiecComputationDecl | QiecComputationSpec, ...]
        Its members.
    """
    if isinstance(declared, DistributionSpec):
        return _specified_members(declared)
    return declared.members


def _member_call(
    spec: DistributionSpec, member: QiecComputationSpec, name: str, callee: str
) -> QiecComputationDecl:
    """A computation of a member's specified type that calls a computation.

    Parameters
    ----------
    spec : DistributionSpec
        The specification of the member's distribution, whose binders and
        parameters every member takes before its own.
    member : QiecComputationSpec
        The member.
    name : str
        The computation's name.
    callee : str
        The computation it calls, at the same arguments.

    Returns
    -------
    QiecComputationDecl
        The computation.
    """
    binders = (*spec.binders, *member.binders)
    parameters = (*spec.parameters, *member.parameters)
    return QiecComputationDecl(
        name=name,
        binders=binders,
        parameters=parameters,
        result_type=member.result_type,
        effects=member.effects,
        body=QiecCallComputation(
            callee=callee,
            static_arguments=tuple(
                QiecTypeName(name=binder) for binder in _binder_names(binders)
            ),
            arguments=tuple(
                LetExprVar(name=parameter.name) for parameter in parameters
            ),
            line=member.line,
            col=member.col,
        ),
        line=member.line,
        col=member.col,
    )


def _program_skolem(spec: ProgramSpec) -> tuple[Statement, ...]:
    """A specified program's checking declarations.

    The program has the specified header and returns the value of a
    postulate: a pure computation of the specified result type that calls
    itself, so it is typed as specified and never run.

    Parameters
    ----------
    spec : ProgramSpec
        The walked specification, named by its flat name.

    Returns
    -------
    tuple[Statement, ...]
        The postulate, then the program.
    """
    postulate_name = spec.name + PROGRAM_VALUE
    static_arguments = tuple(
        QiecTypeName(name=name) for name in _binder_names(spec.binders)
    )
    arguments = tuple(LetExprVar(name=name) for name in _program_arguments(spec))
    postulate = QiecComputationDecl(
        name=postulate_name,
        binders=spec.binders,
        parameters=spec.value_parameters,
        result_type=spec.result_type,
        effects=QiecEffectRow(),
        body=QiecCallComputation(
            callee=postulate_name,
            static_arguments=static_arguments,
            arguments=arguments,
            line=spec.line,
            col=spec.col,
        ),
        line=spec.line,
        col=spec.col,
    )
    program = ProgramDecl(
        name=spec.name,
        params=spec.params,
        type_params=spec.type_params,
        binders=spec.binders,
        value_parameters=spec.value_parameters,
        domain=spec.domain,
        codomain=spec.codomain,
        options=spec.options,
        draws=(
            CallStep(
                name=PROGRAM_RESULT,
                call=QiecCallComputation(
                    callee=postulate_name,
                    static_arguments=static_arguments,
                    arguments=arguments,
                    line=spec.line,
                    col=spec.col,
                ),
                line=spec.line,
                col=spec.col,
            ),
        ),
        return_vars=(PROGRAM_RESULT,),
        line=spec.line,
        col=spec.col,
    )
    return (postulate, program)


def _program_header(header: ProgramSpec | ProgramDecl, names: ProgramSpec) -> str:
    """A program header's content, its bound names read as another header's.

    Parameters
    ----------
    header : ProgramSpec | ProgramDecl
        The header.
    names : ProgramSpec
        The header whose binder and parameter names ``header``'s are read
        as, position by position.

    Returns
    -------
    str
        A rendering two headers share exactly when they agree up to the
        names they bind.
    """
    renaming = dict(
        zip(_binder_names(header.binders), _binder_names(names.binders), strict=False)
    )
    renaming.update(
        zip(
            _program_parameter_names(header),
            _program_parameter_names(names),
            strict=False,
        )
    )

    def rename(node: dx.Model) -> dx.Model | None:
        if isinstance(node, QiecTypeName | QiecIndexName | TypeName):
            found = renaming.get(node.name)
            return None if found is None else node.with_(name=found)
        return None

    parts = (
        [comparable(_map_node(header.domain, rename))],
        [comparable(_map_node(header.codomain, rename))],
        [
            comparable(_map_node(parameter.type_expr, rename))
            for parameter in header.value_parameters
        ],
        [
            comparable(_map_node(parameter.with_(name=""), rename))
            for parameter in header.type_params or ()
        ],
        len(header.params or ()),
    )
    return json.dumps(parts)


def _program_arguments(header: ProgramSpec | ProgramDecl) -> tuple[str, ...]:
    """The names a call of a program passes, in its parameters' order."""
    if header.value_parameters:
        return tuple(parameter.name for parameter in header.value_parameters)
    return _program_parameter_names(header)


def _program_parameter_names(header: ProgramSpec | ProgramDecl) -> tuple[str, ...]:
    """The names of a program header's object, morphism, and scalar parameters."""
    return tuple(
        parameter.name
        for parameter in header.type_params or ()
        if isinstance(parameter, ObjectParam | ScalarParam | MorphismParam)
    )


def _skolem(statement: Statement) -> Statement:
    """The checking program's declaration of one abstract item."""
    if isinstance(statement, AlphabetSpec):
        return ObjectDecl(
            names=(statement.name,),
            init=TypeAbstractAlphabet(uniquely_decodable=statement.uniquely_decodable),
            line=statement.line,
            col=statement.col,
        )
    if isinstance(statement, QiecFamilySpec):
        parameters = tuple(
            QiecTypeName(name=name) for name in _binder_names(statement.parameters)
        )
        indices = tuple(QiecIndexName(name=binder.name) for binder in statement.indices)
        result: QiecTypeExpr = (
            QiecTypeApplication(
                constructor=statement.name,
                static_arguments=parameters,
                indices=indices,
            )
            if parameters or indices
            else QiecTypeName(name=statement.name)
        )
        return QiecFamilyDecl(
            name=statement.name,
            parameters=statement.parameters,
            indices=statement.indices,
            result_kind=QiecTypeKind(line=statement.line, col=statement.col),
            constructors=(
                QiecFamilyConstructor(
                    name=representative_name(
                        statement.name,
                        finite=isinstance(statement.result_kind, QiecFiniteKind),
                    ),
                    binders=statement.indices,
                    result=result,
                    line=statement.line,
                    col=statement.col,
                ),
            ),
            line=statement.line,
            col=statement.col,
        )
    if isinstance(statement, DistributionSpec):
        # Each member calls itself, so it is typed as specified and never
        # run; a member's computation takes the header's binders and
        # parameters, which the declaration gives every member.
        return QiecDistributionDecl(
            name=statement.name,
            binders=statement.binders,
            parameters=statement.parameters,
            result_type=statement.result_type,
            options=statement.options,
            members=tuple(
                _member_call(
                    statement,
                    member,
                    member.name,
                    member_name(statement.name, member.name),
                ).with_(binders=member.binders, parameters=member.parameters)
                for member in _specified_members(statement)
            ),
            line=statement.line,
            col=statement.col,
        )
    if isinstance(statement, QiecComputationSpec):
        return QiecComputationDecl(
            name=statement.name,
            binders=statement.binders,
            parameters=statement.parameters,
            result_type=statement.result_type,
            effects=statement.effects,
            body=QiecCallComputation(
                callee=statement.name,
                static_arguments=tuple(
                    QiecTypeName(name=name) for name in _binder_names(statement.binders)
                ),
                arguments=tuple(
                    LetExprVar(name=parameter.name)
                    for parameter in statement.parameters
                ),
                line=statement.line,
                col=statement.col,
            ),
            line=statement.line,
            col=statement.col,
        )
    return statement


def _as_type(realization: Realization) -> QiecTypeExpr:
    """A realization as a type expression."""
    if isinstance(realization, NamedRealization):
        return QiecTypeName(name=realization.name)
    if isinstance(realization, TypeRealization):
        return realization.type_expr
    raise TypeError(f"unknown realization {type(realization).__name__}")


def _render_goal(
    base: str,
    signature: SignatureValue,
    goal: Mapping[str, QiecTypeExpr],
    spell: Callable[[str], str],
) -> str:
    """A resolution goal, each constraint under its item's keyword.

    Parameters
    ----------
    base : str
        The signature's name: its display for the goal's key, as the scope
        writes it for a diagnostic.
    signature : SignatureValue
        The signature the goal requires.
    goal : Mapping[str, QiecTypeExpr]
        The types its sharing constraints fix, by item.
    spell : Callable[[str], str]
        How a flat name is written: as stored for the goal's key, as the
        scope writes it for a diagnostic.

    Returns
    -------
    str
        The goal.
    """
    constraints = "".join(
        f" with {_sharing_keyword(signature.item(name))} {name} = "
        f"{_display_type(goal[name], spell)}"
        for name in sorted(goal)
    )
    return base + constraints


def _sharing_keyword(item: SignatureItem | None) -> SharingForm:
    """The keyword a sharing constraint on an item is written with."""
    return "alphabet" if item is not None and item.form == "alphabet" else "family"


def _unify(
    pattern: dx.Model,
    target: dx.Model,
    metavariables: Mapping[str, tuple[str, str]],
    solution: dict[str, QiecTypeExpr],
) -> bool:
    """First-order unification of a type with metavariables against a type."""
    if isinstance(pattern, QiecTypeName) and pattern.name in metavariables:
        if not isinstance(target, QiecTypeExpr):
            return False
        bound = solution.get(pattern.name)
        if bound is not None:
            return comparable(bound) == comparable(target)
        solution[pattern.name] = target
        return True
    if type(pattern) is not type(target):
        return False
    pattern_children = list(ast_children(pattern))
    target_children = list(ast_children(target))
    if len(pattern_children) != len(target_children):
        return False
    shallow_pattern = json.loads(pattern.model_dump_json())
    shallow_target = json.loads(target.model_dump_json())
    for name in type(pattern).__field_specs__:
        if name in _IGNORED_FIELDS:
            continue
        left = getattr(pattern, name)
        if isinstance(left, dx.Model) or (
            isinstance(left, tuple) and any(isinstance(item, dx.Model) for item in left)
        ):
            continue
        if shallow_pattern.get(name) != shallow_target.get(name):
            return False
    return all(
        _unify(left, right, metavariables, solution)
        for left, right in zip(pattern_children, target_children, strict=True)
    )


def _law_sort(type_expr: QiecTypeExpr, families: Mapping[str, str]) -> str:
    """The sort of a computation's parameter or result in a signature's theory.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The type, as the signature writes it.
    families : Mapping[str, str]
        Each family the signature reaches, as written there (``Coupling``,
        ``Base.Coupling``), mapped to its sort.

    Returns
    -------
    str
        The family's sort when the type names or applies a family; the
        type's head otherwise (``Real`` for ``Real[Fin 2]``); and the type's
        source spelling for a type without a head, such as a record.
    """
    if isinstance(type_expr, QiecTypeName):
        head = type_expr.name
    elif isinstance(type_expr, QiecTypeApplication):
        head = type_expr.constructor
    else:
        return static_argument_to_source(type_expr)
    if head in families:
        return families[head]
    return head


def _binder_names(binders: tuple[QiecBinder, ...]) -> tuple[str, ...]:
    """The names a static telescope binds, in order."""
    return tuple(
        binder.name
        for binder in binders
        if isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder)
    )


def _raw(tree: _Tree, vid: str) -> str:
    """A node's source text as written, not as the name view reads it."""
    consts = tree.consts(vid)
    return tree.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode(
        "utf-8"
    )


def _solve_binders(
    statement: QiecComputationDecl, solution: Mapping[str, QiecTypeExpr]
) -> QiecComputationDecl:
    """Specialize a computation at the static binders its module arguments fix."""

    def replace(node: dx.Model) -> dx.Model | None:
        if isinstance(node, QiecTypeName) and node.name in solution:
            return solution[node.name]
        return None

    kept = tuple(
        binder
        for binder in statement.binders
        if not (
            isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder)
            and binder.name in solution
        )
    )
    specialized = map_statement(statement.with_(binders=()), replace)
    if not isinstance(specialized, QiecComputationDecl):
        raise TypeError("a specialized computation stays a computation")
    return specialized.with_(binders=kept)


def uses_module_language(graph: ModuleGraph) -> bool:
    """Whether a graph needs elaboration of the module language.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded graph.

    Returns
    -------
    bool
        Whether some file declares a module, a signature, a computation
        with module parameters, a specification, or a model, whose members
        code names as a module's.
    """
    for identity in graph.order:
        loaded = graph.loaded[identity]
        if loaded.names.regions:
            return True
        for vid in top_level(loaded.tree):
            kind = loaded.tree.kind(_unwrap(loaded.tree, vid))
            if kind in MODULE_LANGUAGE_KINDS or kind == "model_decl":
                return True
    return False


def _surface_environment(statement: Statement | TestDecl) -> dict[str, QiecTypeExpr]:
    """The types a declaration states for its parameters and typed bindings.

    Parameters
    ----------
    statement : Statement | TestDecl
        The declaration: a computation's parameters, or a property's
        quantified variables, are typed as written.

    Returns
    -------
    dict[str, QiecTypeExpr]
        Each typed name's stated type.
    """
    found: dict[str, QiecTypeExpr] = {}
    if isinstance(statement, QiecComputationDecl):
        for parameter in statement.parameters:
            found[parameter.name] = parameter.type_expr
    if isinstance(statement, TestDecl):
        for binder in statement.binders:
            found[binder.name] = binder.type
    stack: list[dx.Model] = [statement]
    while stack:
        node = stack.pop()
        if isinstance(node, QiecBindComputation | QiecPureBinding):
            binder = node.binder
            if binder.type_expr is not None:
                found.setdefault(binder.name, binder.type_expr)
            elif isinstance(node, QiecPureBinding) and isinstance(
                node.value, QiecAnnotatedValue
            ):
                found.setdefault(binder.name, node.value.type_expr)
        stack.extend(ast_children(node))
    return found


def _called_names(
    parts: Iterable[DeductionSignatureDecl | DeductionDecl],
) -> tuple[str, ...]:
    """The names the conclusions and conditions of rules apply.

    Parameters
    ----------
    parts : Iterable[DeductionSignatureDecl | DeductionDecl]
        A deduction and what it extends, with flat names.

    Returns
    -------
    tuple[str, ...]
        Each head of a conclusion and each callee of a condition, as written
        and as a name of the module that writes it, and what every bare name
        an ``open`` reads there refers to, once.
    """
    names: dict[str, None] = {}
    for part in parts:
        names.update(dict.fromkeys(item.reference for item in part.opened))
        module = split_module(part.name)[0]
        applied: dict[str, None] = {}
        for rule in part.rules:
            stack: list[dx.Model] = [rule.conclusion]
            if rule.guard is not None:
                stack.append(rule.guard)
            while stack:
                current = stack.pop()
                if isinstance(current, ObjectEffectApply):
                    applied[current.effect] = None
                elif isinstance(current, LetExprCall):
                    applied[current.func] = None
                stack.extend(ast_children(current))
        names.update(applied)
        if module is not None:
            names.update(
                dict.fromkeys(
                    module_qualified(module, name)
                    for name in applied
                    if split_module(name)[0] is None
                )
            )
    return tuple(names)


def _qiec_type_names(node: dx.Model) -> frozenset[str]:
    """The type names a type expression or a declaration mentions.

    Parameters
    ----------
    node : dx.Model
        A type expression or a family declaration.

    Returns
    -------
    frozenset[str]
        Each named type and each applied type constructor.
    """
    found: set[str] = set()
    stack: list[dx.Model] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, QiecTypeName):
            found.add(current.name)
        elif isinstance(current, QiecTypeApplication):
            found.add(current.constructor)
        stack.extend(ast_children(current))
    return frozenset(found)
