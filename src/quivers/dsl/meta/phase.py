"""The meta phase: check-time evaluation, static assertions, splices, deriving.

A module has two phases. The run-time phase is what the checked QIEC module
contains. The meta phase holds the ``meta`` declarations, the static
assertions, the splices, and the deriving requests; it is checked as a
module of its own and evaluated by the reference machine while the module is
checked, and nothing of it reaches run time.

`expand_meta` runs the meta phase over a parsed module and returns the
run-time module that results: the meta declarations removed, and the
declarations that splices and deriving handlers generated inserted where they
were requested. The generated declarations are then checked like
hand-written ones; a diagnostic in one names both the generator and the site
it was spliced at (`MetaExpansion.locate`).

Phase separation follows a fixed rule. The meta phase sees the meta
declarations, the meta-phase library, and every index sort and family of the
module whose declaration depends only on phase-one data. The run-time phase
never sees a meta declaration: a run-time declaration that names one is
refused with the code ``qiec-phase``.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Protocol, TypeGuard
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property
from pathlib import Path

import didactic.api as dx
import torch

import quivers.dsl.qiec_lowering as lowering
from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl.ast_nodes import Module, Statement
from quivers.dsl.ast_nodes.declarations import DeductionDecl, SyntaxDecl
from quivers.dsl.ast_nodes.deduction_parts import RuleAssertion
from quivers.dsl.ast_nodes.rows import QiecRecordDecl
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprCall,
    LetExprLambda,
    LetExprNode,
    LetExprVar,
)
from quivers.dsl.ast_nodes.meta import (
    META_STATEMENT_TYPES,
    DerivingDecl,
    MetaDecl,
    SpliceDecl,
    StaticAssertDecl,
)
from quivers.dsl.ast_nodes.qiec import (
    DerivingClass,
    QiecBinder,
    QiecBindComputation,
    QiecCallComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecEffectBinder,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecEffectRow,
    QiecFamilyDecl,
    QiecHandleComputation,
    QiecHandlerApplication,
    QiecIndexBinder,
    QiecIndexDecl,
    QiecIndexLiteral,
    QiecLocalBinding,
    QiecReturnComputation,
    QiecStaticArgument,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeName,
    QiecUserIndexSort,
    QiecValueParameter,
)
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.let_expr_traversal import map_let_expr
from quivers.dsl.meta.library import (
    LIBRARY_DIRECTORY,
    MetaLibrary,
    declared_names,
    meta_library,
)
from quivers.dsl.meta.provenance import (
    GeneratedDeclaration,
    MetaProvenance,
    canonical_syntax,
    provenance_digest,
)
from quivers.dsl.meta.reflect import (
    ReflectionError,
    describe_family,
    read_declarations,
    syn_type,
    syn_type_of_kernel,
)
from quivers.dsl.meta.rule_sets import reflect_rules
from quivers.dsl.meta.universe import MetaUniverse, MetaValueError
from quivers.dsl.compiler._deduction_presentation import DeductionPresentationError
from quivers.dsl.compiler.structural import constant_type_expressions
from quivers.dsl._postulates import postulated
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
import quivers.dsl.lexical.expand as lexical_expansion
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.notation.elaborate import expand_notation
from quivers.dsl.notation.rendering import SHOW_MEMBER, shown_value
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.canonical import BUILTIN_TYPE_CONSTRUCTORS
from quivers.qiec.content_hash import CoreJson, tagged_digest
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import EvaluationError, Evaluator, RuntimeConstructor
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.totality import TotalityError, prove_total
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    MODULE_SEPARATOR,
    local_segment,
    member_name,
    source_spelling,
    split_member,
)
from quivers.dsl.spaces import VALUE_TYPES
from quivers.qiec.serialization import exported, loads
from quivers.qiec.terms import (
    Bind,
    Call,
    Computation,
    Handle,
    PrimitiveApplication,
    Return,
)
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.types import (
    EqualityType,
    FunctionType,
    RecordType,
    StaticArgument,
    TypeApplication,
    VariantType,
    render_static,
)


META_FUEL = 20_000_000
"""The reference-machine steps one meta evaluation may take."""

PRIMITIVE_TYPE_NAMES = frozenset({"Unit", "Bool", "Int", "Real", "String", "LogWeight"})
"""The type names every phase knows without a declaration."""

_DECLARATION_RESULT = "SynDecl"
_SEQUENCE = "Seq"


class StaticAssertion(dx.Model):
    """The outcome of one ``static assert``.

    Parameters
    ----------
    source
        The asserted condition as written.
    line
        The assertion's 1-based source line.
    col
        The assertion's 0-based source column.
    holds
        Whether the condition evaluated to ``true``.
    """

    source: str
    line: int
    col: int
    holds: bool


class MetaExpansion(ValueModel):
    """The run-time module that remains once the meta phase has run.

    Parameters
    ----------
    module
        The run-time module: the source's run-time declarations, their
        deriving clauses discharged, with the generated declarations spliced
        in where they were requested. It has no meta phase of its own.
    generated
        Every generated declaration, in splice order.
    assertions
        Every static assertion, each of which held.
    """

    module: Module = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    generated: tuple[GeneratedDeclaration, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    assertions: tuple[StaticAssertion, ...] = ()

    def locate(self, error: QiecDiagnosticError) -> QiecDiagnosticError:
        """Name the generator of a generated declaration a diagnostic is in.

        Parameters
        ----------
        error : QiecDiagnosticError
            A diagnostic from checking the run-time module.

        Returns
        -------
        QiecDiagnosticError
            The same diagnostic when it is not located at a splice site;
            otherwise a diagnostic at the site whose message also names the
            generator and its location, and the generated declarations.
        """
        sites = [
            item
            for item in self.generated
            if (item.provenance.site_line, item.provenance.site_col)
            == (error.line, error.column)
        ]
        if not sites:
            return error
        origin = sites[0].provenance
        names = ", ".join(item.name for item in sites)
        return QiecDiagnosticError(
            f"{error.message} (in the declaration{'s' if len(sites) > 1 else ''} "
            f"{names} generated by {origin.generator} at line "
            f"{origin.generator_line}, col {origin.generator_col}, "
            f"spliced at line {origin.site_line}, col {origin.site_col})",
            code=error.code,
            file=error.file,
            line=error.line,
            column=error.column,
            program=error.program,
        )


class _DerivingRequest(dx.Model):
    """One class to derive for one family, with the site that asked for it.

    Parameters
    ----------
    item
        The class, its static arguments, and its ``via`` computations.
    family
        The family's name, or ``None`` for a deduction's item family.
    deduction
        The deduction whose item family is meant, or ``None``.
    shown
        How diagnostics name the family, or ``None`` to name it by its
        dotted source spelling.
    sorts
        The families of the other sorts, when the family is the item family
        of a many-sorted deduction or signature.
    implied
        Whether the request is for one of those families, made by a clause
        that names the item family.
    line
        The source line of the class in its clause.
    col
        The source column of the class in its clause.
    anchor
        The position, among the module's statements, of the statement after
        which the derived declarations are placed.
    """

    item: DerivingClass
    family: str | None = None
    deduction: str | None = None
    shown: str | None = None
    sorts: tuple[str, ...] = ()
    implied: bool = False
    line: int
    col: int
    anchor: int


class _Families(ValueModel):
    """The families of the run-time declarations, for describing them.

    Parameters
    ----------
    families
        Each family by name, with its constructors, in declaration order. The
        item family of a deduction precedes the families of its other sorts.
    deduction_items
        Each deduction's name mapped to its item family's name.
    computations
        The computations the run-time declarations generate, such as a
        signature sort's ``Sig.S.show``, by name.
    """

    families: Mapping[str, tuple[FamilyDecl, tuple[ConstructorDecl, ...]]] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    deduction_items: Mapping[str, str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computations: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def has_meta_surface(module: Module) -> bool:
    """Whether a module has anything for the meta phase to do.

    Parameters
    ----------
    module : Module
        The parsed module.

    Returns
    -------
    bool
        True when it has a meta declaration, a static assertion (of its own
        or in a deduction), a splice, or a deriving clause.
    """
    return any(
        isinstance(statement, META_STATEMENT_TYPES)
        or (
            isinstance(statement, QiecFamilyDecl | DeductionDecl) and statement.deriving
        )
        or (isinstance(statement, DeductionDecl) and statement.assertions)
        for statement in module.statements
    )


def library_name_clashes(
    module: Module,
) -> tuple[tuple[QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl, str], ...]:
    """The declarations of a module that reuse a name of the meta library.

    A module with a meta phase has the library in scope, so there a meta
    declaration, or a run-time family or index sort, may not take one of
    its names. A module without one never reads the library.

    Parameters
    ----------
    module : Module
        The module, its imports interpreted into it.

    Returns
    -------
    tuple[tuple[QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl, str], ...]
        Each such declaration with the first name it reuses, the meta
        declarations before the run-time ones; empty for a module without
        a meta phase.
    """
    if not has_meta_surface(module):
        return ()
    declared = (
        *(
            statement.declaration
            for statement in module.statements
            if isinstance(statement, MetaDecl)
        ),
        *(
            statement
            for statement in module.statements
            if isinstance(statement, QiecFamilyDecl | QiecIndexDecl)
        ),
    )
    names = meta_library().names
    return tuple(
        (declaration, clash[0])
        for declaration in declared
        if isinstance(declaration, QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl)
        and (clash := sorted(set(declared_names(declaration)) & names))
    )


def expand_meta(module: Module, *, module_name: str, file_path: str) -> MetaExpansion:
    """Run the meta phase of a parsed module.

    The module's quotations are elaborated through its notations first
    ([`expand_notation`][quivers.dsl.notation.elaborate.expand_notation]),
    so meta code may quote terms, and the expanded module carries no
    notation statements.

    Parameters
    ----------
    module : Module
        The parsed module.
    module_name : str
        The module's name, from which the meta module's identities derive.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    MetaExpansion
        The run-time module, the generated declarations, and the
        assertions' outcomes.

    Raises
    ------
    QiecDiagnosticError
        If a meta declaration does not check, a run-time declaration names
        a meta declaration (``qiec-phase``), a name collides with the
        meta-phase library (``qiec-meta-name``), a static assertion is
        false (``qiec-static-assert``), a splice or deriving handler
        refuses or returns something other than declarations
        (``qiec-splice``, ``qiec-deriving``), or a meta evaluation fails.
    """
    try:
        module = compose_deductions(module, file_path=file_path)
    except CompositionError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-deduction",
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    try:
        module = lexical_expansion.expand_lexical(
            module, module_name=module_name, file_path=file_path
        ).module
    except LexicalError as error:
        raise QiecDiagnosticError(
            error.message,
            code=LexicalError.code,
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    if not has_meta_surface(module):
        return MetaExpansion(module=module)
    module = expand_notation(module, file_path=file_path)
    return _MetaPhase(module, module_name=module_name, file_path=file_path).run()


class _MetaPhase:
    """One run of the meta phase over one module.

    Parameters
    ----------
    module : Module
        The parsed module.
    module_name : str
        The module's name.
    file_path : str
        The path recorded on diagnostics.
    library : MetaLibrary or None
        The library whose declarations are in scope; the one
        `meta_library` reads when ``None``.
    generating : tuple[str, ...]
        The library families whose instances this run belongs to the
        generation of, outermost first; empty for a user's module.
    """

    def __init__(
        self,
        module: Module,
        *,
        module_name: str,
        file_path: str,
        library: MetaLibrary | None = None,
        generating: tuple[str, ...] = (),
    ) -> None:
        self.source = module
        self.module_name = module_name
        self.file_path = file_path
        self.library: MetaLibrary = meta_library() if library is None else library
        self.generating = generating
        self.meta_declarations = tuple(
            statement.declaration
            for statement in module.statements
            if isinstance(statement, MetaDecl)
            and isinstance(
                statement.declaration,
                QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl,
            )
        )
        self.assertions = tuple(
            statement
            for statement in module.statements
            if isinstance(statement, StaticAssertDecl)
        )
        self.splices = tuple(
            statement
            for statement in module.statements
            if isinstance(statement, SpliceDecl)
        )
        self.obligations = tuple(
            (statement, assertion)
            for statement in module.statements
            if isinstance(statement, DeductionDecl)
            for assertion in statement.assertions
        )
        self.requests = _deriving_requests(module.statements)
        self.runtime = tuple(
            statement
            for statement in module.statements
            if not isinstance(statement, META_STATEMENT_TYPES)
        )
        self.meta_positions = {
            statement.declaration.name: (statement.line, statement.col)
            for statement in module.statements
            if isinstance(statement, MetaDecl)
            and isinstance(statement.declaration, QiecComputationDecl)
        }
        self._membership_handlers: dict[str, bool] = {}
        self.meta_computations = {
            declaration.name: declaration
            for declaration in (*self.meta_declarations, *self.library.statements)
            if isinstance(declaration, QiecComputationDecl)
        }
        self.requests = self._per_sort(self.requests)
        self.generated_requests = self._generated_requests()
        self._taken = _authored_names(module) | self.library.names
        # per request: the names a membership-only handler asked about and
        # whether each was present, or None for a handler that reads the
        # instance names otherwise
        self._queried: dict[int, dict[str, bool] | None] = {}
        self._serial = 0
        self._outcomes: set[str] = set()
        # per meta computation: the computations its body calls, read once
        self._callees: dict[str, tuple[str, ...]] = {}

    def _per_sort(
        self, requests: tuple[_DerivingRequest, ...]
    ) -> tuple[_DerivingRequest, ...]:
        """The requests, a class of a many-sorted deduction asked for at each sort.

        A handler over the sorts (`_is_many_sorted_handler`) derives for all of
        them at once. Any other class is derived for the item family and then
        for the family of each other sort.

        Parameters
        ----------
        requests : tuple[_DerivingRequest, ...]
            The module's requests, in source order.

        Returns
        -------
        tuple[_DerivingRequest, ...]
            The requests, each followed by those it implies.
        """
        expanded: list[_DerivingRequest] = []
        for request in requests:
            expanded.append(request)
            if self._is_many_sorted_handler(request.item.name):
                continue
            expanded.extend(
                request.with_(
                    family=sort, deduction=None, shown=None, sorts=(), implied=True
                )
                for sort in request.sorts
            )
        return tuple(expanded)

    def _generated_requests(self) -> dict[str, _DerivingRequest]:
        """The instances at deductions' families the module's requests may need.

        A field of a family may have the type of a family a deduction
        generates, as ``D.Item``. No declaration of that family is written,
        and under a module parameter the deduction is only known by its
        bound, so an instance at it is derived with the instance that calls
        it (`_called_instances`), by the class's own handler. A clause that
        names the family, or a computation the module declares, is that
        instance instead. A class with static arguments or ``via``
        computations is asked for by its clause alone, since another choice
        of them is another instance.

        Returns
        -------
        dict[str, _DerivingRequest]
            A request per class the module derives and generated family a
            declaration writes as a type, by the instance's name; each at
            the site of the first clause of the class.
        """
        declaring = tuple(
            statement
            for statement in self.runtime
            if isinstance(statement, QiecFamilyDecl | DeductionDecl)
        )
        written = lowering.written_type_names(Module(statements=declaring))
        deductions = tuple(
            statement.name + MEMBER_SEPARATOR
            for statement in declaring
            if isinstance(statement, DeductionDecl)
        )
        generated = tuple(
            name
            for name in sorted(written)
            if name.startswith(deductions) or name in self.source.deduction_families
        )
        asked = {
            member_name(
                request.family
                if request.family is not None
                else member_name(request.deduction, "Item"),
                _method(request.item.name),
            )
            for request in self.requests
            if request.family is not None or request.deduction is not None
        } | {
            statement.name
            for statement in self.runtime
            if isinstance(statement, QiecComputationDecl)
        }
        found: dict[str, _DerivingRequest] = {}
        for request in self.requests:
            if (
                request.item.static_arguments
                or request.item.morphisms
                or request.item.name not in self.meta_computations
                or self._is_group_handler(request.item.name)
            ):
                continue
            for family in generated:
                instance = member_name(family, _method(request.item.name))
                if instance not in asked:
                    found.setdefault(
                        instance,
                        request.with_(family=family, deduction=None, shown=None),
                    )
        return found

    def _called_instances(
        self,
        produced: Sequence[GeneratedDeclaration],
        families: _Families,
        placed: set[str],
    ) -> list[_DerivingRequest]:
        """The requests of `_generated_requests` that derived declarations call.

        Parameters
        ----------
        produced : Sequence[GeneratedDeclaration]
            The declarations of one derivation.
        families : _Families
            Every family of the run-time declarations.
        placed : set[str]
            The instances already asked for; the ones returned are added.

        Returns
        -------
        list[_DerivingRequest]
            Each request whose instance the declarations call and no
            earlier derivation called.
        """
        called: list[_DerivingRequest] = []
        for item in produced:
            for node in _nodes(item.statement):
                name = _called_name(node)
                if (
                    name is None
                    or name in placed
                    or name in families.computations
                    or name not in self.generated_requests
                ):
                    continue
                placed.add(name)
                called.append(self.generated_requests[name])
        return called

    # ------------------------------------------------------------------
    # driver
    # ------------------------------------------------------------------

    def run(self) -> MetaExpansion:
        """Check and evaluate the meta phase and splice what it generates.

        Returns
        -------
        MetaExpansion
            The expansion.
        """
        self._check_names()
        self._check_phase()
        phase_one = self._phase_one_data()
        kept, complete = self._kept_derivations(phase_one)
        placed: dict[int, list[GeneratedDeclaration]] = {}
        if (
            complete
            and not self.assertions
            and not self.obligations
            and self._own_code_checked(phase_one)
        ):
            self._place_derivations(
                placed, self._declared_families, lambda request: kept[id(request)]
            )
            return self._splice_generated(placed, ())
        wrappers: list[QiecComputationDecl] = []
        assertion_wrappers = [self._assertion_wrapper(item) for item in self.assertions]
        splice_wrappers = [self._splice_wrapper(item) for item in self.splices]
        deriving_wrappers = {
            id(item): self._deriving_wrapper(item)
            for item in (*self.requests, *self.generated_requests.values())
            if not complete and id(item) not in kept
        }
        obligation_wrappers = [
            self._obligation_wrapper(item) for _, item in self.obligations
        ]
        wrappers.extend(assertion_wrappers)
        wrappers.extend(obligation_wrappers)
        wrappers.extend(splice_wrappers)
        wrappers.extend(deriving_wrappers.values())
        module_part = (*phase_one, *self.meta_declarations, *wrappers)
        meta_module = Module(
            statements=(*self._library_part(module_part), *module_part)
        )
        checked = _check_meta_module(meta_module, file_path=self.file_path)
        self._keep_own_check(phase_one)
        universe = MetaUniverse(checked)
        outcomes = tuple(
            self._assert(checked, universe, item, wrapper)
            for item, wrapper in zip(self.assertions, assertion_wrappers, strict=True)
        )
        for (deduction, item), wrapper in zip(
            self.obligations, obligation_wrappers, strict=True
        ):
            self._oblige(checked, universe, deduction, item, wrapper)
        splice_positions = [
            position
            for position, statement in enumerate(self.source.statements)
            if isinstance(statement, SpliceDecl)
        ]
        for position, item, wrapper in zip(
            splice_positions, self.splices, splice_wrappers, strict=True
        ):
            produced = self._splice(checked, universe, item, wrapper, position)
            placed.setdefault(position, []).extend(produced)
        if self.requests:
            spliced: dict[str, Statement] = {}
            for items in placed.values():
                for item in items:
                    if not isinstance(item.statement, TestDecl):
                        spliced.setdefault(item.name, item.statement)
            families = (
                self._requested_families(tuple(spliced.values()))
                if spliced
                else self._declared_families
            )

            def produce(request: _DerivingRequest) -> list[GeneratedDeclaration]:
                """The derivation kept for a request, or one made and kept now."""
                if id(request) in kept:
                    return kept[id(request)]
                wrapper = deriving_wrappers[id(request)]
                produced = self._derive(checked, universe, request, wrapper, families)
                if not self.splices:
                    self._keep_derivation(request, produced, families, phase_one)
                return produced

            self._place_derivations(placed, families, produce)
        return self._splice_generated(placed, outcomes)

    def _place_derivations(
        self,
        placed: dict[int, list[GeneratedDeclaration]],
        families: _Families,
        produce: Callable[[_DerivingRequest], list[GeneratedDeclaration]],
    ) -> None:
        """Place the derivation of each request, and of each one those call.

        Parameters
        ----------
        placed : dict[int, list[GeneratedDeclaration]]
            The declarations generated for each anchor; extended here.
        families : _Families
            Every family the run-time declarations declare or generate.
        produce : Callable[[_DerivingRequest], list[GeneratedDeclaration]]
            The declarations a request derives.

        Raises
        ------
        QiecDiagnosticError
            If a request asks for an instance there is
            (`_already_derived`), or a derivation is refused.
        """
        pending = deque(self.requests)
        called: set[str] = set()
        while pending:
            request = pending.popleft()
            if self._already_derived(request, families):
                continue
            produced = produce(request)
            placed.setdefault(request.anchor, []).extend(produced)
            pending.extend(self._called_instances(produced, families, called))

    def _keep_derivation(
        self,
        request: _DerivingRequest,
        produced: Sequence[GeneratedDeclaration],
        families: _Families,
        phase_one: tuple[Statement, ...],
    ) -> None:
        """Keep a derivation for a later meta phase to read.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        produced : Sequence[GeneratedDeclaration]
            The declarations derived.
        families : _Families
            Every family of the run-time declarations.
        phase_one : tuple[Statement, ...]
            The module's phase-one data.
        """
        payload = _encode_derivation(request, produced, self._queried.get(id(request)))
        persistence = _LIBRARY_STORE.get()
        if persistence is None:
            _remember(
                _DERIVED,
                self._derivation_key(request, families, phase_one, _IN_PROCESS),
                payload,
            )
            return
        store, engine = persistence
        store.put(
            DERIVATION_NAMESPACE,
            self._derivation_key(request, families, phase_one, engine),
            payload,
            label=f"deriving {request.item.name} for "
            f"{self._target_family(request, families)}",
        )

    def _splice_generated(
        self,
        placed: Mapping[int, Sequence[GeneratedDeclaration]],
        outcomes: tuple[StaticAssertion, ...],
    ) -> MetaExpansion:
        """Place generated declarations after the statements that asked.

        Parameters
        ----------
        placed : Mapping[int, Sequence[GeneratedDeclaration]]
            The declarations generated for each statement position.
        outcomes : tuple[StaticAssertion, ...]
            The static assertions' outcomes.

        Returns
        -------
        MetaExpansion
            The run-time module with the generated declarations spliced.

        Raises
        ------
        QiecDiagnosticError
            If two generators produce different declarations of one name.
        """
        generated: list[GeneratedDeclaration] = []
        statements: list[Statement] = []
        tests: list[TestDecl] = list(self.source.tests)
        seen: dict[str, GeneratedDeclaration] = {}
        library = meta_library().computations
        for position, statement in enumerate(self.source.statements):
            if isinstance(statement, DeductionDecl):
                statements.append(statement.with_(deriving=(), assertions=()))
            elif isinstance(statement, QiecFamilyDecl):
                statements.append(statement.with_(deriving=()))
            elif not isinstance(statement, META_STATEMENT_TYPES):
                statements.append(statement)
            for item in placed.get(position, ()):
                earlier = seen.get(item.name)
                if earlier is not None:
                    if canonical_syntax(earlier.statement) == canonical_syntax(
                        item.statement
                    ):
                        continue
                    raise self._fail(
                        f"{item.provenance.generator} generated {item.name!r}, which "
                        f"differs from the {item.name!r} that "
                        f"{earlier.provenance.generator} generated at line "
                        f"{earlier.provenance.site_line}, col "
                        f"{earlier.provenance.site_col}",
                        code="qiec-meta-name",
                        line=item.provenance.site_line,
                        col=item.provenance.site_col,
                    )
                seen[item.name] = item
                if (
                    isinstance(item.statement, QiecComputationDecl)
                    and item.provenance.generator in library
                    and _at_a_builtin_type(item.name)
                ):
                    item = item.with_(statement=item.statement.with_(of_prelude=True))
                generated.append(item)
                if isinstance(item.statement, TestDecl):
                    tests.append(item.statement)
                else:
                    statements.append(item.statement)
        return MetaExpansion(
            module=self.source.with_(
                statements=tuple(statements),
                tests=tuple(tests),
                abstract=(
                    *self.source.abstract,
                    *(
                        item.name
                        for item in generated
                        if self._stands_in(item.name)
                        and isinstance(item.statement, QiecComputationDecl)
                    ),
                ),
            ),
            generated=tuple(generated),
            assertions=outcomes,
        )

    def _position(self, name: str, declaration: QiecComputationDecl) -> tuple[int, int]:
        """Where a meta computation is declared.

        Parameters
        ----------
        name : str
            The computation.
        declaration : QiecComputationDecl
            Its declaration.

        Returns
        -------
        tuple[int, int]
            The line and column of its ``meta`` statement, or of the
            declaration itself for a library computation.
        """
        return self.meta_positions.get(name, (declaration.line, declaration.col))

    def _library_part(self, module_part: Sequence[Statement]) -> tuple[Statement, ...]:
        """The library declarations a meta module needs.

        Every library declaration other than a computation is kept, since
        the prelude's families, effect instance, and handler are the
        vocabulary of the meta phase. A library computation is kept when
        the module's own meta code reaches it through calls, and an instance
        that a library family derives is generated when it is reached.

        Parameters
        ----------
        module_part : Sequence[Statement]
            The module's phase-one data, meta declarations, and the
            computations the meta phase evaluates.

        Returns
        -------
        tuple[Statement, ...]
            The library declarations, in library order.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-deriving`` if the code that generates a
            library instance calls that instance.
        """
        computations = {
            statement.name: statement
            for statement in self.library.statements
            if isinstance(statement, QiecComputationDecl)
        }
        reached_from: dict[str, str] = {}
        derived = {
            member_name(family.name, _method(item.name)): family
            for family in self.library.deriving
            for item in family.deriving
        }
        generated: list[QiecComputationDecl] = []
        reached: set[str] = set()
        pending = [
            name
            for statement in module_part
            for node in _nodes(statement)
            if (name := _called_name(node)) is not None
        ]
        while pending:
            name = pending.pop()
            if name in derived and name not in computations:
                family = derived[name]
                if family.name in self.generating:
                    raise self._generation_cycle(family, name, reached_from)
                instances = _library_instances(family, self.library, self.generating)
                generated.extend(instances)
                computations |= {instance.name: instance for instance in instances}
            if name in reached or name not in computations:
                continue
            reached.add(name)
            for node in _nodes(computations[name]):
                called = _called_name(node)
                if called is not None:
                    reached_from.setdefault(called, name)
                    pending.append(called)
        return tuple(
            statement
            for statement in (*self.library.statements, *generated)
            if not isinstance(statement, QiecComputationDecl)
            or statement.name in reached
        )

    def _generation_cycle(
        self, family: QiecFamilyDecl, name: str, reached_from: Mapping[str, str]
    ) -> QiecDiagnosticError:
        """Refuse a library instance that its own generation calls.

        Parameters
        ----------
        family : QiecFamilyDecl
            The library family being derived for.
        name : str
            The instance the generating code calls.
        reached_from : Mapping[str, str]
            For each library computation reached so far, one that calls it.

        Returns
        -------
        QiecDiagnosticError
            The diagnostic, which writes the calls from the handler to the
            instance.
        """
        calls = [name]
        while (caller := reached_from.get(calls[-1])) is not None:
            if caller in calls:
                break
            calls.append(caller)
        families = " and ".join(self.generating)
        return self._fail(
            f"generating the instances of the library's {families} calls {name}, "
            f"which that generation declares: {' calls '.join(reversed(calls))}; "
            f"write the recursion of {calls[1] if len(calls) > 1 else 'the handler'} "
            "with a case",
            code="qiec-deriving",
            line=family.line,
            col=family.col,
        )

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------

    def _fail(
        self, message: str, *, code: str, line: int, col: int
    ) -> QiecDiagnosticError:
        """Build a meta-phase diagnostic.

        Parameters
        ----------
        message : str
            The description.
        code : str
            The stable code.
        line : int
            The 1-based source line.
        col : int
            The 0-based source column.

        Returns
        -------
        QiecDiagnosticError
            The diagnostic, for the caller to raise.
        """
        return QiecDiagnosticError(
            message, code=code, file=self.file_path, line=line, column=col
        )

    def _fresh(self, base: str) -> str:
        """A computation name no source or library declaration uses.

        Parameters
        ----------
        base : str
            The name's stem.

        Returns
        -------
        str
            ``__meta_<base>_<n>`` for the first unused ``n``.
        """
        while True:
            name = f"__meta_{base}_{self._serial}"
            self._serial += 1
            if name not in self._taken:
                self._taken = self._taken | {name}
                return name

    # ------------------------------------------------------------------
    # names and phases
    # ------------------------------------------------------------------

    def _check_names(self) -> None:
        """Refuse a module declaration that reuses a meta-library name.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-meta-name`` naming the declaration.
        """
        for declaration, name in library_name_clashes(self.source):
            raise self._fail(
                f"{name!r} is declared by the meta-phase library, which "
                "every module with meta declarations has in scope; rename it",
                code="qiec-meta-name",
                line=declaration.line,
                col=declaration.col,
            )

    def _check_phase(self) -> None:
        """Refuse a run-time declaration that names a meta declaration.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-phase``, at the first reference.
        """
        meta_only = {
            name: declaration
            for declaration in self.meta_declarations
            for name in declared_names(declaration)
        }
        if not meta_only:
            return
        for statement in self.runtime:
            if isinstance(statement, DeductionDecl):
                # its static assertions are evaluated here, not at run time
                statement = statement.with_(assertions=())
            for node in _nodes(statement):
                name = _referenced_name(node)
                if name is None or name not in meta_only:
                    continue
                declaration = meta_only[name]
                module, separator, member = name.rpartition(MODULE_SEPARATOR)
                origin = (
                    f"{member!r} of module {module} is reached only through a "
                    "meta import"
                    if separator
                    else f"{name!r} is a meta declaration (line {declaration.line})"
                )
                raise self._fail(
                    f"{origin} and exists only while the module is checked; "
                    "run-time code cannot depend on meta code",
                    code="qiec-phase",
                    line=_node_line(node, _node_line(statement, 0)),
                    col=_node_col(node, _node_col(statement, 0)),
                )

    def _phase_one_data(self) -> tuple[Statement, ...]:
        """The module's index sorts, signatures, and families of the meta phase.

        Every index sort is in the meta phase, and so is every signature
        (``syntax``) whose constants hold values of the meta phase's types,
        so meta code builds and compares terms of a signature's sorts
        as run-time code does, and each meta-phase family's ``show``
        instance comes along (`_show_instances`). A family belongs to the meta phase when every
        type its constructors mention is a primitive, a builtin type
        constructor, one of its own binders, an index sort, a signature's
        sort, or another family of the meta phase. A
        family that mentions a generated family, which exists only once
        its generating declaration is checked, stays at run time.

        Returns
        -------
        tuple[Statement, ...]
            The index declarations, the signatures and notations, and the
            families of the meta phase, in source order.
        """
        indices = tuple(s for s in self.runtime if isinstance(s, QiecIndexDecl))
        syntaxes = tuple(s for s in self.runtime if isinstance(s, SyntaxDecl))
        families = {s.name: s for s in self.runtime if isinstance(s, QiecFamilyDecl)}
        known = (
            PRIMITIVE_TYPE_NAMES
            | frozenset(BUILTIN_TYPE_CONSTRUCTORS)
            | frozenset(declaration.name for declaration in indices)
            | frozenset(
                statement.name
                for statement in (*self.meta_declarations, *self.library.statements)
                if isinstance(statement, QiecFamilyDecl | QiecIndexDecl)
            )
        )
        constants = {
            declaration.name: frozenset().union(
                *map(_type_names, constant_type_expressions(declaration).values())
            )
            for declaration in syntaxes
        }
        admitted: set[str] = set()
        sorts: frozenset[str] = frozenset()
        signatures: set[str] = set()
        changed = True
        while changed:
            changed = False
            for declaration in syntaxes:
                if declaration.name in signatures:
                    continue
                if constants[declaration.name] <= (known | admitted | sorts):
                    signatures.add(declaration.name)
                    sorts |= {
                        member_name(declaration.name, sort.name)
                        for sort in declaration.sorts
                    }
                    changed = True
            for name, family in families.items():
                if name in admitted:
                    continue
                binders = _binder_names((*family.parameters, *family.indices))
                needed = _type_names(family) - binders - {name}
                for constructor in family.constructors:
                    needed -= _binder_names(constructor.binders)
                if needed <= (known | admitted | sorts):
                    admitted.add(name)
                    changed = True
        return (
            *indices,
            *(s for s in syntaxes if s.name in signatures),
            *(
                family.with_(deriving=())
                for family in families.values()
                if family.name in admitted
            ),
            *self._show_instances(frozenset(admitted) | sorts),
        )

    def _show_instances(
        self, families: frozenset[str]
    ) -> tuple[QiecComputationDecl, ...]:
        """The run-time ``show`` instances of meta-phase families.

        A family's ``show`` computation (hand-written, or a signature sort's
        printer through the module's open notations) accompanies the family
        into the meta phase together with the computations it calls, so a
        meta value is printed the way the module prints it.

        Parameters
        ----------
        families : frozenset[str]
            The families of the meta phase.

        Returns
        -------
        tuple[QiecComputationDecl, ...]
            The instances and the computations they reach, in source order.
        """
        computations = {
            statement.name: statement
            for statement in self.runtime
            if isinstance(statement, QiecComputationDecl)
        }
        reached: set[str] = set()
        pending = [
            name
            for family in families
            if (name := member_name(family, SHOW_MEMBER)) in computations
        ]
        while pending:
            name = pending.pop()
            if name in reached:
                continue
            reached.add(name)
            pending.extend(
                callee
                for node in _nodes(computations[name])
                if (callee := _called_name(node)) is not None and callee in computations
            )
        return tuple(
            declaration for name, declaration in computations.items() if name in reached
        )

    # ------------------------------------------------------------------
    # descriptions
    # ------------------------------------------------------------------

    @cached_property
    def _declared_families(self) -> _Families:
        """The families the module declares, without those a splice generates.

        Returns
        -------
        _Families
            What `_requested_families` returns for no spliced declaration,
            which both the lookup of kept derivations and the derivations
            themselves read.
        """
        return self._requested_families(())

    def _requested_families(self, spliced: tuple[Statement, ...]) -> _Families:
        """Declare the run-time declarations far enough to describe families.

        Parameters
        ----------
        spliced : tuple[Statement, ...]
            Declarations generated by explicit splices. An authored family can
            refer to a family produced by one of these splices.

        Returns
        -------
        _Families
            Every family the run-time declarations declare or generate, by
            name, with its constructors, and each deduction's item family.
        """
        statements = tuple(
            statement.with_(deriving=())
            if isinstance(statement, QiecFamilyDecl | DeductionDecl)
            else statement
            for statement in (*self.runtime, *spliced)
        )
        declared = lowering.declared_families(
            self.source.with_(statements=statements),
            module_name=self.module_name,
            file_path=self.file_path,
            derived_instances=frozenset(
                member_name(request.family, _method(request.item.name))
                for request in self.requests
                if request.family is not None
            ),
            members=tuple(
                dict.fromkeys(
                    request.family
                    for request in self.requests
                    if request.family is not None
                )
            ),
        )
        by_family: dict[FamilyId, list[ConstructorDecl]] = {}
        for constructor in declared.constructors:
            by_family.setdefault(constructor.family, []).append(constructor)
        described = {
            family.name: (family, tuple(by_family.get(family.id, ())))
            for family in declared.families
        }
        order = list(described)
        for statement in self.runtime:
            if not isinstance(statement, DeductionDecl) or not statement.declared_sorts:
                continue
            # The sorts of a deduction are `Item` and then its declared ones,
            # whose families stand before the deduction that holds them.
            item = declared.deduction_items[statement.name]
            order.remove(item)
            order.insert(order.index(statement.declared_sorts[0].family), item)
        return _Families(
            families={name: described[name] for name in order},
            deduction_items=dict(declared.deduction_items),
            computations=frozenset(declared.computations),
        )

    # ------------------------------------------------------------------
    # wrappers
    # ------------------------------------------------------------------

    def _lift(
        self, value: LetExprNode, line: int, col: int
    ) -> tuple[list[tuple[str, LetExprCall]], LetExprNode]:
        """Lift the meta-computation calls out of a value.

        Parameters
        ----------
        value : LetExprNode
            The value, which may call meta computations.
        line : int
            The line the lifted binders carry.
        col : int
            The column the lifted binders carry.

        Returns
        -------
        tuple[list[tuple[str, LetExprCall]], LetExprNode]
            The calls in evaluation order, each with the fresh local it
            binds, and the value with every lifted call replaced by its
            local.
        """
        lifted: list[tuple[str, LetExprCall]] = []

        def transform(node: LetExprNode) -> LetExprNode:
            if isinstance(node, LetExprCall) and node.func in self.meta_computations:
                local = self._fresh("value")
                lifted.append((local, node))
                return LetExprVar(name=local, line=node.line, col=node.col)
            return node

        rewritten = map_let_expr(
            value,
            transform,
            descend=lambda node: not isinstance(node, LetExprLambda),
        )
        return lifted, rewritten

    def _with_lifted(
        self,
        lifted: Sequence[tuple[str, LetExprCall]],
        body: QiecComputation,
        line: int,
        col: int,
    ) -> QiecComputation:
        """Bind lifted calls in order ahead of a body.

        Parameters
        ----------
        lifted : Sequence[tuple[str, LetExprCall]]
            The calls and their locals.
        body : QiecComputation
            What runs once they are bound.
        line : int
            The line the binds carry.
        col : int
            The column the binds carry.

        Returns
        -------
        QiecComputation
            The body under the binds.
        """
        for local, call in reversed(lifted):
            body = QiecBindComputation(
                binder=QiecLocalBinding(name=local, line=line, col=col),
                first=QiecCallComputation(
                    callee=call.func, arguments=call.args, line=call.line, col=call.col
                ),
                then=body,
                line=line,
                col=col,
            )
        return body

    def _wrapper(
        self,
        base: str,
        result: QiecTypeExpr,
        body: QiecComputation,
        callees: Iterable[str],
        *,
        line: int,
        col: int,
        parameters: tuple[QiecValueParameter, ...] = (),
    ) -> QiecComputationDecl:
        """The computation the meta phase evaluates for one request.

        When a meta computation the body calls may refuse, through the
        library's ``refusal`` instance, the body is handled by the library's
        ``outcome_of`` handler and the computation answers ``Outcome[R]``;
        otherwise it answers ``R`` itself.

        Parameters
        ----------
        base : str
            The stem of the computation's fresh name.
        result : QiecTypeExpr
            The body's result type ``R``.
        body : QiecComputation
            The body.
        callees : Iterable[str]
            The meta computations the body calls.
        line : int
            The request's line.
        col : int
            The request's column.
        parameters : tuple[QiecValueParameter, ...]
            The computation's value parameters.

        Returns
        -------
        QiecComputationDecl
            The computation.
        """
        name = self._fresh(base)
        refuses = any(
            entry.instance == "refusal"
            for callee in callees
            if (declaration := self.meta_computations.get(callee)) is not None
            for entry in declaration.effects.entries
        )
        if refuses:
            self._outcomes.add(name)
            result_type: QiecTypeExpr = _outcome_type(result, line, col)
            body = QiecHandleComputation(
                instance="refusal",
                handler=QiecHandlerApplication(
                    name="outcome_of", static_arguments=(result,), line=line, col=col
                ),
                body=body,
                line=line,
                col=col,
            )
        else:
            result_type = result
        return QiecComputationDecl(
            name=name,
            parameters=parameters,
            result_type=result_type,
            effects=QiecEffectRow(line=line, col=col),
            body=body,
            line=line,
            col=col,
        )

    def _assertion_wrapper(self, item: StaticAssertDecl) -> QiecComputationDecl:
        """The computation a static assertion evaluates.

        Parameters
        ----------
        item : StaticAssertDecl
            The assertion.

        Returns
        -------
        QiecComputationDecl
            ``define __meta_assert_n : Bool !{} = <condition>``.
        """
        lifted, condition = self._lift(item.condition, item.line, item.col)
        body = self._with_lifted(
            lifted,
            QiecReturnComputation(value=condition, line=item.line, col=item.col),
            item.line,
            item.col,
        )
        return self._wrapper(
            "assert",
            QiecTypeName(name="Bool", line=item.line, col=item.col),
            body,
            (call.func for _, call in lifted),
            line=item.line,
            col=item.col,
        )

    def _generator(self, name: str, line: int, col: int) -> QiecComputationDecl:
        """The meta computation a splice or deriving class names.

        Parameters
        ----------
        name : str
            The name.
        line : int
            The site's line.
        col : int
            The site's column.

        Returns
        -------
        QiecComputationDecl
            Its declaration.

        Raises
        ------
        QiecDiagnosticError
            If no meta computation has that name; a run-time computation of
            that name is named as such.
        """
        declaration = self.meta_computations.get(name)
        if declaration is not None:
            return declaration
        runtime = any(
            isinstance(statement, QiecComputationDecl) and statement.name == name
            for statement in self.runtime
        )
        detail = (
            f"{name!r} is a run-time computation; only meta computations run "
            "while the module is checked"
            if runtime
            else f"no meta computation is named {name!r}"
        )
        raise self._fail(detail, code="qiec-meta", line=line, col=col)

    def _selects_payloads(self, argument: LetExprNode) -> TypeGuard[LetExprCall]:
        """Recognize an unshadowed splice selector.

        Parameters
        ----------
        argument : LetExprNode
            A direct argument to the splice.

        Returns
        -------
        bool
            Whether the argument needs a checked header as input.
        """
        return (
            isinstance(argument, LetExprCall)
            and argument.func == "declared_payloads"
            and argument.func not in self.meta_computations
            and not any(
                isinstance(decl, QiecComputationDecl) and decl.name == argument.func
                for decl in self.runtime
            )
        )

    def _payload_argument(
        self,
        universe: MetaUniverse,
        position: int,
        argument: LetExprCall,
        dependencies: list[str],
    ) -> RuntimeConstructor:
        """Bind a direct splice selector before running its generator.

        Parameters
        ----------
        universe : MetaUniverse
            The checked meta families.
        position : int
            The position of the splice in the resolved module.
        argument : LetExprCall
            A declared_payloads call with two resolved names.
        dependencies : list[str]
            Receives the resolved header inputs for splice provenance.

        Returns
        -------
        RuntimeConstructor
            A value of type Seq[SynLabeled].

        Raises
        ------
        QiecDiagnosticError
            If either argument is computed or the prefix has no such header.
        """
        line, col = argument.line, argument.col
        args = argument.args
        if (
            argument.arg_names
            or len(args) != 2
            or not isinstance(args[0], LetExprVar)
            or not isinstance(args[1], LetExprVar)
        ):
            raise self._fail(
                "declared_payloads requires a computation name and an effect name",
                code="qiec-splice",
                line=line,
                col=col,
            )
        name, interface = args[0].name, args[1].name
        before = tuple(
            decl
            for decl in self.source.statements[:position]
            if not isinstance(decl, META_STATEMENT_TYPES)
        )
        subjects = [
            decl
            for decl in before
            if isinstance(decl, QiecComputationDecl) and decl.name == name
        ]
        if len(subjects) != 1:
            raise self._fail(
                "declared_payloads requires one preceding computation header",
                code="qiec-splice",
                line=line,
                col=col,
            )
        subject = subjects[0]
        fields = lowering.declared_payloads(
            Module(statements=before),
            subject,
            interface,
            module_name=self.module_name,
            file_path=self.file_path,
        )
        owners = {entry.instance for entry in subject.effects.entries}
        dependencies.append(
            canonical_syntax((subject.parameters, subject.result_type, subject.effects))
        )
        dependencies.extend(render_static(ty) for _, ty in fields)
        dependencies.extend(
            canonical_syntax(decl)
            for decl in before
            if (isinstance(decl, QiecEffectInstanceDecl) and decl.name in owners)
            or (isinstance(decl, QiecEffectDecl) and decl.name == interface)
        )
        labeled: list[RuntimeConstructor] = []
        for name, ty in fields:
            try:
                quoted = syn_type_of_kernel(universe, ty)
            except ReflectionError as error:
                raise self._fail(
                    f"the payload of {name!r}, {render_static(ty)}, has no quoted "
                    f"form a generated declaration can name: {error}",
                    code="qiec-splice",
                    line=line,
                    col=col,
                ) from error
            labeled.append(universe.make("LabeledType", (name, quoted)))
        return universe.seq(tuple(labeled), universe.family_type("SynLabeled"))

    def _splice_wrapper(self, item: SpliceDecl) -> QiecComputationDecl:
        """The computation a splice evaluates.

        Parameters
        ----------
        item : SpliceDecl
            The splice.

        Returns
        -------
        QiecComputationDecl
            A computation answering ``Outcome[R]`` for the generator's
            declared result ``R``.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-splice`` if the generator does not return
            quoted declarations.
        """
        generator = self._generator(item.generator, item.line, item.col)
        result = generator.result_type
        if not _is_declarations_type(result):
            raise self._fail(
                f"splice calls {item.generator!r}, which returns "
                f"{_render_type(result)}; a splice needs SynDecl or Seq[SynDecl]",
                code="qiec-splice",
                line=item.line,
                col=item.col,
            )
        lifted: list[tuple[str, LetExprCall]] = []
        arguments: list[LetExprNode] = []
        parameters: list[QiecValueParameter] = []
        for argument in item.arguments:
            if self._selects_payloads(argument):
                line, col = argument.line, argument.col
                parameter = QiecValueParameter(
                    name=self._fresh("payloads"),
                    type_expr=QiecTypeApplication(
                        constructor=_SEQUENCE,
                        static_arguments=(
                            QiecTypeName(name="SynLabeled", line=line, col=col),
                        ),
                        line=line,
                        col=col,
                    ),
                    line=line,
                    col=col,
                )
                parameters.append(parameter)
                arguments.append(
                    LetExprVar(
                        name=parameter.name, line=argument.line, col=argument.col
                    )
                )
                continue
            calls, rewritten = self._lift(argument, item.line, item.col)
            lifted.extend(calls)
            arguments.append(rewritten)
        local = self._fresh("result")
        body = self._with_lifted(
            lifted,
            QiecBindComputation(
                binder=QiecLocalBinding(name=local, line=item.line, col=item.col),
                first=QiecCallComputation(
                    callee=item.generator,
                    static_arguments=item.static_arguments,
                    arguments=tuple(arguments),
                    line=item.line,
                    col=item.col,
                ),
                then=QiecReturnComputation(
                    value=LetExprVar(name=local, line=item.line, col=item.col),
                    line=item.line,
                    col=item.col,
                ),
                line=item.line,
                col=item.col,
            ),
            item.line,
            item.col,
        )
        return self._wrapper(
            "splice",
            result,
            body,
            (item.generator, *(call.func for _, call in lifted)),
            line=item.line,
            col=item.col,
            parameters=tuple(parameters),
        )

    def _deriving_wrapper(self, request: _DerivingRequest) -> QiecComputationDecl:
        """The computation one deriving request evaluates.

        The wrapper takes the description, the available instances, and the
        class's quoted static arguments as parameters, evaluates the class's
        ``via`` computations, and calls the handler named by the class.

        Parameters
        ----------
        request : _DerivingRequest
            The request.

        Returns
        -------
        QiecComputationDecl
            ``define __meta_derive_n(desc : Desc, instances : Seq[String],
            t0 : SynType, ...) : Outcome[Seq[SynDecl]] !{}``, with
            ``desc : Seq[Desc]`` for a handler over a group, and with
            ``desc : Seq[Desc]`` and one ``ts : Seq[SynType]`` for a handler
            over the sorts of a deduction.
        """
        line, col = request.line, request.col
        handler = self._generator(request.item.name, line, col)
        for morphism in request.item.morphisms:
            self._generator(morphism, line, col)
        declarations = QiecTypeApplication(
            constructor=_SEQUENCE,
            static_arguments=(
                QiecTypeName(name=_DECLARATION_RESULT, line=line, col=col),
            ),
            line=line,
            col=col,
        )
        if not _is_declarations_type(handler.result_type) or isinstance(
            handler.result_type, QiecTypeName
        ):
            raise self._fail(
                f"deriving handler {request.item.name!r} returns "
                f"{_render_type(handler.result_type)}; a deriving handler returns "
                "Seq[SynDecl]",
                code="qiec-deriving",
                line=line,
                col=col,
            )
        description = self._fresh("description")
        instances = self._fresh("instances")
        sorted_targets = self._is_many_sorted_handler(request.item.name)
        statics = (
            [self._fresh("static")]
            if sorted_targets
            else [self._fresh("static") for _ in request.item.static_arguments]
        )
        morphisms = [self._fresh("morphism") for _ in request.item.morphisms]
        local = self._fresh("result")
        call = QiecCallComputation(
            callee=request.item.name,
            arguments=tuple(
                LetExprVar(name=name, line=line, col=col)
                for name in (description, instances, *statics, *morphisms)
            ),
            line=line,
            col=col,
        )
        body: QiecComputation = QiecBindComputation(
            binder=QiecLocalBinding(name=local, line=line, col=col),
            first=call,
            then=QiecReturnComputation(
                value=LetExprVar(name=local, line=line, col=col), line=line, col=col
            ),
            line=line,
            col=col,
        )
        for name, morphism in reversed(tuple(zip(morphisms, request.item.morphisms))):
            body = QiecBindComputation(
                binder=QiecLocalBinding(name=name, line=line, col=col),
                first=QiecCallComputation(callee=morphism, line=line, col=col),
                then=body,
                line=line,
                col=col,
            )
        described: QiecTypeExpr = QiecTypeName(name="Desc", line=line, col=col)
        if self._is_group_handler(request.item.name):
            described = QiecTypeApplication(
                constructor=_SEQUENCE,
                static_arguments=(described,),
                line=line,
                col=col,
            )
        quoted: QiecTypeExpr = QiecTypeName(name="SynType", line=line, col=col)
        if sorted_targets:
            quoted = QiecTypeApplication(
                constructor=_SEQUENCE, static_arguments=(quoted,), line=line, col=col
            )
        parameters = (
            QiecValueParameter(
                name=description,
                type_expr=described,
                line=line,
                col=col,
            ),
            QiecValueParameter(
                name=instances,
                type_expr=QiecTypeApplication(
                    constructor=_SEQUENCE,
                    static_arguments=(QiecTypeName(name="String", line=line, col=col),),
                    line=line,
                    col=col,
                ),
                line=line,
                col=col,
            ),
            *(
                QiecValueParameter(
                    name=name,
                    type_expr=quoted,
                    line=line,
                    col=col,
                )
                for name in statics
            ),
        )
        return self._wrapper(
            "derive",
            declarations,
            body,
            (request.item.name, *request.item.morphisms),
            line=line,
            col=col,
            parameters=parameters,
        )

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        checked: QiecModule,
        name: str,
        arguments: tuple[HeldValue, ...],
        *,
        code: str,
        line: int,
        col: int,
    ) -> HeldValue:
        """Run one meta computation on the reference machine.

        Parameters
        ----------
        checked : QiecModule
            The checked meta module.
        name : str
            The computation.
        arguments : tuple[HeldValue, ...]
            Its arguments.
        code : str
            The diagnostic code a failure carries.
        line : int
            The site's line.
        col : int
            The site's column.

        Returns
        -------
        HeldValue
            Its value.

        Raises
        ------
        QiecDiagnosticError
            If the evaluation fails or exceeds `META_FUEL` steps.
        """
        try:
            return run_named(
                checked,
                name,
                arguments,
                runtime=computation_runtime(checked, name),
                fuel=META_FUEL,
            ).value
        except EvaluationError as error:
            raise self._fail(
                f"meta evaluation failed: {error}", code=code, line=line, col=col
            ) from error

    def _assert(
        self,
        checked: QiecModule,
        universe: MetaUniverse,
        item: StaticAssertDecl,
        wrapper: QiecComputationDecl,
    ) -> StaticAssertion:
        """Evaluate one static assertion.

        Parameters
        ----------
        checked : QiecModule
            The checked meta module.
        universe : MetaUniverse
            Its universe, for rendering values.
        item : StaticAssertDecl
            The assertion.
        wrapper : QiecComputationDecl
            Its computation.

        Returns
        -------
        StaticAssertion
            The outcome, which holds.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-static-assert`` when the condition is false,
            naming the condition, its value, and the values it was computed
            from.
        """
        value = self._outcome(
            universe,
            wrapper.name,
            self._evaluate(
                checked,
                wrapper.name,
                (),
                code="qiec-static-assert",
                line=item.line,
                col=item.col,
            ),
            code="qiec-static-assert",
            line=item.line,
            col=item.col,
            subject=f"static assertion {item.source}",
        )
        holds = _truth(value)
        if not holds:
            detail = _explain(checked, universe, wrapper.name)
            raise self._fail(
                f"static assertion failed: {item.source} evaluated to false"
                + (f" ({detail})" if detail else ""),
                code="qiec-static-assert",
                line=item.line,
                col=item.col,
            )
        return StaticAssertion(
            source=item.source, line=item.line, col=item.col, holds=True
        )

    def _obligation_wrapper(self, item: RuleAssertion) -> QiecComputationDecl:
        """The computation an assertion in a deduction body evaluates.

        Parameters
        ----------
        item : RuleAssertion
            The assertion.

        Returns
        -------
        QiecComputationDecl
            ``define __meta_rules_n(rules : RuleSet) : RuleVerdict !{}``,
            whose body is the condition.
        """
        lifted, condition = self._lift(item.condition, item.line, item.col)
        line, col = item.line, item.col
        return QiecComputationDecl(
            name=self._fresh("rules"),
            parameters=(
                QiecValueParameter(
                    name=RULES_NAME, type_expr=QiecTypeName(name="RuleSet")
                ),
            ),
            result_type=QiecTypeName(name="RuleVerdict", line=line, col=col),
            effects=QiecEffectRow(line=line, col=col),
            body=self._with_lifted(
                lifted,
                QiecReturnComputation(value=condition, line=line, col=col),
                line,
                col,
            ),
            line=line,
            col=col,
        )

    def _oblige(
        self,
        checked: QiecModule,
        universe: MetaUniverse,
        deduction: DeductionDecl,
        item: RuleAssertion,
        wrapper: QiecComputationDecl,
    ) -> None:
        """Evaluate an assertion about a composed deduction's rules.

        Parameters
        ----------
        checked : QiecModule
            The checked meta module.
        universe : MetaUniverse
            Its universe.
        deduction : DeductionDecl
            The composed deduction.
        item : RuleAssertion
            The assertion, of the deduction or of a signature it extends.
        wrapper : QiecComputationDecl
            Its computation.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-rule-assert``, if the condition is not shown
            total, if the rules have no reflection, or at the rule the
            verdict names, or at the assertion when that is no rule of the
            deduction.
        """
        code = "qiec-rule-assert"
        stated = (
            f"deduction signature {item.origin!r}, which it extends, states"
            if item.origin
            else "it states"
        )
        try:
            prove_total(
                (next(c for c in checked.computations if c.name == wrapper.name),),
                {computation.id: computation for computation in checked.computations},
            )
        except TotalityError as error:
            raise self._fail(
                f"static assertion {item.source} about the rules of "
                f"{deduction.name!r} must be total: {error}",
                code=code,
                line=item.line,
                col=item.col,
            ) from error
        computations = {
            statement.name: statement
            for statement in self.source.statements
            if isinstance(statement, QiecComputationDecl)
        }
        try:
            rules, presented = reflect_rules(universe, deduction, computations)
        except DeductionPresentationError as error:
            raise self._fail(
                str(error), code="qiec-program", line=error.line, col=error.col
            ) from error
        except ReflectionError as error:
            raise self._fail(
                f"static assertion {item.source}: {error}",
                code=code,
                line=item.line,
                col=item.col,
            ) from error
        verdict = self._evaluate(
            checked, wrapper.name, (rules,), code=code, line=item.line, col=item.col
        )
        if universe.name_of(verdict) == "RulesHold":
            return
        name, reason = universe.fields_of(verdict, "RuleFails", 2)
        source = next(
            (rule.source for rule in presented.rules if rule.rule.name == name), None
        )
        raise self._fail(
            f"rule {name!r} of deduction {deduction.name!r} fails the static "
            f"assertion {item.source} that {stated}: {reason}",
            code=code,
            line=item.line if source is None else source.line,
            col=item.col if source is None else source.col,
        )

    def _outcome(
        self,
        universe: MetaUniverse,
        wrapper: str,
        value: HeldValue,
        *,
        code: str,
        line: int,
        col: int,
        subject: str,
    ) -> HeldValue:
        """Unwrap an ``Outcome`` value.

        Parameters
        ----------
        universe : MetaUniverse
            The meta universe.
        wrapper : str
            The computation that produced the value; only one that may
            refuse answers an ``Outcome``, and any other value is returned
            unchanged.
        value : HeldValue
            The outcome.
        code : str
            The diagnostic code a refusal carries.
        line : int
            The site's line.
        col : int
            The site's column.
        subject : str
            What produced the outcome, for the diagnostic.

        Returns
        -------
        HeldValue
            The produced value.

        Raises
        ------
        QiecDiagnosticError
            If the computation refused, carrying its message.
        """
        if wrapper not in self._outcomes:
            return value
        name = universe.name_of(value)
        (payload,) = universe.fields_of(value, name, 1)
        if name == "Refused":
            raise self._fail(
                f"{subject} refused: {payload}", code=code, line=line, col=col
            )
        return payload

    def _splice(
        self,
        checked: QiecModule,
        universe: MetaUniverse,
        item: SpliceDecl,
        wrapper: QiecComputationDecl,
        position: int,
    ) -> list[GeneratedDeclaration]:
        """Evaluate one splice and read the declarations it returns.

        Parameters
        ----------
        checked : QiecModule
            The checked meta module.
        universe : MetaUniverse
            Its universe.
        item : SpliceDecl
            The splice.
        wrapper : QiecComputationDecl
            Its computation.
        position : int
            The position of the splice in the resolved module.

        Returns
        -------
        list[GeneratedDeclaration]
            The generated declarations.
        """
        dependencies = [canonical_syntax(item)]
        arguments = tuple(
            self._payload_argument(universe, position, argument, dependencies)
            for argument in item.arguments
            if self._selects_payloads(argument)
        )
        outcome = self._evaluate(
            checked,
            wrapper.name,
            arguments,
            code="qiec-splice",
            line=item.line,
            col=item.col,
        )
        value = self._outcome(
            universe,
            wrapper.name,
            outcome,
            code="qiec-splice",
            line=item.line,
            col=item.col,
            subject=f"splice of {item.generator!r}",
        )
        generator = self.meta_computations[item.generator]
        callees = (
            item.generator,
            *(
                node.func
                for argument in item.arguments
                for node in _nodes(argument)
                if isinstance(node, LetExprCall)
            ),
        )
        return self._generated(
            universe,
            value,
            generator=item.generator,
            generator_position=self._position(item.generator, generator),
            site_line=item.line,
            site_col=item.col,
            closure=self._closure(callees),
            inputs=tuple(dependencies),
            code="qiec-splice",
        )

    def _written_fields(self, family: str) -> dict[str, tuple[QiecTypeExpr, ...]]:
        """The field types a family's source declaration writes.

        Parameters
        ----------
        family : str
            The family's name.

        Returns
        -------
        dict[str, tuple[QiecTypeExpr, ...]]
            Each constructor's written field types, by its name; empty for
            a family a declaration generates, which has no source
            declaration of its own.
        """
        return {
            constructor.name: constructor.arguments
            for statement in self.runtime
            if isinstance(statement, QiecFamilyDecl) and statement.name == family
            for constructor in statement.constructors
        }

    def _already_derived(self, request: _DerivingRequest, families: _Families) -> bool:
        """Whether an earlier request derives what an implied one asks for.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        families : _Families
            Every family the run-time declarations declare or generate.

        Returns
        -------
        bool
            True for an implied request whose family is in the recursive
            group an earlier request derived for.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-deriving`` if the family is unknown, or already
            has the class's instance, written by hand, generated (as a
            signature sort's ``Sig.S.eq``), or asked for before.
        """
        line, col = request.line, request.col
        target = self._target_family(request, families)
        shown = request.shown or source_spelling(target)
        shown_class = source_spelling(request.item.name)
        method = _method(request.item.name)
        over = (
            "sorts"
            if self._is_many_sorted_handler(request.item.name)
            else "recursive group"
        )
        for member in self._members(request, families):
            instance = member_name(member, method)
            earlier = self._earlier_group_request(request, member, families)
            if earlier is not None and request.implied:
                # The family is in the recursive group of an earlier sort,
                # whose request derived for the whole group.
                return True
            if (
                instance in families.computations
                or any(
                    isinstance(statement, QiecComputationDecl)
                    and statement.name == instance
                    for statement in self.runtime
                )
                or earlier is not None
            ):
                derived_with = (
                    ""
                    if earlier is None
                    else f", derived with the {over} of "
                    f"{source_spelling(self._target_family(earlier, families))} "
                    f"at line {earlier.line}"
                )
                raise self._fail(
                    f"deriving {shown_class} for {shown} refused: "
                    f"{source_spelling(member)} already has the instance "
                    f"{source_spelling(instance)}{derived_with}",
                    code="qiec-deriving",
                    line=line,
                    col=col,
                )
        return False

    def _derive(
        self,
        checked: QiecModule,
        universe: MetaUniverse,
        request: _DerivingRequest,
        wrapper: QiecComputationDecl,
        families: _Families,
    ) -> list[GeneratedDeclaration]:
        """Run one deriving handler and read the declarations it returns.

        Parameters
        ----------
        checked : QiecModule
            The checked meta module.
        universe : MetaUniverse
            Its universe.
        request : _DerivingRequest
            The request.
        wrapper : QiecComputationDecl
            Its computation.
        families : _Families
            Every family the run-time declarations declare or generate.

        Returns
        -------
        list[GeneratedDeclaration]
            The derived declarations.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-deriving`` if the family is unknown or the
            handler refuses.
        """
        line, col = request.line, request.col
        target = self._target_family(request, families)
        shown = request.shown or source_spelling(target)
        shown_class = source_spelling(request.item.name)
        described = self._described_families(request, target, families)
        records = {
            statement.name: statement
            for statement in self.runtime
            if isinstance(statement, QiecRecordDecl)
        }
        try:
            descriptions = tuple(
                describe_family(
                    universe,
                    families.families[name][0],
                    families.families[name][1],
                    self._written_fields(name),
                    records,
                )
                for name in described
            )
            description = (
                universe.seq(descriptions, universe.family_type("Desc"))
                if self._is_group_handler(request.item.name)
                else descriptions[0]
            )
            statics = tuple(
                syn_type(universe, _as_type(argument, line, col, self))
                for argument in request.item.static_arguments
            )
            if self._is_many_sorted_handler(request.item.name):
                statics = (universe.seq(statics, universe.family_type("SynType")),)
        except (ReflectionError, MetaValueError) as error:
            raise self._fail(
                f"cannot describe family {target!r}: {error}",
                code="qiec-deriving",
                line=line,
                col=col,
            ) from error
        available = sorted(self._instances(families))
        queries: set[str] | None = None
        if self._asks_membership_only(request.item.name):
            # the handler only asks whether names are present, so its
            # derivation depends on the answers to the names it asked
            queries = set()
            instances = universe.strings(
                [_ProbedName(item, queries) for item in available]
            )
        else:
            instances = universe.strings(available)
        outcome = self._evaluate(
            checked,
            wrapper.name,
            (description, instances, *statics),
            code="qiec-deriving",
            line=line,
            col=col,
        )
        value = self._outcome(
            universe,
            wrapper.name,
            outcome,
            code="qiec-deriving",
            line=line,
            col=col,
            subject=f"deriving {shown_class} for {shown}",
        )
        handler = self.meta_computations[request.item.name]
        present = set(available)
        self._queried[id(request)] = (
            None
            if queries is None
            else {query: query in present for query in sorted(queries)}
        )
        generated = self._generated(
            universe,
            value,
            generator=request.item.name,
            generator_position=self._position(request.item.name, handler),
            site_line=line,
            site_col=col,
            closure=self._closure((request.item.name, *request.item.morphisms)),
            inputs=(
                _render_value(universe, description),
                *(_render_value(universe, static) for static in statics),
            ),
            code="qiec-deriving",
        )
        return [
            item.with_(statement=postulated(item.statement))
            if self._stands_in(item.name)
            and isinstance(item.statement, QiecComputationDecl)
            else item
            for item in generated
        ]

    def _stands_in(self, name: str) -> bool:
        """Whether a computation is an instance at a deduction parameter's family.

        The family stands for the one each deduction generates
        (`Module.deduction_families`), whose constructors no code may
        assume, so of its instances only the types are known.

        Parameters
        ----------
        name : str
            The computation's name.

        Returns
        -------
        bool
            Whether it lies below such a family.
        """
        return name.startswith(
            tuple(
                family + MEMBER_SEPARATOR for family in self.source.deduction_families
            )
        )

    def _derivation_key(
        self,
        request: _DerivingRequest,
        families: _Families,
        phase_one: tuple[Statement, ...],
        engine: str,
    ) -> str:
        """The store key of one derivation: everything its handler reads.

        A deriving handler runs on the description of its family (the
        family as declared or generated, the record declarations, and the
        field types written), its static arguments, and the instance
        names; its code is the meta-phase library (by digest), the
        module's meta declarations, and its phase-one data. The library
        names nothing a module declares, and a module may not declare a name
        of the library (`_check_names`), so a derivation that calls library
        code alone is keyed without the module's declarations and data. An
        instance at the family of a deduction parameter is kept as its type
        alone (`_stands_in`), so the key says which described families are.
        A handler
        reads no source position, so none is in the key or in the stored
        entry: the declarations are placed at the request that reads them.
        A handler that reads the instance names by membership alone (as
        every library handler does) is keyed without them: the stored
        entry lists the names it asked about with their answers, and is
        read again only where every answer is unchanged
        (`_decode_derivation`). Any other handler is keyed on every name.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        families : _Families
            Every family of the run-time declarations.
        phase_one : tuple[Statement, ...]
            The module's phase-one data.
        engine : str
            The engine identity.

        Returns
        -------
        str
            The digest, of kind ``meta-derivation``.
        """
        target = self._target_family(request, families)
        described = set(self._described_families(request, target, families))
        # A family a deduction or signature generates has no declaration of
        # its own to key on, so every family is keyed as it was lowered.
        lowered: list[CoreJson] = [
            [
                name,
                [binder.name for binder in (*family.parameters, *family.indices)],
                [
                    [
                        constructor.name,
                        [binder.name for binder in constructor.telescope],
                        [
                            [field.name, render_static(field.type)]
                            for field in constructor.fields
                        ],
                        [render_static(index) for index in constructor.result_indices],
                    ]
                    for constructor in constructors
                ],
            ]
            for name, (family, constructors) in sorted(families.families.items())
            if name in described
        ]
        declaring = [
            canonical_syntax(statement)
            for statement in self.runtime
            if isinstance(statement, QiecFamilyDecl | DeductionDecl)
            and (
                statement.name in described
                or (
                    isinstance(statement, DeductionDecl)
                    and statement.name == request.deduction
                )
            )
        ]
        handler = self.meta_computations.get(request.item.name)
        own = self._closure((request.item.name, *request.item.morphisms))
        parts = tuple(name + MEMBER_SEPARATOR for name in sorted(described))
        # Constructor names are unique, so ordering by name orders the pairs.
        constructors: list[CoreJson] = [
            [name, [canonical_syntax(item) for item in arguments]]
            for family in sorted(described)
            for name, arguments in sorted(
                self._written_fields(family).items(), key=lambda pair: pair[0]
            )
        ]
        form: dict[str, CoreJson] = {
            "engine": engine,
            "library": self.library.digest,
            "module": self._own_code(phase_one) if own else None,
            "stands_in": list[CoreJson](
                name.removesuffix(MEMBER_SEPARATOR)
                for name in parts
                if self._stands_in(name)
            ),
            "class": canonical_syntax(request.item),
            "handler": None if handler is None else canonical_syntax(handler),
            "target": target,
            "shown": request.shown,
            "declaration": list[CoreJson](declaring),
            "families": lowered,
            "constructors": constructors,
            "records": list[CoreJson](
                sorted(
                    canonical_syntax(statement)
                    for statement in self.runtime
                    if isinstance(statement, QiecRecordDecl)
                )
            ),
            "instances": (
                "membership"
                if self._asks_membership_only(request.item.name)
                else list[CoreJson](sorted(self._instances(families)))
            ),
        }
        return tagged_digest("meta-derivation", form)

    def _own_code(self, phase_one: tuple[Statement, ...]) -> dict[str, CoreJson]:
        """What the module itself adds to the meta phase, in canonical form.

        Parameters
        ----------
        phase_one : tuple[Statement, ...]
            The module's phase-one data.

        Returns
        -------
        dict[str, CoreJson]
            The meta declarations and the phase-one data.
        """
        return {
            "meta": list[CoreJson](
                sorted(canonical_syntax(item) for item in self.meta_declarations)
            ),
            "phase_one": list[CoreJson](
                sorted(canonical_syntax(item) for item in phase_one)
            ),
        }

    def _check_key(self, phase_one: tuple[Statement, ...], engine: str) -> str:
        """The store key of the check of the module's own meta code.

        Parameters
        ----------
        phase_one : tuple[Statement, ...]
            The module's phase-one data.
        engine : str
            The engine identity.

        Returns
        -------
        str
            The digest, of kind ``meta-check``.
        """
        form: dict[str, CoreJson] = {
            "engine": engine,
            "library": self.library.digest,
            "module": self._own_code(phase_one),
        }
        return tagged_digest(META_CHECK_NAMESPACE, form)

    def _own_code_checked(self, phase_one: tuple[Statement, ...]) -> bool:
        """Whether the module has no meta code of its own that is unchecked.

        A kept derivation says nothing about the meta declarations its
        handler does not reach, so a module whose every derivation is kept
        may still have code that no meta phase has checked.

        Parameters
        ----------
        phase_one : tuple[Statement, ...]
            The module's phase-one data.

        Returns
        -------
        bool
            True when it has no meta declarations, or the same ones were
            checked with the same data before.
        """
        if not self.meta_declarations:
            return True
        persistence = _LIBRARY_STORE.get()
        if persistence is None:
            return self._check_key(phase_one, _IN_PROCESS) in _CHECKED
        store, engine = persistence
        key = self._check_key(phase_one, engine)
        try:
            return store.get(META_CHECK_NAMESPACE, key) == _CHECK_PASSED
        except RuntimeError:
            # a corrupt entry (the store's StoreError) is dropped, never trusted
            store.remove(META_CHECK_NAMESPACE, key)
            return False

    def _keep_own_check(self, phase_one: tuple[Statement, ...]) -> None:
        """Keep that the module's own meta code passed its check.

        Parameters
        ----------
        phase_one : tuple[Statement, ...]
            The module's phase-one data.
        """
        if not self.meta_declarations or not self.requests or self.splices:
            return
        persistence = _LIBRARY_STORE.get()
        if persistence is None:
            _remember(_CHECKED, self._check_key(phase_one, _IN_PROCESS), _CHECK_PASSED)
            return
        store, engine = persistence
        store.put(
            META_CHECK_NAMESPACE,
            self._check_key(phase_one, engine),
            _CHECK_PASSED,
            label=f"check of the meta code of {self.module_name}",
        )

    def _kept_derivations(
        self, phase_one: tuple[Statement, ...]
    ) -> tuple[dict[int, list[GeneratedDeclaration]], bool]:
        """The derivations of the module that were made before.

        They are read from the persisting block's store
        (`persisting_meta_library`), and outside one from the derivations
        this process made. A derivation's key is all that its handler reads,
        so each is used whether or not the others were made: a checking
        program shares those of the program that runs, and derives for the
        families it alone has. A module with a splice uses none, since a
        splice can declare what a derivation reads. An assertion is evaluated
        each time, and reads no derivation.

        Parameters
        ----------
        phase_one : tuple[Statement, ...]
            The module's phase-one data.

        Returns
        -------
        tuple[dict[int, list[GeneratedDeclaration]], bool]
            The declarations of each request that has a derivation, by the
            request's ``id``, placed at its site in this module, and whether
            every derivation of the module is among them. A module that
            derives nothing or has a splice has none, and not every one.

        Raises
        ------
        QiecDiagnosticError
            If a request asks for an instance there is
            (`_already_derived`).
        """
        kept: dict[int, list[GeneratedDeclaration]] = {}
        if not self.requests or self.splices:
            return kept, False
        families = self._declared_families
        complete = True

        def produce(request: _DerivingRequest) -> list[GeneratedDeclaration]:
            """The derivation kept for a request; none when there is not one."""
            nonlocal complete
            found = self._kept_derivation(request, families, phase_one)
            if found is None:
                complete = False
                return []
            kept[id(request)] = found
            return found

        self._place_derivations({}, families, produce)
        return kept, complete

    def _kept_derivation(
        self,
        request: _DerivingRequest,
        families: _Families,
        phase_one: tuple[Statement, ...],
    ) -> list[GeneratedDeclaration] | None:
        """One derivation that was made before.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        families : _Families
            Every family of the run-time declarations.
        phase_one : tuple[Statement, ...]
            The module's phase-one data.

        Returns
        -------
        list[GeneratedDeclaration] or None
            Its declarations, or ``None`` when it was not made or its entry
            does not read.
        """
        persistence = _LIBRARY_STORE.get()
        if persistence is None:
            key = self._derivation_key(request, families, phase_one, _IN_PROCESS)
            payload = _DERIVED.get(key)
            if payload is None:
                return None
            _DERIVED.move_to_end(key)
            return self._read_derivation(payload, request, families)
        store, engine = persistence
        key = self._derivation_key(request, families, phase_one, engine)
        try:
            payload = store.get(DERIVATION_NAMESPACE, key)
            return (
                None
                if payload is None
                else self._read_derivation(payload, request, families)
            )
        except RuntimeError, ValueError, TypeError, KeyError, dx.ValidationError:
            # a corrupt or unreadable entry (the store raises its
            # StoreError, a RuntimeError) is dropped, never trusted
            store.remove(DERIVATION_NAMESPACE, key)
            return None

    def _read_derivation(
        self, payload: bytes, request: _DerivingRequest, families: _Families
    ) -> list[GeneratedDeclaration] | None:
        """Read a stored derivation as this module's request would make it.

        Parameters
        ----------
        payload : bytes
            The stored JSON text.
        request : _DerivingRequest
            The request.
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        list[GeneratedDeclaration] or None
            The declarations, or ``None`` when an answer the handler was
            given differs now (`_decode_derivation`).
        """
        name = request.item.name
        return _decode_derivation(
            payload,
            request,
            self._position(name, self.meta_computations[name]),
            self._instances(families),
        )

    def _is_group_handler(self, name: str) -> bool:
        """Whether a deriving handler takes the descriptions of several families.

        A handler whose first parameter is a ``Seq[Desc]`` derives for several
        families at once: for the requested family's recursive group, or, when
        its targets are a sequence too (`_is_many_sorted_handler`), for the
        sorts of a deduction. Any other handler receives the requested
        family's description alone.

        Parameters
        ----------
        name : str
            The handler, a meta computation.

        Returns
        -------
        bool
            Whether its first parameter has type ``Seq[Desc]``.
        """
        return self._takes_sequence(name, 0, "Desc")

    def _is_many_sorted_handler(self, name: str) -> bool:
        """Whether a deriving handler takes one target per sort of a deduction.

        Parameters
        ----------
        name : str
            The handler, a meta computation.

        Returns
        -------
        bool
            Whether it takes a ``Seq[Desc]``, the instances, and a
            ``Seq[SynType]``, which receives all of the class's static
            arguments.
        """
        return self._is_group_handler(name) and self._takes_sequence(name, 2, "SynType")

    def _takes_sequence(self, name: str, position: int, element: str) -> bool:
        """Whether a parameter of a meta computation is a sequence of a type.

        Parameters
        ----------
        name : str
            The computation.
        position : int
            The parameter's position, from zero.
        element : str
            The type of the elements.

        Returns
        -------
        bool
            Whether the computation has the parameter, at ``Seq[element]``.
        """
        handler = self.meta_computations.get(name)
        if handler is None or len(handler.parameters) <= position:
            return False
        written = handler.parameters[position].type_expr
        return (
            isinstance(written, QiecTypeApplication)
            and written.constructor == _SEQUENCE
            and len(written.static_arguments) == 1
            and isinstance(written.static_arguments[0], QiecTypeName)
            and written.static_arguments[0].name == element
        )

    def _members(
        self, request: _DerivingRequest, families: _Families
    ) -> tuple[str, ...]:
        """The families a request derives an instance for.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        tuple[str, ...]
            The requested family and the other sorts for a handler over the
            sorts, the family's recursive group for a group handler, and the
            family alone otherwise.
        """
        target = self._target_family(request, families)
        if self._is_many_sorted_handler(request.item.name):
            return (target, *request.sorts)
        if self._is_group_handler(request.item.name):
            return _recursive_group(target, families)
        return (target,)

    def _described_families(
        self, request: _DerivingRequest, target: str, families: _Families
    ) -> tuple[str, ...]:
        """The families whose descriptions a handler receives, in order.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        target : str
            The requested family.
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        tuple[str, ...]
            The requested family alone for a handler over one description;
            for a group handler, the family's recursive group in declaration
            order followed by every other family the group's fields reach,
            in declaration order; for a handler over sorts, the family of each
            sort, ``Item`` first.
        """
        group = self._members(request, families)
        if not self._is_group_handler(
            request.item.name
        ) or self._is_many_sorted_handler(request.item.name):
            return group
        reached = _reached_families(target, families)
        return (
            *group,
            *(
                name
                for name in families.families
                if name in reached and name not in group
            ),
        )

    def _earlier_group_request(
        self, request: _DerivingRequest, member: str, families: _Families
    ) -> _DerivingRequest | None:
        """An earlier request of the same group class that covers a member.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        member : str
            A member of its family's recursive group.
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        _DerivingRequest or None
            The first earlier request of the same class whose family's group
            holds the member, or None.
        """
        if not self._is_group_handler(request.item.name):
            return None
        for earlier in self.requests:
            if earlier is request:
                return None
            if earlier.item.name != request.item.name:
                continue
            if member in self._members(earlier, families):
                return earlier
        return None

    def _target_family(self, request: _DerivingRequest, families: _Families) -> str:
        """The name of the family a request derives for.

        Parameters
        ----------
        request : _DerivingRequest
            The request.
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        str
            The family's name.

        Raises
        ------
        QiecDiagnosticError
            If no family or deduction of the requested name exists.
        """
        if request.deduction is not None:
            item = families.deduction_items.get(request.deduction)
            if item is None:
                raise self._fail(
                    f"deduction {request.deduction!r} generates no item family",
                    code="qiec-deriving",
                    line=request.line,
                    col=request.col,
                )
            return item
        if request.family is None or request.family not in families.families:
            library = next(
                (
                    statement
                    for statement in self.library.statements
                    if isinstance(statement, QiecFamilyDecl)
                    and statement.name == request.family
                ),
                None,
            )
            raise self._fail(
                f"no family is named {request.family!r}"
                if library is None
                else f"{library.name} is a family of the meta-phase library and "
                "exists in the meta phase only, where a deriving clause of a "
                "module generates nothing",
                code="qiec-deriving",
                line=request.line,
                col=request.col,
            )
        return request.family

    def _instances(self, families: _Families) -> frozenset[str]:
        """The class instances deriving handlers may call.

        An instance of a class at a family is the family's member named by
        the class in snake case, as ``Term.eq`` for ``Eq`` at ``Term``. The
        available instances are those the module's deriving requests will
        generate, those at the families of deductions
        (`_generated_requests`), those its run-time computations already
        define, and those its declarations generate, such as the ``show``
        of a signature sort, which prints through the module's open
        notations.

        Parameters
        ----------
        families : _Families
            Every family of the run-time declarations.

        Returns
        -------
        frozenset[str]
            The instance names.
        """
        derived = {
            member_name(member, _method(request.item.name))
            for request in self.requests
            for member in self._members(request, families)
        }
        defined = {
            statement.name
            for statement in self.runtime
            if isinstance(statement, QiecComputationDecl)
        }
        return frozenset(
            derived | set(self.generated_requests) | defined | families.computations
        )

    def _asks_membership_only(self, handler: str) -> bool:
        """Whether a deriving handler reads the instance names by membership alone.

        Parameters
        ----------
        handler : str
            The handler, whose second parameter is the instance names.

        Returns
        -------
        bool
            `_membership_only` of that parameter, decided once per handler.
        """
        decided = self._membership_handlers.get(handler)
        if decided is None:
            decided = self._membership_only(handler, 1)
            self._membership_handlers[handler] = decided
        return decided

    def _membership_only(
        self, name: str, index: int, assumed: set[tuple[str, int]] | None = None
    ) -> bool:
        """Whether a meta computation reads one parameter by membership alone.

        The parameter, a ``Seq[String]``, is read by membership alone when
        every occurrence of its name in the computation is an argument of a
        call that reads the corresponding parameter by membership alone; the
        library's ``seq_contains`` is the membership test itself. Any other
        occurrence (a ``case`` on it, a return, a rebinding of the name, the
        name inside a string) makes the answer no. Recursion is assumed to
        read by membership (the greatest fixed point), since every body on
        the cycle is checked.

        Parameters
        ----------
        name : str
            The meta computation.
        index : int
            The position of the parameter.
        assumed : set[tuple[str, int]] or None
            The calls being decided further up, assumed to answer yes.

        Returns
        -------
        bool
            Whether the computation's result depends on the parameter's value
            only through which strings it contains.
        """
        if name == "seq_contains" and name in self.library.names:
            return index == 0
        declaration = self.meta_computations.get(name)
        if declaration is None or index >= len(declaration.parameters):
            return False
        assumed = set() if assumed is None else assumed
        if (name, index) in assumed:
            return True
        assumed.add((name, index))
        parameter = declaration.parameters[index].name
        parts = (
            declaration.binders,
            declaration.body,
            declaration.locals,
            declaration.result_type,
            declaration.effects,
        )
        occurrences = 0
        accepted = 0
        for node in _nodes(parts):
            if isinstance(node, str) and node == parameter:
                occurrences += 1
            if isinstance(node, QiecCallComputation):
                callee, arguments = node.callee, node.arguments
            elif isinstance(node, LetExprCall) and not node.arg_names:
                callee, arguments = node.func, node.args
            else:
                continue
            for position, argument in enumerate(arguments):
                if (
                    isinstance(argument, LetExprVar)
                    and argument.name == parameter
                    and self._membership_only(callee, position, assumed)
                ):
                    accepted += 1
        return occurrences == accepted

    def _closure(self, roots: Iterable[str]) -> tuple[str, ...]:
        """The source of every meta computation the roots reach.

        Parameters
        ----------
        roots : Iterable[str]
            The meta computations evaluated.

        Returns
        -------
        tuple[str, ...]
            Each reached module meta declaration's canonical source, sorted
            by name; library code enters through the library digest.
        """
        reached: dict[str, QiecComputationDecl] = {}
        pending = list(roots)
        while pending:
            name = pending.pop()
            if name in reached or name not in self.meta_computations:
                continue
            reached[name] = self.meta_computations[name]
            pending.extend(self._called_by(name))
        module_declarations = {
            declaration.name
            for declaration in self.meta_declarations
            if isinstance(declaration, QiecComputationDecl)
        }
        return tuple(
            canonical_syntax(reached[name])
            for name in sorted(reached)
            if name in module_declarations
        )

    def _called_by(self, name: str) -> tuple[str, ...]:
        """The computations a meta computation's declaration calls, by name.

        A meta computation's declaration does not change during a run, so
        its calls are read off its syntax once and kept.

        Parameters
        ----------
        name : str
            A meta computation of the run.

        Returns
        -------
        tuple[str, ...]
            The callee of each computation call and the function of each
            call expression in the declaration, in the order the syntax
            walk meets them.
        """
        called = self._callees.get(name)
        if called is None:
            called = tuple(
                node.callee if isinstance(node, QiecCallComputation) else node.func
                for node in _nodes(self.meta_computations[name])
                if isinstance(node, QiecCallComputation | LetExprCall)
            )
            self._callees[name] = called
        return called

    def _generated(
        self,
        universe: MetaUniverse,
        value: HeldValue,
        *,
        generator: str,
        generator_position: tuple[int, int],
        site_line: int,
        site_col: int,
        closure: tuple[str, ...],
        inputs: tuple[str, ...],
        code: str,
    ) -> list[GeneratedDeclaration]:
        """Read generated declarations and record their provenance.

        Parameters
        ----------
        universe : MetaUniverse
            The meta universe.
        value : HeldValue
            The quoted declarations.
        generator : str
            The meta computation that produced them.
        generator_position : tuple[int, int]
            Its declaration's line and column.
        site_line : int
            The line of the splice or deriving site.
        site_col : int
            The column of the site.
        closure : tuple[str, ...]
            The canonical source of the meta code that ran.
        inputs : tuple[str, ...]
            The rendered inputs it ran on.
        code : str
            The code of a diagnostic about the value.

        Returns
        -------
        list[GeneratedDeclaration]
            The declarations, each with its provenance.

        Raises
        ------
        QiecDiagnosticError
            If the value is not quoted declarations.
        """
        try:
            statements = read_declarations(
                universe, value, line=site_line, col=site_col
            )
        except ReflectionError as error:
            raise self._fail(
                f"{generator!r} returned something other than declarations: {error}",
                code=code,
                line=site_line,
                col=site_col,
            ) from error
        produced: list[GeneratedDeclaration] = []
        for statement in statements:
            text = canonical_syntax(statement)
            name = (
                statement.name
                if isinstance(statement, TestDecl)
                else declared_names(statement)[0]
            )
            produced.append(
                GeneratedDeclaration(
                    name=name,
                    statement=statement,
                    provenance=MetaProvenance(
                        generator=generator,
                        generator_line=generator_position[0],
                        generator_col=generator_position[1],
                        site_line=site_line,
                        site_col=site_col,
                        digest=provenance_digest(
                            library=self.library.digest,
                            closure=closure,
                            inputs=inputs,
                            declaration=text,
                        ),
                    ),
                )
            )
        return produced


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _deriving_requests(statements: Sequence[Statement]) -> tuple[_DerivingRequest, ...]:
    """Every deriving request of a module, in source order.

    Parameters
    ----------
    statements : Sequence[Statement]
        The module's statements.

    Returns
    -------
    tuple[_DerivingRequest, ...]
        One request per class of every header clause and standalone
        deriving declaration.
    """
    requests: list[_DerivingRequest] = []
    for position, statement in enumerate(statements):
        if isinstance(statement, QiecFamilyDecl):
            requests.extend(
                _DerivingRequest(
                    item=item,
                    family=statement.name,
                    line=item.line,
                    col=item.col,
                    anchor=position,
                )
                for item in statement.deriving
            )
        elif isinstance(statement, DeductionDecl):
            requests.extend(
                _DerivingRequest(
                    item=item,
                    deduction=statement.name,
                    sorts=tuple(sort.family for sort in statement.declared_sorts),
                    line=item.line,
                    col=item.col,
                    anchor=position,
                )
                for item in statement.deriving
            )
        elif isinstance(statement, DerivingDecl):
            requests.extend(
                _DerivingRequest(
                    item=item,
                    family=statement.family,
                    shown=statement.shown or None,
                    sorts=statement.sorts,
                    line=item.line,
                    col=item.col,
                    anchor=position,
                )
                for item in statement.classes
            )
    return tuple(requests)


RULES_NAME = "rules"
"""The name a static assertion in a deduction body reads the rules under."""

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _mentioned_families(
    argument: StaticArgument, by_constructor: Mapping[str, str]
) -> set[str]:
    """The families a checked type mentions anywhere inside it.

    Parameters
    ----------
    argument : StaticArgument
        A checked type or static argument.
    by_constructor : Mapping[str, str]
        Each family's name by the identity of its type constructor.

    Returns
    -------
    set[str]
        The names of the families applied in it.
    """
    found: set[str] = set()
    pending: list[StaticArgument] = [argument]
    while pending:
        current = pending.pop()
        if isinstance(current, TypeApplication):
            name = by_constructor.get(str(current.constructor.id))
            if name is not None:
                found.add(name)
            pending.extend(current.arguments)
        elif isinstance(current, FunctionType):
            pending.extend((current.parameter, current.result))
        elif isinstance(current, RecordType | VariantType):
            pending.extend(field.type for field in current.row.fields)
        elif isinstance(current, EqualityType):
            pending.extend((current.left, current.right))
    return found


def _family_references(families: _Families) -> dict[str, set[str]]:
    """The families each family's constructor fields mention.

    Parameters
    ----------
    families : _Families
        Every family of the run-time declarations.

    Returns
    -------
    dict[str, set[str]]
        For each family, the families its fields mention.
    """
    by_constructor = {
        str(family.type_constructor.id): name
        for name, (family, _) in families.families.items()
    }
    return {
        name: {
            mentioned
            for constructor in constructors
            for field in constructor.fields
            for mentioned in _mentioned_families(field.type, by_constructor)
        }
        for name, (_, constructors) in families.families.items()
    }


def _reached_families(target: str, families: _Families) -> set[str]:
    """The families reached from one through constructor fields.

    Parameters
    ----------
    target : str
        The family.
    families : _Families
        Every family of the run-time declarations.

    Returns
    -------
    set[str]
        The family and every family its fields reach, transitively.
    """
    return _reached_in(target, _family_references(families))


def _reached_in(target: str, references: Mapping[str, set[str]]) -> set[str]:
    """The families reached from one in a reference graph.

    Parameters
    ----------
    target : str
        The family.
    references : Mapping[str, set[str]]
        The families each family's fields mention.

    Returns
    -------
    set[str]
        The family and every family reached from it, transitively.
    """
    reached = {target}
    pending = [target]
    while pending:
        for mentioned in references.get(pending.pop(), set()):
            if mentioned not in reached:
                reached.add(mentioned)
                pending.append(mentioned)
    return reached


def _recursive_group(target: str, families: _Families) -> tuple[str, ...]:
    """A family's recursive group: its strongly connected component.

    Parameters
    ----------
    target : str
        The family.
    families : _Families
        Every family of the run-time declarations.

    Returns
    -------
    tuple[str, ...]
        The families that the family reaches and that reach it, itself
        included, in declaration order.
    """
    references = _family_references(families)
    reached = _reached_in(target, references)
    return tuple(
        name
        for name in families.families
        if name in reached and target in _reached_in(name, references)
    )


def _method(class_name: str) -> str:
    """The member name of a class's instances: the class in snake case.

    Parameters
    ----------
    class_name : str
        The class, as ``Eq`` or ``PrettyPrint``.

    Returns
    -------
    str
        ``eq``, ``pretty_print``.
    """
    return _CAMEL.sub("_", local_segment(class_name)).lower()


def _nodes(root: HeldValue) -> Iterable[HeldValue]:
    """Every syntax node below a root, depth first.

    Parameters
    ----------
    root : HeldValue
        A syntax node or a tuple of them.

    Yields
    ------
    HeldValue
        The root and every node and tuple below it.
    """
    pending: list[HeldValue] = [root]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)


def _referenced_name(node: HeldValue) -> str | None:
    """The declaration a syntax node refers to by name, if it refers to one.

    Parameters
    ----------
    node : HeldValue
        A syntax node.

    Returns
    -------
    str | None
        A call's callee, a type's name, or a constructor's name; ``None``
        for a node that refers to no declaration.
    """
    if isinstance(node, QiecCallComputation):
        return node.callee
    if isinstance(node, LetExprCall):
        return node.func
    if isinstance(node, QiecTypeName):
        return node.name
    if isinstance(node, QiecTypeApplication):
        return node.constructor
    if isinstance(node, QiecConstructorValue | QiecConstructorPattern):
        return node.constructor
    return None


def _called_name(node: HeldValue) -> str | None:
    """The computation a syntax node calls, if it calls one.

    Parameters
    ----------
    node : HeldValue
        A syntax node.

    Returns
    -------
    str | None
        A call's callee, or a value-level call's function name; ``None``
        otherwise.
    """
    if isinstance(node, QiecCallComputation):
        return node.callee
    if isinstance(node, LetExprCall):
        return node.func
    return None


class _LibraryPhase(_MetaPhase):
    """The meta phase that derives the instances of a library family.

    Its module is the family's own declaration. The library already holds
    that declaration, so the names of the two are the same, and the family
    is not added to the meta module a second time.
    """

    def _check_names(self) -> None:
        """Admit the names of the library's own declaration."""

    def _phase_one_data(self) -> tuple[Statement, ...]:
        """No declarations: the library holds the family.

        Returns
        -------
        tuple[Statement, ...]
            The empty tuple.
        """
        return ()


_LIBRARY_INSTANCES: dict[tuple[str, str], tuple[QiecComputationDecl, ...]] = {}
"""The instances of each library family, by the library's digest and the
family's name."""


def _library_instances(
    family: QiecFamilyDecl, library: MetaLibrary, generating: tuple[str, ...]
) -> tuple[QiecComputationDecl, ...]:
    """The instances a library family's deriving clause generates.

    Parameters
    ----------
    family : QiecFamilyDecl
        The family, with its clause.
    library : MetaLibrary
        The library that declares it.
    generating : tuple[str, ...]
        The library families whose instances are being generated around
        this one, outermost first.

    Returns
    -------
    tuple[QiecComputationDecl, ...]
        The generated computations, generated once per process.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-deriving`` if the code that generates the
        instances calls one of them.
    """
    key = (library.digest, family.name)
    found = _LIBRARY_INSTANCES.get(key)
    if found is None:
        expansion = _LibraryPhase(
            Module(statements=(family,)),
            module_name=META_MODULE,
            file_path=str(LIBRARY_DIRECTORY),
            library=library,
            generating=(*generating, family.name),
        ).run()
        found = tuple(
            item.statement
            for item in expansion.generated
            if isinstance(item.statement, QiecComputationDecl)
        )
        _LIBRARY_INSTANCES[key] = found
    return found


_CHECKED_META: OrderedDict[str, QiecModule] = OrderedDict()
"""Checked meta modules by the digest of their source, most recent last."""

_CHECKED_META_LIMIT = 32
"""How many checked meta modules a process keeps."""


META_MODULE = "meta"
"""The module name every meta module's identities derive from.

Meta modules are checked and evaluated within one check and never leave the
process, so they share one name; that lets the library's checked
computations, which derive their identities from it, be reused by every
meta module.
"""


LIBRARY_NAMESPACE = "meta-library"
"""The store namespace of checked meta-phase libraries."""

DERIVATION_NAMESPACE = "meta-derivation"
"""The store namespace of derived declarations, one entry per request."""

_IN_PROCESS = "in-process"
"""The engine part of the key of a derivation this process keeps in memory."""

_DERIVED: OrderedDict[str, bytes] = OrderedDict()
"""The derivations this process made outside a persisting block, by key."""

_KEPT_LIMIT = 4096
"""The most entries of one kind kept in memory; the least recently used goes first."""


META_CHECK_NAMESPACE = "meta-check"
"""The store namespace of the checks of modules' own meta code, and the kind of
their keys."""

_CHECK_PASSED = b"passed"
"""The entry of a check that passed; one that fails is not kept."""

_CHECKED: OrderedDict[str, bytes] = OrderedDict()
"""The checks of modules' own meta code this process made, by key."""


def _remember(kept: OrderedDict[str, bytes], key: str, payload: bytes) -> None:
    """Keep an entry this process made, for a later meta phase of it.

    Parameters
    ----------
    kept : OrderedDict[str, bytes]
        The entries kept, least recently used first.
    key : str
        The entry's key under `_IN_PROCESS`.
    payload : bytes
        Its stored form.
    """
    kept[key] = payload
    kept.move_to_end(key)
    while len(kept) > _KEPT_LIMIT:
        kept.popitem(last=False)


def _unplaced(value: CoreJson, line: int, col: int) -> CoreJson:
    """The stored form of a generated syntax tree, with its positions left out.

    Parameters
    ----------
    value : CoreJson
        The tree's JSON form.
    line : int
        The line of the site the tree was generated at.
    col : int
        The column of that site.

    Returns
    -------
    CoreJson
        The tree with null for the line and column of every node.

    Raises
    ------
    ValueError
        If a node is at another position. Quoted syntax has no positions,
        so every declaration read from it is at its site throughout.
    """
    if isinstance(value, dict):
        if "line" in value and (value["line"], value.get("col")) != (line, col):
            raise ValueError(
                f"generated syntax at line {value['line']}, col {value.get('col')} "
                f"is not at its site, line {line}, col {col}"
            )
        return {
            key: None if key in _PLACES else _unplaced(item, line, col)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_unplaced(item, line, col) for item in value]
    return value


def _placed(value: CoreJson, line: int, col: int) -> CoreJson:
    """A stored syntax tree at a site.

    Parameters
    ----------
    value : CoreJson
        The stored form (`_unplaced`).
    line : int
        The site's line.
    col : int
        The site's column.

    Returns
    -------
    CoreJson
        The tree with every node at the site.
    """
    if isinstance(value, dict):
        places = {"line": line, "col": col}
        return {
            key: places[key] if key in _PLACES else _placed(item, line, col)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_placed(item, line, col) for item in value]
    return value


_PLACES = frozenset({"line", "col"})
"""The fields of a syntax node that say where it is."""


class _ProbedName(str):
    """An instance name that records the names it is compared with.

    A deriving handler that reads its instance names by membership alone
    (`_MetaPhase._membership_only`) only ever compares them for equality,
    inside the library's ``seq_contains``; the names compared with are the
    names the handler asked about.
    """

    _queries: set[str]

    def __new__(cls, value: str, queries: set[str]) -> _ProbedName:
        item = super().__new__(cls, value)
        item._queries = queries
        return item

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            self._queries.add(str.__str__(other))
        return str.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        if isinstance(other, str):
            self._queries.add(str.__str__(other))
        return str.__ne__(self, other)

    __hash__ = str.__hash__


def _encode_derivation(
    request: _DerivingRequest,
    produced: Sequence[GeneratedDeclaration],
    queried: Mapping[str, bool] | None = None,
) -> bytes:
    """The stored form of one derivation's declarations.

    Parameters
    ----------
    request : _DerivingRequest
        The request, at whose site every generated node is.
    produced : Sequence[GeneratedDeclaration]
        Its declarations.
    queried : Mapping[str, bool] or None
        For a handler that reads its instance names by membership alone,
        each name it asked about and whether it was present; the stored
        derivation is read again only where every answer is the same.

    Returns
    -------
    bytes
        JSON text: each declaration with its generator and digest, and no
        source position.

    Raises
    ------
    ValueError
        If a generated node is not at the request's site.
    """
    return json.dumps(
        {
            "queried": None if queried is None else dict(queried),
            "generated": [
                {
                    "name": item.name,
                    "test": isinstance(item.statement, TestDecl),
                    "statement": _unplaced(
                        json.loads(item.statement.model_dump_json()),
                        request.line,
                        request.col,
                    ),
                    "generator": item.provenance.generator,
                    "digest": item.provenance.digest,
                }
                for item in produced
            ],
        },
        sort_keys=True,
    ).encode("utf-8")


def _at_a_builtin_type(name: str) -> bool:
    """Whether a name is a class member's at a type no module declares.

    Parameters
    ----------
    name : str
        A generated declaration's flat name.

    Returns
    -------
    bool
        True for ``String.eq``, false for ``Shape.eq``.
    """
    parts = split_member(name)
    return parts is not None and parts[0] in VALUE_TYPES


def _decode_derivation(
    payload: bytes,
    request: _DerivingRequest,
    generator_position: tuple[int, int],
    instances: frozenset[str],
) -> list[GeneratedDeclaration] | None:
    """Read a stored derivation at a request's site.

    Parameters
    ----------
    payload : bytes
        The stored JSON text.
    request : _DerivingRequest
        The request it is read for, at whose site the declarations are
        placed.
    generator_position : tuple[int, int]
        The line and column of the handler's declaration now.
    instances : frozenset[str]
        The instance names the handler would be given now.

    Returns
    -------
    list[GeneratedDeclaration] or None
        The declarations, or ``None`` when a name the handler asked about
        is now present where it was absent, or absent where it was present.
    """
    data = json.loads(payload)
    queried = data.get("queried")
    if queried is not None and any(
        (name in instances) != bool(present) for name, present in queried.items()
    ):
        return None
    produced: list[GeneratedDeclaration] = []
    for item in data["generated"]:
        text = json.dumps(_placed(item["statement"], request.line, request.col))
        statement = (
            TestDecl.model_validate_json(text)
            if item["test"]
            else Statement.model_validate_json(text)
        )
        produced.append(
            GeneratedDeclaration(
                name=item["name"],
                statement=statement,
                provenance=MetaProvenance(
                    generator=item["generator"],
                    generator_line=generator_position[0],
                    generator_col=generator_position[1],
                    site_line=request.line,
                    site_col=request.col,
                    digest=item["digest"],
                ),
            )
        )
    return produced


class LibraryStore(Protocol):
    """A content-addressed store the checked library can persist in.

    [`ArtifactStore`][quivers.incremental.store.ArtifactStore] is one.
    """

    @property
    def root(self) -> Path:
        """The store's directory."""
        ...

    def get(self, namespace: str, key: str) -> bytes | None:
        """Read an entry's payload, or ``None`` when there is no entry.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.

        Returns
        -------
        bytes | None
            The payload.
        """
        ...

    def remove(self, namespace: str, key: str) -> bool:
        """Remove an entry.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.

        Returns
        -------
        bool
            Whether there was an entry.
        """
        ...

    def put(
        self, namespace: str, key: str, payload: bytes, *, label: str = ""
    ) -> dx.Model:
        """Write an entry.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.
        payload : bytes
            The payload.
        label : str
            A description of the entry.

        Returns
        -------
        dx.Model
            The written entry's record.
        """
        ...


_LIBRARY_STORE: ContextVar[tuple[LibraryStore, str] | None] = ContextVar(
    "meta_library_store", default=None
)
_LIBRARY_CHECKS: dict[str, QiecModule] = {}
_LIBRARY_PERSISTED: set[tuple[Path, str]] = set()


@contextmanager
def persisting_meta_library(
    store: LibraryStore, *, engine: str
) -> Iterator[LibraryStore]:
    """Persist the checked meta-phase library in a store while in the block.

    Every meta phase run inside the block reads the checked library from the
    store, or checks it and writes it there, so a later process with the same
    store and engine reuses it instead of checking it again.

    Parameters
    ----------
    store : LibraryStore
        The store, usually the project's
        ([`ArtifactStore.for_project`][quivers.incremental.store.ArtifactStore.for_project]).
    engine : str
        The digest of the engine that checks the library
        ([`engine_identity`][quivers.incremental.engine.engine_identity]);
        an entry written under another engine is never read.

    Yields
    ------
    LibraryStore
        The store.
    """
    token = _LIBRARY_STORE.set((store, engine))
    try:
        yield store
    finally:
        _LIBRARY_STORE.reset(token)


def library_key(engine: str) -> str:
    """The store key of the checked meta-phase library.

    Parameters
    ----------
    engine : str
        The digest of the engine that checks the library.

    Returns
    -------
    str
        The content-hash-domain digest, of kind ``meta-library-check``, of the
        library's source digest and the engine, so an edit to the library or a
        different engine misses every earlier entry.
    """
    return tagged_digest(
        "meta-library-check",
        {"library": meta_library().digest, "engine": engine},
    )


def checked_library() -> QiecModule:
    """The meta-phase library, checked once per process.

    Inside a `persisting_meta_library` block the library is read from the
    block's store when an earlier process wrote it there, and written there
    otherwise.

    Returns
    -------
    QiecModule
        The library alone, checked under `META_MODULE`.

    Raises
    ------
    StoreError
        If the store's entry does not match its recorded digest.
    TypeError
        If the store's entry holds something other than a QIEC module.
    """
    persistence = _LIBRARY_STORE.get()
    digest = meta_library().digest
    checked = _LIBRARY_CHECKS.get(digest)
    if persistence is None:
        if checked is None:
            checked = _check_library()
            _LIBRARY_CHECKS[digest] = checked
        return checked
    store, engine = persistence
    key = library_key(engine)
    if (store.root, key) in _LIBRARY_PERSISTED and checked is not None:
        return checked
    payload = store.get(LIBRARY_NAMESPACE, key)
    if payload is None:
        if checked is None:
            checked = _check_library()
        store.put(
            LIBRARY_NAMESPACE,
            key,
            exported(checked).encode("utf-8"),
            label="checked meta-phase library",
        )
    elif checked is None:
        checked = _decode_library(payload)
    _LIBRARY_CHECKS[digest] = checked
    _LIBRARY_PERSISTED.add((store.root, key))
    return checked


def _decode_library(payload: bytes) -> QiecModule:
    """Read a persisted checked library.

    Parameters
    ----------
    payload : bytes
        Its qiec-json text.

    Returns
    -------
    QiecModule
        The checked library.

    Raises
    ------
    TypeError
        If the payload holds something other than a QIEC module.
    """
    module = loads(payload)
    if not isinstance(module, QiecModule):
        raise TypeError("a persisted meta-phase library is not a QIEC module")
    return module


def _check_library() -> QiecModule:
    """Check the meta-phase library.

    Returns
    -------
    QiecModule
        The library alone, checked under `META_MODULE`.
    """
    library = meta_library()
    return (
        lowering.QvrQiecLowerer()
        .check(
            lowering.QvrQiecSource(
                syntax=lowering.qiec_projection(Module(statements=library.statements)),
                module_name=META_MODULE,
                file_path=str(LIBRARY_DIRECTORY),
            )
        )
        .module
    )


def _check_meta_module(module: Module, *, file_path: str) -> QiecModule:
    """Check a meta module, reusing the library's checked computations.

    The library's computations are lowered once per process and reused by
    every meta module, and a meta module identical to one already checked
    is not checked again, as when an editor checks the same file twice.
    The module is checked and independently rechecked; it never leaves the
    process, so it is not put through the serialization round trip a
    lowered run-time module passes.

    Parameters
    ----------
    module : Module
        The meta module.
    file_path : str
        The path its diagnostics carry.

    Returns
    -------
    QiecModule
        The checked meta module.
    """
    library = checked_library()
    key = tagged_digest(
        "meta-module-check",
        {
            "library": meta_library().digest,
            "file": file_path,
            "module": canonical_syntax(module),
        },
    )
    cached = _CHECKED_META.get(key)
    if cached is not None:
        _CHECKED_META.move_to_end(key)
        return cached
    checked = (
        lowering.QvrQiecLowerer()
        .check(
            lowering.QvrQiecSource(
                syntax=lowering.qiec_projection(module),
                module_name=META_MODULE,
                file_path=file_path,
                prechecked=library,
                phase_one=True,
            )
        )
        .module
    )
    _CHECKED_META[key] = checked
    while len(_CHECKED_META) > _CHECKED_META_LIMIT:
        _CHECKED_META.popitem(last=False)
    return checked


def _binder_names(binders: Iterable[QiecBinder]) -> frozenset[str]:
    """The names a telescope binds.

    Parameters
    ----------
    binders : Iterable[QiecBinder]
        The binders.

    Returns
    -------
    frozenset[str]
        Their names.
    """
    return frozenset(
        binder.name
        for binder in binders
        if isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder)
    )


def _node_line(node: HeldValue, fallback: int) -> int:
    """A syntax node's line, or the enclosing statement's.

    Parameters
    ----------
    node : HeldValue
        The node.
    fallback : int
        The enclosing statement's line.

    Returns
    -------
    int
        The node's line when it records one.
    """
    line = getattr(node, "line", None)
    return line if isinstance(line, int) and line else fallback


def _node_col(node: HeldValue, fallback: int) -> int:
    """A syntax node's column, or the enclosing statement's.

    Parameters
    ----------
    node : HeldValue
        The node.
    fallback : int
        The enclosing statement's column.

    Returns
    -------
    int
        The node's column when it records a line.
    """
    col = getattr(node, "col", None)
    return col if isinstance(col, int) and getattr(node, "line", 0) else fallback


def _type_names(family: QiecFamilyDecl | QiecTypeExpr) -> frozenset[str]:
    """The type and index sort names a declaration or a type mentions.

    Parameters
    ----------
    family : QiecFamilyDecl or QiecTypeExpr
        The family's declaration, or a written type.

    Returns
    -------
    frozenset[str]
        Every name that a type or index binder in it refers to.
    """
    names: set[str] = set()
    for node in _nodes(family):
        if isinstance(node, QiecTypeName | QiecUserIndexSort):
            names.add(node.name)
        elif isinstance(node, QiecTypeApplication):
            names.add(node.constructor)
    return frozenset(names)


def _authored_names(module: Module) -> frozenset[str]:
    """Every string in a module, so generated names avoid authored ones.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    frozenset[str]
        The strings.
    """
    return frozenset(node for node in _nodes(module) if isinstance(node, str))


def _is_declarations_type(type_: QiecTypeExpr) -> bool:
    """Whether a declared type is ``SynDecl`` or ``Seq[SynDecl]``.

    Parameters
    ----------
    type_ : QiecTypeExpr
        The type as written.

    Returns
    -------
    bool
        Whether it is one of the two types a splice accepts.
    """
    if isinstance(type_, QiecTypeName):
        return type_.name == _DECLARATION_RESULT
    if isinstance(type_, QiecTypeApplication):
        return (
            type_.constructor == _SEQUENCE
            and not type_.indices
            and len(type_.static_arguments) == 1
            and isinstance(type_.static_arguments[0], QiecTypeName)
            and type_.static_arguments[0].name == _DECLARATION_RESULT
        )
    return False


def _outcome_type(result: QiecTypeExpr, line: int, col: int) -> QiecTypeApplication:
    """``Outcome[result]``.

    Parameters
    ----------
    result : QiecTypeExpr
        The produced type.
    line : int
        The line the type carries.
    col : int
        The column the type carries.

    Returns
    -------
    QiecTypeApplication
        The outcome type.
    """
    return QiecTypeApplication(
        constructor="Outcome", static_arguments=(result,), line=line, col=col
    )


def _render_type(type_: QiecTypeExpr) -> str:
    """Render a source type for a diagnostic.

    Parameters
    ----------
    type_ : QiecTypeExpr
        The type.

    Returns
    -------
    str
        Its source spelling.
    """
    return static_argument_to_source(type_)


def _as_type(
    argument: QiecStaticArgument, line: int, col: int, phase: _MetaPhase
) -> QiecTypeExpr:
    """Narrow a deriving class's static argument to a type.

    Parameters
    ----------
    argument : QiecStaticArgument
        The argument.
    line : int
        The class's line.
    col : int
        The class's column.
    phase : _MetaPhase
        The running phase, for its diagnostics.

    Returns
    -------
    QiecTypeExpr
        The argument.

    Raises
    ------
    QiecDiagnosticError
        If the argument is an index literal; a deriving class takes types.
    """
    if isinstance(argument, QiecIndexLiteral):
        raise phase._fail(
            "a deriving class takes types as static arguments",
            code="qiec-deriving",
            line=line,
            col=col,
        )
    return argument


def _truth(value: HeldValue) -> bool:
    """Read a Boolean value of the reference machine.

    Parameters
    ----------
    value : HeldValue
        The value.

    Returns
    -------
    bool
        The truth value.
    """
    if isinstance(value, torch.Tensor):
        return bool(value.item())
    return bool(value)


def _render_value(universe: MetaUniverse, value: HeldValue) -> str:
    """Render a value of the reference machine in source-like spelling.

    Parameters
    ----------
    universe : MetaUniverse
        The universe, for constructor names.
    value : HeldValue
        The value.

    Returns
    -------
    str
        ``Name(field, ...)`` for a constructor value, a string's quoted
        text, a number, or a tuple's components.
    """
    if isinstance(value, RuntimeConstructor):
        name = universe.name_of(value)
        if not value.fields:
            return name
        inner = ", ".join(_render_value(universe, field) for field in value.fields)
        return f"{name}({inner})"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            item = value.item()
            if isinstance(item, bool):
                return "true" if item else "false"
            return repr(item)
        return repr(value.tolist())
    if isinstance(value, tuple):
        return "(" + ", ".join(_render_value(universe, item) for item in value) + ")"
    return repr(value)


def _shown(checked: QiecModule, universe: MetaUniverse, value: HeldValue) -> str:
    """Render a value the way the module prints it.

    A value whose family has a ``show`` instance in the checked meta module
    (a derived or hand-written one, or a signature sort's ``Sig.S.show``,
    which prints through the module's open notations) is printed by
    running it; the fields of any other constructor value are rendered the
    same way inside its source-like spelling.

    Parameters
    ----------
    checked : QiecModule
        The checked meta module.
    universe : MetaUniverse
        Its universe, for constructor names.
    value : HeldValue
        The value.

    Returns
    -------
    str
        The value's text.
    """
    if isinstance(value, RuntimeConstructor):
        shown = shown_value(checked, value)
        if shown is not None:
            return shown
        name = universe.name_of(value)
        if not value.fields:
            return name
        inner = ", ".join(_shown(checked, universe, field) for field in value.fields)
        return f"{name}({inner})"
    if isinstance(value, tuple):
        return "(" + ", ".join(_shown(checked, universe, item) for item in value) + ")"
    return _render_value(universe, value)


def _called_computation(term: Computation) -> str | None:
    """The computation a lifted binding calls, under any handler around it.

    Parameters
    ----------
    term : Computation
        The binding's computation: a call, or a handler around one.

    Returns
    -------
    str | None
        The called computation's name, or ``None`` for any other term.
    """
    while isinstance(term, Handle):
        term = term.computation
    return term.name if isinstance(term, Call) else None


def _explain(checked: QiecModule, universe: MetaUniverse, wrapper: str) -> str:
    """The values a false assertion was computed from.

    The assertion's computation binds each lifted meta call in turn and
    returns its condition. The value each call returned is reported and,
    when the condition is a binary primitive, the values of its two
    operands, each printed by `_shown`.

    Parameters
    ----------
    checked : QiecModule
        The checked meta module.
    universe : MetaUniverse
        Its universe, for rendering.
    wrapper : str
        The assertion's computation.

    Returns
    -------
    str
        A comma-separated report, empty when nothing more than the
        condition's value can be said.
    """
    computation = next(c for c in checked.computations if c.name == wrapper)
    evaluator = Evaluator(module=checked, fuel=META_FUEL)
    environment: dict = {}
    parts: list[str] = []
    term = computation.body
    while isinstance(term, Bind):
        value = evaluator.evaluate(term.first, environment)
        environment[term.binder] = value
        called = _called_computation(term.first)
        if called is not None:
            parts.append(f"{called} returned {_shown(checked, universe, value)}")
        term = term.then
    if isinstance(term, Return) and isinstance(term.value, PrimitiveApplication):
        operands = term.value.arguments
        if len(operands) == 2:
            left, right = (
                evaluator.evaluate(Return(value=operand), environment)
                for operand in operands
            )
            parts.append(f"left side {_shown(checked, universe, left)}")
            parts.append(f"right side {_shown(checked, universe, right)}")
    return ", ".join(parts)


__all__ = [
    "LIBRARY_NAMESPACE",
    "META_FUEL",
    "LibraryStore",
    "MetaExpansion",
    "StaticAssertion",
    "checked_library",
    "expand_meta",
    "has_meta_surface",
    "library_key",
    "persisting_meta_library",
]
