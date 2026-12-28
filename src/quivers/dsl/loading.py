"""Load, compile, and check QVR source as the package's entry points.

`quivers.dsl` re-exports these: `check_flat_program` is the one check a flat
program passes to be accepted by any entry point, `load` and `loads` compile
a file or text into a trainable `Program` through it, `load_deduction` loads
one standalone deduction, `check_module_language` checks a module's language
without compiling it, and `check_signature_laws` reports the laws of a
signature.
"""

from collections.abc import Iterable, Mapping, Sequence

from pathlib import Path
from typing import Literal

import didactic.api as dx


from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.compiler import Compiler, CompileError
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
)
from quivers.dsl.compiler._checked_lowerings import (
    DirectLowerings,
    lowering_key,
    using_checked_lowerings,
)
from quivers.dsl.compiler._checked_verdicts import VERDICT_TAG, checked_verdicts
from quivers.qiec.content_hash import CoreJson, content_digest, tagged_digest

from quivers.qiec.holes import HoleError, refuse_holes

from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.types import TypeExpr, render_static


from quivers.dsl.modules import (
    FlatProgram,
    MappingLoader,
    ModuleDiagnostic,
    ModuleError,
    SourceLocation,
    interpret,
    interpret_file,
    interpret_source,
    module_error,
)

from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.emit import _emit_let_expr
from quivers.dsl.modules.signature_laws import SignatureLawText, theory_equation
from quivers.dsl.modules.elaborate import (
    LawObligation,
    LawOperation,
    name_writer,
    written_message,
    written_refusal,
)

from quivers.dsl.theories import (
    TheoryError,
    TheoryLayer,
    TheoryValue,
    check_instance,
    finite_values,
    named_type,
    signature_theory,
)

from quivers.dsl.theories.carriers import CarrierError

from quivers.testing.laws import LawFailure, LawUntestable, law_at_instance


from quivers.dsl.program_elaboration import CodomainRefusal, codomain_refusals_last
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


from quivers.dsl.qiec_lowering import (
    lower_qvr_to_qiec,
)

from quivers.family_catalog import FamilyCatalog

from quivers.program import Program

from quivers.stochastic.agenda import DeductionSystem


def refuse_unfilled(flat: FlatProgram, file_path: str) -> None:
    """Refuse a flat program that needs a hole no link fills.

    Such a program is checked through its checking program, but has no
    run-time program to compile or run.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    file_path : str
        The root module's file.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` naming every unfilled hole.
    """
    if flat.unfilled:
        raise module_error(
            "hole-unfilled",
            "the program needs holes no link fills: "
            + ", ".join(".".join(hole.path) for hole in flat.unfilled)
            + "; fill each with `link <hole> = <module>`",
            SourceLocation(file=file_path),
        )


def _compile_flat(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    data: dict | None,
    members: Iterable[str] = (),
) -> Program:
    """Check and compile a flat program, as `load` and `loads` do.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The compiled module's name.
    file_path : str
        The root module's file.
    data : dict | None
        Bindings for ``from_data("KEY")`` initializers.
    members : Iterable[str]
        Generated relation and string-graph members to declare beyond those
        the source names.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    CompileError
        If the flat program does not compile; an error in an imported
        module names that module's file and line.
    QiecDiagnosticError
        If its QIEC surface does not check.
    ModuleError
        With code ``hole-unfilled`` if the program needs a hole that no
        link fills (the package itself still checks), or a module-layer
        code from `check_module_language` and `check_signature_laws`.
    """
    return check_flat_program(
        flat,
        module_name=module_name,
        file_path=file_path,
        data=data,
        members=members,
        compiled=True,
    ).compiled()


def check_module_language(
    flat: FlatProgram,
    *,
    module_name: str = "source",
    file_path: str = "<source>",
    data: dict | None = None,
) -> QiecModule | None:
    """Check a flat program's module layer through its checking program.

    The checking program keeps the abstract families of functor parameters
    and sealed modules abstract, includes every functor's body once at its
    parameters' signatures, and witnesses every signature match with
    generated code (see `FlatProgram.checking`). Compiling it checks
    generic code against signatures alone, client code against sealed
    signatures alone, and every match. A program without signatures,
    functors, sealing, or module parameters has no checking program.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The compiled module's name.
    file_path : str
        The root module's file.
    data : dict | None
        Bindings for ``from_data("KEY")`` initializers.

    Returns
    -------
    QiecModule | None
        The checked core of the checking program, which holds every
        functor body once (typed holes included), or None when the program
        has no checking program.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` when a witnessed match fails, or
        ``module-abstraction`` when generic code uses a hidden family of a
        functor parameter or a sealed module where a concrete type is
        required, as the refusal's types decide
        (`quivers.qiec.abstract_families.concrete_use`).
    CompileError
        If the checking program fails to compile for another reason, with
        its own message.
    QiecDiagnosticError
        If QIEC elaboration of the checking program fails for another
        reason, such as a refusal relating the families of two
        abstractions, with its own code and its message, each item it
        mentions written as the source at the refused use writes it
        (`located_error`).
    """
    if flat.checking is None:
        return None
    compiler = Compiler(flat.checking, module_name=module_name, file_path=file_path)
    if data is not None:
        compiler.bind_data(data)
    try:
        # Checking, not compiling for use: generic code with typed holes is
        # checked around them, and the run-time program is what refuses them.
        compiler.check()
    except (CompileError, QiecDiagnosticError) as error:
        if isinstance(error, QiecDiagnosticError):
            line, column = error.line, error.column
        else:
            line, column = error.line, error.col
        reported = located_error(error, flat)
        message = (
            f"[{reported.code}] {reported.message}"
            if isinstance(reported, QiecDiagnosticError)
            else written_refusal(error, flat.module.spellings)
        )
        for site in flat.checks:
            if site.line == line:
                raise ModuleError(
                    ModuleDiagnostic(
                        code="signature-mismatch",
                        message=f"{site.message}: {message}",
                        location=site.location,
                    )
                ) from error
        located = flat.source_map.locate(line, column)
        location = located or SourceLocation(file=file_path, line=line, column=column)
        if isinstance(reported, QiecDiagnosticError) and reported.concrete_use:
            # The refusal says what it compared: a hidden family of a
            # parameter or a sealed module used where a concrete type is
            # required is generic code relying on what only an
            # instantiation fixes. Any other refusal, including one that
            # relates the families of two abstractions, is reported as it
            # stands.
            raise ModuleError(
                ModuleDiagnostic(
                    code="module-abstraction",
                    message="an abstract family of a functor parameter or a "
                    "sealed module is used as a concrete type: "
                    f"[{reported.code}] {reported.message}",
                    location=location,
                )
            ) from error
        raise reported from error
    return compiler.qiec_module


class LawReport(dx.Model):
    """A law of a module, a model, or a view.

    A view maps each equation of its domain into its codomain. The
    image is either ``established`` by the codomain or explicitly
    ``assumed``. For a module or model the report concerns a law of its
    signature or theory. A ``checked`` law held at every
    assignment of the finite carriers that its guard admits, which decides
    it. A ``tested`` law held at every assignment it was evaluated at, which
    is evidence for it and no proof: generated values of its variables, at
    each instantiation of its free static binders (see
    `quivers.testing.laws.law_at_instance`).

    Attributes
    ----------
    signature : str
        The signature, the model's theory, or the domain and codomain of
        the view.
    instance : str
        The module, model, or view.
    law : str
        The law, as the signature or theory names it; an equation a theory
        includes from another is named ``law of origin``.
    status : {"checked", "tested", "established", "assumed"}
        How the law was decided, tested, or taken as an assumption.
    cases : int
        The assignments a tested law was evaluated at, those its guard
        excludes not counted; 0 for a checked law.
    exhaustive : bool
        Whether a tested law was evaluated at every assignment of every
        instantiation; true for a checked law.
    seed : int | None
        The seed of a tested law's drawn values; None for a checked law.
    instantiations : tuple[str, ...]
        Each instantiation of a tested law's free static binders, such as
        ``State=1, Input=2``.
    within : str
        The tolerance of a law that states its sides are close, as written:
        the largest absolute difference of two corresponding numbers, in
        ``float64``. Such a law is never ``checked``, since its evaluation
        rounds. Empty for an equality.
    """

    signature: str
    instance: str
    law: str
    status: Literal["checked", "tested", "established", "assumed"] = "checked"
    cases: int = 0
    exhaustive: bool = True
    seed: int | None = None
    instantiations: tuple[str, ...] = ()
    within: str = ""


class _Untabulated(ValueError):
    """A law whose carriers cannot all be listed, with the reason.

    Parameters
    ----------
    reason : str
        Why the law cannot be decided at every assignment.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def check_signature_laws(
    flat: FlatProgram, module: QiecModule
) -> tuple[LawReport, ...]:
    """Check each module that matches a signature with laws as a model of them.

    A signature's ``equations`` form a theory over its families and the
    other types its computations take and return (sorts) and its
    computations (operations), composed and checked like a ``theory``
    declaration (see `quivers.dsl.modules.elaborate.LawOperation`). Each
    law is checked in each matching module as a finite model of the law's
    own operations and sorts, by `quivers.dsl.theories.check_instance`,
    when every carrier it quantifies over is a closed type whose values can
    be listed and no operation it applies is generic over static binders.
    Any other law is tested at the module by
    `quivers.testing.laws.law_at_instance`: typed at the module, its free
    ``Nat`` binders instantiated at small sizes, and both sides evaluated
    in exact numbers at generated values of its variables.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    tuple[LawReport, ...]
        One report per law of each obligation, in match order and then in
        the order the signature states its laws, each ``checked`` or
        ``tested``.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` when a law fails (naming the law,
        the instantiation and assignment, and both sides' values), is
        ill-formed, or can be neither checked nor tested (naming the law,
        the module, the reason, and the remedy).
    """
    reports: list[LawReport] = []
    sort_checked: set[tuple[str, str]] = set()
    for obligation in flat.laws:
        location = obligation.location
        # A theory's refusal names it, so each spelling has its own.
        named = (obligation.signature, obligation.written_signature)
        try:
            if named not in sort_checked:
                names = [item.name for item in obligation.operations]
                stated = [theory_equation(text, names) for text in obligation.laws]
                _obligation_theory(
                    obligation,
                    (*obligation.sorts, *obligation.types),
                    obligation.operations,
                    [item for item in stated if item is not None],
                )
                sort_checked.add(named)
            reports.extend(
                _law_report(obligation, text, module, flat.module)
                for text in obligation.laws
            )
        except TheoryError as error:
            raise ModuleError(
                ModuleDiagnostic(
                    code="signature-mismatch",
                    message=f"module {obligation.written_instance} does not satisfy "
                    f"the laws of signature {obligation.written_signature}: "
                    f"{error.message}",
                    location=location,
                )
            ) from error
    return tuple(reports)


def _obligation_theory(
    obligation: LawObligation,
    sorts: Sequence[str],
    operations: Sequence[LawOperation],
    equations: Sequence[EquationDecl],
) -> TheoryValue:
    """The theory of some of a signature's sorts, operations, and laws.

    Parameters
    ----------
    obligation : LawObligation
        The obligation, which names the signature and where it is owed.
    sorts : Sequence[str]
        The sorts.
    operations : Sequence[LawOperation]
        The operations, over those sorts.
    equations : Sequence[EquationDecl]
        The laws.

    Returns
    -------
    TheoryValue
        The theory, named as the match's source writes the signature.

    Raises
    ------
    TheoryError
        If a law is ill-sorted, or panproto refuses the composition.
    """
    return signature_theory(
        obligation.written_signature,
        sorts,
        [(item.name, item.inputs, item.output) for item in operations],
        equations,
        {},
        line=obligation.location.line,
        col=obligation.location.column,
    )


def _law_report(
    obligation: LawObligation,
    text: SignatureLawText,
    module: QiecModule,
    syntax: Module,
) -> LawReport:
    """Check or test one law of a signature in one matching module.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    text : SignatureLawText
        The law.
    module : QiecModule
        The compiled run-time program's checked module.
    syntax : Module
        The run-time program it was checked from.

    Returns
    -------
    LawReport
        The law, ``checked`` at every assignment of its finite carriers or
        ``tested`` at generated values.

    Raises
    ------
    TheoryError
        If the law fails at an assignment of finite carriers (naming it and
        both sides' values), or an operation's realization is not a
        computation of the module.
    ModuleError
        With code ``signature-mismatch`` if the law fails at a tested
        assignment, or can be neither checked nor tested.
    """
    law = text.law
    operations = [
        item
        for item in obligation.operations
        if any(name.name == item.name for name in text.names)
    ]
    realized = {item.symbol: item.value for item in obligation.interpretations}
    equation = theory_equation(text, [item.name for item in obligation.operations])
    if equation is None:
        return _tested_report(obligation, text, module, syntax)
    try:
        carriers = _law_carriers(obligation, operations, realized, module)
    except _Untabulated:
        return _tested_report(obligation, text, module, syntax)
    check_instance(
        _obligation_theory(
            obligation,
            [s for s in (*obligation.sorts, *obligation.types) if s in carriers],
            operations,
            (equation,),
        ),
        obligation.written_instance,
        carriers,
        {item.name: realized[item.name] for item in operations},
        module,
        line=obligation.location.line,
        col=obligation.location.column,
    )
    return LawReport(
        signature=obligation.signature,
        instance=obligation.instance,
        law=law.name,
    )


def _tested_report(
    obligation: LawObligation,
    text: SignatureLawText,
    module: QiecModule,
    syntax: Module,
) -> LawReport:
    """Evaluate a law at one module: at every assignment, or at drawn values.

    A law that is no equation of the signature's theory, since it has a
    guard or a tolerance or applies more than the signature's operations,
    is decided here too when its variables are finite and few.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    text : SignatureLawText
        The law.
    module : QiecModule
        The compiled run-time program's checked module.
    syntax : Module
        The run-time program it was checked from.

    Returns
    -------
    LawReport
        The law, ``checked`` when it is an equality, evaluated in exact
        numbers at every assignment, with no static binder instantiated at
        chosen sizes, and ``tested`` otherwise.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` if the law fails at an assignment,
        or cannot be tested.
    """
    law, tolerance = text.law.name, text.law.tolerance
    try:
        tested = law_at_instance(module, text, syntax=syntax)
    except LawUntestable as error:
        raise _unverifiable_law(
            obligation, law, written_message(error.reason, 0, syntax.spellings)
        ) from error
    except LawFailure as failure:
        found = written_message(failure.message, 0, syntax.spellings)
        raise ModuleError(
            ModuleDiagnostic(
                code="signature-mismatch",
                message=f"module {obligation.written_instance} does not satisfy the "
                f"laws of signature {obligation.written_signature}: law {law!r} {found}",
                location=obligation.location,
            )
        ) from failure
    if tolerance is None and tested.exhaustive and not tested.instantiations:
        return LawReport(
            signature=obligation.signature, instance=obligation.instance, law=law
        )
    return LawReport(
        signature=obligation.signature,
        instance=obligation.instance,
        law=law,
        status="tested",
        cases=tested.cases,
        exhaustive=tested.exhaustive,
        seed=tested.seed,
        instantiations=tested.instantiations,
        within="" if tolerance is None else _emit_let_expr(tolerance),
    )


def _law_carriers(
    obligation: LawObligation,
    operations: Sequence[LawOperation],
    realized: Mapping[str, str],
    module: QiecModule,
) -> dict[str, TypeExpr]:
    """The finite carrier of each sort a law quantifies over.

    A law quantifies over the carriers of the sorts its operations take and
    return. A family's carrier is its realization; any other sort's carrier
    is the type the realizing computations take or return there. The law
    can be decided at every assignment only when every carrier is one
    closed type whose values can be listed, and when no operation it
    applies is generic over static binders, whose carriers are families of
    types over them.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation.
    operations : Sequence[LawOperation]
        The operations the law applies.
    realized : Mapping[str, str]
        What realizes each family sort and operation in the run-time program.
    module : QiecModule
        The compiled run-time program's checked module.

    Returns
    -------
    dict[str, TypeExpr]
        Each sort's carrier type, every one finite.

    Raises
    ------
    _Untabulated
        If an operation is generic over static binders, a sort is carried
        by more than one type, or a carrier's values cannot be listed.
    TheoryError
        If an operation's realization is not a computation of the module.
    """
    for operation in operations:
        if operation.binders:
            raise _Untabulated(
                f"it applies {operation.name!r}, which is generic over the static "
                f"binders {', '.join(operation.binders)}"
            )
    carriers: dict[str, TypeExpr] = {}
    for operation in operations:
        computation = _realizing_computation(
            module, operation.name, realized[operation.name], obligation.location
        )
        types = (
            *(parameter.type for parameter in computation.parameters),
            computation.type.result,
        )
        for sort, type_ in zip(
            (*operation.inputs, operation.output), types, strict=True
        ):
            if sort in obligation.sorts:
                try:
                    carrier = named_type(realized[sort], module)
                except CarrierError as error:
                    raise _Untabulated(
                        f"its sort {sort!r} is carried by {realized[sort]} ({error})"
                    ) from error
            else:
                carrier = type_
            known = carriers.setdefault(sort, carrier)
            if known != carrier:
                raise _Untabulated(
                    f"its sort {sort!r} is carried by both {render_static(known)} "
                    f"and {render_static(carrier)}"
                )
    for sort, carrier in carriers.items():
        try:
            finite_values(carrier, module)
        except CarrierError as error:
            raise _Untabulated(
                f"its sort {sort!r} is carried by {render_static(carrier)} ({error})"
            ) from error
    return carriers


def _unverifiable_law(obligation: LawObligation, law: str, reason: str) -> ModuleError:
    """The refusal of a law the check cannot establish.

    Parameters
    ----------
    obligation : LawObligation
        The match's obligation, which locates the refusal.
    law : str
        The law, as the signature names it.
    reason : str
        Why it can be neither checked nor tested.

    Returns
    -------
    ModuleError
        A ``signature-mismatch`` naming the law, the signature, the module,
        the reason, and the remedy.
    """
    return ModuleError(
        ModuleDiagnostic(
            code="signature-mismatch",
            message=f"law {law!r} of signature {obligation.written_signature} "
            f"cannot be checked in module {obligation.written_instance}: {reason}. A law is checked "
            "at every assignment of carriers whose values can be listed, and "
            "tested at generated values otherwise; state this one as a "
            "`property` over the module's computations, which `qvr test` runs "
            "at the values and numbers it declares",
            location=obligation.location,
        )
    )


def _realizing_computation(
    module: QiecModule, operation: str, name: str, location: SourceLocation
) -> NamedComputation:
    """The computation of the run-time program that realizes an operation.

    Parameters
    ----------
    module : QiecModule
        The compiled run-time program's checked module.
    operation : str
        The operation, for the refusal.
    name : str
        The computation's name.
    location : SourceLocation
        Where the match is required.

    Returns
    -------
    NamedComputation
        The computation.

    Raises
    ------
    TheoryError
        If the module has no computation of that name.
    """
    for computation in module.computations:
        if computation.name == name:
            return computation
    raise TheoryError(
        f"operation {operation!r} is realized by {name!r}, which is not a "
        "computation of the checked module",
        location.line,
        location.column,
    )


class CheckedFlatProgram(ValueModel):
    """A flat program that every entry point accepts, as `check_flat_program` left it.

    Parameters
    ----------
    core
        The checked core the program is identified by: its run-time
        program's, or, for a program that needs holes no link fills, its
        checking program's; ``None`` for a program with no QIEC surface.
    runtime
        The run-time program's checked core, which tests run and a compiled
        program evaluates; ``None`` for a program that needs holes no link
        fills, or one with no QIEC surface.
    program
        The compiled program, when the check compiled it.
    laws
        The equations of each model, the obligations of each view and the
        laws of each matched signature, in that order.
    assumed_effect_laws
        The effect laws the program takes as assumed, located in the file
        that declares each.
    assumed_effect_interchanges
        The handler interchanges the program takes as assumed, located as
        the laws are.
    """

    core: QiecModule | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    runtime: QiecModule | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    program: Program | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    laws: tuple[LawReport, ...] = ()
    assumed_effect_laws: tuple[AssumedEffectLaw, ...] = ()
    assumed_effect_interchanges: tuple[AssumedEffectInterchange, ...] = ()

    def compiled(self) -> Program:
        """The compiled program.

        Returns
        -------
        Program
            The program the check compiled.

        Raises
        ------
        ValueError
            If the check was asked to check the program without compiling
            it.
        """
        if self.program is None:
            raise ValueError(
                "the flat program was checked without compiling it; check it with "
                "compiled=True for its compiled program"
            )
        return self.program


class _Verdict(dx.Model):
    """What a passed check records: the laws it decided, tested or assumed.

    Parameters
    ----------
    laws
        The law reports, in the order the check made them.
    assumed_effect_laws
        The effect laws the program takes as assumed.
    assumed_effect_interchanges
        The handler interchanges the program takes as assumed.
    """

    laws: tuple[LawReport, ...] = ()
    assumed_effect_laws: tuple[AssumedEffectLaw, ...] = ()
    assumed_effect_interchanges: tuple[AssumedEffectInterchange, ...] = ()


def verdict_key(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    members: Iterable[str] = (),
    data_identity: str | None = None,
) -> str:
    """The key of a flat program's verdict, without the compiler's identity.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph: its run-time program, its checking
        program, its witnesses, its law obligations, and its holes.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root file.
    members : Iterable[str]
        The generated members declared although the program does not write
        them.
    data_identity : str | None
        The content identity of the data the program is checked on, or
        None when it is checked without data.

    Returns
    -------
    str
        The digest of the flat program, of the lowering key of its run-time
        program and of its checking program (which cover the names and the
        bytes of every relation table each reads), and of its data.
    """
    chosen = tuple(sorted(members))
    form: dict[str, CoreJson] = {
        "flat": content_digest(flat.model_dump_json().encode("utf-8")),
        "runtime": lowering_key(
            flat.module,
            module_name=module_name,
            file_path=file_path,
            members=chosen,
            elaborate_programs=True,
        ),
        "checking": None
        if flat.checking is None
        else lowering_key(
            flat.checking,
            module_name=module_name,
            file_path=file_path,
            members=(),
            elaborate_programs=True,
        ),
        "data": data_identity,
    }
    return tagged_digest(VERDICT_TAG, form)


def located_error(
    error: CompileError | QiecDiagnosticError, flat: FlatProgram
) -> CompileError | QiecDiagnosticError:
    """An error of the flat program, at the file and line it concerns.

    A diagnostic's line is a flat line; one in an imported module is moved
    to that module's file and line through the program's source map, and
    one in the root module is kept where it is. A refusal writes each
    name it mentions as the scope of its line writes it
    (`written_refusal`), so a refusal names an item as the source at the
    refused use would.

    Parameters
    ----------
    error : CompileError or QiecDiagnosticError
        The error, at a flat line.
    flat : FlatProgram
        The program it arose in.

    Returns
    -------
    CompileError or QiecDiagnosticError
        The refusal with its names written, moved to the imported
        module's file, line, and column when it is in one.
    """
    if isinstance(error, QiecDiagnosticError):
        line, column = error.line, error.column
    else:
        line, column = error.line, error.col
    located = flat.source_map.locate(line, column)
    moved = located is not None and flat.source_map.module_at(line) != flat.root
    if isinstance(error, QiecDiagnosticError):
        return QiecDiagnosticError(
            written_refusal(error, flat.module.spellings),
            code=error.code,
            file=located.file if located is not None and moved else error.file,
            line=located.line if located is not None and moved else error.line,
            column=located.column if located is not None and moved else error.column,
            program=error.program,
            expected=error.expected,
            actual=error.actual,
            operand=error.operand,
            concrete_use=error.concrete_use,
        )
    message = written_refusal(error, flat.module.spellings)
    if located is None or not moved:
        return error.with_message(message)
    return CompileError(f"{located.file}: {message}", located.line, located.column)


def model_law_reports(layer: TheoryLayer) -> tuple[LawReport, ...]:
    """The equations each checked model of a theory was decided to satisfy.

    A model given by interpretations, and a free extension, is checked
    against every equation and rule of its theory at every assignment of
    its finite carriers (`quivers.dsl.theories.models.check_laws_hold`).
    A reduct along a view is not checked: it satisfies the equations the
    view establishes, which the view's own obligations record.

    Parameters
    ----------
    layer : TheoryLayer
        A checked theory layer.

    Returns
    -------
    tuple[LawReport, ...]
        One ``checked`` report per equation and rule of each such model's
        theory, in model order and then in the order the theory lists them.
    """
    reports: list[LawReport] = []
    for model in layer.models.values():
        if model.construction == "reduct":
            continue
        theory = layer.theories[model.theory]
        for member in theory.members:
            if member.kind not in ("eq", "rule"):
                continue
            law = (
                member.local
                if member.origin == theory.name
                else f"{member.local} of {member.origin}"
            )
            reports.append(
                LawReport(signature=theory.name, instance=model.name, law=law)
            )
    return tuple(reports)


def _view_law_reports(layer: TheoryLayer) -> tuple[LawReport, ...]:
    """Report each equation a view must preserve.

    Parameters
    ----------
    layer : TheoryLayer
        The checked theory layer.

    Returns
    -------
    tuple[LawReport, ...]
        The obligations in declaration order. An assumption remains an
        assumption even when its image holds in every available model.
    """
    return tuple(
        LawReport(
            signature=f"{view.domain} -> {view.codomain}",
            instance=view.name,
            law=(
                obligation.equation.local
                if obligation.equation.origin == view.domain
                else obligation.equation.name
            ),
            status=obligation.status,
            exhaustive=False,
        )
        for view in layer.views.values()
        for obligation in view.obligations
    )


def check_flat_program(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    data: dict | None = None,
    data_identity: str | None = None,
    members: Iterable[str] = (),
    compiled: bool = False,
) -> CheckedFlatProgram:
    """Check a flat program as every entry point that accepts one checks it.

    This is the one judgement of well-formedness. `load`, `loads`, the test
    runner (``qvr test``), ``qvr lock``, and ``qvr build`` accept a program
    exactly when it passes; ``qvr check`` reports the same checks as
    diagnostics. It checks, in order:

    1. the module layer, through the checking program
       (`check_module_language`), which also checks every functor body at
       its parameters' signatures;
    2. the run-time program, through `quivers.dsl.compiler.Compiler`: its
       QIEC core, every statement, the judgments and lexicons, the
       theories, views (each obligation established or assumed), and
       models (each equation of the theory at every assignment), and the
       semiring instances. A program that needs holes no link fills has no
       run-time program; its checking program is its core;
    3. the laws of every signature a module matches
       (`check_signature_laws`).

    Compiling adds what only a compiled program needs: no typed hole in the
    checking program and no unfilled hole. Data an entry point runs the
    program on is part of what is checked: an object whose size the data
    give is checked at that size, and without data at its open size. The
    verdict of a program that passes without compiling is kept by the
    command's project cache under the program's key, which holds the keys
    of its checked lowerings and the content identity of its data, so a
    program a command checked once on some data is not checked again until
    its source, its data, its tables, or the compiler change; data with no
    identity given is checked afresh.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root module's file.
    data : dict | None
        The data the program runs on: bindings for ``from_data("KEY")``
        initializers and the parameters that size open objects.
    data_identity : str | None
        The content identity of ``data``, which keys its kept verdict.
    members : Iterable[str]
        Generated relation and string-graph members to declare beyond those
        the source names.
    compiled : bool
        Also compile the run-time program into a trainable `Program`.

    Returns
    -------
    CheckedFlatProgram
        The checked cores, the compiled program when asked for, and the
        laws the check decided or tested.

    Raises
    ------
    ModuleError
        With code ``signature-mismatch`` or ``module-abstraction`` from the
        module layer or a signature's laws, or ``hole-unfilled`` when
        compiling a program that needs a hole no link fills.
    CompileError
        If a statement, judgment, theory, view, model, or semiring is
        refused, or a compiled program would hold a typed hole; an error
        in an imported module names that module's file and line.
    QiecDiagnosticError
        If the QIEC core does not check; located as a `CompileError` is.
    """
    chosen = tuple(members)
    if compiled or (data is not None and data_identity is None):
        return _checked(
            flat,
            module_name=module_name,
            file_path=file_path,
            data=data,
            members=chosen,
            compiled=compiled,
        )
    fresh: list[CheckedFlatProgram] = []

    def judge() -> str:
        checked = _checked(
            flat,
            module_name=module_name,
            file_path=file_path,
            data=data,
            members=chosen,
            compiled=False,
        )
        fresh.append(checked)
        return _Verdict(
            laws=checked.laws,
            assumed_effect_laws=checked.assumed_effect_laws,
            assumed_effect_interchanges=checked.assumed_effect_interchanges,
        ).model_dump_json()

    key = verdict_key(
        flat,
        module_name=module_name,
        file_path=file_path,
        members=chosen,
        data_identity=data_identity,
    )
    verdict = _Verdict.model_validate_json(checked_verdicts().judged(key, judge))
    if fresh:
        return fresh[0]
    # A kept verdict: the program passed; its cores are its lowerings,
    # which the provider of checked lowerings keeps.
    if flat.unfilled:
        checking = (
            None
            if flat.checking is None
            else Compiler(
                flat.checking, module_name=module_name, file_path=file_path
            ).qiec_module
        )
        return CheckedFlatProgram(core=checking, laws=verdict.laws)
    runtime = Compiler(
        flat.module, module_name=module_name, file_path=file_path, members=chosen
    ).qiec_module
    return CheckedFlatProgram(
        core=runtime,
        runtime=runtime,
        laws=verdict.laws,
        assumed_effect_laws=verdict.assumed_effect_laws,
        assumed_effect_interchanges=verdict.assumed_effect_interchanges,
    )


def check_past_codomains(
    flat: FlatProgram,
    refusals: list[CodomainRefusal],
    *,
    module_name: str,
    file_path: str,
) -> CheckedFlatProgram:
    """Check a program as `check_flat_program` does, listing its codomain misfits.

    The rest of the program is checked before the first program whose
    returned values do not fit its codomain is refused, so the accepted
    programs are those `check_flat_program` accepts. Neither the verdict nor
    a lowering is kept, since one made past a refusal is not a checked one.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    refusals : list[CodomainRefusal]
        An empty list, filled with those refusals in the order found.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root module's file.

    Returns
    -------
    CheckedFlatProgram
        The checked cores, when the program is accepted.

    Raises
    ------
    ModuleError, CompileError, QiecDiagnosticError
        As `check_flat_program` raises them.
    """

    def locate(error: QiecDiagnosticError) -> QiecDiagnosticError:
        located = located_error(error, flat)
        assert isinstance(located, QiecDiagnosticError)
        return located

    with (
        codomain_refusals_last(refusals, locate),
        using_checked_lowerings(DirectLowerings()),
    ):
        return _checked(
            flat,
            module_name=module_name,
            file_path=file_path,
            data=None,
            members=(),
            compiled=False,
        )


def _checked(
    flat: FlatProgram,
    *,
    module_name: str,
    file_path: str,
    data: dict | None,
    members: tuple[str, ...],
    compiled: bool,
) -> CheckedFlatProgram:
    """Make every check of `check_flat_program`, with no verdict kept.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    module_name : str
        The name its identities derive from.
    file_path : str
        The root module's file.
    data : dict | None
        Bindings for ``from_data("KEY")`` initializers.
    members : tuple[str, ...]
        Generated members to declare beyond those the source names.
    compiled : bool
        Also compile the run-time program.

    Returns
    -------
    CheckedFlatProgram
        As `check_flat_program` returns it.

    Raises
    ------
    ModuleError, CompileError, QiecDiagnosticError
        As `check_flat_program` raises them.
    """
    checking = check_module_language(
        flat, module_name=module_name, file_path=file_path, data=data
    )
    if compiled:
        if checking is not None:
            # A functor body is in the checking program even when no
            # application puts it in the run-time program; its holes are
            # holes of the module all the same.
            try:
                refuse_holes(
                    checking,
                    action="compilation to PyTorch",
                    write=name_writer((flat.checking or flat.module).spellings),
                )
            except HoleError as error:
                raise CompileError(str(error), 0, 0) from error
        refuse_unfilled(flat, file_path)
    elif flat.unfilled:
        return CheckedFlatProgram(core=checking)
    try:
        compiler = Compiler(
            flat.module, module_name=module_name, file_path=file_path, members=members
        )
        if data is not None:
            compiler.bind_data(data)
        # the QIEC core is checked before the statements on both routes, as
        # compiling checks it, so a module refused by both is refused alike
        if compiled:
            program: Program | None = compiler.compile()
            runtime = compiler.qiec_module
        else:
            runtime = compiler.qiec_module
            compiler.check()
            program = None
    except (CompileError, QiecDiagnosticError) as error:
        raise located_error(error, flat) from error
    laws = model_law_reports(compiler.theory_layer) + _view_law_reports(
        compiler.theory_layer
    )
    if flat.laws and runtime is not None:
        laws += check_signature_laws(flat, runtime)
    return CheckedFlatProgram(
        core=runtime,
        runtime=runtime,
        program=program,
        laws=laws,
        assumed_effect_laws=tuple(
            _located_record(record, flat) for record in compiler.assumed_effect_laws
        ),
        assumed_effect_interchanges=tuple(
            _located_record(record, flat)
            for record in compiler.assumed_effect_interchanges
        ),
    )


def _located_record[Assumed: (AssumedEffectLaw, AssumedEffectInterchange)](
    record: Assumed, flat: FlatProgram
) -> Assumed:
    """Locate an assumption record in the file that declares it.

    Parameters
    ----------
    record : AssumedEffectLaw or AssumedEffectInterchange
        The record, located in the flat program.
    flat : FlatProgram
        The interpreted module graph.

    Returns
    -------
    AssumedEffectLaw or AssumedEffectInterchange
        The record at its module's file and line; a root-module record is
        returned as it is.
    """
    located = flat.source_map.locate(record.line, record.column)
    if located is None or flat.source_map.module_at(record.line) == flat.root:
        return record
    return record.with_(file=located.file, line=located.line, column=located.column)


def loads(
    source: str | bytes,
    *,
    data: dict | None = None,
    modules: Mapping[str, str] | None = None,
    roots: tuple[str | Path, ...] = (),
    file_path: str | Path | None = None,
    members: Iterable[str] = (),
) -> Program:
    """Compile .qvr source text into a trainable Program.

    The source is the root module. Its imports are found in ``modules``
    first and then below ``roots``; the module graph is interpreted into
    one flat program, which is compiled.

    Parameters
    ----------
    source : str or bytes
        The ``.qvr`` source as text or UTF-8 bytes.
    data : dict, optional
        Maps string keys to tensors (or tensor-like objects) for
        any ``from_data("KEY")`` initializers in the source. The
        compiler looks each key up at compile time; an unknown key
        raises `CompileError`.
    modules : Mapping[str, str], optional
        Module sources by dotted module path, for imports.
    roots : tuple[str | Path, ...]
        Directories imported module paths are relative to.
    file_path : str, Path, or None
        The file the source was read from, which the module's relative
        file references (the table of a table-backed relation) are read
        against, and which diagnostics name; None for text with no file.
    members : Iterable[str]
        Generated members to declare and check beyond those the source
        names, such as ``("R.best",)``: a text relation or string graph
        declares only the queries and renderings that are used.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    ParseError
        If ``source`` or a module it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    CompileError
        If the flat program does not compile.
    """
    flat = interpret_source(
        source.decode("utf-8") if isinstance(source, bytes) else source,
        loader=MappingLoader(modules) if modules else None,
        roots=roots,
    )
    return _compile_flat(
        flat,
        module_name="source",
        file_path="<source>" if file_path is None else str(file_path),
        data=data,
        members=members,
    )


def _file_program(
    path: str | Path, roots: tuple[str | Path, ...] | None
) -> FlatProgram:
    if roots is None:
        # The package builder itself uses the DSL compiler.
        from quivers.packages.workspace import load_package_file

        graph = load_package_file(path)
        if graph is not None:
            return interpret(graph)
    return interpret_file(path, roots=roots)


def load(
    path: str | Path,
    *,
    data: dict | None = None,
    roots: tuple[str | Path, ...] | None = None,
    members: Iterable[str] = (),
) -> Program:
    """Load and compile a .qvr or .qvr.md file into a trainable Program.

    A package module resolves imports in its package's build. A loose file
    resolves them relative to its own directory. Explicit ``roots`` override
    both defaults.

    Parameters
    ----------
    path : str | Path
        The source file. Its name without the source suffix names the module.
    data : dict, optional
        Maps string keys to tensors for any ``from_data("KEY")``
        initializers in the file, as in `loads`.
    roots : tuple[str | Path, ...], optional
        Directories module paths are relative to.
    members : Iterable[str]
        Generated members to declare beyond those the file names, as in
        `loads`.

    Returns
    -------
    Program
        The compiled program.

    Raises
    ------
    OSError
        If the file cannot be read.
    ParseError
        If the file or a module it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    CompileError
        If the flat program does not compile.
    """
    flat = _file_program(path, roots)
    return _compile_flat(
        flat,
        module_name=flat.root_name,
        file_path=str(path),
        data=data,
        members=members,
    )


def load_deduction(
    path: str | Path, name: str, *, roots: tuple[str | Path, ...] | None = None
) -> DeductionSystem:
    """Load one standalone deduction on the agenda backend.

    Resolve imports as in `load` and expand grammar parts before compiling the deduction.
    This is useful for grammars run directly on input tokens and chart axioms.
    Use `load` for models that also need their checked QIEC programs.
    """
    flat = _file_program(path, roots)
    compiler = Compiler(
        flat.module,
        module_name=flat.root_name,
        file_path=str(path),
        lower_qiec=False,
    )
    return compiler.compile_deduction(name)


def lower_flat_to_qiec(
    flat: FlatProgram,
    *,
    module_name: str = "source",
    file_path: str = "<source>",
    elaborate_programs: bool = True,
    families: FamilyCatalog | None = None,
) -> QiecModule:
    """Check and lower an interpreted module graph to one QIEC module.

    This is the QIEC route of `loads` and `load`: the module layer is
    checked through the checking program, the flat program is lowered by
    `lower_qvr_to_qiec`, and the laws of every matched signature are
    checked against the lowered module.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph (`quivers.dsl.modules.interpret_source`
        or `quivers.dsl.modules.interpret_file`).
    module_name : str
        Name the stable identities derive from.
    file_path : str
        The root module's file, recorded on diagnostics.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    families : FamilyCatalog | None
        Compilation-local custom distribution contracts and native bindings.

    Returns
    -------
    QiecModule
        The checked, lowered module.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` if the program needs a hole no link
        fills, or a module-layer code from `check_module_language` and
        `check_signature_laws`.
    QiecDiagnosticError
        If lowering rejects the flat program; a diagnostic in an imported
        module names that module's file and line.
    CompileError
        If the checking program fails to compile.
    """
    check_module_language(flat, module_name=module_name, file_path=file_path)
    refuse_unfilled(flat, file_path)
    try:
        module = lower_qvr_to_qiec(
            flat.module,
            module_name=module_name,
            file_path=file_path,
            elaborate_programs=elaborate_programs,
            families=families,
        )
    except QiecDiagnosticError as error:
        raise located_error(error, flat) from error
    check_signature_laws(flat, module)
    return module


__all__ = [
    "CheckedFlatProgram",
    "check_flat_program",
    "check_module_language",
    "LawReport",
    "check_signature_laws",
    "loads",
    "load",
    "load_deduction",
    "lower_flat_to_qiec",
]
