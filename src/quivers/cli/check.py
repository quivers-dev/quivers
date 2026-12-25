"""``qvr check``: parse and compile .qvr files and report diagnostics.

Implementation
--------------

Each input is a ``.qvr`` file or a dotted module path resolved below the
``--root`` directories. For each:

1. The module graph it roots is loaded and interpreted into one flat
   program (`quivers.dsl.modules`); ``ParseError`` produces a
   ``code="parse"`` diagnostic and a refused import or name a diagnostic
   with the module system's code (``module-cycle``, ``name-private``...).
2. ``Compiler(module).compile()`` is invoked; ``CompileError``
   produces a ``code="compile"`` diagnostic.
3. The constraint solver in [`quivers.dsl.constraints`][quivers.dsl.constraints] walks the
   parsed AST for residuated-universe and effect-typed-application
   well-formedness violations; each emits a ``code="residuated_constraint"``
   or ``code="effect_constraint"`` diagnostic.

4. Every typed hole of the checked module is reported as a ``note`` with
   code ``qiec-hole``: a type hole as ``?A : Type``, and a value hole with
   its goal type and the bindings in scope where it stands. Notes are not
   errors, so a module with holes checks.

5. Every module that matches a signature with laws is checked as a model
   of them by `quivers.dsl.check_signature_laws`, as loading checks it; a
   failing or ill-formed law, or one over a carrier whose values cannot be
   listed or an operation generic over static binders, is a
   ``signature-mismatch`` error.

Successful files emit no diagnostics; on success the human-readable
mode prints ``"OK file.qvr"``.

Exit codes:

- ``0``: every file compiled without diagnostics,
- ``1``: at least one file produced an ``error`` diagnostic,
- ``2``: usage / IO error.
"""

from __future__ import annotations

from functools import partial
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl.modules.elaborate import name_writer
from quivers._values import HeldValue
from quivers.cli._targets import interpret_target, parse_target
from quivers.dsl import (
    CompileError,
    ParseError,
    check_module_language,
    check_signature_laws,
    non_qiec_projection,
)
from quivers.dsl._hole_elaboration import surface_holes
from quivers.dsl.ast_nodes import Module, ProgramDecl
from quivers.dsl.ast_nodes.holes import QiecTypeHole
from quivers.dsl.compiler._validate import validate_family_arg_shapes
from quivers.dsl.constraints import check_constraints
from quivers.dsl.deduction_conservativity import extension_notes
from quivers.dsl.modules import FlatProgram, ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
)
from quivers.effects.checked_program import CheckedProgram
from quivers.dsl.qiec_tooling import (
    analyze_module,
    compile_error_code,
    target_diagnostics,
)
from quivers.qiec.goals import hole_goals, type_hole_names
from quivers.qiec.module import QiecModule
from quivers.qiec.names import split_module

type CheckSeverity = Literal["error", "warning", "note"]
"""The severity of a `CheckDiagnostic`."""


_PARSE_POSITION = re.compile(r"line\s+(\d+),\s*col\s+(\d+)")


class CheckDiagnostic(dx.Model):
    """One structured diagnostic that ``qvr check`` reports for a file.

    Parameters
    ----------
    file : str
        The path of the checked file.
    line : int
        The 1-indexed source line, or ``0`` when the diagnostic has no
        position.
    col : int
        The 1-indexed source column, or ``0`` when the diagnostic has
        no position.
    severity : CheckSeverity
        ``"error"``, ``"warning"``, or ``"note"``.
    code : str
        The stable diagnostic code, such as ``"parse"`` or
        ``"compile"``.
    message : str
        The human-readable description.
    """

    file: str
    line: int
    col: int
    severity: CheckSeverity
    code: str
    message: str


def _normalize_severity(value: str) -> CheckSeverity:
    """Coerce a raw severity string into the typed `CheckSeverity` literal,
    raising on an unknown value."""
    if value == "error":
        return "error"
    if value == "warning":
        return "warning"
    if value == "note":
        return "note"
    raise ValueError(f"unknown severity {value!r}")


def _located(flat: FlatProgram, diagnostic: CheckDiagnostic) -> CheckDiagnostic:
    """Point a diagnostic of the flat program at its module's file and line.

    Parameters
    ----------
    flat : FlatProgram
        The program the diagnostic is about.
    diagnostic : CheckDiagnostic
        A diagnostic whose line is a flat-program line.

    Returns
    -------
    CheckDiagnostic
        The diagnostic at the file and line the flat line comes from; a
        root-module line keeps its file and line.
    """
    location = flat.source_map.locate(diagnostic.line, diagnostic.col)
    if location is None or flat.source_map.module_at(diagnostic.line) == flat.root:
        return diagnostic
    return diagnostic.with_(file=location.file, line=location.line)


def hole_notes(
    qiec_module: QiecModule, module: Module, file: str
) -> list[CheckDiagnostic]:
    """Report every typed hole of a checked module as a goal.

    A module with holes checks; what its author needs back is each hole's
    goal type and the bindings in scope there, which these notes carry.

    Parameters
    ----------
    qiec_module : QiecModule
        The checked module.
    module : Module
        The parsed source, which locates type holes and holds how each
        scope writes the names a goal mentions.
    file : str
        The checked file, named in each note.

    Returns
    -------
    list[CheckDiagnostic]
        One ``qiec-hole`` note per type hole and per value hole occurrence.
    """
    notes: list[CheckDiagnostic] = []
    write = name_writer(module.spellings)
    written = [
        hole
        for hole in surface_holes(module.statements)
        if isinstance(hole, QiecTypeHole)
    ]
    for name in type_hole_names(qiec_module):
        local = split_module(name)[1]
        site = next(
            (hole for hole in written if split_module(hole.name)[1] == local), None
        )
        notes.append(
            CheckDiagnostic(
                file=file,
                line=site.line if site is not None else 0,
                col=site.col if site is not None else 0,
                severity="note",
                code="qiec-hole",
                message="type hole "
                f"?{write(name, 0 if site is None else site.line)} : Type",
            )
        )
    for goal in hole_goals(qiec_module):
        spell = partial(write, line=goal.origin.line or 0)
        notes.append(
            CheckDiagnostic(
                file=file,
                line=goal.origin.line or 0,
                col=goal.origin.column or 0,
                severity="note",
                code="qiec-hole",
                message=f"goal {goal.render(spell)} in {spell(goal.declaration)}",
            )
        )
    return notes


def assumption_notes(
    laws: tuple[AssumedEffectLaw, ...],
    interchanges: tuple[AssumedEffectInterchange, ...],
    file: str,
) -> list[CheckDiagnostic]:
    """Report every effect law and interchange the source takes as assumed.

    An assumption is accepted on trust and never checked, so each is shown
    where it is declared, with the reason its method cannot decide it.

    Parameters
    ----------
    laws : tuple[AssumedEffectLaw, ...]
        The assumed laws, one per law and handler.
    interchanges : tuple[AssumedEffectInterchange, ...]
        The assumed interchanges.
    file : str
        The checked file, named in each note.

    Returns
    -------
    list[CheckDiagnostic]
        One ``assumed-effect-law`` or ``assumed-effect-interchange`` note
        per record, in source order.
    """
    notes = [
        CheckDiagnostic(
            file=file,
            line=record.line,
            col=record.column,
            severity="note",
            code="assumed-effect-law",
            message=record.statement(),
        )
        for record in laws
    ] + [
        CheckDiagnostic(
            file=file,
            line=record.line,
            col=record.column,
            severity="note",
            code="assumed-effect-interchange",
            message=record.statement(),
        )
        for record in interchanges
    ]
    return sorted(notes, key=lambda note: (note.line, note.col))


def _generic_hole_notes(
    flat: FlatProgram,
    checking: QiecModule | None,
    path: Path | str,
    reported: list[CheckDiagnostic],
) -> list[CheckDiagnostic]:
    """Report the holes of generic code that no application instantiates.

    A functor's body is in the checking program, checked once at its
    parameters' signatures, whether or not the run-time program applies
    it; its holes are reported from there.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    checking : QiecModule | None
        The checked checking program (`check_module_language`), which
        `check_file` checks once; ``None`` when there is none.
    path : Path | str
        The checked file.
    reported : list[CheckDiagnostic]
        The diagnostics already reported, whose hole notes are not repeated.

    Returns
    -------
    list[CheckDiagnostic]
        One ``qiec-hole`` note per hole of the checking program not already
        reported.
    """
    if checking is None or flat.checking is None:
        return []
    seen = {(note.line, note.col) for note in reported if note.code == "qiec-hole"}
    return [
        note
        for note in hole_notes(checking, flat.checking, str(path))
        if note.message.startswith("goal ") and (note.line, note.col) not in seen
    ]


def checked_program_notes(
    module: Module, env: Mapping[str, HeldValue], file: str
) -> list[CheckDiagnostic]:
    """A note for each program of a module that runs as its checked computation.

    Such a program loads and runs on the reference machine, but has no
    compiled steps to fit, so the note gives the reason the compiler kept:
    the call it could not lower, located where it is written.

    Parameters
    ----------
    module : Module
        The parsed source, which declares the programs.
    env : Mapping[str, HeldValue]
        The compiled environment, by name.
    file : str
        The checked file, named in each note.

    Returns
    -------
    list[CheckDiagnostic]
        One ``checked-program`` note per such program, in declaration
        order.
    """
    notes: list[CheckDiagnostic] = []
    for statement in module.statements:
        if not isinstance(statement, ProgramDecl):
            continue
        program = env.get(statement.name)
        if not isinstance(program, CheckedProgram):
            continue
        refusal = program.refusal
        line, col, reason = statement.line, statement.col, str(refusal)
        if isinstance(refusal, CompileError):
            reason = refusal.message
            if refusal.line > 0:
                line, col = refusal.line, refusal.col
        notes.append(
            CheckDiagnostic(
                file=file,
                line=line,
                col=col,
                severity="note",
                code="checked-program",
                message=(
                    f"program {statement.name!r} runs as its checked computation "
                    f"on the reference machine and has no compiled steps to fit: "
                    f"{reason}"
                ),
            )
        )
    return notes


def _law_diagnostics(flat: FlatProgram, checked: QiecModule) -> list[CheckDiagnostic]:
    """Check the laws of every signature a module matches, as loading does.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    checked : QiecModule
        The checked module of its run-time program.

    Returns
    -------
    list[CheckDiagnostic]
        One ``signature-mismatch`` error for a law a matching module fails
        or a law that is ill-formed, located at the match; empty when every
        law is checked or assumed.
    """
    if not flat.laws:
        return []
    try:
        check_signature_laws(flat, checked)
    except ModuleError as error:
        location = error.diagnostic.location
        return [
            CheckDiagnostic(
                file=location.file,
                line=location.line,
                col=location.column,
                severity="error",
                code=error.code,
                message=error.diagnostic.message,
            )
        ]
    return []


def check_file(
    path: Path | str,
    *,
    target: str | None = None,
    roots: tuple[Path, ...] | None = None,
) -> list[CheckDiagnostic]:
    """Parse, resolve, constraint-check, and compile one module and its imports.

    This is the per-file pipeline behind ``qvr check``. It reports
    failures as diagnostics rather than raising, so an unreadable file
    yields an ``io`` diagnostic and a syntax error a ``parse`` one.

    Parameters
    ----------
    path : Path | str
        The ``.qvr`` file to check, or a dotted module path below
        ``roots``.
    target : str or None
        A transpile target whose missing capabilities are also
        reported, as ``qvr check --target`` does; ``None`` for none.
    roots : tuple[Path, ...] | None
        The directories module paths are relative to; for a file, its
        own directory when omitted, and for a module path the working
        directory.

    Returns
    -------
    list[CheckDiagnostic]
        Every diagnostic the file produces, empty when it checks
        cleanly.
    """
    evidence_diagnostics: list[CheckDiagnostic] = []
    document = Path(path)
    if document.suffix == ".qmd" or (
        document.name.endswith(".qvr.md") and document.is_file()
    ):
        from quivers.literate.publication import verify_document

        try:
            _, problems = verify_document(document, roots=roots)
        except OSError as error:
            return [
                CheckDiagnostic(
                    file=str(path),
                    line=0,
                    col=0,
                    severity="error",
                    code="io",
                    message=str(error),
                )
            ]
        evidence_diagnostics.extend(
            CheckDiagnostic(
                file=str(path),
                line=error.line,
                col=error.column,
                severity="error",
                code=error.code,
                message=str(error),
            )
            for error in problems
        )
        if document.suffix == ".qmd":
            return evidence_diagnostics
    program = parse_target(str(path))
    diags: list[CheckDiagnostic] = []
    try:
        flat = interpret_target(program, roots)
    except (OSError, ValueError) as e:
        return [
            CheckDiagnostic(
                file=str(path),
                line=0,
                col=0,
                severity="error",
                code="io",
                message=f"could not read file: {e}",
            )
        ]
    except ParseError as e:
        match = _PARSE_POSITION.search(str(e))
        line = int(match.group(1)) if match is not None else 0
        col = int(match.group(2)) if match is not None else 0
        diags.append(
            CheckDiagnostic(
                file=str(path),
                line=line,
                col=col,
                severity="error",
                code="parse",
                message=str(e),
            )
        )
        return diags
    except ModuleError as e:
        location = e.diagnostic.location
        suggestions = e.diagnostic.suggestions
        hint = (
            "; did you mean " + " or ".join(repr(name) for name in suggestions) + "?"
            if suggestions
            else ""
        )
        return [
            CheckDiagnostic(
                file=location.file,
                line=location.line,
                col=location.column,
                severity="error",
                code=e.code,
                message=e.diagnostic.message + hint,
            )
        ]
    try:
        checking = check_module_language(
            flat, module_name=flat.root_name, file_path=str(path)
        )
    except ModuleError as e:
        location = e.diagnostic.location
        return [
            CheckDiagnostic(
                file=location.file,
                line=location.line,
                col=location.column,
                severity="error",
                code=e.code,
                message=e.diagnostic.message,
            )
        ]
    except QiecDiagnosticError as e:
        # The check has already moved the refusal to its module's file.
        return [
            CheckDiagnostic(
                file=e.file,
                line=e.line,
                col=e.column,
                severity="error",
                code=e.code,
                message=e.message,
            )
        ]
    except CompileError as e:
        return [
            CheckDiagnostic(
                file=str(path),
                line=e.line,
                col=e.col,
                severity="error",
                code=compile_error_code(e),
                message=e.message,
            )
        ]
    module = flat.module

    compiler_module = non_qiec_projection(module)
    # Constraint solver runs before compile so users see structural
    # diagnostics even when compilation would also fail.
    diags.extend(
        CheckDiagnostic(
            file=str(path),
            line=v.line,
            col=v.col,
            severity=_normalize_severity(v.severity),
            code=v.code,
            message=v.message,
        )
        for v in check_constraints(compiler_module)
    )

    # Family argument-shape pass: arity and elementwise compatibility
    # against the distribution's `arg_constraints`. Surfaces the
    # ``implicit-family-defaults`` warning and ``family-arg-shape``
    # errors / warnings.
    family_diags = [
        CheckDiagnostic(
            file=str(path),
            line=v.line,
            col=v.col,
            severity=_normalize_severity(v.severity),
            code=v.code,
            message=v.message,
        )
        for v in validate_family_arg_shapes(compiler_module)
    ]
    diags.extend(family_diags)
    has_family_shape_error = any(
        d.code == "family-arg-shape" and d.severity == "error" for d in family_diags
    )
    try:
        analysis = analyze_module(
            module,
            module_name=flat.root_name,
            file_path=str(path),
            compile_categorical=not has_family_shape_error,
        )
    except CompileError as error:
        # A module with no QIEC surface has no tooling analysis to keep a
        # refusal the compiler raises while it is built; it is located.
        diags.append(
            _located(
                flat,
                CheckDiagnostic(
                    file=str(path),
                    line=error.line,
                    col=error.col,
                    severity="error",
                    code=compile_error_code(error),
                    message=error.message,
                ),
            )
        )
        return diags
    diags[:0] = [
        CheckDiagnostic(
            file=str(path),
            line=diagnostic.line,
            col=diagnostic.col,
            severity="error",
            code=diagnostic.code,
            message=diagnostic.message,
        )
        for diagnostic in analysis.qiec_diagnostics
    ]
    if has_family_shape_error:
        # Skip compile: the wider compiler would crash on shape-mismatched
        # args before we get a useful diagnostic.
        return diags

    if analysis.compile_error is not None:
        error = analysis.compile_error
        # The QIEC core and the statement pass check some causes alike, a
        # judgment or a lexicon among them; one cause is reported once.
        cause = error.message
        if not any(
            diagnostic.severity == "error"
            and (diagnostic.line, diagnostic.col) == (error.line, error.col)
            and diagnostic.message == cause
            for diagnostic in diags
        ):
            diags.append(
                CheckDiagnostic(
                    file=str(path),
                    line=error.line,
                    col=error.col,
                    severity="error",
                    code=compile_error_code(error),
                    message=error.message,
                )
            )

    law_diags: list[CheckDiagnostic] = []
    if analysis.qiec_module is not None:
        for experiment in module.experiments:
            if (
                experiment.infer.method != "learn"
                or experiment.links
                or experiment.handlers
            ):
                continue
            from quivers.learning.qvr import validate_learning_entry

            try:
                validate_learning_entry(analysis.qiec_module, experiment.program)
            except ValueError as error:
                diags.append(
                    CheckDiagnostic(
                        file=str(path),
                        line=experiment.infer.line,
                        col=experiment.infer.col,
                        severity="error",
                        code="experiment-learning",
                        message=str(error),
                    )
                )
        diags.extend(hole_notes(analysis.qiec_module, module, str(path)))
        diags.extend(
            assumption_notes(
                analysis.assumed_effect_laws,
                analysis.assumed_effect_interchanges,
                str(path),
            )
        )
        # A law's refusal is located at the match in its module's own file.
        law_diags = _law_diagnostics(flat, analysis.qiec_module)
    diags.extend(_generic_hole_notes(flat, checking, path, diags))
    if analysis.compile_error is None:
        diags.extend(
            CheckDiagnostic(
                file=str(path),
                line=verdict.line,
                col=verdict.col,
                severity="note",
                code="deduction-extension",
                message=(
                    f"deduction {verdict.deduction} extends {verdict.signature}: "
                    f"{verdict.classification}, since {verdict.reason}; results of "
                    f"generic code over {verdict.signature} hold for "
                    f"{verdict.signature} only"
                ),
            )
            for verdict in extension_notes(module, checked_env=analysis.env)
        )
        diags.extend(checked_program_notes(module, analysis.env, str(path)))

    if target is not None and analysis.qiec_module is not None:
        diags.extend(
            CheckDiagnostic(
                file=str(path),
                line=diagnostic.line,
                col=diagnostic.col,
                severity="error",
                code=diagnostic.code,
                message=diagnostic.message,
            )
            for diagnostic in target_diagnostics(analysis.qiec_module, module, target)
        )

    return [
        *(_located(flat, diagnostic) for diagnostic in diags),
        *law_diags,
        *evidence_diagnostics,
    ]


def main(
    files: list[str],
    *,
    json_output: bool = False,
    target: str | None = None,
    roots: tuple[Path, ...] | None = None,
) -> int:
    """Run ``qvr check`` on a list of paths.

    Parameters
    ----------
    files : list of str
        ``.qvr`` files or dotted module paths.
    json_output : bool
        When True, emit a single JSON document on stdout containing
        the full diagnostic list. When False (default), emit
        human-readable lines.
    target : str | None
        A transpile target whose missing capabilities are also reported.
    roots : tuple[Path, ...] | None
        The directories module paths are relative to.

    Returns
    -------
    int
        Exit code. 0 on full success; 1 on any error diagnostic.
    """
    paths = [Path(f) for f in files]
    # Each target's diagnostics stay with it: a diagnostic located in a
    # module the target imports names that module's file, and the target
    # still failed.
    results = [(p, check_file(p, target=target, roots=roots)) for p in paths]
    all_diags = [d for _, diagnostics in results for d in diagnostics]

    has_error = any(d.severity == "error" for d in all_diags)

    if json_output:
        payload = {
            "files": [str(p) for p in paths],
            "diagnostics": [d.model_dump() for d in all_diags],
            "ok": not has_error,
        }
        sys.stdout.write(json.dumps(payload, indent=2))
        sys.stdout.write("\n")
    else:
        for d in all_diags:
            loc = f"{d.file}:{d.line}:{d.col}" if d.line else d.file
            sys.stderr.write(f"{loc}: {d.severity}[{d.code}]: {d.message}\n")
        for p, diagnostics in results:
            if not diagnostics:
                sys.stdout.write(f"OK {p}\n")
        if has_error:
            sys.stderr.write(
                f"\n{sum(1 for d in all_diags if d.severity == 'error')} "
                f"error(s) across {len(paths)} file(s)\n"
            )

    return 1 if has_error else 0


__all__ = [
    "CheckDiagnostic",
    "CheckSeverity",
    "check_file",
    "hole_notes",
]
