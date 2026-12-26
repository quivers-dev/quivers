"""Check experiment bindings in the editor using the declarations in scope."""

from __future__ import annotations

from functools import partial

from quivers.cli.repl_session import Diagnostic
from quivers.dsl.ast_nodes import Module
from quivers.dsl.modules.elaborate import name_writer
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.experiments._preparation import check_experiment_bindings
from quivers.experiments.errors import ExperimentError
from quivers.qiec.module import QiecModule
from quivers.qiec.types import render_static


def analyze_experiment_bindings(
    syntax: Module, module: QiecModule, file: str
) -> tuple[list[Diagnostic], dict[tuple[int, int], str]]:
    """Return diagnostics and types of experiment locals without opening data."""
    diagnostics: list[Diagnostic] = []
    types: dict[tuple[int, int], str] = {}
    write = name_writer(syntax.spellings)
    for experiment in syntax.experiments:
        # The experiment can select a different module graph from the
        # document's graph. The experiment planner checks the linked graph.
        if experiment.links:
            continue
        if experiment.infer.method == "learn" and not experiment.handlers:
            from quivers.learning.qvr import validate_learning_entry

            try:
                validate_learning_entry(module, experiment.program)
            except ValueError as error:
                diagnostics.append(
                    Diagnostic(
                        message=str(error),
                        code="experiment-learning",
                        line=experiment.infer.line,
                        col=experiment.infer.col,
                        severity="error",
                    )
                )
        if not experiment.bindings and not experiment.data:
            continue
        try:
            checked, stages = check_experiment_bindings(
                module, syntax, file, experiment
            )
        except (ExperimentError, QiecDiagnosticError) as error:
            diagnostics.append(
                Diagnostic(
                    message=error.message,
                    code=error.code,
                    line=error.line,
                    col=error.column,
                    severity="error",
                )
            )
        else:
            outputs = {item.name: item.type.result for item in checked.computations}
            for stage in stages:
                binder = stage.source.binder
                types[binder.line, binder.col] = render_static(
                    outputs[stage.entry], partial(write, line=binder.line)
                )
    return diagnostics, types
