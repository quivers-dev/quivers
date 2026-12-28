"""Every target transpiles a module that imports a standard library module.

A standard library module contributes data families, computations,
deduction signatures, meta helpers, and judgments to the module that
imports it. A program that uses none of them is the same program whatever
it imports: every target renders it, or refuses it with a reason it names,
and never meets a declaration it has no account of. A module whose
computations reach the importer's flat program renders them alongside the
program, so the rendering may differ from the program's alone; one that
contributes only compile-time declarations renders the program as is.
"""

from __future__ import annotations

import pytest

import quivers.transpile._support as support
from quivers.dsl.modules import interpret_source
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile._diagnostics import UnregisteredRefusalKind

PROGRAM = """object X : Real 1

program model : X -> X
    observe y <- Normal(loc=0.3, scale=0.7)
    return y

export model
"""

MODULES = (
    "std.data",
    "std.fn",
    "std.layers",
    "std.math",
    "std.semiring",
    "std.syntax.lambda",
    "std.syntax.types",
    "std.grammar",
    "std.grammar.ccg",
    "std.grammar.lambek",
    "std.grammar.ccg.semantics",
)

COMPILE_TIME = ("std.semiring",)
"""The modules whose declarations all run or check during interpretation.

The grammar modules are not among them: their category types derive
equality, order, and printing, computations that reach the program."""


def _outcome(source: str, target: str) -> tuple[str, str]:
    """What a target makes of a source: its text, or its refusal.

    Parameters
    ----------
    source : str
        A module's source.
    target : str
        The target.

    Returns
    -------
    tuple[str, str]
        ``("rendered", text)`` or ``("refused", reason)``.
    """
    try:
        rendered = transpile(interpret_source(source).module, target=target)
        return ("rendered", rendered.decode("utf-8"))
    except UnsupportedConstruct as error:
        return ("refused", str(error))


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("target", available_targets())
def test_every_target_renders_a_program_that_imports_the_module(
    target: str, module: str
) -> None:
    kind, text = _outcome(f"import {module} as S\n\n{PROGRAM}", target)
    assert kind == "rendered", text
    assert "model" in text


@pytest.mark.parametrize("module", COMPILE_TIME)
@pytest.mark.parametrize("target", available_targets())
def test_a_compile_time_module_leaves_the_rendering_unchanged(
    target: str, module: str
) -> None:
    assert _outcome(f"import {module} as S\n\n{PROGRAM}", target) == _outcome(
        PROGRAM, target
    )


@pytest.mark.parametrize("target", available_targets())
def test_a_judgment_the_targets_did_not_admit_would_reach_the_renderer(
    target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The admission of judgments is what lets an importer of
    ``std.syntax.types`` render: without it, the judgment reaches the
    renderer's statement check, which has no account of it."""
    module = interpret_source(f"import std.syntax.types as T\n\n{PROGRAM}").module
    monkeypatch.setattr(
        support, "CHECKED_LAYERS", support.CHECKED_LAYERS - support.JUDGMENT_LAYER
    )
    with pytest.raises(UnregisteredRefusalKind, match="judgment_decl"):
        transpile(module, target=target)
