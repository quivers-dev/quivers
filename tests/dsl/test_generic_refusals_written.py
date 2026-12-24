"""Refusals of generic code name abstract types as the source writes them.

Generic code, the body of a functor or a module checked against a sealed
signature, mentions a parameter's families by their source names (``S.T``),
while elaboration stores them under generated names. Every elaborator
family reports a refusal through a phrase that keeps the types it mentions,
so the reporter writes each one as the source does, and names the types it
relates, so the reporter can tell a use of a hidden family as a concrete
type (``module-abstraction``) from any other refusal.

The behavioural tests drive one refusal through each elaborator family:
lowering, axes, rows, patterns, programs and sequence functions. Program
theories have no refusal that mentions a type; their text renders are the
schema constraints they write. The lint test keeps a new refusal from
rendering a type as text in those modules.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

SHAPE = """\
signature Shape
    family T : Type
    alphabet State

module Concrete : Shape
    export family T : Type = Int
    export object State : {low, high}

"""

GENERATED = re.compile(r"\w#\w|__\w")
"""A generated spelling of an abstract item, ``module#Binder:Member``, or a
``__``-prefixed name."""


def _generic(body: str) -> str:
    """A functor over ``Shape`` with one member, applied to a concrete module.

    Parameters
    ----------
    body : str
        The functor's member declarations, indented once.

    Returns
    -------
    str
        The source.
    """
    return f"{SHAPE}module R(S : Shape)\n{body}\nmodule F = R(Concrete)\n"


FAMILIES = {
    "lowering": (
        "    export define f(x : S.T) : Int !{} =\n        return x + 1\n",
        "operands of `+` have types S.T and Int",
    ),
    "axes": (
        "    export define f(x : Real[S.State], t : S.T) : Real !{} =\n"
        "        return x[t]\n",
        "an index of type S.T selects none of this tensor's axes [S.State]",
    ),
    "rows": (
        "    export define f(x : S.T) : Int !{} =\n        return x.label\n",
        "field 'label' is read from a value of type S.T, which is not a record",
    ),
    "patterns": (
        "    export define f(x : S.T) : Int !{} =\n"
        "        case x\n"
        "            (a, b) =>\n"
        "                return 0\n",
        "a tuple pattern of 2 components cannot match a value of type S.T",
    ),
    "programs": (
        "    export program step(w : S.T) : S.State -> S.State\n"
        "        let z : S.State <- sample Categorical(probs=w)\n"
        "        return z\n",
        "parameter 'probs' of 'Categorical' has type S.T",
    ),
    "sequence functions": (
        "    export object Model : Real 4\n"
        "    export object Val : Real 1\n"
        "    export morphism attn : Model -> Model "
        "[role=function, param_source=self_attention, heads=2, causal=true]\n"
        "    export program p(w : S.T) : Val -> Val\n"
        "        let h = attn(w)\n"
        "        let s = sum(sum(h))\n"
        "        observe y <- Normal(loc=s, scale=0.5)\n"
        "        return y\n",
        "reads a sequence of 4-wide real rows, Real[Fin T, Fin 4], but its "
        "argument has type S.T",
    ),
}


@pytest.mark.parametrize(
    ("body", "reason"), list(FAMILIES.values()), ids=list(FAMILIES)
)
def test_a_generic_refusal_names_its_types_as_written_and_is_an_abstraction_use(
    body: str, reason: str
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(_generic(body))
    message = str(caught.value)
    assert caught.value.diagnostic.code == "module-abstraction", message
    assert reason in message
    assert GENERATED.search(message) is None, message


CONCRETE = {
    "lowering": (
        "define f(x : Bool) : Int !{} =\n    return x + 1\n",
        "qiec-primitive",
        "operands of `+` have types Bool and Int",
    ),
    "rows": (
        "define f(x : Int) : Int !{} =\n    return x.label\n",
        "qiec-row",
        "field 'label' is read from a value of type Int, which is not a record",
    ),
    "patterns": (
        "define f(x : Int) : Int !{} =\n"
        "    case x\n"
        "        (a, b) =>\n"
        "            return 0\n",
        "qiec-pattern",
        "a tuple pattern of 2 components cannot match a value of type Int",
    ),
}


@pytest.mark.parametrize(
    ("source", "code", "reason"), list(CONCRETE.values()), ids=list(CONCRETE)
)
def test_the_same_refusal_on_known_types_keeps_its_own_code(
    source: str, code: str, reason: str
) -> None:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == code
    assert reason in str(caught.value)


def test_a_refusal_relating_two_abstractions_is_no_abstraction_use() -> None:
    source = (
        "signature Two\n"
        "    family T : Type\n"
        "    family U : Type\n\n"
        "module Pair : Two\n"
        "    export family T : Type = Int\n"
        "    export family U : Type = Int\n\n"
        "module R(S : Two)\n"
        "    export define f(x : S.T, y : S.U) : S.T !{} =\n"
        "        return x + y\n\n"
        "module F = R(Pair)\n"
    )
    with pytest.raises((ModuleError, QiecDiagnosticError)) as caught:
        loads(source)
    message = str(caught.value)
    assert not isinstance(caught.value, ModuleError), message
    assert "S.T and S.U" in message
    assert GENERATED.search(message) is None, message


ELABORATORS = (
    "quivers.dsl.qiec_lowering",
    "quivers.dsl._axis_elaboration",
    "quivers.dsl._row_elaboration",
    "quivers.dsl._hole_elaboration",
    "quivers.dsl.structural_elaboration",
    "quivers.dsl.deduction_elaboration",
    "quivers.dsl.patterns.elaboration",
    "quivers.dsl.patterns.resolution",
    "quivers.dsl.program_elaboration",
    "quivers.dsl.program_theory",
    "quivers.dsl.sequence_functions",
)
"""The elaborator families' modules."""

RENDERERS = frozenset({"render_static", "render_axis", "axis_name"})
"""The functions that write a type or an axis as text."""

TEXT_USES = frozenset(
    {
        ("quivers.dsl._axis_elaboration", "_AxisElaboration._written_axis_names"),
        ("quivers.dsl._row_elaboration", "_RowElaboration._generic_instance"),
        ("quivers.dsl.deduction_elaboration", "_DeductionElaboration._term_pattern"),
        ("quivers.dsl.patterns.resolution", "_type_name"),
        ("quivers.dsl.program_elaboration", "_zero_of"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._axes_of_type"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._axis"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._observe_codomain"),
        (
            "quivers.dsl.program_elaboration",
            "_ProgramElaboration._specialize_program_indices",
        ),
        ("quivers.dsl.program_theory", "_axes_text"),
        ("quivers.dsl.program_theory", "_KernelWriter._write_clauses"),
        ("quivers.dsl.program_theory", "_KernelWriter._write_computation"),
        ("quivers.dsl.program_theory", "_KernelWriter._write_entry"),
        ("quivers.dsl.program_theory", "_KernelWriter.write"),
    }
)
"""The functions of those modules that render a type as text for a purpose
other than a refusal: a cache or pattern key, a comparison, an axis's, a
plate's or a generated object's name, a schema constraint, a record of a
codomain factor, or the message of an internal invariant."""


def _text_renders(module: str) -> set[tuple[str, str]]:
    """The functions of a module that call a text renderer.

    Parameters
    ----------
    module : str
        The module's dotted name, read from the file it is imported from.

    Returns
    -------
    set[tuple[str, str]]
        ``(module, qualified function)`` for each function that calls one
        of `RENDERERS`, or the module itself at top level.
    """
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None, module
    tree = ast.parse(Path(spec.origin).read_text())
    found: set[tuple[str, str]] = set()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        if isinstance(node, ast.Call):
            called = node.func
            name = (
                called.id
                if isinstance(called, ast.Name)
                else called.attr
                if isinstance(called, ast.Attribute)
                else None
            )
            if name in RENDERERS:
                found.add((module, ".".join(scope) or "<module>"))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return found


@pytest.mark.parametrize("module", ELABORATORS)
def test_an_elaborator_renders_no_type_as_text_for_a_refusal(module: str) -> None:
    unlisted = _text_renders(module) - TEXT_USES
    assert not unlisted, (
        "a refusal mentions a type through a phrase (mention_static, "
        f"mention_type, mention_axis, mention_dimension); text renders in {unlisted}"
    )
