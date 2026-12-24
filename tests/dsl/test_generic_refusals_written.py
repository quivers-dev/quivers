"""Refusals of generic code name abstract types as the source writes them.

Generic code, the body of a functor or a module checked against a sealed
signature, mentions a parameter's families by their source names (``S.T``),
while elaboration stores them under generated names. Every elaborator
family reports a refusal through a phrase that keeps the types it mentions,
so the reporter writes each one as the source does, and names the types it
relates, so the reporter can tell a use of a hidden family as a concrete
type (``module-abstraction``) from any other refusal.

The behavioural tests drive one refusal through each elaborator family:
lowering, axes, rows, patterns, programs, sequence functions and the
tensor kernels' rules. Program theories have no refusal that mentions a
type; their text renders are the schema constraints they write. The lint
tests keep a new refusal from rendering a type as text in those modules,
and a kernel rule's refusal that names a type from leaving out the types
it refuses.
"""

from __future__ import annotations

import ast
import importlib.util
import pkgutil
import re
from pathlib import Path

import pytest

import quivers.qiec.kernels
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

GENERATED = re.compile(r"\w#\w|__\w|[\w)]:\w")
"""A generated spelling: of an abstract item, ``module#Binder:Member``; of
any module's item, ``module:item`` or ``F(A):item``; or a ``__``-prefixed
name."""

CODE = re.compile(r"\[[^\]]*\]")
"""A diagnostic code a message quotes in brackets, ``[qiec-kind]``."""


def _generated(message: str) -> re.Match[str] | None:
    """The first generated spelling a refusal's message writes.

    Parameters
    ----------
    message : str
        The message, without its location.

    Returns
    -------
    re.Match[str] | None
        The match, or None when every name is written as source writes it.
    """
    return GENERATED.search(CODE.sub("", message))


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
    "tensor kernels": (
        "    export define f(m : S.T[Fin 2, Fin 2]) : Real !{} =\n"
        "        return det(m)\n",
        "det takes its operands with entries in a scalar field (Complex, Real), "
        "not S.T",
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
    message = caught.value.diagnostic.message
    assert caught.value.diagnostic.code == "module-abstraction", message
    assert reason in message
    assert _generated(message) is None, message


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
    "tensor kernels": (
        "define f(m : Bool[Fin 2, Fin 2]) : Real !{} =\n    return det(m)\n",
        "kernel:det:field",
        "det takes its operands with entries in a scalar field (Complex, Real), "
        "not Bool",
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
    assert _generated(caught.value.message) is None, caught.value.message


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
    assert isinstance(caught.value, QiecDiagnosticError), str(caught.value)
    message = caught.value.message
    assert "S.T and S.U" in message
    assert _generated(message) is None, message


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

RENDERERS = frozenset({"render_static", "render_axis", "axis_name", "render_row"})
"""The functions that write a type, an axis or an effect row as text."""

TEXT_USES = frozenset(
    {
        ("quivers.dsl._axis_elaboration", "_AxisElaboration._written_axis_names"),
        ("quivers.dsl._row_elaboration", "_RowElaboration._generic_instance"),
        ("quivers.dsl.deduction_elaboration", "_DeductionElaboration._term_pattern"),
        ("quivers.dsl.patterns.resolution", "_type_name"),
        ("quivers.dsl.program_elaboration", "_codomain_text"),
        ("quivers.dsl.program_elaboration", "_zero_of"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._axes_of_type"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._axis"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._observe_codomain"),
        ("quivers.dsl.program_elaboration", "_ProgramElaboration._report_draws"),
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
codomain factor or a draw, or the message of an internal invariant."""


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
        "a refusal mentions a type or a row through a phrase (mention_static, "
        "mention_type, mention_axis, mention_dimension, mention_row); text "
        f"renders in {unlisted}"
    )


KERNEL_MODULES = (
    "quivers.qiec.tensor_kernels",
    "quivers.qiec.kernel_application",
    *(
        f"quivers.qiec.kernels.{module.name}"
        for module in pkgutil.iter_modules(quivers.qiec.kernels.__path__)
    ),
)
"""The modules that state the tensor kernels' rules."""

MENTIONS = frozenset({"mention_static", "mention_type"})
"""The phrase pieces that name a static argument, a type among them."""

CARRIED = frozenset({"expected", "actual", "operand"})
"""The keywords by which a kernel rule's refusal carries the types it refuses."""

UNTYPED_MENTIONS = frozenset(
    {
        ("quivers.qiec.tensor_kernels", "split_tensor", ("element",)),
        ("quivers.qiec.tensor_kernels", "require_axis", ("actual", "expected")),
        ("quivers.qiec.tensor_kernels", "smaller_axis", ("first", "second")),
        ("quivers.qiec.tensor_kernels", "dimension_type", ("dimension",)),
        ("quivers.qiec.kernel_application", "_option_value", ("value",)),
        ("quivers.qiec.kernel_application", "kernel_result_type", ("result",)),
        ("quivers.qiec.kernels.axis", "_glu_rule", ("axes[position]",)),
        ("quivers.qiec.kernels.axis", "_summand", ("dimension",)),
        ("quivers.qiec.kernels.axis", "_interpolate_rule", ("point_axes[-1]",)),
        (
            "quivers.qiec.kernels.clusters",
            "_components_rule",
            ("ends[0][-1]", "ends[1][-1]"),
        ),
        ("quivers.qiec.kernels.ode", "_sde_rule", ("axes[-1]",)),
        (
            "quivers.qiec.kernels.reshape",
            "_unflatten_rule",
            ("split", "outer", "inner"),
        ),
        ("quivers.qiec.kernels.special", "_knot_columns", ("knots",)),
        ("quivers.qiec.kernels.spectral", "_known", ("axis",)),
        ("quivers.qiec.kernels.spectral", "_aligned", ("theirs", "mine")),
    }
)
"""The kernel refusals that name a static argument which is no refused type:
an axis, an extent or an option value, the rank of an operand (whose element
it shows), or the result a rule assigns."""


def _untyped_kernel_refusals(module: str) -> set[tuple[str, str, tuple[str, ...]]]:
    """The kernel refusals of a module that name a static but carry no type.

    Parameters
    ----------
    module : str
        The module's dotted name, read from the file it is imported from.

    Returns
    -------
    set[tuple[str, str, tuple[str, ...]]]
        ``(module, function, mentioned)`` for each ``raise KernelTypeError``
        whose phrase names a static argument and which passes none of
        `CARRIED`, with the source of each argument it names.
    """
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None, module
    source = Path(spec.origin).read_text()
    found: set[tuple[str, str, tuple[str, ...]]] = set()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        if (
            isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id == "KernelTypeError"
        ):
            mentioned = tuple(
                ast.get_source_segment(source, call.args[0]) or ""
                for call in ast.walk(node.exc)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in MENTIONS
            )
            carried = {keyword.arg for keyword in node.exc.keywords} & CARRIED
            if mentioned and not carried:
                found.add((module, ".".join(scope) or "<module>", mentioned))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), ())
    return found


@pytest.mark.parametrize("module", KERNEL_MODULES)
def test_a_kernel_refusal_naming_a_type_carries_the_types_it_refuses(
    module: str,
) -> None:
    unlisted = _untyped_kernel_refusals(module) - UNTYPED_MENTIONS
    assert not unlisted, (
        "a kernel rule that refuses an operand's type passes it as expected and "
        f"actual, or as operand; these name a static and carry none: {unlisted}"
    )


TYPE_NAMED = re.compile(
    r"(^|\.)(type_?|types|actual|expected|annotated|output|result|declared|"
    r"claimed|inferred|element|operand|\w+_type)$"
)
"""The spellings under which these modules hold a type: a repr of one in an
f-string writes the kernel's model of the type into the message."""

REPR_MODULES = (*ELABORATORS, "quivers.qiec.checking")
"""The elaborator families' modules and the checker whose refusals they report."""

REPR_USES = frozenset(
    {("quivers.dsl.qiec_lowering", "_DidacticGadtProjection._type_term", "type_")}
)
"""The reprs of a type in those modules that are no refusal: the message of
an internal invariant."""


def _type_reprs(module: str) -> set[tuple[str, str, str]]:
    """The f-string reprs of a value held under a type's spelling in a module.

    Parameters
    ----------
    module : str
        The module's dotted name, read from the file it is imported from.

    Returns
    -------
    set[tuple[str, str, str]]
        ``(module, function, expression)`` for each ``{expression!r}`` whose
        expression matches `TYPE_NAMED`.
    """
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None, module
    source = Path(spec.origin).read_text()
    found: set[tuple[str, str, str]] = set()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        if isinstance(node, ast.FormattedValue) and node.conversion == ord("r"):
            expression = ast.get_source_segment(source, node.value) or ""
            if TYPE_NAMED.search(expression):
                found.add((module, ".".join(scope) or "<module>", expression))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), ())
    return found


@pytest.mark.parametrize("module", REPR_MODULES)
def test_a_refusal_writes_no_type_as_its_repr(module: str) -> None:
    unlisted = _type_reprs(module) - REPR_USES
    assert not unlisted, (
        "a refusal names a type through a phrase (mention_static, mention_type); "
        f"these write a type's repr into a message: {unlisted}"
    )


MENTION_BUILDERS = frozenset(
    {
        "phrase",
        "joined",
        "mention_name",
        "mention_type",
        "mention_axis",
        "mention_size",
        "mention_dimension",
        "mention_static",
        "_mention_dimensions",
    }
)
"""The functions that build a phrase or its mentions, which a message holds
as pieces: formatted into an f-string, a mention writes its model's repr."""


def _called(node: ast.AST) -> str | None:
    """The name a call calls, by its last part.

    Parameters
    ----------
    node : ast.AST
        A syntax node.

    Returns
    -------
    str or None
        The called name when the node is a call to a name or an attribute.
    """
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _formatted_mentions(module: str) -> set[tuple[str, str, str]]:
    """The f-string fields of a module that format a mention or a phrase.

    A field formats one when its expression calls a mention builder, or
    is a name the enclosing function binds to such a call.

    Parameters
    ----------
    module : str
        The module's dotted name, read from the file it is imported from.

    Returns
    -------
    set[tuple[str, str, str]]
        ``(module, function, expression)`` for each such field.
    """
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None, module
    source = Path(spec.origin).read_text()
    found: set[tuple[str, str, str]] = set()

    def visit(node: ast.AST, scope: tuple[str, ...], held: frozenset[str]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
            held = held | {
                target.id
                for statement in ast.walk(node)
                if isinstance(statement, ast.Assign)
                and _called(statement.value) in MENTION_BUILDERS
                for target in statement.targets
                if isinstance(target, ast.Name)
            }
        if isinstance(node, ast.FormattedValue) and (
            _called(node.value) in MENTION_BUILDERS
            or (isinstance(node.value, ast.Name) and node.value.id in held)
        ):
            found.add(
                (
                    module,
                    ".".join(scope) or "<module>",
                    ast.get_source_segment(source, node.value) or "",
                )
            )
        for child in ast.iter_child_nodes(node):
            visit(child, scope, held)

    visit(ast.parse(source), (), frozenset())
    return found


@pytest.mark.parametrize("module", REPR_MODULES)
def test_a_refusal_formats_no_mention_into_its_text(module: str) -> None:
    formatted = _formatted_mentions(module)
    assert not formatted, (
        "a message holds its mentions as phrase pieces, phrase(text, *mentions, "
        f"text); these format a mention into an f-string: {formatted}"
    )
