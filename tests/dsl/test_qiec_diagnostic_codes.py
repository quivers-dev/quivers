"""Stable diagnostic codes for the conditions a tool dispatches on.

A code is what an editor, a CI gate, or a migration script keys off, so
it has to name the condition rather than the pass that happened to catch
it. Codes are attached where a rejection is raised, because only that
site knows which condition fired, and the lowerer preserves them rather
than overwriting with its own.

Every case here is a source module that must be rejected, paired with
the code the rejection must carry. A test that only checked rejection
would pass even if every condition collapsed to one code.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

import quivers

from quivers import cli
from quivers.dsl import parse
from quivers.dsl.ast_nodes.module import ScopeSpelling, Spellings, WrittenName
from quivers.dsl.qiec_lowering import (
    QiecDiagnosticError,
    QvrQiecSource,
    _Elaborator,
    lower_qvr_to_qiec,
)
from quivers.dsl.compiler import CompileError
from quivers.dsl.qiec_tooling import (
    QIEC_DIAGNOSTIC_CODES,
    is_published_code,
    qiec_diagnostic,
)
from quivers.qiec.checking import KernelError
from quivers.qiec.invariants import InternalInvariantError
from tests.stored_names import stored_names


_HANDLER = """effect E
    op : Int
handler h for E : Int -> Int [coverage=total, implementation=authored]
    return x =>
        return {answer}
    op() resumes {grade} =>
{body}
"""


def _handler(
    *, grade: str = "1", body: str = "        resume(0)", answer: str = "x"
) -> str:
    """A one-operation handler, varied where a test needs it.

    Parameters
    ----------
    grade : str
        The clause's declared resumption grade.
    body : str
        The clause body, indented to its block.
    answer : str
        What the return clause answers with.

    Returns
    -------
    str
        QVR source for the module.
    """
    return _HANDLER.format(grade=grade, body=body, answer=answer)


_COUNTED_CHAIN = """object State : FinSet 2
object Symbol : FinSet 3
object Other : FinSet 4
object Values : Real 1

program cell(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

program prog : Other -> Values
    let start <- sample Dirichlet(concentration=1.0) [over=State]
    let transition : State <- sample Dirichlet(concentration=1.0) [over=State, iid_over=State]
    let emission : State <- sample Dirichlet(concentration=1.0) [over=Symbol, iid_over=State]
    let path <- apply chain [transition, emission, start]
    return start
export prog
"""

_GAUSSIAN_CHAIN = """object State : Real 2
object Obs : Real 2
object Other : Real 3
object K : FinSet 2

program cell(y_t, s_prev) : Obs * State -> State
    let center = matmul(transition, s_prev)
    marginalize s : State <- MultivariateNormal(loc=center, scale_tril=noise)
        let reading = matmul(loading, s)
        observe y_t <- MultivariateNormal(loc=reading, scale_tril=readout)
    return s

define chain = scan(cell, init=s0)

program prog : Other -> State
    let transition : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let noise : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let loading : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let readout : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let s0 <- sample Normal(loc=0.0, scale=1.0) [over=K]
    let path <- apply chain [transition, noise, loading, readout, s0]
    return s0
export prog
"""


_CASES: dict[str, tuple[str, str]] = {
    "a marginalized chain over another object than its cell reads": (
        _COUNTED_CHAIN,
        "qiec-chain-entry",
    ),
    "a marginalized Gaussian chain over entries of another width": (
        _GAUSSIAN_CHAIN,
        "qiec-chain-entry",
    ),
    "a marginalized chain whose sequence and cell agree but start does not": (
        _COUNTED_CHAIN.replace(": Other ->", ": Symbol ->").replace(
            "start <- sample Dirichlet(concentration=1.0) [over=State]",
            "start <- sample Dirichlet(concentration=1.0) [over=Symbol]",
        ),
        "qiec-program",
    ),
    "a clause resuming under grade zero": (
        _handler(grade="0"),
        "qiec-resumption",
    ),
    "a linear clause that never resumes": (
        _handler(grade="1", body="        return 0"),
        "qiec-resumption",
    ),
    "a return clause answering the wrong type": (
        _handler(answer='"text"'),
        "qiec-handler-body",
    ),
    "a call to an undeclared computation": (
        "define a() : Int !{} =\n    missing()\n",
        "qiec-route",
    ),
    "a call with the wrong value arity": (
        "define one(x : Int) : Int !{} =\n    return x\n"
        "define two() : Int !{} =\n    one()\n",
        "qiec-call-arity",
    ),
    "a call with the wrong static arity": (
        "define one[A : Type](x : A) : A !{} =\n    return x\n"
        "define two() : Int !{} =\n    one[Int, Int](1)\n",
        "qiec-call-arity",
    ),
    "a filter with data-dependent output shape": (
        "define positives() : Real[Fin 2] !{} =\n"
        "    return filter([-1.0, 1.0], x -> x > 0.0)\n",
        "qiec-collection:filter:dynamic-shape",
    ),
    "an eager-only builtin": (
        "define dropped(x : Real[Fin 2]) : Real[Fin 2] !{} =\n    return dropout(x)\n",
        "qiec-builtin:host-only",
    ),
    "a branch every earlier branch already matches": (
        "define flip(b : Bool) : Int !{} =\n"
        "    case b\n"
        "        true =>\n"
        "            return 1\n"
        "        false =>\n"
        "            return 0\n"
        "        _ =>\n"
        "            return 2\n",
        "qiec-redundant",
    ),
}


@pytest.mark.parametrize(
    ("source", "expected"), list(_CASES.values()), ids=list(_CASES)
)
def test_a_rejection_carries_the_code_for_its_condition(
    source: str, expected: str
) -> None:
    """Each condition reports its own code, not a neighbour's.

    The arity and resumption cases are the ones that regressed before:
    the lowerer wrapped a kernel rejection and replaced its code with
    whichever one the surrounding pass used, collapsing a precise
    condition into a generic one.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_qvr_to_qiec(parse(source), module_name="codes")
    assert raised.value.code == expected


@pytest.mark.parametrize("expected", sorted({code for _, code in _CASES.values()}))
def test_every_code_used_here_is_published(expected: str) -> None:
    """A code a tool can receive must appear in the published set.

    `qiec_diagnostic` raises an exception whose code it does not
    recognise, so an unpublished code would stop the tool that reports it.
    """
    assert expected in QIEC_DIAGNOSTIC_CODES


@pytest.mark.parametrize("source", [_COUNTED_CHAIN, _GAUSSIAN_CHAIN])
def test_a_chain_entry_code_reaches_the_command(
    source: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal of a chain's entries is reported at the step that feeds them."""
    path = tmp_path / "chain.qvr"
    path.write_text(source)
    line = source[: source.index("    let path")].count("\n") + 1
    assert cli.main(["check", str(path)]) == 1
    captured = capsys.readouterr()
    assert (
        f"chain.qvr:{line}:4: error[qiec-chain-entry]: " in captured.out + captured.err
    )
    path.write_text(
        source.replace("Other ->", "Symbol ->" if "Symbol" in source else "Obs ->")
    )
    assert cli.main(["check", str(path)]) == 0


def test_a_valid_module_raises_nothing() -> None:
    """The control: the fixtures differ from valid source only where intended.

    Without it, a mistake in the shared template could make every case
    above fail for a reason unrelated to the code being tested.
    """
    lower_qvr_to_qiec(parse(_handler()), module_name="codes")


def test_every_code_the_source_raises_is_published() -> None:
    """No rejection carries a code the published set does not define.

    Every ``"qiec-..."`` literal in the package is a code some rejection
    carries, and every ``kernel:`` literal one of a tensor kernel's rules.
    """
    root = Path(quivers.__file__).parent
    raised = {
        match
        for path in root.rglob("*.py")
        for match in re.findall(r'"(qiec-[a-z0-9:-]+)"', path.read_text())
    }
    assert raised - QIEC_DIAGNOSTIC_CODES == set()


@pytest.mark.parametrize(
    "code", ["qiec-effect-law", "qiec-effect-interchange", "qiec-simplex"]
)
def test_a_carried_code_is_reported_as_carried(code: str) -> None:
    error = QiecDiagnosticError(
        "effect law `swap` of instance `cell` is refuted by the listed handler "
        "`constant`",
        code=code,
        file="main.qvr",
    )
    assert qiec_diagnostic(error, None).code == code


REFUSALS = {
    "KernelError": 1,
    "type_mismatch": 1,
    "InternalInvariantError": None,
    "FiniteAxisError": None,
    "StaticArgumentError": 1,
    "KernelTypeError": 0,
    "_fail": None,
}
"""Each callable that states a refusal, with the position of its code; None
for one whose class fixes it."""

WRAPS = frozenset(
    {
        ("qiec/goals.py", "qiec-hole-fill"),
        ("qiec/execution.py", "qiec-hole-fill"),
        ("qiec/_proof_interpretation.py", "qiec-call"),
    }
)
"""The handlers that state a condition of their own over a rejection's: a
filling that does not check at its hole, and a proof operation whose telescope
does not match the interpretation's."""

CODED = frozenset(
    {
        "CompileError",
        "FiniteAxisError",
        "KernelError",
        "KernelTypeError",
        "QiecDiagnosticError",
        "RuleError",
        "StaticArgumentError",
    }
)
"""The exceptions that carry a code, always or when a condition has one."""


def _sources() -> Iterator[tuple[str, ast.Module]]:
    """Each module of the package, by its path below the package."""
    root = Path(quivers.__file__).parent
    for path in sorted(root.rglob("*.py")):
        yield path.relative_to(root).as_posix(), ast.parse(path.read_text())


def _called(node: ast.Call) -> str:
    """The last name of what a call calls."""
    return getattr(node.func, "attr", None) or getattr(node.func, "id", "")


def _code(node: ast.Call) -> ast.expr | None:
    """The code argument of a call that states a refusal, or None."""
    for keyword in node.keywords:
        if keyword.arg == "code":
            return keyword.value
    position = REFUSALS[_called(node)]
    if position is None or position >= len(node.args):
        return None
    return node.args[position]


def _codeless(tree: ast.Module) -> list[int]:
    """The lines of a module's refusals that pass no code.

    A module that defines a ``_fail`` of its own without a code states
    something other than a refusal by it.
    """
    stating = {"KernelError", "type_mismatch", "StaticArgumentError"}
    if not any(
        isinstance(node, ast.FunctionDef)
        and node.name == "_fail"
        and "code"
        not in {item.arg for item in (*node.args.args, *node.args.kwonlyargs)}
        for node in ast.walk(tree)
    ):
        stating.add("_fail")
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _called(node) in stating
        and (isinstance(node.func, ast.Attribute) or _called(node) != "_fail")
        and _code(node) is None
    ]


def _replacing(tree: ast.Module) -> list[tuple[int, str]]:
    """The re-raises of a module that give a coded rejection a fixed code."""
    found: list[tuple[int, str]] = []
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or handler.type is None:
            continue
        caught = {
            getattr(node, "attr", None) or getattr(node, "id", "")
            for node in ast.walk(handler.type)
        }
        if not caught & CODED:
            continue
        for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
            if not isinstance(node, ast.Call) or _called(node) not in REFUSALS:
                continue
            constants = [
                item.value
                for item in (_code(node), *node.args)
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            ]
            found.extend(
                (node.lineno, value) for value in constants if is_published_code(value)
            )
    return found


def test_every_refusal_states_its_code() -> None:
    codeless = [
        f"{path}:{line}" for path, tree in _sources() for line in _codeless(tree)
    ]
    assert not codeless


def test_no_handler_replaces_a_carried_code() -> None:
    """A rejection caught and raised again keeps the code it was raised with."""
    replaced = {
        (path, code) for path, tree in _sources() for _, code in _replacing(tree)
    }
    assert replaced == WRAPS


@pytest.mark.parametrize(
    ("source", "codeless", "replaced"),
    [
        ('raise KernelError("m")', 1, 0),
        ('raise KernelError("m", "qiec-type")', 0, 0),
        ('self._fail(node, "m")', 1, 0),
        ("def _fail(node, why): ...\nself._fail(node, why)", 0, 0),
        ('raise checking.type_mismatch("m", expected=a, actual=b)', 1, 0),
        (
            "try:\n    f()\nexcept KernelError as error:\n"
            '    raise KernelError(str(error), "qiec-kind") from error',
            0,
            1,
        ),
        (
            "try:\n    f()\nexcept (KernelError, ValueError) as error:\n"
            '    self._fail(node, str(error), code="qiec-kind")',
            0,
            1,
        ),
        (
            "try:\n    f()\nexcept CompileError as error:\n"
            '    self._fail(error, error.message, code="qiec-kind")',
            0,
            1,
        ),
        (
            "try:\n    f()\nexcept KernelError as error:\n"
            "    self._fail(node, str(error), code=error.code)",
            0,
            0,
        ),
    ],
)
def test_the_code_checks_reject_what_they_are_for(
    source: str, codeless: int, replaced: int
) -> None:
    """Control: each check finds the fault it names, and only that."""
    tree = ast.parse(source)
    assert len(_codeless(tree)) == codeless
    assert len(set(_replacing(tree))) == replaced


#: The parts of the package that report to an author, who reads names as the
#: source writes them; the core below them reports names as they are stored.
REPORTING = (
    "cli/",
    "dsl/",
    "experiments/",
    "literate/",
    "lsp/",
    "modeling/",
    "packages/",
    "testing/",
    "transpile/",
)

#: What renders a stored name, with the position of the argument that says how
#: to write one. Each also takes it by one of these keywords, and writes the
#: name as stored without it.
RENDERERS = {
    "render_static": 1,
    "render_named_static": 2,
    "render_axis": 1,
    "render_row": 3,
    "render_sort": 1,
    "render_telescope": 1,
    "hole_sites": 1,
    "refuse_holes": 1,
}
SPELLED_BY = {"spell", "write"}

#: Where a reporting module renders a name as it is stored, and why it may.
STORED = {
    # a refusal whose names are written where it is reported: a compile error
    # by `written_refusal`, a test's by `_test_text`, an experiment's by
    # `check_experiment_scope`, a law's by `_tested_report`
    "dsl/_effect_law_declarations.py:_authored_effect_law_obligations",
    "dsl/compiler/_deduction_presentation.py:bind_deduction_guards",
    "dsl/meta/phase.py:_payload_argument",
    "dsl/row_inference.py:describe",
    "dsl/row_inference.py:render",
    "dsl/row_inference.py:unify",
    "dsl/theories/carriers.py:finite_values",
    "experiments/_nulls.py:group_shape",
    "experiments/_nulls.py:lower_nulls",
    "experiments/_preparation.py:_experiment_scope",
    "experiments/_preparation.py:lower",
    "experiments/_preparation.py:plan_preparation",
    "testing/generators.py:generator_for",
    "testing/generators.py:reached",
    "testing/laws.py:_meet",
    "testing/laws.py:law_at_instance",
    "testing/laws.py:solve",
    "testing/terms.py:_written",
    # a refusal its caller catches and drops, to test the law instead
    "dsl/loading.py:_law_carriers",
    # a type with no names in it: a semiring's carrier, an index sort
    "dsl/modules/elaborate.py:_bound_weights",
    "dsl/modules/elaborate.py:_realize",
    "dsl/modules/elaborate.py:_semiring_display",
    "dsl/program_elaboration.py:_zero_of",
    "dsl/semirings/instances.py:",
    # a key, a record or a generated name, which no message prints
    "dsl/_row_elaboration.py:_generic_instance",
    "dsl/compiler/_deduction_presentation.py:_computed",
    "dsl/compiler/_deduction_presentation.py:_offset",
    "dsl/deduction_data.py:constructs",
    "dsl/deduction_elaboration.py:_term_pattern",
    "dsl/meta/phase.py:_derivation_key",
    "dsl/patterns/resolution.py:_type_name",
    "dsl/program_elaboration.py:_observe_codomain",
    "dsl/program_elaboration.py:_specialize_program_indices",
    "dsl/theories/instances.py:check_instance",
    "modeling/model.py:describe",
    "packages/interface.py:_plates",
    "testing/terms.py:_checked_application",
    "testing/terms.py:_elaborated",
    "transpile/_pure_calls.py:_axis_name_of",
    "transpile/_pure_calls.py:extent",
    "transpile/axis_layout.py:index_map",
    # a rendering of the core itself, whose names are the stored ones
    "dsl/program_theory.py:_axes_text",
    "dsl/program_theory.py:_write_clauses",
    "dsl/program_theory.py:_write_computation",
    "dsl/program_theory.py:_write_entry",
    "dsl/program_theory.py:write",
    "dsl/qiec_tooling.py:_arity_entry",
    "dsl/qiec_tooling.py:render_effect",
    "dsl/qiec_tooling.py:render_operation",
}


def _storing(tree: ast.Module) -> set[str]:
    """The functions of a module that write a name as it is stored.

    One does by calling a renderer without saying how to write a name, or by
    putting the separator of stored names into formatted text. Code outside a
    function is reported under the empty name.
    """
    found: set[str] = set()

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if (
            isinstance(node, ast.Call)
            and (position := RENDERERS.get(_called(node))) is not None
            and len(node.args) <= position
            and not SPELLED_BY & {item.arg for item in node.keywords}
        ):
            found.add(function)
        if isinstance(node, ast.FormattedValue) and any(
            getattr(item, "id", None) == "MODULE_SEPARATOR"
            for item in ast.walk(node.value)
        ):
            found.add(function)
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "")
    return found


def test_no_report_writes_a_name_as_it_is_stored() -> None:
    """A report to an author writes each name as the source would."""
    storing = {
        f"{path}:{function}"
        for path, tree in _sources()
        if path.startswith(REPORTING) and not path.startswith("cli/migrations/")
        for function in _storing(tree)
    }
    assert storing == STORED


@pytest.mark.parametrize(
    ("source", "storing"),
    [
        ('def f(t):\n    raise E(f"{render_static(t)} is no number")', {"f"}),
        ('def f(t):\n    raise E(f"{render_static(t, spell)} is no number")', set()),
        ("def f(t):\n    return qiec.render_row(t, spell=write)", set()),
        ("def f(t, n):\n    return render_named_static(t, n)", {"f"}),
        ("def f(t, n):\n    return render_named_static(t, n, write)", set()),
        ("def f(r, n):\n    return render_row(r, n)", {"f"}),
        ('def f(m):\n    refuse_holes(m, action="fitting")', {"f"}),
        ('def f(m):\n    refuse_holes(m, action="fitting", write=w)', set()),
        ('def f(m, n):\n    raise E(f"no {m}{MODULE_SEPARATOR}{n}")', {"f"}),
        ("render_static(REAL)", {""}),
    ],
)
def test_the_name_check_rejects_what_it_is_for(source: str, storing: set[str]) -> None:
    """Control: the check finds a name written as stored, and only that."""
    assert _storing(ast.parse(source)) == storing


@pytest.mark.parametrize(
    ("text", "stored"),
    [
        ("tape 0 is over 'main.Run#K:Input'", ("main.Run#K:Input",)),
        ("no lib.a:Row or lib.a:Col", ("lib.a:Row", "lib.a:Col")),
        ("tape 0 is over 'K.Input'", ()),
        ("main:4 and lib.a:4 are places", ()),
    ],
)
def test_the_message_check_rejects_what_it_is_for(
    text: str, stored: tuple[str, ...]
) -> None:
    """Control: the check of every message a test provokes finds stored names."""
    modules = tuple(
        WrittenName(flat=flat, written="") for flat in ("main", "main.Run#K", "lib.a")
    )
    scope = ScopeSpelling(first_line=1, last_line=9, modules=modules)
    assert stored_names(text, Spellings(scopes=(scope,))) == stored


@pytest.mark.parametrize(
    ("code", "published"),
    [
        ("qiec-type", True),
        ("compile", True),
        ("kernel:solve:axis", True),
        ("kernel:unknown", True),
        ("kernel:", False),
        ("kernel:a:b:c", False),
        ("qiec-unheard-of", False),
        ("internal-error", False),
    ],
)
def test_the_published_codes(code: str, published: bool) -> None:
    assert is_published_code(code) is published


def test_a_compile_error_is_reported_under_its_code() -> None:
    assert qiec_diagnostic(CompileError("m", 2, 3), None).code == "compile"
    coded = CompileError("m", 2, 3, code="qiec-duplicate")
    assert qiec_diagnostic(coded, None).code == "qiec-duplicate"
    assert coded.with_message("n").code == "qiec-duplicate"


def test_a_command_stopped_by_a_broken_invariant_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints the request to report it and has a status of its own."""

    def broken(parser: object, args: object) -> int:
        raise InternalInvariantError("unknown value term")

    monkeypatch.setattr(cli, "_dispatch", broken)
    assert cli.main(["check", "codes.qvr"]) == cli.INTERNAL_STATUS == 70
    assert "please report it" in capsys.readouterr().err


def test_a_broken_invariant_is_reported_as_an_internal_error() -> None:
    diagnostic = qiec_diagnostic(InternalInvariantError("unknown value term"), None)
    assert diagnostic.code == "internal-error"
    assert "please report it" in diagnostic.message


@pytest.mark.parametrize(
    "error", [ValueError("unknown handler 'h'"), KernelError("m", "qiec-unheard-of")]
)
def test_an_exception_that_is_no_refusal_is_raised(error: Exception) -> None:
    """No code is read from an exception's text."""
    with pytest.raises(type(error)) as raised:
        qiec_diagnostic(error, None)
    assert raised.value is error


def test_a_plain_error_of_the_checker_is_an_internal_error() -> None:
    """A checker's refusals carry codes, so an error without one is a defect
    unless the site says what its plain errors report."""
    lowering = _Elaborator(
        QvrQiecSource(syntax=parse(""), module_name="codes", file_path="codes.qvr")
    )
    with pytest.raises(InternalInvariantError, match="ValueError: broken"):
        lowering._fail_kernel(None, ValueError("broken"))
    with pytest.raises(QiecDiagnosticError) as raised:
        lowering._fail_kernel(None, ValueError("broken"), fallback="qiec-index")
    assert raised.value.code == "qiec-index"
    with pytest.raises(QiecDiagnosticError) as raised:
        lowering._fail_kernel(None, KernelError("m", "qiec-row"), fallback="qiec-index")
    assert raised.value.code == "qiec-row"
