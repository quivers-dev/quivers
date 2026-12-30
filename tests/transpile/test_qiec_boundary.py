"""Conformance tests for the shared QIEC-to-transpiler boundary."""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx
import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_file, interpret_source
from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.qiec import run_named
from quivers.qiec.discharge import discharge_module
from quivers.qiec.holes import hole_sites
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.kinds import NAT
from quivers.qiec.module import called_computations
from quivers.qiec.names import source_name
from quivers.qiec.program_runtime import run_deduction
from quivers.qiec.serialization import SerializationError, dumps, to_data
from quivers.qiec.terms import Bind, Call, LiteralValue, Local, Loop
from quivers.qiec.types import INT, IndexLiteral
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile.plan import Lower, target_name
from quivers.transpile.qiec_ir import (
    IRQiecCheckedModule,
    IRQiecModule,
    IRQiecReturn,
    analyze_qiec_capabilities,
    host_runtime_capability_diagnostics,
    lower_qiec_ir,
    project_for_target,
)


_OLD_PROGRAM = """\
object Resp : FinSet 4
object Values : Real 1

program prog : Resp -> Values
    let x <- sample Beta(concentration1=2.0, concentration0=2.0)
    return x
export prog
"""

_OLD_PROGRAM_WITH_QIEC_METADATA = "index Nat = Z | S(Nat)\n\n" + _OLD_PROGRAM

_QIEC_COMPUTATION = """\
define answer() : Int !{} =
    return 42

object Resp : FinSet 4
object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x
export prog
"""

_ILL_TYPED_QIEC_METADATA = """\
effect Broken
    ask : Missing

object Resp : FinSet 4
program prog : Resp -> Resp
    let x <- sample Bernoulli(probs=0.5)
    return x
export prog
"""

_EFFECTFUL_QIEC = """\
effect State[S : Type]
    get : S

instance cell : State[Int]

define read() : Int !{cell} =
    perform cell.get()
"""

_PARAMETERIZED_QIEC = """\
define identity(value : Int) : Int !{} =
    return value
"""


@pytest.mark.parametrize("target", available_targets())
def test_checked_qiec_metadata_can_accompany_old_program(target: str) -> None:
    """Static QIEC declarations preserve the accompanying program."""
    output = transpile(parse(_OLD_PROGRAM_WITH_QIEC_METADATA), target=target)

    assert output
    assert b"x" in output
    if target in {"bugs", "jags"}:
        # These graph languages reject an empty declaration-only model. The
        # neutral sentinel also keeps a mixed model syntactically uniform.
        assert b"qiec_declarations" in output


def test_qiec_computation_enters_typed_ir_without_blanket_refusal() -> None:
    ir = Lower().forward(parse(_QIEC_COMPUTATION))

    assert [item.name for item in ir.module.computations] == ["prog", "answer"]
    computation = ir.module.computations[1]
    assert computation.name == "answer"
    assert isinstance(computation.body, IRQiecReturn)
    assert analyze_qiec_capabilities(ir.module, "pyro") == ()
    assert analyze_qiec_capabilities(ir.module, "stan") == ()


@pytest.mark.parametrize("target", available_targets())
def test_invalid_qiec_metadata_fails_exact_check_before_render(target: str) -> None:
    """A mixed module cannot use metadata treatment to bypass QIEC checking."""
    with pytest.raises(QiecDiagnosticError) as exc_info:
        transpile(parse(_ILL_TYPED_QIEC_METADATA), target=target)

    assert exc_info.value.code == "qiec-unbound"
    assert "unknown or unsaturated type 'Missing'" in exc_info.value.message


def test_qiec_declarations_lower_without_a_probabilistic_program() -> None:
    ir = Lower().forward(parse("index Nat = Z | S(Nat)\n"))

    assert ir.body == ()
    assert ir.inputs == ()
    assert [sort.name for sort in ir.module.index_sorts] == ["Nat"]


def test_checked_qiec_metadata_is_preserved_in_structural_ir() -> None:
    ir = Lower().forward(parse(_OLD_PROGRAM_WITH_QIEC_METADATA))

    assert isinstance(ir.module, IRQiecModule)
    assert [sort.name for sort in ir.module.index_sorts] == ["Nat"]


def test_typed_qiec_ir_round_trips_through_didactic_json() -> None:
    ir = Lower().forward(parse(_EFFECTFUL_QIEC, "state.qvr"))

    assert type(ir).model_validate_json(ir.model_dump_json()) == ir


@pytest.mark.parametrize(
    "text",
    [
        "object A : FinSet 3\nobject B : FinSet 2\n",
        _OLD_PROGRAM.rpartition("export prog")[0]
        + "program other : Resp -> Int\n    let answer = 1\n    return answer\n",
    ],
)
def test_checked_only_lowering_needs_no_target_or_export(text: str) -> None:
    source = parse(text)
    checked = lower_qvr_to_qiec(source)
    plan = Lower().forward(source, target="unused-target", optimize=False)

    assert plan.module is None
    assert type(plan).model_validate(plan.model_dump()) == plan
    restored = type(plan).model_validate_json(plan.model_dump_json())
    assert dumps(restored.checked_module()) == dumps(checked)


@pytest.mark.parametrize(
    "corruption", ["computation", "duplicate", "instance", "parameters"]
)
def test_checked_ir_rejects_malformed_program_entry_wiring(corruption: str) -> None:
    checked = lower_qvr_to_qiec(parse(_OLD_PROGRAM))
    (entry,) = checked.entries
    entries = {
        "computation": (entry.with_(computation=ComputationId.derive("absent")),),
        "duplicate": (entry, entry),
        "instance": (entry.with_(score_instance=entry.random_instance),),
        "parameters": (
            entry.with_(
                telescope=lower_qvr_to_qiec(
                    parse("define n[k : Nat]() : Int !{} =\n    return 1\n")
                )
                .computations[0]
                .telescope
            ),
        ),
    }
    broken = checked.with_(entries=entries[corruption])
    with pytest.raises(dx.ValidationError, match="program entry"):
        IRQiecCheckedModule(module=broken)
    with pytest.raises(dx.ValidationError, match="program entry"):
        IRQiecCheckedModule.from_data(to_data(broken))


@pytest.mark.parametrize("effect", ["Random", "Score"])
def test_entry_must_handle_the_instance_its_computation_uses(effect: str) -> None:
    source = f"instance other : {effect}\n\n" + _OLD_PROGRAM.replace(
        "    return x", "    score penalty = x * x\n    return x"
    )
    checked = lower_qvr_to_qiec(parse(source))
    (entry,) = checked.entries
    other = next(
        item.entry.instance for item in checked.instances if item.name == "other"
    )
    different = entry.with_(**{f"{effect.lower()}_instance": other})
    broken = checked.with_(entries=(different,))
    assert lower_qiec_ir(checked).module == checked
    with pytest.raises(dx.ValidationError, match="computation's effect instances"):
        lower_qiec_ir(broken)
    with pytest.raises(dx.ValidationError, match="computation's effect instances"):
        IRQiecCheckedModule.from_data(to_data(broken))


def test_checked_ir_retains_typed_holes_until_serialization() -> None:
    draft = lower_qvr_to_qiec(parse("define todo() : Int !{} =\n    return ?amount\n"))
    ir = lower_qiec_ir(draft)
    assert ir.module is draft
    assert [site.name for site in hole_sites(ir.module)] == ["amount"]
    with pytest.raises(SerializationError, match="hole"):
        ir.model_dump_json()


def test_standalone_count_retains_the_search_entry_and_its_helpers() -> None:
    path = Path(__file__).parents[2] / "docs/examples/qiec/semiring-ambiguity.qvr"
    checked = lower_flat_to_qiec(interpret_file(path))
    ir = lower_qiec_ir(checked)
    restored = IRQiecCheckedModule.model_validate_json(ir.model_dump_json()).module
    names_by_id = {item.id: item.name for item in restored.computations}
    owner = next(item for item in restored.computations if item.name == "Count.run")
    assert {"Count.$goal", "Count.$derive"} <= {
        names_by_id[identity] for identity in called_computations(owner.body)
    }
    assert run_deduction(restored, "Count", tokens=["birds", "fly"]).weight == 2

    projection = project_for_target(checked, discharge_module(checked), "pyro")
    names = {item.name for item in projection.computations}
    assert {"Count.run", "Count.$goal", "Count.$derive"} <= names
    assert "qiec:capability:search:Count.run" in {
        item.kind for item in analyze_qiec_capabilities(projection, "pyro")
    }


def test_selected_program_scopes_search_and_retains_both_source_exports() -> None:
    path = Path(__file__).parents[1] / "fixtures/qiec/ambiguous_deduction.qvr"
    text = path.read_text().rpartition("export attach")[0]
    declarations, _, attach = text.partition("program attach")
    attach = "program attach" + attach
    independent = """
program unrelated : Term -> Weight
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

"""
    exports = "export unrelated\nexport attach\n"
    surface = interpret_source(declarations + independent + attach + exports).module
    plan = Lower().forward(surface, target="stan")
    checked = type(plan).model_validate_json(plan.model_dump_json()).checked_module()
    assert {entry.name for entry in checked.entries} == {"attach", "unrelated"}
    assert b"normal" in transpile(surface, target="stan")
    active = interpret_source(declarations + attach + independent + exports).module
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(active, target="stan")
    assert caught.value.kinds == ["qiec:capability:search:Ambiguous.run"]


def test_handler_clause_loop_reaches_a_deduction_from_a_non_program_root() -> None:
    checked = lower_qvr_to_qiec(
        parse("""
effect Ask
    query : Int

instance ask : Ask

define helper() : Int !{} =
    return 9

handler answer for Ask : Int -> Int [coverage=total, forwards=none, implementation=authored]
    query resumes 1 =>
        let value <- helper()
        resume(value)

define execute() : Int !{} =
    handle ask with answer in
        perform ask.query()

object Place : FinSet 1

object Flags : Bool

program unrelated : Place -> Flags
    let z <- sample Bernoulli(probs=0.5)
    return z

export unrelated
""")
    )
    helper = next(item for item in checked.computations if item.name == "helper")
    helper = helper.with_(
        name="Demo.run",
        origin=helper.origin.with_(structural_path=("deductions", "Demo", "run")),
    )
    handler = next(item for item in checked.handlers if item.name == "answer")
    (clause,) = handler.clauses
    body = clause.body
    assert isinstance(body, Bind) and isinstance(body.first, Call)
    loop = Loop(
        binders=(Local(name="state", type=INT), Local(name="index", type=INT)),
        extent=IndexLiteral(value=1, sort=NAT),
        initial=LiteralValue(value=0, type=INT),
        body=body.first.with_(name=helper.name),
        collect=False,
        result_type=INT,
    )
    handler = handler.with_(clauses=(clause.with_(body=body.with_(first=loop)),))
    module = checked.with_(
        computations=tuple(
            helper if item.id == helper.id else item for item in checked.computations
        ),
        handlers=tuple(
            handler if item.id == handler.id else item for item in checked.handlers
        ),
    )
    restored = IRQiecCheckedModule.from_data(lower_qiec_ir(module).to_data()).module
    assert run_named(restored, "execute", ()).value == 9
    projection = project_for_target(restored, discharge_module(restored), "pyro")
    assert any(item.name == "Demo.run" for item in projection.computations)
    for graph in (restored, projection):
        (diagnostic,) = host_runtime_capability_diagnostics(graph, "pyro")
        assert diagnostic.kind == "qiec:capability:search:Demo.run"


@pytest.mark.parametrize("example", ["packed-boolean-proof-outcomes", "name-phylogeny"])
def test_checked_ir_round_trips_native_handlers_and_record_terms(example: str) -> None:
    path = Path(__file__).parents[2] / "docs/examples/qiec" / f"{example}.qvr"
    checked = lower_flat_to_qiec(interpret_file(path))
    ir = lower_qiec_ir(checked)
    assert dumps(
        IRQiecCheckedModule.model_validate_json(ir.model_dump_json()).module
    ) == dumps(checked)


def test_capability_analysis_is_target_specific_and_source_located() -> None:
    qiec = Lower().forward(parse(_EFFECTFUL_QIEC, "state.qvr")).module

    assert analyze_qiec_capabilities(qiec, "pyro") == ()
    diagnostics = analyze_qiec_capabilities(qiec, "stan")
    assert {diagnostic.feature for diagnostic in diagnostics} == {
        "effectful-row",
        "perform",
    }
    assert all(diagnostic.code == "qiec-capability" for diagnostic in diagnostics)
    assert all(diagnostic.computation == "read" for diagnostic in diagnostics)
    assert all(diagnostic.origin is not None for diagnostic in diagnostics)
    assert all(
        diagnostic.origin.line == 6 for diagnostic in diagnostics if diagnostic.origin
    )
    message = str(
        UnsupportedConstruct(
            "qvr-stan", [diagnostic.kind for diagnostic in diagnostics]
        )
    )
    assert "QIEC computation `read`" in message
    assert "`perform` QIEC capability" in message
    assert "silently erasing it would change the program" in message


def test_graphical_targets_refuse_named_qiec_parameters() -> None:
    qiec = Lower().forward(parse(_PARAMETERIZED_QIEC)).module

    assert analyze_qiec_capabilities(qiec, "stan") == ()
    for target in ("bugs", "jags"):
        diagnostics = analyze_qiec_capabilities(qiec, target)
        assert [diagnostic.kind for diagnostic in diagnostics] == [
            "qiec:capability:named-parameter:identity"
        ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "schema_chart_parser.qvr",
            "qiec:capability:search:lp_parser.run",
        ),
        (
            "term_autoencoder/term_autoencoder.qvr",
            "qiec:capability:neural-attachment:reconstruct",
        ),
    ],
)
def test_host_runtime_capabilities_match_the_transpile_boundary(
    source: str,
    expected: str,
) -> None:
    """Every user-facing diagnostic surface selects the same entry root."""

    path = Path(__file__).resolve().parents[2] / "docs" / "examples" / "source" / source
    example = path.stem
    parsed = parse(path.read_text(), str(path))
    module = lower_qvr_to_qiec(parsed, module_name=example, file_path=str(path))
    assert [
        diagnostic.kind for diagnostic in analyze_qiec_capabilities(module, "pyro")
    ] == [expected]
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(parsed, target="pyro")
    assert caught.value.kinds == [expected]


_PROGRAM_CALLING_PROGRAM = """\
object X : FinSet 2
object R : FinSet 2
object Values : Real 1

program sub : X -> Values * Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let b <- sample Normal(loc=a, scale=1.0)
    return (a, b)
program main : X -> Values
    let (u, v) <- program sub
    let s = u + v
    let w <- sample Normal(loc=s, scale=1.0)
    return w
export main
"""


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_a_program_drawn_from_is_planned_in_place(target: str) -> None:
    """A program another program draws from runs in place on every
    target: the names it returns take the pattern's, so its draws are
    the sites ``u`` and ``v`` of the root, and no host computation is
    defined for it."""
    emitted = transpile(parse(_PROGRAM_CALLING_PROGRAM), target=target).decode("utf-8")
    assert "qiec_sub" not in emitted
    assert "_draw_u_v" not in emitted
    for site in ("u", "v", "w"):
        assert site in emitted


_PREFIXED = _PROGRAM_CALLING_PROGRAM.replace(
    "    let (u, v) <- program sub\n    let s = u + v\n",
    "    let pair <- program sub\n    let s = pair[0] + pair[1]\n",
)


@pytest.mark.parametrize("target", ("pyro", "stan", "turing", "webppl", "church"))
def test_a_prefixed_site_is_spelled_with_the_target_separator(target: str) -> None:
    """A local of a program drawn under one name is the site ``pair$a``
    on the reference machine and ``pair____a`` in every emission, since
    no target admits ``$`` in an identifier and ``pair__a`` spells the
    distinct name ``pair.a``."""
    emitted = transpile(parse(_PREFIXED), target=target).decode("utf-8")
    assert "$" not in emitted
    assert "pair____a" in emitted
    assert "pair____b" in emitted


def test_stan_reserved_input_is_distinct_from_its_authored_spelling() -> None:
    reserved_spelling = target_name("target", target="stan")
    program = parse(f"""
object One : FinSet 1

program names(target : Real, {reserved_spelling} : Real) : One -> Real 1
    let value = target + {reserved_spelling}
    return value

export names
""")
    lookalike_spelling = target_name(reserved_spelling, target="stan")
    assert source_name(reserved_spelling) == "target"
    assert source_name(lookalike_spelling) == reserved_spelling

    output = transpile(program, target="stan").decode()
    assert f"real {reserved_spelling};" in output
    assert f"real {lookalike_spelling};" in output
    assert "real target;" not in output
