"""Exercise the native assets of an installed Quivers wheel."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
import tempfile

import torch

import quivers
from quivers.cli.migrations import CHAIN, compose_migration, vcs_coverage_report
from quivers.cli.migrations import _grammar as migration_grammar
from quivers.dsl import loads, parse
from quivers import _grammar_build as grammar_build
from quivers.dsl.pygments_lexer import QvrLexer
from quivers.cli import check_file as check_one
from quivers.dsl import Compiler
from quivers.qiec import invoke_entry
from quivers.qiec.numbers import host_value
from quivers.modeling import Model
from quivers.special import betainc, gammainc
from quivers.transpile import available_targets, transpile


_EXPECTED_DEPENDENCIES = {
    "didactic": "0.18.3",
    "panproto": "0.79.0",
    "panproto-grammars-all": "0.79.0",
}


def _check_dependency_versions() -> None:
    """Require the release smoke's intentionally pinned dependency set."""

    for distribution, expected in _EXPECTED_DEPENDENCIES.items():
        try:
            actual = version(distribution)
        except PackageNotFoundError as error:
            raise SystemExit(
                f"installed-wheel smoke is missing {distribution}=={expected}"
            ) from error
        if actual != expected:
            raise SystemExit(
                "installed-wheel smoke requires "
                f"{distribution}=={expected}, found {actual}"
            )


def _check_ordered_windows() -> None:
    """Use the installed typed window builtin above the native dispatch threshold."""
    source = """object Runs : FinSet 1
object Values : Real 64

define encode(starts : Real[Fin 64], queries : Real[Fin 64], weights : Real[Fin 64]) : Real[Fin 64] !{} =
    let basis = lag -> [1.0 + lag]
    return reindex_axis[Fin 64](flatten(ordered_window_sum(starts, starts, weights, queries, 1.0, 0.0, 0.125, false, [0.0], basis)))

program run(starts : Real[Fin 64], queries : Real[Fin 64], weights : Real[Fin 64]) : Runs -> Values
    let result <- encode(starts, queries, weights)
    return result
export run
"""
    starts = torch.arange(64, dtype=torch.float64) / 8
    queries = starts + 0.125
    weights = torch.ones_like(starts, requires_grad=True)
    model = loads(source).morphism
    value = model.rsample(
        torch.zeros((1, 1), dtype=starts.dtype),
        observations={"starts": starts, "queries": queries, "weights": weights},
    )
    lag = queries[:, None] - starts[None, :]
    weights_by_query = torch.where((lag >= 0.0) & (lag <= 0.125), 1.0 + lag, 0.0)
    expected = weights_by_query @ weights
    torch.testing.assert_close(value, expected, rtol=0.0, atol=0.0)
    (gradient,) = torch.autograd.grad(value.sum(), (weights,))
    torch.testing.assert_close(
        gradient, weights_by_query.sum(dim=0), rtol=0.0, atol=0.0
    )


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    package = Path(quivers.__file__).resolve()
    if package.is_relative_to(project / "src"):
        raise SystemExit(f"smoke test imported the source checkout: {package}")
    _check_dependency_versions()
    shape = torch.tensor(1.0, dtype=torch.float64)
    point = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    torch.testing.assert_close(betainc(shape, shape, point), point, rtol=2e-15, atol=0)
    torch.testing.assert_close(
        gammainc(shape, point), -torch.expm1(-point), rtol=2e-15, atol=0
    )

    def no_current_compiler() -> str:
        raise AssertionError("current parser attempted a source build")

    def no_migration_compiler(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("migration parser attempted a source build")

    grammar_build._compiler = no_current_compiler
    migration_grammar._compile_parser = no_migration_compiler

    module = parse("index Nat = Z | S(Nat)\n")
    if len(module.statements) != 1:
        raise SystemExit("installed-wheel parser returned the wrong module")
    if not list(QvrLexer().get_tokens("index Nat = Z | S(Nat)\n")):
        raise SystemExit("installed-wheel highlighter returned no tokens")
    _check_ordered_windows()

    question_source = project / "docs/reference/qvr/source/reindexed_question.qvr"
    question = loads(question_source.read_text(encoding="utf-8"))
    question_run = question.run(
        "example", data={"sentence": ("how", "tall", "is", "jo", "?")}
    )
    if float(question_run.value) != 2.0:
        raise SystemExit("installed-wheel reindexed CCG proofs lost a lexical reading")

    law_source = parse(
        """\
effect Read
    get : Bool

instance reader : Read

handler fixed for Read : Bool -> Bool
    get resumes 1 =>
        resume(true)

define once() : Bool !{reader} =
    perform reader.get()

define twice() : Bool !{reader} =
    let ignored <- perform reader.get()
    perform reader.get()

define entry() : Bool !{} =
    handle reader with fixed in
        once()

effect_law repeat_read [instance=reader, operations=[get], left=once, right=twice, handlers=[fixed]]
"""
    )
    plan = Compiler(law_source, module_name="law-smoke").effect_plan("entry")
    if len(plan.laws) != 1 or plan.laws[0].status != "checked":
        raise SystemExit("installed-wheel compiler failed to check the authored law")
    legacy = b"define effect_law(x : Bool) : Bool !{} =\r\n    return x\r\n"
    if compose_migration("v0.70.0", "HEAD")(legacy) != legacy:
        raise SystemExit("installed-wheel migration changed an old law identifier")

    total_source = b"""\
define either(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

define both(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

effect Branch
    select : Bool, Bool -> Bool

instance branch : Branch

handler sum_branch for Branch : Bool -> Bool [coverage=total]
    select(a : Bool, b : Bool) resumes omega =>
        resume [false, true] using (either, both)

define entry() : Bool !{} =
    handle branch with sum_branch in
        perform branch.select(false, true)
"""
    total_module = Compiler(parse(total_source), module_name="total-smoke").qiec_module
    if (
        total_module is None
        or host_value(invoke_entry(total_module, "entry").value) is not True
    ):
        raise SystemExit("installed-wheel weighted resumption returned the wrong value")
    long_total = total_source.replace(
        b"resume [false, true] using (either, both)",
        b"total i : 2 of [a, b][i] * resume([false, true][i]) using (either, both)",
    ).replace(b"select : Bool, Bool ->", b"select : Bool * Bool ->")
    if compose_migration("weighted-total-long", "HEAD")(long_total) != total_source:
        raise SystemExit("installed-wheel migration changed the weighted resumption")

    qiec_source = parse("define answer() : Int !{} =\n    return 42\n")
    rendered: dict[str, bytes] = {}
    for target in available_targets():
        rendered[target] = transpile(qiec_source, target=target)
        if b"qiec_answer" not in rendered[target]:
            raise SystemExit(
                f"installed-wheel {target} transpiler omitted QIEC computation"
            )
    namespace: dict[str, object] = {}
    exec(rendered["pyro"], namespace)
    if namespace["qiec_answer"]() != 42:  # type: ignore[operator]
        raise SystemExit("installed-wheel Python QIEC runtime returned wrong value")

    checked = Compiler(qiec_source, module_name="smoke", file_path="smoke.qvr")
    module = checked.qiec_module
    if module is None:
        raise SystemExit("installed-wheel compiler produced no checked module")
    if invoke_entry(module, "answer").value != 42:
        raise SystemExit("installed-wheel reference machine returned wrong value")
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "model.qvr"
        path.write_text(
            "object Obs : FinSet 4\n\n"
            "program prog : Obs -> Obs\n"
            "    let a <- sample Normal(loc=0.0, scale=1.0)\n"
            "    observe y : Obs <- Normal(loc=a, scale=0.5)\n"
            "    return a\n"
            "export prog\n"
        )
        if check_one(path):
            raise SystemExit("installed-wheel check reported diagnostics on a program")
        program = Compiler(
            parse(path.read_bytes(), file_path=str(path)),
            module_name="model",
            file_path=str(path),
        ).qiec_module
        if program is None:
            raise SystemExit("installed-wheel compiler produced no program entry")
        run = invoke_entry(
            program, "prog", ((0.1, 0.2, 0.3, 0.4),), sites={"a": 0.5}, seed=0
        )
        if run.value != 0.5 or run.log_joint is None:
            raise SystemExit("installed-wheel program run returned the wrong value")
        symbolic = (
            path.read_text()
            .replace("FinSet 4", "FinSet _")
            .replace("program prog :", "program prog(y : Real[Fin Obs]) :")
        )
        model = Model(symbolic)
        bound = model.bind({"y": torch.tensor([0.1, 0.2, 0.3, 0.4])})
        if bound.schema.describe()["y"] != {
            "role": "observation",
            "type": "Real[Fin 4]",
        }:
            raise SystemExit("installed-wheel model lost its specialized data contract")
        recorded = bound.trace({"a": torch.tensor([0.5])})
        if (
            recorded.output.item() != 0.5
            or not torch.isfinite(recorded.log_joint).all()
        ):
            raise SystemExit("installed-wheel model trace returned an invalid result")
        dependent = Model(
            "object Out : Real 1\n"
            "program dependent[n : Nat](count : Nat, y : Real[Fin n]) : n -> Out\n"
            "    let a <- sample Normal(loc=0.0, scale=1.0)\n"
            "    let mean = a + count\n"
            "    observe y : n <- Normal(loc=mean, scale=1.0)\n"
            "    return a\n"
            "export dependent\n"
        )
        dependent_data = {"count": torch.tensor(2), "y": torch.ones(3)}
        bound = dependent.bind(dependent_data)
        if bound.schema.describe()["count"].get("constraint") != "nonnegative":
            raise SystemExit("installed-wheel model lost its runtime Nat constraint")
        if bound.schema.describe()["y"]["type"] != "Real[Fin 3]":
            raise SystemExit("installed-wheel model did not infer its static extent")
        if not torch.isfinite(bound.trace({"a": torch.zeros(1)}).log_joint).all():
            raise SystemExit(
                "installed-wheel dependent program returned invalid density"
            )
        try:
            dependent.bind({**dependent_data, "count": torch.tensor(-1)})
        except TypeError, ValueError:
            pass
        else:
            raise SystemExit("installed-wheel runtime accepted a negative Nat input")

    count_source = """object Row : FinSet _
program counts(trials: Int[Fin Row], p: Real, y: Int[Fin Row]) : Row -> Row
    observe y : Row <- ZeroInflatedBinomial(zero_prob=0.25, total_count=trials, probs=p)
    return y
export counts
"""
    probability = torch.tensor(0.5, requires_grad=True)
    count_data = {
        "trials": torch.tensor([0, 3]),
        "p": probability,
        "y": torch.tensor([0, 1]),
    }
    count_model = Model(count_source)
    count_trace = count_model.bind(count_data).trace()
    expected = torch.tensor(9 / 32, dtype=torch.float64).log()
    torch.testing.assert_close(count_trace.log_joint.reshape(()), expected)
    torch.testing.assert_close(
        torch.autograd.grad(count_trace.log_joint.sum(), probability)[0],
        torch.tensor(-2.0),
    )
    checked_counts = Compiler(
        parse(count_source.replace("FinSet _", "FinSet 2"))
    ).qiec_module
    if checked_counts is None:
        raise SystemExit("installed-wheel count program has no checked entry")
    count_run = invoke_entry(checked_counts, "counts", ((0, 3), 0.5, (0, 1)))
    if (
        count_run.log_joint is None
        or abs(count_run.log_joint - expected.item()) > 1e-12
    ):
        raise SystemExit("installed-wheel native/reference count scores disagree")
    try:
        count_model.bind({**count_data, "trials": torch.tensor([0, 2**53 + 1])}).trace()
    except ValueError as error:
        if "2**53" not in str(error):
            raise
    else:
        raise SystemExit("installed-wheel count kernel rounded an unsupported integer")
    exact_module = Compiler(
        parse("define exact_integer() : Int !{} =\n    return 9007199254740993\n")
    ).qiec_module
    if (
        exact_module is None
        or invoke_entry(exact_module, "exact_integer").value != 2**53 + 1
    ):
        raise SystemExit("installed-wheel compiler rounded an exact integer literal")

    available = set(migration_grammar.available_revisions())
    missing = set(CHAIN) - available
    if missing:
        raise SystemExit(f"wheel is missing parser assets for: {sorted(missing)}")
    for revision in CHAIN:
        migration_grammar.registry_for(revision)

    source = b"bundle installed_wheel = [first, second]\n"
    expected = b"bundle installed_wheel : [first, second]\n"
    migrated = compose_migration("v0.14.0", "HEAD")(source)
    if migrated != expected:
        raise SystemExit(f"installed-wheel migration mismatch: {migrated!r}")

    old_model = b"""\
object Row : FinSet 1
program p : Row -> Real 1
    sample z <- Normal(loc=0.0, scale=1.0)
    return z
export p
"""
    new_model = old_model.replace(b"sample z <- Normal", b"let z <- sample Normal")
    for revision in ("v0.71.0", "named-law-values"):
        if compose_migration(revision, "HEAD")(old_model) != new_model:
            raise SystemExit(
                f"installed-wheel model binding migration failed from {revision}"
            )
    if not parse(new_model).statements:
        raise SystemExit("installed-wheel model binding did not parse")

    uncovered = [report for report in vcs_coverage_report() if report.uncovered_removed]
    if uncovered:
        raise SystemExit(f"migration coverage has uncovered rules: {uncovered!r}")


if __name__ == "__main__":
    main()
