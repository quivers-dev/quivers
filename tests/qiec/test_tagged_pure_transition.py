"""Check shared pure applications inside tagged state lowering."""

from fractions import Fraction
from hashlib import sha256

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ApplyPure,
    Bind,
    Call,
    Case,
    EffectScalarObservationRequest,
    ExactJvp,
    If,
    JvpBoundaryError,
    RuntimeConfiguration,
    RuntimeSelection,
    discharge_computation,
    discharge_module,
    dumps,
    exact_jvp,
    loads,
    run_named,
    validate_module,
)
from quivers.qiec.builtins import SCORE_ADD
from quivers.transpile import transpile
from tests.qiec.test_state_specialization import _terms

_HEAD = """\
effect Cell
    halt : Real -> Real

instance cell : Cell

handler tagged for Cell : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value + 3.0 * s
    halt(u : Real) resumes 0 =>
"""
_OWNER = """
define caller(s : Real, u : Real, x : Real) : Real !{} =
    handle cell with tagged(s) in
"""
_OBSERVED = """
instance score : Score

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define mark(value : Real) : Real !{score} =
    perform score.add(weight(2.0 * value))
    return value

define observed(s : Real, u : Real, x : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        let value <- caller(s, u, x)
        mark(value)
"""
_POINT = (Fraction(7, 4), Fraction(2))
_DIRECTION = (Fraction(1, 2), Fraction(3, 2), Fraction(1, 4))
_EPSILON = Fraction(1, 512)


def _additions(m):
    return "".join(
        f"        let t{i} = {'s' if i == 0 else f't{i - 1}'} + u\n" for i in range(m)
    )


def _abort_source(n, m, *, ordinary_helper=False):
    ordinary = ""
    if ordinary_helper:
        ordinary = (
            "\ndefine accumulate(u : Real, s : Real) : Real !{} =\n"
            + _additions(m).replace("        ", "    ")
            + f"    return t{m - 1}\n"
        )
        clause = "        let answer <- accumulate(u, s)\n        return answer\n"
    else:
        clause = _additions(m) + f"        return t{m - 1}\n"

    layers = []
    indent = "        "
    for i in range(n, 0, -1):
        layers.append(
            f"{indent}if x > {i}.0 then\n"
            f"{indent}    perform cell.halt({i}.0 * u)\n"
            f"{indent}else\n"
        )
        indent += "    "
    return (
        _HEAD
        + clause
        + ordinary
        + _OWNER
        + "".join(layers)
        + indent
        + "return 2.0 * s\n"
    )


def _mixed_source(n, m):
    header = _HEAD.replace(
        "    halt : Real -> Real", "    halt : Real -> Real\n    go : Real -> Real"
    )
    clause = (
        "        return s - 2.0 * u\n    go(u : Real) resumes 1 =>\n"
        + _additions(m)
        + f"        resume(t{m - 1}) with (t{m - 1})\n"
    )
    steps = "".join(f"        let reply{i} <- perform cell.go(u)\n" for i in range(n))
    return (
        header
        + clause
        + _OWNER
        + steps
        + f"""        if x > 0.0 then
            perform cell.halt(u)
        else
            return reply{n - 1}
"""
    )


def _entry(module, name):
    return next(item for item in module.computations if item.name == name)


def _expected(n, m, *, mixed, taken):
    s, u = _POINT
    ds, du, _ = _DIRECTION
    if mixed:
        # Abort returns the old state with a local correction. Normal exit
        # applies the handler return to the reply and the final state.
        coefficient = n * m
        return (
            ExactJvp(s + (coefficient - 2) * u, ds + (coefficient - 2) * du)
            if taken
            else ExactJvp(4 * (s + coefficient * u), 4 * (ds + coefficient * du))
        )
    # At x=1 the first available halt switches from no request to halt(u).
    if taken:
        return ExactJvp(s + m * u, ds + m * du)
    return ExactJvp(5 * s, 5 * ds)


@pytest.mark.parametrize("mixed", (False, True))
@pytest.mark.parametrize(("n", "m"), ((2, 2), (6, 2), (6, 9), (18, 25)))
def test_tagged_shared_clause_has_linear_nodes_and_regular_branch_actions(n, m, mixed):
    source = (_mixed_source if mixed else _abort_source)(n, m)
    compiler = Compiler(parse(source), module_name="tagged-transition")
    raw = compiler.qiec_module
    assert raw is not None
    owner = _entry(raw, "caller")
    flat = discharge_computation(owner, raw)
    assert dumps(flat.body).count("add_real") == n * m + 1

    plan = compiler.effect_plan("caller")
    assert plan.discharge.obstacles == ()
    (rewrite,) = plan.discharge.rewrites
    assert rewrite.computation == owner.id and rewrite.method == "recursive-state"
    (identity,) = rewrite.companions
    compact = plan.discharge.module
    (helper,) = (item for item in compact.computations if item.id == identity)
    body = _entry(compact, "caller").body
    all_terms = tuple(_terms(body))
    applications = tuple(term for term in all_terms if isinstance(term, ApplyPure))
    assert len(applications) == n and {term.callee for term in applications} == {
        identity
    }
    assert len({term.origin for term in applications}) == n
    assert not any(isinstance(term, Call) for term in all_terms)
    assert dumps(helper.body).count("add_real") == m
    assert dumps(body).count("add_real") == 1
    assert len(tuple(_terms(helper.body))) == 2 * m + 1
    assert len(all_terms) <= 12 * n + 20
    assert len(compact.constructors) == len(raw.constructors) + 2

    threshold = Fraction(0 if mixed else 1)
    restored = loads(dumps(compact))
    for graph in (raw, compact, restored):
        with pytest.raises(JvpBoundaryError, match="equality"):
            exact_jvp(graph, "caller", (*_POINT, threshold), _DIRECTION)
    for multiplier in (-1, 1):
        requested = (*_POINT, threshold + multiplier * _EPSILON)
        expected = _expected(n, m, mixed=mixed, taken=multiplier > 0)
        for graph in (raw, compact, restored):
            assert exact_jvp(graph, "caller", requested, _DIRECTION) == expected
        checked = plan.check_native_observation(
            EffectScalarObservationRequest(requested, _DIRECTION)
        )
        assert checked.comparison.source == checked.comparison.staged == expected
        assert checked.comparison.status == "checked"


@pytest.mark.parametrize("mixed", (False, True))
def test_tagging_at_the_site_preserves_outward_address_and_ordinary_call_mutation(
    mixed,
):
    source = (_mixed_source if mixed else _abort_source)(4, 3)
    raw = Compiler(parse(source + _OBSERVED)).qiec_module
    assert raw is not None
    compact = discharge_module(raw).module
    caller = _entry(compact, "caller")
    first_application = next(
        term for term in _terms(caller.body) if isinstance(term, ApplyPure)
    )
    helper = next(
        item for item in compact.computations if item.id == first_application.callee
    )

    def ordinary(term):
        if isinstance(term, ApplyPure):
            return Call(
                callee=term.callee,
                name=helper.name,
                arguments=term.arguments,
                static_arguments=(),
                result_type=term.result_type,
                effects=helper.type.effects,
                origin=term.origin,
            )
        if isinstance(term, Bind):
            return term.with_(first=ordinary(term.first), then=ordinary(term.then))
        if isinstance(term, If):
            return term.with_(
                then=ordinary(term.then), otherwise=ordinary(term.otherwise)
            )
        if isinstance(term, Case):
            return term.with_(
                branches=tuple(
                    branch.with_(body=ordinary(branch.body)) for branch in term.branches
                )
            )
        return term

    mutant = compact.with_(
        computations=tuple(
            item.with_(body=ordinary(item.body)) if item.id == caller.id else item
            for item in compact.computations
        )
    )
    validate_module(mutant)
    configuration = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core", options={"handlers": {"accumulate": {"kind": "score"}}}
            ),
        )
    )
    for taken in (False, True):
        threshold = Fraction(0 if mixed else 1)
        point = (*_POINT, threshold + (_EPSILON if taken else -_EPSILON))
        expected = _expected(4, 3, mixed=mixed, taken=taken)
        addresses = []
        for graph in (raw, compact, mutant):
            values = run_named(
                graph, "observed", tuple(map(float, point)), runtime=configuration
            )
            assert tuple(item.item() for item in values.value) == (
                float(expected.value),
                float(2 * expected.value),
            )
            (event,) = (
                e
                for e in values.trace
                if e.event == "operation.requested"
                and e.detail["operation"] == str(SCORE_ADD)
            )
            addresses.append(event.detail["address"])
        original, selected, wrong = addresses
        assert original == selected
        assert original[0] == wrong[0] and original[2] == wrong[2] == ()
        assert original[1] == (("call", "mark#2"),)
        extra_calls = 4 if mixed else int(taken)
        assert wrong[1] == (("call", f"mark#{2 + extra_calls}"),)


def test_actual_target_falls_back_to_the_legacy_source_artifact():
    parsed = parse(_mixed_source(3, 4))
    plan = Compiler(parsed).effect_plan("caller")
    assert plan.stages[0].stage == "recursive-state"
    pyro = plan.target_evidence("pyro")
    assert pyro.projection == "source"
    (stage,) = pyro.stages
    assert stage.stage == "source-handler" and stage.companions == ()
    code = transpile(parsed, target="pyro")
    # The digest covers the embedded finite-position, complex-number and loop runtime.
    assert (
        pyro.artifact_digest
        == sha256(code).hexdigest()
        == "56d0226ebf01c0a599a00219c5e6f4cd50bf6f0e174434a16971b2a1f659985f"
    )
    scope = {}
    exec(code, scope)
    for taken in (False, True):
        point = (*_POINT, _EPSILON if taken else -_EPSILON)
        assert scope["qiec_caller"](*map(float, point)) == float(
            _expected(3, 4, mixed=True, taken=taken).value
        )

    stan = plan.target_evidence("stan")
    assert stan.projection == "discharged"
    (stage,) = stan.stages
    assert stage.stage == "handler-discharge" and stage.companions == ()
    assert (
        stan.artifact_digest
        == sha256(transpile(parsed, target="stan")).hexdigest()
        == "76552930e5752bba52577135a1ad95ba45a8c1012c3462a696cf7fe02f2db2ad"
    )


def test_calling_abort_clause_keeps_the_old_ordinary_stage():
    text = _abort_source(3, 4, ordinary_helper=True)
    module = Compiler(parse(text)).qiec_module
    owner = _entry(module, "caller")
    discharged = discharge_module(module)
    (rewrite,) = discharged.rewrites
    assert rewrite.method == "handler-discharge" and rewrite.companions == ()
    assert _entry(discharged.module, "caller") == discharge_computation(owner, module)
    assert exact_jvp(
        discharged.module, "caller", (*_POINT, 1 + _EPSILON), _DIRECTION
    ) == (_expected(3, 4, mixed=False, taken=True))
