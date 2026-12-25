"""Exercise one genuine modal producer through its checked QIEC reflector."""

from fractions import Fraction
from itertools import product
from math import log

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.dsl import loads as load_source
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.discharge import _subterms
from quivers.qiec._proof_interpretation import lower_closed_interpretation
from quivers.qiec.checking import KernelError
from quivers.qiec import (
    BOOL,
    RANDOM_SAMPLE,
    Bind,
    Call,
    Case,
    DeductionProofs,
    Handle,
    Perform,
    SiteValue,
    QiecModule,
    RuleError,
    dumps,
    loads,
    run_deduction,
    run_program,
)
from quivers.transpile import UnsupportedConstruct, transpile

_PARSER = """\
object Atoms : {S}
object Cat : FreeResiduated(Atoms)
object Token : {verb, noun}
object Out : Real 1

define chart = parser(rules=[modal_application, modal_elimination], constructors=[slash, diamond], terminal=Token, start=S, depth=2)
"""
_SCOPE = """\
effect Cell
    read : Bool
    write : Bool -> Unit

effect Bias
    rate : Real

instance cell : Cell
instance other_cell : Cell
instance bias : Bias
instance random : Random

handler thread for Cell : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    read resumes 1 =>
        resume(current)
    write(x : Bool) resumes 1 =>
        resume() with (x)

handler measure_bias for Bias : Bool -> Bool with (p : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    rate resumes 1 =>
        resume(p)

interpret meaning [pre_fold=diamond(S, S, cell, thread, false)] : chart -> Bool
    axiom span = read_word
    rule binary_0 = combine
    rule binary_1 = combine
    rule unary_1 = pass
    rule unary_2 = pass
    rule unary_3 = pass

define read_word(token : String) : Bool !{cell, bias, random} =
    if token == "verb" then
        let p <- perform bias.rate()
        let value <- perform random.sample[Bool](site("written"), Bernoulli(probs=p))
        perform cell.write(value)
        return value
    else
        let current <- perform cell.read()
        let q = 0.25 + 0.25 * real(current)
        perform random.sample[Bool](site("interpreted"), Bernoulli(probs=q))

define combine(left : Bool, right : Bool) : Bool !{} =
    if right then
        if left then
            return false
        else
            return true
    else
        return left

define pass(x : Bool) : Bool !{} =
    return x

define scoped[i : Nat, j : Nat, cat : chart.Term](proof : chart.SpanProof(i, j, cat), p : Real) : Bool !{random} =
    handle bias with measure_bias(p) in
        handle cell with thread(true) in
            let result <- meaning[i, j, cat](proof)
            let outside <- perform cell.read()
            if outside then
                return result
            else
                return false

define answer(rows : chart.Proofs, p : Real) : Real !{random} =
    case rows motive => Real
        chart.proof_end =>
            return 0.0
        chart.proof_entry[i, j, cat](proof, weight, tail) =>
            let value <- scoped[i, j, cat](proof, p)
            if value then
                return exp(weight)
            else
                return 0.0

program judge(p : Real) : Token -> Out
    let rows = parse_proofs(chart, sentence, 4)
    let response <- answer(rows, p)
    return response

export judge
"""


def _compile(source):
    compiler = Compiler(
        parse(source), module_name="prefix-bridge", file_path="bridge.qvr"
    )
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    return compiler, module


def _binding(compiler):
    (binding,) = compiler._closed_interpretations
    return binding


def test_lexical_modal_scope_retains_the_actual_ground_producer():
    compiler, module = _compile(_PARSER + _SCOPE)
    original = loads(dumps(module))
    binding = loads(dumps(_binding(compiler)))
    binding.validate(original)
    policy = binding.interpretation
    sources = binding.presentation.constructors_by_id
    assert (sources[policy.application].name, sources[policy.elimination].name) == (
        "chart.rule_binary_1",
        "chart.rule_unary_0",
    )
    owner = next(c for c in module.computations if c.id == binding.computation)
    assert isinstance(owner.body, Case)
    branches = {branch.constructor: branch for branch in owner.body.branches}
    assert isinstance(applied := branches[policy.application].body, Bind)
    assert isinstance(applied.then, Bind)
    assert isinstance(applied.then.then, Call)
    assert applied.then.then.name == "combine"
    assert isinstance(closed := branches[policy.elimination].body, Handle)
    assert isinstance(closed.computation, Call)
    assert closed.computation.callee == owner.id
    assert (closed.instance, closed.handler) == (policy.instance, policy.handler)
    provider = next(
        h.foreign for h in module.handlers if isinstance(h.foreign, DeductionProofs)
    )
    assert provider.chart.span_order.height == 2
    assert provider.chart.span_order.unary_height == 2
    assert provider.chart.presentation.id == binding.presentation.id
    assert module_to_source(
        parse(module_to_source(parse(_PARSER + _SCOPE)))
    ) == module_to_source(parse(_PARSER + _SCOPE))
    mutated = binding.with_(interpretation=policy.with_(application=policy.elimination))
    with pytest.raises(RuleError, match="prefix scope"):
        mutated.validate(original)
    backward = next(
        identity
        for identity, rule in sources.items()
        if rule.name == "chart.rule_binary_0"
    )
    reversed_policy = binding.with_(interpretation=policy.with_(application=backward))
    with pytest.raises(RuleError, match="exact forward application"):
        reversed_policy.validate(original)


def _run(module, p, log_weight, chosen, observed, *, reverse=False):
    parameters = {
        f"chart.rule.{name}:": -float("inf")
        for name in ("binary_0", "unary_1", "unary_2", "unary_3")
    }
    parameters["chart.rule.binary_1:"] = log_weight
    sites = {"written": chosen, "interpreted": observed}
    run = run_program(
        module,
        "judge",
        data={"sentence": ("noun", "verb") if reverse else ("verb", "noun"), "p": p},
        parameters=parameters,
        sites=sites,
        distributions=TensorBackend(),
    )
    return run, tuple(
        event.detail
        for event in run.result.trace
        if event.event == "operation.requested"
    )


def _draw_addresses(module, *, reverse=False):
    lexical = next(item for item in module.computations if item.name == "read_word")
    sites = {
        term.request.arguments[0].label: str(term.request.origin.static_site)
        for term in _subterms(lexical.body)
        if isinstance(term, Perform)
        and term.request.operation == RANDOM_SAMPLE
        and isinstance(term.request.arguments[0], SiteValue)
    }
    # The query is call 2; the marked fold and its reflected recursive
    # call are 5 and 6. The two lexical folds enter 7 and 9, followed by
    # their tail read_word calls. A scoped wrapper would shift this word.
    enclosing = tuple(
        ("call", name)
        for name in ("judge#1", "answer#3", "scoped#4", "meaning#5", "meaning#6")
    )
    labels = ("interpreted", "written") if reverse else ("written", "interpreted")
    return tuple(
        (sites[label], (*enclosing, ("call", f"read_word#{ordinal}")), ())
        for label, ordinal in zip(labels, (8, 10), strict=True)
    )


def _sample_addresses(requests):
    return tuple(
        event["address"]
        for event in requests
        if event["operation"] == str(RANDOM_SAMPLE)
    )


def test_modal_reflection_orders_real_draws_and_preserves_weight_sensitivities():
    _, module = _compile(_PARSER + _SCOPE)
    module = loads(dumps(module))
    p = torch.tensor(3 / 8, dtype=torch.float64, requires_grad=True)
    log_weight = torch.tensor(log(2), dtype=torch.float64, requires_grad=True)
    cell = next(effect for effect in module.effects if effect.ref.name == "Cell")
    operations = {str(operation.id): operation.name for operation in cell.operations}

    records = []
    swapped = []
    for chosen, observed in product((False, True), repeat=2):
        for reverse, accumulator in ((False, records), (True, swapped)):
            run, requests = _run(
                module, p, log_weight, chosen, observed, reverse=reverse
            )
            q = Fraction(1, 2) if chosen and not reverse else Fraction(1, 4)
            draw = (Fraction(3, 8) if chosen else Fraction(5, 8)) * (
                q if observed else 1 - q
            )
            assert float(run.log_joint.exp().detach()) == pytest.approx(float(draw))
            assert float(run.value.detach()) == pytest.approx(2 * (chosen != observed))
            accumulator.append(run.value * run.log_joint.exp())
            expected_addresses = _draw_addresses(module, reverse=reverse)
            assert _sample_addresses(requests) == expected_addresses
            cell_word = tuple(
                operations[event["operation"]]
                for event in requests
                if event["operation"] in operations
            )
            assert cell_word == (
                ("read", "write", "read") if reverse else ("write", "read", "read")
            )
    value, wrong = (torch.stack(items).sum() for items in (records, swapped))
    assert float(value.detach()) == pytest.approx(11 / 16)
    assert float(wrong.detach()) == pytest.approx(7 / 8)
    assert tuple(
        map(float, torch.autograd.grad(value, (p, log_weight)))
    ) == pytest.approx((0.5, 11 / 16))
    assert tuple(
        map(float, torch.autograd.grad(wrong, (p, log_weight)))
    ) == pytest.approx((1.0, 7 / 8))


def test_same_old_chart_cannot_hide_ambiguous_producer_ownership():
    duplicate = _PARSER.replace(
        "modal_application,", "modal_application, modal_application,"
    )
    for text in (_PARSER, duplicate):
        _, module = _compile(text)
        run = run_deduction(module, "chart", tokens=("verb", "noun"), fuel=200000)
        assert run.weight == pytest.approx(log(4))
    with pytest.raises(QiecDiagnosticError, match="unique original schema owners"):
        _compile(duplicate + _SCOPE)
    with pytest.raises(QiecDiagnosticError, match="active named effect"):
        _compile(
            _PARSER + _SCOPE.replace("S, S, cell, thread", "S, S, other_cell, thread")
        )


@pytest.mark.parametrize(
    ("option", "message"),
    (
        (
            "effect_prefix=diamond(S, S, cell, thread, false)",
            "Cartesian interpretation options require a structural signature",
        ),
        (
            "pre_fold=diamond(S, S, cell, thread)",
            "expected pre_fold=rule",
        ),
        (
            'pre_fold=diamond(S, S, cell, thread, "false")',
            "expected pre_fold=diamond",
        ),
    ),
)
def test_modal_prefold_requires_its_exact_surface_mode(option, message):
    # Keep the actual modal parser and action definitions. Removing the
    # executable proof query lets this test pin option dispatch itself.
    prefix = _SCOPE.split("define scoped", 1)[0]
    changed = prefix.replace("pre_fold=diamond(S, S, cell, thread, false)", option)
    if option == "pre_fold=diamond(S, S, cell, thread)":
        changed = changed.replace(
            "    rule unary_1", "    rule unary_0 = pass\n    rule unary_1"
        )
    with pytest.raises(QiecDiagnosticError, match=message) as failure:
        _compile(_PARSER + changed)
    assert failure.value.code == "qiec-interpretation"
    assert failure.value.line > 0


def test_address_oracle_separates_a_value_preserving_extra_call():
    _, module = _compile(_PARSER + _SCOPE)
    extra = _SCOPE.replace(
        "    handle bias with measure_bias(p) in",
        "    let unused <- pass(true)\n    handle bias with measure_bias(p) in",
    )
    _, changed = _compile(_PARSER + extra)
    arguments = (torch.tensor(3 / 8), torch.tensor(log(2)), False, True)
    source, requests = _run(module, *arguments)
    mutant, changed_requests = _run(changed, *arguments)
    torch.testing.assert_close(source.value, mutant.value)
    torch.testing.assert_close(source.log_joint, mutant.log_joint)
    assert _sample_addresses(requests) == _draw_addresses(module)
    changed_keys = _sample_addresses(changed_requests)
    assert tuple(item[0] for item in changed_keys) == tuple(
        item[0] for item in _sample_addresses(requests)
    )
    assert changed_keys != _draw_addresses(module)


def test_closed_action_cannot_perform_an_extra_handled_request():
    start = _SCOPE.index("    if right then")
    stop = _SCOPE.index("\ndefine pass", start)
    effectful = (
        _SCOPE[:start] + "    handle cell with thread(false) in\n"
        "        perform cell.read()\n" + _SCOPE[stop:]
    )
    with pytest.raises(QiecDiagnosticError, match="pure finite actions"):
        _compile(_PARSER + effectful)


def test_detached_lowering_refuses_a_decoded_scope_with_changed_return():
    changed_handler = """\
handler bad for Cell : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return false
    read resumes 1 =>
        resume(current)
    write(x : Bool) resumes 1 =>
        resume() with (x)

"""
    source = _PARSER + _SCOPE.replace(
        "handler measure_bias", changed_handler + "handler measure_bias"
    )
    compiler, module = _compile(source)
    good = _binding(compiler)
    good.validate(module)
    bad = next(handler for handler in module.handlers if handler.name == "bad")
    changed = good.interpretation.with_(handler=bad.id)
    detached = loads(dumps(changed))
    assert detached == changed
    (judgment,) = good.presentation.judgments
    with pytest.raises(
        KernelError, match="pre_fold requires an authored lexical interpretation"
    ):
        lower_closed_interpretation(
            module,
            good.presentation,
            detached,
            name="detached",
            carriers={judgment.id: BOOL},
        )
    with pytest.raises(QiecDiagnosticError, match="identity return"):
        _compile(source.replace("cell, thread, false)", "cell, bad, false)"))


def test_normal_source_loader_reaches_the_scoped_program():
    loaded = load_source(_PARSER + _SCOPE)
    assert isinstance(loaded.qiec, QiecModule)
    output, traces = _run(
        loaded.qiec, torch.tensor(3 / 8), torch.tensor(log(2)), False, True
    )
    assert float(output.value) == pytest.approx(2.0)
    assert _sample_addresses(traces) == _draw_addresses(loaded.qiec)


def test_public_target_preserves_the_existing_native_proof_boundary():
    with pytest.raises(UnsupportedConstruct, match="deduction-outcomes") as error:
        transpile(parse(_PARSER + _SCOPE), target="pyro")
    assert "qiec:capability:deduction-outcomes:judge" in error.value.kinds


def _modal_map_source():
    parser = _PARSER.replace(
        "define chart",
        "schema mapped[X : Cat] : diamond(S/S) -> diamond(S)\ndefine chart",
    ).replace(
        "modal_application, modal_elimination]",
        "modal_application, modal_elimination, mapped]",
    )
    scope = _SCOPE.replace(
        "    rule unary_3 = pass",
        "    rule unary_3 = pass\n    rule unary_4 = invert",
    ).replace(
        "define pass(x : Bool)",
        "define invert(x : Bool) : Bool !{} =\n"
        "    if x then\n        return false\n    else\n        return true\n\n"
        "define pass(x : Bool)",
    )
    return parser + scope


_MAP_ENTRIES = """
object Proofs : chart.Proofs

program enumerate : Token -> Proofs
    let rows = parse_proofs(chart, sentence, 16)
    return rows

object Flags : Bool

program evaluate(proof : chart.SpanProof(0, 1, S), p : Real) : Token -> Flags
    let value <- scoped[0, 1, S](proof, p)
    return value
"""


def test_modal_map_is_one_ground_rule_and_one_pure_action():
    from quivers.qiec._proof_interpretation import _modal_map_rules
    from quivers.qiec.evaluator import RuntimeConstructor

    compiler, module = _compile(_modal_map_source() + _MAP_ENTRIES)
    binding = loads(dumps(_binding(compiler)))
    module = loads(dumps(module))
    binding.validate(module)
    (map_id,) = _modal_map_rules(binding.presentation, binding.interpretation.prefix)
    ids = binding.presentation.constructors_by_id
    assert ids[map_id].name == "chart.rule_unary_4"

    result = run_program(module, "enumerate", data={"sentence": ("verb",)}, sites={})
    rows = result.value
    selected = []
    while isinstance(rows, RuntimeConstructor) and rows.fields:
        proof, weight, rows = rows.fields
        assert isinstance(proof, RuntimeConstructor)
        inner = proof.fields[0]
        if isinstance(inner, RuntimeConstructor) and inner.constructor == map_id:
            selected.append((proof, weight))
    ((mapped, weight),) = selected
    assert float(weight) == 0.0

    lexical = next(item for item in module.computations if item.name == "read_word")
    (site,) = (
        str(term.request.origin.static_site)
        for term in _subterms(lexical.body)
        if isinstance(term, Perform)
        and term.request.operation == RANDOM_SAMPLE
        and isinstance(term.request.arguments[0], SiteValue)
        and term.request.arguments[0].label == "written"
    )
    expected_address = (
        site,
        tuple(
            ("call", frame)
            for frame in (
                "evaluate#1",
                "scoped#2",
                "meaning#3",
                "meaning#4",
                "read_word#6",
            )
        ),
        (),
    )
    p = torch.tensor(3 / 8, dtype=torch.float64, requires_grad=True)
    terms = []
    for choice in (False, True):
        evaluated = run_program(
            module,
            "evaluate",
            data={"proof": mapped, "p": p},
            sites={"written": choice},
            distributions=TensorBackend(),
        )
        assert bool(evaluated.value) == (not choice)
        event_mass = evaluated.log_joint.exp()
        assert event_mass.item() == pytest.approx(3 / 8 if choice else 5 / 8)
        terms.append(evaluated.value * event_mass)
        events = evaluated.result.trace
        assert _sample_addresses(
            tuple(
                event.detail for event in events if event.event == "operation.requested"
            )
        ) == (expected_address,)
        map_calls = [
            event.detail["serial"]
            for event in events
            if event.event == "call.entered" and event.detail["computation"] == "invert"
        ]
        assert map_calls == [7]
    mean = sum(terms)
    assert float(mean.detach()) == pytest.approx(5 / 8)
    assert torch.autograd.grad(mean, p)[0].item() == pytest.approx(-1)


def test_modal_map_requires_unique_ground_owner_and_actual_purity():
    source = _modal_map_source()
    with pytest.raises(
        ValueError, match="grounded modal map needs one original schema owner"
    ):
        _compile(source.replace(", mapped]", ", mapped, mapped]"))
    impure = source.replace(
        "    if x then\n        return false\n    else\n        return true\n\ndefine pass",
        "    handle other_cell with thread(false) in\n"
        "        perform other_cell.read()\n\ndefine pass",
    )
    with pytest.raises(
        ValueError, match="application or map is outside pure finite actions"
    ):
        _compile(impure)


def test_modal_map_uses_the_registered_category_inventory():
    from quivers.dsl.parser import parse
    from quivers.dsl.ast_nodes import SchemaDecl
    from quivers.stochastic.categories import (
        AtomicCategory,
        CategorySystem,
        ModalCategory,
        SlashCategory,
    )
    from quivers.stochastic.schema import PatternUnarySchema

    (decl,) = parse("schema mapped[X : Cat] : diamond(S/S) -> diamond(S)").statements
    assert isinstance(decl, SchemaDecl)
    mapper = PatternUnarySchema(decl.domain, decl.codomain, frozenset({"X"}))
    s = AtomicCategory(name="S")
    argument = ModalCategory(
        modality="◇", inner=SlashCategory(result=s, argument=s, direction="/")
    )
    expected = ModalCategory(modality="◇", inner=s)
    assert mapper.match(argument, CategorySystem([argument, expected])) == []
    registered = CategorySystem.from_generators(["S"], ["slash", "diamond"], 2)
    assert mapper.match(argument, registered) == [expected]


def test_modal_map_keeps_the_exact_unary_cycle_refusal():
    source = (
        _modal_map_source()
        .replace(
            "define chart",
            "schema undo[X : Cat] : diamond(S) -> diamond(S/S)\ndefine chart",
        )
        .replace(", mapped]", ", mapped, undo]")
    )
    with pytest.raises(ValueError, match="unary rules that cycle"):
        _compile(source)


def test_scoped_modal_map_requires_closed_payloads():
    source = _modal_map_source().replace(
        "diamond(S/S) -> diamond(S)", "diamond(X) -> diamond(S)"
    )
    with pytest.raises(
        ValueError, match="registered modal map under pre_fold needs closed"
    ):
        _compile(source)
