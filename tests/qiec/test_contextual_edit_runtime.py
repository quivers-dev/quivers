"""Run the original packed contextual model from authored QVR likelihood code."""

from itertools import product

import didactic.api as dx
import pytest
import torch
from torch import nn

from tests.qiec._encoding_digest import encoding_digest
from quivers.core.relations import RelationLimitError
from quivers.dsl import Compiler, module_to_source, parse
from quivers.qiec import (
    AttachmentId,
    ContextualEditRuntimeProvider,
    CoreRuntimeProvider,
    ExecutionFailure,
    FixedContextualEditRequest,
    FixedGlobalContextualEditRequest,
    QiecModule,
    RuntimeConfiguration,
    discharge_module,
    dumps,
    loads,
    run_named,
    run_program,
)
from quivers.qiec.numbers import NumberDomain
from quivers.transpile import project_for_target
from tests.test_contextual_edit import (
    _BatchedInputContext,
    _StopAfterInsertion,
    _channel,
    _enumerate_all,
)

_MODULE = "checked_contextual_edit_test"
_CHANNEL = AttachmentId.derive(_MODULE, "conditional_edit", "scorer")


def _request(**changes):
    options = dict(
        channel=_CHANNEL,
        input_alphabet=("inputs", 3),
        output_alphabet=("outputs", 2),
        inputs=((0, 1), (), (0, 2), (1,), (1,)),
        outputs=((1,), (1,), (1,), (0, 1), (0, 1, 0, 1)),
        max_insertions=1,
        max_states=300,
        max_work=1000,
    )
    return FixedContextualEditRequest(**(options | changes))


def _native(request, *, width=None, scored_prefix=0):
    observation = (
        request.observation
        if isinstance(request, FixedGlobalContextualEditRequest)
        else request
    )
    width = len(observation.inputs) if width is None else width
    result = f"LogWeight[Fin {width}]"
    handler = request.handler_name
    source = f"""instance batch : Compute[Unit, {result}]
handler {handler} for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define observe : {result} !{{}} =
    handle batch with {handler} in
        let value <- perform batch.apply(unit)
        return value
"""
    if scored_prefix:
        source += f"""
object Trial : FinSet 1
object Result : Real 1

program scored : Trial -> Result
    let values <- observe()
    let terms = map({list(range(scored_prefix))}, i -> weight_value(values[i]))
    score risk = sum(terms)
    return risk

export scored
"""
    compiler = Compiler(parse(module_to_source(parse(source))), module_name=_MODULE)
    compiler.compile()
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    return module


def _run(module, provider):
    return run_named(
        module,
        "observe",
        runtime=RuntimeConfiguration(
            selections=(), providers=(CoreRuntimeProvider(), provider)
        ),
    )


def test_packed_native_score_and_gradients_match_complete_paths_after_update():
    scorer = _BatchedInputContext()
    request = _request()
    wire = dumps(request)
    assert isinstance(request := loads(wire), FixedContextualEditRequest)
    assert dumps(request) == wire
    channel = _channel(scorer)
    provider = ContextualEditRuntimeProvider(request, {_CHANNEL: channel})
    module = _native(request, scored_prefix=4)
    assert scorer.calls == 0
    original = tuple(scorer.parameters())
    assert all(a is b for a, b in zip(original, channel.parameters(), strict=True))
    optimizer = torch.optim.SGD(original, lr=0.2)
    previous = None
    for epoch in range(2):
        result = _run(module, provider)
        assert result.result_type == request.result_type
        actual = result.value
        assert isinstance(actual, torch.Tensor)
        assert scorer.calls == 3 * epoch + 1
        assert actual.shape == (5,)
        assert actual[-1].item() == -torch.inf
        assert actual[0].item() != actual[2].item()
        scored = run_program(
            module,
            "scored",
            data={},
            sites={},
            providers=(provider,),
            numbers=NumberDomain.of(original[0]),
        )
        assert scorer.calls == 3 * epoch + 2
        torch.testing.assert_close(scored.value, actual[:-1].sum())
        torch.testing.assert_close(scored.log_joint, scored.value)
        logits = scorer(request.inputs)
        references = [
            _enumerate_all(logits, source, i, 2, 1)
            for i, source in enumerate(request.inputs)
        ]
        assert request.outputs[-1] not in references[-1]
        expected = torch.stack(
            [
                row[target].log()
                for row, target in zip(
                    references[:-1], request.outputs[:-1], strict=True
                )
            ]
        )
        torch.testing.assert_close(actual[:-1], expected, atol=3e-14, rtol=3e-14)
        for gradient in torch.autograd.grad(actual[-1], original, retain_graph=True):
            assert torch.count_nonzero(gradient).item() == 0
        expected_gradients = torch.autograd.grad(-expected.sum(), original)
        optimizer.zero_grad()
        (-scored.log_joint).backward()
        for param, gradient in zip(original, expected_gradients, strict=True):
            torch.testing.assert_close(param.grad, gradient, atol=3e-14, rtol=3e-14)
        if previous is not None:
            assert not torch.equal(actual, previous)
        previous = actual.detach()
        optimizer.step()

    discharged = discharge_module(module)
    for target in ("stan", "bugs", "jags"):
        assert any(
            item.computation == "observe" and request.handler_name in item.reason
            for item in project_for_target(module, discharged, target).obstacles
        )


def test_exact_owner_batch_type_and_resource_refusals_before_model_call():
    scorer = _BatchedInputContext()
    channel = _channel(scorer)
    request = _request()
    with pytest.raises(ValueError, match="missing original contextual edit"):
        ContextualEditRuntimeProvider(request, {})
    changed_alphabet = request.with_(input_alphabet=("same_size_other_tape", 3))
    with pytest.raises(ValueError, match="different nominal tapes"):
        ContextualEditRuntimeProvider(changed_alphabet, {_CHANNEL: channel})
    with pytest.raises(ValueError, match="insertion bound"):
        ContextualEditRuntimeProvider(
            request.with_(max_insertions=0), {_CHANNEL: channel}
        )
    with pytest.raises(RelationLimitError, match="action cells"):
        ContextualEditRuntimeProvider(request.with_(max_work=0), {_CHANNEL: channel})
    with pytest.raises(RelationLimitError, match="max_states"):
        ContextualEditRuntimeProvider(request.with_(max_states=1), {_CHANNEL: channel})
    with pytest.raises(dx.ValidationError, match="paired observations"):
        request.with_(outputs=request.outputs[:-1])
    provider = ContextualEditRuntimeProvider(request, {_CHANNEL: channel})
    assert request.with_(max_work=1002).handler_name == request.handler_name
    with pytest.raises(ExecutionFailure, match="incompatible fixed relation handler"):
        _run(_native(request, width=4), provider)

    other = AttachmentId.derive(_MODULE, "other_model", "scorer")
    substitute = request.with_(channel=other)
    assert substitute.result_type == request.result_type
    assert substitute.handler_name != request.handler_name
    wrong = ContextualEditRuntimeProvider(substitute, {other: channel})
    with pytest.raises(ExecutionFailure, match="unknown fixed relation handler"):
        _run(_native(request), wrong)
    assert scorer.calls == 0


def test_native_log_shape_and_extreme_finite_weight():
    request = _request(
        inputs=((0,),),
        outputs=((0,),),
        output_alphabet=("outputs", 1),
        max_insertions=0,
    )
    scorer = _BatchedInputContext(insertion_bound=0, alphabet_size=1)
    with torch.no_grad():
        scorer.bias.copy_(scorer.bias.new_tensor((0, 0, 0, -1000)))
        scorer.context.zero_()
    channel = _channel(scorer, bound=0, output_size=1)
    module = _native(request)
    result = _run(
        module, ContextualEditRuntimeProvider(request, {_CHANNEL: channel})
    ).value
    assert isinstance(result, torch.Tensor)
    assert result.tolist() == [-1000.0]
    assert torch.autograd.grad(result.sum(), scorer.bias)[0].tolist() == [
        -1.0,
        0.0,
        0.0,
        1.0,
    ]
    wrong_shape = _channel(nn.Identity(), bound=0, output_size=1)
    with pytest.raises(ExecutionFailure, match="floating tensor of shape"):
        _run(module, ContextualEditRuntimeProvider(request, {_CHANNEL: wrong_shape}))


def test_checked_global_neural_scores_and_refits_match_complete_raw_paths():
    words = ((0, 1), (0, 2), ())
    batches = [
        tuple(
            word for n in range(2 * len(x) + 2) for word in product(range(2), repeat=n)
        )
        for x in words
    ]
    pairs = tuple(
        (x, y) for x, batch in zip(words, batches, strict=True) for y in batch
    )
    pairs = (*pairs, (words[0], (0,) * 6))
    observation = _request(
        inputs=tuple(x for x, _ in pairs),
        outputs=tuple(y for _, y in pairs),
        max_states=4_000,
        max_work=16_000,
    )
    request = FixedGlobalContextualEditRequest(observation=observation)
    wire = dumps(request)
    request = loads(wire)
    assert (
        isinstance(request, FixedGlobalContextualEditRequest) and dumps(request) == wire
    )
    scorer = _BatchedInputContext()
    channel = _channel(scorer)
    provider = ContextualEditRuntimeProvider(request, {_CHANNEL: channel})
    compiled = _native(request)
    owners = tuple(scorer.parameters())
    assert all(a is b for a, b in zip(channel.parameters(), owners, strict=True))
    chosen = tuple(pairs.index((x, (1,))) for x in words[:2])
    first = {word: observation.inputs.index(word) for word in words}
    optimizer = torch.optim.SGD(owners, lr=0.15)
    previous = None
    for epoch in range(2):
        report = _run(compiled, provider)
        assert report.result_type == request.result_type
        assert scorer.calls == 2 * epoch + 1
        got = report.value
        assert isinstance(got, torch.Tensor) and got.shape == (130,)
        assert got[-1].item() == -torch.inf
        logits = scorer(observation.inputs)
        expected = {
            x: _enumerate_all(logits, x, first[x], 2, 1, local=False) for x in words
        }
        oracle = torch.stack([expected[x][y] for x, y in pairs[:-1]])
        torch.testing.assert_close(got[:-1].exp(), oracle, rtol=3e-14, atol=3e-14)
        for x in words:
            indices = [i for i, (source, _) in enumerate(pairs[:-1]) if source == x]
            total = got[indices].exp().sum()
            torch.testing.assert_close(total, total.new_ones(()), rtol=0, atol=4e-15)
            for gradient in torch.autograd.grad(total, owners, retain_graph=True):
                torch.testing.assert_close(
                    gradient, torch.zeros_like(gradient), rtol=0, atol=4e-14
                )
        for gradient in torch.autograd.grad(got[-1], owners, retain_graph=True):
            assert torch.count_nonzero(gradient).item() == 0
        assert got[chosen[0]].item() != got[chosen[1]].item()
        wanted = torch.autograd.grad(-oracle[list(chosen)].log().sum(), owners)
        optimizer.zero_grad()
        (-got[list(chosen)].sum()).backward()
        for owner, reference in zip(owners, wanted, strict=True):
            torch.testing.assert_close(owner.grad, reference, rtol=3e-14, atol=3e-14)
        if previous is not None:
            assert not torch.equal(got, previous)
        previous = got.detach()
        optimizer.step()


def test_checked_global_uses_distinct_identity_and_exact_combined_limits():
    legacy = _request()
    assert encoding_digest(legacy) == (
        "cab35f0f12daea159b99620b78b12ea8930ee96859ea5ff550d1bb1c39777593"
    )
    assert legacy.handler_name == (
        "__contextual_edit_likelihood_"
        "2d3534ae6e02a96d1962141d3c3170f559795b5bde34ddfc1e3d553a636048ff"
    )
    observed = _request(
        inputs=((), ()),
        outputs=((), (0,)),
        output_alphabet=("outputs", 1),
        max_states=7,
        max_work=33,
    )
    request = FixedGlobalContextualEditRequest(observation=observed)
    scorer = _StopAfterInsertion(offset=1e300)
    channel = _channel(scorer, bound=1, output_size=1)
    channels = {_CHANNEL: channel}
    assert request.result_type == observed.result_type
    assert request.handler_name != observed.handler_name
    for cap, message in (
        ({"max_work": 31}, "suffix action cells"),
        ({"max_work": 32}, "observations"),
        ({"max_states": 3}, "suffix chart"),
        ({"max_states": 6}, "exceeds max_states"),
    ):
        limited = request.with_(observation=observed.with_(**cap))
        assert limited.handler_name == request.handler_name
        with pytest.raises(RelationLimitError, match=message):
            ContextualEditRuntimeProvider(limited, channels)
    with pytest.raises(ValueError, match="nominal tapes"):
        ContextualEditRuntimeProvider(
            request.with_(observation=observed.with_(output_alphabet=("Other", 1))),
            channels,
        )
    assert scorer.calls == 0

    compiled = _native(request)
    provider = ContextualEditRuntimeProvider(request, channels)
    reversed_request = request.with_(observation=observed.with_(outputs=((0,), ())))
    for stale in (observed, reversed_request):
        assert stale.result_type == request.result_type
        with pytest.raises(ExecutionFailure, match="unknown fixed relation handler"):
            _run(compiled, ContextualEditRuntimeProvider(stale, channels))
    with pytest.raises(ExecutionFailure, match="incompatible fixed relation handler"):
        _run(_native(request, width=1), provider)
    assert scorer.calls == 0

    report = _run(compiled, provider).value
    assert isinstance(report, torch.Tensor)
    torch.testing.assert_close(
        report.exp(), report.new_tensor((0.25, 0.75)), rtol=0, atol=1e-15
    )
    assert torch.autograd.grad(report[1].exp(), scorer.stop)[0].item() == pytest.approx(
        3 / 16
    )
    with pytest.raises(ExecutionFailure, match="binary64 logits"):
        _run(
            compiled,
            ContextualEditRuntimeProvider(
                request,
                {
                    _CHANNEL: _channel(
                        _StopAfterInsertion(dtype=torch.float32), output_size=1
                    )
                },
            ),
        )
    discharged = discharge_module(compiled)
    for target in ("stan", "bugs", "jags"):
        assert any(
            item.computation == "observe" and request.handler_name in item.reason
            for item in project_for_target(compiled, discharged, target).obstacles
        )
