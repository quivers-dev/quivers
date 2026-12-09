"""A fixed corpus of relation and string-graph queries and their recorded results.

Each case evaluates one request type through its public runtime provider (or
one generated relation member through QVR) and returns a flat list of floats.
`tests/qiec/test_relation_golden.py` reproduces every case and compares it
with `relation_corpus.json`, recorded from the evaluator the cases were
written against. Run this module to record the file again:

    python -m tests.qiec.golden.relation_corpus

A result that legitimately changes is recorded again in its own commit with
the reason.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    CoreRuntimeProvider,
    FixedRelationRuntimeProvider,
    RuntimeConfiguration,
    run_named,
)
from quivers.qiec.relation_composition import (
    ComposedRelationSpec,
    FixedComposedRelationRequest,
)
from quivers.qiec.relation_path_rank import FixedRelationPathRankRuntimeProvider
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    FixedTransformedRelationRequest,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import (
    FixedRelationArcCountsRequest,
    FixedRelationCostRequest,
)

GOLDEN = Path(__file__).with_name("relation_corpus.json")
RELATIVE = 1e-9
"""Relative tolerance of a reproduced result, with an absolute floor of 1e-12."""


def _flat(value: object) -> list[float]:
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1).tolist()]
    if isinstance(value, tuple | list):
        return [item for part in value for item in _flat(part)]
    if isinstance(value, bool):
        return [float(value)]
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, str):
        return [float(ord(symbol)) for symbol in value]
    raise TypeError(f"cannot record a {type(value).__name__}")


def _channel(request, parameters) -> list[float]:
    from quivers.qiec.types import render_static
    from tests.qiec.test_relation_runtime import _module

    module = _module(render_static(request.result_type))
    provider = FixedRelationRuntimeProvider(request, parameters, handler_name="channel")
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    return _flat(run_named(module, "evaluate", (None,), runtime=runtime).value)


def _base(algebra):
    from tests.qiec.test_relation_runtime import _request

    return _request("pair_weight", algebra)


def _fixed(operation, algebra):
    def case() -> list[float]:
        base, parameters, _ = _base(algebra)
        return _channel(base.with_(operation=operation), parameters)

    return case


def _cost(algebra):
    def case() -> list[float]:
        base, parameters, _ = _base(algebra)
        request = FixedRelationCostRequest(
            relation=base.relation,
            words=base.words,
            max_states=16,
            max_work=16,
            arc_costs=(1.0, -2.0, 3.5),
            final_costs=(0.25,),
        )
        return _channel(request, parameters)

    return case


def _arc_counts(algebra):
    def case() -> list[float]:
        base, parameters, _ = _base(algebra)
        request = FixedRelationArcCountsRequest(
            relation=base.relation,
            words=base.words,
            arc_ids=(0, 1, 2, 0),
            max_states=16,
            max_work=16,
        )
        return _channel(request, parameters)

    return case


def _composed(algebra, execution):
    def case() -> list[float]:
        from tests.qiec.test_relation_composition_runtime import _operands, _values

        left, right = _operands(algebra)
        request = FixedComposedRelationRequest(
            relation=ComposedRelationSpec(left=left, right=right),
            words=((0,), (0,)),
            max_states=32,
            max_work=64,
            execution=execution,
        )
        return _channel(request, _values(algebra))

    return case


def _unary(operation, algebra, positions=(), words=((0,), (0,))):
    def case() -> list[float]:
        base, parameters, _ = _base(algebra)
        spec = UnaryRelationTransformSpec(
            source=base.relation, operation=operation, positions=positions
        )
        request = FixedTransformedRelationRequest(
            relation=spec, words=words, max_states=32, max_work=64
        )
        return _channel(request, parameters)

    return case


def _binary(operation, words, algebra):
    def case() -> list[float]:
        from tests.qiec.test_relation_binary_transforms import _operands

        base, parameters, _ = _base(algebra)
        left, right, options = _operands(operation, base)
        spec = BinaryRelationTransformSpec(
            left=left, right=right, operation=operation, **options
        )
        request = FixedTransformedRelationRequest(
            relation=spec, words=words, max_states=64, max_work=256
        )
        return _channel(request, parameters)

    return case


_CASCADE_SOURCE = """
object Sigma : {a, b}

relation edit [algebra=ALGEBRA, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=sub]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]

relation back = invert(edit)
relation chain = compose(back, edit)
"""


def _cascade(algebra):
    def case() -> list[float]:
        source = _CASCADE_SOURCE.replace(
            "ALGEBRA", "logprob" if algebra is LOG_PROB else "markov"
        )
        compiler = Compiler(parse(source), module_name="golden_cascade")
        spec = compiler.transformed_relation_specs["chain"]
        values = {
            "one": 1.0,
            "copy": 0.6,
            "sub": 0.2,
            "del": 0.1,
            "ins": 0.05,
            "stop": 0.8,
        }
        primitive = compiler.relation_specs["edit"]
        parameters = {
            owner: nn.Parameter(
                torch.tensor(values[name], dtype=torch.float64).log()
                if algebra is LOG_PROB
                else torch.tensor(values[name], dtype=torch.float64)
            )
            for name, owner in zip(
                primitive.weight_names, primitive.weight_parameters, strict=True
            )
        }
        request = FixedTransformedRelationRequest(
            relation=spec,
            words=((0, 1), (1, 0)),
            max_states=256,
            max_work=4096,
            max_closure_size=16,
        )
        return _channel(request, parameters)

    return case


def _marginal_map() -> list[float]:
    from tests.qiec.test_relation_marginal_map import _query

    request, parameters, (a_id, b_id, _) = _query()
    with torch.no_grad():
        parameters[a_id].fill_(0.375)
        parameters[b_id].fill_(0.5)
    return _channel(request, parameters)


def _feature_moments(algebra):
    def case() -> list[float]:
        from tests.qiec.test_relation_feature_moments import (
            _module,
            _parameters,
            _request,
        )

        request, owners = _request(algebra)
        provider = FixedRelationRuntimeProvider(
            request, _parameters(algebra, owners)[1], handler_name=request.handler_name
        )
        runtime = RuntimeConfiguration(
            selections=(), providers=(CoreRuntimeProvider(), provider)
        )
        return _flat(run_named(_module(request), "evaluate", runtime=runtime).value)

    return case


def _backoff(algebra, word):
    def case() -> list[float]:
        from tests.qiec.test_relation_backoff import _fixture, _native, _run

        source, request, parameters = _fixture(algebra, word)
        provider = FixedRelationRuntimeProvider(
            request, parameters, handler_name=request.handler_name
        )
        return _flat(_run(_native(source, request), provider))

    return case


def _ranked(algebra):
    def case() -> list[float]:
        from tests.qiec.test_ranked_ot_relation import _fixture, _native, _run

        source, request, parameters = _fixture(algebra)
        provider = FixedRelationRuntimeProvider(
            request, parameters, handler_name=request.handler_name
        )
        return _flat(_run(_native(source, request), provider))

    return case


def _path_rank(log_domain):
    def case() -> list[float]:
        from tests.qiec.test_relation_path_rank import _fixture, _module, _run

        source, request, parameters, _, _ = _fixture(log_domain)
        provider = FixedRelationPathRankRuntimeProvider(request, parameters)
        return _flat(_run(_module(source, request, log_domain), provider).value)

    return case


def _path_law(algebra):
    def case() -> list[float]:
        from tests.qiec.test_relation_path_law import (
            _module,
            _runtime,
            _sample_request,
        )

        request, parameters, _ = _sample_request(algebra)
        law = request.bind(parameters, generator=torch.Generator().manual_seed(471))
        module = _module()
        mass = run_named(module, "mass", (law,)).value
        density = run_named(module, "density", (law, (0, 2, (0, 2, -1, -1)))).value
        torch.manual_seed(5)
        drawn = run_named(module, "drawn", (law,), runtime=_runtime()).value
        return _flat((mass, density, drawn))

    return case


def _capped_path_law(algebra):
    def case() -> list[float]:
        from tests.qiec.test_capped_cyclic_path_law import (
            _density,
            _module,
            _request,
            _trace,
        )

        request, parameters = _request(algebra)
        law = request.bind(parameters, generator=torch.Generator().manual_seed(3))
        module = _module(1)
        return _flat(
            (
                run_named(module, "mass", (law,)).value,
                _density(module, law, _trace()),
                _density(module, law, _trace((0,))),
            )
        )

    return case


def _tree_graph() -> list[float]:
    from quivers.qiec import (
        ParameterId,
        TreeStringGraphRequest,
        TreeStringGraphRuntimeProvider,
    )

    path = Path("docs/examples/qiec/typed-score-bindings.qvr")
    compiler = Compiler(parse(path.read_text()), module_name="typed_scores")
    module = compiler.qiec_module
    assert module is not None
    parameters = {
        ParameterId.derive("typed_scores", "relation_weights", name): torch.tensor(
            value, dtype=torch.float64
        )
        for name, value in {"one": 1.0, "same": 0.5, "different": 0.25}.items()
    }
    results = []
    for variable in ("source", "observed"):
        tree = TreeStringGraphRequest(
            graph=compiler.string_graph_specs["chain"],
            variable=variable,
            max_states=60,
            max_work=180,
        )
        runtime = RuntimeConfiguration(
            selections=(),
            providers=(
                CoreRuntimeProvider(),
                TreeStringGraphRuntimeProvider.for_score("evidence", tree, parameters),
            ),
        )
        results.extend(_flat(run_named(module, "evidence", runtime=runtime).value))
    return results


def _pruned_graph() -> list[float]:
    from quivers.qiec import QiecModule, dumps, loads
    from quivers.qiec.pruned_string_graph_runtime import (
        PrunedStringGraphRequest,
        PrunedStringGraphRuntimeProvider,
    )
    from quivers.qiec.relations import RelationWeightComplement
    from quivers.qiec.string_solvers import PrunedStringBPConfig
    from tests.qiec.test_pruned_string_graph_runtime import (
        _CYCLIC_SOURCE,
        _WORDS,
        _compile,
        _owner,
    )

    compiler, _ = _compile(_CYCLIC_SOURCE)
    graph = compiler.string_graph_specs["cycle"]
    config = PrunedStringBPConfig(
        supports=tuple((name, _WORDS) for name in ("x", "y", "z")),
        beam=2,
        max_sweeps=2,
        max_entries=70,
        max_states=400,
        max_work=500,
        damping=1 / 3,
        tolerance=None,
    )
    request = PrunedStringGraphRequest(graph=graph, config=config, variable="x")
    report = (
        "(String * String * Int * Real * Bool * LogWeight[Fin 3] * Bool"
        " * LogWeight[Fin 6, Fin 3])"
    )
    name = request.handler_name
    native = (
        _CYCLIC_SOURCE
        + f"""
instance beliefs : Compute[Unit, {report}]
handler {name} for Compute[Unit, {report}] : {report} -> {report} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define pruned_belief : {report} !{{}} =
    handle beliefs with {name} in
        let result <- perform beliefs.apply(unit)
        return result
"""
    )
    _, compiled = _compile(native)
    module = loads(dumps(compiled))
    assert isinstance(module, QiecModule)
    constants = (0.25, 0.5, 0.75, 0.125, 0.25, 0.125, 0.0625)
    p = nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
    parameters: dict = {
        _owner(f"w{i}"): p.new_tensor(value) for i, value in enumerate(constants, 2)
    }
    parameters.update(
        {
            _owner("w0"): p,
            _owner("w1"): RelationWeightComplement(owner=_owner("w0")),
            _owner("one"): p.new_ones(()),
        }
    )
    provider = PrunedStringGraphRuntimeProvider(request, parameters)
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    return _flat(run_named(module, "pruned_belief", runtime=runtime).value)


def _cyclic_feature_moments(log_weights):
    def case() -> list[float]:
        from quivers.qiec import FixedCyclicRelationFeatureMomentRequest, run_program
        from tests.qiec.test_cyclic_relation_feature_moments import _bind, _module

        base, _, _, weights = _bind(log_weights)
        request = FixedCyclicRelationFeatureMomentRequest(
            request=base, max_closure_size=3
        )
        provider = FixedRelationRuntimeProvider(
            request, weights, handler_name=request.handler_name
        )
        return _flat(
            run_program(
                _module(request), "features", data={}, sites={}, providers=(provider,)
            ).value
        )

    return case


def _composed_feature_moments(length, algebra):
    def case() -> list[float]:
        from quivers.qiec import run_program
        from tests.qiec.test_composed_relation_feature_moments import _fixture
        from tests.qiec.test_relation_feature_moments import _module

        request, weights = _fixture(length, algebra)
        provider = FixedRelationRuntimeProvider(
            request, weights, handler_name=request.handler_name
        )
        return _flat(
            run_program(
                _module(request, extent=6),
                "features",
                data={},
                sites={},
                providers=(provider,),
            ).value
        )

    return case


def _cyclic_path_law(algebra):
    def case() -> list[float]:
        from tests.qiec.test_cyclic_relation_path_law import _fixture, _score
        from tests.qiec.test_relation_path_law import _module

        request, parameters = _fixture(algebra)
        law = request.bind(parameters, generator=torch.Generator().manual_seed(11))
        module = _module()
        capacity = request.request.trace_capacity
        return _flat(
            [
                _score(module, law, arcs, capacity)
                for arcs in ((), (0,), (1,), (0, 1, 0), (1, 1, 1, 1))
            ]
        )

    return case


def _minimized() -> list[float]:
    from quivers.qiec import FixedMinimizedRelationRequest
    from tests.qiec.test_minimized_relation_runtime import _fixture, _run

    module, observation, parameters = _fixture()
    request = FixedMinimizedRelationRequest(
        observation=observation, max_minimization_states=3, max_minimization_work=32
    )
    return _flat(
        _run(
            module,
            "observe",
            FixedRelationRuntimeProvider.for_score("observe", request, parameters),
        )
    )


def _certificate(kind):
    def case() -> list[float]:
        from quivers.qiec import (
            FixedCyclicLogProbPathCertificateRuntimeProvider,
            FixedLogProbPathCertificateRuntimeProvider,
            FixedMarkovPathCertificateRuntimeProvider,
        )

        if kind == "markov":
            from tests.qiec import test_markov_path_certificate as fixture

            provider_type = FixedMarkovPathCertificateRuntimeProvider
            request, parameters, _ = fixture._fixture()
            module = fixture._module(request)
        elif kind == "logprob":
            from tests.qiec import test_logprob_path_certificate as fixture

            provider_type = FixedLogProbPathCertificateRuntimeProvider
            request, parameters, _ = fixture._fixture()
            module = fixture._module(request)
        else:
            from tests.qiec import test_cyclic_logprob_path_certificate as fixture

            provider_type = FixedCyclicLogProbPathCertificateRuntimeProvider
            request, parameters, _ = fixture._fixture()
            module = fixture._module(request, fixture._SOURCE)
        provider = provider_type(request, parameters)
        return _flat(fixture._run(module, provider).value)

    return case


def _centered(mode):
    def case() -> list[float]:
        from quivers.qiec import CenteredStringLogProbRuntimeProvider
        from tests.qiec.test_centered_string_runtime import _fixture, _native, _run

        request, parameters, _ = _fixture(mode)
        provider = CenteredStringLogProbRuntimeProvider(request, parameters)
        return _flat(_run(_native(request), provider).value)

    return case


def _centered_certificate() -> list[float]:
    from quivers.qiec import CenteredStringLogProbCertificateRuntimeProvider
    from tests.qiec.test_centered_string_certificate import _fixture, _module, _run

    request, parameters, _ = _fixture(tolerance=(1, 25_000_000_000_000_000))
    provider = CenteredStringLogProbCertificateRuntimeProvider(request, parameters)
    return _flat(_run(_module(request), provider))


def _contextual_edit() -> list[float]:
    from quivers.qiec import ContextualEditRuntimeProvider
    from tests.qiec.test_contextual_edit_runtime import (
        _CHANNEL,
        _native,
        _request,
        _run,
    )
    from tests.test_contextual_edit import _BatchedInputContext, _channel

    torch.manual_seed(0)
    request = _request()
    provider = ContextualEditRuntimeProvider(
        request, {_CHANNEL: _channel(_BatchedInputContext())}
    )
    return _flat(_run(_native(request, scored_prefix=4), provider).value)


def _certified_pruned() -> list[float]:
    from quivers.qiec import CertifiedPrunedStringGraphRuntimeProvider
    from tests.qiec.test_pruned_belief_certificate import _fixture, _module, _run

    request, parameters, _ = _fixture()
    provider = CertifiedPrunedStringGraphRuntimeProvider(request, parameters)
    return _flat(_run(_module(request), provider, request))


def _regular_ep() -> list[float]:
    from quivers.qiec import RegularStringEPRuntimeProvider
    from tests.qiec.test_regular_ep_runtime import _fixture, _run

    _, module, request, parameters, _ = _fixture()
    return _flat(
        _run(module, RegularStringEPRuntimeProvider(request, parameters)).value
    )


def _finite_ep() -> list[float]:
    from quivers.qiec import FiniteStringEPRuntimeProvider
    from tests.qiec.test_finite_ep_runtime import _fixture, _module, _run

    request, parameters, _ = _fixture()
    provider = FiniteStringEPRuntimeProvider(request, parameters)
    return _flat(_run(_module(request), provider).value)


def _alignment_map() -> list[float]:
    from quivers.qiec import JointAlignmentMapRuntimeProvider
    from tests.qiec.test_alignment_map_runtime import _fixture, _module, _run

    request, parameters = _fixture()
    provider = JointAlignmentMapRuntimeProvider(request, parameters)
    return _flat(_run(_module(request), provider).value)


def _conditioned(operation, algebra):
    def case() -> list[float]:
        from quivers.qiec import ConditionedRelationRuntimeProvider
        from tests.qiec.test_conditioned_relation import _checked_module, _spelling

        query, edits, _ = _spelling(algebra)
        provider = ConditionedRelationRuntimeProvider(
            query,
            handler_name="spelling",
            operation=operation,
            edits=edits if operation == "expected_edit_count" else None,
        )
        scalar = "Real" if algebra is MARKOV else "LogWeight"
        output = {
            "path_sum": scalar,
            "conditional_log_prob": "LogWeight",
            "expected_edit_count": "Real",
        }[operation]
        expression = "sigmoid(weights)" if algebra is MARKOV else "weights"
        module = _checked_module(f"{scalar}[Fin 4]", output, expression)
        runtime = RuntimeConfiguration(
            selections=(), providers=(CoreRuntimeProvider(), provider)
        )
        logits = torch.tensor([0.1, -1.2, -2.0, 1.7], dtype=torch.float64)
        weights = logits if algebra is MARKOV else logits.sigmoid().log()
        return _flat(run_named(module, "evaluate", (weights,), runtime=runtime).value)

    return case


def _auto_intersection() -> list[float]:
    from quivers.qiec import QiecModule, dumps, loads
    from tests.qiec.test_relation_auto_intersection import (
        _MODULE,
        _NATIVE,
        _SOURCE,
        _cascade,
        _fixture,
    )

    primitive, parameters, ids = _fixture()
    request = FixedTransformedRelationRequest(
        relation=_cascade(primitive), words=((1,) * 4,), max_states=400, max_work=4000
    )
    module = loads(
        dumps(Compiler(parse(_SOURCE + _NATIVE), module_name=_MODULE).qiec_module)
    )
    assert isinstance(module, QiecModule)
    provider = FixedRelationRuntimeProvider(
        request, parameters, handler_name="observed_weight"
    )
    results = []
    for value in (0.125, 0.25):
        with torch.no_grad():
            parameters[ids["p"]].fill_(value)
        results.extend(
            _flat(
                run_named(
                    module, "score", runtime=RuntimeConfiguration(providers=(provider,))
                ).value
            )
        )
    return results


def _member(algebra, name, member, observed):
    def case() -> list[float]:
        from tests.qiec.test_text_relation_queries import _run

        return _flat(_run(algebra, name, member, observed))

    return case


_STUDY = Path(__file__).with_name("study_channel") / "chan.qvr"


def _study_channel() -> list[float]:
    """A schema-declared edit transducer joined with a table-backed preference."""
    from quivers.dsl.modules import interpret_file
    from quivers.qiec.entries import invoke_entry

    flat = interpret_file(str(_STUDY), roots=(_STUDY.parent,))
    module = Compiler(
        flat.module, module_name="chan", file_path=str(_STUDY)
    ).qiec_module
    assert module is not None
    results: list[float] = []
    for entry, arguments in (
        ("total", ("bá#ki",)),
        ("normalizer", ("bá#ki",)),
        ("mass", ("ba#ki",)),
        ("tone_errors", ("bá#ki", "ba#ki")),
        ("adjusted", ("bá#ki", "ba#ki")),
    ):
        results.extend(_flat(invoke_entry(module, entry, arguments).value))
    return results


CASES: dict[str, Callable[[], list[float]]] = {}
for _algebra, _tag in ((MARKOV, "markov"), (LOG_PROB, "logprob")):
    for _operation in (
        "pair_weight",
        "conditional_log_prob",
        "path_entropy",
        "best_path_weight",
    ):
        CASES[f"fixed/{_operation}/{_tag}"] = _fixed(_operation, _algebra)
    CASES[f"cost/{_tag}"] = _cost(_algebra)
    CASES[f"arc_counts/{_tag}"] = _arc_counts(_algebra)
    for _execution in ("lazy", "materialized"):
        CASES[f"composed/{_execution}/{_tag}"] = _composed(_algebra, _execution)
    CASES[f"unary/invert/{_tag}"] = _unary("invert", _algebra)
    CASES[f"unary/trim/{_tag}"] = _unary("trim", _algebra)
    CASES[f"unary/project/{_tag}"] = _unary("project", _algebra, (1,), ((0,),))
    for _operation, _words in (
        ("union", ((0,), (0,))),
        ("concatenate", ((0, 0), (0, 0))),
        ("intersect", ((0,),)),
        ("join", ((0,), (0,), (0,))),
    ):
        CASES[f"binary/{_operation}/{_tag}"] = _binary(_operation, _words, _algebra)
    CASES[f"cascade/{_tag}"] = _cascade(_algebra)
    CASES[f"feature_moments/{_tag}"] = _feature_moments(_algebra)
    CASES[f"path_law/{_tag}"] = _path_law(_algebra)
    CASES[f"capped_path_law/{_tag}"] = _capped_path_law(_algebra)
for _tag in ("markov", "logprob"):
    CASES[f"backoff/{_tag}/short"] = _backoff(_tag, (0,))
    CASES[f"backoff/{_tag}/long"] = _backoff(_tag, (1, 1, 2))
    CASES[f"ranked_ot/{_tag}"] = _ranked(_tag)
    for _name, _member_name, _observed in (
        ("edit", "weight", ("ab", "ab")),
        ("edit", "log_prob", ("ab", "b")),
        ("edit", "counts", ("ab", None)),
        ("edit", "arc_counts", ("ab", None)),
        ("step", "arc_counts", (None, "a")),
        ("edit", "entropy", ("ab", None)),
        ("edit", "best", ("ab", None)),
        ("twice", "log_prob", ("b", "ab")),
        ("star", "counts", ("ab", "a")),
        ("linked", "weight", ("a", None, "ab")),
        ("both", "entropy", (None,)),
    ):
        CASES[f"members/{_name}.{_member_name}/{_tag}"] = _member(
            _tag, _name, _member_name, _observed
        )
CASES["path_rank/markov"] = _path_rank(False)
CASES["path_rank/logprob"] = _path_rank(True)
CASES["marginal_map"] = _marginal_map
CASES["tree_string_graph"] = _tree_graph
CASES["pruned_string_graph"] = _pruned_graph
for _log_weights, _tag in ((False, "markov"), (True, "logprob")):
    CASES[f"cyclic_feature_moments/{_tag}"] = _cyclic_feature_moments(_log_weights)
for _length, _algebra, _tag in ((0, MARKOV, "markov"), (5, LOG_PROB, "logprob")):
    CASES[f"composed_feature_moments/{_tag}"] = _composed_feature_moments(
        _length, _algebra
    )
for _algebra, _tag in ((MARKOV, "markov"), (LOG_PROB, "logprob")):
    CASES[f"cyclic_path_law/{_tag}"] = _cyclic_path_law(_algebra)
    for _operation in ("path_sum", "conditional_log_prob", "expected_edit_count"):
        CASES[f"conditioned/{_operation}/{_tag}"] = _conditioned(_operation, _algebra)
CASES["minimized"] = _minimized
for _kind in ("markov", "logprob", "cyclic_logprob"):
    CASES[f"path_certificate/{_kind}"] = _certificate(_kind)
for _mode in ("conditional", "tree"):
    CASES[f"centered/{_mode}"] = _centered(_mode)
CASES["centered_certificate"] = _centered_certificate
CASES["contextual_edit"] = _contextual_edit
CASES["certified_pruned_string_graph"] = _certified_pruned
CASES["regular_ep"] = _regular_ep
CASES["finite_ep"] = _finite_ep
CASES["alignment_map"] = _alignment_map
CASES["auto_intersection"] = _auto_intersection
CASES["study_channel"] = _study_channel


def record() -> dict[str, list[float]]:
    """Evaluate every case of the corpus.

    Returns
    -------
    dict
        The flat result of each case, by name.
    """
    return {name: case() for name, case in CASES.items()}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(record(), indent=1, sort_keys=True) + "\n")
