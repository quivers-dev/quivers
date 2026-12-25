"""Static address evidence for ordinary checked ranked weighted source."""

from dataclasses import replace

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    FiniteAlgebra,
    FiniteLawUnsupported,
    FiniteSourceFactor,
    Handle,
    If,
    Perform,
    RankedWeightedAddressEvidence,
    Resume,
    dumps,
    eliminate_finite_source,
    loads,
    run_named,
)
from quivers.qiec import finite_elimination as elimination
from quivers.qiec.serialization import SerializationError
from tests.qiec.content_digests import content_digest

_SOURCE = """
define either(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

define identity(a : Bool) : Bool !{} =
    return a

define negate(a : Bool) : Bool !{} =
    if a then
        return false
    else
        return true

define parity(a : Bool, b : Bool) : Bool !{} =
    if a then
        negate(b)
    else
        return b

define product(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

effect WeightedThree
    pick : Bool, Bool, Bool -> Bool

instance branches : WeightedThree

handler sum_three for WeightedThree : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    pick(w0 : Bool, w1 : Bool, w2 : Bool) resumes omega =>
        let v0 <- resume(false)
        let v1 <- resume(true)
        let v2 <- resume(true)
        let p0 <- product(w0, v0)
        let p1 <- product(w1, v1)
        let p2 <- product(w2, v2)
        let subtotal <- parity(p0, p1)
        parity(subtotal, p2)

define initial() : Bool !{} =
    return false

define weight(seen : Bool, response : Bool) : Bool !{} =
    return true

define loop(n : Int, seen : Bool) : Bool !{branches} =
    if n <= 0 then
        identity(seen)
    else
        let w0 <- weight(seen, false)
        let w1 <- weight(seen, true)
        let w2 <- weight(seen, true)
        let response <- perform branches.pick(w0, w1, w2)
        let next_seen <- either(seen, response)
        loop(n - 1, next_seen)

define ranked() : Bool !{} =
    handle branches with sum_three in
        let seen <- initial()
        loop(2, seen)
"""


def _fixture(source=_SOURCE):
    compiler = Compiler(parse(source), module_name="ranked-shot-evidence")
    plan = compiler.effect_plan("ranked")
    names = {owner.name: owner.id for owner in plan.bundle.module.computations}
    return plan, FiniteAlgebra(names["parity"], names["product"], False, True)


def _projected_order(rank, arity, prefix=()):
    """Generate the complete projected event order independently of state rows."""
    if rank:
        yield "request", prefix
        for shot in range(arity):
            child = (*prefix, shot)
            yield "shot", child
            yield from _projected_order(rank - 1, arity, child)


def _observe(module):
    """Associate each native shot with its parent using actual clause events."""
    native = run_named(module, "ranked")
    projected, addresses = [], []
    clauses = []
    pending = None
    for event in native.trace:
        if event.event == "operation.requested":
            assert pending is None
            pending = event.detail["address"]
            addresses.append(pending)
            projected.append(("request", pending[2]))
        elif event.event == "clause.entered":
            assert pending is not None
            clauses.append(pending)
            pending = None
        elif event.event == "resumption.invoked":
            assert event.detail["grade"] == "omega"
            projected.append(("shot", (*clauses[-1][2], event.detail["shot"])))
        elif event.event == "clause.answered":
            clauses.pop()
    assert not clauses and pending is None
    return bool(native.value), tuple(addresses), tuple(projected)


def _table(plan, algebra):
    return eliminate_finite_source(
        plan.bundle.module,
        algebra,
        (FiniteSourceFactor((), plan.computation),),
        (),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=5,
    )


def test_ranked_address_evidence_agrees_with_projected_native_order():
    plan, algebra = _fixture()
    module = plan.bundle.module
    wire = dumps(module)
    evidence = plan.check_ranked_weighted_addresses(algebra)
    assert isinstance(evidence, RankedWeightedAddressEvidence)
    assert plan.verify_ranked_weighted_address_evidence(evidence, algebra) == evidence
    assert evidence.source_digest == content_digest(module)
    assert evidence.computation == plan.computation
    root = next(owner for owner in module.computations if owner.id == plan.computation)
    (handler,) = module.handlers
    assert isinstance(root.body, Handle)
    assert evidence.handler == root.body.handler == handler.id
    assert evidence.instance == root.body.instance
    assert evidence.operation == handler.clauses[0].operation
    assert evidence.callee == next(
        owner.id for owner in module.computations if owner.name == "loop"
    )
    current = handler.clauses[0].body
    sites = []
    for _ in range(3):
        assert isinstance(current, Bind) and isinstance(current.first, Resume)
        sites.append(current.first.origin.site_id())
        current = current.then
    assert evidence.resume_sites == tuple(sites)
    assert len(set(evidence.resume_sites)) == 3
    assert evidence.rank == 2
    value, native_addresses, events = _observe(loads(wire))
    assert value is False
    assert _table(plan, algebra).result.factor.cells == (False,)
    assert {address[0] for address in native_addresses} == {str(evidence.request_site)}
    assert events == tuple(_projected_order(2, 3))
    assert tuple(address[1] for address in native_addresses) == tuple(
        (("call", f"loop#{number}"),) for number in (2, 7, 27, 47)
    )


def test_same_owner_pure_helper_changes_dynamic_frames_but_not_projected_words():
    original, algebra = _fixture()
    evidence = original.check_ranked_weighted_addresses(algebra)
    changed, changed_algebra = _fixture(
        _SOURCE.replace("        identity(seen)\n", "        extra_identity(seen)\n")
        + """
define extra_identity(seen : Bool) : Bool !{} =
    identity(seen)
"""
    )
    actual = changed.check_ranked_weighted_addresses(changed_algebra)
    assert evidence.source_digest != actual.source_digest
    assert replace(actual, source_digest=evidence.source_digest) == evidence
    with pytest.raises(ValueError, match="different source or entry"):
        changed.verify_ranked_weighted_address_evidence(evidence, changed_algebra)
    value, addresses, events = _observe(changed.bundle.module)
    original_value, original_addresses, original_events = _observe(
        original.bundle.module
    )
    assert value == original_value is False
    base_table = _table(original, algebra)
    changed_table = _table(changed, changed_algebra)
    assert changed_table.result.factor == base_table.result.factor
    assert changed_table.weighted_chain_work == base_table.weighted_chain_work
    assert (
        changed_table.weighted_chain_state_cells
        == base_table.weighted_chain_state_cells
    )
    assert events == original_events == tuple(_projected_order(2, 3))
    assert addresses[:2] == original_addresses[:2]
    assert tuple(address[1] for address in addresses[2:]) == (
        (("call", "loop#30"),),
        (("call", "loop#53"),),
    )
    assert addresses[2:] != original_addresses[2:]


def test_ranked_evidence_rejects_missing_and_reordered_occurrences():
    plan, algebra = _fixture()
    evidence = plan.check_ranked_weighted_addresses(algebra)
    (first, second, third) = evidence.resume_sites
    for forged in (
        replace(evidence, resume_sites=(first, second)),
        replace(evidence, resume_sites=(first, third, second)),
    ):
        with pytest.raises(ValueError, match="disagree with checked source"):
            plan.verify_ranked_weighted_address_evidence(forged, algebra)

    omitted = _SOURCE.replace("        let v2 <- resume(true)\n", "")
    omitted = omitted.replace("        let p2 <- product(w2, v2)\n", "")
    omitted = omitted.replace(
        "        let subtotal <- parity(p0, p1)\n        parity(subtotal, p2)",
        "        parity(p0, p1)",
    )
    mutant, mutant_algebra = _fixture(omitted)
    value, addresses, events = _observe(mutant.bundle.module)
    assert value is True and len(addresses) == 3
    assert events == tuple(_projected_order(2, 2))
    assert {address[0] for address in addresses} == {str(evidence.request_site)}
    with pytest.raises(
        FiniteLawUnsupported, match="ordered finite literal resumptions"
    ):
        mutant.check_ranked_weighted_addresses(mutant_algebra)


def test_ranked_address_check_does_no_evaluation_and_preserves_target_receipts(
    monkeypatch,
):
    plan, algebra = _fixture()
    receipts = {
        target: dumps(plan.target_evidence(target)) for target in ("church", "stan")
    }

    def refuse_address_digest(*args, **kwargs):
        pytest.fail("ordinary finite tabulation must not prepare address evidence")

    with monkeypatch.context() as ordinary:
        ordinary.setattr(elimination, "_module_digest", refuse_address_digest)
        assert _table(plan, algebra).result.factor.cells == (False,)

    def refuse_evaluation(*args, **kwargs):
        pytest.fail(
            "a source address check must not run a helper or observe a native trace"
        )

    monkeypatch.setattr(elimination, "run_named", refuse_evaluation)
    evidence = plan.check_ranked_weighted_addresses(algebra)
    assert plan.verify_ranked_weighted_address_evidence(evidence, algebra) == evidence
    with pytest.raises(SerializationError, match="unregistered value"):
        dumps(evidence)
    assert receipts == {
        target: dumps(plan.target_evidence(target)) for target in receipts
    }
    assert plan.target_evidence("church").projection == "source"
    assert plan.target_evidence("stan").projection is None

    huge, huge_algebra = _fixture(
        _SOURCE.replace("loop(2, seen)", "loop(9223372036854775807, seen)")
    )
    assert huge.check_ranked_weighted_addresses(huge_algebra).rank == (1 << 63) - 1


def test_ranked_address_evidence_requires_the_selected_ranked_factor():
    source = _SOURCE.replace(
        "        loop(2, seen)",
        """        let w0 <- weight(seen, false)
        let w1 <- weight(seen, true)
        let w2 <- weight(seen, true)
        let response <- perform branches.pick(w0, w1, w2)
        let next_seen <- either(seen, response)
        identity(next_seen)""",
    )
    plan, algebra = _fixture(source)
    with pytest.raises(FiniteLawUnsupported, match="literal-rank source tail call"):
        plan.check_ranked_weighted_addresses(algebra)

    plan, algebra = _fixture(_SOURCE.replace("loop(2, seen)", "loop(0, seen)"))
    assert plan.check_ranked_weighted_addresses(algebra).rank == 0
    assert _observe(plan.bundle.module) == (False, (), ())


def test_ranked_address_evidence_rejects_declared_path_overlay():
    plan, algebra = _fixture()
    module = plan.bundle.module
    loop = next(owner for owner in module.computations if owner.name == "loop")
    assert isinstance(loop.body, If)

    def overlay(body):
        assert isinstance(body, Bind)
        if isinstance(body.first, Perform):
            request = body.first.request
            return body.with_(
                first=body.first.with_(
                    request=request.with_(
                        origin=request.origin.with_(resumption_path=(7,))
                    )
                )
            )
        return body.with_(then=overlay(body.then))

    changed = loop.with_(body=loop.body.with_(otherwise=overlay(loop.body.otherwise)))
    patched = module.with_(
        computations=tuple(
            changed if owner.id == loop.id else owner for owner in module.computations
        )
    )
    annotated = replace(plan, bundle=plan.bundle.with_(module=patched))
    with pytest.raises(FiniteLawUnsupported, match="unmodified source request origin"):
        annotated.check_ranked_weighted_addresses(algebra)
    assert _table(annotated, algebra).result.factor.cells == (False,)
