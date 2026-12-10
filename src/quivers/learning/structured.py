"""Finite specialization of a checked sparse edit channel and typed proof query."""

from __future__ import annotations

from quivers._document_evidence import canonical, decode, digest
from quivers.core.algebras import MARKOV
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore
from quivers.learning.plan import (
    PROVIDER,
    CheckedPlan,
    Edit,
    Proof,
    ProofRows,
    Support,
    TrainingSpec,
)
from quivers.qiec.content_hash import ModuleContent
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import host_value, run_named
from quivers.qiec.foreign import DeductionProofs, TextRelationQuery
from quivers.qiec.module import QiecModule
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.types import BOOL

__all__ = ["check_plan"]


def _query(module, spec):
    channel = next(
        (
            handler.foreign
            for handler in module.handlers
            if handler.name == f"{spec.channel}.log_prob.handler"
        ),
        None,
    )
    if not isinstance(channel, TextRelationQuery) or not isinstance(
        channel.relation, RationalRelationSpec
    ):
        raise ValueError(f"{spec.channel!r} is not a checked text relation")
    relation = channel.relation
    if (
        relation.algebra != MARKOV.subject
        or len(relation.tapes) != 2
        or relation.input_tapes != 1
        or relation.n_states != 2
        or len(relation.initial) != 1
        or len(relation.final) != 1
    ):
        raise ValueError(
            "finite provider requires a two-tape single-step Markov edit channel"
        )
    start, _ = relation.initial[0]
    end, _ = relation.final[0]
    if start == end or any(
        i != start or j != end or None in labels for i, j, labels, _ in relation.arcs
    ):
        raise ValueError(
            "finite provider requires one non-epsilon arc per complete edit path"
        )
    input_symbols, output_symbols = channel.alphabets
    if len(spec.observed) != 1 or spec.observed not in input_symbols:
        raise ValueError("observation does not inhabit the relation input tape")
    label = input_symbols.index(spec.observed)
    edits = tuple(
        Edit(
            occurrence=i,
            slot=relation.weight_names[slot],
            word=output_symbols[labels[1]],
        )
        for i, (_, _, labels, slot) in enumerate(relation.arcs)
        if labels[0] == label
    )
    if len(edits) < 2 or len({edit.slot for edit in edits}) != len(edits):
        raise ValueError(
            "finite provider needs distinct trainable edit slots for at least two paths"
        )
    if spec.free_edit not in {
        edit.slot for edit in edits if edit.word == spec.observed
    }:
        raise ValueError("free_edit must name a supported identity edit")
    content = ModuleContent(module)
    proof_entry = next(
        (entry for entry in module.entries if entry.name == spec.proofs), None
    )
    if proof_entry is None or any(site.kind == "sample" for site in proof_entry.sites):
        raise ValueError(
            f"{spec.proofs!r} must be a checked proof-query program without sample sites"
        )
    interpretation = next(
        (item for item in module.computations if item.name == spec.interpretation), None
    )
    if (
        interpretation is None
        or interpretation.type.result != BOOL
        or interpretation.type.effects.entries
        or interpretation.type.effects.tail is not None
        or len(interpretation.parameters) != 1
    ):
        raise ValueError(
            "interpretation must be a checked pure unary Boolean proof fold"
        )
    dependencies = digest(
        "qvr-learning-dependencies/v1",
        [
            PROVIDER,
            spec.observed,
            content.value_hash("learning-channel", channel),
            content.hashes.declaration("entry", spec.proofs).hash,
            content.hashes.declaration("computation", spec.interpretation).hash,
            [edit.model_dump() for edit in edits],
        ],
    )
    return edits, dependencies


def _proof_key(proof):
    if isinstance(proof, RuntimeConstructor):
        return [proof.constructor.digest, [_proof_key(field) for field in proof.fields]]
    return host_value(proof)


def _proofs(module, spec, word):
    rows = invoke_entry(module, spec.proofs, data={"sentence": (word,)}, seed=0)
    constructors = {
        handler.foreign.chart.entry: handler.foreign.chart.empty
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionProofs)
    }
    row = rows.value
    if not isinstance(row, RuntimeConstructor) or row.constructor not in constructors:
        raise ValueError(f"{word!r} has no checked supported goal proofs")
    entry = row.constructor
    proofs = []
    while isinstance(row, RuntimeConstructor) and row.constructor == entry:
        proof, weight, row = row.fields
        if not isinstance(proof, RuntimeConstructor) or float(weight) != 0.0:
            raise ValueError(
                "finite learning requires unit-weight checked proof occurrences"
            )
        meaning = host_value(
            run_named(
                module,
                spec.interpretation,
                (proof,),
                static_arguments=proof.result_type.arguments,
                runtime=computation_runtime(module, spec.interpretation),
            ).value
        )
        if type(meaning) is not bool:
            raise ValueError("interpretation did not return a Boolean")
        identity = digest(
            "qvr-learning-proof/v1", [word, _proof_key(proof), len(proofs)]
        )
        proofs.append(Proof(identity=identity, meaning=meaning))
    if (
        not isinstance(row, RuntimeConstructor)
        or row.constructor != constructors[entry]
    ):
        raise ValueError("malformed checked proof list")
    return tuple(proofs)


def check_plan(
    module: QiecModule,
    spec: TrainingSpec,
    *,
    seed: int,
    store: ArtifactStore | None = None,
    engine: str | None = None,
) -> CheckedPlan:
    """Specialize the finite support without loading weights or performing updates."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("learning requires an unsigned 64-bit seed")
    edits, dependencies = _query(module, spec)
    identity = engine_identity() if store is not None and engine is None else engine
    key = digest("qvr-learning-preparation/v1", [identity, dependencies])
    cached = store.get("learning-preparation", key) if store is not None else None
    if cached is None:
        proofs = tuple(
            ProofRows(word=word, proofs=_proofs(module, spec, word))
            for word in dict.fromkeys(edit.word for edit in edits)
        )
        if store is not None:
            store.put(
                "learning-preparation",
                key,
                canonical([rows.to_data() for rows in proofs]),
                label="checked edit and proof support",
            )
    else:
        proofs = tuple(
            ProofRows(
                word=word, proofs=tuple(Proof.model_validate(proof) for proof in rows)
            )
            for word, rows in decode(cached)
        )
    meanings = {proof.meaning for rows in proofs for proof in rows.proofs}
    required = (
        {spec.target, spec.rejected} if spec.objective == "dpo" else {spec.target}
    )
    if spec.objective in ("mean_nll", "dpo") and not required <= meanings:
        raise ValueError("the feedback names a meaning with zero support")
    return CheckedPlan(
        spec=spec,
        support=Support(dependencies=dependencies, edits=edits, proofs=proofs),
        seed=seed,
    )
