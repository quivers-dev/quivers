"""Check the learned Normal alias whose output width v0.97.0 got wrong.

The previous machine drew two numbers with locations x and unit scales.
The learned kernel maps x to a location and a log scale for one number.
Keep the two prior draws and condition the corrected kernel on the first
recorded output coordinate. Check the released machine, the released
compiled score (which broadcast the intended kernel over both coordinates)
and both corrected scores independently.
"""

from __future__ import annotations

import torch

from tests.cli.release_values.records import (
    ProgramRecord,
    RunRecord,
    decode,
    difference,
    encode,
)

FIXTURE = "embedded/tests/dsl/test_nested_latent_sampleables_line_185_2.qvr"


def _project(run: RunRecord) -> RunRecord:
    """Retain the first output coordinate for a one-dimensional kernel."""
    if len(run.draws) != 3:
        return run
    weight, bias, output = run.draws
    y = decode(output.value)
    if not isinstance(y, torch.Tensor) or y.shape != (2,):
        return run
    return run.with_(draws=(weight, bias, output.with_(value=encode(y[:1], {}))))


def replay_inputs(path: str, program: ProgramRecord) -> ProgramRecord:
    """Project only the reviewed alias fixture onto the kernel's codomain."""
    if path != FIXTURE or program.name != "model":
        return program
    return program.with_(runs=tuple(_project(run) for run in program.runs))


def verified_alias(old: RunRecord, new: RunRecord, tolerance: float) -> bool:
    """Check both runtimes at both widths against the explicit Normal scores."""
    if (
        old.failure
        or new.failure
        or not old.runtime
        or not new.runtime
        or old.inputs != new.inputs
        or old.seed != new.seed
        or len(old.draws) != 3
        or any(d.family != "Normal" for d in old.draws)
        or new.draws != _project(old).draws
        or "x" not in old.inputs
    ):
        return False
    weight, bias, y = (decode(d.value) for d in old.draws)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.shape != (2, 2)
        or not isinstance(bias, torch.Tensor)
        or bias.shape != (2,)
        or not isinstance(y, torch.Tensor)
        or y.shape != (2,)
    ):
        return False
    x = torch.as_tensor(decode(old.inputs["x"]), dtype=torch.float64)
    if x.shape != (2,):
        return False
    normal = torch.distributions.Normal
    prior = normal(x.new_tensor(0.0), x.new_tensor(0.5))
    base = prior.log_prob(weight).sum() + prior.log_prob(bias).sum()
    location, log_scale = weight @ x + bias
    conditional = normal(location, log_scale.exp())
    legacy = base + normal(x, 1.0).log_prob(y).sum()
    broadcast = base + conditional.log_prob(y).sum()
    corrected = base + conditional.log_prob(y[:1]).sum()
    return all(
        not difference(encode(expected, {}), found, tolerance=tolerance)
        for expected, found in (
            (y, old.value),
            (legacy, old.log_joint),
            (broadcast, old.compiled),
            (y[:1], new.value),
            (corrected, new.log_joint),
            (corrected, new.compiled),
        )
    )
