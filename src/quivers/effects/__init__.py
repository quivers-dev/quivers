"""Algebraic effect handlers for probabilistic programs.

Effect handlers in the Pyro ``poutine`` / NumPyro ``handlers`` shape,
grounded in the algebraic-effects calculus of
[Plotkin and Pretnar 2009](https://doi.org/10.1007/978-3-642-00590-9_7)
and its probabilistic application in
[Scibior et al. 2018](https://doi.org/10.1145/3236778) and
[Nguyen et al. 2023](https://doi.org/10.1145/3609026.3609729), and
executed as lexical handlers of the Quivers Indexed Effect Core: a
`MonadicProgram` runs on the reference machine as the kernel computation
`quivers.effects.program_module` encodes it to, and every handler here
is a handler of that computation's ``random``, ``score``, or ``param``
instance.

The `EffectHandler` ABC and the thread-local handler stack live in
`quivers.effects.base`. Concrete handlers (`TraceHandler`,
`ClampHandler`, `DoHandler`, `MaskHandler`, `ScaleHandler`,
`BlockHandler`, `ReplayHandler`, `LiftHandler`, `CollapseHandler`)
live in per-file modules and are re-exported here along with their
short-name factories. The `reparam` subpackage collects the
reparameterisation strategies.

The `clamp` handler is the effect-stack analogue of Pyro's
`condition`; the name avoids collision with the top-level
[`quivers.inference.conditioning.condition`][quivers.inference.conditioning.condition]
factory, which returns a
[`Conditioned`][quivers.inference.conditioning.Conditioned]
model wrapper. Both compose observations onto a model; pick
`clamp` when writing a handler stack, `condition` when writing a
top-level `Conditioned` object.

The handler-aware interpreter `run_program` lives in
`quivers.effects.interpreter`; the thin `quivers.inference.trace.trace`
wrapper stacks a `TraceHandler` on and returns the recorded trace.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.effects.base import (
        Contribution,
        EffectHandler,
        Installation,
        RunContext,
        SiteKey,
    )
    from quivers.effects.batching import (
        BatchingObstacle,
        PositionLayoutError,
        UnbatchableProgramError,
        batching_obstacles,
    )
    from quivers.effects.block import BlockHandler, block
    from quivers.effects.checked_program import CheckedProgram, machine_value_admitted
    from quivers.effects.clamp import ClampHandler, clamp
    from quivers.effects.collapse import CollapseHandler, collapse
    from quivers.effects.conjugate import (
        CONJUGATE_SOLVERS,
        Solver,
        beta_bernoulli,
        conjugate_solver,
        dirichlet_categorical,
        family_of,
        gamma_poisson,
        normal_normal,
    )
    from quivers.effects.do import DoHandler, do
    from quivers.effects.interpreter import run_program
    from quivers.effects.lift import LiftHandler, lift
    from quivers.effects.mask import MaskHandler, mask
    from quivers.effects.observation_scoring import (
        ObservationScoringHandler,
        observation_scoring,
        observations_scored,
    )
    from quivers.effects.program_module import HostStep, ProgramKernel, program_kernel
    from quivers.effects.replay import ReplayHandler, replay
    from quivers.effects.scale import ScaleHandler, scale
    from quivers.effects.sites import TorchSampleable
    from quivers.effects.units import SiteUnits, UnfactoredObservationError
    from quivers.effects.subsample import SubsampleHandler, subsample
    from quivers.effects.trace_handler import TraceHandler
    from quivers.effects.trace_types import SampleSite, SiteAddress, Trace
    from quivers.effects.reparam import (
        ConjugateReparam,
        LocScaleReparam,
        NeuTraReparam,
        Reparam,
        ReparamOrchestrator,
        SiteRequest,
        TransformReparam,
        reparam,
    )

__all__: list[str] = [
    "ConjugateReparam",
    "LocScaleReparam",
    "NeuTraReparam",
    "Reparam",
    "ReparamOrchestrator",
    "SiteRequest",
    "TransformReparam",
    "reparam",
]
__all__ += [
    "Contribution",
    "EffectHandler",
    "Installation",
    "RunContext",
    "SiteKey",
]
__all__ += [
    "BatchingObstacle",
    "PositionLayoutError",
    "UnbatchableProgramError",
    "batching_obstacles",
]
__all__ += [
    "BlockHandler",
    "block",
]
__all__ += [
    "CheckedProgram",
    "machine_value_admitted",
]
__all__ += [
    "ClampHandler",
    "clamp",
]
__all__ += [
    "CollapseHandler",
    "collapse",
]
__all__ += [
    "CONJUGATE_SOLVERS",
    "Solver",
    "beta_bernoulli",
    "conjugate_solver",
    "dirichlet_categorical",
    "family_of",
    "gamma_poisson",
    "normal_normal",
]
__all__ += [
    "DoHandler",
    "do",
]
__all__ += [
    "run_program",
]
__all__ += [
    "LiftHandler",
    "lift",
]
__all__ += [
    "MaskHandler",
    "mask",
]
__all__ += [
    "ObservationScoringHandler",
    "observation_scoring",
    "observations_scored",
]
__all__ += [
    "SiteUnits",
    "UnfactoredObservationError",
]
__all__ += [
    "HostStep",
    "ProgramKernel",
    "program_kernel",
]
__all__ += [
    "ReplayHandler",
    "replay",
]
__all__ += [
    "ScaleHandler",
    "scale",
]
__all__ += [
    "TorchSampleable",
]
__all__ += [
    "SubsampleHandler",
    "subsample",
]
__all__ += [
    "TraceHandler",
]
__all__ += [
    "SampleSite",
    "SiteAddress",
    "Trace",
]

__getattr__, __dir__ = lazy_package(__name__)
