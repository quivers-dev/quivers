"""Reusable QVR models with checked data bindings and inference methods."""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.modeling.artifact import (
        ArtifactContext,
        ArtifactFactory,
        load_fit,
        save_fit,
    )
    from quivers.modeling.methods import (
        LaplaceMethod,
        MCMCMethod,
        ModeMethod,
        PathfinderMethod,
        ProximalMAPMethod,
        SimulationMethod,
        SMCMethod,
        SourceChainWorker,
        VariationalMethod,
    )
    from quivers.modeling.refit import RefitRecipe, SnapshotPolicy, refit_callback
    from quivers.modeling.source import (
        HoleFilling,
        ModuleFile,
        ModuleText,
        ProgramSource,
    )
    from quivers.modeling.model import (
        ArrayLike,
        BoundModel,
        ExternalValue,
        FitStore,
        InferenceMethod,
        Model,
        ModelFit,
        ModelSchema,
        DirectLowerings,
        ProgramLowerings,
        lower_once,
        program_digest,
        program_lowerings,
        using_program_lowerings,
    )

__all__ = [
    "HoleFilling",
    "DirectLowerings",
    "ProgramLowerings",
    "lower_once",
    "program_digest",
    "program_lowerings",
    "using_program_lowerings",
    "ModuleText",
    "ModuleFile",
    "ProgramSource",
    "SourceChainWorker",
    "ArtifactContext",
    "ArtifactFactory",
    "save_fit",
    "load_fit",
    "RefitRecipe",
    "SnapshotPolicy",
    "refit_callback",
    "LaplaceMethod",
    "MCMCMethod",
    "ModeMethod",
    "PathfinderMethod",
    "ProximalMAPMethod",
    "SimulationMethod",
    "SMCMethod",
    "VariationalMethod",
    "ArrayLike",
    "BoundModel",
    "ExternalValue",
    "FitStore",
    "InferenceMethod",
    "Model",
    "ModelFit",
    "ModelSchema",
]

__getattr__, __dir__ = lazy_package(__name__)
