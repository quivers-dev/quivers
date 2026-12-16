"""Inference algorithms for probabilistic programs.

This module provides the inference layer for quivers: execution
tracing, conditioning on observations, the
`quivers.inference.registry.LatentRegistry` introspection
helper, automatic variational guide construction, variational
objectives, optimisation drivers, MCMC and hybrid samplers,
normalizing-flow transforms, and posterior-predictive sampling.

Submodules
----------
trace : Execution trace and sample site recording.
conditioning : Observation marking and ``condition()`` factory.
registry : `LatentRegistry`, the per-site introspection
    helper every guide and MCMC kernel consumes.
guides : Variational guide families (mean-field, full-rank /
    low-rank Gaussian, normalizing-flow, structured, mixture,
    Laplace). Re-exported here at top level.
estimators : Gradient estimators (reparameterized, sticking-the-
    landing, DReG, score-function).
objectives : Variational objectives (ELBO, IWAEBound, RenyiBound,
    VRIWAEBound, ChiVI, RWS, DReGsBound).
svi : Stochastic variational inference training loop.
predictive : Posterior predictive sampling.
units : Log likelihoods of independent units.
prior : Independent conditional prior draws and prior-only inference.
forward : Many independent forward runs of a program, made at once.
transforms : Learnable bijections that normalizing-flow guides stack.
dais : Differentiable annealed importance sampling guide.
warmup : Variational warmup before HMC.
lifts : Bayesian lifts of non-Bayesian models.
pathfinder : Single- and multi-path Pathfinder variational inference.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.inference.trace import Trace, SampleSite, trace
    from quivers.inference.prior import PriorDraws, PriorMode, prior_draws
    from quivers.inference.forward import ForwardRuns, forward_runs
    from quivers.inference.conditioning import Conditioned, condition
    from quivers.inference.registry import LatentRegistry, LatentSite, RunCoordinates
    from quivers.inference.guides import (
        AutoDelta,
        AutoDeltaGuide,
        AmortizedGuide,
        AutoGuideList,
        AutoIAFGuide,
        AutoIAFNormal,
        AutoLaplace,
        AutoLaplaceApproximation,
        AutoLowRankMVN,
        AutoLowRankMultivariateNormalGuide,
        AutoMixtureGuide,
        AutoMultivariateNormal,
        AutoMultivariateNormalGuide,
        AutoNeuralSplineGuide,
        AutoNormal,
        AutoNormalGuide,
        AutoNormalizingFlow,
        AutoStructured,
        Guide,
        GuideDraw,
    )
    from quivers.inference.estimators import (
        DoublyReparameterized,
        GradientEstimator,
        ParticleLogDensities,
        Reparameterized,
        ScoreFunction,
        StickingTheLanding,
        leave_one_out_log_scale,
        power_mean_bound,
    )
    from quivers.inference.objectives import (
        ELBO,
        RWS,
        ChiVI,
        DReGsBound,
        IWAEBound,
        Objective,
        RenyiBound,
        VRIWAEBound,
    )
    from quivers.inference.mcmc import (
        AdaptationSchedule,
        CycleKernel,
        GibbsKernel,
        HMCKernel,
        IndependenceProposal,
        MetropolisKernel,
        MixtureKernel,
        Proposal,
        RandomWalkProposal,
        MCMC,
        MCMCCheckpoint,
        MCMCKernel,
        MCMCResult,
        NUTSKernel,
    )
    from quivers.inference.svi import SVI
    from quivers.inference.modes import (
        LaplaceApproximation,
        LaplaceCurvatureError,
        LaplaceDraws,
        ModeDraws,
        ModeNotFound,
        ModeSettings,
        PosteriorMode,
        fit_laplace,
        fit_mode,
        double_precision,
        laplace_approximation,
        observed_tensors,
        posterior_mode,
        program_potential,
    )
    from quivers.inference.smc import (
        SMC,
        ResamplingScheme,
        SMCDraws,
        SMCResult,
        TemperedPotential,
        resample,
    )
    from quivers.inference.sequence_particles import (
        SequenceParticleResult,
        sequence_particle_filter,
    )
    from quivers.inference.predictive import Predictive, posterior_expectations
    from quivers.inference.units import UnitLogLikelihood
    from quivers.inference.dais import AutoDAIS
    from quivers.inference.warmup import WarmupThenHMC
    from quivers.inference.transforms import (
        MADE,
        AffineCouplingTransform,
        BatchNormTransform,
        InverseAutoregressiveTransform,
        LULinearTransform,
        MaskedAutoregressiveTransform,
        NeuralSplineCouplingTransform,
        TransformModule,
        alternating_mask,
        half_mask,
        make_coupling_mlp,
    )
    from quivers.inference.lifts import (
        bayesian_lift_parameters,
        lift_to_bayesian_program,
        lift_from_log_prob,
        monte_carlo_log_joint,
    )
    from quivers.inference.pathfinder import (
        DiagonalRecovery,
        LBFGSSettings,
        NormalApproximation,
        OptimizationPath,
        Pathfinder,
        PathfinderDraws,
        PathfinderTarget,
        SinglePath,
        bfgs_approximation,
        compact_factors,
        draw_provenance,
        lbfgs_path,
        normal_approximation,
        psis_log_weights,
        recover_diagonal,
        single_path,
        stream,
    )
    from quivers.inference.modes import constrained_draws_of
    from quivers.inference.proximal import (
        ProximalDeclaration,
        ProximalTerm,
        RoughReader,
        TermBuilder,
        declare_proximal,
        group_soft_threshold,
        project_interval,
        proximal_declaration,
        soft_threshold,
    )
    from quivers.inference.proximal_map import (
        ProximalMAP,
        ProximalMAPDraws,
        ProximalRefusal,
    )
    from quivers.inference.reporting import ReportsDiagnostics
    from quivers.inference.simulation import (
        ABCDraws,
        ABCRejection,
        ABCSMC,
        DISTANCES,
        Distance,
        SimulationRefusal,
        Simulator,
        SyntheticLikelihood,
        distances,
        parse_summaries,
        synthetic_log_likelihood,
    )

__all__ = [
    "LaplaceApproximation",
    "LaplaceCurvatureError",
    "LaplaceDraws",
    "ModeDraws",
    "ModeNotFound",
    "ModeSettings",
    "PosteriorMode",
    "SMCDraws",
    "fit_laplace",
    "fit_mode",
    "double_precision",
    "laplace_approximation",
    "observed_tensors",
    "posterior_mode",
    "program_potential",
    "DiagonalRecovery",
    "NormalApproximation",
    "OptimizationPath",
    "PathfinderTarget",
    "SinglePath",
    "bfgs_approximation",
    "compact_factors",
    "draw_provenance",
    "lbfgs_path",
    "normal_approximation",
    "psis_log_weights",
    "recover_diagonal",
    "single_path",
    "stream",
    "LBFGSSettings",
    "Pathfinder",
    "PathfinderDraws",
    "ForwardRuns",
    "forward_runs",
    "PriorDraws",
    "PriorMode",
    "prior_draws",
    "Trace",
    "SampleSite",
    "trace",
    "UnitLogLikelihood",
    "Conditioned",
    "condition",
    "LatentRegistry",
    "RunCoordinates",
    "LatentSite",
    "Guide",
    "GuideDraw",
    "AutoNormalGuide",
    "AutoMultivariateNormalGuide",
    "AutoLowRankMultivariateNormalGuide",
    "AutoDeltaGuide",
    "AutoLaplaceApproximation",
    "AutoNormalizingFlow",
    "AutoIAFGuide",
    "AutoNeuralSplineGuide",
    "AutoMixtureGuide",
    "AmortizedGuide",
    "AutoGuideList",
    "AutoStructured",
    "AutoNormal",
    "AutoMultivariateNormal",
    "AutoLowRankMVN",
    "AutoDelta",
    "AutoLaplace",
    "AutoIAFNormal",
    "MCMCKernel",
    "AdaptationSchedule",
    "HMCKernel",
    "MetropolisKernel",
    "Proposal",
    "RandomWalkProposal",
    "IndependenceProposal",
    "GibbsKernel",
    "CycleKernel",
    "MixtureKernel",
    "NUTSKernel",
    "MCMC",
    "MCMCResult",
    "MCMCCheckpoint",
    "AutoDAIS",
    "WarmupThenHMC",
    "SMC",
    "SMCResult",
    "TemperedPotential",
    "ResamplingScheme",
    "resample",
    "SequenceParticleResult",
    "sequence_particle_filter",
    "Objective",
    "ELBO",
    "IWAEBound",
    "RenyiBound",
    "ChiVI",
    "RWS",
    "DReGsBound",
    "VRIWAEBound",
    "GradientEstimator",
    "ParticleLogDensities",
    "power_mean_bound",
    "leave_one_out_log_scale",
    "Reparameterized",
    "StickingTheLanding",
    "DoublyReparameterized",
    "ScoreFunction",
    "SVI",
    "Predictive",
    "posterior_expectations",
    "bayesian_lift_parameters",
    "lift_to_bayesian_program",
    "lift_from_log_prob",
    "monte_carlo_log_joint",
    "TransformModule",
    "AffineCouplingTransform",
    "MaskedAutoregressiveTransform",
    "InverseAutoregressiveTransform",
    "NeuralSplineCouplingTransform",
    "LULinearTransform",
    "BatchNormTransform",
    "MADE",
    "make_coupling_mlp",
    "alternating_mask",
    "half_mask",
]

__all__ += [
    "ABCDraws",
    "ABCRejection",
    "ABCSMC",
    "DISTANCES",
    "Distance",
    "ProximalDeclaration",
    "ProximalMAP",
    "ProximalMAPDraws",
    "ProximalRefusal",
    "ProximalTerm",
    "ReportsDiagnostics",
    "RoughReader",
    "SimulationRefusal",
    "Simulator",
    "SyntheticLikelihood",
    "TermBuilder",
    "constrained_draws_of",
    "declare_proximal",
    "distances",
    "group_soft_threshold",
    "parse_summaries",
    "project_interval",
    "proximal_declaration",
    "soft_threshold",
    "synthetic_log_likelihood",
]


__getattr__, __dir__ = lazy_package(__name__)
