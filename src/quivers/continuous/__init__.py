"""Continuous morphisms: the hybrid discrete-continuous architecture.

This package extends quivers with continuous distributions, so that
morphisms between continuous measurable spaces sit alongside the finite
tensor infrastructure.

The key abstraction is `ContinuousMorphism`, which defines a conditional
distribution p(y | x) through two operations:

    log_prob(x, y)  evaluate the log density or mass
    rsample(x)      draw reparameterized samples

Composition uses ancestral sampling (exact for discrete intermediates,
Monte Carlo for continuous ones), and the ``>>`` and ``@`` operators
work across discrete and continuous morphisms.

The package re-exports every public name of its modules:

- spaces (`Euclidean`, `Simplex`, `ProductSpace`, ...) and morphisms
  (`ContinuousMorphism`, `SampledComposition`, `FanOutMorphism`, ...);
- conditional families (`ConditionalNormal`, ...), ordered and
  zero-inflated families, normalizing flows, and boundary morphisms;
- the family registry (`FamilySpec`, `register_family`), parameter
  sources, bijectors, and the compositional measure algebra;
- the program builders: [`MonadicProgram`][quivers.continuous.MonadicProgram],
  its step records (`Draw`, `Observe`, `Let`, `Score`), the inline
  distributions the compiler emits (`FixedDistribution`,
  `MixedInlineDistribution`, the `make_fixed_*` factories), and the
  plate steps (`PlateDraw`, `VectorisedObserve`).
"""

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

from quivers._lazy import lazy_exports
from quivers._values import HeldValue
from quivers.continuous import (
    _asymmetric_laplace,
    _response_time,
    _positive_hurdle,
    _ordered,
    _zip_hurdle,
    bijectors,
    boundaries,
    deterministic,
    families,
    family_spec,
    flows,
    log_space,
    marginal,
    measure,
    morphisms,
    ordered,
    param_source,
    param_transforms,
    plate,
    program_steps,
    programs,
    scan,
    spaces,
    unit_subsets,
)

# Importing the manifold module registers its pushforward contracts.
# Its constraint is available as StiefelConstraint alongside the Stiefel space.
from quivers.continuous import manifold_bijectors as manifold_bijectors
from quivers.continuous._asymmetric_laplace import *  # noqa: F403
from quivers.continuous._response_time import *  # noqa: F403
from quivers.continuous._positive_hurdle import *  # noqa: F403
from quivers.continuous._ordered import *  # noqa: F403
from quivers.continuous._zip_hurdle import *  # noqa: F403
from quivers.continuous.bijectors import *  # noqa: F403
from quivers.continuous.boundaries import *  # noqa: F403
from quivers.continuous.deterministic import *  # noqa: F403
from quivers.continuous.families import *  # noqa: F403
from quivers.continuous.family_spec import *  # noqa: F403
from quivers.continuous.flows import *  # noqa: F403
from quivers.continuous.log_space import *  # noqa: F403
from quivers.continuous.marginal import *  # noqa: F403
from quivers.continuous.measure import *  # noqa: F403
from quivers.continuous.morphisms import *  # noqa: F403
from quivers.continuous.ordered import *  # noqa: F403
from quivers.continuous.param_source import *  # noqa: F403
from quivers.continuous.param_transforms import *  # noqa: F403
from quivers.continuous.plate import *  # noqa: F403
from quivers.continuous.program_steps import *  # noqa: F403
from quivers.continuous.programs import *  # noqa: F403
from quivers.continuous.scan import *  # noqa: F403
from quivers.continuous.spaces import *  # noqa: F403
from quivers.continuous.unit_subsets import *  # noqa: F403

if TYPE_CHECKING:
    from quivers.continuous.supports import stated_support
    from quivers.continuous.inline import (
        FixedDistribution,
        MixedInlineDistribution,
        ParameterCondition,
        ParameterDomain,
        get_inline_param_names,
        get_inline_parameterizations,
        make_fixed_bernoulli,
        make_fixed_beta,
        make_fixed_categorical,
        make_fixed_dirichlet,
        make_fixed_exponential,
        make_fixed_gamma,
        make_fixed_halfcauchy,
        make_fixed_halfnormal,
        make_fixed_lkj_cholesky,
        make_fixed_log_gamma,
        make_fixed_logit_beta,
        make_fixed_logitnormal,
        make_fixed_lognormal,
        make_fixed_normal,
        make_fixed_truncated_normal,
        make_fixed_uniform,
        make_inline_distribution,
        reload_inline_registry,
        OPERATOR_FAMILIES,
    )
    from quivers.continuous.tensor_backend import (
        DrawnLaw as DrawnLaw,
        TensorBackend as TensorBackend,
        site_morphism as site_morphism,
        torch_law as torch_law,
    )
    from quivers.continuous._gaussian_process import GaussianProcess
    from quivers.continuous.chain_draws import (
        ChainLawRefused,
        GaussianSequence,
        categorical_draw,
        finite_path,
        gaussian_draw,
        gaussian_path,
        psd_root,
    )
    from quivers.continuous.declared_bijections import (
        DeclaredTorchBijector,
        declared_bijector_catalog_entry,
    )
    from quivers.continuous.declared_checks import (
        DeclarationCheck,
        DeclarationCheckError,
        DeclarationCheckReport,
        check_declared_bijector,
        check_declared_family,
    )
    from quivers.continuous.declared_laws import (
        DeclaredLawFactory,
        DeclaredTorchDistribution,
        declared_support,
        support_constraint,
    )
    from quivers.continuous.gmrf import GaussianMarkov
    from quivers.continuous.kalman import (
        SpreadForm,
        covariance_of,
        filter_fixed,
        predict,
        predict_factor,
        smooth,
        smooth_step,
        update,
        update_factor,
    )
    from quivers.continuous.literal_precision import (
        run_literal_dtype,
        using_literal_precision,
    )
    from quivers.continuous.manifold_bijectors import (
        BijectorTransform,
        CayleyBijector,
        CholeskyBijector,
        HouseholderBijector,
        StiefelConstraint,
        StiefelUniform,
        SymmetricExpBijector,
        orthogonal,
        stiefel,
        stiefel_log_volume,
        stiefel_projection,
    )
    from quivers.continuous.parameter_parts import (
        ParameterParts,
        PartsDensity,
        PartsScoring,
    )
    from quivers.continuous.sparse import (
        SparseMatrix,
        SparsePattern,
        SparseStructureError,
        add,
        add_diagonal,
        component_null_space,
        diagonal,
        diagonal_matrix,
        difference_operator,
        identity,
        kron,
        kron_sum,
        laplacian,
        matmul,
        matvec,
        polynomial_null_space,
        principal_submatrix,
        quadratic_form,
        random_walk_precision,
        scale,
        sparse_coo,
        sparse_from_dense,
        sparse_product,
        to_dense,
        transpose,
    )
    from quivers.continuous.stationary import (
        ArmaSeries,
        CovarianceSeries,
        SarSeries,
        ar_to_pacf,
        arma_autocovariance,
        arma_log_spectral_density,
        components_covariance,
        compound_symmetry_covariance,
        pacf_to_ar,
        pacf_to_ma,
        segment_log_density,
        segments,
        stationary_state_covariance,
        toeplitz_covariance,
        whittle_log_likelihood,
    )


__all__: list[str] = []
__all__ += spaces.__all__
__all__ += morphisms.__all__
__all__ += families.__all__
__all__ += ordered.__all__
__all__ += _ordered.__all__
__all__ += _zip_hurdle.__all__
__all__ += log_space.__all__
__all__ += marginal.__all__
__all__ += unit_subsets.__all__
__all__ += boundaries.__all__
__all__ += _asymmetric_laplace.__all__
__all__ += _response_time.__all__
__all__ += _positive_hurdle.__all__
__all__ += flows.__all__
__all__ += scan.__all__
__all__ += deterministic.__all__
__all__ += bijectors.__all__
__all__ += measure.__all__
__all__ += family_spec.__all__
__all__ += param_source.__all__
__all__ += param_transforms.__all__
__all__ += program_steps.__all__
__all__ += programs.__all__
__all__ += [
    "stated_support",
    "FixedDistribution",
    "MixedInlineDistribution",
    "ParameterCondition",
    "ParameterDomain",
    "get_inline_param_names",
    "get_inline_parameterizations",
    "make_fixed_bernoulli",
    "make_fixed_beta",
    "make_fixed_categorical",
    "make_fixed_dirichlet",
    "make_fixed_exponential",
    "make_fixed_gamma",
    "make_fixed_halfcauchy",
    "make_fixed_halfnormal",
    "make_fixed_lkj_cholesky",
    "make_fixed_log_gamma",
    "make_fixed_logit_beta",
    "make_fixed_logitnormal",
    "make_fixed_lognormal",
    "make_fixed_normal",
    "make_fixed_truncated_normal",
    "make_fixed_uniform",
    "make_inline_distribution",
    "reload_inline_registry",
    "OPERATOR_FAMILIES",
]
__all__ += plate.__all__
__all__ += ["DrawnLaw", "TensorBackend", "site_morphism", "torch_law"]

__all__ += [
    "ArmaSeries",
    "BijectorTransform",
    "CayleyBijector",
    "ChainLawRefused",
    "CholeskyBijector",
    "CovarianceSeries",
    "DeclarationCheck",
    "DeclarationCheckError",
    "DeclarationCheckReport",
    "DeclaredLawFactory",
    "DeclaredTorchBijector",
    "DeclaredTorchDistribution",
    "GaussianMarkov",
    "GaussianProcess",
    "GaussianSequence",
    "HouseholderBijector",
    "ParameterParts",
    "PartsDensity",
    "PartsScoring",
    "SarSeries",
    "SparseMatrix",
    "SparsePattern",
    "SparseStructureError",
    "SpreadForm",
    "StiefelConstraint",
    "StiefelUniform",
    "SymmetricExpBijector",
    "add",
    "add_diagonal",
    "ar_to_pacf",
    "arma_autocovariance",
    "arma_log_spectral_density",
    "categorical_draw",
    "check_declared_bijector",
    "check_declared_family",
    "component_null_space",
    "components_covariance",
    "compound_symmetry_covariance",
    "covariance_of",
    "declared_bijector_catalog_entry",
    "declared_support",
    "diagonal",
    "diagonal_matrix",
    "difference_operator",
    "filter_fixed",
    "finite_path",
    "gaussian_draw",
    "gaussian_path",
    "identity",
    "kron",
    "kron_sum",
    "laplacian",
    "matmul",
    "matvec",
    "orthogonal",
    "pacf_to_ar",
    "pacf_to_ma",
    "polynomial_null_space",
    "predict",
    "predict_factor",
    "principal_submatrix",
    "psd_root",
    "quadratic_form",
    "random_walk_precision",
    "run_literal_dtype",
    "scale",
    "segment_log_density",
    "segments",
    "smooth",
    "smooth_step",
    "sparse_coo",
    "sparse_from_dense",
    "sparse_product",
    "stationary_state_covariance",
    "stiefel",
    "stiefel_log_volume",
    "stiefel_projection",
    "support_constraint",
    "to_dense",
    "toeplitz_covariance",
    "transpose",
    "using_literal_precision",
    "update",
    "update_factor",
    "whittle_log_likelihood",
]

_DEFERRED_EXPORTS = lazy_exports(__name__, Path(__file__).read_text(encoding="utf-8"))


def __getattr__(name: str) -> HeldValue:
    """Load a deferred distribution, parameter, or numerical export on demand."""
    export = _DEFERRED_EXPORTS.get(name)
    if export is None or export.attribute is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: HeldValue = getattr(importlib.import_module(export.module), export.attribute)
    globals()[name] = value
    return value
