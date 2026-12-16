"""Learned kernels read their parameters off the family registry.

The release adds no grammar rule and rewrites no source. A kernel
morphism declared with a bare family, ``morphism k : A -> B [role=kernel]
~ Family``, learns the family's parameters from each input, and both
machines now read the same parameters, laid out by the family's
registered heads.

Hop kind: identity, with a change of meaning on the reference machine for
two families. At v0.89.0 a bare ``~ MultivariateNormal`` or
``~ MatrixNormal`` kernel had two meanings: the compiled runtime learned
the location and a Cholesky factor of each covariance, while the
reference machine and the transpile plan read the location and the
covariances as program inputs named after the draw, such as ``x_loc`` and
``x_covariance_matrix``. The release keeps the compiled runtime's meaning
on every machine, as the declaration's documentation states it: a
network computes the family's parameters from each input. A program
whose covariances are data states them in the draw, ``sample
MultivariateNormal(loc=m, covariance_matrix=s)``, which means the same at
both revisions.

A bare kernel over any other family the registry gives a learned kernel,
such as ``GroupLaplace``, ``LowRankMVN``, ``ArmaSeries`` or
``CovarianceSeries``, was refused on the reference machine at v0.89.0 and
ran on the compiled runtime; its meaning is the compiled runtime's. A
bare kernel over a family whose required parameters are integer
structure, such as ``GaussianMarkov`` or ``SarSeries``, was refused and
stays refused, with a diagnostic naming the structure to supply as
arguments.

Keywords: none; family names are identifiers the compiler resolves
against the registry.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="learned_kernel_heads",
    probes=(
        IdentityProbe(
            name="bare-multivariate-normal-kernel",
            source=b"""object In : Real 2
object Obs : Real 3
morphism k : In -> Obs [role=kernel] ~ MultivariateNormal
program model : In -> Obs
    let x <- sample k
    return x
export model
""",
        ),
        IdentityProbe(
            name="bare-matrix-normal-kernel",
            source=b"""object Row : FinSet 3
object Col : FinSet 4
morphism k : Row * Col -> Row * Col [role=kernel, over=[Row, Col]] ~ MatrixNormal
program model : Row * Col -> Row * Col
    let m <- sample k
    return m
export model
""",
        ),
        IdentityProbe(
            name="bare-kernels-of-vector-and-series-families",
            source=b"""object In : Real 2
object Obs : Real 3
morphism g : In -> Obs [role=kernel] ~ GroupLaplace
morphism r : In -> Obs [role=kernel, rank=2] ~ LowRankMVN
morphism c : In -> Obs [role=kernel] ~ CovarianceSeries
""",
        ),
        IdentityProbe(
            name="data-covariance-stated-in-the-draw",
            source=b"""object K : FinSet 3
program model(m : Real[Fin K], s : Real[Fin K, Fin K]) : K -> K
    let x <- sample MultivariateNormal(loc=m, covariance_matrix=s) [over=K]
    return x
export model
""",
        ),
    ),
)

__all__: list[str] = []
