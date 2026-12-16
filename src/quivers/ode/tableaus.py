"""Coefficient tableaus of Runge-Kutta and Rosenbrock methods.

An explicit [Runge-Kutta method](https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods)
with ``s`` stages advances ``y' = f(t, y)`` over a step ``h`` by

.. math::

    k_i = f\\Big(t + c_i h,\\; y + h \\sum_{j < i} a_{ij} k_j\\Big), \\qquad
    y_{1} = y + h \\sum_i b_i k_i ,

so the method is its [Butcher tableau](https://en.wikipedia.org/wiki/Butcher_tableau)
``(a, b, c)``. An *embedded* pair adds weights ``\\hat b`` of a second,
lower order; ``e = b - \\hat b`` estimates the local error, which an
adaptive integrator controls. A *continuous extension* gives weights
``b_i(\\theta)``, polynomials in the fraction ``\\theta`` of the step, so
that ``y + h \\sum_i b_i(\\theta) k_i`` approximates the solution inside
the step (dense output).

A [Rosenbrock method](https://en.wikipedia.org/wiki/Rosenbrock_methods)
is linearly implicit: with ``W = I / (\\gamma h) - J`` for the Jacobian
``J = \\partial f / \\partial y`` at the step's start, its stages solve

.. math::

    W k_i = f\\Big(t + c_i h,\\; y + \\sum_{j < i} a_{ij} k_j\\Big)
        + d_i h \\,\\partial_t f + \\sum_{j < i} \\frac{C_{ij}}{h} k_j ,
    \\qquad y_1 = y + \\sum_i b_i k_i ,

one linear solve per stage and no Newton iteration, which makes the
L-stable members of the family suited to stiff equations.

Every tableau here is data: the integrators in
[`quivers.ode.solvers`][quivers.ode.solvers] read any tableau of the right
kind, and the named catalogue entries are instances.
"""

from __future__ import annotations

from fractions import Fraction

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel

type Row = tuple[float, ...]
"""One row of coefficients."""

type Matrix = tuple[Row, ...]
"""A square table of coefficients, row ``i`` for stage ``i``."""


class TableauError(ValueError):
    """A tableau is malformed: wrong shapes, or not explicit where it must be.

    It is raised with one argument, a message saying what is wrong.
    """


class ExplicitTableau(ValueModel):
    """The Butcher tableau of an explicit Runge-Kutta method.

    Parameters
    ----------
    name
        The method's name.
    a
        The stage coefficients, strictly lower triangular, ``s`` rows of
        ``s`` entries.
    b
        The weights of the solution, ``s`` entries.
    c
        The nodes, ``s`` entries.
    order
        The order of the solution.
    error
        The difference ``b - \\hat b`` of the weights of an embedded
        solution, or ``()`` for a method without an error estimate, which
        an adaptive integrator refuses.
    error_order
        The order of the embedded solution; ``0`` without one.
    interpolant
        For each stage, the coefficients of ``\\theta, \\theta^2, ...`` of
        its continuous weight ``b_i(\\theta)``; ``()`` when the method has
        no continuous extension, so that dense output is the cubic Hermite
        interpolant of the states and slopes at the ends of the step.
    """

    name: str
    a: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    b: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    c: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    order: int
    error: Row = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    error_order: int = 0
    interpolant: Matrix = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def stages(self) -> int:
        """The number of stages ``s``.

        Returns
        -------
        int
            The length of ``b``.
        """
        return len(self.b)

    @property
    def adaptive(self) -> bool:
        """Whether the method carries an embedded error estimate.

        Returns
        -------
        bool
            Whether ``error`` is given.
        """
        return bool(self.error)

    @property
    def last_stage_is_solution(self) -> bool:
        """Whether the last stage is evaluated at the new solution (FSAL).

        In such a method ("first same as last") the last row of ``a`` is
        ``b`` and the last node is one, so the slope at the end of a step
        is its last stage and is the first stage of the next step.

        Returns
        -------
        bool
            Whether the last stage reads the solution of the step.
        """
        return (
            self.c[-1] == 1.0 and self.a[-1][:-1] == self.b[:-1] and self.b[-1] == 0.0
        )


class RosenbrockTableau(ValueModel):
    """The coefficients of a Rosenbrock method in Hairer and Wanner's form.

    Parameters
    ----------
    name
        The method's name.
    gamma
        The diagonal coefficient ``\\gamma``.
    a
        The stage coefficients ``a_{ij}``, strictly lower triangular.
    C
        The coupling coefficients ``C_{ij}``, strictly lower triangular.
    c
        The nodes.
    d
        The coefficients ``d_i`` of the time derivative of the field.
    b
        The weights of the solution.
    error
        The weights of the error estimate.
    order
        The order of the solution.
    error_order
        The order of the embedded solution.
    interpolant
        The rows of ``H``, whose products with the stages give the
        coefficients ``q_1, q_2, ...`` of the dense output
        ``(1 - \\theta) y_0 + \\theta (y_1 + (1 - \\theta)(q_1 + \\theta (q_2
        + \\theta (q_3 + \\dots))))``; ``()`` for the cubic Hermite
        interpolant.
    """

    name: str
    gamma: float
    a: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    C: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    c: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    d: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    b: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    error: Row = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    order: int
    error_order: int
    interpolant: Matrix = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def stages(self) -> int:
        """The number of stages.

        Returns
        -------
        int
            The length of ``b``.
        """
        return len(self.b)


def explicit_tableau(
    name: str,
    a: list[list[float]] | Matrix,
    b: list[float] | Row,
    c: list[float] | Row,
    *,
    order: int,
    error: list[float] | Row = (),
    error_order: int = 0,
    interpolant: list[list[float]] | Matrix = (),
) -> ExplicitTableau:
    """Check and build an explicit tableau.

    Parameters
    ----------
    name : str
        The method's name.
    a : list[list[float]] | Matrix
        The stage coefficients, ``s`` rows of ``s`` entries (shorter rows
        are padded with zeros).
    b : list[float] | Row
        The weights.
    c : list[float] | Row
        The nodes.
    order : int
        The order of the solution.
    error : list[float] | Row
        ``b - \\hat b`` of an embedded solution, or empty.
    error_order : int
        The order of the embedded solution.
    interpolant : list[list[float]] | Matrix
        The continuous weights' coefficients, one row per stage, or empty.

    Returns
    -------
    ExplicitTableau
        The tableau.

    Raises
    ------
    TableauError
        If the shapes disagree, ``a`` is not strictly lower triangular, an
        order is not positive, or an error estimate's order is not below
        the solution's.
    """
    stages = len(b)
    if stages == 0:
        raise TableauError(f"{name}: a tableau has at least one stage")
    if len(c) != stages or len(a) != stages:
        raise TableauError(
            f"{name}: a has {len(a)} rows, b {stages} entries and c {len(c)}; "
            "all three count the stages"
        )
    rows: list[Row] = []
    for index, row in enumerate(a):
        if len(row) > stages:
            raise TableauError(
                f"{name}: row {index} of a has more than {stages} entries"
            )
        padded = tuple(float(value) for value in row) + (0.0,) * (stages - len(row))
        if any(value != 0.0 for value in padded[index:]):
            raise TableauError(
                f"{name}: an explicit method's a is strictly lower triangular, "
                f"and row {index} has an entry on or above the diagonal"
            )
        rows.append(padded)
    if order < 1:
        raise TableauError(f"{name}: the order is positive, not {order}")
    if error and len(error) != stages:
        raise TableauError(
            f"{name}: the error weights have {len(error)} entries, not {stages}"
        )
    if error and not 0 < error_order < order:
        raise TableauError(
            f"{name}: an embedded solution's order is positive and below the "
            f"method's {order}, not {error_order}"
        )
    if interpolant and len(interpolant) != stages:
        raise TableauError(
            f"{name}: the interpolant has {len(interpolant)} rows, not {stages}"
        )
    return ExplicitTableau(
        name=name,
        a=tuple(rows),
        b=tuple(float(value) for value in b),
        c=tuple(float(value) for value in c),
        order=order,
        error=tuple(float(value) for value in error),
        error_order=error_order,
        interpolant=tuple(tuple(float(value) for value in row) for row in interpolant),
    )


# ---------------------------------------------------------------------------
# Fixed-step methods
# ---------------------------------------------------------------------------

EULER = explicit_tableau("euler", [[0.0]], [1.0], [0.0], order=1)
"""The forward Euler method, of order 1."""

MIDPOINT = explicit_tableau(
    "midpoint", [[0.0, 0.0], [0.5, 0.0]], [0.0, 1.0], [0.0, 0.5], order=2
)
"""The explicit midpoint method, of order 2."""

HEUN = explicit_tableau(
    "heun", [[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5], [0.0, 1.0], order=2
)
"""Heun's method, the explicit trapezoidal rule, of order 2."""

RALSTON = explicit_tableau(
    "ralston",
    [[0.0, 0.0], [2.0 / 3.0, 0.0]],
    [0.25, 0.75],
    [0.0, 2.0 / 3.0],
    order=2,
)
"""Ralston's method, the second-order method of least truncation error."""

RK4 = explicit_tableau(
    "rk4",
    [[0.0], [0.5], [0.0, 0.5], [0.0, 0.0, 1.0]],
    [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
    [0.0, 0.5, 0.5, 1.0],
    order=4,
)
"""The classical Runge-Kutta method, of order 4."""

RK38 = explicit_tableau(
    "rk38",
    [[0.0], [1.0 / 3.0], [-1.0 / 3.0, 1.0], [1.0, -1.0, 1.0]],
    [1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0],
    [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
    order=4,
)
"""Kutta's 3/8 rule, of order 4."""


# ---------------------------------------------------------------------------
# Embedded pairs
# ---------------------------------------------------------------------------

BOGACKI_SHAMPINE = explicit_tableau(
    "bosh3",
    [[0.0], [0.5], [0.0, 0.75], [2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0]],
    [2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0],
    [0.0, 0.5, 0.75, 1.0],
    order=3,
    error=[
        2.0 / 9.0 - 7.0 / 24.0,
        1.0 / 3.0 - 1.0 / 4.0,
        4.0 / 9.0 - 1.0 / 3.0,
        -1.0 / 8.0,
    ],
    error_order=2,
)
"""The Bogacki-Shampine 3(2) pair, the method of MATLAB's ``ode23``."""

_DOPRI5_A: list[list[Fraction]] = [
    [],
    [Fraction(1, 5)],
    [Fraction(3, 40), Fraction(9, 40)],
    [Fraction(44, 45), Fraction(-56, 15), Fraction(32, 9)],
    [
        Fraction(19372, 6561),
        Fraction(-25360, 2187),
        Fraction(64448, 6561),
        Fraction(-212, 729),
    ],
    [
        Fraction(9017, 3168),
        Fraction(-355, 33),
        Fraction(46732, 5247),
        Fraction(49, 176),
        Fraction(-5103, 18656),
    ],
    [
        Fraction(35, 384),
        Fraction(0),
        Fraction(500, 1113),
        Fraction(125, 192),
        Fraction(-2187, 6784),
        Fraction(11, 84),
    ],
]
_DOPRI5_B = [*_DOPRI5_A[6], Fraction(0)]
_DOPRI5_B_HAT = [
    Fraction(5179, 57600),
    Fraction(0),
    Fraction(7571, 16695),
    Fraction(393, 640),
    Fraction(-92097, 339200),
    Fraction(187, 2100),
    Fraction(1, 40),
]
_DOPRI5_C = [
    Fraction(0),
    Fraction(1, 5),
    Fraction(3, 10),
    Fraction(4, 5),
    Fraction(8, 9),
    Fraction(1),
    Fraction(1),
]
#: The weights of Shampine's fourth-order solution at the midpoint of a
#: Dormand-Prince step (Shampine, 1986).
_DOPRI5_MIDPOINT = [
    Fraction(6025192743, 30085553152) / 2,
    Fraction(0),
    Fraction(51252292925, 65400821598) / 2,
    Fraction(-2691868925, 45128329728) / 2,
    Fraction(187940372067, 1594534317056) / 2,
    Fraction(-1776094331, 19743644256) / 2,
    Fraction(11237099, 235043384) / 2,
]


def _quartic_interpolant(
    weights: list[Fraction], midpoint: list[Fraction]
) -> list[list[Fraction]]:
    """Continuous weights of the quartic through a step's ends and midpoint.

    The quartic ``p`` with ``p(0) = y_0``, ``p'(0) = h k_1``, ``p(1) =
    y_1``, ``p'(1) = h k_s`` (the last stage of a FSAL method is the slope
    at ``y_1``) and ``p(1/2)`` the midpoint solution is linear in the
    stages; its coefficient of stage ``i`` is ``b_i(\\theta) = a_1 \\theta +
    a_2 \\theta^2 + a_3 \\theta^3 + a_4 \\theta^4``.

    Parameters
    ----------
    weights : list[Fraction]
        The solution weights ``b``.
    midpoint : list[Fraction]
        The weights of the midpoint solution.

    Returns
    -------
    list[list[Fraction]]
        ``[a_1, a_2, a_3, a_4]`` for each stage.
    """
    last = len(weights) - 1
    rows: list[list[Fraction]] = []
    for index, (end, middle) in enumerate(zip(weights, midpoint, strict=True)):
        start_slope = Fraction(1 if index == 0 else 0)
        end_slope = Fraction(1 if index == last else 0)
        # a2 + a3 + a4 = end - a1
        # 2 a2 + 3 a3 + 4 a4 = end_slope - a1
        # a2 / 4 + a3 / 8 + a4 / 16 = middle - a1 / 2
        system = (
            (1, 1, 1),
            (2, 3, 4),
            (Fraction(1, 4), Fraction(1, 8), Fraction(1, 16)),
        )
        rhs = [end - start_slope, end_slope - start_slope, middle - start_slope / 2]
        solution = _solve_exact(system, rhs)
        rows.append([start_slope, *solution])
    return rows


def _solve_exact(
    system: tuple[tuple[int | Fraction, ...], ...], rhs: list[Fraction]
) -> list[Fraction]:
    """Solve a small square system exactly by Gauss-Jordan elimination.

    Parameters
    ----------
    system : tuple[tuple[int | Fraction, ...], ...]
        Rows of exact coefficients.
    rhs : list[Fraction]
        The right-hand side.

    Returns
    -------
    list[Fraction]
        The solution.

    Raises
    ------
    TableauError
        If the system is singular.
    """
    size = len(rhs)
    rows = [
        [Fraction(system[i][j]) for j in range(size)] + [Fraction(rhs[i])]
        for i in range(size)
    ]
    for column in range(size):
        pivot = next((r for r in range(column, size) if rows[r][column] != 0), None)
        if pivot is None:
            raise TableauError("the interpolation conditions are singular")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        rows[column] = [value / lead for value in rows[column]]
        for other in range(size):
            if other != column and rows[other][column] != 0:
                factor = rows[other][column]
                rows[other] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(
                        rows[other], rows[column], strict=True
                    )
                ]
    return [row[-1] for row in rows]


DOPRI5 = explicit_tableau(
    "dopri5",
    [[float(value) for value in row] for row in _DOPRI5_A],
    [float(value) for value in _DOPRI5_B],
    [float(value) for value in _DOPRI5_C],
    order=5,
    error=[float(b - b_hat) for b, b_hat in zip(_DOPRI5_B, _DOPRI5_B_HAT, strict=True)],
    error_order=4,
    interpolant=[
        [float(value) for value in row]
        for row in _quartic_interpolant(_DOPRI5_B, _DOPRI5_MIDPOINT)
    ],
)
"""The Dormand-Prince 5(4) pair with Shampine's quartic dense output.

The method of MATLAB's ``ode45`` and of SciPy's ``RK45``
([Dormand & Prince, 1980](https://doi.org/10.1016/0771-050X(80)90013-3)).
"""

_TSIT5_A: list[list[float]] = [
    [],
    [0.161],
    [-0.008480655492356988544426874250230774675121177393430391537369234245294192976164141156943, 0.3354806554923569885444268742502307746751211773934303915373692342452941929761641411569],
    [2.897153057105493432130432594192938764924887287701866490314866693455023795137503079289, -6.359448489975074843148159912383825625952700647415626703305928850207288721235210244366, 4.362295432869581411017727318190886861027813359713760212991062156752264926097707165077],
    [5.325864828439256604428877920840511317836476253097040101202360397727981648835607691791, -11.74888356406282787774717033978577296188744178259862899288666928009020615663593781589, 7.495539342889836208304604784564358155658679161518186721010132816213648793440552049753, -0.09249506636175524925650207933207191611349983406029535244034750452930469056411389539635],
    [5.861455442946420028659251486982647890394337666164814434818157239052507339770711679748, -12.92096931784710929170611868178335939541780751955743459166312250439928519268343184452, 8.159367898576158643180400794539253485181918321135053305748355423955009222648673734986, -0.07158497328140099722453054252582973869127213147363544882721139659546372402303777878835, -0.02826905039406838290900305721271224146717633626879770007617876201276764571291579142206],
    [0.09646076681806522951816731316512876333711995238157997181903319145764851595234062815396, 0.01, 0.4798896504144995747752495322905965199130404621990332488332634944254542060153074523509, 1.379008574103741893192274821856872770756462643091360525934940067397245698027561293331, -3.290069515436080679901047585711363850115683290894936158531296799594813811049925401677, 2.324710524099773982415355918398765796109060233222962411944060046314465391054716027841],
]  # fmt: skip
_TSIT5_B_HAT: list[float] = [
    0.09468075576583945807478876255758922856117527357724631226139574065785592789071067303271,
    0.009183565540343253096776363936645313759813746240984095238905939532922955247253608687270,
    0.4877705284247615707855642599631228241516691959761363774365216240304071651579571959813,
    1.234297566930478985655109673884237654035539930748192848315425833500484878378061439761,
    -2.707712349983525454881109975059321670689605166938197378763992255714444407154902012702,
    1.866628418170587035753719399566211498666255505244122593996591602841258328965767580089,
    1.0 / 66.0,
]  # fmt: skip
_TSIT5_C: list[float] = [
    0.0,
    0.161,
    0.327,
    0.9,
    0.9800255409045096857298102862870245954942137979563024768854764293221195950761080302604,
    1.0,
    1.0,
]  # fmt: skip


def _expanded(*factors: list[float]) -> list[float]:
    """The power coefficients of a product of polynomials.

    Parameters
    ----------
    *factors : list[float]
        Each factor's coefficients, constant term first.

    Returns
    -------
    list[float]
        The product's coefficients, constant term first.
    """
    product = [1.0]
    for factor in factors:
        coefficients = [0.0] * (len(product) + len(factor) - 1)
        for left_degree, left in enumerate(product):
            for right_degree, right in enumerate(factor):
                coefficients[left_degree + right_degree] += left * right
        while len(coefficients) > 1 and coefficients[-1] == 0.0:
            coefficients.pop()
        product = coefficients
    return product


def _tsit5_interpolant() -> list[list[float]]:
    """The continuous weights of Tsitouras's method, from its factored form.

    Returns
    -------
    list[list[float]]
        For each of the seven stages, the coefficients of ``\\theta`` to
        ``\\theta^4``.
    """
    weights = [
        _expanded(
            [0.0, -1.0530884977290216],
            [-1.3299890189751412, 1.0],
            [0.7139816917074209, -1.4364028541716351, 1.0],
        ),
        _expanded([0.0, 0.0, 0.1017], [1.2949852507374631, -2.1966568338249754, 1.0]),
        _expanded(
            [0.0, 0.0, 2.490627285651252793],
            [1.57803468208092486, -2.38535645472061657, 1.0],
        ),
        _expanded(
            [0.0, 0.0, -16.54810288924490272],
            [-1.21712927295533244, 1.0],
            [-0.61620406037800089, 1.0],
        ),
        _expanded(
            [0.0, 0.0, 47.37952196281928122],
            [-1.203071208372362603, 1.0],
            [-0.658047292653547382, 1.0],
        ),
        _expanded(
            [0.0, 0.0, -34.87065786149660974],
            [-1.2, 1.0],
            [-0.666666666666666667, 1.0],
        ),
        _expanded([0.0, 0.0, 2.5], [-1.0, 1.0], [-0.6, 1.0]),
    ]
    return [(row + [0.0] * 5)[1:5] for row in weights]


TSIT5 = explicit_tableau(
    "tsit5",
    _TSIT5_A,
    [*_TSIT5_A[6], 0.0],
    _TSIT5_C,
    order=5,
    error=[
        b - b_hat for b, b_hat in zip([*_TSIT5_A[6], 0.0], _TSIT5_B_HAT, strict=True)
    ],
    error_order=4,
    interpolant=_tsit5_interpolant(),
)
"""Tsitouras's 5(4) pair with its quartic dense output.

Its error coefficients are smaller than those of the Dormand-Prince pair
at the same cost ([Tsitouras, 2011](https://doi.org/10.1016/j.camwa.2011.06.002)).
"""


# ---------------------------------------------------------------------------
# Rosenbrock methods
# ---------------------------------------------------------------------------


def _lower(entries: dict[tuple[int, int], float], size: int) -> Matrix:
    """A strictly lower triangular table from its nonzero entries.

    Parameters
    ----------
    entries : dict[tuple[int, int], float]
        Each nonzero entry by its zero-based row and column.
    size : int
        The number of rows and columns.

    Returns
    -------
    Matrix
        The table.
    """
    return tuple(
        tuple(entries.get((row, column), 0.0) for column in range(size))
        for row in range(size)
    )


_RODAS5P_A: list[list[float]] = [
    [],
    [3.0],
    [2.849394379747939, 0.45842242204463923],
    [-6.954028509809101, 2.489845061869568, -10.358996098473584],
    [2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0],
]  # fmt: skip
_RODAS5P_C: list[list[float]] = [
    [],
    [-14.155112264123755],
    [-17.97296035885952, -2.859693295451294],
    [147.12150275711716, -1.41221402718213, 71.68940251302358],
    [165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306],
    [24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471],
    [30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662],
    [37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627],
]  # fmt: skip
_RODAS5P_H: list[list[float]] = [
    [25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204, 0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493],
    [-9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796, 20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372],
    [11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643, -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722],
]  # fmt: skip


def _square(rows: list[list[float]]) -> Matrix:
    """Pad lower-triangular rows with zeros to a square table.

    Parameters
    ----------
    rows : list[list[float]]
        Row ``i`` holds its first ``i`` entries.

    Returns
    -------
    Matrix
        The square table.
    """
    size = len(rows)
    return tuple(tuple(row) + (0.0,) * (size - len(row)) for row in rows)


RODAS5P = RosenbrockTableau(
    name="rodas5p",
    gamma=0.21193756319429014,
    a=_square(_RODAS5P_A),
    C=_square(_RODAS5P_C),
    c=(
        0.0,
        0.6358126895828704,
        0.4095798393397535,
        0.9769306725060716,
        0.4288403609558664,
        1.0,
        1.0,
        1.0,
    ),
    d=(
        0.21193756319429014,
        -0.42387512638858027,
        -0.3384627126235924,
        1.8046452872882734,
        2.325825639765069,
        0.0,
        0.0,
        0.0,
    ),
    b=(*_RODAS5P_A[7], 1.0),
    error=(0.0,) * 7 + (1.0,),
    order=5,
    error_order=4,
    interpolant=tuple(tuple(row) for row in _RODAS5P_H),
)
"""Steinebach's Rodas5P: eight stages, order 5, L-stable and stiffly accurate.

([Steinebach, 2023](https://doi.org/10.1007/s10543-023-00967-x).)
"""

ROS34PW3 = RosenbrockTableau(
    name="ros34pw3",
    gamma=1.0685790213016289,
    a=_lower(
        {
            (1, 0): 2.3541034887609085,
            (2, 0): 2.1274518517432335,
            (2, 1): 0.7018666706430658,
            (3, 0): 1.6573541366907125,
            (3, 1): 0.37998365119129385,
            (3, 2): 0.7677537933767512,
        },
        4,
    ),
    C=_lower(
        {
            (1, 0): -2.20302237067446,
            (2, 0): -2.750060114993467,
            (2, 1): -0.8408569631081119,
            (3, 0): -3.0077871973155896,
            (3, 1): -0.7070774625618249,
            (3, 2): -1.1874362749274354,
        },
        4,
    ),
    c=(0.0, 2.5155456020628817, 1.2577728010314408, 0.6288864005157204),
    d=(
        1.0685790213016289,
        -1.4469665807612528,
        -0.7714762485313431,
        -0.29371172261080924,
    ),
    b=(2.5468758076906703, 0.5527809704437551, 0.920521963049926, 0.7201674983256354),
    error=(
        0.20632710213677674,
        0.0026042321416049896,
        0.006723394920071124,
        0.7201674983256354,
    ),
    order=3,
    error_order=2,
)
"""Rang and Angermann's ROS34PW3, a third-order A-stable W-method.

Its order holds with an approximate Jacobian
([Rang & Angermann, 2005](https://doi.org/10.1007/s10543-005-0035-y)).
"""


EXPLICIT_TABLEAUS: dict[str, ExplicitTableau] = {
    tableau.name: tableau
    for tableau in (
        EULER,
        MIDPOINT,
        HEUN,
        RALSTON,
        RK4,
        RK38,
        BOGACKI_SHAMPINE,
        DOPRI5,
        TSIT5,
    )
}
"""The catalogue of explicit methods by name."""

ROSENBROCK_TABLEAUS: dict[str, RosenbrockTableau] = {
    tableau.name: tableau for tableau in (RODAS5P, ROS34PW3)
}
"""The catalogue of Rosenbrock methods by name."""

__all__ = [
    "BOGACKI_SHAMPINE",
    "DOPRI5",
    "EULER",
    "EXPLICIT_TABLEAUS",
    "ExplicitTableau",
    "HEUN",
    "MIDPOINT",
    "RALSTON",
    "RK38",
    "RK4",
    "RODAS5P",
    "ROS34PW3",
    "ROSENBROCK_TABLEAUS",
    "RosenbrockTableau",
    "TSIT5",
    "TableauError",
    "explicit_tableau",
]
