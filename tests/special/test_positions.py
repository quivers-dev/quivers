"""Every special function and special kernel evaluates at many positions at once.

Over many positions (`quivers._positions.map_position_values`) a value
carries the position axis at a mapping level, where a routine that selects
regions or checks convergence by value could not read it. Each special
function declares that it maps the entries of its arguments
(`quivers._positions.elementwise`), so it is called once with the position
axis leading. Each test maps a function over three positions and requires
the values one position at a time.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from quivers._positions import map_position_values
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.primitives import NUMERICAL_SPECIAL_FUNCTIONS
from quivers.qiec.tensor_kernels import KernelCall, KernelOutput

_POINTS = torch.tensor([0.2, 0.55, 0.9])
_SHAPES = torch.tensor([0.7, 3.5, 40.0])
_OTHER = torch.tensor([2.0, 0.4, 35.0])

#: Each pointwise builtin, as a function of one position's scalar.
_POINTWISE: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gammainc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["gammainc"](s, 2.0 * s),
    "gammaincc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["gammaincc"](s, s + 0.5),
    "log_gammainc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_gammainc"](s, s),
    "log_gammaincc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_gammaincc"](s, s),
    "betainc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["betainc"](s, 1.5, 0.4),
    "betaincc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["betaincc"](2.0, s, 0.3),
    "log_betainc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_betainc"](s, s, 0.6),
    "log_betaincc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_betaincc"](s, 2.0, 0.6),
    "polygamma": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["polygamma"](1, s),
    "log_add": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_add"](s, -s),
    "log_diff": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log_diff"](s, -s),
    "log1pexp": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["log1pexp"](s),
    "xlogy": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["xlogy"](s, s + 1.0),
    "xlog1py": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["xlog1py"](s, s),
    "ndtr": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["ndtr"](s),
    "ndtri": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["ndtri"](s / 50.0),
    "erfcx": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["erfcx"](s),
    "sinc": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["sinc"](s),
    "finite": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["finite"](s).to(s.dtype),
    "i0": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["i0"](s),
    "i0e": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["i0e"](s),
    "i1": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["i1"](s),
    "i1e": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["i1e"](s),
    "legendre": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["legendre"](4, s / 50.0),
    "chebyshev_t": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["chebyshev_t"](3, s / 50.0),
    "chebyshev_u": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["chebyshev_u"](3, s / 50.0),
    "hermite": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["hermite"](5, s),
    "hermite_e": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["hermite_e"](5, s),
    "laguerre": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["laguerre"](4, 0.5, s),
    "gegenbauer": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["gegenbauer"](3, 0.5, s / 50.0),
    "jacobi": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["jacobi"](3, 0.5, 1.5, s / 50.0),
    "assoc_legendre": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["assoc_legendre"](
        3, 2, s / 50.0
    ),
    "assoc_legendre_normalized": lambda s: NUMERICAL_SPECIAL_FUNCTIONS[
        "assoc_legendre_normalized"
    ](3, -1, s / 50.0),
    "sph_harm_real": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["sph_harm_real"](
        2, -1, s / 20.0, s
    ),
    "bernstein": lambda s: NUMERICAL_SPECIAL_FUNCTIONS["bernstein"](2, 4, s / 50.0),
}

_KNOTS = torch.tensor((0.0,) * 4 + (0.3, 0.5, 0.7) + (1.0,) * 4)


def _kernel(name: str, *operands: torch.Tensor, **options: int | float | bool | str):
    spec = TENSOR_KERNELS[name]
    defaults = {
        option.name: option.default
        for option in spec.options
        if option.default is not None
    }

    def apply() -> KernelOutput:
        return spec.implementation(
            KernelCall(operands=operands, options={**defaults, **options})
        )

    return apply


#: Each special kernel, as a function of one position's scalar.
_KERNELS: dict[str, Callable[[torch.Tensor], KernelOutput]] = {
    "legendre_table": lambda s: _kernel("legendre_table", s / 50.0, size=5)(),
    "assoc_legendre_table": lambda s: _kernel(
        "assoc_legendre_table", s / 50.0, size=4, normalized=True
    )(),
    "sph_harm_real_table": lambda s: _kernel(
        "sph_harm_real_table", s / 20.0, s, size=3
    )(),
    "bspline_basis": lambda s: _kernel(
        "bspline_basis", s / 50.0 + torch.tensor([0.0, 0.1]), _KNOTS, degree=3
    )(),
    "mspline_basis": lambda s: _kernel("mspline_basis", s / 50.0, _KNOTS, degree=3)(),
    "ispline_basis": lambda s: _kernel("ispline_basis", s / 50.0, _KNOTS, degree=3)(),
    "cyclic_bspline_basis": lambda s: _kernel(
        "cyclic_bspline_basis", s / 50.0, torch.linspace(0.0, 1.0, 6), degree=3
    )(),
    "natural_spline_basis": lambda s: _kernel(
        "natural_spline_basis",
        s / 50.0,
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.3, 0.5, 0.7]),
    )(),
    "fourier_basis": lambda s: _kernel("fourier_basis", s, period=2.0, size=4)(),
    "bernstein_basis": lambda s: _kernel("bernstein_basis", s / 50.0, size=4)(),
    "gauss_laguerre": lambda s: _kernel("gauss_laguerre", s / 10.0, size=4)(),
    "gauss_jacobi": lambda s: _kernel(
        "gauss_jacobi", s / 10.0, 1.0 - s / 50.0, size=4
    )(),
    "gauss_legendre": lambda s: tuple(
        part * s for part in _kernel("gauss_legendre", size=4)()
    ),
    "gauss_hermite": lambda s: tuple(
        part * s for part in _kernel("gauss_hermite", size=5, kind="probabilists")()
    ),
}


def _stack(results: list[KernelOutput]) -> KernelOutput:
    first = results[0]
    if isinstance(first, tuple):
        return tuple(
            torch.stack([result[k] for result in results]) for k in range(len(first))
        )
    return torch.stack(results)


def _assert_mapped(function: Callable[[torch.Tensor], KernelOutput]) -> None:
    positions = _SHAPES.to(torch.float64)
    values, accepted = map_position_values(function, positions)
    assert bool(accepted.all())
    alone = _stack([function(position) for position in positions])
    if isinstance(alone, tuple):
        for mapped, single in zip(values, alone, strict=True):
            torch.testing.assert_close(mapped, single, rtol=1e-14, atol=0.0)
    else:
        torch.testing.assert_close(values, alone, rtol=1e-14, atol=0.0)


def test_every_pointwise_builtin_and_kernel_is_covered() -> None:
    assert set(_POINTWISE) == set(NUMERICAL_SPECIAL_FUNCTIONS)
    assert set(_KERNELS) == {
        name for name, spec in TENSOR_KERNELS.items() if spec.family == "special"
    }


@pytest.mark.parametrize("name", sorted(_POINTWISE))
def test_a_pointwise_builtin_maps_over_positions(name: str) -> None:
    _assert_mapped(_POINTWISE[name])


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_a_special_kernel_maps_over_positions(name: str) -> None:
    _assert_mapped(_KERNELS[name])
