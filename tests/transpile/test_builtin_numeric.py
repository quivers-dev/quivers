"""Every target's spelling of every math builtin, scored against the reference.

A let applies a math builtin by its QVR name, and each target settles
each builtin in
[`BUILTIN_SPELLINGS`][quivers.transpile._builtin_spellings.BUILTIN_SPELLINGS]:
a function of its own, a definition in terms of other builtins, code of
its renderer's own, or a refusal. Every target's table is checked to
settle every surface builtin; every builtin a target spells is applied
to a constant, to an unrolled ``factor`` binder, and to a plated
observation, and the rendered program is scored in the target's image
against the reference machine, which is itself pinned to an independent
``torch`` computation; every builtin a target refuses must be refused by
name when the program is rendered.
"""

from __future__ import annotations

from collections.abc import Callable
import pathlib

import numpy as np
import pytest
import scipy.special as sc
import torch
import torch.distributions as D
import torch.nn.functional as F

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY, PRIMITIVE_BUILTINS
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.qiec.primitives import PRIMITIVES
from quivers.transpile.qiec_ir import capabilities_for_target
from quivers.transpile._builtin_spellings import (
    BUILTIN_SPELLINGS,
    ELABORATED_BUILTINS,
    MATH_BUILTINS,
    Elaborated,
    Refusal,
)
from tests.transpile import _docker, _equivalence, _offsets
from tests.transpile.probes import _protocol
from tests.transpile.probes.church import ChurchProbe
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

#: Each one-argument builtin's independent ``torch`` meaning.
_UNARY: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "abs": torch.abs,
    "acos": torch.acos,
    "acosh": torch.acosh,
    "asin": torch.asin,
    "asinh": torch.asinh,
    "atan": torch.atan,
    "atanh": torch.atanh,
    "ceil": torch.ceil,
    "cos": torch.cos,
    "cosh": torch.cosh,
    "digamma": torch.digamma,
    "elu": F.elu,
    "erf": torch.erf,
    "erfc": torch.erfc,
    "erfinv": torch.erfinv,
    "exp": torch.exp,
    "expm1": torch.expm1,
    "floor": torch.floor,
    "gelu": F.gelu,
    "lgamma": torch.lgamma,
    "log": torch.log,
    "log_probability": torch.log,
    "positive_parameter": lambda x: x,
    "observation_status": lambda x: (x > 1.0).to(x.dtype),
    "log1mexp": lambda x: torch.log(-torch.expm1(x)),
    "log_ndtr": torch.special.log_ndtr,
    "log10": torch.log10,
    "log1p": torch.log1p,
    "log2": torch.log2,
    "logsigmoid": F.logsigmoid,
    "mish": F.mish,
    "reciprocal": torch.reciprocal,
    "relu": F.relu,
    "relu6": F.relu6,
    "round": torch.round,
    "rsqrt": torch.rsqrt,
    "selu": F.selu,
    "sigmoid": torch.sigmoid,
    "sign": torch.sign,
    "silu": F.silu,
    "sin": torch.sin,
    "sinh": torch.sinh,
    "softplus": F.softplus,
    "softsign": F.softsign,
    "sqrt": torch.sqrt,
    "square": torch.square,
    "tan": torch.tan,
    "tanh": torch.tanh,
    "trunc": torch.trunc,
}

#: Each two-argument pointwise builtin's independent ``torch`` meaning.
_BINARY: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "max": torch.maximum,
    "min": torch.minimum,
    "pow": torch.pow,
    "interval_upper": lambda x, upper: torch.broadcast_tensors(x, upper)[1],
}

#: Each three-argument pointwise builtin's independent ``torch`` meaning,
#: applied as ``f(x > _THRESHOLD, x, 1.0 - x)``.
_TERNARY: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "select": lambda x: torch.where(x > _THRESHOLD, x, 1.0 - x),
}


#: Each complex-number builtin, applied so its program value is real: QVR
#: source with ``{x}`` the varying argument, and that value in ``torch``.
#: Each application names no other complex builtin, so a target that
#: refuses complex numbers names the builtin applied.
_COMPLEX: dict[str, tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = {
    "arg": ("arg({x} - 2.0)", lambda x: torch.angle(x - 2.0)),
    "cis": (
        "abs(cis({x}) + 1.0)",
        lambda x: torch.abs(torch.polar(torch.ones_like(x), x) + 1.0),
    ),
    "complex": (
        "abs(complex({x}, 0.5))",
        lambda x: torch.abs(torch.complex(x, torch.full_like(x, 0.5))),
    ),
    "conj": ("abs(conj({x}) - 0.25)", lambda x: torch.abs(x - 0.25)),
    "im": ("im({x}) + {x}", lambda x: x),
    "polar": (
        "abs(polar({x}, 0.5) + 1.0)",
        lambda x: torch.abs(torch.polar(x, torch.full_like(x, 0.5)) + 1.0),
    ),
    "re": ("re({x})", lambda x: x),
}


def _scipy(
    function: Callable[[np.ndarray], np.ndarray],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """A ``scipy.special`` computation as a function of a tensor.

    Parameters
    ----------
    function : Callable[[np.ndarray], np.ndarray]
        The computation on the varying argument.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        It on a float64 tensor.
    """
    return lambda x: torch.as_tensor(function(x.detach().numpy()), dtype=torch.float64)


def _real_harmonic(theta: np.ndarray) -> np.ndarray:
    """The real spherical harmonic of degree 3 and order 2 at azimuth 0.9.

    Parameters
    ----------
    theta : np.ndarray
        Polar angles.

    Returns
    -------
    np.ndarray
        ``sqrt(2) N P_3^2(cos theta) cos(2 phi)``, without the
        Condon-Shortley phase (which is one at an even order).
    """
    norm = np.sqrt(7.0 / (4.0 * np.pi) * sc.factorial(1) / sc.factorial(5))
    return np.sqrt(2.0) * norm * sc.lpmv(2, 3, np.cos(theta)) * np.cos(1.8)


#: Each numerical special function: its arguments, with ``{x}`` the one
#: the constant, the binder, and the plate vary, and that argument's
#: independent ``scipy.special`` meaning.
_SPECIAL: dict[str, tuple[tuple[str, ...], Callable[[torch.Tensor], torch.Tensor]]] = {
    "gammainc": (("2.5", "{x}"), _scipy(lambda x: sc.gammainc(2.5, x))),
    "gammaincc": (("2.5", "{x}"), _scipy(lambda x: sc.gammaincc(2.5, x))),
    "log_gammainc": (("2.5", "{x}"), _scipy(lambda x: np.log(sc.gammainc(2.5, x)))),
    "log_gammaincc": (
        ("2.5", "{x}"),
        _scipy(lambda x: np.log(sc.gammaincc(2.5, x))),
    ),
    "betainc": (("2.5", "3.5", "{x}"), _scipy(lambda x: sc.betainc(2.5, 3.5, x))),
    "betaincc": (
        ("2.5", "3.5", "{x}"),
        _scipy(lambda x: sc.betaincc(2.5, 3.5, x)),
    ),
    "log_betainc": (
        ("2.5", "3.5", "{x}"),
        _scipy(lambda x: np.log(sc.betainc(2.5, 3.5, x))),
    ),
    "log_betaincc": (
        ("2.5", "3.5", "{x}"),
        _scipy(lambda x: np.log(sc.betaincc(2.5, 3.5, x))),
    ),
    "polygamma": (("1", "{x}"), _scipy(lambda x: sc.polygamma(1, x))),
    "log_add": (("{x}", "-0.3"), _scipy(lambda x: np.logaddexp(x, -0.3))),
    "log_diff": (
        ("{x}", "-0.7"),
        _scipy(lambda x: np.log(np.exp(x) - np.exp(-0.7))),
    ),
    "log1pexp": (("{x}",), _scipy(lambda x: np.log1p(np.exp(x)))),
    "xlogy": (("{x}", "1.7"), _scipy(lambda x: sc.xlogy(x, 1.7))),
    "xlog1py": (("{x}", "0.6"), _scipy(lambda x: sc.xlog1py(x, 0.6))),
    "ndtr": (("{x}",), _scipy(sc.ndtr)),
    "ndtri": (("{x}",), _scipy(sc.ndtri)),
    "erfcx": (("{x}",), _scipy(sc.erfcx)),
    "sinc": (("{x}",), _scipy(np.sinc)),
    "finite": (("{x}",), _scipy(lambda x: np.isfinite(x).astype(np.float64))),
    "i0": (("{x}",), _scipy(sc.i0)),
    "i0e": (("{x}",), _scipy(sc.i0e)),
    "i1": (("{x}",), _scipy(sc.i1)),
    "i1e": (("{x}",), _scipy(sc.i1e)),
    "legendre": (("3", "{x}"), _scipy(lambda x: sc.eval_legendre(3, x))),
    "chebyshev_t": (("3", "{x}"), _scipy(lambda x: sc.eval_chebyt(3, x))),
    "chebyshev_u": (("3", "{x}"), _scipy(lambda x: sc.eval_chebyu(3, x))),
    "hermite": (("3", "{x}"), _scipy(lambda x: sc.eval_hermite(3, x))),
    "hermite_e": (("3", "{x}"), _scipy(lambda x: sc.eval_hermitenorm(3, x))),
    "laguerre": (
        ("3", "0.5", "{x}"),
        _scipy(lambda x: sc.eval_genlaguerre(3, 0.5, x)),
    ),
    "gegenbauer": (
        ("3", "0.75", "{x}"),
        _scipy(lambda x: sc.eval_gegenbauer(3, 0.75, x)),
    ),
    "jacobi": (
        ("3", "0.5", "1.5", "{x}"),
        _scipy(lambda x: sc.eval_jacobi(3, 0.5, 1.5, x)),
    ),
    "assoc_legendre": (("3", "2", "{x}"), _scipy(lambda x: sc.lpmv(2, 3, x))),
    "assoc_legendre_normalized": (
        ("3", "2", "{x}"),
        _scipy(
            lambda x: (
                np.sqrt(3.5 * sc.factorial(1) / sc.factorial(5)) * sc.lpmv(2, 3, x)
            )
        ),
    ),
    "sph_harm_real": (("3", "2", "{x}", "0.9"), _scipy(_real_harmonic)),
    "bernstein": (
        ("4", "2", "{x}"),
        _scipy(lambda x: 6.0 * x**2 * (1.0 - x) ** 2),
    ),
}


def _call_source(name: str, argument: str) -> str:
    """A builtin applied with ``argument`` as its varying argument.

    Parameters
    ----------
    name : str
        The builtin.
    argument : str
        QVR source of the varying argument.

    Returns
    -------
    str
        The call.
    """
    if name == "observation_status":
        return f"real(observation_status(select({argument} > 1.0, 1, 0)))"
    if name == "finite":
        return f"select(finite({argument}), 1.0, 0.0)"
    if name in _SPECIAL:
        arguments = ", ".join(
            argument if template == "{x}" else template
            for template in _SPECIAL[name][0]
        )
        return f"{name}({arguments})"
    if name in _TERNARY:
        return f"{name}({argument} > {_THRESHOLD}, {argument}, 1.0 - ({argument}))"
    if name in _COMPLEX:
        return _COMPLEX[name][0].format(x=argument)
    return (
        f"{name}({argument}, {_EXPONENT})" if name in _BINARY else f"{name}({argument})"
    )


#: The condition ``select`` reads: the constant falls below it, and the
#: binder's and the plated operand's entries fall on both sides.
_THRESHOLD = 0.43

#: The constant each builtin is applied to, inside its domain. The
#: binder adds a tenth of the step index (at most 0.2), and the plated
#: operand a tenth of an observation (within 0.07), so every argument
#: stays inside the domain. ``round`` sits on a tie, which a target
#: rounding half up or away from zero gets wrong.
_ARGUMENT: dict[str, float] = {
    "acosh": 1.5,
    "round": 2.5,
    "pow": 0.6,
    "log1mexp": -1.0,
    "observation_status": 1.0,
}
_DEFAULT_ARGUMENT = 0.4
_EXPONENT = 1.5

_STEPS = 3
_DATA: list[float] = [0.5, -0.2, 0.7]
_POINTS: list[float] = [-0.3, 0.2, 0.8]

_TARGETS: tuple[str, ...] = tuple(sorted(available_targets()))


def _argument(name: str) -> float:
    """The constant a builtin is applied to.

    Parameters
    ----------
    name : str
        The builtin.

    Returns
    -------
    float
        A value inside the builtin's domain.
    """
    return _ARGUMENT.get(name, _DEFAULT_ARGUMENT)


def _spelled(target: str) -> list[str]:
    """The builtins a target spells rather than refuses.

    Parameters
    ----------
    target : str
        A transpile target.

    Returns
    -------
    list[str]
        The builtins, sorted.
    """
    table = BUILTIN_SPELLINGS[target]
    return sorted(
        name for name in MATH_BUILTINS if not isinstance(table[name], Refusal)
    )


def _application(name: str, shift: str) -> str:
    """A builtin applied to its constant plus ``shift``.

    Parameters
    ----------
    name : str
        The builtin.
    shift : str
        QVR source added to the constant, or ``""``.

    Returns
    -------
    str
        The call.
    """
    return _call_source(name, f"{shift}{_argument(name)}")


def _source(names: list[str]) -> str:
    """A program applying each builtin to a constant, a binder, and a plate.

    One let per builtin and shape keeps each expression small, and one
    score per builtin weighs its three applications by ``mu``.

    Parameters
    ----------
    names : list[str]
        The builtins.

    Returns
    -------
    str
        QVR source.
    """
    steps: list[str] = []
    for index, name in enumerate(names):
        steps += [
            f"    let c{index} = {_application(name, '')}",
            f"    let k{index} = factor t : Step in "
            f"{_application(name, 'real(t) / 10.0 + ')}",
            f"    let v{index} = {_application(name, 'y / 10.0 + ')}",
            f"    score s{index} = mu * (c{index} + sum(k{index}) + sum(v{index}))",
        ]
    return "\n".join(
        [
            f"object Step : FinSet {_STEPS}",
            "object Val : Real 1",
            "",
            "program p : Step -> Val",
            "    let mu <- sample Normal(loc=0.0, scale=1.0)",
            "    observe y : Step <- Normal(loc=mu, scale=1.0)",
            *steps,
            "    return mu",
            "",
            "export p",
            "",
        ]
    )


def _apply(name: str, argument: torch.Tensor) -> torch.Tensor:
    """A builtin's ``torch`` meaning at ``argument``.

    Parameters
    ----------
    name : str
        The builtin.
    argument : torch.Tensor
        Its first argument.

    Returns
    -------
    torch.Tensor
        The value.
    """
    if name in _SPECIAL:
        return _SPECIAL[name][1](argument)
    if name in _BINARY:
        return _BINARY[name](argument, torch.tensor(_EXPONENT, dtype=torch.float64))
    if name in _TERNARY:
        return _TERNARY[name](argument)
    if name in _COMPLEX:
        return _COMPLEX[name][1](argument)
    return _UNARY[name](argument)


def _oracle(names: list[str], mu: float) -> float:
    """The joint at ``mu``, computed in ``torch`` without the DSL.

    Parameters
    ----------
    names : list[str]
        The builtins.
    mu : float
        The clamped latent.

    Returns
    -------
    float
        The log joint.
    """
    data = torch.tensor(_DATA, dtype=torch.float64)
    steps = torch.arange(_STEPS, dtype=torch.float64) / 10.0
    total = torch.tensor(0.0, dtype=torch.float64)
    for name in names:
        base = torch.tensor(_argument(name), dtype=torch.float64)
        total = (
            total
            + _apply(name, base)
            + _apply(name, steps + base).sum()
            + _apply(name, data / 10.0 + base).sum()
        )
    latent = torch.tensor(mu, dtype=torch.float64)
    return float(
        D.Normal(0.0, 1.0).log_prob(latent)
        + D.Normal(latent, 1.0).log_prob(data).sum()
        + latent * total
    )


def _reference(source: str, names: list[str]) -> list[float]:
    """The torch runtime's joint at each point, held to the oracle.

    Parameters
    ----------
    source : str
        The program.
    names : list[str]
        The builtins it applies.

    Returns
    -------
    list[float]
        The log joint at each point.
    """
    model = loads(source).morphism
    densities: list[float] = []
    for mu in _POINTS:
        sites = {"mu": torch.tensor([mu]), "y": torch.tensor(_DATA)}
        joint = float(model.log_joint(torch.zeros(1, 1), sites).sum())
        assert joint == pytest.approx(_oracle(names, mu), rel=1e-5)
        densities.append(joint)
    return densities


def test_every_target_settles_every_surface_builtin() -> None:
    surface = {
        builtin
        for builtin in PRIMITIVE_BUILTINS.values()
        if builtin
        not in {
            "int",
            "real",
            "string",
            "string_compare",
            "string_hash",
            "weight",
            "weight_value",
            "observation_weight",
            "scale_weight",
        }
    }
    assert set(MATH_BUILTINS) == surface
    assert (
        set(_UNARY) | set(_BINARY) | set(_TERNARY) | set(_SPECIAL) | set(_COMPLEX)
        == surface
    )
    assert set(BUILTIN_SPELLINGS) == set(_TARGETS)
    elaborated = {
        name for name, spec in BUILTIN_REGISTRY.items() if spec.qiec_form == "shape"
    }
    assert ELABORATED_BUILTINS == elaborated
    for target in _TARGETS:
        assert set(BUILTIN_SPELLINGS[target]) == surface | elaborated, target
        for name in elaborated:
            assert isinstance(BUILTIN_SPELLINGS[target][name], Elaborated), name


@pytest.mark.parametrize("target", _TARGETS)
def test_target_refuses_by_name_every_builtin_it_cannot_express(target: str) -> None:
    refused = sorted(set(MATH_BUILTINS) - set(_spelled(target)))
    for name in refused:
        with pytest.raises(
            UnsupportedConstruct, match=f"{target} cannot express {name!r}"
        ):
            transpile(parse(_source([name])), target=target)


@pytest.mark.parametrize("target", _TARGETS)
def test_target_renders_every_builtin_it_spells_in_one_program(target: str) -> None:
    # Several hundred steps: a pass that recurses once per step fails here.
    assert transpile(parse(_source(_spelled(target))), target=target)


@pytest.mark.parametrize("target", sorted(_BACKENDS_WITH_IMAGES))
def test_target_scores_every_builtin_it_spells(
    target: str, scratch: pathlib.Path
) -> None:
    names = _spelled(target)
    source = _source(names)
    image, ext, script_name = _BACKENDS_WITH_IMAGES[target]
    if not _docker.probe_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name,
        source=transpile(parse(source), target=target),
        source_ext=ext,
        points=[{"params": {"mu": mu}, "data": {"y": _DATA}} for mu in _POINTS],
        scratch=scratch / target,
        timeout=600.0,
        shapes={"mu": [], "y": [_STEPS]},
        dtypes={"mu": "float", "y": "float"},
    )
    _equivalence.assert_log_density_match(
        _reference(source, names),
        [float(value) for value in raw["log_densities"]],
        owed=_offsets.owed_offset(
            target, parse(source), transpile(parse(source), target=target)
        ),
        atol=_equivalence.adaptive_atol(n_obs=_STEPS),
        context=f"{target}@builtins",
    )


@pytest.mark.requires_probe("church")
def test_church_scores_every_builtin_it_spells(scratch: pathlib.Path) -> None:
    names = _spelled("church")
    source = _source(names)
    result = ChurchProbe().evaluate(
        transpile(parse(source), target="church"),
        "builtins",
        [_protocol.Point(params={"mu": mu}, data={"y": list(_DATA)}) for mu in _POINTS],
        scratch=scratch / "church",
    )
    _equivalence.assert_log_density_match(
        _reference(source, names),
        result.log_densities,
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=_STEPS),
        context="church@builtins",
    )


def _computation_source(names: list[str]) -> str:
    """A program calling one named computation per builtin.

    Each computation branches, so the planner keeps it a function of
    its own rather than inlining its body: Stan renders it in the
    `functions` block, whose builtins are spelled by the same table.

    Parameters
    ----------
    names : list[str]
        The builtins.

    Returns
    -------
    str
        QVR source scoring ``mu`` times each computation's value at the
        builtin's constant.
    """
    lines = [f"object Step : FinSet {_STEPS}", "object Val : Real 1", ""]
    for index, name in enumerate(names):
        body = _call_source(name, "x")
        lines += [
            f"define f{index}(x : Real) : Real !{{}} =",
            "    if x < -100.0 then",
            "        return 0.0",
            "    else",
            f"        return {body}",
            "",
        ]
    lines += [
        "program p : Step -> Val",
        "    let mu <- sample Normal(loc=0.0, scale=1.0)",
        "    observe y : Step <- Normal(loc=mu, scale=1.0)",
    ]
    for index, name in enumerate(names):
        lines += [
            f"    let c{index} <- f{index}({_argument(name)})",
            f"    score s{index} = mu * c{index}",
        ]
    return "\n".join([*lines, "    return mu", "", "export p", ""])


def _computation_oracle(names: list[str], mu: float) -> float:
    """The joint of `_computation_source` at ``mu``, computed in ``torch``.

    Parameters
    ----------
    names : list[str]
        The builtins.
    mu : float
        The clamped latent.

    Returns
    -------
    float
        The log joint.
    """
    total = sum(
        float(_apply(name, torch.tensor(_argument(name), dtype=torch.float64)))
        for name in names
    )
    latent = torch.tensor(mu, dtype=torch.float64)
    data = torch.tensor(_DATA, dtype=torch.float64)
    return float(
        D.Normal(0.0, 1.0).log_prob(latent)
        + D.Normal(latent, 1.0).log_prob(data).sum()
        + latent * total
    )


def test_stan_scores_every_builtin_a_named_computation_applies(
    scratch: pathlib.Path,
) -> None:
    names = [
        name
        for name in _spelled("stan")
        if name not in PRIMITIVES
        or capabilities_for_target("stan").supports(PRIMITIVES[name].capability)
    ]
    source = _computation_source(names)
    rendered = transpile(parse(source), target="stan")
    assert b"functions {" in rendered and b"round(" not in rendered
    model = loads(source).morphism
    reference: list[float] = []
    for mu in _POINTS:
        sites = {"mu": torch.tensor([mu]), "y": torch.tensor(_DATA)}
        joint = float(model.log_joint(torch.zeros(1, 1), sites).sum())
        assert joint == pytest.approx(_computation_oracle(names, mu), rel=1e-5)
        reference.append(joint)
    image, ext, script_name = _BACKENDS_WITH_IMAGES["stan"]
    if not _docker.probe_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name,
        source=rendered,
        source_ext=ext,
        points=[{"params": {"mu": mu}, "data": {"y": _DATA}} for mu in _POINTS],
        scratch=scratch / "stan-computations",
        timeout=600.0,
        shapes={"mu": [], "y": [_STEPS]},
        dtypes={"mu": "float", "y": "float"},
    )
    _equivalence.assert_log_density_match(
        reference,
        [float(value) for value in raw["log_densities"]],
        # The two sites are normalized Normals and every called function
        # is pure. The independent oracle includes all the score terms.
        owed=0.0,
        atol=_equivalence.adaptive_atol(n_obs=_STEPS),
        context="stan@computation-builtins",
    )
