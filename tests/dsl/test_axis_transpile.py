"""Axis kernels render through each target's declared spelling or refuse.

Every kernel of the axis catalogue is called in a program that every
target is asked to transpile. A target with a declared native spelling
renders the call with the spelling's path, its keywords for the axis and
other options, and its constants; any other target refuses by the
kernel's declaration, naming the kernel. A kernel declared the identity on
entries renders as its operand on every target. The Pyro rendering of the axis
forms is executed, and each let it computes is held to the QVR reference
machine.
"""

from __future__ import annotations

import re

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelNative, KernelRefused
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile._builtin_spellings import KEYWORD_CALL_TARGETS

_TRANSPILED = """
object Resp : FinSet 3

family Measurement : Type = Real

program model(x : Real[Fin 2, Fin 3], v : Real[Fin 3], i : Int[Fin 2, Fin 3], s : Int[Fin 3]) : Resp -> Measurement
    let scale <- sample HalfNormal(scale=1.0)
    let t = scale * x
    let r = {expr}
    let m = {use}
    observe y : Resp <- Normal(loc=m, scale=0.5)
    return y

export model
"""

_ROW = "r"
_COLUMNS = "r[0]"
_SCALAR = "r * v"

#: A call of each axis kernel on the program's operands, and the response
#: mean read from its result ``r``.
_CALLS = {
    "sum_axis": ("sum(t, axis=0)", _ROW),
    "prod_axis": ("prod(t, axis=0)", _ROW),
    "mean_axis": ("mean(t, axis=0)", _ROW),
    "max_axis": ("max(t, axis=0)", _ROW),
    "min_axis": ("min(t, axis=0)", _ROW),
    "logsumexp_axis": ("logsumexp(t, axis=0)", _ROW),
    "var": ("var(t, axis=0)", _ROW),
    "std": ("std(t, axis=0)", _ROW),
    "amax": ("amax(t, axis=0)", _ROW),
    "amin": ("amin(t, axis=0)", _ROW),
    "argmax": ("int(argmax(t, axis=0))", "real(r)"),
    "argmin": ("int(argmin(t, axis=0))", "real(r)"),
    "median": ("median(t, axis=0)", _ROW),
    "cumsum_axis": ("cumsum(t, axis=0)", _COLUMNS),
    "cumprod": ("cumprod(t, axis=0)", _COLUMNS),
    "cummax": ("cummax(t, axis=0)", _COLUMNS),
    "cummin": ("cummin(t, axis=0)", _COLUMNS),
    "flip": ("flip(t, axis=0)", _COLUMNS),
    "sort_axis": ("sort(t, axis=0, descending=true)", _COLUMNS),
    "argsort": ("int(argsort(t, axis=0))", "real(r[0])"),
    "softmax_axis": ("softmax(t, axis=0)", _COLUMNS),
    "softmin": ("softmin(t, axis=0)", _COLUMNS),
    "log_softmax_axis": ("log_softmax(t, axis=0)", _COLUMNS),
    "normalize_axis": ("normalize(t, axis=0)", _COLUMNS),
    "glu": ("glu(t, axis=0)", _COLUMNS),
    "pairwise_slope_medians": ("pairwise_slope_medians(v, t[0])", _ROW),
    "quantile": ("quantile(t, 0.25, axis=0)", _ROW),
    "topk": ("topk(t, k=1, axis=0)", "r.values[0]"),
    "gather": ("gather(t, i, axis=0)", _COLUMNS),
    "scatter_add": ("scatter_add(t, i, t, axis=0)", _COLUMNS),
    "segment_sum": ("segment_sum(t, s, count=3)", _COLUMNS),
    "segment_max": ("segment_max(t, s, count=3)", _COLUMNS),
    "segment_min": ("segment_min(t, s, count=3)", _COLUMNS),
    "window": ("slice(t, 1, 2, axis=1)", "reindex_axis[Fin 3](concat(r[0], [1.0]))"),
    "concat_axis": ("reindex_axis[Fin 4](concat(t, t, axis=0), axis=0)", _COLUMNS),
    "interpolate": ('interpolate(t, [[0.5, 1.5]], padding="border")', "r[0] * v"),
    "compact": ("compact(t[0] > 0.0, v, capacity=3)", "r.values"),
    "runs": ("runs(s, capacity=3)", "real(r.lengths)"),
}


def test_every_axis_kernel_has_a_transpile_case() -> None:
    assert set(_CALLS) == {
        name for name, spec in TENSOR_KERNELS.items() if spec.family == "axis"
    }


def _rendered(output: object) -> str:
    text = (
        output if isinstance(output, str | bytes) else getattr(output, "source", output)
    )
    return text.decode() if isinstance(text, bytes) else str(text)


def _program(name: str) -> str:
    call, use = _CALLS[name]
    return _TRANSPILED.replace("{expr}", call).replace("{use}", use)


def test_every_case_checks() -> None:
    for name in _CALLS:
        loads(_program(name))


@pytest.mark.parametrize("target", sorted(available_targets()))
@pytest.mark.parametrize("name", sorted(_CALLS))
def test_each_target_renders_a_declared_spelling_or_refuses_by_declaration(
    name: str, target: str
) -> None:
    module = parse(_program(name))
    spec = TENSOR_KERNELS[name]
    if spec.identity:
        rendered = _rendered(transpile(module, target=target))
        assert name not in rendered
        return
    spelling = spec.spelling(target)
    if isinstance(spelling, KernelNative) and (
        target in KEYWORD_CALL_TARGETS
        or not (spelling.keywords or spelling.constants or spec.outputs)
    ):
        rendered = _rendered(transpile(module, target=target))
        assert ".".join(spelling.path) in rendered
        if spelling.import_path:
            assert ".".join(spelling.import_path) in rendered
        keywords = dict(spelling.keywords)
        if "axis" in keywords:
            value = "[-2]" if "axis" in spelling.sequences else "-2"
            assert re.search(rf"{keywords['axis']}\s*=\s*{re.escape(value)}", rendered)
        for keyword, constant in spelling.constants:
            assert re.search(rf"{keyword}\s*=\s*{re.escape(str(constant))}", rendered)
        return
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(module, target=target)
    assert any(f"let-expr:builtin:{name}:" in kind for kind in refusal.value.kinds), (
        refusal.value.kinds
    )
    if isinstance(spelling, KernelRefused):
        assert any(spelling.reason in kind for kind in refusal.value.kinds)


def test_a_keyword_spelling_refuses_a_positional_target() -> None:
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(_program("sum_axis")), target="stan")
    assert any("let-expr:builtin:sum_axis:" in kind for kind in refusal.value.kinds)


_X = ((0.4, -1.2, 0.7), (1.1, 0.3, -0.5))
_V = (0.2, -0.3, 0.5)
_I = ((1, 0, 1), (0, 0, 1))
_S = (2, 0, 2)
_Y = (0.3, -0.1, 0.8)
_SCALE = 1.3

_INT_RESULTS = frozenset({"argmax", "argmin", "argsort"})

_PYRO_KERNELS = sorted(
    name
    for name in _CALLS
    if isinstance(TENSOR_KERNELS[name].spelling("pyro"), KernelNative)
)


@pytest.mark.parametrize("name", _PYRO_KERNELS)
def test_the_rendered_pyro_model_scores_as_the_reference_machine(name: str) -> None:
    pyro = pytest.importorskip("pyro")
    source = _program(name)
    namespace: dict[str, object] = {}
    exec(_rendered(transpile(parse(source), target="pyro")), namespace)
    model = namespace["model"]
    assert callable(model)
    conditioned = pyro.poutine.condition(
        model, data={"scale": torch.tensor(_SCALE, dtype=torch.float64)}
    )
    recorded = pyro.poutine.trace(conditioned).get_trace(
        torch.tensor(_X, dtype=torch.float64),
        torch.tensor(_V, dtype=torch.float64),
        torch.tensor(_I),
        torch.tensor(_S),
        y=torch.tensor(_Y, dtype=torch.float64),
    )
    reference = loads(source).run(
        "model", _X, _V, _I, _S, data={"y": _Y}, sites={"scale": _SCALE}, seed=0
    )
    assert reference.log_joint is not None
    # Pyro reads an Int result as a real through ``1.0 * r``, a tensor of
    # torch's single-precision default, so the joint is held to a few
    # float32 ulps there and to double precision elsewhere.
    tolerance = 2.0**-20 if name in _INT_RESULTS else 1e-10
    assert float(recorded.log_prob_sum()) == pytest.approx(
        float(reference.log_joint), rel=tolerance
    )
