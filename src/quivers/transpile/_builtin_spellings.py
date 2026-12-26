"""Each target's spelling of every surface math builtin.

A let expression applies a math builtin (``exp``, ``erf``, ``gelu``, ...)
by its QVR name, and no target spells every one of them under that
name: Stan writes the logistic sigmoid ``inv_logit``, JAGS has no
``floor``, Chez Scheme no ``erf``, and WebPPL's own ``tanh`` acts on
tensors rather than numbers. This module holds one table, keyed by
target, that settles each builtin for each target in one of four ways:

* [`NativeCall`][quivers.transpile._builtin_spellings.NativeCall]: the
  target calls a function of its own, named by a dotted path.
* [`ClosedForm`][quivers.transpile._builtin_spellings.ClosedForm]: the
  builtin is written in terms of arithmetic and other builtins, each of
  which the same table spells in turn.
* [`Dedicated`][quivers.transpile._builtin_spellings.Dedicated]: the
  target's renderer spells the builtin with code of its own (the
  pointwise ``max`` / ``min`` / ``pow``, whose spelling depends on the
  operands).
* [`Refusal`][quivers.transpile._builtin_spellings.Refusal]: the
  target cannot express the builtin, and rendering it raises
  [`UnsupportedConstruct`][quivers.transpile._api.UnsupportedConstruct]
  naming the builtin and the target.
* [`Elaborated`][quivers.transpile._builtin_spellings.Elaborated]: the
  checked elaboration writes the builtin in terms of selections, tensor
  literals, comprehensions, and other builtins before any plan is
  drawn (``concat``, ``slice``, ``matmul``, ``layer_norm``, ``rms_norm``),
  so no renderer meets the call and the
  target spells what it was written in.

Every target's table has an entry for every surface builtin, so adding
a builtin to the registry forces a decision for every target. The
planner expands closed forms and raises refusals before any renderer
reads the expression ([`spell_builtin`][quivers.transpile._builtin_spellings.spell_builtin]),
and a renderer asks [`native_path`][quivers.transpile._builtin_spellings.native_path]
for the name it emits.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TYPE_CHECKING

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprImaginary,
    LetExprList,
    LetExprLiteral,
    LetExprString,
    LetExprNode,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.dsl.ast_nodes.let_expressions import LetBinaryOperator
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY
from quivers.qiec.primitives import NUMERICAL_SPECIAL_FUNCTIONS
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import HostOption, KernelNative, KernelRefused
from quivers.transpile._api import UnsupportedConstruct

if TYPE_CHECKING:
    from quivers.transpile.ir import IRNode


#: The pointwise math builtins a let expression may apply: every scalar
#: primitive of the builtin registry except conversions, string
#: operations, and checked weight operations.
#: These use canonical QIEC runtime terms.
MATH_BUILTINS: Mapping[str, int] = {
    name: max(spec.qiec_arities)
    for name, spec in sorted(BUILTIN_REGISTRY.items())
    if spec.qiec_form == "primitive"
    and name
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


#: The builtins the checked elaboration writes out before planning:
#: every builtin of the registry that rebuilds the last axis of its
#: arguments.
ELABORATED_BUILTINS: frozenset[str] = frozenset(
    name for name, spec in BUILTIN_REGISTRY.items() if spec.qiec_form == "shape"
)


#: The planner's target-neutral lowering, which no renderer reads: it
#: keeps every builtin under its QVR name.
NEUTRAL_TARGET = "ir"

#: The compiled runtime, which reads let expressions under their QVR
#: names, as the source writes them.
RUNTIME_TARGET = "runtime"


class BuiltinSpelling(dx.TaggedUnion, discriminator="kind"):
    """How one target spells one math builtin."""


class NativeCall(BuiltinSpelling):
    """A call to a function the target provides.

    Parameters
    ----------
    path
        The function's dotted path, outermost name first.
    import_path
        A module the call needs imported, or ``()`` when the path is in
        scope already.
    import_alias
        The alias ``import_path`` is imported under.
    kind
        The discriminator; always ``"native"``.
    """

    path: tuple[str, ...]
    import_path: tuple[str, ...] = ()
    import_alias: str = ""
    kind: Literal["native"] = "native"


class ClosedForm(BuiltinSpelling):
    """The builtin written in terms of arithmetic and other builtins.

    Parameters
    ----------
    body
        The definition, reading its arguments as the variables
        ``__arg0``, ``__arg1``, and ``__arg2``. A call to a math builtin inside it is
        spelled by the same target's table in turn; a call to any other
        name is a function of the target's own.
    kind
        The discriminator; always ``"closed_form"``.
    """

    body: LetExprNode
    kind: Literal["closed_form"] = "closed_form"


class Dedicated(BuiltinSpelling):
    """The target's renderer spells the builtin with code of its own.

    Parameters
    ----------
    reason
        What the renderer does and why a fixed name does not suffice.
    kind
        The discriminator; always ``"dedicated"``.
    """

    reason: str
    kind: Literal["dedicated"] = "dedicated"


class Elaborated(BuiltinSpelling):
    """The checked elaboration writes the builtin out before planning.

    Parameters
    ----------
    reason
        What the builtin is written in, which the target spells.
    kind
        The discriminator; always ``"elaborated"``.
    """

    reason: str
    kind: Literal["elaborated"] = "elaborated"


class Refusal(BuiltinSpelling):
    """The target cannot express the builtin.

    Parameters
    ----------
    reason
        Why not, quoted in the diagnostic.
    kind
        The discriminator; always ``"refusal"``.
    """

    reason: str
    kind: Literal["refusal"] = "refusal"


# ---------------------------------------------------------------------------
# Template construction
# ---------------------------------------------------------------------------

_X = LetExprVar(name="__arg0")
_Y = LetExprVar(name="__arg1")
_Z = LetExprVar(name="__arg2")


def _lit(value: float) -> LetExprLiteral:
    return LetExprLiteral(value=value)


def _call(func: str, *args: LetExprNode) -> LetExprCall:
    return LetExprCall(func=func, args=args)


def _op(op: LetBinaryOperator, left: LetExprNode, right: LetExprNode) -> LetExprBinOp:
    return LetExprBinOp(op=op, left=left, right=right)


def _neg(operand: LetExprNode) -> LetExprUnaryOp:
    return LetExprUnaryOp(operand=operand)


def _native(*path: str) -> NativeCall:
    return NativeCall(path=path)


def _form(body: LetExprNode) -> ClosedForm:
    return ClosedForm(body=body)


_SQRT_HALF = 0.7071067811865476
_LN2 = 0.6931471805599453
_LN10 = 2.302585092994046
_SELU_SCALE = 1.0507009873554804934193349852946
_SELU_ALPHA = 1.6732632423543772848170429916717


def _half_even(floor_name: str, step_name: str) -> LetExprNode:
    """Round half to even from a floor and a step function.

    ``r = floor(x + 0.5)`` rounds a tie up; the tie is the case
    ``x + 0.5 - r == 0``, which ``step(-(x + 0.5 - r))`` detects for a
    step that is one at zero, and an odd ``r`` there moves down by one:
    ``r - tie * (r - 2 * floor(r / 2))``.
    """
    shifted = _op("+", _X, _lit(0.5))
    up = _call(floor_name, shifted)
    tie = _call(step_name, _neg(_op("-", shifted, up)))
    parity = _op(
        "-", up, _op("*", _lit(2.0), _call(floor_name, _op("/", up, _lit(2.0))))
    )
    return _op("-", up, _op("*", tie, parity))


#: Definitions in terms of other builtins, shared by every target that
#: lacks a function of its own for the builtin.
_COMMON_FORMS: dict[str, LetExprNode] = {
    "reciprocal": _op("/", _lit(1.0), _X),
    "square": _op("*", _X, _X),
    "rsqrt": _op("/", _lit(1.0), _call("sqrt", _X)),
    "expm1": _op("-", _call("exp", _X), _lit(1.0)),
    "log1p": _call("log", _op("+", _lit(1.0), _X)),
    "log2": _op("/", _call("log", _X), _lit(_LN2)),
    "log10": _op("/", _call("log", _X), _lit(_LN10)),
    "sinh": _op("/", _op("-", _call("exp", _X), _call("exp", _neg(_X))), _lit(2.0)),
    "cosh": _op("/", _op("+", _call("exp", _X), _call("exp", _neg(_X))), _lit(2.0)),
    # `1 - 2 / (exp(2x) + 1)` stays finite where `sinh / cosh` overflows.
    "tanh": _op(
        "-",
        _lit(1.0),
        _op("/", _lit(2.0), _op("+", _call("exp", _op("*", _lit(2.0), _X)), _lit(1.0))),
    ),
    "asinh": _call(
        "log", _op("+", _X, _call("sqrt", _op("+", _op("*", _X, _X), _lit(1.0))))
    ),
    "acosh": _call(
        "log", _op("+", _X, _call("sqrt", _op("-", _op("*", _X, _X), _lit(1.0))))
    ),
    "atanh": _op(
        "*",
        _lit(0.5),
        _call("log", _op("/", _op("+", _lit(1.0), _X), _op("-", _lit(1.0), _X))),
    ),
    "ceil": _neg(_call("floor", _neg(_X))),
    "erfc": _op("-", _lit(1.0), _call("erf", _X)),
    "sigmoid": _op("/", _lit(1.0), _op("+", _lit(1.0), _call("exp", _neg(_X)))),
    # `max(x, 0) + log1p(exp(-|x|))` is `log(1 + exp(x))` without overflow.
    "softplus": _op(
        "+",
        _call("max", _X, _lit(0.0)),
        _call("log1p", _call("exp", _neg(_call("abs", _X)))),
    ),
    "logsigmoid": _op(
        "-",
        _call("min", _X, _lit(0.0)),
        _call("log1p", _call("exp", _neg(_call("abs", _X)))),
    ),
    "relu": _call("max", _X, _lit(0.0)),
    "relu6": _call("min", _call("max", _X, _lit(0.0)), _lit(6.0)),
    "elu": _op(
        "+", _call("max", _X, _lit(0.0)), _call("min", _call("expm1", _X), _lit(0.0))
    ),
    "selu": _op(
        "*",
        _lit(_SELU_SCALE),
        _op(
            "+",
            _call("max", _X, _lit(0.0)),
            _op("*", _lit(_SELU_ALPHA), _call("min", _call("expm1", _X), _lit(0.0))),
        ),
    ),
    "silu": _op("*", _X, _call("sigmoid", _X)),
    "mish": _op("*", _X, _call("tanh", _call("softplus", _X))),
    "softsign": _op("/", _X, _op("+", _lit(1.0), _call("abs", _X))),
    # The exact GELU, `x * Phi(x)`, which is what the reference computes.
    "gelu": _op(
        "*",
        _op("*", _lit(0.5), _X),
        _op("+", _lit(1.0), _call("erf", _op("*", _X, _lit(_SQRT_HALF)))),
    ),
}


def _common(*names: str) -> dict[str, BuiltinSpelling]:
    return {name: _form(_COMMON_FORMS[name]) for name in names}


def _same_name(*names: str) -> dict[str, BuiltinSpelling]:
    return {name: _native(name) for name in names}


def _refuse(reason: str, *names: str) -> dict[str, BuiltinSpelling]:
    return {name: Refusal(reason=reason) for name in names}


_ACTIVATIONS = ("relu", "relu6", "elu", "selu", "silu", "mish", "softsign", "gelu")


# ---------------------------------------------------------------------------
# Python-family targets
# ---------------------------------------------------------------------------

_JAX_SPECIAL = (("jax", "scipy", "special"), "jsp")
_JAX_NN = (("jax", "nn"), "jnn")


def _imported(module: tuple[tuple[str, ...], str], name: str) -> NativeCall:
    path, alias = module
    return NativeCall(path=(alias, name), import_path=path, import_alias=alias)


_TORCH_FUNCTIONAL = (
    "relu",
    "relu6",
    "elu",
    "selu",
    "gelu",
    "silu",
    "mish",
    "softplus",
    "logsigmoid",
    "softsign",
)

_PYRO: dict[str, BuiltinSpelling] = {
    **{
        name: _native("torch", name)
        for name in MATH_BUILTINS
        if name not in _TORCH_FUNCTIONAL and name not in {"max", "min", "pow"}
    },
    **{name: _native("torch", "nn", "functional", name) for name in _TORCH_FUNCTIONAL},
    "max": _native("torch", "maximum"),
    "min": _native("torch", "minimum"),
    "pow": _native("torch", "pow"),
    "select": _native("torch", "where"),
}

_NUMPYRO: dict[str, BuiltinSpelling] = {
    **{
        name: _native("jnp", name)
        for name in (
            "exp",
            "expm1",
            "log",
            "log1p",
            "log2",
            "log10",
            "sqrt",
            "square",
            "abs",
            "sign",
            "reciprocal",
            "sin",
            "cos",
            "tan",
            "sinh",
            "cosh",
            "floor",
            "ceil",
            "round",
            "trunc",
            "tanh",
        )
    },
    "asin": _native("jnp", "arcsin"),
    "acos": _native("jnp", "arccos"),
    "atan": _native("jnp", "arctan"),
    "asinh": _native("jnp", "arcsinh"),
    "acosh": _native("jnp", "arccosh"),
    "atanh": _native("jnp", "arctanh"),
    "erf": _imported(_JAX_SPECIAL, "erf"),
    "erfc": _imported(_JAX_SPECIAL, "erfc"),
    "erfinv": _imported(_JAX_SPECIAL, "erfinv"),
    "lgamma": _imported(_JAX_SPECIAL, "gammaln"),
    "digamma": _imported(_JAX_SPECIAL, "digamma"),
    "sigmoid": _imported(_JAX_NN, "sigmoid"),
    "relu": _imported(_JAX_NN, "relu"),
    "elu": _imported(_JAX_NN, "elu"),
    "selu": _imported(_JAX_NN, "selu"),
    # `jax.nn.gelu` defaults to the tanh approximation; the exact form
    # is written out instead.
    **_common("gelu", "relu6", "mish", "rsqrt"),
    "silu": _imported(_JAX_NN, "silu"),
    "softplus": _imported(_JAX_NN, "softplus"),
    "logsigmoid": _imported(_JAX_NN, "log_sigmoid"),
    "softsign": _imported(_JAX_NN, "soft_sign"),
    "max": _native("jnp", "maximum"),
    "min": _native("jnp", "minimum"),
    "pow": _native("jnp", "power"),
    "select": _native("jnp", "where"),
}


def _pmath(name: str) -> NativeCall:
    return _native("pymc", "math", name)


def _pt(name: str) -> NativeCall:
    return _native("pymc", "pytensorf", "pt", name)


_PYMC: dict[str, BuiltinSpelling] = {
    **{
        name: _pmath(name)
        for name in (
            "exp",
            "expm1",
            "log",
            "log1p",
            "log2",
            "log10",
            "sqrt",
            "abs",
            "sin",
            "cos",
            "tan",
            "sinh",
            "cosh",
            "tanh",
            "floor",
            "ceil",
            "erf",
            "erfc",
            "erfinv",
            "sigmoid",
            "softplus",
        )
    },
    "asin": _pt("arcsin"),
    "acos": _pt("arccos"),
    "atan": _pt("arctan"),
    "asinh": _pt("arcsinh"),
    "acosh": _pt("arccosh"),
    "atanh": _pt("arctanh"),
    "lgamma": _pt("gammaln"),
    "digamma": _pt("psi"),
    "reciprocal": _pt("reciprocal"),
    "square": _pt("sqr"),
    "sign": _pt("sign"),
    "trunc": _pt("trunc"),
    "round": _pt("round_half_to_even"),
    **_common("rsqrt", "logsigmoid", *_ACTIVATIONS),
    "max": _pmath("maximum"),
    "min": _pmath("minimum"),
    "pow": _pt("pow"),
    "select": _native("_qvr_select"),
}


def _tfmath(name: str) -> NativeCall:
    return _native("tf", "math", name)


def _tfnn(name: str) -> NativeCall:
    return _native("tf", "nn", name)


_EDWARD2: dict[str, BuiltinSpelling] = {
    **{
        name: _tfmath(name)
        for name in (
            "exp",
            "expm1",
            "log",
            "log1p",
            "sqrt",
            "rsqrt",
            "square",
            "abs",
            "sign",
            "reciprocal",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "asinh",
            "acosh",
            "atanh",
            "floor",
            "ceil",
            "round",
            "tanh",
            "sigmoid",
            "erf",
            "erfc",
            "erfinv",
            "lgamma",
            "digamma",
        )
    },
    "logsigmoid": _tfmath("log_sigmoid"),
    **{
        name: _tfnn(name)
        for name in ("relu", "elu", "selu", "gelu", "silu", "softplus", "softsign")
    },
    **_common("log2", "log10", "relu6", "mish"),
    # TensorFlow's `trunc` is `tf.truncatediv`'s cousin for integers; a
    # real truncates as the sign times the floor of the magnitude.
    "trunc": _form(_op("*", _call("sign", _X), _call("floor", _call("abs", _X)))),
    "max": _tfmath("maximum"),
    "min": _tfmath("minimum"),
    "pow": _tfmath("pow"),
    "select": _native("tf", "where"),
}


# ---------------------------------------------------------------------------
# Stan
# ---------------------------------------------------------------------------

_STAN: dict[str, BuiltinSpelling] = {
    **_same_name(
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "ceil",
        "cos",
        "cosh",
        "digamma",
        "erf",
        "erfc",
        "exp",
        "expm1",
        "floor",
        "lgamma",
        "log",
        "log10",
        "log1p",
        "log2",
        "sin",
        "sinh",
        "sqrt",
        "square",
        "tan",
        "tanh",
        "trunc",
        "pow",
    ),
    "sigmoid": _native("inv_logit"),
    "logsigmoid": _native("log_inv_logit"),
    "softplus": _native("log1p_exp"),
    "reciprocal": _native("inv"),
    "rsqrt": _native("inv_sqrt"),
    # `erfinv(y) = inv_Phi((y + 1) / 2) / sqrt(2)`.
    "erfinv": _form(
        _op(
            "*",
            _call("inv_Phi", _op("/", _op("+", _X, _lit(1.0)), _lit(2.0))),
            _lit(_SQRT_HALF),
        )
    ),
    # Stan's `round` rounds a tie away from zero; the reference rounds
    # it to even. Stan's `step` is one at zero.
    "round": _form(_half_even("floor", "step")),
    "sign": _form(_op("-", _call("step", _X), _call("step", _neg(_X)))),
    **_common(*_ACTIVATIONS),
    "max": Dedicated(reason="`max` of two integers, `fmax` of reals"),
    "min": Dedicated(reason="`min` of two integers, `fmin` of reals"),
    "select": Dedicated(reason="the conditional operator `c ? a : b`"),
}


# ---------------------------------------------------------------------------
# Julia (Turing, Gen)
# ---------------------------------------------------------------------------


def _julia(root: str) -> dict[str, BuiltinSpelling]:
    special = (root, "Distributions", "SpecialFunctions")
    return {
        **{
            name: _native("_qvr_" + name)
            for name in (
                "log_probability",
                "log1mexp",
                "log_ndtr",
                "positive_parameter",
                "observation_status",
                "interval_upper",
            )
        },
        **_same_name(
            "abs",
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atanh",
            "ceil",
            "cos",
            "cosh",
            "exp",
            "expm1",
            "floor",
            "log",
            "log10",
            "log1p",
            "log2",
            "sign",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "trunc",
        ),
        # Julia's `round` rounds a tie to even, as the reference does.
        "round": _native("round"),
        "erf": _native(*special, "erf"),
        "erfc": _native(*special, "erfc"),
        "erfinv": _native(*special, "erfinv"),
        "digamma": _native(*special, "digamma"),
        # `logabsgamma` returns the log magnitude and the sign.
        "lgamma": _form(_call("first", _call(".".join((*special, "logabsgamma")), _X))),
        "square": _form(_COMMON_FORMS["square"]),
        "reciprocal": _native("inv"),
        "rsqrt": _form(_COMMON_FORMS["rsqrt"]),
        **_common("sigmoid", "softplus", "logsigmoid", *_ACTIVATIONS),
        "pow": Dedicated(reason="the broadcast power `.^`"),
        "max": Dedicated(reason="the broadcast `max.(a, b)`"),
        "min": Dedicated(reason="the broadcast `min.(a, b)`"),
        "select": Dedicated(reason="the broadcast `ifelse.(c, a, b)`"),
        **_julia_special(special),
    }


# ---------------------------------------------------------------------------
# WebPPL
# ---------------------------------------------------------------------------

#: Builtins the WebPPL runtime defines as elementwise globals, under the
#: QVR name prefixed by `_qvr_`, except the ones it has always defined
#: under the bare name.
WEBPPL_RUNTIME_BUILTINS: frozenset[str] = frozenset(
    {
        "log_probability",
        "log1mexp",
        "log_ndtr",
        "positive_parameter",
        "observation_status",
        "interval_upper",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "ceil",
        "cos",
        "cosh",
        "digamma",
        "erf",
        "erfc",
        "erfinv",
        "expm1",
        "floor",
        "lgamma",
        "log10",
        "log1p",
        "log2",
        "round",
        "select",
        "sign",
        "sin",
        "sinh",
        "tan",
        "tanh",
        "trunc",
    }
)

_WEBPPL: dict[str, BuiltinSpelling] = {
    **{name: _native(f"_qvr_{name}") for name in WEBPPL_RUNTIME_BUILTINS},
    **_same_name("exp", "log", "sqrt", "abs", "sigmoid", "max", "min", "pow"),
    **_common("square", "reciprocal", "rsqrt", "softplus", "logsigmoid", *_ACTIVATIONS),
}


# ---------------------------------------------------------------------------
# Church (Chez Scheme)
# ---------------------------------------------------------------------------

#: Builtins the Church runtime defines as elementwise procedures, under
#: the QVR name prefixed by `qvr-`.
CHURCH_RUNTIME_BUILTINS: frozenset[str] = frozenset(
    {
        "log_probability",
        "log1mexp",
        "log_ndtr",
        "positive_parameter",
        "observation_status",
        "interval_upper",
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "ceil",
        "cos",
        "cosh",
        "digamma",
        "erf",
        "erfc",
        "erfinv",
        "exp",
        "expm1",
        "floor",
        "lgamma",
        "log",
        "log10",
        "log1p",
        "log2",
        "round",
        "sign",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "max",
        "min",
        "pow",
        "select",
    }
)

_CHURCH: dict[str, BuiltinSpelling] = {
    **{name: _native(f"qvr-{name}") for name in CHURCH_RUNTIME_BUILTINS},
    **_common(
        "square",
        "reciprocal",
        "rsqrt",
        "sigmoid",
        "softplus",
        "logsigmoid",
        *_ACTIVATIONS,
    ),
}


# ---------------------------------------------------------------------------
# BUGS / JAGS
# ---------------------------------------------------------------------------

_BUGS_FLOOR = _op(
    "-",
    _call("trunc", _X),
    _op(
        "*",
        _call("step", _neg(_X)),
        _op("-", _lit(1.0), _call("equals", _X, _call("trunc", _X))),
    ),
)

_BUGS: dict[str, BuiltinSpelling] = {
    **_same_name(
        "abs",
        "cos",
        "cosh",
        "exp",
        "log",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "pow",
        "max",
        "min",
    ),
    "acos": _native("arccos"),
    "acosh": _native("arccosh"),
    "asin": _native("arcsin"),
    "asinh": _native("arcsinh"),
    "atan": _native("arctan"),
    "atanh": _native("arctanh"),
    "sigmoid": _native("ilogit"),
    "lgamma": _native("loggam"),
    # `step` is one at zero, so `trunc(x) - 1` exactly when `x` is a
    # negative non-integer.
    "floor": _form(_BUGS_FLOOR),
    # BUGS / JAGS `round` rounds a tie up.
    "round": _form(_half_even("floor", "step")),
    "sign": _form(_op("-", _call("step", _X), _call("step", _neg(_X)))),
    # `erf(x) = 2 Phi(x sqrt 2) - 1`, through the normal CDF `phi`.
    "erf": _form(
        _op(
            "-",
            _op("*", _lit(2.0), _call("phi", _op("/", _X, _lit(_SQRT_HALF)))),
            _lit(1.0),
        )
    ),
    "erfc": _form(
        _op("*", _lit(2.0), _call("phi", _neg(_op("/", _X, _lit(_SQRT_HALF)))))
    ),
    "erfinv": _form(
        _op(
            "*",
            _call("probit", _op("/", _op("+", _X, _lit(1.0)), _lit(2.0))),
            _lit(_SQRT_HALF),
        )
    ),
    **_refuse("BUGS and JAGS have no digamma function", "digamma"),
    # OpenBUGS has no conditional function; `b + c * (a - b)` is `select`
    # wherever both branches are finite.
    "select": _form(_op("+", _Z, _op("*", _X, _op("-", _Y, _Z)))),
    **_common(
        "ceil",
        "expm1",
        "log1p",
        "log2",
        "log10",
        "square",
        "reciprocal",
        "rsqrt",
        "softplus",
        "logsigmoid",
        *_ACTIVATIONS,
    ),
}


# ---------------------------------------------------------------------------
# Numerical special functions
# ---------------------------------------------------------------------------

_PI = 3.141592653589793
_SQRT_TWO = 1.4142135623730951


def _int(value: int) -> LetExprLiteral:
    return LetExprLiteral(value=value, integral=True)


def _select(
    condition: LetExprNode, then: LetExprNode, otherwise: LetExprNode
) -> LetExprCall:
    return _call("select", condition, then, otherwise)


#: Definitions of the numerical special functions in terms of other
#: builtins, shared by every target that lacks a function of its own.
_SPECIAL_FORMS: dict[str, LetExprNode] = {
    # Equal arguments, both infinite included, add `log 2`; otherwise
    # `max(x, y) + log1p(exp(-|x - y|))` cannot overflow.
    "log_add": _select(
        _op("==", _X, _Y),
        _op("+", _X, _lit(_LN2)),
        _op(
            "+",
            _call("max", _X, _Y),
            _call("log1p", _call("exp", _neg(_call("abs", _op("-", _X, _Y))))),
        ),
    ),
    "log_diff": _op("+", _X, _call("log1mexp", _op("-", _Y, _X))),
    "log1pexp": _call("softplus", _X),
    # Zero times the logarithm is zero, whatever the logarithm.
    "xlogy": _select(
        _op("==", _X, _lit(0.0)), _lit(0.0), _op("*", _X, _call("log", _Y))
    ),
    "xlog1py": _select(
        _op("==", _X, _lit(0.0)), _lit(0.0), _op("*", _X, _call("log1p", _Y))
    ),
    "ndtr": _op("*", _lit(0.5), _call("erfc", _neg(_op("*", _X, _lit(_SQRT_HALF))))),
    "ndtri": _op(
        "*",
        _lit(_SQRT_TWO),
        _call("erfinv", _op("-", _op("*", _lit(2.0), _X), _lit(1.0))),
    ),
    # The normalized sinc, `sin(pi x) / (pi x)`, one at zero.
    "sinc": _select(
        _op("==", _X, _lit(0.0)),
        _lit(1.0),
        _op(
            "/",
            _call("sin", _op("*", _lit(_PI), _X)),
            _op("*", _lit(_PI), _X),
        ),
    ),
    # `x - x` is zero exactly when `x` is finite, and NaN otherwise.
    "finite": _op("==", _op("-", _X, _X), _lit(0.0)),
    "i0e": _op("*", _call("exp", _neg(_call("abs", _X))), _call("i0", _X)),
    "i1e": _op("*", _call("exp", _neg(_call("abs", _X))), _call("i1", _X)),
    "log_gammainc": _call("log", _call("gammainc", _X, _Y)),
    "log_gammaincc": _call("log", _call("gammaincc", _X, _Y)),
    # `1 - I_x(a, b) = I_{1-x}(b, a)`.
    "betaincc": _call("betainc", _Y, _X, _op("-", _lit(1.0), _Z)),
    "log_betainc": _call("log", _call("betainc", _X, _Y, _Z)),
    "log_betaincc": _call("log", _call("betaincc", _X, _Y, _Z)),
    # `C(n, i) x^i (1 - x)^(n - i)`, the binomial coefficient through
    # `lgamma`, which is infinite at `i > n` so that the term is zero.
    "bernstein": _op(
        "*",
        _call(
            "exp",
            _op(
                "-",
                _op(
                    "-",
                    _call("lgamma", _op("+", _X, _lit(1.0))),
                    _call("lgamma", _op("+", _Y, _lit(1.0))),
                ),
                _call("lgamma", _op("+", _op("-", _X, _Y), _lit(1.0))),
            ),
        ),
        _op(
            "*",
            _call("pow", _Z, _Y),
            _call("pow", _op("-", _lit(1.0), _Z), _op("-", _X, _Y)),
        ),
    ),
}

#: The numerical special functions, every one a surface builtin.
_SPECIAL_NAMES: tuple[str, ...] = tuple(sorted(NUMERICAL_SPECIAL_FUNCTIONS))


def _special_forms(*names: str) -> dict[str, BuiltinSpelling]:
    return {name: _form(_SPECIAL_FORMS[name]) for name in names}


def _special(
    library: str, spelled: Mapping[str, BuiltinSpelling]
) -> dict[str, BuiltinSpelling]:
    """A target's spelling of every numerical special function.

    Parameters
    ----------
    library : str
        What the target computes with, named in its refusals.
    spelled : Mapping[str, BuiltinSpelling]
        The functions it spells.

    Returns
    -------
    dict[str, BuiltinSpelling]
        ``spelled``, and a refusal of every other numerical special function.
    """
    return {
        name: spelled.get(name)
        or Refusal(reason=f"{library} has no function computing it")
        for name in _SPECIAL_NAMES
    }


_TORCH_SPECIAL = ("torch", "special")

_PYRO.update(
    _special(
        "torch",
        {
            **{
                name: _native(*_TORCH_SPECIAL, name)
                for name in (
                    "gammainc",
                    "gammaincc",
                    "xlogy",
                    "xlog1py",
                    "ndtr",
                    "ndtri",
                    "erfcx",
                    "sinc",
                    "i0",
                    "i0e",
                    "i1",
                    "i1e",
                )
            },
            "log_add": _native("torch", "logaddexp"),
            "finite": _native("torch", "isfinite"),
            # Torch's polynomials take the point first, as a tensor, and the
            # degree second.
            **{
                name: _form(
                    _call(
                        ".".join((*_TORCH_SPECIAL, native)),
                        _call("torch.as_tensor", _Y),
                        _X,
                    )
                )
                for name, native in (
                    ("legendre", "legendre_polynomial_p"),
                    ("chebyshev_t", "chebyshev_polynomial_t"),
                    ("chebyshev_u", "chebyshev_polynomial_u"),
                    ("hermite", "hermite_polynomial_h"),
                    ("hermite_e", "hermite_polynomial_he"),
                )
            },
            **_special_forms(
                "log_diff", "log1pexp", "log_gammainc", "log_gammaincc", "bernstein"
            ),
        },
    )
)

_NUMPYRO.update(
    _special(
        "jax.scipy.special",
        {
            **{
                name: _imported(_JAX_SPECIAL, name)
                for name in (
                    "gammainc",
                    "gammaincc",
                    "betainc",
                    "polygamma",
                    "xlogy",
                    "xlog1py",
                    "ndtr",
                    "ndtri",
                    "i0",
                    "i0e",
                    "i1",
                    "i1e",
                )
            },
            "log_add": _native("jnp", "logaddexp"),
            "sinc": _native("jnp", "sinc"),
            "finite": _native("jnp", "isfinite"),
            **_special_forms(
                "log_diff",
                "log1pexp",
                "log_gammainc",
                "log_gammaincc",
                "betaincc",
                "log_betainc",
                "log_betaincc",
                "bernstein",
            ),
        },
    )
)

_PYMC.update(
    _special(
        "PyTensor",
        {
            **{
                name: _pt(name)
                for name in (
                    "gammainc",
                    "gammaincc",
                    "betainc",
                    "polygamma",
                    "erfcx",
                    "i0",
                    "i1",
                )
            },
            "log_add": _pt("logaddexp"),
            **_special_forms(
                "log_diff",
                "log1pexp",
                "xlogy",
                "xlog1py",
                "ndtr",
                "ndtri",
                "sinc",
                "finite",
                "i0e",
                "i1e",
                "log_gammainc",
                "log_gammaincc",
                "betaincc",
                "log_betainc",
                "log_betaincc",
                "bernstein",
            ),
        },
    )
)

_EDWARD2.update(
    _special(
        "TensorFlow",
        {
            "gammainc": _tfmath("igamma"),
            "gammaincc": _tfmath("igammac"),
            "betainc": _tfmath("betainc"),
            **{name: _tfmath(name) for name in ("xlogy", "xlog1py", "ndtri")},
            **{name: _tfmath(f"bessel_{name}") for name in ("i0", "i0e", "i1", "i1e")},
            "finite": _tfmath("is_finite"),
            **_special_forms(
                "log_add",
                "log_diff",
                "log1pexp",
                "ndtr",
                "sinc",
                "log_gammainc",
                "log_gammaincc",
                "betaincc",
                "log_betainc",
                "log_betaincc",
                "bernstein",
            ),
        },
    )
)

_STAN.update(
    _special(
        "Stan",
        {
            "gammainc": _native("gamma_p"),
            "gammaincc": _native("gamma_q"),
            "betainc": _native("inc_beta"),
            # Stan's two-argument `log_sum_exp` and `log_diff_exp`.
            "log_add": _native("log_sum_exp"),
            "log_diff": _native("log_diff_exp"),
            "log1pexp": _native("log1p_exp"),
            # `lmultiply(0, 0)` is zero, as `xlogy(0, 0)` is.
            "xlogy": _native("lmultiply"),
            "ndtr": _native("Phi"),
            "ndtri": _native("inv_Phi"),
            "i0": _form(_call("modified_bessel_first_kind", _int(0), _X)),
            "i1": _form(_call("modified_bessel_first_kind", _int(1), _X)),
            **_special_forms(
                "xlog1py",
                "sinc",
                "finite",
                "i0e",
                "i1e",
                "log_gammainc",
                "log_gammaincc",
                "betaincc",
                "log_betainc",
                "log_betaincc",
                "bernstein",
            ),
        },
    )
)


def _julia_special(special: tuple[str, ...]) -> dict[str, BuiltinSpelling]:
    """Julia's spelling of every numerical special function.

    Parameters
    ----------
    special : tuple[str, ...]
        The path of ``SpecialFunctions``.

    Returns
    -------
    dict[str, BuiltinSpelling]
        The spellings and refusals.
    """

    def function(name: str) -> str:
        return ".".join((*special, name))

    return _special(
        "SpecialFunctions",
        {
            # `gamma_inc` and `beta_inc` return the pair of a value and its
            # complement.
            "gammainc": _form(_call("first", _call(function("gamma_inc"), _X, _Y))),
            "gammaincc": _form(_call("last", _call(function("gamma_inc"), _X, _Y))),
            "betainc": _form(_call("first", _call(function("beta_inc"), _X, _Y, _Z))),
            "betaincc": _form(_call("last", _call(function("beta_inc"), _X, _Y, _Z))),
            "polygamma": _native(*special, "polygamma"),
            "erfcx": _native(*special, "erfcx"),
            "i0": _form(_call(function("besseli"), _int(0), _X)),
            "i1": _form(_call(function("besseli"), _int(1), _X)),
            # `besselix(nu, x)` is `besseli(nu, x) exp(-|x|)` at a real `x`.
            "i0e": _form(_call(function("besselix"), _int(0), _X)),
            "i1e": _form(_call(function("besselix"), _int(1), _X)),
            "ndtri": _form(
                _op(
                    "*",
                    _lit(-_SQRT_TWO),
                    _call(function("erfcinv"), _op("*", _lit(2.0), _X)),
                )
            ),
            # Julia's `sinc` is the normalized one.
            "sinc": _native("sinc"),
            "finite": _native("isfinite"),
            **_special_forms(
                "log_add",
                "log_diff",
                "log1pexp",
                "xlogy",
                "xlog1py",
                "ndtr",
                "log_gammainc",
                "log_gammaincc",
                "log_betainc",
                "log_betaincc",
                "bernstein",
            ),
        },
    )


_ELEMENTARY_SPECIAL = (
    "log_add",
    "log_diff",
    "log1pexp",
    "xlogy",
    "xlog1py",
    "ndtr",
    "sinc",
    "finite",
    "bernstein",
)

_WEBPPL.update(_special("The WebPPL runtime", _special_forms(*_ELEMENTARY_SPECIAL)))
_CHURCH.update(_special("The Church runtime", _special_forms(*_ELEMENTARY_SPECIAL)))
_BUGS.update(
    _special(
        "BUGS",
        {
            "ndtr": _native("phi"),
            "ndtri": _native("probit"),
            # BUGS has no `log1mexp`.
            "log_diff": _form(
                _op(
                    "+",
                    _X,
                    _call("log", _op("-", _lit(1.0), _call("exp", _op("-", _Y, _X)))),
                )
            ),
            **_special_forms(
                "log_add", "log1pexp", "xlogy", "xlog1py", "sinc", "finite", "bernstein"
            ),
        },
    )
)

#: JAGS's distribution functions, which OpenBUGS lacks.
_JAGS_SPECIAL: dict[str, BuiltinSpelling] = {
    # `pgamma(x, shape, rate)` and `pbeta(x, a, b)`.
    "gammainc": _form(_call("pgamma", _Y, _X, _lit(1.0))),
    "gammaincc": _form(_op("-", _lit(1.0), _call("pgamma", _Y, _X, _lit(1.0)))),
    "betainc": _form(_call("pbeta", _Z, _X, _Y)),
    **_special_forms(
        "log_gammainc", "log_gammaincc", "betaincc", "log_betainc", "log_betaincc"
    ),
}


_PROBABILITY_BUILTINS = frozenset(
    {
        "log_probability",
        "log1mexp",
        "log_ndtr",
        "positive_parameter",
        "observation_status",
        "interval_upper",
    }
)
for _table in (_PYRO, _NUMPYRO, _PYMC, _EDWARD2):
    _table.update({name: _native("_qvr_" + name) for name in _PROBABILITY_BUILTINS})
_STAN.update({name: _native("qvr_" + name) for name in _PROBABILITY_BUILTINS})
_BUGS.update(
    _refuse(
        "the deterministic scalar subset cannot retain checked domains and stable probability tails",
        *_PROBABILITY_BUILTINS,
    )
)


def _probability_builtins_used(
    body: tuple[IRNode, ...], *, include_boolean: bool = False
) -> frozenset[str]:
    """Find probability calls in deterministic and score expressions.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        Ordinary statements, including nested marginalization scopes.
    include_boolean : bool
        Also find PyMC helpers that preserve scalar and symbolic Booleans.

    Returns
    -------
    frozenset[str]
        Checked probability builtins whose standalone helpers are needed.
    """
    from quivers.dsl.ast_nodes.let_expressions import (
        LetExprIndex,
        LetExprList,
        LetExprLambda,
        LetExprFactor,
        LetExprMethodCall,
    )
    from quivers.transpile.ir import IRDeterministic, IRScore, IRMarginalize

    found: set[str] = set()

    def expression(node: LetExprNode) -> None:
        if isinstance(node, LetExprCall):
            if node.func in (*_PROBABILITY_BUILTINS, FINITE_POSITION) or (
                include_boolean and node.func == "select"
            ):
                found.add(node.func)
            for argument in node.args:
                expression(argument)
        elif isinstance(node, LetExprBinOp):
            expression(node.left)
            expression(node.right)
        elif isinstance(node, LetExprUnaryOp):
            if include_boolean and node.op == "not":
                found.add("bool_not")
            expression(node.operand)
        elif isinstance(node, LetExprIndex):
            expression(node.array)
            for index in node.indices:
                expression(index)
        elif isinstance(node, LetExprList):
            for item in node.items:
                expression(item)
        elif isinstance(node, LetExprLambda):
            expression(node.body)
        elif isinstance(node, LetExprMethodCall):
            expression(node.receiver)
            for argument in node.args:
                expression(argument)
        elif isinstance(node, LetExprFactor):
            if node.body is not None:
                expression(node.body)
            for case in node.cases:
                expression(case.value)

    for node in body:
        if isinstance(node, (IRDeterministic, IRScore)):
            expression(node.expr)
        elif isinstance(node, IRMarginalize):
            found.update(
                _probability_builtins_used(node.scope, include_boolean=include_boolean)
            )
    return frozenset(found)


#: The builtins that make and take apart complex numbers.
COMPLEX_BUILTINS: tuple[str, ...] = (
    "arg",
    "cis",
    "complex",
    "conj",
    "im",
    "polar",
    "re",
)

_IMAGINARY_UNIT = LetExprImaginary(value=1.0)

#: Constructors written with the imaginary unit, which every target with
#: complex numbers spells as a literal: ``complex(a, b) = a + b i``,
#: ``cis(t) = cos t + i sin t`` and ``polar(r, t) = r cis(t)``.
_COMPLEX_FORMS: dict[str, BuiltinSpelling] = {
    "complex": _form(_op("+", _X, _op("*", _Y, _IMAGINARY_UNIT))),
    "cis": _form(
        _op("+", _call("cos", _X), _op("*", _call("sin", _X), _IMAGINARY_UNIT))
    ),
    "polar": _form(
        _op(
            "*",
            _X,
            _op("+", _call("cos", _Y), _op("*", _call("sin", _Y), _IMAGINARY_UNIT)),
        )
    ),
}

_PYRO.update(
    {
        **_COMPLEX_FORMS,
        "re": _native("torch", "real"),
        # ``torch.imag`` refuses a real tensor, so the imaginary part is
        # read as the real part of ``(z - conj z) / 2i``.
        "im": _form(
            _call(
                "re",
                _op(
                    "*",
                    _op("-", _X, _call("conj", _X)),
                    LetExprImaginary(value=-0.5),
                ),
            )
        ),
        "conj": _native("torch", "conj_physical"),
        "arg": _native("torch", "angle"),
    }
)
_NUMPYRO.update(
    {
        **_COMPLEX_FORMS,
        "re": _native("jnp", "real"),
        "im": _native("jnp", "imag"),
        "conj": _native("jnp", "conj"),
        "arg": _native("jnp", "angle"),
    }
)
_STAN.update(
    {
        "complex": _native("to_complex"),
        "polar": _native("qvr_polar"),
        "cis": _COMPLEX_FORMS["cis"],
        "re": _native("get_real"),
        "im": _native("get_imag"),
        "conj": _native("conj"),
        "arg": _native("arg"),
    }
)
#: Julia's own complex functions; ``polar`` is ``r`` times ``cis``.
_JULIA_COMPLEX: dict[str, BuiltinSpelling] = {
    "complex": _native("complex"),
    "polar": _form(_op("*", _X, _call("cis", _Y))),
    "cis": _native("cis"),
    "re": _native("real"),
    "im": _native("imag"),
    "conj": _native("conj"),
    "arg": _native("angle"),
}
#: A target without complex numbers reads every complex value as the pair
#: of its parts (`quivers.qiec.complex_pairs`), so the complex builtins
#: reach it written out in real arithmetic. PyMC is one: PyTensor's
#: gradients do not pass through complex values, and its samplers
#: differentiate the log density.
_REAL_PAIRS = Elaborated(
    reason="real arithmetic on the real and imaginary parts, each complex value "
    "a pair of reals"
)
for _table in (_PYMC, _BUGS, _EDWARD2, _WEBPPL, _CHURCH):
    _table.update(dict.fromkeys(COMPLEX_BUILTINS, _REAL_PAIRS))


#: How every target meets each builtin the elaboration writes out.
_ELABORATED: dict[str, BuiltinSpelling] = {
    "concat": Elaborated(
        reason="a tensor literal of entries selected at literal positions of "
        "each operand's last axis, under a comprehension per leading axis"
    ),
    "slice": Elaborated(
        reason="a tensor literal of the window's entries selected at literal "
        "positions of the last axis, under a comprehension per leading axis"
    ),
    "matmul": Elaborated(
        reason="a sum over a comprehension of products along the shared axis, "
        "under a comprehension per leading axis and per column"
    ),
    "layer_norm": Elaborated(
        reason="row means and variances bound once, and a comprehension of "
        "each centered entry over the square root of its row's variance"
    ),
    "rms_norm": Elaborated(
        reason="row mean squares bound once, and a comprehension of each "
        "entry over the square root of its row's mean square"
    ),
}

#: Every target's spelling of every math builtin and every builtin the
#: elaboration writes out.
BUILTIN_SPELLINGS: Mapping[str, Mapping[str, BuiltinSpelling]] = {
    target: {**table, **_ELABORATED}
    for target, table in {
        "pyro": _PYRO,
        "numpyro": _NUMPYRO,
        "pymc": _PYMC,
        "edward2": _EDWARD2,
        "stan": _STAN,
        "turing": {**_julia("Turing"), **_JULIA_COMPLEX},
        "gen": {**_julia("Gen"), **_JULIA_COMPLEX},
        "webppl": _WEBPPL,
        "church": _CHURCH,
        "bugs": _BUGS,
        "jags": {**_BUGS, "select": _native("ifelse"), **_JAGS_SPECIAL},
    }.items()
}


#: The check the planner applies to an input that holds a position of a finite
#: type, over the position and the first and last position of the type. No
#: source program calls it. Stan declares the range on the input, and JAGS and
#: BUGS, whose relations raise nothing, state it as a relation of their own.
FINITE_POSITION = "finite_position"

_FINITE_POSITION_SPELLINGS: Mapping[str, NativeCall] = {
    **{
        target: _native("_qvr_finite_position")
        for target in (
            "pyro",
            "numpyro",
            "pymc",
            "edward2",
            "turing",
            "gen",
            "webppl",
        )
    },
    "church": _native("qvr-finite_position"),
}


def builtin_spelling(target: str, func: str, arity: int) -> BuiltinSpelling | None:
    """The target's spelling of a math builtin call.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The called name.
    arity : int
        The number of arguments.

    Returns
    -------
    BuiltinSpelling | None
        The spelling, or ``None`` when ``func`` at this arity is not a
        pointwise math builtin (a reduction such as one-argument
        ``max``, a let-bound function, or a target's own function), or
        when ``target`` is the neutral IR, which keeps every builtin
        under its QVR name.

    Raises
    ------
    UnsupportedConstruct
        If the target has no table, or its table has no entry for the
        builtin, or the builtin is a tensor kernel whose declaration
        refuses the target, or whose spelling passes keyword arguments
        or reads a record from a tuple on a target that renders neither.
    """
    if func in TENSOR_KERNELS and target not in (NEUTRAL_TARGET, RUNTIME_TARGET):
        spelling = kernel_native(target, func)
        return NativeCall(
            path=spelling.path,
            import_path=spelling.import_path,
            import_alias=spelling.import_alias,
        )
    if func == FINITE_POSITION:
        return _FINITE_POSITION_SPELLINGS[target]
    if MATH_BUILTINS.get(func) != arity or target in (NEUTRAL_TARGET, RUNTIME_TARGET):
        return None
    table = BUILTIN_SPELLINGS.get(target)
    if table is None or func not in table:
        raise UnsupportedConstruct(
            f"qvr-{target}",
            [f"let-expr:builtin:{func}: no {target} spelling is recorded for {func!r}"],
        )
    return table[func]


#: The targets whose renderers pass keyword arguments in a call and read a
#: record result from the tuple a native function returns.
KEYWORD_CALL_TARGETS: frozenset[str] = frozenset({"pyro", "numpyro", "pymc", "edward2"})


def kernel_native(target: str, func: str) -> KernelNative:
    """A tensor kernel's native spelling on a target that renders it.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The kernel.

    Returns
    -------
    KernelNative
        The kernel's declared spelling.

    Raises
    ------
    UnsupportedConstruct
        If the kernel's declaration refuses the target, or its spelling
        passes keyword arguments or reads a record from a tuple and the
        target's renderer writes a call positionally with one result.
    """
    kernel = TENSOR_KERNELS[func]
    spelling = kernel.spelling(target)
    if isinstance(spelling, KernelRefused):
        raise _refused(target, func, spelling.reason)
    assert isinstance(spelling, KernelNative)
    if target not in KEYWORD_CALL_TARGETS and (
        spelling.keywords
        or spelling.constants
        or (kernel.outputs and len(spelling.fields) != len(kernel.outputs))
    ):
        raise _refused(
            target,
            func,
            f"{target}'s renderer writes a call positionally with one result, "
            "and the spelling passes keyword arguments or reads a record",
        )
    return spelling


def _option_literal(value: HostOption) -> LetExprNode:
    """A constant keyword argument as a literal.

    Parameters
    ----------
    value : HostOption
        The constant.

    Returns
    -------
    LetExprNode
        A Boolean, string, or numeric literal.
    """
    if isinstance(value, bool):
        return LetExprBool(value=value)
    if isinstance(value, str):
        return LetExprString(value=value)
    return LetExprLiteral(value=value, integral=isinstance(value, int))


def require_kernel_ranks(
    target: str,
    func: str,
    spelling: KernelNative,
    ranks: tuple[int | None, ...],
) -> None:
    """Refuse a call whose operands a target's unbatched function cannot take.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The kernel.
    spelling : KernelNative
        Its spelling for the target.
    ranks : tuple[int | None, ...]
        The rank of each given operand, in declared order, or ``None``
        where the operand states no type.

    Raises
    ------
    UnsupportedConstruct
        If an operand's rank differs from the one the spelling requires,
        or is not known.
    """
    names = tuple(operand.name for operand in TENSOR_KERNELS[func].operands)
    for name, allowed, given in zip(names, spelling.ranks, ranks, strict=False):
        if not allowed:
            continue
        required = " or ".join(str(rank) for rank in allowed)
        if given is None:
            raise _refused(
                target,
                func,
                f"{'.'.join(spelling.path)} takes {name} of rank {required}, and "
                f"the operand states no type to read its rank from",
            )
        if given not in allowed:
            raise _refused(
                target,
                func,
                f"{'.'.join(spelling.path)} takes {name} of rank {required} with "
                f"no leading batch axes, and the call passes one of rank {given}",
            )


def spell_kernel(
    target: str,
    func: str,
    operands: tuple[LetExprNode, ...],
    options: Mapping[str, LetExprNode],
    ranks: tuple[int | None, ...],
    complex_operands: tuple[bool, ...] = (),
) -> LetExprCall:
    """A tensor kernel's call as the target's native function reads it.

    Operands the spelling names a keyword for are passed by that keyword
    and the rest by position, in declared order; the spelling's positional
    options follow them, a named choice as its integer code; each option the spelling
    names a keyword for is passed by it, as a one-item list where the
    target reads a sequence, and the spelling's constants follow. An
    option without a keyword is not passed: the target's function has the
    declared behavior without it.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The kernel.
    operands : tuple[LetExprNode, ...]
        The given operands, spelled for the target.
    options : Mapping[str, LetExprNode]
        Every option, as a literal.
    ranks : tuple[int | None, ...]
        The rank of each given operand, in declared order, or ``None``
        where the operand states no type; a spelling whose function takes
        no batch axes reads them.
    complex_operands : tuple[bool, ...]
        Whether each given operand holds complex numbers, in declared
        order; a spelling whose function takes real operands only reads
        them.

    Returns
    -------
    LetExprCall
        The call under the kernel's name, its arguments named by the
        target's keywords; the renderer emits the spelling's path.

    Raises
    ------
    UnsupportedConstruct
        If the target cannot express the kernel, its function takes no
        batch axes and an operand has them, or its function takes real
        operands only and an operand is complex.
    """
    spelling = kernel_native(target, func)
    require_kernel_ranks(target, func, spelling, ranks)
    if spelling.real_operands:
        names = tuple(operand.name for operand in TENSOR_KERNELS[func].operands)
        for name, is_complex in zip(names, complex_operands, strict=False):
            if is_complex:
                raise _refused(
                    target,
                    func,
                    f"{'.'.join(spelling.path)} takes real tables, as the "
                    f"library computes {func!r} on real matrices only, and the "
                    f"call passes {name} as a Complex tensor",
                )
    keywords = dict(spelling.keywords)
    declared = tuple(operand.name for operand in TENSOR_KERNELS[func].operands)
    positional: list[LetExprNode] = []
    named: list[tuple[str, LetExprNode]] = []
    for name, operand in zip(declared, operands, strict=False):
        if name in keywords:
            named.append((keywords[name], operand))
        else:
            positional.append(operand)
    codes = {name: dict(values) for name, values in spelling.codes}
    for name in spelling.positional:
        value = options[name]
        if name in codes:
            if not isinstance(value, LetExprString) or value.value not in codes[name]:
                raise _refused(
                    target,
                    func,
                    f"{'.'.join(spelling.path)} reads {name} as one of "
                    f"{sorted(codes[name])}",
                )
            value = LetExprLiteral(value=codes[name][value.value], integral=True)
        elif name in spelling.numeric:
            if isinstance(value, LetExprBool):
                value = LetExprLiteral(value=int(value.value), integral=True)
            elif isinstance(value, LetExprString):
                value = LetExprLiteral(value=float(value.value))
            elif not isinstance(value, LetExprLiteral):
                raise _refused(
                    target, func, f"{'.'.join(spelling.path)} reads {name} as a number"
                )
        positional.append(value)
    for name, value in options.items():
        if name not in keywords:
            continue
        if name in spelling.sequences:
            value = LetExprList(items=(value,))
        named.append((keywords[name], value))
    named.extend(
        (keyword, _option_literal(constant)) for keyword, constant in spelling.constants
    )
    if not named:
        return LetExprCall(func=func, args=tuple(positional))
    return LetExprCall(
        func=func,
        args=(*positional, *(value for _, value in named)),
        arg_names=(*("",) * len(positional), *(keyword for keyword, _ in named)),
    )


def kernel_field_path(target: str, func: str, position: int) -> tuple[str, ...]:
    """The function computing one field of a record kernel on a target.

    Parameters
    ----------
    target : str
        A transpile target whose calls have one result.
    func : str
        The record kernel.
    position : int
        The field's position in label order, as the checked record orders
        its fields.

    Returns
    -------
    tuple[str, ...]
        The dotted path of the spelling's function for that field.

    Raises
    ------
    UnsupportedConstruct
        If the target cannot express the kernel.
    """
    kernel = TENSOR_KERNELS[func]
    spelling = kernel_native(target, func)
    label = sorted(kernel.outputs)[position]
    return spelling.fields[kernel.outputs.index(label)]


def kernel_result_order(target: str, func: str) -> tuple[int, ...]:
    """Where each field of a record kernel sits in the native result.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The kernel.

    Returns
    -------
    tuple[int, ...]
        For each output in label order, as the checked record orders its
        fields, its position in the tuple the native function returns;
        empty for a kernel whose result is not a record.
    """
    kernel = TENSOR_KERNELS[func]
    if not kernel.outputs:
        return ()
    native = kernel_native(target, func).outputs or tuple(range(len(kernel.outputs)))
    return tuple(
        native[kernel.outputs.index(label)] for label in sorted(kernel.outputs)
    )


def _refused(target: str, func: str, reason: str) -> UnsupportedConstruct:
    return UnsupportedConstruct(
        f"qvr-{target}",
        [f"let-expr:builtin:{func}: {target} cannot express {func!r}: {reason}"],
    )


def _instantiate(
    target: str, body: LetExprNode, args: tuple[LetExprNode, ...]
) -> LetExprNode:
    """A closed form's body with its arguments in place.

    A math builtin the body calls is spelled for the target in turn; the
    arguments are already spelled and are not walked again.
    """
    if isinstance(body, LetExprVar):
        if body.name.startswith("__arg") and body.name[5:].isdigit():
            return args[int(body.name[5:])]
        return body
    if isinstance(body, LetExprBinOp):
        return LetExprBinOp(
            op=body.op,
            left=_instantiate(target, body.left, args),
            right=_instantiate(target, body.right, args),
        )
    if isinstance(body, LetExprUnaryOp):
        return LetExprUnaryOp(
            op=body.op, operand=_instantiate(target, body.operand, args)
        )
    if isinstance(body, LetExprCall):
        return spell_builtin(
            target,
            body.func,
            tuple(_instantiate(target, argument, args) for argument in body.args),
        )
    return body


def spell_builtin(target: str, func: str, args: tuple[LetExprNode, ...]) -> LetExprNode:
    """A builtin call as the target's renderer reads it.

    A closed form is expanded, and a refusal raised; a native or
    dedicated spelling, and any call that is not a math builtin, keeps
    the call under its QVR name for the renderer to spell.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The called name.
    args : tuple[LetExprNode, ...]
        The arguments, already spelled for the target.

    Returns
    -------
    LetExprNode
        The call or its expansion.

    Raises
    ------
    UnsupportedConstruct
        If the target refuses the builtin or records no spelling for it.
    """
    spelling = builtin_spelling(target, func, len(args))
    if isinstance(spelling, ClosedForm):
        return _instantiate(target, spelling.body, args)
    if isinstance(spelling, Refusal):
        raise _refused(target, func, spelling.reason)
    return LetExprCall(func=func, args=args)


def native_path(target: str, func: str, arity: int) -> tuple[str, ...] | None:
    """The dotted path a renderer emits for a builtin call.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The called name.
    arity : int
        The number of arguments.

    Returns
    -------
    tuple[str, ...] | None
        The native function's path, or ``None`` when ``func`` is not a
        math builtin at this arity or the renderer spells it with
        dedicated code.

    Raises
    ------
    UnsupportedConstruct
        If the builtin reaches the renderer with a closed form or a
        refusal, which the planner resolves before rendering; emitting
        its name would hand the target a function it lacks.
    """
    spelling = builtin_spelling(target, func, arity)
    if spelling is None or isinstance(spelling, Dedicated):
        return None
    if isinstance(spelling, NativeCall):
        return spelling.path
    if isinstance(spelling, Refusal):
        raise _refused(target, func, spelling.reason)
    raise UnsupportedConstruct(
        f"qvr-{target}",
        [
            f"let-expr:builtin:{func}: {target} spells {func!r} as a closed "
            f"form, which reached the renderer unexpanded"
        ],
    )


def native_import(
    target: str, func: str, arity: int
) -> tuple[tuple[str, ...], str] | None:
    """The import a native builtin call needs.

    Parameters
    ----------
    target : str
        The transpile target.
    func : str
        The called name.
    arity : int
        The number of arguments.

    Returns
    -------
    tuple[tuple[str, ...], str] | None
        The module path and its alias, or ``None`` when the call needs
        no import.
    """
    spelling = builtin_spelling(target, func, arity)
    if isinstance(spelling, NativeCall) and spelling.import_path:
        return (spelling.import_path, spelling.import_alias)
    return None


__all__ = [
    "BUILTIN_SPELLINGS",
    "CHURCH_RUNTIME_BUILTINS",
    "ELABORATED_BUILTINS",
    "MATH_BUILTINS",
    "NEUTRAL_TARGET",
    "RUNTIME_TARGET",
    "WEBPPL_RUNTIME_BUILTINS",
    "BuiltinSpelling",
    "ClosedForm",
    "Dedicated",
    "Elaborated",
    "KEYWORD_CALL_TARGETS",
    "NativeCall",
    "Refusal",
    "builtin_spelling",
    "kernel_native",
    "kernel_field_path",
    "kernel_result_order",
    "spell_kernel",
    "native_import",
    "native_path",
    "require_kernel_ranks",
    "spell_builtin",
]
