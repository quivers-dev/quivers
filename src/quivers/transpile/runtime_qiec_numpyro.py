"""QIEC distribution bridge for generated NumPyro modules.

A QIEC tensor is a nested tuple until it reaches a distribution, where
it becomes a floating JAX array; a log density is the distribution's own
``log_prob`` at the scored point, which keeps an integral dtype so a
discrete family can index its probabilities with it.
"""

# ruff: noqa: F821
# pyright: reportUndefinedVariable=false
# The bridge is grafted after the shared runtime into a generated module,
# which binds the host library names and the runtime's helpers before the
# bridge is read.

import jax as _qvr_qiec_jax
import jax.scipy.special as _qvr_qiec_jax_special
from jax.experimental import io_callback as _qvr_qiec_io_callback


def _qvr_qiec_nested(value):
    if isinstance(value, tuple):
        return [_qvr_qiec_nested(item) for item in value]
    if isinstance(value, bool):
        return float(value)
    return value


def _qvr_qiec_array(value):
    value = _qvr_qiec_value(value)
    if isinstance(value, jnp.ndarray):
        return value
    return jnp.asarray(_qvr_qiec_nested(value), dtype=jnp.result_type(float))


def _qvr_qiec_point(value):
    value = _qvr_qiec_value(value)
    if isinstance(value, jnp.ndarray):
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, tuple):
        return jnp.asarray(_qvr_qiec_nested(value))
    return value


def _qvr_qiec_log_density(distribution, value):
    return distribution.log_prob(_qvr_qiec_point(value))


def _qvr_qiec_log_mass(distribution, retained=0, shape=()):
    normalizer = getattr(distribution, "log_normalizer", None)
    mass = jnp.asarray(normalizer() if callable(normalizer) else 0.0)
    shape = tuple(shape) or tuple(distribution.batch_shape)
    mass = jnp.broadcast_to(mass, shape)
    if (
        isinstance(retained, bool)
        or not isinstance(retained, int)
        or not 0 <= retained <= mass.ndim
    ):
        raise ValueError("log_mass retained axes must be within the batch rank")
    return (
        jnp.sum(mass, axis=tuple(range(retained, mass.ndim)))
        if mass.ndim > retained
        else mass
    )


def _qvr_qiec_site_names():
    # Site labels a helper's draws and scores carry, counted so the n-th
    # occurrence of a label in one run of the model is "<label>@<n>", as
    # the reference machine replays them.
    occurrences = {}

    def name(label):
        count = occurrences.get(label, 0)
        occurrences[label] = count + 1
        return label if count == 0 else label + "@" + str(count)

    return name


def _qvr_qiec_native_operations(
    random_instance, sample_operation, score_instance, add_operation
):
    # The program's canonical instances handled by the host's own
    # primitives, so a computation the model calls draws and scores as
    # the model does.
    name = _qvr_qiec_site_names()

    def sample(request):
        label, distribution = request["arguments"]
        return numpyro.sample(name(label), distribution)

    def add(request):
        (weight,) = request["arguments"]
        numpyro.factor(name("score"), _qvr_qiec_array(weight))
        return None

    return {
        (random_instance, sample_operation): sample,
        (score_instance, add_operation): add,
    }


def _qvr_qiec_jax_observation_weight(value):
    tensor = jnp.asarray(value)
    if not jnp.issubdtype(tensor.dtype, jnp.floating):
        raise ValueError(
            "observation weights must be finite and nonnegative real values"
        )
    valid = jnp.all(jnp.isfinite(tensor) & (tensor >= 0))

    def require_valid(flag):
        if not bool(flag):
            raise ValueError("observation weights must be finite and nonnegative")

    if isinstance(tensor, _qvr_qiec_jax.core.Tracer):
        # Validation is an IO effect rather than an elidable debug callback.
        # Only a stopped Boolean crosses the host boundary, leaving the
        # checked tensor's identity derivative intact. Independent checks
        # need no ordering, which also permits vmap over the computation.
        _qvr_qiec_io_callback(
            require_valid, None, _qvr_qiec_jax.lax.stop_gradient(valid), ordered=False
        )
    else:
        require_valid(valid)
    return tensor


def _qvr_qiec_jax_scale_weight(coefficient, density):
    coefficient, density = jnp.asarray(coefficient), jnp.asarray(density)
    safe = jnp.where(coefficient == 0, jnp.zeros_like(density), density)
    return coefficient * safe


_qvr_qiec_host_math.update(
    {
        "observation_weight": _qvr_qiec_jax_observation_weight,
        "scale_weight": _qvr_qiec_jax_scale_weight,
        "min_real": jnp.minimum,
        "max_real": jnp.maximum,
        "pow_real": jnp.power,
        "exp": jnp.exp,
        "log": jnp.log,
        "sqrt": jnp.sqrt,
        "expm1": jnp.expm1,
        "log1p": jnp.log1p,
        "log2": jnp.log2,
        "log10": jnp.log10,
        "rsqrt": lambda value: 1.0 / jnp.sqrt(value),
        "sign": jnp.sign,
        "reciprocal": jnp.reciprocal,
        "sin": jnp.sin,
        "cos": jnp.cos,
        "tan": jnp.tan,
        "asin": jnp.arcsin,
        "acos": jnp.arccos,
        "atan": jnp.arctan,
        "sinh": jnp.sinh,
        "cosh": jnp.cosh,
        "tanh": jnp.tanh,
        "asinh": jnp.arcsinh,
        "acosh": jnp.arccosh,
        "atanh": jnp.arctanh,
        "floor": jnp.floor,
        "ceil": jnp.ceil,
        "round": jnp.round,
        "trunc": jnp.trunc,
        "real_to_int": lambda value: jnp.trunc(value).astype(jnp.int32),
        "select_real": jnp.where,
        "select_int": jnp.where,
        "select_bool": jnp.where,
        "bool_to_real": lambda value: jnp.asarray(value).astype(jnp.result_type(float)),
        "bool_to_int": lambda value: jnp.asarray(value).astype(jnp.int32),
        "erf": _qvr_qiec_jax_special.erf,
        "erfc": _qvr_qiec_jax_special.erfc,
        "erfinv": _qvr_qiec_jax_special.erfinv,
        "lgamma": _qvr_qiec_jax_special.gammaln,
        "digamma": _qvr_qiec_jax_special.digamma,
        "sigmoid": _qvr_qiec_jax.nn.sigmoid,
        "relu": _qvr_qiec_jax.nn.relu,
        "relu6": _qvr_qiec_jax.nn.relu6,
        "elu": _qvr_qiec_jax.nn.elu,
        "selu": _qvr_qiec_jax.nn.selu,
        "gelu": lambda value: _qvr_qiec_jax.nn.gelu(value, approximate=False),
        "silu": _qvr_qiec_jax.nn.silu,
        "mish": lambda value: value * jnp.tanh(_qvr_qiec_jax.nn.softplus(value)),
        "softplus": _qvr_qiec_jax.nn.softplus,
        "logsigmoid": _qvr_qiec_jax.nn.log_sigmoid,
        "softsign": _qvr_qiec_jax.nn.soft_sign,
    }
)


# qvr-shared-probability:numpyro:start
# qvr-shared-probability:numpyro:end


_qvr_qiec_host_math.update(
    {
        "log_probability": _qvr_log_probability,
        "log1mexp": _qvr_log1mexp,
        "log_ndtr": _qvr_log_ndtr,
    }
)


_qvr_qiec_host_math["positive_parameter"] = _qvr_positive_parameter


_qvr_qiec_host_math.update(
    {
        "observation_status": _qvr_observation_status,
        "interval_upper": _qvr_interval_upper,
    }
)


def _qvr_qiec_jax_require(valid, error):
    # A refusal the host raises at evaluation, through an IO callback when
    # the operands are traced, as observation weights are checked.
    def require_valid(flag):
        if not bool(flag):
            raise error

    if isinstance(valid, _qvr_qiec_jax.core.Tracer):
        _qvr_qiec_io_callback(
            require_valid, None, _qvr_qiec_jax.lax.stop_gradient(valid), ordered=False
        )
    else:
        require_valid(valid)


def _qvr_qiec_jax_complex(real, imaginary):
    real, imaginary = jnp.asarray(real), jnp.asarray(imaginary)
    dtype = jnp.result_type(real.dtype, imaginary.dtype, float)
    real, imaginary = jnp.broadcast_arrays(real.astype(dtype), imaginary.astype(dtype))
    return _qvr_qiec_jax.lax.complex(real, imaginary)


def _qvr_qiec_jax_polar(modulus, angle):
    modulus, angle = jnp.asarray(modulus), jnp.asarray(angle)
    _qvr_qiec_jax_require(
        jnp.all(modulus >= 0), ValueError("polar takes a nonnegative modulus")
    )
    return _qvr_qiec_jax_complex(modulus * jnp.cos(angle), modulus * jnp.sin(angle))


def _qvr_qiec_jax_nonzero(name, value):
    value = jnp.asarray(value)
    _qvr_qiec_jax_require(
        jnp.all(value != 0), ZeroDivisionError(f"{name} divides by zero")
    )
    return value


def _qvr_qiec_jax_complex_power(base, exponent):
    base, exponent = jnp.asarray(base), jnp.asarray(exponent)
    _qvr_qiec_jax_require(
        jnp.all((base != 0) | (jnp.real(exponent) > 0) | (exponent == 0)),
        ZeroDivisionError(
            "pow_complex raises zero to an exponent whose real part is not positive"
        ),
    )
    return jnp.power(base, exponent)


# Complex numbers on JAX arrays: the parts keep their gradients, and the
# partial operations refuse where the reference machine refuses.
_qvr_qiec_host_math.update(
    {
        "real_to_complex": lambda value: _qvr_qiec_jax_complex(value, 0.0),
        "complex": _qvr_qiec_jax_complex,
        "polar": _qvr_qiec_jax_polar,
        "cis": lambda angle: _qvr_qiec_jax_polar(1.0, angle),
        "re": jnp.real,
        "im": jnp.imag,
        "conj": jnp.conj,
        "abs_complex": jnp.abs,
        "arg": jnp.angle,
        "div_complex": lambda left, right: (
            left / _qvr_qiec_jax_nonzero("div_complex", right)
        ),
        "reciprocal_complex": lambda value: (
            1.0 / _qvr_qiec_jax_nonzero("reciprocal_complex", value)
        ),
        "select_complex": jnp.where,
        "pow_complex": _qvr_qiec_jax_complex_power,
        "exp_complex": jnp.exp,
        "log_complex": jnp.log,
        "sqrt_complex": jnp.sqrt,
        "square_complex": jnp.square,
        "sin_complex": jnp.sin,
        "cos_complex": jnp.cos,
        "tan_complex": jnp.tan,
        "sinh_complex": jnp.sinh,
        "cosh_complex": jnp.cosh,
        "tanh_complex": jnp.tanh,
    }
)
