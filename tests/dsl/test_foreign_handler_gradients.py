"""Reverse-mode gradients pass through foreign effect handlers.

Three foreign handlers sit between a likelihood and its parameters here:
the compiled runtime's enumeration of a ``marginalize`` head, which sums
the block's joint over the latent's atoms in the log semiring; a
deduction's generated ``search`` handler, which a program's score reads
through ``parse``; and a handler a user's runtime provider implements in
Python. Each test holds the value to an oracle written directly in torch,
holds the gradient to the oracle's, and runs
:func:`torch.autograd.gradcheck` in double precision, which compares the
analytic Jacobian with central differences. Axis kernels compute each
likelihood's inputs, so the gradients also pass through them.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D
import torch.nn.functional as F

from quivers.dsl import loads, parse
from quivers.dsl.compiler import Compiler
from quivers.continuous.programs import MonadicProgram
from quivers.qiec import (
    QiecModule,
    RuntimeAttachments,
    RuntimeClause,
    RuntimeHandler,
    RuntimeValidator,
    TypeExpr,
)
from quivers.qiec.execution import (
    CoreRuntimeProvider,
    ExecutionFailure,
    RuntimeConfiguration,
    run_named,
)
from quivers.qiec.program_runtime import run_program

# ---------------------------------------------------------------------------
# Enumeration of a marginalized latent
# ---------------------------------------------------------------------------

_MARGINALIZED = """object Resp : FinSet 4
object Val : Real 1
program p(x : Real[Fin 4, Fin 3]) : Resp -> Val
    let w <- sample Normal(loc=0.0, scale=1.0)
    let score = logsumexp(w * x, axis=-1)
    let peaks = cummax(x, axis=0)
    let top = peaks[3]
    marginalize z : Resp <- Bernoulli(logits=score)
        let mean = real(z) * top[0] + w
        observe y : Resp <- Normal(loc=mean, scale=1.0)
    return w
export p
"""

_X = torch.tensor(
    [[0.3, -1.1, 0.8], [1.4, 0.2, -0.6], [-0.9, 0.5, 1.7], [0.6, -0.4, 0.1]],
    dtype=torch.float64,
)
_Y = torch.tensor([0.9, -0.3, 2.1, 0.4], dtype=torch.float64)


def _enumerated(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The marginal joint, enumerated by hand.

    Parameters
    ----------
    w : torch.Tensor
        The drawn weight, a scalar.
    x : torch.Tensor
        The ``(4, 3)`` covariates.

    Returns
    -------
    torch.Tensor
        The prior of ``w`` plus, for each response, the log of the
        Bernoulli mixture of the two Normal likelihoods.
    """
    score = torch.logsumexp(w * x, dim=-1)
    top = x[:, 0].max()
    on = F.logsigmoid(score) + D.Normal(top + w, 1.0).log_prob(_Y)
    off = F.logsigmoid(-score) + D.Normal(w, 1.0).log_prob(_Y)
    return D.Normal(0.0, 1.0).log_prob(w) + torch.logaddexp(on, off).sum()


def _model(source: str) -> MonadicProgram:
    """The compiled program of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    MonadicProgram
        Its exported program.
    """
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    return model


def _compiled_joint(
    model: MonadicProgram, w: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """The compiled runtime's joint at one run.

    Parameters
    ----------
    model : MonadicProgram
        The compiled program.
    w : torch.Tensor
        The drawn weight, a scalar.
    x : torch.Tensor
        The covariates.

    Returns
    -------
    torch.Tensor
        The joint, a scalar.
    """
    return model.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {"w": w.reshape(1, 1), "x": x.unsqueeze(0), "y": _Y.unsqueeze(0)},
    ).sum()


def test_the_enumerated_joint_and_its_gradient_match_the_oracle() -> None:
    model = _model(_MARGINALIZED)
    w = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    x = _X.clone().requires_grad_(True)
    joint = _compiled_joint(model, w, x)
    oracle_w = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    oracle_x = _X.clone().requires_grad_(True)
    expected = _enumerated(oracle_w, oracle_x)
    torch.testing.assert_close(joint, expected, rtol=1e-12, atol=0.0)
    actual = torch.autograd.grad(joint, (w, x))
    wanted = torch.autograd.grad(expected, (oracle_w, oracle_x))
    for got, want in zip(actual, wanted, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)


def test_gradcheck_through_the_enumeration_handler() -> None:
    model = _model(_MARGINALIZED)
    w = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    x = _X.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda weight, covariates: _compiled_joint(model, weight, covariates),
        (w, x),
    )


def test_the_oracle_tells_a_misread_axis_apart() -> None:
    model = _model(_MARGINALIZED.replace("cummax(x, axis=0)", "cummax(x, axis=1)"))
    w = torch.tensor(0.3, dtype=torch.float64)
    assert not torch.allclose(_compiled_joint(model, w, _X), _enumerated(w, _X))


def test_the_reference_machine_refuses_a_gradient_its_host_densities_drop() -> None:
    with pytest.raises(ExecutionFailure) as failure:
        loads(_MARGINALIZED).run(
            "p",
            _X,
            data={"y": _Y},
            sites={"w": torch.tensor(0.3, dtype=torch.float64, requires_grad=True)},
            seed=0,
        )
    assert failure.value.diagnostic.code is not None
    assert "keep no gradient" in str(failure.value)


# ---------------------------------------------------------------------------
# A deduction's search handler
# ---------------------------------------------------------------------------

_DEDUCTION = """object Token : FinSet 2
object Result : Real 1

deduction Mix : Token -> Token [start=S]
    atoms span, A, B, D, S, lex
    rule combine : span(I, K, Left, lex), span(K, J, D, lex) |- span(I, J, S, lex)
    lexicon
        "x" : A = lex #[learnable]
        "x" : B = lex #[learnable]
        "y" : D = lex #[learnable]

program fit : Token -> Result
    let value = parse(Mix, sentence)
    score result = weight_value(value)
    return result

export fit
"""

_PARAMETERS = ("Mix.lex.0", "Mix.lex.1", "Mix.lex.2")


def _searched(logs: torch.Tensor) -> torch.Tensor:
    """The program's joint, which its deduction's search handler computes.

    Parameters
    ----------
    logs : torch.Tensor
        The three learnable lexical log weights.

    Returns
    -------
    torch.Tensor
        The joint.
    """
    module = loads(_DEDUCTION).qiec
    assert isinstance(module, QiecModule)
    parameters: dict[str, torch.Tensor] = dict(
        zip(_PARAMETERS, logs.unbind(), strict=True)
    )
    joint = run_program(
        module, "fit", data={"sentence": ("x", "y")}, sites={}, parameters=parameters
    ).log_joint
    assert isinstance(joint, torch.Tensor)
    return joint


def test_the_searched_joint_and_its_gradient_match_the_oracle() -> None:
    logs = torch.tensor([-0.4, 0.25, -1.3], dtype=torch.float64, requires_grad=True)
    joint = _searched(logs)
    # Two proofs: combine(A, D) and combine(B, D).
    a, b, d = logs.unbind()
    expected = torch.logaddexp(a + d, b + d)
    torch.testing.assert_close(joint, expected, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        torch.autograd.grad(joint, logs)[0],
        torch.autograd.grad(expected, logs)[0],
        rtol=1e-12,
        atol=1e-14,
    )


def test_gradcheck_through_the_search_handler() -> None:
    logs = torch.tensor([-0.4, 0.25, -1.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_searched, (logs,))


# ---------------------------------------------------------------------------
# A handler a user's runtime provider implements
# ---------------------------------------------------------------------------

_FOREIGN = """effect Feature
    embed : Real[Fin 2, Fin 3] -> Real[Fin 2, Fin 3]

instance feature : Feature

handler learned for Feature : Real -> Real [coverage=total, implementation=foreign]
    embed resumes 1

define loss(v : Real[Fin 2, Fin 3]) : Real !{} =
    handle feature with learned in
        let h <- perform feature.embed(v)
        let peaks = cummax(h, axis=0)
        let pooled = logsumexp(peaks, axis=0)
        let ordered = sort(h, axis=0, descending=true)
        let first = ordered[0]
        return median(pooled) + first[2]
"""


class _Learned:
    """A runtime provider whose handler embeds through a learned weight.

    Parameters
    ----------
    weight : torch.Tensor
        The ``(3,)`` weight the handler scales its argument by.
    """

    name = "learned"

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Bind the learned handler.

        Parameters
        ----------
        module : QiecModule
            The module whose ``learned`` handler is implemented.
        attachments : RuntimeAttachments
            The table that receives the handler.
        """
        (definition,) = (item for item in module.handlers if item.name == "learned")
        (clause,) = definition.clauses
        weight = self.weight

        def embed(request, resume, context):  # type: ignore[no-untyped-def]
            del context
            return resume(torch.tanh(request.arguments[0] * weight))

        attachments.bind_handler(
            RuntimeHandler(
                definition=definition,
                clauses={
                    clause.operation: RuntimeClause(
                        invoke=embed, result_validator=lambda _: True
                    )
                },
            )
        )

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Leave every type to the core provider.

        Parameters
        ----------
        type_ : TypeExpr
            A runtime type.

        Returns
        -------
        RuntimeValidator | None
            Always ``None``.
        """
        del type_
        return None


_FOREIGN_MODULE = Compiler(parse(_FOREIGN)).qiec_module


def _provided(v: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The loss as the reference machine computes it through the provider.

    Parameters
    ----------
    v : torch.Tensor
        The ``(2, 3)`` argument.
    weight : torch.Tensor
        The provider's weight.

    Returns
    -------
    torch.Tensor
        The loss.
    """
    assert _FOREIGN_MODULE is not None
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), _Learned(weight))
    )
    value = run_named(_FOREIGN_MODULE, "loss", (v,), runtime=runtime).value
    assert isinstance(value, torch.Tensor)
    return value


def _loss(v: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The loss, written in torch.

    Parameters
    ----------
    v : torch.Tensor
        The argument.
    weight : torch.Tensor
        The weight.

    Returns
    -------
    torch.Tensor
        The loss.
    """
    h = torch.tanh(v * weight)
    pooled = torch.logsumexp(torch.cummax(h, dim=0).values, dim=0)
    middle = torch.sort(pooled).values[1]
    return middle + torch.sort(h, dim=0, descending=True).values[0, 2]


_V = torch.tensor([[0.2, -1.4, 0.9], [1.1, 0.5, -0.3]], dtype=torch.float64)
_WEIGHT = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)


def test_the_provided_loss_and_its_gradient_match_the_oracle() -> None:
    v = _V.clone().requires_grad_(True)
    weight = _WEIGHT.clone().requires_grad_(True)
    value = _provided(v, weight)
    oracle_v = _V.clone().requires_grad_(True)
    oracle_weight = _WEIGHT.clone().requires_grad_(True)
    expected = _loss(oracle_v, oracle_weight)
    torch.testing.assert_close(value, expected, rtol=1e-12, atol=0.0)
    for got, want in zip(
        torch.autograd.grad(value, (v, weight)),
        torch.autograd.grad(expected, (oracle_v, oracle_weight)),
        strict=True,
    ):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


def test_gradcheck_through_a_provided_handler() -> None:
    v = _V.clone().requires_grad_(True)
    weight = _WEIGHT.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(_provided, (v, weight))


def test_the_provided_gradient_reaches_the_provider_weight() -> None:
    weight = _WEIGHT.clone().requires_grad_(True)
    _provided(_V, weight).backward()
    assert weight.grad is not None
    assert math.isfinite(float(weight.grad.abs().sum()))
    assert float(weight.grad.abs().sum()) > 0.0
