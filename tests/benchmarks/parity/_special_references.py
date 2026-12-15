"""Regularized incomplete gamma and beta functions, with their gradients.

The incomplete gamma reference is torch's native ``torch.special.gammainc``.
torch has no regularized incomplete beta function, so that reference is
SciPy's. Each is wrapped in an autograd function whose backward is the
closed-form derivative in the integration limit: the density of the gamma or
beta law at that limit.

torch's incomplete gamma function lacks the uniform asymptotic expansion
near ``x = a`` for large ``a``; there (``a >= 20``, ``|x - a| < 0.4 a``) it is
accurate to about 2e-9 relative rather than to rounding. The cases compare
summed log densities, which agree with the kernel's to about 1e-11.
"""

from __future__ import annotations

import numpy as np
import scipy.special
import torch
from torch.autograd.function import FunctionCtx


class GammaInc(torch.autograd.Function):
    """``P(a, x)``, differentiable in ``x``."""

    @staticmethod
    def forward(ctx: FunctionCtx, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, x)
        return torch.special.gammainc(a, x.detach())

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[None, torch.Tensor]:
        (grad,) = grad_outputs
        a, x = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        density = torch.exp((a - 1.0) * torch.log(x) - x - torch.lgamma(a))
        return None, grad * density


class BetaInc(torch.autograd.Function):
    """``I_u(a, b)``, differentiable in ``u``."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(a, b, u)
        return torch.from_numpy(
            np.asarray(scipy.special.betainc(a.numpy(), b.numpy(), u.detach().numpy()))
        )

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[None, None, torch.Tensor]:
        (grad,) = grad_outputs
        a, b, u = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        log_beta = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        density = torch.exp(
            (a - 1.0) * torch.log(u) + (b - 1.0) * torch.log1p(-u) - log_beta
        )
        return None, None, grad * density


def gamma_inputs(generator: torch.Generator, count: int) -> dict[str, torch.Tensor]:
    """Shapes from 0.5 to 50 and limits around each shape's mean."""
    a = torch.exp(
        torch.empty(count, dtype=torch.float64).uniform_(
            np.log(0.5), np.log(50.0), generator=generator
        )
    )
    spread = torch.randn(count, generator=generator, dtype=torch.float64)
    return {"a": a, "x": a * torch.exp(0.3 * spread)}


def beta_inputs(generator: torch.Generator, count: int) -> dict[str, torch.Tensor]:
    """Shapes from 0.5 to 20 and limits in ``(0.01, 0.99)``."""

    def shape() -> torch.Tensor:
        return torch.exp(
            torch.empty(count, dtype=torch.float64).uniform_(
                np.log(0.5), np.log(20.0), generator=generator
            )
        )

    a, b = shape(), shape()
    u = torch.empty(count, dtype=torch.float64).uniform_(
        0.01, 0.99, generator=generator
    )
    return {"a": a, "b": b, "u": u}
