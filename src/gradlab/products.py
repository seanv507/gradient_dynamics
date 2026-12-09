"""Lyapunov spectra and norm statistics of products of (random) layer Jacobians.

Conventions
-----------
* A *layer function* ``layer_fn(l)`` returns the Jacobian of layer ``l`` (0-indexed) as a tensor of shape
  ``(*batch, n, n)``. The product is ``J = J_{L-1} ... J_0``. If ``sweeps > 0`` the layer function is called
  more than once per layer, so it must be deterministic in ``l`` (see :func:`gradlab.utils.layer_generator`).
* Log singular values are natural logs of the singular values of ``J`` (not squared). Lyapunov exponents are
  those divided by ``L``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

LayerFn = Callable[[int], torch.Tensor]

# A per-step |R_ii| below exp(NULL_LOG) can only come from an (exactly) rank-deficient layer Jacobian
# (a projection, a dead ReLU unit, a BN null direction): genuine random contraction in one layer is never this
# strong at the widths used here (the smallest singular value of an n x n Gaussian is ~ 1/n).
NULL_LOG = -25.0


@dataclass
class Spectrum:
    log_sv: torch.Tensor     # (*batch, n), sorted descending; log singular values of the product
    n_null: torch.Tensor     # (*batch,), number of exactly-null directions detected (see NULL_LOG)
    L: int

    @property
    def exponents(self) -> torch.Tensor:
        return self.log_sv / self.L


def _qr_logdiag(z: torch.Tensor):
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1).abs()
    # guard exact zeros so the log stays finite; they are flagged as nulls anyway
    return q, torch.log(d.clamp_min(torch.finfo(d.dtype).tiny))


def _forward(layer_fn: LayerFn, L: int, q: torch.Tensor | None):
    logs = None
    hit_null = None
    for l in range(L):
        j = layer_fn(l)
        if q is None:
            q = torch.eye(j.shape[-1], dtype=j.dtype, device=j.device).expand_as(j)
        q, ld = _qr_logdiag(j @ q)
        logs = ld if logs is None else logs + ld
        hn = ld < NULL_LOG
        hit_null = hn if hit_null is None else hit_null | hn
    return q, logs, hit_null


def _backward(layer_fn: LayerFn, L: int, q: torch.Tensor):
    for l in reversed(range(L)):
        q, _ = torch.linalg.qr(layer_fn(l).mT @ q)
    return q


def auto_sweeps(L: int, target: int = 50) -> int:
    """Refinement sweeps so that sweeps * L >= target. A pair of log singular values whose gap is below about
    1 / (4 * sweeps) is not yet separated, so the exponent error is at most about 1 / (4 * target)."""
    return max(1, math.ceil(target / L))


def lyapunov_spectrum(layer_fn: LayerFn, L: int, *, sweeps: int | str = "auto") -> Spectrum:
    """Log singular values of ``J = J_{L-1}...J_0`` by repeated QR (the standard Lyapunov / Benettin method).

    The plain forward QR pass gives the diagonal of R in ``J = Q R``, which equals the singular values only up to
    O(1) factors (fine for exponents when L is large, biased by O(1/L) otherwise). Each extra *sweep* runs one
    step of orthogonal iteration on ``J^T J`` (a backward pass with transposed Jacobians, then a forward pass), so
    the starting frame converges to the right singular vectors and the final forward pass returns the log
    singular values themselves. Nothing is ever multiplied out, so nothing overflows.
    """
    if sweeps == "auto":
        sweeps = auto_sweeps(L)
    q, logs, hit = _forward(layer_fn, L, None)
    for _ in range(sweeps):
        q0 = _backward(layer_fn, L, q)
        q, logs, hit = _forward(layer_fn, L, q0)
    order = torch.argsort(logs, dim=-1, descending=True)
    logs = torch.gather(logs, -1, order)
    return Spectrum(log_sv=logs, n_null=hit.sum(-1), L=L)


def log_singular_values(mats: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Exact log singular values of a short product (multiplies out directly; small cases only)."""
    mats = list(mats)
    j = mats[0]
    for m in mats[1:]:
        j = m @ j
    s = torch.linalg.svdvals(j)
    return torch.log(s)


def propagate_log_norm(step_fn: Callable[[int, torch.Tensor], torch.Tensor], x0: torch.Tensor, L: int,
                       record: bool = True) -> torch.Tensor:
    """Push a batch of vectors ``x0`` of shape ``(S, n)`` through ``L`` maps ``x <- step_fn(l, x)``.

    Returns the cumulative ``log(||x_l||^2 / ||x_0||^2)`` in float64, shape ``(S, L+1)`` (or ``(S,)`` with the
    final value only if ``record=False``). The vector is renormalised after every step so arbitrarily large or
    small growth never overflows, which also means a homogeneous ``step_fn`` sees unit-norm input.
    """
    x = x0 / x0.norm(dim=-1, keepdim=True)
    acc = torch.zeros(x0.shape[0], dtype=torch.float64, device=x0.device)
    out = [acc.clone()] if record else None
    for l in range(L):
        x = step_fn(l, x)
        nrm = x.norm(dim=-1, keepdim=True)
        acc = acc + 2.0 * torch.log(nrm.squeeze(-1).double())
        x = x / nrm
        if record:
            out.append(acc.clone())
    return torch.stack(out, dim=-1) if record else acc
