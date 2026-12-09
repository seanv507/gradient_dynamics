"""Weight initialisation schemes.

All functions return torch tensors of shape ``(*batch, n, n)``.
"""

from __future__ import annotations

import math

import torch


def gaussian(n: int, sigma2: float = 1.0, *, batch: tuple[int, ...] = (), generator: torch.Generator | None = None,
             dtype: torch.dtype = torch.float64, device: str | torch.device = "cpu") -> torch.Tensor:
    """i.i.d. Gaussian matrix with entry variance ``sigma2 / n``."""
    w = torch.randn(*batch, n, n, generator=generator, dtype=dtype, device=device)
    return w.mul_(math.sqrt(sigma2 / n))


def orthogonal(n: int, gain: float = 1.0, *, batch: tuple[int, ...] = (), generator: torch.Generator | None = None,
               dtype: torch.dtype = torch.float64, device: str | torch.device = "cpu") -> torch.Tensor:
    """Haar-distributed orthogonal matrix times ``gain`` (QR of a Gaussian with the sign fix of Mezzadri)."""
    a = torch.randn(*batch, n, n, generator=generator, dtype=dtype, device=device)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return q * d.unsqueeze(-2) * gain


def make(kind: str, n: int, scale: float, **kw) -> torch.Tensor:
    """Dispatch by name: ``kind='gaussian'`` uses ``scale`` as sigma2, ``'orthogonal'`` uses sqrt(scale) as gain,
    so that in both cases E||W x||^2 = scale * ||x||^2."""
    if kind == "gaussian":
        return gaussian(n, scale, **kw)
    if kind == "orthogonal":
        return orthogonal(n, math.sqrt(scale), **kw)
    raise ValueError(f"unknown init {kind!r}")
