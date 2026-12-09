"""Network builders. Every network is a stack of ``L`` width-``n`` layers acting on row batches ``(B, n)``.

Each builder returns a :class:`Net` exposing

* ``forward(X)`` and ``hidden(X)`` (all intermediate states),
* :func:`layer_jacobians` / :func:`end_to_end_jacobian` at init,
* :func:`per_layer_grad_norms` for a scalar loss.

Weights are bias-free with entry variance ``sigma2 / n`` (Gaussian) unless stated otherwise.
"""

from __future__ import annotations

import torch
from torch import nn

from . import init as winit

LN_EPS = 1e-5
BN_EPS = 1e-5


def layer_norm(h: torch.Tensor) -> torch.Tensor:
    """Parameter-free LayerNorm over the feature axis: subtract mean, divide by std."""
    mu = h.mean(-1, keepdim=True)
    c = h - mu
    return c / torch.sqrt((c * c).mean(-1, keepdim=True) + LN_EPS)


def batch_norm(h: torch.Tensor) -> torch.Tensor:
    """Parameter-free BatchNorm with batch statistics (training mode) over axis 0."""
    mu = h.mean(0, keepdim=True)
    c = h - mu
    return c / torch.sqrt((c * c).mean(0, keepdim=True) + BN_EPS)


class Layer(nn.Module):
    """One layer ``h -> phi(h)`` holding a single weight matrix ``W`` (applied as ``h @ W.T``)."""

    batch_coupled = False  # True if the output for one sample depends on the other samples (BatchNorm)
    residual = False

    def __init__(self, w: torch.Tensor, kind: str):
        super().__init__()
        self.weight = nn.Parameter(w)
        self.kind = kind

    def branch(self, h: torch.Tensor) -> torch.Tensor:
        W = self.weight
        k = self.kind
        if k == "linear":
            return h @ W.T
        if k == "relu":
            return torch.relu(h @ W.T)
        if k == "tanh":
            return torch.tanh(h @ W.T)
        if k == "ln_linear":
            return layer_norm(h @ W.T)
        if k == "scalar_norm":
            y = h @ W.T
            return y / y.norm(dim=-1, keepdim=True)
        if k == "res_linear":
            return h @ W.T
        if k == "preln":
            return torch.relu(layer_norm(h) @ W.T)
        if k == "preln_linear":
            return layer_norm(h) @ W.T
        if k in ("bn_relu", "res_bn_relu"):
            return torch.relu(batch_norm(h @ W.T))
        if k == "bn_linear":
            return batch_norm(h @ W.T)
        raise ValueError(k)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b = self.branch(h)
        return h + b if self.residual else b


def _layer(w, kind):
    lay = Layer(w, kind)
    lay.residual = kind in ("res_linear", "preln", "preln_linear", "res_bn_relu")
    lay.batch_coupled = kind in ("bn_relu", "res_bn_relu", "bn_linear")
    return lay


class Net(nn.Module):
    def __init__(self, layers: list[Layer], name: str):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.name = name

    @property
    def L(self) -> int:
        return len(self.layers)

    @property
    def batch_coupled(self) -> bool:
        return any(l.batch_coupled for l in self.layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lay in self.layers:
            x = lay(x)
        return x

    def hidden(self, x: torch.Tensor) -> list[torch.Tensor]:
        """[x_0, x_1, ..., x_L]."""
        hs = [x]
        for lay in self.layers:
            x = lay(x)
            hs.append(x)
        return hs


# --------------------------------------------------------------------------------------------------- builders

def _weights(n, L, kind="gaussian", scale=1.0, generator=None, dtype=torch.float64, device="cpu"):
    return [winit.make(kind, n, scale, generator=generator, dtype=dtype, device=device) for _ in range(L)]


def plain_linear(n, L, sigma2=1.0, init="gaussian", **kw) -> Net:
    """x -> W x."""
    return Net([_layer(w, "linear") for w in _weights(n, L, init, sigma2, **kw)], f"linear s2={sigma2:g}")


def residual_linear(n, L, c=1.0, scaling="const", branch="gaussian", **kw) -> Net:
    """x -> x + A x with A entry variance alpha2/n, alpha2 = c (``scaling='const'``) or c/L (``'1/L'``).
    ``branch='orthogonal'`` uses A = sqrt(alpha2) * O with O Haar orthogonal (same E||A x||^2)."""
    alpha2 = c if scaling == "const" else c / L
    return Net([_layer(w, "res_linear") for w in _weights(n, L, branch, alpha2, **kw)],
               f"residual {scaling} c={c:g}")


def ln_linear(n, L, sigma2=1.0, **kw) -> Net:
    """x -> LN(W x) with parameter-free LN."""
    return Net([_layer(w, "ln_linear") for w in _weights(n, L, "gaussian", sigma2, **kw)], "LN linear")


def scalar_norm_linear(n, L, sigma2=1.0, **kw) -> Net:
    """x -> W x / ||W x||."""
    return Net([_layer(w, "scalar_norm") for w in _weights(n, L, "gaussian", sigma2, **kw)], "scalar-norm linear")


def plain_relu(n, L, sigma2=2.0, **kw) -> Net:
    return Net([_layer(w, "relu") for w in _weights(n, L, "gaussian", sigma2, **kw)], f"ReLU s2={sigma2:g}")


def plain_tanh(n, L, sigma_w2=1.0, **kw) -> Net:
    return Net([_layer(w, "tanh") for w in _weights(n, L, "gaussian", sigma_w2, **kw)], f"tanh s2={sigma_w2:g}")


def preln_block(n, L, sigma2=2.0, branch="relu", **kw) -> Net:
    """Pre-LN residual: x -> x + ReLU(W LN(x)) (branch="relu"), or x -> x + W LN(x) (branch="linear").

    The linear branch has zero mean; with sigma2 = 1 it adds the same per-coordinate variance per block as the
    ReLU branch does with sigma2 = 2.
    """
    kind = {"relu": "preln", "linear": "preln_linear"}[branch]
    name = "Pre-LN residual" if branch == "relu" else "Pre-LN linear branch"
    return Net([_layer(w, kind) for w in _weights(n, L, "gaussian", sigma2, **kw)], name)


def bn_block(n, L, sigma2=2.0, residual=False, **kw) -> Net:
    """BatchNorm block with batch statistics: x -> ReLU(BN(W x)), or x -> x + ReLU(BN(W x)) if residual."""
    kind = "res_bn_relu" if residual else "bn_relu"
    return Net([_layer(w, kind) for w in _weights(n, L, "gaussian", sigma2, **kw)],
               "BN residual" if residual else "BN plain")


# ------------------------------------------------------------------------------------------------- Jacobians

def layer_jacobians(net: Net, x: torch.Tensor) -> list[torch.Tensor]:
    """Per-layer input-output Jacobians at the forward trajectory of ``x``.

    ``x`` of shape ``(n,)`` gives ``(n, n)`` Jacobians of a single sample (not valid for batch-coupled nets).
    ``x`` of shape ``(B, n)`` gives the ``(B n, B n)`` *batch* Jacobians (row-major flattening), which is what a
    BatchNorm net has.
    """
    single = x.dim() == 1
    if single and net.batch_coupled:
        raise ValueError("batch-coupled net needs a batch input")
    h = x.detach()
    jacs = []
    for lay in net.layers:
        shape = (1, -1) if single else tuple(h.shape)

        def f(v, lay=lay, shape=shape):
            return lay(v.reshape(shape)).reshape(-1)

        jacs.append(torch.func.jacrev(f)(h.reshape(-1)).detach())
        with torch.no_grad():
            h = lay(h.reshape(shape)).reshape(h.shape)
    return jacs


def end_to_end_jacobian(net: Net, x: torch.Tensor) -> torch.Tensor:
    jacs = layer_jacobians(net, x)
    j = jacs[0]
    for m in jacs[1:]:
        j = m @ j
    return j


def per_layer_grad_norms(net: Net, X: torch.Tensor, Y: torch.Tensor, return_activation_grads: bool = False,
                         loss: str = "mse"):
    """Frobenius norms of dLoss/dW_l.

    ``loss='mse'``: 0.5 * mean_b ||f(X)_b - Y_b||^2. ``loss='linear'``: mean_b <Y_b, f(X)_b>, whose output error
    signal Y/B does not depend on f, so dLoss/dh_l = J_{>l}^T Y / B isolates the Jacobian (with the squared loss
    the f-dependent part of the error grows in the opposite direction to the Y part and the two can cancel).

    With ``return_activation_grads`` also returns ||dLoss/dh_l||_F for the input h_l of every layer
    (l = 0..L-1), i.e. the back-propagated signal the mean-field chi_1 describes. The two differ in an important
    way: ||dLoss/dW_l|| ~ ||dLoss/dh_{l+1}|| * ||h_l|| multiplies a backward factor by a forward one, and in a
    plain net at scale sigma2 these cancel across layers (both are powers of sigma), so weight-gradient norms are
    flat in l even when the activation gradients vanish or explode exponentially.
    """
    net.zero_grad(set_to_none=True)
    X = X.detach().clone().requires_grad_(return_activation_grads)
    hs = []
    h = X
    for lay in net.layers:
        if return_activation_grads and h is not X:
            h.retain_grad()
        hs.append(h)
        h = lay(h)
    if loss == "mse":
        val = 0.5 * ((h - Y) ** 2).sum(-1).mean()
    elif loss == "linear":
        val = (h * Y).sum(-1).mean()
    else:
        raise ValueError(loss)
    val.backward()
    wg = torch.stack([lay.weight.grad.norm() for lay in net.layers]).detach()
    if not return_activation_grads:
        return wg
    ag = torch.stack([hh.grad.norm() for hh in hs]).detach()
    return wg, ag


def chi1_tanh(sigma_w2: float, sigma_b2: float = 0.0, n_quad: int = 101, iters: int = 2000) -> tuple[float, float]:
    """Mean-field (q*, chi_1) for tanh: q* = sigma_w2 E[tanh(sqrt(q*) z)^2] + sigma_b2,
    chi_1 = sigma_w2 E[tanh'(sqrt(q*) z)^2], by Gauss-Hermite quadrature."""
    import numpy as np
    z, w = np.polynomial.hermite_e.hermegauss(n_quad)
    w = w / w.sum()
    q = 1.0
    for _ in range(iters):
        q_new = sigma_w2 * np.sum(w * np.tanh(np.sqrt(q) * z) ** 2) + sigma_b2
        if abs(q_new - q) < 1e-14:
            q = q_new
            break
        q = q_new
    chi = sigma_w2 * np.sum(w * (1.0 / np.cosh(np.sqrt(q) * z)) ** 4)
    return float(q), float(chi)


def effective_rank(X: torch.Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(p)), p = normalised singular values."""
    s = torch.linalg.svdvals(X)
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def mean_abs_cosine(X: torch.Tensor) -> float:
    """Mean |cos| between distinct rows of X."""
    Xn = X / X.norm(dim=-1, keepdim=True)
    G = Xn @ Xn.T
    B = G.shape[0]
    off = G[~torch.eye(B, dtype=torch.bool, device=G.device)]
    return float(off.abs().mean())

