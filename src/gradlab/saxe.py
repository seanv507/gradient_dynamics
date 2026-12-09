"""Deep linear network learning dynamics (Saxe, McClelland & Ganguli 2014).

With whitened inputs (Sigma_xx = I) and Sigma_yx = U S V^T the squared loss of a depth-N linear net
``W = W_N ... W_1`` is ``0.5 ||Sigma_yx - W||_F^2 + const``. Gradient flow is ``tau dW_l/dt = -dLoss/dW_l``;
gradient descent with step ``lr`` advances time by ``lr * tau`` per step.

All weight tensors carry an optional leading batch axis so several runs (e.g. several init scales) train in
lock-step.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.integrate import quad, solve_ivp


# ----------------------------------------------------------------------------------------- mode equation

def mode_rhs(u, N: int, s, tau: float = 1.0):
    return N * np.power(np.maximum(u, 0.0), 2.0 - 2.0 / N) * (s - u) / tau


def integrate_mode(u0, s, N: int, t_eval, tau: float = 1.0, rtol=1e-10, atol=1e-14) -> np.ndarray:
    """Integrate tau du/dt = N u^(2-2/N) (s-u) for each (u0_i, s_i); returns array (len(t_eval), k).

    Integrates in log u (the dynamics spans many decades during the plateau), with a stiff solver.
    """
    u0 = np.atleast_1d(np.asarray(u0, float))
    s = np.broadcast_to(np.atleast_1d(np.asarray(s, float)), u0.shape).copy()
    t_eval = np.asarray(t_eval, float)

    def rhs(t, y):  # y = log u
        u = np.exp(y)
        return N * np.power(u, 1.0 - 2.0 / N) * (s - u) / tau

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), np.log(u0), t_eval=t_eval, method="LSODA",
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.exp(sol.y.T)


def logistic(t, u0, s, tau: float = 1.0):
    """Closed-form N = 2 solution: tau du/dt = 2 u (s - u)."""
    e = np.exp(2.0 * s * np.asarray(t) / tau)
    return s * u0 * e / (s - u0 + u0 * e)


def time_to_reach(u0: float, s: float, N: int, frac: float = 0.5, tau: float = 1.0) -> float:
    """Exact time for the mode equation to go from u0 to frac * s (quadrature in log u)."""
    target = frac * s
    if u0 >= target:
        return 0.0

    def integrand(y):
        u = math.exp(y)
        return tau / (N * u ** (1.0 - 2.0 / N) * (s - u))

    val, _ = quad(integrand, math.log(u0), math.log(target), limit=500, epsabs=0, epsrel=1e-10)
    return val


# --------------------------------------------------------------------------------------- data / init

def whitened_data(n: int, P: int, s, generator=None, dtype=torch.float64):
    """Inputs X (n x P) with X X^T / P = I exactly, targets Y = M X with M = U diag(s) V^T (random U, V)."""
    from .init import orthogonal
    a = torch.randn(n, P, generator=generator, dtype=dtype)
    q, _ = torch.linalg.qr(a.T)               # P x n orthonormal columns
    X = math.sqrt(P) * q.T                     # X X^T = P I
    U = orthogonal(n, generator=generator, dtype=dtype)
    V = orthogonal(n, generator=generator, dtype=dtype)
    sv = torch.zeros(n, dtype=dtype)
    sv[: len(s)] = torch.as_tensor(s, dtype=dtype)
    M = U @ torch.diag(sv) @ V.T
    Y = M @ X
    return X, Y, U, V, sv


def input_output_stats(X, Y):
    P = X.shape[1]
    return X @ X.T / P, Y @ X.T / P


def balanced_aligned_init(n: int, N: int, eps, U, V, generator=None) -> list[torch.Tensor]:
    """W_1 = R_1 eps V^T, W_l = R_l eps R_{l-1}^T, W_N = U eps R_{N-1}^T with random orthogonal R_l.

    Every mode starts at per-layer strength eps, so the end-to-end map is eps^N U V^T, and the init is
    balanced (W_{l+1}^T W_{l+1} = W_l W_l^T). ``eps`` may be a 1-D tensor: a leading batch axis is added.
    """
    from .init import orthogonal
    eps = torch.as_tensor(eps, dtype=U.dtype).reshape(-1, 1, 1)
    Rs = [orthogonal(n, generator=generator, dtype=U.dtype) for _ in range(N - 1)]
    frames = [V] + Rs + [U]                  # frames[l] is the input frame of W_{l+1}... output frame
    Ws = []
    for l in range(N):
        Ws.append(eps * (frames[l + 1] @ frames[l].T).unsqueeze(0))
    return Ws


def gaussian_small_init(n: int, N: int, eps, generator=None, dtype=torch.float64) -> list[torch.Tensor]:
    """Random Gaussian init with entry std eps/sqrt(n) (so typical per-layer gain eps), unaligned, unbalanced."""
    eps = torch.as_tensor(eps, dtype=dtype).reshape(-1, 1, 1)
    return [eps * torch.randn(eps.shape[0], n, n, generator=generator, dtype=dtype) / math.sqrt(n)
            for _ in range(N)]


# ---------------------------------------------------------------------------------------------- training

def product(Ws: list[torch.Tensor]) -> torch.Tensor:
    W = Ws[0]
    for w in Ws[1:]:
        W = w @ W
    return W


def loss(Ws, Syx) -> torch.Tensor:
    """0.5 ||Sigma_yx - W||_F^2 (the whitened-input loss up to a constant)."""
    return 0.5 * ((Syx - product(Ws)) ** 2).sum((-2, -1))


def grads(Ws, Syx) -> list[torch.Tensor]:
    """dLoss/dW_l = -(W_N..W_{l+1})^T (Sigma_yx - W) (W_{l-1}..W_1)^T."""
    N = len(Ws)
    n = Ws[0].shape[-1]
    eye = torch.eye(n, dtype=Ws[0].dtype).expand_as(Ws[0])
    pre = [eye]                                # pre[l] = W_{l-1}..W_0  (product of layers below l)
    for w in Ws[:-1]:
        pre.append(w @ pre[-1])
    E = Syx - Ws[-1] @ pre[-1]
    out = [None] * N
    post = eye                                 # W_{N-1}..W_{l+1}
    for l in reversed(range(N)):
        out[l] = -(post.mT @ E @ pre[l].mT)
        post = post @ Ws[l]
    return out


def conservation(Ws) -> torch.Tensor:
    """||W_{l+1}^T W_{l+1} - W_l W_l^T||_F for l = 1..N-1, shape (batch, N-1)."""
    return torch.stack([(Ws[l + 1].mT @ Ws[l + 1] - Ws[l] @ Ws[l].mT).flatten(-2).norm(dim=-1)
                        for l in range(len(Ws) - 1)], dim=-1)


def record_schedule(steps: int, records: int) -> np.ndarray:
    """Step indices to record: half log-spaced (resolves fast early dynamics), half linear."""
    lg = np.unique(np.round(np.geomspace(1, max(steps, 1), records // 2)).astype(int))
    li = np.unique(np.round(np.linspace(0, steps, records // 2)).astype(int))
    return np.union1d(np.union1d(lg, li), [0, steps])


def train_gd(Ws, Syx, lr: float, steps: int, record_every, U=None, V=None, stop_when=None):
    """Full-batch gradient descent. Records time, loss, mode strengths diag(U^T W V) (if U, V given),
    singular values of W and the conservation residuals every ``record_every`` steps (an int), or at the step
    indices in ``record_every`` (an array, see :func:`record_schedule`).

    ``stop_when(rec)`` may end training early (checked at record points)."""
    Ws = [w.clone() for w in Ws]
    rec = {"t": [], "loss": [], "modes": [], "sv": [], "cons": []}

    def record(k):
        W = product(Ws)
        rec["t"].append(k * lr)
        rec["loss"].append(loss(Ws, Syx))
        if U is not None:
            rec["modes"].append(torch.diagonal(U.T @ W @ V, dim1=-2, dim2=-1))
        rec["sv"].append(torch.linalg.svdvals(W))
        rec["cons"].append(conservation(Ws) if len(Ws) > 1 else torch.zeros(W.shape[0], 0))

    if isinstance(record_every, (int, np.integer)):
        rec_set = set(range(0, steps + 1, int(record_every)))
    else:
        rec_set = set(int(k) for k in record_every)
    with torch.no_grad():
        for k in range(steps + 1):
            if k in rec_set:
                record(k)
                if stop_when is not None and stop_when(rec):
                    break
            if k == steps:
                break
            g = grads(Ws, Syx)
            for w, gw in zip(Ws, g):
                w.sub_(lr * gw)
                if not torch.isfinite(w).all():
                    rec["diverged"] = True
                    return Ws, _stack(rec)
    return Ws, _stack(rec)


def _stack(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            out[k] = torch.stack(v).numpy()
        elif isinstance(v, list):
            out[k] = np.asarray(v)
        else:
            out[k] = v
    return out


def hessian_eigs(Ws: list[torch.Tensor], Syx: torch.Tensor) -> np.ndarray:
    """All Hessian eigenvalues of the loss at weights Ws (no batch axis), by full autograd Hessian."""
    shapes = [w.shape for w in Ws]
    sizes = [w.numel() for w in Ws]
    theta0 = torch.cat([w.reshape(-1) for w in Ws])

    def f(theta):
        parts = torch.split(theta, sizes)
        ws = [p.reshape(s) for p, s in zip(parts, shapes)]
        return loss(ws, Syx)

    H = torch.autograd.functional.hessian(f, theta0)
    return torch.linalg.eigvalsh(H).numpy()
