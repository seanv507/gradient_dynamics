import math

import numpy as np
import pytest
import torch

from gradlab import init, nets, products, saxe, utils


def test_orthogonal_singular_values_are_one():
    g = utils.generator(0)
    for n in (4, 33, 128):
        W = init.orthogonal(n, generator=g)
        s = torch.linalg.svdvals(W)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-12)
    Wb = init.orthogonal(16, gain=2.0, batch=(5,), generator=g)
    assert torch.allclose(torch.linalg.svdvals(Wb), torch.full((5, 16), 2.0, dtype=Wb.dtype), atol=1e-12)


def test_gaussian_entry_variance():
    W = init.gaussian(200, 2.0, batch=(20,), generator=utils.generator(1))
    assert abs(W.var().item() * 200 / 2.0 - 1.0) < 0.01


# Small products only: the multiplied-out reference SVD itself loses singular values below ~1e-13 * s_max,
# which is the reason the Lyapunov routine exists. Convergence for nearly-degenerate pairs needs many sweeps.
@pytest.mark.parametrize("n,L,sweeps", [(6, 3, 300), (8, 12, 100), (5, 8, 100)])
def test_lyapunov_matches_svd(n, L, sweeps):
    mats = [init.gaussian(n, 1.0, generator=utils.layer_generator(3, l)) for l in range(L)]
    exact = torch.sort(products.log_singular_values(mats), descending=True).values
    spec = products.lyapunov_spectrum(lambda l: mats[l], L, sweeps=sweeps)
    assert torch.allclose(spec.log_sv, exact, atol=1e-6), (spec.log_sv, exact)
    assert int(spec.n_null) == 0


def test_lyapunov_auto_sweeps_accuracy():
    # default (auto) sweeps: exponent error should be ~1e-2 or better on a realistic small-L case
    n, L = 64, 5
    mats = [init.gaussian(n, 1.0, generator=utils.layer_generator(3, l)) for l in range(L)]
    exact = torch.sort(products.log_singular_values(mats), descending=True).values
    spec = products.lyapunov_spectrum(lambda l: mats[l], L)
    assert (spec.exponents - exact / L).abs().max() < 1e-2
    assert abs(spec.log_sv.sum() - exact.sum()) < 1e-8   # log|det| is exact for any number of sweeps


def test_lyapunov_batched_and_regenerated_layers():
    n, L, B = 7, 10, 4
    fn = lambda l: init.gaussian(n, 1.0, batch=(B,), generator=utils.layer_generator(5, l))
    spec = products.lyapunov_spectrum(fn, L, sweeps=300)
    mats = [fn(l) for l in range(L)]
    exact = torch.sort(products.log_singular_values(mats), descending=True).values
    assert torch.allclose(spec.log_sv, exact, atol=1e-6)


def test_lyapunov_does_not_overflow_and_detects_nulls():
    n, L = 16, 2000
    spec = products.lyapunov_spectrum(lambda l: init.gaussian(n, 4.0, generator=utils.layer_generator(9, l)), L,
                                      sweeps=0)
    assert torch.isfinite(spec.log_sv).all()
    # top exponent of a Gaussian product with sigma2 = 4 is about 0.5 log 4 + O(1/n)
    assert abs(spec.exponents[0].item() - 0.5 * math.log(4.0)) < 0.1
    P = torch.eye(n, dtype=torch.float64)
    P[0, 0] = 0.0  # a projection: exactly one null direction
    spec2 = products.lyapunov_spectrum(lambda l: P @ init.gaussian(n, 1.0, generator=utils.layer_generator(9, l)),
                                       30, sweeps=1)
    assert int(spec2.n_null) >= 1


def test_propagate_log_norm_linear_identity():
    W = init.gaussian(12, 1.0, generator=utils.generator(2))
    x = torch.randn(3, 12, dtype=torch.float64)
    traj = products.propagate_log_norm(lambda l, v: v @ W.T, x, 5)
    J = torch.linalg.matrix_power(W, 5)
    direct = torch.log((x @ J.T).norm(dim=-1) ** 2 / x.norm(dim=-1) ** 2)
    assert torch.allclose(traj[:, -1], direct, atol=1e-10)


def test_mode_equation_matches_logistic_for_N2():
    t = np.linspace(0, 8, 200)
    for u0, s in [(1e-4, 1.0), (1e-2, 3.0), (0.5, 2.0)]:
        u = saxe.integrate_mode(u0, s, 2, t)[:, 0]
        assert np.allclose(u, saxe.logistic(t, u0, s), rtol=1e-6, atol=1e-10)
    # plateau time for N=2 to reach s/2 is (tau / 2s) log((s - u0) / u0)
    u0, s = 1e-6, 2.0
    assert abs(saxe.time_to_reach(u0, s, 2) - math.log((s - u0) / u0) / (2 * s)) < 1e-8


def test_saxe_gradient_matches_autograd():
    g = utils.generator(4)
    Ws = [torch.randn(2, 5, 5, generator=g, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    Syx = torch.randn(5, 5, generator=g, dtype=torch.float64)
    saxe.loss(Ws, Syx).sum().backward()
    for w, gw in zip(Ws, saxe.grads([w.detach() for w in Ws], Syx)):
        assert torch.allclose(w.grad, gw, atol=1e-10)


def test_balanced_aligned_init():
    g = utils.generator(6)
    X, Y, U, V, sv = saxe.whitened_data(6, 50, [3, 2, 1], generator=g)
    Sxx, Syx = saxe.input_output_stats(X, Y)
    assert torch.allclose(Sxx, torch.eye(6, dtype=Sxx.dtype), atol=1e-12)
    Ws = saxe.balanced_aligned_init(6, 4, torch.tensor([0.3, 0.7]), U, V, generator=g)
    W = saxe.product(Ws)
    assert torch.allclose(W[1], 0.7 ** 4 * U @ V.T, atol=1e-12)
    assert saxe.conservation(Ws).abs().max() < 1e-12


def test_layer_jacobian_of_linear_net_is_weight():
    net = nets.plain_linear(6, 3, generator=utils.generator(0))
    jac = nets.layer_jacobians(net, torch.randn(6, dtype=torch.float64))
    for j, lay in zip(jac, net.layers):
        assert torch.allclose(j, lay.weight.detach())


def test_chi1_tanh_critical_point():
    q, chi = nets.chi1_tanh(1.0)
    assert q < 1e-2 and abs(chi - 1.0) < 1e-2
    assert nets.chi1_tanh(0.8)[1] < 1.0 < nets.chi1_tanh(3.0)[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_float32_gpu_log_norm_agrees_with_float64_cpu():
    n, L = 128, 100
    Ws = [init.gaussian(n, 1.0, generator=utils.layer_generator(1, l)) for l in range(L)]
    x = torch.randn(4, n, dtype=torch.float64)
    a = products.propagate_log_norm(lambda l, v: v @ Ws[l].T, x, L, record=False)
    Wc = [w.float().cuda() for w in Ws]
    b = products.propagate_log_norm(lambda l, v: v @ Wc[l].T, x.float().cuda(), L, record=False).cpu()
    assert torch.allclose(a, b, atol=1e-4)
