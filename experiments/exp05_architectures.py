"""Experiment 5: gradient norms by architecture, linear versus nonlinear.

Measured at init, for a random Gaussian batch and the linear loss mean_b <y_b, f(x_b)> with random Gaussian y_b
(so the error signal at the output is independent of f and dLoss/dh_l = J_{>l}^T y / B; --loss mse switches to
0.5 * mean_b ||f(x_b) - y_b||^2): per-layer weight-gradient norms ||dLoss/dW_l||_F, back-propagated activation
gradient norms ||dLoss/dh_l||, first/last ratios of both, and the spread of the
end-to-end Jacobian spectrum (Lyapunov routine on per-layer Jacobians at a small width; BatchNorm nets use the
batch Jacobian). Plus: tanh order/chaos transition against mean-field chi_1, and Pre-LN stream/branch norms.

Everything runs in float64 on the CPU: several nets explode past the float32 range (e.g. 2^200).
Off-critical linear (sigma2 = 0.9, 1.1) and ReLU (sigma2 = 1.8, 2.2) nets are included to test "exponentially
unstable away from critical scale". Residual nets use c = 1 (alpha2 = 1 or 1/L).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gradlab import figures, nets, products, utils

ARCHS = {
    "linear s2=0.9": lambda n, L, **k: nets.plain_linear(n, L, 0.9, **k),
    "linear s2=1": lambda n, L, **k: nets.plain_linear(n, L, 1.0, **k),
    "linear s2=1.1": lambda n, L, **k: nets.plain_linear(n, L, 1.1, **k),
    "ReLU s2=1.8": lambda n, L, **k: nets.plain_relu(n, L, 1.8, **k),
    "ReLU s2=2 (He)": lambda n, L, **k: nets.plain_relu(n, L, 2.0, **k),
    "ReLU s2=2.2": lambda n, L, **k: nets.plain_relu(n, L, 2.2, **k),
    "tanh s2=0.8": lambda n, L, **k: nets.plain_tanh(n, L, 0.8, **k),
    "tanh s2=1": lambda n, L, **k: nets.plain_tanh(n, L, 1.0, **k),
    "tanh s2=1.5": lambda n, L, **k: nets.plain_tanh(n, L, 1.5, **k),
    "tanh s2=3": lambda n, L, **k: nets.plain_tanh(n, L, 3.0, **k),
    "residual const c=1": lambda n, L, **k: nets.residual_linear(n, L, 1.0, "const", **k),
    "residual 1/L c=1": lambda n, L, **k: nets.residual_linear(n, L, 1.0, "1/L", **k),
    "Pre-LN residual": lambda n, L, **k: nets.preln_block(n, L, 2.0, **k),
    "Pre-LN linear branch": lambda n, L, **k: nets.preln_block(n, L, 1.0, branch="linear", **k),
    "BN plain": lambda n, L, **k: nets.bn_block(n, L, 2.0, residual=False, **k),
    "BN residual": lambda n, L, **k: nets.bn_block(n, L, 2.0, residual=True, **k),
}


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp05")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--Ls", type=int, nargs="+", default=[10, 50, 200])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--jac-n", type=int, default=32, help="width for the Jacobian spectrum (single sample)")
    p.add_argument("--jac-bn-n", type=int, default=16, help="width for BN batch-Jacobian spectra")
    p.add_argument("--jac-bn-batch", type=int, default=16, help="batch for BN batch-Jacobian spectra")
    p.add_argument("--tanh-sweep", type=float, nargs="+",
                   default=[0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0])
    p.add_argument("--tanh-L", type=int, default=50)
    p.add_argument("--archs", type=str, nargs="*", default=None, help="subset of architecture names")
    p.add_argument("--loss", choices=["linear", "mse"], default="linear")
    a = p.parse_args()
    if a.quick:
        a.n, a.Ls, a.batch, a.seeds, a.jac_n, a.jac_bn_n, a.jac_bn_batch = 64, [10, 30], 32, 3, 16, 8, 8
        a.tanh_sweep, a.tanh_L = [0.8, 1.0, 1.5, 3.0], 20
    return a


def grad_run(name, n, L, B, seed, loss):
    g = utils.generator(seed)
    net = ARCHS[name](n, L, generator=g)
    X = torch.randn(B, n, generator=g, dtype=torch.float64)
    Y = torch.randn(B, n, generator=g, dtype=torch.float64)
    gn, ag = nets.per_layer_grad_norms(net, X, Y, return_activation_grads=True, loss=loss)
    gn = gn.numpy()
    extra = {"act_grad": ag.numpy()}
    with torch.no_grad():
        hs = net.hidden(X)
        extra["stream_ms"] = np.array([float((h ** 2).mean()) for h in hs])            # mean square per coord
        extra["stream_centred_var"] = np.array([float(h.var(-1, unbiased=False).mean()) for h in hs])
        if net.layers[0].residual:
            br = [lay.branch(h) for lay, h in zip(net.layers, hs[:-1])]
            extra["branch_over_stream"] = np.array([float((b.norm(dim=-1) / h.norm(dim=-1)).mean())
                                                    for b, h in zip(br, hs[:-1])])
        if "tanh" in name:
            pre = [h @ lay.weight.T for lay, h in zip(net.layers, hs[:-1])]
            extra["q"] = np.array([float((p ** 2).mean()) for p in pre])
    return gn, extra


def jac_spectrum(name, L, S, seed, n_single, n_bn, b_bn):
    """Lyapunov spectrum of the end-to-end Jacobian at init, stacked over S inits."""
    per_layer = None
    for s in range(S):
        g = utils.generator(seed * 1000 + s)
        if name.startswith("BN"):
            net = ARCHS[name](n_bn, L, generator=g)
            x = torch.randn(b_bn, n_bn, generator=g, dtype=torch.float64)
        else:
            net = ARCHS[name](n_single, L, generator=g)
            x = torch.randn(n_single, generator=g, dtype=torch.float64)
        jacs = nets.layer_jacobians(net, x)
        if per_layer is None:
            per_layer = [[] for _ in range(L)]
        for l, j in enumerate(jacs):
            per_layer[l].append(j)
    stacked = [torch.stack(js) for js in per_layer]
    return products.lyapunov_spectrum(lambda l: stacked[l], L)


def main():
    a = args()
    out = utils.outdir(a.out)
    names = a.archs or list(ARCHS)
    n = a.n

    grad_rows, layer_rows, spread_rows = [], [], []
    G = {}
    EX = {}
    for name in names:
        for L in a.Ls:
            with utils.Timer(f"{name} L={L}"):
                gns, exs = [], []
                for s in range(a.seeds):
                    gn, ex = grad_run(name, n, L, a.batch, a.seed * 100_000 + L * 100 + s, a.loss)
                    gns.append(gn)
                    exs.append(ex)
            gns = np.array(gns)                              # (S, L)
            G[(name, L)] = gns
            EX[(name, L)] = {k: np.array([e[k] for e in exs]) for k in exs[0]}
            lg = np.log10(gns)
            ratio = lg[:, 0] - lg[:, -1]
            finite = np.isfinite(ratio)
            m, lo, hi = utils.band(ratio[finite]) if finite.any() else (math.nan,) * 3
            la = np.log10(EX[(name, L)]["act_grad"])         # (S, L): ||dLoss/dh_l||, l = 0..L-1
            ar = la[:, 0] - la[:, -1]
            am, alo, ahi = utils.band(ar)
            grad_rows.append(dict(arch=name, L=L, seeds=a.seeds, log10_first_over_last_mean=float(m),
                                  log10_first_over_last_p10=float(lo), log10_first_over_last_p90=float(hi),
                                  n_nonfinite=int((~finite).sum()),
                                  log10_grad_last_mean=float(np.nanmean(lg[:, -1])),
                                  log10_grad_first_mean=float(np.nanmean(lg[:, 0])),
                                  log10_grad_overall_mean=float(np.nanmean(np.log10(np.sqrt((gns ** 2).sum(1))))),
                                  act_log10_first_over_last_mean=float(am), act_log10_first_over_last_p10=float(alo),
                                  act_log10_first_over_last_p90=float(ahi)))
            mm, ll, hh = utils.band(lg)
            ma, lla, hha = utils.band(la)
            layer_rows.append(utils.table(dict(arch=name, L=L), layer=np.arange(1, L + 1),
                                          log10_grad_mean=mm, log10_grad_p10=ll, log10_grad_p90=hh,
                                          log10_actgrad_input_mean=ma, log10_actgrad_input_p10=lla,
                                          log10_actgrad_input_p90=hha))
            with utils.Timer(f"  jacobian spectrum {name} L={L}"):
                sp = jac_spectrum(name, L, a.seeds, a.seed * 7 + L, a.jac_n, a.jac_bn_n, a.jac_bn_batch)
            ex = sp.exponents.numpy()
            nn_ = sp.n_null.numpy()
            k = int(nn_.max())
            body = ex[:, : ex.shape[1] - k] if k > 0 else ex
            spread = body[:, 0] - body[:, -1]
            spread_rows.append(dict(arch=name, L=L, dim=ex.shape[1], null_dirs_min=int(nn_.min()),
                                    null_dirs_max=k, top_exp=float(body[:, 0].mean()),
                                    bottom_nonnull_exp=float(body[:, -1].mean()),
                                    spread_exp=float(spread.mean()),
                                    log10_cond_nonnull=float((spread * L / math.log(10)).mean()),
                                    std_exp=float(body.std(axis=1).mean())))
    utils.write_csv(out / "grad_ratio.csv", grad_rows)
    utils.write_csv(out / "grad_per_layer.csv", layer_rows)
    utils.write_csv(out / "jacobian_spread.csv", spread_rows)

    # ---- tanh transition sweep
    tanh_rows = []
    for s2 in a.tanh_sweep:
        q, chi = nets.chi1_tanh(s2)
        rates = []
        for s in range(a.seeds):
            g = utils.generator(a.seed * 31 + s + int(1000 * s2))
            net = nets.plain_tanh(n, a.tanh_L, s2, generator=g)
            X = torch.randn(a.batch, n, generator=g, dtype=torch.float64)
            Y = torch.randn(a.batch, n, generator=g, dtype=torch.float64)
            _, ag = nets.per_layer_grad_norms(net, X, Y, return_activation_grads=True, loss=a.loss)
            lg = np.log(ag.numpy())
            # per-layer growth rate of ||dLoss/dh_l|| going backwards (towards the input), fitted over layers
            # l >= L/4, after the forward variance q_l has settled near q*
            ls = np.arange(a.tanh_L)
            sel = ls >= a.tanh_L // 4
            rates.append(-np.polyfit(ls[sel], lg[sel], 1)[0])
        m, lo, hi = utils.band(rates)
        tanh_rows.append(dict(sigma_w2=s2, q_star=q, chi1=chi, half_log_chi1=0.5 * math.log(chi),
                              rate_mean=float(m), rate_p10=float(lo), rate_p90=float(hi)))
    utils.write_csv(out / "tanh_transition.csv", tanh_rows)
    utils.write_json(out / "meta.json", dict(args=vars(a)))

    # Pre-LN stream / branch statistics
    pre_rows = []
    for arch, branch in (("Pre-LN residual", "ReLU"), ("Pre-LN linear branch", "linear")):
        if arch not in names:
            continue
        for L in a.Ls:
            ex = EX[(arch, L)]
            ms, cv, r = (ex[k].mean(0) for k in ("stream_ms", "stream_centred_var", "branch_over_stream"))
            pre_rows.append(utils.table(dict(branch=branch, L=L), layer=np.arange(1, L + 1), stream_ms_before=ms[:L],
                                        stream_centred_var_before=cv[:L], branch_over_stream=r[:L]))
    if pre_rows:
        utils.write_csv(out / "preln_stream.csv", pre_rows)

    figures.plot_exp05(out)

    for r in grad_rows:
        print(f"{r['arch']:20s} L={r['L']:4d} log10 W first/last = {r['log10_first_over_last_mean']:9.3f} "
              f"[{r['log10_first_over_last_p10']:.3f}, {r['log10_first_over_last_p90']:.3f}]  "
              f"act first/last = {r['act_log10_first_over_last_mean']:9.3f}  overall log10||grad|| = "
              f"{r['log10_grad_overall_mean']:8.3f} nonfinite={r['n_nonfinite']}")
    for r in spread_rows:
        print(r)
    for r in tanh_rows:
        print(r)


if __name__ == "__main__":
    main()
