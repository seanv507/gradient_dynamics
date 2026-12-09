"""Experiment 6: normalization and the linear Lyapunov spectrum.

Claim: scalar normalization subtracts the common drift but leaves the differences lambda_i - lambda_j unchanged,
so the normalized Jacobian has exponents lambda_i - lambda_1 <= 0 (plus the projected-out radial direction):
it contracts in every non-radial direction. Normalization fixes scale, not conditioning (rank collapse).
BatchNorm across the batch instead pushes the sample Gram matrix towards orthogonality (Daneshmand et al.).

Method
------
* Spectra (float64, CPU): for the same Gaussian weights W_l (sigma2 = 1) we compute
  - plain: exponents lambda_i of W_L...W_1,
  - scalar norm: x -> W x / ||W x||, layer Jacobian (I - y y^T) W / ||W x|| with y the normalised output,
  - mean-centred plain: exponents mu_i of (C W_L)...(C W_1), C = I - 11^T/n,
  - LayerNorm: x -> sqrt(n) C W x / ||C W x|| (parameter-free LN with eps = 0), Jacobian
    (sqrt(n)/||z||) (I - z z^T/||z||^2) C W.
  Prediction: scalar norm = {lambda_i - lambda_1, i >= 2} plus one null direction; LN = {mu_i - mu_1, i >= 2}
  plus the null directions (the radial one; the all-ones direction is already null in C W).
  Null directions are detected from exactly-vanishing QR pivots (see gradlab.products.NULL_LOG) and excluded
  from the comparison.
* Representations: a batch of B = 64 Gaussian inputs pushed through plain, scalar-norm, LN and BN (x -> BN(W x),
  batch statistics, no affine) nets; per depth we record the effective rank of the row-normalised representation
  and the mean |cos| between samples.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gradlab import figures, init, nets, products, utils


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp06")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--Ls", type=int, nargs="+", default=[50, 200])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--rank-ns", type=int, nargs="+", default=[64, 256], help="widths for the representation study")
    p.add_argument("--rank-L", type=int, default=200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--skip-spectra", action="store_true",
                   help="reuse spectra.csv / spectra_summary.csv from --out instead of recomputing")
    a = p.parse_args()
    if a.quick:
        a.n, a.Ls, a.seeds, a.rank_ns, a.rank_L = 48, [20, 60], 4, [32], 40
    return a


def spectra_for(n, L, S, seed):
    dt = torch.float64
    C = torch.eye(n, dtype=dt) - torch.full((n, n), 1.0 / n, dtype=dt)
    Wf = lambda l: init.gaussian(n, 1.0, batch=(S,), generator=utils.layer_generator(seed, l))
    x0 = torch.randn(S, n, generator=utils.generator(seed + 1), dtype=dt)

    # forward trajectories for scalar norm and LN, with the realised log-norm drift of the forward vector
    hs, hl = [x0 / x0.norm(dim=-1, keepdim=True)], [math.sqrt(n) * x0 / x0.norm(dim=-1, keepdim=True)]
    drift_s = torch.zeros(S, dtype=dt)
    drift_l = torch.zeros(S, dtype=dt)
    for l in range(L):
        W = Wf(l)
        y = torch.einsum("sij,sj->si", W, hs[-1])
        drift_s += torch.log(y.norm(dim=-1))
        hs.append(y / y.norm(dim=-1, keepdim=True))
        z = torch.einsum("ij,sj->si", C, torch.einsum("sij,sj->si", W, hl[-1]))
        drift_l += torch.log(z.norm(dim=-1) / math.sqrt(n))
        hl.append(math.sqrt(n) * z / z.norm(dim=-1, keepdim=True))

    def scalar_jac(l):
        W = Wf(l)
        y = torch.einsum("sij,sj->si", W, hs[l])
        yn = y.norm(dim=-1, keepdim=True)
        u = y / yn
        P = torch.eye(n, dtype=dt) - u.unsqueeze(-1) * u.unsqueeze(-2)
        return P @ W / yn.unsqueeze(-1)

    def ln_jac(l):
        W = Wf(l)
        z = torch.einsum("ij,sj->si", C, torch.einsum("sij,sj->si", W, hl[l]))
        zn = z.norm(dim=-1, keepdim=True)
        u = z / zn
        P = torch.eye(n, dtype=dt) - u.unsqueeze(-1) * u.unsqueeze(-2)
        return math.sqrt(n) * (P @ C @ W) / zn.unsqueeze(-1)

    out = {}
    out["plain"] = products.lyapunov_spectrum(Wf, L)
    out["centred plain"] = products.lyapunov_spectrum(lambda l: C @ Wf(l), L)
    out["scalar norm"] = products.lyapunov_spectrum(scalar_jac, L)
    out["LayerNorm"] = products.lyapunov_spectrum(ln_jac, L)
    # direction check: scalar-norm trajectory equals the normalised plain trajectory
    J = x0 / x0.norm(dim=-1, keepdim=True)
    max_angle = 0.0
    for l in range(L):
        J = torch.einsum("sij,sj->si", Wf(l), J)
        J = J / J.norm(dim=-1, keepdim=True)   # pure rescaling of the plain trajectory
        max_angle = max(max_angle, float((1 - (J * hs[l + 1]).sum(-1)).abs().max()))
    return out, max_angle, (drift_s / L).numpy(), (drift_l / L).numpy()


def representations(n, L, B, S, seed, kind, inputs="iid"):
    """Per depth: effective rank of row-normalised representation and mean |cos|, arrays (S, L+1).
    ``inputs='iid'``: Gaussian rows; ``'correlated'``: rows z + 0.2 * noise_b with one shared z (|cos| ~ 0.96)."""
    er = np.zeros((S, L + 1))
    mc = np.zeros((S, L + 1))
    for s in range(S):
        g = utils.generator(seed * 1000 + s)
        X = torch.randn(B, n, generator=g, dtype=torch.float64)
        if inputs == "correlated":
            X = torch.randn(1, n, generator=g, dtype=torch.float64) + 0.2 * X
        for l in range(L + 1):
            if l > 0:
                W = init.gaussian(n, 1.0, generator=g)
                Y = X @ W.T
                if kind == "plain":
                    X = Y / Y.norm(dim=-1, keepdim=True).mean()   # global rescale only (keeps relative norms)
                elif kind == "scalar norm":
                    X = Y / Y.norm(dim=-1, keepdim=True)
                elif kind == "LayerNorm":
                    X = nets.layer_norm(Y)
                elif kind == "BatchNorm":
                    X = nets.batch_norm(Y)
            Xn = X / X.norm(dim=-1, keepdim=True)
            er[s, l] = nets.effective_rank(Xn)
            mc[s, l] = nets.mean_abs_cosine(X)
    return er, mc


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def main():
    a = args()
    out = utils.outdir(a.out)
    n = a.n

    if a.skip_spectra:
        import csv
        spec_rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(out / "spectra.csv"))]
        summ = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(out / "spectra_summary.csv"))]
    else:
        spec_rows, summ = [], []
        res = {}
        for L in a.Ls:
            with utils.Timer(f"spectra L={L}"):
                sp, max_angle, d_s, d_l = spectra_for(n, L, a.seeds, a.seed * 101 + L)
            res[L] = (sp, d_s, d_l)
            lam = sp["plain"].exponents.numpy()
            mu = sp["centred plain"].exponents.numpy()
            # (A) document's prediction: lambda_i - lambda_1, i >= 2
            pred_scalar = (lam - lam[:, :1])[:, 1:]
            pred_ln = (mu - mu[:, :1])[:, 1:]
            # (B) exact at any L: the normalized net's Jacobian is P J / ||J x|| (P projects out J x), so by interlacing
            #     its k-th exponent lies in [lambda_{k+1}, lambda_k] - (1/L) log ||J x||; we use the lower end
            predB_scalar = lam[:, 1:] - d_s[:, None]
            predB_ln = mu[:, 1:] - d_l[:, None]
            for name, pred, predB, drift in (("scalar norm", pred_scalar, predB_scalar, d_s),
                                             ("LayerNorm", pred_ln, predB_ln, d_l)):
                s = sp[name]
                nnull = s.n_null.numpy()
                ex = s.exponents.numpy()
                k = int(nnull.max())
                body = ex[:, : n - max(k, 1)]                    # drop the null directions (always at the bottom)
                m = pred.shape[1] - (k - 1 if k >= 1 else 0)
                # compare the first n - k measured exponents to the predicted ones
                cm = min(body.shape[1], pred.shape[1], m)
                diff = body[:, :cm] - pred[:, :cm]
                diffB = body[:, :cm] - predB[:, :cm]
                summ.append(dict(L=L, variant=name, seeds=a.seeds, nulls_min=int(nnull.min()), nulls_max=int(nnull.max()),
                                 top_normalized_exponent=float(body[:, 0].mean()),
                                 frac_seeds_top_exponent_positive=float((body[:, 0] > 0).mean()),
                                 A_max_abs_diff=float(np.abs(diff).max()), A_rms_diff=float(np.sqrt((diff ** 2).mean())),
                                 B_max_abs_diff=float(np.abs(diffB).max()), B_rms_diff=float(np.sqrt((diffB ** 2).mean())),
                                 realised_drift=float(drift.mean()),
                                 top_gap_lambda1_minus_lambda2=float((lam[:, 0] - lam[:, 1]).mean()),
                                 plain_top=float(lam[:, 0].mean()), max_direction_mismatch=max_angle))
                mb, lob, hib = utils.band(body)
                mp, mpB = pred.mean(0), predB.mean(0)
                for i in range(body.shape[1]):
                    spec_rows.append(dict(L=L, variant=name, index=i + 1, exp_mean=mb[i], exp_p10=lob[i],
                                          exp_p90=hib[i], predicted_A=mp[i] if i < len(mp) else math.nan,
                                          predicted_B=mpB[i] if i < len(mpB) else math.nan))
            for name in ("plain", "centred plain"):
                m_, lo_, hi_ = utils.band(sp[name].exponents.numpy())
                for i in range(n):
                    spec_rows.append(dict(L=L, variant=name, index=i + 1, exp_mean=m_[i], exp_p10=lo_[i],
                                          exp_p90=hi_[i]))
        utils.write_csv(out / "spectra.csv", spec_rows)
        utils.write_csv(out / "spectra_summary.csv", summ)

    # ---- representations (i.i.d. inputs: all kinds; correlated inputs: plain and BatchNorm only,
    # scalar norm / LayerNorm behave like plain there)
    kinds = ["plain", "scalar norm", "LayerNorm", "BatchNorm"]
    jobs = [(k, "iid", k, 17) for k in kinds] + \
           [(k, "correlated", k + " (correlated inputs)", 23) for k in ("plain", "BatchNorm")]
    rep_rows = []
    for nr in a.rank_ns:
        for kind, inputs, label, mult in jobs:
            with utils.Timer(f"representations n={nr} {label}"):
                er, mc = representations(nr, a.rank_L, a.batch, a.seeds, a.seed * mult + nr, kind, inputs)
            for l in range(0, a.rank_L + 1, max(1, a.rank_L // 50)):
                rep_rows.append(dict(n=nr, kind=label, depth=l, erank_mean=er[:, l].mean(),
                                     erank_p10=np.percentile(er[:, l], 10), erank_p90=np.percentile(er[:, l], 90),
                                     abscos_mean=mc[:, l].mean(), abscos_p10=np.percentile(mc[:, l], 10),
                                     abscos_p90=np.percentile(mc[:, l], 90)))
    utils.write_csv(out / "representations.csv", rep_rows)
    utils.write_json(out / "meta.json", dict(args=vars(a)))
    figures.plot_exp06(out)

    for r in summ:
        print(r)
    for nr in a.rank_ns:
        for kind in kinds + ["plain (correlated inputs)", "BatchNorm (correlated inputs)"]:
            last = [r for r in rep_rows if r["n"] == nr and r["kind"] == kind][-1]
            print(f"n={nr} {kind:12s} depth {last['depth']}: erank {last['erank_mean']:.2f}  |cos| {last['abscos_mean']:.3f}")


if __name__ == "__main__":
    main()
