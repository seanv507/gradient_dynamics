"""Experiment 2: finite-width fluctuations, depth relative to width.

Claim: at critical scale Var[log ||J x||^2] grows like 2 L / n, so L / n (not L) is the control parameter.
Repeated for ReLU with He init (sigma2 = 2) to check the same sum-of-1/n structure.

Every init samples real Gaussian weight matrices (GPU, float32; the log-norm is accumulated in float64 and the
vector renormalised each layer). For a ReLU net without biases J x = f(x) by positive homogeneity, so
propagating x through the net gives J x directly.

Reference values: for a linear layer log(||W x||^2 / ||x||^2) = log(chi2_n / n) has variance trigamma(n/2)
= 2/n + 2/n^2 + ..., so the exact slope of Var against L/n is n * trigamma(n/2) -> 2. For ReLU with He init the
per-layer variance is 5/n to leading order (Hanin & Rolnick 2018), i.e. slope 5.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import polygamma

from gradlab import figures, init, products, utils


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp02")
    p.add_argument("--ns", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--ratios", type=float, nargs="+", default=[1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4])
    p.add_argument("--seeds", type=int, default=1000, help="random inits per (n, L)")
    p.add_argument("--chunk-elems", type=int, default=1 << 26, help="max matrix elements per GPU batch")
    a = p.parse_args()
    if a.quick:
        a.ns, a.ratios, a.seeds = [16, 32], [1 / 4, 1, 2], 200
    return a


def run(n, L, S, act, sigma2, device, seed, chunk_elems):
    g = utils.generator(seed, device)
    gx = utils.generator(12345 + n, "cpu")
    x = torch.randn(1, n, generator=gx).to(device)              # one fixed unit vector for all inits
    out = []
    chunk = max(1, chunk_elems // (n * n))
    for s0 in range(0, S, chunk):
        b = min(chunk, S - s0)
        x0 = x.expand(b, n).contiguous()

        def step(l, v):
            W = init.gaussian(n, sigma2, batch=(b,), generator=g, dtype=torch.float32, device=device)
            y = torch.bmm(W, v.unsqueeze(-1)).squeeze(-1)
            return torch.relu(y) if act == "relu" else y

        out.append(products.propagate_log_norm(step, x0, L, record=False).cpu())
    return torch.cat(out).numpy()


def fit(x, y, through_origin=True):
    x, y = np.asarray(x), np.asarray(y)
    if through_origin:
        return float((x @ y) / (x @ x))
    return float(np.polyfit(x, y, 1)[0])


def main():
    a = args()
    out = utils.outdir(a.out)
    dev = utils.pick_device(a.device, torch.float32)
    print(f"device {dev}", flush=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    raw = {}
    for act, sigma2 in [("linear", 1.0), ("relu", 2.0)]:
        for n in a.ns:
            for r in a.ratios:
                L = max(1, int(round(r * n)))
                with utils.Timer(f"{act} n={n} L={L}"):
                    v = run(n, L, a.seeds, act, sigma2, dev, a.seed * 7919 + n * 13 + L, a.chunk_elems)
                raw[(act, n, L)] = v
                var = float(v.var(ddof=1))
                boot = [rng.choice(v, v.size).var(ddof=1) for _ in range(200)]
                exact_lin = L * float(polygamma(1, n / 2))
                rows.append(dict(act=act, n=n, L=L, L_over_n=L / n, seeds=v.size, mean=float(v.mean()),
                                 var=var, var_p10=float(np.percentile(boot, 10)),
                                 var_p90=float(np.percentile(boot, 90)),
                                 var_theory_linear_exact=exact_lin, var_2L_over_n=2 * L / n,
                                 var_5L_over_n=5 * L / n))
    utils.write_csv(out / "variance.csv", rows)

    fits = []
    for act in ("linear", "relu"):
        sub = [r for r in rows if r["act"] == act]
        x = np.array([r["L_over_n"] for r in sub])
        y = np.array([r["var"] for r in sub])
        slope0 = fit(x, y)
        small = x <= 1.0
        f = dict(act=act, slope_through_origin=slope0, slope_with_intercept=fit(x, y, False),
                 slope_through_origin_Ln_le_1=fit(x[small], y[small]))
        # per-width slopes
        for n in a.ns:
            m = np.array([r["n"] == n for r in sub])
            f[f"slope_n{n}"] = fit(x[m], y[m])
        # bootstrap over seeds of the pooled slope
        bs = []
        for _ in range(200):
            yb = []
            for r in sub:
                v = raw[(act, r["n"], r["L"])]
                yb.append(rng.choice(v, v.size).var(ddof=1))
            bs.append(fit(x, np.array(yb)))
        f["slope_p10"], f["slope_p90"] = float(np.percentile(bs, 10)), float(np.percentile(bs, 90))
        fits.append(f)
    utils.write_csv(out / "fits.csv", fits)
    utils.write_json(out / "meta.json", dict(args=vars(a)))

    figures.plot_exp02(out)

    for f in fits:
        print(f)


if __name__ == "__main__":
    main()
