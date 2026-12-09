"""Experiment 1: Lyapunov spectrum of random matrix products.

Claim: at critical Gaussian init (sigma2 = 1) and L << n the exponent at quantile alpha = i/n is
0.5 log(1 - alpha), i.e. squared singular values of J are about (1 - alpha)^L; orthogonal init gives all
exponents 0.

Notes
-----
* Spectra are computed in float64 on the CPU with the QR (Lyapunov) routine and adaptive refinement sweeps.
* Gaussian sigma2 != 1 is computed from the sigma2 = 1 products by the exact identity W(sigma2) = sqrt(sigma2) W(1),
  which shifts every exponent by 0.5 log sigma2. The identity is checked directly at the smallest n.
* The norm trajectories in panel (c) sample fresh matrices on the GPU in float32 (log-norms accumulated in
  float64, vector renormalised each layer); they are norm statistics, not spectra.
* Reference curves: the L << n theory 0.5 log(1 - alpha) and Newman's exact finite-n, L -> infinity exponents of
  a real Ginibre product, lambda_i = 0.5 [log(2/n) + digamma((n - i + 1)/2)].
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch
from scipy.special import digamma

from gradlab import figures, init, products, utils


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp01")
    p.add_argument("--ns", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--Ls", type=int, nargs="+", default=[5, 20, 80])
    p.add_argument("--sigma2s", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--seeds", type=int, default=20, help="random inits per spectrum")
    p.add_argument("--orth-seeds", type=int, default=3, help="inits for orthogonal spectra (exactly 0 anyway)")
    p.add_argument("--extra-n", type=int, nargs="*", default=[16],
                   help="additional small widths probing the L >= n regime")
    p.add_argument("--traj-seeds", type=int, default=500, help="inits for the norm trajectories, panel (c)")
    p.add_argument("--traj-L", type=int, default=200, help="depth for the norm trajectories")
    p.add_argument("--sweeps", default="auto")
    p.add_argument("--only-traj", action="store_true", help="only redo the norm trajectories, panel (c)")
    a = p.parse_args()
    if a.quick:
        a.ns, a.Ls, a.seeds, a.orth_seeds, a.extra_n, a.traj_seeds, a.traj_L = [32, 64], [5, 20], 4, 2, [8], 50, 40
    if a.sweeps != "auto":
        a.sweeps = int(a.sweeps)
    return a


def newman(n):
    i = np.arange(1, n + 1)
    return 0.5 * (np.log(2.0 / n) + digamma((n - i + 1) / 2.0))


def theory(alpha):
    return 0.5 * np.log1p(-alpha)


def spectra(kind, n, L, seeds, base_seed, sweeps):
    """(seeds, n) log singular values of the product of L n x n matrices, sigma2 = 1 / gain 1."""
    chunk = max(1, (1 << 22) // (n * n))
    out = []
    for s0 in range(0, seeds, chunk):
        b = min(chunk, seeds - s0)
        seed = base_seed * 100_000 + n * 1000 + L * 10 + s0 + (0 if kind == "gaussian" else 7)

        def layer_fn(l, b=b, seed=seed):
            return init.make(kind, n, 1.0, batch=(b,), generator=utils.layer_generator(seed, l))

        sp = products.lyapunov_spectrum(layer_fn, L, sweeps=0 if kind == "orthogonal" else sweeps)
        out.append(sp.log_sv)
    return torch.cat(out).numpy()


def trajectories(n, L, S, kind, sigma2, device, seed):
    g = utils.generator(seed, device)
    x0 = torch.randn(S, n, generator=g, device=device)

    def step(l, x):
        W = init.make(kind, n, sigma2, batch=(S,), generator=g, dtype=torch.float32, device=device)
        return torch.bmm(W, x.unsqueeze(-1)).squeeze(-1)

    return products.propagate_log_norm(step, x0, L).cpu().numpy()   # (S, L+1), log ||J_l x||^2


def spectra_part(a, out):
    ns_all = sorted(set(a.ns) | set(a.extra_n))
    rows, summary = [], []
    spec = {}  # (n, L, kind) -> (seeds, n) log sv
    for n in ns_all:
        for L in a.Ls:
            with utils.Timer(f"n={n} L={L}"):
                spec[(n, L, "gaussian")] = spectra("gaussian", n, L, a.seeds, a.seed, a.sweeps)
                spec[(n, L, "orthogonal")] = spectra("orthogonal", n, L, a.orth_seeds, a.seed, a.sweeps)

    # direct check of the sigma2-scaling identity at the smallest main n
    n0, L0 = min(a.ns), a.Ls[0]
    ident_err = 0.0
    for s2 in a.sigma2s:
        if s2 == 1.0:
            continue
        seed = a.seed * 100_000 + n0 * 1000 + L0 * 10
        fn = lambda l, s2=s2: init.gaussian(n0, s2, batch=(min(a.seeds, 4),), generator=utils.layer_generator(seed, l))
        direct = products.lyapunov_spectrum(fn, L0, sweeps=a.sweeps).log_sv.numpy() / L0
        shifted = spec[(n0, L0, "gaussian")][: min(a.seeds, 4)] / L0 + 0.5 * math.log(s2)
        ident_err = max(ident_err, float(np.abs(direct - shifted).max()))
    print(f"sigma2 scaling identity, max |direct - shifted| exponent = {ident_err:.2e}")
    utils.write_json(out / "sigma2_identity.json", dict(max_abs_err=ident_err))

    for (n, L, kind), lsv in spec.items():
        alpha = (np.arange(n) + 0.5) / n
        s2list = a.sigma2s if kind == "gaussian" else [1.0]
        for s2 in s2list:
            ex = lsv / L + 0.5 * math.log(s2)
            m, lo, hi = utils.band(ex)
            th = theory(alpha) + 0.5 * math.log(s2) if kind == "gaussian" else np.zeros(n)
            nw = newman(n) + 0.5 * math.log(s2) if kind == "gaussian" else np.zeros(n)
            label = f"gaussian s2={s2:g}" if kind == "gaussian" else "orthogonal"
            for i in range(n):
                rows.append(dict(n=n, L=L, init=label, index=i + 1, alpha=alpha[i], exp_mean=m[i], exp_p10=lo[i],
                                 exp_p90=hi[i], theory=th[i], newman=nw[i]))
            if kind == "gaussian" and s2 == 1.0:
                # deviation from theory over the bulk (alpha <= 0.9) and over everything
                bulk = alpha <= 0.9
                summary.append(dict(n=n, L=L, L_over_n=L / n, seeds=lsv.shape[0],
                                    rms_dev_bulk=float(np.sqrt(np.mean((m - th)[bulk] ** 2))),
                                    rms_dev_all=float(np.sqrt(np.mean((m - th) ** 2))),
                                    rms_dev_newman_all=float(np.sqrt(np.mean((m - nw) ** 2))),
                                    top_exp=float(m[0]), bottom_exp=float(m[-1]),
                                    mean_exp=float(m.mean()), theory_mean=float(th.mean()),
                                    max_band_width=float((hi - lo).max())))
            if kind == "orthogonal":
                summary.append(dict(n=n, L=L, L_over_n=L / n, seeds=lsv.shape[0], init="orthogonal",
                                    max_abs_exp=float(np.abs(ex).max())))
    utils.write_csv(out / "spectra.csv", rows)
    utils.write_csv(out / "summary.csv", summary)


def main():
    a = args()
    out = utils.outdir(a.out)
    dev = utils.pick_device(a.device, torch.float32)
    print(f"spectra on cpu/float64, trajectories on {dev}/float32", flush=True)

    if not a.only_traj:
        spectra_part(a, out)

    # ---- (c) norm trajectories
    traj_rows, drift_rows = [], []
    inits = [("gaussian", s2) for s2 in a.sigma2s] + [("orthogonal", 1.0)]
    for n in a.ns:
        for k, (kind, s2) in enumerate(inits):
            S = a.traj_seeds if kind == "gaussian" else min(a.traj_seeds, 20)
            with utils.Timer(f"traj n={n} {kind} {s2}"):
                tr = trajectories(n, a.traj_L, S, kind, s2, dev, a.seed * 997 + n * 31 + k)
            m, lo, hi = utils.band(tr)
            depth = np.arange(a.traj_L + 1)
            label = f"Gauss s2={s2:g}" if kind == "gaussian" else "orthogonal"
            slope = np.polyfit(depth, m, 1)[0]
            var_L = float(tr[:, -1].var(ddof=1))
            drift_rows.append(dict(n=n, init=label, seeds=S, L=a.traj_L, drift_per_layer=float(slope),
                                   drift_theory=(math.log(s2) - 1.0 / n) if kind == "gaussian" else 0.0,
                                   var_logn2_at_L=var_L,
                                   var_theory=2.0 * a.traj_L / n if kind == "gaussian" else 0.0))
            for d in range(0, a.traj_L + 1, max(1, a.traj_L // 100)):
                traj_rows.append(dict(n=n, init=label, depth=d, mean=m[d], p10=lo[d], p90=hi[d]))
    utils.write_csv(out / "trajectories.csv", traj_rows)
    utils.write_csv(out / "drift.csv", drift_rows)
    if not a.only_traj:
        utils.write_json(out / "meta.json", dict(args=vars(a), argv=sys.argv))
    figures.plot_exp01(out)

    print("\nsummary (sigma2 = 1 Gaussian, exponents):")
    for r in ([] if a.only_traj else list(__import__("csv").DictReader(open(out / "summary.csv")))):
        r = {k: (float(v) if k not in ("init",) and v not in ("",) else v) for k, v in r.items()}
        if r.get("rms_dev_bulk", "") != "":
            print(f"  n={int(r['n']):5d} L={int(r['L']):4d} L/n={r['L_over_n']:.3f}  rms dev bulk={r['rms_dev_bulk']:.4f} "
                  f"all={r['rms_dev_all']:.4f}  vs Newman={r['rms_dev_newman_all']:.4f}  "
                  f"top={r['top_exp']:.3f} bottom={r['bottom_exp']:.3f}")
        else:
            print(f"  n={int(r['n']):5d} L={int(r['L']):4d} orthogonal max|exp|={r['max_abs_exp']:.2e}")
    print("drift:")
    for r in drift_rows:
        print(f"  n={r['n']} {r['init']:16s} drift={r['drift_per_layer']:+.4f} (theory {r['drift_theory']:+.4f})  "
              f"Var log||Jx||^2 at L={r['L']}: {r['var_logn2_at_L']:.3f} (2L/n={r['var_theory']:.3f})")


if __name__ == "__main__":
    main()
