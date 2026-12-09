"""Experiment 4: Saxe deep linear dynamics.

Claim: with whitened inputs and balanced aligned init each mode obeys tau du/dt = N u^(2-2/N) (s - u).
N = 2: logistic, plateau (tau/2s) log(s/u0). N >= 3: plateau ~ u0^(-(N-2)/N); with per-layer scale eps,
u0 = eps^N and the plateau grows like eps^-(N-2). Top Hessian eigenvalue at the solution is N for s = 1, so
the largest stable learning rate is about 2/N. Gradient flow conserves W_{l+1}^T W_{l+1} - W_l W_l^T.

Method: full-batch gradient descent (tau = 1, time = steps * lr) on synthetic whitened regression, n = 10,
s = (3, 2, 1). The learning rate is 0.1 / lambda_top(N) with lambda_top = N s_max^(2-2/N), i.e. a fixed small
fraction of the stability limit, to approximate gradient flow; runs stop at --tmax. Plateau time = first time a
mode reaches s/2. Runs that never get there are reported as censored (lower bound tmax), with the predicted time
from the exact quadrature of the mode equation.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gradlab import figures, saxe, utils


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp04")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--P", type=int, default=100, help="number of training samples")
    p.add_argument("--s", type=float, nargs="+", default=[3.0, 2.0, 1.0])
    p.add_argument("--Ns", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.3, 0.6, 1.0])
    p.add_argument("--lr-frac", type=float, default=0.1, help="lr = lr_frac / lambda_top(N)")
    p.add_argument("--tmax", type=float, default=300.0)
    p.add_argument("--records", type=int, default=3000, help="approximate number of recorded time points")
    p.add_argument("--random-eps", type=float, default=0.3, help="per-layer gain of the random small init")
    p.add_argument("--stab-steps", type=int, default=3000)
    a = p.parse_args()
    if a.quick:
        a.Ns, a.eps, a.tmax, a.records, a.stab_steps = [2, 3, 4], [0.3, 1.0], 60.0, 500, 500
    return a


def first_crossing(t, u, level):
    idx = np.nonzero(u >= level)[0]
    if len(idx) == 0:
        return math.nan
    k = idx[0]
    if k == 0:
        return 0.0
    # linear interpolation in log u
    lu0, lu1 = math.log(max(u[k - 1], 1e-300)), math.log(u[k])
    f = (math.log(level) - lu0) / (lu1 - lu0) if lu1 != lu0 else 1.0
    return float(t[k - 1] + f * (t[k] - t[k - 1]))


def balanced_solution(n, N, svals, U, V, g):
    """Balanced exact minimiser: W_l = R_{l+1} diag(s^(1/N)) R_l^T with R_0 = V, R_N = U."""
    from gradlab.init import orthogonal
    a = torch.as_tensor(svals, dtype=torch.float64) ** (1.0 / N)
    frames = [V] + [orthogonal(n, generator=g) for _ in range(N - 1)] + [U]
    return [frames[l + 1] @ torch.diag(a) @ frames[l].T for l in range(N)]


def max_stable_lr(Ws_star, Syx, steps, g, lo, hi, iters=14):
    """Bisection (log scale) for the largest lr at which GD started at a small perturbation of the solution
    does not blow up within ``steps`` steps."""
    pert = [1e-4 * torch.randn(w.shape, generator=g, dtype=w.dtype) for w in Ws_star]

    def stable(lr):
        Ws = [(w + p).unsqueeze(0) for w, p in zip(Ws_star, pert)]
        l0 = float(saxe.loss(Ws, Syx))
        with torch.no_grad():
            for _ in range(steps):
                gr = saxe.grads(Ws, Syx)
                for w, gw in zip(Ws, gr):
                    w.sub_(lr * gw)
                if not all(torch.isfinite(w).all() for w in Ws):
                    return False
        l1 = float(saxe.loss(Ws, Syx))
        return math.isfinite(l1) and l1 <= 10 * max(l0, 1e-12)

    assert stable(lo) and not stable(hi), (lo, hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if stable(mid):
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def main():
    a = args()
    out = utils.outdir(a.out)
    torch.set_num_threads(1)  # tiny matrices: threading only adds overhead
    g = utils.generator(a.seed)
    n = a.n
    X, Y, U, V, sv = saxe.whitened_data(n, a.P, a.s, generator=g)
    Sxx, Syx = saxe.input_output_stats(X, Y)
    assert torch.allclose(Sxx, torch.eye(n, dtype=Sxx.dtype), atol=1e-12)
    smax = max(a.s)
    k_modes = len(a.s)
    eps_t = torch.tensor(a.eps, dtype=torch.float64)

    runs = {}
    plateau_rows, curve_rows, cons_rows, cons_series = [], [], [], []
    for N in a.Ns:
        lam = N * smax ** (2 - 2 / N)
        lr = a.lr_frac / lam
        steps = int(math.ceil(a.tmax / lr))
        rec_every = saxe.record_schedule(steps, a.records)
        Ws0 = saxe.balanced_aligned_init(n, N, eps_t, U, V, generator=g)

        def stop(rec):
            m = rec["modes"][-1][:, :k_modes].numpy()
            return bool((m >= 0.99 * np.asarray(a.s)).all())

        with utils.Timer(f"N={N} balanced, lr={lr:.4g}, steps<={steps}"):
            _, rec = saxe.train_gd(Ws0, Syx, lr, steps, rec_every, U=U, V=V, stop_when=stop)
        runs[("balanced", N)] = (rec, lr)
        t = rec["t"]
        for e_i, eps in enumerate(a.eps):
            u0 = eps ** N
            th = saxe.integrate_mode(np.full(k_modes, u0), np.asarray(a.s), N, t) if t[-1] > 0 else None
            for m_i, s in enumerate(a.s):
                u = rec["modes"][:, e_i, m_i]
                no_plateau = u0 >= s / 2          # mode starts at or above s/2: nothing to measure
                tp = math.nan if no_plateau else first_crossing(t, u, s / 2)
                tpred = math.nan if no_plateau else saxe.time_to_reach(u0, s, N)
                plateau_rows.append(dict(N=N, eps=eps, s=s, u0=u0, lr=lr, t_half_measured=tp, no_plateau=no_plateau,
                                         censored=(not no_plateau) and math.isnan(tp), tmax=float(t[-1]),
                                         t_half_predicted=tpred, steps_to_half=tp / lr if tp == tp else math.nan,
                                         rel_err=(tp - tpred) / tpred if not math.isnan(tp) and tpred > 0 else
                                         math.nan))
                if th is not None:
                    err = np.abs(u - th[:, m_i]).max() / s
                    plateau_rows[-1]["max_abs_dev_curve_over_s"] = float(err)
            cons = rec["cons"][:, e_i]
            cons_rows.append(dict(N=N, eps=eps, init="balanced", lr=lr, cons_initial=float(cons[0].max()),
                                  cons_max_change=float(np.abs(cons - cons[0]).max())))
        for k in range(0, len(t), max(1, len(t) // 400)):
            for e_i, eps in enumerate(a.eps):
                curve_rows.append(dict(init="balanced", N=N, eps=eps, t=t[k], loss=float(rec["loss"][k, e_i]),
                                       **{f"u{m + 1}": float(rec["modes"][k, e_i, m]) for m in range(k_modes)}))

        # random Gaussian small init, same lr
        Wr = saxe.gaussian_small_init(n, N, [a.random_eps], generator=g)
        with utils.Timer(f"N={N} random init"):
            _, recr = saxe.train_gd(Wr, Syx, lr, steps, rec_every, U=U, V=V,
                                    stop_when=lambda r: bool((r["sv"][-1][:, :k_modes].numpy()
                                                              >= 0.99 * np.asarray(a.s)).all()))
        runs[("random", N)] = (recr, lr)
        tr_ = recr["t"]
        for k in range(0, len(tr_), max(1, len(tr_) // 400)):
            curve_rows.append(dict(init="random", N=N, eps=a.random_eps, t=tr_[k], loss=float(recr["loss"][k, 0]),
                                   **{f"u{m + 1}": float(recr["sv"][k, 0, m]) for m in range(k_modes)}))
        cons = recr["cons"][:, 0]
        if cons.shape[-1] > 0:
            rel = np.abs(cons - cons[0]).max(-1) / cons[0].max()
            for k in range(0, len(tr_), max(1, len(tr_) // 400)):
                cons_series.append(dict(N=N, t=float(tr_[k]), rel_change=float(rel[k])))
        cons_rows.append(dict(N=N, eps=a.random_eps, init="random", lr=lr,
                              cons_initial=float(np.abs(cons[0]).max()),
                              cons_max_change=float(np.abs(cons - cons[0]).max()),
                              cons_rel_change=float((np.abs(cons - cons[0]) / cons[0]).max())))
        for m_i, s in enumerate(a.s):
            plateau_rows.append(dict(N=N, eps=a.random_eps, s=s, u0=math.nan, lr=lr, init="random",
                                     t_half_measured=first_crossing(recr["t"], recr["sv"][:, 0, m_i], s / 2),
                                     t_half_predicted=saxe.time_to_reach(a.random_eps ** N, s, N)))

    # conservation drift vs step size (random init, N = 4 or the closest available)
    Nc = 4 if 4 in a.Ns else a.Ns[-1]
    lam = Nc * smax ** (2 - 2 / Nc)
    Wr = saxe.gaussian_small_init(n, Nc, [a.random_eps], generator=utils.generator(a.seed + 1))
    for frac in (a.lr_frac, a.lr_frac / 2, a.lr_frac / 4):
        lr = frac / lam
        steps = int(math.ceil(min(a.tmax, 60.0) / lr))
        _, rr = saxe.train_gd(Wr, Syx, lr, steps, saxe.record_schedule(steps, 400))
        c = rr["cons"][:, 0]
        cons_rows.append(dict(N=Nc, eps=a.random_eps, init="random lr-scan", lr=lr,
                              cons_initial=float(np.abs(c[0]).max()),
                              cons_max_change=float(np.abs(c - c[0]).max()),
                              cons_rel_change=float((np.abs(c - c[0]) / c[0]).max()), t_end=float(rr["t"][-1])))

    # Hessian at the balanced solution and largest stable lr
    hess_rows = []
    for N in a.Ns:
        gs = utils.generator(a.seed + 100 + N)
        Ms = {"s=1 (all modes)": torch.ones(n, dtype=torch.float64), "s=(3,2,1)": sv}
        for name, svals in Ms.items():
            Syx_h = U @ torch.diag(svals) @ V.T
            Ws_star = balanced_solution(n, N, svals, U, V, gs)
            assert float(saxe.loss([w.unsqueeze(0) for w in Ws_star], Syx_h)) < 1e-20
            ev = saxe.hessian_eigs(Ws_star, Syx_h)
            top = float(ev[-1])
            pred = N * float(svals.max()) ** (2 - 2 / N)
            row = dict(N=N, target=name, hess_top=top, hess_top_pred=pred, hess_min=float(ev[0]))
            if name.startswith("s=1"):
                with utils.Timer(f"stable lr N={N}"):
                    row["max_stable_lr"] = max_stable_lr(Ws_star, Syx_h, a.stab_steps, gs, 0.2 / top, 5.0 / top)
                row["lr_pred_2_over_top"] = 2.0 / top
                row["lr_pred_2_over_N"] = 2.0 / N
            hess_rows.append(row)

    utils.write_csv(out / "plateau.csv", plateau_rows)
    utils.write_csv(out / "curves.csv", curve_rows)
    utils.write_csv(out / "conservation.csv", cons_rows)
    utils.write_csv(out / "conservation_series.csv", cons_series)
    utils.write_csv(out / "hessian.csv", hess_rows)
    utils.write_json(out / "meta.json", dict(args=vars(a)))

    figures.plot_exp04(out)

    for r in plateau_rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in hess_rows:
        print(r)
    for r in cons_rows:
        print(r)


if __name__ == "__main__":
    main()
