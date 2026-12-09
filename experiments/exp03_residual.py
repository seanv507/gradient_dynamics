"""Experiment 3: residual connections and depth scaling.

Claim: for x -> x + A x with A entry variance alpha2/n, E||J x||^2 = (1 + alpha2)^L ||x||^2, which explodes for
constant alpha2 = c; with alpha2 = c/L it converges to e^c, and Var[log ||J x||^2] is about 4c/n, independent of L.
Extra: branch A = sqrt(alpha2) * O with O Haar orthogonal.

Method
------
* Norm statistics: Gaussian branches sample real n x n matrices on the GPU in float32 (log-norm accumulated in
  float64, renormalised each layer). For the orthogonal branch, sampling a Haar matrix per layer per init is too
  slow, so O x is drawn directly: for a fresh Haar O independent of x, O x is exactly uniform on the sphere of
  radius ||x||, so the vector process has exactly the same law. A small cross-check with real Haar matrices is
  stored in summary.json.
* Spectra (alpha2 = c/L only, where J stays O(1)): J is multiplied out in float64 on the CPU and its singular
  values taken directly; the Lyapunov routine is used for the constant scaling at small L. Haar matrices for the
  spectra are drawn by float32 QR on the GPU and polished to float64 orthogonality (see haar_f64).
* Reference curves: mean (1 + alpha2)^L; Var of the log, per layer (4 alpha2 + 2 alpha2^2) / (n (1 + alpha2)^2)
  for the Gaussian branch and 4 alpha2 / (n (1 + alpha2)^2) for the orthogonal one (first-order delta method),
  times L; for c/L both tend to 4c/n.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gradlab import figures, init, products, utils


def args():
    p = utils.base_parser(__doc__.splitlines()[0], "exp03")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--Ls", type=int, nargs="+", default=[10, 50, 200, 1000])
    p.add_argument("--cs", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    p.add_argument("--seeds", type=int, default=500, help="inits for norm statistics")
    p.add_argument("--spec-seeds", type=int, default=20, help="inits per spectrum")
    p.add_argument("--spec-Ls", type=int, nargs="+", default=[50, 1000])
    p.add_argument("--chunk-elems", type=int, default=1 << 26)
    a = p.parse_args()
    if a.quick:
        a.n, a.Ls, a.cs, a.seeds, a.spec_seeds, a.spec_Ls = 64, [10, 50, 200], [0.1, 1.0], 100, 4, [20, 200]
    return a


def alpha2_of(c, L, scaling):
    return c if scaling == "const" else c / L


def norm_stats(n, L, alpha2, branch, S, device, seed, chunk_elems, real_haar=False):
    g = utils.generator(seed, device)
    gx = utils.generator(4242, "cpu")
    x = torch.randn(1, n, generator=gx).to(device)
    chunk = max(1, chunk_elems // (n * n))
    a = math.sqrt(alpha2)
    out = []
    for s0 in range(0, S, chunk):
        b = min(chunk, S - s0)
        x0 = x.expand(b, n).contiguous()

        def step(l, v):
            if branch == "gaussian":
                A = init.gaussian(n, alpha2, batch=(b,), generator=g, dtype=torch.float32, device=device)
                return v + torch.bmm(A, v.unsqueeze(-1)).squeeze(-1)
            if real_haar:
                O = init.orthogonal(n, a, batch=(b,), generator=g, dtype=torch.float32, device=device)
                return v + torch.bmm(O, v.unsqueeze(-1)).squeeze(-1)
            u = torch.randn(b, n, generator=g, device=device)
            u = u / u.norm(dim=-1, keepdim=True)
            return v + a * v.norm(dim=-1, keepdim=True) * u

        out.append(products.propagate_log_norm(step, x0, L, record=False).cpu())
    return torch.cat(out).double().numpy()


def var_theory(alpha2, n, L, branch):
    per = (4 * alpha2 + (2 * alpha2 ** 2 if branch == "gaussian" else 0.0)) / (n * (1 + alpha2) ** 2)
    return L * per


def haar_f64(b, n, gain, g_cuda):
    """Batch of Haar orthogonal matrices times gain, float64 on the CPU. Drawn by float32 QR on the GPU (fast),
    then polished to float64 orthogonality with one Newton-Schulz step O <- O (3I - O^T O) / 2, which takes the
    orthogonality error from ~1e-7 to ~1e-14 without changing the (Haar) distribution beyond that level."""
    a = torch.randn(b, n, n, generator=g_cuda, device=g_cuda.device)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    q = (q * d.unsqueeze(-2)).double().cpu()
    eye = torch.eye(n, dtype=torch.float64)
    q = q @ (3 * eye - q.mT @ q) / 2
    return gain * q


def spectrum_c_over_L(n, L, c, branch, seeds, seed, device):
    """log singular values (seeds, n) of prod (I + A_l), alpha2 = c/L, multiplied out in float64 (CPU)."""
    alpha2 = c / L
    g = utils.generator(seed)
    gc = utils.generator(seed, device) if branch == "orthogonal" and device.type == "cuda" else None
    J = torch.eye(n, dtype=torch.float64).expand(seeds, n, n).clone()
    for l in range(L):
        if gc is not None:
            A = haar_f64(seeds, n, math.sqrt(alpha2), gc)
        else:
            A = init.make(branch, n, alpha2, batch=(seeds,), generator=g)
        J = J + A @ J
    return torch.log(torch.linalg.svdvals(J)).numpy()


def main():
    a = args()
    out = utils.outdir(a.out)
    dev = utils.pick_device(a.device, torch.float32)
    n = a.n
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    print(f"norm stats on {dev}/float32, spectra on cpu/float64", flush=True)

    rows = []
    for branch in ("gaussian", "orthogonal"):
        for scaling in ("const", "1/L"):
            for c in a.cs:
                for L in a.Ls:
                    al2 = alpha2_of(c, L, scaling)
                    cache = out / "cache" / (f"norm_{branch}_{scaling.replace('/', '')}_c{c:g}_L{L}_n{n}"
                                             f"_S{a.seeds}_seed{a.seed}.npy")
                    if cache.exists():
                        v = np.load(cache)
                    else:
                        with utils.Timer(f"{branch} {scaling} c={c} L={L}"):
                            v = norm_stats(n, L, al2, branch, a.seeds, dev, a.seed * 31337 + int(1000 * c) + L
                                           + (0 if scaling == "const" else 7) + (0 if branch == "gaussian" else 13),
                                           a.chunk_elems)
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        np.save(cache, v)
                    lse = float(np.logaddexp.reduce(v) - math.log(v.size))
                    rows.append(dict(branch=branch, scaling=scaling, c=c, L=L, alpha2=al2, seeds=v.size,
                                     log_sample_mean=lse, mean_log=float(v.mean()),
                                     median_log=float(np.median(v)),
                                     lognormal_log_mean=float(v.mean() + 0.5 * v.var(ddof=1)),
                                     log_mean_theory=L * math.log1p(al2), var_log=float(v.var(ddof=1)),
                                     var_theory=var_theory(al2, n, L, branch), var_4c_over_n=4 * c / n))
    utils.write_csv(out / "norm_stats.csv", rows)

    # cross-check matrix-free orthogonal sampling against real Haar matrices
    L_chk, c_chk = min(200, max(a.Ls)), 1.0
    real = norm_stats(n, L_chk, c_chk / L_chk, "orthogonal", 100, dev, 99, a.chunk_elems, real_haar=True)
    free = norm_stats(n, L_chk, c_chk / L_chk, "orthogonal", 2000, dev, 98, a.chunk_elems)
    check = dict(L=L_chk, c=c_chk, real_haar_mean=float(real.mean()), real_haar_var=float(real.var(ddof=1)),
                 matrix_free_mean=float(free.mean()), matrix_free_var=float(free.var(ddof=1)), real_seeds=100,
                 free_seeds=2000)
    print("orthogonal cross-check:", check)

    # spectra for c/L
    spec_rows, spec = [], {}
    for branch in ("gaussian", "orthogonal"):
        for c in a.cs:
            for L in a.spec_Ls:
                cache = out / "cache" / f"spec_{branch}_c{c:g}_L{L}_n{n}_S{a.spec_seeds}_seed{a.seed}.npy"
                if cache.exists():
                    s = np.load(cache)
                else:
                    with utils.Timer(f"spectrum {branch} c={c} L={L}"):
                        s = spectrum_c_over_L(n, L, c, branch, a.spec_seeds, a.seed * 7 + int(100 * c) + L
                                              + (0 if branch == "gaussian" else 5), dev)
                    cache.parent.mkdir(exist_ok=True)
                    np.save(cache, s)
                spec[(branch, c, L)] = s
                m, lo, hi = utils.band(s)
                for i in range(n):
                    spec_rows.append(dict(branch=branch, c=c, L=L, index=i + 1, alpha=(i + 0.5) / n,
                                          logsv_mean=m[i], logsv_p10=lo[i], logsv_p90=hi[i]))
    # Lyapunov spectrum for constant scaling at the smallest L (explodes, so use the QR routine)
    lyap_const = {}
    for c in a.cs:
        L = a.Ls[0]
        seed = a.seed * 11 + int(100 * c)
        fn = lambda l, c=c, seed=seed: (torch.eye(n, dtype=torch.float64)
                                        + init.gaussian(n, c, batch=(a.spec_seeds,),
                                                        generator=utils.layer_generator(seed, l)))
        lyap_const[c] = products.lyapunov_spectrum(fn, L).log_sv.numpy()
        m, lo, hi = utils.band(lyap_const[c])
        for i in range(n):
            spec_rows.append(dict(branch="gaussian-const", c=c, L=L, index=i + 1, alpha=(i + 0.5) / n,
                                  logsv_mean=m[i], logsv_p10=lo[i], logsv_p90=hi[i]))
    utils.write_csv(out / "spectra.csv", spec_rows)

    spec_summary = []
    for (branch, c, L), s in spec.items():
        spec_summary.append(dict(branch=branch, c=c, L=L, mean_sq_sv=float(np.exp(2 * s).mean()), e_c=math.exp(c),
                                 top_logsv=float(s[:, 0].mean()), bottom_logsv=float(s[:, -1].mean()),
                                 log10_cond=float(((s[:, 0] - s[:, -1]) / math.log(10)).mean())))
    utils.write_csv(out / "spectrum_summary.csv", spec_summary)
    utils.write_json(out / "summary.json", dict(args=vars(a), orthogonal_crosscheck=check))

    figures.plot_exp03(out)

    for r in rows:
        print(f"{r['branch']:10s} {r['scaling']:5s} c={r['c']:<4g} L={r['L']:5d}  log mean={r['log_sample_mean']:9.3f} "
              f"(theory {r['log_mean_theory']:9.3f})  var={r['var_log']:.4f} (theory {r['var_theory']:.4f}, "
              f"4c/n={r['var_4c_over_n']:.4f})")
    for r in spec_summary:
        print(r)


if __name__ == "__main__":
    main()
