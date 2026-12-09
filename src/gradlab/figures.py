"""Altair figures for every experiment, built from the CSVs each experiment writes.

Each ``plot_expNN(out)`` reads ``results/expNN/*.csv`` with Polars and writes ``<name>.png`` and an interactive
``<name>.html`` next to them, so figures can be regenerated without rerunning any computation
(``python experiments/make_figures.py``). Computation elsewhere stays in numpy/torch; Polars is only used here,
because Altair takes DataFrames (Polars natively, no pandas needed) but not numpy arrays.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

alt.data_transformers.disable_max_rows()

W, H = 230, 170          # default panel size
LN10 = math.log(10)


# ------------------------------------------------------------------------------------------------ helpers

def _save(chart, out: Path, name: str) -> None:
    chart = chart.configure_axis(grid=True, gridOpacity=0.4, labelFontSize=10, titleFontSize=11) \
                 .configure_legend(labelFontSize=10, titleFontSize=10, symbolOpacity=1, labelLimit=400) \
                 .configure_header(labelFontSize=11, titleFontSize=11) \
                 .configure_title(fontSize=13)
    chart.save(str(out / f"{name}.png"), scale_factor=2)
    chart.save(str(out / f"{name}.html"))


def _read(out: Path, name: str) -> pl.DataFrame:
    return pl.read_csv(out / name, infer_schema_length=100_000)


def _band(base, x, lo, hi, color, opacity=0.2):
    y = lo if isinstance(lo, alt.Y) else alt.Y(lo)
    return base.mark_area(opacity=opacity).encode(x=x, y=y, y2=alt.Y2(hi), color=color)


def _logscale(values, pad=1.15):
    """Log scale clamped to the data range (Altair's default 'nice' log domains pad to whole decades)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return alt.Scale(type="log", nice=False, domain=[float(v.min()) / pad, float(v.max()) * pad])


def _args(out: Path, name: str = "meta.json") -> dict:
    """The command-line arguments an experiment saved next to its CSVs ({} if absent)."""
    p = Path(out) / name
    return json.loads(p.read_text())["args"] if p.exists() else {}


def _f(col):
    return alt.datum[col]


# ------------------------------------------------------------------------------------------------ exp 1

def plot_exp01(out: Path) -> None:
    out = Path(out)
    sp = _read(out, "spectra.csv")
    inits = ["gaussian s2=0.5", "gaussian s2=1", "gaussian s2=2", "orthogonal"]
    colors = alt.Color("init:N", sort=inits, scale=alt.Scale(domain=inits,
                       range=["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]), title="init")
    ns = sorted(sp["n"].unique().to_list())
    Ls = sorted(sp["L"].unique().to_list())

    # (a) exponents vs alpha
    base = alt.Chart(sp).properties(width=W, height=H)
    x = alt.X("alpha:Q", title="alpha = i/n", scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("exp_mean:Q", title="(1/L) log s_i", scale=alt.Scale(domain=[-3.5, 1], clamp=True))
    gauss = base.transform_filter(alt.datum.init != "orthogonal")
    chart = alt.layer(
        _band(base, x, alt.Y("exp_p10:Q", scale=alt.Scale(domain=[-3.5, 1], clamp=True)), "exp_p90:Q", colors),
        base.mark_line(strokeWidth=1.6).encode(x=x, y=y, color=colors),
        gauss.mark_line(strokeDash=[5, 3], color="black", strokeWidth=0.8).encode(
            x=x, y=alt.Y("theory:Q", scale=alt.Scale(domain=[-3.5, 1], clamp=True)), detail="init:N"),
        gauss.mark_line(strokeDash=[1, 2], color="gray", strokeWidth=1).encode(
            x=x, y=alt.Y("newman:Q", scale=alt.Scale(domain=[-3.5, 1], clamp=True)), detail="init:N"),
    ).facet(row=alt.Row("L:O", title="depth L"), column=alt.Column("n:O", title="width n")).properties(
        title=["Exp 1a: Lyapunov exponents of J (mean, 10-90% band over inits)",
               "dashed: 0.5 log(1-alpha) + 0.5 log s2;  dotted: Newman finite-n, L -> infinity"])
    _save(chart, out, "exp01a_exponents")

    # (b) log10 singular values for sigma2 = 1
    g = sp.filter(pl.col("init") == "gaussian s2=1").with_columns(
        (pl.col("exp_mean") * pl.col("L") / LN10).alias("y"), (pl.col("exp_p10") * pl.col("L") / LN10).alias("lo"),
        (pl.col("exp_p90") * pl.col("L") / LN10).alias("hi"),
        (pl.col("L") / 2 * (1 - pl.col("alpha")).log10()).alias("th"))
    base = alt.Chart(g).properties(width=W, height=H)
    c = alt.Color("L:O", title="L", scale=alt.Scale(scheme="category10"))
    chart = alt.layer(
        _band(base, x, "lo:Q", "hi:Q", c, 0.25),
        base.mark_line().encode(x=x, y=alt.Y("y:Q", title="log10 s_i(J)"), color=c),
        base.mark_line(strokeDash=[5, 3], strokeWidth=0.9).encode(x=x, y="th:Q", color=c),
    ).facet(column=alt.Column("n:O", title="width n")).properties(
        title="Exp 1b: log10 singular values of J, sigma2 = 1 (dashed: (1-alpha)^(L/2))")
    _save(chart, out, "exp01b_log10_singular_values")

    # (c) norm trajectories, raw and centred
    tr = _read(out, "trajectories.csv").with_columns(
        pl.when(pl.col("init") == "orthogonal").then(1.0)
        .otherwise(pl.col("init").str.extract(r"s2=([0-9.]+)").cast(pl.Float64)).alias("s2"),
        (pl.col("init") == "orthogonal").alias("orth"))
    tr = tr.with_columns(pl.when(pl.col("orth")).then(0.0)
                         .otherwise(pl.col("depth") * (pl.col("s2").log() - 1.0 / pl.col("n"))).alias("th"))
    tr = tr.with_columns((pl.col("mean") - pl.col("th")).alias("cm"), (pl.col("p10") - pl.col("th")).alias("clo"),
                         (pl.col("p90") - pl.col("th")).alias("chi"),
                         (1.2816 * (2 * pl.col("depth") / pl.col("n")).sqrt()).alias("sd"))
    tr = tr.with_columns((-pl.col("sd")).alias("msd"))
    cdom = ["Gauss s2=0.5", "Gauss s2=1", "Gauss s2=2", "orthogonal"]
    cc = alt.Color("init:N", scale=alt.Scale(domain=cdom, range=["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]))
    xd = alt.X("depth:Q", title="depth l")
    base = alt.Chart(tr).properties(width=W + 40, height=H)
    raw = alt.layer(
        _band(base, xd, "p10:Q", "p90:Q", cc, 0.25),
        base.mark_line().encode(x=xd, y=alt.Y("mean:Q", title="log ||J_l x||^2"), color=cc),
        base.transform_filter(~alt.datum.orth).mark_line(strokeDash=[5, 3], color="black", strokeWidth=0.8)
        .encode(x=xd, y="th:Q", detail="init:N"),
    ).facet(column=alt.Column("n:O", title="width n")).properties(title="raw (dashed: l (log s2 - 1/n))")
    s1 = base.transform_filter(alt.datum.init == "Gauss s2=1")
    cen = alt.layer(
        _band(base, xd, "clo:Q", "chi:Q", cc, 0.2),
        base.mark_line().encode(x=xd, y=alt.Y("cm:Q", title="centred log ||J_l x||^2"), color=cc),
        s1.mark_line(strokeDash=[2, 2], color="black").encode(x=xd, y="sd:Q"),
        s1.mark_line(strokeDash=[2, 2], color="black").encode(x=xd, y="msd:Q"),
    ).facet(column=alt.Column("n:O", title="width n")).properties(
        title="drift subtracted (dotted: +-1.28 sqrt(2 l / n), the 10-90% range of a normal with var 2l/n)")
    _save(alt.vconcat(raw, cen).properties(title="Exp 1c: log-norm of J x versus depth (500 inits)"),
          out, "exp01c_lognorm_vs_depth")


# ------------------------------------------------------------------------------------------------ exp 2

def plot_exp02(out: Path) -> None:
    out = Path(out)
    v = _read(out, "variance.csv")
    fits = _read(out, "fits.csv")
    lab = {r["act"]: f"{'linear, sigma2=1' if r['act'] == 'linear' else 'ReLU, He sigma2=2'}: slope "
           f"{r['slope_through_origin']:.2f} [{r['slope_p10']:.2f}, {r['slope_p90']:.2f}]"
           for r in fits.iter_rows(named=True)}
    v = v.with_columns(pl.col("act").replace_strict(lab).alias("panel"))
    xmax = float(v["L_over_n"].max())
    ref = pl.DataFrame({"x": [xmax / 64, xmax] * 2, "y": [2 * xmax / 64, 2 * xmax, 5 * xmax / 64, 5 * xmax],
                        "ref": ["slope 2"] * 2 + ["slope 5 (Hanin-Rolnick)"] * 2})
    for log in (False, True):
        sc = alt.Scale(type="log") if log else alt.Scale(type="linear")
        xs = alt.X("L_over_n:Q", title="L / n", scale=sc)
        ys = alt.Y("var:Q", title="Var[log ||J x||^2]", scale=sc)
        c = alt.Color("n:O", title="width n", scale=alt.Scale(scheme="category10"))
        cnl = c
        panels = []
        for act in ("linear", "relu"):
            d = v.filter(pl.col("act") == act)
            base = alt.Chart(d).properties(width=300, height=230, title=lab[act])
            r = alt.Chart(ref if log else ref.with_columns(
                pl.when(pl.col("x") < xmax / 2).then(0.0).otherwise(pl.col("x")).alias("x"),
                pl.when(pl.col("x") < xmax / 2).then(0.0).otherwise(pl.col("y")).alias("y")))
            panels.append(alt.layer(
                base.mark_rule().encode(x=xs, y=alt.Y("var_p10:Q", scale=sc), y2="var_p90:Q", color=cnl),
                base.mark_line(point=True).encode(x=xs, y=ys, color=c),
                r.mark_line(color="black", strokeWidth=0.8).encode(
                    x=alt.X("x:Q", scale=sc), y=alt.Y("y:Q", scale=sc),
                    strokeDash=alt.StrokeDash("ref:N", title="reference")),
            ))
        chart = alt.hconcat(*panels).properties(
            title="Exp 2: variance of the log-norm against L/n (1000 inits per point; bars: bootstrap 10-90%)")
        _save(chart, out, "exp02_variance_vs_L_over_n" + ("_loglog" if log else ""))


# ------------------------------------------------------------------------------------------------ exp 3

def plot_exp03(out: Path) -> None:
    out = Path(out)
    ns = _read(out, "norm_stats.csv")
    n = _args(out, "summary.json").get("n", 256)
    Ls = ns["L"].unique().sort().to_numpy()
    Lf = np.geomspace(Ls.min(), Ls.max(), 80)
    rows = []
    for branch in ns["branch"].unique().to_list():
        for scaling in ("const", "1/L"):
            for c in ns["c"].unique().to_list():
                a2 = c if scaling == "const" else c / Lf
                a2 = np.broadcast_to(a2, Lf.shape)
                per = (4 * a2 + (2 * a2 ** 2 if branch == "gaussian" else 0)) / (n * (1 + a2) ** 2)
                for L, m, vv in zip(Lf, Lf * np.log1p(a2) / LN10, Lf * per):
                    rows.append(dict(branch=branch, scaling=scaling, c=c, L=float(L), th_mean=float(m),
                                     th_var=float(vv)))
    th = pl.DataFrame(rows)
    ns = ns.with_columns((pl.col("log_sample_mean") / LN10).alias("m10"), (pl.col("median_log") / LN10).alias("med10"))
    c = alt.Color("c:O", title="c", scale=alt.Scale(scheme="category10"))
    xs = alt.X("L:Q", scale=alt.Scale(type="log"), title="depth L")
    shape = alt.Shape("scaling:N", title="scaling", scale=alt.Scale(domain=["const", "1/L"], range=["circle", "square"]))
    dash = alt.StrokeDash("scaling:N", scale=alt.Scale(domain=["const", "1/L"], range=[[1, 0], [5, 3]]))
    cols = []
    for branch in ("gaussian", "orthogonal"):
        d = alt.Chart(ns.filter(pl.col("branch") == branch))
        t = alt.Chart(th.filter(pl.col("branch") == branch))
        mean = alt.layer(
            t.mark_line(strokeWidth=1).encode(x=xs, y=alt.Y("th_mean:Q", scale=alt.Scale(type="log")),
                                              color=c, strokeDash=dash, detail="scaling:N"),
            d.mark_point(filled=True, size=50).encode(
                x=xs, y=alt.Y("m10:Q", scale=alt.Scale(type="log"), title="log10 ||J x||^2"), color=c, shape=shape),
            d.mark_point(filled=False, size=110).encode(x=xs, y="med10:Q", color=c, shape=shape),
        ).properties(width=300, height=230,
                     title=[f"{branch} branch: sample mean (filled), median (open)", "lines: (1 + alpha2)^L"])
        var = alt.layer(
            t.mark_line(strokeWidth=1).encode(x=xs, y=alt.Y("th_var:Q", scale=alt.Scale(type="log")),
                                              color=c, strokeDash=dash, detail="scaling:N"),
            d.mark_point(filled=True, size=50).encode(
                x=xs, y=alt.Y("var_log:Q", scale=alt.Scale(type="log"), title="Var[log ||J x||^2]"),
                color=c, shape=shape),
            d.transform_filter(alt.datum.scaling == "1/L").mark_rule(strokeDash=[2, 2], strokeWidth=0.8)
            .encode(y="var_4c_over_n:Q", color=c),
        ).properties(width=300, height=230,
                     title=[f"{branch} branch: log-variance (n={n})", "lines: delta method, dotted: 4c/n"])
        cols.append(alt.vconcat(mean, var))
    _save(alt.hconcat(*cols).properties(title="Exp 3a: residual nets x -> x + A x, constant vs c/L branch variance"),
          out, "exp03a_mean_and_var_vs_L")

    sp = _read(out, "spectra.csv")
    cl = sp.filter(pl.col("branch") != "gaussian-const").with_columns(
        (pl.col("branch") + " L=" + pl.col("L").cast(pl.Utf8)).alias("series"),
        (pl.col("c") / 2).alias("half_c"))
    xa = alt.X("alpha:Q", title="alpha = i/n")
    base = alt.Chart(cl).properties(width=W, height=H)
    col = alt.Color("branch:N", scale=alt.Scale(domain=["gaussian", "orthogonal"], range=["#1f77b4", "#d62728"]))
    left = alt.layer(
        _band(base, xa, "logsv_p10:Q", "logsv_p90:Q", col, 0.2),
        base.mark_line().encode(x=xa, y=alt.Y("logsv_mean:Q", title="log s_i(J)"), color=col,
                                strokeDash=alt.StrokeDash("L:O", title="L"), detail="series:N"),
        base.mark_rule(strokeDash=[2, 2], color="black", strokeWidth=0.7).encode(y="half_c:Q"),
    ).facet(column=alt.Column("c:O", title="alpha2 = c/L, c =")).resolve_scale(y="independent").properties(
        title="singular values of J for c/L scaling (dotted: c/2 = log sqrt(e^c))")
    co = sp.filter(pl.col("branch") == "gaussian-const").with_columns(
        (pl.col("logsv_mean") / pl.col("L")).alias("e"), (pl.col("logsv_p10") / pl.col("L")).alias("lo"),
        (pl.col("logsv_p90") / pl.col("L")).alias("hi"))
    b2 = alt.Chart(co).properties(width=W, height=H)
    cc = alt.Color("c:O", title="c", scale=alt.Scale(scheme="category10"))
    right = alt.layer(_band(b2, xa, "lo:Q", "hi:Q", cc, 0.2),
                      b2.mark_line().encode(x=xa, y=alt.Y("e:Q", title="(1/L) log s_i"), color=cc)).properties(
        title=f"constant alpha2 = c, L = {int(co['L'][0]) if co.height else ''}: exponents")
    _save(alt.hconcat(left, right).resolve_scale(color="independent").properties(title="Exp 3b: spectra"),
          out, "exp03b_spectra")


# ------------------------------------------------------------------------------------------------ exp 4

def plot_exp04(out: Path) -> None:
    from . import saxe
    out = Path(out)
    cv = _read(out, "curves.csv")
    pt = _read(out, "plateau.csv")
    svals = sorted(pt["s"].unique().to_list(), reverse=True)
    k = len(svals)
    ucols = [f"u{m + 1}" for m in range(k)]

    long = cv.filter(pl.col("t") > 0).unpivot(index=["init", "N", "eps", "t"], on=ucols, variable_name="mode",
                                               value_name="u")
    long = long.with_columns(
        pl.col("mode").replace_strict({f"u{m + 1}": f"s={svals[m]:g}" for m in range(k)}).alias("mode"),
        pl.lit("GD").alias("kind"),
        pl.when(pl.col("init") == "random").then(pl.format("random eps={}", pl.col("eps")))
        .otherwise(pl.format("eps={}", pl.col("eps"))).alias("panel"))
    th_rows = []
    for (init, N, eps), g in long.group_by(["init", "N", "eps"]):
        t = np.geomspace(g["t"].min(), g["t"].max(), 300)
        u = saxe.integrate_mode(np.full(k, eps ** N), np.array(svals), int(N), t)
        for m in range(k):
            th_rows.append(pl.DataFrame({"init": init, "N": N, "eps": eps, "t": t, "mode": f"s={svals[m]:g}",
                                         "u": u[:, m], "kind": "mode equation",
                                         "panel": (f"random eps={eps}" if init == "random" else f"eps={eps}")}))
    long = pl.concat([long, pl.concat(th_rows).cast(long.schema)], how="vertical")
    panels = sorted(long["panel"].unique().to_list(), key=lambda p: (p.startswith("random"), float(p.split("=")[-1])))
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("t:Q", scale=alt.Scale(type="log"), title="t / tau",
                axis=alt.Axis(values=[1e-3, 1e-2, 1e-1, 1, 10, 100, 1000], format="~g")),
        opacity=alt.Opacity("kind:N", scale=alt.Scale(domain=["GD", "mode equation"], range=[0.55, 1]),
                            legend=None),
        y=alt.Y("u:Q", title="mode strength u"),
        color=alt.Color("mode:N", title="mode"),
        strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(domain=["GD", "mode equation"], range=[[1, 0], [4, 3]])),
        strokeWidth=alt.StrokeWidth("kind:N", scale=alt.Scale(domain=["GD", "mode equation"], range=[2.2, 1]),
                                    legend=None),
        detail="mode:N",
    ).properties(width=190, height=120).facet(
        row=alt.Row("N:O", title="depth N"), column=alt.Column("panel:N", sort=panels, title=None)
    ).resolve_scale(y="independent").properties(
        title=["Exp 4a: Saxe mode dynamics under GD vs the integrated mode equation",
               "balanced aligned init; last column: random Gaussian init (singular values; dashed = balanced prediction)"])
    _save(chart, out, "exp04a_learning_curves")

    # (b) plateau time vs eps
    bal = pt.filter(pl.col("init").is_null() | (pl.col("init") == "")) if "init" in pt.columns else pt
    bal = bal.filter(~pl.col("no_plateau"))
    meas = bal.filter(~pl.col("censored")).select("N", "eps", "s", pl.col("t_half_measured").alias("t"))
    cens = bal.filter(pl.col("censored")).select("N", "eps", "s", pl.col("tmax").alias("t"))
    eps_f = np.geomspace(float(bal["eps"].min()) * 0.8, 1.0, 60)
    rows = []
    for N in sorted(bal["N"].unique().to_list()):
        for s in svals:
            for e in eps_f:
                tt = saxe.time_to_reach(e ** N, s, N)
                if tt > 0:
                    rows.append(dict(N=N, s=s, eps=float(e), t=tt, line="exact mode eq."))
            if N >= 3:
                t0 = saxe.time_to_reach(eps_f[0] ** N, s, N)
                for e in eps_f[:25]:
                    rows.append(dict(N=N, s=s, eps=float(e), t=t0 * (e / eps_f[0]) ** (-(N - 2)), line="slope -(N-2)"))
    lines = pl.DataFrame(rows)
    xs = alt.X("eps:Q", scale=_logscale(pl.concat([bal["eps"], lines["eps"]]), 1.1), title="per-layer init scale eps")
    ys = alt.Y("t:Q", scale=alt.Scale(type="log"), title="time to reach s/2")
    c = alt.Color("N:O", title="N", scale=alt.Scale(scheme="category10"))
    panels = []
    for s in svals:
        panels.append(alt.layer(
            alt.Chart(lines.filter(pl.col("s") == s)).mark_line(strokeWidth=1).encode(
                x=xs, y=ys, color=c, strokeDash=alt.StrokeDash("line:N", title=None,
                                                               scale=alt.Scale(range=[[1, 0], [2, 2]])),
                detail="N:O"),
            alt.Chart(meas.filter(pl.col("s") == s)).mark_point(filled=True, size=60).encode(x=xs, y=ys, color=c),
            alt.Chart(cens.filter(pl.col("s") == s)).mark_point(shape="triangle-up", filled=False, size=110)
            .encode(x=xs, y=ys, color=c),
        ).properties(width=260, height=220, title=f"mode s = {s:g}"))
    _save(alt.hconcat(*panels).properties(
        title=["Exp 4b: plateau time vs init scale",
               "dots: GD; open triangles: censored (did not escape by t_max); lines: exact mode equation"]),
        out, "exp04b_plateau_vs_eps")

    # (c) Hessian and stable lr
    hs = _read(out, "hessian.csv")
    h1 = hs.filter(pl.col("target").str.starts_with("s=1"))
    h3 = hs.filter(~pl.col("target").str.starts_with("s=1"))
    hd = pl.concat([
        h1.select("N", pl.col("hess_top").alias("v"), pl.lit("s=1: measured").alias("series")),
        h1.select("N", pl.col("N").cast(pl.Float64).alias("v"), pl.lit("s=1: N").alias("series")),
        h3.select("N", pl.col("hess_top").alias("v"), pl.lit("s=(3,2,1): measured").alias("series")),
        h3.select("N", pl.col("hess_top_pred").alias("v"), pl.lit("s=(3,2,1): N s_max^(2-2/N)").alias("series")),
    ])
    xN = alt.X("N:Q", title="depth N")
    is_pred = alt.datum.series == "s=1: N"
    left = alt.layer(
        alt.Chart(hd).transform_filter(alt.FieldOneOfPredicate("series", ["s=1: N", "s=(3,2,1): N s_max^(2-2/N)"]))
        .mark_line(strokeDash=[4, 3], color="black", strokeWidth=0.8).encode(x=xN, y="v:Q", detail="series:N"),
        alt.Chart(hd).transform_filter(alt.FieldOneOfPredicate("series", ["s=1: measured", "s=(3,2,1): measured"]))
        .mark_point(filled=True, size=70).encode(x=xN, y=alt.Y("v:Q", title="top Hessian eigenvalue at solution"),
                                                 color=alt.Color("series:N", title=None)),
    ).properties(width=280, height=220, title="curvature (dashed: prediction)")
    del is_pred
    ld = h1.select("N", pl.col("max_stable_lr").alias("lr"), (2.0 / pl.col("N")).alias("pred"))
    right = alt.layer(
        alt.Chart(ld).mark_line(strokeDash=[4, 3], color="black").encode(x=xN, y="pred:Q"),
        alt.Chart(ld).mark_point(filled=True, size=70, color="#f58518").encode(
            x=xN, y=alt.Y("lr:Q", scale=_logscale(ld["lr"], 1.3), title="largest stable learning rate")),
    ).properties(width=280, height=220, title="GD stability at the s=1 solution (dashed: 2/N)")
    _save(alt.hconcat(left, right).properties(title="Exp 4c: curvature at the balanced solution"),
          out, "exp04c_hessian_and_lr")

    # (d) conservation
    cs = out / "conservation_series.csv"
    if cs.exists():
        d = _read(out, "conservation_series.csv").filter(pl.col("rel_change") > 0)
        chart = alt.Chart(d).mark_line().encode(
            x=alt.X("t:Q", scale=_logscale(d.filter(pl.col("t") > 0)["t"], 1.1), title="t / tau (log)"),
            y=alt.Y("rel_change:Q", scale=alt.Scale(type="log"), title="max_l |D_l(t) - D_l(0)| / |D_l(0)|"),
            color=alt.Color("N:O", title="N", scale=alt.Scale(scheme="category10"))).properties(
            width=380, height=240,
            title=["Exp 4d: conservation of D_l = W_{l+1}^T W_{l+1} - W_l W_l^T (random init)",
                   "drift is step-size error: it halves with the learning rate (conservation.csv)"])
        _save(chart, out, "exp04d_conservation")


# ------------------------------------------------------------------------------------------------ exp 5

def _arch_style(archs):
    dash = [[5, 3] if ("BN" in a or "Pre-LN" in a or "residual" in a.lower()) else [1, 0] for a in archs]
    color = alt.Color("arch:N", sort=archs, scale=alt.Scale(domain=archs, scheme="tableau20"), title="architecture")
    # same field and title as the colour channel -> Vega-Lite merges them into one legend showing both
    sd = alt.StrokeDash("arch:N", sort=archs, scale=alt.Scale(domain=archs, range=dash), title="architecture")
    return color, sd


def plot_exp05(out: Path) -> None:
    from . import nets
    out = Path(out)
    gl = _read(out, "grad_per_layer.csv")
    gr = _read(out, "grad_ratio.csv")
    archs = gr["arch"].unique(maintain_order=True).to_list()
    color, sd = _arch_style(archs)
    m = _args(out)
    sub = f"n={m['n']}, batch {m['batch']}, {m['seeds']} inits, loss: {m.get('loss', 'mse')}" if m else ""

    for L in sorted(gl["L"].unique().to_list()):
        d = gl.filter(pl.col("L") == L).with_columns((pl.col("layer") - 1).alias("input_index"))
        base = alt.Chart(d).properties(width=420, height=300)
        w = alt.layer(
            _band(base, "layer:Q", "log10_grad_p10:Q", "log10_grad_p90:Q", color, 0.12),
            base.mark_line(strokeWidth=1.5).encode(x=alt.X("layer:Q", title="layer index l"),
                                                   y=alt.Y("log10_grad_mean:Q", title="log10 ||dL/dW_l||_F"),
                                                   color=color, strokeDash=sd),
        ).properties(title="weight gradients")
        a = alt.layer(
            _band(base, "input_index:Q", "log10_actgrad_input_p10:Q", "log10_actgrad_input_p90:Q", color, 0.12),
            base.mark_line(strokeWidth=1.5).encode(x=alt.X("input_index:Q", title="layer input index l (0 = net input)"),
                                                   y=alt.Y("log10_actgrad_input_mean:Q", title="log10 ||dL/dh_l||"),
                                                   color=color, strokeDash=sd),
        ).properties(title="back-propagated activation gradients")
        _save(alt.hconcat(w, a).properties(title=[f"Exp 5a: per-layer gradient norms at init, L = {L}", sub]),
              out, f"exp05a_grad_per_layer_L{L}")

    xs = alt.X("L:Q", scale=_logscale(gr["L"]), title="depth L")
    panels = []
    for key, title in (("log10_first_over_last", "weight gradients: log10 ||dL/dW_1|| / ||dL/dW_L||"),
                       ("act_log10_first_over_last", "activation gradients: log10 ||dL/dh_0|| / ||dL/dh_{L-1}||")):
        ys = alt.Y(f"{key}_mean:Q", title=title.split(": ")[1])
        b = alt.Chart(gr)
        panels.append(alt.layer(
            b.mark_rule().encode(x=xs, y=alt.Y(f"{key}_p10:Q"), y2=f"{key}_p90:Q",
                                 color=color),
            b.mark_line(point=True).encode(x=xs, y=ys, color=color, strokeDash=sd),
        ).properties(width=380, height=300, title=title.split(":")[0]))
    _save(alt.hconcat(*panels).properties(title="Exp 5b: first/last-layer gradient ratio vs depth"),
          out, "exp05b_first_last_ratio")

    tt = _read(out, "tanh_transition.csv")
    fine = np.geomspace(float(tt["sigma_w2"].min()), float(tt["sigma_w2"].max()), 200)
    th = pl.DataFrame({"sigma_w2": fine, "th": [0.5 * math.log(nets.chi1_tanh(x)[1]) for x in fine]})
    xs = alt.X("sigma_w2:Q", scale=_logscale(tt["sigma_w2"], 1.08), title="sigma_w^2")
    chart = alt.layer(
        alt.Chart(th).mark_line(color="black", strokeWidth=1).encode(x=xs, y="th:Q"),
        alt.Chart(pl.DataFrame({"x": [1.0]})).mark_rule(color="red", strokeDash=[2, 2]).encode(x="x:Q"),
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="gray").encode(y="y:Q"),
        alt.Chart(tt).mark_rule().encode(x=xs, y="rate_p10:Q", y2="rate_p90:Q"),
        alt.Chart(tt).mark_point(filled=True, size=60).encode(
            x=xs, y=alt.Y("rate_mean:Q", title="backward growth rate of log ||dL/dh_l|| per layer")),
    ).properties(width=420, height=280, title=[
        "Exp 5c: tanh order-to-chaos transition",
        f"dots: measured (L={m.get('tanh_L', 50)}, fit over l >= L/4); line: mean field 0.5 log chi_1(q*); red: chi_1 = 1"])
    _save(chart, out, "exp05c_tanh_transition")

    js = _read(out, "jacobian_spread.csv")
    chart = alt.Chart(js).mark_bar().encode(
        x=alt.X("arch:N", sort=archs, title=None, axis=alt.Axis(labelAngle=-50)),
        xOffset=alt.XOffset("L:O"),
        y=alt.Y("log10_cond_nonnull:Q", title="log10 s_max/s_min (non-null part)"),
        color=alt.Color("L:O", title="L", scale=alt.Scale(scheme="category10")),
        tooltip=["arch", "L", "null_dirs_max", "dim", "top_exp", "spread_exp", "log10_cond_nonnull"],
    ).properties(width=700, height=280, title=[
        "Exp 5d: end-to-end Jacobian spread at init",
        "single-sample Jacobian at width 32; BN nets: batch Jacobian (16 samples x 16 features); nulls excluded"])
    _save(chart, out, "exp05d_jacobian_spread")

    pre = out / "preln_stream.csv"
    if pre.exists():
        p = _read(out, "preln_stream.csv")
        if "branch" not in p.columns:                      # results written before the linear branch existed
            p = p.with_columns(pl.lit("ReLU").alias("branch"))
        # statistics at layer l do not depend on total depth L (curves for smaller L lie exactly on top),
        # so only the deepest net is drawn
        Lm = int(p["L"].max())
        p = p.filter(pl.col("L") == Lm)
        branches = [b for b in ("ReLU", "linear") if b in p["branch"].unique().to_list()]
        bcol = alt.Color("branch:N", scale=alt.Scale(domain=branches, range=["#d62728", "#1f77b4"][:len(branches)]),
                         title="branch")
        long = p.unpivot(index=["branch", "L", "layer"], on=["stream_ms_before", "stream_centred_var_before"],
                         variable_name="stat", value_name="v").with_columns(
            pl.col("stat").replace_strict({"stream_ms_before": "mean square",
                                           "stream_centred_var_before": "centred variance"}))
        xs = alt.X("layer:Q", scale=_logscale(p["layer"], 1.05), title="layer l")
        left = alt.Chart(long).mark_line().encode(
            x=xs, y=alt.Y("v:Q", scale=_logscale(long["v"]), title="stream statistic per coordinate"),
            color=bcol, strokeDash=alt.StrokeDash("stat:N", title=None),
            detail="stat:N").properties(width=300, height=240, title="stream growth")
        lay = p["layer"].to_numpy().astype(float)
        refs = []
        for b, ref, f in (("linear", "~ 1/sqrt(l)", lambda l: np.sqrt(2.0 / l)), ("ReLU", "~ 1/l", lambda l: 2.0 / l)):
            if b in branches:
                rb = p.filter(pl.col("branch") == b).sort("layer")
                r1 = float(rb.filter(pl.col("layer") == 2)["branch_over_stream"][0])
                refs.append(pl.DataFrame({"layer": rb["layer"], "v": r1 * f(rb["layer"].to_numpy().astype(float)),
                                          "ref": ref}))
        refs = pl.concat(refs)
        ry = _logscale(np.concatenate([p["branch_over_stream"].to_numpy(), refs["v"].to_numpy()]))
        right = alt.layer(
            alt.Chart(p).mark_line().encode(
                x=xs, y=alt.Y("branch_over_stream:Q", scale=ry, title="||branch_l|| / ||stream_l||"),
                color=bcol),
            alt.Chart(refs).mark_line(color="black", strokeWidth=0.8).encode(
                x=xs, y=alt.Y("v:Q", scale=ry), strokeDash=alt.StrokeDash("ref:N", title="reference")),
        ).properties(width=300, height=240, title="relative branch contribution")
        _save(alt.hconcat(left, right).resolve_scale(strokeDash="independent").properties(
            title=[f"Exp 5e: Pre-LN residual x + branch(LN(x)), L = {Lm}",
                   "branch: ReLU(W LN x), sigma^2 = 2 (red) or W LN x, sigma^2 = 1 (blue, zero mean: its two stream curves coincide)"]),
              out, "exp05e_preln_stream")


# ------------------------------------------------------------------------------------------------ exp 6

def plot_exp06(out: Path) -> None:
    out = Path(out)
    sp = _read(out, "spectra.csv")
    n = int(sp.filter(pl.col("variant") == "plain")["index"].max())
    plain = sp.filter(pl.col("variant") == "plain").with_columns(((pl.col("index") - 0.5) / n).alias("alpha"))
    norm = sp.filter(pl.col("variant").is_in(["scalar norm", "LayerNorm"])).with_columns(
        ((pl.col("index") + 0.5) / n).alias("alpha"))
    longp = pl.concat([
        norm.select("L", "alpha", "variant", pl.col("predicted_A").alias("v"), pl.lit("(A) shift by top exponent").alias("pred")),
        norm.select("L", "alpha", "variant", pl.col("predicted_B").alias("v"),
                    pl.lit("(B) shift by realised drift (1/L) log||Jx||").alias("pred")),
    ])
    vcol = alt.Color("variant:N", scale=alt.Scale(domain=["scalar norm", "LayerNorm"], range=["#1f77b4", "#d62728"]))
    rows = []
    for zoom in (False, True):
        xa = alt.X("alpha:Q", title="alpha = i/n", scale=alt.Scale(domain=[0, 0.25] if zoom else [0, 1]))
        ydom = None
        parts = []
        for L in sorted(sp["L"].unique().to_list()):
            nm = norm.filter(pl.col("L") == L)
            pl_ = plain.filter(pl.col("L") == L)
            lp = longp.filter(pl.col("L") == L)
            if zoom:
                nm, pl_, lp = (d.filter(pl.col("alpha") <= 0.25) for d in (nm, pl_, lp))
                lo = float(nm["exp_mean"].min()) - 0.02
                ydom = [lo, 0.08]
            else:
                ydom = [-4, 0.3]
            ys = alt.Scale(domain=ydom, clamp=True)
            parts.append(alt.layer(
                alt.Chart(pl_).mark_line(color="gray", strokeWidth=1).encode(x=xa, y=alt.Y("exp_mean:Q", scale=ys)),
                _band(alt.Chart(nm), xa, alt.Y("exp_p10:Q", scale=ys), "exp_p90:Q", vcol, 0.25),
                alt.Chart(nm).mark_line(strokeWidth=1.8).encode(
                    x=xa, y=alt.Y("exp_mean:Q", scale=ys, title="Lyapunov exponent"), color=vcol),
                alt.Chart(lp).mark_line(strokeWidth=1, color="black").encode(
                    x=xa, y=alt.Y("v:Q", scale=ys), detail="variant:N",
                    strokeDash=alt.StrokeDash("pred:N", title="prediction", scale=alt.Scale(range=[[5, 3], [1, 2]]))),
                alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="black", strokeWidth=0.5).encode(y="y:Q"),
            ).properties(width=330, height=220,
                         title=f"L = {L}: " + ("zoom on the top of the spectrum" if zoom else "full spectrum (nulls dropped)")))
        rows.append(alt.hconcat(*parts))
    _save(alt.vconcat(*rows).properties(title=[
        f"Exp 6a: exponents of normalized linear nets (n = {_args(out).get('n', 256)}) vs the shifted plain spectrum (gray)",
        "(A) document: lambda_{k+1} - lambda_1;  (B) exact at finite L: lambda_{k+1} - (1/L) log||J x||"]),
        out, "exp06a_spectra")

    rp = _read(out, "representations.csv")
    palette = {"plain": "#555555", "scalar norm": "#1f77b4", "LayerNorm": "#d62728", "BatchNorm": "#2ca02c"}
    for corr, name, title in (
            (False, "exp06b_rank_collapse",
             [f"Exp 6b: rank collapse, i.i.d. Gaussian inputs (batch {_args(out).get('batch', 64)})",
              "plain lies exactly under scalar norm: a scalar rescaling does not change directions"]),
            (True, "exp06c_correlated_inputs",
             ["Exp 6c: strongly correlated inputs (|cos| ~ 0.96), plain vs BatchNorm",
              "BatchNorm reaches the same partly correlated state as from i.i.d. inputs (6b)"])):
        d = rp.filter(pl.col("kind").str.contains("correlated") == corr).with_columns(
            pl.col("kind").str.replace(r" \(correlated inputs\)", ""))
        kinds = [k for k in palette if k in set(d["kind"].to_list())]
        kc = alt.Color("kind:N", sort=kinds, scale=alt.Scale(domain=kinds, range=[palette[k] for k in kinds]),
                       title=None)
        cols = []
        for nn in sorted(d["n"].unique().to_list()):
            dn = d.filter(pl.col("n") == nn)
            b = alt.Chart(dn).properties(width=300, height=200)
            xd = alt.X("depth:Q", title="depth")
            er = alt.layer(_band(b, xd, "erank_p10:Q", "erank_p90:Q", kc, 0.2),
                           b.mark_line().encode(x=xd, y=alt.Y("erank_mean:Q", title="effective rank"), color=kc)
                           ).properties(title=f"n = {nn}: effective rank of sample directions")
            ind = math.sqrt(2 / (math.pi * nn))
            mc = alt.layer(_band(b, xd, "abscos_p10:Q", "abscos_p90:Q", kc, 0.2),
                           b.mark_line().encode(x=xd, y=alt.Y("abscos_mean:Q", title="mean |cos| between samples"),
                                                color=kc),
                           alt.Chart(pl.DataFrame({"y": [ind]})).mark_rule(strokeDash=[2, 2], color="black")
                           .encode(y="y:Q")).properties(
                title=f"n = {nn}: mean |cos| (dotted: independent vectors)")
            cols.append(alt.vconcat(er, mc))
        _save(alt.hconcat(*cols).properties(title=title), out, name)


ALL = {1: plot_exp01, 2: plot_exp02, 3: plot_exp03, 4: plot_exp04, 5: plot_exp05, 6: plot_exp06}
