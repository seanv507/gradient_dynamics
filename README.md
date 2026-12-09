# Gradient dynamics in deep linear and near-linear networks

Numerical checks of the claims in `docs/gradients_notes.md`, following the plan in `EXPERIMENTS.md`.
Shared code is in `src/gradlab/`, one script per experiment is in `experiments/`, and figures and CSVs are in `results/expNN/`.

For a guided read, open [`notebooks/gradient_dynamics_walkthrough.ipynb`](notebooks/gradient_dynamics_walkthrough.ipynb). It goes through the notes section by section, spells out each derivation, runs small live checks, and puts each claim next to the experimental evidence, ending with a scorecard. Its tables are read from the CSVs in `results/`, so they follow any rerun. It runs in a few seconds with the `.venv` kernel (`uv pip install --python .venv/bin/python -e '.[notebook]'`).

## Setup and running

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e . pytest
.venv/bin/python -m pytest -q                                # 15 tests
.venv/bin/python experiments/exp01_lyapunov_spectrum.py --quick   # smoke test; drop --quick for the full run
```

Every script takes `--seed`, `--out`, `--quick`, `--device` (`auto|cpu|cuda`) and its main hyperparameters (see `--help`).

**Figures.** Plots are made with Altair from the CSVs each experiment writes; `src/gradlab/figures.py` has one `plot_expNN` function per experiment. Every figure is saved twice: as a static `.png` and as an interactive `.html` with zoom and tooltips. To redraw figures without rerunning any computation, use `.venv/bin/python experiments/make_figures.py [1 2 …]` (no arguments redraws all). Computation stays in numpy/torch. Results become Polars tables only at output: per-element series (one row per spectrum index, layer or time step) are built straight from numpy arrays with `utils.table`, while per-configuration summaries stay lists of dicts. `utils.write_csv` writes either kind, and the figures read the CSVs back with Polars, because Altair accepts DataFrames but not numpy arrays. pandas is not used. PNG export uses `vl-convert-python`, which needs no browser.

**Precision and devices.** All spectra, Jacobians, Saxe dynamics and the gradient-norm experiment run in float64 on the CPU. On a consumer GPU (here an RTX 2050), float64 is about 1/64 of float32 throughput, and in a benchmark it was no faster than the CPU for the QR-heavy code. The GPU is used in float32 only for bulk sampling of norm statistics: exp 1c, exp 2, and the exp 3 norms. In those, the vector is renormalised every layer and the log-norm is accumulated in float64. A test checks that float32-GPU and float64-CPU log-norms agree to 1e-4 over 100 layers. The Haar matrices for the exp 3 spectra are drawn by float32 QR on the GPU and then polished to float64 orthogonality.

**Lyapunov routine.** `gradlab.products.lyapunov_spectrum` runs repeated QR, nothing is ever multiplied out, and it adds forward–backward refinement sweeps (orthogonal iteration on JᵀJ). These sweeps make the result the actual log singular values of J, not just the diagonal of R. The default `sweeps="auto"` uses about 50/L sweeps, which bounds the exponent error at about 1/(4·50). Tests compare it with `numpy`/`torch` SVD on small products. For long products the multiplied-out SVD is itself wrong: it loses singular values below about 1e-13·s_max, which is why the routine exists. Exactly-null directions (projections, dead ReLUs, BatchNorm) are detected from vanishing QR pivots and reported separately.

**Run time.** Most default runs take a few minutes. Two exceed the 5-minute target in `EXPERIMENTS.md`:
- **exp 1:** about 1.5 h here, dominated by n = 1024 with 20 seeds and refinement sweeps, while sharing the CPU with other runs.
- **exp 5:** about 35 min under the same contention.

A datacenter GPU with full float64 throughput (A100/H100) would be the way to speed up exp 1.

**Departures from the plan (all deliberate, none tuned to fit theory):**
- Exp 1: Gaussian σ² = 0.5 and 2 spectra are obtained from σ² = 1 by the exact identity W(σ²) = σ·W(1), which shifts every exponent by ½ log σ². The identity is checked directly; max error 8e-15. Orthogonal spectra use 3 inits, because they are exactly zero. Width n = 16 is added to reach L/n = 5.
- Exp 3: the orthogonal-branch norm statistics draw `Ox` directly as a uniform vector on the sphere, which has the same law as a fresh Haar `O` applied to `x`. A cross-check with real Haar matrices agrees within sampling error.
- Exp 5:
  - Uses the linear loss mean_b ⟨y_b, f(x_b)⟩ with random y, so that ∂L/∂h_l = J_{>l}ᵀ y / B isolates the Jacobian. With squared loss, the f-dependent part of the error moves in the opposite direction and partly cancels.
  - Records activation gradients ‖∂L/∂h_l‖ as well as weight gradients; see the finding below.
  - Adds off-critical linear (σ² = 0.9, 1.1) and ReLU (σ² = 1.8, 2.2) nets.
  - Adds a Pre-LN block with a zero-mean branch, x + W·LN(x), next to the planned LN → linear → ReLU branch. On the rerun every other result reproduced to within 2e-5 (log10 units) except BN plain at L = 200, whose first/last ratio moved from 10^16.16 to 10^16.22: floating-point summation order, amplified through a 10^16 explosion.
- Exp 6: adds an exact finite-L prediction (B) next to the document's (A), and a correlated-input BatchNorm study.

## Results

### Exp 1: Lyapunov spectrum of random products (`results/exp01/`)

Figures: `exp01a_exponents.png`, `exp01b_log10_singular_values.png`, `exp01c_lognorm_vs_depth.png`. Summary table: `summary.csv`.

The claim holds and improves with depth. The bulk RMS deviation of the mean exponents from ½ log(1−α), over α ≤ 0.9 at σ² = 1, is:

| L | Bulk RMS deviation |
|---|---|
| 5 | 0.11–0.12 (at every n) |
| 20 | 0.035–0.06 |
| 80 | 0.009 (n = 1024) to 0.017 (n = 64) |

Orthogonal init gives exponents of 0 to 3e-16. The log-norm drift per layer matches log σ² − 1/n to four decimals for all σ² and n. The log-norm spread follows √(2L/n) (centred panel of 1c).

Two departures from the theory:
1. **At small L the main error is finite L, not L/n.** At L = 5 the top exponent is +0.26 against 0, and the bottom is much lower than ½ log(1/n), at every width. The formula is a large-L statement.
2. **At L ≳ n** (n = 16 at L = 80, L/n = 5; n = 64 at L = 80), the curves move away from ½ log(1−α) toward Newman's exact finite-n limit ½[log(2/n) + ψ((n−i+1)/2)]. At n = 16, L = 80 the RMS deviation is 0.048 from the large-n formula and 0.017 from Newman's. The difference is in the tail, where the large-n formula diverges and the finite-n exponents stay bounded.

One minor point: the n = 1024, σ² = 1 variance at L = 200 is 0.46 against 2L/n = 0.39, about 3 standard errors high. The dedicated test in exp 2 does not show this bias.

### Exp 2: finite-width fluctuations (`results/exp02/`)

Figures: `exp02_variance_vs_L_over_n.png` and a log-log version. Fits: `fits.csv`. Setup: 1000 inits per point, n ∈ {32, …, 256}, L/n ∈ [1/16, 4].

The claim holds. Var[log‖Jx‖²] collapses onto a single line in L/n for all widths. The fitted slope through the origin is **2.06** (bootstrap 10–90%: 2.01–2.10) for linear σ² = 1. The exact per-layer value is n·ψ′(n/2) = 2 + O(1/n).

For ReLU with He init the same L/n collapse holds, but the slope is **5.34** (5.23–5.46), not 2. This matches Hanin–Rolnick's 5·Σ1/n_l, plus a small finite-n excess that is largest at n = 32. So the Σ1/n_l dependence (Hanin 2018; Hanin–Rolnick) holds for ReLU, with a different constant.

### Exp 3: residual connections and depth scaling (`results/exp03/`)

Figures: `exp03a_mean_and_var_vs_L.png`, `exp03b_spectra.png`. Tables: `norm_stats.csv`, `spectrum_summary.csv`.

The claim holds for both Gaussian and orthogonal branches (n = 256, 500 inits):
- **Constant α² = c:** the mean of ‖Jx‖² follows (1+c)^L up to L = 1000. At c = 1, L = 1000 the measured ln E‖Jx‖² is 692.6 against 693.1. The log-variance grows linearly in L, as the delta method predicts.
- **α² = c/L:** the mean converges to e^c (for c = 1: 0.952, 0.987, 1.002, 0.996 for L = 10, 50, 200, 1000). Var log‖Jx‖² stays at 4c/n independent of L; for c = 1 it is 0.0145–0.0155 against 0.0156.

The singular-value spectrum of J under c/L scaling is a fixed, depth-independent distribution: L = 50 and L = 1000 overlap, with mean s² = e^c. Gaussian and orthogonal branches give the same spectrum, consistent with a common matrix-Brownian-motion limit. With c = 1 the end-to-end J still has condition number about 10^1.3.

### Exp 4: Saxe deep linear dynamics (`results/exp04/`)

Figures: `exp04a_learning_curves.png`, `exp04b_plateau_vs_eps.png`, `exp04c_hessian_and_lr.png`, `exp04d_conservation.png`.

The claims hold:
- **Mode equation.** Full-batch GD at learning rate 0.1/λ_top follows the integrated mode equation for every N and ε. The 44 measured half-way times agree with exact quadrature to at most 1.6% (median 0.2%).
- **Plateau scaling.** The local log-log slope of plateau time against ε approaches −(N−2) once u₀ = ε^N is small: −2.05 (N = 4, ε 0.1→0.3), −4.08 (N = 6, ε 0.3→0.6), −5.99 (N = 8, ε 0.3→0.6). Where u₀ is not yet small the slope departs from the asymptote, for example N = 3 gives −1.2 at ε 0.1→0.3. The exact quadrature still matches there. N = 2 shows the logarithmic dependence.
- **Censored runs.** N = 6 and 8 at ε = 0.1 did not escape within t = 300τ; their predicted times are 2.5·10³ and 1.7·10⁵.
- **Hessian.** At the balanced solution the top eigenvalue is exactly N for s = 1 (to 1e-14) and N·s_max^(2−2/N) for s = (3, 2, 1). The largest stable learning rate found by bisection is 2/N to within 0.03%.
- **Conservation law.** Exact (1e-14) for balanced init. For random init the drift is 0.06–2% and halves when the learning rate halves, so it is step-size error.
- **Random Gaussian small init.** It does not decouple. Its modes arrive later and in a different order than the balanced prediction (e.g. N = 4, s = 1: 13.3 against 5.2).

### Exp 5: gradient norms by architecture (`results/exp05/`)

Figures: `exp05a_grad_per_layer_L{10,50,200}.png`, `exp05b_first_last_ratio.png`, `exp05c_tanh_transition.png`, `exp05d_jacobian_spread.png`, `exp05e_preln_stream.png`. Setup: n = 256, batch 128, 20 inits.

**Methodological finding.** In plain nets the per-layer *weight*-gradient norm ‖∂L/∂W_l‖ is flat in l at any scale. The ratio of first to last weight gradient is 10^0.00 for linear σ² = 0.9, 1 and 1.1 alike. The reason is that ‖∂L/∂W_l‖ ≈ ‖∂L/∂h_l‖·‖h_{l−1}‖, and the backward and forward factors σ^(L−l) and σ^(l−1) cancel. The instability shows up instead in the overall gradient scale and in the *activation* gradients, so the checks below use those.

Results against the document's claims:
- **Linear and ReLU nets are exponentially unstable away from critical scale.** Confirmed. At L = 200, the activation-gradient ratio from first to last layer is:

  | Net | σ² = critical × 0.9 | critical | critical × 1.1 |
  |---|---|---|---|
  | Linear (critical σ² = 1) | 10^−4.6 | 10^0.0 | 10^+4.1 |
  | ReLU (critical σ² = 2) | 10^−4.7 | 10^−0.2 | 10^+3.9 |

- **tanh order/chaos transition near χ₁ = 1.** Confirmed. The measured backward growth rate of ‖∂L/∂h_l‖ per layer matches ½ log χ₁(q*) from Gauss–Hermite quadrature across σ_w² from 0.5 to 4 (e.g. −0.346 against −0.347 at 0.5; 0.155 against 0.155 at 4).
  - The exception is σ_w² = 1 exactly: −0.018 against about 0. With σ_b = 0, the variance q_l decays as a power law there, so gradients decay sub-exponentially rather than not at all.
  - Every plain net, including tanh at criticality, has a badly conditioned end-to-end Jacobian: log10 s_max/s_min ≈ 200 at L = 200, width 32. ReLU nets lose 23–26 of 32 directions exactly.
- **BN plain nets explode at init; BN with skips does not.** Confirmed. BN plain has a first/last gradient ratio of 10^0.8, 10^4.1 and 10^16.4 at L = 10, 50, 200: exponential, about 0.08 decades per layer.
  - In squared norm that is a factor of 1.46 per layer (activation gradients between L = 50 and L = 200). Yang et al.'s mean-field rate for ReLU(BN(W h)) layers at batch 128 is 1.48, falling to π/(π−1) ≈ 1.47 for large batches. I evaluated their Theorem 3.10 with the arccosine kernel normalised to J₁(1) = 1; that normalisation is my reading of the paper, not checked against their code. BN residual has 10^0.4, 10^0.9 and 10^1.6, i.e. sub-exponential, with a well-conditioned Jacobian (log10 cond 7 at L = 200).
- **Pre-LN stream norm grows roughly like the layer index, so block l contributes about 1/√l.** Confirmed for a zero-mean branch; with the block in the plan (LN → linear → ReLU) it falls like 1/l instead.
  - The *centred* stream variance grows ∝ l (log-log slope 0.99), as claimed.
  - The raw stream mean-square grows ∝ l² (slope 1.99), because every ReLU branch adds a positive mean along the all-ones direction.
  - So the measured ‖branch_l‖/‖stream_l‖ falls like **1/l** (slope −1.00), not 1/√l.

  - With a zero-mean branch, x + W·LN(x) at σ² = 1 (same added variance per block, added after the first run), the claim holds exactly: mean square and centred variance both grow with slope 1.00 (stream mean square 49.8 at l = 50, 199 at l = 200), and ‖branch_l‖/‖stream_l‖ has slope −0.50, within 1.4% of 1/√l at every layer (0.142 against 0.141 at l = 50, 0.071 against 0.071 at l = 200).
  - The two branches give similar gradient flow at init: first/last activation-gradient ratio 10^1.5 (ReLU) and 10^1.2 (linear) at L = 200.

  So the difference comes from the ReLU's mean. A transformer-style branch ending in a linear layer behaves like the zero-mean case.

### Exp 6: normalization and the linear Lyapunov spectrum (`results/exp06/`)

Figures: `exp06a_spectra.png`, `exp06b_rank_collapse.png`, `exp06c_correlated_inputs.png`. Table: `spectra_summary.csv`. Setup: n = 256, 20 inits.

**Scalar normalization.**
- Normalization leaves the direction exactly unchanged: the trajectory matches the plain net to 7e-16.
- It produces exactly one null exponent (two for LayerNorm).
- It shifts the remaining spectrum by a common drift.

**Which drift (a discrepancy with the document).** The document predicts (A) λ_{k+1} − λ₁. The exact statement at finite L is (B) λ_{k+1} − (1/L) log‖Jx‖, from the identity Jacobian = P J / ‖Jx‖. (B) is accurate to an RMS of 0.0025 at L = 50 and 0.0008 at L = 200. (A) is off by 0.046 and 0.015, because at L < n the forward vector has not aligned with the top Oseledets direction and its realised drift is below λ₁.

As a consequence, the top normalized exponent is **positive** in 20 of 20 inits (+0.044 at L = 50, +0.012 at L = 200). So "contracts in every non-radial direction" holds only asymptotically (L ≫ n), and the error shrinks like the λ₁ − drift gap. LayerNorm behaves the same way relative to the mean-centred product.

**Rank collapse.** Plain, scalar-norm and LayerNorm nets collapse at the same rate. Mean |cos| between samples rises from 0.05 to 0.57–0.59 at n = 256, L = 200, and to 0.80–0.83 at n = 64. The collapse is slow at large width because the top exponent gap λ₁ − λ₂ is O(1/n).

**BatchNorm.** BN across the batch (64 samples) stops the collapse at a stationary state that does not depend on the inputs. From i.i.d. inputs and from strongly correlated ones (|cos| 0.96) it reaches the same point, while the plain net stays at 0.96:

| n | effective rank (of 64) | mean \|cos\| | \|cos\| of independent vectors |
|---|---|---|---|
| 64 | 11.7 | 0.28 | 0.10 |
| 256 | 25.9 | 0.18 | 0.05 |

The state is not orthogonal: from i.i.d. inputs BN *raises* |cos| above its starting value. This agrees with Daneshmand, Joudaki and Bach (2021), who prove orthogonalization only up to a deviation inversely proportional to width, and the remaining correlation here does fall as n grows. Their deviation measure differs from mean |cos|, so the rate of that fall is not tested here. So "BN moves the Gram toward orthogonality" holds as a pull toward a fixed, much less correlated Gram matrix from any start; at finite width the fixed point is only partly decorrelated.

## Tests

`pytest` covers:
- orthogonal init (singular values = 1) and Gaussian entry variance;
- the Lyapunov routine against SVD (single, batched, regenerated layers, default-sweep accuracy, no overflow at L = 2000, null detection);
- the N = 2 mode equation against the closed-form logistic and plateau time;
- the Saxe gradient against autograd, and balanced init;
- linear-net layer Jacobians, χ₁ at criticality;
- float32-GPU against float64-CPU log-norms (skipped without CUDA).
