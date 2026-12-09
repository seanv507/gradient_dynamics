# Experiments: vanishing/exploding gradients in deep linear and near-linear networks

Context: see `docs/gradients_notes.md` (exported from the Doc "Vanishing and Exploding Gradients: What Deep Linear Networks Explain"). Each experiment below tests one claim from that document numerically. Read it first.

## Stack and conventions

- Python 3.11+, NumPy, SciPy, PyTorch (CPU is enough), Altair for plots (Polars DataFrames as its input, no pandas). No other plotting libraries. (Changed from Matplotlib at the project owner's request.)
- Layout: one script per experiment in `experiments/expNN_name.py`, shared code in `src/gradlab/` (init schemes, network builders, Jacobian and spectrum utilities). Plots and CSVs go to `results/expNN/`. Figures saved as PNG and the raw numbers as CSV.
- Every script takes `--seed`, `--out` and the main hyperparameters as argparse flags, with defaults that run in under 5 minutes on a laptop. A `--quick` flag shrinks sizes for smoke tests.
- Use float64 throughout for the spectrum experiments (singular values span many orders of magnitude). Compute log singular values via QR re-orthogonalization during the product (standard Lyapunov method) so nothing overflows.
- Seed everything. Report mean and a band (10th-90th percentile) over at least 20 seeds for any random-init statistic.
- Add `tests/` with pytest checks for the utilities: orthogonal init has all singular values 1, the Lyapunov routine matches `numpy.linalg.svd` on a small product, the mode-equation integrator reproduces the closed-form logistic solution for N = 2.

## Shared building blocks (`src/gradlab/`)

- `init.py`: `gaussian(n, sigma2)` with entry variance sigma2/n; `orthogonal(n, gain)`.
- `products.py`: `lyapunov_spectrum(layer_fn, n, L, ...)` returning the n exponents of the product of L layer Jacobians via repeated QR; a function returning full singular values of the product for small cases.
- `nets.py`: builders for the architectures below, each exposing the end-to-end Jacobian at init and per-layer gradient norms for a given loss.
  - `plain_linear`: x -> W x
  - `residual_linear(alpha2_scale)`: x -> x + A x, with A entry variance `alpha2/n` where `alpha2 = c` (constant) or `c / L`.
  - `ln_linear`: x -> LN(W x), parameter-free LN (subtract mean, divide by std).
  - `plain_relu`, `plain_tanh`, `preln_block`, `bn_block` for experiment 5.

## Experiment 1: Lyapunov spectrum of random matrix products

Claim: for Gaussian init at critical scale (sigma2 = 1), large n and large L, the Lyapunov exponent at quantile alpha = i/n is 0.5 * log(1 - alpha) (the triangle law of Isopi and Newman, the large-n limit of Newman's exact finite-n exponents), so squared singular values of J are about (1 - alpha)^L. When L >= n, Newman's exact finite-n exponents 0.5 * [log(2 sigma2 / n) + digamma((n - i + 1) / 2)] apply instead. Orthogonal init gives all exponents 0.

- Settings: n in {64, 256, 1024}, L in {5, 20, 80}, init in {gaussian sigma2 = 0.5, 1.0, 2.0; orthogonal}.
- Measure: per-index Lyapunov exponents (1/L) * log of singular values of J; also the mean of log norm drift per layer for a random unit vector.
- Plots: (a) exponents versus alpha with the theory curve 0.5 * log(1 - alpha) overlaid; (b) log10 singular value of J versus alpha for each L; (c) log-norm of J x versus depth with 10-90 percentile bands, showing drift sigma2 and the sqrt(L / n) fluctuation.
- Report: how the empirical curves deviate from theory at small L, and as L / n grows (the regime L >= n), where they should move toward Newman's finite-n formula.

## Experiment 2: finite-width fluctuations (depth relative to width)

Claim: at critical scale, the variance of log||J x|| grows like 2 L / n, so L / n, not L, is the control parameter.

- Sweep L and n over a grid at sigma2 = 1, record Var[log ||J x||^2] over many random inits and fixed unit x.
- Plot the variance against L / n on one axis; all curves should collapse on a line of slope about 2. Fit and report the slope.
- Repeat for ReLU (He init, sigma2 = 2) to check the same sum of 1 / n_l structure (Hanin 2018 for Jacobian entries; Hanin and Rolnick 2018 for activation sizes, with constant 5 sum 1 / n_l).

## Experiment 3: residual connections and depth scaling

Claim: for x -> x + A x with A entry variance c, E||J x||^2 = (1 + c)^L ||x||^2, which explodes; with c / L scaling it converges to e^c, and the log-variance is about 4c / n, independent of L.

- Settings: n = 256, L in {10, 50, 200, 1000}, c in {0.1, 0.5, 1.0}, constant versus c / L scaling.
- Measure: mean of ||J x||^2, and variance of log ||J x||^2 over seeds; also the Lyapunov spectrum of J.
- Plots: mean ||J x||^2 versus L for both scalings with the (1 + c)^L and e^c theory curves; variance of the log versus L, flat for c / L scaling; spectrum versus alpha for c / L scaling at large L.
- Extra: replace identity-plus-Gaussian by identity-plus-orthogonal-times-small-gain and compare.

## Experiment 4: Saxe deep linear dynamics

Claim (Saxe, McClelland, Ganguli): with whitened inputs and balanced aligned init, each mode obeys tau * du/dt = N * u^(2 - 2/N) * (s - u). For N = 2 this is logistic with plateau time (tau / 2s) * log(s / u0); for N >= 3 the plateau scales like u0^(-(N-2)/N); with per-layer scale eps < 1, u0 = eps^N and the plateau grows like eps^(-(N-2)).

- Data: synthetic regression with whitened inputs (Sigma_xx = I) and a target of known singular values, for example s = (3, 2, 1) in n = 10 dimensions.
- Models: deep linear nets with N in {2, 3, 4, 6, 8}, balanced init at per-layer scale eps in {0.1, 0.3, 0.6, 1.0}; also a random Gaussian small-init variant to show how it differs from the balanced aligned case.
- Train by full-batch gradient descent with a small step, approximating gradient flow; record loss and the singular values of the end-to-end map over time.
- Plots: (a) learning curves per mode for several N and eps, with the integrated mode equation overlaid; (b) plateau time versus eps on log axes for each N with the predicted slope; (c) top Hessian eigenvalue at the solution versus N (prediction: N for s = 1) and the largest stable learning rate versus N.
- Check the conservation law (Arora, Cohen, Hazan; Du, Hu, Lee): W_{l+1}^T W_{l+1} - W_l W_l^T stays constant under gradient flow, so along GD training its Frobenius norm changes only by step-size error.

## Experiment 5: gradient norms by architecture, linear versus nonlinear

Purpose: see where the linear picture holds and where it breaks.

- Architectures (width n = 256, depth L in {10, 50, 200}): plain linear; plain ReLU with He init; plain tanh at sigma_w^2 in {0.8, 1.0, 1.5, 3.0} (ordered through chaotic); residual with constant and with 1 / L branch scaling; Pre-LN residual block (LN then linear then ReLU on the branch), and, added after the first run, the same block with a zero-mean branch (LN then linear, sigma^2 = 1); BN-style block with batch statistics (batch size 128).
- Measure at init, for a random batch and a simple scalar loss: gradient norm per layer, ratio of first-layer to last-layer gradient norm, and the Jacobian singular value spread (reuse the Lyapunov routine on the batch Jacobian for a small width).
- Plots: per-layer gradient norm versus layer index for each architecture on a log axis; first/last gradient ratio versus L.
- Checks against the document's claims:
  - linear and ReLU nets are exponentially unstable away from critical scale;
  - tanh shows the order/chaos transition near chi_1 = sigma_w^2 * E[phi'(sqrt(q*) z)^2] = 1 (compute chi_1 numerically with Gauss-Hermite quadrature and overlay the transition);
  - BN plain nets show gradient explosion at init (Yang et al.: per layer the squared gradient norm grows by (B - 2) / (B - 3) for linear nets with batch size B, and by a factor falling to pi / (pi - 1) for ReLU as B grows; compare the measured rate), and BN with skips does not (De and Smith; Yang et al. analyse only nets without skips);
  - in Pre-LN the stream norm grows roughly like layer index, so block l's relative contribution falls like 1 / sqrt(l); measure the ratio of branch norm to stream norm per layer.
    - Finding: this holds only for a zero-mean branch. With the branch above (ending in ReLU), the centred stream variance grows like l, but the positive branch means add coherently, so the squared norm grows like l^2 and the relative contribution falls like 1 / l (log-log slopes 0.99, 1.99, -1.00). With the zero-mean linear branch the claim holds as stated: squared norm slope 1.00, relative contribution slope -0.50, within 1.4% of 1 / sqrt(l) at every layer. The notes (section 4) now say so.

## Experiment 6: normalization on the linear Lyapunov spectrum

Claim: scalar normalization subtracts the common drift but leaves the differences lambda_i - lambda_j unchanged, so the normalized Jacobian has exponents lambda_i - lambda_1 <= 0 and contracts in every non-radial direction.

- Finding: that form holds only as L -> infinity. At finite L the normalized exponents are lambda_{k+1} - (1/L) log||J x||, using the drift actually realised (RMS error 0.0008 at L = 200, against 0.015 for lambda_{k+1} - lambda_1). At L < n that drift is below lambda_1, and the top normalized exponent is positive in every draw (+0.044 at L = 50, +0.012 at L = 200). The notes (section 4) now say so.

- Compare plain Gaussian linear products with x -> W x / ||W x|| (and with mean subtraction as in LayerNorm) at n = 256, L up to 200.
- Measure the Lyapunov spectrum of the normalized Jacobian and the effective rank of the representation of a batch of 64 random inputs versus depth (rank collapse).
- Then add batch normalization across the batch dimension at each layer and measure how the representation Gram matrix moves toward orthogonality (cosine similarity between samples versus depth), at two widths. Daneshmand et al. prove BN avoids rank collapse (2020) and orthogonalizes representations up to a deviation inversely proportional to width (2021), so expect a width-dependent floor rather than exact orthogonality.

## Deliverables

1. The package and scripts above, runnable with `python experiments/expNN_name.py --quick`.
2. `results/` with figures and CSVs from a full run of each experiment.
3. `README.md` with one paragraph per experiment: what was tested, the figure to look at, and whether the empirical result matched the claim. State discrepancies plainly, with the parameter regime where theory and measurement disagree.
4. `pytest` passing.

## Order of work

1. Shared utilities and tests.
2. Experiments 1 and 2 (cheapest, validate the Lyapunov code).
3. Experiments 3 and 4.
4. Experiments 6 and 5.

Do not tune hyperparameters to make plots match theory. If a result disagrees, report it and note the regime.
