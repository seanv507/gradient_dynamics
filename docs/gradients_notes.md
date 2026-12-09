# Vanishing and Exploding Gradients: What Deep Linear Networks Explain

Dec 9, 2026

Deep linear networks capture the core mechanism of vanishing and exploding gradients, and part of what residual connections and normalization do. They miss the nonlinear effects and some of what BatchNorm does.

## 1. The core mechanism

Backprop through L layers multiplies Jacobians, J = J\_L ⋯ J\_1. For a linear net J\_l = W\_l, so the question is the growth of a random matrix product. By Furstenberg–Kesten/Oseledets, (1/L) log‖Jv‖ converges to the Lyapunov exponents λ\_i. A single scalar "gradient scale" is too crude: the whole spectrum matters.

For i.i.d. Gaussian W\_l with entry variance σ²/n:

- **Drift.** The log-norm of a vector is a random walk with drift L log σ² and fluctuations of order √(L/n). The critical scale is σ² = 1 (He init is 2 for ReLU).
- **Spectrum.** At criticality and large n, the Lyapunov exponent at quantile α = i/n is ½ log(1−α). This is the large-n limit of Newman's exact finite-n exponents, the "triangle law" of Isopi and Newman. For a finite product it describes (1/L) log s\_i(J) once L is large; at small L the shape is visibly different. When L ≳ n, Newman's exact finite-n exponents apply instead, and Akemann–Burda–Kieburg show each exponent is then approximately Gaussian. A fixed fraction α of directions of J has squared singular value about (1−α)^L, so all but an O(1/L) fraction are exponentially contracted. Gaussian init is not dynamically isometric. Orthogonal init has λ\_i = 0 exactly, which is the basis for Saxe's recommendation.
- **Finite width.** Even with the scale matched, the ratio L/n controls the log-normal spread of gradient norms. For ReLU nets, Hanin shows the variance of the squared Jacobian entries is exponential in Σ 1/n\_l, and Hanin–Rolnick show the same sum controls the spread of activation sizes. Depth alone is not the problem; depth relative to width is.

```latex
\mathbb{E}\,\log\frac{\|Wx\|^2}{\|x\|^2} = \log\sigma^2 - \frac1n + O(n^{-2}), \qquad \mathrm{Var}\,\log\frac{\|Wx\|^2}{\|x\|^2} \approx \frac2n
```

```latex
\lambda(\alpha) = \tfrac12 \log(1-\alpha), \qquad s_\alpha^2(J) \approx (1-\alpha)^L
```

## 2. Saxe et al. dynamics

With whitened inputs and input-output correlation Σ^{yx} = U S Vᵀ, balanced aligned initialization decouples the modes. Each mode strength u is the product of its per-layer strengths across N layers, and obeys

```latex
\tau\,\dot u = N\,u^{2-2/N}\,(s-u)
```

- **N = 2.** The equation is logistic, so the plateau time is about (τ / 2s) log(s/u₀).
- **N ≥ 3.** The origin is a degenerate saddle of order N, and the escape time scales like u₀^{−(N−2)/N}, polynomial in 1/u₀. With per-layer init scale ε < 1, u₀ = ε^N and the plateau grows like ε^{−(N−2)}, exponentially in depth. This is the vanishing gradient in exact form.
- **Scale O(1) per layer.** There is no plateau, and the prefactor N even speeds learning up. This is Saxe's depth-independent learning-time regime.
- **Explosion.** It shows up in the Hessian at the optimum. For s = 1 the top Hessian eigenvalue is N, so the stable learning rate scales like 1/N.
- **Conservation law.** Gradient flow conserves W\_{l+1}ᵀ W\_{l+1} − W\_l W\_lᵀ (Arora–Cohen–Hazan; Du–Hu–Lee). This is why the init scale never "forgets" itself.

## 3. Residual connections

In a linear residual net the Jacobian is the product of (I + A\_l) over layers. It expands into 2^L paths (Veit et al.), and the identity path guarantees the gradient never vanishes entirely. It does not prevent explosion. With A\_l zero-mean with entry variance α²/n:

- E‖Jx‖² = (1 + α²)^L ‖x‖², which explodes for constant α.
- With α² = c/L this tends to e^c, and the log-variance is about 4c/n, independent of depth.
- With 1/√L scaling the depth limit is a stochastic differential equation driven by a matrix Brownian motion, a well-defined limit (Marion et al.). For i.i.d. initialization, 1/√L is the only scaling that neither blows up nor collapses to the identity. When depth and width grow together, norms are log-Gaussian with parameters set by L/n: Hanin–Nica for plain ReLU nets, Li–Nica–Roy ("The future is log-Gaussian") for ReLU ResNets. With 1/L scaling you get a neural ODE.

There is also a landscape result. Hardt and Ma showed that for linear residual nets, every critical point with max\_l ‖A\_l‖ ≤ τ, for any fixed τ < 1, is a global minimum. They also show a global minimum exists with ‖A\_l‖ = O(1/L). Plain deep linear nets have saddles but no bad local minima (Kawaguchi), so the identity removes even the saddles near the origin.

## 4. LayerNorm and BatchNorm

LayerNorm maps x to γ(x − μ)/σ. Its Jacobian is 1/σ times a projection orthogonal to x and to the all-ones vector. Two consequences:

- **Forward.** The norm is pinned, so activation explosion is impossible.
- **Backward.** Scale invariance means the gradient with respect to W is orthogonal to W and scales like 1/‖W‖. Gradient descent therefore increases ‖W‖ monotonically, which self-tunes the effective learning rate (van Laarhoven; Arora–Li–Lyu).

In the linear picture, a scalar normalization subtracts a common drift from the Lyapunov spectrum but leaves the differences λ\_i − λ\_j unchanged. For x\_{l+1} = W x\_l / ‖W x\_l‖ the direction is the same as in the unnormalized net. The Jacobian of the whole map is (I − ŷŷᵀ) J / ‖Jx‖, with ŷ the output direction: the radial direction is projected out, and the rest is shifted by the realised drift (1/L) log‖Jx‖. By interlacing, the k-th normalized exponent lies between λ\_{k+1} and λ\_k, minus that drift; in practice it sits at the lower end, λ\_{k+1} − (1/L) log‖Jx‖.

- **L → ∞.** The input aligns with the top Oseledets direction, the drift tends to λ\_1, and the exponents become λ\_{k+1} − λ\_1 ≤ 0: contraction in every non-radial direction.
- **Finite L, especially L < n.** The input has not aligned yet, its drift is below λ\_1, and the top normalized exponent is positive. Numerically (n = 256, exp 6) it is +0.044 at L = 50 and +0.012 at L = 200, in every draw. Using the realised drift predicts the spectrum to RMS 0.0008 at L = 200, against 0.015 for λ\_{k+1} − λ\_1.

LayerNorm behaves the same way relative to the mean-centred product. Either way, normalization fixes the scale but not the ill-conditioning.

How BN behaves in training depends on the architecture:

- **BN alone.** Yang et al. (2019, mean-field BN) show that BN in deep plain networks causes exponential gradient explosion at init. No choice of weight variance or nonlinearity removes it. Per layer, the squared gradient norm grows by (B−2)/(B−3) for a linear network with batch size B, the smallest rate possible, and by a factor that falls to π/(π−1) ≈ 1.47 for ReLU as B → ∞. They analyse only networks without skip connections. That skips tame the explosion is the next point.
- **BN with skips.** De and Smith show BN biases residual blocks toward the identity. Each normalized branch adds variance about 1, so the stream's variance grows like l, and block l carries a fraction about 1/(l+1) of the variance at its output: a relative size of about 1/√l. Pre-LN transformers work the same way when the branch output has zero mean (exp 5, Pre-LN block x + W·LN(x): log-log slopes against l of 1.00 for the squared stream norm and −0.50 for the relative contribution, within 1.4% of 1/√l at every layer).
  - **Branch mean matters.** If the branch ends in a ReLU (LN → linear → ReLU), each block also adds a positive mean along the all-ones direction, and the means add coherently. The centred variance still grows like l, but the squared stream norm grows like l², so the relative contribution falls like 1/l, not 1/√l (exp 5, log-log slopes against l: centred variance 0.99, squared norm 1.99, relative contribution −1.00).
  - **Relation to c/L.** This is a cousin of the residual scaling above, not the same thing. With per-block α\_l² = 1/l, E‖Jx‖² = ∏(1 + 1/l) = L + 1 grows linearly in depth, rather than staying bounded (c/L) or growing exponentially (constant α). With 1/l² (the ReLU-branch case) the product converges.
  - Recent work argues this makes the deepest layers nearly redundant ("curse of depth", Sun et al.).
- **Optimization benefit.** Santurkar et al. argue BN smooths the loss landscape rather than fixing covariate shift. Daneshmand et al. show BN avoids the rank collapse a linear net develops (2020). They also show it orthogonalizes representations across samples in random nets, up to a deviation inversely proportional to width (2021).

## 5. Where deep linear nets stop being enough

- **Nonlinearity.** For ReLU, J\_l = D\_l W\_l with random 0/1 gates, which is the origin of the factor 2 in He init. Pennington, Schoenholz and Ganguli show ReLU nets cannot reach dynamical isometry with Gaussian or orthogonal weights, while tanh can. For saturating nonlinearities, mean-field theory (Poole et al.; Schoenholz et al.) gives the order/chaos boundary at χ₁ = 1, with correlation length ξ \~ −1/log χ₁ setting the trainable depth. A linear net has χ₁ = σ\_w² and no chaotic phase.
- **Optimizer.** Adam is invariant to uniform gradient rescaling, so conditioning and the layer-to-layer relative scale matter more than the raw gradient norm. This is why transformers tolerate large depth-dependent gradient-norm variation.
- **Data and finite learning rate.** Saxe's results assume whitened inputs and gradient flow. Edge-of-stability effects and non-isotropic data are not captured.

```latex
\chi_1 = \sigma_w^2\,\mathbb{E}\big[\phi'(\sqrt{q^*}\,z)^2\big]
```

## Sources

References checked against the papers on 9 Dec 2026, except Saxe et al. and Furstenberg–Kesten/Oseledets, which were not looked up.

- Furstenberg, Kesten (1960); Oseledets (1968), limit theorems for products of random matrices
- Newman (1986), the distribution of Lyapunov exponents: exact results for random matrices (Comm. Math. Phys. 103)
- Isopi, Newman (1992), the triangle law for Lyapunov exponents of large random matrices (Comm. Math. Phys. 143)
- Akemann, Burda, Kieburg (2014), universal distribution of Lyapunov exponents for products of Ginibre matrices (J. Phys. A)
- Saxe, McClelland, Ganguli (2014), exact solutions to the nonlinear dynamics of learning in deep linear neural networks
- Arora, Cohen, Hazan (2018), on the optimization of deep networks: implicit acceleration by overparameterization (ICML)
- Du, Hu, Lee (2018), algorithmic regularization in learning deep homogeneous models: layers are automatically balanced (NeurIPS)
- Hardt, Ma (2017), identity matters in deep learning (ICLR); Kawaguchi (2016), deep learning without poor local minima (NeurIPS)
- Veit, Wilber, Belongie (2016), residual networks behave like ensembles of relatively shallow networks (NeurIPS)
- Hanin (2018), which neural net architectures give rise to exploding and vanishing gradients? (NeurIPS)
- Hanin, Rolnick (2018), how to start training: the effect of initialization and architecture (NeurIPS)
- Hanin, Nica (2020), products of many large random matrices and gradients in deep neural networks (Comm. Math. Phys.)
- Li, Nica, Roy (2021), the future is log-Gaussian: ResNets and their infinite-depth-and-width limit at initialization (NeurIPS)
- Marion, Fermanian, Biau, Vert (2022; JMLR 2025), scaling ResNets in the large-depth regime
- Pennington, Schoenholz, Ganguli (2017), resurrecting the sigmoid in deep learning through dynamical isometry (NeurIPS); (2018), the emergence of spectral universality in deep networks (AISTATS)
- Poole et al. (2016), exponential expressivity in deep neural networks through transient chaos; Schoenholz et al. (2017), deep information propagation
- Yang, Pennington, Rao, Sohl-Dickstein, Schoenholz (2019), a mean field theory of batch normalization (ICLR)
- De, Smith (2020), batch normalization biases residual blocks towards the identity function in deep networks (NeurIPS)
- Sun et al. (2025), the curse of depth in large language models (NeurIPS)
- Santurkar, Tsipras, Ilyas, Madry (2018), how does batch normalization help optimization? (NeurIPS)
- Daneshmand, Kohler, Bach, Hofmann, Lucchi (2020), batch normalization provably avoids rank collapse for randomly initialised deep networks (NeurIPS)
- Daneshmand, Joudaki, Bach (2021), batch normalization orthogonalizes representations in deep random networks (NeurIPS)
- Arora, Li, Lyu (2019), theoretical analysis of auto rate-tuning by batch normalization (ICLR); van Laarhoven (2017), L2 regularization versus batch and weight normalization
