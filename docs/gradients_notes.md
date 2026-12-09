# Vanishing and Exploding Gradients: What Deep Linear Networks Explain

Dec 9, 2026

Deep linear networks capture the core mechanism of vanishing and exploding gradients, and part of what residual connections and normalization do. They miss the nonlinear effects and some of what BatchNorm does.

## 1. The core mechanism

Backprop through L layers multiplies Jacobians, J = J\_L ⋯ J\_1. For a linear net J\_l = W\_l, so the question is the growth of a random matrix product. By Furstenberg–Kesten/Oseledets, (1/L) log‖Jv‖ converges to the Lyapunov exponents λ\_i. A single scalar "gradient scale" is too crude: the whole spectrum matters.

For i.i.d. Gaussian W\_l with entry variance σ²/n:

- **Drift.** The log-norm of a vector is a random walk with drift L log σ² and fluctuations of order √(L/n). The critical scale is σ² = 1 (He init is 2 for ReLU).
- **Spectrum.** For L ≪ n at criticality, the Lyapunov exponent at quantile α = i/n is ½ log(1−α) (Newman; Akemann–Burda–Kieburg). A fixed fraction α of directions of J has squared singular value about (1−α)^L, so all but an O(1/L) fraction are exponentially contracted. Gaussian init is not dynamically isometric. Orthogonal init has λ\_i = 0 exactly, which is the basis for Saxe's recommendation.
- **Finite width.** Even with the scale matched, the ratio L/n controls the log-normal spread of gradient norms. Hanin–Rolnick find the same Σ 1/n\_l structure for ReLU nets. Depth alone is not the problem; depth relative to width is.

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
- **Conservation law.** Gradient flow conserves W\_{l+1}ᵀ W\_{l+1} − W\_l W\_lᵀ (Arora–Cohen–Hu–Luo; Du–Hu–Lee). This is why the init scale never "forgets" itself.

## 3. Residual connections

In a linear residual net the Jacobian is the product of (I + A\_l) over layers. It expands into 2^L paths (Veit et al.), and the identity path guarantees the gradient never vanishes entirely. It does not prevent explosion. With A\_l zero-mean with entry variance α²/n:

- E‖Jx‖² = (1 + α²)^L ‖x‖², which explodes for constant α.
- With α² = c/L this tends to e^c, and the log-variance is about 4c/n, independent of depth.
- With 1/√L scaling the product converges, as L → ∞, to a matrix Brownian motion on GL\_n, a well-defined limit (Hanin–Nica; Li–Nica–Roy, "The future is log-Gaussian"). With 1/L scaling you get a neural ODE.

There is also a landscape result. Hardt and Ma showed that for linear residual nets, every critical point with ‖A\_l‖ < 1 is a global minimum. Plain deep linear nets have saddles but no bad local minima (Kawaguchi), so the identity removes even the saddles near the origin.

## 4. LayerNorm and BatchNorm

LayerNorm maps x to γ(x − μ)/σ. Its Jacobian is 1/σ times a projection orthogonal to x and to the all-ones vector. Two consequences:

- **Forward.** The norm is pinned, so activation explosion is impossible.
- **Backward.** Scale invariance means the gradient with respect to W is orthogonal to W and scales like 1/‖W‖. Gradient descent therefore increases ‖W‖ monotonically, which self-tunes the effective learning rate (van Laarhoven; Arora–Li–Lyu).

In the linear picture, a scalar normalization subtracts the common drift from the Lyapunov spectrum but leaves the differences λ\_i − λ\_j unchanged. For x\_{l+1} = W x\_l / ‖W x\_l‖ the direction is the same as in the unnormalized net. The normalized Jacobian has exponents λ\_i − λ\_1 ≤ 0, so it contracts in every direction except the radial one, which is projected out. Normalization fixes the scale but not the ill-conditioning.

How BN behaves in training depends on the architecture:

- **BN alone.** Yang et al. (2019, mean-field BN) show that BN in deep plain networks causes exponential gradient explosion at init, and that residual connections tame it.
- **BN with skips.** De and Smith show BN biases residual blocks toward the identity: the stream's variance grows with depth while each branch is normalized. Pre-LN transformers work the same way. Stream variance grows roughly like l, so block l's relative contribution is about 1/√l. This is an automatic version of the c/L residual scaling above, and recent work argues it makes the deepest layers nearly redundant ("curse of depth").
- **Optimization benefit.** Santurkar et al. argue BN smooths the loss landscape rather than fixing covariate shift. Daneshmand et al. show BN orthogonalizes representations across samples in random nets, which counters the rank collapse a linear net develops.

## 5. Where deep linear nets stop being enough

- **Nonlinearity.** For ReLU, J\_l = D\_l W\_l with random 0/1 gates, which is the origin of the factor 2 in He init. Pennington, Schoenholz and Ganguli show ReLU nets cannot reach dynamical isometry with Gaussian or orthogonal weights, while tanh can. For saturating nonlinearities, mean-field theory (Poole et al.; Schoenholz et al.) gives the order/chaos boundary at χ₁ = 1, with correlation length ξ \~ −1/log χ₁ setting the trainable depth. A linear net has χ₁ = σ\_w² and no chaotic phase.
- **Optimizer.** Adam is invariant to uniform gradient rescaling, so conditioning and the layer-to-layer relative scale matter more than the raw gradient norm. This is why transformers tolerate large depth-dependent gradient-norm variation.
- **Data and finite learning rate.** Saxe's results assume whitened inputs and gradient flow. Edge-of-stability effects and non-isotropic data are not captured.

```latex
\chi_1 = \sigma_w^2\,\mathbb{E}\big[\phi'(\sqrt{q^*}\,z)^2\big]
```

## Sources

References are named from memory, not looked up. Check Yang et al. before citing a specific explosion rate.

- Saxe, McClelland, Ganguli (2014), exact solutions to the nonlinear dynamics of learning in deep linear networks
- Arora, Cohen, Hu, Luo (2019); Du, Hu, Lee (2018), balancedness and implicit acceleration
- Hardt, Ma (2017), identity matters in deep learning; Kawaguchi (2016), deep learning without poor local minima
- Veit, Wilber, Belongie (2016), residual networks behave like ensembles of shallow networks
- Hanin, Rolnick (2018), how to start training; Hanin, Nica (2020), products of many large random matrices
- Li, Nica, Roy (2021), the future is log-Gaussian: ResNets in the infinite depth-and-width limit
- Pennington, Schoenholz, Ganguli (2017, 2018), dynamical isometry and resurrecting the sigmoid
- Poole et al. (2016); Schoenholz et al. (2017), mean-field theory of deep networks
- Yang et al. (2019), a mean field theory of batch normalization; De, Smith (2020), BN biases residual blocks toward identity
- Santurkar et al. (2018); Daneshmand et al. (2021); Arora, Li, Lyu (2019); van Laarhoven (2017), normalization and optimization
