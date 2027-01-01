# KAN Reference (grounded)

Distilled reference for Kolmogorov-Arnold Networks, grounded in the project knowledge base:
the original KAN paper (Liu et al., *KAN: Kolmogorov-Arnold Networks*, ICLR 2025,
arXiv:2404.19756), *A Practitioner's Guide to Kolmogorov-Arnold Networks* (Noorizadegan et
al., 2026), and the KAN time-series review. KAN 2.0 specifics are flagged separately, see the
note in section 4.

**How to use this file.** Working summary to orient you to the architecture and to how this
repo uses it. NOT the source of truth. Verify any exact formula or hyperparameter against the
named paper and against the repo's model code before depending on it. Do not invent
architectural details from this summary.

---

## 1. The core idea

KANs are motivated by the Kolmogorov-Arnold representation theorem: any multivariate continuous
function can be written as a finite composition of univariate functions and addition,
f(x) = sum over q of Phi_q( sum over p of phi_{q,p}(x_p) ).

The architectural contrast with MLPs (from the paper, paraphrased): MLPs put **fixed**
activation functions on **nodes** and learnable **linear weights** on edges. KANs put
**learnable activation functions on edges** and do **plain summation on nodes**, with no linear
weight matrices at all. Every "weight" is a learnable univariate function.

Why it matters for this project: the learnable edge functions are what make a trained KAN
**interpretable**, you can extract a closed-form symbolic formula from it (section 5), which is
the thesis's symbolic-extraction step.

---

## 2. The edge activation function

Each edge function is a residual sum of a basis term and a spline term (paper Eq. 2.10):

    phi(x) = w_b * b(x) + w_s * spline(x)

- Basis term b(x) = silu(x) = x / (1 + e^-x). This is a smooth residual that aids gradients.
- spline(x) = sum_i c_i * B_i(x), a linear combination of B-spline basis functions with
  trainable coefficients c_i.
- w_b, w_s scale the two terms (technically redundant with the functions, kept to control
  magnitude).

Initialization (paper): w_s = 1, spline starts near zero (coefficients c_i drawn from a small
Gaussian, sigma ~ 0.1), w_b via Xavier. The VIX-KAN paper in the project uses a slightly
different grouping, phi(x) = w*(b(x) + spline(x)); treat the exact factoring as
implementation-specific and check the repo's model code.

Parameter count scales roughly as O(N^2 * L * (G + k)) for width N, depth L, grid intervals G,
spline order k.

---

## 3. The spline grid and grid extension

The spline for each edge is defined on a **knot grid**. With G intervals and spline order k
there are G + k B-spline basis functions, each nonzero only on a local span (locality is what
lets splines be refined and extracted cleanly).

**Grid extension** (paper Eq. 2.16): you can move from a coarse grid (G1 intervals) to a finer
one (G2) and initialize the finer coefficients by least-squares-fitting the fine spline to the
coarse one, so refinement does not throw away what was learned. Training often proceeds by
starting coarse and refining, which produces staircase-shaped loss curves.

**Grid update on the fly** (paper): because activations can drift outside the fixed spline
domain during training, the grid is periodically updated to the current activation range.

Practical notes from the paper and Practitioner's Guide:
- Grid size G too small (for example G = 2) leaves individual splines underexpressive, forcing
  the network into redundant pathways that destroy interpretability.
- "Small KANs generalize better": the minimal architecture that can represent the target tends
  to give the best test loss. Favor narrow, shallow KANs, which is what the thesis did (small
  hidden widths, heavy pruning).

---

## 4. Original KAN vs KAN 2.0

**Grounded in the Practitioner's Guide** (which is in your project): both the original KAN and
KAN 2 use uniformly spaced cubic B-splines (k = 3) with the smooth residual term, and apply a
global tanh after each hidden layer (not the output) to keep activations in the spline domain.
The Guide states KAN 2 adds **post-training grid refinement**, increasing knot resolution
without reinitializing parameters.

**From general knowledge, NOT grounded in a project PDF (verify against the actual KAN 2.0
paper before relying on these):** KAN 2.0 (Liu et al., 2024, "KAN 2.0: Kolmogorov-Arnold
Networks Meet Science") is reported to add multiplication nodes (MultKAN) so the network can
represent products directly, a compiler from symbolic formulas into KANs ("kanpiler"), and
tooling to bring scientific domain knowledge in and out of the network. There is no KAN 2.0 PDF
in the project, so these specifics are unconfirmed here. **To ground this section, add the KAN
2.0 paper to the project and re-derive it from the source.** Until then, do not present these
KAN 2.0 features as verified.

---

## 5. Interpretability: sparsification, pruning, symbolic extraction

This is the pipeline behind the thesis's symbolic formula, and it runs after training (paper
section 2.5; also in the VIX-KAN paper):

1. **Train with sparsification regularization.** L1 on the activation functions plus an
   **entropy** penalty across the layer. The Guide notes entropy regularization is critical; L1
   alone fails to remove redundant splines. Objective: prediction loss + lambda*(mu1*L1 +
   mu2*entropy).
2. **Prune** nodes/edges whose activation L1 norms fall below a threshold, using incoming and
   outgoing importance scores.
3. **Symbolic snapping.** For each surviving edge, grid-search a candidate library (x, x^2,
   sin, exp, log, ...) and pick the best fit by R^2.
4. **Fit affine parameters** y ~ c*f(a*x + b) + d for each snapped function, to machine
   precision.
5. **Emit the closed-form formula** (via SymPy).

Repo: `post_cpcv/symbolic_extraction.py`. Thesis result (HANDOFF): split 27 surviving features
were eth_btc_ratio, log_returns_lag6, natgas_ret_30. Note the product stores symbolic functions
as strings, no pickles (the M1a artifact schema).

---

## 6. KAN variants (context, from the Practitioner's Guide and the review)

The edge-function family is a design axis. Beyond cubic B-splines (localized, grid-extendable,
best for symbolic extraction, but slower): Chebyshev/Jacobi/Legendre polynomials (fast, global
support, Runge's phenomenon at edges), RBF (FastKAN, memory-efficient), Fourier/Wavelet
(Wav-KAN, for oscillatory/periodic data), ReLU-KAN (fast on standard hardware). For time series
there are recurrent variants (TKAN) and others. This repo uses spline-based KANs because
symbolic extractability is a project goal; do not swap the basis without a reason, it changes
the interpretability story.

---

## 7. Claims to state carefully

The KAN paper's scaling-law and "beats the curse of dimensionality" claims are shown on
small-scale science and function-fitting tasks, not on noisy financial data. The thesis itself
is the evidence for how KANs behave on this BTC problem, and there the KAN's edge was modest
(Sharpe 0.56, below buy-and-hold) with its real strength in drawdown control. When writing or
reasoning about expected performance, ground it in the thesis results (HANDOFF section 6), not
in the KAN paper's headline accuracy claims, which come from a different domain.
