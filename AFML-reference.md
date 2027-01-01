# AFML Reference (grounded)

Distilled reference for the AFML methodology this repo implements, from *Advances in
Financial Machine Learning*, Marcos López de Prado (Wiley, 2018), plus the supporting papers
in the project knowledge base.

**How to use this file.** This is a working summary to orient you to the methods and to which
repo file implements each. It is NOT the source of truth. For any exact formula, parameter
convention, or edge case you are about to depend on, verify against the book chapter named
here and against the actual code in the repo. Where this file and the code disagree, the code
is what runs; investigate the gap rather than assuming the file is right. Do not invent
parameter values or formula details from this summary.

Chapter numbers below refer to AFML. The repo-file mapping reflects the layout in HANDOFF.md;
confirm the file still exists and does what this says before relying on it.

---

## 1. Bars and event sampling (AFML Ch. 2)

**Bar types.** Time bars sample at fixed clock intervals and have poor statistical properties
(non-normal returns, serial correlation, heteroscedasticity). AFML prefers bars sampled on
activity: tick, volume, and dollar bars, which recover better statistical properties. Dollar
bars are the most stable of these. Beyond those, *imbalance bars* (tick, volume, or dollar
imbalance bars) sample a new bar when the cumulative signed flow crosses a threshold, so they
sample more densely when order flow is one-sided (informative) and less when it is balanced.

This is the justification for the product's intraday choice: **dollar-imbalance bars**, which
close when cumulative signed dollar flow crosses a threshold. Repo: `loaders/intraday.py`
builds these from Binance aggTrades with tick-rule signing.

**CUSUM filter (event sampling).** The CUSUM filter is a quality-control method that flags a
shift in the mean of a series away from a target. It accumulates a running sum and fires an
event when the sum exceeds a threshold h, then resets. A symmetric CUSUM tracks both up-runs
and down-runs. The practical advantage over band-style signals (for example Bollinger bands)
is that it does not fire repeatedly while a series hovers near a level; it requires a full run
of size h. Events are where the model is asked to predict, rather than every bar. Repo:
`labeling.py` (CUSUM event sampling).

---

## 2. Labeling: the triple-barrier method (AFML Ch. 3)

Each event is labeled by which of three barriers price touches first:
- **Upper horizontal barrier** (profit-take): label +1.
- **Lower horizontal barrier** (stop-loss): label -1.
- **Vertical barrier** (a maximum holding period in bars): label is the sign of the return at
  expiry, or 0. AFML's author prefers the sign of the return; using 0 is a documented
  alternative to explore. This repo's daily path uses a three-class scheme and drops the rare
  class; verify the exact convention in `labeling.py`.

The horizontal barriers are **dynamic**, scaled by an estimate of local volatility, not fixed
percentages. The width multipliers are the `pt_sl` pair: `ptSl[0]` multiplies the volatility
target to set the upper barrier, `ptSl[1]` the lower. A 0 disables that barrier. The method is
path-dependent: to label one event you must look at the whole price path over its horizon.

Volatility target: AFML estimates it as an exponentially weighted moving standard deviation of
returns with a span (the daily-path default span is 50; on the intraday path span is in BARS,
not days, see HANDOFF). Repo: `labeling.py` (triple-barrier and the volatility estimate).

**min_return / dropping rare labels (AFML Ch. 3.9).** Events whose realized move is below a
minimum threshold, and classes that are too rare, are dropped so the model is not trained on
noise or near-degenerate classes. On intraday bars the daily `min_return` of 0.02 is far too
large (BTC rarely moves 2% in ~29 minutes), which is why the intraday config lowers it to
0.005 and flags it for sweeping. Repo: `labeling.py` (drop-rare logic).

**Diagnostic when tuning barriers:** a healthy setup has most labels driven by the horizontal
(TP/SL) barriers, not the vertical (time) barrier. Too many vertical-barrier touches means the
horizon is too short for the barrier widths, or the widths too wide; adjust `num_days`/`pt_sl`.

---

## 3. Meta-labeling (AFML Ch. 3.6) — NOT yet in this repo, know it for later

A two-model structure. A **primary model** decides the side (long/short), achieving high
recall. A **secondary model** then decides only the *size* of the bet, including zero (trade
or pass), which corrects the primary's low precision by filtering false positives. It raises
F1 by cutting false positives on the positives the primary already found. Benefits AFML cites:
it can sit on top of a white-box primary, it limits overfitting because the ML layer decides
size not side, and it lets sizing be developed as its own problem.

This repo's current KAN path predicts direction directly; it is not a meta-labeling setup. Keep
meta-labeling in mind as a later structural option (it fits the "direction plus size" product
shape), but do not describe the current pipeline as meta-labeling.

---

## 4. Sample weights (AFML Ch. 4)

Financial labels are **not IID**: triple-barrier labels overlap in time because one event's
horizon covers returns that other events' horizons also cover. AFML's blood-sample analogy:
each tube is contaminated with blood from neighboring tubes. Three corrections, all in
`sample_weights.py`:

- **Concurrency and uniqueness.** Count how many labels are concurrent at each return, then
  give each label an average uniqueness over its lifespan (the reciprocal of the average
  concurrency). Overlapping labels are down-weighted.
- **Return attribution.** Weight each label by the absolute return attributable uniquely to
  it, so large-move events count more than negligible ones. Weights are scaled to sum to the
  number of samples (sklearn-style default weight of 1).
- **Time decay.** Older observations can be decayed relative to newer ones, governed by a
  parameter c. The repo sets an oldest-weight factor (daily default 0.4) and caps weights at a
  high quantile (0.99) to stop any single label dominating. Verify these in the config and
  `sample_weights.py`.

AFML advises dropping the neutral (0) class rather than weighting it, since low-confidence
+1/-1 can imply neutrality; note the repo's own handling may differ, check the code.

---

## 5. Fractional differentiation (FFD) (AFML Ch. 5)

The stationarity-versus-memory dilemma: integer differencing (plain returns) makes a series
stationary but erases almost all memory. Fractional differentiation applies a real-valued
differencing order d, keeping as much memory as possible while reaching stationarity.

AFML's **fixed-width window** FFD (FFD, Ch. 5.5.2/5.6) drops spline weights once their modulus
falls below a tolerance, so the same weight vector is applied across all points, avoiding the
negative drift of an expanding window. The optimal d* is the smallest d for which the series
passes an Augmented Dickey-Fuller stationarity test. For a unit-root series d* < 1; the
interesting case is 0 < d* << 1 ("mildly non-stationary"), where full integer differencing
would remove too much memory.

**Repo-critical gotcha:** FFD is implemented as an explicit dot-product loop, NOT via
`np.convolve`. They are not byte-identical, and swapping to convolve shifted a feature across
the MDA selection boundary and broke 11 smoke tests (the B4 lesson in HANDOFF). Never change
how the FFD sum is computed. Repo: FFD in `features.py`/`preprocessing.py`; `ffd_columns` must
stay `["atr"]`.

---

## 6. Cross-validation: purging, embargo, CPCV (AFML Ch. 7 and Ch. 12)

**Why k-fold fails in finance (Ch. 7).** Overlapping labels leak information between train and
test folds, inflating performance. Two fixes:
- **Purging:** remove training labels whose time span overlaps the test set's labels.
- **Embargo:** additionally drop training observations for a short window *after* each test
  set (a small fraction, AFML suggests around 0.01 of T often suffices; this repo uses 1%).

**CPCV (Ch. 12.4), the backbone of this project.** Combinatorial Purged Cross-Validation
partitions the data into N groups (no shuffling), then forms all train/test splits that put k
groups in the test set. This yields many backtest *paths* rather than one. For k = 2 the number
of paths is N - 1. Rule of thumb: to target phi paths, set N = phi + 1. Each path yields a
Sharpe ratio, so CPCV produces a *distribution* of Sharpe ratios instead of a single fragile
estimate, which is how it fights backtest overfitting. Purging and embargo are applied inside
every split.

Run E config (from HANDOFF): N = 8 groups, k = 2, 28 splits, 7 paths, 1% embargo. Repo:
`cpcv/cv.py` (purged/embargoed splits) and `cpcv/path_explorer.py` (path assembly).

---

## 7. Feature importance (AFML Ch. 8)

- **MDI** (mean decrease impurity): fast, in-sample, tree-only. Importances sum to 1. Diluted
  by substitution effects among correlated features.
- **MDA** (mean decrease accuracy / permutation importance): out-of-sample, any classifier.
  Permute one feature column at a time and measure the drop in OOS score. The CV used inside
  MDA must be purged and embargoed. MDA can rank all features as unimportant (it is OOS), and
  with two identical features it can mark both as irrelevant (substitution). This repo selects
  features by MDA; the score is F1-based, and the selection top-fraction is 0.20 (TOP_K_FRAC).
  Repo: `preprocessing.py` (`_compute_mda_single_model`, permutes in place since the B1 fix).
- **SFI** (single feature importance): each feature scored alone OOS, no substitution effects,
  but misses joint effects. A complement to MDI/MDA.

MDA selection is sensitive at the boundary: this is exactly why the FFD byte-parity matters (a
tiny numerical shift can flip which feature is selected, changing every downstream result).

---

## 8. Bet sizing (AFML Ch. 10) — for the product's size output, mostly later

Translate the model's predicted probability into a position size. AFML derives size from the
probability via a test statistic passed through the normal CDF, giving a size in [-1, 1]; for
multi-class it uses one-versus-rest. It then **averages active (concurrent) bets** to avoid
excessive turnover, and **discretizes** the size (step d) to prevent overtrading jitter. The
product's S-curve sizing (0 to 0.75 of capital, small confidences snapping to zero) is this
idea. The same chapter sketches dynamic sizing and limit prices as market price and forecast
diverge, which is relevant when execution is built (M3/M6). Repo: sizing lives in the
evaluation/decision path; confirm where before relying on it.

---

## 9. Backtest statistics: PSR, DSR, PBO (AFML Ch. 11 and Ch. 14)

- **Sharpe ratio** annualizes by sqrt(periods per year) assuming IID returns.
- **PSR** (probabilistic Sharpe ratio): corrects the Sharpe for track-record length and for
  non-normal returns (skew, kurtosis). Should exceed 0.95 at the 5% level.
- **DSR** (deflated Sharpe ratio): corrects additionally for **multiple testing / selection
  bias**. The benchmark Sharpe SR* it must beat grows with the number of independent trials N
  and with the variance of the trial Sharpes. The core insight: even on a true-zero-edge
  martingale, the maximum Sharpe across many trials is positive, so a raw Sharpe from a search
  is inflated. "Every backtest result must be reported with all the trials involved."
- **PBO** (probability of backtest overfitting, Ch. 11): via combinatorially symmetric
  cross-validation, estimate the probability that the in-sample-best configuration
  underperforms out-of-sample (its OOS rank falls below median). Higher PBO means more
  overfitting.

These are the metrics the intraday result must be judged on, not raw accuracy. Run E reference
(HANDOFF): KAN Sharpe 0.5588, DSR 0.2470; PBO 0.657. Repo: `post_cpcv/evaluation.py`.

---

## 10. The governing discipline

AFML's framing, which this project takes seriously: "Backtesting is not a research tool.
Feature importance is." Do not iterate on the backtest to find a good number; that manufactures
overfitting. Develop features and models on the CPCV distribution and the deflated statistics,
and treat a single good Sharpe with suspicion until DSR and PBO support it. The product's honest
edge historically was drawdown control, not beating buy-and-hold on return (HANDOFF section 1).
