# HANDOFF — BTC_KAN_AFML_TRADER_PRODUCT

You are an AI coding agent continuing this project. Read this file and `docs/ROADMAP.md`
before doing anything. This file orients you; the roadmap is the detailed plan and decision log.
Where the two overlap, the roadmap is authoritative on milestone detail; this file is
authoritative on "how to work here" and the gotchas.

Owner communication preferences: be direct and technical, do not pad. Use commas, not dashes,
in prose. Never invent facts, numbers, or file contents. If you do not know something, say so
and check the source rather than guessing.

---

## 1. What this project is

A BTC price-direction trading product that extends a defended MSc thesis ("BTC Direction
Prediction Using Kolmogorov-Arnold Networks Within the AFML Framework", ISEG/ULisboa, grade
19/20). The thesis pipeline is the research core; the product wraps it into something that can
eventually paper-trade and then live-trade small capital.

**What the product outputs, per event (bar):**
1. A calibrated probability P(up).
2. A direction (long/short) via argmax.
3. A position size via an S-curve on confidence (0 to 0.75 of capital; small confidences snap to zero = no trade).
4. (To be exposed) TP/SL/time-exit price levels computed from the triple-barrier logic at the
   entry bar: TP = entry * (1 + pt * volatility), SL = entry * (1 - sl * volatility), time
   barrier at the vertical horizon. The barrier logic already exists in `labeling.py`; it is
   used at training time and needs exposing at prediction time (M3 work).
5. (M6, far off) actual order execution on the exchange with those levels, behind safety rails.

**Honest framing, do not lose this:** this is a statistical-edge system, not an oracle.
Thesis KAN Sharpe was ~0.56; directional accuracy hovered ~50 to 56%. Buy-and-hold beat every
model on raw Sharpe (2.27) over the backtest period. The strategy's real historical edge is
drawdown control (KAN max drawdown -0.25 vs buy-and-hold -0.9998), not beating buy-and-hold on
return. The expected live pattern is low win-rate with asymmetric payoffs: many small
stop-loss-driven losses, occasional large TP-driven wins. Build and evaluate accordingly:
the success metric is net-of-cost risk-adjusted return, never raw accuracy.

---

## 2. Repo, environment, how to run

- **Repo (private)**: github.com/pterletskiy/BTC_KAN_AFML_TRADER_PRODUCT
- **Machine**: shared Windows PC, PowerShell. A colleague shares the machine; leave their files
  and their GitHub identity intact.
- **Python**: 3.12.10, venv at `.venv` in the repo root.
- **Install**: `pip install -r requirements.txt` (pins include four phantom-version fixes and
  pyarrow, pyyaml, pydantic==2.13.5, ccxt). If ccxt is missing, `pip install ccxt`.

### Running the test suite

    # Fast tests (25): plain pytest is fine
    .\.venv\Scripts\python -m pytest tests/test_artifact_roundtrip.py tests/test_calibrator_nan.py tests/test_pipeline_validation.py

    # Smoke / reproducibility test (27): MUST use the launcher, NOT bare pytest
    .\tests\run_smoke.ps1

52 tests total. The smoke test guards byte-level reproducibility of the thesis Run E results.

---

## 3. Non-negotiable gotchas (these are expensive to rediscover)

1. **Always run the smoke test via `.\tests\run_smoke.ps1`.** Bare `pytest` gives ~89s and
   drifting values because PyTorch on CPU is not bit-exact without single-threaded BLAS. The
   launcher plus `tests/conftest.py` set the deterministic environment. Bare pytest failing is
   NOT a code regression, it is the wrong launcher.

2. **`ffd_columns` MUST equal `["atr"]`** everywhere (config and the smoke fixture). The
   notebook used `ffd_columns=['atr']`. Any mismatch diverges every downstream model value and
   breaks all smoke tests.

3. **`np.convolve` is NOT byte-identical to the manual FFD dot-product loop.** An attempted
   optimization (B4) flipped a selected feature on split 27 near the MDA boundary and broke 11
   smoke tests. The FFD loop is kept deliberately. Never replace float-summation order in
   FFD/feature code for "speed" without re-running the smoke test; byte-parity work must change
   what is allocated, never how numbers are summed.

4. **Smoke tolerances**: 1e-8 for sklearn models, 5e-2 for PyTorch (KAN/LSTM). Do not tighten.

5. **Deliberate research changes** that change the numbers require rebaselining the golden
   values (`.\tests\rebaseline_golden.ps1`) and committing the new `golden_values.json` with an
   explanation. Do not rebaseline to "make the test pass" after an accidental change; find the
   cause first.

---

## 4. Current state (as of 2027-01): milestones

- **M0 baseline lock-in**: DONE. Daily pipeline reproduces thesis Run E; smoke test green.
- **M1a infrastructure**: DONE. Config loader, loaders/ router, pydantic artifact schemas
  (no pickles, SymPy as strings), fee split (TRANSACTION_COST = MAKER 0.0002 + TAKER 0.0005 +
  SLIPPAGE_FRAC 0.0003 = 0.001).
- **M1a hardening**: DONE. B1 (in-place MDA permutation), A2 (calibrator raises on NaN logits),
  A5 (pipeline input validation). B4 dropped (see gotcha 3). B2 (DeLong vectorization) deferred,
  not smoke-verifiable.
- **M1b intraday dollar-imbalance bars**: IN PROGRESS. This is the active work. See section 5.

---

## 5. M1b: what is built, what is next

**Goal**: produce AFML dollar-imbalance bars from real Binance tick data and run the existing
(bar-agnostic) CPCV pipeline on them.

### Design decisions already locked (do not relitigate without reason)

- Data venue: Binance (deepest liquidity). Execution venue decoupled, decided at M6 (Kraken candidate for EU/MiCA).
- Bar type: dollar-IMBALANCE bars (close when cumulative signed dollar flow crosses a threshold).
  They sample at direction-revealing moments, which suits a direction-prediction task. Fallback
  if calibration proves finicky: plain dollar bars (drop the sign).
- Tick source: aggTrades via CCXT pagination (preserves buyer/maker flag for true tick-rule
  signing; plain fetch_trades only returns the last ~1000 trades).
- MVP window: 4 weeks ending 2026-09-21, fixed fixture (a rolling window is an M3 live-loop concern).
- External features EXCLUDED for the MVP: daily macro (VIX, gold, S&P, DXY, yields) has no honest
  intraday value for a 24/7 asset and is closed when crypto is active. First to add back later is
  `eth_btc_ratio` from ETH/USDT intraday trades (the thesis's single most important surviving
  feature), then crypto-native signals (funding, open interest, perp-spot basis). That is M1c.

### Intraday config (all time params in BARS, not days; a bar ~29 min at 50/day)

    bars_per_day: 50
    num_bars (vertical barrier): 10   (~5h).   sweep: 5 / 10 / 15 / 20
    vol_span: 50   (~24h).                      sweep: 25 / 50
    pt_sl: [1.5, 1.5]                           sweep candidate
    min_return: 0.005   (LOWERED from daily 0.02; BTC rarely moves 2% in ~29 min).  sweep
    cusum_threshold_multiplier: 1.0             sweep candidate

Tuning diagnostic: a healthy triple-barrier setup has MOST labels driven by the horizontal
TP/SL barriers, not the vertical (time) barrier. Watch that mix and the surviving event count
when sweeping.

### Files built (proven end-to-end on a cached 2-day sample)

- `src/pre_cpcv/loaders/intraday.py`: paginated aggTrades fetch, tick-rule signing (isBuyerMaker),
  dollar-imbalance bar aggregation, threshold auto-calibration to bars_per_day, content-hash
  cache at `cache/intraday_bars_<hash>.parquet`, OHLCV output matching `loaders/daily.py`.
  Verified: 2 days -> 556,616 trades -> 96 bars (48/day vs 50 target), ~7 min fetch, instant on
  cache hit.
- `configs/intraday_baseline.yaml`: the config above, sweep candidates noted inline.
- `src/pre_cpcv/features_intraday.py`: internal-only (TA + math + lag = 44) feature assembly,
  bar-unit labeling wrapper, `build_intraday_inputs` producing the (X, y, w, t1, bins_ret) tuple
  the CPCV pipeline consumes.

### Known state of the chain on the 2-day sample

Everything runs up to `align_for_cv`, which correctly refuses two all-NaN columns
(`ema_ratio_50_200` needs 200 bars, `hurst` needs 180) because 96 bars is smaller than those
lookbacks. This is NOT a bug; it resolves on the full window where warm-up is a small fraction.
CUSUM fired 28 events, triple-barrier produced balanced labels (13 up / 12 down), weights
computed. Internal features and math features (SADF/SMT) ran fast on 96 bars.

### Next steps, in order

1. Fetch the full 4-week window (~2 hours one-time, cached). Walk-away operation.
2. Run `build_intraday_inputs` on the full window; confirm a real surviving event count
   (expect a few hundred to low thousands). The all-NaN alignment error should disappear.
3. Wire the intraday inputs into `run_cpcv_pipeline` (bar-agnostic, reused). Set intraday CPCV
   params (n_groups / k / embargo).
4. Produce the first intraday CPCV result: real DSR / PBO / Sharpe. THIS is where you learn
   whether intraday has an edge. Working plumbing does not imply the strategy has an edge.
5. Build an intraday smoke test (fixture + golden values), same pattern as the daily one, to
   guard the intraday baseline.
6. Watch math-feature (SADF/SMT, O(n^2)) timing on the full ~1,400-bar window; if too slow,
   set `math_intraday_incompatible: ["sadf", "smt"]` in the config to exclude them.

---

## 6. Thesis reference values (the daily baseline the smoke test locks)

- 73 features (25 TA + 9 math + 29 external + 10 lag). Intraday uses 44 (no external).
- CPCV: N=8 groups, k=2, 28 splits, 7 paths, 1% embargo. ~1,168 events, 56.85% Up / 43.15% Down.
- Calibration split 70/15/15 chronological. N_SEEDS 5, TOP_K_FRAC 0.20, N_TRIALS 40.
- Run E Sharpe: buy_and_hold 2.2722; KAN 0.5588 (DSR 0.2470); AR Logistic 0.3806; LSTM 0.1541;
  XGBoost 0.0493; Random Forest 0.0287; Logistic -0.2173. PBO 0.657.
- Symbolic extraction (split 27) surviving features: eth_btc_ratio, log_returns_lag6, natgas_ret_30.

---

## 7. Repo layout

    configs/        daily_baseline.yaml, intraday_baseline.yaml
    docs/           ROADMAP.md (the detailed plan + decision log + emergency runbook)
    src/
      common/       config.py, (plotting deferred)
      pre_cpcv/     features.py, external_features.py, labeling.py, sample_weights.py,
                    alignment.py, features_intraday.py, loaders/ (daily.py, intraday.py, __init__.py)
      cpcv/         cv.py, path_explorer.py
      post_cpcv/    preprocessing.py, calibration.py, tuning.py, evaluation.py,
                    symbolic_extraction.py, artifacts.py
      live/         (M3+, mostly empty)
    tests/          test_smoke_reproducibility.py, test_artifact_roundtrip.py,
                    test_calibrator_nan.py, test_pipeline_validation.py, run_smoke.ps1,
                    conftest.py, fixtures/, rebaseline_golden.py
    cache/          gitignored (math features, intraday bars)
    scratch.py      repo root, gitignored, throwaway only

Rule: verification you keep goes in `tests/test_*.py` (committed). One-off checks go in
`scratch.py` (gitignored). Never commit scratch.py.

---

## 8. Commit discipline

Commit working increments with honest messages. Mark work-in-progress as such; do not label
something DONE until its green light is met (for research code, the relevant test passes). The
overarching rule: no milestone is done until the daily pipeline still reproduces the thesis
Chapter 4 numbers within Monte Carlo noise. If a change breaks that, revert or explain the delta.
