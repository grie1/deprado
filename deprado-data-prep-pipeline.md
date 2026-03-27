# Applying De Prado's "ML for Asset Managers" to Your Data

## Purpose

This document is a **research specification** mapping each chapter of Marcos López de Prado's *Machine Learning for Asset Managers* (2022) to the specific data, features, and models in your fetcher/deprado pipeline. Each step is written as an **agent-ready implementation brief** — detailed enough that a coding agent can implement it with minimal ambiguity.

## Context

**Your infrastructure:**
- **Data pipeline (fetcher):** 15+ data sources → 18 SQLite databases → 72-feature engine → GBDT+BiLSTM ensemble
- **Features:** 72 computed features (F00-F79, 42 active) across 8 hand-designed groups: Price (F00-F05), FTD (F06-F11), ETF (F12-F16), Options (F17-F26), CTB/SI (F27-F36), Cross-Asset (F39-F65), Swaps (F42-F47), Convexity (F72-F79)
- **Labels:** Binary P(suppression in 30 days) tested across horizons 10d-45d
- **Models:** LightGBM ensemble (3 seeds) + BiLSTM (2 seeds), walk-forward validation
- **Knowledge graph (Neo4j):** Tracks datasets, features, experiments, statistical evidence, recommendations
- **Key files:** `fetcher/scripts/feature_engine.py` (1249 lines, 72 features), `fetcher/scripts/regime_predict.py`, `fetcher/scripts/entry_signal.py`

**De Prado's central thesis:** Feature engineering and data preparation are far more important than algorithm selection — "the success or failure of a project rests on understanding the data... choosing an algorithm plays a relatively secondary role."

**Known data quality issues (from Neo4j audits):**
- 34/39 features exhibit concept drift
- Feature grades: A=4, B=5, C=10, D=9, F=11
- 1 exact duplicate feature pair
- 1,484 outliers at 3σ, 364 at 5σ
- Options features have 60-98% NaN rates
- BRK-A data corruption
- 2020 zero-fill rows create bimodal distributions

---

## De Prado's Systematic Data Preparation Pipeline

### Step 1: Denoise the Covariance/Correlation Matrix (Ch. 2)

**What the author prescribes:**
- Compute the empirical correlation matrix of your features
- Apply the **Marcenko-Pastur theorem** to identify which eigenvalues are noise vs. signal
- Fit the Marcenko-Pastur distribution to find σ² and the cutoff λ+
- **Denoise** via either: (a) Constant Residual Eigenvalue method — replace random eigenvalues with their average, preserving the trace; or (b) Targeted Shrinkage — shrink only the random eigenvectors, leaving signal eigenvectors untouched
- **Detone** — remove the market component (1st eigenvector) if clustering or finding structure beyond the dominant factor

**Why it matters:** Your feature correlation matrix is numerically ill-conditioned (the audit found 34/39 features with concept drift, high multicollinearity among cross-asset features). Noise in the correlation matrix causes unstable downstream results — wrong clusters, wrong feature importance rankings, wrong portfolio weights.

**Applied to your data:**
- Build the 72×72 (or active 42×42) feature correlation matrix from `feature_engine.py` output
- Fit Marcenko-Pastur to determine how many of your 42 features carry genuine signal vs. noise. With ~1,200 trading days (2020-2026) and 42 features, q = T/N ≈ 28, so λ+ ≈ σ²(1 + 1/√28)² — a relatively tight bound
- Denoise using targeted shrinkage (preferred — preserves signal eigenvalues exactly)
- Detone before clustering (Step 3) — your features likely have a strong "market regime" first eigenvector that masks subtler structure
- **Key insight**: Your current Z-scoring and expanding-window normalization are useful but insufficient. They normalize individual features but don't address the *joint* noise structure in the correlation matrix

**Specific files:** `feature_engine.py` (builds the feature matrix), `regime_predict.py` (consumes it)

---

### Step 2: Use Information-Theoretic Distance Metrics (Ch. 3)

**What the author prescribes:**
- Correlation only captures *linear* codependence. Use **mutual information** and **variation of information** as distance metrics instead
- Variation of information (VI) is a true metric: VI[X,Y] = H[X,Y] - I[X,Y], satisfying nonnegativity, symmetry, and triangle inequality
- Normalized VI: V̂I[X,Y] = 1 - I[X,Y]/max{H[X], H[Y]} is bounded [0,1]
- For continuous features, **discretize optimally** using the Hacine-Gharbi formula for bin count
- Use these entropy-based distances for feature clustering and feature selection instead of correlation

**Why it matters:** Your cross-asset features (F39-F65) use 20-day rolling *correlations* between GME and other tickers. But the book argues that correlation misses nonlinear relationships entirely — e.g., GME's relationship to KOSS during squeezes is highly nonlinear. A V-shaped relationship (y = |x|) has correlation ≈ 0 but high mutual information (~0.64).

**Applied to your data:**
- Replace correlation-based distance matrix with normalized variation of information when clustering features (Step 3)
- For the cross-asset features themselves (F39-F65), consider computing mutual information between GME returns and basket stock returns instead of Pearson correlation — this would capture the nonlinear squeeze dynamics that linear correlation misses
- The FTD spike features (F10, F11) likely have nonlinear relationships with forward returns — MI-based analysis would reveal this where correlation might not
- Optimal discretization bins for your ~1,200 observations: B_X ≈ 15-20 bins per the marginal formula

---

### Step 3: Optimally Cluster Features (Ch. 4)

**What the author prescribes:**
- Use the **Optimal Number of Clusters (ONC)** algorithm to find the natural groupings in your features
- Form the observations matrix X from the denoised+detoned correlation matrix: X_{i,j} = √(½(1 - ρ_{i,j}))
- Reduce dimensionality via PCA using only eigenvalues > λ+ (from Step 1)
- Run modified k-means with silhouette score optimization to find optimal K
- Higher-level re-clustering of below-average quality clusters
- This reveals the *true* structure in your features — which ones are genuinely redundant vs. complementary

**Why it matters:** Your current feature groupings (Price, FTD, ETF, Options, SI, Cross-Asset, Swaps, Convexity) are hand-designed based on data source. But the *statistical* structure may be different. For example, FTD and ETF features might cluster together if they're driven by the same underlying mechanism (operational shorting via ETFs). ONC would reveal this.

**Applied to your data:**
- Run ONC on the denoised, detoned feature correlation matrix from Step 1
- Compare the discovered clusters against your current 8 hand-designed feature groups
- The audit found "1 exact duplicate pair" — ONC would identify and properly handle this
- The 18 cross-asset features (9 correlations + 9 vol ratios) likely collapse into far fewer clusters
- Use the discovered clusters in Step 5 (Clustered Feature Importance) to get unbiased importance rankings

**Your existing work that partially addresses this:** Your `Selected_15` feature set was derived via backward elimination. De Prado would argue this is suboptimal because elimination doesn't account for the cluster structure — it might drop a feature that is the sole representative of an important cluster.

---

### Step 4: Design Better Labels (Ch. 5)

**What the author prescribes:**
Four labeling strategies, in order of sophistication:

1. **Fixed-horizon** (what most studies use): y = sgn(return over h bars) — problematic because it ignores path, heteroscedasticity, and stop-losses
2. **Triple-barrier method**: Label based on which barrier is hit first — profit target, stop-loss, or time expiration. Incorporates the *path* of returns
3. **Trend-scanning**: Find the most statistically significant linear trend over multiple forward horizons using t-values. Labels reflect trend direction and strength
4. **Meta-labeling**: Train a secondary model to predict whether your primary model's signal will succeed or fail, then use that probability to size positions

**Why it matters:** Your current label is `P(suppression in 30 days)` — essentially a fixed-horizon binary classification. The book argues this has three problems:
- Returns computed on fixed horizons have non-stationary distributions
- It dismisses all path information (a stock that goes +20% then back to flat is labeled the same as one that does nothing)
- Investors rarely care about exact horizon predictions — they care about "will a trend emerge?"

**Applied to your data:**
- **Triple-barrier method**: Define horizontal barriers as a function of GME's rolling volatility (e.g., ±2σ_20d), and a vertical barrier at h=30 days. This naturally adapts to different volatility regimes — tight barriers when vol is low, wide when high. Your 1-minute data in `stock_ticker_1m_data.db` could enable intraday barrier detection
- **Trend-scanning**: For each observation, scan forward periods L ∈ {5, 10, 15, 20, 30, 40} days, compute t-values of linear trend, label by the most statistically significant trend. This gives you both direction *and* confidence (the t-value), which can be used as sample weights
- **Meta-labeling**: You already have a primary model (GBDT+BiLSTM ensemble producing P(suppression)). Train a secondary model on whether the primary model's predictions lead to profitable trades. The meta-label probability becomes your bet size. Your 3 entry strategies (Volume Spike 84% win rate, Re-ignition 89%, Breach Acceleration 79%) are natural candidates for meta-labeling

**Your existing work:** You already test multiple horizons (10d, 15d, 20d, 30d, 35d, 40d, 45d) via your experiment framework. De Prado's trend-scanning would *unify* these into a single, statistically principled label.

---

### Step 5: Clustered Feature Importance (Ch. 6)

**What the author prescribes:**
- Standard MDI (Mean Decrease Impurity) and MDA (Mean Decrease Accuracy) have substitution effects — when two features share information, importance is randomly split between them
- **Clustered Feature Importance (CFI)** solves this:
  1. Cluster features using ONC from Step 3
  2. Replace features with residuals (regress each feature on all features outside its cluster) to remove cross-cluster information leakage
  3. Compute MDI/MDA at the *cluster* level, not the individual feature level
- Use **probability-weighted accuracy (PWA)** instead of raw accuracy for MDA scoring — it punishes overconfident wrong predictions
- Apply feature importance to *all* labeling methods from Step 4 to find the strongest theory

**Why it matters:** Your audit found the feature grades are: A=4, B=5, C=10, D=9, F=11 out of 39 features. De Prado's clustered approach would tell you whether those D/F features are genuinely useless or are being overshadowed by substitution effects from correlated features within the same cluster.

**Applied to your data:**
- After ONC clustering (Step 3), compute Clustered MDI using your GBDT (LightGBM) model
- Compute Clustered MDA using cross-validated log-loss (not accuracy) — more appropriate for your probability predictions
- Compare against your current backward-elimination `Selected_15` feature set
- The FTD features (F06-F11) dominate your current model — CFI would reveal whether this is genuine or a substitution artifact (6 FTD features might be one cluster worth ~20% importance, not six features each contributing)
- Run CFI with each labeling method (fixed-horizon, triple-barrier, trend-scanning) to see which features matter for which type of prediction

---

### Step 6: Portfolio Construction via NCO (Ch. 7) — *If Applicable*

**What the author prescribes:**
- **Nested Clustered Optimization (NCO)**: Cluster the correlation matrix, optimize within each cluster, then optimize across clusters
- This solves Markowitz's curse — high condition numbers in financial correlation matrices make standard optimization unstable

**Applied to your data:** This chapter is less directly applicable since you're doing regime prediction rather than multi-asset portfolio construction. However, if you extend to trading multiple squeeze tickers simultaneously, NCO would be the right framework for sizing positions across GME, AMC, KOSS, etc.

---

### Step 7: Guard Against Backtest Overfitting (Ch. 8)

**What the author prescribes:**
- Use the **Deflated Sharpe Ratio (DSR)** to adjust for multiple testing: DSR = Z[(SR̂ - E[max{SR̂_k}])√(T-1) / √(1 + ½SR̂² - γ₃SR̂ + (γ₄-3)/4 · SR̂²)]
- Estimate the effective number of independent trials K using ONC on the correlation matrix of backtest returns
- Report DSR instead of raw Sharpe ratios

**Why it matters:** Your Neo4j graph records 100+ experiment runs with total_wandb_runs in the hundreds. Each experiment tests multiple configurations. The False Strategy theorem shows that with K=100 independent trials, E[max{SR̂}] ≈ 3.26 even when true SR=0. Your gap test (comparing in-sample vs. out-of-sample AUC) partially addresses this, but DSR is more rigorous.

**Applied to your data:**
- Compute DSR for your best models, adjusting for the ~50+ experiment runs
- Use ONC to cluster your experiment return series and estimate the true number of independent strategies tested
- Your existing `gap_test_passed` boolean is a good start but should be supplemented with DSR

---

## Summary: What You Already Do Well vs. What's Missing

| De Prado Step | Your Current State | Gap |
|---|---|---|
| 1. Denoise covariance | Z-scoring, expanding windows | No Marcenko-Pastur denoising/detoning of feature correlation matrix |
| 2. Information-theoretic metrics | Pearson correlation for cross-asset features | No mutual information or variation of information |
| 3. Optimal clustering | Hand-designed 8 feature groups + backward elimination | No ONC, no data-driven cluster discovery |
| 4. Better labels | Fixed-horizon P(suppression in 30d) | No triple-barrier, trend-scanning, or meta-labeling |
| 5. Clustered feature importance | Standard feature importance via GBDT | No CFI (clustered MDI/MDA) |
| 6. Portfolio construction | Single-asset regime prediction | NCO applicable if expanding to multi-asset |
| 7. Backtest overfitting | Gap test (in-sample vs OOS AUC) | No Deflated Sharpe Ratio, no formal trial counting |

## Recommended Implementation Order (Agent Sequence)

Each step below is a self-contained agent task. Steps must be executed in order because each depends on outputs from the previous step.

| Agent # | Task | Inputs | Outputs | Dependencies |
|---|---|---|---|---|
| 1 | Denoise + Detone | feature_engine.py master_df | denoised correlation matrix, σ², nFacts, λ+ | None |
| 2 | Information-Theoretic Metrics | master_df raw features | NVI distance matrix (42×42) | None (parallel with 1) |
| 3 | ONC Feature Clustering | denoised+detoned corr matrix OR NVI matrix | cluster assignments, silhouette scores, K | Agent 1 or 2 |
| 4 | Clustered Feature Importance | clusters from Agent 3, master_df, labels | CFI rankings (clustered MDI + clustered MDA) | Agent 3 |
| 5 | Trend-Scanning Labels | stock_ticker_data.db GME prices | trend labels with t-values and horizons | None (parallel) |
| 6 | Triple-Barrier Labels | stock_ticker_data.db GME prices + volatility | barrier labels {-1, 0, 1} | None (parallel) |
| 7 | Meta-Labeling | primary model predictions + actual outcomes | meta-labels (bet sizes) for entry signals | Agents 5 or 6 |
| 8 | Deflated Sharpe Ratio | experiment return series from Neo4j | DSR-adjusted significance for all experiments | Agent 3 (for K estimation) |

## Code Snippets Reference (from the book)

The book provides complete Python implementations for each step. Key snippets that agents should reference:

- **Snippet 2.1**: Marcenko-Pastur PDF (`mpPDF`)
- **Snippet 2.4**: Fitting Marcenko-Pastur to find σ² and λ+ (`findMaxEval`)
- **Snippet 2.5**: Denoising by constant residual eigenvalue (`denoisedCorr`)
- **Snippet 2.6**: Denoising by targeted shrinkage (`denoisedCorr2`)
- **Snippet 3.3**: Variation of information with optimal discretization (`varInfo`, `numBins`)
- **Snippet 4.1**: Base clustering with silhouette optimization (`clusterKMeansBase`)
- **Snippet 4.2**: Top-level ONC clustering (`clusterKMeansTop`)
- **Snippet 5.1-5.2**: Trend-scanning labels (`tValLinR`, `getBinsFromTrend`)
- **Snippet 6.2**: Mean Decrease Impurity (`featImpMDI`)
- **Snippet 6.3**: Mean Decrease Accuracy (`featImpMDA`)
- **Snippet 6.4-6.5**: Clustered MDI and MDA (`featImpMDI_Clustered`, `featImpMDA_Clustered`)
- **Snippet 8.1**: False Strategy theorem validation (`getExpectedMaxSR`)

All snippet code is in the PDF at `/home/eric/Desktop/github/deprado/Machine Learning for Asset Managers -- Marcos M_ Lopez de Prado -- 2022.pdf`.

## Verification

- After denoising: condition number of correlation matrix should decrease significantly; σ² should indicate what fraction of variance is noise
- After ONC: silhouette scores should indicate clear cluster structure; recovered clusters should be interpretable and compared against current 8 hand-designed groups
- After CFI: feature importance rankings should be more uniform across clusters (no substitution artifacts); compare against current `Selected_15` feature set
- After trend-scanning: label distribution should be more stationary than fixed-horizon labels; t-values provide natural sample weights
- After meta-labeling: F1-score should improve (higher precision, slightly lower recall) compared to raw entry signals
- After DSR: some experiments that appeared significant may no longer pass the deflated threshold; report effective K from ONC clustering of experiment returns
