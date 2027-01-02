# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Maintained from 0.11.0 onward; earlier entries list release dates only (see git history).

## [Unreleased]

### Changed

- Requires u-analytics 0.41; nothing u-insight uses changed.

### Fixed

- WebAssembly: an array where an object belongs (`hierarchical(points, ["ward"])`) was read as the object's fields in order; it is refused
  (`malformed_input`, at its position).

## [0.48.0] - 2027-01-01

The .NET client is `UInsight` 0.48.0.

### Added

- The outliers of one series over the C ABI and .NET: `insight_univariate_outliers` and
  `InsightClient.UnivariateOutliers(data, method)`, with the four methods, fences, scores and `scale` that
  `detect_univariate_outliers` has in the WASM package.

## [0.47.0] - 2027-01-01

The .NET client is `UInsight` 0.47.0.

### Changed

- **Breaking** -- `detect_outliers` and `detect_outliers_slice` return `Result<OutlierResult, InsightError>` instead of an
  `Option`: too few values, a column that is not numeric and values that are all equal are told apart. Equal values were
  "0 outliers" with NaN fences; they are now `DegenerateData` (WASM `detect_univariate_outliers`: `degenerate_data`).
  A result always has finite fences.
- **Breaking** -- `OutlierResult` has `scale` (`OutlierScale`; WASM `"iqr"`, `"std_dev"`, `"mad"`, `"mean_abs_dev"`), what its
  `spread` measures.

### Fixed

- Outliers of one column where half of the values or more are equal. The modified z-score and the Hampel identifier
  reported none however far a value was, and the Tukey fences flagged every value that differed, with scores near 1e17.
  Where the MAD or the IQR is 0 all three now use the mean absolute deviation from the median.
- `lof` gave an infinite score to a point whose neighbours coincide in more than `k` copies, however near it was: 0.01 from
  a pile of 40 equal points scored above 1000 from everything. The neighbourhood of coincident points now reaches to the
  nearest other location, so every score is finite and grows with the distance. Scores change only where more than `k`
  points coincide. A pile of `m` equal points takes memory in proportion to `m`, not `m²`.

## [0.46.2] - 2026-12-31

The .NET client is `UInsight` 0.46.2.

### Fixed

- `hdbscan` (`insight_hdbscan`, .NET `Hdbscan`) chose the wrong clusters: too many small ones and too much noise on data whose groups differ in
  density or touch. The stability of a cluster left out the points that stay until it splits, measured from the density at which its first
  point leaves instead of the one at which the cluster appears, and took a point that falls out alone as infinitely dense. Labels and
  probabilities now agree with scikit-learn's `HDBSCAN` and the `hdbscan` package.
- `hdbscan` no longer returns the whole data set as one cluster: a single dense group is noise, as in the paper.
- The probability is the density at which a point leaves its cluster over the highest density of the cluster, the definition of the `hdbscan`
  package; it was measured from the density at which the first point leaves, which gave that point 0.

## [0.46.1] - 2026-12-30

The .NET client is `UInsight` 0.46.1.

### Fixed

- `gap_statistic` (`insight_gap_statistic`, .NET `GapStatistic`) found clusters in data that have none as soon as columns were correlated: at a
  correlation of 0.5 nearly every sample gave K = 2, near 1 up to 10. The reference data are now drawn over the box along the
  principal components of the data instead of the box along the columns (the second choice of Tibshirani, Walther & Hastie, and the default of R's
  `clusGap`), so `best_k` is 1 there. `gap_values` and `std_errors` change for all data. Data on a curve, such as a ring, can still be split.
- `gap_statistic` gave an answer that depended on the unit of the data when they were a few values repeated exactly.

## [0.46.0] - 2026-12-29

The .NET client is `UInsight` 0.46.0.

### Fixed

- The p-value of the Kolmogorov-Smirnov normality test (`ks_test`, `ks_p_value`, .NET `KsPValue`) is that of the Lilliefors test, which fits
  the mean and the standard deviation to the data as this test does. The former one was for parameters known beforehand: normal data were
  almost never rejected by it, and data that are not were rejected too seldom. The statistic is the same. `is_normal` can change, since it asks that no test rejects.
- `fit_distributions` and the fits of the distribution report include the Weibull distribution whatever the unit of the data; a narrow sample of large
  values had none.

### Changed

- Requires u-analytics 0.40.

## [0.45.0] - 2026-12-29

The .NET client is `UInsight` 0.45.0.

### Added

- The NuGet and npm packages carry `LICENSE` and `THIRD-PARTY-NOTICES`: the crates compiled into the native libraries
  and the WebAssembly module, with their licence texts, taken from the build being packed.
- .NET: `GapStatResult.KValues`, the K each gap and standard error belongs to.

### Fixed

- .NET: the per-row flags of `IsolationForest`, `Lof` and `Mahalanobis` (`Anomalies`) stood at the wrong rows. The library writes a
  32-bit integer per row and the client read one byte per row, so only every fourth element could be set, with the flag of the row a quarter
  as far down. Outliers in rows 6, 21 and 39 of 40 came back as row 24. The scores, distances, thresholds and counts were right;
  so were the flags from Rust, the C interface and WebAssembly. All earlier versions of the .NET client are affected.
- .NET: `GapStatistic` returned the first half of an array of (K, value) pairs as `GapValues` and `StdErrors`, so K stood between the values and
  the upper half of the K tested was missing. Both now hold one value for each K. `BestK` was right.
- .NET: the arrays of these four methods are released with the length and type they were allocated with.

### Changed

- Requires u-analytics 0.39 (Kaplan-Meier survival, overdispersion in short-run charts); nothing u-insight uses changed.
- WebAssembly refusals name one place one way, whatever the reason: a setting by its own name (`epsilon`, `distance_threshold`), a
  place in the data from `data` (`data.temp`). A NaN in a `config` was `config.epsilon`, two settings refused together
  were `config.distance_threshold` and `config.contamination`, and a non-numeric column entry was `data`; the `column`
  field is unchanged.

## [0.44.0] - 2026-12-20

The .NET client is `UInsight` 0.44.0.

### Changed

- Requires u-analytics 0.37 (short-run control charts, Hotelling T² charts, a fixed centre for the individuals chart); nothing u-insight uses changed.
- `dbscan` (and `insight_dbscan`, the WebAssembly and .NET bindings) is much faster where the clusters are denser than ε is wide, with the same result: asking each core point for its whole neighbourhood met every point of a cluster once per point of that cluster, `O(n²)`. A point now counts its neighbours only up to `min_samples` to decide whether it is core, and the neighbours a cluster still has to claim are taken out of a pool the k-d tree skips cells of once their rows are all claimed, so every row is met once when it is claimed. On 100,000 standardized rows in 7 columns (five dense clusters, ε 0.5, `min_samples` 5) it takes 0.6 s instead of 146 s (50,000 rows: 0.2 s instead of 31 s; 12 columns: 1.0 s instead of 69 s); at an ε where the neighbourhoods are small the time is unchanged. The labels, the core points and the cluster numbering are those of scanning every row, border points included (the existing comparison test, plus range-query tests against a full sort).
- `permutation_importance` (and `insight_permutation_importance`, the WebAssembly and .NET bindings) scores with a ridge regression on standardized features whose penalty is chosen by generalized cross-validation, instead of least squares. With features that are exact or near combinations of each other (summaries of one measurement such as first, last and their difference), least squares split the weight into large coefficients of opposite sign, and shuffling one of them gave drops of R² of 10 to several hundred with a ranking set by that split. On 400 rows of 24 groups of six such summaries, the target built from four groups: the largest importance falls from above 1 to below 1 and the six most important features all come from those four groups (new test, for exact and near dependence). On data with little collinearity the chosen penalty is small and the scores stay close to those of least squares. The scoring model and the unit of the scores (a drop of in-sample R²) are now documented.
- Requires u-numflow 0.17, whose t, F and chi-squared tails and incomplete beta and gamma functions keep their digits at large shapes.

## [0.43.1] - 2026-11-14

### Changed

- Requires u-analytics 0.35, which requires u-numflow 0.16.3 and fixes the median-rank regression
  (identical failure times were told apart by rounding noise), the beta fit's log-likelihood at large shapes and the Weibull
  percentile life at ppm-level failure fractions.
- The nearest-neighbour search beneath `lof`, `dbscan` and `hdbscan` is faster (`lof` measured, 1.5 to 8 times), with the same neighbours
  and distances to the last bit: the rows are kept in one array in the order of the tree's leaves, and a row's distance is
  given up as soon as the coordinates seen so far put it past the current k-th distance. On 20,000 uniform rows `lof` takes
  0.35 s → 0.23 s in 4 columns, 2.8 s → 0.7 s in 8, 25 s → 3.2 s in 12 and 31 s → 8.1 s in 16.
- `hdbscan`: the minimum spanning tree of the mutual-reachability graph is 1.3 to 1.6 times faster, with the same tree edge for
  edge: Prim's rounds visit only the vertices not yet in the tree, one pass both updates their cheapest edges and finds the
  next vertex, and the rows are read from one array. 20,000 rows: 3.1 s → 2.3 s in 4 columns, 6.7 s → 4.2 s in 16.

## [0.43.0] - 2026-11-10

Depends on u-analytics 0.34 and u-numflow 0.16.3. The .NET client is `UInsight` 0.43.0.

### Changed

- Requires u-numflow 0.16.3, which keeps the digits of the t, F and chi-squared tails and quantiles for a small probability (the p-values and critical values behind the tests) and of the normal tails. It carries 0.16.2's fix too: the Frobenius norm and the symmetric eigen solver are independent of the unit, where principal components and the outlier scores built on a covariance in 1e-100 or 1e100 units were wrong with 0.16.1.

### Fixed

- Permutation importance floored the shuffled score at 0 (and the baseline), a leftover from the refitted model,
  whose in-sample R² could not be negative. With one fitted model a shuffle can leave it worse than the mean, and
  the floor made every dominant feature read as the baseline R²: with `y = 10a + 3b` over independent columns
  `a` read 1.0 where scikit-learn's drop is 1.83. The importance is the full drop now and can exceed
  `baseline_score`; `std_dev` follows. Ranking among features is unchanged except that ties at the baseline break.
- The squared distance every distance-based method sums (k-means, DBSCAN, HDBSCAN, hierarchical, silhouette,
  LOF) is a running sum the compiler cannot vectorise, so a table of 200 columns paid about 1.3 ns a coordinate. It
  is four partial sums in one place now (`distance.rs`), the order of the additions fixed: on 20,000 rows by 200
  columns k-means 22 s to 11 s, DBSCAN 100 s to 65 s, silhouette 121 s to 64 s, the gap statistic 203 s to 110 s
  (the distances differ from the old sum only in the last bit). What remains is `n²·d` memory traffic, which a
  caller bounds with the row thresholds (`HdbscanRowThreshold`, `LofRowThreshold`, …).
- LOF bounded its k-d tree search by the last split alone and walked the tree twice per row (the k-distance, then the
  neighbourhood). The bound now adds up every split on the way down (Arya & Mount 1993), skipping far more cells in
  many columns, and one descent answers both; the scores are bit-for-bit the same (HDBSCAN's core distances take the
  tighter bound too). On 20,000 rows: 4 columns 0.72 s to 0.26 s, 8 columns 3.7 s to 1.0 s, 12 columns 5.4 s to
  2.4 s, 16 columns 5.7 s to 3.1 s — past about 12 columns the tree is little better than a full scan.
- DBSCAN scanned every row to build each row's neighbour list and kept all the lists: `n²` time, and memory that
  grew with how many rows lay within `epsilon` of one another (579 MB for 50,000 rows with a typical `epsilon`,
  gigabytes past that). It asks a k-d tree for a row's neighbourhood when the row is first met and keeps nothing
  but the queue, which holds each row once; the labels and core points are exactly the same (checked against the
  scan over duplicates, ties and 1 to 16 columns, border points included). 50,000 rows by 2 columns: 21 s and
  579 MB to 5.3 s and 9 MB; 20,000 rows by 4 / 8 / 16 / 200 columns: 2.9 / 3.5 / 6.4 / 75 s to 0.4 / 0.4 / 1.9 / 37 s.
- The silhouette (`silhouette_score`, `silhouette_samples`, the C ABI `insight_silhouette`, and the K search that
  scores every candidate with it) built the whole `n × n` matrix of distances: 3 GB for 20,000 rows and 20 GB for
  50,000 — a failed allocation aborts the process, and the .NET client's default row limit is 50,000. It keeps one
  distance sum per row and cluster instead (and, past 2²⁴ of those, makes the sums a row at a time), added in the
  same order, so every score is the same bit for bit. 20,000 rows by 4 / 16 / 200 columns: 12 / 13 / 56 s and
  3 GB to 1.6 / 2.8 / 33 s and 6 to 36 MB; 50,000 rows by 4 columns now run in 13 s and 10 MB.

## [0.42.0] - 2026-11-08

Depends on u-analytics 0.34 and u-numflow 0.16. The .NET client is `UInsight` 0.42.0.

### Fixed

- Feature analysis (`feature_importance`, the C ABI `insight_feature_importance`, `vif_analysis`) took time cubic in
  the number of columns: 20,000 rows took 0.5 s at 25 columns, 28 s at 100 and 243 s at 200. The VIFs are now read
  off the correlation matrix by u-analytics (200 columns: 1.0 s, 400: 8 s). A column that is a copy of another
  used to turn every other column's VIF into 1, and a constant column did the same; neither does now.
- Permutation importance refitted the model once per feature and repeat, cubic in the number of features as well
  (and 0 for every feature when two features were copies of each other). It fits once and scores the shuffled
  copies of that fit, as scikit-learn does: 200 features take 0.7 s, 800 take 13 s. **Breaking** the scores are
  those of the fitted model with a feature shuffled, not of a model refitted without its signal, so values change
  where features are correlated.

## [0.41.0] - 2026-11-02

Depends on u-analytics 0.33 and u-numflow 0.16. The .NET client is `UInsight` 0.41.0.

### Fixed

- .NET `AnovaSelect`, `MutualInfo` and `PermutationImportance` passed a `target` shorter than the data's rows to
  the native call, which read past the end of the array; such a target is now refused with `ArgumentException`, as
  `Silhouette` refuses its labels.
- ANOVA feature selection reported each feature's place in the p-value order as its `index` (C ABI
  `CAnovaFeature.index`, .NET `AnovaFeature.Index`, WebAssembly `feature_importance` `anova`), so a caller mapping
  the results back to its columns read the wrong ones. It is now the feature's column; Rust's
  `AnovaFeatureResult` carries it as `index`.
- A feature constant within every class but not across them -- a perfect separator -- is reported with an infinite
  F statistic and p-value 0, ranked first, whether or not the one-way ANOVA underneath answers for zero
  within-class spread.

### Changed

- **Breaking** `AnovaFeatureResult` has a new field, `index`.

## [0.40.0] - 2026-11-02

Depends on u-analytics 0.33 and u-numflow 0.16. The .NET client is `UInsight` 0.40.0.

### Removed

- **Breaking:** the single-series statistics — autocorrelation, partial
  autocorrelation, the augmented Dickey-Fuller and KPSS tests, the Mann-Kendall
  trend test, PELT changepoint detection (one and several signals), STL
  decomposition, period estimation, spectral residual anomaly scoring and kernel
  density estimation — are removed from the WebAssembly package, the C ABI and
  the .NET client. The `u-analytics` crate provides each of them, over its own C
  ABI, the `UAnalytics` NuGet package and `@iyulab/u-analytics`, and is where
  they are implemented and kept current; this library kept a second copy of
  their bindings. Removed:
  - WebAssembly: `acf`, `pacf`, `adf_test`, `kpss_test`, `stl`,
    `estimate_period`, `spectral_residual` and their declared types.
  - C ABI: `insight_acf`, `insight_pacf`, `insight_adf_test`,
    `insight_kpss_test`, `insight_mann_kendall`, `insight_pelt`,
    `insight_pelt_multi`, `insight_stl`, `insight_estimate_period`,
    `insight_spectral_residual`, `insight_kde`, their free functions
    (`insight_free_acf_result`, `insight_free_pacf_result`,
    `insight_free_pelt_result`, `insight_free_period_estimate`,
    `insight_free_spectral_residual_result`, `insight_free_stl_result`,
    `insight_free_kde_result`), their 13 `#[repr(C)]` structs and the
    `INSIGHT_PELT_COST_*`, `INSIGHT_KDE_*`, `INSIGHT_ADF_*` and `INSIGHT_KPSS_*`
    constants.
  - .NET: the `InsightClient` methods below with their result, option and enum
    types (`AcfResult`, `PacfResult`, `AdfResult`, `AdfLevel`, `AdfModel`,
    `KpssResult`, `KpssLevel`, `KpssModel`, `KpssLagRule`, `KpssPValueBound`,
    `MannKendallResult`, `PeltResult`, `PeltCost`, `StlResult`,
    `PeriodEstimate`, `PeriodCandidate`, `SpectralResidualOptions`,
    `SpectralResidualResult`, `SrPoint`, `KdeResult`, `KdeBandwidthMethod`).

  | `UInsight` `InsightClient` | `UAnalytics` `AnalyticsClient` |
  |---|---|
  | `Acf` | `Acf` |
  | `Pacf` | `Pacf` |
  | `AdfTest` | `AdfTest` |
  | `KpssTest` | `KpssTest` |
  | `MannKendall` | `MannKendallTest` |
  | `Pelt` | `DetectChangepoints` |
  | `PeltMulti` | `DetectChangepointsMulti` |
  | `Stl` | `Stl` |
  | `EstimatePeriod` | `EstimatePeriod` |
  | `SpectralResidual` | `SpectralResidual` |
  | `Kde` | `Kde` (in the next `UAnalytics` release) |

  | `@iyulab/u-insight` | `@iyulab/u-analytics` |
  |---|---|
  | `acf` | `acf` |
  | `pacf` | `pacf` |
  | `adf_test` | `adf_test` |
  | `kpss_test` | `kpss_test` |
  | `stl` | `stl` |
  | `estimate_period` | `estimate_period` |
  | `spectral_residual` | `spectral_residual` |

  In JavaScript, `@iyulab/u-analytics` also has `mann_kendall_test`,
  `detect_changepoints`, `detect_changepoints_multi` and `kde`, which this
  package never exported. Request and result shapes are each package's own; see
  the `u-analytics` documentation for them.

## [0.39.0] - 2026-11-02

Depends on u-numflow 0.16 and u-analytics 0.32. The .NET client `UInsight` is 0.39.0 (lockstep).

### Changed

- Depends on u-numflow 0.16 and u-analytics 0.32.
- The p-values of the Kendall correlation pairs are exact for up to 33 values without ties and
  use the full tied-data variance otherwise (through u-analytics); they were the normal
  approximation without the tied-group cross terms.
- Spectral residual anomaly scores no longer change with the unit of the series (through
  u-analytics); the amplitude floor is relative to the spectrum's peak.
- Change detection with the default BIC penalty and the L2 cost finds the same changepoints in
  any unit of the series (through u-analytics): the penalty carries the noise variance estimated
  from the data. A numeric penalty is unchanged and is in data units squared for L2.

### Fixed

- `hdbscan` kept two n × n matrices (distances and mutual reachability), so its memory grew with the
  square of the points: about 1.6 GB at 10,000 points and 40 GB at 50,000. Core distances now come
  from a k-d tree and the spanning tree computes each mutual-reachability distance when it looks at
  the edge, in memory linear in the points; the tree, and so the clustering, is the same edge for
  edge. Time stays quadratic (10,000 points: 5.6 s to 1.5 s; 20,000 points: 11 s, where the
  matrices needed 6.4 GB).
- `lof` compared every point with every other one and sorted the distances, so its time grew with
  the square of the rows (25,000 rows × 4 columns: 31 s). The neighbours now come from a k-d tree:
  0.5 s for the same rows, 1.5 s for 50,000, 4.9 s for 100,000. The scores are bit-identical to
  before — the same neighbours, ties included, in the same order.
- The C ABI refused an empty array passed as a null pointer with `count = 0` as a null pointer
  (`null pointer`, no reason). `(NULL, 0)` is a valid empty array in C and is how .NET pins an
  empty array, so the .NET client's `Pelt([])` and every other routine given an empty array
  failed that way. A null pointer is now refused only for an array that is not empty; an empty
  one reaches the routine's own refusal (`empty_input`, `insufficient_data`, ...).
- `pelt` and `pelt_multi` accepted values that are not finite: one NaN made every segment cost
  NaN and the answer "no changepoints". They now refuse it as `value_not_finite` with its
  `index` (row-major for `pelt_multi`), and refuse an empty series as `empty_input`.
- `lof` decided which neighbours tie at the k-distance with a fixed tolerance of
  1e-15, so the same points in other units gave other scores: in units near 1e-14
  a distance a hair beyond the tie counted as one of them. Two distances are now
  tied when they agree to 1e-12 of their size, whatever the unit.


## [0.38.0] - 2026-10-28

Depends on u-numflow 0.15 and u-analytics 0.29.0.

### Added

- STL seasonal-trend decomposition (Cleveland et al. 1990) on the WebAssembly, C
  and .NET surfaces, computed by u-analytics' `decomposition::Stl`:
  - WASM `stl({ data, period, seasonal?, trend?, low_pass?, seasonal_degree?,
    trend_degree?, low_pass_degree?, robust?, inner_iterations?, outer_iterations? })`
    → `{ trend, seasonal, residual, weights, trend_strength, seasonal_strength,
    period, seasonal_span, trend_span, low_pass_span }`, typed in the .d.ts and
    listed in the engine card.
  - C ABI `insight_stl` / `insight_free_stl_result` (`CStlResult`). Each option is
    a pointer, null for its default, so no value is reserved to mean "absent".
  - .NET `InsightClient.Stl` with `StlResult`.

  Options and defaults are statsmodels' `STL`'s. A span not above the period
  (`trend`, `low_pass`) is `parameter_out_of_range` with `exclusive_min`; an even
  span is `invalid_option`; a negative count is `parameter_out_of_range` with the
  option's domain; fewer than two full cycles is `insufficient_data`.

## [0.37.0] - 2026-10-27

Depends on u-numflow 0.15 and u-analytics 0.28.0.

### Added

- Autocorrelation, partial autocorrelation, the augmented Dickey-Fuller
  unit-root test and the KPSS stationarity test on the WebAssembly, C and .NET
  surfaces, beside `estimate_period` and `spectral_residual`:
  - WASM `acf({ data, max_lag? })` → `{ acf, confidence_threshold, bartlett_limits }`,
    `pacf({ data, max_lag? })` → `{ pacf, confidence_threshold }` and
    `adf_test({ data, model?, max_lags?, lags? })` →
    `{ statistic, n_lags, n_obs, levels: [{ level, critical_value, rejected }] }` and
    `kpss_test({ data, model?, lag_rule?, lags? })` →
    `{ statistic, n_lags, p_value, p_value_bound, levels: [{ level, critical_value, rejected }] }`
    (levels 1, 2.5, 5 and 10 %).
  - C ABI `insight_acf` / `insight_free_acf_result` (`CAcfResult`), `insight_pacf` /
    `insight_free_pacf_result` (`CPacfResult`) and `insight_adf_test` (`CAdfResult`,
    `INSIGHT_ADF_NONE` / `_CONSTANT` / `_CONSTANT_TREND`) and `insight_kpss_test`
    (`CKpssResult`, `INSIGHT_KPSS_LEVEL` / `_TREND`, `INSIGHT_KPSS_LAGS_HOBIJN` /
    `_SCHWERT`, `INSIGHT_KPSS_P_*`). An optional lag or lag rule is passed as a
    pointer, null when not given, so every value -- 0 and negatives included --
    reaches the range check, and giving both lag options is refused.
  - .NET `InsightClient.Acf(data, maxLag?)`, `Pacf(data, maxLag?)` and
    `AdfTest(data, model, maxLags?, lags?)` with `AcfResult`, `PacfResult`,
    `AdfResult` / `AdfLevel` and `AdfModel`, and
    `KpssTest(data, model, lagRule?, lags?)` with `KpssResult` / `KpssLevel`,
    `KpssModel`, `KpssLagRule` and `KpssPValueBound`.

  `max_lag` defaults to `min(⌊10·log₁₀ n⌋, highest)` with `highest` = n − 1 for the
  ACF and n / 2 − 1 for the PACF; outside `[1, highest]` it is
  `parameter_out_of_range` with `min` / `max`. The ADF lag options are counts from 0
  to the most the data leave room for, at most one of the two (both:
  `invalid_option` about `lags`). The KPSS truncation lag is chosen by `lag_rule`
  (`hobijn`, the default, or `schwert`) or fixed by `lags` in `[0, n − 1]`, at most
  one of the two (both: `invalid_option` about `lags`). A series that does not
  vary -- or, for the ADF test, a deterministic one; for KPSS, one without
  variation about its level or trend -- is `degenerate_data` about `data`.

- C ABI `insight_profile_csv_file(path)` and .NET `InsightClient.ProfileCsvFile(path)`:
  profile a CSV file the engine reads itself, so a caller that already has the
  file neither loads the text nor marshals it as one string.

- `VERSION`: the crate's own version (`CARGO_PKG_VERSION`) as a constant at the
  crate root, so a consumer can report what it was built against without
  reading a lock file -- which names the wrong version once the crate is linked
  from another package.

### Fixed

- CSV parsing held every field twice: rows were built as owned strings, then each
  field was cloned into its column while the rows were still alive. Fields are now
  read once into their column, borrowed from the text unless an escaped quote
  forces a copy, and each column's fields are released as soon as it is typed. On
  1,000,000 rows × 6 columns (28 MB) peak memory for parse and profile falls from
  644 MB to 201 MB, and time from about 4.4 s to 2.8 s.
- .NET `ProfileCsv` / `ProfileJson` threw a bare "Failed to profile" on a refused
  input; they now carry the engine's message, `ErrorCode` and fields (a CSV row of
  the wrong width names its line).

- `feature_analysis` flagged low-variance features against a fixed variance
  (1e-10), so every column of data recorded in a small unit was flagged and the
  same columns a billion times larger were not (4 against 0 on one dataset). The
  judgement is now on the relative variance `Σ(x − x̄)² / Σx²` -- the share of the
  feature's sum of squares that is spread about its mean -- and gives the same
  answer in any unit. The correlation step's "no variation" test (a standard
  deviation above 1e-15) is relative in the same way. The C ABI's
  `n_low_variance` (.NET `NLowVariance`) follows.
- `compute_flags` raised `ZeroVariance` on an absolute standard deviation below
  1e-10; it now compares the standard deviation with the column's root mean
  square (`relative_std_threshold`, default 1e-5).
- More fixed floors that made results depend on the unit of the data, each now
  judged against the data's own size: `kmeans` / `mini_batch_kmeans` stopped
  when centroids moved less than an absolute `tol` (data in a small unit stopped
  after the first iteration) -- the tolerance is now relative, scikit-learn's
  criterion (total squared centroid shift at most `tol` × the mean feature
  variance; default 1e-4); k-means++ seeding treated points closer than 1e-15
  (squared) as coincident; `isolation_forest` stopped splitting a feature whose
  range was below 1e-15, so every point in a small unit scored alike; `grubbs_test`
  refused data with a standard deviation below 1e-15 as constant; z-score and
  modified z-score outlier detection reported none below the same floors.

### Changed

- **Breaking** (Rust): `FeatureConfig::variance_threshold` is
  `relative_variance_threshold` (the same default number, now relative), and
  `LowVarianceFeature` gains `relative_variance`. `FlagThresholds::
  zero_variance_threshold` is `relative_std_threshold`. `KMeansConfig::tol` /
  `MiniBatchKMeansConfig::tol` are relative to the data (the k-means default
  1e-6 becomes 1e-4).

## [0.36.2] - 2026-10-20

Depends on u-numflow 0.15 and u-analytics 0.27.2.

### Fixed

- `condition_number_diagnostic` no longer reports infinity, and `vif_diagnostic`
  and `regression` no longer fail or report `NaN` VIFs, for columns in a small
  unit (1e-9): the fixes are in u-analytics' `condition_number` and
  `multiple_linear_regression`; this release's tests compare both, and the same
  data in other units, with NumPy and statsmodels.

## [0.36.1] - 2026-10-20

Depends on u-numflow 0.15 and u-analytics 0.27.1.

### Fixed

- `kmeans` with `seed: None` ran all `n_init` restarts from the same seed, so
  every restart repeated the first and the extra restarts changed nothing.
  Restart `i` now starts from the default seed plus `i`, as a given seed's
  restarts already did. An unseeded run can return a different clustering --
  never one with a higher WCSS, since the first restart is unchanged.
- `pca`, `mahalanobis` and `permutation_importance` no longer depend on the unit
  of the data. They compared a variance, or a sum of squares, with fixed numbers
  (1e-15, 1e-12): data in units near 1e-9 got explained-variance ratios of 0, a
  `DegenerateData` refusal for every column ("near-zero variance"), or
  importances of 0. They now judge against the data's own size. `pca` also needs
  a u-numflow whose `eigen_symmetric` rotates a matrix of small entries (before
  that it returned the covariance's diagonal as the eigenvalues).
- The spectral residual scores near both ends of a series differ from before:
  the estimated points appended before the transform now follow the published
  equation (u-analytics fixes the base of the extension).

## [0.36.0] - 2026-10-17

Depends on u-analytics 0.27 and u-numflow 0.14. `UInsight` 0.36.0.

### Added

- `lof` takes `contamination` (the expected outlier fraction, as
  `isolation_forest` does) in place of `threshold`: the `ceil(n · contamination)`
  highest scores are outliers and the result's `threshold` is the lowest of
  them. Giving both is refused (`invalid_option`). Rust:
  `LofConfig::contamination`. WebAssembly and Rust only — the C ABI's
  `insight_lof` keeps its signature.
- `regression` returns `fitted` and `residuals`, one per observation in input
  order (they were left for the caller to rebuild from the coefficients). Rust:
  `RegressionAnalysis::fitted`, `RegressionAnalysis::residuals`.
- `distribution_analysis` says why a normality test has no result:
  `normality.omitted` lists each absent test (`ks_test`, `jarque_bera`,
  `shapiro_wilk`, `anderson_darling`) with `reason` — `too_few_values` (`min`),
  `too_many_values` (`max`) or `constant_values`. Shapiro-Wilk is defined for 3
  to 5000 values, so above 5000 it was absent with nothing to tell the reader
  why. Rust: `NormalityAssessment::omitted`, `OmittedTest`, `OmissionReason`,
  `NormalityTest`. The C ABI result keeps its NaN-when-unavailable fields.

### Changed

- **Breaking** `NormalityAssessment` has an `omitted` field, `LofConfig` a
  `contamination` field and `RegressionAnalysis` `fitted` and `residuals` (a
  struct literal must set them).
- The WebAssembly `lof` config `threshold` is optional with no default value in
  the declaration (still 1.5 when neither it nor `contamination` is given).

## [0.35.0] - 2026-10-16

Depends on u-analytics 0.27 and u-numflow 0.14. `UInsight` 0.35.0.

### Changed

- **Breaking** `OutlierMethod` has a `Hampel` variant (a `match` over it must
  handle it).

### Fixed

- `detect_univariate_outliers` with `method: "hampel"` is the Hampel
  identifier — fences at the median ± 3 robust standard deviations
  (MAD / 0.6745), the identifier's conventional threshold. It was another name
  for `modified_zscore`, which fences at 3.5. Rust: `OutlierMethod::Hampel`.
- The README names how auto-K chooses (silhouette) and lists the gap
  statistic as its own function.

## [0.34.0] - 2026-10-16

### Fixed

- A result the package fails to hand back to JavaScript is refused as
  `internal`, not as `malformed_input` with `parameter: "result"` — the fault
  is the package's, not the caller's input.
- **Mahalanobis outliers are judged against the distance's exact law.** The
  mean and covariance come from the same rows the distances are taken for, so
  a squared distance follows `(n−1)²/n · Beta(p/2, (n−p−1)/2)`, not χ²(p)
  (Gnanadesikan & Kettenring 1972; Phase I T²). The χ² threshold flagged far
  fewer points than its level said (normal data, n = 10, p = 2: 0.02 % of rows
  against the stated 2.5 % — exactly `P(Beta(1, 3.5) > 7.378/8.1)`), and with few rows it could exceed the largest possible
  distance, `(n−1)²/n`, so no point could be flagged at all (p = 2, n = 6).
  `threshold` is now the scaled Beta quantile; it meets χ² as n grows.

### Changed

- **Breaking:** a statistic the data does not define is absent rather than
  NaN. `NumericProfile`'s statistics are `Option<f64>` in Rust; `describe`'s
  `numeric` fields are `number | undefined` (they were declared `number` and
  came back as `NaN` — skewness of two values, standard deviation of one);
  .NET `ColumnSummary.Mean` / `StdDev` / `Min` / `Max` are `double?`, `null`
  for a non-numeric column as well. The C struct keeps NaN and documents when.
  The README lists the conditions. A column with no valid values has no
  `true_ratio`, `mode_ratio` or `mean_length` either (they were `0`) — an
  all-missing boolean column is no longer flagged `Imbalanced`.
- **Breaking:** the option is `quantile` (Rust `MahalanobisConfig::quantile`,
  .NET `Mahalanobis(data, quantile)`, C `insight_mahalanobis(…, quantile, …)`
  and the refusal's `parameter`); `chi2_quantile` named a law no longer used.
- **Breaking:** Mahalanobis needs `columns + 2` rows (`insufficient_data`,
  `min` = p + 2): with `p + 1` every row lies at the same distance and none can
  stand out. The C entry point's own free-text check for `n > p` is gone; the
  refusal is the structured one every transport gives.

## [0.33.0] - 2026-10-16

### Added

- `codes()` (WebAssembly): every refusal `code` the package throws, with the
  fields that can come with it -- `{ refusals: [{ code, fields }], violations:
  [] }`, the shape every engine package shares -- built from the table the
  refusals are built from, so a caller that translates codes can check its list
  against the package's. The same catalog over the C ABI (`insight_codes()`)
  and in .NET (`InsightClient.GetCodes()` → `Codes(Refusals, Violations)`).

### Fixed

- The README lists `csv_parse`, `invalid_input` and `internal`, which the
  package throws; a test keeps the table and `codes()` equal.

## [0.32.2] - 2026-10-15

### Changed

- Built on `u-analytics` 0.24. Nothing this crate exposes changes: the fields
  added there (capability and Weibull intervals) are not part of this crate's
  surface.

## [0.32.1] - 2026-10-15

### Changed

- Built on `u-analytics` 0.23. Nothing this crate exposes changes: its control-chart
  run-test defaults, which changed there, are not part of this crate's surface.

## [0.32.0] - 2026-10-14

### Fixed

- Building the crate no longer writes `include/u_insight.h` into its own
  source directory (a read-only or vendored copy of the crate included); the
  generated header goes to `OUT_DIR` only, and a test compares it with the
  committed header.

### Changed

- **Breaking (.NET `UInsight`):** `InsightException` names its members the way the other
  .NET bindings' exceptions do — `Status` is the native status (was `ErrorCode`),
  `ErrorCode` the error body's `code` (was `Reason`), and `Parameter` / `Index`
  come from the body (`Index` is new; `Category` is unchanged). Migrate: `ex.ErrorCode` → `ex.Status`, `ex.Reason` → `ex.ErrorCode`.

## [0.31.0] - 2026-10-13

### Changed

- **Breaking:** options that reached the analysis without a check are refused
  outside the interval their comparison reads, as `parameter_out_of_range`
  (`InsightError::ParameterOutOfRange`) with the bounds and `got`; a NaN or
  infinite one is `value_not_finite`. Each value refused now used to give a
  result that could not mean anything:
  - LOF `threshold` (WebAssembly `lof`, C ABI `insight_lof`): a finite number
    `> 0` (`exclusive_min: 0`). LOF scores are positive, so a threshold at or
    below 0 flagged every point.
  - `significance_level` of `distribution_analysis` (WebAssembly and
    `insight_distribution`), of ANOVA feature selection (WebAssembly
    `feature_importance` `anova`, `insight_anova_select`), and Grubbs' `alpha`:
    in (0, 1) (`exclusive_min: 0, exclusive_max: 1`).
  - VIF thresholds — `vif_analysis` `threshold` (WebAssembly `vif_diagnostic`
    `_threshold`) and `FeatureConfig::vif_threshold`: at least 1 (`min: 1`), the
    smallest VIF there is.
  - `FeatureConfig::variance_threshold` (`min: 0`) and
    `FeatureConfig::correlation_threshold` (`min: 0, max: 1`), and
    `CorrelationConfig::high_threshold` (`min: 0, max: 1`): a variance is never
    negative and |r| never leaves [0, 1].
  - K-Means and mini-batch K-Means `max_iter` (`min: 1`) and `tol` (`min: 0`).
    No iteration made no assignment at all.
  - `insight_profile_column` `col_idx` past the last column (`min: 0, max:
    <columns> - 1`); it was `invalid_input` with no fields.
- **Breaking:** `analysis::cramers_v` returns `Result<CramersVResult,
  InsightError>` instead of `Option`, so each reason a table cannot be read is
  its own refusal: `n_rows` / `n_cols` below 2 (`parameter_out_of_range`,
  `min: 2`), a negative frequency (`parameter_out_of_range`, `parameter`
  `table[i]`, `min: 0`), a NaN or infinity (`value_not_finite`, `table`,
  `index`), a table of the wrong length (`dimension_mismatch`), and a table
  with no observations or a row or column summing to 0 (`degenerate_data`,
  `table`). `insight_cramers_v` passes them on; it gave `analysis_failed` with
  no fields for all of them.
- **Breaking:** `distribution::grubbs_test` returns `Result<GrubbsResult,
  InsightError>` instead of `Option`: fewer than 3 values is
  `insufficient_data` (`data`, `min: 3`), a NaN or infinity `value_not_finite`
  (`data`, `index`), values that are all the same `degenerate_data` (`data`).
- The C ABI's zero-variance refusals name their input: `insight_kde` with an
  automatic bandwidth and `insight_mann_kendall`, on values that are all the
  same, are `degenerate_data` with `parameter: "data"` (they carried no field).

## [0.30.0] - 2026-10-13

Depends on u-numflow 0.11 and u-analytics 0.20. The .NET client is `UInsight` 0.30.0.

### Changed

- **Breaking:** a numeric option outside the interval it takes is
  `parameter_out_of_range` with its bounds and `got` (`InsightError::ParameterOutOfRange`
  in Rust, with `Bound` ends), on every transport — it was `invalid_option` with the
  interval only in the message. `kmeans` / mini-batch `k`, PCA `n_components`, LOF
  `k`, hierarchical `n_clusters`, isolation forest `n_estimators`, `n_bins`,
  `n_repeats`, `n_init`, `n_refs`, HDBSCAN `min_samples` (`min: 1`); DBSCAN `min_samples`, HDBSCAN
  `min_cluster_size`, `k_min` of `auto_kmeans` (`min: 2`); DBSCAN `epsilon`
  (`exclusive_min: 0`); hierarchical `distance_threshold` (`min: 0`); isolation
  forest `contamination` (`min: 0, max: 1`); Mahalanobis `chi2_quantile`
  (`exclusive_min: 0, exclusive_max: 1`); PCA `n_components` above the number of
  features (`min: 1, max: <features>`). In the C ABI, `insight_pelt` /
  `insight_pelt_multi` `penalty` (`min: 0`) and `min_segment_len` (`min: 2`), and
  `insight_kde` `bandwidth` (`exclusive_min: 0`, manual method) and `n_points`
  (`min: 2`). A NaN or infinite option is `value_not_finite`. Bounds and `got` are
  numbers with a fraction part in JSON (`1.0`), as the binding's own count refusals
  now are too: a negative count and `0` give the same `code`, `parameter` and
  bounds, `got` aside. `invalid_option` remains for options that contradict each
  other and for a limit the data exceeds (`max_points`).
- **Breaking:** an option that asks for more than the data holds is
  `insufficient_data` with `min` (the rows it needs) and `got` (the rows given):
  `kmeans` / mini-batch `k` or hierarchical `n_clusters` above the number of points,
  LOF `k` without `k + 1` points (`lof([[1]], { k: 1 })` was "k must be in 1..=0"),
  HDBSCAN `min_samples` above the number of points, a gap statistic `k_max` above
  it. `InsightError::InsufficientData` carries `parameter`, sent with `min` and
  `got`.
- **Breaking:** no points, no columns or no features is `empty_input`
  (`InsightError::EmptyInput`) with `parameter` — `kmeans([])` and `dbscan([])` were
  `degenerate_data`, LOF and Mahalanobis `insufficient_data`, `regression` with no
  predictors and the feature analyses with no features `invalid_option`. In the C
  ABI it is `INSIGHT_ERR_INVALID_INPUT`.
- **Breaking:** `correlation_matrix` (and `insight_correlation`) refuses fewer than
  3 rows as `insufficient_data` (`parameter: "data"`, `min: 3`, `got`) before
  computing anything — 2 rows came back as `degenerate_data` blaming constant
  columns, and the C ABI refused them as `invalid_input` with no fields. A constant
  column is `degenerate_data` naming it: `parameter: "data.<column>"`, in the C ABI
  by position (`data.1` for the second). `InsightError::DegenerateData` carries
  `parameter`. One column gives the 1 × 1 matrix `[1]` instead of a refusal.
- **Breaking:** an infinite value in a column given to the correlation, VIF,
  condition-number, regression or distribution analyses is `value_not_finite` at
  its `index`, not `degenerate_data`.
- **Breaking (C ABI):** an unknown `insight_correlation` or `insight_kde` `method` is
  `unknown_option` with `parameter: "method"`, `got` and `expected`; a `silhouette`
  label `≥ k` is `parameter_out_of_range` at its `index` (`min: 0, max: k - 1`);
  `insight_regression` with fewer than 3 points, `insight_mann_kendall` with fewer
  than 4 and `insight_estimate_period` with fewer than 8 are `insufficient_data`
  with `min` and `got`, a non-finite value in the last two `value_not_finite`.

- **Breaking:** a `spectral_residual` option outside its domain
  (`parameter_out_of_range`, on the WebAssembly `Error` and in the C error body)
  carries `got` and the bounds of the domain, which it previously left to the
  message: `min` / `max` for an inclusive bound and `exclusive_min` /
  `exclusive_max` for an exclusive one, each only on the side it applies to.
  `threshold` reports `exclusive_min: 0`, `sensitivity` `exclusive_min: 0,
  exclusive_max: 100`, `min_zscore` `min: 0`, `batch_size` `min: 12`, the window
  sizes `min: 1`. The .NET client's own `batch_size = 0` refusal carries `min: 12`
  and `got: 0` in `Details` likewise.
- **Breaking:** WebAssembly count options and arguments are read as whole numbers
  of either sign, so a negative count is `parameter_out_of_range` with `parameter`,
  `min` and `got` — `min` the least value the option takes, the bound a too-small
  positive count is held to — instead of `malformed_input`. This covers `kmeans`
  and `silhouette` `k`, PCA `n_components`, DBSCAN `min_samples`, hierarchical
  `n_clusters` / `max_points`, isolation forest `n_estimators` / `max_samples` /
  `seed`, LOF `k`, distribution `bins`, feature importance `n_repeats` / `seed` /
  `n_bins`, the `spectral_residual` window sizes and `batch_size` (the bounds
  u-analytics checks them against), and `silhouette` labels (refused at `index`
  with `min: 0, max: k - 1`, as a label `≥ k` is). A count with a fraction stays
  `malformed_input`, now naming it in `parameter` ("expected a whole number"); a NaN
  or ±Infinity `k` is `value_not_finite` (it was `malformed_input`).

### Fixed

- `distribution_analysis` refuses a fixed bin count of 0 as `parameter_out_of_range`
  (`parameter: "bins"`, `min: 1`), in Rust as through WebAssembly; it returned no
  histogram.
- `kmeans` with `n_init: 0` panicked; mini-batch k-means with `batch_size: 0` never
  moved a centroid. Both are refused as `parameter_out_of_range` (`min: 1`).
- A `_method` (`correlation_matrix`) or `_threshold` (`vif_diagnostic`) of the wrong
  type is `malformed_input`, as other type errors are, not `invalid_option`.

## [0.29.1] - 2026-10-08

The .NET client is `UInsight` 0.29.1.

### Fixed

- `UInsight` no longer ships `build/UInsight.targets`. It copied a native library into
  the build output chosen by the build machine's operating system, not its
  architecture: an Intel Mac received the arm64 library, and with 0.29.0 shipping
  `linux-arm64`, a Linux arm64 machine received the x64 one. NuGet's own
  `runtimes/<rid>/native` resolution places the right library, including for
  single-file publishing.
- `insight_version` (`InsightClient.GetVersion()`) reported `0.1.0` for every release;
  it reports the crate version.

## [0.29.0] - 2026-10-07

Depends on u-numflow 0.10 and u-analytics 0.19. The .NET client is `UInsight` 0.29.0.

### Added

- `UInsight` carries the native library for `linux-arm64` (glibc 2.39 or later).

### Changed

- **Breaking:** `InsightError::DimensionMismatch` carries `index` — the position of the
  row or column whose length differs, `None` when two inputs disagree — and the
  refusal reports it as `index` beside `expected` and `got`.
- **Breaking:** a NaN or infinity reaching clustering, PCA, isolation forest, LOF,
  Mahalanobis or feature importance is `InsightError::ValueNotFinite` at its cell
  (`data[i]`, index `j`; `features[i]` for feature importance), reported as
  `value_not_finite` with `parameter` and `index`. It was `DegenerateData` with the
  position only in the message.
- A non-numeric entry in a column is refused with its `index`; a `hierarchical` config
  with both `n_clusters` and `distance_threshold` names `config.distance_threshold` as
  the `parameter` instead of `config`.
- `UInsight` is marked `IsAotCompatible`: the trimming and NativeAOT analyzers run on
  every build and any finding fails it, so the package stays usable in trimmed and
  NativeAOT applications.

## [0.28.0] - 2026-10-07

Depends on u-analytics 0.19. The .NET client is `UInsight` 0.28.0.

### Changed

- **Breaking:** distribution fitting (`fit_distributions`, `distribution_analysis`
  with `fit_distributions`) ranks the continuous families that apply -- Normal;
  Exponential, Gamma, LogNormal and Weibull for positive data; Beta for data in
  (0, 1) -- and no longer Poisson, whose probability mass is not comparable to a
  density by AIC (the ranking used to move with the unit of measurement).

### Fixed

- WebAssembly: a value of the wrong type inside an argument -- a `null` or a
  string where a number belongs (a cell of `data`), or a missing field -- is refused as
  `malformed_input` with `parameter` naming the field and `index` its position in
  its array. It named only the argument ("invalid type: null, expected f64"),
  so a caller could not say which row was wrong.

## [0.27.0] - 2026-10-07

Depends on u-numflow 0.9 and u-analytics 0.18. `UInsight` 0.27.0 carries the same native library.

### Removed

- **Breaking:** the SPC control charts, process capability, sigma ↔ PPM and
  Weibull reliability functions — 27 C ABI functions, their 11 `#[repr(C)]`
  structs, and the matching `UInsight` methods and result types. They were
  copies of the `u-analytics` crate's functions over a second set of C
  structs, and had already fallen behind it (no Phase II limits, no per-point
  `z`, refusals as bare status codes). Use `UAnalytics` (or `u-analytics`
  directly, or `@iyulab/u-analytics`):

  | `UInsight` | `UAnalytics` |
  |---|---|
  | `XBarRChart` / `XBarSChart` / `IndividualMrChart` | `XbarRChart` / `XbarSChart` / `ImrChart` |
  | `PChart` · `NpChart` · `CChart` · `UChart` | same names |
  | `LaneyPChart` · `LaneyUChart` · `GChart` · `TChart` | same names |
  | `ProcessCapability` · `BoxCoxCapability` · `PercentileCapability` | same names |
  | `SigmaToPpm` · `PpmToSigma` | same names (`PpmToSigma` throws instead of returning `null`) |
  | `WeibullMle` · `WeibullMrr` | same names |
  | `WeibullReliability` · `WeibullHazardRate` · `WeibullMtbf` · `WeibullBLife` · `WeibullTimeToReliability` | `WeibullReliability(shape, scale, times, fractionsFailed)` — `mtbf`, `reliability` and `hazard_rate` at each time, `b_life` at each fraction; the time to reliability `p` is the B-life at `1 − p` |

  `UAnalytics` returns `JsonElement` results in the WebAssembly binding's
  shape and raises `AnalyticsException` with `Reason`, `Parameter` and
  `Details`.

## [0.26.1] - 2026-10-04

### Changed

- Depends on u-numflow 0.8 and u-analytics 0.17. `UInsight` 0.26.1 carries the same native library.


## [0.26.0] - 2026-10-03

### Added

- `InsightError::ValueNotFinite { column, index }` (code `value_not_finite`).

### Fixed

Refusals where the analysis used to change the request without a word:

- **Breaking:** `gap_statistic` refuses `k_max` above the number of points and
  `n_refs = 0`, and fails when a clustering fails (non-finite data, for one).
  It used to lower `k_max`, raise `n_refs` to 1, skip the k that failed and
  could return a `best_k` it had never evaluated.
- **Breaking:** `permutation_importance` refuses `n_repeats = 0` and a target
  with NaN (`MissingValues`, column `target`) or infinity (`ValueNotFinite`).
  A NaN target made every importance 0; an infinite feature value is refused
  too.
- **Breaking:** `lof` refuses `k = 0` and `k` above `n - 1`; it used to lower
  or raise it.
- **Breaking:** `detect_outliers` and `detect_outliers_slice` return `None` for
  fewer than 3 values, as `detect_outliers` was documented to; they returned
  "0 outliers" with NaN fences. WASM `detect_univariate_outliers` reports it
  as `insufficient_data` (`min` 3).
- `isolation_forest` with `contamination = 0` flags nothing; at least one
  point (and its ties) used to be flagged.
- `mutual_info_classif` refuses `n_bins = Some(0)`, which used to underflow.
- WASM `feature_importance` (`anova`, `mutual_info`) refuses a target value
  that is not a whole number ≥ 0 (`not_a_class_label`, `index`, `got`); 1.7
  and -2 used to become classes 1 and 0.
- WASM `hierarchical` refuses `n_clusters` and `distance_threshold` together
  (`invalid_option`); the threshold used to be dropped.
- WASM `kmeans` and `silhouette` refuse a `k` that is not a whole number ≥ 0
  (`malformed_input`); wasm-bindgen converted 2.9 to 2 and -1 to 4294967295.

## [0.25.0] - 2026-10-03

### Added

- C ABI `insight_last_error_json`: the last refusal as
  `{"error", "code", ...fields}` — the same `code` and fields the WebAssembly
  binding puts on its `Error` (`parameter`, `index`, `min`, `got`, `column`,
  ...). Every refusal across the C ABI now carries a `code`; the analyses'
  errors carry their specific one and fields, the rest the code of their
  category. The two transports read one mapping, so they cannot drift.
- .NET `InsightException.Reason` and `InsightException.Details` read that body.

### Changed

- C ABI: a CSV or JSON parse failure reports the parser's own message
  (`CSV parse error at line N: ...`) rather than a second prefix around it.

### Fixed

- WASM: a NaN or ±Infinity anywhere in an argument is refused with
  `value_not_finite`, with `parameter` the path to it and `index` its position
  in that array. JSON has no such numbers, so it used to reach the wire schema
  as `null` and be refused as `malformed_input` ("invalid type: null, expected
  f64") — the wrong reason, and the library's own non-finite checks behind the
  binding could not be reached.
- WASM `describe` reads NaN as a missing value, like `null` — as it already
  did, now on purpose and documented; ±Infinity is refused.

## [0.24.0] - 2026-09-30

### Changed

- C# `UInsight` 0.24.0 (lockstep; its C# surface is unchanged).
- Depends on u-numflow 0.7 and u-analytics 0.16.

- **Breaking:** the WebAssembly functions throw an `Error` carrying a stable
  `code` and the values behind it instead of a bare string: `unknown_option`
  (`parameter`, `got`, `expected`) for a misspelt `linkage`, `method`,
  `bin_method` or `_method`; `insufficient_data` (`min`, `got`);
  `value_not_finite` (`parameter`, `index`); `parameter_out_of_range`;
  `dimension_mismatch`; `empty_input`; and one code per `InsightError`
  variant. `err.message` reads as before, but `String(err)` now starts with
  `Error: `. The README lists every code and its fields. The C library and the
  .NET binding are unchanged.

- The README says a browser without a bundler is not supported (the package
  loads its `.wasm` through an ES module import, which browsers refuse), instead
  of listing only the environments that work.

## [0.23.1] - 2026-09-30

C# `UInsight` NuGet **0.23.1** (lockstep).

### Changed

- The publishing workflow runs the README's JavaScript examples against the
  built package before it publishes, so an example that throws is caught
  before a reader copies it.

### Fixed

- **HDBSCAN refuses `min_samples` above the number of points, and returns all
  noise when `min_cluster_size` exceeds it.** A core distance is the distance
  to the `min_samples`-th neighbour, which does not exist with fewer points;
  and no cluster can reach a minimum size larger than the data. Both used to
  come back as a single cluster holding every point, with membership
  probability 0. `min_samples` defaults to `min_cluster_size`, so an oversized
  cluster size with no explicit `min_samples` is now refused, naming
  `min_samples` (as scikit-learn does).
- The README's JavaScript example imported a default `init` and called
  `await init()`. This package has no default export -- it initialises when it
  is imported, in Node and in bundlers alike -- so the example threw
  `init is not a function` on its first line. It now imports the functions
  directly.
- Two diagrams in the README were fenced without a language, so the
  doc-tests read them as Rust; they are now marked as text.
  The README's Rust examples are now compiled and run with the doc-tests,
  so an example that stops matching the API fails CI.

## [0.23.0] - 2026-09-29

### Changed

- **Every exported WASM function declares its parameter types.** Inputs were
  typed `any`, so a misspelt option, a field a configuration does not have, or
  a flat array where a matrix belongs compiled. Configurations are declared
  from the structs the binding deserialises (`HierarchicalConfigDto`,
  `IsolationForestConfigDto`, `FeatureImportanceInputDto`, ...; fields with a
  default are optional, and an optional number accepts `null`); option names
  are unions of the values accepted (`linkage`, `bin_method`, the
  feature-importance and outlier `method`); column-major inputs are
  `DescribeInput`, `CorrelationInput`, `VifInput` or
  `Record<string, number[]>`. **TypeScript code that passed a wrong shape now
  fails to compile**; the runtime path is unchanged.
- The publishing workflow now also fails if an exported function takes a
  parameter typed `any` (`check-typed-dts.sh`).
- **WebAssembly: `pca(data, config)` takes `{ n_components, auto_scale? }`
  and standardises by default.** `pca(data, n_components)` could only run
  covariance PCA, so a column in large units took the leading components and
  `stds` were always 1. The C ABI and C# already exposed the choice (C#
  defaults to standardised); WebAssembly now does too, with the same default.
  Pass `auto_scale: false` for the previous results; `pca(data, 3)` is refused.
- **K-means and HDBSCAN number clusters by first appearance**, as DBSCAN and
  hierarchical clustering already did: the first point is in cluster 0, the
  first point outside it in cluster 1, and so on. K-means numbered clusters
  in its internal order (which changed with the seed), and HDBSCAN by
  condensed-tree node, so the same group got a different number depending on
  the method. `centroids` and `cluster_sizes` follow the new numbering; WCSS
  and the grouping itself are unchanged (Rust, C ABI, C# and WebAssembly).
- **C#: `Hierarchical` takes a `Linkage` and `Pelt`/`PeltMulti` take a
  `PeltCost` instead of a `uint` code.** The codes were easy to get wrong —
  `0` is single linkage, not Ward — and the compiler could not help. Callers
  write `Linkage.Ward` or `PeltCost.Normal`; code passing a number no longer
  compiles. The C ABI names the same values as `INSIGHT_LINKAGE_SINGLE`..`_WARD`
  and `INSIGHT_PELT_COST_L2`/`_NORMAL` (values unchanged).

### Fixed

- **Permutation importance no longer changes when a feature is renamed or
  reordered.** All features drew their shuffles from one random stream, in
  the order the features were given (in WebAssembly, alphabetical by name), so
  a feature's score depended on how many features came before it — renaming a
  column moved another column's score by more than its own `std_dev`. Every
  feature now replays the same seeded sequence of shuffles, as scikit-learn
  does. **Scores for a given seed change** (C ABI, C# and WebAssembly alike).
- **An unknown option name is refused instead of being read as the default.**
  In WebAssembly, `hierarchical` ran Ward linkage for any `linkage` it did not
  know (`"centroid"` clustered as Ward), `distribution_analysis` used
  Freedman-Diaconis for any `bin_method`, and `feature_importance` ran
  permutation importance for any `method` (`"mutual-info"` returned
  permutation scores labelled `"permutation"`). A `_method` that is not a
  string and a `_threshold` that is not a number were likewise replaced by
  `"pearson"` and 10. Each is now an error naming the parameter. Across the C
  ABI (and so C# `Hierarchical`), a `linkage` above 3 ran Ward; it now returns
  `INSIGHT_ERR_INVALID_PARAM` with `insight_last_error_parameter()` =
  `"linkage"`. An unknown PELT `cost` was already refused but did not name the
  parameter; `insight_last_error_parameter()` now reports `"cost"`.

## [0.22.0] - 2026-09-25

Requires `u-numflow` 0.6.3 (`chi_squared_quantile`). `UInsight` NuGet 0.22.0 (lockstep).

### Added

- `insight_last_error_parameter()` (C ABI) and `InsightException.Parameter`
  (C#): the name of the argument or option an `INSIGHT_ERR_INVALID_PARAM`
  error is about -- `chi2_quantile`, or a spectral residual option such as
  `threshold` or `batch_size` -- and null otherwise. The core already carried
  the name; across the C ABI only the message survived, so a caller with its
  own option names had to parse the message, or restate the rules, to tell
  its user which setting to change.

### Fixed

- `insight_spectral_residual` reported every failure as
  `INSIGHT_ERR_INVALID_PARAM`. Too short a series is now
  `INSIGHT_ERR_INSUFFICIENT_DATA` and a non-finite value
  `INSIGHT_ERR_INVALID_INPUT`, so C#'s `Category` says `InsufficientData` /
  `InvalidInput` instead of `InvalidParameter`.
- C#: `SpectralResidualOptions { BatchSize = 0 }` ran as a single batch. The C
  struct spells "no batch size" as 0, so the explicit 0 was indistinguishable
  from leaving it unset; `SpectralResidual` now refuses it
  (`InvalidParameter`, `Parameter` = `batch_size`) -- leave it `null` for one
  batch.

- **The Mahalanobis outlier threshold is the exact chi-squared quantile.** It
  was the Wilson-Hilferty cube-root approximation, which is off most where
  exploratory data sits -- one or two variables: 1.9 % low at the default
  0.975 (too many points flagged) and 3.0 % high at 0.999 (too few). The
  threshold now comes from the chi-squared quantile in `u-numflow`, and
  `threshold` values change for small dimension counts.
- **A `chi2_quantile` outside (0, 1) is refused** with `InvalidParameter`.
  The core computed a NaN threshold that no distance exceeds and reported no
  outliers; the C FFI (and so the C# `Mahalanobis`) silently replaced the value
  with 0.975. Both now return the error (`INSIGHT_ERR_INVALID_PARAM` across the
  C ABI, `InsightException` in C#).

## [0.21.0] - 2026-09-20

### Added

- **Every exported WASM function declares its return type.** All 17 were
  `(data: any, config: any) => any`, with the output's field *names* in the doc
  comment above and the element types only in the README. A consumer read
  `anomalies` as a list of indices where it is a per-point boolean mask,
  wrote `as WasmAnomalyResult`, and shipped a panel that printed the same
  subgroup twelve times and a chart overlay that silently drew nothing. `as`
  is the only thing that can be written against `any`, and it is exactly the
  construct that silences this.

  The declarations are derived from the structs the binding already
  serialises, so there is no second copy to drift: `tsify` emits the interface
  and `unchecked_return_type` names it in the signature. The runtime path is
  unchanged -- same serializer, same bytes. An optional field is declared
  `T | undefined`, which is what the binding sends.

  A publish-path check (`scripts/check-typed-dts.sh`) fails the release if any
  exported function returns `any`. It runs before publishing rather than
  beside it in CI, because the two run on the same push.

  Inputs remain `any`; they are validated at the boundary.


- **A scored point says whether it sits near a batch boundary** -- `near_edge`
  on the C record, the WASM object and `SrPoint.NearEdge` in C#. The transform
  appends five points before running and is circular, so its boundary handling
  moves the saliency of the five points at *either* end of a batch about eight
  times as much as the middle. A lone flag there can now be told from a
  detection in the body of the series. It marks a position, not a verdict.

  The C struct `CSrPoint` gains a trailing `bool`, so a caller that mirrors the
  layout has to add the field.

### Changed

- **A refused `spectral_residual` reports the one condition that failed.**
  Both the C entry point and the WASM binding answered every rejected option
  with the same sentence listing all of the rules, so a consumer could not tell
  a caller which setting to change and validated the options itself instead.
  The message now names the option and what it has to satisfy -- `threshold
  must be a finite number > 0` -- or states the shortfall in observations, or
  the position of the first non-finite value.

### Fixed

- **`estimate_period` landed below the true period when the series was not a
  whole number of cycles long** -- 63 over 300 observations came back as 60.
  Carried from `u-analytics`, which selected the autocorrelation hill on the
  biased estimator; its monotone shrinkage tilted the choice toward shorter
  lags. A candidate's `acf` is now the bias-corrected value it was judged on,
  so it is comparable against the `acf_threshold` shipped beside it.

## [0.20.1] - 2026-09-16

No change to this library. 0.20.0 was accepted by nuget.org but never became
installable: the feed reports the version as already present, while every read
path -- the flat container, the search index, the registration index and the
package page -- says it is not there, so a restore of `UInsight` 0.20.0 fails
with NU1102 and resolves no higher than 0.19.0. The version cannot be pushed
again, so this release carries the same code under a version that consumers can
actually resolve. crates.io and npm are republished with it to keep the three
channels on one version.

## [0.20.0] - 2026-09-16

### Fixed

- **`distribution::jarque_bera` inherits a corrected statistic and p-value**
  (`u-analytics` `jarque_bera_test`): the moment form Jarque & Bera (1987)
  define rather than the bias-adjusted estimators, and a p-value that stays a
  number in the tail. The statistic changes for every sample; on a 20-point
  sample it moves from 7.498 to 5.564. Requires `u-analytics` 0.13. No API
  change here.

## [0.19.0] - 2026-09-15

Requires `u-analytics` 0.12 and `u-numflow` 0.6. `UInsight` NuGet **0.19.0** (lockstep).

### Changed (breaking)

- **`insight_boxcox_capability` takes the λ search range and reports when the
  search hit it.** Two parameters, `lambda_min` / `lambda_max`, follow `lsl`
  (`NaN` for both → the default `[-5, 5]`); `CBoxCoxCapabilityResult` gains a
  trailing `uint8_t lambda_at_bound`. Previously λ was searched over `[-2, 2]`
  only, and a maximum beyond it came back as `±1.9999996` with nothing to tell
  it from an interior estimate.
- Specification limits are optional: with neither, λ is estimated and every
  index is `NaN`.
- C#: `InsightClient.BoxCoxCapability(data, usl, lsl, lambdaRange)` —
  `BoxCoxCapabilityResult.LambdaAtBound`, and `Indices` is `null` without limits.

### Changed

- Normal tail probabilities throughout (Anderson-Darling, rank-test p-values,
  sigma level ↔ PPM) follow the tail-precise normal functions of the analytics
  layer; returned values change in their trailing digits.

## [0.18.0] - 2026-09-13

### Added

- **Time-series primitives on every transport.** `insight_estimate_period`
  (with `insight_free_period_estimate`) returns the dominant period of a
  univariate series by AutoPeriod — permutation-thresholded periodogram
  peaks refined on the autocorrelation function, deterministic for a series
  — as a `CPeriodEstimate` whose `period` is 0 when nothing is periodic and
  whose candidates list every validated period. `insight_spectral_residual`
  (with `insight_free_spectral_residual_result`, and a null-able
  `CSpectralResidualOptions` for the defaults of Ren et al. 2019) scores every
  point by spectral residual saliency, with an expected value and a coverage
  band per point. C# `EstimatePeriod` and `SpectralResidual(data, options?)`
  with `PeriodEstimate`, `SpectralResidualOptions`, `SrPoint` and
  `SpectralResidualResult`; WASM `estimate_period` and `spectral_residual`
  with the same JSON shapes as `@iyulab/u-analytics`. Both are pure Rust: no
  native math library is required on any platform.

### Changed

- **`u-analytics` is now required at 0.11 and `u-numflow` at 0.5** — the
  versions that carry `seasonality`, `detection::SpectralResidual` and
  `fourier`.

## [0.17.0] - 2026-09-12

### Changed

- **`u-analytics` is now required at 0.10.** Its C FFI and WASM binding share
  one JSON contract from that version, and `boxcox_capability` and
  `compute_overall` report long-term indices only; the two entries below are
  this crate's side of those changes.
- **`insight_process_capability` no longer reports short-term indices when
  `sigma_within` is `NaN`.** It used the overall sigma for both roles and
  documented the result -- "Cp == Pp and Cpk == Ppk" -- which is a long-term
  number under a short-term name. Without a within sigma `cp`, `cpk`, `cpu`,
  `cpl` and `std_dev_within` are now `NaN` (the C# `CapabilityIndices` maps
  them to `null`; `StdDevWithin` becomes `double?`), and only the long-term
  indices are reported. Callers with individual observations get the
  short-term indices by estimating the within sigma from a control chart
  (`insight_imr_chart` returns it) and passing it explicitly. **Breaking**
  for callers reading those fields without supplying `sigma_within`; the
  values they were reading were `pp`/`ppk`. Comes with **`u-analytics` 0.10**,
  which makes the same change in the crate's `compute_overall`.
- **`CVariablesChartResult` carries `sigma_hat`** -- the within sigma the
  variation chart estimates (`R-bar / d2`, `S-bar / c4`, `MR-bar / d2`), NaN
  when it could not -- and the C# `VariablesChartResult` exposes it as
  `SigmaHat`. This is what makes the capability change above whole: the
  short-term indices need a within sigma, and the charts already had it but
  did not hand it out, so a caller would have had to rebuild the estimate
  from the MR center line by hand. A test pins that feeding the I-MR chart's
  `sigma_hat` into `insight_process_capability` yields `cp` from that sigma.
  **Breaking** for C callers laying out the struct themselves (one field
  added before `in_control`); the C# binding moves in lockstep.

- `insight_boxcox_capability` now returns `NaN` for `cp`, `cpk`, `cpu` and
  `cpl`. The upstream analysis stopped reporting short-term indices on the
  Box-Cox path, where they were being computed from the overall sigma and so
  equalled `pp`/`ppk` for every input. The long-term indices are unaffected.
  Comes with `u-analytics` 0.10.


## [0.16.0] - 2026-09-12

### Changed

- **`u-analytics` is now required at 0.9.** The control charts reached through
  the C FFI take subgroup sizes up to 25, not 10. The range is u-analytics' own,
  and a size outside it is rejected with that range in the message; this crate
  no longer restates a bound of its own, which had fallen behind.
- **Breaking (C FFI):** the chart entry points reject a row the chart cannot
  use -- a non-finite value, a subgroup with nothing inspected or more
  defectives than inspected, `units_inspected` that is not positive -- with
  `INSIGHT_ERR_INVALID_PARAM` and its index. They used to skip it
  (`insight_p_chart` and `insight_np_chart` documented doing so). The chart
  points carry no index, so every point after a skipped row was out of line
  with its input.
- **Breaking (C FFI):** `insight_process_capability` reports `cpm` as NaN when
  `target` is NaN. It used to measure Cpm against the specification midpoint;
  u-analytics 0.9 computes Cpm only against a declared target, from the spread
  of the data about it rather than from the within sigma. Pass the midpoint as
  `target` if that is the target.

### Fixed

- `insight_laney_p_chart` could return a chart with every limit NaN -- which
  reads as in control, because no comparison with NaN is true -- when one
  subgroup had a sample size of zero. u-analytics 0.9 refuses such a subgroup,
  and this entry point now names it.

## [0.15.0] - 2026-09-10

### Changed

- Track `u-analytics` 0.8: its WebAssembly capability binding changed shape and
  its control charts now expose the within-subgroup sigma they already computed.
  Nothing in this crate's own surface changes -- the dependency's Rust API is
  additive -- but a caret pin cannot cross a 0.x minor, so the version moves with
  it rather than silently holding an older snapshot.

## [0.14.0] - 2026-09-07

### Added

- **`insight_mann_kendall`**: Mann-Kendall non-parametric trend test with
  Sen's slope estimator (FFI + C# `InsightClient.MannKendall`). Exposes
  `u-analytics::testing::mann_kendall_test`.
- **`insight_kde`** / **`insight_free_kde_result`**: Gaussian kernel density
  estimation with Silverman/Scott/manual bandwidth selection (FFI + C#
  `InsightClient.Kde`). Exposes `u-analytics::distribution::kde`.
- **`insight_xbar_r_chart`**, **`insight_xbar_s_chart`**,
  **`insight_individual_mr_chart`**, **`insight_free_variables_chart_result`**:
  SPC variables control charts (X-bar-R, X-bar-S, Individual-MR) with
  Nelson-rule violation detection, exposed as bit flags per point (FFI + C#
  `InsightClient.XBarRChart` / `XBarSChart` / `IndividualMrChart`). Exposes
  `u-analytics::spc::{XBarRChart, XBarSChart, IndividualMRChart}`.
- **`insight_p_chart`**, **`insight_np_chart`**, **`insight_c_chart`**,
  **`insight_u_chart`**, **`insight_free_attribute_chart_result`**: SPC
  attributes control charts (proportion/count/defect-rate) with per-point
  control limits (FFI + C# `InsightClient.PChart` / `NpChart` / `CChart` /
  `UChart`). Exposes `u-analytics::spc::{PChart, NPChart, CChart, UChart}`.
- **`insight_laney_p_chart`**, **`insight_laney_u_chart`**,
  **`insight_free_laney_chart_result`**: overdispersion-adjusted P'/U'
  charts (FFI + C# `InsightClient.LaneyPChart` / `LaneyUChart`).
- **`insight_g_chart`**, **`insight_t_chart`**,
  **`insight_free_rare_event_chart_result`**: rare-event control charts
  (geometric/exponential distributions) (FFI + C# `InsightClient.GChart` /
  `TChart`). Exposes `u-analytics::spc::{laney_p_chart, laney_u_chart,
  g_chart, t_chart}`.

SPC control charts are now fully exposed.
- **`insight_process_capability`**: standard capability indices
  (Cp/Cpk/Pp/Ppk/Cpm) (FFI + C# `InsightClient.ProcessCapability`).
- **`insight_boxcox_capability`**: non-normal process capability via
  Box-Cox transformation (FFI + C# `InsightClient.BoxCoxCapability`).
- **`insight_percentile_capability`**: percentile-based (ISO 22514-2)
  process capability (FFI + C# `InsightClient.PercentileCapability`).
- **`insight_sigma_to_ppm`** / **`insight_ppm_to_sigma`**: sigma quality
  level <-> PPM defect rate conversions (FFI + C# `InsightClient.SigmaToPpm`
  / `PpmToSigma`). Exposes `u-analytics::capability::*`.

Process capability indices are now fully exposed.
- **`insight_weibull_mle`** / **`insight_weibull_mrr`**: Weibull parameter
  fitting via Maximum Likelihood Estimation and Median Rank Regression
  (FFI + C# `InsightClient.WeibullMle` / `WeibullMrr`).
- **`insight_weibull_reliability`**, **`insight_weibull_hazard_rate`**,
  **`insight_weibull_mtbf`**, **`insight_weibull_time_to_reliability`**,
  **`insight_weibull_b_life`**: Weibull reliability analysis — survival
  function, hazard rate, MTBF, and B-life (FFI + C#
  `InsightClient.Weibull*`). Exposes `u-analytics::weibull::*`.

**All 5 originally planned `u-analytics` domains are now exposed through
this crate's FFI**: Mann-Kendall, KDE, SPC control charts, process
capability, and Weibull reliability.

### Changed

- **`rand` has been dropped** rather than updated. The dependency was declared
  but never used — a pin's presence is not evidence of use — so the 0.9-to-0.10
  ecosystem migration removed it here instead of bumping it.
- **`u-analytics` is now required at 0.7 and `u-numflow` at 0.4** (previously 0.6
  and 0.3), following those crates' own releases.
- **The minimum supported Rust version is now declared as 1.85** and is verified
  by building on that exact toolchain; 1.84 and below fail. The crate previously
  declared no `rust-version` at all.

## [0.13.0] - 2026-07-07

### Changed

- **The package now declares `rust-version = "1.85"`.** This was previously
  undeclared, so a toolchain too old to build the crate failed somewhere inside
  a dependency instead of reporting the requirement. The value is verified by
  building on that exact toolchain.
- **The `rand` dependency has been dropped.** It was declared but never used —
  the sampling this crate performs runs on its own linear congruential
  generator. Nothing in the public surface changes; builds pull one fewer
  dependency tree.
- **`getrandom` is now 0.4** on WebAssembly targets, reaching the browser
  entropy source through its `wasm_js` crate feature alone.
- **`hierarchical` is now O(n²) instead of O(n³)** (all bindings). The merge
  phase rescanned every active pair each step, so on normal dataset sizes it
  froze the calling thread — ~1.4 s at n=2000, ~7.5 s at n=3000, ~12.5 s at
  n=4000 — blocking the browser main thread (an effective DoS on ordinary
  input). Replaced the naive min-scan with the nearest-neighbor-chain algorithm
  (valid for all supported reducible linkages: single/complete/average/Ward);
  measured n=4000 drops from ~12.5 s to ~66 ms (~190×), with clean O(n²)
  scaling. Output is unchanged for inputs in general position (verified against
  a brute-force reference across every linkage); for tied distances the `merges`
  array *ordering* may differ, but the tree and flat labels are equivalent.

### Added

- **`max_points` memory guard for `hierarchical`.** Because the O(n²) rewrite
  makes time cheap, the O(n²) distance matrix is now the binding constraint;
  inputs larger than `max_points` are rejected with a clear error (stating the
  count, the limit, and the estimated matrix size) before allocating. Exposed in
  the WASM config (`max_points?: number`); the Rust/WASM default is `10000`
  (≈400 MB matrix), `0` disables it. The C-FFI keeps prior *unlimited* behavior
  (its ABI has no override, so the guard is not imposed on native callers) — a
  pure speedup with no new rejection. Only crates.io + npm ship in this release;
  the C#/NuGet package (independent version track) is unchanged.

## [0.12.2] - 2026-07-05

### Fixed

- npm: expose the `./package.json` subpath in the `exports` map so tools
  that `require('<pkg>/package.json')` (license scanners, version
  reporters) keep working alongside the conditional exports introduced in
  the previous release (`ERR_PACKAGE_PATH_NOT_EXPORTED`).

## [0.12.1] - 2026-07-05

### Fixed

- **npm packaging — Node-compatible entry.** The npm package previously
  shipped only the wasm-bindgen *bundler*-target output, whose static
  `.wasm` import fails on Node's CJS path (`tsx`/`ts-node` in non-ESM
  packages) with an opaque `SyntaxError: Invalid or unexpected token`.
  The package now additionally ships the *nodejs*-target CJS glue under
  `node/` and routes Node consumers to it via a conditional `exports`
  map (`node` → CJS with filesystem wasm loading, `default` → bundler
  ESM). `require()`, native ESM `import`, and CJS TS runners all work
  without loader hooks. A pre-publish smoke test (CJS `require` + ESM
  `import`) now guards this path in CI. Rust API unchanged.

### Changed

- `u-numflow` dependency `^0.2` → `^0.3` (compatible; 0.3.0 publishes the
  previously-unreleased `wasm` feature and input-validation hardening —
  no API used by this crate changed).


## [0.12.0] - 2026-06-12

### Changed — BREAKING (WASM)

- WASM config/input objects (`dbscan`, `hierarchical`, `isolation_forest`,
  `lof`, `distribution_analysis`, `regression`, `feature_importance`,
  `detect_univariate_outliers`) now **reject unknown keys** with an explicit
  `unknown field` error instead of silently ignoring them
  (`serde(deny_unknown_fields)`). This is the guard for the defect class where
  a config typo (e.g. `fit` instead of `fit_distributions`) silently disabled
  a feature. Column-major *data* maps (`describe`, `correlation_matrix`,
  `predictors`/`features` values) are unaffected — column names stay free-form.

### Changed

- Dependency: `u-analytics` `^0.5` → `^0.6`.

## [0.11.0] - 2026-06-11

### Added

- WASM `distribution_analysis` config gains optional `bins` (integer >= 1):
  explicit histogram bin count. When set it takes precedence over
  `bin_method`, and the histogram `method` field echoes `"Fixed(n)"`.
- Core: `distribution::BinMethod::Fixed(usize)` (mirrors u-analytics 0.5.0).

### Changed

- Dependency: `u-analytics` `^0.4` → `^0.5`.
- Adding a variant to the public `BinMethod` enum breaks exhaustive `match`
  expressions in Rust consumers (WASM/FFI consumers unaffected).

## [0.10.1] - 2026-06-10

### Changed

- WASM: dropped legacy `*_json` parameter-name suffixes from 16 exported
  functions — they take native JS objects/arrays, and JSON-string arguments
  are now rejected early with a descriptive error. C header (FFI) unchanged.

## Earlier releases

- 0.10.0 — 2026-04-30
- 0.9.1 — 2026-04-29
- 0.9.0 — 2026-04-28
- 0.8.1 — 2026-04-28
- 0.8.0 — 2026-04-27
- 0.7.0 — 2026-04-03
- 0.6.0 — 2026-03-23
