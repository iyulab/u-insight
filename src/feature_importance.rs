//! Feature importance analysis and selection.
//!
//! Provides tools for understanding feature relevance and detecting
//! multicollinearity in clean numeric datasets.
//!
//! - **Variance threshold**: filters near-constant features
//! - **Correlation filter**: detects highly correlated feature pairs
//! - **VIF (Variance Inflation Factor)**: multicollinearity detection
//! - **Condition number**: overall collinearity diagnostic
//! - **Feature ranking**: composite importance score
//!
//! All functions operate on the Analysis layer (clean data, no NaN/Inf).
//!
//! # Example
//!
//! ```
//! use u_insight::feature_importance::{feature_analysis, FeatureConfig};
//!
//! let features = vec![
//!     vec![1.0, 2.0, 3.0, 4.0, 5.0],   // varying
//!     vec![10.0, 20.0, 30.0, 40.0, 50.0], // varying (correlated with first)
//!     vec![5.0, 5.0, 5.0, 5.0, 5.0],   // constant
//! ];
//! let names = vec!["x1".to_string(), "x2".to_string(), "const".to_string()];
//! let result = feature_analysis(&features, &names, &FeatureConfig::default()).unwrap();
//!
//! assert_eq!(result.low_variance.len(), 1); // "const" flagged
//! assert_eq!(result.low_variance[0].name, "const");
//! ```

use crate::error::{Bound, InsightError};
use u_numflow::matrix::Matrix;

// ── Configuration ─────────────────────────────────────────────────────

/// Configuration for feature importance analysis.
#[derive(Debug, Clone)]
pub struct FeatureConfig {
    /// Low-variance threshold on the **relative variance** — the share of a
    /// feature's sum of squares that is variation about its mean,
    /// `Σ(x − x̄)² / Σx²`, in [0, 1] — a finite number `>= 0`. A feature at or
    /// below it is flagged as low-variance: its spread is negligible next to
    /// its values (the default 1e-10 is a standard deviation below 1e-5 of the
    /// root mean square). Relative, so the same data in another unit is judged
    /// the same; 0 flags constant features only. Default: 1e-10.
    pub relative_variance_threshold: f64,
    /// Correlation threshold for flagging highly correlated pairs (|r| above
    /// it), in [0, 1]. Default: 0.9.
    pub correlation_threshold: f64,
    /// VIF threshold for flagging multicollinearity, at least 1 (the smallest
    /// VIF there is). VIF > threshold indicates problematic collinearity.
    /// Default: 10.0.
    pub vif_threshold: f64,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            relative_variance_threshold: 1e-10,
            correlation_threshold: 0.9,
            vif_threshold: 10.0,
        }
    }
}

impl FeatureConfig {
    /// Sets the relative variance threshold.
    pub fn relative_variance_threshold(mut self, t: f64) -> Self {
        self.relative_variance_threshold = t;
        self
    }

    /// Sets the correlation threshold.
    pub fn correlation_threshold(mut self, t: f64) -> Self {
        self.correlation_threshold = t;
        self
    }

    /// Sets the VIF threshold.
    pub fn vif_threshold(mut self, t: f64) -> Self {
        self.vif_threshold = t;
        self
    }
}

// ── Result types ──────────────────────────────────────────────────────

/// A feature flagged as low-variance.
#[derive(Debug, Clone)]
pub struct LowVarianceFeature {
    /// Feature name.
    pub name: String,
    /// Feature index.
    pub index: usize,
    /// Computed variance.
    pub variance: f64,
    /// Its relative variance, `Σ(x − x̄)² / Σx²` — what the threshold judges.
    pub relative_variance: f64,
}

/// A pair of features with high correlation.
#[derive(Debug, Clone)]
pub struct HighCorrelationPair {
    /// First feature name.
    pub feature_a: String,
    /// Second feature name.
    pub feature_b: String,
    /// First feature index.
    pub index_a: usize,
    /// Second feature index.
    pub index_b: usize,
    /// Pearson correlation coefficient.
    pub correlation: f64,
}

/// VIF result for a single feature.
#[derive(Debug, Clone)]
pub struct VifResult {
    /// Feature name.
    pub name: String,
    /// Feature index.
    pub index: usize,
    /// Variance Inflation Factor.
    pub vif: f64,
    /// Whether VIF exceeds the threshold.
    pub is_collinear: bool,
}

/// Individual feature importance score.
#[derive(Debug, Clone)]
pub struct FeatureScore {
    /// Feature name.
    pub name: String,
    /// Feature index.
    pub index: usize,
    /// Variance of the feature.
    pub variance: f64,
    /// Maximum absolute correlation with any other feature.
    pub max_abs_correlation: f64,
    /// VIF value.
    pub vif: f64,
    /// Composite importance score (0.0–1.0, higher = more important/less problematic).
    pub importance: f64,
}

/// Complete feature analysis result.
#[derive(Debug, Clone)]
pub struct FeatureAnalysisResult {
    /// Features flagged as low-variance.
    pub low_variance: Vec<LowVarianceFeature>,
    /// Highly correlated feature pairs.
    pub high_correlations: Vec<HighCorrelationPair>,
    /// VIF results for each feature.
    pub vif_results: Vec<VifResult>,
    /// Condition number of the feature matrix (sqrt(max_eigenvalue/min_eigenvalue)).
    pub condition_number: f64,
    /// Per-feature importance scores, sorted by importance descending.
    pub feature_scores: Vec<FeatureScore>,
    /// Number of features analyzed.
    pub n_features: usize,
    /// Number of observations.
    pub n_observations: usize,
}

// ── Feature analysis ──────────────────────────────────────────────────

/// Runs comprehensive feature importance analysis.
///
/// `features` is a list of feature vectors (one per feature, each of length n).
/// `names` provides a name for each feature.
///
/// ```
/// use u_insight::feature_importance::{feature_analysis, FeatureConfig};
///
/// let features = vec![
///     vec![1.0, 2.0, 3.0, 4.0],
///     vec![2.0, 4.0, 6.0, 8.0], // perfectly correlated with first
///     vec![5.0, 3.0, 7.0, 1.0], // independent
/// ];
/// let names: Vec<String> = vec!["a", "b", "c"].into_iter().map(String::from).collect();
/// let result = feature_analysis(&features, &names, &FeatureConfig::default()).unwrap();
///
/// // a and b should be flagged as highly correlated
/// assert!(!result.high_correlations.is_empty());
/// assert_eq!(result.n_features, 3);
/// ```
pub fn feature_analysis(
    features: &[Vec<f64>],
    names: &[String],
    config: &FeatureConfig,
) -> Result<FeatureAnalysisResult, InsightError> {
    // A variance is never negative: a threshold below 0 flags nothing, and
    // one that is not finite flags everything or nothing.
    InsightError::check_range(
        "relative_variance_threshold",
        config.relative_variance_threshold,
        Bound::Closed(0.0),
        Bound::Unbounded,
    )?;
    crate::analysis::check_correlation_threshold(
        "correlation_threshold",
        config.correlation_threshold,
    )?;
    crate::analysis::check_vif_threshold("vif_threshold", config.vif_threshold)?;
    let p = features.len();
    if p == 0 {
        return Err(InsightError::empty("features"));
    }
    if names.len() != p {
        return Err(InsightError::DimensionMismatch {
            expected: p,
            actual: names.len(),
            index: None,
        });
    }

    let n = features[0].len();
    if n < 2 {
        return Err(InsightError::too_few("features", 2, n));
    }

    // Validate dimensions and data
    for (i, feat) in features.iter().enumerate() {
        if feat.len() != n {
            return Err(InsightError::DimensionMismatch {
                expected: n,
                actual: feat.len(),
                index: Some(i),
            });
        }
        for (j, &v) in feat.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("features[{i}]"),
                    index: j,
                });
            }
        }
    }

    // Step 1: Compute variances, and each one relative to its feature's size
    let variances: Vec<f64> = features.iter().map(|f| compute_variance(f)).collect();
    let relative: Vec<f64> = features.iter().map(|f| relative_variance(f)).collect();
    let low: Vec<bool> = relative
        .iter()
        .map(|&r| r <= config.relative_variance_threshold)
        .collect();

    let low_variance: Vec<LowVarianceFeature> = (0..p)
        .filter(|&i| low[i])
        .map(|i| LowVarianceFeature {
            name: names[i].clone(),
            index: i,
            variance: variances[i],
            relative_variance: relative[i],
        })
        .collect();

    // Step 2: Correlation matrix
    let means: Vec<f64> = features
        .iter()
        .map(|f| f.iter().sum::<f64>() / n as f64)
        .collect();
    let stds: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();

    let mut correlation_matrix = vec![vec![0.0; p]; p];
    for i in 0..p {
        correlation_matrix[i][i] = 1.0;
        for j in (i + 1)..p {
            let r = if relative[i] > NO_VARIATION && relative[j] > NO_VARIATION {
                let cov: f64 = features[i]
                    .iter()
                    .zip(features[j].iter())
                    .map(|(&a, &b)| (a - means[i]) * (b - means[j]))
                    .sum::<f64>()
                    / (n - 1) as f64;
                cov / (stds[i] * stds[j])
            } else {
                0.0
            };
            correlation_matrix[i][j] = r;
            correlation_matrix[j][i] = r;
        }
    }

    let high_correlations: Vec<HighCorrelationPair> = {
        let mut pairs = Vec::new();
        for i in 0..p {
            for j in (i + 1)..p {
                let r = correlation_matrix[i][j];
                if r.abs() > config.correlation_threshold {
                    pairs.push(HighCorrelationPair {
                        feature_a: names[i].clone(),
                        feature_b: names[j].clone(),
                        index_a: i,
                        index_b: j,
                        correlation: r,
                    });
                }
            }
        }
        pairs.sort_by(|a, b| {
            b.correlation
                .abs()
                .partial_cmp(&a.correlation.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        pairs
    };

    // Step 3: VIF -- the diagonal of the correlation matrix's inverse
    // (u-analytics), not a regression per feature (O(n·p³)). A decomposition
    // that fails leaves the collinearity unquantifiable: infinite, as the
    // condition number below.
    let vifs = u_analytics::regression::vif_from_correlation(&correlation_matrix)
        .unwrap_or_else(|| vec![f64::INFINITY; p]);
    let vif_results: Vec<VifResult> = vifs
        .iter()
        .enumerate()
        .map(|(i, &vif)| VifResult {
            name: names[i].clone(),
            index: i,
            vif,
            is_collinear: vif > config.vif_threshold,
        })
        .collect();

    // Step 4: Condition number via eigenvalues of correlation matrix
    let condition_number = compute_condition_number(&correlation_matrix, p);

    // Step 5: Feature importance scores
    let max_abs_correlations: Vec<f64> = (0..p)
        .map(|i| {
            (0..p)
                .filter(|&j| j != i)
                .map(|j| correlation_matrix[i][j].abs())
                .fold(0.0f64, f64::max)
        })
        .collect();

    let mut feature_scores: Vec<FeatureScore> = (0..p)
        .map(|i| {
            // Importance = high variance × (low correlation + low VIF) / 2
            // Zero-variance features get importance = 0.
            let has_variance = !low[i];
            let corr_score = 1.0 - max_abs_correlations[i].min(1.0);
            let vif_score = if vifs[i].is_finite() && vifs[i] > 0.0 {
                (1.0 / vifs[i]).min(1.0)
            } else {
                0.0
            };
            let importance = if has_variance {
                (corr_score + vif_score) / 2.0
            } else {
                0.0
            };

            FeatureScore {
                name: names[i].clone(),
                index: i,
                variance: variances[i],
                max_abs_correlation: max_abs_correlations[i],
                vif: vifs[i],
                importance,
            }
        })
        .collect();

    feature_scores.sort_by(|a, b| {
        b.importance
            .partial_cmp(&a.importance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(FeatureAnalysisResult {
        low_variance,
        high_correlations,
        vif_results,
        condition_number,
        feature_scores,
        n_features: p,
        n_observations: n,
    })
}

// ── Internal helpers ──────────────────────────────────────────────────

/// At or below this relative variance a feature has no variation beyond the
/// rounding of its mean — the same floor `r_squared` applies to a target.
const NO_VARIATION: f64 = 1e-20;

/// `Σ(x − x̄)² / Σx²`: the share of the sum of squares that is variation about
/// the mean, in [0, 1] and the same in any unit. 0 for an all-zero feature.
fn relative_variance(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    let mean = data.iter().sum::<f64>() / n;
    let total: f64 = data.iter().map(|x| x * x).sum();
    if total == 0.0 {
        return 0.0;
    }
    let about_mean: f64 = data.iter().map(|x| (x - mean) * (x - mean)).sum();
    (about_mean / total).min(1.0)
}

fn compute_variance(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 2 {
        return 0.0;
    }
    let mean = data.iter().sum::<f64>() / n as f64;
    let sum_sq: f64 = data.iter().map(|&x| (x - mean) * (x - mean)).sum();
    sum_sq / (n - 1) as f64
}

/// Condition number: the square root of the ratio of the largest to the
/// smallest eigenvalue of the correlation matrix; infinite when it is singular.
fn compute_condition_number(corr: &[Vec<f64>], p: usize) -> f64 {
    if p <= 1 {
        return 1.0;
    }

    // Build Matrix from correlation data
    let mut data = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            data[i * p + j] = corr[i][j];
        }
    }

    let mat = match Matrix::new(p, p, data) {
        Ok(m) => m,
        Err(_) => return f64::INFINITY,
    };

    match mat.eigen_symmetric() {
        Ok((eigenvalues, _)) => {
            let max_ev = eigenvalues
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let min_ev = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);

            if min_ev.abs() < 1e-10 || min_ev <= 0.0 {
                // Near-zero eigenvalue → near-singular → infinite condition number
                f64::INFINITY
            } else {
                (max_ev / min_ev).sqrt()
            }
        }
        Err(_) => f64::INFINITY,
    }
}

/// A least-squares fit of `target` on `predictors` and an intercept, kept for
/// scoring changed copies of the predictors.
struct LinearFit {
    /// Slope per predictor.
    slopes: Vec<f64>,
    /// Predictor means (the fit is centred).
    means: Vec<f64>,
    /// Target mean.
    y_mean: f64,
}

impl LinearFit {
    /// Fits a ridge regression on centred, unit-variance predictors with the
    /// penalty chosen by generalized cross-validation (Golub, Heath & Wahba
    /// 1979), from one eigendecomposition of the predictors' Gram matrix.
    ///
    /// Ordinary least squares is not a usable scoring model here: with
    /// collinear predictors (one column a combination of others, or nearly)
    /// it splits the weight into large coefficients of opposite sign, and
    /// shuffling one of them moves the prediction far outside the target's
    /// range -- importances of hundreds in R² units, ranked by the accident of
    /// the split. The penalty shares the weight among such columns; GCV picks
    /// it from the data, so a well-posed problem keeps a penalty near zero and
    /// the scores of plain least squares. Standardizing makes the penalty treat
    /// every column alike whatever its unit.
    ///
    /// `None` when the eigendecomposition fails or no predictor varies.
    fn ridge_gcv(target: &[f64], predictors: &[&[f64]], n: usize) -> Option<Self> {
        let p = predictors.len();
        let nf = n as f64;
        let y_mean = target.iter().sum::<f64>() / nf;
        let means: Vec<f64> = predictors
            .iter()
            .map(|f| f.iter().sum::<f64>() / nf)
            .collect();
        // Spread of each column; a constant column gets weight 0.
        let scales: Vec<f64> = predictors
            .iter()
            .zip(&means)
            .map(|(f, &m)| f.iter().map(|&x| (x - m) * (x - m)).sum::<f64>().sqrt())
            .collect();
        let varies: Vec<bool> = predictors
            .iter()
            .zip(&scales)
            .zip(&means)
            .map(|((f, &s), &m)| {
                let size = f.iter().map(|&x| x * x).sum::<f64>().sqrt();
                s > 1e-12 * size.max(m.abs() * nf.sqrt()) && s > 0.0
            })
            .collect();
        if !varies.iter().any(|&v| v) {
            return Some(Self {
                slopes: vec![0.0; p],
                means,
                y_mean,
            });
        }
        let z = |j: usize, i: usize| (predictors[j][i] - means[j]) / scales[j];

        // Gram matrix of the standardized columns (unit diagonal) and X'y.
        let mut gram = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        for j in 0..p {
            if !varies[j] {
                gram[j * p + j] = 1.0; // decoupled; its X'y is 0, so its slope is 0
                continue;
            }
            xty[j] = (0..n).map(|i| z(j, i) * (target[i] - y_mean)).sum();
            for k in j..p {
                if !varies[k] {
                    continue;
                }
                let g: f64 = (0..n).map(|i| z(j, i) * z(k, i)).sum();
                gram[j * p + k] = g;
                gram[k * p + j] = g;
            }
        }
        let (eigenvalues, vectors) = Matrix::new(p, p, gram).ok()?.eigen_symmetric().ok()?;
        let d: Vec<f64> = eigenvalues.iter().map(|&v| v.max(0.0)).collect();
        // X'y in the eigenbasis.
        let w: Vec<f64> = (0..p)
            .map(|i| (0..p).map(|j| vectors.get(j, i) * xty[j]).sum())
            .collect();
        let yy: f64 = target.iter().map(|&y| (y - y_mean) * (y - y_mean)).sum();

        // GCV(λ) = n · RSS(λ) / (n − df(λ))², over a log grid relative to the
        // mean eigenvalue (= 1 for unit-diagonal Gram, scaled by p/n).
        let d_mean = d.iter().sum::<f64>() / p as f64;
        let gcv = |lambda: f64| -> f64 {
            let mut rss = yy;
            let mut df = 0.0;
            for (&di, &wi) in d.iter().zip(&w) {
                let denom = di + lambda;
                if denom <= 0.0 {
                    continue;
                }
                rss -= wi * wi * (di + 2.0 * lambda) / (denom * denom);
                df += di / denom;
            }
            let resid_df = nf - 1.0 - df;
            if resid_df <= 0.0 {
                return f64::INFINITY;
            }
            nf * rss.max(0.0) / (resid_df * resid_df)
        };
        const STEPS: usize = 81; // 1e-8 … 1e+2 times the mean eigenvalue, 8 per decade
        let mut best = (f64::INFINITY, 0.0);
        for step in 0..STEPS {
            let lambda = d_mean * 10f64.powf(-8.0 + step as f64 / 8.0);
            let score = gcv(lambda);
            if score < best.0 {
                best = (score, lambda);
            }
        }
        let lambda = best.1.max(d_mean * 1e-8);

        // β_std = V diag(1/(d+λ)) V' X'y, then back to the columns' own units.
        let coef: Vec<f64> = (0..p).map(|i| w[i] / (d[i] + lambda)).collect();
        let slopes: Vec<f64> = (0..p)
            .map(|j| {
                if !varies[j] {
                    return 0.0;
                }
                let b: f64 = (0..p).map(|i| vectors.get(j, i) * coef[i]).sum();
                b / scales[j]
            })
            .collect();
        Some(Self {
            slopes,
            means,
            y_mean,
        })
    }

    /// Least squares -- the tests' reference for the variance inflation factor.
    ///
    /// Fits by the normal equations on centred data. A singular system (a
    /// duplicated or constant predictor) is solved with a small ridge, grown
    /// until it factors — the fit stays usable and the duplicated predictors
    /// share the weight. `None` when no ridge makes it factor.
    #[cfg(test)]
    fn new(target: &[f64], predictors: &[&[f64]], n: usize) -> Option<Self> {
        let p = predictors.len();
        let nf = n as f64;
        let y_mean = target.iter().sum::<f64>() / nf;
        let means: Vec<f64> = predictors
            .iter()
            .map(|f| f.iter().sum::<f64>() / nf)
            .collect();

        let mut gram = vec![0.0; p * p];
        let mut rhs = vec![0.0; p];
        for j in 0..p {
            let (fj, mj) = (predictors[j], means[j]);
            rhs[j] = fj
                .iter()
                .zip(target)
                .map(|(&x, &y)| (x - mj) * (y - y_mean))
                .sum();
            for k in j..p {
                let (fk, mk) = (predictors[k], means[k]);
                let g: f64 = fj
                    .iter()
                    .zip(fk.iter())
                    .map(|(&a, &b)| (a - mj) * (b - mk))
                    .sum();
                gram[j * p + k] = g;
                gram[k * p + j] = g;
            }
        }

        let scale = (0..p).map(|j| gram[j * p + j]).sum::<f64>() / p as f64;
        let mut ridge = 0.0;
        for attempt in 0..8 {
            let mut data = gram.clone();
            for j in 0..p {
                data[j * p + j] += ridge;
            }
            if let Ok(solved) = Matrix::new(p, p, data).and_then(|m| m.cholesky_solve(&rhs)) {
                return Some(Self {
                    slopes: solved,
                    means,
                    y_mean,
                });
            }
            ridge = if attempt == 0 {
                1e-12 * scale.max(f64::MIN_POSITIVE)
            } else {
                ridge * 100.0
            };
        }
        None
    }

    /// The fitted values.
    fn predict(&self, predictors: &[&[f64]], n: usize) -> Vec<f64> {
        let mut fitted = vec![self.y_mean; n];
        for (j, f) in predictors.iter().enumerate() {
            let (slope, mean) = (self.slopes[j], self.means[j]);
            for (y_hat, &x) in fitted.iter_mut().zip(f.iter()) {
                *y_hat += slope * (x - mean);
            }
        }
        fitted
    }
}

/// R² of `fitted` against `target`. No variation in the target (nothing above
/// the rounding of its mean, judged against its own size — a fixed number would
/// call a target in small units constant and report every importance as 0)
/// scores 0.
fn r_squared_of(target: &[f64], fitted: &[f64]) -> f64 {
    let n = target.len() as f64;
    let y_mean = target.iter().sum::<f64>() / n;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (&y, &y_hat) in target.iter().zip(fitted) {
        ss_res += (y - y_hat) * (y - y_hat);
        ss_tot += (y - y_mean) * (y - y_mean);
    }
    let target_size: f64 = target.iter().map(|y| y * y).sum();
    if ss_tot <= 1e-20 * target_size {
        return 0.0;
    }
    1.0 - ss_res / ss_tot
}

// ── Permutation Importance ────────────────────────────────────────────

/// Result of permutation importance for a single feature.
#[derive(Debug, Clone)]
pub struct PermutationImportanceFeature {
    /// Feature name.
    pub name: String,
    /// Feature index.
    pub index: usize,
    /// Mean decrease in R² when the feature is shuffled. It can exceed
    /// `baseline_score`: shuffling a feature that carries most of the target
    /// leaves the model worse than the mean (a negative R²), and the drop counts
    /// all of it, so a dominant feature is told from a merely strong one.
    pub importance: f64,
    /// Standard deviation of importance across repetitions.
    pub std_dev: f64,
}

/// Result of permutation importance analysis.
#[derive(Debug, Clone)]
pub struct PermutationImportanceResult {
    /// Baseline score: in-sample R² of the scoring model before any permutation.
    pub baseline_score: f64,
    /// Per-feature results, sorted by importance descending.
    pub features: Vec<PermutationImportanceFeature>,
}

/// Computes permutation importance for regression features.
///
/// Measures each feature's importance by randomly shuffling it and
/// measuring the decrease in R² score of one fitted model.
///
/// # Scoring model
///
/// A linear model with an intercept, fitted once on all features by ridge
/// regression on standardized features, the penalty chosen by generalized
/// cross-validation (Golub, Heath & Wahba 1979). The score is the in-sample R²
/// of that model; an importance is the mean drop of that R² over `n_repeats`
/// shuffles of one feature, in R² units (not in the units of the target).
///
/// The penalty is what keeps collinear features usable: least squares splits
/// the weight of columns that are combinations of each other (or nearly) into
/// large coefficients of opposite sign, and shuffling one of them then scores
/// drops of hundreds with a ranking set by the split. Ridge shares the weight
/// among such columns, so each of a group of near-duplicates scores a part of
/// what the group carries -- shuffling one leaves the others in place, as with
/// any permutation importance. On data with little collinearity the chosen
/// penalty is small and the scores are those of least squares.
///
/// References: Breiman (2001). "Random Forests", Machine Learning; Golub,
/// Heath & Wahba (1979). "Generalized cross-validation as a method for choosing
/// a good ridge parameter", Technometrics 21(2).
///
/// # Arguments
///
/// * `features` — Column-major numeric features.
/// * `feature_names` — Name for each feature.
/// * `target` — Target variable.
/// * `n_repeats` — Number of permutation repeats (default: 5).
/// * `seed` — Random seed. Each feature is shuffled with the same seeded
///   sequence of permutations, so its score does not change when other
///   features are added, removed or reordered.
///
/// Five repeats is a low count for small samples — the spread across shuffles
/// is reported as `std_dev`; raise `n_repeats` when it is large.
///
/// ```
/// use u_insight::feature_importance::permutation_importance;
///
/// let features = vec![
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///     vec![5.0, 3.0, 7.0, 1.0, 8.0, 2.0, 6.0, 4.0],
/// ];
/// let names = vec!["signal".into(), "noise".into()];
/// let target: Vec<f64> = features[0].iter().map(|&x| 2.0 * x + 1.0).collect();
///
/// let result = permutation_importance(&features, &names, &target, 5, 42).unwrap();
/// assert!(result.features[0].importance > result.features[1].importance);
/// ```
pub fn permutation_importance(
    features: &[Vec<f64>],
    feature_names: &[String],
    target: &[f64],
    n_repeats: usize,
    seed: u64,
) -> Result<PermutationImportanceResult, InsightError> {
    InsightError::check_count("n_repeats", n_repeats, 1)?;
    if features.is_empty() {
        return Err(InsightError::empty("features"));
    }

    // A least-squares fit of p features and an intercept needs p + 2 rows
    // to leave a residual degree of freedom.
    let n = target.len();
    let p = features.len();
    if n < p + 2 {
        return Err(InsightError::too_few("target", p + 2, n));
    }

    // A NaN target made R² NaN, which a floor at 0 turned into 0 -- every
    // importance read 0 with nothing saying why.
    let target_nan = target.iter().filter(|v| v.is_nan()).count();
    if target_nan > 0 {
        return Err(InsightError::MissingValues {
            column: "target".into(),
            count: target_nan,
        });
    }
    if let Some(index) = target.iter().position(|v| v.is_infinite()) {
        return Err(InsightError::ValueNotFinite {
            column: "target".into(),
            index,
        });
    }

    for (i, f) in features.iter().enumerate() {
        if f.len() != n {
            return Err(InsightError::DimensionMismatch {
                expected: n,
                actual: f.len(),
                index: Some(i),
            });
        }
        let nan_count = f.iter().filter(|v| v.is_nan()).count();
        if nan_count > 0 {
            let name = feature_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("feature_{i}"));
            return Err(InsightError::MissingValues {
                column: name,
                count: nan_count,
            });
        }
        if let Some(index) = f.iter().position(|v| v.is_infinite()) {
            let name = feature_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("feature_{i}"));
            return Err(InsightError::ValueNotFinite {
                column: name,
                index,
            });
        }
    }

    // One least-squares fit on all features. Each feature is then shuffled in
    // the data that fit scores (Breiman 2001, scikit-learn's definition), so a
    // shuffle changes one predictor's term: O(n) per shuffle instead of a refit.
    let pred_refs: Vec<&[f64]> = features.iter().map(|f| f.as_slice()).collect();
    let fit = LinearFit::ridge_gcv(target, &pred_refs, n);
    let fitted = fit.as_ref().map(|f| f.predict(&pred_refs, n));
    // The in-sample R² of a fit with an intercept is not negative, so there is
    // nothing to floor.
    let baseline_score = fitted
        .as_ref()
        .map_or(0.0, |y_hat| r_squared_of(target, y_hat));

    let mut results: Vec<PermutationImportanceFeature> = Vec::with_capacity(p);

    for (fi, feature) in features.iter().enumerate() {
        // Every feature replays the same seeded sequence of shuffles (as
        // scikit-learn does), so a feature's score depends on its data and
        // the seed — not on how many features precede it.
        let mut rng_state = seed;
        let mut decreases = Vec::with_capacity(n_repeats);

        for _ in 0..n_repeats {
            // Create permuted copy of feature fi
            let mut permuted = feature.clone();
            // Fisher-Yates shuffle
            for i in (1..n).rev() {
                rng_state = rng_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (rng_state >> 33) as usize % (i + 1);
                permuted.swap(i, j);
            }

            // Fitted values with feature fi replaced by its shuffled copy
            let perm_score = match (&fit, &fitted) {
                (Some(fit), Some(base)) => {
                    let slope = fit.slopes[fi];
                    let shuffled: Vec<f64> = base
                        .iter()
                        .zip(permuted.iter().zip(feature.iter()))
                        .map(|(&y_hat, (&x_new, &x_old))| y_hat + slope * (x_new - x_old))
                        .collect();
                    // Not floored: a model that a shuffle leaves worse than the mean
                    // scores below 0, and the drop is all of it.
                    r_squared_of(target, &shuffled)
                }
                _ => 0.0,
            };
            decreases.push(baseline_score - perm_score);
        }

        let mean_decrease = decreases.iter().sum::<f64>() / decreases.len() as f64;
        let variance = if decreases.len() > 1 {
            decreases
                .iter()
                .map(|&d| (d - mean_decrease).powi(2))
                .sum::<f64>()
                / (decreases.len() - 1) as f64
        } else {
            0.0
        };

        let name = feature_names
            .get(fi)
            .cloned()
            .unwrap_or_else(|| format!("feature_{fi}"));

        results.push(PermutationImportanceFeature {
            name,
            index: fi,
            importance: mean_decrease,
            std_dev: variance.sqrt(),
        });
    }

    // Sort by importance descending
    results.sort_by(|a, b| {
        b.importance
            .partial_cmp(&a.importance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(PermutationImportanceResult {
        baseline_score,
        features: results,
    })
}

// ── Tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {

    /// A feature's score depends on its own data and the seed only — not on
    /// where it sits among the others. Reordering (which is what renaming does
    /// once a binding sorts names) used to re-draw every later feature's
    /// shuffles from one shared random stream.
    #[test]
    fn permutation_importance_does_not_depend_on_feature_order() {
        let study = vec![2.0, 4.0, 1.0, 6.0, 5.0, 3.0, 8.0, 7.0, 9.0, 4.5];
        let sleep = vec![7.0, 6.5, 8.0, 5.0, 6.0, 7.5, 5.5, 6.0, 4.5, 7.0];
        let screen = vec![3.0, 2.0, 4.0, 1.5, 2.5, 3.5, 1.0, 2.0, 0.5, 3.0];
        let target: Vec<f64> = (0..10)
            .map(|i| 5.0 * study[i] + 2.0 * sleep[i] - screen[i] + (i % 3) as f64)
            .collect();
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        let a = permutation_importance(
            &[study.clone(), sleep.clone(), screen.clone()],
            &names(&["study", "sleep", "screen"]),
            &target,
            5,
            42,
        )
        .unwrap();
        let b = permutation_importance(
            &[screen, study, sleep],
            &names(&["screen", "study", "sleep"]),
            &target,
            5,
            42,
        )
        .unwrap();
        for name in ["study", "sleep", "screen"] {
            let fa = a.features.iter().find(|f| f.name == name).unwrap();
            let fb = b.features.iter().find(|f| f.name == name).unwrap();
            assert!(
                (fa.importance - fb.importance).abs() < 1e-12
                    && (fa.std_dev - fb.std_dev).abs() < 1e-12,
                "{name}: {} ± {} vs {} ± {}",
                fa.importance,
                fa.std_dev,
                fb.importance,
                fb.std_dev
            );
        }
    }
    use super::*;

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    // ── Variance threshold ────────────────────────────────────────

    #[test]
    fn constant_feature_flagged() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![5.0, 5.0, 5.0, 5.0], // constant
        ];
        let result = feature_analysis(
            &features,
            &names(&["vary", "const"]),
            &FeatureConfig::default(),
        )
        .unwrap();

        assert_eq!(result.low_variance.len(), 1);
        assert_eq!(result.low_variance[0].name, "const");
        assert_eq!(result.low_variance[0].index, 1);
    }

    #[test]
    fn all_varying_no_flags() {
        let features = vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        assert!(result.low_variance.is_empty());
    }

    #[test]
    fn custom_variance_threshold() {
        let features = vec![
            vec![1.0, 1.001, 1.002, 1.003], // very low variance
            vec![1.0, 2.0, 3.0, 4.0],
        ];
        let config = FeatureConfig::default().relative_variance_threshold(0.01);
        let result = feature_analysis(&features, &names(&["low", "high"]), &config).unwrap();

        assert_eq!(result.low_variance.len(), 1);
        assert_eq!(result.low_variance[0].name, "low");
    }

    /// The low-variance judgement does not depend on the unit: the same
    /// columns at 1e-9, 1 and 1e9 flag the same features, and a column whose
    /// spread is negligible next to its values is flagged in every unit.
    #[test]
    fn low_variance_is_the_same_in_any_unit() {
        let base = [
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            vec![5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            vec![1000.0, 1000.0 + 1e-6, 1000.0, 1000.0 - 1e-6, 1000.0, 1000.0],
        ];
        let names = names(&["a", "b", "constant", "near_constant"]);
        let flagged = |scale: f64| {
            let features: Vec<Vec<f64>> = base
                .iter()
                .map(|f| f.iter().map(|v| v * scale).collect())
                .collect();
            let r = feature_analysis(&features, &names, &FeatureConfig::default()).unwrap();
            let low: Vec<String> = r.low_variance.iter().map(|f| f.name.clone()).collect();
            let corr = r
                .feature_scores
                .iter()
                .find(|f| f.name == "a")
                .unwrap()
                .max_abs_correlation;
            (low, corr)
        };
        let (low, corr) = flagged(1.0);
        assert_eq!(low, ["constant", "near_constant"]);
        for scale in [1e-9, 1e9] {
            let (l, c) = flagged(scale);
            assert_eq!(l, low, "at ×{scale}");
            assert!(
                (c - corr).abs() < 1e-9,
                "correlation at ×{scale}: {c} vs {corr}"
            );
        }
    }

    // ── Correlation filter ────────────────────────────────────────

    #[test]
    fn perfectly_correlated_detected() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![2.0, 4.0, 6.0, 8.0, 10.0], // perfect correlation
            vec![5.0, 3.0, 7.0, 1.0, 9.0],  // independent
        ];
        let result = feature_analysis(
            &features,
            &names(&["a", "b", "c"]),
            &FeatureConfig::default(),
        )
        .unwrap();

        assert!(!result.high_correlations.is_empty());
        let pair = &result.high_correlations[0];
        assert!((pair.correlation.abs() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn uncorrelated_no_pairs() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![5.0, 3.0, 1.0, 4.0, 2.0], // shuffled
        ];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        // Low correlation should not be flagged
        assert!(result.high_correlations.is_empty());
    }

    // ── VIF ───────────────────────────────────────────────────────

    #[test]
    fn independent_features_low_vif() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![8.0, 3.0, 6.0, 1.0, 7.0, 2.0, 5.0, 4.0],
            vec![2.0, 7.0, 4.0, 5.0, 3.0, 8.0, 1.0, 6.0],
        ];
        let result = feature_analysis(
            &features,
            &names(&["x1", "x2", "x3"]),
            &FeatureConfig::default(),
        )
        .unwrap();

        for vr in &result.vif_results {
            assert!(
                vr.vif < 5.0,
                "VIF for {} = {}, expected < 5.0 for independent features",
                vr.name,
                vr.vif
            );
            assert!(!vr.is_collinear);
        }
    }

    #[test]
    fn collinear_features_high_vif() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0], // x1 * 2
            vec![5.0, 3.0, 7.0, 1.0, 9.0, 2.0, 6.0, 4.0],     // independent
        ];
        let result = feature_analysis(
            &features,
            &names(&["x1", "x2", "x3"]),
            &FeatureConfig::default(),
        )
        .unwrap();

        // x1 and x2 are perfectly collinear → VIF should be very high or infinite
        assert!(
            result.vif_results[0].vif > 10.0 || result.vif_results[0].vif.is_infinite(),
            "VIF for x1 = {}, expected > 10",
            result.vif_results[0].vif
        );
    }

    // ── Condition number ──────────────────────────────────────────

    #[test]
    fn well_conditioned_features() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![8.0, 3.0, 6.0, 1.0, 7.0, 2.0, 5.0, 4.0],
        ];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        assert!(
            result.condition_number < 100.0,
            "condition number = {}, expected reasonable for independent features",
            result.condition_number
        );
    }

    #[test]
    fn ill_conditioned_features() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.001, 2.002, 3.003, 4.004, 5.005], // nearly identical
        ];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        assert!(
            result.condition_number > 10.0,
            "condition number = {}, expected high for near-identical features",
            result.condition_number
        );
    }

    // ── Feature scores ────────────────────────────────────────────

    #[test]
    fn scores_sorted_descending() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![10.0, 20.0, 30.0, 40.0, 50.0],
            vec![5.0, 5.0, 5.0, 5.0, 5.0], // constant → lowest importance
        ];
        let result = feature_analysis(
            &features,
            &names(&["a", "b", "const"]),
            &FeatureConfig::default(),
        )
        .unwrap();

        for i in 1..result.feature_scores.len() {
            assert!(
                result.feature_scores[i].importance <= result.feature_scores[i - 1].importance,
                "scores not sorted: {} > {}",
                result.feature_scores[i].importance,
                result.feature_scores[i - 1].importance
            );
        }

        // Constant feature should be ranked last
        let last = result.feature_scores.last().expect("non-empty");
        assert_eq!(last.name, "const");
    }

    #[test]
    fn scores_in_range() {
        let features = vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 3.0, 7.0, 1.0]];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        for score in &result.feature_scores {
            assert!(
                (0.0..=1.0).contains(&score.importance),
                "{}: importance {} out of range",
                score.name,
                score.importance
            );
        }
    }

    // ── Error cases ──────────────────────────────────────────────

    #[test]
    fn empty_features() {
        let features: Vec<Vec<f64>> = vec![];
        assert!(feature_analysis(&features, &[], &FeatureConfig::default()).is_err());
    }

    #[test]
    fn name_count_mismatch() {
        let features = vec![vec![1.0, 2.0]];
        assert!(
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).is_err()
        );
    }

    #[test]
    fn insufficient_data() {
        let features = vec![vec![1.0]];
        assert!(feature_analysis(&features, &names(&["a"]), &FeatureConfig::default()).is_err());
    }

    #[test]
    fn nan_rejected() {
        let features = vec![vec![1.0, f64::NAN, 3.0]];
        assert!(feature_analysis(&features, &names(&["a"]), &FeatureConfig::default()).is_err());
    }

    // ── Single feature ────────────────────────────────────────────

    #[test]
    fn single_feature_analysis() {
        let features = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let result =
            feature_analysis(&features, &names(&["only"]), &FeatureConfig::default()).unwrap();

        assert_eq!(result.n_features, 1);
        assert_eq!(result.vif_results.len(), 1);
        assert!((result.vif_results[0].vif - 1.0).abs() < 1e-10);
        assert!(result.high_correlations.is_empty());
    }

    // ── Result metadata ───────────────────────────────────────────

    #[test]
    fn result_metadata() {
        let features = vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
        let result =
            feature_analysis(&features, &names(&["a", "b"]), &FeatureConfig::default()).unwrap();

        assert_eq!(result.n_features, 2);
        assert_eq!(result.n_observations, 4);
    }

    // ── Permutation importance ────────────────────────────────────

    #[test]
    fn perm_importance_signal_vs_noise() {
        // Signal feature has strong relationship; noise does not
        let signal: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let noise: Vec<f64> = vec![5.0, 3.0, 7.0, 1.0, 8.0, 2.0, 6.0, 4.0, 9.0, 0.0];
        let target: Vec<f64> = signal.iter().map(|&x| 2.0 * x + 1.0).collect();

        let result = permutation_importance(
            &[signal, noise],
            &["signal".into(), "noise".into()],
            &target,
            5,
            42,
        )
        .unwrap();

        assert_eq!(result.features.len(), 2);
        assert!(result.baseline_score > 0.5);
        // Signal should be more important
        assert!(
            result.features[0].importance > result.features[1].importance,
            "signal imp={} should > noise imp={}",
            result.features[0].importance,
            result.features[1].importance,
        );
    }

    #[test]
    fn perm_importance_std_dev_nonneg() {
        let features = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![5.0, 3.0, 7.0, 1.0, 8.0, 2.0, 6.0, 4.0],
        ];
        let target: Vec<f64> = features[0].iter().map(|&x| x * 3.0).collect();

        let result =
            permutation_importance(&features, &["a".into(), "b".into()], &target, 3, 42).unwrap();

        for f in &result.features {
            assert!(f.std_dev >= 0.0, "{} std_dev={}", f.name, f.std_dev);
        }
    }

    #[test]
    fn perm_importance_sorted_desc() {
        let f1: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let f2: Vec<f64> = vec![5.0, 3.0, 7.0, 1.0, 8.0, 2.0, 6.0, 4.0, 9.0, 0.0];
        let target: Vec<f64> = f1.iter().map(|&x| x * 2.0).collect();

        let result =
            permutation_importance(&[f1, f2], &["f1".into(), "f2".into()], &target, 3, 42).unwrap();

        for i in 1..result.features.len() {
            assert!(result.features[i].importance <= result.features[i - 1].importance);
        }
    }

    #[test]
    fn perm_importance_rejects_nan() {
        let features = vec![vec![1.0, f64::NAN, 3.0, 4.0, 5.0]];
        let target = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!(permutation_importance(&features, &["a".into()], &target, 3, 42).is_err());
    }

    #[test]
    fn perm_importance_rejects_empty() {
        let features: Vec<Vec<f64>> = vec![];
        let target: Vec<f64> = vec![];
        assert!(permutation_importance(&features, &[], &target, 3, 42).is_err());
    }

    #[test]
    fn permutation_importance_refuses_a_bad_target_and_zero_repeats() {
        let features = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
        let names = vec!["x".to_string()];
        let mut target = vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
        assert!(matches!(
            permutation_importance(&features, &names, &target, 0, 1),
            Err(InsightError::ParameterOutOfRange { ref name, .. }) if name == "n_repeats"
        ));
        target[2] = f64::NAN;
        assert!(matches!(
            permutation_importance(&features, &names, &target, 3, 1),
            Err(InsightError::MissingValues { ref column, count: 1 }) if column == "target"
        ));
        target[2] = f64::INFINITY;
        assert!(matches!(
            permutation_importance(&features, &names, &target, 3, 1),
            Err(InsightError::ValueNotFinite { ref column, index: 2 }) if column == "target"
        ));
    }

    // ── VIF from one decomposition (was a regression per feature) ──────

    /// Deterministic standard-ish noise: the same data every run.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    /// VIF of `features[j]` by regressing it on the others.
    fn vif_by_regression(features: &[Vec<f64>], j: usize) -> f64 {
        let n = features[0].len();
        let others: Vec<&[f64]> = (0..features.len())
            .filter(|&i| i != j)
            .map(|i| features[i].as_slice())
            .collect();
        let fit = LinearFit::new(&features[j], &others, n).unwrap();
        let r2 = r_squared_of(&features[j], &fit.predict(&others, n));
        1.0 / (1.0 - r2)
    }

    #[test]
    fn vif_equals_the_regression_of_each_feature_on_the_others() {
        let n = 80;
        let base = noise(n, 1);
        let features = vec![
            base.clone(),
            base.iter()
                .zip(noise(n, 2))
                .map(|(b, e)| 0.8 * b + 0.4 * e)
                .collect::<Vec<_>>(),
            noise(n, 3),
            base.iter()
                .zip(noise(n, 4).iter().zip(noise(n, 5)))
                .map(|(b, (e, f))| b - e + 0.3 * f)
                .collect::<Vec<_>>(),
            noise(n, 6),
        ];
        let names: Vec<String> = (0..5).map(|i| format!("f{i}")).collect();
        let result = feature_analysis(&features, &names, &FeatureConfig::default()).unwrap();
        for (j, row) in result.vif_results.iter().enumerate().take(5) {
            let expected = vif_by_regression(&features, j);
            let got = row.vif;
            assert!(
                (got - expected).abs() <= 1e-8 * expected,
                "feature {j}: {got} vs regression {expected}"
            );
        }
    }

    #[test]
    fn a_duplicated_feature_does_not_flatten_the_other_vifs() {
        // `a` and its copy are dependent (infinite VIF); `c` is correlated with
        // `a`, so its VIF is that of the regression on the others — not 1.
        let n = 80;
        let a = noise(n, 11);
        let c: Vec<f64> = a
            .iter()
            .zip(noise(n, 12))
            .map(|(x, e)| 0.8 * x + 0.5 * e)
            .collect();
        let d = noise(n, 13);
        let features = vec![a.clone(), a.clone(), c.clone(), d];
        let names: Vec<String> = ["a", "a2", "c", "d"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let result = feature_analysis(&features, &names, &FeatureConfig::default()).unwrap();

        assert!(result.vif_results[0].vif.is_infinite());
        assert!(result.vif_results[1].vif.is_infinite());
        // The others of `c` span the same space as `a` and `d` (the copy adds nothing).
        let others = [a.as_slice(), features[3].as_slice()];
        let fit = LinearFit::new(&c, &others, n).unwrap();
        let r2 = r_squared_of(&c, &fit.predict(&others, n));
        let expected = 1.0 / (1.0 - r2);
        assert!(expected > 1.5, "the case must have real correlation");
        assert!((result.vif_results[2].vif - expected).abs() <= 1e-8 * expected);
        assert!(result.vif_results[3].vif < 2.0);
    }

    #[test]
    fn a_constant_feature_leaves_the_vifs_alone() {
        let n = 60;
        let x = noise(n, 21);
        let y: Vec<f64> = x
            .iter()
            .zip(noise(n, 22))
            .map(|(a, e)| a + 0.5 * e)
            .collect();
        let without = feature_analysis(
            &[x.clone(), y.clone()],
            &names(&["x", "y"]),
            &FeatureConfig::default(),
        )
        .unwrap();
        let with = feature_analysis(
            &[x, y, vec![3.0; n]],
            &names(&["x", "y", "k"]),
            &FeatureConfig::default(),
        )
        .unwrap();
        for j in 0..2 {
            assert!((with.vif_results[j].vif - without.vif_results[j].vif).abs() < 1e-9);
        }
        assert_eq!(with.vif_results[2].vif, 1.0);
    }

    #[test]
    fn permutation_importance_survives_a_duplicated_feature() {
        // The least-squares system is singular; the fit must still be usable
        // (a failed solve used to score every importance 0).
        let n = 60;
        let a = noise(n, 31);
        let target: Vec<f64> = a.iter().map(|x| 2.0 * x + 1.0).collect();
        let features = vec![a.clone(), a, noise(n, 32)];
        let result =
            permutation_importance(&features, &names(&["a", "a2", "noise"]), &target, 5, 7)
                .unwrap();
        assert!(result.baseline_score > 0.999, "{}", result.baseline_score);
        let noise_feature = result.features.iter().find(|f| f.name == "noise").unwrap();
        assert!(noise_feature.importance.abs() < 1e-6);
        assert!(result.features[0].importance > 0.1);
    }

    /// Shuffling a feature that carries most of the target leaves the fitted
    /// model worse than the mean (a negative R²), and the importance is the
    /// whole drop from the baseline -- scikit-learn's definition. The shuffled
    /// score used to be floored at 0, so every dominant feature read as the
    /// baseline R² and could not be told from another: with `y = 10a + 3b` over
    /// independent columns of one variance, shuffling `a` gives
    /// `R² = 1 - 2 * 100/109 = -0.83` and an importance of about 1.83.
    #[test]
    fn permutation_importance_of_a_dominant_feature_exceeds_the_baseline() {
        let mut state = 12345_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let n = 2000;
        let a: Vec<f64> = (0..n).map(|_| uniform()).collect();
        let b: Vec<f64> = (0..n).map(|_| uniform()).collect();
        let target: Vec<f64> = a.iter().zip(&b).map(|(x, y)| 10.0 * x + 3.0 * y).collect();
        let result =
            permutation_importance(&[a, b], &["a".into(), "b".into()], &target, 10, 7).unwrap();
        assert!(result.baseline_score > 0.999, "{}", result.baseline_score);
        let importance = |name: &str| {
            result
                .features
                .iter()
                .find(|f| f.name == name)
                .expect("a feature of the input")
                .importance
        };
        assert!(
            (importance("a") - 1.83).abs() < 0.15,
            "a: {} (baseline {})",
            importance("a"),
            result.baseline_score
        );
        assert!(
            (importance("b") - 0.165).abs() < 0.06,
            "b: {}",
            importance("b")
        );
    }
}
