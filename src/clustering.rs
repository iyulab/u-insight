//! Clustering algorithms: K-Means, DBSCAN, Hierarchical Agglomerative, and HDBSCAN.
//!
//! Includes validation metrics: Silhouette score, Calinski-Harabasz index,
//! Davies-Bouldin index.
//!
//! - **K-Means**: K-Means++ initialization (Arthur & Vassilvitskii, 2007),
//!   Lloyd's iterative refinement, silhouette score, WCSS, auto-K selection.
//! - **DBSCAN**: Density-Based Spatial Clustering of Applications with Noise
//!   (Ester et al., 1996). Discovers clusters of arbitrary shape based on
//!   local density. No need to specify number of clusters.
//! - **Hierarchical Agglomerative**: Bottom-up clustering with single, complete,
//!   average (UPGMA), or Ward linkage. Produces a dendrogram (merge history)
//!   that can be cut by distance threshold or number of clusters.
//!
//! # Example
//!
//! ```
//! use u_insight::clustering::{kmeans, KMeansConfig};
//!
//! // 2D data with 2 obvious clusters
//! let data = vec![
//!     vec![1.0, 1.0], vec![1.5, 1.5], vec![1.2, 1.3],
//!     vec![8.0, 8.0], vec![8.5, 8.5], vec![8.2, 8.3],
//! ];
//! let config = KMeansConfig::new(2);
//! let result = kmeans(&data, &config).unwrap();
//!
//! assert_eq!(result.k, 2);
//! assert_eq!(result.labels.len(), 6);
//! assert!(result.wcss < 10.0); // tight clusters
//! ```

use crate::error::{Bound, InsightError};
use crate::pca::{pca, PcaConfig};

// ── Configuration ─────────────────────────────────────────────────────

/// Configuration for K-Means clustering.
#[derive(Debug, Clone)]
pub struct KMeansConfig {
    /// Number of clusters.
    pub k: usize,
    /// Maximum iterations, at least 1. Default: 300.
    pub max_iter: usize,
    /// Convergence tolerance, a finite number `>= 0`, **relative to the
    /// data**: an iteration whose centroids move by a total squared distance
    /// at most `tol` × the mean per-feature variance of the data ends the run
    /// (scikit-learn's criterion), so the same data in another unit converges
    /// at the same iteration. 0 runs until the centroids stop. Default: 1e-4.
    pub tol: f64,
    /// Number of random restarts (best result kept). Default: 10.
    pub n_init: usize,
    /// Random seed: restart `i` draws from `seed + i`. `None` starts from a
    /// fixed default instead, so a run is reproducible either way.
    /// Default: Some(42).
    pub seed: Option<u64>,
}

impl KMeansConfig {
    /// Creates a config for a fixed number of clusters with default parameters.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            max_iter: 300,
            tol: 1e-4,
            n_init: 10,
            seed: Some(42),
        }
    }

    /// Sets the maximum number of iterations.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Sets the convergence tolerance.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets the number of random restarts.
    pub fn n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    /// Sets the random seed.
    pub fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }
}

// ── Result ────────────────────────────────────────────────────────────

/// Result of K-Means clustering.
#[derive(Debug, Clone)]
pub struct KMeansResult {
    /// Number of clusters.
    pub k: usize,
    /// Cluster centroids (k × d matrix, row-major).
    pub centroids: Vec<Vec<f64>>,
    /// Cluster label for each data point (0..k), numbered by first
    /// appearance: point 0 is in cluster 0, the first point outside it in
    /// cluster 1, and so on (the numbering DBSCAN and hierarchical use).
    pub labels: Vec<usize>,
    /// Within-Cluster Sum of Squares (total).
    pub wcss: f64,
    /// Number of iterations until convergence.
    pub iterations: usize,
    /// Number of points per cluster.
    pub cluster_sizes: Vec<usize>,
}

/// Result of auto-K selection.
#[derive(Debug, Clone)]
pub struct AutoKResult {
    /// Best K according to silhouette score.
    pub best_k: usize,
    /// Best silhouette score.
    pub best_silhouette: f64,
    /// K-Means result for the best K.
    pub best_result: KMeansResult,
    /// Silhouette scores for each tested K.
    pub silhouette_scores: Vec<(usize, f64)>,
    /// WCSS for each tested K (for elbow plot).
    pub wcss_values: Vec<(usize, f64)>,
}

// ── K-Means algorithm ─────────────────────────────────────────────────

/// Runs K-Means clustering with K-Means++ initialization.
///
/// Input: `data` is a list of points, each point is a `Vec<f64>` of the same dimension.
///
/// ```
/// use u_insight::clustering::{kmeans, KMeansConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.5],
/// ];
/// let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
/// assert_eq!(result.k, 2);
/// // Points 0,1 should be in one cluster, 2,3 in another
/// assert_eq!(result.labels[0], result.labels[1]);
/// assert_eq!(result.labels[2], result.labels[3]);
/// assert_ne!(result.labels[0], result.labels[2]);
/// ```
pub fn kmeans(data: &[Vec<f64>], config: &KMeansConfig) -> Result<KMeansResult, InsightError> {
    let n = data.len();
    let k = config.k;

    InsightError::check_count("k", k, 1)?;
    InsightError::check_count("n_init", config.n_init, 1)?;
    check_iteration_limits(config.max_iter, config.tol)?;
    if n == 0 {
        return Err(InsightError::empty("data"));
    }
    // k clusters need k points.
    if k > n {
        return Err(InsightError::too_few("data", k, n));
    }

    let d = data[0].len();
    for (i, point) in data.iter().enumerate() {
        if point.len() != d {
            return Err(InsightError::DimensionMismatch {
                expected: d,
                actual: point.len(),
                index: Some(i),
            });
        }
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("data[{i}]"),
                    index: j,
                });
            }
        }
    }

    // Run n_init restarts, keep best (lowest WCSS)
    let mut best_result: Option<KMeansResult> = None;

    // Each restart from its own seed -- `None` included, whose restarts all
    // started from the one default seed and so repeated the first.
    let base = config.seed.unwrap_or(DEFAULT_KMEANS_SEED);
    let shift_limit = config.tol * mean_feature_variance(data, d);
    for init_idx in 0..config.n_init {
        let seed = Some(base.wrapping_add(init_idx as u64));
        let result = kmeans_single(data, k, d, config.max_iter, shift_limit, seed);

        if best_result
            .as_ref()
            .is_none_or(|best| result.wcss < best.wcss)
        {
            best_result = Some(result);
        }
    }

    Ok(number_by_first_appearance(
        best_result.expect("n_init > 0 guarantees at least one result"),
    ))
}

/// The mean over features of each feature's population variance — the scale
/// a relative convergence tolerance multiplies.
fn mean_feature_variance(data: &[Vec<f64>], d: usize) -> f64 {
    let n = data.len() as f64;
    if d == 0 || data.is_empty() {
        return 0.0;
    }
    (0..d)
        .map(|j| {
            let mean = data.iter().map(|p| p[j]).sum::<f64>() / n;
            data.iter().map(|p| (p[j] - mean).powi(2)).sum::<f64>() / n
        })
        .sum::<f64>()
        / d as f64
}

/// Refuses an iteration budget of none -- no assignment would ever be made --
/// and a tolerance that is negative or not finite: centroid movement is a
/// distance, so a negative tolerance never stops the loop early and a NaN one
/// compares false with every movement.
fn check_iteration_limits(max_iter: usize, tol: f64) -> Result<(), InsightError> {
    InsightError::check_count("max_iter", max_iter, 1)?;
    InsightError::check_range("tol", tol, Bound::Closed(0.0), Bound::Unbounded)
}

/// Renumbers clusters by first appearance: the cluster of point 0 becomes 0,
/// the next cluster met while scanning the points becomes 1, and so on —
/// the numbering DBSCAN and hierarchical clustering produce. `centroids` and
/// `cluster_sizes` are reordered to match; clusters no point is assigned to
/// keep their relative order after the rest. WCSS is unchanged.
fn number_by_first_appearance(mut result: KMeansResult) -> KMeansResult {
    let k = result.centroids.len();
    let mut new_of_old = vec![usize::MAX; k];
    let mut order = Vec::with_capacity(k);
    for &l in &result.labels {
        if new_of_old[l] == usize::MAX {
            new_of_old[l] = order.len();
            order.push(l);
        }
    }
    for (old, slot) in new_of_old.iter_mut().enumerate() {
        if *slot == usize::MAX {
            *slot = order.len();
            order.push(old);
        }
    }
    for l in &mut result.labels {
        *l = new_of_old[*l];
    }
    result.centroids = order.iter().map(|&o| result.centroids[o].clone()).collect();
    result.cluster_sizes = order.iter().map(|&o| result.cluster_sizes[o]).collect();
    result
}

/// Selects the optimal K by maximizing silhouette score over a range.
///
/// ```
/// use u_insight::clustering::{auto_kmeans, KMeansConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5], vec![0.2, 0.3],
///     vec![10.0, 10.0], vec![10.5, 10.5], vec![10.2, 10.3],
///     vec![20.0, 0.0], vec![20.5, 0.5], vec![20.2, 0.3],
/// ];
/// let result = auto_kmeans(&data, 2, 5, &KMeansConfig::new(2)).unwrap();
/// assert!(result.best_k >= 2 && result.best_k <= 5);
/// assert!(result.best_silhouette > 0.0);
/// ```
pub fn auto_kmeans(
    data: &[Vec<f64>],
    k_min: usize,
    k_max: usize,
    base_config: &KMeansConfig,
) -> Result<AutoKResult, InsightError> {
    InsightError::check_count("k_min", k_min, 2)?;
    if k_max < k_min {
        return Err(InsightError::InvalidParameter {
            name: "k_max".into(),
            message: format!("must not be less than k_min ({k_min}), got {k_max}"),
        });
    }

    let mut silhouette_scores = Vec::new();
    let mut wcss_values = Vec::new();
    let mut best_k = k_min;
    let mut best_silhouette = f64::NEG_INFINITY;
    let mut best_result: Option<KMeansResult> = None;

    for k in k_min..=k_max.min(data.len()) {
        let config = KMeansConfig {
            k,
            ..base_config.clone()
        };
        let result = kmeans(data, &config)?;
        let sil = silhouette_score(data, &result.labels, k);

        wcss_values.push((k, result.wcss));
        silhouette_scores.push((k, sil));

        if sil > best_silhouette {
            best_silhouette = sil;
            best_k = k;
            best_result = Some(result);
        }
    }

    Ok(AutoKResult {
        best_k,
        best_silhouette,
        best_result: best_result.expect("at least one K tested"),
        silhouette_scores,
        wcss_values,
    })
}

// ── Silhouette Score ──────────────────────────────────────────────────

/// Computes the mean silhouette score across all data points.
///
/// Silhouette score ranges from -1 (wrong cluster) to +1 (well-separated).
/// Uses Euclidean distance. `O(n²)` time and `O(n·k)` memory — no matrix of
/// distances is kept.
///
/// Reference: Rousseeuw (1987). "Silhouettes: a graphical aid to the
/// interpretation and validation of cluster analysis."
///
/// ```
/// use u_insight::clustering::silhouette_score;
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.5],
/// ];
/// let labels = vec![0, 0, 1, 1];
/// let score = silhouette_score(&data, &labels, 2);
/// assert!(score > 0.9); // well-separated clusters
/// ```
pub fn silhouette_score(data: &[Vec<f64>], labels: &[usize], k: usize) -> f64 {
    silhouette_analysis(data, labels, k).avg
}

/// Per-sample silhouette scores plus the mean across all valid samples.
#[derive(Debug, Clone)]
pub struct SilhouetteAnalysis {
    /// Mean silhouette across all samples that had a defined silhouette
    /// (singletons and points with no other cluster present are excluded
    /// from the mean and reported as 0.0 in `per_sample`).
    pub avg: f64,
    /// Silhouette score for each input sample (length = data.len()).
    pub per_sample: Vec<f64>,
}

/// Computes per-sample silhouette scores and their mean.
///
/// Same algorithm as [`silhouette_score`], but exposes the individual `s(i)`
/// values so callers can inspect cluster-quality on a point-by-point basis
/// (e.g. for biplots, low-quality cluster diagnostics).
///
/// `O(n²)` time and `O(n·k)` memory (no matrix of distances is kept) — for very
/// large `n` the time can still be long.
///
/// ```
/// use u_insight::clustering::silhouette_samples;
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.5],
/// ];
/// let labels = vec![0, 0, 1, 1];
/// let analysis = silhouette_samples(&data, &labels, 2);
/// assert!(analysis.avg > 0.9);
/// assert_eq!(analysis.per_sample.len(), 4);
/// ```
pub fn silhouette_samples(data: &[Vec<f64>], labels: &[usize], k: usize) -> SilhouetteAnalysis {
    silhouette_analysis(data, labels, k)
}

/// Accumulators (one per row and cluster) the silhouette keeps before it falls
/// back to a pass per row: 2²⁴ of them are 128 MB, a 50,000-row table of up to
/// 335 clusters.
const SILHOUETTE_ACCUMULATORS: usize = 1 << 24;

fn silhouette_analysis(data: &[Vec<f64>], labels: &[usize], k: usize) -> SilhouetteAnalysis {
    silhouette_analysis_within(data, labels, k, SILHOUETTE_ACCUMULATORS)
}

/// The silhouette of every row, from the distance sum of each row to each
/// cluster — never the `n × n` matrix of distances (50,000 rows were 20 GB).
///
/// Every pair's distance is computed once and added to both rows' sums, in
/// ascending order of the other row, so each sum is the one the matrix gave
/// bit for bit. With more than `budget` accumulators (`n` × clusters) the sums
/// are made one row at a time instead — twice the distances, `O(clusters)`
/// memory, the same sums.
fn silhouette_analysis_within(
    data: &[Vec<f64>],
    labels: &[usize],
    k: usize,
    budget: usize,
) -> SilhouetteAnalysis {
    let n = data.len();
    let mut per_sample = vec![0.0f64; n];

    if n < 2 || k < 2 {
        return SilhouetteAnalysis {
            avg: 0.0,
            per_sample,
        };
    }

    // A label at or above `k` still has a cluster of its own to be measured
    // against; only the clusters below `k` are candidates for the neighbour.
    let slots = k.max(labels[..n].iter().max().map_or(0, |&m| m + 1));
    let mut size = vec![0usize; slots];
    for &l in &labels[..n] {
        size[l] += 1;
    }

    // s(i) from row i's distance sums to every cluster, or None for a
    // singleton or a row with no other cluster to compare with.
    let value = |i: usize, sums: &[f64]| -> Option<f64> {
        let own_cluster = labels[i];
        let same_count = size[own_cluster] - 1;
        if same_count == 0 {
            return None;
        }
        // a(i) = mean distance to other points in same cluster
        let a_i = sums[own_cluster] / same_count as f64;
        // b(i) = min over other clusters of mean distance to that cluster
        let mut b_i = f64::INFINITY;
        for c in 0..k {
            if c != own_cluster && size[c] > 0 {
                b_i = b_i.min(sums[c] / size[c] as f64);
            }
        }
        if b_i.is_infinite() {
            return None;
        }
        Some((b_i - a_i) / a_i.max(b_i))
    };

    let mut total_sil = 0.0;
    let mut valid_count = 0;
    let mut take = |i: usize, s: Option<f64>| {
        if let Some(s_i) = s {
            per_sample[i] = s_i;
            total_sil += s_i;
            valid_count += 1;
        }
    };

    if n.saturating_mul(slots) <= budget {
        let mut sums = vec![0.0f64; n * slots];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = euclidean_dist(&data[i], &data[j]);
                sums[i * slots + labels[j]] += d;
                sums[j * slots + labels[i]] += d;
            }
        }
        for i in 0..n {
            take(i, value(i, &sums[i * slots..(i + 1) * slots]));
        }
    } else {
        let mut sums = vec![0.0f64; slots];
        for i in 0..n {
            sums.iter_mut().for_each(|v| *v = 0.0);
            for j in 0..n {
                if j != i {
                    sums[labels[j]] += euclidean_dist(&data[i], &data[j]);
                }
            }
            take(i, value(i, &sums));
        }
    }

    let avg = if valid_count == 0 {
        0.0
    } else {
        total_sil / valid_count as f64
    };

    SilhouetteAnalysis { avg, per_sample }
}

// ── Internal K-Means ──────────────────────────────────────────────────

fn kmeans_single(
    data: &[Vec<f64>],
    k: usize,
    d: usize,
    max_iter: usize,
    shift_limit: f64,
    seed: Option<u64>,
) -> KMeansResult {
    let n = data.len();

    // K-Means++ initialization
    let mut centroids = kmeans_plus_plus(data, k, d, seed);
    let mut labels = vec![0usize; n];
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;

        // Assignment step
        for (i, point) in data.iter().enumerate() {
            let mut min_dist = f64::INFINITY;
            let mut best_c = 0;
            for (c, centroid) in centroids.iter().enumerate() {
                let dist = euclidean_dist_sq(point, centroid);
                if dist < min_dist {
                    min_dist = dist;
                    best_c = c;
                }
            }
            labels[i] = best_c;
        }

        // Update step: compute new centroids
        let mut new_centroids = vec![vec![0.0; d]; k];
        let mut counts = vec![0usize; k];

        for (i, point) in data.iter().enumerate() {
            let c = labels[i];
            counts[c] += 1;
            for (j, &v) in point.iter().enumerate() {
                new_centroids[c][j] += v;
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                for val in &mut new_centroids[c] {
                    *val /= counts[c] as f64;
                }
            } else {
                // Empty cluster: keep old centroid
                new_centroids[c] = centroids[c].clone();
            }
        }

        // Check convergence: total squared movement against the data's spread
        let shift: f64 = centroids
            .iter()
            .zip(new_centroids.iter())
            .map(|(old, new)| euclidean_dist_sq(old, new))
            .sum();

        centroids = new_centroids;

        if shift <= shift_limit {
            break;
        }
    }

    // Compute WCSS and cluster sizes
    let mut wcss = 0.0;
    let mut cluster_sizes = vec![0usize; k];
    for (i, point) in data.iter().enumerate() {
        let c = labels[i];
        cluster_sizes[c] += 1;
        wcss += euclidean_dist_sq(point, &centroids[c]);
    }

    KMeansResult {
        k,
        centroids,
        labels,
        wcss,
        iterations,
        cluster_sizes,
    }
}

/// The seed k-means++ draws from when the caller gives none.
const DEFAULT_KMEANS_SEED: u64 = 12345;

/// K-Means++ initialization: select k initial centroids using
/// distance-proportional probability sampling.
///
/// Reference: Arthur & Vassilvitskii (2007). "k-means++: The advantages
/// of careful seeding."
fn kmeans_plus_plus(data: &[Vec<f64>], k: usize, _d: usize, seed: Option<u64>) -> Vec<Vec<f64>> {
    let n = data.len();
    let mut centroids: Vec<Vec<f64>> = Vec::with_capacity(k);

    // Simple LCG-based random number generator for reproducibility
    let mut rng_state = seed.unwrap_or(DEFAULT_KMEANS_SEED);
    let mut next_rand = || -> f64 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng_state >> 33) as f64 / (1u64 << 31) as f64
    };

    // First centroid: random
    let first_idx = (next_rand() * n as f64) as usize % n;
    centroids.push(data[first_idx].clone());

    // Subsequent centroids: distance-proportional sampling
    let mut min_dists = vec![f64::INFINITY; n];

    for _ in 1..k {
        // Update minimum distances to nearest centroid
        let last_centroid = centroids.last().expect("at least one centroid");
        for (i, point) in data.iter().enumerate() {
            let dist = euclidean_dist_sq(point, last_centroid);
            min_dists[i] = min_dists[i].min(dist);
        }

        // Weighted random selection (distance² proportional)
        let total: f64 = min_dists.iter().sum();
        // Exactly 0 only when every point sits on a centroid; a fixed floor
        // would call points in a small unit coincident (distances are squared).
        if total <= 0.0 {
            // All points coincide: pick any remaining
            let idx = (next_rand() * n as f64) as usize % n;
            centroids.push(data[idx].clone());
            continue;
        }

        let target = next_rand() * total;
        let mut cumulative = 0.0;
        let mut chosen = 0;
        for (i, &dist) in min_dists.iter().enumerate() {
            cumulative += dist;
            if cumulative >= target {
                chosen = i;
                break;
            }
        }
        centroids.push(data[chosen].clone());
    }

    centroids
}

// ── Distance helpers ──────────────────────────────────────────────────

#[inline]
fn euclidean_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    crate::distance::squared_euclidean(a, b)
}

#[inline]
fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    euclidean_dist_sq(a, b).sqrt()
}

// ── DBSCAN ───────────────────────────────────────────────────────────

/// Configuration for DBSCAN clustering.
///
/// # Parameters
///
/// - `epsilon` — Maximum distance between two points to be considered neighbors.
/// - `min_samples` — Minimum number of points in a neighborhood (including the
///   point itself) to qualify as a core point. Must be >= 2.
#[derive(Debug, Clone)]
pub struct DbscanConfig {
    /// Maximum neighborhood distance.
    pub epsilon: f64,
    /// Minimum points in epsilon-neighborhood to form a core point.
    pub min_samples: usize,
}

impl DbscanConfig {
    /// Creates a DBSCAN config with the given epsilon and min_samples.
    ///
    /// # Panics
    ///
    /// Does not panic; validation is done in [`dbscan`].
    pub fn new(epsilon: f64, min_samples: usize) -> Self {
        Self {
            epsilon,
            min_samples,
        }
    }
}

/// Result of DBSCAN clustering.
#[derive(Debug, Clone)]
pub struct DbscanResult {
    /// Cluster label for each data point.
    /// `None` = noise point, `Some(id)` = cluster membership (0-indexed,
    /// numbered by first appearance).
    pub labels: Vec<Option<usize>>,
    /// Number of clusters discovered.
    pub n_clusters: usize,
    /// Number of noise points.
    pub noise_count: usize,
    /// Number of points in each cluster (indexed by cluster id).
    pub cluster_sizes: Vec<usize>,
    /// Whether each point is a core point.
    pub core_points: Vec<bool>,
}

/// Runs DBSCAN density-based clustering.
///
/// Discovers clusters of arbitrary shape based on local point density.
/// Points that do not belong to any cluster are labeled as noise.
///
/// # Algorithm
///
/// Ester, Kriegel, Sander, Xu (1996).
/// "A Density-Based Algorithm for Discovering Clusters in Large Spatial
/// Databases with Noise."
///
/// Complexity: one ε-neighbourhood query per point through a k-d tree — about
/// `O(n log n)` in few dimensions, `O(n²)` in many or when ε reaches most of the
/// points — and `O(n)` memory (the neighbour lists are not kept).
///
/// # Arguments
///
/// * `data` — List of points, each a `Vec<f64>` of the same dimension.
/// * `config` — DBSCAN parameters (epsilon, min_samples).
///
/// # Returns
///
/// A [`DbscanResult`] with cluster labels, noise identification, and core point flags.
///
/// # Errors
///
/// - [`InsightError::ParameterOutOfRange`] if min_samples < 2 or epsilon is not > 0
/// - [`InsightError::EmptyInput`] if data is empty
/// - [`InsightError::ValueNotFinite`] if a point holds a NaN or infinite value
/// - [`InsightError::DimensionMismatch`] if points have different dimensions
///
/// # Example
///
/// ```
/// use u_insight::clustering::{dbscan, DbscanConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.0], vec![0.0, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.0], vec![10.0, 10.5],
///     vec![50.0, 50.0], // noise point
/// ];
/// let result = dbscan(&data, &DbscanConfig::new(1.5, 2)).unwrap();
///
/// assert_eq!(result.n_clusters, 2);
/// assert_eq!(result.noise_count, 1);
/// assert!(result.labels[6].is_none()); // isolated point is noise
/// ```
pub fn dbscan(data: &[Vec<f64>], config: &DbscanConfig) -> Result<DbscanResult, InsightError> {
    let n = data.len();

    InsightError::check_count("min_samples", config.min_samples, 2)?;
    InsightError::check_range(
        "epsilon",
        config.epsilon,
        Bound::Open(0.0),
        Bound::Unbounded,
    )?;
    if n == 0 {
        return Err(InsightError::empty("data"));
    }

    let d = data[0].len();
    for (i, point) in data.iter().enumerate() {
        if point.len() != d {
            return Err(InsightError::DimensionMismatch {
                expected: d,
                actual: point.len(),
                index: Some(i),
            });
        }
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("data[{i}]"),
                    index: j,
                });
            }
        }
    }

    let eps = config.epsilon;
    let min_pts = config.min_samples;

    // A point is core when at least `min_pts` points lie within ε of it, itself
    // included: counting stops at `min_pts`, so a point in a dense region costs the
    // few cells that hold its first neighbours, not the whole neighbourhood.
    //
    // Expanding a cluster needs the neighbours of a core point that nothing has
    // claimed yet -- no label and not in the queue. Those are taken out of a pool
    // the k-d tree prunes by: a cell whose rows are all claimed is not entered, so
    // every point is met once, when it is claimed, and a core point whose
    // neighbourhood is most of the table costs what it newly claims. (Asking each
    // core point for its whole neighbourhood is `O(n²)` where clusters are denser
    // than ε is wide: 146 s on 100,000 standardized rows in 7 columns.) A claimed
    // batch is queued by ascending index -- the order a scan of every row gives,
    // which fixes which cluster claims a border point -- so the labels are those
    // of the scan, row for row.
    let tree = crate::knn::KdTree::new(data);
    let is_core = |i: usize| tree.count_within(i, eps, min_pts - 1) + 1 >= min_pts;
    let mut unclaimed = tree.unclaimed();

    // DBSCAN main loop
    let mut core_points = vec![false; n];
    let mut labels: Vec<Option<usize>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut cluster_id = 0;

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;

        core_points[i] = is_core(i);
        if !core_points[i] {
            // Will be noise or border (assigned later if reachable from a core)
            continue;
        }

        // Start a new cluster from this core point
        labels[i] = Some(cluster_id);
        unclaimed.remove(i);

        // Expand cluster using iterative BFS
        let mut queue = std::collections::VecDeque::new();
        let mut claim = |from: usize, queue: &mut std::collections::VecDeque<usize>| {
            let mut claimed = tree.take_within(from, eps, &mut unclaimed);
            claimed.sort_unstable();
            queue.extend(claimed);
        };
        claim(i, &mut queue);

        while let Some(q) = queue.pop_front() {
            labels[q] = Some(cluster_id);

            if !visited[q] {
                visited[q] = true;
                core_points[q] = is_core(q);
                if core_points[q] {
                    // Expand from this core point too
                    claim(q, &mut queue);
                }
            }
        }

        cluster_id += 1;
    }

    let n_clusters = cluster_id;
    let noise_count = labels.iter().filter(|l| l.is_none()).count();

    let mut cluster_sizes = vec![0usize; n_clusters];
    for c in labels.iter().flatten() {
        cluster_sizes[*c] += 1;
    }

    Ok(DbscanResult {
        labels,
        n_clusters,
        noise_count,
        cluster_sizes,
        core_points,
    })
}

// ── Hierarchical Agglomerative Clustering ────────────────────────────

/// Linkage criterion for hierarchical agglomerative clustering.
///
/// Determines how the distance between two clusters is computed.
///
/// # References
///
/// - Lance, G.N. & Williams, W.T. (1967). "A general theory of
///   classificatory sorting strategies: Hierarchical systems".
/// - Ward, J.H. (1963). "Hierarchical grouping to optimize an
///   objective function".
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Linkage {
    /// Minimum distance between any pair of points across clusters.
    /// Tends to produce elongated "chaining" clusters.
    Single,
    /// Maximum distance between any pair of points across clusters.
    /// Produces compact, balanced clusters.
    Complete,
    /// Weighted average (UPGMA) of pairwise distances.
    /// Good balance between single and complete linkage.
    Average,
    /// Minimizes total within-cluster variance.
    /// Requires Euclidean distances. Produces spherical, compact clusters.
    Ward,
}

/// Default upper bound on the point count accepted by [`hierarchical`].
///
/// Hierarchical clustering needs a condensed distance matrix of
/// `n(n−1)/2 × 8` bytes (≈ 400 MB at `n = 10_000`, ≈ 1.6 GB at `n = 20_000`).
/// Since the O(n²) NN-chain makes time cheap, memory is the binding constraint;
/// this guard rejects oversized inputs before they can exhaust memory (a
/// browser-tab / WASM crash). Callers can raise it, or set
/// [`HierarchicalConfig::max_points`] to `0` to disable the guard.
pub const DEFAULT_MAX_POINTS: usize = 10_000;

/// Configuration for hierarchical agglomerative clustering.
#[derive(Debug, Clone)]
pub struct HierarchicalConfig {
    /// Linkage criterion. Default: `Linkage::Ward`.
    pub linkage: Linkage,
    /// Number of flat clusters to extract. Mutually exclusive with `distance_threshold`.
    pub n_clusters: Option<usize>,
    /// Distance threshold for cutting the dendrogram. Mutually exclusive with `n_clusters`.
    pub distance_threshold: Option<f64>,
    /// Maximum number of input points (memory guard). Inputs larger than this
    /// are rejected with an error rather than allocating an O(n²) distance
    /// matrix that could exhaust memory. `0` disables the guard.
    /// Default: [`DEFAULT_MAX_POINTS`].
    pub max_points: usize,
}

impl HierarchicalConfig {
    /// Creates a config that cuts the dendrogram into `k` clusters.
    pub fn with_k(k: usize) -> Self {
        Self {
            linkage: Linkage::Ward,
            n_clusters: Some(k),
            distance_threshold: None,
            max_points: DEFAULT_MAX_POINTS,
        }
    }

    /// Creates a config that cuts the dendrogram at the given distance threshold.
    pub fn with_threshold(threshold: f64) -> Self {
        Self {
            linkage: Linkage::Ward,
            n_clusters: None,
            distance_threshold: Some(threshold),
            max_points: DEFAULT_MAX_POINTS,
        }
    }

    /// Sets the linkage criterion.
    pub fn linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }

    /// Sets the maximum input point count (memory guard). `0` disables it.
    pub fn max_points(mut self, max_points: usize) -> Self {
        self.max_points = max_points;
        self
    }
}

/// A single merge step in the dendrogram.
#[derive(Debug, Clone)]
pub struct Merge {
    /// Index of the first cluster merged (0-based; original points use 0..n,
    /// merged clusters use n, n+1, …).
    pub cluster_a: usize,
    /// Index of the second cluster merged.
    pub cluster_b: usize,
    /// Distance (height) at which the merge occurred.
    pub distance: f64,
    /// Size of the newly formed cluster.
    pub size: usize,
}

/// Result of hierarchical agglomerative clustering.
///
/// Contains the full dendrogram (merge history) and, if a cutting criterion
/// was specified, flat cluster assignments.
#[derive(Debug, Clone)]
pub struct HierarchicalResult {
    /// Merge history (dendrogram). Length = n − 1.
    /// Merges are sorted by ascending distance.
    pub merges: Vec<Merge>,
    /// Flat cluster labels (0-based, numbered by first appearance). Only
    /// present when `n_clusters` or `distance_threshold` was set in the config.
    pub labels: Option<Vec<usize>>,
    /// Number of flat clusters (if labels present).
    pub n_clusters: Option<usize>,
}

/// Performs hierarchical agglomerative clustering.
///
/// # Algorithm
///
/// 1. Initialize each data point as its own cluster.
/// 2. Compute the pairwise Euclidean distance matrix.
/// 3. Repeat n − 1 times:
///    a. Find the closest pair of clusters.
///    b. Merge them and record the merge step.
///    c. Update distances using the Lance-Williams formula for the
///    chosen linkage.
/// 4. Optionally cut the dendrogram to produce flat cluster labels.
///
/// # Complexity
///
/// Time: O(n²) — the nearest-neighbor-chain algorithm merges a reciprocal
/// nearest-neighbor pair each step (valid for the supported reducible
/// linkages), replacing the naive O(n²)-per-step min rescan that made the
/// whole procedure O(n³). For inputs in general position the resulting
/// dendrogram is identical to the naive scan.
/// Space: O(n²) — condensed distance matrix (plus O(n) working state).
///
/// # References
///
/// - Lance & Williams (1967). "A general theory of classificatory
///   sorting strategies".
/// - Murtagh & Legendre (2014). "Ward's hierarchical agglomerative
///   clustering method: which algorithms implement Ward's criterion?"
///
/// # Examples
///
/// ```
/// use u_insight::clustering::{hierarchical, HierarchicalConfig, Linkage};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5], vec![0.2, 0.3],
///     vec![10.0, 10.0], vec![10.5, 10.5], vec![10.2, 10.3],
/// ];
/// let config = HierarchicalConfig::with_k(2).linkage(Linkage::Ward);
/// let result = hierarchical(&data, &config).unwrap();
///
/// assert_eq!(result.n_clusters, Some(2));
/// let labels = result.labels.unwrap();
/// // Points in the same physical cluster should share a label
/// assert_eq!(labels[0], labels[1]);
/// assert_eq!(labels[3], labels[4]);
/// assert_ne!(labels[0], labels[3]);
/// ```
pub fn hierarchical(
    data: &[Vec<f64>],
    config: &HierarchicalConfig,
) -> Result<HierarchicalResult, InsightError> {
    let n = data.len();

    if let Some(k) = config.n_clusters {
        InsightError::check_count("n_clusters", k, 1)?;
    }
    if let Some(t) = config.distance_threshold {
        InsightError::check_range(
            "distance_threshold",
            t,
            Bound::Closed(0.0),
            Bound::Unbounded,
        )?;
    }
    if n == 0 {
        return Err(InsightError::empty("data"));
    }
    if n < 2 {
        return Err(InsightError::too_few("data", 2, n));
    }

    // Memory guard: the condensed distance matrix is O(n²), so reject oversized
    // inputs before allocating rather than risk exhausting memory. `0` disables.
    if config.max_points != 0 && n > config.max_points {
        return Err(InsightError::InvalidParameter {
            name: "max_points".into(),
            message: format!(
                "input has {n} points, exceeding max_points = {} (hierarchical clustering \
                 allocates an O(n²) distance matrix, ≈ {} MB here); reduce the input, raise \
                 max_points, or set it to 0 to disable the guard",
                config.max_points,
                (n.saturating_mul(n.saturating_sub(1)) / 2).saturating_mul(8) / (1024 * 1024),
            ),
        });
    }

    // n_clusters flat clusters need as many points.
    if let Some(k) = config.n_clusters {
        if k > n {
            return Err(InsightError::too_few("data", k, n));
        }
    }

    // Validate dimensions and values
    let d = data[0].len();
    if d == 0 {
        return Err(InsightError::DimensionMismatch {
            expected: 1,
            actual: 0,
            index: None,
        });
    }
    for (i, point) in data.iter().enumerate() {
        if point.len() != d {
            return Err(InsightError::DimensionMismatch {
                expected: d,
                actual: point.len(),
                index: Some(i),
            });
        }
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("data[{i}]"),
                    index: j,
                });
            }
        }
    }

    // Compute condensed distance matrix (upper triangle, row-major).
    // Ward uses squared Euclidean distances internally.
    let use_sq = config.linkage == Linkage::Ward;
    let cond_len = n * (n - 1) / 2;
    let mut dist = vec![0.0_f64; cond_len];
    for i in 0..n {
        for j in (i + 1)..n {
            let d_sq = euclidean_dist_sq(&data[i], &data[j]);
            dist[condensed_index(n, i, j)] = if use_sq { d_sq } else { d_sq.sqrt() };
        }
    }

    // Nearest-neighbor chain (NN-chain) agglomeration.
    //
    // The naive approach rescans all O(n²) active pairs on every merge → O(n³)
    // (a multi-second main-thread freeze at n≈3000–4000). NN-chain instead grows
    // a chain of clusters until its last two are *reciprocal* nearest neighbors,
    // which — for reducible linkages (single, complete, average, Ward, i.e. all
    // supported here) — is always safe to merge. Each cluster enters the chain
    // O(1) amortized times and each extension is an O(n) row scan, giving O(n²)
    // time and only O(n) memory beyond the distance matrix.
    //
    // Reference: Müllner (2011), "Modern hierarchical, agglomerative clustering
    // algorithms", NN-chain; Murtagh & Legendre (2014).
    let mut sizes = vec![1_usize; n]; // cluster size per slot; 0 = dissolved
    let mut merges: Vec<Merge> = Vec::with_capacity(n - 1);
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut next_seed = 0usize; // cursor for picking a fresh chain root

    for _ in 0..(n - 1) {
        if chain.is_empty() {
            while sizes[next_seed] == 0 {
                next_seed += 1;
            }
            chain.push(next_seed);
        }

        // Grow the chain until its last two clusters are reciprocal NNs.
        let (mut a, mut b, best_d);
        loop {
            let x = *chain.last().expect("chain non-empty");

            // Nearest active neighbor of x. Seed with the previous chain element
            // and only replace on a strict improvement, so ties resolve toward
            // the previous element — this guarantees the chain terminates.
            let mut y = usize::MAX;
            let mut y_d = f64::INFINITY;
            if chain.len() >= 2 {
                let prev = chain[chain.len() - 2];
                y = prev;
                y_d = dist[condensed_index(n, x.min(prev), x.max(prev))];
            }
            for c in 0..n {
                if c == x || sizes[c] == 0 {
                    continue;
                }
                let d_xc = dist[condensed_index(n, x.min(c), x.max(c))];
                if d_xc < y_d {
                    y_d = d_xc;
                    y = c;
                }
            }

            if chain.len() >= 2 && y == chain[chain.len() - 2] {
                a = x;
                b = y;
                best_d = y_d;
                chain.pop(); // remove x
                chain.pop(); // remove y
                break;
            }
            chain.push(y);
        }

        // Normalize a < b; dissolve slot a, keep slot b as the merged cluster.
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        let na = sizes[a];
        let nb = sizes[b];
        let merge_dist = if use_sq { best_d.sqrt() } else { best_d };
        merges.push(Merge {
            cluster_a: a, // original slot indices; canonicalized below
            cluster_b: b,
            distance: merge_dist,
            size: na + nb,
        });

        // Lance-Williams update of the surviving cluster b's row.
        let d_ab = best_d;
        sizes[a] = 0;
        sizes[b] = na + nb;
        for c in 0..n {
            if c == b || sizes[c] == 0 {
                continue;
            }
            let d_ac = dist[condensed_index(n, a.min(c), a.max(c))];
            let d_bc = dist[condensed_index(n, b.min(c), b.max(c))];
            let d_new = lance_williams(config.linkage, d_ac, d_bc, d_ab, na, nb, sizes[c]);
            let lo = b.min(c);
            let hi = b.max(c);
            dist[condensed_index(n, lo, hi)] = d_new;
        }
    }

    // Canonicalize the dendrogram: NN-chain emits merges in reciprocal-NN order,
    // so stable-sort by ascending height (reducibility makes this a valid
    // topological order) and relabel pair references to sequential ids
    // (original points 0..n, the i-th sorted merge → id n+i) via union-find —
    // the convention the naive scan produced and `cut_dendrogram_*` expects.
    merges.sort_by(|m1, m2| m1.distance.total_cmp(&m2.distance));
    label_merges(&mut merges, n);

    // Cut dendrogram if requested
    let (labels, n_clusters) = if let Some(k) = config.n_clusters {
        let l = cut_dendrogram_k(&merges, n, k);
        let nc = *l.iter().max().unwrap_or(&0) + 1;
        (Some(l), Some(nc))
    } else if let Some(threshold) = config.distance_threshold {
        let l = cut_dendrogram_threshold(&merges, n, threshold);
        let nc = *l.iter().max().unwrap_or(&0) + 1;
        (Some(l), Some(nc))
    } else {
        (None, None)
    };

    Ok(HierarchicalResult {
        merges,
        labels,
        n_clusters,
    })
}

/// Condensed distance matrix index for pair (i, j) where i < j.
#[inline]
fn condensed_index(n: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < j && j < n);
    i * n - i * (i + 1) / 2 + j - i - 1
}

/// Lance-Williams formula for updating cluster distances after a merge.
///
/// d(i∪j, k) = αi·d(i,k) + αj·d(j,k) + β·d(i,j) + γ·|d(i,k)-d(j,k)|
fn lance_williams(
    linkage: Linkage,
    d_ik: f64,
    d_jk: f64,
    d_ij: f64,
    si: usize,
    sj: usize,
    sk: usize,
) -> f64 {
    match linkage {
        Linkage::Single => d_ik.min(d_jk),
        Linkage::Complete => d_ik.max(d_jk),
        Linkage::Average => {
            let ni = si as f64;
            let nj = sj as f64;
            (ni * d_ik + nj * d_jk) / (ni + nj)
        }
        Linkage::Ward => {
            // Ward uses squared distances internally.
            let ni = si as f64;
            let nj = sj as f64;
            let nk = sk as f64;
            let total = ni + nj + nk;
            ((ni + nk) * d_ik + (nj + nk) * d_jk - nk * d_ij) / total
        }
    }
}

/// Cut dendrogram to produce exactly `k` flat clusters.
/// Relabels merge pair references to the canonical dendrogram id scheme after
/// the merges have been stable-sorted by ascending height.
///
/// On entry each `Merge`'s `cluster_a`/`cluster_b` are the original *slot*
/// indices (`0..n`) of the two clusters merged. On exit they are node ids in
/// the SciPy convention: original points keep `0..n`, and the `i`-th merge (in
/// the now-sorted order) forms cluster `n + i`, with `cluster_a < cluster_b`.
/// A union-find over `2n − 1` nodes resolves each slot to its current cluster.
///
/// Reference: SciPy `scipy.cluster.hierarchy` `label` / `LinkageUnionFind`.
fn label_merges(merges: &mut [Merge], n: usize) {
    // n ≥ 2 guaranteed by the caller, so 2n − 1 ≥ 3.
    let mut parent: Vec<usize> = (0..(2 * n - 1)).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]]; // path compression
            x = parent[x];
        }
        x
    }

    // The i-th merge (in sorted order) forms cluster n + i.
    for (i, merge) in merges.iter_mut().enumerate() {
        let ra = find(&mut parent, merge.cluster_a);
        let rb = find(&mut parent, merge.cluster_b);
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        merge.cluster_a = lo;
        merge.cluster_b = hi;
        let new_label = n + i;
        parent[ra] = new_label;
        parent[rb] = new_label;
    }
}

fn cut_dendrogram_k(merges: &[Merge], n: usize, k: usize) -> Vec<usize> {
    if k >= n {
        // Each point is its own cluster
        return (0..n).collect();
    }

    // We process the first (n - k) merges. The remaining merges are "cut".
    let n_merges_to_apply = n - k;

    // Union-Find
    let mut parent: Vec<usize> = (0..(2 * n)).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]]; // path compression
            x = parent[x];
        }
        x
    }

    // The i-th merge (in ascending-height order) formed cluster n + i, matching
    // the id scheme produced by `label_merges` (and mirroring the sibling
    // `cut_dendrogram_threshold`).
    for (i, merge) in merges.iter().take(n_merges_to_apply).enumerate() {
        let new_id = n + i;
        let ra = find(&mut parent, merge.cluster_a);
        let rb = find(&mut parent, merge.cluster_b);
        parent[ra] = new_id;
        parent[rb] = new_id;
        parent[new_id] = new_id;
    }

    // Assign flat labels
    let mut label_map = std::collections::HashMap::new();
    let mut next_label = 0_usize;
    let mut labels = Vec::with_capacity(n);

    for i in 0..n {
        let root = find(&mut parent, i);
        let label = label_map.entry(root).or_insert_with(|| {
            let l = next_label;
            next_label += 1;
            l
        });
        labels.push(*label);
    }

    labels
}

/// Cut dendrogram at a distance threshold.
fn cut_dendrogram_threshold(merges: &[Merge], n: usize, threshold: f64) -> Vec<usize> {
    // Apply only merges with distance <= threshold
    let mut parent: Vec<usize> = (0..(2 * n)).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for (idx, merge) in merges.iter().enumerate() {
        if merge.distance > threshold {
            break;
        }
        let new_id = n + idx;
        let ra = find(&mut parent, merge.cluster_a);
        let rb = find(&mut parent, merge.cluster_b);
        parent[ra] = new_id;
        parent[rb] = new_id;
        parent[new_id] = new_id;
    }

    let mut label_map = std::collections::HashMap::new();
    let mut next_label = 0_usize;
    let mut labels = Vec::with_capacity(n);

    for i in 0..n {
        let root = find(&mut parent, i);
        let label = label_map.entry(root).or_insert_with(|| {
            let l = next_label;
            next_label += 1;
            l
        });
        labels.push(*label);
    }

    labels
}

// ── HDBSCAN ──────────────────────────────────────────────────────────

/// Configuration for HDBSCAN (Hierarchical DBSCAN).
///
/// # Parameters
///
/// - `min_cluster_size` — Minimum points required to form a cluster.
///   Controls which splits persist in the condensed tree.
/// - `min_samples` — Core distance parameter (k in k-NN). Controls density
///   sensitivity. Defaults to `min_cluster_size` if `None`.
#[derive(Debug, Clone)]
pub struct HdbscanConfig {
    /// Minimum number of points for a cluster to be considered significant.
    /// Default: 5.
    pub min_cluster_size: usize,
    /// Number of neighbors for core-distance computation.
    /// Defaults to `min_cluster_size` if `None`.
    pub min_samples: Option<usize>,
}

impl HdbscanConfig {
    /// Creates a config with the given minimum cluster size.
    pub fn new(min_cluster_size: usize) -> Self {
        Self {
            min_cluster_size,
            min_samples: None,
        }
    }

    /// Sets the min_samples parameter for core distance computation.
    pub fn min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = Some(min_samples);
        self
    }
}

/// Result of HDBSCAN clustering.
#[derive(Debug, Clone)]
pub struct HdbscanResult {
    /// Cluster labels (0-based), numbered by first appearance. `None` means
    /// noise/outlier.
    pub labels: Vec<Option<usize>>,
    /// Membership probability for each point (0.0–1.0).
    /// Noise points have probability 0.0.
    pub probabilities: Vec<f64>,
    /// Number of clusters found (excluding noise).
    pub n_clusters: usize,
    /// Number of noise points.
    pub noise_count: usize,
    /// Cluster sizes (indexed by cluster label).
    pub cluster_sizes: Vec<usize>,
}

/// Performs HDBSCAN clustering.
///
/// # Algorithm
///
/// 1. Compute core distances (k-NN distance for each point).
/// 2. Build mutual reachability distance graph.
/// 3. Construct minimum spanning tree (Prim's algorithm).
/// 4. Build single-linkage dendrogram from MST.
/// 5. Condense the hierarchy using `min_cluster_size`.
/// 6. Extract clusters using Excess of Mass (EOM) stability.
///
/// # Complexity
///
/// Time: O(n²) — dominated by the minimum spanning tree over the
/// mutual-reachability graph (core distances come from a k-d tree).
/// Space: O(n) — no distance matrix is kept.
///
/// # References
///
/// - Campello, Moulavi & Sander (2013). "Density-Based Clustering Based
///   on Hierarchical Density Estimates". PAKDD.
/// - McInnes, Healy & Astels (2017). "hdbscan: Hierarchical density based
///   clustering". JOSS, 2(11), 205.
///
/// # Examples
///
/// ```
/// use u_insight::clustering::{hdbscan, HdbscanConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.0],
///     vec![0.0, 0.2], vec![0.1, 0.0],
///     vec![10.0, 10.0], vec![10.1, 10.1], vec![10.2, 10.0],
///     vec![10.0, 10.2], vec![10.1, 10.0],
///     vec![50.0, 50.0], // outlier
/// ];
/// let config = HdbscanConfig::new(3);
/// let result = hdbscan(&data, &config).unwrap();
///
/// assert_eq!(result.n_clusters, 2);
/// assert!(result.labels[10].is_none()); // outlier is noise
/// ```
pub fn hdbscan(data: &[Vec<f64>], config: &HdbscanConfig) -> Result<HdbscanResult, InsightError> {
    let n = data.len();
    let min_cluster_size = config.min_cluster_size;
    let min_samples = config.min_samples.unwrap_or(min_cluster_size);

    InsightError::check_count("min_cluster_size", min_cluster_size, 2)?;
    if let Some(m) = config.min_samples {
        InsightError::check_count("min_samples", m, 1)?;
    }
    if n == 0 {
        return Err(InsightError::empty("data"));
    }
    if n < 2 {
        return Err(InsightError::too_few("data", 2, n));
    }
    // A core distance is the distance to the min_samples-th neighbour (which
    // defaults to min_cluster_size); with fewer points there is none to take
    // (scikit-learn refuses this too).
    if min_samples > n {
        return Err(InsightError::too_few("data", min_samples, n));
    }

    // Validate dimensions and values
    let d = data[0].len();
    if d == 0 {
        return Err(InsightError::DimensionMismatch {
            expected: 1,
            actual: 0,
            index: None,
        });
    }
    for (i, point) in data.iter().enumerate() {
        if point.len() != d {
            return Err(InsightError::DimensionMismatch {
                expected: d,
                actual: point.len(),
                index: Some(i),
            });
        }
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("data[{i}]"),
                    index: j,
                });
            }
        }
    }

    // No cluster can reach min_cluster_size: every point is noise. (The
    // extraction below would otherwise select the whole data set as one
    // cluster smaller than the minimum.)
    if n < min_cluster_size {
        return Ok(HdbscanResult {
            labels: vec![None; n],
            probabilities: vec![0.0; n],
            n_clusters: 0,
            noise_count: n,
            cluster_sizes: Vec::new(),
        });
    }

    let mst_edges = mutual_reachability_mst(data, min_samples);

    // Phase 4: Build single-linkage dendrogram from MST
    // Sort edges by weight (ascending)
    let mut sorted_edges = mst_edges;
    sorted_edges.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    // Build dendrogram using union-find
    let mut sl_parent: Vec<usize> = (0..(2 * n)).collect();
    let mut sl_size = vec![1_usize; 2 * n];
    let mut dendrogram: Vec<(usize, usize, f64, usize)> = Vec::with_capacity(n - 1);
    let mut next_cluster = n;

    for (u, v, w) in &sorted_edges {
        let ru = uf_find(&mut sl_parent, *u);
        let rv = uf_find(&mut sl_parent, *v);
        if ru != rv {
            let new_size = sl_size[ru] + sl_size[rv];
            sl_parent[ru] = next_cluster;
            sl_parent[rv] = next_cluster;
            sl_parent[next_cluster] = next_cluster;
            sl_size[next_cluster] = new_size;
            dendrogram.push((ru, rv, *w, new_size));
            next_cluster += 1;
        }
    }

    // Phase 5: Condense the dendrogram
    let condensed = condense_tree(&dendrogram, n, min_cluster_size);

    // Phase 6: Extract clusters using EOM
    let (mut labels, probabilities) = extract_eom_clusters(&condensed, n);

    // The extraction's ids are condensed-tree node ids, neither contiguous
    // nor in any order a reader would recognise. Number clusters by first
    // appearance (as the other clustering functions do), which also makes
    // them exactly 0..n_clusters.
    let mut renumber: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for l in labels.iter_mut().flatten() {
        let next = renumber.len();
        *l = *renumber.entry(*l).or_insert(next);
    }
    let n_clusters = renumber.len();
    let noise_count = labels.iter().filter(|l| l.is_none()).count();
    let mut cluster_sizes = vec![0_usize; n_clusters];
    for &c in labels.iter().flatten() {
        cluster_sizes[c] += 1;
    }

    Ok(HdbscanResult {
        labels,
        probabilities,
        n_clusters,
        noise_count,
        cluster_sizes,
    })
}

/// Prim's algorithm for MST on dense mutual reachability graph.
/// Returns edges as (u, v, weight).
/// The minimum spanning tree of the mutual-reachability graph HDBSCAN
/// condenses (Campello, Moulavi & Sander 2013): `O(n²)` time, `O(n)` memory.
fn mutual_reachability_mst(data: &[Vec<f64>], min_samples: usize) -> Vec<(usize, usize, f64)> {
    let n = data.len();
    // Phase 1: core distances -- the distance to the (min_samples)-th nearest
    // point counting the point itself, i.e. its (min_samples - 1)-th nearest
    // other point (the nearest when min_samples is 1) -- through a k-d tree.
    // No n x n matrix is kept: at 50,000 points two of them were ~40 GB.
    let k = min_samples.min(n);
    let core_dists: Vec<f64> = if n < 2 {
        vec![0.0; n]
    } else {
        let tree = crate::knn::KdTree::new(data);
        (0..n)
            .map(|i| tree.kth_distance(i, k.saturating_sub(1).max(1)))
            .collect()
    };

    // Phase 2: mutual reachability distance, computed when an edge is looked
    // at: d_mreach(a, b) = max(core(a), core(b), d(a, b)). The rows are copied
    // into one array: Prim reads one row against all the others, `n` times.
    let dims = data.first().map_or(0, Vec::len);
    let flat: Vec<f64> = data.iter().flatten().copied().collect();
    let mreach = |i: usize, j: usize| {
        let d = crate::distance::squared_euclidean(
            &flat[i * dims..(i + 1) * dims],
            &flat[j * dims..(j + 1) * dims],
        )
        .sqrt();
        d.max(core_dists[i]).max(core_dists[j])
    };

    // Phase 3: MST via Prim's algorithm on mutual reachability graph
    prim_mst(mreach, n)
}

/// Prim's minimum spanning tree of the complete graph on `n` vertices whose
/// edge weights `weight(i, j)` gives: `O(n²)` time, `O(n)` memory.
///
/// One pass over the vertices not yet in the tree does both jobs of a round: it
/// brings each one's cheapest edge up to date with the vertex just added and,
/// as it goes, finds the next vertex to add (the lowest weight, then the lowest
/// index -- the choice a scan of every vertex in index order makes). The tree
/// vertices are not visited again, so a round costs the vertices left, not `n`.
fn prim_mst(weight: impl Fn(usize, usize) -> f64, n: usize) -> Vec<(usize, usize, f64)> {
    let mut min_edge = vec![(f64::INFINITY, 0_usize); n]; // (weight, from)
    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    // The vertices not in the tree, in ascending order: the rows, cores and edges
    // they index are then read front to back.
    let mut remaining: Vec<usize> = (1..n).collect();
    let mut added = 0; // the tree starts at vertex 0
    while !remaining.is_empty() {
        let mut best = (f64::INFINITY, usize::MAX, 0_usize); // (weight, vertex, position)
        for (position, &v) in remaining.iter().enumerate() {
            let d = weight(added, v);
            if d < min_edge[v].0 {
                min_edge[v] = (d, added);
            }
            let w = min_edge[v].0;
            if w < best.0 || (w == best.0 && v < best.1) {
                best = (w, v, position);
            }
        }
        let (w, v, position) = best;
        remaining.remove(position);
        edges.push((min_edge[v].1, v, w));
        added = v;
    }
    edges
}

/// Union-Find: find with path compression.
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Node in the condensed cluster tree.
#[derive(Debug, Clone)]
struct CondensedNode {
    parent: usize,
    child: usize,
    lambda_val: f64, // 1/distance
    child_size: usize,
}

/// Build condensed tree from single-linkage dendrogram.
fn condense_tree(
    dendrogram: &[(usize, usize, f64, usize)],
    n: usize,
    min_cluster_size: usize,
) -> Vec<CondensedNode> {
    // Build parent-child relationships from dendrogram
    // dendrogram[i] = (left, right, distance, size), node id = n + i
    let n_merges = dendrogram.len();
    let total_nodes = n + n_merges;

    // Children of each internal node
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); total_nodes];
    let mut node_size = vec![1_usize; total_nodes];
    let mut node_dist = vec![0.0_f64; total_nodes];

    for (i, (left, right, dist, size)) in dendrogram.iter().enumerate() {
        let node_id = n + i;
        children[node_id].push(*left);
        children[node_id].push(*right);
        node_size[node_id] = *size;
        node_dist[node_id] = *dist;
    }

    // Condense: traverse top-down. Relabel nodes that are too small.
    let mut condensed = Vec::new();
    let root = n + n_merges - 1;

    // BFS/DFS to condense
    // relabel[old_id] = new condensed cluster id
    let mut relabel = vec![0_usize; total_nodes];
    let mut next_condensed_id = 0_usize;
    relabel[root] = next_condensed_id;
    next_condensed_id += 1;

    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if children[node].is_empty() {
            // Leaf node (original point) — already handled when parent processed it
            continue;
        }

        let lambda = if node_dist[node] > 1e-300 {
            1.0 / node_dist[node]
        } else {
            1e300 // effectively infinite density
        };

        let left = children[node][0];
        let right = children[node][1];
        let left_size = node_size[left];
        let right_size = node_size[right];

        let left_big = left_size >= min_cluster_size;
        let right_big = right_size >= min_cluster_size;

        match (left_big, right_big) {
            (true, true) => {
                // Both children are significant: true split
                let left_id = next_condensed_id;
                next_condensed_id += 1;
                let right_id = next_condensed_id;
                next_condensed_id += 1;
                relabel[left] = left_id;
                relabel[right] = right_id;

                condensed.push(CondensedNode {
                    parent: relabel[node],
                    child: left_id,
                    lambda_val: lambda,
                    child_size: left_size,
                });
                condensed.push(CondensedNode {
                    parent: relabel[node],
                    child: right_id,
                    lambda_val: lambda,
                    child_size: right_size,
                });

                stack.push(left);
                stack.push(right);
            }
            (true, false) => {
                // Right is too small: points fall out, left continues as parent
                relabel[left] = relabel[node];
                // Record falling-out points from right subtree
                add_falling_points(
                    &mut condensed,
                    right,
                    &children,
                    &node_dist,
                    relabel[node],
                    n,
                );
                stack.push(left);
            }
            (false, true) => {
                // Left is too small: points fall out, right continues as parent
                relabel[right] = relabel[node];
                add_falling_points(
                    &mut condensed,
                    left,
                    &children,
                    &node_dist,
                    relabel[node],
                    n,
                );
                stack.push(right);
            }
            (false, false) => {
                // Both too small: all points fall out
                add_falling_points(
                    &mut condensed,
                    left,
                    &children,
                    &node_dist,
                    relabel[node],
                    n,
                );
                add_falling_points(
                    &mut condensed,
                    right,
                    &children,
                    &node_dist,
                    relabel[node],
                    n,
                );
            }
        }
    }

    condensed
}

/// Recursively add "falling out" points from a subtree to the condensed tree.
fn add_falling_points(
    condensed: &mut Vec<CondensedNode>,
    node: usize,
    children: &[Vec<usize>],
    node_dist: &[f64],
    parent_cluster: usize,
    n: usize,
) {
    if node < n {
        // Leaf: single point falls out at parent's lambda
        condensed.push(CondensedNode {
            parent: parent_cluster,
            child: node, // point index
            lambda_val: if node_dist.get(node).copied().unwrap_or(0.0) > 1e-300 {
                1.0 / node_dist[node]
            } else {
                1e300
            },
            child_size: 1,
        });
    } else {
        // Internal node: recurse into children
        let lambda = if node_dist[node] > 1e-300 {
            1.0 / node_dist[node]
        } else {
            1e300
        };
        // Add all leaves with their falling-out lambda
        let mut leaf_stack = vec![node];
        while let Some(nd) = leaf_stack.pop() {
            if nd < n {
                condensed.push(CondensedNode {
                    parent: parent_cluster,
                    child: nd,
                    lambda_val: lambda,
                    child_size: 1,
                });
            } else if !children[nd].is_empty() {
                for &ch in &children[nd] {
                    leaf_stack.push(ch);
                }
            }
        }
    }
}

/// Extract clusters from condensed tree using Excess of Mass (EOM).
fn extract_eom_clusters(condensed: &[CondensedNode], n: usize) -> (Vec<Option<usize>>, Vec<f64>) {
    if condensed.is_empty() {
        return (vec![None; n], vec![0.0; n]);
    }

    // Identify all cluster IDs (non-point nodes)
    let mut cluster_ids: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for node in condensed {
        cluster_ids.insert(node.parent);
        if node.child_size > 1 {
            cluster_ids.insert(node.child);
        }
    }

    // Compute birth lambda for each cluster (minimum lambda among its condensed entries)
    let mut birth_lambda: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for node in condensed {
        let entry = birth_lambda.entry(node.parent).or_insert(1e300);
        if node.lambda_val < *entry {
            *entry = node.lambda_val;
        }
    }

    // Compute stability for each cluster
    // S(C) = Σ_p (λ_death(p) - λ_birth(C)) for individual points in C
    let mut stability: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for &cid in &cluster_ids {
        stability.insert(cid, 0.0);
    }

    for node in condensed {
        if node.child_size == 1 {
            // Individual point falling out
            let birth = birth_lambda.get(&node.parent).copied().unwrap_or(0.0);
            let death = node.lambda_val;
            let contrib = (death - birth).max(0.0);
            *stability.entry(node.parent).or_insert(0.0) += contrib;
        }
    }

    // Find parent-child relationships among clusters
    let mut cluster_children: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for node in condensed {
        if node.child_size > 1 && cluster_ids.contains(&node.child) {
            cluster_children
                .entry(node.parent)
                .or_default()
                .push(node.child);
        }
    }

    // Find leaf clusters (no children in condensed tree)
    let leaf_clusters: Vec<usize> = cluster_ids
        .iter()
        .filter(|&&cid| !cluster_children.contains_key(&cid))
        .copied()
        .collect();

    // EOM: bottom-up selection
    let mut selected = std::collections::HashSet::new();
    for &leaf in &leaf_clusters {
        selected.insert(leaf);
    }

    // Topological order: process children before parents
    // Simple approach: repeatedly process nodes whose children are all processed
    let mut processed = std::collections::HashSet::new();
    for &leaf in &leaf_clusters {
        processed.insert(leaf);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &cid in &cluster_ids {
            if processed.contains(&cid) {
                continue;
            }
            if let Some(ch) = cluster_children.get(&cid) {
                if ch.iter().all(|c| processed.contains(c)) {
                    // All children processed: compare stability
                    let s_parent = stability.get(&cid).copied().unwrap_or(0.0);
                    let s_children: f64 = ch
                        .iter()
                        .map(|c| stability.get(c).copied().unwrap_or(0.0))
                        .sum();

                    if s_parent > s_children {
                        // Parent more stable: select parent, deselect children subtrees
                        selected.insert(cid);
                        deselect_subtree(cid, &cluster_children, &mut selected);
                        selected.insert(cid); // re-insert after deselect_subtree
                                              // Propagate parent stability upward
                    } else {
                        // Children more stable: keep children selected
                        // Propagate children stability upward
                        *stability.entry(cid).or_insert(0.0) = s_children;
                    }
                    processed.insert(cid);
                    changed = true;
                }
            }
        }
    }

    // Assign labels: map selected cluster IDs to 0-based labels
    let mut selected_sorted: Vec<usize> = selected.iter().copied().collect();
    selected_sorted.sort();
    let label_map: std::collections::HashMap<usize, usize> = selected_sorted
        .iter()
        .enumerate()
        .map(|(i, &cid)| (cid, i))
        .collect();

    // Assign each point to its selected cluster
    // Point → which clusters contain it → find the deepest selected cluster
    let mut point_cluster: Vec<Option<usize>> = vec![None; n];
    let mut point_lambda: Vec<f64> = vec![0.0; n];

    for node in condensed {
        if node.child_size == 1 && node.child < n {
            // This point belongs to node.parent cluster
            // Walk up to find which selected cluster contains it
            let mut cluster = node.parent;
            while !selected.contains(&cluster) {
                // Find parent of this cluster in condensed tree
                let parent_of = condensed
                    .iter()
                    .find(|cn| cn.child == cluster && cn.child_size > 1)
                    .map(|cn| cn.parent);
                match parent_of {
                    Some(p) => cluster = p,
                    None => break,
                }
            }
            if selected.contains(&cluster) {
                if let Some(&label) = label_map.get(&cluster) {
                    point_cluster[node.child] = Some(label);
                    point_lambda[node.child] = node.lambda_val;
                }
            }
        }
    }

    // Compute probabilities
    // For each selected cluster, compute max lambda (max death lambda among its points)
    let mut cluster_max_lambda: std::collections::HashMap<usize, f64> =
        std::collections::HashMap::new();
    for (i, label) in point_cluster.iter().enumerate() {
        if let Some(l) = label {
            if let Some(&cid) = selected_sorted.get(*l) {
                let entry = cluster_max_lambda.entry(cid).or_insert(0.0_f64);
                if point_lambda[i] > *entry {
                    *entry = point_lambda[i];
                }
            }
        }
    }

    let mut probabilities = vec![0.0_f64; n];
    for (i, label) in point_cluster.iter().enumerate() {
        if let Some(l) = label {
            if let Some(&cid) = selected_sorted.get(*l) {
                let birth = birth_lambda.get(&cid).copied().unwrap_or(0.0);
                let max_lam = cluster_max_lambda.get(&cid).copied().unwrap_or(birth);
                let range = max_lam - birth;
                if range.is_finite() && range > 0.0 && point_lambda[i].is_finite() {
                    probabilities[i] = ((point_lambda[i] - birth) / range).clamp(0.0, 1.0);
                } else {
                    probabilities[i] = 1.0;
                }
            }
        }
    }

    (point_cluster, probabilities)
}

/// Deselect all descendants of a cluster.
fn deselect_subtree(
    cluster: usize,
    cluster_children: &std::collections::HashMap<usize, Vec<usize>>,
    selected: &mut std::collections::HashSet<usize>,
) {
    if let Some(ch) = cluster_children.get(&cluster) {
        for &c in ch {
            selected.remove(&c);
            deselect_subtree(c, cluster_children, selected);
        }
    }
}

// ── Cluster Validation Metrics ─────────────────────────────────────────

/// Computes the Calinski-Harabasz index (Variance Ratio Criterion).
///
/// Measures the ratio of between-cluster dispersion to within-cluster dispersion.
/// Higher values indicate better-defined clusters.
///
/// # Arguments
///
/// * `data` — data points, each inner Vec is one observation
/// * `labels` — cluster label for each point (0-indexed)
/// * `k` — number of clusters
///
/// # Returns
///
/// The CH score, or 0.0 if k < 2, n <= k, or all points are identical.
///
/// # Reference
///
/// Calinski & Harabasz (1974). "A dendrite method for cluster analysis."
///
/// ```
/// use u_insight::clustering::{kmeans, calinski_harabasz, KMeansConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.5],
/// ];
/// let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
/// let ch = calinski_harabasz(&data, &result.labels, result.k);
/// assert!(ch > 10.0); // well-separated clusters
/// ```
pub fn calinski_harabasz(data: &[Vec<f64>], labels: &[usize], k: usize) -> f64 {
    let n = data.len();
    if k < 2 || n <= k || data.is_empty() {
        return 0.0;
    }

    let dims = data[0].len();
    if dims == 0 {
        return 0.0;
    }

    // Global centroid
    let mut global = vec![0.0; dims];
    for point in data {
        for (g, &v) in global.iter_mut().zip(point.iter()) {
            *g += v;
        }
    }
    for g in &mut global {
        *g /= n as f64;
    }

    // Per-cluster centroids and sizes
    let mut centroids = vec![vec![0.0; dims]; k];
    let mut sizes = vec![0usize; k];
    for (i, point) in data.iter().enumerate() {
        let c = labels[i];
        if c >= k {
            continue;
        }
        sizes[c] += 1;
        for (cj, &v) in centroids[c].iter_mut().zip(point.iter()) {
            *cj += v;
        }
    }
    for c in 0..k {
        if sizes[c] > 0 {
            for cj in &mut centroids[c] {
                *cj /= sizes[c] as f64;
            }
        }
    }

    // BCSS (between-cluster sum of squares)
    let mut bcss = 0.0;
    for c in 0..k {
        if sizes[c] == 0 {
            continue;
        }
        let dist_sq: f64 = centroids[c]
            .iter()
            .zip(global.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        bcss += sizes[c] as f64 * dist_sq;
    }

    // WCSS (within-cluster sum of squares)
    let mut wcss = 0.0;
    for (i, point) in data.iter().enumerate() {
        let c = labels[i];
        if c >= k {
            continue;
        }
        let dist_sq: f64 = point
            .iter()
            .zip(centroids[c].iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        wcss += dist_sq;
    }

    if wcss < 1e-300 {
        return 0.0; // all points identical within clusters
    }

    (bcss / (k - 1) as f64) / (wcss / (n - k) as f64)
}

/// Computes the Davies-Bouldin index.
///
/// Measures the average similarity between each cluster and its most similar
/// cluster. Lower values indicate better clustering.
///
/// # Arguments
///
/// * `data` — data points, each inner Vec is one observation
/// * `labels` — cluster label for each point (0-indexed)
/// * `k` — number of clusters
///
/// # Returns
///
/// The DB score, or 0.0 if k < 2.
///
/// # Reference
///
/// Davies & Bouldin (1979). "A cluster separation measure."
///
/// ```
/// use u_insight::clustering::{kmeans, davies_bouldin, KMeansConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5],
///     vec![10.0, 10.0], vec![10.5, 10.5],
/// ];
/// let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
/// let db = davies_bouldin(&data, &result.labels, result.k);
/// assert!(db < 1.0); // well-separated clusters → low DB
/// ```
pub fn davies_bouldin(data: &[Vec<f64>], labels: &[usize], k: usize) -> f64 {
    let n = data.len();
    if k < 2 || n == 0 {
        return 0.0;
    }

    let dims = data[0].len();
    if dims == 0 {
        return 0.0;
    }

    // Per-cluster centroids and sizes
    let mut centroids = vec![vec![0.0; dims]; k];
    let mut sizes = vec![0usize; k];
    for (i, point) in data.iter().enumerate() {
        let c = labels[i];
        if c >= k {
            continue;
        }
        sizes[c] += 1;
        for (cj, &v) in centroids[c].iter_mut().zip(point.iter()) {
            *cj += v;
        }
    }
    for c in 0..k {
        if sizes[c] > 0 {
            for cj in &mut centroids[c] {
                *cj /= sizes[c] as f64;
            }
        }
    }

    // Scatter S_i: average Euclidean distance from points to centroid
    let mut scatter = vec![0.0; k];
    for (i, point) in data.iter().enumerate() {
        let c = labels[i];
        if c >= k {
            continue;
        }
        let dist: f64 = point
            .iter()
            .zip(centroids[c].iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        scatter[c] += dist;
    }
    for c in 0..k {
        if sizes[c] > 0 {
            scatter[c] /= sizes[c] as f64;
        }
    }

    // DB = (1/k) * Σ max_j≠i R_ij, where R_ij = (S_i + S_j) / d(c_i, c_j)
    let mut db_sum = 0.0;
    for i in 0..k {
        if sizes[i] == 0 {
            continue;
        }
        let mut max_ratio = 0.0f64;
        for j in 0..k {
            if i == j || sizes[j] == 0 {
                continue;
            }
            let centroid_dist: f64 = centroids[i]
                .iter()
                .zip(centroids[j].iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let ratio = if centroid_dist < 1e-300 {
                // Identical centroids — use large ratio
                (scatter[i] + scatter[j]) * 1e10
            } else {
                (scatter[i] + scatter[j]) / centroid_dist
            };
            max_ratio = max_ratio.max(ratio);
        }
        db_sum += max_ratio;
    }

    db_sum / k as f64
}

// ── Mini-Batch K-Means ───────────────────────────────────────────────

/// Configuration for Mini-Batch K-Means.
#[derive(Debug, Clone)]
pub struct MiniBatchKMeansConfig {
    /// Number of clusters.
    pub k: usize,
    /// Batch size (number of samples per mini-batch). Default: 100.
    pub batch_size: usize,
    /// Maximum iterations, at least 1. Default: 100.
    pub max_iter: usize,
    /// Convergence tolerance, a finite number `>= 0`, relative to the data as
    /// [`KMeansConfig::tol`] is. Default: 1e-4.
    pub tol: f64,
    /// Random seed. Default: Some(42).
    pub seed: Option<u64>,
}

impl MiniBatchKMeansConfig {
    /// Creates a config with the given k and default batch size.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            batch_size: 100,
            max_iter: 100,
            tol: 1e-4,
            seed: Some(42),
        }
    }

    /// Sets the batch size.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Sets the random seed.
    pub fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }
}

/// Runs Mini-Batch K-Means clustering (Sculley, 2010).
///
/// Mini-Batch K-Means is a faster variant of K-Means that uses random
/// subsamples (mini-batches) instead of the full dataset for centroid
/// updates. It converges faster with slightly worse WCSS.
///
/// Reference: Sculley (2010). "Web-scale k-means clustering", WWW.
///
/// ```
/// use u_insight::clustering::{mini_batch_kmeans, MiniBatchKMeansConfig};
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5], vec![0.2, 0.3],
///     vec![10.0, 10.0], vec![10.5, 10.5], vec![10.2, 10.3],
/// ];
/// let config = MiniBatchKMeansConfig::new(2).batch_size(4);
/// let result = mini_batch_kmeans(&data, &config).unwrap();
/// assert_eq!(result.k, 2);
/// assert_eq!(result.labels.len(), 6);
/// ```
pub fn mini_batch_kmeans(
    data: &[Vec<f64>],
    config: &MiniBatchKMeansConfig,
) -> Result<KMeansResult, InsightError> {
    let n = data.len();
    let k = config.k;

    InsightError::check_count("k", k, 1)?;
    // An empty batch would never move a centroid.
    InsightError::check_count("batch_size", config.batch_size, 1)?;
    check_iteration_limits(config.max_iter, config.tol)?;
    if n == 0 {
        return Err(InsightError::empty("data"));
    }
    if k > n {
        return Err(InsightError::too_few("data", k, n));
    }
    let shift_limit = config.tol * mean_feature_variance(data, data[0].len());

    let d = data[0].len();
    for (i, point) in data.iter().enumerate() {
        if point.len() != d {
            return Err(InsightError::DimensionMismatch {
                expected: d,
                actual: point.len(),
                index: Some(i),
            });
        }
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(InsightError::ValueNotFinite {
                    column: format!("data[{i}]"),
                    index: j,
                });
            }
        }
    }

    let batch_size = config.batch_size.min(n);

    // K-Means++ initialization on full dataset
    let mut centroids = kmeans_plus_plus(data, k, d, config.seed);

    // Per-centroid update count for learning rate
    let mut centroid_counts = vec![0u64; k];
    let mut rng_state = config.seed.unwrap_or(42);
    let mut iterations = 0;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        // Sample a mini-batch (Fisher-Yates partial shuffle indices)
        let batch_indices = sample_indices(n, batch_size, &mut rng_state);

        // Assign batch points to nearest centroid
        let mut batch_labels = vec![0usize; batch_size];
        for (bi, &idx) in batch_indices.iter().enumerate() {
            let point = &data[idx];
            let mut min_dist = f64::INFINITY;
            let mut best_c = 0;
            for (c, centroid) in centroids.iter().enumerate() {
                let dist = euclidean_dist_sq(point, centroid);
                if dist < min_dist {
                    min_dist = dist;
                    best_c = c;
                }
            }
            batch_labels[bi] = best_c;
        }

        // Update centroids using streaming average
        let old_centroids: Vec<Vec<f64>> = centroids.clone();

        for (bi, &idx) in batch_indices.iter().enumerate() {
            let c = batch_labels[bi];
            centroid_counts[c] += 1;
            let eta = 1.0 / centroid_counts[c] as f64;
            let point = &data[idx];
            for (j, &v) in point.iter().enumerate() {
                centroids[c][j] += eta * (v - centroids[c][j]);
            }
        }

        // Check convergence, relative to the data's spread as `kmeans` does
        let shift: f64 = centroids
            .iter()
            .zip(old_centroids.iter())
            .map(|(new, old)| euclidean_dist_sq(new, old))
            .sum();

        if shift <= shift_limit {
            break;
        }
    }

    // Final assignment on full dataset
    let mut labels = vec![0usize; n];
    let mut cluster_sizes = vec![0usize; k];
    let mut wcss = 0.0;

    for (i, point) in data.iter().enumerate() {
        let mut min_dist = f64::INFINITY;
        let mut best_c = 0;
        for (c, centroid) in centroids.iter().enumerate() {
            let dist = euclidean_dist_sq(point, centroid);
            if dist < min_dist {
                min_dist = dist;
                best_c = c;
            }
        }
        labels[i] = best_c;
        cluster_sizes[best_c] += 1;
        wcss += min_dist;
    }

    Ok(number_by_first_appearance(KMeansResult {
        k,
        centroids,
        labels,
        wcss,
        iterations,
        cluster_sizes,
    }))
}

/// Simple LCG-based pseudorandom index sampling (no external dependency).
fn sample_indices(n: usize, count: usize, state: &mut u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n).collect();
    // Partial Fisher-Yates shuffle
    for i in 0..count {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = i + (*state >> 33) as usize % (n - i);
        indices.swap(i, j);
    }
    indices.truncate(count);
    indices
}

// ── Gap Statistic ────────────────────────────────────────────────────

/// Result of gap statistic computation.
#[derive(Debug, Clone)]
pub struct GapStatResult {
    /// Optimal K selected by the gap criterion.
    pub best_k: usize,
    /// Gap values for each K tested.
    pub gap_values: Vec<(usize, f64)>,
    /// Standard errors for each K.
    pub std_errors: Vec<(usize, f64)>,
}

/// Computes the gap statistic for optimal K selection (Tibshirani et al. 2001).
///
/// Compares within-cluster dispersion against that of reference data without
/// clusters, drawn uniformly over the box aligned with the principal
/// components of the data (choice (b) of the paper). A box aligned with the
/// features instead would be emptier than the data wherever features are
/// correlated, and the correlation would read as clusters.
///
/// Gap(k) = E*\[log(W_k)\] - log(W_k)
///
/// Selects the smallest k such that Gap(k) >= Gap(k+1) - s_{k+1}; 1 says
/// that no split is better than none. Data on a curve (a ring, an arc) has no
/// box that fits it and can still be split into several groups.
///
/// Reference: Tibshirani, Walther & Hastie (2001). "Estimating the number of
/// clusters in a data set via the gap statistic", JRSS-B.
///
/// # Arguments
///
/// * `data` — Input data points.
/// * `k_min` — Minimum K to test (>= 1).
/// * `k_max` — Maximum K to test (<= the number of points).
/// * `n_refs` — Number of reference datasets (>= 1; 10 is usual).
///
/// A k whose clustering fails (non-finite data, for one) fails the call:
/// the result never reports a k it did not evaluate.
/// * `seed` — Random seed.
///
/// ```
/// use u_insight::clustering::gap_statistic;
///
/// let data = vec![
///     vec![0.0, 0.0], vec![0.5, 0.5], vec![0.2, 0.3],
///     vec![10.0, 10.0], vec![10.5, 10.5], vec![10.2, 10.3],
/// ];
/// let result = gap_statistic(&data, 1, 4, 10, 42).unwrap();
/// assert!(result.best_k >= 1 && result.best_k <= 4);
/// ```
pub fn gap_statistic(
    data: &[Vec<f64>],
    k_min: usize,
    k_max: usize,
    n_refs: usize,
    seed: u64,
) -> Result<GapStatResult, InsightError> {
    let n = data.len();
    InsightError::check_count("k_min", k_min, 1)?;
    if k_max < k_min {
        return Err(InsightError::InvalidParameter {
            name: "k_max".into(),
            message: format!("must not be less than k_min ({k_min}), got {k_max}"),
        });
    }
    InsightError::check_count("n_refs", n_refs, 1)?;
    if n == 0 {
        return Err(InsightError::empty("data"));
    }
    // Clustering into k_max groups needs k_max points.
    if k_max > n {
        return Err(InsightError::too_few("data", k_max, n));
    }

    // W_k depends on distances alone, so the reference data stay in the
    // coordinates of the components: rotating them back would change nothing.
    let (mins, maxs, total) = principal_box(data)?;
    let d = mins.len();

    // Groups of identical points leave no dispersion, and its logarithm has no
    // value: count it as the rounding level of the data, whatever their unit.
    let log_dispersion = |w: f64| {
        if total > 0.0 {
            w.max(f64::EPSILON * total).ln()
        } else {
            0.0
        }
    };

    let mut rng_state = seed;

    let mut gap_values = Vec::new();
    let mut std_errors = Vec::new();

    for k in k_min..=k_max {
        // WCSS on actual data
        let config = KMeansConfig {
            k,
            max_iter: 100,
            tol: 1e-6,
            n_init: 3,
            seed: Some(seed),
        };
        let actual_wcss = kmeans(data, &config)?.wcss;

        let log_w = log_dispersion(actual_wcss);

        // Reference datasets. One start is enough here: three choose the same
        // k, on data with clusters and without, at three times the cost.
        let mut ref_log_ws = Vec::with_capacity(n_refs);
        for b in 0..n_refs {
            let ref_data = generate_uniform_data(n, d, &mins, &maxs, &mut rng_state);

            let ref_config = KMeansConfig {
                k,
                max_iter: 100,
                tol: 1e-6,
                n_init: 1,
                seed: Some(seed.wrapping_add(b as u64 * 1000)),
            };
            let r = kmeans(&ref_data, &ref_config)?;
            ref_log_ws.push(log_dispersion(r.wcss));
        }

        let b_count = ref_log_ws.len() as f64;
        let mean_ref_log_w: f64 = ref_log_ws.iter().sum::<f64>() / b_count;

        let gap = mean_ref_log_w - log_w;

        // Standard deviation
        let variance: f64 = ref_log_ws
            .iter()
            .map(|&lw| (lw - mean_ref_log_w).powi(2))
            .sum::<f64>()
            / b_count;
        let s_k = variance.sqrt() * (1.0 + 1.0 / b_count).sqrt();

        gap_values.push((k, gap));
        std_errors.push((k, s_k));
    }

    // Selection criterion: smallest k where Gap(k) >= Gap(k+1) - s_{k+1}
    let best_k = if gap_values.len() < 2 {
        k_min
    } else {
        let mut selected = k_max;
        for i in 0..gap_values.len() - 1 {
            let gap_k = gap_values[i].1;
            let gap_next = gap_values[i + 1].1;
            let s_next = std_errors[i + 1].1;

            if gap_k >= gap_next - s_next {
                selected = gap_values[i].0;
                break;
            }
        }
        selected
    };

    Ok(GapStatResult {
        best_k,
        gap_values,
        std_errors,
    })
}

/// The range of the data along each of its principal components, and the sum
/// of squares about their mean.
fn principal_box(data: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<f64>, f64), InsightError> {
    let d = data[0].len();
    if data.len() < 2 {
        return Ok((vec![0.0; d], vec![0.0; d], 0.0)); // one point: a box of no size
    }
    let scores = pca(data, &PcaConfig::new(d))?.scores;
    let mut mins = vec![f64::INFINITY; d];
    let mut maxs = vec![f64::NEG_INFINITY; d];
    for score in &scores {
        for (j, &v) in score.iter().enumerate() {
            mins[j] = mins[j].min(v);
            maxs[j] = maxs[j].max(v);
        }
    }
    let total = scores.iter().flatten().map(|v| v * v).sum();
    Ok((mins, maxs, total))
}

/// Generates uniform random data within the given bounding box.
fn generate_uniform_data(
    n: usize,
    d: usize,
    mins: &[f64],
    maxs: &[f64],
    state: &mut u64,
) -> Vec<Vec<f64>> {
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        let mut point = Vec::with_capacity(d);
        for j in 0..d {
            // LCG for random float in [min, max]
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (*state >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
            point.push(mins[j] + u * (maxs[j] - mins[j]));
        }
        data.push(point);
    }
    data
}

// ── Tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn is_first_appearance(labels: impl IntoIterator<Item = usize>) -> bool {
        let mut next = 0;
        for l in labels {
            if l > next {
                return false;
            }
            if l == next {
                next += 1;
            }
        }
        true
    }

    /// `min_samples` above the number of points has no k-th neighbour to
    /// take a core distance from; it is refused (as scikit-learn does), not
    /// clamped. It defaults to `min_cluster_size`, so an oversized cluster
    /// size with no explicit `min_samples` is refused the same way.
    /// The tree as HDBSCAN built it before: every distance in an n x n
    /// matrix, core distances by sorting a row, Prim over a dense matrix.
    fn dense_mutual_reachability_mst(
        data: &[Vec<f64>],
        min_samples: usize,
    ) -> Vec<(usize, usize, f64)> {
        let n = data.len();
        let mut dist = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = euclidean_dist(&data[i], &data[j]);
                dist[i * n + j] = d;
                dist[j * n + i] = d;
            }
        }
        let k = min_samples.min(n);
        let core: Vec<f64> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| dist[i * n + j])
                    .collect();
                row.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if k <= 1 {
                    row.first().copied().unwrap_or(0.0)
                } else {
                    row.get(k - 2)
                        .copied()
                        .unwrap_or(row.last().copied().unwrap_or(0.0))
                }
            })
            .collect();
        let mut mreach = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = dist[i * n + j].max(core[i]).max(core[j]);
                mreach[i * n + j] = d;
                mreach[j * n + i] = d;
            }
        }
        prim_mst_reference(|i, j| mreach[i * n + j], n)
    }

    /// Prim as it was written first: a scan of every vertex in index order to
    /// find the next one, another to update the edges.
    fn prim_mst_reference(
        weight: impl Fn(usize, usize) -> f64,
        n: usize,
    ) -> Vec<(usize, usize, f64)> {
        let mut in_mst = vec![false; n];
        let mut min_edge = vec![(f64::INFINITY, 0_usize); n]; // (weight, from)
        let mut edges = Vec::with_capacity(n - 1);

        // Start from vertex 0
        in_mst[0] = true;
        for (j, edge) in min_edge.iter_mut().enumerate().skip(1) {
            *edge = (weight(0, j), 0); // dist from vertex 0
        }

        for _ in 0..(n - 1) {
            // Find minimum edge from MST to non-MST vertex
            let mut best_v = 0;
            let mut best_w = f64::INFINITY;
            for v in 0..n {
                if !in_mst[v] && min_edge[v].0 < best_w {
                    best_w = min_edge[v].0;
                    best_v = v;
                }
            }

            in_mst[best_v] = true;
            edges.push((min_edge[best_v].1, best_v, best_w));

            // Update min edges
            for v in 0..n {
                if !in_mst[v] {
                    let d = weight(best_v, v);
                    if d < min_edge[v].0 {
                        min_edge[v] = (d, best_v);
                    }
                }
            }
        }

        edges
    }

    #[test]
    fn the_spanning_tree_is_the_one_the_dense_matrices_gave() {
        let mut s = 11_u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for (n, dims) in [(2usize, 1usize), (30, 2), (250, 2), (250, 5)] {
            let data: Vec<Vec<f64>> = (0..n)
                .map(|r| match r % 4 {
                    0 => vec![(r % 3) as f64; dims], // duplicates and ties
                    1 => (0..dims).map(|_| 40.0 + next()).collect(),
                    _ => (0..dims).map(|_| next() * 10.0).collect(),
                })
                .collect();
            for min_samples in [1, 2, 5, 12] {
                let got = mutual_reachability_mst(&data, min_samples);
                let want = dense_mutual_reachability_mst(&data, min_samples);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(
                        (g.0, g.1, g.2.to_bits()),
                        (w.0, w.1, w.2.to_bits()),
                        "n {n} dims {dims} min_samples {min_samples}"
                    );
                }
            }
        }
    }

    #[test]
    fn hdbscan_refuses_min_samples_above_n() {
        let data: Vec<Vec<f64>> = (0..30)
            .map(|i| vec![(i % 3) as f64 * 10.0 + i as f64 * 0.01])
            .collect();
        assert_eq!(
            hdbscan(&data, &HdbscanConfig::new(5).min_samples(31)).unwrap_err(),
            InsightError::too_few("data", 31, 30)
        );
        assert_eq!(
            hdbscan(&data, &HdbscanConfig::new(1000)).unwrap_err(),
            InsightError::too_few("data", 1000, 30)
        );
    }

    /// No cluster can reach a `min_cluster_size` larger than the data: every
    /// point is noise. It used to come back as one cluster holding them all.
    #[test]
    fn hdbscan_min_cluster_size_above_n_is_all_noise() {
        let data: Vec<Vec<f64>> = (0..30)
            .map(|i| vec![(i % 3) as f64 * 10.0 + i as f64 * 0.01])
            .collect();
        let r = hdbscan(&data, &HdbscanConfig::new(1000).min_samples(3)).unwrap();
        assert_eq!(r.n_clusters, 0, "labels {:?}", r.labels);
        assert!(r.labels.iter().all(Option::is_none));
        assert_eq!(r.noise_count, 30);
        assert!(r.cluster_sizes.is_empty());
    }

    /// The numbering contract k-means now follows is the one the other
    /// clustering functions already had; this pins it for all of them.
    #[test]
    fn every_clustering_numbers_clusters_by_first_appearance() {
        let data: Vec<Vec<f64>> = [10.0, 11.0, 0.0, 1.0, 20.0, 21.0, 0.5, 10.5, 20.5, 0.2]
            .iter()
            .map(|&x| vec![x, 0.0])
            .collect();
        let db = dbscan(&data, &DbscanConfig::new(1.2, 2)).unwrap();
        assert!(
            is_first_appearance(db.labels.iter().flatten().copied()),
            "dbscan {:?}",
            db.labels
        );
        for linkage in [
            Linkage::Single,
            Linkage::Complete,
            Linkage::Average,
            Linkage::Ward,
        ] {
            let mut cfg = HierarchicalConfig::with_k(3);
            cfg.linkage = linkage;
            let h = hierarchical(&data, &cfg).unwrap();
            let labels = h.labels.expect("n_clusters set");
            assert!(
                is_first_appearance(labels.iter().copied()),
                "{linkage:?} {labels:?}"
            );
        }
        let hd = hdbscan(&data, &HdbscanConfig::new(2)).unwrap();
        assert!(
            is_first_appearance(hd.labels.iter().flatten().copied()),
            "hdbscan {:?}",
            hd.labels
        );
    }

    /// Clusters are numbered by first appearance — the point with the lowest
    /// index is in cluster 0, the first point outside it in cluster 1, … —
    /// the same numbering DBSCAN and hierarchical clustering produce, and
    /// `centroids`/`cluster_sizes` follow the labels.
    #[test]
    fn kmeans_numbers_clusters_by_first_appearance() {
        let data = vec![
            vec![1.0, 1.0],
            vec![1.5, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 7.0],
            vec![3.5, 5.0],
            vec![4.5, 5.0],
            vec![3.5, 4.5],
        ];
        let assert_first_appearance = |r: &KMeansResult| {
            let mut next = 0;
            for &l in &r.labels {
                assert!(
                    l <= next,
                    "labels {:?} not in first-appearance order",
                    r.labels
                );
                if l == next {
                    next += 1;
                }
            }
            // Centroids and sizes follow the renumbered labels: each point's
            // label is its nearest centroid, and sizes count the labels.
            for (p, &l) in data.iter().zip(&r.labels) {
                let d = |c: &Vec<f64>| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                let nearest = r.centroids.iter().map(d).fold(f64::INFINITY, f64::min);
                assert!(
                    (d(&r.centroids[l]) - nearest).abs() < 1e-9,
                    "centroid {l} does not follow its label"
                );
            }
            for (c, &size) in r.cluster_sizes.iter().enumerate() {
                assert_eq!(size, r.labels.iter().filter(|&&l| l == c).count());
            }
        };
        let r = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        assert_eq!(r.labels, vec![0, 0, 1, 1, 1, 1, 1]);
        assert_first_appearance(&r);
        for k in 1..=4 {
            for seed in 0..20 {
                let mut cfg = KMeansConfig::new(k);
                cfg.seed = Some(seed);
                assert_first_appearance(&kmeans(&data, &cfg).unwrap());
                let mut mb = MiniBatchKMeansConfig::new(k);
                mb.seed = Some(seed);
                assert_first_appearance(&mini_batch_kmeans(&data, &mb).unwrap());
            }
        }
    }

    fn make_two_clusters() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.0],
            vec![0.5, 0.5],
            vec![0.2, 0.3],
            vec![0.1, 0.4],
            vec![10.0, 10.0],
            vec![10.5, 10.5],
            vec![10.2, 10.3],
            vec![10.1, 10.4],
        ]
    }

    fn make_three_clusters() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.0],
            vec![0.5, 0.5],
            vec![0.2, 0.3],
            vec![10.0, 0.0],
            vec![10.5, 0.5],
            vec![10.2, 0.3],
            vec![5.0, 10.0],
            vec![5.5, 10.5],
            vec![5.2, 10.3],
        ]
    }

    // ── Basic K-Means ────────────────────────────────────────────

    #[test]
    fn kmeans_two_clusters() {
        let data = make_two_clusters();
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();

        assert_eq!(result.k, 2);
        assert_eq!(result.labels.len(), 8);

        // First 4 points should be in same cluster
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[0], result.labels[2]);
        assert_eq!(result.labels[0], result.labels[3]);

        // Last 4 points should be in same cluster
        assert_eq!(result.labels[4], result.labels[5]);
        assert_eq!(result.labels[4], result.labels[6]);
        assert_eq!(result.labels[4], result.labels[7]);

        // Different clusters
        assert_ne!(result.labels[0], result.labels[4]);
    }

    #[test]
    fn kmeans_three_clusters() {
        let data = make_three_clusters();
        let result = kmeans(&data, &KMeansConfig::new(3)).unwrap();

        assert_eq!(result.k, 3);

        // Each group of 3 should share a label
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[0], result.labels[2]);
        assert_eq!(result.labels[3], result.labels[4]);
        assert_eq!(result.labels[3], result.labels[5]);
        assert_eq!(result.labels[6], result.labels[7]);
        assert_eq!(result.labels[6], result.labels[8]);

        // All three groups should have different labels
        assert_ne!(result.labels[0], result.labels[3]);
        assert_ne!(result.labels[0], result.labels[6]);
        assert_ne!(result.labels[3], result.labels[6]);
    }

    #[test]
    fn kmeans_single_cluster() {
        let data = vec![vec![1.0, 2.0], vec![1.5, 2.5], vec![1.2, 2.3]];
        let result = kmeans(&data, &KMeansConfig::new(1)).unwrap();
        assert_eq!(result.k, 1);
        assert!(result.labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn kmeans_cluster_sizes() {
        let data = make_two_clusters();
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        assert_eq!(result.cluster_sizes.iter().sum::<usize>(), 8);
        // Each cluster should have 4 points
        let mut sizes = result.cluster_sizes.clone();
        sizes.sort();
        assert_eq!(sizes, vec![4, 4]);
    }

    #[test]
    fn kmeans_wcss_decreases_with_k() {
        let data = make_three_clusters();
        let r2 = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        let r3 = kmeans(&data, &KMeansConfig::new(3)).unwrap();
        assert!(r3.wcss < r2.wcss, "WCSS should decrease with more clusters");
    }

    // ── Error cases ──────────────────────────────────────────────

    #[test]
    fn kmeans_empty_data() {
        let data: Vec<Vec<f64>> = vec![];
        assert!(kmeans(&data, &KMeansConfig::new(2)).is_err());
    }

    #[test]
    fn kmeans_k_zero() {
        let data = vec![vec![1.0]];
        assert!(kmeans(&data, &KMeansConfig::new(0)).is_err());
    }

    #[test]
    fn kmeans_k_exceeds_n() {
        let data = vec![vec![1.0], vec![2.0]];
        assert!(kmeans(&data, &KMeansConfig::new(3)).is_err());
    }

    /// An option outside the interval it takes is out of range, with the
    /// interval; a count the data cannot supply is too few points; no points
    /// is an empty input.
    #[test]
    fn refusals_say_which_bound_or_how_much_data() {
        let out_of_range = |e: InsightError| match e {
            InsightError::ParameterOutOfRange {
                name, low, high, ..
            } => (name, low, high),
            other => panic!("expected ParameterOutOfRange, got {other:?}"),
        };
        let at_least = |min: f64| (Bound::Closed(min), Bound::Unbounded);
        let points = vec![vec![1.0], vec![2.0], vec![3.0]];

        let (name, low, high) = out_of_range(kmeans(&points, &KMeansConfig::new(0)).unwrap_err());
        assert_eq!((name.as_str(), (low, high)), ("k", at_least(1.0)));
        let (name, ..) =
            out_of_range(kmeans(&points, &KMeansConfig::new(2).n_init(0)).unwrap_err());
        assert_eq!(name, "n_init");
        assert_eq!(
            kmeans(&points, &KMeansConfig::new(5)).unwrap_err(),
            InsightError::too_few("data", 5, 3)
        );
        assert_eq!(
            kmeans(&[], &KMeansConfig::new(2)).unwrap_err(),
            InsightError::empty("data")
        );
        assert_eq!(
            mini_batch_kmeans(&points, &MiniBatchKMeansConfig::new(5)).unwrap_err(),
            InsightError::too_few("data", 5, 3)
        );
        let (name, ..) = out_of_range(
            mini_batch_kmeans(&points, &MiniBatchKMeansConfig::new(2).batch_size(0)).unwrap_err(),
        );
        assert_eq!(name, "batch_size");

        let (name, low, high) =
            out_of_range(dbscan(&points, &DbscanConfig::new(0.0, 2)).unwrap_err());
        assert_eq!(
            (name.as_str(), low, high),
            ("epsilon", Bound::Open(0.0), Bound::Unbounded)
        );
        let (name, low, high) =
            out_of_range(dbscan(&points, &DbscanConfig::new(1.0, 1)).unwrap_err());
        assert_eq!((name.as_str(), (low, high)), ("min_samples", at_least(2.0)));
        assert_eq!(
            dbscan(&[], &DbscanConfig::new(1.0, 2)).unwrap_err(),
            InsightError::empty("data")
        );

        let (name, low, high) =
            out_of_range(hierarchical(&points, &HierarchicalConfig::with_k(0)).unwrap_err());
        assert_eq!((name.as_str(), (low, high)), ("n_clusters", at_least(1.0)));
        assert_eq!(
            hierarchical(&points, &HierarchicalConfig::with_k(4)).unwrap_err(),
            InsightError::too_few("data", 4, 3)
        );
        let (name, low, high) = out_of_range(
            hierarchical(&points, &HierarchicalConfig::with_threshold(-1.0)).unwrap_err(),
        );
        assert_eq!(
            (name.as_str(), (low, high)),
            ("distance_threshold", at_least(0.0))
        );

        let (name, low, high) = out_of_range(hdbscan(&points, &HdbscanConfig::new(1)).unwrap_err());
        assert_eq!(
            (name.as_str(), (low, high)),
            ("min_cluster_size", at_least(2.0))
        );
        let (name, ..) = out_of_range(gap_statistic(&points, 0, 2, 5, 1).unwrap_err());
        assert_eq!(name, "k_min");
    }

    #[test]
    fn kmeans_nan_rejected() {
        let data = vec![vec![1.0, f64::NAN]];
        assert!(kmeans(&data, &KMeansConfig::new(1)).is_err());
    }

    #[test]
    fn kmeans_dimension_mismatch() {
        let data = vec![vec![1.0, 2.0], vec![3.0]];
        assert!(kmeans(&data, &KMeansConfig::new(1)).is_err());
    }

    // ── Silhouette score ─────────────────────────────────────────

    #[test]
    fn silhouette_well_separated() {
        let data = make_two_clusters();
        let labels = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let score = silhouette_score(&data, &labels, 2);
        assert!(
            score > 0.9,
            "well-separated clusters should have high silhouette: {score}"
        );
    }

    #[test]
    fn silhouette_poor_clustering() {
        let data = make_two_clusters();
        // Assign alternating labels (bad clustering)
        let labels = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let score = silhouette_score(&data, &labels, 2);
        assert!(
            score < 0.5,
            "poor clustering should have low silhouette: {score}"
        );
    }

    #[test]
    fn silhouette_single_cluster() {
        let data = vec![vec![1.0], vec![2.0]];
        let labels = vec![0, 0];
        let score = silhouette_score(&data, &labels, 1);
        assert_eq!(score, 0.0);
    }

    /// The silhouette as it was written with the `n × n` matrix of distances —
    /// the reference the matrix-free one must match bit for bit.
    fn silhouette_by_matrix(data: &[Vec<f64>], labels: &[usize], k: usize) -> (f64, Vec<f64>) {
        let n = data.len();
        let mut per_sample = vec![0.0f64; n];
        if n < 2 || k < 2 {
            return (0.0, per_sample);
        }
        let mut dist_matrix = vec![0.0f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = euclidean_dist(&data[i], &data[j]);
                dist_matrix[i * n + j] = d;
                dist_matrix[j * n + i] = d;
            }
        }
        let (mut total, mut valid) = (0.0, 0);
        for i in 0..n {
            let own = labels[i];
            let (mut same_sum, mut same_count) = (0.0, 0usize);
            for j in 0..n {
                if j != i && labels[j] == own {
                    same_sum += dist_matrix[i * n + j];
                    same_count += 1;
                }
            }
            if same_count == 0 {
                continue;
            }
            let a_i = same_sum / same_count as f64;
            let mut b_i = f64::INFINITY;
            for c in 0..k {
                if c == own {
                    continue;
                }
                let (mut other_sum, mut other_count) = (0.0, 0usize);
                for j in 0..n {
                    if labels[j] == c {
                        other_sum += dist_matrix[i * n + j];
                        other_count += 1;
                    }
                }
                if other_count > 0 {
                    b_i = b_i.min(other_sum / other_count as f64);
                }
            }
            if b_i.is_infinite() {
                continue;
            }
            let s_i = (b_i - a_i) / a_i.max(b_i);
            per_sample[i] = s_i;
            total += s_i;
            valid += 1;
        }
        (
            if valid == 0 {
                0.0
            } else {
                total / valid as f64
            },
            per_sample,
        )
    }

    /// The silhouette without the matrix — through the sums kept per row and
    /// through the pass per row it falls back to — equals the matrix one in
    /// every bit, over singletons, an unused cluster, one label at or above
    /// `k`, duplicates and several widths.
    #[test]
    fn silhouette_matches_the_matrix_in_every_bit() {
        let mut state = 5_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for dims in [1_usize, 3, 8] {
            let n = 150;
            let data: Vec<Vec<f64>> = (0..n)
                .map(|r| match r % 7 {
                    0 => vec![2.0; dims],
                    _ => (0..dims).map(|_| next() * 9.0).collect(),
                })
                .collect();
            let cases: Vec<(Vec<usize>, usize)> = vec![
                ((0..n).map(|i| i % 3).collect(), 3),
                ((0..n).map(|i| usize::from(i % 5 == 0)).collect(), 2),
                // a singleton (row 0), a cluster no row has (2), and k above the labels
                (
                    (0..n)
                        .map(|i| if i == 0 { 0 } else { 1 + (i % 2) * 2 })
                        .collect(),
                    5,
                ),
                // a label at or above k
                (
                    (0..n)
                        .map(|i| if i % 11 == 0 { 4 } else { i % 2 })
                        .collect(),
                    2,
                ),
                (vec![0; n], 2),
            ];
            for (labels, k) in cases {
                let (want_avg, want) = silhouette_by_matrix(&data, &labels, k);
                for budget in [SILHOUETTE_ACCUMULATORS, 0] {
                    let got = silhouette_analysis_within(&data, &labels, k, budget);
                    assert_eq!(
                        got.avg.to_bits(),
                        want_avg.to_bits(),
                        "dims {dims} k {k} budget {budget}"
                    );
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&got.per_sample),
                        bits(&want),
                        "dims {dims} k {k} budget {budget}"
                    );
                }
            }
        }
    }

    #[test]
    fn silhouette_samples_matches_score_average() {
        let data = make_two_clusters();
        let labels = vec![0, 0, 0, 0, 1, 1, 1, 1];

        let analysis = silhouette_samples(&data, &labels, 2);
        let mean = silhouette_score(&data, &labels, 2);

        assert_eq!(analysis.per_sample.len(), data.len());
        assert!(
            (analysis.avg - mean).abs() < 1e-12,
            "per-sample mean ({}) should match silhouette_score ({})",
            analysis.avg,
            mean
        );
        for s in &analysis.per_sample {
            assert!(
                (-1.0..=1.0).contains(s),
                "per-sample silhouette out of range: {s}"
            );
        }
    }

    #[test]
    fn silhouette_samples_singleton_cluster_returns_zero() {
        // Mix one singleton (label=2) with two real clusters
        let data = vec![
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![10.0, 0.0],
            vec![10.5, 0.0],
            vec![100.0, 100.0], // singleton
        ];
        let labels = vec![0, 0, 1, 1, 2];

        let analysis = silhouette_samples(&data, &labels, 3);
        assert_eq!(
            analysis.per_sample[4], 0.0,
            "singleton silhouette must be 0"
        );
        assert!(analysis.avg > 0.0);
    }

    // ── Auto-K ───────────────────────────────────────────────────

    #[test]
    fn auto_k_finds_correct_clusters() {
        let data = make_three_clusters();
        let result = auto_kmeans(&data, 2, 5, &KMeansConfig::new(2)).unwrap();

        // Should find k=3 as optimal
        assert_eq!(result.best_k, 3, "should identify 3 clusters");
        assert!(result.best_silhouette > 0.5);
        assert_eq!(result.silhouette_scores.len(), 4); // k=2,3,4,5
        assert_eq!(result.wcss_values.len(), 4);
    }

    #[test]
    fn auto_k_wcss_monotonically_decreasing() {
        let data = make_three_clusters();
        let result = auto_kmeans(&data, 2, 5, &KMeansConfig::new(2)).unwrap();

        for i in 1..result.wcss_values.len() {
            assert!(
                result.wcss_values[i].1 <= result.wcss_values[i - 1].1 + 1e-10,
                "WCSS should not increase: k={} wcss={} > k={} wcss={}",
                result.wcss_values[i].0,
                result.wcss_values[i].1,
                result.wcss_values[i - 1].0,
                result.wcss_values[i - 1].1,
            );
        }
    }

    #[test]
    fn auto_k_min_exceeds_max() {
        let data = make_two_clusters();
        assert!(auto_kmeans(&data, 5, 3, &KMeansConfig::new(2)).is_err());
    }

    // ── Reproducibility ──────────────────────────────────────────

    /// Without a seed the restarts still start from distinct seeds -- the
    /// default and the ones after it -- rather than repeating the first.
    #[test]
    fn an_unseeded_kmeans_restarts_from_distinct_seeds() {
        let data: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![(i % 7) as f64 * 1.3, (i % 5) as f64 * 0.7 + (i / 10) as f64])
            .collect();
        let unseeded = kmeans(&data, &KMeansConfig::new(4).seed(None)).expect("runs");
        let from_default =
            kmeans(&data, &KMeansConfig::new(4).seed(Some(DEFAULT_KMEANS_SEED))).expect("runs");
        assert_eq!(unseeded.labels, from_default.labels);
        assert_eq!(unseeded.wcss.to_bits(), from_default.wcss.to_bits());
    }

    #[test]
    fn kmeans_reproducible_with_seed() {
        let data = make_two_clusters();
        let config = KMeansConfig::new(2).seed(Some(42));
        let r1 = kmeans(&data, &config).unwrap();
        let r2 = kmeans(&data, &config).unwrap();
        assert_eq!(r1.labels, r2.labels);
        assert!((r1.wcss - r2.wcss).abs() < 1e-10);
    }

    // ── 1-D data ─────────────────────────────────────────────────

    #[test]
    fn kmeans_1d_data() {
        let data = vec![
            vec![1.0],
            vec![1.5],
            vec![2.0],
            vec![10.0],
            vec![10.5],
            vec![11.0],
        ];
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[0], result.labels[2]);
        assert_eq!(result.labels[3], result.labels[4]);
        assert_eq!(result.labels[3], result.labels[5]);
        assert_ne!(result.labels[0], result.labels[3]);
    }

    // ── High-dimensional ─────────────────────────────────────────

    #[test]
    fn kmeans_high_dim() {
        // 10-dimensional data, 2 clusters
        let mut data = Vec::new();
        for _ in 0..5 {
            data.push(vec![0.0; 10]);
        }
        for _ in 0..5 {
            data.push(vec![10.0; 10]);
        }
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        assert_eq!(result.labels[0], result.labels[4]);
        assert_eq!(result.labels[5], result.labels[9]);
        assert_ne!(result.labels[0], result.labels[5]);
    }

    // ── DBSCAN tests ─────────────────────────────────────────────

    /// DBSCAN as it was written before the k-d tree: every row's neighbour list
    /// by scanning all rows, all lists kept — the reference the tree must match.
    fn dbscan_by_scanning_every_row(
        data: &[Vec<f64>],
        eps: f64,
        min_pts: usize,
    ) -> (Vec<Option<usize>>, Vec<bool>) {
        let n = data.len();
        let neighbors: Vec<Vec<usize>> = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| euclidean_dist(&data[i], &data[j]) <= eps)
                    .collect()
            })
            .collect();
        let core: Vec<bool> = neighbors.iter().map(|nb| nb.len() >= min_pts).collect();
        let mut labels: Vec<Option<usize>> = vec![None; n];
        let mut visited = vec![false; n];
        let mut cluster_id = 0;
        for i in 0..n {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            if !core[i] {
                continue;
            }
            labels[i] = Some(cluster_id);
            let mut queue = std::collections::VecDeque::new();
            for &nb in &neighbors[i] {
                if nb != i {
                    queue.push_back(nb);
                }
            }
            while let Some(q) = queue.pop_front() {
                if labels[q].is_some() {
                    continue;
                }
                labels[q] = Some(cluster_id);
                if !visited[q] {
                    visited[q] = true;
                    if core[q] {
                        for &nb in &neighbors[q] {
                            if labels[nb].is_none() {
                                queue.push_back(nb);
                            }
                        }
                    }
                }
            }
            cluster_id += 1;
        }
        (labels, core)
    }

    /// The tree-backed DBSCAN labels every row, and marks every core point,
    /// exactly as the scan of all rows does — border points included (which
    /// cluster claims one depends on the order the neighbours are met in),
    /// over duplicates, grid ties, several widths and ε from «all noise» to
    /// «one cluster».
    #[test]
    fn dbscan_matches_scanning_every_row() {
        let mut state = 11_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for dims in [1_usize, 2, 3, 5, 9, 16] {
            let data: Vec<Vec<f64>> = (0..260)
                .map(|r| match r % 4 {
                    0 => vec![(r % 6) as f64; dims], // duplicates on a grid
                    1 => (0..dims).map(|d| (d as f64) + next() * 0.8).collect(),
                    _ => (0..dims).map(|_| next() * 6.0).collect(),
                })
                .collect();
            for eps in [0.05, 0.4, 1.0, 2.5, 50.0] {
                for min_pts in [2, 4, 9] {
                    let got = dbscan(&data, &DbscanConfig::new(eps, min_pts)).unwrap();
                    let (labels, core) = dbscan_by_scanning_every_row(&data, eps, min_pts);
                    assert_eq!(got.labels, labels, "dims {dims} eps {eps} min {min_pts}");
                    assert_eq!(got.core_points, core, "dims {dims} eps {eps} min {min_pts}");
                }
            }
        }
    }

    #[test]
    fn dbscan_two_clusters_with_noise() {
        let data = vec![
            // Cluster A
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![0.0, 0.5],
            vec![0.5, 0.5],
            // Cluster B
            vec![10.0, 10.0],
            vec![10.5, 10.0],
            vec![10.0, 10.5],
            vec![10.5, 10.5],
            // Noise
            vec![50.0, 50.0],
        ];
        let result = dbscan(&data, &DbscanConfig::new(1.5, 2)).unwrap();

        assert_eq!(result.n_clusters, 2);
        assert_eq!(result.noise_count, 1);

        // First 4 in same cluster
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[0], result.labels[2]);
        assert_eq!(result.labels[0], result.labels[3]);

        // Next 4 in same cluster
        assert_eq!(result.labels[4], result.labels[5]);
        assert_eq!(result.labels[4], result.labels[6]);
        assert_eq!(result.labels[4], result.labels[7]);

        // Different clusters
        assert_ne!(result.labels[0], result.labels[4]);

        // Noise point
        assert!(result.labels[8].is_none());
    }

    #[test]
    fn dbscan_all_noise() {
        // Points too far apart for any cluster
        let data = vec![vec![0.0, 0.0], vec![100.0, 0.0], vec![0.0, 100.0]];
        let result = dbscan(&data, &DbscanConfig::new(1.0, 3)).unwrap();

        assert_eq!(result.n_clusters, 0);
        assert_eq!(result.noise_count, 3);
        assert!(result.labels.iter().all(|l| l.is_none()));
    }

    #[test]
    fn dbscan_single_cluster() {
        // All points close together
        let data = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![0.0, 0.1],
            vec![0.1, 0.1],
        ];
        let result = dbscan(&data, &DbscanConfig::new(0.5, 2)).unwrap();

        assert_eq!(result.n_clusters, 1);
        assert_eq!(result.noise_count, 0);
        assert!(result.labels.iter().all(|l| *l == Some(0)));
    }

    #[test]
    fn dbscan_core_and_border_points() {
        // With min_samples=3, only densely connected points are core.
        let data = vec![
            vec![0.0], // border: neighbors [0,1] = 2 < 3
            vec![0.5], // core: neighbors [0,1,2] = 3
            vec![1.0], // core: neighbors [1,2,3] = 3
            vec![1.5], // border: neighbors [2,3] = 2 < 3
        ];
        let result = dbscan(&data, &DbscanConfig::new(0.6, 3)).unwrap();

        assert_eq!(result.n_clusters, 1);
        assert_eq!(result.noise_count, 0);
        // Points 1,2 are core; points 0,3 are border
        assert!(!result.core_points[0]); // border
        assert!(result.core_points[1]); // core
        assert!(result.core_points[2]); // core
        assert!(!result.core_points[3]); // border
                                         // All assigned to same cluster
        assert!(result.labels.iter().all(|l| *l == Some(0)));
    }

    #[test]
    fn dbscan_chain_clustering() {
        // Chain of points: each point is close to its neighbors
        // DBSCAN should connect them all into one cluster
        let data: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64 * 0.5]).collect();
        let result = dbscan(&data, &DbscanConfig::new(0.6, 2)).unwrap();

        assert_eq!(result.n_clusters, 1, "chain should form single cluster");
        assert_eq!(result.noise_count, 0);
    }

    #[test]
    fn dbscan_cluster_sizes_sum_correctly() {
        let data = vec![
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![0.0, 0.5],
            vec![10.0, 10.0],
            vec![10.5, 10.0],
            vec![50.0, 50.0], // noise
        ];
        let result = dbscan(&data, &DbscanConfig::new(1.5, 2)).unwrap();

        let assigned: usize = result.cluster_sizes.iter().sum();
        assert_eq!(assigned + result.noise_count, data.len());
    }

    #[test]
    fn dbscan_empty_data() {
        let data: Vec<Vec<f64>> = vec![];
        assert!(dbscan(&data, &DbscanConfig::new(1.0, 2)).is_err());
    }

    #[test]
    fn dbscan_min_samples_too_small() {
        let data = vec![vec![1.0]];
        assert!(dbscan(&data, &DbscanConfig::new(1.0, 1)).is_err());
    }

    #[test]
    fn dbscan_invalid_epsilon() {
        let data = vec![vec![1.0]];
        assert!(dbscan(&data, &DbscanConfig::new(0.0, 2)).is_err());
        assert!(dbscan(&data, &DbscanConfig::new(-1.0, 2)).is_err());
        assert!(dbscan(&data, &DbscanConfig::new(f64::NAN, 2)).is_err());
    }

    #[test]
    fn dbscan_nan_rejected() {
        let data = vec![vec![1.0, f64::NAN]];
        assert!(dbscan(&data, &DbscanConfig::new(1.0, 2)).is_err());
    }

    #[test]
    fn dbscan_dimension_mismatch() {
        let data = vec![vec![1.0, 2.0], vec![3.0]];
        assert!(dbscan(&data, &DbscanConfig::new(1.0, 2)).is_err());
    }

    #[test]
    fn dbscan_single_point() {
        let data = vec![vec![5.0, 5.0]];
        let result = dbscan(&data, &DbscanConfig::new(1.0, 2)).unwrap();
        assert_eq!(result.n_clusters, 0);
        assert_eq!(result.noise_count, 1);
        assert!(result.labels[0].is_none());
    }

    // ── Hierarchical Clustering ─────────────────────────────────────

    #[test]
    fn hierarchical_two_clusters_ward() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(2).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        assert_eq!(result.n_clusters, Some(2));
        let labels = result.labels.unwrap();
        assert_eq!(labels.len(), 8);
        // First 4 points should share a label, last 4 another
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[0], labels[3]);
        assert_eq!(labels[4], labels[5]);
        assert_eq!(labels[4], labels[6]);
        assert_eq!(labels[4], labels[7]);
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn hierarchical_three_clusters_ward() {
        let data = make_three_clusters();
        let config = HierarchicalConfig::with_k(3).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        assert_eq!(result.n_clusters, Some(3));
        let labels = result.labels.unwrap();
        // Each group of 3 should share a label
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[3], labels[4]);
        assert_eq!(labels[3], labels[5]);
        assert_eq!(labels[6], labels[7]);
        assert_eq!(labels[6], labels[8]);
        // Groups should differ
        assert_ne!(labels[0], labels[3]);
        assert_ne!(labels[0], labels[6]);
        assert_ne!(labels[3], labels[6]);
    }

    #[test]
    fn hierarchical_single_linkage_chaining() {
        // Single linkage should chain nearby points into one cluster
        let data = vec![
            vec![0.0],
            vec![1.0],
            vec![2.0],
            vec![3.0], // chain
            vec![100.0],
            vec![101.0], // separate cluster
        ];
        let config = HierarchicalConfig::with_k(2).linkage(Linkage::Single);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[0], labels[3]);
        assert_eq!(labels[4], labels[5]);
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn hierarchical_complete_linkage() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(2).linkage(Linkage::Complete);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[4], labels[5]);
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn hierarchical_average_linkage() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(2).linkage(Linkage::Average);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[4], labels[5]);
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn hierarchical_dendrogram_structure() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(2).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        // n-1 merges for n points
        assert_eq!(result.merges.len(), 7);
        // Last merge should contain all points
        assert_eq!(result.merges.last().unwrap().size, 8);
        // Merge distances should be non-decreasing
        for i in 1..result.merges.len() {
            assert!(
                result.merges[i].distance >= result.merges[i - 1].distance - 1e-10,
                "merge distances should be non-decreasing: {} < {}",
                result.merges[i].distance,
                result.merges[i - 1].distance
            );
        }
    }

    #[test]
    fn hierarchical_cut_by_threshold() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_threshold(5.0).linkage(Linkage::Single);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        // Within-cluster distances are < 1, between-cluster > 10
        // Threshold 5.0 should separate into 2 clusters
        assert_eq!(result.n_clusters, Some(2));
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[4], labels[5]);
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn hierarchical_no_cut() {
        let data = make_two_clusters();
        let config = HierarchicalConfig {
            linkage: Linkage::Ward,
            n_clusters: None,
            distance_threshold: None,
            max_points: DEFAULT_MAX_POINTS,
        };
        let result = hierarchical(&data, &config).unwrap();

        assert!(result.labels.is_none());
        assert!(result.n_clusters.is_none());
        assert_eq!(result.merges.len(), 7);
    }

    #[test]
    fn hierarchical_k_equals_n() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(8).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        // Each point is its own cluster
        let unique: std::collections::HashSet<_> = labels.iter().collect();
        assert_eq!(unique.len(), 8);
    }

    #[test]
    fn hierarchical_k_equals_one() {
        let data = make_two_clusters();
        let config = HierarchicalConfig::with_k(1).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        let labels = result.labels.unwrap();
        // All points in one cluster
        assert!(labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn hierarchical_errors() {
        // Too few points
        assert!(hierarchical(&[vec![1.0]], &HierarchicalConfig::with_k(1)).is_err());
        // k = 0
        assert!(hierarchical(&[vec![1.0], vec![2.0]], &HierarchicalConfig::with_k(0)).is_err());
        // k > n
        assert!(hierarchical(&[vec![1.0], vec![2.0]], &HierarchicalConfig::with_k(5)).is_err());
        // NaN data
        assert!(
            hierarchical(&[vec![f64::NAN], vec![1.0]], &HierarchicalConfig::with_k(1)).is_err()
        );
        // Dimension mismatch
        assert!(
            hierarchical(&[vec![1.0, 2.0], vec![3.0]], &HierarchicalConfig::with_k(1)).is_err()
        );
    }

    #[test]
    fn hierarchical_two_points() {
        let data = vec![vec![0.0, 0.0], vec![3.0, 4.0]];
        let config = HierarchicalConfig::with_k(1).linkage(Linkage::Ward);
        let result = hierarchical(&data, &config).unwrap();

        assert_eq!(result.merges.len(), 1);
        assert!((result.merges[0].distance - 5.0).abs() < 1e-10);
        assert_eq!(result.merges[0].size, 2);
    }

    #[test]
    fn hierarchical_max_points_guard() {
        let data: Vec<Vec<f64>> = (0..12).map(|i| vec![i as f64, 0.0]).collect();

        // Over the limit → rejected with a clear parameter error (which a
        // consumer can surface as a user-facing message).
        let over = hierarchical(&data, &HierarchicalConfig::with_k(2).max_points(10));
        assert!(matches!(over, Err(InsightError::InvalidParameter { .. })));

        // At the limit → accepted.
        assert!(hierarchical(&data, &HierarchicalConfig::with_k(2).max_points(12)).is_ok());

        // 0 disables the guard.
        assert!(hierarchical(&data, &HierarchicalConfig::with_k(2).max_points(0)).is_ok());

        // The guard is active by default (opt-out, not opt-in).
        assert_eq!(HierarchicalConfig::with_k(2).max_points, DEFAULT_MAX_POINTS);
        assert_eq!(
            HierarchicalConfig::with_threshold(1.0).max_points,
            DEFAULT_MAX_POINTS
        );
    }

    #[test]
    fn hierarchical_large_n_is_bounded() {
        // Regression (ISSUE-20260707b): the merge phase must be O(n² log n),
        // not O(n³). The old naive min-scan froze the browser main thread
        // (~1.4s at n=2000, ~7.5s at n=3000, release). The heap search is
        // sub-second in release. This runs in a (slow, unoptimized) debug test
        // build, so the ceiling is generous — it still cleanly separates
        // O(n² log n) from a reintroduced O(n³) scan (which is tens of seconds
        // at this n even in release, minutes in debug).
        let n = 2000;
        let data: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![((i * 37) % 100) as f64, ((i * 53) % 100) as f64])
            .collect();
        let config = HierarchicalConfig::with_k(3).linkage(Linkage::Ward);

        let t = std::time::Instant::now();
        let result = hierarchical(&data, &config).unwrap();
        let elapsed = t.elapsed();

        // Correct, complete output under the faster algorithm.
        assert_eq!(result.merges.len(), n - 1);
        assert_eq!(result.n_clusters, Some(3));
        assert_eq!(result.labels.as_ref().unwrap().len(), n);
        // Merge heights are non-decreasing (global-min semantics preserved).
        for i in 1..result.merges.len() {
            assert!(result.merges[i].distance >= result.merges[i - 1].distance - 1e-9);
        }
        assert!(
            elapsed.as_secs() < 10,
            "hierarchical must be sub-O(n³); n={n} took {elapsed:?}"
        );
    }

    /// Brute-force O(n³) global-minimum-scan agglomeration — the previous
    /// shipping algorithm, kept here as a correctness oracle for the NN-chain
    /// implementation. Produces flat labels via the same `cut_dendrogram_k`.
    fn naive_hierarchical_labels(data: &[Vec<f64>], linkage: Linkage, k: usize) -> Vec<usize> {
        let n = data.len();
        let use_sq = linkage == Linkage::Ward;
        let cond_len = n * (n - 1) / 2;
        let mut dist = vec![0.0_f64; cond_len];
        for i in 0..n {
            for j in (i + 1)..n {
                let d_sq = euclidean_dist_sq(&data[i], &data[j]);
                dist[condensed_index(n, i, j)] = if use_sq { d_sq } else { d_sq.sqrt() };
            }
        }
        let mut active = vec![true; n];
        let mut sizes = vec![1_usize; n];
        let mut merges: Vec<Merge> = Vec::with_capacity(n - 1);
        for _ in 0..(n - 1) {
            let (mut bi, mut bj, mut bd) = (0usize, 0usize, f64::INFINITY);
            let act: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
            for ai in 0..act.len() {
                for aj in (ai + 1)..act.len() {
                    let d = dist[condensed_index(n, act[ai], act[aj])];
                    if d < bd {
                        bd = d;
                        bi = act[ai];
                        bj = act[aj];
                    }
                }
            }
            let merge_dist = if use_sq { bd.sqrt() } else { bd };
            merges.push(Merge {
                cluster_a: bi,
                cluster_b: bj,
                distance: merge_dist,
                size: sizes[bi] + sizes[bj],
            });
            let (si, sj) = (sizes[bi], sizes[bj]);
            for &ck in &act {
                if ck == bi || ck == bj {
                    continue;
                }
                let d_ik = dist[condensed_index(n, bi.min(ck), bi.max(ck))];
                let d_jk = dist[condensed_index(n, bj.min(ck), bj.max(ck))];
                let d_new = lance_williams(linkage, d_ik, d_jk, bd, si, sj, sizes[ck]);
                dist[condensed_index(n, bi.min(ck), bi.max(ck))] = d_new;
            }
            active[bj] = false;
            sizes[bi] = si + sj;
        }
        let mut id_map: Vec<usize> = (0..n).collect();
        for (nid, m) in (n..).zip(merges.iter_mut()) {
            let (a, b) = (m.cluster_a, m.cluster_b);
            m.cluster_a = id_map[a];
            m.cluster_b = id_map[b];
            id_map[a] = nid;
        }
        cut_dendrogram_k(&merges, n, k)
    }

    #[test]
    fn hierarchical_matches_naive_reference() {
        // NN-chain must produce the same flat clusters as the brute-force
        // reference across every supported linkage. Deterministic hash-based
        // coordinates give distinct pairwise distances (general position), so
        // the dendrogram — hence the flat labels — is unique and must match
        // exactly. Guards the exactness of the O(n²) rewrite (ISSUE-20260707b).
        let n = 40;
        let data: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let f = i as f64 + 1.0;
                let a = (f * 12.9898).sin() * 43758.5453;
                let b = (f * 78.233).sin() * 12345.6789;
                vec![a.fract().abs() * 100.0, b.fract().abs() * 100.0]
            })
            .collect();

        for linkage in [
            Linkage::Single,
            Linkage::Complete,
            Linkage::Average,
            Linkage::Ward,
        ] {
            for k in [2usize, 4, 7] {
                let got = hierarchical(&data, &HierarchicalConfig::with_k(k).linkage(linkage))
                    .unwrap()
                    .labels
                    .unwrap();
                let want = naive_hierarchical_labels(&data, linkage, k);
                assert_eq!(got, want, "linkage {linkage:?}, k={k}: NN-chain != naive");
            }
        }
    }

    // ── HDBSCAN ────────────────────────────────────────────────────

    #[test]
    fn hdbscan_two_dense_clusters_with_noise() {
        let data = vec![
            // Cluster 1: tight group around (0,0)
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![0.0, 0.1],
            vec![0.1, 0.1],
            vec![0.05, 0.05],
            vec![0.02, 0.08],
            vec![0.08, 0.02],
            // Cluster 2: tight group around (10,10)
            vec![10.0, 10.0],
            vec![10.1, 10.0],
            vec![10.0, 10.1],
            vec![10.1, 10.1],
            vec![10.05, 10.05],
            vec![10.02, 10.08],
            vec![10.08, 10.02],
            // Noise point far away
            vec![50.0, 50.0],
        ];

        let result = hdbscan(&data, &HdbscanConfig::new(3)).unwrap();

        // Should find 2 clusters
        assert!(
            result.n_clusters >= 2,
            "expected >=2 clusters, got {}",
            result.n_clusters
        );
        // Last point should be noise
        assert!(result.labels[14].is_none(), "outlier should be noise");
        assert!(result.noise_count >= 1);
        // Points in cluster 1 should share a label
        let c0 = result.labels[0];
        assert!(c0.is_some(), "core cluster point should have label");
        // Points in cluster 2 should share a different label
        let c1 = result.labels[7];
        assert!(c1.is_some(), "core cluster point should have label");
        assert_ne!(c0, c1, "two clusters should have different labels");
    }

    #[test]
    fn hdbscan_all_clustered() {
        // Dense blob: all points should cluster
        let data = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![0.0, 0.1],
            vec![0.1, 0.1],
            vec![0.05, 0.05],
        ];
        let result = hdbscan(&data, &HdbscanConfig::new(2)).unwrap();

        // Should find at least 1 cluster
        assert!(result.n_clusters >= 1);
        // Most points should be assigned
        let assigned = result.labels.iter().filter(|l| l.is_some()).count();
        assert!(assigned >= 3, "at least 3 points should be in clusters");
    }

    #[test]
    fn hdbscan_probabilities_range() {
        let mut data = Vec::new();
        for i in 0..10 {
            data.push(vec![(i as f64) * 0.1, 0.0]);
        }
        for i in 0..10 {
            data.push(vec![10.0 + (i as f64) * 0.1, 0.0]);
        }
        let result = hdbscan(&data, &HdbscanConfig::new(3)).unwrap();

        for &p in &result.probabilities {
            assert!((0.0..=1.0).contains(&p), "probability {p} out of range");
        }
    }

    #[test]
    fn hdbscan_min_samples_parameter() {
        let mut data = Vec::new();
        for i in 0..10 {
            data.push(vec![(i as f64) * 0.1, 0.0]);
        }
        for i in 0..10 {
            data.push(vec![10.0 + (i as f64) * 0.1, 0.0]);
        }
        data.push(vec![50.0, 0.0]); // noise

        let r1 = hdbscan(&data, &HdbscanConfig::new(3)).unwrap();
        let r2 = hdbscan(&data, &HdbscanConfig::new(3).min_samples(5)).unwrap();

        // Both should produce valid results
        assert!(r1.n_clusters >= 1);
        assert!(r2.n_clusters >= 1);
        assert_eq!(r1.labels.len(), 21);
        assert_eq!(r2.labels.len(), 21);
    }

    #[test]
    fn hdbscan_errors() {
        // Too few points
        assert!(hdbscan(&[vec![1.0]], &HdbscanConfig::new(2)).is_err());
        // min_cluster_size < 2
        assert!(hdbscan(&[vec![1.0], vec![2.0]], &HdbscanConfig::new(1)).is_err());
        // NaN data
        assert!(hdbscan(&[vec![f64::NAN], vec![1.0]], &HdbscanConfig::new(2)).is_err());
        // Dimension mismatch
        assert!(hdbscan(&[vec![1.0, 2.0], vec![3.0]], &HdbscanConfig::new(2)).is_err());
    }

    #[test]
    fn hdbscan_cluster_sizes_correct() {
        let mut data = Vec::new();
        for i in 0..10 {
            data.push(vec![(i as f64) * 0.1, 0.0]);
        }
        for i in 0..10 {
            data.push(vec![10.0 + (i as f64) * 0.1, 0.0]);
        }
        let result = hdbscan(&data, &HdbscanConfig::new(3)).unwrap();

        let total_assigned: usize = result.cluster_sizes.iter().sum();
        let total_from_labels = result.labels.iter().filter(|l| l.is_some()).count();
        assert_eq!(total_assigned, total_from_labels);
        assert_eq!(result.noise_count + total_assigned, data.len());
    }

    #[test]
    fn dbscan_arbitrary_shape() {
        // L-shaped cluster: DBSCAN should handle non-convex shapes
        let mut data = Vec::new();
        // Horizontal arm
        for i in 0..10 {
            data.push(vec![i as f64 * 0.3, 0.0]);
        }
        // Vertical arm
        for i in 1..10 {
            data.push(vec![0.0, i as f64 * 0.3]);
        }
        // Distant noise
        data.push(vec![20.0, 20.0]);

        let result = dbscan(&data, &DbscanConfig::new(0.5, 2)).unwrap();

        // Should be 1 cluster (L-shape connected) + 1 noise point
        assert_eq!(result.n_clusters, 1, "L-shape should be 1 cluster");
        assert_eq!(result.noise_count, 1);
        assert!(result.labels.last().unwrap().is_none());
    }

    // ── Calinski-Harabasz ────────────────────────────────────────

    #[test]
    fn calinski_harabasz_well_separated() {
        let data = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
            vec![10.2, 10.0],
        ];
        let labels = vec![0, 0, 0, 1, 1, 1];
        let ch = calinski_harabasz(&data, &labels, 2);
        assert!(
            ch > 50.0,
            "CH = {ch}; well-separated clusters should score high"
        );
    }

    #[test]
    fn calinski_harabasz_with_kmeans() {
        let data = vec![
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![10.0, 10.0],
            vec![11.0, 11.0],
        ];
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        let ch = calinski_harabasz(&data, &result.labels, result.k);
        assert!(ch > 5.0, "CH = {ch}");
    }

    #[test]
    fn calinski_harabasz_single_cluster() {
        let data = vec![vec![1.0], vec![2.0], vec![3.0]];
        assert_eq!(calinski_harabasz(&data, &[0, 0, 0], 1), 0.0);
    }

    #[test]
    fn calinski_harabasz_k_equals_n() {
        let data = vec![vec![1.0], vec![2.0], vec![3.0]];
        assert_eq!(calinski_harabasz(&data, &[0, 1, 2], 3), 0.0);
    }

    #[test]
    fn calinski_harabasz_empty() {
        let data: Vec<Vec<f64>> = vec![];
        assert_eq!(calinski_harabasz(&data, &[], 0), 0.0);
    }

    // ── Davies-Bouldin ───────────────────────────────────────────

    #[test]
    fn davies_bouldin_well_separated() {
        let data = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
            vec![10.2, 10.0],
        ];
        let labels = vec![0, 0, 0, 1, 1, 1];
        let db = davies_bouldin(&data, &labels, 2);
        assert!(
            db < 0.5,
            "DB = {db}; well-separated clusters should have low DB"
        );
        assert!(db >= 0.0);
    }

    #[test]
    fn davies_bouldin_with_kmeans() {
        let data = vec![
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![10.0, 10.0],
            vec![11.0, 11.0],
        ];
        let result = kmeans(&data, &KMeansConfig::new(2)).unwrap();
        let db = davies_bouldin(&data, &result.labels, result.k);
        assert!(db < 1.0, "DB = {db}");
        assert!(db >= 0.0);
    }

    #[test]
    fn davies_bouldin_single_cluster() {
        let data = vec![vec![1.0], vec![2.0], vec![3.0]];
        assert_eq!(davies_bouldin(&data, &[0, 0, 0], 1), 0.0);
    }

    #[test]
    fn davies_bouldin_empty() {
        let data: Vec<Vec<f64>> = vec![];
        assert_eq!(davies_bouldin(&data, &[], 0), 0.0);
    }

    #[test]
    fn davies_bouldin_overlapping_clusters() {
        // Overlapping clusters should have higher DB
        let data = vec![
            vec![0.0],
            vec![1.0],
            vec![2.0],
            vec![2.5],
            vec![3.0],
            vec![4.0],
        ];
        let labels = vec![0, 0, 0, 1, 1, 1];
        let db = davies_bouldin(&data, &labels, 2);
        assert!(
            db > 0.5,
            "DB = {db}; overlapping clusters should have higher DB"
        );
    }

    // ── Mini-Batch K-Means ──────────────────────────────────────

    #[test]
    fn mini_batch_two_clusters() {
        let data = make_two_clusters();
        let config = MiniBatchKMeansConfig::new(2).batch_size(4);
        let result = mini_batch_kmeans(&data, &config).unwrap();

        assert_eq!(result.k, 2);
        assert_eq!(result.labels.len(), 8);
        // First 4 in same cluster, last 4 in another
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[4], result.labels[5]);
        assert_ne!(result.labels[0], result.labels[4]);
    }

    #[test]
    fn mini_batch_three_clusters() {
        let data = make_three_clusters();
        let config = MiniBatchKMeansConfig::new(3).batch_size(6);
        let result = mini_batch_kmeans(&data, &config).unwrap();

        assert_eq!(result.k, 3);
        assert_eq!(result.labels.len(), 9);
        assert!(result.wcss > 0.0);
        // All cluster sizes should be non-zero
        assert!(result.cluster_sizes.iter().all(|&s| s > 0));
    }

    #[test]
    fn mini_batch_batch_larger_than_n() {
        // Batch size > n: should still work (clamped)
        let data = make_two_clusters();
        let config = MiniBatchKMeansConfig::new(2).batch_size(1000);
        let result = mini_batch_kmeans(&data, &config).unwrap();
        assert_eq!(result.k, 2);
        assert_eq!(result.labels.len(), 8);
    }

    #[test]
    fn mini_batch_single_cluster() {
        let data = vec![vec![1.0, 2.0], vec![1.5, 2.5], vec![1.2, 2.3]];
        let config = MiniBatchKMeansConfig::new(1).batch_size(2);
        let result = mini_batch_kmeans(&data, &config).unwrap();
        assert_eq!(result.k, 1);
        assert!(result.labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn mini_batch_error_empty() {
        let data: Vec<Vec<f64>> = vec![];
        assert!(mini_batch_kmeans(&data, &MiniBatchKMeansConfig::new(2)).is_err());
    }

    #[test]
    fn mini_batch_error_nan() {
        let data = vec![vec![1.0, f64::NAN]];
        assert!(mini_batch_kmeans(&data, &MiniBatchKMeansConfig::new(1)).is_err());
    }

    // ── Gap statistic ───────────────────────────────────────────

    #[test]
    fn gap_two_clusters() {
        let data = make_two_clusters();
        let result = gap_statistic(&data, 1, 4, 5, 42).unwrap();
        assert!(result.best_k >= 1 && result.best_k <= 4);
        assert!(!result.gap_values.is_empty());
        assert_eq!(result.gap_values.len(), result.std_errors.len());
    }

    #[test]
    fn gap_three_clusters() {
        let data = make_three_clusters();
        let result = gap_statistic(&data, 1, 5, 5, 42).unwrap();
        assert!(result.best_k >= 1 && result.best_k <= 5);
    }

    #[test]
    fn gap_values_structure() {
        let data = make_two_clusters();
        let result = gap_statistic(&data, 1, 3, 5, 42).unwrap();
        // Gap values should have entries for k=1,2,3
        for &(k, _) in &result.gap_values {
            assert!((1..=3).contains(&k));
        }
        // Std errors should be non-negative
        for &(_, s) in &result.std_errors {
            assert!(s >= 0.0, "std error should be non-negative: {s}");
        }
    }

    #[test]
    fn gap_error_empty() {
        let data: Vec<Vec<f64>> = vec![];
        assert!(gap_statistic(&data, 1, 3, 5, 42).is_err());
    }

    #[test]
    fn gap_error_invalid_range() {
        let data = make_two_clusters();
        assert!(gap_statistic(&data, 3, 1, 5, 42).is_err()); // k_max < k_min
    }

    /// A k beyond the data, no reference sets, or data a clustering refuses
    /// fail the call instead of returning a k that was never evaluated.
    #[test]
    fn gap_refuses_instead_of_adjusting() {
        let data = make_two_clusters();
        let n = data.len();
        assert_eq!(
            gap_statistic(&data, 1, n + 1, 5, 42).unwrap_err(),
            InsightError::too_few("data", n + 1, n)
        );
        assert!(matches!(
            gap_statistic(&data, 1, 3, 0, 42).unwrap_err(),
            InsightError::ParameterOutOfRange { ref name, .. } if name == "n_refs"
        ));
        let mut nan = data.clone();
        nan[0][0] = f64::NAN;
        assert!(gap_statistic(&nan, 1, 3, 5, 42).is_err());
    }
}
