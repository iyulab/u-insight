//! Permutation importance on collinear features: columns that are exact or
//! near combinations of each other must not blow the scores up, and the
//! features the target is built from must rank first.

use u_insight::feature_importance::permutation_importance;

fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

/// Groups of six summaries of one measurement (first, last, mean, min, max,
/// last − first); the target is built from the means of the first
/// `signal_groups` groups. `exact` makes the last column an exact difference.
fn grouped(
    n: usize,
    groups: usize,
    signal_groups: usize,
    exact: bool,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut s = 1_u64;
    let mut cols = Vec::new();
    let mut y = vec![0.0; n];
    for g in 0..groups {
        let first: Vec<f64> = (0..n).map(|_| uniform(&mut s)).collect();
        let last: Vec<f64> = first
            .iter()
            .map(|f| 0.9 * f + 0.3 * uniform(&mut s))
            .collect();
        let mean: Vec<f64> = first
            .iter()
            .zip(&last)
            .map(|(a, b)| 0.5 * (a + b) + 0.05 * uniform(&mut s))
            .collect();
        let min: Vec<f64> = first.iter().zip(&last).map(|(a, b)| a.min(*b)).collect();
        let max: Vec<f64> = first.iter().zip(&last).map(|(a, b)| a.max(*b)).collect();
        let delta: Vec<f64> = first
            .iter()
            .zip(&last)
            .map(|(a, b)| b - a + if exact { 0.0 } else { 0.01 * uniform(&mut s) })
            .collect();
        if g < signal_groups {
            for (yi, m) in y.iter_mut().zip(&mean) {
                *yi += 0.3 * m;
            }
        }
        cols.extend([first, last, mean, min, max, delta]);
    }
    for v in y.iter_mut() {
        *v += 0.3 * uniform(&mut s);
    }
    (cols, y)
}

fn check(exact: bool) {
    let (n, groups, signal) = (400, 24, 4);
    let (cols, y) = grouped(n, groups, signal, exact);
    let names: Vec<String> = (0..cols.len()).map(|i| format!("f{i}")).collect();
    let r = permutation_importance(&cols, &names, &y, 5, 42).expect("valid input");
    // A drop of R² cannot sensibly exceed the R² there was to lose by much;
    // least squares scored drops of 10 and more on this layout.
    let top = r.features[0].importance;
    assert!(top < 1.0, "exact={exact}: top importance {top}");
    // The six most important features all belong to the signal groups.
    for f in r.features.iter().take(6) {
        assert!(
            f.index / 6 < signal,
            "exact={exact}: {} (group {}) ranked in the top six",
            f.name,
            f.index / 6
        );
    }
}

#[test]
fn exactly_dependent_columns_keep_scores_bounded_and_rank_the_signal_first() {
    check(true);
}

#[test]
fn nearly_dependent_columns_keep_scores_bounded_and_rank_the_signal_first() {
    check(false);
}
