//! The gap statistic says 1 for data without clusters, correlated or not,
//! and still counts the clusters of data that have them.

use u_insight::clustering::gap_statistic;

/// SplitMix64, and normal deviates from it.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

/// The K chosen from 1..=6 for five samples of 200 rows.
fn chosen(row: impl Fn(&mut Rng, usize) -> Vec<f64>) -> Vec<usize> {
    (0..5)
        .map(|s| {
            let mut rng = Rng(s * 7919 + 1);
            let data: Vec<Vec<f64>> = (0..200).map(|i| row(&mut rng, i)).collect();
            gap_statistic(&data, 1, 6, 10, 42).unwrap().best_k
        })
        .collect()
}

#[test]
fn correlated_columns_are_not_clusters() {
    for rho in [0.0, 0.5, 0.7, 0.9, 0.99_f64] {
        let ks = chosen(|r, _| {
            let a = r.normal();
            vec![a, rho * a + (1.0 - rho * rho).sqrt() * r.normal()]
        });
        assert_eq!(ks, [1; 5], "correlation {rho}");
    }
    let one_factor = chosen(|r, _| {
        let f = r.normal();
        (0..6)
            .map(|_| 0.9 * f + 0.19_f64.sqrt() * r.normal())
            .collect()
    });
    assert_eq!(one_factor, [1; 5]);
}

#[test]
fn clusters_are_counted() {
    for k in [2, 3, 5] {
        let radius = 8.0 * k as f64 / 3.0;
        let ks = chosen(|r, i| {
            let t = std::f64::consts::TAU * (i % k) as f64 / k as f64;
            vec![radius * t.cos() + r.normal(), radius * t.sin() + r.normal()]
        });
        assert_eq!(ks, [k; 5]);
    }
}

/// Three values repeated exactly are three groups in any unit.
/// Units are powers of two, so that the dispersion of three groups is exactly 0.
#[test]
fn repeated_values_are_groups_in_any_unit() {
    for unit in [2.0_f64.powi(-20), 1.0, 2.0_f64.powi(20)] {
        let data: Vec<Vec<f64>> = (0..30)
            .map(|i| vec![[0.0, 1.0, 5.0][i % 3] * unit])
            .collect();
        assert_eq!(gap_statistic(&data, 1, 5, 10, 42).unwrap().best_k, 3);
    }
    let constant = vec![vec![2.5, 1.0]; 10];
    assert_eq!(gap_statistic(&constant, 1, 4, 10, 42).unwrap().best_k, 1);
    assert_eq!(gap_statistic(&[vec![1.0]], 1, 1, 10, 42).unwrap().best_k, 1);
}
