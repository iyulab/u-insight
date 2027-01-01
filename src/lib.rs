//! # u-insight
//!
//! Statistical analysis and data profiling engine with C FFI bindings.
//!
//! u-insight transforms raw tabular data into actionable statistical
//! insights. It operates in two distinct layers:
//!
//! - **Profiling** — tolerates dirty data, reports data quality and statistics
//! - **Analysis** — requires clean data, discovers patterns and relationships
//!
//! ## Modules
//!
//! - [`dataframe`] — Column-major tabular data model (DataFrame, Column, DataType)
//! - [`csv_parser`] — CSV parsing with automatic type inference
//! - [`json_parser`] — JSON parsing with automatic type inference
//! - [`profiling`] — Column-level and dataset-level data profiling
//! - [`analysis`] — Correlation (Pearson/Spearman), regression (simple/multiple OLS), Cramér's V
//! - [`clustering`] — K-Means++ (auto-K, Gap Statistic), Mini-Batch K-Means, DBSCAN, Hierarchical (4 linkages), HDBSCAN
//! - [`distribution`] — ECDF, histogram, QQ-plot, normality tests (KS, JB, Shapiro-Wilk, Anderson-Darling), Grubbs, distribution fitting
//! - [`pca`] — Principal Component Analysis (dimensionality reduction)
//! - [`isolation_forest`] — Isolation Forest anomaly detection (Liu et al. 2008)
//! - [`lof`] — Local Outlier Factor (LOF) density-based anomaly detection
//! - [`mahalanobis`] — Mahalanobis distance multivariate outlier detection
//! - [`feature_importance`] — Composite importance, ANOVA F-test, Mutual Information, Permutation Importance
//! - [`ffi`] — C FFI bindings (38 functions, 21 structs, auto-generated C header via cbindgen)
//! - [`error`] — Error types
//!
//! ## Quick Start
//!
//! ```
//! use u_insight::csv_parser::CsvParser;
//! use u_insight::dataframe::DataType;
//!
//! let csv = "name,value,active\nAlice,1.5,true\nBob,2.3,false\nCharlie,3.1,true\n";
//! let df = CsvParser::new().parse_str(csv).unwrap();
//!
//! assert_eq!(df.row_count(), 3);
//! assert_eq!(df.column_count(), 3);
//!
//! // Type inference: name=Text, value=Numeric, active=Boolean
//! let schema = df.schema();
//! assert_eq!(schema[1].1, DataType::Numeric);
//! assert_eq!(schema[2].1, DataType::Boolean);
//! ```

/// This crate's version, as published (`CARGO_PKG_VERSION`) — for a consumer
/// that reports what it was built against without reading a lock file.
///
/// ```
/// assert!(!u_insight::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod analysis;
pub mod clustering;
pub mod csv_parser;
pub mod dataframe;
mod distance;
pub mod distribution;
pub mod error;
pub mod feature_importance;
#[cfg(not(target_arch = "wasm32"))]
pub mod ffi;
#[cfg(test)]
mod header_contract;
pub mod isolation_forest;
pub mod json_parser;
mod knn;
pub mod lof;
pub mod mahalanobis;
pub mod pca;
pub mod profiling;
mod refusal;

#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(feature = "wasm")]
mod objects_only;

#[cfg(all(test, feature = "wasm"))]
mod engine_card;

// The README's Rust examples are the first code most users copy, so they are
// compiled and run with the doc-tests. Without this they were checked by
// nothing.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
