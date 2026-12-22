//! Shared helpers for the integration tests.
#![allow(dead_code)]

use ndarray::{Array2, ArrayBase, Data, Dimension};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use nn::Float;

/// Tolerance for results that are exact up to rounding: tight in `f64`,
/// looser in the default `f32`.
#[cfg(not(feature = "f64"))]
pub const TINY: Float = 1e-5;
#[cfg(feature = "f64")]
pub const TINY: Float = 1e-12;

/// Step for finite differences in [`numeric_grad`].
#[cfg(not(feature = "f64"))]
const FD_EPS: Float = 1e-2;
#[cfg(feature = "f64")]
const FD_EPS: Float = 1e-6;

/// Asserts that two arrays have the same shape and are element-wise within
/// `tol` of each other.
#[track_caller]
///
/// The two may differ in their dimension type (an `ArrayD` from a tensor
/// against an `Array2` literal) as long as the shapes match.
pub fn assert_close<A, B, D1, D2>(
    actual: &ArrayBase<A, D1>,
    expected: &ArrayBase<B, D2>,
    tol: Float,
) where
    A: Data<Elem = Float>,
    B: Data<Elem = Float>,
    D1: Dimension,
    D2: Dimension,
{
    assert_eq!(actual.shape(), expected.shape(), "shape mismatch");
    for ((idx, a), e) in actual.indexed_iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at {idx:?}: actual {a}, expected {e} (tol {tol})\n\
             actual:\n{actual}\nexpected:\n{expected}"
        );
    }
}

/// Random matrix with entries uniformly drawn from `[low, high)`.
pub fn random(
    rows: usize,
    cols: usize,
    low: Float,
    high: Float,
) -> Array2<Float> {
    Array2::random((rows, cols), Uniform::new(low, high).expect("low < high"))
}

/// Central finite-difference gradient of the scalar function `f` at `x`.
pub fn numeric_grad(
    x: &Array2<Float>,
    f: impl Fn(&Array2<Float>) -> Float,
) -> Array2<Float> {
    let eps = FD_EPS;
    let mut grad = Array2::zeros(x.raw_dim());
    for (idx, g) in grad.indexed_iter_mut() {
        let mut plus = x.clone();
        plus[idx] += eps;
        let mut minus = x.clone();
        minus[idx] -= eps;
        *g = (f(&plus) - f(&minus)) / (2.0 * eps);
    }
    grad
}

/// Saves `value` with [`nn::format::save`] and loads it back.
pub fn round_trip<T>(value: &T, name: &str) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let path = temp_path(name);
    nn::format::save(value, &path).expect("save");
    let loaded = nn::format::load(&path).expect("load");
    std::fs::remove_file(&path).ok();
    loaded
}

/// A temp-file path unique to this test process and `name`.
pub fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("nn-test-{}-{name}", std::process::id()))
}
