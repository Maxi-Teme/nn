//! Ridge regression: the linear baseline every network has to beat.
//!
//! A linear model predicts `y = w · x + b`. Least squares picks the
//! weights that minimise the squared error on the training rows. With
//! noisy targets (and returns are almost all noise) plain least squares
//! happily fits the noise, so ridge regression adds a penalty
//! `lambda * |w|^2` that pulls the weights toward zero. The minimum has a
//! closed form:
//!
//! ```text
//! w = (XᵀX + lambda * n * I)⁻¹ Xᵀy
//! ```
//!
//! No learning rate, no epochs, no random start: the same data always
//! gives the same weights. If a network cannot beat this, the network is
//! not adding anything.

use ndarray::{Array1, Array2};

use super::metrics::wide;
use crate::Float;

/// A fitted linear model.
#[derive(Debug, Clone)]
pub struct Ridge {
    pub weights: Vec<f64>,
    pub intercept: f64,
}

impl Ridge {
    /// Fits `y ≈ x · weights + intercept`. `lambda` is the penalty per
    /// sample, so the same value means the same strength on small and
    /// large training sets. The intercept is not penalised.
    ///
    /// # Panics
    ///
    /// Panics if `x` and `y` differ in rows or `x` is empty.
    pub fn fit(x: &Array2<Float>, y: &Array2<Float>, lambda: f64) -> Self {
        let (n, d) = x.dim();
        assert!(n > 0 && d > 0, "ridge needs data");
        assert_eq!(y.nrows(), n, "one target per row");

        // Centre the columns: then the intercept is the mean of y and the
        // penalty does not touch it.
        let mut mean_x = vec![0.0; d];
        let mut mean_y = 0.0;
        for (row, target) in x.rows().into_iter().zip(y.column(0)) {
            for (m, &v) in mean_x.iter_mut().zip(row) {
                *m += wide(v);
            }
            mean_y += wide(*target);
        }
        mean_x.iter_mut().for_each(|m| *m /= n as f64);
        mean_y /= n as f64;

        // The normal equations: a = XᵀX + lambda n I, b = Xᵀy.
        let mut a = vec![0.0; d * d];
        let mut b = vec![0.0; d];
        let mut centred = vec![0.0; d];
        for (row, target) in x.rows().into_iter().zip(y.column(0)) {
            for ((c, &v), m) in centred.iter_mut().zip(row).zip(&mean_x) {
                *c = wide(v) - m;
            }
            let t = wide(*target) - mean_y;
            for i in 0..d {
                b[i] += centred[i] * t;
                // Only the lower triangle; the matrix is symmetric.
                for j in 0..=i {
                    a[i * d + j] += centred[i] * centred[j];
                }
            }
        }
        for i in 0..d {
            // A tiny floor keeps a constant column from making the matrix
            // singular when lambda is 0.
            a[i * d + i] += lambda * n as f64 + 1e-9;
        }

        let weights = solve_cholesky(a, b, d);
        let intercept = mean_y
            - weights.iter().zip(&mean_x).map(|(w, m)| w * m).sum::<f64>();
        Self { weights, intercept }
    }

    /// One prediction per row.
    pub fn predict(&self, x: &Array2<Float>) -> Array1<f64> {
        x.rows()
            .into_iter()
            .map(|row| {
                self.intercept
                    + row
                        .iter()
                        .zip(&self.weights)
                        .map(|(&v, w)| wide(v) * w)
                        .sum::<f64>()
            })
            .collect()
    }
}

/// Solves `A w = b` for a symmetric positive definite `A`, given by its
/// lower triangle in row-major order.
///
/// Cholesky splits `A = L Lᵀ` with `L` lower triangular. Then
/// `L (Lᵀ w) = b` is two triangular systems, each solved by substitution
/// one row at a time.
fn solve_cholesky(mut a: Vec<f64>, mut b: Vec<f64>, d: usize) -> Vec<f64> {
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= a[i * d + k] * a[j * d + k];
            }
            a[i * d + j] = if i == j {
                assert!(sum > 0.0, "matrix is not positive definite");
                sum.sqrt()
            } else {
                sum / a[j * d + j]
            };
        }
    }
    // L z = b, top to bottom.
    for i in 0..d {
        for k in 0..i {
            b[i] -= a[i * d + k] * b[k];
        }
        b[i] /= a[i * d + i];
    }
    // Lᵀ w = z, bottom to top.
    for i in (0..d).rev() {
        for k in i + 1..d {
            b[i] -= a[k * d + i] * b[k];
        }
        b[i] /= a[i * d + i];
    }
    b
}
