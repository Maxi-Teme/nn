//! Small statistics used to judge predictions.

use crate::Float;

/// A tensor entry as `f64`. Statistics and money are computed in `f64`
/// whatever precision the tensors use.
#[allow(clippy::useless_conversion)] // a no-op with the `f64` feature
pub fn wide(value: Float) -> f64 {
    f64::from(value)
}

/// Pearson correlation of two equally long series: +1 if they move
/// together on a straight line, 0 if unrelated, -1 if opposite. `NaN` if
/// either is constant or there are fewer than two values.
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "series must have the same length");
    let n = a.len() as f64;
    if a.len() < 2 {
        return f64::NAN;
    }
    let mean_a = a.iter().sum::<f64>() / n;
    let mean_b = b.iter().sum::<f64>() / n;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - mean_a, y - mean_b);
        ab += dx * dy;
        aa += dx * dx;
        bb += dy * dy;
    }
    ab / (aa * bb).sqrt()
}

/// The rank of every value (0 for the smallest); equal values share the
/// average of their ranks.
pub fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[end]] == values[order[start]] {
            end += 1;
        }
        let shared = (start + end - 1) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = shared;
        }
        start = end;
    }
    ranks
}

/// Spearman rank correlation: the Pearson correlation of the ranks. It
/// asks only "did the order come out right?" and is not thrown off by a
/// few extreme values, which is why it is the usual measure for return
/// predictions.
pub fn rank_correlation(a: &[f64], b: &[f64]) -> f64 {
    correlation(&ranks(a), &ranks(b))
}

/// Mean and sample standard deviation.
pub fn mean_std(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, f64::NAN);
    }
    let variance =
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance.sqrt())
}

/// How many standard errors the mean is away from zero. Above about 2 is
/// the usual threshold for "probably not luck", provided the values are
/// independent and you only looked once. Every further variant you try on
/// the same data raises the bar.
pub fn t_statistic(values: &[f64]) -> f64 {
    let (mean, std) = mean_std(values);
    mean / (std / (values.len() as f64).sqrt())
}
