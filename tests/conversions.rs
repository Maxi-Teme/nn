use ndarray::array;
use nn::conversions::{one_hot_decode, one_hot_encode};

#[test]
fn one_hot_encode_basic() {
    let encoded = one_hot_encode(array![0.0, 2.0, 1.0]);
    assert_eq!(
        encoded,
        array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    );
}

#[test]
fn one_hot_round_trip() {
    let labels = array![3.0, 0.0, 1.0, 3.0, 2.0];
    assert_eq!(one_hot_decode(&one_hot_encode(labels.clone())), labels);
}

/// Design pitfall (documented, not a failure): the number of classes is
/// inferred from the largest label present. A split that happens to miss
/// the top class gets a narrower encoding than the training set.
#[test]
fn one_hot_width_depends_on_data() {
    assert_eq!(one_hot_encode(array![0.0, 1.0, 2.0]).ncols(), 3);
    assert_eq!(one_hot_encode(array![0.0, 1.0]).ncols(), 2);
}
