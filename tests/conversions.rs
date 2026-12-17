use ndarray::array;
use nn::Float;
use nn::NNError;
use nn::conversions::{one_hot_decode, one_hot_encode};

#[test]
fn one_hot_encode_basic() {
    let encoded = one_hot_encode(array![0.0, 2.0, 1.0]).unwrap();
    assert_eq!(
        encoded,
        array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    );
}

#[test]
fn one_hot_round_trip() {
    let labels = array![3.0, 0.0, 1.0, 3.0, 2.0];
    let decoded = one_hot_decode(&one_hot_encode(labels).unwrap()).unwrap();
    assert_eq!(decoded, array![3, 0, 1, 3, 2]);
}

/// Design pitfall (documented, not a failure): the number of classes is
/// inferred from the largest label present. A split that happens to miss
/// the top class gets a narrower encoding than the training set.
#[test]
fn one_hot_width_depends_on_data() {
    assert_eq!(one_hot_encode(array![0.0, 1.0, 2.0]).unwrap().ncols(), 3);
    assert_eq!(one_hot_encode(array![0.0, 1.0]).unwrap().ncols(), 2);
}

#[test]
fn one_hot_encode_rejects_invalid_labels() {
    for bad in [-1.0, 0.5, Float::NAN, Float::INFINITY] {
        let err = one_hot_encode(array![0.0, bad]).unwrap_err();
        assert!(
            matches!(err, NNError::InvalidLabel { index: 1, .. }),
            "{bad}: {err}"
        );
    }
}

#[test]
fn one_hot_decode_rejects_all_zero_row() {
    let err = one_hot_decode(&array![[0.0, 1.0], [0.0, 0.0]]).unwrap_err();
    assert!(matches!(err, NNError::EmptyOneHotRow { index: 1 }), "{err}");
}
