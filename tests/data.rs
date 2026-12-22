use ndarray::array;
use nn::Error;
use nn::data::{batches, one_hot, spiral};
use nn::functions::argmax;
use nn::random::set_seed;

#[test]
fn one_hot_basic() {
    let encoded = one_hot(&[0, 2, 1], 3).unwrap();
    assert_eq!(
        encoded,
        array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    );
}

#[test]
fn one_hot_round_trip_with_argmax() {
    let labels = [3, 0, 1, 3, 2];
    let decoded = argmax(&one_hot(&labels, 4).unwrap());
    assert_eq!(decoded.to_vec(), labels);
}

/// The width is the given number of classes, not the largest label seen.
#[test]
fn one_hot_width_is_the_number_of_classes() {
    assert_eq!(one_hot(&[0, 1], 5).unwrap().ncols(), 5);
}

#[test]
fn one_hot_rejects_labels_out_of_range() {
    let err = one_hot(&[0, 3], 3).unwrap_err();
    assert!(
        matches!(
            err,
            Error::LabelOutOfRange {
                index: 1,
                label: 3,
                classes: 3
            }
        ),
        "{err}"
    );
}

#[test]
fn batches_cover_every_sample_once() {
    let mut seen: Vec<usize> = batches(10, 3, true).flatten().collect();
    seen.sort();
    assert_eq!(seen, (0..10).collect::<Vec<_>>());
}

#[test]
fn spiral_has_its_shape_and_follows_the_seed() {
    set_seed(3);
    let (x, labels) = spiral(50, 3);
    assert_eq!(x.dim(), (150, 2));
    assert_eq!(labels.len(), 150);
    assert_eq!(labels[49..51], [0, 1]);
    set_seed(3);
    assert_eq!(spiral(50, 3).0, x);
}
