//! Convolution and max pooling: against direct loops, against finite
//! differences, and inside a `Sequential` model.

// Cloning a handle into a one-element slice reads clearer than from_ref.
#![allow(clippy::cloned_ref_to_slice_refs)]

mod common;

use common::{TINY, assert_close};
use ndarray::{Array1, Array2, Array4, ArrayD, IxDyn, array};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use nn::Float;
use nn::autograd::{GRADIENT_TOLERANCE, Tensor, check_gradients};
use nn::conversions::one_hot_encode;
use nn::random::set_seed;
use nn::{Conv2d, Layer, Loss, MaxPool2d, Optimizer, Sequential};

fn random_nd(shape: &[usize]) -> ArrayD<Float> {
    ArrayD::random(IxDyn(shape), Uniform::new(-1.0, 1.0).expect("range"))
}

fn param(shape: &[usize]) -> Tensor {
    Tensor::param(random_nd(shape))
}

/// Every entry weighted differently, so misplaced gradients cannot cancel
/// out the way they can under a plain `sum`.
fn weighted_sum(t: &Tensor) -> Tensor {
    let weights = ArrayD::from_shape_vec(
        IxDyn(&t.shape()),
        (0..t.len()).map(|i| 1.0 + 0.1 * i as Float).collect(),
    )
    .expect("one weight per entry");
    t.mul(&Tensor::new(weights)).sum()
}

#[track_caller]
fn check(params: &[Tensor], f: impl Fn() -> Tensor) {
    let error = check_gradients(params, f);
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

/// The convolution written as the six nested loops of its definition.
fn naive_conv(
    x: &ArrayD<Float>,
    w: &ArrayD<Float>,
    b: &ArrayD<Float>,
    stride: usize,
    padding: usize,
) -> ArrayD<Float> {
    let (n, c, h, wd) =
        (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (co, kh, kw) = (w.shape()[0], w.shape()[2], w.shape()[3]);
    let oh = (h + 2 * padding - kh) / stride + 1;
    let ow = (wd + 2 * padding - kw) / stride + 1;
    let mut out = Array4::<Float>::zeros((n, co, oh, ow));
    for bi in 0..n {
        for o in 0..co {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = b[[o]];
                    for ci in 0..c {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let iy = (oy * stride + ky) as isize
                                    - padding as isize;
                                let ix = (ox * stride + kx) as isize
                                    - padding as isize;
                                if iy < 0
                                    || ix < 0
                                    || iy >= h as isize
                                    || ix >= wd as isize
                                {
                                    continue;
                                }
                                sum += w[[o, ci, ky, kx]]
                                    * x[[bi, ci, iy as usize, ix as usize]];
                            }
                        }
                    }
                    out[(bi, o, oy, ox)] = sum;
                }
            }
        }
    }
    out.into_dyn()
}

#[test]
fn conv2d_matches_direct_loops() {
    for (stride, padding, kernel) in
        [(1, 0, 3), (1, 1, 3), (2, 2, 5), (2, 0, 2)]
    {
        let x = random_nd(&[2, 3, 7, 6]);
        let w = random_nd(&[4, 3, kernel, kernel]);
        let b = random_nd(&[4]);
        let expected = naive_conv(&x, &w, &b, stride, padding);
        let got = Tensor::new(x).conv2d(
            &Tensor::new(w),
            &Tensor::new(b),
            stride,
            padding,
        );
        assert_eq!(got.shape(), expected.shape());
        assert_close(&got.value(), &expected, 1e-4);
    }
}

#[test]
fn conv2d_known_value() {
    // A 3x3 image of ones, a 2x2 kernel of ones: every window sums 4
    // pixels; with padding 1 the corners only see one pixel.
    let x = Tensor::new(Array4::<Float>::ones((1, 1, 3, 3)));
    let w = Tensor::new(Array4::<Float>::ones((1, 1, 2, 2)));
    let b = Tensor::new(array![0.5]);
    let y = x.conv2d(&w, &b, 1, 0);
    assert_close(
        &y.value(),
        &ArrayD::from_elem(IxDyn(&[1, 1, 2, 2]), 4.5),
        TINY,
    );
    let y = x.conv2d(&w, &b, 1, 1);
    assert_eq!(y.shape(), [1, 1, 4, 4]);
    assert_eq!(y.value()[[0, 0, 0, 0]], 1.5);
    assert_eq!(y.value()[[0, 0, 1, 1]], 4.5);
    assert_eq!(y.value()[[0, 0, 0, 1]], 2.5);
}

#[test]
fn conv2d_gradients() {
    for (stride, padding) in [(1, 1), (2, 0), (2, 1)] {
        let x = param(&[2, 2, 5, 5]);
        let w = param(&[3, 2, 3, 3]);
        let b = param(&[3]);
        check(&[x.clone(), w.clone(), b.clone()], || {
            weighted_sum(&x.conv2d(&w, &b, stride, padding))
        });
    }
}

#[test]
fn conv2d_without_input_gradient() {
    // The first layer of a network sees a constant image: only the
    // weights and bias get gradients.
    let x = Tensor::new(random_nd(&[2, 1, 4, 4]));
    let w = param(&[2, 1, 3, 3]);
    let b = param(&[2]);
    check(&[w.clone(), b.clone()], || {
        weighted_sum(&x.conv2d(&w, &b, 1, 1))
    });
}

#[test]
fn max_pool_values_and_gradients() {
    let x = Tensor::param(
        Array2::from_shape_vec((4, 4), (0..16).map(|v| v as Float).collect())
            .expect("16 entries")
            .into_shape_with_order((1, 1, 4, 4))
            .expect("same entries"),
    );
    let y = x.max_pool2d(2);
    assert_close(
        &y.value(),
        &array![[[[5.0, 7.0], [13.0, 15.0]]]].into_dyn(),
        TINY,
    );
    y.sum().backward();
    let grad = x.grad().expect("gradient").to_owned();
    // Only the four winners get a gradient.
    assert_eq!(grad.sum(), 4.0);
    assert_eq!(grad[[0, 0, 1, 1]], 1.0);
    assert_eq!(grad[[0, 0, 0, 0]], 0.0);

    // Odd size: the last row and column are dropped. Distinct values
    // keep finite differences away from ties.
    let x = Tensor::param(
        Array1::from_iter(
            (0..2 * 3 * 5 * 5).map(|i| ((i * 37) % 101) as Float),
        )
        .into_shape_with_order((2, 3, 5, 5))
        .expect("same entries"),
    );
    assert_eq!(x.max_pool2d(2).shape(), [2, 3, 2, 2]);
    check(&[x.clone()], || weighted_sum(&x.max_pool2d(2)));
}

#[test]
fn conv_and_pool_layers_chain_in_sequential() {
    let conv = Conv2d::new((1, 6, 6), 4, 3, 1, 1);
    assert_eq!(conv.output_shape(), (4, 6, 6));
    let pool = MaxPool2d::new(conv.output_shape(), 2);
    assert_eq!(pool.output_shape(), (4, 3, 3));

    let mut model = Sequential::new();
    model
        .add_layer(Layer::Conv2d(conv))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::MaxPool2d(pool))
        .add_layer(Layer::new_dense(36, 2));
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::adam(1e-2));

    // Class 0: a bright left half; class 1: a bright right half.
    let n = 32;
    let mut x = Array2::<Float>::zeros((n, 36));
    let mut labels = Array1::<Float>::zeros(n);
    for i in 0..n {
        let class = i % 2;
        labels[i] = class as Float;
        for row in 0..6 {
            for col in 0..3 {
                x[(i, row * 6 + col + 3 * class)] = 1.0;
            }
        }
    }
    let y = one_hot_encode(labels).expect("labels");

    let before = model.loss(&x, &y).expect("loss");
    for _ in 0..50 {
        model.fit(&x, &y).expect("fit");
    }
    let after = model.loss(&x, &y).expect("loss");
    assert!(after < before * 0.2, "loss went from {before} to {after}");
    assert_eq!(model.accuracy(&x, &y).expect("accuracy"), 1.0);
}

#[test]
fn conv_layer_rejects_wrong_input_size() {
    let mut model = Sequential::new();
    model.add_layer(Layer::new_conv2d((1, 4, 4), 2, 3, 1, 1));
    assert!(model.predict(&Array2::zeros((3, 15))).is_err());
    assert_eq!(
        model.predict(&Array2::zeros((3, 16))).unwrap().dim(),
        (3, 32)
    );
}

#[test]
fn seed_makes_initialization_repeatable() {
    set_seed(42);
    let a = Conv2d::new((2, 5, 5), 3, 3, 1, 1);
    let order_a: Vec<_> = nn::data::batches(10, 3, true).collect();
    set_seed(42);
    let b = Conv2d::new((2, 5, 5), 3, 3, 1, 1);
    let order_b: Vec<_> = nn::data::batches(10, 3, true).collect();
    assert_eq!(*a.weights.value(), *b.weights.value());
    assert_eq!(order_a, order_b);
    set_seed(43);
    let c = Conv2d::new((2, 5, 5), 3, 3, 1, 1);
    assert_ne!(*a.weights.value(), *c.weights.value());
}
