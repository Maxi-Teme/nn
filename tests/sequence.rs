//! Sequence layers: 1-D convolution and pooling against direct loops,
//! GRU and LSTM against their equations written out with ndarray, all of
//! them against finite differences, and inside a `Sequential` model.

// Cloning a handle into a one-element slice reads clearer than from_ref.
#![allow(clippy::cloned_ref_to_slice_refs)]

mod common;

use common::{TINY, assert_close};
use ndarray::{Array1, Array2, ArrayD, IxDyn, array, s};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use nn::Float;
use nn::autograd::{GRADIENT_TOLERANCE, Tensor, check_gradients};
use nn::conversions::one_hot_encode;
use nn::random::set_seed;
use nn::recurrent::Output;
use nn::{Conv1d, Gru, Layer, Loss, Lstm, MaxPool1d, Optimizer, Sequential};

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

/// The 1-D convolution written as the loops of its definition.
fn naive_conv1d(
    x: &ArrayD<Float>,
    w: &ArrayD<Float>,
    b: &ArrayD<Float>,
    stride: usize,
    padding: usize,
) -> ArrayD<Float> {
    let (n, c, len) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let (c_out, k) = (w.shape()[0], w.shape()[2]);
    let out_len = (len + 2 * padding - k) / stride + 1;
    let mut y = ArrayD::zeros(IxDyn(&[n, c_out, out_len]));
    for bi in 0..n {
        for o in 0..c_out {
            for t in 0..out_len {
                let mut sum = b[[o]];
                for ci in 0..c {
                    for ki in 0..k {
                        let at = (t * stride + ki) as isize - padding as isize;
                        if (0..len as isize).contains(&at) {
                            sum += w[[o, ci, ki]] * x[[bi, ci, at as usize]];
                        }
                    }
                }
                y[[bi, o, t]] = sum;
            }
        }
    }
    y
}

#[test]
fn conv1d_matches_direct_loops() {
    for (stride, padding, kernel) in
        [(1, 0, 3), (1, 2, 5), (2, 1, 3), (3, 0, 2)]
    {
        let x = random_nd(&[2, 3, 11]);
        let w = random_nd(&[4, 3, kernel]);
        let b = random_nd(&[4]);
        let expected = naive_conv1d(&x, &w, &b, stride, padding);
        let got = Tensor::new(x).conv1d(
            &Tensor::new(w),
            &Tensor::new(b),
            stride,
            padding,
        );
        assert_close(&*got.value(), &expected, TINY);
    }
}

#[test]
fn conv1d_gradients() {
    for (stride, padding) in [(1, 1), (2, 0)] {
        let (x, w, b) = (param(&[2, 2, 7]), param(&[3, 2, 3]), param(&[3]));
        check(&[x.clone(), w.clone(), b.clone()], || {
            weighted_sum(&x.conv1d(&w, &b, stride, padding))
        });
    }
}

#[test]
fn max_pool1d_values_and_gradients() {
    let x = Tensor::param(
        array![[[1.0, 3.0, 2.0, -1.0, 5.0], [0.0, -2.0, 4.0, 4.5, 9.0]]]
            .into_dyn(),
    );
    let y = x.max_pool1d(2);
    // The fifth step is left over and dropped.
    assert_close(&*y.value(), &array![[[3.0, 2.0], [0.0, 4.5]]], 0.0);
    weighted_sum(&y).backward();
    let grad = x.grad().expect("gradient").to_owned();
    assert_close(
        &grad,
        &array![[[0.0, 1.0, 1.1, 0.0, 0.0], [1.2, 0.0, 0.0, 1.3, 0.0]]],
        TINY,
    );

    // Distinct values keep finite differences away from ties.
    let x = Tensor::param(
        Array1::from_iter((0..2 * 3 * 8).map(|i| ((i * 37) % 101) as Float))
            .into_shape_with_order((2, 3, 8))
            .expect("same entries"),
    );
    check(&[x.clone()], || weighted_sum(&x.max_pool1d(3)));
}

#[test]
fn conv1d_layer_reads_steps_by_channels() {
    let conv = Conv1d::new(2, 3, 3, 1, 1);
    // Two samples of 5 steps with 2 channels, as rows of 10.
    let rows = Array2::from_shape_fn((2, 10), |(i, j)| (i * 10 + j) as Float);
    let got = conv.forward(&Tensor::new(rows.clone()));
    assert_eq!(got.shape(), [2, 15]);
    assert_eq!(conv.n_outputs(10), 15);

    // The same through the tensor operation on (batch, channels, steps).
    let channels_first = rows
        .into_shape_with_order((2, 5, 2))
        .expect("steps x channels")
        .permuted_axes([0, 2, 1]);
    let expected = Tensor::new(channels_first.to_owned()).conv1d(
        &conv.weights,
        &conv.biases,
        1,
        1,
    );
    let expected = expected
        .value()
        .clone()
        .permuted_axes(IxDyn(&[0, 2, 1]))
        .as_standard_layout()
        .into_shape_with_order((2, 15))
        .expect("rows")
        .to_owned();
    assert_close(&*got.value(), &expected, TINY);

    let pool = MaxPool1d::new(3, 2);
    assert_eq!(pool.n_outputs(15), 6);
    assert_eq!(pool.forward(&got).shape(), [2, 6]);
}

fn sigmoid(x: &Array2<Float>) -> Array2<Float> {
    x.mapv(|v| 1.0 / (1.0 + (-v).exp()))
}

fn matrix(t: &Tensor) -> Array2<Float> {
    t.value().clone().into_dimensionality().expect("a matrix")
}

/// The GRU equations, step by step with plain ndarray.
fn naive_gru(gru: &Gru, x: &Array2<Float>, steps: usize) -> Vec<Array2<Float>> {
    let h_size = gru.hidden();
    let f = gru.features();
    let (wi, wh) = (matrix(&gru.input_weights), matrix(&gru.state_weights));
    let (bi, bh) = (matrix(&gru.input_biases), matrix(&gru.state_biases));
    let part = |a: &Array2<Float>, g: usize| {
        a.slice(s![.., g * h_size..(g + 1) * h_size]).to_owned()
    };
    let mut h = Array2::zeros((x.nrows(), h_size));
    let mut states = Vec::new();
    for t in 0..steps {
        let xt = x.slice(s![.., t * f..(t + 1) * f]);
        let gx = xt.dot(&wi) + &bi;
        let gh = h.dot(&wh) + &bh;
        let r = sigmoid(&(part(&gx, 0) + part(&gh, 0)));
        let z = sigmoid(&(part(&gx, 1) + part(&gh, 1)));
        let n = (part(&gx, 2) + &r * &part(&gh, 2)).mapv(Float::tanh);
        h = (1.0 - &z) * &n + &z * &h;
        states.push(h.clone());
    }
    states
}

/// The LSTM equations, step by step with plain ndarray.
fn naive_lstm(
    lstm: &Lstm,
    x: &Array2<Float>,
    steps: usize,
) -> Vec<Array2<Float>> {
    let h_size = lstm.hidden();
    let f = lstm.features();
    let (wi, wh) = (matrix(&lstm.input_weights), matrix(&lstm.state_weights));
    let b = matrix(&lstm.biases);
    let part = |a: &Array2<Float>, g: usize| {
        a.slice(s![.., g * h_size..(g + 1) * h_size]).to_owned()
    };
    let mut h = Array2::zeros((x.nrows(), h_size));
    let mut c = Array2::zeros((x.nrows(), h_size));
    let mut states = Vec::new();
    for t in 0..steps {
        let xt = x.slice(s![.., t * f..(t + 1) * f]);
        let gates = xt.dot(&wi) + h.dot(&wh) + &b;
        let (i, fg, o) = (
            sigmoid(&part(&gates, 0)),
            sigmoid(&part(&gates, 1)),
            sigmoid(&part(&gates, 2)),
        );
        let g = part(&gates, 3).mapv(Float::tanh);
        c = &fg * &c + &i * &g;
        h = &o * &c.mapv(Float::tanh);
        states.push(h.clone());
    }
    states
}

/// Concatenates states side by side: `(batch, steps * hidden)`.
fn side_by_side(states: &[Array2<Float>]) -> Array2<Float> {
    let views: Vec<_> = states.iter().map(|s| s.view()).collect();
    ndarray::concatenate(ndarray::Axis(1), &views).expect("same rows")
}

#[test]
fn gru_matches_its_equations() {
    let (features, hidden, steps) = (2, 3, 4);
    let x = random_nd(&[5, steps * features])
        .into_dimensionality()
        .expect("rows");
    let gru = Gru::new(features, hidden, Output::Sequence);
    let expected = naive_gru(&gru, &x, steps);

    let all = gru.forward(&Tensor::new(x.clone()));
    assert_eq!(all.shape(), [5, steps * hidden]);
    assert_close(&*all.value(), &side_by_side(&expected), TINY);

    let last = Gru {
        output: Output::Last,
        ..gru
    };
    assert_close(
        &*last.forward(&Tensor::new(x)).value(),
        expected.last().expect("a step"),
        TINY,
    );
}

#[test]
fn lstm_matches_its_equations() {
    let (features, hidden, steps) = (2, 3, 4);
    let x: Array2<Float> = random_nd(&[5, steps * features])
        .into_dimensionality()
        .expect("rows");
    let lstm = Lstm::new(features, hidden, Output::Sequence);
    // The forget gate's biases start at 1, the others at 0.
    let biases = matrix(&lstm.biases);
    assert_eq!(
        biases.slice(s![0, hidden..2 * hidden]).sum(),
        hidden as Float
    );
    assert_eq!(biases.sum(), hidden as Float);
    let expected = naive_lstm(&lstm, &x, steps);

    // The 3-D layout gives the same result as rows.
    let x3 = x
        .clone()
        .into_shape_with_order((5, steps, features))
        .unwrap();
    for input in [Tensor::new(x), Tensor::new(x3)] {
        let all = lstm.forward(&input);
        assert_close(&*all.value(), &side_by_side(&expected), TINY);
    }
}

#[test]
fn gru_gradients() {
    for output in [Output::Last, Output::Sequence] {
        let gru = Gru::new(2, 3, output);
        let x = param(&[2, 8]);
        let mut params = gru.params();
        params.push(x.clone());
        check(&params, || weighted_sum(&gru.forward(&x)));
    }
}

#[test]
fn lstm_gradients() {
    for output in [Output::Last, Output::Sequence] {
        let lstm = Lstm::new(2, 3, output);
        let x = param(&[2, 8]);
        let mut params = lstm.params();
        params.push(x.clone());
        check(&params, || weighted_sum(&lstm.forward(&x)));
    }
}

#[test]
fn parameter_counts() {
    let count =
        |params: Vec<Tensor>| -> usize { params.iter().map(Tensor::len).sum() };
    let (f, h) = (3, 16);
    assert_eq!(
        count(Gru::new(f, h, Output::Last).params()),
        3 * h * (f + h + 2)
    );
    assert_eq!(
        count(Lstm::new(f, h, Output::Last).params()),
        4 * h * (f + h + 1)
    );
}

/// Sequences of 10 steps whose class is the sign of the *first* step; the
/// rest is noise. Only a layer that remembers across steps gets them all.
fn first_step_task() -> (Array2<Float>, Array2<Float>) {
    let n = 32;
    let mut x = random_nd(&[n, 10]).into_dimensionality().expect("rows");
    let mut labels = Array1::<Float>::zeros(n);
    for i in 0..n {
        let class = i % 2;
        labels[i] = class as Float;
        x[(i, 0)] = if class == 1 { 1.0 } else { -1.0 };
    }
    (x, one_hot_encode(labels).expect("labels"))
}

fn train_and_check(model: &mut Sequential) {
    let (x, y) = first_step_task();
    model
        .set_loss_fn(Loss::new_scce())
        .set_optimizer(Optimizer::adam(2e-2));
    let before = model.loss(&x, &y).expect("loss");
    for _ in 0..150 {
        model.fit(&x, &y).expect("fit");
    }
    let after = model.loss(&x, &y).expect("loss");
    assert!(after < before * 0.2, "loss went from {before} to {after}");
    assert_eq!(model.accuracy(&x, &y).expect("accuracy"), 1.0);

    // Saved and loaded, the model gives the same answers.
    let dir = std::env::temp_dir().join(format!(
        "nn-sequence-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.nn");
    model.save(&path).expect("save");
    let loaded = Sequential::load(&path).expect("load");
    std::fs::remove_dir_all(&dir).unwrap();
    assert_close(
        &loaded.predict(&x).unwrap(),
        &model.predict(&x).unwrap(),
        0.0,
    );
}

#[test]
fn stacked_gru_learns_to_remember() {
    set_seed(1);
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_gru(1, 8, Output::Sequence))
        .add_layer(Layer::new_gru(8, 8, Output::Last))
        .add_layer(Layer::new_dense(8, 2));
    train_and_check(&mut model);
}

#[test]
fn conv_then_lstm_learns_to_remember() {
    set_seed(2);
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_conv1d(1, 4, 3, 1, 1))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_max_pool1d(4, 2))
        .add_layer(Layer::new_lstm(4, 8, Output::Last))
        .add_layer(Layer::new_dense(8, 2));
    train_and_check(&mut model);
}

#[test]
fn sequence_layers_work_for_any_length() {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_conv1d(1, 2, 3, 1, 0))
        .add_layer(Layer::new_gru(2, 5, Output::Last))
        .add_layer(Layer::new_dense(5, 1));
    for steps in [3, 7, 20] {
        let out = model.predict(&Array2::zeros((4, steps))).unwrap();
        assert_eq!(out.dim(), (4, 1));
    }
}
