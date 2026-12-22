//! Tensors with more than two axes: every n-dimensional operation against
//! finite differences, and against the matrix version it generalizes.

// Cloning a handle into a one-element slice reads clearer than from_ref.
#![allow(clippy::cloned_ref_to_slice_refs)]

mod common;

use common::{TINY, assert_close};
use ndarray::{ArrayD, IxDyn};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use nn::Float;
use nn::autograd::{
    AsMatrix, GRADIENT_TOLERANCE, Tensor, check_gradients, no_grad,
};
use nn::modules::{LayerNorm, MultiHeadAttention};

fn random_nd(shape: &[usize]) -> ArrayD<Float> {
    ArrayD::random(IxDyn(shape), Uniform::new(-1.0, 1.0).expect("range"))
}

fn param(shape: &[usize]) -> Tensor {
    Tensor::param(random_nd(shape))
}

/// Every entry weighted differently, so swapped or transposed gradients
/// cannot cancel out the way they can under a plain `sum`.
fn weighted_sum(t: &Tensor) -> Tensor {
    let shape = t.shape();
    let len = t.len();
    let weights = ArrayD::from_shape_vec(
        IxDyn(&shape),
        (0..len).map(|i| 1.0 + 0.1 * i as Float).collect(),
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

#[test]
fn shape_accessors() {
    let t = param(&[2, 3, 4]);
    assert_eq!(t.shape(), [2, 3, 4]);
    assert_eq!(t.ndim(), 3);
    assert_eq!(t.len(), 24);
    assert_eq!(param(&[3, 5]).shape2(), (3, 5));
}

#[test]
#[should_panic(expected = "expected a matrix")]
fn shape2_needs_a_matrix() {
    param(&[2, 3, 4]).shape2();
}

#[test]
fn elementwise_ops_and_broadcasting_over_leading_axes() {
    let x = param(&[2, 3, 4]);
    // A row broadcast to every position of every batch entry, as a bias.
    let row = param(&[1, 4]);
    let per_batch = param(&[2, 1, 4]);
    let scalar = param(&[1, 1]);
    check(&[x.clone(), row.clone()], || weighted_sum(&x.add(&row)));
    check(&[x.clone(), per_batch.clone()], || {
        weighted_sum(&x.mul(&per_batch))
    });
    check(&[x.clone(), scalar.clone()], || {
        weighted_sum(&x.sub(&scalar))
    });
    check(&[x.clone()], || weighted_sum(&x.tanh().exp()));

    row.zero_grad();
    x.add(&row).sum().backward();
    assert_eq!(row.grad().unwrap().shape(), [1, 4]);
    // Every entry of the row was used 2 * 3 times.
    assert!(row.grad().unwrap().iter().all(|&g| (g - 6.0).abs() < TINY));
}

#[test]
#[should_panic(expected = "cannot be broadcast")]
fn incompatible_nd_shapes_panic() {
    param(&[2, 3, 4]).add(&param(&[3, 3]));
}

#[test]
fn reshape_and_permute() {
    let x = param(&[2, 3, 4]);
    let r = x.reshape(&[6, 4]);
    assert_eq!(r.shape(), [6, 4]);
    // Row-major order: row 4 of the reshaped is entry (1, 1) of x.
    let entry = x
        .value()
        .index_axis(ndarray::Axis(0), 1)
        .index_axis(ndarray::Axis(0), 1)
        .iter()
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(r.value().matrix().row(4).to_vec(), entry);
    check(&[x.clone()], || weighted_sum(&x.reshape(&[4, 6])));

    let p = x.permute(&[2, 0, 1]);
    assert_eq!(p.shape(), [4, 2, 3]);
    assert_eq!(p.value()[[3, 1, 2]], x.value()[[1, 2, 3]]);
    check(&[x.clone()], || weighted_sum(&x.permute(&[2, 0, 1])));
    check(&[x.clone()], || {
        weighted_sum(&x.permute(&[1, 0, 2]).reshape(&[3, 8]))
    });
}

#[test]
#[should_panic(expected = "changes the number of entries")]
fn reshape_checks_the_size() {
    param(&[2, 3]).reshape(&[4, 2]);
}

/// Orders that keep the batch axis and rotate the rest run as blocked
/// transposes: they must agree with ndarray, forward and backward.
#[test]
fn permute_rotations_match_ndarray() {
    let x = param(&[3, 5, 7, 2, 33]);
    for axes in [[0, 2, 3, 4, 1], [0, 4, 1, 2, 3], [0, 3, 4, 1, 2]] {
        let expected = x
            .value()
            .clone()
            .permuted_axes(IxDyn(&axes))
            .as_standard_layout()
            .into_owned();
        assert_eq!(*x.permute(&axes).value(), expected);
    }
    let small = param(&[2, 3, 2, 4]);
    check(&[small.clone()], || {
        weighted_sum(&small.permute(&[0, 3, 1, 2]))
    });
}

#[test]
#[should_panic(expected = "is not an order")]
fn permute_checks_the_axes() {
    param(&[2, 3, 4]).permute(&[0, 0, 1]);
}

#[test]
fn transpose_swaps_the_last_two_axes() {
    let x = param(&[2, 3, 4]);
    let t = x.t();
    assert_eq!(t.shape(), [2, 4, 3]);
    assert_eq!(t.value()[[1, 3, 2]], x.value()[[1, 2, 3]]);
    check(&[x.clone()], || weighted_sum(&x.t()));
}

#[test]
fn batched_matmul_matches_one_product_per_batch_entry() {
    let a = param(&[2, 3, 4]);
    let b = param(&[2, 4, 5]);
    let y = a.matmul(&b);
    assert_eq!(y.shape(), [2, 3, 5]);
    for i in 0..2 {
        let ai = a.value().index_axis(ndarray::Axis(0), i).to_owned();
        let bi = b.value().index_axis(ndarray::Axis(0), i).to_owned();
        let expected = ai.matrix().dot(&bi.matrix());
        let actual = y.value().index_axis(ndarray::Axis(0), i).to_owned();
        assert_close(&actual, &expected, TINY);
    }
    check(&[a.clone(), b.clone()], || weighted_sum(&a.matmul(&b)));
}

#[test]
fn batched_matmul_broadcasts_batch_axes() {
    // Four axes, with batch axes of length 1 broadcast on each side.
    let a = param(&[2, 1, 3, 4]);
    let b = param(&[1, 3, 4, 2]);
    assert_eq!(a.matmul(&b).shape(), [2, 3, 3, 2]);
    check(&[a.clone(), b.clone()], || weighted_sum(&a.matmul(&b)));

    // One matrix on the left, shared by the whole batch on the right.
    let m = param(&[3, 4]);
    let batch = param(&[5, 4, 2]);
    assert_eq!(m.matmul(&batch).shape(), [5, 3, 2]);
    check(&[m.clone(), batch.clone()], || {
        weighted_sum(&m.matmul(&batch))
    });
}

#[test]
fn matmul_of_nd_with_a_matrix_applies_it_to_every_row() {
    let x = param(&[2, 3, 4]);
    let w = param(&[4, 5]);
    let y = x.matmul(&w);
    assert_eq!(y.shape(), [2, 3, 5]);
    let flat = x.reshape(&[6, 4]).matmul(&w).reshape(&[2, 3, 5]);
    assert_close(&*y.value(), &*flat.value(), TINY);
    check(&[x.clone(), w.clone()], || weighted_sum(&x.matmul(&w)));
}

#[test]
#[should_panic(expected = "do not chain")]
fn batched_matmul_checks_inner_lengths() {
    param(&[2, 3, 4]).matmul(&param(&[2, 3, 4]));
}

#[test]
fn axis_reductions() {
    let x = param(&[2, 3, 4]);
    for axis in 0..3 {
        let s = x.sum_axis(axis);
        let mut expected = x.shape();
        expected[axis] = 1;
        assert_eq!(s.shape(), expected);
        check(&[x.clone()], || weighted_sum(&x.sum_axis(axis)));
        check(&[x.clone()], || weighted_sum(&x.mean_axis(axis)));
    }
    let total: Float = x.value().sum();
    assert!((x.sum_axis(1).sum_axis(0).sum().item() - total).abs() < TINY);
    assert!((x.mean().item() - total / 24.0).abs() < TINY);
    // sum_axis and mean_axis on the last axis keep it with length 1.
    assert_eq!(x.sum_axis(2).shape(), [2, 3, 1]);
    check(&[x.clone()], || weighted_sum(&x.mean_axis(2)));
}

#[test]
fn softmax_and_log_softmax_along_the_last_axis() {
    let x = param(&[2, 3, 4]);
    let s = x.softmax();
    for sum in s.value().sum_axis(ndarray::Axis(2)).iter() {
        assert!((sum - 1.0).abs() < TINY);
    }
    // The same as the matrix version on the merged rows.
    let flat = x.reshape(&[6, 4]).softmax().reshape(&[2, 3, 4]);
    assert_close(&*s.value(), &*flat.value(), TINY);
    check(&[x.clone()], || weighted_sum(&x.softmax()));
    check(&[x.clone()], || weighted_sum(&x.log_softmax()));
}

#[test]
fn narrow_and_concat_along_any_axis() {
    let x = param(&[2, 5, 3]);
    let middle = x.narrow(1, 1..4);
    assert_eq!(middle.shape(), [2, 3, 3]);
    check(&[x.clone()], || weighted_sum(&x.narrow(1, 1..4)));
    check(&[x.clone()], || weighted_sum(&x.narrow(2, 0..1)));

    let parts = [x.narrow(1, 0..2), x.narrow(1, 2..5)];
    let joined = Tensor::concat(&parts, 1);
    assert_eq!(*joined.value(), *x.value());
    let (a, b) = (param(&[2, 2, 3]), param(&[2, 2, 1]));
    check(&[a.clone(), b.clone()], || {
        weighted_sum(&Tensor::concat(&[a.clone(), b.clone()], 2))
    });
}

#[test]
#[should_panic(expected = "out of bounds")]
fn narrow_checks_the_range() {
    param(&[2, 3]).narrow(1, 2..4);
}

#[test]
fn gather_rows_of_a_3d_table() {
    let table = param(&[4, 2, 3]);
    let picked = table.gather_rows(&[3, 0, 3]);
    assert_eq!(picked.shape(), [3, 2, 3]);
    check(&[table.clone()], || {
        weighted_sum(&table.gather_rows(&[3, 0, 3]))
    });
}

#[test]
fn dense_and_layer_norm_on_batch_time_features() {
    let x = param(&[2, 3, 4]);
    let (w, b) = (param(&[4, 5]), param(&[1, 5]));
    let y = x.linear(&w, &b);
    assert_eq!(y.shape(), [2, 3, 5]);
    let flat = x.reshape(&[6, 4]).linear(&w, &b).reshape(&[2, 3, 5]);
    assert_close(&*y.value(), &*flat.value(), TINY);
    check(&[x.clone(), w.clone(), b.clone()], || {
        weighted_sum(&x.linear(&w, &b))
    });

    let norm = LayerNorm::new(4);
    let params = [x.clone(), norm.gamma.clone(), norm.beta.clone()];
    *norm.gamma.value_mut() = random_nd(&[1, 4]).mapv(|v| v + 1.5);
    let y = norm.forward(&x);
    let flat = norm.forward(&x.reshape(&[6, 4])).reshape(&[2, 3, 4]);
    assert_close(&*y.value(), &*flat.value(), TINY);
    check(&params, || weighted_sum(&norm.forward(&x)));
}

#[test]
fn cross_entropy_over_batch_and_time() {
    let logits = param(&[2, 3, 5]);
    let targets = [0, 4, 2, 1, 1, 3];
    let loss = logits.cross_entropy(&targets).item();
    let flat = logits.reshape(&[6, 5]).cross_entropy(&targets).item();
    assert!((loss - flat).abs() < TINY);
    check(&[logits.clone()], || logits.cross_entropy(&targets));
}

/// Multi-head attention written with 4-D tensors, the way it is usually
/// written (PyTorch style), gives the same result as the fused operation
/// over packed rows.
#[test]
fn four_d_attention_matches_the_fused_version() {
    let (batch, time, dim, heads) = (2, 5, 8, 2);
    let head_dim = dim / heads;
    let attention = MultiHeadAttention::new(dim, heads);
    let x = param(&[batch * time, dim]);
    let lengths = vec![time; batch];
    let fused = attention.forward(&x, &lengths, true);

    let split = |t: Tensor| {
        // (batch * time, dim) -> (batch, heads, time, head_dim)
        t.reshape(&[batch, time, heads, head_dim])
            .permute(&[0, 2, 1, 3])
    };
    let four_d = || {
        let q = split(attention.query.forward(&x));
        let k = split(attention.key.forward(&x));
        let v = split(attention.value.forward(&x));
        let mask = nn::modules::attention_mask(time, true);
        let scores = q
            .matmul(&k.t())
            .scale(1.0 / (head_dim as Float).sqrt())
            .add(&Tensor::new(mask));
        let heads_out = scores.softmax().matmul(&v);
        let merged = heads_out
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch * time, dim]);
        attention.output.forward(&merged)
    };
    assert_close(&*fused.value(), &*four_d().value(), 1e2 * TINY);

    let mut params = vec![x.clone()];
    params.extend(attention.params());
    check(&params, || weighted_sum(&four_d()));
}

#[test]
fn nd_tensors_save_and_load() {
    let x = Tensor::param(random_nd(&[2, 3, 4]));
    let loaded: Tensor = common::round_trip(&x, "nd_tensor");
    assert_eq!(*loaded.value(), *x.value());
    assert!(loaded.requires_grad());
}

#[test]
fn backward_with_an_nd_seed() {
    let x = param(&[2, 2, 2]);
    let y = x.scale(3.0);
    y.backward_with(ArrayD::ones(IxDyn(&[2, 2, 2])));
    assert!(x.grad().unwrap().iter().all(|&g| (g - 3.0).abs() < TINY));
    // item() works on any single-entry tensor.
    let one = no_grad(|| param(&[1, 1, 1]).scale(2.0));
    let _ = one.item();
}
