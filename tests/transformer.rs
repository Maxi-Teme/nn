mod common;

use common::{TINY, random};
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;
use nn::autograd::{
    AsMatrix, GRADIENT_TOLERANCE, Tensor, check_gradients, no_grad,
};
use nn::language_model::{
    TransformerLm, TransformerLmConfig, sample_batch, windows_at,
};
use nn::modules::{LayerNorm, MultiHeadAttention, TransformerBlock};
use nn::text::{CharVocab, TokenFile, TokenWriter};
use nn::{Float, Optimizer};

/// Sum weighted by a fixed random matrix, so every output entry matters.
fn weighted_sum(t: &Tensor, weights: &Tensor) -> Tensor {
    t.mul(weights).sum()
}

#[test]
fn layer_norm_normalizes_rows() {
    let norm = LayerNorm::new(6);
    let x = Tensor::new(random(4, 6, -5.0, 20.0));
    let y = norm.forward(&x);
    for row in y.value().rows() {
        let mean = row.mean().unwrap();
        let var = row.mapv(|v| (v - mean).powi(2)).mean().unwrap();
        assert!(mean.abs() < TINY, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-3, "variance {var}");
    }
}

#[test]
fn layer_norm_gradients_match_numeric() {
    let norm = LayerNorm::new(5);
    norm.gamma.value_mut().assign(&random(1, 5, 0.5, 1.5));
    let x = Tensor::param(random(3, 5, -1.0, 1.0));
    let w = Tensor::new(random(3, 5, -1.0, 1.0));
    let mut params = norm.params();
    params.push(x.clone());
    let error =
        check_gradients(&params, || weighted_sum(&norm.forward(&x), &w));
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

#[test]
fn attention_gradients_match_numeric() {
    let attention = MultiHeadAttention::new(4, 2);
    // Two sequences of length 3.
    let x = Tensor::param(random(6, 4, -1.0, 1.0));
    let w = Tensor::new(random(6, 4, -1.0, 1.0));
    let mut params = attention.params();
    params.push(x.clone());
    let error = check_gradients(&params, || {
        weighted_sum(&attention.forward(&x, &[3, 3], true), &w)
    });
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

/// With a causal mask, output `t` must not depend on inputs after `t`, and
/// one sequence must not depend on another.
#[test]
fn causal_attention_does_not_look_ahead_or_across_sequences() {
    let attention = MultiHeadAttention::new(8, 2);
    let x = random(8, 8, -1.0, 1.0); // two sequences of 4
    let before =
        no_grad(|| attention.forward(&Tensor::new(x.clone()), &[4, 4], true));

    // Change the last position of the first sequence.
    let mut changed = x.clone();
    changed.row_mut(3).fill(9.0);
    let after =
        no_grad(|| attention.forward(&Tensor::new(changed), &[4, 4], true));

    let (before, after) = (before.value(), after.value());
    let (before, after) = (before.matrix(), after.matrix());
    for row in 0..8 {
        let same = before.row(row) == after.row(row);
        // Only row 3 itself may change.
        assert_eq!(same, row != 3, "row {row}");
    }
}

#[test]
// ReLU kinks and f32 rounding make finite differences over a whole
// network unreliable; this check needs f64.
#[cfg_attr(
    not(feature = "f64"),
    ignore = "needs f64: cargo test --features f64"
)]
fn transformer_block_gradients_match_numeric() {
    let block = TransformerBlock::new(4, 2);
    let x = Tensor::param(random(4, 4, -1.0, 1.0));
    let w = Tensor::new(random(4, 4, -1.0, 1.0));
    let mut params = block.params();
    params.push(x.clone());
    let error = check_gradients(&params, || {
        weighted_sum(&block.forward(&x, &[2, 2], true), &w)
    });
    assert!(
        error < GRADIENT_TOLERANCE,
        "relative gradient error {error}"
    );
}

#[test]
fn char_vocab_round_trips() {
    let vocab = CharVocab::new("hello, wörld");
    assert_eq!(vocab.vocab_size(), 10);
    assert_eq!(vocab.decode(&vocab.encode("wörld, hello")), "wörld, hello");
}

fn tiny_model(vocab_size: usize) -> TransformerLm {
    TransformerLm::new(TransformerLmConfig {
        vocab_size,
        context_len: 8,
        dim: 16,
        n_heads: 2,
        n_layers: 1,
    })
}

/// A model that can't learn to repeat a short cycle is broken.
#[test]
fn language_model_learns_a_repeating_sequence() {
    let tokens: Vec<usize> = (0..200).map(|i| i % 5).collect();
    let model = tiny_model(5);
    let params = model.params();
    let mut optimizer = Optimizer::adam(0.01);
    let mut rng = StdRng::seed_from_u64(7);

    let (x, y) = sample_batch(&tokens, 8, 8, &mut rng);
    let initial = model.loss(&x, &y).item();
    for _ in 0..100 {
        let (x, y) = sample_batch(&tokens, 8, 8, &mut rng);
        let loss = model.loss(&x, &y);
        for p in &params {
            p.zero_grad();
        }
        loss.backward();
        optimizer.step(&params);
    }
    let (x, y) = sample_batch(&tokens, 8, 8, &mut rng);
    let trained = model.loss(&x, &y).item();
    assert!(trained < 0.1 * initial, "loss {initial} -> {trained}");

    let generated = model.generate(&[0, 1], 10, 0.01, &mut rng);
    assert_eq!(generated, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]);
}

#[test]
fn sample_batch_targets_are_inputs_shifted_by_one() {
    let tokens: Vec<usize> = (0..50).collect();
    let mut rng = StdRng::seed_from_u64(1);
    let (x, y) = sample_batch(&tokens, 4, 6, &mut rng);
    for (input, target) in x.iter().zip(&y) {
        assert_eq!(input.len(), 6);
        assert_eq!(input[1..], target[..5]);
        assert_eq!(target[5], input[5] + 1);
    }
}

#[test]
fn language_model_save_load_keeps_predictions() {
    let model = tiny_model(7);
    let path = common::temp_path("language_model_save_load");
    model.save(&path).unwrap();
    let loaded = TransformerLm::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let input = vec![vec![1, 2, 3, 4]];
    let expected = no_grad(|| model.forward(&input)).value().clone();
    let actual = no_grad(|| loaded.forward(&input)).value().clone();
    assert_eq!(actual, expected);
}

// ---------------------------------------------------------------- fused ops

/// Values and parameter gradients of `fused` and `unfused` agree.
fn assert_same(params: &[Tensor], fused: Tensor, unfused: Tensor) {
    let tol = 1e3 * TINY;
    common::assert_close(&fused.value(), &unfused.value(), tol);
    let grads = |out: Tensor| -> Vec<ndarray::ArrayD<Float>> {
        for p in params {
            p.zero_grad();
        }
        out.sum().backward();
        params.iter().map(|p| p.grad().unwrap().clone()).collect()
    };
    let (a, b) = (grads(fused.mul(&fused)), grads(unfused.mul(&unfused)));
    for (a, b) in a.iter().zip(&b) {
        common::assert_close(a, b, tol);
    }
}

#[test]
fn fused_layer_norm_matches_composed() {
    let norm = LayerNorm::new(5);
    *norm.gamma.value_mut() = random(1, 5, 0.5, 1.5).into_dyn();
    *norm.beta.value_mut() = random(1, 5, -0.5, 0.5).into_dyn();
    let x = Tensor::param(random(4, 5, -3.0, 3.0));
    let mut params = norm.params();
    params.push(x.clone());
    assert_same(&params, norm.forward(&x), norm.forward_unfused(&x));
    let error = check_gradients(&params, || {
        norm.forward(&x).mul(&norm.forward(&x)).sum()
    });
    assert!(error < GRADIENT_TOLERANCE, "{error}");
}

#[test]
fn fused_attention_matches_composed() {
    for causal in [false, true] {
        let attention = MultiHeadAttention::new(6, 3);
        let x = Tensor::param(random(7, 6, -1.0, 1.0));
        let mut params = attention.params();
        params.push(x.clone());
        let lengths = [3, 1, 3];
        assert_same(
            &params,
            attention.forward(&x, &lengths, causal),
            attention.forward_unfused(&x, &lengths, causal),
        );
        let w = Tensor::new(random(7, 6, -1.0, 1.0));
        let error = check_gradients(&params, || {
            attention.forward(&x, &lengths, causal).mul(&w).sum()
        });
        assert!(error < GRADIENT_TOLERANCE, "causal {causal}: {error}");
    }
}

#[test]
fn fused_linear_matches_composed() {
    let w = Tensor::param(random(4, 3, -1.0, 1.0));
    let b = Tensor::param(random(1, 3, -1.0, 1.0));
    let x = Tensor::param(random(5, 4, -1.0, 1.0));
    let params = [w.clone(), b.clone(), x.clone()];
    assert_same(&params, x.linear(&w, &b), x.matmul(&w).add(&b));
    let error = check_gradients(&params, || x.linear(&w, &b).tanh().sum());
    assert!(error < GRADIENT_TOLERANCE, "{error}");
}

#[test]
fn windows_at_reads_token_files() {
    let dir =
        std::env::temp_dir().join(format!("nn-tokens-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tokens.bin");
    let mut writer = TokenWriter::create(&path).unwrap();
    writer.write(&[1, 2, 3]).unwrap();
    writer.write(&[60_000, 5]).unwrap();
    assert_eq!(writer.finish().unwrap(), 5);

    let file = TokenFile::open(&path).unwrap();
    assert_eq!(file.tokens(), [1, 2, 3, 60_000, 5]);
    let (x, y) = windows_at(file.tokens(), &[0, 2], 2);
    assert_eq!(x, [vec![1, 2], vec![3, 60_000]]);
    assert_eq!(y, [vec![2, 3], vec![60_000, 5]]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Resuming training needs Adam's running averages, not only the weights.
#[test]
fn adam_state_survives_saving() {
    let model = tiny_model(5);
    let params = model.params();
    let mut optimizer = Optimizer::adam(0.01);
    let tokens: Vec<usize> = (0..100).map(|i| i % 5).collect();
    let mut rng = StdRng::seed_from_u64(3);
    let step = |optimizer: &mut Optimizer, rng: &mut StdRng| {
        let (x, y) = sample_batch(&tokens, 4, 8, rng);
        for p in &params {
            p.zero_grad();
        }
        model.loss(&x, &y).backward();
        optimizer.step(&params);
    };
    step(&mut optimizer, &mut rng);
    let mut restored: Optimizer =
        serde_json::from_str(&serde_json::to_string(&optimizer).unwrap())
            .unwrap();
    let before: Vec<_> = params.iter().map(|p| p.value().clone()).collect();
    step(&mut optimizer, &mut rng.clone());
    let after_original: Vec<_> =
        params.iter().map(|p| p.value().clone()).collect();
    for (p, value) in params.iter().zip(&before) {
        *p.value_mut() = value.clone();
    }
    step(&mut restored, &mut rng);
    for (p, expected) in params.iter().zip(&after_original) {
        let diff = (&*p.value() - expected).mapv(Float::abs);
        assert!(diff.iter().all(|&d| d < 1e-6), "resumed step differs");
    }
}
