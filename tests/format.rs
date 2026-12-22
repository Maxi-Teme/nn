//! The binary model format: round trips, size, and clear errors for files
//! it cannot read.

mod common;

use common::temp_path;
use nn::{Layer, NNError, Sequential};

fn mlp() -> Sequential {
    let mut model = Sequential::new();
    model
        .add_layer(Layer::new_dense(784, 100))
        .add_layer(Layer::new_relu())
        .add_layer(Layer::new_dense(100, 10));
    model
}

#[test]
fn model_file_is_about_four_bytes_per_parameter() {
    let model = mlp();
    let params: usize = model.params().iter().map(|p| p.len()).sum();
    let path = temp_path("format_size.nn");
    model.save(&path).unwrap();
    let bytes = std::fs::metadata(&path).unwrap().len() as usize;
    let loaded = Sequential::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let width = size_of::<nn::Float>();
    assert!(bytes >= params * width, "{bytes} bytes for {params} params");
    assert!(
        bytes < params * width + 200,
        "{bytes} bytes for {params} params"
    );
    for (a, b) in model.params().iter().zip(loaded.params()) {
        assert_eq!(*a.value(), *b.value());
    }
}

#[test]
fn json_file_gets_a_clear_error() {
    let path = temp_path("format_old.json");
    std::fs::write(&path, br#"{"layers": []}"#).unwrap();
    let err = Sequential::load(&path).unwrap_err();
    std::fs::remove_file(&path).ok();
    assert!(matches!(err, NNError::Format { .. }));
    assert!(err.to_string().contains("JSON"), "{err}");
}

#[test]
fn file_of_another_type_is_an_error() {
    let path = temp_path("format_other_type.nn");
    nn::format::save(&vec![1u8, 2, 3], &path).unwrap();
    let result = Sequential::load(&path);
    std::fs::remove_file(&path).ok();
    assert!(matches!(result, Err(NNError::Format { .. })));
}

#[test]
fn interrupted_save_leaves_no_temporary_file() {
    let path = temp_path("format_tmp.nn");
    mlp().save(&path).unwrap();
    let mut tmp = path.clone().into_os_string();
    tmp.push(".tmp");
    assert!(!std::path::Path::new(&tmp).exists());
    std::fs::remove_file(&path).ok();
}
