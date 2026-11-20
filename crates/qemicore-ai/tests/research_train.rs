//! Regenerating the research track's committed weights from the engine.
//!
//! The test trains the research model from scratch — every SCF and every
//! exponent optimisation included — and requires the result to be the
//! committed file byte for byte. With `QEMICORE_AI_WRITE=1` it writes the
//! file instead. It is ignored: minutes in a debug build. The fast tests in
//! `research_basis.rs` refit every regressor from the examples the
//! committed file stores and require the same bits.
//! The generating command is
//!
//! ```text
//! QEMICORE_AI_WRITE=1 cargo test --release --offline -p qemicore-ai --test research_train -- --ignored
//! ```

use qemicore_common::ctx::Ctx;

fn check(name: &str, text: &str) {
    let path = format!("{}/models/research/{name}.json", env!("CARGO_MANIFEST_DIR"));
    if std::env::var("QEMICORE_AI_WRITE").as_deref() == Ok("1") {
        std::fs::write(&path, text).expect("write weights");
        return;
    }
    let committed = std::fs::read_to_string(&path).expect("read weights");
    assert!(
        committed == text,
        "{name}: the weights trained now differ from the committed file"
    );
}

#[test]
#[ignore = "exponent optimisations and SCFs: minutes in a debug build"]
fn research_basis_weights_regenerate_bitwise() {
    let ctx = Ctx::new();
    let model = qemicore_ai::research::basis::train(&ctx).expect("train");
    let text =
        qemicore_ai::model::seal(&model, qemicore_ai::research::basis::SCHEMA).expect("seal");
    check("basis", &text);
}
