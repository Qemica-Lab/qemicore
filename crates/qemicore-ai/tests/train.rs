//! Regenerating the committed weights from the engine.
//!
//! Each test trains one provider from scratch — engine runs included — and
//! requires the result to be the committed file byte for byte. With
//! `QEMICORE_AI_WRITE=1` it writes the file instead. The two that run the
//! engine are ignored: the overlap's takes about two seconds in a release
//! build and minutes in a debug one; the pair-density guess's converges
//! some five thousand small molecules and is for a release build only
//! (about five minutes). The planner's, which reads vendored residuals
//! only, is not ignored. The fast tests beside these refit every regressor
//! from the examples the committed file stores and require the same bits.
//! The generating commands are
//!
//! ```text
//! QEMICORE_AI_WRITE=1 cargo test --release -p qemicore-ai --test train overlap -- --ignored
//! QEMICORE_AI_WRITE=1 cargo test --release -p qemicore-ai --test train pair_density -- --ignored
//! ```

use qemicore_common::ctx::Ctx;

fn check(name: &str, text: &str) {
    let path = format!("{}/models/{name}.json", env!("CARGO_MANIFEST_DIR"));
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
#[ignore = "engine runs: minutes in a debug build"]
fn overlap_weights_regenerate_bitwise() {
    let ctx = Ctx::new();
    let model = qemicore_ai::overlap::train(&ctx).expect("train");
    let text = qemicore_ai::model::seal(&model, qemicore_ai::overlap::SCHEMA).expect("seal");
    check("overlap", &text);
}

#[test]
#[ignore = "engine runs: minutes in a release build"]
fn pair_density_weights_regenerate_bitwise() {
    let ctx = Ctx::new();
    let model = qemicore_ai::pair_density::train(&ctx).expect("train");
    let text = qemicore_ai::model::seal(&model, qemicore_ai::pair_density::SCHEMA).expect("seal");
    check("pair-density", &text);
}

/// A pair-density model small enough to train in any build — five
/// molecules of H, C and O in STO-3G at two scalings, a density and a spin
/// density fitted, one held-out comparison — sealed and hashed. The hash is
/// pinned: a debug build and a release build give the same bytes
/// (measured 2026-11-18 on aarch64 macOS), because a record stores its
/// density to a thousandth of an electron and its energy to a nanohartree
/// and the fit is one serial sequence of sums and one Cholesky per group.
/// The full regeneration above runs the same code on some five thousand
/// molecules and is practical in a release build only.
#[test]
fn a_small_pair_density_model_is_the_same_bytes_in_every_build() {
    use qemicore_ai::pair_density::{self, Class, Rule, Training};
    let ctx = Ctx::new();
    let mut records = Vec::new();
    for scale in [1.0, 1.1] {
        for (name, mol) in pair_density::molecules(scale).expect("molecules") {
            let family = name.split('@').next().unwrap_or_default();
            if ["H2O", "CH4", "OH[2]", "CH3[2]", "CH2[3]"].contains(&family) {
                records.push(
                    pair_density::record(&ctx, &name, "engine", &mol, "STO-3G").expect("record"),
                );
            }
        }
    }
    let rule = Rule {
        density: vec![Class::Neutral, Class::Open],
        spin: true,
    };
    let mut model = pair_density::assemble_with(
        &ctx,
        "small-local",
        rule,
        vec![Training {
            basis: "STO-3G".into(),
            records,
            ridge: (1.0, Vec::new()),
            spin_ridge: (0.01, Vec::new()),
            admissions: Vec::new(),
            skipped: Vec::new(),
        }],
        None,
    )
    .expect("assemble");
    // One comparison of each reference, as the benchmark makes them.
    let engine = qemicore_ints::MdEngine::new();
    for name in ["H2O", "OH[2]"] {
        let (id, mol) = pair_density::molecules(1.05)
            .expect("molecules")
            .into_iter()
            .find(|(n, _)| n.split('@').next() == Some(name))
            .expect("molecule");
        let comparison =
            pair_density::compare(&ctx, &model, &id, "geometry", &mol, "STO-3G", &engine)
                .expect("compare")
                .expect("measured");
        model.bases[0].benchmark.push(comparison);
    }
    model.bases[0].admissions =
        pair_density::admissions(&model.bases[0].benchmark, "learned:small-local");
    let hash = qemicore_ai::model::weights_hash(&model, pair_density::SCHEMA).expect("hash");
    assert_eq!(
        hash,
        "85ea5cb399570340a9a77c5bc15fdc80f8c9bc8d48eaaafa81e43ff2749cb071"
    );
}

/// Not ignored: the planner trains on vendored residuals, no engine runs.
#[test]
fn planner_weights_regenerate_bitwise() {
    let ctx = Ctx::new();
    let model = qemicore_ai::planner::train(&ctx).expect("train");
    let text = qemicore_ai::model::seal(&model, qemicore_ai::planner::SCHEMA).expect("seal");
    check("planner", &text);
}

/// How long the committed file takes to load and each basis to refit on
/// first use: printed, not asserted (`-- --ignored --nocapture`).
#[test]
#[ignore = "a timing, printed"]
fn pair_density_load_times() {
    use qemicore_ai::pair_density::{self, PairDensityGuess};
    let ctx = Ctx::new();
    let t = std::time::Instant::now();
    let provider = PairDensityGuess::committed(&ctx).expect("load");
    eprintln!(
        "load of {} bytes: {:.3} s",
        pair_density::COMMITTED.len(),
        t.elapsed().as_secs_f64()
    );
    let mut total = 0.0;
    for basis in &provider.model().bases {
        let t = std::time::Instant::now();
        provider.model().groups(&ctx, &basis.basis).expect("groups");
        let density = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        provider
            .model()
            .spin_groups(&ctx, &basis.basis)
            .expect("spin");
        let spin = t.elapsed().as_secs_f64();
        total += density + spin;
        eprintln!(
            "first use of {}: density {density:.3} s, spin density {spin:.3} s",
            basis.basis
        );
    }
    eprintln!("every basis, both: {total:.3} s");
}
