use super::*;
use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_tensor::dense::Matrix;
use serde_json::json;

fn record(target: f64) -> InteractionInfo {
    let ctx = Ctx::new();
    let source = Matrix::from_col_major(2, 2, vec![0.8, 0.2, 0.2, -0.1]).unwrap();
    let request = super::super::config::provider(
        &serde_json::from_value(json!({
            "kind":"thc", "cholesky_threshold":1e-12, "rank":2,
            "replacement_target_ha":target, "max_iterations":0
        }))
        .unwrap(),
    )
    .unwrap();
    let controls = thc::rank::Controls {
        min_rank: 2,
        max_rank: 2,
        replacement_target: Energy::hartree(target),
        fit: super::super::config::fit_settings(&request).unwrap(),
    };
    selection::with_provider(
        &ctx,
        &Matrix::identity(2),
        &[source],
        controls,
        1e-10,
        |selected| {
            Ok(InteractionInfo {
                family: None,
                convention: super::super::CONVENTION.into(),
                request,
                basis_hash: "0".repeat(64),
                retained_hash: "1".repeat(64),
                source_rank: 1,
                source_residual_trace: 0.,
                spectral_eigenvectors: None,
                thc: Some(fit(&selected.search.fit)),
                selection: Some(build(&selected, controls, 1e-10)),
                resource: None,
                properties: None,
                limitations: super::super::OMISSION.into(),
            })
        },
    )
    .unwrap()
}

#[test]
fn selection_metadata_refuses_incoherent_or_unbounded_cached_records() {
    let source = record(1e-12);
    assert!(bounded(&source));
    assert!(!source.selection.as_ref().unwrap().rank_search.met);
    for (pointer, replacement) in [
        ("/selection/orbitals", json!(0)),
        ("/selection/rank_search/max_rank", json!(3)),
        ("/selection/rank_search/selected_rank", json!(3)),
        ("/selection/rank_search/candidates", json!([])),
        (
            "/selection/rank_search/candidates/0/accepted_steps",
            json!(10001),
        ),
        ("/selection/rank_search/candidates/0/stop", json!("unknown")),
        ("/selection/rank_search/met", json!(true)),
        ("/selection/metric_residual", json!(1.)),
        ("/selection/identity_tolerance", json!(1.)),
        ("/selection/orthogonalizer_hash", json!("bad")),
        ("/selection/fit_frame", json!("raw_ao")),
        ("/selection/replacement_bound_ha", json!(-1.)),
        ("/thc/loss_history", json!([])),
        ("/selection", serde_json::Value::Null),
    ] {
        let mut wire = serde_json::to_value(&source).unwrap();
        *wire.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            !bounded(&serde_json::from_value(wire).unwrap()),
            "accepted {pointer}"
        );
    }
    let mut oversized = source.clone();
    oversized.thc.as_mut().unwrap().loss_history = vec![0.; 10_002];
    assert!(!bounded(&oversized));
    let mut legacy = source;
    if let InteractionSpec::Thc {
        replacement_target_ha,
        ..
    } = &mut legacy.request
    {
        *replacement_target_ha = None;
    }
    assert!(!bounded(&legacy));
    legacy.selection = None;
    assert!(bounded(&legacy));
}

#[test]
fn unmet_warning_cannot_be_omitted_duplicated_or_relabelled_as_success() {
    let source = record(1e-12);
    let mut warnings = Vec::new();
    assert!(!warnings_current(&source, &warnings));
    warn_unmet(&source, &mut warnings);
    assert!(warnings_current(&source, &warnings));
    warnings.push(warnings[0].clone());
    warnings[1].stage = "another-stage".into();
    assert!(!warnings_current(&source, &warnings));
    warnings.pop();
    warnings[0].stage = "another-stage".into();
    assert!(!warnings_current(&source, &warnings));
    warnings[0].stage = STAGE.into();
    warnings[0].message = "target met".into();
    assert!(!warnings_current(&source, &warnings));
    let met = record(100.);
    assert!(bounded(&met));
    assert!(met.selection.as_ref().unwrap().rank_search.met);
    assert!(warnings_current(&met, &[]));
    assert!(!warnings_current(&met, &warnings));
    warnings.clear();
    warn_unmet(&met, &mut warnings);
    assert!(warnings.is_empty());
}
