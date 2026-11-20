//! Shared report/budget contract; workflow integration has separate tests.

use qemicore_common::{
    ctx::Ctx,
    schema::{
        active_correction::{ActiveCorrectionInfo, ActiveCorrectionInput, METHOD, MODEL},
        error_term::{Budget, ConfidenceBasis, TermKind},
    },
};
use qemicore_corr::{
    active::{ActiveHamiltonian, ActiveSpace},
    casci::Sector,
    mrpt::{self, nevpt2},
};
use qemicore_resource::budget;
use qemicore_tensor::dense::Matrix;

fn report(input: ActiveCorrectionInput) -> ActiveCorrectionInfo {
    let full = ActiveHamiltonian {
        one_body: Matrix::from_col_major(2, 2, vec![-2.0, 0.2, 0.2, 2.0]).unwrap(),
        two_body: vec![0.0; 16],
        core_energy: 0.731,
    };
    let space = ActiveSpace {
        core: vec![0],
        active: vec![],
        electrons: 0,
    };
    let sector = Sector { alpha: 0, beta: 0 };
    let ctx = Ctx::new();
    // The general strongly contracted NEVPT2, as the workflow's diagnostic
    // calls it: on the dense frame, or on the frame rebuilt from factors.
    let run = |hamiltonian: &ActiveHamiltonian| {
        nevpt2::run(
            &ctx,
            &mrpt::Reference {
                hamiltonian,
                space: &space,
                sector,
            },
            &nevpt2::Settings::default(),
        )
        .unwrap()
    };
    let correction = match input {
        ActiveCorrectionInput::Dense => run(&full),
        ActiveCorrectionInput::OrbitalPairFactors { count: 0 } => run(
            &mrpt::hamiltonian_from_pair_factors(&ctx, &full.one_body, &[], full.core_energy)
                .unwrap(),
        ),
        ActiveCorrectionInput::OrbitalPairFactors { .. } => {
            panic!("test fixture uses a zero-interaction provider")
        }
    };
    ActiveCorrectionInfo {
        method: METHOD.into(),
        model: MODEL.into(),
        input,
        full_orbitals: 2,
        core: space.core.clone(),
        active: space.active.clone(),
        alpha_electrons: sector.alpha,
        beta_electrons: sector.beta,
        reference_energy_ha: correction.reference_energy,
        correction_energy_ha: correction.strongly_contracted.correction,
        total_energy_ha: correction.strongly_contracted.total,
        reference_residual_norm_ha: correction.reference_residual_norm,
        perturber_count: correction.perturbers,
        minimum_gap_ha: correction.strongly_contracted.smallest_denominator,
    }
}

#[test]
fn actual_native_reports_make_heuristics_without_calibrated_or_bound_claims() {
    for input in [
        ActiveCorrectionInput::Dense,
        ActiveCorrectionInput::OrbitalPairFactors { count: 0 },
    ] {
        let info = report(input);
        info.validate().unwrap();
        assert!(info.correction_energy_ha < 0.0);
        let term = budget::correlated_active_space(&info).unwrap();
        assert_eq!(term.kind, TermKind::ActiveSpace);
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert!(term.coverage.is_none());
        assert!(term.calibration.is_none());
        assert_eq!(
            term.minus.to_bits(),
            info.correction_energy_ha.abs().to_bits()
        );
        assert_eq!(term.plus.to_bits(), term.minus.to_bits());
        let source = term.source.as_deref().unwrap();
        assert!(source.contains("Actual selected-space (0, 0) fixed-orbital SC-NEVPT2"));
        assert!(source.contains("including reference-inactive excitations"));
        assert!(source.contains("not a truncation bound or calibrated coverage estimate"));
        assert!(!source.contains("canonical-window"));
        assert_eq!(
            source.contains("actual supplied orbital-pair factors"),
            matches!(input, ActiveCorrectionInput::OrbitalPairFactors { .. })
        );
        let mut composed = Budget::new();
        composed.push(budget::qpe_precision(1e-4));
        composed.push(term);
        assert_eq!(composed.basis(), Some(ConfidenceBasis::Heuristic));
        assert_eq!(
            composed
                .terms
                .iter()
                .filter(|t| t.kind == TermKind::ActiveSpace)
                .count(),
            1
        );
        assert!(
            composed
                .terms
                .iter()
                .any(|t| t.basis == ConfidenceBasis::Heuristic)
        );
    }
}

#[test]
fn report_round_trips_and_ignores_additive_result_fields() {
    let info = report(ActiveCorrectionInput::Dense);
    let bytes = serde_json::to_vec(&info).unwrap();
    let decoded: ActiveCorrectionInfo = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, info);
    decoded.validate().unwrap();
    let mut value = serde_json::to_value(&info).unwrap();
    value["future_metadata"] = serde_json::json!({"not_yet": "not part of this convention"});
    value["input"]["future_input_detail"] = serde_json::json!(true);
    let extended: ActiveCorrectionInfo = serde_json::from_value(value).unwrap();
    assert_eq!(extended, info);
    extended.validate().unwrap();
}

#[test]
fn zero_group_and_high_scalar_summaries_keep_explicit_energy_bookkeeping() {
    let mut info = report(ActiveCorrectionInput::Dense);
    info.reference_energy_ha = 1e100;
    info.total_energy_ha = info.reference_energy_ha + info.correction_energy_ha;
    info.validate().unwrap();
    info.correction_energy_ha = 0.0;
    info.total_energy_ha = info.reference_energy_ha;
    info.perturber_count = 0;
    info.minimum_gap_ha = None;
    info.validate().unwrap();
    assert_eq!(
        budget::correlated_active_space(&info)
            .unwrap()
            .magnitude()
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert!(
        serde_json::to_value(&info)
            .unwrap()
            .get("minimum_gap_ha")
            .is_none()
    );
    info.full_orbitals = 0;
    info.core.clear();
    info.validate().unwrap();
    assert_eq!(info.full_orbitals, 0);
}

#[test]
fn malformed_wire_summaries_never_create_an_active_space_term() {
    let good = serde_json::to_value(report(ActiveCorrectionInput::Dense)).unwrap();
    for (field, bad) in [
        ("method", serde_json::json!("obsolete")),
        ("model", serde_json::json!("certified error bound")),
        ("full_orbitals", serde_json::json!(33)),
        ("full_orbitals", serde_json::json!(0)),
        ("core", serde_json::json!([0, 0])),
        ("core", serde_json::json!([1, 0])),
        ("active", serde_json::json!([0])),
        ("active", serde_json::json!([2])),
        ("alpha_electrons", serde_json::json!(1)),
        ("beta_electrons", serde_json::json!(1)),
        ("correction_energy_ha", serde_json::json!(0.1)),
        ("total_energy_ha", serde_json::json!(0.0)),
        ("reference_residual_norm_ha", serde_json::json!(-1.0)),
        ("perturber_count", serde_json::json!(0)),
        ("perturber_count", serde_json::json!(9)),
        ("minimum_gap_ha", serde_json::json!(null)),
        ("minimum_gap_ha", serde_json::json!(0.0)),
        ("minimum_gap_ha", serde_json::json!(-1.0)),
    ] {
        let mut value = good.clone();
        value[field] = bad;
        let bad: ActiveCorrectionInfo = serde_json::from_value(value).unwrap();
        assert_eq!(
            budget::correlated_active_space(&bad).unwrap_err().code(),
            "INVALID_INPUT",
            "{field}"
        );
    }
    assert_eq!(qemicore_corr::dyall::MAX_ORBITALS, u64::BITS as usize / 2);
}

#[test]
fn nonfinite_fields_and_impossible_group_limits_are_refused() {
    let original = report(ActiveCorrectionInput::Dense);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..5 {
            let mut bad = original.clone();
            match field {
                0 => bad.reference_energy_ha = value,
                1 => bad.correction_energy_ha = value,
                2 => bad.total_energy_ha = value,
                3 => bad.reference_residual_norm_ha = value,
                _ => bad.minimum_gap_ha = Some(value),
            }
            assert_eq!(
                budget::correlated_active_space(&bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    for core in [vec![], vec![0, 1]] {
        let mut bad = original.clone();
        bad.core = core;
        assert!(bad.validate().is_err()); // Vacuum or full occupation cannot couple outside.
    }
    let mut bad = original;
    bad.core.clear();
    bad.active = vec![0, 1];
    bad.alpha_electrons = 1;
    bad.beta_electrons = 1;
    assert!(bad.validate().is_err()); // No nonactive slots exist for a group.
}

#[test]
fn legacy_canonical_mp2_term_remains_separate_and_unchanged() {
    let term = budget::active_space(-0.025, 2, 2);
    assert_eq!(term.minus.to_bits(), 0.025_f64.to_bits());
    assert_eq!(term.plus.to_bits(), term.minus.to_bits());
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(
        term.source
            .as_deref()
            .unwrap()
            .contains("Same-sized (2, 2) canonical-window outside-MP2 heuristic")
    );
    assert!(!term.source.as_deref().unwrap().contains("SC-NEVPT2"));
    let mut request = serde_json::json!({
        "mol": {"geom": "H 0 0 0\nH 0 0 0.74\n", "charge": 0, "mult": 1},
        "method": {"method": "HF", "basis": "STO-3G"},
        "task": {"prop": "resource", "active_space": {"electrons": 2, "orbitals": 2}}
    });
    let spec = qemicore_common::schema::job::JobSpec::from_json(&request.to_string()).unwrap();
    assert_eq!(spec.task.active_space.as_ref().unwrap().electrons, 2);
    request["task"]["active_space"]["diagnostic"] = serde_json::json!("nevpt2");
    let explicit = qemicore_common::schema::job::JobSpec::from_json(&request.to_string()).unwrap();
    assert_eq!(
        explicit.task.active_space.unwrap().diagnostic.as_deref(),
        Some("nevpt2")
    );
    // Workflow resolution/execution, rather than wire parsing, validates this option.
}
