//! The calibrated pseudopotential term (`materials::pseudopotential`): the
//! vendored ACWF data and the measured table against their manifest hashes,
//! the term against the table read independently, and the refusals.

use std::path::{Path, PathBuf};

use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::materials::{
    eos::{self, BirchMurnaghan, EV_PER_HARTREE},
    pseudopotential::{self, DEFAULT_QUANTILE, MAX_ATOMS, Request},
};
use serde_json::Value;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/acwf")
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(name)).unwrap()).unwrap()
}

/// Reference equation of state per atom from a vendored ACWF entry.
fn reference(file: &str, system: &str) -> BirchMurnaghan {
    let entry = &json(file)["systems"][system];
    let atoms = entry["num_atoms_in_sim_cell"].as_f64().unwrap();
    let fit = &entry["BM_fit_data"];
    BirchMurnaghan::new(
        fit["min_volume"].as_f64().unwrap() / atoms,
        fit["bulk_modulus_ev_ang3"].as_f64().unwrap(),
        fit["bulk_deriv"].as_f64().unwrap(),
    )
    .unwrap()
}

#[test]
fn the_calibration_table_matches_its_manifest_and_every_vendored_file_its_hash() {
    let manifest = json("manifest.json");
    let files = manifest["files"].as_array().unwrap();
    assert!(
        files.len() >= 4,
        "licence, two reference subsets and the table"
    );
    for file in files {
        let name = file["file"].as_str().unwrap();
        let bytes = std::fs::read(data().join(name)).unwrap();
        assert_eq!(
            blake3::hash(&bytes).to_hex().as_str(),
            file["blake3"].as_str().unwrap(),
            "{name}"
        );
    }
    // The embedded table is the file on disk, and the library accepts it.
    let on_disk = std::fs::read_to_string(data().join(pseudopotential::TABLE_PATH)).unwrap();
    assert_eq!(pseudopotential::TABLE, on_disk);
    let calibration = pseudopotential::calibration().unwrap();
    assert_eq!(
        calibration.hash,
        blake3::hash(on_disk.as_bytes()).to_hex().as_str()
    );
    assert_eq!(calibration.entries.len(), 9);
    assert_eq!(
        calibration.elements().into_iter().collect::<Vec<_>>(),
        ["Al", "P", "S", "Si"]
    );
}

#[test]
fn the_term_is_the_order_statistic_of_the_table_read_independently() {
    let ctx = Ctx::new();
    let table = json(pseudopotential::TABLE_PATH);
    let mut deltas: Vec<f64> = table["systems"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            s["comparison"]["vs_all_electron"]["delta_mev_per_atom"]
                .as_f64()
                .unwrap()
        })
        .collect();
    deltas.sort_by(f64::total_cmp);
    // n = 9 and q = 0.9: rank ⌈10 · 0.9⌉ = 9, the largest.
    assert_eq!(deltas.len(), 9);
    let expected = deltas[8];
    let request = Request {
        elements: &["Si"],
        atoms: 8,
        quantile: DEFAULT_QUANTILE,
    };
    let out = pseudopotential::run(&ctx, &request).unwrap();
    assert_eq!((out.rank, out.sample), (9, 9));
    assert!((out.per_atom - expected).abs() < 1e-15);
    let hartree = expected * 8.0 / 1000.0 / EV_PER_HARTREE;
    assert!((out.term.minus - hartree).abs() < 1e-18);
    assert!((out.term.plus - hartree).abs() < 1e-18);
    assert_eq!(out.term.kind, TermKind::Pseudopotential);
    assert_eq!(out.term.basis, ConfidenceBasis::Heuristic);
    assert!(out.term.coverage.is_none());
    assert!(
        out.term
            .source
            .as_deref()
            .unwrap()
            .contains("not an absolute energy")
    );
    // q = 0.5: rank 5, the median of nine; any covered elements give it.
    let median = pseudopotential::run(
        &ctx,
        &Request {
            elements: &["Al", "P", "S"],
            atoms: 1,
            quantile: 0.5,
        },
    )
    .unwrap();
    assert_eq!(median.rank, 5);
    assert!((median.per_atom - deltas[4]).abs() < 1e-15);
}

#[test]
fn the_measured_table_is_consistent_with_its_own_points() {
    let table = json(pseudopotential::TABLE_PATH);
    for system in table["systems"].as_array().unwrap() {
        let name = system["system"].as_str().unwrap();
        let points: Vec<(f64, f64)> = system["points_a3_ev_per_atom"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();
        assert_eq!(points.len(), 7, "{name}");
        let fit = eos::fit(&points).unwrap();
        let comparison = &system["comparison"];
        for (file, key) in [
            ("unaries-ae-average.json", "vs_all_electron"),
            (
                "unaries-quantum-espresso-pseudodojo-0.4.json",
                "vs_quantum_espresso_pseudodojo_0_4",
            ),
        ] {
            // The table's measures were evaluated with the script's closed
            // form, which loses digits to cancellation (eos module docs);
            // the quadrature agrees with it to that loss.
            let r = reference(file, name);
            let recorded = &comparison[key];
            let delta = recorded["delta_mev_per_atom"].as_f64().unwrap();
            assert!(
                (eos::delta(&fit.eos, &r) - delta).abs() < 1e-5,
                "{name} {key}"
            );
            let epsilon = recorded["epsilon"].as_f64().unwrap();
            assert!(
                (eos::epsilon(&fit.eos, &r) - epsilon).abs() < 1e-5,
                "{name} {key}"
            );
        }
        // The fit is good: residuals far below the Δ it is compared at.
        assert!(fit.residual_rms < 1e-4, "{name}: {}", fit.residual_rms);
    }
}

/// Δ between the vendored ACWF Quantum ESPRESSO PseudoDojo-0.4 and
/// all-electron equations of state for silicon in the diamond structure: the
/// published error of the potential this engine uses, at Quantum ESPRESSO's
/// converged settings. PseudoDojo's own catalogue (`data/pseudo` manifest,
/// `delta_mev` of Si) reports 0.1 meV/atom against WIEN2k on Lejaeghere's
/// structure set; the ACWF reference and protocol differ, so only the scale
/// is held: below 1 meV/atom, and ε below ACWF's "excellent" threshold.
#[test]
fn the_acwf_reference_subset_reproduces_pseudodojos_own_scale() {
    let qe = reference(
        "unaries-quantum-espresso-pseudodojo-0.4.json",
        "Si-X/Diamond",
    );
    let ae = reference("unaries-ae-average.json", "Si-X/Diamond");
    let delta = eos::delta(&qe, &ae);
    assert!(delta > 0.0 && delta < 1.0, "{delta}");
    assert!(eos::epsilon(&qe, &ae) < eos::EPSILON_EXCELLENT);
    assert!(eos::nu(&qe, &ae) < eos::NU_EXCELLENT);
    let pseudo: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/pseudo/manifest.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let published: f64 = pseudo["elements"]["Si"]["provenance"]["validation"]["delta_mev"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(published < 1.0);
}

#[test]
fn elements_outside_the_calibration_and_malformed_requests_are_refused() {
    let ctx = Ctx::new();
    let ask = |elements: &[&str], atoms: usize, quantile: f64| {
        pseudopotential::run(
            &ctx,
            &Request {
                elements,
                atoms,
                quantile,
            },
        )
    };
    for elements in [&["O"][..], &["Si", "O"], &["Fe"], &["C"]] {
        let refused = ask(elements, 2, 0.9);
        assert!(
            matches!(refused, Err(QError::Unsupported { .. })),
            "{elements:?}: {refused:?}"
        );
    }
    let invalid = |r: qemicore_common::Result<pseudopotential::Estimate>| {
        assert!(matches!(r, Err(QError::InvalidInput { .. })), "{r:?}");
    };
    invalid(ask(&[], 2, 0.9));
    invalid(ask(&["Si"], 0, 0.9));
    invalid(ask(&["Si"], MAX_ATOMS + 1, 0.9));
    for q in [0.0, 1.0, -0.1, f64::NAN] {
        invalid(ask(&["Si"], 2, q));
    }
    // Rank ⌈10 · 0.95⌉ = 10 of nine systems: too few for the level.
    invalid(ask(&["Si"], 2, 0.95));
    ctx.cancel_token().cancel();
    assert!(matches!(
        ask(&["Si"], 2, 0.9),
        Err(QError::Cancelled { .. })
    ));
}
