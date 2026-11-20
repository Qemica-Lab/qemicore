//! Numerical-frequency interpretation and retained provenance view.
//! Original Apache-2.0 reporting code; no additional scientific calculation.
use crate::schema::result::FrequencyBlock;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, freq: &FrequencyBlock) {
    let _ = writeln!(out, "`{}` imaginary non-rigid modes.\n", freq.imaginary);
    out.push_str("Mode signs alone do not establish stationarity, a minimum or a transition state. Interpret harmonic modes only at a stationary geometry with resolved nonzero curvatures; empty or zero-mode spectra do not certify minimum character. Inspect the primary gradient and warnings.\n\n");
    out.push_str("Hessian asymmetry, translation residuals and rigid-mode magnitudes are consistency diagnostics, not total numerical-error bounds or physical-accuracy certificates. Symmetric truncation or electronic errors can evade these checks.\n\n");
    let Some(journal) = &freq.retained else {
        return;
    };
    out.push_str("### Retained-interaction Hessian\n\n");
    let _ = writeln!(
        out,
        "Complete-energy central differences: inner gradient step `{:.6e}` bohr; outer Hessian step `{:.6e}` bohr. Largest actual primary gradient component `{:.6e}` Eh/bohr. Ordered outer evaluations `{}`.\n",
        journal.gradient_step_bohr,
        journal.hessian_step_bohr,
        journal.max_gradient_hartree_per_bohr,
        journal.evaluations.len()
    );
    let _ = writeln!(
        out,
        "Original request `{}`; native Hessian binding `{}`; result binding `{}`. Exact geometry, ordered evaluations and the full matrix are retained in `freq.retained` in the embedded JSON. Actual masses and modes are in `freq.normal_modes`; thermal corrections and any named-isotope attribution are in `thermo`.\n",
        journal.primary_request_hash, journal.native_hash, journal.report_hash
    );
    out.push_str("Providers are rebuilt independently at each displacement; ranks, roots, pivots and local fits may change. These hashes are generated bindings, not authentication of imported cache data; cache reuse requires complete native replay. No branch-continuity or physical-accuracy certificate is implied.\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{interaction_frequency::Journal, interaction_nuclear::Geometry};

    fn block(waves: &[f64], imaginary: usize) -> FrequencyBlock {
        serde_json::from_value(serde_json::json!({
            "wavenumbers": waves, "imaginary": imaginary, "zero_point_energy": 0.0,
            "step": 0.005, "asymmetry": 0.0, "translational_residual": 0.0, "rigid": []
        }))
        .unwrap()
    }

    #[test]
    fn signs_empty_and_zero_spectra_never_certify_stationarity_or_minimum_character() {
        for (waves, count) in [
            (vec![], 0),
            (vec![0.0], 0),
            (vec![100.0], 0),
            (vec![-100.0], 1),
            (vec![-200.0, -100.0], 2),
        ] {
            let mut text = String::new();
            super::super::render_frequencies(&mut text, &block(&waves, count));
            assert!(text.contains(&format!("`{count}` imaginary non-rigid modes")));
            assert!(text.contains("Mode signs alone do not establish stationarity"));
            assert!(text.contains("empty or zero-mode spectra do not certify"));
            assert!(text.contains("not total numerical-error bounds"));
            for claim in [
                "A **minimum**",
                "A **transition state**",
                "A **saddle point",
            ] {
                assert!(!text.contains(claim));
            }
        }
    }

    #[test]
    fn legacy_results_do_not_invent_retained_steps_or_provenance() {
        let f = block(&[100.0], 0);
        let before = serde_json::to_value(&f).unwrap();
        let mut text = String::new();
        super::super::render_frequencies(&mut text, &f);
        assert!(!text.contains("Retained-interaction Hessian"));
        assert!(!text.contains("inner gradient step"));
        assert!(!text.contains("native Hessian binding"));
        assert_eq!(serde_json::to_value(&f).unwrap(), before);
    }

    #[test]
    fn retained_steps_force_and_bindings_are_views_not_certificates() {
        let mut f = block(&[100.0], 0);
        f.retained = Some(Box::new(Journal {
            convention: "retained-complete-energy-frequency-wire/1".into(),
            primary_request_hash: "original-request".into(),
            geometry: Geometry {
                atomic_numbers: vec![2],
                positions_bohr: vec![[0.0; 3]],
                charge: 0,
                multiplicity: 1,
            },
            gradient_step_bohr: 0.001,
            hessian_step_bohr: 0.005,
            request_hash: "geometry-request".into(),
            evaluations: Vec::new(),
            hessian_hartree_per_bohr2: vec![vec![0.0; 3]; 3],
            native_hash: "native-hessian".into(),
            max_gradient_hartree_per_bohr: 0.125,
            primary_payload_hash: "primary-payload".into(),
            artifacts_hash: "artifacts".into(),
            report_hash: "result-binding".into(),
            limitations: "fixture; no scientific authenticity asserted".into(),
        }));
        let before = serde_json::to_value(&f).unwrap();
        let mut text = String::new();
        super::super::render_frequencies(&mut text, &f);
        for expected in [
            "### Retained-interaction Hessian",
            "inner gradient step `1.000000e-3`",
            "outer Hessian step `5.000000e-3`",
            "primary gradient component `1.250000e-1`",
            "`original-request`",
            "`native-hessian`",
            "`result-binding`",
            "not authentication of imported cache data",
            "cache reuse requires complete native replay",
        ] {
            assert!(text.contains(expected), "missing {expected}: {text}");
        }
        assert_eq!(serde_json::to_value(&f).unwrap(), before);
    }
}
