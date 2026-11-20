//! Direct native searches on independently projected retained matrices.
use super::{Ctx, JobSpec, Matrix, close};
use qemicore_common::{
    schema::{
        allocation::{SfAllocationCandidate, SfAllocationCounts},
        df_allocation::{DfAllocationCandidate, DfAllocationPreparation},
        result::{EncodingInfo, ResourceInfo},
        uniform_preparation::AllocationInfo,
    },
    units::Energy,
};
use qemicore_resource::encoding::{self, allocation as sf, df_allocation as df};
use serde_json::Value;

pub(super) fn selected(report: &ResourceInfo, name: &str) -> bool {
    match name {
        "single-factorization" => report
            .encodings
            .iter()
            .find(|r| r.encoding == name)
            .and_then(|r| r.allocation.as_ref())
            .is_some_and(|a| a.selected.is_some()),
        "double-factorization" => report
            .df_allocation
            .as_ref()
            .is_some_and(|a| a.selected.is_some()),
        _ => false,
    }
}

pub(super) fn verify(
    ctx: &Ctx,
    spec: &JobSpec,
    report: &ResourceInfo,
    one: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    constants: (f64, f64),
) {
    let controls = spec.task.encoding.as_ref().unwrap();
    if let Some(request) = controls.sf_allocation {
        let row = report
            .encodings
            .iter()
            .find(|r| r.encoding == "single-factorization")
            .unwrap();
        let info = row.allocation.as_ref().unwrap();
        assert_eq!(info.fixed_bound.to_bits(), 0.0_f64.to_bits()); // unknown source error is not a bounded inherited term
        let (selected, candidates) = sf_search(ctx, request, one, corrected, vectors);
        assert_eq!(info.selected, selected);
        json_close(
            &serde_json::to_value(&info.candidates).unwrap(),
            &serde_json::to_value(&candidates).unwrap(),
        );
        if let Some(i) = selected {
            let candidate = &candidates[i];
            selected_row(
                row,
                candidate.lambda,
                candidate.rank,
                candidate.coefficient_bits,
                candidate.counts.unwrap(),
            );
            offset(
                ctx,
                row,
                corrected,
                &vectors[..candidate.rank],
                0.0,
                constants,
            );
        }
    }
    if let Some(request) = &controls.df_allocation {
        let info = report.df_allocation.as_ref().unwrap();
        assert_eq!(info.fixed_bound.to_bits(), 0.0_f64.to_bits());
        let (selected, candidates) = df_search(
            ctx,
            request,
            controls.rotation_bits.unwrap(),
            one,
            corrected,
            vectors,
        );
        assert_eq!(info.selected, selected);
        json_close(
            &serde_json::to_value(&info.candidates).unwrap(),
            &serde_json::to_value(&candidates).unwrap(),
        );
        if let Some(i) = selected {
            let candidate = &candidates[i];
            let row = report
                .encodings
                .iter()
                .find(|r| r.encoding == "double-factorization")
                .unwrap();
            selected_row(
                row,
                candidate.lambda.unwrap(),
                candidate.rank,
                candidate.coefficient_bits,
                candidate.counts.unwrap(),
            );
            assert_eq!(
                row.rotation_bits,
                candidate.rotation_bits.or(controls.rotation_bits)
            );
            offset(ctx, row, corrected, vectors, candidate.threshold, constants);
        }
    }
}

fn sf_search(
    ctx: &Ctx,
    request: qemicore_common::schema::job::SfAllocationSpec,
    one: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> (Option<usize>, Vec<SfAllocationCandidate>) {
    let settings = sf::Settings {
        target: request.algorithm_target_ha,
        fixed_bound: Energy::hartree(0.0),
        min_rank: request.min_rank.unwrap(),
        max_rank: request.max_rank.unwrap_or(vectors.len()).min(vectors.len()),
        min_bits: request.min_bits.unwrap(),
        max_bits: request.max_bits.unwrap(),
    };
    if let Some(w) = request.uniform_preparation {
        let settings = sf::uniform::Settings {
            allocation: settings,
            min_root_bits: w.min_root_bits,
            max_root_bits: w.max_root_bits,
            min_conditional_bits: w.min_conditional_bits,
            max_conditional_bits: w.max_conditional_bits,
        };
        let search = sf::uniform::select(ctx, one, corrected, vectors, settings).unwrap();
        (
            search.selected,
            search
                .candidates
                .iter()
                .map(|c| {
                    sf_candidate(
                        c.allocation,
                        Some(AllocationInfo {
                            root_bits: c.angles.root,
                            conditional_bits: c.angles.conditional,
                            bound: c.uniform_bound.as_hartree(),
                        }),
                    )
                })
                .collect(),
        )
    } else {
        let search = sf::select(ctx, one, corrected, vectors, settings).unwrap();
        (
            search.selected,
            search
                .candidates
                .iter()
                .map(|&c| sf_candidate(c, None))
                .collect(),
        )
    }
}

fn sf_candidate(
    c: sf::Candidate,
    uniform_preparation: Option<AllocationInfo>,
) -> SfAllocationCandidate {
    let (outcome, cost) = match c.outcome {
        sf::Outcome::AllowanceExhausted => ("allowance_exhausted", None),
        sf::Outcome::CostUnavailable => ("cost_unavailable", None),
        sf::Outcome::Feasible(c) => ("feasible", Some(counts(c))),
    };
    SfAllocationCandidate {
        rank: c.rank,
        coefficient_bits: c.coefficient_bits,
        lambda: c.lambda.as_hartree(),
        discarded_bound: c.discarded_bound.as_hartree(),
        one_body_bound: c.one_body_bound.as_hartree(),
        coefficient_bound: c.coefficient_bound.as_hartree(),
        non_qpe_bound: c.non_qpe_bound.as_hartree(),
        qpe_precision: c.qpe_precision.map(Energy::as_hartree),
        outcome: outcome.into(),
        counts: cost,
        uniform_preparation,
    }
}

fn df_search(
    ctx: &Ctx,
    request: &qemicore_common::schema::job::DfAllocationSpec,
    bits: u32,
    one: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> (Option<usize>, Vec<DfAllocationCandidate>) {
    let rotations = df::rotations::Settings {
        target: request.algorithm_target_ha,
        fixed_bound: Energy::hartree(0.0),
        thresholds: request.thresholds_ha.clone(),
        min_bits: request.min_bits.unwrap(),
        max_bits: request.max_bits.unwrap(),
        min_rotation_bits: request.min_rotation_bits.unwrap_or(3),
        max_rotation_bits: request.max_rotation_bits.unwrap_or(64),
    };
    if let Some(w) = request.uniform_preparation {
        let settings = df::uniform::Settings {
            allocation: rotations,
            min_root_bits: w.min_root_bits,
            max_root_bits: w.max_root_bits,
            min_conditional_bits: w.min_conditional_bits,
            max_conditional_bits: w.max_conditional_bits,
        };
        let search = df::uniform::select(ctx, one, corrected, vectors, &settings).unwrap();
        (
            search.selected,
            search
                .candidates
                .iter()
                .map(|c| {
                    df_candidate(
                        c.allocation.allocation,
                        Some((c.allocation.rotation_bits, c.allocation.rotation_bound)),
                        Some(DfAllocationPreparation {
                            root_bits: c.angles.root,
                            conditional_bits: c.angles.conditional,
                            bound: c.uniform_bound.map(Energy::as_hartree),
                        }),
                    )
                })
                .collect(),
        )
    } else if request.min_rotation_bits.is_some() || request.max_rotation_bits.is_some() {
        let search = df::rotations::select(ctx, one, corrected, vectors, &rotations).unwrap();
        (
            search.selected,
            search
                .candidates
                .iter()
                .map(|c| {
                    df_candidate(
                        c.allocation,
                        Some((c.rotation_bits, c.rotation_bound)),
                        None,
                    )
                })
                .collect(),
        )
    } else {
        let settings = df::Settings {
            target: rotations.target,
            fixed_bound: rotations.fixed_bound,
            thresholds: rotations.thresholds,
            min_bits: rotations.min_bits,
            max_bits: rotations.max_bits,
            rotation_bits: bits,
        };
        let search = df::select(ctx, one, corrected, vectors, &settings).unwrap();
        (
            search.selected,
            search
                .candidates
                .iter()
                .map(|&c| df_candidate(c, None, None))
                .collect(),
        )
    }
}

fn df_candidate(
    c: df::Candidate,
    rotation: Option<(u32, Option<Energy>)>,
    uniform_preparation: Option<DfAllocationPreparation>,
) -> DfAllocationCandidate {
    let (outcome, cost) = match c.outcome {
        df::Outcome::NoRetainedFactors => ("no_retained_factors", None),
        df::Outcome::AllowanceExhausted => ("allowance_exhausted", None),
        df::Outcome::CostUnavailable => ("cost_unavailable", None),
        df::Outcome::Feasible(c) => ("feasible", Some(counts(c))),
    };
    DfAllocationCandidate {
        threshold_index: c.threshold_index,
        threshold: c.threshold.as_hartree(),
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        coefficient_bits: c.coefficient_bits,
        rotation_bits: rotation.map(|r| r.0),
        rotation_bound: rotation.and_then(|r| r.1).map(Energy::as_hartree),
        uniform_preparation,
        lambda: c.lambda.map(Energy::as_hartree),
        second_factorization_bound: c.second_factorization_bound.as_hartree(),
        one_body_bound: c.one_body_bound.as_hartree(),
        coefficient_bound: c.coefficient_bound.map(Energy::as_hartree),
        non_qpe_bound: c.non_qpe_bound.map(Energy::as_hartree),
        qpe_precision: c.qpe_precision.map(Energy::as_hartree),
        outcome: outcome.into(),
        counts: cost,
    }
}

fn counts(c: sf::Counts) -> SfAllocationCounts {
    SfAllocationCounts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.preparation_rotation_bits,
    }
}

fn selected_row(
    row: &EncodingInfo,
    lambda: f64,
    rank: usize,
    bits: u32,
    counts: SfAllocationCounts,
) {
    close(row.lambda, lambda, 1e-10);
    assert_eq!(row.rank, rank);
    assert_eq!(row.coefficient_bits, Some(bits));
    assert_eq!(row.toffolis, counts.toffolis);
    assert_eq!(row.logical_qubits, counts.logical_qubits);
}

fn offset(
    ctx: &Ctx,
    row: &EncodingInfo,
    corrected: &Matrix<f64>,
    source: &[Matrix<f64>],
    threshold: f64,
    constants: (f64, f64),
) {
    let vectors = if row.encoding == "double-factorization" {
        let retained = encoding::DoubleFactorized::from_vectors(ctx, source, threshold).unwrap();
        (0..source.len())
            .map(|i| retained.reconstruct_factor(ctx, i).unwrap())
            .collect::<Vec<_>>()
    } else {
        source.to_vec()
    };
    let trace: f64 = (0..corrected.rows()).map(|i| corrected.get(i, i)).sum();
    let mut center = 0.0;
    let mut amplification = 0.0;
    for w in &vectors {
        center -= 0.5 * (0..w.rows()).map(|i| w.get(i, i)).sum::<f64>().powi(2);
        let norm = if row.encoding == "single-factorization" {
            w.as_slice().iter().map(|v| v.abs()).sum::<f64>()
        } else {
            qemicore_tensor::linalg::eigh(ctx, w)
                .unwrap()
                .0
                .iter()
                .map(|v| v.abs())
                .sum::<f64>()
        };
        amplification += 0.25 * norm * norm;
    }
    let offset = row.energy_offset.as_ref().unwrap();
    close(offset.one_body_trace, trace, 1e-10);
    close(offset.factor_centering, center, 1e-10);
    close(offset.amplification, amplification, 1e-10);
    close(offset.nuclear_repulsion, constants.0, 1e-10);
    close(offset.core_energy, constants.1, 1e-10);
    close(
        offset.total,
        trace + center + amplification + constants.0 + constants.1,
        1e-10,
    );
}

fn json_close(actual: &Value, expected: &Value) {
    json_close_at(actual, expected, "candidate_history");
}

fn json_close_at(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() < 1e-10, "{path}: {a} != {b}");
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                json_close_at(a, b, &format!("{path}/{i}"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (k, a) in a {
                json_close_at(a, &b[k], &format!("{path}/{k}"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}
