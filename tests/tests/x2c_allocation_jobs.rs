//! X2C original-source SF/DF/THC families, their joint decision and factory
//! scenarios, against native recomputation that never enters the workflow.
#[path = "x2c_allocation_jobs/reference.rs"]
mod reference;
#[path = "x2c_allocation_jobs/safety.rs"]
mod safety;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        joint_allocation::Representation,
        result::{CalcResult, EncodingInfo, Status},
        thc_allocation::{Outcome, Report},
        x2c::resource::factor,
    },
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, df, residual, sf},
    encoding::{self, BlockEncoding},
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use reference::Reference;
use serde_json::{Value, json};

const WINDOW: &str =
    r#"{"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8}"#;

/// H2 keeps both orbitals; LiH folds the Li 1s pair and keeps three.
fn job(molecule: &str, family: &str, encoding: Value) -> JobSpec {
    let (geom, orbitals) = match molecule {
        "h2" => ("H 0 0 0\nH 0.05 -0.1 0.74", 2),
        _ => ("Li 0 0 0\nH 0.1 -0.05 1.6", 3),
    };
    let mut v = json!({"mol":{"geom":geom},"method":{"method":family,"basis":"STO-3G"},
        "task":{"prop":"resource",
            "active_space":{"selection":"window","electrons":2,"orbitals":orbitals,
                "diagnostic":"enclosed","construction":"enclosed-hermitian"}},
        "engine":{"convergence":1e-12,"max_iterations":256,"fock":"direct"}});
    v["task"]["encoding"] = encoding;
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("SVWN");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

/// At exactly the planned ceiling: admission is not an estimate.
fn run(s: &JobSpec) -> CalcResult {
    let bytes = plan_with_ctx(&Ctx::new(), s).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = execute(&ctx, s).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}

fn row<'a>(r: &'a CalcResult, name: &str) -> &'a EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == name)
        .unwrap()
}

fn convention(r: &CalcResult) -> &str {
    let plan = r.x2c.as_ref().unwrap().plan.resource.as_ref().unwrap();
    &plan.convention
}

/// The recorded factor evidence is the native residual of the constructed
/// active tensor against the job's own Hermitian factors, composed outward
/// with the AO-to-active comparison; every family starts from it.
fn prior(r: &CalcResult, x: &Reference) -> [f64; 2] {
    let raw = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
    let p = raw.active_factor_residual.as_ref().unwrap();
    let bound = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
    let bound = bound.bound.as_ref().unwrap();
    assert_eq!(
        [bound.minus_ha, bound.plus_ha].map(f64::to_bits),
        x.bound.map(f64::to_bits)
    );
    assert_eq!(
        (p.method.as_str(), p.model.as_str()),
        (factor::METHOD, factor::MODEL)
    );
    assert_eq!(p.native_method, residual::METHOD);
    assert_eq!((p.orbitals, p.factors), (x.n(), x.vectors.len()));
    assert_eq!(raw.rank, x.vectors.len());
    let e = residual::run(
        &Ctx::new(),
        &x.two,
        &x.vectors,
        &qemicore_tensor::dense::Matrix::identity(x.n()),
    )
    .unwrap();
    assert_eq!(
        [
            p.maximum_residual_upper_ha,
            p.weighted_residual_upper_ha,
            p.operator_norm_upper_ha
        ]
        .map(f64::to_bits),
        [
            e.maximum_residual_upper_ha(),
            e.weighted_residual_upper_ha(),
            e.operator_norm_upper_ha()
        ]
        .map(f64::to_bits)
    );
    // An enclosure of the factor residual, never below the measured one.
    assert!(p.maximum_residual_upper_ha >= raw.reconstruction_residual);
    let combined =
        residual::compose_correction(e.operator_norm_upper_ha(), x.bound[0], x.bound[1]).unwrap();
    assert_eq!(
        [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits),
        combined.map(f64::to_bits)
    );
    assert!(combined[0] >= x.bound[0] && combined[1] >= x.bound[1]);
    // The extended job's factorization term is that enclosure, as a bound.
    let budget = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Factorization)
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(
        terms[0].magnitude().to_bits(),
        e.operator_norm_upper_ha().to_bits()
    );
    combined
}

type SfKey = (u64, u64, u64, usize, u32);
type SfHistory = qemicore_common::schema::allocation::enclosed::Info;
type SfCandidate = qemicore_common::schema::allocation::enclosed::Candidate;

/// One prefix at one width from the native integrals: operator bound,
/// allowance, downward QPE remainder and cost. Returns the feasible cost key.
fn sf_candidate(
    x: &Reference,
    c: &SfCandidate,
    (rank, bits, total): (usize, u32, f64),
    (bound, target): (f64, f64),
) -> Option<SfKey> {
    let e = sf::run_prefix(
        &Ctx::new(),
        x.active(),
        &x.corrected,
        rank,
        total,
        x.nuclear,
        bits,
    )
    .unwrap();
    let used = residual::compose_correction(e.operator_norm_upper_ha(), bound, bound).unwrap()[0];
    assert_eq!((c.rank, c.coefficient_bits), (rank, bits));
    assert_eq!(c.lambda_ha.to_bits(), e.lambda_ha().to_bits());
    assert_eq!(c.restored_total_ha.to_bits(), total.to_bits());
    assert_eq!(
        c.components_ha.map(f64::to_bits),
        [
            e.scalar_upper_ha(),
            e.one_body_upper_ha(),
            e.two_body_upper_ha()
        ]
        .map(f64::to_bits)
    );
    assert_eq!(
        c.operator_norm_upper_ha.to_bits(),
        e.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(c.non_qpe_bound_ha.to_bits(), used.to_bits());
    if used >= target {
        assert_eq!(c.outcome, "allowance_exhausted");
        assert!(c.counts.is_none() && c.qpe_precision_ha.is_none());
        return None;
    }
    let qpe = (target - used).next_down();
    assert_eq!(c.qpe_precision_ha.map(f64::to_bits), Some(qpe.to_bits()));
    let cost = encoding::SingleFactorization { rank }
        .cost(&encoding::Inputs {
            spin_orbitals: 2 * x.n(),
            lambda: e.lambda_ha(),
            precision: qpe,
            coefficient_bits: bits,
        })
        .unwrap();
    let v = c.counts.unwrap();
    assert_eq!(c.outcome, "feasible");
    assert_eq!(
        (v.toffolis_per_step, v.steps, v.toffolis, v.logical_qubits),
        (
            cost.toffolis_per_step,
            cost.steps,
            cost.toffolis,
            cost.logical_qubits
        )
    );
    Some((cost.toffolis, cost.logical_qubits, cost.steps, rank, bits))
}

/// The reported SF row is the winner at its own allowance, or the unallocated
/// reference beside a warning.
fn sf_row(r: &CalcResult, h: &SfHistory, best: Option<(SfKey, usize)>) {
    let row = row(r, "single-factorization");
    let enclosure = row.sf_operator_bound.as_ref().unwrap();
    assert_eq!(enclosure.model, factor::SF_ALLOCATION_MODEL);
    let Some((key, i)) = best else {
        assert_eq!(row.rank, h.reference_factors);
        assert_eq!(row.coefficient_bits, Some(10));
        assert!(r.warnings.iter().any(|w| w.code == "SF_ALLOCATION_UNMET"));
        assert!(row.model.contains("not a successful allocation"));
        return;
    };
    let c = &h.candidates[i];
    assert_eq!(
        (row.toffolis, row.logical_qubits, row.steps, row.rank),
        (key.0, key.1, key.2, key.3)
    );
    assert_eq!(row.coefficient_bits, Some(key.4));
    assert_eq!(enclosure.method, factor::SF_ALLOCATION_METHOD);
    assert_eq!(
        enclosure
            .combined_minus_ha
            .max(enclosure.combined_plus_ha)
            .to_bits(),
        c.non_qpe_bound_ha.to_bits()
    );
    let budget = row.budget.as_ref().unwrap();
    let qpe: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    assert_eq!(qpe.len(), 1);
    assert_eq!(
        Some(qpe[0].magnitude().to_bits()),
        c.qpe_precision_ha.map(f64::to_bits)
    );
}

/// Every prefix and width of the declared family, from the native integrals.
#[test]
fn sf_family_is_re_enumerated_from_native_integrals_with_winner_and_history() {
    for molecule in ["h2", "lih"] {
        // A generous allowance, then one below the source prior's reach.
        for (target, feasible) in [(1.0, true), (1e-12, false)] {
            let s = job(
                molecule,
                "X2C-RHF",
                json!({"sf_allocation":{"algorithm_target_ha":target,"min_bits":7,"max_bits":9}}),
            );
            let x = Reference::of(&s);
            let r = run(&s);
            assert_eq!(
                convention(&r),
                "native-sf-x2c-1e-restricted-enclosed-sf-allocation/1"
            );
            let prior = prior(&r, &x);
            let bound = prior[0].max(prior[1]);
            let single = row(&r, "single-factorization");
            let h = single.sf_enclosed_allocation.as_ref().unwrap();
            assert!(single.allocation.is_none());
            assert_eq!(
                h.prior_correction_ha.map(f64::to_bits),
                prior.map(f64::to_bits)
            );
            assert_eq!(h.prior_bound_ha.to_bits(), bound.to_bits());
            assert_eq!(
                (h.reference_factors, h.ranks),
                (x.vectors.len(), [1, x.vectors.len()])
            );
            assert_eq!(h.candidates.len(), x.vectors.len() * 3);
            let mut best: Option<(SfKey, usize)> = None;
            let mut index = 0;
            for rank in 1..=x.vectors.len() {
                let total = x.restored(&Ctx::new(), &x.vectors[..rank], 1e-8)[0];
                for bits in 7..=9 {
                    let c = &h.candidates[index];
                    let key = sf_candidate(&x, c, (rank, bits, total), (bound, target));
                    if let Some(key) = key.filter(|k| best.is_none_or(|(old, _)| *k < old)) {
                        best = Some((key, index));
                    }
                    index += 1;
                }
            }
            assert_eq!(h.selected, best.map(|(_, i)| i));
            assert_eq!(h.selected.is_some(), feasible, "{molecule}");
            sf_row(&r, h, best);
            // The DF row keeps its own controls and is not enclosed here.
            let double = row(&r, "double-factorization");
            assert!(double.df_operator_bound.is_none() && double.df_rotation_precision.is_none());
            assert!(
                r.resource
                    .as_ref()
                    .unwrap()
                    .df_enclosed_allocation
                    .is_none()
            );
        }
    }
}

fn windowed(target: f64) -> Value {
    let window: Value = serde_json::from_str(WINDOW).unwrap();
    json!({"coefficient_bits":8,"rotation_bits":8,
        "sf_allocation":{"algorithm_target_ha":target,"min_bits":7,"max_bits":8,
            "uniform_preparation":window},
        "df_allocation":{"algorithm_target_ha":target,"thresholds_ha":[0.0,0.05,1e6],
            "min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8,
            "uniform_preparation":window}})
}

type DfKey = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);
type DfHistory = qemicore_common::schema::df_allocation::enclosed::Info;
type DfCandidate = qemicore_common::schema::df_allocation::enclosed::Candidate;

/// One threshold, width pair and preparation lane: the finite DF operator from
/// the native integrals where the frame is the native RHF one, then the
/// allowance and the cost. Returns the feasible cost key.
fn df_candidate(
    x: Option<&Reference>,
    c: &DfCandidate,
    orbitals: usize,
    (bound, target): (f64, f64),
) -> Option<DfKey> {
    let Some(op) = &c.operator else {
        // The largest threshold retains nothing: no fictitious row.
        assert_eq!(c.outcome, "no_retained_factors");
        assert_eq!(c.threshold_index, 2);
        assert!(c.counts.is_none() && c.non_qpe_bound_ha.is_none());
        return None;
    };
    if let Some(x) = x {
        let ctx = Ctx::new();
        let total = x.restored(&ctx, &x.vectors, c.threshold_ha)[1];
        assert_eq!(c.restored_total_ha.to_bits(), total.to_bits());
        let e = df::run(
            &ctx,
            x.active(),
            &x.corrected,
            total,
            x.nuclear,
            df::Settings {
                coefficient_bits: c.coefficient_bits,
                rotation_bits: c.rotation_bits,
                threshold: c.threshold_ha,
            },
        )
        .unwrap();
        assert_eq!(op.lambda_ha.to_bits(), e.lambda_ha().to_bits());
        assert_eq!(
            op.operator_norm_upper_ha.to_bits(),
            e.operator_norm_upper_ha().to_bits()
        );
        assert_eq!(
            (c.rank, c.eigenvectors),
            (e.retained_factors(), e.eigenvectors())
        );
    }
    let lanes = c.preparation.as_ref().unwrap();
    let used = residual::compose_correction(op.operator_norm_upper_ha, bound, bound).unwrap()[0];
    let used = residual::compose_correction(lanes.operator_norm_upper_ha, used, used).unwrap()[0];
    assert_eq!(c.non_qpe_bound_ha.map(f64::to_bits), Some(used.to_bits()));
    if used >= target {
        assert_eq!(c.outcome, "allowance_exhausted");
        assert!(c.counts.is_none() && c.qpe_precision_ha.is_none());
        return None;
    }
    let qpe = (target - used).next_down();
    assert_eq!(c.qpe_precision_ha.map(f64::to_bits), Some(qpe.to_bits()));
    let [root, conditional] = c.preparation_bits.unwrap();
    let cost = encoding::uniform_cost::double(
        encoding::DoubleFactorization {
            rank: c.rank,
            eigenvectors: c.eigenvectors,
            rotation_bits: c.rotation_bits,
        },
        &encoding::Inputs {
            spin_orbitals: 2 * orbitals,
            lambda: op.lambda_ha,
            precision: qpe,
            coefficient_bits: c.coefficient_bits,
        },
        encoding::uniform_encoding::AngleBits { root, conditional },
    )
    .unwrap();
    let v = c.counts.unwrap();
    assert_eq!(c.outcome, "feasible");
    assert_eq!(
        (v.toffolis_per_step, v.steps, v.toffolis, v.logical_qubits),
        (
            cost.toffolis_per_step,
            cost.steps,
            cost.toffolis,
            cost.logical_qubits
        )
    );
    Some((
        v.toffolis,
        v.logical_qubits,
        v.steps,
        c.rank,
        c.eigenvectors,
        c.threshold_index,
        c.coefficient_bits,
        c.rotation_bits,
        root,
        conditional,
    ))
}

/// The surviving DF row carries its own comparison: the winner with its
/// preparation, or the reference row at the job's own threshold and widths.
fn df_row(r: &CalcResult, h: &DfHistory, best: Option<(DfKey, usize)>) {
    let double = row(r, "double-factorization");
    let enclosure = double.df_operator_bound.as_ref().unwrap();
    assert_eq!(enclosure.method, factor::DF_METHOD);
    assert_eq!(enclosure.model, factor::DF_MODEL);
    let Some((key, i)) = best else {
        assert_eq!(enclosure.threshold_ha.to_bits(), 1e-8_f64.to_bits());
        assert_eq!(double.rotation_bits, Some(8));
        assert!(double.uniform_preparation.is_none());
        assert!(r.warnings.iter().any(|w| w.code == "DF_ALLOCATION_UNMET"));
        return;
    };
    let c = &h.candidates[i];
    assert_eq!(
        (
            double.toffolis,
            double.logical_qubits,
            double.steps,
            double.rank
        ),
        (key.0, key.1, key.2, key.3)
    );
    assert_eq!(enclosure.threshold_ha.to_bits(), c.threshold_ha.to_bits());
    let prepared = double.uniform_preparation.as_ref().unwrap();
    let prepared = prepared.enclosure.as_ref().unwrap();
    assert_eq!(
        Some(
            prepared
                .combined_minus_ha
                .max(prepared.combined_plus_ha)
                .to_bits()
        ),
        c.non_qpe_bound_ha.map(f64::to_bits)
    );
}

/// Every threshold, width and preparation lane: the finite DF operator of each
/// candidate from the native integrals, its allowance and its cost.
#[test]
fn df_family_operators_allowances_costs_and_winner_are_recomputed() {
    for (molecule, family) in [("h2", "X2C-RHF"), ("lih", "X2C-RHF"), ("lih", "X2C-RKS")] {
        for (target, feasible) in [(4.0, true), (1e-12, false)] {
            let mut e = windowed(target);
            e.as_object_mut().unwrap().remove("sf_allocation");
            let s = job(molecule, family, e);
            let r = run(&s);
            assert_eq!(
                convention(&r),
                "native-sf-x2c-1e-restricted-enclosed-df-allocation/1"
            );
            let resource = r.resource.as_ref().unwrap();
            let h = resource.df_enclosed_allocation.as_ref().unwrap();
            assert!(resource.df_allocation.is_none());
            let raw = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
            let p = raw.active_factor_residual.as_ref().unwrap();
            let bound = p.combined_minus_ha.max(p.combined_plus_ha);
            assert_eq!(h.prior_bound_ha.to_bits(), bound.to_bits());
            assert_eq!(h.reference_factors, p.factors);
            // Three thresholds, two widths each of four registers.
            assert_eq!(h.candidates.len(), 3 * 2 * 2 * 2 * 2);
            let x = (family == "X2C-RHF").then(|| Reference::of(&s));
            if let Some(x) = &x {
                let native = prior(&r, x);
                assert_eq!(native[0].max(native[1]).to_bits(), bound.to_bits());
            }
            let mut best: Option<(DfKey, usize)> = None;
            for (i, c) in h.candidates.iter().enumerate() {
                let key = df_candidate(x.as_ref(), c, resource.orbitals, (bound, target));
                if let Some(key) = key.filter(|k| best.is_none_or(|(old, _)| *k < old)) {
                    best = Some((key, i));
                }
            }
            assert_eq!(h.selected, best.map(|(_, i)| i));
            assert_eq!(h.selected.is_some(), feasible);
            df_row(&r, h, best);
            // SF stays at its own controls, with its own source comparison.
            let single = row(&r, "single-factorization");
            assert!(single.sf_enclosed_allocation.is_none());
            assert_eq!(
                single.sf_operator_bound.as_ref().unwrap().method,
                factor::SF_METHOD
            );
        }
    }
}

/// The fitted tensor rebuilt from its leaves and core, against the exact
/// enclosed integrals: the reported residual is that reconstruction error.
#[test]
fn thc_fit_reconstruction_error_matches_the_exact_enclosed_integrals() {
    // Rank four of at most six on three orbitals: a fit that is not exact.
    for mode in 0..3 {
        let mut e = json!({"coefficient_bits":8,"rotation_bits":8,
            "thc":{"rank":4,"objective":"integrals","max_iterations":20}});
        if mode == 1 {
            e["thc_rotation_precision"] = json!(true);
        } else if mode == 2 {
            e["thc_preparation_bits"] = json!(8);
        }
        let s = job("lih", "X2C-RHF", e);
        let x = Reference::of(&s);
        let r = run(&s);
        assert_eq!(
            convention(&r),
            "native-sf-x2c-1e-restricted-enclosed-thc-resource/1"
        );
        let prior = prior(&r, &x);
        let resource = r.resource.as_ref().unwrap();
        assert_eq!(resource.encodings.len(), 3);
        let row = row(&r, "tensor-hypercontraction");
        let fit = row.thc_fit.as_ref().unwrap();
        let (relative, tensor) = x.thc(4, 20);
        // Frobenius distance of the rebuilt tensor from the exact integrals.
        let exact = x.two.iter().map(|v| v * v).sum::<f64>().sqrt();
        let error = x
            .two
            .iter()
            .zip(&tensor)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / exact;
        assert_eq!(fit.relative_residual.to_bits(), relative.to_bits());
        assert!(error > 1e-4, "rank four must not be an exact fit: {error}");
        // The fit targets the factor products, 1e-8 Ha from the integrals.
        assert!(
            (error - fit.relative_residual).abs() < 1e-6,
            "{error} {relative}"
        );
        assert_eq!(row.rank, 4);
        assert!(row.thc_allocation.is_none());
        assert_eq!(row.thc_operator_bound.is_some(), mode != 0);
        assert_eq!(row.thc_preparation.is_some(), mode == 2);
        let Some(b) = &row.thc_operator_bound else {
            continue;
        };
        assert_eq!(
            (b.method.as_str(), b.model.as_str()),
            (factor::THC_METHOD, factor::THC_MODEL)
        );
        assert_eq!((b.orbitals, b.leaves, b.factors), (3, 4, x.vectors.len()));
        // The enclosed operator discrepancy cannot be below the tensor's own
        // spectral distance scale; it is composed once with the source prior.
        assert!(b.two_body_upper_ha > 0.);
        let combined =
            residual::compose_correction(b.operator_norm_upper_ha, prior[0], prior[1]).unwrap();
        assert_eq!(
            [b.combined_minus_ha, b.combined_plus_ha].map(f64::to_bits),
            combined.map(f64::to_bits)
        );
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(b.reference_scalar_ha.to_bits(), x.core.to_bits());
        assert_eq!(b.common_scalar_ha.to_bits(), x.nuclear.to_bits());
        assert_eq!(b.restored_total_ha.to_bits(), offset.total.to_bits());
        let budget = row.budget.as_ref().unwrap();
        assert!(!budget.terms.contains(&fit.replacement_error));
    }
}

type ThcKey = (u64, u64, u64, usize, u32, u32, u32);
type ThcCandidate = qemicore_common::schema::thc_allocation::enclosed::Candidate;

/// One width triple at one rank: the allowance from the job's prior and the
/// candidate's own discrepancy, the downward QPE remainder, and the native
/// cost at the rank's normalization. Returns the feasible counts.
fn thc_candidate(
    c: &ThcCandidate,
    (orbitals, rank, lambda): (usize, usize, f64),
    (bound, target): (f64, f64),
) -> Option<(u64, u64, u64)> {
    let used = residual::compose_correction(c.operator_norm_upper_ha, bound, bound).unwrap()[0];
    assert_eq!(c.non_qpe_bound.to_bits(), used.to_bits());
    if used >= target {
        assert!(matches!(c.outcome, Outcome::AllowanceExhausted));
        assert!(c.qpe_precision.is_none());
        return None;
    }
    let qpe = (target - used).next_down();
    assert_eq!(c.qpe_precision.map(f64::to_bits), Some(qpe.to_bits()));
    let cost = encoding::thc::preparation::cost(
        encoding::TensorHypercontraction {
            rank,
            rotation_bits: c.bits[1],
        },
        &encoding::Inputs {
            spin_orbitals: 2 * orbitals,
            lambda,
            precision: qpe,
            coefficient_bits: c.bits[0],
        },
        c.bits[2],
    )
    .unwrap();
    let Outcome::Feasible {
        toffolis_per_step,
        steps,
        toffolis,
        logical_qubits,
        preparation_rotation_bits,
    } = c.outcome
    else {
        panic!("a positive remainder with a representable cost is feasible");
    };
    assert_eq!(
        (toffolis_per_step, steps, toffolis, logical_qubits),
        (
            cost.toffolis_per_step,
            cost.steps,
            cost.toffolis,
            cost.logical_qubits
        )
    );
    assert_eq!(preparation_rotation_bits, c.bits[2]);
    Some((toffolis, logical_qubits, steps))
}

type ThcHistory = qemicore_common::schema::thc_allocation::enclosed::Info;

/// Every declared rank and width triple recosted, and the cost minimum inside
/// each rank and over all of them, in rank-then-width order on ties.
fn thc_winner(
    history: &ThcHistory,
    ranks: &[usize],
    (bound, target): (f64, f64),
) -> Option<(ThcKey, (usize, usize))> {
    // One fixed fit, or every rank of the window, none dropped.
    assert_eq!(
        history.ranks.iter().map(|k| k.rank).collect::<Vec<_>>(),
        ranks
    );
    // Coefficient-major, orbital-major, preparation-major.
    let widths: Vec<[u32; 3]> = (7..=8)
        .flat_map(|c| (7..=8).flat_map(move |o| (7..=8).map(move |p| [c, o, p])))
        .collect();
    let mut best: Option<(ThcKey, (usize, usize))> = None;
    for (i, k) in history.ranks.iter().enumerate() {
        assert_eq!(k.fit.is_some(), history.fit.is_some());
        assert_eq!(
            k.candidates.iter().map(|c| c.bits).collect::<Vec<_>>(),
            widths
        );
        let mut within: Option<(ThcKey, usize)> = None;
        for (j, c) in k.candidates.iter().enumerate() {
            let counts = thc_candidate(c, (history.orbitals, k.rank, k.lambda_ha), (bound, target));
            let Some((toffolis, qubits, steps)) = counts else {
                continue;
            };
            let key = (
                toffolis, qubits, steps, k.rank, c.bits[0], c.bits[1], c.bits[2],
            );
            if within.is_none_or(|(old, _)| key < old) {
                within = Some((key, j));
            }
        }
        assert_eq!(k.selected, within.map(|(_, j)| j));
        if let Some((key, j)) = within.filter(|(k, _)| best.is_none_or(|(old, _)| *k < old)) {
            best = Some((key, (i, j)));
        }
    }
    assert_eq!(history.selected, best.map(|(_, at)| at));
    best
}

/// The reported THC row is the winner at its own allowance, or the job's own
/// fit and widths, unallocated, beside a warning.
fn thc_row(r: &CalcResult, history: &ThcHistory, best: Option<(ThcKey, (usize, usize))>) {
    let thc = row(r, "tensor-hypercontraction");
    assert!(thc.model.contains(factor::THC_ALLOCATION_MODEL));
    let unmet = r
        .warnings
        .iter()
        .any(|w| w.code == "THC_ALLOCATION_TARGET_NOT_REACHED");
    assert_eq!(unmet, best.is_none());
    let Some((key, (i, j))) = best else {
        assert_eq!(thc.rank, 3);
        assert_eq!(
            (thc.coefficient_bits, thc.rotation_bits),
            (Some(8), Some(8))
        );
        assert!(thc.model.contains("row remains the unallocated reference"));
        return;
    };
    let c = &history.ranks[i].candidates[j];
    assert_eq!(
        (thc.toffolis, thc.logical_qubits, thc.steps, thc.rank),
        (key.0, key.1, key.2, key.3)
    );
    assert_eq!(
        (thc.coefficient_bits, thc.rotation_bits),
        (Some(key.4), Some(key.5))
    );
    assert_eq!(thc.lambda.to_bits(), history.ranks[i].lambda_ha.to_bits());
    assert!(thc.model.contains("uses the selected enclosed allocation"));
    let budget = thc.budget.as_ref().unwrap();
    let qpe: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    assert_eq!(qpe.len(), 1);
    assert_eq!(
        Some(qpe[0].magnitude().to_bits()),
        c.qpe_precision.map(f64::to_bits)
    );
}

/// A THC family with no SF/DF search and no joint decision, at one fixed fit
/// and over an independent-fit rank window: its own convention, the job's
/// native prior, every declared candidate recosted, the cost minimum, and the
/// reference row beside a warning when nothing is feasible.
#[test]
fn thc_allocation_alone_is_complete_recosted_and_keeps_its_reference_row_when_unmet() {
    for window in [None, Some([3_usize, 4])] {
        for (target, feasible) in [(4.0_f64, true), (1e-12, false)] {
            let mut allocation = json!({"algorithm_target_ha":target,"coefficient_bits":[7,8],
                "rotation_bits":[7,8],"preparation_bits":[7,8]});
            if let Some(w) = window {
                allocation["rank_window"] = json!(w);
            }
            let fit = json!({"rank":3,"objective":"integrals","max_iterations":2});
            let s = job(
                "lih",
                "X2C-RHF",
                json!({"coefficient_bits":8,"rotation_bits":8,"thc":fit,
                    "thc_allocation":allocation}),
            );
            let x = Reference::of(&s);
            let r = run(&s);
            assert_eq!(
                convention(&r),
                "native-sf-x2c-1e-restricted-enclosed-thc-allocation/1"
            );
            let prior = prior(&r, &x);
            let bound = prior[0].max(prior[1]);
            let resource = r.resource.as_ref().unwrap();
            assert!(resource.joint_allocation.is_none());
            assert!(resource.df_enclosed_allocation.is_none());
            let single = row(&r, "single-factorization");
            assert!(single.sf_enclosed_allocation.is_none());
            let thc = row(&r, "tensor-hypercontraction");
            let Some(Report::Enclosed { history }) = &thc.thc_allocation else {
                panic!("missing enclosed THC history");
            };
            assert_eq!(
                (history.method.as_str(), history.model.as_str()),
                (factor::THC_ALLOCATION_METHOD, factor::THC_ALLOCATION_MODEL)
            );
            assert_eq!(
                history.prior_correction_ha.map(f64::to_bits),
                prior.map(f64::to_bits)
            );
            assert_eq!(history.prior_bound_ha.to_bits(), bound.to_bits());
            assert_eq!(
                (history.orbitals, history.reference_factors),
                (x.n(), x.vectors.len())
            );
            assert_eq!(history.reference_scalar_ha.to_bits(), x.core.to_bits());
            assert_eq!(history.common_scalar_ha.to_bits(), x.nuclear.to_bits());
            assert_eq!(history.settings.rank_window, window);
            assert_eq!(
                history.settings.algorithm_target_ha.as_hartree().to_bits(),
                target.to_bits()
            );
            assert_eq!(history.fit.is_some(), window.is_some());
            let ranks: Vec<usize> = window.map_or(vec![3], |[min, max]| (min..=max).collect());
            let best = thc_winner(history, &ranks, (bound, target));
            assert_eq!(best.is_some(), feasible);
            thc_row(&r, history, best);
        }
    }
}

fn joint(target: f64) -> Value {
    let mut e = windowed(target);
    e["joint_allocation"] = json!(true);
    e["thc"] = json!({"rank":3,"objective":"integrals","max_iterations":2});
    e["thc_allocation"] = json!({"algorithm_target_ha":target,"coefficient_bits":[7,8],
        "rotation_bits":[7,8],"preparation_bits":[7,8],"rank_window":[3,4]});
    e
}

type Counts = (u64, u64, u64);

/// The cheapest feasible candidate of each complete history, recounted here.
fn family_minima(r: &CalcResult) -> [Option<Counts>; 3] {
    let resource = r.resource.as_ref().unwrap();
    let single = row(r, "single-factorization");
    let sf = single.sf_enclosed_allocation.as_ref().unwrap();
    let df = resource.df_enclosed_allocation.as_ref().unwrap();
    let Some(Report::Enclosed { history }) = &row(r, "tensor-hypercontraction").thc_allocation
    else {
        panic!("missing enclosed THC history");
    };
    assert_eq!(history.method, factor::THC_ALLOCATION_METHOD);
    assert_eq!(history.model, factor::THC_ALLOCATION_MODEL);
    let target = history.settings.algorithm_target_ha.as_hartree();
    for c in history.ranks.iter().flat_map(|k| &k.candidates) {
        // Prior, then the finite THC and its preparation, each once.
        let used = residual::compose_correction(
            c.operator_norm_upper_ha,
            history.prior_bound_ha,
            history.prior_bound_ha,
        )
        .unwrap()[0];
        assert_eq!(c.non_qpe_bound.to_bits(), used.to_bits());
        let qpe = (used < target).then(|| (target - used).next_down());
        assert_eq!(c.qpe_precision.map(f64::to_bits), qpe.map(f64::to_bits));
        assert_eq!(
            matches!(c.outcome, Outcome::AllowanceExhausted),
            qpe.is_none()
        );
    }
    // Two ranks, eight width candidates each, none dropped.
    assert_eq!(history.ranks.len(), 2);
    assert!(history.ranks.iter().all(|k| k.candidates.len() == 8));
    assert_eq!(sf.candidates.len(), sf.reference_factors * 2 * 4);
    assert_eq!(df.candidates.len(), 3 * 2 * 2 * 4);
    let counts = |v: &qemicore_common::schema::allocation::SfAllocationCounts| {
        (v.toffolis, v.logical_qubits, v.steps)
    };
    [
        sf.candidates
            .iter()
            .filter_map(|c| c.counts.as_ref().map(counts))
            .min(),
        df.candidates
            .iter()
            .filter_map(|c| c.counts.as_ref().map(counts))
            .min(),
        history
            .ranks
            .iter()
            .flat_map(|k| &k.candidates)
            .filter_map(|c| match c.outcome {
                Outcome::Feasible {
                    toffolis,
                    logical_qubits,
                    steps,
                    ..
                } => Some((toffolis, logical_qubits, steps)),
                _ => None,
            })
            .min(),
    ]
}

/// Three complete histories on one prior and one target; the decision is the
/// cost minimum over the families' own winners, in SF/DF/THC order on ties.
#[test]
fn joint_decision_is_the_minimum_over_complete_family_histories() {
    for (molecule, family) in [("lih", "X2C-RHF"), ("lih", "X2C-RKS")] {
        for (target, feasible) in [(4.0, true), (1e-12, false)] {
            let s = job(molecule, family, joint(target));
            let r = run(&s);
            assert_eq!(
                convention(&r),
                "native-sf-x2c-1e-restricted-enclosed-joint-allocation/1"
            );
            let resource = r.resource.as_ref().unwrap();
            let decision = resource.joint_allocation.as_ref().unwrap();
            assert_eq!(decision.method, factor::JOINT_METHOD);
            assert_eq!(decision.convention, factor::JOINT_CONVENTION);
            assert_eq!(decision.target.to_bits(), target.to_bits());
            let minima = family_minima(&r);
            let order = [
                Representation::Single,
                Representation::Double,
                Representation::Thc,
            ];
            assert_eq!(
                decision
                    .families
                    .iter()
                    .map(|f| f.representation)
                    .collect::<Vec<_>>(),
                order
            );
            for (f, minimum) in decision.families.iter().zip(minima) {
                assert!(!f.unavailable);
                assert_eq!(
                    f.counts.map(|c| (c.toffolis, c.logical_qubits, c.steps)),
                    minimum
                );
                assert_eq!(f.candidate.is_some(), minimum.is_some());
            }
            // Ties resolve in SF/DF/THC order: the first position of the minimum.
            let expected = minima
                .iter()
                .enumerate()
                .filter_map(|(i, m)| m.map(|m| (m, i)))
                .min()
                .map(|(_, i)| order[i]);
            assert_eq!(decision.selected, expected);
            assert_eq!(decision.selected.is_some(), feasible);
            // One prior, bit for bit, under all three histories.
            let raw = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
            let p = raw.active_factor_residual.as_ref().unwrap();
            let correction = [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits);
            if family == "X2C-RHF" {
                // And that prior is the native one, not only a shared one.
                assert_eq!(prior(&r, &Reference::of(&s)).map(f64::to_bits), correction);
            }
            let single = row(&r, "single-factorization");
            let sf = single.sf_enclosed_allocation.as_ref().unwrap();
            let df = resource.df_enclosed_allocation.as_ref().unwrap();
            let Some(Report::Enclosed { history: thc }) =
                &row(&r, "tensor-hypercontraction").thc_allocation
            else {
                panic!("missing enclosed THC history");
            };
            assert_eq!(sf.prior_correction_ha.map(f64::to_bits), correction);
            assert_eq!(df.prior_correction_ha.map(f64::to_bits), correction);
            assert_eq!(thc.prior_correction_ha.map(f64::to_bits), correction);
            assert_eq!(
                [
                    sf.reference_factors,
                    df.reference_factors,
                    thc.reference_factors
                ],
                [p.factors; 3]
            );
            if !feasible {
                assert!(
                    r.warnings
                        .iter()
                        .any(|w| w.code == "JOINT_ALLOCATION_TARGET_NOT_REACHED")
                );
            }
            // The metadata binds the report that carries the decision.
            assert_eq!(
                raw.report_hash,
                qemicore_common::hash::content_hash(resource, "x2c-resource-report/1")
                    .unwrap()
                    .to_string()
            );
        }
    }
}
