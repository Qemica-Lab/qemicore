//! Actual paired priors and exhaustive native THC rank/width allocation.
#[path = "thc_allocation/replay.rs"]
mod replay;
#[path = "thc_allocation/safety.rs"]
mod safety;
use super::{
    CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx, thc::row,
};
use qemicore_common::{
    schema::{
        error_term::TermKind,
        thc_allocation::{
            Outcome, Report,
            enclosed::{Candidate, Info, PAIRED_METHOD},
        },
    },
    units::Energy,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::residual, encoding,
};
use serde_json::json;

fn request(family: &str, selector: &str, n: usize, ranks: bool, target: f64) -> JobSpec {
    let mut s = job(family, selector);
    s.task.encoding = Some(
        serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8,
        "thc":{"rank":n,"max_iterations":2},"thc_allocation":{"algorithm_target_ha":target,
            "coefficient_bits":[7,8],"rotation_bits":[7,8],"preparation_bits":[7,8],
            "rank_window":if ranks {Some([n,n+1])} else {None}}}))
        .unwrap(),
    );
    s
}
fn info(r: &CalcResult) -> &Info {
    let Report::Enclosed { history } = row(r).thc_allocation.as_ref().unwrap() else {
        panic!("enclosed history required");
    };
    history
}
fn key(rank: usize, c: &Candidate) -> Option<(u64, u64, u64, usize, [u32; 3])> {
    match c.outcome {
        Outcome::Feasible {
            toffolis,
            logical_qubits,
            steps,
            ..
        } => Some((toffolis, logical_qubits, steps, rank, c.bits)),
        _ => None,
    }
}
fn checked(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let h = info(r);
    let ecp = r.ecp.as_ref().unwrap();
    assert_eq!(
        ecp.plan.resource.as_ref().unwrap().convention,
        "native-paired-restricted-enclosed-thc-allocation/1"
    );
    assert_eq!(h.method, PAIRED_METHOD);
    let prior = ecp
        .resource
        .as_ref()
        .unwrap()
        .active_factor_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        h.prior_correction_ha.map(f64::to_bits),
        [prior.combined_minus_ha, prior.combined_plus_ha].map(f64::to_bits)
    );
    assert_eq!(h.reference_factors, prior.factors);
    assert_eq!(
        h.prior_bound_ha.to_bits(),
        prior
            .combined_minus_ha
            .max(prior.combined_plus_ha)
            .to_bits()
    );
    let expected = h
        .ranks
        .iter()
        .enumerate()
        .flat_map(|(ri, r)| {
            r.candidates
                .iter()
                .enumerate()
                .filter_map(move |(ci, c)| key(r.rank, c).map(|k| (k, (ri, ci))))
        })
        .min_by_key(|(k, _)| *k)
        .map(|(_, i)| i);
    assert_eq!(h.selected, expected);
    let widths = [
        h.settings.coefficient_bits,
        h.settings.rotation_bits,
        h.settings.preparation_bits,
    ];
    for rank in &h.ranks {
        let expected: Vec<_> = (widths[0][0]..=widths[0][1])
            .flat_map(|c| {
                (widths[1][0]..=widths[1][1])
                    .flat_map(move |o| (widths[2][0]..=widths[2][1]).map(move |p| [c, o, p]))
            })
            .collect();
        assert_eq!(
            rank.candidates.iter().map(|c| c.bits).collect::<Vec<_>>(),
            expected
        );
        for c in &rank.candidates {
            candidate(h, rank, c);
        }
    }
    checked_row(r);
}
fn checked_row(r: &CalcResult) {
    let row = row(r);
    let b = row.budget.as_ref().unwrap();
    let base = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    for t in &base.terms {
        if t.kind != TermKind::QpePrecision {
            assert_eq!(b.terms.iter().filter(|v| *v == t).count(), 1);
        }
    }
    let p = row
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    assert_eq!(b.terms.len(), base.terms.len() + 1);
    let numeric: Vec<_> = b
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(numeric.len(), 1);
    assert_eq!(
        numeric[0].minus.to_bits(),
        p.operator_norm_upper_ha.to_bits()
    );
    if let Some((rank, c)) = row.thc_allocation.as_ref().unwrap().enclosed_selected() {
        assert_eq!(
            (
                row.rank,
                row.coefficient_bits,
                row.rotation_bits,
                row.preparation_rotation_bits
            ),
            (rank.rank, Some(c.bits[0]), Some(c.bits[1]), Some(c.bits[2]))
        );
        assert_eq!(c.register, p.register);
        assert_eq!(
            c.operator_norm_upper_ha.to_bits(),
            p.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(
            row.thc_operator_bound
                .as_ref()
                .unwrap()
                .qpe_precision_ha
                .to_bits(),
            c.qpe_precision.unwrap().to_bits()
        );
        assert!(b.terms.contains(&qemicore_resource::budget::qpe_precision(
            c.qpe_precision.unwrap()
        )));
    } else {
        assert!(
            r.warnings
                .iter()
                .any(|w| w.code == "THC_ALLOCATION_TARGET_NOT_REACHED")
        );
    }
}
fn candidate(h: &Info, r: &qemicore_common::schema::thc_allocation::enclosed::Rank, c: &Candidate) {
    let non_qpe =
        residual::compose_correction(c.operator_norm_upper_ha, h.prior_bound_ha, h.prior_bound_ha)
            .unwrap()[0];
    assert_eq!(non_qpe.to_bits(), c.non_qpe_bound.to_bits());
    let Some(qpe) = c.qpe_precision else {
        assert_eq!(c.outcome, Outcome::AllowanceExhausted);
        return;
    };
    assert_eq!(
        qpe.to_bits(),
        (h.settings.algorithm_target_ha.as_hartree() - non_qpe)
            .next_down()
            .to_bits()
    );
    let cost = encoding::thc::preparation::cost(
        encoding::TensorHypercontraction {
            rank: r.rank,
            rotation_bits: c.bits[1],
        },
        &encoding::Inputs {
            spin_orbitals: 2 * h.orbitals,
            lambda: r.lambda_ha,
            precision: qpe,
            coefficient_bits: c.bits[0],
        },
        c.bits[2],
    );
    if let Outcome::Feasible {
        toffolis,
        logical_qubits,
        steps,
        toffolis_per_step,
        preparation_rotation_bits,
    } = c.outcome
    {
        let v = cost.unwrap();
        assert_eq!(
            (
                toffolis,
                logical_qubits,
                steps,
                toffolis_per_step,
                preparation_rotation_bits
            ),
            (
                v.toffolis,
                v.logical_qubits,
                v.steps,
                v.toffolis_per_step,
                v.rotation_bits
            )
        );
    } else {
        assert_eq!(c.outcome, Outcome::CostUnavailable);
        assert!(cost.is_err());
    }
}

#[test]
fn paired_thc_allocation_objectives_selectors_families_and_prior_rows_are_preserved() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selector in ["window", "natural", "avas", "entropy"] {
            let mut base = job(family, selector);
            base.task.encoding = Some(
                serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8})).unwrap(),
            );
            let before = execute(&Ctx::new(), &base).unwrap();
            let n = before.resource.as_ref().unwrap().orbitals;
            for ranks in [false, true] {
                for objective in ["factors", "integrals"] {
                    let mut value =
                        serde_json::to_value(request(family, selector, n, ranks, 1000.)).unwrap();
                    value["task"]["encoding"]["thc"]["objective"] = json!(objective);
                    let s = serde_json::from_value(value).unwrap();
                    let ctx = Ctx::new();
                    let r = execute(&ctx, &s).unwrap();
                    checked(&r);
                    assert!(info(&r).selected.is_some());
                    assert_eq!(info(&r).ranks.len(), if ranks { 2 } else { 1 });
                    super::thc::unchanged(&r, &before);
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
    }
}

#[test]
fn paired_thc_allocation_exhaustion_and_point_search_keep_reference_and_complete_history() {
    for ranks in [false, true] {
        let mut s = request("ECP-RHF", "window", 2, ranks, 1e-12);
        s.task.active_space.as_mut().unwrap().orbitals = 2;
        if !ranks {
            s.task
                .encoding
                .as_mut()
                .unwrap()
                .thc
                .as_mut()
                .unwrap()
                .replacement_target_ha = Some(Energy::hartree(1e-20));
        }
        let r = execute(&Ctx::new(), &s).unwrap();
        checked(&r);
        assert!(info(&r).selected.is_none());
        let mut base = s.clone();
        let e = base.task.encoding.as_mut().unwrap();
        e.thc_allocation = None;
        e.thc_preparation_bits = Some(7);
        let reference = execute(&Ctx::new(), &base).unwrap();
        assert_eq!(row(&r).thc_fit, row(&reference).thc_fit);
        assert_eq!(
            row(&r).thc_operator_bound,
            row(&reference).thc_operator_bound
        );
        assert_eq!(row(&r).thc_preparation, row(&reference).thc_preparation);
        assert_eq!(row(&r).toffolis, row(&reference).toffolis);
    }
}

#[test]
fn paired_thc_allocation_canonical_conflicts_and_limits_are_explicit() {
    let s = request("ECP-RHF", "window", 4, true, 1000.);
    let c = canonical_spec(&s).unwrap();
    assert_eq!(
        c.task.encoding.as_ref().unwrap().thc_rotation_precision,
        Some(true)
    );
    assert_eq!(canonical_spec(&c).unwrap(), c);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap(),
        c
    );
    for (path, value) in [
        ("/task/encoding/thc", json!(null)),
        ("/task/encoding/thc_preparation_bits", json!(8)),
        ("/task/encoding/thc_rotation_precision", json!(false)),
        ("/task/encoding/thc/replacement_target_ha", json!(1.)),
        ("/task/encoding/thc_allocation/rank_window", json!([4, 37])),
        (
            "/task/encoding/thc_allocation/coefficient_bits",
            json!([0, 8]),
        ),
        (
            "/task/encoding/thc_allocation/preparation_bits",
            json!([2, 8]),
        ),
    ] {
        let mut v = serde_json::to_value(&c).unwrap();
        // Optional fields may be omitted from canonical JSON.
        let (parent, key) = path.rsplit_once('/').unwrap();
        v.pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), value);
        assert!(
            canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
            "{path}"
        );
    }
    let mut wrong = s;
    wrong
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap()
        .rank_window = Some([2, 3]);
    assert!(plan_with_ctx(&Ctx::new(), &wrong).is_err());
}

#[test]
fn paired_thc_allocation_coexists_with_sf_df_searches_and_separate_preparation() {
    for controls in [
        json!({"uniform_preparation":{"root_bits":8,"conditional_bits":8},"df_rotation_precision":true}),
        json!({"sf_allocation":{"algorithm_target_ha":1000.,"min_rank":1,"max_rank":2,"min_bits":8,"max_bits":8},
            "df_rotation_precision":true,"df_allocation":{"algorithm_target_ha":1000.,"thresholds_ha":[0.],"min_bits":8,"max_bits":8}}),
    ] {
        let mut v = serde_json::to_value(request("ECP-RHF", "window", 4, true, 1000.)).unwrap();
        v["task"]["encoding"]
            .as_object_mut()
            .unwrap()
            .extend(controls.as_object().unwrap().clone());
        let s: JobSpec = serde_json::from_value(v).unwrap();
        let ctx = Ctx::new();
        let r = execute(&ctx, &s).unwrap();
        checked(&r);
        let mut base = s;
        let e = base.task.encoding.as_mut().unwrap();
        e.thc = None;
        e.thc_allocation = None;
        let old = execute(&ctx, &base).unwrap();
        super::thc::unchanged(&r, &old);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn paired_thc_allocation_unrepresentable_cost_is_not_allowance_success() {
    let mut s = request("ECP-RHF", "window", 2, false, 1000.);
    s.task.active_space.as_mut().unwrap().orbitals = 2;
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [64; 2];
    a.rotation_bits = [64; 2];
    a.preparation_bits = [64; 2];
    let ctx = Ctx::new();
    let r = execute(&ctx, &s).unwrap();
    checked(&r);
    let bound = info(&r).ranks[0].candidates[0].non_qpe_bound;
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(bound.next_up());
    let r = execute(&ctx, &s).unwrap();
    checked(&r);
    assert!(info(&r).selected.is_none());
    assert_eq!(
        info(&r).ranks[0].candidates[0].outcome,
        Outcome::CostUnavailable
    );
    assert_eq!(ctx.memory().used(), 0);
}
