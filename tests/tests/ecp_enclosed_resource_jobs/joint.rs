//! Paired original-source joint decisions; no repeated fitting or source substitution.
#[path = "joint/safety.rs"]
mod safety;
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx};
use qemicore_common::schema::{
    allocation::SfAllocationCounts as Counts,
    joint_allocation::Representation,
    thc_allocation::{Outcome, Report},
};
use serde_json::json;

fn request(family: &str, selector: &str, n: usize, mask: u8, ranks: bool, target: f64) -> JobSpec {
    let mut s = job(family, selector);
    s.task.active_space.as_mut().unwrap().orbitals = if matches!(selector, "window" | "natural") {
        u32::try_from(n).unwrap()
    } else {
        0
    };
    let p = json!({"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    let mut e = json!({"joint_allocation":true,"coefficient_bits":8,"rotation_bits":8});
    if mask & 1 != 0 {
        e["sf_allocation"] =
            json!({"algorithm_target_ha":target,"min_bits":7,"max_bits":8,"uniform_preparation":p});
    }
    if mask & 2 != 0 {
        e["df_allocation"] = json!({"algorithm_target_ha":target,"thresholds_ha":[0.,0.1,1000.],"min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8,"uniform_preparation":p});
    }
    if mask & 4 != 0 {
        e["thc"] = json!({"rank":n,"max_iterations":2});
        e["thc_allocation"] = json!({"algorithm_target_ha":target,"coefficient_bits":[7,8],"rotation_bits":[7,8],"preparation_bits":[7,8],"rank_window":if ranks {Some([n,n+1])} else {None}});
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
}

fn key(c: Counts, r: Representation) -> (u64, u64, u64, u8) {
    (
        c.toffolis,
        c.logical_qubits,
        c.steps,
        match r {
            Representation::Single => 0,
            Representation::Double => 1,
            Representation::Thc => 2,
        },
    )
}
fn thc_counts(o: Outcome) -> Option<Counts> {
    if let Outcome::Feasible {
        toffolis_per_step,
        steps,
        toffolis,
        logical_qubits,
        preparation_rotation_bits,
    } = o
    {
        Some(Counts {
            toffolis_per_step,
            steps,
            toffolis,
            logical_qubits,
            preparation_rotation_bits,
        })
    } else {
        None
    }
}
fn header(r: &CalcResult, mask: u8) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let resource = r.resource.as_ref().unwrap();
    let j = resource.joint_allocation.as_ref().unwrap();
    assert_eq!(
        j.method,
        "native-paired-enclosed-cross-representation-workflow/1"
    );
    let ecp = r.ecp.as_ref().unwrap();
    assert_eq!(
        ecp.plan.resource.as_ref().unwrap().joint_allocation,
        Some(true)
    );
    assert_eq!(
        ecp.plan.resource.as_ref().unwrap().convention,
        "native-paired-restricted-enclosed-joint-allocation/1"
    );
    assert_eq!(j.families.len(), mask.count_ones() as usize);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains(&j.convention)
    );
    assert_eq!(
        serde_json::from_str::<CalcResult>(&r.to_json().unwrap())
            .unwrap()
            .resource,
        r.resource
    );
}
fn check(r: &CalcResult, mask: u8) {
    header(r, mask);
    let resource = r.resource.as_ref().unwrap();
    let j = resource.joint_allocation.as_ref().unwrap();
    let prior = r
        .ecp
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .active_factor_residual
        .as_ref()
        .unwrap();
    let mut all = Vec::new();
    for f in &j.families {
        assert!(!f.unavailable);
        let (candidate, rank, counts, factors, correction) = match f.representation {
            Representation::Single => {
                let h = resource.encodings[0]
                    .sf_enclosed_allocation
                    .as_ref()
                    .unwrap();
                all.extend(
                    h.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected,
                    None,
                    h.selected.and_then(|i| h.candidates[i].counts),
                    h.reference_factors,
                    h.prior_correction_ha,
                )
            }
            Representation::Double => {
                let h = resource.df_enclosed_allocation.as_ref().unwrap();
                all.extend(
                    h.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected,
                    None,
                    h.selected.and_then(|i| h.candidates[i].counts),
                    h.reference_factors,
                    h.prior_correction_ha,
                )
            }
            Representation::Thc => {
                let row = super::thc::row(r);
                let Report::Enclosed { history: h } = row.thc_allocation.as_ref().unwrap() else {
                    panic!("enclosed required")
                };
                all.extend(
                    h.ranks
                        .iter()
                        .flat_map(|r| &r.candidates)
                        .filter_map(|c| thc_counts(c.outcome))
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected.map(|(_, c)| c),
                    h.settings.rank_window.and(h.selected.map(|(r, _)| r)),
                    h.selected
                        .and_then(|(r, c)| thc_counts(h.ranks[r].candidates[c].outcome)),
                    h.reference_factors,
                    h.prior_correction_ha,
                )
            }
        };
        assert_eq!(
            (f.candidate, f.rank_index, f.counts),
            (candidate, rank, counts)
        );
        assert_eq!(factors, prior.factors);
        assert_eq!(
            correction.map(f64::to_bits),
            [prior.combined_minus_ha, prior.combined_plus_ha].map(f64::to_bits)
        );
    }
    assert_eq!(
        j.selected.map(|r| key(
            j.families
                .iter()
                .find(|f| f.representation == r)
                .unwrap()
                .counts
                .unwrap(),
            r
        )),
        all.into_iter().min()
    );
}

fn unchanged(joint: &CalcResult, independent: &CalcResult) {
    assert_eq!(joint.energy, independent.energy);
    assert_eq!(joint.diag, independent.diag);
    assert_eq!(
        joint.ecp.as_ref().unwrap().ks,
        independent.ecp.as_ref().unwrap().ks
    );
    let a = joint.resource.as_ref().unwrap();
    let b = independent.resource.as_ref().unwrap();
    assert_eq!(a.df_enclosed_allocation, b.df_enclosed_allocation);
    assert_eq!(a.encodings.len(), b.encodings.len());
    for (a, b) in a.encodings.iter().zip(&b.encodings) {
        let mut a = a.clone();
        // Only the global scope changes; numerical terms and family scopes do not.
        let omissions = &mut a.budget.as_mut().unwrap().omitted;
        let previous = &b.budget.as_ref().unwrap().omitted;
        assert_eq!(omissions.len(), previous.len());
        for (v, p) in omissions.iter_mut().zip(previous) {
            if v.starts_with("Complete preparation-aware paired") {
                v.clone_from(p);
            }
        }
        assert_eq!(&a, b);
    }
}

#[test]
fn paired_joint_every_subset_and_fixed_rank_family_preserves_independent_searches() {
    for mask in 1..=7 {
        for ranks in [false, true] {
            // Only the THC family reads the rank window.
            if ranks && mask & 4 == 0 {
                continue;
            }
            let s = request("ECP-RHF", "window", 2, mask, ranks, 1000.);
            let ctx = Ctx::new();
            let r = execute(&ctx, &s).unwrap();
            check(&r, mask);
            let mut independent = s.clone();
            independent.task.encoding.as_mut().unwrap().joint_allocation = None;
            unchanged(&r, &execute(&ctx, &independent).unwrap());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn paired_joint_restricted_selectors_and_objectives_keep_actual_source() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selector in ["window", "natural", "avas", "entropy"] {
            let baseline = execute(&Ctx::new(), &job(family, selector)).unwrap();
            let n = baseline.resource.as_ref().unwrap().orbitals;
            for objective in ["factors", "integrals"] {
                let mut v =
                    serde_json::to_value(request(family, selector, n, 7, true, 1000.)).unwrap();
                v["task"]["encoding"]["thc"]["objective"] = json!(objective);
                let s = serde_json::from_value(v).unwrap();
                let r = execute(&Ctx::new(), &s).unwrap();
                check(&r, 7);
                assert_eq!(r.energy, baseline.energy);
            }
        }
    }
}

#[test]
fn paired_joint_failed_families_and_reference_rows_cannot_win() {
    let s = request("ECP-RHF", "window", 2, 7, true, 1e-12);
    let r = execute(&Ctx::new(), &s).unwrap();
    check(&r, 7);
    assert!(
        r.resource
            .as_ref()
            .unwrap()
            .joint_allocation
            .as_ref()
            .unwrap()
            .selected
            .is_none()
    );
    assert!(
        r.warnings
            .iter()
            .any(|w| w.code == "JOINT_ALLOCATION_TARGET_NOT_REACHED")
    );
    let mut s = request("ECP-RHF", "window", 2, 7, true, 1000.);
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .thresholds_ha = vec![qemicore_common::units::Energy::hartree(1000.)];
    let r = execute(&Ctx::new(), &s).unwrap();
    check(&r, 7);
    let j = r
        .resource
        .as_ref()
        .unwrap()
        .joint_allocation
        .as_ref()
        .unwrap();
    assert!(j.selected.is_some() && j.selected != Some(Representation::Double));
    assert!(
        j.families
            .iter()
            .find(|f| f.representation == Representation::Double)
            .unwrap()
            .counts
            .is_none()
    );
    // An unallocated THC reference can coexist, but never enters the union.
    s.task.encoding.as_mut().unwrap().thc_allocation = None;
    let r = execute(&Ctx::new(), &s).unwrap();
    check(&r, 3);
    assert!(super::thc::row(&r).thc_allocation.is_none());
}

#[test]
fn paired_joint_canonical_controls_and_false_identity() {
    let s = request("ECP-RHF", "window", 2, 7, true, 1000.);
    let c = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&c).unwrap(), c);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap(),
        c
    );
    for (path, value) in [
        (
            "/task/encoding/df_allocation/algorithm_target_ha",
            json!(1000.0_f64.next_up()),
        ),
        (
            "/task/encoding/sf_allocation/uniform_preparation",
            json!(null),
        ),
        (
            "/task/encoding/df_allocation/uniform_preparation",
            json!(null),
        ),
        ("/task/active_space/diagnostic", json!(null)),
        ("/method/method", json!("ECP-UHF")),
    ] {
        let mut v = serde_json::to_value(&c).unwrap();
        *v.pointer_mut(path).unwrap() = value;
        assert!(
            canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
            "{path}"
        );
    }
    assert!(canonical_spec(&request("ECP-RHF", "window", 2, 0, false, 1000.)).is_err());
    let mut absent = s;
    absent.task.encoding.as_mut().unwrap().joint_allocation = None;
    let mut disabled = absent.clone();
    disabled.task.encoding.as_mut().unwrap().joint_allocation = Some(false);
    assert_eq!(
        canonical_spec(&disabled).unwrap(),
        canonical_spec(&absent).unwrap()
    );
    assert_eq!(
        execute(&Ctx::new(), &disabled).unwrap().resource,
        execute(&Ctx::new(), &absent).unwrap().resource
    );
}

#[test]
fn paired_joint_core_and_common_ion_match_independent_families() {
    for core in [false, true] {
        let mut s = request("ECP-RHF", "window", 2, 7, true, 1000.);
        if core {
            s.mol.geom = "Cl 0 0 0".into();
            s.mol.charge = 3;
        } else {
            s.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
            s.mol.charge = 0;
            s.method.basis = "LANL2DZ+6-31G".into();
        }
        let ctx = Ctx::new();
        let r = execute(&ctx, &s).unwrap();
        check(&r, 7);
        let offset = r.resource.as_ref().unwrap().encodings[0]
            .energy_offset
            .as_ref()
            .unwrap();
        assert_eq!(offset.core_energy != 0., core);
        assert_eq!(offset.nuclear_repulsion != 0., !core);
        s.task.encoding.as_mut().unwrap().joint_allocation = None;
        unchanged(&r, &execute(&ctx, &s).unwrap());
        assert_eq!(ctx.memory().used(), 0);
    }
}
