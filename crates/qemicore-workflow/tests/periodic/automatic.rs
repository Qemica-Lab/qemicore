//! Ordinary automatic diagnostics preserve calculation identity and resource guards.
use super::*;
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    schema::automatic_symmetry::report::{Decision, Report},
};
use qemicore_pbc::{
    Crystal, Lattice, Site, primitive, spacegroup::SearchLimits, symmetry::automatic as native,
};
use std::sync::Arc;

fn request() -> JobSpec {
    JobSpec::from_toml(include_str!(
        "../../../../doc/examples/automatic-symmetry.toml"
    ))
    .unwrap()
}

fn report(result: &CalcResult) -> &Report {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    result
        .cell
        .as_ref()
        .unwrap()
        .automatic_symmetry
        .as_ref()
        .unwrap()
}

#[test]
fn automatic_job_matches_native_report_and_preserves_every_original_ewald_quantity() {
    let spec = request();
    let ctx = Ctx::new();
    let mut baseline = spec.clone();
    baseline.cell.as_mut().unwrap().automatic_symmetry = None;
    let ordinary = execute(&ctx, &baseline).unwrap();
    let result = execute(&ctx, &spec).unwrap();
    let diagnostics = report(&result);
    let crystal = poscar::parse(&ctx, &spec.mol.geom, [true; 3]).unwrap();
    let native = native::run_report(
        &ctx,
        &crystal,
        spec.cell
            .as_ref()
            .unwrap()
            .automatic_symmetry
            .as_ref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(diagnostics, native.document());
    assert_eq!(
        diagnostics.source_crystal_hash,
        result.cell.as_ref().unwrap().crystal_hash
    );
    assert!(matches!(diagnostics.decision, Decision::Selected { .. }));
    assert_eq!(
        result.energy.total.to_bits(),
        ordinary.energy.total.to_bits()
    );
    let mut unchanged = result.cell.clone().unwrap();
    unchanged.automatic_symmetry = None;
    assert_eq!(&unchanged, ordinary.cell.as_ref().unwrap());
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
    let recovered = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
    assert_eq!(recovered.cell, result.cell);
    let markdown = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(markdown.contains("Automatic symmetry diagnostics"));
    assert!(markdown.contains("selected supplied-primitive basis"));
    assert!(markdown.contains("ordered charges, energy, forces and stress are unchanged"));
}

#[test]
fn automatic_and_legacy_diagnostics_coexist_independently_from_the_original_crystal() {
    let mut spec = request();
    spec.cell.as_mut().unwrap().symmetry = Some(
        serde_json::from_value(json!({
            "tolerance_bohr":1e-7,"primitive":true,"max_vector_trials":1_000_000,
            "max_rotation_trials":1_000_000,"max_site_tests":100_000
        }))
        .unwrap(),
    );
    let ctx = Ctx::new();
    let combined = execute(&ctx, &spec).unwrap();
    report(&combined);
    let mut only_legacy = spec.clone();
    only_legacy.cell.as_mut().unwrap().automatic_symmetry = None;
    let legacy = execute(&ctx, &only_legacy).unwrap();
    let automatic = execute(&ctx, &request()).unwrap();
    let cell = combined.cell.as_ref().unwrap();
    assert_eq!(cell.symmetry, legacy.cell.as_ref().unwrap().symmetry);
    assert_eq!(
        cell.automatic_symmetry,
        automatic.cell.as_ref().unwrap().automatic_symmetry
    );
    assert_eq!(cell.ewald, legacy.cell.as_ref().unwrap().ewald);
    assert_eq!(cell.ewald, automatic.cell.as_ref().unwrap().ewald);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn planning_admits_exact_combined_capacity_and_cache_rechecks_current_workspace_quota() {
    let mut spec = request();
    // The native allocator exempts individual reservations below 1 MiB.
    // Force selection metadata above that threshold so quota=1 genuinely
    // exercises the funded child's budget, even for this tiny crystal.
    spec.cell
        .as_mut()
        .unwrap()
        .automatic_symmetry
        .as_mut()
        .unwrap()
        .policy
        .selection
        .max_comparisons = 1024;
    let p = plan(&spec, 1 << 30).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let fresh = execute(&ctx, &spec).unwrap();
    report(&fresh);
    assert_eq!(ctx.memory().used(), 0);
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    report(&first);
    assert!(!first.run.cached);
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert!(plan(&spec, p.memory.required_bytes - 1).is_err());
    assert_eq!(execute(&short, &spec).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    check_changed_quota(&ctx, &spec, &fresh, &mut store);
}

fn check_changed_quota(ctx: &Ctx, spec: &JobSpec, fresh: &CalcResult, store: &mut SqliteStore) {
    let mut quota = spec.clone();
    quota
        .cell
        .as_mut()
        .unwrap()
        .automatic_symmetry
        .as_mut()
        .unwrap()
        .workspace_bytes *= 2;
    assert_eq!(CacheKey::of(spec).unwrap(), CacheKey::of(&quota).unwrap());
    assert_eq!(spec.content_hash().unwrap(), quota.content_hash().unwrap());
    assert_eq!(
        execute_cached(ctx, &quota, Some(store)).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let larger = Ctx::new().with_memory_limit(plan(&quota, 1 << 30).unwrap().memory.required_bytes);
    // A changed parent memory ceiling remains a cache miss under the existing
    // determinism contract. Seed the original workspace under this new parent,
    // then vary only the child quota to test quota-insensitive reuse.
    let reseeded = execute_cached(&larger, spec, Some(store)).unwrap();
    assert!(!reseeded.run.cached);
    assert_eq!(report(&reseeded), report(fresh));
    assert_eq!(larger.memory().used(), 0);
    let hit = execute_cached(&larger, &quota, Some(store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(report(&hit), report(fresh));
    assert_eq!(larger.memory().used(), 0);
    quota
        .cell
        .as_mut()
        .unwrap()
        .automatic_symmetry
        .as_mut()
        .unwrap()
        .workspace_bytes = 1;
    // Same scientific key, but current native work cannot borrow parent free space.
    assert_eq!(CacheKey::of(spec).unwrap(), CacheKey::of(&quota).unwrap());
    assert_eq!(
        execute_cached(&larger, &quota, Some(store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(larger.memory().used(), 0);
}

#[test]
fn missing_mutated_and_obsolete_automatic_cache_documents_are_recomputed() {
    let spec = request();
    let ctx = Ctx::new();
    let fresh = execute(&ctx, &spec).unwrap();
    report(&fresh);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..15 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let a = &mut value["cell"]["automatic_symmetry"];
        match mutation {
            0 => *a = Value::Null,
            1 => a["method"] = json!("obsolete"),
            2 => a["schema"] = json!("obsolete"),
            3 => a["source_crystal_hash"] = json!("wrong"),
            4 => a["decision"] = json!({"status":"unresolved"}),
            5 => a["decision"]["witness"]["operation_geometry_hash"] = json!("wrong"),
            6 => a["decision"]["witness"]["operations"][0]["translation"][0] = json!(0.25),
            7 => a["decision"]["witness"]["fractional_corrections"][0][0] = json!(0.25),
            8 => a["relations"][0]["group_index"] = json!(999),
            9 => a["work"]["cross_validation"]["checks"] = json!(0),
            10 => a["settings"]["fitting"]["iterations_per_group"] = json!(1),
            11 => a["frontier"] = json!([]),
            12 => {
                a["decision"]["witness"]["supplied_primitive"]["sites"][0]["fractional"][0] =
                    json!(0.25);
            }
            13 => value["cell"]["crystal_hash"] = json!("wrong"),
            _ => value["cell"]["ewald"]["crystal_hash"] = json!("wrong"),
        }
        let altered: CalcResult = serde_json::from_value(value).unwrap();
        assert_ne!(
            altered.cell, fresh.cell,
            "mutation {mutation} must survive deserialization"
        );
        store.record(&key, &altered, None).unwrap();
        let actual = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!actual.run.cached, "mutation {mutation}");
        assert_eq!(actual.cell, fresh.cell);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn automatic_results_and_quota_survive_native_sqlite_campaign_round_trips() {
    let spec = request();
    let result = execute(&Ctx::new(), &spec).unwrap();
    report(&result);
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&spec).unwrap();
    db.claim(id).unwrap();
    db.finish(id, &result).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, result.cell);
    let mut quota = spec.clone();
    quota
        .cell
        .as_mut()
        .unwrap()
        .automatic_symmetry
        .as_mut()
        .unwrap()
        .workspace_bytes *= 2;
    let second = db.add(&quota).unwrap();
    assert_ne!(second, id, "campaign submissions retain separate rows");
    let first_spec = db.get(id).unwrap().unwrap().spec;
    let second_spec = db.get(second).unwrap().unwrap().spec;
    assert_eq!(first_spec.to_json().unwrap(), spec.to_json().unwrap());
    assert_eq!(second_spec.to_json().unwrap(), quota.to_json().unwrap());
    assert_eq!(
        CacheKey::of(&first_spec).unwrap(),
        CacheKey::of(&second_spec).unwrap()
    );
}

struct CountSearch {
    ctx: Ctx,
    calls: Arc<AtomicUsize>,
    cancel: bool,
}
impl ProgressSink for CountSearch {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("symmetry/automatic") {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.cancel {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn planning_does_not_run_discovery_and_cancelled_or_exhausted_execution_has_no_partial_report() {
    let spec = request();
    let token = Ctx::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let ctx = token.clone().with_progress(Arc::new(CountSearch {
        ctx: token,
        calls: calls.clone(),
        cancel: true,
    }));
    qemicore_workflow::plan::plan_with_ctx(&ctx, &spec).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let failed = execute(&ctx, &spec).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.as_ref().unwrap().code(), "CANCELLED");
    assert!(failed.cell.as_ref().unwrap().automatic_symmetry.is_none());
    assert!(failed.cell.as_ref().unwrap().ewald.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let mut exhausted = spec;
    exhausted
        .cell
        .as_mut()
        .unwrap()
        .automatic_symmetry
        .as_mut()
        .unwrap()
        .policy
        .translations
        .site_pairs = 1;
    let ctx = Ctx::new();
    let failed = execute(&ctx, &exhausted).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert!(failed.cell.as_ref().unwrap().automatic_symmetry.is_none());
    assert!(failed.cell.as_ref().unwrap().ewald.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unselected_automatic_decision_is_a_diagnostic_warning_not_an_ewald_failure_or_fallback() {
    let mut spec = request();
    spec.mol.geom="unresolved\n1\n1 0 0\n0 1 0\n0 0 1\nH He Li\n2 2 2\nDirect\n.135 0 0\n-.115 0 0\n.01 .25 0\n.01 -.25 0\n-.01 0 .375\n-.01 0 -.375\n".into();
    let cell = spec.cell.as_mut().unwrap();
    cell.charges_e = vec![Charge::elementary(0.); 6];
    let policy = &mut cell.automatic_symmetry.as_mut().unwrap().policy;
    policy.max_principal_strain = 0.01;
    // POSCAR vectors are Angstrom; retain the native fixture's relative bound.
    policy.max_site_displacement_bohr = Length::angstrom(0.012);
    policy.fitting.iterations_per_group = 1;
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(report(&result).decision, Decision::Unresolved);
    assert!(result.cell.as_ref().unwrap().ewald.is_some());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "AUTOMATIC_SYMMETRY_UNSELECTED")
    );
    let text = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(text.contains("No fitted geometry is selected"));
    assert!(text.contains("no lower-symmetry fallback"));
    assert_eq!(ctx.memory().used(), 0);
}

/// P2_1/c in its standard setting, by the same construction as the Hall
/// coverage motif (a general H orbit, O on the 2a inversion centres) but with
/// rounded coordinates and a POSCAR cell in Angstrom, so it is not that motif.
/// The expected four operations per cell is the tabulated order of the type.
fn monoclinic(offsets: [[f64; 3]; 4]) -> String {
    use std::fmt::Write as _;
    let (x, y, z) = (0.1358, 0.2686, 0.4153);
    let general = [
        [x, y, z],
        [-x, y + 0.5, 0.5 - z],
        [-x, -y, -z],
        [x, 0.5 - y, z + 0.5],
    ];
    let mut text = String::from("P21/c\n1\n3 0 0\n0 4.1 0\n-0.7 0 5.3\nH O\n4 2\nDirect\n");
    for (site, offset) in general.iter().zip(offsets) {
        writeln!(
            text,
            "{} {} {}",
            site[0] + offset[0],
            site[1] + offset[1],
            site[2] + offset[2]
        )
        .unwrap();
    }
    text.push_str("0 0 0\n0 0.5 0.5\n");
    text
}

#[test]
fn perturbed_reference_motif_job_selects_its_whole_group_and_an_outlier_leaves_only_identity() {
    // At most 6.5e-5 Angstrom (1.3e-4 Bohr) per site, an eighth of the 1e-3 Bohr bound.
    const NOISE: [[f64; 3]; 4] = [
        [1e-5, -6e-6, 4e-6],
        [-8e-6, 3e-6, 9e-6],
        [5e-6, 7e-6, -1e-5],
        [-2e-6, -9e-6, 6e-6],
    ];
    // 0.041 Angstrom along b, seventy-seven bounds. The orbit is free, so a
    // tabulated operation would carry the moved site onto an unmoved one; a
    // half-shift of the orbit origin absorbs that only up to two bounds plus
    // both sites' noise. That no unrelated isometry fits is what is observed.
    let mut outlier = NOISE;
    outlier[0][1] += 0.01;
    for (offsets, order) in [(NOISE, 4), (outlier, 1)] {
        let mut spec = request();
        spec.mol.geom = monoclinic(offsets);
        let cell = spec.cell.as_mut().unwrap();
        cell.charges_e = vec![Charge::elementary(0.); 6];
        let policy = &mut cell.automatic_symmetry.as_mut().unwrap().policy;
        policy.max_principal_strain = 1e-3;
        policy.max_site_displacement_bohr = Length::bohr(1e-3);
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        let cell = result.cell.as_ref().unwrap();
        let Decision::Selected { witness } = &cell.automatic_symmetry.as_ref().unwrap().decision
        else {
            panic!("order {order}: no selection");
        };
        assert_eq!(
            witness.operations.len() * witness.frame.basis.multiplicity as usize,
            order
        );
        // The separate fixed-metric detector finds no operation of the selected
        // geometry beyond the reported ones.
        {
            let geometry = &witness.supplied_primitive;
            let sites = geometry.sites.iter().map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            });
            let selected = Crystal::new(
                &ctx,
                Lattice::new(geometry.vectors_bohr).unwrap(),
                geometry.periodic,
                sites.collect(),
            )
            .unwrap();
            let reduced =
                primitive::run(&ctx, &selected, Length::bohr(1e-7), SearchLimits::default())
                    .unwrap();
            assert_eq!(
                reduced.symmetry().operations().len() * reduced.multiplicity() as usize,
                witness.operations.len(),
                "order {order}"
            );
        }
        assert_eq!(witness.fitted_source.sites.len(), 6);
        assert!(cell.ewald.is_some());
        assert_eq!(cell.sites.len(), 6, "calculation cell is the input");
        assert!(
            result
                .warnings
                .iter()
                .all(|w| w.code != "AUTOMATIC_SYMMETRY_UNSELECTED")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
