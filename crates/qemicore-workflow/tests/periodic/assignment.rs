//! Job identity, reference-frame output, admission and recomputed-cache contracts.
use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_common::schema::cell::CellSymmetryResult;
use qemicore_pbc::{Crystal, Lattice, Site, hall, symmetry, wyckoff};
use std::sync::Arc;
#[path = "assignment/basis.rs"]
mod basis;
#[path = "assignment/parameters.rs"]
mod parameters;

fn controls() -> Value {
    json!({"origin_tolerance_fractional":1e-10,"max_origin_candidates":2_000_000,
        "max_origin_pair_tests":2_000_000_000_u64,"point_tolerance_fractional":1e-10,
        "max_point_pair_tests":1_000_000,"max_projector_tests":100_000,
        "cartesian_tolerance_bohr":1e-9,"max_validation_steps":1_000_000_000_u64,
        "max_site_tests":1_000_000,"max_permutation_products":10_000_000})
}

fn assignment_document() -> Value {
    let mut v = document();
    v["cell"]["symmetry"] = json!({"tolerance_bohr":1e-7,"primitive":true,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000,
        "conventional":{"relative_metric_tolerance":1e-10,"max_niggli_steps":10000,
            "max_plane_steps":10000,"site_tolerance_bohr":1e-9,"max_matching_steps":1_000_000_000_u64},
        "space_group":controls()});
    v
}

fn assert_reference_frame(ctx: &Ctx, diag: &CellSymmetryResult, number: u16, size: u16) {
    let conventional = diag.conventional.as_ref().unwrap();
    let sg = diag.space_group.as_ref().unwrap();
    assert_eq!(sg.international_number, number);
    assert_eq!(sg.method, hall::crystal::METHOD);
    assert_eq!(sg.source_conventional_hash, conventional.crystal_hash);
    assert_eq!(sg.vectors_bohr, conventional.vectors_bohr);
    assert_eq!(
        sg.reference_basis_transform,
        symmetry::Operation::IDENTITY.rotation
    );
    assert_eq!(sg.work.basis_trials, Some(1));
    assert_eq!(sg.source_commit, hall::SOURCE_COMMIT);
    assert_eq!(sg.hall_data_blake3, hall::DATA_BLAKE3);
    assert_eq!(sg.wyckoff_data_blake3, wyckoff::DATA_BLAKE3);
    assert!(sg.matches.contains(&sg.selected));
    assert!(
        sg.matches
            .windows(2)
            .all(|p| p[0].hall_index < p[1].hall_index)
    );
    assert_eq!(sg.selected, sg.matches[0]);
    assert_eq!(sg.wyckoff.len(), sg.sites.len());
    for (i, (site, label)) in sg.sites.iter().zip(&sg.wyckoff).enumerate() {
        assert_eq!(label.multiplicity, size);
        assert_eq!(label.source, conventional.sources[i]);
        assert_eq!(site.z, conventional.sites[i].z);
        assert_eq!(sg.sites[label.equivalent_site].z, site.z);
        for a in 0..3 {
            assert_eq!(
                site.fractional[a].to_bits(),
                (conventional.sites[i].fractional[a] - sg.selected.origin[a]).to_bits()
            );
        }
    }
    let crystal = Crystal::new(
        ctx,
        Lattice::new(sg.vectors_bohr).unwrap(),
        [true; 3],
        sg.sites
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(
        sg.crystal_hash,
        crystal.content_hash(ctx).unwrap().to_string()
    );
    let ops: Vec<_> = sg
        .operations
        .iter()
        .map(|o| symmetry::Operation {
            rotation: o.rotation,
            translation: o.translation,
        })
        .collect();
    let validated =
        qemicore_pbc::point_group::classify(ctx, &crystal, &ops, Length::bohr(1e-9)).unwrap();
    assert_eq!(validated.symbol, diag.point_group.symbol);
    assert_eq!(validated.order, diag.point_group.order);
}

#[test]
fn hall_jobs_validate_reference_frames_lineage_and_unchanged_ewald() {
    for (cif, same_element, number, size) in [
        (false, false, 221, 1),
        (true, false, 221, 1),
        (false, true, 229, 2),
    ] {
        let mut v = assignment_document();
        if cif {
            v["mol"] = cif_document()["mol"].clone();
            v["cell"]["cif_tolerance_bohr"] = json!(1e-7);
        }
        if same_element {
            v["mol"]["geom"] = json!(POSCAR.replace("Na Cl\n1 1", "Na\n2"));
        }
        let mut ordinary = v.clone();
        ordinary["cell"]["symmetry"]
            .as_object_mut()
            .unwrap()
            .remove("space_group");
        let baseline = run(&ordinary);
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&v)).unwrap();
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let cell = result.cell.as_ref().unwrap();
        let diag = cell.symmetry.as_ref().unwrap();
        assert_reference_frame(&ctx, diag, number, size);
        assert_eq!(cell.ewald, baseline.cell.as_ref().unwrap().ewald);
        assert_eq!(cell.sites, baseline.cell.as_ref().unwrap().sites);
        assert_eq!(
            diag.primitive,
            baseline
                .cell
                .as_ref()
                .unwrap()
                .symmetry
                .as_ref()
                .unwrap()
                .primitive
        );
        assert_eq!(
            diag.conventional,
            baseline
                .cell
                .as_ref()
                .unwrap()
                .symmetry
                .as_ref()
                .unwrap()
                .conventional
        );
        assert_eq!(
            result.energy.total.to_bits(),
            baseline.energy.total.to_bits()
        );
        assert_eq!(result.unc, baseline.unc);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Selected reference space group"));
        assert!(report.contains("not point-charge"));
        assert!(!report.contains("No space-group/Hall or Wyckoff assignment"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn hall_controls_are_identity_inputs_are_strict_and_results_additive() {
    let v = assignment_document();
    let s = spec(&v);
    let key = CacheKey::of(&s).unwrap();
    let mut absent = v.clone();
    absent["cell"]["symmetry"]
        .as_object_mut()
        .unwrap()
        .remove("space_group");
    let legacy = spec(&absent);
    assert!(!legacy.to_json().unwrap().contains("space_group"));
    absent["cell"]["symmetry"]["space_group"] = Value::Null;
    assert_eq!(
        CacheKey::of(&legacy).unwrap(),
        CacheKey::of(&spec(&absent)).unwrap()
    );
    assert_ne!(key, CacheKey::of(&legacy).unwrap());
    for (field, value) in [
        ("preferred_hall_index", json!(517)),
        ("origin_tolerance_fractional", json!(2e-10)),
        ("point_tolerance_fractional", json!(2e-10)),
        ("cartesian_tolerance_bohr", json!(2e-9)),
        ("max_origin_candidates", json!(4_000_000)),
        ("max_origin_pair_tests", json!(4_000_000_000_u64)),
        ("max_point_pair_tests", json!(2_000_000)),
        ("max_projector_tests", json!(200_000)),
        ("max_validation_steps", json!(2_000_000_000_u64)),
        ("max_site_tests", json!(2_000_000)),
        ("max_permutation_products", json!(20_000_000)),
    ] {
        let mut changed = v.clone();
        changed["cell"]["symmetry"]["space_group"][field] = value;
        assert_ne!(key, CacheKey::of(&spec(&changed)).unwrap(), "{field}");
    }
    assert_eq!(s, JobSpec::from_toml(&s.to_toml().unwrap()).unwrap());
    let mut bad = v;
    bad["cell"]["symmetry"]["space_group"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let result = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(result.status, Status::Warn);
    let mut value = serde_json::to_value(&result).unwrap();
    for pointer in [
        "/cell/symmetry/space_group",
        "/cell/symmetry/space_group/selected",
        "/cell/symmetry/space_group/matches/0",
        "/cell/symmetry/space_group/wyckoff/0",
        "/cell/symmetry/space_group/wyckoff/0/source",
        "/cell/symmetry/space_group/work",
        "/cell/symmetry/settings/space_group",
    ] {
        value.pointer_mut(pointer).unwrap()["future"] = json!(true);
    }
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().cell,
        result.cell
    );
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    db.claim(id).unwrap();
    db.finish(id, &result).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, result.cell);
}

#[test]
fn hall_jobs_honor_both_diamond_origin_choices_and_keep_algebraic_alternatives() {
    let mut v = assignment_document();
    v["mol"]["geom"] = json!(
        "diamond\n1\n3 0 0\n0 3 0\n0 0 3\nSi\n8\nDirect\n0 0 0\n.25 .25 .25\n0 .5 .5\n.25 .75 .75\n.5 0 .5\n.75 .25 .75\n.5 .5 0\n.75 .75 .25\n"
    );
    v["cell"]["charges_e"] = json!([0., 0., 0., 0., 0., 0., 0., 0.]);
    let mut keys = Vec::new();
    let mut reference_hashes = Vec::new();
    for index in [525, 526] {
        v["cell"]["symmetry"]["space_group"]["preferred_hall_index"] = json!(index);
        let s = spec(&v);
        keys.push(CacheKey::of(&s).unwrap());
        let result = execute(&Ctx::new(), &s).unwrap();
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let sg = result.cell.unwrap().symmetry.unwrap().space_group.unwrap();
        assert_eq!(sg.selected.hall_index, index);
        assert_eq!(sg.international_number, 227);
        assert!(sg.matches.iter().any(|m| m.hall_index == 525));
        assert!(sg.matches.iter().any(|m| m.hall_index == 526));
        assert_eq!(sg.wyckoff.len(), 8);
        assert!(sg.wyckoff.iter().all(|label| label.multiplicity == 8));
        reference_hashes.push(sg.crystal_hash);
    }
    assert_ne!(keys[0], keys[1]);
    assert_ne!(reference_hashes[0], reference_hashes[1]);
}

#[test]
fn hall_cache_recomputes_labels_origin_alternatives_and_reference_provenance() {
    let s = spec(&assignment_document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..15 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let a = &mut value["cell"]["symmetry"]["space_group"];
        match mutation {
            0 => *a = Value::Null,
            1 => a["international_number"] = json!(1),
            2 => a["selected"]["origin"][0] = json!(0.125),
            3 => a["selected"]["hall_symbol"] = json!("wrong"),
            4 => a["matches"] = json!([]),
            5 => a["wyckoff"][0]["letter"] = json!("z"),
            6 => a["wyckoff"][0]["equivalent_site"] = json!(1),
            7 => a["wyckoff"][0]["source"]["primitive_site"] = json!(1),
            8 => a["sites"][0]["fractional"][0] = json!(0.125),
            9 => a["operations"][0]["translation"][0] = json!(0.125),
            10 => a["source_conventional_hash"] = json!("wrong"),
            11 => a["crystal_hash"] = json!("wrong"),
            12 => a["work"]["site_tests"] = json!(1),
            13 => a["hall_data_blake3"] = json!("wrong"),
            _ => a["wyckoff_data_blake3"] = json!("wrong"),
        }
        store
            .record(&key, &serde_json::from_value(value).unwrap(), None)
            .unwrap();
        let ctx = Ctx::new();
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!result.run.cached, "mutation {mutation}");
        assert_eq!(result.cell, fresh.cell);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn hall_exact_work_ceilings_and_one_short_requests_never_return_partial_diagnostics() {
    let mut v = assignment_document();
    let fresh = run(&v);
    assert_eq!(fresh.status, Status::Warn);
    let sg = fresh
        .cell
        .as_ref()
        .unwrap()
        .symmetry
        .as_ref()
        .unwrap()
        .space_group
        .as_ref()
        .unwrap();
    let w = &sg.work;
    let ceilings = [
        ("max_origin_candidates", w.origin_candidates),
        ("max_origin_pair_tests", w.origin_pair_tests),
        ("max_point_pair_tests", w.point_pair_tests),
        ("max_projector_tests", w.projector_tests),
        ("max_validation_steps", w.validation_steps_bound),
        ("max_site_tests", w.site_tests),
        ("max_permutation_products", w.permutation_products),
    ];
    for (field, count) in ceilings {
        assert!(count > 1);
        v["cell"]["symmetry"]["space_group"][field] = json!(count);
    }
    let exact = run(&v);
    assert_eq!(exact.status, Status::Warn, "{:?}", exact.error);
    assert_eq!(
        exact
            .cell
            .as_ref()
            .unwrap()
            .symmetry
            .as_ref()
            .unwrap()
            .space_group,
        Some(sg.clone())
    );
    for (field, count) in ceilings {
        let mut short = v.clone();
        short["cell"]["symmetry"]["space_group"][field] = json!(count - 1);
        let result = run(&short);
        assert_eq!(result.status, Status::Fail, "{field}");
        assert_eq!(result.error.unwrap().code(), "UNSUPPORTED");
        assert!(result.cell.unwrap().symmetry.is_none());
    }
}

#[test]
fn hall_invalid_controls_and_missing_representation_prerequisites_are_refused() {
    for (field, value) in [
        ("preferred_hall_index", json!(0)),
        ("preferred_hall_index", json!(531)),
        ("origin_tolerance_fractional", json!(0.)),
        ("point_tolerance_fractional", json!(1e-5)),
        ("cartesian_tolerance_bohr", json!(0.)),
        ("max_origin_candidates", json!(0)),
        ("max_origin_pair_tests", json!(0)),
        ("max_point_pair_tests", json!(0)),
        ("max_projector_tests", json!(0)),
        ("max_validation_steps", json!(0)),
        ("max_site_tests", json!(0)),
        ("max_permutation_products", json!(0)),
    ] {
        let mut bad = assignment_document();
        bad["cell"]["symmetry"]["space_group"][field] = value;
        assert!(settings::canonical_spec(&spec(&bad)).is_err(), "{field}");
    }
    for (field, value) in [("primitive", json!(false)), ("conventional", Value::Null)] {
        let mut bad = assignment_document();
        bad["cell"]["symmetry"][field] = value;
        assert!(settings::canonical_spec(&spec(&bad)).is_err());
    }
    let mut unavailable = assignment_document();
    unavailable["cell"]["symmetry"]["space_group"]["preferred_hall_index"] = json!(1);
    let result = run(&unavailable);
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "UNSUPPORTED");
    assert!(result.cell.unwrap().symmetry.is_none());
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("hall-crystal") && p.iteration == Some(2) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn hall_admission_and_final_cancellation_apply_to_fresh_and_cached_jobs() {
    let s = spec(&assignment_document());
    let p = plan(&s, 1 << 28).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store)).unwrap().status,
        Status::Warn
    );
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&low, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(plan(&s, p.memory.required_bytes - 1).is_err());
    assert_eq!(low.memory().used(), 0);
    let ctx = Ctx::new();
    let child = ctx
        .child("cancel")
        .with_progress(Arc::new(CancelFinal(ctx.child("token"))));
    let ctx = child;
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.cell.unwrap().symmetry.is_none());
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn hall_job_results_are_identical_at_one_two_and_eight_threads() {
    let s = spec(&assignment_document());
    let mut previous = None;
    for threads in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let result = execute(&ctx, &s).unwrap();
                assert_eq!(result.status, Status::Warn);
                assert_eq!(ctx.memory().used(), 0);
                serde_json::to_string(&result.cell).unwrap()
            });
        if let Some(old) = previous.replace(value.clone()) {
            assert_eq!(old, value);
        }
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(caps["periodic"]["symmetry"]["space_group_assignment"], true);
    assert_eq!(
        caps["periodic"]["symmetry"]["space_group"]["method"],
        hall::crystal::METHOD
    );
    assert_eq!(
        caps["periodic"]["symmetry"]["space_group"]["universal_basis_search"],
        false
    );
}
