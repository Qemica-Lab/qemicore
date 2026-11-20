//! Reference-axis fallback, aggregate budgets and additive/cached frame metadata.
use super::*;
use qemicore_common::schema::{cell::ConventionalCellResult, space_group::SpaceGroupResult};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn basis_document(index: u16) -> Value {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let entry = groups.entry(index).unwrap();
    let orbit = |seed: [i32; 3]| -> BTreeSet<[i32; 3]> {
        entry
            .operations()
            .iter()
            .map(|op| {
                std::array::from_fn(|i| {
                    ((0..3).map(|j| op.rotation[i][j] * seed[j]).sum::<i32>()
                        + op.translation_twelfths[i] * 1009)
                        .rem_euclid(12 * 1009)
                })
            })
            .collect()
    };
    let h = orbit([137 * 12, 271 * 12, 419 * 12]);
    let o = orbit([0; 3]);
    let mut geom = format!(
        "reference axes\n1\n3 0 0\n0 3 0\n0 0 3\nH O\n{} {}\nDirect\n",
        h.len(),
        o.len()
    );
    for p in h.iter().chain(&o) {
        let p = p.map(|v| f64::from(v) / (12. * 1009.));
        writeln!(geom, "{:.17} {:.17} {:.17}", p[0], p[1], p[2]).unwrap();
    }
    let mut charges = vec![1.; h.len()];
    charges.extend(vec![-(h.len() as f64) / o.len() as f64; o.len()]);
    let mut value = assignment_document();
    value["mol"]["geom"] = json!(geom);
    value["cell"]["charges_e"] = json!(charges);
    value
}

fn check_reference(sg: &SpaceGroupResult, source: &ConventionalCellResult) {
    let p = sg.reference_basis_transform;
    assert_ne!(p, symmetry::Operation::IDENTITY.rotation);
    assert!((2..=24).contains(&sg.work.basis_trials.unwrap()));
    assert_eq!(sg.source_conventional_hash, source.crystal_hash);
    for (i, row) in p.iter().enumerate() {
        assert_eq!(row.iter().filter(|&&v| v != 0).count(), 1);
        let (axis, &sign) = row.iter().enumerate().find(|(_, v)| **v != 0).unwrap();
        assert!(sign == 1 || sign == -1);
        for j in 0..3 {
            assert_eq!(
                sg.vectors_bohr[i][j].as_bohr().to_bits(),
                (f64::from(sign) * source.vectors_bohr[axis][j].as_bohr()).to_bits()
            );
        }
        for (a, b) in sg.sites.iter().zip(&source.sites) {
            assert_eq!(a.z, b.z);
            assert_eq!(
                a.fractional[i].to_bits(),
                (f64::from(sign) * b.fractional[axis] - sg.selected.origin[i]).to_bits()
            );
        }
    }
    for (i, label) in sg.wyckoff.iter().enumerate() {
        assert_eq!(label.source, source.sources[i]);
    }
    let ctx = Ctx::new();
    let crystal = Crystal::new(
        &ctx,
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
    let operations: Vec<_> = sg
        .operations
        .iter()
        .map(|o| symmetry::Operation {
            rotation: o.rotation,
            translation: o.translation,
        })
        .collect();
    qemicore_pbc::point_group::classify(&ctx, &crystal, &operations, Length::bohr(1e-9)).unwrap();
    assert_eq!(
        sg.crystal_hash,
        crystal.content_hash(&ctx).unwrap().to_string()
    );
}

#[test]
fn reference_basis_fallback_preserves_original_and_conventional_ewald_frames() {
    let value = basis_document(501);
    let mut ordinary = value.clone();
    ordinary["cell"]["symmetry"]
        .as_object_mut()
        .unwrap()
        .remove("space_group");
    let baseline = run(&ordinary);
    let mut previous = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&value));
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let cell = result.cell.as_ref().unwrap();
        let diagnostic = cell.symmetry.as_ref().unwrap();
        let sg = diagnostic.space_group.as_ref().unwrap();
        assert_eq!(sg.international_number, 205);
        assert_eq!(sg.selected.hall_index, 501);
        check_reference(sg, diagnostic.conventional.as_ref().unwrap());
        let original = baseline.cell.as_ref().unwrap();
        assert_eq!(cell.ewald, original.ewald);
        assert_eq!(cell.sites, original.sites);
        assert_eq!(
            diagnostic.primitive,
            original.symmetry.as_ref().unwrap().primitive
        );
        assert_eq!(
            diagnostic.conventional,
            original.symmetry.as_ref().unwrap().conventional
        );
        assert_eq!(
            result.energy.total.to_bits(),
            baseline.energy.total.to_bits()
        );
        assert_eq!(result.unc, baseline.unc);
        let rendered = serde_json::to_string(cell).unwrap();
        if let Some(old) = previous.replace(rendered.clone()) {
            assert_eq!(old, rendered);
        }
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("f_reference = P*f_conventional - origin"));
    }
}

#[test]
fn reference_basis_cache_refresh_and_aggregate_origin_limits_are_not_per_attempt() {
    let mut value = basis_document(501);
    let s = spec(&value);
    let fresh = run(&value);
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
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..3 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        let a = &mut old["cell"]["symmetry"]["space_group"];
        match mutation {
            0 => a["reference_basis_transform"] = json!(symmetry::Operation::IDENTITY.rotation),
            1 => a["work"]["basis_trials"] = json!(1),
            _ => {
                a["method"] = json!("native-conventional-hall-assignment/1");
                a.as_object_mut()
                    .unwrap()
                    .remove("reference_basis_transform");
                a["work"].as_object_mut().unwrap().remove("basis_trials");
            }
        }
        let old: CalcResult = serde_json::from_value(old).unwrap();
        if mutation == 2 {
            let a = old
                .cell
                .as_ref()
                .unwrap()
                .symmetry
                .as_ref()
                .unwrap()
                .space_group
                .as_ref()
                .unwrap();
            assert_eq!(
                a.reference_basis_transform,
                symmetry::Operation::IDENTITY.rotation
            );
            assert_eq!(a.work.basis_trials, None);
        }
        store.record(&key, &old, None).unwrap();
        let result = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(result.cell, fresh.cell);
    }
    assert!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for (field, count) in [
        ("max_origin_candidates", sg.work.origin_candidates),
        ("max_origin_pair_tests", sg.work.origin_pair_tests),
    ] {
        value["cell"]["symmetry"]["space_group"][field] = json!(count);
    }
    let exact = run(&value);
    assert_eq!(exact.status, Status::Warn);
    assert_eq!(
        exact.cell.unwrap().symmetry.unwrap().space_group.as_ref(),
        Some(sg)
    );
    for (field, count) in [
        ("max_origin_candidates", sg.work.origin_candidates),
        ("max_origin_pair_tests", sg.work.origin_pair_tests),
    ] {
        let mut short = value.clone();
        short["cell"]["symmetry"]["space_group"][field] = json!(count - 1);
        let result = run(&short);
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "UNSUPPORTED");
        assert!(result.cell.unwrap().symmetry.is_none());
    }
}

#[test]
fn requested_monoclinic_axis_setting_is_honored_outside_the_initial_basis() {
    let mut value = basis_document(3);
    for index in [4, 5] {
        value["cell"]["symmetry"]["space_group"]["preferred_hall_index"] = json!(index);
        let result = run(&value);
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let diagnostic = result.cell.unwrap().symmetry.unwrap();
        let sg = diagnostic.space_group.as_ref().unwrap();
        assert_eq!(sg.international_number, 3);
        assert_eq!(sg.selected.hall_index, index);
        check_reference(sg, diagnostic.conventional.as_ref().unwrap());
    }
}
