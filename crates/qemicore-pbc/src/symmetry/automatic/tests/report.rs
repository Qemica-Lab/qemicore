use super::*;
use qemicore_common::{
    ctx::MemoryBudget,
    schema::automatic_symmetry::{Spec, report as doc},
};
use qemicore_tensor::workspace::Reservation;

mod history;
mod storage;

fn spec() -> Spec {
    Spec {
        workspace_bytes: 1 << 30,
        policy: wire::original_policy(),
    }
}

fn parent(source: &Crystal, spec: &Spec) -> Ctx {
    Ctx::new().with_memory_limit(
        memory_plan(source.sites().len(), spec)
            .unwrap()
            .required_bytes,
    )
}

fn reconstruct(geometry: &doc::Geometry) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(geometry.vectors_bohr).unwrap(),
        geometry.periodic,
        geometry
            .sites
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn owned_report_keeps_complete_native_history_and_selected_representation_without_changing_source()
{
    let source = small([true; 3]);
    let spec = spec();
    let ctx = parent(&source, &spec);
    let before = source.content_hash(&ctx).unwrap();
    let report = run_report(&ctx, &source, &spec).unwrap();
    assert_eq!(report.document().schema, doc::SCHEMA);
    assert_eq!(report.document().method, METHOD);
    assert_eq!(report.document().settings, spec.policy.into());
    assert_eq!(report.document().source_crystal_hash, before.to_hex());
    assert_eq!(source.content_hash(&ctx).unwrap(), before);
    let independent = Ctx::new();
    run(&independent, &source, SETTINGS, &LIMITS, |selected| {
        history::assert_same(&independent, report.document(), selected);
        Ok(())
    })
    .unwrap();
    let doc::Decision::Selected { witness } = &report.document().decision else {
        panic!("native selection");
    };
    for geometry in [&witness.fitted_source, &witness.supplied_primitive] {
        assert_eq!(
            reconstruct(geometry).content_hash(&ctx).unwrap().to_hex(),
            geometry.crystal_hash
        );
    }
    assert_eq!(
        witness.operation_geometry_hash,
        witness.supplied_primitive.crystal_hash
    );
    assert_eq!(
        witness.operation_basis,
        doc::OperationBasis::SelectedSuppliedPrimitive
    );
    assert_eq!(witness.fractional_corrections.len(), source.sites().len());
    assert_eq!(witness.frame.mapping.len(), source.sites().len());
    assert_eq!(witness.frame.images.len(), source.sites().len());
    let text = report.to_json().unwrap();
    assert_eq!(
        serde_json::from_str::<doc::Report>(&text).unwrap(),
        *report.document()
    );
    assert_eq!(
        report.content_hash().unwrap(),
        qemicore_common::hash::content_hash(report.document(), doc::SCHEMA).unwrap()
    );
    assert_eq!(ctx.memory().used(), report.memory_plan().retained_bytes);
    drop(report);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn report_and_scientific_hash_are_identical_at_one_two_eight_threads_and_different_workspace_quotas()
 {
    let source = small([true; 3]);
    let mut expected = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for quota in [1 << 29, 1 << 30] {
            let spec = Spec {
                workspace_bytes: quota,
                ..spec()
            };
            let ctx = parent(&source, &spec);
            let actual = pool.install(|| {
                let report = run_report(&ctx, &source, &spec).unwrap();
                (report.to_json().unwrap(), report.content_hash().unwrap())
            });
            if let Some(expected) = &expected {
                assert_eq!(&actual, expected);
            } else {
                expected = Some(actual);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn selected_primitive_operations_can_be_nonintegral_in_the_unchanged_original_basis() {
    let source = Crystal::new(
        &Ctx::new(),
        Lattice::new([[2., 0., 0.], [0., 1., 0.], [0., 0., 3.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.5, 0., 0.],
            },
        ],
    )
    .unwrap();
    let spec = spec();
    let ctx = parent(&source, &spec);
    let original = source.content_hash(&ctx).unwrap();
    let report = run_report(&ctx, &source, &spec).unwrap();
    let doc::Decision::Selected { witness } = &report.document().decision else {
        panic!("tetragonal primitive selection");
    };
    assert_eq!(witness.frame.basis.multiplicity, 2);
    assert_eq!(
        witness.frame.basis.coordinate_transform,
        [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    );
    // A^-1 R A has a half-integer (0,1) entry for these primitive rotations.
    // They therefore cannot be placed in an original-cell integer-rotation field.
    assert!(
        witness
            .operations
            .iter()
            .any(|op| op.rotation[0][1].unsigned_abs() == 1)
    );
    assert_eq!(witness.supplied_primitive.sites.len(), 1);
    assert_eq!(witness.fitted_source.sites.len(), 2);
    assert_eq!(
        witness.operation_basis,
        doc::OperationBasis::SelectedSuppliedPrimitive
    );
    assert_eq!(
        witness.operation_geometry_hash,
        witness.supplied_primitive.crystal_hash
    );
    assert_eq!(source.content_hash(&ctx).unwrap(), original);
}

#[test]
fn owned_unresolved_decision_retains_witnessed_lower_groups_without_geometry_fallback() {
    let positions = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    let source = Crystal::new(
        &Ctx::new(),
        Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        positions
            .into_iter()
            .enumerate()
            .map(|(i, mut fractional)| {
                fractional[0] += if i < 4 { 0.01 } else { -0.01 };
                Site {
                    z: if i < 2 {
                        1
                    } else if i < 4 {
                        2
                    } else {
                        3
                    },
                    fractional,
                }
            })
            .collect(),
    )
    .unwrap();
    let mut spec = spec();
    spec.policy.max_principal_strain = 0.01;
    spec.policy.max_site_displacement_bohr = Length::bohr(0.012);
    spec.policy.fitting.iterations_per_group = 1;
    let ctx = parent(&source, &spec);
    let report = run_report(&ctx, &source, &spec).unwrap();
    assert_eq!(report.document().decision, doc::Decision::Unresolved);
    assert!(report.document().candidates.iter().any(|c| c.witnessed));
    assert!(
        report
            .document()
            .frontier
            .iter()
            .any(|&i| !report.document().candidates[usize::try_from(i).unwrap()].witnessed)
    );
    let (settings, limits) = controls(&spec.policy).unwrap();
    let independent = Ctx::new();
    run(&independent, &source, settings, &limits, |selected| {
        history::assert_same(&independent, report.document(), selected);
        Ok(())
    })
    .unwrap();
    let value: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
    assert_eq!(
        value["decision"],
        serde_json::json!({"status":"unresolved"})
    );
    drop(report);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn owned_recovered_targets_preserve_original_iteration_exhaustion_and_every_donor_check() {
    let mut sites = Vec::new();
    for (orbit, seed) in [0.07, -0.07, 0.14, -0.14].into_iter().enumerate() {
        for image in 0..3 {
            let error =
                0.001 * if image == 0 { -1. } else { 1. } * if orbit < 2 { 1. } else { -1. };
            sites.push(Site {
                z: if orbit < 2 { 1 } else { 2 },
                fractional: [seed + f64::from(image) / 3. + error, 0., 0.],
            });
        }
    }
    let source = Crystal::new(
        &Ctx::new(),
        Lattice::new([[1., 0., 0.], [0.23, 2., 0.], [0.17, 0.31, 4.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap();
    let mut spec = spec();
    spec.policy.max_principal_strain = 1e-6;
    spec.policy.max_site_displacement_bohr = Length::bohr(0.00101);
    spec.policy.validation_tolerance_bohr = Length::bohr(1e-8);
    spec.policy.fitting.iterations_per_group = 1;
    let ctx = parent(&source, &spec);
    let report = run_report(&ctx, &source, &spec).unwrap();
    let mut recovered = 0;
    for candidate in &report.document().candidates {
        let frame = &report.document().frames[usize::try_from(candidate.index.frame).unwrap()];
        let doc::FrameOutcome::Groups { groups, .. } = &frame.outcome else {
            panic!("faithful frame");
        };
        let group = &groups[usize::try_from(candidate.index.group).unwrap()];
        if candidate.witnessed
            && matches!(group.fit, doc::FitOutcome::Unresolved { iterations: 1, .. })
        {
            recovered += 1;
            let doc::CrossEvidence::Checks { checks, .. } = &group.cross_validation else {
                panic!("faithful target");
            };
            assert_eq!(checks.len(), report.document().donors.len());
            assert!(
                checks
                    .iter()
                    .any(|c| matches!(c, doc::Check::Validated { .. }))
            );
        }
    }
    assert!(recovered > 0);
    let (settings, limits) = controls(&spec.policy).unwrap();
    let independent = Ctx::new();
    run(&independent, &source, settings, &limits, |selected| {
        history::assert_same(&independent, report.document(), selected);
        Ok(())
    })
    .unwrap();
}

#[test]
fn invalid_controls_nonbulk_source_and_workspace_exhaustion_return_no_retained_report() {
    let source = small([true; 3]);
    let mut input = spec();
    for zero in [0, 1, 2] {
        let mut invalid = input;
        match zero {
            0 => invalid.workspace_bytes = 0,
            1 => invalid.policy.fitting.max_groups = 0,
            _ => invalid.policy.validation_tolerance_bohr = Length::bohr(0.),
        }
        let ctx = Ctx::new();
        assert!(run_report(&ctx, &source, &invalid).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = parent(&source, &input);
    assert!(run_report(&ctx, &small([true, true, false]), &input).is_err());
    assert_eq!(ctx.memory().used(), 0);
    input.workspace_bytes = 1;
    assert_eq!(
        run_report(&ctx, &source, &input).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    input = spec();
    input.policy.translations.site_pairs = 1;
    assert!(run_report(&ctx, &source, &input).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelAt {
    parent: Ctx,
    stage: u64,
    peak: Arc<AtomicUsize>,
}
impl ProgressSink for CancelAt {
    fn emit(&self, p: &Progress) {
        if p.stage.strip_prefix(self.parent.scope()) == Some("/symmetry/automatic") {
            self.peak.fetch_max(
                usize::try_from(self.parent.memory().used()).unwrap(),
                Ordering::SeqCst,
            );
            if p.iteration == Some(self.stage) {
                self.parent.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn report_cancellation_at_entry_all_stages_and_after_copy_releases_every_charge() {
    let source = small([true; 3]);
    let spec = spec();
    let memory = memory_plan(source.sites().len(), &spec).unwrap();
    for stage in 0..=7 {
        let ctx = Ctx::new().with_memory_limit(memory.required_bytes + MemoryBudget::THRESHOLD);
        let caller = Reservation::new(&ctx, MemoryBudget::THRESHOLD).unwrap();
        let peak = Arc::new(AtomicUsize::new(0));
        let running = ctx.clone().with_progress(Arc::new(CancelAt {
            parent: ctx.clone(),
            stage,
            peak: peak.clone(),
        }));
        if stage == 0 {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            run_report(&running, &source, &spec).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), caller.bytes());
        if stage > 0 {
            assert_eq!(
                u64::try_from(peak.load(Ordering::SeqCst)).unwrap(),
                caller.bytes() + memory.retained_bytes + spec.workspace_bytes
            );
        }
        drop(caller);
        assert_eq!(ctx.memory().used(), 0);
    }
}
