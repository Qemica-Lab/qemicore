//! Original native stencil and lifetime regressions; no external oracle.
use super::*;
use crate::interaction::{InteractionSpec, PARSER_BYTES, load};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::{FrozenCoreSpec, JobSpec},
};
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub(in crate::interaction::nuclear_energy) fn request(
    method: &str,
    open: bool,
    provider: usize,
) -> JobSpec {
    let mut model = if provider == 0 {
        json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02})
    } else {
        json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if open {6} else {3},"max_iterations":0})
    };
    if provider == 2 {
        model["replacement_target_ha"] = json!(100.0);
    }
    JobSpec::from_json(&json!({
        "mol":{"geom":if open {"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8"} else {"He 0 0 0\nH 0 0 0.77"},"charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"interaction":model,"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn displaced(mol: &Molecule, index: usize, step: f64) -> Molecule {
    let mut moved = mol.clone();
    let p = &mut moved.atoms[index / 6].position;
    let delta = if index.is_multiple_of(2) { step } else { -step };
    match (index / 2) % 3 {
        0 => p.x += delta,
        1 => p.y += delta,
        _ => p.z += delta,
    }
    moved
}

fn geometry_bits(mol: &Molecule) -> Vec<(u32, [u64; 3])> {
    mol.atoms
        .iter()
        .map(|a| {
            (
                a.z,
                [a.position.x, a.position.y, a.position.z].map(f64::to_bits),
            )
        })
        .collect()
}

fn check_rows(input: &Input<'_>, journal: &Journal) {
    assert_eq!(
        journal.primary_request_hash,
        input.spec.content_hash().unwrap().to_hex()
    );
    assert_eq!(
        geometry_bits(&journal.primary_geometry),
        geometry_bits(&input.mol)
    );
    assert_eq!(journal.records.len(), 6 * input.mol.len());
    for (index, row) in journal.records.iter().enumerate() {
        let expected = displaced(&input.mol, index, journal.gradient.step);
        let p = &row.payload;
        assert_eq!(
            (p.atom, p.axis, p.positive),
            (index / 6, (index / 2) % 3, index.is_multiple_of(2))
        );
        assert_eq!(geometry_bits(&p.geometry), geometry_bits(&expected));
        assert!(p.source.properties.is_none());
        let ctx = Ctx::new();
        with_energy(&ctx, input, &expected, |s| {
            assert_eq!(&p.energy, s.energy);
            assert_eq!(p.energy.total.to_bits(), s.energy.total.to_bits());
            assert_eq!(p.correlation.as_ref(), s.correlation);
            assert_eq!(&p.diagnostics, s.diagnostics);
            assert_eq!(p.warnings.as_slice(), s.warnings);
            assert_eq!(p.source.as_ref(), s.source);
            assert_eq!(p.reference, s.reference);
            assert_eq!(p.density_hash, s.density_hash);
            Ok(())
        })
        .unwrap();
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            row.hash,
            digest::hash(&ctx, p, "retained-nuclear-displacement/1").unwrap()
        );
    }
    for (index, pair) in journal.records.chunks_exact(2).enumerate() {
        let expected = (pair[0].payload.energy.total - pair[1].payload.energy.total)
            / (2.0 * journal.gradient.step);
        assert_eq!(
            journal.gradient.components[index / 3][index % 3].to_bits(),
            expected.to_bits()
        );
    }
    assert_eq!(journal.hash, journal_hash(&Ctx::new(), journal).unwrap());
}

#[test]
fn complete_stencils_rebuild_actual_providers_and_differentiate_the_complete_energy() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("MP2", false),
            ("UHF", true),
            ("ROHF", true),
        ] {
            let ctx = Ctx::new();
            let input = load(&ctx, &request(method, open, provider)).unwrap();
            let owned = run(&ctx, &input, 0.001).unwrap();
            check_rows(&input, &owned.journal);
            if method == "MP2" {
                assert!(
                    owned
                        .journal
                        .records
                        .iter()
                        .all(|r| r.payload.energy.correlation.is_some())
                );
            }
            drop(owned);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn frozen_core_and_fno_remain_in_every_correlated_stencil_record() {
    for provider in 0..2 {
        let ctx = Ctx::new();
        let mut spec = request("MP2", false, provider);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.mol.charge = 0;
        spec.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        if let Some(InteractionSpec::Thc { rank, .. }) = &mut spec.engine.interaction {
            *rank = 28;
        }
        let input = load(&ctx, &spec).unwrap();
        let owned = run(&ctx, &input, 0.001).unwrap();
        check_rows(&input, &owned.journal);
        for row in &owned.journal.records {
            let c = row.payload.correlation.as_ref().unwrap();
            assert_eq!(c.frozen_core, 1);
            assert!(c.fno.is_some());
            assert!(row.payload.energy.correlation.unwrap().abs() > 1e-8);
        }
        assert!(
            owned.journal.records.chunks_exact(2).any(|pair| {
                let plus = &pair[0].payload.energy;
                let minus = &pair[1].payload.energy;
                (plus.total - minus.total).to_bits() != (plus.scf - minus.scf).to_bits()
            }),
            "the total-energy derivative must not silently become the SCF derivative"
        );
    }
}

struct Observe {
    root: Ctx,
    events: AtomicU64,
    components: AtomicU64,
    peak: AtomicU64,
    cancel_component: Option<(usize, usize)>,
}

impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.events.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
        }
        if let Detail::GradientComponent { atom, axis, .. } = event.detail {
            self.components.fetch_add(1, Ordering::Relaxed);
            if self.cancel_component == Some((atom, axis)) {
                self.root.cancel_token().cancel();
            }
        }
    }
}

fn observed(ctx: &Ctx, cancel: Option<(usize, usize)>) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        events: AtomicU64::new(0),
        components: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel_component: cancel,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn whole_stencil_admission_and_transferred_journal_keep_the_parent_funded() {
    let spec = request("RHF", false, 2);
    let price = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        quote(&ctx, &input).unwrap()
    };
    let total = PARSER_BYTES + price.retained + price.energy;
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, None);
        let input = load(&work, &spec).unwrap();
        let held = hold.then(|| ctx.reserve_memory(1).unwrap());
        let result = run(&work, &input, 0.001);
        if admitted {
            let owned = result.ok().unwrap();
            assert!(sink.events.load(Ordering::Relaxed) > 0);
            assert_eq!(sink.peak.load(Ordering::Relaxed), total);
            assert_eq!(ctx.memory().used(), PARSER_BYTES + price.retained);
            assert!(
                (serde_json::to_vec(&owned.journal.records).unwrap().len() as u64) < price.retained
            );
            drop(input);
            assert_eq!(ctx.memory().used(), price.retained);
            assert_eq!(owned.journal.records.len(), 12);
            drop(owned);
            assert_eq!(ctx.memory().used(), 0);
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.events.load(Ordering::Relaxed), 0);
            drop(held);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn invalid_stencils_and_automatic_families_do_not_start_scf_or_leak_admission() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, None);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    for step in [
        0.0,
        -0.001,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ] {
        assert_eq!(
            run(&work, &input, step).err().unwrap().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
    drop(input);
    let mut spec = request("RHF", false, 0);
    spec.task.prop = "resource".into();
    spec.engine.interaction = Some(serde_json::from_value(json!({
        "kind":"automatic", "family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,
        "objective":"logical_toffolis","candidates":[{"kind":"spectral","spectral_threshold":0.02}]}
    })).unwrap());
    let input = load(&work, &spec).unwrap();
    assert_eq!(
        run(&work, &input, 0.001).err().unwrap().code(),
        "INVALID_INPUT"
    );
    assert_eq!(sink.events.load(Ordering::Relaxed), 0);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_and_native_failure_discard_partial_journals_and_all_child_quotas() {
    for component in [(0, 0), (1, 2)] {
        let ctx = Ctx::new();
        let (work, sink) = observed(&ctx, Some(component));
        let input = load(&work, &request("RHF", false, 0)).unwrap();
        assert_eq!(run(&work, &input, 0.001).err().unwrap().code(), "CANCELLED");
        assert!(sink.events.load(Ordering::Relaxed) > 0);
        assert_eq!(
            sink.components.load(Ordering::Relaxed),
            if component == (0, 0) { 1 } else { 6 }
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.engine.max_iterations = Some(1);
    let input = load(&ctx, &spec).unwrap();
    let expected =
        with_energy(&ctx, &input, &displaced(&input.mol, 0, 0.001), |_| Ok(())).unwrap_err();
    assert_eq!(
        run(&ctx, &input, 0.001).err().unwrap().code(),
        expected.code()
    );
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx, &input, 0.001).err().unwrap().code(), "CANCELLED");
    drop(input);
    assert_eq!(ctx.memory().used(), 0);

    // Four energies have succeeded when the fifth displacement makes the two
    // nuclei coincide. A real late native refusal must discard those records.
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, None);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    let step = input.mol.atoms[1].position.z;
    let error = run(&work, &input, step).err().unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("coincident"));
    assert_eq!(sink.components.load(Ordering::Relaxed), 2);
    assert!(sink.events.load(Ordering::Relaxed) > 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bindings_include_displaced_payload_order_step_gradient_and_primary_identity() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("MP2", false, 2)).unwrap();
    let mut owned = run(&ctx, &input, 0.001).unwrap();
    let j = &mut owned.journal;
    let original = j.hash.clone();
    let row = &mut j.records[0];
    let old = row.payload.energy.total;
    row.payload.energy.total += 0.125;
    let changed = digest::hash(&ctx, &row.payload, "retained-nuclear-displacement/1").unwrap();
    assert_ne!(row.hash, changed);
    row.hash = changed;
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    j.records[0].payload.energy.total = old;
    j.records[0].hash = digest::hash(
        &ctx,
        &j.records[0].payload,
        "retained-nuclear-displacement/1",
    )
    .unwrap();
    assert_eq!(journal_hash(&ctx, j).unwrap(), original);
    j.records.swap(0, 1);
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    j.records.swap(0, 1);
    j.gradient.step *= 2.0;
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    j.gradient.step /= 2.0;
    let old_component = j.gradient.components[0][0];
    j.gradient.components[0][0] += 1.0;
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    j.gradient.components[0][0] = old_component;
    j.primary_request_hash.push('0');
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    j.primary_request_hash.pop();
    j.primary_geometry.atoms[0].position.x += 0.01;
    assert_ne!(journal_hash(&ctx, j).unwrap(), original);
    // These are content bindings, not a native cache audit: a caller can rebind
    // a changed payload. Public dispatch must implement independent replay.
}

#[test]
fn complete_native_journals_and_gradient_bits_are_thread_independent() {
    let mut previous = None;
    for threads in [1, 3] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                let owned = run(&ctx, &input, 0.001).unwrap();
                let j = &owned.journal;
                (
                    j.hash.clone(),
                    serde_json::to_value(&j.records).unwrap(),
                    j.gradient
                        .components
                        .iter()
                        .map(|v| v.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                )
            });
        if let Some(old) = &previous {
            assert_eq!(old, &actual);
        }
        previous = Some(actual);
    }
}
