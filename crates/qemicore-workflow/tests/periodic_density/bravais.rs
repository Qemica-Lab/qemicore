//! Native supplied-state skew/rotated cells; analytic fixtures, not charge calibration.
use super::*;
use qemicore_common::units::Energy;
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_tensor::basis::Basis;

fn request(vectors: [[f64; 3]; 3], converged: bool, interference: bool) -> Value {
    let mut v = value();
    let geom = format!(
        "Bravais\n{}\n{} {} {}\n{} {} {}\n{} {} {}\nH\n1\nDirect\n0 0 0\n",
        Length::bohr(1.).as_angstrom(),
        vectors[0][0],
        vectors[0][1],
        vectors[0][2],
        vectors[1][0],
        vectors[1][1],
        vectors[1][2],
        vectors[2][0],
        vectors[2][1],
        vectors[2][2]
    );
    let ctx = Ctx::new();
    let lattice = Lattice::new(vectors.map(|p| p.map(Length::bohr))).unwrap();
    let cutoff = if interference { 2.0 } else { 0. };
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(cutoff)).unwrap();
    let n = waves.dimension();
    let mut matrix = vec![[0., 0.]; n * n];
    let gamma = waves.modes().iter().position(|&m| m == [0; 3]).unwrap();
    matrix[gamma + n * gamma] = [2., 0.];
    if interference {
        assert!(n > 1);
        let j = (gamma + 1) % n;
        matrix[j + n * j] = [0.5, 0.];
        matrix[j + n * gamma] = [0., 1.];
        matrix[gamma + n * j] = [0., -1.];
    }
    v["mol"]["geom"] = json!(geom);
    v["cell"]["charges_e"] = json!([3.]);
    v["cell"]["bader"]["modes"] = json!(waves.modes());
    v["cell"]["bader"]["cutoff"] = json!(cutoff);
    v["cell"]["bader"]["density"] = json!({"kind":"total","matrix":matrix});
    v["cell"]["bader"]["counts"] = json!([4, 4, 4]);
    v["cell"]["bader"]["association_radius"] = json!(100.);
    if converged {
        v["cell"]["bader"]["convergence"] = json!({"population_tolerance":1e-10,"count_tolerance":1e-10,"volume_tolerance_bohr3":1e-10,"max_rounds":2,"consecutive_rounds":2});
    }
    v
}

#[test]
fn skew_rotated_left_handed_jobs_keep_actual_geometry_and_legacy_omission() {
    for vectors in [
        [[4., 0., 0.], [1., 4., 0.], [0.5, 0.7, 4.]],
        [[0., 4., 4.], [4., 0., 4.], [4., 4., 0.]],
        [[0., 4., 0.], [-4., 0., 0.], [0., 0., 4.]],
    ] {
        for interference in [false, true] {
            let s = spec(&request(vectors, false, interference));
            let r = run(&s);
            assert!(r.energy.total.is_nan() && !r.diag.converged);
            let b = r.cell.as_ref().unwrap().bader.as_ref().unwrap();
            assert!(b.method.contains("bravais"));
            assert!(b.population_method.contains("bravais"));
            let g = b.bravais.as_ref().unwrap();
            for (a, v) in vectors.iter().enumerate() {
                for (axis, &x) in v.iter().enumerate() {
                    near(g.cell_vectors_bohr[a][axis].as_bohr(), x);
                    near(g.steps_bohr[a][axis].as_bohr() * 4., x);
                }
            }
            near(b.electrons, if interference { 2.5 } else { 2. });
            near(b.electron_difference, 0.);
            near(b.partition_difference, 0.);
            assert!(g.sample_diagnostics.metric_residual < 1e-9);
            if !interference {
                near(b.charges_e[0].unwrap(), 1.);
                assert_eq!(b.basins.len(), 1);
            }
            let json = r.to_json().unwrap();
            assert_eq!(
                snapshot(&CalcResult::from_json(&json).unwrap()),
                snapshot(&r)
            );
            assert_eq!(
                canonical_spec(&s).unwrap(),
                JobSpec::from_toml(&canonical_spec(&s).unwrap().to_toml().unwrap()).unwrap()
            );
        }
    }
    let old = serde_json::to_value(run(&spec(&value()))).unwrap();
    assert!(old["cell"]["bader"].get("bravais").is_none());
    assert_eq!(
        old["cell"]["bader"]["population_method"],
        "periodic-density-sites-orthogonal/1"
    );
}

#[test]
fn bravais_phase_history_cache_geometry_corruption_and_exact_funding() {
    let s = spec(&request(
        [[4., 0., 0.], [1., 4., 0.], [0.5, 0.7, 4.]],
        true,
        false,
    ));
    let ctx = context(&s);
    let fresh = execute(&ctx, &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let b = fresh.cell.as_ref().unwrap().bader.as_ref().unwrap();
    let c = b.convergence.as_ref().unwrap();
    assert!(c.method.contains("bravais"));
    assert_eq!(
        c.stop,
        qemicore_common::schema::periodic_bader::convergence::Stop::Converged
    );
    assert_eq!(b.counts, [16; 3]);
    for h in &c.history {
        for sample in &h.samples {
            assert!(sample.steps.is_some());
            near(sample.electron_difference, 0.);
            near(sample.charges[0].unwrap(), 1.);
        }
    }
    let key = CacheKey::of(&s).unwrap();
    for (pointer, replacement) in [
        ("/cell/bader/bravais/steps_bohr/0/0", json!(42.)),
        ("/cell/bader/bravais/faces/0/area_bohr2", json!(42.)),
        ("/cell/bader/bravais/association_method", json!("wrong")),
        (
            "/cell/bader/convergence/history/0/samples/0/steps/1/0",
            json!(42.),
        ),
    ] {
        let mut value = serde_json::to_value(&fresh).unwrap();
        *value.pointer_mut(pointer).unwrap() = replacement;
        let corrupt = serde_json::from_value(value).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let checked =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(checked.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(
            snapshot(&store.lookup(&key).unwrap().unwrap()),
            snapshot(&corrupt)
        );
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(snapshot(&repaired), snapshot(&fresh));
        let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(ctx.memory().used(), 0);
    }
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(execute(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    assert_eq!(
        execute(&Ctx::new().with_memory_limit(ctx.memory().limit() - 1), &s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let live = ctx
        .child("run")
        .with_progress(Arc::new(Cancel(ctx.child("cancel"), "voronoi")));
    match execute(&live, &s) {
        Err(e) => assert_eq!(e.code(), "CANCELLED"),
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert!(r.cell.is_none_or(|c| c.bader.is_none()));
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bravais_public_population_and_geometry_bits_are_worker_identical() {
    let s = spec(&request(
        [[4., 0., 0.], [1., 4., 0.], [0.5, 0.7, 4.]],
        false,
        true,
    ));
    let mut expected = None;
    for workers in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| snapshot(&run(&s)));
        if let Some(previous) = &expected {
            assert_eq!(&actual, previous);
        } else {
            expected = Some(actual);
        }
    }
}

#[test]
fn published_skew_interference_example_has_the_stated_native_result() {
    let s = JobSpec::from_toml(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../doc/examples/periodic-density-skew.toml"
    )))
    .unwrap();
    let r = run(&s);
    let b = r.cell.as_ref().unwrap().bader.as_ref().unwrap();
    assert!(b.bravais.is_some());
    assert_eq!(b.basins.len(), 2);
    near(b.electrons, 1.25);
    near(b.unassigned_electrons, 0.);
    for q in &b.charges_e {
        near(q.unwrap(), 0.375);
    }
    for basin in &b.basins {
        near(basin.electrons, 0.625);
    }
    assert_eq!(
        b.convergence.as_ref().unwrap().stop,
        qemicore_common::schema::periodic_bader::convergence::Stop::Converged
    );
    assert!(
        qemicore_common::report::markdown::render(&r)
            .unwrap()
            .contains("Bravais Voronoi geometry")
    );
}
