//! Native ordinary isotope spectra: reference reuse, complete modes and cache replay.
#![allow(clippy::float_cmp)] // Exact native replay and serialized-bit regression contract.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;

#[path = "isotope_spectrum_jobs/raman.rs"]
mod raman;
#[path = "isotope_spectrum_jobs/thermo.rs"]
mod thermo;

fn job() -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":"He 0 0 0\nH 0.8 0.1 -0.05","charge":1},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"frequencies"},
            "engine":{"hessian_response":"analytic", "isotope_spectrum":{
                "max_isotopologues":4,"max_mode_work":864}}
        })
        .to_string(),
    )
    .unwrap()
}

fn check(result: &CalcResult, spec: &JobSpec) {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let parent = result.freq_analytic.as_ref().unwrap();
    let spectrum = parent.isotope_spectrum.as_ref().unwrap();
    assert_eq!(parent.scf_evaluations, 1);
    assert_eq!(spectrum.additional_scf_evaluations, 0);
    assert_eq!(
        spectrum.reference_energy_hartree.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(spectrum.primary_frequency_algorithm, parent.algorithm);
    assert_eq!(spectrum.components.len(), 4);
    assert_eq!(spectrum.cartesian_responses.len(), 6);
    assert_eq!(spectrum.mode_work, 864);
    assert!((spectrum.total_probability - 1.).abs() < 1e-14);
    for (i, response) in spectrum.cartesian_responses.iter().enumerate() {
        assert_eq!(
            response.dipole_derivative_au,
            spectrum.dipole_gradient_au[i / 3][i % 3]
        );
        assert!(
            (response.energy_derivative - parent.gradient_hartree_per_bohr[i / 3][i % 3]).abs()
                < 1e-10
        );
        assert!(response.relative_residual <= parent.response_tolerance);
    }
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let h = &parent.hessian_hartree_per_bohr2;
    let matrix = qemicore_tensor::dense::Matrix::from_col_major(
        6,
        6,
        (0..6)
            .flat_map(|col| (0..6).map(move |row| h[row][col]))
            .collect(),
    )
    .unwrap();
    let ctx = Ctx::new();
    for c in &spectrum.components {
        for (i, &mass) in c.normal_modes.masses_u.iter().enumerate() {
            assert_eq!(
                mass,
                qemicore_mol::isotope::lookup(mol.atoms[i].z, c.mass_numbers[i])
                    .unwrap()
                    .mass_u
            );
        }
        let modes = qemicore_opt::vibrations::run_with_masses(
            &ctx,
            &mol,
            &matrix,
            &c.normal_modes.masses_u,
        )
        .unwrap();
        assert_eq!(modes.wavenumbers, c.wavenumbers_cm1);
        for (mode, stored) in modes.normal_modes.iter().zip(&c.normal_modes.modes) {
            assert_eq!(mode.displacements, stored.displacements);
        }
    }
    for stick in &spectrum.sticks {
        let component = &spectrum.components[stick.isotopologue];
        assert_eq!(stick.wavenumber_cm1, component.wavenumbers_cm1[stick.mode]);
        assert_eq!(
            Some(stick.intensity_km_mol),
            component.intensities_km_mol[stick.mode]
        );
        assert_eq!(
            stick.weighted_intensity_km_mol,
            component.probability * stick.intensity_km_mol
        );
    }
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Complete isotope-resolved harmonic IR"));
    assert!(report.contains("not mixture thermochemistry"));
    assert!(report.contains("CC-BY-3.0"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .freq_analytic,
        result.freq_analytic
    );
}

#[test]
fn shared_primary_reference_and_individual_mass_parity_for_all_families() {
    for family in ["RHF", "UHF", "ROHF", "RKS", "UKS"] {
        let mut spec = job();
        if matches!(family, "UHF" | "ROHF" | "UKS") {
            spec.mol.geom = "H 0 0 0\nH 0.9 0.1 -0.05".into();
            spec.mol.mult = 2;
            spec.method.method = if family == "ROHF" { "ROHF" } else { "UHF" }.into();
        }
        if family.ends_with("KS") {
            spec.method.functional = "SVWN".into();
            spec.engine.grid = Some(
                serde_json::from_value(json!({"radial":24,"angular_degree":11,"prune":false}))
                    .unwrap(),
            );
        }
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = execute(&ctx, &spec).unwrap();
        check(&result, &spec);
        assert_eq!(result.freq_analytic.as_ref().unwrap().reference, family);
        assert_eq!(ctx.memory().used(), 0);
        let mut legacy = spec;
        legacy.engine.isotope_spectrum = None;
        let old = execute(&Ctx::new(), &legacy).unwrap();
        let mut stripped = result.freq_analytic.unwrap();
        stripped.isotope_spectrum = None;
        assert_eq!(Some(stripped), old.freq_analytic);
        assert_eq!(result.energy.total.to_bits(), old.energy.total.to_bits());
    }
}

#[test]
fn full_fresh_cache_replay_repairs_source_derivative_mode_and_band_corruption() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    check(&fresh, &spec);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    let key = CacheKey::of(&spec).unwrap();
    for pointer in [
        "/mass_source/data_sha256",
        "/elements/0/choices/0/probability",
        "/dipole_gradient_au/0/0/0",
        "/cartesian_responses/0/relative_residual",
        "/components/0/normal_modes/masses_u/0",
        "/components/0/wavenumbers_cm1/0",
        "/sticks/0/weighted_intensity_km_mol",
    ] {
        let mut wire = serde_json::to_value(&fresh).unwrap();
        let target = wire
            .pointer_mut(&format!("/freq_analytic/isotope_spectrum{pointer}"))
            .unwrap();
        *target = target
            .as_f64()
            .map_or_else(|| json!("corrupted"), |x| json!(x + 0.01));
        let bad = CalcResult::from_json(&wire.to_string()).unwrap();
        store.record(&key, &bad, None).unwrap();
        let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached, "{pointer}");
        assert_eq!(repaired.freq_analytic, fresh.freq_analytic, "{pointer}");
        assert_eq!(ctx.memory().used(), 0);
    }
    // Full sampled audits have their own retained-document overhead beyond the
    // ordinary job/cache plan. Exercise that opt-in path with its own budget.
    let audit_ctx = Ctx::new();
    let mut audit_store = SqliteStore::in_memory().unwrap();
    execute_cached(&audit_ctx, &spec, Some(&mut audit_store)).unwrap();
    let audited =
        execute_cached_verified(&audit_ctx, &spec, &mut audit_store, Verification::default())
            .unwrap();
    check(&audited, &spec);
    assert!(!audited.run.cached);
    assert_eq!(
        serde_json::to_value(audited.cache_audit.unwrap()).unwrap()["outcome"],
        "matched"
    );
    assert_eq!(audit_ctx.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn retained_cartesian_dipoles_match_independently_reconverged_displacements() {
    use qemicore_basis::BasisSet;
    use qemicore_mol::Point;
    use qemicore_scf::cphf::directional::molecular;
    let spec = job();
    let result = execute(&Ctx::new(), &spec).unwrap();
    let spectrum = result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_spectrum
        .as_ref()
        .unwrap();
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let ctx = Ctx::new();
    for coordinate in 0..6 {
        for step in [1e-4, 5e-5] {
            let displaced = |delta| {
                let mut displaced = mol.clone();
                let r = displaced.atoms[coordinate / 3].position;
                let mut xyz = [r.x, r.y, r.z];
                xyz[coordinate % 3] += delta;
                displaced.atoms[coordinate / 3].position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                let basis = BasisSet::build("STO-3G", &displaced).unwrap();
                let reference = molecular::Reference::new(&ctx, &displaced, &basis).unwrap();
                qemicore_props::dipole::dipole(
                    &ctx,
                    &qemicore_ints::MdEngine,
                    &displaced,
                    &basis,
                    &reference.state().density,
                )
                .unwrap()
            };
            let (plus, minus) = (displaced(step), displaced(-step));
            for axis in 0..3 {
                let fixed = (plus.au[axis] - minus.au[axis]
                    + f64::from(mol.charge) * (plus.origin[axis] - minus.origin[axis]))
                    / (2. * step);
                assert!(
                    (fixed - spectrum.dipole_gradient_au[coordinate / 3][coordinate % 3][axis])
                        .abs()
                        < 2e-6
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct NoLookup;
impl ResultStore for NoLookup {
    fn lookup(&self, _: &CacheKey) -> Result<Option<CalcResult>> {
        panic!("unbounded lookup")
    }
    fn lookup_bounded(&self, _: &CacheKey, _: u64) -> Result<Option<CalcResult>> {
        panic!("lookup before admission")
    }
    fn record(&mut self, _: &CacheKey, _: &CalcResult, _: Option<&std::path::Path>) -> Result<()> {
        panic!("unexpected record")
    }
    fn backend(&self) -> &'static str {
        "no-lookup"
    }
}

#[test]
fn short_occupied_and_cancelled_requests_fail_before_store_access() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let mut store = NoLookup;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        execute_cached(&short, &spec, Some(&mut store)),
        Err(QError::MemoryExceeded { .. })
    ));
    let occupied = Ctx::new().with_memory_limit(bytes);
    let owner = occupied.reserve_memory(1).unwrap();
    assert!(matches!(
        execute_cached(&occupied, &spec, Some(&mut store)),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(owner);
    occupied.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&occupied, &spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(occupied.memory().used(), 0);
}
