//! Real native electronic responses, independent contractions and fresh replay.
use super::*;
use qemicore_common::{schema::isotope::spectrum::raman::IsotopeRamanSpec, units};

fn job() -> JobSpec {
    let mut spec = super::job();
    spec.engine.isotope_spectrum.as_mut().unwrap().raman = Some(IsotopeRamanSpec {
        cartesian_step_bohr: 0.001,
        laser_wavelength_nm: 532.,
        temperature_kelvin: 298.15,
    });
    spec
}

fn check_raman(result: &CalcResult, spec: &JobSpec) {
    super::check(result, spec);
    let parent = result.freq_analytic.as_ref().unwrap();
    let ir = parent.isotope_spectrum.as_ref().unwrap();
    let r = parent.isotope_raman.as_ref().unwrap();
    assert_eq!(r.additional_scf_evaluations, 12);
    assert_eq!(r.cartesian_responses.len(), 12);
    assert_eq!(r.components.len(), ir.components.len());
    assert_eq!(r.request, ir.request.raman.unwrap());
    assert_eq!(r.origin_bohr, [0.; 3]);
    for (coordinate, pair) in r.cartesian_responses.chunks_exact(2).enumerate() {
        for (sign, raw) in [1., -1.].into_iter().zip(pair) {
            assert_eq!((raw.atom, raw.axis), (coordinate / 3, coordinate % 3));
            assert_eq!(raw.displacement_bohr, sign * r.request.cartesian_step_bohr);
            let mut expected = parent.normal_modes.geometry_bohr.clone();
            expected[raw.atom][raw.axis] += raw.displacement_bohr;
            assert_eq!(raw.geometry_bohr, expected);
            assert!(raw.energy_hartree.is_finite());
            assert!(raw.scf_iterations > 0);
            assert_eq!(raw.response_iterations.len(), 3);
            assert!(raw.relative_residual <= parent.response_tolerance);
            assert_eq!(raw.kohn_sham.is_some(), parent.kohn_sham.is_some());
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(
                        raw.polarizability_au[i][j],
                        0.5 * raw.raw_polarizability_au[i][j]
                            + 0.5 * raw.raw_polarizability_au[j][i]
                    );
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    r.polarizability_gradient_au[coordinate / 3][coordinate % 3][i][j],
                    (0.5 * pair[0].polarizability_au[i][j] - 0.5 * pair[1].polarizability_au[i][j])
                        / r.request.cartesian_step_bohr
                );
            }
        }
    }
    check_components(ir, r);
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Complete isotope-resolved harmonic Raman"));
    assert!(report.contains("12 additional displaced SCFs"));
}

fn check_components(
    ir: &qemicore_common::schema::isotope::spectrum::IsotopeSpectrumBlock,
    r: &qemicore_common::schema::isotope::spectrum::raman::IsotopeRamanBlock,
) {
    // Independent serial contractions and explicit Raman invariant formula.
    for (component, raw) in ir.components.iter().zip(&r.components) {
        for (k, mode) in component.normal_modes.modes.iter().enumerate() {
            if component.wavenumbers_cm1[k] <= 0. {
                assert!(raw.lines[k].is_none());
                assert!(raw.activities_angstrom4_u[k].is_none());
                continue;
            }
            let mut tensor = [[0.; 3]; 3];
            for (i, row) in tensor.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    for (g, direction) in
                        r.polarizability_gradient_au.iter().zip(&mode.displacements)
                    {
                        for axis in 0..3 {
                            *value += g[axis][i][j] * direction[axis];
                        }
                    }
                    *value /= (mode.reduced_mass_u * units::ELECTRON_MASSES_PER_U).sqrt();
                    let stored = raw.polarizability_derivatives_au[k].unwrap()[i][j];
                    assert!((*value - stored).abs() < 2e-12 * (1. + stored.abs()));
                }
            }
            let mean = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.;
            let gamma = 0.5
                * ((tensor[0][0] - tensor[1][1]).powi(2)
                    + (tensor[1][1] - tensor[2][2]).powi(2)
                    + (tensor[2][2] - tensor[0][0]).powi(2))
                + 3. * (tensor[0][1].powi(2) + tensor[0][2].powi(2) + tensor[1][2].powi(2));
            let activity = (45. * mean * mean + 7. * gamma) * units::ANGSTROM4_U_PER_AU_RAMAN;
            assert!(
                (activity - raw.activities_angstrom4_u[k].unwrap()).abs() < 2e-10 * (1. + activity)
            );
        }
    }
    for stick in &r.sticks {
        let ir = &ir.components[stick.isotopologue];
        assert_eq!(stick.wavenumber_cm1, ir.wavenumbers_cm1[stick.mode]);
        let raw = r.components[stick.isotopologue].lines[stick.mode].unwrap();
        for (a, b) in [
            (raw.stokes, stick.weighted.stokes),
            (Some(raw.anti_stokes), Some(stick.weighted.anti_stokes)),
        ] {
            assert_eq!(a.is_some(), b.is_some());
            if let (Some(a), Some(b)) = (a, b) {
                assert_eq!(a.scattered_energy_hartree, b.scattered_energy_hartree);
                for (x, y) in [
                    (a.power_m2_sr, b.power_m2_sr),
                    (a.photon_m2_sr, b.photon_m2_sr),
                ] {
                    assert!((x * ir.probability - y).abs() <= 2e-15 * y.abs());
                }
            }
        }
    }
}

#[test]
fn all_families_retain_displaced_evidence_and_leave_primary_ir_unchanged() {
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
        check_raman(&result, &spec);
        assert_eq!(ctx.memory().used(), 0);
        let mut legacy = spec;
        legacy.engine.isotope_spectrum.as_mut().unwrap().raman = None;
        let old = execute(&Ctx::new(), &legacy).unwrap();
        let mut stripped = result.freq_analytic.unwrap();
        stripped.isotope_raman = None;
        stripped.isotope_spectrum.as_mut().unwrap().request.raman = None;
        assert_eq!(Some(stripped), old.freq_analytic);
        assert_eq!(result.energy.total, old.energy.total);
    }
}

#[test]
fn displaced_tensors_match_independent_finite_electric_field_scf() {
    use qemicore_basis::BasisSet;
    use qemicore_ints::MdEngine;
    use qemicore_mol::Point;
    let spec = job();
    let result = execute(&Ctx::new(), &spec).unwrap();
    let r = result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_raman
        .as_ref()
        .unwrap();
    let ctx = Ctx::new();
    for raw in &r.cartesian_responses {
        // Separate finite-field energy/dipole SCFs, not a CPHF replay oracle.
        let mut mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::Xyz,
            spec.mol.charge,
            spec.mol.mult,
        )
        .unwrap();
        for (a, p) in mol.atoms.iter_mut().zip(&raw.geometry_bohr) {
            a.position = Point::bohr(p[0], p[1], p[2]);
        }
        let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
        for field in [2e-5, 1e-5] {
            let alpha = qemicore_props::polarizability::finite_field(field, &|f| {
                let mut settings = qemicore_scf::cphf::directional::molecular::settings();
                settings.electric_field = f;
                let state = qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, settings)?;
                Ok(qemicore_props::dipole(&ctx, &MdEngine, &mol, &basis, &state.density)?.au)
            })
            .unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    assert!((alpha.tensor_au[i][j] - raw.polarizability_au[i][j]).abs() < 3e-4);
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn raman_cache_rebuilds_every_displaced_and_weighted_field_and_audits() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    check_raman(&fresh, &spec);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let key = CacheKey::of(&spec).unwrap();
    for pointer in [
        "/request/cartesian_step_bohr",
        "/cartesian_responses/0/energy_hartree",
        "/cartesian_responses/0/geometry_bohr/0/0",
        "/cartesian_responses/0/raw_polarizability_au/0/0",
        "/cartesian_responses/0/relative_residual",
        "/polarizability_gradient_au/0/0/0/0",
        "/components/0/activities_angstrom4_u/0",
        "/sticks/0/weighted/stokes/power_m2_sr",
    ] {
        let mut wire = serde_json::to_value(&fresh).unwrap();
        let value = wire
            .pointer_mut(&format!("/freq_analytic/isotope_raman{pointer}"))
            .unwrap();
        *value = json!(value.as_f64().unwrap() + 0.01);
        store
            .record(
                &key,
                &CalcResult::from_json(&wire.to_string()).unwrap(),
                None,
            )
            .unwrap();
        let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached, "{pointer}");
        assert_eq!(repaired.freq_analytic, fresh.freq_analytic, "{pointer}");
        assert_eq!(ctx.memory().used(), 0);
    }
    // Audits need their own document overhead and the same execution-memory
    // profile on cache write and replay; changing that profile is a cache miss.
    let audit_ctx = Ctx::new();
    let mut audit_store = SqliteStore::in_memory().unwrap();
    execute_cached(&audit_ctx, &spec, Some(&mut audit_store)).unwrap();
    let audit =
        execute_cached_verified(&audit_ctx, &spec, &mut audit_store, Verification::default())
            .unwrap();
    assert_eq!(
        serde_json::to_value(audit.cache_audit.unwrap()).unwrap()["outcome"],
        "matched"
    );
    assert_eq!(audit.freq_analytic, fresh.freq_analytic);
}

struct CancelAt {
    ctx: Ctx,
    index: u64,
}

#[test]
fn atomic_empty_modes_and_closed_zero_temperature_channels_keep_evidence() {
    let mut atom = job();
    atom.mol.geom = "He 0 0 0".into();
    atom.mol.charge = 0;
    let result = execute(&Ctx::new(), &atom).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let r = result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_raman
        .as_ref()
        .unwrap();
    assert_eq!(r.additional_scf_evaluations, 6);
    assert_eq!(r.cartesian_responses.len(), 6);
    assert_eq!(r.components.len(), 2);
    assert!(r.sticks.is_empty());
    for c in &r.components {
        assert!(c.activities_angstrom4_u.is_empty());
        assert!(c.polarizability_derivatives_au.is_empty());
        assert!(c.lines.is_empty());
    }
    let mut cold = job();
    let request = cold
        .engine
        .isotope_spectrum
        .as_mut()
        .unwrap()
        .raman
        .as_mut()
        .unwrap();
    request.temperature_kelvin = 0.;
    request.laser_wavelength_nm = 1e9;
    let result = execute(&Ctx::new(), &cold).unwrap();
    check_raman(&result, &cold);
    let r = result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_raman
        .as_ref()
        .unwrap();
    assert!(!r.sticks.is_empty());
    for stick in &r.sticks {
        assert!(stick.weighted.stokes.is_none());
        assert_eq!(stick.weighted.anti_stokes.power_m2_sr, 0.);
        assert_eq!(stick.weighted.anti_stokes.photon_m2_sr, 0.);
    }
}

impl qemicore_common::ctx::ProgressSink for CancelAt {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("isotope-raman-cartesian-response")
            && event.iteration == Some(self.index)
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn raman_short_occupied_and_cancelled_requests_release_all_owners() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let mut store = super::NoLookup;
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
    assert_eq!(occupied.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&cancelled, &spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    for index in [0, 1, 6, 12] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let sink = CancelAt {
            ctx: ctx.clone(),
            index,
        };
        let ctx = ctx.with_progress(std::sync::Arc::new(sink));
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.as_ref().unwrap().code(), "CANCELLED");
        assert!(result.freq_analytic.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}
