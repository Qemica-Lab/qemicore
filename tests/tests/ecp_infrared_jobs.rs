//! Standalone effective-ion IR: actual retained references and public contracts.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::{BOHR_PER_ANGSTROM, ELECTRON_MASSES_PER_U, KM_MOL_PER_AU_IR},
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str) -> JobSpec {
    let open = family == "ECP-ROHF";
    let ks = family.ends_with("KS");
    let mut v = json!({
        "mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05", "charge":if open {-1} else {0}, "mult":if open {2} else {1}},
        "method":{"method":family,"basis":"LANL2DZ+6-31G"},
        "task":{"prop":"frequencies"},"engine":{"ir_response":"analytic"}
    });
    if ks {
        v["method"]["functional"] = json!("PBE0");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(v).unwrap()
}

fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    let f = r.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    let h = &f.harmonic;
    let ir = h.infrared.as_ref().unwrap();
    let raw = f.infrared.as_ref().unwrap();
    assert_eq!(h.scf_evaluations, 1);
    assert_eq!(
        h.reference_energy_hartree.to_bits(),
        r.energy.total.to_bits()
    );
    assert_eq!(ir.origin_bohr.map(f64::to_bits), [0.; 3].map(f64::to_bits));
    assert!(h.algorithm.ends_with("-frequencies-ir/1"));
    assert_eq!(raw.convention, qemicore_props::ecp::directional::CONVENTION);
    let n = h.wavenumbers.len();
    assert_eq!(raw.modes.len(), n);
    assert_eq!(ir.modes.len(), n);
    assert_eq!(ir.dipole_derivatives_au.len(), n);
    assert_eq!(ir.intensities_km_mol.len(), n);
    assert_eq!(
        ir.response_evaluations,
        h.wavenumbers.iter().filter(|&&w| w > 0.).count()
    );
    for (i, &w) in h.wavenumbers.iter().enumerate() {
        if w <= 0. {
            assert!(ir.modes[i].is_none() && raw.modes[i].is_none());
            assert!(ir.dipole_derivatives_au[i].is_none() && ir.intensities_km_mol[i].is_none());
            continue;
        }
        let mode = ir.modes[i].as_ref().unwrap();
        let raw = raw.modes[i].as_ref().unwrap();
        assert!(mode.relative_residual <= h.response_tolerance);
        assert!(raw.electron_count_derivative.abs() < 2e-8);
        assert!(raw.energy_consistency_change < 1e-8);
        assert!(!raw.refinement.is_empty());
        assert!(
            raw.refinement
                .iter()
                .all(|s| !s.derivative.terms.is_empty())
        );
        let mass = h.normal_modes.modes[i].reduced_mass_u * ELECTRON_MASSES_PER_U;
        let scaled = mode.dipole_derivative_au.map(|x| x / mass.sqrt());
        for (a, b) in scaled.into_iter().zip(ir.dipole_derivatives_au[i].unwrap()) {
            assert!((a - b).abs() < 1e-14);
        }
        let intensity = KM_MOL_PER_AU_IR * scaled.iter().map(|x| x * x).sum::<f64>();
        assert!((intensity - ir.intensities_km_mol[i].unwrap()).abs() < 1e-10);
    }
    assert!(serde_json::to_vec(r).unwrap().len() < 4 << 20);
}

fn displaced_dipole(spec: &JobSpec, direction: &[[f64; 3]], step: f64) -> [f64; 3] {
    use std::fmt::Write;
    let mut s = spec.clone();
    s.task.prop = "dipole".into();
    s.engine.ir_response = None;
    let mol = qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap();
    s.mol.geom.clear();
    for ((a, d), symbol) in mol.atoms.iter().zip(direction).zip(["Na", "H"]) {
        let p = [a.position.x, a.position.y, a.position.z];
        let x: [f64; 3] = std::array::from_fn(|k| (p[k] + step * d[k]) / BOHR_PER_ANGSTROM);
        writeln!(
            s.mol.geom,
            "{symbol} {:.17} {:.17} {:.17}",
            x[0], x[1], x[2]
        )
        .unwrap();
    }
    let r = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let e = r.ecp.unwrap();
    let d = e.dipole.unwrap();
    let ionic: f64 = e.plan.effective_charges.iter().map(|&z| f64::from(z)).sum();
    std::array::from_fn(|k| d.au[k] + (ionic - d.electron_count) * d.origin_bohr[k])
}

#[test]
fn all_families_and_both_rohf_conventions_match_two_step_native_dipoles() {
    for family in ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"] {
        for convention in if family == "ECP-ROHF" {
            &["roothaan", "davidson"][..]
        } else {
            &[""][..]
        } {
            let mut spec = job(family);
            if !convention.is_empty() {
                spec.engine.rohf_convention = Some((*convention).into());
            }
            let ctx = Ctx::new();
            let r = execute(&ctx, &spec).unwrap();
            passed(&r);
            let h = &r
                .ecp
                .as_ref()
                .unwrap()
                .frequencies
                .as_ref()
                .unwrap()
                .harmonic;
            let ir = h.infrared.as_ref().unwrap();
            assert!(ir.response_evaluations > 0, "{family}");
            for (mode, response) in h.normal_modes.modes.iter().zip(&ir.modes) {
                let Some(response) = response else { continue };
                for step in [1e-4, 5e-5] {
                    let a = displaced_dipole(&spec, &mode.displacements, step);
                    let b = displaced_dipole(&spec, &mode.displacements, -step);
                    for k in 0..3 {
                        assert!(
                            ((a[k] - b[k]) / (2. * step) - response.dipole_derivative_au[k]).abs()
                                < 3e-6,
                            "{family}/{convention} axis{k} step{step}"
                        );
                    }
                }
            }
            let markdown = qemicore_common::report::markdown::render(&r).unwrap();
            assert!(
                markdown.contains("Effective-ion analytic IR")
                    && markdown.contains("ecp.frequencies.infrared")
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn canonical_identity_controls_planning_and_legacy_schema() {
    for family in ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"] {
        let spec = job(family);
        let a = canonical_spec(&spec).unwrap();
        assert_eq!(a, canonical_spec(&a).unwrap());
        let mut alias = spec.clone();
        alias.engine.ir_response = Some("ANALYTIC".into());
        assert_eq!(a, canonical_spec(&alias).unwrap());
        let mut plain = spec.clone();
        plain.engine.ir_response = None;
        assert_ne!(
            a.content_hash().unwrap(),
            canonical_spec(&plain).unwrap().content_hash().unwrap()
        );
        let ir = plan_with_ctx(&Ctx::new(), &spec).unwrap();
        let old = plan_with_ctx(&Ctx::new(), &plain).unwrap();
        assert!(
            ir.ecp.unwrap().frequencies.unwrap().native_required_bytes
                > old.ecp.unwrap().frequencies.unwrap().native_required_bytes
        );
        for prop in ["energy", "gradient", "dipole", "optimize"] {
            let mut s = spec.clone();
            s.task.prop = prop.into();
            assert!(canonical_spec(&s).is_err());
        }
        for field in ["ir_response", "ir_step", "raman_step"] {
            let mut v = serde_json::to_value(&spec).unwrap();
            v["engine"][field] = if field == "ir_response" {
                json!("finite-difference")
            } else {
                json!(0.001)
            };
            assert!(canonical_spec(&serde_json::from_value(v).unwrap()).is_err());
        }
    }
    let mut spec = job("ECP-UHF");
    spec.mol.geom = "Na 0 0 0".into();
    spec.mol.mult = 2;
    spec.engine.ir_response = None;
    let r = execute(&Ctx::new(), &spec).unwrap();
    let v = serde_json::to_value(&r).unwrap();
    assert!(v["ecp"]["frequencies"].get("infrared").is_none());
    assert_eq!(serde_json::from_value::<CalcResult>(v).unwrap(), r);
}

#[test]
fn masses_and_worker_bits_preserve_the_same_retained_ks_state() {
    let spec = job("ECP-RKS");
    let a = execute(&Ctx::new(), &spec).unwrap();
    passed(&a);
    let f = &a
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let mut heavy = spec.clone();
    heavy.engine.thermo = Some(
        serde_json::from_value(
            json!({"masses_u":f.normal_modes.masses_u.iter().map(|m|2.*m).collect::<Vec<_>>()}),
        )
        .unwrap(),
    );
    let b = execute(&Ctx::new(), &heavy).unwrap();
    passed(&b);
    let g = &b
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(f.hessian_hartree_per_bohr2, g.hessian_hartree_per_bohr2);
    for (i, j) in f
        .infrared
        .as_ref()
        .unwrap()
        .intensities_km_mol
        .iter()
        .zip(&g.infrared.as_ref().unwrap().intensities_km_mol)
    {
        if let (Some(i), Some(j)) = (i, j) {
            assert!((i / 2. - j).abs() < 1e-8);
        } else {
            assert_eq!(i, j);
        }
    }
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let r = execute(&Ctx::new(), &spec).unwrap();
                passed(&r);
                assert_eq!(
                    serde_json::to_vec(&r.ecp).unwrap(),
                    serde_json::to_vec(&a.ecp).unwrap()
                );
            });
    }
}

#[path = "ecp_infrared_jobs/guards.rs"]
mod guards;
