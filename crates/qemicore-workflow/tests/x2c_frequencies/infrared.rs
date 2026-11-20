use super::{Ctx, FAMILIES, JobSpec, job, success};
use qemicore_common::{
    schema::{job::ThermoSpec, x2c::frequency::Frequencies},
    units,
};
use std::fmt::Write as _;

pub(super) fn request(family: &str, finite: bool, direct: bool) -> JobSpec {
    let mut s = job(family, finite, direct);
    let atom = if matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS") {
        "Li"
    } else {
        "He"
    };
    s.mol.geom = format!("{atom} 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4");
    s.engine.ir_response = Some("analytic".into());
    s
}

fn dipole(spec: &JobSpec, direction: &[[f64; 3]], step: f64) -> [f64; 3] {
    let mut s = spec.clone();
    let mol = qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap();
    // Preserve the independent displacement in round-trip precision; the human
    // XYZ writer intentionally rounds to eight Angstrom decimals.
    s.mol.geom = mol
        .atoms
        .iter()
        .zip(direction)
        .fold(String::new(), |mut text, (a, d)| {
            let p = [a.position.x, a.position.y, a.position.z];
            let r: [f64; 3] =
                std::array::from_fn(|k| units::Length::bohr(p[k] + step * d[k]).as_angstrom());
            writeln!(
                text,
                "{} {:.17} {:.17} {:.17}",
                a.symbol().unwrap(),
                r[0],
                r[1],
                r[2]
            )
            .unwrap();
            text
        });
    s.task.prop = "dipole".into();
    s.engine.ir_response = None;
    s.engine.hessian_response = None;
    s.engine.thermo = None;
    let r = super::execute(&Ctx::new(), &s).unwrap();
    assert!(r.error.is_none(), "{:?}", r.error);
    let value = r.x2c.unwrap().dipole.unwrap();
    let charge = mol.atoms.iter().map(|a| f64::from(a.z)).sum::<f64>() - value.electron_count;
    let mu = value.moment;
    std::array::from_fn(|k| mu.au[k] + charge * mu.origin_bohr[k])
}

fn compare_displaced(spec: &JobSpec, f: &Frequencies) {
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, spec.mol.charge, spec.mol.mult).unwrap();
    let nuclear_charge = mol.atoms.iter().map(|a| f64::from(a.z)).sum::<f64>();
    let h = &f.harmonic;
    let ir = h.infrared.as_ref().unwrap();
    assert_eq!(
        ir.response_evaluations, 1,
        "fixture must exercise a positive mode"
    );
    assert_eq!(
        ir.origin_bohr.map(f64::to_bits),
        [0_f64; 3].map(f64::to_bits)
    );
    for (i, mode) in h.normal_modes.modes.iter().enumerate() {
        let raw = ir.modes[i].as_ref().unwrap();
        let evidence = f.infrared.as_ref().unwrap().modes[i].as_ref().unwrap();
        let scaled = ir.dipole_derivatives_au[i].unwrap();
        for step in [2e-4, 1e-4] {
            let plus = dipole(spec, &mode.displacements, step);
            let minus = dipole(spec, &mode.displacements, -step);
            for k in 0..3 {
                assert!(
                    ((plus[k] - minus[k]) / (2. * step) - raw.dipole_derivative_au[k]).abs() < 5e-6,
                    "{}/{step}/{k}",
                    spec.method.method
                );
            }
        }
        for (k, actual) in scaled.iter().enumerate() {
            let expected = raw.dipole_derivative_au[k]
                / (mode.reduced_mass_u * units::ELECTRON_MASSES_PER_U).sqrt();
            assert!((actual - expected).abs() < 1e-12);
            let charge = nuclear_charge - evidence.electron_count;
            assert!(
                (raw.dipole_derivative_au[k]
                    - evidence.moving_origin_derivative_au[k]
                    - charge * evidence.origin_derivative[k]
                    + evidence.electron_count_derivative * evidence.moving_origin_bohr[k])
                    .abs()
                    < 1e-7
            );
        }
        let intensity = units::KM_MOL_PER_AU_IR * scaled.iter().map(|x| x * x).sum::<f64>();
        assert_eq!(
            ir.intensities_km_mol[i].unwrap().to_bits(),
            intensity.to_bits()
        );
        assert!(evidence.electron_count_derivative.abs() < 1e-8);
        assert!(evidence.metric_residual < 1e-8);
    }
}

#[test]
fn all_families_nuclei_builds_conventions_share_one_reference_and_match_two_step_dipoles() {
    for family in FAMILIES {
        for finite in [false, true] {
            for direct in [false, true] {
                for convention in ["roothaan", "davidson"]
                    .into_iter()
                    .take(if family == "X2C-ROHF" { 2 } else { 1 })
                {
                    let mut s = request(family, finite, direct);
                    if family == "X2C-ROHF" {
                        s.engine.rohf_convention = Some(convention.into());
                    }
                    let r = success(&Ctx::new(), &s);
                    let f = r.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
                    compare_displaced(&s, f);
                    let mut plain = s.clone();
                    plain.engine.ir_response = None;
                    let old = success(&Ctx::new(), &plain);
                    let mut harmonic = f.harmonic.clone();
                    harmonic.infrared = None;
                    harmonic.algorithm = harmonic
                        .algorithm
                        .strip_suffix("/analytic-ir/1")
                        .unwrap()
                        .into();
                    assert_eq!(
                        harmonic,
                        old.x2c
                            .as_ref()
                            .unwrap()
                            .frequencies
                            .as_ref()
                            .unwrap()
                            .harmonic
                    );
                    assert_eq!(r.energy, old.energy);
                    assert_eq!(
                        r.x2c.as_ref().unwrap().hamiltonian_hash,
                        old.x2c.as_ref().unwrap().hamiltonian_hash
                    );
                    assert_ne!(r.run.id, old.run.id);
                    assert!(
                        qemicore_common::report::markdown::render(&r)
                            .unwrap()
                            .contains("Native analytic harmonic IR intensities")
                    );
                    assert!(
                        r.warnings
                            .iter()
                            .any(|w| w.code == "X2C_IR_ACCURACY_UNVALIDATED")
                    );
                    assert_eq!(
                        super::CalcResult::from_json(&r.to_json().unwrap())
                            .unwrap()
                            .x2c,
                        r.x2c
                    );
                }
            }
        }
    }
}

#[test]
fn masses_scale_intensities_while_atoms_and_negative_modes_have_no_bands() {
    let mut s = request("X2C-RHF", true, false);
    let r = success(&Ctx::new(), &s);
    let f = r.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
    s.engine.thermo = Some(ThermoSpec {
        masses_u: Some(
            f.harmonic
                .normal_modes
                .masses_u
                .iter()
                .map(|m| 4. * m)
                .collect(),
        ),
        ..Default::default()
    });
    let scaled = success(&Ctx::new(), &s);
    let scaled = scaled.x2c.unwrap().frequencies.unwrap();
    assert_eq!(
        f.harmonic.hessian_hartree_per_bohr2,
        scaled.harmonic.hessian_hartree_per_bohr2
    );
    let a = f.harmonic.infrared.as_ref().unwrap().intensities_km_mol[0].unwrap();
    let b = scaled.harmonic.infrared.unwrap().intensities_km_mol[0].unwrap();
    assert!((a / 4. - b).abs() < 1e-8);
    for family in FAMILIES {
        let mut atom = request(family, false, false);
        atom.mol.geom = "He 0.2 -0.1 0.3".into();
        atom.mol.charge = i32::from(atom.mol.mult == 2);
        let r = success(&Ctx::new(), &atom);
        let f = r.x2c.unwrap().frequencies.unwrap();
        assert_eq!(
            f.harmonic.infrared.as_ref().unwrap().response_evaluations,
            0
        );
        assert!(f.harmonic.infrared.unwrap().intensities_km_mol.is_empty());
        assert!(f.infrared.unwrap().modes.is_empty());
    }
    let mut stretched = request("X2C-RHF", false, false);
    stretched.mol.geom = "H 0 0 0\nH 0 0 2".into();
    stretched.mol.charge = 0;
    let r = success(&Ctx::new(), &stretched);
    let f = r.x2c.unwrap().frequencies.unwrap();
    assert_eq!(f.harmonic.imaginary, 1);
    assert_eq!(
        f.harmonic.infrared.as_ref().unwrap().response_evaluations,
        0
    );
    assert_eq!(f.harmonic.infrared.unwrap().intensities_km_mol, vec![None]);
    assert_eq!(f.infrared.unwrap().modes, vec![None]);
}

#[test]
fn actual_custom_pruned_ks_and_worker_bits_are_preserved() {
    for family in FAMILIES {
        let mut s = request(family, true, true);
        if family.ends_with("KS") {
            s.method.functional.clear();
            let mut v = serde_json::to_value(&s).unwrap();
            v["method"]["xc"] = serde_json::json!({"label":"same-name","exact":0.23,"terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
            v["engine"]["grid"]["prune"] = serde_json::json!(true);
            s = JobSpec::from_json(&v.to_string()).unwrap();
        }
        let mut previous = None;
        for workers in [1, 2, 8] {
            let r = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| success(&Ctx::new(), &s));
            let f = r.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
            if workers == 1 {
                compare_displaced(&s, f);
            }
            let bits = serde_json::to_string(&r.x2c).unwrap();
            if let Some(old) = &previous {
                assert_eq!(old, &bits);
            } else {
                previous = Some(bits);
            }
        }
    }
}

#[test]
fn empty_beta_modes_and_charged_rigid_translation_keep_intensities() {
    for family in ["X2C-UHF", "X2C-ROHF", "X2C-UKS"] {
        let mut s = request(family, true, true);
        s.mol.geom = "He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4".into();
        s.mol.charge = 2;
        let original = success(&Ctx::new(), &s);
        let f = original.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
        compare_displaced(&s, f);
        s.mol.geom = "He 0.6 0.1 -0.6\nH 0.8 0.2 0.2".into();
        let translated = success(&Ctx::new(), &s);
        assert!((original.energy.total - translated.energy.total).abs() < 2e-10);
        let translated = translated.x2c.unwrap().frequencies.unwrap();
        let a = f.harmonic.infrared.as_ref().unwrap().intensities_km_mol[0].unwrap();
        let b = translated.harmonic.infrared.unwrap().intensities_km_mol[0].unwrap();
        assert!((a - b).abs() < 1e-7 * a.abs().max(1.));
    }
}
