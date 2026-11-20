use super::*;
use qemicore_common::units::{Angle, WAVENUMBERS_PER_HARTREE};
use qemicore_opt::{project::RigidModes, thermo::rotor::geometry, vibrations};
use qemicore_tensor::dense::Matrix;

mod paths;

fn adopt(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    modes: Option<&NormalModesBlock>,
    models: &mut [RotorScanSpec],
) -> Result<Option<RotorMatchingBlock>> {
    super::adopt(ctx, spec, mol, waves, modes, models, 0.)
}

fn job() -> JobSpec {
    let mut s = JobSpec::from_toml(include_str!(
        "../../../../../../doc/examples/rigid-rotor-scan.toml"
    ))
    .unwrap();
    let t = s.engine.thermo.as_mut().unwrap();
    t.rotor_matching = Some(RotorMatchingSpec {
        tangent_source: RotorTangentSource::RigidFragment,
        degeneracy_tolerance_cm1: 0.01,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.9,
    });
    t.rotor_scans.as_mut().unwrap()[0].mode = None;
    s
}

fn modes(s: &JobSpec) -> (Molecule, Vec<f64>, NormalModesBlock) {
    let mol = crate::settings::molecule_of(s).unwrap();
    let masses = s.engine.thermo.as_ref().unwrap().masses_u.as_ref().unwrap();
    let model = &super::super::request(s).unwrap()[0];
    let graph = super::super::topology(&mol, model).unwrap();
    let seed = |axis| {
        let tangent =
            geometry::run(&Ctx::new(), &mol, &graph, axis, masses, Angle::radians(0.)).unwrap();
        unit(
            tangent
                .tangent
                .iter()
                .zip(masses)
                .flat_map(|(v, m)| v.map(|x| x * m.sqrt()))
                .collect(),
        )
    };
    let mut seeds = vec![seed(model.axis)];
    if let Some(second) = super::super::request(s).unwrap().get(1) {
        let a = seeds.pop().unwrap();
        let mut b = seed(second.axis);
        let overlap: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!(overlap.abs() > 1e-3 && overlap.abs() < 0.99);
        if overlap < 0. {
            for x in &mut b {
                *x = -*x;
            }
        }
        let plus = unit(a.iter().zip(&b).map(|(x, y)| x + y).collect());
        let minus = unit(a.iter().zip(&b).map(|(x, y)| x - y).collect());
        seeds.push(unit(plus.iter().zip(&minus).map(|(x, y)| x + y).collect()));
        seeds.push(unit(plus.iter().zip(&minus).map(|(x, y)| x - y).collect()));
    }
    let rigid = RigidModes::mass_weighted(&mol, masses);
    let n = 3 * mol.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut q in seeds.into_iter().chain((0..n).map(|i| {
        let mut v = vec![0.; n];
        v[i] = 1.;
        v
    })) {
        for _ in 0..2 {
            rigid.purge(&mut q);
            for old in &basis {
                let d: f64 = old.iter().zip(&q).map(|(a, b)| a * b).sum();
                for (v, b) in q.iter_mut().zip(old) {
                    *v -= d * b;
                }
            }
        }
        let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-9 {
            for x in &mut q {
                *x /= norm;
            }
            basis.push(q);
        }
        if basis.len() == n - 6 {
            break;
        }
    }
    assert_eq!(basis.len(), n - 6);
    basis.swap(0, 2);
    let waves: Vec<_> = (1..=n - 6).map(|i| i as f64 * 100.).collect();
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let value = basis
                .iter()
                .zip(&waves)
                .map(|(q, w)| q[i] * q[j] * (w / WAVENUMBERS_PER_HARTREE).powi(2))
                .sum::<f64>()
                * (masses[i / 3] * masses[j / 3]).sqrt()
                * ELECTRON_MASSES_PER_U;
            h.set(i, j, value);
            h.set(j, i, value);
        }
    }
    let v = vibrations::run_with_masses(&Ctx::new(), &mol, &h, masses).unwrap();
    let normal = crate::frequency_response::normal_modes(s, &mol, &v).unwrap();
    (mol, v.wavenumbers, normal)
}

fn unit(mut q: Vec<f64>) -> Vec<f64> {
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut q {
        *x /= norm;
    }
    q
}

fn two_candidate_job() -> JobSpec {
    let mut s = job();
    let mol = Molecule::new(
        (0..6)
            .map(|i| {
                let t = f64::from(i);
                qemicore_mol::Atom::new(
                    "H",
                    qemicore_mol::Point::bohr(0.7 * t, (0.71 * t).sin(), (0.43 * t).cos()),
                )
                .unwrap()
            })
            .collect(),
        0,
        1,
    )
    .unwrap();
    s.mol.geom =
        qemicore_mol::io::xyz::write(&mol, "synthetic graph, no physical rotor claim").unwrap();
    let t = s.engine.thermo.as_mut().unwrap();
    t.masses_u = Some(vec![1., 2., 3., 4., 5., 1.]);
    t.rotor_matching = Some(RotorMatchingSpec {
        minimum_support: 0.1,
        minimum_margin: 1e-6,
        maximum_coupling: 0.999,
        ..t.rotor_matching.unwrap()
    });
    let first = &mut t.rotor_scans.as_mut().unwrap()[0];
    first.axis = [1, 2];
    first.bonds = (1..6).map(|i| [i - 1, i, 1]).collect();
    let mut second = first.clone();
    second.axis = [3, 4];
    t.rotor_scans.as_mut().unwrap().push(second);
    s
}

#[test]
fn multiple_candidates_are_canonical_then_reordered_by_adopted_mode_not_input_order() {
    let mut s = two_candidate_job();
    let canonical = crate::settings::canonical_spec(&s).unwrap();
    s.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()
        .reverse();
    assert_eq!(crate::settings::canonical_spec(&s).unwrap(), canonical);
    let (mol, waves, normal) = modes(&canonical);
    let mut selected = super::super::resolve(&canonical).unwrap().unwrap();
    let original = selected.clone();
    let evidence = adopt(
        &Ctx::new(),
        &canonical,
        &mol,
        &waves,
        Some(&normal),
        &mut selected,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        evidence
            .candidates
            .iter()
            .map(|c| c.axis)
            .collect::<Vec<_>>(),
        vec![[1, 2], [3, 4]]
    );
    assert_eq!(
        selected.iter().map(|m| m.mode).collect::<Vec<_>>(),
        vec![Some(1), Some(2)]
    );
    assert_eq!(selected[0].axis, [3, 4]);
    assert_eq!(selected[1].axis, [1, 2]);
    assert!(original.iter().all(|m| m.mode.is_none()));
    assert_eq!(evidence.couplings.len(), 1);
    let mut coupled = canonical.clone();
    coupled
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_matching
        .as_mut()
        .unwrap()
        .maximum_coupling = 0.5 * evidence.couplings[0].squared_overlap;
    assert!(
        adopt(
            &Ctx::new(),
            &coupled,
            &mol,
            &waves,
            Some(&normal),
            &mut original.clone()
        )
        .unwrap_err()
        .to_string()
        .contains("CoupledCandidates")
    );
    let mut mismatched = canonical.clone();
    mismatched
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[1]
        .bonds[0][2] = 2;
    assert!(crate::settings::canonical_spec(&mismatched).is_err());
}

#[test]
fn canonical_matching_controls_omissions_assertions_and_graph_identity() {
    let s = job();
    let canonical = crate::settings::canonical_spec(&s).unwrap();
    assert!(super::super::request(&canonical).unwrap()[0].mode.is_none());
    assert_eq!(
        crate::settings::canonical_spec(
            &JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()
        )
        .unwrap(),
        canonical
    );
    let mut reversed = s.clone();
    let model = &mut reversed
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0];
    model.bonds.reverse();
    model.bonds.iter_mut().for_each(|b| b.swap(0, 1));
    model.formal_charges = vec![0; 4];
    assert_eq!(
        crate::settings::canonical_spec(&reversed).unwrap(),
        canonical
    );
    for field in [
        "minimum_support",
        "minimum_margin",
        "maximum_coupling",
        "degeneracy_tolerance_cm1",
    ] {
        let mut wire = serde_json::to_value(&s).unwrap();
        wire["engine"]["thermo"]["rotor_matching"][field] = serde_json::json!(0.3);
        let changed: JobSpec = serde_json::from_value(wire).unwrap();
        assert_ne!(
            crate::settings::canonical_spec(&changed).unwrap(),
            canonical
        );
    }
    let mut explicit = s.clone();
    explicit
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .mode = Some(2);
    assert_ne!(
        crate::settings::canonical_spec(&explicit).unwrap(),
        canonical
    );
    let mut missing = s.clone();
    missing.engine.thermo.as_mut().unwrap().rotor_matching = None;
    assert!(crate::settings::canonical_spec(&missing).is_err());
    let mut orphan = s.clone();
    orphan.engine.thermo.as_mut().unwrap().rotor_scans = None;
    assert!(crate::settings::canonical_spec(&orphan).is_err());
    let mut unknown = serde_json::to_value(&s).unwrap();
    unknown["engine"]["thermo"]["rotor_matching"]["fallback"] = serde_json::json!(true);
    assert!(serde_json::from_value::<JobSpec>(unknown).is_err());
}

#[test]
fn adopts_native_mode_and_refuses_assertion_conflicts_and_degenerate_winners() {
    let s = job();
    let (mol, waves, normal) = modes(&s);
    let mut models = super::super::resolve(&s).unwrap().unwrap();
    let evidence = adopt(&Ctx::new(), &s, &mol, &waves, Some(&normal), &mut models)
        .unwrap()
        .unwrap();
    assert_eq!(models[0].mode, Some(2));
    assert_eq!(evidence.candidates[0].mode, 2);
    assert!((evidence.candidates[0].mode_overlaps[2] - 1.).abs() < 1e-10);
    assert_eq!(evidence.settings, requested(&s).unwrap());
    assert!(evidence.couplings.is_empty());
    let mut assertions = models.clone();
    adopt(
        &Ctx::new(),
        &s,
        &mol,
        &waves,
        Some(&normal),
        &mut assertions,
    )
    .unwrap();
    assertions[0].mode = Some(5);
    assert_eq!(
        adopt(
            &Ctx::new(),
            &s,
            &mol,
            &waves,
            Some(&normal),
            &mut assertions
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    let mut unresolved = super::super::resolve(&s).unwrap().unwrap();
    let error = adopt(
        &Ctx::new(),
        &s,
        &mol,
        &[100.; 6],
        Some(&normal),
        &mut unresolved,
    )
    .unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(error.to_string().contains("Degenerate"));
    let negative: Vec<_> = waves.iter().map(|w| w - 1000.).collect();
    assert!(
        adopt(
            &Ctx::new(),
            &s,
            &mol,
            &negative,
            Some(&normal),
            &mut unresolved
        )
        .unwrap_err()
        .to_string()
        .contains("Nonpositive")
    );
}

#[test]
fn matching_uses_materialized_isotope_masses_and_rejects_reused_modes() {
    let ordinary = job();
    let (_, ordinary_waves, ordinary_modes) = modes(&ordinary);
    let mut named = job();
    let t = named.engine.thermo.as_mut().unwrap();
    t.masses_u = None;
    t.isotopes = Some(
        serde_json::from_value(serde_json::json!({
            "labels": ["O-16", "O-16", "H-2", "H-1"]
        }))
        .unwrap(),
    );
    let named = crate::settings::canonical_spec(&named).unwrap();
    let (mol, waves, normal) = modes(&named);
    let mut numeric = named.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    let ctx = Ctx::new().with_memory_limit(correspondence::WORKSPACE_BYTES);
    let mut requests = super::super::resolve(&named).unwrap().unwrap();
    let evidence = adopt(&ctx, &named, &mol, &waves, Some(&normal), &mut requests)
        .unwrap()
        .unwrap();
    let mut numeric_requests = super::super::resolve(&numeric).unwrap().unwrap();
    assert_eq!(
        evidence,
        adopt(
            &ctx,
            &numeric,
            &mol,
            &waves,
            Some(&normal),
            &mut numeric_requests
        )
        .unwrap()
        .unwrap()
    );
    assert_eq!(requests[0].mode, Some(2));
    assert_eq!(
        adopt(
            &ctx,
            &named,
            &mol,
            &ordinary_waves,
            Some(&ordinary_modes),
            &mut requests
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_mode_provenance_memory_and_cancellation_are_not_assignments() {
    let s = job();
    let (mol, waves, normal) = modes(&s);
    for case in 0..6 {
        let mut bad = normal.clone();
        match case {
            0 => bad.masses_u[0] += 1.,
            1 => bad.geometry_bohr[0][0] += 0.1,
            2 => bad.symbols[0] = "N".into(),
            3 => {
                bad.modes.pop();
            }
            4 => bad.modes[0].reduced_mass_u *= 2.,
            _ => bad.modes[0].displacements[0][0] = f64::NAN,
        }
        let mut models = super::super::resolve(&s).unwrap().unwrap();
        assert_eq!(
            adopt(&Ctx::new(), &s, &mol, &waves, Some(&bad), &mut models)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut models = super::super::resolve(&s).unwrap().unwrap();
    let short = Ctx::new().with_memory_limit(correspondence::WORKSPACE_BYTES - 1);
    assert_eq!(
        adopt(&short, &s, &mol, &waves, Some(&normal), &mut models)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        adopt(&cancelled, &s, &mol, &waves, Some(&normal), &mut models)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
    assert!(adopt(&Ctx::new(), &s, &mol, &waves, None, &mut models).is_err());
}
