//! Analytic KS frequency JobSpec integration, native independent oracles only.
use super::*;
use qemicore_dft::{
    functional::{Functional, lda::Svwn, pbe::Pbe0},
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
};

fn spec(open: bool, functional: &str) -> JobSpec {
    let mut s = if open { radical() } else { ion() };
    // Same bounded open-shell geometry as the verified numerical-mode KS IR.
    if open {
        s.mol.geom = "Li 0 0 0\nH 1.2 0.1 -0.05".into();
    }
    s.method.method = if open { "UHF" } else { "RHF" }.into();
    s.method.functional = functional.into();
    s.engine.grid = Some(
        serde_json::from_value(json!({"radial":24,"angular_degree":11,"prune":false})).unwrap(),
    );
    s
}
fn metadata(result: &CalcResult, open: bool) {
    let f = result.freq_analytic.as_ref().unwrap();
    let label = if open { "UKS" } else { "RKS" };
    assert_eq!(f.reference, label);
    assert_eq!(
        f.algorithm,
        format!(
            "native-{}-hyperdual-cpks-frequencies-v1",
            label.to_ascii_lowercase()
        )
    );
    assert!(f.reference_convention.is_none());
    let ks = f.kohn_sham.as_ref().unwrap();
    assert_eq!(
        ks.residual_convention,
        "true-relative-gmres-orbital-equation"
    );
    assert!(ks.grid_points.unwrap() > 0);
    assert_eq!(f.scf_evaluations, 1);
    assert_eq!(f.mixed_xc_evaluations, Some(f.response_evaluations.pow(2)));
    assert_eq!(
        f.response_tolerance.to_bits(),
        qemicore_scf::cpks::TOLERANCE.to_bits()
    );
    assert!(
        f.response_residuals
            .iter()
            .all(|&v| v <= qemicore_scf::cpks::TOLERANCE)
    );
    assert_eq!(
        f.reference_energy_hartree.to_bits(),
        result.energy.total.to_bits()
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains(&format!("Native analytic {label} Hessian")));
    assert!(report.contains("true GMRES"));
    assert!(report.contains("ordered mixed XC traversals"));
}

#[test]
fn ks_primary_reference_hessian_and_two_independent_frequency_steps() {
    for open in [false, true] {
        for functional in ["SVWN", "PBE0"] {
            let mut s = spec(open, functional);
            s.task.molden = true;
            let job_ctx = Ctx::new();
            let (a, exports) = qemicore_workflow::execute_with_exports(&job_ctx, &s).unwrap();
            assert_ne!(a.status, Status::Fail, "{:?}", a.error);
            assert_eq!(job_ctx.memory().used(), 0);
            metadata(&a, open);
            let f = a.freq_analytic.as_ref().unwrap();
            let mol = qemicore_mol::io::parse(
                &s.mol.geom,
                qemicore_mol::io::Format::Xyz,
                s.mol.charge,
                s.mol.mult,
            )
            .unwrap();
            let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
            let ctx = Ctx::new();
            let functional: Box<dyn Functional> = if functional == "SVWN" {
                Box::new(Svwn)
            } else {
                Box::new(Pbe0)
            };
            let reference = qemicore_dft::molecular::Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                functional,
                MolecularGrid::build(
                    &ctx,
                    &mol,
                    GridSettings {
                        radial: 24,
                        angular_degree: 11,
                        prune: false,
                    },
                )
                .unwrap(),
                if open {
                    Spin::Unrestricted
                } else {
                    Spin::Restricted
                },
            )
            .unwrap();
            primary_state(&a, &exports, reference.state(), &mol, &basis);
            let h = reference.hessian().unwrap();
            assert_eq!(f.gradient_hartree_per_bohr, h.gradient);
            assert_eq!(f.response_iterations, h.iterations);
            assert_eq!(f.response_residuals, h.residuals);
            for (i, row) in f.hessian_hartree_per_bohr2.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    assert_eq!(v.to_bits(), h.matrix.get(i, j).to_bits());
                }
            }
            // Independent ordinary analytic gradients at both displacement steps.
            // Fixed 0.1 cm^-1 gate, not a physical accuracy or best-step claim.
            for step in [2e-4, 1e-4] {
                let mut displaced = resolve(&s).unwrap().spec;
                displaced.engine.hessian_response = None;
                displaced.engine.hessian_step = Some(step);
                displaced.engine.ir_response = None;
                displaced.task.molden = false;
                let numerical = execute(&Ctx::new(), &displaced).unwrap();
                assert_ne!(numerical.status, Status::Fail, "{:?}", numerical.error);
                let numerical = numerical.freq.unwrap();
                assert_eq!(f.wavenumbers.len(), numerical.wavenumbers.len());
                for (&x, &y) in f.wavenumbers.iter().zip(&numerical.wavenumbers) {
                    assert!((x - y).abs() < 0.1, "open={open} step={step}: {x} vs {y}");
                }
            }
        }
    }
}

fn primary_state(
    a: &CalcResult,
    exports: &qemicore_workflow::Exports,
    state: &qemicore_scf::cpks::molecular::Reference<'_>,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
) {
    let open = state.spin() == Spin::Unrestricted;
    assert_eq!(a.energy.total.to_bits(), state.energy_total().to_bits());
    assert_eq!(a.diag.iterations, state.iterations());
    assert_eq!(a.energy.nuclear.to_bits(), state.energy_nuclear().to_bits());
    assert_eq!(a.diag.residual.to_bits(), state.residual().to_bits());
    let [spin, exact] = state.spin_squared();
    assert_eq!(a.diag.s_squared, open.then_some(spin));
    assert_eq!(a.diag.s_squared_exact, open.then_some(exact));
    assert!(a.diag.xc_electrons.is_some_and(f64::is_finite));
    let [alpha, beta] = state.channels();
    let density = alpha.density.axpy(1., &beta.density).unwrap();
    let overlap = state.response_reference().overlap;
    let props = a.props.as_ref().unwrap();
    assert_eq!(
        props.mulliken,
        qemicore_props::population::mulliken(&density, overlap, basis, mol)
            .unwrap()
            .charges
    );
    let spin_populations = open.then(|| {
        qemicore_props::population::spin_populations(
            &alpha.density,
            &beta.density,
            overlap,
            basis,
            mol,
        )
        .unwrap()
    });
    assert_eq!(props.spin, spin_populations);
    // Existing independent Molden-reader tests validate the writer;
    // here the contract is that the job exports the actual KS state.
    let occupations = [alpha, beta].map(|channel| {
        (0..channel.coefficients.cols())
            .map(|i| {
                if i < channel.n_occupied {
                    if open { 1. } else { 2. }
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>()
    });
    let sets: Vec<_> = [alpha, beta]
        .into_iter()
        .enumerate()
        .take(if open { 2 } else { 1 })
        .map(|(i, channel)| qemicore_props::molden::OrbitalSet {
            spin: if i == 0 { "Alpha" } else { "Beta" },
            coefficients: &channel.coefficients,
            energies: &channel.orbital_energies,
            occupations: &occupations[i],
        })
        .collect();
    assert_eq!(
        exports.molden.as_deref(),
        Some(
            qemicore_props::molden::write(mol, basis, &sets)
                .unwrap()
                .as_str()
        )
    );
}

#[test]
fn ks_frequency_lifecycle_shape_planning_and_canonical_identity() {
    for open in [false, true] {
        let s = spec(open, "PBE0");
        check_lifecycle(&s);
        let canonical = resolve(&s).unwrap().spec;
        assert_eq!(canonical, resolve(&canonical).unwrap().spec);
        assert!(canonical.task.step.is_none());
        assert!(canonical.engine.hessian_step.is_none());
        let plan = qemicore_workflow::plan(&s, u64::MAX).unwrap();
        let mut finer = s.clone();
        finer.engine.grid.as_mut().unwrap().radial = Some(80);
        finer.engine.grid.as_mut().unwrap().angular_degree = Some(29);
        assert!(
            qemicore_workflow::plan(&finer, u64::MAX)
                .unwrap()
                .memory
                .required_bytes
                > plan.memory.required_bytes
        );
        let mut factors = s.clone();
        factors.engine.cholesky_threshold = Some(1e-8);
        let memory = qemicore_workflow::plan(&factors, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let parent = run(&Ctx::new().with_memory_limit(memory), &factors);
        let ordinary = run(&Ctx::new(), &s);
        assert_eq!(
            parent.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(parent.freq_analytic, ordinary.freq_analytic);
        assert!(parent.factorization.is_some());
        for case in 0..5 {
            let mut bad = s.clone();
            match case {
                0 => bad.engine.fock = Some("df".into()),
                1 => bad.engine.fock = Some("direct".into()),
                2 => bad.method.method = "ROHF".into(),
                3 => bad.method.basis = "cc-pV[DT]Z".into(),
                _ => bad.task.target = Some("1 kcal/mol".into()),
            }
            assert!(qemicore_workflow::plan(&bad, u64::MAX).is_err());
        }
    }
}

#[test]
fn ks_same_label_mixtures_keep_coefficients_and_cache_metadata() {
    for open in [false, true] {
        let mut s = spec(open, "");
        s.method.xc = Some(
            serde_json::from_value(json!({"label":"same-label","exact":0.23,
            "terms":[[0.37,"slater"],[0.4,"pbe-c"]]}))
            .unwrap(),
        );
        let ctx = Ctx::new();
        let a = run(&ctx, &s);
        let mut changed = s.clone();
        changed.method.xc.as_mut().unwrap().terms[0].0 = 0.73;
        let b = run(&ctx, &changed);
        assert_ne!(a.run.id, b.run.id);
        assert_ne!(a.energy.total.to_bits(), b.energy.total.to_bits());
        assert_ne!(
            a.freq_analytic.as_ref().unwrap().hessian_hartree_per_bohr2,
            b.freq_analytic.as_ref().unwrap().hessian_hartree_per_bohr2
        );
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        store.record(&key, &a, None).unwrap();
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for case in 0..7 {
            let mut stale = a.clone();
            let f = stale.freq_analytic.as_mut().unwrap();
            match case {
                0 => f.kohn_sham.as_mut().unwrap().exact_exchange = 0.5,
                1 => f.kohn_sham.as_mut().unwrap().grid_points = Some(0),
                2 => f.kohn_sham.as_mut().unwrap().residual_convention = "CG".into(),
                3 => f.kohn_sham.as_mut().unwrap().grid.radial = Some(99),
                4 => f.mixed_xc_evaluations = Some(21),
                5 => f.kohn_sham.as_mut().unwrap().functional = "other".into(),
                _ => f.kohn_sham = None,
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "open={open} case={case}");
            assert_eq!(fresh.freq_analytic, a.freq_analytic);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ks_isotopes_ir_raman_and_finite_fields_share_the_unscreened_model() {
    for open in [false, true] {
        let mut s = spec(open, "PBE0");
        s.engine.raman_step = Some(0.001);
        let a = run(&Ctx::new(), &s);
        let f = a.freq_analytic.as_ref().unwrap();
        let positive = f.wavenumbers.iter().filter(|&&w| w > 0.).count();
        assert!(positive > 0);
        let raman = f.raman.as_ref().unwrap();
        assert_eq!(raman.kohn_sham.as_ref().unwrap().len(), 2 * positive);
        assert_eq!(raman.scf_evaluations, Some(2 * positive));
        assert!(
            raman
                .kohn_sham
                .as_ref()
                .unwrap()
                .iter()
                .all(|r| r.relative_residual <= qemicore_scf::cpks::TOLERANCE)
        );
        for step in [0.001, 0.0005] {
            let mut fd = s.clone();
            fd.engine.ir_response = None;
            fd.engine.ir_step = Some(step);
            fd.engine.raman_field = Some(0.0001);
            let bytes = qemicore_workflow::plan(&fd, u64::MAX)
                .unwrap()
                .memory
                .required_bytes;
            let b = run(&Ctx::new().with_memory_limit(bytes), &fd);
            let b = b.freq_analytic.unwrap();
            assert_eq!(f.hessian_hartree_per_bohr2, b.hessian_hartree_per_bohr2);
            for (a, b) in f
                .infrared
                .as_ref()
                .unwrap()
                .intensities_km_mol
                .iter()
                .flatten()
                .zip(
                    b.infrared_finite_difference
                        .unwrap()
                        .intensities_km_mol
                        .iter()
                        .flatten(),
                )
            {
                assert!((a - b).abs() < 2e-7 + 2e-4 * b.abs());
            }
            let finite = b.raman.unwrap();
            assert!(finite.kohn_sham.is_none());
            assert_eq!(finite.scf_evaluations, Some(12 * positive));
            for (a, b) in raman
                .activities_angstrom4_u
                .iter()
                .flatten()
                .zip(finite.activities_angstrom4_u.iter().flatten())
            {
                assert!(
                    (a - b).abs() < 0.001 + 0.001 * b.abs(),
                    "open={open} Raman {a} vs {b}"
                );
            }
        }
        let mut heavy = s.clone();
        heavy.engine.raman_step = None;
        heavy.engine.thermo = Some(serde_json::from_value(json!({"masses_u":f.normal_modes.masses_u.iter().map(|m| 4.*m).collect::<Vec<_>>(),"frequency_scale":0.98})).unwrap());
        let b = run(&Ctx::new(), &heavy);
        assert!(b.thermo.is_some());
        let b = b.freq_analytic.unwrap();
        assert_eq!(f.hessian_hartree_per_bohr2, b.hessian_hartree_per_bohr2);
        for (&x, &y) in f.wavenumbers.iter().zip(&b.wavenumbers) {
            assert!((x - 2. * y).abs() < 1e-7);
        }
        for (x, y) in f
            .infrared
            .as_ref()
            .unwrap()
            .intensities_km_mol
            .iter()
            .flatten()
            .zip(
                b.infrared
                    .as_ref()
                    .unwrap()
                    .intensities_km_mol
                    .iter()
                    .flatten(),
            )
        {
            assert!((x - 4. * y).abs() < 1e-8 * x.abs().max(1.));
        }
    }
}

#[test]
fn ks_frequency_full_cache_audit_and_displaced_spectroscopy_reuse() {
    for open in [false, true] {
        let mut s = spec(open, "PBE0");
        check_cache(&s);
        check_audit(&s);
        s.engine.raman_step = Some(0.001);
        let ctx = Ctx::new();
        let a = run(&ctx, &s);
        let key = CacheKey::of(&s).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &a, None).unwrap();
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for case in 0..7 {
            let mut stale = a.clone();
            let raman = stale
                .freq_analytic
                .as_mut()
                .unwrap()
                .raman
                .as_mut()
                .unwrap();
            let raw = raman.kohn_sham.as_mut().unwrap();
            assert!(!raw.is_empty());
            match case {
                0 => raw[0].algorithm = "old".into(),
                1 => raw[0].reference = "HF".into(),
                2 => raw[0].tolerance *= 2.,
                3 => raw[0].relative_residual = 1.,
                // A symmetric change leaves the asymmetry diagnostic intact;
                // reconstructed displaced derivatives must still reject it.
                4 => raw[0].raw_au[0][0] += 0.1,
                5 => {
                    raw.pop();
                }
                _ => raman.kohn_sham = None,
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "open={open} Raman case={case}");
            assert_eq!(fresh.freq_analytic, a.freq_analytic);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ks_atomic_limit_and_hf_limit_keep_distinct_metadata() {
    let mut atom = spec(false, "SVWN");
    atom.mol.geom = "He 0 0 0".into();
    atom.mol.charge = 0;
    atom.engine.raman_step = Some(0.001);
    let a = run(&Ctx::new(), &atom);
    metadata(&a, false);
    let f = a.freq_analytic.unwrap();
    assert!(f.wavenumbers.is_empty());
    assert_eq!(f.infrared.unwrap().response_evaluations, 0);
    assert!(f.raman.unwrap().kohn_sham.unwrap().is_empty());
    let mut s = spec(true, "");
    s.method.xc =
        Some(serde_json::from_value(json!({"label":"hf-limit","exact":1.,"terms":[]})).unwrap());
    let a = run(&Ctx::new(), &s);
    let mut hf = s;
    hf.method.xc = None;
    // A grid is part of the KS model, not a control on the independent HF oracle.
    hf.engine.grid = None;
    let b = run(&Ctx::new(), &hf);
    assert!((a.energy.total - b.energy.total).abs() < 2e-9);
    let a = a.freq_analytic.unwrap();
    let b = b.freq_analytic.unwrap();
    assert!(a.kohn_sham.is_some());
    assert!(b.kohn_sham.is_none());
    assert!(b.mixed_xc_evaluations.is_none());
    for (x, y) in a
        .hessian_hartree_per_bohr2
        .iter()
        .flatten()
        .zip(b.hessian_hartree_per_bohr2.iter().flatten())
    {
        assert!((x - y).abs() < 2e-8);
    }
}
