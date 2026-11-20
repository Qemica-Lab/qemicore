//! Native valence DFT numerical identities, not ECP transferability calibration.
use qemicore_basis::{BasisSet, ecp::SemilocalEcp, ecp_library};
use qemicore_common::ctx::Ctx;
use qemicore_dft::{
    contribution::XcContribution,
    ecp::{self, Spin},
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::Svwn,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::model::{self, extended, ks};

#[path = "ecp/guards.rs"]
mod guards;
#[path = "ecp/oracle.rs"]
mod oracle;

fn model() -> ecp::Settings {
    ecp::Settings {
        model: extended::Settings {
            envelope: extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            scf: model::Settings {
                convergence: 1e-10,
                max_iterations: 256,
                ..Default::default()
            },
        },
        ..Default::default()
    }
}
fn molecule(which: usize) -> Molecule {
    let (atoms, mult) = match which {
        0 => (vec![Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap()], 2),
        1 => (vec![Atom::new("Cl", Point::bohr(0., 0., 0.)).unwrap()], 2),
        _ => (
            vec![
                Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(3.5, 0.2, -0.1)).unwrap(),
            ],
            1,
        ),
    };
    Molecule::new(atoms, 0, mult).unwrap()
}
fn sites(potentials: &[SemilocalEcp]) -> Vec<Site<'_>> {
    potentials
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}
fn functional(which: usize) -> Box<dyn Functional> {
    match which {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        _ => Box::new(B3lyp),
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}, tol={tol}");
}

#[test]
fn native_lda_gga_hybrids_reconstruct_valence_energies_focks_and_counts() {
    let ctx = Ctx::new();
    for system in 0..3 {
        let mol = molecule(system);
        let original = mol.clone();
        let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
        let spin = if system == 2 {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        };
        for which in 0..4 {
            let mut controls = model();
            if system == 1 && which == 0 {
                // Explicit stabilization, not an automatic solver fallback.
                controls.level_shift = 0.3;
            }
            let got = ecp::run(
                &ctx,
                &mol,
                pair.basis(),
                &sites(pair.potentials()),
                controls,
                spin,
                functional(which),
                GridSettings::medium(),
            )
            .unwrap_or_else(|err| panic!("system {system}, functional {which}: {err}"));
            oracle::verify(&ctx, &mol, pair.basis(), &got, which);
            assert_eq!(got.state.occupation(), pair.occupation());
            assert_eq!(got.state.model().hamiltonian.removed_core_electrons, 10);
            assert_eq!(mol, original);
            assert_eq!(got.density_model, ecp::DENSITY_MODEL);
            assert_eq!(got.uncertainty_omission, ecp::OMISSION);
            assert!(got.state.budget().total().0.is_nan());
            if system == 0 {
                assert!(got.state.beta().density.as_slice().iter().all(|&v| v == 0.));
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn legacy_native_xc_callback_and_closed_spin_paths_retain_same_state() {
    let ctx = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let grid = GridSettings::coarse();
    for which in [0, 2] {
        let plan = ecp::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Restricted,
            grid,
        )
        .unwrap();
        let got = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Restricted,
            functional(which),
            grid,
        )
        .unwrap();
        let old = XcContribution::new(&ctx, &mol, pair.basis(), functional(which), grid).unwrap();
        let expected = ks::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            plan.settings,
            Spin::Restricted,
            &old,
        )
        .unwrap();
        // The ECP route integrates through the shared table quadrature, the
        // legacy contribution through the blocked SCF route: the same sums in
        // a different order, so the converged states agree to the SCF's
        // convergence, not bitwise.
        close(got.state.energy_total(), expected.energy_total(), 1e-9);
        for (a, b) in got
            .state
            .alpha()
            .density
            .as_slice()
            .iter()
            .zip(expected.alpha().density.as_slice())
        {
            close(*a, *b, 1e-6);
        }
        let unrestricted = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Unrestricted,
            functional(which),
            grid,
        )
        .unwrap();
        close(
            got.state.energy_total(),
            unrestricted.state.energy_total(),
            1e-9,
        );
    }
}

#[test]
fn grid_refinement_reports_raw_valence_count_and_xc_changes() {
    let ctx = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let mut records = Vec::new();
    for grid in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ] {
        let got = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Restricted,
            Box::new(Pbe),
            grid,
        )
        .unwrap();
        records.push((
            got.state.energy_total(),
            got.integrated_electrons,
            got.points,
        ));
    }
    eprintln!("NaH/PBE grid refinement: {records:?}");
    assert!(records[0].2 < records[1].2 && records[1].2 < records[2].2);
    close(records[1].0, records[2].0, 1e-5);
    close(records[2].1, 2., 1e-6);
    assert_ne!(
        records[0].1.to_bits(),
        2_f64.to_bits(),
        "diagnostic must not be normalized"
    );
}

#[test]
fn worker_counts_preserve_native_valence_dft_bits() {
    let mut expected = None;
    for workers in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let mol = molecule(2);
                let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
                let got = ecp::run(
                    &ctx,
                    &mol,
                    pair.basis(),
                    &sites(pair.potentials()),
                    model(),
                    Spin::Restricted,
                    Box::new(Pbe0),
                    GridSettings::coarse(),
                )
                .unwrap();
                let mut bits = vec![
                    got.state.energy_total().to_bits(),
                    got.xc_energy.to_bits(),
                    got.integrated_electrons.to_bits(),
                    u64::from(got.state.iterations()),
                ];
                bits.extend(
                    got.state
                        .alpha()
                        .density
                        .as_slice()
                        .iter()
                        .chain(got.state.beta().density.as_slice())
                        .map(|v| v.to_bits()),
                );
                bits
            });
        if let Some(want) = &expected {
            assert_eq!(&bits, want);
        } else {
            expected = Some(bits);
        }
    }
}

/// Unrestricted Cl SVWN, on which DIIS oscillates. Since 2026-11-05 the
/// paired route's second-order rescue (Newton on the Kohn–Sham surface, the
/// functional's kernel in the Hessian) converges it without a level shift:
/// the same state an explicit shift reaches, to the orbital energies, and
/// 5.5e-9 Eh lower, because the unshifted solve lets the medium grid split
/// the 3p degeneracy (by 3e-9 Eh) where the shifted one stops on the
/// symmetric point. The rescue is not a shift: the settings keep 0. The
/// legacy contribution, which supplies no kernel, keeps no rescue and still
/// refuses; a shift there changes iteration only, never the equations.
#[test]
fn cl_svwn_converges_by_second_order_rescue_or_explicit_level_shift() {
    let ctx = Ctx::new();
    let mol = molecule(1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let unshifted = ecp::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites(pair.potentials()),
        model(),
        Spin::Unrestricted,
        Box::new(Svwn),
        GridSettings::medium(),
    )
    .unwrap();
    assert_eq!(
        unshifted.state.settings().level_shift.to_bits(),
        0f64.to_bits()
    );
    assert!(unshifted.state.residual() < model().model.scf.convergence);
    oracle::verify(&ctx, &mol, pair.basis(), &unshifted, 0);
    let plan = ecp::work_plan(
        &ctx,
        &mol,
        pair.basis(),
        &sites(pair.potentials()),
        model(),
        Spin::Unrestricted,
        GridSettings::medium(),
    )
    .unwrap();
    let legacy = XcContribution::new(
        &ctx,
        &mol,
        pair.basis(),
        Box::new(Svwn),
        GridSettings::medium(),
    )
    .unwrap();
    let before = ctx.memory().used();
    let legacy_failure = ks::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites(pair.potentials()),
        plan.settings,
        Spin::Unrestricted,
        &legacy,
    )
    .unwrap_err();
    assert_eq!(legacy_failure.code(), "SCF_NO_CONV");
    assert_eq!(ctx.memory().used(), before);
    for shift in [0.3, 0.5] {
        let controls = ecp::Settings {
            level_shift: shift,
            ..model()
        };
        let got = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            controls,
            Spin::Unrestricted,
            Box::new(Svwn),
            GridSettings::medium(),
        )
        .unwrap();
        assert_eq!(got.state.settings().level_shift.to_bits(), shift.to_bits());
        assert!(got.state.residual() < controls.model.scf.convergence);
        oracle::verify(&ctx, &mol, pair.basis(), &got, 0);
        let gap = got.state.energy_total() - unshifted.state.energy_total();
        assert!((0.0..1e-8).contains(&gap), "{shift}: {gap:e}");
    }
}

#[test]
fn custom_composition_is_retained_instead_of_reconstructed_from_its_label() {
    use qemicore_dft::functional::mixture::Mixture;
    let ctx = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let grid = GridSettings::coarse();
    let mixture = Mixture::new("same-label", 0.25, &[(0.75, "pbe-x"), (1., "pbe-c")]).unwrap();
    let got = ecp::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        Box::new(mixture),
        grid,
    )
    .unwrap();
    let named = ecp::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        Box::new(Pbe0),
        grid,
    )
    .unwrap();
    close(got.state.energy_total(), named.state.energy_total(), 1e-9);
    let different = Mixture::new("same-label", 0.25, &[(0.75, "slater"), (1., "vwn5")]).unwrap();
    let different = ecp::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        Box::new(different),
        grid,
    )
    .unwrap();
    assert_eq!(got.state.contribution(), different.state.contribution());
    assert!((got.state.energy_total() - different.state.energy_total()).abs() > 1e-3);
}
