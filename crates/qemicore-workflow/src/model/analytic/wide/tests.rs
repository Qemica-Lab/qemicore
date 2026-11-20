use super::super::super::{tests::fixture as base_fixture, verify_final};
use super::*;

fn fixture(nonlocal: bool) -> (Molecule, BasisSet, qemicore_basis::ecp::SemilocalEcp) {
    use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
    let (mol, basis, _) = base_fixture(nonlocal);
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                1,
                vec![
                    GaussianTerm::new(0, 0.6, 0.02).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, model)
}

fn surface(ctx: &Ctx) -> (Molecule, BasisSet, Surface) {
    let (mol, basis, model) = fixture(true);
    let surface = Surface::new(
        ctx,
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &model,
        }],
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    (mol, basis, surface)
}

#[test]
fn owned_definition_moves_only_centres_and_matches_native_gradient() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mut mol, mut basis, model) = fixture(true);
    for (l, pure) in [(1, false), (2, true)] {
        let mut shell =
            qemicore_basis::Shell::new(l, vec![0.7], &[1.], mol.atoms[1].position, 1).unwrap();
        shell.pure = pure;
        basis.shells.push(shell);
    }
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    assert!(
        super::super::Surface::new(
            &ctx,
            &mol,
            &basis,
            &sites,
            qemicore_ints::relativistic::semilocal::analytic::DirectionalSettings::default(),
        )
        .is_err()
    );
    let s = Surface::new(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    let original = basis.clone();
    basis.shells[0].coefficients[0] = 100.;
    mol.atoms[1].position = qemicore_mol::Point::bohr(0.2, -0.1, 1.7);
    let moved = s.definition.basis_at(&mol).unwrap();
    for (a, b) in moved.shells.iter().zip(&original.shells) {
        assert_eq!(a.atom, b.atom);
        assert_eq!(a.l, b.l);
        assert_eq!(a.pure, b.pure);
        assert_eq!(a.exponents, b.exponents);
        assert_eq!(a.coefficients, b.coefficients);
        assert_eq!(a.center, mol.atoms[a.atom].position);
    }
    let got = s.evaluate(&ctx, &mol).unwrap();
    let want = analytic_model::gradient(&ctx, &mol, &moved, &sites, s.radial).unwrap();
    assert_eq!(
        got.reference.scf.energy_total.to_bits(),
        want.reference.scf.energy_total.to_bits()
    );
    assert_eq!(got.gradient, want.gradient);
    assert_eq!(got.refinement, want.refinement);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn shared_optimizer_supports_constraints_restart_and_exact_final_checks() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, _, s) = surface(&ctx);
    let limited = s
        .optimize(
            &ctx,
            &mol,
            Settings {
                max_cycles: 1,
                ..Settings::default()
            },
            &[],
        )
        .unwrap();
    assert!(!limited.optimization.converged);
    verify_final(&limited.optimization, &limited.final_state).unwrap();
    let resumed = s
        .optimize(
            &ctx,
            &limited.optimization.molecule,
            Settings::default(),
            &[],
        )
        .unwrap();
    assert!(resumed.optimization.converged);
    assert!(resumed.optimization.energy < limited.optimization.energy);
    let held = Constraint::Bond {
        atoms: [0, 1],
        target: 1.8,
    };
    let mut got = s
        .optimize(&ctx, &mol, Settings::default(), &[held])
        .unwrap();
    assert!(got.optimization.converged);
    assert!((held.value(&got.optimization.molecule) - 1.8).abs() < 1e-10);
    assert!(
        got.final_state
            .gradient
            .iter()
            .flatten()
            .any(|g| g.abs() > 1e-3)
    );
    verify_final(&got.optimization, &got.final_state).unwrap();
    got.final_state.gradient[0][0] += 1.;
    assert_eq!(
        verify_final(&got.optimization, &got.final_state)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn identity_domain_controls_and_resource_failures_release() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, _, s) = surface(&ctx);
    for mutation in 0..6 {
        let mut bad = mol.clone();
        match mutation {
            0 => bad.atoms.clear(),
            1 => bad.atoms[0].z = 1,
            2 => bad.charge = 2,
            3 => bad.multiplicity = 3,
            4 => bad.atoms[0].position.x = f64::NAN,
            _ => bad.atoms[1].position.z = 10000.,
        }
        assert!(s.evaluate(&ctx, &bad).is_err());
        assert!(s.optimize(&ctx, &bad, Settings::default(), &[]).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for cycles in [0, 257] {
        assert_eq!(
            s.optimize(
                &ctx,
                &mol,
                Settings {
                    max_cycles: cycles,
                    ..Settings::default()
                },
                &[]
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let invalid = [Constraint::Bond {
        atoms: [0, 2],
        target: 1.8,
    }];
    assert_eq!(
        s.optimize(&ctx, &mol, Settings::default(), &invalid)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    for limit in [1, 8 << 20, 16 << 20] {
        let limited = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            s.evaluate(&limited, &mol).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(s.evaluate(&ctx, &mol).unwrap_err().code(), "CANCELLED");
    assert_eq!(
        s.optimize(&ctx, &mol, Settings::default(), &[])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
