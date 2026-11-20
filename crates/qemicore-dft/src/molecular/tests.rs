use super::*;
use crate::{
    functional::{lda::Svwn, mixture::Mixture, pbe::Pbe0},
    grid::GridSettings,
};
use qemicore_mol::{Atom, Point};

fn molecule(open: bool) -> Molecule {
    Molecule::new(
        vec![
            Atom::new(if open { "Li" } else { "He" }, Point::bohr(-0.6, 0.1, -0.2)).unwrap(),
            Atom::new("H", Point::bohr(1.7, -0.2, 0.3)).unwrap(),
        ],
        1,
        if open { 2 } else { 1 },
    )
    .unwrap()
}
fn functional(index: usize) -> Box<dyn Functional> {
    match index {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe0),
        _ => Box::new(
            Mixture::new(
                "same-label",
                0.23,
                &[
                    (if index == 2 { 0.37 } else { 0.73 }, "slater"),
                    (0.4, "pbe-c"),
                ],
            )
            .unwrap(),
        ),
    }
}
fn grid(ctx: &Ctx, mol: &Molecule) -> MolecularGrid {
    MolecularGrid::build(
        ctx,
        mol,
        GridSettings {
            radial: 24,
            angular_degree: 11,
            prune: false,
        },
    )
    .unwrap()
}
fn direction() -> [[f64; 3]; 2] {
    [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]]
}
fn moved(mol: &Molecule, basis: &BasisSet, t: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, d) in mol.atoms.iter_mut().zip(direction()) {
        a.position.x += t * d[0];
        a.position.y += t * d[1];
        a.position.z += t * d[2];
    }
    let mut basis = basis.clone();
    for s in &mut basis.shells {
        s.center = mol.atoms[s.atom].position;
    }
    (mol, basis)
}
fn close(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tol, "error {error:e} > {tol:e}");
}
fn delta(a: &Matrix<f64>, b: &Matrix<f64>, h: f64) -> Matrix<f64> {
    let difference = a.axpy(-1., b).unwrap();
    difference.axpy(0.5 / h - 1., &difference).unwrap()
}

#[test]
fn molecular_rks_uks_match_two_independently_reconverged_geometry_steps() {
    // Gates fixed before execution: BOTH steps, no best-step selection.
    // Rebuilt value SCFs never use a derivative kernel or response solver.
    let ctx = Ctx::new();
    for open in [false, true] {
        let mol = molecule(open);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        let mut energies = Vec::new();
        for index in 0..4 {
            let reference = Reference::new(
                &ctx,
                &mol,
                &basis,
                functional(index),
                grid(&ctx, &mol),
                spin,
            )
            .unwrap();
            let iterations = reference.state().iterations();
            energies.push(reference.state().energy_total());
            let response = reference.directional(&direction()).unwrap();
            assert!(response.relaxed.residual <= cpks::TOLERANCE);
            for h in [1e-4, 5e-5] {
                let (mp, bp) = moved(&mol, &basis, h);
                let (mm, bm) = moved(&mol, &basis, -h);
                let plus = Reference::new(&ctx, &mp, &bp, functional(index), grid(&ctx, &mp), spin)
                    .unwrap();
                let minus =
                    Reference::new(&ctx, &mm, &bm, functional(index), grid(&ctx, &mm), spin)
                        .unwrap();
                let numerical =
                    (plus.state().energy_total() - minus.state().energy_total()) / (2. * h);
                assert!(
                    (response.energy_derivative - numerical).abs() < 1e-6,
                    "open={open} functional={index} h={h}: {} vs {numerical}",
                    response.energy_derivative
                );
                for s in 0..2 {
                    close(
                        &response.relaxed.spin[s].density,
                        &delta(
                            &plus.state().channels()[s].density,
                            &minus.state().channels()[s].density,
                            h,
                        ),
                        2e-6,
                    );
                    close(
                        &response.relaxed.spin[s].fock,
                        &delta(
                            plus.state().response_reference().fock[s],
                            minus.state().response_reference().fock[s],
                            h,
                        ),
                        2e-6,
                    );
                }
            }
            assert_eq!(reference.state().iterations(), iterations);
            let input = reference.state().response_reference();
            for s in 0..2 {
                let charge = trace_product(&response.relaxed.spin[s].density, input.overlap)
                    + trace_product(
                        &reference.state().channels()[s].density,
                        &response.integrals.overlap_derivative,
                    );
                assert!(charge.abs() < 2e-8);
            }
        }
        assert!((energies[2] - energies[3]).abs() > 1e-3);
    }
}

#[test]
fn closed_spin_reduction_translation_linearity_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let rks = Reference::new(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let uks = Reference::new(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Unrestricted,
    )
    .unwrap();
    let a = rks.directional(&direction()).unwrap();
    let b = uks.directional(&direction()).unwrap();
    assert!((a.energy_derivative - b.energy_derivative).abs() < 2e-9);
    for s in 0..2 {
        close(&a.relaxed.spin[s].density, &b.relaxed.spin[s].density, 2e-8);
    }
    let t = rks.directional(&[[0.3, -0.2, 0.1]; 2]).unwrap();
    assert!(t.energy_derivative.abs() < 2e-10);
    for s in 0..2 {
        assert!(t.relaxed.spin[s].density.max_abs() < 2e-10);
    }
    let scale = direction().map(|v| v.map(|x| -0.4 * x));
    let scaled = rks.directional(&scale).unwrap();
    assert!((scaled.energy_derivative + 0.4 * a.energy_derivative).abs() < 2e-10);
    for s in 0..2 {
        close(
            &scaled.relaxed.spin[s].density,
            &a.relaxed.spin[s]
                .density
                .axpy(-1.4, &a.relaxed.spin[s].density)
                .unwrap(),
            2e-9,
        );
    }
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| rks.directional(&direction()).unwrap());
        assert_eq!(
            result.energy_derivative.to_bits(),
            a.energy_derivative.to_bits()
        );
        for s in 0..2 {
            assert_eq!(
                result.relaxed.spin[s]
                    .density
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                a.relaxed.spin[s]
                    .density
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn full_exchange_empty_beta_matches_the_native_uhf_reference() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.7, 0., 0.)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Mixture::new("HF", 1., &[]).unwrap()),
        grid(&ctx, &mol),
        Spin::Unrestricted,
    )
    .unwrap();
    let hf =
        cphf::directional::unrestricted::molecular::Reference::new(&ctx, &mol, &basis).unwrap();
    let a = reference.directional(&direction()).unwrap();
    let b = hf.directional(&direction()).unwrap();
    assert!((a.energy_derivative - b.energy_derivative).abs() < 2e-10);
    assert!(a.relaxed.spin[1].density.max_abs() < 1e-15);
    for s in 0..2 {
        close(&a.relaxed.spin[s].density, &b.relaxed.spin[s].density, 2e-9);
    }
}

#[test]
fn combined_reference_and_direction_admission_are_exact_and_release() {
    let base = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let grid = grid(&base, &mol);
    for n in [0, 33] {
        assert!(Reference::construction_workspace_bytes(&grid, n, true).is_err());
    }
    let peak = Reference::construction_workspace_bytes(&grid, basis.n_functions(), true).unwrap();
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert!(matches!(
        Reference::new(
            &short,
            &mol,
            &basis,
            functional(1),
            grid.clone(),
            Spin::Restricted
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(peak);
    let r = Reference::new(
        &exact,
        &mol,
        &basis,
        functional(1),
        grid.clone(),
        Spin::Restricted,
    )
    .unwrap();
    let retained = exact.memory().used();
    assert!(retained > 12 << 20);
    let additional = r.workspace_bytes().unwrap();
    drop(r);
    assert_eq!(exact.memory().used(), 0);
    // Construction may need more than response. Consume spare memory only
    // after construction, then prove the exact direction ceiling independently.
    for missing in [0, 1] {
        let ctx = Ctx::new().with_memory_limit(peak.max(retained + additional));
        let r = Reference::new(
            &ctx,
            &mol,
            &basis,
            functional(1),
            grid.clone(),
            Spin::Restricted,
        )
        .unwrap();
        let reserve = ctx.memory().limit() - retained - additional + missing;
        let _occupied = Reservation::new(&ctx, reserve).unwrap();
        let before = ctx.memory().used();
        let result = r.directional(&direction());
        if missing == 0 {
            assert!(result.is_ok(), "{result:?}");
            assert!(ctx.memory().used() >= before + OUTPUT_BYTES);
        } else {
            assert!(matches!(result, Err(QError::MemoryExceeded { .. })));
        }
        drop(result);
        assert_eq!(ctx.memory().used(), before);
    }
}

#[test]
fn invalid_geometry_rank_spin_seeds_and_cancellation_release_storage() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut wrong = mol.clone();
    wrong.atoms[0].position.x += 0.1;
    assert!(matches!(
        Reference::new(
            &ctx,
            &mol,
            &basis,
            functional(0),
            grid(&ctx, &wrong),
            Spin::Restricted
        ),
        Err(QError::InvalidInput { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    let mut singular = basis.clone();
    singular.shells.push(singular.shells[0].clone());
    assert!(
        Reference::new(
            &ctx,
            &mol,
            &singular,
            functional(0),
            grid(&ctx, &mol),
            Spin::Restricted
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let open = molecule(true);
    let open_basis = BasisSet::build("STO-3G", &open).unwrap();
    assert!(
        Reference::new(
            &ctx,
            &open,
            &open_basis,
            functional(0),
            grid(&ctx, &open),
            Spin::Restricted
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let r = Reference::new(
        &ctx,
        &mol,
        &basis,
        functional(0),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let retained = ctx.memory().used();
    assert!(r.directional(&[]).is_err());
    assert!(r.directional(&[[f64::NAN; 3]; 2]).is_err());
    assert_eq!(ctx.memory().used(), retained);
    ctx.cancel_token().cancel();
    assert!(matches!(
        r.directional(&direction()),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), retained);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_kernel_and_cancellation_inside_scf_do_not_return_partial_references() {
    use crate::functional::{Density, Value};
    struct ValueOnly(Option<Ctx>);
    impl Functional for ValueOnly {
        fn name(&self) -> &'static str {
            "value-only"
        }
        fn evaluate(&self, density: &Density) -> Value {
            if let Some(ctx) = &self.0 {
                ctx.cancel_token().cancel();
            }
            Svwn.evaluate(density)
        }
    }
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let r = Reference::new(
        &ctx,
        &mol,
        &basis,
        Box::new(ValueOnly(None)),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let retained = ctx.memory().used();
    assert!(matches!(
        r.directional(&direction()),
        Err(QError::Unsupported { .. })
    ));
    assert_eq!(ctx.memory().used(), retained);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let grid = grid(&ctx, &mol);
    assert!(matches!(
        Reference::new(
            &ctx,
            &mol,
            &basis,
            Box::new(ValueOnly(Some(ctx.clone()))),
            grid,
            Spin::Restricted
        ),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contracted_cartesian_and_pure_d_shells_match_relaxed_geometry_differences() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    for pure in [false, true] {
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        let mut d =
            qemicore_basis::Shell::new(2, vec![0.4, 1.0], &[0.8, -0.1], mol.atoms[0].position, 0)
                .unwrap();
        d.pure = pure;
        basis.shells.push(d); // noncontiguous atom ownership
        let r = Reference::new(
            &ctx,
            &mol,
            &basis,
            functional(1),
            grid(&ctx, &mol),
            Spin::Restricted,
        )
        .unwrap();
        let response = r.directional(&direction()).unwrap();
        for h in [1e-4, 5e-5] {
            let (mp, bp) = moved(&mol, &basis, h);
            let (mm, bm) = moved(&mol, &basis, -h);
            let plus = Reference::new(
                &ctx,
                &mp,
                &bp,
                functional(1),
                grid(&ctx, &mp),
                Spin::Restricted,
            )
            .unwrap();
            let minus = Reference::new(
                &ctx,
                &mm,
                &bm,
                functional(1),
                grid(&ctx, &mm),
                Spin::Restricted,
            )
            .unwrap();
            assert!(
                (response.energy_derivative
                    - (plus.state().energy_total() - minus.state().energy_total()) / (2. * h))
                    .abs()
                    < 1e-6
            );
            for s in 0..2 {
                close(
                    &response.relaxed.spin[s].density,
                    &delta(
                        &plus.state().channels()[s].density,
                        &minus.state().channels()[s].density,
                        h,
                    ),
                    2e-6,
                );
                close(
                    &response.relaxed.spin[s].fock,
                    &delta(
                        plus.state().response_reference().fock[s],
                        minus.state().response_reference().fock[s],
                        h,
                    ),
                    2e-6,
                );
            }
        }
    }
}

#[test]
fn restricted_reference_refuses_a_spin_asymmetric_custom_functional() {
    use crate::functional::{Density, Value};
    struct Asymmetric;
    impl Functional for Asymmetric {
        fn name(&self) -> &'static str {
            "asymmetric"
        }
        fn evaluate(&self, density: &Density) -> Value {
            Value {
                e: 0.3 * density.rho_alpha + 0.7 * density.rho_beta,
                v_rho_alpha: 0.3,
                v_rho_beta: 0.7,
                v_sigma_aa: 0.,
                v_sigma_ab: 0.,
                v_sigma_bb: 0.,
            }
        }
    }
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let result = Reference::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Asymmetric),
        grid(&ctx, &mol),
        Spin::Restricted,
    );
    assert!(
        matches!(result, Err(QError::InvalidInput { ref field, ref message })
        if field == "cpks.molecular" && message.contains("equal physical spin Focks")),
        "{result:?}"
    );
    assert_eq!(ctx.memory().used(), 0);
}
