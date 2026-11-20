//! The native bare AO source composes with handoffs and finite-input enclosures.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_corr::{
    active::{self, ActiveHamiltonian},
    ao2mo::{self, x2c},
    casci,
};
use qemicore_dft::{functional::mixture::Mixture, grid::GridSettings, x2c as ks};
use qemicore_ints::relativistic::x2c::{GaussianNuclei, NuclearModel};
use qemicore_mol::Molecule;
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::{comparison, projection},
};
use qemicore_scf::x2c as scf;
use qemicore_tensor::dense::Matrix;

fn system(finite: bool) -> (Molecule, BasisSet, NuclearModel) {
    let mol = qemicore_mol::io::xyz::parse("Li 0 0 0\nH 0.1 -0.05 1.6", 0, 1).unwrap();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let model = if finite {
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&[Length::bohr(0.2), Length::bohr(0.4)]).unwrap(),
        )
    } else {
        NuclearModel::Point
    };
    (mol, b, model)
}

fn frame(
    ctx: &Ctx,
    mol: &Molecule,
    b: &BasisSet,
    model: &NuclearModel,
    dft: bool,
    direct: bool,
) -> (Matrix<f64>, f64) {
    let settings = scf::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct,
        ..Default::default()
    };
    if dft {
        let r = ks::run_with_nuclei(
            ctx,
            mol,
            b,
            settings,
            ks::Spin::Restricted,
            Box::new(Mixture::new("PBE0", 0.23, &[(0.37, "slater"), (0.4, "pbe-c")]).unwrap()),
            GridSettings {
                radial: 12,
                angular_degree: 9,
                prune: true,
            },
            model,
        )
        .unwrap();
        (r.state.alpha().coefficients.clone(), r.state.energy_total())
    } else {
        let r = scf::run_rhf_with_nuclei(ctx, mol, b, settings, model).unwrap();
        (r.coefficients().clone(), r.energy_total())
    }
}

fn determinant_energy(one: &Matrix<f64>, two: &[f64], occupied: usize) -> f64 {
    let n = one.rows();
    let mut energy = 0.;
    for i in 0..occupied {
        energy += 2. * one.get(i, i);
        for j in 0..occupied {
            energy += 2. * two[((i * n + i) * n + j) * n + j] - two[((i * n + j) * n + j) * n + i];
        }
    }
    energy
}

#[test]
fn bare_source_reconstructs_actual_hf_ks_handoffs_without_fock_or_scalar_contamination() {
    for finite in [false, true] {
        for dft in [false, true] {
            for direct in [false, true] {
                let ctx = Ctx::new();
                let (mol, b, model) = system(finite);
                let (c, classical) = frame(&ctx, &mol, &b, &model, dft, direct);
                let s = x2c::source::assemble(&ctx, &mol, &b, &model).unwrap();
                let h = x2c::assemble(&ctx, &mol, &b, &model, &c).unwrap();
                let one = ao2mo::one_electron(s.one_body(), &c).unwrap();
                let two = ao2mo::full(&ctx, s.two_body(), &c).unwrap();
                assert_eq!(one.as_slice(), h.one_body().as_slice());
                assert_eq!(two, h.two_body());
                assert_eq!(
                    s.nuclear_repulsion().to_bits(),
                    h.nuclear_repulsion().to_bits()
                );
                assert_eq!(s.nuclear_model(), h.nuclear_model());
                assert_eq!(s.occupation(), h.occupation());
                let metric = ao2mo::one_electron(s.overlap(), &c).unwrap();
                assert!(
                    metric
                        .axpy(-1., &Matrix::identity(c.cols()))
                        .unwrap()
                        .max_abs()
                        < 1e-10
                );
                let electronic = determinant_energy(&one, &two, 2);
                let expected = electronic + s.nuclear_repulsion();
                if dft {
                    assert!((expected - classical).abs() > 1e-4);
                } else {
                    assert!((expected - classical).abs() < 2e-9);
                }
                assert!((electronic - classical).abs() > 0.1);
                drop(h);
                drop(s);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

fn ground(ctx: &Ctx, h: &ActiveHamiltonian, occupied: usize) -> f64 {
    casci::run(
        ctx,
        h,
        casci::Sector {
            alpha: occupied,
            beta: occupied,
        },
    )
    .unwrap()
    .energy
}

fn compare(ctx: &Ctx, s: &x2c::source::Source, c: &Matrix<f64>, full: bool) {
    let n = c.cols();
    let occupied = s.occupation().alpha;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let space = if full {
        Space {
            core: 0,
            active: (1 << n) - 1,
        }
    } else {
        Space {
            core: 1,
            active: 0b1110,
        }
    };
    let source = comparison::Source {
        one_body: s.one_body(),
        two_body: s.two_body(),
        coefficients: c,
    };
    let plan = comparison::work_plan(n, n, sector, space).unwrap();
    let target = projection::run(ctx, source, space).unwrap();
    let mut trial = vec![0.; plan.selected_dimension];
    trial[0] = 1.;
    let got = comparison::run(
        ctx,
        source,
        sector,
        space,
        &trial,
        comparison::Active {
            one_body: &target.one_body,
            two_body: &target.two_body,
            scalar_ha: target.core_energy,
        },
    )
    .unwrap();
    let complete = active::hamiltonian(
        ctx,
        s.one_body(),
        s.two_body(),
        c,
        &active::ActiveSpace {
            core: vec![],
            active: (0..n).collect(),
            electrons: 2 * occupied,
        },
    )
    .unwrap();
    let reference = ground(ctx, &complete, occupied);
    let active_occupied = occupied - usize::from(!full);
    let target = ActiveHamiltonian {
        one_body: target.one_body,
        two_body: target.two_body,
        core_energy: target.core_energy,
    };
    let selected = ground(ctx, &target, active_occupied);
    // Independent f64 eigensolves are consistency witnesses, not interval proofs.
    assert!(reference >= selected - got.minus_ha() - 2e-9);
    assert!(reference <= selected + got.plus_ha() + 2e-9);
    assert_eq!(
        got.active_scalar_ha().to_bits(),
        target.core_energy.to_bits()
    );
    assert_eq!(
        got.reference().dimensions(),
        (plan.full_dimension, plan.selected_dimension)
    );
    assert_eq!(got.reference().sector(), sector);
    assert_eq!(got.reference().space(), space);
    assert_eq!(
        got.plus_ha().to_bits(),
        got.operator_mismatch_upper_ha().to_bits()
    );
    if full {
        assert!(got.reference().complement_lower_ha().is_none());
        assert_eq!(got.reference().loss_upper_ha().to_bits(), 0f64.to_bits());
        assert!((reference - selected).abs() < 2e-9);
    } else {
        assert!(got.reference().complement_lower_ha().is_some());
        assert!(target.core_energy.abs() > 1.);
    }
    let mut wrong = target.clone();
    wrong.core_energy += s.nuclear_repulsion();
    let wrong = comparison::run(
        ctx,
        source,
        sector,
        space,
        &trial,
        comparison::Active {
            one_body: &wrong.one_body,
            two_body: &wrong.two_body,
            scalar_ha: wrong.core_energy,
        },
    )
    .unwrap();
    assert!(wrong.operator_mismatch_upper_ha() >= 0.99 * s.nuclear_repulsion());
    assert!(wrong.operator_mismatch_upper_ha() > got.operator_mismatch_upper_ha() + 0.1);
}

#[test]
fn original_ao_source_feeds_enclosed_projection_and_actual_operator_comparison() {
    for finite in [false, true] {
        for dft in [false, true] {
            let ctx = Ctx::new();
            let (mol, b, model) = system(finite);
            let (mut c, _) = frame(&ctx, &mol, &b, &model, dft, true);
            let s = x2c::source::assemble(&ctx, &mol, &b, &model).unwrap();
            for rotate in [false, true] {
                if rotate {
                    let (a, b) = 0.29_f64.sin_cos();
                    for i in 0..c.rows() {
                        let (p, q) = (c.get(i, 0), c.get(i, 2));
                        c.set(i, 0, b * p + a * q);
                        c.set(i, 2, -a * p + b * q);
                    }
                }
                for full in [false, true] {
                    compare(&ctx, &s, &c, full);
                }
            }
            drop(s);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
