//! Native scalar X2C populations, independent field integration and ownership.
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::{
    QError,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        bader::{BaderBlock, BaderSpec},
        bader_convergence::{BaderConvergenceSpec, BaderConvergenceStop},
    },
    units::Length,
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_ints::relativistic::x2c::{self as native, MolecularHamiltonian};
use qemicore_mol::{Molecule, Point};
use qemicore_props::{
    bader::{Grid, Partition},
    x2c::density::Density,
};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::bader::{self, x2c};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, BaderSpec) {
    let mol = qemicore_mol::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
    let basis = BasisSet {
        name: "original scalar basin Gaussian".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let density = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
    let initial = BaderSpec {
        spacing: Length::bohr(0.5),
        padding: Length::bohr(4.),
        association_radius: Length::bohr(0.5),
    };
    (mol, basis, density, initial)
}
fn controls(tol: f64) -> BaderConvergenceSpec {
    BaderConvergenceSpec {
        population_tolerance: tol,
        count_tolerance: tol,
        expansion_cells: 1,
        max_rounds: 2,
        consecutive_rounds: 2,
    }
}
fn integral(
    ctx: &Ctx,
    h: &MolecularHamiltonian<'_>,
    p: &Matrix<f64>,
    grid: &Grid,
) -> (f64, Vec<f64>) {
    let gaussian = Gaussian::new(ctx, h.expansion.basis()).unwrap();
    let sampler = Density::new(ctx, h, &gaussian, p).unwrap();
    let points: Vec<_> = (0..grid.len()).map(|i| grid.point(i).unwrap()).collect();
    let mut rho = vec![0.; grid.len()];
    sampler.density_into(ctx, &points, &mut rho).unwrap();
    (rho.iter().sum::<f64>() * grid.cell_volume(), rho)
}
fn grid(data: &BaderBlock) -> Grid {
    Grid::new(
        data.origin_bohr.map(Length::bohr),
        [Length::bohr(data.spacing_bohr); 3],
        data.counts,
    )
    .unwrap()
}
fn near(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() < tolerance, "{a:.16e} != {b:.16e}");
}

#[test]
fn fixed_native_populations_match_independent_samples_and_keep_source_identity() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    for finite in [false, true] {
        let nuclei = native::GaussianNuclei::from_rms_radii(&[Length::bohr(0.03)]).unwrap();
        let h = if finite {
            native::gaussian_nuclear_hamiltonian(&reference, &mol, &basis, &nuclei)
        } else {
            native::point_nuclear_hamiltonian(&reference, &mol, &basis)
        }
        .unwrap();
        let ctx = Ctx::new();
        let owned = x2c::charges(&ctx, &mol, &h, &p, initial, None).unwrap();
        let data = owned.value();
        assert_eq!(data.method, bader::METHOD);
        assert_eq!(data.density, x2c::DENSITY);
        assert_eq!(data.geometry_hash, mol.content_hash().unwrap().to_hex());
        assert!(
            data.spin.is_none() && data.expected_spin.is_none() && data.integrated_spin.is_none()
        );
        let g = grid(data);
        let (expected, rho) = integral(&reference, &h, &p, &g);
        let partition = Partition::new(&reference, &g, &rho).unwrap();
        let mut values = vec![0.; partition.basins().len()];
        partition
            .integrate_into(&reference, &rho, &mut values)
            .unwrap();
        assert_eq!(values.len(), 1);
        near(data.electrons, expected, 3e-12);
        near(data.basins[0].population, values[0], 3e-12);
        near(data.electrons, 2., 3e-10);
        assert_eq!(data.basins[0].atom, Some(0));
        assert!(data.basins[0].spin.is_none());
        near(data.charges[0].unwrap(), 2. - values[0], 3e-12);
        let ordinary = bader::charges(&reference, &mol, &basis, &p, None, initial).unwrap();
        assert!((data.basins[0].maximum_density - ordinary.basins[0].maximum_density).abs() > 1e-6);
        let text = serde_json::to_string(data).unwrap();
        assert_eq!(*data, serde_json::from_str::<BaderBlock>(&text).unwrap());
        assert_eq!(
            ctx.memory().used(),
            bader::owned::output_bytes(1, 0).unwrap()
        );
        drop(owned);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ordinary_lift_limit_preserves_full_fixed_and_refined_records() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let mut h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    h.large_component = h.expansion.transformation().clone();
    h.small_component = Matrix::zeros(h.large_component.rows(), 1);
    for controls in [None, Some(controls(1e-6)), Some(controls(1e-17))] {
        let ctx = Ctx::new();
        let mut old = bader::owned::charges(&ctx, &mol, &basis, &p, None, initial, controls)
            .unwrap()
            .into_value();
        let got = x2c::charges(&ctx, &mol, &h, &p, initial, controls).unwrap();
        old.density = x2c::DENSITY.into();
        assert_eq!(
            serde_json::to_vec(&old).unwrap(),
            serde_json::to_vec(got.value()).unwrap()
        );
    }
}

#[test]
fn every_refinement_corner_matches_direct_scalar_quadrature() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    for tolerance in [1e-6, 1e-17] {
        let ctx = Ctx::new();
        let result = x2c::charges(&ctx, &mol, &h, &p, initial, Some(controls(tolerance))).unwrap();
        let history = result.value().convergence.as_ref().unwrap();
        assert_eq!(history.history.len(), 2);
        assert_eq!(
            history.stop,
            if tolerance > 1e-10 {
                BaderConvergenceStop::Converged
            } else {
                BaderConvergenceStop::RoundLimit
            }
        );
        for round in &history.history {
            for sample in &round.samples {
                let origin =
                    sample.bounds_bohr[0].map(|x| Length::bohr(x + sample.spacing_bohr * 0.5));
                let g = Grid::new(
                    origin,
                    [Length::bohr(sample.spacing_bohr); 3],
                    sample.counts,
                )
                .unwrap();
                let (electrons, _) = integral(&reference, &h, &p, &g);
                near(sample.electron_difference, electrons - 2., 2e-11);
                near(sample.charges[0].unwrap(), 2. - electrons, 2e-11);
                assert!(sample.spin.is_none() && sample.spin_difference.is_none());
            }
        }
        assert_eq!(history.history[1].samples[0], history.history[0].samples[3]);
        assert_eq!(
            history.history[1].samples[3].charges,
            result.value().charges
        );
        assert_eq!(
            ctx.memory().used(),
            bader::owned::output_bytes(1, 2).unwrap()
        );
    }
}

#[test]
fn unresolved_maxima_and_strict_histories_are_not_reassigned_or_discarded() {
    let reference = Ctx::new();
    let (mol, basis, p, mut initial) = fixture();
    initial.spacing = Length::bohr(0.6);
    initial.padding = Length::bohr(1.1); // no sample at the nuclear centre
    initial.association_radius = Length::bohr(1e-9);
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let ctx = Ctx::new();
    for controls in [None, Some(controls(10.))] {
        let owned = x2c::charges(&ctx, &mol, &h, &p, initial, controls).unwrap();
        let data = owned.value();
        assert_eq!(data.charges, vec![None]);
        assert!(data.basins.iter().all(|b| b.atom.is_none()));
        near(data.unassigned_electrons, data.electrons, 3e-12);
        if let Some(c) = &data.convergence {
            assert_eq!(c.stop, BaderConvergenceStop::RoundLimit);
            assert_eq!(c.history.len(), 2);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_ancestor_budgets_keep_only_owned_output() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    for controls in [None, Some(controls(1e-6))] {
        let bytes = x2c::workspace_bytes(&reference, &mol, 1, initial, controls).unwrap();
        let output = bader::owned::output_bytes(1, controls.map_or(0, |c| c.max_rounds)).unwrap();
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(bytes + held - 1);
            let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
            assert!(matches!(
                x2c::charges(&short, &mol, &h, &p, initial, controls),
                Err(QError::MemoryExceeded { .. })
            ));
            assert_eq!(short.memory().used(), held);
            drop(prior);
            let exact = Ctx::new().with_memory_limit(bytes + held);
            let prior = (held > 0).then(|| exact.reserve_memory(held).unwrap());
            let owned = x2c::charges(&exact, &mol, &h, &p, initial, controls).unwrap();
            assert_eq!(exact.memory().used(), output + held);
            assert!(matches!(
                x2c::charges(&exact, &mol, &h, &p, initial, controls),
                Err(QError::MemoryExceeded { .. })
            ));
            let (data, owner) = owned.into_parts();
            assert_eq!(exact.memory().used(), output + held);
            drop(data);
            drop(owner);
            drop(prior);
            assert_eq!(exact.memory().used(), 0);
        }
        let root = Ctx::new().with_memory_limit(bytes);
        let child = root.reserve_memory(bytes).unwrap();
        let owned = x2c::charges(&child, &mol, &h, &p, initial, controls).unwrap();
        drop(child);
        assert_eq!(root.memory().used(), bytes);
        drop(owned);
        assert_eq!(root.memory().used(), 0);
    }
}

struct Cancel {
    root: Ctx,
    stage: &'static str,
    leave: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && matches!(
                (&p.detail, self.leave),
                (Detail::Enter, false) | (Detail::Leave { .. }, true)
            )
        {
            assert!(self.root.memory().used() > 0);
            self.root.cancel_token().cancel();
        }
    }
}
#[test]
fn live_stage_entry_and_exit_cancellation_release_every_owner() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    for stage in ["population/bader", "population/bader/convergence"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                stage,
                leave,
            }));
            let controls = stage.ends_with("convergence").then(|| controls(1e-6));
            assert!(matches!(
                x2c::charges(&ctx, &mol, &h, &p, initial, controls),
                Err(QError::Cancelled { .. })
            ));
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn bad_density_attachment_controls_and_pre_cancel_are_typed_refusals() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let ctx = Ctx::new();
    for value in [f64::NAN, -2., 1., f64::INFINITY] {
        let bad = Matrix::from_col_major(1, 1, vec![value]).unwrap();
        assert!(x2c::charges(&ctx, &mol, &h, &bad, initial, None).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut moved = mol.clone();
    moved.atoms[0].position = Point::bohr(0.1, 0., 0.);
    assert!(x2c::charges(&ctx, &moved, &h, &p, initial, None).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut bad = controls(1e-6);
    bad.max_rounds = usize::MAX;
    assert!(x2c::charges(&ctx, &mol, &h, &p, initial, Some(bad)).is_err());
    for n in [0, 129, usize::MAX] {
        assert!(x2c::workspace_bytes(&ctx, &mol, n, initial, None).is_err());
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        x2c::charges(&ctx, &mol, &h, &p, initial, None),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_five_native_scf_families_supply_their_actual_total_without_spin_relabeling() {
    use qemicore_scf::x2c as scf;
    for family in ["RHF", "UHF", "ROHF", "RKS", "UKS"] {
        let open = ["UHF", "ROHF", "UKS"].contains(&family);
        let mol = qemicore_mol::io::xyz::parse(
            if open { "Li 0 0 0" } else { "He 0 0 0" },
            0,
            if open { 2 } else { 1 },
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let settings = scf::Settings {
            max_iterations: 256,
            ..scf::Settings::default()
        };
        let initial = BaderSpec {
            spacing: Length::bohr(0.7),
            padding: Length::bohr(2.1),
            association_radius: Length::bohr(0.5),
        };
        let check = |h: &MolecularHamiltonian<'_>, total: &Matrix<f64>| {
            let before = ctx.memory().used();
            let got = x2c::charges(&ctx, &mol, h, total, initial, None).unwrap();
            assert_eq!(got.value().density, x2c::DENSITY);
            near(
                got.value().expected_electrons,
                f64::from(mol.n_electrons().unwrap()),
                1e-14,
            );
            assert!(
                got.value().spin.is_none() && got.value().basins.iter().all(|b| b.spin.is_none())
            );
            let (expected, _) = integral(&ctx, h, total, &grid(got.value()));
            near(got.value().electrons, expected, 3e-11);
            drop(got);
            assert_eq!(ctx.memory().used(), before);
        };
        let both = |h: &MolecularHamiltonian<'_>, alpha: &Matrix<f64>, beta: &Matrix<f64>| {
            // Every family tested here has an occupied beta channel. Supplying
            // only alpha must not silently become a full molecular population.
            assert!(x2c::charges(&ctx, &mol, h, alpha, initial, None).is_err());
            check(h, &alpha.axpy(1., beta).unwrap());
        };
        match family {
            "RHF" => {
                let state = scf::run_rhf(&ctx, &mol, &basis, settings).unwrap();
                check(&state.hamiltonian, state.density());
            }
            "UHF" => {
                let state = scf::run_uhf(&ctx, &mol, &basis, settings).unwrap();
                both(
                    &state.hamiltonian,
                    &state.alpha().density,
                    &state.beta().density,
                );
            }
            "ROHF" => {
                let state = scf::run_rohf(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    qemicore_scf::rohf::Convention::Roothaan,
                )
                .unwrap();
                both(
                    &state.hamiltonian,
                    state.density_alpha(),
                    state.density_beta(),
                );
            }
            _ => {
                let state = qemicore_dft::x2c::run(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    if open {
                        qemicore_dft::x2c::Spin::Unrestricted
                    } else {
                        qemicore_dft::x2c::Spin::Restricted
                    },
                    Box::new(qemicore_dft::functional::pbe::Pbe0),
                    qemicore_dft::grid::GridSettings::coarse(),
                )
                .unwrap();
                both(
                    &state.state.hamiltonian,
                    &state.state.alpha().density,
                    &state.state.beta().density,
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_owned_population_history_is_worker_identical() {
    let reference = Ctx::new();
    let (mol, basis, p, initial) = fixture();
    let h = native::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let mut previous = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let bytes = pool.install(|| {
            let ctx = Ctx::new();
            let owned = x2c::charges(&ctx, &mol, &h, &p, initial, Some(controls(1e-6))).unwrap();
            serde_json::to_vec(owned.value()).unwrap()
        });
        if let Some(old) = &previous {
            assert_eq!(&bytes, old);
        }
        previous = Some(bytes);
    }
}
