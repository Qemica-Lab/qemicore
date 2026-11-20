use super::*;
use crate::{
    functional::{b3lyp, lda, mixture::Mixture, pbe},
    grid::GridSettings,
};
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Molecule, Point};

mod guards;

#[test]
fn sampled_directional_product_rule_matches_native_geometry_sampler() {
    use crate::xc::sampled;
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, settings()).unwrap();
    let mut p = densities(basis.n_functions());
    // The generic boundary requires exact symmetry, not tolerance symmetry.
    for matrix in &mut p {
        for i in 0..matrix.rows() {
            for j in 0..i {
                matrix.set(i, j, matrix.get(j, i));
            }
        }
    }
    let u = direction().map(|v| v.map(Length::as_bohr));
    let partition = becke::Direction::new(&grid.partition, &u);
    let mut scratch = becke::DirectionScratch::new(mol.len());
    let dw: Vec<f64> = grid
        .points
        .iter()
        .enumerate()
        .map(|(i, &point)| {
            grid.unpartitioned[i]
                * partition
                    .weight(grid.owners[i], point, &mut scratch)
                    .derivative
        })
        .collect();
    for (native, shared) in [
        (
            Box::new(lda::Svwn) as Box<dyn Functional>,
            Box::new(lda::Svwn) as Box<dyn Functional>,
        ),
        (Box::new(pbe::Pbe), Box::new(pbe::Pbe)),
        (Box::new(pbe::Pbe0), Box::new(pbe::Pbe0)),
    ] {
        let native = Integrator::new(&ctx, native, grid.clone(), &basis).unwrap();
        let sampled = sampled::Integrator::new(
            &ctx,
            shared,
            &crate::basis_eval::Gaussian::new(&ctx, &basis).unwrap(),
            &grid.points,
            &grid.weights,
            0,
        )
        .unwrap();
        let (values, gradients, _) = native.terms(&ctx, p.each_ref(), &u).unwrap();
        let gaussian = crate::basis_eval::Gaussian::new(&ctx, &basis).unwrap();
        let centers: Vec<_> = basis.shells.iter().map(|s| direction()[s.atom]).collect();
        let velocities: Vec<_> = grid
            .owners
            .iter()
            .map(|&owner| direction()[owner])
            .collect();
        let basis_direction =
            crate::basis_eval::GaussianDirection::new(&ctx, &gaussian, &centers).unwrap();
        let table = qemicore_tensor::basis::evaluate_direction(
            &ctx,
            &basis_direction,
            &grid.points,
            &velocities,
            true,
        )
        .unwrap();
        for (a, b) in table.values.iter().zip(&values) {
            assert!((a - b).abs() < 2e-12);
        }
        if native.xc.gradients {
            for (a, b) in table.gradients.as_ref().unwrap().iter().zip(&gradients) {
                assert!((a - b).abs() < 2e-12);
            }
        }
        let tangent = sampled::directional::Direction {
            values: &table.values,
            gradients: table.gradients.as_deref(),
            weights: &dw,
        };
        let expected = native.response(&ctx, p.each_ref(), &direction()).unwrap();
        let actual = sampled
            .directional_response(&ctx, p.each_ref(), tangent)
            .unwrap();
        assert!((actual.energy_derivative - expected.energy_derivative).abs() < 2e-11);
        close(&actual.potential, &expected.potential, 2e-11);
    }
}

#[test]
fn shape_only_direction_estimates_equal_live_tables_and_bound_larger_grids() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for f in [
        Box::new(lda::Svwn) as Box<dyn Functional>,
        Box::new(pbe::Pbe0),
    ] {
        let grid = MolecularGrid::build(&ctx, &mol, settings()).unwrap();
        let points = grid.len();
        let r = Integrator::new(&ctx, f, grid, &basis).unwrap();
        for closed in [false, true] {
            assert_eq!(
                r.workspace_bytes(closed).unwrap(),
                Integrator::estimate_workspace_bytes(
                    basis.n_functions(),
                    points,
                    mol.len(),
                    closed
                )
                .unwrap()
            );
            assert_eq!(
                r.output_bytes(closed).unwrap(),
                Integrator::estimate_output_bytes(basis.n_functions(), closed).unwrap()
            );
            assert!(
                Integrator::estimate_workspace_bytes(
                    basis.n_functions(),
                    settings().max_points(mol.len()).unwrap(),
                    mol.len(),
                    closed
                )
                .unwrap()
                    >= r.workspace_bytes(closed).unwrap()
            );
        }
    }
    for (n, p, a) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (usize::MAX, usize::MAX, usize::MAX),
    ] {
        assert!(Integrator::estimate_workspace_bytes(n, p, a, false).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.1, -0.2)).unwrap(),
            Atom::new("He", Point::bohr(0.8, -0.2, 0.3)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap()
}

fn settings() -> GridSettings {
    GridSettings {
        radial: 18,
        angular_degree: 11,
        prune: false,
    }
}

fn functionals() -> Vec<Box<dyn Functional>> {
    vec![
        Box::new(lda::Slater),
        Box::new(lda::VwnCorrelation),
        Box::new(lda::Pw92Correlation),
        Box::new(lda::Svwn),
        Box::new(b3lyp::B88Gradient),
        Box::new(b3lyp::B88),
        Box::new(b3lyp::Lyp),
        Box::new(b3lyp::B3lyp),
        Box::new(pbe::PbeExchange),
        Box::new(pbe::PbeCorrelation),
        Box::new(pbe::Pbe),
        Box::new(pbe::Pbe0),
        Box::new(pbe::PbeExchangeGradient),
        Box::new(pbe::PbeExchangeVwn),
        Box::new(
            Mixture::new(
                "geometry",
                0.23,
                &[(0.77, "slater"), (0.4, "pbe-c"), (0.6, "lyp")],
            )
            .unwrap(),
        ),
    ]
}

fn direction() -> [[Length; 3]; 2] {
    [[0.3, -0.2, 0.1], [-0.15, 0.07, 0.25]].map(|v| v.map(Length::bohr))
}

fn densities(n: usize) -> [Matrix<f64>; 2] {
    std::array::from_fn(|s| {
        let mut p = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let v = 0.01 * ((i + s + 1) as f64).sin() * ((j + s + 1) as f64).sin();
                p.set(
                    i,
                    j,
                    v + if i == j {
                        0.2 + 0.06 * (i + s) as f64
                    } else {
                        0.0
                    },
                );
            }
        }
        p
    })
}

fn moved(mol: &Molecule, basis: &BasisSet, u: &[[Length; 3]], t: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, v) in mol.atoms.iter_mut().zip(u) {
        a.position.x += t * v[0].as_bohr();
        a.position.y += t * v[1].as_bohr();
        a.position.z += t * v[2].as_bohr();
    }
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

fn close(a: &XcPotential, b: &XcPotential, tolerance: f64) {
    for (a, b) in [(a.alpha(), b.alpha()), (a.beta(), b.beta())] {
        for (i, (&a, &b)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "entry {i}: {a:.16e} vs {b:.16e}; gate {tolerance}"
            );
        }
    }
}

fn bits(a: &XcPotential, b: &XcPotential) {
    for (a, b) in [(a.alpha(), b.alpha()), (a.beta(), b.beta())] {
        assert_eq!(
            a.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

fn difference(plus: &XcPotential, minus: &XcPotential, h: f64) -> XcPotential {
    let matrix = |a: &Matrix<f64>, b: &Matrix<f64>| {
        Matrix::from_col_major(
            a.rows(),
            a.cols(),
            a.as_slice()
                .iter()
                .zip(b.as_slice())
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect(),
        )
        .unwrap()
    };
    XcPotential::PerSpin {
        alpha: matrix(plus.alpha(), minus.alpha()),
        beta: matrix(plus.beta(), minus.beta()),
    }
}

#[test]
fn all_native_functionals_match_two_rebuilt_geometry_steps() {
    // Absolute gates fixed before first execution. No reconverged density or
    // geometry derivative helper is used by the independent ordinary potential.
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let p = densities(basis.n_functions());
    for (index, functional) in functionals().into_iter().enumerate() {
        let prepared = Integrator::new(
            &ctx,
            functional,
            MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
            &basis,
        )
        .unwrap();
        for closed in [false, true] {
            let reference = [&p[0], if closed { &p[0] } else { &p[1] }];
            let response = if closed {
                prepared.response_closed(&ctx, &p[0], &direction())
            } else {
                prepared.response(&ctx, reference, &direction())
            }
            .unwrap();
            for h in [2e-4, 1e-4] {
                let samples = [-h, h].map(|t| {
                    let (m, b) = moved(&mol, &basis, &direction(), t);
                    let f = functionals().into_iter().nth(index).unwrap();
                    XcIntegrator::new(
                        &ctx,
                        f,
                        MolecularGrid::build(&ctx, &m, settings()).unwrap(),
                        &b,
                    )
                    .unwrap()
                    .evaluate(&ctx, reference[0], reference[1])
                    .unwrap()
                });
                eprintln!(
                    "geometry {} closed={closed} h={h}",
                    prepared.integrator().name()
                );
                close(
                    &response.potential,
                    &difference(&samples[1].potential, &samples[0].potential, h),
                    2e-7,
                );
                // Fixed before execution: energy product rule at BOTH steps.
                let numerical = (samples[1].energy - samples[0].energy) / (2.0 * h);
                assert!((response.energy_derivative - numerical).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn translation_linearity_spin_limits_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let prepared = Integrator::new(
        &ctx,
        Box::new(pbe::Pbe0),
        MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
        &basis,
    )
    .unwrap();
    let p = densities(basis.n_functions());
    let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());
    let translate = [[Length::bohr(0.37); 3]; 2];
    let translation = prepared.response(&ctx, [&p[0], &p[1]], &translate).unwrap();
    assert!(translation.energy_derivative.abs() < 2e-13);
    close(
        &translation.potential,
        &XcPotential::Same(zero.clone()),
        2e-13,
    );
    let u = direction();
    let scaled = u.map(|v| v.map(|x| Length::bohr(-0.4 * x.as_bohr() + 0.37)));
    let original = prepared.response(&ctx, [&p[0], &p[1]], &u).unwrap();
    let changed = prepared.response(&ctx, [&p[0], &p[1]], &scaled).unwrap();
    let expected = XcPotential::PerSpin {
        alpha: original
            .potential
            .alpha()
            .axpy(-1.4, original.potential.alpha())
            .unwrap(),
        beta: original
            .potential
            .beta()
            .axpy(-1.4, original.potential.beta())
            .unwrap(),
    };
    close(&changed.potential, &expected, 2e-12);
    assert!((changed.energy_derivative + 0.4 * original.energy_derivative).abs() < 2e-12);
    let closed = prepared.response_closed(&ctx, &p[0], &u).unwrap();
    let both = prepared.response(&ctx, [&p[0], &p[0]], &u).unwrap();
    assert_eq!(
        closed.energy_derivative.to_bits(),
        both.energy_derivative.to_bits()
    );
    bits(
        &closed.potential,
        &XcPotential::Same(both.potential.alpha().clone()),
    );
    let one = prepared.response(&ctx, [&p[0], &zero], &u).unwrap();
    let swapped = prepared.response(&ctx, [&zero, &p[0]], &u).unwrap();
    assert!((one.energy_derivative - swapped.energy_derivative).abs() < 2e-12);
    close(
        &one.potential,
        &XcPotential::PerSpin {
            alpha: swapped.potential.beta().clone(),
            beta: swapped.potential.alpha().clone(),
        },
        2e-12,
    );
    let empty = prepared.response(&ctx, [&zero, &zero], &u).unwrap();
    assert_eq!(empty.energy_derivative.to_bits(), 0.0_f64.to_bits());
    close(&empty.potential, &XcPotential::Same(zero), 0.0);
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| prepared.response(&ctx, [&p[0], &p[1]], &u).unwrap());
        bits(&result.potential, &original.potential);
        assert_eq!(
            result.energy_derivative.to_bits(),
            original.energy_derivative.to_bits()
        );
    }
}

fn custom_grid(mol: &Molecule) -> MolecularGrid {
    let points = vec![
        Point::bohr(-0.3, 0.4, 0.2),
        Point::bohr(0.6, -0.4, 0.5),
        Point::bohr(0.2, 0.3, -0.5),
        mol.atoms[0].position,
    ];
    let owners = vec![1, 0, 1, 0];
    let unpartitioned = vec![0.4, 0.5, 0.6, 0.1];
    let partition = becke::Partition::new(mol);
    let weights = points
        .iter()
        .zip(&owners)
        .zip(&unpartitioned)
        .map(|((&p, &o), &w)| w * partition.weight(o, p))
        .collect();
    MolecularGrid {
        points,
        weights,
        owners,
        unpartitioned,
        partition,
        settings: settings(),
    }
}

fn transport_grid(
    grid: &MolecularGrid,
    mol: &Molecule,
    u: &[[Length; 3]],
    t: f64,
) -> MolecularGrid {
    let mut grid = grid.clone();
    grid.partition = becke::Partition::new(mol);
    for (i, p) in grid.points.iter_mut().enumerate() {
        let v = u[grid.owners[i]];
        p.x += t * v[0].as_bohr();
        p.y += t * v[1].as_bohr();
        p.z += t * v[2].as_bohr();
        grid.weights[i] = grid.unpartitioned[i] * grid.partition.weight(grid.owners[i], *p);
    }
    grid
}

#[test]
fn contracted_cartesian_and_pure_s_through_i_match_displacements() {
    let ctx = Ctx::new();
    let mol = molecule();
    let grid = custom_grid(&mol);
    for pure in [false, true] {
        for l in 0..=6 {
            let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
            let mut shell =
                Shell::new(l, vec![0.5, 1.1], &[0.8, -0.1], mol.atoms[0].position, 0).unwrap();
            shell.pure = pure;
            basis.shells.push(shell); // deliberately noncontiguous atom ownership
            let p = densities(basis.n_functions());
            let prepared = Integrator::new(&ctx, Box::new(pbe::Pbe), grid.clone(), &basis).unwrap();
            let response = prepared
                .response(&ctx, [&p[0], &p[1]], &direction())
                .unwrap();
            for h in [2e-4, 1e-4] {
                let samples = [-h, h].map(|t| {
                    let (m, b) = moved(&mol, &basis, &direction(), t);
                    XcIntegrator::new(
                        &ctx,
                        Box::new(pbe::Pbe),
                        transport_grid(&grid, &m, &direction(), t),
                        &b,
                    )
                    .unwrap()
                    .evaluate(&ctx, &p[0], &p[1])
                    .unwrap()
                });
                close(
                    &response.potential,
                    &difference(&samples[1].potential, &samples[0].potential, h),
                    2e-7,
                );
                let numerical = (samples[1].energy - samples[0].energy) / (2.0 * h);
                assert!((response.energy_derivative - numerical).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn rotation_and_atom_relabeling_preserve_scalar_ao_response() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap(); // s AOs, scalar under rotations
    let grid = custom_grid(&mol);
    let p = densities(basis.n_functions());
    let u = direction();
    let initial = Integrator::new(&ctx, Box::new(b3lyp::B3lyp), grid.clone(), &basis).unwrap();
    let result = initial.response(&ctx, [&p[0], &p[1]], &u).unwrap();
    let rotate = |p: Point| Point::bohr(0.6 * p.x - 0.8 * p.y, 0.8 * p.x + 0.6 * p.y, p.z);
    let mut mol = mol.clone();
    for a in &mut mol.atoms {
        a.position = rotate(a.position);
    }
    mol.atoms.swap(0, 1);
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.atom = 1 - shell.atom;
        shell.center = rotate(shell.center);
    }
    let mut grid = grid;
    grid.partition = becke::Partition::new(&mol);
    for i in 0..grid.len() {
        grid.points[i] = rotate(grid.points[i]);
        grid.owners[i] = 1 - grid.owners[i];
        grid.weights[i] =
            grid.unpartitioned[i] * grid.partition.weight(grid.owners[i], grid.points[i]);
    }
    let mut u = u.map(|v| {
        let p = rotate(Point::bohr(v[0].as_bohr(), v[1].as_bohr(), v[2].as_bohr()));
        [p.x, p.y, p.z].map(Length::bohr)
    });
    u.swap(0, 1);
    let transformed = Integrator::new(&ctx, Box::new(b3lyp::B3lyp), grid, &basis).unwrap();
    let got = transformed.response(&ctx, [&p[0], &p[1]], &u).unwrap();
    assert!((got.energy_derivative - result.energy_derivative).abs() < 2e-12);
    close(&result.potential, &got.potential, 2e-12);
}

#[test]
fn zero_gradient_gga_limit_matches_geometry_differences() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.7, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut grid = custom_grid(&mol);
    grid.points = vec![Point::bohr(0.0, 0.0, 0.0)];
    grid.owners = vec![0];
    grid.unpartitioned = vec![0.8];
    grid.weights = vec![0.8 * grid.partition.weight(0, grid.points[0])];
    let mut density = Matrix::zeros(2, 2);
    density.set(0, 0, 0.5);
    density.set(1, 1, 0.5);
    let u = [[0.0, 0.0, 0.0], [0.3, 0.2, 0.1]].map(|v| v.map(Length::bohr));
    for index in [5, 7, 10, 11, 14] {
        let prepared = Integrator::new(
            &ctx,
            functionals().into_iter().nth(index).unwrap(),
            grid.clone(),
            &basis,
        )
        .unwrap();
        let mut scratch = crate::xc::Scratch::new(2);
        let g = prepared.xc.density_gradient(
            &prepared.values,
            &density,
            0,
            prepared.values.row(0),
            &mut scratch,
        );
        assert!(g.iter().all(|&x| x == 0.0));
        let response = prepared.response_closed(&ctx, &density, &u).unwrap();
        for h in [2e-4, 1e-4] {
            let samples = [-h, h].map(|t| {
                let (m, b) = moved(&mol, &basis, &u, t);
                XcIntegrator::new(
                    &ctx,
                    functionals().into_iter().nth(index).unwrap(),
                    transport_grid(&grid, &m, &u, t),
                    &b,
                )
                .unwrap()
                .evaluate_closed(&ctx, &density)
                .unwrap()
                .potential
            });
            close(
                &response.potential,
                &difference(&samples[1], &samples[0], h),
                2e-7,
            );
        }
    }
}
