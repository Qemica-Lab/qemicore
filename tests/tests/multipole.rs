//! Native high-rank multipoles: independent integrals, normalization, origin
//! covariance, angular basis support and bounded failure paths.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, SOnlyEngine};
use qemicore_mol::{Molecule, Point};
use qemicore_props::{Multipole, multipole};
use qemicore_tensor::{dense::Matrix, reduce};

#[path = "multipole/directional.rs"]
mod directional;

fn helium() -> Molecule {
    qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", qemicore_mol::io::Format::Xyz, 0, 1).unwrap()
}

fn powers(rank: u8) -> impl Iterator<Item = [u8; 3]> {
    (0..=rank)
        .rev()
        .flat_map(move |x| (0..=rank - x).rev().map(move |y| [x, y, rank - x - y]))
}

fn gaussian(centre: Point, exponent: f64) -> BasisSet {
    BasisSet {
        name: "test Gaussian".into(),
        shells: vec![Shell::new(0, vec![exponent], &[1.0], centre, 0).unwrap()],
    }
}

fn integral(
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    p: [u8; 3],
) -> Matrix<f64> {
    engine
        .one_electron(
            &Ctx::new(),
            mol,
            basis,
            OneElectronOperator::CartesianMoment(p),
            Derivative::Value,
        )
        .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * b.abs().max(1.0),
        "{a:.16e} vs {b:.16e}"
    );
}

fn factorial(n: u8) -> f64 {
    (1..=n).map(f64::from).product()
}

// Explicit binomial expansion with even centred Gaussian moments. This is
// neither MD's Hermite table nor the s-only engine's expectation recurrence.
fn gaussian_moment(n: u8, mean: f64, variance: f64) -> f64 {
    let terms: Vec<_> = (0..=n / 2)
        .map(|k| {
            let coefficient =
                factorial(n) / (factorial(n - 2 * k) * factorial(k) * 2.0_f64.powi(i32::from(k)));
            coefficient * mean.powi(i32::from(n - 2 * k)) * variance.powi(i32::from(k))
        })
        .collect();
    reduce::sum(&terms)
}

#[test]
fn general_integrals_match_independent_gaussian_moments_at_every_rank() {
    let mol = helium();
    let r = [0.3, -0.4, 0.8];
    for exponent in [0.4, 1.7, 5.0] {
        let basis = gaussian(Point::bohr(r[0], r[1], r[2]), exponent);
        for rank in 0..=12 {
            for p in powers(rank) {
                let expected: f64 = (0..3)
                    .map(|d| gaussian_moment(p[d], r[d], 0.25 / exponent))
                    .product();
                close(
                    integral(&MdEngine::new(), &mol, &basis, p).get(0, 0),
                    expected,
                    2e-12,
                );
                close(
                    integral(&SOnlyEngine::new(), &mol, &basis, p).get(0, 0),
                    expected,
                    2e-12,
                );
            }
        }
    }
}

#[test]
fn general_operator_preserves_existing_low_rank_integrals() {
    let ctx = Ctx::new();
    let mol = helium();
    let mut basis = BasisSet::build("cc-pVDZ", &mol).unwrap();
    basis
        .shells
        .push(Shell::new_pure(2, vec![0.7], &[1.0], Point::bohr(0.2, -0.3, 0.4), 0).unwrap());
    let engine = MdEngine::new();
    for rank in 0..=4 {
        for p in powers(rank) {
            let axes: Vec<_> = Axis::ALL
                .into_iter()
                .zip(p)
                .flat_map(|(a, n)| std::iter::repeat_n(a, usize::from(n)))
                .collect();
            let operator = match axes.as_slice() {
                [] => OneElectronOperator::Overlap,
                [a] => OneElectronOperator::Dipole(*a),
                [a, b] => OneElectronOperator::SecondMoment(*a, *b),
                [a, b, c] => OneElectronOperator::ThirdMoment(*a, *b, *c),
                [a, b, c, d] => OneElectronOperator::FourthMoment(*a, *b, *c, *d),
                _ => unreachable!(),
            };
            let expected = engine
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .unwrap();
            for (&a, &b) in integral(&engine, &mol, &basis, p)
                .as_slice()
                .iter()
                .zip(expected.as_slice())
            {
                close(a, b, 2e-12);
            }
        }
    }
}

#[test]
fn high_rank_angular_integrals_match_independent_grid_quadrature() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mol = helium();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).unwrap();
    for pure in [false, true] {
        let mut shell = Shell::new(
            2,
            vec![0.7, 1.3],
            &[0.4, 0.6],
            Point::bohr(0.2, -0.3, 0.4),
            0,
        )
        .unwrap();
        shell.pure = pure;
        let basis = BasisSet {
            name: "quadrature d".into(),
            shells: vec![shell],
        };
        let values = qemicore_dft::basis_eval::evaluate(&ctx, &basis, &grid.points, false).unwrap();
        let n = basis.n_functions();
        for p in [[5, 0, 0], [2, 2, 1], [2, 2, 2], [12, 0, 0], [5, 4, 3]] {
            let analytic = integral(&MdEngine::new(), &mol, &basis, p);
            let mut numerical = vec![0.0; n * n];
            for (i, point) in grid.points.iter().enumerate() {
                let r = [point.x, point.y, point.z];
                let weight =
                    grid.weights[i] * (0..3).map(|d| r[d].powi(i32::from(p[d]))).product::<f64>();
                let row = values.row(i);
                for mu in 0..n {
                    for nu in 0..n {
                        numerical[mu * n + nu] += weight * row[mu] * row[nu];
                    }
                }
            }
            for mu in 0..n {
                for nu in 0..n {
                    close(numerical[mu * n + nu], analytic.get(mu, nu), 2e-6);
                }
            }
        }
    }
}

#[test]
fn isotropic_gaussian_traceless_moments_are_independent_of_width() {
    let ctx = Ctx::new();
    let mut mol = helium();
    let r = Point::bohr(0.3, -0.4, 0.8);
    mol.atoms[0].position = r;
    let origin = Point::bohr(0.0, 0.0, 0.0);
    let zero = Matrix::zeros(1, 1);
    let electron = Matrix::from_col_major(1, 1, vec![0.6]).unwrap();
    for rank in 1..=12 {
        let point = multipole(
            &ctx,
            &MdEngine::new(),
            &mol,
            &gaussian(r, 1.7),
            &zero,
            rank,
            origin,
        )
        .unwrap();
        assert_eq!(point.rank(), rank);
        assert_eq!(point.origin(), origin);
        assert_eq!(
            point.components().len(),
            (usize::from(rank) + 1) * (usize::from(rank) + 2) / 2
        );
        assert!(point.component([255, 255, 255]).is_none());
        for exponent in [0.8, 1.7, 5.0] {
            let got = multipole(
                &ctx,
                &MdEngine::new(),
                &mol,
                &gaussian(r, exponent),
                &electron,
                rank,
                origin,
            )
            .unwrap();
            for (a, b) in got.components().iter().zip(point.components()) {
                assert_eq!(a.powers, b.powers);
                // Nuclear charge 2 minus a spherical cloud of charge 0.6:
                // every harmonic moment equals 0.7 times the bare nucleus.
                close(a.traceless_au, 0.7 * b.traceless_au, 2e-8);
            }
            if rank >= 2 {
                for p in powers(rank - 2) {
                    let trace = [0, 1, 2].map(|d| {
                        let mut q = p;
                        q[d] += 2;
                        got.component(q).unwrap().traceless_au
                    });
                    assert!(reduce::sum(&trace).abs() < 2e-8);
                }
            }
        }
    }
}

fn projection(m: &Multipole, direction: [f64; 3]) -> f64 {
    let terms: Vec<_> = m
        .components()
        .iter()
        .map(|c| {
            let weight = factorial(m.rank()) / c.powers.into_iter().map(factorial).product::<f64>();
            weight
                * c.traceless_au
                * (0..3)
                    .map(|d| direction[d].powi(i32::from(c.powers[d])))
                    .product::<f64>()
        })
        .collect();
    reduce::sum(&terms)
}

#[test]
fn explicit_origin_translation_rotation_and_thread_determinism() {
    let ctx = Ctx::new();
    let mol = helium();
    let r = Point::bohr(0.3, -0.4, 0.8);
    let basis = gaussian(r, 1.7);
    let density = Matrix::from_col_major(1, 1, vec![0.6]).unwrap();
    let origin = Point::bohr(0.1, 0.2, -0.1);
    let shift = |p: Point| Point::bohr(p.x + 2.3, p.y - 1.1, p.z + 0.7);
    let rotate = |p: Point| Point::bohr(0.6 * p.x - 0.8 * p.y, 0.8 * p.x + 0.6 * p.y, p.z);
    for rank in [5, 6, 12] {
        let expected =
            multipole(&ctx, &MdEngine::new(), &mol, &basis, &density, rank, origin).unwrap();
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(
                expected,
                pool.install(|| multipole(
                    &ctx,
                    &MdEngine::new(),
                    &mol,
                    &basis,
                    &density,
                    rank,
                    origin
                )
                .unwrap())
            );
        }
        let mut moved = mol.clone();
        moved.atoms[0].position = shift(mol.atoms[0].position);
        let got = multipole(
            &ctx,
            &MdEngine::new(),
            &moved,
            &gaussian(shift(r), 1.7),
            &density,
            rank,
            shift(origin),
        )
        .unwrap();
        for (a, b) in got.components().iter().zip(expected.components()) {
            close(a.raw_au, b.raw_au, 2e-11);
            close(a.traceless_au, b.traceless_au, 2e-8);
        }
        let got = multipole(
            &ctx,
            &MdEngine::new(),
            &mol,
            &gaussian(rotate(r), 1.7),
            &density,
            rank,
            rotate(origin),
        )
        .unwrap();
        let n = [0.6, 0.0, 0.8];
        close(
            projection(&got, [0.36, 0.48, 0.8]),
            projection(&expected, n),
            2e-8,
        );
        // Moving the origin alone changes this charged, asymmetric distribution.
        let other = multipole(
            &ctx,
            &MdEngine::new(),
            &mol,
            &basis,
            &density,
            rank,
            Point::bohr(0.0, 0.0, 0.0),
        )
        .unwrap();
        assert!((projection(&other, n) - projection(&expected, n)).abs() > 1e-6);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn molecular_low_ranks_agree_with_existing_buckingham_properties() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(
        "3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let engine = MdEngine::new();
    let scf = qemicore_scf::rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        qemicore_scf::ScfSettings::default(),
    )
    .unwrap();
    let q = qemicore_props::quadrupole(&ctx, &engine, &mol, &basis, &scf.density).unwrap();
    let o = qemicore_props::octupole(&ctx, &engine, &mol, &basis, &scf.density).unwrap();
    let h = qemicore_props::hexadecapole(&ctx, &engine, &mol, &basis, &scf.density).unwrap();
    let origin = Point::bohr(q.origin[0], q.origin[1], q.origin[2]);
    for rank in 2..=4 {
        let got = multipole(&ctx, &engine, &mol, &basis, &scf.density, rank, origin).unwrap();
        for c in got.components() {
            let indices: Vec<_> = [0, 1, 2]
                .into_iter()
                .zip(c.powers)
                .flat_map(|(d, n)| std::iter::repeat_n(d, usize::from(n)))
                .collect();
            let expected = match indices.as_slice() {
                [a, b] => q.traceless_au[*a][*b],
                [a, b, c] => o.traceless_au[*a][*b][*c],
                [a, b, c, d] => h.traceless_au[*a][*b][*c][*d],
                _ => unreachable!(),
            };
            close(c.traceless_au, expected, 2e-10);
        }
    }
    for rank in [5, 6] {
        let got = multipole(&ctx, &engine, &mol, &basis, &scf.density, rank, origin).unwrap();
        for c in got.components() {
            // Water lies in yz; reflection x -> -x kills odd x powers.
            if c.powers[0] % 2 == 1 {
                assert!(c.traceless_au.abs() < 1e-9);
            }
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one shared fixture exercises the public refusal matrix"
)]
fn typed_refusals_cover_rank_input_memory_cancellation_and_overflow() {
    let mol = helium();
    let basis = gaussian(Point::bohr(0.0, 0.0, 0.0), 1.7);
    let density = Matrix::identity(1);
    let ctx = Ctx::new();
    let origin = Point::bohr(0.0, 0.0, 0.0);
    for rank in [0, 13, 255] {
        assert_eq!(
            multipole(&ctx, &MdEngine::new(), &mol, &basis, &density, rank, origin)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for engine in [&MdEngine::new() as &dyn IntegralEngine, &SOnlyEngine::new()] {
        for p in [[13, 0, 0], [5, 4, 4], [255, 255, 255]] {
            assert_eq!(
                engine
                    .one_electron(
                        &ctx,
                        &mol,
                        &basis,
                        OneElectronOperator::CartesianMoment(p),
                        Derivative::Value
                    )
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            engine
                .one_electron(
                    &ctx,
                    &mol,
                    &basis,
                    OneElectronOperator::CartesianMoment([5, 0, 0]),
                    Derivative::First
                )
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        let huge = gaussian(Point::bohr(1e100, 0.0, 0.0), 1.7);
        assert_eq!(
            engine
                .one_electron(
                    &ctx,
                    &mol,
                    &huge,
                    OneElectronOperator::CartesianMoment([12, 0, 0]),
                    Derivative::Value
                )
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        multipole(&tiny, &MdEngine::new(), &mol, &basis, &density, 5, origin)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        multipole(
            &cancelled,
            &MdEngine::new(),
            &mol,
            &basis,
            &density,
            5,
            origin
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    for bad in [
        Matrix::identity(2),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
    ] {
        assert_eq!(
            multipole(&ctx, &MdEngine::new(), &mol, &basis, &bad, 5, origin)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        multipole(
            &ctx,
            &MdEngine::new(),
            &mol,
            &basis,
            &density,
            5,
            Point::bohr(f64::NAN, 0.0, 0.0)
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    for kind in 0..5 {
        let mut bad = basis.clone();
        match kind {
            0 => bad.shells[0].exponents[0] = f64::NAN,
            1 => bad.shells[0].coefficients.clear(),
            2 => bad.shells[0].center.x = f64::INFINITY,
            3 => bad.shells[0].atom = 1,
            _ => bad.shells[0].l = u32::MAX,
        }
        assert_eq!(
            multipole(&ctx, &MdEngine::new(), &mol, &bad, &density, 5, origin)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_large_workspace_is_released_when_the_engine_refuses() {
    let mol = helium();
    let origin = Point::bohr(0.0, 0.0, 0.0);
    let mut shell = Shell::new(1, vec![1.7], &[1.0], origin, 0).unwrap();
    // More than 1 MiB of valid primitive storage, so the copy reservation is
    // actually charged, not skipped by the small-allocation threshold. The
    // s-only engine refuses the p shell before evaluating primitive pairs.
    shell.exponents.resize(70_000, 1.7);
    shell.coefficients.resize(70_000, 1e-6);
    let basis = BasisSet {
        name: "admitted refusal".into(),
        shells: vec![shell],
    };
    let density = Matrix::identity(3);
    let ctx = Ctx::new().with_memory_limit(4 << 20);
    let error =
        multipole(&ctx, &SOnlyEngine::new(), &mol, &basis, &density, 5, origin).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert_eq!(ctx.memory().used(), 0);
    let mut asymmetric = density;
    asymmetric.set(0, 1, 0.1);
    assert_eq!(
        multipole(&ctx, &MdEngine::new(), &mol, &basis, &asymmetric, 5, origin)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn twelfth_moment_covers_the_native_angular_momentum_boundary() {
    let mol = helium();
    let exponent = 1.7;
    for l in 0..=6 {
        let basis = BasisSet {
            name: "angular boundary".into(),
            shells: vec![
                Shell::new(l, vec![exponent], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap(),
            ],
        };
        // First Cartesian component is x^l. Its normalized density is
        // proportional to x^(2l) exp(-2a r²), so the ratio of even Gaussian
        // integrals is a product of six successive odd factors / (4a)^6.
        let expected: f64 = (1..=6)
            .map(|k| f64::from(2 * l + 2 * k - 1) / (4.0 * exponent))
            .product();
        let got = integral(&MdEngine::new(), &mol, &basis, [12, 0, 0]);
        close(got.get(0, 0), expected, 2e-12);
    }
}

#[test]
fn density_contraction_is_bitwise_stable_across_multiple_reduction_tiles() {
    let mol = helium();
    let basis = BasisSet {
        name: "multi-tile density".into(),
        shells: (0..40)
            .map(|i| {
                let x = f64::from(i) / 40.0;
                Shell::new(0, vec![0.7 + x], &[1.0], Point::bohr(x, -0.3 * x, 0.2), 0).unwrap()
            })
            .collect(),
    };
    let density = Matrix::identity(basis.n_functions());
    assert!(density.as_slice().len() > reduce::TILE);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                multipole(
                    &Ctx::new(),
                    &MdEngine::new(),
                    &mol,
                    &basis,
                    &density,
                    5,
                    Point::bohr(0.0, 0.0, 0.0),
                )
                .unwrap()
            })
    };
    let one = run(1);
    let three = run(3);
    for (a, b) in one.components().iter().zip(three.components()) {
        assert_eq!(a.powers, b.powers);
        assert_eq!(a.raw_au.to_bits(), b.raw_au.to_bits());
        assert_eq!(a.traceless_au.to_bits(), b.traceless_au.to_bits());
    }
}
