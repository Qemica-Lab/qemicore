//! Plane-wave representation completeness, normalization and shared sampling.
use qemicore_common::{
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_pbc::{
    Lattice,
    plane_wave::{self, PlaneWaves},
};
use qemicore_tensor::{
    basis::{self, Basis},
    complex::Complex,
    fft::Direction,
};

#[path = "plane_wave/coulomb.rs"]
mod coulomb;
#[path = "plane_wave/directional.rs"]
mod directional;

fn lattice(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}
fn cube() -> Lattice {
    let t = std::f64::consts::TAU;
    lattice([[t, 0., 0.], [0., t, 0.], [0., 0., t]])
}

#[test]
fn selected_modes_are_complete_and_ordered_by_the_full_fft_box() {
    let ctx = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(2.1)).unwrap();
    assert_eq!(pw.dimension(), 33);
    let grid = pw.grid();
    let expected: Vec<_> = (0..grid.point_count())
        .filter(|&i| grid.kinetic_energy(i).unwrap().as_hartree() <= 2.1)
        .collect();
    assert_eq!(pw.fft_indices(), expected);
    for (mu, (&index, &mode)) in pw.fft_indices().iter().zip(pw.modes()).enumerate() {
        assert_eq!(grid.frequency(index).unwrap(), mode);
        assert_eq!(
            pw.kinetic_energy(mu).unwrap(),
            grid.kinetic_energy(index).unwrap()
        );
        let analytic = mode.iter().fold(0., |s, &i| s + (i * i) as f64) / 2.;
        assert!((pw.kinetic_energy(mu).unwrap().as_hartree() - analytic).abs() < 1e-12);
    }
    assert!(pw.dimension() < grid.point_count());
    assert_eq!(
        pw.kinetic_energy(pw.dimension()).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

/// The module-level entry against a reciprocal basis written out here from
/// cross products and a brute-force scan of integer triples, neither of which
/// touches the lattice's stored dual vectors or the FFT box.
#[test]
fn free_entry_selects_the_modes_of_an_independent_reciprocal_enumeration() {
    let ctx = Ctx::new();
    let t = std::f64::consts::TAU;
    let cross = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    for (a, cutoff, count) in [
        ([[t, 0., 0.], [0., t, 0.], [0., 0., t]], 2.1, Some(33)),
        ([[4., 0., 0.], [1., 5., 0.], [0.2, 0.7, -6.]], 2., None),
    ] {
        let pw = plane_wave::from_cutoff(&ctx, lattice(a), Energy::hartree(cutoff)).unwrap();
        let volume = a[0]
            .iter()
            .zip(cross(a[1], a[2]))
            .fold(0., |s, (x, y)| s + x * y);
        let b = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])]
            .map(|v| v.map(|x| t * x / volume));
        let reach = 12_i64;
        let mut expected = Vec::new();
        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in -reach..=reach {
                    let n = [i, j, k].map(|m| m as f64);
                    let kinetic = (0..3).fold(0., |s, x| {
                        let g = n[0] * b[0][x] + n[1] * b[1][x] + n[2] * b[2][x];
                        s + g * g
                    }) / 2.;
                    // No mode sits close enough to the sphere for the two
                    // arithmetic routes to disagree about its membership.
                    assert!((kinetic - cutoff).abs() > 1e-9);
                    if kinetic <= cutoff {
                        expected.push([i, j, k]);
                    }
                }
            }
        }
        // The scan is not what limits the set.
        assert!(expected.iter().flatten().all(|m| m.abs() < reach));
        // Lattice points with |n|^2 <= 4: 1 + 6 + 12 + 8 + 6.
        if let Some(count) = count {
            assert_eq!(expected.len(), count);
        }
        let mut found = pw.modes().to_vec();
        found.sort_unstable();
        expected.sort_unstable();
        assert_eq!(found, expected);
        assert!((pw.volume_bohr3() - volume.abs()).abs() < 1e-12 * volume.abs());
    }
}

/// A cutoff equal to the kinetic energy of the outermost shell keeps that
/// shell, and the next representable energy below it drops the whole shell.
/// The counts are those of integer points with |n|^2 <= 4 and <= 3.
#[test]
fn the_cutoff_boundary_is_inclusive_to_the_last_bit() {
    let ctx = Ctx::new();
    let pw = plane_wave::from_cutoff(&ctx, cube(), Energy::hartree(2.1)).unwrap();
    let shell = (0..pw.dimension())
        .map(|mu| pw.kinetic_energy(mu).unwrap().as_hartree())
        .fold(0., f64::max);
    assert!((shell - 2.).abs() < 1e-12);
    let on = plane_wave::from_cutoff(&ctx, cube(), Energy::hartree(shell)).unwrap();
    assert_eq!(on.dimension(), 1 + 6 + 12 + 8 + 6);
    let below = f64::from_bits(shell.to_bits() - 1);
    let under = plane_wave::from_cutoff(&ctx, cube(), Energy::hartree(below)).unwrap();
    assert_eq!(under.dimension(), 1 + 6 + 12 + 8);
    assert!(under.modes().iter().all(|m| m.iter().all(|n| n.abs() < 2)));
}

#[test]
fn shared_complex_sampling_is_orthonormal_on_skew_and_left_handed_cells() {
    let ctx = Ctx::new();
    for cell in [
        cube(),
        lattice([[4., 0., 0.], [1., 5., 0.], [0., 0.7, -6.]]),
    ] {
        let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(1.3)).unwrap();
        let grid = pw.grid();
        let points: Vec<_> = (0..grid.point_count())
            .map(|i| cell.cartesian(grid.fractional(i).unwrap()).unwrap())
            .collect();
        let erased: &dyn Basis<Value = Complex> = &pw;
        let sampled = basis::evaluate(&ctx, erased, &points, true).unwrap();
        let weight = pw.volume_bohr3() / grid.point_count() as f64;
        for mu in 0..pw.dimension() {
            for nu in 0..pw.dimension() {
                let mut overlap = Complex::ZERO;
                for p in 0..points.len() {
                    overlap += sampled.row(p)[mu].conj() * sampled.row(p)[nu];
                }
                overlap = overlap.scale(weight);
                assert!((overlap.re - if mu == nu { 1. } else { 0. }).abs() < 1e-12);
                assert!(overlap.im.abs() < 1e-12);
            }
        }
    }
}

#[test]
fn complex_gradient_matches_cartesian_finite_differences_and_lattice_translation() {
    let ctx = Ctx::new();
    let cell = lattice([[4., 0., 0.], [1., 5., 0.], [0.2, 0.7, -6.]]);
    let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(2.)).unwrap();
    let point = [0.17, -0.28, 0.39];
    let values = basis::evaluate(&ctx, &pw, &[point.map(Length::bohr)], true).unwrap();
    let h = 1e-5;
    for axis in 0..3 {
        let mut plus = point;
        let mut minus = point;
        plus[axis] += h;
        minus[axis] -= h;
        let plus = basis::evaluate(&ctx, &pw, &[plus.map(Length::bohr)], false).unwrap();
        let minus = basis::evaluate(&ctx, &pw, &[minus.map(Length::bohr)], false).unwrap();
        for mu in 0..pw.dimension() {
            let fd = (plus.row(0)[mu] - minus.row(0)[mu]).scale(0.5 / h);
            assert!((fd - values.gradient(0, mu)[axis]).abs() < 1e-9);
        }
        let vector = cell.vectors_bohr()[axis];
        let shifted = std::array::from_fn::<_, 3, _>(|i| Length::bohr(point[i] + vector[i]));
        let shifted = basis::evaluate(&ctx, &pw, &[shifted], true).unwrap();
        for (a, b) in shifted.values.iter().zip(&values.values) {
            assert!((*a - *b).abs() < 1e-12);
        }
    }
}

#[test]
fn sampled_orbital_superposition_matches_native_inverse_fft_with_volume_factor() {
    let ctx = Ctx::new();
    let cell = cube();
    let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(2.1)).unwrap();
    let grid = pw.grid();
    let positions: Vec<_> = (0..grid.point_count())
        .map(|i| cell.cartesian(grid.fractional(i).unwrap()).unwrap())
        .collect();
    let samples = basis::evaluate(&ctx, &pw, &positions, false).unwrap();
    let coefficients: Vec<_> = (0..pw.dimension())
        .map(|i| Complex::new((i % 7) as f64 / 8., -(i as f64) / 63.))
        .collect();
    let factor = grid.point_count() as f64 / pw.volume_bohr3().sqrt();
    let mut box_values = vec![[0.; 2]; grid.point_count()];
    for (&index, c) in pw.fft_indices().iter().zip(&coefficients) {
        box_values[index] = [factor * c.re, factor * c.im];
    }
    let reconstructed = grid
        .fft_plan()
        .unwrap()
        .transform(&ctx, &box_values, Direction::Inverse)
        .unwrap();
    for p in 0..positions.len() {
        let direct = samples
            .row(p)
            .iter()
            .zip(&coefficients)
            .fold(Complex::ZERO, |s, (&phi, &c)| s + phi * c);
        let [re, im] = reconstructed.values()[p];
        assert!((direct - Complex::new(re, im)).abs() < 1e-11);
    }
}

#[test]
fn zero_cutoff_hashes_and_domain_refusals_are_explicit() {
    let ctx = Ctx::new();
    let zero = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(0.)).unwrap();
    assert_eq!(zero.modes(), &[[0; 3]]);
    let negative_zero = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(-0.)).unwrap();
    assert_eq!(
        zero.content_hash(&ctx).unwrap(),
        negative_zero.content_hash(&ctx).unwrap()
    );
    let another_cutoff = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(0.01)).unwrap();
    assert_eq!(zero.modes(), another_cutoff.modes());
    assert_ne!(
        zero.content_hash(&ctx).unwrap(),
        another_cutoff.content_hash(&ctx).unwrap()
    );
    let samples = basis::evaluate(&ctx, &zero, &[[Length::bohr(100.); 3]], true).unwrap();
    assert!((samples.values[0].re - 1. / zero.volume_bohr3().sqrt()).abs() < 1e-15);
    assert_eq!(samples.gradient(0, 0), [Complex::ZERO; 3]);
    for cutoff in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(cutoff))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for cutoff in [500., 100_000.] {
        assert_eq!(
            PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(cutoff))
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(1.3)).unwrap();
    assert_eq!(
        basis::evaluate(&ctx, &pw, &[[Length::bohr(f64::NAN); 3]], false)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        basis::evaluate(&ctx, &pw, &[[Length::bohr(1e300); 3]], false)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        pw.evaluate_point(&ctx, [Length::bohr(0.); 3], &mut [], None)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut values = vec![Complex::ZERO; pw.dimension()];
    assert_eq!(
        pw.evaluate_point(&ctx, [Length::bohr(0.); 3], &mut values, Some(&mut []))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn representation_storage_sampling_admission_and_cancellation_are_budgeted() {
    let ctx = Ctx::new().with_memory_limit((1 << 20) - 1);
    assert_eq!(
        PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(1.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(5 << 20);
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(1.3)).unwrap();
    assert_eq!(ctx.memory().used(), 1 << 20);
    assert!(pw.content_hash(&ctx).is_ok());
    assert_eq!(ctx.memory().used(), 1 << 20);
    let positions = vec![[Length::bohr(0.); 3]; 4096];
    let bytes = positions.len() as u64 * pw.dimension() as u64 * 16 * 4;
    let tight = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        basis::evaluate(&tight, &pw, &positions, true)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tight.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(basis::evaluate(&exact, &pw, &positions, true).is_ok());
    assert_eq!(
        exact.memory().used(),
        0,
        "table policy is checked, not lifetime-reserved"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        basis::evaluate(&ctx, &pw, &positions, false)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(pw.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(
        PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(0.))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(pw);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn tables_and_representation_hash_repeat_bitwise_across_threads() {
    let ctx = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(2.1)).unwrap();
    let positions: Vec<_> = (0..517)
        .map(|i| [Length::bohr(f64::from(i) / 200.); 3])
        .collect();
    let bits = |s: basis::BasisValues<Complex>| {
        s.values
            .into_iter()
            .chain(s.gradients.unwrap())
            .map(|z| [z.re.to_bits(), z.im.to_bits()])
            .collect::<Vec<_>>()
    };
    let reference = bits(basis::evaluate(&ctx, &pw, &positions, true).unwrap());
    let identity = pw.content_hash(&ctx).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(
                bits(basis::evaluate(&ctx, &pw, &positions, true).unwrap()),
                reference
            );
            assert_eq!(pw.content_hash(&ctx).unwrap(), identity);
        });
    }
}
