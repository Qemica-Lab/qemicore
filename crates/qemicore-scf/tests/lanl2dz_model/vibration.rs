//! Observable-matched ECP benchmark, not a production spectroscopy API.
//! Original three-point kinetic stencil and bounded Sturm recurrence.

use super::{close, run, spectroscopy};
use qemicore_common::{
    ctx::Ctx,
    units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE},
};
use qemicore_mol::isotope;
use qemicore_tensor::{dense::Matrix, linalg};

// Test-domain guards keep the tiny-pivot quotient finite. This helper does
// not advertise a general-purpose eigensolver's full floating-point domain.
fn count_below(diagonal: &[f64], off: f64, shift: f64) -> usize {
    let mut pivot = 1.;
    let mut count = 0;
    for (index, &d) in diagonal.iter().enumerate() {
        pivot = d - shift - if index == 0 { 0. } else { off * off / pivot };
        if pivot.abs() < 1e-250 {
            pivot = -1e-250;
        }
        assert!(pivot.is_finite());
        count += usize::from(pivot < 0.);
    }
    count
}

fn lowest<const N: usize>(diagonal: &[f64], off: f64) -> [f64; N] {
    assert!(N > 0 && diagonal.len() >= N && diagonal.len() <= 8192);
    assert!(diagonal.iter().all(|x| x.is_finite() && x.abs() < 1e6));
    assert!(off.is_finite() && off.abs() > 1e-12 && off.abs() < 1e6);
    let lower = diagonal.iter().copied().fold(f64::INFINITY, f64::min) - 2. * off.abs();
    let upper = diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 2. * off.abs();
    std::array::from_fn(|index| {
        let (mut left, mut right) = (lower, upper);
        for _ in 0..80 {
            let middle = 0.5 * (left + right);
            if count_below(diagonal, off, middle) <= index {
                left = middle;
            } else {
                right = middle;
            }
            if right - left <= 1e-13 {
                break;
            }
        }
        assert!(right - left <= 1e-12, "eigenvalue bracket did not converge");
        0.5 * (left + right)
    })
}

// Both endpoints are zero-amplitude walls, not unknown wavefunction samples.
// For J=0 this acts on the reduced radial wavefunction u(r)=r*psi(r), so no
// r^2 measure or extra radial first derivative belongs in this matrix.
fn spectrum<const N: usize>(potential: &[f64], step: f64, mass: f64) -> [f64; N] {
    assert!(potential.len() >= N + 2 && potential.len() <= 8193);
    assert!(step.is_finite() && step > 0. && mass.is_finite() && mass > 0.);
    assert!(potential.iter().all(|x| x.is_finite()));
    let kinetic = 0.5 / (mass * step * step);
    let diagonal: Vec<_> = potential[1..potential.len() - 1]
        .iter()
        .map(|&v| v + 2. * kinetic)
        .collect();
    lowest(&diagonal, -kinetic)
}

fn sample(intervals: u32, left: f64, right: f64, potential: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..=intervals)
        .map(|index| potential(left + (right - left) * f64::from(index) / f64::from(intervals)))
        .collect()
}

fn extrapolate(coarse: f64, fine: f64) -> f64 {
    (4. * fine - coarse) / 3.
}

#[test]
fn sturm_matches_discrete_box_and_independent_dense_eigenvalues() {
    for n in [6_u32, 7, 15, 32] {
        let diagonal = vec![2.; n as usize];
        let values = lowest::<6>(&diagonal, -1.);
        for (index, value) in values.into_iter().enumerate() {
            let angle = std::f64::consts::PI * f64::from(u32::try_from(index + 1).unwrap())
                / f64::from(n + 1);
            close(value, 2. - 2. * angle.cos(), 2e-12);
        }
        // At shift 2 the recurrence encounters exact zero pivots repeatedly.
        assert_eq!(count_below(&diagonal, -1., 2.), (n as usize).div_ceil(2));
        let diagonal: Vec<_> = (0..n)
            .map(|i| 0.07 * f64::from(i * i) - 0.4 * f64::from(i))
            .collect();
        let mut dense = Matrix::square(n as usize);
        for (i, &value) in diagonal.iter().enumerate() {
            dense.set(i, i, value);
            if i > 0 {
                dense.set(i, i - 1, -0.3);
                dense.set(i - 1, i, -0.3);
            }
        }
        let (reference, _) = linalg::eigh(&Ctx::new(), &dense).unwrap();
        for (got, expected) in lowest::<6>(&diagonal, -0.3).into_iter().zip(reference) {
            close(got, expected, 2e-11);
        }
    }
}

#[test]
fn radial_grid_recovers_harmonic_and_anharmonic_morse_levels() {
    let (left, right) = (-8., 12.);
    let mass = 5.0_f64;
    let depth = 5.;
    let exponent = 0.7_f64;
    let omega = exponent * (2. * depth / mass).sqrt();
    for morse in [false, true] {
        let potential = |x: f64| {
            if morse {
                depth * (1. - (-exponent * x).exp()).powi(2)
            } else {
                0.5 * mass * omega * omega * x * x
            }
        };
        let coarse = spectrum::<3>(
            &sample(2048, left, right, potential),
            (right - left) / 2048.,
            mass,
        );
        let fine = spectrum::<3>(
            &sample(4096, left, right, potential),
            (right - left) / 4096.,
            mass,
        );
        for index in 0..3 {
            let v = f64::from(u32::try_from(index).unwrap()) + 0.5;
            let exact = omega * v
                - if morse {
                    omega * omega * v * v / (4. * depth)
                } else {
                    0.
                };
            close(extrapolate(coarse[index], fine[index]), exact, 2e-7);
        }
        assert!(fine[1] > fine[0]);
        if morse {
            assert!(fine[1] - fine[0] < omega);
        }
    }
}

#[test]
fn native_nacl_anharmonic_fundamental_has_matched_reference_and_resolved_grid() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (left, right, intervals) = (3.25, 6.25, 1024_u32);
    let step = (right - left) / f64::from(intervals);
    let sodium = isotope::lookup(11, 23).unwrap().mass_u;
    let chlorine = isotope::lookup(17, 35).unwrap().mass_u;
    let reduced_mass = sodium * chlorine / (sodium + chlorine) * ELECTRON_MASSES_PER_U;
    let potential = sample(intervals, left, right, |distance| {
        let state = run(&ctx, distance);
        assert!(state.scf.residual < 1e-11);
        assert_eq!(state.scf.n_occupied, 4);
        assert_eq!(state.model.hamiltonian.effective_charges, [1, 7]);
        assert_eq!(ctx.memory().used(), 0);
        state.scf.energy_total
    });
    let origin = potential.iter().copied().fold(f64::INFINITY, f64::min);
    let potential: Vec<_> = potential.iter().map(|value| value - origin).collect();
    assert!(
        potential
            .windows(2)
            .all(|pair| (pair[1] - pair[0]).abs() < 0.01)
    );
    let mut gaps = [0.; 3];
    for (index, stride) in [4, 2, 1].into_iter().enumerate() {
        let grid: Vec<_> = potential.iter().step_by(stride).copied().collect();
        let levels = spectrum::<2>(
            &grid,
            step * f64::from(u32::try_from(stride).unwrap()),
            reduced_mass,
        );
        assert!(levels[0] > 0. && levels[1] > levels[0]);
        assert!(levels[1] < grid[0] && levels[1] < *grid.last().unwrap());
        gaps[index] = (levels[1] - levels[0]) * WAVENUMBERS_PER_HARTREE;
    }
    close(gaps[1], gaps[2], 0.1);
    let extrapolated = extrapolate(gaps[1], gaps[2]);
    close(extrapolate(gaps[0], gaps[1]), extrapolated, 0.005);
    let cropped = spectrum::<2>(&potential[128..=896], step, reduced_mass);
    let cropped_gap = (cropped[1] - cropped[0]) * WAVENUMBERS_PER_HARTREE;
    close(cropped_gap, gaps[2], 0.00001);
    let reference = spectroscopy::fundamental_cm();
    println!(
        "23Na35Cl J=0 v=1-minus-v=0: native RHF/LANL2DZ gaps={gaps:?} cm^-1; \
         second-order extrapolated={extrapolated:.9}, grid_change={:.6e}, \
         wall_change={:.6e}, archived Barton={reference:.6}, \
         native-minus-reference={:.9} cm^-1; model discrepancy, not a certified error bound",
        (gaps[2] - gaps[1]).abs(),
        (cropped_gap - gaps[2]).abs(),
        extrapolated - reference,
    );
    assert_eq!(ctx.memory().used(), 0);
}
