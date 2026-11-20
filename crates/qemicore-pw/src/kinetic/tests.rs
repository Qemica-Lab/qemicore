//! The kinetic-energy density and its potential against the two statements
//! that define them: `τ` of a filled Fermi sea is the uniform gas's, and the
//! Hamiltonian is the derivative of the energy with respect to the orbitals.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

use qemicore_common::{
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_dft::functional::{
    Density, Functional, Kinetic,
    lda::{Pw92Correlation, Slater},
    pbe::Pbe,
    scan::Scan,
};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_tensor::complex::Complex;

use super::{CoreKinetic, accumulate};
use crate::{
    basis::{Cell, DenseGrid, Sphere},
    hamiltonian,
    scf::{self, Ground, Settings, Spin, band_sums, fields},
};

/// A Fermi sea of plane waves on a k mesh in an empty cubic cell: every state
/// `|k+G⟩` with `|k+G| < k_F`, doubly occupied. Its `τ` is uniform and tends
/// to `(3/10)(3π²)^{2/3} n^{5/3}` as the mesh is refined, and at that `τ`
/// SCAN is the local spin-density approximation.
#[test]
fn a_fermi_sea_has_the_uniform_gas_kinetic_energy_density_and_scan_is_lsda_there() {
    let ctx = Ctx::new();
    let side = 6.0;
    let cell = Cell::new(
        Lattice::new(
            [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]].map(|v| v.map(Length::bohr)),
        )
        .unwrap(),
    );
    let cutoff = 1.6;
    let fermi_wavevector = 1.55_f64;
    let fermi_energy = 0.5 * fermi_wavevector * fermi_wavevector;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let n = grid.len();
    let volume = cell.volume();
    let mesh = 6_i32;
    let weight = 1.0 / f64::from(mesh.pow(3));
    let mut tau = vec![0.0; n];
    let mut density = vec![0.0; n];
    let (mut states, mut kinetic) = (0_usize, 0.0);
    for index in 0..mesh.pow(3) {
        let k = [index / (mesh * mesh), (index / mesh) % mesh, index % mesh]
            .map(|i| (f64::from(i) + 0.5) / f64::from(mesh) - 0.5);
        let sphere = Sphere::new(&ctx, &cell, &cell, &grid, k, cutoff).unwrap();
        for (g, &energy) in sphere.kinetic().iter().enumerate() {
            if energy >= fermi_energy {
                continue;
            }
            let mut band = vec![Complex::ZERO; sphere.len()];
            band[g] = Complex::ONE;
            // weight × spin degeneracy × N²/Ω, as the density accumulates it.
            let factor = 2.0 * weight * (n * n) as f64 / volume;
            accumulate(&ctx, &grid, &sphere, &band, factor, &mut tau).unwrap();
            for d in &mut density {
                *d += 2.0 * weight / volume;
            }
            states += 1;
            kinetic += 2.0 * weight * energy;
        }
    }
    let electrons = 2.0 * weight * states as f64;
    let uniform = electrons / volume;
    let pi = std::f64::consts::PI;
    let gas = 0.3 * (3.0 * pi * pi).powf(2.0 / 3.0) * uniform.powf(5.0 / 3.0);
    // Uniform to rounding, and exactly the kinetic energy per volume.
    for (t, d) in tau.iter().zip(&density) {
        assert!((t - kinetic / volume).abs() < 1e-13 * gas, "{t}");
        assert!((d - uniform).abs() < 1e-12 * uniform);
    }
    let ratio = tau[0] / gas;
    println!(
        "Fermi sea of {states} states on a {mesh}³ mesh: {electrons:.4} electrons, τ/τ_UEG = {ratio:.5}"
    );
    assert!((ratio - 1.0).abs() < 0.02, "{ratio}");
    // SCAN at this point against Slater exchange with PW92 correlation. The
    // switching functions vanish with every derivative at α = 1 and the
    // gradient expansion holds (1 − α) squared, so the mesh error in τ
    // reaches the energy density at second order and v_τ at first.
    let point = Density::restricted(uniform, 0.0);
    let scan = Scan.evaluate_kinetic(&point, &Kinetic::restricted(tau[0]));
    let local = Slater.evaluate(&point).e + Pw92Correlation.evaluate(&point).e;
    println!(
        "  e_SCAN = {:.12}, e_LSDA = {local:.12}, v_τ = {:.2e}",
        scan.value.e, scan.v_tau_alpha
    );
    assert!((scan.value.e - local).abs() < 1e-8 * local.abs());
    assert!(scan.v_tau_alpha.abs() < 1e-4);
    // The same at exactly α = 1 is exact.
    let exact = Scan.evaluate_kinetic(&point, &Kinetic::restricted(gas));
    assert!((exact.value.e - local).abs() < 1e-13 * local.abs());
}

fn silicon(ctx: &Ctx) -> Crystal {
    let h = 5.13;
    Crystal::new(
        ctx,
        Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]].map(|v| v.map(Length::bohr))).unwrap(),
        [true; 3],
        vec![
            Site {
                z: 14,
                fractional: [0.01, -0.02, 0.015],
            },
            Site {
                z: 14,
                fractional: [0.26, 0.235, 0.255],
            },
        ],
    )
    .unwrap()
}

/// The energy the cycle reports, as a function of explicit orbitals: the
/// bands of `ground` with band `occupied` of `(k, spin)` rotated into band
/// `empty` by `angle`, with the phase `phase` on the admixture.
#[allow(clippy::too_many_arguments)] // One rotation of one pair of bands.
fn rotated_energy(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    model: CoreKinetic,
    (k, spin): (usize, usize),
    (occupied, empty): (usize, usize),
    phase: Complex,
    angle: f64,
) -> f64 {
    let system = &ground.system;
    let n = system.grid.len();
    let spins = ground.density.len();
    let mut rho = vec![vec![0.0; n]; spins];
    let mut tau = vec![vec![0.0; n]; spins];
    let (mut kinetic, mut nonlocal) = (0.0, 0.0);
    for (index, block) in ground.blocks.iter().enumerate() {
        for s in 0..spins {
            let mut vectors = ground.vectors[index][s].clone();
            if (index, s) == (k, spin) {
                let (cos, sin) = (angle.cos(), angle.sin());
                let (a, b) = (vectors[occupied].clone(), vectors[empty].clone());
                vectors[occupied] = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| x.scale(cos) + (phase * *y).scale(sin))
                    .collect();
            }
            let part = band_sums(
                ctx,
                system,
                block,
                &vectors,
                &ground.weights[index][s],
                true,
            )
            .unwrap();
            for (total, d) in rho[s].iter_mut().zip(&part.density) {
                *total += d;
            }
            for (total, d) in tau[s].iter_mut().zip(&part.tau) {
                *total += d;
            }
            kinetic += part.kinetic;
            nonlocal += part.nonlocal;
        }
    }
    let evaluated = fields(
        ctx,
        system,
        functional,
        &rho,
        Some((&tau, Some(model))),
        true,
    )
    .unwrap();
    kinetic
        + evaluated.local
        + nonlocal
        + evaluated.hartree
        + evaluated.xc.energy
        + system.ions.energy
}

/// `dE/dθ` of that rotation at `θ = 0` from the Hamiltonian: `2 w f` times the
/// real part of `conj(phase) ⟨ψ_empty|H|ψ_occupied⟩`, with and without the
/// kinetic-potential term.
fn slope_from_the_hamiltonian(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    model: CoreKinetic,
    (k, spin): (usize, usize),
    (occupied, empty): (usize, usize),
    phase: Complex,
) -> (f64, f64) {
    let system = &ground.system;
    let spins = ground.density.len();
    let n = system.grid.len();
    let mut rho = vec![vec![0.0; n]; spins];
    let mut tau = vec![vec![0.0; n]; spins];
    for (index, block) in ground.blocks.iter().enumerate() {
        for s in 0..spins {
            let part = band_sums(
                ctx,
                system,
                block,
                &ground.vectors[index][s],
                &ground.weights[index][s],
                true,
            )
            .unwrap();
            for (total, d) in rho[s].iter_mut().zip(&part.density) {
                *total += d;
            }
            for (total, d) in tau[s].iter_mut().zip(&part.tau) {
                *total += d;
            }
        }
    }
    let evaluated = fields(
        ctx,
        system,
        functional,
        &rho,
        Some((&tau, Some(model))),
        true,
    )
    .unwrap();
    let vectors = &ground.vectors[k][spin];
    let weight = ground.weights[k][spin][occupied];
    let element = |kinetic: Option<&[f64]>| {
        let image = hamiltonian::apply(
            ctx,
            &system.grid,
            &ground.blocks[k],
            &evaluated.effective[spin],
            kinetic,
            None,
            std::slice::from_ref(&vectors[occupied]),
        )
        .unwrap();
        2.0 * weight * (phase.conj() * hamiltonian::inner(&vectors[empty], &image[0])).re
    };
    (
        element(Some(&evaluated.xc.kinetic_potential[spin])),
        element(None),
    )
}

/// One rotation: the core model, the `(k, spin)` it happens at, the occupied
/// and the empty band, and the phase of the admixture.
type Rotation = (CoreKinetic, (usize, usize), (usize, usize), Complex);

fn check_rotations(ground: &Ground, rotations: &[Rotation]) {
    let ctx = Ctx::new();
    let step = 2e-3;
    for &(model, place, bands, phase) in rotations {
        let energy =
            |angle: f64| rotated_energy(&ctx, ground, &Scan, model, place, bands, phase, angle);
        let numeric = (8.0 * (energy(step) - energy(-step))
            - (energy(2.0 * step) - energy(-2.0 * step)))
            / (12.0 * step);
        let (analytic, multiplicative) =
            slope_from_the_hamiltonian(&ctx, ground, &Scan, model, place, bands, phase);
        println!(
            "{model:?} (k, spin) {place:?} bands {bands:?} phase ({}, {}): dE/dθ {numeric:+.10} by differences, {analytic:+.10} from H, {multiplicative:+.10} without the τ term",
            phase.re, phase.im
        );
        assert!((numeric - analytic).abs() < 2e-9, "{numeric} vs {analytic}");
        // The term is not a detail: without it the slope is wrong at a level
        // the comparison above would not miss.
        assert!((numeric - multiplicative).abs() > 1e-6);
    }
}

/// Orbitals to rotate: a few cycles of a PBE run. They need not be converged
/// or even orthonormal — the energy is a function of the coefficients as they
/// stand — only different from SCAN's own, so that the matrix element between
/// an occupied and an empty band is not zero.
fn orbitals(ctx: &Ctx, divisions: [u32; 3], spin: Spin) -> Ground {
    let mut settings = Settings::new(Energy::hartree(2.2), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.max_iterations = 4;
    settings.spin = spin;
    scf::run(ctx, &silicon(ctx), &Pbe, &settings).unwrap()
}

/// The decisive test of the potential: rotating an occupied band into an
/// empty one must change SCAN's energy at exactly the rate the matrix element
/// of the Hamiltonian between them states, `dE/dθ = 2 w f Re⟨ψ_a|H|ψ_i⟩` (the
/// check Sun and co-workers describe for their implementation). Restricted,
/// with both core models, real and imaginary admixtures, at two k points.
#[test]
fn the_hamiltonian_is_the_orbital_derivative_of_the_scan_energy() {
    let ctx = Ctx::new();
    let ground = orbitals(&ctx, [2, 1, 1], Spin::Unpolarised);
    assert_eq!(ground.blocks.len(), 2);
    check_rotations(
        &ground,
        &[
            (CoreKinetic::Weizsaecker, (0, 0), (3, 4), Complex::I),
            (CoreKinetic::Weizsaecker, (1, 0), (2, 5), Complex::ONE),
            (CoreKinetic::ValenceOnly, (0, 0), (3, 4), Complex::I),
        ],
    );
}

/// The same with two spin channels of different filling.
#[test]
fn the_hamiltonian_is_the_orbital_derivative_of_the_scan_energy_with_spin() {
    let ctx = Ctx::new();
    let ground = orbitals(
        &ctx,
        [1, 1, 1],
        Spin::Collinear {
            initial_moment: 2.0,
            fixed_moment: Some(2.0),
        },
    );
    assert_eq!(ground.density.len(), 2);
    // Five bands filled in the majority channel, three in the minority.
    check_rotations(
        &ground,
        &[
            (CoreKinetic::Weizsaecker, (0, 0), (4, 5), Complex::ONE),
            (CoreKinetic::Weizsaecker, (0, 1), (2, 3), Complex::I),
        ],
    );
}
