//! The polarisation and screened interactions of a metal, against references
//! written here.
//!
//! - A free-electron gas in a box of plane waves: each Bloch state is one
//!   plane wave, so the polarisation is diagonal and equals the discrete
//!   Lindhard function `(2/V) Σ_p (f_p − f_{p+Q})/(ε_p − ε_{p+Q})`, summed
//!   here over momenta with the Fermi–Dirac function written here — no
//!   states, no matrix elements, no bands. Energies `½|p|²` on a cell of side
//!   `2π` and a mesh of four points are exact binary fractions, so
//!   degeneracies are exact.
//! - A tight-binding chain with a half-filled band: the double sum over all
//!   ordered pairs, a state with itself at `q = 0` included, with matrix
//!   elements summed directly (`common::dense_response`).
//! - The insulating limit: an insulator with its occupation function
//!   attached is the insulator without it, bit for bit.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx};
use qemicore_pw::occupations::Occupations;
use qemicore_tensor::complex::Complex;
use qemicore_wannier::{
    bloch::{Bloch, Smearing},
    crpa::{self, Screening},
    head::{self, Velocities},
    interactions,
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements, Polarisation},
};

const TAU: f64 = std::f64::consts::TAU;

fn unsupported(error: &QError, name: &str) -> bool {
    matches!(error, QError::Unsupported { what, .. } if what.contains(name))
}

fn invalid(error: &QError, name: &str) -> bool {
    matches!(error, QError::InvalidInput { field, .. } if field == name)
}

// ---------------------------------------------------------------- free gas

const GAS_MESH: usize = 4;
const GAS_MU: f64 = 0.3;
const GAS_WIDTH: f64 = 0.05;

/// The box of plane waves `|n_a| ≤ 1`.
fn gas_modes() -> Vec<[i32; 3]> {
    let mut out = Vec::new();
    for a in -1..=1 {
        for b in -1..=1 {
            for c in -1..=1 {
                out.push([a, b, c]);
            }
        }
    }
    out
}

/// `½|p|²` for `p = (i/4 + n₀, n₁, n₂)` in units where `2π/a = 1`.
fn gas_energy(i: usize, n: [i32; 3]) -> f64 {
    let p = [
        i as f64 / GAS_MESH as f64 + f64::from(n[0]),
        f64::from(n[1]),
        f64::from(n[2]),
    ];
    0.5 * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
}

/// The free-electron gas: at every mesh point the 27 plane waves of the box
/// as bands in ascending energy, Fermi–Dirac occupations attached.
fn gas(ctx: &Ctx) -> Bloch {
    let modes = gas_modes();
    let (mut eigenvalues, mut occupations, mut coefficients) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..GAS_MESH {
        let mut order: Vec<usize> = (0..modes.len()).collect();
        order.sort_by(|&a, &b| {
            gas_energy(i, modes[a])
                .total_cmp(&gas_energy(i, modes[b]))
                .then(a.cmp(&b))
        });
        let energies: Vec<f64> = order.iter().map(|&m| gas_energy(i, modes[m])).collect();
        occupations.push(
            energies
                .iter()
                .map(|&e| common::fermi(e, GAS_MU, GAS_WIDTH))
                .collect(),
        );
        eigenvalues.push(energies);
        coefficients.push(
            order
                .iter()
                .map(|&m| {
                    let mut state = vec![Complex::ZERO; modes.len()];
                    state[m] = Complex::ONE;
                    state
                })
                .collect(),
        );
    }
    let bloch = Bloch::new(
        ctx,
        common::cubic(TAU),
        [GAS_MESH, 1, 1],
        [8, 8, 8],
        eigenvalues,
        occupations,
        vec![modes; GAS_MESH],
        coefficients,
    )
    .unwrap();
    bloch
        .with_smearing(Smearing::new(Occupations::FermiDirac { width: GAS_WIDTH }, GAS_MU).unwrap())
        .unwrap()
}

/// The discrete Lindhard function at `Q = q + G` and imaginary frequency
/// `ω`, `(2/(N_k Ω)) Σ_p (f_p − f_{p'})/(ε_p − ε_{p'} + iω)` over the momenta
/// `p` of the box with `p' = p + Q` in the box too, the same state at
/// `Q = 0` taking `∂f/∂ε` (zero at `ω > 0`) and pairs of two full or two
/// empty states left out.
fn lindhard(q: usize, g: [i32; 3], omega: f64) -> Complex {
    let class = |f: f64| {
        if f <= 1e-8 {
            0
        } else if f >= 1.0 - 1e-8 {
            2
        } else {
            1
        }
    };
    let mut total = Complex::ZERO;
    for i in 0..GAS_MESH {
        for n in gas_modes() {
            let carry = ((i + q) / GAS_MESH) as i32;
            let other = (i + q) % GAS_MESH;
            let moved = [n[0] + g[0] + carry, n[1] + g[1], n[2] + g[2]];
            if moved.iter().any(|x| x.abs() > 1) {
                continue;
            }
            let (e, e2) = (gas_energy(i, n), gas_energy(other, moved));
            let (f, f2) = (
                common::fermi(e, GAS_MU, GAS_WIDTH),
                common::fermi(e2, GAS_MU, GAS_WIDTH),
            );
            let same = other == i && moved == n;
            // Two full or two empty states, or a full or empty state with
            // itself, form no pair (the documented class rule).
            if class(f) == class(f2) && class(f) != 1 {
                continue;
            }
            total += if same || e == e2 {
                if omega == 0.0 {
                    Complex::real(common::fermi_slope(e, GAS_MU, GAS_WIDTH))
                } else {
                    Complex::ZERO
                }
            } else {
                Complex::real(f - f2) * common::reciprocal(Complex::new(e - e2, omega))
            };
        }
    }
    total.scale(2.0 / (GAS_MESH as f64 * TAU.powi(3)))
}

#[test]
fn a_free_electron_gas_reproduces_the_lindhard_function_written_here() {
    let ctx = Ctx::new();
    let bloch = gas(&ctx);
    let controls = polarisation::Controls {
        bands: 27,
        cutoff: 1.2,
        target: Vec::new(),
        elements: Elements::Coefficients,
    };
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    assert!(p.kept > 0 && p.removed == 0);
    let (mut worst, mut largest, mut off) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (q, point) in p.points.iter().enumerate() {
        assert!(point.vectors.len() >= 7);
        for (row, g) in point.vectors.iter().enumerate() {
            let reference = lindhard(q, *g, 0.0);
            assert!(reference.im == 0.0 && reference.re <= 0.0);
            let value = point.matrix.get(row, row);
            worst = worst.max((value - reference).abs());
            largest = largest.max(reference.abs());
            for column in 0..point.vectors.len() {
                if column != row {
                    off = off.max(point.matrix.get(row, column).abs());
                }
            }
        }
    }
    println!(
        "free-electron Lindhard: largest {largest:.6e}, deviation {worst:.2e}, off-diagonal {off:.2e}"
    );
    assert!(largest > 1e-3);
    assert!(worst <= 1e-13 * largest, "{worst:e} of {largest:e}");
    assert_eq!(off, 0.0);
    // At q = 0 the G = 0 element is the Fermi-surface term alone: minus the
    // smeared density of states at the Fermi level per volume, over the
    // partially filled states.
    let mut dos = 0.0;
    for k in 0..GAS_MESH {
        for &e in bloch.eigenvalues(k) {
            let f = common::fermi(e, GAS_MU, GAS_WIDTH);
            if f > 1e-8 && f < 1.0 - 1e-8 {
                dos += common::fermi_slope(e, GAS_MU, GAS_WIDTH);
            }
        }
    }
    let dos = dos * 2.0 / (GAS_MESH as f64 * TAU.powi(3));
    let head = p.points[0].matrix.get(0, 0).re;
    assert!(head < -1e-3, "{head}");
    assert!((head - dos).abs() <= 1e-14 * dos.abs(), "{head} {dos}");
}

#[test]
fn the_lindhard_function_at_imaginary_frequencies_loses_its_fermi_surface_term() {
    let ctx = Ctx::new();
    let bloch = gas(&ctx);
    let controls = polarisation::Controls {
        bands: 27,
        cutoff: 1.2,
        target: Vec::new(),
        elements: Elements::Coefficients,
    };
    let frequencies = [0.0, 0.07, 0.6];
    let entries = polarisation::imaginary(&ctx, &bloch, &controls, &frequencies).unwrap();
    assert_eq!(
        entries[0].polarisation,
        polarisation::run(&ctx, &bloch, &controls).unwrap()
    );
    assert_eq!(entries[0].odd, 0.0);
    for entry in &entries[1..] {
        let mut worst: f64 = 0.0;
        let mut largest: f64 = 0.0;
        for (q, point) in entry.polarisation.points.iter().enumerate() {
            for (row, g) in point.vectors.iter().enumerate() {
                // The even part of a diagonal matrix is its real part.
                let reference = lindhard(q, *g, entry.frequency).re;
                worst = worst.max((point.matrix.get(row, row).re - reference).abs());
                largest = largest.max(reference.abs());
            }
        }
        assert!(
            worst <= 1e-13 * largest,
            "{}: {worst:e} {largest:e}",
            entry.frequency
        );
        // The intraband term is static: at q = 0, G = 0 nothing is left.
        assert_eq!(entry.polarisation.points[0].matrix.get(0, 0).abs(), 0.0);
        // The box of plane waves is not symmetric under p → −p, so these
        // states lack time-reversal symmetry, and the odd part says so.
        assert!(entry.odd > 1e-3, "{}", entry.odd);
    }
}

// ---------------------------------------------------------------- the chain

const CHAIN_MU: f64 = -0.2;
const CHAIN_WIDTH: f64 = 0.05;

/// One s band of width 0.4 Ha along x centred on −0.2 Ha, and three empty
/// bands near 0.9, 1.4 and 1.8 Ha, with real hoppings.
fn chain_model(mesh: [usize; 3]) -> common::Model {
    let home = [
        [-0.2, 0.04, 0.0, 0.01],
        [0.04, 0.9, 0.05, 0.0],
        [0.0, 0.05, 1.4, 0.02],
        [0.01, 0.0, 0.02, 1.8],
    ];
    let along = [
        [0.1, 0.02, 0.0, 0.0],
        [0.01, 0.03, 0.0, 0.0],
        [0.0, 0.0, -0.02, 0.01],
        [0.0, 0.0, 0.0, 0.02],
    ];
    let block = |m: &[[f64; 4]; 4], transpose: bool| -> Vec<Complex> {
        (0..16)
            .map(|index| {
                let (i, j) = (index / 4, index % 4);
                Complex::real(if transpose { m[j][i] } else { m[i][j] })
            })
            .collect()
    };
    common::Model {
        a: 5.0,
        mesh,
        nmax: 1,
        orbitals: [
            ([0.0, 0.0, 0.0], 0.8),
            ([0.5, 0.5, 0.5], 0.7),
            ([0.5, 0.0, 0.0], 0.75),
            ([0.0, 0.5, 0.5], 0.85),
        ]
        .map(|(centre, width)| common::Orbital { centre, width })
        .to_vec(),
        hoppings: vec![
            ([0, 0, 0], block(&home, false)),
            ([1, 0, 0], block(&along, false)),
            ([-1, 0, 0], block(&along, true)),
        ],
        seed: 5,
        grid: Some(8),
    }
}

fn smearing() -> Smearing {
    Smearing::new(Occupations::FermiDirac { width: CHAIN_WIDTH }, CHAIN_MU).unwrap()
}

/// The chain on a mesh of six points with Fermi–Dirac occupations, without
/// and with the occupation function attached.
fn chain(ctx: &Ctx) -> (Bloch, Bloch) {
    let built = chain_model([6, 1, 1]).build(ctx);
    let plain = common::occupied(ctx, &built.bloch, |k, n| {
        common::fermi(built.bloch.eigenvalues(k)[n], CHAIN_MU, CHAIN_WIDTH)
    });
    let smeared = plain.clone().with_smearing(smearing()).unwrap();
    (plain, smeared)
}

fn localised(ctx: &Ctx, bloch: &Bloch) -> Wannier {
    let overlaps =
        overlaps::run(ctx, bloch, 0..1, &[Trial::gaussian([0.0; 3], 0, 0, 0.8)]).unwrap();
    let controls = mlwf::Controls {
        reality_check: false,
        ..mlwf::Controls::default()
    };
    mlwf::run(ctx, bloch, &overlaps, &controls).unwrap()
}

fn sum(target: &[usize]) -> polarisation::Controls {
    polarisation::Controls {
        bands: 4,
        cutoff: 1.5,
        target: target.to_vec(),
        elements: Elements::Automatic,
    }
}

fn screening(kind: Screening) -> crpa::Controls {
    crpa::Controls {
        screening: kind,
        bands: 4,
        cutoff: 1.5,
        band_step: 1,
        cutoff_step: 0.3,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: false,
        },
    }
}

#[test]
fn a_tight_binding_metal_reproduces_the_double_sum_with_its_fermi_surface() {
    let ctx = Ctx::new();
    let (_, bloch) = chain(&ctx);
    // A Fermi surface: band 0 partially filled at most points, the others
    // empty.
    let partial = (0..6)
        .filter(|&k| {
            let f = bloch.occupations(k)[0];
            f > 1e-6 && f < 1.0 - 1e-6
        })
        .count();
    assert!(partial >= 4, "{partial}");
    assert!((0..6).all(|k| bloch.occupations(k)[1] < 1e-8));
    let p = polarisation::run(&ctx, &bloch, &sum(&[])).unwrap();
    let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
    for (q, point) in p.points.iter().enumerate() {
        let reference = common::dense_response(
            &bloch,
            4,
            &[],
            q,
            &point.vectors,
            0.0,
            Some((CHAIN_MU, CHAIN_WIDTH)),
        );
        let (w, l) = common::deviation(&point.matrix, &reference);
        worst = worst.max(w);
        largest = largest.max(l);
    }
    println!("tight-binding chain: largest {largest:.6e}, deviation {worst:.2e}");
    assert!(largest > 1e-4);
    assert!(worst <= 1e-12 * largest, "{worst:e} of {largest:e}");
    // The intraband term is what makes it a metal: without it (the dense sum
    // without the occupation function skips equal energies and a state with
    // itself) the q = 0 matrix differs.
    let insulating = common::dense_response(&bloch, 4, &[], 0, &p.points[0].vectors, 0.0, None);
    let (difference, _) = common::deviation(&p.points[0].matrix, &insulating);
    assert!(difference > 1e-3 * largest, "{difference:e}");
}

#[test]
fn the_full_rpa_of_a_metal_is_screened_below_its_constrained_and_bare_values() {
    let ctx = Ctx::new();
    let (plain, bloch) = chain(&ctx);
    let wannier = localised(&ctx, &bloch);
    let full = crpa::run(&ctx, &bloch, &wannier, &screening(Screening::Full)).unwrap();
    let constrained =
        crpa::run(&ctx, &bloch, &wannier, &screening(Screening::Constrained)).unwrap();
    let (u_rpa, u_crpa, u_bare) = (
        full.interactions.density[0],
        constrained.interactions.density[0],
        full.bare.density[0],
    );
    let madelung = full.bare.madelung;
    println!(
        "metal chain: U_RPA {u_rpa:.6}, U_cRPA {u_crpa:.6}, U_bare {u_bare:.6} Ha; Madelung constant of the supercell {madelung:.6} Ha"
    );
    // The ordering holds for the whole element, the Q = 0 term being the
    // bare one in all three. That term is what is left when the screening of
    // everything else is complete — every other part of W is positive
    // semidefinite — so the full RPA of the metal lies above it; on this
    // elongated supercell it is negative, and so is U_RPA. The warning says
    // why.
    assert!(madelung < u_rpa && u_rpa < u_crpa && u_crpa < u_bare);
    let record = full.interactions.screening.as_ref().unwrap();
    assert!(record.target.is_empty() && record.equals_rpa);
    assert!(record.warnings.iter().any(|w| w == crpa::METAL_WARNING));
    // Its band-group target holds the only Fermi surface: no warning, and
    // the occupation function changes nothing — the constrained result is
    // the one without it, bit for bit.
    let record = constrained.interactions.screening.as_ref().unwrap();
    assert!(!record.warnings.iter().any(|w| w == crpa::METAL_WARNING));
    let without = crpa::run(&ctx, &plain, &wannier, &screening(Screening::Constrained)).unwrap();
    assert_eq!(
        without.interactions.density,
        constrained.interactions.density
    );
    assert_eq!(
        without.interactions.intersite,
        constrained.interactions.intersite
    );
    // Without it the full RPA is refused, as it always was.
    let refused = crpa::run(&ctx, &plain, &wannier, &screening(Screening::Full)).unwrap_err();
    assert!(
        unsupported(&refused, "the polarisation of a metal"),
        "{refused:?}"
    );

    // The screened U from the double sum, as a supplied polarisation, equals
    // the crate's single-setting screen of its own polarisation.
    let own = polarisation::run(&ctx, &bloch, &sum(&[])).unwrap();
    let dense = Polarisation {
        points: own
            .points
            .iter()
            .enumerate()
            .map(|(q, point)| {
                let mut point = point.clone();
                let reference = common::dense_response(
                    &bloch,
                    4,
                    &[],
                    q,
                    &point.vectors,
                    0.0,
                    Some((CHAIN_MU, CHAIN_WIDTH)),
                );
                let (hermitian, _) = common::split_hermitian(&reference);
                point.matrix = hermitian;
                point
            })
            .collect(),
        ..own.clone()
    };
    let controls = screening(Screening::Full).interactions;
    let a = crpa::screen(&ctx, &bloch, &wannier, &own, &controls).unwrap();
    let b = crpa::screen(&ctx, &bloch, &wannier, &dense, &controls).unwrap();
    let difference = (a.interactions.density[0] - b.interactions.density[0]).abs();
    assert!(difference < 1e-13, "{difference:e}");
    assert!((a.interactions.density[0] - u_rpa).abs() < 1e-12);
    assert!(
        a.interactions
            .screening
            .as_ref()
            .unwrap()
            .warnings
            .iter()
            .any(|w| w == crpa::METAL_WARNING)
    );
}

#[test]
fn an_insulator_is_unchanged_by_its_occupation_function() {
    let ctx = Ctx::new();
    let built = common::five([2, 2, 2], 1).build(&ctx);
    let (mu, width) = (-0.1, 0.004);
    let plain = common::occupied(&ctx, &built.bloch, |k, n| {
        common::fermi(built.bloch.eigenvalues(k)[n], mu, width)
    });
    // Every state is full or empty to the class tolerance: an insulator.
    for k in 0..plain.kpoints() {
        for &f in plain.occupations(k) {
            assert!(!(1e-8..=1.0 - 1e-8).contains(&f), "{f}");
        }
    }
    let smeared = plain
        .clone()
        .with_smearing(Smearing::new(Occupations::FermiDirac { width }, mu).unwrap())
        .unwrap();
    for target in [vec![], vec![1, 2]] {
        let controls = polarisation::Controls {
            bands: 5,
            cutoff: 1.5,
            target,
            elements: Elements::Automatic,
        };
        let a = polarisation::run(&ctx, &plain, &controls).unwrap();
        let b = polarisation::run(&ctx, &smeared, &controls).unwrap();
        assert_eq!(a, b);
        // And the smeared insulator is the one with fixed filling to within
        // the tails of the function.
        let fixed = common::occupied(&ctx, &built.bloch, |_, n| f64::from(u8::from(n < 2)));
        let c = polarisation::run(&ctx, &fixed, &controls).unwrap();
        for (x, y) in a.points.iter().zip(&c.points) {
            let (worst, largest) = common::deviation(&x.matrix, &y.matrix);
            assert!(worst < 1e-10 * largest, "{worst:e}");
        }
    }
}

#[test]
fn the_limit_of_a_metal_and_unusable_occupation_functions_are_refused_by_name() {
    let ctx = Ctx::new();
    let (plain, bloch) = chain(&ctx);
    // The limit q → 0 of a metal is not computed, with or without the
    // occupation function.
    let refused = head::run(&ctx, &bloch, &sum(&[]), Velocities::Local).unwrap_err();
    assert!(
        unsupported(&refused, "the polarisation of a metal in the limit q → 0"),
        "{refused:?}"
    );
    let refused = head::run(&ctx, &plain, &sum(&[]), Velocities::Local).unwrap_err();
    assert!(
        unsupported(&refused, "the polarisation of a metal"),
        "{refused:?}"
    );
    // With the metallic band in the target it is computed, as before.
    assert!(head::run(&ctx, &bloch, &sum(&[0]), Velocities::Local).is_ok());
    // Without the function the polarisation of the metal is refused.
    let refused = polarisation::run(&ctx, &plain, &sum(&[])).unwrap_err();
    assert!(
        unsupported(&refused, "the polarisation of a metal"),
        "{refused:?}"
    );

    // Functions that cannot be attached.
    for scheme in [
        Occupations::MethfesselPaxton { width: 0.01 },
        Occupations::Cold { width: 0.01 },
    ] {
        assert!(unsupported(
            &Smearing::new(scheme, 0.0).unwrap_err(),
            "Methfessel–Paxton or cold"
        ));
    }
    for (scheme, mu) in [
        (Occupations::Fixed, 0.0),
        (Occupations::Gaussian { width: 0.0 }, 0.0),
        (Occupations::FermiDirac { width: f64::NAN }, 0.0),
        (Occupations::FermiDirac { width: 0.01 }, f64::INFINITY),
    ] {
        assert!(invalid(
            &Smearing::new(scheme, mu).unwrap_err(),
            "wannier.smearing"
        ));
    }
    // A function that is not the one the occupations came from.
    let wrong = Smearing::new(
        Occupations::FermiDirac { width: CHAIN_WIDTH },
        CHAIN_MU + 0.01,
    )
    .unwrap();
    assert!(invalid(
        &plain.clone().with_smearing(wrong).unwrap_err(),
        "wannier.smearing"
    ));
    let gaussian = Smearing::new(Occupations::Gaussian { width: CHAIN_WIDTH }, CHAIN_MU).unwrap();
    assert!(invalid(
        &plain.with_smearing(gaussian).unwrap_err(),
        "wannier.smearing"
    ));
    // The derivative is never positive and integrates to −1 over energy.
    let s = smearing();
    let g = Smearing::new(Occupations::Gaussian { width: 0.03 }, 0.1).unwrap();
    for function in [s, g] {
        let (mut total, step) = (0.0, 1e-4);
        for i in -20_000..=20_000 {
            let e = function.fermi_level() + f64::from(i) * step;
            let slope = function.derivative(e);
            assert!(slope <= 0.0);
            total += slope * step;
        }
        assert!((total + 1.0).abs() < 1e-9, "{total}");
        // Against a central difference of the occupation itself.
        let e = function.fermi_level() + 0.37 * function.width();
        let h = 1e-6;
        let numeric = (function.occupation(e + h) - function.occupation(e - h)) / (2.0 * h);
        assert!((numeric - function.derivative(e)).abs() < 1e-7 * function.derivative(e).abs());
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn the_polarisation_of_a_metal_is_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let (_, bloch) = chain(&ctx);
    let bits = || -> Vec<u64> {
        let ctx = Ctx::new();
        let p = polarisation::run(&ctx, &bloch, &sum(&[])).unwrap();
        p.points
            .iter()
            .flat_map(|point| {
                point
                    .matrix
                    .as_slice()
                    .iter()
                    .flat_map(|z: &Complex| [z.re.to_bits(), z.im.to_bits()])
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let reference = pool(1).install(bits);
    for threads in [2, 8] {
        assert_eq!(pool(threads).install(bits), reference);
    }
}
