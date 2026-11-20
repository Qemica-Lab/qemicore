//! The exchange matrix contracted with occupied orbitals against the one
//! contracted with the density.
//!
//! With `P = W W†` the two are the same matrix, `B P B† = (B W)(B W)†`, and
//! differ only in the order of the floating-point sums: the tests hold them
//! together to `1e-12` on elements of order one (measured differences are a
//! few `1e-16`), for restricted and spin-channel factors, integer and
//! fractional occupations, at the zone centre and on a 2×2×2 mesh. They are
//! not bit for bit the same, which is why the density contraction stays the
//! default; a cycle run with either reaches the same energy to `1e-10`.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::Pbe0;
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{self, Spin};
use qemicore_gbloch::{
    C, CMatrix, Cell, ExchangeContraction, KPoints, Occupations, Settings, fitting, overlap, rhf,
};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    }
}

fn orbitals(settings: Settings) -> Settings {
    Settings {
        exchange_contraction: ExchangeContraction::Orbitals,
        ..settings
    }
}

fn largest_difference(a: &[CMatrix], b: &[CMatrix]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.add_scaled(-1.0, y).max_abs())
        .fold(0.0, f64::max)
}

fn bits(matrices: &[CMatrix]) -> Vec<Vec<(u64, u64)>> {
    matrices
        .iter()
        .map(|m| {
            m.as_slice()
                .iter()
                .map(|v| (v.re.to_bits(), v.im.to_bits()))
                .collect()
        })
        .collect()
}

/// `g Σ_i f_i C_i C_i†`, summed band by band.
fn density(coefficients: &CMatrix, occupations: &[f64], degeneracy: f64) -> CMatrix {
    let n = coefficients.rows();
    let mut out = CMatrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = C::ZERO;
            for (i, &f) in occupations.iter().enumerate() {
                acc += (coefficients.get(mu, i) * coefficients.get(nu, i).conj())
                    .scale(degeneracy * f);
            }
            out.set(mu, nu, acc);
        }
    }
    out
}

/// Occupations of the bands of one k-point.
#[derive(Clone, Copy)]
enum Filling {
    /// The lowest bands, each filled once.
    Lowest(usize),
    /// Fractions that differ between k-points, with exact zeros.
    Fractional,
}

impl Filling {
    fn at(self, k: usize, bands: usize) -> Vec<f64> {
        match self {
            Self::Lowest(count) => vec![1.0; count],
            Self::Fractional => {
                let base = [1.0, 0.83, 0.31, 2.5e-3, 0.0, 1e-9];
                (0..bands).map(|i| base[(i + k) % base.len()]).collect()
            }
        }
    }
}

/// The triclinic H2 + He cell in 6-31G, six functions and two occupied
/// bands, so that the factors are rectangular: every kind of factor on one
/// fit, at the zone centre and on a 2×2×2 mesh whose tensors are complex.
#[test]
#[allow(clippy::too_many_lines)] // One table of cases and what is held for each.
fn the_orbital_contraction_is_the_density_contraction() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    for divisions in [[1, 1, 1], [2, 2, 2]] {
        let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
        let nk = kpoints.len();
        let one = overlap::run(&ctx, &cell, &kpoints, &loose()).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &loose()).expect("fit");
        let xi = rhf::madelung(&ctx, kpoints.supercell()).expect("Madelung");
        let restricted = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &loose()).expect("RHF");
        let triplet = uhf::solve(
            &ctx,
            &cell,
            &kpoints,
            &one,
            &fitted,
            &loose(),
            Spin::fixed(2),
        )
        .expect("UHF");
        let bands = restricted.coefficients[0].cols();
        let cases: [(&str, &[CMatrix], Filling, f64); 6] = [
            (
                "restricted, integer",
                &restricted.coefficients,
                Filling::Lowest(2),
                2.0,
            ),
            (
                "restricted, fractional",
                &restricted.coefficients,
                Filling::Fractional,
                2.0,
            ),
            (
                "alpha, integer",
                &triplet.alpha.coefficients,
                Filling::Lowest(3),
                1.0,
            ),
            (
                "beta, integer",
                &triplet.beta.coefficients,
                Filling::Lowest(1),
                1.0,
            ),
            (
                "alpha, fractional",
                &triplet.alpha.coefficients,
                Filling::Fractional,
                1.0,
            ),
            (
                "an empty channel",
                &triplet.beta.coefficients,
                Filling::Lowest(0),
                1.0,
            ),
        ];
        for (name, coefficients, filling, degeneracy) in cases {
            let occupations = |k: usize| filling.at(k, bands);
            let factors: Vec<CMatrix> = (0..nk)
                .map(|k| rhf::factor(&coefficients[k], &occupations(k), degeneracy).expect("W"))
                .collect();
            let densities: Vec<CMatrix> = (0..nk)
                .map(|k| density(&coefficients[k], &occupations(k), degeneracy))
                .collect();
            // The factor is a factor of the density built band by band.
            let rebuilt: Vec<CMatrix> = factors.iter().map(|w| w.matmul(&w.adjoint())).collect();
            assert!(largest_difference(&rebuilt, &densities) < 1e-14, "{name}");
            let from_density =
                rhf::exchange(&ctx, &fitted, &kpoints, &one.overlap, &densities, xi).expect("K");
            let from_orbitals = rhf::exchange_from_orbitals(
                &ctx,
                &fitted,
                &kpoints,
                &one.overlap,
                &densities,
                &factors,
                xi,
            )
            .expect("K");
            let difference = largest_difference(&from_density, &from_orbitals);
            let scale = from_density
                .iter()
                .map(CMatrix::max_abs)
                .fold(0.0, f64::max);
            println!(
                "{divisions:?} {name}: columns {:?}, |K| {scale:.3}, difference {difference:.1e}",
                factors.iter().map(CMatrix::cols).collect::<Vec<_>>()
            );
            assert!(difference < 1e-12, "{name}: {difference:e}");
            assert!(
                from_orbitals.iter().all(|k| k.anti_hermitian_norm() == 0.0),
                "{name}"
            );
            // The same bits on any number of threads.
            let on = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool")
                    .install(|| {
                        rhf::exchange_from_orbitals(
                            &ctx,
                            &fitted,
                            &kpoints,
                            &one.overlap,
                            &densities,
                            &factors,
                            xi,
                        )
                        .expect("K")
                    })
            };
            let single = bits(&on(1));
            assert_eq!(single, bits(&on(2)), "{name}");
            assert_eq!(single, bits(&on(8)), "{name}");
            assert_eq!(single, bits(&from_orbitals), "{name}");
        }
    }
}

/// What has no factor is given none, and zero occupations hold no column.
#[test]
fn the_factor_exists_only_for_occupations_of_one_sign() {
    let mut c = CMatrix::zeros(3, 3);
    for (index, value) in [0.4, -0.2, 0.9, 0.1, 0.7, -0.3, 0.5, 0.6, 0.8]
        .into_iter()
        .enumerate()
    {
        c.set(index / 3, index % 3, C::new(value, 0.1 * value - 0.05));
    }
    let w = rhf::factor(&c, &[1.0, 0.0, 0.25], 2.0).expect("factor");
    assert_eq!((w.rows(), w.cols()), (3, 2));
    for mu in 0..3 {
        assert_eq!(w.get(mu, 0), c.get(mu, 0).scale(2.0_f64.sqrt()));
        assert_eq!(w.get(mu, 1), c.get(mu, 2).scale(0.5_f64.sqrt()));
    }
    assert_eq!(rhf::factor(&c, &[], 1.0).expect("empty").cols(), 0);
    // Methfessel–Paxton occupations may be negative, cold ones above one.
    assert!(rhf::factor(&c, &[1.02, -0.01], 2.0).is_none());
    assert!(rhf::factor(&c, &[1.02, 0.3], 2.0).is_some());
    assert!(rhf::factor(&c, &[1.0, f64::NAN], 2.0).is_none());
    assert!(rhf::factor(&c, &[1.0], 0.0).is_none());
    assert!(rhf::factor(&c, &[1.0], -1.0).is_none());
}

/// Hartree–Fock on a 2×2×2 mesh and a global hybrid at the zone centre: the
/// cycle run with the orbital contraction is the cycle run with the density.
#[test]
fn restricted_cycles_reach_the_same_state_with_either_contraction() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 2, 2])).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, &loose()).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &loose()).expect("fit");
    let density = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &loose()).expect("RHF");
    let orbital =
        rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &orbitals(loose())).expect("RHF");
    let difference = orbital.energy_total - density.energy_total;
    println!(
        "HF 2x2x2: {:.12} against {:.12}, {difference:.1e}; exchange {:.1e}; Fock {:.1e}",
        orbital.energy_total,
        density.energy_total,
        orbital.energy_exchange - density.energy_exchange,
        largest_difference(&orbital.fock, &density.fock)
    );
    assert!(difference.abs() < 1e-10);
    assert!((orbital.energy_exchange - density.energy_exchange).abs() < 1e-10);
    assert!(largest_difference(&orbital.fock, &density.fock) < 1e-8);
    assert_eq!(orbital.history.len(), density.history.len());

    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        ..KsSettings::default()
    };
    let density = rks::run(&ctx, &cell, &gamma, &Pbe0, &loose(), &ks).expect("PBE0");
    let orbital = rks::run(&ctx, &cell, &gamma, &Pbe0, &orbitals(loose()), &ks).expect("PBE0");
    let difference = orbital.state.energy_total - density.state.energy_total;
    println!(
        "PBE0 at the zone centre: {:.12} against {:.12}, {difference:.1e}",
        orbital.state.energy_total, density.state.energy_total
    );
    assert!(difference.abs() < 1e-10);
    assert!((orbital.state.energy_exchange - density.state.energy_exchange).abs() < 1e-10);
}

/// A smeared metal, whose factors carry `√(2f)`, and Methfessel–Paxton
/// occupations, whose negative ones leave a build on the density.
#[test]
fn smeared_cycles_reach_the_same_state_with_either_contraction() {
    let ctx = Ctx::new();
    // The hydrogen chain of `smearing.rs`: one electron per cell, a metal.
    let vectors = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]];
    let crystal = crystal(vectors, &[(1, [0.2, 0.3, 0.1])]);
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 4])).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, &loose()).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &loose()).expect("fit");
    for occupations in [
        Occupations::FermiDirac { width: 0.05 },
        Occupations::Gaussian { width: 0.08 },
        Occupations::MethfesselPaxton {
            order: 1,
            width: 0.08,
        },
    ] {
        let settings = Settings {
            occupations,
            ..loose()
        };
        let density = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
        let orbital =
            rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &orbitals(settings)).expect("RHF");
        let smeared = density.smearing.as_ref().expect("smeared");
        let fractional = smeared
            .occupations
            .iter()
            .flatten()
            .flatten()
            .filter(|&&f| f > 1e-6 && f < 1.0 - 1e-6)
            .count();
        let negative = smeared
            .occupations
            .iter()
            .flatten()
            .flatten()
            .any(|&f| f < 0.0);
        let difference = orbital.energy_total - density.energy_total;
        println!(
            "{}: {:.12} against {:.12}, {difference:.1e}; {fractional} fractional occupations, \
             negative ones: {negative}",
            occupations.name(),
            orbital.energy_total,
            density.energy_total
        );
        assert!(fractional > 0, "the test needs a metal");
        assert!(difference.abs() < 1e-10);
        let free = orbital.smearing.as_ref().expect("smeared").energy_free - smeared.energy_free;
        assert!(free.abs() < 1e-10);
    }
}

/// Both channels: a triplet with fixed occupations on a two-point mesh, a
/// free moment under smearing, and a start with site moments, whose first
/// build has no orbitals behind its densities.
#[test]
fn unrestricted_cycles_reach_the_same_state_with_either_contraction() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    // Six bands, so that a smeared triplet has empty states in both channels.
    let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, &loose()).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &loose()).expect("fit");
    let run = |settings: &Settings, spin: Spin| {
        uhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings, spin).expect("UHF")
    };
    let smeared = Settings {
        occupations: Occupations::FermiDirac { width: 0.2 },
        ..loose()
    };
    for (name, settings, spin) in [
        ("fixed triplet", loose(), Spin::fixed(2)),
        ("fixed singlet", loose(), Spin::fixed(0)),
        ("smeared, moment held", smeared, Spin::fixed(2)),
        ("smeared, moment free", smeared, Spin::free(2)),
    ] {
        let density = run(&settings, spin);
        let orbital = run(&orbitals(settings), spin);
        let difference = orbital.energy_total - density.energy_total;
        println!(
            "{name}: {:.12} against {:.12}, {difference:.1e}; moment {:.6}",
            orbital.energy_total, density.energy_total, orbital.moment
        );
        assert!(difference.abs() < 1e-10, "{name}");
        assert!(
            (orbital.energy_exchange - density.energy_exchange).abs() < 1e-10,
            "{name}"
        );
        assert!((orbital.moment - density.moment).abs() < 1e-8, "{name}");
        assert!(
            largest_difference(&orbital.alpha.fock, &density.alpha.fock) < 1e-7,
            "{name}"
        );
    }

    // The antiferromagnetic chain of `broken_symmetry.rs`, from site moments.
    let settings = Settings {
        eta: 0.1,
        convergence: 1e-9,
        ..Settings::default()
    };
    let vectors = [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 7.0]];
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 3.4])];
    let chain = common::crystal(vectors, &atoms);
    let cell = Cell::new(&ctx, &chain, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 2])).expect("mesh");
    let moments = [1.0, -1.0];
    let from = |settings: &Settings| {
        uhf::run_from(&ctx, &cell, &kpoints, settings, Spin::fixed(0), &moments).expect("UHF")
    };
    let density = from(&settings);
    let orbital = from(&orbitals(settings));
    let difference = orbital.energy_total - density.energy_total;
    println!(
        "site moments: {:.12} against {:.12}, {difference:.1e}; moments {:?}",
        orbital.energy_total, density.energy_total, orbital.site_moments
    );
    assert!(difference.abs() < 1e-10);
    assert!(
        orbital.site_moments[0] > 0.5,
        "the antiferromagnet survived"
    );
    // The first build is contracted with the density in both: same bits.
    assert_eq!(
        orbital.history[0].energy.to_bits(),
        density.history[0].energy.to_bits()
    );
}
