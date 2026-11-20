//! Unrestricted Hartree–Fock and Kohn–Sham over a k-mesh.
//!
//! The references:
//!
//! - the restricted cycles: a closed-shell state run through the
//!   unrestricted cycle, with fixed or smeared occupations, is the
//!   restricted state;
//! - the molecular code: a radical in a large cubic cell at Γ approaches the
//!   molecular UHF (and UKS) energy of `qemicore_scf` by the derived law
//!   `E(L) = E_mol − (2π/3)(Ω_α + Ω_β + |μ|²)/L³`, the restricted law of
//!   `molecular_limit.rs` channel by channel: each spin's exchange hole sees
//!   the kernel `1/r + (2π/3L³) r²` and contributes `−(2π/3L³) Ω_σ`, with
//!   `Ω_σ` the gauge-invariant spread of that spin's occupied orbitals. Both
//!   spreads come from the molecular orbitals and the molecular engine's
//!   moment integrals;
//! - Bloch's theorem: a ferromagnetic cell on a two-point mesh equals the
//!   doubled cell at Γ;
//! - the zero-width limit of the smeared unrestricted cycle, with the moment
//!   held and with it free.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{self, Spin, UhfResult};
use qemicore_gbloch::{CMatrix, Cell, KPoints, Occupations, Settings, rhf, uks};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::{FockBuild, ScfSettings};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    }
}

fn coarse() -> KsSettings {
    KsSettings {
        grid: coarse_grid(30, 17),
        ..KsSettings::default()
    }
}

fn largest_difference(a: &[CMatrix], b: &[CMatrix]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.add_scaled(-1.0, y).max_abs())
        .fold(0.0, f64::max)
}

fn code<T>(result: qemicore_common::Result<T>) -> (String, String) {
    let error = result.err().expect("a refusal");
    (error.code().to_string(), error.to_string())
}

/// Closed shells: fixed Hartree–Fock on a two-point mesh, PBE at Γ, and
/// smeared Hartree–Fock with a free moment on a metallic chain.
#[test]
fn a_closed_shell_through_the_unrestricted_cycle_is_the_restricted_state() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let restricted = rhf::run(&ctx, &cell, &kpoints, &loose()).expect("RHF");
    let unrestricted = uhf::run(&ctx, &cell, &kpoints, &loose(), Spin::fixed(0)).expect("UHF");
    let difference = unrestricted.energy_total - restricted.energy_total;
    println!(
        "HF: RHF {:.12} UHF {:.12} {difference:.1e}",
        restricted.energy_total, unrestricted.energy_total
    );
    assert!(difference.abs() < 1e-10);
    assert!(largest_difference(&unrestricted.alpha.fock, &restricted.fock) < 1e-10);
    assert!(largest_difference(&unrestricted.alpha.density, &unrestricted.beta.density) < 1e-12);
    assert!(unrestricted.moment.abs() < 1e-12);
    assert!((unrestricted.energy_exchange - restricted.energy_exchange).abs() < 1e-10);

    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let restricted = rks::run(&ctx, &cell, &gamma, &Pbe, &loose(), &coarse()).expect("RKS");
    let unrestricted = uks::run(
        &ctx,
        &cell,
        &gamma,
        &Pbe,
        &loose(),
        &coarse(),
        Spin::fixed(0),
    )
    .expect("UKS");
    let difference = unrestricted.state.energy_total - restricted.state.energy_total;
    println!(
        "PBE: RKS {:.12} UKS {:.12} {difference:.1e}",
        restricted.state.energy_total, unrestricted.state.energy_total
    );
    assert!(difference.abs() < 1e-10);
    assert!((unrestricted.energy_xc - restricted.energy_xc).abs() < 1e-10);
    assert!(largest_difference(&unrestricted.state.beta.fock, &restricted.state.fock) < 1e-10);

    // A metal: the hydrogen chain of `smearing.rs`, one Fermi level for both
    // channels, which an unpolarised start leaves unpolarised.
    // One electron per cell cannot start unpolarised with integer counts;
    // a doubled cell can.
    let (v, all) = replicate(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]],
        &[(1, [0.2, 0.3, 0.1])],
        [1, 1, 2],
    );
    let doubled = common::crystal(v, &all);
    let cell2 = Cell::open(&ctx, &doubled, 0, "6-31G", JKFIT).expect("doubled chain");
    let mesh2 = KPoints::new(&ctx, &cell2, mesh([1, 1, 2])).expect("mesh");
    let smeared = Settings {
        occupations: Occupations::FermiDirac { width: 0.05 },
        ..loose()
    };
    let restricted = rhf::run(&ctx, &cell2, &mesh2, &smeared).expect("smeared RHF");
    let unrestricted =
        uhf::run(&ctx, &cell2, &mesh2, &smeared, Spin::free(0)).expect("smeared UHF");
    let (r, u) = (
        restricted.smearing.as_ref().expect("smeared"),
        unrestricted.smearing.as_ref().expect("smeared"),
    );
    println!(
        "smeared: RHF F {:.12} UHF F {:.12} S {:.6}",
        r.energy_free, u.energy_free, u.entropy
    );
    assert!(u.entropy > 0.1, "not a metal");
    assert!((r.energy_free - u.energy_free).abs() < 1e-10);
    assert!((r.entropy - u.entropy).abs() < 1e-10);
    assert_eq!(u.fermi_levels.len(), 1);
    assert!((r.fermi_levels[0] - u.fermi_levels[0]).abs() < 1e-9);
    // Held at zero, each channel has its own level, and by symmetry the
    // state is the same.
    let held = uhf::run(&ctx, &cell2, &mesh2, &smeared, Spin::fixed(0)).expect("held moment");
    let h = held.smearing.as_ref().expect("smeared");
    assert_eq!(h.fermi_levels.len(), 2);
    assert!((h.energy_free - u.energy_free).abs() < 1e-10);
    assert!((h.fermi_levels[0] - h.fermi_levels[1]).abs() < 1e-9);
}

/// `(E_mol, Ω_α + Ω_β, |μ|²)` of a doublet from the molecular UHF with the
/// density-fitted Fock build over [`JKFIT`].
fn molecular_doublet(atoms: &[(u32, [f64; 3])]) -> (f64, f64, f64) {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|&(z, r)| Atom {
                z,
                position: Point::bohr(r[0], r[1], r[2]),
            })
            .collect(),
        0,
        2,
    )
    .expect("doublet");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: JKFIT },
        ..ScfSettings::default()
    };
    let scf = qemicore_scf::uhf::run(&ctx, &mol, &basis, &engine, settings).expect("molecular UHF");
    let n = basis.n_functions();
    let moment = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("moment")
    };
    let (mut spread, mut dipole_squared) = (0.0, 0.0);
    for axis in Axis::ALL {
        let (second, first) = (
            moment(OneElectronOperator::SecondMoment(axis, axis)),
            moment(OneElectronOperator::Dipole(axis)),
        );
        let mut dipole: f64 = atoms
            .iter()
            .map(|&(z, r)| f64::from(z) * r[axis.index()])
            .sum();
        for channel in [&scf.alpha, &scf.beta] {
            let c = &channel.coefficients;
            let element = |m: &qemicore_tensor::dense::Matrix<f64>, i: usize, j: usize| {
                let mut acc = 0.0;
                for mu in 0..n {
                    for nu in 0..n {
                        acc += c.get(mu, i) * m.get(mu, nu) * c.get(nu, j);
                    }
                }
                acc
            };
            for i in 0..channel.n_occupied {
                spread += element(&second, i, i);
                dipole -= element(&first, i, i);
                for j in 0..channel.n_occupied {
                    spread -= element(&first, i, j).powi(2);
                }
            }
        }
        dipole_squared += dipole * dipole;
    }
    (scf.energy_total, spread, dipole_squared)
}

/// The doublet off-centre in a cube of edge `l` at Γ.
fn boxed(atoms: &[(u32, [f64; 3])], l: f64, functional: Option<&Pbe>) -> f64 {
    let ctx = Ctx::new();
    let shifted: Vec<(u32, [f64; 3])> = atoms
        .iter()
        .map(|&(z, r)| (z, [r[0] + 0.37 * l, r[1] + 0.41 * l, r[2] + 0.45 * l]))
        .collect();
    let crystal = crystal(cube(l), &shifted);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    match functional {
        None => {
            let state: UhfResult =
                uhf::run(&ctx, &cell, &gamma, &settings, Spin::fixed(1)).expect("UHF");
            assert!((state.moment - 1.0).abs() < 1e-9);
            state.energy_total
        }
        Some(f) => {
            let ks = KsSettings {
                grid: qemicore_dft::grid::GridSettings::medium(),
                ..KsSettings::default()
            };
            uks::run(&ctx, &cell, &gamma, f, &settings, &ks, Spin::fixed(1))
                .expect("UKS")
                .state
                .energy_total
        }
    }
}

/// Linear H3 in a growing cube against the molecular UHF.
///
/// H3 is long, so the next term of the expansion, `L⁻⁵` (the quadrupole
/// images and the `r⁴` term of the exchange kernel), is still a few
/// percent of the excess at 18 Bohr. Two cells give the two coefficients;
/// the `L⁻³` one is then held to the molecular-orbital prediction, which
/// enters nowhere in the fit, and what the law leaves must fall as `L⁻⁵`.
#[test]
fn a_radical_approaches_the_molecular_uhf_energy_by_the_derived_law() {
    let atoms = [
        (1, [0.0, 0.0, 0.0]),
        (1, [0.0, 0.0, 1.7]),
        (1, [0.0, 0.0, 3.4]),
    ];
    let (reference, spread, dipole_squared) = molecular_doublet(&atoms);
    let law = -(2.0 * PI / 3.0) * (spread + dipole_squared);
    println!(
        "H3 UHF: molecular {reference:.10}, Ω_α + Ω_β {spread:.6}, |μ|² {dipole_squared:.2e}, \
         coefficient {law:.6}"
    );
    let edges = [14.0_f64, 18.0];
    let excess: Vec<f64> = edges
        .iter()
        .map(|&l| boxed(&atoms, l, None) - reference)
        .collect();
    for (&l, &d) in edges.iter().zip(&excess) {
        println!(
            "L {l:4.1}  E − E_mol {d:+.6e}  × L³ {:+.6}  after the law {:+.3e}",
            d * l.powi(3),
            d - law / l.powi(3)
        );
    }
    // E − E_mol = a/L³ + b/L⁵ at both edges.
    let (p, q) = (edges[0], edges[1]);
    let a = (excess[1] * q.powi(5) - excess[0] * p.powi(5)) / (q * q - p * p);
    println!("two-cell L⁻³ coefficient {a:.6} against {law:.6}");
    assert!((a / law - 1.0).abs() < 5e-3, "{a} against {law}");
    let rest: Vec<f64> = edges
        .iter()
        .zip(&excess)
        .map(|(&l, &d)| d - law / l.powi(3))
        .collect();
    let ratio = rest[0] / rest[1];
    let expected = (q / p).powi(5);
    assert!(
        (ratio / expected - 1.0).abs() < 0.15,
        "{ratio} against {expected}"
    );
    assert!(rest[1].abs() < 5e-5);
}

/// The same radical with PBE against the molecular UKS on the same radial
/// and angular rules (the medium level, where `ks_molecular_limit.rs` finds
/// the two quadratures converged for H2). A pure functional has no `L⁻³`
/// term on a non-polar molecule; what is left is the quadrupole images
/// (`L⁻⁵`) and the residual-charge term of the fit that
/// `ks_molecular_limit.rs` measures, a few microhartree. Measured: `2.3e-5`
/// Hartree at 14 Bohr and `5.5e-6` at 18, against `5.8e-3` and `2.7e-3` for
/// the Hartree–Fock law above.
#[test]
fn a_radical_with_pbe_approaches_the_molecular_uks_energy() {
    let atoms = [
        (1, [0.0, 0.0, 0.0]),
        (1, [0.0, 0.0, 1.7]),
        (1, [0.0, 0.0, 3.4]),
    ];
    let ctx = Ctx::new();
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|&(z, r)| Atom {
                z,
                position: Point::bohr(r[0], r[1], r[2]),
            })
            .collect(),
        0,
        2,
    )
    .expect("doublet");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = qemicore_dft::contribution::XcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Pbe),
        qemicore_dft::grid::GridSettings::medium(),
    )
    .expect("molecular quadrature");
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: JKFIT },
        ..ScfSettings::default()
    };
    let reference =
        qemicore_scf::uhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), settings, Some(&xc))
            .expect("molecular UKS")
            .energy_total;
    let near = boxed(&atoms, 14.0, Some(&Pbe)) - reference;
    let far = boxed(&atoms, 18.0, Some(&Pbe)) - reference;
    println!("H3 PBE: molecular {reference:.10}; E − E_mol {near:+.2e} at 14, {far:+.2e} at 18");
    assert!(near.abs() < 3e-5 && far.abs() < 1e-5);
    // Faster than any inverse-volume law.
    assert!(
        near / far > 1.2 * (18.0_f64 / 14.0).powi(3),
        "{near:e} then {far:e}"
    );
}

/// A triplet H2 + He cell (ferromagnetic) on a two-point mesh against the
/// doubled cell at Γ, on one and four threads.
#[test]
fn a_ferromagnetic_mesh_equals_its_supercell_and_does_not_depend_on_threads() {
    let run = |n: [u32; 3], divisions: [u32; 3], unpaired: u32| {
        let ctx = Ctx::new();
        let (v, all) = replicate(SKEW, &h2_he(), n);
        let crystal = crystal(v, &all);
        let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
        let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
        uhf::run(&ctx, &cell, &kpoints, &loose(), Spin::fixed(unpaired)).expect("UHF")
    };
    let pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run([1, 1, 1], [2, 1, 1], 2))
    };
    let (one, four) = (pool(1), pool(4));
    assert_eq!(one.energy_total.to_bits(), four.energy_total.to_bits());
    assert_eq!(one.history.len(), four.history.len());
    for (a, b) in one.beta.fock.iter().zip(&four.beta.fock) {
        assert!(
            a.as_slice()
                .iter()
                .zip(b.as_slice())
                .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
        );
    }
    let supercell = run([2, 1, 1], [1, 1, 1], 4);
    let difference = one.energy_total - 0.5 * supercell.energy_total;
    println!(
        "triplet: mesh {:.12} supercell {:.12} {difference:.1e}; gaps {:.3} {:.3}; {} cycles",
        one.energy_total,
        0.5 * supercell.energy_total,
        one.alpha.gap,
        one.beta.gap,
        one.history.len()
    );
    assert!(one.history.len() > 2);
    assert!((one.moment - 2.0).abs() < 1e-10);
    assert!(difference.abs() < 1e-11, "{difference:e}");
    // The triplet lies above the singlet, which the closed-shell test computes.
    assert!(one.energy_total > rhf_singlet());
}

fn rhf_singlet() -> f64 {
    energy_per_cell(SKEW, &h2_he(), [1, 1, 1], [2, 1, 1], "6-31G", &loose()).energy_total
}

/// With the moment held or free, a small width gives the fixed-occupation
/// state of an insulator: isolated hydrogen atoms, fully polarised.
#[test]
fn smeared_unrestricted_states_reach_their_zero_width_limit() {
    let ctx = Ctx::new();
    let crystal = crystal(cube(6.0), &[(1, [0.3, 0.2, 0.1])]);
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let fixed = uhf::run(&ctx, &cell, &gamma, &loose(), Spin::fixed(1)).expect("fixed");
    let smeared = Settings {
        occupations: Occupations::FermiDirac { width: 0.005 },
        ..loose()
    };
    let free = uhf::run(&ctx, &cell, &gamma, &smeared, Spin::free(1)).expect("free moment");
    let report = free.smearing.as_ref().expect("smeared");
    println!(
        "H atoms: fixed {:.12} free {:.12} moment {:.10} S {:.2e}",
        fixed.energy_total, free.energy_total, free.moment, report.entropy
    );
    assert!((free.energy_total - fixed.energy_total).abs() < 1e-10);
    assert!((free.moment - 1.0).abs() < 1e-10);
    assert!(report.entropy < 1e-12);
    // Held at one, the empty channel has no Fermi level and is refused.
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &smeared, Spin::fixed(1)));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("leaves the beta channel empty"),
        "{message}"
    );
}

#[test]
fn malformed_spin_states_budgets_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &loose(), Spin::fixed(1)));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(
        message.contains("1 unpaired electrons are not possible with 4"),
        "{message}"
    );
    let (kind, _) = code(uhf::run(&ctx, &cell, &gamma, &loose(), Spin::fixed(6)));
    assert_eq!(kind, "INVALID_INPUT");
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &loose(), Spin::free(0)));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(
        message.contains("a free moment needs smearing"),
        "{message}"
    );
    // Four alpha electrons in three functions.
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &loose(), Spin::fixed(4)));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(
        message.contains("fewer independent Bloch functions"),
        "{message}"
    );
    // A spin state is refused before the quadrature or any integral.
    let (kind, _) = code(uks::run(
        &ctx,
        &cell,
        &gamma,
        &Pbe,
        &loose(),
        &coarse(),
        Spin::fixed(3),
    ));
    assert_eq!(kind, "INVALID_INPUT");
    // Smearing over a full alpha channel: three electrons in three bands.
    let smeared = Settings {
        occupations: Occupations::Gaussian { width: 0.01 },
        ..loose()
    };
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &smeared, Spin::fixed(2)));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(
        message.contains("needs at least one empty state"),
        "{message}"
    );

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let (kind, _) = code(uhf::run(
        &cancelled,
        &cell,
        &gamma,
        &loose(),
        Spin::fixed(0),
    ));
    assert_eq!(kind, "CANCELLED");
    let dense = KPoints::new(&ctx, &cell, mesh([3, 3, 3])).expect("mesh");
    let formal =
        qemicore_gbloch::fitting::formal_bytes(dense.len(), cell.auxiliary().n_functions(), 3)
            .expect("bytes");
    let small = Ctx::new().with_memory_limit(formal);
    let (kind, _) = code(uhf::run(&small, &cell, &dense, &loose(), Spin::fixed(2)));
    assert_eq!(kind, "MEM_EXCEEDED");
    let short = Settings {
        max_iterations: 2,
        ..loose()
    };
    let state = uhf::attempt(&ctx, &cell, &gamma, &short, Spin::fixed(2)).expect("state");
    assert!(!state.converged);
    assert_eq!(state.history.len(), 2);
    let (kind, message) = code(uhf::run(&ctx, &cell, &gamma, &short, Spin::fixed(2)));
    assert_eq!(kind, "SCF_NO_CONV");
    assert!(message.contains("2 iterations"), "{message}");
}
