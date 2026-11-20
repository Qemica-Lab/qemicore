//! A broken-symmetry start for the unrestricted cycles, and the spin
//! contamination of the state it reaches.
//!
//! The system is a stretched, slightly dimerised hydrogen chain in STO-3G,
//! bonds of 3.4 and 3.6 Bohr, two atoms per cell, chains 14 Bohr apart. The
//! references:
//!
//! - the restricted state of the same chain, which the core start of the
//!   unrestricted cycle returns and which the antiferromagnet lies far below;
//! - Bloch's theorem: the two-atom cell on a two-point mesh along the chain
//!   is the four-atom cell at Γ, so the energy per cell, the site moments and
//!   `⟨S²⟩` of the Born–von Kármán crystal must agree. The two calculations
//!   share nothing but the code: one has complex phases over two k-points,
//!   the other a real problem at one;
//! - the molecular code: finite chains H8 and H10 of the same geometry in
//!   `qemicore_scf`'s UHF, which reaches its broken-symmetry state by
//!   following the instability of the restricted one. The differences
//!   `E(H10) − E(H8)` and `⟨S²⟩(H10) − ⟨S²⟩(H8)`, the latter from the
//!   molecular closed form, are the energy and the contamination per cell of
//!   the infinite chain once the ends have converged (measured: the
//!   differences to H12 change by `5e-8` Hartree and `1e-6`). The periodic
//!   chain on a finite mesh carries the finite-size error of exact exchange,
//!   which falls with the mesh and is reported, not removed.

mod common;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{self, Spin, UhfResult};
use qemicore_gbloch::{Cell, KPoints, Occupations, Settings, rhf, uks};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::stability::{Classes, StabilityMode, StabilitySettings};

const BOND: f64 = 3.4;
const PERIOD: f64 = 7.0;

fn settings() -> Settings {
    Settings {
        eta: 0.1,
        convergence: 1e-9,
        ..Settings::default()
    }
}

/// `n` cells of the chain, its vectors and atoms.
fn chain(n: u32) -> ([[f64; 3]; 3], Vec<(u32, [f64; 3])>) {
    let t = 2.0 * PERIOD;
    let vectors = [[t, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, PERIOD]];
    replicate(
        vectors,
        &[(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, BOND])],
        [1, 1, n],
    )
}

/// Alternating moments `+1, −1, …`.
fn alternating(atoms: usize) -> Vec<f64> {
    (0..atoms)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect()
}

/// The antiferromagnet of `n` cells on `1 × 1 × m` points, and the
/// restricted state of the same cells.
fn periodic(n: u32, m: u32) -> (UhfResult, f64) {
    let ctx = Ctx::new();
    let (vectors, atoms) = chain(n);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, m])).expect("mesh");
    let restricted = rhf::run(&ctx, &cell, &kpoints, &settings()).expect("RHF");
    let moments = alternating(atoms.len());
    let state = uhf::run_from(&ctx, &cell, &kpoints, &settings(), Spin::fixed(0), &moments)
        .expect("broken-symmetry UHF");
    (state, restricted.energy_total)
}

#[test]
fn an_antiferromagnetic_chain_lies_below_the_restricted_state_and_equals_its_supercell() {
    let ctx = Ctx::new();
    let (mesh_state, restricted) = periodic(1, 2);
    let (super_state, _) = periodic(2, 1);
    let per_cell = 0.5 * super_state.energy_total;
    println!(
        "AFM: mesh {:.12} supercell {per_cell:.12} restricted {restricted:.12}; sites {:?} / {:?}; \
         δ {:?} / {:?}; <S²> {:?} / {:?}; gaps {:.3} {:.3}",
        mesh_state.energy_total,
        mesh_state.site_moments,
        super_state.site_moments,
        mesh_state.spin_contamination,
        super_state.spin_contamination,
        mesh_state.s_squared,
        super_state.s_squared,
        mesh_state.alpha.gap,
        mesh_state.beta.gap
    );
    assert!(mesh_state.energy_total < restricted - 0.1);
    assert!(mesh_state.moment.abs() < 1e-10);
    assert!((mesh_state.energy_total - per_cell).abs() < 1e-10);
    for (i, m) in super_state.site_moments.iter().enumerate() {
        assert!(
            (m - mesh_state.site_moments[i % 2]).abs() < 1e-8,
            "site {i}"
        );
    }
    assert!(mesh_state.site_moments[0] > 0.9 && mesh_state.site_moments[1] < -0.9);
    let (s2_mesh, s2_super) = (
        mesh_state.s_squared.expect("fixed"),
        super_state.s_squared.expect("fixed"),
    );
    assert!((s2_mesh - s2_super).abs() < 1e-8);
    // At zero moment ⟨S²⟩ of the crystal is N_k δ.
    assert!((s2_mesh - 2.0 * mesh_state.spin_contamination.expect("fixed")).abs() < 1e-12);

    // The core start keeps the channels equal and returns the restricted
    // state; zero site moments are the core start, bit for bit.
    let (vectors, atoms) = chain(1);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 2])).expect("mesh");
    let core = uhf::run(&ctx, &cell, &kpoints, &settings(), Spin::fixed(0)).expect("core start");
    assert!((core.energy_total - restricted).abs() < 1e-10);
    assert!(core.spin_contamination.expect("fixed").abs() < 1e-12);
    let zero = uhf::run_from(
        &ctx,
        &cell,
        &kpoints,
        &settings(),
        Spin::fixed(0),
        &[0.0, 0.0],
    )
    .expect("zero moments");
    assert_eq!(zero.energy_total.to_bits(), core.energy_total.to_bits());
    assert_eq!(zero.history.len(), core.history.len());
}

/// `(E, ⟨S²⟩, site moment of atom 2 n − 1)` of the molecular chain of `n`
/// cells, broken-symmetry by stability following, with the alternating
/// pattern checked.
fn molecular(n: u32) -> (f64, f64, f64) {
    let ctx = Ctx::new();
    let mut atoms = Vec::new();
    for i in 0..n {
        for z in [0.0, BOND] {
            atoms.push(Atom {
                z: 1,
                position: Point::bohr(0.0, 0.0, f64::from(i) * PERIOD + z),
            });
        }
    }
    let mol = Molecule::new(atoms, 0, 1).expect("chain");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::Dense,
        stability: StabilitySettings {
            mode: StabilityMode::Follow,
            classes: Classes::real_only(),
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    let scf = qemicore_scf::uhf::run(&ctx, &mol, &basis, &engine, settings).expect("UHF");
    // Mulliken spin populations: one s function per atom in STO-3G.
    let s = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let nb = basis.n_functions();
    let spins: Vec<f64> = (0..nb)
        .map(|mu| {
            (0..nb)
                .map(|nu| {
                    (scf.alpha.density.get(mu, nu) - scf.beta.density.get(mu, nu)) * s.get(nu, mu)
                })
                .sum()
        })
        .collect();
    // The antiferromagnet, not a state with a domain wall (which the
    // follow reaches for H6).
    for pair in spins.windows(2) {
        assert!(pair[0] * pair[1] < -0.5, "{spins:?}");
    }
    (scf.energy_total, scf.s_squared, spins[nb / 2 - 1].abs())
}

#[test]
fn the_antiferromagnet_follows_the_molecular_finite_chain() {
    let (h8, h10) = (molecular(4), molecular(5));
    let (energy, contamination, site) = (h10.0 - h8.0, h10.1 - h8.1, h10.2);
    let (coarse, _) = periodic(1, 2);
    let (fine, _) = periodic(1, 4);
    println!("molecular per cell: E {energy:.8}, δ {contamination:.6}, interior moment {site:.4}");
    for (m, state) in [(2, &coarse), (4, &fine)] {
        println!(
            "mesh {m}: E {:.8} ({:+.2e}), δ {:.6} ({:+.2e}), moment {:.4}",
            state.energy_total,
            state.energy_total - energy,
            state.spin_contamination.expect("fixed"),
            state.spin_contamination.expect("fixed") - contamination,
            state.site_moments[0]
        );
    }
    let delta = fine.spin_contamination.expect("fixed");
    // Measured on four points: 2.8e-3 in δ, 1.5e-3 in the moment.
    assert!((delta - contamination).abs() < 5e-3);
    assert!((fine.site_moments[0] - site).abs() < 5e-3);
    // The energy carries the finite-mesh error of exact exchange: 2.9e-3 on
    // two points, 1.3e-3 on four.
    let (far, near) = (
        (coarse.energy_total - energy).abs(),
        (fine.energy_total - energy).abs(),
    );
    assert!(near < 2e-3 && near < far, "{far:e} then {near:e}");
}

/// PBE: the same start reaches an antiferromagnetic Kohn–Sham state below
/// the restricted one.
#[test]
fn an_antiferromagnetic_kohn_sham_chain_lies_below_the_restricted_state() {
    let ctx = Ctx::new();
    let (vectors, atoms) = chain(1);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 2])).expect("mesh");
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        ..KsSettings::default()
    };
    let restricted = rks::run(&ctx, &cell, &kpoints, &Pbe, &settings(), &ks).expect("RKS");
    let state = uks::run_from(
        &ctx,
        &cell,
        &kpoints,
        &Pbe,
        &settings(),
        &ks,
        Spin::fixed(0),
        &[1.0, -1.0],
    )
    .expect("UKS");
    println!(
        "PBE: restricted {:.10} broken {:.10} sites {:?}",
        restricted.state.energy_total, state.state.energy_total, state.state.site_moments
    );
    assert!(state.state.energy_total < restricted.state.energy_total - 1e-3);
    assert!(state.state.site_moments[0] > 0.3 && state.state.site_moments[1] < -0.3);
    assert!(state.state.moment.abs() < 1e-10);
}

#[test]
fn spin_contamination_closed_forms_and_refusals() {
    let ctx = Ctx::new();
    // A fully polarised hydrogen atom: no beta electron, so δ = 0 and
    // ⟨S²⟩ = S_z(S_z + 1) = 3/4 at Γ; on a two-point mesh, S_z = 1.
    let atom = crystal(cube(6.0), &[(1, [0.3, 0.2, 0.1])]);
    let cell = Cell::open(&ctx, &atom, 0, "STO-3G", JKFIT).expect("cell");
    for (m, s2) in [(1, 0.75), (2, 2.0)] {
        let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, m])).expect("mesh");
        let state = uhf::run(&ctx, &cell, &kpoints, &settings(), Spin::fixed(1)).expect("UHF");
        assert!(state.spin_contamination.expect("fixed").abs() < 1e-12);
        assert!((state.s_squared.expect("fixed") - s2).abs() < 1e-12);
        assert!((state.site_moments[0] - 1.0).abs() < 1e-10);
        // With smearing the state is not one determinant: nothing reported.
        let smeared = Settings {
            occupations: Occupations::FermiDirac { width: 0.005 },
            ..settings()
        };
        let free = uhf::run(&ctx, &cell, &kpoints, &smeared, Spin::free(1)).expect("smeared");
        assert!(free.spin_contamination.is_none() && free.s_squared.is_none());
    }

    let (vectors, atoms) = chain(1);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let refuse = |moments: &[f64], unpaired: u32, needle: &str| {
        let error = uhf::run_from(
            &ctx,
            &cell,
            &gamma,
            &settings(),
            Spin::fixed(unpaired),
            moments,
        )
        .expect_err("a refusal");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains(needle), "{error}");
        let error = uks::run_from(
            &ctx,
            &cell,
            &gamma,
            &Pbe,
            &settings(),
            &KsSettings::default(),
            Spin::fixed(unpaired),
            moments,
        )
        .expect_err("a refusal");
        assert_eq!(error.code(), "INVALID_INPUT");
    };
    refuse(&[1.0], 0, "1 moments for 2 atoms");
    refuse(&[1.0, f64::NAN], 0, "not finite");
    refuse(&[1.5, -1.5], 0, "exceeds its nuclear charge");
    refuse(&[1.0, 0.0], 0, "sum to 1");
    refuse(&[1.0, -1.0], 2, "not to the 2 unpaired");
}
