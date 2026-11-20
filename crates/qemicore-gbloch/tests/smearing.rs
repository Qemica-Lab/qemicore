//! Fractional occupations: Fermi–Dirac and Gaussian smearing in the
//! restricted cycles.
//!
//! Three references, none of them the code under test:
//!
//! - the zero-width limit: on an insulator whose gap is many widths the
//!   smeared state is the fixed-occupation state, to the exponentially small
//!   occupation of the empty bands;
//! - Bloch's theorem: a hydrogen chain in 6-31G, one atom and one electron
//!   per cell, is a metal, and on a four-point mesh along the chain the
//!   lowest band's levels at `±π/2` are degenerate at the Fermi level and
//!   half filled. The four-atom supercell at Γ holds the same levels and
//!   must give the same free energy, Fermi level and entropy per cell. The
//!   supercell has a real problem and one Fermi level over the bands of one
//!   point; the mesh has complex phases and a Fermi level over four points;
//! - the envelope theorem: the cycle minimises `F = E − σS`, so at
//!   self-consistency `dF/dσ = −S`. Central differences of converged free
//!   energies, extrapolated, test that the Fock matrix, the occupations and
//!   the entropy belong to one functional; it fails if any of them is off,
//!   and the internal energy's slope, `σ dS/dσ`, is far from `−S` in the
//!   cases chosen.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::lda::Svwn;
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::{Cell, KPoints, Occupations, Settings, fitting, mp2, overlap, rhf};

fn loose(occupations: Occupations) -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        occupations,
        ..Settings::default()
    }
}

/// A hydrogen chain along `c`, spacing `d`, chains 5 Bohr apart.
fn chain(d: f64) -> ([[f64; 3]; 3], Vec<(u32, [f64; 3])>) {
    (
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, d]],
        vec![(1, [0.2, 0.3, 0.1])],
    )
}

/// The chain of `n` cells sampled on `1 × 1 × m` points, per primitive cell.
fn chain_state(n: u32, m: u32, settings: &Settings) -> rhf::RhfResult {
    let ctx = Ctx::new();
    let (vectors, atoms) = chain(1.8);
    let (v, all) = replicate(vectors, &atoms, [1, 1, n]);
    let crystal = crystal(v, &all);
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, m])).expect("mesh");
    let mut state = rhf::run(&ctx, &cell, &kpoints, settings).expect("smeared RHF");
    let per = f64::from(n);
    state.energy_total /= per;
    let smeared = state.smearing.as_mut().expect("smeared");
    smeared.energy_free /= per;
    smeared.entropy /= per;
    state
}

#[test]
fn an_insulator_at_a_small_width_is_its_fixed_occupation_state() {
    let fixed = energy_per_cell(
        SKEW,
        &h2_he(),
        [1, 1, 1],
        [2, 1, 1],
        "STO-3G",
        &loose(Occupations::Fixed),
    );
    println!("fixed {:.12} gap {:.4}", fixed.energy_total, fixed.gap);
    assert!(fixed.smearing.is_none());
    for scheme in [
        Occupations::FermiDirac { width: 0.01 },
        Occupations::Gaussian { width: 0.05 },
    ] {
        let smeared = energy_per_cell(
            SKEW,
            &h2_he(),
            [1, 1, 1],
            [2, 1, 1],
            "STO-3G",
            &loose(scheme),
        );
        let report = smeared.smearing.as_ref().expect("smeared");
        let difference = smeared.energy_total - fixed.energy_total;
        println!(
            "{}: E {:.12} F {:.12} S {:.3e} difference {difference:.2e} mu {:.4}",
            scheme.name(),
            smeared.energy_total,
            report.energy_free,
            report.entropy,
            report.fermi_levels[0]
        );
        assert!(
            difference.abs() < 1e-10,
            "{}: {difference:e}",
            scheme.name()
        );
        assert!(report.entropy.abs() < 1e-12);
        assert!((report.energy_free - smeared.energy_total).abs() < 1e-12);
        // The level sits in the gap.
        let homo = fixed
            .orbital_energies
            .iter()
            .map(|e| e[fixed.occupied - 1])
            .fold(f64::MIN, f64::max);
        let lumo = fixed
            .orbital_energies
            .iter()
            .map(|e| e[fixed.occupied])
            .fold(f64::MAX, f64::min);
        assert!(report.fermi_levels[0] > homo && report.fermi_levels[0] < lumo);
        assert!((smeared.gap - fixed.gap).abs() < 1e-8);
    }
}

#[test]
fn a_metallic_chain_on_a_mesh_equals_its_supercell_at_gamma() {
    for scheme in [
        Occupations::FermiDirac { width: 0.05 },
        Occupations::Gaussian { width: 0.08 },
    ] {
        let settings = loose(scheme);
        let folded = chain_state(1, 4, &settings);
        let unfolded = chain_state(4, 1, &settings);
        let (a, b) = (
            folded.smearing.as_ref().expect("smeared"),
            unfolded.smearing.as_ref().expect("smeared"),
        );
        println!(
            "{}: mesh F {:.12} S {:.6} mu {:.8}; supercell F {:.12} S {:.6} mu {:.8}; {} cycles",
            scheme.name(),
            a.energy_free,
            a.entropy,
            a.fermi_levels[0],
            b.energy_free,
            b.entropy,
            b.fermi_levels[0],
            folded.history.len()
        );
        // Half of the states at the Fermi level are filled: a metal. Two
        // half-filled states per k-pair carry 2 s(0) per four points, so the
        // entropy per cell is at least `s(0)`: ln 2 or 1/(2√π).
        assert!(a.entropy > 0.28, "{}", a.entropy);
        assert!(folded.history.len() > 2);
        assert!((a.energy_free - b.energy_free).abs() < 1e-11);
        assert!((folded.energy_total - unfolded.energy_total).abs() < 1e-11);
        assert!((a.entropy - b.entropy).abs() < 1e-11);
        assert!((a.fermi_levels[0] - b.fermi_levels[0]).abs() < 1e-9);
        assert!((folded.electrons - 1.0).abs() < 1e-10);
    }
}

/// `dF/dσ` by central differences at steps `h` and `2h`, extrapolated:
/// `(4 D(h) − D(2h))/3`, whose error is fourth order in `h`. Returns it with
/// the internal-energy slope `dE/dσ` at step `h`, which is `σ dS/dσ` and so
/// differs from `−S`: what a cycle that minimised `E` would give.
fn slopes(free_and_energy: &dyn Fn(f64) -> (f64, f64), width: f64, h: f64) -> (f64, f64) {
    let (up, down) = (free_and_energy(width + h), free_and_energy(width - h));
    let (up2, down2) = (
        free_and_energy(width + 2.0 * h),
        free_and_energy(width - 2.0 * h),
    );
    let near = (up.0 - down.0) / (2.0 * h);
    let far = (up2.0 - down2.0) / (4.0 * h);
    ((4.0 * near - far) / 3.0, (up.1 - down.1) / (2.0 * h))
}

/// Hartree–Fock on the chain sampled at two points, where the level above
/// the Fermi level is a few widths away and its occupation moves with the
/// width.
#[test]
fn the_free_energy_falls_with_the_width_at_the_rate_of_the_entropy() {
    let (width, h) = (0.1, 2e-3);
    let at = |w: f64| {
        let state = chain_state(1, 2, &loose(Occupations::FermiDirac { width: w }));
        let smeared = state.smearing.as_ref().expect("smeared");
        (smeared.energy_free, state.energy_total, smeared.entropy)
    };
    let entropy = at(width).2;
    let (slope, internal) = slopes(
        &|w| {
            let (f, e, _) = at(w);
            (f, e)
        },
        width,
        h,
    );
    println!(
        "HF dF/dσ {slope:.10} −S {:.10}; dE/dσ {internal:.6}",
        -entropy
    );
    assert!(
        internal.abs() > 5.0 * entropy,
        "the occupations do not move with the width"
    );
    assert!(
        (slope + entropy).abs() < 1e-5 * entropy,
        "{slope} against {}",
        -entropy
    );
}

/// The same for LDA, whose matrices come from the cell quadrature of the
/// fractionally occupied density.
#[test]
fn smeared_kohn_sham_minimises_its_free_energy() {
    let ctx = Ctx::new();
    let (vectors, atoms) = chain(1.8);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 2])).expect("mesh");
    let ks = KsSettings {
        grid: qemicore_gbloch::grid::GridSettings {
            radial: 30,
            angular_degree: 17,
            prune: true,
        },
        ..KsSettings::default()
    };
    let prepared = rks::prepare(
        &ctx,
        &cell,
        &kpoints,
        &Svwn,
        &loose(Occupations::Fixed),
        &ks,
    )
    .expect("prepare");
    let at = |w: f64| {
        let settings = loose(Occupations::FermiDirac { width: w });
        rks::solve(&ctx, &cell, &kpoints, &Svwn, &prepared, &settings).expect("smeared LDA")
    };
    let width = 0.1;
    let centre = at(width);
    let entropy = centre.state.smearing.as_ref().expect("smeared").entropy;
    let (slope, internal) = slopes(
        &|w| {
            let state = at(w).state;
            (
                state.smearing.expect("smeared").energy_free,
                state.energy_total,
            )
        },
        width,
        2e-3,
    );
    println!(
        "LDA dF/dσ {slope:.10} −S {:.10}; dE/dσ {internal:.6}",
        -entropy
    );
    assert!(
        internal.abs() > 2.0 * entropy,
        "the occupations do not move with the width"
    );
    assert!(
        (slope + entropy).abs() < 1e-5 * entropy,
        "{slope} against {}",
        -entropy
    );
    assert!(
        centre
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("smearing: the state is that of Fermi-Dirac"))
    );
}

#[test]
fn what_smearing_does_not_cover_is_refused() {
    let ctx = Ctx::new();
    let code = |e: qemicore_common::QError| (e.code().to_string(), e.to_string());
    // An odd cell with fixed occupations.
    let (vectors, atoms) = chain(1.8);
    let crystal = crystal(vectors, &atoms);
    let (kind, message) = code(Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect_err("odd"));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("Cell::open"), "{message}");
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("open cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let (kind, message) =
        code(rhf::run(&ctx, &cell, &gamma, &loose(Occupations::Fixed)).expect_err("odd"));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("1 electrons per cell with fixed restricted occupations"),
        "{message}"
    );
    // Widths out of range.
    for width in [0.0, -0.01, f64::NAN, 2.0] {
        let (kind, _) = code(
            rhf::run(
                &ctx,
                &cell,
                &gamma,
                &loose(Occupations::FermiDirac { width }),
            )
            .expect_err("width"),
        );
        assert_eq!(kind, "INVALID_INPUT");
    }
    // A smeared closed-shell reference.
    let pair = common::crystal(SKEW, &[(1, [0.0; 3]), (1, [0.0, 0.0, 1.4])]);
    let cell2 = Cell::open(&ctx, &pair, 0, "STO-3G", JKFIT).expect("H2 cell");
    let gamma2 = KPoints::gamma(&ctx, &cell2).expect("gamma");
    let one = overlap::run(&ctx, &cell2, &gamma2, &loose(Occupations::Fixed)).expect("overlap");
    let fitted =
        fitting::run(&ctx, &cell2, &gamma2, &one, &loose(Occupations::Fixed)).expect("fit");
    let state = rhf::solve(
        &ctx,
        &cell2,
        &gamma2,
        &one,
        &fitted,
        &loose(Occupations::FermiDirac { width: 0.01 }),
    )
    .expect("smeared H2");
    // MP2 needs integer occupations.
    let (kind, message) = code(mp2::run(&ctx, &gamma2, &fitted, &state).expect_err("mp2"));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("Fermi-Dirac occupations"), "{message}");
}
