//! Hybrid functionals in the plane-wave engine against what does not come
//! from them: the full exchange operator that ACE compresses, the
//! Gaussian-basis PBE0 of the molecular code's reference (PySCF, a one-time
//! fixture), the semilocal functional the hybrid modifies, and the
//! thread-count determinism contract.
//!
//! Cutoffs and boxes are far below converged so the suite stays fast in
//! debug; each test says what that costs it.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and keep one scenario per function"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::{
    Density, Functional, RangeSeparation, Value,
    pbe::{Pbe, Pbe0},
    wb97m_v::Wb97mV,
};
use qemicore_pbc::{Crystal, kpoints::Centering};
use qemicore_pw::{
    exchange::{self, Application, Kernel},
    hubbard,
    occupations::Occupations,
    scf::{self, Ground, Settings, Symmetry},
};

/// H2 at 1.4 Bohr along z in the middle of a cube of edge `l`.
fn h2(ctx: &Ctx, l: f64) -> Crystal {
    let h = 0.7 / l;
    common::crystal(
        ctx,
        common::cubic(l),
        &[(1, [0.5, 0.5, 0.5 - h]), (1, [0.5, 0.5, 0.5 + h])],
    )
}

fn loose(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.allow_functional_mismatch = true;
    settings.extra_bands = 1;
    settings
}

/// A number of the PySCF fixture: `field` inside the block of `xc`.
fn fixture(xc: &str, field: &str) -> f64 {
    let text = include_str!("fixtures/hybrid/h2_pbe0.json");
    let block = &text[text.find(&format!("\"{xc}\": {{")).unwrap()..];
    let block = &block[..block.find('}').unwrap()];
    let value = &block[block.find(&format!("\"{field}\":")).unwrap() + field.len() + 3..];
    let end = value.find([',', '\n']).unwrap_or(value.len());
    value[..end].trim().parse().unwrap()
}

fn gap(ground: &Ground, occupied: usize) -> f64 {
    let top = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues[0][occupied - 1])
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues[0][occupied])
        .fold(f64::INFINITY, f64::min);
    bottom - top
}

/// The energy terms add up, the direct and Harris–Foulkes expressions agree,
/// and the outer cycle's inner-minus-hybrid error falls every cycle.
fn check_consistent(ground: &Ground) {
    let e = ground.energies;
    let sum = e.kinetic + e.local + e.nonlocal + e.hartree + e.xc + e.ewald + e.exact_exchange;
    assert!((sum - e.total).abs() < 1e-11, "{sum} {}", e.total);
    assert!((e.total - e.harris_foulkes).abs() < 1e-7);
    let report = ground.exchange.as_ref().unwrap();
    assert!(ground.converged && report.cycles.len() >= 3);
    assert!(report.cycles[0].error.is_infinite());
    for pair in report.cycles[1..].windows(2) {
        assert!(pair[1].error.abs() < pair[0].error.abs());
    }
    let last = report.cycles.last().unwrap();
    assert_eq!(last.energy, e.total);
    assert_eq!(last.exchange_energy, e.exact_exchange);
    assert!(e.exact_exchange < 0.0);
}

/// ACE and the full operator in every Hamiltonian application reach the
/// same self-consistent hybrid state: ACE is exact on the bands it is built
/// from, so the fixed points coincide. Silicon at Γ only (four occupied and
/// two empty bands, a 12³ grid at 2.2 Ha) keeps the full operator
/// affordable. PBE0 opens the Γ gap of PBE, as exact exchange does.
#[test]
fn silicon_ace_and_the_full_operator_reach_the_same_hybrid_state() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = loose(2.2, [1, 1, 1]);
    settings.extra_bands = 2;
    settings.exchange.tolerance = 1e-5;
    let pbe = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    let ace = scf::run(&ctx, &silicon, &Pbe0, &settings).unwrap();
    let mut full_settings = settings;
    full_settings.exchange.application = Application::Full;
    let full = scf::run(&ctx, &silicon, &Pbe0, &full_settings).unwrap();
    check_consistent(&ace);
    check_consistent(&full);
    let (a, f) = (ace.energies, full.energies);
    println!(
        "Si at Γ, 2.2 Ha: PBE {:.9}, PBE0 ACE {:.9} (E_x {:.9}), full {:.9} (E_x {:.9}); outer cycles {} and {}, density cycles {} and {}",
        pbe.energies.total,
        a.total,
        a.exact_exchange,
        f.total,
        f.exact_exchange,
        ace.exchange.as_ref().unwrap().cycles.len(),
        full.exchange.as_ref().unwrap().cycles.len(),
        ace.history.len(),
        full.history.len()
    );
    assert!((a.total - f.total).abs() < 1e-7);
    assert!((a.exact_exchange - f.exact_exchange).abs() < 1e-5);
    for (x, y) in ace.kpoints[0].eigenvalues[0]
        .iter()
        .zip(&full.kpoints[0].eigenvalues[0])
    {
        assert!((x - y).abs() < 1e-5, "{x} {y}");
    }
    let report = ace.exchange.as_ref().unwrap();
    assert_eq!(report.application, Application::Ace);
    assert_eq!(report.fraction, 0.25);
    assert!(matches!(report.kernel, Kernel::Truncated { .. }));
    let (gap_pbe, gap_pbe0) = (gap(&pbe, 4), gap(&ace, 4));
    println!("Γ gap: PBE {gap_pbe:.5} Ha, PBE0 {gap_pbe0:.5} Ha");
    assert!(gap_pbe0 > gap_pbe + 0.05);
    assert!(ace.omitted.iter().any(|o| o.contains("valence and core")));
}

/// H2 in a box against Gaussian-basis PBE0 (PySCF 2.13, cc-pVQZ, the
/// fixture in `tests/fixtures/hybrid`). An 8 Bohr box at 4 Ha is far from
/// converged and the plane waves see the pseudised hydrogen, so only what
/// survives that is compared: the shift of the occupied level from PBE to
/// PBE0 (−59.8 mHa in the Gaussian basis; 59.1 measured here) to 5 mHa, and
/// the Hartree–Fock exchange energy of the PBE0 orbitals (−0.6585 Hartree)
/// to 10 % (−0.610 measured here: the cutoff, not the box, is most of it).
/// Its trend is the Gaussian one: the PBE0 orbitals are more compact and
/// their exchange energy is lower than that of the PBE orbitals.
#[test]
fn h2_pbe0_against_the_gaussian_basis_reference() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx, 8.0);
    let settings = loose(4.0, [1, 1, 1]);
    let pbe = scf::run(&ctx, &molecule, &Pbe, &settings).unwrap();
    let pbe0 = scf::run(&ctx, &molecule, &Pbe0, &settings).unwrap();
    check_consistent(&pbe0);
    let reference = |xc: &str, field: &str| fixture(xc, field);
    let shift = pbe0.kpoints[0].eigenvalues[0][0] - pbe.kpoints[0].eigenvalues[0][0];
    let reference_shift = reference("PBE0", "homo") - reference("PBE", "homo");
    let exchange_pbe0 = pbe0.energies.exact_exchange / 0.25;
    let exchange_pbe = exchange::run(&ctx, &pbe).unwrap();
    println!(
        "H2, 8 Bohr, 4 Ha: level shift {shift:.5} (Gaussian {reference_shift:.5}); HF exchange of PBE0 orbitals {exchange_pbe0:.5} (Gaussian {:.5}), of PBE orbitals {exchange_pbe:.5} (Gaussian {:.5})",
        reference("PBE0", "exact_exchange_full_fraction"),
        reference("PBE", "exact_exchange_full_fraction"),
    );
    assert!((shift - reference_shift).abs() < 5e-3);
    let gaussian = reference("PBE0", "exact_exchange_full_fraction");
    assert!(((exchange_pbe0 - gaussian) / gaussian).abs() < 0.1);
    assert!(exchange_pbe0 < exchange_pbe);
    assert!(
        reference("PBE0", "exact_exchange_full_fraction")
            < reference("PBE", "exact_exchange_full_fraction")
    );
    // The same quantity two ways: the one-shot evaluation on the hybrid's
    // own orbitals is its exact-exchange energy over the fraction.
    let again = exchange::run(&ctx, &pbe0).unwrap();
    assert!(
        (again - exchange_pbe0).abs() < 1e-6,
        "{again} {exchange_pbe0}"
    );
}

/// The Spencer–Alavi kernel's convergence with the supercell on a real
/// system: the Hartree–Fock exchange energy of the PBE orbitals of H2 in
/// cubes of 8, 10 and 12 Bohr at 3 Ha moves by 10.4 and then 1.7 mHa
/// (measured). In smaller cubes the radius `0.62 L` both cuts the exchange
/// hole and lets it meet its images, and the convergence is not monotonic
/// (6 Bohr is 10 mHa above 8). The kernel with its `K = 0` term dropped
/// would be off by half the Madelung energy instead (see the unit tests of
/// the kernel).
#[test]
fn the_exchange_energy_of_h2_converges_with_the_box() {
    let ctx = Ctx::new();
    let settings = loose(3.0, [1, 1, 1]);
    let energies: Vec<f64> = [8.0, 10.0, 12.0]
        .iter()
        .map(|&l| {
            let ground = scf::run(&ctx, &h2(&ctx, l), &Pbe, &settings).unwrap();
            exchange::run(&ctx, &ground).unwrap()
        })
        .collect();
    println!("HF exchange of PBE H2 at 3 Ha in 8, 10, 12 Bohr: {energies:?}");
    let first = (energies[1] - energies[0]).abs();
    let second = (energies[2] - energies[1]).abs();
    assert!(second < 0.25 * first, "{first} {second}");
    assert!(energies.iter().all(|e| *e < -0.5 && *e > -0.8));
}

/// Silicon on the Γ-centred 2×2×2 mesh (eight points, every one its own
/// time-reversal partner) at 2.2 Ha: the hybrid converges, the minimum gap
/// over the mesh opens, and the outer cycle's error falls every cycle.
/// Seventy seconds in debug, most of it in the eight operator builds.
#[test]
#[ignore = "about 70 s in a debug build; run with --ignored"]
fn silicon_on_a_mesh_opens_its_gap_with_pbe0() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = loose(2.2, [2, 2, 2]);
    settings.extra_bands = 2;
    let pbe = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    let pbe0 = scf::run(&ctx, &silicon, &Pbe0, &settings).unwrap();
    check_consistent(&pbe0);
    let (gap_pbe, gap_pbe0) = (gap(&pbe, 4), gap(&pbe0, 4));
    println!(
        "Si 2x2x2, 2.2 Ha: gap PBE {gap_pbe:.5}, PBE0 {gap_pbe0:.5} Ha; E_x {:.8}; {:?}",
        pbe0.energies.exact_exchange,
        pbe0.exchange.as_ref().unwrap().cycles
    );
    assert!(gap_pbe0 > gap_pbe + 0.02);
    assert!(matches!(
        pbe0.exchange.as_ref().unwrap().kernel,
        Kernel::Truncated { radius } if (radius - (3.0 * 8.0 * 270.0 / (4.0 * std::f64::consts::PI)).cbrt()).abs() < 0.1
    ));
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

/// One, two and four threads give the same hybrid ground state bit for bit:
/// the operator sums its sources serially per band and the bands come back
/// in order. H2 in a 6 Bohr box at 3 Ha, with a shifted 1×1×2 mesh so that
/// the time-reversal partner of a point is a source of its own.
#[test]
fn the_hybrid_ground_state_is_bitwise_identical_on_one_two_and_four_threads() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx, 6.0);
    let mut settings = loose(3.0, [1, 1, 2]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings.kmesh.half_shift = [false, false, true];
    let run = |threads| {
        in_pool(threads, || {
            scf::run(&ctx, &molecule, &Pbe0, &settings).unwrap()
        })
    };
    let one = run(1);
    assert!(one.converged);
    for threads in [2, 4] {
        let other = run(threads);
        assert_eq!(one.energies.total.to_bits(), other.energies.total.to_bits());
        assert_eq!(
            one.energies.exact_exchange.to_bits(),
            other.energies.exact_exchange.to_bits()
        );
        assert_eq!(one.kpoints, other.kpoints);
        assert_eq!(one.exchange, other.exchange);
        assert!(
            one.density[0]
                .iter()
                .zip(&other.density[0])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

/// PBE0's semilocal part with a screened exact exchange, `erfc(ωr)/r` only:
/// the shape of HSE, which the functional layer does not carry. Its
/// semilocal part is not HSE's, so only the mechanics are tested: the
/// screened kernel is chosen, the state converges, and the exchange energy
/// is smaller in magnitude than with the full Coulomb kernel. `ω = 0.6`
/// inverse Bohr keeps the untruncated kernel's image tail `erfc(ωL)/L`
/// negligible in a 6 Bohr box; at HSE's `ω` the same box would put the
/// exchange hole's own images into the energy (measured: −0.34 Hartree at
/// `ω = 0.11`, against −0.15 for the truncated Coulomb kernel).
struct ScreenedPbe0;

impl Functional for ScreenedPbe0 {
    fn name(&self) -> &'static str {
        "screened-PBE0-test"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        f64::NAN
    }

    fn range_separation(&self) -> Option<RangeSeparation> {
        Some(RangeSeparation {
            omega: 0.6,
            short_range: 0.25,
            long_range: 0.0,
        })
    }

    fn evaluate(&self, density: &Density) -> Value {
        Pbe0.evaluate(density)
    }
}

#[test]
fn a_screened_hybrid_runs_with_the_short_range_kernel() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx, 6.0);
    let settings = loose(3.0, [1, 1, 1]);
    let screened = scf::run(&ctx, &molecule, &ScreenedPbe0, &settings).unwrap();
    let global = scf::run(&ctx, &molecule, &Pbe0, &settings).unwrap();
    check_consistent(&screened);
    let report = screened.exchange.as_ref().unwrap();
    assert_eq!(report.kernel, Kernel::Screened { omega: 0.6 });
    println!(
        "H2, 6 Bohr, 3 Ha: E_x screened {:.6}, global {:.6}",
        screened.energies.exact_exchange, global.energies.exact_exchange
    );
    assert!(screened.energies.exact_exchange > global.energies.exact_exchange);
    assert!(screened.energies.exact_exchange < 0.0);
}

fn unsupported<T: std::fmt::Debug>(result: qemicore_common::Result<T>, needle: &str) {
    match result {
        Err(QError::Unsupported { what, hint }) => assert!(
            what.contains(needle) || hint.as_deref().is_some_and(|h| h.contains(needle)),
            "{what} / {hint:?} does not mention {needle}"
        ),
        other => panic!("expected an Unsupported refusal naming {needle}, got {other:?}"),
    }
}

/// What a hybrid is refused with, each by name: the pseudopotential
/// mismatch until accepted, space-group reduction, a Hubbard U, a slab,
/// Methfessel–Paxton smearing, long-range exact exchange and nonlocal
/// correlation; and the linear response of a hybrid ground state, which
/// would drop the exchange operator's response (band structures, forces and
/// stress of a hybrid are tested in `hybrid_derivatives.rs`).
#[test]
fn what_a_hybrid_cannot_do_is_refused_by_name() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx, 6.0);
    let settings = loose(3.0, [1, 1, 1]);
    let mut strict = settings;
    strict.allow_functional_mismatch = false;
    unsupported(
        scf::run(&ctx, &molecule, &Pbe0, &strict),
        "allow_functional_mismatch",
    );
    let mut grouped = settings;
    grouped.symmetry = Symmetry::SpaceGroup;
    unsupported(scf::run(&ctx, &molecule, &Pbe0, &grouped), "space-group");
    let mut smeared = settings;
    smeared.occupations = Occupations::MethfesselPaxton { width: 0.01 };
    unsupported(scf::run(&ctx, &molecule, &Pbe0, &smeared), "Methfessel");
    let mut corrected = settings;
    corrected.hubbard[0] = Some(hubbard::Shell {
        z: 1,
        n: 1,
        l: 0,
        u: 0.1,
    });
    unsupported(scf::run(&ctx, &molecule, &Pbe0, &corrected), "Hubbard");
    unsupported(
        scf::run(&ctx, &molecule, &Wb97mV, &settings),
        "nonlocal correlation",
    );
    let slab = Crystal::new(
        &ctx,
        common::cubic(6.0),
        [true, true, false],
        vec![qemicore_pbc::Site {
            z: 1,
            fractional: [0.5; 3],
        }],
    )
    .unwrap();
    unsupported(scf::run(&ctx, &slab, &Pbe0, &settings), "slab");
    let mut bad = settings;
    bad.exchange.max_cycles = 0;
    assert!(matches!(
        scf::run(&ctx, &molecule, &Pbe0, &bad),
        Err(QError::InvalidInput { .. })
    ));
    let ground = scf::run(&ctx, &molecule, &Pbe0, &settings).unwrap();
    unsupported(
        qemicore_pw::dfpt::run(
            &ctx,
            &ground,
            &Pbe0,
            &qemicore_pw::dfpt::Request::all(2),
            &qemicore_pw::dfpt::Settings::default(),
        ),
        "hybrid ground state",
    );
    unsupported(qemicore_pw::xc::check(&Pbe0), "semilocal evaluation");
}
