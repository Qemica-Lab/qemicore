//! The SCF warm-up of a Kohn–Sham term (`qemicore_scf::fock::Warmup`): the
//! functional on a coarse grid, defect-corrected towards its own, converges
//! to the state the plain iteration converges to.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};

fn molecule(atoms: &[(&str, [f64; 3])], multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::angstrom(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        multiplicity,
    )
    .expect("molecule")
}

fn settings(warmup: bool) -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings.warmup = warmup;
    settings
}

/// Energies agree to well below the convergence criterion's energy scale:
/// both runs stop on the same commutator test of the same Fock operator.
const AGREEMENT: f64 = 1e-9;

#[test]
fn closed_shell_warmup_converges_to_the_plain_solution() {
    let ctx = Ctx::new();
    let water = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("H", [0.0, -0.757, 0.587]),
        ],
        1,
    );
    let basis = BasisSet::build("6-31G", &water).expect("basis");
    let term = XcContribution::new(
        &ctx,
        &water,
        &basis,
        Box::new(B3lyp),
        GridSettings::medium(),
    )
    .expect("xc");
    assert!(term.warmup().is_some(), "a medium grid has a coarse twin");
    let run = |warmup| {
        rhf::run_with(
            &ctx,
            &water,
            &basis,
            &MdEngine::new(),
            settings(warmup),
            Some(&term),
        )
        .expect("rks")
        .energy_total
    };
    let (plain, warmed) = (run(false), run(true));
    assert!((plain - warmed).abs() < AGREEMENT, "{plain} vs {warmed}");
}

/// The unrestricted driver keeps the plain iteration, warm-up or not.
///
/// Measured: on a degenerate open shell (OH, 2Π, SVWN/STO-3G) the warm-up's
/// path selects which π orbital is singly occupied differently at nearby
/// geometries — a different, equally valid UKS solution — and a central
/// finite-difference gradient across them missed the analytic one by 3e-4
/// (`tests/tests/dft_gradient.rs`). A closed-shell aufbau solution has no
/// such choice, so only RKS warms up.
#[test]
fn open_shell_runs_ignore_the_warmup() {
    let ctx = Ctx::new();
    let hydroxyl = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 2);
    let basis = BasisSet::build("6-31G", &hydroxyl).expect("basis");
    let term = XcContribution::new(
        &ctx,
        &hydroxyl,
        &basis,
        Box::new(B3lyp),
        GridSettings::medium(),
    )
    .expect("xc");
    let run = |warmup| {
        uhf::run_with(
            &ctx,
            &hydroxyl,
            &basis,
            &MdEngine::new(),
            settings(warmup),
            Some(&term),
        )
        .expect("uks")
        .energy_total
    };
    assert_eq!(run(false).to_bits(), run(true).to_bits());
}

/// A term already on the coarse grid has nothing cheaper to offer, so its SCF
/// keeps the plain iteration and every bit it had.
#[test]
fn a_coarse_grid_term_offers_no_warmup() {
    let ctx = Ctx::new();
    let water = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("H", [0.0, -0.757, 0.587]),
        ],
        1,
    );
    let basis = BasisSet::build("6-31G", &water).expect("basis");
    let term = XcContribution::new(
        &ctx,
        &water,
        &basis,
        Box::new(B3lyp),
        GridSettings::coarse(),
    )
    .expect("xc");
    assert!(term.warmup().is_none());
}

/// A functional of the kinetic-energy density warms up too, on a grid below
/// its floor, and still converges to its own grid's solution.
///
/// The floor ([`qemicore_dft::functional::Functional::minimum_grid`]) is a
/// statement about the grid an energy is reported on, and the term's own
/// grid satisfies it: construction below the floor is still refused. The
/// warm-up's coarse grid reports nothing. It supplies the Fock matrix of the
/// early iterations and the cheap half of the defect correction, and
/// convergence is declared only on the term's own matrix. So the energies
/// below agree to the convergence criterion's energy scale, with SCAN's
/// floor of 350 radial shells and r²SCAN's of 150 both far above the coarse
/// grid's 35.
#[test]
fn a_meta_gga_warms_up_to_the_plain_solution() {
    use qemicore_dft::functional::Functional;
    use qemicore_dft::functional::{r2scan, scan};

    let ctx = Ctx::new();
    let hydrogen = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.74])], 1);
    let lithium_hydride = molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.6])], 1);
    let r2scan_floor = GridSettings {
        radial: r2scan::MINIMUM_RADIAL,
        angular_degree: r2scan::MINIMUM_ANGULAR_DEGREE,
        prune: true,
    };
    let cases: [(&str, &Molecule, &str, Box<dyn Functional>, GridSettings); 3] = [
        (
            "SCAN",
            &hydrogen,
            "6-31G",
            Box::new(scan::Scan),
            GridSettings {
                radial: scan::MINIMUM_RADIAL,
                angular_degree: scan::MINIMUM_ANGULAR_DEGREE,
                prune: true,
            },
        ),
        (
            "r2SCAN",
            &lithium_hydride,
            "STO-3G",
            Box::new(r2scan::R2scan),
            r2scan_floor,
        ),
        (
            "r2SCAN0",
            &lithium_hydride,
            "STO-3G",
            Box::new(r2scan::R2scan0),
            r2scan_floor,
        ),
    ];
    for (name, mol, basis, functional, grid) in cases {
        let basis = BasisSet::build(basis, mol).expect("basis");
        let term = XcContribution::new(&ctx, mol, &basis, functional, grid).expect("xc");
        assert!(term.warmup().is_some(), "{name}: no coarse twin");
        let run = |warmup| {
            rhf::run_with(
                &ctx,
                mol,
                &basis,
                &MdEngine::new(),
                settings(warmup),
                Some(&term),
            )
            .expect("rks")
        };
        let (plain, warmed) = (run(false), run(true));
        println!(
            "{name}: plain {:.12} in {} iterations, warmed {:.12} in {} ({:.1e})",
            plain.energy_total,
            plain.iterations,
            warmed.energy_total,
            warmed.iterations,
            warmed.energy_total - plain.energy_total
        );
        assert!(
            (plain.energy_total - warmed.energy_total).abs() < AGREEMENT,
            "{name}: {} vs {}",
            plain.energy_total,
            warmed.energy_total
        );
    }
}

/// A meta-GGA SCF, warm-up included, is bitwise the same on one thread and
/// on four: energy, iteration count and density.
#[test]
fn a_meta_gga_scf_is_bitwise_stable_across_thread_counts() {
    use qemicore_dft::functional::r2scan;

    let ctx = Ctx::new();
    let mol = molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.6])], 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let grid = GridSettings {
        radial: r2scan::MINIMUM_RADIAL,
        angular_degree: r2scan::MINIMUM_ANGULAR_DEGREE,
        prune: true,
    };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let term = XcContribution::new(&ctx, &mol, &basis, Box::new(r2scan::R2scan), grid)
                    .expect("xc");
                rhf::run_with(
                    &ctx,
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    settings(true),
                    Some(&term),
                )
                .expect("rks")
            })
    };
    let (one, four) = (on(1), on(4));
    assert_eq!(one.energy_total.to_bits(), four.energy_total.to_bits());
    assert_eq!(one.iterations, four.iterations);
    for (a, b) in one.density.as_slice().iter().zip(four.density.as_slice()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
