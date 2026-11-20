//! SC-NEVPT2 with the two largest families held as contracted
//! intermediates instead of vectors.
//!
//! The reference is the explicit evaluation, which holds every primitive of
//! the classes `V(−1)_a` and `V(+1)_i` as a vector over the sector with one
//! electron fewer or more: the contracted route forms the same overlap and
//! Hamiltonian matrices from vectors of the reference's sector alone, so the
//! two must give one number. Asserted here: the strongly contracted energy
//! and its two affected classes to `1e-10` Eh on closed-shell, high-spin,
//! odd-electron and excited references with and without a frozen core; the
//! other six classes bit for bit, since nothing of theirs changed; the same
//! bits on any number of threads; and the refusals. Both routes are also
//! held to the strongly contracted NEVPT2 of PySCF on four CASSCF states,
//! generated once (provenance and script beside the numbers, at `PYSCF`).
//!
//! No active space is larger than four electrons in four orbitals.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{Root, Sector};
use qemicore_corr::casscf;
use qemicore_corr::mrpt::nevpt2::{self, Evaluation, Intermediates, Nevpt2Result};
use qemicore_corr::mrpt::{Class, Reference};

const PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn system(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> Molecular {
    molecular(ctx, &molecule(atoms, 0), basis)
}

fn lih(ctx: &Ctx) -> Molecular {
    system(ctx, &[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], "STO-3G")
}

fn water(ctx: &Ctx, basis: &str) -> Molecular {
    system(
        ctx,
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.43, 1.11]),
            ("H", [0.0, -1.43, 1.11]),
        ],
        basis,
    )
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

fn contracted(frozen_core: usize) -> nevpt2::Settings {
    nevpt2::Settings {
        frozen_core,
        intermediates: Intermediates::Contracted,
        ..nevpt2::Settings::default()
    }
}

/// One reference by both routes; returns the two results.
fn both(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    root: Root,
    frozen_core: usize,
) -> (Nevpt2Result, Nevpt2Result) {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let explicit = nevpt2::run_root(
        ctx,
        &reference,
        root,
        &nevpt2::Settings {
            frozen_core,
            ..nevpt2::Settings::default()
        },
    )
    .expect("explicit intermediates");
    let found = nevpt2::run_root(ctx, &reference, root, &contracted(frozen_core))
        .expect("contracted intermediates");
    (explicit, found)
}

/// The two routes agree: the affected classes and the total to `1e-10` Eh,
/// everything else exactly. Returns the largest difference of a class.
fn agree(name: &str, explicit: &Nevpt2Result, found: &Nevpt2Result) -> f64 {
    let (a, b) = (&explicit.strongly_contracted, &found.strongly_contracted);
    let mut largest = 0.0_f64;
    for class in Class::ALL {
        let (x, y) = (a.classes[class.index()], b.classes[class.index()]);
        if matches!(class, Class::External | Class::Core) {
            largest = largest.max((x - y).abs());
            assert!(
                (x - y).abs() <= 1e-10,
                "{name} {}: {x:.14} against {y:.14}",
                class.label()
            );
        } else {
            assert_eq!(x.to_bits(), y.to_bits(), "{name} {}", class.label());
        }
    }
    assert!(
        (a.correction - b.correction).abs() <= 1e-10,
        "{name}: total"
    );
    assert!(
        (a.first_order_norm - b.first_order_norm).abs() <= 1e-10,
        "{name}: norm"
    );
    match (a.smallest_denominator, b.smallest_denominator) {
        (Some(x), Some(y)) => assert!((x - y).abs() <= 1e-8, "{name}: denominator {x} {y}"),
        (x, y) => assert_eq!(x, y, "{name}: denominator"),
    }
    assert_eq!(explicit.perturbers, found.perturbers, "{name}: perturbers");
    assert_eq!(
        explicit.reference_energy.to_bits(),
        found.reference_energy.to_bits()
    );
    assert!(found.partially_contracted.is_none() && found.uncontracted.is_none());
    println!(
        "{name}: E2 {:.12}, V(-1)_a {:.6e}, V(+1)_i {:.6e}, largest difference {largest:.2e}",
        a.correction,
        a.classes[Class::External.index()],
        a.classes[Class::Core.index()],
    );
    largest
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of references, read top to bottom"
)]
fn the_contracted_intermediates_give_the_explicit_energy() {
    let ctx = Ctx::new();
    let lih = lih(&ctx);
    let lih_h = hamiltonian(&ctx, &lih);
    let hydrogen = system(&ctx, &[("H", [0.0; 3]), ("H", [0.0, 0.0, 2.4])], "6-31G");
    let hydrogen_h = hamiltonian(&ctx, &hydrogen);
    let minimal = water(&ctx, "STO-3G");
    let minimal_h = hamiltonian(&ctx, &minimal);
    let split = water(&ctx, "6-31G");
    let split_h = hamiltonian(&ctx, &split);
    let space = |core: &[usize], active: &[usize], sector: Sector| ActiveSpace {
        core: core.to_vec(),
        active: active.to_vec(),
        electrons: sector.alpha + sector.beta,
    };
    let triplet = Sector { alpha: 2, beta: 0 };
    let doublet = Sector { alpha: 2, beta: 1 };
    let four = Sector { alpha: 2, beta: 2 };
    let excited = Root::OfSpin { index: 1, count: 2 };
    let cases: [(&str, &ActiveHamiltonian, ActiveSpace, Sector, Root, usize); 11] = [
        (
            "LiH CAS(2,2)",
            &lih_h,
            space(&[0], &[1, 2], PAIR),
            PAIR,
            Root::Lowest,
            0,
        ),
        (
            "LiH CAS(2,3)",
            &lih_h,
            space(&[0], &[1, 2, 5], PAIR),
            PAIR,
            Root::Lowest,
            0,
        ),
        (
            "LiH CAS(2,3) second singlet",
            &lih_h,
            space(&[0], &[1, 2, 5], PAIR),
            PAIR,
            excited,
            0,
        ),
        (
            "LiH CAS(2,3) triplet",
            &lih_h,
            space(&[0], &[1, 2, 5], triplet),
            triplet,
            Root::Lowest,
            0,
        ),
        (
            "LiH CAS(2,2) frozen core",
            &lih_h,
            space(&[0], &[1, 2], PAIR),
            PAIR,
            Root::Lowest,
            1,
        ),
        (
            "H2/6-31G CAS(2,2)",
            &hydrogen_h,
            space(&[], &[0, 1], PAIR),
            PAIR,
            Root::Lowest,
            0,
        ),
        (
            "H2O/STO-3G CAS(4,4)",
            &minimal_h,
            space(&[0, 1, 2], &[3, 4, 5, 6], four),
            four,
            Root::Lowest,
            0,
        ),
        (
            "H2O/STO-3G CAS(3,3)",
            &minimal_h,
            space(&[0, 1, 2], &[3, 4, 5], doublet),
            doublet,
            Root::Lowest,
            0,
        ),
        (
            "H2O/6-31G CAS(2,2)",
            &split_h,
            space(&[0, 1, 2, 3], &[4, 5], PAIR),
            PAIR,
            Root::Lowest,
            1,
        ),
        (
            "H2O/6-31G CAS(4,3)",
            &split_h,
            space(&[0, 1, 2], &[3, 4, 5], four),
            four,
            Root::Lowest,
            1,
        ),
        (
            "H2O/6-31G CAS(4,4)",
            &split_h,
            space(&[0, 1, 2], &[3, 4, 5, 6], four),
            four,
            Root::Lowest,
            0,
        ),
    ];
    let mut largest = 0.0_f64;
    let (mut external, mut core) = (0, 0);
    for (name, h, space, sector, root, frozen) in &cases {
        let (explicit, found) = both(&ctx, h, space, *sector, *root, *frozen);
        largest = largest.max(agree(name, &explicit, &found));
        let classes = &explicit.strongly_contracted.classes;
        external += usize::from(classes[Class::External.index()].abs() > 1e-6);
        core += usize::from(classes[Class::Core.index()].abs() > 1e-6);
    }
    println!("largest difference of a class over every case: {largest:.2e}");
    // The comparison is of something: both classes carry energy in several
    // of the cases.
    assert!(external >= 4 && core >= 6, "{external} {core}");
}

#[test]
fn the_route_is_opt_in_refuses_what_it_cannot_evaluate_and_is_thread_independent() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    let h = hamiltonian(&ctx, &mol);
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2, 5],
        electrons: 2,
    };
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: PAIR,
    };
    assert_eq!(
        nevpt2::Settings::default().intermediates,
        Intermediates::Explicit
    );
    assert_eq!(Intermediates::default(), Intermediates::Explicit);
    for refused in [
        nevpt2::Settings {
            partially_contracted: true,
            ..contracted(0)
        },
        nevpt2::Settings {
            uncontracted: true,
            ..contracted(0)
        },
        nevpt2::Settings {
            evaluation: Evaluation::Frame,
            ..contracted(0)
        },
    ] {
        assert_eq!(
            nevpt2::run(&ctx, &reference, &refused).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(
            nevpt2::workspace_bytes(6, &space, PAIR, &refused)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert!(nevpt2::workspace_bytes(6, &space, PAIR, &contracted(0)).expect("admission") > 0);

    let run = || {
        let found = nevpt2::run(&ctx, &reference, &contracted(0)).expect("contracted");
        let variant = found.strongly_contracted;
        (
            variant.correction.to_bits(),
            variant.classes.map(f64::to_bits),
            variant.first_order_norm.to_bits(),
        )
    };
    let first = run();
    assert_eq!(run(), first, "a second run");
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        assert_eq!(pool.install(run), first, "{threads} threads");
    }
}

/// Strongly contracted NEVPT2 of PySCF 2.13.0 on its own CASSCF states,
/// `(system, E_RHF, E_CASSCF, E_2)`.
///
/// Generated once, offline, on 2026-11-17 by PySCF 2.13.0
/// (`pyscf.mrpt.NEVPT`; NumPy 2.4.5, Python 3.13.11) from a local
/// installation, `python -I`, and transcribed as printed; no test runs
/// Python. Geometries in Bohr, PySCF's own basis library, no frozen core:
/// `lih` LiH at 3.015 in STO-3G, CASSCF(2,2); `h2` H₂ at 2.4 in 6-31G,
/// CASSCF(2,2); `h2o` water (O at the origin, H at (0, ±1.43, 1.11)) in
/// STO-3G and `h2o-631g` in 6-31G, CASSCF(4,4). The script, for each
/// `(atoms, basis, norb, nelec)`:
///
/// ```text
/// mol = gto.M(atom=atoms, basis=basis, unit="Bohr", verbose=0)
/// mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
/// mc = mcscf.CASSCF(mf, norb, nelec)
/// mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-7; mc.kernel()
/// e2 = mrpt.NEVPT(mc).kernel()
/// print(mf.e_tot, mc.e_tot, e2)
/// ```
#[allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "kept as the generator printed them"
)]
const PYSCF: [(&str, f64, f64, f64); 4] = [
    (
        "lih",
        -7.862009272120222,
        -7.88111189733835,
        -0.000746397991634005,
    ),
    (
        "h2",
        -1.0417706600745584,
        -1.0833664385946455,
        -0.001066246401272214,
    ),
    (
        "h2o",
        -74.96308293133258,
        -75.00866841240294,
        -0.0023936459264584766,
    ),
    (
        "h2o-631g",
        -75.9839261834593,
        -76.03702852618123,
        -0.07727321609240842,
    ),
];

#[test]
fn both_routes_agree_with_pyscf_on_casscf_states() {
    let ctx = Ctx::new();
    let systems: [(&str, Molecular, usize, usize); 4] = [
        ("lih", lih(&ctx), 2, 2),
        (
            "h2",
            system(&ctx, &[("H", [0.0; 3]), ("H", [0.0, 0.0, 2.4])], "6-31G"),
            2,
            2,
        ),
        ("h2o", water(&ctx, "STO-3G"), 4, 4),
        ("h2o-631g", water(&ctx, "6-31G"), 4, 4),
    ];
    for (name, mol, electrons, orbitals) in &systems {
        let &(_, e_rhf, e_casscf, e_2) = PYSCF
            .iter()
            .find(|row| row.0 == *name)
            .expect("a recorded system");
        // The two programs' basis tables differ in their last digits: the
        // Hartree–Fock energies already do, by up to 2.4e-8 Eh here.
        println!("{name}: RHF difference {:.3e}", mol.scf_total - e_rhf);
        assert!(
            (mol.scf_total - e_rhf).abs() < 5e-8,
            "{name}: RHF {} against {e_rhf}",
            mol.scf_total
        );
        let space = active::window(mol.occupied, mol.nmo(), *electrons, *orbitals).expect("window");
        let sector = Sector {
            alpha: electrons / 2,
            beta: electrons / 2,
        };
        let optimised = casscf::run(
            &ctx,
            &casscf::Reference {
                core_hamiltonian: &mol.core,
                overlap: &mol.overlap,
                eri: &mol.eri,
                coefficients: &mol.coefficients,
                electrons: 2 * mol.occupied,
                nuclear_repulsion: mol.nuclear,
            },
            &space,
            sector,
            casscf::Settings {
                energy_tolerance: 1e-11,
                gradient_tolerance: 1e-8,
                max_iterations: 200,
                ..casscf::Settings::default()
            },
        )
        .expect("casscf");
        println!(
            "{name}: CASSCF difference {:.3e}",
            optimised.energy_total - e_casscf
        );
        assert!(
            (optimised.energy_total - e_casscf).abs() < 5e-8,
            "{name}: CASSCF {} against {e_casscf}",
            optimised.energy_total
        );
        let reference = Reference::from_casscf(&optimised);
        for settings in [nevpt2::Settings::default(), contracted(0)] {
            let found = nevpt2::run(&ctx, &reference, &settings).expect("nevpt2");
            let correction = found.strongly_contracted.correction;
            println!(
                "{name} {:?}: E2 {correction:.12} against PySCF {e_2:.12} (difference {:.2e})",
                settings.intermediates,
                correction - e_2
            );
            // The second-order energy is first order in an error of the
            // orbitals, and the reference's were converged to a gradient
            // of 1e-7: measured differences are 0.9e-9 to 5.3e-9 Eh.
            assert!(
                (correction - e_2).abs() < 1e-8,
                "{name} {:?}: {correction} against {e_2}",
                settings.intermediates
            );
        }
    }
}
