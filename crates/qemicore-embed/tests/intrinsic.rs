//! Intrinsic atomic orbitals as fragment orbitals: against the Löwdin
//! functions where the two must coincide, against their defining property
//! (they span the occupied space), and through the DMET theorems that hold
//! in any orthonormal local basis.

mod support;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd};
use qemicore_embed::dmet::{self, DmetSettings};
use qemicore_embed::fragment::{self, LocalOrbitals, MinimalBasis};
use qemicore_embed::{ScfSettings, Solver};
use support::{Molecular, hydrogen_chain, molecular, molecule};

/// The water molecule of the Crawford programming projects, in bohr.
const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, -0.143_225_816_552, 0.0]),
    ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
];

fn setup(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> (Molecular, MinimalBasis) {
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let minimal = MinimalBasis::sto3g(ctx, &mol, &basis).expect("minimal basis");
    (molecular(ctx, &mol, &basis, None), minimal)
}

/// With STO-3G as the computational basis the cross overlap is the overlap,
/// `P₁₂` the identity, and the intrinsic orbitals are `S^{-1/2}`: the
/// Löwdin functions, and the DMET energy in either is the same. A chain of
/// four hydrogen atoms.
#[test]
fn in_a_minimal_basis_the_intrinsic_orbitals_are_the_lowdin_functions() {
    let ctx = Ctx::new();
    let (chain, minimal) = setup(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let n = chain.overlap.rows();
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            worst = worst.max((minimal.cross_overlap.get(i, j) - chain.overlap.get(i, j)).abs());
            worst = worst.max((minimal.overlap.get(i, j) - chain.overlap.get(i, j)).abs());
        }
    }
    assert!(worst < 1e-14, "{worst:e}");
    let atoms = [vec![0], vec![1], vec![2], vec![3]];
    let lowdin = fragment::run(&ctx, &chain.reference(), &atoms).expect("lowdin");
    let intrinsic = fragment::run_with(
        &ctx,
        &chain.reference(),
        &atoms,
        LocalOrbitals::Intrinsic(&minimal),
    )
    .expect("intrinsic");
    let difference = intrinsic
        .orthogonalizer
        .axpy(-1.0, &lowdin.orthogonalizer)
        .expect("difference")
        .max_abs();
    assert!(difference < 1e-9, "{difference:e}");
    assert_eq!(intrinsic.local_orbitals, "intrinsic-atomic-orbitals");
    let a = dmet::run(&ctx, &chain.reference(), &atoms, DmetSettings::default()).expect("a");
    let b = dmet::run_with(
        &ctx,
        &chain.reference(),
        &atoms,
        LocalOrbitals::Intrinsic(&minimal),
        DmetSettings::default(),
    )
    .expect("b");
    assert!((a.energy_total - b.energy_total).abs() < 1e-8);
}

/// In 6-31G water the local orbitals are orthonormal, the first seven (the
/// intrinsic ones) contain the occupied orbitals exactly, every atom keeps
/// as many local orbitals as it has basis functions, and the populations
/// add up to ten electrons. Recorded: the hydrogen populations are `0.798`
/// in intrinsic orbitals and `0.697` in Löwdin functions. A minimal basis
/// that disagrees with the reference is refused.
#[test]
fn the_intrinsic_orbitals_are_orthonormal_and_contain_the_occupied_space() {
    let ctx = Ctx::new();
    let (water, minimal) = setup(&ctx, &WATER, "6-31G");
    let atoms = [vec![0], vec![1], vec![2]];
    let local = fragment::run_with(
        &ctx,
        &water.reference(),
        &atoms,
        LocalOrbitals::Intrinsic(&minimal),
    )
    .expect("intrinsic");
    let l = &local.orthogonalizer;
    let n = l.rows();
    let m = minimal.function_atoms.len();
    assert_eq!((n, m), (13, 7));
    let metric = l
        .transpose()
        .matmul(&water.overlap.matmul(l).expect("SL"))
        .expect("LSL");
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((metric.get(i, j) - target).abs() < 1e-10);
        }
    }
    // C_occ − A Aᵀ S C_occ over the intrinsic columns A.
    let sc = water.overlap.matmul(&water.coefficients).expect("SC");
    let mut worst = 0.0_f64;
    for i in 0..water.occupied {
        for mu in 0..n {
            let mut projected = 0.0;
            for k in 0..m {
                let mut overlap = 0.0;
                for nu in 0..n {
                    overlap += l.get(nu, k) * sc.get(nu, i);
                }
                projected += l.get(mu, k) * overlap;
            }
            worst = worst.max((water.coefficients.get(mu, i) - projected).abs());
        }
    }
    assert!(worst < 1e-10, "{worst:e}");
    for atom in 0..3 {
        let functions = water.function_atoms.iter().filter(|&&a| a == atom).count();
        let orbitals = local.orbital_atoms.iter().filter(|&&a| a == atom).count();
        assert_eq!(functions, orbitals);
    }
    let total: f64 = local.fragments.iter().map(|f| f.electrons).sum();
    assert!((total - 10.0).abs() < 1e-10);
    let lowdin = fragment::run(&ctx, &water.reference(), &atoms).expect("lowdin");
    println!(
        "H population: intrinsic {:.4} Löwdin {:.4}",
        local.fragments[1].electrons, lowdin.fragments[1].electrons
    );
    assert!((local.fragments[1].electrons - local.fragments[2].electrons).abs() < 1e-8);

    // A minimal basis that disagrees with the reference is refused.
    let attempt = |basis: &MinimalBasis| {
        fragment::run_with(
            &ctx,
            &water.reference(),
            &atoms,
            LocalOrbitals::Intrinsic(basis),
        )
        .unwrap_err()
    };
    let mut short = minimal.clone();
    short.function_atoms.pop();
    let error = attempt(&short);
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let mut elsewhere = minimal.clone();
    elsewhere.function_atoms[0] = 7;
    let error = attempt(&elsewhere);
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("atom 7"), "{error}");
    let mut moved = minimal.clone();
    for label in &mut moved.function_atoms {
        *label = 1;
    }
    let error = attempt(&moved);
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("minimal functions"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// DMET's theorems hold in intrinsic orbitals as in any orthonormal local
/// basis: H4 in 6-31G, the mean-field solver returns Hartree–Fock and one
/// fragment holding the molecule returns the molecule's CCSD energy.
/// Recorded, one-shot error against full CI (784 determinants), one atom
/// per fragment: `-5.2e-4` Eh in Löwdin functions, `+6.9e-3` in intrinsic
/// orbitals (and, measured once during development, `-3.0e-3` and `-1.3e-4`
/// with two atoms per fragment).
#[test]
fn dmet_in_intrinsic_orbitals_keeps_its_theorems() {
    let ctx = Ctx::new();
    let (chain, minimal) = setup(&ctx, &hydrogen_chain(4, 1.8), "6-31G");
    let orbitals = LocalOrbitals::Intrinsic(&minimal);
    let atoms = [vec![0], vec![1], vec![2], vec![3]];
    let mean = dmet::run_with(
        &ctx,
        &chain.reference(),
        &atoms,
        orbitals,
        DmetSettings {
            solver: Solver::MeanField,
            ..DmetSettings::default()
        },
    )
    .expect("mean field");
    assert!((mean.energy_total - chain.scf_total).abs() < 1e-8);
    assert_eq!(mean.local_orbitals, "intrinsic-atomic-orbitals");
    let ccsd_settings = CcsdSettings {
        energy_tolerance: 1e-11,
        residual_tolerance: 1e-9,
        ..CcsdSettings::default()
    };
    let whole = dmet::run_with(
        &ctx,
        &chain.reference(),
        &[vec![0, 1, 2, 3]],
        orbitals,
        DmetSettings {
            solver: Solver::Ccsd,
            ccsd: ccsd_settings,
            scf: ScfSettings {
                convergence: 1e-10,
                ..ScfSettings::default()
            },
            ..DmetSettings::default()
        },
    )
    .expect("whole");
    let reference = ccsd::run(&ctx, &chain.cc_reference(), ccsd_settings).expect("ccsd");
    assert!((whole.energy_total - (chain.scf_total + reference.correlation)).abs() < 1e-8);
    let full_ci = chain.full_ci_total(&ctx);
    for (name, local) in [("lowdin", LocalOrbitals::Lowdin), ("intrinsic", orbitals)] {
        let one = dmet::run_with(
            &ctx,
            &chain.reference(),
            &atoms,
            local,
            DmetSettings::default(),
        )
        .expect("one atom per fragment");
        println!("{name}: E-FCI {:+.3e}", one.energy_total - full_ci);
        assert!(one.electron_error.abs() <= 1e-8);
        assert!((one.energy_total - full_ci).abs() < 1e-2);
    }
}
