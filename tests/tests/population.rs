//! Population analysis against the properties it cannot violate.
//!
//! An atomic charge is not an observable, so there is no golden value to compare
//! against — which makes the choice of test unusually consequential. What *is*
//! true of any correct partitioning is a small set of exact statements, and
//! those are what this file asserts:
//!
//! * the charges sum to the molecular charge, because every scheme divides the
//!   same electron count;
//! * a homonuclear diatomic has zero charge on both atoms, by symmetry;
//! * the more electronegative atom of a heteronuclear pair is the negative one;
//! * a closed-shell singlet has zero spin population everywhere.
//!
//! Each is a property of the chemistry rather than of this implementation, so
//! none of them can be satisfied by a bug that merely agrees with itself.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_mol::io::Format;
use qemicore_props::{lowdin, mulliken, spin_populations};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

/// Converge an RHF calculation and hand back everything a property needs.
fn converge(geometry: &str, basis_name: &str) -> (Molecule, BasisSet, Matrix<f64>, Matrix<f64>) {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(geometry, Format::Xyz, 0, 1).expect("mol");
    let basis = BasisSet::build(basis_name, &mol).expect("basis");
    let engine = MdEngine;
    let result = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    (mol, basis, result.density, overlap)
}

/// **The conservation law.** Charges sum to the molecular charge.
///
/// However arbitrary a partitioning is, it divides a fixed number of electrons.
/// A scheme that violates this has a bug rather than a different opinion, and it
/// is the one statement that holds for every scheme and every basis.
#[test]
fn the_charges_sum_to_the_molecular_charge() {
    for (geometry, basis_name) in [
        ("2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G"),
        (
            "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
            "STO-3G",
        ),
        ("3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n", "6-31G"),
    ] {
        let (mol, basis, density, overlap) = converge(geometry, basis_name);
        let ctx = Ctx::new();

        let m = mulliken(&density, &overlap, &basis, &mol).expect("mulliken");
        assert!(
            m.total_charge().abs() < 1e-9,
            "{basis_name}: mulliken charges sum to {}, not 0",
            m.total_charge()
        );

        let l = lowdin(&ctx, &density, &overlap, &basis, &mol).expect("lowdin");
        assert!(
            l.total_charge().abs() < 1e-9,
            "{basis_name}: lowdin charges sum to {}, not 0",
            l.total_charge()
        );

        // The total electron count is the other half of the same statement.
        let electrons: f64 = m.populations.iter().sum();
        let expected = f64::from(mol.atoms.iter().map(|a| a.z).sum::<u32>());
        assert!(
            (electrons - expected).abs() < 1e-9,
            "{basis_name}: {electrons} electrons partitioned, {expected} present"
        );
    }
}

/// A homonuclear diatomic is neutral on both atoms, by symmetry.
///
/// No partitioning convention can break this: the two centres are related by a
/// symmetry operation of the exact density, so any scheme that treats them
/// differently is treating *indices* differently, which is the shape of an
/// AO-to-atom mapping bug.
#[test]
fn a_homonuclear_diatomic_carries_no_charge() {
    let (mol, basis, density, overlap) = converge("2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G");
    let ctx = Ctx::new();

    for populations in [
        mulliken(&density, &overlap, &basis, &mol).expect("mulliken"),
        lowdin(&ctx, &density, &overlap, &basis, &mol).expect("lowdin"),
    ] {
        assert!(
            populations.charges.iter().all(|q| q.abs() < 1e-9),
            "{}: H2 must be neutral atom by atom, got {:?}",
            populations.scheme,
            populations.charges
        );
    }
}

/// Oxygen is the negative end of water.
///
/// The weakest assertion in the file and still worth making: it is the one that
/// fails if the sign convention is inverted, which no amount of internal
/// consistency would reveal.
#[test]
fn oxygen_is_negative_in_water() {
    let (mol, basis, density, overlap) = converge(
        "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
        "STO-3G",
    );
    let ctx = Ctx::new();

    for populations in [
        mulliken(&density, &overlap, &basis, &mol).expect("mulliken"),
        lowdin(&ctx, &density, &overlap, &basis, &mol).expect("lowdin"),
    ] {
        let charges = &populations.charges;
        assert!(
            charges[0] < 0.0,
            "{}: oxygen must be negative, got {:?}",
            populations.scheme,
            charges
        );
        assert!(charges[1] > 0.0 && charges[2] > 0.0);
        // The two hydrogens are symmetry-equivalent.
        assert!(
            (charges[1] - charges[2]).abs() < 1e-9,
            "{}: equivalent hydrogens got {} and {}",
            populations.scheme,
            charges[1],
            charges[2]
        );
    }
}

/// **Mulliken and Löwdin disagree, and that is the point.**
///
/// If they agreed, one of them would not be computing what it claims. The
/// disagreement is the visible face of "an atomic charge is a convention, not a
/// measurement" — a user seeing two schemes differ learns something true that a
/// single number would have hidden.
#[test]
fn the_two_schemes_disagree_because_they_are_different_conventions() {
    let (mol, basis, density, overlap) =
        converge("3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n", "6-31G");
    let ctx = Ctx::new();

    let m = mulliken(&density, &overlap, &basis, &mol).expect("mulliken");
    let l = lowdin(&ctx, &density, &overlap, &basis, &mol).expect("lowdin");

    assert!(
        (m.charges[0] - l.charges[0]).abs() > 1e-4,
        "the two schemes returned the same oxygen charge ({} vs {}); one of them \
         is not doing what it says",
        m.charges[0],
        l.charges[0]
    );
    // They must still agree on the sign, or one of them is wrong rather than
    // merely different.
    assert!(m.charges[0] < 0.0 && l.charges[0] < 0.0);
    assert_eq!(m.scheme, "mulliken");
    assert_eq!(l.scheme, "lowdin");
}

/// **Mulliken drifts with the basis; Löwdin drifts less.**
///
/// The pathology the module documents, measured rather than asserted in prose.
/// It is the reason a Mulliken charge must never be compared across basis sets,
/// and the reason Löwdin is the one to prefer when only one is reported.
#[test]
fn mulliken_is_the_more_basis_sensitive_scheme() {
    let ctx = Ctx::new();
    let water = "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";

    let (mol_a, basis_a, density_a, overlap_a) = converge(water, "STO-3G");
    let (mol_b, basis_b, density_b, overlap_b) = converge(water, "6-31G");

    let m_small = mulliken(&density_a, &overlap_a, &basis_a, &mol_a).expect("m");
    let m_large = mulliken(&density_b, &overlap_b, &basis_b, &mol_b).expect("m");
    let l_small = lowdin(&ctx, &density_a, &overlap_a, &basis_a, &mol_a).expect("l");
    let l_large = lowdin(&ctx, &density_b, &overlap_b, &basis_b, &mol_b).expect("l");

    let mulliken_drift = (m_large.charges[0] - m_small.charges[0]).abs();
    let lowdin_drift = (l_large.charges[0] - l_small.charges[0]).abs();

    assert!(
        mulliken_drift > lowdin_drift,
        "Mulliken moved {mulliken_drift:.4} between STO-3G and 6-31G and Löwdin \
         moved {lowdin_drift:.4}; the documented ordering is the other way round"
    );
}

/// A closed-shell singlet has no spin population anywhere.
///
/// Exactly zero, not approximately: the two spin densities are the same matrix
/// for a restricted reference, so their difference is exactly zero and every
/// population computed from it must be too.
#[test]
fn a_closed_shell_singlet_has_no_spin_population() {
    let (mol, basis, density, overlap) = converge("2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G");
    // A restricted density is the total; each spin carries half of it.
    let mut half = Matrix::zeros(density.rows(), density.cols());
    for i in 0..density.rows() {
        for j in 0..density.cols() {
            half.set(i, j, density.get(i, j) * 0.5);
        }
    }
    let spins = spin_populations(&half, &half, &overlap, &basis, &mol).expect("spin");
    assert!(
        spins.iter().all(|s| s.abs() < 1e-12),
        "a closed shell must have no unpaired density: {spins:?}"
    );
}

/// A doublet carries exactly one unpaired electron, and it is on the radical.
///
/// The spin population is the number a broken-symmetry calculation exists to
/// produce, so it must integrate to the right total: `Nα − Nβ`, which is one for
/// a doublet, however the density is distributed.
#[test]
fn a_doublet_carries_one_unpaired_electron() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse("1\n\nH 0 0 0\n", Format::Xyz, 0, 2).expect("mol");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine;
    let result = uhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");

    let spins = spin_populations(
        &result.alpha.density,
        &result.beta.density,
        &overlap,
        &basis,
        &mol,
    )
    .expect("spin");
    let total: f64 = spins.iter().sum();
    assert!(
        (total - 1.0).abs() < 1e-9,
        "a doublet has one unpaired electron; the spin populations sum to {total}"
    );
}

/// A non-conforming matrix is refused rather than read out of bounds.
#[test]
fn a_mismatched_density_is_refused() {
    let (mol, basis, _, overlap) = converge("2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G");
    let wrong = Matrix::<f64>::zeros(3, 3);
    let error = mulliken(&wrong, &overlap, &basis, &mol).expect_err("must refuse");
    assert_eq!(error.code(), "NUMERIC");
}
