// Generated once by PySCF 2.13.0 (numpy 2.4.5, python 3.13.11) on 2026-11-16;
// script and provenance in UCC.md. Energies in Hartree, as the generator
// printed them. Geometries in Bohr: OH (O 0 0 0; H 0 0 1.833), NH2 (N 0 0 0;
// H 0 +-1.5178 1.1937), CH2 (C 0 0 0; H 0 +-1.644403 1.32133).

/// UHF-based UCCSD(T) in the exact integrals:
/// `(molecule, basis, frozen core, E_UHF electronic, E_corr(UCCSD), E_(T))`.
pub(crate) const UHF_EXACT: &[(&str, &str, usize, f64, f64, f64)] = &[
    (
        "NH2",
        "cc-pVDZ",
        0,
        -63.14678955687386,
        -0.16470911410243685,
        -0.0026305409031149893,
    ),
    (
        "OH",
        "cc-pVDZ",
        1,
        -79.7582692582574,
        -0.16370215361106968,
        -0.001730468342263158,
    ),
];

/// Density-fitted UCCSD(T) (`pyscf.cc.dfuccsd`, auxiliary basis cc-pvdz-ri)
/// on the UHF determinant converged in the exact integrals:
/// `(molecule, basis, frozen core, auxiliary functions, E_corr(UCCSD), E_(T))`.
pub(crate) const UHF_FITTED: &[(&str, &str, usize, usize, f64, f64)] = &[
    (
        "NH2",
        "cc-pVDZ",
        0,
        84,
        -0.16481417244228794,
        -0.002635671456244235,
    ),
    (
        "OH",
        "cc-pVDZ",
        1,
        70,
        -0.16381914127063144,
        -0.0017323018614913348,
    ),
];

/// ROHF-based CCSD(T) in the exact integrals: `(molecule, basis, frozen
/// core, E_ROHF electronic, E_corr(CCSD), E_(T) with PySCF's UCCSD(T) handed
/// semicanonical orbitals, E_(T) as PySCF gives it by default on the ROHF
/// orbitals themselves)`. The last is not the semicanonical correction: see
/// UCC.md.
pub(crate) const ROHF: &[(&str, &str, usize, f64, f64, f64, f64)] = &[
    (
        "OH",
        "6-31G",
        0,
        -79.72627632003383,
        -0.10014724762138923,
        -0.0005581027431382703,
        -0.000558116522605282,
    ),
    (
        "NH2",
        "6-31G",
        0,
        -63.109989186068624,
        -0.10350886851544201,
        -0.0009110668905779227,
        -0.0009111297167235557,
    ),
    (
        "CH2",
        "6-31G",
        0,
        -44.88239536180312,
        -0.07454025776806777,
        -0.0006883869550079193,
        -0.0006864555685751391,
    ),
    (
        "NH2",
        "6-31G",
        1,
        -63.109989186068624,
        -0.10253222575503561,
        -0.0008989784276727743,
        -0.0008990078747487006,
    ),
    (
        "OH",
        "cc-pVDZ",
        1,
        -79.75443319962926,
        -0.16747734227836059,
        -0.0017586098706353225,
        -0.001761357439067848,
    ),
];
