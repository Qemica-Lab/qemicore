//! Meta-Löwdin local orbitals: an orthonormal basis of the whole space, the
//! partition it is built on against the noble-gas closed form, and the DMET
//! theorems in it.

mod support;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd};
use qemicore_embed::dmet::{self, DmetSettings};
use qemicore_embed::fragment::{self, LocalOrbitals, ShellClass, ShellPartition};
use qemicore_embed::udmet;
use qemicore_embed::{ScfSettings, Solver, UnrestrictedReference};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use support::{hartree_fock, hydrogen_chain, molecule};

/// The water molecule of the Crawford programming projects, in bohr.
const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, -0.143_225_816_552, 0.0]),
    ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
];

fn with(solver: Solver) -> DmetSettings {
    DmetSettings {
        solver,
        scf: ScfSettings {
            convergence: 1e-10,
            ..ScfSettings::default()
        },
        ccsd: CcsdSettings {
            energy_tolerance: 1e-11,
            residual_tolerance: 1e-9,
            ..CcsdSettings::default()
        },
        ..DmetSettings::default()
    }
}

fn largest_deviation_from_identity(m: &Matrix<f64>) -> f64 {
    let mut worst = 0.0_f64;
    for p in 0..m.rows() {
        for q in 0..m.cols() {
            let target = if p == q { 1.0 } else { 0.0 };
            worst = worst.max((m.get(p, q) - target).abs());
        }
    }
    worst
}

/// The orbitals are orthonormal (`LᵀSL = 1`) and complete (`L Lᵀ S = 1`:
/// they span the atomic-orbital space), in a basis with outer functions.
#[test]
fn the_orbitals_are_orthonormal_and_span_the_basis() {
    let ctx = Ctx::new();
    let mol = molecule(&WATER);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let water = hartree_fock(&ctx, &WATER, "6-31G");
    let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
    let split = fragment::run_with(
        &ctx,
        &water.reference(),
        &[vec![0], vec![1], vec![2]],
        LocalOrbitals::MetaLowdin(&partition),
    )
    .expect("fragments");
    assert_eq!(split.local_orbitals, "meta-lowdin");
    let l = &split.orthogonalizer;
    let orthonormal = l
        .transpose()
        .matmul(&water.overlap.matmul(l).expect("SL"))
        .expect("LSL");
    let complete = l
        .matmul(&l.transpose())
        .expect("LL")
        .matmul(&water.overlap)
        .expect("LLS");
    let (a, b) = (
        largest_deviation_from_identity(&orthonormal),
        largest_deviation_from_identity(&complete),
    );
    println!("|LᵀSL − 1| {a:.2e}, |LLᵀS − 1| {b:.2e}");
    assert!(a < 1e-10 && b < 1e-10);
    // Populations add up to the electron count.
    let total: f64 = split.fragments.iter().map(|f| f.electrons).sum();
    assert!((total - 10.0).abs() < 1e-10);
}

/// The classes of water in 6-31G: oxygen has the 1s core, 2s and 2p
/// valence, and the outer 2s′ and 2p′; each hydrogen a valence 1s and an
/// outer 1s′.
#[test]
fn the_partition_of_water_in_6_31g_is_the_textbook_one() {
    let mol = molecule(&WATER);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
    let atoms = fragment::function_atoms(&basis);
    let count = |atom: usize, class: ShellClass| {
        (0..atoms.len())
            .filter(|&mu| atoms[mu] == atom && partition.classes[mu] == class)
            .count()
    };
    assert_eq!(
        [
            count(0, ShellClass::Core),
            count(0, ShellClass::Valence),
            count(0, ShellClass::Outer)
        ],
        [1, 4, 4]
    );
    for h in [1, 2] {
        assert_eq!(
            [
                count(h, ShellClass::Core),
                count(h, ShellClass::Valence),
                count(h, ShellClass::Outer)
            ],
            [0, 1, 1]
        );
    }
}

/// For every element of the vendored STO-3G, the core functions hold the
/// electrons of the preceding noble gas: the closed form `2, 10, 18` for
/// Li–Ne, Na–Ar and K–Kr, none for H and He. For Ga–Kr that leaves the
/// filled `3d` shell, STO-3G's only `d`, among the valence functions.
#[test]
fn the_core_is_the_preceding_noble_gas_for_every_element() {
    for z in 1..=36_u32 {
        let symbol = qemicore_mol::element::symbol(z).expect("symbol");
        let noble = match z {
            1..=2 => 0,
            3..=10 => 2,
            11..=18 => 10,
            _ => 18,
        };
        let multiplicity = if z % 2 == 0 { 1 } else { 2 };
        let mol = Molecule::new(
            vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
            0,
            multiplicity,
        )
        .expect("molecule");
        for name in ["STO-3G", "6-31G"] {
            let basis = BasisSet::build(name, &mol).expect("basis");
            let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
            let core = partition
                .classes
                .iter()
                .filter(|&&c| c == ShellClass::Core)
                .count();
            assert_eq!(2 * core, noble, "{symbol} in {name}");
            if name == "STO-3G" {
                assert!(!partition.classes.contains(&ShellClass::Outer));
            }
        }
    }
}

/// With a minimal basis and no core, the three stages are one symmetric
/// orthogonalisation: the Löwdin functions.
#[test]
fn hydrogen_in_a_minimal_basis_gives_the_lowdin_functions() {
    let ctx = Ctx::new();
    let atoms = hydrogen_chain(4, 1.6);
    let mol = molecule(&atoms);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let chain = hartree_fock(&ctx, &atoms, "STO-3G");
    let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
    let fragments = [vec![0, 1], vec![2, 3]];
    let meta = fragment::run_with(
        &ctx,
        &chain.reference(),
        &fragments,
        LocalOrbitals::MetaLowdin(&partition),
    )
    .expect("meta");
    let plain = fragment::run(&ctx, &chain.reference(), &fragments).expect("lowdin");
    let difference = meta
        .orthogonalizer
        .axpy(-1.0, &plain.orthogonalizer)
        .expect("difference")
        .max_abs();
    assert!(difference < 1e-12, "{difference:e}");
}

/// The DMET theorems hold in meta-Löwdin orbitals: one fragment returns full
/// CI and Hartree–Fock plus CCSD, the mean-field solver returns Hartree–Fock
/// for a partition, in the restricted and the unrestricted module; and the
/// mean-field theorem in 6-31G, where outer functions exist.
#[test]
fn dmet_in_meta_lowdin_orbitals_keeps_its_theorems() {
    let ctx = Ctx::new();
    let mol = molecule(&WATER);
    let sto3g = BasisSet::build("STO-3G", &mol).expect("basis");
    let partition = ShellPartition::sto3g(&mol, &sto3g).expect("partition");
    let meta = LocalOrbitals::MetaLowdin(&partition);
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let reference = water.reference();
    let open = UnrestrictedReference::from_restricted(&reference);
    let whole = [vec![0, 1, 2]];

    let full_ci = water.full_ci_total(&ctx);
    let exact = dmet::run_with(&ctx, &reference, &whole, meta, with(Solver::Casci)).expect("ci");
    assert!((exact.energy_total - full_ci).abs() < 1e-9);
    assert_eq!(exact.local_orbitals, "meta-lowdin");
    let correlation = ccsd::run(&ctx, &water.cc_reference(), with(Solver::Ccsd).ccsd)
        .expect("ccsd")
        .correlation;
    let coupled = dmet::run_with(&ctx, &reference, &whole, meta, with(Solver::Ccsd)).expect("cc");
    assert!((coupled.energy_total - (water.scf_total + correlation)).abs() < 1e-9);
    let open_cc = udmet::run_with(&ctx, &open, &whole, meta, with(Solver::Ccsd)).expect("ucc");
    assert!((open_cc.energy_total - (water.scf_total + correlation)).abs() < 1e-9);
    assert_eq!(open_cc.local_orbitals, "meta-lowdin");

    let atoms = [vec![0], vec![1], vec![2]];
    let mean = dmet::run_with(&ctx, &reference, &atoms, meta, with(Solver::MeanField)).expect("mf");
    assert!((mean.energy_total - water.scf_total).abs() < 1e-9);
    let open_mean =
        udmet::run_with(&ctx, &open, &atoms, meta, with(Solver::MeanField)).expect("umf");
    assert!((open_mean.energy_total - water.scf_total).abs() < 1e-9);

    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
    let larger = hartree_fock(&ctx, &WATER, "6-31G");
    let mean = dmet::run_with(
        &ctx,
        &larger.reference(),
        &atoms,
        LocalOrbitals::MetaLowdin(&partition),
        with(Solver::MeanField),
    )
    .expect("mf 6-31G");
    assert!((mean.energy_total - larger.scf_total).abs() < 1e-9);
}

/// A basis without the minimal set on an atom, and a partition of the wrong
/// length, are refused.
#[test]
fn a_basis_without_the_minimal_set_and_a_wrong_partition_are_refused() {
    let ctx = Ctx::new();
    let mol = molecule(&WATER);
    let sto3g = BasisSet::build("STO-3G", &mol).expect("basis");
    let no_p = BasisSet {
        shells: sto3g.shells.iter().filter(|s| s.l == 0).cloned().collect(),
        name: "STO-3G without p".into(),
    };
    let error = ShellPartition::sto3g(&mol, &no_p).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");

    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let short = ShellPartition {
        name: "short".into(),
        classes: vec![ShellClass::Valence; 3],
    };
    let error = fragment::run_with(
        &ctx,
        &water.reference(),
        &[vec![0, 1, 2]],
        LocalOrbitals::MetaLowdin(&short),
    )
    .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
}
