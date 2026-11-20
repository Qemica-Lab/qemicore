use super::super::eri_block;
use super::super::family::families;
use super::*;
use crate::Direct;
use crate::engine::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

/// The contract between the two kernels, per integral.
const ABSOLUTE: f64 = 1e-12;
const RELATIVE: f64 = 1e-11;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

fn water() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ])
}

fn ammonia() -> Molecule {
    molecule(&[
        ("N", [0.0, 0.0, 0.2156]),
        ("H", [0.0, 1.7714, -0.5031]),
        ("H", [1.5341, -0.8857, -0.5031]),
        ("H", [-1.5341, -0.8857, -0.5031]),
    ])
}

fn lithium_hydride() -> Molecule {
    molecule(&[("Li", [0.1, -0.2, 0.0]), ("H", [0.3, 0.4, 3.015])])
}

/// The largest absolute difference, and the largest difference that passes
/// neither tolerance when there is one.
fn compare(new: &[f64], old: &[f64]) -> (f64, Option<f64>) {
    assert_eq!(new.len(), old.len());
    let (mut worst, mut failing) = (0.0_f64, None::<f64>);
    for (&a, &b) in new.iter().zip(old) {
        let d = (a - b).abs();
        worst = worst.max(d);
        if d > ABSOLUTE && d > RELATIVE * b.abs() {
            failing = Some(failing.map_or(d, |f| f.max(d)));
        }
    }
    (worst, failing)
}

fn packed(basis: &BasisSet, screening: Screening, kernel: EriKernel) -> Vec<f64> {
    MdEngine::eri_packed_kernel(&Ctx::new(), basis, screening, kernel)
        .expect("packed")
        .values()
        .to_vec()
}

/// The whole packed array, unscreened, on the molecules of the contract:
/// segmented and generally contracted shells, Cartesian and pure, through f.
#[test]
fn packed_arrays_agree_with_the_default_kernel() {
    for (name, mol, basis) in [
        ("H2O/cc-pVDZ", water(), "cc-pVDZ"),
        ("H2O/6-31G*", water(), "6-31G*"),
        ("LiH/cc-pVDZ", lithium_hydride(), "cc-pVDZ"),
        ("NH3/cc-pVDZ", ammonia(), "cc-pVDZ"),
        ("NH3/6-31G*", ammonia(), "6-31G*"),
        ("LiH/cc-pVTZ", lithium_hydride(), "cc-pVTZ"),
    ] {
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let none = Screening { threshold: 0.0 };
        let old = packed(&basis, none, EriKernel::Scalar);
        let new = packed(&basis, none, EriKernel::Matrix);
        let (worst, failing) = compare(&new, &old);
        eprintln!(
            "{name}: {} functions, {} integrals, max |Δ| = {worst:.2e}",
            basis.n_functions(),
            old.len()
        );
        assert!(
            failing.is_none(),
            "{name}: an integral differs by {failing:?}"
        );
    }
}

/// The default choice is the default engine's array to the bit, through the
/// selecting entry point and through the engine that carries the choice.
#[test]
fn scalar_choice_is_the_default_engine_to_the_bit() {
    let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
    let ctx = Ctx::new();
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let reference = MdEngine::new()
        .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap()
        .unwrap();
    assert_eq!(EriKernel::default(), EriKernel::Scalar);
    let selected = packed(&basis, Screening::default(), EriKernel::Scalar);
    assert_eq!(bits(&selected), bits(reference.values()));
    let engine = MdEngine::with_kernel(EriKernel::default());
    assert_eq!(engine.name(), MdEngine::new().name());
    let carried = engine
        .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap()
        .unwrap();
    assert_eq!(bits(carried.values()), bits(reference.values()));
}

/// The engine that carries the matrix choice: its own name, a dense array
/// that is its packed array unpacked, and values only.
#[test]
fn matrix_engine_keeps_the_engine_contract() {
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::with_kernel(EriKernel::Matrix);
    assert_eq!(engine.kernel(), EriKernel::Matrix);
    assert_eq!(engine.name(), "native-md-matrix");
    let screening = Screening::default();
    let dense = engine
        .eri_dense(&ctx, &basis, screening, Derivative::Value)
        .unwrap();
    let packed = engine
        .eri_packed(&ctx, &basis, screening, Derivative::Value)
        .unwrap()
        .unwrap();
    assert!(
        dense
            .iter()
            .zip(packed.full())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(
        engine
            .eri_packed(&ctx, &basis, screening, Derivative::First)
            .is_err()
    );
    assert!(
        engine
            .eri_dense(&ctx, &basis, screening, Derivative::First)
            .is_err()
    );
    // One-electron integrals are the default engine's.
    let overlap = |e: &dyn IntegralEngine| {
        e.one_electron(
            &ctx,
            &water(),
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap()
    };
    assert_eq!(overlap(&engine), overlap(&MdEngine::new()));
}

/// Screening decisions are the default kernel's: on a stretched molecule
/// with the default threshold, exactly the quartets the default build drops
/// are dropped (their slots stay exactly zero in both arrays), and the kept
/// ones agree.
#[test]
fn screening_drops_the_same_quartets() {
    let mol = molecule(&[
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
        ("He", [0.0, 0.0, 14.0]),
    ]);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let screened = Screening::default();
    let old = packed(&basis, screened, EriKernel::Scalar);
    let new = packed(&basis, screened, EriKernel::Matrix);
    assert!(compare(&new, &old).1.is_none());
    let unscreened = packed(&basis, Screening { threshold: 0.0 }, EriKernel::Matrix);
    let mut dropped = 0;
    for ((&o, &n), &full) in old.iter().zip(&new).zip(&unscreened) {
        // A slot the matrix kernel fills when unscreened and the default
        // build leaves at zero was screened out: it must be zero here too.
        if o == 0.0 && full != 0.0 && full.abs() < 1e-13 {
            dropped += 1;
            assert!(n == 0.0 || n.to_bits() == full.to_bits());
        }
        if n == 0.0 && full != 0.0 {
            assert!(
                o == 0.0,
                "the matrix build dropped a quartet the default kept"
            );
        }
    }
    assert!(
        dropped > 0,
        "the molecule was meant to have screened quartets"
    );
}

/// The matrix-form array has the same bits on one thread and on four.
#[test]
fn matrix_array_is_independent_of_the_thread_count() {
    let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
    let build = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| packed(&basis, Screening::default(), EriKernel::Matrix))
    };
    let (one, four) = (build(1), build(4));
    assert!(
        one.iter()
            .zip(&four)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// Hand-built shells through every angular momentum the engine accepts:
/// a generally contracted s family with a zero coefficient, a contracted p
/// family, contracted d and f, and single-primitive shells up to `l = 6`, on
/// three centres, Cartesian and pure. Every family quartet whose angular
/// momenta sum to at most `limit`, and a few of the heaviest classes above
/// it, against `eri_block` on each member quartet.
fn shells(pure: bool) -> Vec<Shell> {
    let make = |l: u32, exponents: &[f64], coefficients: &[f64], at: [f64; 3], atom: usize| {
        let centre = Point::bohr(at[0], at[1], at[2]);
        if pure {
            Shell::new_pure(l, exponents.to_vec(), coefficients, centre, atom)
        } else {
            Shell::new(l, exponents.to_vec(), coefficients, centre, atom)
        }
        .expect("shell")
    };
    let (a, b, c) = ([0.0, 0.1, -0.2], [0.9, -0.4, 1.3], [-1.1, 1.2, 0.3]);
    let s = [38.4, 5.77, 1.24, 0.298, 0.11];
    let p = [9.4, 2.0, 0.55, 0.15];
    vec![
        make(0, &s, &[0.02, 0.14, 0.48, 0.5, 0.0], a, 0),
        make(0, &s, &[-0.01, -0.05, -0.2, 0.3, 0.0], a, 0),
        make(0, &s, &[0.0, 0.0, 0.0, 0.0, 1.0], a, 0),
        make(1, &p, &[0.04, 0.2, 0.5, 0.0], a, 0),
        make(1, &p, &[0.0, 0.0, 0.0, 1.0], a, 0),
        make(2, &[1.9, 0.6, 0.21], &[0.3, 0.5, 0.4], b, 1),
        make(3, &[1.1, 0.4], &[0.6, 0.5], b, 1),
        make(0, &[0.7, 0.2], &[0.4, 0.7], c, 2),
        make(1, &[0.8], &[1.0], c, 2),
        make(4, &[0.9], &[1.0], c, 2),
        make(5, &[0.8], &[1.0], b, 1),
        make(6, &[0.7], &[1.0], c, 2),
    ]
}

fn check_family_quartets(pure: bool, limit: u32, extra: &[[u32; 4]]) -> (usize, f64) {
    let shells = shells(pure);
    let families = families(&shells);
    let nf = families.len();
    let pair_of: Vec<(usize, usize)> = (0..nf).flat_map(|x| (0..=x).map(move |y| (x, y))).collect();
    let pairs: Vec<FamilyPair> = pair_of
        .iter()
        .map(|&(x, y)| FamilyPair::new(&shells, &families[x], &families[y]))
        .collect();
    let matrix: Vec<MatrixPair> = pairs.iter().map(|p| MatrixPair::new(&shells, p)).collect();
    let l_of = |family: usize| shells[families[family][0]].l;
    let mut scratch = MatrixScratch::default();
    let (mut checked, mut worst) = (0, 0.0_f64);
    for (bra, &(fa, fb)) in pair_of.iter().enumerate() {
        for (ket, &(fc, fd)) in pair_of.iter().enumerate() {
            let ls = [l_of(fa), l_of(fb), l_of(fc), l_of(fd)];
            if ls.iter().sum::<u32>() > limit && !extra.contains(&ls) {
                continue;
            }
            // Every member combination, then a subset, so the gathered
            // ket path (not every primitive pair live) is exercised too.
            let all: Vec<(usize, usize)> = (0..pairs[bra].members.len())
                .flat_map(|bm| (0..pairs[ket].members.len()).map(move |km| (bm, km)))
                .collect();
            let last = vec![*all.last().unwrap()];
            for combos in [&all, &last] {
                let mut blocks = Vec::new();
                quartet_into(
                    &matrix[bra],
                    &matrix[ket],
                    combos,
                    &mut scratch,
                    &mut blocks,
                );
                let length = blocks.len() / combos.len();
                for (block, &(bm, km)) in blocks.chunks_exact(length).zip(combos.iter()) {
                    let ((i, j), (k, l)) = (pairs[bra].members[bm], pairs[ket].members[km]);
                    let reference = eri_block(&shells[i], &shells[j], &shells[k], &shells[l]);
                    let (d, failing) = compare(block, &reference);
                    assert!(
                        failing.is_none(),
                        "({i} {j}|{k} {l}), l = {ls:?}, pure = {pure}: differs by {failing:?}"
                    );
                    worst = worst.max(d);
                    checked += 1;
                }
            }
        }
    }
    (checked, worst)
}

#[test]
fn every_class_agrees_on_cartesian_shells() {
    let (checked, worst) = check_family_quartets(false, 8, &[[6, 0, 5, 0], [4, 3, 2, 1]]);
    eprintln!("Cartesian: {checked} shell quartets, max |Δ| = {worst:.2e}");
    assert!(checked > 1000);
}

#[test]
fn every_class_agrees_on_pure_shells() {
    let extra = [
        [6, 6, 0, 0],
        [6, 5, 4, 3],
        [5, 4, 6, 2],
        [6, 0, 6, 0],
        [3, 3, 3, 3],
    ];
    let (checked, worst) = check_family_quartets(true, 9, &extra);
    eprintln!("pure: {checked} shell quartets, max |Δ| = {worst:.2e}");
    assert!(checked > 1000);
}

/// The heaviest class the engine accepts, once: four `l = 6` shells.
#[test]
fn four_i_shells_agree() {
    let (checked, worst) = check_family_quartets(true, 0, &[[6, 6, 6, 6]]);
    eprintln!("(ii|ii): max |Δ| = {worst:.2e}");
    assert!(checked >= 2);
}

/// The integral-direct build with the matrix-form kernel: `J` and `K` agree
/// with the default handle's to rounding, are the same bits on one thread
/// and four, and the default choice returns the handle's own matrices.
#[test]
fn direct_build_takes_the_kernel_choice() {
    let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let mut density = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            #[allow(clippy::cast_precision_loss, reason = "small indices")]
            let value = 0.3 / (1.0 + (i + 2 * j) as f64) - 0.02 * ((i * j) % 5) as f64;
            density.set(i, j, value);
            density.set(j, i, value);
        }
    }
    let default = Direct::new(&ctx, &basis, Screening::default()).unwrap();
    let (j0, k0) = default.coulomb_exchange(&ctx, &density).unwrap();
    let same = default
        .clone()
        .with_kernel(&ctx, EriKernel::Scalar)
        .unwrap();
    let (j1, k1) = same.coulomb_exchange(&ctx, &density).unwrap();
    assert_eq!((&j0, &k0), (&j1, &k1));

    let matrix = default
        .clone()
        .with_kernel(&ctx, EriKernel::Matrix)
        .unwrap();
    assert!(matrix.held_bytes() > default.held_bytes());
    let build = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| matrix.coulomb_exchange(&ctx, &density).unwrap())
    };
    let ((j2, k2), (j3, k3)) = (build(1), build(4));
    assert_eq!((&j2, &k2), (&j3, &k3));
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            worst = worst.max((j2.get(i, j) - j0.get(i, j)).abs());
            worst = worst.max((k2.get(i, j) - k0.get(i, j)).abs());
        }
    }
    eprintln!("direct J/K: max |Δ| = {worst:.2e}");
    assert!(worst < 1e-10, "J/K differ by {worst:e}");
}

/// The matrix-form kernel is refused on an attenuated handle.
#[test]
fn attenuated_handle_refuses_the_matrix_kernel() {
    let basis = BasisSet::build("STO-3G", &water()).expect("basis");
    let ctx = Ctx::new();
    let handle = Direct::with_interaction(
        &ctx,
        &basis,
        Screening::default(),
        Interaction::LongRange(0.3),
    )
    .unwrap();
    assert!(handle.clone().with_kernel(&ctx, EriKernel::Scalar).is_ok());
    assert!(matches!(
        handle.with_kernel(&ctx, EriKernel::Matrix),
        Err(QError::Unsupported { .. })
    ));
}
