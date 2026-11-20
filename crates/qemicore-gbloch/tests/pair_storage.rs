//! One fitted tensor for each set of k-pairs related by transposition and
//! time reversal: the tensors rebuilt from the kept ones are those of the
//! fit that stores every pair to rounding, the states and energies built on
//! them agree to rounding, and the default storage is untouched.

mod common;

use std::time::Instant;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::fitting::{self, Fitted, Pairs};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::{
    C, Cell, ExchangeContraction, KPoints, Occupations, PairStorage, Settings, mp2, overlap, rhf,
};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    }
}

fn unique(settings: Settings) -> Settings {
    Settings {
        pair_storage: PairStorage::Unique,
        ..settings
    }
}

fn code<T>(result: qemicore_common::Result<T>) -> (String, String) {
    let error = result.err().expect("a refusal");
    (error.code().to_string(), error.to_string())
}

fn bits(values: &[C]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

fn largest(a: &[C], b: &[C]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
        .fold(0.0, f64::max)
}

/// Largest element difference between the tensors two fits give for every
/// pair, and the number of pairs whose tensors are the same bits.
fn compare(every: &Fitted, other: &Fitted, nk: usize) -> (f64, usize) {
    let (mut worst, mut same) = (0.0_f64, 0);
    for ki in 0..nk {
        for kj in 0..nk {
            let reference = every.block(ki, kj).expect("stored");
            let rebuilt = other.tensor(ki, kj).expect("held");
            worst = worst.max(largest(reference, &rebuilt));
            same += usize::from(bits(reference) == bits(&rebuilt));
        }
    }
    (worst, same)
}

/// The triclinic H2 + He cell on a 3×1×1 mesh: two points that are each
/// other's inverses, so all four relations occur.
#[test]
#[allow(clippy::too_many_lines)] // Two fits, and everything that is read from them.
fn the_rebuilt_tensors_are_those_of_the_full_fit_to_rounding() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let settings = loose();
    assert_eq!(Settings::default().pair_storage, PairStorage::Every);
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let (nk, n) = (kpoints.len(), cell.basis().n_functions());
    let naux = cell.auxiliary().n_functions();

    let start = Instant::now();
    let every = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let every_time = start.elapsed();
    let start = Instant::now();
    let lean = fitting::run(&ctx, &cell, &kpoints, &one, &unique(settings)).expect("fit");
    let lean_time = start.elapsed();
    // Once more, so that neither timing is the first fit of the process.
    let start = Instant::now();
    let again = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let every_time = every_time.min(start.elapsed());
    assert_eq!(
        bits(again.block(1, 2).expect("stored")),
        bits(every.block(1, 2).expect("stored"))
    );
    assert_eq!(every.storage(), PairStorage::Every);
    assert_eq!(lean.storage(), PairStorage::Unique);
    assert_eq!((every.pairs(), lean.pairs()), (Pairs::All, Pairs::All));

    // Γ, k and −k: {(0,0)}, {(1,1),(2,2)}, {(1,2),(2,1)} and the four pairs
    // of Γ with ±k.
    assert_eq!((every.stored_pairs(), lean.stored_pairs()), (9, 4));
    let per_pair = 16 * (naux as u64 + 1) * (n * n) as u64;
    assert_eq!(every.tensor_bytes, 9 * per_pair);
    assert_eq!(lean.tensor_bytes, 4 * per_pair);
    let count = |pairs, storage| fitting::stored_pairs(&kpoints, pairs, storage).expect("count");
    assert_eq!(count(Pairs::All, PairStorage::Every), 9);
    assert_eq!(count(Pairs::All, PairStorage::Unique), 4);
    assert_eq!(count(Pairs::Diagonal, PairStorage::Every), 3);
    assert_eq!(count(Pairs::Diagonal, PairStorage::Unique), 2);
    assert_eq!(
        fitting::stored_bytes(&kpoints, Pairs::All, PairStorage::Unique, naux, n).expect("bytes"),
        lean.tensor_bytes
    );
    assert_eq!(
        fitting::stored_bytes(&kpoints, Pairs::All, PairStorage::Every, naux, n).expect("bytes"),
        every.tensor_bytes
    );

    // Reading through `tensor` is reading `block` on the default storage.
    for ki in 0..nk {
        for kj in 0..nk {
            let block = every.block(ki, kj).expect("stored");
            let tensor = every.tensor(ki, kj).expect("stored");
            assert!(matches!(tensor, std::borrow::Cow::Borrowed(_)));
            assert_eq!(bits(block), bits(&tensor));
        }
    }

    let (worst, same) = compare(&every, &lean, nk);
    assert!(worst < 1e-10, "largest element difference {worst:e}");
    // What the stored partner of the default storage is against the
    // conjugate transpose of its pair: equal to rounding, not in bits.
    let (mut partner, mut partner_same) = (0.0_f64, 0);
    for ki in 0..nk {
        for kj in 0..nk {
            let (forward, backward) = (
                every.block(ki, kj).expect("stored"),
                every.block(kj, ki).expect("stored"),
            );
            let mut adjoint = vec![C::ZERO; forward.len()];
            for (target, source) in adjoint
                .chunks_exact_mut(n * n)
                .zip(forward.chunks_exact(n * n))
            {
                for mu in 0..n {
                    for nu in 0..n {
                        target[mu * n + nu] = source[nu * n + mu].conj();
                    }
                }
            }
            partner = partner.max(largest(backward, &adjoint));
            partner_same += usize::from(bits(backward) == bits(&adjoint));
        }
    }
    assert!(partner < 1e-10, "{partner:e}");
    println!(
        "3×1×1, STO-3G: stored tensors 9 → 4 ({} → {} bytes), fit {:.3} s → {:.3} s; rebuilt \
         against stored: largest difference {worst:e}, {same} of 9 pairs the same bits; the \
         default's (kj,ki) against the adjoint of its (ki,kj): {partner:e}, {partner_same} of 9 \
         the same bits",
        every.tensor_bytes,
        lean.tensor_bytes,
        every_time.as_secs_f64(),
        lean_time.as_secs_f64(),
    );

    // The nuclear attraction, the retained counts and the estimates.
    for (a, b) in every.nuclear.iter().zip(&lean.nuclear) {
        assert!(largest(a.as_slice(), b.as_slice()) < 1e-10);
    }
    assert_eq!(every.rank, lean.rank);
    assert_eq!(lean.rank[1], lean.rank[2]);
    assert_eq!(
        every.metric_asymmetry.to_bits(),
        lean.metric_asymmetry.to_bits()
    );
    assert_eq!(
        every.reciprocal_tail.to_bits(),
        lean.reciprocal_tail.to_bits()
    );

    // A pair held through a related one is not borrowed, and says how to
    // read it; a kept pair is.
    let borrowed = (0..nk * nk)
        .filter(|&kp| lean.block(kp / nk, kp % nk).is_ok())
        .count();
    assert_eq!(borrowed, 4);
    let refused = (0..nk * nk)
        .map(|kp| (kp / nk, kp % nk))
        .find(|&(ki, kj)| lean.block(ki, kj).is_err())
        .expect("a rebuilt pair");
    let (kind, message) = code(lean.block(refused.0, refused.1));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("Fitted::tensor"), "{message}");
    assert_eq!(code(lean.tensor(nk, 0)).0, "INVALID_INPUT");
    assert_eq!(code(lean.block(0, nk)).0, "INVALID_INPUT");

    // The diagonal pairs alone: (k, k) and (−k, −k) are one tensor.
    let diagonal = fitting::run_pairs(
        &ctx,
        &cell,
        &kpoints,
        &one,
        &unique(settings),
        Pairs::Diagonal,
    )
    .expect("diagonal fit");
    assert_eq!(diagonal.stored_pairs(), 2);
    assert_eq!(diagonal.tensor_bytes, 2 * per_pair);
    for k in 0..nk {
        let reference = every.block(k, k).expect("stored");
        assert!(largest(reference, &diagonal.tensor(k, k).expect("held")) < 1e-10);
        // The same kept tensors in either set of pairs, bit for bit.
        assert_eq!(
            bits(&diagonal.tensor(k, k).expect("held")),
            bits(&lean.tensor(k, k).expect("held"))
        );
    }
    let (kind, message) = code(diagonal.tensor(0, 1));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("was not built"), "{message}");
    let (kind, _) = code(rhf::solve(
        &ctx,
        &cell,
        &kpoints,
        &one,
        &diagonal,
        &unique(settings),
    ));
    assert_eq!(kind, "INVALID_INPUT");
}

/// Hartree–Fock with either exchange contraction and MP2 on the 3×1×1 mesh:
/// the energies of the two storages agree to rounding, and the lean one is
/// the same bits on one, two and eight threads.
#[test]
fn hartree_fock_and_mp2_agree_between_the_storages() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let run = |settings: Settings| {
        let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
        let correlated = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
        (state, correlated.energy_correlation)
    };
    let (reference, reference_mp2) = run(loose());
    let (lean, lean_mp2) = run(unique(loose()));
    assert!(reference.converged && lean.converged);
    let hf = (lean.energy_total - reference.energy_total).abs();
    let exchange = (lean.energy_exchange - reference.energy_exchange).abs();
    let correlation = (lean_mp2 - reference_mp2).abs();
    println!(
        "RHF 3×1×1: E = {:.12}, |ΔE| = {hf:e}, |ΔE_K| = {exchange:e}; MP2 E_c = \
         {reference_mp2:.12}, |ΔE_c| = {correlation:e}",
        reference.energy_total
    );
    assert!(hf < 1e-10 && exchange < 1e-10 && correlation < 1e-10);

    let (orbitals, _) = run(Settings {
        exchange_contraction: ExchangeContraction::Orbitals,
        ..unique(loose())
    });
    let contracted = (orbitals.energy_total - reference.energy_total).abs();
    println!("RHF 3×1×1, orbital contraction on the lean storage: |ΔE| = {contracted:e}");
    assert!(contracted < 1e-10);

    let threaded = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(unique(loose())))
    };
    let (one, one_mp2) = threaded(1);
    for threads in [2, 8] {
        let (many, many_mp2) = threaded(threads);
        assert_eq!(one.energy_total.to_bits(), many.energy_total.to_bits());
        assert_eq!(one.history.len(), many.history.len());
        assert_eq!(one_mp2.to_bits(), many_mp2.to_bits());
        for (a, b) in one.fock.iter().zip(&many.fock) {
            assert_eq!(bits(a.as_slice()), bits(b.as_slice()), "{threads} threads");
        }
    }
    assert_eq!(one.energy_total.to_bits(), lean.energy_total.to_bits());
}

/// H2 in a cube on a 2×2×2 mesh, where every point is its own inverse and
/// the tensors are real: 36 of 64 tensors are kept.
#[test]
fn a_mesh_of_self_inverse_points_keeps_the_upper_triangle() {
    let ctx = Ctx::new();
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let crystal = crystal(cube(6.0), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 2, 2])).expect("mesh");
    let settings = loose();
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let start = Instant::now();
    let every = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let every_time = start.elapsed();
    let start = Instant::now();
    let lean = fitting::run(&ctx, &cell, &kpoints, &one, &unique(settings)).expect("fit");
    let lean_time = start.elapsed();
    assert_eq!((every.stored_pairs(), lean.stored_pairs()), (64, 36));
    assert_eq!(every.tensor_bytes * 36, lean.tensor_bytes * 64);
    let (worst, same) = compare(&every, &lean, kpoints.len());
    assert!(worst < 1e-10, "{worst:e}");
    let a = rhf::solve(&ctx, &cell, &kpoints, &one, &every, &settings).expect("RHF");
    let b = rhf::solve(&ctx, &cell, &kpoints, &one, &lean, &unique(settings)).expect("RHF");
    let difference = (a.energy_total - b.energy_total).abs();
    println!(
        "H2 6-31G 2×2×2: tensors 64 → 36 ({} → {} bytes), fit {:.3} s → {:.3} s, largest \
         element difference {worst:e} ({same} of 64 pairs the same bits), |ΔE| = {difference:e}",
        every.tensor_bytes,
        lean.tensor_bytes,
        every_time.as_secs_f64(),
        lean_time.as_secs_f64(),
    );
    assert!(difference < 1e-10);
}

/// A metallic hydrogen chain in 6-31G on a 1×1×4 mesh with Fermi–Dirac
/// smearing: Γ and the zone boundary are their own inverses, the two
/// interior points each other's. 16 tensors become 7.
#[test]
fn a_smeared_chain_agrees_between_the_storages() {
    let ctx = Ctx::new();
    let crystal = crystal(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]],
        &[(1, [0.2, 0.3, 0.1])],
    );
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, 4])).expect("mesh");
    let settings = Settings {
        occupations: Occupations::FermiDirac { width: 0.02 },
        ..loose()
    };
    assert_eq!(
        fitting::stored_pairs(&kpoints, Pairs::All, PairStorage::Unique).expect("count"),
        7
    );
    let a = rhf::run(&ctx, &cell, &kpoints, &settings).expect("RHF");
    let b = rhf::run(&ctx, &cell, &kpoints, &unique(settings)).expect("RHF");
    assert!(a.converged && b.converged);
    let difference = (a.energy_total - b.energy_total).abs();
    let free = (a.smearing.as_ref().expect("smeared").energy_free
        - b.smearing.as_ref().expect("smeared").energy_free)
        .abs();
    println!("H chain 6-31G 1×1×4, smeared: |ΔE| = {difference:e}, |ΔF| = {free:e}");
    assert!(difference < 1e-9 && free < 1e-9);
}

/// Kohn–Sham on the 3×1×1 mesh: a pure functional on the diagonal pairs
/// (two tensors of three) and a hybrid on every pair (four of nine).
#[test]
fn kohn_sham_agrees_between_the_storages() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        value_threshold: 1e-8,
        ..KsSettings::default()
    };
    let settings = Settings {
        convergence: 1e-8,
        ..loose()
    };
    let pure = rks::run(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("PBE");
    let lean = rks::run(&ctx, &cell, &kpoints, &Pbe, &unique(settings), &ks).expect("PBE");
    let pbe = (pure.state.energy_total - lean.state.energy_total).abs();
    let hybrid = rks::run(&ctx, &cell, &kpoints, &Pbe0, &settings, &ks).expect("PBE0");
    let lean = rks::run(&ctx, &cell, &kpoints, &Pbe0, &unique(settings), &ks).expect("PBE0");
    let pbe0 = (hybrid.state.energy_total - lean.state.energy_total).abs();
    println!("3×1×1 Kohn–Sham: PBE |ΔE| = {pbe:e}, PBE0 |ΔE| = {pbe0:e}");
    assert!(pbe < 1e-9 && pbe0 < 1e-9);
}
