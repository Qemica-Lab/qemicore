//! The range-separated fit against the compensated one: the same lattice
//! sums cut differently, so the tensors, the nuclear attraction and every
//! energy built on them agree within the truncation both report, closer as
//! the cutoffs are tightened, and the default fit is untouched.
//!
//! One case is compared with another program: an H₂ molecule in a 6-bohr
//! cubic cell, STO-3G over the JK fitting set on a 2×2×2 mesh, against
//! PySCF's range-separated fit (`pyscf.pbc.df.RSDF`). The reference numbers
//! are one-time output of PySCF 2.13.0 (2026-11-17) from the script of
//! `tests/fixtures/gaussian-finite-size/README.md` with `df.GDF` replaced by
//! `df.RSDF` (its defaults: ω = 0.3 for the three-centre integrals, 0.4 for
//! the metric). No test runs Python.

mod common;

use std::time::Instant;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::fitting::{self, Fitted, Pairs};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{self, Spin};
use qemicore_gbloch::{
    C, Cell, ExchangeContraction, FitScheme, KPoints, PairStorage, Settings, mp2, overlap, rhf,
};

fn at(threshold: f64, fit: FitScheme) -> Settings {
    Settings {
        pair_threshold: threshold,
        short_range_threshold: threshold,
        reciprocal_threshold: threshold * 1e-2,
        convergence: 1e-9,
        fit,
        ..Settings::default()
    }
}

fn separated(omega: f64) -> FitScheme {
    FitScheme::RangeSeparated { omega }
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

/// Largest difference between the fitted integrals `(μν|λσ)` of the pair
/// `(ki, kj)` two fits give: independent of the order of the fitting index.
fn integrals(a: &Fitted, b: &Fitted, ki: usize, kj: usize) -> f64 {
    let n = a.functions();
    let gram = |fit: &Fitted| {
        let block = fit.tensor(ki, kj).expect("held");
        let mut out = vec![C::ZERO; n * n * n * n];
        for slab in block.chunks_exact(n * n) {
            for (x, &left) in slab.iter().enumerate() {
                for (y, &right) in slab.iter().enumerate() {
                    out[x * n * n + y] += left.conj() * right;
                }
            }
        }
        out
    };
    largest(&gram(a), &gram(b))
}

/// Largest differences of the fitted integrals, of the tensors element by
/// element and of the nuclear attraction between two fits of every pair.
fn differences(a: &Fitted, b: &Fitted, nk: usize) -> (f64, f64, f64) {
    let (mut fitted, mut tensor, mut nuclear) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ki in 0..nk {
        nuclear = nuclear.max(largest(a.nuclear[ki].as_slice(), b.nuclear[ki].as_slice()));
        for kj in 0..nk {
            fitted = fitted.max(integrals(a, b, ki, kj));
            tensor = tensor.max(largest(
                a.block(ki, kj).expect("stored"),
                b.block(ki, kj).expect("stored"),
            ));
        }
    }
    (fitted, tensor, nuclear)
}

fn code<T>(result: qemicore_common::Result<T>) -> (String, String) {
    let error = result.err().expect("a refusal");
    (error.code().to_string(), error.to_string())
}

/// The default is the compensated fit and reports no separation; the
/// range-separation parameter is checked like every other control.
#[test]
fn the_default_fit_is_the_compensated_one() {
    assert_eq!(Settings::default().fit, FitScheme::Compensated);
    assert_eq!(
        FitScheme::range_separated(),
        separated(FitScheme::DEFAULT_OMEGA)
    );
    for omega in [0.05, 3.5, f64::NAN] {
        let (kind, message) = code(at(1e-6, separated(omega)).validate());
        assert_eq!(kind, "INVALID_INPUT");
        assert!(message.contains("fit.omega"), "{message}");
    }
    at(1e-6, FitScheme::range_separated())
        .validate()
        .expect("in range");
    // The cutoff of the reciprocal sum follows ω² as it follows η.
    let compensated = Settings {
        eta: 0.36,
        ..Settings::default()
    };
    let ranged = Settings {
        fit: separated(0.6),
        ..Settings::default()
    };
    assert!((compensated.reciprocal_cutoff() - ranged.reciprocal_cutoff()).abs() < 1e-12);

    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("mesh");
    let settings = at(1e-5, FitScheme::Compensated);
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fit = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    assert!(fit.separation.is_none());
}

/// The triclinic H2 + He cell on a 2×1×1 mesh: the fitted integrals, the
/// tensors and the nuclear attraction of the range-separated fit approach
/// those of a tightly converged compensated fit as its thresholds are
/// tightened, a decade and more for every two decades of threshold, and do
/// not depend on ω beyond that: with every primitive compact (ω = 0.4), with
/// the diffuse orbital pairs and auxiliary primitives in reciprocal space
/// alone (0.6) and with a third of the auxiliary primitives there (1.0).
#[test]
fn the_separated_fit_approaches_the_compensated_one_as_its_cutoffs_tighten() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let nk = kpoints.len();
    let tight = at(1e-11, FitScheme::Compensated);
    let one = overlap::run(&ctx, &cell, &kpoints, &tight).expect("overlap");
    let reference = fitting::run(&ctx, &cell, &kpoints, &one, &tight).expect("fit");

    let run = |omega: f64, threshold: f64| {
        let settings = at(threshold, separated(omega));
        let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
        let fit = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        assert_eq!(fit.rank, reference.rank);
        let (fitted, tensor, nuclear) = differences(&fit, &reference, nk);
        let separation = fit.separation.expect("separated");
        println!(
            "ω {omega}, thresholds {threshold:e}: |Δ(μν|λσ)| {fitted:e}, |ΔB| {tensor:e}, |ΔV| \
             {nuclear:e}; estimate {:e}; real-space cutoff {:.2} Bohr, plane-wave cutoff {:.2} \
             ({} vectors), {} compact and {} diffuse auxiliary primitives, bound {:e} + {:e}",
            fit.coulomb_estimate(),
            separation.real_space_cutoff,
            separation.plane_wave_cutoff,
            fit.reciprocal_vectors,
            separation.compact_primitives,
            separation.diffuse_primitives,
            separation.bound.short_range,
            separation.bound.long_range,
        );
        assert!((separation.omega - omega).abs() < 1e-15);
        (fitted, tensor, nuclear, fit)
    };

    let mut previous = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    for threshold in [1e-5, 1e-7, 1e-9] {
        let (fitted, tensor, nuclear, fit) = run(0.6, threshold);
        assert!(
            fitted < 0.1 * previous.0,
            "{fitted:e} after {:e}",
            previous.0
        );
        assert!(
            tensor < 0.1 * previous.1,
            "{tensor:e} after {:e}",
            previous.1
        );
        assert!(
            nuclear < 0.1 * previous.2,
            "{nuclear:e} after {:e}",
            previous.2
        );
        // The lattice-sum estimate the fit reports covers what it left out.
        assert!(fitted < 10.0 * fit.coulomb_estimate());
        assert!(fitted < 3.0 * threshold && nuclear < 20.0 * threshold);
        previous = (fitted, tensor, nuclear);
    }
    let (all_compact, mixed) = (run(0.4, 1e-7), run(1.0, 1e-7));
    for (fitted, _, nuclear, _) in [&all_compact, &mixed] {
        assert!(*fitted < 3e-6 && *nuclear < 2e-5, "{fitted:e} {nuclear:e}");
    }
    let all_compact = all_compact.3.separation.expect("separated");
    let mixed = mixed.3.separation.expect("separated");
    assert_eq!(all_compact.diffuse_primitives, 0);
    assert!(mixed.diffuse_primitives > 0 && mixed.compact_primitives > 0);
    assert!(mixed.real_space_cutoff < all_compact.real_space_cutoff);
    assert!(mixed.plane_wave_cutoff > all_compact.plane_wave_cutoff);
}

/// The a-priori bound: it falls with either cutoff, each part depends on its
/// own cutoff only, and it reproduces its two closed forms.
#[test]
fn the_bound_follows_the_cutoffs() {
    use qemicore_tensor::special::erfc;
    let bound = |r: f64, k: f64| fitting::separation_bound(0.6, r, k, 100.0);
    let reference = bound(10.0, 5.0);
    assert!(bound(12.0, 5.0).short_range < 0.1 * reference.short_range);
    assert!(bound(10.0, 6.0).long_range < 0.1 * reference.long_range);
    assert_eq!(
        bound(12.0, 5.0).long_range.to_bits(),
        reference.long_range.to_bits()
    );
    assert_eq!(
        bound(10.0, 6.0).short_range.to_bits(),
        reference.short_range.to_bits()
    );
    assert_eq!(
        reference.total().to_bits(),
        (reference.short_range + reference.long_range).to_bits()
    );
    // (4π/Ω) ∫_R^∞ d erfc(sd) dd by the midpoint rule, s = ω/√3.
    let s = 0.6 / 3.0_f64.sqrt();
    let (steps, upper) = (200_000_u32, 40.0);
    let h = (upper - 10.0) / f64::from(steps);
    let mut integral = 0.0;
    for n in 0..steps {
        let d = 10.0 + (f64::from(n) + 0.5) * h;
        integral += d * erfc(s * d) * h;
    }
    let expected = 4.0 * std::f64::consts::PI / 100.0 * integral;
    assert!((reference.short_range - expected).abs() < 1e-6 * expected);
    let long = 2.0 * 0.6 / std::f64::consts::PI.sqrt() * erfc(5.0 / 1.2);
    assert!((reference.long_range - long).abs() < 1e-14 * long);
}

/// Hartree–Fock and MP2 on the 2×1×1 mesh of the triclinic cell: the
/// energies on the two fits differ by the truncation of the fits, less as
/// the thresholds are tightened.
#[test]
fn hartree_fock_and_mp2_agree_between_the_fits() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let run = |settings: Settings| {
        let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
        let correlated = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
        (
            state.energy_total,
            correlated.energy_correlation,
            fitted.coulomb_estimate(),
        )
    };
    let mut previous = f64::INFINITY;
    for threshold in [1e-5, 1e-7] {
        let (old, old_mp2, old_estimate) = run(at(threshold, FitScheme::Compensated));
        let (new, new_mp2, estimate) = run(at(threshold, FitScheme::range_separated()));
        let (hf, correlation) = ((new - old).abs(), (new_mp2 - old_mp2).abs());
        println!(
            "RHF 2×1×1, thresholds {threshold:e}: E = {old:.12}, |ΔE| = {hf:e}; MP2 E_c = \
             {old_mp2:.12}, |ΔE_c| = {correlation:e}; estimates {old_estimate:e} and {estimate:e}"
        );
        // Fit-error level: within the lattice-sum estimates of the two fits
        // times the handful of integrals an energy of this cell sums.
        assert!(hf < 20.0 * (estimate + old_estimate), "{hf:e}");
        assert!(correlation < estimate + old_estimate, "{correlation:e}");
        assert!(hf < 0.1 * previous, "{hf:e} after {previous:e}");
        previous = hf;
    }
    // The orbital contraction of the exchange reads the same tensors.
    let (density, _, _) = run(at(1e-5, FitScheme::range_separated()));
    let (orbitals, _, _) = run(Settings {
        exchange_contraction: ExchangeContraction::Orbitals,
        ..at(1e-5, FitScheme::range_separated())
    });
    assert!((density - orbitals).abs() < 1e-10);
}

/// One each of the other cycles that read the fitted tensors: unrestricted
/// Hartree–Fock on a hydrogen chain with one unpaired electron per cell, PBE
/// (the diagonal pairs only) and PBE0 on the triclinic cell.
#[test]
fn the_other_cycles_agree_between_the_fits() {
    let ctx = Ctx::new();
    let chain = crystal(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]],
        &[(1, [0.2, 0.3, 0.1])],
    );
    let radical = Cell::open(&ctx, &chain, 0, "6-31G", JKFIT).expect("cell");
    let line = KPoints::new(&ctx, &radical, mesh([1, 1, 2])).expect("mesh");
    let closed = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &closed, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        value_threshold: 1e-8,
        ..KsSettings::default()
    };
    let energies = |settings: Settings| {
        let settings = Settings {
            convergence: 1e-8,
            ..settings
        };
        let uhf = uhf::run(&ctx, &radical, &line, &settings, Spin::fixed(1)).expect("UHF");
        let pbe = rks::run(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("PBE");
        let pbe0 = rks::run(&ctx, &cell, &kpoints, &Pbe0, &settings, &ks).expect("PBE0");
        assert!((uhf.moment - 1.0).abs() < 1e-9);
        [
            uhf.energy_total,
            pbe.state.energy_total,
            pbe0.state.energy_total,
        ]
    };
    let mut previous = [f64::INFINITY; 3];
    for (threshold, limit) in [(1e-5, 2e-4), (1e-7, 2e-6)] {
        let old = energies(at(threshold, FitScheme::Compensated));
        let new = energies(at(threshold, FitScheme::range_separated()));
        let difference = [0, 1, 2].map(|n| (new[n] - old[n]).abs());
        println!(
            "thresholds {threshold:e}: UHF {:.10} |ΔE| {:e}; PBE {:.10} |ΔE| {:e}; PBE0 {:.10} \
             |ΔE| {:e}",
            old[0], difference[0], old[1], difference[1], old[2], difference[2]
        );
        for n in 0..3 {
            assert!(difference[n] < limit, "{n}: {:e}", difference[n]);
            assert!(
                difference[n] < 0.1 * previous[n],
                "{n}: {:e}",
                difference[n]
            );
        }
        previous = difference;
    }
}

/// The range-separated fit with the other options of the fit: the diagonal
/// pairs alone are the bits of the full fit, the symmetry-unique storage
/// rebuilds the stored tensors to rounding, and the result is the same bits
/// on one, two and eight threads.
#[test]
fn the_separated_fit_keeps_the_promises_of_the_fit() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let nk = kpoints.len();
    let settings = at(1e-6, FitScheme::range_separated());
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fit = |settings: &Settings, pairs: Pairs| {
        fitting::run_pairs(&ctx, &cell, &kpoints, &one, settings, pairs).expect("fit")
    };
    let every = fit(&settings, Pairs::All);

    let diagonal = fit(&settings, Pairs::Diagonal);
    for k in 0..nk {
        assert_eq!(
            bits(diagonal.block(k, k).expect("held")),
            bits(every.block(k, k).expect("held"))
        );
        assert_eq!(
            bits(diagonal.nuclear[k].as_slice()),
            bits(every.nuclear[k].as_slice())
        );
    }
    assert_eq!(diagonal.rank, every.rank);
    assert_eq!(code(diagonal.block(0, 1)).0, "INVALID_INPUT");

    let lean = fit(
        &Settings {
            pair_storage: PairStorage::Unique,
            ..settings
        },
        Pairs::All,
    );
    assert_eq!((every.stored_pairs(), lean.stored_pairs()), (9, 4));
    let mut worst = 0.0_f64;
    for ki in 0..nk {
        for kj in 0..nk {
            worst = worst.max(integrals(&every, &lean, ki, kj));
        }
        assert!(largest(every.nuclear[ki].as_slice(), lean.nuclear[ki].as_slice()) < 1e-10);
    }
    println!(
        "range-separated, 3×1×1: integrals of the rebuilt against the stored tensors {worst:e}"
    );
    assert!(worst < 1e-10, "{worst:e}");
    // The fitting index of a transfer and of its opposite need not be in
    // the same order in the two storages, so the tensors are compared
    // through their integrals above and through the energies that pair
    // tensors of different k-pairs here.
    let energies = |fitted: &Fitted, settings: &Settings| {
        let state = rhf::solve(&ctx, &cell, &kpoints, &one, fitted, settings).expect("RHF");
        let correlated = mp2::run(&ctx, &kpoints, fitted, &state).expect("MP2");
        (state.energy_total, correlated.energy_correlation)
    };
    let (hf, correlation) = energies(&every, &settings);
    let (lean_hf, lean_correlation) = energies(
        &lean,
        &Settings {
            pair_storage: PairStorage::Unique,
            ..settings
        },
    );
    println!(
        "range-separated, 3×1×1, unique storage: |ΔE| {:e}, |ΔE_c| {:e}",
        (hf - lean_hf).abs(),
        (correlation - lean_correlation).abs()
    );
    assert!((hf - lean_hf).abs() < 1e-9 && (correlation - lean_correlation).abs() < 1e-9);

    let threaded = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| fit(&settings, Pairs::All))
    };
    let single = threaded(1);
    for threads in [2, 8] {
        let many = threaded(threads);
        for ki in 0..nk {
            assert_eq!(
                bits(single.nuclear[ki].as_slice()),
                bits(many.nuclear[ki].as_slice())
            );
            for kj in 0..nk {
                assert_eq!(
                    bits(single.block(ki, kj).expect("stored")),
                    bits(many.block(ki, kj).expect("stored")),
                    "{threads} threads"
                );
            }
        }
        assert_eq!(single.separation, many.separation);
        assert_eq!(
            single.coulomb_estimate().to_bits(),
            many.coulomb_estimate().to_bits()
        );
    }
    assert_eq!(
        bits(single.block(1, 2).expect("stored")),
        bits(every.block(1, 2).expect("stored"))
    );
}

/// PySCF 2.13.0, `pbc.df.RSDF`, H2 in a 6-bohr cube, STO-3G over
/// def2-universal-jkfit, 2×2×2, `exxdiv = "ewald"`: `(E_HF, E_corr)` per
/// cell. Its compensated fit (`df.GDF`) gives −1.120381827069 and the same
/// correlation energy.
const PYSCF_RSDF: (f64, f64) = (-1.120_381_827_059, -0.013_155_444_031);

#[test]
fn the_separated_fit_reproduces_the_range_separated_fit_of_another_program() {
    let ctx = Ctx::new();
    let atoms = [(1, [1.5, 1.5, 1.5]), (1, [1.5, 1.5, 2.9])];
    let crystal = crystal(cube(6.0), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 2, 2])).expect("mesh");
    let settings = Settings {
        convergence: 1e-9,
        fit: FitScheme::range_separated(),
        ..Settings::default()
    };
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
    let result = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
    println!(
        "2x2x2, range-separated: HF {:.12} (PySCF RSDF {:+.2e}), E2 {:.12} ({:+.2e})",
        state.energy_total,
        state.energy_total - PYSCF_RSDF.0,
        result.energy_correlation,
        result.energy_correlation - PYSCF_RSDF.1,
    );
    // The tolerances the compensated fit is held to against PySCF's
    // compensated fit in tests/finite_size.rs.
    assert!((state.energy_total - PYSCF_RSDF.0).abs() < 1e-8);
    assert!((result.energy_correlation - PYSCF_RSDF.1).abs() < 1e-9);
}

/// One-off measurement of the fit time of both schemes (release build):
/// `cargo test --release --test range_separated -- --ignored --nocapture`,
/// on one thread unless `ROW41_THREADS` says otherwise. The compensated fit
/// of the LiH cells takes over a minute on one core.
#[test]
#[ignore = "a measurement, not a check"]
#[allow(clippy::too_many_lines)] // Five cells, both schemes, six values of ω.
fn measure() {
    let ctx = Ctx::new();
    let h2 = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let chain = [(1, [0.2, 0.3, 0.1])];
    let (rock, lih_atoms) = lih(7.6);
    let cases: Vec<(&str, qemicore_pbc::Crystal, &str, [u32; 3])> = vec![
        (
            "H2+He STO-3G 2x2x2",
            crystal(SKEW, &h2_he()),
            "STO-3G",
            [2, 2, 2],
        ),
        (
            "H2 6-31G 2x2x2",
            crystal(cube(6.0), &h2),
            "6-31G",
            [2, 2, 2],
        ),
        (
            "H chain 6-31G 1x1x4",
            crystal([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]], &chain),
            "6-31G",
            [1, 1, 4],
        ),
        (
            "LiH STO-3G 1x1x1",
            crystal(rock, &lih_atoms),
            "STO-3G",
            [1, 1, 1],
        ),
        (
            "LiH STO-3G 2x2x2",
            crystal(rock, &lih_atoms),
            "STO-3G",
            [2, 2, 2],
        ),
    ];
    let threads = std::env::var("ROW41_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    println!("threads {threads}");
    for (name, crystal, basis, divisions) in &cases {
        let cell = if name.contains("chain") {
            Cell::open(&ctx, crystal, 0, basis, JKFIT).expect("cell")
        } else {
            Cell::new(&ctx, crystal, 0, basis, JKFIT).expect("cell")
        };
        let kpoints = KPoints::new(&ctx, &cell, mesh(*divisions)).expect("mesh");
        let nk = kpoints.len();
        let base = Settings::default();
        let one = overlap::run(&ctx, &cell, &kpoints, &base).expect("overlap");
        let timed = |settings: &Settings| {
            let mut best = f64::INFINITY;
            let mut fit = None;
            for _ in 0..2 {
                let start = Instant::now();
                fit =
                    Some(pool.install(|| {
                        fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit")
                    }));
                best = best.min(start.elapsed().as_secs_f64());
            }
            (fit.expect("fit"), best)
        };
        let (old, old_time) = timed(&base);
        let work = |fit: &Fitted, factor: u64| {
            factor
                * 16
                * (nk as u64)
                * (fit.auxiliary_functions as u64 + 1)
                * fit.reciprocal_vectors as u64
        };
        println!(
            "{name}: compensated {old_time:.3} s, {} reciprocal vectors, tensors {} bytes, \
             weights {} bytes, estimate {:e}",
            old.reciprocal_vectors,
            old.tensor_bytes,
            work(&old, 1),
            old.coulomb_estimate()
        );
        for omega in [0.4, 0.5, 0.6, 0.7, 0.8, 1.0] {
            let settings = Settings {
                fit: separated(omega),
                ..base
            };
            let (new, time) = timed(&settings);
            let (mut worst, mut nuclear) = (0.0_f64, 0.0_f64);
            for ki in 0..nk {
                nuclear = nuclear.max(largest(
                    new.nuclear[ki].as_slice(),
                    old.nuclear[ki].as_slice(),
                ));
                worst = worst.max(integrals(&new, &old, ki, (ki + 1) % nk));
            }
            let separation = new.separation.expect("separated");
            println!(
                "    ω {omega}: {time:.3} s ({:.2}x), {} vectors, weights {} bytes, reach {:.1} \
                 Bohr, cutoff {:.2}, compact/diffuse {}/{}, |Δ(μν|λσ)| {worst:e}, |ΔV| \
                 {nuclear:e}, estimate {:e}, bound {:e}, rank {:?} vs {:?}",
                old_time / time,
                new.reciprocal_vectors,
                work(&new, 2),
                separation.real_space_cutoff,
                separation.plane_wave_cutoff,
                separation.compact_primitives,
                separation.diffuse_primitives,
                new.coulomb_estimate(),
                separation.bound.total(),
                new.rank.first(),
                old.rank.first(),
            );
        }
    }
}

/// One-off: which fit a difference on a diffuse basis belongs to. Rock-salt
/// LiH in full STO-3G at Γ: the range-separated fit against itself at
/// tighter thresholds and another ω, and against the compensated fit at its
/// default thresholds, at tighter ones and at another η.
#[test]
#[ignore = "a measurement, not a check"]
fn attribute() {
    let ctx = Ctx::new();
    let (rock, atoms) = lih(7.6);
    let crystal = crystal(rock, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("mesh");
    let base = Settings::default();
    let one = overlap::run(&ctx, &cell, &kpoints, &base).expect("overlap");
    let fit = |settings: Settings| {
        let start = Instant::now();
        let fit = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        (fit, start.elapsed().as_secs_f64())
    };
    let ranged = Settings {
        fit: separated(0.8),
        ..base
    };
    let (reference, time) = fit(ranged);
    println!("range-separated ω 0.8: {time:.2} s");
    let cases = [
        (
            "range-separated ω 0.8, thresholds 1e-11 and 1e-12",
            Settings {
                short_range_threshold: 1e-11,
                reciprocal_threshold: 1e-12,
                ..ranged
            },
        ),
        (
            "range-separated ω 0.5",
            Settings {
                fit: separated(0.5),
                ..base
            },
        ),
        ("compensated, default", base),
        (
            "compensated, short-range 1e-11",
            Settings {
                short_range_threshold: 1e-11,
                ..base
            },
        ),
        (
            "compensated, short-range 1e-12, reciprocal 1e-12",
            Settings {
                short_range_threshold: 1e-12,
                reciprocal_threshold: 1e-12,
                ..base
            },
        ),
        ("compensated, η 0.5", Settings { eta: 0.5, ..base }),
    ];
    for (name, settings) in cases {
        let (other, time) = fit(settings);
        let (fitted, tensor, nuclear) = differences(&other, &reference, 1);
        println!(
            "{name}: {time:.2} s, against range-separated ω 0.8: |Δ(μν|λσ)| {fitted:e}, |ΔB| \
             {tensor:e}, |ΔV| {nuclear:e}; estimate {:e}, rank {:?}",
            other.coulomb_estimate(),
            other.rank
        );
    }
}
