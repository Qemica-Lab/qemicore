//! The fit restricted to the k-pairs that are read: a pure functional gets
//! the same bits from the diagonal pairs alone, a pair that was not built is
//! refused and never read as zero, and the memory figure drops by `N_k`.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::fitting::{self, Pairs};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{Channel, Spin};
use qemicore_gbloch::{C, CMatrix, Cell, KPoints, Settings, mp2, overlap, rhf, uks};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

fn coarse() -> KsSettings {
    KsSettings {
        grid: coarse_grid(30, 17),
        value_threshold: 1e-8,
        ..KsSettings::default()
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

fn matrix_bits(matrices: &[CMatrix]) -> Vec<Vec<(u64, u64)>> {
    matrices.iter().map(|m| bits(m.as_slice())).collect()
}

fn real_bits(values: &[Vec<f64>]) -> Vec<Vec<u64>> {
    values
        .iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect()
}

/// Every number of a restricted state that the fit enters, as bits.
fn restricted_bits(s: &rhf::RhfResult) -> impl PartialEq + std::fmt::Debug {
    (
        [
            s.energy_total,
            s.energy_kinetic,
            s.energy_nuclear_attraction,
            s.energy_coulomb,
            s.energy_exchange,
            s.residual,
            s.gap,
            s.energy_estimate,
        ]
        .map(f64::to_bits),
        real_bits(&s.orbital_energies),
        matrix_bits(&s.fock),
        matrix_bits(&s.density),
        matrix_bits(&s.coefficients),
        (s.history.len(), s.auxiliary_retained.clone()),
    )
}

fn channel_bits(c: &Channel) -> impl PartialEq + std::fmt::Debug {
    (
        real_bits(&c.orbital_energies),
        matrix_bits(&c.fock),
        matrix_bits(&c.density),
        matrix_bits(&c.coefficients),
    )
}

/// The triclinic H2 + He cell on a 3×1×1 mesh: no point symmetry, and two
/// k-points that are not their own inverses, so the tensors are complex.
fn skew() -> qemicore_pbc::Crystal {
    crystal(SKEW, &h2_he())
}

/// The diagonal fit holds the tensors of `(k, k)` and the nuclear attraction
/// of the full fit bit for bit, the same retained counts and estimates, a
/// byte figure `N_k` times smaller, and refuses every other pair.
#[test]
fn the_diagonal_fit_is_the_diagonal_of_the_full_fit() {
    let ctx = Ctx::new();
    let crystal = skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let settings = loose();
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let all = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let diagonal = fitting::run_pairs(&ctx, &cell, &kpoints, &one, &settings, Pairs::Diagonal)
        .expect("diagonal fit");
    assert_eq!(all.pairs(), Pairs::All);
    assert_eq!(diagonal.pairs(), Pairs::Diagonal);
    // The default request is every pair, bit for bit.
    let again =
        fitting::run_pairs(&ctx, &cell, &kpoints, &one, &settings, Pairs::default()).expect("fit");
    let nk = kpoints.len();
    assert_eq!(nk, 3);
    for ki in 0..nk {
        for kj in 0..nk {
            let full = bits(all.block(ki, kj).expect("built"));
            assert_eq!(full, bits(again.block(ki, kj).expect("built")));
            if ki == kj {
                assert_eq!(full, bits(diagonal.block(ki, kj).expect("built")), "k {ki}");
            } else {
                // Not zero, and not readable.
                assert!(full.iter().any(|&(re, _)| f64::from_bits(re) != 0.0));
                let (kind, message) = code(diagonal.block(ki, kj));
                assert_eq!(kind, "INVALID_INPUT");
                assert!(
                    message.contains("was not built") && message.contains("diagonal"),
                    "{message}"
                );
            }
        }
    }
    // Beyond the mesh: refused by either fit, not a panic.
    assert_eq!(code(all.block(nk, 0)).0, "INVALID_INPUT");
    assert_eq!(code(diagonal.block(0, nk)).0, "INVALID_INPUT");

    assert_eq!(matrix_bits(&all.nuclear), matrix_bits(&diagonal.nuclear));
    assert_eq!(all.rank, diagonal.rank);
    assert_eq!(
        all.metric_asymmetry.to_bits(),
        diagonal.metric_asymmetry.to_bits()
    );
    assert_eq!(
        all.short_range_tail.to_bits(),
        diagonal.short_range_tail.to_bits()
    );
    assert_eq!(
        all.reciprocal_tail.to_bits(),
        diagonal.reciprocal_tail.to_bits()
    );

    // 16 N_pairs (N_aux + 1) N²: N_k² pairs against N_k.
    let (naux, nbf) = (cell.auxiliary().n_functions(), cell.basis().n_functions());
    let per_pair = 16 * (naux as u64 + 1) * (nbf * nbf) as u64;
    assert_eq!(all.tensor_bytes, 9 * per_pair);
    assert_eq!(diagonal.tensor_bytes, 3 * per_pair);
    assert_eq!(all.tensor_bytes, diagonal.tensor_bytes * nk as u64);
    assert_eq!(
        fitting::formal_bytes(nk, naux, nbf).expect("bytes"),
        all.tensor_bytes
    );
    assert_eq!(
        fitting::formal_bytes_for(Pairs::All, nk, naux, nbf).expect("bytes"),
        all.tensor_bytes
    );
    assert_eq!(
        fitting::formal_bytes_for(Pairs::Diagonal, nk, naux, nbf).expect("bytes"),
        diagonal.tensor_bytes
    );
    assert_eq!((Pairs::All.count(nk), Pairs::Diagonal.count(nk)), (9, 3));
    // The workspace: weights of one transfer in place of N_k, the metrics of
    // all N_k either way.
    let np = 100;
    let metrics = 32 * (nk * naux * naux) as u64;
    let weights = 16 * (naux as u64 + 1) * np as u64;
    assert_eq!(
        fitting::work_bytes_for(Pairs::All, nk, naux, np).expect("bytes"),
        nk as u64 * weights + metrics
    );
    assert_eq!(
        fitting::work_bytes_for(Pairs::Diagonal, nk, naux, np).expect("bytes"),
        weights + metrics
    );

    // The readers of off-diagonal pairs refuse the diagonal fit before any
    // work: Hartree–Fock, and MP2 on a state of the full fit.
    let (kind, message) = code(rhf::solve(
        &ctx, &cell, &kpoints, &one, &diagonal, &settings,
    ));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("exchange"), "{message}");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &all, &settings).expect("RHF");
    let (kind, message) = code(mp2::run(&ctx, &kpoints, &diagonal, &state));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("MP2"), "{message}");
    assert!(mp2::run(&ctx, &kpoints, &all, &state).is_ok());
}

/// The admission follows the request: on a 3×3×3 mesh a budget of the formal
/// bytes of every pair refuses the full fit, which needs twice that, and
/// admits the diagonal one, which then reaches its first cancellation point.
#[test]
fn the_memory_admitted_is_that_of_the_pairs_asked_for() {
    let ctx = Ctx::new();
    let crystal = skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let dense = KPoints::new(&ctx, &cell, mesh([3, 3, 3])).expect("mesh");
    let settings = Settings::default();
    let one = overlap::run(&ctx, &cell, &dense, &settings).expect("overlap");
    let naux = cell.auxiliary().n_functions();
    let formal = fitting::formal_bytes(dense.len(), naux, 3).expect("bytes");
    assert_eq!(
        fitting::formal_bytes_for(Pairs::Diagonal, dense.len(), naux, 3).expect("bytes") * 27,
        formal
    );
    let small = Ctx::new().with_memory_limit(formal);
    small.cancel_token().cancel();
    let run = |pairs| {
        code(fitting::run_pairs(
            &small, &cell, &dense, &one, &settings, pairs,
        ))
    };
    assert_eq!(run(Pairs::All).0, "MEM_EXCEEDED");
    assert_eq!(run(Pairs::Diagonal).0, "CANCELLED");
    assert_eq!(small.memory().used(), 0);
}

/// Restricted Kohn–Sham with a pure functional: the driver, which fits the
/// diagonal pairs, against the same cycle on a fit of every pair. Every
/// energy, band, Fock and density matrix is the same bits. A hybrid on the
/// diagonal pieces is refused, at preparation and at the cycle.
#[test]
fn restricted_pure_functionals_get_the_same_bits_from_the_diagonal_pairs() {
    let ctx = Ctx::new();
    let crystal = skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let (settings, ks) = (loose(), coarse());

    let full = rks::prepare(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("prepare");
    assert_eq!(full.fitted.pairs(), Pairs::All);
    let reference = rks::solve(&ctx, &cell, &kpoints, &Pbe, &full, &settings).expect("solve");
    // The driver: diagonal pairs, chosen from the functional.
    let driven = rks::run(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("run");
    assert!(driven.state.converged);
    assert_eq!(
        restricted_bits(&driven.state),
        restricted_bits(&reference.state)
    );
    assert_eq!(driven.energy_xc.to_bits(), reference.energy_xc.to_bits());
    assert_eq!(driven.budget, reference.budget);
    println!(
        "PBE, 3×1×1: E = {:.10} Hartree from either fit",
        driven.state.energy_total
    );

    // The same pieces by hand.
    let pairs = Pairs::for_exchange(0.0);
    assert_eq!(pairs, Pairs::Diagonal);
    assert_eq!(Pairs::for_exchange(0.25), Pairs::All);
    let lean =
        rks::prepare_pairs(&ctx, &cell, &kpoints, &Pbe, &settings, &ks, pairs).expect("prepare");
    assert_eq!(lean.fitted.pairs(), Pairs::Diagonal);
    assert_eq!(
        lean.fitted.tensor_bytes * kpoints.len() as u64,
        full.fitted.tensor_bytes
    );
    let by_hand = rks::solve(&ctx, &cell, &kpoints, &Pbe, &lean, &settings).expect("solve");
    assert_eq!(
        restricted_bits(&by_hand.state),
        restricted_bits(&reference.state)
    );
    // The energy functional at a given density reads the same pairs.
    let density = &reference.state.density;
    let a = rks::energies(&ctx, &cell, &kpoints, &Pbe, &lean, density).expect("energies");
    let b = rks::energies(&ctx, &cell, &kpoints, &Pbe, &full, density).expect("energies");
    assert_eq!(a.total.to_bits(), b.total.to_bits());
    assert_eq!(a.coulomb.to_bits(), b.coulomb.to_bits());

    // A hybrid reads every pair: refused on the diagonal pieces, before the
    // cycle and at preparation, and unchanged on the full ones.
    let (kind, message) = code(rks::solve(&ctx, &cell, &kpoints, &Pbe0, &lean, &settings));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("exchange"), "{message}");
    let (kind, _) = code(rks::energies(&ctx, &cell, &kpoints, &Pbe0, &lean, density));
    assert_eq!(kind, "INVALID_INPUT");
    let (kind, message) = code(rks::prepare_pairs(
        &ctx,
        &cell,
        &kpoints,
        &Pbe0,
        &settings,
        &ks,
        Pairs::Diagonal,
    ));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("Pairs::All"), "{message}");
    let hybrid = rks::run(&ctx, &cell, &kpoints, &Pbe0, &settings, &ks).expect("PBE0");
    let on_full = rks::solve(&ctx, &cell, &kpoints, &Pbe0, &full, &settings).expect("PBE0");
    assert_eq!(
        restricted_bits(&hybrid.state),
        restricted_bits(&on_full.state)
    );
}

/// Unrestricted Kohn–Sham with a pure functional, a triplet so that the two
/// channels differ: the driver on the diagonal pairs against the cycle on a
/// fit of every pair, bit for bit in the energies and in both channels.
#[test]
fn unrestricted_pure_functionals_get_the_same_bits_from_the_diagonal_pairs() {
    let ctx = Ctx::new();
    let crystal = skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let (settings, ks) = (loose(), coarse());
    let spin = Spin::fixed(2);

    let full = rks::prepare(&ctx, &cell, &kpoints, &Svwn, &settings, &ks).expect("prepare");
    let reference =
        uks::solve(&ctx, &cell, &kpoints, &Svwn, &full, &settings, spin).expect("solve");
    let driven = uks::attempt(&ctx, &cell, &kpoints, &Svwn, &settings, &ks, spin).expect("run");
    let (a, b) = (&driven.state, &reference.state);
    assert_eq!(a.converged, b.converged);
    assert_eq!(a.history.len(), b.history.len());
    for (x, y) in [
        (a.energy_total, b.energy_total),
        (a.energy_kinetic, b.energy_kinetic),
        (a.energy_nuclear_attraction, b.energy_nuclear_attraction),
        (a.energy_coulomb, b.energy_coulomb),
        (a.energy_exchange, b.energy_exchange),
        (a.residual, b.residual),
        (a.energy_estimate, b.energy_estimate),
        (a.moment, b.moment),
        (driven.energy_xc, reference.energy_xc),
    ] {
        assert_eq!(x.to_bits(), y.to_bits(), "{x} against {y}");
    }
    assert_eq!(channel_bits(&a.alpha), channel_bits(&b.alpha));
    assert_eq!(channel_bits(&a.beta), channel_bits(&b.beta));
    assert_eq!(a.auxiliary_retained, b.auxiliary_retained);
    // The channels do differ: this is not the restricted test again.
    assert_ne!(matrix_bits(&a.alpha.fock), matrix_bits(&a.beta.fock));
    println!(
        "SVWN triplet, 3×1×1: E = {:.10} Hartree from either fit, converged {}",
        a.energy_total, a.converged
    );

    // A hybrid on diagonal pieces is refused by the unrestricted cycle too.
    let lean = rks::prepare_pairs(
        &ctx,
        &cell,
        &kpoints,
        &Svwn,
        &settings,
        &ks,
        Pairs::Diagonal,
    )
    .expect("prepare");
    let (kind, _) = code(uks::solve(
        &ctx, &cell, &kpoints, &Pbe0, &lean, &settings, spin,
    ));
    assert_eq!(kind, "INVALID_INPUT");
}
