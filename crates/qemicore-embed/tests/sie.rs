//! The systematically improvable embedding against the limits that define
//! it: the whole molecule's own MP2, CCSD and CCSD(T) at threshold zero,
//! density-matrix embedding with projected amplitudes without any bath
//! natural orbital, and convergence between the two.
//!
//! No external embedding code is involved: Vayesta is not installed beside
//! the PySCF this repository's fixtures use, so the reference throughout is
//! the full-system limit computed by `qemicore_corr` on the same Hamiltonian.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd, triples};
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_embed::Solver;
use qemicore_embed::dmet::{self, DmetSettings};
use qemicore_embed::sie::{self, SieResult, SieSettings};
use support::{ANGSTROM, Molecular, hartree_fock, hydrogen_chain, in_pool};

fn tight() -> CcsdSettings {
    CcsdSettings {
        energy_tolerance: 1e-11,
        residual_tolerance: 1e-9,
        ..CcsdSettings::default()
    }
}

fn settings(solver: Solver, bno_threshold: f64) -> SieSettings {
    SieSettings {
        solver,
        bno_threshold,
        ccsd: tight(),
        ..SieSettings::default()
    }
}

/// The water dimer of the S22 set, in bohr: O, H, H of the donor, then of
/// the acceptor.
fn water_dimer() -> Vec<(&'static str, [f64; 3])> {
    [
        ("O", [-1.551_007, -0.114_520, 0.0]),
        ("H", [-1.934_259, 0.762_503, 0.0]),
        ("H", [-0.599_677, 0.040_712, 0.0]),
        ("O", [1.350_625, 0.111_469, 0.0]),
        ("H", [1.680_398, -0.373_741, -0.758_561]),
        ("H", [1.680_398, -0.373_741, 0.758_561]),
    ]
    .into_iter()
    .map(|(symbol, r)| (symbol, r.map(|x| x * ANGSTROM)))
    .collect()
}

/// One fragment per atom.
fn atoms(n: usize) -> Vec<Vec<usize>> {
    (0..n).map(|atom| vec![atom]).collect()
}

/// The whole molecule's MP2, CCSD and `(T)` correlation energies, by the
/// correlation modules directly.
fn whole(ctx: &Ctx, hf: &Molecular) -> (f64, f64, f64) {
    let second_order = mp2::run(
        ctx,
        &hf.eri,
        &hf.coefficients,
        &hf.orbital_energies,
        hf.occupied,
        Mp2Settings::default(),
    )
    .expect("mp2")
    .correlation;
    let singles_doubles = ccsd::run(ctx, &hf.cc_reference(), tight()).expect("ccsd");
    let perturbative = triples::run(ctx, &hf.cc_reference(), &singles_doubles).expect("(T)");
    (
        second_order,
        singles_doubles.correlation,
        perturbative.correction,
    )
}

fn embed(ctx: &Ctx, hf: &Molecular, fragments: &[Vec<usize>], settings: SieSettings) -> SieResult {
    sie::run(ctx, &hf.reference(), fragments, settings).expect("embedding")
}

/// The defining limit. At threshold zero every cluster is the whole
/// molecule and the fragments' projectors add up to the identity, so the
/// sum of the fragment energies is the solver's correlation energy on the
/// molecule — for MP2, for CCSD and, with the `(T)` energy partitioned by
/// one occupied index, for CCSD(T). The embedding error is then zero as a
/// bound and is reported so.
#[test]
fn the_full_bath_reproduces_the_solver_on_the_whole_molecule() {
    let ctx = Ctx::new();
    for (name, hf, fragments) in [
        (
            "H6 6-31G, two atoms per fragment",
            hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "6-31G"),
            vec![vec![0, 1], vec![2, 3], vec![4, 5]],
        ),
        (
            "water dimer STO-3G, one atom per fragment",
            hartree_fock(&ctx, &water_dimer(), "STO-3G"),
            atoms(6),
        ),
    ] {
        let (second_order, singles_doubles, perturbative) = whole(&ctx, &hf);
        for (solver, target) in [
            (Solver::Mp2, second_order),
            (Solver::Ccsd, singles_doubles),
            (Solver::CcsdT, singles_doubles + perturbative),
        ] {
            let out = embed(&ctx, &hf, &fragments, settings(solver, 0.0));
            assert!(
                (out.correlation_energy - target).abs() < 1e-8,
                "{name} {}: {} against {target}",
                solver.name(),
                out.correlation_energy
            );
            assert!((out.energy_total - hf.scf_total - target).abs() < 1e-8);
            assert!((out.reference_energy + hf.nuclear - hf.scf_total).abs() < 1e-9);
            let term = out.embedding_error.as_ref().expect("a bound at full bath");
            assert_eq!(term.magnitude().to_bits(), 0.0_f64.to_bits());
            for fragment in &out.fragments {
                assert_eq!(fragment.frozen_occupied, 0, "{name}");
                assert_eq!(fragment.discarded_virtual, 0, "{name}");
                assert_eq!(fragment.cluster_occupied, hf.occupied);
                // Each cluster is the molecule, so each solve is the same.
                let cluster = if solver == Solver::Mp2 {
                    second_order
                } else {
                    singles_doubles
                };
                assert!((fragment.cluster_correlation_energy - cluster).abs() < 1e-8);
            }
            match solver {
                Solver::CcsdT => {
                    let triples = out.triples_energy.expect("(T)");
                    assert!((triples - perturbative).abs() < 1e-9, "{name}: {triples}");
                }
                _ => assert!(out.triples_energy.is_none()),
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The other end. A threshold of one admits no natural orbital — a
/// spin-summed MP2 occupation never reaches it — so every cluster is the
/// DMET cluster, and the energy is that of [`dmet`] with its CCSD solver,
/// which uses the same projected amplitudes on the same clusters. The two
/// modules build the cluster's Hamiltonian differently (the molecule's
/// orbitals and a frozen mean field here, a cluster self-consistent field
/// there), so their agreement checks both.
#[test]
fn without_natural_orbitals_it_is_dmet_with_projected_amplitudes() {
    let ctx = Ctx::new();
    for (hf, fragments) in [
        (
            hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "6-31G"),
            vec![vec![0, 1], vec![2, 3], vec![4, 5]],
        ),
        (hartree_fock(&ctx, &water_dimer(), "STO-3G"), atoms(6)),
    ] {
        let out = embed(&ctx, &hf, &fragments, settings(Solver::Ccsd, 1.0));
        for fragment in &out.fragments {
            assert_eq!(fragment.occupied_bath_natural_orbitals, 0);
            assert_eq!(fragment.virtual_bath_natural_orbitals, 0);
        }
        assert!(out.embedding_error.is_none());
        let plain = dmet::run(
            &ctx,
            &hf.reference(),
            &fragments,
            DmetSettings {
                solver: Solver::Ccsd,
                ccsd: tight(),
                ..DmetSettings::default()
            },
        )
        .expect("dmet");
        assert!(
            (out.energy_total - plain.energy_total).abs() < 1e-7,
            "{} against {}",
            out.energy_total,
            plain.energy_total
        );
        for (ours, theirs) in out.fragments.iter().zip(&plain.fragments) {
            assert_eq!(ours.orbitals, theirs.orbitals);
            assert_eq!(ours.dmet_bath_orbitals, theirs.bath_orbitals);
            assert_eq!(2 * ours.cluster_occupied, theirs.cluster_electrons);
        }
    }
}

/// The result is the same to the last bit on one, two and eight workers.
#[test]
fn the_result_is_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &water_dimer(), "STO-3G");
    let fragments = atoms(6);
    let bits = |threads: usize| {
        in_pool(threads, || {
            let out = embed(&ctx, &hf, &fragments, settings(Solver::CcsdT, 1e-4));
            let mut bits = vec![
                out.energy_total.to_bits(),
                out.correlation_energy.to_bits(),
                out.triples_energy.expect("(T)").to_bits(),
            ];
            bits.extend(out.fragments.iter().map(|f| f.correlation_energy.to_bits()));
            bits
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

fn refused(
    reference: &qemicore_embed::Reference<'_>,
    fragments: &[Vec<usize>],
    settings: SieSettings,
    code: &str,
    needle: &str,
) {
    let ctx = Ctx::new();
    let error = sie::run(&ctx, reference, fragments, settings).unwrap_err();
    assert_eq!(error.code(), code, "{error}");
    assert!(error.to_string().contains(needle), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// What the method does not do is refused with the reason.
#[test]
fn unsupported_solvers_references_and_settings_are_refused_by_name() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let reference = hf.reference();
    let pairs = vec![vec![0, 1], vec![2, 3]];
    let base = settings(Solver::Ccsd, 1e-6);

    for solver in [Solver::MeanField, Solver::Casci] {
        refused(
            &reference,
            &pairs,
            SieSettings { solver, ..base },
            "UNSUPPORTED",
            "cluster solver",
        );
    }
    let mut open = reference;
    open.beta = open.alpha - 1;
    refused(&open, &pairs, base, "UNSUPPORTED", "open-shell");
    refused(
        &reference,
        &[vec![0, 1]],
        base,
        "INVALID_INPUT",
        "partition",
    );
    for bno_threshold in [-1e-6, 1.5, f64::NAN] {
        refused(
            &reference,
            &pairs,
            SieSettings {
                bno_threshold,
                ..base
            },
            "INVALID_INPUT",
            "bath natural orbital threshold",
        );
    }
    refused(
        &reference,
        &pairs,
        SieSettings {
            bath_threshold: 0.0,
            ..base
        },
        "INVALID_INPUT",
        "bath threshold",
    );
    refused(
        &reference,
        &pairs,
        SieSettings {
            ccsd: CcsdSettings {
                frozen_core: Some(1),
                ..tight()
            },
            ..base
        },
        "INVALID_INPUT",
        "frozen core",
    );

    // A determinant that is not Hartree-Fock: the highest occupied and the
    // lowest virtual orbital rotated into one another.
    let mut rotated = hf.coefficients.clone();
    let (homo, lumo) = (hf.occupied - 1, hf.occupied);
    let (sine, cosine) = 0.1_f64.sin_cos();
    for mu in 0..rotated.rows() {
        let (x, y) = (rotated.get(mu, homo), rotated.get(mu, lumo));
        rotated.set(mu, homo, cosine * x + sine * y);
        rotated.set(mu, lumo, -sine * x + cosine * y);
    }
    let mut other = reference;
    other.coefficients = &rotated;
    refused(&other, &pairs, base, "UNSUPPORTED", "not Hartree-Fock");
}

/// The workspace is admitted before anything is built and released on every
/// exit, and a cancelled context stops the calculation.
#[test]
fn memory_is_admitted_and_released_and_cancellation_is_honoured() {
    let free = Ctx::new();
    let hf = hartree_fock(&free, &hydrogen_chain(4, 1.8), "STO-3G");
    let pairs = vec![vec![0, 1], vec![2, 3]];
    let base = settings(Solver::Mp2, 1e-6);
    let bytes = sie::workspace_bytes(4, 2, 2).expect("bytes");
    assert_eq!(bytes, 1 << 20);
    assert!(sie::workspace_bytes(usize::MAX, 1, 1).is_err());

    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = sie::run(&short, &hf.reference(), &pairs, base).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);

    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    sie::run(&roomy, &hf.reference(), &pairs, base).expect("fits");
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = sie::run(&cancelled, &hf.reference(), &pairs, base).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(cancelled.memory().used(), 0);
}

/// The correlation-energy error against the whole molecule's solver for
/// each threshold, with the largest cluster.
fn errors(
    ctx: &Ctx,
    hf: &Molecular,
    fragments: &[Vec<usize>],
    solver: Solver,
    target: f64,
    thresholds: &[f64],
) -> Vec<(f64, usize)> {
    thresholds
        .iter()
        .map(|&eta| {
            let out = embed(ctx, hf, fragments, settings(solver, eta));
            let largest = out
                .fragments
                .iter()
                .map(|f| f.cluster_occupied + f.cluster_virtual)
                .max()
                .expect("a fragment");
            (out.correlation_energy - target, largest)
        })
        .collect()
}

/// Convergence with the threshold, against the full-system limit (the
/// reference available here: no other SIE implementation is installed).
///
/// Measured, correlation-energy error in Eh, one atom per fragment:
///
/// | η | H8 6-31G MP2 | H8 6-31G CCSD | (H2O)2 STO-3G MP2 | (H2O)2 STO-3G CCSD(T) | (H2O)2 6-31G MP2 |
/// |---|---|---|---|---|---|
/// | 1 (DMET bath) | 5.08e-2 | 6.88e-2 | 7.64e-3 | 8.73e-3 | 4.23e-2 |
/// | 1e-3 | 1.74e-2 | 2.17e-2 | 5.85e-3 | 5.23e-3 | 2.37e-2 |
/// | 1e-4 | 2.28e-3 | 2.69e-3 | 5.25e-4 | 4.52e-4 | 7.12e-3 |
/// | 1e-5 | 5.89e-4 | 3.53e-4 | 5.25e-4 | 4.52e-4 | 5.67e-4 |
/// | 1e-6 | 6.66e-5 | −4.57e-5 | 3.90e-4 | 3.16e-4 | 2.22e-4 |
/// | 1e-7 | 1.48e-5 | −7.44e-5 | 8.19e-6 | 1.30e-5 | 4.39e-5 |
/// | 1e-8 | 3e-14 | −5e-14 | 8.19e-6 | 1.30e-5 | 1.80e-5 |
/// | 0 | 3e-14 | −5e-14 | −2e-14 | 7e-15 | 1e-15 |
///
/// The MP2 error falls monotonically. The CCSD error is not variational: on
/// the chain it changes sign and at `1e-7` is larger in magnitude than at
/// `1e-6`, before the clusters become the molecule. That row is not run
/// here (it was measured once); the rows that are run are asserted with
/// their signs. These molecules are so small that thresholds below `1e-6`
/// already put most of the molecule in every cluster: the table shows the
/// limit and the direction, not the cost saving the method exists for.
#[test]
fn the_energy_converges_to_the_full_system_with_the_threshold() {
    let ctx = Ctx::new();
    let thresholds = [1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 0.0];
    let chain = hartree_fock(&ctx, &hydrogen_chain(8, 1.8), "6-31G");
    let minimal = hartree_fock(&ctx, &water_dimer(), "STO-3G");
    let split = hartree_fock(&ctx, &water_dimer(), "6-31G");
    let (chain_mp2, chain_ccsd, _) = whole(&ctx, &chain);
    let (minimal_mp2, minimal_ccsd, minimal_t) = whole(&ctx, &minimal);
    let split_mp2 = mp2::run(
        &ctx,
        &split.eri,
        &split.coefficients,
        &split.orbital_energies,
        split.occupied,
        Mp2Settings::default(),
    )
    .expect("mp2")
    .correlation;

    for (name, hf, n, target) in [
        ("H8 6-31G", &chain, 8, chain_mp2),
        ("water dimer STO-3G", &minimal, 6, minimal_mp2),
        ("water dimer 6-31G", &split, 6, split_mp2),
    ] {
        let table = errors(&ctx, hf, &atoms(n), Solver::Mp2, target, &thresholds);
        for pair in table.windows(2) {
            assert!(
                pair[1].0 <= pair[0].0 + 1e-12 && pair[1].0 > -1e-10,
                "{name}: {table:?}"
            );
            assert!(pair[0].1 <= pair[1].1, "{name}: clusters grow");
        }
        assert!(table[0].0 > 5e-3, "{name}: the DMET bath alone is far off");
        assert!(table[5].0 < 5e-5, "{name}: {table:?}");
        assert!(table[6].0.abs() < 1e-10, "{name}: {table:?}");
    }

    // Coupled cluster: converging, not variational.
    let coarse = [1.0, 1e-3, 1e-4, 1e-5, 1e-6, 0.0];
    let table = errors(&ctx, &chain, &atoms(8), Solver::Ccsd, chain_ccsd, &coarse);
    assert!((table[0].0 - 6.881e-2).abs() < 1e-4, "{table:?}");
    assert!((table[2].0 - 2.690e-3).abs() < 1e-5, "{table:?}");
    assert!((table[4].0 + 4.57e-5).abs() < 1e-6, "{table:?}");
    for pair in table.windows(2) {
        assert!(pair[1].0.abs() < pair[0].0.abs(), "{table:?}");
    }
    assert!(table[5].0.abs() < 1e-8);

    let table = errors(
        &ctx,
        &minimal,
        &atoms(6),
        Solver::CcsdT,
        minimal_ccsd + minimal_t,
        &coarse,
    );
    assert!((table[0].0 - 8.732e-3).abs() < 1e-5, "{table:?}");
    assert!((table[2].0 - 4.516e-4).abs() < 1e-6, "{table:?}");
    for pair in table.windows(2) {
        assert!(pair[1].0.abs() <= pair[0].0.abs(), "{table:?}");
    }
    assert!(table[5].0.abs() < 1e-8);
}
