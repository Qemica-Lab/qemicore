//! One-shot DMET against its theorems and against full configuration
//! interaction.
//!
//! Four statements are exact for any closed-shell determinant, and each is a
//! test here against a calculation that shares no embedding code:
//!
//! 1. one fragment that is the whole molecule returns the solver's energy;
//! 2. with the mean-field solver the reference's own energy and fragment
//!    populations come back, at zero chemical potential;
//! 3. two molecules far apart, each a fragment, give the sum of their
//!    separately computed exact energies;
//! 4. when fragment plus bath is the whole one-particle space, the exact
//!    solver gives the exact energy.
//!
//! Beyond those the method is an approximation, and its error against full
//! configuration interaction on hydrogen chains is measured, recorded, and
//! asserted to shrink as the fragments grow.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd};
use qemicore_embed::dmet::{self, DmetSettings, Partitioning};
use qemicore_embed::{ScfSettings, Solver};
use support::{hartree_fock, hydrogen_chain, in_pool, moved};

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

/// Theorem 1. With every atom in one fragment there is no environment, no
/// bath and no core, and DMET is the solver on the molecule: full CI for the
/// exact solver, Hartree–Fock plus the CCSD correlation energy for coupled
/// cluster. The references are computed in the canonical molecular orbitals;
/// DMET works in the Löwdin basis.
#[test]
fn one_fragment_holding_the_molecule_returns_the_solver_energy() {
    let ctx = Ctx::new();
    let mol = hartree_fock(&ctx, &WATER, "STO-3G");
    let whole = [vec![0, 1, 2]];

    let exact = dmet::run(&ctx, &mol.reference(), &whole, with(Solver::Casci)).expect("dmet");
    let full_ci = mol.full_ci_total(&ctx);
    println!("FCI {full_ci:.10}  DMET {:.10}", exact.energy_total);
    assert!((exact.energy_total - full_ci).abs() < 1e-9);
    assert_eq!(exact.chemical_potential.to_bits(), 0.0_f64.to_bits());
    assert!(exact.electron_error.abs() < 1e-9);
    assert_eq!(exact.potential_evaluations, 1);
    let only = &exact.fragments[0];
    assert_eq!(
        (
            only.orbitals,
            only.bath_orbitals,
            only.cluster_electrons,
            only.core_orbitals
        ),
        (7, 0, 10, 0)
    );
    assert!((only.electrons - 10.0).abs() < 1e-9);
    let bound = exact.embedding_error.expect("exact");
    assert_eq!(bound.magnitude().to_bits(), 0.0_f64.to_bits());

    let cc = dmet::run(&ctx, &mol.reference(), &whole, with(Solver::Ccsd)).expect("dmet ccsd");
    let reference = ccsd::run(&ctx, &mol.cc_reference(), with(Solver::Ccsd).ccsd).expect("ccsd");
    println!(
        "CCSD {:.10}  DMET(CCSD) {:.10}",
        mol.scf_total + reference.correlation,
        cc.energy_total
    );
    assert!((cc.energy_total - (mol.scf_total + reference.correlation)).abs() < 1e-8);
    assert_eq!(cc.partitioning, Partitioning::ProjectedAmplitudes);
    assert_eq!(exact.partitioning, Partitioning::Democratic);
    assert_eq!(ctx.memory().used(), 0);
}

/// Theorem 2. The embedding is exact at the mean-field level: Hartree–Fock
/// in every cluster reproduces the molecule's Hartree–Fock energy, each
/// fragment's electron count is its Löwdin population in the reference, and
/// no chemical potential is needed. Water split into its three atoms, and a
/// hydrogen chain split unevenly.
#[test]
fn the_mean_field_solver_reproduces_hartree_fock() {
    let ctx = Ctx::new();
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "STO-3G");
    for (mol, fragments) in [
        (&water, vec![vec![0], vec![1], vec![2]]),
        (&water, vec![vec![1, 0], vec![2]]),
        (&chain, vec![vec![0], vec![1, 2, 3], vec![4, 5]]),
    ] {
        let result =
            dmet::run(&ctx, &mol.reference(), &fragments, with(Solver::MeanField)).expect("dmet");
        println!(
            "HF {:.10}  DMET(HF) {:.10}  diff {:+.2e}",
            mol.scf_total,
            result.energy_total,
            result.energy_total - mol.scf_total
        );
        assert!((result.energy_total - mol.scf_total).abs() < 1e-8);
        assert!((result.reference_energy + mol.nuclear - mol.scf_total).abs() < 1e-8);
        assert_eq!(result.chemical_potential.to_bits(), 0.0_f64.to_bits());
        assert!(result.electron_error.abs() < 1e-8);
        let mut electrons = 0.0;
        for fragment in &result.fragments {
            assert!((fragment.electrons - fragment.mean_field_electrons).abs() < 1e-8);
            assert!(fragment.bath_orbitals <= fragment.orbitals);
            electrons += fragment.electrons;
        }
        assert!((electrons - 2.0 * mol.occupied as f64).abs() < 1e-8);
        assert_eq!(
            result.embedding_error.expect("exact").magnitude().to_bits(),
            0.0_f64.to_bits()
        );
    }
}

/// Two hydrogen molecules `separation` bohr apart, side by side.
fn hydrogen_pair(separation: f64) -> [(&'static str, [f64; 3]); 4] {
    [
        ("H", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.4]),
        ("H", [separation, 0.0, 0.0]),
        ("H", [separation, 0.0, 1.4]),
    ]
}

/// Theorem 3. Two hydrogen molecules that do not interact: with each as a
/// fragment and the exact solver, DMET is twice the exact energy of one
/// molecule computed on its own. No bath orbital appears — the singular
/// values are reported as dropped — and each fragment keeps its two
/// electrons.
///
/// The theorem is about subsystems that do not interact, and at a finite
/// distance these still do, electrostatically. The democratic energy gives
/// a fragment half of its repulsion with the other molecule's *mean-field*
/// density and the whole of its attraction to the other's nuclei, so the
/// correlation-induced change in each molecule's quadrupole meets the
/// other's unbalanced charge: an error that falls as `R⁻³`, where the true
/// interaction (measured below, against the dimer's own full CI) falls much
/// faster. Measured, DMET minus twice the monomer: `2.9e-6` Eh at 20 bohr,
/// `2.3e-8` at 100, `2.3e-11` at 1000 — a factor of a thousand per decade,
/// as stated. The theorem is asserted at a thousand bohr, the decay between
/// a hundred and a thousand.
#[test]
fn two_distant_molecules_give_the_sum_of_their_exact_energies() {
    let ctx = Ctx::new();
    let monomer = hartree_fock(&ctx, &hydrogen_pair(0.0)[..2], "STO-3G");
    let exact_monomer = monomer.full_ci_total(&ctx);
    let mut errors = Vec::new();
    for separation in [100.0, 1000.0] {
        let dimer = hartree_fock(&ctx, &hydrogen_pair(separation), "STO-3G");
        let exact_dimer = dimer.full_ci_total(&ctx);
        let result = dmet::run(
            &ctx,
            &dimer.reference(),
            &[vec![0, 1], vec![2, 3]],
            with(Solver::Casci),
        )
        .expect("dmet");
        let error = result.energy_total - 2.0 * exact_monomer;
        println!(
            "{separation} bohr: DMET - 2 FCI(H2) {error:+.3e}  FCI(dimer) - 2 FCI(H2) {:+.3e}  mu {:.3e}",
            exact_dimer - 2.0 * exact_monomer,
            result.chemical_potential
        );
        // The molecules themselves interact far less than the estimator errs.
        assert!((exact_dimer - 2.0 * exact_monomer).abs() < 1e-10);
        for fragment in &result.fragments {
            assert_eq!(fragment.bath_orbitals, 0);
            assert_eq!(fragment.dropped_singular_values.len(), 2);
            assert!(fragment.dropped_singular_values.iter().all(|s| *s < 1e-6));
            assert!(fragment.singular_values.is_empty());
            assert_eq!(fragment.cluster_electrons, 2);
            assert_eq!(fragment.core_orbitals, 1);
            assert!((fragment.electrons - 2.0).abs() < 1e-9);
        }
        assert!(result.electron_error.abs() < 1e-9);
        errors.push(error);

        // Two electrons per cluster: CCSD is exact there, and with no bath
        // the projector onto the fragment is the identity, so the
        // amplitude-projected energy is the same statement by another route.
        let cc = dmet::run(
            &ctx,
            &dimer.reference(),
            &[vec![0, 1], vec![2, 3]],
            with(Solver::Ccsd),
        )
        .expect("dmet ccsd");
        println!(
            "  DMET(CCSD) - 2 FCI(H2) {:+.3e}",
            cc.energy_total - 2.0 * exact_monomer
        );
        if separation > 500.0 {
            assert!((cc.energy_total - 2.0 * exact_monomer).abs() < 1e-9);
        }
    }
    assert!(errors[1].abs() < 1e-9, "{errors:?}");
    assert!(errors[0].abs() < 1e-7, "{errors:?}");
    let ratio = errors[0] / errors[1];
    assert!((500.0..2000.0).contains(&ratio), "R^-3 decay: {ratio}");
}

/// Theorem 4, for both correlated solvers. In a chain of four hydrogen
/// atoms cut in half, two fragment orbitals and their two bath orbitals are
/// all four orbitals: every cluster is the molecule. The exact solver then
/// gives full CI, and coupled cluster gives the molecule's CCSD energy —
/// the two clusters hold the same amplitudes and the two projectors add up
/// to the identity, which is what the amplitude-projected energy must
/// satisfy to be a partition at all.
#[test]
fn clusters_that_span_the_space_give_the_whole_molecule_energy() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let halves = [vec![0, 1], vec![2, 3]];
    let exact = dmet::run(&ctx, &chain.reference(), &halves, with(Solver::Casci)).expect("dmet");
    let full_ci = chain.full_ci_total(&ctx);
    assert!((exact.energy_total - full_ci).abs() < 1e-9);
    assert!(exact.fragments.iter().all(|f| f.bath_orbitals == 2));

    let cc = dmet::run(&ctx, &chain.reference(), &halves, with(Solver::Ccsd)).expect("dmet ccsd");
    let reference = ccsd::run(&ctx, &chain.cc_reference(), with(Solver::Ccsd).ccsd).expect("ccsd");
    let whole = chain.scf_total + reference.correlation;
    println!(
        "CCSD {whole:.10}  DMET(CCSD) {:.10}  FCI {full_ci:.10}",
        cc.energy_total
    );
    assert!((cc.energy_total - whole).abs() < 1e-8);
    // The two halves are mirror images and must carry equal shares.
    assert!((cc.fragments[0].energy - cc.fragments[1].energy).abs() < 1e-8);
    assert!(cc.fragments.iter().all(|f| f.t1_diagnostic.is_some()));
}

/// Hydrogen atoms along z at the given successive spacings, in bohr.
fn spaced(spacings: &[f64]) -> Vec<(&'static str, [f64; 3])> {
    let mut z = 0.0;
    let mut atoms = vec![("H", [0.0, 0.0, 0.0])];
    for spacing in spacings {
        z += spacing;
        atoms.push(("H", [0.0, 0.0, z]));
    }
    atoms
}

/// The approximation, measured. Six hydrogen atoms in STO-3G against full
/// configuration interaction (400 determinants), with fragments of one, two
/// and three atoms and the exact cluster solver.
///
/// Fragments of three atoms and their three bath orbitals span all six
/// orbitals, so that case is theorem 4 and exact. The other two are DMET's
/// error. It is a few percent of the correlation energy and conserves the
/// electron count to the tolerance, which is asserted. It is *not*
/// monotonic in the fragment size, which is recorded rather than hidden:
///
/// ```text
///                            correlation   1 atom      2 atoms     3 atoms
/// chain, 1.4 bohr            -0.06252      +5.6e-3     +3.4e-3     5e-14
/// chain, 1.8 bohr            -0.09220      +3.8e-4     +4.2e-3     2e-14
/// chain, 2.4 bohr            -0.16464      -6.1e-3     +5.5e-3     4e-14
/// ring,  1.8 bohr            -0.07475      -3.4e-3     +6.6e-3     0
/// 3 x H2, 1.4 / 2.5 bohr     -0.06096      -3.0e-3     +5.1e-4     5e-14
/// 3 x H2, 1.4 / 4.0 bohr     -0.06188      -8.6e-4     -1.5e-4     3e-14
/// ```
///
/// The single-atom error of the evenly spaced chain changes sign between
/// 1.4 and 2.4 bohr and passes through zero near 1.8, where it beats the
/// two-atom fragments by accident. Where the two-atom fragments are the
/// molecules — the last two rows — and in the compressed chain, the error
/// shrinks as the fragments grow; those are the cases asserted to. The
/// 1.8-bohr chain is asserted only to its measured bracket.
#[test]
fn the_error_against_full_ci_is_small_and_is_measured_across_fragment_sizes() {
    let ctx = Ctx::new();
    for (name, atoms, shrinks) in [
        (
            "3 x H2, 1.4 / 2.5",
            spaced(&[1.4, 2.5, 1.4, 2.5, 1.4]),
            true,
        ),
        ("chain, 1.4", hydrogen_chain(6, 1.4), true),
        ("chain, 1.8", hydrogen_chain(6, 1.8), false),
    ] {
        let mol = hartree_fock(&ctx, &atoms, "STO-3G");
        let full_ci = mol.full_ci_total(&ctx);
        let correlation = full_ci - mol.scf_total;
        println!(
            "{name}: HF {:.8}  FCI {full_ci:.8}  correlation {correlation:.6}",
            mol.scf_total
        );
        let mut errors = Vec::new();
        for size in [1, 2, 3] {
            let fragments: Vec<Vec<usize>> = (0..6 / size)
                .map(|k| (k * size..(k + 1) * size).collect())
                .collect();
            let result =
                dmet::run(&ctx, &mol.reference(), &fragments, with(Solver::Casci)).expect("dmet");
            let error = result.energy_total - full_ci;
            println!(
                "  fragments of {size}: error {error:+.3e}  mu {:+.6}  dN {:+.1e}  evaluations {}",
                result.chemical_potential, result.electron_error, result.potential_evaluations
            );
            assert!(result.electron_error.abs() <= 1e-8);
            let electrons: f64 = result.fragments.iter().map(|f| f.electrons).sum();
            assert!((electrons - 6.0).abs() <= 1e-8);
            assert!(result.fragments.iter().all(|f| f.bath_orbitals == size));
            assert!(result.embedding_error.is_none());
            errors.push(error.abs());
        }
        assert!(
            errors[2] < 1e-8,
            "{name}: fragment plus bath spans the space"
        );
        assert!(
            errors[0] < 0.1 * correlation.abs() && errors[1] < 0.1 * correlation.abs(),
            "{name}: {errors:?}"
        );
        if shrinks {
            assert!(errors[1] < errors[0], "{name}: {errors:?}");
        }
    }
}

/// The energy does not depend on where the molecule is or how it is turned.
/// Water has p functions on oxygen, which a rotation mixes; the fragment
/// spaces, the bath and the partitioned energy must not notice. The SCF is
/// converged to `1e-10` in its commutator, and the two energies agree far
/// inside the `1e-8` asserted.
///
/// Recorded on the way, because it is the method's error on a molecule that
/// is not a hydrogen chain: with one atom per fragment, DMET with the exact
/// solver lies `9.0e-3` Eh *below* full CI (the democratic energy is not
/// variational) and the amplitude-projected CCSD energy `5.6e-3` above it,
/// against a correlation energy of `-7.1e-2`.
#[test]
fn the_energy_is_invariant_to_rotation_and_translation() {
    let ctx = Ctx::new();
    let atoms = [vec![0], vec![1], vec![2]];
    let here = hartree_fock(&ctx, &WATER, "STO-3G");
    let there = hartree_fock(&ctx, &moved(&WATER), "STO-3G");
    assert!((here.scf_total - there.scf_total).abs() < 1e-9);
    let full_ci = here.full_ci_total(&ctx);
    for solver in [Solver::Casci, Solver::Ccsd] {
        let a = dmet::run(&ctx, &here.reference(), &atoms, with(solver)).expect("dmet");
        let b = dmet::run(&ctx, &there.reference(), &atoms, with(solver)).expect("dmet moved");
        println!(
            "{}: {:.10} vs {:.10}  mu {:+.6}  FCI error {:+.3e}",
            solver.name(),
            a.energy_total,
            b.energy_total,
            a.chemical_potential,
            a.energy_total - full_ci
        );
        assert!((a.energy_total - full_ci).abs() < 0.2 * (full_ci - here.scf_total).abs());
        assert!((a.energy_total - b.energy_total).abs() < 1e-8);
        for (x, y) in a.fragments.iter().zip(&b.fragments) {
            assert!((x.energy - y.energy).abs() < 1e-8);
            assert!((x.electrons - y.electrons).abs() < 1e-7);
            assert_eq!(x.bath_orbitals, y.bath_orbitals);
        }
    }
}

/// One, two and eight workers produce the same bits: the Coulomb and
/// exchange builds and the two-particle density give every task its own
/// output and fold nothing across tasks.
#[test]
fn the_worker_count_does_not_change_a_bit() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let fragments = [vec![0, 1], vec![2, 3], vec![4, 5]];
    for solver in [Solver::Casci, Solver::Ccsd] {
        let bits = |threads| {
            in_pool(threads, || {
                let result = dmet::run(&Ctx::new(), &chain.reference(), &fragments, with(solver))
                    .expect("dmet");
                let mut out = vec![
                    result.energy_total.to_bits(),
                    result.chemical_potential.to_bits(),
                    result.electron_error.to_bits(),
                    u64::from(result.potential_evaluations),
                ];
                for fragment in &result.fragments {
                    out.push(fragment.energy.to_bits());
                    out.push(fragment.electrons.to_bits());
                    out.extend(fragment.singular_values.iter().map(|s| s.to_bits()));
                }
                out
            })
        };
        let one = bits(1);
        assert_eq!(one, bits(2), "{}", solver.name());
        assert_eq!(one, bits(8), "{}", solver.name());
    }
}

/// Assert that `dmet::run` refuses with `code` and a message naming
/// `needle`.
fn refused(
    reference: &qemicore_embed::Reference<'_>,
    fragments: &[Vec<usize>],
    settings: DmetSettings,
    code: &str,
    needle: &str,
) {
    let ctx = Ctx::new();
    let error = dmet::run(&ctx, reference, fragments, settings).unwrap_err();
    assert_eq!(error.code(), code, "{error}");
    assert!(error.to_string().contains(needle), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// Fragments and solvers that cannot be honoured are refused with the
/// reason, not repaired.
#[test]
fn malformed_fragments_and_unavailable_solvers_are_refused_by_name() {
    let chain = hartree_fock(&Ctx::new(), &hydrogen_chain(4, 1.8), "STO-3G");
    let reference = chain.reference();
    let halves = vec![vec![0, 1], vec![2, 3]];
    let exact = with(Solver::Casci);

    // An open-shell reference, by name.
    let mut open = reference;
    open.beta = open.alpha - 1;
    refused(&open, &halves, exact, "UNSUPPORTED", "open-shell");

    for (fragments, needle) in [
        (vec![], "no fragments"),
        (vec![vec![0, 1, 2, 3], vec![]], "has no atoms"),
        (vec![vec![0, 1], vec![1, 2, 3]], "overlap"),
        (vec![vec![0, 0, 1], vec![2, 3]], "twice"),
        (vec![vec![0, 1], vec![2, 4]], "names atom 4"),
        (vec![vec![0, 1], vec![2]], "do not partition"),
    ] {
        refused(&reference, &fragments, exact, "INVALID_INPUT", needle);
    }

    // Solvers this method does not have.
    refused(
        &reference,
        &halves,
        with(Solver::CcsdT),
        "UNSUPPORTED",
        "(T)",
    );
    refused(&reference, &halves, with(Solver::Mp2), "UNSUPPORTED", "MP2");
}

/// Settings out of range and a reference that disagrees with itself.
#[test]
fn bad_settings_and_inconsistent_references_are_refused() {
    let chain = hartree_fock(&Ctx::new(), &hydrogen_chain(4, 1.8), "STO-3G");
    let reference = chain.reference();
    let halves = vec![vec![0, 1], vec![2, 3]];
    let exact = with(Solver::Casci);
    for settings in [
        DmetSettings {
            bath_threshold: 0.0,
            ..exact
        },
        DmetSettings {
            bath_threshold: 0.5,
            ..exact
        },
        DmetSettings {
            electron_tolerance: -1.0,
            ..exact
        },
        DmetSettings {
            max_potential_steps: 0,
            ..exact
        },
        DmetSettings {
            ccsd: CcsdSettings {
                frozen_core: Some(1),
                ..CcsdSettings::default()
            },
            ..exact
        },
        DmetSettings {
            scf: ScfSettings {
                convergence: f64::NAN,
                ..ScfSettings::default()
            },
            ..exact
        },
    ] {
        refused(&reference, &halves, settings, "INVALID_INPUT", "");
    }

    let mut short = reference;
    short.eri = &chain.eri[1..];
    refused(&short, &halves, exact, "INVALID_INPUT", "nbf^4");
    let mut unmapped = reference;
    unmapped.function_atoms = &chain.function_atoms[1..];
    refused(&unmapped, &halves, exact, "INVALID_INPUT", "atom map");
    let mut fewer = reference;
    fewer.atoms = 3;
    refused(&fewer, &halves, exact, "INVALID_INPUT", "atom map");
    let mut scaled = chain.coefficients.clone();
    scaled.set(0, 0, scaled.get(0, 0) * 1.01);
    let mut skewed = reference;
    skewed.coefficients = &scaled;
    refused(&skewed, &halves, exact, "INVALID_INPUT", "not orthonormal");
}

/// The exact solver's ceiling is enforced by name before any cluster is
/// solved: water in 6-31G as one fragment is ten electrons in thirteen
/// orbitals, 1 656 369 determinants against a ceiling of 4096.
#[test]
fn a_cluster_above_the_exact_solvers_ceiling_is_refused() {
    let ctx = Ctx::new();
    let water = hartree_fock(&ctx, &WATER, "6-31G");
    let error = dmet::run(
        &ctx,
        &water.reference(),
        &[vec![0, 1, 2]],
        with(Solver::Casci),
    )
    .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("4096"), "{error}");
    assert!(error.to_string().contains("13 orbitals"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// The workspace is admitted against the budget before anything is built
/// and released on every exit; a cancelled context stops the calculation.
#[test]
fn memory_is_admitted_and_released_and_cancellation_is_honoured() {
    let free = Ctx::new();
    let chain = hartree_fock(&free, &hydrogen_chain(4, 1.8), "STO-3G");
    let halves = [vec![0, 1], vec![2, 3]];
    let bytes = dmet::workspace_bytes(4, &[2, 2]).expect("bytes");
    assert_eq!(bytes % (1 << 20), 0);
    assert!(bytes >= 1 << 20);

    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = dmet::run(&short, &chain.reference(), &halves, with(Solver::Casci)).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);

    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    dmet::run(&roomy, &chain.reference(), &halves, with(Solver::Casci)).expect("fits");
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        dmet::run(&cancelled, &chain.reference(), &halves, with(Solver::Casci)).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(cancelled.memory().used(), 0);

    assert!(dmet::workspace_bytes(usize::MAX, &[usize::MAX]).is_err());
}
