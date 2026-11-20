//! Self-consistent DMET against its theorems, against full configuration
//! interaction, and against one-shot DMET.
//!
//! Exact statements, each checked against a calculation that shares no
//! embedding code: one fragment holding the molecule returns full CI; a
//! Hamiltonian without two-electron interaction is embedded exactly, with
//! the potential staying at zero; the mean-field solver stops after one solve
//! at Hartree–Fock. The first solve is one-shot DMET bit for bit. Beyond
//! those the self-consistency is an approximation, and whether it brings
//! the energy closer to full CI is measured here, not assumed — on these
//! hydrogen systems in STO-3G it mostly does **not**.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_embed::dmet::{self, DmetSettings};
use qemicore_embed::sc_dmet::{self, Fit, Potential, ScDmetSettings};
use qemicore_embed::{ScfSettings, Solver};
use qemicore_tensor::linalg;
use support::{Molecular, hartree_fock, hydrogen_chain, in_pool};

fn settings(potential: Potential, fit: Fit) -> ScDmetSettings {
    ScDmetSettings {
        potential,
        fit,
        ..ScDmetSettings::default()
    }
}

fn pieces(atoms: usize, size: usize) -> Vec<Vec<usize>> {
    (0..atoms / size)
        .map(|k| (k * size..(k + 1) * size).collect())
        .collect()
}

/// A ring of `n` hydrogen atoms with bonds `bond` bohr long.
fn ring(n: usize, bond: f64) -> Vec<(&'static str, [f64; 3])> {
    let radius = bond / (2.0 * (std::f64::consts::PI / n as f64).sin());
    (0..n)
        .map(|k| {
            let t = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            ("H", [radius * t.cos(), radius * t.sin(), 0.0])
        })
        .collect()
}

/// The first solve uses the reference determinant itself, so it is one-shot
/// DMET bit for bit, for both solvers that the loop accepts.
#[test]
fn the_first_solve_is_one_shot_dmet_bit_for_bit() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let fragments = pieces(6, 2);
    for solver in [Solver::Casci, Solver::MeanField] {
        let inner = DmetSettings {
            solver,
            ..DmetSettings::default()
        };
        let one = dmet::run(&ctx, &chain.reference(), &fragments, inner).expect("one-shot");
        let sc = sc_dmet::run(
            &ctx,
            &chain.reference(),
            &fragments,
            ScDmetSettings {
                dmet: inner,
                ..settings(Potential::Diagonal, Fit::FragmentAndBath)
            },
        )
        .expect("sc");
        assert_eq!(sc.one_shot_energy.to_bits(), one.energy_total.to_bits());
        assert_eq!(
            sc.history[0].energy_total.to_bits(),
            one.energy_total.to_bits()
        );
        assert_eq!(
            sc.history[0].chemical_potential.to_bits(),
            one.chemical_potential.to_bits()
        );
    }
}

/// With every atom in one fragment every cluster is the molecule, whatever
/// the potential: the energy is full CI (computed in the canonical orbitals
/// by `casci`) at every solve. The potential does not vanish — no
/// determinant has the correlated density — and is recorded: it stops
/// changing after the second solve.
#[test]
fn one_fragment_holding_the_molecule_returns_full_ci() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let full_ci = chain.full_ci_total(&ctx);
    for (potential, fit) in [
        (Potential::Full, Fit::FragmentAndBath),
        (Potential::Diagonal, Fit::Fragment),
    ] {
        let sc = sc_dmet::run(
            &ctx,
            &chain.reference(),
            &[vec![0, 1, 2, 3]],
            settings(potential, fit),
        )
        .expect("sc");
        let largest = sc.correlation_potential.max_abs();
        println!(
            "{potential:?}: FCI {full_ci:.10} SC-DMET {:.10} solves {} |u| {largest:.3e} residual {:.3e}",
            sc.dmet.energy_total,
            sc.history.len(),
            sc.fit_residual
        );
        for step in &sc.history {
            assert!((step.energy_total - full_ci).abs() < 1e-9);
        }
        assert!(sc.history.len() <= 3);
        assert!(largest > 1e-3, "the potential does not vanish: {largest:e}");
        assert_eq!(
            sc.dmet
                .embedding_error
                .expect("identity")
                .magnitude()
                .to_bits(),
            0.0_f64.to_bits()
        );
    }
}

/// The hydrogen chain's one-electron Hamiltonian with every two-electron
/// integral set to zero, and its exact ground state: the lowest orbitals of
/// `h C = S C ε`, found here by `S^{-1/2}` and a symmetric
/// eigendecomposition, with energy `2 Σ ε_i` plus the nuclear repulsion.
fn without_interaction(ctx: &Ctx, mol: &Molecular) -> (Molecular, f64) {
    let x = linalg::sqrt_inv_sym(ctx, &mol.overlap, 1e-10).expect("S^-1/2");
    let transformed = x
        .transpose()
        .matmul(&mol.core.matmul(&x).expect("hx"))
        .expect("xhx");
    let mut symmetric = transformed.clone();
    let n = symmetric.rows();
    for i in 0..n {
        for j in 0..n {
            symmetric.set(i, j, 0.5 * (transformed.get(i, j) + transformed.get(j, i)));
        }
    }
    let (energies, vectors) = linalg::eigh(ctx, &symmetric).expect("eigh");
    let coefficients = x.matmul(&vectors).expect("C");
    let exact = 2.0 * energies[..mol.occupied].iter().sum::<f64>() + mol.nuclear;
    (
        Molecular {
            core: mol.core.clone(),
            overlap: mol.overlap.clone(),
            eri: vec![0.0; mol.eri.len()],
            coefficients,
            orbital_energies: energies,
            occupied: mol.occupied,
            nuclear: mol.nuclear,
            scf_total: exact,
            function_atoms: mol.function_atoms.clone(),
            atoms: mol.atoms,
        },
        exact,
    )
}

/// Without interaction every cluster's ground state is the low-level
/// determinant, the fit finds nothing to change, and the energy is exact
/// for any fragments: one solve, a potential that stays at zero.
#[test]
fn without_interaction_the_embedding_is_exact_and_the_potential_stays_zero() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "STO-3G");
    let (free, exact) = without_interaction(&ctx, &chain);
    for size in [1, 2] {
        for fit in [Fit::Fragment, Fit::FragmentAndBath] {
            let sc = sc_dmet::run(
                &ctx,
                &free.reference(),
                &pieces(6, size),
                settings(Potential::Full, fit),
            )
            .expect("sc");
            println!(
                "fragments of {size}, {fit:?}: error {:+.3e} change {:.3e}",
                sc.dmet.energy_total - exact,
                sc.potential_change
            );
            assert!((sc.dmet.energy_total - exact).abs() < 1e-9);
            assert_eq!(sc.history.len(), 1);
            assert!(sc.potential_change < 1e-8);
            assert!(sc.fit_residual < 1e-8);
        }
    }
}

/// The mean-field solver returns the low-level density in every cluster:
/// one solve, Hartree–Fock's energy.
#[test]
fn the_mean_field_solver_stops_at_once_at_hartree_fock() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let sc = sc_dmet::run(
        &ctx,
        &chain.reference(),
        &pieces(6, 2),
        ScDmetSettings {
            dmet: DmetSettings {
                solver: Solver::MeanField,
                scf: ScfSettings {
                    convergence: 1e-10,
                    ..ScfSettings::default()
                },
                ..DmetSettings::default()
            },
            ..ScDmetSettings::default()
        },
    )
    .expect("sc");
    assert!((sc.dmet.energy_total - chain.scf_total).abs() < 1e-8);
    assert_eq!(sc.history.len(), 1);
    assert!(sc.dmet.embedding_error.is_some());
}

/// The approximation, measured: SC-DMET against full CI (400 determinants)
/// and against one-shot DMET, six hydrogen atoms in STO-3G, exact cluster
/// solver, Löwdin fragments. Errors in Eh:
///
/// ```text
///                        one-shot   full u, fragment   full u, frag+bath   diag u, frag+bath
/// chain 1.4, 1 atom      +5.60e-3   +6.55e-3           +6.25e-3            +6.25e-3
/// chain 1.4, 2 atoms     +3.40e-3   -6.91e-4           +3.75e-3            +5.25e-3
/// chain 1.8, 1 atom      +3.79e-4   +1.42e-3           +1.06e-3            +1.06e-3
/// chain 1.8, 2 atoms     +4.18e-3   -2.55e-3           refused (40 solves) +5.26e-3
/// chain 2.4, 2 atoms     +5.50e-3   -3.19e-3           +3.42e-3            +4.77e-3
/// ring 1.8, 1 atom       -3.39e-3   -3.39e-3 (u = 0 by symmetry, one solve)
/// ring 1.8, 2 atoms      +6.59e-3   +2.65e-4           +7.05e-3            +6.59e-3
/// ring 2.4, 2 atoms      +6.01e-3   -4.42e-3           +6.01e-3            +6.01e-3
/// ```
///
/// Self-consistency is not an improvement here in general: with one-atom
/// fragments it moves the energy away from full CI, and with two-atom
/// fragments only the full potential fitted on the fragment block improves
/// on one shot (by a factor between 1.3 and 25), overshooting below full CI
/// in four of five cases. Asserted are the bit-level identity of the ring's
/// symmetric case and the measured direction of the two chain-1.4 rows.
#[test]
fn self_consistency_against_full_ci_is_measured() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let full_ci = chain.full_ci_total(&ctx);
    let correlation = (full_ci - chain.scf_total).abs();
    let mut measured = Vec::new();
    for size in [1, 2] {
        let fragments = pieces(6, size);
        let one = dmet::run(
            &ctx,
            &chain.reference(),
            &fragments,
            DmetSettings::default(),
        )
        .expect("one-shot")
        .energy_total
            - full_ci;
        let sc = sc_dmet::run(
            &ctx,
            &chain.reference(),
            &fragments,
            settings(Potential::Full, Fit::Fragment),
        )
        .expect("sc");
        let error = sc.dmet.energy_total - full_ci;
        println!(
            "chain 1.4, {size} atoms: one-shot {one:+.3e} SC {error:+.3e} solves {} residual {:.2e} dN {:+.1e}",
            sc.history.len(),
            sc.fit_residual,
            sc.dmet.electron_error
        );
        assert!(sc.dmet.electron_error.abs() <= 1e-8);
        assert!(
            sc.fit_residual < 1e-8,
            "the fragment block is fitted exactly"
        );
        assert!(error.abs() < 0.15 * correlation);
        measured.push((one.abs(), error.abs()));
    }
    assert!(measured[0].1 > measured[0].0, "one atom: SC is worse");
    assert!(measured[1].1 < measured[1].0, "two atoms: SC is better");

    let symmetric = hartree_fock(&ctx, &ring(6, 1.8), "STO-3G");
    let fragments = pieces(6, 1);
    let one = dmet::run(
        &ctx,
        &symmetric.reference(),
        &fragments,
        DmetSettings::default(),
    )
    .expect("one-shot");
    let sc = sc_dmet::run(
        &ctx,
        &symmetric.reference(),
        &fragments,
        settings(Potential::Full, Fit::Fragment),
    )
    .expect("sc");
    assert_eq!(sc.history.len(), 1);
    assert_eq!(
        sc.correlation_potential.max_abs().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(sc.dmet.energy_total.to_bits(), one.energy_total.to_bits());
}

/// A loop that has not converged by its iteration limit is refused with
/// the last change of the potential, not returned.
#[test]
fn the_iteration_limit_is_a_refusal() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let error = sc_dmet::run(
        &ctx,
        &chain.reference(),
        &pieces(6, 2),
        ScDmetSettings {
            max_iterations: 2,
            ..settings(Potential::Full, Fit::Fragment)
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "SCF_NO_CONV", "{error}");
    assert!(error.to_string().contains("sc_dmet"), "{error}");
    assert_eq!(ctx.memory().used(), 0);

    // A fit allowed one step cannot converge.
    let error = sc_dmet::run(
        &ctx,
        &chain.reference(),
        &pieces(6, 2),
        ScDmetSettings {
            fit_steps: 1,
            ..settings(Potential::Full, Fit::FragmentAndBath)
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(
        error.to_string().contains("fit did not converge"),
        "{error}"
    );
}

/// What the loop cannot honour is refused by name.
#[test]
fn unavailable_solvers_bad_settings_and_unconverged_references_are_refused() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let reference = chain.reference();
    let halves = pieces(4, 2);
    let with = |solver| ScDmetSettings {
        dmet: DmetSettings {
            solver,
            ..DmetSettings::default()
        },
        ..ScDmetSettings::default()
    };
    for (solver, needle) in [
        (Solver::Ccsd, "CCSD"),
        (Solver::CcsdT, "(T)"),
        (Solver::Mp2, "MP2"),
    ] {
        let error = sc_dmet::run(&ctx, &reference, &halves, with(solver)).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(error.to_string().contains(needle), "{error}");
    }
    let base = ScDmetSettings::default();
    for bad in [
        ScDmetSettings {
            potential_convergence: 0.0,
            ..base
        },
        ScDmetSettings {
            max_iterations: 0,
            ..base
        },
        ScDmetSettings {
            damping: 1.5,
            ..base
        },
        ScDmetSettings {
            fit_steps: 0,
            ..base
        },
        ScDmetSettings {
            fit_step_tolerance: f64::NAN,
            ..base
        },
        ScDmetSettings {
            dmet: DmetSettings {
                bath_truncation: 0.5,
                ..DmetSettings::default()
            },
            ..base
        },
    ] {
        let error = sc_dmet::run(&ctx, &reference, &halves, bad).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    }
    // An orthonormal determinant that is not the aufbau ground state of its
    // own Fock operator: the highest occupied and lowest empty orbitals
    // rotated into each other.
    let mut rotated = chain.coefficients.clone();
    let (i, a) = (chain.occupied - 1, chain.occupied);
    let (sine, cosine) = 0.05_f64.sin_cos();
    for mu in 0..rotated.rows() {
        let (x, y) = (rotated.get(mu, i), rotated.get(mu, a));
        rotated.set(mu, i, cosine * x - sine * y);
        rotated.set(mu, a, sine * x + cosine * y);
    }
    let mut unconverged = reference;
    unconverged.coefficients = &rotated;
    let error = sc_dmet::run(&ctx, &unconverged, &halves, base).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("aufbau"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// The workspace is admitted before anything is built and released on
/// every exit; cancellation stops the loop; one, two and eight workers give
/// the same bits.
#[test]
fn memory_cancellation_and_worker_count() {
    let chain = hartree_fock(&Ctx::new(), &hydrogen_chain(6, 1.4), "STO-3G");
    let fragments = pieces(6, 2);
    let base = settings(Potential::Full, Fit::FragmentAndBath);
    let bytes = sc_dmet::workspace_bytes(6, &[2, 2, 2], Potential::Full).expect("bytes");
    assert!(bytes > dmet::workspace_bytes(6, &[2, 2, 2]).expect("dmet bytes"));
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = sc_dmet::run(&short, &chain.reference(), &fragments, base).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = sc_dmet::run(&cancelled, &chain.reference(), &fragments, base).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert!(sc_dmet::workspace_bytes(usize::MAX, &[usize::MAX], Potential::Full).is_err());

    let bits = |threads| {
        in_pool(threads, || {
            let ctx = Ctx::new();
            let sc = sc_dmet::run(&ctx, &chain.reference(), &fragments, base).expect("sc");
            assert_eq!(ctx.memory().used(), 0);
            let mut out = vec![sc.dmet.energy_total.to_bits(), sc.fit_residual.to_bits()];
            out.extend(
                sc.correlation_potential
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits()),
            );
            out.extend(sc.history.iter().map(|h| h.energy_total.to_bits()));
            out
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}
