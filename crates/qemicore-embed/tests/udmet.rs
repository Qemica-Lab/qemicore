//! Unrestricted one-shot DMET against its theorems, against the restricted
//! module, and against full configuration interaction.
//!
//! Exact statements, each tested against a calculation that shares no
//! embedding code:
//!
//! 1. one fragment that is the whole molecule returns UHF (mean-field
//!    solver), full CI (exact solver) and UHF + UCCSD (coupled cluster);
//! 2. the mean-field solver returns the UHF energy and populations for any
//!    partition;
//! 3. a closed shell passed in unrestricted form gives the restricted
//!    module's numbers for every solver;
//! 4. exchanging the α and β determinants changes nothing.
//!
//! Beyond those the method is an approximation, and its error against full
//! CI for open-shell hydrogen chains is measured and printed, not asserted.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, unrestricted};
use qemicore_embed::dmet::{self, DmetSettings, Partitioning};
use qemicore_embed::fragment::{LocalOrbitals, MinimalBasis};
use qemicore_embed::udmet::{self, UnrestrictedDmetResult};
use qemicore_embed::{ScfSettings, Solver, UnrestrictedReference};
use support::{OpenShell, hartree_fock, hydrogen_chain, in_pool, unrestricted_hartree_fock};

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

/// Linear H3, a doublet.
fn h3() -> OpenShell {
    unrestricted_hartree_fock(&Ctx::new(), &hydrogen_chain(3, 1.8), "STO-3G", 0, 2)
}

/// Linear H4 stretched to 2.5 bohr, a triplet.
fn h4_triplet() -> OpenShell {
    unrestricted_hartree_fock(&Ctx::new(), &hydrogen_chain(4, 2.5), "STO-3G", 0, 3)
}

fn uccsd_total(ctx: &Ctx, system: &OpenShell) -> f64 {
    let settings = with(Solver::Ccsd).ccsd;
    let result = unrestricted::ccsd::run(ctx, &system.cc_reference(), settings).expect("uccsd");
    system.scf_total + result.correlation
}

fn electrons_conserved(result: &UnrestrictedDmetResult, system: &OpenShell) {
    let total: f64 = result
        .fragments
        .iter()
        .map(|f| f.electrons[0] + f.electrons[1])
        .sum();
    assert!((total - (system.alpha + system.beta) as f64).abs() < 1e-8);
    for f in &result.fragments {
        assert_eq!(f.cluster_electrons[0] + f.core_electrons[0], system.alpha);
        assert_eq!(f.cluster_electrons[1] + f.core_electrons[1], system.beta);
    }
}

/// Theorem 1. With every atom in one fragment there is no bath and no core,
/// and the embedding is the identity: UHF, full CI, UHF + UCCSD, each
/// computed directly in the molecule's orbitals.
#[test]
fn one_fragment_holding_the_molecule_returns_uhf_full_ci_and_uccsd() {
    let ctx = Ctx::new();
    for system in [h3(), h4_triplet()] {
        let whole = [(0..system.atoms).collect::<Vec<_>>()];
        let reference = system.reference();

        let mean_field = udmet::run(&ctx, &reference, &whole, with(Solver::MeanField)).expect("mf");
        assert!((mean_field.energy_total - system.scf_total).abs() < 1e-9);
        assert!((mean_field.reference_energy + system.nuclear - system.scf_total).abs() < 1e-9);

        let exact = udmet::run(&ctx, &reference, &whole, with(Solver::Casci)).expect("exact");
        let full_ci = system.full_ci_total(&ctx);
        println!("FCI {full_ci:.10}  DMET {:.10}", exact.energy_total);
        assert!((exact.energy_total - full_ci).abs() < 1e-9);
        assert_eq!(exact.potential_evaluations, 1);
        assert_eq!(exact.fragments[0].bath_orbitals, [0, 0]);
        assert_eq!(exact.fragments[0].core_electrons, [0, 0]);
        assert_eq!(
            exact.fragments[0].cluster_electrons,
            [system.alpha, system.beta]
        );

        let coupled = udmet::run(&ctx, &reference, &whole, with(Solver::Ccsd)).expect("ccsd");
        let direct = uccsd_total(&ctx, &system);
        println!("UCCSD {direct:.10}  DMET {:.10}", coupled.energy_total);
        assert!((coupled.energy_total - direct).abs() < 1e-9);
        assert_eq!(coupled.partitioning, Partitioning::ProjectedAmplitudes);
        assert!(coupled.fragments[0].t1_diagnostic.is_some());
        for result in [&mean_field, &exact, &coupled] {
            let bound = result.embedding_error.as_ref().expect("exact");
            assert_eq!(bound.magnitude().to_bits(), 0.0_f64.to_bits());
            electrons_conserved(result, &system);
        }
    }
}

/// Theorem 2. With the mean-field solver every cluster's UHF is the
/// reference's own restricted to the cluster, so the fragment energies add
/// up to the UHF energy and each fragment holds its reference population of
/// each spin, at zero chemical potential.
#[test]
fn the_mean_field_solver_returns_uhf_for_every_partition() {
    let ctx = Ctx::new();
    let system = h4_triplet();
    let reference = system.reference();
    for fragments in [
        vec![vec![0], vec![1], vec![2], vec![3]],
        vec![vec![0, 1], vec![2, 3]],
        vec![vec![0, 3], vec![1, 2]],
    ] {
        let result = udmet::run(&ctx, &reference, &fragments, with(Solver::MeanField)).expect("mf");
        assert!(
            (result.energy_total - system.scf_total).abs() < 1e-9,
            "{fragments:?}: {} vs {}",
            result.energy_total,
            system.scf_total
        );
        assert_eq!(result.chemical_potential.to_bits(), 0.0_f64.to_bits());
        for fragment in &result.fragments {
            for spin in 0..2 {
                assert!(
                    (fragment.electrons[spin] - fragment.mean_field_electrons[spin]).abs() < 1e-9
                );
            }
        }
        electrons_conserved(&result, &system);
    }
}

/// A spin with no electrons: H2+ has one α electron and no β. One fragment
/// returns full CI from both the exact and the coupled-cluster solver (CCSD
/// is exact for one electron), and the mean-field solver returns UHF for
/// one-atom fragments.
#[test]
fn a_spin_with_no_electrons_is_embedded() {
    let ctx = Ctx::new();
    let system = unrestricted_hartree_fock(&ctx, &hydrogen_chain(2, 2.0), "STO-3G", 1, 2);
    assert_eq!((system.alpha, system.beta), (1, 0));
    let reference = system.reference();
    let full_ci = system.full_ci_total(&ctx);
    for solver in [Solver::Casci, Solver::Ccsd] {
        let result = udmet::run(&ctx, &reference, &[vec![0, 1]], with(solver)).expect("whole");
        assert!((result.energy_total - full_ci).abs() < 1e-9, "{solver:?}");
    }
    let split = udmet::run(
        &ctx,
        &reference,
        &[vec![0], vec![1]],
        with(Solver::MeanField),
    )
    .expect("split");
    assert!((split.energy_total - system.scf_total).abs() < 1e-9);
    for fragment in &split.fragments {
        assert_eq!(fragment.bath_orbitals[1], 0);
        assert_eq!(fragment.cluster_electrons[1], 0);
    }
}

/// Theorem 3. A closed shell in unrestricted form has the same bath in both
/// spins, and the spin-orbital Hamiltonian and energy reduce to the
/// restricted ones: the restricted module, which shares no solver and no
/// partition code with this one, gives the same energies.
#[test]
fn a_closed_shell_gives_the_restricted_numbers() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let restricted = chain.reference();
    let unrestricted = UnrestrictedReference::from_restricted(&restricted);
    for fragments in [
        vec![vec![0], vec![1], vec![2], vec![3]],
        vec![vec![0, 1], vec![2, 3]],
    ] {
        for solver in [Solver::MeanField, Solver::Casci, Solver::Ccsd] {
            let r = dmet::run(&ctx, &restricted, &fragments, with(solver)).expect("dmet");
            let u = udmet::run(&ctx, &unrestricted, &fragments, with(solver)).expect("udmet");
            println!(
                "{solver:?} {fragments:?}: restricted {:.12} unrestricted {:.12}",
                r.energy_total, u.energy_total
            );
            assert!((r.energy_total - u.energy_total).abs() < 1e-10);
            assert!((r.chemical_potential - u.chemical_potential).abs() < 1e-8);
            for (a, b) in r.fragments.iter().zip(&u.fragments) {
                assert!((a.energy - b.energy).abs() < 1e-10);
                assert!((a.electrons - b.electrons[0] - b.electrons[1]).abs() < 1e-9);
                assert_eq!(a.bath_orbitals, b.bath_orbitals[0]);
                assert_eq!(a.bath_orbitals, b.bath_orbitals[1]);
            }
        }
    }
}

/// Theorem 4. The Hamiltonian does not distinguish the spins, so the
/// doublet with its α and β determinants exchanged (`S_z → −S_z`) has the
/// same embedding energy.
#[test]
fn exchanging_the_spins_changes_nothing() {
    let ctx = Ctx::new();
    let system = h3();
    let reference = system.reference();
    let flipped = UnrestrictedReference {
        alpha_coefficients: reference.beta_coefficients,
        beta_coefficients: reference.alpha_coefficients,
        alpha: reference.beta,
        beta: reference.alpha,
        ..reference
    };
    let fragments = [vec![0], vec![1], vec![2]];
    for solver in [Solver::Casci, Solver::Ccsd] {
        let a = udmet::run(&ctx, &reference, &fragments, with(solver)).expect("a");
        let b = udmet::run(&ctx, &flipped, &fragments, with(solver)).expect("b");
        assert!((a.energy_total - b.energy_total).abs() < 1e-10);
        for (x, y) in a.fragments.iter().zip(&b.fragments) {
            assert!((x.electrons[0] - y.electrons[1]).abs() < 1e-9);
            assert!((x.electrons[1] - y.electrons[0]).abs() < 1e-9);
        }
    }
}

/// Theorem 5. When fragment plus bath is the whole one-particle space of
/// each spin, every cluster's ground state is the molecule's, and the exact
/// solver returns full CI at zero chemical potential. The determinant here
/// is spin broken on purpose — the HOMO and LUMO of the restricted solution
/// rotated by `+0.3` rad for α and `−0.3` rad for β — so the α and β baths
/// are different orbitals and every spin-dependent part of the cluster
/// Hamiltonian is exercised. (Any determinant is a valid reference for this
/// statement; it need not be a UHF solution.)
#[test]
fn clusters_that_span_the_space_give_full_ci_for_a_spin_broken_determinant() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 2.5), "STO-3G");
    let rotated = |angle: f64| {
        let mut c = chain.coefficients.clone();
        let (sine, cosine) = angle.sin_cos();
        for mu in 0..c.rows() {
            let (homo, lumo) = (chain.coefficients.get(mu, 1), chain.coefficients.get(mu, 2));
            c.set(mu, 1, cosine * homo + sine * lumo);
            c.set(mu, 2, -sine * homo + cosine * lumo);
        }
        c
    };
    let (alpha, beta) = (rotated(0.3), rotated(-0.3));
    let reference = UnrestrictedReference {
        alpha_coefficients: &alpha,
        beta_coefficients: &beta,
        ..UnrestrictedReference::from_restricted(&chain.reference())
    };
    let result = udmet::run(
        &ctx,
        &reference,
        &[vec![0, 1], vec![2, 3]],
        with(Solver::Casci),
    )
    .expect("dmet");
    let full_ci = chain.full_ci_total(&ctx);
    println!("FCI {full_ci:.12}  DMET {:.12}", result.energy_total);
    assert!((result.energy_total - full_ci).abs() < 1e-9);
    assert_eq!(result.chemical_potential.to_bits(), 0.0_f64.to_bits());
    for fragment in &result.fragments {
        assert_eq!(fragment.bath_orbitals, [2, 2]);
        assert_eq!(fragment.core_electrons, [0, 0]);
    }
    // The two baths differ: the fragments' α and β populations are not the
    // same.
    let f = &result.fragments[0];
    assert!((f.mean_field_electrons[0] - f.mean_field_electrons[1]).abs() > 1e-3);
}

/// Measured, not a theorem: open-shell hydrogen chains against full CI with
/// fragments of one and two atoms. Only the electron count, which the fitted
/// potential fixes, is asserted.
#[test]
fn open_shell_chains_against_full_ci_are_measured() {
    let ctx = Ctx::new();
    let cases: [(&str, OpenShell, Vec<Vec<Vec<usize>>>); 3] = [
        (
            "H3 doublet, 1.8 bohr",
            h3(),
            vec![vec![vec![0], vec![1], vec![2]]],
        ),
        (
            "H4 triplet, 2.5 bohr",
            h4_triplet(),
            vec![
                vec![vec![0], vec![1], vec![2], vec![3]],
                vec![vec![0, 1], vec![2, 3]],
            ],
        ),
        (
            "H5 doublet, 2.0 bohr",
            unrestricted_hartree_fock(&ctx, &hydrogen_chain(5, 2.0), "STO-3G", 0, 2),
            vec![
                vec![vec![0], vec![1], vec![2], vec![3], vec![4]],
                vec![vec![0, 1], vec![2], vec![3, 4]],
            ],
        ),
    ];
    for (name, system, partitions) in cases {
        let full_ci = system.full_ci_total(&ctx);
        for fragments in partitions {
            let exact = udmet::run(&ctx, &system.reference(), &fragments, with(Solver::Casci))
                .expect("exact");
            let coupled = udmet::run(&ctx, &system.reference(), &fragments, with(Solver::Ccsd))
                .expect("ccsd");
            println!(
                "{name} {fragments:?}: UHF − FCI {:+.3e}, DMET(FCI) − FCI {:+.3e} (mu {:+.5}), \
                 DMET(UCCSD) − FCI {:+.3e}",
                system.scf_total - full_ci,
                exact.energy_total - full_ci,
                exact.chemical_potential,
                coupled.energy_total - full_ci
            );
            assert!(exact.electron_error.abs() <= 1e-8);
            assert!(exact.embedding_error.is_none());
            electrons_conserved(&exact, &system);
        }
    }
}

/// Every solver's result is the same bit for bit in pools of 1, 2 and 4
/// workers.
#[test]
fn results_are_bitwise_identical_for_any_thread_count() {
    let system = h3();
    let fragments = [vec![0], vec![1, 2]];
    for solver in [Solver::Casci, Solver::Ccsd] {
        let energies: Vec<u64> = [1, 2, 4]
            .into_iter()
            .map(|threads| {
                in_pool(threads, || {
                    udmet::run(&Ctx::new(), &system.reference(), &fragments, with(solver))
                        .expect("udmet")
                        .energy_total
                        .to_bits()
                })
            })
            .collect();
        assert!(energies.windows(2).all(|w| w[0] == w[1]), "{solver:?}");
    }
}

/// Refusals: the solvers without a partition, bath truncation, intrinsic
/// orbitals, malformed fragments, an inconsistent reference, bad settings.
#[test]
fn malformed_input_is_refused() {
    let ctx = Ctx::new();
    let system = h3();
    let reference = system.reference();
    let all = [vec![0], vec![1], vec![2]];
    let code = |result: qemicore_common::Result<UnrestrictedDmetResult>| {
        result.expect_err("refused").code()
    };

    assert_eq!(
        code(udmet::run(&ctx, &reference, &all, with(Solver::Mp2))),
        "UNSUPPORTED"
    );
    assert_eq!(
        code(udmet::run(&ctx, &reference, &all, with(Solver::CcsdT))),
        "UNSUPPORTED"
    );
    let truncated = DmetSettings {
        bath_truncation: 0.05,
        ..with(Solver::Casci)
    };
    assert_eq!(
        code(udmet::run(&ctx, &reference, &all, truncated)),
        "UNSUPPORTED"
    );
    let mol = qemicore_mol::Molecule::new(
        hydrogen_chain(3, 1.8)
            .iter()
            .map(|(symbol, [x, y, z])| {
                qemicore_mol::Atom::new(symbol, qemicore_mol::Point::bohr(*x, *y, *z))
                    .expect("atom")
            })
            .collect(),
        0,
        2,
    )
    .expect("molecule");
    let sto3g = qemicore_basis::BasisSet::build("STO-3G", &mol).expect("basis");
    let minimal = MinimalBasis::sto3g(&ctx, &mol, &sto3g).expect("minimal");
    assert_eq!(
        code(udmet::run_with(
            &ctx,
            &reference,
            &all,
            LocalOrbitals::Intrinsic(&minimal),
            with(Solver::Casci)
        )),
        "UNSUPPORTED"
    );

    for fragments in [
        vec![vec![0], vec![1]],
        vec![vec![0, 1], vec![1, 2]],
        vec![vec![0], vec![1], vec![5]],
        vec![],
    ] {
        assert_eq!(
            code(udmet::run(
                &ctx,
                &reference,
                &fragments,
                with(Solver::Casci)
            )),
            "INVALID_INPUT",
            "{fragments:?}"
        );
    }
    let nobody = UnrestrictedReference {
        alpha: 0,
        beta: 0,
        ..reference
    };
    assert_eq!(
        code(udmet::run(&ctx, &nobody, &all, with(Solver::Casci))),
        "INVALID_INPUT"
    );
    let too_many = UnrestrictedReference {
        alpha: 4,
        ..reference
    };
    assert_eq!(
        code(udmet::run(&ctx, &too_many, &all, with(Solver::Casci))),
        "INVALID_INPUT"
    );
    let narrow = qemicore_tensor::dense::Matrix::zeros(3, 2);
    let mismatched = UnrestrictedReference {
        beta_coefficients: &narrow,
        ..reference
    };
    assert_eq!(
        code(udmet::run(&ctx, &mismatched, &all, with(Solver::Casci))),
        "INVALID_INPUT"
    );
    let bad = DmetSettings {
        bath_threshold: 0.0,
        ..with(Solver::Casci)
    };
    assert_eq!(
        code(udmet::run(&ctx, &reference, &all, bad)),
        "INVALID_INPUT"
    );
}

/// The exact solver's ceiling, memory admission and cancellation.
#[test]
fn the_ceiling_memory_and_cancellation_are_honoured() {
    let ctx = Ctx::new();
    let system = h3();
    let reference = system.reference();
    let all = [vec![0], vec![1], vec![2]];
    // Water in 6-31G as one fragment is 13 orbitals of each spin with five
    // electrons each, 1287² determinants.
    let water = hartree_fock(
        &ctx,
        &[
            ("O", [0.0, -0.143_225_816_552, 0.0]),
            ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ],
        "6-31G",
    );
    let open = UnrestrictedReference::from_restricted(&water.reference());
    let error = udmet::run(&ctx, &open, &[vec![0, 1, 2]], with(Solver::Casci)).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("4096"), "{error}");
    assert_eq!(ctx.memory().used(), 0);

    let bytes = udmet::workspace_bytes(3, &[1, 1, 1]).expect("bytes");
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = udmet::run(&short, &reference, &all, with(Solver::Casci)).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    udmet::run(&roomy, &reference, &all, with(Solver::Casci)).expect("admitted");
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = udmet::run(&cancelled, &reference, &all, with(Solver::Casci)).unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);
}
