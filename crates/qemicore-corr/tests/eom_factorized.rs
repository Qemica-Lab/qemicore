//! Factorised singlet EOM-CCSD against the dense module and against full
//! configuration interaction, and what the entry point promises besides an
//! energy: memory, refusals, cancellation, thread independence.

mod factorized_support;

use std::sync::Arc;

use factorized_support::{Molecular, molecular, molecule, tight, water};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::eom::{self, EomResult, EomSettings, Spin, factorized as eom_factorized};
use qemicore_corr::cc::factorized::{self, Dimensions, Factors};
use qemicore_corr::cc::{CcsdResult, CcsdSettings, ccsd};
use qemicore_corr::sci;
use qemicore_ints::df;
use qemicore_tensor::linalg;

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

fn lithium_hydride() -> Vec<(&'static str, [f64; 3])> {
    vec![("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.015])]
}

fn settings(singlets: usize) -> EomSettings {
    EomSettings {
        singlets,
        residual_tolerance: 1e-9,
        energy_tolerance: 1e-11,
        ..EomSettings::default()
    }
}

fn frozen(n: Option<usize>) -> CcsdSettings {
    CcsdSettings {
        frozen_core: n,
        ..tight()
    }
}

/// Dense CCSD and EOM-CCSD.
fn dense(ctx: &Ctx, mol: &Molecular, core: Option<usize>, eom: &EomSettings) -> EomResult {
    let ground = ccsd::run(ctx, &mol.dense(), frozen(core)).expect("dense ccsd");
    eom::run(ctx, &mol.dense(), &ground, None, eom).expect("dense eom")
}

/// Factorised CCSD and EOM-CCSD on `reference`.
fn factorised(
    ctx: &Ctx,
    reference: &factorized::Reference<'_>,
    core: Option<usize>,
    eom: &EomSettings,
) -> (CcsdResult, eom_factorized::FactorizedEom) {
    let ground = factorized::ccsd::run(ctx, reference, frozen(core)).expect("factorised ccsd");
    let excited =
        eom_factorized::run(ctx, reference, &ground.ccsd, eom).expect("factorised eom-ccsd");
    (ground.ccsd, excited)
}

/// With exact Cholesky vectors every root, its reference weight, singles
/// weight and eigenvector are the dense module's.
#[test]
fn with_exact_cholesky_vectors_every_root_is_the_dense_one() {
    let ctx = Ctx::new();
    for (name, atoms, basis, core) in [
        ("water/6-31G fc", water(0.0).to_vec(), "6-31G", Some(1)),
        ("LiH/6-31G", lithium_hydride(), "6-31G", None),
        ("LiH/STO-3G", lithium_hydride(), "STO-3G", None),
    ] {
        let mol = molecular(&ctx, &molecule(&atoms, 0), basis);
        let eom = settings(4);
        let want = dense(&ctx, &mol, core, &eom);
        let cholesky = mol.cholesky(&ctx, EXACT);
        let reference = mol.factorised(Factors::from_cholesky(&cholesky, EXACT));
        let (_, got) = factorised(&ctx, &reference, core, &eom);
        let got = &got.eom;
        assert_eq!(got.states.len(), want.states.len());
        assert!((got.ground_state_energy - want.ground_state_energy).abs() < 1e-10);
        let mut worst = 0.0_f64;
        let mut worst_vector = 0.0_f64;
        let energies: Vec<f64> = want.states.iter().map(|s| s.excitation_energy).collect();
        for (k, (here, there)) in got.states.iter().zip(&want.states).enumerate() {
            assert_eq!(here.spin, Spin::Singlet);
            worst = worst.max((here.excitation_energy - there.excitation_energy).abs());
            // Within a degenerate level the individual vectors are arbitrary.
            let degenerate = energies
                .iter()
                .enumerate()
                .any(|(j, e)| j != k && (e - there.excitation_energy).abs() < 1e-6);
            if degenerate {
                continue;
            }
            assert!((here.r0 - there.r0).abs() < 1e-8, "{name}: r0");
            assert!((here.singles_weight - there.singles_weight).abs() < 1e-8);
            for (a, b) in here
                .singles
                .iter()
                .chain(&here.doubles)
                .zip(there.singles.iter().chain(&there.doubles))
            {
                worst_vector = worst_vector.max((a - b).abs());
            }
            assert!(here.transition.is_none());
        }
        let roots: Vec<f64> = got.states.iter().map(|s| s.excitation_energy).collect();
        println!(
            "{name}: o {} v {} rank {}; roots {roots:.8?}; worst |dω| {worst:.1e}, worst \
             eigenvector element {worst_vector:.1e}",
            got.active_occupied, got.virtuals, cholesky.rank
        );
        assert!(worst < 1e-10, "{name}: {worst:e}");
        assert!(worst_vector < 1e-7, "{name}: {worst_vector:e}");
        assert_eq!(got.frozen_core, want.frozen_core);
        assert!(got.lambda.is_none());
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// With coarse factors the excited states are EOM-CCSD of the Hamiltonian the
/// factors describe, and the dense module run on that Hamiltonian — the
/// array `Σ_Q B^Q_μν B^Q_λσ` written out, `H̄` built from its stored blocks
/// over spin orbitals — is an independent evaluation of every term the
/// factorised product contracts from the factors, the `(ia|bc)` ones among
/// them. Water/6-31G, frozen core, at a Cholesky threshold of `1e-3`, where
/// the factors miss the exact integrals by up to a milli-Hartree.
#[test]
fn with_coarse_factors_every_root_is_the_dense_one_on_the_integrals_they_stand_for() {
    const COARSE: f64 = 1e-3;
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, COARSE);
    let eri = mol.reconstructed(&cholesky);
    let eom = settings(3);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, COARSE));
    let (_, got) = factorised(&ctx, &reference, Some(1), &eom);
    let on_factors = qemicore_corr::cc::Reference {
        eri: &eri,
        ..mol.dense()
    };
    let ground = ccsd::run(&ctx, &on_factors, frozen(Some(1))).expect("dense ccsd");
    let want = eom::run(&ctx, &on_factors, &ground, None, &eom).expect("dense eom");
    let exact = dense(&ctx, &mol, Some(1), &eom);
    assert_eq!(got.eom.states.len(), want.states.len());
    let (mut worst, mut moved) = (0.0_f64, f64::INFINITY);
    for ((here, there), truth) in got.eom.states.iter().zip(&want.states).zip(&exact.states) {
        worst = worst.max((here.excitation_energy - there.excitation_energy).abs());
        moved = moved.min((here.excitation_energy - truth.excitation_energy).abs());
    }
    let roots: Vec<f64> = got.eom.states.iter().map(|s| s.excitation_energy).collect();
    println!(
        "water/6-31G fc, Cholesky {COARSE:e} (rank {}): roots {roots:.10?}; worst |dω| against \
         the dense module on the same integrals {worst:.1e}, least against the exact integrals \
         {moved:.1e}",
        cholesky.rank
    );
    assert!(
        (got.eom.ground_state_energy - (ground.reference_energy + ground.correlation)).abs()
            < 1e-10
    );
    assert!(moved > 1e-7, "the coarse factors should move every root");
    assert!(worst < 1e-10, "{worst:e}");
    assert_eq!(ctx.memory().used(), 0);
}

/// For two electrons singles and doubles are every excitation there is:
/// every singlet root is a full-CI singlet, found here by diagonalising the
/// determinant Hamiltonian of the integrals whole.
#[test]
fn for_two_electrons_every_singlet_is_a_full_ci_singlet() {
    let ctx = Ctx::new();
    let mol = molecular(
        &ctx,
        &molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0),
        "6-31G",
    );
    let n = mol.nmo();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..n).collect(),
        electrons: 2,
    };
    let h = active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
        .expect("active Hamiltonian");
    let sector = Sector { alpha: 1, beta: 1 };
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    let determinants: Vec<u64> = (0..1_u64 << (2 * n))
        .filter(|s| (s & alpha_mask).is_power_of_two() && (s & !alpha_mask).is_power_of_two())
        .collect();
    let matrix = sci::hamiltonian_matrix(&ctx, &h, sector, &determinants).expect("matrix");
    let (energies, vectors) = linalg::eigh(&ctx, &matrix).expect("eigh");
    let singlets: Vec<f64> = (0..energies.len())
        .filter(|&k| {
            sci::spin_squared(&ctx, n, &determinants, vectors.column(k))
                .expect("spin")
                .abs()
                < 1e-6
        })
        .map(|k| energies[k])
        .collect();
    let exact: Vec<f64> = singlets[1..].iter().map(|e| e - singlets[0]).collect();
    let v = n - 1;
    assert_eq!(exact.len(), v + v * (v + 1) / 2);

    let cholesky = mol.cholesky(&ctx, EXACT);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, EXACT));
    let (ground, got) = factorised(&ctx, &reference, None, &settings(exact.len()));
    assert!(
        (ground.reference_energy + ground.correlation - singlets[0] - h.core_energy).abs() < 1e-9
    );
    let mut worst = 0.0_f64;
    for (state, want) in got.eom.states.iter().zip(&exact) {
        worst = worst.max((state.excitation_energy - want).abs());
        // Exact for two electrons: no method term.
        assert_eq!(state.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());
    }
    println!(
        "H2/6-31G: {} singlets within {worst:.1e} of full CI",
        exact.len()
    );
    assert_eq!(got.eom.states.len(), exact.len());
    assert!(worst < 1e-9);
}

/// With a fitting set, or Cholesky vectors at a working threshold, the
/// excitation energies move by the factorisation's error; every state's
/// budget carries a factorisation term, labelled heuristic, and the measured
/// difference from the exact roots lies inside it.
#[test]
fn the_factorisation_error_is_a_heuristic_term_on_every_state() {
    const AUXILIARY: &str = "cc-pVDZ-RIFIT";
    const THRESHOLD: f64 = 1e-4;
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ");
    let eom = EomSettings {
        residual_tolerance: 1e-8,
        energy_tolerance: 1e-10,
        ..settings(3)
    };
    // The reference: exact Cholesky vectors, which the test above finds equal
    // to the dense module root for root.
    let exact = mol.cholesky(&ctx, EXACT);
    let (_, want) = factorised(
        &ctx,
        &mol.factorised(Factors::from_cholesky(&exact, EXACT)),
        Some(1),
        &eom,
    );
    let want = want.eom;
    let fitted = mol.fitted(&ctx, AUXILIARY);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    for (label, reference) in [
        (
            AUXILIARY,
            mol.canonical(Factors::from_fitted(&fitted, mol.fitting(AUXILIARY))),
        ),
        (
            "Cholesky 1e-4",
            mol.factorised(Factors::from_cholesky(&cholesky, THRESHOLD)),
        ),
    ] {
        let (_, got) = factorised(&ctx, &reference, Some(1), &eom);
        let width = got.excitation_error;
        for (here, there) in got.eom.states.iter().zip(&want.states) {
            let error = here.excitation_energy - there.excitation_energy;
            let term = here
                .budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::Factorization)
                .expect("a factorisation term");
            println!(
                "water/cc-pVDZ, {label}: ω {:.8} Eh, dense {:.8}, error {error:+.2e} Eh, term \
                 {:.1e}",
                here.excitation_energy, there.excitation_energy, term.plus
            );
            assert_eq!(term.basis, ConfidenceBasis::Heuristic);
            assert_eq!(term.plus.to_bits(), width.to_bits());
            assert!(
                term.source
                    .as_deref()
                    .is_some_and(|s| s.contains("excitation energy"))
            );
            assert!(error.abs() < width, "{label}: {error:e} against {width:e}");
            assert!(error.abs() > 1e-9, "{label}: the factors are not exact");
        }
    }
}

/// Water in cc-pVDZ under a memory limit below the dense module's
/// workspace: the dense path refuses by admission and the factorised one
/// runs — fit, CCSD and the excited states — within it.
#[test]
fn the_factorised_path_runs_under_a_limit_the_dense_one_is_refused_by() {
    const AUXILIARY: &str = "cc-pVDZ-RIFIT";
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&water(0.0), 0), "cc-pVDZ");
    let eom = EomSettings::default();
    let (o, v) = (mol.occupied - 1, mol.nmo() - mol.occupied);
    let dense_need = eom::workspace_bytes(o, v, &eom).expect("dense count");
    let threads = 2;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let auxiliary = BasisSet::build(AUXILIARY, &mol.molecule).expect("auxiliary basis");
        let naux = df::fit(&free, &mol.basis, &auxiliary).expect("fit").naux;
        let sizes = Dimensions {
            basis_functions: mol.nbf(),
            orbitals: mol.nmo(),
            active_occupied: o,
            virtuals: v,
            vectors: naux,
        };
        let need = eom_factorized::workspace_bytes(sizes, &eom, threads).expect("count");
        let ccsd_need =
            factorized::ccsd::workspace_bytes(sizes, tight().diis_space, threads).expect("count");
        let limit = need.max(ccsd_need);
        println!(
            "water/cc-pVDZ, o {o} v {v}: dense EOM {dense_need} B, factorised {need} B (CCSD \
             {ccsd_need} B), limit {limit} B"
        );
        assert!(limit < dense_need);
        let ctx = Ctx::new().with_memory_limit(limit);
        let fitted = df::fit(&ctx, &mol.basis, &auxiliary).expect("fit under the limit");
        let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(AUXILIARY)));
        let (ground, got) = factorised(&ctx, &reference, Some(1), &eom);
        assert_eq!(got.workspace_bytes, need);
        assert_eq!(got.eom.states.len(), 3);

        let dense_ground = ccsd::run(&free, &mol.dense(), frozen(Some(1))).expect("dense ccsd");
        let error = eom::run(&ctx, &mol.dense(), &dense_ground, None, &eom).expect_err("dense eom");
        assert!(
            matches!(error, QError::MemoryExceeded { requested_bytes, .. }
                if requested_bytes == dense_need),
            "{error:?}"
        );
        assert_eq!(ctx.memory().used(), 0);

        // One byte short of the stated workspace is refused.
        let short = Ctx::new().with_memory_limit(need - 1);
        let refused =
            eom_factorized::run(&short, &reference, &ground, &eom).expect_err("one byte short");
        assert!(
            matches!(refused, QError::MemoryExceeded { requested_bytes, .. }
            if requested_bytes == need)
        );
    });
}

#[test]
fn triplets_open_shells_and_foreign_amplitudes_are_refused() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "STO-3G");
    let cholesky = mol.cholesky(&ctx, 1e-8);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, 1e-8));
    let ground = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
    let triplets = EomSettings {
        triplets: 1,
        ..settings(1)
    };
    let error = eom_factorized::run(&ctx, &reference, &ground.ccsd, &triplets).expect_err("t");
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("triplet")));

    let open = factorized::Reference {
        beta: mol.occupied - 1,
        ..reference
    };
    assert_eq!(
        eom_factorized::run(&ctx, &open, &ground.ccsd, &settings(1))
            .expect_err("open shell")
            .code(),
        "UNSUPPORTED"
    );

    // Amplitudes of another calculation, and amplitudes not converged.
    let mut foreign = ground.ccsd.clone();
    foreign.correlation += 1e-6;
    let loose = factorized::ccsd::run(
        &ctx,
        &reference,
        CcsdSettings {
            energy_tolerance: 1e-2,
            residual_tolerance: 1e-2,
            ..tight()
        },
    )
    .expect("loose ccsd")
    .ccsd;
    assert!(loose.residual_norm > 1e-6);
    for amplitudes in [&foreign, &loose] {
        assert_eq!(
            eom_factorized::run(&ctx, &reference, amplitudes, &settings(1))
                .expect_err("refused")
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut short = ground.ccsd.clone();
    short.t2.pop();
    assert_eq!(
        eom_factorized::run(&ctx, &reference, &short, &settings(1))
            .expect_err("shape")
            .code(),
        "INVALID_INPUT"
    );
    // More roots than the singlet space holds.
    let (o, v) = (mol.occupied, mol.nmo() - mol.occupied);
    let dimension = o * v + o * v * (o * v + 1) / 2;
    assert_eq!(
        eom_factorized::run(&ctx, &reference, &ground.ccsd, &settings(dimension + 1))
            .expect_err("too many")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// A progress sink that cancels the run at the third Davidson iteration.
struct CancelAt {
    ctx: Ctx,
    seen: std::sync::Mutex<usize>,
}
impl ProgressSink for CancelAt {
    fn emit(&self, _progress: &Progress) {
        let mut seen = self.seen.lock().expect("lock");
        *seen += 1;
        if *seen == 3 {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_stops_the_run_before_and_during_the_iteration() {
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&lithium_hydride(), 0), "6-31G");
    let cholesky = mol.cholesky(&free, 1e-8);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, 1e-8));
    let ground = factorized::ccsd::run(&free, &reference, tight()).expect("ccsd");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        eom_factorized::run(&cancelled, &reference, &ground.ccsd, &settings(2)).expect_err("c");
    assert!(matches!(&error, QError::Cancelled { stage } if stage.contains("factorized")));

    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: std::sync::Mutex::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    let error = eom_factorized::run(&ctx, &reference, &ground.ccsd, &settings(2))
        .expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert!(*sink.seen.lock().expect("lock") >= 3);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&lithium_hydride(), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, 1e-6);
    let reference = mol.canonical(Factors::from_cholesky(&cholesky, 1e-6));
    let ground = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                eom_factorized::run(&ctx, &reference, &ground.ccsd, &settings(3)).expect("eom")
            })
    };
    let one = on(1);
    for threads in [2, 8] {
        let many = on(threads);
        for (a, b) in many.eom.states.iter().zip(&one.eom.states) {
            assert_eq!(a.excitation_energy.to_bits(), b.excitation_energy.to_bits());
            assert_eq!(a.r0.to_bits(), b.r0.to_bits());
            assert!(
                a.singles
                    .iter()
                    .chain(&a.doubles)
                    .zip(b.singles.iter().chain(&b.doubles))
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        assert_eq!(
            many.eom.convergence, one.eom.convergence,
            "{threads} threads"
        );
    }
}

/// Methane's lowest singlets are a triply degenerate level. The projected
/// matrices of both forms hold it only to the rounding of their products,
/// which the eigensolver of the subspace once could not deflate; both forms
/// now converge it, to the same level.
#[test]
fn a_degenerate_level_of_a_tetrahedral_molecule_converges_in_both_forms() {
    const ANGSTROM: f64 = 1.889_726_124_625_770_2;
    let r = 1.087 * ANGSTROM / 3.0_f64.sqrt();
    let atoms = [
        ("C", [0.0, 0.0, 0.0]),
        ("H", [r, r, r]),
        ("H", [-r, -r, r]),
        ("H", [-r, r, -r]),
        ("H", [r, -r, -r]),
    ];
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let eom = settings(3);
    let want = dense(&ctx, &mol, Some(1), &eom);
    let cholesky = mol.cholesky(&ctx, EXACT);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, EXACT));
    let (_, got) = factorised(&ctx, &reference, Some(1), &eom);
    let level = want.states[0].excitation_energy;
    for (here, there) in got.eom.states.iter().zip(&want.states) {
        assert!((there.excitation_energy - level).abs() < 1e-9);
        assert!((here.excitation_energy - there.excitation_energy).abs() < 1e-10);
    }
    println!("CH4/STO-3G: the T2 level at {level:.10} Eh in both forms");
}
