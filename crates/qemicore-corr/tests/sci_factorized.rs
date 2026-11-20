//! Selected CI with its active Hamiltonian assembled from three-index
//! factors: against the dense assembly with exact Cholesky vectors, under a
//! memory limit the dense assembly is refused by, and what the entry point
//! refuses.

mod factorized_support;

use factorized_support::{Molecular, molecular, molecule, water};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::factorized::{Factors, Origin};
use qemicore_corr::sci::{self, Criterion, Settings, factorized};
use qemicore_ints::df;

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

fn window(core: usize, active: usize, electrons: usize) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons,
    }
}

fn reference<'a>(mol: &'a Molecular, factors: Factors<'a>) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors,
        coefficients: &mol.coefficients,
    }
}

/// Heat-bath selection loose enough to leave a second-order correction.
fn selecting() -> Settings {
    Settings {
        epsilon_variational: 2e-3,
        epsilon_perturbative: 0.0,
        residual_tolerance: 1e-10,
        ..Settings::default()
    }
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// With exact Cholesky vectors the assembled Hamiltonian is the dense one
/// element by element and every selected-CI number is the dense one, for a
/// window with a frozen core and discarded virtuals, under both selection
/// criteria and with every coupled determinant selected (`ε₁ = 0`).
#[test]
fn with_exact_cholesky_vectors_it_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    let here = reference(&mol, factors);
    let space = window(1, 8, 8);
    let sector = Sector { alpha: 4, beta: 4 };
    let (dense_h, _) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
            .expect("dense Hamiltonian");
    let built = factorized::hamiltonian(&ctx, &here, &space).expect("factorised Hamiltonian");
    let worst_one = largest_difference(dense_h.one_body.as_slice(), built.one_body.as_slice());
    let worst_two = largest_difference(&dense_h.two_body, &built.two_body);
    let core = (dense_h.core_energy - built.core_energy).abs();
    println!(
        "water/6-31G window (1 core, 8 active), rank {}: |dE_core| {core:.1e}, |dh'| \
         {worst_one:.1e}, |d(tu|vw)| {worst_two:.1e}",
        cholesky.rank
    );
    assert!(core < 1e-10 && worst_one < 1e-11 && worst_two < 1e-11);
    symmetric_to_the_bit(&built);

    for (label, settings) in [
        ("heat-bath", selecting()),
        (
            "perturbative",
            Settings {
                criterion: Criterion::Perturbative,
                epsilon_variational: 1e-5,
                epsilon_perturbative: 0.0,
                residual_tolerance: 1e-10,
                ..Settings::default()
            },
        ),
        (
            "every coupled determinant",
            Settings {
                epsilon_variational: 0.0,
                residual_tolerance: 1e-10,
                ..Settings::default()
            },
        ),
    ] {
        let dense = sci::run(&ctx, &dense_h, sector, &[], &settings).expect("dense sci");
        let got = factorized::run(&ctx, &here, &space, sector, &[], &settings).expect("sci");
        let sci = &got.sci;
        println!(
            "  {label}: {} determinants, E_var {:.10} (d {:+.1e}), E_PT2 {:.3e} (d {:+.1e}), \
             complete {}",
            sci.determinants.len(),
            sci.energy_variational,
            sci.energy_variational - dense.energy_variational,
            sci.energy_pt2,
            sci.energy_pt2 - dense.energy_pt2,
            sci.complete
        );
        assert_eq!(sci.determinants, dense.determinants, "{label}");
        assert!((sci.energy_variational - dense.energy_variational).abs() < 1e-10);
        assert!((sci.energy_pt2 - dense.energy_pt2).abs() < 1e-10);
        assert!((sci.energy_total - dense.energy_total).abs() < 1e-10);
        assert!((sci.spin_squared - dense.spin_squared).abs() < 1e-9);
        assert!(largest_difference(&sci.coefficients, &dense.coefficients) < 1e-8);
        assert_eq!(sci.complete, dense.complete);
        let term = sci
            .budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::Factorization)
            .expect("a factorisation term");
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(
            term.plus.to_bits(),
            got.factorization.error_estimate.to_bits()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn symmetric_to_the_bit(h: &ActiveHamiltonian) {
    let m = h.one_body.rows();
    let at = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
    for p in 0..m {
        for q in 0..m {
            assert_eq!(
                h.one_body.get(p, q).to_bits(),
                h.one_body.get(q, p).to_bits()
            );
            for r in 0..m {
                for s in 0..m {
                    let value = at(p, q, r, s).to_bits();
                    for image in [
                        at(q, p, r, s),
                        at(p, q, s, r),
                        at(r, s, p, q),
                        at(s, r, q, p),
                    ] {
                        assert_eq!(value, image.to_bits());
                    }
                }
            }
        }
    }
}

/// Water in aug-cc-pVDZ, a window of one core and six active orbitals,
/// under a memory limit below the dense assembly's first intermediate (and
/// far below the `nbf⁴` array): the fit, the assembly and the selected CI
/// run; the dense assembly is refused by admission.
#[test]
fn a_large_basis_with_a_small_window_runs_where_the_dense_assembly_is_refused() {
    const AUXILIARY: &str = "def2-universal-JKFIT";
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&water(0.0), 0), "aug-cc-pVDZ");
    let nbf = mol.nbf();
    let space = window(1, 6, 8);
    let sector = Sector { alpha: 4, beta: 4 };
    let k = 7_u64;
    let ao_array = 8 * (nbf as u64).pow(4);
    let first_quarter = 8 * k * (nbf as u64).pow(3);
    let limit = first_quarter - 1;
    let ctx = Ctx::new().with_memory_limit(limit);
    let auxiliary = BasisSet::build(AUXILIARY, &mol.molecule).expect("auxiliary basis");
    let fitted = df::fit(&ctx, &mol.basis, &auxiliary).expect("fit under the limit");
    let factors = Factors::from_fitted(&fitted, mol.fitting(AUXILIARY));
    let here = reference(&mol, factors);
    let need = factorized::hamiltonian_workspace_bytes(
        factorized::Dimensions {
            basis_functions: nbf,
            core: 1,
            active: 6,
            vectors: fitted.naux,
        },
        rayon::current_num_threads(),
    )
    .expect("count");
    let settings = selecting();
    let bound = sci::workspace_bytes(6, sector, &settings).expect("bound");
    println!(
        "water/aug-cc-pVDZ ({nbf} functions, {} fitted): nbf^4 {ao_array} B, dense first \
         quarter-transform {first_quarter} B, limit {limit} B; assembly {need} B, selected-CI \
         bound {bound} B",
        fitted.naux
    );
    assert!(need <= limit && bound <= limit);
    let got = factorized::run(&ctx, &here, &space, sector, &[], &settings).expect("under limit");
    assert_eq!(got.hamiltonian_bytes, need);
    assert_eq!(ctx.memory().used(), 0);

    let error = active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
        .expect_err("dense assembly under the limit");
    assert!(matches!(error, QError::MemoryExceeded { .. }), "{error:?}");

    // With room, the dense calculation; the fit's error is the
    // factorisation term's business.
    let (dense_h, _) =
        active::hamiltonian_symmetric(&free, &mol.core, &mol.eri, &mol.coefficients, &space)
            .expect("dense");
    let dense = sci::run(&free, &dense_h, sector, &[], &settings).expect("dense sci");
    let error = got.sci.energy_total - dense.energy_total;
    println!(
        "  E_total {:.10} (dense {:.10}), error {error:+.2e} Eh, factorisation term {:.1e}",
        got.sci.energy_total, dense.energy_total, got.factorization.error_estimate
    );
    assert!(error.abs() < got.factorization.error_estimate);
}

#[test]
fn malformed_requests_are_refused_before_any_factor_is_read() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "STO-3G");
    let cholesky = mol.cholesky(&ctx, 1e-8);
    let here = reference(&mol, Factors::from_cholesky(&cholesky, 1e-8));
    let settings = selecting();
    let sector = Sector { alpha: 3, beta: 3 };
    let code = |space: &ActiveSpace, sector: Sector, r: &factorized::Reference<'_>| {
        factorized::run(&ctx, r, space, sector, &[], &settings)
            .expect_err("refused")
            .code()
    };
    // The sector does not hold the space's electrons.
    assert_eq!(
        code(&window(2, 4, 6), Sector { alpha: 3, beta: 2 }, &here),
        "INVALID_INPUT"
    );
    // An orbital named twice, one that does not exist, no active orbital.
    let twice = ActiveSpace {
        core: vec![0, 1],
        active: vec![1, 2, 3, 4],
        electrons: 6,
    };
    assert_eq!(code(&twice, sector, &here), "INVALID_INPUT");
    let beyond = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3, 4, 7],
        electrons: 6,
    };
    assert_eq!(code(&beyond, sector, &here), "INVALID_INPUT");
    let empty = ActiveSpace {
        core: vec![0, 1],
        active: Vec::new(),
        electrons: 0,
    };
    assert_eq!(
        code(&empty, Sector { alpha: 0, beta: 0 }, &here),
        "INVALID_INPUT"
    );
    // Orbitals that are not orthonormal.
    let mut skewed = mol.coefficients.clone();
    for mu in 0..skewed.rows() {
        skewed.set(mu, 2, 1.01 * skewed.get(mu, 2));
    }
    let bent = factorized::Reference {
        coefficients: &skewed,
        ..here
    };
    assert_eq!(code(&window(2, 4, 6), sector, &bent), "INVALID_INPUT");
    // Factors over another basis.
    let remaining = vec![0.0; 4];
    let data = vec![0.0; 4];
    let alien = factorized::Reference {
        factors: Factors {
            nbf: 2,
            vectors: 1,
            data: &data,
            origin: Origin::Cholesky {
                threshold: 1e-8,
                remaining_diagonal: &remaining,
            },
        },
        ..here
    };
    assert_eq!(code(&window(2, 4, 6), sector, &alien), "INVALID_INPUT");
    // More active orbitals than a determinant holds, from the sizes alone.
    let wide = ActiveSpace {
        core: Vec::new(),
        active: (0..40).collect(),
        electrons: 10,
    };
    let error = factorized::run(
        &ctx,
        &here,
        &wide,
        Sector { alpha: 5, beta: 5 },
        &[],
        &settings,
    )
    .expect_err("too wide");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_and_memory_admission_are_honoured() {
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&free, 1e-8);
    let here = reference(&mol, Factors::from_cholesky(&cholesky, 1e-8));
    let space = window(1, 8, 8);
    let sector = Sector { alpha: 4, beta: 4 };
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = factorized::run(&cancelled, &here, &space, sector, &[], &selecting())
        .expect_err("cancelled");
    assert!(matches!(&error, QError::Cancelled { stage } if stage.contains("factorized")));

    let need = factorized::hamiltonian_workspace_bytes(
        factorized::Dimensions {
            basis_functions: mol.nbf(),
            core: 1,
            active: 8,
            vectors: cholesky.rank,
        },
        rayon::current_num_threads(),
    )
    .expect("count");
    let short = Ctx::new().with_memory_limit(need - 1);
    let error = factorized::hamiltonian(&short, &here, &space).expect_err("one byte short");
    assert!(
        matches!(error, QError::MemoryExceeded { requested_bytes, .. }
        if requested_bytes == need)
    );
    let exact = Ctx::new().with_memory_limit(need);
    factorized::hamiltonian(&exact, &here, &space).expect("exact fit");
    assert_eq!((short.memory().used(), exact.memory().used()), (0, 0));
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, 1e-6);
    let here = reference(&mol, Factors::from_cholesky(&cholesky, 1e-6));
    let space = window(1, 8, 8);
    let sector = Sector { alpha: 4, beta: 4 };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                factorized::run(&ctx, &here, &space, sector, &[], &selecting()).expect("sci")
            })
    };
    let one = on(1);
    for threads in [2, 8] {
        let many = on(threads);
        assert_eq!(
            many.sci.energy_total.to_bits(),
            one.sci.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(many.sci.determinants, one.sci.determinants);
        assert!(
            many.hamiltonian
                .two_body
                .iter()
                .zip(&one.hamiltonian.two_body)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(
            many.hamiltonian.core_energy.to_bits(),
            one.hamiltonian.core_energy.to_bits()
        );
    }
}
