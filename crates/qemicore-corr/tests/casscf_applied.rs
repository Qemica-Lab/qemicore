//! CASSCF with the orbital Hessian applied to vectors instead of stored,
//! against the stored form it replaces on the factorised path.
//!
//! The stored form builds the whole Hessian over the rotations and
//! diagonalises it, and is the independent reference here: the two share
//! the generalised Fock matrix and the gradient, and nothing of the Hessian
//! — one forms `Y` and `r²` elements, the other contracts one-index
//! transformed integrals against each trial vector inside a Krylov solver.
//! Both are converged from the same start on the same molecules, dense and
//! factorised; the applied form's memory admission is shown to run a case
//! the stored form's own figure would refuse; the stored form's rotation
//! ceiling no longer applies; and the applied runs are the same bits on any
//! number of threads.

mod factorized_support;
mod mr_factorized_support;

use mr_factorized_support::{System, closed, lithium_hydride, nitrogen, tight, water};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveSpace;
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, CasscfResult, OrbitalHessian, factorized};
use qemicore_corr::cc::factorized::{Factors, Origin};
use qemicore_tensor::dense::Matrix;

/// The converged energies of the two forms must agree to this, in Hartree.
const TOLERANCE: f64 = 1e-9;

fn with(settings: casscf::Settings, hessian: OrbitalHessian) -> casscf::Settings {
    casscf::Settings {
        hessian,
        ..settings
    }
}

/// Products per macro-iteration after the first, as `(mean, largest)`.
fn products(result: &CasscfResult) -> (f64, u32) {
    let counts: Vec<u32> = result
        .history
        .iter()
        .map(|step| step.hessian_products)
        .collect();
    let total: u32 = counts.iter().sum();
    let largest = counts.iter().copied().max().unwrap_or(0);
    (f64::from(total) / counts.len() as f64, largest)
}

/// The dense CASSCF both ways from the same start: the energies agree to
/// [`TOLERANCE`], the paths have the same length, the lowest curvatures are
/// the same number, and the stored run made no product.
fn agree(
    ctx: &Ctx,
    system: &System,
    name: &str,
    space: &ActiveSpace,
    sector: Sector,
    settings: casscf::Settings,
) {
    let stored = system.casscf(ctx, space, sector, with(settings, OrbitalHessian::Stored));
    let applied = system.casscf(ctx, space, sector, with(settings, OrbitalHessian::Applied));
    let difference = applied.energy_total - stored.energy_total;
    let (mean, largest) = products(&applied);
    println!(
        "{name}: {} rotations, stored {:.12} Eh in {} iterations, applied difference \
         {difference:.1e} in {} iterations, {mean:.1} products per iteration (largest {largest})",
        applied.rotations, stored.energy_total, stored.iterations, applied.iterations
    );
    assert!(difference.abs() <= TOLERANCE, "{name}: {difference:e}");
    assert_eq!(applied.iterations, stored.iterations, "{name}");
    assert!(
        applied.gradient_norm <= settings.gradient_tolerance,
        "{name}"
    );
    let (a, b) = (
        applied.lowest_curvature.expect("rotations"),
        stored.lowest_curvature.expect("rotations"),
    );
    assert!(
        (a - b).abs() < 1e-8,
        "{name}: lowest curvature {a} against {b}"
    );
    assert!(stored.history.iter().all(|step| step.hessian_products == 0));
    assert!(largest > 0);
}

#[test]
fn dense_water_converges_to_the_same_energy_on_the_same_path() {
    let ctx = Ctx::new();
    let h2o = System::new(&ctx, &water(), "6-31G");
    agree(
        &ctx,
        &h2o,
        "H2O/6-31G CAS(4,4)",
        &h2o.window(4, 4),
        closed(4),
        tight(),
    );
    agree(
        &ctx,
        &h2o,
        "H2O/6-31G CAS(4,4) triplet",
        &h2o.window(4, 4),
        Sector { alpha: 3, beta: 1 },
        casscf::Settings {
            gradient_tolerance: 1e-5,
            ..casscf::Settings::default()
        },
    );
}

#[test]
fn dense_frozen_core_and_lithium_hydride_converge_to_the_same_energy() {
    let ctx = Ctx::new();
    let h2o = System::new(&ctx, &water(), "6-31G");
    agree(
        &ctx,
        &h2o,
        "H2O/6-31G CAS(6,5) frozen 1s",
        &h2o.window(6, 5),
        closed(6),
        casscf::Settings {
            frozen_core: 1,
            ..tight()
        },
    );
    let lih = System::new(&ctx, &lithium_hydride(), "6-31G");
    agree(
        &ctx,
        &lih,
        "LiH/6-31G CAS(2,2)",
        &lih.window(2, 2),
        closed(2),
        tight(),
    );
}

#[test]
fn dense_stretched_nitrogen_converges_to_the_same_energy() {
    let ctx = Ctx::new();
    let n2 = System::new(&ctx, &nitrogen(3.2), "STO-3G");
    agree(
        &ctx,
        &n2,
        "N2 at 3.2 bohr/STO-3G CAS(4,4)",
        &n2.window(4, 4),
        closed(4),
        tight(),
    );
}

/// Nitrogen in cc-pVDZ, CAS(4,4), 191 rotations, factorised. The default
/// there is the applied form. A memory limit equal to its stated workspace
/// is below the stored form's: the default run fits and returns its
/// reservation, the stored form is refused by admission before anything is
/// computed, and the applied result is the stored one, run without the
/// limit, on the same path.
#[test]
fn a_limit_the_stored_hessian_exceeds_admits_the_applied_one() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| {
            let ctx = Ctx::new();
            let system = System::new(&ctx, &nitrogen(2.1), "cc-pVDZ");
            let space = system.window(4, 4);
            let (nbf, nmo) = (system.mol.coefficients.rows(), system.mol.nmo());
            let cholesky = system.mol.cholesky(&ctx, 1e-10);
            let reference = system.factorised(
                Factors::from_cholesky(&cholesky, 1e-10),
                &system.mol.coefficients,
            );
            let dimensions = factorized::Dimensions {
                basis_functions: nbf,
                orbitals: nmo,
                core: space.core.len(),
                active: 4,
                frozen_core: 0,
                vectors: cholesky.rank,
            };
            let applied_need =
                factorized::workspace_bytes(dimensions, closed(4), 1).expect("count");
            let stored_need =
                factorized::workspace_bytes_for(dimensions, closed(4), 1, OrbitalHessian::Stored)
                    .expect("count");
            println!(
                "N2/cc-pVDZ CAS(4,4): {nmo} orbitals, workspace {applied_need} bytes applied, \
                 {stored_need} stored"
            );
            assert!(applied_need < stored_need);
            assert_eq!(
                factorized::workspace_bytes_for(
                    dimensions,
                    closed(4),
                    1,
                    OrbitalHessian::Automatic
                )
                .expect("count"),
                applied_need
            );

            let limited = Ctx::new().with_memory_limit(applied_need);
            let settings = casscf::Settings::default();
            assert_eq!(settings.hessian, OrbitalHessian::Automatic);
            let error = factorized::run(
                &limited,
                &reference,
                &space,
                closed(4),
                with(settings, OrbitalHessian::Stored),
            )
            .expect_err("the stored Hessian does not fit");
            assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
            assert_eq!(limited.memory().used(), 0);
            let result = factorized::run(&limited, &reference, &space, closed(4), settings)
                .expect("the applied Hessian fits");
            assert_eq!(result.workspace_bytes, applied_need);
            assert_eq!(limited.memory().used(), 0, "the reservation is returned");

            let stored = factorized::run(
                &ctx,
                &reference,
                &space,
                closed(4),
                with(settings, OrbitalHessian::Stored),
            )
            .expect("stored, unlimited");
            let difference = result.energy_total - stored.energy_total;
            let total: u32 = result.history.iter().map(|s| s.hessian_products).sum();
            println!(
                "  applied {:.10} Eh in {} iterations and {total} products, stored {} \
                 iterations, difference {difference:.1e}",
                result.energy_total, result.iterations, stored.iterations
            );
            assert!(total > 0, "the default applies the Hessian");
            assert!(stored.history.iter().all(|s| s.hessian_products == 0));
            assert!(difference.abs() <= TOLERANCE, "{difference:e}");
            assert_eq!(result.iterations, stored.iterations);
            assert_eq!(stored.workspace_bytes, stored_need);
        });
}

/// Above [`casscf::MAX_ROTATIONS`] the stored form is refused by its
/// ceiling and names the applied form; the applied form is not, and goes on
/// to memory admission, which a one-byte limit then refuses before the
/// factors are read.
#[test]
fn the_rotation_ceiling_binds_the_stored_form_only() {
    let n = 96;
    let identity = Matrix::identity(n);
    let zero = Matrix::square(n);
    let remaining = vec![0.0; n * n];
    let reference = factorized::Reference {
        core_hamiltonian: &zero,
        overlap: &identity,
        factors: Factors {
            nbf: n,
            vectors: 1,
            data: &[],
            origin: Origin::Cholesky {
                threshold: 1e-6,
                remaining_diagonal: &remaining,
            },
        },
        coefficients: &identity,
        electrons: 2 * 20 + 2,
        nuclear_repulsion: 0.0,
    };
    let space = ActiveSpace {
        core: (0..20).collect(),
        active: (20..22).collect(),
        electrons: 2,
    };
    // 20·76 + 2·74 = 1668 core and active rotations: below the ceiling.
    // With 30 core orbitals, 30·66 + 2·64 = 2108: above it.
    let wide = ActiveSpace {
        core: (0..30).collect(),
        active: (30..32).collect(),
        electrons: 2,
    };
    let wide_reference = factorized::Reference {
        electrons: 2 * 30 + 2,
        ..reference
    };
    let wide_rotations = 30 * (n - 30) + 2 * (n - 32);
    assert!(wide_rotations > casscf::MAX_ROTATIONS, "{wide_rotations}");
    let starved = Ctx::new().with_memory_limit(1);
    let stored = casscf::Settings {
        hessian: OrbitalHessian::Stored,
        ..casscf::Settings::default()
    };
    let error = factorized::run(&starved, &wide_reference, &wide, closed(2), stored)
        .expect_err("above the stored ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = format!("{error:?}");
    assert!(text.contains("at most 2048"), "{text}");
    assert!(text.contains("OrbitalHessian::Applied"), "{text}");
    let error = factorized::run(
        &starved,
        &wide_reference,
        &wide,
        closed(2),
        casscf::Settings::default(),
    )
    .expect_err("starved");
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    let error =
        factorized::run(&starved, &reference, &space, closed(2), stored).expect_err("starved");
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
}

#[test]
fn applied_runs_are_the_same_bits_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let space = system.window(4, 4);
    let settings = with(casscf::Settings::default(), OrbitalHessian::Applied);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| system.casscf(&ctx, &space, closed(4), settings))
    };
    let one = on(1);
    assert!(one.history.iter().any(|step| step.hessian_products > 0));
    for threads in [2, 8] {
        let many = on(threads);
        assert_eq!(many.energy_total.to_bits(), one.energy_total.to_bits());
        assert_eq!(many.history, one.history, "{threads} threads");
        assert!(
            many.coefficients
                .as_slice()
                .iter()
                .zip(one.coefficients.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
