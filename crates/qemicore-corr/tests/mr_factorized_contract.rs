//! What the factorised multireference stack refuses, admits and guarantees:
//! malformed factors and references, the ceilings, memory admission below
//! both four-index arrays where the dense path refuses, cancellation,
//! non-convergence reported with its history, and results that are the same
//! bits on any number of threads.

mod factorized_support;
mod mr_factorized_support;

use factorized_support::molecule;
use mr_factorized_support::{System, closed, theories, water};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::Fitting;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, factorized};
use qemicore_corr::cc::factorized::{Factors, Origin};
use qemicore_corr::mrpt::{self, caspt2, factorized as pt, nevpt2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, df};
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

const THRESHOLD: f64 = 1e-6;

fn loose() -> casscf::Settings {
    casscf::Settings {
        gradient_tolerance: 1e-5,
        ..casscf::Settings::default()
    }
}

#[test]
fn malformed_factors_and_references_are_refused_by_name() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "STO-3G");
    let space = system.window(4, 3);
    let sector = closed(4);
    let cholesky = system.mol.cholesky(&ctx, THRESHOLD);
    let good = Factors::from_cholesky(&cholesky, THRESHOLD);
    let c = &system.mol.coefficients;
    let run = |factors: Factors<'_>| {
        factorized::run(
            &ctx,
            &system.factorised(factors, c),
            &space,
            sector,
            loose(),
        )
    };
    run(good).expect("the unmodified factors run");
    let nbf = cholesky.nbf;

    // A vector that is not symmetric, and one that is not finite.
    let mut skewed = cholesky.vectors.clone();
    skewed[1] += 1e-3;
    let mut poisoned = cholesky.vectors.clone();
    poisoned[nbf * nbf + 2] = f64::NAN;
    for data in [&skewed, &poisoned] {
        let error = run(Factors { data, ..good }).expect_err("bad vectors");
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    }
    // Factors over another basis, and an array of the wrong length.
    let error = run(Factors {
        nbf: nbf + 1,
        ..good
    })
    .expect_err("another basis");
    assert!(error.to_string().contains("basis functions"), "{error}");
    let error = run(Factors {
        vectors: good.vectors - 1,
        ..good
    })
    .expect_err("wrong length");
    assert_eq!(error.code(), "INVALID_INPUT");
    // A threshold out of range, and one the decomposition did not reach.
    for threshold in [0.0, 1.0, f64::NAN, 1e-12] {
        let error = run(Factors::from_cholesky(&cholesky, threshold)).expect_err("threshold");
        assert!(error.to_string().contains("threshold"), "{error}");
    }
    // More vectors than symmetric products.
    let many = nbf * (nbf + 1) / 2 + 1;
    let padded = vec![0.0; many * nbf * nbf];
    let error = run(Factors {
        vectors: many,
        data: &padded,
        ..good
    })
    .expect_err("linearly dependent");
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    // A fit that does not name itself.
    let error = run(Factors {
        origin: Origin::DensityFitting {
            auxiliary: "",
            offered: good.vectors,
            n_atoms: 3,
        },
        ..good
    })
    .expect_err("unnamed fit");
    assert_eq!(error.code(), "INVALID_INPUT");
}

#[test]
fn malformed_references_and_theories_without_a_factorised_form_are_refused() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "STO-3G");
    let space = system.window(4, 3);
    let sector = closed(4);
    let cholesky = system.mol.cholesky(&ctx, THRESHOLD);
    let good = Factors::from_cholesky(&cholesky, THRESHOLD);
    let c = &system.mol.coefficients;
    let nbf = cholesky.nbf;
    let mut skewed = cholesky.vectors.clone();
    skewed[1] += 1e-3;

    // The reference: orbitals that are not orthonormal, an electron count
    // the partition does not hold, settings out of range.
    let mut scaled = c.clone();
    for mu in 0..nbf {
        scaled.set(mu, 0, 1.01 * c.get(mu, 0));
    }
    let error = factorized::run(
        &ctx,
        &system.factorised(good, &scaled),
        &space,
        sector,
        loose(),
    )
    .expect_err("not orthonormal");
    assert!(error.to_string().contains("orthonormal"), "{error}");
    let mut reference = system.factorised(good, c);
    reference.electrons += 2;
    let error =
        factorized::run(&ctx, &reference, &space, sector, loose()).expect_err("electron count");
    assert_eq!(error.code(), "INVALID_INPUT");
    let error = factorized::run(
        &ctx,
        &system.factorised(good, c),
        &space,
        sector,
        casscf::Settings {
            max_iterations: 0,
            ..loose()
        },
    )
    .expect_err("no iteration");
    assert_eq!(error.code(), "INVALID_INPUT");

    // The perturbation theories: the frame has no factorised form, and a
    // reference whose factors are not the ones the orbitals were optimised
    // with is not the CASSCF state.
    let reference = system.factorised(good, c);
    let converged = factorized::run(&ctx, &reference, &space, sector, loose()).expect("casscf");
    let own = pt::Reference::from_casscf(&converged, &reference);
    let error = pt::evaluate_nevpt2(
        &ctx,
        &own,
        &nevpt2::Settings {
            evaluation: nevpt2::Evaluation::Frame,
            ..nevpt2::Settings::default()
        },
    )
    .expect_err("frame");
    assert_eq!(error.code(), "UNSUPPORTED");
    let error = pt::evaluate_caspt2(
        &ctx,
        &own,
        &caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ..caspt2::Settings::default()
        },
    )
    .expect_err("frame");
    assert_eq!(error.code(), "UNSUPPORTED");
    let error = pt::evaluate_nevpt2(
        &ctx,
        &pt::Reference {
            correlation: Some(Factors {
                data: &skewed,
                ..good
            }),
            ..own
        },
        &nevpt2::Settings::default(),
    )
    .expect_err("bad second set");
    assert_eq!(error.code(), "INVALID_INPUT");
    let coarse = system.mol.cholesky(&ctx, 1e-3);
    let error = pt::run(
        &ctx,
        &converged,
        &pt::Reference {
            factors: Factors::from_cholesky(&coarse, 1e-3),
            ..own
        },
        &mrpt::Settings::default(),
    )
    .expect_err("another Hamiltonian");
    assert!(
        error.to_string().contains("not the CASSCF energy"),
        "{error}"
    );
}

#[test]
fn the_workspace_ceiling_is_refused_before_anything_is_read() {
    // 500 orbitals with 200 frozen core orbitals: few rotations, so the
    // rotation ceiling does not refuse first, and two classes of o²n²
    // integrals far above the workspace ceiling. The factors are never
    // examined: the refusal is by size.
    let n = 500;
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
                threshold: THRESHOLD,
                remaining_diagonal: &remaining,
            },
        },
        coefficients: &identity,
        electrons: 404,
        nuclear_repulsion: 0.0,
    };
    let space = ActiveSpace {
        core: (0..200).collect(),
        active: (200..204).collect(),
        electrons: 4,
    };
    let settings = casscf::Settings {
        frozen_core: 200,
        ..casscf::Settings::default()
    };
    let error = factorized::run(&Ctx::new(), &reference, &space, closed(4), settings)
        .expect_err("above the ceiling");
    assert!(
        matches!(&error, QError::Unsupported { what, .. } if what.contains("ceiling")),
        "{error}"
    );
    let need = factorized::workspace_bytes(
        factorized::Dimensions {
            basis_functions: n,
            orbitals: n,
            core: 200,
            active: 4,
            frozen_core: 200,
            vectors: 1,
        },
        closed(4),
        1,
    )
    .expect("count");
    assert!(need > factorized::MAX_WORKSPACE_BYTES);
    // The dense form refuses the same problem by its orbital ceiling.
    assert!(n > casscf::MAX_ORBITALS);
}

/// Water in aug-cc-pVDZ, 41 orbitals, with no four-index array made at any
/// step: the SCF and the factors are density-fitted. Under a memory limit
/// below both the `nbf⁴` array and the `nmo⁴` array the factorised CASSCF,
/// NEVPT2 and CASPT2 run; the dense CASSCF refuses under the same limit,
/// and so does the transformation that would make the dense theories'
/// input.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one molecule from the fitted SCF through three methods and the dense refusals"
)]
fn everything_runs_under_a_memory_limit_below_both_four_index_arrays() {
    let ctx = Ctx::new();
    let mol = molecule(&water(), 0);
    let basis = BasisSet::build("aug-cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);
    let scf = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            convergence: 1e-9,
            max_iterations: 200,
            fock: FockBuild::DensityFitted {
                auxiliary: DEFAULT_AUXILIARY,
            },
            ..ScfSettings::default()
        },
    )
    .expect("scf");
    let auxiliary = BasisSet::build(DEFAULT_AUXILIARY, &mol).expect("auxiliary");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    let factors = Factors::from_fitted(
        &fitted,
        Fitting {
            auxiliary: DEFAULT_AUXILIARY,
            n_atoms: 3,
        },
    );
    let (nbf, nmo) = (basis.n_functions(), scf.coefficients.cols());
    let space = active::window(scf.n_occupied, nmo, 4, 4).expect("window");
    let sector = closed(4);
    let settings = casscf::Settings {
        frozen_core: 1,
        ..loose()
    };
    let reference = factorized::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors,
        coefficients: &scf.coefficients,
        electrons: 10,
        nuclear_repulsion: scf.energy_nuclear,
    };

    let four_index = 8 * (nmo as u64).pow(4);
    assert!(four_index <= 8 * (nbf as u64).pow(4));
    let need = factorized::workspace_bytes(
        factorized::Dimensions {
            basis_functions: nbf,
            orbitals: nmo,
            core: space.core.len(),
            active: 4,
            frozen_core: 1,
            vectors: fitted.naux,
        },
        sector,
        rayon::current_num_threads(),
    )
    .expect("count");
    // The limit: what the factorised CASSCF states it needs, which is
    // below one four-index array over the orbitals.
    let limit = need;
    assert!(
        limit < four_index / 2,
        "{limit} bytes against a four-index array of {four_index}"
    );
    let limited = Ctx::new().with_memory_limit(limit);
    let result =
        factorized::run(&limited, &reference, &space, sector, settings).expect("factorised");
    assert_eq!(result.workspace_bytes, need);
    assert_eq!(limited.memory().used(), 0, "the reservation is returned");
    println!(
        "H2O/aug-cc-pVDZ: {nmo} orbitals, {} vectors; CASSCF {:.9} Eh in {} iterations under \
         {limit} bytes; one n^4 array is {four_index}",
        fitted.naux, result.energy_total, result.iterations
    );
    // One byte less is refused, by admission.
    let short = Ctx::new().with_memory_limit(need - 1);
    let error =
        factorized::run(&short, &reference, &space, sector, settings).expect_err("one byte short");
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");

    let theories = theories(1);
    let own = pt::Reference::from_casscf(&result, &reference);
    let baseline = pt::run(&limited, &result, &own, &theories).expect("theories");
    assert_eq!(limited.memory().used(), 0);
    let sc = pt::evaluate_nevpt2(&limited, &own, theories.nevpt2.as_ref().expect("settings"))
        .expect("nevpt2");
    let pt2 = pt::evaluate_caspt2(&limited, &own, theories.caspt2.as_ref().expect("settings"))
        .expect("caspt2");
    assert!(sc.workspace_bytes <= limit && pt2.workspace_bytes <= limit);
    // What each evaluation was admitted for is what the planning functions
    // state beforehand.
    let dimensions = pt::Dimensions {
        basis_functions: nbf,
        orbitals: nmo,
        mean_field_vectors: fitted.naux,
        correlation_vectors: fitted.naux,
    };
    assert_eq!(
        pt::nevpt2_workspace_bytes(
            dimensions,
            &space,
            sector,
            theories.nevpt2.as_ref().expect("settings")
        )
        .expect("count"),
        sc.workspace_bytes
    );
    assert_eq!(
        pt::caspt2_workspace_bytes(
            dimensions,
            &space,
            sector,
            theories.caspt2.as_ref().expect("settings")
        )
        .expect("count"),
        pt2.workspace_bytes
    );
    for entry in &baseline.baseline.entries {
        println!("  {:<12} {:.9} Eh", entry.method, entry.energy_total);
    }
    // The stand-alone evaluations are the baseline's, bit for bit.
    assert_eq!(
        sc.nevpt2.strongly_contracted.total.to_bits(),
        baseline
            .baseline
            .nevpt2
            .as_ref()
            .expect("nevpt2")
            .strongly_contracted
            .total
            .to_bits()
    );
    assert_eq!(
        pt2.report.result.total.to_bits(),
        baseline
            .baseline
            .caspt2
            .as_ref()
            .expect("caspt2")
            .total
            .to_bits()
    );

    // The dense path under the same limit. Its integral array is zeros of
    // the right length: the refusal is by size, before an integral is read.
    let eri = vec![0.0; nbf.pow(4)];
    let dense = casscf::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        eri: &eri,
        coefficients: &scf.coefficients,
        electrons: 10,
        nuclear_repulsion: scf.energy_nuclear,
    };
    let error = casscf::run(&limited, &dense, &space, sector, settings).expect_err("dense casscf");
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    let error = qemicore_corr::ao2mo::full(&limited, &eri, &result.coefficients)
        .expect_err("the dense theories' input");
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
}

#[test]
fn cancellation_and_non_convergence_are_reported() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let space = system.window(4, 4);
    let sector = closed(4);
    let cholesky = system.mol.cholesky(&ctx, THRESHOLD);
    let factors = Factors::from_cholesky(&cholesky, THRESHOLD);
    let reference = system.factorised(factors, &system.mol.coefficients);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        factorized::run(&cancelled, &reference, &space, sector, loose()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    let error = factorized::orbital_gradient(&cancelled, &reference, &space, sector, 0)
        .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");

    // Too few macro-iterations: an error carrying every iteration, and no
    // energy.
    let error = factorized::run(
        &ctx,
        &reference,
        &space,
        sector,
        casscf::Settings {
            max_iterations: 3,
            ..loose()
        },
    )
    .expect_err("three iterations are not enough");
    let message = error.to_string();
    assert_eq!(error.code(), "NUMERIC", "{message}");
    assert!(
        message.contains("did not converge in 3 macro-iterations"),
        "{message}"
    );
    assert!(message.contains("corr/casscf/factorized"), "{message}");
    assert_eq!(message.matches('[').count(), 3, "{message}");

    let converged = factorized::run(&ctx, &reference, &space, sector, loose()).expect("casscf");
    let own = pt::Reference::from_casscf(&converged, &reference);
    let error =
        pt::evaluate_nevpt2(&cancelled, &own, &nevpt2::Settings::default()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    let error =
        pt::evaluate_caspt2(&cancelled, &own, &caspt2::Settings::default()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    let error =
        pt::run(&cancelled, &converged, &own, &mrpt::Settings::default()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    // A CASPT2 solve allowed one iteration reports its residual history.
    let error = pt::evaluate_caspt2(
        &ctx,
        &own,
        &caspt2::Settings {
            max_iterations: 1,
            ..caspt2::Settings::default()
        },
    )
    .expect_err("one iteration");
    assert_eq!(error.code(), "NUMERIC", "{error}");
    // Memory: a budget of one kilobyte admits nothing.
    let starved = Ctx::new().with_memory_limit(1024);
    for error in [
        factorized::run(&starved, &reference, &space, sector, loose())
            .map(|_| ())
            .expect_err("starved"),
        pt::evaluate_nevpt2(&starved, &own, &nevpt2::Settings::default())
            .map(|_| ())
            .expect_err("starved"),
        pt::evaluate_caspt2(&starved, &own, &caspt2::Settings::default())
            .map(|_| ())
            .expect_err("starved"),
    ] {
        assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    }
}

/// Everything a run returns as numbers, as bits.
fn bits(system: &System, sector: Sector, threads: usize) -> Vec<u64> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(|| {
            let ctx = Ctx::new();
            let space = system.window(4, 4);
            let cholesky = system.mol.cholesky(&ctx, THRESHOLD);
            let factors = Factors::from_cholesky(&cholesky, THRESHOLD);
            let reference = system.factorised(factors, &system.mol.coefficients);
            let result =
                factorized::run(&ctx, &reference, &space, sector, loose()).expect("casscf");
            let found = pt::run(
                &ctx,
                &result,
                &pt::Reference::from_casscf(&result, &reference),
                &theories(0),
            )
            .expect("theories");
            let mut out = vec![
                result.energy_total.to_bits(),
                result.gradient_norm.to_bits(),
                u64::from(result.iterations),
            ];
            out.extend(result.coefficients.as_slice().iter().map(|x| x.to_bits()));
            out.extend(result.natural_occupations.iter().map(|x| x.to_bits()));
            out.extend(result.two_particle_density.iter().map(|x| x.to_bits()));
            for entry in &found.baseline.entries {
                out.push(entry.energy_total.to_bits());
            }
            let nevpt2 = found.baseline.nevpt2.expect("nevpt2");
            out.extend(
                nevpt2
                    .strongly_contracted
                    .classes
                    .iter()
                    .map(|x| x.to_bits()),
            );
            out.extend(
                found
                    .baseline
                    .caspt2
                    .expect("caspt2")
                    .classes
                    .iter()
                    .map(|x| x.to_bits()),
            );
            out
        })
}

#[test]
fn one_two_and_eight_threads_give_the_same_bits() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let one = bits(&system, closed(4), 1);
    assert_eq!(one, bits(&system, closed(4), 2));
    assert_eq!(one, bits(&system, closed(4), 8));
}
