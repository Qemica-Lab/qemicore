//! CASSCF on the direct configuration solver against the same calculation
//! on the dense one.
//!
//! The two solvers return the same states in the same conventions
//! (`casci::direct`), so a CASSCF that reads its states, densities and
//! `⟨S²⟩` from the string tables must converge to the orbitals and the
//! energy the dense route converges to: state-specific closed and open
//! shell, and state-averaged. Every active space is at most four electrons
//! in four orbitals.

mod cc_support;

use cc_support::{Molecular, molecular, molecule};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector, Solver};
use qemicore_corr::casscf::{self, CasscfResult, Settings, StateAverage};
use qemicore_corr::{dyall, mrpt};

fn settings(ci: Solver) -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        max_iterations: 200,
        ci,
        ..Settings::default()
    }
}

fn reference(mol: &Molecular) -> casscf::Reference<'_> {
    casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    }
}

fn water(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "6-31G")
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn run(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    sector: Sector,
    average: Option<&StateAverage>,
    ci: Solver,
) -> (CasscfResult, f64) {
    let started = std::time::Instant::now();
    let result = match average {
        None => casscf::run(ctx, &reference(mol), space, sector, settings(ci)),
        Some(average) => {
            casscf::run_state_averaged(ctx, &reference(mol), space, sector, average, settings(ci))
        }
    }
    .expect("casscf");
    (result, started.elapsed().as_secs_f64())
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

#[test]
fn state_specific_casscf_converges_to_the_dense_routes_energy() {
    let ctx = Ctx::new();
    let water = water(&ctx);
    let lih = lih(&ctx);
    for (name, mol, electrons, orbitals, sector) in [
        ("LiH CAS(2,2)", &lih, 2, 2, Sector { alpha: 1, beta: 1 }),
        ("water CAS(2,2)", &water, 2, 2, Sector { alpha: 1, beta: 1 }),
        ("water CAS(4,4)", &water, 4, 4, Sector { alpha: 2, beta: 2 }),
        // The lowest M_S = 1 state: an open shell, N_alpha ≠ N_beta.
        (
            "water CAS(4,4) triplet",
            &water,
            4,
            4,
            Sector { alpha: 3, beta: 1 },
        ),
    ] {
        let space = active::window(mol.occupied, mol.nmo(), electrons, orbitals).expect("window");
        let (dense, dense_seconds) = run(&ctx, mol, &space, sector, None, Solver::Dense);
        let (direct, direct_seconds) = run(&ctx, mol, &space, sector, None, Solver::Direct);
        let gap = (direct.energy_total - dense.energy_total).abs();
        println!(
            "{name}: dense {:.12} ({} iterations, {dense_seconds:.2} s), direct {:.12} ({} \
             iterations, {direct_seconds:.2} s), |difference| {gap:.2e}",
            dense.energy_total, dense.iterations, direct.energy_total, direct.iterations,
        );
        assert!(gap < 1e-9, "{name}: {gap:e}");
        assert!((direct.spin_squared - dense.spin_squared).abs() < 1e-7);
        assert!(
            largest_difference(&direct.natural_occupations, &dense.natural_occupations) < 1e-6,
            "{name}"
        );
        assert_eq!(
            direct.wavefunction.determinants,
            dense.wavefunction.determinants
        );
        // Auto is the dense route at this size, to the bit.
        let (auto, _) = run(&ctx, mol, &space, sector, None, Solver::Auto);
        assert_eq!(
            auto.energy_total.to_bits(),
            dense.energy_total.to_bits(),
            "{name}"
        );
        assert_eq!(
            auto.wavefunction.coefficients,
            dense.wavefunction.coefficients
        );
    }
}

#[test]
fn state_averaged_casscf_converges_to_the_dense_routes_states() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let sector = Sector { alpha: 2, beta: 2 };
    let average = StateAverage::equal(2).expect("weights");
    let (dense, dense_seconds) = run(&ctx, &mol, &space, sector, Some(&average), Solver::Dense);
    let (direct, direct_seconds) = run(&ctx, &mol, &space, sector, Some(&average), Solver::Direct);
    let gap = (direct.energy_total - dense.energy_total).abs();
    println!(
        "water CAS(4,4), two singlets: dense {:.12} ({} iterations, {dense_seconds:.2} s), \
         direct {:.12} ({} iterations, {direct_seconds:.2} s), |difference| {gap:.2e}",
        dense.energy_total, dense.iterations, direct.energy_total, direct.iterations,
    );
    assert!(gap < 1e-9, "{gap:e}");
    let (dense_states, direct_states) = (
        dense.state_average.as_ref().expect("dense states"),
        direct.state_average.as_ref().expect("direct states"),
    );
    assert_eq!(direct_states.len(), 2);
    for (a, b) in direct_states.iter().zip(dense_states) {
        assert!((a.energy_total - b.energy_total).abs() < 1e-8);
        assert!(a.spin_squared.abs() < 1e-8, "a singlet: {}", a.spin_squared);
        assert!((a.spin_squared - b.spin_squared).abs() < 1e-8);
    }
    let relaxed = direct.relaxed.expect("the relaxed check ran");
    assert!(relaxed.lowest_curvature > -casscf::RELAXED_NEGATIVE_CURVATURE);
}

#[test]
fn the_gradient_entry_points_and_the_dense_ceiling_are_unchanged() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    // CAS(2,2) in LiH: the dense solver named explicitly is the default,
    // and `Auto` is the same bits at this size.
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let sector = Sector { alpha: 1, beta: 1 };
    let default =
        casscf::run(&ctx, &reference(&mol), &space, sector, Settings::default()).expect("default");
    let dense = casscf::run(
        &ctx,
        &reference(&mol),
        &space,
        sector,
        Settings {
            ci: Solver::Dense,
            ..Settings::default()
        },
    )
    .expect("dense");
    assert_eq!(default.energy_total.to_bits(), dense.energy_total.to_bits());
    // The library's default is the dense solver, ceiling included; `Auto`
    // is the job layer's.
    assert_eq!(Settings::default().ci, Solver::Dense);
    // The dense sector count still refuses above its ceiling, which is what
    // every consumer that builds explicit sector vectors is held to.
    let refused = casci::dimension(8, Sector { alpha: 4, beta: 4 }).unwrap_err();
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert_eq!(
        casci::sector_dimension(8, Sector { alpha: 4, beta: 4 }).unwrap(),
        4900
    );
}

/// What builds explicit sector vectors or matrices is still held to the
/// dense ceiling, and refuses a larger space from its shape alone: nothing
/// here runs a calculation.
#[test]
fn the_perturbation_theories_refuse_a_space_above_the_dense_ceiling_from_its_shape() {
    // Two core orbitals and eight active ones in twelve.
    let space = |electrons: usize| ActiveSpace {
        core: vec![0, 1],
        active: (2..10).collect(),
        electrons,
    };
    // CAS(8,8): the reference sector itself, 4900 determinants.
    let wide = Sector { alpha: 4, beta: 4 };
    // CAS(10,8): the reference fits (3136); the sector with two electrons
    // removed, (4, 4), does not.
    let narrow = Sector { alpha: 5, beta: 5 };
    assert!(casci::dimension(8, narrow).is_ok());
    let factors = mrpt::factorized::Dimensions {
        basis_functions: 12,
        orbitals: 12,
        mean_field_vectors: 40,
        correlation_vectors: 40,
    };
    for (sector, electrons) in [(wide, 8), (narrow, 10)] {
        let space = space(electrons);
        let refusals = [
            (
                "NEVPT2 (factored)",
                mrpt::nevpt2::workspace_bytes(
                    12,
                    &space,
                    sector,
                    &mrpt::nevpt2::Settings::default(),
                )
                .map(|_| ()),
            ),
            (
                "CASPT2 (factored)",
                mrpt::caspt2::workspace_bytes(
                    12,
                    &space,
                    sector,
                    &mrpt::caspt2::Settings::default(),
                )
                .map(|_| ()),
            ),
            (
                "NEVPT2 (frame)",
                mrpt::nevpt2::workspace_bytes(
                    12,
                    &space,
                    sector,
                    &mrpt::nevpt2::Settings {
                        evaluation: mrpt::nevpt2::Evaluation::Frame,
                        ..mrpt::nevpt2::Settings::default()
                    },
                )
                .map(|_| ()),
            ),
            (
                "CASPT2 (frame)",
                mrpt::caspt2::workspace_bytes(
                    12,
                    &space,
                    sector,
                    &mrpt::caspt2::Settings {
                        evaluation: mrpt::caspt2::Evaluation::Frame,
                        ..mrpt::caspt2::Settings::default()
                    },
                )
                .map(|_| ()),
            ),
            (
                "NEVPT2 (factorised)",
                mrpt::factorized::nevpt2_workspace_bytes(
                    factors,
                    &space,
                    sector,
                    &mrpt::nevpt2::Settings::default(),
                )
                .map(|_| ()),
            ),
            (
                "CASPT2 (factorised)",
                mrpt::factorized::caspt2_workspace_bytes(
                    factors,
                    &space,
                    sector,
                    &mrpt::caspt2::Settings::default(),
                )
                .map(|_| ()),
            ),
        ];
        for (name, outcome) in refusals {
            let error = outcome.expect_err(name);
            println!("{name}, ({}, {}): {error}", sector.alpha, sector.beta);
            assert!(
                matches!(error.code(), "UNSUPPORTED" | "INVALID_INPUT"),
                "{name}: {error}"
            );
            assert!(error.to_string().contains("4096"), "{name}: {error}");
        }
    }
    // The Dyall Hamiltonian holds the reference sector only.
    let error = dyall::workspace_bytes(12, &space(8), wide).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("4096"), "{error}");
}
