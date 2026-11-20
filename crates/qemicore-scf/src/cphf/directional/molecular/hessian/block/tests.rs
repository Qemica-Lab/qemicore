use super::*;
use crate::cphf::block::{FrequencyTarget, frequency};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};

/// The asymmetric water of the per-coordinate tests: no symmetry relates the
/// right-hand sides, so the shared subspace earns its savings honestly.
pub(crate) fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0.15, 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(-0.1, -1.3309, -0.7867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn block_hessian_matches_the_per_coordinate_path_with_fewer_builds() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let old = reference.hessian().unwrap();
    let new = reference.hessian_block(&BlockSettings::default()).unwrap();
    let difference = max_difference(&old.matrix, &new.hessian.matrix);
    let per_coordinate_builds: usize = old.iterations.iter().sum::<usize>() + 2 * 3 * mol.len();
    eprintln!(
        "water STO-3G RHF: |ΔH| {difference:.2e}; builds per-coordinate {per_coordinate_builds} \
         block {} (products {}, rounds {}); linear consistency {:.2e}",
        new.report.fock_builds,
        new.report.products,
        new.report.rounds,
        new.report.linear_consistency
    );
    assert!(difference < 1e-7, "{difference}");
    assert!(new.report.fock_builds < per_coordinate_builds);
    assert!(new.report.linear_consistency < 1e-9);
    assert!(new.hessian.asymmetry < 2e-8);
    assert!(new.hessian.translational_residual < 2e-8);
    for g in 0..mol.len() {
        for k in 0..3 {
            assert!((old.gradient[g][k] - new.hessian.gradient[g][k]).abs() < 1e-12);
        }
    }
}

/// One 3-21G water reference (a 40-parameter rotation space, so loose
/// solves are genuinely loose) serves the error-estimate and stopping checks;
/// its response-independent pieces are prepared once.
#[test]
#[allow(clippy::too_many_lines, reason = "one fixture, three checks")]
fn residual_estimate_brackets_loose_solves_and_drives_frequency_stopping() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("3-21G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let problem = soscf::Rhf::new(
        &ctx,
        &reference.fock,
        &reference.state.coefficients,
        reference.state.n_occupied,
        &reference.eri,
    )
    .unwrap();
    // Lowest orbital-Hessian eigenvalue for the remainder bound. A converged
    // Davidson root is an upper bound on λ_min, so the bound uses half of it.
    let lowest = crate::stability::lowest_mode(&ctx, &problem, 100, 1e-10)
        .unwrap()
        .eigenvalue;
    assert!(lowest > 0.0);
    let prepared = reference.prepare_block(None).unwrap();
    let tight = reference
        .solve_prepared(
            &prepared,
            &BlockSettings {
                tolerance: 1e-11,
                ..BlockSettings::default()
            },
        )
        .unwrap();
    let count = 3 * mol.len();
    for tolerance in [1e-2, 1e-4] {
        let settings = BlockSettings {
            tolerance,
            lowest_eigenvalue: Some(0.5 * lowest),
            ..BlockSettings::default()
        };
        let loose = reference.solve_prepared(&prepared, &settings).unwrap();
        let remainder = loose.error.remainder.as_ref().unwrap();
        let mut worst_true = 0.0_f64;
        let mut worst_miss = 0.0_f64;
        for a in 0..count {
            for b in 0..count {
                let truth = loose.hessian.matrix.get(a, b) - tight.hessian.matrix.get(a, b);
                let estimate = loose.error.first_order.get(a, b);
                let miss = (truth - estimate).abs();
                assert!(
                    miss <= remainder.get(a, b) + 1e-11,
                    "tol {tolerance} ({a},{b}): truth {truth:e} estimate {estimate:e} \
                     bound {:e}",
                    remainder.get(a, b)
                );
                worst_true = worst_true.max(truth.abs());
                worst_miss = worst_miss.max(miss);
            }
        }
        eprintln!(
            "3-21G tol {tolerance:.0e}: max |H−H*| {worst_true:.2e}, after subtracting the \
             estimate {worst_miss:.2e}, rounds {} products {}, linear consistency {:.1e}",
            loose.report.rounds, loose.report.products, loose.report.linear_consistency
        );
        assert!(loose.report.linear_consistency < 1e-9);
        assert!(worst_miss <= 0.5 * worst_true + 1e-11);
    }
    // Adaptive stopping on a frequency target.
    let target = FrequencyTarget {
        tolerance_cm: 1.0,
        ..FrequencyTarget::default()
    };
    let adaptive = reference
        .solve_prepared(
            &prepared,
            &BlockSettings {
                stopping: Stopping::Frequency(target.clone()),
                ..BlockSettings::default()
            },
        )
        .unwrap();
    let predicted = adaptive.report.predicted_frequency_error_cm.unwrap();
    let zero = Matrix::square(count);
    let exact =
        frequency::predicted_errors(&ctx, &mol, &tight.hessian.matrix, &zero, None).unwrap();
    let approximate =
        frequency::predicted_errors(&ctx, &mol, &adaptive.hessian.matrix, &zero, None).unwrap();
    let mut worst = 0.0_f64;
    for (e, a) in exact.iter().zip(&approximate) {
        if e.frequency_cm.abs() > target.floor_cm {
            worst = worst.max((e.frequency_cm - a.frequency_cm).abs());
        }
    }
    eprintln!(
        "frequency rule: {} rounds ({} products) vs {} ({}), predicted {predicted:.3e} cm-1, \
         actual {worst:.3e} cm-1, modes {:?}",
        adaptive.report.rounds,
        adaptive.report.products,
        tight.report.rounds,
        tight.report.products,
        exact.iter().map(|m| m.frequency_cm).collect::<Vec<_>>()
    );
    assert!(adaptive.report.stopped_early);
    assert!(adaptive.report.products < tight.report.products);
    assert!(predicted <= target.tolerance_cm);
    assert!(worst <= target.tolerance_cm);
}

pub(crate) fn benchmark_molecules() -> Vec<(&'static str, Molecule)> {
    let molecule = |atoms: &[(&str, [f64; 3])], multiplicity| {
        Molecule::new(
            atoms
                .iter()
                .map(|(s, r)| Atom::new(s, Point::bohr(r[0], r[1], r[2])).unwrap())
                .collect(),
            0,
            multiplicity,
        )
        .unwrap()
    };
    vec![
        ("H2O", water()),
        (
            "NH3",
            molecule(
                &[
                    ("N", [0.0, 0.0, 0.13]),
                    ("H", [0.0, 1.77, -0.58]),
                    ("H", [1.53, -0.89, -0.60]),
                    ("H", [-1.55, -0.88, -0.57]),
                ],
                1,
            ),
        ),
        (
            "H2CO",
            molecule(
                &[
                    ("C", [0.0, 0.0, -1.01]),
                    ("O", [0.02, 0.0, 1.27]),
                    ("H", [0.0, 1.78, -2.11]),
                    ("H", [0.03, -1.75, -2.12]),
                ],
                1,
            ),
        ),
    ]
}

/// Cost of the two paths on the tiny benchmark set (run in release:
/// `cargo test --release -p qemicore-scf --lib -- --ignored benchmark`).
#[test]
#[ignore = "timing benchmark; run explicitly in release"]
fn benchmark_rhf_block_against_per_coordinate() {
    let ctx = Ctx::new();
    for (name, mol) in benchmark_molecules() {
        for basis_name in ["STO-3G", "6-31G"] {
            let basis = BasisSet::build(basis_name, &mol).unwrap();
            let reference = Reference::new(&ctx, &mol, &basis).unwrap();
            let start = std::time::Instant::now();
            let old = reference.hessian().unwrap();
            let old_total = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let mut iterations = 0;
            for a in 0..3 * mol.len() {
                iterations += reference
                    .directional(&seed(mol.len(), a))
                    .unwrap()
                    .relaxed
                    .iterations;
            }
            let old_response = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let (new, mixed) = reference
                .hessian_block_with(&BlockSettings::default(), None)
                .unwrap();
            let new_total = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let _ = reference
                .hessian_block_with(&BlockSettings::default(), Some(&mixed))
                .unwrap();
            let new_response = start.elapsed().as_secs_f64();
            let builds_old = iterations + 2 * 3 * mol.len();
            eprintln!(
                "BENCH RHF {name}/{basis_name} nbf {}: |dH| {:.1e} builds {builds_old} -> {} \
                 (products {} rounds {}) response {old_response:.3}s -> {new_response:.3}s \
                 total {old_total:.2}s -> {new_total:.2}s",
                basis.n_functions(),
                max_difference(&old.matrix, &new.hessian.matrix),
                new.report.fock_builds,
                new.report.products,
                new.report.rounds,
            );
        }
    }
}
