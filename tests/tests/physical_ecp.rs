//! Test-only SBKJC LiH validation of the existing native model-HF APIs.
//! Numerical self-consistency is not a physical-accuracy or stability certificate.

#[path = "../../crates/qemicore-ints/tests/fixtures/sbkjc_li.rs"]
mod fixture;

use qemicore_common::{ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_ints::relativistic::semilocal;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Point;
use qemicore_scf::{grad::autodiff, rhf};
use qemicore_tensor::dense::Matrix;

fn settings() -> rhf::ModelSettings {
    rhf::ModelSettings {
        convergence: 1e-11,
        max_iterations: 200,
        quadrature: semilocal::Settings {
            tolerance: 1e-11,
            max_rounds: 2,
        },
        ..rhf::ModelSettings::default()
    }
}

fn run(distance: f64) -> rhf::ModelRhfResult {
    assert!(fixture::NOTICE.contains("Copyright (c) 2020"));
    assert!(fixture::PROVENANCE.contains("10.1063/1.447604"));
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let (mol, basis) = fixture::molecule(Some(distance), Point::bohr(0.0, 0.0, 0.0));
    let model = fixture::potential();
    let result = rhf::run_model(
        &ctx,
        &mol,
        &basis,
        &[semilocal::Site {
            atom: 0,
            potential: &model,
        }],
        settings(),
    )
    .expect("native model RHF on the test-only candidate");
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut value = 0.0;
    for p in 0..a.rows() {
        for q in 0..a.cols() {
            value += a.get(p, q) * b.get(q, p);
        }
    }
    value
}

#[test]
fn lih_valence_state_reconstructs_its_density_and_total_energy() {
    let result = run(3.0);
    let (mol, basis) = fixture::molecule(Some(3.0), Point::bohr(0.0, 0.0, 0.0));
    let ctx = Ctx::new();
    let overlap = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let kinetic = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let h = kinetic
        .axpy(1.0, &result.model.hamiltonian.attraction)
        .unwrap();
    let eri = MdEngine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let p = &result.scf.density;
    assert_eq!(result.scf.coefficients.cols(), basis.n_functions());
    assert!((trace_product(p, &overlap) - 2.0).abs() < 1e-9);
    let psp = p.matmul(&overlap).unwrap().matmul(p).unwrap();
    assert!(psp.axpy(-2.0, p).unwrap().norm() < 1e-8);
    let mut energy = result.model.hamiltonian.nuclear_repulsion + trace_product(p, &h);
    let n = basis.n_functions();
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    energy += (0.5 * p.get(a, b) * p.get(c, d) - 0.25 * p.get(a, c) * p.get(b, d))
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    assert!((energy - result.scf.energy_total).abs() < 1e-9);
    assert_eq!(result.scf.n_occupied, 1);
    assert!(result.scf.residual < 1e-11);
    assert_eq!(result.model.hamiltonian.effective_charges, [1, 1]);
    assert_eq!(result.model.hamiltonian.removed_core_electrons, 2);
    assert_eq!(
        result.scf.energy_nuclear.to_bits(),
        (1.0_f64 / 3.0).to_bits()
    );
    assert_eq!(
        mol.n_electrons().unwrap(),
        4,
        "physical molecule is unchanged"
    );
    assert_eq!(result.scf.budget.basis(), Some(ConfidenceBasis::Heuristic));
    assert!(result.scf.stability.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn lih_analytic_bond_derivative_matches_two_energy_difference_steps() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let (mol, basis) = fixture::molecule(Some(3.0), Point::bohr(0.0, 0.0, 0.0));
    let model = fixture::potential();
    let derivative = autodiff::model_directional(
        &ctx,
        &mol,
        &basis,
        &[semilocal::Site {
            atom: 0,
            potential: &model,
        }],
        &[[0.0; 3], [0.0, 0.0, 1.0]],
        semilocal::DirectionalSettings {
            value: settings().quadrature,
            derivative_tolerance: 1e-10,
        },
    )
    .expect("native derivative on its accepted mesh");
    assert!(derivative.energy_consistency_change < 1e-9);
    let ordinary = run(3.0);
    assert!((derivative.reference.scf.energy_total - ordinary.scf.energy_total).abs() < 1e-9);
    for step in [4e-4, 2e-4] {
        let plus = run(3.0 + step).scf.energy_total;
        let minus = run(3.0 - step).scf.energy_total;
        let difference = (plus - minus) / (2.0 * step);
        assert!(
            (difference - derivative.derivative).abs() < 1e-6,
            "step {step}: finite difference {difference}, analytic {}",
            derivative.derivative
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn lih_native_model_state_keeps_bits_across_worker_counts() {
    let reference = run(3.0);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| run(3.0));
        assert_eq!(
            result.scf.energy_total.to_bits(),
            reference.scf.energy_total.to_bits()
        );
        assert_eq!(result.scf.iterations, reference.scf.iterations);
        assert_eq!(result.model.refinement, reference.model.refinement);
        assert_eq!(
            result.scf.density.as_slice().len(),
            reference.scf.density.as_slice().len()
        );
        for (actual, expected) in result
            .scf
            .density
            .as_slice()
            .iter()
            .zip(reference.scf.density.as_slice())
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
