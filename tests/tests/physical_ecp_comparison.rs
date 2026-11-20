//! Native finite-basis LiH curve comparison, not experimental calibration.
//! Absolute all-electron and ECP energies carry different core offsets.

#[path = "../../crates/qemicore-ints/tests/fixtures/sbkjc_li.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, relativistic::semilocal,
};
use qemicore_mol::Point;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

fn electrons(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> f64 {
    let overlap = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let mut trace = 0.0;
    for p in 0..density.rows() {
        for q in 0..density.cols() {
            trace += density.get(p, q) * overlap.get(q, p);
        }
    }
    trace
}

fn sample(ctx: &Ctx, distance: f64) -> (f64, f64) {
    let potential = fixture::potential();
    let (mol, ecp_basis) = fixture::molecule(Some(distance), Point::bohr(0.0, 0.0, 0.0));
    let model = rhf::run_model(
        ctx,
        &mol,
        &ecp_basis,
        &[semilocal::Site {
            atom: 0,
            potential: &potential,
        }],
        rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            quadrature: semilocal::Settings {
                tolerance: 1e-11,
                max_rounds: 2,
            },
            ..rhf::ModelSettings::default()
        },
    )
    .expect("native SBKJC reference within its unchanged numerical domain");
    let ae_basis = BasisSet::build("cc-pVDZ", &mol).unwrap();
    let ae = rhf::run(
        ctx,
        &mol,
        &ae_basis,
        &MdEngine,
        ScfSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..ScfSettings::default()
        },
    )
    .expect("native all-electron cc-pVDZ reference");
    assert_eq!(mol.n_electrons().unwrap(), 4);
    assert_eq!(model.scf.n_occupied, 1);
    assert_eq!(ae.n_occupied, 2);
    assert_eq!(model.model.hamiltonian.removed_core_electrons, 2);
    assert_eq!(model.model.hamiltonian.effective_charges, [1, 1]);
    assert!((electrons(ctx, &mol, &ecp_basis, &model.scf.density) - 2.0).abs() < 1e-9);
    assert!((electrons(ctx, &mol, &ae_basis, &ae.density) - 4.0).abs() < 1e-9);
    assert!(model.scf.residual < 1e-11);
    assert!(ae.residual < 1e-11);
    assert!(model.scf.energy_total.is_finite());
    assert!(ae.energy_total.is_finite());
    assert_eq!(ctx.memory().used(), 0);
    (model.scf.energy_total, ae.energy_total)
}

#[test]
fn lih_relative_bond_curve_compares_native_ecp_and_all_electron_references() {
    assert!(fixture::NOTICE.contains("Copyright (c) 2020"));
    assert!(fixture::PROVENANCE.contains("10.1063/1.447604"));
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    // These are chosen test geometries, not imported experimental values.
    // The largest distance stays below the existing basis-displacement guard.
    let distances = [2.6, 2.8, 3.0, 3.2, 3.4];
    let mut ecp_energies = Vec::new();
    let mut ae_energies = Vec::new();
    for distance in distances {
        let (ecp, ae) = sample(&ctx, distance);
        ecp_energies.push(ecp);
        ae_energies.push(ae);
    }
    for (name, energies) in [
        ("SBKJC", &ecp_energies),
        ("all-electron cc-pVDZ", &ae_energies),
    ] {
        let minimum = energies
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        assert!(
            minimum > 0 && minimum + 1 < distances.len(),
            "{name}: sampled well must be inside the declared interval: {energies:?}"
        );
    }
    let mut maximum_difference = 0.0_f64;
    println!("Native RHF finite-basis comparison only; no accuracy or transferability bound.");
    println!("r_bohr ecp_total_Ha ae_total_Ha ecp_relative_Ha ae_relative_Ha difference_Ha");
    for (index, distance) in distances.iter().enumerate() {
        let ecp_relative = ecp_energies[index] - ecp_energies[2];
        let ae_relative = ae_energies[index] - ae_energies[2];
        let difference = ecp_relative - ae_relative;
        assert!(difference.is_finite());
        maximum_difference = maximum_difference.max(difference.abs());
        println!(
            "{distance:.1} {:.12} {:.12} {ecp_relative:.12} {ae_relative:.12} {difference:.12}",
            ecp_energies[index], ae_energies[index]
        );
    }
    println!(
        "Measured maximum relative-curve difference: {maximum_difference:.12} Ha (not a bound)."
    );
    assert_eq!(ctx.memory().used(), 0);
}
