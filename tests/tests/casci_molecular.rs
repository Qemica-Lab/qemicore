//! Fixed-orbital CI with native molecular integrals and frozen-core projection.
//! Numerical consistency checks, not external benchmarks or accuracy claims.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::{
    active,
    casci::{self, Sector},
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::io;
use qemicore_ops::{fock, jordan_wigner};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

struct Molecular {
    core: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
    hf_energy: f64,
}

fn molecular(ctx: &Ctx, geometry: &str) -> Molecular {
    let mol = io::parse(geometry, io::Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let kinetic = engine
        .one_electron(
            ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let potential = engine
        .one_electron(
            ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let scf = rhf::run(ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    Molecular {
        core: kinetic.axpy(1.0, &potential).unwrap(),
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: mol.nuclear_repulsion().unwrap(),
        hf_energy: scf.energy_total,
    }
}

fn project(
    ctx: &Ctx,
    mol: &Molecular,
    coefficients: &Matrix<f64>,
    electrons: usize,
    orbitals: usize,
) -> active::ActiveHamiltonian {
    let space = active::window(mol.occupied, coefficients.cols(), electrons, orbitals).unwrap();
    active::hamiltonian(ctx, &mol.core, &mol.eri, coefficients, &space).unwrap()
}

fn determinant_energy(h: &active::ActiveHamiltonian, pairs: usize) -> f64 {
    let n = h.one_body.rows();
    let g = |p, q, r, s| h.two_body[((p * n + q) * n + r) * n + s];
    let mut energy = h.core_energy;
    for i in 0..pairs {
        energy += 2.0 * h.one_body.get(i, i);
        for j in 0..pairs {
            energy += 2.0 * g(i, i, j, j) - g(i, j, j, i);
        }
    }
    energy
}

#[test]
fn hydrogen_ground_energy_matches_pauli_oracle_and_full_space_rotation() {
    let ctx = Ctx::new();
    for separation in [0.74, 1.8] {
        let mol = molecular(
            &ctx,
            &format!("2\nnative CI geometry\nH 0 0 0\nH 0 0 {separation}\n"),
        );
        let h = project(&ctx, &mol, &mol.coefficients, 2, 2);
        let sector = Sector { alpha: 1, beta: 1 };
        let reference = casci::run(&ctx, &h, sector).unwrap();
        let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
        let (oracle, _) = fock::ground_state_in_sector(&ctx, &pauli, 2, 0).unwrap();
        assert!((reference.energy - oracle - h.core_energy).abs() < 1e-10);
        assert!((determinant_energy(&h, 1) + mol.nuclear - mol.hf_energy).abs() < 1e-8);
        assert!(reference.energy + mol.nuclear < mol.hf_energy - 1e-5);
        assert!(reference.residual_norm < 1e-10);
        // Mix occupied and virtual orbitals. Full CI must be unchanged even
        // though its coefficient vector and individual matrix entries change.
        let (sine, cosine) = 0.37_f64.sin_cos();
        let mut rotated = mol.coefficients.clone();
        for row in 0..rotated.rows() {
            let a = mol.coefficients.get(row, 0);
            let b = mol.coefficients.get(row, 1);
            rotated.set(row, 0, cosine * a + sine * b);
            rotated.set(row, 1, -sine * a + cosine * b);
        }
        let other = project(&ctx, &mol, &rotated, 2, 2);
        let rotated_reference = casci::run(&ctx, &other, sector).unwrap();
        assert!((rotated_reference.energy - reference.energy).abs() < 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn water_nested_spaces_are_variational_and_core_energy_is_counted_once() {
    let ctx = Ctx::new();
    let mol = molecular(
        &ctx,
        "3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
    );
    let mut previous = mol.hf_energy;
    let mut smallest = None;
    for (electrons, orbitals, determinants) in [(2, 2, 4), (4, 4, 36), (6, 5, 100), (10, 7, 441)] {
        let h = project(&ctx, &mol, &mol.coefficients, electrons, orbitals);
        let sector = Sector {
            alpha: electrons / 2,
            beta: electrons / 2,
        };
        let reference = casci::run(&ctx, &h, sector).unwrap();
        let energy = reference.energy + mol.nuclear;
        assert_eq!(reference.determinants.len(), determinants);
        assert!((determinant_energy(&h, electrons / 2) + mol.nuclear - mol.hf_energy).abs() < 1e-8);
        assert!((reference.energy - reference.active_energy - h.core_energy).abs() < 1e-12);
        assert!(
            energy <= previous + 1e-9,
            "CAS({electrons},{orbitals}) {energy} > {previous}"
        );
        assert!(reference.residual_norm < 1e-8);
        assert!(reference.norm_error < 1e-10);
        if orbitals <= 4 {
            let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
            let (oracle, _) = fock::ground_state_in_sector(&ctx, &pauli, electrons, 0).unwrap();
            assert!((reference.energy - oracle - h.core_energy).abs() < 1e-9);
        }
        smallest.get_or_insert(energy);
        previous = energy;
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(smallest.unwrap() - previous > 1e-4);
}

#[test]
fn publication_keeps_the_rust_reference_separate_from_budget_claims() {
    let document = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let methods: Vec<_> = document["methods"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|method| method["module"] == "qemicore_corr::casci")
        .collect();
    assert_eq!(methods.len(), 1);
    let method = methods[0];
    assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
    assert!(method["budget_terms"].as_array().unwrap().is_empty());
    assert!(
        method["no_budget_term"]
            .as_str()
            .unwrap()
            .contains("does not quantify")
    );
    let limitations = method["validity"]["limitations"].as_array().unwrap();
    assert!(
        limitations
            .iter()
            .any(|v| v.as_str().unwrap().contains("Rust API only"))
    );
    assert!(
        limitations
            .iter()
            .any(|v| v.as_str().unwrap().contains("NEVPT2"))
    );
    assert!(
        limitations
            .iter()
            .any(|v| v.as_str().unwrap().contains("active one-particle density"))
    );
    let citations = qemicore_common::provenance::citation::for_module("qemicore_corr::casci");
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].key, "condon1930ci");
}
