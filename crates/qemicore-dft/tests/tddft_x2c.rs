//! Excitations of a reference optimised with another one-electron
//! Hamiltonian: the spin-free X2C-1e RHF.
//!
//! * **Override off**: [`Molecular::from_determinant`] without a core is
//!   [`Molecular::new`], bit for bit, and with `T + V` handed in explicitly
//!   it gives the same CIS energies.
//! * **Consistency**: the X2C orbitals are stationary only for the X2C core
//!   and the nonrelativistic ones only for `T + V`; each mismatch is refused
//!   by the reference's stationarity check, not computed.
//! * **Refusals**: a core of the wrong shape, an asymmetric one, and one
//!   combined with an external field.
//!
//! The excitation energies themselves are held to PySCF in
//! `qemicore-props/tests/soc_x2c_states.rs`.

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::tddft::{self, Determinant, Molecular, Spin, tda};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf, x2c};
use qemicore_tensor::dense::Matrix;

/// HCl at 2.4086 bohr: the chlorine core makes the X2C change visible.
fn hydrogen_chloride() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("Cl", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 0.0, 2.4086)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    settings
}

fn x2c_settings() -> x2c::Settings {
    x2c::Settings {
        convergence: 1e-10,
        max_iterations: 200,
        ..x2c::Settings::default()
    }
}

fn request(spin: Spin) -> tddft::Settings {
    tddft::Settings {
        roots: 3,
        spin,
        tolerance: 1e-9,
        ..tddft::Settings::default()
    }
}

fn cis(ctx: &Ctx, molecular: &Molecular<'_>, determinant: Determinant<'_>) -> Vec<f64> {
    let linear = molecular.interaction(ctx).unwrap();
    let reference = molecular.reference_for(ctx, determinant, &linear).unwrap();
    [Spin::Singlet, Spin::Triplet]
        .into_iter()
        .flat_map(|spin| {
            tda::cis(ctx, &reference, request(spin))
                .unwrap()
                .states
                .into_iter()
                .map(|s| s.energy)
        })
        .collect()
}

fn refused_as_not_stationary(error: QError) {
    match error {
        QError::InvalidInput { field, message } => {
            assert_eq!(field, "tddft.reference.stationarity", "{message}");
        }
        other => panic!("expected the stationarity refusal, got {other:?}"),
    }
}

#[test]
fn without_an_override_nothing_changes() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen_chloride();
    let engine = MdEngine::new();
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), None).unwrap();
    let plain = Molecular::new(&ctx, &mol, &basis, &engine, settings(), &scf, None).unwrap();
    let general = Molecular::from_determinant(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(),
        Determinant::from(&scf),
        None,
    )
    .unwrap();
    assert_eq!(plain.fock().as_slice(), general.fock().as_slice());
    let ours = cis(&ctx, &general, Determinant::from(&scf));
    let linear = plain.interaction(&ctx).unwrap();
    let reference = plain.reference(&ctx, &scf, &linear).unwrap();
    let theirs: Vec<f64> = [Spin::Singlet, Spin::Triplet]
        .into_iter()
        .flat_map(|spin| {
            tda::cis(&ctx, &reference, request(spin))
                .unwrap()
                .states
                .into_iter()
                .map(|s| s.energy)
        })
        .collect();
    assert_eq!(
        ours.iter().map(|e| e.to_bits()).collect::<Vec<_>>(),
        theirs.iter().map(|e| e.to_bits()).collect::<Vec<_>>()
    );

    // T + V handed in explicitly is the same Hamiltonian, through another
    // integral path.
    let one = |op| {
        engine
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .unwrap()
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let determinant = Determinant::from(&scf).with_core_hamiltonian(&core);
    let explicit =
        Molecular::from_determinant(&ctx, &mol, &basis, &engine, settings(), determinant, None)
            .unwrap();
    for (a, b) in cis(&ctx, &explicit, determinant).iter().zip(&theirs) {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }
}

#[test]
fn the_core_must_be_the_one_the_orbitals_were_optimised_with() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen_chloride();
    let engine = MdEngine::new();
    let relativistic = x2c::run_rhf(&ctx, &mol, &basis, x2c_settings()).unwrap();
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), None).unwrap();

    // The consistent pair.
    let molecular = Molecular::x2c(&ctx, &mol, &basis, &engine, &relativistic).unwrap();
    let x2c_energies = cis(&ctx, &molecular, Determinant::from(&relativistic));
    let nonrelativistic = {
        let m = Molecular::new(&ctx, &mol, &basis, &engine, settings(), &scf, None).unwrap();
        cis(&ctx, &m, Determinant::from(&scf))
    };
    // The X2C core moves the excitations of HCl by far more than the
    // solver tolerance (PySCF's numbers: about 4e-4 Eh for the lowest
    // singlet in the README of the props fixture).
    let shift = x2c_energies
        .iter()
        .zip(&nonrelativistic)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(shift > 1e-5, "X2C moved no excitation: {shift:e}");

    // X2C orbitals with T + V, and nonrelativistic orbitals with the X2C core.
    let wrong = Molecular::from_determinant(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(),
        Determinant {
            core_hamiltonian: None,
            ..Determinant::from(&relativistic)
        },
        None,
    )
    .unwrap();
    let linear = wrong.interaction(&ctx).unwrap();
    refused_as_not_stationary(
        wrong
            .reference_for(&ctx, Determinant::from(&relativistic), &linear)
            .unwrap_err(),
    );
    let swapped = Determinant::from(&scf).with_core_hamiltonian(&relativistic.hamiltonian.hcore);
    let wrong = Molecular::from_determinant(&ctx, &mol, &basis, &engine, settings(), swapped, None)
        .unwrap();
    let linear = wrong.interaction(&ctx).unwrap();
    refused_as_not_stationary(wrong.reference_for(&ctx, swapped, &linear).unwrap_err());
}

#[test]
fn malformed_overrides_are_refused() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen_chloride();
    let engine = MdEngine::new();
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), None).unwrap();
    let n = basis.n_functions();
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected InvalidInput, got {other:?}"),
    };
    let build = |core: &Matrix<f64>, settings: ScfSettings| {
        Molecular::from_determinant(
            &ctx,
            &mol,
            &basis,
            &engine,
            settings,
            Determinant::from(&scf).with_core_hamiltonian(core),
            None,
        )
        .map(|_| ())
    };
    let small = Matrix::zeros(n - 1, n - 1);
    assert_eq!(
        field(build(&small, settings()).unwrap_err()),
        "tddft.reference.core_hamiltonian"
    );
    let mut asymmetric = Matrix::zeros(n, n);
    asymmetric.set(0, 1, 1.0);
    assert_eq!(
        field(build(&asymmetric, settings()).unwrap_err()),
        "tddft.reference.core_hamiltonian"
    );
    let mut nonfinite = Matrix::zeros(n, n);
    nonfinite.set(2, 2, f64::NAN);
    assert_eq!(
        field(build(&nonfinite, settings()).unwrap_err()),
        "tddft.reference.core_hamiltonian"
    );
    let mut in_field = settings();
    in_field.electric_field = [0.0, 0.0, 1e-3];
    assert_eq!(
        field(build(&Matrix::zeros(n, n), in_field).unwrap_err()),
        "tddft.reference.core_hamiltonian"
    );
}
