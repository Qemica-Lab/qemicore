//! Native SCF final orbitals, density, energies and spin must name one state.
use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_ints::Repulsion;
use qemicore_mol::Occupation;
use qemicore_scf::{
    driver::density_from_coefficients,
    finite_basis::{self as fb, Hamiltonian, Settings},
    soscf::SecondOrderMode,
    stability::StabilityMode,
};
use qemicore_tensor::dense::Matrix;

fn settings() -> Settings {
    let mut s = Settings {
        convergence: 1e-10,
        level_shift: Energy::hartree(5.),
        ..Default::default()
    };
    s.second_order.mode = SecondOrderMode::Off;
    s.stability.mode = StabilityMode::Off;
    s
}
fn frame(order: [usize; 3]) -> Matrix<f64> {
    let mut c = Matrix::zeros(3, 3);
    for (j, i) in order.into_iter().enumerate() {
        c.set(i, j, 1.);
    }
    c
}
fn core() -> Matrix<f64> {
    let mut h = Matrix::zeros(3, 3);
    for (i, e) in [-2., -1., 1.].into_iter().enumerate() {
        h.set(i, i, e);
    }
    h
}
fn coherent(c: &Matrix<f64>, p: &Matrix<f64>, occupied: usize, scale: f64) {
    let from_frame = density_from_coefficients(c, occupied, c.rows(), scale);
    assert!(from_frame.axpy(-1., p).unwrap().max_abs() < 1e-12);
}

#[test]
fn rhf_keeps_the_shift_stabilized_excited_density_and_its_orbital_labels() {
    let s = Matrix::identity(3);
    let h = core();
    let eri = Repulsion::Dense(vec![0.; 81]);
    let ham = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.25),
    };
    let result = fb::run_rhf(&Ctx::new(), ham, 1, settings(), Some(&frame([2, 0, 1]))).unwrap();
    assert_eq!(result.orbital_energies, [1., -2., -1.]);
    assert!((result.energy_total - 2.25).abs() < 1e-12);
    assert!((result.density.get(2, 2) - 2.).abs() < 1e-12);
    coherent(&result.coefficients, &result.density, 1, 2.);
    assert!(result.stability.is_none());
}

#[test]
fn uhf_spin_diagnostic_uses_the_two_actual_occupied_subspaces() {
    let s = Matrix::identity(3);
    let h = core();
    let eri = Repulsion::Dense(vec![0.; 81]);
    let ham = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.),
    };
    let a = frame([2, 0, 1]);
    let b = frame([1, 0, 2]);
    let result = fb::run_uhf(
        &Ctx::new(),
        ham,
        Occupation { alpha: 1, beta: 1 },
        settings(),
        Some([&a, &b]),
    )
    .unwrap();
    assert_eq!(result.alpha.orbital_energies, [1., -2., -1.]);
    assert_eq!(result.beta.orbital_energies, [-1., -2., 1.]);
    assert!(result.energy_total.abs() < 1e-12);
    assert!((result.s_squared - 1.).abs() < 1e-12);
    assert!(result.s_squared_exact.abs() < 1e-12);
    assert_eq!(result.alpha.homo(), Some(1.));
    assert_eq!(result.alpha.lumo(), Some(-2.));
    coherent(&result.alpha.coefficients, &result.alpha.density, 1, 1.);
    coherent(&result.beta.coefficients, &result.beta.density, 1, 1.);
}

#[test]
fn empty_spin_channel_stays_empty_beside_an_excited_alpha_state() {
    let s = Matrix::identity(3);
    let h = core();
    let eri = Repulsion::Dense(vec![0.; 81]);
    let ham = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.),
    };
    let a = frame([2, 0, 1]);
    let result = fb::run_uhf(
        &Ctx::new(),
        ham,
        Occupation { alpha: 1, beta: 0 },
        settings(),
        Some([&a, &s]),
    )
    .unwrap();
    assert!((result.energy_total - 1.).abs() < 1e-12);
    assert!((result.s_squared - 0.75).abs() < 1e-12);
    coherent(&result.alpha.coefficients, &result.alpha.density, 1, 1.);
    coherent(&result.beta.coefficients, &result.beta.density, 0, 1.);
    assert!(result.beta.homo().is_none());
    assert_eq!(result.beta.orbital_energies, [-2., -1., 1.]);
}

#[test]
fn stability_checks_the_preserved_excited_state_not_the_aufbau_labels() {
    let s = Matrix::identity(3);
    let h = core();
    let eri = Repulsion::Dense(vec![0.; 81]);
    let ham = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.),
    };
    let mut controls = settings();
    controls.stability.mode = StabilityMode::Check;
    controls.stability.classes = qemicore_scf::stability::Classes::real_only();
    let c = frame([2, 0, 1]);
    let rhf = fb::run_rhf(&Ctx::new(), ham, 1, controls, Some(&c)).unwrap();
    let report = rhf.stability.unwrap();
    assert!(report.converged && report.internal < -1.);
    coherent(&rhf.coefficients, &rhf.density, 1, 2.);
    let uhf = fb::run_uhf(
        &Ctx::new(),
        ham,
        Occupation { alpha: 1, beta: 0 },
        controls,
        Some([&c, &s]),
    )
    .unwrap();
    let report = uhf.stability.unwrap();
    assert!(report.converged && report.internal < -1.);
    coherent(&uhf.alpha.coefficients, &uhf.alpha.density, 1, 1.);
}
