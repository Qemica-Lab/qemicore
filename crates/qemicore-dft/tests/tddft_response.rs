//! Sum rules that tie the excitation spectrum to the static response code.
//!
//! Over the complete singlet spectrum of the full problem,
//! `α_kl = Σ_n 2 μ_nk μ_nl / ω_n` is the static polarizability, which the
//! coupled-perturbed solvers (`qemicore_scf::cpks`, `qemicore_scf::cphf`)
//! compute by an entirely different route — a GMRES solve of the response
//! equations with no eigenproblem in it. Agreement checks `A + B`, the
//! transition dipoles, their `√2` and the normalisation in one number.
//! The Thomas–Reiche–Kuhn sum is checked against its finite-basis closed form
//! built from the independent matrices.

mod tddft_support;

use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::{Settings, Spin, casida, properties, tda};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{cphf, cpks};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;
use tddft_support::{Case, independent};

fn functionals() -> Vec<(&'static str, Option<Box<dyn Functional>>)> {
    vec![
        ("HF", None),
        ("PBE", Some(Box::new(Pbe))),
        ("B3LYP", Some(Box::new(B3lyp))),
    ]
}

fn positions(case: &Case) -> Vec<Matrix<f64>> {
    Axis::ALL
        .into_iter()
        .map(|axis| {
            MdEngine::new()
                .one_electron(
                    &case.ctx,
                    &case.mol,
                    &case.basis,
                    OneElectronOperator::Dipole(axis),
                    Derivative::Value,
                )
                .expect("position integrals")
        })
        .collect()
}

/// The static polarizability by the existing coupled-perturbed solver, with
/// the Fock matrix assembled here from the integrals and the functional.
fn coupled_perturbed(case: &Case) -> Vec<Vec<f64>> {
    let ctx = &case.ctx;
    let scf = &case.scf;
    let occupied = scf.n_occupied;
    let prepared = qemicore_scf::driver::prepare(
        ctx,
        &case.mol,
        &case.basis,
        &MdEngine::new(),
        case.settings,
        occupied,
    )
    .expect("integrals");
    let n = scf.coefficients.rows();
    let mut orbitals = Matrix::zeros(n, occupied);
    for mu in 0..n {
        for i in 0..occupied {
            orbitals.set(mu, i, scf.coefficients.get(mu, i));
        }
    }
    let half = orbitals.matmul(&orbitals.transpose()).expect("density");
    let total = half.axpy(1.0, &half).expect("density");
    let (j, k) = prepared
        .eri
        .linearized(ctx, &[&total])
        .expect("interaction")
        .build_jk(ctx, &total)
        .expect("J and K");
    let mut fock = prepared
        .h_core
        .axpy(1.0, &j)
        .expect("fock")
        .axpy(-0.5 * case.exchange(), &k)
        .expect("fock");
    if let Some(xc) = &case.xc {
        let potential = FockContribution::evaluate(xc, ctx, &Density::Restricted(&total))
            .expect("xc")
            .fock
            .expect("potential");
        fock = fock.axpy(1.0, potential.alpha()).expect("fock");
    }
    let dipoles = positions(case);
    let response = match &case.xc {
        Some(xc) => cpks::solve_rks(
            ctx,
            &fock,
            &scf.coefficients,
            occupied,
            &prepared.eri,
            &dipoles,
            xc,
        ),
        None => cphf::solve(
            ctx,
            &fock,
            &scf.coefficients,
            occupied,
            &prepared.eri,
            &dipoles,
            1.0,
        ),
    }
    .expect("coupled-perturbed solve");
    response.tensor
}

fn all_singlets(dimension: usize) -> Settings {
    Settings {
        roots: dimension,
        spin: Spin::Singlet,
        tolerance: 1e-10,
        guard_roots: 0,
        ..Settings::default()
    }
}

#[test]
fn the_sum_over_states_polarizability_is_the_coupled_perturbed_one() {
    // Every functional class on water; the local one again on LiH, whose
    // diffuse valence density is the harder case for a kernel.
    let cases: Vec<(
        &str,
        qemicore_mol::Molecule,
        &str,
        Option<Box<dyn Functional>>,
    )> = vec![
        ("H2O", tddft_support::water(), "HF", None),
        ("H2O", tddft_support::water(), "PBE", Some(Box::new(Pbe))),
        (
            "H2O",
            tddft_support::water(),
            "B3LYP",
            Some(Box::new(B3lyp)),
        ),
        ("LiH", tddft_support::lih(), "SVWN", Some(Box::new(Svwn))),
    ];
    let basis = "STO-3G";
    {
        for (label, mol, name, functional) in cases {
            let case = Case::new(mol, basis, functional, GridSettings::coarse());
            let analytic = coupled_perturbed(&case);
            let spectrum = case.with_reference(|ctx, reference| {
                casida::run(ctx, reference, all_singlets(reference.dimension())).expect("spectrum")
            });
            assert!(spectrum.exhaustive);
            assert_eq!(spectrum.states.len(), spectrum.occupied * spectrum.virtuals);
            let alpha = properties::sum_over_states_polarizability(&spectrum.states);
            let mut worst = 0.0_f64;
            for k in 0..3 {
                for l in 0..3 {
                    worst = worst.max((alpha[k][l] - analytic[k][l]).abs());
                }
            }
            let isotropic = (alpha[0][0] + alpha[1][1] + alpha[2][2]) / 3.0;
            let by_strengths: f64 = spectrum
                .states
                .iter()
                .map(|s| s.oscillator_strength / (s.energy * s.energy))
                .sum();
            println!(
                "{label} {basis} {name:>6}: isotropic polarizability {isotropic:.8} a.u. (sum over \
                 {} states), largest tensor difference from coupled-perturbed {worst:.2e}",
                spectrum.states.len()
            );
            assert!(worst < 1e-6, "{label} {name}: {worst:e}");
            // The isotropic value is also Σ f_n / ω_n².
            assert!((isotropic - by_strengths).abs() < 1e-10);
        }
    }
}

/// `Σ_n f_n` over the complete spectrum equals `(4/3) Σ_k d_kᵀ M d_k`, with
/// `M = A − B` for the full problem and `M = A` in the Tamm–Dancoff
/// approximation — here with `M` from the independent matrices and `d` from
/// the SCF's own orbitals. It is not the electron count in a finite basis;
/// the numbers are printed beside it.
#[test]
fn the_oscillator_strengths_sum_to_the_finite_basis_closed_form() {
    for (name, functional) in functionals() {
        let pure = name == "PBE";
        let case = Case::new(
            tddft_support::water(),
            "STO-3G",
            functional,
            GridSettings::coarse(),
        );
        let reference = independent(&case, Spin::Singlet, 4e-4);
        let (o, v) = (reference.occupied, reference.virtuals);
        let dimension = o * v;
        let c = &case.scf.coefficients;
        let blocks: Vec<Vec<f64>> = positions(&case)
            .iter()
            .map(|r| {
                let mo = c
                    .transpose()
                    .matmul(r)
                    .expect("left")
                    .matmul(c)
                    .expect("right");
                (0..dimension).map(|p| mo.get(o + p % v, p / v)).collect()
            })
            .collect();
        let closed_form = |m: &Matrix<f64>| -> f64 {
            let mut total = 0.0;
            for d in &blocks {
                for p in 0..dimension {
                    for q in 0..dimension {
                        total += d[p] * m.get(p, q) * d[q];
                    }
                }
            }
            4.0 / 3.0 * total
        };
        let (full, tamm_dancoff) = case.with_reference(|ctx, r| {
            (
                casida::run(ctx, r, all_singlets(dimension)).expect("full"),
                tda::run(ctx, r, all_singlets(dimension)).expect("tda"),
            )
        });
        for (result, matrix) in [
            (&full, reference.minus()),
            (&tamm_dancoff, reference.a.clone()),
        ] {
            let rule = result.sum_rule.expect("sum rule");
            let expected = closed_form(&matrix);
            println!(
                "H2O STO-3G {name:>6} {:>5}: sum of f over all {dimension} states {:.8}, closed \
                 form {expected:.8}, electrons {}",
                result.method.name(),
                rule.recovered,
                rule.electrons
            );
            assert!((rule.recovered - rule.total).abs() < 1e-9);
            assert!(
                (rule.total - expected).abs() < 1e-8,
                "{} vs {expected}",
                rule.total
            );
            assert_eq!(rule.electrons, 10);
        }
        if pure {
            // A − B is the diagonal of orbital-energy differences: the sum is
            // the independent-particle one.
            let energies = &case.scf.orbital_energies;
            let mut bare = 0.0;
            for d in &blocks {
                for (p, value) in d.iter().enumerate() {
                    bare += (energies[o + p % v] - energies[p / v]) * value * value;
                }
            }
            let rule = full.sum_rule.expect("sum rule");
            assert!((rule.total - 4.0 / 3.0 * bare).abs() < 1e-9);
        }
    }
}
