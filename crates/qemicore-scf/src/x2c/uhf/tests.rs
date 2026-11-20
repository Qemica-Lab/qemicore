use super::*;
use crate::x2c::run_uhf;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Point};

fn system(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        charge,
        mult,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
#[test]
fn gaussian_multioccupied_radical_reconstructs_spin_energy_and_fock() {
    let (mol, basis) = radical();
    let nuclei = crate::x2c::NuclearModel::Gaussian(
        crate::x2c::GaussianNuclei::from_rms_radii(&[
            qemicore_common::units::Length::bohr(0.05),
            qemicore_common::units::Length::bohr(0.2),
        ])
        .unwrap(),
    );
    let ctx = Ctx::new();
    let mut energies = Vec::new();
    for direct in [false, true] {
        let got =
            crate::x2c::run_uhf_with_nuclei(&ctx, &mol, &basis, tight(direct), &nuclei).unwrap();
        verify(&ctx, &basis, &got);
        assert_eq!(got.hamiltonian.nuclear_model, nuclei);
        energies.push(got.energy_total());
    }
    for energy in &energies {
        assert!((energy - energies[0]).abs() < 1e-8);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn radical() -> (Molecule, BasisSet) {
    system(&[("C", [0.0; 3]), ("H", [0.0, 0.0, 2.1])], 0, 2)
}
fn tight(direct: bool) -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}

#[test]
fn single_electron_is_the_generalized_one_electron_eigenvalue() {
    let (mol, basis) = system(&[("H", [0.0; 3])], 0, 2);
    for direct in [false, true] {
        let ctx = Ctx::new();
        let got = run_uhf(&ctx, &mol, &basis, tight(direct)).unwrap();
        let s = got.hamiltonian.overlap.get(0, 0);
        let e = got.hamiltonian.hcore.get(0, 0) / s;
        assert!((got.energy_total() - e).abs() < 1e-12);
        assert!((got.alpha().orbital_energies[0] - e).abs() < 1e-12);
        assert!((got.alpha().density.get(0, 0) - 1.0 / s).abs() < 1e-12);
        assert_eq!(got.beta().n_occupied, 0);
        assert_eq!(got.beta().density.max_abs().to_bits(), 0.0_f64.to_bits());
        assert!((got.s_squared() - 0.75).abs() < 1e-12);
        assert_eq!(got.s_squared_exact().to_bits(), 0.75_f64.to_bits());
        assert!(got.spin_contamination().abs() < 1e-12);
        assert_eq!(got.homo(), got.alpha().homo());
        assert_eq!(got.lumo(), got.beta().lumo());
    }
}

// Independent four-index contraction, metric and spin-overlap checks. No SCF
// Fock, energy, spin_squared or trace helpers are used in the oracle.
fn verify(ctx: &Ctx, basis: &BasisSet, got: &Uhf<'_>) {
    let n = basis.n_functions();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let a = got.alpha();
    let b = got.beta();
    let h = &got.hamiltonian.hcore;
    let s = &got.hamiltonian.overlap;
    let mut energy = 0.0;
    for channel in [a, b] {
        let mut f = h.clone();
        for i in 0..n {
            for j in 0..n {
                let mut g = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        g += (a.density.get(k, l) + b.density.get(k, l))
                            * eri[((i * n + j) * n + k) * n + l]
                            - channel.density.get(k, l) * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                f.set(i, j, h.get(i, j) + g);
                energy += channel.density.get(i, j) * (h.get(i, j) + 0.5 * g);
            }
        }
        let fc = f.matmul(&channel.coefficients).unwrap();
        let sc = s.matmul(&channel.coefficients).unwrap();
        let metric = channel.coefficients.transpose().matmul(&sc).unwrap();
        let mut count = 0.0;
        for i in 0..n {
            for j in 0..n {
                count += channel.density.get(i, j) * s.get(j, i);
                assert!((fc.get(i, j) - sc.get(i, j) * channel.orbital_energies[j]).abs() < 1e-8);
                assert!((metric.get(i, j) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
            }
        }
        assert!((count - channel.n_occupied as f64).abs() < 1e-10);
    }
    assert!((energy - got.energy_electronic()).abs() < 1e-9);
    assert!((energy + got.energy_nuclear() - got.energy_total()).abs() < 1e-9);
    let mut overlap = 0.0;
    for i in 0..a.n_occupied {
        for j in 0..b.n_occupied {
            let mut ab = 0.0;
            for k in 0..n {
                for l in 0..n {
                    ab += a.coefficients.get(k, i) * s.get(k, l) * b.coefficients.get(l, j);
                }
            }
            overlap += ab * ab;
        }
    }
    assert!(
        (got.s_squared() - got.s_squared_exact() - b.n_occupied as f64 + overlap).abs() < 1e-10
    );
    assert!(got.residual() < tight(false).convergence);
    assert_eq!(got.budget().terms.len(), 1);
    assert_eq!(got.budget().terms[0].basis, ConfidenceBasis::Heuristic);
}

#[test]
fn multioccupied_radicals_reconstruct_both_spin_focks_and_energy() {
    for (mol, basis) in [system(&[("Li", [0.0; 3])], 0, 2), radical()] {
        let ctx = Ctx::new();
        let dense = run_uhf(&ctx, &mol, &basis, tight(false)).unwrap();
        let direct = run_uhf(&ctx, &mol, &basis, tight(true)).unwrap();
        verify(&ctx, &basis, &dense);
        verify(&ctx, &basis, &direct);
        assert!((dense.energy_total() - direct.energy_total()).abs() < 1e-10);
        assert!((dense.s_squared() - direct.s_squared()).abs() < 1e-9);
        assert_eq!(dense.alpha().n_occupied, dense.beta().n_occupied + 1);
    }
}

#[test]
fn closed_shell_reduces_to_x2c_rhf_not_nonrelativistic_uhf() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])], 0, 1);
    let got = run_uhf(&ctx, &mol, &basis, tight(false)).unwrap();
    let rhf = crate::x2c::run_rhf(&ctx, &mol, &basis, tight(false)).unwrap();
    let nr = crate::uhf::run(&ctx, &mol, &basis, &MdEngine, crate::ScfSettings::default()).unwrap();
    assert!((got.energy_total() - rhf.energy_total()).abs() < 1e-11);
    assert!((got.energy_total() - nr.energy_total).abs() > 1e-7);
    assert!(got.spin_contamination().abs() < 1e-10);
    assert!(
        got.alpha()
            .density
            .axpy(1.0, &got.beta().density)
            .unwrap()
            .axpy(-1.0, rhf.density())
            .unwrap()
            .max_abs()
            < 1e-10
    );
}

#[test]
fn fully_polarized_triplet_supports_an_empty_beta_channel() {
    let (mol, basis) = system(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])], 0, 3);
    for direct in [false, true] {
        let ctx = Ctx::new();
        let got = run_uhf(&ctx, &mol, &basis, tight(direct)).unwrap();
        assert_eq!((got.alpha().n_occupied, got.beta().n_occupied), (2, 0));
        assert!((got.s_squared() - 2.0).abs() < 1e-12);
        assert!(got.spin_contamination().abs() < 1e-12);
        verify(&ctx, &basis, &got);
    }
}

#[test]
fn planning_and_execution_share_occupation_domain_and_memory_cleanup() {
    let (mol, basis) = radical();
    let ctx = Ctx::new();
    let planned = work_plan_uhf(&ctx, &mol, &basis, tight(false)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let limit = Ctx::new().with_memory_limit(planned.memory_bytes);
    let state = run_uhf(&limit, &mol, &basis, tight(false)).unwrap();
    assert!(limit.memory().used() >= RESULT_BYTES);
    drop(state);
    assert_eq!(limit.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    assert_eq!(
        run_uhf(&low, &mol, &basis, tight(false))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    for (m, b) in [
        system(&[("H", [0.0; 3])], 1, 1),
        system(&[("H", [0.0; 3])], -2, 2),
    ] {
        assert!(work_plan_uhf(&ctx, &m, &b, tight(false)).is_err());
        assert!(run_uhf(&ctx, &m, &b, tight(false)).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nonconvergence_invalid_settings_and_pre_cancel_release_memory() {
    let ctx = Ctx::new();
    let (mol, basis) = radical();
    assert_eq!(
        run_uhf(
            &ctx,
            &mol,
            &basis,
            Settings {
                max_iterations: 1,
                ..tight(false)
            }
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        run_uhf(
            &ctx,
            &mol,
            &basis,
            Settings {
                convergence: f64::NAN,
                ..tight(false)
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        run_uhf(&ctx, &mol, &basis, tight(false))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_state_is_bitwise_identical_at_one_two_and_eight_threads() {
    for direct in [false, true] {
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let (mol, basis) = radical();
                    let got = run_uhf(&ctx, &mol, &basis, tight(direct)).unwrap();
                    [got.energy_total(), got.residual(), got.s_squared()]
                        .into_iter()
                        .chain([got.alpha(), got.beta()].into_iter().flat_map(|s| {
                            s.density
                                .as_slice()
                                .iter()
                                .chain(s.coefficients.as_slice())
                                .chain(&s.orbital_energies)
                                .copied()
                        }))
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        let reference = evaluate(1);
        assert_eq!(reference, evaluate(2));
        assert_eq!(reference, evaluate(8));
    }
}
