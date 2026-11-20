use super::*;
use crate::x2c::{run_rohf, work_plan_rohf};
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
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let got = crate::x2c::run_rohf_with_nuclei(
                &ctx,
                &mol,
                &basis,
                tight(direct),
                convention,
                &nuclei,
            )
            .unwrap();
            verify(&ctx, &basis, &got);
            assert_eq!(got.hamiltonian.nuclear_model, nuclei);
            energies.push(got.energy_total());
        }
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
        convergence: 1e-10,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}

// Independent four-index energy and effective-Fock reconstruction. The oracle
// does not call the SCF Fock, density, effective_fock or energy helpers.
fn verify(ctx: &Ctx, basis: &BasisSet, state: &Rohf<'_>) {
    let n = basis.n_functions();
    let occ = state.occupation();
    let c = state.coefficients();
    let s = &state.hamiltonian.overlap;
    let h = &state.hamiltonian.hcore;
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let pa = state.density_alpha();
    let pb = state.density_beta();
    let mut energy = 0.0;
    let mut focks = [h.clone(), h.clone()];
    for (spin, (p, count)) in [(pa, occ.alpha), (pb, occ.beta)].into_iter().enumerate() {
        let mut trace = 0.0;
        for i in 0..n {
            for j in 0..n {
                trace += p.get(i, j) * s.get(j, i);
                let density = (0..count).map(|k| c.get(i, k) * c.get(j, k)).sum::<f64>();
                assert!((density - p.get(i, j)).abs() < 1e-8);
                let mut g = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        g += (pa.get(k, l) + pb.get(k, l)) * eri[((i * n + j) * n + k) * n + l]
                            - p.get(k, l) * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                focks[spin].set(i, j, h.get(i, j) + g);
                energy += p.get(i, j) * (h.get(i, j) + 0.5 * g);
            }
        }
        assert!((trace - count as f64).abs() < 1e-10);
    }
    assert!((energy - state.energy_electronic()).abs() < 1e-9);
    assert!((energy + state.energy_nuclear() - state.energy_total()).abs() < 1e-9);
    let metric = c.transpose().matmul(s).unwrap().matmul(c).unwrap();
    let mo = [
        c.transpose().matmul(&focks[0]).unwrap().matmul(c).unwrap(),
        c.transpose().matmul(&focks[1]).unwrap().matmul(c).unwrap(),
    ];
    for i in 0..n {
        for j in 0..n {
            assert!((metric.get(i, j) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
            let space = |k| {
                if k < occ.beta {
                    0
                } else if k < occ.alpha {
                    1
                } else {
                    2
                }
            };
            let a = mo[0].get(i, j);
            let b = mo[1].get(i, j);
            let effective = match (space(i), space(j)) {
                (0, 1) | (1, 0) => b,
                (1, 2) | (2, 1) => a,
                (0, 0) if state.convention == Convention::Davidson => b,
                (2, 2) if state.convention == Convention::Davidson => a,
                _ => 0.5 * (a + b),
            };
            assert!(
                (effective
                    - if i == j {
                        state.effective_orbital_energies()[i]
                    } else {
                        0.0
                    })
                .abs()
                    < 1e-8
            );
        }
    }
    assert_eq!(state.budget().terms[0].basis, ConfidenceBasis::Heuristic);
    assert!(state.residual() < tight(false).convergence);
}

#[test]
fn radicals_share_orbitals_and_reconstruct_both_conventions_in_dense_and_direct_modes() {
    for (mol, basis) in [system(&[("Li", [0.0; 3])], 0, 2), radical()] {
        let ctx = Ctx::new();
        let reference = run_rohf(&ctx, &mol, &basis, tight(false), Convention::Roothaan).unwrap();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            for direct in [false, true] {
                let state = run_rohf(&ctx, &mol, &basis, tight(direct), convention).unwrap();
                verify(&ctx, &basis, &state);
                assert!((state.energy_total() - reference.energy_total()).abs() < 1e-9);
                assert!((state.s_squared() - 0.75).abs() < 1e-12);
            }
        }
        let unrestricted = crate::x2c::run_uhf(&ctx, &mol, &basis, tight(false)).unwrap();
        assert!(unrestricted.energy_total() <= reference.energy_total() + 1e-9);
    }
}

#[test]
fn one_electron_and_fully_polarized_triplet_limits_hold() {
    for (mol, basis) in [
        system(&[("H", [0.0; 3])], 0, 2),
        system(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])], 0, 3),
    ] {
        let ctx = Ctx::new();
        let state = run_rohf(&ctx, &mol, &basis, tight(true), Convention::Roothaan).unwrap();
        verify(&ctx, &basis, &state);
        assert_eq!(state.occupation().beta, 0);
        let unrestricted = crate::x2c::run_uhf(&ctx, &mol, &basis, tight(true)).unwrap();
        assert!((state.energy_total() - unrestricted.energy_total()).abs() < 1e-10);
        if basis.n_functions() == 1 {
            assert!(
                (state.energy_total()
                    - state.hamiltonian.hcore.get(0, 0) / state.hamiltonian.overlap.get(0, 0))
                .abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn closed_shell_reduces_to_x2c_rhf_and_not_the_ordinary_hamiltonian() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])], 0, 1);
    let state = run_rohf(&ctx, &mol, &basis, tight(false), Convention::Roothaan).unwrap();
    let restricted = crate::x2c::run_rhf(&ctx, &mol, &basis, tight(false)).unwrap();
    assert!((state.energy_total() - restricted.energy_total()).abs() < 1e-11);
    let nr =
        crate::rohf::run(&ctx, &mol, &basis, &MdEngine, crate::ScfSettings::default()).unwrap();
    assert!((state.energy_total() - nr.energy_total).abs() > 1e-7);
}

#[test]
fn resources_invalid_occupation_nonconvergence_and_cancel_are_typed_and_release_memory() {
    let (mol, basis) = radical();
    let ctx = Ctx::new();
    let plan = work_plan_rohf(&ctx, &mol, &basis, tight(false)).unwrap();
    let limit = Ctx::new().with_memory_limit(plan.memory_bytes);
    let state = run_rohf(&limit, &mol, &basis, tight(false), Convention::Roothaan).unwrap();
    assert!(limit.memory().used() >= RESULT_BYTES);
    drop(state);
    assert_eq!(limit.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    assert_eq!(
        run_rohf(&low, &mol, &basis, tight(false), Convention::Roothaan)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    assert_eq!(
        run_rohf(
            &ctx,
            &mol,
            &basis,
            Settings {
                max_iterations: 1,
                ..tight(false)
            },
            Convention::Roothaan
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    let (empty, empty_basis) = system(&[("H", [0.0; 3])], 1, 1);
    assert!(work_plan_rohf(&ctx, &empty, &empty_basis, tight(false)).is_err());
    assert!(
        run_rohf(
            &ctx,
            &empty,
            &empty_basis,
            tight(false),
            Convention::Roothaan
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run_rohf(&ctx, &mol, &basis, tight(false), Convention::Roothaan)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn shared_orbitals_densities_and_effective_spectrum_are_bitwise_thread_deterministic() {
    for direct in [false, true] {
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let (mol, basis) = radical();
                    let got =
                        run_rohf(&ctx, &mol, &basis, tight(direct), Convention::Roothaan).unwrap();
                    [got.energy_total(), got.residual()]
                        .into_iter()
                        .chain(
                            got.coefficients()
                                .as_slice()
                                .iter()
                                .chain(got.density_alpha().as_slice())
                                .chain(got.density_beta().as_slice())
                                .chain(got.effective_orbital_energies())
                                .copied(),
                        )
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        let reference = evaluate(1);
        assert_eq!(reference, evaluate(2));
        assert_eq!(reference, evaluate(8));
    }
}
