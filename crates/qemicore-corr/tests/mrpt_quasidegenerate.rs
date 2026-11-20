//! Quasi-degenerate NEVPT2 with strongly and with partially contracted
//! first-order functions.
//!
//! - **The strongly contracted route keeps its bits.** Diagonal, effective
//!   Hamiltonian and energies of `run_quasidegenerate` are the bits recorded
//!   from the library at 4613bf2, before the partially contracted coupling
//!   existed, and `run_quasidegenerate_contracted` with
//!   `Contraction::Strong` returns the same.
//! - **The partially contracted route against an independent evaluation.**
//!   `mrpt_support::dense_quasidegenerate` builds each state's Dyall
//!   Hamiltonian and first-order function over the full determinant space
//!   and couples the states with the full Hamiltonian matrix, sharing
//!   nothing with the library. That is the reference these tests have: no
//!   number of another program is compared here.
//! - **What the single-state theory fixes, and invariants.** The diagonal is
//!   PC-NEVPT2 on each state; it lies at or under the strongly contracted
//!   one; a state of another symmetry is not coupled; the eigenvalues
//!   bracket the diagonal.
//!
//! Every active space is two electrons in at most three orbitals.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::{dense_quasidegenerate, orbital_hamiltonian};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{Root, Sector};
use qemicore_corr::casscf::{self, StateAverage};
use qemicore_corr::mrpt::nevpt2::{self, Contraction, Evaluation, QuasiDegenerate};
use qemicore_corr::mrpt::{self, Reference};

const PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn lih(ctx: &Ctx, distance: f64) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, distance])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

/// The 1s core and the named active orbitals of LiH, two electrons.
fn space(active: &[usize]) -> ActiveSpace {
    ActiveSpace {
        core: vec![0],
        active: active.to_vec(),
        electrons: 2,
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual:.12} against {expected:.12} (difference {:.2e})",
        actual - expected
    );
}

/// One recorded strongly contracted calculation: LiH at `distance` bohr
/// with Hartree–Fock orbitals, the active orbitals, and the bits of the
/// diagonal, the energies and the effective Hamiltonian.
struct Recorded {
    distance: f64,
    active: &'static [usize],
    diagonal: &'static [u64],
    energies: &'static [u64],
    effective: &'static [u64],
}

/// Recorded from the library at 4613bf2.
const RECORDED: [Recorded; 4] = [
    Recorded {
        distance: 3.015,
        active: &[1, 2, 5],
        diagonal: &[
            0xc021_c0f7_410d_90b1,
            0xc021_7ce3_ad68_700a,
            0xc020_8aa4_5f53_d365,
        ],
        energies: &[
            0xc021_c0f8_81f5_3747,
            0xc021_7ce4_2069_f58d,
            0xc020_8aa2_ab6a_a74b,
        ],
        effective: &[
            0xc021_c0f7_410d_90b1,
            0x3f37_81a0_55b7_e20f,
            0xbf62_aab3_2bc7_fdb6,
            0x3f37_81a0_55b7_e20f,
            0xc021_7ce3_ad68_700a,
            0x3f57_ba63_d27a_a4d3,
            0xbf62_aab3_2bc7_fdb6,
            0x3f57_ba63_d27a_a4d3,
            0xc020_8aa4_5f53_d365,
        ],
    },
    Recorded {
        distance: 5.0,
        active: &[1, 2, 5],
        diagonal: &[
            0xc020_d43f_8557_146d,
            0xc020_ac7a_096d_7fed,
            0xc01f_fd16_4952_7719,
        ],
        energies: &[
            0xc020_d43f_cb44_8c27,
            0xc020_ac7a_03ef_d851,
            0xc01f_fd15_c872_d6d8,
        ],
        effective: &[
            0xc020_d43f_8557_146d,
            0xbf22_962f_4c09_dd96,
            0xbf4c_96e8_1853_c86c,
            0xbf22_962f_4c09_dd96,
            0xc020_ac7a_096d_7fed,
            0xbf27_c8bc_d150_a30e,
            0xbf4c_96e8_1853_c86c,
            0xbf27_c8bc_d150_a30e,
            0xc01f_fd16_4952_7719,
        ],
    },
    Recorded {
        distance: 3.015,
        active: &[1, 2, 3],
        diagonal: &[
            0xc021_bc4f_1708_015d,
            0xc021_756a_8c11_d5e5,
            0xc021_598a_7d66_4207,
        ],
        energies: &[
            0xc021_bc60_6150_e3e0,
            0xc021_7559_41c8_f363,
            0xc021_598a_7d66_4207,
        ],
        effective: &[
            0xc021_bc4f_1708_015d,
            0xbf71_8380_6d2e_a639,
            0x0000_0000_0000_0000,
            0xbf71_8380_6d2e_a639,
            0xc021_756a_8c11_d5e5,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xc021_598a_7d66_4207,
        ],
    },
    Recorded {
        distance: 7.0,
        active: &[1, 2],
        diagonal: &[0xc020_67d2_cb04_4416, 0xc020_30ef_e500_1c9c],
        energies: &[0xc020_67f0_0a85_d7a8, 0xc020_30d2_a57e_890a],
        effective: &[
            0xc020_67d2_cb04_4416,
            0x3f74_0dd6_9d10_4590,
            0x3f74_0dd6_9d10_4590,
            0xc020_30ef_e500_1c9c,
        ],
    },
];

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The eigenvalues of a symmetric matrix bracket its diagonal.
fn brackets(name: &str, found: &QuasiDegenerate) {
    let count = found.energies.len();
    let lowest = found.diagonal.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = found
        .diagonal
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(found.energies[0] <= lowest + 1e-12, "{name}: lowest");
    assert!(
        found.energies[count - 1] >= highest - 1e-12,
        "{name}: highest"
    );
    for i in 0..count {
        assert_eq!(
            found.effective.get(i, i).to_bits(),
            found.diagonal[i].to_bits()
        );
        for j in 0..i {
            assert_eq!(
                found.effective.get(i, j).to_bits(),
                found.effective.get(j, i).to_bits()
            );
        }
    }
}

#[test]
fn the_strongly_contracted_route_keeps_the_bits_it_had() {
    let ctx = Ctx::new();
    for recorded in &RECORDED {
        let mol = lih(&ctx, recorded.distance);
        let h = hamiltonian(&ctx, &mol);
        let space = space(recorded.active);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector: PAIR,
        };
        let count = recorded.diagonal.len();
        let name = format!("LiH R={} {:?}", recorded.distance, recorded.active);
        let settings = nevpt2::Settings::default();
        let old = nevpt2::run_quasidegenerate(&ctx, &reference, count, &settings).expect("qd");
        // The contraction decides, not the setting of the single-state run.
        let asked = nevpt2::Settings {
            partially_contracted: true,
            ..settings
        };
        let new = nevpt2::run_quasidegenerate_contracted(
            &ctx,
            &reference,
            count,
            Contraction::Strong,
            &asked,
        )
        .expect("qd, strong");
        for found in [&old, &new] {
            assert_eq!(bits(&found.diagonal), recorded.diagonal, "{name}: diagonal");
            assert_eq!(bits(&found.energies), recorded.energies, "{name}: energies");
            assert_eq!(
                bits(found.effective.as_slice()),
                recorded.effective,
                "{name}: effective Hamiltonian"
            );
        }
    }
}

#[test]
fn the_partially_contracted_route_agrees_with_the_independent_dense_evaluation() {
    let ctx = Ctx::new();
    for recorded in &RECORDED {
        let mol = lih(&ctx, recorded.distance);
        let h = hamiltonian(&ctx, &mol);
        let space = space(recorded.active);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector: PAIR,
        };
        let count = recorded.diagonal.len();
        let name = format!("LiH R={} {:?}", recorded.distance, recorded.active);
        let settings = nevpt2::Settings::default();
        let found = nevpt2::run_quasidegenerate_contracted(
            &ctx,
            &reference,
            count,
            Contraction::Partial,
            &settings,
        )
        .expect("qd, partial");
        let strong = nevpt2::run_quasidegenerate(&ctx, &reference, count, &settings).expect("qd");
        brackets(&name, &found);
        brackets(&name, &strong);

        // The diagonal is PC-NEVPT2 on each state, and at or under SC.
        let mut cas = Vec::new();
        for index in 0..count {
            let own = nevpt2::run_root(
                &ctx,
                &reference,
                Root::OfSpin { index, count },
                &nevpt2::Settings {
                    partially_contracted: true,
                    evaluation: Evaluation::Frame,
                    ..settings
                },
            )
            .expect("state-specific");
            let partial = own.partially_contracted.as_ref().expect("pc");
            assert_eq!(
                found.diagonal[index].to_bits(),
                partial.total.to_bits(),
                "{name}: state {index} is PC-NEVPT2"
            );
            assert_eq!(
                strong.diagonal[index].to_bits(),
                own.strongly_contracted.total.to_bits(),
                "{name}: state {index} is SC-NEVPT2"
            );
            assert!(found.diagonal[index] <= strong.diagonal[index] + 1e-12);
            cas.push(own.reference_energy);
        }

        let dense = dense_quasidegenerate(&h, &space, PAIR, &cas, 1e-7);
        println!(
            "{name}: PC diagonal {:?} energies {:?}; SC energies {:?}; dense {:?}",
            found.diagonal, found.energies, strong.energies, dense.energies
        );
        for i in 0..count {
            close(
                found.diagonal[i],
                dense.raw[i * count + i],
                1e-9,
                &format!("{name}: diagonal {i}"),
            );
            for j in 0..i {
                let mean = 0.5 * (dense.raw[i * count + j] + dense.raw[j * count + i]);
                close(
                    found.effective.get(i, j).abs(),
                    mean.abs(),
                    1e-9,
                    &format!("{name}: coupling {i}{j}"),
                );
            }
            close(
                found.energies[i],
                dense.energies[i],
                1e-9,
                &format!("{name}: energy {i}"),
            );
        }
        // A real, different coupling than the strongly contracted one,
        // wherever there is one at all.
        for i in 0..count {
            for j in 0..i {
                let (partial, sc) = (found.effective.get(i, j), strong.effective.get(i, j));
                if sc == 0.0 {
                    assert!(partial.abs() < 1e-12, "{name}: {i}{j} stays uncoupled");
                } else {
                    assert!((partial - sc).abs() > 1e-9, "{name}: coupling {i}{j}");
                }
            }
        }
    }
}

#[test]
fn a_state_of_another_symmetry_is_not_coupled_and_refusals_are_typed() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let h = hamiltonian(&ctx, &mol);
    // Sigma, sigma* and one pi orbital: the third singlet is sigma-pi.
    let space = space(&[1, 2, 3]);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: PAIR,
    };
    let settings = nevpt2::Settings::default();
    let found = nevpt2::run_quasidegenerate_contracted(
        &ctx,
        &reference,
        3,
        Contraction::Partial,
        &settings,
    )
    .expect("qd, partial");
    for other in 0..2 {
        assert!(found.effective.get(2, other).abs() < 1e-12);
    }
    assert!(found.effective.get(1, 0).abs() > 1e-4);
    assert!(
        found
            .energies
            .iter()
            .any(|energy| (energy - found.diagonal[2]).abs() < 1e-12)
    );
    for contraction in [Contraction::Strong, Contraction::Partial] {
        assert_eq!(
            nevpt2::run_quasidegenerate_contracted(&ctx, &reference, 1, contraction, &settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            nevpt2::run_quasidegenerate_contracted(
                &ctx,
                &reference,
                3,
                contraction,
                &nevpt2::Settings {
                    overlap_threshold: 2.0,
                    ..settings
                }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(Contraction::default(), Contraction::Strong);
}

#[test]
fn the_states_of_a_state_averaged_casscf_are_coupled_with_the_nuclear_repulsion() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    let averaged = casscf::run_state_averaged(
        &ctx,
        &reference,
        &space,
        PAIR,
        &StateAverage::equal(2).expect("two states"),
        casscf::Settings {
            energy_tolerance: 1e-11,
            gradient_tolerance: 1e-8,
            max_iterations: 200,
            ..casscf::Settings::default()
        },
    )
    .expect("sa-casscf");
    let settings = mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            partially_contracted: true,
            ..nevpt2::Settings::default()
        }),
        caspt2: None,
    };
    let baselines = mrpt::run_states(&ctx, &averaged, &settings).expect("per state");
    let old = mrpt::run_quasidegenerate(&ctx, &averaged, &settings).expect("qd");
    let strong =
        mrpt::run_quasidegenerate_contracted(&ctx, &averaged, &settings, Contraction::Strong)
            .expect("qd, strong");
    assert_eq!(bits(&old.energies), bits(&strong.energies));
    assert_eq!(
        bits(old.effective.as_slice()),
        bits(strong.effective.as_slice())
    );
    let partial =
        mrpt::run_quasidegenerate_contracted(&ctx, &averaged, &settings, Contraction::Partial)
            .expect("qd, partial");
    println!(
        "SA-CASSCF(2,2) LiH: QD-SC-NEVPT2 {:?} QD-PC-NEVPT2 {:?} (diagonal {:?})",
        strong.energies, partial.energies, partial.diagonal
    );
    for (k, baseline) in baselines.iter().enumerate() {
        // CASSCF, SC-NEVPT2, PC-NEVPT2: each state's own totals, by the
        // factored evaluation there and the frame here.
        close(
            strong.diagonal[k],
            baseline.entries[1].energy_total,
            1e-10,
            "SC",
        );
        close(
            partial.diagonal[k],
            baseline.entries[2].energy_total,
            1e-9,
            "PC",
        );
    }
    brackets("SA-CASSCF", &partial);
    assert!((partial.effective.get(1, 0) - strong.effective.get(1, 0)).abs() > 1e-9);

    let mut specific = averaged.clone();
    specific.state_average = None;
    specific.relaxed = None;
    assert_eq!(
        mrpt::run_quasidegenerate_contracted(&ctx, &specific, &settings, Contraction::Partial)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let without = mrpt::Settings {
        nevpt2: None,
        caspt2: None,
    };
    assert_eq!(
        mrpt::run_quasidegenerate_contracted(&ctx, &averaged, &without, Contraction::Partial)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}
