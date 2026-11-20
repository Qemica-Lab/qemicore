//! NEVPT2 and CASPT2 on an excited state, and on each state of a
//! state-averaged CASSCF.
//!
//! - **An independent evaluation.** `mrpt_support` builds every operator as
//!   a matrix over the full determinant space and solves the first-order
//!   equations by elimination; here its reference is the eigenvector of the
//!   projected CAS Hamiltonian nearest the library's state energy, found by
//!   inverse iteration from a generic vector, and its Fock matrix and Dyall
//!   Hamiltonian are built from that state's density. Partially contracted
//!   and uncontracted NEVPT2 and CASPT2 must agree with it on excited states
//!   of a singlet and of a triplet sector, by the factored evaluation and by
//!   the determinant frame.
//! - **Consistency.** `mrpt::run_states` on a state-averaged CASSCF is
//!   `run_root` on each state of it, each baseline's CASSCF line is the
//!   state's own energy, and a one-state average is the state-specific
//!   baseline of the same orbitals. `mrpt::run` refuses an average and
//!   `run_states` a state-specific CASSCF.
//!
//! Every active space is at most four electrons in four orbitals.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::{dense_theory_near, orbital_hamiltonian};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Root, Sector};
use qemicore_corr::casscf::{self, Settings, StateAverage};
use qemicore_corr::mrpt::{self, Reference, caspt2, nevpt2};

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual:.12} against {expected:.12} (difference {:.2e})",
        actual - expected
    );
}

/// Every NEVPT2 variant by `evaluation`.
fn nevpt2_settings(evaluation: nevpt2::Evaluation) -> nevpt2::Settings {
    nevpt2::Settings {
        partially_contracted: true,
        uncontracted: true,
        evaluation,
        ..nevpt2::Settings::default()
    }
}

fn caspt2_settings(evaluation: caspt2::Evaluation) -> caspt2::Settings {
    caspt2::Settings {
        evaluation,
        ..caspt2::Settings::default()
    }
}

/// Both theories on state `index` of `count`, by both evaluations, against
/// the dense evaluation of the same state.
fn compare(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    index: usize,
    count: usize,
) -> f64 {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let root = Root::OfSpin { index, count };
    let factored = nevpt2::run_root(
        ctx,
        &reference,
        root,
        &nevpt2_settings(nevpt2::Evaluation::Factored),
    )
    .expect("factored nevpt2");
    let dense = dense_theory_near(h, space, sector, 0, 1e-7, Some(factored.reference_energy));
    println!(
        "{name} state {index}/{count}: E_ref {:.10} (dense {:.10})  PC {:.10}  UC {:.10}  \
         dense PC {:.10} UC {:.10} CASPT2 {:.10}",
        factored.reference_energy,
        dense.reference,
        factored
            .partially_contracted
            .as_ref()
            .expect("pc")
            .correction,
        factored.uncontracted.as_ref().expect("uc").correction,
        dense.nevpt2_contracted,
        dense.nevpt2_uncontracted,
        dense.caspt2,
    );
    close(
        factored.reference_energy,
        dense.reference,
        1e-9,
        &format!("{name} {index}: reference"),
    );
    let frame = nevpt2::run_root(
        ctx,
        &reference,
        root,
        &nevpt2_settings(nevpt2::Evaluation::Frame),
    )
    .expect("frame nevpt2");
    for (label, result) in [("factored", &factored), ("frame", &frame)] {
        close(
            result.partially_contracted.as_ref().expect("pc").correction,
            dense.nevpt2_contracted,
            1e-9,
            &format!("{name} {index} {label} PC"),
        );
        close(
            result.uncontracted.as_ref().expect("uc").correction,
            dense.nevpt2_uncontracted,
            1e-9,
            &format!("{name} {index} {label} UC"),
        );
    }
    close(
        factored.strongly_contracted.correction,
        frame.strongly_contracted.correction,
        1e-10,
        &format!("{name} {index} SC factored against frame"),
    );
    for evaluation in [caspt2::Evaluation::Factored, caspt2::Evaluation::Frame] {
        let report = caspt2::run_report_root(ctx, &reference, root, &caspt2_settings(evaluation))
            .expect("caspt2");
        close(
            report.result.correction,
            dense.caspt2,
            1e-9,
            &format!("{name} {index} CASPT2 {evaluation:?}"),
        );
        assert_eq!(
            report.result.retained, dense.rank,
            "{name} {index}: first-order space dimension"
        );
    }
    factored.reference_energy
}

/// The states, ascending and distinct: each index is its own state.
fn ascending(energies: &[f64]) {
    assert!(
        energies.windows(2).all(|w| w[1] > w[0] + 1e-6),
        "{energies:?}"
    );
}

#[test]
fn excited_states_agree_with_the_independent_dense_evaluation() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let singlet = Sector { alpha: 1, beta: 1 };
    let energies: Vec<f64> = (0..3)
        .map(|index| {
            compare(
                &ctx,
                "LiH CAS(2,3)",
                &h,
                &window(1, 3, singlet),
                singlet,
                index,
                3,
            )
        })
        .collect();
    ascending(&energies);

    // Two alpha electrons in three orbitals: three triplets, every state of
    // the sector of the sector's own spin.
    let triplet = Sector { alpha: 2, beta: 0 };
    let energies: Vec<f64> = (0..3)
        .map(|index| {
            compare(
                &ctx,
                "LiH triplet CAS(2,3)",
                &h,
                &window(1, 3, triplet),
                triplet,
                index,
                3,
            )
        })
        .collect();
    ascending(&energies);
}

fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        max_iterations: 200,
        ..Settings::default()
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one average, its baselines, the one-state limit and the refusals, in order"
)]
fn each_state_of_an_average_is_corrected_on_its_own() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 2, 3).expect("window");
    let sector = Sector { alpha: 1, beta: 1 };
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    let settings = mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            partially_contracted: true,
            ..nevpt2::Settings::default()
        }),
        caspt2: Some(caspt2::Settings::default()),
    };
    let average = StateAverage::new(&[2.0, 1.0]).expect("weights");
    let averaged = casscf::run_state_averaged(&ctx, &reference, &space, sector, &average, tight())
        .expect("sa-casscf");
    let states = averaged.state_average.as_ref().expect("states");
    let baselines = mrpt::run_states(&ctx, &averaged, &settings).expect("run_states");
    assert_eq!(baselines.len(), 2);
    let methods: Vec<&str> = baselines[0]
        .entries
        .iter()
        .map(|e| e.method.as_str())
        .collect();
    assert_eq!(methods, ["CASSCF", "SC-NEVPT2", "PC-NEVPT2", "CASPT2"]);
    for (index, (baseline, state)) in baselines.iter().zip(states).enumerate() {
        assert_eq!(
            baseline.entries[0].energy_total.to_bits(),
            state.energy_total.to_bits()
        );
        let root = Root::OfSpin { index, count: 2 };
        let own = Reference::from_casscf(&averaged);
        let n = nevpt2::run_root(&ctx, &own, root, settings.nevpt2.as_ref().expect("n"))
            .expect("nevpt2");
        let c = caspt2::run_report_root(&ctx, &own, root, &caspt2::Settings::default())
            .expect("caspt2")
            .result;
        assert_eq!(
            baseline.entries[1].correction.to_bits(),
            n.strongly_contracted.correction.to_bits()
        );
        assert_eq!(
            baseline.entries[3].correction.to_bits(),
            c.correction.to_bits()
        );
        close(
            baseline.entries[1].energy_total,
            n.strongly_contracted.total + averaged.energy_nuclear,
            1e-12,
            "SC total",
        );
        for entry in &baseline.entries[1..] {
            assert!(
                entry.correction < 0.0,
                "{}: {}",
                entry.method,
                entry.correction
            );
        }
    }
    // The excited state is corrected more than its CASSCF gap closes or
    // opens by roundoff: a real, different correction.
    assert!((baselines[0].entries[1].correction - baselines[1].entries[1].correction).abs() > 1e-5);

    // One state: the state-specific baseline of the same orbitals.
    let one = casscf::run_state_averaged(
        &ctx,
        &reference,
        &space,
        sector,
        &StateAverage::equal(1).expect("one"),
        tight(),
    )
    .expect("one state");
    let averaged_one = mrpt::run_states(&ctx, &one, &settings).expect("one state baseline");
    let mut specific = one.clone();
    specific.state_average = None;
    specific.relaxed = None;
    let lowest = mrpt::run(&ctx, &specific, &settings).expect("run");
    for (a, b) in averaged_one[0].entries.iter().zip(&lowest.entries) {
        assert_eq!(a.method, b.method);
        close(a.energy_total, b.energy_total, 1e-10, &a.method);
    }

    // Each entry point refuses the other's input.
    assert_eq!(
        mrpt::run(&ctx, &averaged, &settings).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        mrpt::run_states(&ctx, &specific, &settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    // An index past its count is refused by the solver.
    let h = active::hamiltonian(&ctx, &mol.core, &mol.eri, &averaged.coefficients, &space)
        .expect("active");
    assert_eq!(
        casci::solve(&ctx, &h, sector, Root::OfSpin { index: 2, count: 2 })
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}
