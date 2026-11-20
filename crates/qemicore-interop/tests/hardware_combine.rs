//! `hardware_combine`: the minimal-basis H₂ Hamiltonian measured group by
//! group through exported programs, with documents in the
//! `qemicore.hardware-result` format an adapter writes — counts sampled from
//! the prepared state, every bit misread with known asymmetric rates from a
//! seeded stream, keys in Qiskit's `c0_rightmost` order, calibration by
//! physical qubit, groups split over two jobs on two layouts.
//!
//! The reference is the energy of the prepared state on the statevector.
//! Tolerances are four reported standard errors (a false alarm about 6e-5
//! per comparison); every stream is seeded.
#![allow(
    clippy::float_cmp,
    reason = "rates and ages are carried, not computed, and compared to the bit"
)]

use std::collections::BTreeMap;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::measure;
use qemicore_interop::hardware::{
    self, Backend, Calibration, CircuitResult, ClbitOrder, HardwareResult, ProgramFormat,
    QubitCalibration,
};
use qemicore_interop::hardware_combine::{self, Mitigation, Options, Programs, RateSource, Role};
use qemicore_ops::{PauliSum, fock, jordan_wigner};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;

const SIGMAS: f64 = 4.0;
const SHOTS: usize = 20_000;

/// The minimal-basis H₂ integrals of the estimators' tests
/// (`crates/qemicore-estim/tests/support/mod.rs`, Szabo and Ostlund's
/// R = 1.4 bohr values); used as a realistic Hamiltonian only.
fn h2() -> PauliSum {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 0, -1.2528);
    one_body.set(1, 1, -0.4756);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    let mut two_body = vec![0.0; 16];
    two_body[at(0, 0, 0, 0)] = 0.6746;
    two_body[at(1, 1, 1, 1)] = 0.6975;
    two_body[at(0, 0, 1, 1)] = 0.6636;
    two_body[at(1, 1, 0, 0)] = 0.6636;
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        two_body[at(p, q, r, s)] = 0.1813;
    }
    jordan_wigner::hamiltonian(&one_body, &two_body).unwrap()
}

/// `cos(θ/2)|q0 q1⟩ + sin(θ/2)|q2 q3⟩` with θ from the exact ground state:
/// the H₂ ground state up to a global sign.
fn preparation(ctx: &Ctx, hamiltonian: &PauliSum) -> (Circuit, Statevector, f64) {
    let (ground, vector) = fock::ground_state_in_sector(ctx, hamiltonian, 2, 0).unwrap();
    let theta = 2.0 * vector[0b1100].atan2(vector[0b0011]);
    let mut circuit = Circuit::new(4, 0).unwrap();
    circuit.gate(Gate::X, &[0]).unwrap();
    circuit.gate(Gate::X, &[1]).unwrap();
    circuit.gate(Gate::Ry(theta), &[2]).unwrap();
    circuit.gate(Gate::Cx, &[2, 3]).unwrap();
    circuit.gate(Gate::Cx, &[2, 0]).unwrap();
    circuit.gate(Gate::Cx, &[2, 1]).unwrap();
    let state = statevector::run(ctx, &circuit, &statevector::Options::default())
        .unwrap()
        .state;
    let energy = state.expectation_sum(ctx, hamiltonian).unwrap().re;
    assert!((energy - ground).abs() < 1e-10, "{energy} vs {ground}");
    (circuit, state, energy)
}

/// Readout rates `(P(1|0), P(0|1))` by physical qubit.
fn device_rates(physical: usize) -> (f64, f64) {
    let e0 = 0.01 + 0.004 * (physical % 5) as f64;
    let e1 = 0.03 + 0.007 * (physical % 4) as f64;
    (e0, e1)
}

fn read(rng: &mut SplitMix64, x: usize, layout: &[usize]) -> usize {
    let mut y = x;
    for (q, &physical) in layout.iter().enumerate() {
        let (e0, e1) = device_rates(physical);
        let rate = if (x >> q) & 1 == 0 { e0 } else { e1 };
        if rng.next_f64() < rate {
            y ^= 1 << q;
        }
    }
    y
}

fn counts(outcomes: &[usize], qubits: usize) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for &b in outcomes {
        let key: String = (0..qubits)
            .rev()
            .map(|i| if (b >> i) & 1 == 1 { '1' } else { '0' })
            .collect();
        *out.entry(key).or_insert(0) += 1;
    }
    out
}

/// One job: the given programs on `layout`, counts as the adapter writes
/// them, the device's calibration taken an hour before completion; written
/// and read back through the reader.
fn job(
    ctx: &Ctx,
    programs: &Programs,
    which: &[usize],
    state: &Statevector,
    layout: &[usize],
    seed: u64,
) -> HardwareResult {
    let mut rng = SplitMix64::new(seed);
    let circuits = which
        .iter()
        .map(|&p| {
            let program = &programs.programs[p];
            let ideal = match program.role {
                Role::Group(g) => measure::sample_after(
                    ctx,
                    state,
                    &programs.plan.grouping.groups[g].circuit,
                    SHOTS,
                    seed.wrapping_mul(31).wrapping_add(p as u64),
                )
                .unwrap(),
                Role::Calibration(x) => vec![x; SHOTS],
            };
            let outcomes: Vec<usize> = ideal.iter().map(|&x| read(&mut rng, x, layout)).collect();
            CircuitResult {
                program: ProgramFormat::Openqasm3,
                circuit_hash: program.submission.hash.clone(),
                qubits: 4,
                clbits: 4,
                shots: SHOTS as u64,
                counts: counts(&outcomes, 4),
                expectation_values: Vec::new(),
                layout: Some(layout.to_vec()),
                metadata: BTreeMap::new(),
            }
        })
        .collect();
    let calibration = Calibration {
        taken: Some("2026-10-18T08:14:41Z".into()),
        qubits: layout
            .iter()
            .map(|&physical| {
                let (e0, e1) = device_rates(physical);
                QubitCalibration {
                    qubit: physical,
                    t1_s: None,
                    t2_s: None,
                    frequency_hz: None,
                    readout_error: Some(f64::midpoint(e0, e1)),
                    prob_meas1_prep0: Some(e0),
                    prob_meas0_prep1: Some(e1),
                    readout_duration_s: None,
                    extra: BTreeMap::new(),
                }
            })
            .collect(),
        gates: Vec::new(),
        extra: BTreeMap::new(),
    };
    let document = HardwareResult {
        backend: Backend {
            vendor: "synthetic".into(),
            device: "seeded_readout_flips".into(),
            simulator: true,
            software: BTreeMap::new(),
        },
        job_id: Some(format!("job-{seed}")),
        submitted: Some("2026-10-18T09:12:03Z".into()),
        completed: Some("2026-10-18T09:14:41Z".into()),
        clbit_order: ClbitOrder::C0Rightmost,
        circuits,
        calibration: Some(calibration),
    };
    hardware::run(ctx, &hardware::export(&document).unwrap()).unwrap()
}

const LAYOUT_A: [usize; 4] = [5, 6, 7, 8];
const LAYOUT_B: [usize; 4] = [0, 1, 2, 3];

/// The group programs split over two jobs, each job also running the
/// calibration programs on its own layout.
fn documents(ctx: &Ctx, programs: &Programs, state: &Statevector) -> Vec<HardwareResult> {
    let groups: Vec<usize> = (0..programs.programs.len())
        .filter(|&p| matches!(programs.programs[p].role, Role::Group(_)))
        .collect();
    let calibration: Vec<usize> = (0..programs.programs.len())
        .filter(|&p| matches!(programs.programs[p].role, Role::Calibration(_)))
        .collect();
    let half = groups.len() / 2;
    let a: Vec<usize> = groups[..half].iter().chain(&calibration).copied().collect();
    let b: Vec<usize> = groups[half..].iter().chain(&calibration).copied().collect();
    vec![
        job(ctx, programs, &a, state, &LAYOUT_A, 41),
        job(ctx, programs, &b, state, &LAYOUT_B, 43),
    ]
}

fn name<T: std::fmt::Debug>(result: qemicore_common::Result<T>) -> String {
    match result {
        Err(QError::InvalidInput { field, .. }) => field,
        Err(QError::Unsupported { what, .. }) => what.split(':').next().unwrap().to_owned(),
        other => panic!("{other:?}"),
    }
}

fn options(mitigation: Mitigation) -> Options {
    Options {
        mitigation,
        ..Options::default()
    }
}

/// Raw counts give a biased energy; every mitigation recovers the prepared
/// state's energy within four standard errors, and reports its error terms.
#[test]
fn h2_energy_from_two_jobs_with_and_without_mitigation() {
    let ctx = Ctx::new();
    let hamiltonian = h2();
    let (prep, state, energy) = preparation(&ctx, &hamiltonian);
    for mitigation in [
        Mitigation::None,
        Mitigation::Tensored(RateSource::Reported),
        Mitigation::Tensored(RateSource::Programs),
        Mitigation::Full,
    ] {
        let options = options(mitigation);
        let programs = hardware_combine::programs(&ctx, &prep, &hamiltonian, &options).unwrap();
        assert!(programs.plan.groups() >= 2);
        let docs = documents(&ctx, &programs, &state);
        let report = hardware_combine::run(&ctx, &programs, &docs, &options).unwrap();
        let name = mitigation.name();
        assert_eq!(report.groups.len(), programs.plan.groups());
        assert!(report.groups.iter().any(|g| g.answered_by.0 == 0));
        assert!(report.groups.iter().any(|g| g.answered_by.0 == 1));
        let names: Vec<&str> = report.error_terms.iter().map(|t| t.name).collect();
        if mitigation == Mitigation::None {
            assert!(
                (report.value - energy).abs() > 5.0 * report.standard_error,
                "the flips should bias the raw energy: {} ± {} vs {energy}",
                report.value,
                report.standard_error
            );
            assert_eq!(names, ["shot_noise", "readout_bias"]);
            continue;
        }
        assert!(
            (report.value - energy).abs() < SIGMAS * report.standard_error,
            "{name}: {} ± {} vs {energy}",
            report.value,
            report.standard_error
        );
        assert!(
            report.statistical_error > report.raw.standard_error,
            "{name}"
        );
        assert_eq!(
            names,
            [
                "shot_noise",
                "mitigation_amplification",
                "calibration_sampling",
                "calibration_staleness"
            ]
        );
        // One calibration per job and layout.
        assert_eq!(report.calibrations.len(), 2, "{name}");
        if mitigation == Mitigation::Tensored(RateSource::Reported) {
            assert_eq!(report.calibration_error, None);
            assert_eq!(report.calibrations[0].age_s, Some(3600.0));
            assert!(!report.calibrations[0].assumed_symmetric);
            let (e0, _) = device_rates(LAYOUT_A[0]);
            assert_eq!(report.calibrations[0].rates[0].p1_given_0, e0);
        } else {
            let error = report.calibration_error.unwrap();
            assert!(
                error > 0.0 && error < report.statistical_error,
                "{name}: {error}"
            );
        }
    }
}

/// A stale or undated calibration under an age limit, a circuit without a
/// layout, a group answered twice or never, a circuit of another program,
/// missing calibration programs and an ill-conditioned readout are each
/// refused by name.
#[test]
fn every_refusal_is_named() {
    let ctx = Ctx::new();
    let hamiltonian = h2();
    let (prep, state, _) = preparation(&ctx, &hamiltonian);
    let reported = options(Mitigation::Tensored(RateSource::Reported));
    let programs = hardware_combine::programs(&ctx, &prep, &hamiltonian, &reported).unwrap();
    let docs = documents(&ctx, &programs, &state);
    let run = |docs: &[HardwareResult], options: &Options| {
        hardware_combine::run(&ctx, &programs, docs, options)
    };
    assert_eq!(name(run(&[], &reported)), "hardware_combine:no_documents");

    // An hour-old calibration against a half-hour limit; undated against any.
    let strict = Options {
        max_calibration_age_s: Some(1800.0),
        ..reported
    };
    assert_eq!(
        name(run(&docs, &strict)),
        "hardware_combine:stale_calibration"
    );
    let mut undated = docs.clone();
    undated[0].completed = None;
    undated[0].submitted = None;
    assert_eq!(
        name(run(&undated, &strict)),
        "hardware_combine:undated_calibration"
    );
    assert!(run(&undated, &reported).is_ok());

    let mut no_layout = docs.clone();
    no_layout[1].circuits[0].layout = None;
    assert_eq!(
        name(run(&no_layout, &reported)),
        "hardware_combine:calibration_without_layout"
    );
    let mut no_calibration = docs.clone();
    no_calibration[0].calibration = None;
    assert_eq!(
        name(run(&no_calibration, &reported)),
        "hardware_combine:missing_readout_calibration"
    );

    let mut twice = docs.clone();
    let repeated = twice[0].circuits[0].clone();
    twice[1].circuits.push(repeated);
    assert_eq!(
        name(run(&twice, &reported)),
        "hardware_combine:duplicate_coverage"
    );

    let mut missing = docs.clone();
    missing[1].circuits.remove(0);
    assert_eq!(
        name(run(&missing, &reported)),
        "hardware_combine:missing_group"
    );

    let mut foreign = docs.clone();
    foreign[0].circuits[0].circuit_hash =
        hardware::program_hash(ProgramFormat::Openqasm3, "OPENQASM 3.0;\n")
            .unwrap()
            .to_hex();
    assert_eq!(
        name(run(&foreign, &reported)),
        "hardware_combine:circuit_hash_mismatch"
    );

    // Calibration programs asked for and not run.
    let counted = options(Mitigation::Tensored(RateSource::Programs));
    let with_calibration = hardware_combine::programs(&ctx, &prep, &hamiltonian, &counted).unwrap();
    assert_eq!(
        name(hardware_combine::run(
            &ctx,
            &with_calibration,
            &docs,
            &counted
        )),
        "hardware_combine:missing_calibration"
    );

    // A readout no better than a coin on every bit: the inverse is refused.
    let mut noisy = docs.clone();
    for doc in &mut noisy {
        for q in &mut doc.calibration.as_mut().unwrap().qubits {
            q.prob_meas1_prep0 = Some(0.4);
            q.prob_meas0_prep1 = Some(0.4);
        }
    }
    assert_eq!(name(run(&noisy, &reported)), "ill_conditioned");

    // A full matrix past its width, and a preparation on another register.
    assert_eq!(
        name(hardware_combine::calibration_programs(
            9,
            Mitigation::Full,
            hardware_combine::Export::Openqasm3
        )),
        "hardware_combine:too_many_bits_for_full"
    );
    assert_eq!(
        name(hardware_combine::programs(
            &ctx,
            &Circuit::new(3, 0).unwrap(),
            &hamiltonian,
            &reported
        )),
        "hardware_combine:bad_preparation"
    );
}

/// The programs are a function of the preparation, the Hamiltonian and the
/// options: built twice, the texts and hashes are the same.
#[test]
fn the_programs_are_reproducible() {
    let ctx = Ctx::new();
    let hamiltonian = h2();
    let (prep, _, _) = preparation(&ctx, &hamiltonian);
    let options = options(Mitigation::Full);
    let a = hardware_combine::programs(&ctx, &prep, &hamiltonian, &options).unwrap();
    let b = hardware_combine::programs(&ctx, &prep, &hamiltonian, &options).unwrap();
    assert_eq!(a.programs, b.programs);
    assert_eq!(a.programs.len(), a.plan.groups() + 16);
    // Every program reads every qubit into its own classical bit.
    let first = &a.programs[0].text;
    for q in 0..4 {
        assert!(
            first.contains(&format!("c[{q}] = measure q[{q}];")),
            "{first}"
        );
    }
}

/// One program read alone (the single-document import): the reported rates
/// follow the program's classical bits through the measurement map, counted
/// ones come from the calibration programs in the same job, and a full
/// matrix refuses a program that does not read qubit j into c[j].
#[test]
fn one_program_gets_its_readout_model() {
    let ctx = Ctx::new();
    let hamiltonian = h2();
    let (prep, state, _) = preparation(&ctx, &hamiltonian);
    let identity: Vec<Option<usize>> = (0..4).map(Some).collect();
    let swapped = [Some(1), Some(0), None, Some(3)];
    for mitigation in [
        Mitigation::None,
        Mitigation::Tensored(RateSource::Reported),
        Mitigation::Tensored(RateSource::Programs),
        Mitigation::Full,
    ] {
        let options = options(mitigation);
        let programs = hardware_combine::programs(&ctx, &prep, &hamiltonian, &options).unwrap();
        let docs = documents(&ctx, &programs, &state);
        let model = hardware_combine::readout_model(&docs[0], 0, &identity, &options).unwrap();
        if mitigation == Mitigation::None {
            assert!(model.is_none());
            continue;
        }
        let (_, report) = model.unwrap();
        assert_eq!(report.layout.as_deref(), Some(&LAYOUT_A[..]));
        if mitigation == Mitigation::Full {
            assert_eq!(
                name(hardware_combine::readout_model(
                    &docs[0], 0, &swapped, &options
                )),
                "hardware_combine:full_needs_identity_measurement"
            );
        } else {
            let (_, permuted) = hardware_combine::readout_model(&docs[0], 0, &swapped, &options)
                .unwrap()
                .unwrap();
            assert_eq!(permuted.rates[0], report.rates[1]);
            assert_eq!(permuted.rates[1], report.rates[0]);
            assert_eq!(permuted.rates[2].p1_given_0, 0.0);
            assert_eq!(permuted.rates[3], report.rates[3]);
        }
    }
}
