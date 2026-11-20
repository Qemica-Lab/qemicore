//! The reference-lattice restart protocol.
//!
//! The closure here mimics a fixed-basis engine: its energy carries a term
//! `½ κ Σ_i ln²(|a_i| / |ref_i|)` that depends on the reference lattice the
//! request names and vanishes, with its first derivative, when the lattice is
//! the reference. Its stress is the exact strain derivative of that energy at
//! a fixed reference — and so not the derivative of the reference-free energy
//! anywhere except at the reference. Relaxed at one fixed reference, the cell
//! stops at a point that can be written down and is wrong; relaxed in
//! macro-cycles, it reaches the minimum of the reference-free energy.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use std::cell::RefCell;

use cell_support::{MetricModel, lattice_of};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{Crystal, Settings, StepKind, Stop, run};

const LENGTHS: [f64; 3] = [7.6, 8.4, 9.9];
const STIFFNESS: [f64; 3] = [0.8, 0.5, 1.1];
const START: [f64; 3] = [0.05, -0.04, 0.03];
const REFERENCE_STIFFNESS: f64 = 0.3;

fn model() -> MetricModel {
    MetricModel {
        lengths: LENGTHS,
        stiffness: STIFFNESS,
        cosines: [0.0; 3],
        angle_stiffness: 0.7,
        internal: None,
        reference_stiffness: REFERENCE_STIFFNESS,
    }
}

fn start() -> Crystal {
    Crystal {
        lattice: lattice_of([0, 1, 2].map(|i| LENGTHS[i] * START[i].exp()), [0.0; 3]),
        fractional: vec![[0.0; 3]],
        species: vec![0],
    }
}

fn tight() -> Settings {
    Settings {
        max_force: 1e-10,
        max_stress: 1e-13,
        energy_change: 1e-14,
        max_displacement: 1e-6,
        ..Settings::default()
    }
}

#[test]
fn one_fixed_reference_converges_to_a_cell_that_is_wrong_by_a_known_amount() {
    let model = model();
    let settings = Settings {
        max_macro_cycles: 1,
        ..tight()
    };
    let relaxed = run(&Ctx::new(), &start(), &settings, model.closure()).unwrap();
    // The inner relaxation converged; the protocol did not, and says so.
    assert!(!relaxed.converged);
    assert_eq!(relaxed.stop, Stop::MacroCycleLimit);
    assert!(relaxed.max_stress <= settings.max_stress);
    assert_eq!(relaxed.macro_cycles, 1);
    // Not a failed search, so not the search's error: it names the mismatch.
    match relaxed.no_convergence(&settings) {
        Some(QError::Numeric { message, .. }) => {
            assert!(message.contains("after 1 macro-cycles"), "{message}");
        }
        other => panic!("expected the reference mismatch to be named, got {other:?}"),
    }
    // With the reference at the start, ½ k x² + ½ κ (x − x⁰)² is minimised at
    // x = κ x⁰ / (k + κ), not at zero.
    let mut worst = 0.0_f64;
    for i in 0..3 {
        let expected = REFERENCE_STIFFNESS * START[i] / (STIFFNESS[i] + REFERENCE_STIFFNESS);
        let found = (relaxed.parameters.lengths[i] / LENGTHS[i]).ln();
        assert!(
            (found - expected).abs() < 1e-9,
            "axis {i}: {found} against {expected}"
        );
        worst = worst.max(found.abs());
    }
    assert!(
        worst > 1e-2,
        "the fixed-reference cell must be visibly wrong"
    );
    // The mismatch it reports is the strain between that cell and the start.
    let mismatch = relaxed.reference_mismatch.unwrap();
    let expected = (relaxed.parameters.lengths[0] / (LENGTHS[0] * START[0].exp()) - 1.0).abs();
    assert!((mismatch - expected).abs() < 1e-12 && mismatch > 1e-2);
    assert_eq!(relaxed.reference, start().lattice);
}

#[test]
fn macro_cycles_converge_to_the_minimum_of_the_reference_free_energy() {
    let model = model();
    let settings = Settings {
        reference_tolerance: 1e-9,
        max_macro_cycles: 40,
        max_cycles: 400,
        ..tight()
    };
    // The requests seen by the closure: the reference is the lattice on the
    // first call of each macro-cycle and does not change within one.
    let seen: RefCell<Vec<(usize, bool)>> = RefCell::new(Vec::new());
    let relaxed = run(&Ctx::new(), &start(), &settings, |ctx, request| {
        let mut log = seen.borrow_mut();
        let first = log
            .last()
            .is_none_or(|(cycle, _)| *cycle != request.macro_cycle);
        assert_eq!(first, request.reference == request.lattice);
        if let Some((cycle, _)) = log.last() {
            assert!(request.macro_cycle == *cycle || request.macro_cycle == cycle + 1);
        }
        log.push((request.macro_cycle, first));
        drop(log);
        model.closure()(ctx, request)
    })
    .unwrap();
    assert!(relaxed.converged && relaxed.stop == Stop::Converged);
    for i in 0..3 {
        assert!(
            (relaxed.parameters.lengths[i] - LENGTHS[i]).abs() < 1e-7,
            "length {i}: {}",
            relaxed.parameters.lengths[i]
        );
    }
    assert!(relaxed.energy.abs() < 1e-15);
    // Each macro-cycle shrinks the error by κ/(k + κ), at worst 0.375 here,
    // so 1e-9 from 5e-2 takes about twenty of them.
    assert!(
        (10..=30).contains(&relaxed.macro_cycles),
        "{}",
        relaxed.macro_cycles
    );
    assert_eq!(seen.borrow().last().unwrap().0 + 1, relaxed.macro_cycles);
    assert_eq!(seen.borrow().len(), relaxed.evaluations);
    assert!(relaxed.reference_mismatch.unwrap() <= 1e-9);
    // The last change of reference moved almost nothing, and that is the
    // inconsistency left in the answer.
    let jump = relaxed.reference_jump.unwrap();
    assert!(jump.energy.abs() < 1e-12 && jump.max_stress < 1e-9 && jump.max_force == 0.0);
    let rereferenced = relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Rereference)
        .count();
    assert_eq!(rereferenced + 1, relaxed.macro_cycles);
    // A change of reference lowers this model's energy: the penalty goes.
    assert!(
        relaxed
            .history
            .iter()
            .filter(|s| s.kind == StepKind::Rereference)
            .all(|s| s.enthalpy_change <= 0.0)
    );
    assert!(
        relaxed
            .history
            .windows(2)
            .all(|w| w[1].macro_cycle >= w[0].macro_cycle)
    );
    eprintln!(
        "macro-cycles: {} with {} evaluations",
        relaxed.macro_cycles, relaxed.evaluations
    );
}

#[test]
fn the_default_tolerance_stops_within_the_default_budget() {
    let model = model();
    let settings = Settings::default();
    let relaxed = run(&Ctx::new(), &start(), &settings, model.closure()).unwrap();
    assert!(relaxed.converged);
    assert!(relaxed.macro_cycles > 1 && relaxed.macro_cycles <= settings.max_macro_cycles);
    assert!(relaxed.reference_mismatch.unwrap() <= settings.reference_tolerance);
    // The default stress threshold on this soft model (a bulk modulus near
    // 12 GPa) is a strain of max_stress · Ω / k, a few 1e-3; the fixed
    // reference alone left 1.5e-2.
    let volume = relaxed.volume;
    for i in 0..3 {
        let bound = 1.5 * settings.max_stress * volume / STIFFNESS[i] + 2e-4;
        let found = (relaxed.parameters.lengths[i] / LENGTHS[i]).ln().abs();
        assert!(found < bound, "axis {i}: strain {found} above {bound}");
    }
    eprintln!("default macro-cycles: {}", relaxed.macro_cycles);
}

#[test]
fn a_closure_that_changes_its_mind_about_the_reference_is_refused() {
    let model = model();
    let calls = RefCell::new(0_usize);
    let result = run(&Ctx::new(), &start(), &tight(), |ctx, request| {
        *calls.borrow_mut() += 1;
        let mut sample = model.closure()(ctx, request)?;
        sample.fixed_reference = *calls.borrow() < 3;
        Ok(sample)
    });
    match result {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, "cell.fixed_reference"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(*calls.borrow(), 3);
}
