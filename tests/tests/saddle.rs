//! Does the transition-state search find a transition state?
//!
//! # What has to be true, and what a convergence record cannot tell you
//!
//! A saddle search and a minimization report the same fields and stop on the
//! same criteria. Small forces, a settled displacement, a converged flag — all
//! identical. The one thing that distinguishes their answers is the **curvature**
//! at the structure they reached, and that is not in either record.
//!
//! So the load-bearing check here is not "did it converge" but "does the
//! structure it found have exactly one imaginary mode", which needs a frequency
//! calculation afterwards and is what makes this an integration test rather than
//! a unit one.
//!
//! # The fixture
//!
//! `H + H₂ → H₂ + H` at UHF/STO-3G. The textbook atom transfer, whose transition
//! state is a symmetric linear `H₃` — and symmetric is something this test can
//! assert without a reference value, because nothing in the search imposes it.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, OptimizationBlock, Status};

/// Bohr per Angstrom.
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// A guess with unequal bonds, so the symmetry of the answer is found and not
/// supplied.
const GUESS: &str = "3\nH3 guess\nH 0.00 0.00 0.00\nH 0.00 0.00 0.90\nH 0.00 0.00 1.95\n";

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("job spec");
    qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution")
}

fn saddle(geometry: &str) -> CalcResult {
    run(&format!(
        r#"{{"mol":{{"geom":{geometry:?},"mult":2}},
            "task":{{"prop":"saddle"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ))
}

fn block(result: &CalcResult) -> &OptimizationBlock {
    result.opt.as_ref().expect("an optimization block")
}

fn separation(opt: &OptimizationBlock, i: usize, j: usize) -> f64 {
    let (a, b) = (opt.geometry[i], opt.geometry[j]);
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
        / BOHR_PER_ANGSTROM
}

/// The search converges, and the structure is symmetric.
///
/// Nothing imposes the symmetry: the guess has bonds of 0.90 and 1.05 Å and the
/// search never sees a point group. Two bonds coming out equal is therefore a
/// statement about the gradient and the step, the same argument water's
/// equivalent O–H bonds make for the minimizer.
#[test]
fn the_hydrogen_transfer_saddle_is_symmetric() {
    let result = saddle(GUESS);
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let opt = block(&result);

    assert_eq!(
        opt.sought, "saddle",
        "the result must say what it looked for"
    );
    assert!(opt.converged, "{:?}", opt.max_force);

    let (first, second) = (separation(opt, 0, 1), separation(opt, 1, 2));
    assert!(
        (first - second).abs() < 1e-4,
        "the H3 saddle is symmetric: {first:.5} against {second:.5} Angstrom"
    );
    // Between an H2 bond (0.74 A) and twice it: the transferring atom is bound
    // to both neighbours at once, which is what a transition state for this
    // reaction looks like.
    assert!(
        (0.80..1.10).contains(&first),
        "r(H-H) = {first:.5} Angstrom is outside any plausible band for this saddle"
    );
}

/// **The load-bearing check**: the structure found has exactly one imaginary
/// mode.
///
/// A minimizer started from the same guess converges just as cleanly, reports
/// the same shape of record, and reaches a structure with no negative curvature
/// at all. Nothing in either result distinguishes them — only the frequencies
/// do.
#[test]
fn the_structure_found_is_a_first_order_saddle() {
    let result = saddle(GUESS);
    let opt = block(&result);
    let mut geometry = String::new();
    for (symbol, position) in opt.symbols.iter().zip(&opt.geometry) {
        writeln!(
            geometry,
            "{symbol} {:.12} {:.12} {:.12}",
            position[0] / BOHR_PER_ANGSTROM,
            position[1] / BOHR_PER_ANGSTROM,
            position[2] / BOHR_PER_ANGSTROM
        )
        .expect("writing to a String cannot fail");
    }

    let frequencies = run(&format!(
        r#"{{"mol":{{"geom":{:?},"mult":2}},
            "task":{{"prop":"frequencies"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#,
        format!("3\nsaddle\n{geometry}")
    ));
    let freq = frequencies.freq.as_ref().expect("frequencies");
    assert_eq!(
        freq.imaginary, 1,
        "a transition state has exactly one imaginary mode, got {:?}",
        freq.wavenumbers
    );
    // Linear: 3N - 5 = 4 modes, and the two bends are degenerate because the
    // structure is symmetric.
    assert_eq!(freq.wavenumbers.len(), 4, "{:?}", freq.wavenumbers);
    assert!(
        (freq.wavenumbers[1] - freq.wavenumbers[2]).abs() < 1.0,
        "the two bends are degenerate: {:?}",
        freq.wavenumbers
    );
}

/// The saddle lies **above** both the guess and the minimum the same surface
/// has, which is what makes it a barrier.
#[test]
fn the_saddle_lies_above_the_minimum() {
    let saddle_energy = saddle(GUESS).energy.total;
    let minimum = run(&format!(
        r#"{{"mol":{{"geom":{GUESS:?},"mult":2}},
            "task":{{"prop":"optimize"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ));
    assert_eq!(block(&minimum).sought, "minimum");
    assert!(
        saddle_energy > minimum.energy.total,
        "the saddle {saddle_energy:.8} must lie above the minimum {:.8}",
        minimum.energy.total
    );
}

/// A saddle job records a Hessian displacement in its identity, because it
/// computes one — and the followed mode too, because it changes the answer.
#[test]
fn a_saddle_jobs_settings_are_inside_its_identity() {
    let id = |extra: &str, prop: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"3\nH3\nH 0 0 0\nH 0 0 0.9\nH 0 0 1.8\n","mult":2}},
                "task":{{"prop":"{prop}"}},
                "method":{{"method":"UHF","basis":"STO-3G"}}{extra}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .map(|r| r.spec.content_hash().expect("hash").short())
    };

    let coarse = id(r#","engine":{"hessian_step":0.01}"#, "saddle").expect("resolves");
    let fine = id(r#","engine":{"hessian_step":0.002}"#, "saddle").expect("resolves");
    assert_ne!(coarse, fine, "two Hessians are two searches");

    let lowest = id("", "saddle").expect("resolves");
    let second = id(r#","engine":{"opt":{"follow":1}}"#, "saddle").expect("resolves");
    assert_ne!(
        lowest, second,
        "following a different mode finds a different saddle"
    );

    // And a followed mode on anything else applies to nothing.
    assert!(
        id(r#","engine":{"opt":{"follow":1}}"#, "optimize").is_err(),
        "a minimization follows no mode uphill"
    );
}

/// A single atom has no internal coordinate, so it has no transition state
/// either — refused rather than converged trivially the way a minimization is.
#[test]
fn a_lone_atom_has_no_saddle() {
    let result = run(r#"{"mol":{"geom":"1\nNe\nNe 0 0 0\n"},
            "task":{"prop":"saddle"},
            "method":{"method":"RHF","basis":"STO-3G"}}"#);
    assert_eq!(result.status, Status::Fail);
    assert_eq!(
        result.error.as_ref().expect("an error").code(),
        "INVALID_INPUT"
    );
}
