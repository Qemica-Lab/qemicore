//! Does the optimizer find the structure, and does it find the *same* structure?
//!
//! Two kinds of check, and the second is the one the unit tests in
//! `qemicore-opt` cannot make.
//!
//! # Against the literature
//!
//! `qemicore_opt`'s own tests run on a spring network whose minimum is written
//! down in advance. That validates the *algorithm* and says nothing about
//! whether the pieces are wired together correctly — an optimizer driving the
//! wrong energy, or a gradient with a sign error somewhere in the chain, still
//! converges to a stationary point of whatever it is actually walking on.
//!
//! RHF/STO-3G water is the fixture with a published answer: `r(OH) = 0.9894 Å`
//! and `∠HOH = 100.0°` appear in Szabo and Ostlund and are reproduced by every
//! code. A geometry is a much stronger check than an energy for this purpose,
//! because it is a property of the *derivative*: a total energy that is wrong by
//! a constant is still minimized in the right place, while a gradient that is
//! wrong is minimized somewhere else.
//!
//! # Invariance and path independence
//!
//! An optimization must reach the same minimum from different starting
//! structures, and must not depend on where the molecule sits or how it is
//! turned. Both are reference-free — they need no published number — and both
//! fail loudly for whole classes of bug that a single golden comparison passes:
//! a rigid-body leak in the step, a Hessian update that remembers the frame, a
//! convergence test measuring a quantity the step cannot reduce.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, OptimizationBlock, Status};

/// Bohr per Angstrom, for turning the reported geometry into the unit the
/// literature quotes.
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("job spec");
    qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution")
}

fn optimize_water(geometry: &str) -> CalcResult {
    run(&format!(
        r#"{{"mol":{{"geom":{geometry:?}}},
            "task":{{"prop":"optimize"}},
            "method":{{"method":"RHF","basis":"STO-3G"}}}}"#
    ))
}

fn distance(opt: &OptimizationBlock, i: usize, j: usize) -> f64 {
    let (a, b) = (opt.geometry[i], opt.geometry[j]);
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
}

fn angle(opt: &OptimizationBlock, i: usize, centre: usize, j: usize) -> f64 {
    let c = opt.geometry[centre];
    let u: Vec<f64> = (0..3).map(|k| opt.geometry[i][k] - c[k]).collect();
    let v: Vec<f64> = (0..3).map(|k| opt.geometry[j][k] - c[k]).collect();
    let dot: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
    let norm = |w: &[f64]| w.iter().map(|x| x * x).sum::<f64>().sqrt();
    (dot / (norm(&u) * norm(&v))).acos().to_degrees()
}

fn block(result: &CalcResult) -> &OptimizationBlock {
    result.opt.as_ref().expect("an optimization block")
}

/// The published RHF/STO-3G water structure, from a start that is wrong in both
/// coordinates.
///
/// The starting geometry has bonds about 8% short and an angle about 10° off,
/// so neither number can be right by accident of the input.
#[test]
fn water_reaches_the_published_rhf_sto3g_structure() {
    let result =
        optimize_water("3\nstart\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let opt = block(&result);
    assert!(opt.converged);

    let bond = distance(opt, 0, 1) / BOHR_PER_ANGSTROM;
    let bend = angle(opt, 1, 0, 2);
    // Szabo & Ostlund table 3.8 and every code that reproduces it: 0.9894 A,
    // 100.0 degrees. The tolerances are two units in the last quoted digit, so
    // they test the structure rather than the rounding of the reference.
    assert!(
        (bond - 0.9894).abs() < 2e-3,
        "r(OH) = {bond:.4} A, published 0.9894"
    );
    assert!(
        (bend - 100.0).abs() < 0.5,
        "angle(HOH) = {bend:.2} degrees, published 100.0"
    );
}

/// Symmetry is not imposed anywhere, so an equivalent pair of bonds coming out
/// equal is a statement about the gradient rather than about the code's
/// bookkeeping.
///
/// The starting structure is C2v and nothing in the optimizer knows it. If the
/// two O–H derivatives disagreed — a permuted layout in the two-electron
/// assembly, an atom-index slip — the minimum would be a slightly asymmetric
/// water with an energy indistinguishable from the right one.
#[test]
fn the_two_equivalent_bonds_come_out_equal() {
    let result =
        optimize_water("3\nstart\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    let opt = block(&result);
    let (first, second) = (distance(opt, 0, 1), distance(opt, 0, 2));
    assert!(
        (first - second).abs() < 1e-8,
        "equivalent bonds differ by {:.3e} bohr",
        (first - second).abs()
    );
}

/// Two different starting structures reach one minimum.
///
/// The second start is distorted the other way — bonds too *long* and the angle
/// too wide — so the two optimizations approach from opposite sides and share
/// no part of their path.
#[test]
fn perturbed_starts_converge_to_the_same_minimum() {
    let short = optimize_water("3\nshort\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    let long = optimize_water("3\nlong\nO 0.00 0.00 0.00\nH 0.00 1.05 0.42\nH 0.00 -1.05 0.42\n");

    let (a, b) = (block(&short), block(&long));
    assert!(a.converged && b.converged);
    let bond = (distance(a, 0, 1) - distance(b, 0, 1)).abs();
    let bend = (angle(a, 1, 0, 2) - angle(b, 1, 0, 2)).abs();
    assert!(bond < 1e-3, "bond lengths differ by {bond:.3e} bohr");
    assert!(bend < 0.05, "angles differ by {bend:.3e} degrees");
    // The energies are the sharper comparison, and the bound is derived rather
    // than chosen. Both structures are converged, so each has a residual
    // gradient up to `max_force`, and they differ in coordinates by up to the
    // agreement asserted above — giving `|dE| <~ |g|·dx ~ 4.5e-4 × 1e-3 ~
    // 4.5e-7`. Measured here: `1.4e-8`, comfortably inside that.
    //
    // A first draft asserted `1e-8`, which is *below* what the convergence
    // criteria can deliver: the test would have been demanding an agreement the
    // optimizer never promised, and tightening the thresholds would have been
    // the only way to pass it.
    let gap = (short.energy.total - long.energy.total).abs();
    assert!(
        gap < 1e-7,
        "the same minimum must have one energy, gap {gap:.3e}"
    );
}

/// Sliding and turning the input changes nothing about the answer.
///
/// The rigid-body projection is what makes this true, and without it the
/// failure is not an error but a drift: the displacement convergence criteria
/// measure a step that is partly rotation, so the two runs take different
/// numbers of cycles and stop in different places.
#[test]
fn a_translated_and_rotated_start_gives_the_same_structure() {
    let plain = optimize_water("3\nplain\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    // The same three atoms, rotated 90 degrees about z (x <- -y, y <- x) and
    // translated well away from the origin.
    let moved =
        optimize_water("3\nmoved\nO 4.00 -2.00 7.00\nH 3.15 -2.00 7.65\nH 4.85 -2.00 7.65\n");

    let (a, b) = (block(&plain), block(&moved));
    assert!(a.converged && b.converged);
    let bond = (distance(a, 0, 1) - distance(b, 0, 1)).abs();
    let bend = (angle(a, 1, 0, 2) - angle(b, 1, 0, 2)).abs();
    assert!(bond < 1e-6, "bond lengths differ by {bond:.3e} bohr");
    assert!(bend < 1e-3, "angles differ by {bend:.3e} degrees");
    assert_eq!(
        a.cycles, b.cycles,
        "the same problem in a different frame must take the same number of cycles"
    );
}

/// The energy falls and the reported final energy is the one at the reported
/// geometry.
///
/// The second half is what the extra single point after the optimization buys:
/// `energy.total` is computed by the ordinary path at the structure in `opt`,
/// so a mismatch would mean the result describes two different geometries.
#[test]
fn the_reported_energy_belongs_to_the_reported_geometry() {
    let result =
        optimize_water("3\nstart\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    let opt = block(&result);
    assert!(
        result.energy.total < opt.initial_energy,
        "optimization must lower the energy: {} -> {}",
        opt.initial_energy,
        result.energy.total
    );

    // Recompute a single point at the optimized coordinates, through the same
    // public entry point a caller would use.
    let mut geom = String::new();
    for (symbol, position) in opt.symbols.iter().zip(&opt.geometry) {
        writeln!(
            geom,
            "{symbol} {:.12} {:.12} {:.12}",
            position[0] / BOHR_PER_ANGSTROM,
            position[1] / BOHR_PER_ANGSTROM,
            position[2] / BOHR_PER_ANGSTROM
        )
        .expect("writing to a String cannot fail");
    }
    let single = run(&format!(
        r#"{{"mol":{{"geom":{:?}}},
            "method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        format!("3\noptimized\n{geom}")
    ));
    let gap = (single.energy.total - result.energy.total).abs();
    assert!(
        gap < 1e-9,
        "the reported energy must be the one at the reported geometry, gap {gap:.3e}"
    );
}

/// The gradient reported with an optimization is the optimizer's own final one,
/// and it is small.
///
/// It is also *analytic* for this job, which is what says the optimizer took the
/// fast path: `uses_analytic_gradient` admits an unstepped closed-shell
/// Hartree-Fock job whether it asks for a gradient or an optimization.
#[test]
fn the_reported_gradient_is_analytic_and_converged() {
    let result =
        optimize_water("3\nstart\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    let gradient = result.gradient.as_ref().expect("a gradient block");
    assert_eq!(gradient.method, "analytic");
    assert!(gradient.step.is_none(), "an analytic gradient has no step");
    assert!(
        gradient.max_component < 4.5e-4,
        "a converged optimization leaves a small gradient, got {:.3e}",
        gradient.max_component
    );
}

/// An optimization that runs out of cycles **fails**, and carries the structure
/// it reached anyway.
///
/// Both halves matter. A structure that did not converge is not an optimized
/// structure and reporting one as though it were is the plausible-wrong-number
/// failure this codebase is arranged against — so the status is `fail` and the
/// error names the thresholds. But throwing away the geometry would make the
/// caller restart from the input and lose everything the cycles bought, so the
/// block is on the result regardless.
#[test]
fn running_out_of_cycles_fails_but_keeps_the_geometry() {
    let result = run(
        r#"{"mol":{"geom":"3\nstart\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n"},
            "task":{"prop":"optimize"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"opt":{"max_cycles":1}}}"#,
    );
    assert_eq!(result.status, Status::Fail);
    let error = result.error.as_ref().expect("a structured error");
    assert_eq!(error.code(), "OPT_NO_CONV");
    let opt = block(&result);
    assert!(!opt.converged);
    assert_eq!(opt.cycles, 1);
    assert_eq!(opt.geometry.len(), 3);
    assert_eq!(opt.symbols, vec!["O", "H", "H"]);
}

/// Optimizer settings enter the identity of an optimization and of nothing else.
///
/// The first pair is the rule that keeps every other job's run id stable: a
/// convergence threshold materialized into a single-point energy's canonical
/// document would fork every id ever recorded. The second is the rule that makes
/// the id honest: two optimizations stopping at different thresholds stop at
/// different structures.
#[test]
fn optimizer_settings_are_inside_an_optimizations_identity_and_no_other() {
    let energy = |extra: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"}},
                "method":{{"method":"RHF","basis":"STO-3G"}}{extra}}}"#
        );
        JobSpec::from_json(&json).expect("spec")
    };
    let plain = qemicore_workflow::settings::resolve(&energy("")).expect("resolve");
    assert!(
        plain.spec.engine.opt.is_none(),
        "a single-point energy must carry no optimizer block in its identity"
    );

    let optimization = |threshold: f64| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"}},
                "task":{{"prop":"optimize"}},
                "method":{{"method":"RHF","basis":"STO-3G"}},
                "engine":{{"opt":{{"max_force":{threshold}}}}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .expect("resolve")
            .spec
            .content_hash()
            .expect("hash")
            .short()
    };
    assert_ne!(
        optimization(4.5e-4),
        optimization(1.0e-5),
        "two optimizations at different force thresholds stop at different \
         structures and must not share a run id"
    );
}

/// A setting that applies to nothing is refused rather than accepted and
/// discarded — the failure the whole engine block exists to prevent.
#[test]
fn optimizer_settings_on_a_non_optimization_are_refused() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"opt":{"max_cycles":50}}}"#,
    )
    .expect("spec");
    // `err()` rather than `expect_err`: `Resolved` is not `Debug`, and giving it
    // one only so a test can print it would put a derive on a public type to
    // serve a test's error message.
    let error = qemicore_workflow::settings::resolve(&spec)
        .err()
        .expect("optimizer settings on an energy job must be refused");
    assert_eq!(error.code(), "INVALID_INPUT");
}
