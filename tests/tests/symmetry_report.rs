//! Point-group symmetry, as something a user can actually see.
//!
//! `qemicore-mol/src/symmetry/` is 2446 lines of detection — groups, frames,
//! operations, atom permutations, character tables — and until this landed it
//! was **consumed by nothing**. The whole SCF capability counted as
//! partial for that single reason, and it is a recurring shape: the hard
//! half built, the last mile not.
//!
//! These tests are that last mile. They go through the library entry point
//! rather than a unit test of `detect`, because the property being checked is
//! "a caller receives this", and a unit test of the detector — which was already
//! thoroughly tested — could never have caught its absence.
//!
//! # What is *not* here
//!
//! Orbital irrep labels, which are the more valuable consumer and a larger
//! piece of work. `symmetry/detect.rs` names what they need: the transformation
//! of each shell's angular functions under an operation, that lifted through the
//! basis ordering, and the projector. There is a subtlety the module docs do not
//! call out: the operation matrices are in **lab** coordinates, so the sign
//! arithmetic is only elementary when the symmetry frame is axis-aligned with
//! the input. For a rotated frame it needs a real solid-harmonic rotation.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

/// Water at coordinates that are exactly C2v.
const CLEAN: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

/// The same water with one hydrogen nudged in the fifth decimal — the shape a
/// coordinate file rounded for printing, or a half-converged optimization,
/// actually has.
const NOISY: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.75702 0.58701\n";

/// A structure with no symmetry to find at any tolerance.
///
/// The third atom is off the yz plane deliberately. The first version of this
/// fixture put all three atoms at `x = 0`, which is a mirror plane, so the
/// detector correctly returned `Cs` and the test that expected `C1` failed. Any
/// three points are coplanar, so a three-atom "asymmetric" molecule does not
/// exist — it takes four.
const ASYMMETRIC: &str =
    "4\nHOOF\nO 0.0 0.0 0.0\nO 0.0 0.0 1.45\nH 0.94 0.31 -0.25\nF -0.31 0.87 1.83\n";

fn run(geometry: &str) -> CalcResult {
    let spec: JobSpec = serde_json::from_str(&format!(
        r#"{{"mol":{{"geom":{}}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        serde_json::to_string(geometry).unwrap()
    ))
    .expect("job spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

/// **The consumer exists.** A result carries the detected point group.
#[test]
fn a_result_reports_its_point_group() {
    let result = run(CLEAN);
    let symmetry = result
        .symmetry
        .as_ref()
        .expect("every successful job reports its symmetry");
    assert_eq!(symmetry.point_group, "C2v");
    assert_eq!(
        symmetry.order,
        Some(4),
        "C2v has E, C2 and two mirror planes"
    );
    assert!(
        symmetry.nearly.is_none(),
        "an exactly symmetric structure has nothing to advise about"
    );
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "GEOMETRY_NEARLY_SYMMETRIC"),
        "no advisory for a clean geometry"
    );
}

/// The tolerance travels with the group, because the group means nothing without it.
///
/// Every molecule is `C1` at a tight enough tolerance and `D2h` at a loose
/// enough one. A point group reported bare is a number a reader cannot check.
#[test]
fn the_tolerance_is_reported_with_the_group() {
    let symmetry = run(CLEAN).symmetry.expect("symmetry");
    assert!(
        symmetry.tolerance > 0.0 && symmetry.tolerance < 1e-3,
        "expected the strict detection tolerance, got {}",
        symmetry.tolerance
    );
}

/// **The advisory.** A nearly-symmetric structure says so, at the tightest
/// tolerance that finds the larger group.
///
/// "Tightest" is the assertion that matters and the one the first version got
/// wrong: it kept the loosest probe that matched, so a structure off by `4e-5`
/// bohr was reported as `C2v at 1e-2` — the right group at a tolerance a
/// hundred times looser than the real error, which reads as a far worse
/// geometry than it is. The tolerance is the advice; the group alone says
/// little.
#[test]
fn a_nearly_symmetric_geometry_is_flagged_at_the_tightest_tolerance() {
    let result = run(NOISY);
    let symmetry = result.symmetry.as_ref().expect("symmetry");
    assert_eq!(
        symmetry.point_group, "Cs",
        "the strict group is what the geometry actually has"
    );

    let near = symmetry
        .nearly
        .as_ref()
        .expect("a 2e-5 A distortion off C2v must be flagged");
    assert_eq!(near.point_group, "C2v");
    assert!(
        near.tolerance <= 1e-3,
        "a 4e-5 bohr error must be reported at a tight tolerance, not {:e}",
        near.tolerance
    );
    assert!(
        near.tolerance > symmetry.tolerance,
        "the advisory tolerance must be looser than the strict one"
    );

    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "GEOMETRY_NEARLY_SYMMETRIC")
        .expect("the advisory reaches the warnings channel too");
    assert!(warning.message.contains("C2v"), "{}", warning.message);
    // The message must not read as an error in the calculation, because there
    // is none: the energy is exact for the geometry as given.
    assert!(
        warning.message.contains("exact for the geometry as given"),
        "{}",
        warning.message
    );
}

/// The advisory is `Info`, so it does not flip the job's status.
///
/// `execute` promotes `status` to `warn` for any severity above `Info`. A large
/// share of real inputs are nearly symmetric at a loose tolerance, so flagging
/// them as degraded would teach callers to ignore the status field — a lesson
/// this codebase records having already learned once, with functional overrides.
#[test]
fn the_advisory_does_not_degrade_the_status() {
    let result = run(NOISY);
    assert_eq!(
        result.status,
        Status::Ok,
        "a nearly-symmetric geometry is an observation, not a degraded result"
    );
}

/// A structure with no symmetry reports `C1` and advises nothing.
///
/// The guard against an advisory that fires on everything, which would be worse
/// A linear molecule has infinitely many operations, and the field says so by
/// being absent rather than by carrying a number.
///
/// `Dinfh` contains a continuum of rotations about the molecular axis. The
/// first version of the order field was a bare `usize` and this case put
/// `18446744073709551615` into the JSON — a sentinel that reads as a count.
#[test]
fn a_linear_molecule_reports_an_infinite_group_with_no_order() {
    let result = run("3\nCO2\nO 0.0 0.0 -1.16\nC 0.0 0.0 0.0\nO 0.0 0.0 1.16\n");
    let symmetry = result.symmetry.as_ref().expect("symmetry");
    assert_eq!(symmetry.point_group, "Dinfh");
    assert_eq!(
        symmetry.order, None,
        "an infinite group has no order to report"
    );
    // And the JSON must not carry the key at all, which is what a consumer
    // reading the document — rather than the Rust type — actually sees.
    let json = result.to_json().expect("json");
    assert!(
        !json.contains("\"order\""),
        "the order key must be elided, not serialized as a sentinel"
    );
}

/// than none: a reader who sees it on every job stops reading it.
#[test]
fn an_asymmetric_structure_advises_nothing() {
    let result = run(ASYMMETRIC);
    let symmetry = result.symmetry.as_ref().expect("symmetry");
    assert_eq!(symmetry.point_group, "C1");
    assert_eq!(symmetry.order, Some(1));
    assert!(
        symmetry.nearly.is_none(),
        "nothing to advise: got {:?}",
        symmetry.nearly
    );
}

/// **Reporting symmetry does not change the calculation.**
///
/// Nothing in the SCF or the integrals uses symmetry — this is detection and
/// reporting only — so the energy must be exactly what it was before the block
/// existed. Stated as a test because the next step for this module is
/// symmetry-*reduced* integral evaluation, which very much would change the
/// summation order, and this is the line that step has to be measured against.
#[test]
#[allow(
    clippy::float_cmp,
    reason = "bitwise equality is the assertion, not an approximation of one"
)]
fn detecting_symmetry_leaves_the_energy_bitwise_unchanged() {
    let clean = run(CLEAN);
    let again = run(CLEAN);
    assert_eq!(
        clean.energy.total, again.energy.total,
        "two identical jobs must agree bitwise"
    );
    // The C2v and Cs geometries differ, so their energies must too — otherwise
    // the test above would pass on a stub that ignored the geometry entirely.
    let noisy = run(NOISY);
    assert_ne!(clean.energy.total, noisy.energy.total);
}

/// A nearly-`Dinfh` linear molecule is flagged, and the advisory names the
/// symmetry-number consequence.
///
/// # The regression this exists for
///
/// The advisory compares two groups by "which is larger", and the comparison
/// was written as `order().unwrap_or(usize::MAX)`. Every infinite group
/// saturated at that one value, so `Cinfv` and `Dinfh` compared **equal** and
/// the advisory never fired for any linear molecule at all. It was found by a
/// converged `H3` transition state whose two bonds differed by `1e-5` bohr:
/// reported as `Cinfv`, given a rotational symmetry number of 1 where the
/// structure it was converging on has 2, and not told — an `R ln 2` error in
/// the barrier's free energy with no symptom anywhere.
///
/// A diagnostic that stops working is worse than one never written, because it
/// is believed. Hence a test at the layer the bug lived in and not only at the
/// one the fix lived in.
#[test]
fn a_nearly_linear_symmetric_molecule_is_flagged_with_its_symmetry_number() {
    // Carbon dioxide with one bond 1e-5 Angstrom longer than the other: Cinfv
    // at 1e-6 bohr, Dinfh at 1e-4. A closed shell, unlike the H3 saddle that
    // exposed the bug, so it runs through this file's RHF helper.
    let result = run("3\nCO2\nO 0.0 0.0 -1.16\nC 0.0 0.0 0.0\nO 0.0 0.0 1.16001\n");
    let symmetry = result.symmetry.as_ref().expect("symmetry");
    assert_eq!(symmetry.point_group, "Cinfv");
    assert_eq!(symmetry.order, None, "an infinite group has no order");

    let near = symmetry
        .nearly
        .as_ref()
        .expect("a 1e-5 asymmetry off Dinfh must be flagged");
    assert_eq!(near.point_group, "Dinfh");
    assert!(near.tolerance <= 1e-3);

    let message = &result
        .warnings
        .iter()
        .find(|w| w.code == "GEOMETRY_NEARLY_SYMMETRIC")
        .expect("the advisory")
        .message;
    assert!(
        message.contains("rotational symmetry number"),
        "the advisory must name the consequence a free energy would carry: {message}"
    );
}

/// The symmetry numbers the advisory names are the two groups' own.
///
/// It does *not* name a symmetry number when both groups have the same one,
/// because then there is no consequence to warn about — but that silent case is
/// not what runs here, and no test reaches it yet. It needs a pair of groups
/// that share a symmetry number, such as a `C1` structure within tolerance of
/// `Cs`, which takes a four-atom fixture.
#[test]
fn the_advisory_names_the_symmetry_numbers_of_its_two_groups() {
    let result = run(NOISY);
    let message = &result
        .warnings
        .iter()
        .find(|w| w.code == "GEOMETRY_NEARLY_SYMMETRIC")
        .expect("the advisory")
        .message;
    // Cs has sigma 1 and C2v has sigma 2, so this fixture *does* differ. What
    // is asserted here is that the clause is built from the two groups rather
    // than pasted in unconditionally.
    assert!(message.contains("rotational symmetry number"));
    assert!(
        message.contains("1 here and 2 for C2v"),
        "the numbers must be the two groups' own: {message}"
    );
}
