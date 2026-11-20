//! Orbital irrep labels: the first use of the symmetry the
//! detector finds, and the check that the labels are the physics rather
//! than the frame.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, IrrepBlock, Status};

const WATER: &str = "O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n";

fn job(geom: &str, method: &str, basis: &str, mult: u32, irreps: bool) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geom}","mult":{mult}}},"method":{{"method":"{method}","basis":"{basis}"}},
            "task":{{"prop":"energy","irreps":{irreps}}}}}"#
    )
}

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("spec");
    let result = qemicore::workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn block(result: &CalcResult) -> &IrrepBlock {
    result
        .props
        .as_ref()
        .expect("props")
        .irreps
        .as_ref()
        .expect("irrep block")
}

fn count(labels: &[String], label: &str) -> usize {
    labels.iter().filter(|l| *l == label).count()
}

/// Water rotated by a proper rotation, so the symmetry frame is no longer
/// the lab frame and the angular transformation the lab-frame trap needs
/// would have to be a real one — which the quadrature never writes.
fn rotated_water() -> String {
    // A rotation by 0.7 rad about (1, 2, 3)/√14, applied to WATER.
    let axis = [1.0 / 14f64.sqrt(), 2.0 / 14f64.sqrt(), 3.0 / 14f64.sqrt()];
    let (s, c) = 0.7_f64.sin_cos();
    let rotate = |p: [f64; 3]| {
        let dot = axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2];
        let cross = [
            axis[1] * p[2] - axis[2] * p[1],
            axis[2] * p[0] - axis[0] * p[2],
            axis[0] * p[1] - axis[1] * p[0],
        ];
        [
            p[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
            p[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
            p[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
        ]
    };
    let atoms = [
        ("O", [0.0, 0.0, 0.1173]),
        ("H", [0.0, 0.7572, -0.4692]),
        ("H", [0.0, -0.7572, -0.4692]),
    ];
    let mut geometry = String::new();
    for (symbol, p) in atoms {
        let r = rotate(p);
        let _ = std::fmt::Write::write_fmt(
            &mut geometry,
            format_args!("{symbol} {:.6} {:.6} {:.6}\\n", r[0], r[1], r[2]),
        );
    }
    geometry
}

/// **Water's orbitals carry the labels every textbook prints**: four `a1`,
/// two of one `b` and one of the other, the out-of-plane `p` lone pair —
/// the HOMO — being the lone one. Which `b` is which depends on which
/// mirror plane the detector called `σ(xz)`, so the test holds the
/// multiset and the HOMO's class rather than a frame convention. The grid
/// is symmetric under every operation, so the characters are `±1` to
/// rounding.
#[test]
fn waters_orbitals_carry_the_textbook_labels() {
    let result = run(&job(WATER, "RHF", "STO-3G", 1, true));
    let b = block(&result);
    assert_eq!(b.group, "C2v");
    assert_eq!(b.operations.len(), 4);
    assert_eq!(b.labels.len(), 7);
    assert_eq!(count(&b.labels, "A1"), 4, "{:?}", b.labels);
    let (b1, b2) = (count(&b.labels, "B1"), count(&b.labels, "B2"));
    assert!((b1, b2) == (2, 1) || (b1, b2) == (1, 2), "{:?}", b.labels);
    let lone = if b1 == 1 { "B1" } else { "B2" };
    assert_eq!(b.labels[4], lone, "the HOMO is the out-of-plane lone pair");
    assert!(!b.labels.iter().any(|l| l == "?"));
    assert!(b.deviation < 1e-8, "{}", b.deviation);
    assert!(b.beta_labels.is_none());

    let plain = run(&job(WATER, "RHF", "STO-3G", 1, false));
    assert!(plain.props.as_ref().expect("props").irreps.is_none());
    assert_ne!(
        plain.run.id, result.run.id,
        "the labels are part of the identity"
    );

    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Orbital symmetry in C2v"), "{report}");
    assert!(report.contains("1a1 2a1"), "{report}");
}

/// **The labels are the physics, not the frame.** The same water rotated
/// off every lab axis gets the same multiset of labels; the grid is no
/// longer symmetric under the operations, so the characters carry the
/// quadrature's error, which stays far below the tolerance.
#[test]
fn a_rotated_molecule_gets_the_same_labels() {
    let upright = run(&job(WATER, "RHF", "6-31G", 1, true));
    let rotated = run(&job(&rotated_water(), "RHF", "6-31G", 1, true));
    let (a, b) = (block(&upright), block(&rotated));
    assert_eq!(b.group, "C2v");
    let split = |labels: &[String]| {
        let mut pair = [count(labels, "B1"), count(labels, "B2")];
        pair.sort_unstable();
        pair
    };
    // B1 and B2 may swap with the frame; A1 and A2 may not.
    assert_eq!(count(&a.labels, "A1"), count(&b.labels, "A1"));
    assert_eq!(count(&a.labels, "A2"), count(&b.labels, "A2"));
    assert_eq!(
        split(&a.labels),
        split(&b.labels),
        "{:?} {:?}",
        a.labels,
        b.labels
    );
    assert!(!a.labels.iter().any(|l| l == "?"), "{:?}", a.labels);
    assert!(!b.labels.iter().any(|l| l == "?"), "{:?}", b.labels);
    assert!(b.deviation < 1e-3, "{}", b.deviation);
    assert!(a.deviation < 1e-8, "{}", a.deviation);
}

/// **A degenerate pair the SCF mixed is labelled `?`, not guessed.** Linear
/// H–O–H is `D∞h`, whose abelian subgroup is `D2h`; its π orbitals are a
/// degenerate pair the eigensolver may return in any orientation, and an
/// orbital that is not an eigenfunction of the operations names no irrep.
/// The σ orbitals are labelled regardless.
#[test]
fn a_mixed_degenerate_pair_is_not_guessed() {
    let linear = run(&job(
        "H 0 0 -0.96\\nO 0 0 0\\nH 0 0 0.96\\n",
        "RHF",
        "6-31G",
        1,
        true,
    ));
    let b = block(&linear);
    assert_eq!(b.group, "D2h");
    assert!(b.labels[0] == "Ag" && b.labels[1] == "Ag", "{:?}", b.labels);
    assert!(
        b.labels.iter().all(|l| {
            ["Ag", "B1u", "B2u", "B3u", "B1g", "B2g", "B3g", "Au", "?"].contains(&l.as_str())
        }),
        "{:?}",
        b.labels
    );
    assert!(count(&b.labels, "?") <= 4, "{:?}", b.labels);
}

/// An unrestricted reference labels both spins; a `C2` molecule labels
/// `A` and `B`.
#[test]
fn both_spins_and_a_chiral_group() {
    let radical = run(&job("O 0 0 0\\nH 0 0 0.97\\n", "UHF", "STO-3G", 2, true));
    let b = block(&radical);
    assert_eq!(b.group, "C2v");
    let beta = b.beta_labels.as_ref().expect("beta labels");
    assert_eq!(beta.len(), b.labels.len());
    assert_eq!(count(&b.labels, "A1"), count(beta, "A1"));

    // The C2 axis is x, through the O–O midpoint: H2 = C2(x)·H1, and the
    // dihedral is neither 0 nor 180, so no mirror plane survives.
    let peroxide = run(&job(
        "O 0 0 0.73\\nO 0 0 -0.73\\nH 0.9 0.3 1.2\\nH 0.9 -0.3 -1.2\\n",
        "RHF",
        "STO-3G",
        1,
        true,
    ));
    let b = block(&peroxide);
    assert_eq!(b.group, "C2");
    assert!(
        b.labels.iter().all(|l| l == "A" || l == "B"),
        "{:?}",
        b.labels
    );
    assert!(
        count(&b.labels, "A") >= 4 && count(&b.labels, "B") >= 4,
        "{:?}",
        b.labels
    );
}
