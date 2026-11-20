//! What a job specification can say, and what it gets told back.
//!
//! Everything here goes through [`qemicore::workflow::execute`] — the library
//! entry point, not the binary — which is the level at which these are user-
//! visible behaviours rather than implementation details. Two capabilities are
//! covered, and both were implemented long before anything could reach them:
//!
//! * **Structure formats.** Five readers existed and one was callable. A test
//!   at this level is what would have caught that; a unit test of `sdf::parse`
//!   would not, because `sdf::parse` was never broken.
//! * **Geometry sanity checks.** `validate::check` existed and had no caller,
//!   for the concrete reason that it needs covalent radii and the crate refused
//!   to invent them. They are now vendored in `qemicore_mol::radii`.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::workflow;

/// The same water, at the same coordinates, in each Cartesian format.
///
/// The Z-matrix is deliberately absent: it encodes internal coordinates, so it
/// cannot express *these* Cartesians exactly and would be testing the
/// conversion rather than the format plumbing. It is covered in
/// `qemicore-mol`'s own tests.
fn cartesian_fixtures() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "xyz",
            "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n",
        ),
        (
            "pdb",
            concat!(
                "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n",
                "ATOM      2  H   HOH A   1       0.000   0.757   0.587  1.00  0.00           H\n",
                "ATOM      3  H   HOH A   1       0.000  -0.757   0.587  1.00  0.00           H\n",
            ),
        ),
        (
            "sdf",
            concat!(
                "water\n  qemicore\n\n",
                "  3  2  0  0  0  0  0  0  0  0999 V2000\n",
                "    0.0000    0.0000    0.0000 O   0  0\n",
                "    0.0000    0.7570    0.5870 H   0  0\n",
                "    0.0000   -0.7570    0.5870 H   0  0\n",
                "  1  2  1  0\n  1  3  1  0\nM  END\n",
            ),
        ),
        (
            "mol2",
            concat!(
                "@<TRIPOS>MOLECULE\nwater\n 3 2\n@<TRIPOS>ATOM\n",
                "1 O 0.0000 0.0000 0.0000 O.3\n",
                "2 H 0.0000 0.7570 0.5870 H\n",
                "3 H 0.0000 -0.7570 0.5870 H\n",
            ),
        ),
    ]
}

fn job(geom: &str, format: Option<&str>, mult: u32) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"charge":0,"mult":{mult},"geom":{geom}{fmt}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"rhf","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(geom).expect("geometry is a string"),
        fmt = format.map_or_else(String::new, |f| format!(r#","format":"{f}""#)),
    ))
    .expect("the fixture is a valid job document")
}

fn energy(spec: &JobSpec) -> f64 {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    assert_ne!(
        result.status,
        Status::Fail,
        "job failed: {:?}",
        result.error
    );
    result.energy.total
}

/// **Every Cartesian format reaches the same energy, to the bit.**
///
/// Not merely "each format runs": the four describe one molecule at one
/// geometry, so any difference at all is a reader that lost or moved something.
/// Bitwise is the right comparison because the integrals see identical
/// coordinates — nothing here is approximate, so a tolerance would only hide a
/// reader that rounded.
#[test]
fn every_cartesian_format_gives_the_same_energy() {
    let fixtures = cartesian_fixtures();
    let reference = energy(&job(fixtures[0].1, None, 1));
    assert!(
        reference < -74.0 && reference > -75.5,
        "{reference} is not water"
    );

    for (name, geom) in &fixtures[1..] {
        let got = energy(&job(geom, None, 1));
        assert_eq!(
            got.to_bits(),
            reference.to_bits(),
            "{name} gave {got:.12}, xyz gave {reference:.12}"
        );
    }
}

/// A named format is used, and naming the wrong one fails rather than guessing.
///
/// The second half is the one that matters: if a wrong `format` fell back to
/// classification, the field would be advisory and a user could not override a
/// misclassification — which is the only reason the field exists.
#[test]
fn a_named_format_is_authoritative() {
    let (_, xyz) = &cartesian_fixtures()[0];
    let named = energy(&job(xyz, Some("xyz"), 1));
    let classified = energy(&job(xyz, None, 1));
    assert_eq!(named.to_bits(), classified.to_bits());

    // The same text, told it is a PDB. There are no ATOM records, so the PDB
    // reader refuses; nothing silently falls back to the format that works.
    let result = workflow::execute(&Ctx::new(), &job(xyz, Some("pdb"), 1)).expect("execute");
    assert_eq!(
        result.status,
        Status::Fail,
        "a mislabelled structure must not succeed"
    );
    let error = result.error.expect("a failure carries its error");
    assert_eq!(error.code(), "INVALID_INPUT");
}

/// An unreadable format name is refused with the list of what is readable.
#[test]
fn an_unknown_format_name_is_refused() {
    let (_, xyz) = &cartesian_fixtures()[0];
    // CIF has its own explicit periodic dispatch; keep this fixture unknown.
    let result =
        workflow::execute(&Ctx::new(), &job(xyz, Some("unknown-format"), 1)).expect("execute");
    let error = result.error.expect("a failure carries its error");
    assert_eq!(error.code(), "UNSUPPORTED");
    let message = error.to_string();
    assert!(
        message.contains("xyz"),
        "the refusal must list what is readable: {message}"
    );
}

/// A sane molecule produces no geometry advisories at all.
///
/// The negative control for the two tests below. A check that warns about
/// everything is as useless as one that warns about nothing, and this is the
/// half that is easy to break by tightening a threshold.
#[test]
fn an_ordinary_molecule_draws_no_geometry_warnings() {
    let (_, xyz) = &cartesian_fixtures()[0];
    let result = workflow::execute(&Ctx::new(), &job(xyz, None, 1)).expect("execute");
    let geometry: Vec<_> = result
        .warnings
        .iter()
        .filter(|w| w.stage == "molecule")
        .collect();
    assert!(
        geometry.is_empty(),
        "water drew geometry warnings: {geometry:?}"
    );
}

/// Two atoms far closer than any bond: the shape of a units mistake.
///
/// Angstrom values fed to a reader expecting Bohr shrink every bond by 1.89, and
/// the result converges to a perfectly plausible wrong number. This is the check
/// that names it, and the message says "units" for that reason.
#[test]
fn a_close_contact_is_reported_as_a_warning_not_an_error() {
    let squashed = "3\nw\nO 0.0 0.0 0.0\nH 0.0 0.30 0.0\nH 0.0 -0.757 0.587\n";
    let result = workflow::execute(&Ctx::new(), &job(squashed, None, 1)).expect("execute");

    // A warning, never a refusal: the calculation is still well defined, and a
    // chemist studying a compressed geometry means it.
    assert_ne!(
        result.status,
        Status::Fail,
        "a close contact must not fail the job"
    );
    assert!(
        result.energy.total.is_finite(),
        "the energy is still computed"
    );

    let contact = result
        .warnings
        .iter()
        .find(|w| w.stage == "molecule")
        .expect("a close contact must be reported");
    assert!(contact.message.contains("apart"), "{}", contact.message);
    assert!(contact.message.contains("units"), "{}", contact.message);
}

/// An atom with more neighbours than its valence shell can bond.
///
/// Carbon with five hydrogens at 1.09 Å. Nothing about this is computable-but-
/// wrong — the SCF converges fine — but no bonding picture supports it, so it is
/// almost always a duplicated or misplaced atom.
#[test]
fn an_over_coordinated_atom_is_reported() {
    let ch5 = concat!(
        "6\nCH5\nC 0.0 0.0 0.0\n",
        "H 1.09 0.0 0.0\nH -1.09 0.0 0.0\n",
        "H 0.0 1.09 0.0\nH 0.0 -1.09 0.0\nH 0.0 0.0 1.09\n",
    );
    let mut spec = job(ch5, None, 2);
    spec.method.method = "uhf".into(); // odd electron count
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");

    let valence = result
        .warnings
        .iter()
        .find(|w| w.stage == "molecule" && w.message.contains("neighbours"))
        .expect("over-coordination must be reported");
    assert!(
        valence.message.contains("valence shell"),
        "{}",
        valence.message
    );
}

// ── gradients ───────────────────────────────────────────────────────────────

/// A gradient is available for every SCF flavour, and for DFT.
///
/// H2 is stretched past its minimum, so every gradient is nonzero and the sign
/// is known: pulling the atoms further apart raises the energy, so the force
/// pulls them back together.
#[test]
fn every_flavour_can_be_differentiated() {
    let h2 = "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.90\n";
    for (method, functional) in [("rhf", ""), ("uhf", ""), ("rhf", "SVWN"), ("rhf", "B3LYP")] {
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
                 "task":{{"prop":"gradient"}},
                 "method":{{"method":"{method}","basis":"STO-3G"{xc}}}}}"#,
            geom = serde_json::to_string(h2).expect("geometry"),
            xc = if functional.is_empty() {
                String::new()
            } else {
                format!(r#","functional":"{functional}""#)
            },
        );
        let spec = JobSpec::from_json(&json).expect("job document");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        let label = format!("{method}/{functional}");
        assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);

        let g = result
            .gradient
            .unwrap_or_else(|| panic!("{label}: no gradient"));
        assert_eq!(g.components.len(), 2, "{label}");
        // Stretched: the force on each atom points at the other one.
        assert!(g.components[0][2] < 0.0, "{label}: {:?}", g.components);
        assert!(g.components[1][2] > 0.0, "{label}: {:?}", g.components);
    }
}

/// **Translational invariance, and why it is the check that matters here.**
///
/// Displacing every nucleus by the same vector cannot change the energy, so the
/// gradient components must sum to zero. This is the one property that catches
/// the failure the whole closure design exists to prevent: a DFT gradient that
/// reuses one atom-centred integration grid across displacements is smooth,
/// well conditioned, and converges cleanly — but it is the gradient of a
/// different functional, and it does **not** sum to zero, because the grid stops
/// following the nuclei.
///
/// Asserted for DFT specifically, at a threshold far below the finite
/// difference's own noise.
#[test]
fn a_dft_gradient_obeys_translational_invariance() {
    // Deliberately asymmetric: a symmetric molecule can cancel by symmetry
    // rather than by the grid being rebuilt, which would make this vacuous.
    let hf = "2\nHF\nH 0.10 0.05 0.00\nF 0.00 0.00 0.95\n";
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"gradient"}},
             "method":{{"method":"rhf","functional":"PBE","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(hf).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);

    let g = result.gradient.expect("no gradient");
    for (axis, net) in g.net.iter().enumerate() {
        assert!(
            net.abs() < 1e-6,
            "net gradient along axis {axis} is {net:e}; a DFT gradient that \
             reused its integration grid across displacements fails exactly \
             here, because the grid stops following the nuclei. Components: {:?}",
            g.components
        );
    }
    // ...and the gradient is not simply zero, which would satisfy the above.
    assert!(
        g.max_component > 1e-3,
        "gradient is vanishing: {:?}",
        g.components
    );
}

/// The step is part of a gradient's identity, and refused on anything else.
#[test]
fn the_step_belongs_to_gradients_only() {
    let h2 = "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.90\n";
    let job = |prop: &str, step: Option<f64>| {
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
                 "task":{{"prop":"{prop}"{step}}},
                 "method":{{"method":"rhf","basis":"STO-3G"}}}}"#,
            geom = serde_json::to_string(h2).expect("geometry"),
            step = step.map_or_else(String::new, |s| format!(r#","step":{s}"#)),
        );
        JobSpec::from_json(&json).expect("job document")
    };

    // A step on an energy job is a request nothing would honour, so it is
    // refused rather than ignored.
    //
    // This one comes back as `Err` and not as a failure result, and that is the
    // documented split rather than an inconsistency: it is raised during
    // settings resolution, which happens *before* the content hash exists, so
    // there is no run id to stamp on a result file. Everything after the id
    // exists is wrapped instead.
    let error = workflow::execute(&Ctx::new(), &job("energy", Some(1e-3)))
        .expect_err("a step on an energy job must be refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("gradient"), "{error}");

    // Two steps are two different numbers, so two different jobs.
    let coarse = workflow::execute(&Ctx::new(), &job("gradient", Some(1e-2))).expect("execute");
    let fine = workflow::execute(&Ctx::new(), &job("gradient", Some(1e-3))).expect("execute");
    assert_ne!(
        coarse.run.id, fine.run.id,
        "the step must enter the identity"
    );

    // ...and an unstated step on an RHF gradient no longer means "the default
    // step". It means **analytic**, which is a different calculation: exact for
    // the energy it differentiates rather than truncated at `O(h²)`. So it must
    // NOT share the default step's identity.
    //
    // This assertion used to read `assert_eq!`, and the change is the point
    // rather than a concession. Supplying a step is now how a caller asks for
    // finite differences, so a job that supplies one and a job that does not are
    // asking for different things and get different ids.
    let analytic = workflow::execute(&Ctx::new(), &job("gradient", None)).expect("execute");
    assert_ne!(
        analytic.run.id, fine.run.id,
        "an analytic gradient and a finite-difference one are different calculations"
    );
    assert_eq!(
        analytic.gradient.as_ref().expect("a gradient block").method,
        "analytic"
    );
    assert!(
        analytic
            .gradient
            .as_ref()
            .expect("a gradient block")
            .step
            .is_none(),
        "an analytic gradient has no step, and reporting one would imply a \
         truncation error it does not have"
    );

    // Where the analytic path does *not* apply the original rule still holds:
    // an unstated step resolves to the compiled default and hashes alike. DFT
    // is the case, because the exchange-correlation term needs the derivative
    // of the grid weights and that is not implemented.
    let dft = |step: Option<f64>| {
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
                 "task":{{"prop":"gradient"{step}}},
                 "method":{{"method":"rhf","functional":"SVWN","basis":"STO-3G"}}}}"#,
            geom = serde_json::to_string(h2).expect("geometry"),
            step = step.map_or_else(String::new, |s| format!(r#","step":{s}"#)),
        );
        JobSpec::from_json(&json).expect("job document")
    };
    let implied = workflow::execute(&Ctx::new(), &dft(None)).expect("execute");
    let explicit = workflow::execute(&Ctx::new(), &dft(Some(1e-3))).expect("execute");
    assert_ne!(
        implied.run.id, explicit.run.id,
        "a functional of the density alone has an analytic gradient, grid response \
         included, so a stated step is a different calculation from none"
    );
    assert_eq!(
        implied.gradient.as_ref().expect("a gradient block").method,
        "analytic",
        "LDA on a closed shell dispatches to the analytic gradient"
    );
    assert_eq!(
        explicit.gradient.as_ref().expect("a gradient block").method,
        "finite-difference"
    );
    let worst = implied
        .gradient
        .as_ref()
        .expect("analytic")
        .components
        .iter()
        .zip(&explicit.gradient.as_ref().expect("numerical").components)
        .flat_map(|(a, n)| a.iter().zip(n.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1e-5,
        "the analytic and the finite-difference DFT gradients differ by {worst:.2e}"
    );
}

// ── integral factorization ──────────────────────────────────────────────────

/// A Cholesky threshold produces a factorization diagnostic and **no** change
/// to the energy.
///
/// The second half is the point. The factorization is reported, not applied:
/// the SCF still contracts the exact array, so the energy must be bitwise
/// identical to an unfactorized run. If it moved, the result would be carrying
/// an approximation that nothing in the budget describes.
#[test]
fn a_factorization_is_reported_without_changing_the_answer() {
    let water = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 -0.757 0.587\nH 0.0 0.757 0.587\n";
    let run = |threshold: Option<f64>| {
        let engine = threshold.map_or_else(String::new, |t| {
            format!(r#","engine":{{"cholesky_threshold":{t}}}"#)
        });
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
                 "task":{{"prop":"energy"}},
                 "method":{{"method":"RHF","basis":"STO-3G"}}{engine}}}"#,
            geom = serde_json::to_string(water).expect("geometry"),
        );
        let spec = JobSpec::from_json(&json).expect("job document");
        workflow::execute(&Ctx::new(), &spec).expect("execute")
    };

    let plain = run(None);
    assert!(
        plain.factorization.is_none(),
        "no threshold, no factorization"
    );

    let loose = run(Some(1e-4));
    let tight = run(Some(1e-10));

    for result in [&loose, &tight] {
        assert_eq!(
            result.energy.total.to_bits(),
            plain.energy.total.to_bits(),
            "the factorization is reported, not applied; the energy must not move"
        );
    }

    let (a, b) = (
        loose.factorization.expect("loose"),
        tight.factorization.expect("tight"),
    );
    assert!(
        a.rank < b.rank,
        "rank {} at 1e-4 against {} at 1e-10",
        a.rank,
        b.rank
    );
    assert!(a.residual <= 1e-4 && b.residual <= 1e-10, "{a:?} {b:?}");
    assert!(
        a.compression > b.compression,
        "a looser threshold must compress more"
    );
    assert_eq!(
        a.pairs, 49,
        "water/STO-3G has 7 basis functions, so 49 pairs"
    );
}

/// Two thresholds are two different Hamiltonians, so two different run ids.
#[test]
fn the_cholesky_threshold_is_part_of_the_identity() {
    let h2 = "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
    let spec = |engine: &str| {
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
                 "task":{{"prop":"energy"}},
                 "method":{{"method":"RHF","basis":"STO-3G"}}{engine}}}"#,
            geom = serde_json::to_string(h2).expect("geometry"),
        );
        JobSpec::from_json(&json).expect("job document")
    };
    let run = |engine: &str| {
        workflow::execute(&Ctx::new(), &spec(engine))
            .expect("execute")
            .run
            .id
    };

    let plain = run("");
    let loose = run(r#","engine":{"cholesky_threshold":1e-4}"#);
    let tight = run(r#","engine":{"cholesky_threshold":1e-8}"#);
    assert_ne!(loose, tight, "two thresholds are two Hamiltonians");
    assert_ne!(
        plain, loose,
        "factorizing is not the same job as not factorizing"
    );

    // ...and an unfactorized job's hashed document does not carry the field at
    // all, which is what `skip_serializing_if` on the spec buys.
    let hashed = |engine: &str| {
        let canonical = workflow::settings::resolve(&spec(engine))
            .expect("resolve")
            .spec;
        serde_json::to_value(&canonical).expect("canonical document")
    };
    assert!(
        hashed(r#","engine":{"cholesky_threshold":1e-4}"#)["engine"]
            .get("cholesky_threshold")
            .is_some(),
        "a requested threshold is in the document"
    );
    assert!(
        hashed("")["engine"].get("cholesky_threshold").is_none(),
        "an absent threshold must not enter the document"
    );
}

/// **The two gradient paths agree, through the workflow.**
///
/// `qemicore-scf` proves the assembly against finite differences at the library
/// level; this proves the *wiring* — that the driver dispatches to the analytic
/// path when it should, that the finite-difference path still runs when asked,
/// and that the numbers a user receives from the two agree.
///
/// A dispatch bug would leave both library paths correct and hand the user the
/// wrong one, which no test inside `qemicore-scf` can see.
#[test]
fn the_analytic_and_numerical_gradients_agree_through_the_workflow() {
    let water = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
    let job = |step: Option<f64>| {
        let json = format!(
            r#"{{"mol":{{"geom":{geom}}},
                 "task":{{"prop":"gradient"{step}}},
                 "method":{{"method":"RHF","basis":"6-31G"}}}}"#,
            geom = serde_json::to_string(water).expect("geometry"),
            step = step.map_or_else(String::new, |s| format!(r#","step":{s}"#)),
        );
        JobSpec::from_json(&json).expect("job document")
    };

    let analytic = workflow::execute(&Ctx::new(), &job(None)).expect("analytic");
    let numerical = workflow::execute(&Ctx::new(), &job(Some(1e-3))).expect("numerical");

    let a = analytic.gradient.as_ref().expect("gradient");
    let n = numerical.gradient.as_ref().expect("gradient");
    assert_eq!(a.method, "analytic");
    assert_eq!(n.method, "finite-difference");

    for (atom, (ga, gn)) in a.components.iter().zip(&n.components).enumerate() {
        for axis in 0..3 {
            assert!(
                (ga[axis] - gn[axis]).abs() < 1e-6,
                "atom {atom} axis {axis}: analytic {:.9} vs numerical {:.9}",
                ga[axis],
                gn[axis]
            );
        }
    }

    // The analytic gradient's net force is zero to machine precision, where the
    // finite-difference one is zero only to its own truncation error. That gap
    // is the honest measure of what the analytic path buys.
    for axis in 0..3 {
        assert!(
            a.net[axis].abs() < 1e-12,
            "analytic net force on axis {axis} is {:.3e}",
            a.net[axis]
        );
    }
}

/// **An open-shell gradient takes the analytic path too.**
///
/// This test asserted the opposite one commit ago, when the unrestricted
/// assembly did not exist and falling back was the honest behaviour. The
/// boundary moved rather than the rule changing: a gradient the engine can take
/// analytically now is, and what remains on the fallback is named below.
#[test]
fn an_open_shell_gradient_is_analytic() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"2\nHeH\nHe 0 0 0\nH 0 0 1.5\n","mult":2,"charge":0},
            "task":{"prop":"gradient"},
            "method":{"method":"UHF","basis":"STO-3G"}}"#,
    )
    .expect("job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    let gradient = result.gradient.as_ref().expect("gradient");
    assert_eq!(gradient.method, "analytic");
    assert!(
        gradient.step.is_none(),
        "an analytic gradient has no step to report"
    );
}

/// What still falls back, and why each one does.
///
/// Kept as one test so the list of exclusions is in a single place a reader can
/// check against the dispatch rule. Falling back rather than refusing is the
/// deliberate choice: a slower correct gradient beats no gradient.
/// An open-shell density functional dispatches analytically too, and agrees
/// with the finite difference it replaced.
#[test]
fn an_open_shell_dft_gradient_is_analytic() {
    let job = |step: Option<f64>| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\nHeH\nHe 0 0 0\nH 0 0 1.5\n","mult":2,"charge":0}},
                "task":{{"prop":"gradient"{step}}},
                "method":{{"method":"UHF","functional":"SVWN","basis":"STO-3G"}}}}"#,
            step = step.map_or_else(String::new, |s| format!(r#","step":{s}"#)),
        );
        JobSpec::from_json(&json).expect("job document")
    };
    let analytic = workflow::execute(&Ctx::new(), &job(None)).expect("execute");
    let numerical = workflow::execute(&Ctx::new(), &job(Some(1e-3))).expect("execute");
    let a = analytic.gradient.as_ref().expect("gradient");
    let n = numerical.gradient.as_ref().expect("gradient");
    assert_eq!(a.method, "analytic");
    assert_eq!(n.method, "finite-difference");
    let worst = a
        .components
        .iter()
        .zip(&n.components)
        .flat_map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-5, "analytic and numerical differ by {worst:.2e}");
}

#[test]
fn the_remaining_cases_fall_back_to_finite_differences() {
    let h2 = "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
    let cases = [
        // Fitted ROHF must differentiate the fitted energy, not silently use
        // the exact native shared-orbital assembly.
        (
            r#""method":{"method":"ROHF","basis":"STO-3G"},"engine":{"fock":"df"}"#,
            3,
            "a fitted restricted open-shell reference",
        ),
    ];
    for (method, mult, why) in cases {
        let json = format!(
            r#"{{"mol":{{"geom":{geom},"mult":{mult}}},
                 "task":{{"prop":"gradient"}},{method}}}"#,
            geom = serde_json::to_string(h2).expect("geometry"),
        );
        let spec = JobSpec::from_json(&json).expect("job document");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        let gradient = result.gradient.as_ref().expect("gradient");
        assert_eq!(
            gradient.method, "finite-difference",
            "{why} has no analytic path yet"
        );
        assert!(gradient.step.is_some(), "{why}: a step sets the accuracy");
    }
}
