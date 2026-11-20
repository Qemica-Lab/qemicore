//! The static dipole polarizability by finite field.
//!
//! The first property in this engine that is a *response*: no single
//! calculation produces it, and what has to be checked is therefore the
//! derivative rather than a number. The sharpest test here needs no literature
//! at all — the same quantity is computed a second time from the **energy**,
//! `α_ii = −∂²E/∂F_i²`, which shares only the SCF with the dipole route.

use std::path::PathBuf;
use std::process::Command;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_mol::io::Format;
use qemicore_props::polarizability::{DEFAULT_FIELD, finite_field};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const NEON: &str = "1\nNe\nNe 0 0 0\n";

fn molecule(xyz: &str) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, 0, 1).expect("molecule")
}

/// A converged RHF run in a uniform field, returning its energy and dipole.
fn in_field(mol: &Molecule, basis: &BasisSet, field: [f64; 3]) -> (f64, [f64; 3]) {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let settings = ScfSettings {
        electric_field: field,
        ..ScfSettings::default()
    };
    let scf = rhf::run(&ctx, mol, basis, &engine, settings).expect("rhf");
    let dipole = qemicore_props::dipole(&ctx, &engine, mol, basis, &scf.density).expect("dipole");
    (scf.energy_total, dipole.au)
}

/// **The dipole route and the energy route differ by exactly their truncation.**
///
/// `α_ii = ∂μ_i/∂F_i` and `α_ii = −∂²E/∂F_i²` are the same number, and the two
/// are computed here by paths that share only the SCF: one differences a
/// *first* derivative the density produces, the other a *second* derivative of
/// a scalar the density never touches. An error in the applied field's sign, in
/// the nuclear term `−F·μ_nuc`, or in a factor of two moves one and not the
/// other.
///
/// They do not agree to machine precision, and asserting that they nearly do
/// would be the weaker test. Expanding both in the field,
///
/// ```text
/// [μ(F) − μ(−F)] / 2F        = α + (1/6) γ F²
/// −[E(F) − 2E₀ + E(−F)] / F² = α + (1/12) γ F²
/// ```
///
/// so the two differ by `(1/12) γ F²` — a *known* quantity with a *known* order,
/// not noise. What is asserted is therefore that the gap **scales as `F²`**:
/// doubling the field must quadruple it. That identifies the residual as the
/// second hyperpolarizability rather than as a defect, and it is a statement no
/// tolerance chosen to make a test pass could imitate.
///
/// Only axes whose gap is large enough to measure are used. `γ_xx` is small for
/// water in this frame, so that axis's gap sits at the SCF's own noise floor and
/// its ratio means nothing; the test requires that at least one axis was
/// measurable rather than passing vacuously when none is.
#[test]
fn the_two_routes_differ_by_their_truncation_and_it_scales() {
    const FIELD: f64 = 4e-3;
    // Above this the gap is the hyperpolarizability; below it, the SCF's own
    // convergence divided by `F²`.
    const MEASURABLE: f64 = 1e-5;

    let mol = molecule(WATER);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let (zero, _) = in_field(&mol, &basis, [0.0; 3]);

    // The gap between the routes, per axis, at one field.
    let gaps = |field: f64| -> [f64; 3] {
        let mut out = [0.0; 3];
        for (axis, gap) in out.iter_mut().enumerate() {
            let mut plus = [0.0; 3];
            let mut minus = [0.0; 3];
            plus[axis] = field;
            minus[axis] = -field;
            let (e_up, mu_up) = in_field(&mol, &basis, plus);
            let (e_down, mu_down) = in_field(&mol, &basis, minus);
            let from_dipole = (mu_up[axis] - mu_down[axis]) / (2.0 * field);
            // E(F) = E₀ − μ·F − ½ F·α·F, so the second difference is −α.
            let from_energy = -(e_up - 2.0 * zero + e_down) / (field * field);
            assert!(
                (from_energy - from_dipole).abs() < 1e-3 * from_dipole.abs().max(1.0),
                "axis {axis} at F={field:.0e}: energy route {from_energy:.9} against \
                 dipole route {from_dipole:.9} — too far apart to be a truncation"
            );
            *gap = from_energy - from_dipole;
        }
        out
    };

    let small = gaps(FIELD);
    let large = gaps(2.0 * FIELD);

    let mut measured = 0;
    for axis in 0..3 {
        if large[axis].abs() < MEASURABLE {
            continue;
        }
        measured += 1;
        let ratio = large[axis] / small[axis];
        assert!(
            (3.6..4.4).contains(&ratio),
            "axis {axis}: the gap between the routes is {:.3e} at F and {:.3e} at 2F, \
             a ratio of {ratio:.3} where an O(F²) truncation demands 4",
            small[axis],
            large[axis]
        );
        eprintln!(
            "axis {axis}: gap {:.3e} -> {:.3e}, ratio {ratio:.3}",
            small[axis], large[axis]
        );
    }
    assert!(
        measured >= 2,
        "no axis had a gap large enough to measure, so this test proved nothing"
    );
}

/// **A field of zero changes nothing.**
///
/// The whole perturbation is additive and vanishes at zero field, so every job
/// that never asks for one must produce exactly the number it produced before
/// the field existed — bitwise, not nearly. This is the compatibility rule the
/// run id depends on.
#[test]
#[expect(
    clippy::float_cmp,
    reason = "the unperturbed path must be the same number, not a nearby one; a \
              tolerance would pass on a field term that leaked into every job"
)]
fn a_zero_field_is_the_unperturbed_calculation() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = molecule(WATER);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let plain = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    let (energy, _) = in_field(&mol, &basis, [0.0; 3]);
    assert_eq!(plain.energy_total, energy);
}

/// **Symmetry the calculation never sees.**
///
/// Water is `C₂ᵥ` with the molecular plane `x = 0` here, so `α` is diagonal in
/// this frame; nothing in the finite-field driver knows that, since it applies
/// three independent fields and never consults a point group. A neon atom is
/// spherical, so its tensor is isotropic and its anisotropy zero — again with
/// no symmetry imposed anywhere.
///
/// A polarizability is also **positive definite**: applying a field along any
/// direction must lower the energy, so every diagonal element is positive. That
/// is the check a sign error fails first.
#[test]
fn symmetry_and_positivity_hold_without_being_imposed() {
    let water = molecule(WATER);
    let basis = BasisSet::build("cc-pVDZ", &water).expect("basis");
    let alpha = finite_field(DEFAULT_FIELD, &|f| Ok(in_field(&water, &basis, f).1))
        .expect("polarizability");
    let t = alpha.tensor_au;
    for (k, row) in t.iter().enumerate() {
        assert!(row[k] > 0.0, "α_{k}{k} = {} is not positive", row[k]);
    }
    let off = t[0][1].abs().max(t[0][2].abs()).max(t[1][2].abs());
    assert!(
        off < 1e-8 * alpha.isotropic(),
        "water is C2v in this frame and α must be diagonal; largest off-diagonal {off:.2e}"
    );
    assert!(
        alpha.asymmetry < 1e-8,
        "α is a second derivative and must be symmetric; asymmetry {:.2e}",
        alpha.asymmetry
    );
    assert!(
        alpha.anisotropy() > 1.0,
        "water is not a spherical top and must have an anisotropy"
    );
    eprintln!(
        "water RHF/cc-pVDZ  mean {:.4} a.u., anisotropy {:.4}",
        alpha.isotropic(),
        alpha.anisotropy()
    );

    let neon = molecule(NEON);
    let neon_basis = BasisSet::build("cc-pVDZ", &neon).expect("basis");
    let sphere = finite_field(DEFAULT_FIELD, &|f| Ok(in_field(&neon, &neon_basis, f).1))
        .expect("polarizability");
    assert!(
        sphere.anisotropy() < 1e-8 * sphere.isotropic(),
        "a neon atom is spherical: anisotropy {:.2e} against a mean of {:.4}",
        sphere.anisotropy(),
        sphere.isotropic()
    );
    assert!(sphere.isotropic() > 0.0);
    eprintln!("neon RHF/cc-pVDZ  mean {:.4} a.u.", sphere.isotropic());
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn request(prop: &str, extra: &str) -> String {
    format!(
        "{{\"mol\":{{\"geom\":\"H 0 0 0\\nH 0 0 0.74\\n\"}},\
          \"method\":{{\"method\":\"RHF\",\"basis\":\"STO-3G\"}},\
          \"task\":{{\"prop\":\"{prop}\"}}{extra}}}"
    )
}

/// **Reachable, and the field is inside the job's identity.**
///
/// The rule: implemented but not callable is partial, not shipped. The field
/// is part of the run id for the same reason a Hessian's displacement is — the
/// truncation is `O(F²)`, so two polarizabilities at different fields are
/// different numbers and must not share an id — and it is *refused* on a job it
/// does not apply to, because a setting accepted and discarded is worse than
/// one rejected.
#[test]
fn the_job_spec_reaches_it_and_the_field_is_identity() {
    let ctx = Ctx::new();
    let default = JobSpec::from_json(&request("polarizability", "")).expect("spec");
    let result = qemicore::workflow::execute(&ctx, &default).expect("run");
    let block = result.polarizability.expect("a polarizability block");
    assert!((block.field_au - DEFAULT_FIELD).abs() < 1e-15);
    assert!(block.isotropic_au > 0.0);
    assert!(block.asymmetry < 1e-8);
    // H₂ along z: the response along the bond exceeds the response across it.
    assert!(
        block.au[2][2] > block.au[0][0],
        "H2 polarizes more easily along its bond: {:?}",
        block.au
    );
    // This job's STO-3G basis is unaugmented; the warning names the limit
    // and suggests the embedded diffuse set.
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "BASIS_NOT_DIFFUSE"),
        "an unaugmented basis must warn: {:?}",
        result.warnings
    );

    let other = JobSpec::from_json(&request("polarizability", ",\"engine\":{\"field\":0.004}"))
        .expect("spec");
    let moved = qemicore::workflow::execute(&ctx, &other).expect("run");
    assert_ne!(
        moved.run.id, result.run.id,
        "two fields are two calculations and must not share a run id"
    );
    assert!((moved.polarizability.expect("block").field_au - 0.004).abs() < 1e-15);

    // The same field on a job it does not apply to is refused, not ignored.
    let misplaced =
        JobSpec::from_json(&request("energy", ",\"engine\":{\"field\":0.004}")).expect("spec");
    let refused = qemicore::workflow::execute(&ctx, &misplaced).expect_err("must refuse");
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert!(refused.to_string().contains("polarizability"), "{refused}");
}

/// The command line reaches it from outside the checkout with no executable
/// search path, and the report says what it computed. Embedded data only.
#[test]
fn the_command_line_reaches_it() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join("qemicore-polarizability-test");
    std::fs::create_dir_all(&dir).expect("dir");
    let job = dir.join("job.json");
    let out = dir.join("result.json");
    let report = dir.join("report.md");
    std::fs::write(
        &job,
        request("polarizability", ",\"engine\":{\"response\":\"analytic\"}")
            .replace("STO-3G", "aug-cc-pVDZ"),
    )
    .expect("write");

    let run = Command::new(&bin)
        .current_dir(&dir)
        .env("PATH", "")
        .env_remove("PYTHONPATH")
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .args(["--report".as_ref(), report.as_os_str()])
        .output()
        .expect("run");
    assert!(
        run.status.success() || run.status.code() == Some(0),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&out).expect("result")).expect("json");
    assert_eq!(document["polarizability"]["method"], "analytic");
    assert!(
        !document["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|warning| warning["code"] == "BASIS_NOT_DIFFUSE")
    );
    assert!(
        document["polarizability"]["isotropic_au"]
            .as_f64()
            .expect("mean")
            > 0.0
    );
    let rendered = std::fs::read_to_string(&report).expect("report");
    assert!(
        rendered.contains("Static polarizability"),
        "the report must say what it computed: {rendered}"
    );
    for path in [&job, &out, &report] {
        let _ = std::fs::remove_file(path);
    }
}
