//! Plane-wave DFT on a periodic cell through the job layer.
//!
//! The engine is validated where it lives, in `qemicore-pw`. What is held
//! here is the wiring: that a `JobSpec` with a `[cell]` block and
//! `method.method = "PW-DFT"` reaches the engine with the crystal, the
//! functional and the settings the job describes; that the numbers the engine
//! returns are the numbers the result, its JSON and its report carry; that
//! every control is in the run id; and that every request the engine cannot
//! answer is refused in words that say so, the same from `execute`, `plan`
//! and the identity-bearing document.
//!
//! # The references
//!
//! - **Direct.** Each engine function called here on the crystal the job's
//!   own text parses to, with settings written out by hand, must return the
//!   job's numbers to the bit: the job layer adds nothing and loses nothing.
//! - **Symmetry.** The forces on the two atoms of ideal diamond-structure
//!   silicon vanish, whatever the basis.
//! - **Counting.** A density of states integrated to the middle of the gap
//!   holds the electrons of the cell.
//! - **The engine's ladder.** The rungs a job with a target records are, to
//!   the bit, those of `qemicore_pw::ladder::run` on the sequence it ran.
//! - **Recorded identities.** The run ids of point-charge jobs pinned in the
//!   periodic tests before this engine existed.
//!
//! Everything runs far below the pseudopotentials' cutoff hints so that it
//! finishes in seconds in debug; no number here is a converged one.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::PlaneWaveLadderAxis;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore::workflow::periodic::plane_wave as door;
use qemicore::workflow::store::{ResultStore, SqliteStore, Verification, execute_cached};
use qemicore_dft::functional::{lda::Svwn, pbe::Pbe};
use qemicore_pbc::{Crystal, kpoints::Centering, poscar};
use qemicore_pw::{
    bands::{self, Bravais},
    dos, forces, ladder,
    occupations::Occupations,
    scf::{self, Settings, Spin, Symmetry},
    stress,
};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";
/// The same cell with the second atom displaced.
const SILICON_DISPLACED: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.27 0.24 0.25\n";
/// Face-centred-cubic aluminium.
const ALUMINIUM: &str = "Al\n1.0\n0 2.01 2.01\n2.01 0 2.01\n2.01 2.01 0\nAl\n1\nDirect\n0 0 0\n";
/// One hydrogen atom in a cubic box of 3.7 Å.
const HYDROGEN: &str = "H\n1.0\n3.7 0 0\n0 3.7 0\n0 0 3.7\nH\n1\nDirect\n0.5 0.5 0.5\n";
/// Rock salt as the periodic tests write it, for the point-charge path.
const SALT: &str = "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

/// A plane-wave job on `geom` with the given `cell.plane_wave` block.
fn job(geom: &str, functional: &str, plane_wave: &Value) -> Value {
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": functional},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave}
    })
}

/// Silicon at `cutoff` Ha on a Γ-centred 2×2×2 mesh reduced by the space group.
fn silicon(cutoff: f64) -> Value {
    job(
        SILICON,
        "PBE",
        &json!({
            "cutoff_ha": cutoff,
            "kmesh": {"divisions": [2, 2, 2]},
            "allow_low_cutoff": true,
            "extra_bands": 1,
            "symmetry": "space_group"
        }),
    )
}

/// The engine settings [`silicon`] stands for.
fn silicon_settings(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 1;
    settings.symmetry = Symmetry::SpaceGroup;
    settings
}

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

fn run(document: &Value) -> CalcResult {
    workflow::execute(&Ctx::new(), &spec(document)).expect("a result")
}

/// The silicon energy job at 5 Ha, run once.
fn silicon_energy() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&silicon(5.0)))
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// The refusal of `document` from the run, the plan and the identity-bearing
/// document: one error, in the same words, before a run id exists.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    assert_eq!(ran.code(), planned.code());
    ran
}

/// `document` with the value at a JSON pointer set, creating the objects on
/// the way.
fn with(document: &Value, pointer: &str, value: Value) -> Value {
    let mut out = document.clone();
    let mut at = &mut out;
    let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
    for part in &parts[..parts.len() - 1] {
        if at.get(*part).is_none() {
            at[*part] = json!({});
        }
        at = at.get_mut(*part).expect("an object");
    }
    at[parts[parts.len() - 1]] = value;
    out
}

/// **A silicon energy job is `scf::run`, to the bit**: the total and every
/// term of its decomposition, the Fermi level, the k points with their
/// weights, and every eigenvalue and occupation.
#[test]
fn a_silicon_energy_job_is_the_direct_engine_call_bit_for_bit() {
    let result = silicon_energy();
    let ctx = Ctx::new();
    let direct = scf::run(&ctx, &crystal(&ctx, SILICON), &Pbe, &silicon_settings(5.0))
        .expect("the direct ground state");
    assert!(direct.converged);
    let block = result.plane_wave.as_ref().expect("the plane-wave block");
    let e = &block.energies;
    let d = &direct.energies;
    assert_eq!(
        bits(&[
            e.kinetic,
            e.local,
            e.alpha_z,
            e.nonlocal,
            e.hartree,
            e.xc,
            e.ewald,
            e.entropy,
            e.hubbard,
            e.dipole,
            e.total,
            e.free,
            e.zero_width,
            e.harris_foulkes
        ]),
        bits(&[
            d.kinetic,
            d.local,
            d.alpha_z,
            d.nonlocal,
            d.hartree,
            d.xc,
            d.ewald,
            d.entropy,
            d.hubbard,
            d.dipole,
            d.total,
            d.free,
            d.zero_width,
            d.harris_foulkes
        ])
    );
    // Fixed occupations: the reported energy is the internal energy.
    assert_eq!(block.reported, "total");
    assert_eq!(result.energy.total.to_bits(), d.total.to_bits());
    assert_eq!(result.energy.scf.to_bits(), d.total.to_bits());
    assert!(result.energy.nuclear.is_nan());
    assert_eq!(bits(&block.fermi_levels_ha), bits(&direct.fermi_levels));
    assert_eq!(block.kpoints.len(), direct.kpoints.len());
    for (reported, computed) in block.kpoints.iter().zip(&direct.kpoints) {
        assert_eq!(reported.fractional, computed.fractional);
        assert_eq!(reported.weight.to_bits(), computed.weight.to_bits());
        assert_eq!(
            reported.eigenvalues_ha.as_ref().expect("eigenvalues"),
            &computed.eigenvalues
        );
        assert_eq!(
            reported.occupations.as_ref().expect("occupations"),
            &computed.occupations
        );
    }
    let weight: f64 = block.kpoints.iter().map(|k| k.weight).sum();
    assert!((weight - 1.0).abs() < 1e-12);
    assert_eq!(block.electrons, 8.0);
    assert_eq!(block.bands, 5);
    assert_eq!(block.spin_channels, 1);
    assert_eq!(block.history.cycles, direct.history.len());
    assert_eq!(block.warnings, direct.warnings);
    assert!(block.magnetisation.is_none());

    // Silicon is an insulator with an indirect gap on this mesh, too.
    let [gap] = block.gaps.as_slice() else {
        panic!("one gap for one spin channel: {:?}", block.gap_note)
    };
    assert!(!gap.metallic && gap.indirect && gap.occupied == 4);
    assert!(gap.indirect_ha > 0.0 && gap.direct_ha > gap.indirect_ha);
    assert_eq!(result.diag.homo, Some(gap.valence_maximum_ha));
    assert_eq!(result.diag.lumo, Some(gap.conduction_minimum_ha));

    // What the result says of itself.
    assert_eq!(result.run.engine, door::ENGINE);
    assert_eq!(result.formula, "Si2");
    assert!(result.diag.converged);
    // Below the pseudopotential's low hint, accepted with a warning.
    assert_eq!(result.status, Status::Warn);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_LOW_CUTOFF")
    );
    // Nothing was measured, so nothing is claimed: no term, no total.
    assert!(result.unc.terms.is_empty());
    assert_eq!(
        result.unc.omitted,
        [door::PSEUDOPOTENTIAL_OMISSION, door::CONVERGENCE_OMISSION]
    );
    assert!(result.unc.total().1.is_nan());

    // The document survives its own JSON, and the report names what ran.
    let text = result.to_json().expect("json");
    let read = CalcResult::from_json(&text).expect("read back");
    assert_eq!(read.plane_wave, result.plane_wave);
    assert_eq!(read.to_json().expect("json again"), text);
    let report = qemicore::common::report::markdown::render(result).expect("a report");
    for expected in [
        "## Plane-wave DFT",
        "**E** is `energies.total`",
        "indirect gap",
        "| Si | `4` | PBE | 14, 18, 24 |",
        "PLANE_WAVE_LOW_CUTOFF",
        "Unestimated contributions: pseudopotential error",
    ] {
        assert!(report.contains(expected), "{expected}\n{report}");
    }
    assert!(!report.contains("Explicit point-charge energy only"));
}

/// **A metal with smearing**: aluminium with the LDA and Gaussian smearing is
/// the direct call to the bit, and the energy it reports is the free energy,
/// with the internal energy and the σ → 0 estimate beside it.
#[test]
fn a_smeared_aluminium_job_reports_the_free_energy_of_the_direct_call() {
    let document = job(
        ALUMINIUM,
        "LDA",
        &json!({
            "cutoff_ha": 4.0,
            "kmesh": {"divisions": [3, 3, 3]},
            "occupations": {"kind": "gaussian", "width_ha": 0.02},
            "allow_low_cutoff": true,
            "extra_bands": 5,
            "symmetry": "space_group"
        }),
    );
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let ctx = Ctx::new();
    let mut settings = Settings::new(Energy::hartree(4.0), [3, 3, 3]);
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    settings.allow_low_cutoff = true;
    settings.extra_bands = 5;
    settings.symmetry = Symmetry::SpaceGroup;
    let direct =
        scf::run(&ctx, &crystal(&ctx, ALUMINIUM), &Svwn, &settings).expect("the direct state");
    assert!(direct.converged);
    let block = result.plane_wave.as_ref().expect("the block");
    assert_eq!(block.functional, "SVWN");
    assert_eq!(block.reported, "free");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energies.free.to_bits()
    );
    assert_eq!(
        block.energies.total.to_bits(),
        direct.energies.total.to_bits()
    );
    assert_eq!(
        block.energies.entropy.to_bits(),
        direct.energies.entropy.to_bits()
    );
    // The σ → 0 estimate of Gaussian smearing is the mean of E and F.
    let estimate = 0.5 * (direct.energies.total + direct.energies.free);
    assert!((block.energies.zero_width - estimate).abs() < 1e-14);
    assert!(block.energies.entropy < 0.0);
    assert_eq!(bits(&block.fermi_levels_ha), bits(&direct.fermi_levels));
    assert_eq!(block.electrons, 3.0);
    // Smearing decides no gap, and the block says so instead of guessing.
    assert!(block.gaps.is_empty());
    assert!(
        block
            .gap_note
            .as_ref()
            .expect("a note")
            .contains("smearing")
    );
    assert!(result.diag.homo.is_none());
    // The pseudopotential is a PBE one: the engine says so, and the job repeats it.
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_FUNCTIONAL_MISMATCH")
    );
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("**E** is `energies.free`"), "{report}");
}

/// **A spin-polarised atom in a box**: two spin channels, a fixed moment of
/// one Bohr magneton, and the direct call's numbers to the bit. A Hubbard
/// term on the same atom has forces and no stress, and the job records the
/// engine's own refusal.
#[test]
fn a_polarised_hydrogen_job_is_the_direct_call_and_a_hubbard_term_has_no_stress() {
    let controls = json!({
        "cutoff_ha": 4.0,
        "kmesh": {"divisions": [1, 1, 1]},
        "spin": {"polarised": true, "fixed_moment": 1.0},
        "allow_low_cutoff": true,
        "extra_bands": 1
    });
    let document = job(HYDROGEN, "PBE", &controls);
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let ctx = Ctx::new();
    let atom = crystal(&ctx, HYDROGEN);
    let mut settings = Settings::new(Energy::hartree(4.0), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 1;
    settings.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    let direct = scf::run(&ctx, &atom, &Pbe, &settings).expect("the direct state");
    assert!(direct.converged);
    let block = result.plane_wave.as_ref().expect("the block");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energies.total.to_bits()
    );
    assert_eq!(block.spin_channels, 2);
    let moment = block.magnetisation.expect("a magnetisation");
    assert_eq!(
        moment.total.to_bits(),
        direct.magnetisation.unwrap().0.to_bits()
    );
    assert!((moment.total - 1.0).abs() < 1e-9 && (moment.absolute - 1.0).abs() < 1e-9);
    assert_eq!(bits(&block.fermi_levels_ha), bits(&direct.fermi_levels));
    assert_eq!(block.fermi_levels_ha.len(), 2);
    assert_eq!(
        block.kpoints[0].eigenvalues_ha.as_ref().unwrap(),
        &direct.kpoints[0].eigenvalues
    );
    // The canonical document spells the starting moment the engine was given.
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    let spin = canonical.cell.unwrap().plane_wave.unwrap().spin.unwrap();
    assert_eq!(spin.initial_moment, Some(1.0));

    // DFT+U on the 1s shell: forces, and the engine's refusal of a stress.
    let mut hubbard = with(
        &document,
        "/cell/plane_wave/hubbard",
        json!([{"element": "H", "shell": "1s", "u_ha": 0.1}]),
    );
    hubbard["task"] = json!({"prop": "gradient"});
    let result = run(&hubbard);
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let mut with_u = settings;
    with_u.hubbard[0] = Some(qemicore_pw::hubbard::Shell {
        z: 1,
        n: 1,
        l: 0,
        u: 0.1,
    });
    let ground = scf::run(&ctx, &atom, &Pbe, &with_u).expect("the direct state");
    assert_eq!(
        result.energy.total.to_bits(),
        ground.energies.total.to_bits()
    );
    assert_eq!(
        block.energies.hubbard.to_bits(),
        ground.energies.hubbard.to_bits()
    );
    assert_eq!(block.hubbard.len(), 1);
    assert_eq!(
        block.forces.as_ref().expect("forces").total,
        forces::run(&ctx, &ground).expect("direct forces").total
    );
    let refusal = stress::run(&ctx, &Pbe, &ground).expect_err("no stress with U");
    assert!(block.stress.is_none());
    assert_eq!(
        block.stress_refusal.as_deref(),
        Some(refusal.to_string().as_str())
    );
    assert!(refusal.to_string().contains("Hubbard"));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_STRESS_UNAVAILABLE")
    );
}

/// **Forces and stress** are `forces::run` and `stress::run` on the job's own
/// ground state, to the bit; `gradient` is the forces' negative; the stress
/// is reported in GPa beside Hartree/Bohr³; and on the ideal diamond
/// structure the forces vanish by symmetry.
#[test]
fn a_gradient_job_is_the_engine_forces_and_stress_and_vanishes_by_symmetry() {
    let ctx = Ctx::new();
    for (geometry, symmetric) in [(SILICON, true), (SILICON_DISPLACED, false)] {
        let mut document = silicon(3.0);
        document["mol"]["geom"] = json!(geometry);
        document["task"] = json!({"prop": "gradient"});
        let result = run(&document);
        assert!(result.error.is_none(), "{:?}", result.error);
        let ground = scf::run(&ctx, &crystal(&ctx, geometry), &Pbe, &silicon_settings(3.0))
            .expect("the direct state");
        let direct_forces = forces::run(&ctx, &ground).expect("direct forces");
        let direct_stress = stress::run(&ctx, &Pbe, &ground).expect("direct stress");
        let block = result.plane_wave.as_ref().expect("the block");
        let reported = block.forces.as_ref().expect("forces");
        assert_eq!(reported.total, direct_forces.total);
        assert_eq!(reported.local, direct_forces.local);
        assert_eq!(reported.nonlocal, direct_forces.nonlocal);
        assert_eq!(reported.core, direct_forces.core);
        assert_eq!(reported.ewald, direct_forces.ewald);
        assert_eq!(reported.net, direct_forces.net);
        let gradient = result.gradient.as_ref().expect("the gradient block");
        assert_eq!(gradient.method, "analytic");
        assert!(gradient.step.is_none());
        for (g, f) in gradient.components.iter().zip(&direct_forces.total) {
            assert_eq!(*g, f.map(|x| -x));
        }
        let stress = block.stress.as_ref().expect("a bulk cell has a stress");
        assert!(block.stress_refusal.is_none());
        assert_eq!(stress.total_ha_per_bohr3, direct_stress.total);
        assert_eq!(stress.kinetic, direct_stress.kinetic);
        assert_eq!(stress.ewald, direct_stress.ewald);
        assert_eq!(
            stress.pressure_ha_per_bohr3.to_bits(),
            direct_stress.pressure.to_bits()
        );
        // 1 Eh/a0³ = 29 421.02 GPa (CODATA 2018: Eh = 4.359 744 722 e-18 J,
        // a0 = 5.291 772 109 e-11 m).
        let gpa = 4.359_744_722_207_1e-18 / 5.291_772_109_03e-11_f64.powi(3) * 1e-9;
        assert!((gpa - 29_421.015_7).abs() < 1e-3);
        assert!((stress.pressure_gpa - direct_stress.pressure * gpa).abs() < 1e-9);
        assert!(
            (stress.total_gpa[0][1] - direct_stress.total[0][1] * gpa).abs() < 1e-9,
            "{:?}",
            stress.total_gpa
        );
        let largest = gradient.max_component;
        if symmetric {
            // Both atoms are inversion-related centres of the T_d site group.
            assert!(largest < 1e-8, "forces on ideal diamond: {largest}");
        } else {
            assert!(largest > 1e-3, "forces after a displacement: {largest}");
        }
        // The budget is about the energy, and says so.
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|o| o == door::PROPERTY_OMISSION)
        );
        let report = qemicore::common::report::markdown::render(&result).expect("a report");
        assert!(report.contains("### Forces") && report.contains("### Stress"));
    }
}

/// **Bands** are `bands::run` on the standard fcc path, to the bit, with the
/// special points labelled where they are; silicon's gap over the path is
/// indirect, from Γ towards X. A path of another lattice is refused in the
/// engine's words by the run, the plan and the canonical document alike.
#[test]
fn a_band_job_is_the_engine_call_on_the_standard_path_with_an_indirect_gap() {
    let mut document = silicon(5.0);
    document["task"] = json!({"prop": "bands"});
    document["cell"]["bands"] = json!({"standard_path": "fcc", "subdivisions": 2, "bands": 6});
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let ctx = Ctx::new();
    let silicon_crystal = crystal(&ctx, SILICON);
    let ground =
        scf::run(&ctx, &silicon_crystal, &Pbe, &silicon_settings(5.0)).expect("the direct state");
    let path = bands::path(silicon_crystal.lattice(), Bravais::FaceCentredCubic, 2)
        .expect("the standard path");
    let direct = bands::run(&ctx, &ground, &path, 6).expect("direct bands");
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.band_structure.as_ref().expect("the band structure");
    assert_eq!(reported.kpoints, path);
    assert_eq!(reported.eigenvalues_ha, direct.eigenvalues);
    assert_eq!(reported.distance_per_bohr, direct.distance);
    assert_eq!(
        reported.largest_residual_ha.to_bits(),
        direct.largest_residual.to_bits()
    );
    assert_eq!(reported.standard_path.as_deref(), Some("fcc"));
    // Γ X W K Γ L U W L K, then U X: every label sits on its own point.
    let points = bands::special_points(silicon_crystal.lattice(), Bravais::FaceCentredCubic)
        .expect("special points");
    assert_eq!(reported.labels.len(), 12);
    for label in &reported.labels {
        let expected = points
            .iter()
            .find(|(name, _)| *name == label.label)
            .expect("a tabulated point")
            .1;
        assert_eq!(reported.kpoints[label.index], expected, "{}", label.label);
    }
    assert_eq!(reported.labels[0].label, "Γ");
    assert_eq!(
        (reported.labels[1].label.as_str(), reported.labels[1].index),
        ("X", 2)
    );
    // The gap over the path, from the engine's own function.
    let levels: Vec<Vec<f64>> = direct.eigenvalues.iter().map(|k| k[0].clone()).collect();
    let gap = bands::gap(&levels, 4).expect("a gap");
    let [reported_gap] = reported.gaps.as_slice() else {
        panic!("one gap: {:?}", reported.gap_note)
    };
    assert_eq!(reported_gap.indirect_ha.to_bits(), gap.indirect.to_bits());
    assert_eq!(reported_gap.direct_ha.to_bits(), gap.direct.0.to_bits());
    assert!(reported_gap.indirect && !reported_gap.metallic);
    let gamma: Vec<usize> = reported
        .labels
        .iter()
        .filter(|l| l.label == "Γ")
        .map(|l| l.index)
        .collect();
    assert!(
        gamma.contains(&reported_gap.valence_kpoint),
        "the valence maximum is at Γ"
    );
    assert!(!gamma.contains(&reported_gap.conduction_kpoint));
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("### Band structure") && report.contains("X at `2`"));

    // Caller-supplied points are used as written.
    let mut supplied = document.clone();
    supplied["cell"]["bands"] = json!({"kpoints": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]], "bands": 5});
    let canonical = workflow::settings::canonical_spec(&spec(&supplied)).expect("canonical");
    let path = canonical.cell.unwrap().bands.unwrap();
    assert_eq!(path.kpoints.unwrap().len(), 2);
    assert!(path.standard_path.is_none() && path.subdivisions.is_none());

    // The fcc lattice is not in the cubic setting: the engine's refusal.
    let mut cubic = document.clone();
    cubic["cell"]["bands"]["standard_path"] = json!("cubic");
    let error = refused(&cubic);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("standard primitive setting"),
        "{error}"
    );
}

/// **A density of states** is `dos::run` on the self-consistent mesh, to the
/// bit, and integrated to the middle of the gap it holds the eight valence
/// electrons of the cell.
#[test]
fn a_dos_job_is_the_engine_call_and_integrates_to_the_electron_count() {
    let energy = silicon_energy();
    let gap = energy.plane_wave.as_ref().unwrap().gaps[0];
    let middle = 0.5 * (gap.valence_maximum_ha + gap.conduction_minimum_ha);
    let lowest = energy
        .plane_wave
        .as_ref()
        .unwrap()
        .kpoints
        .iter()
        .flat_map(|k| k.eigenvalues_ha.as_ref().unwrap()[0].clone())
        .fold(f64::INFINITY, f64::min);
    let width = 0.002;
    let window = [lowest - 0.05, middle];
    let mut document = silicon(5.0);
    document["task"] = json!({"prop": "dos"});
    document["cell"]["dos"] = json!({"width_ha": width, "window_ha": window, "points": 201});
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let ctx = Ctx::new();
    let ground = scf::run(&ctx, &crystal(&ctx, SILICON), &Pbe, &silicon_settings(5.0))
        .expect("the direct state");
    let levels: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    let weights: Vec<f64> = ground.kpoints.iter().map(|k| k.weight).collect();
    let direct =
        dos::run(&ctx, &levels, &weights, width, (window[0], window[1]), 201).expect("direct");
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.dos.as_ref().expect("the density of states");
    assert_eq!(reported.energies_ha, direct.energies);
    assert_eq!(reported.density_per_ha, direct.density);
    assert_eq!(reported.integrated, direct.integrated);
    assert_eq!(reported.window_ha, window);
    // The gap is many widths wide, so the count at its middle is the
    // electron count: four doubly occupied bands at every k point.
    assert!((gap.conduction_minimum_ha - gap.valence_maximum_ha) / width > 10.0);
    assert!(
        (reported.integrated_at_top[0] - 8.0).abs() < 1e-9,
        "{:?}",
        reported.integrated_at_top
    );
    assert_eq!(reported.electrons, 8.0);
    assert_eq!(reported.states, 10.0);

    // The automatic window spans every computed level and counts every state.
    let mut automatic = document.clone();
    automatic["cell"]["dos"] = json!({"width_ha": 0.01});
    let canonical = workflow::settings::canonical_spec(&spec(&automatic)).expect("canonical");
    let controls = canonical.cell.unwrap().dos.unwrap();
    assert_eq!(controls.margin_widths, Some(door::DEFAULT_DOS_MARGIN));
    assert_eq!(controls.points, Some(door::DEFAULT_DOS_POINTS));
    assert!(controls.window_ha.is_none());
}

/// A cheap ladder: Γ only at 3 Ha, one more cutoff, one denser mesh.
fn ladder_job(target: &str, ladder: &Value) -> Value {
    let mut document = job(
        SILICON,
        "PBE",
        &json!({
            "cutoff_ha": 3.0,
            "kmesh": {"divisions": [1, 1, 1]},
            "allow_low_cutoff": true,
            "extra_bands": 1
        }),
    );
    document["task"] = json!({"prop": "energy", "target": target});
    document["cell"]["ladder"] = ladder.clone();
    document
}

/// **The accuracy contract of a cell.** A loose target is met by
/// measurement: the rungs are those of `ladder::run` on the sequence the job
/// ran, to the bit; the last cutoff step and the last mesh step are the
/// budget's measured terms; and the pseudopotential error is listed as
/// omitted, so no total is claimed.
#[test]
fn a_ladder_job_climbs_by_measurement_and_attaches_its_measured_terms() {
    let controls =
        json!({"cutoff_factor": 1.5, "mesh_step": 1, "max_cutoff_rungs": 3, "max_mesh_rungs": 3});
    let document = ladder_job("100000 meV/atom", &controls);
    let planned = workflow::plan(&spec(&document), u64::MAX).expect("a plan");
    // The plan lists the whole sequence before anything runs.
    for rung in [
        "(3 Ha, 1×1×1)",
        "(4.5 Ha, 1×1×1)",
        "(6.75 Ha, 1×1×1)",
        "(3 Ha, 2×2×2)",
        "(3 Ha, 3×3×3)",
    ] {
        assert!(
            planned.plan.rationale.contains(rung),
            "{rung}: {}",
            planned.plan.rationale
        );
    }
    assert!(planned.plan.rationale.contains("100000 meV/atom"));
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.run.id, planned.run_id);
    let block = result.plane_wave.as_ref().expect("the block");
    let record = block.ladder.as_ref().expect("the ladder");
    assert!(record.reached);
    assert_eq!(record.atoms, 2);
    assert_eq!(record.target_mev_per_atom, 100_000.0);
    assert_eq!(record.axis_share_mev_per_atom, 50_000.0);
    assert_eq!(record.planned.len(), 5);
    // Each axis stopped at its first step: three rungs.
    let axes: Vec<PlaneWaveLadderAxis> = record.rungs.iter().map(|r| r.axis).collect();
    assert_eq!(
        axes,
        [
            PlaneWaveLadderAxis::Base,
            PlaneWaveLadderAxis::Cutoff,
            PlaneWaveLadderAxis::Kmesh
        ]
    );
    assert_eq!(record.rungs[1].cutoff_ha, 4.5);
    assert_eq!(record.rungs[2].cutoff_ha, 4.5);
    assert_eq!(record.rungs[2].divisions, [2, 2, 2]);

    // The engine's own ladder on that sequence.
    let ctx = Ctx::new();
    let mut base = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    base.allow_low_cutoff = true;
    base.extra_bands = 1;
    assert_eq!(base.kmesh.centering, Centering::Gamma);
    let sequence: Vec<(Energy, [u32; 3])> = record
        .rungs
        .iter()
        .map(|r| (Energy::hartree(r.cutoff_ha), r.divisions))
        .collect();
    let direct =
        ladder::run(&ctx, &crystal(&ctx, SILICON), &Pbe, &base, &sequence).expect("the ladder");
    for (index, (reported, computed)) in record.rungs.iter().zip(&direct.rungs).enumerate() {
        assert_eq!(
            reported.free_ha.to_bits(),
            computed.free.to_bits(),
            "rung {index}"
        );
        assert_eq!(reported.total_ha.to_bits(), computed.total.to_bits());
        assert_eq!(reported.kpoints, computed.kpoints);
        assert_eq!(reported.plane_waves, computed.plane_waves);
        assert_eq!(reported.cycles, computed.cycles);
        assert_eq!(reported.warm, computed.warm);
        if index > 0 {
            let step = reported.step_mev_per_atom.expect("a step");
            assert_eq!(
                step.to_bits(),
                direct.steps_mev_per_atom[index - 1].to_bits()
            );
        }
    }
    // The reported state is the last rung.
    assert_eq!(
        result.energy.total.to_bits(),
        direct.rungs[2].free.to_bits()
    );
    assert_eq!(block.cutoff_ha, 4.5);
    assert_eq!(block.divisions, [2, 2, 2]);

    // The measured terms, as energies of the cell.
    let [cutoff, mesh] = result.unc.terms.as_slice() else {
        panic!("two measured terms: {:?}", result.unc.terms)
    };
    assert_eq!(cutoff.kind, TermKind::PlaneWaveCutoff);
    assert_eq!(mesh.kind, TermKind::KPoint);
    for (term, pair) in [(cutoff, (0, 1)), (mesh, (1, 2))] {
        let difference = (direct.rungs[pair.1].free - direct.rungs[pair.0].free).abs();
        assert!(
            (term.plus - difference).abs() < 1e-12,
            "{} vs {difference}",
            term.plus
        );
        assert_eq!(term.minus, term.plus);
        assert_eq!(term.basis, ConfidenceBasis::Calibrated);
        assert!(term.coverage.is_none());
        assert!(term.source.as_ref().unwrap().starts_with("measured:"));
    }
    assert_eq!(
        record.cutoff_step_mev_per_atom.unwrap(),
        direct.steps_mev_per_atom[0].abs()
    );
    assert_eq!(
        record.kmesh_step_mev_per_atom.unwrap(),
        direct.steps_mev_per_atom[1].abs()
    );
    // The pseudopotential term is not calibrated: listed, and no total.
    assert_eq!(result.unc.omitted, [door::PSEUDOPOTENTIAL_OMISSION]);
    assert!(result.unc.total().1.is_nan());
    assert!(result.unc.basis().is_none());
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("### Convergence ladder") && report.contains("the target was reached"));
    assert!(
        report.contains("PlaneWaveCutoff") && report.contains("KPoint"),
        "{report}"
    );

    // The target is part of the identity: it decides where the ladder stops.
    let other = ladder_job("90000 meV/atom", &controls);
    assert_ne!(
        workflow::plan(&spec(&other), u64::MAX).unwrap().run_id,
        planned.run_id
    );
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    assert_eq!(canonical.task.target.as_deref(), Some("100000 meV/atom"));
}

/// A target the ladder cannot reach inside its rung limit fails
/// `TARGET_UNREACHABLE`, and the failed result carries every rung it ran.
#[test]
fn a_target_out_of_reach_fails_with_the_sequence_it_ran() {
    let document = ladder_job(
        "0.000001 meV/atom",
        &json!({"cutoff_factor": 1.5, "mesh_step": 1, "max_cutoff_rungs": 2, "max_mesh_rungs": 2}),
    );
    let result = run(&document);
    assert_eq!(result.status, Status::Fail);
    let error = result.error.as_ref().expect("an error");
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    let text = error.to_string();
    assert!(
        text.contains("meV/atom") && text.contains("plane-wave"),
        "{text}"
    );
    assert!(
        text.contains("cutoff axis") && text.contains("limit of 2 rungs"),
        "{text}"
    );
    assert!(text.contains("(3 Ha, 1×1×1) → (4.5 Ha, 1×1×1)"), "{text}");
    let record = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.ladder.as_ref())
        .expect("the ladder is recorded on the failure");
    assert!(!record.reached);
    assert_eq!(record.rungs.len(), 2);
    assert!(record.cutoff_step_mev_per_atom.unwrap() > 0.000_001);
    assert!(record.kmesh_step_mev_per_atom.is_none());
    // No energy is reported for a contract that was not met.
    assert!(result.energy.total.is_nan());
    assert!(result.unc.terms.is_empty());
    // The ways through are those of a ladder.
    assert!(
        result
            .remediation
            .iter()
            .any(|r| r.trigger == "TARGET_UNREACHABLE"
                && r.patch_ops().is_some_and(|ops| ops
                    .iter()
                    .any(|op| op.path == "/cell/ladder/max_cutoff_rungs")))
    );
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("**not reached**"), "{report}");

    // A target in another unit, a target on another property, a ladder
    // without a target, and a budget no cost model can honour.
    for (document, code, names) in [
        (
            with(&document, "/task/target", json!("1 kcal/mol")),
            "INVALID_INPUT",
            "meV per atom",
        ),
        (
            with(
                &with(&document, "/task/prop", json!("gradient")),
                "/cell/ladder",
                Value::Null,
            ),
            "UNSUPPORTED",
            "task.target with task.prop = \"gradient\"",
        ),
        (
            with(&document, "/task/target", Value::Null),
            "INVALID_INPUT",
            "cell.ladder",
        ),
        (
            with(&document, "/task/budget", json!("60 s")),
            "UNSUPPORTED",
            "task.budget",
        ),
        (
            with(&document, "/cell/ladder/max_cutoff_rungs", json!(1)),
            "INVALID_INPUT",
            "max_cutoff_rungs",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{names}: {error}");
        assert!(error.to_string().contains(names), "{names}: {error}");
    }
}

/// **Every plane-wave control is in the run id**, a default spelled out is
/// the default left out, and the three accepted spellings of `method.basis`
/// are one job.
#[test]
fn every_control_is_in_the_run_id_and_defaults_spelled_out_change_nothing() {
    let id = |document: &Value| {
        workflow::settings::canonical_spec(&spec(document))
            .expect("canonical")
            .content_hash()
            .expect("a hash")
            .short()
    };
    let base = silicon(5.0);
    let base_id = id(&base);
    assert_eq!(base_id, silicon_energy().run.id);
    assert_eq!(
        base_id,
        workflow::plan(&spec(&base), u64::MAX).unwrap().run_id
    );

    // Every default, written out.
    let explicit = job(
        SILICON,
        "pbe",
        &json!({
            "cutoff_ha": 5.0,
            "kmesh": {"divisions": [2, 2, 2], "centering": "gamma", "half_shift": [false, false, false]},
            "occupations": {"kind": "fixed"},
            "spin": {"polarised": false},
            "extra_bands": 1,
            "charge": 0.0,
            "symmetry": "space_group",
            "allow_low_cutoff": true,
            "hubbard": [],
            "dipole_correction": true,
            "max_iterations": 60,
            "energy_tolerance_ha": 1e-8,
            "density_tolerance": 1e-6,
            "mixing": {"alpha": 0.7, "kerker": 0.8, "history": 8},
            "davidson": {"max_iterations": 100, "tolerance_ha": 1e-7, "subspace_factor": 4},
            "eigenvalues": true
        }),
    );
    assert_eq!(id(&explicit), base_id);
    // The canonical document spells every one of them.
    let canonical = workflow::settings::canonical_spec(&spec(&base)).expect("canonical");
    let written = serde_json::to_value(
        canonical
            .cell
            .as_ref()
            .unwrap()
            .plane_wave
            .as_ref()
            .unwrap(),
    )
    .expect("json");
    assert_eq!(
        written,
        serde_json::to_value(
            workflow::settings::canonical_spec(&spec(&explicit))
                .unwrap()
                .cell
                .unwrap()
                .plane_wave
                .unwrap()
        )
        .unwrap()
    );
    for member in [
        "cutoff_ha",
        "kmesh",
        "occupations",
        "spin",
        "extra_bands",
        "charge",
        "symmetry",
        "allow_low_cutoff",
        "hubbard",
        "dipole_correction",
        "max_iterations",
        "energy_tolerance_ha",
        "density_tolerance",
        "mixing",
        "davidson",
        "eigenvalues",
    ] {
        assert!(!written[member].is_null(), "{member} is not materialised");
    }
    assert_eq!(canonical.method.method, "PW-DFT");
    assert_eq!(canonical.method.functional, "PBE");
    assert_eq!(canonical.method.basis, "plane-waves");
    // The engine's defaults are what the document says they are.
    let defaults = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    assert_eq!(written["max_iterations"], defaults.max_iterations);
    assert_eq!(written["mixing"]["alpha"], defaults.mixing.alpha);
    assert_eq!(
        written["davidson"]["tolerance_ha"],
        defaults.davidson.tolerance
    );

    // `method.basis`: left out, the schema default, and the engine's name.
    for basis in ["plane-waves", "sto-3g", "STO-3G", ""] {
        assert_eq!(
            id(&with(&base, "/method/basis", json!(basis))),
            base_id,
            "{basis}"
        );
    }
    // Provenance is not identity; the LDA's aliases are one functional.
    assert_eq!(id(&with(&base, "/task/intent", json!("a reason"))), base_id);
    let lda = id(&with(&base, "/method/functional", json!("LDA")));
    assert_eq!(id(&with(&base, "/method/functional", json!("svwn"))), lda);

    // Every control forks the identity.
    let mut seen = vec![base_id.clone(), lda];
    for (pointer, value) in [
        ("/cell/plane_wave/cutoff_ha", json!(5.5)),
        ("/cell/plane_wave/kmesh/divisions", json!([3, 3, 3])),
        ("/cell/plane_wave/kmesh/centering", json!("monkhorst_pack")),
        (
            "/cell/plane_wave/kmesh/half_shift",
            json!([true, false, false]),
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "gaussian", "width_ha": 0.01}),
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "gaussian", "width_ha": 0.02}),
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "cold", "width_ha": 0.01}),
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "fermi_dirac", "width_ha": 0.01}),
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "methfessel_paxton", "width_ha": 0.01}),
        ),
        (
            "/cell/plane_wave/spin",
            json!({"polarised": true, "fixed_moment": 0.0}),
        ),
        (
            "/cell/plane_wave/spin",
            json!({"polarised": true, "initial_moment": 0.5, "fixed_moment": 0.0}),
        ),
        ("/cell/plane_wave/extra_bands", json!(2)),
        ("/cell/plane_wave/charge", json!(1.0)),
        ("/cell/plane_wave/symmetry", json!("time_reversal")),
        (
            "/cell/plane_wave/hubbard",
            json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
        ),
        ("/cell/plane_wave/dipole_correction", json!(false)),
        ("/cell/plane_wave/max_iterations", json!(61)),
        ("/cell/plane_wave/energy_tolerance_ha", json!(1e-9)),
        ("/cell/plane_wave/density_tolerance", json!(1e-7)),
        ("/cell/plane_wave/mixing/alpha", json!(0.5)),
        ("/cell/plane_wave/mixing/kerker", json!(0.0)),
        ("/cell/plane_wave/mixing/history", json!(4)),
        ("/cell/plane_wave/davidson/max_iterations", json!(50)),
        ("/cell/plane_wave/davidson/tolerance_ha", json!(1e-8)),
        ("/cell/plane_wave/davidson/subspace_factor", json!(3)),
        ("/cell/plane_wave/eigenvalues", json!(false)),
        ("/task/prop", json!("gradient")),
        ("/rng_seed", json!(7)),
    ] {
        let forked = id(&with(&base, pointer, value.clone()));
        assert!(
            !seen.contains(&forked),
            "{pointer} = {value} did not fork the identity"
        );
        seen.push(forked);
    }
    // The low-cutoff switch too: without it this job is refused, in the
    // engine's words, by the plan as by the run.
    let error = refused(&with(
        &base,
        "/cell/plane_wave/allow_low_cutoff",
        json!(false),
    ));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("low hint for Si: 14 Ha (normal 18, high 24)"),
        "{error}"
    );
}

/// The record of eigenvalues can be left out; nothing else changes.
#[test]
fn the_eigenvalue_record_can_be_omitted_without_losing_the_gap() {
    let mut document = silicon(3.0);
    document["cell"]["plane_wave"]["eigenvalues"] = json!(false);
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    assert!(
        block
            .kpoints
            .iter()
            .all(|k| k.eigenvalues_ha.is_none() && k.occupations.is_none())
    );
    assert!(block.kpoints.iter().all(|k| k.weight > 0.0));
    // The gap is still reported: it is computed before the record is dropped.
    assert_eq!(block.gaps.len(), 1);
    assert!(!result.to_json().unwrap().contains("eigenvalues_ha"));
}

/// **Refusals, by name, from one door.** Every request the plane-wave engine
/// cannot answer is refused before a run id exists, in the same words by the
/// run, the plan and the canonical document, naming plane waves and the
/// member refused.
#[test]
fn every_unsupported_request_is_refused_by_name_from_one_door() {
    let base = silicon(5.0);
    let names_engine = |text: &str| {
        text.contains("plane-wave")
            || text.contains("plane waves")
            || text.contains("PW-DFT")
            || text.contains("cell.plane_wave")
    };
    let mut wrong = Vec::new();
    for (pointer, value, code, names) in [
        // Wavefunction methods.
        (
            "/method/method",
            json!("HF"),
            "UNSUPPORTED",
            "method.method = \"HF\"",
        ),
        (
            "/method/method",
            json!("RHF"),
            "UNSUPPORTED",
            "Hartree–Fock",
        ),
        (
            "/method/method",
            json!("MP2"),
            "UNSUPPORTED",
            "second-order perturbation theory",
        ),
        (
            "/method/method",
            json!("CCSD(T)"),
            "UNSUPPORTED",
            "coupled cluster",
        ),
        (
            "/method/method",
            json!("CASSCF"),
            "UNSUPPORTED",
            "multireference",
        ),
        (
            "/method/method",
            json!("NEVPT2"),
            "UNSUPPORTED",
            "multireference",
        ),
        // Functionals.
        (
            "/method/functional",
            json!("PBE0"),
            "UNSUPPORTED",
            "hybrid functional PBE0",
        ),
        (
            "/method/functional",
            json!("B3LYP"),
            "UNSUPPORTED",
            "hybrid functional",
        ),
        // SCAN is the one meta-GGA the engine runs, and not without the
        // acknowledgement that its pseudopotentials are another functional's.
        (
            "/method/functional",
            json!("SCAN"),
            "UNSUPPORTED",
            "meta-GGA functional SCAN on the bundled pseudopotentials",
        ),
        (
            "/method/functional",
            json!("r2SCAN"),
            "UNSUPPORTED",
            "meta-GGA functional R2SCAN",
        ),
        (
            "/method/functional",
            json!("BLYP"),
            "UNSUPPORTED",
            "functional BLYP",
        ),
        (
            "/method/functional",
            json!(""),
            "INVALID_INPUT",
            "names its functional",
        ),
        (
            "/method/xc",
            json!({"exact": 0.0, "terms": [[1.0, "pbe"]]}),
            "UNSUPPORTED",
            "method.xc",
        ),
        // A Gaussian basis: never accepted and discarded.
        (
            "/method/basis",
            json!("cc-pVDZ"),
            "INVALID_INPUT",
            "accepted and discarded",
        ),
        // Environment and core models of the molecular engines.
        (
            "/method/solvent",
            json!("water"),
            "UNSUPPORTED",
            "method.solvent",
        ),
        (
            "/method/dielectric",
            json!(78.4),
            "UNSUPPORTED",
            "method.dielectric",
        ),
        (
            "/method/fno_threshold",
            json!(1e-4),
            "UNSUPPORTED",
            "method.fno_threshold",
        ),
        (
            "/embedding",
            json!({"unit": "bohr", "charges": [{"position": [0.0, 0.0, 9.0], "charge": 1.0}]}),
            "UNSUPPORTED",
            "embedding",
        ),
        (
            "/engine",
            json!({"max_iterations": 10}),
            "UNSUPPORTED",
            "engine controls",
        ),
        ("/params", json!({"x": 1}), "UNSUPPORTED", "params"),
        (
            "/mol/charge",
            json!(1),
            "INVALID_INPUT",
            "cell.plane_wave.charge",
        ),
        (
            "/mol/mult",
            json!(3),
            "INVALID_INPUT",
            "cell.plane_wave.spin",
        ),
        // Molecular-only properties.
        (
            "/task/prop",
            json!("optimize"),
            "UNSUPPORTED",
            "symmetry = \"space_group\"",
        ),
        (
            "/task/prop",
            json!("saddle"),
            "UNSUPPORTED",
            "task.prop = \"saddle\"",
        ),
        (
            "/task/prop",
            json!("polarizability"),
            "UNSUPPORTED",
            "task.prop = \"polarizability\"",
        ),
        (
            "/task/prop",
            json!("hyperpolarizability"),
            "UNSUPPORTED",
            "hyperpolarizability",
        ),
        ("/task/prop", json!("frequencies"), "UNSUPPORTED", "phonons"),
        (
            "/task/prop",
            json!("irc"),
            "UNSUPPORTED",
            "task.prop = \"irc\"",
        ),
        (
            "/task/prop",
            json!("neb"),
            "UNSUPPORTED",
            "task.prop = \"neb\"",
        ),
        (
            "/task/prop",
            json!("excitations"),
            "UNSUPPORTED",
            "task.prop = \"excitations\"",
        ),
        (
            "/task/prop",
            json!("resource"),
            "UNSUPPORTED",
            "task.prop = \"resource\"",
        ),
        (
            "/task/prop",
            json!("dynamics"),
            "UNSUPPORTED",
            "task.prop = \"dynamics\"",
        ),
        (
            "/task/prop",
            json!("no-such-property"),
            "UNSUPPORTED",
            "no-such-property",
        ),
        // Molecular task controls.
        (
            "/task/active_space",
            json!({"electrons": 2, "orbitals": 2}),
            "UNSUPPORTED",
            "task.active_space",
        ),
        (
            "/task/cubes",
            json!(["density"]),
            "UNSUPPORTED",
            "task.cubes",
        ),
        ("/task/molden", json!(true), "UNSUPPORTED", "task.molden"),
        (
            "/task/charges",
            json!("mulliken"),
            "UNSUPPORTED",
            "task.charges",
        ),
        ("/task/step", json!(0.01), "UNSUPPORTED", "task.step"),
        // Wires and isolated cells.
        (
            "/cell/periodic",
            json!([true, false, false]),
            "UNSUPPORTED",
            "a wire or an isolated cell",
        ),
        (
            "/cell/periodic",
            json!([false, false, false]),
            "UNSUPPORTED",
            "a wire or an isolated cell",
        ),
        // Blocks of the other periodic methods.
        (
            "/cell/charges_e",
            json!([1.0, -1.0]),
            "INVALID_INPUT",
            "cell.charges_e",
        ),
        (
            "/cell/kmesh",
            json!({"divisions": [2, 2, 2], "centering": "gamma", "time_reversal": true,
                   "tolerance_bohr": 1e-6, "max_vector_trials": 1000, "max_rotation_trials": 1000,
                   "max_site_tests": 1000}),
            "INVALID_INPUT",
            "cell.plane_wave.kmesh",
        ),
        // Blocks of another property.
        (
            "/cell/dos",
            json!({"width_ha": 0.01}),
            "INVALID_INPUT",
            "task.prop = \"dos\"",
        ),
        (
            "/cell/bands",
            json!({"standard_path": "fcc", "bands": 5}),
            "INVALID_INPUT",
            "task.prop = \"bands\"",
        ),
        (
            "/cell/downfold",
            json!({"interactions": "bare"}),
            "INVALID_INPUT",
            "task.prop = \"downfold\"",
        ),
        (
            "/cell/relax",
            json!({"fixed_volume": true}),
            "INVALID_INPUT",
            "task.prop = \"optimize\"",
        ),
        // Controls that would be accepted and discarded, or have no default.
        (
            "/cell/plane_wave",
            Value::Null,
            "INVALID_INPUT",
            "cutoff_ha and kmesh",
        ),
        (
            "/cell/plane_wave/cutoff_ha",
            json!(-1.0),
            "INVALID_INPUT",
            "cutoff",
        ),
        (
            "/cell/plane_wave/kmesh/divisions",
            json!([2, 0, 2]),
            "INVALID_INPUT",
            "kmesh.divisions",
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "gaussian"}),
            "INVALID_INPUT",
            "width",
        ),
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "fixed", "width_ha": 0.01}),
            "INVALID_INPUT",
            "fixed occupations have no width",
        ),
        (
            "/cell/plane_wave/spin",
            json!({"polarised": false, "initial_moment": 1.0}),
            "INVALID_INPUT",
            "accepted and discarded",
        ),
        (
            "/cell/plane_wave/spin",
            json!({"polarised": true}),
            "INVALID_INPUT",
            "no starting moment",
        ),
        (
            "/cell/plane_wave/hubbard",
            json!([{"element": "Si", "shell": "3d", "u_ha": 0.1}]),
            "UNSUPPORTED",
            "Hubbard correction on the 3d shell",
        ),
        (
            "/cell/plane_wave/mixing/alpha",
            json!(1.5),
            "INVALID_INPUT",
            "mixing fraction",
        ),
    ] {
        let error = refused(&with(&base, pointer, value.clone()));
        let text = error.to_string();
        if error.code() != code || !text.contains(names) || !names_engine(&text) {
            wrong.push(format!("{pointer} = {value} ({code}, {names:?}): {text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // An element beyond radon never reaches the engine: the structure
    // readers' element table stops there, and the three entry points say so
    // alike.
    let francium = with(
        &base,
        "/mol/geom",
        json!("Fr\n1.0\n5 0 0\n0 5 0\n0 0 5\nFr\n1\nDirect\n0 0 0\n"),
    );
    let error = refused(&francium);
    assert!(
        error.to_string().contains("unknown element \"Fr\""),
        "{error}"
    );
    // Potassium is in the element table and has no bundled pseudopotential:
    // pseudopotentials beyond Ar are not vendored.
    let potassium = with(
        &base,
        "/mol/geom",
        json!("K\n1.0\n5 0 0\n0 5 0\n0 0 5\nK\n1\nDirect\n0 0 0\n"),
    );
    let error = refused(&potassium);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error
            .to_string()
            .contains("pseudopotentials beyond Ar not vendored"),
        "{error}"
    );
    // Iron is in the element table and has no bundled pseudopotential.
    let iron = with(
        &base,
        "/mol/geom",
        json!("Fe\n1.0\n5 0 0\n0 5 0\n0 0 5\nFe\n1\nDirect\n0 0 0\n"),
    );
    let error = refused(&iron);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error
            .to_string()
            .contains("element Fe in a plane-wave cell job"),
        "{error}"
    );

    // The engine without a cell, and a cell-only property on a molecule.
    let molecule = json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}});
    let error = refused(&with(
        &molecule,
        "/method",
        json!({"method": "PW-DFT", "functional": "PBE"}),
    ));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("without a [cell] block"),
        "{error}"
    );
    for prop in door::CELL_PROPERTIES {
        let error = refused(&with(&molecule, "/task/prop", json!(prop)));
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(
            text.contains(&format!("task.prop = {prop:?}")) && names_engine(&text),
            "{text}"
        );
    }
    // The plane-wave blocks on a point-charge job.
    let ewald = json!({
        "mol": {"geom": SALT, "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {"periodic": [true, true, true], "charges_e": [1.0, -1.0],
                 "ewald": {"screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                           "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                           "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000}}
    });
    let error = refused(&with(
        &ewald,
        "/cell/plane_wave",
        json!({"cutoff_ha": 5.0, "kmesh": {"divisions": [1, 1, 1]}}),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error
            .to_string()
            .contains("EWALD job would accept and discard it"),
        "{error}"
    );

    // Ceilings are refused before the run: bands beyond the eigensolver, an
    // eigenvalue record beyond its bound, and the memory budget.
    let error = refused(&with(&base, "/cell/plane_wave/extra_bands", json!(300)));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("bands per k point in the plane-wave engine"),
        "{error}"
    );
    let dense = with(
        &with(
            &base,
            "/cell/plane_wave/kmesh/divisions",
            json!([24, 24, 24]),
        ),
        "/cell/plane_wave/symmetry",
        json!("time_reversal"),
    );
    let dense = with(&dense, "/cell/plane_wave/extra_bands", json!(12));
    let error = workflow::plan(&spec(&dense), u64::MAX).expect_err("too large a record");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("eigenvalue record"), "{error}");
    let fits = workflow::plan(&spec(&base), u64::MAX).expect("a plan");
    let error =
        workflow::plan(&spec(&base), fits.memory.required_bytes - 1).expect_err("one byte too few");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    let low = Ctx::new().with_memory_limit(fits.memory.required_bytes - 1);
    assert_eq!(
        workflow::execute(&low, &spec(&base))
            .expect_err("refused")
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
}

/// **A point-charge job is what it was.** The run ids pinned by the periodic
/// tests before this engine existed are unchanged, its document carries none
/// of the new keys, and its result carries no plane-wave block.
#[test]
fn a_point_charge_job_keeps_its_identity_and_its_result() {
    let document = json!({
        "mol": {"geom": SALT, "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {"periodic": [true, true, true], "charges_e": [1.0, -1.0],
                 "ewald": {"screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                           "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                           "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000}}
    });
    let job = spec(&document);
    // Recorded in crates/qemicore-workflow/tests/periodic/kmesh.rs, for this
    // document, by a build that predates the plane-wave blocks.
    let planned = workflow::plan(&job, 1 << 28).expect("a plan");
    assert_eq!(planned.run_id, "dd4d4fbb");
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    let text = canonical.to_json().expect("json");
    for key in [
        "plane_wave",
        "bands",
        "\"dos\"",
        "ladder",
        "wannier",
        "downfold",
    ] {
        assert!(!text.contains(key), "{key} in a point-charge document");
    }
    assert!(text.contains("\"charges_e\""));
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert_eq!(result.run.id, "dd4d4fbb");
    assert_eq!(result.run.engine, "native-ewald");
    assert!(result.plane_wave.is_none());
    assert!(!result.to_json().expect("json").contains("plane_wave"));
    assert_eq!(result.plan.level, "EWALD/none");
    // Its capability entry still runs no SCF, beside an engine that does.
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(
        capabilities["periodic"]["methods"],
        json!(["EWALD", "PERIODIC-BADER"])
    );
    assert_eq!(capabilities["periodic"]["electronic_engine"], true);
}

/// **The plan** is the run's own decision before it is made: the same run
/// id and canonical document, sizes from the structure, an honest
/// statement that there is no cost model, and a memory estimate the run is
/// admitted against.
#[test]
fn the_plan_sizes_the_job_from_the_structure_and_prices_nothing_it_cannot() {
    let base = silicon(5.0);
    let planned = workflow::plan(&spec(&base), u64::MAX).expect("a plan");
    let result = silicon_energy();
    assert_eq!(planned.run_id, result.run.id);
    assert_eq!(planned.formula, "Si2");
    assert_eq!(planned.plan, result.plan);
    assert_eq!(planned.plan.level, "PBE/PW(5 Ha, 2×2×2)");
    assert_eq!(planned.basis.name, "plane-waves");
    let block = result.plane_wave.as_ref().unwrap();
    // Plane waves at Γ, which is a point of this mesh.
    assert!(planned.basis.functions <= block.plane_waves && planned.basis.functions > 100);
    assert_eq!(planned.memory.fock, "not_applicable/plane-waves");
    assert!(planned.memory.required_bytes > 0 && planned.memory.fits);
    let CostEstimate::NotYet { not_yet } = &planned.cost else {
        panic!("no cost model exists: {:?}", planned.cost)
    };
    for expected in [
        "No calibrated timing model of the plane-wave engine",
        &format!("N_k = {}", block.kpoints.len()),
        &format!("N_b = {}", block.bands),
        "N_grid = 18×18×18",
        "not a forecast of resident memory",
    ] {
        assert!(not_yet.contains(expected), "{expected}: {not_yet}");
    }
    // The canonical document a plan carries is the one that is hashed.
    assert_eq!(
        planned.spec,
        workflow::settings::canonical_spec(&spec(&base)).expect("canonical")
    );
    // The context-taking planner agrees.
    let with_ctx = workflow::plan::plan_with_ctx(&Ctx::new(), &spec(&base)).expect("a plan");
    assert_eq!(with_ctx.run_id, planned.run_id);
    assert_eq!(
        with_ctx.memory.required_bytes,
        planned.memory.required_bytes
    );
}

/// **The capability document** lists what the door enforces, from the same
/// constants.
#[test]
fn the_capability_document_states_the_engine_from_its_own_constants() {
    let capabilities = workflow::capabilities_document().expect("capabilities");
    let block = &capabilities["periodic"]["plane_wave"];
    assert_eq!(block["method"], door::METHOD);
    assert_eq!(block["engine"], door::ENGINE);
    assert_eq!(block["functionals"], json!(door::FUNCTIONALS));
    assert_eq!(block["properties"], json!(door::PROPERTIES));
    assert_eq!(block["occupations"], json!(door::OCCUPATIONS));
    assert_eq!(
        block["elements"],
        json!(qemicore_pbc::pseudo::library::SYMBOLS)
    );
    assert_eq!(block["elements"].as_array().unwrap().len(), 18);
    assert_eq!(block["ceilings"]["bands"], qemicore_pw::davidson::MAX_BANDS);
    assert_eq!(
        block["ceilings"]["eigenvalue_record"],
        door::MAX_EIGENVALUES
    );
    assert_eq!(
        block["hubbard"]["max_shells"],
        qemicore_pw::hubbard::MAX_SHELLS
    );
    assert_eq!(block["accuracy_contract"]["target_unit"], "meV/atom");
    assert_eq!(block["accuracy_contract"]["max_rungs"], door::MAX_RUNGS);
    assert_eq!(block["downfold"]["interactions"], json!(door::INTERACTIONS));
    assert_eq!(block["cost_model"], false);
    assert_eq!(block["optimize"]["driver"], "qemicore_opt::cell");
    assert_eq!(
        block["optimize"]["max_atoms"],
        qemicore_opt::cell::MAX_ATOMS
    );
    assert_eq!(block["optimize"]["pulay_correction"], false);
    // Every property of the engine is a property of the build.
    for property in door::PROPERTIES {
        assert!(workflow::PROPERTIES.contains(property), "{property}");
    }
    // The engine's own defaults, as the canonical document writes them.
    let defaults = Settings::new(Energy::hartree(1.0), [1; 3]);
    assert_eq!(block["defaults"]["extra_bands"], defaults.extra_bands);
    assert_eq!(
        block["defaults"]["mixing"]["kerker"],
        defaults.mixing.kerker
    );
}

/// **Remediation**: a refusal at the door and a failure of the run each
/// carry a way through that is a plane-wave control, never a molecular one.
#[test]
fn refusals_and_failures_carry_plane_wave_ways_through() {
    let base = silicon(5.0);
    // A wavefunction method on a cell: the engine.
    let hf = spec(&with(&base, "/method/method", json!("HF")));
    let error = workflow::execute(&Ctx::new(), &hf).expect_err("refused");
    let ways = workflow::remediation::for_error(&error, &hf);
    assert!(ways.iter().any(|r| r.patch_ops().is_some_and(|ops| {
        ops.iter()
            .any(|op| op.path == "/method/method" && op.value == Some(json!("PW-DFT")))
    })));
    // A Gaussian basis: the engine's own name.
    let basis = spec(&with(&base, "/method/basis", json!("cc-pVDZ")));
    let error = workflow::execute(&Ctx::new(), &basis).expect_err("refused");
    let ways = workflow::remediation::for_error(&error, &basis);
    let patch = ways[0].patch_ops().expect("a patch");
    let mut patched = with(&base, "/method/basis", json!("cc-pVDZ"));
    qemicore::common::schema::remediation::apply(&mut patched, patch).expect("applies");
    assert!(workflow::plan(&spec(&patched), u64::MAX).is_ok());
    // A cutoff below the hint: the pseudopotential's hint, or the switch.
    let low = spec(&with(
        &base,
        "/cell/plane_wave/allow_low_cutoff",
        json!(false),
    ));
    let error = workflow::execute(&Ctx::new(), &low).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("low hint for Si: 14 Ha"),
        "{error}"
    );
    let ways = workflow::remediation::for_error(&error, &low);
    assert!(ways.iter().any(|r| r.patch_ops().is_some_and(|ops| {
        ops.iter()
            .any(|op| op.path == "/cell/plane_wave/allow_low_cutoff")
    })));
    assert!(ways.iter().all(|r| {
        r.patch_ops()
            .is_none_or(|ops| ops.iter().all(|op| !op.path.starts_with("/engine")))
    }));
    // A cycle that does not converge: mixing, the cycle limit, smearing.
    let short = spec(&with(
        &silicon(3.0),
        "/cell/plane_wave/max_iterations",
        json!(2),
    ));
    let result = workflow::execute(&Ctx::new(), &short).expect("a failed result");
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "SCF_NO_CONV");
    // What was computed is on the failed result.
    let block = result
        .plane_wave
        .as_ref()
        .expect("the block of the unconverged state");
    assert!(!block.converged && block.history.cycles == 2);
    let paths: Vec<&str> = result
        .remediation
        .iter()
        .filter_map(|r| r.patch_ops())
        .flatten()
        .map(|op| op.path.as_str())
        .collect();
    assert_eq!(
        paths,
        [
            "/cell/plane_wave/mixing/alpha",
            "/cell/plane_wave/max_iterations",
            "/cell/plane_wave/occupations"
        ]
    );
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("**did not converge**"), "{report}");
}

/// **The cache and its audit**: a plane-wave result is stored under its
/// content hash, answered from the store without recomputation, and a
/// sampled audit recomputes it natively and finds the same document.
#[test]
fn a_plane_wave_result_is_cached_and_its_audit_recomputes_it() {
    let dir =
        std::env::temp_dir().join(format!("qemicore-plane-wave-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).expect("a scratch directory");
    let job = spec(&silicon(3.0));
    let ctx = Ctx::new();
    let mut store = SqliteStore::open(&dir.join("results.qdb")).expect("a store");
    let first = execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("run");
    assert!(!first.run.cached && first.error.is_none());
    let second =
        execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("a hit");
    assert!(second.run.cached);
    assert_eq!(second.plane_wave, first.plane_wave);
    assert_eq!(second.energy.total.to_bits(), first.energy.total.to_bits());
    // A different control is a different key.
    let other = spec(&with(
        &silicon(3.0),
        "/cell/plane_wave/extra_bands",
        json!(2),
    ));
    let third =
        execute_cached(&ctx, &other, Some(&mut store as &mut dyn ResultStore)).expect("run");
    assert!(!third.run.cached);
    // The audit recomputes the stored entry and compares every field.
    let audited = qemicore::workflow::store::execute_cached_verified(
        &ctx,
        &job,
        &mut store,
        Verification::every(1).expect("a policy"),
    )
    .expect("an audit");
    let audit = audited.cache_audit.as_ref().expect("the audit block");
    assert_eq!(
        audit.outcome,
        qemicore::common::schema::cache::AuditOutcome::Matched,
        "{:?}",
        audit.differing_fields
    );
    assert_eq!(audit.compared_fields, 51);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Silicon with every lattice vector 3 % too long, Γ only: the cheapest cell
/// a relaxation can be asked to shrink.
const SILICON_EXPANDED: &str =
    "Si\n1.03\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

fn relax_job(geometry: &str, relax: &Value) -> Value {
    let mut document = job(
        geometry,
        "PBE",
        &json!({
            "cutoff_ha": 3.0,
            "kmesh": {"divisions": [1, 1, 1]},
            "allow_low_cutoff": true,
            "extra_bands": 1
        }),
    );
    document["task"] = json!({"prop": "optimize"});
    document["cell"]["relax"] = relax.clone();
    document
}

/// **A cell relaxation is `qemicore_opt::cell::run` around the engine**: the
/// job's final lattice, energy, history and macro-cycles are, to the bit,
/// those of the driver called here with the closure its documentation
/// outlines; the stress and the forces end below the job's thresholds; and
/// the block describes the ground state of the structure reached.
#[test]
fn a_cell_relaxation_job_is_the_driver_around_the_engine_bit_for_bit() {
    use qemicore_common::units::Length;
    use qemicore_opt::cell;
    use qemicore_pbc::{Lattice, Site};
    use std::cell::RefCell;

    let controls =
        json!({"fixed_shape": true, "max_stress_gpa": 0.5, "reference_tolerance": 0.005});
    let document = relax_job(SILICON_EXPANDED, &controls);
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let record = block.relaxation.as_ref().expect("the relaxation");
    assert!(record.converged && record.stop == "converged");
    assert!(record.macro_cycles >= 1 && record.evaluations >= record.history.len());
    assert!(record.max_stress_gpa <= 0.5, "{}", record.max_stress_gpa);
    assert!(record.max_force_ha_per_bohr <= cell::MAX_FORCE);
    assert!(record.reference_mismatch.expect("a fixed-basis engine") <= 0.005);
    // The start was under stress, and the walk removed it.
    let start = &record.history[0];
    assert_eq!(start.kind, "start");
    assert!(
        start.max_stress_ha_per_bohr3 * cell::GPA_PER_ATOMIC_PRESSURE > 0.5,
        "the strained start is outside the threshold: {start:?}"
    );
    assert!(record.enthalpy_ha < start.enthalpy_ha);
    assert!((record.volume_bohr3 - start.volume_bohr3).abs() > 1e-3);
    // A uniform scaling keeps the fcc angles and equal lengths.
    assert!(
        record.held.iter().any(|h| h.contains("shape")),
        "{:?}",
        record.held
    );
    for angle in record.angles_deg {
        assert!((angle - 60.0).abs() < 1e-8, "{angle}");
    }
    assert!((record.lengths_bohr[0] - record.lengths_bohr[1]).abs() < 1e-10);

    // The driver, called directly with the documented closure.
    let ctx = Ctx::new();
    let begin = crystal(&ctx, SILICON_EXPANDED);
    let mut engine = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    engine.allow_low_cutoff = true;
    engine.extra_bands = 1;
    let settings = cell::Settings {
        max_stress: 0.5 / cell::GPA_PER_ATOMIC_PRESSURE,
        reference_tolerance: 0.005,
        constraints: cell::Constraints {
            fixed_shape: true,
            ..cell::Constraints::default()
        },
        ..cell::Settings::default()
    };
    let rows = |m: [[f64; 3]; 3]| Lattice::new(m.map(|v| v.map(Length::bohr))).unwrap();
    let previous: RefCell<Option<scf::Ground>> = RefCell::new(None);
    let direct = cell::run(
        &ctx,
        &cell::Crystal {
            lattice: begin.lattice().vectors_bohr(),
            fractional: begin.sites().iter().map(|s| s.fractional).collect(),
            species: vec![14, 14],
        },
        &settings,
        |ctx, request| {
            let trial = Crystal::new(
                ctx,
                rows(request.lattice),
                [true; 3],
                request
                    .fractional
                    .iter()
                    .map(|&fractional| Site { z: 14, fractional })
                    .collect(),
            )?;
            let mut at = engine;
            at.reference_lattice = Some(rows(request.reference));
            let earlier = previous.borrow_mut().take();
            let ground = match &earlier {
                Some(p) => scf::run_from(ctx, &trial, &Pbe, &at, p)?,
                None => scf::run(ctx, &trial, &Pbe, &at)?,
            };
            assert!(ground.converged);
            let sample = cell::Sample {
                energy: ground.energies.free,
                forces: forces::run(ctx, &ground)?.total,
                stress: stress::run(ctx, &Pbe, &ground)?.total,
                fixed_reference: true,
            };
            *previous.borrow_mut() = Some(ground);
            Ok(sample)
        },
    )
    .expect("the direct relaxation");
    assert_eq!(record.lattice_bohr, direct.lattice);
    assert_eq!(record.fractional, direct.fractional);
    assert_eq!(record.energy_ha.to_bits(), direct.energy.to_bits());
    assert_eq!(record.enthalpy_ha.to_bits(), direct.enthalpy.to_bits());
    assert_eq!(record.volume_bohr3.to_bits(), direct.volume.to_bits());
    assert_eq!(
        record.max_stress_ha_per_bohr3.to_bits(),
        direct.max_stress.to_bits()
    );
    assert_eq!(record.evaluations, direct.evaluations);
    assert_eq!(record.macro_cycles, direct.macro_cycles);
    assert_eq!(record.history.len(), direct.history.len());
    for (reported, computed) in record.history.iter().zip(&direct.history) {
        assert_eq!(reported.energy_ha.to_bits(), computed.energy.to_bits());
        assert_eq!(reported.lattice_bohr, computed.lattice);
        assert_eq!(reported.macro_cycle, computed.macro_cycle);
    }
    assert_eq!(
        record.optimizer_cell_curvature_ha_per_bohr3.to_bits(),
        direct.cell_curvature.to_bits()
    );

    // The result is about the structure reached.
    assert_eq!(result.energy.total.to_bits(), direct.energy.to_bits());
    assert_eq!(block.energies.total.to_bits(), direct.energy.to_bits());
    assert_eq!(
        block.stress.as_ref().unwrap().total_ha_per_bohr3,
        direct.stress
    );
    assert_eq!(block.forces.as_ref().unwrap().total, direct.forces);
    let gradient = result.gradient.as_ref().expect("the final gradient");
    assert_eq!(gradient.components[0], direct.forces[0].map(|x| -x));
    // The canonical document spells the driver's defaults.
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.cell.unwrap().relax.unwrap();
    assert_eq!(written.max_force_ha_per_bohr, Some(cell::MAX_FORCE));
    assert_eq!(written.max_cycles, Some(200));
    assert_eq!(written.max_macro_cycles, Some(10));
    assert_eq!(written.pressure_gpa, Some(0.0));
    assert_eq!(written.fixed_volume, Some(false));
    assert_eq!(
        result.run.id,
        workflow::plan(&spec(&document), u64::MAX).unwrap().run_id
    );
    // Every relaxation control is in the identity.
    let base = canonical_id(&document);
    for (pointer, value) in [
        ("/cell/relax/pressure_gpa", json!(1.0)),
        ("/cell/relax/max_force_ha_per_bohr", json!(1e-3)),
        ("/cell/relax/max_stress_gpa", json!(0.4)),
        ("/cell/relax/max_cycles", json!(50)),
        ("/cell/relax/max_macro_cycles", json!(3)),
        ("/cell/relax/reference_tolerance", json!(0.01)),
        ("/cell/relax/fixed_shape", json!(false)),
        (
            "/cell/relax/strain_mask",
            json!([true, false, false, false, false, false]),
        ),
        ("/cell/relax/fixed_angles", json!([true, false, false])),
        ("/cell/relax/fixed_atoms", json!([0])),
    ] {
        assert_ne!(
            canonical_id(&with(&document, pointer, value)),
            base,
            "{pointer}"
        );
    }
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(report.contains("### Cell relaxation") && report.contains("not a bulk modulus"));

    // What the driver cannot be given: a slab, a Hubbard term, a mesh
    // reduced by a space group it is not told about, and a saddle search.
    for (pointer, value, names) in [
        ("/cell/periodic", json!([true, true, false]), "on a slab"),
        (
            "/cell/plane_wave/hubbard",
            json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
            "a ground state with a Hubbard term",
        ),
        (
            "/cell/plane_wave/symmetry",
            json!("space_group"),
            "symmetry = \"space_group\"",
        ),
        ("/task/prop", json!("saddle"), "task.prop = \"saddle\""),
        ("/cell/relax/max_cycles", json!(0), "max_cycles"),
    ] {
        let mut refusing = with(&document, pointer, value);
        if pointer == "/cell/periodic" {
            refusing["cell"]["plane_wave"]["kmesh"]["divisions"] = json!([1, 1, 1]);
        }
        let error = refused(&refusing);
        assert!(error.to_string().contains(names), "{pointer}: {error}");
    }
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

/// **A held volume stays held**, and a walk cut short fails `OPT_NO_CONV`
/// with the structure it reached.
#[test]
fn a_fixed_volume_relaxation_conserves_the_volume_and_a_cut_walk_fails_with_its_history() {
    // Stretched 3 % along z only: the shape relaxes, the volume may not.
    let stretched = "Si\n1.0\n0 2.715 2.79645\n2.715 0 2.79645\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";
    let document = relax_job(
        stretched,
        &json!({"fixed_volume": true, "max_stress_gpa": 1.0, "max_force_ha_per_bohr": 2e-3,
                "reference_tolerance": 0.01}),
    );
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let record = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.relaxation.as_ref())
        .expect("the relaxation");
    let start = record.history[0].volume_bohr3;
    assert!(
        record.held.iter().any(|h| h.contains("volume")),
        "{:?}",
        record.held
    );
    assert!(
        (record.volume_bohr3 / start - 1.0).abs() < 1e-8,
        "{} vs {start}",
        record.volume_bohr3
    );
    assert!(record.volume_drift.expect("a drift is reported") < 1e-8);
    for step in &record.history {
        assert!((step.volume_bohr3 / start - 1.0).abs() < 1e-8);
    }
    // The shape did move: the stretch was relaxed.
    assert!(record.history.len() > 1 && record.enthalpy_ha < record.history[0].enthalpy_ha);

    // One step is not enough: the failed result carries what was reached.
    let cut = with(&document, "/cell/relax/max_cycles", json!(1));
    let result = run(&cut);
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
    let record = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.relaxation.as_ref())
        .expect("the relaxation is recorded on the failure");
    assert!(!record.converged && record.stop == "cycle_limit");
    assert!(
        result
            .remediation
            .iter()
            .filter_map(|r| r.patch_ops())
            .flatten()
            .any(|op| op.path == "/cell/relax/max_cycles")
    );
}

/// **SCAN in a cell job runs only with its acknowledgements, and hides none
/// of them.** Without `allow_functional_mismatch` it is refused from the
/// door; with it, a species that carries a core correction is the engine's
/// to refuse until a core kinetic-energy model is named; hydrogen, which has
/// no core, runs — as `scf::run` to the bit, with the engine's warnings
/// verbatim on the result and its unestimated approximations in the budget's
/// omitted list.
#[test]
fn a_scan_cell_job_runs_only_with_its_acknowledgements_and_hides_none_of_them() {
    use qemicore_dft::functional::scan::Scan;
    use qemicore_pw::kinetic;

    let controls = json!({
        "cutoff_ha": 4.0,
        "kmesh": {"divisions": [1, 1, 1]},
        "spin": {"polarised": true, "fixed_moment": 1.0},
        "allow_low_cutoff": true,
        "extra_bands": 1
    });
    let bare = job(HYDROGEN, "SCAN", &controls);
    let error = refused(&bare);
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(text.contains("SCAN"), "{text}");
    assert!(
        text.contains("cell.plane_wave.allow_functional_mismatch"),
        "{text}"
    );

    // Silicon carries a nonlinear core correction: acknowledged mismatch or
    // not, the engine refuses until a core model is chosen, by name.
    let acknowledged_silicon = with(
        &with(&silicon(5.0), "/method/functional", json!("SCAN")),
        "/cell/plane_wave/allow_functional_mismatch",
        json!(true),
    );
    let cored = match workflow::execute(&Ctx::new(), &spec(&acknowledged_silicon)) {
        Err(error) => error,
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            result.error.expect("the engine's refusal")
        }
    };
    assert_eq!(cored.code(), "UNSUPPORTED");
    let text = cored.to_string();
    assert!(text.contains("nonlinear core correction of Si"), "{text}");
    assert!(text.contains("core_kinetic"), "{text}");

    // Hydrogen has no core: with the acknowledgement it runs, and is the
    // engine call to the bit.
    let acknowledged = with(
        &bare,
        "/cell/plane_wave/allow_functional_mismatch",
        json!(true),
    );
    let result = run(&acknowledged);
    assert!(result.error.is_none(), "{:?}", result.error);
    let ctx = Ctx::new();
    let atom = crystal(&ctx, HYDROGEN);
    let mut settings = Settings::new(Energy::hartree(4.0), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 1;
    settings.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    settings.allow_functional_mismatch = true;
    let direct = scf::run(&ctx, &atom, &Scan, &settings).expect("the direct state");
    assert!(direct.converged);
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energies.total.to_bits()
    );
    assert_eq!(result.plan.level.split('/').next(), Some("SCAN"));
    // Not hidden: every warning of the engine verbatim, the mismatch among
    // them, and its omitted terms in the budget, which claims no total.
    assert_eq!(result.status, Status::Warn);
    assert!(!direct.warnings.is_empty() && !direct.omitted.is_empty());
    for message in &direct.warnings {
        assert!(
            result.warnings.iter().any(|w| &w.message == message),
            "{message}"
        );
    }
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_FUNCTIONAL_MISMATCH")
    );
    for entry in &direct.omitted {
        assert!(result.unc.omitted.contains(entry), "{entry}");
    }
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|entry| entry == kinetic::FUNCTIONAL_MISMATCH_OMISSION)
    );

    // Identity: the three controls are in the run id only when set.
    let document = workflow::settings::canonical_spec(&spec(&acknowledged)).expect("canonical");
    let block = document.cell.expect("cell").plane_wave.expect("block");
    assert_eq!(block.allow_functional_mismatch, Some(true));
    assert_eq!(block.core_kinetic, None);
    assert_eq!(block.density_grid_factor, None);
    let pbe = job(HYDROGEN, "PBE", &controls);
    let written =
        serde_json::to_value(workflow::settings::canonical_spec(&spec(&pbe)).expect("canonical"))
            .expect("json");
    for key in [
        "allow_functional_mismatch",
        "core_kinetic",
        "density_grid_factor",
    ] {
        assert!(written["cell"]["plane_wave"].get(key).is_none(), "{key}");
    }
    let finer = with(&pbe, "/cell/plane_wave/density_grid_factor", json!(1.5));
    assert_ne!(canonical_id(&finer), canonical_id(&pbe));
    assert_ne!(
        canonical_id(&with(
            &acknowledged,
            "/cell/plane_wave/core_kinetic",
            json!("weizsaecker")
        )),
        canonical_id(&acknowledged)
    );
    // An acknowledgement nothing reads is refused, as is a model that is
    // not one of the two.
    for (pointer, value, field) in [
        (
            "/cell/plane_wave/allow_functional_mismatch",
            json!(true),
            "cell.plane_wave.allow_functional_mismatch",
        ),
        (
            "/cell/plane_wave/core_kinetic",
            json!("weizsaecker"),
            "cell.plane_wave.core_kinetic",
        ),
        (
            "/cell/plane_wave/density_grid_factor",
            json!(0.5),
            "cell.plane_wave.density_grid_factor",
        ),
    ] {
        let error = refused(&with(&pbe, pointer, value));
        assert_eq!(error.code(), "INVALID_INPUT", "{pointer}: {error}");
        assert!(error.to_string().contains(field), "{pointer}: {error}");
    }
    let error = refused(&with(
        &acknowledged,
        "/cell/plane_wave/core_kinetic",
        json!("thomas-fermi"),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
}

/// H₂ in a tetragonal box, its centre on the mirror plane `z = ½` and its
/// bond along `c`, 0.96 Å long: under 4/mmm the bond length is the one free
/// internal parameter.
const HYDROGEN_MOLECULE: &str =
    "H2\n1.0\n3.0 0 0\n0 3.0 0\n0 0 6.0\nH\n2\nDirect\n0 0 0.42\n0 0 0.58\n";
/// The starting bond of [`HYDROGEN_MOLECULE`], Bohr.
const STARTING_BOND: f64 = 0.96 / 0.529_177_210_9;

/// The whole strain held: the atoms alone.
const CELL_HELD: [bool; 6] = [true; 6];

fn molecule_job(relax: &Value, symmetry: &str) -> Value {
    let mut document = job(
        HYDROGEN_MOLECULE,
        "PBE",
        &json!({
            "cutoff_ha": 6.0,
            "kmesh": {"divisions": [1, 1, 1]},
            "allow_low_cutoff": true,
            "extra_bands": 1,
            "symmetry": symmetry
        }),
    );
    document["task"] = json!({"prop": "optimize"});
    document["cell"]["relax"] = relax.clone();
    document
}

fn relaxation(result: &CalcResult) -> &qemicore::common::schema::cell::CellRelaxation {
    assert!(result.error.is_none(), "{:?}", result.error);
    result
        .plane_wave
        .as_ref()
        .and_then(|b| b.relaxation.as_ref())
        .expect("the relaxation")
}

fn bond(record: &qemicore::common::schema::cell::CellRelaxation) -> f64 {
    let c = record.lengths_bohr[2];
    (record.fractional[1][2] - record.fractional[0][2]) * c
}

/// **Space-group symmetry held in a relaxation**: a molecule in a held
/// tetragonal cell relaxes its bond with the operations of the start held
/// (one variable) and without them (three), to the same length; with the
/// engine's mesh reduced by the space group as well, the engine's own group
/// at the final structure is recorded and the bond is the same again. The
/// option enters the run id only as `"detect"`, and a space-group mesh
/// without it is refused with a way through that applies.
#[test]
fn a_relaxation_holding_its_space_group_has_fewer_variables_and_the_same_answer() {
    let tight = json!({"strain_mask": CELL_HELD, "max_force_ha_per_bohr": 1e-4});
    let mut symmetric_controls = tight.clone();
    symmetric_controls["symmetry"] = json!("detect");
    let free_result = run(&molecule_job(&tight, "time_reversal"));
    let symmetric_result = run(&molecule_job(&symmetric_controls, "time_reversal"));
    let reduced_result = run(&molecule_job(&symmetric_controls, "space_group"));
    let free = relaxation(&free_result);
    let symmetric = relaxation(&symmetric_result);
    let reduced = relaxation(&reduced_result);
    for record in [free, symmetric, reduced] {
        assert!(record.converged, "{}", record.stop);
        assert!(record.stress_unavailable.is_none());
    }
    // The start was stretched, and every walk shortened the bond to one
    // length. From a symmetric start the forces are symmetric, so the walk
    // without the operations is the same walk to round-off; the reduced mesh
    // changes the density at the level of the wedge's 1e-9.
    assert!(bond(free) < STARTING_BOND - 0.1, "{}", bond(free));
    assert!((bond(symmetric) - bond(free)).abs() < 1e-6);
    assert!((bond(reduced) - bond(free)).abs() < 1e-5);
    // The variables: the bond alone, against the three relative coordinates.
    assert!(free.symmetry.is_none());
    assert_eq!(free.free_dimension, 3);
    let held = symmetric.symmetry.as_ref().expect("the symmetry record");
    assert_eq!(held.operations, 16);
    assert_eq!(held.point_group, "4/mmm");
    assert_eq!(held.crystal_system, "tetragonal");
    assert_eq!((held.free_internal, held.free_strain), (1, 0));
    assert_eq!(held.unconstrained_dimension, 3);
    assert_eq!(symmetric.free_dimension, 1);
    assert!(held.start_residual_bohr < 1e-9 && held.max_drift_bohr < 1e-9);
    assert!(held.engine_operations.is_none());
    // The site stays on the axis: x and y untouched to the bit.
    for (site, start) in symmetric.fractional.iter().zip([[0.0, 0.0], [0.0, 0.0]]) {
        assert_eq!([site[0], site[1]], start);
    }
    // The reduced mesh was rebuilt at every structure from the group found
    // there, and the engine's group at the end is the one held.
    let engine = reduced.symmetry.as_ref().expect("the symmetry record");
    assert_eq!(engine.engine_operations, Some(16));
    assert!(symmetric.evaluations <= free.evaluations);
    eprintln!(
        "H2 in a held cell: {} variable, {} evaluations, bond {:.6} Bohr; without the operations \
         {} variables, {} evaluations, bond {:.6}; with the space-group mesh {} evaluations, bond {:.6}",
        symmetric.free_dimension,
        symmetric.evaluations,
        bond(symmetric),
        free.free_dimension,
        free.evaluations,
        bond(free),
        reduced.evaluations,
        bond(reduced)
    );

    // The identity: unset and "none" are one job; "detect" is another.
    let base = molecule_job(&tight, "time_reversal");
    let none = with(&base, "/cell/relax/symmetry", json!("none"));
    assert_eq!(canonical_id(&none), canonical_id(&base));
    assert_ne!(
        canonical_id(&molecule_job(&symmetric_controls, "time_reversal")),
        canonical_id(&base)
    );
    let error = refused(&with(&base, "/cell/relax/symmetry", json!("auto")));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("cell.relax.symmetry"), "{error}");
    // A mesh reduced by a group the relaxation does not hold is refused, and
    // the first way through holds it.
    let unheld = molecule_job(&tight, "space_group");
    let error = refused(&unheld);
    assert!(
        error
            .to_string()
            .contains("cell.relax.symmetry = \"detect\""),
        "{error}"
    );
    let ways = workflow::remediation::for_error(&error, &spec(&unheld));
    let patch = ways[0].patch_ops().expect("a patch");
    let mut patched = unheld.clone();
    qemicore::common::schema::remediation::apply(&mut patched, patch).expect("applies");
    assert_eq!(patched["cell"]["relax"]["symmetry"], "detect");
    assert!(workflow::plan(&spec(&patched), u64::MAX).is_ok());
}

/// **Diamond silicon holding Fd-3m relaxes its lattice constant alone**, to
/// the lattice the shape-held relaxation reaches, and so does a relaxation
/// holding nothing.
#[test]
fn a_silicon_relaxation_holding_its_space_group_frees_the_lattice_constant_alone() {
    let common = json!({"max_stress_gpa": 0.5, "reference_tolerance": 0.005});
    let mut symmetric_controls = common.clone();
    symmetric_controls["symmetry"] = json!("detect");
    let mut shape_controls = common.clone();
    shape_controls["fixed_shape"] = json!(true);
    let symmetric_result = run(&relax_job(SILICON_EXPANDED, &symmetric_controls));
    let shape_result = run(&relax_job(SILICON_EXPANDED, &shape_controls));
    let free_result = run(&relax_job(SILICON_EXPANDED, &common));
    let symmetric = relaxation(&symmetric_result);
    let shape = relaxation(&shape_result);
    let free = relaxation(&free_result);
    let held = symmetric.symmetry.as_ref().expect("the symmetry record");
    assert_eq!(held.operations, 48);
    assert_eq!(held.point_group, "m-3m");
    assert_eq!((held.free_internal, held.free_strain), (0, 1));
    assert_eq!(held.unconstrained_dimension, 9);
    assert_eq!(symmetric.free_dimension, 1);
    assert_eq!(shape.free_dimension, 4);
    assert_eq!(free.free_dimension, 9);
    for record in [symmetric, shape, free] {
        assert!(record.converged && record.max_stress_gpa <= 0.5);
        for angle in record.angles_deg {
            assert!((angle - 60.0).abs() < 1e-6, "{angle}");
        }
    }
    // The same cubic cell: the stress and forces of the symmetric start are
    // symmetric, so the three walks are one walk to round-off, far inside
    // what the 0.5 GPa threshold leaves free (a strain of ~2e-3).
    let a = symmetric.lengths_bohr[0];
    for other in [shape, free] {
        assert!(
            (other.lengths_bohr[0] / a - 1.0).abs() < 1e-8,
            "{} against {a}",
            other.lengths_bohr[0]
        );
    }
    // Fd-3m holds the atoms at their sites and the cell cubic, to round-off.
    assert_eq!(symmetric.fractional[0], [0.0; 3]);
    for k in 0..3 {
        assert!((symmetric.fractional[1][k] - 0.25).abs() < 1e-12);
    }
    eprintln!(
        "Si: lattice length {a:.6} Bohr with Fd-3m ({} variable, {} evaluations); fixed shape \
         {:.6} ({} variables, {} evaluations); free {:.6} ({} variables, {} evaluations)",
        symmetric.free_dimension,
        symmetric.evaluations,
        shape.lengths_bohr[0],
        shape.free_dimension,
        shape.evaluations,
        free.lengths_bohr[0],
        free.free_dimension,
        free.evaluations
    );
}

/// **The atoms of a held cell relax where the engine has no stress**: on a
/// slab and with a Hubbard term, from the forces, with the engine's refusal
/// of the stress on the record and as a warning; with the cell free to move
/// both stay refused, with a way through that holds it.
#[test]
fn a_slab_and_a_hubbard_term_relax_their_atoms_in_a_held_cell() {
    let held = json!({"strain_mask": CELL_HELD, "symmetry": "detect"});
    let slab = with(
        &molecule_job(&held, "time_reversal"),
        "/cell/periodic",
        json!([true, true, false]),
    );
    let result = run(&slab);
    let record = relaxation(&result);
    assert!(record.converged, "{}", record.stop);
    let text = record.stress_unavailable.as_deref().expect("the refusal");
    let block = result.plane_wave.as_ref().unwrap();
    assert!(block.stress.is_none());
    assert_eq!(block.stress_refusal.as_deref(), Some(text));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_STRESS_UNAVAILABLE" && w.message == text)
    );
    assert_eq!(record.held_stress_ha_per_bohr3, 0.0);
    assert!(bond(record) < STARTING_BOND - 0.1, "{}", bond(record));
    let symmetry = record.symmetry.as_ref().expect("the symmetry record");
    assert_eq!(symmetry.free_internal, 1);

    // Silicon with U on 3p in a held cell: its forces vanish by symmetry, so
    // the start is the answer, at one evaluation.
    let hubbard = with(
        &relax_job(SILICON_EXPANDED, &json!({"strain_mask": CELL_HELD})),
        "/cell/plane_wave/hubbard",
        json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
    );
    let result = run(&hubbard);
    let record = relaxation(&result);
    assert!(record.converged && record.evaluations == 1);
    assert!(
        record
            .stress_unavailable
            .as_deref()
            .is_some_and(|t| t.contains("Hubbard")),
        "{:?}",
        record.stress_unavailable
    );

    // A cell free to move is refused for both, with the held cell as the way
    // through.
    for document in [
        with(
            &slab,
            "/cell/relax/strain_mask",
            json!([false, false, false, false, false, false]),
        ),
        with(
            &hubbard,
            "/cell/relax/strain_mask",
            json!([false, false, false, false, false, false]),
        ),
    ] {
        let error = refused(&document);
        assert!(error.to_string().contains("a cell free to move"), "{error}");
        let ways = workflow::remediation::for_error(&error, &spec(&document));
        let patch = ways[0].patch_ops().expect("a patch");
        let mut patched = document.clone();
        qemicore::common::schema::remediation::apply(&mut patched, patch).expect("applies");
        assert!(workflow::plan(&spec(&patched), u64::MAX).is_ok());
    }
}
