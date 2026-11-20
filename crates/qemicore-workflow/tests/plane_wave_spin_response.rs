//! Plane-wave cell jobs of the Phase-3 engines through the job layer:
//! forces and stress of a hybrid ground state, the non-collinear and
//! spin–orbit-coupled ground state, DFPT at Γ and periodic G₀W₀ (research
//! track).
//!
//! The engines are validated where they live (`qemicore-pw/tests/
//! hybrid_derivatives.rs`, `noncollinear.rs`, `spin_orbit.rs`, `dfpt.rs`,
//! `qemicore-wannier/tests/gw.rs`). What is held here is the wiring: a job
//! reaches the engine with the settings it describes and returns its numbers
//! to the bit, and every combination the engines do not compute is refused
//! at the door, the same from the run, the plan and the identity-bearing
//! document.
//!
//! Every cell is far below converged so the suite stays fast in debug. No
//! number here is a converged one.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::single_match_else,
    reason = "engine output is compared to the bit; one scenario per function; documents built by value; small fixed tensors indexed"
)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::units::Energy;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_pbc::{poscar, pseudo::library};
use qemicore_pw::scf::{self, Settings};
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

/// Bohr in Ångström: POSCAR scale lines that let the vectors be in Bohr.
const SCALE: &str = "0.529177210903";

/// H2 off-centre in a 6 Bohr box, as the engine's own hybrid-derivative test.
fn hydrogen_box() -> String {
    let h = 0.7 / 6.0;
    format!(
        "H2\n{SCALE}\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n0.52 0.49 {}\n0.5 0.5 {}\n",
        0.5 - h,
        0.5 + h
    )
}

/// One atom of element `symbol` at the centre of a cube of `edge` Bohr.
fn atom_box(symbol: &str, edge: f64) -> String {
    format!(
        "{symbol}\n{SCALE}\n{edge} 0 0\n0 {edge} 0\n0 0 {edge}\n{symbol}\n1\nDirect\n0.5 0.5 0.5\n"
    )
}

/// AlP (zinc blende) at a = 10.3 Bohr, fcc primitive setting.
fn aluminium_phosphide() -> String {
    format!(
        "AlP\n{SCALE}\n0 5.15 5.15\n5.15 0 5.15\n5.15 5.15 0\nAl P\n1 1\nDirect\n0 0 0\n0.25 0.25 0.25\n"
    )
}

/// Silicon at a = 10.26 Bohr, as the engine's own G0W0 test.
fn silicon() -> String {
    format!(
        "Si\n{SCALE}\n0 5.13 5.13\n5.13 0 5.13\n5.13 5.13 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n"
    )
}

fn job(geometry: &str, functional: &str, prop: &str, cell: Value) -> Value {
    let mut cell = cell;
    cell["periodic"] = json!([true, true, true]);
    json!({
        "mol": {"geom": geometry, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": functional},
        "cell": cell,
        "task": {"prop": prop}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).unwrap_or_else(|e| panic!("refused: {e}"));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

#[test]
fn a_pbe0_gradient_job_carries_the_engine_forces_and_exact_exchange_stress() {
    let geometry = hydrogen_box();
    let document = job(
        &geometry,
        "PBE0",
        "gradient",
        json!({"plane_wave": {
            "cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]}, "allow_low_cutoff": true,
            "extra_bands": 1, "allow_functional_mismatch": true, "exchange": {"tolerance": 1e-6}
        }}),
    );
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let forces = block.forces.as_ref().expect("forces");
    let stress = block.stress.as_ref().expect("stress");
    let exchange = stress.exact_exchange.expect("the exact-exchange part");
    // The engine, called directly with the settings the job stands for.
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, &geometry, [true; 3]).expect("a crystal");
    let mut direct = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    direct.allow_low_cutoff = true;
    direct.allow_functional_mismatch = true;
    direct.extra_bands = 1;
    direct.exchange.tolerance = 1e-6;
    let ground = scf::run(&ctx, &crystal, &Pbe0, &direct).expect("the engine's hybrid");
    let engine_forces = qemicore_pw::forces::run(&ctx, &ground).expect("forces");
    let engine_stress = qemicore_pw::stress::run(&ctx, &Pbe0, &ground).expect("stress");
    assert_eq!(forces.total, engine_forces.total);
    assert_eq!(stress.total_ha_per_bohr3, engine_stress.total);
    assert_eq!(exchange, engine_stress.exact_exchange);
    assert!(exchange[0][0].abs() > 0.0);
    let gradient = result.gradient.as_ref().expect("the gradient block");
    assert_eq!(gradient.components[0][0], -engine_forces.total[0][0]);
    assert!(block.stress_refusal.is_none());
    // A semilocal stress block carries no exact-exchange member.
    let semilocal = run(&job(
        &geometry,
        "PBE",
        "gradient",
        json!({"plane_wave": {"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]},
            "allow_low_cutoff": true, "extra_bands": 1}}),
    ));
    let plain = semilocal.plane_wave.as_ref().unwrap().stress.unwrap();
    assert!(plain.exact_exchange.is_none());
    let text = serde_json::to_string(&semilocal).unwrap();
    assert!(!text.contains("exact_exchange\":["), "{text}");
}

fn hydrogen_atom(spin: Value) -> Value {
    let mut plane_wave = json!({
        "cutoff_ha": 4.0, "kmesh": {"divisions": [1, 1, 1]}, "allow_low_cutoff": true,
        "extra_bands": 1
    });
    let mut cell = json!({});
    if spin.get("polarised").is_some() {
        plane_wave["spin"] = spin;
    } else if let Some(members) = spin.as_object() {
        for (key, value) in members {
            cell[key] = value.clone();
        }
    }
    cell["plane_wave"] = plane_wave;
    job(&atom_box("H", 7.0), "PBE", "energy", cell)
}

#[test]
fn a_hydrogen_atom_with_its_moment_along_z_is_the_collinear_atom() {
    let collinear = run(&hydrogen_atom(json!({
        "polarised": true, "initial_moment": 1.0, "fixed_moment": 1.0
    })));
    let document = hydrogen_atom(json!({"spin": "noncollinear", "moments": [[0.0, 0.0, 1.0]]}));
    let spinor = run(&document);
    let block = spinor.plane_wave.as_ref().expect("a plane-wave block");
    let spin = block.noncollinear.as_ref().expect("the spin record");
    println!(
        "H: collinear {:.10} Ha, spinor {:.10} Ha, moment {:?}",
        collinear.energy.total, spinor.energy.total, spin.magnetisation
    );
    assert!((spinor.energy.total - collinear.energy.total).abs() < 1e-7);
    assert!((spin.magnetisation[2] - 1.0).abs() < 1e-6);
    assert!((spin.magnitude - 1.0).abs() < 1e-6);
    assert!(!spin.spin_orbit && !spin.time_reversal_invariant);
    assert_eq!(spin.collection, library::COLLECTION);
    assert_eq!(spin.quantisation_axis, Some([0.0, 0.0, 1.0]));
    assert_eq!(spin.site_moments.len(), 1);
    assert!(spin.site_moments[0][2] > 0.5);
    // The resolved members are written back; the spelling is one.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let cell = canonical.cell.as_ref().unwrap();
    assert_eq!(cell.spin.as_deref(), Some("noncollinear"));
    assert_eq!(cell.spin_orbit, Some(false));
    let report = qemicore_common::report::markdown::render(&spinor).expect("report");
    assert!(report.contains("Non-collinear magnetism"));
}

#[test]
fn argon_with_spin_orbit_coupling_runs_on_the_fully_relativistic_set() {
    let document = job(
        &atom_box("Ar", 7.0),
        "PBE",
        "energy",
        json!({"spin": "noncollinear", "spin_orbit": true, "plane_wave": {
            "cutoff_ha": 8.0, "kmesh": {"divisions": [1, 1, 1]}, "allow_low_cutoff": true,
            "extra_bands": 2
        }}),
    );
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let spin = block.noncollinear.as_ref().expect("the spin record");
    assert!(spin.spin_orbit && spin.time_reversal_invariant);
    assert_eq!(spin.collection, library::FR_COLLECTION);
    assert_eq!(spin.absolute_magnetisation, 0.0);
    let levels = block.kpoints[0].eigenvalues_ha.as_ref().expect("levels")[0].clone();
    // Kramers pairs, and the 3p level split by the coupling.
    for pair in levels.chunks_exact(2) {
        assert!((pair[0] - pair[1]).abs() < 1e-7, "{pair:?}");
    }
    let p_half = 0.5 * (levels[2] + levels[3]);
    let p_three_halves = 0.25 * (levels[4] + levels[5] + levels[6] + levels[7]);
    assert!(p_three_halves > p_half);
}

#[test]
fn what_a_spinor_run_cannot_compute_is_refused_at_the_door() {
    for prop in ["dos", "phonons", "dielectric", "gw", "downfold"] {
        let mut document = hydrogen_atom(json!({"spin": "noncollinear", "spin_orbit": true}));
        document["task"]["prop"] = json!(prop);
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{prop}: {error}");
        assert!(
            error.to_string().contains("non-collinear ground state"),
            "{prop}: {error}"
        );
    }
    let stray = hydrogen_atom(json!({"moments": [[0.0, 0.0, 1.0]]}));
    assert!(
        matches!(refused(&stray), QError::InvalidInput { field, .. } if field == "cell.moments")
    );
    let stray = hydrogen_atom(json!({"spin_orbit": true}));
    assert!(
        matches!(refused(&stray), QError::InvalidInput { field, .. } if field == "cell.spin_orbit")
    );
    let wrong = hydrogen_atom(json!({"spin": "collinear"}));
    assert!(matches!(refused(&wrong), QError::InvalidInput { field, .. } if field == "cell.spin"));
    let count = hydrogen_atom(
        json!({"spin": "noncollinear", "moments": [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]}),
    );
    assert!(
        matches!(refused(&count), QError::InvalidInput { field, .. } if field == "cell.moments")
    );
    let mut held = hydrogen_atom(json!({"spin": "noncollinear"}));
    held["task"]["prop"] = json!("optimize");
    held["cell"]["relax"] = json!({"symmetry": "detect"});
    assert!(
        refused(&held)
            .to_string()
            .contains("magnetic space groups are not implemented")
    );
    let mut hybrid = hydrogen_atom(json!({"spin": "noncollinear"}));
    hybrid["method"]["functional"] = json!("PBE0");
    hybrid["cell"]["plane_wave"]["allow_functional_mismatch"] = json!(true);
    assert_eq!(refused(&hybrid).code(), "UNSUPPORTED");
}

/// Hydrogen chloride in an oblique 6-Bohr box (no inversion centre), as the
/// engine's own non-collinear derivative test builds it.
fn hydrogen_chloride_box() -> String {
    format!(
        "HCl\n{SCALE}\n6 0 0\n0.5 6.3 0\n-0.4 0.3 6.6\nH Cl\n1 1\nDirect\n0.42 0.45 0.4\n0.55 0.52 0.6\n"
    )
}

/// The spinor settings a tiny non-collinear job stands for.
fn spinor_settings(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 1;
    settings.spin = scf::Spin::NonCollinear;
    settings
}

/// **Forces and stress of hydrogen chloride with spin–orbit coupling**: the
/// job's are the engine's `run_noncollinear` ones on the same ground state,
/// to the bit, with the gradient their negative.
#[test]
fn a_spin_orbit_gradient_job_carries_the_spinor_forces_and_stress() {
    let geometry = hydrogen_chloride_box();
    let document = job(
        &geometry,
        "PBE",
        "gradient",
        json!({"spin": "noncollinear", "spin_orbit": true, "plane_wave": {
            "cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]}, "allow_low_cutoff": true,
            "extra_bands": 1
        }}),
    );
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    assert!(block.noncollinear.as_ref().expect("spin record").spin_orbit);
    let forces = block.forces.as_ref().expect("forces");
    let stress = block.stress.as_ref().expect("stress");
    assert!(block.stress_refusal.is_none());
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, &geometry, [true; 3]).expect("a crystal");
    let mut options = qemicore_pw::noncollinear::Options::new(vec![[0.0; 3]; 2]);
    options.spin_orbit = true;
    let ground =
        qemicore_pw::noncollinear::run(&ctx, &crystal, &Pbe, &spinor_settings(3.0), &options)
            .expect("the engine's spinor ground state");
    let engine_forces = qemicore_pw::forces::run_noncollinear(&ctx, &ground).expect("forces");
    let engine_stress = qemicore_pw::stress::run_noncollinear(&ctx, &Pbe, &ground).expect("stress");
    assert_eq!(forces.total, engine_forces.total);
    assert_eq!(stress.total_ha_per_bohr3, engine_stress.total);
    let gradient = result.gradient.as_ref().expect("the gradient block");
    assert_eq!(gradient.components[1][0], -engine_forces.total[1][0]);
    assert!(forces.total[1].iter().any(|f| f.abs() > 1e-4), "{forces:?}");
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("no error is estimated for forces"))
    );
}

/// **Spinor bands of a tilted magnetic hydrogen atom**: one channel, the
/// engine's `bands::run_noncollinear` levels to the bit, and `E(k) =
/// E(−k)`.
#[test]
fn a_spinor_bands_job_of_a_tilted_atom_is_the_engine_band_structure() {
    let geometry = format!("H\n{SCALE}\n7 0 0\n0 7 0\n0 0 7\nH\n1\nDirect\n0.45 0.5 0.52\n");
    let k = [0.13, -0.21, 0.08];
    let path = vec![[0.0; 3], k, k.map(|x: f64| -x)];
    let document = job(
        &geometry,
        "PBE",
        "bands",
        json!({"spin": "noncollinear", "moments": [[0.3, -0.2, 0.4]],
            "bands": {"kpoints": path, "bands": 4},
            "plane_wave": {"cutoff_ha": 4.0, "kmesh": {"divisions": [1, 1, 1]},
                "allow_low_cutoff": true, "extra_bands": 1}}),
    );
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let bands = block.band_structure.as_ref().expect("a band structure");
    assert!(
        bands.eigenvalues_ha.iter().all(|k| k.len() == 1),
        "one channel"
    );
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, &geometry, [true; 3]).expect("a crystal");
    let ground = qemicore_pw::noncollinear::run(
        &ctx,
        &crystal,
        &Pbe,
        &spinor_settings(4.0),
        &qemicore_pw::noncollinear::Options::new(vec![[0.3, -0.2, 0.4]]),
    )
    .expect("the engine's spinor ground state");
    let engine = qemicore_pw::bands::run_noncollinear(&ctx, &ground, &path, 4).expect("bands");
    assert_eq!(bands.eigenvalues_ha, engine.eigenvalues);
    for (a, b) in bands.eigenvalues_ha[1][0]
        .iter()
        .zip(&bands.eigenvalues_ha[2][0])
    {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }
}

/// H₂ stretched to 1.8 Bohr in a 6-Bohr box.
fn stretched_hydrogen() -> String {
    let h = 0.9 / 6.0;
    format!(
        "H2\n{SCALE}\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n0.5 0.5 {}\n0.5 0.5 {}\n",
        0.5 - h,
        0.5 + h
    )
}

fn hydrogen_relaxation(cell: Value) -> Value {
    let mut cell = cell;
    cell["plane_wave"] = json!({"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]},
        "allow_low_cutoff": true, "extra_bands": 1});
    cell["relax"] =
        json!({"strain_mask": [true, true, true, true, true, true], "max_force_ha_per_bohr": 1e-3});
    job(&stretched_hydrogen(), "PBE", "optimize", cell)
}

fn bond_of(result: &CalcResult) -> f64 {
    let record = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.relaxation.as_ref())
        .expect("a relaxation record");
    assert!(record.converged, "{}", record.stop);
    let lattice = record.lattice_bohr;
    let d: Vec<f64> = (0..3)
        .map(|x| record.fractional[1][x] - record.fractional[0][x])
        .collect();
    let cartesian: Vec<f64> = (0..3)
        .map(|x| (0..3).map(|i| d[i] * lattice[i][x]).sum::<f64>())
        .collect();
    cartesian.iter().map(|c| c * c).sum::<f64>().sqrt()
}

/// **A spinor relaxation**: the atoms of a non-magnetic H₂ relaxed with
/// spin–orbit coupling on the fully relativistic set reach the bond of the
/// unpolarised collinear relaxation (1.98 Bohr at this 3 Ha cutoff, far
/// from the converged bond), the forces at the end below the threshold,
/// with the spin record of the final ground state.
#[test]
fn a_spinor_relaxation_reaches_the_collinear_bond_of_a_closed_shell() {
    let spinor = run(&hydrogen_relaxation(
        json!({"spin": "noncollinear", "spin_orbit": true}),
    ));
    let collinear = run(&hydrogen_relaxation(json!({})));
    let (a, b) = (bond_of(&spinor), bond_of(&collinear));
    println!("H2 bond: spinor {a:.6} Bohr, collinear {b:.6} Bohr");
    // At this crude cutoff the bond lengthens; what matters is that it moved.
    assert!((a - 1.8).abs() > 0.05, "the bond moved from 1.8 Bohr: {a}");
    assert!((a - b).abs() < 2e-3, "{a} vs {b}");
    let block = spinor.plane_wave.as_ref().unwrap();
    assert!(block.noncollinear.as_ref().unwrap().spin_orbit);
    let gradient = spinor.gradient.as_ref().expect("the final gradient");
    assert!(gradient.max_component < 1e-3);
}

fn silicon_dfpt_phonons(phonons: Value) -> Value {
    job(
        &silicon(),
        "PBE",
        "phonons",
        json!({"phonons": phonons, "plane_wave": {
            "cutoff_ha": 2.5, "kmesh": {"divisions": [1, 1, 1], "half_shift": [true, true, true]},
            "allow_low_cutoff": true, "extra_bands": 1, "energy_tolerance_ha": 1e-9,
            "density_tolerance": 1e-7
        }}),
    )
}

/// **DFPT phonons of silicon at the zone centre**: `cell.phonons.method =
/// "dfpt"` on a 1×1×1 grid runs the finite-q response at Γ, the
/// reciprocal transform and what is built on it — three acoustic modes at
/// zero (the sum rule imposed), three real optical modes, a dispersion
/// along the path, and (one element, no charges) the mesh, density of states
/// and thermodynamics; the canonical document writes the method and grid
/// back, and a finite-displacement document keeps its identity.
#[test]
fn a_dfpt_phonon_job_of_silicon_reaches_the_reciprocal_interpolation() {
    let document = silicon_dfpt_phonons(json!({
        "method": "dfpt", "q_grid": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 1e-4,
        "path": {"vertices": [{"label": "G", "q": [0.0, 0.0, 0.0]},
            {"label": "X", "q": [0.5, 0.0, 0.5]}], "intervals": 2}
    }));
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    assert!(block.phonons.is_none(), "no displaced supercells");
    assert!(block.dfpt.is_none(), "one element: no field response");
    let phonons = block.dfpt_phonons.as_ref().expect("the DFPT phonons");
    assert_eq!(phonons.q_grid, [1, 1, 1]);
    assert_eq!(phonons.points.len(), 1);
    assert_eq!(phonons.points[0].q, [0.0; 3]);
    assert!(phonons.points[0].gap_ha > 0.0);
    assert!(phonons.dipoles.is_none() && phonons.mesh_omitted.is_none());
    let w = &phonons.gamma.frequencies_ha;
    assert_eq!(w.len(), 6);
    println!(
        "Si Γ (DFPT, 1x1x1): {:?} cm^-1",
        phonons.gamma.wavenumbers_cm1
    );
    assert!(w[..3].iter().all(|x| x.abs() < 1e-6), "{w:?}");
    // Three real optical modes; the single shifted k point (L) breaks the
    // cubic degeneracy at this crude sampling.
    assert!(w[3] > 1e-4, "{w:?}");
    let mesh = phonons.mesh.as_ref().expect("a mesh");
    assert_eq!(mesh.points, 8);
    assert!(phonons.dos.is_some() && phonons.thermodynamics.is_some());
    let dispersion = phonons.dispersion.as_ref().expect("a dispersion");
    assert_eq!(dispersion.frequencies_ha.len(), 3);
    assert!(
        phonons
            .omitted
            .iter()
            .any(|o| o.contains("force constants beyond the grid's supercell"))
    );
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.cell.unwrap().phonons.unwrap();
    assert_eq!(written.method.as_deref(), Some("dfpt"));
    assert_eq!(written.q_grid, Some([1, 1, 1]));
    assert_eq!(written.supercell, [0; 3]);
    let text = serde_json::to_string(&written).unwrap();
    assert!(!text.contains("supercell"), "{text}");
}

/// What a DFPT phonon job cannot take is refused before anything runs, and
/// finite displacement keeps refusing a grid.
#[test]
fn what_dfpt_phonons_cannot_take_is_refused_at_the_door() {
    let base = json!({"method": "dfpt", "q_grid": [2, 2, 2], "mesh": [2, 2, 2],
        "broadening_ha": 1e-4});
    for (member, value) in [
        ("supercell", json!([1, 1, 1])),
        ("step_bohr", json!(0.01)),
        ("symmetry", json!("detect")),
        ("nac_directions", json!([[0.0, 0.0, 1.0]])),
        ("born", json!("dfpt")),
    ] {
        let mut block = base.clone();
        block[member] = value;
        let error = refused(&silicon_dfpt_phonons(block));
        let field = format!("cell.phonons.{member}");
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if *f == field),
            "{member}: {error}"
        );
    }
    let mut missing = base.clone();
    missing.as_object_mut().unwrap().remove("q_grid");
    assert!(matches!(refused(&silicon_dfpt_phonons(missing)),
        QError::InvalidInput { field, .. } if field == "cell.phonons.q_grid"));
    let mut large = base.clone();
    large["q_grid"] = json!([5, 5, 5]);
    assert!(matches!(refused(&silicon_dfpt_phonons(large)),
        QError::InvalidInput { field, .. } if field == "cell.phonons.q_grid"));
    let mut unknown = base.clone();
    unknown["method"] = json!("frozen_phonon");
    assert!(matches!(refused(&silicon_dfpt_phonons(unknown)),
        QError::InvalidInput { field, .. } if field == "cell.phonons.method"));
    let stray = silicon_dfpt_phonons(json!({"supercell": [1, 1, 1], "q_grid": [1, 1, 1],
        "mesh": [2, 2, 2], "broadening_ha": 1e-4}));
    assert!(matches!(refused(&stray),
        QError::InvalidInput { field, .. } if field == "cell.phonons.q_grid"));
    let mut metal = silicon_dfpt_phonons(base);
    metal["cell"]["plane_wave"]["occupations"] = json!({"kind": "gaussian", "width_ha": 0.01});
    let error = refused(&metal);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("phonons at finite wave vector"),
        "{error}"
    );
}

/// **A polar crystal's DFPT phonons**: AlP on a 1×1×1 grid takes the Born
/// charges and ε∞ of the zone-centre field response into the dipole–dipole
/// term, records the response, and leaves the mesh out with the reason —
/// or, at this crude sampling, has the charges refused by the term's
/// neutrality check, which they reached.
#[test]
#[ignore = "about a minute in a debug build: the field response and six finite-q responses of AlP; run with --ignored"]
fn a_polar_dfpt_phonon_job_separates_the_dipole_dipole_term() {
    let document = aluminium_phosphide_job(
        "phonons",
        json!({"phonons": {"method": "dfpt", "q_grid": [1, 1, 1], "mesh": [2, 2, 2],
            "broadening_ha": 1e-4,
            "path": {"vertices": [{"label": "G", "q": [0.0, 0.0, 0.0]},
                {"label": "X", "q": [0.5, 0.0, 0.5]}], "intervals": 2}}}),
    );
    let result = execute(&Ctx::new(), &spec(&document)).expect("a result");
    // At this cutoff and single k point the computed charges are far from
    // neutral, and the dipole-dipole term refuses them by name: they reached
    // the transform. A converged cell (near-neutral charges) runs through.
    if result.status == Status::Fail {
        let error = result.error.as_ref().expect("an error");
        assert!(
            matches!(error, QError::InvalidInput { field, message }
                if field == "phonons.born_charges" && message.contains("neutrality")),
            "{error}"
        );
        return;
    }
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let response = block.dfpt.as_ref().expect("the field response");
    assert_eq!(response.requested_by, "phonons");
    let phonons = block.dfpt_phonons.as_ref().expect("the DFPT phonons");
    let dipoles = phonons.dipoles.as_ref().expect("the dipole-dipole term");
    assert_eq!(dipoles.born_charges.len(), 2);
    assert!(phonons.mesh.is_none() && phonons.thermodynamics.is_none());
    assert!(phonons.mesh_omitted.as_ref().unwrap().contains("polar"));
    let dispersion = phonons.dispersion.as_ref().expect("a dispersion");
    // Leaving Γ the longitudinal optical branch carries the splitting.
    let gamma = &dispersion.frequencies_ha[0];
    assert!(gamma[5] > gamma[4] + 1e-6, "{gamma:?}");
}

fn aluminium_phosphide_job(prop: &str, extra: Value) -> Value {
    let mut cell = json!({"plane_wave": {
        "cutoff_ha": 2.5, "kmesh": {"divisions": [1, 1, 1], "half_shift": [true, true, true]},
        "allow_low_cutoff": true, "extra_bands": 1, "energy_tolerance_ha": 1e-9,
        "density_tolerance": 1e-7
    }});
    for (key, value) in extra.as_object().unwrap() {
        cell[key] = value.clone();
    }
    job(&aluminium_phosphide(), "PBE", prop, cell)
}

#[test]
fn a_dfpt_dielectric_job_carries_the_field_response() {
    let document = aluminium_phosphide_job("dielectric", json!({"dielectric": {"method": "dfpt"}}));
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let response = block.dfpt.as_ref().expect("the DFPT block");
    assert!(
        block.dielectric.is_none(),
        "no random-phase tensor beside it"
    );
    assert_eq!(response.requested_by, "dielectric");
    // The engine's numbers, copied: a symmetric tensor and the charges'
    // sum rule as the block states it.
    let epsilon = response.epsilon_infinity;
    for a in 0..3 {
        for b in 0..3 {
            assert!((epsilon[a][b] - epsilon[b][a]).abs() < 1e-6);
        }
    }
    let mut largest = 0.0_f64;
    for g in 0..3 {
        for b in 0..3 {
            let sum: f64 = response.born_charges.iter().map(|z| z[g][b]).sum();
            largest = largest.max(sum.abs());
        }
    }
    assert!((largest - response.neutrality_defect).abs() < 1e-12);
    assert!(!response.convergence.is_empty() && !response.omitted.is_empty());
    println!(
        "AlP DFPT: eps {:?}, Z*(Al) {:?}, defect {:e}",
        response.principal, response.born_charges[0][0], response.neutrality_defect
    );
    assert!(response.born_charges[0][0][0] > 1.0 && response.born_charges[1][0][0] < -1.0);
    assert!(response.principal.iter().all(|e| *e > 1.0));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "DIELECTRIC_NOT_CONVERGED")
    );
    // Written back as the method alone.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.cell.unwrap().dielectric.unwrap();
    assert_eq!(
        written.method,
        Some(qemicore_common::schema::cell::DielectricMethod::Dfpt)
    );
    assert!(written.mesh.is_none() && written.bands.is_none());
    // `method = "rpa"` spelled out is the random-phase job's identity.
    let rpa = aluminium_phosphide_job("dielectric", json!({"dielectric": {"method": "rpa"}}));
    let none = aluminium_phosphide_job("dielectric", json!({}));
    assert_eq!(
        settings::canonical_spec(&spec(&rpa))
            .unwrap()
            .content_hash()
            .unwrap(),
        settings::canonical_spec(&spec(&none))
            .unwrap()
            .content_hash()
            .unwrap()
    );
}

#[test]
#[ignore = "about 75 s in a debug build: the field response and six displaced ground states of AlP; run with --ignored"]
fn phonons_with_dfpt_charges_reach_the_non_analytic_term() {
    let mut document = aluminium_phosphide_job(
        "phonons",
        json!({"phonons": {
            "supercell": [1, 1, 1], "mesh": [1, 1, 1], "broadening_ha": 1e-3,
            "born": "dfpt", "nac_directions": [[1.0, 0.0, 0.0]]
        }}),
    );
    document["cell"]["plane_wave"]["kmesh"] = json!({"divisions": [1, 1, 1]});
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.cell.unwrap().phonons.unwrap();
    assert_eq!(written.born.as_deref(), Some("dfpt"));
    assert!(written.born_charges.is_none());
    let result = execute(&Ctx::new(), &spec(&document)).expect("a result");
    // At this cutoff and mesh the computed charges are far from neutral, and
    // the non-analytic term refuses them by name: they reached it. A
    // converged cell (near-neutral charges) splits the modes instead.
    match result.status {
        Status::Fail => {
            let error = result.error.as_ref().expect("an error");
            assert!(
                matches!(error, QError::InvalidInput { field, message }
                    if field == "phonons.born_charges" && message.contains("neutrality")),
                "{error}"
            );
        }
        _ => {
            let block = result.plane_wave.as_ref().expect("a plane-wave block");
            let response = block.dfpt.as_ref().expect("the charges' response");
            assert_eq!(response.requested_by, "phonons");
            let phonons = block.phonons.as_ref().expect("phonons");
            let zone = phonons.zone_centre.first().expect("one direction");
            let top = |modes: &[f64]| modes.iter().copied().fold(f64::MIN, f64::max);
            assert!(top(&zone.modes.frequencies_ha) > top(&zone.analytic.frequencies_ha));
        }
    }
}

#[test]
fn what_dfpt_cannot_treat_is_refused_at_the_door() {
    let mesh = aluminium_phosphide_job(
        "dielectric",
        json!({"dielectric": {"method": "dfpt", "mesh": [2, 2, 2]}}),
    );
    assert!(
        matches!(refused(&mesh), QError::InvalidInput { field, .. } if field == "cell.dielectric.mesh")
    );
    let mut smeared =
        aluminium_phosphide_job("dielectric", json!({"dielectric": {"method": "dfpt"}}));
    smeared["cell"]["plane_wave"]["occupations"] = json!({"kind": "fermi_dirac", "width_ha": 0.01});
    let error = refused(&smeared);
    assert!(
        error
            .to_string()
            .contains("density-functional perturbation theory"),
        "{error}"
    );
    let phonons = |extra: Value| {
        let mut block = json!({"supercell": [1, 1, 1], "mesh": [1, 1, 1], "broadening_ha": 1e-3});
        for (key, value) in extra.as_object().unwrap() {
            block[key] = value.clone();
        }
        let mut document = aluminium_phosphide_job("phonons", json!({"phonons": block}));
        document["cell"]["plane_wave"]["kmesh"] = json!({"divisions": [1, 1, 1]});
        document
    };
    let both = phonons(json!({"born": "dfpt", "nac_directions": [[1.0, 0.0, 0.0]],
        "epsilon_infinity": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]}));
    assert!(
        matches!(refused(&both), QError::InvalidInput { field, .. } if field == "cell.phonons.epsilon_infinity")
    );
    let directionless = phonons(json!({"born": "dfpt"}));
    assert!(
        matches!(refused(&directionless), QError::InvalidInput { field, .. } if field == "cell.phonons.nac_directions")
    );
    let unknown = phonons(json!({"born": "supplied", "nac_directions": [[1.0, 0.0, 0.0]]}));
    assert!(
        matches!(refused(&unknown), QError::InvalidInput { field, .. } if field == "cell.phonons.born")
    );
}

fn silicon_gw(gw: Value) -> Value {
    job(
        &silicon(),
        "PBE",
        "gw",
        json!({"plane_wave": {
            "cutoff_ha": 4.0, "kmesh": {"divisions": [2, 2, 2]}, "allow_low_cutoff": true,
            "energy_tolerance_ha": 1e-6, "density_tolerance": 1e-4, "symmetry": "space_group"
        }, "gw": gw}),
    )
}

#[test]
#[ignore = "about 40 s in a debug build: a 2³ silicon ground state, eleven bands on the full mesh and the polarisation at every node; run with --ignored"]
fn a_periodic_g0w0_job_is_the_engine_quasiparticles_to_the_bit() {
    let document = silicon_gw(json!({"bands": 10, "cutoff_ha": 2.0}));
    let result = run(&document);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let gw = block.gw.as_deref().expect("the G0W0 block");
    assert_eq!(gw.track, "research");
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, &silicon(), [true; 3]).expect("a crystal");
    let mut direct = Settings::new(Energy::hartree(4.0), [2, 2, 2]);
    direct.allow_low_cutoff = true;
    direct.energy_tolerance = 1e-6;
    direct.density_tolerance = 1e-4;
    direct.symmetry = scf::Symmetry::SpaceGroup;
    let ground = scf::run(&ctx, &crystal, &Pbe, &direct).expect("ground state");
    let engine = qemicore_wannier::gw::run(
        &ctx,
        &ground,
        &qemicore_wannier::gw::Controls::new([2; 3], 10, 2.0),
    )
    .expect("the engine's G0W0");
    assert_eq!(gw.quasiparticles.len(), engine.quasiparticles.len());
    for (ours, theirs) in gw.quasiparticles.iter().zip(&engine.quasiparticles) {
        assert_eq!(ours.energy.to_bits(), theirs.energy.to_bits());
    }
    assert!(gw.gap.expect("both edges") > gw.kohn_sham_gap);
}

/// `cell.gw.bse` on a Γ-only G₀W₀ of silicon (eight bands, the library
/// test's `gamma_controls` window of four and four): the excitons on the
/// job's own states and levels, the quasiparticle energies those of the job
/// without it to the bit. About 15 s in a debug build (two jobs).
#[test]
fn a_periodic_bse_runs_on_the_g0w0_job_states() {
    let base = json!({"bands": 8, "cutoff_ha": 2.0, "mesh": [1, 1, 1]});
    let mut with = base.clone();
    with["bse"] = json!({"nstates": 3});
    let plain = run(&silicon_gw(base));
    let result = run(&silicon_gw(with));
    let gw = result.plane_wave.as_ref().unwrap().gw.as_deref().unwrap();
    let without = plain.plane_wave.as_ref().unwrap().gw.as_deref().unwrap();
    assert!(without.bse.is_none());
    for (a, b) in gw.quasiparticles.iter().zip(&without.quasiparticles) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    }
    let bse = gw.bse.as_ref().expect("the BSE block");
    assert_eq!(bse.kernel, "singlet");
    assert!(bse.tda);
    assert_eq!(bse.window, [0, 8]);
    assert_eq!(bse.dimension, 16);
    assert_eq!(bse.excitons.len(), 3);
    assert_eq!(bse.levels, "quasiparticle_shift");
    assert!(bse.stability > 0.0 && bse.hermiticity < 1e-10);
    assert!((bse.quasiparticle_gap - bse.excitons[0].energy - bse.binding_energy).abs() < 1e-12);
    let absorption = bse.absorption.as_ref().expect("a bright kernel");
    assert!(absorption.peak_epsilon2 > 0.0);
}

/// What the BSE block cannot take is refused before anything runs.
#[test]
fn what_the_periodic_bse_cannot_take_is_refused_at_the_door() {
    let block = |bse: Value| silicon_gw(json!({"bands": 8, "cutoff_ha": 2.0, "bse": bse}));
    for (bse, field) in [
        (json!({"nstates": 0}), "cell.gw.bse.nstates"),
        (json!({"broadening": -1.0}), "cell.gw.bse.broadening"),
        (json!({"kernel": "quintet"}), "cell.gw.bse.kernel"),
        (json!({"valence": 0}), "cell.gw.bse.valence"),
    ] {
        assert!(
            matches!(refused(&block(bse.clone())), QError::InvalidInput { field: f, .. } if f == field),
            "{bse}"
        );
    }
    let mut unknown = block(json!({}));
    unknown["cell"]["gw"]["bse"]["momentum"] = json!(1);
    assert!(JobSpec::from_json(&unknown.to_string()).is_err());
    let canonical = settings::canonical_spec(&spec(&block(json!({})))).expect("canonical");
    let written = canonical.cell.unwrap().gw.unwrap().bse.unwrap();
    assert_eq!(written.tda, Some(true));
    assert_eq!(written.nstates, Some(5));
    assert_eq!(written.broadening, Some(0.005));
    assert_eq!(written.kernel.as_deref(), Some("singlet"));
    assert_eq!(written.valence, None);
}

#[test]
fn what_periodic_g0w0_cannot_start_from_is_refused_at_the_door() {
    let mut missing = silicon_gw(Value::Null);
    missing["cell"].as_object_mut().unwrap().remove("gw");
    assert!(matches!(refused(&missing), QError::InvalidInput { field, .. } if field == "cell.gw"));
    let mut smeared = silicon_gw(json!({"bands": 10, "cutoff_ha": 2.0}));
    smeared["cell"]["plane_wave"]["occupations"] = json!({"kind": "gaussian", "width_ha": 0.01});
    assert!(
        refused(&smeared)
            .to_string()
            .contains("smeared occupations (a metal)")
    );
    let mut soc = silicon_gw(json!({"bands": 10, "cutoff_ha": 2.0}));
    soc["cell"]["spin"] = json!("noncollinear");
    soc["cell"]["spin_orbit"] = json!(true);
    soc["cell"]["plane_wave"]["symmetry"] = Value::Null;
    assert_eq!(refused(&soc).code(), "UNSUPPORTED");
    let above = silicon_gw(json!({"bands": 10, "cutoff_ha": 5.0}));
    assert!(
        matches!(refused(&above), QError::InvalidInput { field, .. } if field == "cell.gw.cutoff_ha")
    );
    let mut misplaced = silicon_gw(json!({"bands": 10, "cutoff_ha": 2.0}));
    misplaced["task"]["prop"] = json!("energy");
    assert!(
        matches!(refused(&misplaced), QError::InvalidInput { field, .. } if field == "cell.gw")
    );
    // The resolved block is written back.
    let canonical =
        settings::canonical_spec(&spec(&silicon_gw(json!({"bands": 10, "cutoff_ha": 2.0}))))
            .expect("canonical");
    let written = canonical.cell.unwrap().gw.unwrap();
    assert_eq!(written.mesh, Some([2, 2, 2]));
    assert_eq!(written.kpoints, Some(vec![0]));
    assert_eq!(written.solution.as_deref(), Some("linearised"));
    assert_eq!(written.singularity.as_deref(), Some("madelung"));
}
