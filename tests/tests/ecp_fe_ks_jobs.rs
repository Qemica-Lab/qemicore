//! Paired LANL2DZ ECP-RKS/UKS jobs on iron through the public job surface,
//! against PySCF fed the same Fe orbitals and potential.
//!
//! The paired route (extended-envelope integrals, at most four atoms and 32
//! AOs) refused iron's valence-only exchange-correlation until 2026-10-26 as
//! unvalidated. These jobs are the validation:
//!
//! - energies of the spherical d⁵ sextet Fe³⁺ and the closed 3s² 3p⁶ valence
//!   of Fe⁸⁺ (since 2026-10-26);
//! - the FeCl²⁺ sextet (high-spin d⁵ on Fe, 4.5 Bohr, off every axis):
//!   energy, analytic gradient, dipole and quadrupole (since 2026-11-04).
//!   The state has a soft rotation about the bond (lowest real Kohn–Sham
//!   Hessian eigenvalue 2.5e-6 in PBE on the fine grid, where only the grid
//!   breaks the axial symmetry). PySCF's solvers stall on it; the same-grid
//!   reference is PySCF's own DIIS started from qemicore's orbitals, to an
//!   orbital gradient of 1e-10, and PySCF's level-9 analytic gradient
//!   matches a central difference of its energies to 1e-8 Eh/Bohr (the
//!   fixture README has the numbers).
//!
//! All in PBE and B3LYP (VWN5). Not compared, and why: the neutral quintet,
//! whose β d orbital depends on the SCF path (qemicore and PySCF reach B3LYP
//! states 9.7e-3 Eh apart from the same core guess), and the neutral FeCl
//! sextet, whose Fe⁺ occupation is as path dependent. Octupole and
//! hexadecapole moments, optimization, frequencies and resource estimates on
//! iron stay refused by name.
//!
//! References: `tests/fixtures/ecp-ks/pyscf-reference.json` (`lanl2dz`) and
//! `tests/fixtures/ecp-ks/pyscf-iron-molecule.json`. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Same-grid agreement for PBE and B3LYP (VWN5), Hartree. Measured on
/// 2026-10-26: B3LYP within 5.8e-9; PBE within 2.2e-11 since its correlation
/// takes libxc's `LDA_C_PW_MOD` constants, as PySCF's PBE does (3.0e-6 with
/// the 1992 paper's PW92 constants).
const SAME_GRID: f64 = 5e-8;
/// Against PySCF's converged (level 9) reference: the fine grid's own error,
/// largest for the compact Fe⁸⁺ (6.6e-6 Eh in B3LYP).
const CONVERGED: f64 = 1e-5;
/// The same for FeCl²⁺: PySCF's fine-grid error against its level 9 is
/// 1.8e-7 Eh in PBE and 1.7e-8 in B3LYP since 2026-11-05, when iron's 3d
/// region kept its full angular degree. Before, B3LYP was 3.4e-5 off,
/// nearly all B88 exchange.
const FECL_CONVERGED: f64 = 1e-6;

/// Analytic gradient against PySCF's level-9 analytic gradient with grid
/// response, Hartree/Bohr, for both functionals: the fine grid's error in a
/// force, measured 4.3e-6 in PBE and 2.8e-6 in B3LYP on 2026-11-05 (7.0e-6
/// and 3.5e-5 before iron's 3d region kept its full angular degree; the
/// B3LYP excess was B88 exchange). PySCF's gradient points along the bond,
/// as a diatomic's must; qemicore's fine grid is not rotation invariant and
/// leaves a transverse part of the same size. That it is the grid and not
/// the assembly: differences of qemicore's own energies 1e-4 Bohr along x
/// match its analytic components to 2.5e-7 (PBE) and 1.4e-7 (B3LYP), inside
/// the step's truncation (measured 2026-11-04).
const GRADIENT: f64 = 1e-5;
/// Dipole and traceless quadrupole against PySCF's density on qemicore's own
/// grid, atomic units: the assembly. Measured 1.7e-9 in PBE and 3.7e-7 in
/// B3LYP's quadrupole on 2026-11-05; a moment is first order in the residual
/// orbital gradient of either solution, and B3LYP's soft rotation about the
/// bond (eigenvalue 3.2e-6) turns a residual of 1e-10 into that much.
const MOMENT_SAME_GRID: f64 = 1e-6;
/// The same against PySCF's level-9 density: the fine grid's error in the
/// density, measured at most 1.0e-5 in the dipole (B3LYP) and 5.4e-6 in the
/// quadrupole (PBE) on 2026-11-05 (9.5e-5 and 3.5e-4 before).
const MOMENT: f64 = 5e-5;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/ecp-ks/pyscf-reference.json")).expect("fixture")
}

/// The FeCl²⁺ sextet records, PBE and B3LYP.
fn molecule() -> Vec<Value> {
    let fixture: Value =
        serde_json::from_str(include_str!("../fixtures/ecp-ks/pyscf-iron-molecule.json"))
            .expect("fixture");
    let systems = fixture["systems"].as_array().unwrap().clone();
    assert_eq!(systems.len(), 2);
    systems
}

/// The compared FeCl²⁺ record.
fn fecl_pbe() -> Value {
    molecule()
        .into_iter()
        .find(|r| r["functional"] == "PBE")
        .unwrap()
}

fn geometry(record: &Value) -> String {
    record["atoms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().unwrap();
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().unwrap(),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn spec(record: &Value, prop: &str) -> JobSpec {
    let method = if record["method"] == "rks" {
        "ECP-RKS"
    } else {
        "ECP-UKS"
    };
    let mut engine = json!({"grid": {"preset": "fine"}});
    if prop == "energy" {
        engine["convergence"] = json!(1e-10);
    }
    // A test's own request, not a fixture field.
    if let Some(stability) = record.get("stability_request") {
        engine["stability"] = stability.clone();
    }
    serde_json::from_value(json!({
        "mol": {"geom": geometry(record), "charge": record["charge"], "mult": record["multiplicity"]},
        "method": {"method": method, "basis": "LANL2DZ", "functional": record["functional"]},
        "task": {"prop": prop},
        "engine": engine,
    }))
    .unwrap()
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:36} qemicore {got:.10}  PySCF {want:.10}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check(record: &Value, prop: &str) -> CalcResult {
    check_within(record, prop, CONVERGED)
}

fn check_within(record: &Value, prop: &str, converged: f64) -> CalcResult {
    let label = record["label"].as_str().unwrap();
    let result = workflow::execute(&Ctx::new(), &spec(record, prop)).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    assert!(result.diag.converged);
    assert_eq!(result.run.engine, "native-md/paired-ecp-ks");
    let ecp = result.ecp.as_ref().unwrap();
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        record["ecp_core_electrons"].as_u64().unwrap()
    );
    let ks = ecp.ks.as_ref().unwrap();
    let same = &record["same_grid"]["fine"];
    assert_eq!(ks.grid_points as u64, same["points"].as_u64().unwrap());
    let total = result.energy.total;
    agree(
        &format!("{label} (same grid)"),
        total,
        same["energy"].as_f64().unwrap(),
        SAME_GRID,
    );
    agree(
        &format!("{label} (converged)"),
        total,
        record["energy"].as_f64().unwrap(),
        converged,
    );
    // Against the same grid's solution where the fixture has it (the FeCl²⁺
    // records): B3LYP's level-9 value differs from the fine grid's by 1.4e-5.
    let (want, tolerance) = match same["s_squared"].as_f64() {
        Some(value) => (Some(value), 1e-6),
        None => (record["s_squared"].as_f64(), 1e-5),
    };
    if let Some(want) = want {
        agree(
            &format!("{label} <S^2>"),
            result.diag.s_squared.unwrap(),
            want,
            tolerance,
        );
    }
    result
}

#[test]
fn iron_energies_match_pyscf() {
    let fixture = reference();
    let records = fixture["lanl2dz"].as_array().unwrap();
    assert_eq!(records.len(), 4);
    for record in records {
        check(record, "energy");
    }
}

/// Both functionals from the core guess. B3LYP's plain DIIS stopped on a
/// saddle 9.8e-3 Eh up until 2026-11-05; the route's second-order rescue,
/// on the Kohn–Sham surface, now takes it to PySCF's minimum.
#[test]
fn fecl_energies_match_pyscf() {
    for record in molecule() {
        check_within(&record, "energy", FECL_CONVERGED);
    }
}

fn gradients_match(record: &Value, tolerance: f64) {
    let label = record["label"].as_str().unwrap().to_owned();
    // The reference is self-consistent: PySCF's analytic gradient along
    // the bond equals a central difference of its own energies.
    let bond = &record["bond_check"];
    let difference = bond["finite_difference"].as_f64().unwrap();
    let analytic = bond["analytic_along_bond"].as_f64().unwrap();
    assert!((difference - analytic).abs() < 1e-7, "{label}");
    let result = check_within(record, "gradient", FECL_CONVERGED);
    let got = &result.gradient.as_ref().expect("gradient").components;
    let want = record["gradient"].as_array().unwrap();
    assert_eq!(got.len(), want.len());
    for (atom, (g, w)) in got.iter().zip(want).enumerate() {
        for axis in 0..3 {
            agree(
                &format!("{label} dE/dR[{atom}][{axis}]"),
                g[axis],
                w[axis].as_f64().unwrap(),
                tolerance,
            );
        }
    }
    for axis in 0..3 {
        let sum: f64 = got.iter().map(|g| g[axis]).sum();
        assert!(sum.abs() < 1e-8, "{label}: translational sum {sum:e}");
    }
    assert_eq!(
        result
            .ecp
            .as_ref()
            .unwrap()
            .gradient
            .as_ref()
            .unwrap()
            .convention,
        "native-paired-valence-ks-stationary-finest-mesh/1"
    );
}

/// `quadrupole` is the level-9 tolerance of the quadrupole, or `None` where
/// that comparison does not measure qemicore (see the B3LYP test).
fn moments_match(record: &Value, converged: f64, quadrupole_converged: Option<f64>) {
    let label = record["label"].as_str().unwrap().to_owned();
    let origin: Vec<f64> = record["moment_origin_bohr"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let result = check_within(record, "dipole", FECL_CONVERGED);
    let dipole = result
        .ecp
        .as_ref()
        .unwrap()
        .dipole
        .as_ref()
        .expect("dipole");
    let same = &record["same_grid"]["fine"];
    for axis in 0..3 {
        assert!(
            (dipole.origin_bohr[axis] - origin[axis]).abs() < 1e-12,
            "{label}"
        );
        for (what, want, tolerance) in [
            ("same grid", &same["dipole"], MOMENT_SAME_GRID),
            ("converged", &record["dipole"], converged),
        ] {
            agree(
                &format!("{label} mu[{axis}] ({what})"),
                dipole.au[axis],
                want[axis].as_f64().unwrap(),
                tolerance,
            );
        }
    }
    // PySCF's records are the Cartesian second moment M; qemicore
    // reports Buckingham's Theta = (3 M - I tr M) / 2.
    let theta = |m: &Value, i: usize, j: usize| {
        let at = |a: usize, b: usize| m[a][b].as_f64().unwrap();
        let trace = at(0, 0) + at(1, 1) + at(2, 2);
        (3.0 * at(i, j) - if i == j { trace } else { 0.0 }) / 2.0
    };
    let result = check_within(record, "quadrupole", FECL_CONVERGED);
    let quadrupole = result
        .ecp
        .as_ref()
        .unwrap()
        .quadrupole
        .as_ref()
        .expect("quadrupole");
    for i in 0..3 {
        for j in 0..3 {
            let levels = [
                ("same grid", &same["second_moment"], Some(MOMENT_SAME_GRID)),
                ("converged", &record["second_moment"], quadrupole_converged),
            ];
            for (what, m, tolerance) in levels
                .into_iter()
                .filter_map(|(what, m, t)| Some((what, m, t?)))
            {
                agree(
                    &format!("{label} Theta[{i}][{j}] ({what})"),
                    quadrupole.traceless_au[i][j],
                    theta(m, i, j),
                    tolerance,
                );
            }
        }
    }
}

/// The B3LYP FeCl²⁺ record, asking to follow Kohn–Sham instabilities.
fn fecl_b3lyp_followed() -> Value {
    let mut record = molecule()
        .into_iter()
        .find(|r| r["functional"] == "B3LYP")
        .unwrap();
    record["stability_request"] = json!({"mode": "follow"});
    record
}

#[test]
fn fecl_gradients_match_pyscf() {
    gradients_match(&fecl_pbe(), GRADIENT);
}

#[test]
fn fecl_moments_match_pyscf() {
    moments_match(&fecl_pbe(), MOMENT, Some(MOMENT));
}

/// B3LYP gradients and moments on iron, on the followed state.
///
/// The quadrupole is compared on the same grid only. PySCF's own B3LYP
/// solutions on level 9 and on qemicore's grid differ by 0.51 a.u. in
/// `Theta` while their energies differ by 1.7e-8 Eh: the state has a soft
/// rotation about the bond (lowest real Hessian eigenvalue 3.2e-6 on the
/// fine grid) whose angle only the grid sets, so the level-9 quadrupole
/// measures PySCF's grid dependence and not qemicore. The dipole lies along
/// the bond, which the rotation leaves alone (1.0e-5), and is compared.
#[test]
fn followed_b3lyp_fecl_gradients_and_moments_match_pyscf() {
    let record = fecl_b3lyp_followed();
    gradients_match(&record, GRADIENT);
    moments_match(&record, MOMENT, None);
}

/// What has no reference on iron stays refused, by name.
#[test]
fn unvalidated_iron_properties_are_refused_by_name() {
    let fixture = reference();
    let record = &fixture["lanl2dz"][0];
    for prop in [
        "octupole",
        "hexadecapole",
        "optimize",
        "frequencies",
        "resource",
    ] {
        let error = match workflow::execute(&Ctx::new(), &spec(record, prop)) {
            Err(error) => error,
            Ok(result) => result.error.expect("refused"),
        };
        assert_eq!(error.code(), "UNSUPPORTED", "{prop}: {error}");
        assert!(
            error
                .to_string()
                .contains("validated for energy, gradient, dipole and quadrupole only"),
            "{prop}: {error}"
        );
    }
}

/// Iron's gradient and moments in B3LYP are admitted with
/// `engine.stability.mode = "follow"` only, and refused by name without it,
/// while the B3LYP energy still runs. The plain SCF reached a saddle until
/// 2026-11-05 and reaches PySCF's minimum since; the admission is unchanged.
#[test]
fn unfollowed_b3lyp_iron_gradients_and_moments_are_refused_by_name() {
    let b3lyp = molecule()
        .into_iter()
        .find(|r| r["functional"] == "B3LYP")
        .unwrap();
    for prop in ["gradient", "dipole", "quadrupole"] {
        let error = match workflow::execute(&Ctx::new(), &spec(&b3lyp, prop)) {
            Err(error) => error,
            Ok(result) => result.error.expect("refused"),
        };
        assert_eq!(error.code(), "UNSUPPORTED", "{prop}: {error}");
        let text = error.to_string();
        assert!(text.contains("with B3LYP"), "{prop}: {text}");
        assert!(
            text.contains("validated in PBE, and in B3LYP with engine.stability.mode"),
            "{prop}: {text}"
        );
    }
}

/// A job with `engine.stability` set and, optionally, the grid preset.
fn with_stability(record: &Value, stability: Value, preset: Option<&str>) -> JobSpec {
    let mut job = spec(record, "energy");
    job.engine.stability = Some(serde_json::from_value(stability).unwrap());
    if let Some(preset) = preset {
        job.engine.grid.as_mut().unwrap().preset = Some(preset.into());
    }
    job
}

fn analysed(result: &CalcResult) -> (&str, f64) {
    let ecp = result.ecp.as_ref().unwrap();
    assert!(ecp.stability_analyzed);
    let block = ecp.stability.as_ref().unwrap();
    assert_eq!(block.convention, "uks-kernel-orbital-hessian-davidson/1");
    assert_eq!(block.family, "uks");
    assert_eq!(block.not_checked, ["complex", "spin-flip"]);
    assert_eq!(block.checked.len(), 1);
    (
        block.status.as_str(),
        block.checked[0].lowest_eigenvalue.unwrap(),
    )
}

/// **The B3LYP FeCl²⁺ state with `follow`.** The analysis finds PySCF's
/// state stable and has nothing to follow: the same energy on the same grid
/// and the same `<S^2>`, no descent and no instability warning. (Until
/// 2026-11-05 plain DIIS stopped on a saddle and `follow` was what reached
/// this state.)
#[test]
fn b3lyp_fecl_with_follow_is_pyscfs_state() {
    let record = molecule()
        .into_iter()
        .find(|r| r["functional"] == "B3LYP")
        .unwrap();
    let job = with_stability(&record, json!({"mode": "follow"}), None);
    let result = workflow::execute(&Ctx::new(), &job).expect("job runs");
    assert!(result.diag.converged, "{:?}", result.error);
    let label = record["label"].as_str().unwrap();
    let same = &record["same_grid"]["fine"];
    agree(
        &format!("{label} followed (same grid)"),
        result.energy.total,
        same["energy"].as_f64().unwrap(),
        SAME_GRID,
    );
    agree(
        &format!("{label} followed (converged)"),
        result.energy.total,
        record["energy"].as_f64().unwrap(),
        FECL_CONVERGED,
    );
    agree(
        &format!("{label} followed <S^2>"),
        result.diag.s_squared.unwrap(),
        same["s_squared"].as_f64().unwrap(),
        1e-6,
    );
    let (status, lowest) = analysed(&result);
    assert_eq!(status, "stable", "lowest {lowest:e}");
    assert!(lowest > 0.0);
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "SCF_FOLLOWED_INSTABILITY" || w.code == "SCF_UNSTABLE"),
        "{:?}",
        result.warnings
    );
}

/// `check` on PBE's FeCl²⁺ state: stable, and soft. The lowest real
/// Kohn–Sham Hessian eigenvalue is the rotation about the bond, which only
/// the grid opposes: 2.5e-6 on the fine grid (2.6e-4 before 2026-11-05, when
/// iron's inner shells were pruned to degree 13 and broke the axial symmetry
/// harder). B3LYP's analysis runs in the `follow` test above. The saddle
/// this check used to report, B3LYP's -0.0846, is no longer where the SCF
/// stops; the kernel Hessian itself is checked against a finite difference
/// in `qemicore-scf` (`the_kernel_hessian_matches_a_finite_difference`).
#[test]
fn the_kohn_sham_check_finds_pbes_fecl_state_stable_and_soft() {
    let job = with_stability(&fecl_pbe(), json!({"mode": "check"}), None);
    let result = workflow::execute(&Ctx::new(), &job).expect("job runs");
    assert!(result.diag.converged, "{:?}", result.error);
    let (status, lowest) = analysed(&result);
    println!("PBE: {status}, lowest real eigenvalue {lowest:.4e}");
    assert_eq!(status, "stable");
    assert!(lowest > 0.0 && lowest < 1e-4, "{lowest:e}");
    assert!(!result.warnings.iter().any(|w| w.code == "SCF_UNSTABLE"));
}

/// What the Kohn–Sham analysis does not cover is refused, by field.
#[test]
fn kohn_sham_stability_requests_outside_its_scope_are_refused() {
    let fixture = reference();
    let fe8 = fixture["lanl2dz"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["method"] == "rks")
        .unwrap();
    let pbe = fecl_pbe();
    for (record, request, field) in [
        (fe8, json!({"mode": "check"}), "ecp.engine.stability.mode"),
        (
            &pbe,
            json!({"mode": "check", "classes": {"complex": true}}),
            "ecp.engine.stability.classes",
        ),
        (
            &pbe,
            json!({"mode": "check", "follow_step": 0.5}),
            "ecp.engine.stability",
        ),
    ] {
        let job = with_stability(record, request, Some("coarse"));
        let error = match workflow::execute(&Ctx::new(), &job) {
            Err(error) => error,
            Ok(result) => result.error.expect("refused"),
        };
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}
