//! ECP-RKS and ECP-UKS with def2-SVP / def2-TZVP and the def2 ECP (Rb–La,
//! Hf–Rn) through the public job surface, against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] (`method.method = "ECP-RKS"` /
//! `"ECP-UKS"`, a named functional, `engine.grid.preset = "fine"`) run by
//! [`workflow::execute`]. The model Hamiltonian is the def2 route's (general
//! s–f projector integrals, no envelope); the exchange-correlation functional
//! sees the valence density on the physical molecular grid.
//!
//! References: `tests/fixtures/ecp-ks/pyscf-reference.json`, generated once
//! with PySCF 2.13.0 fed this repository's basis and ECP numbers and, for the
//! same-grid comparison, qemicore's own fine-grid points and weights (written
//! by the ignored `dump_grids_for_the_fixture_script` below). The fixture's
//! README has the script, versions, date and the grid measurements behind
//! every tolerance here. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Same-grid agreement for every functional and single component, Hartree:
/// PySCF fed qemicore's own fine-grid points and weights, so no grid
/// difference enters. Measured on 2026-10-26: at most 1.4e-8 (B3LYP, Rb),
/// 7e-13 for SVWN and 5e-12 for the PW92, PBE-exchange and PBE-correlation
/// components; PBE and PBE0 at most 1.2e-10 (Rb), since PBE correlation took
/// libxc's `LDA_C_PW_MOD` constants, the ones `GGA_C_PBE` (PySCF's PBE) is
/// built on. With the 1992 paper's constants they sat 1.1e-6 to 6.3e-6 low.
const SAME_GRID: f64 = 5e-8;
/// Against PySCF's converged reference (level 9 unpruned, within 1.6e-7 of
/// (300, 974)): the fine grid's own error, which PySCF on qemicore's points
/// measures at most 2.4e-6 (BLYP, HI; the medium preset is 4.9e-5 off for
/// HI PBE and the coarse one 2.5e-3).
const CONVERGED: f64 = 5e-6;
/// Analytic gradient agreement against PySCF's level-9 gradient with grid
/// response, Hartree/Bohr: measured at most 9.1e-7 (SrH PBE), the fine
/// grid's error in a force.
const GRADIENT: f64 = 2e-6;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/ecp-ks/pyscf-reference.json")).expect("fixture")
}

/// The geometries: the def2 ECP fixture's own (rotated off every axis).
fn geometries() -> Value {
    serde_json::from_str(include_str!("../fixtures/def2-ecp/pyscf-reference.json"))
        .expect("fixture")
}

fn find<'a>(list: &'a Value, label: &str) -> &'a Value {
    list.as_array()
        .expect("list")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

/// A def2 ECP fixture geometry as an XYZ body, in its own Å.
fn geometry(geometry: &str) -> (String, Value) {
    let all = geometries();
    let system = find(&all["systems"], geometry).clone();
    let text = system["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    (text, system)
}

fn spec(geometry_label: &str, method: &str, functional: &str, prop: &str) -> JobSpec {
    let (geom, system) = geometry(geometry_label);
    let mut engine = json!({"grid": {"preset": "fine"}});
    if prop != "gradient" {
        engine["convergence"] = json!(1e-10);
    }
    let mut method = json!({"method": method, "basis": system["family"]});
    if let Some(mixture) = functional.strip_prefix("mix:") {
        method["xc"] = json!({"label": mixture, "exact": 0.0, "terms": [[1.0, mixture]]});
    } else {
        method["functional"] = json!(functional);
    }
    serde_json::from_value(json!({
        "mol": {"geom": geom, "mult": system["multiplicity"], "charge": system["charge"]},
        "method": method,
        "task": {"prop": prop},
        "engine": engine,
    }))
    .expect("job")
}

fn run(job: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), job).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.diag.converged);
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:40} qemicore {got:.10}  PySCF {want:.10}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn method(record: &Value) -> &'static str {
    match record["method"].as_str().unwrap() {
        "rks" => "ECP-RKS",
        "uks" => "ECP-UKS",
        other => panic!("{other}"),
    }
}

/// One record: the same-grid and the converged comparison, the grid's own
/// identity (point count) and the ECP block.
fn check(record: &Value, prop: &str) -> CalcResult {
    let label = record["label"].as_str().unwrap();
    let functional = record["functional"].as_str().unwrap();
    let job = spec(
        record["geometry"].as_str().unwrap(),
        method(record),
        functional,
        prop,
    );
    let result = run(&job);
    let ecp = result.ecp.as_ref().expect("ecp block");
    assert_eq!(ecp.plan.identity.convention, "native-general-ecp-ks/1");
    assert_eq!(result.run.engine, "native-md/general-ecp-ks");
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        record["ecp_core_electrons"].as_u64().unwrap()
    );
    let ks = ecp.ks.as_ref().expect("ks diagnostics");
    let same = &record["same_grid"]["fine"];
    assert_eq!(
        ks.grid_points as u64,
        same["points"].as_u64().unwrap(),
        "{label}: the fine grid moved; regenerate the fixture"
    );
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
        CONVERGED,
    );
    if let Some(want) = record["s_squared"].as_f64() {
        agree(
            &format!("{label} <S^2>"),
            result.diag.s_squared.expect("S^2"),
            want,
            1e-5,
        );
    }
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    result
}

/// Closed shells across the range — 5p (HI, Xe), 4d (AgH), 5d (AuH), an
/// alkali (CsH), the triple-zeta pair (HI def2-TZVP) — in PBE and B3LYP, and
/// HI in every named functional.
#[test]
fn rks_energies_match_pyscf() {
    let fixture = reference();
    let records: Vec<_> = fixture["systems"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["method"] == "rks")
        .collect();
    assert_eq!(records.len(), 15);
    for record in records {
        check(record, "energy");
    }
}

/// Open shells: the s¹ atoms Rb and Ag and the SrH σ radical.
#[test]
fn uks_energies_match_pyscf() {
    let fixture = reference();
    let records: Vec<_> = fixture["systems"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["method"] == "uks")
        .collect();
    assert_eq!(records.len(), 6);
    for record in records {
        check(record, "energy");
    }
}

/// PBE agrees with PySCF's because each of its pieces agrees with libxc's on
/// HI's fine grid: qemicore's PW92 is libxc's `LDA_C_PW_MOD`, its PBE
/// exchange `GGA_X_PBE` and its PBE correlation `GGA_C_PBE`, each to the
/// same-grid tolerance, while the 1992 paper's constants (`LDA_C_PW`) are a
/// different local correlation by more than 1e-6 Eh here.
#[test]
fn pbe_matches_libxc_component_by_component() {
    let fixture = reference();
    let component = |name: &str| {
        find_component(&fixture, name)["same_grid_fine"]
            .as_f64()
            .unwrap()
    };
    let mut pw92 = f64::NAN;
    for (name, libxc) in [("pw92", "pw92-mod"), ("pbe-x", "pbe-x"), ("pbe-c", "pbe-c")] {
        let result = run(&spec(
            "HI RHF def2-SVP",
            "ECP-RKS",
            &format!("mix:{name}"),
            "energy",
        ));
        if name == "pw92" {
            pw92 = result.energy.total;
        }
        agree(
            &format!("HI {name} (same grid, libxc {libxc})"),
            result.energy.total,
            component(libxc),
            SAME_GRID,
        );
    }
    let paper = (pw92 - component("pw92")).abs();
    println!("HI pw92 against the 1992 constants (LDA_C_PW): {paper:.2e}");
    assert!(paper > 1e-6, "{paper:e}");
}

fn find_component<'a>(fixture: &'a Value, name: &str) -> &'a Value {
    fixture["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["component"] == name)
        .unwrap_or_else(|| panic!("no component {name}"))
}

/// Analytic gradients (3N general directional terms, the stationary KS
/// Lagrangian and the XC basis and grid response) against PySCF's analytic
/// gradients with grid response, on PySCF's converged grid.
#[test]
fn gradients_match_pyscf() {
    let fixture = reference();
    let records: Vec<_> = fixture["systems"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r.get("gradient").is_some())
        .collect();
    assert_eq!(records.len(), 4);
    for record in records {
        let label = record["label"].as_str().unwrap();
        let result = check(record, "gradient");
        let got = &result.gradient.as_ref().expect("gradient").components;
        let want = record["gradient"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (atom, (g, w)) in got.iter().zip(want).enumerate() {
            for axis in 0..3 {
                agree(
                    &format!("{label} dE/dR[{atom}][{axis}]"),
                    g[axis],
                    w[axis].as_f64().unwrap(),
                    GRADIENT,
                );
            }
        }
        let block = result.ecp.as_ref().unwrap().gradient.as_ref().unwrap();
        assert_eq!(block.convention, "native-general-ecp-ks-stationary/1");
    }
}

/// The opt-in valence guess reaches the same KS states as the core guess.
#[test]
fn the_valence_guess_reaches_the_same_states() {
    let fixture = reference();
    for label in ["AuH RKS PBE def2-SVP", "Ag UKS B3LYP def2-SVP"] {
        let record = find(&fixture["systems"], label);
        let mut job = spec(
            record["geometry"].as_str().unwrap(),
            method(record),
            record["functional"].as_str().unwrap(),
            "energy",
        );
        let core = run(&job);
        job.engine.guess = Some("sad".into());
        let sad = run(&job);
        println!(
            "{label:28} iterations: core {} valence SAD {}",
            core.diag.iterations, sad.diag.iterations
        );
        agree(
            &format!("{label} (SAD vs core)"),
            sad.energy.total,
            core.energy.total,
            1e-8,
        );
    }
}

/// The refusal text, whether it comes back as an error or a failed document.
fn refusal(spec: &JobSpec) -> String {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            result.error.expect("named refusal").to_string()
        }
    }
}

/// What the KS route does not do is refused by name.
#[test]
fn unimplemented_requests_are_refused_by_name() {
    // The meta-GGA and the range-separated hybrid are refused on every ECP
    // route before this one is reached; the route's own list names them too.
    for functional in ["SCAN", "wB97M-V", "TPSS"] {
        let text = refusal(&spec("HI RHF def2-SVP", "ECP-RKS", functional, "energy"));
        assert!(
            text.contains("effective core potential") || text.contains("SCAN, wB97M-V"),
            "{functional}: {text}"
        );
    }
    // Optimization and f-shell gradients (AgH) run since 2026-10-26
    // (def2_ecp_optimization.rs), the KS moments since 2026-10-27
    // (def2_ecp_properties.rs) and KS frequencies since 2026-10-27
    // (def2_ecp_frequencies.rs).
    let text = refusal(&spec("HI RHF def2-SVP", "ECP-RKS", "PBE", "resource"));
    assert!(text.contains("not implemented on the def2 route"), "{text}");
    // The KS polarizability needs the analytic response (def2_ecp_properties.rs
    // runs it); the schema's finite-field default is not implemented here.
    let text = refusal(&spec("HI RHF def2-SVP", "ECP-RKS", "PBE", "polarizability"));
    assert!(text.contains("engine.response"), "{text}");
    // A restricted job needs a closed valence shell.
    let text = refusal(&spec("Rb UHF def2-SVP", "ECP-RKS", "PBE", "energy"));
    assert!(text.contains("closed-shell"), "{text}");
    // The valence guess is an energy control.
    let mut job = spec("HI RHF def2-SVP", "ECP-RKS", "PBE", "gradient");
    job.engine.guess = Some("sad".into());
    assert!(refusal(&job).contains("core guess"));
    // Lanthanides: no basis/ECP data and no grid data.
    let ce: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": "Ce 0 0 0", "mult": 3},
        "method": {"method": "ECP-UKS", "basis": "def2-SVP", "functional": "PBE"},
        "task": {"prop": "energy"},
    }))
    .unwrap();
    assert!(refusal(&ce).contains("Ce-Lu"));
}

/// The iron atom of the paired LANL2DZ jobs (`ecp_fe_ks_jobs.rs`).
const FE: &str = "Fe 0 0 0";
/// The paired LANL2DZ FeCl²⁺ sextet of ecp_fe_ks_jobs.rs (4.5 Bohr, off
/// every axis).
const FECL: &str = "Fe 0 0 0\nCl 0.636429 1.272857 1.909286";

/// The fixture directory the ignored grid dump writes to.
const GRID_DIR: &str = "QEMICORE_ECP_KS_GRID_DIR";

/// Write qemicore's molecular grids (Bohr points and weights, one point per
/// line) for every system of the fixture script, for its same-grid
/// comparison. Run once, before the script:
///
/// ```sh
/// QEMICORE_ECP_KS_GRID_DIR=<dir> cargo test -p qemicore-tests --test def2_ecp_ks_jobs \
///     -- --ignored dump_grids_for_the_fixture_script
/// ```
#[test]
#[ignore = "fixture generation: writes grid files for tests/fixtures/ecp-ks"]
fn dump_grids_for_the_fixture_script() {
    use qemicore::dft::grid::{GridSettings, MolecularGrid};
    use std::io::Write;
    let dir = std::env::var(GRID_DIR).expect("set QEMICORE_ECP_KS_GRID_DIR");
    let geometries = geometries();
    let mut molecules: Vec<(String, String, u32)> = geometries["systems"]
        .as_array()
        .unwrap()
        .iter()
        .map(|system| {
            let label = system["label"].as_str().unwrap();
            let mult = u32::try_from(system["multiplicity"].as_u64().unwrap()).unwrap();
            (label.to_owned(), geometry(label).0, mult)
        })
        .collect();
    // The paired LANL2DZ iron atom of ecp_fe_ks_jobs.rs; the grid depends
    // on the nuclei only.
    molecules.push(("Fe atom".into(), FE.into(), 1));
    molecules.push(("FeCl".into(), FECL.into(), 2));
    for (label, geom, mult) in &molecules {
        let mol = qemicore::mol::io::parse(geom, qemicore::mol::io::Format::Xyz, 0, *mult).unwrap();
        for (name, grid) in [
            ("coarse", GridSettings::coarse()),
            ("medium", GridSettings::medium()),
            ("fine", GridSettings::fine()),
        ] {
            let built = MolecularGrid::build(&Ctx::new(), &mol, grid).unwrap();
            let path = format!("{dir}/{}-{name}.txt", label.replace(' ', "_"));
            let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
            for (p, w) in built.points.iter().zip(&built.weights) {
                writeln!(file, "{:e} {:e} {:e} {:e}", p.x, p.y, p.z, w).unwrap();
            }
            println!("{path}: {} points", built.points.len());
        }
    }
}
