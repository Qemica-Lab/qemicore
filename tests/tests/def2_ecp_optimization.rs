//! def2-SVP / def2-TZVP ECP gradients beyond the dual-number domain (f-shell
//! centres, more than 32 AOs) and def2 ECP geometry optimization, through the
//! public job surface, against PySCF.
//!
//! Gradients are assembled from the ordinary analytic derivative integrals
//! (kinetic, overlap, two-electron, and for Kohn–Sham the XC basis and grid
//! response) plus the general evaluator's directional model attraction, so
//! Ag, Au and Ba (f shells), PbH3 (41 AOs) and HI/def2-TZVP have gradients.
//! Optimizations (`task.prop = "optimize"`) reuse the paired route's
//! Cartesian search, journal and replay checks with one def2 gradient job per
//! trial.
//!
//! References: `tests/fixtures/def2-ecp-opt/pyscf-reference.json`, generated
//! once with PySCF 2.13.0 fed this repository's basis and ECP numbers: its
//! analytic gradients at fixed geometries, and its analytic gradient and a
//! short bond scan at the geometries qemicore's searches reach (written by
//! the ignored `dump_optimized_geometries_for_the_fixture_script` below).
//! The fixture's README has the script, versions, date and measurements. No
//! test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// HF gradient agreement with PySCF, Hartree/Bohr (the brief's target).
const HF_GRADIENT: f64 = 1e-8;
/// KS gradient agreement with PySCF's level-9 gradient with grid response,
/// Hartree/Bohr: the fine grid's own error in a force (as in
/// `def2_ecp_ks_jobs.rs`).
const KS_GRADIENT: f64 = 2e-6;
/// The tightened search thresholds of every optimization here (Ha/Bohr and
/// Bohr); the defaults are 4.5e-4/3e-4/1.8e-3/1.2e-3.
const MAX_FORCE: f64 = 1e-5;
const RMS_FORCE: f64 = 7e-6;
const MAX_STEP: f64 = 6e-5;
const RMS_STEP: f64 = 4e-5;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-opt/pyscf-reference.json"
    ))
    .expect("fixture")
}

/// The def2 ECP fixture's geometries (Å, rotated off every axis).
fn geometries() -> Value {
    serde_json::from_str(include_str!("../fixtures/def2-ecp/pyscf-reference.json"))
        .expect("fixture")
}

fn find<'a>(list: &'a Value, label: &str) -> &'a Value {
    list.as_array()
        .expect("list")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture record {label}"))
}

/// Atoms as `(symbol, [x, y, z])` in Å.
fn atoms(list: &Value) -> Vec<(String, [f64; 3])> {
    list.as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            (
                atom[0].as_str().expect("symbol").to_owned(),
                [0, 1, 2].map(|i| r[i].as_f64().unwrap()),
            )
        })
        .collect()
}

fn xyz(atoms: &[(String, [f64; 3])]) -> String {
    atoms
        .iter()
        .map(|(s, r)| format!("{s} {:.17} {:.17} {:.17}", r[0], r[1], r[2]))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One job on the def2 route; KS jobs use the fine grid.
fn job(
    geom: &str,
    (charge, mult): (i64, i64),
    method: &str,
    functional: &str,
    family: &str,
    prop: &str,
) -> JobSpec {
    let mut m = json!({"method": method, "basis": family});
    let mut engine = json!({});
    if !functional.is_empty() {
        m["functional"] = json!(functional);
        engine["grid"] = json!({"preset": "fine"});
    }
    if prop == "optimize" {
        engine["opt"] = json!({
            "max_force": MAX_FORCE, "rms_force": RMS_FORCE,
            "max_displacement": MAX_STEP, "rms_displacement": RMS_STEP,
        });
    }
    serde_json::from_value(json!({
        "mol": {"geom": geom, "charge": charge, "mult": mult},
        "method": m,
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

fn agree(label: &str, got: f64, want: f64, tolerance: f64) -> f64 {
    let error = (got - want).abs();
    println!("{label:44} qemicore {got:+.10}  PySCF {want:+.10}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
    error
}

fn method(name: &str) -> &'static str {
    match name {
        "rhf" => "ECP-RHF",
        "uhf" => "ECP-UHF",
        "rohf" => "ECP-ROHF",
        "rks" => "ECP-RKS",
        "uks" => "ECP-UKS",
        other => panic!("{other}"),
    }
}

/// A fixture record's job: its atoms, charge, multiplicity, family, method
/// and functional.
fn record_job(record: &Value, prop: &str) -> JobSpec {
    job(
        &xyz(&atoms(&record["atoms"])),
        (
            record["charge"].as_i64().unwrap(),
            record["multiplicity"].as_i64().unwrap(),
        ),
        method(record["method"].as_str().unwrap()),
        record["functional"].as_str().unwrap_or(""),
        record["family"].as_str().unwrap(),
        prop,
    )
}

/// Analytic gradients where the dual-number assembly could not go: f-shell
/// centres (Ag, Au, Ba), 41 AOs (PbH3), five atoms (PbH4), def2-TZVP iodine
/// (f shells, 50 AOs); RHF, UHF and ROHF to 1e-8 Ha/Bohr, RKS/UKS (PBE,
/// B3LYP) against PySCF's converged-grid gradient with grid response.
#[test]
fn gradients_beyond_the_dual_number_domain_match_pyscf() {
    let fixture = reference();
    let records = fixture["gradients"].as_array().unwrap();
    assert_eq!(records.len(), 11);
    let (mut hf, mut ks) = (0f64, 0f64);
    for record in records {
        let label = record["label"].as_str().unwrap();
        let result = run(&record_job(record, "gradient"));
        let is_ks = record.get("functional").is_some();
        let tolerance = if is_ks { KS_GRADIENT } else { HF_GRADIENT };
        let got = &result.gradient.as_ref().expect("gradient").components;
        let want = record["gradient"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (atom, (g, w)) in got.iter().zip(want).enumerate() {
            for axis in 0..3 {
                let error = agree(
                    &format!("{label} dE/dR[{atom}][{axis}]"),
                    g[axis],
                    w[axis].as_f64().unwrap(),
                    tolerance,
                );
                if is_ks {
                    ks = ks.max(error);
                } else {
                    hf = hf.max(error);
                }
            }
        }
        let energy = if is_ks { 5e-6 } else { 1e-8 };
        agree(
            &format!("{label} energy"),
            result.energy.total,
            record["energy"].as_f64().unwrap(),
            energy,
        );
        let block = result.ecp.as_ref().unwrap().gradient.as_ref().unwrap();
        assert_eq!(
            block.convention,
            if is_ks {
                "native-general-ecp-ks-stationary/1"
            } else {
                "native-general-ecp-hf-stationary/1"
            }
        );
        assert!(
            block
                .energy_consistency_change
                .iter()
                .flatten()
                .all(|c| *c < 1e-8)
        );
    }
    println!("largest |Δ| against PySCF: HF {hf:.1e}, KS {ks:.1e} Ha/Bohr");
}

/// The searches of the fixture: name, def2 ECP fixture geometry, method,
/// functional, family, charge and multiplicity, and how the start is
/// displaced from that geometry (every bond to atom 0 scaled, then a shift
/// of one atom in Å).
struct Search {
    label: &'static str,
    geometry: &'static str,
    method: &'static str,
    functional: &'static str,
    state: (i64, i64),
    scale: &'static [f64],
    shift: (usize, [f64; 3]),
}

const SEARCHES: [Search; 7] = [
    Search {
        label: "HI RHF",
        geometry: "HI RHF def2-SVP",
        method: "ECP-RHF",
        functional: "",
        state: (0, 1),
        scale: &[1.0, 1.05],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "AgH RHF",
        geometry: "AgH RHF def2-SVP",
        method: "ECP-RHF",
        functional: "",
        state: (0, 1),
        scale: &[1.0, 0.95],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "AuH RHF",
        geometry: "AuH RHF def2-SVP",
        method: "ECP-RHF",
        functional: "",
        state: (0, 1),
        scale: &[1.0, 1.06],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "SrH UHF",
        geometry: "SrH UHF def2-SVP",
        method: "ECP-UHF",
        functional: "",
        state: (0, 2),
        scale: &[1.0, 1.04],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "AgH RKS PBE",
        geometry: "AgH RHF def2-SVP",
        method: "ECP-RKS",
        functional: "PBE",
        state: (0, 1),
        scale: &[1.0, 1.05],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "AuH RKS B3LYP",
        geometry: "AuH RHF def2-SVP",
        method: "ECP-RKS",
        functional: "B3LYP",
        state: (0, 1),
        scale: &[1.0, 0.96],
        shift: (0, [0.0; 3]),
    },
    Search {
        label: "PbH4 RHF",
        geometry: "PbH4 RHF def2-SVP",
        method: "ECP-RHF",
        functional: "",
        state: (0, 1),
        scale: &[1.0, 1.04, 0.97, 1.0, 1.02],
        shift: (1, [0.06, -0.04, 0.03]),
    },
];

/// The displaced start of a search, in Å.
fn start(search: &Search) -> Vec<(String, [f64; 3])> {
    let all = geometries();
    let mut atoms = atoms(&find(&all["systems"], search.geometry)["atoms"]);
    let origin = atoms[0].1;
    assert_eq!(atoms.len(), search.scale.len());
    for ((_, r), s) in atoms.iter_mut().zip(search.scale) {
        *r = [0, 1, 2].map(|i| origin[i] + s * (r[i] - origin[i]));
    }
    let (atom, shift) = search.shift;
    for (x, dx) in atoms[atom].1.iter_mut().zip(shift) {
        *x += dx;
    }
    atoms
}

fn search_job(search: &Search) -> JobSpec {
    job(
        &xyz(&start(search)),
        search.state,
        search.method,
        search.functional,
        "def2-SVP",
        "optimize",
    )
}

/// Bond lengths to atom 0, Bohr.
fn bonds(geometry: &[[f64; 3]]) -> Vec<f64> {
    geometry[1..]
        .iter()
        .map(|r| {
            (0..3)
                .map(|i| (r[i] - geometry[0][i]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

/// Every search converges from its displaced start to the geometry the
/// fixture recorded, where PySCF's own analytic gradient is below the search
/// threshold and, for the diatomics, PySCF's bond scan puts its minimum.
#[test]
fn searches_reach_pyscf_stationary_points() {
    let fixture = reference();
    for search in &SEARCHES {
        let record = find(&fixture["optimizations"], search.label);
        let started = std::time::Instant::now();
        let result = run(&search_job(search));
        let seconds = started.elapsed().as_secs_f64();
        let opt = result.opt.as_ref().expect("opt block");
        assert!(opt.converged, "{}", search.label);
        assert_eq!(result.status, Status::Warn);
        let journal = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
        assert_eq!(
            journal.convention,
            if search.functional.is_empty() {
                "general-ecp-cartesian-optimization/1"
            } else {
                "general-ecp-valence-ks-cartesian-optimization/1"
            }
        );
        let last = journal.cycles.last().map_or(0, |c| c.accepted);
        assert_eq!(journal.final_evaluation, journal.evaluations[last]);
        assert_eq!(journal.final_evaluation.geometry, opt.geometry);
        let geometry = &journal.final_evaluation.geometry;
        let recorded: Vec<[f64; 3]> = record["geometry_bohr"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| [0, 1, 2].map(|i| r[i].as_f64().unwrap()))
            .collect();
        let moved = geometry
            .iter()
            .flatten()
            .zip(recorded.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            moved < 1e-8,
            "{}: the search moved by {moved:e} Bohr",
            search.label
        );
        let residual = record["pyscf_gradient"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap().abs())
            })
            .fold(0., f64::max);
        println!(
            "{:16} {} cycles, {:5.1} s; qemicore max force {:.1e}, PySCF max gradient at its geometry {residual:.1e} Ha/Bohr",
            search.label, opt.cycles, seconds, opt.max_force
        );
        assert!(residual <= MAX_FORCE, "{}: {residual:e}", search.label);
        if let Some(scan) = record.get("pyscf_scan_minimum_bohr") {
            let r = bonds(geometry)[0];
            let want = scan.as_f64().unwrap();
            println!(
                "{:16} r_e qemicore {r:.6} PySCF scan {want:.6} Bohr, |Δ| {:.1e}",
                search.label,
                (r - want).abs()
            );
            assert!((r - want).abs() < 2e-4, "{}: {r} vs {want}", search.label);
        }
    }
}

/// The trajectory is a function of the request: the same job at another
/// worker count reproduces the journal, the result blocks and the
/// uncertainty bit for bit, and the cache returns it as a hit.
#[test]
fn searches_are_deterministic_and_replay_from_the_cache() {
    use qemicore_workflow::store::{self, SqliteStore};
    let request = search_job(&SEARCHES[0]);
    let ctx = Ctx::new();
    let first = workflow::execute(&ctx, &request).unwrap();
    assert!(first.opt.as_ref().unwrap().converged, "{:?}", first.error);
    for workers in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let next = pool.install(|| workflow::execute(&ctx, &request).unwrap());
        assert_eq!(next.ecp, first.ecp);
        assert_eq!(next.opt, first.opt);
        assert_eq!(next.unc, first.unc);
        assert_eq!(next.energy.total.to_bits(), first.energy.total.to_bits());
    }
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert!(!clean.run.cached);
    let hit = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.ecp, clean.ecp);
    assert_eq!(hit.opt, clean.opt);
    assert_eq!(ctx.memory().used(), 0);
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

/// What the def2 route still does not do is refused by name.
#[test]
fn unimplemented_requests_are_refused_by_name() {
    let hi = "H 0 0 0\nI 0 0 1.609";
    for (method, functional) in [("ECP-RHF", ""), ("ECP-RKS", "PBE")] {
        // The moments and the HF polarizability run since 2026-10-27
        // (def2_ecp_properties.rs), frequencies and the harmonic
        // verification of a search since 2026-10-27 (def2_ecp_frequencies.rs).
        let text = refusal(&job(hi, (0, 1), method, functional, "def2-SVP", "resource"));
        assert!(
            text.contains("Cartesian optimization")
                && text.contains("not implemented on the def2 route"),
            "{method}: {text}"
        );
        // The verifier differences gradients: the analytic Hessian is refused.
        let mut verify = job(hi, (0, 1), method, functional, "def2-SVP", "optimize");
        verify.engine.opt.as_mut().unwrap().verify = Some(true);
        verify.engine.hessian_response = Some("analytic".into());
        let text = refusal(&verify);
        assert!(text.contains("central differences"), "{text}");
        // The valence guess is an energy control.
        let mut sad = job(hi, (0, 1), method, functional, "def2-SVP", "optimize");
        sad.engine.guess = Some("sad".into());
        assert!(refusal(&sad).contains("core guess"));
    }
    // Saddle and internal-coordinate controls are not the paired search's.
    let mut internal = job(hi, (0, 1), "ECP-RHF", "", "def2-SVP", "optimize");
    internal.engine.opt.as_mut().unwrap().recompute_hessian = Some(1);
    let text = refusal(&internal);
    assert!(text.contains("Cartesian controls"), "{text}");
}

/// Fixture generation: run every search and write its start and final
/// geometry (Bohr), energy and cycle count for the PySCF script. Run once,
/// before the script:
///
/// ```sh
/// QEMICORE_DEF2_OPT_DIR=<dir> cargo test -p qemicore-tests --test def2_ecp_optimization \
///     -- --ignored dump_optimized_geometries_for_the_fixture_script
/// ```
#[test]
#[ignore = "fixture generation: writes optimized geometries for tests/fixtures/def2-ecp-opt"]
fn dump_optimized_geometries_for_the_fixture_script() {
    let dir = std::env::var("QEMICORE_DEF2_OPT_DIR").expect("set QEMICORE_DEF2_OPT_DIR");
    let mut out = Vec::new();
    for search in &SEARCHES {
        let result = run(&search_job(search));
        let opt = result.opt.as_ref().unwrap();
        assert!(opt.converged, "{}", search.label);
        let start = start(search);
        out.push(json!({
            "label": search.label,
            "method": search.method,
            "functional": search.functional,
            "family": "def2-SVP",
            "charge": search.state.0,
            "multiplicity": search.state.1,
            "symbols": start.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>(),
            "start_angstrom": start.iter().map(|(_, r)| r.to_vec()).collect::<Vec<_>>(),
            "geometry_bohr": opt.geometry,
            "energy": result.energy.total,
            "cycles": opt.cycles,
            "max_force": opt.max_force,
        }));
        println!("{}: {} cycles", search.label, opt.cycles);
    }
    let path = format!("{dir}/optimized.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("{path}");
}
