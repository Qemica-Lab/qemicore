//! The result fields a structure viewer reads without a second parser: the
//! orbital table beside an orbital export, the manifest of files an invocation
//! wrote, and the path an optimization walked.
//!
//! ```text
//! qemicore run --request job.json --output result.json --molden job.molden --cube-dir cubes
//! ```
//!
//! Each is held to the numbers it summarizes — the table to the diagnostics'
//! frontier energies, the manifest to the files on disk, the path to the
//! block's own start and end — rather than to a recorded copy of itself.

#![allow(
    clippy::float_cmp,
    reason = "tests compare engine output to the bit where both sides are the engine's"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-gui-outputs-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

/// Run `qemicore <line>` in `root`, the line split at white space.
fn qemicore(root: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(line.split_whitespace())
        .output()
        .unwrap()
}

/// Write `request` and run it with the extra flags, returning the result.
fn job(root: &Path, request: &str, flags: &str) -> Value {
    std::fs::write(root.join("job.json"), request).unwrap();
    let line = format!("run --request job.json --output result.json {flags}");
    let ran = qemicore(root, &line);
    assert_eq!(ran.status.code(), Some(0), "{line}: {ran:?}");
    let bytes = std::fs::read(root.join("result.json")).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(document["error"].is_null(), "{line}: {}", document["error"]);
    document
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(number)
        .collect()
}

const WATER: &str = r#""mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}"#;
const HYDROXYL: &str = r#""mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2}"#;

/// A closed shell's table is one set, doubly occupied up to the HOMO, whose
/// frontier energies are the ones the diagnostics already report; the
/// manifest lists every file written, each cube with the entry it answers.
#[test]
fn a_restricted_export_carries_its_orbital_table_and_its_files() {
    let root = scratch("rhf");
    let result = job(
        &root,
        &format!(
            r#"{{{WATER},"method":{{"method":"RHF","basis":"STO-3G"}},
                "task":{{"cubes":["density","homo"]}}}}"#
        ),
        "--molden water.molden --cube-dir cubes",
    );

    let orbitals = &result["orbitals"];
    assert_eq!(orbitals["reference"], "restricted");
    let sets = orbitals["sets"].as_array().unwrap();
    assert_eq!(sets.len(), 1);
    let set = &sets[0];
    assert!(
        set.get("spin").is_none(),
        "a restricted set holds both spins"
    );
    assert_eq!(numbers(&set["occupations"]), [2., 2., 2., 2., 2., 0., 0.]);
    assert_eq!(set["homo"], 4);
    assert_eq!(set["lumo"], 5);
    let energies = numbers(&set["energies"]);
    assert_eq!(energies.len(), 7, "water in STO-3G has seven functions");
    assert!(energies.windows(2).all(|w| w[0] <= w[1]), "{energies:?}");
    assert_eq!(energies[4], number(&result["diag"]["homo"]));
    assert_eq!(energies[5], number(&result["diag"]["lumo"]));

    let files = result["run"]["files"].as_array().unwrap();
    let summary: Vec<(&str, Option<&str>)> = files
        .iter()
        .map(|f| (f["kind"].as_str().unwrap(), f["field"].as_str()))
        .collect();
    assert_eq!(
        summary,
        [
            ("cube", Some("density")),
            ("cube", Some("homo")),
            ("molden", None)
        ]
    );
    for file in files {
        let path = root.join(file["path"].as_str().unwrap());
        assert!(path.is_file(), "listed but not written: {}", path.display());
    }
    assert_eq!(files[2]["path"], "water.molden");
}

/// An unrestricted table is two sets, alpha then beta, singly occupied, with
/// one more alpha electron than beta for a doublet.
#[test]
fn an_unrestricted_export_carries_both_spin_sets() {
    let root = scratch("uhf");
    let result = job(
        &root,
        &format!(r#"{{{HYDROXYL},"method":{{"method":"UHF","basis":"STO-3G"}}}}"#),
        "--molden hydroxyl.molden",
    );
    let orbitals = &result["orbitals"];
    assert_eq!(orbitals["reference"], "unrestricted");
    let sets = orbitals["sets"].as_array().unwrap();
    assert_eq!(sets.len(), 2);
    assert_eq!(sets[0]["spin"], "alpha");
    assert_eq!(sets[1]["spin"], "beta");
    let electrons = |set: &Value| -> f64 {
        let occupations = numbers(&set["occupations"]);
        assert!(occupations.iter().all(|&n| n == 0. || n == 1.));
        occupations.iter().filter(|&&n| n > 0.).count() as f64
    };
    assert_eq!(electrons(&sets[0]), 5.);
    assert_eq!(electrons(&sets[1]), 4.);
    assert_eq!(sets[0]["homo"], 4);
    assert_eq!(sets[1]["homo"], 3);
    assert_eq!(result["run"]["files"][0]["kind"], "molden");
}

/// A restricted-open table is one set with the singly occupied orbitals
/// between the doubly occupied and the empty ones.
#[test]
fn a_restricted_open_export_carries_one_set_of_three_occupations() {
    let root = scratch("rohf");
    let result = job(
        &root,
        &format!(r#"{{{HYDROXYL},"method":{{"method":"ROHF","basis":"STO-3G"}}}}"#),
        "--molden hydroxyl.molden",
    );
    let orbitals = &result["orbitals"];
    assert_eq!(orbitals["reference"], "restricted-open");
    let sets = orbitals["sets"].as_array().unwrap();
    assert_eq!(sets.len(), 1);
    assert_eq!(numbers(&sets[0]["occupations"]), [2., 2., 2., 2., 1., 0.]);
    assert_eq!(sets[0]["homo"], 4);
    assert_eq!(sets[0]["lumo"], 5);
}

/// A job that exports nothing carries neither the table nor a manifest: both
/// are absent, key and all, so the document is the bytes it was before.
#[test]
fn a_job_without_exports_carries_neither() {
    let root = scratch("plain");
    let result = job(
        &root,
        &format!(r#"{{{WATER},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#),
        "",
    );
    assert!(result.get("orbitals").is_none());
    assert!(result["run"].get("files").is_none());
}

/// The path starts at the input, ends at the reported structure, and carries
/// one point per accepted cycle with that cycle's energy and forces.
fn check_path(opt: &Value, start: &[[f64; 3]]) {
    let path = opt["trajectory"].as_array().expect("a trajectory");
    let cycles = usize::try_from(opt["cycles"].as_u64().unwrap()).unwrap();
    assert!(
        cycles > 0,
        "the start must need cycles for the path to show anything"
    );
    assert_eq!(path.len(), cycles + 1);

    let geometry = |point: &Value| -> Vec<[f64; 3]> {
        point
            .as_array()
            .unwrap()
            .iter()
            .map(|xyz| {
                let v = numbers(xyz);
                [v[0], v[1], v[2]]
            })
            .collect()
    };
    let first = geometry(&path[0]["geometry"]);
    for (got, want) in first.iter().zip(start) {
        for axis in 0..3 {
            assert!(
                (got[axis] - want[axis]).abs() < 1e-12,
                "{first:?} vs {start:?}"
            );
        }
    }
    assert_eq!(number(&path[0]["energy"]), number(&opt["initial_energy"]));
    assert!(
        path[0].get("max_force").is_none(),
        "no force is measured at the start"
    );

    let last = path.last().unwrap();
    assert_eq!(geometry(&last["geometry"]), geometry(&opt["geometry"]));
    assert_eq!(number(&last["max_force"]), number(&opt["max_force"]));
    assert_eq!(number(&last["rms_force"]), number(&opt["rms_force"]));
}

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

#[test]
fn an_optimization_reports_the_path_it_walked() {
    let root = scratch("optimize");
    let result = job(
        &root,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.9"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"optimize"}}"#,
        "",
    );
    let opt = &result["opt"];
    check_path(opt, &[[0., 0., 0.], [0., 0., 0.9 * BOHR_PER_ANGSTROM]]);
    let path = opt["trajectory"].as_array().unwrap();
    assert_eq!(
        number(&path.last().unwrap()["energy"]),
        number(&result["energy"]["total"])
    );
}

/// The request Qemica's translator writes for its most common job — a
/// dispersion-corrected hybrid optimization with charges, bond orders, two
/// orbital cubes and a Molden file — answered with every field its Analyze
/// screen reads, and a progress stream of JSON records only.
/// Kohn–Sham is `RHF` with a functional; there is no `RKS` method.
#[test]
fn a_qemica_shaped_request_carries_every_field_the_app_reads() {
    let root = scratch("qemica");
    let request = format!(
        r#"{{{WATER},
            "method":{{"method":"RHF","functional":"B3LYP","basis":"6-31G*","dispersion":"d3bj"}},
            "task":{{"prop":"optimize","charges":"chelpg","bond_orders":true,"cubes":["homo","lumo"]}}}}"#
    );
    std::fs::write(root.join("job.json"), request).unwrap();
    let ran = qemicore(
        &root,
        "run --request job.json --output result.json --molden water.molden --cube-dir cubes",
    );
    assert_eq!(ran.status.code(), Some(0), "{ran:?}");
    let result: Value =
        serde_json::from_slice(&std::fs::read(root.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["status"], "ok", "{}", result["error"]);

    let stderr = String::from_utf8(ran.stderr).unwrap();
    let stages: Vec<String> = stderr
        .lines()
        .map(|line| {
            let record: Value = serde_json::from_str(line)
                .unwrap_or_else(|_| panic!("progress is JSON lines only: {line}"));
            record["stage"].as_str().unwrap().to_owned()
        })
        .collect();
    assert!(
        stages.iter().any(|s| s == "root/optimize/scf"),
        "{stages:?}"
    );

    assert!(result["diag"]["converged"].as_bool().unwrap());
    assert!(number(&result["dispersion"]["energy"]) < 0.);
    for charges in ["mulliken", "lowdin"] {
        assert_eq!(numbers(&result["props"][charges]).len(), 3, "{charges}");
    }
    assert_eq!(numbers(&result["props"]["esp"]["charges"]).len(), 3);
    assert_eq!(numbers(&result["props"]["dipole"]["debye"]).len(), 3);
    assert_eq!(result["props"]["bond_orders"]["atoms"], 3);

    let opt = &result["opt"];
    assert_eq!(opt["converged"], true);
    let path = opt["trajectory"].as_array().unwrap();
    assert_eq!(
        path.len(),
        usize::try_from(opt["cycles"].as_u64().unwrap()).unwrap() + 1
    );
    assert_eq!(
        number(&path.last().unwrap()["energy"]),
        number(&result["energy"]["total"])
    );

    let set = &result["orbitals"]["sets"][0];
    let homo = usize::try_from(set["homo"].as_u64().unwrap()).unwrap();
    let energies = numbers(&set["energies"]);
    assert_eq!(energies[homo], number(&result["diag"]["homo"]));
    assert_eq!(energies[homo + 1], number(&result["diag"]["lumo"]));

    let files = result["run"]["files"].as_array().unwrap();
    assert_eq!(files.len(), 3);
    for file in files {
        assert!(root.join(file["path"].as_str().unwrap()).is_file());
    }
}

#[test]
fn a_saddle_search_reports_the_path_it_walked() {
    let root = scratch("saddle");
    let result = job(
        &root,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.90\nH 0 0 1.95","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"saddle"}}"#,
        "",
    );
    let opt = &result["opt"];
    assert_eq!(opt["sought"], "saddle");
    check_path(
        opt,
        &[
            [0., 0., 0.],
            [0., 0., 0.90 * BOHR_PER_ANGSTROM],
            [0., 0., 1.95 * BOHR_PER_ANGSTROM],
        ],
    );
}
