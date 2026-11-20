//! `qemicore run` on a plane-wave cell job, as a user types it: a TOML
//! request with a `[cell]` block, a result document, a report, and the
//! downfolded model written where the command line says.
//!
//! ```text
//! qemicore run -r si.toml -o si.json --report si.md --model si.model.json --hr-dat si_hr.dat
//! ```

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const REQUEST: &str = r#"
[mol]
geom = """
Si
1.0
0 2.715 2.715
2.715 0 2.715
2.715 2.715 0
Si
2
Direct
0 0 0
0.25 0.25 0.25
"""
format = "poscar"

[method]
method = "PW-DFT"
functional = "PBE"

[task]
prop = "downfold"

[cell]
periodic = [true, true, true]

[cell.plane_wave]
cutoff_ha = 3.0
allow_low_cutoff = true

[cell.plane_wave.kmesh]
divisions = [2, 2, 2]

[cell.wannier]
mesh = [2, 2, 2]
bands = 4
group = [0, 4]

[[cell.wannier.trials]]
kind = "gaussian"
centre = [0.125, 0.125, 0.125]
l = 0
m = 0
width_bohr = 1.5

[[cell.wannier.trials]]
kind = "gaussian"
centre = [-0.375, 0.125, 0.125]
l = 0
m = 0
width_bohr = 1.5

[[cell.wannier.trials]]
kind = "gaussian"
centre = [0.125, -0.375, 0.125]
l = 0
m = 0
width_bohr = 1.5

[[cell.wannier.trials]]
kind = "gaussian"
centre = [0.125, 0.125, -0.375]
l = 0
m = 0
width_bohr = 1.5

[cell.downfold]
interactions = "none"
"#;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-plane-wave-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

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

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_cell_job_runs_end_to_end_and_writes_its_model_where_the_flags_say() {
    let root = scratch("run");
    std::fs::write(root.join("si.toml"), REQUEST).unwrap();
    let ran = qemicore(
        &root,
        "run -r si.toml -o si.json --report si.md --model si.model.json --hr-dat si_hr.dat",
    );
    assert_eq!(ran.status.code(), Some(0), "{ran:?}");
    let result = read_json(&root.join("si.json"));
    assert!(result["error"].is_null(), "{}", result["error"]);
    assert_eq!(result["run"]["engine"], "native-plane-wave");
    assert_eq!(result["formula"], "Si2");
    assert_eq!(result["plan"]["level"], "PBE/PW(3 Ha, 2×2×2)");
    let block = &result["plane_wave"];
    assert_eq!(block["reported"], "total");
    assert_eq!(result["energy"]["total"], block["energies"]["total"]);
    assert_eq!(block["electrons"], 8.0);
    let model = &block["downfold"];
    assert_eq!(model["wannier"], 4);
    assert_eq!(model["centres_bohr"].as_array().unwrap().len(), 4);
    assert!(model["interactions"].is_null());
    // The flags asked for both files: they are in the identity and on disk.
    assert_eq!(model["exports"], serde_json::json!(["hr_dat", "json"]));
    let written: Value = read_json(&root.join("si.model.json"));
    assert_eq!(written["schema"], "qemicore.tight-binding/1");
    assert_eq!(written["wannier"], 4);
    let hr = std::fs::read_to_string(root.join("si_hr.dat")).unwrap();
    let mut lines = hr.lines();
    assert!(
        lines
            .next()
            .unwrap()
            .contains(result["run"]["id"].as_str().unwrap())
    );
    assert_eq!(lines.next().unwrap().trim(), "4");
    assert_eq!(
        lines.next().unwrap().trim().parse::<usize>().unwrap(),
        written["vectors"].as_array().unwrap().len()
    );
    let report = std::fs::read_to_string(root.join("si.md")).unwrap();
    for expected in [
        "## Plane-wave DFT",
        "### Downfolded model",
        "PLANE_WAVE_LOW_CUTOFF",
    ] {
        assert!(report.contains(expected), "{expected}");
    }

    // The plan of the same request, and the same run id.
    let planned = qemicore(&root, "plan --request si.toml");
    assert_eq!(planned.status.code(), Some(0), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    assert_eq!(plan["basis"]["name"], "plane-waves");
    assert!(
        plan["cost"]["not_yet"]
            .as_str()
            .unwrap()
            .contains("plane-wave")
    );

    // A document that asks for a file and no flag to place it is refused:
    // the engine does not choose a file name.
    let asking = REQUEST.replace(
        "interactions = \"none\"",
        "interactions = \"none\"\nexport = [\"hr_dat\"]",
    );
    std::fs::write(root.join("asking.toml"), asking).unwrap();
    let refused = qemicore(&root, "run -r asking.toml -o asking.json");
    assert_eq!(refused.status.code(), Some(2), "{refused:?}");
    let failed = read_json(&root.join("asking.json"));
    assert_eq!(failed["error"]["code"], "INVALID_INPUT");
    assert!(
        failed["error"]["field"]
            .as_str()
            .unwrap()
            .contains("--hr-dat"),
        "{failed}"
    );

    // A wavefunction method on the cell is refused by name, with a way through.
    let hf = REQUEST.replace("method = \"PW-DFT\"", "method = \"HF\"");
    std::fs::write(root.join("hf.toml"), hf).unwrap();
    let refused = qemicore(&root, "run -r hf.toml -o hf.json");
    assert_eq!(refused.status.code(), Some(3), "{refused:?}");
    let failed = read_json(&root.join("hf.json"));
    assert_eq!(failed["error"]["code"], "UNSUPPORTED");
    assert!(
        failed["error"]["what"]
            .as_str()
            .unwrap()
            .contains("plane-wave"),
        "{failed}"
    );
    assert_eq!(
        failed["remediation"][0]["action"]["patch"][0]["value"],
        "PW-DFT"
    );
    let _ = std::fs::remove_dir_all(&root);
}
