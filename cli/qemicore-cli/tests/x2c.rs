//! Standalone X2C jobs through the ordinary CLI, with no executable PATH.
#[path = "x2c/frequencies.rs"]
mod frequencies;
#[path = "x2c/ks.rs"]
mod ks;
#[path = "x2c/nuclei.rs"]
mod nuclei;
#[path = "x2c/optimization.rs"]
mod optimization;
#[path = "x2c/quadrupole.rs"]
mod quadrupole;
#[path = "x2c/resource.rs"]
mod resource;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(label: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("qemicore-x2c-{label}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn command(&self, threads: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads);
        command
    }
    fn request(&self, value: &Value) {
        fs::write(self.0.join("request.json"), value.to_string()).unwrap();
    }
    fn run(&self, threads: &str, cached: bool) -> Value {
        let mut command = self.command(threads);
        command.args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--report",
            "report.md",
        ]);
        if cached {
            command.args(["--store", "cache.qdb"]);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // This directory was exclusively created by this test and contains only
        // its own requests, reports and SQLite sidecars.
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn request() -> Value {
    json!({"mol":{"geom":"O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043"},
        "method":{"method":"X2C-RHF","basis":"STO-3G"},"engine":{"fock":"direct"}})
}

#[test]
fn standalone_analytic_gradients_json_toml_cache_audit_and_threads_agree() {
    for (open, convention) in [
        (false, None),
        (true, None),
        (true, Some("roothaan")),
        (true, Some("davidson")),
    ] {
        let scratch =
            Scratch::new(convention.unwrap_or(if open { "uhf-gradient" } else { "rhf-gradient" }));
        let mut value = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7","charge":if open {2}else{1},"mult":if open {2}else{1}},
            "method":{"method":if open {"X2C-UHF"}else{"X2C-RHF"},"basis":"STO-3G"},
            "engine":{"fock":if open {"dense"}else{"direct"},"convergence":1e-11,"max_iterations":256},"task":{"prop":"gradient"}});
        if open {
            value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
        }
        if let Some(convention) = convention {
            value["method"]["method"] = json!("X2C-ROHF");
            value["engine"]["rohf_convention"] = json!(convention);
            value["mol"]["geom"] = json!("C 0 0 0\nH 0 0 1.1");
            value["mol"]["charge"] = json!(0);
        }
        scratch.request(&value);
        let planned = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        assert_eq!(plan["spec"]["task"]["prop"], "gradient");
        let fresh = scratch.run("1", true);
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["gradient"]["method"], "analytic");
        assert!(fresh["gradient"].get("step").is_none());
        assert_eq!(
            fresh["x2c"]["gradient"]["convention"],
            "sf-x2c-1e-stationary-hf-gradient/1"
        );
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(repeated["energy"], fresh["energy"]);
            assert_eq!(repeated["gradient"], fresh["gradient"]);
            assert_eq!(repeated["x2c"], fresh["x2c"]);
        }
        let warm = scratch.run("2", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["gradient"], fresh["gradient"]);
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let toml = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(toml.status.success(), "{toml:?}");
        let got: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(got["run"]["id"], fresh["run"]["id"]);
        assert_eq!(got["gradient"], fresh["gradient"]);
        let audited = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "audit.json",
                "--store",
                "cache.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(audited.status.success(), "{audited:?}");
        let audit: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
        assert_eq!(audit["cache_audit"]["compared_fields"], 51);
        assert_eq!(audit["gradient"], fresh["gradient"]);
        assert_eq!(audit["x2c"], fresh["x2c"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("decoupling and Pulay")
                && report.contains("does not bound the gradient")
        );
    }
}

#[test]
fn standalone_picture_changed_dipole_reports_reuses_and_audits() {
    let scratch = Scratch::new("dipole");
    let mut value = request();
    value["task"] = json!({"prop":"dipole"});
    scratch.request(&value);
    let fresh = scratch.run("2", true);
    assert_eq!(fresh["status"], "warn");
    assert_eq!(
        fresh["x2c"]["dipole"]["convention"],
        "sf-x2c-rkb-position/1"
    );
    assert_eq!(
        fresh["x2c"]["dipole"]["interpretation"],
        "fixed-decoupling-expectation"
    );
    let warm = scratch.run("2", true);
    assert_eq!(warm["run"]["cached"], true);
    assert_eq!(warm["x2c"], fresh["x2c"]);
    assert_eq!(warm["energy"], fresh["energy"]);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("Picture-changed electric dipole"));
    let audited = scratch
        .command("2")
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "audit.json",
            "--store",
            "cache.qdb",
            "--verify-cache",
        ])
        .output()
        .unwrap();
    assert!(audited.status.success(), "{audited:?}");
    let audit: Value =
        serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
    assert_eq!(audit["cache_audit"]["outcome"], "matched");
    assert_eq!(audit["cache_audit"]["compared_fields"], 51);
    assert_eq!(audit["x2c"], fresh["x2c"]);
}

#[test]
fn standalone_restricted_open_shell_conventions_reports_cache_and_threads_agree() {
    let scratch = Scratch::new("restricted-open-shell");
    let mut value = json!({"mol":{"geom":"C 0 0 0\nH 0 0 1.11","mult":2},"method":{"method":"X2C-ROHF","basis":"STO-3G"},"engine":{"fock":"direct","max_iterations":256,"rohf_convention":"davidson"}});
    scratch.request(&value);
    let planned = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    assert_eq!(plan["spec"]["engine"]["rohf_convention"], "davidson");
    let first = scratch.run("1", false);
    assert_eq!(first["run"]["id"], plan["run_id"]);
    assert_eq!(first["x2c"]["rohf"]["diagonal_convention"], "davidson");
    assert_eq!(
        first["x2c"]["rohf"]["effective_orbital_energies"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert!(first["diag"].get("homo").is_none() && first["diag"].get("lumo").is_none());
    for threads in ["2", "8"] {
        let repeated = scratch.run(threads, false);
        assert_eq!(repeated["energy"], first["energy"]);
        assert_eq!(repeated["diag"], first["diag"]);
        assert_eq!(repeated["x2c"], first["x2c"]);
    }
    let fresh = scratch.run("2", true);
    assert!(!fresh["run"]["cached"].as_bool().unwrap_or(false));
    assert_eq!(scratch.run("8", true)["run"]["cached"], true);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("not ionization energies"));
    assert!(report.contains("ROHF two-component spin identity"));
    let job = qemicore::common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
    fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
    let toml = scratch
        .command("2")
        .args(["plan", "--request", "request.toml"])
        .output()
        .unwrap();
    assert!(toml.status.success(), "{toml:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&toml.stdout).unwrap()["run_id"],
        plan["run_id"]
    );
    value["engine"]["rohf_convention"] = json!("roothaan");
    scratch.request(&value);
    let other = scratch.run("2", true);
    assert_ne!(other["run"]["id"], first["run"]["id"]);
    assert!(!other["run"]["cached"].as_bool().unwrap_or(false));
    assert!(
        (other["energy"]["total"].as_f64().unwrap() - first["energy"]["total"].as_f64().unwrap())
            .abs()
            < 1e-8
    );
}

#[test]
fn standalone_unrestricted_jobs_preserve_spin_identity_reports_and_thread_bits() {
    let scratch = Scratch::new("unrestricted");
    let value = json!({"mol":{"geom":"C 0 0 0\nH 0 0 1.11","mult":2},"method":{"method":"X2C-UHF","basis":"STO-3G"},"engine":{"fock":"direct","max_iterations":256}});
    scratch.request(&value);
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let planned: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(planned["x2c"]["convention"], "sf-x2c-1e-uhf/1");
    let first = scratch.run("1", false);
    assert_eq!(first["status"], "warn");
    assert_eq!(first["diag"]["s_squared_exact"], 0.75);
    assert_eq!(first["x2c"]["spin"]["alpha_electrons"], 4);
    assert_eq!(first["x2c"]["spin"]["beta_electrons"], 3);
    assert_eq!(first["run"]["id"], planned["run_id"]);
    for threads in ["2", "8"] {
        let repeated = scratch.run(threads, false);
        assert_eq!(repeated["diag"], first["diag"]);
        assert_eq!(repeated["energy"], first["energy"]);
        assert_eq!(repeated["x2c"], first["x2c"]);
    }
    let fresh = scratch.run("2", true);
    assert!(!fresh["run"]["cached"].as_bool().unwrap_or(false));
    let cached = scratch.run("8", true);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["x2c"], first["x2c"]);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("two-component collinear determinant diagnostic"));
    assert!(report.contains("contamination"));
    let job = qemicore::common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
    fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
    let toml = scratch
        .command("2")
        .args(["plan", "--request", "request.toml"])
        .output()
        .unwrap();
    assert!(toml.status.success(), "{toml:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&toml.stdout).unwrap()["run_id"],
        planned["run_id"]
    );
    let cap = scratch
        .command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(cap.status.success(), "{cap:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&cap.stdout).unwrap()["x2c"]["methods"],
        json!(["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"])
    );
}

#[test]
fn standalone_x2c_plan_run_cache_report_toml_and_thread_bits_agree() {
    let scratch = Scratch::new("normal-job");
    let value = request();
    scratch.request(&value);
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["x2c"]["primitive_functions"], 21);
    assert_eq!(plan["x2c"]["original_functions"], 7);
    let first = scratch.run("1", false);
    for threads in ["2", "8"] {
        let repeated = scratch.run(threads, false);
        assert_eq!(first["energy"], repeated["energy"]);
        assert_eq!(first["diag"], repeated["diag"]);
        assert_eq!(first["x2c"], repeated["x2c"]);
    }
    let fresh = scratch.run("2", true);
    assert!(!fresh["run"]["cached"].as_bool().unwrap_or(false));
    let mut changed = value;
    changed["task"] = json!({"intent":"standalone cache reader"});
    scratch.request(&changed);
    let cached = scratch.run("8", true);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["run"]["intent"], "standalone cache reader");
    assert_eq!(cached["x2c"], first["x2c"]);
    let query = qemicore::workflow::Query {
        method: Some("X2C-RHF".into()),
        ..Default::default()
    };
    let rows = qemicore::workflow::query::query(&scratch.0.join("cache.qdb"), &query).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].unc_total.is_nan());
    let certified = qemicore::workflow::Query {
        max_uncertainty: Some(1.0),
        ..query
    };
    assert!(
        qemicore::workflow::query::query(&scratch.0.join("cache.qdb"), &certified)
            .unwrap()
            .is_empty()
    );
    assert_eq!(first["run"]["id"], plan["run_id"]);
    assert_eq!(first["x2c"]["plan"], plan["x2c"]);
    assert_eq!(first["status"], "warn");
    assert_eq!(first["x2c"]["fock"], "direct");
    assert!(first.get("props").is_none());
    assert_eq!(first["unc"]["omitted"].as_array().unwrap().len(), 1);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("Relativistic Hamiltonian"));
    assert!(report.contains("not estimated"));
    let job = qemicore::common::schema::job::JobSpec::from_json(&changed.to_string()).unwrap();
    fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.toml"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["run_id"],
        plan["run_id"]
    );
    let output = scratch
        .command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["x2c"]["method"],
        "X2C-RHF"
    );
}

#[test]
fn cli_refuses_nonrelativistic_properties_and_uncertainty_targets_for_x2c() {
    let scratch = Scratch::new("refusals");
    for task in [
        json!({"prop":"gradient","step":0.001}),
        json!({"target":"1 kcal/mol"}),
        json!({"irreps":true}),
    ] {
        let mut value = request();
        value["task"] = task;
        scratch.request(&value);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains("X2C"));
        assert_eq!(output.status.code(), Some(2));
        assert!(
            message.contains("INVALID_INPUT") && message.contains("x2c.request"),
            "{message}"
        );
    }
}

#[test]
fn standalone_nonconvergence_keeps_the_failed_result_and_its_job_identity() {
    let scratch = Scratch::new("nonconvergence");
    let mut value = request();
    value["engine"]["max_iterations"] = json!(1);
    scratch.request(&value);
    let planned = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    let failed = scratch
        .command("2")
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--report",
            "report.md",
        ])
        .output()
        .unwrap();
    assert!(!failed.status.success());
    let parsed = qemicore::common::schema::result::CalcResult::from_json(
        &fs::read_to_string(scratch.0.join("result.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(parsed.run.id, plan["run_id"].as_str().unwrap());
    assert!(matches!(
        parsed.error,
        Some(qemicore::common::QError::ScfNoConvergence { .. })
    ));
    assert!(!parsed.diag.converged);
    assert_eq!(parsed.formula, "H2O");
    assert!(
        fs::read_to_string(scratch.0.join("report.md"))
            .unwrap()
            .contains("SCF_NO_CONV")
    );
}
