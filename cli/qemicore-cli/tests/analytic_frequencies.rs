//! Analytic frequencies through the standalone binary, with no executable PATH.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn analytic_frequency_json_toml_plan_and_report_are_standalone() {
    check_standalone("RHF", "He 0 0 0\nH 0.8 0.1 -0.05", 1, None);
}

#[test]
fn unrestricted_analytic_frequency_json_toml_plan_and_report_are_standalone() {
    check_standalone("UHF", "Li 0 0 0\nH 1.58 0.08 -0.04", 2, None);
}

#[test]
fn restricted_open_analytic_frequency_json_toml_plan_and_report_are_standalone() {
    check_standalone("ROHF", "Li 0 0 0\nH 1.58 0.08 -0.04", 2, None);
}

#[test]
fn restricted_ks_analytic_frequency_json_toml_are_standalone() {
    check_standalone("RKS", "He 0 0 0\nH 0.8 0.1 -0.05", 1, Some("PBE0"));
}

#[test]
fn unrestricted_ks_analytic_frequency_json_toml_are_standalone() {
    check_standalone("UKS", "Li 0 0 0\nH 1.2 0.1 -0.05", 2, Some("SVWN"));
}

fn check_standalone(reference: &str, geometry: &str, mult: u32, functional: Option<&str>) {
    let method = if reference == "ROHF" { "ROHF" } else { "HF" };
    let root = std::env::temp_dir().join(format!(
        "qemicore-analytic-frequencies-cli-{reference}-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let mut identity = None;
    for format in ["json", "toml"] {
        let request = root.join(format!("request.{format}"));
        let output = root.join("result.json");
        let report = root.join("report.md");
        let input = request_input(method, geometry, mult, functional, format);
        fs::write(&request, input).unwrap();
        let command = || {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
            cmd.current_dir(&root)
                .env_clear()
                .env("PATH", "")
                .env("RAYON_NUM_THREADS", "2");
            cmd
        };
        let child = command()
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .output()
            .unwrap();
        assert!(child.status.success(), "{child:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        let frequency = &result["freq_analytic"];
        assert_eq!(
            frequency["algorithm"],
            format!(
                "native-{}-hyperdual-{}-frequencies-v1",
                reference.to_ascii_lowercase(),
                if functional.is_some() { "cpks" } else { "cphf" }
            )
        );
        assert_eq!(frequency["reference"], reference);
        if let Some(f) = functional {
            assert_eq!(frequency["kohn_sham"]["functional"], f);
            assert_eq!(frequency["mixed_xc_evaluations"], 36);
            assert!(frequency["kohn_sham"]["grid_points"].as_u64().unwrap() > 0);
            assert!(fs::read_to_string(&report).unwrap().contains("true GMRES"));
        } else {
            assert!(frequency.get("kohn_sham").is_none());
            assert!(frequency.get("mixed_xc_evaluations").is_none());
        }
        if reference == "ROHF" {
            assert_eq!(frequency["reference_convention"], "roothaan");
            assert!(
                fs::read_to_string(&report)
                    .unwrap()
                    .contains("ROHF effective-Fock convention: `roothaan`")
            );
        } else {
            assert!(frequency.get("reference_convention").is_none());
        }
        assert_eq!(frequency["scf_evaluations"], 1);
        assert_eq!(frequency["response_evaluations"], 6);
        assert_eq!(frequency["infrared"]["response_evaluations"], 1);
        assert!(frequency.get("step").is_none());
        assert!(result.get("freq").is_none());
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("No Hessian displacement")
        );
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains(&format!("Native analytic {reference} Hessian"))
        );
        if let Some(id) = &identity {
            assert_eq!(id, &result["run"]["id"]);
        }
        identity = Some(result["run"]["id"].clone());
        let plan = command()
            .args(["plan", "--request"])
            .arg(&request)
            .output()
            .unwrap();
        assert!(plan.status.success(), "{plan:?}");
        let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
        assert_eq!(plan["run_id"], result["run"]["id"]);
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    fs::remove_dir(&root).unwrap();
}

fn request_input(
    method: &str,
    geometry: &str,
    mult: u32,
    functional: Option<&str>,
    format: &str,
) -> String {
    if format == "json" {
        let mut value = json!({"mol":{"geom":geometry,"charge":1,"mult":mult},
            "method":{"method":method,"basis":"STO-3G"},"task":{"prop":"frequencies"},
            "engine":{"hessian_response":"analytic","ir_response":"analytic"}});
        if let Some(f) = functional {
            value["method"]["functional"] = json!(f);
            value["engine"]["grid"] = json!({"radial":24,"angular_degree":11,"prune":false});
        }
        value.to_string()
    } else {
        let functional = functional.map_or_else(String::new, |f| format!("functional = \"{f}\"\n"));
        let grid = if functional.is_empty() {
            ""
        } else {
            "[engine.grid]\nradial = 24\nangular_degree = 11\nprune = false\n"
        };
        format!(
            "[mol]\ngeom = {}\ncharge = 1\nmult = {mult}\n[method]\nmethod = \"{method}\"\nbasis = \"STO-3G\"\n{functional}[task]\nprop = \"frequencies\"\n[engine]\nhessian_response = \"analytic\"\nir_response = \"analytic\"\n{grid}",
            serde_json::to_string(geometry).unwrap()
        )
    }
}
