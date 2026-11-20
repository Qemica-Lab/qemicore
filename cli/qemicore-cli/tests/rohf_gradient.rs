//! Ordinary ROHF gradients with no executable or data outside the binary.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn standalone_rohf_gradient_json_toml_plan_report_and_numerical_override() {
    let root =
        std::env::temp_dir().join(format!("qemicore-rohf-gradient-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for (format, fock, step) in [
        ("json", "dense", None),
        ("toml", "direct", None),
        ("json", "direct", Some(1e-4)),
    ] {
        let request = root.join(format!("request.{format}"));
        let output = root.join("result.json");
        let report = root.join("report.md");
        let input = if format == "json" {
            json!({"mol":{"geom":"H 0 0 0\nH 0 0 1.1","charge":1,"mult":2},
                "method":{"method":"ROHF","basis":"STO-3G"},
                "task":{"prop":"gradient","step":step},
                "engine":{"fock":fock,"convergence":1e-11}})
            .to_string()
        } else {
            format!(
                "[mol]\ngeom = \"H 0 0 0\\nH 0 0 1.1\"\ncharge = 1\nmult = 2\n[method]\nmethod = \"ROHF\"\nbasis = \"STO-3G\"\n[task]\nprop = \"gradient\"\n[engine]\nfock = \"{fock}\"\nconvergence = 1e-11\n"
            )
        };
        fs::write(&request, input).unwrap();
        let command = || {
            let mut c = Command::new(env!("CARGO_BIN_EXE_qemicore"));
            c.current_dir(&root)
                .env_clear()
                .env("PATH", "")
                .env("RAYON_NUM_THREADS", "2");
            c
        };
        let plan = command()
            .args(["plan", "--request"])
            .arg(&request)
            .output()
            .unwrap();
        assert!(plan.status.success(), "{plan:?}");
        let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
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
        assert_eq!(result["run"]["id"], plan["run_id"]);
        let method = if step.is_some() {
            "finite-difference"
        } else {
            "analytic"
        };
        assert_eq!(result["gradient"]["method"], method);
        assert_eq!(result["gradient"]["step"].as_f64(), step);
        assert_eq!(plan["spec"]["task"]["step"].as_f64(), step);
        assert!(fs::read_to_string(&report).unwrap().contains(method));
        assert_eq!(
            result["gradient"]["components"].as_array().unwrap().len(),
            2
        );
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    let caps = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", "")
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(caps.status.success());
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(caps["rohf_gradients"]["external_runtime_required"], false);
    assert_eq!(
        caps["rohf_gradients"]["numerical_override"],
        "explicit task.step in Bohr"
    );
    fs::remove_dir(&root).unwrap();
}
