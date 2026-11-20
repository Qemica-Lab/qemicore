//! JSON/TOML open-shell response through the standalone binary, without PATH.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn standalone_native_uhf_rohf_raman_without_external_resources() {
    let root = std::env::temp_dir().join(format!("qemicore-hf-raman-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for method in ["UHF", "ROHF"] {
        let request = root.join("request.json");
        let output = root.join("result.json");
        let report = root.join("report.md");
        fs::write(
            &request,
            json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74","charge":1,"mult":2},
                "method":{"method":method,"basis":"6-31G"},"task":{"prop":"frequencies"},
                "engine":{"raman_step":0.005,"convergence":1e-11,"stability":{"mode":"off"}}
            })
            .to_string(),
        )
        .unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", "2")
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
        let block = &result["freq"]["raman"];
        assert_eq!(
            block["response"],
            format!("static-{}-cphf", method.to_ascii_lowercase())
        );
        assert_eq!(block["scf_evaluations"], 2);
        assert!(block["activities_angstrom4_u"][0].as_f64().unwrap() > 0.0);
        assert_eq!(block["hartree_fock"].as_array().unwrap().len(), 2);
        assert_eq!(block["hartree_fock"][0]["reference"], method);
        assert_eq!(
            block["hartree_fock"][0]["iterations"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert!(
            block["hartree_fock"][0]["relative_residual"]
                .as_f64()
                .unwrap()
                <= 1e-9
        );
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("CG recurrence relative residual")
        );
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn standalone_native_cpks_raman_without_external_resources() {
    let root = std::env::temp_dir().join(format!("qemicore-ks-raman-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for open in [false, true] {
        let request = root.join("request.json");
        let output = root.join("result.json");
        let report = root.join("report.md");
        fs::write(&request, json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74","charge":i32::from(open),"mult":if open {2} else {1}},
            "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G","functional":"PBE0"},
            "task":{"prop":"frequencies"},
            "engine":{"raman_step":0.005,"grid":{"preset":"coarse"},"convergence":1e-11,"stability":{"mode":"off"}}
        }).to_string()).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", "2")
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
        let block = &result["freq"]["raman"];
        assert_eq!(
            block["response"],
            if open {
                "static-uks-cpks"
            } else {
                "static-rks-cpks"
            }
        );
        assert_eq!(block["scf_evaluations"], 2);
        assert!(block["activities_angstrom4_u"][0].as_f64().unwrap() > 0.0);
        assert_eq!(block["kohn_sham"].as_array().unwrap().len(), 2);
        assert_eq!(
            block["kohn_sham"][0]["algorithm"],
            "native-cpks-gmres-fixed-screen-v2"
        );
        assert!(block["kohn_sham"][0]["relative_residual"].as_f64().unwrap() <= 1e-9);
        assert!(fs::read_to_string(&report).unwrap().contains("Native CPKS"));
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn standalone_uhf_and_rohf_analytic_response() {
    let root =
        std::env::temp_dir().join(format!("qemicore-open-response-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for method in ["UHF", "ROHF"] {
        let extension = if method == "UHF" { "json" } else { "toml" };
        let request = root.join(format!("{method}.{extension}"));
        let output = root.join(format!("{method}-result.json"));
        let report = root.join(format!("{method}-report.md"));
        let geom = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";
        let input = if method == "UHF" {
            json!({"mol":{"geom":geom,"charge":1,"mult":2},"method":{"method":method,"basis":"STO-3G"},"task":{"prop":"polarizability"},"engine":{"response":"analytic","convergence":1e-10,"stability":{"mode":"off"}}}).to_string()
        } else {
            format!(
                "[mol]\ngeom = '''{geom}'''\ncharge = 1\nmult = 2\n[method]\nmethod = '{method}'\nbasis = 'STO-3G'\n[task]\nprop = 'polarizability'\n[engine]\nresponse = 'analytic'\nconvergence = 1e-10\n[engine.stability]\nmode = 'off'\n"
            )
        };
        fs::write(&request, input).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", "2")
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .output()
            .unwrap();
        assert!(child.status.success(), "{method}: {child:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_ne!(result["status"], "fail");
        assert_eq!(result["polarizability"]["method"], "analytic");
        assert_eq!(result["polarizability"]["field_au"], json!(0.));
        assert_eq!(
            result["polarizability"]["iterations"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert!(result["polarizability"]["isotropic_au"].as_f64().unwrap() > 0.);
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("Static polarizability by the coupled-perturbed solve")
        );
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn standalone_native_rks_and_uks_response_json_and_toml() {
    let root =
        std::env::temp_dir().join(format!("qemicore-ks-response-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for (method, mult, geom, extension) in [
        ("RHF", 1, "H 0 0 -0.37\nH 0 0 0.37", "json"),
        ("UHF", 2, "H 0 0 0", "toml"),
    ] {
        let request = root.join(format!("{method}.{extension}"));
        let output = root.join(format!("{method}-result.json"));
        let report = root.join(format!("{method}-report.md"));
        let input = if extension == "json" {
            json!({"mol":{"geom":geom,"mult":mult},"method":{"method":method,"basis":"6-31G","functional":"PBE0"},"task":{"prop":"polarizability"},"engine":{"response":"analytic","grid":{"preset":"coarse"},"convergence":1e-11,"stability":{"mode":"off"}}}).to_string()
        } else {
            format!(
                "[mol]\ngeom = '''{geom}'''\nmult = {mult}\n[method]\nmethod = '{method}'\nbasis = 'cc-pVDZ'\nfunctional = 'PBE0'\n[task]\nprop = 'polarizability'\n[engine]\nresponse = 'analytic'\nconvergence = 1e-11\n[engine.grid]\npreset = 'coarse'\n[engine.stability]\nmode = 'off'\n"
            )
        };
        fs::write(&request, input).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", "2")
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .output()
            .unwrap();
        assert!(child.status.success(), "{method}: {child:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_ne!(result["status"], "fail");
        let response = &result["polarizability"];
        assert!(response["isotropic_au"].as_f64().unwrap() > 0.0);
        assert_eq!(response["method"], "analytic");
        assert_eq!(response["field_au"], 0.0);
        assert_eq!(
            response["kohn_sham"]["reference"],
            if method == "RHF" { "RKS" } else { "UKS" }
        );
        assert!(response["kohn_sham"]["relative_residual"].as_f64().unwrap() <= 1e-9);
        assert_eq!(response["kohn_sham"]["raw_au"].as_array().unwrap().len(), 3);
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("raw unsymmetrized")
        );
        for file in [&request, &output, &report] {
            fs::remove_file(file).unwrap();
        }
    }
    fs::remove_dir(root).unwrap();
}
