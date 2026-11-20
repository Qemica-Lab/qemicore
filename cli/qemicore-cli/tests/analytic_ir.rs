//! Analytic IR through the standalone CLI, outside the checkout with empty PATH.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn standalone_native_analytic_ir_json_and_toml_without_external_resources() {
    standalone("RHF", "He 0 0 0\nH 0.8 0.1 -0.05", 1);
}

#[test]
fn standalone_native_unrestricted_ir_json_and_toml_without_external_resources() {
    standalone("UHF", "Li 0.1 -0.2 0.3\nH 1.16 0.12 1.31", 2);
}

#[test]
fn standalone_native_restricted_open_ir_json_and_toml_without_external_resources() {
    standalone("ROHF", "Li 0.1 -0.2 0.3\nH 1.16 0.12 1.31", 2);
}

#[test]
fn standalone_native_ks_ir_json_and_toml_without_external_resources() {
    standalone("RKS", "He 0 0 0\nH 0.8 0.1 -0.05", 1);
    standalone("UKS", "Li 0 0 0\nH 1.2 0.1 -0.05", 2);
}

fn standalone(reference: &str, geometry: &str, multiplicity: u32) {
    let ks = matches!(reference, "RKS" | "UKS");
    let root = std::env::temp_dir().join(format!(
        "qemicore-analytic-ir-cli-{reference}-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    for format in ["json", "toml"] {
        let request = root.join(format!("request.{format}"));
        let output = root.join("result.json");
        let report = root.join("report.md");
        fs::write(
            &request,
            request_input(reference, geometry, multiplicity, format),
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
        let ir = &result["freq"]["infrared_analytic"];
        assert_eq!(
            ir["algorithm"],
            format!(
                "native-{}-nuclear-{}-ir-v1",
                reference.to_ascii_lowercase(),
                if ks { "cpks" } else { "cphf" }
            )
        );
        assert_eq!(ir["reference"], reference);
        if matches!(reference, "UHF" | "ROHF") || ks {
            assert!(ir["primary_density_max_difference"].as_f64().unwrap() <= 2e-7);
            assert!(ir["primary_energy_difference_hartree"].as_f64().unwrap() <= 2e-7);
        }
        if ks {
            assert_eq!(ir["kohn_sham"]["functional"], "PBE0");
            assert_eq!(
                ir["kohn_sham"]["residual_convention"],
                "true-relative-gmres-orbital-equation"
            );
            assert!(
                fs::read_to_string(&report)
                    .unwrap()
                    .contains("true relative GMRES")
            );
        }
        if reference == "ROHF" {
            assert_eq!(ir["reference_convention"], "roothaan");
            assert!(
                fs::read_to_string(&report)
                    .unwrap()
                    .contains("Primary ROHF consistency")
            );
        } else {
            assert!(ir.get("reference_convention").is_none());
        }
        assert_eq!(ir["scf_evaluations"], 1);
        assert_eq!(ir["response_evaluations"], 1);
        assert_eq!(ir["origin_bohr"], json!([0., 0., 0.]));
        assert!(ir.get("step_bohr").is_none());
        assert!(result["freq"].get("infrared").is_none());
        assert!(ir["intensities_km_mol"][0].as_f64().unwrap() > 0.);
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("No dipole finite-difference step")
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
    assert!(caps.status.success(), "{caps:?}");
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(
        caps["infrared"]["analytic"]["result"],
        "freq.infrared_analytic"
    );
    fs::remove_dir(&root).unwrap();
}

fn request_input(reference: &str, geometry: &str, multiplicity: u32, format: &str) -> String {
    let method = match reference {
        "RKS" => "RHF",
        "UKS" => "UHF",
        other => other,
    };
    let mut input = if format == "json" {
        json!({"mol":{"geom":geometry,"charge":1,"mult":multiplicity},
            "method":{"method":method,"basis":"STO-3G"},"task":{"prop":"frequencies"},
            "engine":{"ir_response":"analytic","convergence":1e-11,"max_iterations":200,
                "stability":{"mode":"off"}}})
        .to_string()
    } else {
        format!(
            "[mol]\ngeom = {}\ncharge = 1\nmult = {multiplicity}\n[method]\nmethod = \"{method}\"\nbasis = \"STO-3G\"\n[task]\nprop = \"frequencies\"\n[engine]\nir_response = \"analytic\"\nconvergence = 1e-11\nmax_iterations = 200\n[engine.stability]\nmode = \"off\"\n",
            serde_json::to_string(geometry).unwrap(),
        )
    };
    if matches!(reference, "RKS" | "UKS") {
        if format == "json" {
            let mut value: Value = serde_json::from_str(&input).unwrap();
            value["method"]["functional"] = json!("PBE0");
            value["engine"]["grid"] = json!({"radial":24,"angular_degree":11,"prune":false});
            input = value.to_string();
        } else {
            input = input.replacen("[task]", "functional = \"PBE0\"\n[task]", 1);
            input.push_str("[engine.grid]\nradial = 24\nangular_degree = 11\nprune = false\n");
        }
    }
    input
}
