//! Standalone supplied-density jobs, not an external periodic engine invocation.
use qemicore::common::{
    schema::{job::JobSpec, result::CalcResult},
    units::Length,
};
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn supplied_density_plan_run_reports_audits_and_query_work_without_external_programs() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-periodic-density-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let geom = format!(
        "density\n{}\n{} 0 0\n0 1 0\n0 0 1\nH\n2\nDirect\n.125 0 0\n.625 0 0\n",
        Length::bohr(1.).as_angstrom(),
        std::f64::consts::TAU
    );
    let mut value = json!({"mol":{"format":"poscar","geom":geom},"method":{"method":"PERIODIC-BADER","basis":"plane-waves"},"task":{"prop":"charges"},"cell":{"periodic":[true,true,true],"charges_e":[1.,1.],"bader":{"cutoff":0.6,"modes":[[0,0,0],[1,0,0],[-1,0,0]],"density":{"kind":"total","matrix":[[0.,0.],[0.,0.],[0.,0.],[0.,0.],[1.,0.],[0.,0.5],[0.,0.],[0.,-0.5],[0.25,0.]]},"origin":[0.,0.,0.],"counts":[32,4,4],"association_radius":0.8,"convention":"valence_only"}}});
    let command = |workers: &str| {
        let binary = std::env::var_os("QEMICORE_TEST_CLI")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        let mut c = Command::new(binary);
        c.current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("TMPDIR", &root)
            .env("RAYON_NUM_THREADS", workers);
        c
    };
    for (convergence, unresolved, bravais) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
        (false, true, true),
        (true, false, true),
        (true, true, true),
    ] {
        let s = configure(&mut value, &geom, convergence, unresolved, bravais);
        fs::write(&input, s.to_json().unwrap()).unwrap();
        fs::write(&toml, s.to_toml().unwrap()).unwrap();
        let planned = command("1")
            .args(["plan", "--request"])
            .arg(&input)
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        let mut expected = None;
        for (path, workers) in [(&input, "1"), (&toml, "2"), (&input, "8")] {
            let done = command(workers)
                .args(["run", "--request"])
                .arg(path)
                .arg("--output")
                .arg(&output)
                .arg("--report")
                .arg(&report)
                .arg("--store")
                .arg(&store)
                .arg("--verify-cache")
                .output()
                .unwrap();
            assert!(done.status.success(), "{done:?}");
            let result = CalcResult::from_json(&fs::read_to_string(&output).unwrap()).unwrap();
            assert!(result.energy.total.is_nan() && !result.diag.converged);
            assert_eq!(result.run.id, plan["run_id"].as_str().unwrap());
            let bader = serde_json::to_value(result.cell.unwrap().bader.unwrap()).unwrap();
            assert_eq!(bader.get("bravais").is_some(), bravais);
            check_populations(&bader, convergence, unresolved);
            if let Some(previous) = &expected {
                assert_eq!(&bader, previous);
                assert_eq!(
                    serde_json::to_value(result.cache_audit).unwrap()["outcome"],
                    "matched"
                );
            } else {
                expected = Some(bader);
            }
        }
        let md = fs::read_to_string(&report).unwrap();
        assert!(md.contains("No energy or SCF calculation was performed"));
        assert!(!md.contains("| **E** |"));
        assert_eq!(md.contains("Periodic spacing/phase stability"), convergence);
        assert_eq!(md.contains("Bravais Voronoi geometry"), bravais);
    }
    let queried = command("1")
        .args(["query", "--db"])
        .arg(&store)
        .arg("--json")
        .output()
        .unwrap();
    assert!(queried.status.success(), "{queried:?}");
    let rows: Value = serde_json::from_slice(&queried.stdout).unwrap();
    assert!(rows.to_string().contains("PERIODIC-BADER"));
    let evidence = String::from_utf8(queried.stdout).unwrap();
    assert!(evidence.contains("\"e_total\":null") || evidence.contains("\"e_total\": null"));
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn configure(
    value: &mut Value,
    geom: &str,
    convergence: bool,
    unresolved: bool,
    bravais: bool,
) -> JobSpec {
    value["mol"]["geom"] = json!(if bravais {
        geom.replace("\n0 0 1\n", "\n0 0.25 1\n")
    } else {
        geom.to_owned()
    });
    value["cell"]["bader"]["counts"] = json!(if convergence { [16, 2, 2] } else { [32, 4, 4] });
    value["cell"]["bader"]["association_radius"] = json!(if unresolved { 0.01 } else { 0.9 });
    if convergence {
        value["cell"]["bader"]["convergence"] = json!({"population_tolerance":1e-10,"count_tolerance":1e-10,"volume_tolerance_bohr3":1e-10,"max_rounds":2,"consecutive_rounds":2});
    } else {
        value["cell"]["bader"]
            .as_object_mut()
            .unwrap()
            .remove("convergence");
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

fn check_populations(bader: &Value, convergence: bool, unresolved: bool) {
    if convergence {
        assert_eq!(bader["counts"], json!([64, 8, 8]));
        assert_eq!(bader["convergence"]["history"].as_array().unwrap().len(), 2);
        assert_eq!(
            bader["convergence"]["stop"]["status"],
            if unresolved {
                "round_limit"
            } else {
                "converged"
            }
        );
    } else {
        assert!(bader.get("convergence").is_none());
    }
    assert_eq!(
        bader["charges_e"]
            .as_array()
            .unwrap()
            .iter()
            .all(Value::is_null),
        unresolved
    );
}
