//! Real standalone retained artifacts, without PATH helpers or external engines.
use super::*;

#[test]
fn standalone_export_capabilities_keep_full_reference_and_cache_limits() {
    let completed = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let exports = &document["retained_interaction"]["reference_exports"];
    assert_eq!(exports["requests"], json!(["task.cubes", "task.molden"]));
    assert_eq!(
        exports["methods"],
        json!(["HF", "RHF", "UHF", "ROHF", "MP2"])
    );
    assert_eq!(
        exports["cube_fields"],
        json!([
            "density",
            "spin-density",
            "esp",
            "homo",
            "lumo",
            "mo:N",
            "alpha-homo",
            "alpha-lumo",
            "beta-homo",
            "beta-lumo",
            "alpha:N",
            "beta:N"
        ])
    );
    assert_eq!(
        exports["spin_density"],
        "actual full reference alpha-minus-beta electron-number density, e/bohr^3; zero for restricted closed shells; not magnetization"
    );
    assert_eq!(
        exports["orbital_cube_reference"],
        "RHF, UHF and ROHF, each by its own spelling; no default spin"
    );
    assert_eq!(
        exports["orbital_cube_spellings"]["UHF"],
        "alpha-homo, alpha-lumo, beta-homo, beta-lumo, alpha:N, beta:N; each spin's own set"
    );
    assert_eq!(
        exports["orbital_cube_spellings"]["ROHF"],
        "mo:N on the one shared spatial set; alpha-homo, alpha-lumo, beta-homo, beta-lumo by occupation; energies, and the mixing of orbitals within the doubly occupied and virtual blocks, from the selected native ROHF convention"
    );
    assert_eq!(exports["open_shell_orbital_cubes"], true);
    assert_eq!(
        exports["molden_spin_sets"]["UHF"],
        "Alpha and Beta; occupations 1/0 per spin"
    );
    assert_eq!(exports["max_cube_fields"], 132);
    assert_eq!(exports["max_field_name_bytes"], 32);
    assert_eq!(exports["max_grid_points"], 20_000_000);
    assert_eq!(exports["fixed_output_owners"], 1);
    assert_eq!(
        exports["automatic_family"],
        json!({
            "properties": ["resource"], "artifacts": "actual selected candidate",
            "retained_output_owners": 2
        })
    );
    assert_eq!(exports["cache"], "bypass");
    for field in [
        "cache_audit",
        "additional_scf",
        "correlated_density",
        "failure_partial_payload",
        "external_resources_required",
        "physical_accuracy_certified",
    ] {
        assert_eq!(exports[field], false, "{field}");
    }
    assert_eq!(exports["verification_in_progress"], false);
    assert_eq!(
        document["retained_interaction"]["verification_in_progress"],
        false
    );
}

fn directory() -> std::path::PathBuf {
    // Tests in this binary run in parallel and the clock is coarser than its
    // unit, so the time alone does not make a name unique; the counter does.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "qemicore-export-cli-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn cleanup(root: &Path) {
    for entry in fs::read_dir(root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn input(kind: usize) -> JobSpec {
    let mut value = serde_json::to_value(
        JobSpec::from_toml(include_str!(
            "../../../../doc/examples/shared-interaction-exports.toml"
        ))
        .unwrap(),
    )
    .unwrap();
    if kind == 0 {
        value["engine"]["interaction"] =
            json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02});
    } else if kind == 1 {
        value["mol"]["geom"] = json!("H 0 0 0\nH 0 0 0.85\nH 0 0 1.8");
        value["mol"]["mult"] = json!(2);
        value["method"]["method"] = json!("UHF");
        value["engine"]["interaction"] =
            json!({"kind":"thc","cholesky_threshold":1e-12,"rank":6,"max_iterations":0});
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn standalone_fixed_and_family_exports_preserve_bytes_threads_and_cache_bypass() {
    for kind in 0..3 {
        let root = directory();
        let spec = input(kind);
        fs::write(
            root.join("request.json"),
            serde_json::to_vec(&spec).unwrap(),
        )
        .unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        let sentinel = b"export cache must remain untouched";
        fs::write(root.join("untouched.qdb"), sentinel).unwrap();
        let mut expected = None;
        for (index, threads) in ["1", "2", "8"].into_iter().enumerate() {
            let request = if index == 1 {
                "request.toml"
            } else {
                "request.json"
            };
            let planned = command(&root, threads)
                .args(["plan", "--request", request])
                .output()
                .unwrap();
            assert!(planned.status.success(), "{planned:?}");
            let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
            let ran = command(&root, threads)
                .args([
                    "run",
                    "--request",
                    request,
                    "--output",
                    "result.json",
                    "--cube-dir",
                    ".",
                    "--molden",
                    "orbitals.molden",
                    "--store",
                    "untouched.qdb",
                ])
                .output()
                .unwrap();
            assert!(ran.status.success(), "{ran:?}");
            let actual = result(&root);
            assert_ne!(actual["status"], "fail");
            // The result schema omits `cached` when false; deserialize its
            // default instead of requiring a field absent from fresh results.
            let run: qemicore::common::schema::result::RunInfo =
                serde_json::from_value(actual["run"].clone()).unwrap();
            assert!(!run.cached);
            assert_eq!(actual["run"]["id"], plan["run_id"]);
            assert_eq!(fs::read(root.join("untouched.qdb")).unwrap(), sentinel);
            let files = ["density.cube", "esp.cube", "orbitals.molden"]
                .map(|name| fs::read(root.join(name)).unwrap());
            assert!(files.iter().all(|v| !v.is_empty()));
            let payload = (
                actual["run"]["id"].clone(),
                actual["energy"].clone(),
                actual["factorization"].clone(),
                files,
            );
            if let Some(old) = expected.replace(payload.clone()) {
                assert_eq!(old, payload);
            }
            let molden = fs::read_to_string(root.join("orbitals.molden")).unwrap();
            assert_eq!(
                molden.matches(" Spin= Beta").count(),
                if kind == 1 { 3 } else { 0 }
            );
            if kind == 2 {
                assert!(
                    actual["factorization"]["interaction"]["family"]["selected_candidate"]
                        .is_number()
                );
            }
        }
        let refused = command(&root, "2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--cube-dir",
                ".",
                "--molden",
                "orbitals.molden",
                "--store",
                "untouched.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(!refused.status.success());
        assert_eq!(fs::read(root.join("untouched.qdb")).unwrap(), sentinel);
        cleanup(&root);
    }
}

#[test]
fn standalone_refused_orbital_exports_write_no_partial_artifacts() {
    // A plain name on two spin sets, an index past the basis, a spin-labelled
    // name on a closed shell, and a beta index past the three beta orbitals.
    for (kind, field) in [(1, "homo"), (0, "mo:999"), (0, "alpha-homo"), (1, "beta:4")] {
        let root = directory();
        let mut spec = input(kind);
        spec.task.cubes = vec![field.into()];
        fs::write(
            root.join("request.json"),
            serde_json::to_vec(&spec).unwrap(),
        )
        .unwrap();
        let ran = command(&root, "2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--cube-dir",
                ".",
                "--molden",
                "orbitals.molden",
            ])
            .output()
            .unwrap();
        assert!(!ran.status.success());
        let failed = result(&root);
        assert_eq!(failed["status"], "fail");
        assert!(failed["error"].is_object());
        assert!(!root.join("orbitals.molden").exists());
        assert!(fs::read_dir(&root).unwrap().all(|entry| {
            entry
                .unwrap()
                .path()
                .extension()
                .is_none_or(|ext| ext != "cube")
        }));
        cleanup(&root);
    }
}

/// The values of a three-atom cube, read back from the file the CLI wrote.
fn cube_values(path: &Path) -> Vec<f64> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .skip(9)
        .flat_map(str::split_whitespace)
        .map(|token| token.parse().unwrap())
        .collect()
}

/// **A standalone open-shell run writes each spin's own orbitals.**
///
/// Three hydrogens as a UHF doublet through the retained THC provider: two
/// alpha electrons, one beta. The files are the same bytes at one, two and
/// eight workers, and they are checked against something no orbital was read
/// to make — `spin-density.cube` is contracted from the alpha-minus-beta
/// density matrix, and must equal `alpha:1² + alpha:2² − beta:1²` voxel by
/// voxel. `{:12.5E}` rounds each printed value by at most `u = 5e-6` of
/// itself, so each square carries `2u + u²` and the spin density `u`; the
/// bound below is that and nothing looser. With the spins exchanged the same
/// expression has the opposite sign, which the last assertion requires to fail.
#[test]
fn standalone_open_shell_orbital_cubes_are_spin_labelled_and_thread_identical() {
    let root = directory();
    let mut spec = input(1);
    spec.task.molden = false;
    spec.task.cubes = [
        "spin-density",
        " Alpha:1 ",
        "alpha:2",
        "BETA:1",
        "alpha-homo",
        "beta-lumo",
    ]
    .map(String::from)
    .to_vec();
    fs::write(
        root.join("request.json"),
        serde_json::to_vec(&spec).unwrap(),
    )
    .unwrap();
    let names = [
        "spin-density.cube",
        "alpha-1.cube",
        "alpha-2.cube",
        "beta-1.cube",
        "alpha-homo.cube",
        "beta-lumo.cube",
    ];
    let mut expected: Option<(Value, Vec<Vec<u8>>)> = None;
    for threads in ["1", "2", "8"] {
        let ran = command(&root, threads)
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--cube-dir",
                ".",
            ])
            .output()
            .unwrap();
        assert!(ran.status.success(), "{ran:?}");
        let actual = result(&root);
        assert_ne!(actual["status"], "fail");
        let files: Vec<Vec<u8>> = names
            .iter()
            .map(|name| fs::read(root.join(name)).unwrap())
            .collect();
        let payload = (actual["run"]["id"].clone(), files);
        if let Some(old) = expected.replace(payload.clone()) {
            assert_eq!(old, payload, "{threads} workers");
        }
    }
    let title = fs::read_to_string(root.join("alpha-1.cube")).unwrap();
    assert!(
        title.starts_with("alpha:1 in "),
        "the canonical name titles the file"
    );
    assert_eq!(
        title.lines().nth(1).unwrap().split(',').next().unwrap(),
        "alpha molecular orbital 1 (occupied)"
    );
    let [spin, alpha_1, alpha_2, beta_1, alpha_homo, _] =
        names.map(|name| cube_values(&root.join(name)));
    // The second alpha orbital is the alpha HOMO, by value and not by title.
    assert_eq!(alpha_homo, alpha_2);
    let u = 5e-6_f64;
    let square = (2. * u + u * u) / ((1. - u) * (1. - u));
    let mut reversed = 0_f64;
    for (point, &written) in spin.iter().enumerate() {
        let up = alpha_1[point].powi(2) + alpha_2[point].powi(2);
        let down = beta_1[point].powi(2);
        let bound = square * (up + down) + u / (1. - u) * written.abs() + 1e-13;
        assert!(
            (up - down - written).abs() <= bound,
            "voxel {point}: {} against {written}",
            up - down
        );
        reversed = reversed.max((down - up - written).abs() / bound);
    }
    assert!(reversed > 1e3, "exchanged spins must not pass: {reversed}");
    cleanup(&root);
}

/// The values of a cube with any number of atoms, read back from its file.
fn cube_field(path: &Path) -> Vec<f64> {
    let text = fs::read_to_string(path).unwrap();
    let atoms: usize = text
        .lines()
        .nth(2)
        .and_then(|line| line.split_whitespace().next())
        .and_then(|count| count.parse().ok())
        .unwrap();
    text.lines()
        .skip(6 + atoms)
        .flat_map(str::split_whitespace)
        .map(|token| token.parse().unwrap())
        .collect()
}

/// How far `Σ plus² − Σ minus²` sits from the printed spin density, as a
/// fraction of what printing allows, and the same for the exchanged spins.
///
/// `{:12.5E}` rounds each value by at most `u = 5e-6` of itself, so a square
/// carries `2u + u²` and the printed spin density `u`.
fn spin_identity(spin: &[f64], plus: &[Vec<f64>], minus: &[Vec<f64>]) -> (f64, f64) {
    let u = 5e-6_f64;
    let square = (2. * u + u * u) / ((1. - u) * (1. - u));
    let (mut worst, mut reversed) = (0_f64, 0_f64);
    for (point, &written) in spin.iter().enumerate() {
        let up: f64 = plus.iter().map(|cube| cube[point].powi(2)).sum();
        let down: f64 = minus.iter().map(|cube| cube[point].powi(2)).sum();
        let bound = square * (up + down) + u / (1. - u) * written.abs() + 1e-13;
        worst = worst.max((up - down - written).abs() / bound);
        reversed = reversed.max((down - up - written).abs() / bound);
    }
    (worst, reversed)
}

/// An ordinary job: no retained interaction, the default molecular path.
fn ordinary(method: &str, geometry: &str, multiplicity: u32, cubes: &[&str]) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {"geom": geometry, "mult": multiplicity},
        "method": {"method": method, "basis": "STO-3G"},
        "task": {"cubes": cubes},
        "engine": {"convergence": 1e-10, "max_iterations": 256, "stability": {"mode": "off"}}
    }))
    .unwrap()
}

const HYDROXYL: &str = "O 0 0 0\nH 0 0 0.97";
// Triplet methylene near its equilibrium: 1.078 Å bonds at 134 degrees.
const METHYLENE: &str = "C 0 0 0\nH 0 0.992 0.421\nH 0 -0.992 0.421";

/// **The ordinary path, through the binary this test was built with.**
///
/// The retained tests above never reach the ordinary executor, and the library
/// tests that do find their binary on disk, where it may be absent or stale.
/// Here `CARGO_BIN_EXE_qemicore` is the binary cargo has just built, run with
/// an empty `PATH`. A hydroxyl radical at UHF and triplet methylene at ROHF are
/// planned and run: the run carries the id the plan promised, and the files are
/// checked against `spin-density.cube`, which is contracted from the density
/// matrices and reads no orbital — `Σα² − Σβ²` for UHF, the two singly occupied
/// squares for ROHF — with the exchanged assignment required to fail.
#[test]
fn standalone_ordinary_open_shell_orbital_cubes_carry_their_spin_and_the_planned_id() {
    // Five alpha and four beta electrons, each spin from its own set.
    let mut cubes = vec!["spin-density".to_owned(), "alpha-homo".into()];
    cubes.extend((1..=5).map(|n| format!("alpha:{n}")));
    cubes.extend((1..=4).map(|n| format!("beta:{n}")));
    let names: Vec<&str> = cubes.iter().map(String::as_str).collect();
    let root = planned_and_run(&ordinary("UHF", HYDROXYL, 2, &names));
    let field = |name: &str| cube_field(&root.join(name));
    let alpha: Vec<Vec<f64>> = (1..=5).map(|n| field(&format!("alpha-{n}.cube"))).collect();
    let beta: Vec<Vec<f64>> = (1..=4).map(|n| field(&format!("beta-{n}.cube"))).collect();
    let spin = field("spin-density.cube");
    let (worst, reversed) = spin_identity(&spin, &alpha, &beta);
    assert!(worst <= 1., "UHF: {worst} of the printed-precision bound");
    assert!(reversed > 1e3, "UHF: exchanged spins at {reversed}");
    assert_eq!(field("alpha-homo.cube"), alpha[4]);
    let title = fs::read_to_string(root.join("beta-4.cube")).unwrap();
    assert!(title.starts_with("beta:4 in STO-3G, "));
    assert_eq!(
        title.lines().nth(1).unwrap().split(',').next().unwrap(),
        "beta molecular orbital 4 (occupied)"
    );
    cleanup(&root);

    // Three doubly and two singly occupied orbitals of one shared set.
    let cubes = [
        "spin-density",
        "mo:3",
        "mo:4",
        "mo:5",
        "alpha-homo",
        "beta-lumo",
        "beta-homo",
    ];
    let root = planned_and_run(&ordinary("ROHF", METHYLENE, 3, &cubes));
    let field = |name: &str| cube_field(&root.join(name));
    let spin = field("spin-density.cube");
    let singly = [field("mo-4.cube"), field("mo-5.cube")];
    let (worst, _) = spin_identity(&spin, &singly, &[]);
    assert!(worst <= 1., "ROHF: {worst} of the printed-precision bound");
    // A doubly occupied orbital in place of a singly occupied one does not pass.
    let (wrong, _) = spin_identity(&spin, &[field("mo-3.cube"), field("mo-5.cube")], &[]);
    assert!(wrong > 1e3, "ROHF: a doubly occupied orbital at {wrong}");
    assert_eq!(field("alpha-homo.cube"), singly[1]);
    assert_eq!(field("beta-lumo.cube"), singly[0]);
    assert_eq!(field("beta-homo.cube"), field("mo-3.cube"));
    let subtitle = fs::read_to_string(root.join("beta-lumo.cube")).unwrap();
    assert!(
        subtitle.lines().nth(1).unwrap().starts_with(
            "beta LUMO: ROHF spatial orbital 4 (singly occupied), shared by both spins"
        )
    );
    cleanup(&root);
}

/// Plan a request and run it into a fresh directory, which is returned with
/// the cube files in it. The run must succeed under the id the plan promised.
fn planned_and_run(spec: &JobSpec) -> std::path::PathBuf {
    let root = directory();
    fs::write(root.join("request.json"), serde_json::to_vec(spec).unwrap()).unwrap();
    let planned = command(&root, "2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    let ran = command(&root, "2")
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--cube-dir",
            ".",
        ])
        .output()
        .unwrap();
    assert!(ran.status.success(), "{ran:?}");
    let actual = result(&root);
    assert_ne!(actual["status"], "fail");
    assert_eq!(actual["run"]["id"], plan["run_id"]);
    root
}

/// **The ordinary planner and the ordinary run refuse the same requests.**
///
/// A spelling of another reference, a HOMO of a spin with no electrons, and an
/// index or a LUMO the basis cannot hold: `plan` exits with the refusal instead
/// of an id, and `run` — asked for the density beside the refused field —
/// exits with the same refusal, a failed result and no cube file at all.
#[test]
fn standalone_ordinary_plan_and_run_refuse_the_same_orbital_requests() {
    for (method, geometry, multiplicity, field, says) in [
        ("UHF", HYDROXYL, 2, "homo", "alpha-homo"),
        ("ROHF", METHYLENE, 3, "alpha:3", "mo:3"),
        ("RHF", "H 0 0 0\nF 0 0 0.917", 1, "alpha-homo", "homo"),
        ("UHF", "H 0 0 0", 2, "beta-homo", "no beta electrons"),
        ("UHF", HYDROXYL, 2, "beta:7", "this basis has 6"),
        ("ROHF", "H 0 0 0", 2, "alpha-lumo", "no alpha LUMO"),
    ] {
        let root = directory();
        let spec = ordinary(method, geometry, multiplicity, &["density", field]);
        fs::write(
            root.join("request.json"),
            serde_json::to_vec(&spec).unwrap(),
        )
        .unwrap();
        let planned = command(&root, "2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(!planned.status.success(), "{method} {field}: {planned:?}");
        let refusal = String::from_utf8_lossy(&planned.stderr).into_owned();
        assert!(
            refusal.contains("task.cubes") && refusal.contains(says),
            "{method} {field}: {refusal}"
        );
        let ran = command(&root, "2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--cube-dir",
                ".",
            ])
            .output()
            .unwrap();
        assert_eq!(ran.status.code(), planned.status.code(), "{method} {field}");
        let failed = result(&root);
        assert_eq!(failed["status"], "fail");
        let error = failed["error"].to_string();
        assert!(
            error.contains("task.cubes") && error.contains(says),
            "{method} {field}: {error}"
        );
        assert!(fs::read_dir(&root).unwrap().all(|entry| {
            entry
                .unwrap()
                .path()
                .extension()
                .is_none_or(|ext| ext != "cube")
        }));
        cleanup(&root);
    }
}
