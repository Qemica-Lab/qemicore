//! The committed schema and Python models are current, `--check` says so, and
//! `--check` fails — naming the file — when one is stale.
//!
//! Also runs the Python side (`bindings/qemicore-py/python/tests/test_models.py`,
//! standard library only) when a `python3` of at least 3.10 is on the `PATH`:
//! the round trip of real documents through the generated dataclasses is a
//! property of the generated text, so it belongs to the generator's gate too.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    py_models_gen::default_root()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("py-models-gen-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_committed_files_are_current() {
    let stale = py_models_gen::stale(&root()).unwrap();
    assert!(
        stale.is_empty(),
        "stale generated files (run `cargo run -p py-models-gen`): {stale:?}"
    );
}

#[test]
fn check_mode_passes_on_the_tree() {
    let out = Command::new(env!("CARGO_BIN_EXE_py-models-gen"))
        .arg("--check")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn check_mode_fails_on_a_stale_file_and_names_it() {
    let dir = scratch("stale");
    let written = py_models_gen::write_all(&dir).unwrap();
    assert!(written.iter().any(|p| p.ends_with("models/result.py")));
    let run = |dir: &Path| {
        Command::new(env!("CARGO_BIN_EXE_py-models-gen"))
            .args(["--check", "--root"])
            .arg(dir)
            .output()
            .unwrap()
    };
    assert!(run(&dir).status.success(), "a fresh rendering is current");

    let target = dir.join(py_models_gen::PYTHON_MODELS).join("job.py");
    let mut text = std::fs::read_to_string(&target).unwrap();
    text.push_str("\n# a hand edit\n");
    std::fs::write(&target, text).unwrap();
    std::fs::remove_file(dir.join(py_models_gen::DESERIALIZE_SCHEMA)).unwrap();

    let out = run(&dir);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("stale: bindings/qemicore-py/python/qemicore/models/job.py"));
    assert!(stderr.contains("stale: bindings/qemicore-py/schema/qemicore.deserialize.schema.json"));
    assert!(stderr.contains("2 generated file(s)"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rendering_is_deterministic() {
    assert_eq!(
        py_models_gen::render_all().unwrap(),
        py_models_gen::render_all().unwrap()
    );
}

/// A `python3` of at least 3.10 (the bindings' `requires-python`), if any.
fn python() -> Option<&'static str> {
    let out = Command::new("python3")
        .args(["-I", "-c", "import sys; print(sys.version_info >= (3, 10))"])
        .output()
        .ok()?;
    (out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "True")
        .then_some("python3")
}

#[test]
fn the_python_models_round_trip_real_documents() {
    let Some(python) = python() else {
        eprintln!(
            "SKIPPED: no python3 >= 3.10 on PATH; the Python round trip did not run \
             (the Rust schema tests still did)"
        );
        return;
    };
    let script = root().join("bindings/qemicore-py/python/tests/test_models.py");
    let out = Command::new(python)
        .arg("-I")
        .arg(&script)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("OK"), "{stderr}");
}
