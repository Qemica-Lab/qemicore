//! `py-models-gen [--check] [--root <workspace>]`
//!
//! Without `--check`, writes the two JSON Schema bundles and the Python model
//! modules (see the library docs for what and why). With `--check`, writes
//! nothing and fails with exit code 1, naming each file, when a committed copy
//! differs from a fresh rendering — the CI gate that keeps the Python API in
//! step with the Rust types.

use std::path::PathBuf;
use std::process::ExitCode;

use qemicore_common::QError;

fn main() -> ExitCode {
    let mut check = false;
    let mut root = py_models_gen::default_root();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--root" => match args.next() {
                Some(path) => root = PathBuf::from(path),
                None => return usage("--root needs a path"),
            },
            "-h" | "--help" => {
                println!("usage: py-models-gen [--check] [--root <workspace>]");
                return ExitCode::SUCCESS;
            }
            other => return usage(&format!("unknown argument `{other}`")),
        }
    }
    if check {
        match py_models_gen::stale(&root) {
            Ok(stale) if stale.is_empty() => {
                println!("py-models-gen: the schema and Python models are current");
                ExitCode::SUCCESS
            }
            Ok(stale) => {
                for path in &stale {
                    eprintln!("py-models-gen: stale: {path}");
                }
                eprintln!(
                    "py-models-gen: {} generated file(s) differ from the Rust types; \
                     run `cargo run -p py-models-gen` and commit the result",
                    stale.len()
                );
                ExitCode::from(1)
            }
            Err(error) => fail(&error),
        }
    } else {
        match py_models_gen::write_all(&root) {
            Ok(written) => {
                for path in &written {
                    println!("py-models-gen: wrote {path}");
                }
                ExitCode::SUCCESS
            }
            Err(error) => fail(&error),
        }
    }
}

fn usage(message: &str) -> ExitCode {
    eprintln!("py-models-gen: {message}\nusage: py-models-gen [--check] [--root <workspace>]");
    ExitCode::from(2)
}

fn fail(error: &QError) -> ExitCode {
    eprintln!("py-models-gen: {error}");
    ExitCode::from(2)
}
