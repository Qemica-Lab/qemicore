//! Offline UPF import, verification and manifest generation, for scalar- and
//! fully relativistic norm-conserving data. No network client.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_pbc::pseudo::{Loaded, MAX_BYTES, Provenance, source_hash, upf};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::process::ExitCode;

const USAGE: &str = "pseudo-vendor import <input.upf> --provenance <source.json> --out <new.qpp>\n  pseudo-vendor verify <file.qpp>...\n  pseudo-vendor hash <source-file>...\n  pseudo-vendor manifest <file.qpp>... --out <new-manifest.json>\nOutputs must not already exist. Inputs are local; nothing is downloaded.";

#[cfg(test)]
mod tests;

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(message) => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("pseudo-vendor: {error}");
            ExitCode::from(2)
        }
    }
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "pseudo-vendor".into(),
        message: message.into(),
    }
}

fn read(path: &str, max: usize) -> Result<String> {
    let file = std::fs::File::open(path).map_err(|e| QError::io(path, &e))?;
    let mut text = String::new();
    file.take((max + 1) as u64)
        .read_to_string(&mut text)
        .map_err(|e| QError::io(path, &e))?;
    if text.len() > max {
        return Err(invalid("input exceeds size limit"));
    }
    Ok(text)
}

fn write_new(path: &str, text: &str) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| QError::io(path, &e))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| QError::io(path, &e))
}

fn run(args: &[String]) -> Result<String> {
    let ctx = Ctx::new().with_memory_limit(512 * 1024 * 1024);
    match args.first().map(String::as_str) {
        Some("import") if args.len() == 6 && args[2] == "--provenance" && args[4] == "--out" => {
            let source = read(&args[1], MAX_BYTES)?;
            let provenance: Provenance = serde_json::from_str(&read(&args[3], 65_536)?)
                .map_err(|e| invalid(e.to_string()))?;
            let loaded = upf::import(&ctx, &source, provenance)?;
            let text = loaded.to_json(&ctx)?;
            let checked = Loaded::parse(&ctx, &text)?;
            if checked.document().recorded_hash != loaded.document().recorded_hash {
                return Err(invalid("round-trip identity changed"));
            }
            write_new(&args[5], &text)?;
            Ok(loaded.document().recorded_hash.clone())
        }
        Some("verify" | "hash") if args.len() > 1 => {
            let mut hashes = BTreeMap::new();
            for path in &args[1..] {
                let text = read(path, MAX_BYTES)?;
                let hash = if args[0] == "hash" {
                    source_hash(&ctx, &text)?
                } else {
                    Loaded::parse(&ctx, &text)?.document().recorded_hash.clone()
                };
                if hashes.insert(path, hash).is_some() {
                    return Err(invalid("duplicate input path"));
                }
            }
            serde_json::to_string_pretty(&hashes).map_err(|e| invalid(e.to_string()))
        }
        Some("manifest") if args.len() >= 4 && args[args.len() - 2] == "--out" => {
            let mut entries = BTreeMap::new();
            for path in &args[1..args.len() - 2] {
                let text = read(path, MAX_BYTES)?;
                let loaded = Loaded::parse(&ctx, &text)?;
                let d = loaded.document();
                let symbol = d.payload.header["element"].trim();
                let entry = serde_json::json!({ "recorded_hash": d.recorded_hash, "provenance": d.payload.provenance });
                if entries.insert(symbol.to_owned(), entry).is_some() {
                    return Err(invalid("duplicate element in manifest"));
                }
            }
            let text = serde_json::to_string_pretty(
                &serde_json::json!({"schema": "qemicore-pseudo-manifest/0.1", "elements": entries}),
            )
            .map_err(|e| invalid(e.to_string()))?;
            write_new(&args[args.len() - 1], &text)?;
            Ok(format!("verified {} manifest entries", entries.len()))
        }
        _ => Err(invalid(USAGE)),
    }
}
