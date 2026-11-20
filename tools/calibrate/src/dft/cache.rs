//! Atomic local checkpoints, keyed by the running executable rather than version alone.
use super::{Measurement, invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::Path,
};

const SCHEMA: &str = "dft-ladder-cache/1";
const MAX_BYTES: u64 = 8 << 20;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cache {
    schema: String,
    executable_hash: String,
    digest: String,
    pub measurements: BTreeMap<String, Measurement>,
}

pub(super) fn executable_hash(ctx: &Ctx) -> Result<String> {
    let path = std::env::current_exe().map_err(|e| QError::io("current executable", &e))?;
    let mut file = fs::File::open(&path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    let mut hash = blake3::Hasher::new();
    hash.update(b"qemicore-dft-calibrator-executable/1\0");
    let mut buffer = [0_u8; 16_384];
    loop {
        ctx.check_cancelled()?;
        let count = file
            .read(&mut buffer)
            .map_err(|e| QError::io(path.display().to_string(), &e))?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hash.finalize().to_hex().to_string())
}

pub(super) fn load(path: &Path, executable: &str) -> Result<Cache> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Cache {
                schema: SCHEMA.into(),
                executable_hash: executable.into(),
                digest: String::new(),
                measurements: BTreeMap::new(),
            });
        }
        Err(e) => return Err(QError::io(path.display().to_string(), &e)),
    };
    let mut text = String::new();
    file.take(MAX_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| QError::io(path.display().to_string(), &e))?;
    if text.len() as u64 > MAX_BYTES {
        return Err(invalid("calibration checkpoint exceeds eight MiB"));
    }
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| invalid(format!("invalid calibration checkpoint: {e}")))?;
    let count = value
        .get("measurements")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| invalid("calibration checkpoint has no measurement map"))?
        .len();
    if count > super::super::SPECIES.len() * (super::FUNCTIONALS.len() + 1) {
        return Err(invalid("too many calibration records"));
    }
    let cache: Cache = serde_json::from_value(value)
        .map_err(|e| invalid(format!("invalid calibration checkpoint: {e}")))?;
    if cache.schema != SCHEMA || cache.executable_hash != executable {
        return Err(invalid(
            "calibration checkpoint belongs to another schema or executable",
        ));
    }
    if cache.digest != qemicore_common::hash::content_hash(&cache.measurements, SCHEMA)?.to_string()
    {
        return Err(invalid(
            "calibration checkpoint measurement digest mismatch",
        ));
    }
    Ok(cache)
}

pub(super) fn save(path: &Path, cache: &mut Cache) -> Result<()> {
    cache.digest = qemicore_common::hash::content_hash(&cache.measurements, SCHEMA)?.to_string();
    write(path, cache)
}

pub(super) fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| invalid(format!("cannot serialize calibration: {e}")))?;
    if text.len() as u64 > MAX_BYTES {
        return Err(invalid("calibration checkpoint exceeds eight MiB"));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| QError::io(parent.display().to_string(), &e))?;
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| QError::io(temporary.display().to_string(), &e))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
        .map_err(|e| QError::io(temporary.display().to_string(), &e))?;
    drop(file);
    fs::rename(&temporary, path).map_err(|e| QError::io(path.display().to_string(), &e))
}
