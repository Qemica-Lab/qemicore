//! Explicit local artifact commands; no workspace lookup or chemistry execution.
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_uq::{
    Calibration,
    calibration::split::{Artifact, MAX_JSON_BYTES, Plan},
    estimator::Request,
};

pub(super) fn dispatch(args: &[String]) -> Result<()> {
    let ctx = Ctx::new().with_memory_limit(super::MEMORY_LIMIT);
    match args {
        [command, source, plan, output] if command == "split" => {
            // Retain admission for both bounded input text buffers while parsed
            // source/plan objects and the native artifact are built separately.
            let _input = ctx.reserve_memory((2 * MAX_JSON_BYTES) as u64)?;
            let source_text = read(Path::new(source))?;
            let plan_text = read(Path::new(plan))?;
            let _parsed = ctx.reserve_memory(
                ((source_text.len() + plan_text.len()) as u64 * 32 + (32 << 20))
                    .next_multiple_of(1 << 20),
            )?;
            let source = Calibration::from_json(&source_text)?;
            let plan: Plan = serde_json::from_str(&plan_text)
                .map_err(|e| invalid(&format!("invalid split plan: {e}")))?;
            let artifact = Artifact::build(&ctx, &source, &plan)?;
            let text = artifact.to_json()?;
            write_new(&ctx, output, &text)?;
            eprintln!(
                "calibrate: wrote {} replayable split models; validation is descriptive, coverage_verified=false",
                artifact.models().len()
            );
            Ok(())
        }
        [command, artifact] if command == "verify-split" => {
            let _input = ctx.reserve_memory(MAX_JSON_BYTES as u64)?;
            let text = read(Path::new(artifact))?;
            let verified = Artifact::from_json(&ctx, &text)?;
            eprintln!(
                "calibrate: replayed {} split models; source/plan {}; coverage_verified=false",
                verified.models().len(),
                verified.source_plan_hash()
            );
            Ok(())
        }
        [command, artifact, request, output] if command == "estimate-split" => {
            estimate(&ctx, artifact, request, output)
        }
        _ => Err(invalid(
            "usage: calibrate split <calibration.json> <plan.json> <new-output.json> | calibrate verify-split <artifact.json> | calibrate estimate-split <artifact.json> <request.json> <new-output.json>",
        )),
    }
}

fn estimate(ctx: &Ctx, artifact: &str, request: &str, output: &str) -> Result<()> {
    let _input = ctx.reserve_memory((2 * MAX_JSON_BYTES) as u64)?;
    let artifact_text = read(Path::new(artifact))?;
    let request_text = read(Path::new(request))?;
    let artifact = Artifact::from_json(ctx, &artifact_text)?;
    // Fund parsed request plus output serialization independently of the
    // artifact owner. Output includes one bounded validation report, not source.
    let _output = ctx
        .reserve_memory((request_text.len() as u64 * 32 + (64 << 20)).next_multiple_of(1 << 20))?;
    let request: Request = serde_json::from_str(&request_text)
        .map_err(|e| invalid(&format!("invalid estimate request: {e}")))?;
    let recorded = artifact.estimate(&request)?;
    let prediction = recorded.prediction();
    let key = Calibration::key(&prediction.request.method, &prediction.request.basis);
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "schema": "split-calibration-estimate/1",
        "coverage_verified": false,
        "source_plan_hash": artifact.source_plan_hash(),
        "prediction": prediction,
        "estimator": recorded.record(),
        "validation": artifact.models()[&key],
    }))
    .map_err(|e| invalid(&format!("cannot serialize split estimate: {e}")))?;
    write_new(ctx, output, &text)?;
    eprintln!(
        "calibrate: recorded split estimate; validation is descriptive, coverage_verified=false"
    );
    Ok(())
}

pub(super) fn write_new(ctx: &Ctx, output: &str, text: &str) -> Result<()> {
    if text.len() > MAX_JSON_BYTES {
        return Err(invalid("split output exceeds 32 MiB"));
    }
    ctx.check_cancelled()?;
    // Atomic path creation refuses existing files, symlinks and inputs.
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| QError::io(output, &e))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| QError::io(output, &e))
}

pub(super) fn read(path: &Path) -> Result<String> {
    let metadata =
        std::fs::metadata(path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    if !metadata.is_file() || metadata.len() > MAX_JSON_BYTES as u64 {
        return Err(invalid(
            "split input must be a regular file of at most 32 MiB",
        ));
    }
    let file = File::open(path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    if !file
        .metadata()
        .map_err(|e| QError::io(path.display().to_string(), &e))?
        .is_file()
    {
        return Err(invalid("split input is not a regular file"));
    }
    let mut text = String::new();
    file.take(MAX_JSON_BYTES as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|e| QError::io(path.display().to_string(), &e))?;
    if text.len() > MAX_JSON_BYTES {
        return Err(invalid("split input grew beyond 32 MiB"));
    }
    Ok(text)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "calibrate.split".into(),
        message: message.into(),
    }
}
