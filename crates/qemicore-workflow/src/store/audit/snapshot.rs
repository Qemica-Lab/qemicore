//! Stream the exhaustive typed result projection into per-field fingerprints.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::result::{CalcResult, RunInfo},
};
use serde::Serialize;
use std::io::{self, Write};

const MAX_BYTES: u64 = 64 * 1024 * 1024;

pub(super) struct Snapshot {
    pub fields: Vec<Field>,
    pub digest: blake3::Hash,
    pub bytes: u64,
}

pub(super) struct Field {
    name: &'static str,
    hash: blake3::Hash,
    bytes: u64,
}

#[derive(Serialize)]
struct StableRun<'a> {
    id: &'a str,
    version: &'a str,
    numerical_convention: Option<&'a str>,
    engine: &'a str,
    determinism: &'a str,
    memory_limit_bytes: u64,
}

fn stable_run(run: &RunInfo) -> StableRun<'_> {
    let RunInfo {
        id,
        cached: _,
        version,
        numerical_convention,
        engine,
        wall_seconds: _,
        determinism,
        memory_limit_bytes,
        intent: _,
        experiment: _,
        distributed: _,
        files: _,
    } = run;
    StableRun {
        id,
        version,
        numerical_convention: numerical_convention.as_deref(),
        engine,
        determinism,
        memory_limit_bytes: *memory_limit_bytes,
    }
}

// No `..`: a new result/run field must be reviewed for inclusion or deliberate
// invocation-only exclusion. Nested scientific fields serialize automatically.
macro_rules! project {
    ($result:expr, $visit:ident) => {
        let CalcResult {
            // Attached by the entry point that adapted the basis set, after
            // the job proper — the same job rewritten to run in the adapted
            // set — returned. That job is what is stored and replayed, and
            // it never carries the report.
            basis_adaptation: _,
            // Likewise attached by the entry point that chose the basis set
            // (`method.basis = "auto"`), after the job naming the chosen set
            // returned.
            basis_selection: _,
            cache_audit: _,
            counterpoise,
            ecp,
            x2c,
            cell,
            plane_wave,
            gaussian_bloch,
            model,
            schema,
            status,
            run,
            formula,
            plan,
            energy,
            unc,
            diag,
            gradient,
            factorization,
            fitting,
            correlation,
            coupled_cluster,
            multireference,
            field_dipole,
            excitations,
            answer,
            anharmonic,
            solvation,
            embedding,
            dispersion,
            fragmentation,
            symmetry,
            polarizability,
            hyperpolarizability,
            spectroscopy,
            gw,
            rpa,
            basis_correction,
            md,
            resource,
            dynamics,
            opt,
            freq,
            freq_analytic,
            thermo,
            irc,
            neb,
            props,
            orbitals,
            decisions,
            warnings,
            remediation,
            error,
        } = $result;
        $visit!(run, &stable_run(run));
        $visit!(counterpoise, counterpoise);
        $visit!(ecp, ecp);
        $visit!(x2c, x2c);
        $visit!(cell, cell);
        $visit!(plane_wave, plane_wave);
        $visit!(gaussian_bloch, gaussian_bloch);
        $visit!(model, model);
        $visit!(schema, schema);
        $visit!(status, status);
        $visit!(formula, formula);
        $visit!(plan, plan);
        $visit!(energy, energy);
        $visit!(unc, unc);
        $visit!(diag, diag);
        $visit!(gradient, gradient);
        $visit!(factorization, factorization);
        $visit!(fitting, fitting);
        $visit!(correlation, correlation);
        $visit!(coupled_cluster, coupled_cluster);
        $visit!(multireference, multireference);
        $visit!(field_dipole, field_dipole);
        $visit!(excitations, excitations);
        $visit!(answer, answer);
        $visit!(anharmonic, anharmonic);
        $visit!(solvation, solvation);
        $visit!(embedding, embedding);
        $visit!(dispersion, dispersion);
        $visit!(fragmentation, fragmentation);
        $visit!(symmetry, symmetry);
        $visit!(polarizability, polarizability);
        $visit!(hyperpolarizability, hyperpolarizability);
        $visit!(spectroscopy, spectroscopy);
        $visit!(gw, gw);
        $visit!(rpa, rpa);
        $visit!(basis_correction, basis_correction);
        $visit!(md, md);
        $visit!(resource, resource);
        $visit!(dynamics, dynamics);
        $visit!(opt, opt);
        $visit!(freq, freq);
        $visit!(freq_analytic, freq_analytic);
        $visit!(thermo, thermo);
        $visit!(irc, irc);
        $visit!(neb, neb);
        $visit!(props, props);
        $visit!(orbitals, orbitals);
        $visit!(decisions, decisions);
        $visit!(warnings, warnings);
        $visit!(remediation, remediation);
        $visit!(error, error);
    };
}

pub(super) fn of(ctx: &Ctx, result: &CalcResult) -> Result<Snapshot> {
    let mut bytes = 0;
    let mut fields = Vec::new();
    macro_rules! include {
        ($name:ident, $value:expr) => {
            let before = bytes;
            fields.push(Field {
                name: stringify!($name),
                hash: field(ctx, $value, &mut bytes)?,
                bytes: bytes - before,
            });
        };
    }
    project!(result, include);
    let mut combined = blake3::Hasher::new();
    combined.update(b"qemicore/cache-scientific-json/1\0");
    for field in &fields {
        combined.update(&(field.name.len() as u64).to_le_bytes());
        combined.update(field.name.as_bytes());
        combined.update(field.hash.as_bytes());
    }
    Ok(Snapshot {
        fields,
        digest: combined.finalize(),
        bytes,
    })
}

pub(super) fn differences(
    ctx: &Ctx,
    left: &CalcResult,
    right: &CalcResult,
    a: &Snapshot,
    b: &Snapshot,
) -> Result<Vec<String>> {
    let mut differences = Vec::new();
    let mut index = 0;
    macro_rules! compare {
        (run, $value:expr) => { compare!(@field run, $value, &stable_run(&right.run)); };
        ($name:ident, $value:expr) => { compare!(@field $name, $value, &right.$name); };
        (@field $name:ident, $left:expr, $right:expr) => {
            if !identical(ctx, $left, $right, &a.fields[index], &b.fields[index])? {
                differences.push(format!("/{}", stringify!($name)));
            }
            index += 1;
        };
    }
    project!(left, compare);
    debug_assert_eq!(index, a.fields.len());
    Ok(differences)
}

fn identical<T: Serialize>(ctx: &Ctx, a: &T, b: &T, x: &Field, y: &Field) -> Result<bool> {
    if x.name != y.name || x.bytes != y.bytes || x.hash != y.hash {
        return Ok(false);
    }
    // Hash equality is not the verdict: compare canonical bytes even in the
    // collision case. Only this field's two buffers coexist. Their sizes are
    // known from streaming passes and covered by inspect_hit's reservation.
    Ok(exact_bytes(ctx, a, x.bytes)? == exact_bytes(ctx, b, y.bytes)?)
}

fn exact_bytes(ctx: &Ctx, value: &impl Serialize, length: u64) -> Result<Vec<u8>> {
    let length = usize::try_from(length).map_err(|_| QError::Internal {
        location: "cache/verify/buffer".into(),
        message: "bounded field size overflow".into(),
    })?;
    let mut writer = ExactWriter {
        ctx,
        bytes: Vec::with_capacity(length),
        length,
    };
    let encoded = serde_json::to_writer(&mut writer, value);
    ctx.check_cancelled()?;
    encoded.map_err(|e| QError::Internal {
        location: "cache/verify/buffer".into(),
        message: e.to_string(),
    })?;
    Ok(writer.bytes)
}

struct ExactWriter<'a> {
    ctx: &'a Ctx,
    bytes: Vec<u8>,
    length: usize,
}
impl Write for ExactWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.ctx.cancel_token().is_cancelled() {
            return Err(io::Error::other("audit cancelled"));
        }
        if bytes.len() > self.length.saturating_sub(self.bytes.len()) {
            return Err(io::Error::other(
                "field exceeded its measured serialization size",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn field(ctx: &Ctx, value: &impl Serialize, bytes: &mut u64) -> Result<blake3::Hash> {
    let mut writer = HashWriter {
        ctx,
        hash: blake3::Hasher::new(),
        bytes,
        oversized: false,
    };
    let encoded = serde_json::to_writer(&mut writer, value);
    ctx.check_cancelled()?;
    if writer.oversized {
        return Err(QError::InvalidInput {
            field: "cache.verification.result".into(),
            message: "audit projection exceeds its 64 MiB serialized-size guard".into(),
        });
    }
    encoded.map_err(|error| QError::Internal {
        location: "cache/verify/serialize".into(),
        message: error.to_string(),
    })?;
    Ok(writer.hash.finalize())
}

struct HashWriter<'a> {
    ctx: &'a Ctx,
    hash: blake3::Hasher,
    bytes: &'a mut u64,
    oversized: bool,
}

impl Write for HashWriter<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if self.ctx.cancel_token().is_cancelled() {
            return Err(io::Error::other("audit cancelled"));
        }
        *self.bytes = self.bytes.saturating_add(buffer.len() as u64);
        if *self.bytes > MAX_BYTES {
            self.oversized = true;
            return Err(io::Error::other("audit projection is too large"));
        }
        self.hash.update(buffer);
        Ok(buffer.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result() -> CalcResult {
        CalcResult::failed(
            crate::run_info(&Ctx::new(), "fixture", 0.0),
            "H2".into(),
            QError::InvalidInput {
                field: "test".into(),
                message: "fixture".into(),
            },
        )
    }

    #[test]
    fn exact_comparison_detects_a_simulated_hash_collision() {
        let ctx = Ctx::new();
        let mut a = result();
        a.energy.total = 1.0;
        let mut b = a.clone();
        b.energy.total = 2.0;
        let x = of(&ctx, &a).unwrap();
        let mut y = of(&ctx, &b).unwrap();
        for (left, right) in x.fields.iter().zip(&mut y.fields) {
            assert_eq!(left.bytes, right.bytes);
            right.hash = left.hash;
        }
        assert_eq!(differences(&ctx, &a, &b, &x, &y).unwrap(), ["/energy"]);
    }

    #[test]
    fn signed_zero_and_nested_data_are_not_rounded_away() {
        let ctx = Ctx::new();
        let mut a = result();
        a.energy.total = 0.0;
        let mut b = a.clone();
        b.energy.total = -0.0;
        let x = of(&ctx, &a).unwrap();
        let y = of(&ctx, &b).unwrap();
        assert_ne!(x.digest, y.digest);
        assert_eq!(differences(&ctx, &a, &b, &x, &y).unwrap(), ["/energy"]);
    }

    #[test]
    fn only_invocation_metadata_is_excluded_and_null_placeholders_round_trip() {
        let ctx = Ctx::new();
        let a = result();
        let mut b = CalcResult::from_json(&a.to_json().unwrap()).unwrap();
        b.run.wall_seconds = 123.0;
        b.run.cached = true;
        b.run.intent = Some("different caller".into());
        b.cache_audit = Some(super::super::unreused(super::super::Verification::default()));
        let x = of(&ctx, &a).unwrap();
        let y = of(&ctx, &b).unwrap();
        assert_eq!(x.digest, y.digest);
        assert!(differences(&ctx, &a, &b, &x, &y).unwrap().is_empty());
        b.run.memory_limit_bytes -= 1;
        let y = of(&ctx, &b).unwrap();
        assert_eq!(differences(&ctx, &a, &b, &x, &y).unwrap(), ["/run"]);
    }

    #[test]
    fn serialization_size_and_cancellation_guards_fail_closed() {
        let ctx = Ctx::new();
        let mut bytes = MAX_BYTES;
        assert!(matches!(
            field(&ctx, &1, &mut bytes),
            Err(QError::InvalidInput { .. })
        ));
        ctx.cancel_token().cancel();
        assert_eq!(of(&ctx, &result()).err().unwrap().code(), "CANCELLED");
    }
}
