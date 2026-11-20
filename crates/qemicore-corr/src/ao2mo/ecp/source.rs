//! Exact-symmetry bare AO source for subsequent finite-input comparisons.
use super::{
    Ctx, Derivative, IntegralEngine, LocalTerms, Matrix, MdEngine, Occupation, OneElectronOperator,
    PairedBasis, Result, Screening, invalid,
};

/// Exact supplied-array convention; not an exact physical integral oracle.
pub const CONVENTION: &str = "native-paired-bare-ao-source/1";

/// Immutable AO arrays with output storage retained until drop.
#[derive(Debug)]
pub struct Source {
    one: Matrix<f64>,
    two: Vec<f64>,
    ion: f64,
    occupation: Occupation,
    _storage: Ctx,
}
impl Source {
    /// Bare AO kinetic plus the supplied actual complete ECP attraction, in Ha.
    pub fn one_body(&self) -> &Matrix<f64> {
        &self.one
    }
    /// Unscreened real chemists' Coulomb ERIs, flat `((p*n+q)*n+r)*n+s`.
    pub fn two_body(&self) -> &[f64] {
        &self.two
    }
    /// Separate effective-ion repulsion; not included in either array.
    pub fn ion_repulsion(&self) -> f64 {
        self.ion
    }
    /// Paired valence counts, excluding removed ECP electrons.
    pub fn occupation(&self) -> Occupation {
        self.occupation
    }
}

/// Conservative retained-output plus native integral scratch quote, without SCF.
/// Uses the complete full-frame assembler's allowance; no frame is allocated.
/// Caller-owned pair/model storage is additional.
///
/// # Errors
/// Refuses unsupported pair dimensions, cancellation or native quote failures.
pub fn workspace_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    super::workspace_bytes(ctx, pair)
}

/// Assemble bare source arrays without SCF, orbital transforms or factorization.
/// Require exact real symmetry; no tolerance repair, averaging or screening.
/// Values remain ordinary native binary64 integrals, not outward enclosures of
/// physical integrals. Supplied model provenance remains the caller's duty.
///
/// # Errors
/// Refuses inconsistent pair/model metadata, asymmetric/nonfinite attraction or
/// source arrays, unsupported shapes, memory or cancellation; no partial source.
#[allow(clippy::float_cmp)] // Exact real symmetry is required, not a tolerance test.
pub fn assemble(ctx: &Ctx, pair: &PairedBasis, model: &LocalTerms) -> Result<Source> {
    let [output, scratch] = super::regions(ctx, pair)?;
    super::validate_model(pair, model)?;
    for p in 0..model.attraction.rows() {
        for q in 0..p {
            if model.attraction.get(p, q) != model.attraction.get(q, p) {
                return Err(invalid(
                    "AO source requires exactly symmetric supplied attraction",
                ));
            }
        }
    }
    ctx.memory().check(output + scratch)?;
    let storage = ctx.reserve_memory(output)?;
    let work = ctx.reserve_memory(scratch)?;
    let stage = ctx.stage("ao2mo/ecp/source");
    ctx.check_cancelled()?;
    let mut one = MdEngine.one_electron(
        &work,
        pair.molecule(),
        pair.basis(),
        OneElectronOperator::Kinetic,
        Derivative::Value,
    )?;
    for p in 0..one.rows() {
        for q in 0..one.cols() {
            one.set(p, q, one.get(p, q) + model.attraction.get(p, q));
        }
    }
    let two = MdEngine.eri_dense(
        &work,
        pair.basis(),
        Screening { threshold: 0. },
        Derivative::Value,
    )?;
    validate(&work, &one, &two)?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Source {
        one,
        two,
        ion: model.nuclear_repulsion,
        occupation: model.occupation,
        _storage: storage,
    })
}

#[allow(clippy::float_cmp)] // Signed zeros denote the same exact real value.
fn validate(ctx: &Ctx, one: &Matrix<f64>, two: &[f64]) -> Result<()> {
    let n = one.rows();
    let at = |p, q, r, s| two[((p * n + q) * n + r) * n + s];
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            if !one.get(p, q).is_finite() || one.get(p, q) != one.get(q, p) {
                return Err(invalid(
                    "AO source requires finite exactly symmetric one-body integrals",
                ));
            }
            for r in 0..n {
                for s in 0..n {
                    let v = at(p, q, r, s);
                    if !v.is_finite()
                        || v != at(q, p, r, s)
                        || v != at(p, q, s, r)
                        || v != at(r, s, p, q)
                    {
                        return Err(invalid(
                            "AO source requires finite exactly eightfold-symmetric ERIs",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
