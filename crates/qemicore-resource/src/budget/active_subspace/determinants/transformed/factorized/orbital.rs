//! Enclosed exact integer-turn orbital preparation, not a DF operator certificate.
//!
//! Controls define exact angles 2*pi*nu/2^bits in adjacent planes (0,1),
//! (1,2), ... applied to e0. The exact vector is unit length; its rounded
//! interval endpoints are neither normalized nor treated as a point vector.
//! Each orbital is prepared independently: no mutual orthogonality is assumed.
//! Ordinary `encoding::givens` controls may be supplied, but its point angles,
//! point reconstruction and ideal-orbital error estimate are not evidence here.

use super::{Ctx, I, Result, invalid};

mod series;

/// Exact signed dyadic-turn, adjacent-plane enclosure convention.
pub const METHOD: &str = "integer-turn-orbital-enclosure/1";

/// Immutable component/projector endpoints bound to their integer controls.
/// The complete conservative workspace charge is retained until this is dropped.
#[derive(Debug)]
pub struct Prepared {
    bits: u32,
    numerators: Vec<i128>,
    components: Vec<[f64; 2]>,
    projector: Vec<[f64; 2]>,
    _storage: Ctx,
}

impl Prepared {
    /// Spatial dimension, 1..8.
    pub fn orbitals(&self) -> usize {
        self.components.len()
    }
    /// Angle register width, 3..64.
    pub fn bits(&self) -> u32 {
        self.bits
    }
    /// Exact signed numerators in adjacent-plane order.
    pub fn numerators(&self) -> &[i128] {
        &self.numerators
    }
    /// Inclusive lower/upper component endpoints in orbital order.
    pub fn components(&self) -> &[[f64; 2]] {
        &self.components
    }
    /// Inclusive lower/upper endpoints of vv^T, row-major, exactly symmetric.
    pub fn projector(&self) -> &[[f64; 2]] {
        &self.projector
    }
}

/// Peak accounted workspace, conservatively retained with the output.
/// Caller-owned controls are additional; this is not a process RSS bound.
/// # Errors
/// Refuses dimensions outside 1..8 before arithmetic or allocation.
pub fn workspace_bytes(n: usize) -> Result<u64> {
    if !(1..=8).contains(&n) {
        return Err(invalid("orbital enclosure requires 1..8 components"));
    }
    let n = n as u64;
    Ok(8192 + 32 * (n * n + n))
}

/// Enclose one exact unit orbital and its projector from signed integer turns.
/// The spatial dimension is `numerators.len()+1`; no input vector or point
/// trigonometric values are accepted. Both half-turn endpoints are valid.
/// # Errors
/// Refuses invalid dimension/width/numerators, non-default floating arithmetic,
/// exhausted memory or cancellation, without partial evidence or leaked quota.
pub fn run(ctx: &Ctx, numerators: &[i128], bits: u32) -> Result<Prepared> {
    stage(ctx, "orbital_enclosure_validate")?;
    if numerators.len() >= 8 {
        return Err(invalid("orbital enclosure permits at most seven rotations"));
    }
    crate::encoding::givens::validate_bits(bits)?;
    let half = 1_i128 << (bits - 1);
    if numerators.iter().any(|&v| v < -half || v > half) {
        return Err(invalid("orbital numerator outside signed half-turn range"));
    }
    super::super::super::super::enclosure::check_environment()?;
    let n = numerators.len() + 1;
    let work = ctx.reserve_memory(workspace_bytes(n)?)?;
    stage(&work, "orbital_enclosure_pi")?;
    let pi = series::pi(&work)?;
    let mut vector = vec![I::ZERO; n];
    vector[0] = I::point(1.);
    stage(&work, "orbital_enclosure_rotations")?;
    for (i, &numerator) in numerators.iter().enumerate() {
        work.check_cancelled()?;
        let (sin, cos) = series::sin_cos(&work, numerator, bits, pi)?;
        vector[i + 1] = unit_product(vector[i], sin)?;
        vector[i] = unit_product(vector[i], cos)?;
    }
    stage(&work, "orbital_enclosure_projector")?;
    let mut projector = vec![[0.; 2]; n * n];
    for p in 0..n {
        work.check_cancelled()?;
        for q in p..n {
            let v = if p == q && !exact_unit(vector[p]) {
                vector[p].squared()?.nonnegative()
            } else {
                unit_product(vector[p], vector[q])?
            };
            let endpoints = [v.lo.max(-1.), v.hi.min(1.)];
            projector[p * n + q] = endpoints;
            projector[q * n + p] = endpoints;
        }
    }
    let components = vector.iter().map(|v| [v.lo, v.hi]).collect();
    let numerators = numerators.to_vec();
    stage(&work, "orbital_enclosure_publish")?;
    Ok(Prepared {
        bits,
        numerators,
        components,
        projector,
        _storage: work,
    })
}

// Multiplication by exact cardinal values is exact. Intersect with [-1,1]
// using the mathematical unit-vector invariant, not post-hoc normalization.
fn unit_product(a: I, b: I) -> Result<I> {
    let v = if exact_unit(b) {
        if b.lo.is_sign_positive() {
            a
        } else {
            negate(a)
        }
    } else if exact_unit(a) {
        if a.lo.is_sign_positive() {
            b
        } else {
            negate(b)
        }
    } else {
        a.times(b)?
    };
    Ok(I {
        lo: v.lo.max(-1.),
        hi: v.hi.min(1.),
    })
}

fn exact_unit(v: I) -> bool {
    v.lo.to_bits() == v.hi.to_bits() && v.lo.abs().to_bits() == 1_f64.to_bits()
}

fn negate(v: I) -> I {
    I {
        lo: -v.hi,
        hi: -v.lo,
    }
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
