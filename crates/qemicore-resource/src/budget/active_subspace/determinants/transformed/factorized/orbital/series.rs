//! Original interval series; no libm trigonometry or tabulated pi is trusted.
use super::{Ctx, I, Result, negate};

// The Machin enclosure itself lives beside the interval type, where the
// Gaussian-source enclosure shares it; the arithmetic is unchanged.
pub(super) fn pi(ctx: &Ctx) -> Result<I> {
    crate::budget::active_subspace::enclosure::pi(ctx)
}

pub(super) fn sin_cos(ctx: &Ctx, numerator: i128, bits: u32, pi: I) -> Result<(I, I)> {
    // Called only after width and signed-domain validation. All reduction is
    // integer arithmetic, including 64-bit registers and negative half turns.
    let absolute = numerator.unsigned_abs();
    let quarter = 1_u128 << (bits - 2);
    let quadrant = absolute / quarter;
    let remainder = absolute % quarter;
    let reflected = remainder > quarter / 2;
    let reduced = if reflected {
        quarter - remainder
    } else {
        remainder
    };
    let (mut sin, mut cos) = if reduced == 0 {
        (I::ZERO, I::point(1.))
    } else {
        let x = integer(reduced)?.over(integer(2 * quarter)?)?.times(pi)?;
        taylor(ctx, x)?
    };
    if reflected {
        std::mem::swap(&mut sin, &mut cos);
    }
    (sin, cos) = match quadrant {
        0 => (sin, cos),
        1 => (cos, negate(sin)),
        // Only the exact positive half turn reaches quadrant 2.
        _ => (negate(sin), negate(cos)),
    };
    if numerator < 0 {
        sin = negate(sin);
    }
    Ok((sin, cos))
}

// Here 0<=x<=pi/4: both alternating series decrease in magnitude.
// Evaluate 20 terms and enclose the tail by the next term's upper endpoint.
fn taylor(ctx: &Ctx, x: I) -> Result<(I, I)> {
    let square = x.squared()?;
    let (mut st, mut ct) = (x, I::point(1.));
    let (mut sin, mut cos) = (st, ct);
    for k in 1..=20_u32 {
        ctx.check_cancelled()?;
        st = st
            .times(square)?
            .over(I::point(f64::from((2 * k) * (2 * k + 1))))?;
        ct = ct
            .times(square)?
            .over(I::point(f64::from((2 * k - 1) * (2 * k))))?;
        if k == 20 {
            sin = pad(sin, st.hi)?;
            cos = pad(cos, ct.hi)?;
        } else if k % 2 == 0 {
            sin = sin.plus(st)?;
            cos = cos.plus(ct)?;
        } else {
            sin = sin.minus(st)?;
            cos = cos.minus(ct)?;
        }
    }
    // Exact sine/cosine on the reduced domain are nonnegative and <=1.
    Ok((
        I {
            lo: sin.lo.max(0.),
            hi: sin.hi.min(1.),
        },
        I {
            lo: cos.lo.max(0.),
            hi: cos.hi.min(1.),
        },
    ))
}

fn pad(value: I, remainder: f64) -> Result<I> {
    value.plus(I {
        lo: -remainder,
        hi: remainder,
    })
}

// Validated arguments are <=2^63; each 32-bit digit is exactly representable.
fn integer(value: u128) -> Result<I> {
    let high = u32::try_from(value >> 32).expect("validated dyadic-turn integer");
    let low = u32::try_from(value & 0xffff_ffff).expect("32-bit digit");
    I::point(f64::from(high))
        .times(I::point(4_294_967_296.))?
        .plus(I::point(f64::from(low)))
}
