//! Strict CIF numeric values, with standard uncertainty in the source units.
use super::{at, syntax::Token};
use qemicore_common::Result;

pub(super) fn number(t: Token<'_>) -> Result<(f64, Option<f64>)> {
    let bad = || {
        at(
            t.line,
            "expected an unquoted finite CIF number, optionally followed by (uncertainty digits)",
        )
    };
    if !t.bare {
        return Err(bad());
    }
    let (value, su) = if let Some((v, s)) = t.text.split_once('(') {
        let s = s.strip_suffix(')').ok_or_else(bad)?;
        if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
            return Err(bad());
        }
        (v, Some(s))
    } else {
        (t.text, None)
    };
    let (mantissa, exponent) = if let Some((m, e)) = value.split_once(['e', 'E']) {
        if !digits(e, true) {
            return Err(bad());
        }
        (m, e.parse::<i32>().map_err(|_| bad())?)
    } else {
        (value, 0)
    };
    let unsigned = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
    let decimals = if let Some((left, right)) = unsigned.split_once('.') {
        if left.is_empty() && right.is_empty()
            || !left
                .bytes()
                .chain(right.bytes())
                .all(|b| b.is_ascii_digit())
        {
            return Err(bad());
        }
        i32::try_from(right.len()).map_err(|_| bad())?
    } else {
        if !digits(unsigned, false) {
            return Err(bad());
        }
        0
    };
    let value = value.parse::<f64>().map_err(|_| bad())?;
    if !value.is_finite() || (value == 0. && unsigned.bytes().any(|b| matches!(b, b'1'..=b'9'))) {
        return Err(bad());
    }
    let uncertainty = su
        .map(|s| {
            let scale = exponent.checked_sub(decimals).ok_or_else(bad)?;
            // Parse the scaled decimal directly: intermediate 10^scale can
            // overflow/underflow even when the final uncertainty is representable.
            let result = format!("{s}e{scale}").parse::<f64>().map_err(|_| bad())?;
            if !result.is_finite() || (s.bytes().any(|b| b != b'0') && result == 0.) {
                return Err(bad());
            }
            Ok(result)
        })
        .transpose()?;
    Ok((value, uncertainty))
}
fn digits(s: &str, signed: bool) -> bool {
    let s = if signed {
        s.strip_prefix(['+', '-']).unwrap_or(s)
    } else {
        s
    };
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}
