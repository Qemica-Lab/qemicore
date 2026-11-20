//! What every reader in this crate shares: admission, located errors, strict
//! numbers.
//!
//! # Conventions
//!
//! A reader takes text somebody else wrote, so three rules hold in all of
//! them. Every refusal names a line, counted from one, in the `field` of an
//! [`QError::InvalidInput`] (`qasm3:line 12`) or at the front of the `what` of
//! an [`QError::Unsupported`]: the first is text that is wrong in its own
//! format, the second is text that is right there and outside what this crate
//! reads. A number is a finite decimal and nothing else: `parse::<f64>` on its
//! own accepts `nan`, `inf` and `infinity`, and a non-finite integral or
//! coordinate is a wrong answer that passes every comparison on its way out.
//! And a reader is admitted before it starts — against [`MAX_SOURCE_BYTES`],
//! against the memory budget of its context for what it will build, and
//! against cancellation — because the size of an input is the caller's to
//! choose and not this crate's.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

/// Largest source text any reader in this crate accepts, in bytes.
///
/// A circuit of a hundred million gates or an integral file of a few million
/// lines fits; what does not is a file handed to the wrong reader, which is
/// refused by size before it is refused line by line.
pub const MAX_SOURCE_BYTES: usize = 64 * 1024 * 1024;

/// How often, in lines or statements, a reader polls for cancellation.
pub(crate) const CANCEL_STRIDE: usize = 1024;

/// A malformed line of `format`.
pub(crate) fn invalid(format: &str, line: usize, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("{format}:line {line}"),
        message: message.into(),
    }
}

/// A malformed input with no single line to blame (a missing section).
pub(crate) fn invalid_whole(format: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format.to_owned(),
        message: message.into(),
    }
}

/// A well-formed construct this crate does not read, named.
pub(crate) fn unsupported(format: &str, line: usize, what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: format!("{format}:line {line}: {what}"),
        hint: if hint.is_empty() {
            None
        } else {
            Some(hint.to_owned())
        },
    }
}

/// Attach a line to an error raised below a reader (an unknown element from
/// `qemicore_mol`, an operand refused by the circuit), leaving located errors
/// alone.
pub(crate) fn at_line(format: &str, line: usize, error: QError) -> QError {
    match error {
        QError::InvalidInput { field, message } if !field.contains(":line ") => {
            QError::InvalidInput {
                field: format!("{format}:line {line}"),
                message: format!("{field}: {message}"),
            }
        }
        other => other,
    }
}

/// Admit a reader: not cancelled, source under the ceiling, and
/// `bytes_per_source_byte` times the source within the memory budget.
///
/// The product is what the reader may build from well-formed text of its
/// format: each reader's factor is the size of the structure a statement
/// becomes over the length of the shortest such statement. Text that is not
/// of the format (a megabyte of empty lines) can cost a reader a small
/// constant factor more in line bookkeeping before it is refused; what
/// bounds that case is [`MAX_SOURCE_BYTES`], not this estimate. The product
/// is checked and not held, because the result is returned to the caller.
pub(crate) fn admit(ctx: &Ctx, format: &str, text: &str, bytes_per_source_byte: u64) -> Result<()> {
    ctx.check_cancelled()?;
    if text.len() > MAX_SOURCE_BYTES {
        return Err(QError::Unsupported {
            what: format!("{format}: a source of {} bytes", text.len()),
            hint: Some(format!("readers stop at {MAX_SOURCE_BYTES} bytes")),
        });
    }
    let bytes = u64::try_from(text.len())
        .ok()
        .and_then(|n| n.checked_mul(bytes_per_source_byte))
        .unwrap_or(u64::MAX);
    ctx.memory().check(bytes)
}

/// Whether `token` is a plain decimal number: optional sign, digits with an
/// optional point, optional exponent. `fortran` also admits the `D` exponent
/// letter Fortran prints for double precision.
fn is_decimal(token: &str, fortran: bool) -> bool {
    let bytes = token.as_bytes();
    let mut i = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let whole = digits(i);
    i += whole;
    let mut fraction = 0;
    if bytes.get(i) == Some(&b'.') {
        fraction = digits(i + 1);
        i += 1 + fraction;
    }
    if whole + fraction == 0 {
        return false;
    }
    if let Some(letter) = bytes.get(i)
        && (matches!(letter, b'e' | b'E') || (fortran && matches!(letter, b'd' | b'D')))
    {
        i += 1;
        i += usize::from(matches!(bytes.get(i), Some(b'+' | b'-')));
        let exponent = digits(i);
        if exponent == 0 {
            return false;
        }
        i += exponent;
    }
    i == bytes.len()
}

/// A finite decimal number, or `None`.
///
/// Stricter than `str::parse::<f64>`, which also reads `nan`, `inf` and
/// `infinity`; a literal that overflows to infinity is refused with them.
pub(crate) fn decimal(token: &str) -> Option<f64> {
    if !is_decimal(token, false) {
        return None;
    }
    token.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// A finite decimal number as Fortran prints it, `D` exponent included.
pub(crate) fn fortran_decimal(token: &str) -> Option<f64> {
    if !is_decimal(token, true) {
        return None;
    }
    token
        .replace(['d', 'D'], "e")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// A float in the shortest decimal form that reads back to the same bits.
///
/// Rust's `{:?}` for `f64` is the shortest string that round-trips, always
/// with a point or an exponent (`1.0`, `1e-7`), and its parser is correctly
/// rounded, so `decimal(&shortest(x)) == Some(x)` bit for bit for every finite
/// `x` including `-0.0`. The round-trip tests of each format hold that.
pub(crate) fn shortest(value: f64) -> String {
    format!("{value:?}")
}

/// At most `limit` characters of `text`, for quoting input in a message
/// without reproducing a megabyte of it.
pub(crate) fn excerpt(text: &str, limit: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= limit {
        trimmed.to_owned()
    } else {
        let head: String = trimmed.chars().take(limit).collect();
        format!("{head}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_are_finite_decimals_and_nothing_else() {
        for good in ["0", "-1", "+2.5", "1.", ".5", "1e5", "1E-5", "-1.25e+3"] {
            assert!(decimal(good).is_some(), "{good}");
        }
        for bad in [
            "", "-", ".", "nan", "inf", "-inf", "infinity", "1e", "1e+", "0x10", "1_0", "1d5",
            "1.2.3", " 1", "1e999", "--1",
        ] {
            assert!(decimal(bad).is_none(), "{bad}");
        }
        assert_eq!(fortran_decimal("-0.5D+01"), Some(-5.0));
        assert_eq!(fortran_decimal("1d0"), Some(1.0));
        assert!(fortran_decimal("1dd0").is_none());
    }

    #[test]
    fn the_shortest_form_reads_back_to_the_same_bits() {
        // Values chosen for what breaks a formatter: the two zeros, the
        // subnormal and overflow edges, and numbers with no short decimal.
        let mut samples = vec![
            0.0,
            -0.0,
            1.0,
            0.1,
            1.0 / 3.0,
            std::f64::consts::PI,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            f64::MIN,
            1e16,
            1e-7,
            123_456_789.123_456_79,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..2000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let value = f64::from_bits(state);
            if value.is_finite() {
                samples.push(value);
            }
        }
        for value in samples {
            let text = shortest(value);
            let back = decimal(&text).unwrap_or_else(|| panic!("{text} did not read"));
            assert_eq!(back.to_bits(), value.to_bits(), "{text}");
        }
    }

    #[test]
    fn admission_refuses_by_budget_and_by_cancellation() {
        let ctx = Ctx::new().with_memory_limit(8);
        assert!(matches!(
            admit(&ctx, "x", "0123456789", 1),
            Err(QError::MemoryExceeded { .. })
        ));
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            admit(&ctx, "x", "", 1),
            Err(QError::Cancelled { .. })
        ));
    }

    #[test]
    fn located_errors_keep_their_line() {
        let inner = QError::InvalidInput {
            field: "mol.geom.element".into(),
            message: "unknown".into(),
        };
        let QError::InvalidInput { field, message } = at_line("orca", 7, inner) else {
            panic!("wrong variant");
        };
        assert_eq!(field, "orca:line 7");
        assert!(message.starts_with("mol.geom.element"));
        let located = invalid("orca", 3, "x");
        assert_eq!(at_line("orca", 9, located.clone()), located);
    }
}
