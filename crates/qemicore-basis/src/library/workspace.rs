//! Preparation storage, derived from the compiled-in tables rather than AO count.
use super::{QError, Result, VENDORED, canonical_name};
use qemicore_common::ctx::Ctx;

pub(super) fn bytes(ctx: &Ctx, name: &str, atoms: usize) -> Result<u64> {
    ctx.check_cancelled()?;
    if name.len() > 256 || atoms == 0 {
        return Err(invalid(
            "requires a basis name of at most 256 bytes and positive atom count",
        ));
    }
    let canonical = canonical_name(name)?;
    let entry = VENDORED
        .iter()
        .find(|v| v.display == canonical)
        .ok_or_else(|| invalid("canonical basis absent from embedded registry"))?;
    // Every file of the family, as though it were one table: `build` parses
    // only the files a molecule's elements need, and this quote is the
    // element-blind upper bound over all of them.
    let (mut text, mut lines) = (0_u64, 0_u64);
    for part in entry.parts {
        text = text
            .checked_add(number(part.text.len())?)
            .ok_or_else(overflow)?;
        for _ in part.text.lines() {
            ctx.check_cancelled()?;
            lines = lines.checked_add(1).ok_or_else(overflow)?;
        }
    }
    let quote = layout(text, lines, number(atoms)?)?;
    ctx.check_cancelled()?;
    Ok(quote)
}

/// The same element-blind quote for embedded tables outside the registry --
/// the def2 valence orbitals and their potential set -- priced as one table.
pub(crate) fn text_quote(ctx: &Ctx, texts: &[&str], atoms: usize) -> Result<u64> {
    ctx.check_cancelled()?;
    let (mut text, mut lines) = (0_u64, 0_u64);
    for part in texts {
        text = text.checked_add(number(part.len())?).ok_or_else(overflow)?;
        for _ in part.lines() {
            ctx.check_cancelled()?;
            lines = lines.checked_add(1).ok_or_else(overflow)?;
        }
    }
    layout(text, lines, number(atoms)?)
}

fn layout(text: u64, lines: u64, atoms: u64) -> Result<u64> {
    // Every parsed record is backed by a source line. 4096 bytes per line
    // covers growing element/shell/primitive vectors, stable-sort storage,
    // borrowed HashedBasis projections, JSON arrays/maps and their field keys.
    // A primitive line produces two numbers; even a shell/element line creates
    // fewer than sixteen JSON members/containers. Header strings and escaped
    // error/provenance text have a separate 16*source-bytes allowance.
    let parse = lines
        .checked_mul(4096)
        .and_then(|v| v.checked_add(text.checked_mul(16)?))
        .and_then(|v| v.checked_add(1 << 20))
        .ok_or_else(overflow)?;
    // Price an entire file's shells/primitives for EACH centre, even though
    // instantiate selects only one element. Shell capacity growth, normalized
    // coefficients, exponent clones and names fit this per-record allowance.
    // The same bound covers a collection of one-atom bases prepared sequentially.
    let per_atom = lines
        .checked_mul(512)
        .and_then(|v| v.checked_add(text.checked_mul(4)?))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    parse
        .checked_add(atoms.checked_mul(per_atom).ok_or_else(overflow)?)
        .filter(|&v| atoms > 0 && isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn number(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| overflow())
}
fn overflow() -> QError {
    invalid("embedded basis preparation size overflow")
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.preparation".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BasisSet;
    use qemicore_mol::io::xyz;
    use qemicore_tensor::workspace::Reservation;

    #[test]
    fn every_embedded_table_and_alias_has_an_input_derived_quote() {
        let ctx = Ctx::new();
        for entry in VENDORED {
            let text: usize = entry.parts.iter().map(|p| p.text.len()).sum();
            let lines: usize = entry.parts.iter().map(|p| p.text.lines().count()).sum();
            let expected = layout(number(text).unwrap(), number(lines).unwrap(), 2).unwrap();
            for name in entry.names.iter().copied().chain([entry.display]) {
                assert_eq!(bytes(&ctx, name, 2).unwrap(), expected);
            }
            assert!(expected > bytes(&ctx, entry.display, 1).unwrap());
        }
    }

    #[test]
    fn quoted_embedded_construction_keeps_normalized_shells_and_releases_owner() {
        let mol = xyz::parse("2\nwater fragment\nO 0 0 0\nH 0 0 1\n", 0, 2).unwrap();
        for name in ["STO-3G", "6-31G*", "cc-pVDZ", "cc-pVQZ"] {
            let expected = BasisSet::build(name, &mol).unwrap();
            let quote = BasisSet::build_workspace_bytes(&Ctx::new(), name, mol.len()).unwrap();
            let ctx = Ctx::new().with_memory_limit(quote);
            let held = Reservation::new(&ctx, quote).unwrap();
            let actual = BasisSet::build(name, &mol).unwrap();
            assert_eq!(actual.shells, expected.shells);
            assert_eq!(actual.name, expected.name);
            assert_eq!(ctx.memory().used(), quote);
            drop(held);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn unsupported_names_sizes_overflow_and_cancel_are_refused_before_parse() {
        let ctx = Ctx::new();
        assert!(bytes(&ctx, "STO-3G", 0).is_err());
        assert!(bytes(&ctx, "STO-3G", usize::MAX).is_err());
        assert!(bytes(&ctx, &" ".repeat(257), 1).is_err());
        assert!(bytes(&ctx, "not-embedded", 1).is_err());
        assert!(layout(u64::MAX, 1, 1).is_err());
        assert!(layout(1, u64::MAX, 1).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(bytes(&ctx, "STO-3G", 1).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}
