//! Bounded, cancellable typed-JSON binding, separate from canonical job identity.
use super::{Ctx, Result, invalid};
use std::io::{self, Write};

// Field order and JSON float spelling belong to this versioned report protocol.
// Stream nested reports too: a shallow metadata check cannot bound their size.
const MAX_BYTES: usize = 8 << 20;

pub(in crate::interaction) fn hash(
    ctx: &Ctx,
    value: &impl serde::Serialize,
    domain: &str,
) -> Result<String> {
    hash_with_limit(ctx, value, domain, MAX_BYTES)
}

pub(in crate::interaction) fn hash_with_limit(
    ctx: &Ctx,
    value: &impl serde::Serialize,
    domain: &str,
    limit: usize,
) -> Result<String> {
    ctx.check_cancelled()?;
    let mut writer = Digest {
        ctx,
        hash: blake3::Hasher::new(),
        remaining: limit,
    };
    writer.hash.update(b"qemicore-retained-report-json/1\0");
    writer.hash.update(domain.as_bytes());
    writer.hash.update(b"\0");
    let encoded = serde_json::to_writer(&mut writer, value);
    ctx.check_cancelled()?;
    encoded.map_err(|error| invalid(&format!("resource report digest: {error}")))?;
    Ok(writer.hash.finalize().to_hex().to_string())
}

struct Digest<'a> {
    ctx: &'a Ctx,
    hash: blake3::Hasher,
    remaining: usize,
}

impl Write for Digest<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.ctx.cancel_token().is_cancelled() {
            return Err(io::Error::other("resource report digest cancelled"));
        }
        self.remaining = self
            .remaining
            .checked_sub(bytes.len())
            .ok_or_else(|| io::Error::other("resource report exceeds serialized-size guard"))?;
        self.hash.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_limit_round_trip_and_domains_are_explicit() {
        let ctx = Ctx::new();
        let value = serde_json::json!({"nested": [1, -0.0, "record"]});
        let encoded = serde_json::to_vec(&value).unwrap();
        let expected = hash_with_limit(&ctx, &value, "one", encoded.len()).unwrap();
        let restored: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(expected, hash(&ctx, &restored, "one").unwrap());
        assert_ne!(expected, hash(&ctx, &value, "two").unwrap());
        assert!(hash_with_limit(&ctx, &value, "one", encoded.len() - 1).is_err());
    }

    #[test]
    fn nested_oversize_and_cancellation_are_refused() {
        let ctx = Ctx::new();
        let value = vec![vec!["payload"; 16]; 16];
        assert!(hash_with_limit(&ctx, &value, "one", 64).is_err());
        let mut writer = Digest {
            ctx: &ctx,
            hash: blake3::Hasher::new(),
            remaining: 64,
        };
        writer.write_all(b"started").unwrap();
        ctx.cancel_token().cancel();
        assert!(writer.write_all(b"cancelled").is_err());
        assert!(hash(&ctx, &value, "one").is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}
