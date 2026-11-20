//! The session token a coordinator and its workers share.
//!
//! # What it is for, and what it is not
//!
//! The token is a guard against **accidental cross-talk**: a worker left
//! running from yesterday's session, a second coordinator pointed at the
//! wrong port, two users' sessions on one shared node. A worker answers only a
//! coordinator that presents its token, so none of those mixes partial Fock
//! matrices from two calculations.
//!
//! It is **not authentication**. It travels in clear text over plain TCP,
//! anyone who can read the traffic or the worker's environment has it, and
//! nothing is encrypted or signed. A worker is bound to `127.0.0.1` by default
//! for that reason; one listening on a routable address must sit on a network
//! the operator already trusts (a cluster's private interconnect, an SSH
//! tunnel).
//!
//! It is drawn from the operating system's random source rather than from the
//! job's seed: a token derived from a seed every replay shares would make two
//! replays of one job each other's legitimate peers, which is exactly the
//! cross-talk the token exists to stop.

use std::io::Read;

use qemicore_common::{QError, Result};

/// Bytes in a token.
pub const TOKEN_BYTES: usize = 32;

/// A 256-bit session token. `Debug` prints a redacted form so the token does
/// not land in logs by accident.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionToken([u8; TOKEN_BYTES]);

impl std::fmt::Debug for SessionToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SessionToken({:02x}{:02x}…)", self.0[0], self.0[1])
    }
}

impl SessionToken {
    /// A fresh token: 32 bytes read from `/dev/urandom`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] on a platform without `/dev/urandom` (the
    /// workspace forbids `unsafe` and admits no random-number crate, so there
    /// is no other source); [`QError::Io`] if the read fails.
    pub fn generate() -> Result<Self> {
        let path = "/dev/urandom";
        let mut file = std::fs::File::open(path).map_err(|e| QError::Unsupported {
            what: format!("a session token from {path} ({e})"),
            hint: Some(
                "generate 64 hexadecimal digits elsewhere and pass them with \
                 SessionToken::from_hex"
                    .into(),
            ),
        })?;
        let mut bytes = [0u8; TOKEN_BYTES];
        file.read_exact(&mut bytes).map_err(|e| QError::Io {
            path: path.into(),
            message: e.to_string(),
        })?;
        Ok(Self(bytes))
    }

    /// A token from its 64 hexadecimal digits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for anything but 64 hexadecimal digits.
    pub fn from_hex(text: &str) -> Result<Self> {
        let invalid = || QError::InvalidInput {
            field: "dist.token".into(),
            message: format!(
                "a session token is {} hexadecimal digits; got {} characters",
                2 * TOKEN_BYTES,
                text.trim().len()
            ),
        };
        let text = text.trim();
        if text.len() != 2 * TOKEN_BYTES || !text.is_ascii() {
            return Err(invalid());
        }
        let mut bytes = [0u8; TOKEN_BYTES];
        for (k, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[2 * k..2 * k + 2], 16).map_err(|_| invalid())?;
        }
        Ok(Self(bytes))
    }

    /// The 64 lowercase hexadecimal digits.
    #[must_use]
    pub fn to_hex(&self) -> String {
        use std::fmt::Write;
        self.0.iter().fold(String::new(), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
    }

    /// Whether `text` is this token's hexadecimal form. Every byte is compared
    /// whatever the first difference, which costs nothing and keeps the
    /// comparison's time independent of where a wrong token differs.
    #[must_use]
    pub fn matches(&self, text: &str) -> bool {
        let Ok(other) = Self::from_hex(text) else {
            return false;
        };
        self.0
            .iter()
            .zip(other.0.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_round_trips_through_hex_and_two_tokens_differ() {
        let a = SessionToken::generate().expect("token");
        let b = SessionToken::generate().expect("token");
        assert_ne!(a, b);
        assert_eq!(SessionToken::from_hex(&a.to_hex()).expect("hex"), a);
        assert!(a.matches(&a.to_hex()));
        assert!(!a.matches(&b.to_hex()));
        assert!(!a.matches("not hex"));
        assert!(!format!("{a:?}").contains(&a.to_hex()));
    }

    #[test]
    fn malformed_hex_is_refused() {
        assert!(SessionToken::from_hex("abc").is_err());
        assert!(SessionToken::from_hex(&"zz".repeat(TOKEN_BYTES)).is_err());
        assert!(SessionToken::from_hex(&"é".repeat(TOKEN_BYTES)).is_err());
    }
}
