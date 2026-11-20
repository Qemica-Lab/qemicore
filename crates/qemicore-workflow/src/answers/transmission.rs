//! The saddle's imaginary-wavenumber error terms as sources for
//! [`qemicore_opt::answers::transmission`].
//!
//! `k = κ σ (k_BT/h) (c°)^(1−m) exp(−ΔG‡/k_BT)`, and `κ` depends on the
//! imaginary wavenumber `ν‡` (Wigner through `(hν‡/k_BT)²`, Eckart through
//! the barrier's curvature) and, for Eckart, on the forward and reverse
//! barriers. The library carries both into the rate's interval by
//! re-evaluating the correction at each end of every source, as a source on
//! `ΔG‡ − k_BT ln κ`; the barrier sources are the records' own. This module
//! reads the job's `imaginary_wavenumber_terms` into sources in cm⁻¹ under
//! their identities, and refuses a term that is not finite or reaches a real
//! wavenumber, naming the field.
//!
//! A frequency job reports no error term on any wavenumber, so a record filled
//! from one carries none: a Wigner rate then states that `κ` is held fixed
//! rather than inventing a width.

use qemicore_common::schema::job::AnswerTermSpec;
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::Source;

use super::{invalid, kind_tag};

/// The default identity of a wavenumber term.
const DEFAULT_ID: &str = "imaginary_wavenumber";

/// One source in cm⁻¹ per term on the saddle `owner`'s imaginary wavenumber
/// `centre`: `+plus` above, `−minus` below.
///
/// # Errors
/// [`QError::InvalidInput`] naming the saddle for a term that reaches a real
/// wavenumber or is not finite, or an empty `id`.
pub(crate) fn sources(owner: &str, centre: f64, terms: &[AnswerTermSpec]) -> Result<Vec<Source>> {
    let field = format!("answer.species.{owner}.imaginary_wavenumber_terms");
    let mut sources = Vec::with_capacity(terms.len());
    for (index, entry) in terms.iter().enumerate() {
        let term = &entry.term;
        if !(term.plus.is_finite() && term.minus.is_finite()) || centre + term.plus >= 0.0 {
            return Err(invalid(
                &field,
                format!(
                    "a term of (-{}, +{}) cm^-1 on an imaginary wavenumber of {centre} cm^-1 is \
                     not finite or reaches a real wavenumber, where there is no saddle and no \
                     transmission coefficient",
                    term.minus, term.plus
                ),
            ));
        }
        let id = match entry.id.as_deref() {
            Some(id) if !id.trim().is_empty() => id.to_owned(),
            Some(_) => {
                return Err(QError::InvalidInput {
                    field,
                    message: "an error term's `id` is empty; drop it for the default identity"
                        .into(),
                });
            }
            None if index == 0 => format!("{owner}/{DEFAULT_ID}:{}", kind_tag(term.kind)),
            None => format!("{owner}/{DEFAULT_ID}:{}#{}", kind_tag(term.kind), index + 1),
        };
        sources.push(Source::from_term(id, term));
    }
    Ok(sources)
}
