//! Two-electron integrals over the correlation factor of explicitly correlated
//! (F12) methods. **Research track**, not a deliverable.
//!
//! An F12 method multiplies electron pairs by a correlation factor `f(r₁₂)`
//! that has the shape of the exact wavefunction's cusp. The factor used here
//! is the Slater-type geminal of Ten-no,
//!
//! ```text
//! f(r₁₂) = −e^{−γ r₁₂}/γ,
//! ```
//!
//! whose slope at `r₁₂ = 0` is one, represented as a linear combination of
//! Gaussian geminals,
//!
//! ```text
//! g(r₁₂) = Σᵢ cᵢ e^{−ωᵢ r₁₂²} ≈ f(r₁₂),
//! ```
//!
//! because a Gaussian geminal between Gaussian charge distributions
//! integrates in closed form and the McMurchie–Davidson contraction of
//! [`crate::MdEngine`] needs only a different seed for it (derivation in the
//! native kernel, `backend/native/mcmurchie_davidson/geminal.rs`).
//!
//! # The operators
//!
//! MP2-F12 in the approximations that keep only two-electron integrals (the
//! "C" family) needs four operators beside `1/r₁₂`, each available here
//! through [`Operator`]:
//!
//! | operator | integral | used for |
//! |---|---|---|
//! | `g` | `(μν\|g\|λσ)` | the geminal projected by the RI |
//! | `g/r₁₂` | `(μν\|g r₁₂⁻¹\|λσ)` | the `V` intermediate |
//! | `g²` | `(μν\|g²\|λσ)` | the `X` intermediate and `B`'s Fock terms |
//! | `(∇₁g)²` | `(μν\|(∇₁g)·(∇₁g)\|λσ)` | the double commutator `½[[T₁+T₂, g], g]` in `B` |
//!
//! `g²` and `(∇₁g)²` are themselves Gaussian-geminal expansions,
//! `Σᵢⱼ cᵢcⱼ e^{−(ωᵢ+ωⱼ)r²}` and `Σᵢⱼ 4cᵢcⱼωᵢωⱼ r² e^{−(ωᵢ+ωⱼ)r²}`; the
//! second is why the kernel carries an `r² e^{−λr²}` seed.
//!
//! # The fit
//!
//! [`Geminal::slater`] uses the six-term least-squares fit of `e^{−r}` that
//! is in use as "STG-6G", rescaled to `γ` (`ωᵢ = γ² aᵢ`, `cᵢ = −bᵢ/γ`). The
//! twelve numbers were read from Psi4's `FittedSlaterCorrelationFactor`
//! (`psi4/src/psi4/libmints/integralparameters.cc`, commit
//! `aa0f3f839a19a84f8ddb1a5ad4937191984faa28`, read 2026-10-18), which does
//! not state where they come from; the brief that requested this module
//! attributes the six-term fit to Tew and Klopper, *J. Chem. Phys.* **123**,
//! 074101 (2005). That attribution was not checked against the paper. What is
//! checked is the fit itself: [`Geminal::slater_deviation`] measures it on a
//! radial grid, and the result is what the consumer budgets as the
//! geminal-fit error.
//!
//! # What is not here
//!
//! * The exact Slater-type geminal integrals (Ten-no's generalised Boys
//!   function): every integral is over the Gaussian fit.
//! * Screening: every shell quartet of [`run`] is evaluated. These are
//!   research-sized integrals over tiny systems.
//! * Three-index (density-fitted) geminal integrals, nuclear derivatives and
//!   the exchange-commutator integrals of approximation B.

use rayon::prelude::*;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};

use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;
use crate::backend::native::mcmurchie_davidson::geminal::{
    GeminalKind, GeminalSeed, geminal_block,
};
use crate::backend::native::{Interaction, check_angular_momentum, eri_block_with};

/// The six-term Gaussian fit of `e^{−r}`: `(bᵢ, aᵢ)` with
/// `e^{−r} ≈ Σᵢ bᵢ e^{−aᵢ r²}`.
///
/// Read from Psi4's `FittedSlaterCorrelationFactor` (module docs), where the
/// coefficients carry a minus sign because Psi4's factor is `−e^{−γr}`; the
/// sign is applied in [`Geminal::slater`] instead.
pub const STG_6G: [(f64, f64); 6] = [
    (0.3144, 0.2209),
    (0.3037, 1.004),
    (0.1681, 3.622),
    (0.09811, 12.16),
    (0.06024, 45.87),
    (0.03726, 254.4),
];

/// A correlation factor as a sum of Gaussian geminals `Σᵢ cᵢ e^{−ωᵢ r₁₂²}`.
#[derive(Debug, Clone, PartialEq)]
pub struct Geminal {
    /// `(cᵢ, ωᵢ)`, `ωᵢ` in inverse Bohr squared.
    terms: Vec<(f64, f64)>,
    /// The Slater exponent this fits, when it is a fit of one.
    gamma: Option<f64>,
}

impl Geminal {
    /// The STG-6G fit of `f(r₁₂) = −e^{−γ r₁₂}/γ`, `gamma` in inverse Bohr.
    ///
    /// # Errors
    /// Refuses a `gamma` that is not finite and positive.
    pub fn slater(gamma: f64) -> Result<Self> {
        if !(gamma.is_finite() && gamma > 0.0) {
            return Err(QError::InvalidInput {
                field: "method.f12.gamma".into(),
                message: format!(
                    "the Slater-geminal exponent must be finite and positive, in inverse Bohr; \
                     got {gamma}"
                ),
            });
        }
        let terms = STG_6G
            .iter()
            .map(|&(b, a)| (-b / gamma, a * gamma * gamma))
            .collect();
        Ok(Self {
            terms,
            gamma: Some(gamma),
        })
    }

    /// Any sum of Gaussian geminals `(cᵢ, ωᵢ)`.
    ///
    /// # Errors
    /// Refuses an empty list, a coefficient that is not finite, and an
    /// exponent that is not finite and positive.
    pub fn from_terms(terms: &[(f64, f64)]) -> Result<Self> {
        if terms.is_empty()
            || terms
                .iter()
                .any(|&(c, w)| !(c.is_finite() && w.is_finite() && w > 0.0))
        {
            return Err(QError::InvalidInput {
                field: "method.f12.geminal".into(),
                message: "a Gaussian-geminal expansion needs at least one term, finite \
                          coefficients and finite positive exponents"
                    .into(),
            });
        }
        Ok(Self {
            terms: terms.to_vec(),
            gamma: None,
        })
    }

    /// The terms `(cᵢ, ωᵢ)`.
    #[must_use]
    pub fn terms(&self) -> &[(f64, f64)] {
        &self.terms
    }

    /// The Slater exponent, when this is [`Self::slater`]'s fit.
    #[must_use]
    pub fn gamma(&self) -> Option<f64> {
        self.gamma
    }

    /// `g(r)`.
    #[must_use]
    pub fn value(&self, r: f64) -> f64 {
        self.terms
            .iter()
            .map(|&(c, w)| c * (-w * r * r).exp())
            .sum()
    }

    /// Largest `|g(r) − f(r)|` over `r ∈ [0, 20/γ]` on a grid of step
    /// `0.001/γ`, for a fit of a Slater geminal; `None` otherwise.
    ///
    /// For STG-6G this is `0.0182/γ`, at the coalescence point: the fit
    /// gives up the cusp, which no finite Gaussian sum has. It is within
    /// `2e-4/γ` for `γr` between 0.3 and 2 and up to `9.5e-3/γ` in the tail
    /// beyond (the test of this module measures both).
    #[must_use]
    pub fn slater_deviation(&self) -> Option<f64> {
        let gamma = self.gamma?;
        let mut worst: f64 = 0.0;
        for step in 0..=20_000 {
            let r = f64::from(step) * 0.001 / gamma;
            let exact = -(-gamma * r).exp() / gamma;
            worst = worst.max((self.value(r) - exact).abs());
        }
        Some(worst)
    }

    /// `g²` as a geminal expansion: `cᵢcⱼ` at `ωᵢ + ωⱼ`, each unordered pair
    /// once, in a fixed order.
    fn squared_terms(&self) -> Vec<(f64, f64)> {
        let mut out = Vec::with_capacity(self.terms.len() * (self.terms.len() + 1) / 2);
        for (i, &(ci, wi)) in self.terms.iter().enumerate() {
            for (j, &(cj, wj)) in self.terms[..=i].iter().enumerate() {
                let weight = if i == j { 1.0 } else { 2.0 };
                out.push((weight * ci * cj, wi + wj));
            }
        }
        out
    }

    /// `(∇₁g)²` as `r²`-weighted geminals: `4cᵢcⱼωᵢωⱼ` at `ωᵢ + ωⱼ`.
    fn gradient_squared_terms(&self) -> Vec<(f64, f64)> {
        let mut out = Vec::with_capacity(self.terms.len() * (self.terms.len() + 1) / 2);
        for (i, &(ci, wi)) in self.terms.iter().enumerate() {
            for (j, &(cj, wj)) in self.terms[..=i].iter().enumerate() {
                let weight = if i == j { 4.0 } else { 8.0 };
                out.push((weight * ci * cj * wi * wj, wi + wj));
            }
        }
        out
    }
}

/// The two-electron operator of an integral.
#[derive(Debug, Clone, Copy)]
pub enum Operator<'a> {
    /// `1/r₁₂`.
    Coulomb,
    /// `g(r₁₂)`.
    Geminal(&'a Geminal),
    /// `g(r₁₂)/r₁₂`.
    GeminalCoulomb(&'a Geminal),
    /// `g(r₁₂)²`.
    GeminalSquared(&'a Geminal),
    /// `(∇₁g)·(∇₁g)`, the double commutator `½[[T₁+T₂, g], g]` up to sign:
    /// `[[T₁+T₂, g], g] = −2(∇₁g)²`.
    GeminalGradientSquared(&'a Geminal),
}

/// What one shell quartet is evaluated with: the operator resolved into a
/// kernel and owned terms.
enum Resolved {
    Coulomb,
    Geminal(GeminalKind, Vec<(f64, f64)>),
}

impl Operator<'_> {
    fn resolve(self) -> Resolved {
        match self {
            Self::Coulomb => Resolved::Coulomb,
            Self::Geminal(g) => Resolved::Geminal(GeminalKind::Plain, g.terms.clone()),
            Self::GeminalCoulomb(g) => Resolved::Geminal(GeminalKind::OverR12, g.terms.clone()),
            Self::GeminalSquared(g) => Resolved::Geminal(GeminalKind::Plain, g.squared_terms()),
            Self::GeminalGradientSquared(g) => {
                Resolved::Geminal(GeminalKind::R12Squared, g.gradient_squared_terms())
            }
        }
    }
}

impl Resolved {
    fn block(&self, shells: [&Shell; 4]) -> Vec<f64> {
        let [si, sj, sk, sl] = shells;
        match self {
            Self::Coulomb => eri_block_with(Interaction::Coulomb, si, sj, sk, sl),
            Self::Geminal(kind, terms) => {
                geminal_block(GeminalSeed { kind: *kind, terms }, si, sj, sk, sl)
            }
        }
    }
}

/// One contracted shell-quartet block `(ij|O|kl)`, row-major over the four
/// shells' functions, pure shells transformed.
///
/// # Errors
/// Refuses angular momentum above the engine's bound.
pub fn quartet(operator: Operator<'_>, shells: [&Shell; 4]) -> Result<Vec<f64>> {
    if let Some(shell) = shells.iter().find(|s| s.l > MAX_ANGULAR_MOMENTUM) {
        return Err(QError::Unsupported {
            what: format!("angular momentum l = {}", shell.l),
            hint: Some(format!(
                "the McMurchie-Davidson engine is bounded at l = {MAX_ANGULAR_MOMENTUM}"
            )),
        });
    }
    Ok(operator.resolve().block(shells))
}

/// Bytes of shell-quartet blocks evaluated per parallel batch.
const BATCH_BYTES: usize = 16 << 20;

/// `(pq|O|rs)` with `p, q, r, s` drawn from four bases that may differ, as a
/// dense row-major array of shape `n₁ × n₂ × n₃ × n₄`: element
/// `((p n₂ + q) n₃ + r) n₄ + s`.
///
/// Mixed bases are what an F12 method needs: the orbital basis on some
/// indices and the orbital-plus-auxiliary (RI) basis on others. No
/// permutational symmetry is used, since in general the four bases differ,
/// and no quartet is screened. Shell quartets are evaluated in parallel in
/// batches of a fixed order and scattered serially in that order, so the
/// array does not depend on the thread count.
///
/// # Errors
/// Refuses angular momentum above the engine's bound, an array over the
/// memory budget, and cancellation.
pub fn run(ctx: &Ctx, operator: Operator<'_>, bases: [&BasisSet; 4]) -> Result<Vec<f64>> {
    for basis in bases {
        check_angular_momentum(basis)?;
    }
    let dims = bases.map(BasisSet::n_functions);
    let total = dims
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .and_then(|n| n.checked_mul(size_of::<f64>()).map(|b| (n, b)))
        .ok_or_else(|| QError::Numeric {
            operation: "f12::run".into(),
            message: format!("the array {dims:?} overflows"),
        })?;
    if total.1 as u64 >= MemoryBudget::THRESHOLD {
        ctx.memory().check(total.1 as u64)?;
    }
    let resolved = operator.resolve();
    let offsets = bases.map(BasisSet::shell_offsets);
    let counts = bases.map(BasisSet::n_shells);

    let mut quartets = Vec::with_capacity(counts.iter().product());
    for i in 0..counts[0] {
        for j in 0..counts[1] {
            for k in 0..counts[2] {
                for l in 0..counts[3] {
                    quartets.push([i, j, k, l]);
                }
            }
        }
    }
    let shells = |q: [usize; 4]| {
        [
            &bases[0].shells[q[0]],
            &bases[1].shells[q[1]],
            &bases[2].shells[q[2]],
            &bases[3].shells[q[3]],
        ]
    };
    let block_bytes = |q: [usize; 4]| {
        shells(q).iter().map(|s| s.cart_size()).product::<usize>() * size_of::<f64>()
    };

    let mut out = vec![0.0; total.0];
    let [_, n2, n3, n4] = dims;
    let mut start = 0;
    while start < quartets.len() {
        ctx.check_cancelled()?;
        let mut end = start;
        let mut bytes = 0;
        while end < quartets.len()
            && (end == start || bytes + block_bytes(quartets[end]) <= BATCH_BYTES)
        {
            bytes += block_bytes(quartets[end]);
            end += 1;
        }
        let chunk = &quartets[start..end];
        let blocks: Vec<Vec<f64>> = chunk
            .par_iter()
            .map(|&q| resolved.block(shells(q)))
            .collect();
        for (&q, block) in chunk.iter().zip(&blocks) {
            let [si, sj, sk, sl] = shells(q).map(Shell::size);
            for a in 0..si {
                let p = offsets[0][q[0]] + a;
                for b in 0..sj {
                    let pq = p * n2 + offsets[1][q[1]] + b;
                    for c in 0..sk {
                        let pqr = pq * n3 + offsets[2][q[2]] + c;
                        let row = pqr * n4 + offsets[3][q[3]];
                        let from = ((a * sj + b) * sk + c) * sl;
                        out[row..row + sl].copy_from_slice(&block[from..from + sl]);
                    }
                }
            }
        }
        start = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stg6g_fit_misses_the_slater_geminal_by_its_cusp_only() {
        let g = Geminal::slater(1.0).expect("fit");
        let deviation = g.slater_deviation().expect("a Slater fit");
        // The fit is weighted away from coalescence: Σ bᵢ = 0.98181, so at
        // r = 0 it is 0.0182 short of e⁰, and nowhere worse.
        assert!((deviation - (1.0 - 0.98181)).abs() < 1e-12, "{deviation}");
        let scaled = Geminal::slater(2.0).expect("fit");
        assert!(
            (scaled.slater_deviation().expect("fit") - deviation / 2.0).abs() < 1e-12,
            "the fit scales as 1/γ"
        );
        // The fit is weighted to the region that matters for a pair of
        // electrons in a molecule: within 2e-4 from r = 0.3 to 2 Bohr, while
        // the tail beyond is up to 9.5e-3 off (largest near r = 3.7).
        for step in 300..=2000 {
            let r = f64::from(step) * 1e-3;
            assert!((g.value(r) + (-r).exp()).abs() < 2e-4, "r = {r}");
        }
        for step in 2000..=20_000 {
            let r = f64::from(step) * 1e-3;
            assert!((g.value(r) + (-r).exp()).abs() < 9.5e-3, "r = {r}");
        }
    }

    #[test]
    fn refusals() {
        assert!(Geminal::slater(0.0).is_err());
        assert!(Geminal::slater(f64::NAN).is_err());
        assert!(Geminal::from_terms(&[]).is_err());
        assert!(Geminal::from_terms(&[(1.0, -1.0)]).is_err());
        assert!(Geminal::from_terms(&[(f64::INFINITY, 1.0)]).is_err());
    }
}
