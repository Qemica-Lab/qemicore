//! Second-order Møller–Plesset perturbation theory, closed shell.
//!
//! The first correlated method, and the first thing in this workspace whose
//! answer is not variational: MP2 is a perturbative correction and can, on a
//! system with small orbital gaps, be worse than the Hartree–Fock it corrects.
//! That is a property of the method rather than a defect, but it is why
//! [`Mp2Result`] carries the smallest denominator it saw.
//!
//! # The energy
//!
//! For a closed-shell reference, in chemists' notation with `i, j` occupied and
//! `a, b` virtual:
//!
//! ```text
//! E_MP2 = Σ_ijab  (ia|jb) · [ 2(ia|jb) − (ib|ja) ]  /  (ε_i + ε_j − ε_a − ε_b)
//! ```
//!
//! which splits into two physically distinct halves, reported separately:
//!
//! ```text
//! E_OS = Σ (ia|jb)²                    / Δ      opposite spin
//! E_SS = Σ (ia|jb)·[(ia|jb) − (ib|ja)] / Δ      same spin
//! ```
//!
//! The split is not decoration. The two scale differently with system size and
//! are what spin-component-scaled methods (SCS-MP2 and relatives) reweight, so
//! reporting them costs nothing now and is what makes those a later
//! configuration change rather than a rewrite. It is also the sharper test: the
//! exchange integral `(ib|ja)` appears **only** in `E_SS`, so an index
//! transposition or a sign error there moves one component and leaves the other
//! untouched, where the total can absorb compensating errors.
//!
//! # Frozen core
//!
//! Optional and off by default, matching PySCF and psi4. It is not an
//! approximation to be applied silently: freezing changes the number by
//! millihartree, and two calculations that differ in it are not comparable. The
//! count of frozen orbitals is on the result for that reason.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::EriArray;
use qemicore_ints::df::Fitted;
use qemicore_tensor::dense::Matrix;

use crate::{active, ao2mo};

pub mod operators;
pub mod variant;

pub use variant::{Mp2Variant, SpinComponents};

/// What an MP2 calculation produced.
#[derive(Debug, Clone)]
pub struct Mp2Result {
    /// Correlation energy: the correction to add to the reference energy.
    ///
    /// The total of [`Self::variant`]: `same_spin + opposite_spin` for plain
    /// MP2 and the regularised variants, `c_os · opposite_spin + c_ss ·
    /// same_spin` for the spin-component-scaled ones.
    pub correlation: f64,
    /// Same-spin component, before any spin-component coefficient.
    ///
    /// For a regularised variant this is the regularised component — the one
    /// that enters [`Self::correlation`] — and the conventional one is in
    /// [`Self::unregularised`].
    pub same_spin: f64,
    /// Opposite-spin component, before any spin-component coefficient; as
    /// [`Self::same_spin`].
    pub opposite_spin: f64,
    /// Which second-order energy [`Self::correlation`] is, with its
    /// parameters. [`Mp2Variant::Plain`] unless another was asked for by name.
    pub variant: Mp2Variant,
    /// The conventional MP2 components of the same pair sum, when the variant
    /// regularises; `None` otherwise, where `same_spin` and `opposite_spin`
    /// already are the conventional ones.
    pub unregularised: Option<SpinComponents>,
    /// Core orbitals excluded from the correlation treatment.
    pub frozen_core: usize,
    /// Smallest `ε_a + ε_b − ε_i − ε_j` encountered, in Hartree.
    ///
    /// The perturbation series assumes this gap is large compared with the
    /// coupling. When it is not, MP2 overshoots — badly and without any other
    /// symptom — so the number a caller would need to distrust the result is
    /// reported rather than left for them to reconstruct.
    ///
    /// `0.0` when the loops met no denominator at all, which is every
    /// occupied orbital frozen: the value the result schema stores for
    /// "none", and not a gap. A real denominator is strictly positive — a
    /// non-positive one is refused before it is summed — so the two cannot be
    /// confused.
    ///
    /// Not every denominator recorded here belongs to a term that
    /// contributed. The same-spin sum of an unrestricted reference visits
    /// `i = j` and `a = b`, where the antisymmetrized numerator is
    /// identically zero, and records their denominators all the same. So a
    /// reference with one active electron stores a positive number here while
    /// [`Self::has_pairs`] is `false`, and for any open shell the value is the
    /// least of `2·gap_α`, `2·gap_β` and `gap_α + gap_β`, whether or not the
    /// first two belong to a pair. Read the question "is the gap small?" from
    /// [`Self::small_gap`], which asks `has_pairs` first.
    pub smallest_denominator: f64,
    /// Whether any term of the sum can be other than zero: whether there is a
    /// pair of electrons to correlate.
    ///
    /// Closed shell: an active occupied orbital and a virtual. Unrestricted:
    /// an opposite-spin pair (an active occupied orbital and a virtual of
    /// each spin), or a same-spin one, which takes two active occupied
    /// orbitals and two virtuals of that spin. `false` when every occupied
    /// orbital is frozen, and `false` for one active electron, whose
    /// same-spin sum runs and adds exact zeros. The correlation energy is
    /// then zero and no denominator means anything.
    pub has_pairs: bool,
    /// Error budget contribution.
    pub budget: Budget,
    /// What the fit produced, when the integrals were density-fitted
    /// ([`run_fitted`]); `None` for the dense path or an explicitly supplied
    /// shared interaction without RI metadata. `None` does not certify exactness.
    pub fitting: Option<RiInfo>,
    /// What a frozen-natural-orbital truncation did, when one was asked for.
    pub fno: Option<crate::fno::FnoInfo>,
}

/// What a fitted (RI-MP2) run reports about its fit.
#[derive(Debug, Clone, PartialEq)]
pub struct RiInfo {
    /// Auxiliary basis the correlation integrals were fitted over.
    pub auxiliary: String,
    /// Auxiliary functions retained after the metric's near-null directions
    /// were dropped.
    pub retained: usize,
    /// Auxiliary functions the basis offered.
    pub offered: usize,
    /// Fitting error budgeted on the correlation energy, in Hartree.
    pub error_estimate: f64,
}

/// What a fitted run needs to know beyond the tensor: the name it reports and
/// the size it scales its error estimate by.
#[derive(Debug, Clone, Copy)]
pub struct Fitting<'a> {
    /// Display name of the auxiliary basis, for the result and the budget.
    pub auxiliary: &'a str,
    /// Atoms in the molecule, which the error heuristic is per.
    pub n_atoms: usize,
}

/// Fitting error to budget per atom, in Hartree, for an RI correlation-fitting
/// set on an MP2 correlation energy.
///
/// A heuristic, labelled as one on the term. The cc-pVXZ-RIFIT sets were
/// designed so that the RI error in the correlation energy is small against
/// the basis-set error of the orbital basis they pair with — tens of
/// micro-Hartree per atom (Weigend, Köhn and Hättig, *J. Chem. Phys.* **116**,
/// 3175 (2002)). The value here covers the fitted-versus-exact differences
/// measured in `tests/tests/density_fitting.rs` with margin; it is not a bound.
pub const RI_ERROR_PER_ATOM: f64 = 1e-4;

/// Settings for an MP2 calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp2Settings {
    /// Core orbitals to exclude, or `None` for all-electron.
    pub frozen_core: Option<usize>,
    /// Frozen natural orbitals: drop the virtual naturals of the unrelaxed
    /// MP2 density whose occupation is below this, semicanonicalise the rest,
    /// and run MP2 again in the truncated space, reporting the truncated
    /// energy and the exact correction to the full one. `None` keeps the
    /// whole virtual space.
    pub fno_threshold: Option<f64>,
}

// Written out rather than derived, and clippy is overruled deliberately. The
// method card binds its documented default to a *literal in this file*,
// so that a card cannot claim a value the code does not carry. A
// `#[derive(Default)]` satisfies the compiler and erases exactly that literal:
// the default becomes `Option::default()`, stated nowhere a reader or the gate
// can see it. The gate caught this within a minute of the derive being
// introduced, which is the argument for both the rule and the exception.
#[allow(clippy::derivable_impls)]
impl Default for Mp2Settings {
    fn default() -> Self {
        Self {
            frozen_core: None, // all-electron, matching PySCF and psi4
            fno_threshold: None,
        }
    }
}

/// Smallest denominator below which the perturbation expansion is reported as
/// untrustworthy, in Hartree.
///
/// Not a refusal: a small gap is a statement about the system, and a caller
/// studying a near-degenerate one means it. `0.1` Ha is roughly where the
/// literature stops treating single-reference perturbation theory as reliable.
pub const SMALL_GAP: f64 = 0.1;

impl Mp2Result {
    /// The smallest denominator when it is small enough to distrust the
    /// result: below [`SMALL_GAP`], over a sum that had a pair.
    ///
    /// `None` for a healthy gap, and `None` for a sum over no pair, which has
    /// no gap to be small. What such a sum stores in
    /// [`Self::smallest_denominator`] is the placeholder, which is below any
    /// threshold, or for one electron the denominator of a term that is
    /// identically zero; comparing either warned of a small gap on a
    /// calculation that had correlated nothing.
    #[must_use]
    pub fn small_gap(&self) -> Option<f64> {
        (self.has_pairs && self.smallest_denominator < SMALL_GAP)
            .then_some(self.smallest_denominator)
    }

    /// A plain MP2 result re-read as a spin-component-scaled variant.
    ///
    /// Scaling needs the two components and nothing else, so it is available
    /// on any plain result, whichever route produced it — the entry points
    /// here, or the shared-interaction ones in [`operators`], which take no
    /// variant. The components are kept unscaled, the total and the method
    /// term of the budget (half the correlation energy, a heuristic) are
    /// those of the variant. Asking for [`Mp2Variant::Plain`] returns the
    /// result unchanged.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for coefficients
    /// [`Mp2Variant::validate`] refuses, and [`QError::Unsupported`] for a
    /// regularised variant (its weights are inside the pair sum, which a
    /// finished result no longer has), for a result that is not plain MP2,
    /// and for a frozen-natural-orbital result, whose recorded full-space
    /// energy and correction are conventional MP2's.
    pub fn rescaled(&self, variant: Mp2Variant) -> Result<Self> {
        variant.validate()?;
        if variant.is_regularised() {
            return Err(QError::Unsupported {
                what: format!("{} from a finished MP2 result", variant.name()),
                hint: Some(
                    "a regularised variant weights each pair term by its own gap; run it                      through an entry point that takes the variant"
                        .into(),
                ),
            });
        }
        if self.variant != Mp2Variant::Plain {
            return Err(QError::Unsupported {
                what: format!("rescaling a {} result", self.variant.name()),
                hint: Some("only a plain MP2 result carries unweighted components".into()),
            });
        }
        if variant == Mp2Variant::Plain {
            return Ok(self.clone());
        }
        if self.fno.is_some() {
            return Err(refuse_fno(variant));
        }
        let mut out = self.clone();
        out.variant = variant;
        out.correlation = variant.total(self.same_spin, self.opposite_spin);
        for term in &mut out.budget.terms {
            if term.kind == TermKind::Method {
                let width = out.correlation.abs() * 0.5;
                (term.minus, term.plus) = (width, width);
            }
        }
        Ok(out)
    }
}

/// Frozen natural orbitals are defined here for conventional MP2 only.
fn refuse_fno(variant: Mp2Variant) -> QError {
    QError::Unsupported {
        what: format!("frozen natural orbitals with {}", variant.name()),
        hint: Some(
            "the natural orbitals, the recorded full-space energy and the truncation              correction are those of conventional MP2; run the variant without              fno_threshold"
                .into(),
        ),
    }
}

/// The variant checks every entry point shares.
fn check_variant(variant: Mp2Variant, settings: Mp2Settings) -> Result<()> {
    variant.validate()?;
    if settings.fno_threshold.is_some() && variant != Mp2Variant::Plain {
        return Err(refuse_fno(variant));
    }
    Ok(())
}

/// Closed-shell MP2 on a converged restricted reference.
///
/// `coefficients` and `orbital_energies` come from the SCF; `occupied` is the
/// doubly occupied orbital count.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the reference is inconsistent — a
/// coefficient matrix and orbital-energy list that disagree, or more frozen
/// orbitals than there are occupied ones — and propagates allocation and
/// cancellation failures from the transformation.
pub fn run(
    ctx: &Ctx,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
) -> Result<Mp2Result> {
    run_variant(
        ctx,
        eri,
        coefficients,
        orbital_energies,
        occupied,
        settings,
        Mp2Variant::Plain,
    )
}

/// [`run`] for a named [`Mp2Variant`]: spin-component-scaled or regularised
/// second-order energy on the same orbitals, integrals and frozen core.
///
/// The orbitals need not be Hartree–Fock ones. With a Kohn–Sham reference's
/// coefficients and orbital energies and [`Mp2Variant::Scaled`] this is the
/// perturbative term of a double-hybrid functional; no singles term is added
/// for a reference that does not satisfy Brillouin's theorem.
/// [`Mp2Variant::Plain`] is [`run`], to the bit.
///
/// # Errors
/// As [`run`], plus [`QError::InvalidInput`] for variant parameters
/// [`Mp2Variant::validate`] refuses and [`QError::Unsupported`] for a variant
/// other than plain together with `fno_threshold`.
pub fn run_variant(
    ctx: &Ctx,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    run_with(
        ctx,
        |ctx, c, frozen| ao2mo::occupied_virtual(ctx, eri, c, occupied, frozen),
        coefficients,
        orbital_energies,
        occupied,
        settings,
        variant,
    )
}

/// [`run`] over the exact integrals in the storage the SCF kept them in.
///
/// Packed integrals go through [`ao2mo::occupied_virtual_packed`], which is
/// bitwise the full-array transform, so the energy is to the bit what [`run`]
/// computes on the unpacked array — without ever holding it. A full array
/// goes to [`run`] unchanged.
///
/// # Errors
/// As [`run`].
pub fn run_exact(
    ctx: &Ctx,
    eri: &EriArray,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
) -> Result<Mp2Result> {
    run_exact_variant(
        ctx,
        eri,
        coefficients,
        orbital_energies,
        occupied,
        settings,
        Mp2Variant::Plain,
    )
}

/// [`run_exact`] for a named [`Mp2Variant`]; see [`run_variant`].
///
/// # Errors
/// As [`run_variant`].
pub fn run_exact_variant(
    ctx: &Ctx,
    eri: &EriArray,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    match eri {
        EriArray::Full(full) => run_variant(
            ctx,
            full,
            coefficients,
            orbital_energies,
            occupied,
            settings,
            variant,
        ),
        EriArray::Packed(packed) => run_with(
            ctx,
            |ctx, c, frozen| ao2mo::occupied_virtual_packed(ctx, packed, c, occupied, frozen),
            coefficients,
            orbital_energies,
            occupied,
            settings,
            variant,
        ),
    }
}

/// The body of [`run`] and [`run_exact`], with the `(ia|jb)` transform of
/// a coefficient matrix and a frozen count supplied by the caller.
fn run_with(
    ctx: &Ctx,
    transform: impl Fn(&Ctx, &Matrix<f64>, usize) -> Result<ao2mo::OvOv>,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let ctx = ctx.child("corr/mp2");
    let frozen = check_reference(coefficients, orbital_energies, occupied, settings)?;
    check_variant(variant, settings)?;
    let g = transform(&ctx, coefficients, frozen)?;
    let full = energy(&ctx, &g, orbital_energies, occupied, frozen, None, variant)?;
    let Some(threshold) = settings.fno_threshold else {
        return Ok(full);
    };
    let naturals =
        active::natural_orbitals_from(&ctx, &g, coefficients, orbital_energies, occupied, frozen)?;
    let fno = crate::fno::truncate(&ctx, &naturals, coefficients, orbital_energies, threshold)?;
    let truncated_g = transform(&ctx, &fno.coefficients, frozen)?;
    let truncated = energy(
        &ctx,
        &truncated_g,
        &fno.orbital_energies,
        occupied,
        frozen,
        None,
        variant,
    )?;
    Ok(crate::fno::combine(&full, truncated, &fno))
}

/// RI-MP2: closed-shell MP2 with the `(ia|jb)` block from a fitted tensor.
///
/// The same energy as [`run`] on a different Hamiltonian — the one the
/// auxiliary basis can represent — and the same summation, so the two differ by
/// the fit and by nothing else. The fit is reported on the result and budgeted
/// as a heuristic factorization term on top of MP2's own method term.
///
/// `fitted` must be fitted over a correlation-fitting set (`cc-pVXZ-RIFIT`); a
/// Coulomb-and-exchange set reproduces `(ia|jb)` poorly, and this function
/// cannot tell the two apart — the caller that chose the set can.
///
/// # Errors
/// As [`run`], plus [`QError::Numeric`] if the tensor and the coefficients
/// disagree on the basis size.
pub fn run_fitted(
    ctx: &Ctx,
    fitted: &Fitted,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
    fitting: Fitting<'_>,
) -> Result<Mp2Result> {
    run_fitted_variant(
        ctx,
        fitted,
        coefficients,
        orbital_energies,
        occupied,
        settings,
        fitting,
        Mp2Variant::Plain,
    )
}

/// [`run_fitted`] for a named [`Mp2Variant`]; see [`run_variant`].
///
/// # Errors
/// As [`run_fitted`] and [`run_variant`].
#[allow(clippy::too_many_arguments)]
pub fn run_fitted_variant(
    ctx: &Ctx,
    fitted: &Fitted,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
    fitting: Fitting<'_>,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let ctx = ctx.child("corr/ri-mp2");
    let frozen = check_reference(coefficients, orbital_energies, occupied, settings)?;
    check_variant(variant, settings)?;
    let g = ao2mo::occupied_virtual_fitted(&ctx, fitted, coefficients, occupied, frozen)?;
    let info = RiInfo {
        auxiliary: fitting.auxiliary.to_string(),
        retained: fitted.naux,
        offered: fitted.naux_offered,
        error_estimate: RI_ERROR_PER_ATOM * fitting.n_atoms as f64,
    };
    let full = energy(
        &ctx,
        &g,
        orbital_energies,
        occupied,
        frozen,
        Some(info.clone()),
        variant,
    )?;
    let Some(threshold) = settings.fno_threshold else {
        return Ok(full);
    };
    let naturals =
        active::natural_orbitals_from(&ctx, &g, coefficients, orbital_energies, occupied, frozen)?;
    let fno = crate::fno::truncate(&ctx, &naturals, coefficients, orbital_energies, threshold)?;
    let truncated_g =
        ao2mo::occupied_virtual_fitted(&ctx, fitted, &fno.coefficients, occupied, frozen)?;
    let truncated = energy(
        &ctx,
        &truncated_g,
        &fno.orbital_energies,
        occupied,
        frozen,
        Some(info),
        variant,
    )?;
    Ok(crate::fno::combine(&full, truncated, &fno))
}

/// One spin's converged orbitals, for the unrestricted entry points.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// The `nbf × nmo` coefficient matrix, orbitals in columns.
    pub coefficients: &'a Matrix<f64>,
    /// One energy per coefficient column, with occupied columns first.
    /// The SCF orders each occupied/virtual block separately. Nonfinite or
    /// nonnegative MP2 denominators are refused, including inverted-gap roots.
    pub orbital_energies: &'a [f64],
    /// Occupied orbital count.
    pub occupied: usize,
}

/// Unrestricted MP2 on a converged UHF reference.
///
/// Three spin blocks — αα, ββ and αβ — each its own transform, with the
/// same-spin ones antisymmetrised and the mixed one not:
///
/// ```text
/// E_σσ = ½ Σ_ijab (ia|jb)·[(ia|jb) − (ib|ja)] / Δ        σ ∈ {α, β}
/// E_αβ =   Σ_ijab (iα aα|jβ bβ)²                / Δ
/// ```
///
/// On a closed-shell reference with identical α and β orbitals this is the
/// closed-shell energy of [`run`] component by component — `E_αα + E_ββ` is
/// its same-spin term and `E_αβ` its opposite-spin term — which is the check
/// the tests make. The frozen core applies to both spins alike.
///
/// # Errors
/// As [`run`]; a frozen count above either spin's occupied count is refused.
pub fn run_unrestricted(
    ctx: &Ctx,
    eri: &[f64],
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Mp2Settings,
) -> Result<Mp2Result> {
    run_unrestricted_variant(ctx, eri, alpha, beta, settings, Mp2Variant::Plain)
}

/// [`run_unrestricted`] for a named [`Mp2Variant`]; see [`run_variant`].
///
/// The opposite-spin component is the αβ block and the same-spin one the sum
/// of the αα and ββ blocks, so the scaled and regularised totals reduce to
/// the closed-shell ones on a closed-shell reference.
///
/// # Errors
/// As [`run_unrestricted`] and [`run_variant`].
pub fn run_unrestricted_variant(
    ctx: &Ctx,
    eri: &[f64],
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Mp2Settings,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let ctx = ctx.child("corr/ump2");
    let frozen = check_unrestricted(alpha, beta, settings)?;
    check_variant(variant, settings)?;
    let set = |r| orbital_set(r, frozen);
    let aa = ao2mo::occupied_virtual_pair(&ctx, eri, set(alpha), set(alpha))?;
    let bb = ao2mo::occupied_virtual_pair(&ctx, eri, set(beta), set(beta))?;
    let ab = ao2mo::occupied_virtual_pair(&ctx, eri, set(alpha), set(beta))?;
    energy_unrestricted(&ctx, alpha, beta, frozen, &aa, &bb, &ab, None, variant)
}

/// RI-MP2 on a converged UHF reference; see [`run_unrestricted`] and
/// [`run_fitted`].
///
/// # Errors
/// As [`run_unrestricted`] and [`run_fitted`].
pub fn run_unrestricted_fitted(
    ctx: &Ctx,
    fitted: &Fitted,
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Mp2Settings,
    fitting: Fitting<'_>,
) -> Result<Mp2Result> {
    run_unrestricted_fitted_variant(
        ctx,
        fitted,
        alpha,
        beta,
        settings,
        fitting,
        Mp2Variant::Plain,
    )
}

/// [`run_unrestricted_fitted`] for a named [`Mp2Variant`]; see
/// [`run_unrestricted_variant`].
///
/// # Errors
/// As [`run_unrestricted_fitted`] and [`run_variant`].
pub fn run_unrestricted_fitted_variant(
    ctx: &Ctx,
    fitted: &Fitted,
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Mp2Settings,
    fitting: Fitting<'_>,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let ctx = ctx.child("corr/ri-ump2");
    let frozen = check_unrestricted(alpha, beta, settings)?;
    check_variant(variant, settings)?;
    let set = |r| orbital_set(r, frozen);
    let aa = ao2mo::occupied_virtual_fitted_pair(&ctx, fitted, set(alpha), set(alpha))?;
    let bb = ao2mo::occupied_virtual_fitted_pair(&ctx, fitted, set(beta), set(beta))?;
    let ab = ao2mo::occupied_virtual_fitted_pair(&ctx, fitted, set(alpha), set(beta))?;
    let info = RiInfo {
        auxiliary: fitting.auxiliary.to_string(),
        retained: fitted.naux,
        offered: fitted.naux_offered,
        error_estimate: RI_ERROR_PER_ATOM * fitting.n_atoms as f64,
    };
    energy_unrestricted(
        &ctx,
        alpha,
        beta,
        frozen,
        &aa,
        &bb,
        &ab,
        Some(info),
        variant,
    )
}

/// One spin's orbitals as the transform's orbital set, with `active` frozen.
fn orbital_set(r: Reference<'_>, active: usize) -> ao2mo::OrbitalSet<'_> {
    ao2mo::OrbitalSet {
        coefficients: r.coefficients,
        occupied: r.occupied,
        active,
    }
}

fn check_unrestricted(
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Mp2Settings,
) -> Result<usize> {
    let frozen_a = check_reference(
        alpha.coefficients,
        alpha.orbital_energies,
        alpha.occupied,
        settings,
    )?;
    let frozen_b = check_reference(
        beta.coefficients,
        beta.orbital_energies,
        beta.occupied,
        settings,
    )?;
    debug_assert_eq!(frozen_a, frozen_b);
    if alpha.coefficients.rows() != beta.coefficients.rows() {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "the α orbitals have {} basis functions and the β orbitals {}",
                alpha.coefficients.rows(),
                beta.coefficients.rows()
            ),
        });
    }
    Ok(frozen_a)
}

/// What [`block_sum`] accumulated over one spin block.
struct BlockSum {
    /// The conventional sum.
    plain: f64,
    /// The sum with each term weighted by the variant's damping factor; zero
    /// and unused when the variant does not regularise.
    regularised: f64,
    /// Smallest `−Δ` met.
    smallest: f64,
}

/// One spin block's sum, same-spin (antisymmetrised) or mixed.
///
/// Returns the block's energy and the smallest denominator it met; refuses a
/// non-negative denominator as [`energy`] does.
#[allow(
    clippy::needless_range_loop,
    reason = "the loop indices address the energy slices and the integral block alike; an \
              enumerate over one of them would hide that they are the same index"
)]
#[allow(clippy::too_many_arguments)]
fn block_sum(
    ctx: &Ctx,
    g: &ao2mo::OvOv,
    occupied_bra: &[f64],
    virtual_bra: &[f64],
    occupied_ket: &[f64],
    virtual_ket: &[f64],
    same_spin: bool,
    variant: Mp2Variant,
) -> Result<BlockSum> {
    let regularise = variant.is_regularised();
    let mut sum = 0.0;
    let mut regularised = 0.0;
    let mut smallest = f64::INFINITY;
    for i in 0..g.nocc {
        ctx.check_cancelled()?;
        for j in 0..g.nocc_ket {
            for a in 0..g.nvir {
                for b in 0..g.nvir_ket {
                    let denominator =
                        occupied_bra[i] + occupied_ket[j] - virtual_bra[a] - virtual_ket[b];
                    if !denominator.is_finite() || denominator >= 0.0 {
                        return Err(QError::Numeric {
                            operation: "ump2".into(),
                            message: format!(
                                "orbital energy denominator {denominator:.6e} is not finite and negative \
                                 for (i={i}, j={j}, a={a}, b={b}); the reference has a virtual \
                                 orbital at or below an occupied one, so it is not a ground state"
                            ),
                        });
                    }
                    smallest = smallest.min(-denominator);
                    let direct = g.get(i, a, j, b);
                    let term = if same_spin {
                        0.5 * direct * (direct - g.get(i, b, j, a)) / denominator
                    } else {
                        direct * direct / denominator
                    };
                    sum += term;
                    if regularise {
                        regularised += variant.damping(-denominator) * term;
                    }
                }
            }
        }
    }
    Ok(BlockSum {
        plain: sum,
        regularised,
        smallest,
    })
}

/// The unrestricted sum over the three blocks.
#[allow(clippy::too_many_arguments)]
fn energy_unrestricted(
    ctx: &Ctx,
    alpha: Reference<'_>,
    beta: Reference<'_>,
    frozen: usize,
    aa: &ao2mo::OvOv,
    bb: &ao2mo::OvOv,
    ab: &ao2mo::OvOv,
    fitting: Option<RiInfo>,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let (occ_a, vir_a) = (
        &alpha.orbital_energies[frozen..alpha.occupied],
        &alpha.orbital_energies[alpha.occupied..],
    );
    let (occ_b, vir_b) = (
        &beta.orbital_energies[frozen..beta.occupied],
        &beta.orbital_energies[beta.occupied..],
    );
    let s_aa = block_sum(ctx, aa, occ_a, vir_a, occ_a, vir_a, true, variant)?;
    let s_bb = block_sum(ctx, bb, occ_b, vir_b, occ_b, vir_b, true, variant)?;
    let s_ab = block_sum(ctx, ab, occ_a, vir_a, occ_b, vir_b, false, variant)?;
    let plain = SpinComponents {
        same_spin: s_aa.plain + s_bb.plain,
        opposite_spin: s_ab.plain,
    };
    let regularised = SpinComponents {
        same_spin: s_aa.regularised + s_bb.regularised,
        opposite_spin: s_ab.regularised,
    };
    let smallest = s_aa.smallest.min(s_bb.smallest).min(s_ab.smallest);
    // A same-spin term with `i = j` or `a = b` has `(ia|jb) = (ib|ja)` and
    // vanishes identically, so that block holds a pair only from two occupied
    // orbitals and two virtuals up. The loops still visit those terms and
    // record their denominators, which is why this is counted and not read
    // off `smallest`: one electron has denominators and nothing to correlate.
    let same_spin_pairs = |g: &ao2mo::OvOv| g.nocc >= 2 && g.nvir >= 2;
    let has_pairs = same_spin_pairs(aa)
        || same_spin_pairs(bb)
        || (ab.nocc >= 1 && ab.nocc_ket >= 1 && ab.nvir >= 1 && ab.nvir_ket >= 1);

    Ok(assemble(
        variant,
        plain,
        regularised,
        frozen,
        smallest,
        has_pairs,
        fitting,
    ))
}

/// The result of a finished pair sum: the variant's components and total,
/// and the budget both sums share.
fn assemble(
    variant: Mp2Variant,
    plain: SpinComponents,
    regularised: SpinComponents,
    frozen: usize,
    smallest: f64,
    has_pairs: bool,
    fitting: Option<RiInfo>,
) -> Mp2Result {
    let (components, unregularised) = if variant.is_regularised() {
        (regularised, Some(plain))
    } else {
        (plain, None)
    };
    let SpinComponents {
        same_spin,
        opposite_spin,
    } = components;
    let correlation = variant.total(same_spin, opposite_spin);
    let mut budget = Budget::new();
    budget.push(ErrorTerm::symmetric(
        TermKind::Method,
        // MP2 recovers most of the dynamic correlation and none of the static
        // kind. A calibrated figure is for the uncertainty machinery to supply;
        // until then the honest statement is that the residual is comparable to
        // the correction itself, which is a heuristic and says so. The scaled
        // and regularised variants carry the same heuristic on their own
        // total: no calibration of theirs exists here.
        correlation.abs() * 0.5,
        ConfidenceBasis::Heuristic,
    ));
    if let Some(info) = &fitting {
        budget.push(ErrorTerm {
            kind: TermKind::Factorization,
            minus: info.error_estimate,
            plus: info.error_estimate,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(format!(
                "RI-MP2 over {} ({} of {} auxiliary functions); {RI_ERROR_PER_ATOM:.0e} Ha \
                 per atom, after Weigend, Köhn and Hättig 2002",
                info.auxiliary, info.retained, info.offered
            )),
        });
    }
    Mp2Result {
        fno: None,
        correlation,
        same_spin,
        opposite_spin,
        variant,
        unregularised,
        frozen_core: frozen,
        smallest_denominator: if smallest.is_finite() { smallest } else { 0.0 },
        has_pairs,
        budget,
        fitting,
    }
}

/// The reference checks both entry points share; returns the frozen count.
fn check_reference(
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    settings: Mp2Settings,
) -> Result<usize> {
    let nmo = coefficients.cols();
    if orbital_energies.len() != nmo {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "{} orbital energies for {nmo} molecular orbitals",
                orbital_energies.len()
            ),
        });
    }
    if let Some(threshold) = settings.fno_threshold.filter(|t| !(*t > 0.0 && *t < 1.0)) {
        return Err(QError::InvalidInput {
            field: "corr.fno_threshold".into(),
            message: format!(
                "a frozen-natural-orbital threshold is an occupation strictly between 0 \
                 and 1; got {threshold:e}"
            ),
        });
    }
    let frozen = settings.frozen_core.unwrap_or(0);
    if frozen > occupied {
        return Err(QError::InvalidInput {
            field: "corr.frozen_core".into(),
            message: format!("{frozen} frozen orbitals but only {occupied} are occupied"),
        });
    }
    if occupied >= nmo {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "{occupied} occupied orbitals out of {nmo}; MP2 needs at least one virtual"
            ),
        });
    }

    Ok(frozen)
}

/// The MP2 sum over an `(ia|jb)` block, whichever way the block was built.
fn energy(
    ctx: &Ctx,
    g: &ao2mo::OvOv,
    orbital_energies: &[f64],
    occupied: usize,
    frozen: usize,
    fitting: Option<RiInfo>,
    variant: Mp2Variant,
) -> Result<Mp2Result> {
    let (nocc, nvir) = (g.nocc, g.nvir);
    let occupied_energies = &orbital_energies[frozen..occupied];
    let virtual_energies = &orbital_energies[occupied..];

    // Summed in index order, and in two accumulators rather than one, so the
    // components are the sums they claim to be rather than a difference taken
    // afterwards. Serial: the whole `o²v²` block is already in memory and this
    // is O(o²v²) against the transform's O(N⁵), so parallelising it would trade
    // a reproducibility argument for nothing measurable.
    //
    // A regularised variant accumulates its damped terms beside the plain
    // ones, which are summed exactly as before, so the plain components are
    // the same numbers whichever variant is asked for.
    let regularise = variant.is_regularised();
    let mut same_spin = 0.0;
    let mut opposite_spin = 0.0;
    let mut regularised = SpinComponents {
        same_spin: 0.0,
        opposite_spin: 0.0,
    };
    let mut smallest = f64::INFINITY;
    for i in 0..nocc {
        ctx.check_cancelled()?;
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let denominator = occupied_energies[i] + occupied_energies[j]
                        - virtual_energies[a]
                        - virtual_energies[b];
                    // Negative by construction for a stable reference: occupied
                    // orbitals lie below virtual ones. A non-negative value means
                    // the reference is not an aufbau ground state, and dividing
                    // by it would produce a number with no meaning.
                    if !denominator.is_finite() || denominator >= 0.0 {
                        return Err(QError::Numeric {
                            operation: "mp2".into(),
                            message: format!(
                                "orbital energy denominator {denominator:.6e} is not finite and negative \
                                 for (i={i}, j={j}, a={a}, b={b}); the reference has a virtual \
                                 orbital at or below an occupied one, so it is not a ground state"
                            ),
                        });
                    }
                    smallest = smallest.min(-denominator);

                    let direct = g.get(i, a, j, b);
                    let exchange = g.get(i, b, j, a);
                    let opposite = direct * direct / denominator;
                    let same = direct * (direct - exchange) / denominator;
                    opposite_spin += opposite;
                    same_spin += same;
                    if regularise {
                        let weight = variant.damping(-denominator);
                        regularised.opposite_spin += weight * opposite;
                        regularised.same_spin += weight * same;
                    }
                }
            }
        }
    }

    // One doubly occupied orbital is already a pair, of opposite spins, and
    // the loops ran exactly when there is one: an active occupied orbital and
    // a virtual. So here, unlike the unrestricted sum, a denominator met is a
    // pair correlated.
    let has_pairs = nocc >= 1 && nvir >= 1;
    Ok(assemble(
        variant,
        SpinComponents {
            same_spin,
            opposite_spin,
        },
        regularised,
        frozen,
        smallest,
        has_pairs,
        fitting,
    ))
}

/// The conventional frozen core for an element: orbitals below the valence.
///
/// Hydrogen and helium have none. Lithium through neon freeze `1s`. Sodium
/// through argon freeze `1s 2s 2p`. Potassium through zinc freeze the same
/// five (`[Ne]`, ten electrons), leaving `3s 3p` correlated with the valence;
/// gallium through krypton freeze nine (`[Ar]`, eighteen electrons), leaving
/// the `3d` shell correlated.
///
/// The fourth row is ORCA's default (its manual's Table 7.15, the table
/// `qemicore_interop`'s translation reads: ten core electrons for Al–Zn,
/// eighteen for Ga–Kr), chosen so that a translated ORCA deck and a native
/// job freeze the same orbitals there. It is not the largest noble-gas core
/// this rule uses for H–Ar, where ORCA freezes less (nothing for Li and Be,
/// `1s` for Na and Mg). Gaussian's own default past argon differs again (ten
/// for K and Ca and eighteen for Sc–Kr outside the 6-31G families, 28 for
/// Ga–Kr inside them), which the translation writes out as a count.
///
/// Rubidium through radon continue with the same table (re-read 2026-10-25,
/// the rows `qemicore_interop` reads): 18 core electrons for Rb and Sr (9
/// orbitals), 28 for Y–Cd (14), 36 for In–Ba and La–Yb (18), 46 for Lu–Hg
/// (23) and 68 for Tl–Rn (34). These count the **physical** core, including
/// any electrons an effective core potential replaces; a calculation whose
/// heavy atoms carry an ECP takes [`conventional_frozen_core_with_ecp`]
/// instead, which subtracts them.
///
/// # Errors
/// Returns [`QError::Unsupported`] beyond radon, where the element table
/// stops.
pub fn conventional_frozen_core(z: u32) -> Result<usize> {
    match z {
        1..=2 => Ok(0),
        3..=10 => Ok(1),
        11..=30 => Ok(5),
        31..=36 => Ok(9),
        _ => {
            let electrons = table_core_electrons(z).ok_or_else(|| QError::Unsupported {
                what: format!("a conventional frozen core for Z = {z}"),
                hint: Some(
                    "defined here for H-Rn only, where the element table stops; guessing \
                     would silently change the energy"
                        .into(),
                ),
            })?;
            Ok(electrons as usize / 2)
        }
    }
}

/// Core electrons of ORCA's Table 7.15 for Rb–Rn (module docs above), the
/// rows past krypton; `None` elsewhere.
const fn table_core_electrons(z: u32) -> Option<u32> {
    Some(match z {
        37..=38 => 18,
        39..=48 => 28,
        49..=70 => 36,
        71..=80 => 46,
        81..=86 => 68,
        _ => return None,
    })
}

/// The conventional frozen core of an atom whose ECP replaces
/// `ecp_core_electrons` electrons, counted in the calculation's **explicit**
/// orbitals.
///
/// A post-HF frozen core is a statement about the physical atom (ORCA's
/// manual: "If ECPs are used, the number for NewNCore has to include the
/// electrons represented by the ECPs as well"), while the orbitals a valence
/// calculation can freeze are its explicit ones. So, per atom,
///
/// ```text
/// frozen explicit electrons = conventional core − ECP core electrons,
/// ```
///
/// the rule `qemicore_interop`'s translation applies to ORCA decks. With no
/// ECP this is [`conventional_frozen_core`]. Iodine with the def2 ECP (28) is
/// 36 − 28 = 8 electrons, four orbitals (4s 4p); gold with its 60-electron
/// ECP against the table's 46 is not stated by any convention this follows.
///
/// # Errors
/// Returns [`QError::Unsupported`] where [`conventional_frozen_core`] does,
/// where the ECP replaces more electrons than the conventional core (Rb, Sr,
/// Cs, Ba, La and Hf–Hg with the def2 ECP: no source says what is frozen
/// then, and freezing nothing would be a guess), and where the difference
/// is odd (no closed core subshells to freeze).
pub fn conventional_frozen_core_with_ecp(z: u32, ecp_core_electrons: u32) -> Result<usize> {
    let conventional = conventional_frozen_core(z)?;
    if ecp_core_electrons == 0 {
        return Ok(conventional);
    }
    let table = u32::try_from(2 * conventional).map_err(|_| QError::Unsupported {
        what: format!("a conventional frozen core for Z = {z}"),
        hint: None,
    })?;
    match table.checked_sub(ecp_core_electrons) {
        Some(explicit) if explicit.is_multiple_of(2) => Ok(explicit as usize / 2),
        _ => Err(QError::Unsupported {
            what: format!(
                "a conventional frozen core for Z = {z} with an ECP replacing \
                 {ecp_core_electrons} electrons"
            ),
            hint: Some(format!(
                "the conventional core of Z = {z} is {table} electrons; the ECP replaces \
                 more than that (or leaves an odd count), and no convention followed here \
                 says what is frozen then. Give method.frozen_core as an explicit count"
            )),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_core_follows_the_periodic_table() {
        for (z, want) in [
            (1, 0),
            (2, 0),
            (3, 1),
            (6, 1),
            (10, 1),
            (11, 5),
            (18, 5),
            (19, 5),
            (26, 5),
            (30, 5),
            (31, 9),
            (35, 9),
            (36, 9),
        ] {
            assert_eq!(
                conventional_frozen_core(z).expect("in range"),
                want,
                "Z={z}"
            );
        }
        // Rb-Rn: ORCA's Table 7.15 rows, physical core counted.
        for (z, want) in [
            (37, 9),
            (38, 9),
            (39, 14),
            (48, 14),
            (49, 18),
            (53, 18),
            (56, 18),
            (57, 18),
            (70, 18),
            (71, 23),
            (79, 23),
            (80, 23),
            (81, 34),
            (86, 34),
        ] {
            assert_eq!(
                conventional_frozen_core(z).expect("in range"),
                want,
                "Z = {z}"
            );
        }
        for z in [0, 87, 118] {
            assert_eq!(
                conventional_frozen_core(z)
                    .expect_err("outside H-Rn")
                    .code(),
                "UNSUPPORTED"
            );
        }
    }

    /// With an ECP the explicit frozen core is the conventional core less the
    /// ECP's electrons; where the ECP takes more, it is refused, never zero.
    #[test]
    fn the_frozen_core_with_an_ecp_counts_explicit_orbitals() {
        // def2 ECP cores: In-Xe and Tl-Rn leave their outer s and p frozen.
        for (z, ecp, want) in [
            (53, 28, 4),
            (54, 28, 4),
            (49, 28, 4),
            (82, 60, 4),
            (86, 60, 4),
        ] {
            assert_eq!(
                conventional_frozen_core_with_ecp(z, ecp).expect("stated"),
                want,
                "Z = {z}"
            );
        }
        // Y-Cd with a 28-electron ECP: the ECP is the whole conventional core.
        assert_eq!(conventional_frozen_core_with_ecp(47, 28).unwrap(), 0);
        // LANL2DZ Na/Cl/Fe (10-electron cores) against [Ne]: nothing explicit.
        for z in [11, 17, 26] {
            assert_eq!(conventional_frozen_core_with_ecp(z, 10).unwrap(), 0);
        }
        // No ECP: the ordinary count.
        assert_eq!(conventional_frozen_core_with_ecp(35, 0).unwrap(), 9);
        // The ECP replaces more than the conventional core: refused by name.
        for (z, ecp) in [
            (37, 28),
            (38, 28),
            (55, 46),
            (56, 46),
            (57, 46),
            (79, 60),
            (72, 60),
        ] {
            let err = conventional_frozen_core_with_ecp(z, ecp).expect_err("unstated");
            assert_eq!(err.code(), "UNSUPPORTED");
            assert!(err.to_string().contains("explicit count"), "{err}");
        }
    }

    /// A reference with no virtual orbitals has no MP2 correction to compute,
    /// and says so rather than returning zero.
    #[test]
    fn a_reference_with_no_virtuals_is_refused() {
        let c = Matrix::<f64>::identity(2);
        let err = run(
            &Ctx::new(),
            &[0.0; 16],
            &c,
            &[-1.0, -0.5],
            2,
            Mp2Settings::default(),
        )
        .expect_err("no virtuals");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("at least one virtual"), "{err}");
    }

    /// An inverted gap is refused rather than divided by.
    ///
    /// A virtual orbital at or below an occupied one means the reference is not
    /// an aufbau ground state — the SCF found a saddle point, or the occupations
    /// were assigned wrongly. The denominator is then positive or zero, and the
    /// "correlation energy" that comes out is a number with no meaning attached
    /// to it that would still print.
    #[test]
    fn an_inverted_orbital_gap_is_refused() {
        let c = Matrix::<f64>::identity(2);
        let err = run(
            &Ctx::new(),
            &[0.1; 16],
            &c,
            // The virtual lies *below* the occupied orbital.
            &[-0.2, -0.9],
            1,
            Mp2Settings::default(),
        )
        .expect_err("inverted gap");
        assert_eq!(err.code(), "NUMERIC");
        assert!(err.to_string().contains("not a ground state"), "{err}");
    }

    /// The components sum to the total, and both are non-positive.
    ///
    /// MP2's correction is negative term by term: every numerator is a square or
    /// a squared-difference-like quantity and every denominator is negative. A
    /// positive component would mean a sign error that the total might hide.
    #[test]
    fn the_spin_components_are_negative_and_sum_to_the_total() {
        // A two-electron, four-orbital toy with a well-separated gap.
        let nbf: usize = 4;
        let mut eri = vec![0.0; nbf.pow(4)];
        for mu in 0..nbf {
            for nu in 0..nbf {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let (p, q) = (
                            mu.min(nu) * nbf + mu.max(nu),
                            lambda.min(sigma) * nbf + lambda.max(sigma),
                        );
                        eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma] =
                            0.3 / (1.0 + (p.min(q) + p.max(q)) as f64);
                    }
                }
            }
        }
        let mut c = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for p in 0..nbf {
                c.set(mu, p, ((mu * 3 + p * 5) % 7) as f64 / 7.0 - 0.4);
            }
        }
        let energies = [-0.9, -0.7, 0.4, 0.8];
        let out = run(&Ctx::new(), &eri, &c, &energies, 2, Mp2Settings::default()).expect("mp2");

        assert!(out.same_spin <= 0.0, "same spin {}", out.same_spin);
        assert!(
            out.opposite_spin < 0.0,
            "opposite spin {}",
            out.opposite_spin
        );
        assert!(
            (out.correlation - (out.same_spin + out.opposite_spin)).abs() < 1e-15,
            "components must sum to the total"
        );
        // ε_a + ε_b − ε_i − ε_j at its smallest is 0.4 + 0.4 − (−0.7) − (−0.7).
        assert!(
            (out.smallest_denominator - 2.2).abs() < 1e-12,
            "smallest denominator {}",
            out.smallest_denominator
        );
    }

    /// MP2 on the packed integrals the SCF kept is, to the bit, MP2 on the
    /// unpacked array — with and without a frozen core and FNO truncation —
    /// and the SCF kept them packed: the native engine has packed storage.
    #[test]
    fn the_packed_energy_is_bitwise_the_dense_one() {
        use qemicore_basis::BasisSet;
        use qemicore_ints::MdEngine;
        use qemicore_mol::{Atom, Molecule, Point};
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let ctx = Ctx::new();
        let mut settings = qemicore_scf::ScfSettings {
            keep_integrals: true,
            ..qemicore_scf::ScfSettings::default()
        };
        settings.stability.mode = qemicore_scf::stability::StabilityMode::Off;
        let scf =
            qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine::new(), settings).expect("rhf");
        let kept = scf.eri.as_ref().expect("kept integrals");
        assert!(
            kept.as_packed().is_some(),
            "the native SCF keeps packed storage"
        );
        let unpacked = kept
            .as_packed()
            .expect("packed")
            .unpack(&ctx)
            .expect("unpack");
        for mp2 in [
            Mp2Settings::default(),
            Mp2Settings {
                frozen_core: Some(0),
                ..Mp2Settings::default()
            },
            Mp2Settings {
                fno_threshold: Some(1e-4),
                ..Mp2Settings::default()
            },
        ] {
            let (c, e, o) = (&scf.coefficients, &scf.orbital_energies, scf.n_occupied);
            let want = run(&ctx, &unpacked, c, e, o, mp2).expect("dense mp2");
            let got = run_exact(&ctx, kept, c, e, o, mp2).expect("packed mp2");
            for (a, b) in [
                (got.correlation, want.correlation),
                (got.same_spin, want.same_spin),
                (got.opposite_spin, want.opposite_spin),
            ] {
                assert_eq!(a.to_bits(), b.to_bits(), "{a} vs {b}");
            }
        }
        // Nothing above needed the unpacked view of the kept integrals.
        assert!(kept.as_packed().is_some());
    }

    /// Freezing every occupied orbital leaves nothing to correlate.
    #[test]
    fn freezing_everything_gives_no_correlation() {
        let c = Matrix::<f64>::identity(3);
        let out = run(
            &Ctx::new(),
            &[0.2; 81],
            &c,
            &[-0.9, 0.3, 0.7],
            1,
            Mp2Settings {
                fno_threshold: None,
                frozen_core: Some(1),
            },
        )
        .expect("mp2");
        assert!(out.correlation.abs() < f64::EPSILON, "{}", out.correlation);
        assert_eq!(out.frozen_core, 1);
    }

    /// **A sum over no pair has no gap, and is not a small one.** With every
    /// occupied orbital frozen the stored denominator is the placeholder
    /// `0.0`, which is below [`SMALL_GAP`]; the marker says there was no
    /// pair, and `small_gap` answers from the marker. The same orbitals with
    /// nothing frozen have denominators, which are small or not by their own
    /// arithmetic: `2·0.02 + 2·0.02` and `2·0.3 + 2·0.9`.
    #[test]
    fn a_sum_over_no_pair_is_not_a_small_gap() {
        let c = Matrix::<f64>::identity(3);
        let run_with = |energies: [f64; 3], frozen: Option<usize>| {
            let settings = Mp2Settings {
                fno_threshold: None,
                frozen_core: frozen,
            };
            let closed = run(&Ctx::new(), &[0.2; 81], &c, &energies, 1, settings).expect("mp2");
            let reference = Reference {
                coefficients: &c,
                orbital_energies: &energies,
                occupied: 1,
            };
            let open = run_unrestricted(&Ctx::new(), &[0.2; 81], reference, reference, settings)
                .expect("ump2");
            [closed, open]
        };

        for out in run_with([-0.02, 0.02, 0.7], Some(1)) {
            assert!(!out.has_pairs);
            assert_eq!(out.smallest_denominator.to_bits(), 0.0_f64.to_bits());
            assert_eq!(out.correlation.to_bits(), 0.0_f64.to_bits());
            assert!(out.smallest_denominator < SMALL_GAP, "the placeholder");
            assert_eq!(out.small_gap(), None);
        }
        for out in run_with([-0.02, 0.02, 0.7], None) {
            assert!(out.has_pairs);
            let gap = out.small_gap().expect("a small gap is still reported");
            assert!((gap - 0.08).abs() < 1e-15, "{gap}");
            assert_eq!(gap.to_bits(), out.smallest_denominator.to_bits());
        }
        for out in run_with([-0.9, 0.3, 0.7], None) {
            assert!(out.has_pairs);
            assert!((out.smallest_denominator - 2.4).abs() < 1e-15);
            assert_eq!(out.small_gap(), None);
        }
    }

    /// `1 / (1 + p + q)`: symmetric, and not of rank one, so that
    /// `w(0,2)·w(1,3) ≠ w(0,3)·w(1,2)`.
    fn w(p: usize, q: usize) -> f64 {
        1.0 / (1 + p + q) as f64
    }

    /// Integrals `(pq|rs) = w(p,q)·w(r,s)`: the full permutational symmetry
    /// in any index layout.
    fn product_integrals(n: usize) -> Vec<f64> {
        let mut eri = Vec::with_capacity(n * n * n * n);
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri.push(w(p, q) * w(r, s));
                    }
                }
            }
        }
        eri
    }

    /// **One electron has denominators and no pair.** The same-spin sum of a
    /// one-electron reference runs over `i = j`, where `(ia|ib) = (ib|ia)` and
    /// every term is zero, and records `2(ε_a − ε_i)` as it goes. That number
    /// was read as a gap: stretched H2+ in 6-31G at 12 Å warned
    /// `MP2_SMALL_GAP` at `0.088` Ha over a correlation energy of exactly
    /// zero. The stored field keeps the number; the marker and `small_gap`
    /// say there was nothing to correlate. The orbital energies put the
    /// self-pair denominator at `2·0.04`, below [`SMALL_GAP`].
    #[test]
    fn one_electron_has_denominators_and_no_pair() {
        let eri = product_integrals(3);
        let c = Matrix::<f64>::identity(3);
        let energies = [-0.02, 0.02, 0.7];
        let alpha = Reference {
            coefficients: &c,
            orbital_energies: &energies,
            occupied: 1,
        };
        let beta = Reference {
            occupied: 0,
            ..alpha
        };
        let out =
            run_unrestricted(&Ctx::new(), &eri, alpha, beta, Mp2Settings::default()).expect("ump2");
        assert!(!out.has_pairs);
        assert!(
            out.correlation == 0.0 && out.same_spin == 0.0 && out.opposite_spin == 0.0,
            "{out:?}"
        );
        assert!(
            (out.smallest_denominator - 0.08).abs() < 1e-15,
            "the self-pair denominator is still what is stored: {}",
            out.smallest_denominator
        );
        assert_eq!(out.small_gap(), None);
        // The same electron as the β one.
        let out =
            run_unrestricted(&Ctx::new(), &eri, beta, alpha, Mp2Settings::default()).expect("ump2");
        assert!(!out.has_pairs && out.correlation == 0.0);
        assert_eq!(out.small_gap(), None);
    }

    /// **Two electrons of one spin are a pair, once there are two virtuals.**
    /// The single term is written out here, `|⟨01‖23⟩|² / Δ`, and the sum is
    /// held to it; with one virtual the two electrons have nowhere to go and
    /// there is no pair again.
    ///
    /// The last assertion pins a limit and not a wish. The stored denominator
    /// is the least the loops met, and that is a self-pair's (`i = j = 1`,
    /// `a = b = 2`: `2·0.04`), not the pair's own `1.44`; so `small_gap`
    /// reports `0.08` for a sum whose only term has a healthy gap. For any
    /// open shell the stored value is `min(2·gap_α, 2·gap_β, gap_α + gap_β)`.
    /// Leaving the self-pairs out would change stored open-shell values, which
    /// is a decision and not a correction to slip in here.
    #[test]
    fn two_same_spin_electrons_are_a_pair_only_with_two_virtuals() {
        let eri = product_integrals(4);
        let c = Matrix::<f64>::identity(4);
        let energies = [-0.5, -0.03, 0.01, 0.9];
        let alpha = Reference {
            coefficients: &c,
            orbital_energies: &energies,
            occupied: 2,
        };
        let beta = Reference {
            occupied: 0,
            ..alpha
        };
        let out =
            run_unrestricted(&Ctx::new(), &eri, alpha, beta, Mp2Settings::default()).expect("ump2");
        assert!(out.has_pairs);
        let antisymmetrized = w(0, 2) * w(1, 3) - w(0, 3) * w(1, 2);
        let want = antisymmetrized * antisymmetrized / (-0.5 - 0.03 - 0.01 - 0.9);
        assert!(want < -1e-6, "the fixture's pair does not vanish: {want:e}");
        assert!(
            (out.correlation - want).abs() < 1e-15,
            "{:e} vs {want:e}",
            out.correlation
        );
        assert!((out.smallest_denominator - 0.08).abs() < 1e-15);
        assert_eq!(out.small_gap(), Some(out.smallest_denominator));

        // Three occupied, one virtual: `a = b` in every term.
        let crowded = Reference {
            occupied: 3,
            ..alpha
        };
        let out = run_unrestricted(&Ctx::new(), &eri, crowded, beta, Mp2Settings::default())
            .expect("ump2");
        assert!(!out.has_pairs && out.correlation == 0.0);
        assert_eq!(out.small_gap(), None);
    }
}

#[cfg(test)]
mod fitted_tests {
    use super::*;
    use crate::ao2mo::fitted_tests::fixture;
    use qemicore_common::schema::error_term::TermKind;

    /// **Unrestricted MP2 on a closed-shell reference is closed-shell MP2**,
    /// component by component: `E_αα + E_ββ` is the same-spin term and
    /// `E_αβ` the opposite-spin term, on the exact and on the fitted path.
    #[test]
    fn the_unrestricted_energy_reduces_to_the_closed_shell_one() {
        let ctx = Ctx::new();
        let (fitted, dense, c, n) = fixture();
        let energies: Vec<f64> = (0..n)
            .map(|k| {
                if k < 5 {
                    -1.0 + 0.1 * k as f64
                } else {
                    0.4 + 0.2 * k as f64
                }
            })
            .collect();
        let reference = Reference {
            coefficients: &c,
            orbital_energies: &energies,
            occupied: 5,
        };
        for frozen in [None, Some(1)] {
            let settings = Mp2Settings {
                fno_threshold: None,
                frozen_core: frozen,
            };
            let closed = run(&ctx, &dense, &c, &energies, 5, settings).expect("rmp2");
            let open =
                run_unrestricted(&ctx, &dense, reference, reference, settings).expect("ump2");
            for (name, a, b) in [
                ("correlation", closed.correlation, open.correlation),
                ("same spin", closed.same_spin, open.same_spin),
                ("opposite spin", closed.opposite_spin, open.opposite_spin),
                (
                    "smallest denominator",
                    closed.smallest_denominator,
                    open.smallest_denominator,
                ),
            ] {
                assert!(
                    (a - b).abs() < 1e-11,
                    "{name} (frozen {frozen:?}): {a:.12} vs {b:.12}"
                );
            }
            assert_eq!(open.frozen_core, frozen.unwrap_or(0));
            let fitting = Fitting {
                auxiliary: "cc-pVDZ-RIFIT",
                n_atoms: 3,
            };
            let closed_ri =
                run_fitted(&ctx, &fitted, &c, &energies, 5, settings, fitting).expect("ri");
            let open_ri =
                run_unrestricted_fitted(&ctx, &fitted, reference, reference, settings, fitting)
                    .expect("ri-ump2");
            assert!((closed_ri.correlation - open_ri.correlation).abs() < 1e-11);
            assert!(open_ri.fitting.is_some());
        }
    }

    /// **RI-MP2 is the MP2 energy of the fitted Hamiltonian**: run the exact
    /// path on the reconstructed fitted integrals and the fitted path on the
    /// tensor, and every component agrees to rounding. The fit is reported and
    /// the budget gains exactly one term for it.
    #[test]
    fn the_fitted_energy_is_the_exact_energy_of_the_fitted_hamiltonian() {
        let ctx = Ctx::new();
        let (fitted, dense, c, n) = fixture();
        // Occupied well below virtual, with a spread so the denominators vary.
        let energies: Vec<f64> = (0..n)
            .map(|k| {
                if k < 5 {
                    -1.0 + 0.1 * k as f64
                } else {
                    0.4 + 0.2 * k as f64
                }
            })
            .collect();
        let exact = run(&ctx, &dense, &c, &energies, 5, Mp2Settings::default()).expect("dense");
        let fitting = Fitting {
            auxiliary: "cc-pVDZ-RIFIT",
            n_atoms: 3,
        };
        let ri = run_fitted(
            &ctx,
            &fitted,
            &c,
            &energies,
            5,
            Mp2Settings::default(),
            fitting,
        )
        .expect("fitted");
        assert!(exact.correlation.abs() > 1e-3, "trivial fixture");
        for (name, a, b) in [
            ("correlation", exact.correlation, ri.correlation),
            ("same spin", exact.same_spin, ri.same_spin),
            ("opposite spin", exact.opposite_spin, ri.opposite_spin),
        ] {
            assert!((a - b).abs() < 1e-11, "{name}: {a:.12} vs {b:.12}");
        }
        assert_eq!(
            ri.smallest_denominator.to_bits(),
            exact.smallest_denominator.to_bits()
        );
        let info = ri.fitting.as_ref().expect("fit reported");
        assert_eq!(info.auxiliary, "cc-pVDZ-RIFIT");
        assert_eq!(
            (info.retained, info.offered),
            (fitted.naux, fitted.naux_offered)
        );
        assert_eq!(
            info.error_estimate.to_bits(),
            (RI_ERROR_PER_ATOM * 3.0).to_bits()
        );
        let factorization: Vec<_> = ri
            .budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Factorization)
            .collect();
        assert_eq!(factorization.len(), 1);
        assert_eq!(factorization[0].basis, ConfidenceBasis::Heuristic);
        assert!(exact.fitting.is_none());
        assert!(
            exact
                .budget
                .terms
                .iter()
                .all(|t| t.kind != TermKind::Factorization)
        );
    }
}
