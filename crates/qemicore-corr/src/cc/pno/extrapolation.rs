//! Two-point extrapolation of PNO-LCCSD(T) to the complete pair natural
//! orbital space.
//!
//! The same calculation is run at two `T_CutPNO` values, a looser `10⁻ˣ` and
//! a tighter `10⁻ʸ`, and the correlation energy is continued past the
//! tighter one,
//!
//! ```text
//! E_CPS = E_X + F · (E_Y − E_X)
//! ```
//!
//! with the empirical factor `F = 1.5` that Altun, Neese and Bistoni
//! recommend for the pairs `X/Y = 5/6` and `6/7` (J. Chem. Theory Comput.
//! 16, 6142 (2020); they find the best factor within `1.5 ± 0.2`). The CCSD
//! part and the triples correction are extrapolated separately with the same
//! factor and summed; the formula is linear, so that is the extrapolation of
//! the total.
//!
//! # What is extrapolated
//!
//! The energies each calculation reports:
//! [`DomainResult::ccsd_correlation`], which already contains the weak and
//! distant pairs and the second-order correction `ΔE_PNO`, and the triples
//! correction. The publication likewise extrapolates final correlation
//! energies that carry its code's second-order correction. The factor was
//! fitted there, to another code's energies at `X/Y = 5/6` and `6/7`;
//! nothing calibrates it for this implementation, whose second-order
//! correction is exact relative to the domains where that one is
//! semicanonical, and the validation recorded on the card is a handful of
//! tiny molecules.
//!
//! # What the two calculations share
//!
//! *As settings:* everything except `T_CutPNO`. `T_CutPairs`, `T_CutTNO`,
//! the frozen core, the triples mode, the convergence settings, `T_CutMKN`
//! (or `T_CutDO`), `T_CutOrth` and `T_CutDistant` are the ones supplied, at
//! both points: the publication requires the two calculations to differ in
//! `T_CutPNO` alone, and a pair that changed class between them would put a
//! step into the difference that the factor knows nothing about. The
//! singles threshold is `singles_scale · T_CutPNO` and follows each point,
//! because it is defined as a fraction of `T_CutPNO`. The `cut_pno` of the
//! supplied settings is not read.
//!
//! *As work:* nothing. The two calculations ([`run`],
//! [`run_local_fit`]) are run one after the other: the domain
//! pipeline owns its preparation. Each is bit for bit the single run at
//! that threshold.
//!
//! # The error statement
//!
//! [`Extrapolation::uncertainty`] is the size of the step taken beyond the
//! tighter calculation, `|E_CPS − E_Y|`, CCSD and triples added in
//! magnitude. It is a heuristic and labelled so: the step is the part of the
//! answer that no calculation produced. The budget is the tighter
//! calculation's own, kept whole — the extrapolation removes none of the
//! truncations it describes except, by assumption, part of the pair natural
//! orbital one — with one active-space term for the step and one numeric
//! term for the convergence residue the linear combination amplifies.
//!
//! # What was measured
//!
//! `F = 1.5` is exact when a third of the truncation error survives each
//! decade of `T_CutPNO`. On the molecules small enough to have a canonical
//! answer in this crate's tests (water, ammonia, hydrogen fluoride in
//! double-ζ bases) less survives — the factor that lands on canonical
//! CCSD(T) is mostly between 1.0 and 1.2 — and the published factor
//! overshoots: the extrapolated energy was closer to canonical than the
//! looser calculation on 14 of 16 points and closer than the tighter one on
//! 4. On such systems the tighter calculation alone is the better number.
//! The regime the factor was fitted for was not reached by any test. Those
//! figures were measured with the dense-integral model of the same
//! equations, without domains; it was removed 2026-11-18.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};

use super::domain::{
    self, DomainCriterion, DomainResult, DomainSettings, FittedReference, LocalData,
};
use super::{Evidence, Localization, PnoSettings, check_settings, invalid};
use crate::cc::ccsd::Iteration;
use crate::cc::factorized as factorised;

/// Default looser threshold, `X = 6`: the first point of the published
/// `6/7` scheme.
pub const DEFAULT_CUT_PNO_LOOSE: f64 = 1e-6;

/// Default tighter threshold, `Y = 7`: the second point of the published
/// `6/7` scheme.
pub const DEFAULT_CUT_PNO_TIGHT: f64 = 1e-7;

/// The published extrapolation factor for thresholds a decade apart, `5/6`
/// and `6/7` (Altun, Neese and Bistoni 2020).
pub const DEFAULT_FACTOR: f64 = 1.5;

/// Largest factor accepted. A native bound, not a published one: at `2` the
/// step beyond the tighter calculation is as large as the change that was
/// measured between the two, and a longer step is no longer supported by
/// the measurement. The published optimum lies within `1.5 ± 0.2`.
pub const MAX_FACTOR: f64 = 2.0;

/// The two thresholds and the factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtrapolationSettings {
    /// The looser `T_CutPNO`, `10⁻ˣ`.
    pub cut_pno_loose: f64,
    /// The tighter `T_CutPNO`, `10⁻ʸ`; strictly below the looser one and
    /// positive.
    pub cut_pno_tight: f64,
    /// `F` in `E_X + F · (E_Y − E_X)`, in `[0, MAX_FACTOR]`. `0` returns the
    /// looser calculation's energies and `1` the tighter one's, bit for bit.
    pub factor: f64,
}

impl Default for ExtrapolationSettings {
    fn default() -> Self {
        Self {
            cut_pno_loose: DEFAULT_CUT_PNO_LOOSE,
            cut_pno_tight: DEFAULT_CUT_PNO_TIGHT,
            factor: DEFAULT_FACTOR,
        }
    }
}

/// The extrapolated energies and what is said about their error.
#[derive(Debug, Clone)]
pub struct Extrapolation {
    /// The extrapolated correlation energy: `ccsd_correlation` plus the
    /// extrapolated triples correction when triples were computed.
    pub correlation: f64,
    /// The extrapolated CCSD correlation energy, from the two calculations'
    /// corrected CCSD energies.
    pub ccsd_correlation: f64,
    /// The extrapolated triples correction; `None` when the calculations
    /// have none.
    pub triples: Option<f64>,
    /// The factor used.
    pub factor: f64,
    /// The thresholds used, looser first.
    pub cut_pno: [f64; 2],
    /// `ccsd_correlation` minus the tighter calculation's: the step the
    /// extrapolation takes in the CCSD energy.
    pub ccsd_step: f64,
    /// The same for the triples correction.
    pub triples_step: Option<f64>,
    /// `|ccsd_step| + |triples_step|`, in Hartree: the heuristic error
    /// indication. Not a bound.
    pub uncertainty: f64,
    /// How `uncertainty` was obtained: always [`Evidence::Heuristic`].
    pub evidence: Evidence,
    /// What was done, in words.
    pub note: String,
    /// Error budget contribution: the tighter calculation's
    /// terms, the step, and the amplified convergence residue.
    pub budget: Budget,
}

/// Two calculations and the extrapolation from them.
#[derive(Debug, Clone)]
pub struct Extrapolated<R> {
    /// The calculation at the looser threshold.
    pub loose: R,
    /// The calculation at the tighter threshold.
    pub tight: R,
    /// The extrapolation.
    pub extrapolation: Extrapolation,
}

/// What the extrapolation reads from one calculation.
pub trait Point {
    /// The corrected CCSD correlation energy.
    fn ccsd_correlation(&self) -> f64;
    /// The triples correction, when one was computed.
    fn triples_correction(&self) -> Option<f64>;
    /// The calculation's budget.
    fn budget(&self) -> &Budget;
    /// Every evaluation of the projected CCSD equations.
    fn history(&self) -> &[Iteration];
}

impl Point for DomainResult {
    fn ccsd_correlation(&self) -> f64 {
        self.ccsd_correlation
    }
    fn triples_correction(&self) -> Option<f64> {
        self.triples.map(|t| t.correction)
    }
    fn budget(&self) -> &Budget {
        &self.budget
    }
    fn history(&self) -> &[Iteration] {
        &self.history
    }
}

/// Refuse thresholds that are not two positive occupations in decreasing
/// order, and a factor outside `[0, MAX_FACTOR]`.
fn check_extrapolation(settings: &ExtrapolationSettings) -> Result<()> {
    for (field, value) in [
        (
            "corr.pno.extrapolation.cut_pno_loose",
            settings.cut_pno_loose,
        ),
        (
            "corr.pno.extrapolation.cut_pno_tight",
            settings.cut_pno_tight,
        ),
    ] {
        if !(value.is_finite() && value > 0.0 && value < 1.0) {
            return Err(invalid(
                field,
                format!(
                    "an extrapolation point is a T_CutPNO in (0, 1); got {value:e}. A threshold \
                     of zero keeps the complete space and leaves nothing to extrapolate: run \
                     the calculation itself at zero"
                ),
            ));
        }
    }
    if settings.cut_pno_tight >= settings.cut_pno_loose {
        return Err(invalid(
            "corr.pno.extrapolation.cut_pno_tight",
            format!(
                "the tighter threshold must lie strictly below the looser one; got loose {:e} \
                 and tight {:e}",
                settings.cut_pno_loose, settings.cut_pno_tight
            ),
        ));
    }
    if !(settings.factor.is_finite() && (0.0..=MAX_FACTOR).contains(&settings.factor)) {
        return Err(invalid(
            "corr.pno.extrapolation.factor",
            format!(
                "the extrapolation factor lies in [0, {MAX_FACTOR}] (published value \
                 {DEFAULT_FACTOR}); got {:e}",
                settings.factor
            ),
        ));
    }
    Ok(())
}

/// `E_X + F · (E_Y − E_X)`, written as `(1 − F) E_X + F E_Y` so that `F = 0`
/// and `F = 1` return `E_X` and `E_Y` bit for bit.
fn continued(loose: f64, tight: f64, factor: f64) -> f64 {
    (1.0 - factor) * loose + factor * tight
}

/// The larger of the last energy change and residual norm of a history.
fn residue(history: &[Iteration]) -> f64 {
    history
        .last()
        .map_or(0.0, |it| it.energy_change.abs().max(it.residual_norm))
}

/// Extrapolate from two finished calculations: `loose` at the looser
/// `T_CutPNO` of `settings`, `tight` at the tighter one, every other setting
/// the same in both. The calculations are not inspected for that; the entry
/// points of this module guarantee it.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for thresholds or a factor out of range,
/// and [`QError::Internal`] when one calculation has a triples correction
/// and the other does not.
pub fn extrapolate<R: Point>(
    settings: &ExtrapolationSettings,
    loose: &R,
    tight: &R,
) -> Result<Extrapolation> {
    check_extrapolation(settings)?;
    let factor = settings.factor;
    let ccsd_correlation = continued(loose.ccsd_correlation(), tight.ccsd_correlation(), factor);
    let ccsd_step = ccsd_correlation - tight.ccsd_correlation();
    let (triples, triples_step) = match (loose.triples_correction(), tight.triples_correction()) {
        (Some(x), Some(y)) => {
            let t = continued(x, y, factor);
            (Some(t), Some(t - y))
        }
        (None, None) => (None, None),
        _ => {
            return Err(QError::Internal {
                location: "corr/cc/pno/extrapolation".into(),
                message: "one of the two calculations has a triples correction and the other \
                          has none"
                    .into(),
            });
        }
    };
    let uncertainty = ccsd_step.abs() + triples_step.map_or(0.0, f64::abs);
    let note = format!(
        "E = E_X + F (E_Y - E_X) with F = {factor} from T_CutPNO = {:e} (X) and {:e} (Y), CCSD \
         and triples separately, every other threshold the same at both points; the step \
         beyond the tighter calculation, {ccsd_step:.3e} Eh in CCSD and {:.3e} Eh in the \
         triples, is kept in magnitude as the uncertainty: a heuristic, not a bound. F = \
         {DEFAULT_FACTOR} is the published empirical factor for thresholds a decade apart \
         (1e-5/1e-6 and 1e-6/1e-7), fitted to another implementation and not calibrated for \
         this one",
        settings.cut_pno_loose,
        settings.cut_pno_tight,
        triples_step.unwrap_or(0.0)
    );
    let mut budget = tight.budget().clone();
    let mut step = ErrorTerm::symmetric(
        TermKind::ActiveSpace,
        uncertainty,
        ConfidenceBasis::Heuristic,
    );
    step.source = Some(format!("complete-PNO-space extrapolation: {note}"));
    budget.push(step);
    // The tighter calculation's own residue is already in its budget once;
    // the combination weighs it by |F| and the looser one's by |1 − F|.
    let amplified = (1.0 - factor).abs() * residue(loose.history())
        + (factor.abs() - 1.0).max(0.0) * residue(tight.history());
    let mut numeric =
        ErrorTerm::symmetric(TermKind::Numeric, amplified, ConfidenceBasis::Heuristic);
    numeric.source = Some(
        "amplitude convergence residue of the two calculations as the extrapolation weighs \
         it, beyond the tighter calculation's own term"
            .into(),
    );
    budget.push(numeric);
    Ok(Extrapolation {
        correlation: ccsd_correlation + triples.unwrap_or(0.0),
        ccsd_correlation,
        triples,
        factor,
        cut_pno: [settings.cut_pno_loose, settings.cut_pno_tight],
        ccsd_step,
        triples_step,
        uncertainty,
        evidence: Evidence::Heuristic,
        note,
        budget,
    })
}

/// `settings` at `cut`.
fn at(settings: &PnoSettings, cut: f64) -> PnoSettings {
    PnoSettings {
        cut_pno: cut,
        ..*settings
    }
}

/// Check the extrapolation and the settings at both of its points.
fn check_points(settings: &PnoSettings, extrapolation: &ExtrapolationSettings) -> Result<()> {
    check_extrapolation(extrapolation)?;
    check_settings(&at(settings, extrapolation.cut_pno_loose))?;
    check_settings(&at(settings, extrapolation.cut_pno_tight))
}

/// The domain settings at `cut`.
fn domain_at(settings: &DomainSettings, cut: f64) -> DomainSettings {
    DomainSettings {
        pno: at(&settings.pno, cut),
        ..*settings
    }
}

/// Domain-based PNO-LCCSD(T) from global factors
/// ([`super::domain::run_with_criterion`]) at two `T_CutPNO` values,
/// extrapolated.
///
/// The two calculations are run one after the other and share no work. The
/// domain, orthogonality, pair and distant-pair thresholds and the criterion
/// are the same at both points, so the orbital domains and the pair classes
/// decided before the natural orbitals are the same; only the pair and
/// singles natural orbital spaces differ.
///
/// # Errors
/// Everything [`super::domain::run_with_criterion`] returns, and
/// [`QError::InvalidInput`] for thresholds that are not two occupations in
/// `(0, 1)` in strictly decreasing order or a factor outside
/// `[0, MAX_FACTOR]`, refused before the first calculation starts.
pub fn run(
    ctx: &Ctx,
    reference: &factorised::Reference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
    extrapolation: &ExtrapolationSettings,
) -> Result<Extrapolated<DomainResult>> {
    ctx.check_cancelled()?;
    check_points(&settings.pno, extrapolation)?;
    let point = |cut: f64| {
        domain::run_with_criterion(
            ctx,
            reference,
            localization,
            local,
            &domain_at(settings, cut),
            criterion,
        )
    };
    let loose = point(extrapolation.cut_pno_loose)?;
    let tight = point(extrapolation.cut_pno_tight)?;
    let extrapolation = extrapolate(extrapolation, &loose, &tight)?;
    Ok(Extrapolated {
        loose,
        tight,
        extrapolation,
    })
}

/// Domain-based PNO-LCCSD(T) with domain-local fitting
/// ([`super::domain::run_local_fit_with_criterion`]) at two `T_CutPNO`
/// values, extrapolated. As [`run`]: two calculations, nothing
/// shared, every threshold but `T_CutPNO` the same.
///
/// # Errors
/// Everything [`super::domain::run_local_fit_with_criterion`] returns —
/// [`super::Triples::Canonical`] among it — and the refusals of
/// [`run`] about the extrapolation, made before the first calculation
/// starts.
pub fn run_local_fit(
    ctx: &Ctx,
    reference: &FittedReference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
    extrapolation: &ExtrapolationSettings,
) -> Result<Extrapolated<DomainResult>> {
    ctx.check_cancelled()?;
    check_points(&settings.pno, extrapolation)?;
    let point = |cut: f64| {
        domain::run_local_fit_with_criterion(
            ctx,
            reference,
            localization,
            local,
            &domain_at(settings, cut),
            criterion,
        )
    };
    let loose = point(extrapolation.cut_pno_loose)?;
    let tight = point(extrapolation.cut_pno_tight)?;
    let extrapolation = extrapolate(extrapolation, &loose, &tight)?;
    Ok(Extrapolated {
        loose,
        tight,
        extrapolation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(loose: f64, tight: f64, factor: f64) -> ExtrapolationSettings {
        ExtrapolationSettings {
            cut_pno_loose: loose,
            cut_pno_tight: tight,
            factor,
        }
    }

    #[test]
    fn pno_extrapolation_defaults_are_the_published_six_seven_scheme() {
        let d = ExtrapolationSettings::default();
        assert_eq!(d.cut_pno_loose.to_bits(), 1e-6_f64.to_bits());
        assert_eq!(d.cut_pno_tight.to_bits(), 1e-7_f64.to_bits());
        assert_eq!(d.factor.to_bits(), 1.5_f64.to_bits());
        check_extrapolation(&d).expect("defaults");
    }

    #[test]
    fn pno_extrapolation_limits_are_bitwise_and_the_published_form_agrees() {
        let pairs = [
            (-0.213_456_789_012_345_6, -0.213_556_789_012_345_1),
            (-3.1e-3, -3.3e-3),
            (-1.0, -1.0 - f64::EPSILON),
            (0.0, -2.5e-7),
        ];
        for (x, y) in pairs {
            assert_eq!(continued(x, y, 0.0).to_bits(), x.to_bits());
            assert_eq!(continued(x, y, 1.0).to_bits(), y.to_bits());
            for f in [0.5, 1.3, 1.5, 1.7, 2.0] {
                let published = x + f * (y - x);
                assert!((continued(x, y, f) - published).abs() <= 4.0 * f64::EPSILON * x.abs());
            }
        }
    }

    #[test]
    fn pno_extrapolation_refuses_nonsense_by_field() {
        let field = |s: ExtrapolationSettings| match check_extrapolation(&s) {
            Err(QError::InvalidInput { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let (loose, tight, factor) = (
            "corr.pno.extrapolation.cut_pno_loose",
            "corr.pno.extrapolation.cut_pno_tight",
            "corr.pno.extrapolation.factor",
        );
        for bad in [0.0, -1e-6, 1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(field(settings(bad, 1e-7, 1.5)), loose, "{bad}");
        }
        for bad in [0.0, -1e-7, f64::NAN] {
            assert_eq!(field(settings(1e-6, bad, 1.5)), tight, "{bad}");
        }
        // Not strictly tighter: equal, and the two swapped.
        assert_eq!(field(settings(1e-6, 1e-6, 1.5)), tight);
        assert_eq!(field(settings(1e-7, 1e-6, 1.5)), tight);
        for bad in [-0.5, 2.000_001, f64::NAN, f64::INFINITY] {
            assert_eq!(field(settings(1e-6, 1e-7, bad)), factor, "{bad}");
        }
        for good in [0.0, 1.0, 1.5, MAX_FACTOR] {
            check_extrapolation(&settings(1e-6, 1e-7, good)).expect("in range");
        }
    }
}
