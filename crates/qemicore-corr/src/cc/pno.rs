//! PNO-LCCSD(T): local coupled cluster in pair natural orbitals.
//!
//! The method is [`domain`]: projected-atomic-orbital domains, dipole pair
//! screening, sparse maps in projected equations evaluated pair by pair,
//! and optionally domain-local density fitting, from three-index factors.
//! [`extrapolation`] continues two such calculations to the complete pair
//! natural orbital space with the published factor. This module holds what
//! they share: the settings and thresholds ([`PnoSettings`], [`Preset`]),
//! the localisation of the occupied orbitals ([`Localization`]), pair
//! natural orbital spaces, the triples kernels ([`Triples`]) and the
//! heuristic fractions of the truncation account.
//!
//! A model of the same equations on dense four-index integrals and on
//! global factors, solved through the common virtual basis at canonical
//! `o²v⁴` cost, stood here as the entry point: it recorded no saving in
//! time or memory over canonical CCSD(T) and was removed 2026-11-18.
//!
//! # The model
//!
//! 1. **Localise** the correlated occupied orbitals ([`Localization`]);
//!    frozen-core orbitals are left as supplied. The supplied reference must
//!    be closed-shell Hartree–Fock with canonical virtual orbitals.
//! 2. **Pair classes.** A pair `i ≠ j` whose semicanonical MP2 energy is
//!    smaller in magnitude than `T_CutPairs` is *weak*: it gets no
//!    coupled-cluster amplitudes and contributes its local MP2 energy.
//!    Diagonal pairs are always strong.
//! 3. **Pair natural orbitals** for each strong pair from its semicanonical
//!    amplitudes, kept at occupation `≥ T_CutPNO` and made semicanonical;
//!    singles spaces for each orbital from its diagonal pair at the tighter
//!    threshold `singles_scale · T_CutPNO`.
//! 4. **Local MP2, twice**: with the strong pairs in their natural orbitals
//!    and without that truncation. The difference is the **PNO
//!    incompleteness correction** `ΔE_PNO`, exact at second order.
//! 5. **Projected CCSD** over the strong pairs, started from the local MP2
//!    amplitudes.
//! 6. **Triples** ([`Triples`]): the canonical expression on the
//!    back-rotated amplitudes, `(T0)` in triple natural orbitals, or `(T1)`:
//!    the same spaces with the occupied Fock coupling between triples solved
//!    iteratively, which is canonical `(T)` again at zero thresholds in any
//!    occupied orbitals.
//!
//! [`domain`] states where each step is evaluated, what its domains add and
//! the energy it returns. No term of the CCSD equations is neglected beyond
//! the stated thresholds and sparse-map rules, and at zero thresholds the
//! result is canonical CCSD(T), which is tested against the canonical
//! factorised implementation.
//!
//! # Two limits worth knowing
//!
//! *`T_CutPNO → 0⁺` is not `T_CutPNO = 0`.* A natural orbital whose
//! occupation is exactly zero — symmetry does this, and Pipek–Mezey orbitals
//! keep the symmetry that Foster–Boys orbitals break — is dropped by every
//! positive threshold, yet the coupled equations do populate it, because the
//! occupations come from *semicanonical* amplitudes that leave out the
//! coupling between pairs. `ΔE_PNO` sees the same directions at second order
//! and recovers most of what they carry. Only a threshold of exactly zero
//! keeps everything.
//!
//! *Core pairs converge slowly.* Their natural orbitals are compact and their
//! occupations small, so a threshold that is ample for valence pairs truncates
//! them hard. No tighter core threshold is applied here; correlate the core
//! only with a tighter `T_CutPNO`, or freeze it.
//!
//! # Determinism
//!
//! Pairs and triples are evaluated one per task and collected in index
//! order; every sum over them is serial.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::CANONICAL_TOLERANCE;
use super::ccsd::{self, Iteration};
use super::system::Shape;

pub mod domain;
pub mod extrapolation;
mod localize;
mod spaces;
mod triples;

pub use localize::{
    FLAT_PAIR, LOCALIZATION_TOLERANCE, Localization, LocalizationReport, MAX_LOCALIZATION_SWEEPS,
};

/// Default ratio of the singles threshold to `T_CutPNO`.
///
/// Singles are few and cheap and their truncation error is not corrected at
/// second order, so they are given a much larger space than the doubles of
/// the same orbital. A native choice.
pub const SINGLES_PNO_SCALE: f64 = 0.03;

/// Default occupation threshold for triple natural orbitals. A native choice.
pub const DEFAULT_CUT_TNO: f64 = 1e-9;

/// Fraction of `|ΔE_PNO|` budgeted as the pair-natural-orbital error that
/// remains in a coupled-cluster energy *after* `ΔE_PNO` has been added.
///
/// A heuristic, labelled as one. `ΔE_PNO` is the truncation error of MP2, not
/// of CCSD; the two differ because coupled-cluster pair energies are not MP2
/// pair energies. Budgeting the whole correction says the corrected energy is
/// trusted no further than the size of what was corrected.
pub const PNO_RESIDUAL_FRACTION: f64 = 1.0;

/// Fraction of the weak pairs' MP2 energy budgeted as the error of treating
/// them at second order.
///
/// A heuristic, labelled as one: for well-separated pairs MP2 and CCSD pair
/// energies differ by a fraction of themselves, and the weak pairs' share of
/// the triples is missing altogether.
pub const WEAK_PAIR_FRACTION: f64 = 1.0;

/// Factor on the relative doubles truncation, `(|ΔE_PNO| + |E_weak|) /
/// |E_MP2|`, budgeted as the relative error the truncated amplitudes cause in
/// the triples correction. A heuristic, labelled as one.
pub const TRIPLES_TRUNCATION_FACTOR: f64 = 10.0;

/// Fraction of the `(T0)` correction budgeted for the neglect of the
/// off-diagonal occupied Fock elements and the truncation to triple natural
/// orbitals. A heuristic, labelled as one; zero is budgeted when the occupied
/// orbitals are canonical and the threshold is zero, where `(T0)` is `(T)`.
pub const T0_ERROR_FRACTION: f64 = 0.15;

/// Fraction of the `(T1)` correction budgeted for the truncation to triple
/// natural orbitals at a positive `T_CutTNO`. A heuristic, labelled as one,
/// uncalibrated: the occupied coupling `(T0)` neglects is solved in `(T1)`,
/// so what remains is the truncation of the spaces and the projection of the
/// amplitudes into them. Measured against canonical `(T)` of the same
/// truncated amplitudes at the Normal thresholds and `T_CutTNO = 1e-7`, on
/// the domain path: `3e-4` of the correction for water/6-31G, `1.1` and
/// `1.4 %` for (H2)4 and (H2)6/6-31G, where the triples with a weak pair are
/// also left out. The fraction is several times the largest of these.
pub const TNO_TRUNCATION_FRACTION: f64 = 0.05;

/// How the perturbative triples are evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Triples {
    /// No triples: the result is PNO-LCCSD.
    None,
    /// The canonical `(T)` expression on the projected amplitudes rotated
    /// back to the supplied occupied orbitals, which must be canonical. Exact
    /// in the zero-threshold limit; canonical `o³v⁴` cost.
    Canonical,
    /// `(T0)`: semicanonical triples in triple natural orbitals of the
    /// localised orbitals, neglecting the off-diagonal occupied Fock
    /// elements. What a reduced-scaling implementation computes; approximate
    /// even at zero thresholds unless the occupied orbitals are canonical.
    SemicanonicalTno,
    /// `(T1)`: the triple natural orbitals of [`Self::SemicanonicalTno`],
    /// with the off-diagonal occupied Fock elements coupling the triples
    /// solved iteratively, the energy functional then evaluated on the
    /// solved amplitudes. Equal to canonical `(T)` at zero thresholds
    /// whatever the localisation; holds every triple's amplitudes at once.
    IterativeTno,
}

/// Named threshold sets.
///
/// `T_CutPNO` and `T_CutPairs` take the values Liakos, Sparta, Kesharwani,
/// Martin and Neese published for the settings of the same names. Nothing
/// else about those settings is reproduced: `T_CutPairs` acts here on a
/// semicanonical pair energy, not a multipole estimate, and the domain
/// thresholds are [`domain`]'s own ([`domain::DomainSettings::preset`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// `T_CutPNO = 1e-6`, `T_CutPairs = 1e-3`.
    Loose,
    /// `T_CutPNO = 3.33e-7`, `T_CutPairs = 1e-4`.
    Normal,
    /// `T_CutPNO = 1e-7`, `T_CutPairs = 1e-5`.
    Tight,
}

/// Settings for a PNO-LCCSD(T) calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PnoSettings {
    /// Occupied orbitals to exclude from the correlation treatment, lowest
    /// first, or `None` for all-electron.
    pub frozen_core: Option<usize>,
    /// `T_CutPNO`: smallest occupation of a pair natural orbital that is
    /// kept. Zero keeps the whole virtual space for every pair.
    pub cut_pno: f64,
    /// `T_CutPairs`: smallest magnitude, in Hartree, of a pair's
    /// semicanonical MP2 energy for it to be treated by coupled cluster. Zero
    /// makes every pair strong.
    pub cut_pairs: f64,
    /// `T_CutTNO`: smallest occupation of a triple natural orbital that is
    /// kept. Read only by [`Triples::SemicanonicalTno`] and
    /// [`Triples::IterativeTno`].
    pub cut_tno: f64,
    /// The singles spaces are the diagonal-pair natural orbitals with
    /// occupation at least `singles_scale · cut_pno`.
    pub singles_scale: f64,
    /// How the triples are evaluated.
    pub triples: Triples,
    /// Largest change in an energy between successive iterations at
    /// convergence, in Hartree; used by local MP2 and by CCSD.
    pub energy_tolerance: f64,
    /// Largest Euclidean norm of a projected residual at convergence, in
    /// Hartree; used by local MP2 and by CCSD.
    pub residual_tolerance: f64,
    /// Amplitude updates allowed, for each solver, before it is declared
    /// unconverged.
    pub max_iterations: u32,
    /// Amplitude vectors DIIS extrapolates over; `0` or `1` switches the
    /// extrapolation off.
    pub diis_space: usize,
}

impl PnoSettings {
    /// The named threshold set, with every other setting at its default.
    #[must_use]
    pub fn preset(preset: Preset) -> Self {
        let (cut_pno, cut_pairs) = match preset {
            Preset::Loose => (1e-6, 1e-3),
            Preset::Normal => (3.33e-7, 1e-4),
            Preset::Tight => (1e-7, 1e-5),
        };
        Self {
            frozen_core: None,
            cut_pno,
            cut_pairs,
            cut_tno: DEFAULT_CUT_TNO,
            singles_scale: SINGLES_PNO_SCALE,
            triples: Triples::Canonical,
            energy_tolerance: 1e-9,
            residual_tolerance: 1e-7,
            max_iterations: 100,
            diis_space: 8,
        }
    }

    /// Every threshold zero: the canonical limit, in which the result is
    /// canonical CCSD(T) whatever the localisation.
    #[must_use]
    pub fn untruncated() -> Self {
        Self {
            cut_pno: 0.0,
            cut_pairs: 0.0,
            cut_tno: 0.0,
            ..Self::preset(Preset::Tight)
        }
    }

    /// The tolerances the `(T1)` iteration reads: the same energy and
    /// residual tolerances, update count and extrapolation space as the
    /// doubles.
    fn triples_tolerances(&self) -> triples::iterative::Tolerances {
        triples::iterative::Tolerances {
            energy: self.energy_tolerance,
            residual: self.residual_tolerance,
            max_iterations: self.max_iterations,
            diis_space: self.diis_space,
        }
    }

    fn convergence(&self) -> Convergence {
        Convergence {
            energy_tolerance: self.energy_tolerance,
            residual_tolerance: self.residual_tolerance,
            max_iterations: self.max_iterations,
            diis_space: self.diis_space,
        }
    }
}

impl Default for PnoSettings {
    fn default() -> Self {
        Self::preset(Preset::Normal)
    }
}

/// Whether a statement about truncation error was computed or assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Evidence {
    /// Computed exactly: the quantity it describes has no remaining error
    /// from this source beyond convergence.
    Exact,
    /// The observed change of the energy between two threshold settings.
    Measured,
    /// Physically motivated, uncalibrated, and not a bound.
    Heuristic,
}

/// What the triples evaluation produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriplesReport {
    /// How it was evaluated; never [`Triples::None`].
    pub mode: Triples,
    /// The correction, in Hartree.
    pub correction: f64,
    /// Occupied triples `i ≤ j ≤ k` evaluated.
    pub evaluated: usize,
    /// Triples left out because one of their pairs is weak. Always zero for
    /// [`Triples::Canonical`], which works in delocalised orbitals and has no
    /// pair structure to screen by.
    pub skipped: usize,
    /// Smallest, largest and mean triple-natural-orbital space; the virtual
    /// space itself for [`Triples::Canonical`].
    pub spaces: (usize, usize, f64),
    /// Largest off-diagonal occupied Fock element, in Hartree: what `(T0)`
    /// neglects. Reported for every mode; it enters only the semicanonical
    /// one.
    pub neglected_fock: f64,
    /// For [`Triples::IterativeTno`], `(T0)` in the same triple natural
    /// orbitals — the first iterate — so that `correction − semicanonical`
    /// is what the occupied coupling adds; `None` otherwise.
    pub semicanonical: Option<f64>,
    /// Updates of the `(T1)` amplitudes; zero for the other modes.
    pub iterations: u32,
}

/// Convergence settings shared by the two iterative solvers.
#[derive(Debug, Clone, Copy)]
struct Convergence {
    energy_tolerance: f64,
    residual_tolerance: f64,
    max_iterations: u32,
    diis_space: usize,
}

impl Convergence {
    fn met(self, record: Iteration) -> bool {
        record.energy_change.abs() <= self.energy_tolerance
            && record.residual_norm <= self.residual_tolerance
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Refuse an iteration whose energy or residual is not finite.
fn check_finite(ctx: &Ctx, what: &str, record: Iteration) -> Result<()> {
    if record.correlation.is_finite() && record.residual_norm.is_finite() {
        return Ok(());
    }
    Err(QError::Numeric {
        operation: "pno".into(),
        message: format!(
            "the {what} equations diverged at iteration {} at {}: the energy or the residual \
             is not finite",
            record.iteration,
            ctx.scope()
        ),
    })
}

/// The error for equations that did not converge, carrying the history.
fn not_converged(ctx: &Ctx, what: &str, convergence: Convergence, history: &[Iteration]) -> QError {
    let mut message = format!(
        "the {what} equations did not converge in {} iterations at {} (energy tolerance {:e} \
         Eh, residual tolerance {:e} Eh); iteration, correlation energy, energy change, \
         residual norm:",
        convergence.max_iterations,
        ctx.scope(),
        convergence.energy_tolerance,
        convergence.residual_tolerance
    );
    for step in history {
        // Writing to a String cannot fail.
        let _ = write!(
            message,
            " [{} {:.12} {:.3e} {:.3e}]",
            step.iteration, step.correlation, step.energy_change, step.residual_norm
        );
    }
    QError::Numeric {
        operation: "pno".into(),
        message,
    }
}

fn check_settings(settings: &PnoSettings) -> Result<()> {
    for (field, value) in [
        ("corr.pno.cut_pno", settings.cut_pno),
        ("corr.pno.cut_pairs", settings.cut_pairs),
        ("corr.pno.cut_tno", settings.cut_tno),
    ] {
        if !(value.is_finite() && (0.0..1.0).contains(&value)) {
            return Err(invalid(
                field,
                format!("a truncation threshold lies in [0, 1); got {value:e}"),
            ));
        }
    }
    if !(settings.singles_scale > 0.0 && settings.singles_scale <= 1.0) {
        return Err(invalid(
            "corr.pno.singles_scale",
            format!(
                "the singles threshold is a fraction of T_CutPNO in (0, 1]; got {:e}",
                settings.singles_scale
            ),
        ));
    }
    for (field, value) in [
        ("corr.pno.energy_tolerance", settings.energy_tolerance),
        ("corr.pno.residual_tolerance", settings.residual_tolerance),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                field,
                format!("a convergence tolerance is a positive finite number; got {value:e}"),
            ));
        }
    }
    if settings.max_iterations == 0 {
        return Err(invalid(
            "corr.pno.max_iterations",
            "at least one amplitude update is needed".into(),
        ));
    }
    if settings.diis_space > ccsd::MAX_DIIS_SPACE {
        return Err(invalid(
            "corr.pno.diis_space",
            format!(
                "{} DIIS vectors requested; the ceiling is {}",
                settings.diis_space,
                ccsd::MAX_DIIS_SPACE
            ),
        ));
    }
    Ok(())
}

/// The supplied orbitals with the correlated occupied columns rotated.
fn localised_orbitals(
    ctx: &Ctx,
    supplied: &Matrix<f64>,
    overlap: &Matrix<f64>,
    localization: &Localization<'_>,
    shape: &Shape,
) -> Result<(Matrix<f64>, LocalizationReport)> {
    let (nbf, o) = (shape.nbf, shape.o);
    let mut columns = Vec::with_capacity(nbf * o);
    for p in shape.frozen..shape.occupied {
        columns.extend_from_slice(supplied.column(p));
    }
    let occupied = Matrix::from_col_major(nbf, o, columns)?;
    let report = localize::localise(ctx, localization, overlap, &occupied)?;
    let mut coefficients = supplied.clone();
    for i in 0..o {
        for mu in 0..nbf {
            let mut acc = 0.0;
            for k in 0..o {
                acc += occupied.get(mu, k) * report.rotation[k * o + i];
            }
            coefficients.set(mu, shape.frozen + i, acc);
        }
    }
    Ok((coefficients, report))
}

/// What the triples account adds for the approximations of the mode itself:
/// for `(T0)` [`T0_ERROR_FRACTION`] of the correction unless the occupied
/// orbitals are canonical and `T_CutTNO` is zero, for `(T1)`
/// [`TNO_TRUNCATION_FRACTION`] at a positive `T_CutTNO`; nothing for the
/// canonical expression. Appends the reason to `note`.
fn triples_mode_uncertainty(t: &TriplesReport, cut_tno: f64, note: &mut String) -> f64 {
    let exact_t0 = t.neglected_fock <= CANONICAL_TOLERANCE && cut_tno == 0.0;
    match t.mode {
        Triples::SemicanonicalTno if !exact_t0 => {
            // Writing to a String cannot fail.
            let _ = write!(
                note,
                "; plus {T0_ERROR_FRACTION} of the correction for the neglected occupied Fock \
                 coupling (largest element {:.3e} Eh) and the triple natural orbital \
                 truncation at {cut_tno:e}",
                t.neglected_fock
            );
            T0_ERROR_FRACTION * t.correction.abs()
        }
        Triples::IterativeTno if cut_tno > 0.0 => {
            let _ = write!(
                note,
                "; plus {TNO_TRUNCATION_FRACTION} of the correction for the triple natural \
                 orbital truncation at {cut_tno:e} (the occupied Fock coupling is solved, not \
                 neglected)"
            );
            TNO_TRUNCATION_FRACTION * t.correction.abs()
        }
        _ => 0.0,
    }
}
