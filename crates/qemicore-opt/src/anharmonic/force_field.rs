//! Cubic and quartic force constants by finite differences of the gradient.
//!
//! # The scheme, and exactly what it delivers
//!
//! The caller supplies the same closure [`crate::hessian::build`] takes — an
//! energy and an analytic gradient at a geometry — and this module displaces
//! the reference structure along its normal modes. With `g_k = ∂V/∂q_k` the
//! gradient projected on mode `k` and `δ` the step in dimensionless normal
//! coordinates:
//!
//! - **One mode displaced**, at `±δ` and `±2δ` along each mode `i` (`4M`
//!   gradients):
//!   - `[g_k(δ) + g_k(−δ) − 2g_k(0)] / δ² = φ_iik`
//!   - `[g_k(2δ) − 2g_k(δ) + 2g_k(−δ) − g_k(−2δ)] / 2δ³ = φ_iiik`
//!   - `[8(g_k(δ) − g_k(−δ)) − (g_k(2δ) − g_k(−2δ))] / 12δ = φ_ik`, the
//!     harmonic constant, used only as a check (below).
//! - **Two modes displaced**, at `(±δ, ±δ)` along each pair `i < j`
//!   (`2M(M−1)` gradients), writing `g(s_i s_j)`:
//!   - `[g_k(++) − g_k(+−) − g_k(−+) + g_k(−−)] / 4δ² = φ_ijk`
//!   - `[g_k(++) − g_k(+−) + g_k(−+) − g_k(−−) − 2(g_k(δ_j) − g_k(−δ_j))] / 2δ³
//!     = φ_iijk`, and the same with `i` and `j` exchanged for `φ_jjik`.
//!
//! Every formula has a leading error of `O(δ²)`, except the harmonic check,
//! which is `O(δ⁴)`.
//!
//! That is **all cubic constants** and **every quartic constant with at most
//! three distinct indices** — `φ_iiii`, `φ_iiij`, `φ_iijj`, `φ_iijk` — the set
//! usually called the quartic force field (QFF), from
//! `1 + 4M + 2M(M−1) = 2M² + 2M + 1` gradients
//! ([`gradient_evaluations`]).
//!
//! A quartic constant `φ_ijkl` with **four** distinct indices is a third
//! mixed difference of the gradient and needs three modes displaced at once.
//! On request ([`Settings::four_mode_quartic`]) each triple `i < j < k` is
//! displaced to the eight corners `(±δ, ±δ, ±δ)`:
//!
//! - **Three modes displaced** (`8·C(M,3)` gradients,
//!   [`four_mode_evaluations`]), writing `s` for the signs:
//!   - `Σ_s s_i s_j s_k g_l(s) / 8δ³ = φ_ijkl` for every `l` outside the
//!     triple. Only terms odd in all three displacements survive the signed
//!     sum, so the leading error is `O(δ²)` as for the others; each constant
//!     is reached from its four triples, and their spread joins
//!     [`ForceField::quartic_asymmetry`].
//!
//! The triples are not used for the constants with a repeated index, which
//! keep exactly the routes and bits they have without them. Without the
//! request, or for `M < 4` where no such constant exists, the result records
//! how many unique constants are left undetermined
//! ([`QuarticForceField::omitted_four_mode_quartic`]) and carries
//! [`OmittedTerm::FourModeQuartic`]; everything downstream treats them as
//! zero and repeats the label. The request is refused above
//! [`MAX_FOUR_MODE_MODES`] modes.
//!
//! # Three measures that need no reference
//!
//! - **Index-permutation symmetry.** `φ_ijk` is reached by up to three routes
//!   that share no displaced geometry (`φ_iij` from mode `i` displaced twice
//!   and from the pair `(i, j)`; a fully off-diagonal constant from each of
//!   its three pairs), and every quartic constant but `φ_iiii` by two. Mixed
//!   partials commute, so the spread between routes is error.
//!   [`ForceField::cubic_asymmetry`] and [`ForceField::quartic_asymmetry`]
//!   report the largest spread *before* the routes are averaged — both
//!   round-off and truncation contribute, exactly as for
//!   [`crate::hessian::Hessian::asymmetry`], and a symmetric bias would leave
//!   it zero, so it is a diagnostic and not a bound.
//! - **Step sensitivity.** `φ_iik` is evaluated at `δ` and again at `2δ` from
//!   gradients already computed. For an `O(δ²)` formula the difference is
//!   three times the truncation error of the reported value
//!   ([`ForceField::step_sensitivity`]).
//! - **The harmonic check.** The fourth-order first difference recovers
//!   `φ_ik`, which must be `ω_i δ_ik` if the normal modes handed in really are
//!   the normal modes of the surface the closure describes. A Hessian from a
//!   different method, basis or geometry shows up here
//!   ([`ForceField::harmonic_residual`]) and above
//!   [`Settings::max_harmonic_residual`] the run is refused, because every
//!   consumer assumes the quadratic form is diagonal.
//!
//! # Frame, and what "normal coordinate" means here
//!
//! Displacements are along the vibrational modes of [`crate::vibrations`],
//! which are orthogonal to mass-weighted translations and infinitesimal
//! rotations — the Eckart conditions to first order — and each displaced
//! gradient is projected back on the *reference* modes. These are rectilinear
//! normal coordinates. The curvature of the true internal coordinates is not
//! a separate correction here: it is simply part of the cubic and quartic
//! constants, which is the standard definition and the one the Watson
//! Hamiltonian is written in. What that Hamiltonian then needs in addition,
//! and this family omits, is the vibrational angular momentum term
//! ([`OmittedTerm`]).
//!
//! Linear polyatomic molecules are refused by name: their degenerate bends
//! carry vibrational angular momentum that the nonlinear-molecule Hamiltonian
//! of [`super::watson`] does not represent. A diatomic has one mode and none,
//! and is accepted.
//!
//! # Parallelism
//!
//! Displacements are independent. They are evaluated on the caller's rayon
//! pool, each writing its own projected gradient into an indexed slot, and
//! the constants are assembled serially afterwards in a fixed order — so the
//! result is bitwise identical for any thread count.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::{MAX_MODES, OmittedTerm, invalid, numeric, unsupported};
use crate::vibrations::Vibrations;

/// Default step, in dimensionless normal coordinates.
///
/// A unit of `q` is the classical turning point of the zero-point level, so
/// `0.05` is a twentieth of the natural length of each mode: about `0.01`
/// bohr for an O–H stretch. The third difference divides the gradient's
/// noise by `2δ³`, and the truncation error grows as `δ²`. For an analytic
/// gradient good to `1e-9` Hartree/bohr the noise half is of order `0.1`
/// cm⁻¹ at this step; `tests/anharmonic_force_field.rs` measures the
/// truncation half on a Morse oscillator shaped like H–F, where every
/// constant is known in closed form, at `0.1`–`0.2` cm⁻¹ on constants of
/// hundreds to thousands. The two balance near this value.
pub const DEFAULT_STEP: f64 = 0.05;

/// Smallest step accepted. Below it the third difference of a double-precision
/// gradient is round-off.
pub const MIN_STEP: f64 = 1e-3;

/// Largest step accepted. The stencil reaches `2δ`, and beyond one unit of
/// `q` that is outside the region a quartic expansion describes.
pub const MAX_STEP: f64 = 0.5;

/// Default ceiling on the largest Cartesian gradient component at the
/// reference geometry, in Hartree/bohr.
///
/// The value [`crate::rfo::MAX_FORCE`] accepts as converged. Away from a
/// stationary point the expansion has a linear term no consumer here carries.
pub const DEFAULT_MAX_GRADIENT: f64 = 4.5e-4;

/// Default ceiling on [`ForceField::harmonic_residual`], in cm⁻¹.
pub const DEFAULT_MAX_HARMONIC_RESIDUAL: f64 = 5.0;

/// Most modes for which [`Settings::four_mode_quartic`] is accepted.
///
/// The triples cost `8·C(M,3)` gradients beyond the `2M² + 2M + 1` of the
/// quartic force field: 1760 more at twelve modes, against 313, where the
/// cost is still of the order of the rest; at [`MAX_MODES`] it would be
/// 333 312. The ceiling keeps the request what it was added as — cheap for
/// small molecules.
pub const MAX_FOUR_MODE_MODES: usize = 12;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Step in dimensionless normal coordinates, within
    /// [`MIN_STEP`]`..=`[`MAX_STEP`].
    pub step: f64,
    /// Largest Cartesian gradient component tolerated at the reference
    /// geometry, in Hartree/bohr.
    pub max_gradient: f64,
    /// Largest disagreement tolerated between the differenced harmonic
    /// constants and the supplied frequencies, in cm⁻¹.
    pub max_harmonic_residual: f64,
    /// Evaluate displaced gradients on the rayon pool. Serial evaluation gives
    /// the same bits; this exists for closures whose memory use makes
    /// concurrent evaluations unaffordable.
    pub parallel: bool,
    /// Also determine the quartic constants with four distinct indices, from
    /// [`four_mode_evaluations`] further gradients. Off by default; refused
    /// above [`MAX_FOUR_MODE_MODES`] modes.
    pub four_mode_quartic: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step: DEFAULT_STEP,
            max_gradient: DEFAULT_MAX_GRADIENT,
            max_harmonic_residual: DEFAULT_MAX_HARMONIC_RESIDUAL,
            parallel: true,
            four_mode_quartic: false,
        }
    }
}

/// Harmonic frequencies with cubic and quartic force constants, in cm⁻¹ and
/// dimensionless normal coordinates.
///
/// Constants are stored once per unordered index set; [`Self::cubic`] and
/// [`Self::quartic`] accept the indices in any order. A constant that was
/// never set is zero.
#[derive(Debug, Clone, PartialEq)]
pub struct QuarticForceField {
    harmonic: Vec<f64>,
    cubic: BTreeMap<[usize; 3], f64>,
    quartic: BTreeMap<[usize; 4], f64>,
    omitted_four_mode_quartic: usize,
}

impl QuarticForceField {
    /// A force field from typed constants.
    ///
    /// `harmonic` holds `ω_i`; `cubic` and `quartic` list each constant once,
    /// with its indices in any order. All values are in cm⁻¹.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no modes or more than
    /// [`MAX_MODES`], a non-positive or non-finite frequency, an index out of
    /// range, a non-finite constant, or the same constant listed twice.
    pub fn new(
        harmonic: &[f64],
        cubic: &[([usize; 3], f64)],
        quartic: &[([usize; 4], f64)],
    ) -> Result<Self> {
        let modes = harmonic.len();
        if modes == 0 || modes > MAX_MODES {
            return Err(invalid(
                "force_field.harmonic",
                format!("expected 1..={MAX_MODES} modes, got {modes}"),
            ));
        }
        if harmonic.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(invalid(
                "force_field.harmonic",
                "every harmonic wavenumber must be positive and finite",
            ));
        }
        let mut field = Self {
            harmonic: harmonic.to_vec(),
            cubic: BTreeMap::new(),
            quartic: BTreeMap::new(),
            omitted_four_mode_quartic: 0,
        };
        for (indices, value) in cubic {
            let mut key = *indices;
            key.sort_unstable();
            field.check_constant(&key, *value)?;
            if field.cubic.insert(key, *value).is_some() {
                return Err(invalid(
                    "force_field.cubic",
                    format!("constant {key:?} is listed more than once"),
                ));
            }
        }
        for (indices, value) in quartic {
            let mut key = *indices;
            key.sort_unstable();
            field.check_constant(&key, *value)?;
            if field.quartic.insert(key, *value).is_some() {
                return Err(invalid(
                    "force_field.quartic",
                    format!("constant {key:?} is listed more than once"),
                ));
            }
        }
        Ok(field)
    }

    fn check_constant(&self, key: &[usize], value: f64) -> Result<()> {
        if key.iter().any(|i| *i >= self.harmonic.len()) {
            return Err(invalid(
                "force_field",
                format!(
                    "constant {key:?} names a mode outside 0..{}",
                    self.harmonic.len()
                ),
            ));
        }
        if !value.is_finite() {
            return Err(invalid(
                "force_field",
                format!("constant {key:?} is not finite"),
            ));
        }
        Ok(())
    }

    /// Number of modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.harmonic.len()
    }

    /// Harmonic wavenumbers `ω_i`, in cm⁻¹.
    #[must_use]
    pub fn harmonic(&self) -> &[f64] {
        &self.harmonic
    }

    /// `φ_ijk` in cm⁻¹, indices in any order.
    #[must_use]
    pub fn cubic(&self, i: usize, j: usize, k: usize) -> f64 {
        let mut key = [i, j, k];
        key.sort_unstable();
        self.cubic.get(&key).copied().unwrap_or(0.0)
    }

    /// `φ_ijkl` in cm⁻¹, indices in any order.
    ///
    /// Zero for a constant that was not determined; see
    /// [`Self::omitted_four_mode_quartic`].
    #[must_use]
    pub fn quartic(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        let mut key = [i, j, k, l];
        key.sort_unstable();
        self.quartic.get(&key).copied().unwrap_or(0.0)
    }

    /// The unique cubic constants, indices ascending, in lexicographic order.
    pub fn cubic_terms(&self) -> impl Iterator<Item = ([usize; 3], f64)> + '_ {
        self.cubic.iter().map(|(key, value)| (*key, *value))
    }

    /// The unique quartic constants, indices ascending, in lexicographic order.
    pub fn quartic_terms(&self) -> impl Iterator<Item = ([usize; 4], f64)> + '_ {
        self.quartic.iter().map(|(key, value)| (*key, *value))
    }

    /// How many unique quartic constants with four distinct indices were left
    /// undetermined by the scheme that produced this field: `C(M, 4)` from
    /// [`run`] when `M ≥ 4`, zero for a typed field.
    #[must_use]
    pub fn omitted_four_mode_quartic(&self) -> usize {
        self.omitted_four_mode_quartic
    }

    /// A field from already-validated parts, for the assemblers of this
    /// family.
    pub(super) fn from_parts(
        harmonic: Vec<f64>,
        cubic: BTreeMap<[usize; 3], f64>,
        quartic: BTreeMap<[usize; 4], f64>,
        omitted_four_mode_quartic: usize,
    ) -> Self {
        Self {
            harmonic,
            cubic,
            quartic,
            omitted_four_mode_quartic,
        }
    }

    /// The field over `modes` only (old indices, in the new order): every
    /// constant whose indices all lie in the subset, renumbered.
    ///
    /// This is the potential of the other modes frozen at their reference
    /// value, not an effective potential with them averaged out.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for an empty subset, an index
    /// out of range or repeated.
    pub fn restricted(&self, modes: &[usize]) -> Result<Self> {
        let mut position = vec![usize::MAX; self.harmonic.len()];
        for (new, old) in modes.iter().enumerate() {
            if *old >= self.harmonic.len() || position[*old] != usize::MAX {
                return Err(invalid(
                    "force_field.restricted",
                    "modes must be distinct and in range",
                ));
            }
            position[*old] = new;
        }
        if modes.is_empty() {
            return Err(invalid(
                "force_field.restricted",
                "expected at least one mode",
            ));
        }
        let map = |key: &[usize]| -> Option<Vec<usize>> {
            let mut out: Vec<usize> = key
                .iter()
                .map(|i| (position[*i] != usize::MAX).then_some(position[*i]))
                .collect::<Option<_>>()?;
            out.sort_unstable();
            Some(out)
        };
        let cubic = self
            .cubic
            .iter()
            .filter_map(|(k, v)| map(k).map(|m| ([m[0], m[1], m[2]], *v)))
            .collect();
        let quartic = self
            .quartic
            .iter()
            .filter_map(|(k, v)| map(k).map(|m| ([m[0], m[1], m[2], m[3]], *v)))
            .collect();
        let omitted = if self.omitted_four_mode_quartic > 0 {
            four_distinct(modes.len())
        } else {
            0
        };
        Ok(Self {
            harmonic: modes.iter().map(|old| self.harmonic[*old]).collect(),
            cubic,
            quartic,
            omitted_four_mode_quartic: omitted,
        })
    }
}

/// A differenced force field and the measures of how well it was differenced.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceField {
    /// The constants, averaged over their independent routes.
    pub constants: QuarticForceField,
    /// Step used, in dimensionless normal coordinates.
    pub step: f64,
    /// Gradient evaluations performed: `2M² + 2M + 1`, plus
    /// [`four_mode_evaluations`] when the four-mode constants were asked for.
    pub evaluations: usize,
    /// `∂V/∂q_i` at the reference geometry, in cm⁻¹. Zero at a stationary
    /// point; consumers ignore it, so it is reported.
    pub reference_gradient: Vec<f64>,
    /// Largest Cartesian gradient component at the reference, in Hartree/bohr.
    pub max_cartesian_gradient: f64,
    /// Largest `|φ_ik − ω_i δ_ik|` between the fourth-order differenced
    /// harmonic constants and the supplied frequencies, in cm⁻¹.
    pub harmonic_residual: f64,
    /// Largest spread between independent routes to one cubic constant, in
    /// cm⁻¹, before averaging. Round-off and truncation both contribute; it is
    /// a diagnostic, not a bound.
    pub cubic_asymmetry: f64,
    /// The same for quartic constants.
    pub quartic_asymmetry: f64,
    /// Largest `|φ_iik(2δ) − φ_iik(δ)|`, in cm⁻¹: three times the leading
    /// truncation error of the reported semi-diagonal cubic constants.
    pub step_sensitivity: f64,
    /// What the expansion does not contain.
    pub omitted: Vec<OmittedTerm>,
}

/// Gradient evaluations [`run`] performs for `modes` modes: `2M² + 2M + 1`.
///
/// `None` on overflow.
#[must_use]
pub fn gradient_evaluations(modes: usize) -> Option<usize> {
    modes
        .checked_mul(modes)?
        .checked_add(modes)?
        .checked_mul(2)?
        .checked_add(1)
}

/// Further gradient evaluations [`run`] performs for `modes` modes when
/// [`Settings::four_mode_quartic`] is set: `8·C(M,3)` for `M ≥ 4`, and none
/// below, where no constant has four distinct indices.
///
/// `None` on overflow.
#[must_use]
pub fn four_mode_evaluations(modes: usize) -> Option<usize> {
    if modes < 4 {
        return Some(0);
    }
    let pairs = modes.checked_mul(modes - 1)? / 2;
    let triples = pairs.checked_mul(modes - 2)? / 3;
    triples.checked_mul(8)
}

/// Difference the gradient along the normal modes of `vibrations`.
///
/// `mol` is the stationary geometry `vibrations` was computed at, and
/// `energy_gradient` is the closure [`crate::hessian::build`] takes, with the
/// same contract — it rebuilds everything that depends on the geometry — and
/// must additionally be `Sync`, because displacements are evaluated
/// concurrently unless [`Settings::parallel`] is off.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for a step outside
///   [`MIN_STEP`]`..=`[`MAX_STEP`], invalid thresholds, four-mode constants
///   asked of more than [`MAX_FOUR_MODE_MODES`] modes, imaginary modes, modes
///   that do not belong to `mol`, more than [`MAX_MODES`] modes, a reference
///   gradient above [`Settings::max_gradient`], a harmonic residual above
///   [`Settings::max_harmonic_residual`], or a gradient of the wrong length.
/// - [`qemicore_common::QError::Unsupported`] for a linear polyatomic.
/// - [`qemicore_common::QError::Numeric`] for a non-finite energy, gradient
///   or constant.
/// - [`qemicore_common::QError::MemoryExceeded`] and
///   [`qemicore_common::QError::Cancelled`] from the context, and whatever the
///   closure returns; with several failing displacements the one with the
///   lowest index among those that ran is reported.
pub fn run<F>(
    ctx: &Ctx,
    mol: &Molecule,
    vibrations: &Vibrations,
    settings: &Settings,
    energy_gradient: F,
) -> Result<ForceField>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)> + Sync,
{
    ctx.check_cancelled()?;
    let frame = Frame::new(mol, vibrations, settings)?;
    let modes = frame.modes();
    let triples = settings.four_mode_quartic && modes >= 4;
    if triples && modes > MAX_FOUR_MODE_MODES {
        return Err(invalid(
            "force_field.four_mode_quartic",
            format!(
                "{modes} modes exceed the {MAX_FOUR_MODE_MODES} for which the four-mode \
                 constants are computed ({} further gradients)",
                four_mode_evaluations(modes).unwrap_or(usize::MAX)
            ),
        ));
    }
    let evaluations = gradient_evaluations(modes)
        .zip(four_mode_evaluations(modes))
        .and_then(|(base, extra)| base.checked_add(if triples { extra } else { 0 }))
        .ok_or_else(|| {
            invalid(
                "force_field",
                "the gradient-evaluation count overflows the address space",
            )
        })?;
    let _memory = Reservation::new(ctx, workspace_bytes_with(modes, triples)?)?;
    let stage = ctx.stage("anharmonic_force_field");
    let ctx = &*stage;

    // The reference first and alone: a non-stationary geometry is refused
    // after one gradient instead of after all of them.
    let reference = frame.evaluate(ctx, &[], &energy_gradient)?;
    if reference.max_cartesian > settings.max_gradient {
        return Err(invalid(
            "force_field.geometry",
            format!(
                "the largest gradient component at the reference geometry is {:.3e} Ha/bohr, \
                 above the {:.1e} allowed: a force-constant expansion is defined at a \
                 stationary point; optimize first",
                reference.max_cartesian, settings.max_gradient
            ),
        ));
    }

    let stencil = Stencil::new(modes, settings.step, triples);
    let gradients = frame.evaluate_all(
        ctx,
        &stencil.displacements(),
        settings.parallel,
        &energy_gradient,
    )?;
    let assembled = stencil.assemble(&reference.projected, &gradients)?;
    let mut harmonic_residual = 0.0_f64;
    for (i, row) in assembled.harmonic.iter().enumerate() {
        for (k, value) in row.iter().enumerate() {
            let expected = if i == k { frame.wavenumbers[i] } else { 0.0 };
            harmonic_residual = harmonic_residual.max((value - expected).abs());
        }
    }
    if harmonic_residual > settings.max_harmonic_residual {
        return Err(invalid(
            "force_field.vibrations",
            format!(
                "differencing the supplied gradient along the supplied modes gives harmonic \
                 constants {harmonic_residual:.3} cm⁻¹ away from the supplied frequencies, \
                 above the {:.3} allowed: the normal modes are not the normal modes of this \
                 surface (different method, basis or geometry?)",
                settings.max_harmonic_residual
            ),
        ));
    }

    let omitted_four_mode_quartic = if triples { 0 } else { four_distinct(modes) };
    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    if omitted_four_mode_quartic > 0 {
        omitted.push(OmittedTerm::FourModeQuartic);
    }
    omitted.sort_unstable();
    Ok(ForceField {
        constants: QuarticForceField {
            harmonic: frame.wavenumbers.clone(),
            cubic: assembled.cubic,
            quartic: assembled.quartic,
            omitted_four_mode_quartic,
        },
        step: settings.step,
        evaluations,
        reference_gradient: reference.projected,
        max_cartesian_gradient: reference.max_cartesian,
        harmonic_residual,
        cubic_asymmetry: assembled.cubic_asymmetry,
        quartic_asymmetry: assembled.quartic_asymmetry,
        step_sensitivity: assembled.step_sensitivity,
        omitted,
    })
}

/// Bytes [`run`] admits before evaluating anything: every projected gradient,
/// and the route tables the constants are assembled in.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] on overflow.
pub fn workspace_bytes(modes: usize) -> Result<u64> {
    workspace_bytes_with(modes, false)
}

/// Bytes [`run`] admits when the four-mode constants are, or are not, asked
/// for: [`workspace_bytes`] with the triples' gradients and their routes.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] on overflow.
pub fn workspace_bytes_with(modes: usize, four_mode_quartic: bool) -> Result<u64> {
    let overflow = || invalid("force_field", "workspace size overflows");
    let m = u64::try_from(modes).map_err(|_| overflow())?;
    let extra = if four_mode_quartic {
        four_mode_evaluations(modes)
    } else {
        Some(0)
    };
    let evaluations = gradient_evaluations(modes)
        .zip(extra)
        .and_then(|(base, extra)| base.checked_add(extra))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(overflow)?;
    // Four routes for each of ~M⁴/24 four-mode constants, with their keys.
    let four = if four_mode_quartic {
        m.checked_mul(m)
            .and_then(|n| n.checked_mul(m))
            .and_then(|n| n.checked_mul(m))
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(overflow)?
    } else {
        0
    };
    // Projected gradients; then up to three routes for each of ~M³/6 cubic and
    // two for each of ~M³/2 quartic constants, with their index keys.
    let gradients = evaluations.checked_mul(m).and_then(|n| n.checked_mul(8));
    let tables = m
        .checked_mul(m)
        .and_then(|n| n.checked_mul(m))
        .and_then(|n| n.checked_mul(160));
    gradients
        .zip(tables)
        .and_then(|(a, b)| a.checked_add(b))
        .and_then(|n| n.checked_add(four))
        .ok_or_else(overflow)
}

/// `C(M, 4)`: unique quartic constants with four distinct indices.
pub(super) fn four_distinct(modes: usize) -> usize {
    if modes < 4 {
        return 0;
    }
    // MAX_MODES bounds this far below overflow.
    modes * (modes - 1) / 2 * (modes - 2) / 3 * (modes - 3) / 4
}

/// One evaluated geometry.
struct Evaluated {
    /// `∂V/∂q_k`, in cm⁻¹.
    projected: Vec<f64>,
    /// Largest Cartesian gradient component, in Hartree/bohr.
    max_cartesian: f64,
}

/// The reference geometry and the Cartesian direction of each unit of `q_i`.
pub(super) struct Frame<'a> {
    mol: &'a Molecule,
    pub(super) wavenumbers: Vec<f64>,
    /// `d_i / √(μ_i ω_i)`: bohr per unit of dimensionless `q_i`.
    directions: Vec<Vec<[f64; 3]>>,
}

impl<'a> Frame<'a> {
    pub(super) fn new(
        mol: &'a Molecule,
        vibrations: &Vibrations,
        settings: &Settings,
    ) -> Result<Self> {
        mol.validate()?;
        if !settings.step.is_finite() || !(MIN_STEP..=MAX_STEP).contains(&settings.step) {
            return Err(invalid(
                "force_field.step",
                format!(
                    "expected a step in {MIN_STEP}..={MAX_STEP} dimensionless normal-coordinate \
                     units, got {}",
                    settings.step
                ),
            ));
        }
        for (name, value) in [
            ("force_field.max_gradient", settings.max_gradient),
            (
                "force_field.max_harmonic_residual",
                settings.max_harmonic_residual,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid(name, "expected a non-negative finite threshold"));
            }
        }
        let atoms = mol.len();
        let modes = vibrations.normal_modes.len();
        if vibrations.imaginary > 0 || vibrations.wavenumbers.iter().any(|w| *w <= 0.0) {
            return Err(invalid(
                "force_field.vibrations",
                format!(
                    "{} imaginary or zero-frequency mode(s): the dimensionless normal coordinate \
                     of a mode with no restoring force is undefined, and an expansion about a \
                     saddle point is not a vibrational force field",
                    vibrations.wavenumbers.iter().filter(|w| **w <= 0.0).count()
                ),
            ));
        }
        if modes == 0 || vibrations.wavenumbers.len() != modes {
            return Err(invalid(
                "force_field.vibrations",
                "expected at least one mode and one wavenumber per mode",
            ));
        }
        if modes > MAX_MODES {
            return Err(invalid(
                "force_field.vibrations",
                format!(
                    "{modes} modes exceed the ceiling of {MAX_MODES} ({} gradients)",
                    gradient_evaluations(MAX_MODES).unwrap_or(usize::MAX)
                ),
            ));
        }
        if atoms >= 3 && modes + 5 == 3 * atoms {
            return Err(unsupported(
                "anharmonic force field of a linear polyatomic molecule",
                "degenerate bending modes carry vibrational angular momentum that the \
                 nonlinear-molecule Watson Hamiltonian of this family does not represent",
            ));
        }
        let expected = if atoms == 2 {
            1
        } else {
            (3 * atoms).saturating_sub(6)
        };
        if atoms < 2 || modes != expected {
            return Err(invalid(
                "force_field.vibrations",
                format!(
                    "{modes} modes do not belong to a {atoms}-atom molecule (expected {expected}); \
                     a force field over a subset of modes is not supported"
                ),
            ));
        }
        let mut directions = Vec::with_capacity(modes);
        for (mode, wavenumber) in vibrations.normal_modes.iter().zip(&vibrations.wavenumbers) {
            let scale = (mode.reduced_mass * wavenumber / WAVENUMBERS_PER_HARTREE).sqrt();
            if mode.displacements.len() != atoms
                || !wavenumber.is_finite()
                || !scale.is_finite()
                || scale <= 0.0
                || mode.displacements.iter().flatten().any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "force_field.vibrations",
                    "every mode needs one finite displacement per atom, a positive reduced mass \
                     and a finite wavenumber",
                ));
            }
            directions.push(
                mode.displacements
                    .iter()
                    .map(|d| [d[0] / scale, d[1] / scale, d[2] / scale])
                    .collect(),
            );
        }
        Ok(Self {
            mol,
            wavenumbers: vibrations.wavenumbers.clone(),
            directions,
        })
    }

    pub(super) fn modes(&self) -> usize {
        self.directions.len()
    }

    /// The geometry at `q = Σ amplitude · e_mode`.
    pub(super) fn displaced(&self, displacement: &[(usize, f64)]) -> Result<Molecule> {
        let mut atoms = Vec::with_capacity(self.mol.len());
        for (index, source) in self.mol.atoms.iter().enumerate() {
            let mut position = [source.position.x, source.position.y, source.position.z];
            for (mode, amplitude) in displacement {
                for (axis, value) in position.iter_mut().enumerate() {
                    *value += amplitude * self.directions[*mode][index][axis];
                }
            }
            atoms.push(Atom {
                z: source.z,
                position: Point::bohr(position[0], position[1], position[2]),
            });
        }
        Molecule::new(atoms, self.mol.charge, self.mol.multiplicity)
    }

    /// `∂V/∂q_k` in cm⁻¹ from a Cartesian gradient in Hartree/bohr.
    pub(super) fn project(&self, gradient: &[[f64; 3]]) -> Vec<f64> {
        self.directions
            .iter()
            .map(|direction| {
                let mut sum = 0.0;
                for (g, d) in gradient.iter().zip(direction) {
                    sum += g[0] * d[0] + g[1] * d[1] + g[2] * d[2];
                }
                sum * WAVENUMBERS_PER_HARTREE
            })
            .collect()
    }

    /// The gradient at `q = Σ amplitude · e_mode`, projected on every mode.
    fn evaluate<F>(
        &self,
        ctx: &Ctx,
        displacement: &[(usize, f64)],
        energy_gradient: &F,
    ) -> Result<Evaluated>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    {
        ctx.check_cancelled()?;
        let displaced = self.displaced(displacement)?;
        let (energy, gradient) = energy_gradient(ctx, &displaced)?;
        ctx.check_cancelled()?;
        if gradient.len() != self.mol.len() {
            return Err(invalid(
                "gradient",
                format!(
                    "the energy-and-gradient closure returned {} triples for {} atoms",
                    gradient.len(),
                    self.mol.len()
                ),
            ));
        }
        if !energy.is_finite() || gradient.iter().flatten().any(|g| !g.is_finite()) {
            return Err(numeric(
                "anharmonic force field",
                "the closure returned a non-finite energy or gradient",
            ));
        }
        let max_cartesian = gradient
            .iter()
            .flatten()
            .fold(0.0_f64, |largest, g| largest.max(g.abs()));
        let projected = self.project(&gradient);
        Ok(Evaluated {
            projected,
            max_cartesian,
        })
    }

    /// The projected gradient at every displacement, in the order given.
    ///
    /// Each task writes its own slot; nothing is combined across tasks, so
    /// the output does not depend on how many threads ran them. After a
    /// failure the tasks not yet started are skipped, and the failure with
    /// the lowest index is the one returned.
    fn evaluate_all<F>(
        &self,
        ctx: &Ctx,
        tasks: &[Vec<(usize, f64)>],
        parallel: bool,
        energy_gradient: &F,
    ) -> Result<Vec<Vec<f64>>>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)> + Sync,
    {
        let failed = AtomicBool::new(false);
        let evaluate = |task: &Vec<(usize, f64)>| -> Option<Result<Vec<f64>>> {
            if failed.load(Ordering::Relaxed) {
                return None;
            }
            let outcome = self
                .evaluate(ctx, task, energy_gradient)
                .map(|point| point.projected);
            if outcome.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            Some(outcome)
        };
        let outcomes: Vec<Option<Result<Vec<f64>>>> = if parallel {
            tasks.par_iter().map(evaluate).collect()
        } else {
            tasks.iter().map(evaluate).collect()
        };
        let mut gradients = Vec::with_capacity(outcomes.len());
        let mut skipped = false;
        for outcome in outcomes {
            match outcome {
                Some(Ok(gradient)) => gradients.push(gradient),
                Some(Err(error)) => return Err(error),
                None => skipped = true,
            }
        }
        ctx.check_cancelled()?;
        if skipped {
            return Err(qemicore_common::QError::Internal {
                location: "anharmonic::force_field::run".into(),
                message: "a displacement was skipped without a recorded failure".into(),
            });
        }
        Ok(gradients)
    }
}

/// Which displaced geometries exist, where each sits in the indexed output,
/// and how the constants are combined from them.
struct Stencil {
    modes: usize,
    step: f64,
    /// Whether the triples of the four-mode constants are displaced.
    triples: bool,
}

/// Constants assembled from the displaced gradients.
struct Assembled {
    harmonic: Vec<Vec<f64>>,
    cubic: BTreeMap<[usize; 3], f64>,
    quartic: BTreeMap<[usize; 4], f64>,
    cubic_asymmetry: f64,
    quartic_asymmetry: f64,
    step_sensitivity: f64,
}

impl Stencil {
    fn new(modes: usize, step: f64, triples: bool) -> Self {
        Self {
            modes,
            step,
            triples,
        }
    }

    /// The eight sign corners of a triple, in slot order.
    const CORNERS: [[f64; 3]; 8] = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
    ];

    /// Slot of the first corner of triple number `index`, triples numbered
    /// lexicographically.
    fn triple(&self, index: usize) -> usize {
        4 * self.modes + 2 * self.modes * (self.modes - 1) + 8 * index
    }

    /// Slot of mode `i` displaced by `multiples[slot] · δ`.
    fn single(i: usize, slot: usize) -> usize {
        4 * i + slot
    }

    /// Slot of pair `i < j` displaced by `signs[slot] · δ`.
    fn pair(&self, i: usize, j: usize, slot: usize) -> usize {
        // Pairs are numbered row by row: (0,1), (0,2), …, (1,2), …
        let before = i * (2 * self.modes - i - 1) / 2;
        4 * self.modes + 4 * (before + (j - i - 1)) + slot
    }

    /// Every displaced geometry, in slot order. The reference is not here.
    fn displacements(&self) -> Vec<Vec<(usize, f64)>> {
        let d = self.step;
        let mut tasks = Vec::new();
        for i in 0..self.modes {
            for multiple in [1.0, -1.0, 2.0, -2.0] {
                tasks.push(vec![(i, multiple * d)]);
            }
        }
        for i in 0..self.modes {
            for j in (i + 1)..self.modes {
                for (si, sj) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    tasks.push(vec![(i, si * d), (j, sj * d)]);
                }
            }
        }
        if self.triples {
            for [i, j, k] in self.triple_indices() {
                for [si, sj, sk] in Self::CORNERS {
                    tasks.push(vec![(i, si * d), (j, sj * d), (k, sk * d)]);
                }
            }
        }
        tasks
    }

    /// Every triple `i < j < k`, lexicographically.
    fn triple_indices(&self) -> Vec<[usize; 3]> {
        let mut out = Vec::new();
        for i in 0..self.modes {
            for j in (i + 1)..self.modes {
                for k in (j + 1)..self.modes {
                    out.push([i, j, k]);
                }
            }
        }
        out
    }

    fn assemble(&self, reference: &[f64], gradients: &[Vec<f64>]) -> Result<Assembled> {
        let (m, d) = (self.modes, self.step);
        let mut cubic: BTreeMap<[usize; 3], Vec<f64>> = BTreeMap::new();
        let mut quartic: BTreeMap<[usize; 4], Vec<f64>> = BTreeMap::new();
        let mut harmonic = vec![vec![0.0; m]; m];
        let mut step_sensitivity = 0.0_f64;

        for i in 0..m {
            let plus = &gradients[Self::single(i, 0)];
            let minus = &gradients[Self::single(i, 1)];
            let plus2 = &gradients[Self::single(i, 2)];
            let minus2 = &gradients[Self::single(i, 3)];
            for k in 0..m {
                harmonic[i][k] = (8.0 * (plus[k] - minus[k]) - (plus2[k] - minus2[k])) / (12.0 * d);
                let near = (plus[k] + minus[k] - 2.0 * reference[k]) / (d * d);
                let far = (plus2[k] + minus2[k] - 2.0 * reference[k]) / (4.0 * d * d);
                step_sensitivity = step_sensitivity.max((far - near).abs());
                cubic.entry(sorted3([i, i, k])).or_default().push(near);
                let third =
                    (plus2[k] - 2.0 * plus[k] + 2.0 * minus[k] - minus2[k]) / (2.0 * d * d * d);
                quartic
                    .entry(sorted4([i, i, i, k]))
                    .or_default()
                    .push(third);
            }
        }
        for i in 0..m {
            for j in (i + 1)..m {
                let pp = &gradients[self.pair(i, j, 0)];
                let pm = &gradients[self.pair(i, j, 1)];
                let mp = &gradients[self.pair(i, j, 2)];
                let mm = &gradients[self.pair(i, j, 3)];
                let (i_plus, i_minus) = (
                    &gradients[Self::single(i, 0)],
                    &gradients[Self::single(i, 1)],
                );
                let (j_plus, j_minus) = (
                    &gradients[Self::single(j, 0)],
                    &gradients[Self::single(j, 1)],
                );
                for k in 0..m {
                    let mixed = (pp[k] - pm[k] - mp[k] + mm[k]) / (4.0 * d * d);
                    cubic.entry(sorted3([i, j, k])).or_default().push(mixed);
                    // Odd in j, even in i: 4δφ_jk + 2δ³φ_iijk + (2δ³/3)φ_jjjk.
                    let iij = ((pp[k] - pm[k] + mp[k] - mm[k]) - 2.0 * (j_plus[k] - j_minus[k]))
                        / (2.0 * d * d * d);
                    quartic.entry(sorted4([i, i, j, k])).or_default().push(iij);
                    let jji = ((pp[k] + pm[k] - mp[k] - mm[k]) - 2.0 * (i_plus[k] - i_minus[k]))
                        / (2.0 * d * d * d);
                    quartic.entry(sorted4([j, j, i, k])).or_default().push(jji);
                }
            }
        }

        if self.triples {
            for (index, [i, j, k]) in self.triple_indices().into_iter().enumerate() {
                let first = self.triple(index);
                for l in (0..m).filter(|l| ![i, j, k].contains(l)) {
                    let mut sum = 0.0;
                    for (corner, [si, sj, sk]) in Self::CORNERS.iter().enumerate() {
                        sum += si * sj * sk * gradients[first + corner][l];
                    }
                    quartic
                        .entry(sorted4([i, j, k, l]))
                        .or_default()
                        .push(sum / (8.0 * d * d * d));
                }
            }
        }
        let (cubic, cubic_asymmetry) = average(cubic)?;
        let (quartic, quartic_asymmetry) = average(quartic)?;
        if harmonic.iter().flatten().any(|v| !v.is_finite()) || !step_sensitivity.is_finite() {
            return Err(numeric(
                "anharmonic force field",
                "non-finite differenced harmonic constant",
            ));
        }
        Ok(Assembled {
            harmonic,
            cubic,
            quartic,
            cubic_asymmetry,
            quartic_asymmetry,
            step_sensitivity,
        })
    }
}

fn sorted3(mut key: [usize; 3]) -> [usize; 3] {
    key.sort_unstable();
    key
}

fn sorted4(mut key: [usize; 4]) -> [usize; 4] {
    key.sort_unstable();
    key
}

/// Mean of each constant's routes, and the largest spread among them.
pub(super) fn average<K: Ord + Copy>(
    routes: BTreeMap<K, Vec<f64>>,
) -> Result<(BTreeMap<K, f64>, f64)> {
    let mut spread = 0.0_f64;
    let mut out = BTreeMap::new();
    for (key, estimates) in routes {
        let mut sum = 0.0;
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for estimate in &estimates {
            sum += estimate;
            low = low.min(*estimate);
            high = high.max(*estimate);
        }
        let mean = sum / estimates.len() as f64;
        if !mean.is_finite() {
            return Err(numeric(
                "anharmonic force field",
                "non-finite differenced force constant",
            ));
        }
        spread = spread.max(high - low);
        out.insert(key, mean);
    }
    Ok((out, spread))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stencil_numbers_every_geometry_once_and_matches_the_stated_count() {
        for modes in [1, 2, 3, 6, 9] {
            let stencil = Stencil::new(modes, 0.05, false);
            let tasks = stencil.displacements();
            assert_eq!(tasks.len() + 1, gradient_evaluations(modes).unwrap());
            for i in 0..modes {
                for (slot, multiple) in [1.0, -1.0, 2.0, -2.0].into_iter().enumerate() {
                    assert_eq!(tasks[Stencil::single(i, slot)], vec![(i, multiple * 0.05)]);
                }
                for j in (i + 1)..modes {
                    let first = &tasks[stencil.pair(i, j, 0)];
                    assert_eq!(first, &vec![(i, 0.05), (j, 0.05)]);
                    let last = &tasks[stencil.pair(i, j, 3)];
                    assert_eq!(last, &vec![(i, -0.05), (j, -0.05)]);
                }
            }
        }
        assert_eq!(gradient_evaluations(3), Some(25));
        assert_eq!(gradient_evaluations(MAX_MODES), Some(8321));
        assert_eq!(gradient_evaluations(usize::MAX), None);
    }

    #[test]
    fn the_triples_follow_the_pairs_and_number_every_corner_once() {
        for modes in [4, 5, 6] {
            let stencil = Stencil::new(modes, 0.05, true);
            let tasks = stencil.displacements();
            assert_eq!(
                tasks.len() + 1,
                gradient_evaluations(modes).unwrap() + four_mode_evaluations(modes).unwrap()
            );
            for (index, [i, j, k]) in stencil.triple_indices().into_iter().enumerate() {
                let first = stencil.triple(index);
                assert_eq!(tasks[first], vec![(i, 0.05), (j, 0.05), (k, 0.05)]);
                assert_eq!(tasks[first + 7], vec![(i, -0.05), (j, -0.05), (k, -0.05)]);
            }
        }
        assert_eq!(four_mode_evaluations(3), Some(0));
        assert_eq!(four_mode_evaluations(4), Some(32));
        assert_eq!(four_mode_evaluations(6), Some(160));
        assert_eq!(four_mode_evaluations(MAX_FOUR_MODE_MODES), Some(1760));
    }

    #[test]
    fn four_distinct_index_constants_are_counted_as_a_binomial() {
        assert_eq!(four_distinct(3), 0);
        assert_eq!(four_distinct(4), 1);
        assert_eq!(four_distinct(6), 15);
        assert_eq!(four_distinct(MAX_MODES), 635_376);
    }

    #[test]
    fn typed_constants_are_symmetric_in_their_indices_and_validated() {
        let field = QuarticForceField::new(
            &[1000.0, 2000.0],
            &[([1, 0, 0], -40.0)],
            &[([1, 1, 0, 0], 7.0)],
        )
        .unwrap();
        assert_eq!(field.cubic(0, 1, 0).to_bits(), (-40.0_f64).to_bits());
        assert_eq!(field.quartic(0, 1, 0, 1).to_bits(), 7.0_f64.to_bits());
        assert_eq!(field.cubic(1, 1, 1).to_bits(), 0.0_f64.to_bits());
        assert_eq!(field.omitted_four_mode_quartic(), 0);
        assert!(QuarticForceField::new(&[], &[], &[]).is_err());
        assert!(QuarticForceField::new(&[-1.0], &[], &[]).is_err());
        assert!(QuarticForceField::new(&[1.0], &[([0, 0, 1], 1.0)], &[]).is_err());
        assert!(QuarticForceField::new(&[1.0], &[([0, 0, 0], f64::NAN)], &[]).is_err());
        let twice = [([0, 0, 1], 1.0), ([1, 0, 0], 2.0)];
        assert!(QuarticForceField::new(&[1.0, 2.0], &twice, &[]).is_err());
        assert!(QuarticForceField::new(&vec![1.0; MAX_MODES + 1], &[], &[]).is_err());
    }
}
