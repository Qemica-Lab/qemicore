//! Stability analysis: is this converged solution actually a minimum?
//!
//! # The failure this exists to catch
//!
//! SCF convergence proves the gradient vanished. It does not prove the point is
//! a minimum, and a saddle point is stationary too. So a calculation can report
//! a clean residual, a monotone energy, no warnings — and be sitting on a
//! solution that a small orbital rotation would leave for a lower one.
//!
//! Measured here, before this module existed: UHF on water with the O–H bonds
//! stretched converged in a handful of iterations onto an energy matching ROHF
//! to every digit. That match is the tell — UHF had collapsed onto the
//! restricted solution while a spin-polarized solution well below it was
//! available. Nothing in the convergence machinery could see it, and neither
//! could the second-order solver, because nothing had stalled.
//!
//! The exact energies are deliberately not quoted here. They moved when the SAD
//! guess became the default, and a hardcoded number in a doc comment is how
//! documentation starts lying. `tests/tests/stability.rs` pins the current
//! values and fails if they move again.
//!
//! # What is computed
//!
//! The lowest eigenvalue of the orbital Hessian. Negative means a downhill
//! direction exists and the solution is a saddle; the eigenvector is that
//! direction, which makes the diagnosis actionable rather than merely alarming.
//!
//! The Hessian is never built — [`crate::soscf::SecondOrder`] supplies its
//! action on a vector, and a block Davidson solve finds the low end of the
//! spectrum from a few dozen of those products.
//!
//! # What "lowest" is worth
//!
//! A Davidson solve converges on *an* eigenpair, and the residual of that pair
//! says nothing about the others. Following one root from the six softest
//! coordinates, this solver returned `+0.058` Ha, converged, for the spin-flip
//! Hessian of the ethynyl radical (density-fitted UHF/cc-pVDZ), whose lowest
//! eigenvalue is the exact zero of a spin rotation: the root it followed met
//! its tolerance one iteration before the lower one would have surfaced. That
//! was not one case. On 302 molecular Hessians held densely it returned a
//! converged eigenvalue that was not the lowest for ten, in the real class as
//! well as the spin-flip one and over exact integrals as well as fitted.
//!
//! Four things now stand between a solve and that mistake, and
//! [`lowest_mode`] documents each. A problem may supply directions it knows to
//! be soft for a reason its diagonal does not show
//! ([`crate::soscf::SecondOrder::soft_directions`]), and the result is never
//! above the curvature along one. The subspace starts from enough of the
//! softest coordinates to hold a collective mode of a degenerate shell
//! ([`SEED_COORDINATES`]). The lowest root is followed together with
//! [`FOLLOWED_ROOTS`]` - 1` guards and nothing is called converged until the
//! guards are resolved too ([`GUARD_TOLERANCE`]). And a rotation space of at
//! most [`MAX_SUBSPACE`] parameters is not searched at all: every coordinate
//! is a start, so the first Rayleigh-Ritz step is the whole Hessian.
//!
//! None of that is a proof for a larger space. A mode that no start spans,
//! behind four roots the starts resolve at once, is not found: a unit test
//! below pins such an operator. So [`Mode::search`] records what was
//! searched, [`Report::search`] carries the records of an analysis out to the
//! result, and only [`Search::exhaustive`] says the eigenvalue is the lowest
//! there is.
//!
//! The counts and tolerances below were chosen on 302 molecular Hessians held
//! densely, with a port of this solve. Neither the Hessians nor the port are
//! in the repository, so those figures cannot be re-derived from it; what the
//! tree holds is `tests/stability_search.rs`, which holds some twenty
//! molecule, basis and provider cases to their dense spectra and bounds the
//! products spent against the single-root solve this replaced.
//!
//! # Which instabilities
//!
//! | Solution | Probe | Catches |
//! |---|---|---|
//! | RHF | [`crate::soscf::Rhf`] | RHF→RHF: a better closed-shell solution |
//! | RHF | [`crate::soscf::RhfTriplet`] | RHF→UHF: spin symmetry wants to break |
//! | UHF | [`crate::soscf::Uhf`] | UHF→UHF, including spin-breaking directions |
//!
//! Four rotation classes are checked: real, spin, complex and spin-flip (the
//! GHF question). See [`Classes`]. Only a *real* instability can be followed —
//! the other three name solutions outside the space this SCF searches, so they
//! are reported and not repaired.
//!
//! What is still not covered: two-component and relativistic instabilities, and
//! any instability of a DFT solution, because every kernel here is the
//! Hartree–Fock one. The analysis is declined outright when a functional is
//! present rather than answering about a different energy.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::soscf::{Rotation, SecondOrder, axpy, dot, norm, scaled, zeros_like};

/// Eigenvalue below which a solution is called unstable.
///
/// Not zero. The Hessian is computed to the accuracy of the converged density,
/// so a true zero mode lands somewhere near it, and calling every rounding
/// artefact an instability would make the diagnostic useless. `1e-6` Hartree per
/// squared radian is far below any instability worth acting on and far above the
/// noise of a converged SCF.
pub const DEFAULT_THRESHOLD: f64 = 1e-6;

/// Largest Davidson subspace before a restart: room for the starting vectors
/// ([`SEED_COORDINATES`], a completed shell, the dense and supplied vectors)
/// and a few rounds of [`FOLLOWED_ROOTS`] corrections on top of them.
///
/// Also the largest rotation space that is diagonalized instead of searched:
/// at or below it every coordinate is a starting vector, so the first
/// Rayleigh-Ritz step is the whole Hessian and [`Search::exhaustive`] is set.
pub const MAX_SUBSPACE: usize = 48;

/// Most soft directions a problem may supply ([`SecondOrder::soft_directions`]).
///
/// The starting subspace has to fit [`MAX_SUBSPACE`] beside the dense vector
/// and a completed shell of `2 * `[`SEED_COORDINATES`], and every supplied
/// vector is held for the whole solve, so [`workspace_bytes`] counts this
/// many. More are refused, not dropped: a direction the problem named and the
/// solve ignored would break the bound the caller was promised.
pub const MAX_SUPPLIED_STARTS: usize = 8;

/// Roots a solve follows together: the lowest and three guards.
///
/// One root is not enough. The root a single-vector solve follows can meet its
/// tolerance while a lower one is still a small admixture of the subspace, and
/// the usual shape of that trap is a degenerate pair lying just above the true
/// lowest mode in another symmetry block. Following the lowest few together
/// keeps every one of them fed with corrections, and the solve is converged
/// only when the lowest has met its tolerance and the guards theirs
/// ([`GUARD_TOLERANCE`]).
///
/// The count is measured, not derived, with a port of this solve run on 302
/// molecular Hessians held densely: sixteen radicals, triplets and small
/// closed shells as unrestricted determinants in 6-31G, 6-31G* and cc-pVDZ,
/// and ethynyl in cc-pVTZ (real, complex and spin-flip, exact and
/// density-fitted integrals); and restricted AlCl3 and BeCl2 in cc-pVDZ (all
/// four classes, fitted). Over nine tolerances from `1e-2` to `1e-7` and
/// sixteen dense starting vectors each, with no direction supplied, a solve
/// that called itself converged returned an eigenvalue further above the
/// dense lowest than ten times its tolerance in 1234 of 43488 solves
/// following one root, 912 following two, and none following three, four or
/// five. Four leaves one in hand. A degenerate set wider than the guards can
/// still hide a root: this is evidence for the molecules measured, and
/// [`Search`] says so.
///
/// That measurement is not in the repository: the dumped Hessians and the
/// port lived in the session that made it, so the figures here and on
/// [`GUARD_TOLERANCE`], [`SEED_COORDINATES`] and [`lowest_mode`] are a record
/// of why the constants are what they are and cannot be rerun from the tree.
pub const FOLLOWED_ROOTS: usize = 4;

/// Residual at which a guard counts as resolved, in Hartree: the looser of
/// this and the solve's own tolerance.
///
/// The guards are there to give a lower root time to surface, not to be
/// reported, so they are not held to the tolerance of the root that is. Held
/// to it they dominate the cost and, in a dense spectrum, the iteration
/// budget: the fourth root of the triplet Hessian of AlCl3 or BeCl2 has
/// neighbours within `5e-3` Ha, and with every guard at `1e-5` and the
/// six-coordinate start this had then, the solve spent 39 and 40 iterations
/// in cc-pVDZ where the lowest root alone needs twenty and ten, and ran out
/// of the default forty (then; sixty since 2026-11-01) in cc-pVTZ. Measured on the Hessians and starts of
/// the note on [`FOLLOWED_ROOTS`]: no miss with the guards at `1e-3`, at
/// `1e-2`, at `3e-2`, or held to the tolerance itself, which at a tolerance
/// of `1e-5` costs 1.2 times the products and left 5 of the 43488 solves
/// unconverged at forty iterations. So the value is not the edge of anything
/// measured: it is a residual at which a guard is an eigenvector to three
/// figures, and loosening it further buys little. (Measured outside the
/// repository; see the last paragraph on [`FOLLOWED_ROOTS`].)
pub const GUARD_TOLERANCE: f64 = 1e-3;

/// Ritz vectors carried across a restart, lowest first.
const RESTART_VECTORS: usize = 2 * FOLLOWED_ROOTS;

/// Norm below which a normalized candidate, orthogonalized against the
/// subspace, is taken to lie inside it.
const INDEPENDENCE: f64 = 1e-8;

/// Rotation vectors a solve holds at its peak, per rotation parameter.
///
/// The peak is a restart: the full subspace and its images
/// (`2 * `[`MAX_SUBSPACE`]) are still held while the Ritz vectors that replace
/// them and their images are combined (`2 * `[`RESTART_VECTORS`]), beside the
/// followed pairs with their residuals and the corrections waiting to be added
/// (`3 * `[`FOLLOWED_ROOTS`]), the supplied starts
/// ([`MAX_SUPPLIED_STARTS`]), and four more: the diagonal, the dense start,
/// the best direction so far and the partial sum a combination is built in.
const PEAK_VECTORS: usize =
    2 * MAX_SUBSPACE + 2 * RESTART_VECTORS + 3 * FOLLOWED_ROOTS + MAX_SUPPLIED_STARTS + 4;

/// Bytes of rotation vectors a solve over `dimension` parameters holds at its
/// peak, or `None` when that does not fit a `u64`.
///
/// The Hessian-vector products allocate their own scratch on top; that belongs
/// to the problem and is not counted here.
#[must_use]
pub fn workspace_bytes(dimension: usize) -> Option<u64> {
    u64::try_from(dimension)
        .ok()?
        .checked_mul(PEAK_VECTORS as u64)?
        .checked_mul(std::mem::size_of::<f64>() as u64)
}

/// The determinant an analysis examines, as far as its size goes.
///
/// The occupations are electron counts, fixed by charge and multiplicity: a
/// followed instability changes which orbitals are occupied and not how many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Determinant {
    /// A closed shell of `occupied` doubly occupied orbitals.
    Restricted {
        /// Doubly occupied orbitals.
        occupied: usize,
    },
    /// Separate spin orbitals.
    Unrestricted {
        /// Occupied alpha orbitals.
        alpha: usize,
        /// Occupied beta orbitals.
        beta: usize,
    },
    /// Shared orbitals with `alpha - beta` singly occupied.
    RestrictedOpen {
        /// Occupied alpha orbitals: the closed and the open shell.
        alpha: usize,
        /// Occupied beta orbitals: the closed shell.
        beta: usize,
    },
}

impl Determinant {
    /// Spin channels of the operators its analysis builds.
    fn channels(self) -> usize {
        match self {
            Self::Restricted { .. } => 1,
            Self::Unrestricted { .. } | Self::RestrictedOpen { .. } => 2,
        }
    }

    /// Rotation parameters of the largest class `classes` has analysed over
    /// `orbitals` molecular orbitals, or `None` when an occupation exceeds
    /// them or a count overflows.
    ///
    /// The classes are solved one after another, so the largest is the peak.
    /// A closed shell has one occupied-virtual block in every class. An
    /// unrestricted determinant rotates each spin among its own orbitals in
    /// the real and the complex class and into the other spin's virtuals in
    /// the spin-flip one, which is never the smaller. A restricted-open one
    /// has closed-open, closed-virtual and open-virtual blocks, and its
    /// spin-flip class is the unrestricted one on shared orbitals.
    fn parameters(self, orbitals: usize, classes: Classes) -> Option<usize> {
        let pairs = |occupied: usize, other: usize| -> Option<usize> {
            occupied.checked_mul(orbitals.checked_sub(other)?)
        };
        let flip = |alpha: usize, beta: usize| -> Option<usize> {
            pairs(alpha, beta)?.checked_add(pairs(beta, alpha)?)
        };
        match self {
            Self::Restricted { occupied } => pairs(occupied, occupied),
            Self::Unrestricted { alpha, beta } => {
                let own = pairs(alpha, alpha)?.checked_add(pairs(beta, beta)?)?;
                if classes.spin_flip {
                    Some(own.max(flip(alpha, beta)?))
                } else {
                    Some(own)
                }
            }
            Self::RestrictedOpen { alpha, beta } => {
                let open = alpha.checked_sub(beta)?;
                let virtuals = orbitals.checked_sub(alpha)?;
                let own = open
                    .checked_mul(beta)?
                    .checked_add(virtuals.checked_mul(beta)?)?
                    .checked_add(virtuals.checked_mul(open)?)?;
                if classes.spin_flip {
                    Some(own.max(flip(alpha, beta)?))
                } else {
                    Some(own)
                }
            }
        }
    }
}

/// Bytes the analysis of one converged determinant holds at its peak, or
/// `None` when that does not fit a `u64` or the occupation does not fit the
/// orbitals.
///
/// One class at a time: the operator of that class, as its constructor admits
/// it (eight `functions`-square matrices a spin channel), and the rotation
/// vectors of its solve ([`workspace_bytes`]) beside it. A class of at most
/// [`MAX_SUBSPACE`] parameters is diagonalized outright and is admitted on
/// the same quote: its subspace, images and Ritz pairs are a part of the same
/// count of vectors. The largest class `classes` has analysed sets the
/// figure; following an instability repeats the real class and adds nothing.
///
/// `orbitals` is the number of molecular orbitals, at most `functions`. A
/// planner that cannot know the overlap rank before the SCF passes
/// `functions` for both, which no rank exceeds: every class grows with the
/// virtual space.
///
/// The Hessian-vector products build Coulomb and exchange matrices through
/// the integral provider the SCF itself used; that is the provider's and is
/// not counted here.
#[must_use]
pub fn analysis_bytes(
    functions: usize,
    orbitals: usize,
    determinant: Determinant,
    classes: Classes,
) -> Option<u64> {
    let operator = crate::soscf::operator_bytes(functions, determinant.channels()).ok()?;
    workspace_bytes(determinant.parameters(orbitals, classes)?)?.checked_add(operator)
}

/// Refuse an analysis whose peak ([`analysis_bytes`]) does not fit what the
/// context's budget has left.
///
/// The all-electron drivers ([`crate::rhf::run_with`], [`crate::uhf::run_with`],
/// [`crate::rohf::run_with`]) ask this as soon as their preparation returns,
/// before a starting density is built, with the orbitals their orthogonalizer
/// kept, so a run that could not analyse what it converged is refused before
/// it converges it or pays for its guess. Without it each class was
/// admitted only when it was reached, and a later and larger one was refused
/// after the SCF and the earlier classes had been paid for. The routes that
/// share those drivers' iteration under a Hamiltonian of their own (X2C, model
/// potentials, finite bases) do not ask it: their analyses are admitted class
/// by class, as before.
///
/// Admission only, as [`lowest_mode`] admits each solve: nothing is held
/// against the budget afterwards. A quote that cannot be formed is refused
/// outright, so that an unlimited budget does not admit it.
///
/// # Errors
/// [`QError::MemoryExceeded`], carrying the analysis quote as the request.
pub(crate) fn admit_analysis(
    ctx: &Ctx,
    functions: usize,
    orbitals: usize,
    determinant: Determinant,
    classes: Classes,
) -> Result<()> {
    match analysis_bytes(functions, orbitals, determinant, classes) {
        Some(bytes) => ctx.memory().check(bytes),
        None => Err(QError::MemoryExceeded {
            requested_bytes: u64::MAX,
            available_bytes: ctx.memory().limit().saturating_sub(ctx.memory().used()),
        }),
    }
}

/// What to do about an unstable solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StabilityMode {
    /// Do not look.
    Off,
    /// Analyse and report. The default.
    ///
    /// Reporting rather than fixing, because following an instability changes
    /// the answer, and a calculation that silently returns a different solution
    /// than it did yesterday is its own kind of wrong. The warning names the
    /// remedy; taking it is the caller's decision.
    #[default]
    Check,
    /// Analyse, and on an instability rotate along the descent direction and
    /// re-converge, up to [`StabilitySettings::max_follows`] times.
    Follow,
}

/// Stability-analysis controls.
#[derive(Debug, Clone, Copy)]
pub struct StabilitySettings {
    /// Whether and how to act.
    pub mode: StabilityMode,
    /// Eigenvalue below which a solution counts as unstable.
    pub threshold: f64,
    /// Davidson iteration cap.
    pub max_iterations: u32,
    /// Davidson residual tolerance.
    ///
    /// Loose on purpose. The question is the *sign* of the lowest eigenvalue,
    /// not its value, and resolving a clearly negative number to eight digits
    /// spends Fock builds on precision nothing reads.
    pub tolerance: f64,
    /// Which rotation classes to examine.
    pub classes: Classes,
    /// How many times an instability may be followed before giving up.
    pub max_follows: u32,
    /// Rotation applied along the descent direction when following, in radians.
    ///
    /// Large enough to leave the saddle's basin, small enough not to land
    /// somewhere unrelated. The SCF re-converges from there, so this only has to
    /// break the symmetry, not find the answer.
    pub follow_step: f64,
}

impl Default for StabilitySettings {
    fn default() -> Self {
        Self {
            mode: StabilityMode::default(),
            threshold: DEFAULT_THRESHOLD,
            max_iterations: 60,
            tolerance: 1e-5,
            classes: Classes::default(),
            max_follows: 3,
            follow_step: 0.2,
        }
    }
}

/// Which classes of orbital rotation to test.
///
/// All three by default. A solution is only ever "stable with respect to" some
/// class of variation, and quietly checking fewer than the caller assumes is the
/// failure mode this struct exists to prevent — the classes are named in the
/// result so a reader can see what was actually asked.
#[derive(Debug, Clone, Copy)]
pub struct Classes {
    /// Real rotations: does a better solution of the same kind exist?
    pub real: bool,
    /// Imaginary rotations: would complex orbitals lower the energy?
    pub complex: bool,
    /// Spin-flip rotations: would a non-collinear (GHF) solution lower it?
    pub spin_flip: bool,
}

impl Default for Classes {
    fn default() -> Self {
        Self {
            real: true,
            complex: true,
            spin_flip: true,
        }
    }
}

impl Classes {
    /// Only real rotations — the cheapest useful setting.
    #[must_use]
    pub fn real_only() -> Self {
        Self {
            real: true,
            complex: false,
            spin_flip: false,
        }
    }
}

/// What stability analysis concluded about a converged solution.
#[derive(Debug, Clone, Copy)]
pub struct Report {
    /// Lowest eigenvalue among rotations the method can itself express.
    ///
    /// `+∞` when there are no such rotations — a full orbital space has nothing
    /// to vary, so the solution is stable for the strongest possible reason.
    pub internal: f64,
    /// Lowest eigenvalue among spin-symmetry-breaking rotations.
    ///
    /// RHF only: it asks whether an unrestricted solution lies lower, which is a
    /// question RHF cannot answer by converging harder. `None` for UHF, whose
    /// internal analysis already covers those directions.
    pub spin: Option<f64>,
    /// Lowest eigenvalue among *imaginary* rotations.
    ///
    /// Negative means complex orbitals lie lower, so the reported energy is
    /// above the true Hartree–Fock minimum. Detectable but not repairable here:
    /// following it needs a complex SCF, which this code does not have.
    pub complex: Option<f64>,
    /// Lowest eigenvalue among *spin-flip* rotations: the GHF question.
    ///
    /// Negative means a non-collinear solution lies lower. Also detect-only, for
    /// the same reason.
    pub spin_flip: Option<f64>,
    /// Whether the Davidson solves met their tolerances: in every class
    /// examined, the lowest root its own and the guards theirs, or the class
    /// was small enough to be diagonalized whole ([`Mode::converged`]).
    ///
    /// Not a statement that no lower root exists. Each eigenvalue above is the
    /// lowest its solve found and an upper bound on the lowest there is;
    /// [`Self::search`] says what the solves can and cannot rule out.
    pub converged: bool,
    /// What the solves searched, over every class examined
    /// ([`Search::and`]): the counts are sums, and
    /// [`Search::exhaustive`] holds only when the rotation space of every
    /// class was spanned, which is the one case in which the eigenvalues above
    /// are the lowest there are and not the lowest found.
    pub search: Search,
    /// How many instabilities were followed before this solution.
    pub follows: u32,
}

impl Report {
    /// Every eigenvalue that was actually computed, with its class name.
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<(&'static str, f64)> {
        let mut out = vec![("real", self.internal)];
        for (name, value) in [
            ("spin", self.spin),
            ("complex", self.complex),
            ("spin-flip", self.spin_flip),
        ] {
            if let Some(value) = value {
                out.push((name, value));
            }
        }
        out
    }

    /// Whether any checked direction is unstable.
    #[must_use]
    pub fn is_unstable(&self, threshold: f64) -> bool {
        self.eigenvalues().iter().any(|&(_, v)| v < -threshold)
    }

    /// The most negative eigenvalue found, and which class it belongs to.
    #[must_use]
    pub fn worst(&self) -> (&'static str, f64) {
        self.eigenvalues()
            .into_iter()
            .fold(("real", f64::INFINITY), |best, current| {
                if current.1 < best.1 { current } else { best }
            })
    }

    /// Whether the SCF can descend from here on its own.
    ///
    /// Only real instabilities are followable. A complex or spin-flip
    /// instability names a solution outside the space the SCF searches, so the
    /// honest report is "this is not the minimum, and this program cannot find
    /// the one that is".
    #[must_use]
    pub fn is_followable(&self, threshold: f64) -> bool {
        self.internal < -threshold
    }

    /// Whether the remedy is to rerun unrestricted: a spin instability with the
    /// method's own rotations stable.
    #[must_use]
    pub fn needs_unrestricted(&self, threshold: f64) -> bool {
        self.spin.is_some_and(|v| v < -threshold) && self.internal >= -threshold
    }
}

/// What a solve searched: the evidence behind an eigenvalue called lowest.
///
/// `converged` on its own invites the reading "the lowest eigenvalue, to
/// tolerance". A subspace solve cannot promise that for a space it did not
/// span, so the record of what it did travels with the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Search {
    /// Independent starting vectors the subspace was built from.
    pub starts: u32,
    /// How many of those the problem supplied as known soft directions.
    pub supplied_starts: u32,
    /// Roots followed together: [`FOLLOWED_ROOTS`], or the whole space when it
    /// is smaller.
    pub roots: u32,
    /// How many of the followed roots were resolved at the last iteration: the
    /// lowest to the solve's tolerance, a guard to the looser of that and
    /// [`GUARD_TOLERANCE`].
    pub roots_converged: u32,
    /// Hessian-vector products spent.
    pub products: u32,
    /// Times the subspace was collapsed onto its lowest Ritz vectors.
    pub restarts: u32,
    /// Whether the subspace came to span every rotation.
    ///
    /// Then the eigenvalue is that of the whole Hessian, to rounding, and is
    /// the lowest. Otherwise it is the lowest the search found: an upper
    /// bound, and no lower root was *seen*, which is weaker than none exists.
    /// Always so for a space of at most [`MAX_SUBSPACE`] parameters, and
    /// never for a larger one.
    pub exhaustive: bool,
}

impl Search {
    /// The record of no solve: nothing spent and nothing left unsearched.
    /// The identity of [`Self::and`], and the record of an empty rotation
    /// space.
    pub const NONE: Self = Self {
        starts: 0,
        supplied_starts: 0,
        roots: 0,
        roots_converged: 0,
        products: 0,
        restarts: 0,
        exhaustive: true,
    };

    /// Two solves taken together: every count added, and exhaustive only when
    /// both were. How the classes of one analysis become the single record of
    /// [`Report::search`].
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        Self {
            starts: self.starts.saturating_add(other.starts),
            supplied_starts: self.supplied_starts.saturating_add(other.supplied_starts),
            roots: self.roots.saturating_add(other.roots),
            roots_converged: self.roots_converged.saturating_add(other.roots_converged),
            products: self.products.saturating_add(other.products),
            restarts: self.restarts.saturating_add(other.restarts),
            exhaustive: self.exhaustive && other.exhaustive,
        }
    }
}

/// The lowest mode of the orbital Hessian.
#[derive(Debug, Clone)]
pub struct Mode {
    /// Lowest eigenvalue found.
    pub eigenvalue: f64,
    /// Its eigenvector: the direction that lowers the energy when negative.
    pub direction: Rotation,
    /// Davidson iterations. Each spends up to [`FOLLOWED_ROOTS`] products;
    /// [`Search::products`] is the count.
    pub iterations: u32,
    /// Whether the lowest root met the residual tolerance and every guard the
    /// looser of that and [`GUARD_TOLERANCE`]: not the lowest alone. Also
    /// true, whatever tolerance was asked, when the subspace spans the whole
    /// rotation space ([`Search::exhaustive`]): the eigenvalue is then the
    /// Hessian's own to rounding, and calling an exact diagonalization
    /// unresolved because its rounding residual exceeds a tolerance below
    /// rounding would publish "nothing established" about a known answer.
    ///
    /// A non-converged eigenvalue is still an *upper bound* on the true lowest
    /// one, by the variational principle — so a negative value proves an
    /// instability even here. Only "no instability found" needs convergence to
    /// mean anything, which is why callers must not read stability from the
    /// eigenvalue alone. And converged is not "lowest": see [`Search`].
    pub converged: bool,
    /// What was searched to arrive at it.
    pub search: Search,
}

impl Mode {
    /// Whether this mode indicates an instability at the given threshold.
    #[must_use]
    pub fn is_unstable(&self, threshold: f64) -> bool {
        self.eigenvalue < -threshold
    }
}

/// Find the lowest eigenvalue of the Hessian by a block Davidson solve.
///
/// # What is searched
///
/// A rotation space of at most [`MAX_SUBSPACE`] parameters is not searched:
/// every coordinate is a starting vector, the first Rayleigh-Ritz step is the
/// whole Hessian, and the solve returns it at once, exhaustive and converged,
/// for one product per parameter. What follows is the larger space.
///
/// The subspace starts from every direction the problem supplies
/// ([`SecondOrder::soft_directions`]), one dense vector with a component in
/// every symmetry block, the softest coordinates of the diagonal, and the
/// softest coordinate of each rotation channel. The first Rayleigh-Ritz step
/// therefore diagonalizes the Hessian among its softest coordinates, where a
/// collective mode of a degenerate shell lives. Each iteration takes the
/// [`FOLLOWED_ROOTS`] lowest Ritz pairs and extends the subspace by a
/// preconditioned correction for every one of them that is not yet resolved:
/// the lowest to `tolerance`, the guards above it to the looser of `tolerance`
/// and [`GUARD_TOLERANCE`]. The solve is converged when all of them are, not
/// when the lowest is. At [`MAX_SUBSPACE`] vectors the subspace collapses onto
/// its lowest Ritz vectors, whose images are recombined rather than
/// recomputed, and the supplied and dense starts are put back.
///
/// # What the answer is worth
///
/// The eigenvalue is a Ritz value, so it is never below the lowest eigenvalue
/// and never above the curvature along any start that was supplied — a
/// direction the problem knows to be flat is found at its flatness or better,
/// whatever the iteration does. Over at most [`MAX_SUBSPACE`] parameters it
/// is the Hessian's own lowest eigenvalue, to rounding
/// ([`Search::exhaustive`]). Beyond that it is the lowest root the search
/// found, with the guards as evidence and not as proof, and the record is
/// never exhaustive; [`Mode::search`] says which case applies.
///
/// # Cost
///
/// A product per starting vector, seventeen or more where the single-root
/// solve this replaced spent seven, and up to [`FOLLOWED_ROOTS`] per iteration
/// where it spent one, so `max_iterations` now bounds four times the work. A
/// space of at most [`MAX_SUBSPACE`] parameters costs exactly one product per
/// parameter, which for 17 to 48 of them is more than a search would spend.
/// Measured outside the repository (the last paragraph on
/// [`FOLLOWED_ROOTS`]) on 302 Hessians at a tolerance of `1e-5`, against a
/// port of the single-root solve: 1.94 times the products in all (9340
/// against 4823), 3.0 times at worst, and at most 18 iterations where it took
/// at most 32; every one of the 302 converged on the dense lowest eigenvalue,
/// where the single root had converged on another for ten. Measured in the
/// tree: `tests/stability_search.rs` holds the products of each class it
/// solves to three times the single-root solve's on the same Hessian.
///
/// Deterministic throughout: the starting vectors are chosen by fixed rules,
/// the subspace is extended in a fixed order, and the small eigenproblem goes
/// through the same canonical solver as everything else.
///
/// # Errors
/// Refuses, with [`QError::MemoryExceeded`], a rotation space whose subspace
/// ([`workspace_bytes`]) does not fit what the context's budget has left. An
/// admission and not a reservation, as for the operators this is handed
/// (`soscf/validate.rs`): nothing is held against the budget while the solve
/// runs. Refuses a supplied start that is not shaped like the rotation or not
/// finite, and more than [`MAX_SUPPLIED_STARTS`] of them. Propagates
/// integral, matrix, and eigensolver failures, and cancellation, which is
/// checked before every product.
pub fn lowest_mode(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    max_iterations: u32,
    tolerance: f64,
) -> Result<Mode> {
    let solved = solve(
        ctx,
        problem,
        Plan {
            seed: Seed::Fresh(&[]),
            roots: FOLLOWED_ROOTS,
            resolved: 1,
            max_iterations,
            tolerance,
        },
    )?;
    let iterations = solved.iterations;
    let converged = solved.converged;
    let search = solved.search;
    Ok(match solved.pairs.into_iter().next() {
        Some(pair) => Mode {
            eigenvalue: pair.theta,
            direction: pair.vector,
            iterations,
            converged,
            search,
        },
        // No rotations, or no iteration allowed: nothing was computed, and
        // the record says so.
        None => Mode {
            eigenvalue: f64::INFINITY,
            direction: zeros_like(&problem.preconditioner()),
            iterations,
            converged,
            search,
        },
    })
}

/// The few lowest modes of the orbital Hessian, with their images.
///
/// What a deflated Newton step ([`crate::soscf::SoftModes`]) and a
/// minimum certificate ([`crate::certify`]) need from the solve behind
/// [`lowest_mode`]: not one root but the `count` lowest, each with `H v`
/// combined from the products the solve already paid for, so a caller that
/// projects with them spends no product of its own.
#[derive(Debug, Clone)]
pub struct Modes {
    /// Ritz values, lowest first: `count` of them, or fewer when the
    /// rotation space is smaller. Empty when there are no rotations.
    pub eigenvalues: Vec<f64>,
    /// The Ritz vectors, orthonormal, in the order of
    /// [`Self::eigenvalues`].
    pub directions: Vec<Rotation>,
    /// `H v` for each direction, recombined from paid products, so equal to
    /// a fresh product up to rounding.
    pub images: Vec<Rotation>,
    /// Residual norms `‖H v − θ v‖`, in the same order.
    pub residuals: Vec<f64>,
    /// Davidson iterations.
    pub iterations: u32,
    /// Whether the `count` roots met `tolerance` and any guards above them
    /// the looser of that and [`GUARD_TOLERANCE`] (a fresh solve follows
    /// [`FOLLOWED_ROOTS`]), or the space was spanned. As on [`Mode`], not a
    /// statement that no lower root exists.
    pub converged: bool,
    /// What was searched.
    pub search: Search,
}

/// Where [`lowest_modes`] starts its subspace.
#[derive(Debug, Clone, Copy)]
pub enum Seed<'a> {
    /// The full start of [`lowest_mode`] (the problem's soft directions,
    /// the dense vector, the softest coordinates, every coordinate of a
    /// space of at most [`MAX_SUBSPACE`]), with these vectors added to the
    /// supplied starts as far as [`MAX_SUPPLIED_STARTS`] leaves room. The
    /// lowest root is followed with guards up to [`FOLLOWED_ROOTS`].
    Fresh(&'a [Rotation]),
    /// These vectors alone, completed by the softest coordinates when they
    /// span fewer than `count` directions: a refresh of modes found at a
    /// nearby point. Only `count` roots are followed, each to `tolerance`,
    /// and nothing else is seeded, so a mode the vectors do not overlap is
    /// not found — a caller that needs that uses [`Seed::Fresh`].
    Warm(&'a [Rotation]),
}

/// Solve for the `count` lowest modes, `1..=`[`FOLLOWED_ROOTS`] (clamped).
///
/// # Errors
/// As [`lowest_mode`].
pub fn lowest_modes(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    count: usize,
    seed: Seed<'_>,
    max_iterations: u32,
    tolerance: f64,
) -> Result<Modes> {
    let count = count.clamp(1, FOLLOWED_ROOTS);
    let roots = match seed {
        Seed::Fresh(_) => FOLLOWED_ROOTS,
        Seed::Warm(_) => count,
    };
    let solved = solve(
        ctx,
        problem,
        Plan {
            seed,
            roots,
            resolved: count,
            max_iterations,
            tolerance,
        },
    )?;
    let mut modes = Modes {
        eigenvalues: Vec::new(),
        directions: Vec::new(),
        images: Vec::new(),
        residuals: Vec::new(),
        iterations: solved.iterations,
        converged: solved.converged,
        search: solved.search,
    };
    for pair in solved.pairs.into_iter().take(count) {
        modes.eigenvalues.push(pair.theta);
        modes.residuals.push(pair.residual_norm);
        modes.directions.push(pair.vector);
        modes.images.push(pair.image);
    }
    Ok(modes)
}

/// What one subspace solve is asked to do.
#[derive(Clone, Copy)]
struct Plan<'a> {
    seed: Seed<'a>,
    /// Roots followed together (clamped to the space).
    roots: usize,
    /// How many of the lowest roots are held to `tolerance`; the rest are
    /// guards, held to the looser of it and [`GUARD_TOLERANCE`].
    resolved: usize,
    max_iterations: u32,
    tolerance: f64,
}

/// The followed pairs of the last Rayleigh-Ritz step and the record of the
/// solve that produced them.
struct Solved {
    pairs: Vec<Pair>,
    iterations: u32,
    converged: bool,
    search: Search,
}

/// The block Davidson solve behind [`lowest_mode`] and [`lowest_modes`];
/// see the former for the method and what its answer is worth.
// One iteration, kept whole: the subspace, its products and the projected
// rows are loop-carried state that a split would have to pass back and forth.
#[allow(clippy::too_many_lines)]
fn solve(ctx: &Ctx, problem: &dyn SecondOrder, plan: Plan<'_>) -> Result<Solved> {
    let Plan {
        seed,
        roots,
        resolved,
        max_iterations,
        tolerance,
    } = plan;
    let diagonal = problem.preconditioner();
    let parameters = dimension(&diagonal);

    // No rotations exist when every orbital is occupied — a hydrogen atom in a
    // minimal basis, or any system with a full orbital space. The minimum over
    // an empty set is `+∞`, which is both the mathematical convention and the
    // right answer here: a solution with nothing to vary cannot be unstable.
    if parameters == 0 {
        return Ok(Solved {
            pairs: Vec::new(),
            iterations: 0,
            converged: true,
            search: Search::NONE,
        });
    }
    admit(ctx, parameters)?;

    let roots = roots.min(parameters);
    // The roots that are reported are held to the caller's tolerance; a guard
    // only has to be resolved well enough that a lower root could not sit in
    // it.
    let limit = |root: usize| {
        if root < resolved {
            tolerance
        } else {
            tolerance.max(GUARD_TOLERANCE)
        }
    };
    // What a collapse puts back: the supplied and dense starts of a fresh
    // solve; nothing for a warm one, whose vectors the Ritz vectors replace.
    let (mut basis, supplied_starts, restore) = match seed {
        Seed::Fresh(extra) => {
            let mut supplied = supplied_starts(problem, &diagonal)?;
            let room = MAX_SUPPLIED_STARTS.saturating_sub(supplied.len());
            supplied.extend(extra.iter().take(room).cloned());
            let dense = dense_seed(&diagonal);
            let (basis, count) = starting_subspace(&diagonal, &supplied, &dense)?;
            supplied.push(dense);
            (basis, count, supplied)
        }
        Seed::Warm(vectors) => {
            let mut basis = Vec::new();
            extend(&mut basis, vectors)?;
            for coordinate in every_coordinate(&diagonal) {
                if basis.len() >= roots {
                    break;
                }
                extend(&mut basis, std::slice::from_ref(&coordinate))?;
            }
            let count = basis.len();
            (basis, count, Vec::new())
        }
    };
    let mut search = Search {
        starts: count(basis.len()),
        supplied_starts: count(supplied_starts),
        roots: count(roots),
        roots_converged: 0,
        products: 0,
        restarts: 0,
        exhaustive: false,
    };
    let mut products: Vec<Rotation> = Vec::new();
    let mut projected: Vec<Vec<f64>> = Vec::new();
    let mut last = Solved {
        pairs: Vec::new(),
        iterations: 0,
        converged: false,
        search,
    };

    for iteration in 1..=max_iterations {
        // Only the newly added vectors need a Hessian product; the earlier ones
        // are already paid for.
        while products.len() < basis.len() {
            ctx.check_cancelled()?;
            products.push(problem.hessian_vector(&basis[products.len()])?);
            search.products += 1;
        }

        let (values, vectors) = ritz(ctx, &basis, &products, &mut projected)?;
        let followed = roots.min(basis.len());
        let pairs = ritz_pairs(&basis, &products, &values, &vectors, followed)?;
        let met = pairs
            .iter()
            .enumerate()
            .filter(|(root, pair)| pair.residual_norm <= limit(*root))
            .count();
        search.roots_converged = count(met);
        // A subspace that spans every rotation has nothing left to find: its
        // Ritz values are the eigenvalues, to rounding, whatever residual
        // tolerance was asked. `roots_converged` stays the count that met it.
        search.exhaustive = basis.len() == parameters;
        let converged = search.exhaustive || (followed == roots && met == followed);
        // Davidson correction, one per followed root still short of its
        // tolerance: scale the residual by the distance of each coordinate's
        // diagonal from that root's eigenvalue estimate. Near a negative
        // eigenvalue this denominator can pass through zero, so it is floored —
        // the correction is a search direction, not an answer.
        let corrections: Vec<Rotation> = if converged || iteration == max_iterations {
            Vec::new()
        } else {
            pairs
                .iter()
                .enumerate()
                .filter(|(root, pair)| pair.residual_norm > limit(*root))
                .map(|(_, pair)| precondition(&pair.residual, &diagonal, pair.theta))
                .collect()
        };
        last = Solved {
            pairs,
            iterations: iteration,
            converged,
            search,
        };
        // The last iteration ends here as well: a correction or a restart
        // built now would be paid for and thrown away, and would leave the
        // record a restart behind the work done.
        if converged || iteration == max_iterations {
            return Ok(last);
        }

        // Collapse rather than grow without bound, onto the lowest Ritz
        // vectors and their images. The supplied and dense starts come back
        // with them: the supplied ones keep the result at or below their
        // curvature, and without the dense one the collapsed subspace would
        // re-impose the symmetry trap described on [`dense_seed`]. Only a
        // space larger than the subspace comes here: a smaller one was
        // spanned by its starts and has returned.
        if basis.len() + corrections.len() > MAX_SUBSPACE {
            collapse(&mut basis, &mut products, &vectors)?;
            projected.clear();
            search.restarts += 1;
            last.search = search;
            extend(&mut basis, &restore)?;
        }

        // Every correction lies in the span already: no new direction exists
        // to explore, so more iterations cannot help.
        if extend(&mut basis, &corrections)? == 0 {
            return Ok(last);
        }
    }

    // Reached only with no iteration allowed: nothing was computed, and the
    // record says so.
    Ok(last)
}

/// One followed Ritz pair and how far it is from an eigenpair.
struct Pair {
    theta: f64,
    vector: Rotation,
    /// `H v`, recombined from the paid products.
    image: Rotation,
    residual: Rotation,
    residual_norm: f64,
}

/// The subspace a solve starts from, and how many of its vectors the problem
/// supplied: those first, then the dense vector, the softest coordinates and
/// the softest coordinate of each channel, each kept only for what it adds.
///
/// A space of at most [`MAX_SUBSPACE`] parameters is seeded with every
/// coordinate instead, softest first, and the result spans it. Each candidate
/// is kept unless it lies within [`INDEPENDENCE`] of the span so far, and the
/// span only grows, so a direction orthogonal to the finished subspace would
/// have a component below that on every coordinate, kept or dropped: there is
/// none. Up to sixteen parameters this is the same subspace, vector for
/// vector, as the general rule builds.
fn starting_subspace(
    diagonal: &Rotation,
    supplied: &[Rotation],
    dense: &Rotation,
) -> Result<(Vec<Rotation>, usize)> {
    let mut basis: Vec<Rotation> = Vec::new();
    extend(&mut basis, supplied)?;
    let supplied_starts = basis.len();
    extend(&mut basis, std::slice::from_ref(dense))?;
    if dimension(diagonal) <= MAX_SUBSPACE {
        extend(&mut basis, &every_coordinate(diagonal))?;
    } else {
        extend(&mut basis, &soft_coordinates(diagonal))?;
        // A problem of very many channels could carry the starts past the
        // subspace; the softest coordinates of the first channels are kept.
        let channels = channel_coordinates(diagonal);
        let room = MAX_SUBSPACE.saturating_sub(basis.len());
        extend(&mut basis, &channels[..channels.len().min(room)])?;
    }
    if basis.is_empty() {
        return Err(QError::Numeric {
            operation: "stability/seed".into(),
            message: "no independent starting vector could be built".into(),
        });
    }
    Ok((basis, supplied_starts))
}

/// The `followed` lowest Ritz pairs of the subspace, with their residuals.
fn ritz_pairs(
    basis: &[Rotation],
    products: &[Rotation],
    values: &[f64],
    vectors: &Matrix<f64>,
    followed: usize,
) -> Result<Vec<Pair>> {
    let mut pairs = Vec::with_capacity(followed);
    for (root, &theta) in values.iter().enumerate().take(followed) {
        let coefficients = column(vectors, root);
        let vector = combine(basis, &coefficients)?;
        let image = combine(products, &coefficients)?;
        let residual = axpy(&image, -theta, &vector)?;
        pairs.push(Pair {
            theta,
            residual_norm: norm(&residual),
            vector,
            image,
            residual,
        });
    }
    Ok(pairs)
}

/// Replace the subspace by its [`RESTART_VECTORS`] lowest Ritz vectors, and
/// the images by the same combinations of the images already paid for.
fn collapse(
    basis: &mut Vec<Rotation>,
    products: &mut Vec<Rotation>,
    vectors: &Matrix<f64>,
) -> Result<()> {
    let keep = RESTART_VECTORS.min(basis.len());
    let mut kept = Vec::with_capacity(keep);
    let mut kept_products = Vec::with_capacity(keep);
    for root in 0..keep {
        let coefficients = column(vectors, root);
        kept.push(combine(basis, &coefficients)?);
        kept_products.push(combine(products, &coefficients)?);
    }
    *basis = kept;
    *products = kept_products;
    Ok(())
}

/// Refuse a subspace that does not fit what the context's budget has left.
///
/// Admission only, against the bytes already reserved, as the constructors of
/// the operators this solve is handed admit theirs (`soscf/validate.rs`): the
/// vectors live for this call and nothing is left reserved after it. A quote
/// too large for a `u64` is refused outright, so that an unlimited budget
/// does not admit it.
fn admit(ctx: &Ctx, parameters: usize) -> Result<()> {
    match workspace_bytes(parameters) {
        Some(bytes) => ctx.memory().check(bytes),
        None => Err(QError::MemoryExceeded {
            requested_bytes: u64::MAX,
            available_bytes: ctx.memory().limit().saturating_sub(ctx.memory().used()),
        }),
    }
}

/// The problem's own soft directions, held to the shape of the rotation and
/// to [`MAX_SUPPLIED_STARTS`].
fn supplied_starts(problem: &dyn SecondOrder, diagonal: &Rotation) -> Result<Vec<Rotation>> {
    let starts = problem.soft_directions()?;
    if starts.len() > MAX_SUPPLIED_STARTS {
        return Err(QError::Numeric {
            operation: "stability/start".into(),
            message: format!(
                "{} soft directions were supplied; at most {MAX_SUPPLIED_STARTS} are admitted",
                starts.len()
            ),
        });
    }
    for start in &starts {
        let shaped = start.len() == diagonal.len()
            && start
                .iter()
                .zip(diagonal.iter())
                .all(|(block, d)| block.rows() == d.rows() && block.cols() == d.cols());
        let finite = start
            .iter()
            .all(|block| block.as_slice().iter().all(|value| value.is_finite()));
        if !shaped || !finite {
            return Err(QError::Numeric {
                operation: "stability/start".into(),
                message:
                    "a supplied soft direction is not a finite rotation of the problem's shape"
                        .into(),
            });
        }
    }
    Ok(starts)
}

/// Append what each candidate adds to the span; returns how many did.
fn extend(basis: &mut Vec<Rotation>, candidates: &[Rotation]) -> Result<usize> {
    let mut added = 0;
    for candidate in candidates {
        if let Some(vector) = orthonormalize(candidate, basis)? {
            basis.push(vector);
            added += 1;
        }
    }
    Ok(added)
}

/// A count that fits the record. Subspace sizes and product counts are bounded
/// by [`MAX_SUBSPACE`] and by `u32` iterations of [`FOLLOWED_ROOTS`] products.
fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Total number of rotation parameters across all channels.
fn dimension(diagonal: &Rotation) -> usize {
    diagonal.iter().map(|m| m.rows() * m.cols()).sum()
}

/// How many of the softest coordinates seed the subspace alongside the dense
/// vector, before a shell is completed (`SEED_SHELL`).
///
/// The lowest mode is often a collective one: a combination of several
/// coordinates of nearly equal diagonal that their coupling pulls far below
/// any of them. Ethynyl's lowest real mode is that — eight π→π* rotations with
/// diagonals near `1.3` Ha combined into a mode at `0.22`, below the pair at
/// `0.24` that the two softest coordinates (`0.93`) make. A start that holds
/// only some of those eight does not span the mode, and the search has to
/// find it through the dense vector, or does not. With six coordinates, as
/// this had, the solver returned the pair for ethynyl in 6-31G and 6-31G*
/// whether it followed one root or four. Measured as in the note on
/// [`FOLLOWED_ROOTS`], four roots followed: 266 misses in 43488 solves
/// from the six softest, 278 from eight, none from twelve, sixteen or
/// twenty-four. Sixteen is the count; the products they cost are about half
/// of what a solve spends. (Measured outside the repository; see the last
/// paragraph on [`FOLLOWED_ROOTS`]. In the tree, `tests/stability_search.rs`
/// reproduces the ethynyl miss of the six-coordinate, single-root solve.)
pub const SEED_COORDINATES: usize = 16;

/// Diagonal entries closer than this to their softer neighbour, in Hartree,
/// are taken with it: a degenerate shell is seeded whole or not at all.
///
/// Cutting a shell seeds some partners of a symmetry-degenerate set and not
/// the others, which is the half-spanned collective mode again. Orbital
/// energies that symmetry makes equal come out of an SCF equal to a few
/// `1e-7` Ha; `1e-4` is far above that and far below any spacing that is not
/// a degeneracy. The completion stops at twice [`SEED_COORDINATES`]. It is a
/// matter of principle and not of measurement: on the Hessians of the note on
/// [`FOLLOWED_ROOTS`] sixteen coordinates miss nothing with or without it.
const SEED_SHELL: f64 = 1e-4;

/// A vector with a nonzero component almost everywhere.
///
/// # Why not a single coordinate
///
/// The obvious seed is the unit vector on the softest diagonal entry, and that
/// is what this did first. It is wrong in a way that is quiet and specific: the
/// Hessian block-diagonalizes by spatial symmetry, a unit vector lies inside one
/// block, and every Davidson correction stays in that block because `H` maps it
/// to itself. So the search never leaves the block the seed happened to land in
/// and converges — reporting success — to *that block's* lowest eigenvalue.
///
/// Measured, before this was fixed: the spin-flip Hessian of O2 has its lowest
/// eigenvalue at `-7.19e-3`, and Davidson returned `+1.08e-1` with
/// `converged = true`. A solution that is unstable was being reported stable,
/// which is precisely the failure stability analysis exists to prevent.
///
/// The fix is a seed with a component in every block: this vector, beside the
/// softest coordinates that keep the fast convergence the old seed had. It
/// is necessary and not sufficient — a component in a block is not a converged
/// root in it, and it surfaces only while some followed root is still being
/// corrected, which is what the guards of [`FOLLOWED_ROOTS`] are for and why
/// they are not a proof.
///
/// A low-discrepancy sequence rather than a random one: it varies enough to
/// overlap every symmetry block, and it is the same sequence on every machine
/// and every run. A constant vector would not do — it is orthogonal to every
/// antisymmetric mode, which is exactly the kind of blind spot being removed.
fn dense_seed(diagonal: &Rotation) -> Rotation {
    const GOLDEN: f64 = 0.618_033_988_749_895;
    let mut index = 0.0_f64;
    diagonal
        .iter()
        .map(|block| {
            let values: Vec<f64> = (0..block.rows() * block.cols())
                .map(|_| {
                    index += 1.0;
                    (index * GOLDEN).fract() - 0.5
                })
                .collect();
            Matrix::from_col_major(block.rows(), block.cols(), values)
                .unwrap_or_else(|_| Matrix::zeros(block.rows(), block.cols()))
        })
        .collect()
}

/// Every coordinate as `(channel, row, column, diagonal)`, softest first.
///
/// Sorted by value, with the index order breaking ties so the choice is a
/// function of the input and nothing else.
fn coordinates_by_softness(diagonal: &Rotation) -> Vec<(usize, usize, usize, f64)> {
    let mut entries: Vec<(usize, usize, usize, f64)> = Vec::new();
    for (channel, block) in diagonal.iter().enumerate() {
        for a in 0..block.rows() {
            for i in 0..block.cols() {
                entries.push((channel, a, i, block.get(a, i)));
            }
        }
    }
    entries.sort_by(|x, y| {
        x.3.partial_cmp(&y.3)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)))
    });
    entries
}

/// The unit vector on one coordinate.
fn unit(diagonal: &Rotation, channel: usize, a: usize, i: usize) -> Rotation {
    let mut vector = zeros_like(diagonal);
    vector[channel].set(a, i, 1.0);
    vector
}

/// Unit vectors on the [`SEED_COORDINATES`] smallest diagonal entries and on
/// the rest of the shell the last of them belongs to ([`SEED_SHELL`]), up to
/// twice that many, softest first.
fn soft_coordinates(diagonal: &Rotation) -> Vec<Rotation> {
    let ordered = coordinates_by_softness(diagonal);
    let mut count = SEED_COORDINATES.min(ordered.len());
    while count < ordered.len().min(2 * SEED_COORDINATES)
        && ordered[count].3 - ordered[count - 1].3 <= SEED_SHELL
    {
        count += 1;
    }
    ordered[..count]
        .iter()
        .map(|&(channel, a, i, _)| unit(diagonal, channel, a, i))
        .collect()
}

/// The unit vector on every coordinate, softest first: the whole of a space
/// small enough to diagonalize ([`starting_subspace`]).
fn every_coordinate(diagonal: &Rotation) -> Vec<Rotation> {
    coordinates_by_softness(diagonal)
        .iter()
        .map(|&(channel, a, i, _)| unit(diagonal, channel, a, i))
        .collect()
}

/// The softest coordinate of each channel, in channel order.
///
/// The globally softest coordinates can all sit in one channel — one spin, or
/// one of the two spin-flip blocks — and a channel with no unit start is then
/// represented by the dense vector alone.
fn channel_coordinates(diagonal: &Rotation) -> Vec<Rotation> {
    let ordered = coordinates_by_softness(diagonal);
    (0..diagonal.len())
        .filter_map(|channel| {
            ordered
                .iter()
                .find(|entry| entry.0 == channel)
                .map(|&(_, a, i, _)| unit(diagonal, channel, a, i))
        })
        .collect()
}

/// Eigenpairs of the Hessian projected onto the current subspace, lowest
/// first.
///
/// `rows` holds the lower triangle already computed for this subspace, row
/// `i` holding columns `0..=i`. The subspace only grows between collapses,
/// so earlier entries are the same numbers recomputed; only the new rows are
/// formed, and the caller clears `rows` when it collapses the subspace.
fn ritz(
    ctx: &Ctx,
    basis: &[Rotation],
    products: &[Rotation],
    rows: &mut Vec<Vec<f64>>,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = basis.len();
    for i in rows.len()..n {
        // Symmetrized explicitly. The Hessian is symmetric, so the two
        // halves agree analytically; forcing it keeps rounding from handing
        // the eigensolver a matrix that is not.
        let row = (0..=i)
            .map(|j| 0.5 * (dot(&basis[i], &products[j]) + dot(&basis[j], &products[i])))
            .collect();
        rows.push(row);
    }
    let mut projected = Matrix::zeros(n, n);
    for (i, row) in rows.iter().enumerate().take(n) {
        for (j, &value) in row.iter().enumerate() {
            projected.set(i, j, value);
            projected.set(j, i, value);
        }
    }
    eigh_at_its_scale(ctx, &projected)
}

/// `linalg::eigh`, with a second solve at the matrix's own scale when the
/// first does not converge.
///
/// The small-matrix eigensolver stops on an absolute off-diagonal of 1e-14,
/// which is a relative threshold only for entries of order one. A projected
/// Hessian is not held to that: a core-to-virtual rotation has a diagonal of
/// four orbital-energy differences, about 190 Ha for magnesium's 1s, and the
/// rounding left on its off-diagonals then sits above the threshold for good
/// (a class diagonalized outright contains every such rotation). A matrix the
/// solver does not resolve is divided by the power of two at or above its
/// largest magnitude, which is exact, solved, and its eigenvalues multiplied
/// back. A matrix the solver resolves as it stands is not touched, so every
/// result it gave before is the result it gives now.
fn eigh_at_its_scale(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let unresolved = match linalg::eigh(ctx, matrix) {
        Err(error @ QError::Numeric { .. }) => error,
        other => return other,
    };
    let largest = matrix.max_abs();
    if !largest.is_finite() || largest <= 1.0 {
        return Err(unresolved);
    }
    let mut factor = 2.0_f64;
    while factor < largest {
        factor *= 2.0;
    }
    let n = matrix.rows();
    let mut reduced = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            reduced.set(i, j, matrix.get(i, j) / factor);
        }
    }
    let (mut values, vectors) = linalg::eigh(ctx, &reduced)?;
    for value in &mut values {
        *value *= factor;
    }
    Ok((values, vectors))
}

/// One eigenvector of the projected problem, as subspace coefficients.
fn column(vectors: &Matrix<f64>, root: usize) -> Vec<f64> {
    (0..vectors.rows()).map(|i| vectors.get(i, root)).collect()
}

/// `Σ_k c_k v_k`.
fn combine(vectors: &[Rotation], coefficients: &[f64]) -> Result<Rotation> {
    let mut out = zeros_like(&vectors[0]);
    for (vector, &c) in vectors.iter().zip(coefficients.iter()) {
        out = axpy(&out, c, vector)?;
    }
    Ok(out)
}

/// Divide the residual by `diagonal − θ`, with the denominator floored.
fn precondition(residual: &Rotation, diagonal: &Rotation, theta: f64) -> Rotation {
    residual
        .iter()
        .zip(diagonal.iter())
        .map(|(block, d)| {
            let scaled_values: Vec<f64> = block
                .as_slice()
                .iter()
                .zip(d.as_slice().iter())
                .map(|(value, denominator)| {
                    let gap = denominator - theta;
                    value / if gap.abs() < 1e-3 { 1e-3 } else { gap }
                })
                .collect();
            Matrix::from_col_major(block.rows(), block.cols(), scaled_values)
                .unwrap_or_else(|_| block.clone())
        })
        .collect()
}

/// Normalize, orthogonalize against the basis and normalize again.
///
/// Modified Gram-Schmidt, applied twice. Once is not enough: the correction
/// vector is nearly parallel to the subspace by construction near convergence,
/// and a single pass leaves a component of rounding error that the eigensolver
/// then treats as a new direction. Returns `None` when nothing independent
/// remains.
///
/// The candidate is normalized first, so independence is judged on its
/// direction. Judged on its length, as it was, a correction built from a
/// residual near `1e-6` fell under the cutoff however new its direction, and
/// the solve stopped unconverged one or two decades short of a tight
/// tolerance.
fn orthonormalize(candidate: &Rotation, basis: &[Rotation]) -> Result<Option<Rotation>> {
    let length = norm(candidate);
    if !length.is_finite() || length <= 0.0 {
        return Ok(None);
    }
    let mut vector: Rotation = candidate.iter().map(|m| scaled(m, 1.0 / length)).collect();
    for _ in 0..2 {
        for existing in basis {
            let overlap = dot(&vector, existing);
            vector = axpy(&vector, -overlap, existing)?;
        }
    }
    let remaining = norm(&vector);
    if remaining < INDEPENDENCE {
        return Ok(None);
    }
    Ok(Some(
        vector.iter().map(|m| scaled(m, 1.0 / remaining)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Hessian with known eigenvalues, so Davidson can be checked against
    /// arithmetic rather than against another approximation.
    struct Diagonal {
        values: Vec<f64>,
        coupling: f64,
    }

    impl SecondOrder for Diagonal {
        fn gradient(&self) -> Result<Rotation> {
            Ok(vec![Matrix::zeros(self.values.len(), 1)])
        }

        fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
            let x = &kappa[0];
            let n = self.values.len();
            let mut out = Matrix::zeros(n, 1);
            // Tridiagonal: diagonal plus a constant coupling to neighbours, so
            // the eigenvectors are not the coordinate axes and the solver has to
            // do real work.
            for i in 0..n {
                let mut value = self.values[i] * x.get(i, 0);
                if i > 0 {
                    value += self.coupling * x.get(i - 1, 0);
                }
                if i + 1 < n {
                    value += self.coupling * x.get(i + 1, 0);
                }
                out.set(i, 0, value);
            }
            Ok(vec![out])
        }

        fn preconditioner(&self) -> Rotation {
            let n = self.values.len();
            let mut d = Matrix::zeros(n, 1);
            for i in 0..n {
                d.set(i, 0, self.values[i]);
            }
            vec![d]
        }
    }

    /// Build the same operator densely and diagonalize it, as an independent
    /// answer to compare against.
    fn dense_lowest(problem: &Diagonal) -> f64 {
        let n = problem.values.len();
        let mut dense = Matrix::zeros(n, n);
        for j in 0..n {
            let mut unit = Matrix::zeros(n, 1);
            unit.set(j, 0, 1.0);
            let image = problem.hessian_vector(&vec![unit]).expect("Hv");
            for i in 0..n {
                dense.set(i, j, image[0].get(i, 0));
            }
        }
        linalg::eigh(&Ctx::new(), &dense).expect("eigh").0[0]
    }

    #[test]
    fn davidson_finds_the_lowest_eigenvalue_of_a_known_operator() {
        let problem = Diagonal {
            values: vec![2.5, 1.0, 3.0, 0.4, 5.0, 1.7, 0.9, 4.2],
            coupling: 0.35,
        };
        let want = dense_lowest(&problem);
        let got = lowest_mode(&Ctx::new(), &problem, 60, 1e-10).expect("davidson");

        assert!(got.converged, "Davidson did not converge");
        assert!(
            (got.eigenvalue - want).abs() < 1e-9,
            "Davidson gives {:.12}, dense diagonalization gives {want:.12}",
            got.eigenvalue
        );
    }

    /// A negative eigenvalue must be found, not just a small one. The lowest
    /// mode is what stability analysis reads, so a solver that stopped at the
    /// second-lowest would report a saddle as a minimum.
    #[test]
    fn davidson_finds_a_negative_eigenvalue() {
        let problem = Diagonal {
            values: vec![1.0, 2.0, -0.75, 3.0, 0.5],
            coupling: 0.2,
        };
        let want = dense_lowest(&problem);
        assert!(want < 0.0, "the fixture is not actually unstable");

        let got = lowest_mode(&Ctx::new(), &problem, 60, 1e-10).expect("davidson");
        assert!(
            (got.eigenvalue - want).abs() < 1e-9,
            "Davidson gives {:.12}, dense gives {want:.12}",
            got.eigenvalue
        );
        assert!(got.is_unstable(DEFAULT_THRESHOLD));
    }

    /// The returned direction must be the eigenvector, not merely a vector with
    /// the right Rayleigh quotient — following the wrong direction is how a
    /// stability fix turns into a random walk.
    #[test]
    fn the_returned_direction_is_an_eigenvector() {
        let problem = Diagonal {
            values: vec![1.0, 2.0, -0.75, 3.0, 0.5],
            coupling: 0.2,
        };
        let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-10).expect("davidson");

        assert!(
            (norm(&mode.direction) - 1.0).abs() < 1e-10,
            "not normalized"
        );
        let image = problem.hessian_vector(&mode.direction).expect("Hv");
        let residual = axpy(&image, -mode.eigenvalue, &mode.direction).expect("residual");
        assert!(norm(&residual) < 1e-9, "‖Hv − λv‖ = {:e}", norm(&residual));
    }

    /// The starting vector is the softest *coordinate*, which is only a guess at
    /// where the softest *mode* lives. Under strong coupling the two part
    /// company, and Davidson has to find the mode anyway.
    ///
    /// The fixtures below are chosen so the coupling is comparable to the
    /// spread of the diagonal, which is precisely when the guess is worst.
    #[test]
    fn strong_coupling_does_not_mislead_the_start() {
        let fixtures = [
            (vec![1.0, 1.05, 5.0], 2.0),
            (vec![0.2, 4.0, 4.1, 4.2], 1.5),
            (vec![3.0, 3.0, 3.0, 0.9, 3.0], 2.5),
            (vec![-0.1, 6.0, 6.0, 6.0], 3.0),
        ];
        for (values, coupling) in fixtures {
            let problem = Diagonal {
                values: values.clone(),
                coupling,
            };
            let want = dense_lowest(&problem);
            let got = lowest_mode(&Ctx::new(), &problem, 80, 1e-10).expect("davidson");
            assert!(
                got.converged && (got.eigenvalue - want).abs() < 1e-9,
                "values {values:?} coupling {coupling}: Davidson gives {:.12} \
                 (converged {}), dense gives {want:.12}",
                got.eigenvalue,
                got.converged
            );
        }
    }
}

/// The search itself: the cases a single followed root got wrong, and what the
/// record says about each.
#[cfg(test)]
mod search_tests {
    use super::*;
    use std::cell::Cell;

    /// A symmetric operator held densely, with a preconditioner that need not
    /// be its diagonal and soft directions it may or may not name.
    struct Dense {
        n: usize,
        matrix: Vec<f64>,
        preconditioner: Vec<f64>,
        starts: Vec<Vec<f64>>,
        products: Cell<u32>,
    }

    impl Dense {
        fn new(n: usize, entry: impl Fn(usize, usize) -> f64) -> Self {
            let mut matrix = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    matrix[i + n * j] = entry(i, j);
                }
            }
            let preconditioner = (0..n).map(|i| matrix[i + n * i]).collect();
            Self {
                n,
                matrix,
                preconditioner,
                starts: Vec::new(),
                products: Cell::new(0),
            }
        }

        fn rotation(values: &[f64]) -> Rotation {
            vec![Matrix::from_col_major(values.len(), 1, values.to_vec()).expect("column")]
        }

        /// Every eigenvalue, by the dense solver, lowest first.
        fn spectrum(&self) -> Vec<f64> {
            let dense = Matrix::from_col_major(self.n, self.n, self.matrix.clone()).expect("dense");
            linalg::eigh(&Ctx::new(), &dense).expect("eigh").0
        }

        /// `x·Hx / x·x`, summed here and not through the operator.
        fn curvature(&self, x: &[f64]) -> f64 {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for i in 0..self.n {
                denominator += x[i] * x[i];
                for j in 0..self.n {
                    numerator += x[i] * self.matrix[i + self.n * j] * x[j];
                }
            }
            numerator / denominator
        }
    }

    impl SecondOrder for Dense {
        fn gradient(&self) -> Result<Rotation> {
            Ok(Self::rotation(&vec![0.0; self.n]))
        }

        fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
            self.products.set(self.products.get() + 1);
            let x = kappa[0].as_slice();
            let image: Vec<f64> = (0..self.n)
                .map(|i| {
                    (0..self.n)
                        .map(|j| self.matrix[i + self.n * j] * x[j])
                        .sum()
                })
                .collect();
            Ok(Self::rotation(&image))
        }

        fn preconditioner(&self) -> Rotation {
            Self::rotation(&self.preconditioner)
        }

        fn soft_directions(&self) -> Result<Vec<Rotation>> {
            Ok(self.starts.iter().map(|s| Self::rotation(s)).collect())
        }
    }

    /// Two blocks that do not couple, as two symmetry species do not. The
    /// first is a chain whose diagonal starts at 0.9 and climbs by `step`, so
    /// its lowest eigenvalue is near 0.85. The second has one diagonal value,
    /// `stiff`, on every coordinate and a uniform coupling `-stiff/(m-1)`: its
    /// lowest eigenvalue is exactly zero, along the uniform vector, and
    /// nothing on the diagonal says so. This is the shape of a collective mode
    /// of a degenerate shell beside a soft pair, reduced to arithmetic.
    fn hidden(chain: usize, flat: usize, step: f64, coupling: f64, stiff: f64) -> Dense {
        Dense::new(chain + flat, |i, j| {
            if i < chain && j < chain {
                if i == j {
                    0.9 + step * i as f64
                } else if i.abs_diff(j) == 1 {
                    coupling
                } else {
                    0.0
                }
            } else if i >= chain && j >= chain {
                if i == j {
                    stiff
                } else {
                    -stiff / (flat - 1) as f64
                }
            } else {
                0.0
            }
        })
    }

    /// One chain and nothing else: `0.9 + step·i` on the diagonal, `coupling`
    /// beside it.
    fn chain(n: usize, step: f64, coupling: f64) -> Dense {
        Dense::new(n, |i, j| {
            if i == j {
                0.9 + step * i as f64
            } else if i.abs_diff(j) == 1 {
                coupling
            } else {
                0.0
            }
        })
    }

    /// Shells that begin among the sixteen softest coordinates: eight to
    /// fourteen chain coordinates are softer than the shell's.
    const HIDDEN: [(usize, usize, f64, f64, f64); 5] = [
        (60, 10, 0.04, 0.05, 1.3),
        (70, 12, 0.03, 0.05, 1.3),
        (60, 6, 0.04, 0.02, 1.2),
        (90, 10, 0.02, 0.05, 1.15),
        (60, 10, 0.04, 0.05, 1.25),
    ];

    /// **A collective mode of a shell the seed reaches is found, whole.**
    ///
    /// The six softest coordinates, which the solver this replaced started
    /// from, are chain coordinates in every fixture, and following one root it
    /// returned the chain's `+0.85`, converged, for each of them at a
    /// tolerance of `1e-3` and for the first, third and fifth at `1e-5`
    /// (measured with a port of it). The sixteen softest reach into the shell
    /// and the shell is then taken whole, so the uniform vector is in the
    /// starting subspace and the first Rayleigh-Ritz step has the zero. The
    /// reference is the dense spectrum.
    #[test]
    fn a_root_hidden_from_the_softest_coordinates_is_found_from_its_shell() {
        for (chain, flat, step, coupling, stiff) in HIDDEN {
            let problem = hidden(chain, flat, step, coupling, stiff);
            let spectrum = problem.spectrum();
            assert!(spectrum[0].abs() < 1e-12 && spectrum[1] > 0.8, "fixture");
            for tolerance in [1e-3, 1e-5, 1e-8] {
                let mode = lowest_mode(&Ctx::new(), &problem, 60, tolerance).expect("davidson");
                assert!(
                    mode.converged && (mode.eigenvalue - spectrum[0]).abs() < 1e-12,
                    "{chain}+{flat} at {tolerance:e}: found {:e} (converged {}), dense {:e}; {:?}",
                    mode.eigenvalue,
                    mode.converged,
                    spectrum[0],
                    mode.search
                );
                assert_eq!(mode.search.roots, 4);
                assert_eq!(mode.search.roots_converged, 4);
                assert!(!mode.search.exhaustive);
                // The dense vector, sixteen coordinates and what completes
                // the shell: at most all of it and a chain coordinate that
                // happens to lie on it.
                let starts = mode.search.starts as usize;
                assert!(starts > SEED_COORDINATES && starts <= 2 + SEED_COORDINATES + flat);
            }
        }
    }

    /// The seed is the sixteen softest coordinates and the rest of the shell
    /// the sixteenth belongs to, up to thirty-two; fewer when there are fewer.
    #[test]
    fn the_seed_takes_the_softest_sixteen_and_completes_a_shell() {
        let seeded = |diagonal: &[f64]| -> Vec<usize> {
            soft_coordinates(&Dense::rotation(diagonal))
                .iter()
                .map(|unit| {
                    let values = unit[0].as_slice();
                    assert_eq!(values.iter().filter(|v| **v != 0.0).count(), 1);
                    values
                        .iter()
                        .position(|v| v.to_bits() == 1.0_f64.to_bits())
                        .expect("a unit vector")
                })
                .collect()
        };
        let distinct = |n: usize| -> Vec<f64> { (0..n).map(|i| 1.0 + 0.1 * i as f64).collect() };

        // No degeneracy: sixteen, softest first, whatever order they come in.
        let mut reversed = distinct(40);
        reversed.reverse();
        assert_eq!(seeded(&reversed), (24..40).rev().collect::<Vec<_>>());
        // Fewer coordinates than the seed: all of them.
        assert_eq!(seeded(&distinct(5)), vec![0, 1, 2, 3, 4]);

        // A shell of five that the cut would split after its second member,
        // equal to the few 1e-7 an SCF leaves: taken whole, and no further.
        let mut split = distinct(40);
        for (k, value) in split[14..19].iter_mut().enumerate() {
            *value = 2.4 + 3e-7 * k as f64;
        }
        assert_eq!(seeded(&split), (0..19).collect::<Vec<_>>());
        // The same five apart by more than the shell width: sixteen.
        for (k, value) in split[14..19].iter_mut().enumerate() {
            *value = 2.4 + 2.0 * SEED_SHELL * k as f64;
        }
        assert_eq!(seeded(&split), (0..16).collect::<Vec<_>>());

        // A shell wider than the cap: thirty-two of it, by index.
        let mut wide = distinct(60);
        for value in &mut wide[10..60] {
            *value = 2.0;
        }
        assert_eq!(seeded(&wide), (0..32).collect::<Vec<_>>());
    }

    /// **What the search does not reach, and what the record says then.**
    ///
    /// Sixty chain coordinates are softer than the shell here, so no start
    /// touches it but the dense vector, and the chain is coupled so weakly
    /// that the seed all but holds its four lowest modes: they are resolved
    /// in the first iteration, nothing is left to correct, and the dense
    /// vector's share of the shell never gets the iterations it would need to
    /// surface. The solve returns the chain's lowest eigenvalue, `+0.83`,
    /// converged, where the dense spectrum has a zero. That is a wrong
    /// "lowest", and it is what a subspace search can do: the eigenvalue is an
    /// upper bound, and the record says the space was not exhausted. Handed
    /// the direction, the same solve returns the zero.
    ///
    /// This pins a limit, not a wish. A change that makes the unaided solve
    /// find the zero should move the assertion, not weaken the record.
    #[test]
    fn a_stiff_mode_no_start_spans_is_missed_and_the_record_does_not_call_it_lowest() {
        let mut problem = hidden(80, 10, 0.01, 0.05, 1.5);
        let spectrum = problem.spectrum();
        assert!(spectrum[0].abs() < 1e-12 && spectrum[1] > 0.8, "fixture");
        for tolerance in [1e-3, 1e-5, 1e-8] {
            let mode = lowest_mode(&Ctx::new(), &problem, 60, tolerance).expect("davidson");
            assert!(mode.converged);
            assert!(
                (mode.eigenvalue - spectrum[1]).abs() < tolerance,
                "{tolerance:e}: {:e}; {:?}",
                mode.eigenvalue,
                mode.search
            );
            assert!(
                mode.eigenvalue >= spectrum[0],
                "a Ritz value is an upper bound"
            );
            assert!(!mode.search.exhaustive);
            assert_eq!(mode.search.supplied_starts, 0);
        }

        let mut uniform = vec![0.0; 90];
        for value in &mut uniform[80..] {
            *value = 1.0;
        }
        problem.starts = vec![uniform];
        for tolerance in [1e-3, 1e-5, 1e-8] {
            let mode = lowest_mode(&Ctx::new(), &problem, 60, tolerance).expect("davidson");
            assert!(mode.converged && mode.eigenvalue.abs() < 1e-12);
            assert_eq!(mode.search.supplied_starts, 1);
            assert!(!mode.search.exhaustive);
        }
    }

    /// Converged means the lowest root *and its guards*: the lowest is an
    /// eigenpair of the operator to the tolerance and is the dense lowest, and
    /// a solve cut short of resolving its guards does not say converged.
    #[test]
    fn converged_covers_the_guards_and_not_the_lowest_root_alone() {
        let problem = chain(200, 0.01, 0.4);
        let spectrum = problem.spectrum();
        // Stopped after one iteration the followed roots are not all resolved
        // and the solve must not say otherwise.
        let early = lowest_mode(&Ctx::new(), &problem, 1, 1e-3).expect("davidson");
        assert!(!early.converged, "{:?}", early.search);
        assert!(early.search.roots_converged < early.search.roots);
        assert_eq!(early.iterations, 1);
        // A Ritz value all the same: never below the lowest eigenvalue.
        assert!(early.eigenvalue >= spectrum[0] - 1e-12);

        let done = lowest_mode(&Ctx::new(), &problem, 60, 1e-9).expect("davidson");
        assert!(done.converged);
        assert_eq!(done.search.roots_converged, done.search.roots);
        assert!((done.eigenvalue - spectrum[0]).abs() < 1e-12);
        let spent = problem.products.get() - early.search.products;
        assert_eq!(done.search.products, spent);
        let image = problem.hessian_vector(&done.direction).expect("Hv");
        let residual = axpy(&image, -done.eigenvalue, &done.direction).expect("residual");
        assert!(norm(&residual) <= 1e-9, "{:e}", norm(&residual));

        // The guards are held to the looser of the tolerance and
        // `GUARD_TOLERANCE`, so a solve at `GUARD_TOLERANCE` differs from the
        // one at `1e-9` in the lowest root's tolerance alone, and the tighter
        // spends no fewer products.
        let loose = lowest_mode(&Ctx::new(), &problem, 60, GUARD_TOLERANCE).expect("davidson");
        assert!(loose.converged);
        assert!(loose.search.products < done.search.products);
        assert!((loose.eigenvalue - spectrum[0]).abs() < GUARD_TOLERANCE);
    }

    /// **A supplied direction bounds the answer and does not replace the
    /// search.** The shell's uniform vector, which no other start spans (the
    /// fixture of the test above), is handed over. After a single iteration
    /// the eigenvalue is already at or below the curvature along it. And when
    /// that direction is an exact eigenvector that is *not* the lowest — the
    /// chain is shifted to put a negative root below it, as the boron atom's
    /// spin-flip Hessian has below its spin rotation — the lower root is still
    /// the one returned: a single followed root would stop on the supplied
    /// eigenvector with a zero residual.
    #[test]
    fn a_supplied_direction_bounds_the_result_and_is_not_taken_for_the_lowest() {
        for shift in [0.0, -1.0] {
            let mut problem = hidden(80, 10, 0.01, 0.05, 1.5);
            for i in 0..80 {
                problem.matrix[i + problem.n * i] += shift;
                problem.preconditioner[i] += shift;
            }
            let mut uniform = vec![0.0; 90];
            for value in &mut uniform[80..] {
                *value = 3.0;
            }
            let flat = problem.curvature(&uniform);
            assert!(flat.abs() < 1e-12, "the supplied direction is not flat");
            problem.starts = vec![uniform, vec![0.0; 90]];
            let spectrum = problem.spectrum();

            let first = lowest_mode(&Ctx::new(), &problem, 1, 1e-5).expect("davidson");
            assert!(first.eigenvalue <= flat + 1e-12, "{:e}", first.eigenvalue);
            // The zero start is ignored, not counted.
            assert_eq!(first.search.supplied_starts, 1);

            let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect("davidson");
            assert!(mode.converged);
            assert!(
                (mode.eigenvalue - spectrum[0]).abs() < 1e-9,
                "shift {shift}: found {:e}, dense {:e}",
                mode.eigenvalue,
                spectrum[0]
            );
            if shift < 0.0 {
                assert!(spectrum[0] < -0.1 && mode.eigenvalue < -0.1);
            }
        }
    }

    /// **A rotation space of at most [`MAX_SUBSPACE`] parameters is
    /// diagonalized, not searched**: one product per parameter in a single
    /// iteration, the record exhaustive, and the eigenvalue the dense one at
    /// the production tolerance, at a loose one, and at a tolerance no
    /// residual can meet — where the solve still says converged, because an
    /// exact answer is not an unresolved one. One parameter more and it is a
    /// search again, never exhaustive.
    #[test]
    fn a_small_space_is_diagonalized_and_a_larger_one_says_it_was_searched() {
        for n in [1, 2, 3, 5, 9, 16, 17, 33, MAX_SUBSPACE] {
            for tolerance in [1e-5, 1e-2, 0.0] {
                let problem = Dense::new(n, |i, j| {
                    if i == j {
                        1.0 + 0.3 * ((7 * i) % 5) as f64
                    } else {
                        0.4 / (1.0 + i.abs_diff(j) as f64)
                    }
                });
                let want = problem.spectrum()[0];
                let mode = lowest_mode(&Ctx::new(), &problem, 200, tolerance).expect("davidson");
                assert!(mode.search.exhaustive, "{n}: {:?}", mode.search);
                assert!(mode.converged, "{n} at {tolerance:e}: {:?}", mode.search);
                assert_eq!(mode.iterations, 1);
                assert_eq!(mode.search.restarts, 0);
                assert_eq!(mode.search.roots as usize, n.min(FOLLOWED_ROOTS));
                assert_eq!(mode.search.starts as usize, n);
                assert_eq!(mode.search.products as usize, n);
                assert_eq!(problem.products.get() as usize, n);
                assert!(
                    (mode.eigenvalue - want).abs() < 1e-12,
                    "{n}: {:e} vs {want:e}",
                    mode.eigenvalue
                );
                let image = problem.hessian_vector(&mode.direction).expect("Hv");
                let residual = axpy(&image, -mode.eigenvalue, &mode.direction).expect("residual");
                assert!(norm(&residual) < 1e-12, "{n}: {:e}", norm(&residual));
            }
        }
        let problem = hidden(39, 10, 0.04, 0.05, 1.3);
        assert_eq!(problem.n, MAX_SUBSPACE + 1);
        let mode = lowest_mode(&Ctx::new(), &problem, 200, 1e-9).expect("davidson");
        assert!(mode.converged && !mode.search.exhaustive);
        assert!(mode.eigenvalue.abs() < 1e-12);
    }

    /// **The miss a search makes cannot happen in a space it does not
    /// search.** The operator of the pinned limit below — a zero mode in a
    /// stiff shell behind a chain the starts resolve at once — cut down to
    /// 30, 33, 40, 46 and 48 parameters. Returning as soon as its four roots
    /// were resolved, the solve gave the chain's `+0.83`, converged, for each
    /// of them; seeded with every coordinate it gives the zero, and the same
    /// when the uniform vector is supplied, which the spanned space already
    /// holds. At 49 parameters it is the search again, and the miss with it:
    /// the cliff is at [`MAX_SUBSPACE`], and `exhaustive` is what tells the
    /// two sides apart.
    #[test]
    fn a_hidden_mode_is_found_in_every_space_small_enough_to_diagonalize() {
        for chain in [20, 23, 30, 36, 38] {
            let mut problem = hidden(chain, 10, 0.01, 0.05, 1.5);
            assert!(problem.n <= MAX_SUBSPACE);
            let spectrum = problem.spectrum();
            assert!(spectrum[0].abs() < 1e-12 && spectrum[1] > 0.8, "fixture");
            for supplied in [false, true] {
                if supplied {
                    let mut uniform = vec![0.0; problem.n];
                    for value in &mut uniform[chain..] {
                        *value = 1.0;
                    }
                    problem.starts = vec![uniform];
                }
                for tolerance in [1e-3, 1e-5, 1e-8] {
                    let mode = lowest_mode(&Ctx::new(), &problem, 60, tolerance).expect("davidson");
                    assert!(
                        mode.converged && mode.search.exhaustive && mode.eigenvalue.abs() < 1e-12,
                        "{} parameters at {tolerance:e}: {:e}; {:?}",
                        problem.n,
                        mode.eigenvalue,
                        mode.search
                    );
                    assert_eq!(mode.search.starts as usize, problem.n);
                    assert_eq!(mode.search.supplied_starts, u32::from(supplied));
                }
            }
        }

        let problem = hidden(39, 10, 0.01, 0.05, 1.5);
        assert_eq!(problem.n, MAX_SUBSPACE + 1);
        let spectrum = problem.spectrum();
        assert!(spectrum[0].abs() < 1e-12 && spectrum[1] > 0.8, "fixture");
        let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect("davidson");
        assert!(mode.converged && !mode.search.exhaustive);
        assert!(
            (mode.eigenvalue - spectrum[1]).abs() < 1e-5,
            "the 49-parameter operator is no longer missed: {:e}; {:?}",
            mode.eigenvalue,
            mode.search
        );
    }

    /// A solve cut off by its iteration cap reports the work it did and no
    /// more: the products are the operator's own count at every cap, a longer
    /// solve repeats a shorter one's record and adds to it, and no restart is
    /// counted that the returned eigenvalue did not come after.
    #[test]
    fn a_capped_solve_reports_exactly_the_work_it_did() {
        let mut before: Option<Search> = None;
        let mut restarted = false;
        for cap in 1..=30 {
            let problem = chain(200, 0.01, 0.4);
            let mode = lowest_mode(&Ctx::new(), &problem, cap, 1e-11).expect("davidson");
            assert_eq!(mode.search.products, problem.products.get(), "cap {cap}");
            if mode.converged {
                break;
            }
            assert_eq!(mode.iterations, cap);
            if let Some(earlier) = before {
                assert_eq!(mode.search.starts, earlier.starts);
                assert!(mode.search.products > earlier.products, "cap {cap}");
                assert!(
                    mode.search.products <= earlier.products + 4 + 1,
                    "cap {cap}"
                );
                let collapsed = mode.search.restarts - earlier.restarts;
                assert!(collapsed <= 1, "cap {cap}");
                // A restart re-adds the dense start, which costs a product;
                // without one an iteration adds at most a correction a root.
                if collapsed == 0 {
                    assert!(mode.search.products <= earlier.products + 4, "cap {cap}");
                }
                restarted |= collapsed == 1;
            } else {
                assert_eq!(mode.search.restarts, 0);
                assert_eq!(mode.search.products, mode.search.starts);
            }
            before = Some(mode.search);
        }
        assert!(
            restarted,
            "the fixture should restart inside thirty iterations"
        );
    }

    /// A class holding core rotations has curvatures of hundreds of Hartree,
    /// and the small-matrix eigensolver, which stops on an absolute 1e-14,
    /// does not resolve it. Magnesium's closed shell in a minimal basis failed
    /// its stability analysis that way once small classes were diagonalized
    /// outright: two 1s rotations came out one unit in the last place apart
    /// at 192.94 Ha with half a unit, 2^-46, between them. That is above the
    /// threshold, and a rotation of the pair changes neither in binary64, so
    /// the sweeps repeat without end. The matrix below is that pair, taken
    /// from the failing solve, beside one soft coordinate. The plain solve is
    /// required to fail on it so that this test keeps meaning something.
    #[test]
    fn a_class_with_core_rotations_is_solved_at_its_own_scale() {
        let lower = f64::from_bits(0x4068_1E19_CC13_94C8);
        let upper = f64::from_bits(0x4068_1E19_CC13_94C9);
        let between = f64::from_bits(0x3D10_0000_0000_0000);
        assert!((lower - 192.940_649_069_065_56).abs() < 1e-12 && upper > lower);
        assert_eq!(between.to_bits(), (2.0_f64).powi(-46).to_bits());
        let soft = 1.171_875;
        let n = 3;
        let problem = Dense::new(n, |i, j| match (i.min(j), i.max(j)) {
            (0, 0) => soft,
            (1, 1) => lower,
            (2, 2) => upper,
            (1, 2) => between,
            _ => 0.0,
        });
        let dense = Matrix::from_col_major(n, n, problem.matrix.clone()).expect("dense");
        assert!(
            matches!(
                linalg::eigh(&Ctx::new(), &dense),
                Err(QError::Numeric { .. })
            ),
            "the plain solve resolves this matrix: the test no longer reaches the rescaled one"
        );
        let (values, vectors) = eigh_at_its_scale(&Ctx::new(), &dense).expect("rescaled");
        assert_eq!(values[0].to_bits(), soft.to_bits());
        assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
        // Each pair against the matrix itself, to rounding at its scale.
        for (k, value) in values.iter().enumerate() {
            for i in 0..n {
                let image: f64 = (0..n).map(|j| dense.get(i, j) * vectors.get(j, k)).sum();
                assert!((image - value * vectors.get(i, k)).abs() < 1e-11, "{k} {i}");
            }
        }
        let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect("analysis");
        assert!(mode.converged && mode.search.exhaustive);
        // Through the analysis the matrix is projected on normalized starts,
        // so the value agrees to rounding, not to the bit.
        assert!(
            (mode.eigenvalue - soft).abs() < 1e-12,
            "{}",
            mode.eigenvalue
        );
    }

    /// A matrix the solver resolves as it stands comes back exactly as the
    /// solver gives it: nothing that ran before is recomputed another way.
    #[test]
    fn a_matrix_the_solver_resolves_is_not_rescaled() {
        let problem = chain(12, 0.01, 0.4);
        let dense = Matrix::from_col_major(12, 12, problem.matrix.clone()).expect("dense");
        let plain = linalg::eigh(&Ctx::new(), &dense).expect("plain");
        let ours = eigh_at_its_scale(&Ctx::new(), &dense).expect("ours");
        assert_eq!(plain.0, ours.0);
        assert_eq!(plain.1.as_slice(), ours.1.as_slice());
    }

    /// The record of an analysis is the records of its classes added up, and
    /// it is exhaustive only when every class was.
    #[test]
    fn records_add_up_and_stay_exhaustive_only_together() {
        let small = lowest_mode(&Ctx::new(), &chain(12, 0.01, 0.4), 60, 1e-5)
            .expect("davidson")
            .search;
        let large = lowest_mode(&Ctx::new(), &chain(200, 0.01, 0.4), 60, 1e-5)
            .expect("davidson")
            .search;
        assert!(small.exhaustive && !large.exhaustive);
        assert_eq!(Search::NONE.and(small), small);
        assert_eq!(small.and(Search::NONE), small);
        assert!(small.and(small).exhaustive);
        let both = small.and(large);
        assert_eq!(both, large.and(small));
        assert!(!both.exhaustive);
        assert_eq!(both.starts, small.starts + large.starts);
        assert_eq!(both.supplied_starts, 0);
        assert_eq!(both.roots, 8);
        assert_eq!(
            both.roots_converged,
            small.roots_converged + large.roots_converged
        );
        assert_eq!(both.products, small.products + large.products);
        assert_eq!(both.restarts, large.restarts);
        let full = Search {
            products: u32::MAX,
            ..large
        };
        assert_eq!(full.and(large).products, u32::MAX);
    }

    /// A tight tolerance is reachable, across a restart. Independence of a
    /// correction used to be judged on its length, so a solve stalled,
    /// unconverged, once its residual fell near `1e-6`. The chain is coupled
    /// strongly enough that its roots take more vectors than the subspace
    /// holds.
    #[test]
    fn a_tight_tolerance_is_met() {
        let problem = chain(200, 0.01, 0.4);
        let mode = lowest_mode(&Ctx::new(), &problem, 200, 1e-11).expect("davidson");
        assert!(mode.converged, "{:?}", mode.search);
        assert!((mode.eigenvalue - problem.spectrum()[0]).abs() < 1e-12);
        let image = problem.hessian_vector(&mode.direction).expect("Hv");
        let residual = axpy(&image, -mode.eigenvalue, &mode.direction).expect("residual");
        assert!(norm(&residual) <= 1e-11, "{:e}", norm(&residual));
        assert!(mode.search.restarts > 0, "the fixture should restart");
    }

    /// The record counts what was spent: products by the operator's own count,
    /// and starts as the dense vector, the fourteen chain coordinates softer
    /// than the shell, and the shell's twelve — two inside the sixteen and the
    /// ten that complete it. The one channel's softest coordinate is already
    /// among them.
    #[test]
    fn the_record_counts_what_was_spent() {
        let problem = hidden(40, 12, 0.03, 0.05, 1.3);
        let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-6).expect("davidson");
        assert_eq!(mode.search.products, problem.products.get());
        assert_eq!(mode.search.starts, 1 + 14 + 12);
        assert_eq!(mode.search.supplied_starts, 0);
        // Every iteration extends by at most one correction per followed
        // root, and a restart puts the dense vector back.
        assert!(
            mode.search.products <= mode.search.starts + 4 * mode.iterations + mode.search.restarts
        );
        // Twice the same solve is the same bits.
        let again = lowest_mode(&Ctx::new(), &problem, 60, 1e-6).expect("davidson");
        assert_eq!(mode.eigenvalue.to_bits(), again.eigenvalue.to_bits());
        assert_eq!(mode.search, again.search);
        for (x, y) in mode.direction[0]
            .as_slice()
            .iter()
            .zip(again.direction[0].as_slice())
        {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    /// Refusals: a start of another shape or with a value that is not a
    /// number, a subspace larger than the whole budget, and cancellation
    /// before the first product.
    #[test]
    fn unusable_starts_an_impossible_budget_and_cancellation_are_refused() {
        let mut problem = hidden(30, 10, 0.04, 0.05, 1.3);
        problem.starts = vec![vec![1.0; 39]];
        let error = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect_err("shape");
        assert!(
            matches!(&error, QError::Numeric { operation, .. } if operation == "stability/start")
        );
        let mut bad = vec![1.0; 40];
        bad[7] = f64::NAN;
        problem.starts = vec![bad];
        let error = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect_err("finite");
        assert!(
            matches!(&error, QError::Numeric { operation, .. } if operation == "stability/start")
        );
        assert_eq!(problem.products.get(), 0);

        // More directions than the subspace has room for are refused, not
        // dropped; the most admitted are taken.
        let mut problem = hidden(30, 10, 0.04, 0.05, 1.3);
        let direction = |k: usize| -> Vec<f64> {
            let mut unit = vec![0.0; 40];
            unit[k] = 1.0;
            unit
        };
        problem.starts = (0..=MAX_SUPPLIED_STARTS).map(direction).collect();
        let error = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect_err("too many");
        assert!(matches!(&error, QError::Numeric { operation, message }
                if operation == "stability/start" && message.contains("9 soft directions")));
        assert_eq!(problem.products.get(), 0);
        problem.starts.pop();
        let mode = lowest_mode(&Ctx::new(), &problem, 60, 1e-5).expect("admitted");
        assert_eq!(mode.search.supplied_starts as usize, MAX_SUPPLIED_STARTS);

        // The quote: at a restart the subspace and its images (2·48), the
        // sixteen vectors that replace them, four pairs with residuals and
        // four corrections, eight supplied starts, and four more.
        let problem = hidden(30, 10, 0.04, 0.05, 1.3);
        let bytes = workspace_bytes(40).expect("quote");
        assert_eq!(bytes, 40 * 8 * (96 + 16 + 12 + 8 + 4));
        let small = Ctx::new().with_memory_limit(bytes - 1);
        let error = lowest_mode(&small, &problem, 60, 1e-5).expect_err("budget");
        assert!(
            matches!(error, QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == bytes)
        );
        assert_eq!(problem.products.get(), 0);
        // Admitted at exactly the quote, and nothing is left reserved.
        let exact = Ctx::new().with_memory_limit(bytes);
        assert!(
            lowest_mode(&exact, &problem, 60, 1e-5)
                .expect("fits")
                .converged
        );
        assert_eq!(exact.memory().used(), 0);
        // Against what the budget has left, not against the whole of it: one
        // byte held elsewhere and the same quote no longer fits.
        exact.memory().reserve(1).expect("a byte");
        let before = problem.products.get();
        let error = lowest_mode(&exact, &problem, 60, 1e-5).expect_err("what is left");
        assert!(matches!(
            error,
            QError::MemoryExceeded { requested_bytes, available_bytes }
                if requested_bytes == bytes && available_bytes == bytes - 1
        ));
        assert_eq!(problem.products.get(), before);
        exact.memory().release(1);
        assert!(lowest_mode(&exact, &problem, 60, 1e-5).is_ok());
        // A quote past `u64` is refused even by a budget with no limit.
        assert_eq!(workspace_bytes(usize::MAX), None);
        assert!(matches!(
            admit(&Ctx::new(), usize::MAX),
            Err(QError::MemoryExceeded {
                requested_bytes: u64::MAX,
                ..
            })
        ));

        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        let before = problem.products.get();
        let error = lowest_mode(&cancelled, &problem, 60, 1e-5).expect_err("cancelled");
        assert!(matches!(error, QError::Cancelled { .. }));
        assert_eq!(problem.products.get(), before);
    }

    /// The analysis quote counts the rotations the operators themselves have.
    ///
    /// Water in a minimal basis: seven functions, and an orbital frame of
    /// seven columns or, with the last dropped as a projected overlap would
    /// drop it, six. The rotation counts are written out by hand for five
    /// and four occupied orbitals and compared with the preconditioner of
    /// every operator an analysis builds; the quote is those counts at 136
    /// vectors of eight bytes, beside eight seven-square matrices a channel.
    #[test]
    fn the_analysis_quote_counts_the_rotations_of_the_operators_it_admits() {
        use crate::soscf::tests::{converged_fock, fixture};
        use crate::soscf::{
            Rhf, RhfComplex, RhfTriplet, RhfTripletComplex, Rohf, RohfComplex, SpinFlip, Uhf,
            UhfComplex,
        };

        let f = fixture();
        assert_eq!((f.nbf, f.n_occ), (7, 5));
        let fock = converged_fock(&f);
        let reduced = {
            let mut frame = Matrix::zeros(7, 6);
            for column in 0..6 {
                for row in 0..7 {
                    frame.set(row, column, f.coefficients.get(row, column));
                }
            }
            frame
        };
        let all = Classes::default();
        let collinear = Classes {
            spin_flip: false,
            ..all
        };
        let operator = |channels: u64| channels * 8 * 7 * 7 * 8;
        let vectors = |parameters: u64| parameters * 136 * 8;
        // (orbitals, closed shell, own-spin unrestricted, spin-flip,
        // restricted open): 5 x 2; 5 x 2 + 4 x 3; 5 x 3 + 4 x 2; 1 x 4 + 2 x 4
        // + 2 x 1. And with one virtual fewer.
        for (frame, closed, own, flip, open) in
            [(&f.coefficients, 10, 22, 23, 14), (&reduced, 5, 13, 14, 9)]
        {
            let orbitals = frame.cols();
            let (ctx, eri) = (&f.ctx, &f.eri);
            let pair = [&fock, &fock];
            let count = |problem: &dyn SecondOrder| dimension(&problem.preconditioner());

            let restricted = Determinant::Restricted { occupied: 5 };
            assert_eq!(restricted.parameters(orbitals, all), Some(closed));
            for built in [
                count(&Rhf::new(ctx, &fock, frame, 5, eri).expect("singlet")),
                count(&RhfTriplet::new(ctx, &fock, frame, 5, eri).expect("triplet")),
                count(&RhfComplex::new(ctx, &fock, frame, 5, eri).expect("complex")),
                count(&RhfTripletComplex::new(ctx, &fock, frame, 5, eri).expect("flip")),
            ] {
                assert_eq!(built, closed);
            }
            assert_eq!(
                analysis_bytes(7, orbitals, restricted, all),
                Some(operator(1) + vectors(closed as u64))
            );

            let unrestricted = Determinant::Unrestricted { alpha: 5, beta: 4 };
            let frames = [frame, frame];
            assert_eq!(
                count(&Uhf::new(ctx, pair, frames, [5, 4], eri).expect("real")),
                own
            );
            assert_eq!(
                count(&UhfComplex::new(ctx, pair, frames, [5, 4], eri).expect("complex")),
                own
            );
            assert_eq!(
                count(&SpinFlip::new(ctx, pair, frames, [5, 4], eri).expect("flip")),
                flip
            );
            assert_eq!(unrestricted.parameters(orbitals, collinear), Some(own));
            assert_eq!(unrestricted.parameters(orbitals, all), Some(flip));
            assert_eq!(
                analysis_bytes(7, orbitals, unrestricted, all),
                Some(operator(2) + vectors(flip as u64))
            );
            assert_eq!(
                analysis_bytes(7, orbitals, unrestricted, collinear),
                Some(operator(2) + vectors(own as u64))
            );

            let shared = Determinant::RestrictedOpen { alpha: 5, beta: 4 };
            assert_eq!(
                count(&Rohf::new(ctx, pair, frame, [5, 4], eri).expect("real")),
                open
            );
            assert_eq!(
                count(&RohfComplex::new(ctx, pair, frame, [5, 4], eri).expect("complex")),
                open
            );
            assert_eq!(shared.parameters(orbitals, collinear), Some(open));
            assert_eq!(shared.parameters(orbitals, all), Some(flip));
            assert_eq!(
                analysis_bytes(7, orbitals, shared, all),
                Some(operator(2) + vectors(flip as u64))
            );
        }
    }

    /// The bound a planner uses, and the admission the drivers make with it.
    #[test]
    fn the_analysis_is_admitted_whole_against_what_is_left() {
        let all = Classes::default();
        let operator = |channels: u64| channels * 8 * 7 * 7 * 8;
        let vectors = |parameters: u64| parameters * 136 * 8;
        // A frame of every function is the bound a planner uses: no smaller
        // frame asks for more.
        for determinant in [
            Determinant::Restricted { occupied: 5 },
            Determinant::Unrestricted { alpha: 5, beta: 4 },
            Determinant::RestrictedOpen { alpha: 5, beta: 4 },
        ] {
            let bound = analysis_bytes(7, 7, determinant, all).expect("bound");
            for orbitals in 5..7 {
                assert!(analysis_bytes(7, orbitals, determinant, all).expect("quote") <= bound);
            }
            // An occupation the frame cannot hold has no quote.
            assert_eq!(analysis_bytes(7, 4, determinant, all), None);
        }
        assert_eq!(
            analysis_bytes(7, 7, Determinant::RestrictedOpen { alpha: 4, beta: 5 }, all),
            None
        );

        // Admitted whole, against what the budget has left, and not held.
        let unrestricted = Determinant::Unrestricted { alpha: 5, beta: 4 };
        let bytes = operator(2) + vectors(23);
        let exact = Ctx::new().with_memory_limit(bytes);
        admit_analysis(&exact, 7, 7, unrestricted, all).expect("fits");
        assert_eq!(exact.memory().used(), 0);
        exact.memory().reserve(1).expect("a byte");
        assert!(matches!(
            admit_analysis(&exact, 7, 7, unrestricted, all),
            Err(QError::MemoryExceeded { requested_bytes, available_bytes })
                if requested_bytes == bytes && available_bytes == bytes - 1
        ));
        exact.memory().release(1);
        // A quote that cannot be formed is refused by an unlimited budget.
        let huge = Determinant::Restricted {
            occupied: usize::MAX / 2,
        };
        assert!(matches!(
            admit_analysis(&Ctx::new(), 7, usize::MAX, huge, all),
            Err(QError::MemoryExceeded {
                requested_bytes: u64::MAX,
                ..
            })
        ));
    }

    /// The opt-in X2C and model-potential analyses are not admitted whole:
    /// they reserve a solver class of their own and each class of rotations
    /// is admitted when it is reached. Both routes stop at 32 functions,
    /// where the largest analysis of any occupation at all is the spin-flip
    /// class of thirty-two alpha electrons and no beta one, 32 x 32
    /// rotations over two channels: 1,245,184 bytes, under a thirteenth of
    /// the smaller class.
    #[test]
    fn no_analysis_on_the_bounded_routes_outgrows_their_solver_class() {
        let functions = crate::x2c::MAX_AOS;
        assert_eq!(functions, 32);
        let all = Classes::default();
        let mut largest = 0;
        for alpha in 0..=functions {
            for beta in 0..=alpha {
                let mut determinants = vec![
                    Determinant::Unrestricted { alpha, beta },
                    Determinant::RestrictedOpen { alpha, beta },
                ];
                if alpha == beta {
                    determinants.push(Determinant::Restricted { occupied: alpha });
                }
                for determinant in determinants {
                    let bytes =
                        analysis_bytes(functions, functions, determinant, all).expect("quote");
                    largest = largest.max(bytes);
                }
            }
        }
        assert_eq!(largest, 2 * 8 * 32 * 32 * 8 + 136 * 8 * (32 * 32));
        assert_eq!(largest, 1_245_184);
        let class = crate::x2c::stability::WORKSPACE_BYTES
            .min(crate::model::extended::stability::WORKSPACE_BYTES);
        assert_eq!(class, 16 << 20);
        assert!(13 * largest < class);
    }
}

#[cfg(test)]
mod empty_space_tests {
    use super::*;

    /// A problem with no rotation parameters at all.
    struct Empty;

    impl SecondOrder for Empty {
        fn gradient(&self) -> Result<Rotation> {
            Ok(vec![Matrix::zeros(0, 1)])
        }
        fn hessian_vector(&self, _kappa: &Rotation) -> Result<Rotation> {
            panic!("the Hessian must never be applied when there is nothing to rotate")
        }
        fn preconditioner(&self) -> Rotation {
            vec![Matrix::zeros(0, 1)]
        }
    }

    /// Hydrogen in a minimal basis has one orbital and no virtual: there is no
    /// rotation to take, so stability analysis must answer "stable" without
    /// touching the Hessian. Treating this as an error is what it did first, and
    /// it took down five unrelated tests.
    #[test]
    fn an_empty_rotation_space_is_stable_and_costs_nothing() {
        let mode = lowest_mode(&Ctx::new(), &Empty, 40, 1e-5).expect("must not error");
        assert!(mode.converged);
        assert!(!mode.is_unstable(DEFAULT_THRESHOLD));
        assert_eq!(mode.iterations, 0, "no Hessian products should be spent");
    }
}
