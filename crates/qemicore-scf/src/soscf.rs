//! Second-order SCF: Newton steps in the orbital-rotation parameters.
//!
//! # Why DIIS is not enough
//!
//! DIIS extrapolates a sequence of Fock matrices. It has no model of the energy
//! surface, so when two states are nearly degenerate it can settle into an orbit
//! between them rather than descending — the residual stops falling and stops
//! rising, and the iteration limit arrives with nothing wrong except that no
//! answer was found. Measured here on CN/STO-3G: sixty UHF iterations, residual
//! pinned near `4.5e-2`, the energy wandering in the fifth decimal.
//!
//! Raising the iteration limit does not help, because the sequence is not
//! converging slowly — it is not converging. Neither does a better guess: the
//! problem is the *step rule*, not the starting point.
//!
//! # What this does instead
//!
//! Parameterize the orbitals by a rotation, `C(κ) = C exp(K)`, where `K` is
//! skew-symmetric with the occupied–virtual block `κ`. The energy is then an
//! ordinary smooth function of `κ`, and the SCF problem becomes minimization:
//! build the gradient and take a Newton step.
//!
//! The Hessian is never formed. Its action on a trial vector is one Fock build
//! — the same kernel the SCF already runs each cycle — so the step is found by
//! conjugate gradient at a cost of a few ordinary iterations. That matters
//! because the full Hessian is `(n_occ · n_virt)²` and would dominate storage
//! for anything past a toy.
//!
//! # Trust region, not line search
//!
//! Far from a minimum the Hessian is routinely indefinite, and a plain Newton
//! step then walks *uphill* toward a saddle — the SCF equivalent of converging
//! to an excited state. The Steihaug–Toint truncated CG in [`newton_step`]
//! handles this directly: it stops at the trust-region boundary the moment it
//! meets a direction of negative curvature, so an indefinite Hessian yields a
//! bounded descent step rather than a wrong one.
//!
//! # Scope
//!
//! RHF, UHF and ROHF. The ROHF problem ([`Rohf`], [`rotate_rohf`]) came later
//! than the other two and needed its own treatment — the effective Fock
//! matrix's diagonal blocks are convention-dependent (see [`crate::rohf`]), so
//! its orbital gradient is built from the spin Fock matrices directly and the
//! redundant open-open rotations are projected out rather than inherited. (An
//! earlier version of this header claimed ROHF was deliberately absent; it
//! outlived the code it described, which is the drift the method cards exist
//! to catch — prose in module headers has no gate.)
//!
//! All reference Hessians consume the shared [`TwoElectron`] contraction
//! interface, without requiring Gaussian ERI storage. They still describe real
//! orbital references with a real, spin-independent interaction; the imaginary
//! channels are stability probes, not complex SCF solvers. Providers must honor
//! the Coulomb/exchange symmetries assumed by these response formulas.
//! Constructors check compatible finite matrices, symmetric Fock matrices,
//! occupations and workspace admission before splitting orbital blocks. The
//! caller must supply a metric-orthonormal orbital frame and consistent Fock
//! matrices: no overlap, stationarity or physical-reference certificate is
//! inferred. Provider storage and Hessian-application scratch are additional to
//! constructor admission.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
#[cfg(test)]
use qemicore_ints::Repulsion;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::mean_field::{ResponseBlocks, TwoElectron};

mod deflation;
mod validate;
pub use deflation::{RescueRecord, SoftModeSettings, SoftModes};
pub(crate) use validate::reference_bytes as operator_bytes;

/// One orbital-rotation vector: one `n_virt × n_occ` block per spin channel.
///
/// RHF has one channel, UHF two. Keeping it a slice rather than a fixed pair
/// means the CG solver below is written once and neither driver can grow its own
/// copy of the linear algebra.
pub type Rotation = Vec<Matrix<f64>>;

/// An SCF flavour expressed as a minimization problem.
///
/// The three methods are exactly what a truncated-Newton solver needs, and
/// nothing else: no matrices are exposed, so the solver cannot accidentally
/// depend on the flavour.
pub trait SecondOrder {
    /// Energy gradient with respect to the orbital rotations.
    ///
    /// # Errors
    /// Propagates matrix failures.
    fn gradient(&self) -> Result<Rotation>;

    /// The Hessian's action on `kappa`, at the cost of one Fock build.
    ///
    /// # Errors
    /// Propagates integral and matrix failures, and cancellation.
    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation>;

    /// Diagonal Hessian approximation, used to precondition CG.
    ///
    /// The orbital-energy differences `ε_a − ε_i`: crude, free, and enough to
    /// take the condition number out of the dominant term.
    fn preconditioner(&self) -> Rotation;

    /// Rotations this flavour knows to be soft for a reason its diagonal does
    /// not show, for an eigenvalue search to start from.
    ///
    /// None by default. The orbital-energy differences of
    /// [`Self::preconditioner`] are where a subspace search looks first, and a
    /// mode that is soft only through its two-electron coupling does not show
    /// there: the search can converge on another root and never meet it
    /// ([`crate::stability::lowest_mode`]). A flavour that knows such a
    /// direction analytically names it here. Starting vectors and nothing
    /// more: they need be neither normalized, nor eigenvectors, nor
    /// independent, and a zero one is ignored.
    ///
    /// # Errors
    /// Propagates matrix failures and cancellation.
    fn soft_directions(&self) -> Result<Vec<Rotation>> {
        Ok(Vec::new())
    }
}

/// Smallest preconditioner entry admitted.
///
/// The diagonal Hessian goes through zero when an occupied and a virtual orbital
/// become degenerate — which is the situation second-order SCF exists to handle,
/// so it is not a rare case. Dividing by it unclamped turns the preconditioner
/// into a step-amplifier aimed at exactly the coordinate that is least trusted.
const MIN_PRECONDITIONER: f64 = 0.05;

/// When the drivers hand control to the second-order solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SecondOrderMode {
    /// Never. DIIS only, as before this module existed.
    Off,
    /// When DIIS stops making progress. The default.
    ///
    /// A rescue rather than a replacement, which is what makes it safe to enable
    /// by default: on a system DIIS handles, the arithmetic is untouched and the
    /// result is bit-for-bit what it was. It engages only where the alternative
    /// is `SCF_NO_CONV`.
    #[default]
    OnStall,
    /// From the second iteration onward. Mainly for testing the second-order
    /// path in isolation, where letting DIIS finish first would hide it.
    Always,
}

/// Second-order controls.
#[derive(Debug, Clone, Copy)]
pub struct SecondOrderSettings {
    /// When to hand over.
    pub mode: SecondOrderMode,
    /// Iterations without a meaningful residual improvement before
    /// [`SecondOrderMode::OnStall`] triggers.
    pub stall_iterations: u32,
    /// Fractional residual improvement that counts as progress.
    pub stall_improvement: f64,
    /// Maximum CG iterations — hence Fock builds — per Newton step.
    pub max_micro: usize,
    /// Initial trust radius, in rotation-norm units.
    pub initial_trust: f64,
    /// Largest trust radius the region may grow to.
    ///
    /// Capped well below π/2 because the rotation is periodic: a step large
    /// enough to swap an occupied and a virtual orbital wholesale is never a
    /// step the local quadratic model can justify.
    pub max_trust: f64,
    /// Iterations of residual history used to project the convergence rate.
    ///
    /// The window is the whole trade. Too short and the projection reacts to
    /// DIIS's ordinary sawtooth — a single bad iteration reads as a stalled run;
    /// measured on a CH₂ radical, a five-iteration window fires at iteration 8,
    /// while the same run's true rate only becomes apparent later. Too long and
    /// a doomed run burns most of its budget before anyone notices. Twelve was
    /// measured against four functionals on that radical: it fires between
    /// iterations 14 and 16, and its projections land within a few iterations of
    /// the truth.
    pub projection_window: u32,
}

impl Default for SecondOrderSettings {
    fn default() -> Self {
        Self {
            mode: SecondOrderMode::default(),
            stall_iterations: 8,
            stall_improvement: 0.05,
            max_micro: 20,
            initial_trust: 0.4,
            max_trust: 1.0,
            projection_window: 12,
        }
    }
}

/// Decides when DIIS should hand the run over to the Newton path.
///
/// Two independent reasons to hand over, because there are two ways for DIIS to
/// fail and only one of them looks like failure.
///
/// **Stalled.** Not "the residual rose" — an oscillating DIIS rises and falls
/// without going anywhere. What matters is whether the *best* residual so far
/// keeps improving. On CN/STO-3G the residual bounces around `4.5e-2` for sixty
/// iterations while never bettering its own record, which this catches and a
/// last-two-iterations comparison does not.
///
/// **Too slow to finish.** A run can descend steadily and still not reach the
/// convergence threshold inside the iteration budget, and the stall arm will
/// never fire on it — correctly, because it is not stuck. Measured on a CH₃
/// radical in STO-3G, PBE0 improves by about 9% per iteration and needs seventy
/// iterations against a sixty-iteration default; its longest run below the 5%
/// improvement threshold is five, three short of the eight the stall arm wants.
/// It therefore failed outright, while the Newton path converges it in thirteen.
///
/// The second arm projects the observed rate forward and hands over when the run
/// is not going to make it. That is a statement about the *budget*, so it can
/// only be made where the budget is known — which is why [`Stall::observe`]
/// takes the iteration limit and the convergence threshold rather than reading
/// them from settings it does not own.
#[derive(Debug)]
pub struct Stall {
    best: f64,
    since_improvement: u32,
    settings: SecondOrderSettings,
    /// The last `projection_window` residuals, oldest first.
    history: std::collections::VecDeque<f64>,
}

impl Stall {
    /// A detector that has seen nothing yet.
    #[must_use]
    pub fn new(settings: SecondOrderSettings) -> Self {
        Self {
            best: f64::INFINITY,
            since_improvement: 0,
            settings,
            history: std::collections::VecDeque::new(),
        }
    }

    /// Record a residual; returns true once the run should hand over.
    ///
    /// `iteration` is the one just completed, `max_iterations` the budget it is
    /// spending, and `convergence` the residual it has to reach.
    pub fn observe(
        &mut self,
        residual: f64,
        iteration: u32,
        max_iterations: u32,
        convergence: f64,
    ) -> bool {
        if residual < self.best * (1.0 - self.settings.stall_improvement) {
            self.best = residual;
            self.since_improvement = 0;
        } else {
            self.best = self.best.min(residual);
            self.since_improvement += 1;
        }

        let window = self.settings.projection_window as usize;
        self.history.push_back(residual);
        while self.history.len() > window {
            self.history.pop_front();
        }

        self.since_improvement >= self.settings.stall_iterations
            || self.will_miss_the_budget(residual, iteration, max_iterations, convergence)
    }

    /// Whether the observed rate says this run cannot converge in budget.
    ///
    /// Deliberately silent until a full window has been seen. The opening
    /// iterations of an SCF are not on the asymptotic rate — the residual falls
    /// by two orders in one step and then crawls — so projecting from them says
    /// nothing about what the run will do.
    fn will_miss_the_budget(
        &self,
        residual: f64,
        iteration: u32,
        max_iterations: u32,
        convergence: f64,
    ) -> bool {
        let window = self.settings.projection_window as usize;
        if self.history.len() < window || window == 0 {
            return false;
        }
        let Some(&past) = self.history.front() else {
            return false;
        };
        // Not descending is the other arm's business, and a run already at the
        // threshold needs no rescue.
        if !(past.is_finite() && past > 0.0 && residual > 0.0 && residual < past)
            || residual <= convergence
        {
            return false;
        }

        // Geometric rate per iteration over the window. A window of `w`
        // residuals spans `w − 1` iterations — the fencepost the audit caught:
        // the exponent was `1/w`, which overestimated the rate by one step's
        // worth and made every projection slightly optimistic. A window of one
        // spans no iterations at all, so no rate can be inferred from it.
        if window < 2 {
            return false;
        }
        let rate = (residual / past).powf(1.0 / (window - 1) as f64);
        let log_rate = rate.ln();
        if !log_rate.is_finite() || log_rate >= 0.0 {
            return false;
        }
        let remaining = (convergence / residual).ln() / log_rate;
        if !remaining.is_finite() {
            return false;
        }
        f64::from(iteration) + remaining > f64::from(max_iterations)
    }
}

/// Trust radius, updated from how well the quadratic model predicted reality.
#[derive(Debug)]
pub struct TrustRegion {
    radius: f64,
    max: f64,
}

impl TrustRegion {
    /// Start at the configured initial radius.
    #[must_use]
    pub fn new(settings: SecondOrderSettings) -> Self {
        Self {
            radius: settings.initial_trust.min(settings.max_trust),
            max: settings.max_trust,
        }
    }

    /// The current radius.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Update from the achieved versus predicted energy decrease.
    ///
    /// The thresholds are the textbook ones. `at_boundary` gates growth because
    /// a step that stopped short of the boundary was not limited by the radius,
    /// so widening it would buy nothing.
    pub fn update(&mut self, actual_decrease: f64, predicted_decrease: f64, at_boundary: bool) {
        // A model predicting no decrease says nothing about the radius. Treat it
        // as uninformative rather than dividing by it.
        if predicted_decrease <= 0.0 {
            self.radius = (self.radius * 0.25).max(MIN_TRUST);
            return;
        }
        let ratio = actual_decrease / predicted_decrease;
        if ratio < 0.25 {
            self.radius = (self.radius * 0.25).max(MIN_TRUST);
        } else if ratio > 0.75 && at_boundary {
            self.radius = (self.radius * 2.0).min(self.max);
        }
    }
}

/// Floor on the trust radius.
///
/// Below this a step cannot move the orbitals enough to matter, and shrinking
/// further only spends Fock builds confirming it.
const MIN_TRUST: f64 = 1e-4;

/// A step, with the model's prediction of what it buys.
#[derive(Debug, Clone)]
pub struct Step {
    /// The rotation to apply.
    pub kappa: Rotation,
    /// Energy decrease the quadratic model predicts. Non-negative by
    /// construction: CG only ever moves downhill on the model.
    pub predicted_decrease: f64,
    /// CG iterations spent, i.e. Fock builds.
    pub cg_iterations: u32,
    /// Whether the step stopped at the trust radius rather than converging.
    pub at_boundary: bool,
    /// Whether the CG budget ran out before the inexact-Newton tolerance was
    /// met, inside the radius: the symptom of an ill-conditioned system that
    /// [`SoftModes`] answers by deflating the softest Hessian modes.
    pub truncated: bool,
}

/// Solve `H κ = −g` inside a trust region, by Steihaug–Toint truncated CG.
///
/// Returns the step and its predicted energy decrease. `radius` bounds the step
/// norm; `max_cg` bounds the Fock builds spent.
///
/// # Errors
/// Propagates integral and matrix failures, and cancellation.
pub fn newton_step(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    radius: f64,
    max_cg: usize,
) -> Result<Step> {
    let gradient = problem.gradient()?;
    let gradient_norm = norm(&gradient);
    let precondition = problem.preconditioner();

    let mut z = zeros_like(&gradient);
    // r is the residual `−g − Hz`; at z = 0 that is just −g.
    let mut r = axpy(&z, -1.0, &gradient)?;
    let mut d = apply_preconditioner(&r, &precondition);
    let mut p = d.clone();
    let mut rd = dot(&r, &d);

    // Inexact Newton: solve the linear system only as tightly as the current
    // gradient justifies. Far out, a rough direction is worth as much as an
    // exact one and costs a fraction of the Fock builds.
    let tolerance = gradient_norm * (0.1_f64).min(gradient_norm.sqrt());

    for iteration in 0..u32::try_from(max_cg).unwrap_or(u32::MAX) {
        ctx.check_cancelled()?;
        let hp = problem.hessian_vector(&p)?;
        let curvature = dot(&p, &hp);

        // Negative curvature: the model is unbounded below along p, so the best
        // point in the region is on its boundary. This is the branch that keeps
        // an indefinite Hessian from producing an uphill Newton step.
        if curvature <= 0.0 {
            let tau = boundary_step(&z, &p, radius);
            let kappa = axpy(&z, tau, &p)?;
            return finish(ctx, problem, kappa, &gradient, iteration + 1, (true, false));
        }

        let alpha = rd / curvature;
        let next = axpy(&z, alpha, &p)?;

        if norm(&next) >= radius {
            let tau = boundary_step(&z, &p, radius);
            let kappa = axpy(&z, tau, &p)?;
            return finish(ctx, problem, kappa, &gradient, iteration + 1, (true, false));
        }

        z = next;
        r = axpy(&r, -alpha, &hp)?;
        if norm(&r) <= tolerance {
            return finish(ctx, problem, z, &gradient, iteration + 1, (false, false));
        }

        d = apply_preconditioner(&r, &precondition);
        let rd_next = dot(&r, &d);
        let beta = rd_next / rd;
        rd = rd_next;
        p = axpy(&d, beta, &p)?;
    }

    let spent = u32::try_from(max_cg).unwrap_or(u32::MAX);
    finish(ctx, problem, z, &gradient, spent, (false, true))
}

/// Package a step and evaluate the model's predicted decrease.
///
/// The prediction costs one extra Hessian-vector product. It is worth it: it is
/// the denominator of the trust-region ratio, and without it the radius would be
/// updated on a guess.
fn finish(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    kappa: Rotation,
    gradient: &Rotation,
    cg_iterations: u32,
    (at_boundary, truncated): (bool, bool),
) -> Result<Step> {
    ctx.check_cancelled()?;
    let hk = problem.hessian_vector(&kappa)?;
    // m(κ) = g·κ + ½ κ·Hκ, and the decrease is −m(κ).
    let predicted_decrease = -(dot(gradient, &kappa) + 0.5 * dot(&kappa, &hk));
    Ok(Step {
        kappa,
        predicted_decrease,
        cg_iterations,
        at_boundary,
        truncated,
    })
}

/// `τ ≥ 0` such that `‖z + τp‖ = radius`.
///
/// The positive root of a quadratic in τ. Returns 0 when `p` vanishes, which
/// leaves the step where it is rather than producing a NaN.
pub(crate) fn boundary_step(z: &Rotation, p: &Rotation, radius: f64) -> f64 {
    let pp = dot(p, p);
    if pp <= 0.0 {
        return 0.0;
    }
    let zp = dot(z, p);
    let zz = dot(z, z);
    let discriminant = zp.mul_add(zp, pp * radius.mul_add(radius, -zz)).max(0.0);
    (-zp + discriminant.sqrt()) / pp
}

/// Apply the orbital rotation: `C ← C exp(K)`.
///
/// `K` is assembled skew-symmetric from `kappa`, so the result is exactly
/// orthonormal — see [`linalg::expm_skew`].
///
/// # Errors
/// Propagates matrix failures.
pub fn rotate(
    coefficients: &Matrix<f64>,
    kappa: &Matrix<f64>,
    n_occ: usize,
) -> Result<Matrix<f64>> {
    let n_mo = coefficients.cols();
    let mut k = Matrix::zeros(n_mo, n_mo);
    for (a_index, a) in (n_occ..n_mo).enumerate() {
        for i in 0..n_occ {
            let value = kappa.get(a_index, i);
            k.set(a, i, value);
            k.set(i, a, -value);
        }
    }
    coefficients.matmul(&linalg::expm_skew(&k)?)
}

/// Apply a ROHF rotation: one spatial rotation, shared by both spins.
///
/// The three blocks assemble into a single skew-symmetric generator over the
/// spatial orbitals, ordered `[closed | open | virtual]`.
///
/// # Errors
/// Propagates matrix failures.
pub fn rotate_rohf(
    coefficients: &Matrix<f64>,
    kappa: &Rotation,
    n_alpha: usize,
    n_beta: usize,
) -> Result<Matrix<f64>> {
    if kappa.len() != 3 {
        return Err(QError::Numeric {
            operation: "soscf/rotate-rohf".into(),
            message: format!("expected 3 blocks (co, cv, ov), got {}", kappa.len()),
        });
    }
    let n_mo = coefficients.cols();
    let n_closed = n_beta;
    let n_open = n_alpha - n_beta;
    let n_virtual = n_mo - n_alpha;

    let mut k = Matrix::zeros(n_mo, n_mo);
    for i in 0..n_closed {
        for t in 0..n_open {
            let value = kappa[0].get(t, i);
            k.set(n_closed + t, i, value);
            k.set(i, n_closed + t, -value);
        }
        for a in 0..n_virtual {
            let value = kappa[1].get(a, i);
            k.set(n_alpha + a, i, value);
            k.set(i, n_alpha + a, -value);
        }
    }
    for t in 0..n_open {
        for a in 0..n_virtual {
            let value = kappa[2].get(a, t);
            k.set(n_alpha + a, n_closed + t, value);
            k.set(n_closed + t, n_alpha + a, -value);
        }
    }
    coefficients.matmul(&linalg::expm_skew(&k)?)
}

// ---------------------------------------------------------------------------
// Vector arithmetic over the channel list.
//
// `Rotation` is a vector space, and both the CG solver here and the eigenvalue
// solver in `crate::stability` need it as one. These are `pub` so there is
// exactly one definition of what an inner product on rotations means — two
// solvers disagreeing about that would be a subtle and durable bug.
// ---------------------------------------------------------------------------

/// A zero rotation shaped like `v`.
#[must_use]
pub fn zeros_like(v: &Rotation) -> Rotation {
    v.iter()
        .map(|m| Matrix::zeros(m.rows(), m.cols()))
        .collect()
}

/// `a + factor · b`, channel by channel.
///
/// # Errors
/// Propagates shape mismatches.
pub fn axpy(a: &Rotation, factor: f64, b: &Rotation) -> Result<Rotation> {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.axpy(factor, y))
        .collect()
}

/// Inner product, accumulated in a fixed channel and index order.
#[must_use]
pub fn dot(a: &Rotation, b: &Rotation) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        for (p, q) in x.as_slice().iter().zip(y.as_slice().iter()) {
            acc += p * q;
        }
    }
    acc
}

/// Euclidean norm.
#[must_use]
pub fn norm(v: &Rotation) -> f64 {
    dot(v, v).sqrt()
}

/// `M⁻¹ r`, with `M` the clamped diagonal Hessian.
pub(crate) fn apply_preconditioner(r: &Rotation, diagonal: &Rotation) -> Rotation {
    r.iter()
        .zip(diagonal.iter())
        .map(|(row, d)| {
            let scaled: Vec<f64> = row
                .as_slice()
                .iter()
                .zip(d.as_slice().iter())
                .map(|(value, denominator)| value / denominator.abs().max(MIN_PRECONDITIONER))
                .collect();
            Matrix::from_col_major(row.rows(), row.cols(), scaled).unwrap_or_else(|_| row.clone())
        })
        .collect()
}

/// Split coefficients into occupied and virtual blocks.
pub(crate) fn split_blocks(coefficients: &Matrix<f64>, n_occ: usize) -> (Matrix<f64>, Matrix<f64>) {
    let nbf = coefficients.rows();
    let n_mo = coefficients.cols();
    let mut occupied = Matrix::zeros(nbf, n_occ);
    let mut virtual_ = Matrix::zeros(nbf, n_mo - n_occ);
    for mu in 0..nbf {
        for i in 0..n_occ {
            occupied.set(mu, i, coefficients.get(mu, i));
        }
        for (a_index, a) in (n_occ..n_mo).enumerate() {
            virtual_.set(mu, a_index, coefficients.get(mu, a));
        }
    }
    (occupied, virtual_)
}

/// The three MO blocks of a Fock matrix that the gradient and Hessian need.
struct Blocks {
    vo: Matrix<f64>,
    oo: Matrix<f64>,
    vv: Matrix<f64>,
}

impl Blocks {
    fn new(fock: &Matrix<f64>, occupied: &Matrix<f64>, virtual_: &Matrix<f64>) -> Result<Self> {
        let f_o = fock.matmul(occupied)?;
        let f_v = fock.matmul(virtual_)?;
        Ok(Self {
            vo: virtual_.transpose().matmul(&f_o)?,
            oo: occupied.transpose().matmul(&f_o)?,
            vv: virtual_.transpose().matmul(&f_v)?,
        })
    }

    /// `F_vv κ − κ F_oo`, the Hessian's one-electron part.
    fn rotate_terms(&self, kappa: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.vv.matmul(kappa)?.axpy(-1.0, &kappa.matmul(&self.oo)?)
    }

    /// `ε_a − ε_i` from the diagonals.
    fn energy_differences(&self) -> Matrix<f64> {
        let mut diagonal = Matrix::zeros(self.vv.rows(), self.oo.rows());
        for a in 0..self.vv.rows() {
            for i in 0..self.oo.rows() {
                diagonal.set(a, i, self.vv.get(a, a) - self.oo.get(i, i));
            }
        }
        diagonal
    }
}

/// `C_v κ C_oᵀ − C_o κᵀ C_vᵀ`: the first-order density change under an
/// *imaginary* rotation.
///
/// The antisymmetry is the whole story. A complex orbital rotation `exp(iΛ)`
/// with `Λ` real symmetric makes the density change purely imaginary, and a
/// Hermitian density with a real part and an imaginary part has the imaginary
/// part antisymmetric. Coulomb then vanishes identically — `J` contracts the
/// density against `(μν|λσ)`, which is symmetric in `λσ`, so an antisymmetric
/// density contributes nothing — and only exchange survives.
///
/// That is why a real solution can be stable among real rotations and still not
/// be a minimum: the two rotation classes see different operators.
fn response_density_imaginary(
    occupied: &Matrix<f64>,
    virtual_: &Matrix<f64>,
    kappa: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let left = virtual_.matmul(kappa)?.matmul(&occupied.transpose())?;
    left.axpy(-1.0, &left.transpose())
}

/// `C_v κ C_oᵀ + C_o κᵀ C_vᵀ`: the first-order density change under a rotation.
pub(crate) fn response_density(
    occupied: &Matrix<f64>,
    virtual_: &Matrix<f64>,
    kappa: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let left = virtual_.matmul(kappa)?.matmul(&occupied.transpose())?;
    left.axpy(1.0, &left.transpose())
}

// ---------------------------------------------------------------------------
// RHF
// ---------------------------------------------------------------------------

/// Closed-shell RHF as a second-order problem.
///
/// The factor of 4 throughout is the closed-shell orbital occupation: each
/// rotation moves two electrons, and the gradient counts the `ai` and `ia`
/// halves of the antisymmetric parameter.
pub struct Rhf<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: Matrix<f64>,
    virtual_: Matrix<f64>,
    blocks: Blocks,
    exact_exchange: f64,
}

impl<'a> Rhf<'a> {
    /// Build the problem at the current orbitals and Fock matrix.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        Self::with_exact_exchange(ctx, fock, coefficients, n_occ, eri, 1.0)
    }

    /// Build the problem for a method that keeps only `exact_exchange` of the
    /// exchange operator.
    ///
    /// The Newton step is only as good as the surface it is stepping on, and
    /// that surface is the one the *energy* defines. Building the response with
    /// full exchange while minimizing an energy that has none does not merely
    /// slow the step down: measured on SVWN over a four-carbon chain, the trust
    /// ratio alternated sign, the radius collapsed to its floor, and the run
    /// plateaued at the floor value instead of converging. Passing the fraction
    /// through turned the same case into 31 iterations.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn with_exact_exchange(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        eri: &'a dyn TwoElectron<Value = f64>,
        exact_exchange: f64,
    ) -> Result<Self> {
        validate::reference(ctx, &[fock], &[coefficients], &[n_occ], exact_exchange)?;
        let (occupied, virtual_) = split_blocks(coefficients, n_occ);
        let blocks = Blocks::new(fock, &occupied, &virtual_)?;
        Ok(Self {
            ctx,
            eri,
            occupied,
            virtual_,
            blocks,
            exact_exchange,
        })
    }
}

impl SecondOrder for Rhf<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![scaled(&self.blocks.vo, 4.0)])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let kappa = single(kappa)?;
        // The closed-shell density change is twice the orbital one.
        let response = scaled(
            &response_density(&self.occupied, &self.virtual_, kappa)?,
            2.0,
        );
        // `build_g` fuses `J − ½K` term by term and is not bitwise equal to
        // forming them separately, so pure Hartree–Fock keeps that path and its
        // golden values keep their last bits.
        let g = if (self.exact_exchange - 1.0).abs() < f64::EPSILON {
            self.eri.build_g(self.ctx, &response)?
        } else {
            let (j, k) = self.eri.build_jk(self.ctx, &response)?;
            j.axpy(-0.5 * self.exact_exchange, &k)?
        };
        let coupling = self
            .virtual_
            .transpose()
            .matmul(&g)?
            .matmul(&self.occupied)?;
        let total = self.blocks.rotate_terms(kappa)?.axpy(1.0, &coupling)?;
        Ok(vec![scaled(&total, 4.0)])
    }

    fn preconditioner(&self) -> Rotation {
        vec![scaled(&self.blocks.energy_differences(), 4.0)]
    }
}

/// The RHF energy's Hessian for *imaginary* orbital rotations.
///
/// Identical to [`Rhf`] except for the response density, which is antisymmetric
/// rather than symmetric. That is not a coincidence: the Fock response is
/// `G(δP)` in both cases, and the two rotation classes differ only in what `δP`
/// looks like.
///
/// A negative eigenvalue here means the real solution is not a minimum among
/// complex orbitals. That is a real finding — it says the reported energy is
/// above the true Hartree–Fock minimum — and it is one this code can report but
/// not repair: following it needs complex orbitals, which the SCF does not
/// carry.
pub struct RhfComplex<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: Matrix<f64>,
    virtual_: Matrix<f64>,
    blocks: Blocks,
}

impl<'a> RhfComplex<'a> {
    /// Build the imaginary-rotation problem at a converged RHF solution.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::reference(ctx, &[fock], &[coefficients], &[n_occ], 1.0)?;
        let (occupied, virtual_) = split_blocks(coefficients, n_occ);
        let blocks = Blocks::new(fock, &occupied, &virtual_)?;
        Ok(Self {
            ctx,
            eri,
            occupied,
            virtual_,
            blocks,
        })
    }
}

impl SecondOrder for RhfComplex<'_> {
    /// Zero, by time-reversal symmetry: a real solution is stationary with
    /// respect to becoming complex, whatever its orbitals. Only the curvature
    /// carries information, which is why nothing in an ordinary SCF ever points
    /// at this instability.
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![Matrix::zeros(
            self.virtual_.cols(),
            self.occupied.cols(),
        )])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let kappa = single(kappa)?;
        let response = response_density_imaginary(&self.occupied, &self.virtual_, kappa)?;
        // `build_g` would be wrong here: it mirrors the lower triangle and so
        // returns a symmetric matrix for this antisymmetric input. Coulomb is
        // omitted rather than computed and discarded, because it is exactly zero.
        let exchange = self.eri.build_exchange_antisymmetric(self.ctx, &response)?;
        let coupling = self
            .virtual_
            .transpose()
            .matmul(&exchange)?
            .matmul(&self.occupied)?;
        let total = self.blocks.rotate_terms(kappa)?.axpy(-1.0, &coupling)?;
        Ok(vec![scaled(&total, 4.0)])
    }

    fn preconditioner(&self) -> Rotation {
        vec![scaled(&self.blocks.energy_differences(), 4.0)]
    }
}

/// The UHF energy's Hessian for imaginary orbital rotations.
///
/// The spin channels *decouple* here, unlike the real case: their only coupling
/// was through Coulomb, and Coulomb sees nothing of an antisymmetric density.
/// The channels are still solved together so a single eigenvalue answers for the
/// whole solution.
pub struct UhfComplex<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: [Matrix<f64>; 2],
    virtual_: [Matrix<f64>; 2],
    blocks: [Blocks; 2],
}

impl<'a> UhfComplex<'a> {
    /// Build the imaginary-rotation problem at a converged UHF solution.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: [&Matrix<f64>; 2],
        n_occ: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::reference(ctx, &fock, &coefficients, &n_occ, 1.0)?;
        let (o_alpha, v_alpha) = split_blocks(coefficients[0], n_occ[0]);
        let (o_beta, v_beta) = split_blocks(coefficients[1], n_occ[1]);
        let blocks = [
            Blocks::new(fock[0], &o_alpha, &v_alpha)?,
            Blocks::new(fock[1], &o_beta, &v_beta)?,
        ];
        Ok(Self {
            ctx,
            eri,
            occupied: [o_alpha, o_beta],
            virtual_: [v_alpha, v_beta],
            blocks,
        })
    }
}

impl SecondOrder for UhfComplex<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![
            Matrix::zeros(self.virtual_[0].cols(), self.occupied[0].cols()),
            Matrix::zeros(self.virtual_[1].cols(), self.occupied[1].cols()),
        ])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        if kappa.len() != 2 {
            return Err(QError::Numeric {
                operation: "soscf/uhf-complex".into(),
                message: format!("expected 2 spin channels, got {}", kappa.len()),
            });
        }
        let mut out = Vec::with_capacity(2);
        for (spin, block) in kappa.iter().enumerate() {
            let response =
                response_density_imaginary(&self.occupied[spin], &self.virtual_[spin], block)?;
            // Only exchange: `J` of an antisymmetric density is exactly zero, so
            // the other channel's density cannot reach this one.
            let exchange = self.eri.build_exchange_antisymmetric(self.ctx, &response)?;
            let coupling = self.virtual_[spin]
                .transpose()
                .matmul(&exchange)?
                .matmul(&self.occupied[spin])?;
            let total = self.blocks[spin]
                .rotate_terms(block)?
                .axpy(-1.0, &coupling)?;
            out.push(scaled(&total, 2.0));
        }
        Ok(out)
    }

    fn preconditioner(&self) -> Rotation {
        vec![
            scaled(&self.blocks[0].energy_differences(), 2.0),
            scaled(&self.blocks[1].energy_differences(), 2.0),
        ]
    }
}

/// The RHF energy's Hessian restricted to *spin-breaking* rotations.
///
/// An RHF solution can be a perfectly good minimum among restricted rotations
/// and still be a saddle point once alpha and beta are allowed to differ. That
/// is the RHF→UHF instability, and it is invisible to [`Rhf`], whose
/// parameterization cannot express it.
///
/// Setting `δP_α = D` and `δP_β = −D` makes the Coulomb response cancel exactly
/// — `J(D) + J(−D) = 0` — leaving exchange alone. So the triplet Hessian is the
/// singlet one with `J − K` replaced by `−K`, which is why a system with weak
/// exchange coupling at long bond length goes unstable: nothing is left to hold
/// the two spins together.
pub struct RhfTriplet<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: Matrix<f64>,
    virtual_: Matrix<f64>,
    blocks: Blocks,
}

impl<'a> RhfTriplet<'a> {
    /// Build the triplet problem at a converged RHF solution.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::reference(ctx, &[fock], &[coefficients], &[n_occ], 1.0)?;
        let (occupied, virtual_) = split_blocks(coefficients, n_occ);
        let blocks = Blocks::new(fock, &occupied, &virtual_)?;
        Ok(Self {
            ctx,
            eri,
            occupied,
            virtual_,
            blocks,
        })
    }
}

impl SecondOrder for RhfTriplet<'_> {
    /// Zero by construction.
    ///
    /// A closed-shell determinant is stationary with respect to spin-breaking
    /// rotations whatever its orbitals — the first derivative vanishes by
    /// symmetry, and only the second derivative carries information. That is
    /// exactly why this instability is silent: no gradient ever points at it.
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![Matrix::zeros(
            self.virtual_.cols(),
            self.occupied.cols(),
        )])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let kappa = single(kappa)?;
        let response = response_density(&self.occupied, &self.virtual_, kappa)?;
        let (_, exchange) = self.eri.build_jk(self.ctx, &response)?;
        let coupling = self
            .virtual_
            .transpose()
            .matmul(&exchange)?
            .matmul(&self.occupied)?;
        // −K rather than J − K/2: the Coulomb response cancels between spins.
        let total = self.blocks.rotate_terms(kappa)?.axpy(-1.0, &coupling)?;
        Ok(vec![scaled(&total, 2.0)])
    }

    fn preconditioner(&self) -> Rotation {
        vec![scaled(&self.blocks.energy_differences(), 2.0)]
    }
}

/// The RHF Hessian for spin-breaking rotations that are also *imaginary*.
///
/// The fourth and last class an RHF solution has, and the one that is easiest to
/// forget: singlet/triplet crossed with real/imaginary. It is built from
/// [`RhfTriplet`] by swapping the response density for its antisymmetric
/// counterpart, exactly as [`RhfComplex`] is built from [`Rhf`] — the pattern is
/// that the rotation class shows up only in the symmetry of `δP`, never in the
/// surrounding algebra.
///
/// It is not redundant with [`SpinFlip`]; it is half of it. See the note there.
pub struct RhfTripletComplex<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: Matrix<f64>,
    virtual_: Matrix<f64>,
    blocks: Blocks,
}

impl<'a> RhfTripletComplex<'a> {
    /// Build the imaginary-triplet problem at a converged RHF solution.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::reference(ctx, &[fock], &[coefficients], &[n_occ], 1.0)?;
        let (occupied, virtual_) = split_blocks(coefficients, n_occ);
        let blocks = Blocks::new(fock, &occupied, &virtual_)?;
        Ok(Self {
            ctx,
            eri,
            occupied,
            virtual_,
            blocks,
        })
    }
}

impl SecondOrder for RhfTripletComplex<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![Matrix::zeros(
            self.virtual_.cols(),
            self.occupied.cols(),
        )])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let kappa = single(kappa)?;
        let response = response_density_imaginary(&self.occupied, &self.virtual_, kappa)?;
        let exchange = self.eri.build_exchange_antisymmetric(self.ctx, &response)?;
        let coupling = self
            .virtual_
            .transpose()
            .matmul(&exchange)?
            .matmul(&self.occupied)?;
        let total = self.blocks.rotate_terms(kappa)?.axpy(-1.0, &coupling)?;
        Ok(vec![scaled(&total, 2.0)])
    }

    fn preconditioner(&self) -> Rotation {
        vec![scaled(&self.blocks.energy_differences(), 2.0)]
    }
}

/// Which of the four closed-shell rotation classes a [`MoRhf`] answers for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhfClass {
    /// Real singlet rotations, the operator of [`Rhf`].
    Singlet,
    /// Real spin-breaking rotations, the operator of [`RhfTriplet`].
    Triplet,
    /// Imaginary singlet rotations, the operator of [`RhfComplex`].
    SingletImaginary,
    /// Imaginary spin-breaking rotations, the operator of
    /// [`RhfTripletComplex`].
    TripletImaginary,
}

impl RhfClass {
    /// The factor every term carries: twice the occupation for a singlet,
    /// the occupation for a triplet (see the four operators).
    fn scale(self) -> f64 {
        match self {
            Self::Singlet | Self::SingletImaginary => 4.0,
            Self::Triplet | Self::TripletImaginary => 2.0,
        }
    }
}

/// The four Hartree–Fock Hessians of a closed-shell solution, from the
/// molecular-orbital blocks the interaction formed once
/// ([`TwoElectron::response_blocks`]).
///
/// The same operators as [`Rhf`], [`RhfTriplet`], [`RhfComplex`] and
/// [`RhfTripletComplex`], summed differently. Projecting the density-route
/// couplings onto the rotation space gives, with `M1 = (ai|bj)`,
/// `M2 = (ab|ij)` and `M3 = (aj|ib)`,
///
/// | class | coupling | scale |
/// |---|---|---|
/// | singlet | `4 M1 − M2 − M3` | 4 |
/// | triplet | `−M2 − M3` | 2 |
/// | imaginary singlet | `−M2 + M3` | 4 |
/// | imaginary triplet | `−M2 + M3` | 2 |
///
/// each added to the Fock-block term `F_vv κ − κ F_oo`. A product is then
/// `O(o²v²)` multiply-adds over the held blocks instead of a pass over the
/// four-index integrals; the unit tests hold each class to its density-route
/// operator.
///
/// Hartree–Fock only, as the stability analysis is: the singlet coupling
/// assumes the whole exchange.
pub struct MoRhf<'a> {
    ctx: &'a Ctx,
    /// The class's whole coupling, `ov × ov`, row `ai`: one matrix-vector
    /// product per Hessian product.
    coupling: Vec<f64>,
    nocc: usize,
    nvir: usize,
    blocks: Blocks,
    class: RhfClass,
}

impl<'a> MoRhf<'a> {
    /// Build one class's problem at a converged RHF solution.
    ///
    /// # Errors
    /// Refuses blocks whose orbital counts are not this solution's;
    /// propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: &Matrix<f64>,
        coefficients: &Matrix<f64>,
        n_occ: usize,
        response: &'a ResponseBlocks<f64>,
        class: RhfClass,
    ) -> Result<Self> {
        validate::reference(ctx, &[fock], &[coefficients], &[n_occ], 1.0)?;
        let (occupied, virtual_) = split_blocks(coefficients, n_occ);
        let ov = occupied.cols() * virtual_.cols();
        if response.nocc != occupied.cols()
            || response.nvir != virtual_.cols()
            || response.coulomb.len() != ov * ov
            || response.exchange.len() != ov * ov
        {
            return Err(QError::Numeric {
                operation: "soscf/mo-rhf".into(),
                message: format!(
                    "response blocks over {} occupied and {} virtual orbitals for a solution \
                     with {} and {}",
                    response.nocc,
                    response.nvir,
                    occupied.cols(),
                    virtual_.cols()
                ),
            });
        }
        let blocks = Blocks::new(fock, &occupied, &virtual_)?;
        Ok(Self {
            ctx,
            coupling: coupling(response, class),
            nocc: response.nocc,
            nvir: response.nvir,
            blocks,
            class,
        })
    }
}

/// The coupling table of [`MoRhf`] as one matrix, row `ai`, column `bj`.
///
/// `M1` and `M2` are read at `[ai·ov + bj]`, their own transposes, which
/// they equal; `M3[ai][bj] = (aj|ib)` is `coulomb[(b + v·i)·ov + a + v·j]`,
/// walked a source row at a time.
fn coupling(response: &ResponseBlocks<f64>, class: RhfClass) -> Vec<f64> {
    let (v, o) = (response.nvir, response.nocc);
    let ov = v * o;
    // −M2, then ∓M3, then (singlet) +4 M1: a fixed order per element.
    let mut matrix: Vec<f64> = response.exchange.iter().map(|e| -e).collect();
    let sign = match class {
        RhfClass::Singlet | RhfClass::Triplet => -1.0,
        RhfClass::SingletImaginary | RhfClass::TripletImaginary => 1.0,
    };
    for i in 0..o {
        for b in 0..v {
            let source = &response.coulomb[(b + v * i) * ov..(b + v * i + 1) * ov];
            for j in 0..o {
                for a in 0..v {
                    matrix[(a + v * i) * ov + b + v * j] += sign * source[a + v * j];
                }
            }
        }
    }
    if class == RhfClass::Singlet {
        for (slot, m1) in matrix.iter_mut().zip(&response.coulomb) {
            *slot += 4.0 * m1;
        }
    }
    matrix
}

/// `y = A x` for the symmetric `A` stored at `matrix[c·len + r]`, as one
/// fused axpy of row `c` per element of `x`, `c` ascending.
///
/// The row form `y_r = Σ_c A_rc x_c` is the same product of a symmetric
/// matrix; this one has no reduction chain, so every `y_r` is updated
/// independently and the loop vectorizes, about three times the throughput of
/// a dot per row on the measured case. Each `y_r` is one fixed chain over
/// `c`, so the result is deterministic.
fn symmetric_times(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    let len = x.len();
    let mut y = vec![0.0; len];
    for (row, &weight) in matrix.chunks_exact(len).zip(x) {
        for (slot, &m) in y.iter_mut().zip(row) {
            *slot = m.mul_add(weight, *slot);
        }
    }
    y
}

impl SecondOrder for MoRhf<'_> {
    /// [`Rhf`]'s gradient for the singlet class; zero for the others, by the
    /// symmetry arguments on their density-route operators.
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![match self.class {
            RhfClass::Singlet => scaled(&self.blocks.vo, 4.0),
            _ => Matrix::zeros(self.blocks.vv.rows(), self.blocks.oo.rows()),
        }])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        self.ctx.check_cancelled()?;
        let kappa = single(kappa)?;
        let (nvir, nocc) = (self.nvir, self.nocc);
        if kappa.rows() != nvir || kappa.cols() != nocc {
            return Err(QError::Numeric {
                operation: "soscf/mo-rhf".into(),
                message: format!(
                    "a {}×{} rotation for {nvir} virtual and {nocc} occupied orbitals",
                    kappa.rows(),
                    kappa.cols()
                ),
            });
        }
        let x = kappa.as_slice();
        let coupling = symmetric_times(&self.coupling, x);
        let coupling = Matrix::from_col_major(nvir, nocc, coupling)?;
        let total = self.blocks.rotate_terms(kappa)?.axpy(1.0, &coupling)?;
        Ok(vec![scaled(&total, self.class.scale())])
    }

    fn preconditioner(&self) -> Rotation {
        vec![scaled(
            &self.blocks.energy_differences(),
            self.class.scale(),
        )]
    }
}

/// ROHF as a constrained subspace of UHF.
///
/// # Why this is well posed, contrary to what this module used to say
///
/// Earlier versions declined ROHF on the grounds that its effective Fock matrix
/// has convention-dependent diagonal blocks. That is true of the *operator*, and
/// it is why [`crate::rohf`] warns against reading its eigenvalues as ionization
/// potentials — but it is not true of the energy. `E(κ)` is the ROHF energy at
/// rotated orbitals: an ordinary function with no convention in it, and its
/// second derivative is equally unambiguous. The convention only leaks in if the
/// Hessian is *built from* the effective Fock matrix's diagonal blocks, which is
/// exactly what this does not do — it is built from `F_α` and `F_β`, which every
/// convention agrees on.
///
/// # The embedding
///
/// A ROHF determinant has three orbital spaces: closed `c`, open `o`, virtual
/// `v`. Its rotations are the three off-diagonal blocks; rotations *within* a
/// space leave the determinant alone and are simply not parameters here, which
/// disposes of the redundancy without needing to project it out.
///
/// Applying one spatial rotation to both spins maps those three blocks into the
/// two UHF channels:
///
/// | ROHF block | alpha | beta |
/// |---|---|---|
/// | `c→o` | redundant (occupied→occupied) | `c → o` |
/// | `c→v` | `c → v` | `c → v` — *the same parameter* |
/// | `o→v` | `o → v` | redundant (virtual→virtual) |
///
/// The shared `c→v` parameter is the ROHF constraint made concrete: UHF may move
/// the closed shell differently for each spin, and ROHF may not. That single
/// column of the table is the whole difference between the two methods, and it
/// is why `E_UHF ≤ E_ROHF`.
///
/// The embedding is exact for the first-order densities, not for the second
/// derivative of a shared spatial rotation. A rotation redundant in one spin
/// still couples to that spin's nonzero orbital gradient at second order.
/// The projected UHF Hessian therefore needs the shared-rotation correction
/// below, even at an ROHF stationary point (which need not be UHF stationary).
pub struct Rohf<'a> {
    inner: Uhf<'a>,
    n_closed: usize,
    n_open: usize,
    n_virtual: usize,
}

/// Shared shape arithmetic for the ROHF embedding.
#[allow(clippy::struct_field_names)]
struct RohfShape {
    n_closed: usize,
    n_open: usize,
    n_virtual: usize,
}

impl RohfShape {
    /// The three ROHF blocks, zeroed.
    fn zeros(&self) -> Rotation {
        vec![
            Matrix::zeros(self.n_open, self.n_closed),
            Matrix::zeros(self.n_virtual, self.n_closed),
            Matrix::zeros(self.n_virtual, self.n_open),
        ]
    }

    /// ROHF blocks to UHF channels.
    fn embed(&self, kappa: &Rotation) -> Result<Rotation> {
        if kappa.len() != 3 {
            return Err(QError::Numeric {
                operation: "soscf/rohf".into(),
                message: format!("expected 3 blocks (co, cv, ov), got {}", kappa.len()),
            });
        }
        let (co, cv, ov) = (&kappa[0], &kappa[1], &kappa[2]);

        // Alpha: occupied is `c ∪ o`, virtual is `v`.
        let mut alpha = Matrix::zeros(self.n_virtual, self.n_closed + self.n_open);
        for a in 0..self.n_virtual {
            for i in 0..self.n_closed {
                alpha.set(a, i, cv.get(a, i));
            }
            for t in 0..self.n_open {
                alpha.set(a, self.n_closed + t, ov.get(a, t));
            }
        }

        // Beta: occupied is `c`, virtual is `o ∪ v`.
        let mut beta = Matrix::zeros(self.n_open + self.n_virtual, self.n_closed);
        for i in 0..self.n_closed {
            for t in 0..self.n_open {
                beta.set(t, i, co.get(t, i));
            }
            for a in 0..self.n_virtual {
                beta.set(self.n_open + a, i, cv.get(a, i));
            }
        }
        Ok(vec![alpha, beta])
    }

    /// UHF channels back to ROHF blocks: the adjoint of [`RohfShape::embed`].
    ///
    /// The `c→v` block sums both channels, which is the transpose of one
    /// parameter having been copied into both. Getting this wrong would give a
    /// non-symmetric operator, so the symmetry test is the one that catches it.
    fn project(&self, channels: &Rotation) -> Rotation {
        let (alpha, beta) = (&channels[0], &channels[1]);
        let mut out = self.zeros();
        for i in 0..self.n_closed {
            for t in 0..self.n_open {
                let value = beta.get(t, i);
                out[0].set(t, i, value);
            }
            for a in 0..self.n_virtual {
                let value = alpha.get(a, i) + beta.get(self.n_open + a, i);
                out[1].set(a, i, value);
            }
        }
        for a in 0..self.n_virtual {
            for t in 0..self.n_open {
                out[2].set(a, t, alpha.get(a, self.n_closed + t));
            }
        }
        out
    }
}

impl<'a> Rohf<'a> {
    /// Build the ROHF problem from the spin-resolved Fock matrices.
    ///
    /// `fock` are `F_α` and `F_β` — not the effective Fock matrix, whose
    /// diagonal blocks are convention-dependent.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: &Matrix<f64>,
        occupation: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::rohf(ctx, occupation)?;
        let [n_alpha, n_beta] = occupation;
        let inner = Uhf::new(ctx, fock, [coefficients, coefficients], occupation, eri)?;
        Ok(Self {
            inner,
            n_closed: n_beta,
            n_open: n_alpha - n_beta,
            n_virtual: coefficients.cols() - n_alpha,
        })
    }

    fn shape(&self) -> RohfShape {
        RohfShape {
            n_closed: self.n_closed,
            n_open: self.n_open,
            n_virtual: self.n_virtual,
        }
    }
}

impl SecondOrder for Rohf<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(self.shape().project(&self.inner.gradient()?))
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let shape = self.shape();
        let mut out = shape.project(&self.inner.hessian_vector(&shape.embed(kappa)?)?);
        self.shared_rotation_correction(kappa, &mut out)?;
        Ok(out)
    }

    /// Projected UHF diagonal.
    ///
    /// The `c→v` entry is the sum of both channels' diagonals, which is the
    /// correct diagonal of the projected operator up to the cross term the
    /// embedding introduces. It is a preconditioner, so approximate is the
    /// specification.
    fn preconditioner(&self) -> Rotation {
        let shape = self.shape();
        shape.project(&self.inner.preconditioner())
    }
}

impl Rohf<'_> {
    /// Differentiate C exp(K) in the full spatial space. For spin occupation N,
    /// the one-electron second variation is
    /// Tr F ([K,[L,N]] + [L,[K,N]]) / 2. The UHF projection omits the terms
    /// in which co is redundant for alpha or ov is redundant for beta.
    /// With D=Fb_vc-Fa_vc, A=Fa_vo, B=Fb_oc, the missing symmetric action is
    /// (ov^T D + A^T cv, A co - ov B, D co^T - cv B^T).
    /// At ROHF stationarity A and B vanish, but D generally does not.
    fn shared_rotation_correction(&self, kappa: &Rotation, out: &mut Rotation) -> Result<()> {
        let (alpha, beta) = (&self.inner.blocks[0].vo, &self.inner.blocks[1].vo);
        let (co, cv, ov) = (&kappa[0], &kappa[1], &kappa[2]);
        for a in 0..self.n_virtual {
            for i in 0..self.n_closed {
                self.inner.ctx.check_cancelled()?;
                let difference = beta.get(self.n_open + a, i) - alpha.get(a, i);
                for t in 0..self.n_open {
                    let alpha_vo = alpha.get(a, self.n_closed + t);
                    let beta_oc = beta.get(t, i);
                    let co_value =
                        out[0].get(t, i) + ov.get(a, t) * difference + alpha_vo * cv.get(a, i);
                    let cv_value =
                        out[1].get(a, i) + alpha_vo * co.get(t, i) - ov.get(a, t) * beta_oc;
                    let ov_value =
                        out[2].get(a, t) + difference * co.get(t, i) - cv.get(a, i) * beta_oc;
                    out[0].set(t, i, co_value);
                    out[1].set(a, i, cv_value);
                    out[2].set(a, t, ov_value);
                }
            }
        }
        Ok(())
    }
}

/// ROHF under *imaginary* rotations, by the same embedding.
pub struct RohfComplex<'a> {
    inner: UhfComplex<'a>,
    n_closed: usize,
    n_open: usize,
    n_virtual: usize,
}

impl<'a> RohfComplex<'a> {
    /// Build the imaginary-rotation ROHF problem.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: &Matrix<f64>,
        occupation: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::rohf(ctx, occupation)?;
        let [n_alpha, n_beta] = occupation;
        let inner = UhfComplex::new(ctx, fock, [coefficients, coefficients], occupation, eri)?;
        Ok(Self {
            inner,
            n_closed: n_beta,
            n_open: n_alpha - n_beta,
            n_virtual: coefficients.cols() - n_alpha,
        })
    }

    fn shape(&self) -> RohfShape {
        RohfShape {
            n_closed: self.n_closed,
            n_open: self.n_open,
            n_virtual: self.n_virtual,
        }
    }
}

impl SecondOrder for RohfComplex<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(self.shape().zeros())
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let shape = self.shape();
        let mut out = shape.project(&self.inner.hessian_vector(&shape.embed(kappa)?)?);
        self.shared_rotation_correction(kappa, &mut out)?;
        Ok(out)
    }

    fn preconditioner(&self) -> Rotation {
        let shape = self.shape();
        shape.project(&self.inner.preconditioner())
    }
}

impl RohfComplex<'_> {
    /// The imaginary counterpart of [`Rohf::shared_rotation_correction`].
    ///
    /// For `C exp(iΛ)` with `Λ` real symmetric the one-electron second
    /// variation is `−Tr F [Λ,[Λ,N]] / 2`, and the UHF projection again omits
    /// the part in which co is redundant for alpha or ov is redundant for beta.
    /// The redundant blocks are now symmetric where the real ones were skew, so
    /// the same contraction comes out with the spin-difference term reversed:
    /// with D=Fb_vc-Fa_vc, A=Fa_vo, B=Fb_oc the missing symmetric action is
    /// (-ov^T D + A^T cv, A co - ov B, -D co^T - cv B^T).
    ///
    /// This was absent, and the omission was silent: A and B vanish at ROHF
    /// stationarity and D is small, so the lowest eigenvalue moved in the sixth
    /// decimal on LiH+ — enough to fail a finite-difference Hessian of the
    /// complex-orbital energy, not enough to change any sign that was tested.
    fn shared_rotation_correction(&self, kappa: &Rotation, out: &mut Rotation) -> Result<()> {
        let (alpha, beta) = (&self.inner.blocks[0].vo, &self.inner.blocks[1].vo);
        let (co, cv, ov) = (&kappa[0], &kappa[1], &kappa[2]);
        for a in 0..self.n_virtual {
            for i in 0..self.n_closed {
                self.inner.ctx.check_cancelled()?;
                let difference = alpha.get(a, i) - beta.get(self.n_open + a, i);
                for t in 0..self.n_open {
                    let alpha_vo = alpha.get(a, self.n_closed + t);
                    let beta_oc = beta.get(t, i);
                    let co_value =
                        out[0].get(t, i) + ov.get(a, t) * difference + alpha_vo * cv.get(a, i);
                    let cv_value =
                        out[1].get(a, i) + alpha_vo * co.get(t, i) - ov.get(a, t) * beta_oc;
                    let ov_value =
                        out[2].get(a, t) + difference * co.get(t, i) - cv.get(a, i) * beta_oc;
                    out[0].set(t, i, co_value);
                    out[1].set(a, i, cv_value);
                    out[2].set(a, t, ov_value);
                }
            }
        }
        Ok(())
    }
}

/// The Hessian for *spin-flip* rotations: the GHF instability.
///
/// Every rotation considered so far preserves `S_z` — alpha orbitals mix with
/// alpha, beta with beta. A generalized (GHF) determinant drops that: an
/// occupied alpha orbital may acquire a beta component, so each orbital becomes
/// a two-component spinor and the spin quantization axis is no longer fixed.
///
/// Two parameter blocks, and they couple: alpha-occupied into beta-virtual
/// (`u`), and beta-occupied into alpha-virtual (`v`). The coupling is pure
/// exchange — the off-diagonal spin block of the density carries no charge, so
/// Coulomb never sees it, and the resulting response density is not symmetric,
/// which is why this needs the general exchange path rather than
/// [`qemicore_ints::two_electron::build_g`].
///
/// # What it adds over the checks already present
///
/// For a **closed-shell RHF** reference, nothing *new* — but not for the reason
/// that first suggests itself. The obvious guess is that the three `M_s`
/// components of a triplet are degenerate, so the spin-flip spectrum is the
/// triplet spectrum twice over. Measured, it is not: the two blocks couple, and
/// the `u ± v` combinations separate into the *real* triplet and the *imaginary*
/// triplet. So
///
/// ```text
/// spectrum(SpinFlip) = spectrum(RhfTriplet) ∪ spectrum(RhfTripletComplex)
/// ```
///
/// which the test suite checks eigenvalue by eigenvalue. The wrong guess is a
/// useful thing to have written down, because it passes a lowest-eigenvalue
/// comparison and fails only on the full spectrum.
///
/// For a **UHF** reference it is a genuinely new question. UHF's own rotations
/// preserve `S_z`, so a UHF solution can be internally stable and still sit
/// above a non-collinear one.
pub struct SpinFlip<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: [Matrix<f64>; 2],
    virtual_: [Matrix<f64>; 2],
    blocks: [Blocks; 2],
}

impl<'a> SpinFlip<'a> {
    /// Build the spin-flip problem at a converged collinear solution.
    ///
    /// Pass the same orbitals and Fock matrix twice for an RHF reference.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: [&Matrix<f64>; 2],
        n_occ: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        validate::reference(ctx, &fock, &coefficients, &n_occ, 1.0)?;
        let (o_alpha, v_alpha) = split_blocks(coefficients[0], n_occ[0]);
        let (o_beta, v_beta) = split_blocks(coefficients[1], n_occ[1]);
        let blocks = [
            Blocks::new(fock[0], &o_alpha, &v_alpha)?,
            Blocks::new(fock[1], &o_beta, &v_beta)?,
        ];
        Ok(Self {
            ctx,
            eri,
            occupied: [o_alpha, o_beta],
            virtual_: [v_alpha, v_beta],
            blocks,
        })
    }

    /// The off-diagonal spin block of the first-order density,
    /// `δP^{αβ} = C^α_o uᵀ C^{β,T}_v + C^α_v v C^{β,T}_o`.
    ///
    /// Neither symmetric nor antisymmetric in general, and not square-symmetric
    /// in meaning either: its rows index alpha basis functions and its columns
    /// beta ones. The distinction is invisible in a common spatial basis, which
    /// is precisely why it is easy to get wrong.
    fn response(&self, u: &Matrix<f64>, v: &Matrix<f64>) -> Result<Matrix<f64>> {
        let from_alpha = self.occupied[0]
            .matmul(&u.transpose())?
            .matmul(&self.virtual_[1].transpose())?;
        let from_beta = self.virtual_[0]
            .matmul(v)?
            .matmul(&self.occupied[1].transpose())?;
        from_alpha.axpy(1.0, &from_beta)
    }

    /// The occupied orbitals of spin `of` expanded in the orbitals of spin
    /// `frame`, virtual rows only: `C^{frame}_v† S C^{of}_o`.
    ///
    /// The overlap `S` is not something this interface receives, so the
    /// expansion coefficients are found by least squares in the Euclidean
    /// metric instead, `(WᵀW)⁻¹ Wᵀ C^{of}_o` with `W` the whole frame. The two
    /// agree exactly when both spins' orbitals span the same space, which they
    /// do when both came from one orthogonalizer; where they do not, this is
    /// the closest expansion, and its only use is as a starting vector.
    /// `None` when the frame's Gram matrix is singular to working precision.
    fn in_frame(&self, frame: usize, of: usize) -> Result<Option<Matrix<f64>>> {
        let (occupied, virtual_) = (&self.occupied[frame], &self.virtual_[frame]);
        let (n_occ, n_virt) = (occupied.cols(), virtual_.cols());
        let n = n_occ + n_virt;
        let mut whole = Matrix::zeros(occupied.rows(), n);
        for mu in 0..whole.rows() {
            for k in 0..n {
                let value = if k < n_occ {
                    occupied.get(mu, k)
                } else {
                    virtual_.get(mu, k - n_occ)
                };
                whole.set(mu, k, value);
            }
        }
        let transposed = whole.transpose();
        let mut gram = transposed.matmul(&whole)?;
        for i in 0..n {
            for j in 0..i {
                let mean = 0.5 * (gram.get(i, j) + gram.get(j, i));
                gram.set(i, j, mean);
                gram.set(j, i, mean);
            }
        }
        let (values, vectors) = linalg::eigh(self.ctx, &gram)?;
        let largest = values.last().copied().unwrap_or(0.0);
        if values.first().is_none_or(|&v| v <= 1e-12 * largest) {
            return Ok(None);
        }
        let mut reduced = vectors
            .transpose()
            .matmul(&transposed.matmul(&self.occupied[of])?)?;
        for (k, value) in values.iter().enumerate() {
            for i in 0..reduced.cols() {
                reduced.set(k, i, reduced.get(k, i) / value);
            }
        }
        let expansion = vectors.matmul(&reduced)?;
        let mut block = Matrix::zeros(n_virt, expansion.cols());
        for a in 0..n_virt {
            for i in 0..expansion.cols() {
                block.set(a, i, expansion.get(n_occ + a, i));
            }
        }
        Ok(Some(block))
    }
}

impl SecondOrder for SpinFlip<'_> {
    /// Zero: a collinear determinant is stationary against tilting its spins,
    /// whatever its orbitals. Another instability with no gradient to announce
    /// it.
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![
            Matrix::zeros(self.virtual_[1].cols(), self.occupied[0].cols()),
            Matrix::zeros(self.virtual_[0].cols(), self.occupied[1].cols()),
        ])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        if kappa.len() != 2 {
            return Err(QError::Numeric {
                operation: "soscf/spin-flip".into(),
                message: format!("expected 2 blocks, got {}", kappa.len()),
            });
        }
        let (u, v) = (&kappa[0], &kappa[1]);
        let response = self.response(u, v)?;
        let exchange = self.eri.build_exchange_general(self.ctx, &response)?;

        // u: alpha-occupied into beta-virtual.
        let u_one = self.blocks[1]
            .vv
            .matmul(u)?
            .axpy(-1.0, &u.matmul(&self.blocks[0].oo)?)?;
        let u_coupling = self.virtual_[1]
            .transpose()
            .matmul(&exchange.transpose())?
            .matmul(&self.occupied[0])?;

        // v: beta-occupied into alpha-virtual.
        let v_one = self.blocks[0]
            .vv
            .matmul(v)?
            .axpy(-1.0, &v.matmul(&self.blocks[1].oo)?)?;
        let v_coupling = self.virtual_[0]
            .transpose()
            .matmul(&exchange)?
            .matmul(&self.occupied[1])?;

        Ok(vec![
            scaled(&u_one.axpy(-1.0, &u_coupling)?, 2.0),
            scaled(&v_one.axpy(-1.0, &v_coupling)?, 2.0),
        ])
    }

    fn preconditioner(&self) -> Rotation {
        let mut u = Matrix::zeros(self.virtual_[1].cols(), self.occupied[0].cols());
        for a in 0..u.rows() {
            for i in 0..u.cols() {
                u.set(
                    a,
                    i,
                    2.0 * (self.blocks[1].vv.get(a, a) - self.blocks[0].oo.get(i, i)),
                );
            }
        }
        let mut v = Matrix::zeros(self.virtual_[0].cols(), self.occupied[1].cols());
        for a in 0..v.rows() {
            for i in 0..v.cols() {
                v.set(
                    a,
                    i,
                    2.0 * (self.blocks[0].vv.get(a, a) - self.blocks[1].oo.get(i, i)),
                );
            }
        }
        vec![u, v]
    }

    /// The generator of a rotation of the total spin: `u = C^β_v† S C^α_o`,
    /// `v = −C^α_v† S C^β_o`.
    ///
    /// Turning every spin together costs no energy, so wherever the two spins
    /// hold different orbitals this direction is flat, and where the
    /// determinant is also stationary among non-collinear ones it is an exact
    /// zero mode. The diagonal does not show it. For the unpaired orbital the
    /// entry is twice the gap between its alpha energy and the energy of the
    /// beta virtual it resembles, of the order of a Hartree, and the mode is
    /// flat only because exchange cancels that gap — so it is neither among
    /// the soft coordinates nor favoured by the preconditioner, and a search
    /// seeded from the diagonal can converge on another root above it
    /// (measured: `+0.058` Ha returned for density-fitted UHF/cc-pVDZ ethynyl,
    /// see [`crate::stability`]).
    ///
    /// Zero for a closed shell, whose two spins hold the same orbitals. The
    /// entries are overlaps of normalized orbitals, so a generator whose norm
    /// is at rounding level is that zero and is not offered.
    fn soft_directions(&self) -> Result<Vec<Rotation>> {
        let (Some(u), Some(v)) = (self.in_frame(1, 0)?, self.in_frame(0, 1)?) else {
            return Ok(Vec::new());
        };
        let generator = vec![u, scaled(&v, -1.0)];
        if norm(&generator) < 1e-8 {
            return Ok(Vec::new());
        }
        Ok(vec![generator])
    }
}

// ---------------------------------------------------------------------------
// UHF
// ---------------------------------------------------------------------------

/// Unrestricted UHF as a second-order problem: two coupled channels.
///
/// The coupling is the point. Alpha and beta rotations are not independent —
/// moving alpha density changes the Coulomb field beta sees — and it is exactly
/// this coupling that DIIS handles badly on radicals, where the two channels
/// chase each other.
pub struct Uhf<'a> {
    ctx: &'a Ctx,
    eri: &'a dyn TwoElectron<Value = f64>,
    occupied: [Matrix<f64>; 2],
    virtual_: [Matrix<f64>; 2],
    blocks: [Blocks; 2],
    exact_exchange: f64,
    kernel: Option<Kernel<'a>>,
}

/// A Kohn–Sham term's density kernel, with the spin densities it is taken at.
///
/// Without it the Hessian is the Hartree–Fock one scaled to the hybrid
/// fraction, which is the wrong surface for a functional: the
/// exchange-correlation potential also responds to the rotation, and that
/// response is what decides whether a Kohn–Sham solution is a minimum.
struct Kernel<'a> {
    response: &'a dyn crate::fock::FockResponse,
    reference: [Matrix<f64>; 2],
}

impl<'a> Uhf<'a> {
    /// Build the problem from both spin channels.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn new(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: [&Matrix<f64>; 2],
        n_occ: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        Self::with_exact_exchange(ctx, fock, coefficients, n_occ, eri, 1.0)
    }

    /// As [`Uhf::new`], keeping only `exact_exchange` of the exchange operator.
    /// See [`Rhf::with_exact_exchange`] for why this matters.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn with_exact_exchange(
        ctx: &'a Ctx,
        fock: [&Matrix<f64>; 2],
        coefficients: [&Matrix<f64>; 2],
        n_occ: [usize; 2],
        eri: &'a dyn TwoElectron<Value = f64>,
        exact_exchange: f64,
    ) -> Result<Self> {
        validate::reference(ctx, &fock, &coefficients, &n_occ, exact_exchange)?;
        let (o_alpha, v_alpha) = split_blocks(coefficients[0], n_occ[0]);
        let (o_beta, v_beta) = split_blocks(coefficients[1], n_occ[1]);
        let blocks = [
            Blocks::new(fock[0], &o_alpha, &v_alpha)?,
            Blocks::new(fock[1], &o_beta, &v_beta)?,
        ];
        Ok(Self {
            ctx,
            eri,
            occupied: [o_alpha, o_beta],
            virtual_: [v_alpha, v_beta],
            blocks,
            exact_exchange,
            kernel: None,
        })
    }

    /// Add a Kohn–Sham term's density kernel at the spin densities
    /// `reference` (alpha, beta), making the Hessian that of the Kohn–Sham
    /// energy rather than of its Hartree–Fock part. `fock` passed to the
    /// constructor must already include the term's potential.
    #[must_use]
    pub fn with_kernel(
        mut self,
        response: &'a dyn crate::fock::FockResponse,
        reference: [Matrix<f64>; 2],
    ) -> Self {
        self.kernel = Some(Kernel {
            response,
            reference,
        });
        self
    }
}

impl SecondOrder for Uhf<'_> {
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![
            scaled(&self.blocks[0].vo, 2.0),
            scaled(&self.blocks[1].vo, 2.0),
        ])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        if kappa.len() != 2 {
            return Err(QError::Numeric {
                operation: "soscf/uhf".into(),
                message: format!("expected 2 spin channels, got {}", kappa.len()),
            });
        }
        let response = [
            response_density(&self.occupied[0], &self.virtual_[0], &kappa[0])?,
            response_density(&self.occupied[1], &self.virtual_[1], &kappa[1])?,
        ];
        let (j_alpha, k_alpha) = self.eri.build_jk(self.ctx, &response[0])?;
        let (j_beta, k_beta) = self.eri.build_jk(self.ctx, &response[1])?;
        // δF^σ = J(δP_α + δP_β) − K(δP^σ): Coulomb couples the channels,
        // exchange does not.
        let j_total = j_alpha.axpy(1.0, &j_beta)?;
        // Exchange scaled by the method's fraction: a pure functional has none,
        // and coupling it in anyway is the defect this field exists to remove.
        let mut delta = [
            j_total.axpy(-self.exact_exchange, &k_alpha)?,
            j_total.axpy(-self.exact_exchange, &k_beta)?,
        ];
        // The functional's own response to the same density change, linear in
        // it as J is.
        if let Some(kernel) = &self.kernel {
            let change = kernel.response.response(
                self.ctx,
                [&kernel.reference[0], &kernel.reference[1]],
                [&response[0], &response[1]],
            )?;
            delta = [
                delta[0].axpy(1.0, change.alpha())?,
                delta[1].axpy(1.0, change.beta())?,
            ];
        }

        let mut out = Vec::with_capacity(2);
        for spin in 0..2 {
            let coupling = self.virtual_[spin]
                .transpose()
                .matmul(&delta[spin])?
                .matmul(&self.occupied[spin])?;
            let total = self.blocks[spin]
                .rotate_terms(&kappa[spin])?
                .axpy(1.0, &coupling)?;
            out.push(scaled(&total, 2.0));
        }
        Ok(out)
    }

    fn preconditioner(&self) -> Rotation {
        vec![
            scaled(&self.blocks[0].energy_differences(), 2.0),
            scaled(&self.blocks[1].energy_differences(), 2.0),
        ]
    }
}

/// `factor · m`, as a new matrix.
#[must_use]
pub fn scaled(m: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    let data: Vec<f64> = m.as_slice().iter().map(|v| v * factor).collect();
    Matrix::from_col_major(m.rows(), m.cols(), data).unwrap_or_else(|_| m.clone())
}

fn single(kappa: &Rotation) -> Result<&Matrix<f64>> {
    kappa.first().ok_or_else(|| QError::Numeric {
        operation: "soscf/rhf".into(),
        message: "expected one spin channel, got none".into(),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use qemicore_basis::BasisSet;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};

    use crate::driver::{
        ScfSettings, density_from_coefficients, diagonalize, prepare, trace_product,
    };

    /// A run descending steadily but too slowly must hand over.
    ///
    /// The case the stall arm cannot see: nothing here is stuck. Every iteration
    /// improves, and by more than the 5% the stall threshold asks for — it just
    /// will not arrive in time. Modelled on the measured CH₃/PBE0 trajectory,
    /// which improves about 9% per iteration and needs seventy against a budget
    /// of sixty.
    #[test]
    fn a_run_too_slow_to_finish_hands_over() {
        let mut stall = Stall::new(SecondOrderSettings::default());
        let mut residual = 1.0_f64;
        let mut fired = None;
        for iteration in 1..=60 {
            residual *= 0.91;
            if stall.observe(residual, iteration, 60, 1e-8) {
                fired = Some(iteration);
                break;
            }
        }
        let fired = fired.expect("a run that cannot finish in budget must hand over");
        assert!(
            (settings_window()..=20).contains(&fired),
            "handed over at iteration {fired}; the window fills at {}, and waiting \
             much past that wastes the budget the projection exists to protect",
            settings_window()
        );
    }

    /// A run that will finish comfortably must not hand over.
    ///
    /// The guard on the other side. Water converges in seven or eight
    /// iterations at roughly an order per step, and a projection that fired on
    /// that would put every well-behaved calculation onto the Newton path and
    /// change results the suite pins bitwise.
    #[test]
    fn a_healthy_run_is_left_alone() {
        let mut stall = Stall::new(SecondOrderSettings::default());
        let mut residual = 1.0_f64;
        for iteration in 1..=60 {
            residual *= 0.1;
            assert!(
                !stall.observe(residual, iteration, 60, 1e-8),
                "handed over at iteration {iteration} on a run converging an                  order of magnitude per step"
            );
            if residual < 1e-8 {
                break;
            }
        }
    }

    /// The window the default settings use, named once.
    fn settings_window() -> u32 {
        SecondOrderSettings::default().projection_window
    }

    /// The projection must say nothing until it has a full window.
    ///
    /// The opening iterations are not on the asymptotic rate — the residual
    /// falls by two orders in one step and then crawls — so a projection built
    /// from them describes a run that does not exist. Measured: a five-iteration
    /// window fires at iteration 8 on trajectories that converge fine.
    ///
    /// The rate is above the stall threshold throughout, so anything that fires
    /// here is the projection and not the other arm. Getting that wrong is easy:
    /// a residual chosen to be "barely moving" trips the stall detector at
    /// iteration 9 and the test then passes for the wrong reason.
    #[test]
    fn the_projection_waits_for_a_full_window() {
        let mut stall = Stall::new(SecondOrderSettings::default());
        let mut residual = 1.0_f64;
        for iteration in 1..settings_window() {
            residual *= 0.91;
            assert!(
                !stall.observe(residual, iteration, 60, 1e-8),
                "fired at iteration {iteration}, before a full window of {} was seen",
                settings_window()
            );
        }
    }

    /// A window of zero disables the projection and leaves the stall arm alone.
    ///
    /// The escape hatch, and the setting the tests use to reproduce the old
    /// behaviour when a result changed and the question was which arm did it.
    #[test]
    fn a_zero_window_disables_the_projection() {
        let settings = SecondOrderSettings {
            projection_window: 0,
            ..SecondOrderSettings::default()
        };
        let mut stall = Stall::new(settings);
        // The same trajectory `a_run_too_slow_to_finish_hands_over` uses, where
        // the projection fires; here nothing may.
        let mut residual = 1.0_f64;
        for iteration in 1..=40 {
            residual *= 0.91;
            assert!(
                !stall.observe(residual, iteration, 60, 1e-8),
                "a disabled projection fired at iteration {iteration}"
            );
        }
    }

    /// The stall arm still fires on a run that is genuinely stuck.
    ///
    /// The projection is an addition, not a replacement: an oscillating DIIS
    /// that never betters its own record is not descending at all, so no rate
    /// can be projected from it and only the stall arm can catch it.
    #[test]
    fn an_oscillating_run_still_trips_the_stall_arm() {
        let settings = SecondOrderSettings::default();
        let mut stall = Stall::new(settings);
        let mut fired = None;
        for iteration in 1..=40 {
            // Bounces around 4.5e-2 without ever improving, as CN/STO-3G does.
            let residual = if iteration % 2 == 0 { 4.5e-2 } else { 4.6e-2 };
            if stall.observe(residual, iteration, 60, 1e-8) {
                fired = Some(iteration);
                break;
            }
        }
        let fired = fired.expect("an oscillating run must still be caught");
        assert!(
            fired <= settings.stall_iterations + 2,
            "the stall arm took {fired} iterations to notice a run going nowhere"
        );
    }

    /// A run already past the threshold needs no rescue.
    ///
    /// The distance check, isolated: the rate here is slow enough that the
    /// projection would fire on it at any distance, but there is no distance
    /// left to cover.
    #[test]
    fn a_converged_run_does_not_hand_over() {
        let mut stall = Stall::new(SecondOrderSettings::default());
        let mut residual = 1e-9_f64;
        for iteration in 1..=settings_window() + 8 {
            residual *= 0.91;
            assert!(
                !stall.observe(residual, iteration, 60, 1e-8),
                "fired at iteration {iteration} on a residual already below the \
                 convergence threshold"
            );
        }
    }

    /// Water, displaced from equilibrium so the test point is *not* stationary.
    ///
    /// A stationary point would make the gradient zero and the finite-difference
    /// comparison vacuous — the check would pass against almost any sign error.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.83, 0.70)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.75, 0.62)).expect("H"),
            ],
            0,
            1,
        )
        .expect("mol")
    }

    pub(crate) struct Fixture {
        pub(crate) ctx: Ctx,
        pub(crate) eri: Repulsion,
        pub(crate) h_core: Matrix<f64>,
        pub(crate) coefficients: Matrix<f64>,
        pub(crate) n_occ: usize,
        pub(crate) nbf: usize,
    }

    /// Orbitals from the core guess: valid, orthonormal, and far from converged.
    pub(crate) fn fixture() -> Fixture {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let n_occ = mol.n_occupied_closed_shell().expect("occ");
        let prep =
            prepare(&ctx, &mol, &basis, &engine, ScfSettings::default(), n_occ).expect("prepare");
        let (_, coefficients) = diagonalize(&ctx, &prep.h_core, &prep.x).expect("diagonalize");
        Fixture {
            ctx,
            eri: prep.eri,
            h_core: prep.h_core,
            coefficients,
            n_occ,
            nbf: prep.nbf,
        }
    }

    /// The Fock matrix at the fixture's orbitals.
    pub(crate) fn converged_fock(f: &Fixture) -> Matrix<f64> {
        let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
        let g = f.eri.build_g(&f.ctx, &density).expect("G");
        f.h_core.axpy(1.0, &g).expect("F")
    }

    /// RHF electronic energy at the given orbitals.
    fn rhf_energy(f: &Fixture, coefficients: &Matrix<f64>) -> f64 {
        let density = density_from_coefficients(coefficients, f.n_occ, f.nbf, 2.0);
        let g = f.eri.build_g(&f.ctx, &density).expect("G");
        let fock = f.h_core.axpy(1.0, &g).expect("F");
        0.5 * (trace_product(&density, &f.h_core) + trace_product(&density, &fock))
    }

    /// A reproducible, non-symmetric direction in rotation space.
    pub(crate) fn direction(rows: usize, cols: usize) -> Matrix<f64> {
        let mut k = Matrix::zeros(rows, cols);
        let mut seed = 0.37_f64;
        for a in 0..rows {
            for i in 0..cols {
                seed = (seed * 7.13 + 0.11) % 1.0;
                k.set(a, i, 0.1 * (seed - 0.5));
            }
        }
        k
    }

    /// The orbital gradient must be the derivative of the energy.
    ///
    /// This is the check that catches a wrong factor or a flipped sign, neither
    /// of which shows up as a crash — a gradient that is off by a constant still
    /// points somewhere, and the SCF still converges to *something*.
    #[test]
    fn the_rhf_gradient_matches_a_finite_difference() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let kappa = vec![direction(n_virt, f.n_occ)];

        let fock = {
            let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
            let g = f.eri.build_g(&f.ctx, &density).expect("G");
            f.h_core.axpy(1.0, &g).expect("F")
        };
        let problem = Rhf::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("problem");
        let analytic = dot(&problem.gradient().expect("gradient"), &kappa);

        let step = 1e-4;
        let plus = rotate(&f.coefficients, &scaled(&kappa[0], step), f.n_occ).expect("rot+");
        let minus = rotate(&f.coefficients, &scaled(&kappa[0], -step), f.n_occ).expect("rot-");
        let numeric = (rhf_energy(&f, &plus) - rhf_energy(&f, &minus)) / (2.0 * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-7,
            "gradient {analytic:.12} vs finite difference {numeric:.12}, relative error {error:e}"
        );
    }

    /// The Hessian-vector product must be the second derivative.
    ///
    /// The coupling term — the Fock response to the density change — is the part
    /// that cannot be checked any other way, and it is the whole reason a
    /// second-order method beats a diagonal quasi-Newton one.
    #[test]
    fn the_rhf_hessian_matches_a_finite_difference() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let kappa = vec![direction(n_virt, f.n_occ)];

        let fock = {
            let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
            let g = f.eri.build_g(&f.ctx, &density).expect("G");
            f.h_core.axpy(1.0, &g).expect("F")
        };
        let problem = Rhf::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("problem");
        let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));

        let step = 1e-3;
        let plus = rotate(&f.coefficients, &scaled(&kappa[0], step), f.n_occ).expect("rot+");
        let minus = rotate(&f.coefficients, &scaled(&kappa[0], -step), f.n_occ).expect("rot-");
        let numeric = (rhf_energy(&f, &plus) - 2.0 * rhf_energy(&f, &f.coefficients)
            + rhf_energy(&f, &minus))
            / (step * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
    }

    /// The Hessian must be symmetric: `x·Hy = y·Hx`.
    ///
    /// Independent of the finite-difference checks, and sensitive to a different
    /// class of error — an asymmetric coupling term would still pass a
    /// directional second-derivative test along a single direction.
    #[test]
    fn the_hessian_is_symmetric() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let x = vec![direction(n_virt, f.n_occ)];
        let mut y = vec![direction(n_virt, f.n_occ)];
        y[0] = scaled(&y[0], -0.7);
        // Perturb so the two directions are genuinely different.
        let corner = y[0].get(0, 0) + 0.05;
        y[0].set(0, 0, corner);

        let fock = {
            let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
            let g = f.eri.build_g(&f.ctx, &density).expect("G");
            f.h_core.axpy(1.0, &g).expect("F")
        };
        let problem = Rhf::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("problem");
        let xhy = dot(&x, &problem.hessian_vector(&y).expect("Hy"));
        let yhx = dot(&y, &problem.hessian_vector(&x).expect("Hx"));
        assert!(
            (xhy - yhx).abs() < 1e-12 * xhy.abs().max(1.0),
            "x·Hy = {xhy:.14}, y·Hx = {yhx:.14}"
        );
    }

    /// Rotating by zero must leave the orbitals untouched, bitwise.
    #[test]
    fn a_zero_rotation_is_the_identity() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let rotated =
            rotate(&f.coefficients, &Matrix::zeros(n_virt, f.n_occ), f.n_occ).expect("rotate");
        let difference = rotated.axpy(-1.0, &f.coefficients).expect("difference");
        assert!(
            difference.max_abs() < 1e-15,
            "zero rotation moved the orbitals"
        );
    }

    /// Hydroxyl radical, displaced: a genuine two-channel open-shell case.
    fn hydroxyl() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.0, 1.05)).expect("H"),
            ],
            0,
            2,
        )
        .expect("mol")
    }

    struct UhfFixture {
        ctx: Ctx,
        eri: Repulsion,
        h_core: Matrix<f64>,
        coefficients: [Matrix<f64>; 2],
        n_occ: [usize; 2],
        nbf: usize,
    }

    fn uhf_fixture() -> UhfFixture {
        let ctx = Ctx::new();
        let mol = hydroxyl();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let occ = mol.occupation().expect("occ");
        let prep = prepare(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            occ.alpha,
        )
        .expect("prepare");
        let (_, c) = diagonalize(&ctx, &prep.h_core, &prep.x).expect("diagonalize");
        UhfFixture {
            ctx,
            eri: prep.eri,
            h_core: prep.h_core,
            coefficients: [c.clone(), c],
            n_occ: [occ.alpha, occ.beta],
            nbf: prep.nbf,
        }
    }

    /// UHF Fock matrices and electronic energy at the given orbitals.
    fn uhf_state(f: &UhfFixture, c: [&Matrix<f64>; 2]) -> ([Matrix<f64>; 2], f64) {
        let p_alpha = density_from_coefficients(c[0], f.n_occ[0], f.nbf, 1.0);
        let p_beta = density_from_coefficients(c[1], f.n_occ[1], f.nbf, 1.0);
        let (j_alpha, k_alpha) = f.eri.build_jk(&f.ctx, &p_alpha).expect("jk α");
        let (j_beta, k_beta) = f.eri.build_jk(&f.ctx, &p_beta).expect("jk β");
        let j_total = j_alpha.axpy(1.0, &j_beta).expect("J");
        let fock = [
            f.h_core
                .axpy(1.0, &j_total)
                .expect("h+J")
                .axpy(-1.0, &k_alpha)
                .expect("F α"),
            f.h_core
                .axpy(1.0, &j_total)
                .expect("h+J")
                .axpy(-1.0, &k_beta)
                .expect("F β"),
        ];
        let p_total = p_alpha.axpy(1.0, &p_beta).expect("P");
        let energy = 0.5
            * (trace_product(&p_total, &f.h_core)
                + trace_product(&p_alpha, &fock[0])
                + trace_product(&p_beta, &fock[1]));
        (fock, energy)
    }

    fn uhf_directions(f: &UhfFixture) -> Rotation {
        let n_mo = f.coefficients[0].cols();
        vec![
            direction(n_mo - f.n_occ[0], f.n_occ[0]),
            scaled(&direction(n_mo - f.n_occ[1], f.n_occ[1]), -0.6),
        ]
    }

    fn uhf_displaced(f: &UhfFixture, kappa: &Rotation, step: f64) -> [Matrix<f64>; 2] {
        [
            rotate(&f.coefficients[0], &scaled(&kappa[0], step), f.n_occ[0]).expect("α"),
            rotate(&f.coefficients[1], &scaled(&kappa[1], step), f.n_occ[1]).expect("β"),
        ]
    }

    #[test]
    fn the_uhf_gradient_matches_a_finite_difference() {
        let f = uhf_fixture();
        let kappa = uhf_directions(&f);
        let (fock, _) = uhf_state(&f, [&f.coefficients[0], &f.coefficients[1]]);
        let problem = Uhf::new(
            &f.ctx,
            [&fock[0], &fock[1]],
            [&f.coefficients[0], &f.coefficients[1]],
            f.n_occ,
            &f.eri,
        )
        .expect("problem");
        let analytic = dot(&problem.gradient().expect("gradient"), &kappa);

        let step = 1e-4;
        let plus = uhf_displaced(&f, &kappa, step);
        let minus = uhf_displaced(&f, &kappa, -step);
        let numeric = (uhf_state(&f, [&plus[0], &plus[1]]).1
            - uhf_state(&f, [&minus[0], &minus[1]]).1)
            / (2.0 * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-7,
            "gradient {analytic:.12} vs finite difference {numeric:.12}, relative error {error:e}"
        );
    }

    /// The two-channel Hessian, including the Coulomb term that couples alpha to
    /// beta. A one-channel-at-a-time check would miss exactly that term.
    #[test]
    fn the_uhf_hessian_matches_a_finite_difference() {
        let f = uhf_fixture();
        let kappa = uhf_directions(&f);
        let (fock, energy) = uhf_state(&f, [&f.coefficients[0], &f.coefficients[1]]);
        let problem = Uhf::new(
            &f.ctx,
            [&fock[0], &fock[1]],
            [&f.coefficients[0], &f.coefficients[1]],
            f.n_occ,
            &f.eri,
        )
        .expect("problem");
        let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));

        let step = 1e-3;
        let plus = uhf_displaced(&f, &kappa, step);
        let minus = uhf_displaced(&f, &kappa, -step);
        let numeric = (uhf_state(&f, [&plus[0], &plus[1]]).1 - 2.0 * energy
            + uhf_state(&f, [&minus[0], &minus[1]]).1)
            / (step * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
    }

    /// A spin-coupled toy functional with an exact potential and kernel:
    /// `E = λ a²/2 + μ a b`, `a = tr(D P_α)`, `b = tr(D P_β)` for a fixed
    /// symmetric `D`. Nonlinear in both spins and coupling them, which is
    /// what a Kohn–Sham kernel does and the Hartree–Fock part does not.
    struct Toy {
        d: Matrix<f64>,
        lambda: f64,
        mu: f64,
    }

    impl Toy {
        fn traces(&self, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> (f64, f64) {
            (trace_product(alpha, &self.d), trace_product(beta, &self.d))
        }
    }

    impl crate::fock::FockContribution for Toy {
        fn name(&self) -> &'static str {
            "toy-kernel"
        }
        fn exact_exchange(&self) -> f64 {
            0.5
        }
        fn evaluate(
            &self,
            _ctx: &Ctx,
            density: &crate::fock::Density<'_>,
        ) -> Result<crate::fock::Evaluated> {
            let crate::fock::Density::Unrestricted { alpha, beta } = density else {
                unreachable!("the test is unrestricted")
            };
            let (a, b) = self.traces(alpha, beta);
            Ok(crate::fock::Evaluated {
                energy: 0.5 * self.lambda * a * a + self.mu * a * b,
                fock: Some(crate::fock::Contribution::Unrestricted {
                    alpha: scaled(&self.d, self.lambda * a + self.mu * b),
                    beta: scaled(&self.d, self.mu * a),
                }),
            })
        }
    }

    impl crate::fock::FockResponse for Toy {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(0)
        }
        fn response(
            &self,
            _ctx: &Ctx,
            _reference: [&Matrix<f64>; 2],
            direction: [&Matrix<f64>; 2],
        ) -> Result<crate::fock::Contribution> {
            let (da, db) = self.traces(direction[0], direction[1]);
            Ok(crate::fock::Contribution::Unrestricted {
                alpha: scaled(&self.d, self.lambda * da + self.mu * db),
                beta: scaled(&self.d, self.mu * da),
            })
        }
    }

    /// Fock matrices, spin densities and energy of the toy Kohn–Sham model
    /// (half exact exchange plus [`Toy`]) at the given orbitals.
    fn toy_state(
        f: &UhfFixture,
        toy: &Toy,
        c: [&Matrix<f64>; 2],
    ) -> ([Matrix<f64>; 2], [Matrix<f64>; 2], f64) {
        use crate::fock::FockContribution;
        let p = [
            density_from_coefficients(c[0], f.n_occ[0], f.nbf, 1.0),
            density_from_coefficients(c[1], f.n_occ[1], f.nbf, 1.0),
        ];
        let (j_alpha, k_alpha) = f.eri.build_jk(&f.ctx, &p[0]).expect("jk α");
        let (j_beta, k_beta) = f.eri.build_jk(&f.ctx, &p[1]).expect("jk β");
        let coulomb = f
            .h_core
            .axpy(1.0, &j_alpha)
            .unwrap()
            .axpy(1.0, &j_beta)
            .unwrap();
        let mean_field = [
            coulomb.axpy(-0.5, &k_alpha).unwrap(),
            coulomb.axpy(-0.5, &k_beta).unwrap(),
        ];
        let p_total = p[0].axpy(1.0, &p[1]).unwrap();
        let electronic = 0.5
            * (trace_product(&p_total, &f.h_core)
                + trace_product(&p[0], &mean_field[0])
                + trace_product(&p[1], &mean_field[1]));
        let evaluated = toy
            .evaluate(
                &f.ctx,
                &crate::fock::Density::Unrestricted {
                    alpha: &p[0],
                    beta: &p[1],
                },
            )
            .expect("toy");
        let potential = evaluated.fock.expect("potential");
        let fock = [
            mean_field[0].axpy(1.0, potential.alpha()).unwrap(),
            mean_field[1].axpy(1.0, potential.beta()).unwrap(),
        ];
        (fock, p, electronic + evaluated.energy)
    }

    /// The Kohn–Sham Hessian is the hybrid-scaled UHF one plus the term's
    /// kernel ([`Uhf::with_kernel`]): κ·Hκ equals a second difference of the
    /// toy model's energy, and dropping the kernel misses it.
    #[test]
    fn the_kernel_hessian_matches_a_finite_difference() {
        let f = uhf_fixture();
        // Not `h_core` or the overlap: the fixture's orbitals diagonalize
        // both, so every rotation would leave `tr(D δP)` at zero.
        let mut d = Matrix::zeros(f.nbf, f.nbf);
        for i in 0..f.nbf {
            for j in 0..f.nbf {
                d.set(
                    i,
                    j,
                    1.0 / (1.0 + (i + j) as f64) + if i == j { 0.1 * i as f64 } else { 0.0 },
                );
            }
        }
        let toy = Toy {
            d,
            lambda: 3.0,
            mu: -2.0,
        };
        let kappa = uhf_directions(&f);
        let (fock, p, energy) = toy_state(&f, &toy, [&f.coefficients[0], &f.coefficients[1]]);
        let bare = Uhf::with_exact_exchange(
            &f.ctx,
            [&fock[0], &fock[1]],
            [&f.coefficients[0], &f.coefficients[1]],
            f.n_occ,
            &f.eri,
            0.5,
        )
        .expect("problem");
        let without = dot(&kappa, &bare.hessian_vector(&kappa).expect("Hv"));
        let problem = bare.with_kernel(&toy, p);
        let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));
        let gradient = dot(&problem.gradient().expect("gradient"), &kappa);

        let step = 1e-3;
        let plus = uhf_displaced(&f, &kappa, step);
        let minus = uhf_displaced(&f, &kappa, -step);
        let e_plus = toy_state(&f, &toy, [&plus[0], &plus[1]]).2;
        let e_minus = toy_state(&f, &toy, [&minus[0], &minus[1]]).2;
        let numeric = (e_plus - 2.0 * energy + e_minus) / (step * step);
        let slope = (e_plus - e_minus) / (2.0 * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
        assert!(
            (gradient - slope).abs() / slope.abs().max(1.0) < 1e-7,
            "gradient {gradient:.12} vs {slope:.12}"
        );
        // The kernel is not a rounding-sized term here.
        assert!(
            (without - numeric).abs() > 1e2 * (analytic - numeric).abs().max(1e-12),
            "without the kernel {without:.10}, with {analytic:.10}, numeric {numeric:.10}"
        );
    }
}

#[cfg(test)]
mod dense_hessian_tests {
    use super::tests::*;
    use super::*;
    use crate::stability::lowest_mode;

    /// Build the Hessian column by column, by applying it to unit vectors.
    ///
    /// Only tractable for a handful of parameters, which is exactly why it makes
    /// a good oracle: it is a completely different code path to Davidson and
    /// agrees with it or does not.
    pub(super) fn dense(problem: &dyn SecondOrder) -> (usize, Matrix<f64>) {
        let shape = problem.preconditioner();
        let n: usize = shape.iter().map(|m| m.rows() * m.cols()).sum();
        let mut dense = Matrix::zeros(n, n);
        for j in 0..n {
            let mut unit = zeros_like(&shape);
            let mut seen = 0;
            for (channel, block) in shape.iter().enumerate() {
                for a in 0..block.rows() {
                    for i in 0..block.cols() {
                        if seen == j {
                            unit[channel].set(a, i, 1.0);
                        }
                        seen += 1;
                    }
                }
            }
            let image = problem.hessian_vector(&unit).expect("Hv");
            let mut row = 0;
            for block in &image {
                for a in 0..block.rows() {
                    for i in 0..block.cols() {
                        dense.set(row, j, block.get(a, i));
                        row += 1;
                    }
                }
            }
        }
        (n, dense)
    }

    /// Davidson must find the same lowest eigenvalue as diagonalizing the whole
    /// Hessian, on a real molecule rather than a model operator.
    #[test]
    fn davidson_matches_the_dense_hessian_on_a_molecule() {
        let f = fixture();
        let fock = converged_fock(&f);
        for (label, problem) in [
            (
                "singlet",
                Box::new(Rhf::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("rhf"))
                    as Box<dyn SecondOrder>,
            ),
            (
                "triplet",
                Box::new(
                    RhfTriplet::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri)
                        .expect("triplet"),
                ),
            ),
        ] {
            let (n, dense_matrix) = dense(problem.as_ref());
            let want = linalg::eigh(&f.ctx, &dense_matrix).expect("eigh").0[0];
            let got = lowest_mode(&f.ctx, problem.as_ref(), 60, 1e-9).expect("davidson");
            assert!(
                got.converged,
                "{label}: Davidson stopped after {} iterations without converging \
                 ({n} parameters)",
                got.iterations
            );
            assert!(
                (got.eigenvalue - want).abs() < 1e-8,
                "{label}: Davidson {:.10} vs dense {want:.10} over {n} parameters",
                got.eigenvalue
            );
        }
    }

    /// The triplet Hessian must agree with the UHF Hessian evaluated on an
    /// antisymmetric rotation — two independent derivations of the same operator.
    #[test]
    fn the_triplet_hessian_agrees_with_the_uhf_hessian() {
        let f = fixture();
        let fock = converged_fock(&f);
        let n_virt = f.coefficients.cols() - f.n_occ;
        let kappa = direction(n_virt, f.n_occ);

        let triplet =
            RhfTriplet::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("triplet");
        let by_triplet = triplet.hessian_vector(&vec![kappa.clone()]).expect("Hv");

        // The same point seen as a UHF solution: both channels identical.
        let unrestricted = Uhf::new(
            &f.ctx,
            [&fock, &fock],
            [&f.coefficients, &f.coefficients],
            [f.n_occ, f.n_occ],
            &f.eri,
        )
        .expect("uhf");
        let by_uhf = unrestricted
            .hessian_vector(&vec![kappa.clone(), scaled(&kappa, -1.0)])
            .expect("Hv");

        let difference = by_triplet[0]
            .axpy(-1.0, &by_uhf[0])
            .expect("diff")
            .max_abs();
        assert!(
            difference < 1e-12,
            "the triplet and UHF Hessians disagree by {difference:e}"
        );
    }
}

#[cfg(test)]
mod complex_tests {
    use super::tests::*;
    use super::*;
    use crate::driver::{density_from_coefficients, trace_product};

    /// `exp(i t Λ)` for real symmetric `Λ`, returned as its real and imaginary
    /// parts.
    ///
    /// `Λ = U d Uᵀ` gives `exp(i t Λ) = U cos(td) Uᵀ + i U sin(td) Uᵀ`, so the
    /// whole thing stays in real arithmetic and needs only the symmetric
    /// eigensolver the rest of the code already uses.
    fn expm_imaginary(lambda: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
        let n = lambda.rows();
        let (values, vectors) = linalg::eigh(&Ctx::new(), lambda).expect("eigh");
        let mut real = Matrix::zeros(n, n);
        let mut imaginary = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                let mut c = 0.0;
                let mut s = 0.0;
                for (k, value) in values.iter().enumerate() {
                    let weight = vectors.get(p, k) * vectors.get(q, k);
                    c += weight * value.cos();
                    s += weight * value.sin();
                }
                real.set(p, q, c);
                imaginary.set(p, q, s);
            }
        }
        (real, imaginary)
    }

    /// The symmetric generator whose occupied–virtual block is `lambda`.
    ///
    /// Symmetric, not antisymmetric: `exp(iΛ)` is unitary when `Λ` is Hermitian,
    /// and a real Hermitian matrix is symmetric. This is exactly the parameter
    /// class the real analysis cannot reach.
    fn imaginary_generator(lambda: &Matrix<f64>, n_occ: usize, n_mo: usize) -> Matrix<f64> {
        let mut generator = Matrix::zeros(n_mo, n_mo);
        for (a_index, a) in (n_occ..n_mo).enumerate() {
            for i in 0..n_occ {
                let value = lambda.get(a_index, i);
                generator.set(a, i, value);
                generator.set(i, a, value);
            }
        }
        generator
    }

    /// RHF energy for complex orbitals, in real arithmetic.
    ///
    /// The density is Hermitian: real part symmetric, imaginary part
    /// antisymmetric. Coulomb sees only the real part, because `J` contracts
    /// against an index pair it is symmetric in.
    ///
    /// The exchange sign is the subtle part and it was wrong here first. In
    /// `Tr(P K(P)) = Σ_ab P_ab K_ba` the imaginary term picks up `i² = −1` from
    /// the product *and* another `−1` from `K(P_I)` being antisymmetric, so the
    /// two flips cancel and both parts enter with the *same* sign. Getting this
    /// backwards makes the oracle disagree with a correct Hessian by ~18%, which
    /// is what happened.
    fn complex_energy(f: &Fixture, c_real: &Matrix<f64>, c_imaginary: &Matrix<f64>) -> f64 {
        let nbf = f.nbf;
        let mut p_real = Matrix::zeros(nbf, nbf);
        let mut p_imaginary = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..nbf {
                let mut re = 0.0;
                let mut im = 0.0;
                for i in 0..f.n_occ {
                    re += c_real.get(mu, i) * c_real.get(nu, i)
                        + c_imaginary.get(mu, i) * c_imaginary.get(nu, i);
                    im += c_imaginary.get(mu, i) * c_real.get(nu, i)
                        - c_real.get(mu, i) * c_imaginary.get(nu, i);
                }
                p_real.set(mu, nu, 2.0 * re);
                p_imaginary.set(mu, nu, 2.0 * im);
            }
        }

        let (j_real, k_real) = f.eri.build_jk(&f.ctx, &p_real).expect("jk real");
        let k_imaginary = f
            .eri
            .build_exchange_antisymmetric(&f.ctx, &p_imaginary)
            .expect("antisymmetric exchange");

        trace_product(&p_real, &f.h_core) + 0.5 * trace_product(&p_real, &j_real)
            - 0.25 * (trace_product(&p_real, &k_real) + trace_product(&p_imaginary, &k_imaginary))
    }

    /// Displace along an imaginary rotation by `step` and return the energy.
    fn energy_at(f: &Fixture, lambda: &Matrix<f64>, step: f64) -> f64 {
        let n_mo = f.coefficients.cols();
        let generator = imaginary_generator(&scaled(lambda, step), f.n_occ, n_mo);
        let (rotation_real, rotation_imaginary) = expm_imaginary(&generator);
        let c_real = f.coefficients.matmul(&rotation_real).expect("C real");
        let c_imaginary = f
            .coefficients
            .matmul(&rotation_imaginary)
            .expect("C imaginary");
        complex_energy(f, &c_real, &c_imaginary)
    }

    /// At zero displacement the complex machinery must reproduce the ordinary
    /// real energy. Without this the finite differences below could be measuring
    /// a different functional and agreeing with themselves.
    #[test]
    fn the_complex_energy_reduces_to_the_real_one() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let lambda = direction(n_virt, f.n_occ);

        let complex = energy_at(&f, &lambda, 0.0);
        let real = {
            let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
            let g = f.eri.build_g(&f.ctx, &density).expect("G");
            let fock = f.h_core.axpy(1.0, &g).expect("F");
            0.5 * (trace_product(&density, &f.h_core) + trace_product(&density, &fock))
        };
        assert!(
            (complex - real).abs() < 1e-12,
            "complex evaluator gives {complex:.12}, real gives {real:.12}"
        );
    }

    /// A real solution must be stationary with respect to becoming complex.
    ///
    /// This is the claim that makes the gradient zero by symmetry, and it is
    /// worth measuring rather than asserting: if it were false, the whole
    /// second-derivative analysis would be looking at the wrong thing.
    #[test]
    fn the_energy_is_stationary_along_an_imaginary_rotation() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let lambda = direction(n_virt, f.n_occ);

        let step = 1e-4;
        let slope = (energy_at(&f, &lambda, step) - energy_at(&f, &lambda, -step)) / (2.0 * step);
        assert!(
            slope.abs() < 1e-8,
            "the energy has slope {slope:e} along an imaginary rotation"
        );
    }

    /// The imaginary Hessian must be the second derivative of that energy.
    #[test]
    fn the_complex_hessian_matches_a_finite_difference() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let lambda = vec![direction(n_virt, f.n_occ)];
        let fock = converged_fock(&f);

        let problem =
            RhfComplex::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("problem");
        let analytic = dot(&lambda, &problem.hessian_vector(&lambda).expect("Hv"));

        let step = 1e-3;
        let numeric = (energy_at(&f, &lambda[0], step) - 2.0 * energy_at(&f, &lambda[0], 0.0)
            + energy_at(&f, &lambda[0], -step))
            / (step * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "λ·Hλ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
    }
}

#[cfg(test)]
mod spin_flip_tests {
    use super::tests::*;
    use super::*;
    use crate::stability::lowest_mode;

    /// For a closed-shell reference the spin-flip Hessian must have the same
    /// lowest eigenvalue as the triplet one.
    ///
    /// This is a theorem, not a coincidence: a singlet reference has no
    /// preferred spin axis, so the three `M_s` components of a triplet
    /// excitation are degenerate. The `S_z`-preserving component is what
    /// [`RhfTriplet`] computes and the `S_z`-changing ones are what [`SpinFlip`]
    /// computes, so they must agree.
    ///
    /// It makes an unusually good oracle: it needs no reference number, no
    /// finite differences and no second implementation, and it constrains the
    /// factor, the sign and the exchange contraction all at once.
    #[test]
    fn spin_flip_is_degenerate_with_the_triplet_on_a_closed_shell_reference() {
        let f = fixture();
        let fock = converged_fock(&f);

        let triplet =
            RhfTriplet::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("triplet");
        let flip = SpinFlip::new(
            &f.ctx,
            [&fock, &fock],
            [&f.coefficients, &f.coefficients],
            [f.n_occ, f.n_occ],
            &f.eri,
        )
        .expect("spin flip");

        let by_triplet = lowest_mode(&f.ctx, &triplet, 80, 1e-10).expect("triplet mode");
        let by_flip = lowest_mode(&f.ctx, &flip, 80, 1e-10).expect("flip mode");

        assert!(
            by_triplet.converged && by_flip.converged,
            "did not converge"
        );
        assert!(
            (by_triplet.eigenvalue - by_flip.eigenvalue).abs() < 1e-8,
            "triplet gives {:.12}, spin flip gives {:.12}; a closed-shell \
             reference requires these to be degenerate",
            by_triplet.eigenvalue,
            by_flip.eigenvalue
        );
    }

    /// The spin-flip spectrum is the union of the two triplet spectra.
    ///
    /// Not two copies of the real triplet, which is the natural guess and is
    /// wrong: the `u` and `v` blocks couple, and their symmetric and
    /// antisymmetric combinations are the real and imaginary triplets. The guess
    /// survives a lowest-eigenvalue check and dies here, which is why the full
    /// spectrum is worth comparing.
    #[test]
    fn the_two_spectra_agree_on_a_closed_shell_reference() {
        use super::dense_hessian_tests::dense;

        let f = fixture();
        let fock = converged_fock(&f);

        let triplet =
            RhfTriplet::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("triplet");
        let flip = SpinFlip::new(
            &f.ctx,
            [&fock, &fock],
            [&f.coefficients, &f.coefficients],
            [f.n_occ, f.n_occ],
            &f.eri,
        )
        .expect("spin flip");

        let imaginary = RhfTripletComplex::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri)
            .expect("imaginary triplet");

        let (n_triplet, triplet_matrix) = dense(&triplet);
        let (_, imaginary_matrix) = dense(&imaginary);
        let (n_flip, flip_matrix) = dense(&flip);
        assert_eq!(n_flip, 2 * n_triplet, "unexpected parameter counts");

        let mut want: Vec<f64> = linalg::eigh(&f.ctx, &triplet_matrix).expect("eigh").0;
        want.extend(linalg::eigh(&f.ctx, &imaginary_matrix).expect("eigh").0);
        want.sort_by(|a, b| a.partial_cmp(b).expect("finite"));

        let got = linalg::eigh(&f.ctx, &flip_matrix).expect("eigh").0;

        for (k, (got, want)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-8,
                "eigenvalue {k}: spin flip {got:.10} vs the triplet union {want:.10}"
            );
        }
    }
}

#[cfg(test)]
mod ghf_tests {
    use super::tests::*;
    use super::*;
    use crate::driver::{density_from_coefficients, trace_product};

    /// `Σ_ab A_ab B_ba` — the matrix trace of a product, which is *not*
    /// `trace_product` unless both arguments are symmetric.
    fn trace_of_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        let mut acc = 0.0;
        for i in 0..a.rows() {
            for j in 0..a.cols() {
                acc += a.get(i, j) * b.get(j, i);
            }
        }
        acc
    }

    /// Spin-orbital rotation generator with only the spin-flip blocks filled.
    ///
    /// The spinor index runs alpha orbitals first, then beta. Antisymmetric, so
    /// `exp(K)` is orthogonal and the rotated spinors stay orthonormal.
    fn spin_flip_generator(
        u: &Matrix<f64>,
        v: &Matrix<f64>,
        n_occ: usize,
        n_mo: usize,
        step: f64,
    ) -> Matrix<f64> {
        let mut k = Matrix::zeros(2 * n_mo, 2 * n_mo);
        // u: alpha-occupied i -> beta-virtual a.
        for a_index in 0..u.rows() {
            for i in 0..n_occ {
                let value = step * u.get(a_index, i);
                let beta_virtual = n_mo + n_occ + a_index;
                k.set(beta_virtual, i, value);
                k.set(i, beta_virtual, -value);
            }
        }
        // v: beta-occupied i -> alpha-virtual a.
        for a_index in 0..v.rows() {
            for i in 0..n_occ {
                let value = step * v.get(a_index, i);
                let alpha_virtual = n_occ + a_index;
                let beta_occupied = n_mo + i;
                k.set(alpha_virtual, beta_occupied, value);
                k.set(beta_occupied, alpha_virtual, -value);
            }
        }
        k
    }

    /// GHF energy after a spin-flip rotation of the closed-shell reference.
    fn ghf_energy(f: &Fixture, u: &Matrix<f64>, v: &Matrix<f64>, step: f64) -> f64 {
        let nbf = f.nbf;
        let n_mo = f.coefficients.cols();
        let generator = spin_flip_generator(u, v, f.n_occ, n_mo, step);
        let rotation = linalg::expm_skew(&generator).expect("expm");

        // Reference spinors: the first `n_mo` are pure alpha, the rest pure beta.
        let mut c_alpha = Matrix::zeros(nbf, 2 * n_mo);
        let mut c_beta = Matrix::zeros(nbf, 2 * n_mo);
        for mu in 0..nbf {
            for p in 0..n_mo {
                c_alpha.set(mu, p, f.coefficients.get(mu, p));
                c_beta.set(mu, n_mo + p, f.coefficients.get(mu, p));
            }
        }
        let c_alpha = c_alpha.matmul(&rotation).expect("rotate alpha");
        let c_beta = c_beta.matmul(&rotation).expect("rotate beta");

        // Occupied spinors: alpha 0..n_occ and beta n_mo..n_mo+n_occ.
        let occupied: Vec<usize> = (0..f.n_occ).chain(n_mo..(n_mo + f.n_occ)).collect();
        let block = |left: &Matrix<f64>, right: &Matrix<f64>| {
            let mut p = Matrix::zeros(nbf, nbf);
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for &k in &occupied {
                        acc += left.get(mu, k) * right.get(nu, k);
                    }
                    p.set(mu, nu, acc);
                }
            }
            p
        };
        let p_aa = block(&c_alpha, &c_alpha);
        let p_bb = block(&c_beta, &c_beta);
        let p_ab = block(&c_alpha, &c_beta);
        let p_ba = block(&c_beta, &c_alpha);

        let p_total = p_aa.axpy(1.0, &p_bb).expect("total");
        let (j_total, _) = f.eri.build_jk(&f.ctx, &p_total).expect("J");
        let (_, k_aa) = f.eri.build_jk(&f.ctx, &p_aa).expect("K aa");
        let (_, k_bb) = f.eri.build_jk(&f.ctx, &p_bb).expect("K bb");
        let k_ab = f.eri.build_exchange_general(&f.ctx, &p_ab).expect("K ab");
        let k_ba = f.eri.build_exchange_general(&f.ctx, &p_ba).expect("K ba");

        trace_product(&p_total, &f.h_core) + 0.5 * trace_product(&p_total, &j_total)
            - 0.5
                * (trace_product(&p_aa, &k_aa)
                    + trace_product(&p_bb, &k_bb)
                    + trace_of_product(&p_ab, &k_ba)
                    + trace_of_product(&p_ba, &k_ab))
    }

    /// The GHF evaluator must reproduce the RHF energy at zero rotation.
    #[test]
    fn the_ghf_energy_reduces_to_the_closed_shell_one() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let u = direction(n_virt, f.n_occ);
        let v = scaled(&direction(n_virt, f.n_occ), -0.6);

        let ghf = ghf_energy(&f, &u, &v, 0.0);
        let rhf = {
            let density = density_from_coefficients(&f.coefficients, f.n_occ, f.nbf, 2.0);
            let g = f.eri.build_g(&f.ctx, &density).expect("G");
            let fock = f.h_core.axpy(1.0, &g).expect("F");
            0.5 * (trace_product(&density, &f.h_core) + trace_product(&density, &fock))
        };
        assert!(
            (ghf - rhf).abs() < 1e-11,
            "GHF evaluator gives {ghf:.12}, RHF gives {rhf:.12}"
        );
    }

    /// The spin-flip Hessian must be the second derivative of the GHF energy.
    #[test]
    fn the_spin_flip_hessian_matches_a_finite_difference() {
        let f = fixture();
        let n_virt = f.coefficients.cols() - f.n_occ;
        let u = direction(n_virt, f.n_occ);
        let v = scaled(&direction(n_virt, f.n_occ), -0.6);
        let kappa = vec![u.clone(), v.clone()];
        let fock = converged_fock(&f);

        let problem = SpinFlip::new(
            &f.ctx,
            [&fock, &fock],
            [&f.coefficients, &f.coefficients],
            [f.n_occ, f.n_occ],
            &f.eri,
        )
        .expect("problem");
        let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));

        let step = 1e-3;
        let numeric = (ghf_energy(&f, &u, &v, step) - 2.0 * ghf_energy(&f, &u, &v, 0.0)
            + ghf_energy(&f, &u, &v, -step))
            / (step * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
    }
}

#[cfg(test)]
pub(crate) mod rohf_tests_support {
    use super::tests::*;
    use super::*;
    use crate::driver::{ScfSettings, density_from_coefficients, prepare, trace_product};
    use crate::rohf;
    use qemicore_basis::BasisSet;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};

    pub(crate) struct OpenShell {
        pub(crate) ctx: Ctx,
        pub(crate) eri: Repulsion,
        pub(crate) h_core: Matrix<f64>,
        pub(crate) coefficients: Matrix<f64>,
        pub(crate) occupation: [usize; 2],
    }

    /// A converged ROHF solution to interrogate.
    pub(crate) fn converged_state(
        atoms: &[(&str, [f64; 3])],
        charge: i32,
        multiplicity: u32,
    ) -> OpenShell {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(s, [x, y, z])| Atom::new(s, Point::angstrom(*x, *y, *z)).expect("atom"))
                .collect(),
            charge,
            multiplicity,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let occ = mol.occupation().expect("occupation");
        let prep = prepare(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            occ.alpha,
        )
        .expect("prepare");
        let result = rohf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rohf");
        OpenShell {
            ctx,
            eri: prep.eri,
            h_core: prep.h_core,
            coefficients: result.coefficients,
            occupation: [occ.alpha, occ.beta],
        }
    }

    /// `F_α` and `F_β` at the given orbitals, plus the electronic energy.
    pub(crate) fn spin_fock(s: &OpenShell, coefficients: &Matrix<f64>) -> ([Matrix<f64>; 2], f64) {
        let nbf = s.h_core.rows();
        let p_alpha = density_from_coefficients(coefficients, s.occupation[0], nbf, 1.0);
        let p_beta = density_from_coefficients(coefficients, s.occupation[1], nbf, 1.0);
        let (j_alpha, k_alpha) = s.eri.build_jk(&s.ctx, &p_alpha).expect("jk α");
        let (j_beta, k_beta) = s.eri.build_jk(&s.ctx, &p_beta).expect("jk β");
        let j_total = j_alpha.axpy(1.0, &j_beta).expect("J");
        let fock = [
            s.h_core
                .axpy(1.0, &j_total)
                .expect("h+J")
                .axpy(-1.0, &k_alpha)
                .expect("F α"),
            s.h_core
                .axpy(1.0, &j_total)
                .expect("h+J")
                .axpy(-1.0, &k_beta)
                .expect("F β"),
        ];
        let p_total = p_alpha.axpy(1.0, &p_beta).expect("P");
        let energy = 0.5
            * (trace_product(&p_total, &s.h_core)
                + trace_product(&p_alpha, &fock[0])
                + trace_product(&p_beta, &fock[1]));
        (fock, energy)
    }

    /// Apply a ROHF rotation: one spatial rotation, both spins.
    fn rotate_spatial(s: &OpenShell, kappa: &Rotation, step: f64) -> Matrix<f64> {
        let n_mo = s.coefficients.cols();
        let n_closed = s.occupation[1];
        let n_open = s.occupation[0] - n_closed;
        let mut k = Matrix::zeros(n_mo, n_mo);
        let mut place = |row: usize, col: usize, value: f64| {
            k.set(row, col, value);
            k.set(col, row, -value);
        };
        for i in 0..n_closed {
            for t in 0..n_open {
                place(n_closed + t, i, step * kappa[0].get(t, i));
            }
            for a in 0..(n_mo - s.occupation[0]) {
                place(s.occupation[0] + a, i, step * kappa[1].get(a, i));
            }
        }
        for t in 0..n_open {
            for a in 0..(n_mo - s.occupation[0]) {
                place(s.occupation[0] + a, n_closed + t, step * kappa[2].get(a, t));
            }
        }
        s.coefficients
            .matmul(&linalg::expm_skew(&k).expect("expm"))
            .expect("rotate")
    }

    fn directions(s: &OpenShell) -> Rotation {
        let n_closed = s.occupation[1];
        let n_open = s.occupation[0] - n_closed;
        let n_virtual = s.coefficients.cols() - s.occupation[0];
        vec![
            direction(n_open, n_closed),
            scaled(&direction(n_virtual, n_closed), 0.8),
            scaled(&direction(n_virtual, n_open), -0.6),
        ]
    }

    /// A converged ROHF solution must have a vanishing ROHF gradient.
    ///
    /// The cheapest and sharpest check on the embedding: the *UHF* gradient at
    /// this point is not zero — that is why UHF sits below ROHF — so only a
    /// correct projection can bring it to zero. A transposed index or a missing
    /// `c→v` sum would leave a visible residue.
    #[test]
    fn the_rohf_gradient_vanishes_at_a_converged_solution() {
        let s = converged_state(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 0, 2);
        let (fock, _) = spin_fock(&s, &s.coefficients);
        let problem = Rohf::new(
            &s.ctx,
            [&fock[0], &fock[1]],
            &s.coefficients,
            s.occupation,
            &s.eri,
        )
        .expect("problem");

        let gradient = problem.gradient().expect("gradient");
        assert!(
            norm(&gradient) < 1e-6,
            "the projected gradient is {:e} at a converged solution",
            norm(&gradient)
        );

        // And the unprojected UHF gradient is not zero, so the test above is not
        // passing for a trivial reason.
        let unconstrained = Uhf::new(
            &s.ctx,
            [&fock[0], &fock[1]],
            [&s.coefficients, &s.coefficients],
            s.occupation,
            &s.eri,
        )
        .expect("uhf")
        .gradient()
        .expect("gradient");
        assert!(
            norm(&unconstrained) > 1e-3,
            "the UHF gradient vanishes too, so the projection proved nothing"
        );
    }

    /// The ROHF Hessian must be the second derivative of the ROHF energy.
    #[test]
    fn the_rohf_hessian_matches_a_finite_difference() {
        let s = converged_state(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 0, 2);
        let (fock, energy) = spin_fock(&s, &s.coefficients);
        let kappa = directions(&s);

        let problem = Rohf::new(
            &s.ctx,
            [&fock[0], &fock[1]],
            &s.coefficients,
            s.occupation,
            &s.eri,
        )
        .expect("problem");
        let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));

        let step = 1e-3;
        let plus = spin_fock(&s, &rotate_spatial(&s, &kappa, step)).1;
        let minus = spin_fock(&s, &rotate_spatial(&s, &kappa, -step)).1;
        let numeric = (plus - 2.0 * energy + minus) / (step * step);

        let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
        assert!(
            error < 1e-5,
            "κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, relative error {error:e}"
        );
    }

    /// The Hessian must be symmetric — the check that catches a wrong adjoint.
    #[test]
    fn the_rohf_hessian_is_symmetric() {
        let s = converged_state(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 0, 2);
        let (fock, _) = spin_fock(&s, &s.coefficients);
        let problem = Rohf::new(
            &s.ctx,
            [&fock[0], &fock[1]],
            &s.coefficients,
            s.occupation,
            &s.eri,
        )
        .expect("problem");

        let x = directions(&s);
        let mut y = directions(&s);
        y[1] = scaled(&y[1], -1.4);
        let corner = y[0].get(0, 0) + 0.07;
        y[0].set(0, 0, corner);

        let xhy = dot(&x, &problem.hessian_vector(&y).expect("Hy"));
        let yhx = dot(&y, &problem.hessian_vector(&x).expect("Hx"));
        assert!(
            (xhy - yhx).abs() < 1e-12 * xhy.abs().max(1.0),
            "x·Hy = {xhy:.14}, y·Hx = {yhx:.14}"
        );
    }

    /// With no open shell, ROHF is RHF, and the two Hessians must agree exactly.
    ///
    /// A different code path reaching the same operator: the RHF Hessian is
    /// written directly, the ROHF one is the UHF Hessian projected onto the
    /// shared-orbital subspace. They have no arithmetic in common.
    #[test]
    fn a_closed_shell_rohf_hessian_equals_the_rhf_one() {
        let f = fixture();
        let fock = converged_fock(&f);
        let n_virt = f.coefficients.cols() - f.n_occ;
        let kappa = direction(n_virt, f.n_occ);

        let restricted = Rhf::new(&f.ctx, &fock, &f.coefficients, f.n_occ, &f.eri).expect("rhf");
        let by_rhf = restricted.hessian_vector(&vec![kappa.clone()]).expect("Hv");

        let open = Rohf::new(
            &f.ctx,
            [&fock, &fock],
            &f.coefficients,
            [f.n_occ, f.n_occ],
            &f.eri,
        )
        .expect("rohf");
        // No open shell: the `c→o` and `o→v` blocks are empty.
        let by_rohf = open
            .hessian_vector(&vec![
                Matrix::zeros(0, f.n_occ),
                kappa.clone(),
                Matrix::zeros(n_virt, 0),
            ])
            .expect("Hv");

        let difference = by_rhf[0].axpy(-1.0, &by_rohf[1]).expect("diff").max_abs();
        assert!(
            difference < 1e-12,
            "the closed-shell ROHF and RHF Hessians differ by {difference:e}"
        );
    }
}

#[cfg(test)]
mod open_shell_hessian_tests {
    use super::rohf_tests_support::*;
    use super::tests::direction;
    use super::*;
    use crate::driver::trace_product;

    fn trace_of_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        let mut acc = 0.0;
        for i in 0..a.rows() {
            for j in 0..a.cols() {
                acc += a.get(i, j) * b.get(j, i);
            }
        }
        acc
    }

    /// GHF energy after a spin-flip rotation of an **open-shell** collinear
    /// reference.
    ///
    /// The closed-shell version of this lives in `ghf_tests`. It is repeated for
    /// unequal alpha and beta occupations because that is a different code path
    /// through the same Hessian, and the closed-shell test cannot exercise it.
    fn ghf_energy(s: &OpenShell, kappa: &Rotation, step: f64) -> f64 {
        let nbf = s.h_core.rows();
        let n_mo = s.coefficients.cols();
        let [n_alpha, n_beta] = s.occupation;

        let mut k = Matrix::zeros(2 * n_mo, 2 * n_mo);
        // u: alpha-occupied -> beta-virtual.
        for a_index in 0..kappa[0].rows() {
            for i in 0..n_alpha {
                let value = step * kappa[0].get(a_index, i);
                let target = n_mo + n_beta + a_index;
                k.set(target, i, value);
                k.set(i, target, -value);
            }
        }
        // v: beta-occupied -> alpha-virtual.
        for a_index in 0..kappa[1].rows() {
            for i in 0..n_beta {
                let value = step * kappa[1].get(a_index, i);
                let target = n_alpha + a_index;
                let source = n_mo + i;
                k.set(target, source, value);
                k.set(source, target, -value);
            }
        }
        let rotation = linalg::expm_skew(&k).expect("expm");

        let mut c_alpha = Matrix::zeros(nbf, 2 * n_mo);
        let mut c_beta = Matrix::zeros(nbf, 2 * n_mo);
        for mu in 0..nbf {
            for p in 0..n_mo {
                c_alpha.set(mu, p, s.coefficients.get(mu, p));
                c_beta.set(mu, n_mo + p, s.coefficients.get(mu, p));
            }
        }
        let c_alpha = c_alpha.matmul(&rotation).expect("rotate alpha");
        let c_beta = c_beta.matmul(&rotation).expect("rotate beta");

        let occupied: Vec<usize> = (0..n_alpha).chain(n_mo..(n_mo + n_beta)).collect();
        let block = |left: &Matrix<f64>, right: &Matrix<f64>| {
            let mut p = Matrix::zeros(nbf, nbf);
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for &k in &occupied {
                        acc += left.get(mu, k) * right.get(nu, k);
                    }
                    p.set(mu, nu, acc);
                }
            }
            p
        };
        let p_aa = block(&c_alpha, &c_alpha);
        let p_bb = block(&c_beta, &c_beta);
        let p_ab = block(&c_alpha, &c_beta);
        let p_ba = block(&c_beta, &c_alpha);

        let p_total = p_aa.axpy(1.0, &p_bb).expect("total");
        let (j_total, _) = s.eri.build_jk(&s.ctx, &p_total).expect("J");
        let (_, k_aa) = s.eri.build_jk(&s.ctx, &p_aa).expect("K aa");
        let (_, k_bb) = s.eri.build_jk(&s.ctx, &p_bb).expect("K bb");
        let k_ab = s.eri.build_exchange_general(&s.ctx, &p_ab).expect("K ab");
        let k_ba = s.eri.build_exchange_general(&s.ctx, &p_ba).expect("K ba");

        trace_product(&p_total, &s.h_core) + 0.5 * trace_product(&p_total, &j_total)
            - 0.5
                * (trace_product(&p_aa, &k_aa)
                    + trace_product(&p_bb, &k_bb)
                    + trace_of_product(&p_ab, &k_ba)
                    + trace_of_product(&p_ba, &k_ab))
    }

    /// The spin-flip Hessian at an *open-shell* reference.
    ///
    /// The closed-shell check could not answer this: with equal occupations the
    /// two spin-flip blocks have the same shape and several index slips cancel.
    #[test]
    fn the_spin_flip_hessian_matches_a_finite_difference_on_open_shells() {
        for (name, atoms, charge, mult) in [
            ("C triplet", vec![("C", [0.0, 0.0, 0.0])], 0, 3),
            (
                "O2 triplet",
                vec![("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.208])],
                0,
                3,
            ),
            (
                "OH doublet",
                vec![("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])],
                0,
                2,
            ),
        ] {
            let s = converged_state(&atoms, charge, mult);
            let (fock, _) = spin_fock(&s, &s.coefficients);
            let problem = SpinFlip::new(
                &s.ctx,
                [&fock[0], &fock[1]],
                [&s.coefficients, &s.coefficients],
                s.occupation,
                &s.eri,
            )
            .expect("spin flip");
            let shape = problem.preconditioner();
            let kappa = vec![
                direction(shape[0].rows(), shape[0].cols()),
                scaled(&direction(shape[1].rows(), shape[1].cols()), -0.7),
            ];
            let analytic = dot(&kappa, &problem.hessian_vector(&kappa).expect("Hv"));
            let step = 1e-3;
            let numeric = (ghf_energy(&s, &kappa, step) - 2.0 * ghf_energy(&s, &kappa, 0.0)
                + ghf_energy(&s, &kappa, -step))
                / (step * step);
            let error = (analytic - numeric).abs() / numeric.abs().max(1.0);
            assert!(
                error < 1e-5,
                "{name}: κ·Hκ {analytic:.10} vs finite difference {numeric:.10}, \
                 relative error {error:e}"
            );
        }
    }

    /// Davidson must find the true lowest eigenvalue of a real molecular
    /// Hessian, checked against building the whole thing and diagonalizing it.
    ///
    /// This is the test that caught a solver reporting `converged = true` with
    /// the wrong answer: seeded from a single coordinate, Davidson stayed inside
    /// one spatial-symmetry block and returned `+1.08e-1` for an O2 spin-flip
    /// Hessian whose lowest eigenvalue is `-7.19e-3`. Stable, it said, about an
    /// unstable solution.
    ///
    /// The model-operator tests elsewhere could not catch it — they have no
    /// symmetry to be trapped by. Only a real Hessian does.
    #[test]
    fn davidson_finds_the_true_lowest_eigenvalue_of_molecular_hessians() {
        use super::dense_hessian_tests::dense;
        use crate::stability::lowest_mode;

        for (name, atoms, charge, mult) in [
            ("C triplet", vec![("C", [0.0, 0.0, 0.0])], 0, 3),
            (
                "O2 triplet",
                vec![("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.208])],
                0,
                3,
            ),
            (
                "OH doublet",
                vec![("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])],
                0,
                2,
            ),
        ] {
            let s = converged_state(&atoms, charge, mult);
            let (fock, _) = spin_fock(&s, &s.coefficients);
            let flip = SpinFlip::new(
                &s.ctx,
                [&fock[0], &fock[1]],
                [&s.coefficients, &s.coefficients],
                s.occupation,
                &s.eri,
            )
            .expect("spin flip");
            let internal = Rohf::new(
                &s.ctx,
                [&fock[0], &fock[1]],
                &s.coefficients,
                s.occupation,
                &s.eri,
            )
            .expect("rohf");

            for (label, problem) in [
                ("spin-flip", &flip as &dyn SecondOrder),
                ("real     ", &internal as &dyn SecondOrder),
            ] {
                let (n, matrix) = dense(problem);
                let values = linalg::eigh(&s.ctx, &matrix).expect("eigh").0;
                let found = lowest_mode(&s.ctx, problem, 60, 1e-5).expect("davidson");
                assert!(
                    (found.eigenvalue - values[0]).abs() < 1e-7,
                    "{name} {label} ({n} parameters): Davidson gives {:.10e} \
                     (converged {}), dense diagonalization gives {:.10e}",
                    found.eigenvalue,
                    found.converged,
                    values[0]
                );
            }
        }
    }

    /// Rotating every spin together costs nothing, so the energy is flat along
    /// that direction: `g·Hg = 0` exactly, at any collinear solution.
    ///
    /// The stronger statement `Hg = 0` holds only where the solution is also a
    /// stationary point of the generalized energy — true for the atoms below,
    /// false for O2 and OH. Where it fails, it *proves* an instability: a
    /// symmetric operator with `g·Hg = 0` and `Hg ≠ 0` cannot be semidefinite.
    /// That is an independent confirmation of the negative eigenvalues Davidson
    /// reports for those two, arrived at without diagonalizing anything.
    #[test]
    fn the_global_spin_rotation_is_flat() {
        for (name, atoms, charge, mult) in [
            ("C triplet", vec![("C", [0.0, 0.0, 0.0])], 0, 3),
            ("N quartet", vec![("N", [0.0, 0.0, 0.0])], 0, 4),
            (
                "O2 triplet",
                vec![("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.208])],
                0,
                3,
            ),
            (
                "OH doublet",
                vec![("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])],
                0,
                2,
            ),
        ] {
            let s = converged_state(&atoms, charge, mult);
            let (fock, _) = spin_fock(&s, &s.coefficients);
            let problem = SpinFlip::new(
                &s.ctx,
                [&fock[0], &fock[1]],
                [&s.coefficients, &s.coefficients],
                s.occupation,
                &s.eri,
            )
            .expect("spin flip");

            // Goldstone vector: each open orbital's alpha part acquires the beta
            // part of the same spatial orbital.
            let n_closed = s.occupation[1];
            let n_open = s.occupation[0] - n_closed;
            let mut goldstone = zeros_like(&problem.preconditioner());
            for t in 0..n_open {
                // beta-virtual index of open orbital (n_closed + t) is t.
                goldstone[0].set(t, n_closed + t, 1.0);
            }
            let image = problem.hessian_vector(&goldstone).expect("Hv");
            let curvature = dot(&goldstone, &image) / dot(&goldstone, &goldstone);
            assert!(
                curvature.abs() < 1e-12,
                "{name}: the energy is not flat along a global spin rotation, \
                 curvature {curvature:e}"
            );

            // Where `Hg` also vanishes the point is a generalized stationary
            // point; where it does not, the operator is provably indefinite.
            if norm(&image) > 1e-8 {
                let mode =
                    crate::stability::lowest_mode(&s.ctx, &problem, 60, 1e-6).expect("davidson");
                assert!(
                    mode.eigenvalue < -1e-6,
                    "{name}: `Hg` is nonzero, so a negative eigenvalue must exist, \
                     but the lowest found is {:e}",
                    mode.eigenvalue
                );
            }
        }
    }
}

#[cfg(test)]
mod mo_tests {
    use super::tests::*;
    use super::*;

    /// Each class's MO-block operator is its density-route operator: the same
    /// product, gradient and diagonal on a non-stationary point, where a wrong
    /// sign or a transposed index in either the blocks or the coupling table
    /// would show.
    #[test]
    fn every_class_from_the_mo_blocks_is_its_density_route_operator() {
        let f = fixture();
        let fock = converged_fock(&f);
        let n_virt = f.coefficients.cols() - f.n_occ;
        let (occupied, virtual_) = split_blocks(&f.coefficients, f.n_occ);
        let held = f
            .eri
            .response_blocks(&f.ctx, &occupied, &virtual_)
            .expect("blocks")
            .expect("water in STO-3G is admitted");
        let kappa = vec![direction(n_virt, f.n_occ)];
        let (c, n) = (&f.coefficients, f.n_occ);
        let routes: [(RhfClass, Box<dyn SecondOrder>); 4] = [
            (
                RhfClass::Singlet,
                Box::new(Rhf::new(&f.ctx, &fock, c, n, &f.eri).expect("rhf")),
            ),
            (
                RhfClass::Triplet,
                Box::new(RhfTriplet::new(&f.ctx, &fock, c, n, &f.eri).expect("triplet")),
            ),
            (
                RhfClass::SingletImaginary,
                Box::new(RhfComplex::new(&f.ctx, &fock, c, n, &f.eri).expect("complex")),
            ),
            (
                RhfClass::TripletImaginary,
                Box::new(RhfTripletComplex::new(&f.ctx, &fock, c, n, &f.eri).expect("flip")),
            ),
        ];
        for (class, density_route) in &routes {
            let mo = MoRhf::new(&f.ctx, &fock, c, n, &held, *class).expect("mo");
            let want = density_route.hessian_vector(&kappa).expect("Hv");
            let got = mo.hessian_vector(&kappa).expect("Hv");
            let scale = want[0].max_abs();
            let product = got[0].axpy(-1.0, &want[0]).expect("diff").max_abs();
            assert!(
                product <= 1e-13 * scale.max(1.0),
                "{class:?}: products differ by {product:e} (scale {scale:e})"
            );
            let gradient = mo.gradient().expect("g")[0]
                .axpy(-1.0, &density_route.gradient().expect("g")[0])
                .expect("diff")
                .max_abs();
            assert!(
                gradient < 1e-14,
                "{class:?}: gradients differ by {gradient:e}"
            );
            let diagonal = mo.preconditioner()[0]
                .axpy(-1.0, &density_route.preconditioner()[0])
                .expect("diff")
                .max_abs();
            assert!(
                diagonal == 0.0,
                "{class:?}: diagonals differ by {diagonal:e}"
            );
        }
    }

    #[test]
    fn blocks_for_another_solution_are_refused() {
        let f = fixture();
        let fock = converged_fock(&f);
        let (occupied, virtual_) = split_blocks(&f.coefficients, f.n_occ - 1);
        let held = f
            .eri
            .response_blocks(&f.ctx, &occupied, &virtual_)
            .expect("blocks")
            .expect("admitted");
        assert!(
            MoRhf::new(
                &f.ctx,
                &fock,
                &f.coefficients,
                f.n_occ,
                &held,
                RhfClass::Singlet
            )
            .is_err()
        );
    }
}
