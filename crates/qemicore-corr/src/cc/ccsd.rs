//! Coupled-cluster singles and doubles, closed shell.
//!
//! The wavefunction is `exp(T₁ + T₂)|Φ⟩` and the amplitudes solve the
//! projected equations `⟨Φ_i^a| H̄ |Φ⟩ = 0`, `⟨Φ_ij^ab| H̄ |Φ⟩ = 0` with
//! `H̄ = e^{−T} H e^{T}`. The energy is not variational: it is the
//! expectation-free projection `⟨Φ| H̄ |Φ⟩`, and can lie below the exact one.
//!
//! # The equations as implemented
//!
//! Spin-adapted for a closed-shell determinant, so the unknowns are `t_i^a`
//! (`o·v` numbers) and `t_ij^ab = t_ji^ba` (`o²v²`, stored whole) over
//! *spatial* orbitals. They are the spin-summed form of the spin-orbital
//! equations of Purvis and Bartlett, factorised through one- and
//! two-particle intermediates so that no step costs more than `o²v⁴` — the
//! closed-shell reformulation Scuseria, Janssen and Schaefer introduced, in
//! the arrangement of Hirata, Podeszwa, Tobita and Bartlett, which is the
//! spin-summed counterpart of Stanton, Gauss, Watts and Bartlett's
//! spin-orbital intermediates. The transcription is not trusted on that
//! lineage: it is established by the exact results in the tests. In
//! chemists' notation, with `τ_ij^ab = t_ij^ab + t_i^a t_j^b`:
//!
//! ```text
//! E_corr = 2 Σ f_ia t_i^a + Σ [2(ia|jb) − (ib|ja)] τ_ij^ab
//! ```
//!
//! and each amplitude update divides a right-hand side by a difference of
//! Fock diagonals,
//!
//! ```text
//! t_i^a  ← R_i^a  / (f_ii − f_aa)
//! t_ij^ab ← R_ij^ab / (f_ii + f_jj − f_aa − f_bb)
//! ```
//!
//! where the right-hand sides are assembled in `amplitude_equations`, one
//! labelled contraction per term. The whole Fock matrix is kept — the
//! occupied–virtual block and the off-diagonal parts of the other two — so
//! the equations are those of CCSD for *any* closed-shell determinant, not
//! only a canonical Hartree–Fock one. Two consequences are tested rather
//! than asserted: rotating the occupied orbitals among themselves, or the
//! virtuals, leaves the energy unchanged; and for two electrons, where CCSD
//! is full configuration interaction, the energy is exact even from a
//! determinant that is not the Hartree–Fock one.
//!
//! # Convergence
//!
//! The amplitudes start from first order (the MP2 amplitudes) and are
//! updated by the quasi-Newton step above, extrapolated by DIIS over the
//! joint `(t₁, t₂)` vector with the amplitude change as the error vector
//! (Scuseria, Lee and Schaefer). Two conditions must hold together: the
//! energy has stopped moving, and the residual of the amplitude equations
//! themselves — in Hartree, not the step it implies — is small. Failing
//! either within the iteration limit is an error that carries the iteration
//! history; a number from unconverged amplitudes is never returned.
//!
//! # Frozen core
//!
//! Off by default, as for MP2, and recorded on the result. Frozen orbitals
//! stay in the reference determinant and its Fock matrix and are absent from
//! every excitation.

use std::collections::VecDeque;
use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::factorized::virtuals::{Dressed, FactoredVirtuals};
use super::system::{self, Shape, System};
use super::tensor::{Tensor, contract};
use super::{CANONICAL_TOLERANCE, Reference};

/// Largest DIIS subspace accepted.
///
/// Each retained vector is two `o²v²` arrays, so the subspace is a memory
/// setting as much as a convergence one and is bounded for that reason.
pub const MAX_DIIS_SPACE: usize = 20;

/// How many of the largest amplitudes of each rank the result lists.
pub const LARGEST_AMPLITUDES: usize = 5;

/// `T₁` diagnostic above which a single-reference treatment is suspect.
///
/// The value Lee and Taylor proposed with the diagnostic. Not a refusal: it
/// is a statement about the molecule, reported through
/// [`CcsdResult::suspect_reference`].
pub const T1_DIAGNOSTIC_THRESHOLD: f64 = 0.02;

/// Fraction of the correlation energy budgeted as CCSD's method error.
///
/// A heuristic, labelled as one on the term. What CCSD omits is dominated by
/// connected triples, which for single-reference molecules near equilibrium
/// are a few percent of the correlation energy; a tenth covers that with
/// margin and is not a bound.
pub const METHOD_ERROR_FRACTION: f64 = 0.1;

/// Settings for a CCSD calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CcsdSettings {
    /// Occupied orbitals to exclude from the correlation treatment, lowest
    /// first, or `None` for all-electron.
    pub frozen_core: Option<usize>,
    /// Largest change in the correlation energy between successive
    /// iterations at convergence, in Hartree.
    pub energy_tolerance: f64,
    /// Largest Euclidean norm of the amplitude-equation residual at
    /// convergence, in Hartree.
    pub residual_tolerance: f64,
    /// Amplitude updates allowed before the calculation is declared
    /// unconverged.
    pub max_iterations: u32,
    /// Amplitude vectors DIIS extrapolates over; `0` or `1` switches the
    /// extrapolation off.
    pub diis_space: usize,
}

impl Default for CcsdSettings {
    fn default() -> Self {
        Self {
            frozen_core: None, // all-electron, as for MP2
            energy_tolerance: 1e-9,
            residual_tolerance: 1e-7,
            max_iterations: 100,
            diis_space: 8,
        }
    }
}

/// One evaluation of the amplitude equations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iteration {
    /// `0` for the first-order starting amplitudes, then one per update.
    pub iteration: u32,
    /// Correlation energy of the amplitudes this iteration evaluated.
    pub correlation: f64,
    /// Change from the previous iteration's energy; for iteration `0`, the
    /// change from the uncorrelated reference, which is the energy itself.
    pub energy_change: f64,
    /// Euclidean norm of the residual of the singles and doubles equations
    /// at these amplitudes, in Hartree.
    pub residual_norm: f64,
}

/// A singles amplitude and the orbitals it connects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Single {
    /// The occupied orbital, as a column of the coefficient matrix.
    pub occupied: usize,
    /// The virtual orbital, as a column of the coefficient matrix.
    pub virtual_orbital: usize,
    /// `t_i^a`.
    pub amplitude: f64,
}

/// A doubles amplitude and the orbitals it connects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Double {
    /// The occupied orbitals `i, j`, as columns of the coefficient matrix.
    pub occupied: [usize; 2],
    /// The virtual orbitals `a, b`, as columns of the coefficient matrix.
    pub virtual_orbitals: [usize; 2],
    /// `t_ij^ab`, the amplitude of `i → a` together with `j → b`.
    pub amplitude: f64,
}

/// What a CCSD calculation produced.
#[derive(Debug, Clone)]
pub struct CcsdResult {
    /// CCSD correlation energy: what to add to the reference determinant's
    /// energy.
    pub correlation: f64,
    /// Electronic energy of the reference determinant in the supplied
    /// Hamiltonian, without nuclear repulsion.
    ///
    /// Computed here from the orbitals and the integrals, not taken from the
    /// caller, so comparing it with the SCF's electronic energy verifies
    /// that the two calculations used one Hamiltonian.
    pub reference_energy: f64,
    /// MP2 correlation energy, from the first-order amplitudes the iteration
    /// starts at.
    ///
    /// `None` unless the reference is canonical Hartree–Fock
    /// ([`Self::canonical`]): for any other determinant the starting
    /// amplitudes are a guess and their energy is not MP2.
    pub mp2_correlation: Option<f64>,
    /// `‖t₁‖ / √N`, with `N` the number of correlated electrons (Lee and
    /// Taylor). Zero when nothing is correlated.
    pub t1_diagnostic: f64,
    /// The singles amplitudes of largest magnitude, largest first.
    pub largest_singles: Vec<Single>,
    /// The doubles amplitudes of largest magnitude, largest first, each
    /// symmetry-equivalent pair `t_ij^ab = t_ji^ba` listed once.
    pub largest_doubles: Vec<Double>,
    /// Converged singles amplitudes, `[i·v + a]` over correlated occupied
    /// and virtual orbitals.
    pub t1: Vec<f64>,
    /// Converged doubles amplitudes, `[((i·o + j)·v + a)·v + b]`.
    pub t2: Vec<f64>,
    /// Correlated occupied orbitals, `o`.
    pub active_occupied: usize,
    /// Virtual orbitals, `v`.
    pub virtuals: usize,
    /// Occupied orbitals excluded from the correlation treatment.
    pub frozen_core: usize,
    /// Amplitude updates performed.
    pub iterations: u32,
    /// Residual norm of the amplitude equations at the returned amplitudes.
    pub residual_norm: f64,
    /// Every evaluation of the amplitude equations, in order.
    pub history: Vec<Iteration>,
    /// Largest `|f_ia|`: how far the reference is from satisfying the
    /// Brillouin condition, in Hartree.
    pub brillouin_violation: f64,
    /// Largest off-diagonal element of the occupied and virtual blocks of
    /// the Fock matrix, in Hartree: how far the orbitals are from canonical.
    pub off_diagonal_fock: f64,
    /// Whether both of those are within [`CANONICAL_TOLERANCE`].
    pub canonical: bool,
    /// Error budget contribution.
    pub budget: Budget,
}

impl CcsdResult {
    /// The `T₁` diagnostic when it is large enough to distrust a
    /// single-reference treatment: above [`T1_DIAGNOSTIC_THRESHOLD`].
    #[must_use]
    pub fn suspect_reference(&self) -> Option<f64> {
        (self.t1_diagnostic > T1_DIAGNOSTIC_THRESHOLD).then_some(self.t1_diagnostic)
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

pub(super) fn check_settings(settings: CcsdSettings) -> Result<()> {
    for (field, value) in [
        ("corr.ccsd.energy_tolerance", settings.energy_tolerance),
        ("corr.ccsd.residual_tolerance", settings.residual_tolerance),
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
            "corr.ccsd.max_iterations",
            "at least one amplitude update is needed".into(),
        ));
    }
    if settings.diis_space > MAX_DIIS_SPACE {
        return Err(invalid(
            "corr.ccsd.diis_space",
            format!(
                "{} DIIS vectors requested; the ceiling is {MAX_DIIS_SPACE}",
                settings.diis_space
            ),
        ));
    }
    Ok(())
}

/// Peak storage a CCSD calculation is admitted for, in bytes.
///
/// For `o` correlated occupied and `v` virtual orbitals, in doubles: the
/// integral blocks `o⁴ + o³v + 2o²v² + ov³ + v⁴`, plus the larger of the
/// `(o+v)⁴` array they are sorted from and the iteration's own workspace —
/// the three antisymmetrised integral combinations, the intermediates and
/// contraction temporaries (`15 o²v² + 3 ov³ + 5 o³v + 3 o⁴`) and the DIIS
/// history (`2 (diis_space + 1)(ov + o²v²)`). Rounded up to a mebibyte. The
/// caller's atomic-orbital integrals are additional, and the integral
/// transformation admits its own intermediates on top.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(active_occupied: usize, virtuals: usize, diis_space: usize) -> Result<u64> {
    let (o, v, d) = (
        active_occupied as u128,
        virtuals as u128,
        diis_space as u128,
    );
    let count = || -> Option<u128> {
        let (o2, v2) = (o.checked_mul(o)?, v.checked_mul(v)?);
        let o2v2 = o2.checked_mul(v2)?;
        let ov3 = o.checked_mul(v)?.checked_mul(v2)?;
        let o3v = o2.checked_mul(o)?.checked_mul(v)?;
        let o4 = o2.checked_mul(o2)?;
        let v4 = v2.checked_mul(v2)?;
        let n = o.checked_add(v)?;
        let n4 = n.checked_mul(n)?.checked_mul(n)?.checked_mul(n)?;
        let blocks = o4
            .checked_add(o3v)?
            .checked_add(o2v2.checked_mul(2)?)?
            .checked_add(ov3)?
            .checked_add(v4)?;
        let iteration = o2v2
            .checked_mul(15)?
            .checked_add(ov3.checked_mul(3)?)?
            .checked_add(o3v.checked_mul(5)?)?
            .checked_add(o4.checked_mul(3)?)?;
        let diis = d
            .checked_add(1)?
            .checked_mul(2)?
            .checked_mul(o.checked_mul(v)?.checked_add(o2v2)?)?;
        blocks.checked_add(n4.max(iteration.checked_add(diis)?))
    };
    count()
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.ccsd", "workspace byte count overflow".into()))
}

/// Closed-shell CCSD on the determinant `reference` describes.
///
/// The reference need not be canonical, nor satisfy the Brillouin condition:
/// the equations keep the whole Fock matrix, and the result reports how far
/// from canonical Hartree–Fock the reference was.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference or one above
/// [`super::MAX_ACTIVE_ORBITALS`]; [`QError::InvalidInput`] for inconsistent
/// arrays, orbitals that are not orthonormal, or settings out of range;
/// [`QError::MemoryExceeded`] when [`workspace_bytes`] does not fit the
/// budget; [`QError::Numeric`] for a reference that is not an aufbau ground
/// state, for amplitudes that diverge, and for amplitudes that do not
/// converge within `max_iterations` — the message then carries the iteration
/// history; and [`QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: CcsdSettings) -> Result<CcsdResult> {
    let ctx = ctx.child("corr/ccsd");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    let shape = system::shape(reference, settings.frozen_core)?;
    let _workspace = Reservation::new(
        &ctx,
        workspace_bytes(shape.o, shape.v, settings.diis_space)?,
    )?;
    let sys = system::prepare(&ctx, reference, shape, true)?;
    if shape.o == 0 {
        return Ok(uncorrelated(&sys));
    }
    iterate(&ctx, &sys, settings, Virtuals::Stored)
}

/// The result for a reference with every occupied orbital frozen: exactly
/// zero correlation, no amplitudes, nothing iterated.
pub(super) fn uncorrelated(sys: &System) -> CcsdResult {
    CcsdResult {
        correlation: 0.0,
        reference_energy: sys.reference_energy,
        mp2_correlation: sys.is_canonical(CANONICAL_TOLERANCE).then_some(0.0),
        t1_diagnostic: 0.0,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        t1: Vec::new(),
        t2: Vec::new(),
        active_occupied: 0,
        virtuals: sys.shape.v,
        frozen_core: sys.shape.frozen,
        iterations: 0,
        residual_norm: 0.0,
        history: Vec::new(),
        brillouin_violation: sys.brillouin,
        off_diagonal_fock: sys.off_diagonal,
        canonical: sys.is_canonical(CANONICAL_TOLERANCE),
        budget: Budget::new(),
    }
}

/// Where the residual's integrals with three and four virtual indices come
/// from: `(ia|bc)`, read by six terms, and `(ac|bd)`, read by the particle
/// ladder.
#[derive(Debug, Clone, Copy)]
pub(super) enum Virtuals<'a> {
    /// The system's stored blocks, contracted in place.
    Stored,
    /// Three-index factors: the system holds neither block, and every term
    /// that would read one is evaluated from the factors
    /// ([`crate::cc::factorized`]).
    Factored(&'a FactoredVirtuals),
}

/// The integral combinations every iteration contracts, formed once.
pub(super) struct Combined {
    /// `2(kc|ld) − (kd|lc)`, layout `[k, c, l, d]`.
    l: Tensor,
    /// `2(lc|ki) − (kc|li)`, layout `[l, c, k, i]`.
    m: Tensor,
    /// `2(kd|ac) − (kc|ad)`, layout `[k, d, a, c]`; only when the `(ia|bc)`
    /// block is stored.
    n: Option<Tensor>,
}

impl Combined {
    pub(super) fn new(sys: &System, virtuals: Virtuals<'_>) -> Result<Self> {
        let antisymmetrised = |direct: &Tensor, from: &str, to: &str| -> Result<Tensor> {
            let mut out = direct.clone();
            for x in out.data_mut() {
                *x *= 2.0;
            }
            out.add(-1.0, &direct.permuted(from, to)?)?;
            Ok(out)
        };
        Ok(Self {
            l: antisymmetrised(&sys.ovov, "kdlc", "kcld")?,
            m: antisymmetrised(&sys.ovoo, "kcli", "lcki")?,
            n: match virtuals {
                Virtuals::Stored => Some(antisymmetrised(&sys.ovvv, "kcad", "kdac")?),
                Virtuals::Factored(_) => None,
            },
        })
    }
}

/// The residual's terms that read `(ia|bc)`, from wherever it comes from.
///
/// The stored arm is the contraction of the stored block, written once
/// here; the factored arm hands each term to [`FactoredVirtuals`] with the
/// singles folded into the factors once per evaluation.
enum ThreeVirtual<'a> {
    Stored {
        sys: &'a System,
        n: &'a Tensor,
    },
    Factored {
        factors: &'a FactoredVirtuals,
        dressed: Dressed,
    },
}

impl<'a> ThreeVirtual<'a> {
    fn new(
        ctx: &Ctx,
        sys: &'a System,
        combined: &'a Combined,
        virtuals: Virtuals<'a>,
        t1: &Tensor,
    ) -> Result<Self> {
        Ok(match virtuals {
            Virtuals::Stored => Self::Stored {
                sys,
                n: combined.n.as_ref().ok_or_else(|| QError::Internal {
                    location: "corr/cc/ccsd".into(),
                    message: "the stored (ia|bc) block was asked for without its combination"
                        .into(),
                })?,
            },
            Virtuals::Factored(factors) => Self::Factored {
                factors,
                dressed: factors.dress(ctx, t1)?,
            },
        })
    }

    /// `Σ_kd [2(kd|ac) − (kc|ad)] t_k^d`, `[a, c]`.
    fn particle_singles(&self, ctx: &Ctx, t1: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { n, .. } => contract(ctx, n, "kdac", t1, "kd", "ac"),
            Self::Factored { factors, dressed } => factors.particle_singles(ctx, dressed),
        }
    }

    /// `Σ_kcd [2(kd|ac) − (kc|ad)] τ_ik^cd`, `[i, a]`.
    fn singles_doubles(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { n, .. } => contract(ctx, n, "kdac", tau, "ikcd", "ia"),
            Self::Factored { factors, .. } => factors.singles_doubles(ctx, tau),
        }
    }

    /// `Σ_c (ia|cb) t_j^c`, `[i, j, a, b]`.
    fn doubles_singles(&self, ctx: &Ctx, t1: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { sys, .. } => contract(ctx, &sys.ovvv, "iacb", t1, "jc", "ijab"),
            Self::Factored { factors, dressed } => factors.doubles_singles(ctx, dressed),
        }
    }

    /// `Σ_d t_i^d (kc|ad)`, `[i, a, k, c]`.
    fn direct_singles(&self, ctx: &Ctx, t1: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { sys, .. } => contract(ctx, t1, "id", &sys.ovvv, "kcad", "iakc"),
            Self::Factored { factors, dressed } => factors.direct_singles(ctx, dressed),
        }
    }

    /// `Σ_d t_i^d (kd|ac)`, `[i, a, k, c]`.
    fn exchange_singles(&self, ctx: &Ctx, t1: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { sys, .. } => contract(ctx, t1, "id", &sys.ovvv, "kdac", "iakc"),
            Self::Factored { factors, dressed } => factors.exchange_singles(ctx, dressed),
        }
    }

    /// `Σ_cd (kc|bd) τ_ij^cd`, `[k, b, i, j]`.
    fn tau_contracted(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        match self {
            Self::Stored { sys, .. } => contract(ctx, &sys.ovvv, "kcbd", tau, "ijcd", "kbij"),
            Self::Factored { factors, .. } => factors.tau_contracted(ctx, tau),
        }
    }
}

/// `scale · t_ij^ab + t_i^a t_j^b`, layout `[i, j, a, b]`.
fn dressed_doubles(shape: &Shape, t1: &Tensor, t2: &Tensor, scale: f64) -> Tensor {
    let (o, v) = (shape.o, shape.v);
    let mut out = t2.clone();
    let singles = t1.data();
    for (ij, block) in out.data_mut().chunks_mut(v * v).enumerate() {
        let (i, j) = (ij / o, ij % o);
        for (ab, x) in block.iter_mut().enumerate() {
            let (a, b) = (ab / v, ab % v);
            *x = scale * *x + singles[i * v + a] * singles[j * v + b];
        }
    }
    out
}

/// Right-hand sides of the singles and doubles equations at `(t1, t2)`.
///
/// What is returned is each equation with the diagonal Fock contribution
/// moved to the other side: the amplitudes solve
/// `R_i^a = (f_ii − f_aa) t_i^a` and
/// `R_ij^ab = (f_ii + f_jj − f_aa − f_bb) t_ij^ab`.
///
/// Label convention throughout: `i j k l` are correlated occupied orbitals,
/// `a b c d` virtuals, and a contraction sums the labels its operands share.
///
/// With [`Virtuals::Factored`] the bare particle ladder and the six terms
/// that read `(ia|bc)` are evaluated from three-index factors, and neither
/// the `v⁴` block nor the `o·v³` block of the system is read; with
/// [`Virtuals::Stored`] both blocks are contracted in place. Every other
/// term is the same code either way.
///
/// The right-hand side is evaluated for whatever amplitudes it is given,
/// every term of it: the tests of the local method's pair-by-pair residual
/// (`cc/pno/domain/residual.rs`) call this with amplitudes expanded from
/// pair-specific subspaces and project the result back.
pub(super) fn amplitude_equations(
    ctx: &Ctx,
    sys: &System,
    combined: &Combined,
    virtuals: Virtuals<'_>,
    t1: &Tensor,
    t2: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let c = |a: &Tensor, la: &str, b: &Tensor, lb: &str, out: &str| -> Result<Tensor> {
        contract(ctx, a, la, b, lb, out)
    };
    let ladder = sys.ladder()?;
    let three = ThreeVirtual::new(ctx, sys, combined, virtuals, t1)?;
    let (o, v) = (sys.shape.o, sys.shape.v);

    // τ = t₂ + t₁t₁, its half-weighted sibling ½t₂ + t₁t₁, and the
    // spin-summed combination u_ij^ab = 2 t_ij^ab − t_ij^ba.
    let tau = dressed_doubles(&sys.shape, t1, t2, 1.0);
    let tau_half = dressed_doubles(&sys.shape, t1, t2, 0.5);
    let mut u = t2.clone();
    for x in u.data_mut() {
        *x *= 2.0;
    }
    u.add(-1.0, &t2.permuted("ijba", "ijab")?)?;

    // One-particle intermediates.
    let mut hole = sys.f_oo.clone();
    hole.add(1.0, &c(&combined.l, "kcld", &tau, "ilcd", "ki")?)?;
    let mut particle = sys.f_vv.clone();
    particle.add(-1.0, &c(&combined.l, "kcld", &tau, "klad", "ac")?)?;
    let mut mixed = sys.f_ov.clone();
    mixed.add(1.0, &c(&combined.l, "kcld", t1, "ld", "kc")?)?;
    let mut loo = hole.clone();
    loo.add(1.0, &c(&sys.f_ov, "kc", t1, "ic", "ki")?)?;
    loo.add(1.0, &c(&combined.m, "lcki", t1, "lc", "ki")?)?;
    let mut lvv = particle.clone();
    lvv.add(-1.0, &c(&sys.f_ov, "kc", t1, "ka", "ac")?)?;
    lvv.add(1.0, &three.particle_singles(ctx, t1)?)?;
    // The diagonal Fock energies go to the left-hand side.
    for (i, e) in sys.eo.iter().enumerate() {
        hole.data_mut()[i * o + i] -= e;
        loo.data_mut()[i * o + i] -= e;
    }
    for (a, e) in sys.ev.iter().enumerate() {
        particle.data_mut()[a * v + a] -= e;
        lvv.data_mut()[a * v + a] -= e;
    }

    // Singles.
    let mut r1 = sys.f_ov.clone();
    r1.add(1.0, &c(&particle, "ac", t1, "ic", "ia")?)?;
    r1.add(-1.0, &c(&hole, "ki", t1, "ka", "ia")?)?;
    r1.add(1.0, &c(&mixed, "kc", &u, "kica", "ia")?)?;
    let mut mixed_less_twice_bare = mixed.clone();
    mixed_less_twice_bare.add(-2.0, &sys.f_ov)?;
    let through_occupied = c(&mixed_less_twice_bare, "kc", t1, "ic", "ki")?;
    r1.add(1.0, &c(&through_occupied, "ki", t1, "ka", "ia")?)?;
    r1.add(2.0, &c(&sys.ovov, "kcia", t1, "kc", "ia")?)?;
    r1.add(-1.0, &c(&ladder.oovv, "kiac", t1, "kc", "ia")?)?;
    r1.add(1.0, &three.singles_doubles(ctx, &tau)?)?;
    r1.add(-1.0, &c(&combined.m, "lcki", &tau, "klac", "ia")?)?;

    // Doubles. `half` collects the terms that enter as X_ij^ab + X_ji^ba.
    let mut half = three.doubles_singles(ctx, t1)?;
    let oovv_t1 = c(&ladder.oovv, "kibc", t1, "jc", "kibj")?;
    half.add(-1.0, &c(&oovv_t1, "kibj", t1, "ka", "ijab")?)?;
    half.add(-1.0, &c(&sys.ovoo, "iajk", t1, "kb", "ijab")?)?;
    let ovov_t1 = c(&sys.ovov, "kcia", t1, "jc", "kiaj")?;
    half.add(-1.0, &c(&ovov_t1, "kiaj", t1, "kb", "ijab")?)?;
    half.add(1.0, &c(&lvv, "ac", t2, "ijcb", "ijab")?)?;
    half.add(-1.0, &c(&loo, "ki", t2, "kjab", "ijab")?)?;

    // Particle–hole intermediates, both in the layout [i, a, k, c]:
    // `direct` is W(ak|ic)-type and `exchange` is W(ak|ci)-type.
    let mut direct = sys.ovov.permuted("kcia", "iakc")?;
    direct.add(1.0, &three.direct_singles(ctx, t1)?)?;
    direct.add(-1.0, &c(&sys.ovoo, "kcli", t1, "la", "iakc")?)?;
    direct.add(0.5, &c(t2, "ilad", &combined.l, "ldkc", "iakc")?)?;
    direct.add(-1.0, &c(&tau_half, "ilda", &sys.ovov, "ldkc", "iakc")?)?;
    let mut exchange = ladder.oovv.permuted("kiac", "iakc")?;
    exchange.add(1.0, &three.exchange_singles(ctx, t1)?)?;
    exchange.add(-1.0, &c(&sys.ovoo, "lcki", t1, "la", "iakc")?)?;
    exchange.add(-1.0, &c(&tau_half, "ilda", &sys.ovov, "lckd", "iakc")?)?;
    half.add(1.0, &c(&direct, "iakc", &u, "kjcb", "ijab")?)?;
    half.add(-1.0, &c(&exchange, "iakc", t2, "kjcb", "ijab")?)?;
    half.add(-1.0, &c(&exchange, "ibkc", t2, "kjac", "ijab")?)?;

    // Hole ladder.
    let mut woooo = ladder.oooo.permuted("kilj", "klij")?;
    woooo.add(1.0, &c(&sys.ovoo, "lcki", t1, "jc", "klij")?)?;
    woooo.add(1.0, &c(&sys.ovoo, "kclj", t1, "ic", "klij")?)?;
    woooo.add(1.0, &c(&sys.ovov, "kcld", &tau, "ijcd", "klij")?)?;
    let mut r2 = sys.ovov.permuted("iajb", "ijab")?;
    r2.add(1.0, &c(&woooo, "klij", &tau, "klab", "ijab")?)?;

    // Particle ladder: the bare `v⁴` block contracted in place, and its two
    // singles-dressed parts as `o³v³` work through one `o³v` intermediate.
    let bare = match virtuals {
        Virtuals::Stored => c(&ladder.vvvv, "abcd", &tau, "ijcd", "ijab")?,
        Virtuals::Factored(factors) => factors.particle_ladder(ctx, &tau)?,
    };
    r2.add(1.0, &bare)?;
    let ovvv_tau = three.tau_contracted(ctx, &tau)?;
    half.add(-1.0, &c(t1, "ka", &ovvv_tau, "kbij", "ijab")?)?;

    r2.add(1.0, &half)?;
    r2.add(1.0, &half.permuted("jiba", "ijab")?)?;
    Ok((r1, r2))
}

/// Pulay's extrapolation over an amplitude vector, with the update step as
/// the error vector: the joint singles and doubles here, the joint vector of
/// every pair's unknowns in the local solvers.
pub(super) struct Diis {
    capacity: usize,
    vectors: VecDeque<Vec<f64>>,
    errors: VecDeque<Vec<f64>>,
}

impl Diis {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            vectors: VecDeque::new(),
            errors: VecDeque::new(),
        }
    }

    /// Record an updated amplitude vector and the step that produced it, and
    /// return the vector to continue from.
    ///
    /// The combination minimises the norm of the combined step subject to
    /// the coefficients summing to one. When the small linear system is
    /// singular the oldest vector is dropped and the fit repeated; with one
    /// vector left the update is returned as it came.
    pub(super) fn extrapolate(&mut self, vector: Vec<f64>, error: Vec<f64>) -> Vec<f64> {
        if self.capacity < 2 {
            return vector;
        }
        if self.vectors.len() == self.capacity {
            self.vectors.pop_front();
            self.errors.pop_front();
        }
        self.vectors.push_back(vector);
        self.errors.push_back(error);
        loop {
            let m = self.vectors.len();
            if m >= 2
                && let Some(weights) = self.weights()
            {
                let mut out = vec![0.0; self.vectors[0].len()];
                for (weight, vector) in weights.iter().zip(&self.vectors) {
                    for (acc, x) in out.iter_mut().zip(vector) {
                        *acc += weight * x;
                    }
                }
                return out;
            }
            if m <= 1 {
                return self.vectors[m - 1].clone();
            }
            self.vectors.pop_front();
            self.errors.pop_front();
        }
    }

    /// The DIIS coefficients, or `None` if the error vectors are linearly
    /// dependent to working precision.
    fn weights(&self) -> Option<Vec<f64>> {
        let m = self.errors.len();
        let dim = m + 1;
        let mut matrix = vec![0.0; dim * dim];
        let mut scale = 0.0_f64;
        for p in 0..m {
            for q in 0..=p {
                let mut dot = 0.0;
                for (x, y) in self.errors[p].iter().zip(&self.errors[q]) {
                    dot += x * y;
                }
                matrix[p * dim + q] = dot;
                matrix[q * dim + p] = dot;
            }
            scale = scale.max(matrix[p * dim + p]);
        }
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        for p in 0..m {
            for q in 0..m {
                matrix[p * dim + q] /= scale;
            }
            matrix[p * dim + m] = -1.0;
            matrix[m * dim + p] = -1.0;
        }
        let mut rhs = vec![0.0; dim];
        rhs[m] = -1.0;
        let solution = gauss(&mut matrix, &mut rhs, dim)?;
        solution[..m]
            .iter()
            .all(|w| w.is_finite())
            .then(|| solution[..m].to_vec())
    }
}

/// Gaussian elimination with partial pivoting on a small dense system.
/// `None` when a pivot is negligible against the matrix's largest element.
fn gauss(matrix: &mut [f64], rhs: &mut [f64], n: usize) -> Option<Vec<f64>> {
    let largest = matrix.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if matrix[row * n + col].abs() > matrix[pivot * n + col].abs() {
                pivot = row;
            }
        }
        let size = matrix[pivot * n + col].abs();
        if size.is_nan() || size <= 1e-14 * largest {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                matrix.swap(col * n + k, pivot * n + k);
            }
            rhs.swap(col, pivot);
        }
        for row in col + 1..n {
            let factor = matrix[row * n + col] / matrix[col * n + col];
            for k in col..n {
                matrix[row * n + k] -= factor * matrix[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = rhs[row];
        for k in row + 1..n {
            acc -= matrix[row * n + k] * solution[k];
        }
        solution[row] = acc / matrix[row * n + row];
    }
    Some(solution)
}

/// The `count` entries of largest magnitude, largest first; among equal
/// magnitudes the earlier index wins, so the list does not depend on how the
/// scan was scheduled.
pub(super) fn largest(
    values: impl Iterator<Item = (usize, f64)>,
    count: usize,
) -> Vec<(usize, f64)> {
    let mut kept: Vec<(usize, f64)> = Vec::with_capacity(count + 1);
    for (index, value) in values {
        let position = kept.partition_point(|(_, held)| held.abs() >= value.abs());
        if position < count {
            kept.insert(position, (index, value));
            kept.truncate(count);
        }
    }
    kept
}

/// Solve the amplitude equations for a prepared system.
///
/// `virtuals` says where the blocks with three and four virtual indices come
/// from: the system's own, or three-index factors when the system was
/// prepared without them.
pub(super) fn iterate(
    ctx: &Ctx,
    sys: &System,
    settings: CcsdSettings,
    virtuals: Virtuals<'_>,
) -> Result<CcsdResult> {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let combined = Combined::new(sys, virtuals)?;
    let singles_gap = |i: usize, a: usize| sys.eo[i] - sys.ev[a];

    // First-order amplitudes.
    let mut t1 = sys.f_ov.clone();
    for (ia, x) in t1.data_mut().iter_mut().enumerate() {
        *x /= singles_gap(ia / v, ia % v);
    }
    let mut t2 = sys.ovov.permuted("iajb", "ijab")?;
    for (ij, block) in t2.data_mut().chunks_mut(v * v).enumerate() {
        for (ab, x) in block.iter_mut().enumerate() {
            *x /= singles_gap(ij / o, ab / v) + singles_gap(ij % o, ab % v);
        }
    }

    let mut diis = Diis::new(settings.diis_space);
    let mut history: Vec<Iteration> = Vec::new();
    let mut previous = 0.0;
    for iteration in 0..=settings.max_iterations {
        ctx.check_cancelled()?;
        let correlation = system::correlation_energy(sys, t1.data(), t2.data());
        let (r1, r2) = amplitude_equations(ctx, sys, &combined, virtuals, &t1, &t2)?;

        // The step each equation implies, and with it the residual proper:
        // residual = right-hand side − denominator · amplitude.
        let mut step = Vec::with_capacity(o * v + o * o * v * v);
        let mut residual_squared = 0.0;
        for (ia, (rhs, t)) in r1.data().iter().zip(t1.data()).enumerate() {
            let gap = singles_gap(ia / v, ia % v);
            let residual = rhs - gap * t;
            residual_squared += residual * residual;
            step.push(residual / gap);
        }
        for (ij, (rhs, t)) in r2
            .data()
            .chunks(v * v)
            .zip(t2.data().chunks(v * v))
            .enumerate()
        {
            for (ab, (rhs, t)) in rhs.iter().zip(t).enumerate() {
                let gap = singles_gap(ij / o, ab / v) + singles_gap(ij % o, ab % v);
                let residual = rhs - gap * t;
                residual_squared += residual * residual;
                step.push(residual / gap);
            }
        }
        let residual_norm = residual_squared.sqrt();
        let energy_change = correlation - previous;
        if !(correlation.is_finite() && residual_norm.is_finite()) {
            return Err(QError::Numeric {
                operation: "ccsd".into(),
                message: format!(
                    "the amplitude equations diverged at iteration {iteration}: the \
                     correlation energy or the residual is not finite"
                ),
            });
        }
        history.push(Iteration {
            iteration,
            correlation,
            energy_change,
            residual_norm,
        });
        ctx.progress(Some(u64::from(iteration)), Some(correlation), None);

        if energy_change.abs() <= settings.energy_tolerance
            && residual_norm <= settings.residual_tolerance
        {
            return Ok(finish(sys, &t1, &t2, history));
        }
        if iteration == settings.max_iterations {
            break;
        }
        previous = correlation;

        let mut vector = Vec::with_capacity(step.len());
        vector.extend(
            t1.data()
                .iter()
                .chain(t2.data())
                .zip(&step)
                .map(|(t, s)| t + s),
        );
        let next = diis.extrapolate(vector, step);
        t1.data_mut().copy_from_slice(&next[..o * v]);
        t2.data_mut().copy_from_slice(&next[o * v..]);
    }
    Err(not_converged(ctx, settings, &history))
}

/// The error for amplitudes that did not converge, carrying the history.
///
/// `QError::Numeric` rather than `QError::ScfNoConvergence`: that variant's
/// message and the remediations attached to it are about the SCF (level
/// shifts, second-order steps) and would send a reader to the wrong
/// calculation. The whole history is in the message.
fn not_converged(ctx: &Ctx, settings: CcsdSettings, history: &[Iteration]) -> QError {
    let mut message = format!(
        "the CCSD amplitude equations did not converge in {} iterations at {} (energy \
         tolerance {:e} Eh, residual tolerance {:e} Eh); iteration, correlation energy, \
         energy change, residual norm:",
        settings.max_iterations,
        ctx.scope(),
        settings.energy_tolerance,
        settings.residual_tolerance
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
        operation: "ccsd".into(),
        message,
    }
}

/// Assemble the result from converged amplitudes.
fn finish(sys: &System, t1: &Tensor, t2: &Tensor, history: Vec<Iteration>) -> CcsdResult {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let (frozen, occupied) = (sys.shape.frozen, sys.shape.occupied);
    let last = history[history.len() - 1];
    let canonical = sys.is_canonical(CANONICAL_TOLERANCE);

    let mut norm_squared = 0.0;
    for t in t1.data() {
        norm_squared += t * t;
    }
    let t1_diagnostic = (norm_squared / (2.0 * o as f64)).sqrt();

    let largest_singles = largest(t1.data().iter().copied().enumerate(), LARGEST_AMPLITUDES)
        .into_iter()
        .map(|(ia, amplitude)| Single {
            occupied: frozen + ia / v,
            virtual_orbital: occupied + ia % v,
            amplitude,
        })
        .collect();
    // t_ij^ab = t_ji^ba: keep the member of each pair with (i, a) ≤ (j, b).
    let unique = t2.data().iter().copied().enumerate().filter(|(index, _)| {
        let (ij, ab) = (index / (v * v), index % (v * v));
        (ij / o) * v + ab / v <= (ij % o) * v + ab % v
    });
    let largest_doubles = largest(unique, LARGEST_AMPLITUDES)
        .into_iter()
        .map(|(index, amplitude)| {
            let (ij, ab) = (index / (v * v), index % (v * v));
            Double {
                occupied: [frozen + ij / o, frozen + ij % o],
                virtual_orbitals: [occupied + ab / v, occupied + ab % v],
                amplitude,
            }
        })
        .collect();

    let mut budget = Budget::new();
    // Two correlated electrons: singles and doubles are every excitation
    // there is, and CCSD is the exact solution in the basis.
    let method_error = if o == 1 {
        0.0
    } else {
        METHOD_ERROR_FRACTION * last.correlation.abs()
    };
    budget.push(ErrorTerm {
        kind: TermKind::Method,
        minus: method_error,
        plus: method_error,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(if o == 1 {
            "CCSD is exact for two correlated electrons".into()
        } else {
            format!(
                "CCSD omits connected triples and higher; {METHOD_ERROR_FRACTION} of the \
                 correlation energy, uncalibrated"
            )
        }),
    });
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: last.energy_change.abs().max(last.residual_norm),
        plus: last.energy_change.abs().max(last.residual_norm),
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some("CCSD amplitude convergence residue".into()),
    });

    CcsdResult {
        correlation: last.correlation,
        reference_energy: sys.reference_energy,
        mp2_correlation: canonical.then_some(history[0].correlation),
        t1_diagnostic,
        largest_singles,
        largest_doubles,
        t1: t1.data().to_vec(),
        t2: t2.data().to_vec(),
        active_occupied: o,
        virtuals: v,
        frozen_core: frozen,
        iterations: last.iteration,
        residual_norm: last.residual_norm,
        history,
        brillouin_violation: sys.brillouin,
        off_diagonal_fock: sys.off_diagonal,
        canonical,
        budget,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_solves_a_system_that_needs_pivoting() {
        // 0x + 2y = 4, 3x + y = 5  →  x = 1, y = 2
        let mut matrix = vec![0.0, 2.0, 3.0, 1.0];
        let mut rhs = vec![4.0, 5.0];
        let x = gauss(&mut matrix, &mut rhs, 2).expect("regular");
        assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 2.0).abs() < 1e-15);
        let mut singular = vec![1.0, 2.0, 2.0, 4.0];
        assert!(gauss(&mut singular, &mut [1.0, 2.0], 2).is_none());
    }

    /// DIIS on a linear fixed-point problem `x = A x + b` reaches the fixed
    /// point exactly once its subspace spans the problem, which plain
    /// iteration only approaches.
    #[test]
    fn diis_solves_a_linear_fixed_point_in_as_many_steps_as_unknowns() {
        let a = [[0.5, 0.2], [0.1, 0.4]];
        let b = [1.0, -2.0];
        // (1 − A) x = b, solved by hand: det = 0.5·0.6 − 0.2·0.1 = 0.28.
        let exact = [
            (0.6 * b[0] + 0.2 * b[1]) / 0.28,
            (0.1 * b[0] + 0.5 * b[1]) / 0.28,
        ];
        let mut diis = Diis::new(4);
        let mut x = vec![0.0, 0.0];
        for _ in 0..3 {
            let updated: Vec<f64> = (0..2)
                .map(|p| a[p][0] * x[0] + a[p][1] * x[1] + b[p])
                .collect();
            let step: Vec<f64> = updated.iter().zip(&x).map(|(u, x)| u - x).collect();
            x = diis.extrapolate(updated, step);
        }
        assert!((x[0] - exact[0]).abs() < 1e-12 && (x[1] - exact[1]).abs() < 1e-12);
    }

    #[test]
    fn diis_with_no_subspace_returns_the_update_unchanged() {
        for capacity in [0, 1] {
            let mut diis = Diis::new(capacity);
            assert_eq!(diis.extrapolate(vec![1.0, 2.0], vec![0.5, 0.5]), [1.0, 2.0]);
        }
        // A zero step makes the fit singular; the update still comes back.
        let mut diis = Diis::new(4);
        assert_eq!(diis.extrapolate(vec![1.0], vec![0.0]), [1.0]);
        assert_eq!(diis.extrapolate(vec![1.0], vec![0.0]), [1.0]);
    }

    #[test]
    fn the_largest_entries_come_out_in_order_with_ties_by_index() {
        let values = [0.1, -0.5, 0.5, 0.3, -0.05];
        let kept = largest(values.iter().copied().enumerate(), 3);
        assert_eq!(kept, vec![(1, -0.5), (2, 0.5), (3, 0.3)]);
        assert!(largest(values.iter().copied().enumerate(), 0).is_empty());
    }

    #[test]
    fn settings_out_of_range_are_refused_by_field() {
        let field = |settings: CcsdSettings| match check_settings(settings) {
            Err(QError::InvalidInput { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let base = CcsdSettings::default();
        assert!(check_settings(base).is_ok());
        assert_eq!(
            field(CcsdSettings {
                energy_tolerance: 0.0,
                ..base
            }),
            "corr.ccsd.energy_tolerance"
        );
        assert_eq!(
            field(CcsdSettings {
                residual_tolerance: f64::NAN,
                ..base
            }),
            "corr.ccsd.residual_tolerance"
        );
        assert_eq!(
            field(CcsdSettings {
                max_iterations: 0,
                ..base
            }),
            "corr.ccsd.max_iterations"
        );
        assert_eq!(
            field(CcsdSettings {
                diis_space: MAX_DIIS_SPACE + 1,
                ..base
            }),
            "corr.ccsd.diis_space"
        );
    }

    #[test]
    fn the_workspace_is_a_whole_number_of_mebibytes_and_grows_with_the_problem() {
        let small = workspace_bytes(1, 1, 8).expect("small");
        assert_eq!(small, 1 << 20);
        let water = workspace_bytes(5, 19, 8).expect("water");
        // The v⁴ block alone is 19⁴ doubles.
        assert!(water >= 8 * 19_u64.pow(4));
        assert_eq!(water % (1 << 20), 0);
        assert!(workspace_bytes(10, 100, 8).expect("larger") > water);
        assert_eq!(
            workspace_bytes(usize::MAX, usize::MAX, 8)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }
}
