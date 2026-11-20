//! Coupled-cluster singles and doubles on an unrestricted reference (UCCSD).
//!
//! The wavefunction is `exp(T₁ + T₂)|Φ⟩` for a determinant `Φ` with separate
//! α and β orbitals, and the amplitudes solve the projected equations
//! `⟨Φ_i^a| H̄ |Φ⟩ = 0`, `⟨Φ_ij^ab| H̄ |Φ⟩ = 0` over spin orbitals. Nothing is
//! spin-adapted: the unknowns are the two singles blocks `t_i^a` (α and β)
//! and the three doubles blocks `t_ij^ab` (αα, ββ and αβ).
//!
//! # The equations as implemented
//!
//! The spin-orbital equations in the factorisation of Stanton, Gauss, Watts
//! and Bartlett, with `⟨pq‖rs⟩` antisymmetrised integrals and every index a
//! spin orbital (`i j m n` occupied, `a b e f` virtual, repeated indices
//! summed). With `τ = t₂ + t₁∧t₁` and `τ̃ = t₂ + ½ t₁∧t₁`, where
//! `(t₁∧t₁)_ij^ab = t_i^a t_j^b − t_i^b t_j^a`:
//!
//! ```text
//! F_ae   = f_ae − ½ f_me t_m^a + t_m^f ⟨ma‖fe⟩ − ½ τ̃_mn^af ⟨mn‖ef⟩
//! F_mi   = f_mi + ½ t_i^e f_me + t_n^e ⟨mn‖ie⟩ + ½ τ̃_in^ef ⟨mn‖ef⟩
//! F_me   = f_me + t_n^f ⟨mn‖ef⟩
//! W_mnij = ⟨mn‖ij⟩ + P(ij) t_j^e ⟨mn‖ie⟩ + ½ τ_ij^ef ⟨mn‖ef⟩
//! W_mbej = ⟨mb‖ej⟩ + t_j^f ⟨mb‖ef⟩ − t_n^b ⟨mn‖ej⟩ − (½ t_jn^fb + t_j^f t_n^b) ⟨mn‖ef⟩
//!
//! 0 = f_ia + t_i^e F_ae − t_m^a F_mi + t_im^ae F_me − t_n^f ⟨na‖if⟩
//!     − ½ t_im^ef ⟨ma‖ef⟩ − ½ t_mn^ae ⟨nm‖ei⟩
//!
//! 0 = ⟨ij‖ab⟩ + P(ab) t_ij^ae (F_be − ½ t_m^b F_me) − P(ij) t_im^ab (F_mj + ½ t_j^e F_me)
//!     + ½ τ_mn^ab W_mnij + ½ τ_ij^ef ⟨ab‖ef⟩ + ½ P(ab) t_m^b ⟨ma‖ef⟩ τ_ij^ef
//!     + P(ij) P(ab) (t_im^ae W_mbej − t_i^e t_m^a ⟨mb‖ej⟩)
//!     + P(ij) t_i^e ⟨ab‖ej⟩ − P(ab) t_m^a ⟨mb‖ij⟩
//!
//! E_corr = f_ia t_i^a + ¼ ⟨ij‖ab⟩ τ_ij^ab
//! ```
//!
//! This differs from the published arrangement in one respect: the particle
//! intermediate `W_abef` is never formed. Its bare part is contracted in
//! place, its singles part goes through the `o³v` intermediate
//! `⟨ma‖ef⟩ τ_ij^ef`, and its `τ τ` part is carried by `W_mnij`, whose last
//! coefficient is `½` here where the published one is `¼`.
//!
//! The Fock matrices are kept whole: `f_ae` and `f_mi` above are the full
//! blocks, and only their diagonals move to the other side of the equations,
//! where they become the denominators of the update. The occupied–virtual
//! block `f_me` appears in six places and is not assumed to vanish. The
//! equations are therefore those of CCSD for *any* determinant — UHF, ROHF
//! orbitals with unequal occupations, or neither.
//!
//! The transcription is not trusted on its lineage. What establishes it is
//! tested: on a closed shell it reproduces the spin-adapted closed-shell
//! code, canonical or not; for two electrons of either spin sector it is
//! full configuration interaction from any determinant; and swapping the
//! roles of α and β changes nothing.
//!
//! # How the spin cases are evaluated
//!
//! Each contraction above is one call on spin-blocked tensors
//! (`super::blocks`), which pairs the spin blocks that can meet. No spin case
//! is written out by hand, with one exception: the particle ladder
//! `½ τ_ij^ef ⟨ab‖ef⟩` is evaluated from the three canonical `v⁴` blocks and
//! completed by antisymmetry, so that the six-block form of the largest array
//! is never stored.
//!
//! # Convergence, frozen core
//!
//! As the closed-shell method: first-order starting amplitudes, a
//! quasi-Newton update with the Fock diagonals as denominators, DIIS over
//! the joint vector of all five amplitude blocks with the update as the
//! error vector, and two conditions that must hold together — the energy has
//! stopped moving and the residual of the equations is small. The settings
//! and their defaults are the closed-shell ones ([`CcsdSettings`]). The
//! frozen core is one count applied to both spins.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::Reference;
use super::blocks::{AA, AAAA, ABAB, ALPHA, BB, BBBB, BETA, Blocked, Spaces, completed, contract};
use super::factorized::virtuals::FactoredVirtuals;
use super::system::{self, Amplitudes, System};
use crate::cc::CANONICAL_TOLERANCE;
use crate::cc::ccsd::{
    CcsdSettings, Diis, Double, Iteration, LARGEST_AMPLITUDES, METHOD_ERROR_FRACTION, Single,
    T1_DIAGNOSTIC_THRESHOLD, check_settings, largest,
};
use crate::cc::system::mebibytes;
use crate::cc::tensor::{self, Tensor};

/// What a UCCSD calculation produced.
///
/// Orbitals are named by their column in that spin's coefficient matrix.
/// Per-spin pairs are `[α, β]`.
#[derive(Debug, Clone)]
pub struct UccsdResult {
    /// UCCSD correlation energy: what to add to the reference determinant's
    /// energy.
    pub correlation: f64,
    /// Electronic energy of the reference determinant in the supplied
    /// Hamiltonian, without nuclear repulsion; computed here, so comparing
    /// it with the SCF's electronic energy verifies that the two used one
    /// Hamiltonian.
    pub reference_energy: f64,
    /// MP2 correlation energy (UMP2), from the first-order amplitudes the
    /// iteration starts at. `None` unless the reference is canonical UHF
    /// ([`Self::canonical`]).
    pub mp2_correlation: Option<f64>,
    /// `⟨Φ|S²|Φ⟩` of the reference determinant.
    pub s_squared_reference: f64,
    /// `S(S + 1)` with `S = |N_α − N_β| / 2`: the value a spin-pure state of
    /// the reference's `S_z` and lowest multiplicity has.
    pub s_squared_exact: f64,
    /// The projected spin of the coupled-cluster wavefunction,
    /// `⟨Φ|S² e^T|Φ⟩`, which with intermediate normalisation `⟨Φ|e^T|Φ⟩ = 1`
    /// is `⟨Φ|S²|Ψ⟩ / ⟨Φ|Ψ⟩`.
    ///
    /// Exactly `S(S + 1)` when `Ψ` is a spin eigenfunction — in particular
    /// whenever CCSD is exact, as for two electrons — whatever the
    /// contamination of `Φ`. It is *not* the expectation value
    /// `⟨Ψ|S²|Ψ⟩ / ⟨Ψ|Ψ⟩`, nor the response value from the coupled-cluster
    /// density, neither of which is computed here: it measures the spin of
    /// `Ψ` as seen from the reference, is linear in the contamination where
    /// those are quadratic, and can fall below `S(S + 1)`. UCCSD is not a
    /// spin eigenfunction in general.
    pub s_squared_projected: f64,
    /// The `T₁` diagnostic, `√[(‖t₁^α‖² + ‖t₁^β‖²) / (2N)]` with `N` the
    /// number of correlated electrons. For a closed shell this is the
    /// closed-shell `‖t₁‖ / √N` of Lee and Taylor, where `t₁` is the
    /// spin-adapted amplitude. Zero when nothing is correlated.
    pub t1_diagnostic: f64,
    /// The singles amplitudes of largest magnitude per spin, largest first.
    pub largest_singles: [Vec<Single>; 2],
    /// The same-spin doubles amplitudes of largest magnitude per spin,
    /// largest first, each listed once: `i < j`, `a < b`.
    pub largest_same_spin_doubles: [Vec<Double>; 2],
    /// The opposite-spin doubles amplitudes of largest magnitude, largest
    /// first: `occupied` and `virtual_orbitals` are `[α, β]`.
    pub largest_opposite_spin_doubles: Vec<Double>,
    /// Converged singles amplitudes per spin, `[i·v + a]` over that spin's
    /// correlated occupied and virtual orbitals.
    pub t1: [Vec<f64>; 2],
    /// Converged same-spin doubles amplitudes per spin, stored whole and
    /// antisymmetric in both pairs: `[((i·o + j)·v + a)·v + b]`.
    pub t2_same_spin: [Vec<f64>; 2],
    /// Converged opposite-spin doubles amplitudes `t_ij^ab` with `i`, `a` α
    /// and `j`, `b` β: `[((i·o_β + j)·v_α + a)·v_β + b]`.
    pub t2_opposite_spin: Vec<f64>,
    /// Correlated occupied orbitals per spin.
    pub active_occupied: [usize; 2],
    /// Virtual orbitals per spin.
    pub virtuals: [usize; 2],
    /// Occupied orbitals of each spin excluded from the correlation
    /// treatment.
    pub frozen_core: usize,
    /// Amplitude updates performed.
    pub iterations: u32,
    /// Residual norm of the amplitude equations at the returned amplitudes:
    /// Euclidean, over the five stored blocks.
    pub residual_norm: f64,
    /// Every evaluation of the amplitude equations, in order.
    pub history: Vec<Iteration>,
    /// Largest `|f_ia|` of either spin: how far the reference is from
    /// satisfying the Brillouin condition, in Hartree. Zero for UHF, not for
    /// ROHF orbitals.
    pub brillouin_violation: f64,
    /// Largest off-diagonal element of the occupied and virtual blocks of
    /// either Fock matrix, in Hartree: how far the orbitals are from
    /// canonical.
    pub off_diagonal_fock: f64,
    /// Whether both of those are within [`CANONICAL_TOLERANCE`]: whether the
    /// reference is canonical UHF.
    pub canonical: bool,
    /// Error budget contribution.
    pub budget: Budget,
}

impl UccsdResult {
    /// The `T₁` diagnostic when it is large enough to distrust a
    /// single-reference treatment: above [`T1_DIAGNOSTIC_THRESHOLD`], the
    /// closed-shell threshold, which the unrestricted definition reduces to.
    #[must_use]
    pub fn suspect_reference(&self) -> Option<f64> {
        (self.t1_diagnostic > T1_DIAGNOSTIC_THRESHOLD).then_some(self.t1_diagnostic)
    }

    /// `⟨S²⟩` of the reference less its spin-pure value: the spin
    /// contamination of the determinant the amplitudes were built on.
    #[must_use]
    pub fn spin_contamination(&self) -> f64 {
        self.s_squared_reference - self.s_squared_exact
    }

    /// The amplitudes as the energy functional reads them.
    pub(super) fn amplitudes(&self) -> Amplitudes<'_> {
        Amplitudes {
            t1: [&self.t1[ALPHA], &self.t1[BETA]],
            same: [&self.t2_same_spin[ALPHA], &self.t2_same_spin[BETA]],
            mixed: &self.t2_opposite_spin,
        }
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Elements of a four-index quantity with each index in the space `kinds`
/// names (`b'o'` or `b'v'`), over the spin patterns in `patterns`; and the
/// largest single block among them.
fn block_elements(
    occupied: [u128; 2],
    virtuals: [u128; 2],
    kinds: [u8; 4],
    patterns: &[[usize; 4]],
) -> Option<(u128, u128)> {
    let (mut total, mut largest_block) = (0_u128, 0_u128);
    for spins in patterns {
        let mut size = 1_u128;
        for (kind, spin) in kinds.iter().zip(spins) {
            size = size.checked_mul(if *kind == b'o' {
                occupied[*spin]
            } else {
                virtuals[*spin]
            })?;
        }
        total = total.checked_add(size)?;
        largest_block = largest_block.max(size);
    }
    Some((total, largest_block))
}

/// The six spin patterns that conserve `S_z`.
pub(super) const SIX: [[usize; 4]; 6] = [
    [ALPHA, ALPHA, ALPHA, ALPHA],
    [BETA, ALPHA, BETA, ALPHA],
    [ALPHA, BETA, BETA, ALPHA],
    [BETA, ALPHA, ALPHA, BETA],
    [ALPHA, BETA, ALPHA, BETA],
    [BETA, BETA, BETA, BETA],
];

/// The three canonical ones.
const THREE: [[usize; 4]; 3] = [
    [ALPHA, ALPHA, ALPHA, ALPHA],
    [ALPHA, BETA, ALPHA, BETA],
    [BETA, BETA, BETA, BETA],
];

/// Elements of the three `n⁴` molecular-orbital arrays the blocks are sorted
/// from, for `n` correlated orbitals of each spin.
pub(super) fn transformed_elements(occupied: [u128; 2], virtuals: [u128; 2]) -> Option<u128> {
    let n = occupied[ALPHA]
        .checked_add(virtuals[ALPHA])?
        .max(occupied[BETA].checked_add(virtuals[BETA])?);
    n.checked_mul(n)?
        .checked_mul(n)?
        .checked_mul(n)?
        .checked_mul(3)
}

/// Elements of the six spin blocks of a quantity with index spaces `kinds`.
pub(super) fn six_blocks(occupied: [u128; 2], virtuals: [u128; 2], kinds: [u8; 4]) -> Option<u128> {
    block_elements(occupied, virtuals, kinds, &SIX).map(|(total, _)| total)
}

/// Peak storage a UCCSD calculation is admitted for, in bytes.
///
/// For the correlated occupied and virtual counts per spin, in doubles: the
/// integral blocks — all six spin blocks of `⟨oo‖oo⟩`, `⟨oo‖ov⟩`, `⟨oo‖vv⟩`,
/// `⟨ov‖vo⟩` and `⟨ov‖vv⟩` and the three canonical blocks of `⟨vv‖vv⟩` —
/// plus the larger of the three `n⁴` molecular-orbital arrays they are sorted
/// from and the iteration's own workspace: sixteen six-block doubles-sized
/// arrays (amplitudes, their dressed forms, the residual, the ring
/// intermediate and contraction temporaries), four `⟨oo‖ov⟩`-sized and three
/// `⟨oo‖oo⟩`-sized ones, two copies of the largest `⟨ov‖vv⟩` block, and the
/// DIIS history, `2 (diis_space + 1)` vectors of the five stored amplitude
/// blocks. Rounded up to a mebibyte. The caller's atomic-orbital integrals
/// are additional, and the integral transformation admits its own
/// intermediates on top.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(
    active_occupied: [usize; 2],
    virtuals: [usize; 2],
    diis_space: usize,
) -> Result<u64> {
    let o = active_occupied.map(|n| n as u128);
    let v = virtuals.map(|n| n as u128);
    let d = diis_space as u128;
    let count = || -> Option<u128> {
        let six = |kinds: &[u8; 4]| block_elements(o, v, *kinds, &SIX);
        let (oooo, _) = six(b"oooo")?;
        let (ooov, _) = six(b"ooov")?;
        let (oovv, _) = six(b"oovv")?;
        let (ovvv, largest_ovvv) = six(b"ovvv")?;
        let (vvvv, _) = block_elements(o, v, *b"vvvv", &THREE)?;
        let blocks = oooo
            .checked_add(ooov)?
            .checked_add(oovv.checked_mul(2)?)?
            .checked_add(ovvv)?
            .checked_add(vvvv)?;
        let iteration = oovv
            .checked_mul(16)?
            .checked_add(ooov.checked_mul(4)?)?
            .checked_add(oooo.checked_mul(3)?)?
            .checked_add(largest_ovvv.checked_mul(2)?)?;
        let (stored, _) = block_elements(o, v, *b"oovv", &THREE)?;
        let singles = o[ALPHA]
            .checked_mul(v[ALPHA])?
            .checked_add(o[BETA].checked_mul(v[BETA])?)?;
        let diis = d
            .checked_add(1)?
            .checked_mul(2)?
            .checked_mul(stored.checked_add(singles)?)?;
        blocks.checked_add(transformed_elements(o, v)?.max(iteration.checked_add(diis)?))
    };
    count()
        .and_then(mebibytes)
        .ok_or_else(|| invalid("corr.uccsd", "workspace byte count overflow".into()))
}

/// UCCSD on the determinant `reference` describes.
///
/// The reference need not be a UHF solution: the equations keep both Fock
/// matrices whole, and the result reports how far from canonical UHF the
/// reference was. A closed shell passed with identical α and β orbitals
/// gives the closed-shell CCSD energy.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a reference above
/// [`super::MAX_ACTIVE_ORBITALS`]; [`QError::InvalidInput`] for α and β
/// orbital sets of different shape, inconsistent arrays, orbitals that are
/// not orthonormal, a frozen-core count above either spin's occupation, or
/// settings out of range; [`QError::MemoryExceeded`] when
/// [`workspace_bytes`] does not fit the budget; [`QError::Numeric`] for a
/// reference that is not an aufbau ground state, for amplitudes that
/// diverge, and for amplitudes that do not converge within `max_iterations`
/// — the message then carries the iteration history; and
/// [`QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: CcsdSettings) -> Result<UccsdResult> {
    let ctx = ctx.child("corr/uccsd");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    let shape = system::shape(reference, settings.frozen_core)?;
    let spaces = shape.spaces;
    let _workspace = Reservation::new(
        &ctx,
        workspace_bytes(spaces.o, spaces.v, settings.diis_space)?,
    )?;
    let sys = system::prepare(&ctx, reference, shape, true)?;
    if !shape.correlates() {
        return Ok(uncorrelated(&sys));
    }
    iterate(&ctx, &sys, settings, Virtuals::Stored)
}

/// Where the terms of the amplitude equations that read `⟨ma‖ef⟩` or
/// `⟨ab‖ef⟩` take those integrals from.
#[derive(Debug, Clone, Copy)]
pub(super) enum Virtuals<'a> {
    /// The blocks stored on the system.
    Stored,
    /// Three-index factors: neither block exists, and the six terms are
    /// evaluated from the factors (`super::factorized::virtuals`).
    Factored(&'a FactoredVirtuals),
}

/// The result for a reference with no excitation — every occupied orbital
/// frozen, or no virtual orbital of a spin that has electrons: exactly zero
/// correlation, nothing iterated.
pub(super) fn uncorrelated(sys: &System) -> UccsdResult {
    let spaces = sys.shape.spaces;
    let canonical = sys.is_canonical(CANONICAL_TOLERANCE);
    UccsdResult {
        correlation: 0.0,
        reference_energy: sys.reference_energy,
        mp2_correlation: canonical.then_some(0.0),
        s_squared_reference: sys.spin.reference,
        s_squared_exact: sys.spin.exact,
        s_squared_projected: sys.spin.reference,
        t1_diagnostic: 0.0,
        largest_singles: [Vec::new(), Vec::new()],
        largest_same_spin_doubles: [Vec::new(), Vec::new()],
        largest_opposite_spin_doubles: Vec::new(),
        // No spin has both a correlated occupied orbital and a virtual, so
        // every amplitude block is empty.
        t1: [Vec::new(), Vec::new()],
        t2_same_spin: [Vec::new(), Vec::new()],
        t2_opposite_spin: Vec::new(),
        active_occupied: spaces.o,
        virtuals: spaces.v,
        frozen_core: sys.shape.frozen,
        iterations: 0,
        residual_norm: 0.0,
        history: Vec::new(),
        brillouin_violation: sys.brillouin,
        off_diagonal_fock: sys.off_diagonal,
        canonical,
        budget: Budget::new(),
    }
}

/// The five amplitude blocks that are solved for.
#[derive(Debug, Clone)]
struct Stored {
    /// `t_i^a` per spin, `[i, a]`.
    t1: [Tensor; 2],
    /// `t_ij^ab` for αα and ββ, `[i, j, a, b]`.
    same: [Tensor; 2],
    /// `t_ij^ab` with `i, a` α and `j, b` β, `[i, j, a, b]`.
    mixed: Tensor,
}

impl Stored {
    fn zeros(spaces: &Spaces) -> Self {
        let singles = |spin: usize| Tensor::zeros(&[spaces.o[spin], spaces.v[spin]]);
        let doubles = |spin: usize| {
            Tensor::zeros(&[
                spaces.o[spin],
                spaces.o[spin],
                spaces.v[spin],
                spaces.v[spin],
            ])
        };
        Self {
            t1: [singles(ALPHA), singles(BETA)],
            same: [doubles(ALPHA), doubles(BETA)],
            mixed: Tensor::zeros(&[
                spaces.o[ALPHA],
                spaces.o[BETA],
                spaces.v[ALPHA],
                spaces.v[BETA],
            ]),
        }
    }

    /// The canonical blocks of spin-blocked singles and doubles; a block the
    /// operands do not hold is zero.
    fn from_blocked(spaces: &Spaces, singles: &Blocked, doubles: &Blocked) -> Self {
        let mut out = Self::zeros(spaces);
        for (target, key) in out.t1.iter_mut().zip([AA, BB]) {
            if let Some(block) = singles.get(key) {
                target.data_mut().copy_from_slice(block.data());
            }
        }
        for (target, key) in out.same.iter_mut().zip([AAAA, BBBB]) {
            if let Some(block) = doubles.get(key) {
                target.data_mut().copy_from_slice(block.data());
            }
        }
        if let Some(block) = doubles.get(ABAB) {
            out.mixed.data_mut().copy_from_slice(block.data());
        }
        out
    }

    /// The singles by spin block, and the doubles in all six.
    fn blocked(&self) -> Result<(Blocked, Blocked)> {
        let mut singles = Blocked::new();
        singles.insert(AA, self.t1[ALPHA].clone());
        singles.insert(BB, self.t1[BETA].clone());
        let doubles = completed(&self.same[ALPHA], &self.same[BETA], &self.mixed)?;
        Ok((singles, doubles))
    }

    /// The five blocks in the order the DIIS vector holds them.
    fn parts(&self) -> [&Tensor; 5] {
        [
            &self.t1[ALPHA],
            &self.t1[BETA],
            &self.same[ALPHA],
            &self.same[BETA],
            &self.mixed,
        ]
    }

    fn parts_mut(&mut self) -> [&mut Tensor; 5] {
        let [alpha, beta] = &mut self.t1;
        let [alpha_alpha, beta_beta] = &mut self.same;
        [alpha, beta, alpha_alpha, beta_beta, &mut self.mixed]
    }

    fn len(&self) -> usize {
        let mut total = 0;
        for part in self.parts() {
            total += part.data().len();
        }
        total
    }

    fn amplitudes(&self) -> Amplitudes<'_> {
        Amplitudes {
            t1: [self.t1[ALPHA].data(), self.t1[BETA].data()],
            same: [self.same[ALPHA].data(), self.same[BETA].data()],
            mixed: self.mixed.data(),
        }
    }
}

/// The Fock-diagonal denominators of the five stored blocks.
struct Gaps<'a> {
    sys: &'a System,
}

impl Gaps<'_> {
    /// `f_ii − f_aa` for one spin.
    fn single(&self, spin: usize, i: usize, a: usize) -> f64 {
        self.sys.eo[spin][i] - self.sys.ev[spin][a]
    }

    /// The denominator of element `index` of stored block `part`, in the
    /// order of [`Stored::parts`].
    fn of(&self, part: usize, index: usize) -> f64 {
        let spaces = self.sys.shape.spaces;
        let (bra, ket) = match part {
            0 | 2 => (ALPHA, ALPHA),
            1 | 3 => (BETA, BETA),
            _ => (ALPHA, BETA),
        };
        if part < 2 {
            let v = spaces.v[bra];
            return self.single(bra, index / v, index % v);
        }
        let (o_ket, v_bra, v_ket) = (spaces.o[ket], spaces.v[bra], spaces.v[ket]);
        let (ij, ab) = (index / (v_bra * v_ket), index % (v_bra * v_ket));
        self.single(bra, ij / o_ket, ab / v_ket) + self.single(ket, ij % o_ket, ab % v_ket)
    }
}

/// `½ Σ_ef τ_ij^ef ⟨ab‖ef⟩`, layout `[i, j, a, b]`, in all six spin blocks,
/// from the three canonical blocks of the integrals.
///
/// Same spin: the sum as written. Mixed, `[i_α, j_β, a_α, b_β]`: the two
/// orderings of `(e, f)` over an α and a β orbital are equal, so the sum
/// over `e_α f_β` alone, without the half. The other three mixed blocks
/// follow by antisymmetry.
fn particle_ladder(ctx: &Ctx, sys: &System, tau: &Blocked) -> Result<Blocked> {
    let vvvv = &sys.ladder()?.vvvv;
    let spaces = sys.shape.spaces;
    let block = |key, factor: f64, dims: [usize; 4]| -> Result<Tensor> {
        let (Some(integrals), Some(amplitudes)) = (vvvv.get(key), tau.get(key)) else {
            return Ok(Tensor::zeros(&dims));
        };
        let mut out = tensor::contract(ctx, integrals, "abef", amplitudes, "ijef", "ijab")?;
        if factor.to_bits() != 1.0_f64.to_bits() {
            for x in out.data_mut() {
                *x *= factor;
            }
        }
        Ok(out)
    };
    let same = |spin: usize| {
        [
            spaces.o[spin],
            spaces.o[spin],
            spaces.v[spin],
            spaces.v[spin],
        ]
    };
    completed(
        &block(AAAA, 0.5, same(ALPHA))?,
        &block(BBBB, 0.5, same(BETA))?,
        &block(
            ABAB,
            1.0,
            [
                spaces.o[ALPHA],
                spaces.o[BETA],
                spaces.v[ALPHA],
                spaces.v[BETA],
            ],
        )?,
    )
}

/// `block` with the Fock diagonals of each spin subtracted from its
/// diagonal: the part of a Fock block that stays on the right-hand side.
fn less_diagonal(block: &Blocked, diagonals: &[Vec<f64>; 2]) -> Blocked {
    let mut out = Blocked::new();
    for (key, tensor) in block.iter() {
        let diagonal = &diagonals[usize::from(key == BB)];
        let n = diagonal.len();
        let mut tensor = tensor.clone();
        for (p, e) in diagonal.iter().enumerate() {
            tensor.data_mut()[p * n + p] -= e;
        }
        out.insert(key, tensor);
    }
    out
}

/// Right-hand sides of the singles and doubles equations at `(t1, t2)`, over
/// spin orbitals in spin blocks.
///
/// What is returned is each equation with the diagonal Fock contribution
/// moved to the other side: the amplitudes solve
/// `R_i^a = (f_ii − f_aa) t_i^a` and
/// `R_ij^ab = (f_ii + f_jj − f_aa − f_bb) t_ij^ab`.
///
/// One labelled contraction per term of the equations in the module
/// documentation, in their order. `t2` holds all six spin blocks.
#[allow(
    clippy::too_many_lines,
    reason = "one statement per term of the two amplitude equations, in the order they are \
              documented; splitting them would separate terms that are checked against one list"
)]
fn amplitude_equations(
    ctx: &Ctx,
    sys: &System,
    t1: &Blocked,
    t2: &Blocked,
    virtuals: Virtuals<'_>,
) -> Result<(Blocked, Blocked)> {
    let c = |a: &Blocked, la: &str, b: &Blocked, lb: &str, out: &str| -> Result<Blocked> {
        contract(ctx, a, la, b, lb, out)
    };
    let ladder = sys.ladder()?;
    let (oovv, ooov, ovvv) = (&sys.oovv, &sys.ooov, &sys.ovvv);
    // The singles folded into the factors, when the integrals are factors.
    let factored = match virtuals {
        Virtuals::Stored => None,
        Virtuals::Factored(factors) => Some((factors, factors.dress(ctx, t1)?)),
    };

    // t₁∧t₁, and the two dressed doubles.
    let wedge = c(t1, "ia", t1, "jb", "ijab")?.antisymmetrised("ijab", 'a', 'b')?;
    let mut tau = t2.clone();
    tau.add(1.0, &wedge)?;
    let mut tau_half = t2.clone();
    tau_half.add(0.5, &wedge)?;

    // One-particle intermediates. The Fock diagonals are on the other side.
    let mut f_me = sys.f_ov.clone();
    f_me.add(1.0, &c(oovv, "mnef", t1, "nf", "me")?)?;
    let mut f_ae = less_diagonal(&sys.f_vv, &sys.ev);
    f_ae.add(-0.5, &c(t1, "ma", &sys.f_ov, "me", "ae")?)?;
    match &factored {
        None => f_ae.add(1.0, &c(ovvv, "mafe", t1, "mf", "ae")?)?,
        Some((factors, dressed)) => f_ae.add(1.0, &factors.particle_singles(ctx, dressed)?)?,
    }
    f_ae.add(-0.5, &c(&tau_half, "mnaf", oovv, "mnef", "ae")?)?;
    let mut f_mi = less_diagonal(&sys.f_oo, &sys.eo);
    f_mi.add(0.5, &c(&sys.f_ov, "me", t1, "ie", "mi")?)?;
    f_mi.add(1.0, &c(ooov, "mnie", t1, "ne", "mi")?)?;
    f_mi.add(0.5, &c(oovv, "mnef", &tau_half, "inef", "mi")?)?;

    // Singles.
    let mut r1 = sys.f_ov.clone();
    r1.add(1.0, &c(t1, "ie", &f_ae, "ae", "ia")?)?;
    r1.add(-1.0, &c(&f_mi, "mi", t1, "ma", "ia")?)?;
    r1.add(1.0, &c(t2, "imae", &f_me, "me", "ia")?)?;
    // −t_n^f ⟨na‖if⟩ = +t_n^f ⟨na‖fi⟩
    r1.add(1.0, &c(t1, "nf", &ladder.ovvo, "nafi", "ia")?)?;
    match &factored {
        None => r1.add(-0.5, &c(t2, "imef", ovvv, "maef", "ia")?)?,
        // −½ t_im^ef ⟨ma‖ef⟩ = −t_im^ef (me|af)
        Some((factors, _)) => r1.add(-1.0, &factors.singles_doubles(ctx, t2)?)?,
    }
    // ⟨nm‖ei⟩ = ⟨mn‖ie⟩
    r1.add(-0.5, &c(t2, "mnae", ooov, "mnie", "ia")?)?;

    // Doubles.
    let mut r2 = oovv.clone();
    // P(ab) t_ij^ae (F_be − ½ t_m^b F_me)
    let mut f_be = f_ae.clone();
    f_be.add(-0.5, &c(t1, "mb", &f_me, "me", "be")?)?;
    r2.add(
        1.0,
        &c(t2, "ijae", &f_be, "be", "ijab")?.antisymmetrised("ijab", 'a', 'b')?,
    )?;
    // −P(ij) t_im^ab (F_mj + ½ t_j^e F_me)
    let mut f_mj = f_mi.clone();
    f_mj.add(0.5, &c(&f_me, "me", t1, "je", "mj")?)?;
    r2.add(
        -1.0,
        &c(t2, "imab", &f_mj, "mj", "ijab")?.antisymmetrised("ijab", 'i', 'j')?,
    )?;
    // ½ τ_mn^ab W_mnij
    let mut w_oooo = ladder.oooo.clone();
    w_oooo.add(
        1.0,
        &c(ooov, "mnie", t1, "je", "mnij")?.antisymmetrised("mnij", 'i', 'j')?,
    )?;
    w_oooo.add(0.5, &c(oovv, "mnef", &tau, "ijef", "mnij")?)?;
    r2.add(0.5, &c(&tau, "mnab", &w_oooo, "mnij", "ijab")?)?;
    // ½ τ_ij^ef ⟨ab‖ef⟩
    match &factored {
        None => r2.add(1.0, &particle_ladder(ctx, sys, &tau)?)?,
        Some((factors, _)) => r2.add(1.0, &factors.particle_ladder(ctx, &tau)?)?,
    }
    // ½ P(ab) t_m^b ⟨ma‖ef⟩ τ_ij^ef
    let ovvv_tau = match &factored {
        None => c(ovvv, "maef", &tau, "ijef", "maij")?,
        Some((factors, _)) => factors.tau_contracted(ctx, &tau)?,
    };
    r2.add(
        0.5,
        &c(t1, "mb", &ovvv_tau, "maij", "ijab")?.antisymmetrised("ijab", 'a', 'b')?,
    )?;
    // W_mbej; −t_n^b ⟨mn‖ej⟩ = +t_n^b ⟨mn‖je⟩
    let mut w_ovvo = ladder.ovvo.clone();
    match &factored {
        None => w_ovvo.add(1.0, &c(ovvv, "mbef", t1, "jf", "mbej")?)?,
        Some((factors, dressed)) => w_ovvo.add(1.0, &factors.ring_singles(ctx, dressed)?)?,
    }
    w_ovvo.add(1.0, &c(ooov, "mnje", t1, "nb", "mbej")?)?;
    let mut half_dressed = t2.scaled(0.5);
    half_dressed.add(1.0, &c(t1, "jf", t1, "nb", "jnfb")?)?;
    w_ovvo.add(-1.0, &c(oovv, "mnef", &half_dressed, "jnfb", "mbej")?)?;
    // P(ij) P(ab) (t_im^ae W_mbej − t_i^e t_m^a ⟨mb‖ej⟩)
    let mut ring = c(t2, "imae", &w_ovvo, "mbej", "ijab")?;
    let ovvo_t1 = c(t1, "ie", &ladder.ovvo, "mbej", "imbj")?;
    ring.add(-1.0, &c(t1, "ma", &ovvo_t1, "imbj", "ijab")?)?;
    r2.add(
        1.0,
        &ring
            .antisymmetrised("ijab", 'i', 'j')?
            .antisymmetrised("ijab", 'a', 'b')?,
    )?;
    // P(ij) t_i^e ⟨ab‖ej⟩ = −P(ij) t_i^e ⟨je‖ab⟩
    let singles_ovvv = match &factored {
        None => c(t1, "ie", ovvv, "jeab", "ijab")?,
        Some((factors, dressed)) => factors.doubles_singles(ctx, dressed)?,
    };
    r2.add(-1.0, &singles_ovvv.antisymmetrised("ijab", 'i', 'j')?)?;
    // −P(ab) t_m^a ⟨mb‖ij⟩ = −P(ab) t_m^a ⟨ij‖mb⟩
    r2.add(
        -1.0,
        &c(t1, "ma", ooov, "ijmb", "ijab")?.antisymmetrised("ijab", 'a', 'b')?,
    )?;
    Ok((r1, r2))
}

/// Solve the amplitude equations for a prepared system.
pub(super) fn iterate(
    ctx: &Ctx,
    sys: &System,
    settings: CcsdSettings,
    virtuals: Virtuals<'_>,
) -> Result<UccsdResult> {
    let spaces = sys.shape.spaces;
    let gaps = Gaps { sys };

    // First-order amplitudes: the right-hand sides at zero amplitudes over
    // the denominators.
    let mut t = Stored::from_blocked(&spaces, &sys.f_ov, &sys.oovv);
    for (part, block) in t.parts_mut().into_iter().enumerate() {
        for (index, x) in block.data_mut().iter_mut().enumerate() {
            *x /= gaps.of(part, index);
        }
    }

    let mut diis = Diis::new(settings.diis_space);
    let mut history: Vec<Iteration> = Vec::new();
    let mut previous = 0.0;
    for iteration in 0..=settings.max_iterations {
        ctx.check_cancelled()?;
        let correlation = system::correlation_energy(sys, t.amplitudes());
        let (t1, t2) = t.blocked()?;
        let (r1, r2) = amplitude_equations(ctx, sys, &t1, &t2, virtuals)?;
        let rhs = Stored::from_blocked(&spaces, &r1, &r2);

        // The step each equation implies, and with it the residual proper:
        // residual = right-hand side − denominator · amplitude.
        let mut step = Vec::with_capacity(t.len());
        let mut residual_squared = 0.0;
        for (part, (rhs, held)) in rhs.parts().into_iter().zip(t.parts()).enumerate() {
            for (index, (rhs, amplitude)) in rhs.data().iter().zip(held.data()).enumerate() {
                let gap = gaps.of(part, index);
                let residual = rhs - gap * amplitude;
                residual_squared += residual * residual;
                step.push(residual / gap);
            }
        }
        let residual_norm = residual_squared.sqrt();
        let energy_change = correlation - previous;
        if !(correlation.is_finite() && residual_norm.is_finite()) {
            return Err(QError::Numeric {
                operation: "uccsd".into(),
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
            return Ok(finish(sys, &t, history));
        }
        if iteration == settings.max_iterations {
            break;
        }
        previous = correlation;

        let mut vector = Vec::with_capacity(step.len());
        for part in t.parts() {
            vector.extend_from_slice(part.data());
        }
        for (x, s) in vector.iter_mut().zip(&step) {
            *x += s;
        }
        let next = diis.extrapolate(vector, step);
        let mut offset = 0;
        for part in t.parts_mut() {
            let len = part.data().len();
            part.data_mut().copy_from_slice(&next[offset..offset + len]);
            offset += len;
        }
    }
    Err(not_converged(ctx, settings, &history))
}

/// The error for amplitudes that did not converge, carrying the history; a
/// [`QError::Numeric`] for the reason given on the closed-shell method.
fn not_converged(ctx: &Ctx, settings: CcsdSettings, history: &[Iteration]) -> QError {
    let mut message = format!(
        "the UCCSD amplitude equations did not converge in {} iterations at {} (energy \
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
        operation: "uccsd".into(),
        message,
    }
}

/// `⟨Φ|S² e^T|Φ⟩` for the amplitudes `t`.
///
/// With `S² = S_z(S_z + 1) + S₋S₊` and `Δ_pq = ⟨p_α|q_β⟩`, the operator
/// `S₋S₊` is `N_β` less a two-body spin exchange, which de-excites an α
/// single, a β single, or an αβ double back to the reference:
///
/// ```text
/// ⟨Φ|S² e^T|Φ⟩ = ⟨Φ|S²|Φ⟩ − Σ_ia t_i^a Σ_k Δ_ik Δ_ak        (α singles, k occupied β)
///                           − Σ_ia t_i^a Σ_k Δ_ki Δ_ka        (β singles, k occupied α)
///                           − Σ (t_ij^ab + t_i^a t_j^b) Δ_ib Δ_aj   (i, a α; j, b β)
/// ```
///
/// Same-spin doubles do not contribute: the exchange moves one electron of
/// each spin.
fn projected_spin(sys: &System, t: &Stored) -> f64 {
    let spaces = sys.shape.spaces;
    let spin = &sys.spin;
    let mut singles = 0.0;
    for (overlaps, amplitudes) in [
        (&spin.singles_alpha, &t.t1[ALPHA]),
        (&spin.singles_beta, &t.t1[BETA]),
    ] {
        for (m, x) in overlaps.iter().zip(amplitudes.data()) {
            singles += m * x;
        }
    }
    let (oa, ob, va, vb) = (
        spaces.o[ALPHA],
        spaces.o[BETA],
        spaces.v[ALPHA],
        spaces.v[BETA],
    );
    let (ta, tb) = (t.t1[ALPHA].data(), t.t1[BETA].data());
    let mut doubles = 0.0;
    for i in 0..oa {
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    let tau = t.mixed.data()[((i * ob + j) * va + a) * vb + b]
                        + ta[i * va + a] * tb[j * vb + b];
                    doubles +=
                        tau * spin.occupied_virtual[i * vb + b] * spin.virtual_occupied[a * ob + j];
                }
            }
        }
    }
    spin.reference - singles - doubles
}

/// The UCCSD budget: a heuristic method term scaled by the correlation
/// energy, and the convergence residue of the amplitudes.
fn budget(electrons: usize, last: Iteration) -> Budget {
    let mut budget = Budget::new();
    // At most two correlated electrons: singles and doubles are every
    // excitation there is, and CCSD is the exact solution in the basis.
    let exact = electrons <= 2;
    let method_error = if exact {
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
        source: Some(if exact {
            "UCCSD is exact for at most two correlated electrons".into()
        } else {
            format!(
                "UCCSD omits connected triples and higher; {METHOD_ERROR_FRACTION} of the \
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
        source: Some("UCCSD amplitude convergence residue".into()),
    });
    budget
}

/// Assemble the result from converged amplitudes.
fn finish(sys: &System, t: &Stored, history: Vec<Iteration>) -> UccsdResult {
    let shape = sys.shape;
    let spaces = shape.spaces;
    let last = history[history.len() - 1];
    let canonical = sys.is_canonical(CANONICAL_TOLERANCE);
    let electrons = spaces.o[ALPHA] + spaces.o[BETA];

    let mut norm_squared = 0.0;
    for block in &t.t1 {
        for x in block.data() {
            norm_squared += x * x;
        }
    }
    let t1_diagnostic = (norm_squared / (2.0 * electrons as f64)).sqrt();

    // Orbitals as columns of their spin's coefficient matrix.
    let occupied = |index: usize| shape.frozen + index;
    let virtual_of = |spin: usize, index: usize| shape.occupied[spin] + index;
    let singles = |spin: usize| -> Vec<Single> {
        let v = spaces.v[spin];
        largest(
            t.t1[spin].data().iter().copied().enumerate(),
            LARGEST_AMPLITUDES,
        )
        .into_iter()
        .map(|(ia, amplitude)| Single {
            occupied: occupied(ia / v),
            virtual_orbital: virtual_of(spin, ia % v),
            amplitude,
        })
        .collect()
    };
    let doubles = |bra: usize, ket: usize, block: &Tensor| -> Vec<Double> {
        let (o_ket, v_bra, v_ket) = (spaces.o[ket], spaces.v[bra], spaces.v[ket]);
        let split = move |index: usize| {
            let (ij, ab) = (index / (v_bra * v_ket), index % (v_bra * v_ket));
            ([ij / o_ket, ij % o_ket], [ab / v_ket, ab % v_ket])
        };
        // A same-spin amplitude is antisymmetric in both pairs: keep i < j,
        // a < b.
        let unique = block
            .data()
            .iter()
            .copied()
            .enumerate()
            .filter(|(index, _)| {
                let ([i, j], [a, b]) = split(*index);
                bra != ket || (i < j && a < b)
            });
        largest(unique, LARGEST_AMPLITUDES)
            .into_iter()
            .map(|(index, amplitude)| {
                let ([i, j], [a, b]) = split(index);
                Double {
                    occupied: [occupied(i), occupied(j)],
                    virtual_orbitals: [virtual_of(bra, a), virtual_of(ket, b)],
                    amplitude,
                }
            })
            .collect()
    };

    UccsdResult {
        correlation: last.correlation,
        reference_energy: sys.reference_energy,
        mp2_correlation: canonical.then_some(history[0].correlation),
        s_squared_reference: sys.spin.reference,
        s_squared_exact: sys.spin.exact,
        s_squared_projected: projected_spin(sys, t),
        t1_diagnostic,
        largest_singles: [singles(ALPHA), singles(BETA)],
        largest_same_spin_doubles: [
            doubles(ALPHA, ALPHA, &t.same[ALPHA]),
            doubles(BETA, BETA, &t.same[BETA]),
        ],
        largest_opposite_spin_doubles: doubles(ALPHA, BETA, &t.mixed),
        t1: [t.t1[ALPHA].data().to_vec(), t.t1[BETA].data().to_vec()],
        t2_same_spin: [t.same[ALPHA].data().to_vec(), t.same[BETA].data().to_vec()],
        t2_opposite_spin: t.mixed.data().to_vec(),
        active_occupied: spaces.o,
        virtuals: spaces.v,
        frozen_core: shape.frozen,
        iterations: last.iteration,
        residual_norm: last.residual_norm,
        history,
        brillouin_violation: sys.brillouin,
        off_diagonal_fock: sys.off_diagonal,
        canonical,
        budget: budget(electrons, last),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_six_patterns_are_the_spin_conserving_keys() {
        let mut keys: Vec<u8> = SIX
            .iter()
            .map(|spins| super::super::blocks::key_of(spins))
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, super::super::blocks::conserving());
        for spins in THREE {
            assert!(SIX.contains(&spins));
        }
    }

    #[test]
    fn the_workspace_counts_every_spin_block_and_grows_with_the_problem() {
        let small = workspace_bytes([1, 1], [1, 1], 8).expect("small");
        assert_eq!(small, 1 << 20);
        // A doublet in a small basis.
        let radical = workspace_bytes([5, 4], [14, 15], 8).expect("radical");
        assert_eq!(radical % (1 << 20), 0);
        // The three canonical v⁴ blocks alone.
        let ladder = 8 * (14_u64.pow(4) + 15_u64.pow(4) + 14_u64.pow(2) * 15_u64.pow(2));
        assert!(radical >= ladder);
        // Not less than the closed-shell method's on the same closed shell.
        let closed = crate::cc::ccsd::workspace_bytes(5, 19, 8).expect("closed");
        assert!(workspace_bytes([5, 5], [19, 19], 8).expect("open") > closed);
        // One spin with no electrons: only that spin's blocks vanish.
        let one_spin = workspace_bytes([3, 0], [20, 23], 8).expect("one spin");
        assert!(one_spin >= 8 * 20_u64.pow(4) && one_spin < radical.max(one_spin) + 1);
        assert_eq!(
            workspace_bytes([usize::MAX, 1], [usize::MAX, 1], 8)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_block_count_is_the_sum_over_its_spin_patterns() {
        let (o, v) = ([2_u128, 1], [3_u128, 4]);
        let (total, largest_block) = block_elements(o, v, *b"oovv", &SIX).expect("count");
        // αα 2·2·3·3, ββ 1·1·4·4, and four mixed blocks of 2·1·3·4.
        assert_eq!(total, 36 + 16 + 4 * 24);
        assert_eq!(largest_block, 36);
        assert_eq!(six_blocks(o, v, *b"oovv"), Some(total));
        assert_eq!(transformed_elements(o, v), Some(3 * 5_u128.pow(4)));
    }
}
