//! The long-wavelength limit of the polarisation: the head and wings of
//! `P_{GG'}(q → 0)` by k·p perturbation theory.
//!
//! # Why
//!
//! At `q = 0` the `G = 0` row of the polarisation of [`crate::polarisation`]
//! holds overlaps of orthogonal states and vanishes, while the Coulomb
//! interaction `4π/q²` diverges; their product, the head of the dielectric
//! matrix, has a finite limit that depends on the direction of `q`. That
//! limit is what screens the long-range part of an interaction in a solid:
//! without it the `Q = 0` term of [`crate::crpa`] stays bare.
//!
//! # The limit
//!
//! First-order perturbation theory in `q` gives, for `ε_nk ≠ ε_mk`,
//!
//! ```text
//! M^{nm}_0(k,q) = ⟨u_nk|u_m,k+q⟩ = q·v_nm(k)/(ε_mk − ε_nk) + O(q²) ,
//! ```
//!
//! with `v_nm = ⟨u_nk|∂H(k)/∂k|u_mk⟩` the velocity matrix element of
//! [`crate::velocity`], nonlocal commutator included. Inserted into the sum of
//! [`crate::polarisation`] over the forward pairs (donor `n`, acceptor `m`,
//! weight `w = −(f_n − f_m)/Δ`, gap `Δ = ε_m − ε_n`, prefactor
//! `p = 2/(N_k Ω)`), and with the reverse pairs from
//! `P_{GG'}(q) = P^fwd_{GG'}(q) + [P^fwd_{−G,−G'}(−q)]*`,
//!
//! ```text
//! P_00(q)  → q·Π·q ,      Π_ab = 2p Σ_k Σ_fwd (w/Δ²) Re(v_a v_b*) ,
//! P_G0(q)  → q·b_G ,      b_G  = a_G − (a_{−G})* ,
//!                         a_G  = p Σ_k Σ_fwd (w/Δ) M^{nm}_G(k,0) v* ,
//! ```
//!
//! for `G ≠ 0`, and `P_{0G} = (P_{G0})*`. The head `Π` is a real symmetric
//! Cartesian tensor in Hartree⁻¹ Bohr⁻¹, negative semidefinite; the wings
//! `b_G` are complex Cartesian vectors in the same units. The body
//! (`G, G' ≠ 0`) is continuous at `q = 0` and is the `q = 0` matrix of
//! [`crate::polarisation`]. Time-reversal symmetry is not used; with it,
//! the two halves of the head are equal, as they are here at any rate.
//!
//! Without local fields the macroscopic dielectric tensor is `1 − 4πΠ`;
//! with them it is assembled from the head, the wings and the body by
//! [`crate::crpa::macroscopic_dielectric`].
//!
//! # The same transitions as the polarisation
//!
//! Exactly the pairs [`crate::polarisation`] sums at `q = 0` enter, with the
//! same occupation classes, refusals and target group: the constrained head
//! and wings drop the pairs with both bands in the target, so they are the
//! limit of `P_r` and not of `P`. Pairs of degenerate states never enter
//! (two states of one class form no pair, and a gap below
//! [`crate::polarisation::GAP_FLOOR`] is refused as a metal), so the
//! perturbative formula is never asked for `ε_n = ε_m`.
//!
//! # Metals
//!
//! For a partially filled band outside the target the intraband term makes
//! `P_00(q)` tend to minus the density of states at the Fermi level per
//! volume instead of vanishing as `q²`: the head of the dielectric matrix
//! diverges as `4πD/q²` (Thomas–Fermi) and the screening of the `Q = 0`
//! term is complete in the limit. That limit needs no k·p head: the
//! constant `−D` and the Fermi-surface wings are the `G = 0` row of the
//! polarisation at `q = 0` itself (see [`crate::polarisation`], *Metals*),
//! and [`crate::crpa`] takes it from there. A Fermi surface outside the
//! target is therefore refused by [`run`], [`ladder`] and [`imaginary`], by
//! name, whether or not the states carry their occupation function: their
//! k·p limit is the insulator's. What the static limit of a metal takes from
//! this module is [`drude`] — the plasma tensor, which says in how many
//! directions the metal conducts. At a complex frequency the limit is
//! finite and [`response`] computes it (below).
//!
//! # Imaginary frequencies
//!
//! [`imaginary`] gives the limit of `P(q, iω)` with each forward weight
//! multiplied by `Δ/(Δ − iω) = s + i t` as in [`crate::polarisation`]. The
//! head is `q·Π(iω)·q` with `Π_ab(iω) = 2p Σ (w s/Δ²) Re(v_a v_b*)`: the odd
//! part drops out of the head identically, because `Im(v_a v_b*)` is
//! antisymmetric. The wings split into the even part
//! `a^s_G − (a^s_{−G})*` that is returned and the odd part
//! `i[a^t_G + (a^t_{−G})*]`, which vanishes with time-reversal symmetry and is
//! measured. At `ω = 0` the limit is [`run`]'s bit for bit.
//!
//! # Complex frequencies and metals
//!
//! [`response`] gives the limit of [`polarisation::response`] at any `z` of
//! the upper half-plane with nothing assumed of the states: with the
//! coefficients `[e_r, e_i, o_r, o_i]` of each forward pair (see
//! [`crate::polarisation`]) the head is
//! `Π(z) = 2p Σ (w e/Δ²) Re(v_a v_b*)`, complex symmetric (the odd part drops
//! out), and the column and row wings
//!
//! ```text
//! P_G0(q, z) → q·c_G ,  c_G = b^{e_r}_G + i b^{e_i}_G + d^{o_r}_G + i d^{o_i}_G ,
//! P_0G(q, z) → q·r_G ,  r_G = b^{e_r}_G* + i b^{e_i}_G* + d^{o_r}_G* + i d^{o_i}_G* ,
//! ```
//!
//! with `b^x_G = a^x_G − (a^x_{−G})*` for the even parts and
//! `d^x_G = a^x_G + (a^x_{−G})*` for the odd ones; the odd parts are kept
//! and measured.
//!
//! **The Fermi surface is admitted** here when the states carry their
//! occupation function. A pair across less than
//! [`polarisation::DEGENERATE_FRACTION`] of the smearing width — a
//! partially filled state with itself, or two degenerate ones at the same
//! mesh point — is not a k·p transition (its gap vanishes) but the intraband
//! limit: as `q → 0` at fixed `z ≠ 0`, `(f_k − f_{k+q})/(ε_k − ε_{k+q} + z)`
//! tends to `(−∂f/∂ε) q·v/z`. It enters [`Drude`]: the squared plasma
//! frequency tensor `Ω²_ab = 4π p Σ (−∂f/∂ε) Re(v_a v_b*)`, which for a
//! degenerate multiplet sums every pair of its states and so does not
//! depend on their gauge, and the intraband wings
//! `d_G = p Σ (−∂f/∂ε) v_nn M^{nn}_G(k, 0)`, `P_G0 → q·d_G/z`, from each
//! state with itself. How the Drude head `Ω²/(4π A(z))` and these wings
//! enter the dielectric matrix is [`crate::spectral`]'s. [`run`],
//! [`ladder`] and [`imaginary`] still refuse the Fermi surface.
//!
//! # Which velocity
//!
//! [`Velocities::Pseudopotential`] uses the full velocity of the
//! norm-conserving pseudopotential Hamiltonian the states came from, and is
//! refused for states without atoms. [`Velocities::Local`] uses `−i∇ + k`
//! alone: exact for a Hamiltonian whose potential is multiplicative, and
//! wrong by the commutator term for a pseudopotential — kept so that a model
//! can be treated and so that the size of that term can be shown.
//!
//! # Determinism
//!
//! Mesh points are processed in parallel into separate records and folded
//! serially in mesh order.

use std::collections::HashMap;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::Bloch,
    linear::{invalid, numeric, unsupported},
    polarisation::{
        self, Axis, DEGENERATE_FRACTION, NO_MODE, Pair, Selection, Surface, check_frequencies,
        check_target, check_weights, grid_index, pair_factors, partners, sphere,
    },
    velocity,
};

/// Which velocity operator the matrix elements use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Velocities {
    /// `−i∇ + k` plus the commutator of the nonlocal pseudopotential with the
    /// position, from the atoms the Bloch set carries.
    Pseudopotential,
    /// `−i∇ + k` alone, which the caller asserts is the velocity of its
    /// states.
    Local,
}

/// The macroscopic dielectric tensor of the limit `q → 0`, from
/// [`crate::crpa::macroscopic_dielectric`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Macroscopic {
    /// With local fields, Cartesian: `q̂·ε·q̂ = 1/[ε̃(q̂)⁻¹]₀₀` for every
    /// direction `q̂`.
    pub tensor: [[f64; 3]; 3],
    /// Without local fields, `1 − 4πΠ`.
    pub without_local_fields: [[f64; 3]; 3],
    /// Eigenvalues of `tensor`, ascending: its anisotropy.
    pub principal: [f64; 3],
    /// Eigenvalues of `without_local_fields`, ascending.
    pub principal_without_local_fields: [f64; 3],
    /// `⟨1/(q̂·ε·q̂)⟩` over the unit sphere: the direction average of the
    /// head of the inverse dielectric matrix.
    pub average_inverse: f64,
}

/// The limit `q → 0` of the head and wings of the polarisation.
#[derive(Debug, Clone, PartialEq)]
pub struct Limit {
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Number of bands that entered the sum.
    pub bands: usize,
    /// The dielectric cutoff in Hartree.
    pub cutoff: f64,
    /// The target group whose internal transitions were removed; for a
    /// projected limit, the bands with any weight in the subspace.
    pub target: Vec<usize>,
    /// Cell volume in Bohr³.
    pub cell_volume: f64,
    /// The velocity operator used.
    pub velocities: Velocities,
    /// Integer reciprocal vectors `G` of the `q = 0` basis, in the order of
    /// mesh point 0 of [`crate::polarisation`]; the first is `G = 0`.
    pub vectors: Vec<[i32; 3]>,
    /// `|G|²` in Bohr⁻², in the same order.
    pub squares: Vec<f64>,
    /// `Π`: `P_00(q) → q·Π·q`, Cartesian, in Hartree⁻¹ Bohr⁻¹.
    pub head: [[f64; 3]; 3],
    /// `b_G`: `P_G0(q) → q·b_G`, Cartesian, in Hartree⁻¹ Bohr⁻¹; zero at
    /// `G = 0`.
    pub wings: Vec<[Complex; 3]>,
    /// Number of forward transitions summed.
    pub kept: usize,
    /// Number of forward transitions removed as internal to the target.
    pub removed: usize,
}

impl Limit {
    /// The limit at the lower cutoff `cutoff`: the leading wings, the same
    /// head. Identical to what [`run`] returns for that cutoff.
    ///
    /// # Errors
    /// Refuses a cutoff that is not positive or exceeds the one computed.
    pub fn truncated(&self, cutoff: f64) -> Result<Self> {
        if !(cutoff > 0.0 && cutoff <= self.cutoff) {
            return Err(invalid(
                "wannier.head.cutoff",
                format!(
                    "a truncation to {cutoff} Ha must be positive and at most the computed {} Ha",
                    self.cutoff
                ),
            ));
        }
        let count = self
            .squares
            .iter()
            .take_while(|square| 0.5 * **square <= cutoff)
            .count();
        Ok(Self {
            cutoff,
            target: self.target.clone(),
            vectors: self.vectors[..count].to_vec(),
            squares: self.squares[..count].to_vec(),
            wings: self.wings[..count].to_vec(),
            ..*self
        })
    }

    /// The macroscopic dielectric tensor without local fields, `1 − 4πΠ`.
    #[must_use]
    pub fn without_local_fields(&self) -> [[f64; 3]; 3] {
        std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                f64::from(u8::from(a == b)) - 4.0 * std::f64::consts::PI * self.head[a][b]
            })
        })
    }
}

/// The limit `q → 0` at one imaginary frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct ImaginaryLimit {
    /// `ω` in Hartree.
    pub frequency: f64,
    /// The head and the even part of the wings of `P(q → 0, iω)`; at `ω = 0`
    /// what [`run`] returns, bit for bit.
    pub limit: Limit,
    /// Largest modulus of a component of the odd part of the wings relative
    /// to the largest component of the two halves it is the sum of: the
    /// relative departure from time-reversal symmetry, zero for states with
    /// it up to rounding, exactly zero at `ω = 0`.
    pub odd: f64,
}

/// The interband limit `q → 0` of the polarisation at one complex
/// frequency, with nothing assumed of the states (see the module docs,
/// *Complex frequencies and metals*).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseLimit {
    /// `ω` in Hartree: `z = iω` or `z = ω + iη` by [`ResponseLimit::axis`].
    pub frequency: f64,
    /// The axis, with its broadening on the real one.
    pub axis: Axis,
    /// Mesh divisions, bands, cutoff, target, cell volume, velocities, basis
    /// and counts as in [`Limit`]; its `head` and `wings` are the real even
    /// parts `Π^{e_r}` and `b^{e_r}`.
    pub limit: Limit,
    /// `Π(z) = Π^{e_r} + i Π^{e_i}`: `P_00(q, z) → q·Π(z)·q` from the
    /// interband transitions, complex symmetric, Cartesian, in Hartree⁻¹
    /// Bohr⁻¹. The part odd in `z` drops out of `q·Π·q` identically.
    pub head: [[Complex; 3]; 3],
    /// `c_G`: `P_G0(q, z) → q·c_G` from the interband transitions, the even
    /// and the odd part together; zero at `G = 0`.
    pub column: Vec<[Complex; 3]>,
    /// `r_G`: `P_0G(q, z) → q·r_G`, likewise; `r_G = c_G*` when `z` is
    /// imaginary and the states have time-reversal symmetry.
    pub row: Vec<[Complex; 3]>,
    /// Largest relative odd part of the wings, measured as
    /// [`ImaginaryLimit::odd`] and kept in `column` and `row`.
    pub odd: f64,
}

/// The intraband (Drude) limit `q → 0` of a metal, from the states at the
/// Fermi surface; zero for an insulator.
#[derive(Debug, Clone, PartialEq)]
pub struct Drude {
    /// `Ω²_ab = 4π (2/(N_k Ω)) Σ (−∂f/∂ε) Re(v_a v_b*)` over every
    /// Fermi-surface pair — a partially filled state with itself, and two
    /// distinct partially filled states at one mesh point less than
    /// [`polarisation::DEGENERATE_FRACTION`] of the smearing width apart —
    /// in Hartree²: the squared plasma frequency tensor, real symmetric and
    /// positive semidefinite. For free electrons `4πn/m` times the unit
    /// tensor.
    pub plasma: [[f64; 3]; 3],
    /// Eigenvalues of `plasma`, ascending, in Hartree².
    pub principal: [f64; 3],
    /// `d_G = (2/(N_k Ω)) Σ_nk (−∂f/∂ε) v_nn M^{nn}_G(k, 0)`: the intraband
    /// wing `P_G0(q, z) → q·d_G/z` of the collisionless limit, in the units
    /// of the interband wings times Hartree; zero at `G = 0`.
    pub intraband: Vec<[Complex; 3]>,
    /// Number of partially filled states that entered with themselves.
    pub states: usize,
    /// `(2/(N_k Ω)) Σ_nk (−∂f/∂ε)` over those states, in Hartree⁻¹ Bohr⁻³:
    /// the smeared density of states at the Fermi level per volume, both
    /// spins; `trace(Ω²)/(4π ·` this `)` is the mean squared Fermi velocity
    /// summed over the three directions.
    pub density_of_states: f64,
    /// Largest `|v_nm|` between two distinct degenerate Fermi-surface
    /// states, in Hartree Bohr: where it is not zero the intraband wings
    /// depend on the direction of approach, which `intraband` does not
    /// resolve.
    pub multiplet_velocity: f64,
    /// The velocity operator the tensor and wings were computed with.
    pub velocities: Velocities,
}

/// The contributions of one mesh point, per stage: the head sums of the
/// even parts `e_r` and `e_i` per frequency, the forward wing sums of every
/// part kept per frequency, the Drude sums, and the counts.
struct Partial {
    head: Vec<Vec<[[f64; 3]; 3]>>,
    head_imaginary: Vec<Vec<[[f64; 3]; 3]>>,
    wings: Vec<Vec<Vec<[Complex; 3]>>>,
    plasma: Vec<[[f64; 3]; 3]>,
    intraband: Vec<Vec<[Complex; 3]>>,
    states: Vec<usize>,
    dos: Vec<f64>,
    multiplet: f64,
    kept: Vec<usize>,
    removed: Vec<usize>,
}

/// Compute the limit `q → 0` of the head and wings of the polarisation of the
/// lowest `controls.bands` bands of `bloch`, with the transitions inside
/// `controls.target` removed. `controls.elements` is not used: the wings are
/// summed over coefficients, exactly on any grid.
///
/// # Errors
/// As [`ladder`].
pub fn run(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    velocities: Velocities,
) -> Result<Limit> {
    let mut all = ladder(ctx, bloch, controls, &[controls.bands], velocities)?;
    all.pop()
        .ok_or_else(|| numeric("qemicore_wannier::head::run", "no limit was produced"))
}

/// The limit for each of several band counts in one pass, as
/// [`polarisation::ladder`] does for the polarisation: `band_counts` is
/// strictly ascending and ends at `controls.bands`.
///
/// # Errors
/// Refuses [`Velocities::Pseudopotential`] for states without atoms, a
/// partially filled band outside the target (a metal, see the module docs),
/// and everything [`polarisation::ladder`] refuses about band counts, the
/// target group, the cutoff and the occupations — occupations outside
/// `[0, 1]`, a gap below the floor, a band count without any transition;
/// propagates the refusals of [`velocity::run`], memory exhaustion and
/// cancellation.
pub fn ladder(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    band_counts: &[usize],
    velocities: Velocities,
) -> Result<Vec<Limit>> {
    let raw = ladder_with(
        ctx,
        bloch,
        controls,
        band_counts,
        velocities,
        None,
        (&[0.0], Axis::Imaginary),
        false,
    )?;
    Ok(raw
        .limits
        .into_iter()
        .filter_map(|stage| stage.into_iter().next())
        .collect())
}

/// The limit for the projected polarisation of
/// [`polarisation::ladder_projected`]: every transition weighted by
/// `1 − p_nk p_mk` with the weights `p` of the states in the subspace, the
/// same pairs and weights as that polarisation at `q = 0`.
///
/// # Errors
/// As [`ladder`] and [`polarisation::ladder_projected`]; a partially filled
/// state not wholly in the subspace is refused as a metal.
pub fn ladder_projected(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    band_counts: &[usize],
    velocities: Velocities,
    weights: &[Vec<f64>],
) -> Result<Vec<Limit>> {
    check_no_target(controls)?;
    let raw = ladder_with(
        ctx,
        bloch,
        controls,
        band_counts,
        velocities,
        Some(weights),
        (&[0.0], Axis::Imaginary),
        false,
    )?;
    Ok(raw
        .limits
        .into_iter()
        .filter_map(|stage| stage.into_iter().next())
        .collect())
}

/// The limit of [`run`] at each of the imaginary frequencies `frequencies`
/// (Hartree, non-negative, strictly ascending), with `weights` the weights of
/// a projected polarisation or `None` for `controls.target` (see the module
/// docs).
///
/// # Errors
/// As [`ladder`] and [`ladder_projected`]; refuses frequencies that are not
/// finite, non-negative and strictly ascending, and more than
/// [`polarisation::MAX_FREQUENCIES`] of them.
pub fn imaginary(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    velocities: Velocities,
    frequencies: &[f64],
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<ImaginaryLimit>> {
    if weights.is_some() {
        check_no_target(controls)?;
    }
    check_frequencies(frequencies)?;
    let mut raw = ladder_with(
        ctx,
        bloch,
        controls,
        &[controls.bands],
        velocities,
        weights,
        (frequencies, Axis::Imaginary),
        false,
    )?;
    let (limits, odd) = (
        raw.limits.pop().unwrap_or_default(),
        raw.odd.pop().unwrap_or_default(),
    );
    Ok(limits
        .into_iter()
        .zip(odd)
        .zip(frequencies)
        .map(|((limit, odd), &frequency)| ImaginaryLimit {
            frequency,
            limit,
            odd,
        })
        .collect())
}

/// The limit `q → 0` of [`polarisation::response`] at each of the
/// `frequencies` on `axis`, with `weights` the weights of a projected
/// polarisation or `None` for `controls.target`: the interband head and
/// wings at every frequency, the odd part kept, and — the Fermi surface
/// admitted — the Drude limit of a metal from the states at the Fermi
/// surface (see the module docs, *Complex frequencies and metals*). For a
/// set without a partially filled state outside the target the Drude limit
/// is zero and the interband limit on the imaginary axis has, as its even
/// part, what [`imaginary`] returns, bit for bit.
///
/// # Errors
/// As [`imaginary`]; refuses a broadening that is not positive and finite;
/// a partially filled band outside the target is accepted only when the
/// states carry their occupation function, and a Fermi-surface pair whose
/// occupations do not fall with its energy is refused.
pub fn response(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    velocities: Velocities,
    (axis, frequencies): (Axis, &[f64]),
    weights: Option<&[Vec<f64>]>,
) -> Result<(Vec<ResponseLimit>, Drude)> {
    if weights.is_some() {
        check_no_target(controls)?;
    }
    check_frequencies(frequencies)?;
    polarisation::check_axis(axis)?;
    let mut raw = ladder_with(
        ctx,
        bloch,
        controls,
        &[controls.bands],
        velocities,
        weights,
        (frequencies, axis),
        true,
    )?;
    let limits = raw.limits.pop().unwrap_or_default();
    let odd = raw.odd.pop().unwrap_or_default();
    let complete = raw.complete.pop().unwrap_or_default();
    let drude = raw.drude.pop().ok_or_else(|| {
        numeric(
            "qemicore_wannier::head::response",
            "no Drude limit was produced",
        )
    })?;
    let drude = with_principal(ctx, drude)?;
    let responses = limits
        .into_iter()
        .zip(odd)
        .zip(complete)
        .zip(frequencies)
        .map(
            |(((limit, odd), (head, column, row)), &frequency)| ResponseLimit {
                frequency,
                axis,
                limit,
                head,
                column,
                row,
                odd,
            },
        )
        .collect();
    Ok((responses, drude))
}

/// `drude` with the eigenvalues of its plasma tensor filled in.
fn with_principal(ctx: &Ctx, drude: Drude) -> Result<Drude> {
    let mut matrix = crate::CMatrix::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            matrix.set(a, b, Complex::real(drude.plasma[a][b]));
        }
    }
    let (values, _) = crate::linear::eigh(ctx, &matrix)?;
    Ok(Drude {
        principal: std::array::from_fn(|i| values[i]),
        ..drude
    })
}

/// The Drude limit of [`response`] alone — the plasma tensor, the
/// Fermi-surface density of states and the intraband wings of the states
/// at the Fermi surface, none of which depends on the frequency — for the
/// lowest `controls.bands` bands of `bloch`, with `weights` the weights of a
/// projected polarisation or `None` for `controls.target`. Zero for a set
/// without a partially filled state outside the target. This is what the
/// static limit of a metal ([`crate::crpa`], *Metals*) needs to know about
/// the directions in which it conducts.
///
/// # Errors
/// As [`response`] at one frequency.
pub fn drude(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    velocities: Velocities,
    weights: Option<&[Vec<f64>]>,
) -> Result<Drude> {
    drude_ladder(ctx, bloch, controls, &[controls.bands], velocities, weights)?
        .pop()
        .ok_or_else(|| {
            numeric(
                "qemicore_wannier::head::drude",
                "no Drude limit was produced",
            )
        })
}

/// [`drude`] for each of several band counts in one pass, as [`ladder`]:
/// `band_counts` strictly ascending and ending at `controls.bands`.
pub(crate) fn drude_ladder(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    band_counts: &[usize],
    velocities: Velocities,
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<Drude>> {
    if weights.is_some() {
        check_no_target(controls)?;
    }
    let raw = ladder_with(
        ctx,
        bloch,
        controls,
        band_counts,
        velocities,
        weights,
        (&[0.0], Axis::Imaginary),
        true,
    )?;
    raw.drude
        .into_iter()
        .map(|drude| with_principal(ctx, drude))
        .collect()
}

fn check_no_target(controls: &polarisation::Controls) -> Result<()> {
    if controls.target.is_empty() {
        Ok(())
    } else {
        Err(invalid(
            "wannier.polarisation.target",
            "a projected polarisation takes weights in the subspace, not a target group",
        ))
    }
}

/// The complex head and the column and row wings at one frequency.
type Complete = ([[Complex; 3]; 3], Vec<[Complex; 3]>, Vec<[Complex; 3]>);

/// Per stage and frequency: the real even limits, the relative size of the
/// odd part of their wings and, when asked for, the complete complex limit;
/// per stage, the Drude limit.
struct Raw {
    limits: Vec<Vec<Limit>>,
    odd: Vec<Vec<f64>>,
    complete: Vec<Vec<Complete>>,
    drude: Vec<Drude>,
}

/// `[[f64; 3]; 3]` of zeros.
const ZERO_TENSOR: [[f64; 3]; 3] = [[0.0; 3]; 3];

#[allow(clippy::too_many_lines)] // Refusals, one record per mesh point, the fold, then the reverse pairs.
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
#[allow(clippy::too_many_arguments)] // The inputs of one pass, as the public entry points pass them.
fn ladder_with(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    band_counts: &[usize],
    velocities: Velocities,
    weights: Option<&[Vec<f64>]>,
    (frequencies, axis): (&[f64], Axis),
    complete: bool,
) -> Result<Raw> {
    ctx.check_cancelled()?;
    let bands = controls.bands;
    let ascending = band_counts.windows(2).all(|pair| pair[0] < pair[1]);
    if band_counts.first().is_none_or(|&first| first == 0)
        || !ascending
        || band_counts.last() != Some(&bands)
        || bands > bloch.bands()
    {
        return Err(invalid(
            "wannier.polarisation.bands",
            format!(
                "band counts {band_counts:?} must be positive, strictly ascending, end at the requested {bands} and stay within the {} bands of the Bloch set",
                bloch.bands()
            ),
        ));
    }
    check_target(&controls.target, bands)?;
    if let Some(weights) = weights {
        check_weights(bloch, bands, weights)?;
    }
    if velocities == Velocities::Pseudopotential && bloch.atoms().is_none() {
        return Err(unsupported(
            "the pseudopotential velocity of states that carry no atoms",
            "states supplied through Bloch::new carry no Hamiltonian; ask for the local velocity only if their potential is multiplicative",
        ));
    }
    let basis = sphere(bloch, 0, controls.cutoff)?;
    if basis.vectors.first() != Some(&[0, 0, 0]) {
        return Err(numeric(
            "qemicore_wannier::head::ladder",
            "the q = 0 basis does not start at G = 0",
        ));
    }
    let selection = if complete {
        match weights {
            Some(weights) => Selection::projected(bloch, bands, weights, Surface::Admitted)?,
            None => Selection::new(bloch, bands, &controls.target, Surface::Admitted)?,
        }
    } else {
        match weights {
            Some(weights) => Selection::projected(bloch, bands, weights, Surface::Refused)?,
            None => Selection::new(bloch, bands, &controls.target, Surface::Refused)?,
        }
    };
    // A Fermi-surface pair: a transition across less than this, which only
    // partially filled states with an admitted occupation function form.
    let degenerate = if complete {
        bloch
            .smearing()
            .map_or(0.0, |smearing| DEGENERATE_FRACTION * smearing.width())
    } else {
        0.0
    };
    // The bands a projected sum names: those with any weight in the subspace.
    let named: Vec<usize> = match weights {
        Some(weights) => (0..bands)
            .filter(|&band| weights.iter().any(|row| row[band] > 0.0))
            .collect(),
        None => controls.target.clone(),
    };
    let stages = band_counts.len();
    let count = frequencies.len();
    // The parts [e_r, e_i, o_r, o_i] accumulated, as in the polarisation.
    let parts: [bool; 4] = match axis {
        Axis::Imaginary => [
            true,
            false,
            false,
            frequencies.iter().any(|&omega| omega != 0.0),
        ],
        Axis::Real { .. } => [true; 4],
    };
    let kept_parts: Vec<usize> = (0..4).filter(|&part| parts[part]).collect();
    let stage_of: Vec<usize> = (0..bands)
        .map(|band| {
            band_counts
                .iter()
                .position(|&count| band < count)
                .unwrap_or(0)
        })
        .collect();
    let points = bloch.kpoints();
    let size = basis.vectors.len();
    let grid = bloch.grid();
    let grid_points: usize = grid.iter().product();
    let largest_basis = (0..points).map(|k| bloch.modes(k).len()).max().unwrap_or(0);
    let threads = rayon::current_num_threads();
    let records =
        (points * stages * size * 48) as u64 * (count as u64) * (kept_parts.len() as u64 + 1);
    ctx.memory().check(
        (points as u64 * grid_points as u64 * 4)
            .saturating_add((threads * size * largest_basis * 8) as u64)
            .saturating_add(records),
    )?;
    let tables: Vec<Vec<u32>> = (0..points)
        .map(|k| {
            let mut table = vec![NO_MODE; grid_points];
            for (position, mode) in bloch.modes(k).iter().enumerate() {
                table[grid_index(grid, *mode)] = u32::try_from(position).unwrap_or(NO_MODE);
            }
            table
        })
        .collect();

    let wing_slots = kept_parts.len() * count;
    let partial: Vec<Partial> = (0..points)
        .into_par_iter()
        .map(|k| {
            ctx.check_cancelled()?;
            let mut out = Partial {
                head: vec![vec![ZERO_TENSOR; count]; stages],
                head_imaginary: vec![vec![ZERO_TENSOR; count]; stages],
                wings: vec![vec![vec![[Complex::ZERO; 3]; size]; wing_slots]; stages],
                plasma: vec![ZERO_TENSOR; stages],
                intraband: vec![vec![[Complex::ZERO; 3]; size]; stages],
                states: vec![0; stages],
                dos: vec![0.0; stages],
                multiplet: 0.0,
                kept: vec![0; stages],
                removed: vec![0; stages],
            };
            let speeds = match velocities {
                Velocities::Pseudopotential => velocity::run(ctx, bloch, k, bands)?,
                Velocities::Local => velocity::Velocity {
                    nonlocal: None,
                    ..velocity::run(ctx, bloch, k, bands)?
                },
            };
            let partner: Vec<Vec<Option<usize>>> = basis
                .vectors
                .iter()
                .map(|g| partners(bloch, &tables[k], k, *g))
                .collect();
            let mut elements = vec![Complex::ZERO; size];
            for donor in 0..bands {
                for acceptor in 0..bands {
                    let stage = stage_of[donor.max(acceptor)];
                    let (weight, gap) = match selection.pair(k, donor, k, acceptor)? {
                        Pair::Absent => continue,
                        Pair::Removed => {
                            out.removed[stage] += 1;
                            continue;
                        }
                        Pair::Kept { weight, gap, .. } => (weight, gap),
                    };
                    out.kept[stage] += 1;
                    let v = speeds.element(donor, acceptor);
                    let left = bloch.coefficients(k, donor);
                    let right = bloch.coefficients(k, acceptor);
                    for (slot, list) in elements.iter_mut().zip(&partner).skip(1) {
                        let mut element = Complex::ZERO;
                        for (c, index) in left.iter().zip(list) {
                            if let Some(index) = *index {
                                element += c.conj() * right[index];
                            }
                        }
                        *slot = element;
                    }
                    if complete && gap.abs() < degenerate {
                        // The Fermi surface: −2w is −∂f/∂ε (a state with
                        // itself enters with half its weight, and of two
                        // degenerate states only the forward pair).
                        let surface = -2.0 * weight;
                        let plasma = &mut out.plasma[stage];
                        for a in 0..3 {
                            for b in 0..3 {
                                plasma[a][b] += surface * (v[a] * v[b].conj()).re;
                            }
                        }
                        if donor == acceptor {
                            out.states[stage] += 1;
                            out.dos[stage] += surface;
                            for (wing, element) in
                                out.intraband[stage].iter_mut().zip(&elements).skip(1)
                            {
                                let element = element.scale(surface);
                                for a in 0..3 {
                                    wing[a] += element * v[a].conj();
                                }
                            }
                        } else {
                            for component in v {
                                out.multiplet = out.multiplet.max(component.abs());
                            }
                        }
                        continue;
                    }
                    for (slot, &omega) in frequencies.iter().enumerate() {
                        // At ω = 0 on the imaginary axis the factor is
                        // exactly one: the static sum.
                        let factors = pair_factors(gap, omega, axis);
                        let even = factors[0];
                        let scaled = weight * even;
                        let head = &mut out.head[stage][slot];
                        let factor = scaled / (gap * gap);
                        for a in 0..3 {
                            for b in 0..3 {
                                head[a][b] += factor * (v[a] * v[b].conj()).re;
                            }
                        }
                        if factors[1] != 0.0 {
                            let head = &mut out.head_imaginary[stage][slot];
                            let factor = weight * factors[1] / (gap * gap);
                            for a in 0..3 {
                                for b in 0..3 {
                                    head[a][b] += factor * (v[a] * v[b].conj()).re;
                                }
                            }
                        }
                        for (rank, &part) in kept_parts.iter().enumerate() {
                            let scale = if part == 0 {
                                scaled / gap
                            } else if factors[part] != 0.0 {
                                weight * factors[part] / gap
                            } else {
                                continue;
                            };
                            for (wing, element) in out.wings[stage][rank * count + slot]
                                .iter_mut()
                                .zip(&elements)
                                .skip(1)
                            {
                                let element = element.scale(scale);
                                for a in 0..3 {
                                    wing[a] += element * v[a].conj();
                                }
                            }
                        }
                    }
                }
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;

    // Serial fold in mesh order, then cumulative over the stages.
    let mut head = vec![vec![ZERO_TENSOR; count]; stages];
    let mut head_imaginary = vec![vec![ZERO_TENSOR; count]; stages];
    let mut forward = vec![vec![vec![[Complex::ZERO; 3]; size]; wing_slots]; stages];
    let mut plasma = vec![ZERO_TENSOR; stages];
    let mut intraband = vec![vec![[Complex::ZERO; 3]; size]; stages];
    let mut states = vec![0_usize; stages];
    let mut dos = vec![0.0_f64; stages];
    let mut multiplet: f64 = 0.0;
    let mut kept = vec![0_usize; stages];
    let mut removed = vec![0_usize; stages];
    let add = |into: &mut [[Complex; 3]], from: &[[Complex; 3]]| {
        for (slot, value) in into.iter_mut().zip(from) {
            for a in 0..3 {
                slot[a] += value[a];
            }
        }
    };
    let add_tensor = |into: &mut [[f64; 3]; 3], from: &[[f64; 3]; 3]| {
        for a in 0..3 {
            for b in 0..3 {
                into[a][b] += from[a][b];
            }
        }
    };
    for record in &partial {
        for stage in 0..stages {
            for slot in 0..count {
                add_tensor(&mut head[stage][slot], &record.head[stage][slot]);
                add_tensor(
                    &mut head_imaginary[stage][slot],
                    &record.head_imaginary[stage][slot],
                );
            }
            for slot in 0..wing_slots {
                add(&mut forward[stage][slot], &record.wings[stage][slot]);
            }
            add_tensor(&mut plasma[stage], &record.plasma[stage]);
            add(&mut intraband[stage], &record.intraband[stage]);
            states[stage] += record.states[stage];
            dos[stage] += record.dos[stage];
            kept[stage] += record.kept[stage];
            removed[stage] += record.removed[stage];
        }
        multiplet = multiplet.max(record.multiplet);
    }
    drop(partial);
    for stage in 1..stages {
        let (done, rest) = head.split_at_mut(stage);
        for slot in 0..count {
            add_tensor(&mut rest[0][slot], &done[stage - 1][slot]);
        }
        let (done, rest) = head_imaginary.split_at_mut(stage);
        for slot in 0..count {
            add_tensor(&mut rest[0][slot], &done[stage - 1][slot]);
        }
        let (done, rest) = forward.split_at_mut(stage);
        for slot in 0..wing_slots {
            add(&mut rest[0][slot], &done[stage - 1][slot]);
        }
        let (done, rest) = plasma.split_at_mut(stage);
        add_tensor(&mut rest[0], &done[stage - 1]);
        let (done, rest) = intraband.split_at_mut(stage);
        add(&mut rest[0], &done[stage - 1]);
        states[stage] += states[stage - 1];
        dos[stage] += dos[stage - 1];
        kept[stage] += kept[stage - 1];
        removed[stage] += removed[stage - 1];
    }
    if let Some(stage) = (0..stages).find(|&s| kept[s] + removed[s] == 0) {
        return Err(invalid(
            "wannier.polarisation.bands",
            format!(
                "the first {} bands hold no transition between an occupied and an empty state: too few empty bands were computed",
                band_counts[stage]
            ),
        ));
    }

    let lookup: HashMap<[i32; 3], usize> = basis
        .vectors
        .iter()
        .enumerate()
        .map(|(index, g)| (*g, index))
        .collect();
    let mut opposite = Vec::with_capacity(size);
    for g in &basis.vectors {
        let Some(&index) = lookup.get(&[-g[0], -g[1], -g[2]]) else {
            return Err(numeric(
                "qemicore_wannier::head::ladder",
                format!("plane wave {g:?} of the q = 0 basis has no partner −G"),
            ));
        };
        opposite.push(index);
    }
    let cell_volume = bloch.cell().volume();
    let prefactor = 2.0 / (points as f64 * cell_volume);
    let mesh = bloch.mesh();
    let mut limits = Vec::with_capacity(stages);
    let mut odd_parts = Vec::with_capacity(stages);
    let mut completes = Vec::with_capacity(stages);
    let mut drudes = Vec::with_capacity(stages);
    for stage in 0..stages {
        let mut per_frequency = Vec::with_capacity(count);
        let mut odd_per_frequency = Vec::with_capacity(count);
        let mut complete_per_frequency = Vec::with_capacity(count);
        for slot in 0..count {
            let mut tensor = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    // The two halves, forward and reverse, are equal; the
                    // tensor is symmetrised against rounding.
                    tensor[a][b] = prefactor * (head[stage][slot][a][b] + head[stage][slot][b][a]);
                }
            }
            // Per part kept: H-type wings a_G − (a_{−G})* for the even parts,
            // D-type a_G + (a_{−G})* for the odd ones.
            let mut part_wings: Vec<Vec<[Complex; 3]>> = kept_parts
                .iter()
                .enumerate()
                .map(|(rank, &part)| {
                    let sums = &forward[stage][rank * count + slot];
                    (0..size)
                        .map(|g| {
                            if g == 0 {
                                [Complex::ZERO; 3]
                            } else if part < 2 {
                                std::array::from_fn(|a| {
                                    (sums[g][a] - sums[opposite[g]][a].conj()).scale(prefactor)
                                })
                            } else {
                                std::array::from_fn(|a| {
                                    (sums[g][a] + sums[opposite[g]][a].conj()).scale(prefactor)
                                })
                            }
                        })
                        .collect()
                })
                .collect();
            // The odd parts, measured against the larger of their two
            // halves: the relative departure from time-reversal symmetry,
            // whatever the frequency.
            let (mut scale, mut odd_largest) = (0.0_f64, 0.0_f64);
            for (rank, &part) in kept_parts.iter().enumerate() {
                if part < 2 {
                    continue;
                }
                let sums = &forward[stage][rank * count + slot];
                for g in 1..size {
                    for a in 0..3 {
                        scale = scale.max(sums[g][a].abs() * prefactor);
                        odd_largest = odd_largest.max(part_wings[rank][g][a].abs());
                    }
                }
            }
            odd_per_frequency.push(if odd_largest == 0.0 {
                0.0
            } else {
                odd_largest / scale
            });
            if complete {
                let mut imaginary = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        imaginary[a][b] = prefactor
                            * (head_imaginary[stage][slot][a][b]
                                + head_imaginary[stage][slot][b][a]);
                    }
                }
                let head: [[Complex; 3]; 3] = std::array::from_fn(|a| {
                    std::array::from_fn(|b| Complex::new(tensor[a][b], imaginary[a][b]))
                });
                let mut column = vec![[Complex::ZERO; 3]; size];
                let mut row = vec![[Complex::ZERO; 3]; size];
                for (rank, &part) in kept_parts.iter().enumerate() {
                    let turn = if part % 2 == 1 {
                        Complex::I
                    } else {
                        Complex::ONE
                    };
                    for g in 0..size {
                        for a in 0..3 {
                            column[g][a] += turn * part_wings[rank][g][a];
                            row[g][a] += turn * part_wings[rank][g][a].conj();
                        }
                    }
                }
                complete_per_frequency.push((head, column, row));
            }
            per_frequency.push(Limit {
                mesh,
                bands: band_counts[stage],
                cutoff: controls.cutoff,
                target: named
                    .iter()
                    .copied()
                    .filter(|&band| band < band_counts[stage])
                    .collect(),
                cell_volume,
                velocities,
                vectors: basis.vectors.clone(),
                squares: basis.squares.clone(),
                head: tensor,
                wings: part_wings.swap_remove(0),
                kept: kept[stage],
                removed: removed[stage],
            });
        }
        let four_pi = 4.0 * std::f64::consts::PI;
        drudes.push(Drude {
            plasma: std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    four_pi * prefactor * 0.5 * (plasma[stage][a][b] + plasma[stage][b][a])
                })
            }),
            principal: [0.0; 3],
            intraband: intraband[stage]
                .iter()
                .map(|wing| std::array::from_fn(|a| wing[a].scale(prefactor)))
                .collect(),
            states: states[stage],
            density_of_states: prefactor * dos[stage],
            multiplet_velocity: multiplet,
            velocities,
        });
        limits.push(per_frequency);
        odd_parts.push(odd_per_frequency);
        completes.push(complete_per_frequency);
    }
    Ok(Raw {
        limits,
        odd: odd_parts,
        complete: completes,
        drude: drudes,
    })
}
