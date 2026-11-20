//! Direct Ewald sums for explicit point charges. The crystal's periodic flags
//! select the boundary: three periodic axes give the 3D sum with conducting
//! (tin-foil) outer boundary, exactly two give the 2D sum with vacuum on both
//! sides of the periodic plane (the private `slab` module), exactly one gives
//! the 1D sum with vacuum all around the periodic axis (the private `wire`
//! module). Isolated cells are refused. No electronic energy. The bulk sum
//! carries a rigorous bound on the energy its two cutoffs omit (the `bound`
//! module); the slab and wire sums carry none, and floating-point error is not
//! bounded for any of them.
//!
//! The 3D energy is the real erfc sum + reciprocal structure-factor sum -
//! Gaussian self energy, plus an explicitly selected uniform-background correction.
//! For the background convention see the Ewald appendix of
//! <https://doi.org/10.1103/PhysRevC.85.015807>; boundary dependence is discussed
//! in <https://arxiv.org/abs/1709.07753>.
use crate::{Crystal, Lattice, crystal::admit, lattice::invalid};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Charge, Energy, Length},
};
use qemicore_tensor::{
    dual::Real,
    reduce::{self, SlotAccumulator},
    special::erfc,
};
use serde::Serialize;
use std::f64::consts::{PI, TAU};

mod bound;
mod slab;
mod wire;

pub use bound::{BOUND_METHOD, TruncationBound};
pub use wire::{
    KERNEL_ARGUMENT_MAX as WIRE_KERNEL_ARGUMENT_MAX,
    KERNEL_ARGUMENT_MIN as WIRE_KERNEL_ARGUMENT_MIN,
};

const SCHEMA: &str = "ewald/0.1";
// Slab documents carry a different boundary and no stress block. Bulk documents
// keep `ewald/0.1`, so their serialization and identities are unchanged.
const SLAB_SCHEMA: &str = "ewald/0.2";
// Wire documents have the slab's shape under a third boundary, whose reciprocal
// component is a one-dimensional mode sum plus a logarithmic line term.
const WIRE_SCHEMA: &str = "ewald/0.3";

/// Outer boundary convention. It follows from the crystal's periodic flags
/// alone and is never inferred from vacuum, geometry or charges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Three periodic axes: conducting (tin-foil) outer boundary, no surface term.
    Bulk,
    /// Exactly two periodic axes: an isolated slab with vacuum on both sides
    /// along the normal of the periodic plane.
    Slab,
    /// Exactly one periodic axis: an isolated wire with vacuum in every
    /// direction across the periodic axis.
    Wire,
}

impl Boundary {
    /// Identifier written to the result document's `boundary` field.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bulk => "3d_tin_foil",
            Self::Slab => "2d_vacuum",
            Self::Wire => "1d_vacuum",
        }
    }
    /// Native document schema emitted for this boundary.
    #[must_use]
    pub fn schema(self) -> &'static str {
        match self {
            Self::Bulk => SCHEMA,
            Self::Slab => SLAB_SCHEMA,
            Self::Wire => WIRE_SCHEMA,
        }
    }
}

/// Boundary convention that [`compute`] applies for these periodic flags.
///
/// # Errors
/// Refuses a cell without a periodic axis: isolated sums are not implemented.
pub fn boundary(periodic: [bool; 3]) -> Result<Boundary> {
    match periodic.into_iter().filter(|&axis| axis).count() {
        3 => Ok(Boundary::Bulk),
        2 => Ok(Boundary::Slab),
        1 => Ok(Boundary::Wire),
        _ => Err(unsupported(
            "only fully periodic 3D tin-foil sums, 2D vacuum (slab) sums with exactly two periodic axes and 1D vacuum (wire) sums with exactly one are implemented; isolated cells (no periodic axis) are refused",
        )),
    }
}

/// Version of the native fixed-fractional cell-strain derivative.
pub const STRESS_ALGORITHM: &str = "native-ewald-strain-v1";
/// Positive energy derivative per volume; pressure is minus one third its trace.
pub const STRESS_CONVENTION: &str = "positive_dE_dstrain_over_volume_fixed_fractional";
const SYMMETRIC: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Configurational stress of the truncated point-charge sum, not electronic or
/// kinetic stress. For Cartesian F = I + strain, lattice vectors transform by
/// F, fractional sites/charges/screening width stay fixed, and sigma = dE/dF / V.
/// The derivative holds only away from real/reciprocal cutoff crossings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Stress {
    /// Versioned analytic derivative implementation.
    pub algorithm: &'static str,
    /// Explicit sign and held-coordinate convention.
    pub convention: &'static str,
    /// Symmetric Cartesian tensor, in Hartree/Bohr cubed.
    pub tensor_hartree_per_bohr3: [[f64; 3]; 3],
    /// Configurational pressure = -trace(tensor)/3, without a kinetic term.
    pub pressure_hartree_per_bohr3: f64,
}

/// Treatment of net cell charge; never inferred from atomic numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChargePolicy {
    /// Require exactly zero charge under the common deterministic sum.
    RequireNeutral,
    /// Add a uniform compensating charge, including its energy correction.
    UniformBackground,
}

/// Explicit finite-sum controls. Increasing both cutoffs tests convergence;
/// neither a cutoff nor its Gaussian damping factor is a bound on energy error.
/// For the bulk boundary [`truncation_bound`] supplies one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Settings {
    /// `1/alpha` in the screening kernel erfc(alpha*r); 1e-6..=1e6 Bohr.
    #[serde(rename = "screening_length_bohr")]
    pub screening_length: Length,
    /// Spherical real-space pair-distance cutoff; 1e-6..=1e6 Bohr.
    #[serde(rename = "real_cutoff_bohr")]
    pub real_cutoff: Length,
    /// Reciprocal sphere `|G|²/2 <= cutoff`; positive, at most 1e12 Hartree. A
    /// wire also requires `(|G| * screening_length / 2)² <= 700` for every
    /// included wavevector and `(pi * screening_length / period)² >= 1e-12`.
    #[serde(rename = "reciprocal_cutoff_hartree")]
    pub reciprocal_cutoff: Energy,
    /// Neutrality or explicit compensating-background choice. A slab or wire
    /// accepts `RequireNeutral` only.
    pub charge_policy: ChargePolicy,
    /// Ceiling on unordered atom-pair / real-image box trials, including self.
    pub max_real_trials: u64,
    /// Ceiling on reciprocal-box / site pairs (structure and force passes). For
    /// a slab or wire: reciprocal-box / unordered site-pair trials, including self.
    pub max_reciprocal_trials: u64,
}

/// Energy decomposition in Hartree, including the truncated total.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Components {
    /// Real-space erfc pair energy.
    pub real: Energy,
    /// Reciprocal structure-factor energy (both signs of G are summed). For a
    /// slab: the in-plane reciprocal sum plus the zero-wavevector planar term.
    /// For a wire: the axial reciprocal sum plus the zero-wavevector line term.
    pub reciprocal: Energy,
    /// Negative Gaussian self correction.
    pub self_correction: Energy,
    /// Uniform-background correction, zero for a neutral cell and for every
    /// slab and wire.
    pub background: Energy,
    /// Deterministically combined truncated total.
    pub total: Energy,
}

/// Deterministic work counts, retained even if few box candidates pass a cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Work {
    /// Unordered site-pair / real-image candidate count.
    pub real_trials: u64,
    /// Reciprocal-box / site candidate count; for a slab or wire,
    /// reciprocal-box / unordered site-pair candidate count.
    pub reciprocal_trials: u64,
    /// Included real-space terms; self images carry half weight in the energy.
    pub real_terms: u64,
    /// Included nonzero reciprocal vectors, counting both signs.
    pub reciprocal_vectors: u64,
}

/// Completed finite sum. Output storage becomes caller-owned after temporary
/// reservations release. Electronic forces/stress are not supplied, and cutoff
/// convergence is bounded for the bulk energy only ([`Calculation::truncation_bound`]).
/// The force is minus the derivative with respect to Cartesian
/// site positions, away from cutoff crossings, at fixed cell and parameters.
#[derive(Debug, PartialEq)]
pub struct Calculation {
    boundary: Boundary,
    crystal_hash: String,
    charges: Vec<Charge>,
    settings: Settings,
    components: Components,
    forces: Vec<[f64; 3]>,
    stress: Option<Stress>,
    work: Work,
    // Not part of the result document: bulk `ewald/0.1`, slab `ewald/0.2` and
    // wire `ewald/0.3` serialization and identities are unchanged by it. The
    // error side is the reason this sum carries no bound.
    truncation_bound: Result<TruncationBound, &'static str>,
}

#[derive(Serialize)]
struct Document<'a> {
    schema: &'static str,
    boundary: &'static str,
    crystal_hash: &'a str,
    charges_e: &'a [Charge],
    settings: Settings,
    components_hartree: Components,
    forces_hartree_per_bohr: &'a [[f64; 3]],
    #[serde(skip_serializing_if = "Option::is_none")]
    stress: Option<Stress>,
    work: Work,
}

impl Calculation {
    /// Boundary convention this sum was evaluated under.
    #[must_use]
    pub fn boundary(&self) -> Boundary {
        self.boundary
    }
    /// Truncated energy components, in Hartree.
    #[must_use]
    pub fn components(&self) -> Components {
        self.components
    }
    /// Cartesian point-charge forces, in Hartree/Bohr, in input site order.
    #[must_use]
    pub fn forces(&self) -> &[[f64; 3]] {
        &self.forces
    }
    /// Analytic fixed-fractional cell derivative, with explicit sign convention.
    /// `None` for a slab or wire: no cell derivative is implemented for those
    /// boundaries.
    #[must_use]
    pub fn stress(&self) -> Option<Stress> {
        self.stress
    }
    /// Complete search-work and retained-term counts.
    #[must_use]
    pub fn work(&self) -> Work {
        self.work
    }
    /// Rigorous bound on the energy omitted by the two cutoffs, in exact
    /// arithmetic; the same value [`truncation_bound`] returns for these inputs.
    /// `None` for a slab or wire, for which no bound is derived, and for a bulk
    /// cell whose bound is refused; [`Calculation::truncation_bound_refusal`]
    /// then says which. Never part of [`Calculation::to_json`] or
    /// [`Calculation::content_hash`]. It does not cover rounding of the retained
    /// sums, forces or stress.
    #[must_use]
    pub fn truncation_bound(&self) -> Option<TruncationBound> {
        self.truncation_bound.ok()
    }
    /// Why this sum carries no truncation bound: the slab or wire boundary, for
    /// which none is derived, or the refusal of a bulk cell (conditioning, a real
    /// cutoff far below the cell size, or a bound that is not representable).
    /// It is the text with which [`truncation_bound`] refuses the same inputs.
    /// `None` exactly when [`Calculation::truncation_bound`] is `Some`.
    #[must_use]
    pub fn truncation_bound_refusal(&self) -> Option<&'static str> {
        self.truncation_bound.err()
    }
    /// Versioned result with explicit inputs and boundary convention. The source
    /// crystal is identified by hash, not embedded in this document.
    ///
    /// # Errors
    /// Propagates cancellation, memory admission and serialization errors.
    pub fn to_json(&self, ctx: &Ctx) -> Result<String> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.charges.len(), 2048)?;
        let out = serde_json::to_string(&self.document())
            .map_err(|e| invalid("ewald", &e.to_string()))?;
        ctx.check_cancelled()?;
        Ok(out)
    }
    /// Canonical identity, including source crystal, charges, controls and result.
    ///
    /// # Errors
    /// Propagates cancellation, memory admission and canonicalization errors.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.charges.len(), 2048)?;
        let hash = content_hash(&self.document(), self.boundary.schema())?;
        ctx.check_cancelled()?;
        Ok(hash)
    }
    fn document(&self) -> Document<'_> {
        Document {
            schema: self.boundary.schema(),
            boundary: self.boundary.as_str(),
            crystal_hash: &self.crystal_hash,
            charges_e: &self.charges,
            settings: self.settings,
            components_hartree: self.components,
            forces_hartree_per_bohr: &self.forces,
            stress: self.stress,
            work: self.work,
        }
    }
}

/// Compute native point-charge energy and forces using spherical cutoffs: the
/// bulk sum with stress for three periodic axes, the slab sum without stress for
/// exactly two and the wire sum without stress for exactly one (see
/// [`boundary`]). For a slab the reciprocal cutoff bounds the two-dimensional
/// reciprocal lattice of the periodic vectors, and the third lattice vector only
/// locates sites along the open direction. For a wire it bounds the wavevectors
/// `2 pi m / period` along the one periodic vector, and the other two lattice
/// vectors only locate sites.
/// Charges are explicit signed elementary-charge values, not nuclear defaults.
/// All finite sums use fixed index order and the shared reduction primitives.
///
/// # Errors
/// Requires at least one periodic axis, one finite charge of magnitude
/// <=1e6 per site, valid controls and the selected neutrality convention; a slab
/// or wire requires `RequireNeutral` and exactly zero net charge. A wire also
/// refuses a screening length and reciprocal cutoff that put an included
/// wavevector outside the validated range of its reciprocal kernel. Refuses pair
/// distances below 1e-12 Bohr, unsupported search bounds/work, nonfinite results,
/// memory exhaustion or cancellation. A failure never returns a partial sum.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::{Charge, Energy, Length}};
/// use qemicore_pbc::{poscar, ewald::{self, Settings, ChargePolicy}};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let c = poscar::parse(&ctx,"salt\n1\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n",[true;3])?;
/// let result = ewald::compute(&ctx,&c,&[Charge::elementary(1.),Charge::elementary(-1.)],Settings {
///     screening_length:Length::bohr(2.),real_cutoff:Length::bohr(12.),
///     reciprocal_cutoff:Energy::hartree(12.),charge_policy:ChargePolicy::RequireNeutral,
///     max_real_trials:1_000_000,max_reciprocal_trials:1_000_000,
/// })?;
/// assert!(result.components().total.as_hartree() < 0.);
/// # Ok(())
/// # }
/// ```
pub fn compute(
    ctx: &Ctx,
    crystal: &Crystal,
    charges: &[Charge],
    settings: Settings,
) -> Result<Calculation> {
    ctx.check_cancelled()?;
    work_plan(ctx, crystal, charges, settings)?;
    match boundary(crystal.periodic())? {
        Boundary::Slab => return slab::compute(ctx, crystal, charges, settings),
        Boundary::Wire => return wire::compute(ctx, crystal, charges, settings),
        Boundary::Bulk => {}
    }
    let (real_bounds, reciprocal_bounds, mut work) = search(crystal, settings)?;
    let _memory = admit(ctx, charges.len(), 512)?;
    let crystal_hash = crystal.content_hash(ctx)?.to_string();
    let mut positions = Vec::with_capacity(charges.len());
    let mut q = Vec::with_capacity(charges.len());
    let mut q2 = Vec::with_capacity(charges.len());
    for (site, charge) in crystal.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        positions.push(Lattice::wrap(site.fractional, [true; 3])?);
        q.push(charge.as_elementary());
        q2.push(charge.as_elementary() * charge.as_elementary());
    }
    let total_charge = reduce::sum(&q);
    if settings.charge_policy == ChargePolicy::RequireNeutral && total_charge != 0.0 {
        return Err(invalid(
            "ewald.charges",
            "net charge must be exactly zero; select uniform_background explicitly otherwise",
        ));
    }
    let mut force = SlotAccumulator::new(3 * charges.len());
    // Six fixed slots preserve symmetric entries bitwise. This constant-sized
    // scratch and output fit the existing admission's fixed 4 KiB allowance.
    let mut strain = SlotAccumulator::new(6);
    let real = real_sum(
        ctx,
        crystal.lattice(),
        &positions,
        &q,
        settings,
        real_bounds,
        &mut force,
        &mut strain,
        &mut work,
    )?;
    let reciprocal = reciprocal_sum(
        ctx,
        crystal.lattice(),
        &positions,
        &q,
        settings,
        reciprocal_bounds,
        &mut force,
        &mut strain,
        &mut work,
    )?;
    let s = settings.screening_length.as_bohr();
    let self_energy = -reduce::sum(&q2) / (s * PI.sqrt());
    let background = if settings.charge_policy == ChargePolicy::UniformBackground {
        -PI * total_charge * total_charge * s * s / (2.0 * crystal.lattice().volume_bohr3())
    } else {
        0.0
    };
    let total = reduce::sum(&[real, reciprocal, self_energy, background]);
    let stress = assemble_stress(strain, background, crystal.lattice().volume_bohr3())?;
    // A refused bound leaves the sum itself valid and is kept as its reason;
    // only cancellation propagates.
    let magnitude = bound::magnitude(ctx, q.iter().copied())?;
    let truncation_bound = bound::evaluate(crystal.lattice(), magnitude, settings);
    if ![real, reciprocal, self_energy, background, total]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(invalid("ewald.arithmetic", "nonfinite energy"));
    }
    let mut forces = Vec::with_capacity(charges.len());
    for f in force.as_slice().chunks_exact(3) {
        ctx.check_cancelled()?;
        if !f.iter().all(|x| x.is_finite()) {
            return Err(invalid("ewald.arithmetic", "nonfinite force"));
        }
        forces.push([f[0], f[1], f[2]]);
    }
    Ok(Calculation {
        boundary: Boundary::Bulk,
        crystal_hash,
        charges: charges.to_vec(),
        settings,
        components: Components {
            real: Energy::hartree(real),
            reciprocal: Energy::hartree(reciprocal),
            self_correction: Energy::hartree(self_energy),
            background: Energy::hartree(background),
            total: Energy::hartree(total),
        },
        forces,
        stress: Some(stress),
        work,
        truncation_bound,
    })
}

/// Rigorous upper bound on the magnitude of the energy that the real and
/// reciprocal cutoffs of the bulk sum omit, for the same inputs [`compute`]
/// takes, without evaluating either sum. With every omitted term taken in exact
/// arithmetic, `|E(cutoffs) - E(no cutoffs)| <= total` at the given screening
/// length, where `E(no cutoffs)` is the 3D tin-foil energy under the selected
/// charge policy. Rounding of the retained terms is not covered, nor are forces
/// or stress. The bound uses the sum of charge magnitudes in place of the
/// structure factor and a whole-cell comparison of each lattice sum with an
/// integral, so it is loose, by a factor that grows with the cell diagonal
/// relative to the screening length; it is a certificate, not an estimate.
///
/// # Errors
/// Propagates every refusal of [`work_plan`]. Refuses the slab and the wire
/// boundary by name: no bound is derived for either. Refuses a bulk cell whose conditioning, or whose
/// real cutoff relative to the cell size, leaves the cutoff classification of
/// lattice points unresolved to the 1e-6 radius margin, and a bound that is not
/// representable.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::{Charge, Energy, Length}};
/// use qemicore_pbc::{poscar, ewald::{self, Settings, ChargePolicy}};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let c = poscar::parse(&ctx,"salt\n1\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n",[true;3])?;
/// let q = [Charge::elementary(1.),Charge::elementary(-1.)];
/// let s = Settings {
///     screening_length:Length::bohr(2.),real_cutoff:Length::bohr(12.),
///     reciprocal_cutoff:Energy::hartree(12.),charge_policy:ChargePolicy::RequireNeutral,
///     max_real_trials:1_000_000,max_reciprocal_trials:1_000_000,
/// };
/// let bound = ewald::truncation_bound(&ctx,&c,&q,s)?;
/// assert!(bound.total.as_hartree() < 1e-9);
/// assert_eq!(ewald::compute(&ctx,&c,&q,s)?.truncation_bound(), Some(bound));
/// # Ok(())
/// # }
/// ```
pub fn truncation_bound(
    ctx: &Ctx,
    crystal: &Crystal,
    charges: &[Charge],
    settings: Settings,
) -> Result<TruncationBound> {
    ctx.check_cancelled()?;
    work_plan(ctx, crystal, charges, settings)?;
    match boundary(crystal.periodic())? {
        Boundary::Slab => return Err(bound::slab_refusal()),
        Boundary::Wire => return Err(unsupported(wire::BOUND_REFUSAL)),
        Boundary::Bulk => {}
    }
    // Fixed-size scratch only: the shared small-allocation allowance.
    let _memory = admit(ctx, 0, 0)?;
    let magnitude = bound::magnitude(ctx, charges.iter().copied().map(Charge::as_elementary))?;
    bound::evaluate(crystal.lattice(), magnitude, settings).map_err(unsupported)
}

fn assemble_stress(mut strain: SlotAccumulator, background: f64, volume: f64) -> Result<Stress> {
    // At fixed width the Gaussian self energy is cell independent, whereas
    // E_background is proportional to 1/V and contributes -E_background I.
    for axis in 0..3 {
        strain.add(axis, -background);
    }
    let mut tensor = [[0.; 3]; 3];
    for (slot, (i, j)) in SYMMETRIC.into_iter().enumerate() {
        let value = strain.as_slice()[slot] / volume;
        if !value.is_finite() {
            return Err(invalid("ewald.arithmetic", "nonfinite stress"));
        }
        tensor[i][j] = value;
        tensor[j][i] = value;
    }
    let pressure = -reduce::sum(&[tensor[0][0], tensor[1][1], tensor[2][2]]) / 3.;
    if !pressure.is_finite() {
        return Err(invalid("ewald.arithmetic", "nonfinite pressure"));
    }
    Ok(Stress {
        algorithm: STRESS_ALGORITHM,
        convention: STRESS_CONVENTION,
        tensor_hartree_per_bohr3: tensor,
        pressure_hartree_per_bohr3: pressure,
    })
}

/// Validate inputs and bound candidate work without evaluating either Ewald sum.
/// Included-term counts are zero until execution. This does not certify cutoff
/// convergence or rule out colliding sites (checked during real-space execution).
///
/// # Errors
/// Propagates input, neutrality, wrapping, work-ceiling, cancellation and memory
/// failures using the same checks as [`compute`].
pub fn work_plan(ctx: &Ctx, c: &Crystal, charges: &[Charge], s: Settings) -> Result<Work> {
    ctx.check_cancelled()?;
    match validate(ctx, c, charges, s)? {
        Boundary::Slab => return slab::work_plan(ctx, c, charges, s),
        Boundary::Wire => return wire::work_plan(ctx, c, charges, s),
        Boundary::Bulk => {}
    }
    let _memory = admit(ctx, charges.len(), 64)?;
    let mut q = Vec::with_capacity(charges.len());
    for (site, charge) in c.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        Lattice::wrap(site.fractional, [true; 3])?;
        q.push(charge.as_elementary());
    }
    if s.charge_policy == ChargePolicy::RequireNeutral && reduce::sum(&q) != 0. {
        return Err(invalid(
            "ewald.charges",
            "net charge must be exactly zero; select uniform_background explicitly otherwise",
        ));
    }
    Ok(search(c, s)?.2)
}

// Checks shared by every boundary; the periodicity refusal comes first.
fn validate(ctx: &Ctx, c: &Crystal, q: &[Charge], s: Settings) -> Result<Boundary> {
    let boundary = boundary(c.periodic())?;
    if q.len() != c.sites().len() {
        return Err(invalid(
            "ewald.charges",
            "one charge per crystal site is required",
        ));
    }
    for charge in q {
        ctx.check_cancelled()?;
        if !charge.as_elementary().is_finite() || charge.as_elementary().abs() > 1e6 {
            return Err(invalid(
                "ewald.charges",
                "finite charges of magnitude at most 1e6 elementary charges required",
            ));
        }
    }
    if !(1e-6..=1e6).contains(&s.screening_length.as_bohr())
        || !(1e-6..=1e6).contains(&s.real_cutoff.as_bohr())
    {
        return Err(invalid(
            "ewald.lengths",
            "screening length and real cutoff must be in 1e-6..=1e6 Bohr",
        ));
    }
    let e = s.reciprocal_cutoff.as_hartree();
    if !e.is_finite()
        || e <= 0.0
        || e > 1e12
        || s.max_real_trials == 0
        || s.max_reciprocal_trials == 0
    {
        return Err(invalid(
            "ewald.controls",
            "positive work ceilings and reciprocal cutoff in (0,1e12] Hartree required",
        ));
    }
    Ok(boundary)
}

fn search(c: &Crystal, s: Settings) -> Result<([i32; 3], [i32; 3], Work)> {
    let mut real = [0; 3];
    let mut reciprocal = [0; 3];
    let a = c.lattice().vectors_bohr();
    let b = c.lattice().reciprocal_vectors();
    for i in 0..3 {
        // Wrapped differences lie in (-1,1); duality bounds every real image
        // passing the distance sphere, even when a skew basis needs cancellation.
        real[i] = bound(norm(b[i]) / TAU * s.real_cutoff.as_bohr() + 1.0)?;
        reciprocal[i] = bound(norm(a[i]) / TAU * (2.0 * s.reciprocal_cutoff.as_hartree()).sqrt())?;
    }
    let n = c.sites().len() as u64;
    let pairs = n
        .checked_add(1)
        .and_then(|p| p.checked_mul(n))
        .map(|p| p / 2)
        .ok_or_else(|| unsupported("site pair count overflow"))?;
    let real_trials = volume(real)?
        .checked_mul(pairs)
        .ok_or_else(|| unsupported("real work overflow"))?;
    let reciprocal_trials = volume(reciprocal)?
        .checked_mul(n)
        .ok_or_else(|| unsupported("reciprocal work overflow"))?;
    if real_trials > s.max_real_trials || reciprocal_trials > s.max_reciprocal_trials {
        return Err(unsupported(
            "candidate work exceeds explicit real or reciprocal trial ceiling",
        ));
    }
    Ok((
        real,
        reciprocal,
        Work {
            real_trials,
            reciprocal_trials,
            real_terms: 0,
            reciprocal_vectors: 0,
        },
    ))
}

#[allow(clippy::too_many_arguments)] // Shared admitted workspaces and explicit finite-sum controls.
fn real_sum(
    ctx: &Ctx,
    cell: &Lattice,
    p: &[[f64; 3]],
    q: &[f64],
    s: Settings,
    b: [i32; 3],
    force: &mut SlotAccumulator,
    strain: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut trial = 0_usize;
    for i in 0..q.len() {
        for j in i..q.len() {
            let delta: [f64; 3] = std::array::from_fn(|k| p[i][k] - p[j][k]);
            for x in -b[0]..=b[0] {
                for y in -b[1]..=b[1] {
                    for z in -b[2]..=b[2] {
                        ctx.check_cancelled()?;
                        let slot = trial % 256;
                        trial = (trial + 1) % 256;
                        if i == j && [x, y, z] == [0; 3] {
                            continue;
                        }
                        let n = [x, y, z];
                        let r =
                            cell.cartesian(std::array::from_fn(|k| delta[k] + f64::from(n[k])))?;
                        let r = [r.x, r.y, r.z];
                        let distance = norm(r);
                        if distance > s.real_cutoff.as_bohr() {
                            continue;
                        }
                        if distance < 1e-12 {
                            return Err(invalid(
                                "ewald.sites",
                                "coincident or unresolved periodic sites (distance below 1e-12 Bohr)",
                            ));
                        }
                        let (potential, radial_force) =
                            screened_radial(distance, s.screening_length.as_bohr());
                        let pair = q[i] * q[j];
                        energy.add(
                            slot,
                            if i == j {
                                0.5 * pair * potential
                            } else {
                                pair * potential
                            },
                        );
                        work.real_terms += 1;
                        let weight = if i == j { 0.5 * pair } else { pair };
                        for (slot, value) in
                            real_strain(r, weight, radial_force).into_iter().enumerate()
                        {
                            strain.add(slot, value);
                        }
                        if i != j {
                            let scale = pair * radial_force;
                            for (axis, rv) in r.into_iter().enumerate() {
                                force.add(3 * i + axis, scale * rv);
                                force.add(3 * j + axis, -scale * rv);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(energy.total())
}

#[allow(clippy::too_many_arguments)] // Reuse admitted storage; no per-mode field allocations.
fn reciprocal_sum(
    ctx: &Ctx,
    cell: &Lattice,
    p: &[[f64; 3]],
    q: &[f64],
    s: Settings,
    b: [i32; 3],
    force: &mut SlotAccumulator,
    strain: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut cosines = vec![0.; q.len()];
    let mut sines = vec![0.; q.len()];
    let vectors = cell.reciprocal_vectors();
    for x in -b[0]..=b[0] {
        for y in -b[1]..=b[1] {
            for z in -b[2]..=b[2] {
                ctx.check_cancelled()?;
                if [x, y, z] == [0; 3] {
                    continue;
                }
                let n = [x, y, z].map(f64::from);
                let g: [f64; 3] = std::array::from_fn(|i| dot(n, vectors.map(|v| v[i])));
                let g2 = dot(g, g);
                if g2 > 2.0 * s.reciprocal_cutoff.as_hartree() {
                    continue;
                }
                if g2 == 0.0 {
                    return Err(invalid(
                        "ewald.reciprocal",
                        "unresolved nonzero reciprocal vector",
                    ));
                }
                let scale = 2.0 * PI / cell.volume_bohr3()
                    * (-0.25 * g2 * s.screening_length.as_bohr().powi(2)).exp()
                    / g2;
                for i in 0..q.len() {
                    ctx.check_cancelled()?;
                    let (sin, cos) = (TAU * dot(n, p[i]).rem_euclid(1.0)).sin_cos();
                    cosines[i] = q[i] * cos;
                    sines[i] = q[i] * sin;
                }
                let c = reduce::sum(&cosines);
                let t = reduce::sum(&sines);
                #[allow(clippy::cast_possible_truncation)] // Remainder fits usize on every target.
                energy.add(
                    (work.reciprocal_vectors % 256) as usize,
                    scale * (c * c + t * t),
                );
                work.reciprocal_vectors += 1;
                for (slot, value) in
                    reciprocal_strain(g, g2, s.screening_length.as_bohr(), scale * (c * c + t * t))
                        .into_iter()
                        .enumerate()
                {
                    strain.add(slot, value);
                }
                for i in 0..q.len() {
                    ctx.check_cancelled()?;
                    let factor = 2.0 * scale * (c * sines[i] - t * cosines[i]);
                    for (axis, gv) in g.into_iter().enumerate() {
                        force.add(3 * i + axis, factor * gv);
                    }
                }
            }
        }
    }
    Ok(energy.total())
}

// Scalar-generic radial kernel; force coefficient multiplies the displacement.
// The distance/cutoff decisions and periodic image assembly belong to the driver.
fn screened_radial<R: Real>(distance: R, width: R) -> (R, R) {
    let u = distance / width;
    let screened = erfc(u);
    let force = (screened + R::from_f64(2.0 / PI.sqrt()) * u * (-u * u).exp())
        / (distance * distance * distance);
    (screened / distance, force)
}

// Direct differentiation of the existing finite sums, including periodic self
// images. r -> F r; G -> F^{-T} G; phases 2 pi n.f are invariant. The reciprocal
// factor is exp(-width^2 G^2/4)/(V G^2). A force-only site virial would omit its
// explicit cell dependence (see https://arxiv.org/abs/2309.05427).
fn real_strain<R: Real>(r: [R; 3], pair: R, radial_force: R) -> [R; 6] {
    SYMMETRIC.map(|(i, j)| -pair * radial_force * r[i] * r[j])
}

fn reciprocal_strain<R: Real>(g: [R; 3], g2: R, width: R, energy: R) -> [R; 6] {
    let radial = R::from_f64(2.) / g2 + width * width * R::from_f64(0.5);
    SYMMETRIC.map(|(i, j)| energy * (radial * g[i] * g[j] - if i == j { R::ONE } else { R::ZERO }))
}

fn bound(x: f64) -> Result<i32> {
    let x = x.ceil();
    if !x.is_finite() || !(0.0..=1_000_000.0).contains(&x) {
        return Err(unsupported("integer image bounds exceed 1000000"));
    }
    #[allow(clippy::cast_possible_truncation)] // Checked nonnegative integer bound.
    Ok(x as i32)
}
fn volume(b: [i32; 3]) -> Result<u64> {
    b.into_iter()
        .try_fold(1_u64, |v, n| {
            v.checked_mul((2 * i64::from(n) + 1).unsigned_abs())
        })
        .ok_or_else(|| unsupported("image box size overflow"))
}
fn norm(v: [f64; 3]) -> f64 {
    v.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native Ewald: {message}"),
        hint: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn screened_force_coefficient_matches_native_dual_derivative() {
        for r in [0.1, 0.7, 1.05, 2., 5., 10.] {
            let (value, force) = screened_radial(r, 0.7);
            let (dual, _) = screened_radial(Dual::variable(r), Dual::constant(0.7));
            assert_eq!(dual.value.to_bits(), value.to_bits());
            let expected = -r * force;
            assert!((dual.derivative - expected).abs() <= 2e-12 * expected.abs().max(1e-100));
        }
    }

    #[test]
    fn strain_kernels_match_dual_deformation_of_pair_and_reciprocal_energy() {
        let r = [0.7, -1.2, 2.1];
        let g = [1.3, -0.4, 0.9];
        let width = 1.1;
        let pair = -0.7;
        let (_, radial) = screened_radial(norm(r), width);
        let real = real_strain(r, pair, radial);
        let g2 = dot(g, g);
        let energy = (-0.25 * g2 * width * width).exp() / g2;
        let reciprocal = reciprocal_strain(g, g2, width, energy);
        for (slot, (i, j)) in SYMMETRIC.into_iter().enumerate() {
            let strain = Dual::variable(0.);
            let mut rd = r.map(Dual::constant);
            rd[i] += strain * Dual::constant(r[j]);
            let distance = (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt();
            let value = Dual::constant(pair) * screened_radial(distance, Dual::constant(width)).0;
            assert!((real[slot] - value.derivative).abs() < 1e-13);
            // Exact inverse transpose for F = I + h e_i e_j^T; determinant
            // 1 + h delta_ij. Fractional structure factors stay fixed.
            let det = if i == j {
                Dual::constant(1.) + strain
            } else {
                Dual::constant(1.)
            };
            let mut gd = g.map(Dual::constant);
            gd[j] -= strain * Dual::constant(g[i]) / det;
            let g2 = gd[0] * gd[0] + gd[1] * gd[1] + gd[2] * gd[2];
            let value = (Dual::constant(-0.25 * width * width) * g2).exp() / g2 / det;
            assert!((reciprocal[slot] - value.derivative).abs() < 1e-13);
            let dual = reciprocal_strain(
                g.map(Dual::constant),
                Dual::constant(dot(g, g)),
                Dual::constant(width),
                Dual::constant(energy),
            );
            assert_eq!(dual[slot].value.to_bits(), reciprocal[slot].to_bits());
        }
    }

    #[test]
    fn large_result_metadata_is_admitted_before_serialization() {
        let zero = Energy::hartree(0.);
        // A private record fixture isolates serialization admission from the
        // much larger O(N²) physics test; it is not a computed energy reference.
        let result = Calculation {
            boundary: Boundary::Bulk,
            crystal_hash: "serialization-fixture".into(),
            charges: vec![Charge::elementary(0.); 1200],
            settings: Settings {
                screening_length: Length::bohr(1.),
                real_cutoff: Length::bohr(1.),
                reciprocal_cutoff: Energy::hartree(1.),
                charge_policy: ChargePolicy::RequireNeutral,
                max_real_trials: 1,
                max_reciprocal_trials: 1,
            },
            components: Components {
                real: zero,
                reciprocal: zero,
                self_correction: zero,
                background: zero,
                total: zero,
            },
            forces: vec![[0.; 3]; 1200],
            stress: Some(Stress {
                algorithm: STRESS_ALGORITHM,
                convention: STRESS_CONVENTION,
                tensor_hartree_per_bohr3: [[0.; 3]; 3],
                pressure_hartree_per_bohr3: 0.,
            }),
            work: Work {
                real_trials: 0,
                reciprocal_trials: 0,
                real_terms: 0,
                reciprocal_vectors: 0,
            },
            truncation_bound: Err("fixture: no bound evaluated"),
        };
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(result.to_json(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(
            result.content_hash(&ctx).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
