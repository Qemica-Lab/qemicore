//! The ideal-conductor surface (`ε → ∞`) and its σ-profile: the quantum
//! chemistry a COSMO-RS, COSMO-SAC or CPCM-X calculation starts from.
//!
//! # The conductor limit
//!
//! COSMO-RS-type models do not use a dielectric continuum at all. They take
//! the screening charges a *perfect conductor* would carry on the solute's
//! surface, `S q* = −V`, after an SCF converged in that conductor, and do the
//! solvent's statistical thermodynamics themselves from the distribution of
//! the surface charge density. The quantum-chemical deliverable is therefore
//! the converged conductor surface: segment positions, areas and charges, and
//! the cavity's area and volume.
//!
//! [`crate::cpcm`] takes a finite dielectric constant. The conductor limit is
//! reached exactly, not approximately, at [`CONDUCTOR_EPSILON`]: at
//! `ε = 10²⁰` both scaling functions round to `1.0` in double precision
//! (`10²⁰ − 1` and `10²⁰ + ½` are `10²⁰`), so [`settings`] builds C-PCM
//! whose factor is the conductor's to the bit, and the SCF needs no new
//! contribution. A test holds the factor to `1.0`.
//!
//! # The surface written out
//!
//! [`run`] re-solves the converged density's potential on the cavity with
//! `f = 1` and records every element as a segment. On the smooth cavity of
//! [`crate::cavity`] an element being switched off has a small area *and* a
//! small charge (its self-interaction is divided by its switching function),
//! so its charge density `q/a` stays finite; the openCOSMO-RS authors
//! nonetheless reject very small segments from Gaussian-charge surfaces, and
//! [`ProfileSettings::min_segment_area`] does the same, opt-in, with the
//! rejected area reported.
//!
//! # The σ-profile
//!
//! [`sigma_profile`] implements the scheme of the open COSMO-SAC benchmark
//! implementation (Bell *et al.* 2020, eqs 3 and 5–8):
//!
//! ```text
//! σ_m = Σ_n σ*_n w_mn / Σ_n w_mn,   w_mn = r_n² r_av²/(r_n² + r_av²) · exp(−d_mn²/(r_n² + r_av²))
//! r_n = √(a_n/π),   σ*_n = q_n / a_n                         (Å, e/Å²)
//! ```
//!
//! — Klamt's averaging over an effective radius `r_av`, whose original value
//! 0.5 Å is the default here ([`KLAMT_AVERAGING_RADIUS`]); Bell *et al.*
//! report that COSMO-SAC 2002 codes use 0.81764 Å, which is a setting. Each
//! averaged segment's area is then split linearly between the two
//! neighbouring points of a grid from −0.025 to +0.025 e/Å² in steps of
//! 0.001 (51 points). The paper does not say what happens beyond the grid;
//! here that area is not dropped silently but reported as
//! [`SigmaProfile::below`] and [`SigmaProfile::above`], so the profile plus
//! those two plus the rejected area is the cavity area exactly.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use std::f64::consts::PI;

use crate::cavity::{self, Cavity, CavitySettings};
use crate::cpcm::{self, Screening};
use crate::outlying::{self, Correction, OutlyingCorrection};
use crate::surface::{Response, SurfacePotential, SurfaceSolver};

/// The dielectric constant at which both conductor-like scaling functions
/// are `1.0` to the bit: the conductor limit, reached exactly.
pub const CONDUCTOR_EPSILON: f64 = 1e20;

/// Klamt's original averaging radius, Å (Bell *et al.* 2020, after eq 3).
pub const KLAMT_AVERAGING_RADIUS: f64 = 0.5;

/// The σ-profile grid's half-width, e/Å² (Bell *et al.* 2020).
pub const PROFILE_LIMIT: f64 = 0.025;

/// The σ-profile grid's spacing, e/Å² (Bell *et al.* 2020).
pub const PROFILE_STEP: f64 = 0.001;

/// Points on the σ-profile grid: `2 × 0.025 / 0.001 + 1`.
pub const PROFILE_POINTS: usize = 51;

/// C-PCM settings for the conductor limit on the cavity `cavity`: the
/// Fock contribution an SCF must be converged with before [`run`].
#[must_use]
pub fn settings(cavity: CavitySettings) -> cpcm::Settings {
    cpcm::Settings {
        epsilon: CONDUCTOR_EPSILON,
        screening: Screening::Cpcm,
        cavity,
    }
}

/// One atom of the surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceAtom {
    /// Atomic number.
    pub z: u32,
    /// Position, Bohr.
    pub position: [f64; 3],
    /// Cavity sphere radius, Bohr.
    pub radius: f64,
}

/// One segment of the surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Position, Bohr.
    pub position: [f64; 3],
    /// The atom whose sphere it lies on, 0-based.
    pub atom: usize,
    /// Area, Bohr².
    pub area: f64,
    /// Screening charge, elementary charges (corrected when the
    /// outlying-charge correction was asked for).
    pub charge: f64,
    /// The solute's potential at the segment, Hartree per elementary charge.
    pub potential: f64,
}

/// The converged conductor-limit surface of one molecule.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorSurface {
    /// The atoms, in atom order.
    pub atoms: Vec<SurfaceAtom>,
    /// The segments, in the cavity's order.
    pub segments: Vec<Segment>,
    /// Points per sphere before switching (the icosahedral rule's count).
    pub points_per_sphere: usize,
    /// Cavity area, Bohr².
    pub area: f64,
    /// Cavity volume, Bohr³.
    pub volume: f64,
    /// The solute's net charge.
    pub solute_charge: f64,
    /// `Σ q*` before any correction.
    pub screening_charge: f64,
    /// The conductor's reaction-field ("dielectric") energy `½ Σ q* V`,
    /// before any correction, Hartree.
    pub dielectric_energy: f64,
    /// The SCF total energy in the conductor, as the caller supplied it,
    /// Hartree.
    pub total_energy: f64,
    /// The outlying-charge correction, when asked for; the segment charges
    /// are then its corrected charges.
    pub outlying: Option<Correction>,
}

impl ConductorSurface {
    /// The total segment charge as recorded (corrected or not).
    #[must_use]
    pub fn total_charge(&self) -> f64 {
        self.segments.iter().map(|s| s.charge).sum()
    }
}

/// The conductor surface of `mol`'s `density` on the scaled van der Waals
/// cavity of `cavity_settings`.
///
/// The density must be converged with the contribution of [`settings`] for
/// the same cavity, and `total_energy` is that SCF's total energy.
///
/// # Errors
/// As [`from_cavity`] and [`cavity::run`].
#[allow(
    clippy::too_many_arguments,
    reason = "the method's inputs, each named at the call site"
)]
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    cavity_settings: CavitySettings,
    total_energy: f64,
    correction: OutlyingCorrection,
) -> Result<ConductorSurface> {
    let ctx = ctx.child("conductor");
    let surface = cavity::run(&ctx, mol, cavity_settings)?;
    from_cavity(&ctx, mol, basis, density, surface, total_energy, correction)
}

/// The conductor surface of `mol`'s `density` on an explicit cavity (one
/// sphere per atom, in atom order).
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a cavity whose sphere count is not the
/// atom count or a non-finite total energy, and the refusals of
/// [`SurfacePotential::quantum`] and [`SurfaceSolver::new`].
pub fn from_cavity(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    surface: Cavity,
    total_energy: f64,
    correction: OutlyingCorrection,
) -> Result<ConductorSurface> {
    ctx.check_cancelled()?;
    if surface.spheres().len() != mol.len() {
        return Err(QError::InvalidInput {
            field: "conductor.cavity".into(),
            message: format!(
                "the cavity has {} spheres for {} atoms; a .cosmo surface needs one sphere per \
                 atom",
                surface.spheres().len(),
                mol.len()
            ),
        });
    }
    if !total_energy.is_finite() {
        return Err(QError::InvalidInput {
            field: "conductor.total_energy".into(),
            message: format!("the total energy must be finite, got {total_energy}"),
        });
    }
    let potential = SurfacePotential::quantum(ctx, mol, basis, density, &surface, false)?;
    let solver = SurfaceSolver::new(
        ctx,
        surface,
        Response::Conductor {
            screening: Screening::Cpcm,
            epsilon: CONDUCTOR_EPSILON,
        },
    )?;
    let v = potential.total();
    let solution = solver.solve(&v)?;
    let outlying = match correction {
        OutlyingCorrection::None => None,
        OutlyingCorrection::Renormalise => {
            let nuclear: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
            Some(outlying::correct(
                &solver,
                &potential,
                nuclear,
                nuclear - f64::from(mol.charge),
            )?)
        }
    };
    let charges = outlying
        .as_ref()
        .map_or(&solution.charges, |record| &record.charges);
    let cavity = solver.cavity();
    let segments = (0..cavity.len())
        .map(|k| Segment {
            position: cavity.positions()[k],
            atom: cavity.owners()[k],
            area: cavity.areas()[k],
            charge: charges[k],
            potential: v[k],
        })
        .collect();
    let atoms = mol
        .atoms
        .iter()
        .zip(cavity.spheres())
        .map(|(atom, sphere)| SurfaceAtom {
            z: atom.z,
            position: [atom.position.x, atom.position.y, atom.position.z],
            radius: sphere.radius,
        })
        .collect();
    Ok(ConductorSurface {
        atoms,
        segments,
        points_per_sphere: crate::sphere::point_count(cavity.frequency()),
        area: cavity.area(),
        volume: cavity.volume(),
        solute_charge: f64::from(mol.charge),
        screening_charge: solution.charges.iter().sum(),
        dielectric_energy: solution.energy,
        total_energy,
        outlying,
    })
}

/// How a σ-profile is built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileSettings {
    /// Klamt's averaging radius `r_av`, Å; `None` bins the raw charge
    /// densities. Default [`KLAMT_AVERAGING_RADIUS`].
    pub averaging_radius: Option<f64>,
    /// Segments smaller than this, Å², are left out of the averaging and the
    /// profile and reported as rejected area. Default 0: none.
    pub min_segment_area: f64,
}

impl Default for ProfileSettings {
    fn default() -> Self {
        Self {
            averaging_radius: Some(KLAMT_AVERAGING_RADIUS),
            min_segment_area: 0.0,
        }
    }
}

/// A σ-profile: the surface area as a function of screening charge density.
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaProfile {
    /// The grid, e/Å²: 51 points from −0.025 to +0.025.
    pub sigma: Vec<f64>,
    /// `p(σ)A` at each grid point, Å².
    pub area: Vec<f64>,
    /// Area of segments whose averaged σ lies below the grid, Å².
    pub below: f64,
    /// Area of segments whose averaged σ lies above the grid, Å².
    pub above: f64,
    /// Area of segments rejected by [`ProfileSettings::min_segment_area`], Å².
    pub rejected: f64,
    /// The cavity area, Å².
    pub total_area: f64,
    /// The averaged σ of every segment, e/Å² (`NaN` for a rejected one).
    pub segment_sigma: Vec<f64>,
}

impl SigmaProfile {
    /// The `n`-th moment `Σ_i p(σ_i)A σ_i^n` over the grid, in Å² (e/Å²)^n:
    /// the area at `n = 0`, minus the binned screening charge at `n = 1`,
    /// and the polarity measure COSMO-RS descriptors start from at `n = 2`.
    #[must_use]
    pub fn moment(&self, n: i32) -> f64 {
        self.sigma
            .iter()
            .zip(&self.area)
            .map(|(s, a)| a * s.powi(n))
            .sum()
    }
}

/// The σ-profile of `surface` (module documentation for the scheme).
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite
/// averaging radius or a negative minimum area.
pub fn sigma_profile(
    surface: &ConductorSurface,
    settings: ProfileSettings,
) -> Result<SigmaProfile> {
    if let Some(radius) = settings.averaging_radius
        && !(radius.is_finite() && radius > 0.0)
    {
        return Err(QError::InvalidInput {
            field: "sigma_profile.averaging_radius".into(),
            message: format!("must be positive and finite, got {radius}"),
        });
    }
    if !(settings.min_segment_area.is_finite() && settings.min_segment_area >= 0.0) {
        return Err(QError::InvalidInput {
            field: "sigma_profile.min_segment_area".into(),
            message: format!(
                "must be finite and non-negative, got {}",
                settings.min_segment_area
            ),
        });
    }
    let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
    let areas: Vec<f64> = surface
        .segments
        .iter()
        .map(|s| s.area / per_angstrom2)
        .collect();
    let kept: Vec<bool> = areas
        .iter()
        .map(|a| *a >= settings.min_segment_area && *a > 0.0)
        .collect();
    let raw: Vec<f64> = surface
        .segments
        .iter()
        .zip(&areas)
        .map(|(s, a)| s.charge / a)
        .collect();
    let positions: Vec<[f64; 3]> = surface
        .segments
        .iter()
        .map(|s| {
            [
                s.position[0] / BOHR_PER_ANGSTROM,
                s.position[1] / BOHR_PER_ANGSTROM,
                s.position[2] / BOHR_PER_ANGSTROM,
            ]
        })
        .collect();
    let segment_sigma = average(&raw, &areas, &positions, &kept, settings.averaging_radius);
    let n = surface.segments.len();
    let points = PROFILE_POINTS;
    let sigma: Vec<f64> = (0..points)
        .map(|i| -PROFILE_LIMIT + i as f64 * PROFILE_STEP)
        .collect();
    let mut area = vec![0.0; points];
    let (mut below, mut above, mut rejected) = (0.0, 0.0, 0.0);
    for m in 0..n {
        if !kept[m] {
            rejected += areas[m];
            continue;
        }
        let s = segment_sigma[m];
        let offset = (s + PROFILE_LIMIT) / PROFILE_STEP;
        if offset < 0.0 {
            below += areas[m];
            continue;
        }
        if offset > (points - 1) as f64 {
            above += areas[m];
            continue;
        }
        // Eqs 5–8: the left neighbour and a linear split.
        let left = grid_index(offset).min(points - 2);
        let weight = (sigma[left + 1] - s) / PROFILE_STEP;
        area[left] += weight * areas[m];
        area[left + 1] += (1.0 - weight) * areas[m];
    }
    Ok(SigmaProfile {
        sigma,
        area,
        below,
        above,
        rejected,
        total_area: surface.area / per_angstrom2,
        segment_sigma,
    })
}

/// Eq 3: Klamt's averaging of the raw densities `raw` (e/Å²) of segments
/// of area `areas` (Å²) at `positions` (Å), over the kept segments; `NaN`
/// for a segment not kept, and the raw value without an averaging radius.
fn average(
    raw: &[f64],
    areas: &[f64],
    positions: &[[f64; 3]],
    kept: &[bool],
    radius: Option<f64>,
) -> Vec<f64> {
    let n = raw.len();
    (0..n)
        .map(|m| {
            if !kept[m] {
                return f64::NAN;
            }
            let Some(average) = radius else {
                return raw[m];
            };
            let r_av2 = average * average;
            let (mut numerator, mut denominator) = (0.0, 0.0);
            for l in 0..n {
                if !kept[l] {
                    continue;
                }
                let r_n2 = areas[l] / PI;
                let d2 = (positions[m][0] - positions[l][0]).powi(2)
                    + (positions[m][1] - positions[l][1]).powi(2)
                    + (positions[m][2] - positions[l][2]).powi(2);
                let weight = r_n2 * r_av2 / (r_n2 + r_av2) * (-d2 / (r_n2 + r_av2)).exp();
                numerator += raw[l] * weight;
                denominator += weight;
            }
            numerator / denominator
        })
        .collect()
}

/// The grid point at or below a non-negative, in-range grid offset.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the caller has checked 0 <= offset <= PROFILE_POINTS - 1"
)]
fn grid_index(offset: f64) -> usize {
    offset.floor() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_conductor_epsilon_gives_both_factors_exactly_one() {
        for screening in [Screening::Cpcm, Screening::Cosmo] {
            assert_eq!(
                screening.factor(CONDUCTOR_EPSILON).unwrap().to_bits(),
                1.0_f64.to_bits()
            );
        }
        assert!((2.0 * PROFILE_LIMIT / PROFILE_STEP + 1.0 - PROFILE_POINTS as f64).abs() < 1e-12);
    }
}
