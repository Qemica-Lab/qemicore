//! The solute cavity: a union of scaled atomic spheres, discretised smoothly.
//!
//! # What is built
//!
//! Each atom contributes a sphere of radius `scale × r_vdW`, and the cavity is
//! their union. Its surface is represented by *surface elements*: a position,
//! an outward normal, an area, and the width of the Gaussian charge the
//! element will carry in the continuum solver ([`crate::cpcm`]).
//!
//! # Why the discretisation is smooth
//!
//! The textbook scheme places points on every sphere and deletes the ones
//! that fall inside another sphere. A point then exists or does not, so the
//! surface — and every energy computed on it — jumps when an atom moves far
//! enough to bury or expose a point. Geometry optimisation on such a surface
//! oscillates, and a finite-difference gradient across a jump is noise.
//!
//! This module instead attenuates a point continuously as it enters another
//! sphere, in the switching/Gaussian form of York and Karplus (1999) as
//! reformulated by Lange and Herbert (2010). A point `i` on sphere `I`, at
//! `r_i = R_I + ρ_I n_i` with unit-sphere quadrature weight `w_i`, carries
//!
//! ```text
//! ζ_i = ζ / (ρ_I √w_i)                       Gaussian exponent (inverse width)
//! F_i = Π_{J≠I} ½[erfc(ζ_i(ρ_J − d_iJ)) + erfc(ζ_i(ρ_J + d_iJ))]
//! a_i = w_i ρ_I² F_i                          area
//! ```
//!
//! with `d_iJ = |r_i − R_J|`. `F_i` is 1 far outside every other sphere, ½ on
//! another sphere's surface and 0 deep inside it, and it changes over the
//! width of the point's own Gaussian, so the seam between two spheres is
//! blurred by about one surface element. The bracket is the elementary
//! switching function `1 − ½[erf(ζ_i(ρ_J − d)) + erf(ζ_i(ρ_J + d))]`, written
//! with `erfc` so that a nearly buried point loses no digits.
//!
//! A point whose `F_i` falls below [`SWITCH_THRESHOLD`] is dropped. That is
//! the one remaining discontinuity, and it is of relative size `1e-8` in the
//! area and smaller in the energy, because the solver also divides the point's
//! self-interaction by `F_i`, which drives its charge to zero first.
//!
//! The switching function reaches a few Gaussian widths to *either* side of
//! another sphere's surface. A sphere buried just beneath the surface of a
//! larger one therefore still dims the elements above it slightly, and two
//! spheres that barely touch are joined a little early. Both are errors of
//! the order of one element's width and vanish as the rule is refined; they
//! are the price of smoothness and are measured in the tests.
//!
//! # The quadrature, and the one constant
//!
//! Points come from [`crate::sphere`]: the icosahedral geodesic rule, whose
//! cells are near-regular hexagons. That regularity is what fixes the
//! dimensionless width [`GAUSSIAN_WIDTH`] without fitting anything. On a
//! planar triangular lattice with cell area `a`, sites carrying Gaussians of
//! exponent `ζ/√a` and a uniform surface density `σ` produce, at a site, the
//! potential of the continuous sheet plus
//!
//! ```text
//! σ√a · [ Σ_{G≠0} (2π/G) erfc(G/(√2 ζ)) − 2√(2π)/ζ ]
//! ```
//!
//! by Poisson summation over the reciprocal lattice (`G` in units of
//! `1/√a`). The first term is the error of replacing a sheet by lumps, the
//! second the error of blurring the lumps; [`GAUSSIAN_WIDTH`] is the `ζ` at
//! which they cancel. York and Karplus instead fitted `ζ` per Lebedev rule to
//! the Born energy of a sphere and found values near 4.90; the lattice
//! argument reproduces that number from first principles for this rule, and
//! leaves the Born ion as a genuine test of the solver rather than its
//! calibration. A unit test here re-derives the constant from the series.
//!
//! # What is and is not invariant
//!
//! The quadrature directions are fixed in the laboratory frame, as they are
//! in every production continuum code. Translating the solute moves the
//! surface rigidly, so every quantity is translation-invariant to rounding.
//! Rotating the solute moves the atoms under a fixed pattern of points, so
//! area, volume and energies are rotation-invariant only to the
//! discretisation error, which the tests bound and which falls as the rule is
//! refined.
//!
//! # Radii
//!
//! [`run`] takes van der Waals radii from [`qemicore_mol::radii`] — Bondi
//! (1964), with Mantina *et al.* (2009) for Be, B, Al, Ca and Ge, and
//! Alvarez (2013) for Sc–Zn; past krypton Mantina for the main group and
//! Alvarez elsewhere — which stops at radon and has no promethium radius.
//! Bromine is 1.83 Å there
//! (Bondi as Mantina and Alvarez print him); SMD's own table, 1.85 Å, is
//! [`crate::smd`]'s. An element outside that table is refused, not given a default: the
//! cavity is the model, and a guessed radius is a different model. The radii
//! are multiplied by [`CavitySettings::radius_scale`]; the conventional 1.2
//! of COSMO and PCM is the default and is a parameter, not a constant.
//! [`from_spheres`] accepts explicit spheres for a caller with its own radii.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::special::erfc;

use crate::sphere::{self, SphereRule};

/// The dimensionless Gaussian width `ζ`: an element of area `a` carries a
/// Gaussian charge of exponent `ζ/√a` before switching.
///
/// The root of the planar triangular-lattice condition in the module docs,
/// re-derived by `the_gaussian_width_is_the_root_of_the_planar_lattice_condition`.
pub const GAUSSIAN_WIDTH: f64 = 4.914_285_210_744_545;

/// A surface point whose switching function falls below this is dropped.
pub const SWITCH_THRESHOLD: f64 = 1e-8;

/// The conventional factor by which van der Waals radii are scaled.
pub const DEFAULT_RADIUS_SCALE: f64 = 1.2;

/// Default subdivision frequency: 162 points on each sphere before switching.
pub const DEFAULT_FREQUENCY: u32 = 4;

/// The most surface elements a cavity may have.
///
/// The continuum solver factorises a dense matrix of this dimension:
/// 134 MiB and about `2.3e10` floating-point operations at the ceiling. A
/// cavity that would exceed it is refused with the count, so the caller can
/// lower the frequency knowingly rather than have it lowered silently.
pub const MAX_SURFACE_ELEMENTS: usize = 4096;

/// One sphere of the cavity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Centre, in Bohr.
    pub centre: [f64; 3],
    /// Radius, in Bohr, already scaled.
    pub radius: f64,
}

/// How the cavity is built from a molecule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CavitySettings {
    /// Factor applied to every van der Waals radius.
    pub radius_scale: f64,
    /// Subdivision frequency of the icosahedral rule on each sphere.
    pub frequency: u32,
}

impl Default for CavitySettings {
    fn default() -> Self {
        Self {
            radius_scale: DEFAULT_RADIUS_SCALE,
            frequency: DEFAULT_FREQUENCY,
        }
    }
}

/// A discretised cavity surface.
///
/// Parallel arrays, one entry per surface element, in sphere order and within
/// a sphere in the quadrature rule's order.
#[derive(Debug, Clone, PartialEq)]
pub struct Cavity {
    spheres: Vec<Sphere>,
    frequency: u32,
    positions: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    areas: Vec<f64>,
    exponents: Vec<f64>,
    switches: Vec<f64>,
    owners: Vec<usize>,
}

impl Cavity {
    /// Number of surface elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the cavity has no surface elements. Never true for a cavity
    /// this module returned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The spheres whose union is the cavity.
    #[must_use]
    pub fn spheres(&self) -> &[Sphere] {
        &self.spheres
    }

    /// Subdivision frequency the surface was built with.
    #[must_use]
    pub fn frequency(&self) -> u32 {
        self.frequency
    }

    /// Element positions, in Bohr.
    #[must_use]
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// Outward unit normals: the direction from the owning sphere's centre.
    #[must_use]
    pub fn normals(&self) -> &[[f64; 3]] {
        &self.normals
    }

    /// Element areas `a_i = w_i ρ² F_i`, in Bohr².
    #[must_use]
    pub fn areas(&self) -> &[f64] {
        &self.areas
    }

    /// Gaussian exponents `ζ_i`, in inverse Bohr.
    #[must_use]
    pub fn exponents(&self) -> &[f64] {
        &self.exponents
    }

    /// Switching functions `F_i`, in `(SWITCH_THRESHOLD, 1]`.
    #[must_use]
    pub fn switches(&self) -> &[f64] {
        &self.switches
    }

    /// Index of the sphere each element lies on.
    #[must_use]
    pub fn owners(&self) -> &[usize] {
        &self.owners
    }

    /// Total surface area, in Bohr².
    #[must_use]
    pub fn area(&self) -> f64 {
        self.areas.iter().sum()
    }

    /// Derivatives of element `element`'s switching function with respect
    /// to its separation from every other sphere: `(J, ∂F/∂(r_i − R_J))` for
    /// each sphere `J` other than the owner, in sphere order.
    ///
    /// `F_i = Π_J f_iJ` with `f_iJ = ½[erfc(ζ_i(ρ_J − d)) + erfc(ζ_i(ρ_J + d))]`,
    /// so `∂F_i/∂d_iJ = (F_i/f_iJ) (ζ_i/√π)[e^{−ζ_i²(ρ_J−d)²} − e^{−ζ_i²(ρ_J+d)²}]`
    /// and the vector is that times the unit separation. The quotient
    /// `F_i/f_iJ` is safe: every factor of a kept element is at least its
    /// product, which is at least [`SWITCH_THRESHOLD`].
    ///
    /// The element sits at a fixed offset from its owner's centre, so moving
    /// the owner by `δ` moves `r_i` by `δ`; moving sphere `J` by `δ` changes
    /// `r_i − R_J` by `−δ`. The caller credits accordingly.
    pub(crate) fn switch_gradient(&self, element: usize) -> Vec<(usize, [f64; 3])> {
        let position = self.positions[element];
        let owner = self.owners[element];
        let exponent = self.exponents[element];
        let switch = self.switches[element];
        let mut out = Vec::with_capacity(self.spheres.len().saturating_sub(1));
        for (other, sphere) in self.spheres.iter().enumerate() {
            if other == owner {
                continue;
            }
            let delta = [
                position[0] - sphere.centre[0],
                position[1] - sphere.centre[1],
                position[2] - sphere.centre[2],
            ];
            let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            let inner = exponent * (sphere.radius - distance);
            let outer = exponent * (sphere.radius + distance);
            let factor = 0.5 * (erfc(inner) + erfc(outer));
            let slope = exponent / std::f64::consts::PI.sqrt()
                * ((-inner * inner).exp() - (-outer * outer).exp());
            let scale = switch / factor * slope / distance;
            out.push((
                other,
                [scale * delta[0], scale * delta[1], scale * delta[2]],
            ));
        }
        out
    }

    /// Enclosed volume, in Bohr³, by the divergence theorem:
    /// `V = ⅓ Σ_i a_i n_i·(r_i − c)`.
    ///
    /// `c` is the area-weighted centroid of the surface. Any fixed point gives
    /// the same volume for an exactly closed surface; taking one that moves
    /// with the surface makes the discretised value translation-invariant too.
    #[must_use]
    pub fn volume(&self) -> f64 {
        let total = self.area();
        let mut centroid = [0.0; 3];
        for (position, area) in self.positions.iter().zip(&self.areas) {
            for axis in 0..3 {
                centroid[axis] += area * position[axis];
            }
        }
        for value in &mut centroid {
            *value /= total;
        }
        let mut volume = 0.0;
        for ((position, normal), area) in self.positions.iter().zip(&self.normals).zip(&self.areas)
        {
            let mut projection = 0.0;
            for axis in 0..3 {
                projection += normal[axis] * (position[axis] - centroid[axis]);
            }
            volume += area * projection;
        }
        volume / 3.0
    }
}

/// `erf(κ r) / r`: the Coulomb interaction of two unit Gaussian charges whose
/// combined exponent is `κ`, at separation `r`.
///
/// Finite at `r = 0`, where it is `2κ/√π`. Below `κr = ½` the Maclaurin
/// series is summed, because `1 − erfc` there is a difference of nearly equal
/// numbers divided by a small one.
pub(crate) fn smeared_coulomb(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 0.5 {
        // erf(x)/x = (2/√π) Σ_n (−x²)^n / (n! (2n+1)); sixteen terms reach
        // rounding at x = ½, where the last is below 1e-17.
        let square = x * x;
        let mut term = 1.0;
        let mut sum = 1.0;
        for n in 1..16_u32 {
            term *= -square / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        kappa * std::f64::consts::FRAC_2_SQRT_PI * sum
    } else if x < 6.0 {
        (1.0 - erfc(x)) / r
    } else {
        // erfc(6) = 2.2e-17 is below half a unit in the last place of 1, so
        // `1 − erfc(x)` is exactly 1 from here on; skipping the evaluation
        // changes no bit and removes it from almost every pair of elements.
        1.0 / r
    }
}

/// `(1/r) d/dr` of [`smeared_coulomb`]: the factor that turns the separation
/// vector `r_k − r_l` into the gradient of the pair interaction with respect
/// to `r_k`.
///
/// The derivative of the function as implemented, branch by branch, so that a
/// gradient is the derivative of the energy actually computed: the Maclaurin
/// series differentiated term by term below `κr = ½`, the closed form
/// `[(2κ/√π) e^{−κ²r²} − erf(κr)/r]/r²` up to `κr = 6`, and `−1/r³` beyond,
/// where the energy is `1/r` to the bit. Finite at `r = 0`, where it is
/// `−4κ³/(3√π)`.
pub(crate) fn smeared_coulomb_slope(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 0.5 {
        // d/dx Σ c_n x^{2n} = Σ 2n c_n x^{2n−1}, c_n = (−1)^n/(n!(2n+1)); one
        // power of x and the 1/r cancel against κ.
        let square = x * x;
        let mut power = 1.0;
        let mut factorial = 1.0;
        let mut sum = 0.0;
        for n in 1..16_u32 {
            factorial *= f64::from(n);
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * 2.0 * f64::from(n) * power / (factorial * f64::from(2 * n + 1));
            power *= square;
        }
        kappa.powi(3) * std::f64::consts::FRAC_2_SQRT_PI * sum
    } else if x < 6.0 {
        let gaussian = kappa * std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
        (gaussian - (1.0 - erfc(x)) / r) / (r * r)
    } else {
        -1.0 / (r * r * r)
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn validate_spheres(spheres: &[Sphere]) -> Result<()> {
    if spheres.is_empty() {
        return Err(invalid("cavity.spheres", "a cavity needs a sphere".into()));
    }
    for (index, sphere) in spheres.iter().enumerate() {
        if !sphere.centre.iter().all(|c| c.is_finite()) {
            return Err(invalid(
                "cavity.spheres",
                format!("sphere {index} has a non-finite centre"),
            ));
        }
        if !(sphere.radius.is_finite() && sphere.radius > 0.0) {
            return Err(invalid(
                "cavity.spheres",
                format!(
                    "sphere {index} has radius {}; a radius must be positive and finite",
                    sphere.radius
                ),
            ));
        }
    }
    Ok(())
}

fn discretise(ctx: &Ctx, spheres: &[Sphere], rule: &SphereRule, limit: usize) -> Result<Cavity> {
    let mut cavity = Cavity {
        spheres: spheres.to_vec(),
        frequency: rule.frequency,
        positions: Vec::new(),
        normals: Vec::new(),
        areas: Vec::new(),
        exponents: Vec::new(),
        switches: Vec::new(),
        owners: Vec::new(),
    };
    for (owner, sphere) in spheres.iter().enumerate() {
        ctx.check_cancelled()?;
        for (direction, weight) in rule.directions.iter().zip(&rule.weights) {
            let position = [
                sphere.centre[0] + sphere.radius * direction[0],
                sphere.centre[1] + sphere.radius * direction[1],
                sphere.centre[2] + sphere.radius * direction[2],
            ];
            let exponent = GAUSSIAN_WIDTH / (sphere.radius * weight.sqrt());
            let mut switch = 1.0;
            for (other, neighbour) in spheres.iter().enumerate() {
                if other == owner {
                    continue;
                }
                let distance = ((position[0] - neighbour.centre[0]).powi(2)
                    + (position[1] - neighbour.centre[1]).powi(2)
                    + (position[2] - neighbour.centre[2]).powi(2))
                .sqrt();
                switch *= 0.5
                    * (erfc(exponent * (neighbour.radius - distance))
                        + erfc(exponent * (neighbour.radius + distance)));
                if switch < SWITCH_THRESHOLD {
                    break;
                }
            }
            if switch < SWITCH_THRESHOLD {
                continue;
            }
            if cavity.positions.len() == limit {
                return Err(QError::Unsupported {
                    what: format!(
                        "a cavity of more than {limit} surface elements \
                         ({} spheres at {} points each before switching)",
                        spheres.len(),
                        rule.directions.len()
                    ),
                    hint: Some(
                        "the continuum solver is a dense factorisation; lower \
                         cavity.frequency"
                            .into(),
                    ),
                });
            }
            cavity.positions.push(position);
            cavity.normals.push(*direction);
            cavity
                .areas
                .push(weight * sphere.radius * sphere.radius * switch);
            cavity.exponents.push(exponent);
            cavity.switches.push(switch);
            cavity.owners.push(owner);
        }
    }
    if cavity.is_empty() {
        return Err(QError::Numeric {
            operation: "cavity".into(),
            message: "every surface point was switched off; the spheres bury one another".into(),
        });
    }
    Ok(cavity)
}

/// Build the cavity of explicit spheres at subdivision frequency `frequency`.
///
/// The spheres are used as given: no radius table and no scaling.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an empty list, a non-finite centre, a
/// non-positive or non-finite radius or a frequency outside
/// `1..=`[`sphere::MAX_FREQUENCY`]; [`QError::Unsupported`] if the surface
/// would exceed [`MAX_SURFACE_ELEMENTS`]; [`QError::Cancelled`] on
/// cancellation.
pub fn from_spheres(ctx: &Ctx, spheres: &[Sphere], frequency: u32) -> Result<Cavity> {
    ctx.check_cancelled()?;
    validate_spheres(spheres)?;
    let rule = sphere::icosphere(frequency)?;
    discretise(ctx, spheres, &rule, MAX_SURFACE_ELEMENTS)
}

/// As [`from_spheres`], with the element ceiling `limit` in place of
/// [`MAX_SURFACE_ELEMENTS`]: the path for an iterative solver
/// ([`crate::krylov`]), which stores no dense matrix and so is not bound by
/// the dense ceiling. At or below that ceiling the cavity is the one
/// [`from_spheres`] builds, to the bit.
///
/// # Errors
/// As [`from_spheres`], with `limit` as the ceiling.
pub fn from_spheres_up_to(
    ctx: &Ctx,
    spheres: &[Sphere],
    frequency: u32,
    limit: usize,
) -> Result<Cavity> {
    ctx.check_cancelled()?;
    validate_spheres(spheres)?;
    let rule = sphere::icosphere(frequency)?;
    discretise(ctx, spheres, &rule, limit)
}

/// The scaled van der Waals spheres of a molecule, one per atom in atom order.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the scale is not positive and finite,
/// and [`QError::Unsupported`] naming the first element that has no vendored
/// van der Waals radius.
pub fn spheres_of(mol: &Molecule, radius_scale: f64) -> Result<Vec<Sphere>> {
    if !(radius_scale.is_finite() && radius_scale > 0.0) {
        return Err(invalid(
            "cavity.radius_scale",
            format!("the radius scale must be positive and finite, got {radius_scale}"),
        ));
    }
    mol.atoms
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            let radius =
                qemicore_mol::radii::van_der_waals(atom.z).ok_or_else(|| QError::Unsupported {
                    what: format!(
                        "a solvation cavity around atom {index} (Z = {}): no van der Waals \
                         radius is vendored for that element",
                        atom.z
                    ),
                    hint: Some(
                        "the van der Waals table of qemicore_mol::radii stops at radon and \
                         has no promethium radius; supply explicit spheres through \
                         cavity::from_spheres"
                            .into(),
                    ),
                })?;
            Ok(Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: radius * radius_scale,
            })
        })
        .collect()
}

/// Build the cavity of a molecule from scaled van der Waals spheres.
///
/// # Errors
/// As [`spheres_of`] and [`from_spheres`].
pub fn run(ctx: &Ctx, mol: &Molecule, settings: CavitySettings) -> Result<Cavity> {
    let ctx = ctx.child("cavity");
    let spheres = spheres_of(mol, settings.radius_scale)?;
    from_spheres(&ctx, &spheres, settings.frequency)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// The planar-lattice residual of the module docs, for cell area 1:
    /// `Σ_{G≠0} (2π/G) erfc(G/(√2 ζ)) − 2√(2π)/ζ` over the reciprocal lattice
    /// of the triangular lattice. Independent of the solver: no surface, no
    /// matrix, only the series.
    fn planar_residual(zeta: f64) -> f64 {
        // Direct lattice constant L with (√3/2)L² = 1; reciprocal vectors of
        // length 4π/(√3 L) at 60°.
        let lattice = (2.0 / 3.0_f64.sqrt()).sqrt();
        let b = 4.0 * PI / (3.0_f64.sqrt() * lattice);
        let (b1, b2) = ([b, 0.0], [0.5 * b, 0.5 * 3.0_f64.sqrt() * b]);
        let mut sum = 0.0;
        for m in -12..=12_i32 {
            for n in -12..=12_i32 {
                if m == 0 && n == 0 {
                    continue;
                }
                let g = (f64::from(m) * b1[0] + f64::from(n) * b2[0])
                    .hypot(f64::from(m) * b1[1] + f64::from(n) * b2[1]);
                sum += 2.0 * PI / g * erfc(g / (2.0_f64.sqrt() * zeta));
            }
        }
        sum - 2.0 * (2.0 * PI).sqrt() / zeta
    }

    #[test]
    fn the_gaussian_width_is_the_root_of_the_planar_lattice_condition() {
        // Bisection from a bracket that does not assume the answer.
        let (mut low, mut high) = (2.0, 10.0);
        assert!(planar_residual(low) < 0.0 && planar_residual(high) > 0.0);
        for _ in 0..200 {
            let middle = f64::midpoint(low, high);
            if planar_residual(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let root = f64::midpoint(low, high);
        assert!(
            (root - GAUSSIAN_WIDTH).abs() < 1e-12,
            "the series gives {root:.15}, the constant is {GAUSSIAN_WIDTH:.15}"
        );
    }

    #[test]
    fn the_smeared_kernel_is_continuous_across_its_branch_and_finite_at_zero() {
        let kappa = 3.7;
        assert!((smeared_coulomb(kappa, 0.0) - 2.0 * kappa / PI.sqrt()).abs() < 1e-14);
        let r = 0.5 / kappa;
        let (below, above) = (
            smeared_coulomb(kappa, r * (1.0 - 1e-12)),
            smeared_coulomb(kappa, r * (1.0 + 1e-12)),
        );
        assert!((below - above).abs() < 1e-11 * above.abs());
        // erf(1) to sixteen digits, against the series branch's neighbour.
        assert!((smeared_coulomb(1.0, 1.0) - 0.842_700_792_949_714_9).abs() < 1e-14);
        // erf(0.25) = 0.2763263901682369…, from the series branch.
        assert!((smeared_coulomb(1.0, 0.25) * 0.25 - 0.276_326_390_168_236_9).abs() < 1e-15);
        // Far apart, two Gaussians are two point charges — and the shortcut
        // that says so is exact, not approximate.
        assert!((smeared_coulomb(kappa, 9.0) - 1.0 / 9.0).abs() < 1e-16);
        for x in [6.0, 6.5, 9.0] {
            assert_eq!((1.0 - erfc(x)).to_bits(), 1.0_f64.to_bits());
        }
    }

    #[test]
    fn the_smeared_kernel_slope_is_its_derivative_on_every_branch() {
        let kappa = 1.3;
        // Points in the series branch, the closed form and the far branch,
        // and either side of both seams.
        for r in [
            0.05_f64,
            0.3,
            0.5 / kappa * 0.999,
            0.5 / kappa * 1.001,
            1.0,
            3.0,
            4.6,
            4.62,
            7.0,
        ] {
            let h = 1e-4 * r.max(0.1);
            let numerical = (8.0 * (smeared_coulomb(kappa, r + h) - smeared_coulomb(kappa, r - h))
                - (smeared_coulomb(kappa, r + 2.0 * h) - smeared_coulomb(kappa, r - 2.0 * h)))
                / (12.0 * h);
            let analytic = smeared_coulomb_slope(kappa, r) * r;
            assert!(
                (numerical - analytic).abs() < 1e-9 * analytic.abs().max(1e-3),
                "r = {r}: d/dr is {numerical:e} by differences and {analytic:e} analytically"
            );
        }
        let limit = -4.0 * kappa.powi(3) / (3.0 * PI.sqrt());
        assert!((smeared_coulomb_slope(kappa, 0.0) - limit).abs() < 1e-14);
    }

    #[test]
    fn one_sphere_has_its_closed_form_area_and_volume_at_every_frequency() {
        let radius = 2.3;
        for frequency in [1, 2, 4, 7] {
            let cavity = from_spheres(
                &Ctx::new(),
                &[Sphere {
                    centre: [0.4, -1.1, 2.0],
                    radius,
                }],
                frequency,
            )
            .unwrap();
            assert_eq!(cavity.len(), sphere::point_count(frequency));
            assert!((cavity.area() - 4.0 * PI * radius * radius).abs() < 1e-11);
            assert!((cavity.volume() - 4.0 / 3.0 * PI * radius.powi(3)).abs() < 1e-10);
            assert!(cavity.switches().iter().all(|f| (*f - 1.0).abs() < 1e-15));
        }
    }

    #[test]
    fn malformed_spheres_and_scales_are_refused() {
        let ctx = Ctx::new();
        let good = Sphere {
            centre: [0.0; 3],
            radius: 1.0,
        };
        assert_eq!(
            from_spheres(&ctx, &[], 2).unwrap_err().code(),
            "INVALID_INPUT"
        );
        for bad in [
            Sphere {
                centre: [f64::NAN, 0.0, 0.0],
                radius: 1.0,
            },
            Sphere {
                centre: [0.0; 3],
                radius: 0.0,
            },
            Sphere {
                centre: [0.0; 3],
                radius: -1.0,
            },
            Sphere {
                centre: [0.0; 3],
                radius: f64::INFINITY,
            },
        ] {
            assert_eq!(
                from_spheres(&ctx, &[good, bad], 2).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            from_spheres(&ctx, &[good], 0).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}
