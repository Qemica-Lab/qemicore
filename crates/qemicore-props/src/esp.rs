//! Charges fitted to the molecular electrostatic potential.
//!
//! Mulliken and Löwdin charges partition a *wavefunction*: they ask which atom
//! a basis function belongs to, and inherit every arbitrariness in that
//! question. These charges partition a *field*. The molecular electrostatic
//! potential
//!
//! ```text
//! V(C) = Σ_A Z_A/|C − R_A| − Σ_μν P_μν ⟨μ| 1/|r − C| |ν⟩
//! ```
//!
//! is an observable — it is what another molecule approaching this one feels —
//! and the fit asks for the atom-centred point charges that reproduce it best
//! on a surface where that approach could happen. That is why force fields are
//! parameterized this way and not from a population analysis: the number is
//! chosen to do the job it will be used for.
//!
//! # What is still arbitrary, and what is not
//!
//! The potential is not arbitrary. Three things about the fit are, and each is
//! reported rather than buried:
//!
//! * **Where it is sampled.** [`Scheme::Chelpg`] uses Breneman and Wiberg's
//!   cubic grid, [`Scheme::MerzKollman`] and [`Scheme::Resp`] the nested
//!   Connolly shells of Singh and Kollman. Different surfaces, different
//!   charges, by more than the last digit.
//! * **The exclusion radii.** Points inside an atom's van der Waals radius are
//!   dropped, and this build's radii are Bondi's
//!   ([`qemicore_mol::radii::van_der_waals`]) rather than the CHELPG paper's own
//!   table, which differs for some elements.
//! * **The restraint.** [`Scheme::Resp`] pulls charges toward zero with a
//!   hyperbolic penalty; the other two do not.
//!
//! # The pathology, measured
//!
//! An ESP fit is ill-conditioned for **buried** atoms: a charge on an atom the
//! sampling surface cannot see changes the potential there almost not at all,
//! so the least-squares problem barely constrains it. This is the reason RESP
//! exists, and it is not a small effect — methane's carbon is the standard
//! demonstration. Rather than document it, [`Esp::conditioning`] measures it:
//! the ratio of the largest to the smallest magnitude eigenvalue of the fitted
//! system, on every result. A large number there means the charges are
//! precisely what the restraint is for, and a test asserts that methane's fit
//! is worse conditioned than water's.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::QError;
#[cfg(test)]
use qemicore_common::units::Length;
use qemicore_mol::Molecule;
use qemicore_mol::radii::van_der_waals;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

pub mod owned;
pub mod resp;
mod surface;

#[cfg(test)]
mod refusal_tests;

/// Which sampling surface and which restraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// CHELPG: a cubic grid, `0.3 Å` spacing, extending `2.8 Å` past the
    /// molecule, with points inside any van der Waals radius or beyond `2.8 Å`
    /// of every atom discarded. Unrestrained.
    Chelpg,
    /// Merz–Kollman: four Connolly shells at `1.4`, `1.6`, `1.8` and `2.0`
    /// times the van der Waals radii, sampled at one point per `Å²`.
    /// Unrestrained.
    MerzKollman,
    /// RESP stage one: the Merz–Kollman surface with a hyperbolic restraint
    /// pulling non-hydrogen charges toward zero.
    Resp,
}

impl Scheme {
    /// Parse the spelling a job spec uses.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an unknown name, listing the ones
    /// that exist.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "chelpg" => Ok(Self::Chelpg),
            "mk" | "merz-kollman" => Ok(Self::MerzKollman),
            "resp" => Ok(Self::Resp),
            other => Err(QError::InvalidInput {
                field: "task.charges".into(),
                message: format!(
                    "unknown charge-fitting scheme {other:?}; this build has \
                     \"chelpg\", \"mk\" and \"resp\""
                ),
            }),
        }
    }

    /// The canonical spelling, the one that enters the job's identity.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Chelpg => "chelpg",
            Self::MerzKollman => "mk",
            Self::Resp => "resp",
        }
    }

    /// Whether the fit carries the hyperbolic restraint.
    #[must_use]
    pub fn restrained(self) -> bool {
        matches!(self, Self::Resp)
    }
}

/// Grid spacing for [`Scheme::Chelpg`], in Ångström.
const CHELPG_SPACING_ANGSTROM: f64 = 0.3;

/// How far past the molecule the CHELPG box reaches, and how far from every
/// atom a point may be before it is dropped, in Ångström. One constant because
/// the paper uses one number for both.
const CHELPG_HEAD_SPACE_ANGSTROM: f64 = 2.8;

/// The Connolly shells of the Merz–Kollman surface, as multiples of the van der
/// Waals radii.
const MK_SHELLS: [f64; 4] = [1.4, 1.6, 1.8, 2.0];

/// Points per Ångström² on each Merz–Kollman shell.
const MK_DENSITY_PER_ANGSTROM2: f64 = 1.0;

/// The RESP restraint's strength `a`, in Hartree.
///
/// Bayly *et al.*'s stage-one value. [`resp`] supplies an explicit-constraint
/// two-stage fit; the legacy [`Scheme::Resp`] path remains stage one only.
const RESP_STRENGTH: f64 = 0.0005;

/// The RESP restraint's width `b`, in elementary charges.
const RESP_WIDTH: f64 = 0.1;

/// Restrained fits stop when no charge moves by more than this, in `e`.
const RESP_TOLERANCE: f64 = 1e-10;

/// Iterations allowed before a restrained fit is called divergent.
const RESP_MAX_ITERATIONS: usize = 100;

/// Charges fitted to the electrostatic potential, with what the fit cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Esp {
    /// The scheme that produced them.
    pub scheme: Scheme,
    /// One charge per atom, in atomic units, in the molecule's atom order.
    /// Validated to sum to the molecular charge within
    /// `1e-9 * (1 + abs(molecular charge))` elementary charges.
    pub charges: Vec<f64>,
    /// How many points survived the exclusion rules.
    pub points: usize,
    /// Root-mean-square deviation of the fitted potential from the true one,
    /// over the sampled points, in Hartree.
    pub rms: f64,
    /// The same, divided by the root-mean-square potential itself: what
    /// fraction of the field the point charges fail to reproduce.
    pub relative_rms: f64,
    /// Ratio of the largest to the smallest magnitude eigenvalue of the fitted
    /// system — how ill-determined the charges are. See the module docs.
    pub conditioning: f64,
    /// The dipole the fitted charges alone produce, about the centre of nuclear
    /// charge, in atomic units.
    ///
    /// Not an input to the fit: a diagnostic. Point charges chosen to reproduce
    /// the potential reproduce the dipole as a consequence, and comparing this
    /// with the quantum-mechanical dipole on the same result is the sharpest
    /// statement available about whether the charges mean anything.
    pub dipole_au: [f64; 3],
}

/// Fit atom-centred charges to the molecular electrostatic potential.
///
/// `density` is the total (spin-summed) AO density matrix, as every other
/// property here takes.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if an element has no vendored van der Waals
/// radius, [`QError::Numeric`] if the exclusion rules leave too few points to
/// determine the charges, the fitted system is singular, the total-charge
/// constraint fails or arithmetic becomes nonfinite, and propagates
/// cancellation and memory refusal. Native surfaces admit 1–256 atoms,
/// at most 16,777,216 trial points and 1,048,576 retained points. Basis and
/// density validation follows the native two-stage RESP domain (l<=6,
/// at most 4096 AO functions, finite symmetric density).
pub fn esp(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    scheme: Scheme,
) -> Result<Esp> {
    ctx.check_cancelled()?;
    surface::validate_molecule(mol)?;
    resp::validate_density(mol, basis, density)?;
    let radii = exclusion_radii(mol)?;
    let plan = surface::Plan::new(mol, &radii, scheme)?;
    let _workspace = Reservation::new(ctx, plan.workspace_bytes())?;
    let points = plan.points(Some(ctx))?;
    let natoms = mol.atoms.len();
    if points.len() < natoms + 1 {
        return Err(QError::Numeric {
            operation: "props::esp".into(),
            message: format!(
                "the {} scheme left {} sample points for {natoms} atoms, which cannot \
                 determine the charges; the molecule is probably far larger than the \
                 sampling shell, or two atoms overlap",
                scheme.name(),
                points.len()
            ),
        });
    }

    let potential = molecular_potential(ctx, mol, basis, density, &points)?;
    let inverse = inverse_distances(mol, &points);
    let total_charge = f64::from(mol.charge);

    let (charges, conditioning) = fit(ctx, mol, &inverse, &potential, total_charge, scheme)?;

    let (rms, relative_rms) = residual(ctx, &inverse, &potential, &charges)?;
    let dipole_au = charge_dipole(mol, &charges);
    if dipole_au.iter().any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite fitted dipole"));
    }
    ctx.check_cancelled()?;
    Ok(Esp {
        scheme,
        dipole_au,
        charges,
        points: points.len(),
        rms,
        relative_rms,
        conditioning,
    })
}

/// Conservative native ESP workspace, excluding the caller-owned basis/density.
///
/// Includes the bounded surface capacity, potential and inverse-distance
/// buffers, constrained solve and integral scratch. The fit holds this charge
/// through its last use; unrelated live reservations remain additive.
///
/// # Errors
/// Rejects malformed/unsupported geometry, missing radii or excessive sampling
/// work, without enumerating points or constructing integrals.
pub fn workspace_bytes(mol: &Molecule, scheme: Scheme) -> Result<u64> {
    surface::validate_molecule(mol)?;
    let radii = exclusion_radii(mol)?;
    Ok(surface::Plan::new(mol, &radii, scheme)?.workspace_bytes())
}

/// Storage bound across finite geometries of these same ordered atoms.
///
/// CHELPG uses the native retained-point cap; spherical MK/RESP sampling already
/// has a coordinate-independent capacity fixed by elements and shell rules.
/// No points or potentials are evaluated. Actual execution must still validate
/// its geometry and sampling-work limits; this is not a success guarantee.
/// Existing fixed-geometry admission and numerical sampling are unchanged.
///
/// # Errors
/// Refuses invalid atom counts/coordinates, unavailable radii or unsupported
/// spherical sampling work, as for [`workspace_bytes`].
pub fn geometry_bound_workspace_bytes(mol: &Molecule, scheme: Scheme) -> Result<u64> {
    surface::validate_molecule(mol)?;
    let radii = exclusion_radii(mol)?;
    if scheme == Scheme::Chelpg {
        Ok(surface::maximum_workspace_bytes(mol.len()))
    } else {
        Ok(surface::Plan::new(mol, &radii, scheme)?.workspace_bytes())
    }
}

/// The van der Waals radius of every atom, in Bohr.
fn exclusion_radii(mol: &Molecule) -> Result<Vec<f64>> {
    mol.atoms
        .iter()
        .map(|atom| {
            van_der_waals(atom.z).ok_or_else(|| QError::InvalidInput {
                field: "molecule".into(),
                message: format!(
                    "no van der Waals radius is vendored for Z = {}, so the surface an \
                     electrostatic fit samples on cannot be defined",
                    atom.z
                ),
            })
        })
        .collect()
}

/// The CHELPG grid: a cube at fixed spacing, minus what is inside the atoms and
/// minus what is too far outside them.
///
/// The two rules do different work. The inner one keeps the fit off the region
/// where the potential is dominated by the nuclear singularity and a point
/// charge model is meaningless. The outer one keeps it off the region where the
/// potential has decayed to nothing, which would otherwise contribute thousands
/// of near-zero equations and swamp the ones that matter.
#[cfg(test)]
fn chelpg_points(mol: &Molecule, radii: &[f64]) -> Vec<[f64; 3]> {
    let spacing = Length::angstrom(CHELPG_SPACING_ANGSTROM).as_bohr();
    let head = Length::angstrom(CHELPG_HEAD_SPACE_ANGSTROM).as_bohr();

    let mut low = [f64::MAX; 3];
    let mut high = [f64::MIN; 3];
    for atom in &mol.atoms {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            low[k] = low[k].min(r[k] - head);
            high[k] = high[k].max(r[k] + head);
        }
    }

    // The count per axis is derived from the box rather than the loop being
    // driven by a floating-point accumulator, so the grid is the same whatever
    // the rounding does at the far corner.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the span is a bounding box widened by 2.8 A on each side, so it is strictly \
                  positive, and divided by a 0.3 A spacing it is a small count for any molecule \
                  this build can hold"
    )]
    let counts: Vec<usize> = (0..3)
        .map(|k| ((high[k] - low[k]) / spacing).floor() as usize + 1)
        .collect();
    // And the lattice is **centred** in the box rather than started at its
    // low corner. The spacing rarely divides the span, so a lattice anchored at
    // one face leaves the leftover gap at the other — which destroys any mirror
    // symmetry the molecule has about the box centre, and with it the equality
    // of symmetry-equivalent charges. Water's two hydrogens came out `2e-4`
    // apart before this line existed, which is a hundred times the difference
    // that means anything and entirely an artefact of where the grid began.
    let origin: Vec<f64> = (0..3)
        .map(|k| {
            let used = spacing * (counts[k] - 1) as f64;
            low[k] + (high[k] - low[k] - used) / 2.0
        })
        .collect();

    let mut out = Vec::new();
    for ix in 0..counts[0] {
        for iy in 0..counts[1] {
            for iz in 0..counts[2] {
                let point = [
                    origin[0] + spacing * ix as f64,
                    origin[1] + spacing * iy as f64,
                    origin[2] + spacing * iz as f64,
                ];
                if admissible(mol, radii, point, head) {
                    out.push(point);
                }
            }
        }
    }
    out
}

/// Outside every atom, and within reach of at least one.
fn admissible(mol: &Molecule, radii: &[f64], point: [f64; 3], reach: f64) -> bool {
    let mut nearest = f64::MAX;
    for (atom, radius) in mol.atoms.iter().zip(radii) {
        let d = distance(point, atom);
        if d < *radius {
            return false;
        }
        nearest = nearest.min(d);
    }
    nearest <= reach
}

/// The Merz–Kollman surface: four scaled Connolly shells.
///
/// Each shell is sampled by the golden-angle spiral, which is deterministic,
/// needs no random numbers and distributes points on a sphere about as evenly
/// as anything that is not a solution of an optimization problem. The original
/// scheme uses a subdivided icosahedron; the difference is which points, not
/// how many or how spread, and a fit over hundreds of them is insensitive to it.
#[cfg(test)]
fn connolly_points(mol: &Molecule, radii: &[f64]) -> Vec<[f64; 3]> {
    connolly_points_legacy(None, mol, radii)
        .expect("without a context surface generation cannot be cancelled")
}

fn connolly_points_checked(
    ctx: Option<&Ctx>,
    mol: &Molecule,
    radii: &[f64],
) -> Result<Vec<[f64; 3]>> {
    if let Some(ctx) = ctx {
        ctx.check_cancelled()?;
    }
    surface::Plan::new(mol, radii, Scheme::MerzKollman)?.points(ctx)
}

// Original enumerators retained only as ordered-point regression oracles.
#[cfg(test)]
fn connolly_points_legacy(
    ctx: Option<&Ctx>,
    mol: &Molecule,
    radii: &[f64],
) -> Result<Vec<[f64; 3]>> {
    let density = MK_DENSITY_PER_ANGSTROM2 / Length::angstrom(1.0).as_bohr().powi(2);
    let mut out = Vec::new();

    for shell in MK_SHELLS {
        let scaled: Vec<f64> = radii.iter().map(|r| r * shell).collect();
        for (a, atom) in mol.atoms.iter().enumerate() {
            if let Some(ctx) = ctx {
                ctx.check_cancelled()?;
            }
            let radius = scaled[a];
            let area = 4.0 * std::f64::consts::PI * radius * radius;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a sphere of twice the largest vendored radius has an area of a few \
                          hundred square angstrom, and the density is one point per one of them"
            )]
            let count = (area * density).round().max(1.0) as usize;
            for point in sphere(
                [atom.position.x, atom.position.y, atom.position.z],
                radius,
                count,
            ) {
                // A point on one atom's shell that lies inside another's is
                // inside the molecule, not on its surface.
                let buried = mol
                    .atoms
                    .iter()
                    .zip(&scaled)
                    .enumerate()
                    .any(|(b, (other, r))| b != a && distance(point, other) < *r);
                if !buried {
                    out.push(point);
                }
            }
        }
    }
    Ok(out)
}

/// `count` points spread over a sphere by the golden-angle spiral.
#[cfg(test)]
fn sphere(centre: [f64; 3], radius: f64, count: usize) -> Vec<[f64; 3]> {
    // The golden angle. Successive points are this far apart in azimuth, which
    // is the irrational rotation that never repeats a track.
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            // z runs from just inside one pole to just inside the other, so the
            // rings are equal-area rather than crowded at the ends.
            let z = 1.0 - (2.0 * i as f64 + 1.0) / count as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * i as f64;
            [
                centre[0] + radius * r * theta.cos(),
                centre[1] + radius * r * theta.sin(),
                centre[2] + radius * z,
            ]
        })
        .collect()
}

fn distance(point: [f64; 3], atom: &qemicore_mol::Atom) -> f64 {
    let d = [
        point[0] - atom.position.x,
        point[1] - atom.position.y,
        point[2] - atom.position.z,
    ];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// `V(C)` at each point: nuclei minus electrons.
///
/// The one place the electron's charge is written down. The integral routine
/// returns the magnitude of the electrons' contribution — the density is
/// positive — and the minus sign here is what makes it a potential rather than
/// a sum of two positive numbers.
fn molecular_potential(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
) -> Result<Vec<f64>> {
    let electronic = qemicore_ints::esp::electron_potential(ctx, basis, density, points)?;
    let mut potential = Vec::with_capacity(points.len());
    for (i, (point, electron)) in points.iter().zip(electronic).enumerate() {
        if i % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let nuclear: f64 = mol
            .atoms
            .iter()
            .map(|atom| f64::from(atom.z) / distance(*point, atom))
            .sum();
        let value = nuclear - electron;
        if !value.is_finite() {
            return Err(numeric("nonfinite molecular potential"));
        }
        potential.push(value);
    }
    ctx.check_cancelled()?;
    Ok(potential)
}

/// `1/|C_i − R_a|`, points major, atoms minor.
fn inverse_distances(mol: &Molecule, points: &[[f64; 3]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(points.len() * mol.atoms.len());
    for point in points {
        for atom in &mol.atoms {
            out.push(1.0 / distance(*point, atom));
        }
    }
    out
}

/// Solve the constrained least-squares problem, restrained or not.
///
/// Minimizing `Σ_i (V_i − Σ_a q_a/r_ia)²` subject to `Σ_a q_a = Q` gives the
/// bordered normal equations
///
/// ```text
/// | A  1 | | q |   | B |
/// | 1ᵀ 0 | | λ | = | Q |
/// ```
///
/// with `A_ab = Σ_i 1/(r_ia r_ib)` and `B_a = Σ_i V_i/r_ia`. The constraint is a
/// Lagrange multiplier rather than an elimination because the elimination would
/// single out one atom, and the answer must not depend on which.
///
/// The restrained fit adds `a/√(q_a² + b²)` to `A_aa` — the derivative of the
/// hyperbolic penalty, which depends on the answer, so the system is re-solved
/// until the charges stop moving.
fn fit(
    ctx: &Ctx,
    mol: &Molecule,
    inverse: &[f64],
    potential: &[f64],
    total_charge: f64,
    scheme: Scheme,
) -> Result<(Vec<f64>, f64)> {
    let natoms = mol.atoms.len();
    let dim = natoms + 1;

    let mut a = vec![0.0; natoms * natoms];
    let mut b = vec![0.0; natoms];
    for (i, v) in potential.iter().enumerate() {
        if i % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let row = &inverse[i * natoms..(i + 1) * natoms];
        for p in 0..natoms {
            b[p] += v * row[p];
            for q in 0..natoms {
                a[p * natoms + q] += row[p] * row[q];
            }
        }
    }

    let mut charges = vec![0.0; natoms];
    let mut conditioning = 0.0;
    // One pass for an unrestrained fit; the restrained one re-solves with the
    // penalty evaluated at the previous charges until they stop moving.
    let passes = if scheme.restrained() {
        RESP_MAX_ITERATIONS
    } else {
        1
    };
    let mut converged = !scheme.restrained();

    for pass in 0..passes {
        ctx.check_cancelled()?;
        let mut m = Matrix::zeros(dim, dim);
        for p in 0..natoms {
            for q in 0..natoms {
                m.set(p, q, a[p * natoms + q]);
            }
            m.set(p, natoms, 1.0);
            m.set(natoms, p, 1.0);
        }
        if scheme.restrained() {
            for (p, atom) in mol.atoms.iter().enumerate() {
                // Hydrogens are left free, as the method prescribes: they are
                // never buried, so their charges are already well determined and
                // restraining them would bias a number the data pins down.
                if atom.z == 1 {
                    continue;
                }
                let q = charges[p];
                let width = (q * q + RESP_WIDTH * RESP_WIDTH).sqrt();
                if !width.is_finite() {
                    return Err(numeric("nonfinite restraint denominator"));
                }
                let penalty = RESP_STRENGTH / width;
                m.set(p, p, m.get(p, p) + penalty);
            }
        }

        let mut rhs = b.clone();
        rhs.push(total_charge);
        let (solution, condition) = solve_symmetric(ctx, &m, &rhs)?;
        conditioning = condition;

        let moved = solution
            .iter()
            .zip(&charges)
            .take(natoms)
            .fold(0.0_f64, |worst, (new, old)| worst.max((new - old).abs()));
        charges.copy_from_slice(&solution[..natoms]);
        if scheme.restrained() && pass > 0 && moved < RESP_TOLERANCE {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(QError::Numeric {
            operation: "props::esp".into(),
            message: format!(
                "the restrained fit did not settle in {RESP_MAX_ITERATIONS} passes; the \
                 restraint is a fixed-point iteration and a molecule that defeats it needs \
                 an unrestrained fit reported instead of a charge that is still moving"
            ),
        });
    }
    // A bordered solve imposes the constraint algebraically, but cancellation
    // can still lose it in finite arithmetic. Do not repair/renormalize a fit:
    // use the same acceptance scale as the explicit two-stage RESP path.
    let charge_residual = qemicore_tensor::reduce::sum(&charges) - total_charge;
    if !charge_residual.is_finite() || charge_residual.abs() > 1e-9 * (1.0 + total_charge.abs()) {
        return Err(numeric("total charge constraint did not converge"));
    }
    Ok((charges, conditioning))
}

/// Solve a real symmetric — here indefinite — system by its eigendecomposition.
///
/// A factorization would be faster and would say nothing. The spectrum is the
/// point: `x = Σ_k (v_kᵀ b / λ_k) v_k` costs one extra `O(n³)` on a matrix whose
/// dimension is the atom count, and it hands back the conditioning, which is the
/// diagnostic this whole property needs. A zero eigenvalue is a genuinely
/// undetermined charge and is refused rather than regularized away.
fn solve_symmetric(ctx: &Ctx, m: &Matrix<f64>, rhs: &[f64]) -> Result<(Vec<f64>, f64)> {
    ctx.check_cancelled()?;
    let n = m.rows();
    if n == 0 || rhs.len() != n {
        return Err(QError::InvalidInput {
            field: "esp.system".into(),
            message: "expected a nonempty system with one RHS entry per row".into(),
        });
    }
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite constrained right-hand side"));
    }
    let (values, vectors) = eigh(ctx, m)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite constrained spectrum"));
    }
    let largest = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let smallest = values.iter().fold(f64::MAX, |acc: f64, v| acc.min(v.abs()));
    if smallest <= largest * 1e-14 {
        return Err(QError::Numeric {
            operation: "props::esp".into(),
            message: format!(
                "the fitted system is singular ({smallest:.3e} against {largest:.3e}); two \
                 atoms are at the same position, or every sample point is equidistant from a \
                 pair of them, so their charges are not separately determined"
            ),
        });
    }

    let mut out = vec![0.0; n];
    for (k, lambda) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        let projection: f64 = (0..n).map(|i| vectors.get(i, k) * rhs[i]).sum();
        let scale = projection / lambda;
        for (i, o) in out.iter_mut().enumerate() {
            *o += scale * vectors.get(i, k);
        }
    }
    let conditioning = largest / smallest;
    if !conditioning.is_finite() || out.iter().any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite constrained solution"));
    }
    ctx.check_cancelled()?;
    Ok((out, conditioning))
}

/// How far the point charges are from the potential they were fitted to.
fn residual(ctx: &Ctx, inverse: &[f64], potential: &[f64], charges: &[f64]) -> Result<(f64, f64)> {
    ctx.check_cancelled()?;
    let natoms = charges.len();
    let mut squared = 0.0;
    let mut reference = 0.0;
    for (i, v) in potential.iter().enumerate() {
        if i % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let row = &inverse[i * natoms..(i + 1) * natoms];
        let modelled: f64 = row.iter().zip(charges).map(|(r, q)| r * q).sum();
        squared += (v - modelled) * (v - modelled);
        reference += v * v;
    }
    if !squared.is_finite() || !reference.is_finite() {
        return Err(numeric("nonfinite residual norms"));
    }
    let count = potential.len() as f64;
    let rms = (squared / count).sqrt();
    let relative_rms = rms / (reference / count).sqrt().max(f64::MIN_POSITIVE);
    if !rms.is_finite() || !relative_rms.is_finite() {
        return Err(numeric("nonfinite residual diagnostics"));
    }
    ctx.check_cancelled()?;
    Ok((rms, relative_rms))
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "props::esp".into(),
        message: message.into(),
    }
}

/// The dipole of the fitted point charges, about the centre of nuclear charge —
/// the same origin [`crate::dipole`] reports about, so the two are comparable.
fn charge_dipole(mol: &Molecule, charges: &[f64]) -> [f64; 3] {
    let mut nuclear = [0.0; 3];
    let mut charge_sum = 0.0;
    for atom in &mol.atoms {
        let z = f64::from(atom.z);
        nuclear[0] += z * atom.position.x;
        nuclear[1] += z * atom.position.y;
        nuclear[2] += z * atom.position.z;
        charge_sum += z;
    }
    let origin = nuclear.map(|c| c / charge_sum.max(f64::MIN_POSITIVE));

    let mut out = [0.0; 3];
    for (atom, q) in mol.atoms.iter().zip(charges) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            out[k] += q * (r[k] - origin[k]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, geometry::Point};

    #[test]
    fn geometry_bound_covers_moving_surfaces_without_changing_fixed_quotes() {
        for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
            let original = water();
            let bound = geometry_bound_workspace_bytes(&original, scheme).unwrap();
            for extent in [0.5, 2., 20., 100., 2000.] {
                let mut mol = original.clone();
                mol.atoms[1].position.x += extent;
                assert_eq!(geometry_bound_workspace_bytes(&mol, scheme).unwrap(), bound);
                let actual = workspace_bytes(&mol, scheme).unwrap();
                assert!(actual <= bound);
                if scheme != Scheme::Chelpg {
                    assert_eq!(actual, bound);
                }
                if extent >= 2000. {
                    assert_eq!(actual, bound);
                }
            }
        }
    }

    #[test]
    fn geometry_storage_bound_does_not_relax_sampling_or_identity_limits() {
        let mut mol = water();
        mol.atoms[1].position.x = 1e9;
        assert!(geometry_bound_workspace_bytes(&mol, Scheme::Chelpg).is_ok());
        assert!(workspace_bytes(&mol, Scheme::Chelpg).is_err());
        mol.atoms[1].position.x = f64::NAN;
        assert!(geometry_bound_workspace_bytes(&mol, Scheme::Chelpg).is_err());
        let mut mol = water();
        mol.atoms[1].z = 999;
        assert!(geometry_bound_workspace_bytes(&mol, Scheme::Chelpg).is_err());
        mol.atoms.clear();
        assert!(geometry_bound_workspace_bytes(&mol, Scheme::Chelpg).is_err());
    }

    pub(super) fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.117)).expect("atom"),
                Atom::new("H", Point::angstrom(0.0, 0.757, -0.469)).expect("atom"),
                Atom::new("H", Point::angstrom(0.0, -0.757, -0.469)).expect("atom"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// Every point the CHELPG rules keep obeys both of them.
    ///
    /// The grid is the half of this property no integral can check: a point
    /// inside an atom would contribute an enormous potential the charges cannot
    /// model, and one far outside contributes an equation that says nothing.
    #[test]
    fn the_chelpg_grid_is_between_the_atoms_and_the_cutoff() {
        let mol = water();
        let radii = exclusion_radii(&mol).expect("radii");
        let points = chelpg_points(&mol, &radii);
        let reach = Length::angstrom(CHELPG_HEAD_SPACE_ANGSTROM).as_bohr();

        assert!(points.len() > 500, "only {} points survived", points.len());
        for point in &points {
            let mut nearest = f64::MAX;
            for (atom, radius) in mol.atoms.iter().zip(&radii) {
                let d = distance(*point, atom);
                assert!(
                    d >= *radius,
                    "a point sits {d:.3} inside a radius of {radius:.3}"
                );
                nearest = nearest.min(d);
            }
            assert!(nearest <= reach, "a point is {nearest:.3} from every atom");
        }
    }

    /// The golden-spiral sampling is uniform enough to be a surface.
    ///
    /// Asserted as an integral rather than by eye: the mean of the position
    /// vectors over a full sphere is the centre, and the mean of `z²` is `r²/3`
    /// by symmetry. A spiral crowded at the poles fails the second.
    #[test]
    fn the_shell_sampling_is_even() {
        let points = sphere([0.4, -0.2, 1.0], 2.0, 400);
        assert_eq!(points.len(), 400);

        let mean = points.iter().fold([0.0; 3], |mut acc, p| {
            for k in 0..3 {
                acc[k] += p[k] / 400.0;
            }
            acc
        });
        for (k, centre) in [0.4, -0.2, 1.0].iter().enumerate() {
            assert!(
                (mean[k] - centre).abs() < 1e-2,
                "the sampling is off centre on axis {k}: {:.4} against {centre:.4}",
                mean[k]
            );
        }

        let second: f64 = points.iter().map(|p| (p[2] - 1.0).powi(2)).sum::<f64>() / 400.0;
        assert!(
            (second - 4.0 / 3.0).abs() < 2e-2,
            "⟨z²⟩ is {second:.4} where an even sphere of radius 2 gives {:.4}",
            4.0 / 3.0
        );
    }

    /// Every scheme parses to itself and an unknown one is named.
    #[test]
    fn the_scheme_names_round_trip() {
        for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
            assert_eq!(Scheme::parse(scheme.name()).expect("parse"), scheme);
        }
        assert_eq!(Scheme::parse("MK").expect("alias"), Scheme::MerzKollman);
        let message = Scheme::parse("mulliken").expect_err("unknown").to_string();
        assert!(
            message.contains("chelpg"),
            "the refusal must list what exists: {message}"
        );
    }
}
