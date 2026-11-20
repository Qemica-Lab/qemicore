//! The non-analytic term of a polar crystal at the zone centre: the splitting
//! of longitudinal and transverse optical modes.
//!
//! # Why the zone centre needs a term the force constants lack
//!
//! In an insulator whose atoms carry Born effective charges, a long-wavelength
//! longitudinal optical mode polarises the crystal and sets up a macroscopic
//! electric field that pushes back on the ions; a transverse one does not.
//! The field is long-ranged, and its contribution to the dynamical matrix
//! does not go to a limit at `q = 0`: it depends on the direction from which
//! `q` approaches zero. A finite-displacement supercell with periodic
//! boundary conditions has no macroscopic field, so its force constants give
//! the transverse frequencies at Γ only. With the charges and the dielectric
//! tensor, the missing piece is, in Hartree atomic units,
//!
//! ```text
//! C^NA_κα,κ′β(q̂) = (4π/Ω) (q̂·Z*_κ)_α (q̂·Z*_κ′)_β / (q̂·ε∞·q̂),
//! (q̂·Z*_κ)_α = Σ_γ q̂_γ Z*_κ,γα
//! ```
//!
//! added to the force-constant matrix at Γ before dividing by
//! `√(m_κ m_κ′)` — the `q → 0` limit of the dipole–dipole term in the form
//! Gonze and Lee write it. `Ω` is the primitive cell's volume, `q̂` a
//! Cartesian unit vector and `Z*_κ,γα = ∂F_κα/∂E_γ = Ω ∂P_γ/∂u_κα`: the first
//! index is the field's, the second the displacement's.
//!
//! For a diatomic crystal with charges `±Z` and an isotropic analytic
//! optical block `ω_TO²`, the term is a rank-one update inside the optical
//! subspace, and
//!
//! ```text
//! ω_LO² = ω_TO² + 4π |Zᵀq̂|² / (Ω μ q̂·ε∞·q̂)
//! ```
//!
//! with `μ` the reduced mass: the closed form `tests/phonons_space_group.rs`
//! checks against.
//!
//! # The charges and the tensor are supplied, never computed here
//!
//! Nothing in this crate computes Born effective charges or `ε∞` — that is
//! a response calculation (density-functional perturbation theory or a
//! finite field) this crate does not have. They are inputs, checked for what
//! can be checked:
//!
//! - **Charge neutrality.** The acoustic sum rule of the charges,
//!   `Σ_κ Z*_κ = 0`, holds exactly in the crystal and only approximately in
//!   any computed set. Its largest violation is measured; above
//!   [`Settings::max_neutrality_defect`] the input is refused, and below it
//!   the mean charge is subtracted from every atom when
//!   [`Settings::impose_neutrality`] is on (the default) — the simplest
//!   correction, which changes every charge by the same tensor. Without a
//!   neutral set the term would move the acoustic modes at Γ.
//! - **The dielectric tensor** must be finite, symmetric to
//!   [`DIELECTRIC_SYMMETRY_TOLERANCE`] of its largest element, and have every
//!   eigenvalue at least one: an electronic screening tensor never
//!   antiscreens.
//!
//! Whether the charges and the tensor have the crystal's symmetry is not
//! checked.
//!
//! # Zone-centre force constants given directly
//!
//! A linear-response calculation (`qemicore_pw::dfpt`) produces the force
//! constants at Γ, the Born charges and `ε∞` together, with no supercell.
//! [`run_gamma`] takes that Γ matrix with the masses and the primitive
//! lattice and adds the same term; the matrix must be symmetric to
//! [`GAMMA_SYMMETRY_TOLERANCE`], and its acoustic sum rule, which a
//! response on a real-space grid violates by the grid's resolution, is
//! neither checked nor imposed.
//!
//! # What is not here
//!
//! Only the limit `q → 0` along one direction. The Gonze–Lee separation of
//! the dipole–dipole force constants by an Ewald sum, which would carry the
//! term into the dispersion, the mesh, the density of states and the
//! thermodynamics, is not applied to finite-displacement force constants,
//! and none of those results contains it; [`ZoneCentre::omitted`] says so.
//! For dynamical matrices on a grid from linear response,
//! [`super::reciprocal`] separates it and restores it in the dispersion.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use qemicore_tensor::linalg::eigh;

use super::dynamical::{self, Modes};
use super::force_constants::ForceConstants;
use super::lattice::det;

/// Default largest `|Σ_κ Z*_κ,αβ|` accepted, in units of the elementary
/// charge.
pub const DEFAULT_MAX_NEUTRALITY_DEFECT: f64 = 0.1;

/// Largest `|ε_αβ − ε_βα|` accepted, relative to the largest element.
pub const DIELECTRIC_SYMMETRY_TOLERANCE: f64 = 1e-8;

/// What [`ZoneCentre::omitted`] lists, beyond anharmonicity and the
/// perturbation theory of [`super::OMITTED`].
pub const OMITTED: [&str; 2] = [
    "the non-analytic term away from the zone centre: it is added only in the limit q -> 0 along \
     the stated direction; the Gonze-Lee separation of the dipole-dipole force constants that \
     would carry it into the dispersion, the mesh, the density of states and the thermodynamics \
     is not implemented, and none of those results contains it",
    "Born effective charges and the high-frequency dielectric tensor are supplied, not computed: \
     no response calculation produces them here, and their consistency with the crystal's \
     symmetry is not checked",
];

/// The response data the term needs, supplied by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct Dielectric {
    /// `Z*_κ,γα = ∂F_κα/∂E_γ`, one tensor per primitive-cell atom, rows
    /// indexed by the field direction `γ`, in units of the elementary
    /// charge.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// The high-frequency (electronic) dielectric tensor `ε∞`, Cartesian,
    /// dimensionless.
    pub epsilon_infinity: [[f64; 3]; 3],
}

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest `|Σ_κ Z*_κ,αβ|` accepted, elementary charges.
    pub max_neutrality_defect: f64,
    /// Subtract the mean charge from every atom so that the set is neutral.
    pub impose_neutrality: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_neutrality_defect: DEFAULT_MAX_NEUTRALITY_DEFECT,
            impose_neutrality: true,
        }
    }
}

/// The modes at the zone centre approached along one direction.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneCentre {
    /// The Cartesian unit vector `q̂` the limit is taken along.
    pub direction: [f64; 3],
    /// The modes with the non-analytic term: transverse and longitudinal
    /// optical modes split. `exact` is true, as at Γ without it.
    pub modes: Modes,
    /// The modes of the force constants alone, the transverse frequencies.
    pub analytic: Modes,
    /// The charges the term was built from, after any neutrality correction.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// Largest `|Σ_κ Z*_κ,αβ|` of the supplied charges, elementary charges.
    pub neutrality_defect: f64,
    /// Largest change the neutrality correction made to a charge element;
    /// zero when it was not applied.
    pub neutrality_correction: f64,
    /// `q̂·ε∞·q̂`, the screening along the direction.
    pub screening: f64,
    /// What these modes do not contain.
    pub omitted: Vec<String>,
}

/// The charges, checked and made neutral when asked, with the defect and the
/// correction.
fn charges(
    primitive: usize,
    dielectric: &Dielectric,
    settings: &Settings,
) -> Result<(Vec<[[f64; 3]; 3]>, f64, f64)> {
    if dielectric.born_charges.len() != primitive {
        return Err(invalid(
            "phonons.born_charges",
            format!(
                "expected one tensor per primitive-cell atom ({primitive}), got {}",
                dielectric.born_charges.len()
            ),
        ));
    }
    if dielectric
        .born_charges
        .iter()
        .flatten()
        .flatten()
        .any(|z| !z.is_finite())
    {
        return Err(invalid("phonons.born_charges", "non-finite element".into()));
    }
    let limit = settings.max_neutrality_defect;
    if !limit.is_finite() || limit < 0.0 {
        return Err(invalid(
            "phonons.max_neutrality_defect",
            "expected a non-negative finite charge".into(),
        ));
    }
    let mut total = [[0.0; 3]; 3];
    for z in &dielectric.born_charges {
        for a in 0..3 {
            for b in 0..3 {
                total[a][b] += z[a][b];
            }
        }
    }
    let defect = total.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    if defect > limit {
        return Err(invalid(
            "phonons.born_charges",
            format!(
                "the charges violate neutrality: the largest element of their sum is {defect:.3e} \
                 e, above the {limit:.3e} accepted; a set this far from neutral is not a \
                 converged response"
            ),
        ));
    }
    let mut out = dielectric.born_charges.clone();
    let mut correction = 0.0_f64;
    if settings.impose_neutrality {
        let count = primitive as f64;
        for z in &mut out {
            for a in 0..3 {
                for b in 0..3 {
                    let mean = total[a][b] / count;
                    z[a][b] -= mean;
                    correction = correction.max(mean.abs());
                }
            }
        }
    }
    Ok((out, defect, correction))
}

/// The checked dielectric tensor, exactly symmetric.
fn screening_tensor(ctx: &Ctx, epsilon: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    if epsilon.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid(
            "phonons.epsilon_infinity",
            "non-finite element".into(),
        ));
    }
    let scale = epsilon
        .iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let mut out = [[0.0; 3]; 3];
    let mut matrix = Matrix::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            if (epsilon[a][b] - epsilon[b][a]).abs() > DIELECTRIC_SYMMETRY_TOLERANCE * scale {
                return Err(invalid(
                    "phonons.epsilon_infinity",
                    format!(
                        "the tensor is not symmetric: elements ({a}, {b}) and ({b}, {a}) differ \
                         by more than {DIELECTRIC_SYMMETRY_TOLERANCE:e} of its largest element"
                    ),
                ));
            }
            out[a][b] = 0.5 * (epsilon[a][b] + epsilon[b][a]);
            matrix.set(a, b, out[a][b]);
        }
    }
    let (values, _) = eigh(ctx, &matrix)?;
    if values.first().is_none_or(|smallest| *smallest < 1.0) {
        return Err(invalid(
            "phonons.epsilon_infinity",
            format!(
                "the smallest eigenvalue is {:.6}, below one: an electronic dielectric tensor \
                 never antiscreens",
                values.first().copied().unwrap_or(f64::NAN)
            ),
        ));
    }
    Ok(out)
}

/// The unit vector of a direction.
fn unit(direction: [f64; 3]) -> Result<[f64; 3]> {
    let norm =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(invalid(
            "phonons.direction",
            "expected a finite, non-zero Cartesian direction".into(),
        ));
    }
    Ok(direction.map(|x| x / norm))
}

/// The non-analytic term divided by the masses, `C^NA / √(m_κ m_κ′)`, in
/// atomic units, for neutral charges `charges`, a checked tensor `epsilon`
/// and a unit direction.
fn term(
    volume: f64,
    masses: &[f64],
    charges: &[[[f64; 3]; 3]],
    epsilon: &[[f64; 3]; 3],
    direction: [f64; 3],
) -> (Matrix<f64>, f64) {
    let primitive = masses.len();
    let mut screening = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            screening += direction[a] * epsilon[a][b] * direction[b];
        }
    }
    let projected: Vec<[f64; 3]> = charges
        .iter()
        .zip(masses)
        .map(|(z, mass)| {
            let weight = 1.0 / (mass * ELECTRON_MASSES_PER_U).sqrt();
            [0, 1, 2].map(|alpha| {
                weight
                    * (0..3)
                        .map(|gamma| direction[gamma] * z[gamma][alpha])
                        .sum::<f64>()
            })
        })
        .collect();
    let prefactor = 2.0 * std::f64::consts::TAU / (volume * screening);
    let n = 3 * primitive;
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            // One product for both triangles, so the sum stays exactly
            // Hermitian.
            let value = prefactor * projected[i / 3][i % 3] * projected[j / 3][j % 3];
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    (out, screening)
}

/// The modes at Γ approached along the Cartesian `direction`, with the
/// non-analytic term of the supplied charges and dielectric tensor.
///
/// # Errors
/// [`QError::InvalidInput`] for charges of the wrong number, non-finite or
/// further from neutral than [`Settings::max_neutrality_defect`], a
/// dielectric tensor that is non-finite, not symmetric or has an eigenvalue
/// below one, and a zero or non-finite direction; those of
/// [`dynamical::matrix`]; and whatever the eigensolvers return, cancellation
/// and memory admission among them.
pub fn run(
    ctx: &Ctx,
    force_constants: &ForceConstants,
    dielectric: &Dielectric,
    direction: [f64; 3],
    settings: &Settings,
) -> Result<ZoneCentre> {
    ctx.check_cancelled()?;
    let direction = unit(direction)?;
    let (born_charges, neutrality_defect, neutrality_correction) =
        charges(force_constants.primitive_atoms(), dielectric, settings)?;
    let epsilon = screening_tensor(ctx, &dielectric.epsilon_infinity)?;
    let analytic = dynamical::solve(ctx, force_constants, [0.0; 3])?;
    let (gamma, hermitian_defect) = dynamical::matrix(force_constants, [0.0; 3])?;
    let (correction, screening) = term(
        det(&force_constants.supercell.primitive_lattice),
        &force_constants.masses,
        &born_charges,
        &epsilon,
        direction,
    );
    let n = gamma.rows();
    let mut total = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let value = gamma.get(i, j);
            total.set(
                i,
                j,
                Complex::new(value.re + correction.get(i, j), value.im),
            );
        }
    }
    let (eigenvalues, eigenvectors) = hermitian::eigh(ctx, &total)?;
    if eigenvalues.iter().any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "phonon non-analytic term".into(),
            message: "non-finite eigenvalue".into(),
        });
    }
    let frequencies = eigenvalues
        .iter()
        .map(|v| dynamical::frequency(*v))
        .collect();
    let omitted: Vec<String> = OMITTED
        .iter()
        .chain(&super::OMITTED[1..])
        .map(|entry| (*entry).to_string())
        .collect();
    Ok(ZoneCentre {
        direction,
        modes: Modes {
            q: [0.0; 3],
            exact: true,
            eigenvalues,
            frequencies,
            eigenvectors,
            hermitian_defect,
            omitted: omitted.clone(),
        },
        analytic,
        born_charges,
        neutrality_defect,
        neutrality_correction,
        screening,
        omitted,
    })
}

/// What [`ZoneCentre::omitted`] lists for [`run_gamma`]: force constants
/// and response data from one linear-response calculation at Γ.
pub const GAMMA_OMITTED: [&str; 3] = [
    "the non-analytic term away from the zone centre: the modes are those of Γ approached along \
     the stated direction only; no dispersion, mesh, density of states or thermodynamics is \
     built from zone-centre force constants",
    "the consistency of the Born effective charges and the dielectric tensor with the crystal's \
     symmetry is not checked; their convergence in the k mesh and the cutoff of the response \
     calculation is the caller's",
    "anharmonicity: harmonic frequencies at the given volume; no phonon-phonon shifts or \
     lifetimes and no thermal expansion",
];

/// Force constants at the zone centre from a linear-response calculation:
/// the `q = 0` dynamical matrix before division by the masses,
/// `Φ_κα,κ′β(q = 0) = Σ_l Φ_αβ(0κ; lκ′)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GammaForceConstants {
    /// Rows `a`, `b`, `c` of the primitive lattice in Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Masses of the primitive-cell atoms in unified atomic mass units.
    pub masses: Vec<f64>,
    /// `Φ` in Hartree/Bohr², row-major over `3κ + α` and `3κ′ + β`.
    pub matrix: Vec<f64>,
}

/// Largest `|Φ_ij − Φ_ji|` accepted by [`run_gamma`], relative to the
/// largest element; within it the two triangles are averaged.
pub const GAMMA_SYMMETRY_TOLERANCE: f64 = 1e-6;

/// The modes at Γ approached along the Cartesian `direction`, from the
/// zone-centre force constants and the Born charges and dielectric tensor of
/// one linear-response calculation (density-functional perturbation theory
/// in `qemicore_pw::dfpt`): the same non-analytic term as [`run`], added to
/// a Γ matrix that is given rather than Fourier-summed from a supercell.
///
/// The acoustic sum rule of the force constants is neither checked nor
/// imposed here: a response calculation on a real-space grid violates it
/// by the grid's resolution, and the acoustic frequencies show by how much.
///
/// # Errors
/// [`QError::InvalidInput`] for masses that are not finite and positive, a
/// matrix of the wrong size, non-finite or asymmetric beyond
/// [`GAMMA_SYMMETRY_TOLERANCE`], a singular lattice, and everything [`run`]
/// refuses about the charges, the tensor and the direction; the
/// eigensolver's failures, cancellation and memory admission.
pub fn run_gamma(
    ctx: &Ctx,
    gamma: &GammaForceConstants,
    dielectric: &Dielectric,
    direction: [f64; 3],
    settings: &Settings,
) -> Result<ZoneCentre> {
    ctx.check_cancelled()?;
    let primitive = gamma.masses.len();
    let n = 3 * primitive;
    if primitive == 0 || gamma.masses.iter().any(|m| !m.is_finite() || *m <= 0.0) {
        return Err(invalid(
            "phonons.masses",
            "expected one finite, positive mass per atom".into(),
        ));
    }
    if gamma.matrix.len() != n * n || gamma.matrix.iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "phonons.force_constants",
            format!("expected {n} x {n} finite force constants"),
        ));
    }
    let volume = det(&gamma.lattice).abs();
    if !volume.is_finite() || volume == 0.0 {
        return Err(invalid(
            "phonons.lattice",
            "the primitive lattice is singular or non-finite".into(),
        ));
    }
    let largest = gamma.matrix.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let masses: Vec<f64> = gamma
        .masses
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let mut analytic_matrix = Matrix::zeros(n, n);
    let mut defect = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let (upper, lower) = (gamma.matrix[i * n + j], gamma.matrix[j * n + i]);
            if (upper - lower).abs() > GAMMA_SYMMETRY_TOLERANCE * largest {
                return Err(invalid(
                    "phonons.force_constants",
                    format!(
                        "the matrix is not symmetric: elements ({i}, {j}) and ({j}, {i}) differ by \
                         more than {GAMMA_SYMMETRY_TOLERANCE:e} of its largest element"
                    ),
                ));
            }
            let scale = 1.0 / (masses[i / 3] * masses[j / 3]).sqrt();
            defect = defect.max((upper - lower).abs() * scale);
            let value = Complex::new(0.5 * (upper + lower) * scale, 0.0);
            analytic_matrix.set(i, j, value);
            analytic_matrix.set(j, i, value);
        }
    }
    let direction = unit(direction)?;
    let (born_charges, neutrality_defect, neutrality_correction) =
        charges(primitive, dielectric, settings)?;
    let epsilon = screening_tensor(ctx, &dielectric.epsilon_infinity)?;
    let (correction, screening) = term(volume, &gamma.masses, &born_charges, &epsilon, direction);
    let mut total = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let value: Complex = analytic_matrix.get(i, j);
            total.set(i, j, Complex::new(value.re + correction.get(i, j), 0.0));
        }
    }
    let omitted: Vec<String> = GAMMA_OMITTED.iter().map(|e| (*e).to_string()).collect();
    let solve = |matrix: &Matrix<Complex>| -> Result<Modes> {
        let (eigenvalues, eigenvectors) = hermitian::eigh(ctx, matrix)?;
        if eigenvalues.iter().any(|x| !x.is_finite()) {
            return Err(QError::Numeric {
                operation: "phonon non-analytic term".into(),
                message: "non-finite eigenvalue".into(),
            });
        }
        Ok(Modes {
            q: [0.0; 3],
            exact: true,
            frequencies: eigenvalues
                .iter()
                .map(|v| dynamical::frequency(*v))
                .collect(),
            eigenvalues,
            eigenvectors,
            hermitian_defect: defect,
            omitted: omitted.clone(),
        })
    };
    Ok(ZoneCentre {
        direction,
        modes: solve(&total)?,
        analytic: solve(&analytic_matrix)?,
        born_charges,
        neutrality_defect,
        neutrality_correction,
        screening,
        omitted,
    })
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}
