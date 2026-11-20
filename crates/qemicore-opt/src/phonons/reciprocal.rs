//! Interatomic force constants from dynamical matrices on a commensurate
//! wave-vector grid: the route from density-functional perturbation theory
//! at finite `q` to dispersions, with the dipole–dipole interaction of a
//! polar crystal separated out.
//!
//! # The transform
//!
//! A linear-response calculation (`qemicore_pw::dfpt::phonon`) gives the
//! dynamical matrix before division by the masses,
//! `C_κα,κ′β(q) = Σ_l Φ_αβ(0κ; lκ′) e^{iq·R_l}` — the convention of
//! [`super::dynamical`], phase on the lattice translation only — at the
//! `n₁ n₂ n₃` wave vectors commensurate with the `n₁ × n₂ × n₃` supercell.
//! On those points the transform inverts exactly:
//!
//! ```text
//! Φ_αβ(0κ; lκ′) = (1/N_q) Σ_q C_κα,κ′β(q) e^{−iq·R_l}
//! ```
//!
//! for the `N_q` translations `l` of the supercell's cells, each force
//! constant then the crystal's summed over the images of `l` in the
//! supercell lattice. That is exactly what a finite-displacement supercell
//! of the same size measures, so the result is a [`ForceConstants`] and
//! everything built on one — [`super::dynamical`], [`super::dispersion`],
//! [`super::mesh`], [`super::dos`], [`super::thermo`] — applies unchanged:
//! exact at the grid's wave vectors, a nearest-image Fourier interpolation
//! elsewhere, the interpolation of Gonze and Lee (1997) and of Baroni et al.
//! (2001).
//!
//! The samples must cover every commensurate wave vector, each once. A
//! sample at `q` whose partner `−q` is absent supplies it as `C(q)*`, the
//! time-reversal relation of a real force-constant matrix; where both are
//! given, their disagreement is measured and they are averaged. Each sample
//! is made exactly Hermitian first and its defect measured. Above
//! [`SAMPLE_TOLERANCE`] of the largest element either defect is refused: a
//! response that far from Hermitian is not converged. The imaginary part the
//! transform leaves is round-off of the averaged samples and is reported.
//!
//! # The acoustic sum rule
//!
//! The rule `Σ_lκ′ Φ_αβ(0κ; lκ′) = 0` constrains `C(Γ)` alone: its rows sum
//! to zero. A response on a real-space grid violates it by the grid's
//! resolution. When [`Settings::correct_acoustic_sum`] is set (the default)
//! the Γ sample is replaced by `P C(Γ) P`, `P` the projector removing the
//! three uniform translations of the cell. In the supercell's space this is
//! the projection [`super::force_constants`] makes on differenced force
//! constants — uniform translations of the supercell live at Γ only — so the
//! two routes treat the rule identically. The violation before and the
//! largest change made are reported in the usual
//! [`ForceConstants::acoustic_sum_defect`] and
//! [`ForceConstants::acoustic_sum_correction`].
//!
//! # The dipole–dipole interaction
//!
//! A polar insulator's force constants decay as `1/r³`: no finite grid
//! contains them, and the interpolation misses the splitting of longitudinal
//! and transverse optical modes near Γ. With the Born effective charges and
//! `ε∞` of the same calculation ([`Settings::dielectric`]), the long-ranged
//! part is removed before the transform and restored after it, in the form
//! of Gonze and Lee (1997) restricted to its reciprocal-space
//! sum:
//!
//! ```text
//! C^dd_κα,κ′β(q) = (4π/Ω) Σ_{K = q+G ≠ 0} (K·Z*_κ)_α (K·Z*_κ′)_β / (K·ε∞·K)
//!                  × e^{−K·ε∞·K / 4Λ²} e^{iK·(τ_κ − τ_κ′)}
//! ```
//!
//! with `(K·Z*_κ)_α = Σ_γ K_γ Z*_κ,γα`. The Gaussian leaves out a
//! real-space remainder that decays as `exp(−Λ² r·ε∞⁻¹·r)` and so belongs to
//! the short-ranged force constants the transform handles;
//! `Λ = (2π/Ω^{1/3}) √ε_max` with `ε_max` the largest eigenvalue of `ε∞`
//! ([`DIPOLE_SPLITTING`]), and the sum is cut where the Gaussian falls below
//! `exp(−36)`. At `q = Γ` the `K = 0` term is left out — the transform's Γ is
//! the analytic one, as density-functional perturbation theory computes it
//! — and when a direction is given ([`solve`], [`along`]) its limit along
//! that direction, the non-analytic term of [`super::non_analytic`], is
//! added. Away from Γ the `K = q` term is that term at finite `q`, so the
//! longitudinal optical branch leaves Γ continuously. The charges are checked
//! and made neutral as [`super::non_analytic`] does, and the tensor must be
//! symmetric with every eigenvalue at least one.
//!
//! # Dynamical quadrupoles
//!
//! A crystal whose sites lack inversion symmetry carries dynamical
//! quadrupoles `Q^γδ_κα` (Royo and Stengel 2019): the next order of the
//! charge an atomic displacement induces, `ρ_κα(K) = −i (K·Z*_κ)_α −
//! ½ K_γ K_δ Q^γδ_κα + …` in the atom-centred convention. Even silicon has
//! them, and its force constants then decay as `1/r⁵` instead of being
//! short-ranged; in a piezoelectric the dipole–quadrupole part decays as
//! `1/r⁴`. Given [`Quadrupoles`] ([`run_with_quadrupoles`]), the long-range
//! term above becomes the electrostatic interaction of the two charges,
//! dipole–dipole, dipole–quadrupole and quadrupole–quadrupole together,
//!
//! ```text
//! C^L_κα,κ′β(q) = (4π/Ω) Σ_{K ≠ 0} S_κα(K)* S_κ′β(K) / (K·ε∞·K)
//!                 × e^{−K·ε∞·K / 4Λ²} e^{iK·(τ_κ − τ_κ′)},
//! S_κα(K) = (K·Z*_κ)_α − (i/2) K_γ K_δ Q^γδ_κα,
//! ```
//!
//! the long-range model of Royo, Hahn and Stengel (2020) without its
//! dipole–octupole and dielectric-dispersion terms. The conjugate on the
//! row follows from `C = −∂F_0κ/∂u_κ′` with the phase on the lattice
//! translation only: the row atom's charge `ρ_κα(K)` meets the potential
//! of the column's at `K` through `∫ ρ^κα(r) e^{iK·r} = e^{iK·τ_κ} ρ_κα(K)*`.
//! The added terms are of higher order in `K`, so the non-analytic limit at
//! Γ is unchanged. Without quadrupoles the sum is the dipole one above, by
//! the same code as before.
//!
//! # What is not here
//!
//! - **The dipole–dipole term on a mesh.** [`super::mesh`], [`super::dos`]
//!   and [`super::thermo`] read [`Interpolation::force_constants`], which
//!   with [`Settings::dielectric`] holds the short-ranged part only: their
//!   results then miss the dipole–dipole term entirely. Without it they are
//!   complete. Only [`solve`] and [`along`] restore it.
//! - **Quadrupoles unless given**, and in any case octupoles and the
//!   dispersion of the dielectric screening, which the transform
//!   interpolates as if short-ranged. Quadrupoles are computed by
//!   `qemicore_pw::dfpt::quadrupole`, not here.
//! - **Symmetry.** No operation of the crystal is applied to the samples
//!   or the force constants.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use qemicore_tensor::linalg::eigh;

use super::dispersion::{Dispersion, MAX_PATH_POINTS, Path};
use super::dynamical::{self, Modes};
use super::force_constants::{self, Differenced, ForceConstants, check_masses, finish};
use super::images::Images;
use super::lattice::{Mat3, cartesian_wave_vector, det, dot, inverse, length, row_times};
use super::non_analytic;
use super::supercell::{Supercell, diagonal_matrix};
use crate::cell::Crystal;

/// Largest Hermiticity defect of a sample, and largest disagreement of a
/// sample with the conjugate of its partner at `−q`, accepted relative to
/// the largest element of the samples.
pub const SAMPLE_TOLERANCE: f64 = 1e-6;

/// The splitting `Λ` of the dipole–dipole sum, in units of
/// `(2π/Ω^{1/3}) √ε_max`: the real-space remainder then decays as
/// `exp(−4π² DIPOLE_SPLITTING² r²/Ω^{2/3})` or faster whatever the screening,
/// below `exp(−39)` one cell length away.
pub const DIPOLE_SPLITTING: f64 = 1.0;

/// The dipole–dipole sum is cut where `K·ε∞·K / 4Λ²` exceeds this.
const DIPOLE_CUT: f64 = 36.0;

/// Largest number of reciprocal vectors searched along one axis.
const MAX_DIPOLE_RANGE: i32 = 64;

/// What [`Interpolation::omitted`] lists, beyond anharmonicity.
pub const OMITTED: [&str; 3] = [
    "force constants beyond the grid's supercell: the transform is exact at the commensurate wave vectors and a nearest-image Fourier interpolation elsewhere; the samples' own convergence in k mesh and cutoff is the calculation's that produced them",
    "the dipole-dipole term on a mesh: mesh, density of states and thermodynamics built from the force constants alone miss it when charges are given, and without charges the long-range interaction of a polar crystal is interpolated as if short-ranged and the splitting of longitudinal and transverse optical modes is absent",
    "dynamical quadrupoles and higher multipoles of the long-range interaction; no symmetry operation is applied to the samples",
];

/// The entry of [`OMITTED`] about multipoles, replaced when quadrupoles are
/// given.
const OMITTED_WITH_QUADRUPOLES: &str = "dipole-octupole interactions and the dispersion of the dielectric screening, the further long-range terms of Royo, Hahn and Stengel (2020), which the transform interpolates as if short-ranged; no symmetry operation is applied to the samples";

/// The dynamical matrix at one wave vector, before division by the masses.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Reduced coordinates of the primitive reciprocal lattice.
    pub q: [f64; 3],
    /// `C_κα,κ′β(q)` in Hartree per Bohr², `3N × 3N` row-major over `3κ + α`.
    pub matrix: Vec<Complex>,
}

/// What [`run`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Divisions of the wave-vector grid, which is the supercell
    /// `n₁ × n₂ × n₃`. No default.
    pub grid: [u32; 3],
    /// Whether the Γ sample is projected onto the acoustic sum rule.
    pub correct_acoustic_sum: bool,
    /// Born effective charges and `ε∞`: the dipole–dipole term is separated
    /// out when given.
    pub dielectric: Option<non_analytic::Dielectric>,
    /// The neutrality check and correction of the charges.
    pub neutrality: non_analytic::Settings,
}

impl Settings {
    /// The grid, the sum rule imposed, no charges.
    #[must_use]
    pub fn new(grid: [u32; 3]) -> Self {
        Self {
            grid,
            correct_acoustic_sum: true,
            dielectric: None,
            neutrality: non_analytic::Settings::default(),
        }
    }
}

/// Dynamical quadrupoles of the primitive-cell atoms, for
/// [`run_with_quadrupoles`].
#[derive(Debug, Clone, PartialEq)]
pub struct Quadrupoles {
    /// `Q^γδ_κα` in elementary charges times Bohr as `[κ][γ][δ][α]`: the two
    /// wave-vector axes first, the displacement last, as the Born charges
    /// `[κ][γ][α]`; atom-centred, the convention of Royo and Stengel (2019)
    /// and of `qemicore_pw::dfpt::quadrupole`. Symmetrised in `γδ` before
    /// use.
    pub tensors: Vec<[[[f64; 3]; 3]; 3]>,
}

/// The charges and tensor of the dipole–dipole term, as used.
#[derive(Debug, Clone, PartialEq)]
pub struct Dipoles {
    /// The charges after any neutrality correction, `[κ][γ][α]`.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// `ε∞`, exactly symmetric.
    pub epsilon_infinity: [[f64; 3]; 3],
    /// Largest `|Σ_κ Z*_κ,αβ|` of the supplied charges.
    pub neutrality_defect: f64,
    /// Largest change the neutrality correction made.
    pub neutrality_correction: f64,
    /// `Λ` in Bohr⁻¹.
    pub splitting: f64,
    /// The quadrupoles of the long-range term, symmetrised in `γδ`, when
    /// given; `[κ][γ][δ][α]` as [`Quadrupoles::tensors`].
    pub quadrupoles: Option<Vec<[[[f64; 3]; 3]; 3]>>,
}

/// Force constants from dynamical matrices, ready to interpolate: what
/// [`run`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Interpolation {
    /// The force constants, short-ranged part only when charges were given.
    pub force_constants: ForceConstants,
    /// The dipole–dipole term separated out, when charges were given.
    pub dipoles: Option<Dipoles>,
    /// Largest `|C_ij − C_ji*|` of a sample before it was made Hermitian,
    /// Hartree per Bohr².
    pub hermitian_defect: f64,
    /// Largest `|C(−q) − C(q)*|` over the wave vectors given with their
    /// partner, Hartree per Bohr²; zero when none was.
    pub time_reversal_defect: f64,
    /// Grid points supplied as the conjugate of their partner.
    pub completed: usize,
    /// Largest `|Im Φ|` the transform left, Hartree per Bohr².
    pub imaginary_residual: f64,
    /// What these force constants and their interpolations do not contain.
    pub omitted: Vec<String>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn same(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| {
        let d = a[i] - b[i];
        (d - d.round()).abs() <= super::supercell::COMMENSURATE_TOLERANCE
    })
}

/// The charges and tensor, checked, in the form the sum uses.
#[allow(clippy::needless_range_loop)] // A symmetric 3 × 3 tensor filled by index pairs.
fn dipoles(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: &Settings,
    quadrupoles: Option<&Quadrupoles>,
) -> Result<Option<Dipoles>> {
    let Some(dielectric) = &settings.dielectric else {
        if quadrupoles.is_some() {
            return Err(invalid(
                "phonons.quadrupoles",
                "quadrupoles need the Born charges and the dielectric tensor of the same \
                 calculation (Settings::dielectric), whose screening the long-range term uses"
                    .into(),
            ));
        }
        return Ok(None);
    };
    let primitive = crystal.fractional.len();
    let quadrupoles = match quadrupoles {
        None => None,
        Some(q) => {
            if q.tensors.len() != primitive
                || q.tensors
                    .iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "phonons.quadrupoles",
                    format!("expected {primitive} finite quadrupole tensors, one per atom"),
                ));
            }
            Some(
                q.tensors
                    .iter()
                    .map(|t| {
                        std::array::from_fn(|g| {
                            std::array::from_fn(|d| {
                                std::array::from_fn(|a| 0.5 * (t[g][d][a] + t[d][g][a]))
                            })
                        })
                    })
                    .collect(),
            )
        }
    };
    // The zone-centre routine checks and corrects the charges and the
    // tensor; its modes are not needed here.
    let gamma = non_analytic::GammaForceConstants {
        lattice: crystal.lattice,
        masses: vec![1.0; primitive],
        matrix: vec![0.0; 9 * primitive * primitive],
    };
    let checked = non_analytic::run_gamma(
        ctx,
        &gamma,
        dielectric,
        [0.0, 0.0, 1.0],
        &settings.neutrality,
    )?;
    let mut epsilon = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            epsilon[a][b] =
                0.5 * (dielectric.epsilon_infinity[a][b] + dielectric.epsilon_infinity[b][a]);
        }
    }
    let volume = det(&crystal.lattice).abs();
    let mut tensor = Matrix::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            tensor.set(a, b, epsilon[a][b]);
        }
    }
    let largest = eigh(ctx, &tensor)?.0.last().copied().unwrap_or(1.0);
    Ok(Some(Dipoles {
        born_charges: checked.born_charges,
        epsilon_infinity: epsilon,
        neutrality_defect: checked.neutrality_defect,
        neutrality_correction: checked.neutrality_correction,
        splitting: DIPOLE_SPLITTING * std::f64::consts::TAU / volume.cbrt() * largest.sqrt(),
        quadrupoles,
    }))
}

/// The source vector of each atom in the long-range kernel at `K = q + G`:
/// `(K·Z*_κ)_α = Σ_γ K_γ Z*_κ,γα`.
///
/// The kernel is `Σ_K w(K) S_κα(K)* S_κ′β(K) e^{iK·(τ_κ − τ_κ′)}` with this
/// vector as `S` when no quadrupoles are given; the vector is then real and
/// the conjugate changes nothing. With quadrupoles `S` is complex,
/// [`multipole_vectors`].
fn source_vectors(k: [f64; 3], dipoles: &Dipoles) -> Vec<[f64; 3]> {
    dipoles
        .born_charges
        .iter()
        .map(|z| [0, 1, 2].map(|alpha| (0..3).map(|g| k[g] * z[g][alpha]).sum()))
        .collect()
}

/// The complex source vector with dynamical quadrupoles,
/// `S_κα(K) = (K·Z*_κ)_α − (i/2) Σ_γδ K_γ K_δ Q^γδ_κα`.
fn multipole_vectors(
    k: [f64; 3],
    dipoles: &Dipoles,
    quadrupoles: &[[[[f64; 3]; 3]; 3]],
) -> Vec<[Complex; 3]> {
    dipoles
        .born_charges
        .iter()
        .zip(quadrupoles)
        .map(|(z, q)| {
            [0, 1, 2].map(|alpha| {
                let dipole: f64 = (0..3).map(|g| k[g] * z[g][alpha]).sum();
                let mut quadrupole = 0.0;
                for g in 0..3 {
                    for d in 0..3 {
                        quadrupole += k[g] * k[d] * q[g][d][alpha];
                    }
                }
                Complex::new(dipole, -0.5 * quadrupole)
            })
        })
        .collect()
}

/// `C^dd(q)` in Hartree per Bohr², row-major `3N × 3N`, without the `K = 0`
/// term; with quadrupoles, the whole long-range term `C^L(q)`.
fn dipole_dipole(
    lattice: &Mat3,
    fractional: &[[f64; 3]],
    dipoles: &Dipoles,
    q: [f64; 3],
) -> Vec<Complex> {
    let primitive = fractional.len();
    let n = 3 * primitive;
    let volume = det(lattice).abs();
    let to_fractional = inverse(lattice).unwrap_or([[0.0; 3]; 3]);
    let q = q.map(|x| x - x.round());
    let lambda2 = dipoles.splitting * dipoles.splitting;
    let epsilon = &dipoles.epsilon_infinity;
    // `K·ε·K ≥ ε_min K²` with `ε_min ≥ 1` (checked), so `|K| ≤ 2Λ√CUT` covers
    // every term kept.
    let k_max = 2.0 * dipoles.splitting * DIPOLE_CUT.sqrt();
    let reach: [i32; 3] = std::array::from_fn(|axis| {
        let a = lattice[axis];
        #[allow(clippy::cast_possible_truncation)] // Bounded by MAX_DIPOLE_RANGE.
        let n =
            ((k_max * length(a) / std::f64::consts::TAU).ceil() as i32 + 2).min(MAX_DIPOLE_RANGE);
        n
    });
    let positions: Vec<[f64; 3]> = fractional.iter().map(|f| row_times(*f, lattice)).collect();
    let prefactor = 2.0 * std::f64::consts::TAU / volume;
    let mut out = vec![Complex::ZERO; n * n];
    for n0 in -reach[0]..=reach[0] {
        for n1 in -reach[1]..=reach[1] {
            for n2 in -reach[2]..=reach[2] {
                let reduced = [
                    f64::from(n0) + q[0],
                    f64::from(n1) + q[1],
                    f64::from(n2) + q[2],
                ];
                let k = cartesian_wave_vector(reduced, &to_fractional);
                let mut screened = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        screened += k[a] * epsilon[a][b] * k[b];
                    }
                }
                if screened == 0.0 || screened / (4.0 * lambda2) > DIPOLE_CUT {
                    continue;
                }
                let weight = prefactor * (-screened / (4.0 * lambda2)).exp() / screened;
                if let Some(quadrupoles) = &dipoles.quadrupoles {
                    let sources = multipole_vectors(k, dipoles, quadrupoles);
                    for i in 0..primitive {
                        for j in 0..primitive {
                            let angle =
                                dot(k, [0, 1, 2].map(|a| positions[i][a] - positions[j][a]));
                            let phase = Complex::new(angle.cos(), angle.sin()).scale(weight);
                            for alpha in 0..3 {
                                for beta in 0..3 {
                                    out[(3 * i + alpha) * n + 3 * j + beta] +=
                                        phase * sources[i][alpha].conj() * sources[j][beta];
                                }
                            }
                        }
                    }
                    continue;
                }
                let projected = source_vectors(k, dipoles);
                for i in 0..primitive {
                    for j in 0..primitive {
                        let angle = dot(k, [0, 1, 2].map(|a| positions[i][a] - positions[j][a]));
                        let phase = Complex::new(angle.cos(), angle.sin()).scale(weight);
                        for alpha in 0..3 {
                            for beta in 0..3 {
                                out[(3 * i + alpha) * n + 3 * j + beta] +=
                                    phase.scale(projected[i][alpha] * projected[j][beta]);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Force constants from dynamical matrices on the grid of
/// [`Settings::grid`].
///
/// `masses` are those of the primitive-cell atoms in unified atomic mass
/// units; the samples are matched to the commensurate wave vectors modulo a
/// reciprocal lattice vector.
///
/// # Errors
/// [`QError::InvalidInput`] for a crystal or masses that cannot be used, a
/// grid with a zero division or beyond [`super::supercell`]'s limits, a
/// sample of the wrong size, non-finite or off the grid, two samples at one
/// point, a grid point without a sample or a partner, a sample further from
/// Hermitian or from its partner's conjugate than [`SAMPLE_TOLERANCE`], and
/// charges or a tensor that [`super::non_analytic`] refuses;
/// [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    samples: &[Sample],
    settings: &Settings,
) -> Result<Interpolation> {
    run_with_quadrupoles(ctx, crystal, masses, samples, settings, None)
}

/// [`run`] with the dynamical quadrupoles of the primitive-cell atoms in
/// the long-range term (dipole–quadrupole and quadrupole–quadrupole beside
/// dipole–dipole); `None` is [`run`] exactly. The quadrupoles need
/// [`Settings::dielectric`] from the same calculation.
///
/// # Errors
/// [`run`]'s, and quadrupoles without charges, of the wrong count or not
/// finite.
#[allow(clippy::too_many_lines)] // Matching, symmetrising, the sum rule, the transform and the diagnostics.
pub fn run_with_quadrupoles(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    samples: &[Sample],
    settings: &Settings,
    quadrupoles: Option<&Quadrupoles>,
) -> Result<Interpolation> {
    ctx.check_cancelled()?;
    if settings.grid.contains(&0) {
        return Err(invalid(
            "phonons.grid",
            "every division of the wave-vector grid must be at least one".into(),
        ));
    }
    let supercell = Supercell::new(crystal, diagonal_matrix(settings.grid))?;
    let primitive = supercell.primitive_atoms;
    check_masses(masses, primitive)?;
    let n = 3 * primitive;
    let points = supercell.commensurate_points();
    let largest = samples
        .iter()
        .flat_map(|s| s.matrix.iter().map(|z| z.abs()))
        .fold(0.0_f64, f64::max);
    for sample in samples {
        if sample.matrix.len() != n * n
            || sample.q.iter().any(|x| !x.is_finite())
            || sample
                .matrix
                .iter()
                .any(|z| !(z.re.is_finite() && z.im.is_finite()))
        {
            return Err(invalid(
                "phonons.samples",
                format!("every sample needs a finite wave vector and {n} x {n} finite elements"),
            ));
        }
    }
    // Hermitian samples, matched to the grid.
    let mut slots: Vec<Option<Vec<Complex>>> = vec![None; points.len()];
    let mut hermitian_defect = 0.0_f64;
    for sample in samples {
        let index = points
            .iter()
            .position(|&p| same(p, sample.q))
            .ok_or_else(|| {
                invalid(
                    "phonons.samples",
                    format!(
                        "the wave vector {:?} is not commensurate with the {:?} grid",
                        sample.q, settings.grid
                    ),
                )
            })?;
        if slots[index].is_some() {
            return Err(invalid(
                "phonons.samples",
                format!("two samples at the grid point {:?}", points[index]),
            ));
        }
        let m = &sample.matrix;
        let mut hermitian = vec![Complex::ZERO; n * n];
        for i in 0..n {
            hermitian_defect = hermitian_defect.max(m[i * n + i].im.abs());
            hermitian[i * n + i] = Complex::real(m[i * n + i].re);
            for j in 0..i {
                let (lower, upper) = (m[i * n + j], m[j * n + i]);
                hermitian_defect = hermitian_defect.max((lower - upper.conj()).abs());
                let mean = (lower + upper.conj()).scale(0.5);
                hermitian[i * n + j] = mean;
                hermitian[j * n + i] = mean.conj();
            }
        }
        slots[index] = Some(hermitian);
    }
    if hermitian_defect > SAMPLE_TOLERANCE * largest {
        return Err(invalid(
            "phonons.samples",
            format!(
                "a sample is not Hermitian: defect {hermitian_defect:.3e} against elements of \
                 {largest:.3e} Hartree/Bohr^2 (tolerance {SAMPLE_TOLERANCE:e})"
            ),
        ));
    }
    // Time reversal: complete and average the pairs.
    let partner: Vec<usize> = points
        .iter()
        .map(|&p| {
            points
                .iter()
                .position(|&r| same(r, p.map(|x| -x)))
                .unwrap_or(usize::MAX)
        })
        .collect();
    let mut completed = 0;
    let mut time_reversal_defect = 0.0_f64;
    let given: Vec<bool> = slots.iter().map(Option::is_some).collect();
    let mut matrices: Vec<Vec<Complex>> = Vec::with_capacity(points.len());
    for (index, &other) in partner.iter().enumerate() {
        let conjugate =
            |values: &[Complex]| -> Vec<Complex> { values.iter().map(|z| z.conj()).collect() };
        let value = match (given[index], other != usize::MAX && given[other]) {
            (true, true) => {
                let own = slots[index].as_deref().unwrap_or_default();
                let theirs = slots[other].as_deref().unwrap_or_default();
                let mut mean = Vec::with_capacity(n * n);
                for (a, b) in own.iter().zip(theirs) {
                    time_reversal_defect = time_reversal_defect.max((*a - b.conj()).abs());
                    mean.push((*a + b.conj()).scale(0.5));
                }
                mean
            }
            (true, false) => slots[index].clone().unwrap_or_default(),
            (false, true) => {
                completed += 1;
                conjugate(slots[other].as_deref().unwrap_or_default())
            }
            (false, false) => {
                return Err(invalid(
                    "phonons.samples",
                    format!(
                        "no sample at the grid point {:?} nor at its negative",
                        points[index]
                    ),
                ));
            }
        };
        matrices.push(value);
    }
    if time_reversal_defect > SAMPLE_TOLERANCE * largest {
        return Err(invalid(
            "phonons.samples",
            format!(
                "the samples at q and -q are not conjugate: defect {time_reversal_defect:.3e} \
                 against elements of {largest:.3e} Hartree/Bohr^2"
            ),
        ));
    }
    // The acoustic sum rule at Γ, on the total.
    let gamma_index = points.iter().position(|&p| same(p, [0.0; 3])).unwrap_or(0);
    let row_sums = |m: &[Complex]| -> f64 {
        let mut worst = 0.0_f64;
        for kappa in 0..primitive {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let sum: f64 = (0..primitive)
                        .map(|other| m[(3 * kappa + alpha) * n + 3 * other + beta].re)
                        .sum();
                    worst = worst.max(sum.abs());
                }
            }
        }
        worst
    };
    let acoustic_sum_defect = row_sums(&matrices[gamma_index]);
    let mut acoustic_sum_correction = 0.0_f64;
    if settings.correct_acoustic_sum {
        let corrected = project_translations(&matrices[gamma_index], primitive);
        for (a, b) in corrected.iter().zip(&matrices[gamma_index]) {
            acoustic_sum_correction = acoustic_sum_correction.max((*a - *b).abs());
        }
        matrices[gamma_index] = corrected;
    }
    let acoustic_sum_residual = row_sums(&matrices[gamma_index]);
    // The dipole–dipole term out.
    let dipoles = dipoles(ctx, crystal, settings, quadrupoles)?;
    if let Some(d) = &dipoles {
        for (point, matrix) in points.iter().zip(&mut matrices) {
            ctx.check_cancelled()?;
            let term = dipole_dipole(&crystal.lattice, &crystal.fractional, d, *point);
            for (m, t) in matrix.iter_mut().zip(&term) {
                *m = *m - *t;
            }
        }
    }
    // The transform onto the cells of the supercell.
    let atoms = supercell.atoms();
    let cells = supercell.cells();
    let scale = 1.0 / points.len() as f64;
    let mut values = vec![0.0; 9 * primitive * atoms];
    let mut imaginary_residual = 0.0_f64;
    for home in 0..primitive {
        for (other, image) in supercell.images.iter().enumerate() {
            let l = image.translation;
            let phases: Vec<Complex> = points
                .iter()
                .map(|q| {
                    let angle = -std::f64::consts::TAU
                        * (q[0] * f64::from(l[0])
                            + q[1] * f64::from(l[1])
                            + q[2] * f64::from(l[2]));
                    Complex::new(angle.cos(), angle.sin())
                })
                .collect();
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut sum = Complex::ZERO;
                    for (matrix, phase) in matrices.iter().zip(&phases) {
                        sum += matrix[(3 * home + alpha) * n + 3 * image.primitive + beta] * *phase;
                    }
                    let value = sum.scale(scale);
                    imaginary_residual = imaginary_residual.max(value.im.abs());
                    values[9 * (home * atoms + other) + 3 * alpha + beta] = value.re;
                }
            }
        }
    }
    debug_assert_eq!(cells, points.len());
    // Index symmetry of what the transform gave: Hermitian samples make it
    // exact to round-off.
    let mut index_symmetry_defect = 0.0_f64;
    for home in 0..primitive {
        for (other, image) in supercell.images.iter().enumerate() {
            // Φ_αβ(0κ; lκ′) against Φ_βα(0κ′; −lκ).
            let back = supercell.cell_of(image.translation.map(|x| -x)) * primitive + home;
            for alpha in 0..3 {
                for beta in 0..3 {
                    let a = values[9 * (home * atoms + other) + 3 * alpha + beta];
                    let b = values[9 * (image.primitive * atoms + back) + 3 * beta + alpha];
                    index_symmetry_defect = index_symmetry_defect.max((a - b).abs());
                }
            }
        }
    }
    let images = Images::new(&supercell)?;
    let mut force_constants = finish(
        Differenced {
            supercell,
            images,
            values,
            index_symmetry_defect,
            acoustic_sum_defect,
            residual_force: 0.0,
            evaluations: samples.len(),
        },
        crystal,
        masses,
        &force_constants::Settings {
            supercell: diagonal_matrix(settings.grid),
            step: 0.0,
            correct_acoustic_sum: false,
        },
    );
    force_constants.acoustic_sum_corrected = settings.correct_acoustic_sum;
    force_constants.acoustic_sum_correction = acoustic_sum_correction;
    force_constants.acoustic_sum_residual = acoustic_sum_residual;
    let with_quadrupoles = dipoles.as_ref().is_some_and(|d| d.quadrupoles.is_some());
    let omitted: Vec<String> = OMITTED
        .iter()
        .enumerate()
        .map(|(i, e)| {
            if i == 2 && with_quadrupoles {
                OMITTED_WITH_QUADRUPOLES
            } else {
                *e
            }
        })
        .chain(super::OMITTED[1..2].iter().copied())
        .map(ToString::to_string)
        .collect();
    force_constants.omitted.clone_from(&omitted);
    Ok(Interpolation {
        force_constants,
        dipoles,
        hermitian_defect,
        time_reversal_defect,
        completed,
        imaginary_residual,
        omitted,
    })
}

/// `P C P` with `P` removing the three uniform translations of the cell.
fn project_translations(matrix: &[Complex], primitive: usize) -> Vec<Complex> {
    let n = 3 * primitive;
    let count = primitive as f64;
    // Row sums r_κ = Σ_κ′ C_κκ′ and the total R = Σ_κ r_κ, 3 × 3 blocks.
    let mut rows = vec![[[Complex::ZERO; 3]; 3]; primitive];
    let mut columns = vec![[[Complex::ZERO; 3]; 3]; primitive];
    let mut total = [[Complex::ZERO; 3]; 3];
    for kappa in 0..primitive {
        for other in 0..primitive {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let value = matrix[(3 * kappa + alpha) * n + 3 * other + beta];
                    rows[kappa][alpha][beta] += value;
                    columns[other][alpha][beta] += value;
                    total[alpha][beta] += value;
                }
            }
        }
    }
    let mut out = matrix.to_vec();
    for kappa in 0..primitive {
        for other in 0..primitive {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let change = total[alpha][beta].scale(1.0 / (count * count))
                        - (rows[kappa][alpha][beta] + columns[other][alpha][beta])
                            .scale(1.0 / count);
                    out[(3 * kappa + alpha) * n + 3 * other + beta] += change;
                }
            }
        }
    }
    out
}

/// The mass-weighted dynamical matrix at `q` with the dipole–dipole term
/// restored; at `q = Γ` with a Cartesian `direction` its non-analytic limit
/// along it is added, and without one the analytic matrix is returned. The
/// second value is the Hermiticity defect of the short-ranged Fourier sum.
///
/// # Errors
/// Those of [`dynamical::matrix`]; a zero or non-finite direction.
pub fn matrix(
    interpolation: &Interpolation,
    q: [f64; 3],
    direction: Option<[f64; 3]>,
) -> Result<(Matrix<Complex>, f64)> {
    let (mut out, defect) = dynamical::matrix(&interpolation.force_constants, q)?;
    let Some(d) = &interpolation.dipoles else {
        return Ok((out, defect));
    };
    let fc = &interpolation.force_constants;
    let lattice = fc.supercell.primitive_lattice;
    let term = dipole_dipole(&lattice, &fc.primitive_fractional, d, q);
    let n = out.rows();
    let masses: Vec<f64> = fc
        .masses
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let at_gamma = q.iter().all(|x| (x - x.round()).abs() == 0.0);
    let limit = match direction {
        Some(direction) if at_gamma => {
            let norm = length(direction);
            if !norm.is_finite() || norm == 0.0 {
                return Err(invalid(
                    "phonons.direction",
                    "expected a finite, non-zero Cartesian direction".into(),
                ));
            }
            let unit = direction.map(|x| x / norm);
            let mut screening = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    screening += unit[a] * d.epsilon_infinity[a][b] * unit[b];
                }
            }
            let projected: Vec<[f64; 3]> = d
                .born_charges
                .iter()
                .map(|z| [0, 1, 2].map(|alpha| (0..3).map(|g| unit[g] * z[g][alpha]).sum()))
                .collect();
            let volume = det(&lattice).abs();
            let prefactor = 2.0 * std::f64::consts::TAU / (volume * screening);
            Some((prefactor, projected))
        }
        _ => None,
    };
    for i in 0..n {
        for j in i..n {
            let scale = 1.0 / (masses[i / 3] * masses[j / 3]).sqrt();
            let mut add = (term[i * n + j] + term[j * n + i].conj()).scale(0.5 * scale);
            if i == j {
                add = Complex::real(add.re);
            }
            if let Some((prefactor, projected)) = &limit {
                add += Complex::real(
                    prefactor * projected[i / 3][i % 3] * projected[j / 3][j % 3] * scale,
                );
            }
            let value = out.get(i, j) + add;
            out.set(i, j, value);
            out.set(j, i, value.conj());
        }
    }
    Ok((out, defect))
}

/// The modes at `q`, with the dipole–dipole term restored and, at Γ along a
/// `direction`, its non-analytic limit.
///
/// # Errors
/// As [`matrix`], and whatever [`hermitian::eigh`] returns.
pub fn solve(
    ctx: &Ctx,
    interpolation: &Interpolation,
    q: [f64; 3],
    direction: Option<[f64; 3]>,
) -> Result<Modes> {
    let (dynamical, hermitian_defect) = matrix(interpolation, q, direction)?;
    let (eigenvalues, eigenvectors) = hermitian::eigh(ctx, &dynamical)?;
    if eigenvalues.iter().any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "phonon interpolation".into(),
            message: "non-finite eigenvalue".into(),
        });
    }
    Ok(Modes {
        q,
        exact: interpolation.force_constants.supercell.is_commensurate(q),
        frequencies: eigenvalues
            .iter()
            .map(|v| dynamical::frequency(*v))
            .collect(),
        eigenvalues,
        eigenvectors,
        hermitian_defect,
        omitted: interpolation.omitted.clone(),
    })
}

/// Frequencies along a path, as [`super::dispersion::along`], with the
/// dipole–dipole term restored. A point at Γ takes the non-analytic limit
/// along the segment it lies on — the direction it is approached from, or
/// for the first point the direction it is left along.
///
/// # Errors
/// As [`super::dispersion::along`], and [`solve`]'s.
pub fn along(ctx: &Ctx, interpolation: &Interpolation, path: &Path) -> Result<Dispersion> {
    ctx.check_cancelled()?;
    let invalid_path = |message: String| invalid("phonons.path", message);
    if path.vertices.len() < 2 || path.intervals == 0 {
        return Err(invalid_path(
            "expected at least two vertices and one interval per segment".into(),
        ));
    }
    if !path.vertices.iter().flat_map(|v| v.q).all(f64::is_finite) {
        return Err(invalid_path("non-finite vertex".into()));
    }
    let count = (path.vertices.len() - 1)
        .checked_mul(path.intervals)
        .and_then(|n| n.checked_add(1))
        .filter(|n| *n <= MAX_PATH_POINTS)
        .ok_or_else(|| invalid_path(format!("more than {MAX_PATH_POINTS} points")))?;
    let to_fractional = inverse(&interpolation.force_constants.supercell.primitive_lattice)
        .ok_or_else(|| invalid_path("singular primitive lattice".into()))?;
    let mut out = Dispersion {
        points: Vec::with_capacity(count),
        distance: Vec::with_capacity(count),
        vertices: vec![(0, path.vertices[0].label.clone())],
        frequencies: Vec::with_capacity(count),
        exact: Vec::with_capacity(count),
        omitted: interpolation.omitted.clone(),
    };
    let direction_of = |from: [f64; 3], to: [f64; 3]| {
        let step = cartesian_wave_vector([0, 1, 2].map(|i| to[i] - from[i]), &to_fractional);
        (length(step) > 0.0).then_some(step)
    };
    let mut travelled = 0.0;
    let mut previous = path.vertices[0].q;
    let mut visit =
        |q: [f64; 3], direction: Option<[f64; 3]>, out: &mut Dispersion| -> Result<()> {
            ctx.check_cancelled()?;
            let step = [0, 1, 2].map(|i| q[i] - previous[i]);
            travelled += length(cartesian_wave_vector(step, &to_fractional));
            previous = q;
            let modes = solve(ctx, interpolation, q, direction)?;
            out.points.push(q);
            out.distance.push(travelled);
            out.frequencies.push(modes.frequencies);
            out.exact.push(modes.exact);
            Ok(())
        };
    visit(
        path.vertices[0].q,
        direction_of(path.vertices[0].q, path.vertices[1].q),
        &mut out,
    )?;
    for segment in path.vertices.windows(2) {
        let (from, to) = (segment[0].q, segment[1].q);
        let direction = direction_of(from, to);
        for step in 1..=path.intervals {
            let q = if step == path.intervals {
                to
            } else {
                let t = step as f64 / path.intervals as f64;
                [0, 1, 2].map(|i| from[i] + t * (to[i] - from[i]))
            };
            visit(q, direction, &mut out)?;
        }
        out.vertices
            .push((out.points.len() - 1, segment[1].label.clone()));
    }
    Ok(out)
}
