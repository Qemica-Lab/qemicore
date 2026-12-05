//! Harmonic vibrational analysis: the check that a stationary point is a minimum.
//! Modified 2026-09-28: share native storage pricing and clarify curvature scope.
//!
//! # What the number means
//!
//! Diagonalizing the mass-weighted Hessian gives `3N` eigenvalues. Six of them
//! (five for a linear molecule) belong to rigid-body motion and are zero
//! because the energy does not change under translation or rotation. The rest
//! are force constants divided by reduced masses, and their square roots are
//! the harmonic frequencies.
//!
//! At a stationary point, a resolved **negative** eigenvalue means the energy
//! falls in both directions along that mode. Its square root is imaginary,
//! reported here as a negative wavenumber. One imaginary non-rigid mode is
//! consistent with a first-order saddle; more with a higher-order saddle.
//! Zero alone does not certify stationarity or resolve flat directions.
//!
//! This is the only thing that distinguishes those cases. A converged
//! optimization reports small forces at all of them.
//!
//! # Mass weighting is not a detail
//!
//! The eigenvalue problem is solved in `q = √m · x`, not in `x`. Two
//! consequences, and both are places to be quietly wrong:
//!
//! - The Hessian must be divided by `√(m_i m_j)`, element by element, **not**
//!   by a single reduced mass afterwards.
//! - The rigid-body subspace changes. In mass-weighted coordinates a uniform
//!   translation is `(√m₁,√m₁,√m₁,√m₂,…)`, not `(1,1,1,1,…)`, and rotations are
//!   generated about the centre of mass rather than the centroid. Projecting
//!   the *Cartesian* rigid modes out of a mass-weighted Hessian removes six
//!   directions that are not the right six, and mixes rigid-body motion into
//!   the frequencies it reports. [`crate::project::RigidModes::mass_weighted`]
//!   is the constructor that gets this right, and it exists separately from the
//!   Cartesian one precisely so the two cannot be confused.
//!
//! # Classifying the rigid modes
//!
//! After projection the rigid-body eigenvalues are zero, so the obvious rule is
//! "discard the six closest to zero". That rule fails on exactly the molecules
//! where it matters: a floppy torsion at 10 cm⁻¹ has a smaller eigenvalue than a
//! rigid mode carrying numerical noise, so the real mode is thrown away and a
//! spurious one reported in its place — with no symptom except a frequency list
//! that is subtly wrong.
//!
//! Modes are classified by **overlap with the rigid-body subspace** instead,
//! which is unambiguous.
//!
//! # The rigid-body diagnostic has to come from the unprojected matrix
//!
//! [`Vibrations::rigid`] reports the curvature along the rigid-body directions,
//! and it is taken from the mass-weighted Hessian **before** projection —
//! `vᵀH̃v` for each rigid mode, not the eigenvalues of the projected matrix.
//!
//! The distinction is the difference between a diagnostic and a decoration.
//! After projection those directions are in the kernel by construction, so
//! their eigenvalues are zero for *any* input: a Hessian taken at a wildly
//! non-stationary geometry reports six perfect zeros and looks reassuring. The
//! first version of this module did exactly that, and it was caught by running
//! frequencies at an unoptimized structure and noticing that the check which
//! was supposed to fail did not.
//!
//! Taken from the unprojected matrix the quantity means something: rotating a
//! strained structure *does* change its energy, so a rigid-body Rayleigh
//! quotient is zero at a stationary point and not otherwise. It is the free
//! measure that says whether the frequencies below are frequencies of anything.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use crate::project::RigidModes;

/// Fraction of an eigenvector that must lie in the rigid-body subspace for it
/// to count as rigid-body motion.
///
/// A half. After projection the split is essentially total — a rigid mode is
/// over 0.999 and a vibration under 0.001 — so nothing sits near the boundary
/// and the exact value is not load-bearing. It is a classifier, not a
/// threshold to tune.
const RIGID_OVERLAP: f64 = 0.5;

/// The harmonic modes of one structure.
#[derive(Debug, Clone)]
pub struct Vibrations {
    /// Harmonic wavenumbers in cm⁻¹, ascending, rigid-body modes removed.
    ///
    /// An imaginary frequency is reported as a **negative** wavenumber, which
    /// is the universal convention and is why this is not a list of magnitudes.
    pub wavenumbers: Vec<f64>,
    /// Cartesian displacement patterns in exactly the wavenumber order.
    pub normal_modes: Vec<NormalMode>,
    /// How many of them are imaginary.
    pub imaginary: usize,
    /// Curvature along the rigid-body directions, as wavenumbers.
    ///
    /// `vᵀH̃v` for each rigid mode of the **unprojected** mass-weighted Hessian.
    /// Zero at a stationary point with an exact Hessian, and not otherwise —
    /// which is what makes it a check rather than a formality. Taking it from
    /// the projected matrix instead would report zero for every input; see the
    /// module documentation.
    pub rigid: Vec<f64>,
    /// Zero-point vibrational energy, in Hartree.
    ///
    /// `½ Σ hν` over the **real** modes. An imaginary mode contributes nothing:
    /// it is not an oscillation and has no zero-point level, and folding its
    /// magnitude in — which is what happens if the sign is dropped before the
    /// sum — inflates the ZPE of every transition state.
    pub zero_point_energy: f64,
}

/// One harmonic mode in the input Cartesian frame and atom order.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalMode {
    /// Dimensionless direction, normalized so `Σ_atom,axis d² = 1`.
    /// Multiply by an amplitude in bohr to displace the geometry. This is not
    /// a thermal or zero-point amplitude. The largest absolute component is
    /// positive (lowest flattened atom/axis index breaks ties). Degenerate
    /// eigenspaces have no unique mode-by-mode correspondence after rotation
    /// or geometry changes; compare their spans instead.
    pub displacements: Vec<[f64; 3]>,
    /// Effective mode mass in electron masses: `1 / Σ(q_i²/m_i)`, with the
    /// mass-weighted eigenvector `q` normalized to one. Equivalently `Σm_i d_i²`.
    /// This convention need not equal a diatomic bond-coordinate reduced mass.
    pub reduced_mass: f64,
}

impl Vibrations {
    /// Whether there are no imaginary non-rigid modes. The historical name is
    /// conditional: stationarity and resolved curvatures must be checked
    /// separately; this boolean alone does not certify a local minimum.
    #[must_use]
    pub fn is_minimum(&self) -> bool {
        self.imaginary == 0
    }
}

/// Mode-resolved harmonic infrared data. Nonpositive modes have no band.
#[derive(Debug, Clone, PartialEq)]
pub struct Infrared {
    /// d(mu)/dQ in e/sqrt(m_e), with Q in bohr*sqrt(m_e).
    pub dipole_derivatives: Vec<Option<[f64; 3]>>,
    /// Integrated absorption strengths in km/mol, in normal-mode order.
    pub intensities: Vec<Option<f64>>,
    /// Callback evaluations: two dipoles or one directional response per positive mode.
    pub evaluations: usize,
}

/// Analytic-response bands with large output allocations reserved until drop.
#[derive(Debug)]
pub struct InfraredResponse<'a> {
    /// Mass-normalized derivatives, intensities and actual response-call count.
    pub bands: Infrared,
    _memory: Reservation<'a>,
}

/// Compute harmonic IR strengths from supplied fixed-origin dipole derivatives.
///
/// The callback receives a Euclidean-unit Cartesian nuclear direction and must
/// return d(mu)/ds in e at the reference geometry, including nuclear, basis and
/// relaxed density response. It is called once per positive mode, never for
/// nonpositive modes. Modes, geometry, electronic level and isotope masses must
/// agree; that physical correspondence is the caller's responsibility.
/// d(mu)/dQ = d(mu)/ds / sqrt(effective mass in electron masses). No displacement,
/// frequency scale, numerical differentiation or broadening is applied here.
/// Individual degenerate-mode intensities depend on the chosen eigenbasis;
/// compare their subspace sum. Callback storage is additional to returned bands.
///
/// # Errors
/// Refuses malformed modes/geometry, nonfinite callback values or intensities,
/// cancellation and memory exhaustion. Propagates callback failures without
/// partial success. Output at or above the workspace accounting threshold stays
/// reserved until drop; smaller outputs are checked but not charged.
pub fn infrared_response<'a, F>(
    ctx: &'a Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    mut response: F,
) -> Result<InfraredResponse<'a>>
where
    F: FnMut(&Ctx, &[[f64; 3]]) -> Result<[f64; 3]>,
{
    let memory = admit_spectroscopy(ctx, mol, modes, "infrared_response", 64)?;
    let stage = ctx.stage("infrared_response");
    let ctx = &*stage;
    let mut bands = Infrared {
        dipole_derivatives: Vec::with_capacity(modes.normal_modes.len()),
        intensities: Vec::with_capacity(modes.normal_modes.len()),
        evaluations: 0,
    };
    for (index, (&wavenumber, mode)) in modes
        .wavenumbers
        .iter()
        .zip(&modes.normal_modes)
        .enumerate()
    {
        ctx.check_cancelled()?;
        if wavenumber <= 0. {
            bands.dipole_derivatives.push(None);
            bands.intensities.push(None);
            continue;
        }
        let raw = response(ctx, &mode.displacements)?;
        ctx.check_cancelled()?;
        let derivative = raw.map(|v| v / mode.reduced_mass.sqrt());
        let intensity = qemicore_common::units::KM_MOL_PER_AU_IR
            * derivative.iter().map(|v| v * v).sum::<f64>();
        if raw.iter().chain(&derivative).any(|v| !v.is_finite()) || !intensity.is_finite() {
            return Err(QError::Numeric {
                operation: "infrared_response".into(),
                message: "nonfinite dipole response or harmonic intensity".into(),
            });
        }
        bands.dipole_derivatives.push(Some(derivative));
        bands.intensities.push(Some(intensity));
        bands.evaluations += 1;
        ctx.progress(
            None,
            None,
            Some((index + 1) as f64 / modes.normal_modes.len() as f64),
        );
    }
    ctx.check_cancelled()?;
    Ok(InfraredResponse {
        bands,
        _memory: memory,
    })
}

/// Validate the opt-in mode displacement in bohr.
///
/// # Errors
/// Returns `InvalidInput` outside the finite numerical domain 1e-5..=0.05.
pub fn validate_ir_step(step: f64) -> Result<()> {
    validate_spectroscopy_step(step, "engine.ir_step")
}

/// Validate the Raman mode displacement in bohr.
///
/// # Errors
/// Returns `InvalidInput` outside the finite numerical domain 1e-5..=0.05.
pub fn validate_raman_step(step: f64) -> Result<()> {
    validate_spectroscopy_step(step, "engine.raman_step")
}

fn validate_spectroscopy_step(step: f64, field: &str) -> Result<()> {
    if !step.is_finite() || !(1e-5..=0.05).contains(&step) {
        return Err(QError::InvalidInput {
            field: field.into(),
            message: "provide a finite normal-mode displacement in 1e-5..=0.05 bohr".into(),
        });
    }
    Ok(())
}

/// Compute harmonic IR strengths by central differences along real modes.
///
/// The callback must reconverge the electronic state and return a dipole in
/// e*bohr about ONE FIXED origin in the input frame, including for ions. Modes
/// must belong to `mol` at the same electronic level and isotope masses.
/// For a Euclidean-unit direction d and effective mass m, Q = sqrt(m)*s:
/// d(mu)/dQ = [mu(R+h*d)-mu(R-h*d)]/(2*h*sqrt(m)). The common unit conversion
/// multiplies its squared norm. No empirical frequency scale is applied.
///
/// Mode order and phase are retained. Degenerate-mode individual derivatives
/// depend on the chosen eigenbasis; compare summed intensities of the subspace.
/// This costs two callback evaluations per positive mode, none for rigid,
/// imaginary or zero modes. O(h²) truncation and SCF noise are not error bounds.
///
/// # Errors
/// Refuses invalid steps, malformed modes, nonfinite dipoles/results, memory
/// exhaustion and cancellation. Propagates callback failures without partial
/// success. Large temporary geometry/output storage is admitted before calls.
pub fn infrared<F>(
    ctx: &Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    step: f64,
    dipole: F,
) -> Result<Infrared>
where
    F: Fn(&Ctx, &Molecule) -> Result<[f64; 3]>,
{
    ctx.check_cancelled()?;
    validate_ir_step(step)?;
    let _reservation = admit_spectroscopy(ctx, mol, modes, "infrared", 64)?;
    let stage = ctx.stage("infrared");
    let ctx = &*stage;
    let mut result = Infrared {
        dipole_derivatives: Vec::with_capacity(modes.normal_modes.len()),
        intensities: Vec::with_capacity(modes.normal_modes.len()),
        evaluations: 0,
    };
    for (index, (wavenumber, mode)) in modes
        .wavenumbers
        .iter()
        .zip(&modes.normal_modes)
        .enumerate()
    {
        ctx.check_cancelled()?;
        if *wavenumber <= 0.0 {
            result.dipole_derivatives.push(None);
            result.intensities.push(None);
            continue;
        }
        let plus = displaced_response(ctx, mol, mode, step, &dipole, "infrared")?;
        let minus = displaced_response(ctx, mol, mode, -step, &dipole, "infrared")?;
        ctx.check_cancelled()?;
        let derivative = std::array::from_fn::<_, 3, _>(|a| {
            ((plus[a] - minus[a]) / (2.0 * step)) / mode.reduced_mass.sqrt()
        });
        let intensity = qemicore_common::units::KM_MOL_PER_AU_IR
            * derivative.iter().map(|d| d * d).sum::<f64>();
        if derivative.iter().any(|d| !d.is_finite()) || !intensity.is_finite() {
            return Err(QError::Numeric {
                operation: "infrared".into(),
                message: "nonfinite normal-coordinate dipole derivative or intensity".into(),
            });
        }
        result.dipole_derivatives.push(Some(derivative));
        result.intensities.push(Some(intensity));
        result.evaluations += 2;
        ctx.progress(
            None,
            None,
            Some((index + 1) as f64 / modes.normal_modes.len() as f64),
        );
    }
    ctx.check_cancelled()?;
    Ok(result)
}

fn admit_spectroscopy<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    label: &str,
    bytes_per_mode: u64,
) -> Result<Reservation<'a>> {
    ctx.check_cancelled()?;
    mol.validate()?;
    if mol.atoms.iter().any(|a| {
        [a.position.x, a.position.y, a.position.z]
            .iter()
            .any(|v| !v.is_finite())
    }) {
        return Err(QError::InvalidInput {
            field: format!("{label}.geometry"),
            message: "require finite input coordinates".into(),
        });
    }
    let invalid = || {
        QError::InvalidInput {
        field: format!("{label}.modes"),
        message: "require finite frequencies, matching atom/mode counts, unit directions and positive finite effective masses".into(),
    }
    };
    if modes.wavenumbers.len() != modes.normal_modes.len()
        || modes.wavenumbers.len() > mol.atoms.len().saturating_mul(3)
        || modes.wavenumbers.iter().any(|w| !w.is_finite())
    {
        return Err(invalid());
    }
    for mode in &modes.normal_modes {
        ctx.check_cancelled()?;
        let norm: f64 = mode.displacements.iter().flatten().map(|d| d * d).sum();
        if mode.displacements.len() != mol.atoms.len()
            || !norm.is_finite()
            || (norm - 1.0).abs() > 1e-8
            || !mode.reduced_mass.is_finite()
            || mode.reduced_mass <= 0.0
        {
            return Err(invalid());
        }
    }
    let bytes = (mol.atoms.len() as u64)
        .checked_mul(128)
        .and_then(|n| {
            (modes.normal_modes.len() as u64)
                .checked_mul(bytes_per_mode)
                .and_then(|m| n.checked_add(m))
        })
        .ok_or_else(invalid)?;
    ctx.memory().check(bytes)?;
    Reservation::new(ctx, bytes)
}

fn displaced_response<F, const K: usize>(
    ctx: &Ctx,
    mol: &Molecule,
    mode: &NormalMode,
    step: f64,
    response: &F,
    label: &str,
) -> Result<[f64; K]>
where
    F: Fn(&Ctx, &Molecule) -> Result<[f64; K]>,
{
    ctx.check_cancelled()?;
    let mut displaced = mol.clone();
    let mut changed = false;
    for (atom, direction) in displaced.atoms.iter_mut().zip(&mode.displacements) {
        let before = atom.position;
        atom.position = qemicore_mol::Point::bohr(
            before.x + step * direction[0],
            before.y + step * direction[1],
            before.z + step * direction[2],
        );
        changed |= atom.position != before;
    }
    displaced.validate()?;
    if !changed
        || displaced.atoms.iter().any(|a| {
            [a.position.x, a.position.y, a.position.z]
                .iter()
                .any(|v| !v.is_finite())
        })
    {
        return Err(QError::InvalidInput {
            field: format!("{label}.geometry"),
            message: "mode displacement is not representable at these coordinates".into(),
        });
    }
    let value = response(ctx, &displaced)?;
    ctx.check_cancelled()?;
    if value.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: if label == "infrared" {
                "infrared.dipole"
            } else {
                "raman.response"
            }
            .into(),
            message: if label == "infrared" {
                "dipole callback returned a nonfinite component"
            } else {
                "response callback returned a nonfinite component"
            }
            .into(),
        });
    }
    Ok(value)
}

/// Static, harmonic Raman activities and polarized-light depolarization ratios.
#[derive(Debug, Clone, PartialEq)]
pub struct Raman {
    /// d(alpha)/dQ in a0^2/sqrt(m_e); null for nonpositive frequencies.
    pub polarizability_derivatives: Vec<Option<[[f64; 3]; 3]>>,
    /// 45*mean²+7*anisotropy² in Angstrom^4/u, not a scattering cross section.
    pub activities: Vec<Option<f64>>,
    /// Perpendicular/parallel ratio for linearly polarized incident light.
    /// Null for a zero activity (undefined 0/0) or a nonpositive frequency.
    pub depolarization_ratios: Vec<Option<f64>>,
    /// Number of polarizability callbacks, two per positive mode for finite
    /// differences and zero for supplied-gradient isotope composition.
    pub evaluations: usize,
}

/// Difference static polarizabilities along real harmonic modes.
///
/// The callback must rebuild and reconverge the same electronic model at every
/// displaced geometry and return a finite symmetric static tensor in a0^3,
/// in the INPUT frame. Modes must belong to that molecule/model and its actual
/// isotope masses. d(alpha)/dQ divides the unit-Cartesian derivative by the
/// square root of its effective mass in m_e. Activities are 45*mean²+7*gamma²;
/// rho = 3*gamma²/(45*mean²+4*gamma²), for linearly polarized incident light.
/// No laser frequency, resonance, thermal populations, broadening or calibrated
/// error bar is supplied. Thermochemical frequency scaling is not applied.
/// Degenerate-mode activities should be summed over the subspace.
///
/// # Errors
/// Refuses invalid steps/modes/geometries, nonfinite or nonsymmetric response
/// tensors and nonfinite derived quantities; propagates callback failures,
/// cancellation and scoped memory refusal without partial results.
pub fn raman<F>(
    ctx: &Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    step: f64,
    polarizability: F,
) -> Result<Raman>
where
    F: Fn(&Ctx, &Molecule) -> Result<[[f64; 3]; 3]>,
{
    ctx.check_cancelled()?;
    validate_raman_step(step)?;
    let _reservation = admit_spectroscopy(ctx, mol, modes, "raman", 128)?;
    let stage = ctx.stage("raman");
    let ctx = &*stage;
    let mut result = Raman {
        polarizability_derivatives: Vec::with_capacity(modes.normal_modes.len()),
        activities: Vec::with_capacity(modes.normal_modes.len()),
        depolarization_ratios: Vec::with_capacity(modes.normal_modes.len()),
        evaluations: 0,
    };
    let response = |c: &Ctx, m: &Molecule| -> Result<[f64; 9]> {
        let tensor = polarizability(c, m)?;
        let scale = tensor.iter().flatten().fold(1.0_f64, |s, v| s.max(v.abs()));
        if tensor.iter().flatten().any(|v| !v.is_finite())
            || (0..3).any(|i| (0..3).any(|j| (tensor[i][j] - tensor[j][i]).abs() > 1e-10 * scale))
        {
            return Err(QError::Numeric {
                operation: "raman.response".into(),
                message: "require a finite symmetric static polarizability tensor".into(),
            });
        }
        Ok(std::array::from_fn(|k| {
            0.5 * tensor[k / 3][k % 3] + 0.5 * tensor[k % 3][k / 3]
        }))
    };
    for (index, (frequency, mode)) in modes
        .wavenumbers
        .iter()
        .zip(&modes.normal_modes)
        .enumerate()
    {
        ctx.check_cancelled()?;
        if *frequency <= 0.0 {
            result.polarizability_derivatives.push(None);
            result.activities.push(None);
            result.depolarization_ratios.push(None);
            continue;
        }
        let plus = displaced_response(ctx, mol, mode, step, &response, "raman")?;
        let minus = displaced_response(ctx, mol, mode, -step, &response, "raman")?;
        let derivative = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                ((plus[3 * i + j] - minus[3 * i + j]) / (2.0 * step)) / mode.reduced_mass.sqrt()
            })
        });
        let (activity, ratio) = raman_invariants(&derivative)?;
        result.polarizability_derivatives.push(Some(derivative));
        result.activities.push(Some(activity));
        result.depolarization_ratios.push(ratio);
        result.evaluations += 2;
        ctx.progress(
            None,
            None,
            Some((index + 1) as f64 / modes.normal_modes.len() as f64),
        );
    }
    ctx.check_cancelled()?;
    Ok(result)
}

pub(crate) fn raman_invariants(a: &[[f64; 3]; 3]) -> Result<(f64, Option<f64>)> {
    let mean = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let gamma2 = 0.5
        * ((a[0][0] - a[1][1]).powi(2) + (a[0][0] - a[2][2]).powi(2) + (a[1][1] - a[2][2]).powi(2))
        + 3.0 * (a[0][1].powi(2) + a[0][2].powi(2) + a[1][2].powi(2));
    let isotropic = 45.0 * mean * mean;
    let activity = (isotropic + 7.0 * gamma2) * qemicore_common::units::ANGSTROM4_U_PER_AU_RAMAN;
    let denominator = isotropic + 4.0 * gamma2;
    // Equivalent to 3*gamma²/denominator, with the physical upper limit
    // preserved under rounding even for a purely anisotropic tensor.
    let ratio = (denominator > 0.0).then(|| 0.75 * (4.0 * gamma2 / denominator));
    if a.iter().flatten().any(|v| !v.is_finite())
        || !activity.is_finite()
        || !denominator.is_finite()
        || ratio.is_some_and(|r| !r.is_finite())
    {
        return Err(QError::Numeric {
            operation: "raman".into(),
            message: "nonfinite polarizability derivative or Raman invariant".into(),
        });
    }
    Ok((activity, ratio))
}

/// Analyse a Hessian at a geometry.
///
/// `hessian` is `3N × 3N` in Hartree per Bohr², as [`crate::hessian::build`]
/// returns it.
///
/// # Errors
/// Returns [`qemicore_common::QError::InvalidInput`] if the Hessian is not
/// `3N × 3N`, propagates the mass lookup for an element outside the tabulated
/// range, and propagates [`eigh`]'s failures. Non-finite geometry/Hessians,
/// asymmetric Hessians and ambiguous rigid/vibrational separation are refused.
/// Cancellation and peak-workspace admission are checked before allocation.
/// The reservation covers this call; returned vectors are caller-owned, not
/// persistently charged after return (as with the returned Hessian matrices).
pub fn run(ctx: &Ctx, mol: &Molecule, hessian: &Matrix<f64>) -> Result<Vibrations> {
    analyze(ctx, mol, hessian, None)
}

/// Analyze the same electronic Hessian with explicit per-atom masses in u.
/// No electronic calculation or isotope lookup is performed.
///
/// # Errors
/// Propagates invalid mass arrays and all numerical/resource errors of [`run`].
pub fn run_with_masses(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    masses_u: &[f64],
) -> Result<Vibrations> {
    analyze(ctx, mol, hessian, Some(masses_u))
}

fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    requested: Option<&[f64]>,
) -> Result<Vibrations> {
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    let _workspace = admit(ctx, mol, hessian)?;

    let masses: Vec<_> = qemicore_mol::molecule::masses_u(mol, requested)?
        .into_iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();

    // Mass-weight, then project. The order matters: the projector is built in
    // mass-weighted coordinates and applied to the mass-weighted matrix.
    let roots: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let mut weighted = Matrix::zeros(n, n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            weighted.set(i, j, hessian.get(i, j) / (roots[i / 3] * roots[j / 3]));
        }
    }

    let modes = RigidModes::mass_weighted(mol, &masses);
    let projector = modes.projector();
    let mut projected = projector.matmul(&weighted)?.matmul(&projector)?;
    // The triple product is symmetric in exact arithmetic and off by a few ulp
    // in floating point; `eigh` refuses a matrix that is not symmetric to 1e-9,
    // which would be a refusal correct about the input and useless about why.
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (projected.get(i, j) + projected.get(j, i));
            projected.set(i, j, mean);
            projected.set(j, i, mean);
        }
    }

    // From `weighted`, not `projected`: the projected matrix annihilates these
    // directions by construction and would report zero for any input at all.
    let rigid: Vec<f64> = modes
        .rayleigh(&weighted)
        .into_iter()
        .map(to_wavenumber)
        .collect();

    // Jacobi uses an absolute stopping threshold. Harmonic force constants can
    // be much smaller than one, so solve at unit matrix scale to retain accurate
    // eigenvectors as well as frequencies, without purging or repairing modes.
    if !projected.all_finite() {
        return Err(QError::Numeric {
            operation: "vibrations".into(),
            message: "nonfinite projected mass-weighted Hessian".into(),
        });
    }
    let mut eigen_scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            eigen_scale = eigen_scale.max(projected.get(i, j).abs());
        }
    }
    if eigen_scale == 0. {
        eigen_scale = 1.;
    }
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            projected.set(i, j, projected.get(i, j) / eigen_scale);
        }
    }
    let (mut values, vectors) = eigh(ctx, &projected)?;
    for value in &mut values {
        *value *= eigen_scale;
        if !value.is_finite() {
            return Err(QError::Numeric {
                operation: "vibrations".into(),
                message: "unrepresentable mass-weighted Hessian eigenvalue".into(),
            });
        }
    }
    let mut wavenumbers = Vec::new();
    let mut retained = Vec::new();
    for (k, eigenvalue) in values.iter().enumerate() {
        if modes.rigid_fraction(vectors.column(k)) <= RIGID_OVERLAP {
            wavenumbers.push(to_wavenumber(*eigenvalue));
            retained.push(k);
        }
    }
    if retained.len() != n - modes.count() {
        return Err(qemicore_common::QError::Numeric {
            operation: "vibrations".into(),
            message: "ambiguous rigid/vibrational separation: unresolved zero modes; check the geometry and Hessian".into(),
        });
    }
    let normal_modes = cartesian_modes(ctx, &vectors, &roots, &retained)?;

    let imaginary = wavenumbers.iter().filter(|v| **v < 0.0).count();
    let zero_point_energy = 0.5
        * wavenumbers
            .iter()
            .filter(|v| **v > 0.0)
            .map(|v| v / WAVENUMBERS_PER_HARTREE)
            .sum::<f64>();

    Ok(Vibrations {
        wavenumbers,
        normal_modes,
        imaginary,
        rigid,
        zero_point_energy,
    })
}

/// Validate before allocation and reserve a conservative peak including output.
fn admit<'a>(ctx: &'a Ctx, mol: &Molecule, hessian: &Matrix<f64>) -> Result<Reservation<'a>> {
    ctx.check_cancelled()?;
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    if hessian.rows() != n || hessian.cols() != n {
        return Err(qemicore_common::QError::InvalidInput {
            field: "hessian".into(),
            message: format!(
                "expected {n}x{n} for {atoms} atoms, got {}x{}",
                hessian.rows(),
                hessian.cols()
            ),
        });
    }
    if atoms == 0
        || mol.atoms.iter().any(|atom| {
            [atom.position.x, atom.position.y, atom.position.z]
                .iter()
                .any(|x| !x.is_finite())
        })
        || !hessian.all_finite()
        || !hessian.is_symmetric(1e-9)
    {
        return Err(qemicore_common::QError::InvalidInput {
            field: "vibrations".into(),
            message: "a nonempty finite geometry and finite symmetric Hessian are required".into(),
        });
    }
    Reservation::new(ctx, workspace_bytes(atoms)?)
}

/// Conservative call-time peak for native mode analysis, including its output.
/// This neither validates a Hessian nor reserves returned vectors after the call.
/// An owned consumer must separately retain an output envelope.
///
/// # Errors
/// Refuses empty shapes and unrepresentable workspace sizes.
pub fn workspace_bytes(atoms: usize) -> Result<u64> {
    // Projections, eigensolver copies, mode output and linear vectors. Keep
    // native admission and whole-job planning on the same arithmetic.
    let n = u64::try_from(atoms)
        .ok()
        .filter(|n| *n > 0)
        .and_then(|n| n.checked_mul(3));
    n.and_then(|n| {
        n.checked_mul(n)
            .and_then(|v| v.checked_mul(12 * 8))
            .and_then(|v| {
                n.checked_mul(40 * 8)
                    .and_then(|linear| v.checked_add(linear))
            })
    })
    .filter(|bytes| isize::try_from(*bytes).is_ok())
    .ok_or_else(|| qemicore_common::QError::InvalidInput {
        field: "vibrations".into(),
        message: "empty shape or workspace size overflow".into(),
    })
}

/// Undo mass weighting, normalize in Cartesian space, then fix that space's phase.
fn cartesian_modes(
    ctx: &Ctx,
    vectors: &Matrix<f64>,
    roots: &[f64],
    retained: &[usize],
) -> Result<Vec<NormalMode>> {
    let n = vectors.rows();
    let atoms = roots.len();
    let mut cartesian = Matrix::zeros(n, retained.len());
    let mut reduced_masses = Vec::with_capacity(retained.len());
    for (column, &k) in retained.iter().enumerate() {
        ctx.check_cancelled()?;
        let norm2: f64 = (0..n)
            .map(|i| (vectors.get(i, k) / roots[i / 3]).powi(2))
            .sum();
        let norm = norm2.sqrt();
        if !norm.is_finite() || norm <= 0.0 || !norm2.recip().is_finite() {
            return Err(qemicore_common::QError::Numeric {
                operation: "vibrational normal modes".into(),
                message: "invalid Cartesian mode normalization".into(),
            });
        }
        reduced_masses.push(norm2.recip());
        for i in 0..n {
            cartesian.set(i, column, vectors.get(i, k) / roots[i / 3] / norm);
        }
    }
    qemicore_tensor::linalg::fix_phase(&mut cartesian);
    Ok(reduced_masses
        .into_iter()
        .enumerate()
        .map(|(k, reduced_mass)| NormalMode {
            displacements: (0..atoms)
                .map(|a| std::array::from_fn(|axis| cartesian.get(3 * a + axis, k)))
                .collect(),
            reduced_mass,
        })
        .collect())
}

/// A mass-weighted Hessian eigenvalue as a wavenumber, negative when imaginary.
///
/// `ν̃ = √λ · E_h/(hc)`. The square root of an eigenvalue in
/// `E_h/(a₀² mₑ)` is an angular frequency in atomic units, and multiplying by a
/// Hartree in cm⁻¹ converts it — the `2π` and the speed of light are both
/// inside that one constant, which is why there is no factor of `2π` anywhere
/// in this file.
fn to_wavenumber(eigenvalue: f64) -> f64 {
    let magnitude = eigenvalue.abs().sqrt() * WAVENUMBERS_PER_HARTREE;
    if eigenvalue < 0.0 {
        -magnitude
    } else {
        magnitude
    }
}

#[cfg(test)]
mod response_tests;

pub mod soft_modes;
pub mod uncertainty;

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    #[test]
    fn shared_mode_workspace_quote_matches_native_admission_and_checks_overflow() {
        assert!(workspace_bytes(0).is_err());
        assert!(workspace_bytes(usize::MAX).is_err());
        assert_eq!(workspace_bytes(2).unwrap(), 12 * 6 * 6 * 8 + 6 * 40 * 8);
        let atoms = (0..48)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let mol = Molecule::new(atoms, 0, 1).unwrap();
        let bytes = workspace_bytes(mol.len()).unwrap();
        let matrix = Matrix::identity(144);
        let exact = Ctx::new().with_memory_limit(bytes);
        assert_eq!(run(&exact, &mol, &matrix).unwrap().normal_modes.len(), 139);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(&short, &mol, &matrix).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 0);
        assert_eq!(short.memory().used(), 0);
    }

    fn diatomic(symbol: &str, separation: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom"),
                Atom::new(symbol, Point::bohr(0.0, 0.0, separation)).expect("atom"),
            ],
            0,
            1,
        )
        .expect("diatomic")
    }

    /// The Cartesian Hessian of a spring of constant `k` along z.
    fn spring(k: f64) -> Matrix<f64> {
        let mut h = Matrix::zeros(6, 6);
        h.set(2, 2, k);
        h.set(5, 5, k);
        h.set(2, 5, -k);
        h.set(5, 2, -k);
        h
    }

    #[test]
    fn infrared_linear_dipole_matches_mass_normalization_and_phase() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run_with_masses(&ctx, &mol, &spring(0.35), &[1.0, 2.0]).unwrap();
        let calls = std::cell::Cell::new(0);
        let dipole = |_: &Ctx, m: &Molecule| {
            calls.set(calls.get() + 1);
            let r = m.atoms[1].position.z - m.atoms[0].position.z;
            Ok([2.0 * r, -r, 0.5 * r])
        };
        let ir = infrared(&ctx, &mol, &modes, 0.005, dipole).unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(ir.evaluations, 2);
        let d = ir.dipole_derivatives[0].unwrap();
        // For mu = a*(z2-z1), |dmu/dQ|² = |a|² / bond reduced mass.
        let mu = (2.0 / 3.0) * ELECTRON_MASSES_PER_U;
        assert!((d.iter().map(|v| v * v).sum::<f64>() - 5.25 / mu).abs() < 1e-14);
        // Independent atomic-unit expression N_A*pi*alpha²*a0/3, avoiding
        // the SI epsilon_0/e/m_e expression used by the production constant.
        let atomic_conversion = 6.022_140_76e23
            * std::f64::consts::PI
            * 7.297_352_569_3e-3_f64.powi(2)
            * 5.291_772_109_03e-11
            / 3000.0;
        assert!((qemicore_common::units::KM_MOL_PER_AU_IR / atomic_conversion - 1.0).abs() < 1e-9);
        // In (Debye/Angstrom)^2/u this is 42.2561 with CODATA 2018;
        // the often-quoted older 42.255 uses older constants/conventions.
        let factor = qemicore_common::units::KM_MOL_PER_AU_IR
            / ELECTRON_MASSES_PER_U
            / (qemicore_common::units::DEBYE_PER_AU_DIPOLE
                * qemicore_common::units::BOHR_PER_ANGSTROM)
                .powi(2);
        assert!((factor - 42.2561).abs() < 0.0001);
        let mut flipped = modes.clone();
        for c in flipped.normal_modes[0].displacements.iter_mut().flatten() {
            *c = -*c;
        }
        let reverse = infrared(&ctx, &mol, &flipped, 0.005, dipole).unwrap();
        assert_eq!(
            reverse.dipole_derivatives[0].unwrap().map(f64::to_bits),
            d.map(|v| (-v).to_bits())
        );
        assert_eq!(reverse.intensities, ir.intensities);
        let heavy = run_with_masses(&ctx, &mol, &spring(0.35), &[4.0, 8.0]).unwrap();
        let scaled = infrared(&ctx, &mol, &heavy, 0.005, dipole).unwrap();
        assert!((4.0 * scaled.intensities[0].unwrap() - ir.intensities[0].unwrap()).abs() < 1e-8);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn raman_invariants_have_independent_isotropic_shear_and_rotation_limits() {
        let conversion = qemicore_common::units::ANGSTROM4_U_PER_AU_RAMAN;
        let si_conversion = (qemicore_common::units::METRES_PER_BOHR / 1e-10).powi(4)
            * 1.660_539_066_60e-27
            / qemicore_common::units::KILOGRAMS_PER_ELECTRON_MASS;
        assert!((conversion / si_conversion - 1.0).abs() < 1e-9);
        let (activity, ratio) =
            raman_invariants(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        assert!((activity / conversion - 45.0).abs() < 1e-12);
        assert_eq!(ratio.unwrap().to_bits(), 0.0_f64.to_bits());
        let diagonal = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]];
        // A 45-degree rotation around z maps this traceless diagonal tensor
        // to pure xy shear, pinning the off-diagonal factor independently.
        let shear = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        for tensor in [diagonal, shear] {
            let (activity, ratio) = raman_invariants(&tensor).unwrap();
            assert!((activity / conversion - 21.0).abs() < 1e-12);
            assert_eq!(ratio.unwrap().to_bits(), 0.75_f64.to_bits());
        }
        let (activity, ratio) = raman_invariants(&[[0.0; 3]; 3]).unwrap();
        assert_eq!(activity.to_bits(), 0.0_f64.to_bits());
        assert!(ratio.is_none());
        assert!(raman_invariants(&[[f64::MAX; 3]; 3]).is_err());
    }

    #[test]
    fn raman_linear_response_obeys_reduced_mass_phase_and_isotope_arithmetic() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run_with_masses(&ctx, &mol, &spring(0.35), &[1.0, 2.0]).unwrap();
        let calls = std::cell::Cell::new(0);
        let alpha = |_: &Ctx, m: &Molecule| {
            calls.set(calls.get() + 1);
            let r = m.atoms[1].position.z - m.atoms[0].position.z;
            Ok([[r, 0.0, 0.0], [0.0, 2.0 * r, 0.0], [0.0, 0.0, 3.0 * r]])
        };
        let result = raman(&ctx, &mol, &modes, 0.005, alpha).unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(result.evaluations, 2);
        // mean=2, gamma²=3 for diag(1,2,3); bond-coordinate mass=2/3 u.
        let mu = (2.0 / 3.0) * ELECTRON_MASSES_PER_U;
        let expected = 201.0 / mu * qemicore_common::units::ANGSTROM4_U_PER_AU_RAMAN;
        assert!((result.activities[0].unwrap() - expected).abs() < 1e-10);
        assert!((result.depolarization_ratios[0].unwrap() - 9.0 / 192.0).abs() < 1e-12);
        let mut reverse = modes.clone();
        for d in reverse.normal_modes[0].displacements.iter_mut().flatten() {
            *d = -*d;
        }
        let flipped = raman(&ctx, &mol, &reverse, 0.005, alpha).unwrap();
        assert_eq!(flipped.activities, result.activities);
        for (a, b) in flipped.polarizability_derivatives[0]
            .unwrap()
            .iter()
            .flatten()
            .zip(
                result.polarizability_derivatives[0]
                    .unwrap()
                    .iter()
                    .flatten(),
            )
        {
            assert!((a + b).abs() < 1e-15);
        }
        let heavy = run_with_masses(&ctx, &mol, &spring(0.35), &[4.0, 8.0]).unwrap();
        let scaled = raman(&ctx, &mol, &heavy, 0.005, alpha).unwrap();
        assert!(
            (4.0 * scaled.activities[0].unwrap() - result.activities[0].unwrap()).abs() < 1e-10
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn raman_cubic_response_converges_quadratically_and_skips_nonpositive_modes() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let mut modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        let mode = &modes.normal_modes[0];
        let slope = mode.displacements[1][2] - mode.displacements[0][2];
        let exact = 3.0 * 1.4_f64.powi(2) * slope / mode.reduced_mass.sqrt();
        let at = |h| {
            raman(&ctx, &mol, &modes, h, |_, m| {
                let r = m.atoms[1].position.z - m.atoms[0].position.z;
                Ok([[r.powi(3), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
            })
            .unwrap()
            .polarizability_derivatives[0]
                .unwrap()[0][0]
        };
        assert!(((at(0.01) - exact) / (at(0.005) - exact) - 4.0).abs() < 1e-6);
        let dark = raman(&ctx, &mol, &modes, 0.005, |_, _| Ok([[1.0; 3]; 3])).unwrap();
        assert_eq!(dark.activities[0].unwrap().to_bits(), 0.0_f64.to_bits());
        assert!(dark.depolarization_ratios[0].is_none());
        for frequency in [-10.0, 0.0] {
            modes.wavenumbers[0] = frequency;
            let result = raman(&ctx, &mol, &modes, 0.005, |_, _| panic!("no band")).unwrap();
            assert_eq!(result.evaluations, 0);
            assert_eq!(result.activities, vec![None]);
            assert_eq!(result.polarizability_derivatives, vec![None]);
        }
        let atom = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let modes = run(&ctx, &atom, &Matrix::zeros(3, 3)).unwrap();
        let result = raman(&ctx, &atom, &modes, 0.005, |_, _| panic!("no modes")).unwrap();
        assert!(result.activities.is_empty());
        assert_eq!(result.evaluations, 0);
    }

    #[test]
    fn raman_refuses_malformed_modes_and_response_tensors() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        for step in [0.0, -0.01, 1e-6, 0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                raman(&ctx, &mol, &modes, step, |_, _| panic!("invalid step"))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for case in 0..4 {
            let mut bad = modes.clone();
            match case {
                0 => bad.normal_modes[0].displacements.clear(),
                1 => bad.normal_modes[0].reduced_mass = f64::NAN,
                2 => bad.wavenumbers.clear(),
                _ => bad.normal_modes[0].displacements[0][0] = 3.0,
            }
            assert_eq!(
                raman(&ctx, &mol, &bad, 0.005, |_, _| panic!("invalid mode"))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for tensor in [
            [[f64::NAN; 3]; 3],
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ] {
            assert_eq!(
                raman(&ctx, &mol, &modes, 0.005, |_, _| Ok(tensor))
                    .unwrap_err()
                    .code(),
                "NUMERIC"
            );
        }
        let error = raman(&ctx, &mol, &modes, 0.005, |_, _| {
            Err(QError::InvalidInput {
                field: "callback".into(),
                message: "failed".into(),
            })
        })
        .unwrap_err();
        assert!(matches!(error,QError::InvalidInput {field,..} if field=="callback"));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn raman_checks_cancellation_and_memory_before_callbacks() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        let calls = std::cell::Cell::new(0);
        let error = raman(&ctx, &mol, &modes, 0.005, |c, _| {
            calls.set(calls.get() + 1);
            c.cancel_token().cancel();
            Ok([[0.0; 3]; 3])
        })
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(calls.get(), 1);
        assert_eq!(
            raman(&ctx, &mol, &modes, 0.005, |_, _| panic!("pre-cancelled"))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let large = Molecule::new(
            (0..9000)
                .map(|i| Atom::new("He", Point::bohr(f64::from(i) * 2.0, 0.0, 0.0)).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let empty = Vibrations {
            normal_modes: vec![],
            wavenumbers: vec![],
            imaginary: 0,
            rigid: vec![],
            zero_point_energy: 0.0,
        };
        let limited = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(
            raman(&limited, &large, &empty, 0.005, |_, _| panic!(
                "admission first"
            ))
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }

    #[test]
    fn infrared_cubic_dipole_has_second_order_truncation() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        let mode = &modes.normal_modes[0];
        let slope = mode.displacements[1][2] - mode.displacements[0][2];
        let exact = 3.0 * 1.4_f64.powi(2) * slope / mode.reduced_mass.sqrt();
        let at = |h| {
            infrared(&ctx, &mol, &modes, h, |_, m| {
                let r = m.atoms[1].position.z - m.atoms[0].position.z;
                Ok([r.powi(3), 0.0, 0.0])
            })
            .unwrap()
            .dipole_derivatives[0]
                .unwrap()[0]
        };
        let error = at(0.01) - exact;
        let predicted = 0.01_f64.powi(2) * slope.powi(3) / mode.reduced_mass.sqrt();
        assert!((error / predicted - 1.0).abs() < 1e-7);
        assert!((error / (at(0.005) - exact) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn infrared_skips_nonpositive_modes_and_monatomic_systems() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let mut modes = run(&ctx, &mol, &spring(-0.35)).unwrap();
        for value in [-100.0, 0.0] {
            modes.wavenumbers[0] = value;
            let ir = infrared(&ctx, &mol, &modes, 0.005, |_, _| panic!("no band")).unwrap();
            assert_eq!(ir.intensities, vec![None]);
            assert_eq!(ir.dipole_derivatives, vec![None]);
            assert_eq!(ir.evaluations, 0);
        }
        let atom = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let modes = run(&ctx, &atom, &Matrix::zeros(3, 3)).unwrap();
        let ir = infrared(&ctx, &atom, &modes, 0.005, |_, _| panic!("no vibrations")).unwrap();
        assert!(ir.intensities.is_empty());
        assert_eq!(ir.evaluations, 0);
    }

    #[test]
    fn infrared_refuses_invalid_modes_steps_and_dipoles() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        for step in [0.0, -0.01, 1e-6, 0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                infrared(&ctx, &mol, &modes, step, |_, _| panic!("validation first"))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for case in 0..6 {
            let mut bad = modes.clone();
            match case {
                0 => {
                    bad.normal_modes.clear();
                }
                1 => {
                    bad.normal_modes[0].displacements.clear();
                }
                2 => bad.normal_modes[0].displacements[0][0] = f64::NAN,
                3 => bad.normal_modes[0].reduced_mass = 0.0,
                4 => bad.wavenumbers[0] = f64::INFINITY,
                _ => bad.normal_modes[0].displacements[0][0] = 1.0,
            }
            assert_eq!(
                infrared(&ctx, &mol, &bad, 0.005, |_, _| panic!("validation first"))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                infrared(&ctx, &mol, &modes, 0.005, |_, _| Ok([bad; 3]))
                    .unwrap_err()
                    .code(),
                "NUMERIC"
            );
        }
        let error = infrared(&ctx, &mol, &modes, 0.005, |_, _| {
            Err(QError::InvalidInput {
                field: "fixture".into(),
                message: "callback failed".into(),
            })
        })
        .unwrap_err();
        assert!(matches!(error, QError::InvalidInput {field, ..} if field == "fixture"));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn infrared_honors_cancellation_between_dipoles_and_memory_admission() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let modes = run(&ctx, &mol, &spring(0.35)).unwrap();
        let calls = std::cell::Cell::new(0);
        let error = infrared(&ctx, &mol, &modes, 0.005, |c, _| {
            calls.set(calls.get() + 1);
            c.cancel_token().cancel();
            Ok([0.0; 3])
        })
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(calls.get(), 1);
        assert_eq!(
            infrared(&ctx, &mol, &modes, 0.005, |_, _| panic!("pre-cancelled"))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let large = Molecule::new(
            (0..9000)
                .map(|i| Atom::new("He", Point::bohr(f64::from(i) * 2.0, 0.0, 0.0)).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let empty = Vibrations {
            normal_modes: vec![],
            wavenumbers: vec![],
            imaginary: 0,
            rigid: vec![],
            zero_point_energy: 0.0,
        };
        let limited = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(
            infrared(&limited, &large, &empty, 0.005, |_, _| panic!(
                "admission first"
            ))
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }

    #[test]
    fn unequal_mass_vectors_satisfy_the_generalized_eigenproblem() {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("He", Point::bohr(0.0, 0.0, 1.4)).unwrap(),
            ],
            1,
            1,
        )
        .unwrap();
        for k in [0.35, -0.35] {
            let h = spring(k);
            let result = run(&Ctx::new(), &mol, &h).unwrap();
            assert_eq!(result.normal_modes.len(), 1);
            let mode = &result.normal_modes[0];
            let d: Vec<_> = mode.displacements.iter().flatten().copied().collect();
            let masses: Vec<_> = mol
                .atoms
                .iter()
                .map(|a| qemicore_mol::element::mass(a.z).unwrap() * ELECTRON_MASSES_PER_U)
                .collect();
            let norm = (masses[0].powi(2) + masses[1].powi(2)).sqrt();
            assert!((d[2] - masses[1] / norm).abs() < 1e-12);
            assert!((d[5] + masses[0] / norm).abs() < 1e-12);
            assert!((d.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
            let expected_mass = masses[0] * masses[1] * (masses[0] + masses[1]) / norm.powi(2);
            assert!((mode.reduced_mass / expected_mass - 1.0).abs() < 1e-12);
            let lambda = k * (masses[0].recip() + masses[1].recip());
            for i in 0..6 {
                let hd: f64 = (0..6).map(|j| h.get(i, j) * d[j]).sum();
                assert!((hd - lambda * masses[i / 3] * d[i]).abs() < 1e-12);
            }
            let q: Vec<_> = d
                .iter()
                .enumerate()
                .map(|(i, x)| x * (masses[i / 3] / mode.reduced_mass).sqrt())
                .collect();
            assert!(RigidModes::mass_weighted(&mol, &masses).rigid_fraction(&q) < 1e-20);
        }
    }

    #[test]
    fn a_rotated_translated_spring_has_the_rotated_mode() {
        let base = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("He", Point::bohr(0.0, 0.0, 1.4)).unwrap(),
            ],
            1,
            1,
        )
        .unwrap();
        let reference = run(&Ctx::new(), &base, &spring(0.35)).unwrap();
        let direction = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
        let origin = [3.0, -4.0, 5.0];
        let mut moved = base;
        for (i, atom) in moved.atoms.iter_mut().enumerate() {
            let r: [f64; 3] = std::array::from_fn(|a| origin[a] + (i as f64) * 1.4 * direction[a]);
            atom.position = Point::bohr(r[0], r[1], r[2]);
        }
        let mut h = Matrix::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                let sign = if i / 3 == j / 3 { 1.0 } else { -1.0 };
                h.set(i, j, sign * 0.35 * direction[i % 3] * direction[j % 3]);
            }
        }
        let result = run(&Ctx::new(), &moved, &h).unwrap();
        assert_eq!(result.normal_modes.len(), 1);
        assert!((result.wavenumbers[0] / reference.wavenumbers[0] - 1.0).abs() < 1e-12);
        let mut overlap = 0.0;
        for atom in 0..2 {
            for (axis, component) in direction.iter().enumerate() {
                overlap += result.normal_modes[0].displacements[atom][axis]
                    * reference.normal_modes[0].displacements[atom][2]
                    * component;
            }
        }
        assert!((overlap.abs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn degenerate_modes_reconstruct_the_vibrational_projector() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 1.4, 1.1)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -1.4, 1.1)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let masses: Vec<_> = mol
            .atoms
            .iter()
            .map(|a| qemicore_mol::element::mass(a.z).unwrap() * ELECTRON_MASSES_PER_U)
            .collect();
        // M^(-1/2) H M^(-1/2) = I. Projection gives three exactly
        // degenerate vibrational eigenvalues: individual eigenvectors are not
        // a physically unique comparison, but their span is.
        let mut h = Matrix::zeros(9, 9);
        for i in 0..9 {
            h.set(i, i, masses[i / 3]);
        }
        let result = run(&Ctx::new(), &mol, &h).unwrap();
        assert_eq!(result.normal_modes.len(), 3);
        let q: Vec<Vec<f64>> = result
            .normal_modes
            .iter()
            .map(|m| {
                m.displacements
                    .iter()
                    .flatten()
                    .enumerate()
                    .map(|(i, x)| x * (masses[i / 3] / m.reduced_mass).sqrt())
                    .collect()
            })
            .collect();
        let projector = RigidModes::mass_weighted(&mol, &masses).projector();
        for i in 0..9 {
            for j in 0..9 {
                let sum: f64 = q.iter().map(|v| v[i] * v[j]).sum();
                assert!((sum - projector.get(i, j)).abs() < 1e-10);
            }
        }
        for (a, x) in q.iter().enumerate() {
            for (b, y) in q.iter().enumerate() {
                let dot: f64 = x.iter().zip(y).map(|(u, v)| u * v).sum();
                assert!((dot - f64::from(u8::from(a == b))).abs() < 1e-12);
            }
        }
        for mode in &result.normal_modes {
            let flat: Vec<_> = mode.displacements.iter().flatten().copied().collect();
            let mut pivot = 0;
            for i in 1..flat.len() {
                if flat[i].abs() > flat[pivot].abs() {
                    pivot = i;
                }
            }
            assert!(flat[pivot] > 0.0);
        }
    }

    #[test]
    fn mode_analysis_refuses_invalid_inputs_and_releases_workspace() {
        let mol = diatomic("H", 1.4);
        for invalid in [f64::NAN, f64::INFINITY] {
            let mut h = spring(0.35);
            h.set(0, 0, invalid);
            assert_eq!(
                run(&Ctx::new(), &mol, &h).unwrap_err().code(),
                "INVALID_INPUT"
            );
            let mut bad = mol.clone();
            bad.atoms[0].position.x = invalid;
            assert_eq!(
                run(&Ctx::new(), &bad, &spring(0.35)).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        let mut asymmetric = spring(0.35);
        asymmetric.set(2, 5, 1.0);
        assert_eq!(
            run(&Ctx::new(), &mol, &asymmetric).unwrap_err().code(),
            "INVALID_INPUT"
        );
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, &mol, &spring(0.35)).unwrap_err().code(),
            "CANCELLED"
        );
        // A zero Hessian mixes rigid and internal directions in the arbitrary
        // zero eigenspace. Refuse, rather than attach misleading vectors.
        assert_eq!(
            run(&Ctx::new(), &mol, &Matrix::zeros(6, 6))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        let atoms = (0..48)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let large = Molecule::new(atoms, 0, 1).unwrap();
        let h = Matrix::identity(144);
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(run(&tiny, &large, &h).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(tiny.memory().used(), 0);
        let ctx = Ctx::new();
        let result = run(&ctx, &large, &h).unwrap();
        assert_eq!(result.normal_modes.len(), 139);
        assert_eq!(ctx.memory().used(), 0);
        // A numerical failure after admission also releases its reservation.
        assert_eq!(
            run(&ctx, &large, &Matrix::zeros(144, 144))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    /// A diatomic has one vibration and five rigid-body modes, and the
    /// frequency is `√(k/μ)` — which is checked against arithmetic done here
    /// rather than against the code under test.
    ///
    /// This is the sharp check on the *machinery*: mass weighting, the
    /// projector, and the classifier all have to be right for `√(k/μ)` to come
    /// out, and none of them can be right by accident on a two-atom system with
    /// five null directions.
    #[test]
    fn explicit_isotope_masses_match_reduced_mass_arithmetic() {
        let ctx = Ctx::new();
        let mol = diatomic("H", 1.4);
        let h = spring(0.35);
        let defaults = qemicore_mol::molecule::masses_u(&mol, None).unwrap();
        assert_eq!(
            run(&ctx, &mol, &h).unwrap().wavenumbers,
            run_with_masses(&ctx, &mol, &h, &defaults)
                .unwrap()
                .wavenumbers
        );
        for masses in [[1.0, 2.0], [2.0, 2.0], [4.0, 8.0]] {
            let v = run_with_masses(&ctx, &mol, &h, &masses).unwrap();
            let mu = masses[0] * masses[1] / (masses[0] + masses[1]);
            let expected = (0.35 / (mu * ELECTRON_MASSES_PER_U)).sqrt() * WAVENUMBERS_PER_HARTREE;
            assert_eq!(v.wavenumbers.len(), 1);
            assert!((v.wavenumbers[0] / expected - 1.0).abs() < 1e-12);
            let d = &v.normal_modes[0].displacements;
            assert!((masses[0] * d[0][2] + masses[1] * d[1][2]).abs() < 1e-12);
        }
        assert_eq!(mol.atoms[0].z, 1);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn explicit_mass_analysis_refuses_invalid_arrays_and_cancellation() {
        let mol = diatomic("H", 1.4);
        for masses in [
            vec![],
            vec![1.0],
            vec![0.0, 1.0],
            vec![-1.0, 1.0],
            vec![f64::INFINITY, 1.0],
            vec![1e-7, 1.0],
        ] {
            let ctx = Ctx::new();
            assert_eq!(
                run_with_masses(&ctx, &mol, &spring(0.35), &masses)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            run_with_masses(&ctx, &mol, &spring(0.35), &[1.0, 2.0])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn a_diatomic_gives_one_mode_at_the_reduced_mass_frequency() {
        let ctx = Ctx::new();
        let k = 0.35;
        let mol = diatomic("H", 1.4);
        let result = run(&ctx, &mol, &spring(k)).expect("vibrations");

        assert_eq!(result.wavenumbers.len(), 1, "{:?}", result.wavenumbers);
        assert_eq!(result.rigid.len(), 5, "a linear molecule has five");

        let mass = qemicore_mol::element::mass(1).expect("H") * ELECTRON_MASSES_PER_U;
        let reduced = mass / 2.0;
        let expected = (k / reduced).sqrt() * WAVENUMBERS_PER_HARTREE;
        let got = result.wavenumbers[0];
        assert!(
            (got - expected).abs() < 1e-6 * expected,
            "{got:.3} cm-1 against sqrt(k/mu) = {expected:.3}"
        );
    }

    /// A triatomic an optimizer left a hair off its line has `3N − 5` modes,
    /// the two bends among them.
    ///
    /// The Hessian is that of a linear molecule — two stretches and a bend of
    /// the same curvature in both perpendicular directions — which is what a
    /// structure this close to a line has. Counting six rigid modes there took
    /// the out-of-plane bend for a rotation and reported three frequencies; the
    /// thermochemistry, asked for a linear molecule's four, then refused.
    #[test]
    fn a_nearly_linear_triatomic_keeps_both_bends() {
        let ctx = Ctx::new();
        let at = |offset: f64| {
            Molecule::new(
                vec![
                    Atom::new("O", Point::bohr(0.0, offset, 0.0)).expect("O"),
                    Atom::new("H", Point::bohr(1.797, 0.0, 0.0)).expect("H"),
                    Atom::new("H", Point::bohr(-1.797, 0.0, 0.0)).expect("H"),
                ],
                0,
                1,
            )
            .expect("water")
        };
        // Stretches along x with constant `k`; a bend coordinate
        // `2·O − H − H` in y and in z with constant `b`. Both are invariant to
        // translation, and to rotation of a molecule lying on x.
        let (k, b) = (0.5, 0.02);
        let mut hessian = Matrix::zeros(9, 9);
        for h in [1, 2] {
            hessian.set(0, 0, hessian.get(0, 0) + k);
            hessian.set(3 * h, 3 * h, hessian.get(3 * h, 3 * h) + k);
            hessian.set(0, 3 * h, hessian.get(0, 3 * h) - k);
            hessian.set(3 * h, 0, hessian.get(3 * h, 0) - k);
        }
        let pattern = [2.0, -1.0, -1.0];
        for axis in [1, 2] {
            for (i, ci) in pattern.iter().enumerate() {
                for (j, cj) in pattern.iter().enumerate() {
                    let (row, col) = (3 * i + axis, 3 * j + axis);
                    hessian.set(row, col, hessian.get(row, col) + b * ci * cj);
                }
            }
        }

        let exact = run(&ctx, &at(0.0), &hessian).expect("linear");
        assert_eq!(exact.wavenumbers.len(), 4);
        assert_eq!(exact.rigid.len(), 5);
        for offset in [1e-8, 1e-7, 1.2e-6, 1e-5, 1e-4] {
            let near = run(&ctx, &at(offset), &hessian)
                .unwrap_or_else(|e| panic!("offset {offset:e}: {e}"));
            assert_eq!(near.wavenumbers.len(), 4, "offset {offset:e}");
            assert_eq!(near.rigid.len(), 5, "offset {offset:e}");
            for (got, want) in near.wavenumbers.iter().zip(&exact.wavenumbers) {
                assert!(
                    (got - want).abs() < 1e-3 * want.abs().max(1.0),
                    "offset {offset:e}: {got} against {want}"
                );
            }
            // The bend is there twice.
            assert!(
                (near.wavenumbers[0] - near.wavenumbers[1]).abs() < 1e-3 * near.wavenumbers[0],
                "offset {offset:e}: {:?}",
                near.wavenumbers
            );
        }
    }

    /// A Hessian that does not annihilate rigid-body motion is **caught**.
    ///
    /// The test that makes `rigid` a diagnostic rather than a decoration. Taken
    /// from the projected matrix — which is what this module did first — these
    /// numbers are zero by construction for every input, including a Hessian
    /// like this one that is manifestly not rigid-body invariant. A check that
    /// cannot fail is worse than no check, because it is believed.
    ///
    /// A uniform diagonal `κI` has Rayleigh quotient `κ` along every normalized
    /// direction, rigid ones included, so the expected value is exact.
    #[test]
    fn a_hessian_that_is_not_rigid_body_invariant_is_caught() {
        let ctx = Ctx::new();
        let curvature = 0.3;
        let mut hessian = Matrix::zeros(6, 6);
        for i in 0..6 {
            hessian.set(i, i, curvature);
        }
        let result = run(&ctx, &diatomic("H", 1.4), &hessian).expect("vibrations");

        // Mass-weighting divides by the mass, which is uniform here, so the
        // Rayleigh quotient along every rigid mode is exactly kappa/m.
        let mass = qemicore_mol::element::mass(1).expect("H") * ELECTRON_MASSES_PER_U;
        let expected = (curvature / mass).sqrt() * WAVENUMBERS_PER_HARTREE;
        for (index, wavenumber) in result.rigid.iter().enumerate() {
            assert!(
                (wavenumber - expected).abs() < 1e-6 * expected,
                "rigid mode {index} reported {wavenumber:.3}, expected {expected:.3}; \
                 a zero here means the diagnostic was taken from the projected \
                 matrix and cannot fail"
            );
        }
    }

    /// The rigid-body modes come out at zero for a Hessian that does annihilate
    /// them. Free, needs no reference, and the first thing that breaks if the
    /// mass weighting or the centre of mass is wrong.
    #[test]
    fn the_rigid_modes_are_zero() {
        let ctx = Ctx::new();
        let result = run(&ctx, &diatomic("H", 1.4), &spring(0.35)).expect("vibrations");
        for (index, wavenumber) in result.rigid.iter().enumerate() {
            assert!(
                wavenumber.abs() < 1e-6,
                "rigid mode {index} at {wavenumber:.3e} cm-1"
            );
        }
    }

    /// Isotope substitution is the check that the masses reach the arithmetic.
    ///
    /// The electronic Hessian does not depend on nuclear mass, so the same
    /// matrix on a heavier diatomic must give a frequency scaled by `√(μ/μ')`
    /// exactly. A frequency routine that ignored masses, or applied one reduced
    /// mass globally instead of weighting element by element, passes the
    /// single-molecule test above and fails this one.
    #[test]
    fn a_heavier_isotope_lowers_the_frequency_by_the_mass_ratio() {
        let ctx = Ctx::new();
        let hessian = spring(0.35);
        let light = run(&ctx, &diatomic("H", 1.4), &hessian).expect("H2");
        // Lithium rather than deuterium: `qemicore_mol` tabulates one mass per
        // element, so a second isotope of hydrogen is not available. The
        // geometry is unphysical for Li2 and that is irrelevant — the Hessian is
        // supplied, so this is arithmetic about masses and nothing else.
        let heavy = run(&ctx, &diatomic("Li", 1.4), &hessian).expect("Li2");

        let ratio = light.wavenumbers[0] / heavy.wavenumbers[0];
        let masses = [
            qemicore_mol::element::mass(1).expect("H"),
            qemicore_mol::element::mass(3).expect("Li"),
        ];
        let expected = (masses[1] / masses[0]).sqrt();
        assert!(
            (ratio - expected).abs() < 1e-9,
            "frequency ratio {ratio:.9}, sqrt of mass ratio {expected:.9}"
        );
    }

    /// A negative curvature is reported as a negative wavenumber and counted,
    /// which is the whole reason this module exists.
    #[test]
    fn a_negative_curvature_is_an_imaginary_mode() {
        let ctx = Ctx::new();
        let result = run(&ctx, &diatomic("H", 1.4), &spring(-0.35)).expect("vibrations");
        assert_eq!(result.imaginary, 1);
        assert!(!result.is_minimum());
        assert!(
            result.wavenumbers[0] < 0.0,
            "an imaginary mode is reported negative, got {}",
            result.wavenumbers[0]
        );
    }

    /// An imaginary mode contributes nothing to the zero-point energy.
    ///
    /// Dropping the sign before the sum is the easy mistake, and it inflates
    /// the ZPE of every transition state by a term that should not be there.
    #[test]
    fn an_imaginary_mode_contributes_no_zero_point_energy() {
        let ctx = Ctx::new();
        let saddle = run(&ctx, &diatomic("H", 1.4), &spring(-0.35)).expect("vibrations");
        assert!(
            saddle.zero_point_energy.abs() < 1e-15,
            "got {}",
            saddle.zero_point_energy
        );

        let minimum = run(&ctx, &diatomic("H", 1.4), &spring(0.35)).expect("vibrations");
        let expected = 0.5 * minimum.wavenumbers[0] / WAVENUMBERS_PER_HARTREE;
        assert!((minimum.zero_point_energy - expected).abs() < 1e-15);
    }

    /// A non-linear molecule has six rigid-body modes, not five, and the rank
    /// is discovered rather than assumed.
    #[test]
    fn a_bent_molecule_has_six_rigid_modes() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        // Any symmetric matrix will do: the rank of the rigid-body subspace is
        // a property of the geometry and the masses, not of the curvature.
        let mut hessian = Matrix::identity(9);
        for i in 0..9 {
            hessian.set(i, i, 0.3);
        }
        let result = run(&ctx, &mol, &hessian).expect("vibrations");
        assert_eq!(result.rigid.len(), 6);
        assert_eq!(result.wavenumbers.len(), 3, "3N - 6 = 3");
    }

    #[test]
    fn a_mismatched_hessian_is_refused() {
        let ctx = Ctx::new();
        let error = run(&ctx, &diatomic("H", 1.4), &Matrix::identity(9))
            .expect_err("a 9x9 Hessian for a two-atom molecule must be refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}
