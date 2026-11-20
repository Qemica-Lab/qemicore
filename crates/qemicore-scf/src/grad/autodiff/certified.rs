//! Local smooth-root certificate for the RHF forward-AD gradient proof.
//!
//! [`super::gradient`] differentiates the stationary Lagrangian with the
//! converged `P,W` held fixed, which is the first energy derivative only if one
//! smooth RHF branch passes through the geometry. That module assumes it. This
//! one measures the finite, local part of the assumption before contracting.
//!
//! The orbital stationarity condition is `g(κ,R)=0` in the occupied–virtual
//! rotations `κ` of `C exp(K)`, and its Jacobian `∂g/∂κ` is the singlet real
//! orbital Hessian. Occupied–occupied and virtual–virtual rotations leave the
//! energy, `P` and `W` unchanged, so they are not part of the question. When the
//! Hessian is nonsingular the implicit-function theorem gives exactly one
//! locally smooth `κ(R)`, and `dE/dR` is the partial derivative the Lagrangian
//! contraction evaluates. Here the stronger statement is required: every
//! eigenvalue above a caller-supplied positive floor, i.e. a strict local RHF
//! minimum. A nonsingular saddle is also differentiable, but it is refused,
//! because the SCF iteration is not expected to return to it at a neighbouring
//! geometry.
//!
//! In the 32-AO proof domain the rotation space has at most `16·16 = 256`
//! parameters, so the Hessian is built column by column from
//! [`crate::soscf::Rhf`]'s action and diagonalized densely. The Davidson value
//! the SCF already reports ([`crate::stability::Report::internal`]) is a Ritz
//! value: an upper bound on the lowest eigenvalue, able to miss a mode
//! orthogonal to its starting space. A dense spectrum has no such gap.
//!
//! What this does not certify: that the root is the global RHF minimum, that
//! the same root is followed along any finite displacement or path, constant
//! overlap rank away from this geometry, or physical accuracy. Spin, complex
//! and spin-flip eigenvalues are reported as diagnostics only. A negative one
//! names a lower solution outside real RHF; it does not make this RHF root's
//! energy nondifferentiable.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::soscf::{self, Rotation, SecondOrder};

/// Funded workspace charged to the caller for the whole call.
///
/// Three phases run inside it, never together: the dense native SCF, the
/// certificate ([`certificate_bytes`], under 12 MiB at 32 AOs) and the 16 MiB
/// dual contraction of [`qemicore_ints::autodiff::rhf_lagrangian`].
pub const WORKSPACE_BYTES: u64 = 32 << 20;

/// Largest occupied–virtual rotation space in the 32-AO proof domain.
pub const MAX_ROTATIONS: usize = 256;

/// Smallest floor a caller may request, in Ha/rad².
///
/// The Hessian is evaluated at a reference converged to `1e-11` on integrals
/// screened at `1e-12`, so the sign of an eigenvalue far below the ordinary
/// stability threshold is not resolved. A floor there would certify noise.
pub const MIN_FLOOR: f64 = crate::stability::DEFAULT_THRESHOLD;

/// Largest admitted `|H_pq − H_qp|`, relative to `max(1, max|H|)`.
///
/// The exact Hessian is symmetric. A larger defect means the Fock matrix,
/// orbitals and integrals handed to the Hessian action do not belong together.
pub const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// Largest admitted difference, in Ha, between the electronic energy rebuilt
/// from the retained integrals and the one the SCF reported.
pub const ENERGY_TOLERANCE: f64 = 1e-9;

/// Caller-owned controls. There is deliberately no `Default`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// The lowest singlet real orbital-Hessian eigenvalue must exceed this, in
    /// Ha/rad². Finite and at least [`MIN_FLOOR`]. The first-order orbital
    /// response to a perturbation is amplified by at most the inverse of the
    /// lowest eigenvalue, so the floor is the caller's conditioning requirement.
    pub floor: f64,
}

/// What was measured at the one geometry differentiated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootCertificate {
    /// Lowest eigenvalue of the dense singlet real orbital Hessian, in Ha/rad²,
    /// per rotation parameter of `C exp(K)`. `+∞` when no occupied–virtual
    /// rotation exists, because the density is then fixed by the basis.
    pub lowest_internal: f64,
    /// The floor it was required to exceed.
    pub floor: f64,
    /// Largest `|H_pq − H_qp|` before symmetrization, in Ha/rad². A consistency
    /// measurement, not an error bar on the eigenvalue.
    pub asymmetry: f64,
    /// Rotation parameters, `n_occupied · n_virtual`: the Hessian's dimension.
    pub rotations: usize,
    /// Final SCF commutator norm `‖FPS − SPF‖` of the reference.
    pub residual: f64,
    /// Lowest triplet (RHF→UHF) eigenvalue from the SCF's Davidson analysis.
    /// Diagnostic: an upper bound, never a refusal.
    pub spin: Option<f64>,
    /// Lowest imaginary-rotation eigenvalue from the same analysis. Diagnostic.
    pub complex: Option<f64>,
    /// Lowest spin-flip (GHF) eigenvalue from the same analysis. Diagnostic.
    pub spin_flip: Option<f64>,
    /// Whether every Davidson solve in the SCF's stability report, the
    /// singlet-real one included, met its tolerance. When false a positive
    /// diagnostic proves nothing; which solve fell short is not recorded.
    pub diagnostics_converged: bool,
}

/// A gradient and the certificate of the root it was taken at.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedGradient {
    /// `dE/dR` in Ha/Bohr, atom order and x/y/z order within each atom.
    /// Bitwise the value [`super::gradient`] returns for the same input.
    pub gradient: Vec<[f64; 3]>,
    /// The local certificate. It says nothing about any other geometry.
    pub certificate: RootCertificate,
}

/// Compute the RHF forward-AD gradient only at a certified local smooth root.
///
/// Converges the same tight, zero-field, core-guess, dense native reference as
/// [`super::gradient`], builds the full singlet real orbital Hessian from one
/// [`crate::soscf::Rhf`] action per rotation parameter (at most
/// [`MAX_ROTATIONS`] Fock-like builds over the SCF's own integrals), measures
/// its symmetry defect, and diagonalizes the symmetric part with
/// [`linalg::eigh`]. The gradient is contracted only after the lowest eigenvalue
/// exceeds `controls.floor`; nothing is returned otherwise.
///
/// The certificate is local to this geometry. It is not a global-minimum,
/// path-continuity, rank-continuity or physical-accuracy statement, and the
/// eigenvalue carries no certified error bar.
///
/// # Errors
/// Refuses a non-finite floor or one below [`MIN_FLOOR`], and every domain
/// outside [`qemicore_ints::autodiff::validate`], as `InvalidInput`. Refuses an
/// overlap-projected reference, a lowest eigenvalue at or below the floor, and a
/// symmetry defect above [`SYMMETRY_TOLERANCE`] as `Unsupported`. A rebuilt
/// energy differing from the SCF by more than [`ENERGY_TOLERANCE`], a dense
/// eigenvalue above the SCF's own Davidson bound, and non-finite Hessian
/// entries are `Numeric`. Propagates SCF, integral and eigensolver failures.
/// Cancellation is checked before every Hessian column. [`WORKSPACE_BYTES`] is
/// charged to `ctx` on entry and released on every exit; a context one byte
/// short refuses before any work.
pub fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    controls: Controls,
) -> Result<CertifiedGradient> {
    ctx.check_cancelled()?;
    if !controls.floor.is_finite() || controls.floor < MIN_FLOOR {
        return Err(QError::InvalidInput {
            field: "autodiff.certified.floor".into(),
            message: format!(
                "the floor must be finite and at least {MIN_FLOOR:e} Ha/rad^2, got {:e}",
                controls.floor
            ),
        });
    }
    qemicore_ints::autodiff::validate(mol, basis)?;
    let work = ctx
        .child("ad-root-certificate")
        .reserve_memory(WORKSPACE_BYTES)?;
    let mut reference = crate::rhf::run(
        &work,
        mol,
        basis,
        &MdEngine,
        crate::ScfSettings {
            // Keeping the array changes nothing about the solution. The
            // Hessian must contract the integrals this reference converged on.
            keep_integrals: true,
            ..super::settings()
        },
    )?;
    super::require_full_rank(&reference, basis)?;
    let certificate = certify(&work, mol, basis, &mut reference, controls.floor)?;
    let gradient = super::contract(&work, mol, basis, &reference)?;
    work.check_cancelled()?;
    Ok(CertifiedGradient {
        gradient,
        certificate,
    })
}

/// Bytes reserved while the certificate is built, for `n` AOs and `rotations`
/// rotation parameters.
///
/// The retained `n⁴` integral array, sixteen `n²` matrices (Fock, core
/// Hamiltonian, split frames and one Hessian action's contraction), and six
/// `rotations²` matrices: the Hessian itself and the eigensolver's working
/// copy, vectors and ordered output, with one spare. 11.1 MiB (11,665,408
/// bytes) at 32 AOs and 256 rotations. Below the 1 MiB accounting threshold
/// nothing is charged.
#[must_use]
pub fn certificate_bytes(n: usize, rotations: usize) -> u64 {
    let (n, d) = (n as u64, rotations as u64);
    let word = size_of::<f64>() as u64;
    word.saturating_mul(n.saturating_pow(4))
        .saturating_add(word.saturating_mul(16).saturating_mul(n.saturating_pow(2)))
        .saturating_add(word.saturating_mul(6).saturating_mul(d.saturating_pow(2)))
}

/// Measure the root. Consumes the reference's retained integrals.
fn certify(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &mut crate::rhf::RhfResult,
    floor: f64,
) -> Result<RootCertificate> {
    let n = basis.n_functions();
    let occupied = reference.n_occupied;
    // Full overlap rank was required above, so every AO is an orbital.
    let n_virtual = n.saturating_sub(occupied);
    let rotations = occupied * n_virtual;
    let _memory = Reservation::new(ctx, certificate_bytes(n, rotations))?;
    let eri = Repulsion::from(reference.eri.take().ok_or_else(|| QError::Numeric {
        operation: "AD root certificate".into(),
        message: "the dense reference did not retain its integrals".into(),
    })?);
    let one = |operator| MdEngine.one_electron(ctx, mol, basis, operator, Derivative::Value);
    let h_core = one(OneElectronOperator::Kinetic)?
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
    let fock = h_core.axpy(1.0, &eri.build_g(ctx, &reference.density)?)?;
    // The Hessian below is only the Jacobian of *this* reference if the
    // operators rebuilt here reproduce the energy the SCF converged.
    let trace = crate::driver::trace_product;
    let rebuilt = 0.5 * (trace(&reference.density, &h_core) + trace(&reference.density, &fock));
    let change = (rebuilt - reference.energy_electronic).abs();
    if !change.is_finite() || change > ENERGY_TOLERANCE {
        return Err(QError::Numeric {
            operation: "AD root certificate energy consistency".into(),
            message: format!("rebuilt electronic energy differs from SCF by {change:e} Ha"),
        });
    }
    let problem = soscf::Rhf::new(ctx, &fock, &reference.coefficients, occupied, &eri)?;
    let spectrum = dense_spectrum(ctx, &problem, n_virtual, occupied)?;
    let report = reference.stability;
    // A Ritz value can never lie below the lowest eigenvalue of the operator it
    // was projected from. If the dense value is above the SCF's own Davidson
    // value, the two were not computed for the same operator.
    if let Some(bound) = report.map(|r| r.internal)
        && spectrum.lowest > bound + 1e-8 * spectrum.scale
    {
        return Err(QError::Numeric {
            operation: "AD root certificate".into(),
            message: format!(
                "dense lowest eigenvalue {:e} exceeds the Davidson upper bound {bound:e}",
                spectrum.lowest
            ),
        });
    }
    // Written so that NaN refuses as well.
    if spectrum.lowest.is_nan() || spectrum.lowest <= floor {
        return Err(QError::Unsupported {
            what: format!(
                "certified AD gradient at an RHF root whose lowest singlet real \
                 orbital-Hessian eigenvalue {:e} Ha/rad^2 does not exceed the floor {floor:e}",
                spectrum.lowest
            ),
            hint: Some(
                "a negative value is an RHF-to-RHF instability, a small one a near-singular \
                 stationarity Jacobian; neither is a certified smooth branch. \
                 grad::autodiff::gradient remains the uncertified proof"
                    .into(),
            ),
        });
    }
    ctx.check_cancelled()?;
    Ok(RootCertificate {
        lowest_internal: spectrum.lowest,
        floor,
        asymmetry: spectrum.asymmetry,
        rotations,
        residual: reference.residual,
        spin: report.and_then(|r| r.spin),
        complex: report.and_then(|r| r.complex),
        spin_flip: report.and_then(|r| r.spin_flip),
        diagnostics_converged: report.is_some_and(|r| r.converged),
    })
}

/// Lowest eigenvalue and symmetry defect of a materialized Hessian.
#[derive(Debug)]
struct Spectrum {
    lowest: f64,
    asymmetry: f64,
    /// `max(1, max|H|)`, the scale the relative tolerances refer to.
    scale: f64,
}

/// Materialize a one-channel Hessian action and diagonalize its symmetric part.
///
/// Column `a + n_virtual·i` is the image of the unit rotation `κ_ai = 1`, in
/// the column-major order of the `n_virtual × n_occupied` rotation block. The
/// columns are built serially in index order, so the matrix does not depend on
/// the worker count beyond what the action itself guarantees.
fn dense_spectrum(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    n_virtual: usize,
    n_occupied: usize,
) -> Result<Spectrum> {
    let dimension = n_virtual * n_occupied;
    // Nothing to vary: the minimum over an empty set, as in
    // `stability::lowest_mode`.
    if dimension == 0 {
        return Ok(Spectrum {
            lowest: f64::INFINITY,
            asymmetry: 0.0,
            scale: 1.0,
        });
    }
    if dimension > MAX_ROTATIONS {
        return Err(QError::Unsupported {
            what: format!("dense orbital Hessian over {dimension} rotations"),
            hint: Some(format!(
                "the certificate materializes at most {MAX_ROTATIONS}"
            )),
        });
    }
    let stage = ctx.child("orbital-hessian");
    let mut hessian = Matrix::zeros(dimension, dimension);
    let mut unit: Rotation = vec![Matrix::zeros(n_virtual, n_occupied)];
    for column in 0..dimension {
        stage.check_cancelled()?;
        let (a, i) = (column % n_virtual, column / n_virtual);
        unit[0].set(a, i, 1.0);
        let image = problem.hessian_vector(&unit)?;
        unit[0].set(a, i, 0.0);
        let [image] = image.as_slice() else {
            return Err(shape_mismatch());
        };
        if image.rows() != n_virtual || image.cols() != n_occupied {
            return Err(shape_mismatch());
        }
        for (row, &value) in image.as_slice().iter().enumerate() {
            hessian.set(row, column, value);
        }
        stage.progress(
            Some(column as u64 + 1),
            None,
            Some((column + 1) as f64 / dimension as f64),
        );
    }
    if !hessian.all_finite() {
        return Err(QError::Numeric {
            operation: "AD root certificate".into(),
            message: "the orbital Hessian contains a non-finite element".into(),
        });
    }
    let scale = hessian.max_abs().max(1.0);
    let mut asymmetry = 0.0_f64;
    for p in 0..dimension {
        for q in 0..p {
            let (upper, lower) = (hessian.get(q, p), hessian.get(p, q));
            asymmetry = asymmetry.max((upper - lower).abs());
            // Only the symmetric part enters `xᵀHx`, so its spectrum decides
            // definiteness whatever the measured defect.
            let mean = 0.5 * (upper + lower);
            hessian.set(q, p, mean);
            hessian.set(p, q, mean);
        }
    }
    if asymmetry > SYMMETRY_TOLERANCE * scale {
        return Err(QError::Unsupported {
            what: format!(
                "certified AD gradient from an orbital Hessian with symmetry defect \
                 {asymmetry:e} Ha/rad^2"
            ),
            hint: Some(format!(
                "at most {SYMMETRY_TOLERANCE:e} relative to max(1, max|H|) = {scale:e} is admitted"
            )),
        });
    }
    let (values, _) = linalg::eigh(&stage, &hessian)?;
    let lowest = values.first().copied().ok_or_else(shape_mismatch)?;
    Ok(Spectrum {
        lowest,
        asymmetry,
        scale,
    })
}

fn shape_mismatch() -> QError {
    QError::Numeric {
        operation: "AD root certificate".into(),
        message: "the Hessian action did not return one rotation block of the reference shape"
            .into(),
    }
}

#[cfg(test)]
mod tests;
