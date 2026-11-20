//! Opt-in orbital-Hessian evidence for a converged native X2C-HF reference.
//!
//! The spin-free one-electron X2C core is a fixed matrix: it does not depend on
//! the orbitals. So the second derivative of the energy under an orbital
//! rotation is the ordinary Hartree–Fock one with that core inside the Fock
//! matrix, and the probes in [`crate::soscf`] and the Davidson solver in
//! [`crate::stability`] answer the same question here as on the ordinary
//! route, with the same classes, names, thresholds and normalization. Nothing
//! is re-derived: the restricted and restricted-open analyses are the ordinary
//! drivers' own functions, and the unrestricted one repeats their check-only
//! arm.
//!
//! What the answer is: the lowest eigenvalue of the orbital Hessian, per
//! rotation class, at this converged determinant and inside this model. What
//! it is not: a ground-state, global-minimum or physical certificate. A
//! spin-free collinear model has no spin-orbit or Kramers-unrestricted
//! direction to test, and a negative eigenvalue is reported, never followed —
//! this route has neither a follow mode nor a broken-symmetry guess. The
//! Kohn–Sham references are not accepted at all, for the reason the ordinary
//! route declines them: every kernel here is the Hartree–Fock one.
//!
//! The analysis runs after the SCF and leaves it alone. It rebuilds the
//! two-electron operator the reference used, rebuilds the Fock matrices from
//! the returned densities, and refuses if the energy they give is not the
//! energy the reference reported — which is what a molecule or basis other
//! than the reference's own would produce.

use super::{Rhf, Rohf, Uhf, scf_settings};
use crate::{
    driver::{Prepared, prepare_x2c, trace_product},
    soscf,
    stability::{self, Report, StabilityMode, StabilitySettings},
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Scratch reserved while the two-electron operator is rebuilt and probed.
///
/// The class the SCF itself held and has released by the time this runs, so an
/// analysis is admitted wherever its reference was.
pub const WORKSPACE_BYTES: u64 = super::WORKSPACE_BYTES;

/// Largest admitted gap between the reference energy and the energy rebuilt
/// from its densities, in Hartree.
///
/// Far above what rebuilding a converged Fock matrix costs in rounding, on the
/// dense and the direct path alike, and far below what a different geometry,
/// basis or nuclear model would give.
pub const ENERGY_CONSISTENCY: f64 = 1e-8;

const FIELD: &str = "scf.x2c.stability";

/// Analyse a converged X2C-RHF reference: real, spin, complex and spin-flip.
///
/// The four classes of [`crate::rhf`]: restricted real rotations, the real
/// triplet (would an unrestricted determinant lie lower), imaginary singlet
/// rotations and the imaginary triplet. A class switched off in `settings` is
/// absent from the report rather than reported stable.
///
/// `spin-flip` is the imaginary triplet and nothing else. The non-collinear
/// rotations of a closed shell split into the real triplet and the imaginary
/// one, so that question is answered by `spin` and `spin-flip` together, and
/// its lowest eigenvalue is the lower of the two. The imaginary triplet is
/// also exactly half the `complex` eigenvalue — the exchange-only operator is
/// the same and only the parameter normalization differs: `real` and
/// `complex` turn both spins by the same angle, the two triplets turn them
/// oppositely by that angle over `√2`.
///
/// # Errors
/// Requires `StabilityMode::Check`, a finite non-negative threshold, a
/// positive finite tolerance and at least one Davidson iteration; `Follow` is
/// refused by name, and so is `spin_flip` without `real`, which would publish
/// half of the non-collinear answer under its whole name.
/// Requires the molecule, basis and nuclear model of the reference, and refuses
/// when the rebuilt energy differs from it by more than
/// [`ENERGY_CONSISTENCY`]. Reserves [`WORKSPACE_BYTES`], released on every
/// return; propagates integral, memory and cancellation failures.
pub fn rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Rhf<'_>,
    settings: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(settings, FIELD)?;
    closed_classes(settings, FIELD)?;
    let occupation = mol.occupation()?;
    if occupation.alpha != state.n_occupied() || occupation.beta != state.n_occupied() {
        return Err(invalid(
            FIELD,
            "molecular occupation must match the RHF reference",
        ));
    }
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/x2c/stability");
    let prep = prepare_x2c(
        stage.ctx(),
        mol,
        basis,
        scf_settings(state.settings),
        state.n_occupied(),
        &state.hamiltonian,
    )?;
    closed(
        stage.ctx(),
        &prep,
        state.density(),
        state.coefficients(),
        state.n_occupied(),
        state.energy_total(),
        settings,
        FIELD,
    )
}

/// Analyse a converged X2C-UHF reference: real, complex and spin-flip.
///
/// The unrestricted real rotations already contain the collinear
/// spin-breaking ones, so there is no separate spin class. Spin-flip asks the
/// non-collinear question, which no rotation of a collinear determinant can.
///
/// # Errors
/// As [`rhf`], against the UHF reference's two occupations.
pub fn uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Uhf<'_>,
    settings: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(settings, FIELD)?;
    let (alpha, beta) = (state.alpha(), state.beta());
    let occupation = mol.occupation()?;
    if occupation.alpha != alpha.n_occupied || occupation.beta != beta.n_occupied {
        return Err(invalid(
            FIELD,
            "molecular occupation must match the UHF reference",
        ));
    }
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/x2c/stability");
    let prep = prepare_x2c(
        stage.ctx(),
        mol,
        basis,
        scf_settings(state.settings),
        alpha.n_occupied,
        &state.hamiltonian,
    )?;
    unrestricted(
        stage.ctx(),
        &prep,
        [&alpha.density, &beta.density],
        [&alpha.coefficients, &beta.coefficients],
        [alpha.n_occupied, beta.n_occupied],
        state.energy_total(),
        settings,
        FIELD,
    )
}

/// Analyse a converged X2C-ROHF reference: real, complex and spin-flip.
///
/// Built from the two spin Fock matrices, never the effective one, so the
/// answer does not depend on the diagonal convention the iteration used.
/// Whether an unrestricted determinant lies lower is not a curvature question
/// at an ROHF solution and is not asked; see [`crate::rohf`].
///
/// # Errors
/// As [`rhf`], against the ROHF reference's two occupations.
pub fn rohf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Rohf<'_>,
    settings: StabilitySettings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    validate(settings, FIELD)?;
    let occupied = state.occupation();
    if mol.occupation()? != occupied {
        return Err(invalid(
            FIELD,
            "molecular occupation must match the ROHF reference",
        ));
    }
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let stage = ctx.stage("scf/x2c/stability");
    let prep = prepare_x2c(
        stage.ctx(),
        mol,
        basis,
        scf_settings(state.settings),
        occupied.alpha,
        &state.hamiltonian,
    )?;
    restricted_open(
        stage.ctx(),
        &prep,
        [state.density_alpha(), state.density_beta()],
        state.coefficients(),
        [occupied.alpha, occupied.beta],
        state.energy_total(),
        settings,
        FIELD,
    )
}

/// Refuse anything but a report-only analysis with usable Davidson controls.
///
/// The bounds are the ordinary route's, but for the sign of the threshold.
/// There a negative threshold is accepted and counts eigenvalues up to its
/// magnitude *above* zero as instabilities; here that would publish
/// "unstable" and a saddle-point warning for a determinant whose every
/// eigenvalue is positive, so it is refused. `Off` is refused as well as
/// `Follow`: a caller that did not want an analysis must not call for one,
/// and a report that was never computed must not exist.
pub(crate) fn validate(settings: StabilitySettings, field: &'static str) -> Result<()> {
    match settings.mode {
        StabilityMode::Check => {}
        StabilityMode::Follow => {
            return Err(invalid(
                field,
                "following an instability is not implemented for this reference; request check",
            ));
        }
        StabilityMode::Off => {
            return Err(invalid(
                field,
                "an analysis was requested with mode off; request check",
            ));
        }
    }
    if !settings.threshold.is_finite()
        || settings.threshold < 0.0
        || settings.max_iterations == 0
        || !settings.tolerance.is_finite()
        || settings.tolerance <= 0.0
    {
        return Err(invalid(
            field,
            "requires a finite non-negative threshold, a positive finite tolerance and at least one Davidson iteration",
        ));
    }
    Ok(())
}

/// Refuse the one class selection that misreads on a closed shell.
///
/// On an RHF reference the report's `spin-flip` is the imaginary triplet,
/// which is half of the non-collinear spectrum; the other half is the real
/// triplet, reported as `spin` and switched by `classes.real`. With `real`
/// off and `spin_flip` on, a determinant whose real triplet is negative would
/// read "spin-flip examined, stable" — while the unrestricted analysis of the
/// same determinant reports its spin-flip class unstable. Asking for
/// `spin_flip` therefore requires `real`; leaving both off is honest, and
/// names both under the classes not examined.
pub(crate) fn closed_classes(settings: StabilitySettings, field: &'static str) -> Result<()> {
    if settings.classes.spin_flip && !settings.classes.real {
        return Err(invalid(
            field,
            "on an RHF reference spin_flip is the imaginary triplet only and answers the non-collinear question together with the spin probe that real switches; request both or neither",
        ));
    }
    Ok(())
}

// The three analyses below take the prepared operators of the reference's own
// route — its core Hamiltonian, its two-electron integrals, its ion or nuclear
// energy — and are shared with the paired model route in
// `crate::model::extended::stability`, which differs only in that preparation.

/// Closed shell: rebuild `F = h + G(P)` and hand it to the RHF analysis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn closed(
    ctx: &Ctx,
    prep: &Prepared,
    density: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occ: usize,
    energy_total: f64,
    settings: StabilitySettings,
    field: &'static str,
) -> Result<Report> {
    conformable(prep, &[density, coefficients], field)?;
    let fock = prep.h_core.axpy(1.0, &prep.eri.build_g(ctx, density)?)?;
    let electronic = 0.5 * (trace_product(density, &prep.h_core) + trace_product(density, &fock));
    consistent(electronic + prep.e_nuclear, energy_total, field)?;
    crate::rhf::analyse_stability(ctx, &fock, coefficients, n_occ, &prep.eri, settings, 0)?
        .ok_or_else(not_analysed)
}

/// Two spin channels: rebuild both Fock matrices and probe each class.
///
/// The check-only arm of [`crate::uhf`]'s converged branch, in the same order
/// and with the same probes. That driver keeps the analysis inline with its
/// follow logic, which this route does not have, so the sequence is repeated
/// here rather than called; the two are held together by a test that runs both
/// on one reference.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unrestricted(
    ctx: &Ctx,
    prep: &Prepared,
    densities: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupied: [usize; 2],
    energy_total: f64,
    settings: StabilitySettings,
    field: &'static str,
) -> Result<Report> {
    conformable(
        prep,
        &[densities[0], densities[1], coefficients[0], coefficients[1]],
        field,
    )?;
    let [fock_alpha, fock_beta] = spin_focks(ctx, prep, densities, energy_total, field)?;
    let fock = [&fock_alpha, &fock_beta];

    let mut converged = true;
    let mut search = stability::Search::NONE;
    let mut probe = |problem: &dyn soscf::SecondOrder| -> Result<f64> {
        let found =
            stability::lowest_mode(ctx, problem, settings.max_iterations, settings.tolerance)?;
        converged &= found.converged;
        search = search.and(found.search);
        Ok(found.eigenvalue)
    };
    let internal = probe(&soscf::Uhf::new(
        ctx,
        fock,
        coefficients,
        occupied,
        &prep.eri,
    )?)?;
    let complex = settings
        .classes
        .complex
        .then(|| {
            probe(&soscf::UhfComplex::new(
                ctx,
                fock,
                coefficients,
                occupied,
                &prep.eri,
            )?)
        })
        .transpose()?;
    let spin_flip = settings
        .classes
        .spin_flip
        .then(|| {
            probe(&soscf::SpinFlip::new(
                ctx,
                fock,
                coefficients,
                occupied,
                &prep.eri,
            )?)
        })
        .transpose()?;

    Ok(Report {
        internal,
        spin: None,
        complex,
        spin_flip,
        converged,
        search,
        follows: 0,
    })
}

/// One shared orbital set: rebuild `F_α`, `F_β` and hand them to the ROHF
/// analysis, which never sees an effective Fock matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn restricted_open(
    ctx: &Ctx,
    prep: &Prepared,
    densities: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupied: [usize; 2],
    energy_total: f64,
    settings: StabilitySettings,
    field: &'static str,
) -> Result<Report> {
    conformable(prep, &[densities[0], densities[1], coefficients], field)?;
    let [fock_alpha, fock_beta] = spin_focks(ctx, prep, densities, energy_total, field)?;
    crate::rohf::analyse_stability(
        ctx,
        [&fock_alpha, &fock_beta],
        coefficients,
        occupied,
        &prep.eri,
        settings,
        0,
    )?
    .ok_or_else(not_analysed)
}

/// `F_σ = h + J(P_α + P_β) − K(P_σ)`, checked against the reference energy.
fn spin_focks(
    ctx: &Ctx,
    prep: &Prepared,
    [p_alpha, p_beta]: [&Matrix<f64>; 2],
    energy_total: f64,
    field: &'static str,
) -> Result<[Matrix<f64>; 2]> {
    let (j_alpha, k_alpha, j_beta, k_beta) = prep.eri.build_jk_pair(ctx, p_alpha, p_beta)?;
    let j_total = j_alpha.axpy(1.0, &j_beta)?;
    let fock_alpha = prep.h_core.axpy(1.0, &j_total)?.axpy(-1.0, &k_alpha)?;
    let fock_beta = prep.h_core.axpy(1.0, &j_total)?.axpy(-1.0, &k_beta)?;
    let p_total = p_alpha.axpy(1.0, p_beta)?;
    let electronic = 0.5
        * (trace_product(&p_total, &prep.h_core)
            + trace_product(p_alpha, &fock_alpha)
            + trace_product(p_beta, &fock_beta));
    consistent(electronic + prep.e_nuclear, energy_total, field)?;
    Ok([fock_alpha, fock_beta])
}

/// Every supplied matrix must live in the prepared basis.
fn conformable(prep: &Prepared, matrices: &[&Matrix<f64>], field: &'static str) -> Result<()> {
    if matrices.iter().any(|m| m.rows() != prep.nbf) {
        return Err(invalid(
            field,
            "the basis must be the one the reference was converged in",
        ));
    }
    Ok(())
}

/// The rebuilt energy must be the reference's own.
fn consistent(rebuilt: f64, reference: f64, field: &'static str) -> Result<()> {
    // Written so that a non-finite energy fails the comparison too.
    if (rebuilt - reference).abs() <= ENERGY_CONSISTENCY {
        return Ok(());
    }
    Err(invalid(
        field,
        "the energy rebuilt from the reference densities is not the reference energy; the molecule, basis and Hamiltonian must be the reference's own",
    ))
}

fn not_analysed() -> QError {
    QError::Internal {
        location: "scf/stability".into(),
        message: "a validated check-mode analysis returned no report".into(),
    }
}

fn invalid(field: &'static str, message: &str) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}
