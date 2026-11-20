//! Restricted open-shell Hartree–Fock.
//!
//! ROHF keeps **one** set of spatial orbitals and occupies some of them singly,
//! so the wavefunction is an exact `S²` eigenfunction by construction — the
//! property UHF gives up. The price is that there is no single Fock operator
//! whose eigenvectors are the ROHF orbitals; one has to be built.
//!
//! # The effective Fock matrix
//!
//! Orbitals split into three spaces: **closed** (doubly occupied), **open**
//! (singly occupied), and **virtual**. In the MO basis the effective operator is
//! assembled block by block from the UHF-like `F_α` and `F_β`, with
//! `F_c = ½(F_α + F_β)`:
//!
//! ```text
//!            closed   open    virtual
//! closed      F_c      F_β      F_c
//! open        F_β      F_c      F_α
//! virtual     F_c      F_α      F_c
//! ```
//!
//! The off-diagonal choices are what matter: coupling closed to open through
//! `F_β` and open to virtual through `F_α` is what makes the stationary point
//! the ROHF one. The diagonal blocks are **not** determined by the theory —
//! several conventions exist (Roothaan, Davidson, Guest–Saunders,
//! McWeeny–Diercksen) and they differ only in the diagonal blocks.
//!
//! **The converged energy is convention-independent; the orbital energies are
//! not.** So [`RohfResult::orbital_energies`] must not be read as ionization
//! potentials the way Koopmans' theorem allows for RHF — a caveat that is easy
//! to forget and produces confidently wrong spectroscopy.
//!
//! # Relationship to the other two
//!
//! - Closed shell: no open space, `F_α = F_β`, and ROHF collapses to RHF exactly.
//! - Versus UHF: ROHF is variationally *higher* (a constrained UHF) but spin-pure.
//!   `uhf_is_variationally_below_rohf` pins that ordering.

use crate::driver::FittingInfo;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::Orbitals;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

use crate::diis::Diis;
use crate::driver::{
    ScfSettings, commutator_error, density_from_coefficients, diagonalize, diagonalize_shifted,
    ensure_finite, prepare, trace_product,
};
use crate::guess::{Guess, GuessInputs, seed};
use crate::incremental::Incremental;
use crate::soscf::{self, SecondOrderMode, SoftModes, Stall, TrustRegion};
use crate::stability::{self, Report, StabilityMode, StabilitySettings};

/// A converged ROHF calculation.
#[derive(Debug, Clone)]
pub struct RohfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Nuclear repulsion, in Hartree.
    pub energy_nuclear: f64,
    /// Effective-Fock eigenvalues, ascending.
    ///
    /// Convention-dependent — see the module note. Do not read these as
    /// ionization potentials.
    pub orbital_energies: Vec<f64>,
    /// The single set of spatial orbitals.
    pub coefficients: Matrix<f64>,
    /// Alpha density `Σ_{i<n_α} C Cᵀ`.
    pub density_alpha: Matrix<f64>,
    /// Beta density `Σ_{i<n_β} C Cᵀ`.
    pub density_beta: Matrix<f64>,
    /// Iterations performed.
    pub iterations: u32,
    /// Final DIIS error norm.
    pub residual: f64,
    /// Electron occupation.
    pub occupation: Occupation,
    /// What stability analysis found, or `None` if it was not run.
    pub stability: Option<Report>,
    /// Error budget for this result.
    pub budget: Budget,
    /// What density fitting produced, when the Fock builds were fitted
    /// (`ScfSettings::fock`); `None` for the exact dense path.
    pub fitting: Option<FittingInfo>,
}

impl RohfResult {
    /// `<S²>`, which is exactly `S(S+1)` — ROHF is spin-pure by construction.
    ///
    /// Returned as a computed-looking value for symmetry with
    /// [`crate::uhf::UhfResult::s_squared`], but it is an identity, not a
    /// measurement.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.occupation.exact_s_squared()
    }

    /// Highest occupied orbital energy.
    #[must_use]
    pub fn homo(&self) -> Option<f64> {
        self.occupation
            .alpha
            .checked_sub(1)
            .and_then(|i| self.orbital_energies.get(i))
            .copied()
    }

    /// Lowest unoccupied orbital energy.
    #[must_use]
    pub fn lumo(&self) -> Option<f64> {
        self.orbital_energies.get(self.occupation.alpha).copied()
    }

    /// Total density `P_α + P_β`.
    ///
    /// # Errors
    /// Propagates matrix failures.
    pub fn density_total(&self) -> Result<Matrix<f64>> {
        self.density_alpha.axpy(1.0, &self.density_beta)
    }
}

/// Run ROHF to convergence.
///
/// # Errors
/// Returns [`QError::ScfNoConvergence`] at the iteration limit,
/// [`QError::Cancelled`] on cancellation, or a propagated failure.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
) -> Result<RohfResult> {
    run_with(ctx, mol, basis, engine, settings, Convention::default())
}

/// Run ROHF with an explicit diagonal-block convention.
///
/// # Errors
/// As [`run`].
pub fn run_with(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    convention: Convention,
) -> Result<RohfResult> {
    let ctx = ctx.child("rohf");
    let occ = mol.occupation()?;
    let prep = prepare(&ctx, mol, basis, engine, settings, occ.alpha)?;
    // The stability analysis this run ends with is admitted whole before a
    // starting density is paid for, on the quote a planner prices it with.
    // See `rhf`.
    if settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            prep.nbf,
            prep.x.cols(),
            stability::Determinant::RestrictedOpen {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    let Guess {
        alpha: p_alpha_guess,
        beta: p_beta_guess,
    } = seed(
        &ctx,
        settings.guess,
        &GuessInputs {
            mol,
            basis,
            engine,
            h_core: &prep.h_core,
            overlap: &prep.overlap,
            x: &prep.x,
            occ,
        },
    )?;
    // ROHF needs a coefficient set to build its effective Fock matrix in the MO
    // basis; the first one comes from the core Hamiltonian and is replaced after
    // the first cycle.
    let (_, coefficients) = diagonalize(&ctx, &prep.h_core, &prep.x)?;
    iterate(
        &ctx,
        &prep,
        [p_alpha_guess, p_beta_guess],
        coefficients,
        occ,
        settings,
        convention,
    )
}

// Hamiltonian-specific callers supply their own prepared core and guess, while
// retaining the operator's provenance outside this ordinary internal state.
pub(crate) fn iterate(
    ctx: &Ctx,
    prep: &crate::driver::Prepared,
    densities: [Matrix<f64>; 2],
    coefficients: Matrix<f64>,
    occ: Occupation,
    settings: ScfSettings,
    convention: Convention,
) -> Result<RohfResult> {
    iterate_operators(
        ctx,
        prep.operators(),
        densities,
        coefficients,
        occ,
        settings,
        convention,
    )
}

// One algorithm, for the reason given on `rhf::iterate_operators`: the
// loop-carried state now includes the stability follow counter.
#[allow(clippy::too_many_lines)]
pub(crate) fn iterate_operators(
    ctx: &Ctx,
    prep: crate::driver::Operators<'_>,
    densities: [Matrix<f64>; 2],
    mut coefficients: Matrix<f64>,
    occ: Occupation,
    settings: ScfSettings,
    convention: Convention,
) -> Result<RohfResult> {
    let nbf = prep.nbf;
    let [mut p_alpha, mut p_beta] = densities;

    let mut diis = Diis::new(settings.diis_space);
    // Density-difference builds on the direct path; the exact builders elsewhere.
    let mut builder = Incremental::new();
    let mut residual = f64::INFINITY;
    let mut follows = 0_u32;

    // Second-order state. `orbitals` is `None` until a density has been built
    // from a coefficient set: the pre-loop orbitals above come from the core
    // Hamiltonian while the density comes from the guess, so the two do not yet
    // describe the same determinant and a Newton step from them would be a step
    // from nowhere in particular.
    let mut orbitals: Option<Matrix<f64>> = None;
    let mut stall = Stall::new(settings.second_order);
    let mut trust = TrustRegion::new(settings.second_order);
    let mut soft = SoftModes::new(settings.soft_modes);
    let mut newton = settings.second_order.mode == SecondOrderMode::Always;
    let mut pending: Option<(f64, f64, bool)> = None;

    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;

        // One paired ERI sweep instead of two; bitwise identical by the same
        // argument and test as the UHF driver.
        // Both spins share one coefficient set; with it in hand the fitted
        // exchange takes the orbitals directly, and the dense path ignores them.
        let (j_alpha, k_alpha, j_beta, k_beta) = builder.build_jk_pair(
            ctx,
            prep.eri,
            &p_alpha,
            &p_beta,
            orbitals.as_ref().map(|c| {
                (
                    Orbitals {
                        coefficients: c,
                        occupied: occ.alpha,
                        scale: 1.0,
                    },
                    Orbitals {
                        coefficients: c,
                        occupied: occ.beta,
                        scale: 1.0,
                    },
                )
            }),
        )?;
        let j_total = j_alpha.axpy(1.0, &j_beta)?;
        let fock_alpha = prep.h_core.axpy(1.0, &j_total)?.axpy(-1.0, &k_alpha)?;
        let fock_beta = prep.h_core.axpy(1.0, &j_total)?.axpy(-1.0, &k_beta)?;

        // Same energy functional as UHF — ROHF constrains the orbitals, not the
        // expression.
        let p_total = p_alpha.axpy(1.0, &p_beta)?;
        let energy_electronic = 0.5
            * (trace_product(&p_total, prep.h_core)
                + trace_product(&p_alpha, &fock_alpha)
                + trace_product(&p_beta, &fock_beta));
        // Every iteration, not only at convergence — see the note in `rhf`.
        ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;

        let mut effective = effective_fock(
            &fock_alpha,
            &fock_beta,
            &coefficients,
            prep.overlap,
            occ,
            convention,
        )?;

        // The convergence measure uses the effective operator against the total
        // density: that is the quantity whose stationarity defines ROHF.
        let error = commutator_error(&effective, &p_total, prep.overlap)?;
        residual = error.norm();

        if let Some((previous_energy, predicted, at_boundary)) = pending.take() {
            let achieved = previous_energy - (energy_electronic + prep.e_nuclear);
            trust.update(achieved, predicted, at_boundary);
            soft.observe(achieved, predicted);
        }

        // The residual is computed just above to test convergence, and used to
        // be discarded here. It is the number a caller watching an SCF actually
        // wants: the energy can look settled for several iterations while the
        // density is still moving.
        ctx.partial(
            Some(u64::from(iteration)),
            Some(energy_electronic + prep.e_nuclear),
            None,
            Detail::ScfIteration {
                energy: energy_electronic + prep.e_nuclear,
                residual,
            },
        );

        if iteration > 1 && residual < settings.convergence {
            ensure_finite(energy_electronic + prep.e_nuclear, ctx.scope())?;
            let (orbital_energies, converged_c) = diagonalize(ctx, &effective, prep.x)?;

            // Built from `F_α` and `F_β`, never from the effective Fock matrix
            // whose diagonal blocks are convention-dependent. See the note on
            // [`soscf::Rohf`].
            let report = analyse_stability(
                ctx,
                [&fock_alpha, &fock_beta],
                &converged_c,
                [occ.alpha, occ.beta],
                prep.eri,
                settings.stability,
                follows,
            )?;
            if let Some(report) = report
                && report.is_followable(settings.stability.threshold)
                && settings.stability.mode == StabilityMode::Follow
                && follows < settings.stability.max_follows
            {
                {
                    let direction = internal_direction(
                        ctx,
                        [&fock_alpha, &fock_beta],
                        &converged_c,
                        [occ.alpha, occ.beta],
                        prep.eri,
                        settings.stability,
                    )?;
                    let step = settings.stability.follow_step;
                    let scaled: Vec<Matrix<f64>> = direction
                        .iter()
                        .map(|block| soscf::scaled(block, step))
                        .collect();
                    coefficients = soscf::rotate_rohf(&converged_c, &scaled, occ.alpha, occ.beta)?;
                    p_alpha = density_from_coefficients(&coefficients, occ.alpha, nbf, 1.0);
                    p_beta = density_from_coefficients(&coefficients, occ.beta, nbf, 1.0);
                    // The orbitals must describe the densities they sit beside:
                    // the next Fock build may take exchange from them, and a
                    // Newton step from the pre-kick set would rotate the wrong
                    // determinant.
                    orbitals = Some(coefficients.clone());
                    diis = Diis::new(settings.diis_space);
                    builder.reset();
                    // Restart the whole convergence apparatus — see `rhf`.
                    stall = Stall::new(settings.second_order);
                    trust = TrustRegion::new(settings.second_order);
                    soft = SoftModes::new(settings.soft_modes);
                    newton = settings.second_order.mode == SecondOrderMode::Always;
                    follows += 1;
                    continue;
                }
            }

            return Ok(finish(
                energy_electronic,
                prep.e_nuclear,
                orbital_energies,
                converged_c,
                p_alpha,
                p_beta,
                iteration,
                residual,
                occ,
                settings,
                report,
                prep.fitting,
            ));
        }

        if !newton
            && iteration > 1
            && stall.observe(
                residual,
                iteration,
                settings.max_iterations,
                settings.convergence,
            )
        {
            newton = settings.second_order.mode != SecondOrderMode::Off;
        }

        coefficients = if let Some(current) = orbitals.as_ref().filter(|_| newton) {
            // Built from `F_α` and `F_β`, not from the effective Fock matrix:
            // the energy's curvature is convention-independent and its diagonal
            // blocks are not. See the note on [`soscf::Rohf`].
            let problem = soscf::Rohf::new(
                ctx,
                [&fock_alpha, &fock_beta],
                current,
                [occ.alpha, occ.beta],
                prep.eri,
            )?;
            let step = soft.step(
                ctx,
                &problem,
                trust.radius(),
                settings.second_order.max_micro,
            )?;
            pending = Some((
                energy_electronic + prep.e_nuclear,
                step.predicted_decrease,
                step.at_boundary,
            ));
            soscf::rotate_rohf(current, &step.kappa, occ.alpha, occ.beta)?
        } else {
            if iteration > 1 {
                effective = diis.extrapolate(effective, &error)?;
            }
            // Level shifting uses the doubly-occupied space, which is the part
            // the effective Fock matrix treats unambiguously.
            let (_, new_c) = diagonalize_shifted(
                ctx,
                &effective,
                prep.x,
                prep.overlap,
                &p_beta,
                settings.level_shift,
            )?;
            new_c
        };
        p_alpha = density_from_coefficients(&coefficients, occ.alpha, nbf, 1.0);
        p_beta = density_from_coefficients(&coefficients, occ.beta, nbf, 1.0);
        orbitals = Some(coefficients.clone());
    }

    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: ctx.scope().to_string(),
    })
}

/// Which diagonal-block convention the effective Fock matrix uses.
///
/// The coupling blocks (closed-open, open-virtual) are fixed by the theory; the
/// three diagonal blocks are not, and the published conventions differ only
/// there. The converged **energy is identical** across them — only the orbital
/// energies change — which makes swapping conventions a genuine test of the
/// coupling blocks rather than a preference (`energy_is_convention_independent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Convention {
    /// All three diagonal blocks take the averaged operator `½(F_α + F_β)`.
    #[default]
    Roothaan,
    /// Davidson: closed takes `F_β`, open the average, virtual `F_α`.
    Davidson,
}

/// Which orbital space an index belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Space {
    /// Doubly occupied.
    Closed,
    /// Singly occupied.
    Open,
    /// Empty.
    Virtual,
}

fn space_of(index: usize, occ: Occupation) -> Space {
    if index < occ.beta {
        Space::Closed
    } else if index < occ.alpha {
        Space::Open
    } else {
        Space::Virtual
    }
}

/// Assemble the effective Fock matrix in the AO basis.
///
/// Built in the MO basis, where the block structure is defined, then transformed
/// back with `F_AO = S C F_MO Cᵀ S`. That back-transformation is what lets the
/// result be handed to the same orthogonalize-and-diagonalize path the other
/// drivers use, instead of ROHF needing its own.
fn effective_fock(
    fock_alpha: &Matrix<f64>,
    fock_beta: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    overlap: &Matrix<f64>,
    occ: Occupation,
    convention: Convention,
) -> Result<Matrix<f64>> {
    let f_alpha_mo = coefficients
        .transpose()
        .matmul(fock_alpha)?
        .matmul(coefficients)?;
    let f_beta_mo = coefficients
        .transpose()
        .matmul(fock_beta)?
        .matmul(coefficients)?;

    let n = f_alpha_mo.rows();
    let mut effective = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (f_alpha_mo.get(i, j), f_beta_mo.get(i, j));
            let closed = 0.5 * (a + b);
            let value = match (space_of(i, occ), space_of(j, occ)) {
                // Coupling blocks: fixed by the theory, and what select the ROHF
                // stationary point. Identical in every convention.
                (Space::Closed, Space::Open) | (Space::Open, Space::Closed) => b,
                (Space::Open, Space::Virtual) | (Space::Virtual, Space::Open) => a,
                // Diagonal blocks: the convention's free choice.
                (Space::Closed, Space::Closed) => match convention {
                    Convention::Roothaan => closed,
                    Convention::Davidson => b,
                },
                (Space::Virtual, Space::Virtual) => match convention {
                    Convention::Roothaan => closed,
                    Convention::Davidson => a,
                },
                // Closed-virtual and open-open take the average in both.
                _ => closed,
            };
            effective.set(i, j, value);
        }
    }

    // F_AO = S C F_MO C^T S
    let sc = overlap.matmul(coefficients)?;
    sc.matmul(&effective)?.matmul(&sc.transpose())
}

/// Analyse a converged ROHF solution.
///
/// `spin` is absent, and deliberately: "would UHF be lower?" is not a curvature
/// question here. A converged ROHF solution is generally *not* a UHF stationary
/// point — the UHF gradient survives in the closed-virtual block, equal and
/// opposite between spins — so the answer is a gradient, not an eigenvalue, and
/// the direct way to get it is to run UHF, which this engine does.
pub(crate) fn analyse_stability(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupation: [usize; 2],
    eri: &dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    settings: StabilitySettings,
    follows: u32,
) -> Result<Option<Report>> {
    if settings.mode == StabilityMode::Off {
        return Ok(None);
    }
    let mut converged = true;
    let mut search = stability::Search::NONE;
    let mut probe = |problem: &dyn soscf::SecondOrder| -> Result<f64> {
        let mode =
            stability::lowest_mode(ctx, problem, settings.max_iterations, settings.tolerance)?;
        converged &= mode.converged;
        search = search.and(mode.search);
        Ok(mode.eigenvalue)
    };

    let internal = probe(&soscf::Rohf::new(ctx, fock, coefficients, occupation, eri)?)?;
    let complex = settings
        .classes
        .complex
        .then(|| {
            probe(&soscf::RohfComplex::new(
                ctx,
                fock,
                coefficients,
                occupation,
                eri,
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
                [coefficients, coefficients],
                occupation,
                eri,
            )?)
        })
        .transpose()?;

    Ok(Some(Report {
        internal,
        spin: None,
        complex,
        spin_flip,
        converged,
        search,
        follows,
    }))
}

/// The descent direction among ROHF rotations.
fn internal_direction(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupation: [usize; 2],
    eri: &dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    settings: StabilitySettings,
) -> Result<soscf::Rotation> {
    let problem = soscf::Rohf::new(ctx, fock, coefficients, occupation, eri)?;
    Ok(
        stability::lowest_mode(ctx, &problem, settings.max_iterations, settings.tolerance)?
            .direction,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish(
    energy_electronic: f64,
    energy_nuclear: f64,
    orbital_energies: Vec<f64>,
    coefficients: Matrix<f64>,
    density_alpha: Matrix<f64>,
    density_beta: Matrix<f64>,
    iterations: u32,
    residual: f64,
    occupation: Occupation,
    settings: ScfSettings,
    report: Option<Report>,
    fitting: Option<FittingInfo>,
) -> RohfResult {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: residual.max(settings.convergence),
        plus: residual.max(settings.convergence),
        basis: ConfidenceBasis::Bound,
        coverage: None,
        calibration: None,
        source: Some("SCF convergence residue".into()),
    });
    if let Some(fitting) = fitting {
        budget.push(fitting.error_term());
    }

    RohfResult {
        stability: report,
        energy_total: energy_electronic + energy_nuclear,
        energy_electronic,
        energy_nuclear,
        orbital_energies,
        coefficients,
        density_alpha,
        density_beta,
        iterations,
        residual,
        occupation,
        budget,
        fitting,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rhf, uhf};
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Point};

    fn system(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            charge,
            mult,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    fn rohf_energy(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> RohfResult {
        let (mol, basis) = system(atoms, charge, mult);
        run(
            &Ctx::new(),
            &mol,
            &basis,
            &MdEngine::new(),
            ScfSettings::default(),
        )
        .expect("rohf")
    }

    /// With no open space, every block of the effective Fock matrix is the
    /// averaged operator and `F_α = F_β`, so ROHF *is* RHF. Exactly, not
    /// approximately — this is the check that catches a mis-assigned block or a
    /// wrong back-transformation.
    #[test]
    fn reduces_to_rhf_on_closed_shell_systems() {
        for atoms in [
            vec![("He", [0.0, 0.0, 0.0])],
            vec![("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
            vec![
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.1]),
                ("H", [0.0, -1.43, 1.1]),
            ],
        ] {
            let (mol, basis) = system(&atoms, 0, 1);
            let engine = MdEngine::new();
            let ro = run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("rohf");
            let r =
                rhf::run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
            assert!(
                (ro.energy_total - r.energy_total).abs() < 1e-9,
                "{}: ROHF {} vs RHF {}",
                mol.formula(),
                ro.energy_total,
                r.energy_total
            );
        }
    }

    /// One electron: no exchange partner, so ROHF, UHF, and the exact
    /// one-electron energy all coincide.
    #[test]
    fn hydrogen_atom_matches_the_one_electron_limit() {
        let r = rohf_energy(&[("H", [0.0, 0.0, 0.0])], 0, 2);
        assert!(
            (r.energy_total - -0.466_581_8).abs() < 1e-6,
            "H atom ROHF/STO-3G = {}, expected -0.4665818",
            r.energy_total
        );
    }

    /// The variational ordering, on systems where both methods converge to
    /// their global minimum.
    ///
    /// ROHF is a *constrained* UHF — one set of spatial orbitals instead of two —
    /// so at the global minimum it can never be lower. But that is a statement
    /// about global minima, **not** about whatever stationary point each method
    /// happens to find, and an earlier version of this test asserted it
    /// universally. It failed on BH triplet, where both methods branch-hop
    /// (recorded in `tests/scf_robustness.rs`), and on the open-p-shell atoms
    /// B, C, and N, where UHF converges cleanly to a solution half a hartree
    /// above ROHF.
    ///
    /// The systems below are ones where both behave, so the inequality is
    /// testing the methods rather than the guess.
    #[test]
    fn uhf_is_variationally_below_rohf() {
        const A: f64 = 1.889_726_124_625_770_2;
        for (atoms, mult) in [
            (vec![("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97 * A])], 2),
            (vec![("C", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.12 * A])], 2),
            (vec![("N", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.04 * A])], 3),
        ] {
            let (mol, basis) = system(&atoms, 0, mult);
            let engine = MdEngine::new();
            // OH and CH are slow here — 62 and 51 iterations — so the limit is
            // raised rather than the systems changed. They are slow because the
            // question is about the UHF/ROHF gap, which is smallest exactly
            // where the SCF has the least to pull it along.
            let settings = ScfSettings {
                max_iterations: 150,
                ..ScfSettings::default()
            };
            let ro = run(&Ctx::new(), &mol, &basis, &engine, settings).expect("rohf");
            let u = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("uhf");
            assert!(
                u.energy_total < ro.energy_total,
                "{} mult {mult}: UHF {} should lie strictly below ROHF {}",
                mol.formula(),
                u.energy_total,
                ro.energy_total
            );
            // And the gap should be small — a large one means they are describing
            // different states rather than the same one at different rigour.
            assert!(
                ro.energy_total - u.energy_total < 0.05,
                "{}: gap {} is too large to be the same state",
                mol.formula(),
                ro.energy_total - u.energy_total
            );
        }
    }

    /// The strongest internal check on the effective-Fock construction.
    ///
    /// Only the coupling blocks are determined by the theory; the three diagonal
    /// blocks are a free choice, and the published conventions differ exactly
    /// there. So the converged **energy must not depend on the convention** — if
    /// it does, a coupling block is wrong, which is otherwise very hard to see.
    /// Orbital energies are expected to differ, and are checked to differ, so
    /// the test cannot pass by the two conventions accidentally coinciding.
    #[test]
    fn energy_is_convention_independent() {
        const A: f64 = 1.889_726_124_625_770_2;
        for (atoms, mult) in [
            (vec![("O", [0.0, 0.0, 0.0])], 3),
            (vec![("C", [0.0, 0.0, 0.0])], 3),
            (vec![("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97 * A])], 2),
        ] {
            let (mol, basis) = system(&atoms, 0, mult);
            let engine = MdEngine::new();
            let settings = ScfSettings::default();
            let roothaan = run_with(
                &Ctx::new(),
                &mol,
                &basis,
                &engine,
                settings,
                Convention::Roothaan,
            )
            .expect("roothaan");
            let davidson = run_with(
                &Ctx::new(),
                &mol,
                &basis,
                &engine,
                settings,
                Convention::Davidson,
            )
            .expect("davidson");
            assert!(
                (roothaan.energy_total - davidson.energy_total).abs() < 1e-8,
                "{}: Roothaan {} vs Davidson {} — the energy must not depend on \
                 the diagonal-block convention",
                mol.formula(),
                roothaan.energy_total,
                davidson.energy_total
            );
            let orbitals_differ = roothaan
                .orbital_energies
                .iter()
                .zip(&davidson.orbital_energies)
                .any(|(a, b)| (a - b).abs() > 1e-6);
            assert!(
                orbitals_differ,
                "{}: the two conventions produced identical orbital energies, so \
                 this test is not exercising what it claims",
                mol.formula()
            );
        }
    }

    /// Spin purity is structural, not measured: one spatial orbital set cannot
    /// produce contamination.
    #[test]
    fn is_spin_pure_by_construction() {
        let r = rohf_energy(&[("O", [0.0, 0.0, 0.0])], 0, 3);
        assert!(
            (r.s_squared() - 2.0).abs() < 1e-12,
            "triplet <S^2> must be exactly 2, got {}",
            r.s_squared()
        );
    }

    /// The alpha and beta densities come from the *same* orbitals, so their
    /// difference is built only from the singly occupied ones and integrates to
    /// the unpaired count exactly.
    #[test]
    fn spin_density_integrates_to_the_unpaired_count() {
        let (mol, basis) = system(&[("O", [0.0, 0.0, 0.0])], 0, 3);
        let engine = MdEngine::new();
        let r = run(&Ctx::new(), &mol, &basis, &engine, ScfSettings::default()).expect("rohf");
        let prep = prepare(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            r.occupation.alpha,
        )
        .expect("prep");
        let spin = r
            .density_alpha
            .axpy(-1.0, &r.density_beta)
            .expect("spin density");
        let n_unpaired = trace_product(&spin, &prep.overlap);
        assert!(
            (n_unpaired - 2.0).abs() < 1e-9,
            "spin density integrates to {n_unpaired}, expected 2"
        );
    }

    #[test]
    fn energy_is_bitwise_identical_across_thread_counts() {
        let (mol, basis) = system(&[("O", [0.0, 0.0, 0.0])], 0, 3);
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    run(
                        &Ctx::new(),
                        &mol,
                        &basis,
                        &MdEngine::new(),
                        ScfSettings::default(),
                    )
                    .expect("rohf")
                    .energy_total
                })
        };
        let reference = at(1);
        for threads in [2, 4, 8] {
            assert_eq!(
                at(threads).to_bits(),
                reference.to_bits(),
                "ROHF energy is not bitwise reproducible at {threads} threads"
            );
        }
    }

    #[test]
    fn space_assignment_follows_the_occupation() {
        let occ = Occupation { alpha: 5, beta: 3 };
        assert_eq!(space_of(0, occ), Space::Closed);
        assert_eq!(space_of(2, occ), Space::Closed);
        assert_eq!(space_of(3, occ), Space::Open);
        assert_eq!(space_of(4, occ), Space::Open);
        assert_eq!(space_of(5, occ), Space::Virtual);
    }
}
