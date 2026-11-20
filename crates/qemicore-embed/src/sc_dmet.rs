//! Self-consistent density-matrix embedding of a closed-shell molecule: a
//! correlation potential fitted until the mean-field determinant the bath is
//! read from reproduces the clusters' correlated one-particle densities.
//!
//! # The loop
//!
//! [`crate::dmet`] is one shot: the bath comes from the reference
//! determinant and nothing the clusters learn flows back. Here (Knizia and
//! Chan, Phys. Rev. Lett. 109, 186404 (2012), for the lattice; the molecular
//! setting and its choices follow Wouters, Jiménez-Hoyos, Sun and Chan,
//! J. Chem. Theory Comput. 12, 2706 (2016)):
//!
//! 1. The **low-level Hamiltonian** is the reference's own Fock operator
//!    `f = Lᵀ(h + 2J[P] − K[P])L` in the local orbitals `L`, held fixed, plus
//!    a **correlation potential** `u` that is block-diagonal over the
//!    fragments: `u = Σ_x u_x` with `u_x` on fragment `x`'s orbitals, all of
//!    it ([`Potential::Full`]) or its diagonal ([`Potential::Diagonal`]).
//!    The low-level determinant is the aufbau ground state of `f + u`. At
//!    `u = 0` that must be the reference itself — a converged Hartree–Fock
//!    determinant — and a reference that is not the aufbau occupation of its
//!    own Fock operator (a Kohn–Sham one, say) is refused.
//! 2. The clusters, their solutions and the global chemical potential are
//!    exactly [`crate::dmet`]'s, built from that determinant: interacting
//!    bath, the core's Coulomb and exchange in the one-body term, and **no
//!    `u` in the cluster Hamiltonian** — with an interacting bath the
//!    molecule's own Hamiltonian acts in the cluster, and `u` acts only by
//!    moving the bath. The first iteration uses the reference determinant
//!    itself, so its energy is [`crate::dmet::run_with`]'s, bit for bit.
//! 3. `u` is refitted: it minimises
//!
//!    ```text
//!    Σ_x Σ_{p≤q ∈ S_x} w_pq [ (W_xᵀ D(u) W_x)_pq − ½ γ^x_pq ]² ,
//!    ```
//!
//!    with `D(u)` the low-level per-spin density, `W_x` cluster `x`'s
//!    orbitals held fixed during the fit, `γ^x` its solver's spin-summed
//!    density, `w = 1` on the diagonal and `2` off it (each pair counted
//!    once for both orders), and `S_x` the fragment's orbitals
//!    ([`Fit::Fragment`]) or the fragment's and the bath's
//!    ([`Fit::FragmentAndBath`]). The minimiser is the crate's
//!    Levenberg–Marquardt with the **analytic Jacobian** of first-order
//!    perturbation theory,
//!
//!    ```text
//!    ∂D/∂u_pq = Σ_{i occ, a virt} (c_a c_aᵀ V c_i c_iᵀ + c_i c_iᵀ V c_a c_aᵀ) / (ε_i − ε_a),
//!    V = e_p e_qᵀ + e_q e_pᵀ (p ≠ q),  e_p e_pᵀ (p = q),
//!    ```
//!
//!    tested against central differences. A uniform shift of `u` changes no
//!    density, so the fitted `u` is made traceless. A fit that reaches
//!    [`ScDmetSettings::fit_steps`] without converging is refused.
//! 4. Steps 1–3 repeat, the next `u` being the old one moved by
//!    [`ScDmetSettings::damping`] of the fitted change, until the fitted `u`
//!    differs from the one the bath was read from by less than
//!    [`ScDmetSettings::potential_convergence`] in every element. A loop that
//!    reaches [`ScDmetSettings::max_iterations`] is **refused** with
//!    [`QError::ScfNoConvergence`]; nothing is returned from it.
//!
//! The energy is the democratic one of [`crate::dmet`], at the last solve.
//!
//! # What is exact
//!
//! * With the mean-field solver every cluster returns the low-level
//!   determinant's own density, the residual vanishes at `u = 0`, and the
//!   loop stops after one solve at the Hartree–Fock energy.
//! * Without a two-electron interaction the same holds for the exact solver.
//! * With one fragment holding the molecule every cluster is the molecule:
//!   the energy is the solver's at every iteration, whatever `u` is. The
//!   potential does **not** vanish then — no determinant has the correlated
//!   density, and the fit moves `D(u)` to the nearest one it can reach; it
//!   stops changing after the second solve. Measured, not assumed.
//!
//! # What is not here
//!
//! The coupled-cluster solver is refused (it has no one-particle density
//! without the Λ equations, and the fit needs one). The low-level
//! Hamiltonian is the fixed reference Fock operator, not a Hartree–Fock
//! re-solved with `u`. Closed shells only, dense four-index integrals.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::dmet::{self, DmetResult, DmetSettings, OneShot};
use crate::fit::{self, Controls};
use crate::fragment::{self, Fragmentation, LocalOrbitals};
use crate::linear::{self, congruence, mebibytes};
use crate::scf;
use crate::solve::Solver;

pub use crate::periodic_dmet::Fit;

/// Smallest gap between the highest occupied and lowest empty orbital of
/// `f + u` at which the low-level determinant is defined.
pub const MIN_GAP: f64 = 1e-8;

/// Largest difference between the reference density and the aufbau
/// occupation of its own Fock operator that still counts as the same
/// determinant.
pub const AUFBAU_TOLERANCE: f64 = 1e-6;

/// Most correlation-potential parameters a fit is admitted for: the normal
/// equations are dense in them.
pub const MAX_PARAMETERS: usize = 2048;

/// Which elements of each fragment's block of the correlation potential are
/// fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Potential {
    /// Every element of the symmetric block.
    Full,
    /// The diagonal only: one site energy per fragment orbital.
    Diagonal,
}

/// Settings of a self-consistent DMET calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScDmetSettings {
    /// The clusters, their solver and the chemical potential, as in
    /// [`crate::dmet`]. The solver must be [`Solver::Casci`] or
    /// [`Solver::MeanField`].
    pub dmet: DmetSettings,
    /// Which elements of `u` are fitted.
    pub potential: Potential,
    /// Which density elements `u` is fitted to.
    pub fit: Fit,
    /// Largest change of an element of `u` between the potential a bath was
    /// read from and the one fitted after it, at convergence.
    pub potential_convergence: f64,
    /// Cluster solves allowed before the loop is refused.
    pub max_iterations: u32,
    /// Fraction of the fitted change of `u` taken at each iteration, in
    /// `(0, 1]`.
    pub damping: f64,
    /// Jacobians one fit may take before it is refused.
    pub fit_steps: u32,
    /// Largest parameter change of an accepted fit step at convergence.
    pub fit_step_tolerance: f64,
}

impl Default for ScDmetSettings {
    fn default() -> Self {
        Self {
            dmet: DmetSettings::default(),
            potential: Potential::Full,
            fit: Fit::Fragment,
            potential_convergence: 1e-6,
            max_iterations: 40,
            damping: 1.0,
            fit_steps: 200,
            fit_step_tolerance: 1e-10,
        }
    }
}

/// One cluster solve of the self-consistency.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// Total energy from this solve.
    pub energy_total: f64,
    /// The fitted chemical potential.
    pub chemical_potential: f64,
    /// `Σ_x N_x − N` at that potential.
    pub electron_error: f64,
    /// Gap of the low-level determinant the bath was read from.
    pub gap: f64,
    /// `(Σ w r²)^½` of the fit that followed, in electrons.
    pub fit_residual: f64,
    /// Jacobians that fit took.
    pub fit_steps: u32,
    /// Largest change of an element of `u` that fit asked for.
    pub potential_change: f64,
}

/// What a converged self-consistent DMET calculation produced.
#[derive(Debug, Clone)]
pub struct ScDmetResult {
    /// The last solve, as [`crate::dmet`] reports one. Its fragments'
    /// `mean_field_electrons` are the low-level determinant's populations.
    pub dmet: DmetResult,
    /// The energy of the first solve: one-shot DMET of the reference.
    pub one_shot_energy: f64,
    /// The correlation potential the last bath was read from, over the
    /// local orbitals (block-diagonal over the fragments, traceless).
    pub correlation_potential: Matrix<f64>,
    /// Every solve, in order.
    pub history: Vec<Iteration>,
    /// The last fit's residual, in electrons.
    pub fit_residual: f64,
    /// The last fit's change of `u`: below the convergence threshold.
    pub potential_change: f64,
    /// Which elements of `u` were fitted.
    pub potential: Potential,
    /// Which density elements `u` was fitted to.
    pub fit: Fit,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/sc_dmet".into(),
        message,
    }
}

/// The parameters of `u`: the `(p, q)`, `p ≤ q`, of every fitted element,
/// fragment by fragment.
fn layout(fragmentation: &Fragmentation, potential: Potential) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for fragment in &fragmentation.fragments {
        let orbitals = &fragment.orbitals;
        for (a, &p) in orbitals.iter().enumerate() {
            match potential {
                Potential::Diagonal => out.push((p, p)),
                Potential::Full => {
                    for &q in &orbitals[a..] {
                        out.push((p, q));
                    }
                }
            }
        }
    }
    out
}

/// Number of correlation-potential parameters for fragments of these sizes.
fn parameter_count(sizes: &[usize], potential: Potential) -> Option<usize> {
    let mut total = 0_usize;
    for &f in sizes {
        let count = match potential {
            Potential::Diagonal => f,
            Potential::Full => f.checked_mul(f.checked_add(1)?)? / 2,
        };
        total = total.checked_add(count)?;
    }
    Some(total)
}

/// Peak storage a self-consistent DMET calculation is admitted for, in
/// bytes: [`crate::dmet::workspace_bytes`], twelve more `nbf × nbf`
/// matrices for the low-level problem, and the fit's Jacobian and normal
/// equations for the largest admissible residual (every cluster of at most
/// `2f` orbitals fitted in full). Rounded up to a mebibyte.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(
    nbf: usize,
    fragment_orbitals: &[usize],
    potential: Potential,
) -> Result<u64> {
    let base = dmet::workspace_bytes(nbf, fragment_orbitals)?;
    let count = || -> Option<u128> {
        let parameters = parameter_count(fragment_orbitals, potential)? as u128;
        let mut residuals = 0_u128;
        for &f in fragment_orbitals {
            let n = (f as u128).checked_mul(2)?.min(nbf as u128);
            residuals = residuals.checked_add(n.checked_mul(n + 1)? / 2)?;
        }
        linear::squares(12, nbf)?
            .checked_add(residuals.checked_mul(parameters)?)?
            .checked_add(parameters.checked_mul(parameters)?.checked_mul(2)?)
    };
    Ok(base.saturating_add(mebibytes(count())?))
}

fn check_settings(settings: &ScDmetSettings) -> Result<()> {
    match settings.dmet.solver {
        // MP2 and CCSD(T) are refused by the one-shot settings check below.
        Solver::Casci | Solver::MeanField | Solver::Mp2 | Solver::CcsdT => {}
        Solver::Ccsd => {
            return Err(QError::Unsupported {
                what: "CCSD as a self-consistent DMET cluster solver".into(),
                hint: Some(
                    "the correlation potential is fitted to the clusters' one-particle \
                     densities, and coupled cluster without the lambda equations has none \
                     here; use CASCI, or one-shot DMET with CCSD"
                        .into(),
                ),
            });
        }
    }
    dmet::check_settings(&settings.dmet)?;
    if !(settings.potential_convergence.is_finite() && settings.potential_convergence > 0.0)
        || settings.max_iterations == 0
        || !(settings.damping > 0.0 && settings.damping <= 1.0)
        || settings.fit_steps == 0
        || !(settings.fit_step_tolerance.is_finite() && settings.fit_step_tolerance > 0.0)
    {
        return Err(invalid(
            "embed.sc_dmet.settings",
            format!(
                "the potential convergence and the fit step tolerance must be positive and \
                 finite, the damping in (0, 1], and at least one iteration and one fit step \
                 allowed; got {:e}, {:e}, {}, {} and {}",
                settings.potential_convergence,
                settings.fit_step_tolerance,
                settings.damping,
                settings.max_iterations,
                settings.fit_steps
            ),
        ));
    }
    Ok(())
}

/// The aufbau determinant of a one-electron operator.
#[derive(Debug, Clone)]
pub(crate) struct Determinant {
    /// Orbital energies, ascending.
    pub(crate) energies: Vec<f64>,
    /// Orbitals in columns.
    pub(crate) vectors: Matrix<f64>,
    /// Per-spin density of the lowest `pairs` orbitals.
    pub(crate) density: Matrix<f64>,
    /// Lowest empty minus highest occupied orbital energy.
    pub(crate) gap: f64,
}

/// The aufbau determinant of `fock + u` with `pairs` doubly occupied
/// orbitals; `None` when its gap is at or below [`MIN_GAP`].
pub(crate) fn determinant(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    u: &Matrix<f64>,
    pairs: usize,
) -> Result<Option<Determinant>> {
    let operator = linear::symmetrized(&fock.axpy(1.0, u)?);
    let (energies, vectors) = linalg::eigh(ctx, &operator)?;
    let n = energies.len();
    let gap = if pairs == 0 || pairs >= n {
        f64::INFINITY
    } else {
        energies[pairs] - energies[pairs - 1]
    };
    if gap.is_nan() || gap <= MIN_GAP {
        return Ok(None);
    }
    let density = scf::occupied_density(&vectors, pairs);
    Ok(Some(Determinant {
        energies,
        vectors,
        density,
        gap,
    }))
}

/// What one cluster's part of the residual is fitted to.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    /// The fitted cluster orbitals in the local basis, `nbf × s`.
    pub(crate) orbitals: Matrix<f64>,
    /// Half the solver's spin-summed density over them, `s × s`.
    pub(crate) half_density: Matrix<f64>,
}

fn targets(one: &OneShot, which: Fit) -> Result<Vec<Target>> {
    let mut out = Vec::with_capacity(one.clusters.len());
    for (cluster, solved) in one.clusters.iter().zip(&one.solved) {
        let span = match which {
            Fit::Fragment => cluster.fragment_orbitals,
            Fit::FragmentAndBath => cluster.orbitals(),
        };
        let orbitals = linear::columns(&cluster.local, 0..span)?;
        let mut half_density = Matrix::zeros(span, span);
        for a in 0..span {
            for b in 0..span {
                half_density.set(a, b, 0.5 * solved.one_particle.get(a, b));
            }
        }
        out.push(Target {
            orbitals,
            half_density,
        });
    }
    Ok(out)
}

/// `(w_ab)^½`: one on the diagonal, `√2` off it.
fn weight(a: usize, b: usize) -> f64 {
    if a == b {
        1.0
    } else {
        std::f64::consts::SQRT_2
    }
}

/// The weighted residual of every target at the low-level density
/// `density`.
pub(crate) fn residual(density: &Matrix<f64>, targets: &[Target]) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for target in targets {
        let projected = congruence(density, &target.orbitals)?;
        let span = target.orbitals.cols();
        for a in 0..span {
            for b in a..span {
                out.push(weight(a, b) * (projected.get(a, b) - target.half_density.get(a, b)));
            }
        }
    }
    Ok(out)
}

/// The analytic Jacobian of [`residual`] with respect to the parameters
/// `layout`, row-major `m × p`, at the determinant `det` with `pairs`
/// doubly occupied orbitals.
pub(crate) fn jacobian(
    det: &Determinant,
    targets: &[Target],
    layout: &[(usize, usize)],
    pairs: usize,
) -> Result<Vec<f64>> {
    let c = &det.vectors;
    let n = c.rows();
    let (o, v) = (pairs, n - pairs);
    let projections: Vec<Matrix<f64>> = targets
        .iter()
        .map(|t| t.orbitals.transpose().matmul(c))
        .collect::<Result<_>>()?;
    let rows: usize = targets
        .iter()
        .map(|t| t.orbitals.cols() * (t.orbitals.cols() + 1) / 2)
        .sum();
    let p = layout.len();
    let mut out = vec![0.0; rows * p];
    let mut coupling = vec![0.0; v * o];
    for (k, &(i_p, i_q)) in layout.iter().enumerate() {
        // M_ai = c_aᵀ V c_i / (ε_i − ε_a).
        for a in 0..v {
            for i in 0..o {
                let element = if i_p == i_q {
                    c.get(i_p, o + a) * c.get(i_p, i)
                } else {
                    c.get(i_p, o + a) * c.get(i_q, i) + c.get(i_q, o + a) * c.get(i_p, i)
                };
                coupling[a * o + i] = element / (det.energies[i] - det.energies[o + a]);
            }
        }
        let mut row = 0;
        for y in &projections {
            let span = y.rows();
            // Z = Y_virt M, s × o.
            let mut z = vec![0.0; span * o];
            for s in 0..span {
                for i in 0..o {
                    let mut acc = 0.0;
                    for a in 0..v {
                        acc += y.get(s, o + a) * coupling[a * o + i];
                    }
                    z[s * o + i] = acc;
                }
            }
            for a in 0..span {
                for b in a..span {
                    let mut acc = 0.0;
                    for i in 0..o {
                        acc += z[a * o + i] * y.get(b, i) + y.get(a, i) * z[b * o + i];
                    }
                    out[row * p + k] = weight(a, b) * acc;
                    row += 1;
                }
            }
        }
    }
    Ok(out)
}

fn unpacked(parameters: &[f64], layout: &[(usize, usize)], n: usize) -> Matrix<f64> {
    let mut u = Matrix::zeros(n, n);
    for (&value, &(p, q)) in parameters.iter().zip(layout) {
        u.set(p, q, value);
        u.set(q, p, value);
    }
    u
}

fn packed(u: &Matrix<f64>, layout: &[(usize, usize)]) -> Vec<f64> {
    layout.iter().map(|&(p, q)| u.get(p, q)).collect()
}

/// The fitted potential, its residual and the fit's steps.
struct Refit {
    potential: Matrix<f64>,
    residual: f64,
    steps: u32,
}

fn refit(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    u: &Matrix<f64>,
    targets: &[Target],
    layout: &[(usize, usize)],
    pairs: usize,
    settings: &ScDmetSettings,
) -> Result<Refit> {
    let n = fock.rows();
    let mut value = |x: &[f64]| -> Result<Option<Vec<f64>>> {
        let trial = unpacked(x, layout, n);
        match determinant(ctx, fock, &trial, pairs)? {
            Some(det) => Ok(Some(residual(&det.density, targets)?)),
            None => Ok(None),
        }
    };
    let mut derivative = |x: &[f64]| -> Result<Vec<f64>> {
        let trial = unpacked(x, layout, n);
        let det = determinant(ctx, fock, &trial, pairs)?.ok_or_else(|| {
            numeric("the low-level gap closed at an accepted point of the fit".into())
        })?;
        jacobian(&det, targets, layout, pairs)
    };
    let fitted = fit::minimise_analytic(
        ctx,
        &packed(u, layout),
        Controls {
            max_steps: settings.fit_steps,
            step_tolerance: settings.fit_step_tolerance,
            difference: 0.0,
        },
        &mut value,
        &mut derivative,
    )?;
    if !fitted.converged {
        return Err(numeric(format!(
            "the correlation-potential fit did not converge in {} steps (residual {:.3e} \
             electrons); raise fit_steps or loosen fit_step_tolerance",
            fitted.steps,
            fitted.cost.sqrt()
        )));
    }
    let mut potential = unpacked(&fitted.parameters, layout, n);
    let mut trace = 0.0;
    for p in 0..n {
        trace += potential.get(p, p);
    }
    let shift = trace / n as f64;
    for p in 0..n {
        potential.set(p, p, potential.get(p, p) - shift);
    }
    Ok(Refit {
        potential,
        residual: fitted.cost.sqrt(),
        steps: fitted.steps,
    })
}

/// Self-consistent DMET of `reference` over `fragments` in Löwdin orbitals.
///
/// # Errors
/// As [`run_with`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    settings: ScDmetSettings,
) -> Result<ScDmetResult> {
    run_with(ctx, reference, fragments, LocalOrbitals::Lowdin, settings)
}

/// Self-consistent DMET of `reference` over `fragments`, each a list of
/// atom indices that together contain every atom once, in the local
/// orbitals `orbitals`.
///
/// # Errors
/// Everything [`crate::dmet::run_with`] refuses; [`QError::Unsupported`] for
/// the coupled-cluster solvers and MP2, and for more than
/// [`MAX_PARAMETERS`] potential parameters; [`QError::InvalidInput`] for
/// settings out of range and for a reference that is not the aufbau ground
/// state of its own Fock operator; [`QError::Numeric`] for a low-level gap
/// that closes and a fit that does not converge;
/// [`QError::ScfNoConvergence`] when the potential has not converged after
/// [`ScDmetSettings::max_iterations`] solves; [`QError::MemoryExceeded`]
/// and [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "the self-consistency read top to bottom: low level, solve, fit, update"
)]
pub fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
    settings: ScDmetSettings,
) -> Result<ScDmetResult> {
    let ctx = ctx.child("embed/sc_dmet");
    ctx.check_cancelled()?;
    check_settings(&settings)?;
    let shape = reference.validate("self-consistent DMET")?;
    let sizes = dmet::fragment_sizes(reference, fragments)?;
    let parameters = parameter_count(&sizes, settings.potential).unwrap_or(usize::MAX);
    if parameters > MAX_PARAMETERS {
        return Err(QError::Unsupported {
            what: format!(
                "a correlation potential of {parameters} parameters; the dense fit's ceiling is \
                 {MAX_PARAMETERS}"
            ),
            hint: Some("use Potential::Diagonal or smaller fragments".into()),
        });
    }
    let _workspace = Reservation::new(
        &ctx,
        workspace_bytes(shape.nbf, &sizes, settings.potential)?,
    )?;
    let fragmentation = fragment::run_with(&ctx, reference, fragments, orbitals)?;
    let pairs = shape.occupied;
    let n = shape.nbf;
    let ao_density = reference.density(pairs);
    let reference_energy = dmet::determinant_energy(&ctx, reference, &ao_density)?;

    // The low-level Hamiltonian: the reference's Fock operator in the local
    // orbitals.
    let (coulomb, exchange) = linear::coulomb_exchange(&ctx, reference.eri, &ao_density)?;
    let fock_ao = reference
        .core_hamiltonian
        .axpy(2.0, &coulomb)?
        .axpy(-1.0, &exchange)?;
    let fock = congruence(&fock_ao, &fragmentation.orthogonalizer)?;
    let zero = determinant(&ctx, &fock, &Matrix::zeros(n, n), pairs)?.ok_or_else(|| {
        invalid(
            "embed.reference",
            format!(
                "the reference's Fock operator has no gap above {MIN_GAP:e} Eh at the Fermi \
                 level; the low-level determinant is not defined"
            ),
        )
    })?;
    let mismatch = zero.density.axpy(-1.0, &fragmentation.density)?.max_abs();
    if mismatch.is_nan() || mismatch > AUFBAU_TOLERANCE {
        return Err(invalid(
            "embed.reference",
            format!(
                "the reference determinant is not the aufbau ground state of its own Fock \
                 operator h + 2J - K (densities differ by {mismatch:.3e}); self-consistent DMET \
                 holds that operator fixed as its low level and needs a converged Hartree-Fock \
                 reference"
            ),
        ));
    }
    let layout = layout(&fragmentation, settings.potential);

    let mut u = Matrix::zeros(n, n);
    let mut current = fragmentation.clone();
    let mut current_ao = ao_density;
    let mut gap = zero.gap;
    let mut history = Vec::new();
    let mut one_shot_energy = None;
    for _ in 0..settings.max_iterations {
        ctx.check_cancelled()?;
        let one = dmet::embed_and_solve(
            &ctx,
            reference,
            &current_ao,
            &current,
            &settings.dmet,
            pairs,
        )?;
        let result = dmet::assemble(
            &ctx,
            reference,
            &current,
            &settings.dmet,
            reference_energy,
            &one,
        )?;
        one_shot_energy.get_or_insert(result.energy_total);
        let targets = targets(&one, settings.fit)?;
        let fitted = refit(&ctx, &fock, &u, &targets, &layout, pairs, &settings)?;
        let step = fitted.potential.axpy(-1.0, &u)?;
        let change = step.max_abs();
        history.push(Iteration {
            energy_total: result.energy_total,
            chemical_potential: result.chemical_potential,
            electron_error: result.electron_error,
            gap,
            fit_residual: fitted.residual,
            fit_steps: fitted.steps,
            potential_change: change,
        });
        if change < settings.potential_convergence {
            ctx.check_cancelled()?;
            return Ok(ScDmetResult {
                dmet: result,
                one_shot_energy: one_shot_energy.unwrap_or(f64::NAN),
                correlation_potential: u,
                history,
                fit_residual: fitted.residual,
                potential_change: change,
                potential: settings.potential,
                fit: settings.fit,
            });
        }
        u = u.axpy(settings.damping, &step)?;
        let det = determinant(&ctx, &fock, &u, pairs)?.ok_or_else(|| {
            numeric(format!(
                "the correlation potential closed the low-level gap (below {MIN_GAP:e} Eh) \
                 after {} iterations",
                history.len()
            ))
        })?;
        gap = det.gap;
        for fragment in &mut current.fragments {
            let mut population = 0.0;
            for &i in &fragment.orbitals {
                population += det.density.get(i, i);
            }
            fragment.electrons = 2.0 * population;
        }
        current_ao = linear::symmetrized(
            &fragmentation
                .orthogonalizer
                .matmul(&det.density)?
                .matmul(&fragmentation.orthogonalizer.transpose())?,
        );
        current.density = det.density;
    }
    let last = history
        .last()
        .map_or(f64::NAN, |step| step.potential_change);
    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual: last,
        threshold: settings.potential_convergence,
        stage: "embed/sc_dmet".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed symmetric operator with a gap at two pairs.
    fn operator(n: usize) -> Matrix<f64> {
        let mut f = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let x = (1 + 3 * i + 7 * j) as f64;
                let value = if i == j {
                    -1.0 + 0.45 * i as f64
                } else {
                    0.08 * (x * 0.61).sin()
                };
                f.set(i, j, value);
                f.set(j, i, value);
            }
        }
        f
    }

    /// Orthonormal columns: the first `cols` eigenvectors of a fixed
    /// matrix, which are orthonormal by construction.
    fn orbitals(ctx: &Ctx, n: usize, cols: usize) -> Matrix<f64> {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let value = ((2 + i * 5 + j * 11) as f64 * 0.37).cos();
                m.set(i, j, value);
                m.set(j, i, value);
            }
        }
        let (_, vectors) = linalg::eigh(ctx, &m).expect("eigh");
        linear::columns(&vectors, 0..cols).expect("columns")
    }

    /// The analytic Jacobian of the density fit against central
    /// differences of the residual, for both potential shapes, at a point
    /// away from zero.
    #[test]
    fn the_analytic_jacobian_matches_central_differences() {
        let ctx = Ctx::new();
        let n = 6;
        let pairs = 2;
        let fock = operator(n);
        let targets = vec![
            Target {
                orbitals: orbitals(&ctx, n, 3),
                half_density: Matrix::identity(3),
            },
            Target {
                orbitals: linear::columns(&Matrix::identity(n), 3..5).expect("unit"),
                half_density: Matrix::zeros(2, 2),
            },
        ];
        let fragments = [vec![0, 1, 2], vec![3, 4, 5]];
        for shape in [Potential::Full, Potential::Diagonal] {
            let mut layout = Vec::new();
            for orbitals in &fragments {
                for (a, &p) in orbitals.iter().enumerate() {
                    match shape {
                        Potential::Diagonal => layout.push((p, p)),
                        Potential::Full => layout.extend(orbitals[a..].iter().map(|&q| (p, q))),
                    }
                }
            }
            let x: Vec<f64> = (0..layout.len())
                .map(|k| 0.03 * ((k as f64) * 1.7).sin())
                .collect();
            let det = determinant(&ctx, &fock, &unpacked(&x, &layout, n), pairs)
                .expect("eigh")
                .expect("gap");
            let analytic = jacobian(&det, &targets, &layout, pairs).expect("jacobian");
            let m = analytic.len() / layout.len();
            let h = 1e-6;
            let mut worst = 0.0_f64;
            for k in 0..layout.len() {
                let mut shifted = x.clone();
                shifted[k] += h;
                let plus = determinant(&ctx, &fock, &unpacked(&shifted, &layout, n), pairs)
                    .expect("eigh")
                    .expect("gap");
                shifted[k] -= 2.0 * h;
                let minus = determinant(&ctx, &fock, &unpacked(&shifted, &layout, n), pairs)
                    .expect("eigh")
                    .expect("gap");
                let rp = residual(&plus.density, &targets).expect("r+");
                let rm = residual(&minus.density, &targets).expect("r-");
                for i in 0..m {
                    let difference = (rp[i] - rm[i]) / (2.0 * h);
                    worst = worst.max((difference - analytic[i * layout.len() + k]).abs());
                }
            }
            println!("{shape:?}: largest |analytic - difference| {worst:.3e}");
            assert!(worst < 1e-8, "{shape:?}: {worst:e}");
        }
    }

    /// A closed gap is reported as an undefined point, not a density.
    #[test]
    fn a_closed_gap_has_no_determinant() {
        let ctx = Ctx::new();
        let degenerate = Matrix::identity(4);
        assert!(
            determinant(&ctx, &degenerate, &Matrix::zeros(4, 4), 2)
                .expect("eigh")
                .is_none()
        );
    }
}
