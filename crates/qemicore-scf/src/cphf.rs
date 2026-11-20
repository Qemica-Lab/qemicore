//! The coupled-perturbed Hartree–Fock response to a static one-electron
//! perturbation.
//!
//! # One solve where six SCF runs were
//!
//! A static polarizability is `∂μ_l/∂F_k`, and the engine has been computing
//! it by converging the SCF in six applied fields and differencing the
//! dipoles. That is exact to the finite difference and costs six SCF runs;
//! it also inherits the step-size trade every finite difference has.
//!
//! The derivative is available directly. Under a perturbation `F·V` the
//! orbitals rotate by `κ` satisfying `H κ = −∂g/∂F`, with `H` the orbital
//! Hessian the second-order SCF already applies to a vector
//! ([`crate::soscf::SecondOrder::hessian_vector`]) and `g` the orbital
//! gradient. The response is then a contraction of `κ` with the
//! perturbation. Three preconditioned conjugate-gradient solves — one per
//! field direction — replace the six converged SCF runs, and each costs a
//! few Fock builds rather than a whole iteration history.
//!
//! # The factor, fixed by the uncoupled limit
//!
//! [`crate::soscf::Rhf`] carries a factor of four on both its gradient and
//! its Hessian, so the equations here inherit it: with `V` the perturbation's
//! virtual–occupied block in the molecular-orbital basis, the solve is
//! `H κ = 4V` and the response is `R_kl = 4 Σ_ai V^l_ai κ^k_ai`.
//!
//! Both fours are pinned by a case with an answer written down. Drop the
//! two-electron coupling and `H` is diagonal with entries `4(ε_a − ε_i)`, so
//! `κ_ai = V_ai/(ε_a − ε_i)` and the response collapses to
//! `4 Σ_ai V_ai²/(ε_a − ε_i)` — the sum-over-states expression for a closed
//! shell, where the four is two for the spin sum and two for the two ways an
//! excitation and its reverse contribute. A test holds exactly that limit
//! against a hand-summed value, and the polarizability test holds the
//! coupled result against the finite-field one.
//!
//! # What it does not do
//!
//! [`solve`] retains the restricted closed-shell convention. [`open_shell`]
//! supplies spin-coupled UHF and constrained shared-orbital ROHF responses.
//! No exchange-correlation response kernel or frequency dependence is implicit.

pub mod block;
pub mod directional;
pub mod open_shell;
pub mod operators;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::Repulsion;
use qemicore_tensor::dense::Matrix;

use crate::soscf::{Rotation, SecondOrder, axpy, dot, norm, scaled, zeros_like};

/// Relative residual at which a solve is converged.
///
/// This controls the linear solve, independently of the reference's SCF
/// convergence and of any finite-field truncation used for comparison.
pub const TOLERANCE: f64 = 1e-9;

/// Conjugate-gradient iterations allowed per direction.
///
/// The preconditioned operator's condition number is set by the spread of
/// orbital-energy differences, which is a few hundred at most for the bases
/// this build vendors; two hundred iterations is far past what any of them
/// needs and short of a run that has stopped converging.
pub const MAX_ITERATIONS: usize = 200;

/// The response to a set of perturbations, and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// Gradient/rotation contraction, one row per perturbation. For RHF this
    /// is `R_kl = 4 Σ_ai V^l_ai κ^k_ai`; open-shell spin factors are applied by
    /// [`open_shell`].
    ///
    /// Symmetric to the solver's tolerance for a symmetric response operator.
    /// Screened/nonvariational XC kernels need not have that symmetry; their
    /// raw asymmetry must not be silently attributed to the linear solver.
    pub tensor: Vec<Vec<f64>>,
    /// Krylov iterations, one entry per perturbation (CG for HF, GMRES for KS).
    pub iterations: Vec<usize>,
    /// The largest relative residual any solve finished on.
    pub residual: f64,
}

/// Solve the coupled-perturbed equations for every perturbation and contract
/// the responses.
///
/// `perturbations` are one-electron operators in the atomic-orbital basis —
/// the dipole components, for a polarizability. `fock`, `coefficients` and
/// `n_occupied` describe the converged closed-shell reference, and `eri` is
/// the two-electron representation the reference used, so a fitted or
/// integral-direct job solves through its own Hamiltonian rather than
/// building a second one.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for incompatible reference or perturbation
/// dimensions, [`QError::Numeric`] if a solve stalls without reaching
/// [`TOLERANCE`], and passes through Fock-build failures and cancellation.
pub fn solve(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
    exact_exchange: f64,
) -> Result<Response> {
    let nbf = coefficients.rows();
    if n_occupied > coefficients.cols() || fock.rows() != nbf || fock.cols() != nbf {
        return Err(QError::InvalidInput {
            field: "cphf.reference".into(),
            message: format!(
                "a {}x{} coefficient matrix and {n_occupied} occupied orbitals \
                 require at least {n_occupied} columns and a {nbf}x{nbf} Fock matrix; \
                 got {}x{}",
                nbf,
                coefficients.cols(),
                fock.rows(),
                fock.cols()
            ),
        });
    }
    for (index, perturbation) in perturbations.iter().enumerate() {
        if perturbation.rows() != nbf || perturbation.cols() != nbf {
            return Err(QError::InvalidInput {
                field: "perturbation".into(),
                message: format!(
                    "perturbation {index} is {}x{}; the basis has {nbf} functions",
                    perturbation.rows(),
                    perturbation.cols()
                ),
            });
        }
    }
    let problem = crate::soscf::Rhf::with_exact_exchange(
        ctx,
        fock,
        coefficients,
        n_occupied,
        eri,
        exact_exchange,
    )?;

    restricted_response(ctx, &problem, coefficients, n_occupied, perturbations)
}

fn restricted_response(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    // Each perturbation's virtual-occupied block, which is its orbital
    // gradient up to the factor the problem carries.
    let blocks: Vec<Matrix<f64>> = perturbations
        .iter()
        .map(|v| virtual_occupied(v, coefficients, n_occupied))
        .collect::<Result<_>>()?;

    let mut tensor = vec![vec![0.0; perturbations.len()]; perturbations.len()];
    let mut iterations = Vec::with_capacity(perturbations.len());
    let mut worst = 0.0_f64;
    for (k, block) in blocks.iter().enumerate() {
        ctx.check_cancelled()?;
        let (kappa, taken, residual) = conjugate_gradient(ctx, problem, block)?;
        iterations.push(taken);
        worst = worst.max(residual);
        for (l, other) in blocks.iter().enumerate() {
            tensor[k][l] = 4.0 * trace_product(other, &kappa);
        }
    }
    Ok(Response {
        tensor,
        iterations,
        residual: worst,
    })
}

/// `V_ai = Σ_μν C_μa V_μν C_νi`, the virtual–occupied block.
pub(crate) fn virtual_occupied(
    perturbation: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
) -> Result<Matrix<f64>> {
    let nbf = coefficients.rows();
    let nmo = coefficients.cols();
    let mut occupied = Matrix::zeros(nbf, n_occupied);
    let mut virtual_ = Matrix::zeros(nbf, nmo - n_occupied);
    for mu in 0..nbf {
        for i in 0..n_occupied {
            occupied.set(mu, i, coefficients.get(mu, i));
        }
        for (slot, a) in (n_occupied..nmo).enumerate() {
            virtual_.set(mu, slot, coefficients.get(mu, a));
        }
    }
    virtual_
        .transpose()
        .matmul(&perturbation.matmul(&occupied)?)
}

/// `Σ_ai a_ai b_ai`.
fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

/// Preconditioned conjugate gradient for `H κ = 4V`.
///
/// The orbital Hessian of a *stable* closed shell is positive definite, so
/// conjugate gradient is the right method and a non-positive curvature is a
/// statement about the reference rather than about the solve — it is
/// reported as such: this solver requires positive curvature in the response
/// subspace and cannot solve through an orbital instability.
fn conjugate_gradient(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    perturbation: &Matrix<f64>,
) -> Result<(Matrix<f64>, usize, f64)> {
    let rhs: Rotation = vec![scaled(perturbation, 4.0)];
    let (rotation, iterations, residual) = conjugate_gradient_rotation(ctx, problem, &rhs)?;
    Ok((single(&rotation), iterations, residual))
}

fn conjugate_gradient_rotation(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    rhs: &Rotation,
) -> Result<(Rotation, usize, f64)> {
    ctx.check_cancelled()?;
    let precondition = problem.preconditioner();
    let target = norm(rhs);
    let mut kappa = zeros_like(rhs);
    if target == 0.0 {
        return Ok((kappa, 0, 0.0));
    }
    if !target.is_finite() {
        return Err(QError::Numeric {
            operation: "cphf".into(),
            message: "nonfinite perturbation norm".into(),
        });
    }
    let mut residual = rhs.clone();
    let mut z = apply_preconditioner(&residual, &precondition);
    let mut direction = z.clone();
    let mut rz = dot(&residual, &z);

    for iteration in 0..MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let h_direction = problem.hessian_vector(&direction)?;
        let curvature = dot(&direction, &h_direction);
        if !curvature.is_finite() || curvature <= 0.0 {
            return Err(QError::Numeric {
                operation: "cphf".into(),
                message: format!(
                    "the orbital Hessian has curvature {curvature:.3e} along a search \
                     direction; the response solver requires finite positive curvature. \
                     Check the numerical inputs and run a stability analysis (`engine.stability`)"
                ),
            });
        }
        let step = rz / curvature;
        kappa = axpy(&kappa, step, &direction)?;
        residual = axpy(&residual, -step, &h_direction)?;
        let relative = norm(&residual) / target;
        if relative <= TOLERANCE {
            return Ok((kappa, iteration + 1, relative));
        }
        z = apply_preconditioner(&residual, &precondition);
        let next = dot(&residual, &z);
        let beta = next / rz;
        rz = next;
        direction = axpy(&z, beta, &direction)?;
    }
    Err(QError::Numeric {
        operation: "cphf".into(),
        message: format!(
            "the response equations did not converge in {MAX_ITERATIONS} iterations; the \
             last relative residual was {:.3e} against a tolerance of {TOLERANCE:.1e}",
            norm(&residual) / target
        ),
    })
}

/// Divide by the preconditioner, entry by entry.
fn apply_preconditioner(v: &Rotation, precondition: &Rotation) -> Rotation {
    v.iter()
        .zip(precondition)
        .map(|(block, diagonal)| {
            let mut out = Matrix::zeros(block.rows(), block.cols());
            for i in 0..block.rows() {
                for j in 0..block.cols() {
                    let d = diagonal.get(i, j);
                    out.set(
                        i,
                        j,
                        if d.abs() > 0.0 {
                            block.get(i, j) / d
                        } else {
                            block.get(i, j)
                        },
                    );
                }
            }
            out
        })
        .collect()
}

/// The one block of a restricted rotation.
fn single(rotation: &Rotation) -> Matrix<f64> {
    rotation
        .first()
        .cloned()
        .unwrap_or_else(|| Matrix::zeros(0, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    use qemicore_mol::{Atom, Molecule, Point};

    #[test]
    fn invalid_references_are_refused_and_zero_response_needs_no_iterations() {
        let ctx = Ctx::new();
        let coefficients = Matrix::identity(2);
        let mut fock = Matrix::zeros(2, 2);
        fock.set(0, 0, -1.0);
        let eri = Repulsion::Dense(vec![0.0; 16]);
        let zero = Matrix::zeros(2, 2);
        for (operator, occupied) in [(&fock, 3), (&Matrix::zeros(3, 3), 1)] {
            let error = solve(
                &ctx,
                operator,
                &coefficients,
                occupied,
                &eri,
                std::slice::from_ref(&zero),
                1.0,
            )
            .expect_err("invalid reference");
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        let response = solve(
            &ctx,
            &fock,
            &coefficients,
            1,
            &eri,
            std::slice::from_ref(&zero),
            1.0,
        )
        .expect("zero perturbation");
        assert_eq!(response.tensor, vec![vec![0.0]]);
        assert_eq!(response.iterations, vec![0]);

        // Invert the occupied/virtual gap to give a negative orbital Hessian.
        fock.set(0, 0, 1.0);
        let mut perturbation = Matrix::zeros(2, 2);
        perturbation.set(0, 1, 1.0);
        perturbation.set(1, 0, 1.0);
        let error = solve(&ctx, &fock, &coefficients, 1, &eri, &[perturbation], 1.0)
            .expect_err("negative curvature");
        assert!(error.to_string().contains("curvature"), "{error}");
    }

    /// The converged reference and its Fock matrix, `F = h + G(P)`, which
    /// the result does not carry and one build recovers.
    fn reference(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: MdEngine,
    ) -> (crate::rhf::RhfResult, Matrix<f64>, Repulsion) {
        let converged =
            crate::rhf::run(ctx, mol, basis, &engine, crate::ScfSettings::default()).expect("scf");
        let eri = Repulsion::Dense(
            engine
                .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
                .expect("eri"),
        );
        let one = |operator| {
            engine
                .one_electron(ctx, mol, basis, operator, Derivative::Value)
                .expect("one-electron")
        };
        let h_core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core");
        let g = eri.build_g(ctx, &converged.density).expect("G");
        let fock = h_core.axpy(1.0, &g).expect("fock");
        (converged, fock, eri)
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.4309, -0.8867)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    /// **The uncoupled limit is the sum over states.**
    ///
    /// With the two-electron coupling switched off the Hessian is diagonal
    /// and the response must collapse to `4 Σ_ai V_ai²/(ε_a − ε_i)`, summed
    /// here from the orbital energies and the transformed dipole rather than
    /// taken from the solver. That pins both factors of four: one on the
    /// solve, one on the contraction.
    #[test]
    fn the_uncoupled_response_is_the_sum_over_states() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let (converged, fock, _) = reference(&ctx, &mol, &basis, engine);
        let dipole = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Dipole(qemicore_ints::Axis::Z),
                Derivative::Value,
            )
            .expect("dipole");

        // A zero two-electron representation makes the Hessian diagonal in
        // the orbital-energy differences and nothing else.
        let nbf = basis.n_functions();
        let empty = Repulsion::Dense(vec![0.0; nbf.pow(4)]);
        let response = solve(
            &ctx,
            &fock,
            &converged.coefficients,
            converged.n_occupied,
            &empty,
            std::slice::from_ref(&dipole),
            1.0,
        )
        .expect("solve");

        let block = virtual_occupied(&dipole, &converged.coefficients, converged.n_occupied)
            .expect("block");
        let n_occ = converged.n_occupied;
        let mut expected = 0.0;
        for a in 0..block.rows() {
            for i in 0..block.cols() {
                let gap = converged.orbital_energies[n_occ + a] - converged.orbital_energies[i];
                expected += 4.0 * block.get(a, i).powi(2) / gap;
            }
        }
        let found = response.tensor[0][0];
        assert!(
            (found - expected).abs() < 1e-9 * expected.abs(),
            "{found} vs {expected}"
        );
        assert!(response.residual <= TOLERANCE);
    }

    /// A perturbation of the wrong shape is refused, and the solve is
    /// symmetric over the three dipole components.
    #[test]
    fn the_response_is_symmetric_and_shapes_are_checked() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let (converged, fock, eri) = reference(&ctx, &mol, &basis, engine);
        let dipoles: Vec<Matrix<f64>> = [
            qemicore_ints::Axis::X,
            qemicore_ints::Axis::Y,
            qemicore_ints::Axis::Z,
        ]
        .iter()
        .map(|axis| {
            engine
                .one_electron(
                    &ctx,
                    &mol,
                    &basis,
                    OneElectronOperator::Dipole(*axis),
                    Derivative::Value,
                )
                .expect("dipole")
        })
        .collect();

        let response = solve(
            &ctx,
            &fock,
            &converged.coefficients,
            converged.n_occupied,
            &eri,
            &dipoles,
            1.0,
        )
        .expect("solve");
        for k in 0..3 {
            for l in 0..3 {
                assert!(
                    (response.tensor[k][l] - response.tensor[l][k]).abs() < 1e-8,
                    "({k},{l}): {} vs {}",
                    response.tensor[k][l],
                    response.tensor[l][k]
                );
            }
            assert!(
                response.tensor[k][k] > 0.0,
                "a diagonal response is positive"
            );
        }

        assert_eq!(
            solve(
                &ctx,
                &fock,
                &converged.coefficients,
                converged.n_occupied,
                &eri,
                &[Matrix::zeros(2, 2)],
                1.0,
            )
            .expect_err("refused")
            .code(),
            "INVALID_INPUT"
        );
    }
}
