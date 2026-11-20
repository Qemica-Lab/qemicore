//! What the trainers share: one plain SCF loop per reference to measure a
//! starting density with, and the six small molecules the training sets
//! start from.
//!
//! [`iterate`] (closed shell) and [`iterate_spin`] (unrestricted) are
//! measuring loops, not a production SCF (no level shift, second-order
//! steps, stability analysis or incremental Fock builds): the same DIIS
//! iteration for every start, so that iteration counts compare starts and
//! nothing else. [`crate::pair_density`] trains and benchmarks through them
//! and [`crate::research::basis`] converges its exponent optimisations with
//! [`iterate`]. [`molecules`] are the geometries
//! [`crate::pair_density::molecules`] extends.
//!
//! Both were written for the first learned guess (superposed atomic
//! densities with learned atomic populations), which was measured not to
//! lower the iteration count below SAD's and was removed on 2026-11-18.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Occupation, Point};
use qemicore_scf::diis::Diis;
use qemicore_scf::driver::{
    Prepared, commutator_error, density_from_coefficients, diagonalize, trace_product,
};
use qemicore_tensor::dense::Matrix;

/// Convergence of the measuring loop on `‖FPS − SPF‖`.
pub const CONVERGENCE: f64 = 1e-8;
/// Iteration limit of the measuring loop.
pub const MAX_ITERATIONS: u32 = 128;

/// A plain DIIS RHF loop from a given density: energy, iterations and the
/// converged density. The same loop for every start, so that iteration
/// counts compare starts and nothing else.
///
/// # Errors
/// [`QError::ScfNoConvergence`] past [`MAX_ITERATIONS`]; integral and
/// linear-algebra failures; cancellation.
pub fn iterate(
    ctx: &Ctx,
    prep: &Prepared,
    n_occ: usize,
    start: &Matrix<f64>,
) -> Result<(f64, u32, Matrix<f64>)> {
    let mut diis = Diis::new(8);
    let mut density = start.clone();
    let mut last = f64::NAN;
    for iteration in 1..=MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let g = prep.eri.build_g(ctx, &density)?;
        let fock = prep.h_core.axpy(1.0, &g)?;
        let energy = 0.5 * (trace_product(&density, &prep.h_core) + trace_product(&density, &fock))
            + prep.e_nuclear;
        let error = commutator_error(&fock, &density, &prep.overlap)?;
        last = error.norm();
        if iteration > 1 && last < CONVERGENCE {
            return Ok((energy, iteration, density));
        }
        let extrapolated = diis.extrapolate(fock, &error)?;
        let (_, coefficients) = diagonalize(ctx, &extrapolated, &prep.x)?;
        density = density_from_coefficients(&coefficients, n_occ, prep.nbf, 2.0);
    }
    Err(QError::ScfNoConvergence {
        iterations: MAX_ITERATIONS,
        residual: last,
        threshold: CONVERGENCE,
        stage: "ai/training/iterate".into(),
    })
}

/// `a` over `b`, as one matrix: what the unrestricted loop hands DIIS, so
/// that both spins are extrapolated with one set of coefficients.
fn stacked(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let (n, m) = (a.rows(), a.cols());
    let mut out = Matrix::zeros(2 * n, m);
    for i in 0..n {
        for j in 0..m {
            out.set(i, j, a.get(i, j));
            out.set(n + i, j, b.get(i, j));
        }
    }
    out
}

/// A plain DIIS UHF loop from given spin densities: energy, iterations (one
/// build of both Fock matrices each) and the converged densities. The
/// unrestricted counterpart of [`iterate`], converged on the norm of both
/// spins' `FPS − SPF` together.
///
/// # Errors
/// As [`iterate`].
pub fn iterate_spin(
    ctx: &Ctx,
    prep: &Prepared,
    occ: Occupation,
    start: [&Matrix<f64>; 2],
) -> Result<(f64, u32, [Matrix<f64>; 2])> {
    let n = prep.nbf;
    let mut diis = Diis::new(8);
    let mut alpha = start[0].clone();
    let mut beta = start[1].clone();
    let mut last = f64::NAN;
    for iteration in 1..=MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let (j_alpha, k_alpha, j_beta, k_beta) = prep.eri.build_jk_pair(ctx, &alpha, &beta)?;
        let coulomb = prep.h_core.axpy(1.0, &j_alpha)?.axpy(1.0, &j_beta)?;
        let fock_alpha = coulomb.axpy(-1.0, &k_alpha)?;
        let fock_beta = coulomb.axpy(-1.0, &k_beta)?;
        let energy = 0.5
            * (trace_product(&alpha, &prep.h_core)
                + trace_product(&beta, &prep.h_core)
                + trace_product(&alpha, &fock_alpha)
                + trace_product(&beta, &fock_beta))
            + prep.e_nuclear;
        let error = stacked(
            &commutator_error(&fock_alpha, &alpha, &prep.overlap)?,
            &commutator_error(&fock_beta, &beta, &prep.overlap)?,
        );
        last = error.norm();
        if iteration > 1 && last < CONVERGENCE {
            return Ok((energy, iteration, [alpha, beta]));
        }
        let extrapolated = diis.extrapolate(stacked(&fock_alpha, &fock_beta), &error)?;
        let mut spin = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        for (half, fock) in spin.iter_mut().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    fock.set(i, j, extrapolated.get(half * n + i, j));
                }
            }
        }
        let (_, c_alpha) = diagonalize(ctx, &spin[0], &prep.x)?;
        let (_, c_beta) = diagonalize(ctx, &spin[1], &prep.x)?;
        alpha = density_from_coefficients(&c_alpha, occ.alpha, n, 1.0);
        beta = density_from_coefficients(&c_beta, occ.beta, n, 1.0);
    }
    Err(QError::ScfNoConvergence {
        iterations: MAX_ITERATIONS,
        residual: last,
        threshold: CONVERGENCE,
        stage: "ai/training/iterate_spin".into(),
    })
}

fn atom(symbol: &str, x: f64, y: f64, z: f64) -> Result<Atom> {
    Atom::new(symbol, Point::bohr(x, y, z))
}

/// The training and benchmark molecules: name and geometry at `scale` times
/// approximate equilibrium bond lengths (entered from memory; sampling
/// points only, never reference data).
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
pub fn molecules(scale: f64) -> Result<Vec<(String, Molecule)>> {
    let diatomic = |a: &str, b: &str, r: f64| -> Result<Molecule> {
        Molecule::new(
            vec![atom(a, 0.0, 0.0, 0.0)?, atom(b, 0.0, 0.0, r * scale)?],
            0,
            1,
        )
    };
    let water = {
        let (r, half) = (1.81 * scale, (104.5_f64 / 2.0).to_radians());
        Molecule::new(
            vec![
                atom("O", 0.0, 0.0, 0.0)?,
                atom("H", r * half.sin(), 0.0, r * half.cos())?,
                atom("H", -r * half.sin(), 0.0, r * half.cos())?,
            ],
            0,
            1,
        )?
    };
    let ammonia = {
        let r = 1.91 * scale;
        let cos_hnh = 106.7_f64.to_radians().cos();
        let sin_alpha = ((2.0 / 3.0) * (1.0 - cos_hnh)).sqrt();
        let cos_alpha = (1.0 - sin_alpha * sin_alpha).sqrt();
        let mut atoms = vec![atom("N", 0.0, 0.0, 0.0)?];
        for k in 0..3 {
            let phi = 2.0 * std::f64::consts::PI * f64::from(k) / 3.0;
            atoms.push(atom(
                "H",
                r * sin_alpha * phi.cos(),
                r * sin_alpha * phi.sin(),
                r * cos_alpha,
            )?);
        }
        Molecule::new(atoms, 0, 1)?
    };
    let methane = {
        let r = 2.05 * scale / 3.0_f64.sqrt();
        let mut atoms = vec![atom("C", 0.0, 0.0, 0.0)?];
        for (x, y, z) in [
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ] {
            atoms.push(atom("H", r * x, r * y, r * z)?);
        }
        Molecule::new(atoms, 0, 1)?
    };
    Ok(vec![
        (format!("H2@{scale}"), diatomic("H", "H", 1.40)?),
        (format!("LiH@{scale}"), diatomic("Li", "H", 3.02)?),
        (format!("HF@{scale}"), diatomic("F", "H", 1.73)?),
        (format!("H2O@{scale}"), water),
        (format!("NH3@{scale}"), ammonia),
        (format!("CH4@{scale}"), methane),
    ])
}
