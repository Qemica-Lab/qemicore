//! A closed-shell self-consistent field in an orthonormal basis, with a
//! caller-supplied two-electron term.
//!
//! The SCF driver in `qemicore-scf` takes a molecule and a basis and builds
//! its own one-electron operator; an embedded problem has neither. Its
//! orbitals live in a fragment-plus-bath space or in the reference's own
//! molecular orbitals, its one-electron operator carries an embedding
//! potential and possibly a level-shift projector, and its two-electron term
//! is Hartree–Fock in one method and a density functional in another. So the
//! loop is here, small, and takes the two-electron term as a closure.
//!
//! Roothaan iterations extrapolated by DIIS on the commutator `FD − DF`
//! (Pulay), converged on the largest element of that commutator. The energy
//! is `2 tr[D h]` plus whatever the closure reports for its term, so a
//! functional's energy is the functional's and not an average of matrices.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::linear::{symmetrized, trace_product};
use crate::spin_ci::SpinHamiltonian;

/// Largest disagreement between the converged density and the aufbau
/// occupation of the Fock matrix it converged that is still one determinant.
const AUFBAU_TOLERANCE: f64 = 1e-6;

/// Convergence controls for the embedded self-consistent fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfSettings {
    /// Largest element of the commutator `FD − DF` at convergence, in
    /// Hartree, in the orthonormal basis the problem is solved in.
    pub convergence: f64,
    /// Fock builds allowed before the iteration is declared unconverged.
    pub max_iterations: u32,
    /// Fock matrices DIIS extrapolates over; `0` or `1` switches it off.
    pub diis_space: usize,
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: 1e-9,
            max_iterations: 200,
            diis_space: 8,
        }
    }
}

impl ScfSettings {
    /// Refuse settings no iteration can honour.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a threshold that is not positive and
    /// finite, no iterations, or a DIIS space above 20.
    pub(crate) fn validate(&self) -> Result<()> {
        let invalid = |message: String| QError::InvalidInput {
            field: "embed.scf".into(),
            message,
        };
        if !(self.convergence.is_finite() && self.convergence > 0.0) {
            return Err(invalid(format!(
                "a convergence threshold is a positive finite number; got {:e}",
                self.convergence
            )));
        }
        if self.max_iterations == 0 {
            return Err(invalid("at least one iteration is needed".into()));
        }
        if self.diis_space > 20 {
            return Err(invalid(format!(
                "{} DIIS vectors requested; the ceiling is 20",
                self.diis_space
            )));
        }
        Ok(())
    }
}

/// A converged closed-shell determinant in the orthonormal working basis.
#[derive(Debug, Clone)]
pub(crate) struct MeanField {
    /// `2 tr[D h]` plus the two-electron term's energy, at `density`.
    pub(crate) energy: f64,
    /// Eigenvectors of the Fock matrix at `density`, ascending, in columns.
    pub(crate) coefficients: Matrix<f64>,
    /// Their eigenvalues.
    pub(crate) orbital_energies: Vec<f64>,
    /// The per-spin density the iteration converged.
    pub(crate) density: Matrix<f64>,
    /// Fock builds performed.
    pub(crate) iterations: u32,
    /// Largest element of `FD − DF` at `density`.
    pub(crate) residual: f64,
}

/// `C_occ C_occᵀ` over the first `occupied` columns.
pub(crate) fn occupied_density(coefficients: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let n = coefficients.rows();
    let mut density = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let mut acc = 0.0;
            for k in 0..occupied {
                acc += coefficients.get(p, k) * coefficients.get(q, k);
            }
            density.set(p, q, acc);
            density.set(q, p, acc);
        }
    }
    density
}

/// The DIIS history and its extrapolation.
struct Diis {
    capacity: usize,
    focks: Vec<Matrix<f64>>,
    errors: Vec<Matrix<f64>>,
}

impl Diis {
    fn push(&mut self, fock: &Matrix<f64>, error: Matrix<f64>) {
        if self.capacity < 2 {
            return;
        }
        if self.focks.len() == self.capacity {
            self.focks.remove(0);
            self.errors.remove(0);
        }
        self.focks.push(fock.clone());
        self.errors.push(error);
    }

    /// The extrapolated Fock matrix, or `None` when the history cannot
    /// support one and the caller should use the plain matrix.
    fn extrapolate(&mut self) -> Result<Option<Matrix<f64>>> {
        while self.focks.len() >= 2 {
            let m = self.focks.len();
            let mut system = vec![0.0; (m + 1) * (m + 2)];
            let width = m + 2;
            for i in 0..m {
                for j in 0..m {
                    system[i * width + j] = trace_product(&self.errors[i], &self.errors[j]);
                }
                system[i * width + m] = -1.0;
                system[m * width + i] = -1.0;
            }
            system[m * width + m + 1] = -1.0;
            if let Some(weights) = solve_linear(&mut system, m + 1) {
                let n = self.focks[0].rows();
                let mut out = Matrix::zeros(n, n);
                for (weight, fock) in weights.iter().zip(&self.focks) {
                    out = out.axpy(*weight, fock)?;
                }
                return Ok(Some(symmetrized(&out)));
            }
            // A singular system: the oldest vector is the one the others
            // have made redundant.
            self.focks.remove(0);
            self.errors.remove(0);
        }
        Ok(None)
    }
}

/// Gaussian elimination with partial pivoting on an augmented `n × (n+1)`
/// system; `None` when a pivot is negligible against the matrix.
fn solve_linear(system: &mut [f64], n: usize) -> Option<Vec<f64>> {
    let width = n + 1;
    let scale = system.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if system[row * width + col].abs() > system[pivot * width + col].abs() {
                pivot = row;
            }
        }
        if system[pivot * width + col].abs() <= 1e-14 * scale {
            return None;
        }
        if pivot != col {
            for k in 0..width {
                system.swap(col * width + k, pivot * width + k);
            }
        }
        for row in (col + 1)..n {
            let factor = system[row * width + col] / system[col * width + col];
            for k in col..width {
                system[row * width + k] -= factor * system[col * width + k];
            }
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = system[row * width + n];
        for k in (row + 1)..n {
            acc -= system[row * width + k] * solution[k];
        }
        solution[row] = acc / system[row * width + row];
    }
    solution.iter().all(|x| x.is_finite()).then_some(solution)
}

/// Converge `F[D] = h + g[D]` for `occupied` doubly occupied orbitals.
///
/// `two_electron` maps a per-spin density to the two-electron part of the
/// Fock matrix and that term's energy. `guess` is the starting per-spin
/// density; without one the iteration starts from the eigenvectors of `h`.
///
/// # Errors
/// [`QError::ScfNoConvergence`] at the iteration limit, [`QError::Numeric`]
/// for a non-finite energy or a converged Fock matrix whose aufbau occupation
/// is not the density that converged it (a vanishing gap), and whatever the
/// closure and the eigensolver raise, cancellation included.
pub(crate) fn solve(
    ctx: &Ctx,
    stage: &str,
    h: &Matrix<f64>,
    occupied: usize,
    guess: Option<&Matrix<f64>>,
    settings: ScfSettings,
    two_electron: &mut dyn FnMut(&Matrix<f64>) -> Result<(Matrix<f64>, f64)>,
) -> Result<MeanField> {
    settings.validate()?;
    let n = h.rows();
    if h.cols() != n || occupied > n {
        return Err(QError::Numeric {
            operation: stage.into(),
            message: format!(
                "{occupied} occupied orbitals in a {}x{} problem",
                h.rows(),
                h.cols()
            ),
        });
    }
    let mut density = match guess {
        Some(guess) => guess.clone(),
        None => occupied_density(&linalg::eigh(ctx, h)?.1, occupied),
    };
    let mut diis = Diis {
        capacity: settings.diis_space,
        focks: Vec::new(),
        errors: Vec::new(),
    };
    let mut residual = f64::INFINITY;
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let (g, two_electron_energy) = two_electron(&density)?;
        let fock = symmetrized(&h.axpy(1.0, &g)?);
        let energy = 2.0 * trace_product(&density, h) + two_electron_energy;
        let fd = fock.matmul(&density)?;
        let error = fd.axpy(-1.0, &fd.transpose())?;
        residual = error.max_abs();
        if !energy.is_finite() || !residual.is_finite() {
            return Err(QError::Numeric {
                operation: stage.into(),
                message: "the energy or the Fock matrix is not finite".into(),
            });
        }
        if residual < settings.convergence {
            let (orbital_energies, coefficients) = linalg::eigh(ctx, &fock)?;
            let aufbau = occupied_density(&coefficients, occupied);
            let mismatch = aufbau.axpy(-1.0, &density)?.max_abs();
            if mismatch > AUFBAU_TOLERANCE {
                return Err(QError::Numeric {
                    operation: stage.into(),
                    message: format!(
                        "the converged density is not the aufbau occupation of its own Fock \
                         matrix (largest difference {mismatch:.3e}): it is a stationary point \
                         that occupies an orbital above an empty one, or the gap between \
                         occupied and virtual orbitals has closed"
                    ),
                });
            }
            return Ok(MeanField {
                energy,
                coefficients,
                orbital_energies,
                density,
                iterations: iteration,
                residual,
            });
        }
        diis.push(&fock, error);
        let next = diis.extrapolate()?.unwrap_or(fock);
        density = occupied_density(&linalg::eigh(ctx, &next)?.1, occupied);
    }
    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: stage.into(),
    })
}

/// A converged unrestricted determinant over spin orbitals.
#[derive(Debug, Clone)]
pub(crate) struct SpinMeanField {
    /// `tr[d h] + ½ tr[d g]` at `density`.
    pub(crate) energy: f64,
    /// Each spin's Fock eigenvectors, ascending, in columns, over that
    /// spin's orbitals.
    pub(crate) coefficients: [Matrix<f64>; 2],
    /// The spin-orbital density, block diagonal.
    pub(crate) density: Matrix<f64>,
}

/// The block of `m` over spin orbitals `start..start + len`.
fn block(m: &Matrix<f64>, start: usize, len: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(len, len);
    for p in 0..len {
        for q in 0..len {
            out.set(p, q, m.get(start + p, start + q));
        }
    }
    out
}

/// Unrestricted Hartree–Fock over the spin orbitals of `problem`: `n_α` α
/// orbitals then `n_β` β orbitals, the one-electron operator `h` block
/// diagonal and the two-electron integrals zero across spins within a pair, so
/// that `F = h + J[d] − K[d]` of the block-diagonal spin-orbital density `d`
/// is each spin's Fock operator in its block. Each block is filled by
/// aufbau with its own electrons; DIIS extrapolates the whole
/// block-diagonal matrix on the commutator `Fd − dF`, which keeps it block
/// diagonal.
///
/// # Errors
/// As [`solve`].
pub(crate) fn solve_unrestricted(
    ctx: &Ctx,
    stage: &str,
    problem: &SpinHamiltonian<'_>,
    electrons: [usize; 2],
    guess: &Matrix<f64>,
    settings: ScfSettings,
) -> Result<SpinMeanField> {
    settings.validate()?;
    let (h, eri, blocks) = (problem.one_body, problem.two_body, problem.blocks);
    let n = blocks[0] + blocks[1];
    if h.rows() != n || h.cols() != n || electrons[0] > blocks[0] || electrons[1] > blocks[1] {
        return Err(QError::Numeric {
            operation: stage.into(),
            message: format!(
                "{electrons:?} electrons in spin blocks {blocks:?} with a {}x{} operator",
                h.rows(),
                h.cols()
            ),
        });
    }
    let starts = [0, blocks[0]];
    let fill = |fock: &Matrix<f64>| -> Result<(Matrix<f64>, [Matrix<f64>; 2])> {
        let mut density = Matrix::zeros(n, n);
        let mut vectors = [Matrix::zeros(0, 0), Matrix::zeros(0, 0)];
        for spin in 0..2 {
            let part = block(fock, starts[spin], blocks[spin]);
            let c = if blocks[spin] == 0 {
                Matrix::zeros(0, 0)
            } else {
                linalg::eigh(ctx, &part)?.1
            };
            let d = occupied_density(&c, electrons[spin]);
            for p in 0..blocks[spin] {
                for q in 0..blocks[spin] {
                    density.set(starts[spin] + p, starts[spin] + q, d.get(p, q));
                }
            }
            vectors[spin] = c;
        }
        Ok((density, vectors))
    };
    let mut density = guess.clone();
    let mut diis = Diis {
        capacity: settings.diis_space,
        focks: Vec::new(),
        errors: Vec::new(),
    };
    let mut residual = f64::INFINITY;
    for _ in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let (coulomb, exchange) = crate::linear::coulomb_exchange(ctx, eri, &density)?;
        let g = coulomb.axpy(-1.0, &exchange)?;
        let fock = symmetrized(&h.axpy(1.0, &g)?);
        let energy = trace_product(&density, h) + 0.5 * trace_product(&density, &g);
        let fd = fock.matmul(&density)?;
        let error = fd.axpy(-1.0, &fd.transpose())?;
        residual = error.max_abs();
        if !energy.is_finite() || !residual.is_finite() {
            return Err(QError::Numeric {
                operation: stage.into(),
                message: "the energy or the Fock matrix is not finite".into(),
            });
        }
        if residual < settings.convergence {
            let (aufbau, coefficients) = fill(&fock)?;
            let mismatch = aufbau.axpy(-1.0, &density)?.max_abs();
            if mismatch > AUFBAU_TOLERANCE {
                return Err(QError::Numeric {
                    operation: stage.into(),
                    message: format!(
                        "the converged density is not the aufbau occupation of its own Fock \
                         matrices (largest difference {mismatch:.3e}): a spin occupies an \
                         orbital above an empty one, or its gap has closed"
                    ),
                });
            }
            return Ok(SpinMeanField {
                energy,
                coefficients,
                density,
            });
        }
        diis.push(&fock, error);
        let next = diis.extrapolate()?.unwrap_or(fock);
        density = fill(&next)?.0;
    }
    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: stage.into(),
    })
}

/// The Hartree–Fock two-electron term over dense integrals in the working
/// basis: `g = 2J[D] − K[D]` and its energy `tr[D g]`, for a per-spin `D`.
///
/// # Errors
/// As [`crate::linear::coulomb_exchange`].
pub(crate) fn hartree_fock_term(
    ctx: &Ctx,
    eri: &[f64],
    density: &Matrix<f64>,
) -> Result<(Matrix<f64>, f64)> {
    let (coulomb, exchange) = crate::linear::coulomb_exchange(ctx, eri, density)?;
    let g = coulomb.axpy(1.0, &coulomb)?.axpy(-1.0, &exchange)?;
    let energy = trace_product(density, &g);
    Ok((g, energy))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no two-electron term the answer is the lowest eigenvectors of
    /// `h`, found in one build, with the sum of their eigenvalues doubled.
    #[test]
    fn a_one_electron_problem_converges_to_its_eigenvectors() {
        let ctx = Ctx::new();
        let mut h = Matrix::zeros(3, 3);
        for (i, j, v) in [
            (0, 0, -1.0),
            (1, 1, -0.4),
            (2, 2, 0.3),
            (0, 1, 0.2),
            (1, 2, -0.1),
        ] {
            h.set(i, j, v);
            h.set(j, i, v);
        }
        let (values, _) = linalg::eigh(&ctx, &h).expect("eigh");
        let mut none = |_: &Matrix<f64>| Ok((Matrix::zeros(3, 3), 0.0));
        let mf = solve(&ctx, "test", &h, 2, None, ScfSettings::default(), &mut none).expect("scf");
        assert_eq!(mf.iterations, 1);
        assert!((mf.energy - 2.0 * (values[0] + values[1])).abs() < 1e-13);
        assert!(mf.residual < 1e-13);
    }

    /// The elimination solves a system with a known solution and refuses a
    /// singular one.
    #[test]
    fn the_linear_solve_recovers_a_known_solution_and_refuses_a_singular_system() {
        // [2 1; 1 3] x = [5; 10] → x = [1, 3]
        let mut system = vec![2.0, 1.0, 5.0, 1.0, 3.0, 10.0];
        let x = solve_linear(&mut system, 2).expect("solution");
        assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        let mut singular = vec![1.0, 2.0, 1.0, 2.0, 4.0, 2.0];
        assert!(solve_linear(&mut singular, 2).is_none());
    }

    /// Settings no iteration can honour are refused, and the limit is an
    /// error that names the stage.
    #[test]
    fn bad_settings_and_the_iteration_limit_are_refused() {
        let ctx = Ctx::new();
        let h = Matrix::identity(2);
        let mut none = |_: &Matrix<f64>| Ok((Matrix::zeros(2, 2), 0.0));
        for settings in [
            ScfSettings {
                convergence: 0.0,
                ..ScfSettings::default()
            },
            ScfSettings {
                max_iterations: 0,
                ..ScfSettings::default()
            },
            ScfSettings {
                diis_space: 21,
                ..ScfSettings::default()
            },
        ] {
            let error = solve(&ctx, "test", &h, 1, None, settings, &mut none).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        // A term that never lets the commutator vanish: the Fock matrix
        // alternates between two that share no eigenvector.
        let mut flip = false;
        let mut restless = |_: &Matrix<f64>| {
            flip = !flip;
            let mut g = Matrix::zeros(2, 2);
            if flip {
                g.set(0, 1, 1.0);
                g.set(1, 0, 1.0);
            } else {
                g.set(0, 0, 1.0);
                g.set(1, 1, -1.0);
            }
            Ok((g, 0.0))
        };
        let limited = ScfSettings {
            max_iterations: 5,
            diis_space: 0,
            ..ScfSettings::default()
        };
        let error = solve(&ctx, "test", &h, 1, None, limited, &mut restless).unwrap_err();
        assert_eq!(error.code(), "SCF_NO_CONV", "{error}");
    }

    /// A density that commutes with its Fock matrix but occupies the upper
    /// orbital is a stationary point and not the determinant asked for; it
    /// is refused rather than returned as converged.
    #[test]
    fn a_stationary_point_that_is_not_the_aufbau_determinant_is_refused() {
        let ctx = Ctx::new();
        let h = Matrix::identity(2);
        // F alternates between M and 2·1 − M, which share eigenvectors in
        // opposite order: the lowest orbital of one is the highest of the
        // other, so the second build commutes with the first's density.
        let mut flip = 1.0;
        let mut inverted = |_: &Matrix<f64>| {
            flip = -flip;
            let mut g = Matrix::zeros(2, 2);
            g.set(0, 1, flip);
            g.set(1, 0, flip);
            g.set(0, 0, flip);
            Ok((g, 0.0))
        };
        let plain = ScfSettings {
            diis_space: 0,
            ..ScfSettings::default()
        };
        let error = solve(&ctx, "test", &h, 1, None, plain, &mut inverted).unwrap_err();
        assert_eq!(error.code(), "NUMERIC", "{error}");
    }
}
