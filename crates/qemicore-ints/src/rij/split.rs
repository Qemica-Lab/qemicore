//! The fitted Coulomb matrix without the three-index tensor: integral-direct
//! RI-J in the Hermite basis (Split-RI-J).
//!
//! [`super::coulomb`] reads a stored tensor twice, `naux · n²` doubles that
//! exist for the length of an SCF. The Coulomb matrix does not need them:
//!
//! ```text
//! γ_P  = Σ_μν (P|μν) D_μν          the density seen by each auxiliary function
//! c    = J⁻¹ γ                     the fitting coefficients, (P|Q) the metric
//! J_μν = Σ_P (μν|P) c_P            the potential of the fitted density
//! ```
//!
//! Both sums over three-centre integrals are taken while the integrals are
//! evaluated, so nothing of size `naux · n²` is ever held. What a
//! [`SplitRij`] holds is the factored metric, `O(naux²)`, and a build adds
//! `O(n²)`.
//!
//! # The split
//!
//! The integrals are never formed even block by block. The kernel
//! (`backend::native::mcmurchie_davidson::three_centre::split`) carries the
//! density of each primitive pair into that pair's Hermite Gaussians, and the
//! fitting coefficients into each auxiliary primitive's, *before* the Hermite
//! Coulomb table is touched; a primitive triple then costs its table and one
//! product of two short vectors. This is the split form of Neese (2003) on the
//! tables the stored fit already uses.
//!
//! # The same Hamiltonian as the stored tensor
//!
//! [`crate::df::fit`] inverts the metric through its eigendecomposition and
//! discards directions at or below [`crate::df::METRIC_THRESHOLD`]. A Cholesky
//! factor discards nothing, so the two agree only where nothing was
//! discarded. [`SplitRij::new`] therefore looks first: it takes the same
//! decomposition, and
//!
//! * when every direction is kept, it factors the metric by Cholesky and
//!   holds the factor ([`MetricSolve::Cholesky`]);
//! * when some are discarded, or the factorisation meets a non-positive
//!   pivot, it holds the inverse root the fit would absorb and applies
//!   `J⁺ = X Xᵀ` ([`MetricSolve::Projected`]).
//!
//! Either way the matrix is the stored route's `Σ_P B^P_μν Σ_λσ B^P_λσ D_λσ`
//! on the same integrals (same primitive cutoff, same Schwarz threshold
//! [`crate::df::PAIR_NEGLECT`]), differing in the order of the sums. The
//! decomposition costs what the stored fit's costs, once per handle.
//!
//! # What it costs
//!
//! Time. The stored build is two passes over memory; this one evaluates the
//! Hermite tables of every primitive triple twice per build. It is the route
//! for a Coulomb build whose tensor does not fit, not a faster one where it
//! does (the measured figures are on the method card).
//!
//! # Determinism
//!
//! A task is one pair of shell families. Tasks are evaluated in chunks, each
//! task into storage of its own; `γ` is the tasks' shares added in task
//! order, and each element of `J` has one task that writes it. The solve is
//! serial. The result is a function of the inputs, not of the thread count
//! or the chunk length.

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::backend::native::mcmurchie_davidson::three_centre::split::{Scratch, SplitPlan};
use crate::df::{self, PAIR_NEGLECT, pair_count};

/// Doubles of per-task results held at a time: a memory knob only. Each
/// task's result is its own and they are combined in task order, so the chunk
/// boundaries cannot reach a number.
const CHUNK_DOUBLES: usize = 1 << 20;

/// How a [`SplitRij`] solves the metric equation `J c = γ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricSolve {
    /// By the stored Cholesky factor: every direction of the metric is above
    /// the fit's threshold.
    Cholesky,
    /// By the fit's own truncated inverse, `c = X Xᵀ γ`: some directions are
    /// at or below the threshold and are left out, as the stored fit leaves
    /// them out.
    Projected,
}

enum Solver {
    /// The lower triangle of `L`, `J = L Lᵀ`, row by row: row `i` starts at
    /// `i(i+1)/2`.
    Cholesky(Vec<f64>),
    /// `X = U d^{-1/2}`, `naux × kept`.
    Projected(Matrix<f64>),
}

/// A basis and an auxiliary basis prepared for direct fitted Coulomb builds.
pub struct SplitRij {
    plan: SplitPlan,
    solver: Solver,
    nbf: usize,
    naux: usize,
    naux_offered: usize,
}

impl std::fmt::Debug for SplitRij {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitRij")
            .field("nbf", &self.nbf)
            .field("naux", &self.naux)
            .field("naux_offered", &self.naux_offered)
            .field("metric_solve", &self.metric_solve())
            .finish_non_exhaustive()
    }
}

/// Bytes [`SplitRij::new`] holds at its peak for `naux` auxiliary functions:
/// the metric, the eigensolver's copies of it and the inverse root (as
/// [`crate::df::fit_peak_bytes`] counts them), and the triangular factor.
/// The orbital basis does not enter.
#[must_use]
pub fn build_peak_bytes(naux: usize) -> u64 {
    let factor = pair_count(naux) as u64;
    let naux = naux as u64;
    naux.saturating_mul(naux)
        .saturating_mul(4)
        .saturating_add(factor)
        .saturating_mul(size_of::<f64>() as u64)
}

/// Bytes a [`SplitRij`] keeps for the length of an SCF when every one of
/// `naux` directions is retained: the triangular Cholesky factor. Against
/// [`crate::df::packed_bytes`], the `naux · n(n+1)/2` doubles of the stored
/// tensor.
#[must_use]
pub fn held_bytes(naux: usize) -> u64 {
    (pair_count(naux) as u64).saturating_mul(size_of::<f64>() as u64)
}

/// Bytes one [`SplitRij::coulomb`] build adds for `nbf` functions over `naux`
/// auxiliary ones: the density in row order, the matrix, and one chunk of
/// per-task results in each pass.
#[must_use]
pub fn coulomb_scratch_bytes(nbf: usize, naux: usize) -> u64 {
    (coulomb_scratch_doubles(nbf, naux) as u64).saturating_mul(size_of::<f64>() as u64)
}

fn coulomb_scratch_doubles(nbf: usize, naux: usize) -> usize {
    nbf.saturating_mul(nbf)
        .saturating_mul(2)
        .saturating_add(CHUNK_DOUBLES.max(naux).saturating_mul(3))
        .saturating_add(naux.saturating_mul(2))
}

impl SplitRij {
    /// Prepare `basis` over `auxiliary`: the metric, its decomposition, the
    /// factor, the Schwarz bounds and the auxiliary expansions.
    ///
    /// # Errors
    /// As [`crate::df::fit`]: [`QError::Numeric`] if either basis has no
    /// functions or the metric has no usable direction,
    /// [`QError::Unsupported`] for a shell above the native kernel's
    /// angular-momentum ceiling, and memory admission and cancellation
    /// failures.
    pub fn new(ctx: &Ctx, basis: &BasisSet, auxiliary: &BasisSet) -> Result<Self> {
        Self::with_neglect(ctx, basis, auxiliary, PAIR_NEGLECT)
    }

    /// [`Self::new`] at another Schwarz threshold, for the tests that need
    /// blocks neglected on a small molecule.
    fn with_neglect(
        ctx: &Ctx,
        basis: &BasisSet,
        auxiliary: &BasisSet,
        neglect: f64,
    ) -> Result<Self> {
        let ctx = ctx.child("ints/rij/split");
        let nbf = basis.n_functions();
        let naux = auxiliary.n_functions();
        if nbf == 0 {
            return Err(QError::Numeric {
                operation: "rij::split::SplitRij::new".into(),
                message: "the orbital basis has no functions".into(),
            });
        }
        if naux == 0 {
            return Err(QError::Numeric {
                operation: "rij::split::SplitRij::new".into(),
                message: "the auxiliary basis has no functions".into(),
            });
        }
        df::check_ceiling(basis, "orbital")?;
        df::check_ceiling(auxiliary, "auxiliary")?;
        df::check_budget(&ctx, 4 * naux * naux + pair_count(naux))?;
        let metric = df::metric_matrix(&ctx, auxiliary, &auxiliary.shell_offsets())?;
        ctx.check_cancelled()?;
        let plan = SplitPlan::new(&ctx, basis, auxiliary, &df::diagonal(&metric), neglect)?;
        // The decomposition the stored fit takes, to know what it keeps.
        let root = df::inverse_root(&ctx, &metric)?;
        ctx.check_cancelled()?;
        let kept = root.cols();
        let solver = match (kept == naux).then(|| cholesky(&metric)).flatten() {
            Some(factor) => Solver::Cholesky(factor),
            None => Solver::Projected(root),
        };
        Ok(Self {
            plan,
            solver,
            nbf,
            naux: kept,
            naux_offered: naux,
        })
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// Auxiliary directions the fit retains: [`crate::df::Fitted::naux`] of
    /// the same two bases.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Auxiliary functions the basis offered.
    #[must_use]
    pub fn naux_offered(&self) -> usize {
        self.naux_offered
    }

    /// How the metric equation is solved.
    #[must_use]
    pub fn metric_solve(&self) -> MetricSolve {
        match self.solver {
            Solver::Cholesky(_) => MetricSolve::Cholesky,
            Solver::Projected(_) => MetricSolve::Projected,
        }
    }

    /// Bytes this handle holds: the factor (or the inverse root), the Schwarz
    /// bounds and the auxiliary expansions.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let solver = match &self.solver {
            Solver::Cholesky(factor) => factor.len(),
            Solver::Projected(root) => root.as_slice().len(),
        };
        (solver * size_of::<f64>() + self.plan.bytes()) as u64
    }

    /// `γ_P = Σ_μν (P|μν) D_μν`, one value per auxiliary function offered.
    ///
    /// # Errors
    /// [`QError::Numeric`] when the density is not `nbf × nbf`; cancellation.
    pub fn fitting_vector(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Vec<f64>> {
        self.fitting_vector_chunked(ctx, density, CHUNK_DOUBLES)
    }

    fn fitting_vector_chunked(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        chunk_doubles: usize,
    ) -> Result<Vec<f64>> {
        self.require_density(density, "rij::split::SplitRij::fitting_vector")?;
        ctx.check_cancelled()?;
        let naux = self.naux_offered;
        let mut gamma = vec![0.0; naux];
        for tasks in self.chunks(chunk_doubles, naux) {
            let shares: Vec<Vec<f64>> = tasks
                .into_par_iter()
                .map_init(Scratch::new, |scratch, task| {
                    ctx.check_cancelled()?;
                    let mut share = vec![0.0; naux];
                    self.plan
                        .fitting_vector(task, density.as_slice(), &mut share, scratch);
                    Ok(share)
                })
                .collect::<Result<_>>()?;
            // In task order, on one thread.
            for share in &shares {
                for (acc, value) in gamma.iter_mut().zip(share) {
                    *acc += value;
                }
            }
        }
        Ok(gamma)
    }

    /// The fitting coefficients `c` of `J c = γ`, one per auxiliary function
    /// offered (the discarded directions carry none of it).
    ///
    /// # Errors
    /// [`QError::Numeric`] when `gamma` is not one value per auxiliary
    /// function.
    pub fn solve(&self, gamma: &[f64]) -> Result<Vec<f64>> {
        self.require_vector(gamma, "rij::split::SplitRij::solve")?;
        let n = self.naux_offered;
        Ok(match &self.solver {
            Solver::Cholesky(l) => {
                let mut x = gamma.to_vec();
                // L y = γ, rows ascending.
                for i in 0..n {
                    let row = &l[pair_count(i)..=pair_count(i) + i];
                    let mut acc = x[i];
                    for (a, b) in row[..i].iter().zip(&x[..i]) {
                        acc -= a * b;
                    }
                    x[i] = acc / row[i];
                }
                // Lᵀ c = y, rows descending: each solved value leaves the
                // equations above it through its own row of L.
                for i in (0..n).rev() {
                    let row = &l[pair_count(i)..=pair_count(i) + i];
                    let value = x[i] / row[i];
                    x[i] = value;
                    for (acc, a) in x[..i].iter_mut().zip(&row[..i]) {
                        *acc -= a * value;
                    }
                }
                x
            }
            Solver::Projected(root) => {
                let mut c = vec![0.0; n];
                for q in 0..root.cols() {
                    let column = root.column(q);
                    let mut t = 0.0;
                    for (a, g) in column.iter().zip(gamma) {
                        t += a * g;
                    }
                    for (acc, a) in c.iter_mut().zip(column) {
                        *acc += a * t;
                    }
                }
                c
            }
        })
    }

    /// `J_μν = Σ_P (μν|P) c_P` for fitting coefficients `c`, symmetric to the
    /// bit: each `μ ≥ ν` element is computed once and written twice.
    ///
    /// # Errors
    /// [`QError::Numeric`] when `coefficients` is not one value per auxiliary
    /// function; cancellation.
    pub fn coulomb_of_coefficients(&self, ctx: &Ctx, coefficients: &[f64]) -> Result<Matrix<f64>> {
        self.coulomb_of_coefficients_chunked(ctx, coefficients, CHUNK_DOUBLES)
    }

    fn coulomb_of_coefficients_chunked(
        &self,
        ctx: &Ctx,
        coefficients: &[f64],
        chunk_doubles: usize,
    ) -> Result<Matrix<f64>> {
        self.require_vector(
            coefficients,
            "rij::split::SplitRij::coulomb_of_coefficients",
        )?;
        ctx.check_cancelled()?;
        let hermite = self.plan.hermite_coefficients(coefficients);
        let mut j = Matrix::zeros(self.nbf, self.nbf);
        for tasks in self.chunks(chunk_doubles, self.naux_offered) {
            let blocks: Vec<Vec<(usize, usize, f64)>> = tasks
                .into_par_iter()
                .map_init(Scratch::new, |scratch, task| {
                    ctx.check_cancelled()?;
                    Ok(self.plan.coulomb(task, &hermite, scratch))
                })
                .collect::<Result<_>>()?;
            for &(mu, nu, value) in blocks.iter().flatten() {
                j.set(mu, nu, value);
                j.set(nu, mu, value);
            }
        }
        Ok(j)
    }

    /// The fitted Coulomb matrix of `density`: [`super::coulomb`] of the
    /// tensor [`crate::df::fit`] returns for the same two bases, to rounding,
    /// without that tensor.
    ///
    /// The density is read as given; of a non-symmetric one only the
    /// symmetric part contributes, as in [`super::coulomb`].
    ///
    /// # Errors
    /// [`QError::Numeric`] when the density is not `nbf × nbf`; memory
    /// admission for the build's scratch; cancellation.
    pub fn coulomb(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.require_density(density, "rij::split::SplitRij::coulomb")?;
        df::check_budget(ctx, coulomb_scratch_doubles(self.nbf, self.naux_offered))?;
        let gamma = self.fitting_vector(ctx, density)?;
        let coefficients = self.solve(&gamma)?;
        self.coulomb_of_coefficients(ctx, &coefficients)
    }

    /// The task indices in runs whose per-task results stay within
    /// `chunk_doubles`, at `per_task` doubles a task (at least one task).
    fn chunks(&self, chunk_doubles: usize, per_task: usize) -> Vec<Vec<usize>> {
        let length = (chunk_doubles / per_task.max(1)).max(1);
        (0..self.plan.tasks())
            .collect::<Vec<_>>()
            .chunks(length)
            .map(<[usize]>::to_vec)
            .collect()
    }

    fn require_density(&self, density: &Matrix<f64>, operation: &str) -> Result<()> {
        if density.rows() != self.nbf || density.cols() != self.nbf {
            return Err(QError::Numeric {
                operation: operation.to_string(),
                message: format!(
                    "the density is {}×{} but the basis has {} functions",
                    density.rows(),
                    density.cols(),
                    self.nbf
                ),
            });
        }
        Ok(())
    }

    fn require_vector(&self, vector: &[f64], operation: &str) -> Result<()> {
        if vector.len() != self.naux_offered {
            return Err(QError::Numeric {
                operation: operation.to_string(),
                message: format!(
                    "{} values for {} auxiliary functions",
                    vector.len(),
                    self.naux_offered
                ),
            });
        }
        Ok(())
    }
}

/// The lower Cholesky factor of a symmetric matrix, row by row in triangular
/// storage, or `None` at the first pivot that is not positive. Serial: every
/// element is one chain of subtractions in ascending column order.
fn cholesky(metric: &Matrix<f64>) -> Option<Vec<f64>> {
    let n = metric.rows();
    let mut l = vec![0.0; pair_count(n)];
    for i in 0..n {
        let (above, row) = l.split_at_mut(pair_count(i));
        for j in 0..i {
            let other = &above[pair_count(j)..=pair_count(j) + j];
            let mut acc = metric.get(i, j);
            for (a, b) in row[..j].iter().zip(&other[..j]) {
                acc -= a * b;
            }
            row[j] = acc / other[j];
        }
        let mut acc = metric.get(i, i);
        for a in &row[..i] {
            acc -= a * a;
        }
        if acc.is_nan() || acc <= 0.0 {
            return None;
        }
        row[i] = acc.sqrt();
    }
    Some(l)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::native::mcmurchie_davidson::three_centre::{Plan, Scratch as PlanScratch};
    use crate::rij;
    use qemicore_mol::{Atom, Molecule, Point};

    fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
        Molecule::new(
            atoms
                .iter()
                .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    fn water() -> Molecule {
        molecule(&[
            ("O", [0.03, -0.11, 0.2217]),
            ("H", [0.1, 1.4309, -0.8867]),
            ("H", [-0.2, -1.38, -0.95]),
        ])
    }

    /// A fixed pseudo-random matrix; symmetric on request.
    fn density(n: usize, symmetric: bool) -> Matrix<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                d.set(i, j, next());
            }
        }
        if symmetric {
            let t = d.transpose();
            for i in 0..n {
                for j in 0..n {
                    d.set(i, j, 0.5 * (d.get(i, j) + t.get(i, j)));
                }
            }
        }
        d
    }

    fn worst(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        let n = a.rows();
        let mut acc = 0.0;
        for i in 0..n {
            for j in 0..n {
                acc += a.get(i, j) * b.get(j, i);
            }
        }
        acc
    }

    fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) -> bool {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Stored and direct `J` of one density, and the Coulomb energies
    /// `½ tr(D J)` of both.
    fn compare(
        basis: &BasisSet,
        auxiliary: &BasisSet,
        d: &Matrix<f64>,
    ) -> (SplitRij, f64, f64, f64, f64) {
        let ctx = Ctx::new();
        let fitted = df::fit(&ctx, basis, auxiliary).expect("fit");
        let stored = rij::coulomb(&ctx, d, &fitted).expect("stored J");
        let split = SplitRij::new(&ctx, basis, auxiliary).expect("handle");
        assert_eq!(
            (split.naux(), split.naux_offered()),
            (fitted.naux, fitted.naux_offered)
        );
        let direct = split.coulomb(&ctx, d).expect("direct J");
        let scale = stored.max_abs();
        let (e_stored, e_direct) = (
            0.5 * trace_product(d, &stored),
            0.5 * trace_product(d, &direct),
        );
        (split, worst(&stored, &direct), scale, e_stored, e_direct)
    }

    /// **The direct matrix is the stored-tensor matrix**, on water in cc-pVDZ
    /// over def2-universal-JKFIT (generally contracted `s`/`p`, spherical
    /// `d`; auxiliary shells up to `g`), by the Cholesky factor, for a
    /// symmetric and for a general density, and symmetric to the bit.
    #[test]
    fn the_direct_coulomb_matrix_is_the_stored_one() {
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-jkfit", &mol).expect("auxiliary");
        let n = basis.n_functions();
        for symmetric in [true, false] {
            let d = density(n, symmetric);
            let (split, worst, scale, e_stored, e_direct) = compare(&basis, &auxiliary, &d);
            assert_eq!(split.metric_solve(), MetricSolve::Cholesky);
            assert!(scale > 0.1, "trivial fixture");
            assert!(
                worst < 1e-11 * scale,
                "J differs by {worst:.3e} on a scale of {scale:.3e}"
            );
            assert!(
                (e_stored - e_direct).abs() < 1e-11 * e_stored.abs(),
                "Coulomb energy {e_stored} against {e_direct}"
            );
            let j = split.coulomb(&Ctx::new(), &d).expect("J");
            assert!(same_bits(&j, &j.transpose()), "J is not symmetric");
        }
    }

    /// ...on Cartesian shells, where the auxiliary expansion keeps its lower
    /// Hermite degrees, and on `f` orbital shells.
    #[test]
    fn the_direct_coulomb_matrix_is_the_stored_one_on_cartesian_and_f_shells() {
        let mol = water();
        let mut basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let mut auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        for shell in basis.shells.iter_mut().chain(auxiliary.shells.iter_mut()) {
            shell.pure = false;
        }
        let d = density(basis.n_functions(), true);
        let (_, worst, scale, ..) = compare(&basis, &auxiliary, &d);
        assert!(
            worst < 1e-11 * scale,
            "Cartesian: {worst:.3e} on {scale:.3e}"
        );

        let mol = molecule(&[("Li", [0.0, 0.1, -0.2]), ("H", [0.3, 0.0, 2.9])]);
        let basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-jkfit", &mol).expect("auxiliary");
        assert!(basis.shells.iter().any(|s| s.l == 3));
        let d = density(basis.n_functions(), true);
        let (_, worst, scale, ..) = compare(&basis, &auxiliary, &d);
        assert!(
            worst < 1e-11 * scale,
            "f shells: {worst:.3e} on {scale:.3e}"
        );
    }

    /// **A metric with a null direction is solved as the fit solves it.** An
    /// auxiliary shell listed twice makes the metric exactly singular; the
    /// stored fit discards the direction, and the handle follows it instead
    /// of factoring a singular matrix.
    #[test]
    fn a_dependent_auxiliary_set_takes_the_projected_solve() {
        let mol = water();
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let mut auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let twin = auxiliary.shells[1].clone();
        auxiliary.shells.push(twin);
        let d = density(basis.n_functions(), true);
        let (split, worst, scale, e_stored, e_direct) = compare(&basis, &auxiliary, &d);
        assert_eq!(split.metric_solve(), MetricSolve::Projected);
        assert!(split.naux() < split.naux_offered());
        assert!(worst < 1e-11 * scale, "{worst:.3e} on {scale:.3e}");
        assert!((e_stored - e_direct).abs() < 1e-11 * e_stored.abs());
    }

    /// **Neither the thread count nor the chunk length reaches a bit.**
    #[test]
    fn the_build_does_not_depend_on_threads_or_chunks() {
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let d = density(basis.n_functions(), false);
        let build = || {
            let ctx = Ctx::new();
            let split = SplitRij::new(&ctx, &basis, &auxiliary).expect("handle");
            let gamma = split.fitting_vector(&ctx, &d).expect("gamma");
            let j = split.coulomb(&ctx, &d).expect("J");
            (split, gamma, j)
        };
        let (split, gamma, j) = build();
        for threads in [1, 2] {
            let (_, g, other) = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(build);
            assert!(
                gamma
                    .iter()
                    .zip(&g)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads changed the fitting vector"
            );
            assert!(same_bits(&j, &other), "{threads} threads changed J");
        }
        // One task a chunk, and seven.
        let ctx = Ctx::new();
        let naux = split.naux_offered();
        assert!(split.chunks(naux, naux).len() > 10);
        for chunk in [naux, 7 * naux] {
            let g = split
                .fitting_vector_chunked(&ctx, &d, chunk)
                .expect("gamma");
            assert!(
                gamma
                    .iter()
                    .zip(&g)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let c = split.solve(&g).expect("solve");
            let other = split
                .coulomb_of_coefficients_chunked(&ctx, &c, chunk)
                .expect("J");
            assert!(same_bits(&j, &other), "the chunk length changed J");
        }
    }

    /// **Screened, it contracts the integrals the stored route would
    /// store.** On a stretched molecule at a threshold that neglects blocks
    /// (some family pairs whole, some member by member), the direct matrix is
    /// the one contracted from `Plan`'s integrals at the same threshold, and
    /// it differs from the unscreened one, so the screened branches ran.
    #[test]
    fn the_screened_build_contracts_the_screened_integrals() {
        let mol = molecule(&[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.43, 1.11]),
            ("H", [0.0, -1.43, 1.11]),
            ("He", [0.0, 0.3, 14.0]),
        ]);
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let (n, naux) = (basis.n_functions(), auxiliary.n_functions());
        let d = density(n, true);
        let threshold = 1e-6;

        let metric = df::metric_matrix(&ctx, &auxiliary, &auxiliary.shell_offsets()).expect("m");
        let root = df::inverse_root(&ctx, &metric).expect("root");
        assert_eq!(
            root.cols(),
            naux,
            "the fixture's metric is well conditioned"
        );
        let plan =
            Plan::new(&ctx, &basis, &auxiliary, &df::diagonal(&metric), threshold).expect("plan");
        let mut scratch = PlanScratch::new();
        let mut rows: Vec<(usize, usize)> = Vec::new();
        let mut three: Vec<f64> = Vec::new();
        let mut neglected = 0;
        for task in 0..plan.tasks() {
            let task_rows = plan.rows(task);
            let mut values = vec![0.0; task_rows.len() * naux];
            neglected += plan.evaluate(task, &mut values, &mut scratch).blocks;
            rows.extend(task_rows);
            three.extend(values);
        }
        assert!(neglected > 0, "nothing was neglected");
        let mut gamma = vec![0.0; naux];
        for (&(mu, nu), row) in rows.iter().zip(three.chunks_exact(naux)) {
            let weight = if mu == nu {
                d.get(mu, mu)
            } else {
                d.get(mu, nu) + d.get(nu, mu)
            };
            for (acc, value) in gamma.iter_mut().zip(row) {
                *acc += weight * value;
            }
        }
        let mut c = vec![0.0; naux];
        for q in 0..naux {
            let column = root.column(q);
            let t: f64 = column.iter().zip(&gamma).map(|(a, g)| a * g).sum();
            for (acc, a) in c.iter_mut().zip(column) {
                *acc += a * t;
            }
        }
        let mut reference = Matrix::zeros(n, n);
        for (&(mu, nu), row) in rows.iter().zip(three.chunks_exact(naux)) {
            let value: f64 = row.iter().zip(&c).map(|(a, b)| a * b).sum();
            reference.set(mu, nu, value);
            reference.set(nu, mu, value);
        }

        let screened = SplitRij::with_neglect(&ctx, &basis, &auxiliary, threshold).expect("s");
        let j = screened.coulomb(&ctx, &d).expect("J");
        let scale = reference.max_abs();
        let off = worst(&j, &reference);
        assert!(off < 1e-11 * scale, "{off:.3e} on {scale:.3e}");
        let unscreened = SplitRij::with_neglect(&ctx, &basis, &auxiliary, 0.0).expect("u");
        let full = unscreened.coulomb(&ctx, &d).expect("J");
        let moved = worst(&j, &full);
        assert!(moved > 1e-9, "the screening changed nothing ({moved:.3e})");
        assert!(moved < 1e-3, "the screening changed too much ({moved:.3e})");
    }

    /// The Cholesky factor reproduces its matrix and the solve inverts it.
    #[test]
    fn the_factor_solves_the_metric_equation() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-jkfit", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let split = SplitRij::new(&ctx, &basis, &auxiliary).expect("handle");
        assert_eq!(split.metric_solve(), MetricSolve::Cholesky);
        let metric = df::metric_matrix(&ctx, &auxiliary, &auxiliary.shell_offsets()).expect("m");
        let naux = auxiliary.n_functions();
        let c: Vec<f64> = (0..naux)
            .map(|i| ((i * 37 % 11) as f64 - 5.0) / 7.0)
            .collect();
        let gamma: Vec<f64> = (0..naux)
            .map(|i| (0..naux).map(|j| metric.get(i, j) * c[j]).sum())
            .collect();
        let solved = split.solve(&gamma).expect("solve");
        // The residual, which is what the fitted energy sees.
        let residual = (0..naux)
            .map(|i| {
                let back: f64 = (0..naux).map(|j| metric.get(i, j) * solved[j]).sum();
                (back - gamma[i]).abs()
            })
            .fold(0.0_f64, f64::max);
        let scale = gamma.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(residual < 1e-12 * scale, "{residual:.3e} on {scale:.3e}");
        // A matrix that is not positive definite has no factor.
        let mut indefinite = Matrix::zeros(2, 2);
        indefinite.set(0, 0, 1.0);
        indefinite.set(0, 1, 2.0);
        indefinite.set(1, 0, 2.0);
        indefinite.set(1, 1, 1.0);
        assert!(cholesky(&indefinite).is_none());
    }

    /// What is held is the factor, not a tensor: for the benchmark's 200
    /// functions over 974 auxiliary ones, 3.8 MB against 157 MB packed.
    #[test]
    fn the_quoted_bytes_are_the_factor_and_bounded_scratch() {
        assert_eq!(held_bytes(974), 974 * 975 / 2 * 8);
        assert_eq!(held_bytes(974), 3_798_600);
        assert_eq!(df::packed_bytes(200, 974), 156_619_200);
        assert_eq!(build_peak_bytes(974), (4 * 974 * 974 + 974 * 975 / 2) * 8);
        assert_eq!(
            coulomb_scratch_bytes(200, 974),
            ((2 * 200 * 200 + 3 * (1 << 20) + 2 * 974) * 8) as u64
        );
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let split = SplitRij::new(&Ctx::new(), &basis, &auxiliary).expect("handle");
        let naux = auxiliary.n_functions();
        let held = match split.metric_solve() {
            MetricSolve::Cholesky => held_bytes(naux),
            MetricSolve::Projected => (naux * split.naux() * 8) as u64,
        };
        assert!(split.bytes() >= held);
        assert!(split.bytes() < held + 200_000, "{} bytes", split.bytes());
    }

    fn empty() -> BasisSet {
        BasisSet {
            shells: Vec::new(),
            name: "empty".to_string(),
        }
    }

    /// The refusals: empty bases, a shell above the ceiling, a density or a
    /// vector of the wrong size, a cancelled context.
    #[test]
    fn malformed_input_is_refused() {
        use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;

        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let err = SplitRij::new(&ctx, &empty(), &auxiliary).expect_err("no orbitals");
        assert_eq!(err.code(), "NUMERIC");
        let err = SplitRij::new(&ctx, &basis, &empty()).expect_err("no auxiliary");
        assert_eq!(err.code(), "NUMERIC");
        let mut high = auxiliary.clone();
        high.shells[0].l = MAX_ANGULAR_MOMENTUM + 1;
        let err = SplitRij::new(&ctx, &basis, &high).expect_err("ceiling");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("auxiliary basis"), "{err}");

        let split = SplitRij::new(&ctx, &basis, &auxiliary).expect("handle");
        let n = basis.n_functions();
        let wrong = Matrix::zeros(n + 1, n + 1);
        assert_eq!(
            split.coulomb(&ctx, &wrong).expect_err("d").code(),
            "NUMERIC"
        );
        assert_eq!(
            split.fitting_vector(&ctx, &wrong).expect_err("d").code(),
            "NUMERIC"
        );
        assert_eq!(split.solve(&[0.0]).expect_err("v").code(), "NUMERIC");
        assert_eq!(
            split
                .coulomb_of_coefficients(&ctx, &[0.0])
                .expect_err("v")
                .code(),
            "NUMERIC"
        );
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        let d = density(n, true);
        assert_eq!(
            split.coulomb(&cancelled, &d).expect_err("c").code(),
            "CANCELLED"
        );
    }
}
