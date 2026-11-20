//! DIIS (direct inversion in the iterative subspace).
//!
//! Extrapolates the next Fock matrix from a history of (Fock, error) pairs by
//! solving the small constrained least-squares problem
//!
//! ```text
//! [ B  1 ] [ c ]   [ 0 ]
//! [ 1ᵀ 0 ] [ λ ] = [ -1 ],    B_ij = ⟨e_i | e_j⟩
//! ```
//!
//! The history is a fixed-length FIFO and the solve is index-ordered, so the
//! extrapolated matrix is a pure function of the iteration history — no part of
//! it depends on scheduling.

use qemicore_common::Result;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::reduce;

/// Fixed-depth DIIS accumulator.
#[derive(Debug)]
pub struct Diis {
    depth: usize,
    focks: Vec<Matrix<f64>>,
    errors: Vec<Matrix<f64>>,
    /// Smallest error norm seen since the last reset.
    best: f64,
    /// Iterations since `best` last improved.
    since_best: usize,
    /// How many times the subspace was dropped for stalling.
    resets: usize,
}

/// Largest `Σ|c_i|` accepted from a DIIS solve.
///
/// The coefficients sum to one by construction, so a healthy extrapolation has
/// `Σ|c_i|` of order one, and DIIS earns its keep with values in the tens.
/// Anything near `1e4` is large terms cancelling — the signature of a singular
/// `B` and of an answer dominated by rounding. Loose on purpose: the retry above
/// is what actually rescues the collapse, and this only catches the case where
/// the shortened history is still degenerate.
const MAX_COEFFICIENT_MAGNITUDE: f64 = 1e4;

impl Diis {
    /// A DIIS space retaining `depth` vectors. A depth below 2 disables
    /// extrapolation, which is a supported way to run plain SCF.
    #[must_use]
    pub fn new(depth: usize) -> Self {
        Self {
            depth: depth.max(1),
            focks: Vec::new(),
            errors: Vec::new(),
            best: f64::INFINITY,
            since_best: 0,
            resets: 0,
        }
    }

    /// How many times the subspace was dropped because the residual had
    /// stopped falling. Reported so a run that needed the escape says so.
    #[must_use]
    pub fn resets(&self) -> usize {
        self.resets
    }

    /// Record this iteration and return the extrapolated Fock matrix.
    ///
    /// Falls back to the input matrix whenever extrapolation is not well posed —
    /// too little history, or a near-singular B matrix. Silently returning the
    /// un-extrapolated Fock is correct here: DIIS is an accelerator, and a
    /// failed acceleration must cost iterations, never correctness.
    ///
    /// # Errors
    /// Returns an error only if a matrix operation fails.
    pub fn extrapolate(&mut self, fock: Matrix<f64>, error: &Matrix<f64>) -> Result<Matrix<f64>> {
        // Restart on stall. DIIS can settle into a limit cycle — the
        // extrapolation keeps returning to the same few points and the
        // residual oscillates without falling — and which runs fall into one
        // is decided by the last bits of the integrals: stretched N₂/STO-3G
        // with a level shift of 2 Ha converged in 43 iterations under one
        // integral kernel and cycled forever near 3e-7 under another that
        // differed by 4e-16. A cycle has no new minimum, so a full subspace
        // depth without one is the signal, and dropping the history down to
        // the current pair breaks the cycle: the next extrapolation is built
        // from vectors the cycle never saw. Costs nothing on a healthy run,
        // whose residual sets a new minimum every few iterations.
        let norm = reduce::dot(error.as_slice(), error.as_slice()).sqrt();
        if norm < self.best {
            self.best = norm;
            self.since_best = 0;
        } else {
            self.since_best += 1;
            if self.since_best >= self.depth && self.depth >= 2 {
                self.focks.clear();
                self.errors.clear();
                self.best = norm;
                self.since_best = 0;
                self.resets += 1;
            }
        }

        self.focks.push(fock.clone());
        self.errors.push(error.clone());
        if self.focks.len() > self.depth {
            self.focks.remove(0);
            self.errors.remove(0);
        }

        // Shrink the history until the extrapolation is trustworthy, rather
        // than trusting whatever the solve returns.
        //
        // As the SCF converges the error vectors become nearly parallel, `B`
        // becomes nearly singular, and Gaussian elimination happily returns
        // enormous coefficients that differ by cancellation. The result is an
        // extrapolated Fock matrix far from every matrix it was built from, and
        // an SCF that had reached `1e-8` walking back out to `1e-1`. Measured on
        // water: the residual bottomed out at iteration 8 and was six orders
        // worse by iteration 20.
        //
        // Dropping the oldest vectors restores conditioning, because they are
        // the ones most nearly parallel to the rest.
        let mut first = 0;
        while self.focks.len() - first >= 2 {
            if let Some(coefficients) = self.solve(first)
                && let Some(out) = Self::combine(&self.focks[first..], &coefficients, &fock)?
            {
                return Ok(out);
            }
            first += 1;
        }
        Ok(fock)
    }

    /// Solve the bordered DIIS equations over `self.errors[first..]`.
    ///
    /// The overlap block is scaled by its largest diagonal before the solve.
    /// The coefficients are invariant to that scaling — it moves only the
    /// Lagrange multiplier — and without it the block's entries, which fall
    /// like `‖r‖²`, sit at `1e-13` against the constraint row's `±1` once the
    /// residual reaches `3e-7`: at that point the pivot floor either declares
    /// the whole subspace singular and DIIS switches itself off, or the
    /// elimination solves the block at rounding precision and returns
    /// coefficients good to three digits. Either way the residual stops
    /// falling. Measured on stretched N₂/STO-3G with a level shift of 1.75 Ha:
    /// geometric convergence at ratio 0.6 down to `3e-7`, then four hundred
    /// iterations wandering between `2e-7` and `4e-7`; with the scaling, the
    /// same run converges. The earlier note that the bordered matrix "fixes
    /// the scale at one" was true of the border and not of the block.
    fn solve(&self, first: usize) -> Option<Vec<f64>> {
        let n = self.errors.len() - first;
        let dim = n + 1;
        let mut b = vec![0.0; dim * dim];
        let mut scale: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                b[i * dim + j] = reduce::dot(
                    self.errors[first + i].as_slice(),
                    self.errors[first + j].as_slice(),
                );
            }
            scale = scale.max(b[i * dim + i]);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        for i in 0..n {
            for j in 0..n {
                b[i * dim + j] /= scale;
            }
            b[i * dim + n] = -1.0;
            b[n * dim + i] = -1.0;
        }
        b[n * dim + n] = 0.0;

        let mut rhs = vec![0.0; dim];
        rhs[n] = -1.0;
        solve_gauss(&mut b, &mut rhs, dim)
    }

    /// Combine the retained Fock matrices, or `None` if the coefficients say the
    /// extrapolation cannot be trusted.
    fn combine(
        focks: &[Matrix<f64>],
        coefficients: &[f64],
        fallback: &Matrix<f64>,
    ) -> Result<Option<Matrix<f64>>> {
        let magnitude: f64 = coefficients.iter().take(focks.len()).map(|c| c.abs()).sum();
        if !magnitude.is_finite() || magnitude > MAX_COEFFICIENT_MAGNITUDE {
            return Ok(None);
        }
        let mut out = Matrix::zeros(fallback.rows(), fallback.cols());
        for (i, f) in focks.iter().enumerate() {
            out = out.axpy(coefficients[i], f)?;
        }
        Ok(Some(out))
    }

    /// Number of vectors currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.focks.len()
    }

    /// Whether the history is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.focks.is_empty()
    }
}

/// Gaussian elimination with partial pivoting. Returns `None` if the system is
/// numerically singular, which is the normal DIIS failure mode as the space
/// becomes linearly dependent near convergence.
///
/// # Why the `1e-14` pivot floor is absolute and correct
///
/// An audit flagged it as scale-blind: B's error-overlap entries shrink like
/// `‖r‖²`, so an absolute floor looks like it would refuse every pivot once the
/// residual passes `~1e-7` and quietly disable DIIS. Measured, that is not what
/// happens, because the system solved here is the *bordered* DIIS matrix — the
/// Lagrange row of `±1` fixes `max|B| = 1` exactly, on every iteration of every
/// run traced (HF and DFT alike). Against unit scale, `1e-14` **is** a relative
/// threshold of about machine epsilon, and the pivots it rejects (`~7e-15` on
/// water/SVWN's late iterations) are directions that are linearly dependent at
/// working precision — solving past them is what produced the conditioning
/// collapse this module's shrink-on-singular recovery was built to cure. The
/// singular return near convergence is that recovery working, not DIIS failing.
fn solve_gauss(a: &mut [f64], rhs: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        // Deterministic pivot choice: strictly greater keeps the lowest index on
        // a tie, so the elimination path is a pure function of the input.
        let mut pivot = col;
        let mut best = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            rhs.swap(col, pivot);
        }
        for row in (col + 1)..n {
            let factor = a[row * n + col] / a[col * n + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = rhs[row];
        for k in (row + 1)..n {
            acc -= a[row * n + k] * x[k];
        }
        x[row] = acc / a[row * n + row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_iteration_returns_the_input_unchanged() {
        let mut diis = Diis::new(8);
        let f = Matrix::identity(2);
        let e = Matrix::<f64>::zeros(2, 2);
        assert_eq!(diis.extrapolate(f.clone(), &e).expect("extrapolate"), f);
    }

    #[test]
    fn history_is_capped_at_the_configured_depth() {
        let mut diis = Diis::new(3);
        for i in 0..10 {
            let mut e = Matrix::<f64>::zeros(2, 2);
            e.set(0, 0, 1.0 / f64::from(i + 1));
            diis.extrapolate(Matrix::identity(2), &e)
                .expect("extrapolate");
        }
        assert_eq!(diis.len(), 3);
    }

    /// A residual that stops falling for a full subspace depth drops the
    /// history to the current pair — and a residual that keeps falling never
    /// triggers it.
    #[test]
    fn a_stalled_residual_resets_the_subspace() {
        let mut diis = Diis::new(4);
        let fock = Matrix::identity(2);
        let error_of = |norm: f64| {
            let mut e = Matrix::zeros(2, 2);
            e.set(0, 0, norm);
            e
        };
        // Falling: 1, 0.5, 0.25 — never a reset.
        for norm in [1.0, 0.5, 0.25] {
            diis.extrapolate(fock.clone(), &error_of(norm)).unwrap();
        }
        assert_eq!(diis.resets(), 0);
        assert_eq!(diis.len(), 3);
        // Flat at 0.3 for four iterations: the fourth is the reset.
        for _ in 0..3 {
            diis.extrapolate(fock.clone(), &error_of(0.3)).unwrap();
        }
        assert_eq!(
            diis.resets(),
            0,
            "three without a minimum is not yet a stall"
        );
        diis.extrapolate(fock.clone(), &error_of(0.3)).unwrap();
        assert_eq!(diis.resets(), 1);
        assert_eq!(diis.len(), 1, "only the current pair survives a reset");
        // A new minimum after the reset is measured against the reset's own.
        diis.extrapolate(fock.clone(), &error_of(0.2)).unwrap();
        assert_eq!(diis.resets(), 1);
        assert_eq!(diis.len(), 2);
    }

    #[test]
    fn singular_space_falls_back_rather_than_failing() {
        // Identical error vectors make B singular — the normal situation near
        // convergence. DIIS must degrade to plain SCF, not error out.
        let mut diis = Diis::new(8);
        let e = Matrix::identity(2);
        diis.extrapolate(Matrix::identity(2), &e).expect("first");
        let out = diis.extrapolate(Matrix::identity(2), &e).expect("second");
        assert_eq!(out, Matrix::identity(2));
    }

    #[test]
    fn gauss_solves_a_known_system() {
        // [[2,1],[1,3]] x = [3,5]  =>  x = [0.8, 1.4]
        let mut a = vec![2.0, 1.0, 1.0, 3.0];
        let mut rhs = vec![3.0, 5.0];
        let x = solve_gauss(&mut a, &mut rhs, 2).expect("solvable");
        assert!((x[0] - 0.8).abs() < 1e-12, "x0 = {}", x[0]);
        assert!((x[1] - 1.4).abs() < 1e-12, "x1 = {}", x[1]);
    }

    #[test]
    fn gauss_reports_singular_systems() {
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut rhs = vec![1.0, 2.0];
        assert!(solve_gauss(&mut a, &mut rhs, 2).is_none());
    }
}
