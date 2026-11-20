//! The lowest vibrational modes from Hessian-vector products, by a
//! Jacobi–Davidson iteration preconditioned with an approximate Hessian.
//!
//! # Why not the whole Hessian
//!
//! Characterising a stationary point needs the lowest few eigenpairs — is the
//! lowest positive (minimum), is exactly one negative (first-order saddle) —
//! not all `3N`. A Hessian-vector product `H v` costs one directional CPHF
//! solve, or two gradients by a central difference along `v`; a full
//! finite-difference Hessian costs `6N` gradients. With a decent starting
//! space the lowest modes converge in roughly 5–20 products (Reiher and
//! Neugebauer's mode tracking; Sharada, Bell and Head-Gordon's
//! finite-difference Davidson), independent of molecular size.
//!
//! # Why Jacobi–Davidson and not Davidson
//!
//! Davidson expands the search space with `t = −(K − θ)⁻¹ r`, where `K`
//! approximates the operator and `r = (A − θ)u` is the Ritz residual. When `K`
//! is *good* that expansion is useless: with `K = A` exactly, `t = −u`, which
//! is already in the space, and the iteration stalls. This is a documented
//! trap of mode tracking with accurate guess Hessians, and the reason the
//! AKIRA code switches to Jacobi–Davidson whenever an approximate Hessian is
//! available. Jacobi–Davidson solves the correction equation projected
//! orthogonal to the current Ritz vector,
//!
//! ```text
//! (I − uuᵀ)(K − θ)(I − uuᵀ) t = −r,   t ⊥ u,
//! ```
//!
//! whose exact solution with the preconditioner is
//! `t = −(K−θ)⁻¹ r + ε (K−θ)⁻¹ u`, `ε = uᵀ(K−θ)⁻¹r / uᵀ(K−θ)⁻¹u` (Sleijpen and
//! van der Vorst's one-step approximation, equal to Olsen's correction). With
//! `K = A` it is inverse iteration with the Rayleigh shift: cubically
//! convergent rather than stalled. The solve costs no Hessian-vector product,
//! because `K` is a dense approximate matrix — the optimiser's quasi-Newton
//! Hessian, a model Hessian, or a cheap-level analytic one — diagonalized
//! once.
//!
//! # Frame
//!
//! The operator is `A = c² P M^{-1/2} H M^{-1/2} P`, with `P` the projector off
//! the mass-weighted translations and rotations and `c = E_h/(hc)` in cm⁻¹, so
//! its eigenvalues are signed squared wavenumbers (cm⁻²) and residuals carry
//! the same units. For exact products each converged Ritz value lies within
//! `‖r‖` of an eigenvalue of `A`; [`LowestModes::wavenumber_bounds`] maps that
//! through `ν = sign(λ)√|λ|`. Missing an eigenvalue is still possible if the
//! starting space is orthogonal to its eigenvector, which a preconditioner
//! built from a chemically sensible Hessian makes improbable, not impossible.
//! As ORCA's manual insists for updated Hessians, a verdict that matters
//! should still come from an exact Hessian.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::probe;
use crate::project::RigidModes;

/// Something that returns `H v` for a Cartesian direction `v`.
pub trait HessianProduct {
    /// `H v`, Hartree/Bohr² × Bohr, for a Cartesian direction `v` (bohr).
    ///
    /// # Errors
    /// Whatever the underlying electronic-structure call returns.
    fn product(&mut self, ctx: &Ctx, direction: &[f64]) -> Result<Vec<f64>>;
}

impl<F> HessianProduct for F
where
    F: FnMut(&Ctx, &[f64]) -> Result<Vec<f64>>,
{
    fn product(&mut self, ctx: &Ctx, direction: &[f64]) -> Result<Vec<f64>> {
        self(ctx, direction)
    }
}

/// Products with an explicit matrix: the exact oracle tests use.
#[derive(Debug, Clone, Copy)]
pub struct MatrixProduct<'a>(pub &'a Matrix<f64>);

impl HessianProduct for MatrixProduct<'_> {
    fn product(&mut self, ctx: &Ctx, direction: &[f64]) -> Result<Vec<f64>> {
        ctx.check_cancelled()?;
        Ok(probe::mat_vec(self.0, direction))
    }
}

/// `H v` by finite differences of gradients along `v`.
#[derive(Debug)]
pub struct FiniteDifferenceProduct<'a, F> {
    mol: &'a Molecule,
    step: f64,
    reference: Option<Vec<f64>>,
    oracle: F,
    /// Gradients evaluated so far.
    pub gradients: usize,
}

impl<'a, F> FiniteDifferenceProduct<'a, F>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    /// Central differences, `H v ≈ ‖v‖ (g(x + h v̂) − g(x − h v̂)) / 2h`: two
    /// gradients per product, `O(h²)` error.
    ///
    /// # Errors
    /// Refuses a nonpositive or nonfinite step.
    pub fn central(mol: &'a Molecule, step: f64, oracle: F) -> Result<Self> {
        check_step(step)?;
        Ok(Self {
            mol,
            step,
            reference: None,
            oracle,
            gradients: 0,
        })
    }

    /// Forward differences from a known reference gradient,
    /// `H v ≈ ‖v‖ (g(x + h v̂) − g(x)) / h`: one gradient per product, `O(h)`
    /// error. Halves the cost where the lowest modes need only be located.
    ///
    /// # Errors
    /// Refuses a nonpositive step and a reference of the wrong length.
    pub fn forward(
        mol: &'a Molecule,
        step: f64,
        reference: &[[f64; 3]],
        oracle: F,
    ) -> Result<Self> {
        check_step(step)?;
        if reference.len() != mol.atoms.len() {
            return Err(invalid("the reference gradient has the wrong length"));
        }
        Ok(Self {
            mol,
            step,
            reference: Some(reference.iter().flatten().copied().collect()),
            oracle,
            gradients: 0,
        })
    }
}

impl<F> HessianProduct for FiniteDifferenceProduct<'_, F>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    fn product(&mut self, ctx: &Ctx, direction: &[f64]) -> Result<Vec<f64>> {
        let length = probe::norm(direction);
        if !(length.is_finite() && length > 0.0) {
            return Err(invalid(
                "a Hessian-vector product needs a nonzero finite direction",
            ));
        }
        let unit: Vec<f64> = direction.iter().map(|x| x / length).collect();
        let plus = probe::gradient(
            ctx,
            &probe::displace(self.mol, &unit, self.step)?,
            &self.oracle,
        )?;
        self.gradients += 1;
        let (minus, divisor) = if let Some(reference) = &self.reference {
            (reference.clone(), self.step)
        } else {
            let minus = probe::gradient(
                ctx,
                &probe::displace(self.mol, &unit, -self.step)?,
                &self.oracle,
            )?;
            self.gradients += 1;
            (minus, 2.0 * self.step)
        };
        plus.iter()
            .zip(&minus)
            .map(|(p, m)| {
                probe::finite(
                    length * (p - m) / divisor,
                    "finite-difference Hessian-vector product",
                )
            })
            .collect()
    }
}

fn check_step(step: f64) -> Result<()> {
    if step.is_finite() && step > 0.0 {
        Ok(())
    } else {
        Err(invalid("the product step must be positive and finite"))
    }
}

/// How the search space is expanded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Correction {
    /// Jacobi–Davidson one-step correction (the default).
    #[default]
    JacobiDavidson,
    /// Plain Davidson `t = −(K − θ)⁻¹ r`; kept to demonstrate the stall.
    Davidson,
}

/// Solver settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Number of lowest vibrational modes wanted.
    pub roots: usize,
    /// Residual norm at which a root counts as converged, cm⁻² (the operator
    /// is scaled so eigenvalues are signed squared wavenumbers). 100 cm⁻²
    /// bounds a 100 cm⁻¹ mode to 0.5 cm⁻¹ and a 1000 cm⁻¹ mode to 0.05 cm⁻¹
    /// at first order, and sits above the ~30 cm⁻² noise floor of a
    /// central-difference product with `1e-8` Hartree/Bohr gradients.
    pub residual_tolerance: f64,
    /// Hessian-vector product budget.
    pub max_products: usize,
    /// Largest search space before a thick restart onto the current Ritz
    /// vectors (which costs no products).
    pub max_subspace: usize,
    /// Expansion rule.
    pub correction: Correction,
    /// Smallest `|μ − θ|` (cm⁻²) the preconditioner divides by; regularizes
    /// `(K − θ)⁻¹` when the shift meets an eigenvalue of `K`.
    pub shift_floor: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            roots: 3,
            residual_tolerance: 100.0,
            max_products: 60,
            max_subspace: 24,
            correction: Correction::JacobiDavidson,
            shift_floor: 1.0,
        }
    }
}

/// The lowest modes found.
#[derive(Debug, Clone)]
pub struct LowestModes {
    /// Signed wavenumbers of the Ritz values, cm⁻¹, ascending.
    pub wavenumbers: Vec<f64>,
    /// Mass-weighted eigenvalues, Hartree/(Bohr² mₑ).
    pub eigenvalues: Vec<f64>,
    /// Residual norms, cm⁻².
    pub residuals: Vec<f64>,
    /// Half-width (cm⁻¹) of the wavenumber interval implied by
    /// `|θ − λ| ≤ ‖r‖` for exact products.
    pub wavenumber_bounds: Vec<f64>,
    /// Unit mass-weighted eigenvectors.
    pub mass_weighted: Vec<Vec<f64>>,
    /// Cartesian displacement patterns normalized to one, as
    /// [`crate::vibrations::NormalMode::displacements`].
    pub modes: Vec<Vec<[f64; 3]>>,
    /// Hessian-vector products spent.
    pub products: usize,
    /// Outer iterations.
    pub iterations: usize,
    /// Whether every root met the residual tolerance.
    pub converged: bool,
    /// Whether the iteration stopped because no new direction survived
    /// orthogonalization (the plain-Davidson trap).
    pub stalled: bool,
    /// Roots whose whole interval `θ ± ‖r‖` is negative: resolved imaginary
    /// modes among those found.
    pub imaginary: usize,
}

/// The `settings.roots` lowest vibrational modes of the Hessian behind
/// `product`, preconditioned by the Cartesian approximate Hessian
/// `preconditioner`.
///
/// # Errors
/// Refuses a mis-shaped or asymmetric preconditioner, zero roots or more
/// than the vibrational dimension, nonpositive tolerances, and propagates the
/// product's failures, mass lookup and eigensolver errors.
pub fn run<P: HessianProduct + ?Sized>(
    ctx: &Ctx,
    mol: &Molecule,
    masses_u: Option<&[f64]>,
    preconditioner: &Matrix<f64>,
    settings: Settings,
    product: &mut P,
) -> Result<LowestModes> {
    run_with_guess(ctx, mol, masses_u, preconditioner, settings, &[], product)
}

/// [`run`] from a supplied starting space: Cartesian displacement patterns
/// (flattened, `3N` each) such as the previous geometry's modes, an IRC
/// tangent, or the optimiser's uphill direction. They are mass-weighted,
/// projected and orthonormalized; the preconditioner's lowest eigenvectors
/// fill the space up to `roots + 2` if fewer survive.
///
/// # Errors
/// Those of [`run`], plus refusal of a guess of the wrong length.
#[allow(
    clippy::too_many_lines,
    reason = "setup, starting space and the iteration share the operator and preconditioner closures"
)]
pub fn run_with_guess<P: HessianProduct + ?Sized>(
    ctx: &Ctx,
    mol: &Molecule,
    masses_u: Option<&[f64]>,
    preconditioner: &Matrix<f64>,
    settings: Settings,
    guess: &[Vec<f64>],
    product: &mut P,
) -> Result<LowestModes> {
    ctx.check_cancelled()?;
    let n = 3 * mol.atoms.len();
    if preconditioner.rows() != n
        || preconditioner.cols() != n
        || !preconditioner.is_symmetric(1e-9)
    {
        return Err(invalid(
            "the preconditioner must be a symmetric 3N x 3N matrix",
        ));
    }
    let masses = probe::masses_au(mol, masses_u)?;
    let rigid = RigidModes::mass_weighted(mol, &masses);
    let vibrational = n - rigid.count();
    if settings.roots == 0 || settings.roots > vibrational {
        return Err(invalid(
            "roots must lie between one and the vibrational dimension",
        ));
    }
    if !(settings.residual_tolerance > 0.0 && settings.shift_floor > 0.0)
        || settings.max_subspace < settings.roots + 1
    {
        return Err(invalid(
            "tolerances must be positive and max_subspace above roots",
        ));
    }
    let stage = ctx.stage("hessian/davidson");
    let ctx = &*stage;
    let c2 = WAVENUMBERS_PER_HARTREE * WAVENUMBERS_PER_HARTREE;
    let roots_m: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();

    // Preconditioner in the operator's frame, diagonalized once.
    let mut k = probe::project(&probe::mass_weight(preconditioner, &masses), &rigid)?;
    for i in 0..n {
        for j in 0..n {
            k.set(i, j, c2 * k.get(i, j));
        }
    }
    // Lift the rigid-body directions far above the spectrum before
    // diagonalizing. Left at zero they are degenerate with every direction
    // the approximate Hessian calls flat (a stretch-only model Hessian is
    // flat along every bend), and the eigensolver returns arbitrary mixtures
    // of the two: discarding the "rigid" ones then discards part of the
    // flat vibrational space too. That lost planar ammonia's umbrella mode
    // in this module's first version.
    let lift = 2.0 * k.max_abs() + 1.0;
    let complement = rigid.projector();
    for i in 0..n {
        for j in 0..n {
            let rigid_part = f64::from(u8::from(i == j)) - complement.get(i, j);
            k.set(i, j, k.get(i, j) + lift * rigid_part);
        }
    }
    let (mu, q) = probe::eigh_scaled(ctx, &k)?;
    let space: Vec<usize> = (0..n)
        .filter(|&i| rigid.rigid_fraction(q.column(i)) <= 0.5)
        .collect();
    let apply_inverse = |theta: f64, v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for &i in &space {
            let col = q.column(i);
            let mut d = mu[i] - theta;
            if d.abs() < settings.shift_floor {
                d = if d < 0.0 {
                    -settings.shift_floor
                } else {
                    settings.shift_floor
                };
            }
            let c = probe::dot(col, v) / d;
            for (o, x) in out.iter_mut().zip(col) {
                *o += c * x;
            }
        }
        out
    };

    let mut operator = |ctx: &Ctx, v: &[f64]| -> Result<Vec<f64>> {
        let cartesian: Vec<f64> = v
            .iter()
            .enumerate()
            .map(|(i, x)| x / roots_m[i / 3])
            .collect();
        let hv = product.product(ctx, &cartesian)?;
        if hv.len() != n || hv.iter().any(|x| !x.is_finite()) {
            return Err(QError::Numeric {
                operation: "Hessian-vector product".into(),
                message: "the product returned a vector of the wrong length or nonfinite values"
                    .into(),
            });
        }
        let mut w: Vec<f64> = hv
            .iter()
            .enumerate()
            .map(|(i, x)| c2 * x / roots_m[i / 3])
            .collect();
        rigid.purge(&mut w);
        Ok(w)
    };

    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();
    let mut products = 0usize;
    let budget = settings.max_products;
    let initial = (settings.roots + 2).min(vibrational);
    if guess.iter().any(|g| g.len() != n) {
        return Err(invalid("a starting vector has the wrong length"));
    }
    let mut ordered: Vec<usize> = space.clone();
    ordered.sort_by(|a, b| mu[*a].total_cmp(&mu[*b]));
    let supplied = guess.iter().map(|g| {
        g.iter()
            .enumerate()
            .map(|(i, x)| x * roots_m[i / 3])
            .collect::<Vec<f64>>()
    });
    let fallback = ordered.iter().map(|&i| q.column(i).to_vec());
    for mut v in supplied.chain(fallback) {
        if basis.len() >= initial || products >= budget {
            break;
        }
        if extend(&basis, &mut v, &rigid) {
            images.push(operator(ctx, &v)?);
            products += 1;
            basis.push(v);
        }
    }

    let mut iterations = 0;
    let mut stalled = false;
    loop {
        ctx.check_cancelled()?;
        iterations += 1;
        let m = basis.len();
        let mut g = Matrix::zeros(m, m);
        for (a, v) in basis.iter().enumerate() {
            for (b, w) in images.iter().enumerate() {
                g.set(a, b, probe::dot(v, w));
            }
        }
        probe::symmetrize(&mut g);
        let (theta, y) = probe::eigh_scaled(ctx, &g)?;
        let want = settings.roots.min(m);
        let ritz: Vec<(Vec<f64>, Vec<f64>)> = (0..m)
            .map(|j| {
                let col = y.column(j);
                let mut u = vec![0.0; n];
                let mut a = vec![0.0; n];
                for (c, (v, w)) in col.iter().zip(basis.iter().zip(&images)) {
                    for i in 0..n {
                        u[i] += c * v[i];
                        a[i] += c * w[i];
                    }
                }
                (u, a)
            })
            .collect();
        let residuals: Vec<Vec<f64>> = (0..want)
            .map(|j| {
                ritz[j]
                    .1
                    .iter()
                    .zip(&ritz[j].0)
                    .map(|(a, u)| a - theta[j] * u)
                    .collect()
            })
            .collect();
        let norms: Vec<f64> = residuals.iter().map(|r| probe::norm(r)).collect();
        let converged =
            want == settings.roots && norms.iter().all(|r| *r <= settings.residual_tolerance);
        if converged || products >= budget || stalled {
            return Ok(finish(
                &theta[..want],
                &ritz[..want],
                &norms,
                &roots_m,
                products,
                iterations,
                converged,
                stalled,
            ));
        }

        // Corrections for the unconverged roots.
        let mut candidates = Vec::new();
        for j in 0..want {
            if norms[j] <= settings.residual_tolerance {
                continue;
            }
            let (u, r) = (&ritz[j].0, &residuals[j]);
            let kr = apply_inverse(theta[j], r);
            let mut t: Vec<f64> = kr.iter().map(|x| -x).collect();
            if settings.correction == Correction::JacobiDavidson {
                let ku = apply_inverse(theta[j], u);
                let denominator = probe::dot(u, &ku);
                if denominator.abs() > f64::MIN_POSITIVE {
                    let epsilon = probe::dot(u, &kr) / denominator;
                    for (ti, ki) in t.iter_mut().zip(&ku) {
                        *ti += epsilon * ki;
                    }
                }
            }
            candidates.push(t);
        }
        // Thick restart onto the Ritz vectors when the space would overflow.
        if basis.len() + candidates.len() > settings.max_subspace {
            let keep = (settings.roots + 2).min(m);
            basis = ritz[..keep].iter().map(|(u, _)| u.clone()).collect();
            images = ritz[..keep].iter().map(|(_, a)| a.clone()).collect();
        }
        let mut added = 0;
        for mut t in candidates {
            if products >= budget {
                break;
            }
            if extend(&basis, &mut t, &rigid) {
                images.push(operator(ctx, &t)?);
                products += 1;
                basis.push(t);
                added += 1;
            }
        }
        if added == 0 {
            stalled = products < budget;
        }
    }
}

/// Orthonormalize `v` against the rigid modes and the basis; whether it
/// survived (relative norm above `1e-8`).
fn extend(basis: &[Vec<f64>], v: &mut [f64], rigid: &RigidModes) -> bool {
    let before = probe::norm(v);
    if !(before.is_finite() && before > 0.0) {
        return false;
    }
    rigid.purge(v);
    probe::orthogonalize(v, basis);
    rigid.purge(v);
    let after = probe::norm(v);
    if after <= 1e-8 * before {
        return false;
    }
    for x in v.iter_mut() {
        *x /= after;
    }
    true
}

#[allow(
    clippy::too_many_arguments,
    reason = "an internal assembly step with no meaningful grouping"
)]
fn finish(
    theta: &[f64],
    ritz: &[(Vec<f64>, Vec<f64>)],
    norms: &[f64],
    roots_m: &[f64],
    products: usize,
    iterations: usize,
    converged: bool,
    stalled: bool,
) -> LowestModes {
    let c = WAVENUMBERS_PER_HARTREE;
    let signed = |l: f64| l.signum() * l.abs().sqrt();
    let wavenumbers: Vec<f64> = theta.iter().map(|t| signed(*t)).collect();
    let wavenumber_bounds = theta
        .iter()
        .zip(norms)
        .map(|(t, r)| 0.5 * (signed(t + r) - signed(t - r)))
        .collect();
    let modes = ritz
        .iter()
        .map(|(u, _)| {
            let d: Vec<f64> = u
                .iter()
                .enumerate()
                .map(|(i, x)| x / roots_m[i / 3])
                .collect();
            let norm = probe::norm(&d);
            d.chunks(3)
                .map(|c| [c[0] / norm, c[1] / norm, c[2] / norm])
                .collect()
        })
        .collect();
    LowestModes {
        eigenvalues: theta.iter().map(|t| t / (c * c)).collect(),
        imaginary: theta
            .iter()
            .zip(norms)
            .filter(|(t, r)| **t + **r < 0.0)
            .count(),
        wavenumbers,
        residuals: norms.to_vec(),
        wavenumber_bounds,
        mass_weighted: ritz.iter().map(|(u, _)| u.clone()).collect(),
        modes,
        products,
        iterations,
        converged,
        stalled,
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "hessian.davidson".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// Pairwise Morse surface with exact gradients (the same family the
    /// other Hessian tests use).
    fn morse(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let n = mol.atoms.len();
        let mut e = 0.0;
        let mut g = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let zz = f64::from(mol.atoms[i].z + mol.atoms[j].z);
                let (d, a, re) = (0.05 + 0.01 * zz, 1.0, 1.2 + 0.08 * zz);
                let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
                let v = [q.x - p.x, q.y - p.y, q.z - p.z];
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let x = (-a * (r - re)).exp();
                e += d * (1.0 - x).powi(2);
                let de = 2.0 * d * a * x * (1.0 - x) / r;
                for k in 0..3 {
                    g[j][k] += de * v[k];
                    g[i][k] -= de * v[k];
                }
            }
        }
        (e, g)
    }

    fn ethylene() -> Molecule {
        let (c, hx, hy) = (1.26, 2.33, 1.75);
        Molecule::new(
            vec![
                Atom::new("C", Point::bohr(0.0, 0.0, c)).unwrap(),
                Atom::new("C", Point::bohr(0.0, 0.0, -c)).unwrap(),
                Atom::new("H", Point::bohr(0.1, hy, hx)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -hy, hx)).unwrap(),
                Atom::new("H", Point::bohr(0.0, hy, -hx)).unwrap(),
                Atom::new("H", Point::bohr(-0.1, -hy, -hx)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    /// Lowest modes from matrix products agree with the full vibrational
    /// analysis, from a model-Hessian preconditioner, in far fewer than 3N
    /// products... and the FD-product route agrees with it.
    #[test]
    fn lowest_modes_match_the_full_analysis() {
        let ctx = Ctx::new();
        let mol = ethylene();
        let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
            .unwrap()
            .matrix;
        let full = crate::vibrations::run(&ctx, &mol, &h).unwrap();
        let model = crate::model::hessian(&mol);
        let settings = Settings {
            residual_tolerance: 1.0,
            ..Settings::default()
        };
        let found = run(&ctx, &mol, None, &model, settings, &mut MatrixProduct(&h)).unwrap();
        assert!(found.converged, "{found:?}");
        for k in 0..3 {
            assert!(
                (found.wavenumbers[k] - full.wavenumbers[k]).abs() < 0.05,
                "root {k}: {} vs {}",
                found.wavenumbers[k],
                full.wavenumbers[k]
            );
            assert!(found.wavenumber_bounds[k] < 0.05);
        }
        assert!(found.products < 18, "{} products", found.products);

        let mut fd =
            FiniteDifferenceProduct::central(&mol, 5e-3, |_: &Ctx, m: &Molecule| Ok(morse(m)))
                .unwrap();
        // FD products are not exactly linear in the direction (the truncation is
        // cubic in it), so their operator has a residual floor; the default
        // tolerance sits above it.
        let by_gradients = run(&ctx, &mol, None, &model, Settings::default(), &mut fd).unwrap();
        assert!(by_gradients.converged);
        assert_eq!(fd.gradients, 2 * by_gradients.products);
        for k in 0..3 {
            assert!((by_gradients.wavenumbers[k] - full.wavenumbers[k]).abs() < 0.5);
        }
    }

    /// With the exact Hessian as preconditioner and a start that is not
    /// already the answer, plain Davidson stalls — its correction is `−u`,
    /// already in the space — while Jacobi–Davidson converges at once.
    #[test]
    fn a_perfect_preconditioner_stalls_davidson_but_not_jacobi_davidson() {
        let ctx = Ctx::new();
        let mol = ethylene();
        let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
            .unwrap()
            .matrix;
        // Starting directions from the model Hessian: sensible, not exact.
        let model = crate::model::hessian(&mol);
        let modes = crate::vibrations::run(&ctx, &mol, &{
            let mut m = model.clone();
            for i in 0..18 {
                m.set(i, i, m.get(i, i) + 1e-3);
            }
            m
        })
        .unwrap();
        let guess: Vec<Vec<f64>> = modes.normal_modes[..5]
            .iter()
            .map(|m| m.displacements.iter().flatten().copied().collect())
            .collect();
        let settings = |correction| Settings {
            residual_tolerance: 1e-2,
            correction,
            max_products: 40,
            ..Settings::default()
        };
        let jd = run_with_guess(
            &ctx,
            &mol,
            None,
            &h,
            settings(Correction::JacobiDavidson),
            &guess,
            &mut MatrixProduct(&h),
        )
        .unwrap();
        assert!(jd.converged && jd.products <= 12, "{jd:?}");
        let plain = run_with_guess(
            &ctx,
            &mol,
            None,
            &h,
            settings(Correction::Davidson),
            &guess,
            &mut MatrixProduct(&h),
        )
        .unwrap();
        assert!(plain.stalled && !plain.converged, "{plain:?}");
        assert_eq!(plain.products, guess.len());
    }

    #[test]
    fn invalid_settings_are_refused() {
        let ctx = Ctx::new();
        let mol = ethylene();
        let h = Matrix::identity(18);
        let bad = Settings {
            roots: 0,
            ..Settings::default()
        };
        assert!(run(&ctx, &mol, None, &h, bad, &mut MatrixProduct(&h)).is_err());
        assert!(
            run(
                &ctx,
                &mol,
                None,
                &Matrix::identity(3),
                Settings::default(),
                &mut MatrixProduct(&h)
            )
            .is_err()
        );
        assert!(
            FiniteDifferenceProduct::central(&mol, 0.0, |_: &Ctx, m: &Molecule| Ok(morse(m)))
                .is_err()
        );
    }
}
