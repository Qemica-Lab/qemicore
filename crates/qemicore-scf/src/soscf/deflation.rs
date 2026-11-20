//! Trust-region Newton steps deflated by the softest orbital-Hessian modes.
//!
//! # The failure this answers
//!
//! Truncated CG converges at a rate set by the condition number of the
//! preconditioned Hessian, and one near-zero eigenvalue is enough to ruin it.
//! The LANL2DZ FeCl²⁺ PBE sextet has a soft rotation about the bond, lowest
//! Kohn–Sham Hessian eigenvalue 2.5e-6: with the driver's 20 CG iterations
//! every Newton step near convergence was cut off, convergence turned linear,
//! and the solve failed at 256 iterations. Raising the cap for that one path
//! (`model/ks.rs`, 100 iterations, 44 SCF iterations) treated the symptom.
//!
//! # What it achieved
//!
//! Measured on that case at the driver's 20 CG iterations (2026-11-08): the
//! deflated rescue converges in 47 iterations where the plain one fails at
//! 256, but not in the 44 the raised cap takes, so `model/ks.rs` keeps it
//! (its constant records the variants tried). The soft valley is anharmonic
//! and curved, and the exact soft-subspace step overshoots where CG's early
//! stop regularizes. On small molecules with the CG budget starved it
//! converges sooner than the plain rescue (UHF NO 29 → 21, ROHF CN 20 → 11
//! iterations, the tests below).
//!
//! # What this does instead
//!
//! The stability solver already finds the lowest Hessian eigenpairs
//! ([`crate::stability::lowest_modes`]). Once a plain step comes back
//! truncated, every later step of the same rescue first refreshes the `k`
//! lowest pairs, warm-started from the previous step's vectors (an orbital
//! frame moved by one small rotation), and then splits the Newton equations
//! `Hκ = −g` along them:
//!
//! - in the soft subspace `V` the solve is exact, `a_i = −(v_iᵀg)/θ_i`;
//! - a mode with `θ` below `−`[`crate::stability::DEFAULT_THRESHOLD`] is a
//!   saddle direction, and the step descends along it to the trust radius
//!   instead (the escape a Newton step on an indefinite Hessian must make);
//! - the rest is the deflated preconditioned CG of Saad, Yeung, Erhel and
//!   Guyomarc'h: start from `x₀ = V a`, whose residual is orthogonal to `V`,
//!   and make every search direction `H`-conjugate to `V`
//!   (`p = z + βp − V T⁻¹ Wᵀ z`, `W = HV`, `T = VᵀHV`). The residual then
//!   stays orthogonal to `V` and the iteration sees the Hessian with the soft
//!   modes removed, whose conditioning is set by `θ_{k+1}`, not `θ_1`.
//!
//! The Steihaug–Toint rules are kept on top: negative curvature or a step
//! leaving the region ends at the boundary. Deflated CG is exact for any `V`,
//! so a stale or loosely converged subspace slows the iteration and never
//! falsifies the step; that is why the refresh tolerance can be loose.
//!
//! The predicted decrease is evaluated from the tracked `Hx = −g − r`, so a
//! deflated step spends no product beyond its CG iterations and the refresh.
//!
//! # When the subspace is refreshed from scratch
//!
//! A warm refresh follows only the modes it is given. After a rejected step
//! (trust ratio below 1/4, [`SoftModes::observe`]) or a warm refresh that did
//! not converge (the subspace rotated), the next refresh is a fresh solve with
//! the previous vectors added to its starts.
//!
//! # Bit-identity
//!
//! Off by default (`modes: 0`): the driver's own CG budget is 20 iterations,
//! so ordinary rescues do truncate, and deflating them would move existing
//! results. Opted in, nothing here runs until a plain step is truncated: the
//! step is [`super::newton_step`]'s, product for product. A run that DIIS
//! converges never reaches this code at all.

use super::{
    Rotation, SecondOrder, Step, apply_preconditioner, axpy, boundary_step, dot, newton_step, norm,
    scaled, zeros_like,
};
use crate::stability::{self, Seed};
use qemicore_common::{Result, ctx::Ctx};

/// Controls of the deflated Newton step ([`SoftModes`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftModeSettings {
    /// Soft Hessian modes deflated once a plain Newton step is truncated,
    /// `0..=`[`stability::FOLLOWED_ROOTS`]. Zero never deflates: every step
    /// is the plain Steihaug–Toint step.
    pub modes: usize,
    /// Residual tolerance of a refresh, Hartree per squared radian. Loose on
    /// purpose: deflated CG is exact for any subspace, so this sets only how
    /// well the soft modes are removed from the CG's spectrum.
    pub tolerance: f64,
    /// Davidson iterations per refresh.
    pub max_iterations: u32,
}

impl Default for SoftModeSettings {
    fn default() -> Self {
        Self {
            modes: 0,
            tolerance: 1e-4,
            max_iterations: 20,
        }
    }
}

/// What one second-order rescue did, for a caller that reports its cost.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RescueRecord {
    /// Newton steps taken, plain and deflated.
    pub newton_steps: u32,
    /// Of those, steps solved with the soft modes deflated.
    pub deflated_steps: u32,
    /// Plain steps whose CG budget ran out inside the radius.
    pub truncated_steps: u32,
    /// Hessian-vector products spent solving for steps, including the plain
    /// step's prediction product.
    pub step_products: u32,
    /// Hessian-vector products spent finding and refreshing soft modes.
    pub mode_products: u32,
    /// Refreshes started from scratch.
    pub fresh_refreshes: u32,
    /// Refreshes warm-started from the previous step's vectors.
    pub warm_refreshes: u32,
    /// Steps that descended along a negative mode.
    pub escapes: u32,
    /// The softest Ritz value at the last refresh, Hartree per squared radian.
    pub softest: Option<f64>,
}

impl RescueRecord {
    /// Every Hessian-vector product the rescue spent.
    #[must_use]
    pub fn products(&self) -> u32 {
        self.step_products.saturating_add(self.mode_products)
    }
}

/// The deflation state one rescue carries from step to step, as it carries
/// its [`super::TrustRegion`].
#[derive(Debug, Clone)]
pub struct SoftModes {
    settings: SoftModeSettings,
    engaged: bool,
    vectors: Vec<Rotation>,
    fresh: bool,
    /// Largest step the soft subspace may take, learned by the ratio test.
    soft_radius: f64,
    /// The soft component of the last step, and whether it was capped.
    last_soft: Option<(f64, bool)>,
    record: RescueRecord,
}

/// Ritz values at or below this (and above the escape threshold) are left to
/// CG rather than deflated: `T` must be invertible for the conjugation.
const FLAT: f64 = 1e-12;

/// Floor on the soft subspace's radius, radians: the trust region's own.
const MIN_SOFT_RADIUS: f64 = 1e-4;

impl SoftModes {
    /// A rescue that has taken no step.
    #[must_use]
    pub fn new(settings: SoftModeSettings) -> Self {
        Self {
            settings,
            engaged: false,
            vectors: Vec::new(),
            fresh: true,
            soft_radius: f64::INFINITY,
            last_soft: None,
            record: RescueRecord::default(),
        }
    }

    /// What the rescue has done so far.
    #[must_use]
    pub fn record(&self) -> RescueRecord {
        self.record
    }

    /// Whether steps are being deflated.
    #[must_use]
    pub fn engaged(&self) -> bool {
        self.engaged
    }

    /// Record how the last step's prediction fared, beside
    /// [`super::TrustRegion::update`]. A rejected step (ratio below 1/4, or
    /// no predicted decrease) makes the next refresh a fresh solve.
    ///
    /// The soft subspace keeps its own radius. A soft mode is soft to second
    /// order only: on the FeCl²⁺ sextet the exact soft-subspace Newton step
    /// at a residual of 3e-6 was 0.1 rad long, the model promised 6e-9 Eh and
    /// the energy rose by 1.2e-5 Eh, so the cubic and quartic terms along the
    /// mode dominate long before the trust radius of the stiff directions.
    /// The soft radius starts unbounded (the trust radius rules), shrinks to
    /// a quarter of the soft component of a rejected step, and doubles after
    /// a capped step the model predicted well (ratio above 3/4). Starting it
    /// at the truncated plain step's length instead (6.8e-4 rad there) made
    /// the solve crawl along the valley: 51 iterations against 48.
    pub fn observe(&mut self, actual_decrease: f64, predicted_decrease: f64) {
        let ratio = if predicted_decrease > 0.0 {
            actual_decrease / predicted_decrease
        } else {
            f64::NEG_INFINITY
        };
        if let Some((soft, capped)) = self.last_soft.take() {
            if ratio < 0.25 {
                self.soft_radius = (0.25 * soft).max(MIN_SOFT_RADIUS);
            } else if ratio > 0.75 && capped {
                self.soft_radius *= 2.0;
            }
        }
        if ratio < 0.25 {
            self.fresh = true;
        }
    }

    /// One trust-region Newton step on `problem`: the plain Steihaug–Toint
    /// step until one is truncated, deflated after.
    ///
    /// # Errors
    /// Propagates integral, matrix and eigensolver failures, and cancellation.
    pub fn step(
        &mut self,
        ctx: &Ctx,
        problem: &dyn SecondOrder,
        radius: f64,
        max_cg: usize,
    ) -> Result<Step> {
        self.record.newton_steps = self.record.newton_steps.saturating_add(1);
        if self.settings.modes == 0 || !self.engaged {
            let step = newton_step(ctx, problem, radius, max_cg)?;
            self.record.step_products = self
                .record
                .step_products
                .saturating_add(step.cg_iterations.saturating_add(1));
            if step.truncated {
                self.record.truncated_steps = self.record.truncated_steps.saturating_add(1);
                self.engaged = self.settings.modes > 0;
            }
            return Ok(step);
        }
        self.record.deflated_steps = self.record.deflated_steps.saturating_add(1);
        self.deflated(ctx, problem, radius, max_cg)
    }

    // One solve: the refreshed modes, the soft solve and the complement CG
    // share the subspace and the tracked image `Hx`.
    #[allow(clippy::too_many_lines)]
    fn deflated(
        &mut self,
        ctx: &Ctx,
        problem: &dyn SecondOrder,
        radius: f64,
        max_cg: usize,
    ) -> Result<Step> {
        let warm = !self.fresh && !self.vectors.is_empty();
        let seed = if warm {
            Seed::Warm(&self.vectors)
        } else {
            Seed::Fresh(&self.vectors)
        };
        let modes = stability::lowest_modes(
            ctx,
            problem,
            self.settings.modes,
            seed,
            self.settings.max_iterations,
            self.settings.tolerance,
        )?;
        self.record.mode_products = self
            .record
            .mode_products
            .saturating_add(modes.search.products);
        if warm {
            self.record.warm_refreshes = self.record.warm_refreshes.saturating_add(1);
        } else {
            self.record.fresh_refreshes = self.record.fresh_refreshes.saturating_add(1);
        }
        // A warm refresh that could not resolve its vectors has lost the
        // subspace; the next one starts from scratch.
        self.fresh = warm && !modes.converged;
        self.record.softest = modes.eigenvalues.first().copied();
        self.vectors.clone_from(&modes.directions);

        let gradient = problem.gradient()?;
        let gradient_norm = norm(&gradient);

        // A saddle direction: descend along it to the boundary.
        if let Some(index) = (0..modes.eigenvalues.len())
            .find(|&i| modes.eigenvalues[i] < -stability::DEFAULT_THRESHOLD)
        {
            let theta = modes.eigenvalues[index];
            let direction = &modes.directions[index];
            let along = dot(&gradient, direction);
            let sign = if along > 0.0 { -1.0 } else { 1.0 };
            let kappa = times(direction, sign * radius);
            self.record.escapes = self.record.escapes.saturating_add(1);
            return Ok(Step {
                kappa,
                predicted_decrease: -(sign * radius).mul_add(along, 0.5 * theta * radius * radius),
                cg_iterations: 0,
                at_boundary: true,
                truncated: false,
            });
        }

        let kept: Vec<usize> = (0..modes.eigenvalues.len())
            .filter(|&i| modes.eigenvalues[i] > FLAT)
            .collect();
        let theta: Vec<f64> = kept.iter().map(|&i| modes.eigenvalues[i]).collect();
        let basis: Vec<&Rotation> = kept.iter().map(|&i| &modes.directions[i]).collect();
        let images: Vec<&Rotation> = kept.iter().map(|&i| &modes.images[i]).collect();

        // The exact solve in the soft subspace.
        let mut x = zeros_like(&gradient);
        let mut hx = zeros_like(&gradient);
        for ((v, w), &t) in basis.iter().zip(&images).zip(&theta) {
            let a = -dot(v, &gradient) / t;
            x = axpy(&x, a, v)?;
            hx = axpy(&hx, a, w)?;
        }
        // Capped at the soft radius (the soft modes' own trust region),
        // and at the trust radius itself, where the step ends.
        let soft_norm = norm(&x);
        let cap = self.soft_radius.min(radius);
        let capped = soft_norm > cap;
        if capped {
            let factor = cap / soft_norm;
            x = times(&x, factor);
            hx = times(&hx, factor);
        }
        self.last_soft = Some((soft_norm.min(cap), capped));
        if capped && cap >= radius {
            return Ok(Step {
                predicted_decrease: predicted(&gradient, &x, &hx),
                kappa: x,
                cg_iterations: 0,
                at_boundary: true,
                truncated: false,
            });
        }

        // Deflated Steihaug–Toint CG on the complement, from x.
        let precondition = problem.preconditioner();
        let conjugate = |z: &Rotation| -> Result<Rotation> {
            let mut p = z.clone();
            for ((v, w), &t) in basis.iter().zip(&images).zip(&theta) {
                p = axpy(&p, -dot(w, z) / t, v)?;
            }
            Ok(p)
        };
        let tolerance = gradient_norm * (0.1_f64).min(gradient_norm.sqrt());
        // The residual on the complement. Exact soft components leave none
        // in `V`; a capped one leaves a part that no complement direction can
        // reduce (every `Hp` is orthogonal to `V`), so it is not counted.
        let mut r = axpy(&hx, 1.0, &gradient).map(|sum| times(&sum, -1.0))?;
        for v in &basis {
            r = axpy(&r, -dot(v, &r), v)?;
        }
        if norm(&r) <= tolerance {
            return Ok(Step {
                predicted_decrease: predicted(&gradient, &x, &hx),
                kappa: x,
                cg_iterations: 0,
                at_boundary: false,
                truncated: false,
            });
        }
        let mut z = apply_preconditioner(&r, &precondition);
        let mut p = conjugate(&z)?;
        let mut rz = dot(&r, &z);
        let budget = u32::try_from(max_cg).unwrap_or(u32::MAX);
        for iteration in 0..budget {
            ctx.check_cancelled()?;
            let hp = problem.hessian_vector(&p)?;
            self.record.step_products = self.record.step_products.saturating_add(1);
            let curvature = dot(&p, &hp);
            let alpha = rz / curvature;
            let next = axpy(&x, alpha, &p)?;
            if curvature <= 0.0 || norm(&next) >= radius {
                let tau = boundary_step(&x, &p, radius);
                let kappa = axpy(&x, tau, &p)?;
                let image = axpy(&hx, tau, &hp)?;
                return Ok(Step {
                    predicted_decrease: predicted(&gradient, &kappa, &image),
                    kappa,
                    cg_iterations: iteration + 1,
                    at_boundary: true,
                    truncated: false,
                });
            }
            x = next;
            hx = axpy(&hx, alpha, &hp)?;
            r = axpy(&r, -alpha, &hp)?;
            if norm(&r) <= tolerance {
                return Ok(Step {
                    predicted_decrease: predicted(&gradient, &x, &hx),
                    kappa: x,
                    cg_iterations: iteration + 1,
                    at_boundary: false,
                    truncated: false,
                });
            }
            z = apply_preconditioner(&r, &precondition);
            let rz_next = dot(&r, &z);
            let beta = rz_next / rz;
            rz = rz_next;
            p = axpy(&conjugate(&z)?, beta, &p)?;
        }
        Ok(Step {
            predicted_decrease: predicted(&gradient, &x, &hx),
            kappa: x,
            cg_iterations: budget,
            at_boundary: false,
            truncated: true,
        })
    }
}

/// `−(gᵀκ + ½ κᵀHκ)` from a tracked image `Hκ`.
fn predicted(gradient: &Rotation, kappa: &Rotation, image: &Rotation) -> f64 {
    -(dot(gradient, kappa) + 0.5 * dot(kappa, image))
}

/// `factor · v`.
fn times(v: &Rotation, factor: f64) -> Rotation {
    v.iter().map(|m| scaled(m, factor)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::Result;
    use qemicore_tensor::dense::Matrix;

    /// A dense symmetric Hessian over one channel, with a fixed gradient.
    struct Dense {
        hessian: Vec<Vec<f64>>,
        gradient: Vec<f64>,
        products: std::cell::Cell<u32>,
    }

    impl Dense {
        fn vector(values: &[f64]) -> Rotation {
            vec![Matrix::from_col_major(values.len(), 1, values.to_vec()).unwrap()]
        }
    }

    impl SecondOrder for Dense {
        fn gradient(&self) -> Result<Rotation> {
            Ok(Self::vector(&self.gradient))
        }
        fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
            self.products.set(self.products.get() + 1);
            let x = kappa[0].as_slice();
            let out: Vec<f64> = self
                .hessian
                .iter()
                .map(|row| row.iter().zip(x).map(|(h, v)| h * v).sum())
                .collect();
            Ok(Self::vector(&out))
        }
        fn preconditioner(&self) -> Rotation {
            let d: Vec<f64> = (0..self.gradient.len())
                .map(|i| self.hessian[i][i])
                .collect();
            Self::vector(&d)
        }
    }

    /// A 60-parameter Hessian: a stiff, spread spectrum with one soft mode
    /// `soft` hidden in a coupled pair, so the preconditioner cannot see it.
    fn soft_problem(soft: f64) -> Dense {
        let n = 60;
        let mut hessian = vec![vec![0.0; n]; n];
        for (i, row) in hessian.iter_mut().enumerate() {
            row[i] = 0.5 + 0.05 * i as f64;
            if i + 1 < n {
                row[i + 1] = 0.01;
            }
            if i > 0 {
                row[i - 1] = 0.01;
            }
        }
        // Coordinates 3 and 4: equal diagonals, coupled so that one
        // combination is soft.
        // Decoupled from the chain, so the soft eigenvalue is `soft` exactly.
        for (i, j) in [(2, 3), (3, 2), (4, 5), (5, 4)] {
            hessian[i][j] = 0.0;
        }
        let d = 0.6;
        hessian[3][3] = d;
        hessian[4][4] = d;
        hessian[3][4] = d - soft;
        hessian[4][3] = d - soft;
        // Small, so the inexact-Newton tolerance is tight, and with a large
        // component along the soft combination e₃ − e₄.
        let mut gradient: Vec<f64> = (0..n)
            .map(|i| 1e-7 * (1.0 + 0.3 * ((i * 7 % 11) as f64)))
            .collect();
        gradient[3] += 5e-7;
        gradient[4] -= 5e-7;
        Dense {
            hessian,
            gradient,
            products: std::cell::Cell::new(0),
        }
    }

    /// The exact Newton step, by dense solve, for comparison.
    #[allow(clippy::needless_range_loop)]
    fn exact(problem: &Dense) -> Vec<f64> {
        let n = problem.gradient.len();
        let mut a = problem.hessian.clone();
        let mut b: Vec<f64> = problem.gradient.iter().map(|g| -g).collect();
        for k in 0..n {
            let pivot = a[k][k];
            for i in k + 1..n {
                let f = a[i][k] / pivot;
                for j in k..n {
                    a[i][j] -= f * a[k][j];
                }
                b[i] -= f * b[k];
            }
        }
        let mut x = vec![0.0; n];
        for k in (0..n).rev() {
            let s: f64 = (k + 1..n).map(|j| a[k][j] * x[j]).sum();
            x[k] = (b[k] - s) / a[k][k];
        }
        x
    }

    fn on() -> SoftModeSettings {
        SoftModeSettings {
            modes: 2,
            ..SoftModeSettings::default()
        }
    }

    fn engaged(settings: SoftModeSettings) -> SoftModes {
        let mut soft = SoftModes::new(settings);
        soft.engaged = true;
        soft
    }

    /// A soft mode of 2.5e-6 (the FeCl²⁺ eigenvalue) hidden in a coupled
    /// pair: the deflated step is the exact Newton step to the inexact-Newton
    /// tolerance, its soft part solved outright, in no more CG iterations
    /// than the plain step spends. (A toy spectrum does not truncate plain
    /// CG — an isolated outlier costs it only a few iterations in exact
    /// arithmetic; the molecule tests below starve the budget instead.)
    #[test]
    fn a_soft_mode_is_solved_outright_and_the_rest_by_deflated_cg() {
        let problem = soft_problem(2.5e-6);
        let reference = exact(&problem);
        let radius = 10.0 * reference.iter().map(|v| v * v).sum::<f64>().sqrt();
        let plain = newton_step(&Ctx::new(), &problem, radius, 200).unwrap();

        let mut soft = engaged(on());
        let step = soft.step(&Ctx::new(), &problem, radius, 20).unwrap();
        assert!(
            !step.truncated && !step.at_boundary,
            "{:?} {step:?}",
            soft.record()
        );
        assert!(
            step.cg_iterations <= plain.cg_iterations,
            "{} deflated CG iterations against {} plain",
            step.cg_iterations,
            plain.cg_iterations
        );
        // Within the inexact-Newton tolerance of the exact step, in the soft
        // direction that dominates it.
        let got = step.kappa[0].as_slice();
        let error: f64 = got
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let size: f64 = reference.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(error < 1e-2 * size, "error {error:e} of {size:e}");
        // The prediction is the model's own decrease at the step.
        let record = soft.record();
        assert_eq!(record.deflated_steps, 1);
        assert_eq!(record.fresh_refreshes, 1);
        assert!(record.softest.unwrap() < 1e-5);
        assert!(step.predicted_decrease > 0.0);
    }

    /// The prediction is evaluated without a product, and agrees with the
    /// model evaluated with one.
    #[test]
    fn the_tracked_prediction_matches_the_model() {
        let problem = soft_problem(1e-3);
        let mut soft = engaged(on());
        let step = soft.step(&Ctx::new(), &problem, 1.0, 20).unwrap();
        let g = problem.gradient().unwrap();
        let hk = problem.hessian_vector(&step.kappa).unwrap();
        let model = -(dot(&g, &step.kappa) + 0.5 * dot(&step.kappa, &hk));
        assert!(
            (model - step.predicted_decrease).abs() <= 1e-10 * model.abs(),
            "{model:e} against {:e}",
            step.predicted_decrease
        );
    }

    /// A negative mode is descended along to the radius, downhill.
    #[test]
    fn a_negative_mode_is_an_escape_to_the_boundary() {
        let problem = soft_problem(-1e-2);
        let mut soft = engaged(on());
        let step = soft.step(&Ctx::new(), &problem, 0.3, 20).unwrap();
        assert!(step.at_boundary);
        assert!((norm(&step.kappa) - 0.3).abs() < 1e-12);
        let g = problem.gradient().unwrap();
        assert!(dot(&g, &step.kappa) <= 0.0);
        assert!(step.predicted_decrease > 0.0);
        assert_eq!(soft.record().escapes, 1);
    }

    /// The second step is warm-started, and a rejected step makes the next
    /// refresh fresh.
    #[test]
    fn refreshes_are_warm_until_a_step_is_rejected() {
        let problem = soft_problem(2.5e-6);
        let mut soft = engaged(on());
        soft.step(&Ctx::new(), &problem, 1.0, 20).unwrap();
        soft.step(&Ctx::new(), &problem, 1.0, 20).unwrap();
        let record = soft.record();
        assert_eq!((record.fresh_refreshes, record.warm_refreshes), (1, 1));
        // A warm refresh at the same point costs one product per mode.
        soft.observe(0.0, 1.0);
        soft.step(&Ctx::new(), &problem, 1.0, 20).unwrap();
        assert_eq!(soft.record().fresh_refreshes, 2);
    }

    /// Off, or before any truncation, the step is the plain one exactly.
    #[test]
    fn before_a_truncation_the_step_is_the_plain_one() {
        let problem = soft_problem(0.1);
        let plain = newton_step(&Ctx::new(), &problem, 1.0, 20).unwrap();
        for modes in [0, 2] {
            let mut soft = SoftModes::new(SoftModeSettings {
                modes,
                ..SoftModeSettings::default()
            });
            let step = soft.step(&Ctx::new(), &problem, 1.0, 20).unwrap();
            assert_eq!(step.kappa[0].as_slice(), plain.kappa[0].as_slice());
            assert_eq!(
                step.predicted_decrease.to_bits(),
                plain.predicted_decrease.to_bits()
            );
            assert!(!soft.engaged());
        }
    }

    /// Molecules: the deflated rescue against the plain one with the CG
    /// budget starved, so that steps are truncated as the FeCl²⁺ steps were
    /// at 20. Same minimum, fewer iterations: UHF NO 29 → 21 and ROHF CN
    /// 20 → 11 (STO-3G, Newton from the second iteration).
    mod molecules {
        use crate::ScfSettings;
        use crate::soscf::SecondOrderMode;
        use crate::stability::StabilityMode;
        use qemicore_basis::BasisSet;
        use qemicore_common::ctx::Ctx;
        use qemicore_ints::MdEngine;
        use qemicore_mol::{Atom, Molecule, Point};

        fn system(atoms: &[(&str, [f64; 3])]) -> (Molecule, BasisSet) {
            let mol = Molecule::new(
                atoms
                    .iter()
                    .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                    .collect(),
                0,
                2,
            )
            .expect("molecule");
            let basis = BasisSet::build("STO-3G", &mol).expect("basis");
            (mol, basis)
        }

        fn starved(modes: usize, micro: usize) -> ScfSettings {
            let mut settings = ScfSettings::default();
            settings.soft_modes.modes = modes;
            settings.second_order.mode = SecondOrderMode::Always;
            settings.second_order.max_micro = micro;
            settings.stability.mode = StabilityMode::Off;
            settings
        }

        #[test]
        fn a_starved_unrestricted_rescue_converges_sooner_deflated() {
            let (mol, basis) = system(&[("N", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.17])]);
            let run = |modes| {
                crate::uhf::run(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    starved(modes, 3),
                )
                .expect("uhf")
            };
            let (plain, deflated) = (run(0), run(2));
            assert!((plain.energy_total - deflated.energy_total).abs() < 1e-9);
            assert!(
                deflated.iterations < plain.iterations,
                "{} deflated against {} plain",
                deflated.iterations,
                plain.iterations
            );
        }

        #[test]
        fn a_starved_restricted_open_rescue_converges_sooner_deflated() {
            let (mol, basis) = system(&[("C", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 2.214])]);
            let run = |modes| {
                crate::rohf::run(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    starved(modes, 2),
                )
                .expect("rohf")
            };
            let (plain, deflated) = (run(0), run(2));
            assert!((plain.energy_total - deflated.energy_total).abs() < 1e-9);
            assert!(
                deflated.iterations < plain.iterations,
                "{} deflated against {} plain",
                deflated.iterations,
                plain.iterations
            );
        }
    }
}
