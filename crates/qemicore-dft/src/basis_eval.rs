//! Basis functions and their gradients, evaluated on grid points.
//!
//! A Cartesian Gaussian is `x^i y^j z^k exp(-α r²)` times a contraction, so both
//! the value and the gradient come out of one pass over the primitives. The
//! gradient is needed by every functional above the local density approximation,
//! and computing it alongside the value costs almost nothing extra — the
//! exponentials dominate and are shared.
//!
//! # The ordering trap
//!
//! Values are laid out in the same AO order the integral engine uses
//! ([`qemicore_basis::ordering`]). This is not a detail: if the two disagree, the
//! exchange-correlation matrix is a permutation of the right answer, the SCF
//! still converges, and the energy is quietly wrong. The test suite pins it the
//! only way that really settles it — by rebuilding the overlap matrix from the
//! grid and comparing against the analytic one.

use qemicore_basis::{BasisSet, Shell, ordering};
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Point;
use rayon::prelude::*;

/// Points per parallel task.
///
/// Each task owns a disjoint slice of the output tables — one slot per point,
/// written once, never accumulated — so the thread count cannot reach the
/// numbers, and the chunk size is a scheduling knob only. The
/// build used to be a serial loop over tens of thousands of points, the one
/// stage of a DFT calculation a cancel could not interrupt; each task now
/// checks cancellation on entry.
const POINT_CHUNK: usize = 256;

/// Values, and optionally gradients, of every basis function at a set of points.
pub use qemicore_tensor::basis::BasisValues;

mod representation;
pub use representation::{Gaussian, GaussianDirection};

mod workspace;
pub(crate) use workspace::hessian_workspace_bytes;
pub use workspace::{hessian_table_bytes, table_bytes, workspace_bytes};

pub mod third;

/// Evaluate a molecular Gaussian basis through the shared representation API.
/// Values and gradients retain the existing AO order and floating-point kernel.
/// Tables are admission-checked, not lifetime-reserved; their combined lifetime
/// storage remains the owning integrator's responsibility.
///
/// # Errors
/// Refuses malformed basis data, nonfinite positions/output, size overflow,
/// memory exhaustion and cancellation. No partial table is returned.
pub fn evaluate(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[Point],
    with_gradients: bool,
) -> Result<BasisValues> {
    qemicore_tensor::basis::evaluate(ctx, &Gaussian::new(ctx, basis)?, points, with_gradients)
}

/// Evaluate one shell, returning how many functions it wrote.
fn evaluate_shell(
    shell: &Shell,
    point: Point,
    values: &mut [f64],
    gradients: Option<&mut [f64]>,
) -> usize {
    // Cartesian components at `l = 6`, the engine's ceiling — so the scratch
    // below is a fixed array and this path, which runs once per grid point per
    // shell, never allocates.
    const MAX_CART: usize = 28;

    let (dx, dy, dz) = (
        point.x - shell.center.x,
        point.y - shell.center.y,
        point.z - shell.center.z,
    );
    let r2 = dz.mul_add(dz, dx.mul_add(dx, dy * dy));

    // The radial factor `R(r²)` and the quantity `dR/dx / x`, which is
    // `2 dR/dr²` and is the same for all three axes. Naming it after what it is
    // used for rather than after `dR/dr²` avoids the factor of two going in
    // twice — which is exactly what happened first, and produced gradients
    // uniformly double the truth.
    let mut radial = 0.0;
    let mut radial_slope = 0.0;
    for (exponent, coefficient) in shell.exponents.iter().zip(shell.coefficients.iter()) {
        let term = coefficient * (-exponent * r2).exp();
        radial += term;
        radial_slope -= 2.0 * exponent * term;
    }

    // Cartesian first, always: the solid-harmonic transform is defined against
    // Cartesian components, so there is nothing to transform until they exist.
    // A pure shell then contracts them down; a Cartesian one writes through.
    let components = ordering::cartesian_components(shell.l);
    let ncart = components.len();
    let count = shell.size();
    let mut cart_values = [0.0_f64; MAX_CART];
    let mut cart_gradients = [0.0_f64; MAX_CART * 3];

    if gradients.is_some() {
        for (index, (i, j, k)) in components.iter().enumerate() {
            // Per-component normalization. `Shell::new` normalizes the shell as a
            // whole, which is right for the component with all the angular
            // momentum on one axis and wrong for every other: `d_xy` carries a
            // `sqrt(3)` that `d_xx` does not. The integral engine applies this;
            // omitting it here made every `d` function on the grid too small by
            // `1/sqrt(3)`, so `S_ii` rebuilt by quadrature came out at 0.3333
            // against an analytic 1.0 — silently, because STO-3G stops at `p`
            // where the factor is exactly one.
            let norm = shell.component_norm(*i, *j, *k);
            let (px, py, pz) = (power(dx, *i), power(dy, *j), power(dz, *k));
            cart_values[index] = px * py * pz * radial * norm;

            // Applied to each gradient component separately rather than folded
            // into `angular`: folding scales the value and not the derivative,
            // which the finite-difference test would catch — but only for `l ≥ 2`.
            let base = index * 3;
            cart_gradients[base] =
                derivative_component(dx, *i, px, radial, radial_slope) * py * pz * norm;
            cart_gradients[base + 1] =
                derivative_component(dy, *j, py, radial, radial_slope) * px * pz * norm;
            cart_gradients[base + 2] =
                derivative_component(dz, *k, pz, radial, radial_slope) * px * py * norm;
        }
    } else {
        for (index, (i, j, k)) in components.iter().enumerate() {
            cart_values[index] = power(dx, *i)
                * power(dy, *j)
                * power(dz, *k)
                * radial
                * shell.component_norm(*i, *j, *k);
        }
    }

    if shell.pure {
        // The gradient is linear in the AO, so the *same* matrix applies to each
        // of its three components — the one piece of good news in this change.
        let transform = shell.transform();
        for (p, value) in values.iter_mut().take(count).enumerate() {
            *value = (0..ncart)
                .map(|a| transform[a * count + p] * cart_values[a])
                .sum();
        }
        if let Some(gradients) = gradients {
            for p in 0..count {
                for axis in 0..3 {
                    gradients[p * 3 + axis] = (0..ncart)
                        .map(|a| transform[a * count + p] * cart_gradients[a * 3 + axis])
                        .sum();
                }
            }
        }
    } else {
        values[..count].copy_from_slice(&cart_values[..count]);
        if let Some(gradients) = gradients {
            gradients[..count * 3].copy_from_slice(&cart_gradients[..count * 3]);
        }
    }
    count
}

/// Where each Cartesian pair sits in a packed symmetric Hessian.
///
/// `HESSIAN_INDEX[a][b]` is the slot for `∂²/∂r_a∂r_b`, in the order
/// `xx, xy, xz, yy, yz, zz`. A table rather than arithmetic, because the index
/// formula for a packed upper triangle is the kind that is right for `(0, 1)`
/// and wrong for `(2, 1)` — and a Hessian that is subtly asymmetric produces a
/// gradient that is subtly wrong.
pub const HESSIAN_INDEX: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// Second derivatives of every basis function at every point.
///
/// Returned as `(p * nbf + mu) * 6 + component`, packed by [`HESSIAN_INDEX`].
///
/// # Why this is a separate pass rather than a third flag on [`evaluate`]
///
/// [`evaluate`] runs once per geometry and its output is reused across every SCF
/// iteration, so it is the hot path and its parallel chunking is written for
/// values and gradients. Hessians are wanted only by a GGA *gradient* — once per
/// geometry, against an SCF's worth of energy evaluations — so threading a third
/// optional table through that loop would complicate the common case to serve
/// the rare one.
///
/// # Errors
/// Returns [`qemicore_common::QError::MemoryExceeded`] if the table does not fit
/// the budget, and [`qemicore_common::QError::Cancelled`] on cancellation.
pub fn hessians(ctx: &Ctx, basis: &BasisSet, points: &[Point]) -> Result<Vec<f64>> {
    let nbf = basis.n_functions();
    // The table's own size, from the function a planner prices it with.
    let Some(bytes) = u64::try_from(nbf)
        .ok()
        .zip(u64::try_from(points.len()).ok())
        .and_then(|(n, count)| workspace::hessian_retained(n, count))
    else {
        return Err(qemicore_common::QError::InvalidInput {
            field: "grid".into(),
            message: format!(
                "the basis Hessian table for {} points × {nbf} functions overflows \
                 a size computation",
                points.len()
            ),
        });
    };
    ctx.memory().check(bytes)?;

    let mut out = vec![0.0; points.len() * nbf * 6];
    // One task per chunk, each writing only its own slice. No accumulation, so
    // the output is byte-identical at any thread count.
    out.par_chunks_mut(POINT_CHUNK * nbf * 6)
        .enumerate()
        .try_for_each(|(index, chunk)| -> Result<()> {
            ctx.check_cancelled()?;
            let start = index * POINT_CHUNK;
            for (offset, point) in points[start..start + chunk.len() / (nbf * 6)]
                .iter()
                .enumerate()
            {
                let mut mu = 0;
                for shell in &basis.shells {
                    mu += hessian_shell(shell, *point, &mut chunk[(offset * nbf + mu) * 6..]);
                }
            }
            Ok(())
        })?;
    Ok(out)
}

/// Second derivatives of one shell's functions at one point.
///
/// # The algebra
///
/// A Cartesian component is `φ = N · x^i y^j z^k · R(r²)`, with the radial
/// factors
///
/// ```text
/// R   = Σ c e^{-a r²}
/// R₁  = Σ c (-2a) e^{-a r²}       so  ∂R/∂x = x R₁
/// R₂  = Σ c (4a²) e^{-a r²}       so  ∂R₁/∂x = x R₂
/// ```
///
/// which give, writing `f = x^i` and `f' = i x^{i-1}`,
///
/// ```text
/// ∂²φ/∂x²  = N g h [ f'' R + 2 f' x R₁ + f R₁ + f x² R₂ ]
/// ∂²φ/∂x∂y = N h   [ g' (f' R + f x R₁) + g y (f' R₁ + f x R₂) ]
/// ```
///
/// `R₁` appears twice in the diagonal case: once as `2 f' x R₁`, from
/// differentiating the polynomial against the radial factor, and once as
/// `f R₁`, from differentiating `x R₁` itself. Both were mutation-tested —
/// dropping either fails the finite-difference comparison, but at different
/// angular momenta.
///
/// Dropping `2 f' x R₁` first fails at **`p`**: it carries `f'`, which is zero
/// for an `s` function, so an `s`-only fixture would pass a Hessian missing it
/// entirely. Dropping `f R₁` fails at `s`, immediately. That asymmetry is why
/// the test spans `s`, `p` and `d` rather than starting with the simplest case
/// and stopping.
fn hessian_shell(shell: &Shell, point: Point, out: &mut [f64]) -> usize {
    const MAX_CART: usize = 28;

    let (dx, dy, dz) = (
        point.x - shell.center.x,
        point.y - shell.center.y,
        point.z - shell.center.z,
    );
    let r2 = dz.mul_add(dz, dx.mul_add(dx, dy * dy));

    let (mut radial, mut r1, mut r2_factor) = (0.0, 0.0, 0.0);
    for (exponent, coefficient) in shell.exponents.iter().zip(shell.coefficients.iter()) {
        let term = coefficient * (-exponent * r2).exp();
        radial += term;
        r1 -= 2.0 * exponent * term;
        r2_factor += 4.0 * exponent * exponent * term;
    }

    let components = ordering::cartesian_components(shell.l);
    let ncart = components.len();
    let count = shell.size();
    let mut cart = [0.0_f64; MAX_CART * 6];

    let displacement = [dx, dy, dz];
    for (index, (i, j, k)) in components.iter().enumerate() {
        let norm = shell.component_norm(*i, *j, *k);
        let powers = [*i, *j, *k];
        let value = [power(dx, *i), power(dy, *j), power(dz, *k)];
        // `f'` per axis, as a bare polynomial factor.
        let slope = [first(dx, *i), first(dy, *j), first(dz, *k)];

        for a in 0..3 {
            // The product of the two axes that are *not* `a`.
            let others_a: f64 = (0..3).filter(|&x| x != a).map(|x| value[x]).product();

            // Diagonal.
            let second = if powers[a] >= 2 {
                f64::from(powers[a])
                    * f64::from(powers[a] - 1)
                    * power(displacement[a], powers[a] - 2)
            } else {
                0.0
            };
            let diagonal = second * radial
                + 2.0 * slope[a] * displacement[a] * r1
                + value[a] * r1
                + value[a] * displacement[a] * displacement[a] * r2_factor;
            cart[index * 6 + HESSIAN_INDEX[a][a]] = diagonal * others_a * norm;

            // Off-diagonal, each pair once.
            for b in (a + 1)..3 {
                let others: f64 = (0..3)
                    .filter(|&x| x != a && x != b)
                    .map(|x| value[x])
                    .product();
                let inner = slope[a] * radial + value[a] * displacement[a] * r1;
                let inner_radial = slope[a] * r1 + value[a] * displacement[a] * r2_factor;
                let mixed = slope[b] * inner + value[b] * displacement[b] * inner_radial;
                cart[index * 6 + HESSIAN_INDEX[a][b]] = mixed * others * norm;
            }
        }
    }

    if shell.pure {
        // The Hessian is linear in the AO, so the same transform applies to each
        // of its six components — as it does to the three gradient ones.
        let transform = shell.transform();
        for p in 0..count {
            for component in 0..6 {
                out[p * 6 + component] = (0..ncart)
                    .map(|a| transform[a * count + p] * cart[a * 6 + component])
                    .sum();
            }
        }
    } else {
        out[..count * 6].copy_from_slice(&cart[..count * 6]);
    }
    count
}

/// `n x^{n-1}`, the derivative of the polynomial factor.
fn first(x: f64, n: u32) -> f64 {
    if n == 0 {
        0.0
    } else {
        f64::from(n) * power(x, n - 1)
    }
}

/// `d/dx [x^n R(r²)]`, given `R` and `radial_slope = dR/dx / x`.
fn derivative_component(x: f64, n: u32, x_to_n: f64, radial: f64, radial_slope: f64) -> f64 {
    let polynomial = if n == 0 {
        0.0
    } else {
        f64::from(n) * power(x, n - 1) * radial
    };
    polynomial + x_to_n * x * radial_slope
}

/// `x^n` for the small non-negative `n` a shell can have.
fn power(x: f64, n: u32) -> f64 {
    let mut out = 1.0;
    for _ in 0..n {
        out *= x;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{GridSettings, MolecularGrid};
    use qemicore_common::ctx::Ctx;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    use qemicore_mol::{Atom, Molecule};

    /// **Basis Hessians against a finite difference of the gradients.**
    ///
    /// The oracle is `evaluate`'s gradient table — already validated against a
    /// finite difference of the *values* — displaced. Two independent routes to
    /// the same quantity, one derivative apart.
    ///
    /// Covers `s`, `p` and `d`, Cartesian and spherical, and a contraction. The
    /// `s` case would pass for a Hessian missing every polynomial term, since
    /// `f' = f'' = 0` there; `d` is where the algebra is fully exercised.
    #[test]
    fn the_hessians_match_a_finite_difference_of_the_gradients() {
        const H: f64 = 1e-5;
        let ctx = Ctx::new();

        let shells = [
            (
                "s",
                Shell::new(0, vec![1.3], &[1.0], Point::bohr(0.1, -0.2, 0.3), 0).expect("s"),
            ),
            (
                "p",
                Shell::new(1, vec![0.9], &[1.0], Point::bohr(0.1, -0.2, 0.3), 0).expect("p"),
            ),
            (
                "d",
                Shell::new(2, vec![0.7], &[1.0], Point::bohr(0.1, -0.2, 0.3), 0).expect("d"),
            ),
            (
                "pure d",
                Shell::new_pure(2, vec![0.7], &[1.0], Point::bohr(0.1, -0.2, 0.3), 0)
                    .expect("pure d"),
            ),
            (
                "contracted p",
                Shell::new(
                    1,
                    vec![2.4, 0.5],
                    &[0.4, 0.7],
                    Point::bohr(0.1, -0.2, 0.3),
                    0,
                )
                .expect("contracted"),
            ),
        ];

        // Off-centre and off-axis: a point on an axis zeroes several mixed
        // terms and would hide an index mix-up in the packed Hessian.
        let at = Point::bohr(0.63, 0.41, -0.27);
        let shifted = |axis: usize, delta: f64| {
            let mut moved = at;
            match axis {
                0 => moved.x += delta,
                1 => moved.y += delta,
                _ => moved.z += delta,
            }
            moved
        };

        for (label, shell) in &shells {
            let basis = BasisSet {
                shells: vec![shell.clone()],
                name: "hessian probe".to_string(),
            };
            let nbf = basis.n_functions();
            let analytic = hessians(&ctx, &basis, &[at]).expect("hessians");

            for a in 0..3 {
                let plus = evaluate(&ctx, &basis, &[shifted(a, H)], true).expect("plus");
                let minus = evaluate(&ctx, &basis, &[shifted(a, -H)], true).expect("minus");
                let (gp, gm) = (
                    plus.gradients.as_ref().expect("gradients"),
                    minus.gradients.as_ref().expect("gradients"),
                );
                for mu in 0..nbf {
                    for b in 0..3 {
                        let numerical = (gp[mu * 3 + b] - gm[mu * 3 + b]) / (2.0 * H);
                        let got = analytic[mu * 6 + HESSIAN_INDEX[a][b]];
                        assert!(
                            (got - numerical).abs() < 2e-6,
                            "{label} function {mu} ∂²/∂{a}∂{b}: analytic {got:.10e} vs \
                             finite difference {numerical:.10e}"
                        );
                    }
                }
            }
        }
    }

    /// The packed Hessian is symmetric, which is what the index table encodes.
    ///
    /// `HESSIAN_INDEX[a][b] == HESSIAN_INDEX[b][a]`, so this is a statement about
    /// the table rather than the arithmetic — and it is the statement that makes
    /// reading `∂²/∂y∂x` out of a slot filled by `∂²/∂x∂y` correct.
    #[test]
    fn the_hessian_index_table_is_symmetric_and_complete() {
        let mut seen = [false; 6];
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(HESSIAN_INDEX[a][b], HESSIAN_INDEX[b][a]);
                seen[HESSIAN_INDEX[a][b]] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "the six slots must all be reachable"
        );
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// The test that settles both the grid and the AO ordering at once.
    ///
    /// `S_μν = ∫ φ_μ φ_ν` has an analytic form, and the integral engine already
    /// computes it — verified independently, against published values. Rebuilding
    /// the same matrix by quadrature exercises the radial rule, the spherical
    /// rule, the Becke partition, the basis evaluation and the AO ordering
    /// together, and compares the result against something that shares none of
    /// that code.
    ///
    /// A permuted ordering would show up here as an off-diagonal mismatch, which
    /// no amount of SCF convergence would have revealed.
    #[test]
    fn the_numerical_overlap_matrix_matches_the_analytic_one() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let analytic = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("analytic overlap");

        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).expect("grid");
        let evaluated = evaluate(&Ctx::new(), &basis, &grid.points, false).expect("evaluate");
        let nbf = basis.n_functions();

        let mut worst = 0.0_f64;
        for mu in 0..nbf {
            for nu in 0..nbf {
                let mut acc = 0.0;
                for p in 0..grid.len() {
                    let row = evaluated.row(p);
                    acc += grid.weights[p] * row[mu] * row[nu];
                }
                worst = worst.max((acc - analytic.get(mu, nu)).abs());
            }
        }
        // `1e-7`, not tighter, and the reason is already documented: STO-3G's
        // hydrogen `1s` has an exponent of 0.168, which is the diffuse-function
        // case the grid handles least well (see `grid::tests`). The bound is set
        // by the basis, not by this code.
        assert!(
            worst < 1e-7,
            "the numerical overlap differs from the analytic one by {worst:e}"
        );
    }

    /// Gradients must be the derivatives of the values, checked by finite
    /// differences at points chosen to exercise every Cartesian component.
    #[test]
    fn gradients_match_finite_differences() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let nbf = basis.n_functions();

        let probes = [
            Point::bohr(0.3, -0.7, 1.1),
            Point::bohr(-1.4, 0.2, 0.6),
            Point::bohr(0.05, 0.05, -0.05),
        ];
        let step = 1e-5;

        for probe in probes {
            let analytic = evaluate(&Ctx::new(), &basis, &[probe], true).expect("evaluate");
            for axis in 0..3 {
                let shift = |sign: f64| {
                    let mut p = probe;
                    match axis {
                        0 => p.x += sign * step,
                        1 => p.y += sign * step,
                        _ => p.z += sign * step,
                    }
                    evaluate(&Ctx::new(), &basis, &[p], false).expect("evaluate")
                };
                let plus = shift(1.0);
                let minus = shift(-1.0);
                for mu in 0..nbf {
                    let numeric = (plus.row(0)[mu] - minus.row(0)[mu]) / (2.0 * step);
                    let got = analytic.gradient(0, mu)[axis];
                    assert!(
                        (got - numeric).abs() < 1e-6 * numeric.abs().max(1.0),
                        "function {mu}, axis {axis}: analytic {got:.10}, \
                         finite difference {numeric:.10}"
                    );
                }
            }
        }
    }

    /// A basis function is centred where its shell is, so its value there must
    /// be nonzero for an s function and zero for every higher component.
    #[test]
    fn values_at_a_centre_follow_the_angular_momentum() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let evaluated =
            evaluate(&Ctx::new(), &basis, &[mol.atoms[0].position], false).expect("evaluate");

        let mut mu = 0;
        for shell in &basis.shells {
            for index in 0..shell.size() {
                let value = evaluated.row(0)[mu + index];
                let on_this_center = (shell.center.x - mol.atoms[0].position.x).abs() < 1e-12
                    && (shell.center.y - mol.atoms[0].position.y).abs() < 1e-12
                    && (shell.center.z - mol.atoms[0].position.z).abs() < 1e-12;
                if on_this_center && shell.l > 0 {
                    assert!(
                        value.abs() < 1e-14,
                        "a p function is {value} at its own centre"
                    );
                }
            }
            mu += shell.size();
        }
    }

    #[test]
    fn requesting_no_gradients_produces_none() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let evaluated =
            evaluate(&Ctx::new(), &basis, &[Point::bohr(0.1, 0.2, 0.3)], false).expect("evaluate");
        assert!(evaluated.gradients.is_none());
        assert!(evaluated.gradient(0, 0).iter().all(|v| *v == 0.0));
    }

    /// The overlap oracle again, this time with a `d` shell.
    ///
    /// The existing test uses STO-3G water, where every `component_norm` is
    /// exactly one — so it passes whether or not the normalization is applied,
    /// and it did. `d_xy`, `d_xz` and `d_yz` carry a `sqrt(3)` that the diagonal
    /// components do not, and without it their self-overlap comes out at
    /// `1/3`. The basis here is hand-built precisely because no vendored basis
    /// in the repository reaches `l = 2` yet.
    #[test]
    fn the_numerical_overlap_matches_the_analytic_one_for_d_functions() {
        numerical_overlap_matches_analytic(false);
    }

    /// **The same oracle, for pure `d` functions.**
    ///
    /// Two independent implementations of the transform have to agree: the
    /// integral engine contracts a Cartesian block with `Tᵀ … T`, while this
    /// path contracts grid-evaluated AO *values* with the same `T`. They share
    /// only `ordering::cart_to_pure`, so a disagreement means one of the two
    /// applied it wrongly — which is exactly the failure mode of having the
    /// convention live in two places.
    ///
    /// Neither `Tᵀ S T = I` nor a golden energy can see that: the first tests
    /// the matrix alone, the second is invariant to any recombination inside the
    /// correct span.
    #[test]
    fn the_numerical_overlap_matches_the_analytic_one_for_pure_d_functions() {
        numerical_overlap_matches_analytic(true);
    }

    fn numerical_overlap_matches_analytic(pure: bool) {
        use qemicore_basis::Shell;

        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He"),
                Atom::new("He", Point::bohr(0.0, 0.0, 1.9)).expect("He"),
            ],
            0,
            1,
        )
        .expect("molecule");

        // One s and one d shell per centre, moderately tight so the grid can
        // integrate them well.
        let mut shells = Vec::new();
        for (index, atom) in mol.atoms.iter().enumerate() {
            for l in [0_u32, 2] {
                let build = if pure && l >= 2 {
                    Shell::new_pure
                } else {
                    Shell::new
                };
                shells.push(
                    build(l, vec![1.1, 0.35], &[0.6, 0.5], atom.position, index).expect("shell"),
                );
            }
        }
        let basis = BasisSet {
            shells,
            name: "s+d probe".to_string(),
        };

        let analytic = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("analytic overlap");

        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).expect("grid");
        let evaluated = evaluate(&Ctx::new(), &basis, &grid.points, false).expect("evaluate");
        let nbf = basis.n_functions();

        let mut worst = 0.0_f64;
        for mu in 0..nbf {
            for nu in 0..nbf {
                let mut acc = 0.0;
                for p in 0..grid.len() {
                    let row = evaluated.row(p);
                    acc += grid.weights[p] * row[mu] * row[nu];
                }
                worst = worst.max((acc - analytic.get(mu, nu)).abs());
            }
        }
        // Measured at 2.4e-7 with the normalization applied, and 0.667 on the
        // `d_xy` diagonal without it — five orders apart, so the bound is not
        // delicate.
        assert!(
            worst < 1e-5,
            "the numerical overlap differs from the analytic one by {worst:e}"
        );
    }

    /// The table is admitted through the memory budget, not around it.
    ///
    /// This was the largest allocation a DFT run makes and the one that escaped
    /// the contract entirely: under `--memory-gib 1` every ERI array was
    /// admitted through the budget and then this table — bigger than all of
    /// them on a real grid — was allocated unchecked. A budget the table does
    /// not fit must refuse before allocating.
    #[test]
    fn the_table_is_refused_by_a_budget_it_does_not_fit() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::medium()).expect("grid");

        // Water/medium is ~30k points × 7 functions ≈ 1.7 MB of values: over a
        // 1 MiB budget without being over every budget.
        let starved = Ctx::new().with_memory_limit(1 << 20);
        let error = evaluate(&starved, &basis, &grid.points, false)
            .expect_err("a table bigger than the budget must be refused");
        assert_eq!(error.code(), "MEM_EXCEEDED");

        // And the same table under a real budget is admitted — the check is a
        // gate, not a ban.
        evaluate(
            &Ctx::new().with_memory_limit(1 << 30),
            &basis,
            &grid.points,
            false,
        )
        .expect("the table fits a 1 GiB budget");
    }

    /// A cancelled run does not build the table.
    ///
    /// The build is the longest stretch of serial work before the first SCF
    /// iteration, and it used to be uncancellable: a GUI's cancel landed only
    /// after tens of thousands of points had been evaluated.
    #[test]
    fn a_cancelled_run_does_not_build_the_table() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::coarse()).expect("grid");

        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = evaluate(&ctx, &basis, &grid.points, false)
            .expect_err("a cancelled run must not build");
        assert_eq!(error.code(), "CANCELLED");
    }
}
