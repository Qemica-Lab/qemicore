//! Orbital rotations: a unitary of the orbitals as Givens rotations of
//! neighbours, each applied to the strings of one spin.
//!
//! `R(U)` is a representation of the unitary group, `R(U V) = R(U) R(V)`,
//! so a factorisation of `U` is a factorisation of `R(U)`. Rotations of
//! rows `i − 1` and `i` zero `U` below its diagonal column by column, from
//! the bottom of each column up:
//!
//! ```text
//! W_n ⋯ W_1 U = D,        U = W_1† ⋯ W_n† D,
//! ```
//!
//! with `D` diagonal and unitary, since a triangular unitary matrix is
//! diagonal. `R(D)` multiplies a determinant by the product of the phases of
//! its occupied orbitals, and `R(W†)` for `W† = [[c, −s̄], [s, c̄]]` on
//! orbitals `p, p + 1` acts on the pair of strings that hold exactly one of
//! the two, `|p⟩` and `|p + 1⟩`, as that 2 × 2 matrix; strings that hold
//! both or neither are unchanged because its determinant is one. No sign
//! enters: in a string the operators of neighbouring orbitals are
//! neighbours. This is the decomposition of Reck et al. and of Kivlichan et
//! al. in its triangular order; no optimisation of depth is attempted,
//! because nothing here is a circuit.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::direct::shared::{SectorSpace, Spin};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::{GRAIN, invalid};

/// Largest element of `U†U − 1` a rotation accepts.
pub const UNITARITY_TOLERANCE: f64 = 1e-10;

/// Which spins an operation acts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spins {
    /// The α orbitals only.
    Alpha,
    /// The β orbitals only.
    Beta,
    /// Both, with the same matrix.
    Both,
}

/// One rotation of orbitals `orbital` and `orbital + 1`: the matrix
/// `[[c, −s̄], [s, c̄]]`.
#[derive(Debug, Clone, Copy)]
struct Step {
    orbital: usize,
    c: Complex,
    s: Complex,
}

/// `U = G_1 ⋯ G_n D`: the phases of `D` and the rotations in the order
/// they were found.
struct Factors {
    phases: Vec<Complex>,
    steps: Vec<Step>,
}

fn factorise(u: &Matrix<Complex>, m: usize) -> Result<Factors> {
    if u.rows() != m || u.cols() != m {
        return Err(invalid(
            "rotation",
            format!(
                "the matrix is {} × {} and the space has {m} orbitals",
                u.rows(),
                u.cols()
            ),
        ));
    }
    // Row-major working copy, and the unitarity of what was handed in.
    let mut a: Vec<Complex> = Vec::with_capacity(m * m);
    for i in 0..m {
        for j in 0..m {
            let z = u.get(i, j);
            if !(z.re.is_finite() && z.im.is_finite()) {
                return Err(invalid("rotation", "an element is not finite".into()));
            }
            a.push(z);
        }
    }
    for i in 0..m {
        for j in 0..m {
            let mut acc = Complex::ZERO;
            for k in 0..m {
                acc += a[k * m + i].conj() * a[k * m + j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            let defect = (acc.re - expected).abs().max(acc.im.abs());
            if defect > UNITARITY_TOLERANCE {
                return Err(invalid(
                    "rotation",
                    format!(
                        "the matrix is not unitary: element ({i}, {j}) of U†U is off by \
                         {defect:e}, more than {UNITARITY_TOLERANCE:e}"
                    ),
                ));
            }
        }
    }
    let mut steps = Vec::new();
    for j in 0..m.saturating_sub(1) {
        for i in (j + 1..m).rev() {
            let (above, below) = (a[(i - 1) * m + j], a[i * m + j]);
            if below.re == 0.0 && below.im == 0.0 {
                continue;
            }
            let r = (above.norm_sqr() + below.norm_sqr()).sqrt();
            let (c, s) = (above.scale(1.0 / r), below.scale(1.0 / r));
            for k in 0..m {
                let (x, y) = (a[(i - 1) * m + k], a[i * m + k]);
                a[(i - 1) * m + k] = c.conj() * x + s.conj() * y;
                a[i * m + k] = c * y - s * x;
            }
            steps.push(Step {
                orbital: i - 1,
                c,
                s,
            });
        }
    }
    let phases = (0..m)
        .map(|p| {
            let z = a[p * m + p];
            z.scale(1.0 / z.abs())
        })
        .collect();
    Ok(Factors { phases, steps })
}

/// Two distinct rows of a row-major array, `first < second`.
fn rows(values: &mut [f64], first: usize, second: usize, width: usize) -> (&mut [f64], &mut [f64]) {
    let (head, tail) = values.split_at_mut(second * width);
    (&mut head[first * width..][..width], &mut tail[..width])
}

/// `(x, y) ← g (x, y)` on four real slices holding two complex ones.
fn mix(g: &[Complex; 4], xr: &mut [f64], xi: &mut [f64], yr: &mut [f64], yi: &mut [f64]) {
    let update = |((xr, xi), (yr, yi)): ((&mut f64, &mut f64), (&mut f64, &mut f64))| {
        let (x, y) = (Complex::new(*xr, *xi), Complex::new(*yr, *yi));
        let (nx, ny) = (g[0] * x + g[1] * y, g[2] * x + g[3] * y);
        (*xr, *xi, *yr, *yi) = (nx.re, nx.im, ny.re, ny.im);
    };
    if xr.len() >= 2 * GRAIN {
        xr.par_iter_mut()
            .zip(xi.par_iter_mut())
            .zip(yr.par_iter_mut().zip(yi.par_iter_mut()))
            .with_min_len(GRAIN)
            .for_each(update);
    } else {
        xr.iter_mut()
            .zip(xi.iter_mut())
            .zip(yr.iter_mut().zip(yi.iter_mut()))
            .for_each(update);
    }
}

/// The pairs of addresses a rotation of orbitals `p, p + 1` mixes: the
/// string with `p` occupied and `p + 1` empty, then its partner.
fn pairs(masks: &[u32], p: usize) -> Vec<(usize, usize)> {
    masks
        .iter()
        .enumerate()
        .filter(|&(_, &mask)| mask >> p & 0b11 == 0b01)
        .map(|(index, &mask)| (index, SectorSpace::address(mask ^ (0b11 << p))))
        .collect()
}

fn apply_step(space: &SectorSpace, re: &mut [f64], im: &mut [f64], spin: Spin, step: &Step) {
    let g = [step.c, -step.s.conj(), step.s, step.c.conj()];
    let nb = space.strings(Spin::Beta).len();
    let mixed = pairs(space.strings(spin), step.orbital);
    match spin {
        Spin::Alpha => {
            for &(first, second) in &mixed {
                let (xr, yr) = rows(re, first, second, nb);
                let (xi, yi) = rows(im, first, second, nb);
                mix(&g, xr, xi, yr, yi);
            }
        }
        Spin::Beta => {
            re.par_chunks_mut(nb)
                .zip(im.par_chunks_mut(nb))
                .for_each(|(row_re, row_im)| {
                    for &(first, second) in &mixed {
                        let (x, y) = (
                            Complex::new(row_re[first], row_im[first]),
                            Complex::new(row_re[second], row_im[second]),
                        );
                        let (nx, ny) = (g[0] * x + g[1] * y, g[2] * x + g[3] * y);
                        (row_re[first], row_im[first]) = (nx.re, nx.im);
                        (row_re[second], row_im[second]) = (ny.re, ny.im);
                    }
                });
        }
    }
}

/// The phase `R(D)` gives every string: the product over its orbitals.
fn string_phases(masks: &[u32], phases: &[Complex]) -> Vec<Complex> {
    masks
        .iter()
        .map(|&mask| {
            let mut bits = mask;
            let mut acc = Complex::ONE;
            while bits != 0 {
                acc = acc * phases[bits.trailing_zeros() as usize];
                bits &= bits - 1;
            }
            acc
        })
        .collect()
}

fn apply_phases(
    space: &SectorSpace,
    re: &mut [f64],
    im: &mut [f64],
    spin: Spin,
    phases: &[Complex],
) {
    if phases.iter().all(|z| z.re - 1.0 == 0.0 && z.im == 0.0) {
        return;
    }
    let nb = space.strings(Spin::Beta).len();
    let factors = string_phases(space.strings(spin), phases);
    re.par_chunks_mut(nb)
        .zip(im.par_chunks_mut(nb))
        .enumerate()
        .for_each(|(ia, (row_re, row_im))| {
            for (ib, (x, y)) in row_re.iter_mut().zip(row_im.iter_mut()).enumerate() {
                let factor = match spin {
                    Spin::Alpha => factors[ia],
                    Spin::Beta => factors[ib],
                };
                let z = factor * Complex::new(*x, *y);
                (*x, *y) = (z.re, z.im);
            }
        });
}

/// Apply `R(U)` to the vector `(re, im)`; the rotations applied per spin.
pub(super) fn rotate(
    ctx: &Ctx,
    space: &SectorSpace,
    re: &mut [f64],
    im: &mut [f64],
    spins: Spins,
    u: &Matrix<Complex>,
) -> Result<usize> {
    ctx.check_cancelled()?;
    let factors = factorise(u, space.orbitals())?;
    let chosen: &[Spin] = match spins {
        Spins::Alpha => &[Spin::Alpha],
        Spins::Beta => &[Spin::Beta],
        Spins::Both => &[Spin::Alpha, Spin::Beta],
    };
    for &spin in chosen {
        apply_phases(space, re, im, spin, &factors.phases);
        for step in factors.steps.iter().rev() {
            ctx.check_cancelled()?;
            apply_step(space, re, im, spin, step);
        }
    }
    Ok(factors.steps.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The factors multiply back to the matrix: `G_1 ⋯ G_n D = U`.
    #[test]
    fn the_factors_reproduce_the_matrix() {
        let m = 4;
        // A unitary from two real rotations and a diagonal of phases.
        let mut u = Matrix::<Complex>::zeros(m, m);
        let angles: [f64; 4] = [0.3, -1.1, 0.7, 2.0];
        for (p, angle) in angles.iter().enumerate() {
            u.set(p, p, Complex::new(angle.cos(), angle.sin()));
        }
        let rotate = |u: &Matrix<Complex>, p: usize, q: usize, theta: f64| {
            let mut out = Matrix::<Complex>::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    let value = if i == p {
                        u.get(p, j).scale(theta.cos()) - u.get(q, j).scale(theta.sin())
                    } else if i == q {
                        u.get(p, j).scale(theta.sin()) + u.get(q, j).scale(theta.cos())
                    } else {
                        u.get(i, j)
                    };
                    out.set(i, j, value);
                }
            }
            out
        };
        let u = rotate(&rotate(&rotate(&u, 0, 2, 0.4), 1, 3, -0.9), 0, 3, 1.3);
        let factors = factorise(&u, m).unwrap();
        let mut product: Vec<Complex> = vec![Complex::ZERO; m * m];
        for p in 0..m {
            product[p * m + p] = factors.phases[p];
        }
        for step in factors.steps.iter().rev() {
            let (i, j) = (step.orbital, step.orbital + 1);
            for k in 0..m {
                let (x, y) = (product[i * m + k], product[j * m + k]);
                product[i * m + k] = step.c * x - step.s.conj() * y;
                product[j * m + k] = step.s * x + step.c.conj() * y;
            }
        }
        for i in 0..m {
            for j in 0..m {
                let d = product[i * m + j] - u.get(i, j);
                assert!(d.abs() < 1e-14, "({i}, {j}): {d:?}");
            }
        }
    }

    #[test]
    fn a_matrix_that_is_not_unitary_is_refused() {
        let mut u = Matrix::<Complex>::zeros(2, 2);
        u.set(0, 0, Complex::ONE);
        u.set(1, 1, Complex::real(1.0 + 1e-6));
        assert!(factorise(&u, 2).is_err());
        assert!(factorise(&u, 3).is_err());
    }
}
