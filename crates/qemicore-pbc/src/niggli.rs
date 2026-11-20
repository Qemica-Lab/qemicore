//! Native Niggli reduction of a three-dimensional lattice, without a motif.
//!
//! The eight metric transformations follow the Krivy–Gruber algorithm with
//! tolerance comparisons described by Grosse-Kunstleve, Sauter and Adams;
//! an accessible mathematical specification is
//! <https://atztogo.github.io/niggli/>. No external implementation is called.
//! Unlike primitive reduction, this changes only the basis of the same lattice.
//! It does not select a crystallographic conventional cell, origin, space group
//! or Wyckoff labels. At metric boundaries the Cartesian basis is not unique.

use crate::{Lattice, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub mod crystal;

/// Identity of the bounded native metric-reduction convention.
pub const METHOD: &str = "native-niggli-lattice/1";

type Matrix = [[i64; 3]; 3];
const IDENTITY: Matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const MAX_ENTRY: i64 = 67_108_864;

/// Explicit dimensionless metric tolerance and transformation-work ceiling.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Comparisons use this times the input volume raised to power 2/3, in Bohr².
    /// Allowed range is `1e-14..=1e-6`; this is not a site-distance tolerance.
    pub relative_tolerance: f64,
    /// Maximum number of nonidentity elementary basis transformations.
    /// A reduced input succeeds with zero work even when this is zero.
    pub max_steps: usize,
}

/// Reduced lattice and its exact integer relation to the input basis.
#[derive(Debug, Clone, Copy)]
pub struct Reduction {
    /// Reduced ordered Cartesian vectors, retaining the input handedness.
    pub lattice: Lattice,
    /// Integer rows U with `new[i] = sum_j U[i][j] old[j]` and determinant +1.
    pub transform: [[i64; 3]; 3],
    /// Number of applied nonidentity elementary transformations.
    pub steps: usize,
    /// Absolute tolerance used for squared-length/dot-product comparisons.
    pub metric_tolerance_bohr2: f64,
    /// Measured relative volume discrepancy; not an outward-rounded error bound.
    pub relative_volume_residual: f64,
}

/// Reduce a lattice using proper integer basis changes and fixed-order arithmetic.
///
/// Every transformed vector is reconstructed from the original basis, not from
/// the preceding floating-point vectors. The result neither rotates the body
/// frame nor fits/averages the metric. All work uses fixed-size stack storage.
/// The input must already be primitive if a primitive reduced cell is desired.
///
/// # Errors
/// Refuses invalid tolerance, exhausted work, transformation entries exceeding
/// 2^26, unrepresentable intermediate lattices, relative volume loss above 1e-8,
/// and cancellation. No partially reduced lattice is returned.
pub fn run(ctx: &Ctx, lattice: &Lattice, settings: Settings) -> Result<Reduction> {
    ctx.check_cancelled()?;
    if !settings.relative_tolerance.is_finite()
        || !(1e-14..=1e-6).contains(&settings.relative_tolerance)
    {
        return Err(invalid(
            "niggli.relative_tolerance",
            "expected 1e-14..=1e-6",
        ));
    }
    let scale = lattice.volume_bohr3().cbrt();
    let tolerance = settings.relative_tolerance * scale * scale;
    let mut state = State {
        original: *lattice,
        lattice: *lattice,
        transform: IDENTITY,
        steps: 0,
        max_steps: settings.max_steps,
    };
    loop {
        ctx.check_cancelled()?;
        let [a, b, _, x, y, _] = metric(&state.lattice);
        if greater(a, b, tolerance)
            || (equal(a, b, tolerance) && greater(x.abs(), y.abs(), tolerance))
        {
            state.apply(ctx, [[0, -1, 0], [-1, 0, 0], [0, 0, -1]])?;
        }
        let [_, b, c, _, y, z] = metric(&state.lattice);
        if greater(b, c, tolerance)
            || (equal(b, c, tolerance) && greater(y.abs(), z.abs(), tolerance))
        {
            state.apply(ctx, [[-1, 0, 0], [0, 0, -1], [0, -1, 0]])?;
            continue;
        }
        let signs = sign_transform(metric(&state.lattice), tolerance);
        if signs != IDENTITY {
            state.apply(ctx, signs)?;
        }
        if let Some(change) = shear(metric(&state.lattice), tolerance) {
            state.apply(ctx, change)?;
        } else {
            break;
        }
    }
    ctx.check_cancelled()?;
    let residual = (state.lattice.volume_bohr3() / lattice.volume_bohr3() - 1.).abs();
    if !residual.is_finite() || residual > 1e-8 {
        return Err(invalid(
            "niggli.volume",
            "basis reconstruction lost lattice volume",
        ));
    }
    Ok(Reduction {
        lattice: state.lattice,
        transform: state.transform,
        steps: state.steps,
        metric_tolerance_bohr2: tolerance,
        relative_volume_residual: residual,
    })
}

struct State {
    original: Lattice,
    lattice: Lattice,
    transform: Matrix,
    steps: usize,
    max_steps: usize,
}

impl State {
    fn apply(&mut self, ctx: &Ctx, change: Matrix) -> Result<()> {
        ctx.check_cancelled()?;
        if self.steps >= self.max_steps {
            return Err(invalid(
                "niggli.max_steps",
                "basis transformation work limit exhausted",
            ));
        }
        let transform = multiply(change, self.transform)?;
        let original = self.original.vectors_bohr();
        let vectors = transform.map(|row| {
            std::array::from_fn(|axis| {
                Length::bohr(
                    (row[0] as f64 * original[0][axis] + row[1] as f64 * original[1][axis])
                        + row[2] as f64 * original[2][axis],
                )
            })
        });
        self.lattice = Lattice::new(vectors)?;
        self.transform = transform;
        self.steps += 1;
        Ok(())
    }
}

fn multiply(a: Matrix, b: Matrix) -> Result<Matrix> {
    let mut out = [[0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let value = (0..3).fold(0_i128, |v, k| v + i128::from(a[i][k]) * i128::from(b[k][j]));
            if value.abs() > i128::from(MAX_ENTRY) {
                return Err(invalid(
                    "niggli.transform",
                    "integer basis entry exceeds 2^26",
                ));
            }
            out[i][j] = i64::try_from(value)
                .map_err(|_| invalid("niggli.transform", "integer basis entry overflow"))?;
        }
    }
    Ok(out)
}

fn metric(lattice: &Lattice) -> [f64; 6] {
    let [a, b, c] = lattice.vectors_bohr();
    [
        dot(a, a),
        dot(b, b),
        dot(c, c),
        2. * dot(b, c),
        2. * dot(a, c),
        2. * dot(a, b),
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

fn greater(a: f64, b: f64, tolerance: f64) -> bool {
    a - b > tolerance
}

fn equal(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn sign_transform(g: [f64; 6], tolerance: f64) -> Matrix {
    let angles = [g[3], g[4], g[5]].map(|v| {
        if v > tolerance {
            1
        } else if v < -tolerance {
            -1
        } else {
            0
        }
    });
    let positive = angles[0] * angles[1] * angles[2] == 1;
    // Only determinant +1 diagonals. Identity first makes reduced cells fixed
    // points even on right-angle boundaries; zeros do not constrain signs.
    for [i, j, k] in [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]] {
        let transformed = [j * k * angles[0], i * k * angles[1], i * j * angles[2]];
        if transformed
            .iter()
            .all(|&v| if positive { v > 0 } else { v <= 0 })
        {
            return [[i.into(), 0, 0], [0, j.into(), 0], [0, 0, k.into()]];
        }
    }
    // The product of nonzero signs is invariant under a proper sign change;
    // all 27 sign triples admit exactly the requested positive/nonpositive form.
    unreachable!("proper sign normalization exists for every metric sign triple")
}

fn shear([a, b, _, x, y, z]: [f64; 6], tolerance: f64) -> Option<Matrix> {
    let sign = |v: f64| if v > 0. { 1 } else { -1 };
    if greater(x.abs(), b, tolerance)
        || (equal(x, b, tolerance) && greater(z, 2. * y, tolerance))
        || (equal(x, -b, tolerance) && z < -tolerance)
    {
        Some([[1, 0, 0], [0, 1, 0], [0, -sign(x), 1]])
    } else if greater(y.abs(), a, tolerance)
        || (equal(y, a, tolerance) && greater(z, 2. * x, tolerance))
        || (equal(y, -a, tolerance) && z < -tolerance)
    {
        Some([[1, 0, 0], [0, 1, 0], [-sign(y), 0, 1]])
    } else if greater(z.abs(), a, tolerance)
        || (equal(z, a, tolerance) && greater(y, 2. * x, tolerance))
        || (equal(z, -a, tolerance) && y < -tolerance)
    {
        Some([[1, 0, 0], [-sign(z), 1, 0], [0, 0, 1]])
    } else {
        let body = ((a + b) + x) + y + z;
        if body < -tolerance || (body.abs() <= tolerance && 2. * (a + y) + z > tolerance) {
            Some([[1, 0, 0], [0, 1, 0], [1, 1, 1]])
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IDENTITY, MAX_ENTRY, multiply};

    #[test]
    fn integer_composition_accepts_the_ceiling_and_refuses_either_overflow_sign() {
        for sign in [-1, 1] {
            let mut matrix = IDENTITY;
            matrix[0][1] = sign * MAX_ENTRY;
            assert_eq!(multiply(IDENTITY, matrix).unwrap(), matrix);
            let mut shear = IDENTITY;
            shear[0][1] = sign;
            assert!(multiply(shear, matrix).is_err());
            shear[0][1] = -sign;
            assert_eq!(
                multiply(shear, matrix).unwrap()[0][1],
                sign * (MAX_ENTRY - 1)
            );
        }
    }
}
