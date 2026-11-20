//! Spatial third derivatives for native Gaussian GGA nuclear-Hessian assembly.
//!
//! These are basis-function derivatives, not density relaxation or a KS Hessian.
//! The ordinary value/gradient/Hessian evaluators retain their arithmetic.

use qemicore_basis::{BasisSet, Shell, ordering, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Point;
use qemicore_tensor::{dual::Real, workspace::Reservation};
use rayon::prelude::*;

/// Packed spatial derivatives: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
pub const COMPONENTS: [[usize; 3]; 10] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 2],
    [0, 1, 1],
    [0, 1, 2],
    [0, 2, 2],
    [1, 1, 1],
    [1, 1, 2],
    [1, 2, 2],
    [2, 2, 2],
];

/// Symmetric Cartesian triple to its slot in [`COMPONENTS`].
pub const INDEX: [[[usize; 3]; 3]; 3] = [
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]],
    [[1, 3, 4], [3, 6, 7], [4, 7, 8]],
    [[2, 4, 5], [4, 7, 8], [5, 8, 9]],
];

const MIB: u64 = 1 << 20;
const CHUNK_SCRATCH: u64 = 16 << 10;

/// Immutable third-derivative table whose storage stays reserved until drop.
#[derive(Debug)]
pub struct Table<'ctx> {
    values: Vec<f64>,
    functions: usize,
    points: usize,
    _memory: Reservation<'ctx>,
}

impl Table<'_> {
    /// Point-major, then AO-major, then the ten packed [`COMPONENTS`].
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Number of basis functions in their original AO order.
    pub fn functions(&self) -> usize {
        self.functions
    }

    /// Number of sampled points.
    pub fn points(&self) -> usize {
        self.points
    }

    /// One Cartesian third derivative, in inverse cubic Bohr times the AO unit.
    ///
    /// # Panics
    /// Panics if a point, function or Cartesian axis index is out of range.
    pub fn get(&self, point: usize, function: usize, axes: [usize; 3]) -> f64 {
        assert!(point < self.points && function < self.functions);
        self.values[(point * self.functions + function) * 10 + INDEX[axes[0]][axes[1]][axes[2]]]
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.third".into(),
        message: message.into(),
    }
}

fn rounded(bytes: u64) -> Result<u64> {
    bytes
        .checked_add(MIB - 1)
        .map(|n| n / MIB * MIB)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("third-derivative workspace overflow"))
}

/// Shape-only retained storage estimate, rounded to MiB; empty points cost zero.
///
/// # Errors
/// Refuses zero functions and dimensions whose table size overflows.
pub fn output_bytes(functions: usize, points: usize) -> Result<u64> {
    if functions == 0 {
        return Err(invalid("at least one basis function is required"));
    }
    let bytes = (functions as u64)
        .checked_mul(points as u64)
        .and_then(|n| n.checked_mul(80))
        .ok_or_else(|| invalid("third-derivative table overflow"))?;
    rounded(bytes)
}

fn scratch_bytes(points: usize) -> Result<u64> {
    rounded(
        (points.div_ceil(super::POINT_CHUNK) as u64)
            .checked_mul(CHUNK_SCRATCH)
            .ok_or_else(|| invalid("third-derivative scratch overflow"))?,
    )
}

/// Combined retained-table and construction-scratch admission, independent of threads.
///
/// # Errors
/// As [`output_bytes`], including overflow of the combined workspace.
pub fn workspace_bytes(functions: usize, points: usize) -> Result<u64> {
    output_bytes(functions, points)?
        .checked_add(scratch_bytes(points)?)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("third-derivative workspace overflow"))
}

/// Evaluate contracted Cartesian/pure s-through-i spatial third derivatives.
///
/// Primitive polynomial/Gaussian product rules are applied analytically, without
/// division by a coordinate, finite differences or grid weights. Centers,
/// contractions and exponents are fixed; translating the point is opposite to
/// translating a shell center. Pure functions use the existing AO transform.
/// Scratch bounds all point chunks concurrently, including pure transforms, so
/// admission and summation order do not depend on the thread count. Input
/// basis/points are caller-owned and additional to [`workspace_bytes`].
///
/// # Errors
/// Refuses malformed bases, nonfinite points/output, overflow, insufficient
/// combined memory and cancellation. No partial table is returned.
pub fn evaluate<'ctx>(ctx: &'ctx Ctx, basis: &BasisSet, points: &[Point]) -> Result<Table<'ctx>> {
    ctx.check_cancelled()?;
    let basis = GaussianBasis::new(ctx, basis)?;
    let n = basis.dimension();
    for (index, point) in points.iter().enumerate() {
        if index.is_multiple_of(super::POINT_CHUNK) {
            ctx.check_cancelled()?;
        }
        if ![point.x, point.y, point.z].iter().all(|x| x.is_finite()) {
            return Err(invalid("sample positions must be finite"));
        }
    }
    ctx.memory().check(workspace_bytes(n, points.len())?)?;
    let memory = Reservation::new(ctx, output_bytes(n, points.len())?)?;
    let _scratch = Reservation::new(ctx, scratch_bytes(points.len())?)?;
    let stage = ctx.stage("basis-third-derivatives");
    stage.check_cancelled()?;
    let mut values = vec![0.; points.len() * n * 10];
    let chunk_points = super::POINT_CHUNK.min(points.len().max(1));
    values
        .par_chunks_mut(chunk_points * n * 10)
        .enumerate()
        .try_for_each(|(chunk, output)| -> Result<()> {
            for (offset, row) in output.chunks_mut(n * 10).enumerate() {
                stage.check_cancelled()?;
                let point = points[chunk * chunk_points + offset];
                let mut mu = 0;
                for shell in basis.shells() {
                    shell_third(
                        &stage,
                        shell,
                        [point.x, point.y, point.z],
                        &mut row[mu * 10..],
                    )?;
                    mu += shell.size();
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(QError::Numeric {
                        operation: "Gaussian third derivatives".into(),
                        message: "nonfinite spatial derivative".into(),
                    });
                }
            }
            Ok(())
        })?;
    ctx.check_cancelled()?;
    Ok(Table {
        values,
        functions: n,
        points: points.len(),
        _memory: memory,
    })
}

// d^m[x^n exp(-a*x*x)] / exp(-a*x*x), m <= 3. Polynomial derivatives
// vanish before powers are evaluated, including at coordinate zero.
fn polynomial<R: Real>(x: R, n: u32, exponent: f64) -> [R; 4] {
    let mut p = [R::ZERO; 4];
    for (k, value) in p.iter_mut().enumerate() {
        let k = u32::try_from(k).expect("four derivative orders");
        if k <= n {
            let factor = (0..k).fold(1., |v, d| v * f64::from(n - d));
            *value = R::from_f64(factor) * power(x, n - k);
        }
    }
    let a = R::from_f64(exponent);
    let g1 = R::from_f64(-2.) * a * x;
    let g2 = g1 * g1 - R::from_f64(2.) * a;
    let g3 = g1 * (g1 * g1 - R::from_f64(6.) * a);
    [
        p[0],
        p[1] + p[0] * g1,
        p[2] + R::from_f64(2.) * p[1] * g1 + p[0] * g2,
        p[3] + R::from_f64(3.) * p[2] * g1 + R::from_f64(3.) * p[1] * g2 + p[0] * g3,
    ]
}

fn power<R: Real>(x: R, n: u32) -> R {
    (0..n).fold(R::ONE, |value, _| value * x)
}

fn shell_third<R: Real>(ctx: &Ctx, shell: &Shell, point: [R; 3], output: &mut [R]) -> Result<()> {
    let d = [
        point[0] - R::from_f64(shell.center.x),
        point[1] - R::from_f64(shell.center.y),
        point[2] - R::from_f64(shell.center.z),
    ];
    let r2 = d[2].mul_add(d[2], d[0].mul_add(d[0], d[1] * d[1]));
    let components = ordering::cartesian_components(shell.l);
    let mut cart = [R::ZERO; 28 * 10];
    for (primitive, (&a, &c)) in shell.exponents.iter().zip(&shell.coefficients).enumerate() {
        if primitive.is_multiple_of(64) {
            ctx.check_cancelled()?;
        }
        let radial = R::from_f64(c) * (R::from_f64(-a) * r2).exp();
        for (mu, &(i, j, k)) in components.iter().enumerate() {
            let q = [
                polynomial(d[0], i, a),
                polynomial(d[1], j, a),
                polynomial(d[2], k, a),
            ];
            let norm = R::from_f64(shell.component_norm(i, j, k));
            for (component, axes) in COMPONENTS.iter().enumerate() {
                let mut orders = [0; 3];
                for &axis in axes {
                    orders[axis] += 1;
                }
                cart[mu * 10 + component] +=
                    radial * q[0][orders[0]] * q[1][orders[1]] * q[2][orders[2]] * norm;
            }
        }
    }
    let count = shell.size();
    if shell.pure {
        let transform = shell.transform();
        for mu in 0..count {
            for component in 0..10 {
                let mut value = R::ZERO;
                for cartesian in 0..components.len() {
                    value += R::from_f64(transform[cartesian * count + mu])
                        * cart[cartesian * 10 + component];
                }
                output[mu * 10 + component] = value;
            }
        }
    } else {
        output[..count * 10].copy_from_slice(&cart[..count * 10]);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
