//! Exact ladder signs, enclosed accumulation, and symmetry-proved reflection.
use super::{Ctx, I, Matrix, Result};

#[cfg(test)]
mod tests;

fn ladder(state: u64, p: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << p;
    if (state & bit != 0) == create {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.
    } else {
        -1.
    };
    Some((state ^ bit, sign))
}

struct Endpoints {
    lo: Matrix<f64>,
    hi: Matrix<f64>,
}
impl Endpoints {
    fn add(&mut self, states: &[u64], col: usize, state: u64, value: I) -> Result<()> {
        let row = states
            .binary_search(&state)
            .map_err(|_| super::super::numeric("integral operator escaped its particle sector"))?;
        if row <= col {
            let v = I {
                lo: self.lo.get(row, col),
                hi: self.hi.get(row, col),
            }
            .plus(value)?;
            self.lo.set(row, col, v.lo);
            self.hi.set(row, col, v.hi);
        }
        Ok(())
    }
}

pub(super) fn build(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    upper: Option<(&Matrix<f64>, &[f64])>,
    states: &[u64],
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = h.rows();
    let d = states.len();
    let mut out = Endpoints {
        lo: Matrix::square(d),
        hi: Matrix::square(d),
    };
    for (col, &state) in states.iter().enumerate() {
        ctx.child("determinant_bound_assembly")
            .progress(Some(col as u64), None, None);
        ctx.check_cancelled()?;
        for q in 0..2 * n {
            ctx.check_cancelled()?;
            let Some((sq, zq)) = ladder(state, q, false) else {
                continue;
            };
            for p in (q % 2..2 * n).step_by(2) {
                if let Some((sp, zp)) = ladder(sq, p, true) {
                    out.add(
                        states,
                        col,
                        sp,
                        I {
                            lo: h.get(p / 2, q / 2),
                            hi: upper.map_or(h.get(p / 2, q / 2), |(uh, _)| uh.get(p / 2, q / 2)),
                        }
                        .times(I::point(zq * zp))?,
                    )?;
                }
            }
            for s in 0..2 * n {
                let Some((ss, zs)) = ladder(sq, s, false) else {
                    continue;
                };
                for r in (s % 2..2 * n).step_by(2) {
                    let Some((sr, zr)) = ladder(ss, r, true) else {
                        continue;
                    };
                    for p in (q % 2..2 * n).step_by(2) {
                        if let Some((sp, zp)) = ladder(sr, p, true) {
                            let index = ((p / 2 * n + q / 2) * n + r / 2) * n + s / 2;
                            let integral = I {
                                lo: g[index],
                                hi: upper.map_or(g[index], |(_, ug)| ug[index]),
                            };
                            out.add(
                                states,
                                col,
                                sp,
                                integral.times(I::point(0.5 * zq * zs * zr * zp))?,
                            )?;
                        }
                    }
                }
            }
        }
    }
    for col in 0..d {
        ctx.check_cancelled()?;
        for row in 0..col {
            out.lo.set(col, row, out.lo.get(row, col));
            out.hi.set(col, row, out.hi.get(row, col));
        }
    }
    Ok((out.lo, out.hi))
}
