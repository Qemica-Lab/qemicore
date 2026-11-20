//! Group-invariant metric realized without an additional Cartesian rotation.
use super::{Entry, MAX_ALLOWED_STRAIN};
use crate::{Lattice, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::{dense::Matrix, linalg, reduce};

pub(super) fn run(
    ctx: &Ctx,
    lattice: &Lattice,
    reference: &Entry<'_>,
    max_strain: f64,
) -> Result<(Lattice, f64, f64)> {
    ctx.check_cancelled()?;
    if !max_strain.is_finite() || !(0.0..=MAX_ALLOWED_STRAIN).contains(&max_strain) {
        return Err(invalid("hall.fit.metric", "invalid principal-strain bound"));
    }
    let rows = lattice.vectors_bohr();
    let count = f64::from(
        u32::try_from(reference.operations().len())
            .map_err(|_| invalid("hall.fit.metric", "reference order overflow"))?,
    );
    let mut metric = [[0.; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let average: f64 = reduce::try_sum_in_order(
                0.,
                reference.operations().iter().map(|op| {
                    ctx.check_cancelled()?;
                    let left: [f64; 3] = std::array::from_fn(|axis| {
                        reduce::dot(
                            &op.rotation.map(|r| f64::from(r[i])),
                            &rows.map(|r| r[axis]),
                        )
                    });
                    let right: [f64; 3] = std::array::from_fn(|axis| {
                        reduce::dot(
                            &op.rotation.map(|r| f64::from(r[j])),
                            &rows.map(|r| r[axis]),
                        )
                    });
                    Ok::<_, qemicore_common::QError>(reduce::dot(&left, &right))
                }),
            )? / count;
            metric[i][j] = average;
            metric[j][i] = average;
        }
    }
    // B stores basis vectors as rows; D = B^-T stores dual vectors as rows.
    // C = D^T * mean(R^T G R) * D. Its positive square root F is a Cartesian
    // strain, with B_fit = B F and B_fit B_fit^T = mean(R^T G R).
    let dual = lattice
        .reciprocal_vectors()
        .map(|r| r.map(|x| x / std::f64::consts::TAU));
    let mut c = Matrix::square(3);
    for i in 0..3 {
        for j in i..3 {
            let value = |i: usize, j: usize| {
                let products: [f64; 3] = std::array::from_fn(|k| {
                    dual[k][i] * reduce::dot(&metric[k], &dual.map(|r| r[j]))
                });
                reduce::sum(&products)
            };
            let symmetric = 0.5 * value(i, j) + 0.5 * value(j, i);
            c.set(i, j, symmetric);
            c.set(j, i, symmetric);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &c)?;
    if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(invalid(
            "hall.fit.metric",
            "strain tensor is not positive definite",
        ));
    }
    let roots: [f64; 3] = std::array::from_fn(|i| values[i].sqrt());
    let strain = roots
        .iter()
        .fold(0.0_f64, |largest, &v| largest.max((v - 1.).abs()));
    if strain > max_strain {
        return Err(invalid(
            "hall.fit.metric",
            "principal-strain bound exceeded",
        ));
    }
    let stretch: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            reduce::sum(&std::array::from_fn::<_, 3, _>(|k| {
                vectors.get(i, k) * roots[k] * vectors.get(j, k)
            }))
        })
    });
    let fitted_rows: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| reduce::dot(&rows[i], &stretch.map(|r| r[j])))
    });
    let fitted = Lattice::new(fitted_rows.map(|r| r.map(Length::bohr)))?;
    if fitted.is_right_handed() != lattice.is_right_handed() {
        return Err(invalid(
            "hall.fit.metric",
            "strain changed lattice handedness",
        ));
    }
    let residual = realization_error(metric, fitted_rows)?;
    ctx.check_cancelled()?;
    Ok((fitted, strain, residual))
}

fn realization_error(metric: [[f64; 3]; 3], fitted_rows: [[f64; 3]; 3]) -> Result<f64> {
    let mut residual = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let scale = metric[i][i].sqrt() * metric[j][j].sqrt();
            let error =
                (reduce::dot(&fitted_rows[i], &fitted_rows[j]) - metric[i][j]).abs() / scale;
            if !error.is_finite() || error > 1e-10 {
                return Err(invalid(
                    "hall.fit.metric",
                    "realized metric fails relative 1e-10 validation",
                ));
            }
            residual = residual.max(error);
        }
    }
    Ok(residual)
}
