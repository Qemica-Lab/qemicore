//! Deterministic independent rows for the original molecular-charge equations.
use super::{Ctx, Result, numeric};

pub(super) struct Independent {
    pub(super) rows: Vec<Vec<f64>>,
    pub(super) targets: Vec<f64>,
}

/// Two passes transform the right-hand side with exactly the row operations.
/// Ambiguous near-rank cases are refused, not assigned an arbitrary rank. Every
/// original constraint is additionally checked on the final atomic charges.
pub(super) fn reduce(ctx: &Ctx, rows: &[Vec<f64>], targets: &[f64]) -> Result<Independent> {
    let mut independent = Independent {
        rows: vec![],
        targets: vec![],
    };
    for (source, &target) in rows.iter().zip(targets) {
        ctx.check_cancelled()?;
        let norm = source.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut row = source.clone();
        let mut rhs = target;
        let mut scale = 1.0 + target.abs();
        for _ in 0..2 {
            for (basis, &value) in independent.rows.iter().zip(&independent.targets) {
                let projection: f64 = row.iter().zip(basis).map(|(a, b)| a * b).sum();
                for (v, &b) in row.iter_mut().zip(basis) {
                    *v -= projection * b;
                }
                rhs -= projection * value;
                scale += (projection * value).abs();
            }
        }
        let remaining = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !remaining.is_finite() || !rhs.is_finite() || !scale.is_finite() {
            return Err(numeric("nonfinite mapped charge-constraint reduction"));
        }
        if remaining <= 1e-13 * norm.max(1.0) {
            if rhs.abs() > 1e-10 * scale {
                return Err(numeric("inconsistent mapped conformer charge constraints"));
            }
        } else if remaining <= 1e-10 * norm.max(1.0) {
            return Err(numeric(
                "ambiguous rank of mapped conformer charge constraints",
            ));
        } else {
            for v in &mut row {
                *v /= remaining;
            }
            independent.rows.push(row);
            independent.targets.push(rhs / remaining);
        }
    }
    Ok(independent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_redundancy_is_reduced_but_inconsistent_targets_are_refused() {
        let ctx = Ctx::new();
        let rows = vec![vec![1., 0.], vec![0., 1.], vec![2., 3.], vec![0., 0.]];
        let got = reduce(&ctx, &rows, &[0.2, -0.1, 0.1, 0.]).unwrap();
        assert_eq!(got.rows.len(), 2);
        for (row, target) in got.rows.iter().zip(got.targets) {
            assert!((row[0] * 0.2 - row[1] * 0.1 - target).abs() < 1e-14);
        }
        assert!(reduce(&ctx, &rows, &[0.2, -0.1, 0.2, 0.]).is_err());
        assert!(reduce(&ctx, &rows, &[0.2, -0.1, 0.1, 0.1]).is_err());
        let ambiguous = vec![vec![1., 0.], vec![1., 1e-11]];
        assert!(reduce(&ctx, &ambiguous, &[0., 0.]).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(
            reduce(&ctx, &rows, &[0.; 4]).err().unwrap().code(),
            "CANCELLED"
        );
    }
}
