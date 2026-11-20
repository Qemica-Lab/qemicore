//! Exact integer rank selection and small pivot solves for origin constraints.
use crate::symmetry::Operation;

#[derive(Clone, Copy, Default)]
pub(super) struct Constraint {
    pub row: [i64; 3],
    pub operation: usize,
    pub axis: usize,
}

pub(super) struct System {
    pub constraints: [Constraint; 3],
    rank: usize,
    columns: [usize; 3],
}

pub(super) fn determinant(a: [[i64; 3]; 3]) -> i64 {
    let c = cross(a[1], a[2]);
    (0..3).map(|i| a[0][i] * c[i]).sum()
}

fn cross(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    std::array::from_fn(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
}

impl System {
    pub(super) fn select(source: &[Operation]) -> Self {
        let mut out = Self {
            constraints: [Constraint::default(); 3],
            rank: 0,
            columns: [0, 1, 2],
        };
        for _ in 0..3 {
            let mut best: Option<Constraint> = None;
            for (operation, op) in source.iter().enumerate() {
                for axis in 0..3 {
                    let row = std::array::from_fn(|j| {
                        i64::from(op.rotation[axis][j]) - i64::from(axis == j)
                    });
                    let length = row.map(i64::abs).iter().sum::<i64>();
                    if out.independent(row)
                        && best.is_none_or(|b| length < b.row.map(i64::abs).iter().sum())
                    {
                        best = Some(Constraint {
                            row,
                            operation,
                            axis,
                        });
                    }
                }
            }
            let Some(best) = best else {
                break;
            };
            out.constraints[out.rank] = best;
            out.rank += 1;
        }
        if out.rank == 1 {
            out.columns[0] = out.constraints[0]
                .row
                .iter()
                .position(|&x| x != 0)
                .expect("nonzero row");
        } else if out.rank == 2 {
            let [a, b, _] = out.constraints.map(|c| c.row);
            for [i, j] in [[0, 1], [0, 2], [1, 2]] {
                if a[i] * b[j] != a[j] * b[i] {
                    out.columns = [i, j, 0];
                    break;
                }
            }
        }
        out
    }

    pub(super) fn rank(&self) -> usize {
        self.rank
    }

    fn independent(&self, row: [i64; 3]) -> bool {
        match self.rank {
            0 => row != [0; 3],
            1 => cross(self.constraints[0].row, row) != [0; 3],
            2 => determinant([self.constraints[0].row, self.constraints[1].row, row]) != 0,
            _ => false,
        }
    }

    pub(super) fn solve(&self, rhs: [f64; 3]) -> [f64; 3] {
        let mut a = [[0_i64; 3]; 3];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = if i < self.rank && j < self.rank {
                    self.constraints[i].row[self.columns[j]]
                } else {
                    i64::from(i == j)
                };
            }
        }
        let denominator = determinant(a) as f64;
        let mut result = [0.; 3];
        for j in 0..self.rank {
            let mut numerator = a.map(|r| r.map(|x| x as f64));
            for i in 0..self.rank {
                numerator[i][j] = rhs[i];
            }
            let [x, y, z] = numerator;
            let value = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
                + x[2] * (y[0] * z[1] - y[1] * z[0]);
            result[self.columns[j]] = value / denominator;
        }
        result
    }
}

#[cfg(test)]
mod tests;
