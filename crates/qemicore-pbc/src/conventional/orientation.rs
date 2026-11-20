//! Symmetry axes and saturated basal-plane reduction, with explicit work limits.

use super::{Matrix, Vector, integer, invalid};
use crate::{
    Lattice,
    point_group::{CrystalSystem, PointGroup},
    symmetry::Operation,
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) struct Work<'a> {
    pub ctx: &'a Ctx,
    pub steps: usize,
    pub limit: usize,
}

impl Work<'_> {
    fn step(&mut self) -> Result<()> {
        self.ctx.check_cancelled()?;
        if self.steps >= self.limit {
            return Err(invalid(
                "conventional.max_plane_steps",
                "basal-plane work limit exceeded",
            ));
        }
        self.steps += 1;
        Ok(())
    }
}

pub(super) fn dot(lattice: &Lattice, a: Vector, b: Vector) -> f64 {
    let old = lattice.vectors_bohr();
    let cart = |v: Vector| -> [f64; 3] {
        std::array::from_fn(|i| {
            (v[0] as f64 * old[0][i] + v[1] as f64 * old[1][i]) + v[2] as f64 * old[2][i]
        })
    };
    let (a, b) = (cart(a), cart(b));
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

fn axis(r: Matrix) -> Result<Vector> {
    let rows: Matrix =
        std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] - i64::from(i == j)));
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let product = integer::cross(rows[a], rows[b]);
        if product != [0; 3] {
            let v = integer::primitive(product)?;
            if integer::apply(r, v)? == v {
                return Ok(v);
            }
        }
    }
    Err(invalid(
        "conventional.axis",
        "rotation has no unique integer axis",
    ))
}

fn perpendicular(r: Matrix, order: usize) -> Result<[Vector; 2]> {
    let mut power = integer::ID;
    let mut sum = [[0; 3]; 3];
    for _ in 0..order {
        for (row, p) in sum.iter_mut().zip(power) {
            for (x, y) in row.iter_mut().zip(p) {
                *x = integer::checked(i128::from(*x) + i128::from(y))?;
            }
        }
        let columns: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| power[j][i]));
        let mut next = [[0; 3]; 3];
        for (j, column) in columns.into_iter().enumerate() {
            let mapped = integer::apply(r, column)?;
            for (row, x) in next.iter_mut().zip(mapped) {
                row[j] = x;
            }
        }
        power = next;
    }
    if power != integer::ID {
        return Err(invalid(
            "conventional.axis",
            "incorrect proper rotation order",
        ));
    }
    let row = sum
        .iter()
        .find(|&&v| v != [0; 3])
        .ok_or_else(|| invalid("conventional.axis", "missing axis projector"))?;
    let normal = integer::primitive(row.map(i128::from))?;
    let plane = integer::plane(normal)?;
    for v in plane {
        if integer::apply(sum, v)? != [0; 3] {
            return Err(invalid(
                "conventional.axis",
                "inconsistent perpendicular kernel",
            ));
        }
    }
    Ok(plane)
}

fn reduce(work: &mut Work<'_>, lattice: &Lattice, mut plane: [Vector; 2]) -> Result<[Vector; 2]> {
    loop {
        work.ctx.check_cancelled()?;
        let (a, b) = (
            dot(lattice, plane[0], plane[0]),
            dot(lattice, plane[1], plane[1]),
        );
        if !a.is_finite() || !b.is_finite() || a <= 0. || b <= 0. {
            return Err(invalid("conventional.plane", "invalid basal-plane metric"));
        }
        if b < a {
            work.step()?;
            plane.swap(0, 1);
            continue;
        }
        let ab = dot(lattice, plane[0], plane[1]);
        if 2. * ab.abs() <= a {
            return Ok(plane);
        }
        let q = (ab / a).round();
        if !q.is_finite() || q.abs() > integer::LIMIT as f64 || q == 0. {
            return Err(invalid(
                "conventional.plane",
                "unrepresentable basal-plane shear",
            ));
        }
        // Explicit range/finiteness/integrality checks above establish conversion.
        #[allow(clippy::cast_possible_truncation)]
        let q = q as i64;
        work.step()?;
        plane[1] = integer::subtract(plane[1], plane[0], q)?;
    }
}

pub(super) fn choose(
    work: &mut Work<'_>,
    lattice: &Lattice,
    operations: &[Operation],
    class: PointGroup,
) -> Result<Matrix> {
    use CrystalSystem::{
        Cubic, Hexagonal, Monoclinic, Orthorhombic, Tetragonal, Triclinic, Trigonal,
    };
    let order = match class.crystal_system {
        Monoclinic | Orthorhombic => 2,
        Tetragonal => 4,
        Trigonal | Hexagonal => 3,
        Cubic => {
            if matches!(class.symbol, "23" | "m-3") {
                2
            } else {
                4
            }
        }
        Triclinic => {
            return Err(invalid(
                "conventional.class",
                "triclinic cells require Niggli reduction",
            ));
        }
    };
    let trace = match order {
        2 => -1,
        3 => 0,
        _ => 1,
    };
    let mut rotations = Vec::new();
    for op in operations {
        work.ctx.check_cancelled()?;
        let mut r = op.rotation.map(|row| row.map(i64::from));
        if integer::determinant(r) < 0 {
            r = r.map(|row| row.map(|x| -x));
        }
        if r[0][0] + r[1][1] + r[2][2] == trace && !rotations.contains(&r) {
            rotations.push(r);
        }
    }
    rotations.sort_unstable();
    let mut best = None;
    if matches!(class.crystal_system, Orthorhombic | Cubic) {
        let mut axes = Vec::new();
        for r in rotations {
            let e = axis(r)?;
            if !axes.contains(&e) {
                axes.push(e);
            }
        }
        if axes.len() != 3 {
            return Err(invalid(
                "conventional.axes",
                "expected three orthogonal symmetry axes",
            ));
        }
        axes.sort_by(|a, b| {
            dot(lattice, *a, *a)
                .total_cmp(&dot(lattice, *b, *b))
                .then(a.cmp(b))
        });
        best = Some([axes[0], axes[1], axes[2]]);
    } else {
        for r in rotations {
            let e = axis(r)?;
            let [u, v] = reduce(work, lattice, perpendicular(r, order)?)?;
            if class.crystal_system == Monoclinic {
                consider(lattice, [u, e, v], &mut best);
            } else {
                for a in [
                    u,
                    v,
                    integer::subtract(u, v, -1)?,
                    integer::subtract(u, v, 1)?,
                ] {
                    consider(lattice, [a, integer::apply(r, a)?, e], &mut best);
                }
            }
        }
    }
    best.ok_or_else(|| {
        invalid(
            "conventional.axes",
            "no conventional basis from detected rotations",
        )
    })
}

fn consider(lattice: &Lattice, candidate: Matrix, best: &mut Option<Matrix>) {
    let index = integer::determinant(candidate).abs();
    if index == 0 {
        return;
    }
    let size = |m: Matrix| m.iter().map(|&v| dot(lattice, v, v)).sum::<f64>();
    if best.is_none_or(|old| {
        index
            .cmp(&integer::determinant(old).abs())
            .then_with(|| size(candidate).total_cmp(&size(old)))
            .then(candidate.cmp(&old))
            .is_lt()
    }) {
        *best = Some(candidate);
    }
}
