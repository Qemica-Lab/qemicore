use super::{
    ALGEBRA_TOLERANCE, Angle, Coordinates, Ctx, Matrix, Metric, Molecule, Primitive, QError,
    Result, RigidModes, Settings, invalid, second_order, unreachable,
};
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_mol::Point;

pub(super) struct Local {
    pub(super) angle: Angle,
    pub(super) row: Vec<f64>,
    pub(super) multiplier: f64,
    pub(super) stationarity_residual: f64,
    pub(super) asymmetry: f64,
    pub(super) lagrangian: Matrix<f64>,
    pub(super) scale: f64,
}

pub(super) fn local(
    ctx: &Ctx,
    molecule: &Molecule,
    torsion: [usize; 4],
    gradient: &[[f64; 3]],
    hessian: &Matrix<f64>,
    settings: Settings,
) -> Result<Local> {
    let coordinates = Coordinates::new(ctx, molecule, vec![Primitive::Dihedral(torsion)])?;
    let frame = coordinates.linearize(ctx, molecule)?;
    let angle = Angle::radians(frame.values()[0]);
    let row: Vec<_> = (0..3 * molecule.len())
        .map(|j| frame.wilson().get(0, j))
        .collect();
    drop(frame);
    let norm = finite(dot(&row, &row))?;
    if norm <= 0. {
        return Err(invalid("unresolved torsion row"));
    }
    let flat: Vec<_> = gradient.iter().flatten().copied().collect();
    let multiplier = finite(dot(&row, &flat) / norm)?;
    let stationarity_residual = maximum(
        &flat
            .iter()
            .zip(&row)
            .map(|(g, c)| g - multiplier * c)
            .collect::<Vec<_>>(),
    )?;
    if stationarity_residual > settings.stationarity_tolerance {
        return Err(unreachable(
            "constrained stationarity",
            stationarity_residual.to_string(),
        ));
    }
    let curvature = second_order::curvature(ctx, &coordinates, molecule, &[multiplier])?;
    let mut lagrangian = hessian.axpy(-1., &curvature.matrix)?;
    drop(curvature);
    // Mixed partials and an accepted raw Hessian can differ at input-scale
    // roundoff. Retain that size before cancellation amplifies relative noise.
    let mut asymmetry: f64 = 0.;
    for i in 0..lagrangian.rows() {
        for j in 0..i {
            let a = finite(lagrangian.get(i, j))?;
            let b = finite(lagrangian.get(j, i))?;
            asymmetry = asymmetry.max(finite(a - b)?.abs());
            let average = finite(0.5 * a + 0.5 * b)?;
            lagrangian.set(i, j, average);
            lagrangian.set(j, i, average);
        }
    }
    let scale = finite(lagrangian.max_abs())?;
    // Scale before eigh: its absolute stopping criterion must not erase small,
    // relatively resolved curvatures. An identically zero matrix stays zero.
    let scale = if scale > 0. { scale } else { 1. };
    for i in 0..lagrangian.rows() {
        for j in 0..lagrangian.cols() {
            lagrangian.set(i, j, finite(lagrangian.get(i, j) / scale)?);
        }
    }
    Ok(Local {
        angle,
        row,
        multiplier,
        stationarity_residual,
        asymmetry,
        lagrangian,
        scale,
    })
}

pub(super) fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(QError::Numeric {
            operation: "relaxed rotor path".into(),
            message: "nonfinite arithmetic".into(),
        })
    }
}
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(super) fn maximum(a: &[f64]) -> Result<f64> {
    a.iter()
        .try_fold(0_f64, |v, x| Ok(v.max(finite(*x)?.abs())))
}
pub(super) fn multiply(a: &Matrix<f64>, x: &[f64]) -> Vec<f64> {
    (0..a.rows())
        .map(|i| (0..a.cols()).map(|j| a.get(i, j) * x[j]).sum())
        .collect()
}

pub(super) fn normalized_geometry(mol: &Molecule) -> Result<Molecule> {
    let origin = mol.atoms[0].position;
    let mut out = mol.clone();
    let mut scale: f64 = 0.;
    for atom in &mut out.atoms {
        let p = atom.position;
        atom.position = Point::bohr(
            finite(p.x - origin.x)?,
            finite(p.y - origin.y)?,
            finite(p.z - origin.z)?,
        );
        scale = scale
            .max(atom.position.x.abs())
            .max(atom.position.y.abs())
            .max(atom.position.z.abs());
    }
    if scale <= 0. {
        return Err(invalid("unresolved molecular span"));
    }
    for atom in &mut out.atoms {
        let p = atom.position;
        atom.position = Point::bohr(p.x / scale, p.y / scale, p.z / scale);
    }
    Ok(out)
}

pub(super) fn rigid_residual(l: &Matrix<f64>, rigid: &RigidModes) -> Result<f64> {
    let projected = l.matmul(&rigid.projector())?;
    let mut residual: f64 = 0.;
    for (a, b) in l.as_slice().iter().zip(projected.as_slice()) {
        residual = residual.max(finite(a - b)?.abs());
    }
    Ok(residual)
}

pub(super) fn free_basis(modes: &RigidModes) -> Result<Matrix<f64>> {
    let n = modes.dimension();
    if modes.count() != 7 {
        return Err(invalid("held torsion must remove one non-rigid direction"));
    }
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for i in 0..n {
        let mut v = vec![0.; n];
        v[i] = 1.;
        for _ in 0..2 {
            modes.purge(&mut v);
            for c in &columns {
                let overlap = dot(c, &v);
                for (x, y) in v.iter_mut().zip(c) {
                    *x -= overlap * y;
                }
            }
        }
        let norm = finite(dot(&v, &v))?.sqrt();
        if norm > 1e-8 {
            for x in &mut v {
                *x /= norm;
            }
            columns.push(v);
        }
    }
    if columns.len() != n - 7 {
        return Err(invalid("free Cartesian subspace is unresolved"));
    }
    Matrix::from_col_major(n, n - 7, columns.into_iter().flatten().collect())
}

pub(super) fn eigen_audit(a: &Matrix<f64>, values: &[f64], vectors: &Matrix<f64>) -> Result<f64> {
    let mut residual: f64 = 0.;
    for (i, value) in values.iter().enumerate() {
        let v = vectors.column(i);
        let av = multiply(a, v);
        for (x, y) in av.iter().zip(v) {
            residual = residual.max(finite(x - value * y)?.abs());
        }
        for j in 0..values.len() {
            residual = residual.max((dot(v, vectors.column(j)) - f64::from(i == j)).abs());
        }
    }
    if residual > ALGEBRA_TOLERANCE {
        return Err(unreachable(
            "free eigensystem residual",
            residual.to_string(),
        ));
    }
    Ok(residual)
}

pub(super) fn response(
    row: &[f64],
    l: &Matrix<f64>,
    z: &Matrix<f64>,
    values: &[f64],
    vectors: &Matrix<f64>,
) -> Result<Vec<f64>> {
    let norm = dot(row, row);
    let mut tangent: Vec<_> = row.iter().map(|x| x / norm).collect();
    let rhs = multiply(&z.transpose(), &multiply(l, &tangent));
    let mut relaxation = vec![0.; values.len()];
    for (j, value) in values.iter().enumerate() {
        let coefficient = finite(-dot(vectors.column(j), &rhs) / value)?;
        for (x, v) in relaxation.iter_mut().zip(vectors.column(j)) {
            *x += coefficient * v;
        }
    }
    for (t, d) in tangent.iter_mut().zip(multiply(z, &relaxation)) {
        *t = finite(*t + d)?;
    }
    let residual = multiply(&z.transpose(), &multiply(l, &tangent));
    let scaled = maximum(&residual)? / maximum(&tangent)?;
    if (dot(row, &tangent) - 1.).abs() > ALGEBRA_TOLERANCE || scaled > ALGEBRA_TOLERANCE {
        return Err(unreachable(
            "differentiated constrained stationarity",
            scaled.to_string(),
        ));
    }
    Ok(tangent)
}

pub(super) fn metric(
    mol: &Molecule,
    masses: &[f64],
    row: &[f64],
    l: &Matrix<f64>,
    free: &RigidModes,
    tangent: &[f64],
    settings: Settings,
) -> Result<Metric> {
    let mass_scale = maximum(masses)?;
    let weights: Vec<_> = masses.iter().map(|m| m / mass_scale).collect();
    if weights.iter().any(|m| *m <= 0.) {
        return Err(invalid("unrepresentable relative masses"));
    }
    let rigid = RigidModes::mass_weighted(mol, &weights);
    if rigid.count() != 6 {
        return Err(invalid("mass-weighted external modes are unresolved"));
    }
    let tangent_scale = maximum(tangent)?;
    let mut velocity: Vec<_> = tangent
        .iter()
        .enumerate()
        .map(|(i, t)| t / tangent_scale * weights[i / 3].sqrt())
        .collect();
    rigid.purge(&mut velocity);
    rigid.purge(&mut velocity);
    let inertia_au = finite(
        dot(&velocity, &velocity)
            * mass_scale
            * ELECTRON_MASSES_PER_U
            * tangent_scale
            * tangent_scale,
    )?;
    if inertia_au <= 0. || rigid.rigid_fraction(&velocity) > 1e-20 {
        return Err(invalid("unresolved zero-momentum path metric"));
    }
    let tangent: Vec<_> = velocity
        .iter()
        .enumerate()
        .map(|(i, v)| finite(v / weights[i / 3].sqrt() * tangent_scale))
        .collect::<Result<_>>()?;
    let coordinate_residual = finite(dot(row, &tangent) - 1.)?.abs();
    let scale = maximum(&tangent)?;
    let mut response = multiply(l, &tangent.iter().map(|t| t / scale).collect::<Vec<_>>());
    free.purge(&mut response);
    free.purge(&mut response);
    let response_residual = maximum(&response)?;
    // Removing an external gauge changes L t only by the admitted L R defect.
    // The dimension factor is conservative for the max-component norm.
    if coordinate_residual > ALGEBRA_TOLERANCE
        || response_residual
            > ALGEBRA_TOLERANCE + 4. * tangent.len() as f64 * settings.hessian_tolerance
    {
        return Err(unreachable(
            "mass-projected path response",
            response_residual.to_string(),
        ));
    }
    Ok(Metric {
        tangent: tangent
            .chunks_exact(3)
            .map(|v| [v[0], v[1], v[2]])
            .collect(),
        inertia_au,
        coordinate_residual,
        response_residual,
    })
}
