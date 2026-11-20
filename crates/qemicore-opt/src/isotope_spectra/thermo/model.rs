use super::{Ctx, Partition, Result, Spectrum, finite, invalid, rrho, unreachable};
use crate::align;

/// Geometric operation whose second-rank local curvature covariance was checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelOperation {
    /// Original index in the complete proper-permutation parent.
    Proper(usize),
    /// Quarter-turn around the molecular axis, with identity site permutation.
    LinearKernel,
    /// Quarter-turn around one of two orthogonal laboratory axes for an atom.
    AtomicKernel(usize),
}

/// Retained local harmonic covariance evidence; not a whole-Hamiltonian certificate.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCheck {
    /// Original proper operation or additional continuous-kernel generator.
    pub operation: ModelOperation,
    /// Proper laboratory-frame rotation used in H_(p(i),p(j)) = R H_(i,j) R^T.
    pub rotation: [[f64; 3]; 3],
    /// Original proper-fit or measured kernel fixed-site RMS residual in Bohr.
    pub geometry_rms_error_bohr: f64,
    /// Maximum normalized entrywise Hessian covariance residual.
    pub hessian_relative_residual: f64,
}

pub(super) fn shape(source: &Spectrum) -> Result<rrho::Shape> {
    let n = source.molecule().len();
    let rigid = source.components()[0].vibrations.rigid.len();
    let shape = match (n, rigid) {
        (1, 3) => rrho::Shape::Monatomic,
        (2.., 5) => rrho::Shape::Linear,
        (3.., 6) => rrho::Shape::Nonlinear,
        _ => return Err(invalid("unresolved native rigid-body shape")),
    };
    if source.components().iter().any(|c| {
        c.vibrations.rigid.len() != rigid
            || c.vibrations.wavenumbers.len() != shape.vibrational_modes(n)
    }) {
        return Err(unreachable(
            "common resolved isotope shape",
            "native rigid/mode counts differ".into(),
        ));
    }
    Ok(shape)
}

pub(super) fn check(
    ctx: &Ctx,
    source: &Spectrum,
    partition: &Partition<'_>,
    shape: rrho::Shape,
    tolerance: f64,
) -> Result<Vec<ModelCheck>> {
    ctx.check_cancelled()?;
    let group = partition.group();
    let (points, geometry_scale) = group.normalized_geometry()?;
    let h = source.hessian();
    let mut scale = 0.0_f64;
    for i in 0..h.rows() {
        for j in 0..h.cols() {
            scale = scale.max(h.get(i, j).abs());
        }
    }
    let identity: Vec<_> = (0..points.len()).collect();
    let mut checks = Vec::with_capacity(group.operations().len() + 2);
    for (index, op) in group.operations().iter().enumerate() {
        ctx.progress(Some(index as u64), None, None);
        ctx.check_cancelled()?;
        let rotation = if index == 0 {
            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        } else {
            let reference: Vec<_> = op.permutation.iter().map(|&j| points[j]).collect();
            align::superpose_fit(ctx, &reference, &points)?.rotation
        };
        let mut check = covariance(
            ctx,
            source,
            &op.permutation,
            rotation,
            ModelOperation::Proper(index),
            scale,
            tolerance,
        )?;
        check.geometry_rms_error_bohr = op.rms_error_bohr;
        checks.push(check);
    }
    let kernel_axes: Vec<[f64; 3]> = match shape {
        rrho::Shape::Monatomic => vec![[1., 0., 0.], [0., 0., 1.]],
        rrho::Shape::Linear => {
            let point = points
                .iter()
                .max_by(|a, b| norm(**a).total_cmp(&norm(**b)))
                .ok_or_else(|| invalid("missing molecular axis"))?;
            let length = norm(*point);
            if length <= 0. || !length.is_finite() {
                return Err(invalid("unresolved molecular axis"));
            }
            vec![point.map(|x| x / length)]
        }
        rrho::Shape::Nonlinear => Vec::new(),
    };
    for (index, axis) in kernel_axes.into_iter().enumerate() {
        ctx.progress(Some(checks.len() as u64), None, None);
        ctx.check_cancelled()?;
        let operation = if shape == rrho::Shape::Monatomic {
            ModelOperation::AtomicKernel(index)
        } else {
            ModelOperation::LinearKernel
        };
        let rotation = quarter_turn(axis);
        let mut squared = 0.;
        for point in &points {
            let moved: [f64; 3] = std::array::from_fn(|a| {
                (0..3).map(|b| rotation[a][b] * point[b]).sum::<f64>() - point[a]
            });
            squared += norm(moved).powi(2);
        }
        let rms = finite((squared / points.len() as f64).sqrt() * geometry_scale)?;
        if rms > group.settings().rms_tolerance_bohr {
            return Err(unreachable(
                "continuous kernel preserves declared geometry",
                format!("{operation:?}: RMS {rms:e} Bohr exceeds source tolerance"),
            ));
        }
        let mut check = covariance(
            ctx, source, &identity, rotation, operation, scale, tolerance,
        )?;
        check.geometry_rms_error_bohr = rms;
        checks.push(check);
    }
    Ok(checks)
}

fn covariance(
    ctx: &Ctx,
    source: &Spectrum,
    permutation: &[usize],
    rotation: [[f64; 3]; 3],
    operation: ModelOperation,
    scale: f64,
    tolerance: f64,
) -> Result<ModelCheck> {
    let h = source.hessian();
    let mut residual = 0.0_f64;
    if scale > 0. {
        for (i, &pi) in permutation.iter().enumerate() {
            ctx.check_cancelled()?;
            for (j, &pj) in permutation.iter().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        let mut moved = 0.;
                        for c in 0..3 {
                            for d in 0..3 {
                                moved += rotation[a][c]
                                    * (h.get(3 * i + c, 3 * j + d) / scale)
                                    * rotation[b][d];
                            }
                        }
                        residual = residual.max(finite(
                            (moved - h.get(3 * pi + a, 3 * pj + b) / scale).abs(),
                        )?);
                    }
                }
            }
        }
    }
    if residual > tolerance {
        return Err(unreachable(
            "complete local harmonic symmetry",
            format!(
                "{operation:?}: normalized Hessian residual {residual:e} exceeds {tolerance:e}; no subgroup fallback"
            ),
        ));
    }
    Ok(ModelCheck {
        operation,
        rotation,
        geometry_rms_error_bohr: 0.,
        hessian_relative_residual: residual,
    })
}

fn norm(p: [f64; 3]) -> f64 {
    p[0].hypot(p[1]).hypot(p[2])
}

// Rodrigues at pi/2: R = n*n^T + [n]_cross. Commutation with this
// generator implies SO(2) covariance for a second-rank tensor. Two orthogonal
// quarter-turns constrain an atomic second-rank tensor to isotropic form.
fn quarter_turn(n: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [n[0] * n[0], n[0] * n[1] - n[2], n[0] * n[2] + n[1]],
        [n[1] * n[0] + n[2], n[1] * n[1], n[1] * n[2] - n[0]],
        [n[2] * n[0] - n[1], n[2] * n[1] + n[0], n[2] * n[2]],
    ]
}
