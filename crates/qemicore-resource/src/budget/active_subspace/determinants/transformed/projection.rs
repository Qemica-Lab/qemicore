//! Explicitly construct a Hermitian point operator from enclosed core folding.
//!
//! This does not repair an existing active operator. It constructs a distinct,
//! declared approximation; use [`super::comparison`] to bound its actual error.
use super::comparison::Source;
use super::{Ctx, I, Matrix, Result, Space, invalid};

/// Versioned point-selection and symmetry-orbit construction convention.
pub const METHOD: &str = "enclosed-hermitian-active-projection/1";

/// Constructed active operator in ascending active-mask order.
///
/// Arrays remain caller-owned after return; their total size is under 34 KiB.
/// No ground-state or accuracy assertion is carried by this value alone.
#[derive(Debug)]
pub struct Hamiltonian {
    /// Exactly symmetric real active one-body coefficients, in Hartree.
    pub one_body: Matrix<f64>,
    /// Exactly eightfold-symmetric chemists' ERIs, in Hartree.
    pub two_body: Vec<f64>,
    /// Electronic frozen-core scalar; common nuclear constants are excluded.
    pub core_energy: f64,
}

/// Complete transform, core-fold and constructed-output coexistence admission.
///
/// # Errors
/// Refuses more than 32 AOs/eight target orbitals, excess target rank, or invalid
/// overlapping/out-of-range masks. Particle counts belong to the later comparison.
pub fn workspace_bytes(ao: usize, n: usize, space: Space) -> Result<u64> {
    if ao > super::MAX_AO
        || n > super::super::MAX_ORBITALS
        || n > ao
        || space.core & space.active != 0
        || (space.core | space.active) >> n != 0
    {
        return Err(invalid(
            "invalid Hermitian projection dimensions or core/active masks",
        ));
    }
    let a = ao as u64;
    Ok(64 * a.pow(4) + 256 * a * a + (1 << 20))
}

// Halving prevents overflow for finite endpoints. Clamping also preserves
// singleton subnormals whose two half-values can both underflow to zero.
pub(super) fn point(value: I) -> f64 {
    (value.lo * 0.5 + value.hi * 0.5).clamp(value.lo, value.hi)
}

/// Construct a new, explicitly Hermitian rounded active Hamiltonian.
///
/// Source arrays and coefficients are exact supplied binary64 reals. Reuse
/// enclosed staged AO transforms; exact source symmetry justifies intersection
/// of symmetry-equivalent intervals. Enclose frozen-core folding, then select
/// one finite midpoint-clamped point per one-body pair and ERI symmetry orbit.
/// Copy that point to every image, rather than averaging/repairing independently
/// rounded active inputs. The same active-mask order is used by comparison.
///
/// This value is an approximation, NOT an accuracy certificate. Independently
/// compare it with [`super::comparison::run`] before attaching an error term.
/// The classical SCF operator is untouched. Physical orthonormality, earlier AO
/// generation, omitted sectors and later approximations remain outside scope.
///
/// # Errors
/// Refuses invalid dimensions, shape, finite/exact-symmetry violations, disjoint
/// symmetry intersections, nonfinite endpoint arithmetic, memory or cancellation.
/// No partial operator is returned; no external resource or fallback is used.
pub fn run(ctx: &Ctx, source: Source<'_>, space: Space) -> Result<Hamiltonian> {
    ctx.check_cancelled()?;
    let (a, n) = (source.one_body.rows(), source.coefficients.cols());
    let work = ctx.reserve_memory(workspace_bytes(a, n, space)?)?;
    super::super::super::enclosure::check_environment()?;
    if source.one_body.cols() != a
        || source.two_body.len() != a.pow(4)
        || source.coefficients.rows() != a
        || !source.coefficients.all_finite()
    {
        return Err(invalid(
            "invalid Hermitian projection source shapes or coefficients",
        ));
    }
    super::super::validate(&work, source.one_body, source.two_body)?;
    let (lo, hi, lg, ug) =
        super::contractions::build(&work, source.one_body, source.two_body, source.coefficients)?;
    fold(&work, &lo, &hi, &lg, &ug, space)
}

pub(super) fn fold(
    work: &Ctx,
    lo: &Matrix<f64>,
    hi: &Matrix<f64>,
    lg: &[f64],
    ug: &[f64],
    space: Space,
) -> Result<Hamiltonian> {
    let n = lo.rows();
    let h = |p, q| I {
        lo: lo.get(p, q),
        hi: hi.get(p, q),
    };
    let g = |p, q, r, s| {
        let k = ((p * n + q) * n + r) * n + s;
        I {
            lo: lg[k],
            hi: ug[k],
        }
    };
    let core: Vec<_> = (0..n).filter(|&p| space.core & (1 << p) != 0).collect();
    let active: Vec<_> = (0..n).filter(|&p| space.active & (1 << p) != 0).collect();
    let two = I::point(2.);
    let mut scalar = I::ZERO;
    for &c in &core {
        work.child("hermitian_projection_core")
            .progress(Some(c as u64), None, None);
        work.check_cancelled()?;
        scalar = scalar.plus(h(c, c).times(two)?)?;
        for &d in &core {
            scalar = scalar.plus(g(c, c, d, d).times(two)?.minus(g(c, d, d, c))?)?;
        }
    }
    let m = active.len();
    let mut one_body = Matrix::square(m);
    let mut two_body = vec![0.; m.pow(4)];
    for (p, &pp) in active.iter().enumerate() {
        work.child("hermitian_projection_active")
            .progress(Some(p as u64), None, None);
        work.check_cancelled()?;
        for (q, &qq) in active.iter().enumerate().skip(p) {
            let mut value = h(pp, qq);
            for &c in &core {
                value = value.plus(g(pp, qq, c, c).times(two)?.minus(g(pp, c, c, qq))?)?;
            }
            let v = point(value);
            one_body.set(p, q, v);
            one_body.set(q, p, v);
        }
        for (q, &qq) in active.iter().enumerate() {
            for (r, &rr) in active.iter().enumerate() {
                for (s, &ss) in active.iter().enumerate() {
                    let orbit = super::contractions::indices(m, p, q, r, s);
                    if orbit.iter().all(|&i| i >= orbit[0]) {
                        let v = point(g(pp, qq, rr, ss));
                        for i in orbit {
                            two_body[i] = v;
                        }
                    }
                }
            }
        }
    }
    work.child("hermitian_projection_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Hamiltonian {
        one_body,
        two_body,
        core_energy: point(scalar),
    })
}

#[cfg(test)]
mod tests {
    use super::{I, point};
    #[test]
    fn finite_point_stays_inside_extreme_and_subnormal_intervals() {
        for (lo, hi) in [
            (f64::MAX / 2., f64::MAX),
            (-f64::MAX, -f64::MAX / 2.),
            (-f64::MAX, f64::MAX),
            (f64::from_bits(1), f64::from_bits(1)),
            (-f64::from_bits(1), -f64::from_bits(1)),
            (0., f64::from_bits(2)),
            (-0., 0.),
        ] {
            let v = point(I { lo, hi });
            assert!(v.is_finite() && v >= lo && v <= hi);
        }
    }
}
