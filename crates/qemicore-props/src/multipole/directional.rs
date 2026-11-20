//! First nuclear/origin multipole derivatives from a supplied density tangent.
use super::{
    Multipole, MultipoleComponent, component_count, compositions, coords, invalid, monomial,
    nonfinite, project,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{MAX_CARTESIAN_MOMENT_RANK, autodiff::moments};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, dual::Dual, reduce, workspace::Reservation};

/// Dual density, nuclear terms, compact tensors and result-conversion overlap.
pub const WORKSPACE_BYTES: u64 = 1 << 20;
/// Simultaneous property scratch, one retained moment matrix and kernel scratch.
/// Caller-owned inputs and small returned tensors are not retained reservations.
pub const PEAK_BYTES: u64 = WORKSPACE_BYTES + moments::OUTPUT_BYTES + moments::WORKSPACE_BYTES;

/// Explicit differentiation path; an origin may be fixed or move independently.
#[derive(Debug, Clone, Copy)]
pub struct Perturbation<'a> {
    /// Multipole rank, one through twelve.
    pub rank: u8,
    /// Origin in Bohr, in the same coordinate frame as the molecule.
    pub origin: Point,
    /// Dimensionless nuclear displacement directions, in atom order.
    pub direction: &'a [[f64; 3]],
    /// Dimensionless origin displacement; `[0.; 3]` holds the origin fixed.
    pub origin_direction: [f64; 3],
}

/// One symmetric tensor component's derivative, in e*Bohr^(rank-1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Component {
    /// Counts of x/y/z indices, without a multinomial factor.
    pub powers: [u8; 3],
    /// Derivative of the raw charge moment.
    pub raw_au: f64,
    /// Derivative of the Buckingham-traceless component.
    pub traceless_au: f64,
}

/// Values and derivatives along exactly the supplied nuclear/density/origin path.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// Electric multipole, retaining its rank and explicit origin.
    pub value: Multipole,
    /// Derivatives in the same compact order as `value.components()`.
    pub derivatives: Vec<Component>,
    /// The origin direction used for these derivatives.
    pub origin_direction: [f64; 3],
}

/// Evaluate `M' = (sum Z (R-O)^powers)' - Tr(P' A) - Tr(P A')`.
///
/// Density and tangent must be supplied in the same moving AO basis. This
/// differentiates `R(t) = R + t*direction` with `t` in Bohr; the supplied density
/// derivative is therefore per Bohr along that same path.
/// It includes basis-centre and origin motion, but does not solve density response
/// or establish electron conservation/stationarity. All-electron nuclear charges
/// are used; missing ECP cores are not reconstructed. No external resources or
/// SCF dependency are required. The unchanged scalar-generic projection is
/// applied to both value and tangent; ordinary value-only APIs are unchanged.
///
/// # Errors
/// Refuses ranks outside 1–12, malformed or nonfinite symmetric densities,
/// invalid geometry/seeds, nonfinite arithmetic, cancellation and insufficient
/// memory. Inherits the 32-AO s/p/d native integral AD reference domain.
pub fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    density_derivative: &Matrix<f64>,
    path: Perturbation<'_>,
) -> Result<Response> {
    ctx.check_cancelled()?;
    mol.validate()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let n = basis.n_functions();
    if !(1..=MAX_CARTESIAN_MOMENT_RANK).contains(&path.rank)
        || path.direction.len() != mol.len()
        || path.direction.iter().flatten().any(|v| !v.is_finite())
        || coords(path.origin).iter().any(|v| !v.is_finite())
        || path.origin_direction.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "directional",
            "invalid rank, origin or displacement directions",
        ));
    }
    for p in [density, density_derivative] {
        if p.rows() != n || p.cols() != n || !p.all_finite() || !p.is_symmetric(1e-10) {
            return Err(invalid(
                "directional",
                "expected finite symmetric density and tangent matching the basis",
            ));
        }
    }
    ctx.memory().check(PEAK_BYTES)?;
    let _memory = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let mut p = Matrix::<Dual>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(
                i,
                j,
                Dual {
                    value: density.get(i, j),
                    derivative: density_derivative.get(i, j),
                },
            );
        }
    }
    let mut raw = Vec::with_capacity(component_count(path.rank));
    for powers in compositions(path.rank) {
        let matrix = moments::assemble(
            ctx,
            mol,
            basis,
            powers,
            path.origin,
            path.direction,
            path.origin_direction,
        )?;
        let mut nuclear = [Dual::constant(0.); 32];
        for (i, (atom, seed)) in mol.atoms.iter().zip(path.direction).enumerate() {
            let r = coords(atom.position);
            let o = coords(path.origin);
            let relative = [0, 1, 2].map(|d| Dual {
                value: r[d] - o[d],
                derivative: seed[d] - path.origin_direction[d],
            });
            nuclear[i] = Dual::constant(f64::from(atom.z)) * monomial(relative, powers);
        }
        let value = reduce::sum_real(&nuclear[..mol.len()])
            - crate::expectation::density_matrix(ctx, &p, matrix.matrix())?;
        raw.push(value);
    }
    let projected = project(ctx, path.rank, &raw)?;
    if raw
        .iter()
        .chain(&projected)
        .any(|v| !v.value.is_finite() || !v.derivative.is_finite())
    {
        return Err(nonfinite());
    }
    ctx.check_cancelled()?;
    Ok(response(path, raw, projected))
}

fn response(path: Perturbation<'_>, raw: Vec<Dual>, projected: Vec<Dual>) -> Response {
    let components = compositions(path.rank)
        .zip(&raw)
        .zip(&projected)
        .map(|((powers, r), q)| MultipoleComponent {
            powers,
            raw_au: r.value,
            traceless_au: q.value,
        })
        .collect();
    let derivatives = compositions(path.rank)
        .zip(raw)
        .zip(projected)
        .map(|((powers, r), q)| Component {
            powers,
            raw_au: r.derivative,
            traceless_au: q.derivative,
        })
        .collect();
    Response {
        value: Multipole {
            rank: path.rank,
            origin: path.origin,
            components,
        },
        derivatives,
        origin_direction: path.origin_direction,
    }
}

#[cfg(test)]
mod tests;
