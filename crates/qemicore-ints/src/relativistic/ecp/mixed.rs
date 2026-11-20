//! Two affine nuclear directions through the complete native local operator.
//! No orbital response or relaxed energy Hessian is implied. Output matrices
//! are caller-owned; temporary admission releases on return, as in the local API.
use super::{BasisSet, Ctx, LocalTerms, Matrix, Molecule, Reservation, Result, Site};
use qemicore_tensor::{basis::SampleScalar, dual::HyperDual, reduce::sum};

/// Complete conservative local mixed-derivative peak, excluding caller inputs.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Complete operator values, two first directions and their mixed derivative.
#[derive(Debug)]
pub struct Terms {
    /// Effective attraction/ions/occupation, preserving the ordinary value API.
    pub hamiltonian: LocalTerms,
    /// First attraction derivatives in input-direction order, Ha/Bohr.
    pub attraction_first: [Matrix<f64>; 2],
    /// Mixed attraction derivative, Ha/Bohr squared.
    pub attraction_mixed: Matrix<f64>,
    /// First effective-ion repulsion derivatives, Ha/Bohr.
    pub nuclear_repulsion_first: [f64; 2],
    /// Mixed effective-ion repulsion derivative, Ha/Bohr squared.
    pub nuclear_repulsion_mixed: f64,
}

pub(crate) fn validate_directions(mol: &Molecule, directions: [&[[f64; 3]]; 2]) -> Result<()> {
    if directions
        .iter()
        .any(|d| d.len() != mol.len() || d.iter().flatten().any(|x| !x.is_finite() || x.abs() > 1.))
    {
        return Err(super::invalid(
            "require two finite Cartesian seed arrays with one [-1,1] component triple per atom",
        ));
    }
    Ok(())
}

/// Differentiate R(t,u)=R+t*a+u*b with fixed exponents/coefficients/core counts.
/// AO centres and assigned potentials move with their physical atoms. No finite
/// difference, model pairing inference or external numerical resource is used.
///
/// # Errors
/// Inherits local validation (at most 128 atoms/AOs, s/p/d, 12 primitives), plus
/// bounded finite seed, complete-memory, cancellation and nonfinite-channel checks.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    directions: [&[[f64; 3]]; 2],
) -> Result<Terms> {
    ctx.check_cancelled()?;
    validate_directions(mol, directions)?;
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _memory = Reservation::new(ctx, 8 << 20)?;
    let hamiltonian = super::local_terms(ctx, mol, basis, sites)?;
    let mut assigned = vec![None; mol.len()];
    for site in sites {
        assigned[site.atom] = Some(site.potential);
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            std::array::from_fn(|d| {
                HyperDual::directions(p[d], directions[0][i][d], directions[1][i][d])
            })
        })
        .collect();
    let values = super::attraction_at(
        ctx,
        basis,
        &assigned,
        &hamiltonian.effective_charges,
        &positions,
    )?;
    let n = basis.n_functions();
    let mut first = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    let mut mixed = Matrix::zeros(n, n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            let v = values.get(i, j);
            if !v.is_finite() {
                return Err(super::directional_numeric());
            }
            first[0].set(i, j, v.value.derivative);
            first[1].set(i, j, v.derivative.value);
            mixed.set(i, j, v.derivative.derivative);
        }
    }
    let (nuclear_repulsion_first, nuclear_repulsion_mixed) =
        repulsion(ctx, mol, &hamiltonian.effective_charges, directions)?;
    ctx.check_cancelled()?;
    Ok(Terms {
        hamiltonian,
        attraction_first: first,
        attraction_mixed: mixed,
        nuclear_repulsion_first,
        nuclear_repulsion_mixed,
    })
}

fn repulsion(
    ctx: &Ctx,
    mol: &Molecule,
    charges: &[u32],
    directions: [&[[f64; 3]]; 2],
) -> Result<([f64; 2], f64)> {
    let mut first = [Vec::new(), Vec::new()];
    let mut mixed = Vec::new();
    for i in 0..mol.len() {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r = mol.atoms[i].position.distance(&mol.atoms[j].position);
            let p = mol.atoms[i].position;
            let q = mol.atoms[j].position;
            let unit = [(p.x - q.x) / r, (p.y - q.y) / r, (p.z - q.z) / r];
            let a = std::array::from_fn::<_, 3, _>(|d| directions[0][i][d] - directions[0][j][d]);
            let b = std::array::from_fn::<_, 3, _>(|d| directions[1][i][d] - directions[1][j][d]);
            let ua = sum(&std::array::from_fn::<_, 3, _>(|d| unit[d] * a[d]));
            let ub = sum(&std::array::from_fn::<_, 3, _>(|d| unit[d] * b[d]));
            let ab = sum(&std::array::from_fn::<_, 3, _>(|d| a[d] * b[d]));
            let z = f64::from(charges[i]) * f64::from(charges[j]);
            first[0].push(-z * ua / r / r);
            first[1].push(-z * ub / r / r);
            mixed.push(z * (3. * ua * ub - ab) / r / r / r);
        }
    }
    let first = first.map(|v| sum(&v));
    let mixed = sum(&mixed);
    if first.iter().any(|v| !v.is_finite()) || !mixed.is_finite() {
        return Err(super::directional_numeric());
    }
    Ok((first, mixed))
}
