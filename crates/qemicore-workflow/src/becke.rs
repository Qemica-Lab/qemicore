//! Native size-adjusted Becke fuzzy-cell populations on a molecular grid.
//!
//! The quadrature weight already includes its owning centre's partition.
//! Each population additionally integrates w_A rho over the *whole* molecular
//! grid, not only the points owned by A. This partitions the same discrete
//! electron count among atoms without rescaling it to the expected count.
//! Grid integration errors and the choice of Bragg-Slater radii affect charges;
//! neither a small count discrepancy nor a partition defines observable charges.
//! Becke, J. Chem. Phys. 88, 2547 (1988), DOI 10.1063/1.454033.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{job::GridSpec, result::BeckeBlock},
};
use qemicore_dft::{
    basis_eval,
    grid::{GridSettings, MolecularGrid, becke::PartitionScratch},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Real, reduce};

/// Versioned radii, partition, quadrature and reduction convention.
pub const METHOD: &str = "becke-bragg-slater-molecular-grid/1";
const CHUNK: usize = reduce::TILE;

mod cache;
pub mod owned;
pub(crate) use cache::{data_current, is_current, requested};

/// Integrate total and optional alpha/beta density matrices in one AO basis.
/// Uses streamed basis tables and index-ordered reductions. The density may
/// come from RHF, UHF, ROHF or DFT; no atomic reference calculation is required.
/// No positivity, basis-convergence or per-atom accuracy certificate is implied.
///
/// # Errors
/// Refuses malformed molecules, basis/density mismatch, asymmetric or nonfinite
/// matrices, inconsistent spin sums, invalid grids, memory exhaustion,
/// nonfinite integration arithmetic and cancellation.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    settings: GridSettings,
) -> Result<BeckeBlock> {
    ctx.check_cancelled()?;
    validate_grid(settings)?;
    validate_density(ctx, mol, basis, density, spins)?;
    let occupation = mol.occupation()?;
    let n = mol.len();
    let nbf = basis.n_functions();
    let (points, bytes) = workspace(n, nbf, settings)?;
    ctx.memory().check(bytes)?;
    let _storage = qemicore_tensor::workspace::Reservation::new(ctx, bytes)?;
    let stage = ctx.stage("becke");
    let parent = ctx;
    let ctx = stage.ctx();
    ctx.check_cancelled()?;
    let grid = MolecularGrid::build(ctx, mol, settings)?;
    if grid.len() > points {
        return Err(numeric("grid exceeded its admitted point bound"));
    }
    let mut scratch = PartitionScratch::new(n);
    let channels = if spins.is_some() { 2 * n + 2 } else { n + 1 };
    let mut totals: Vec<Vec<f64>> = (0..channels)
        .map(|_| Vec::with_capacity(grid.len().div_ceil(CHUNK)))
        .collect();
    let mut terms = vec![vec![0.0; CHUNK]; channels];
    let mut rows = vec![0.0; nbf];
    let mut products = vec![0.0; nbf];
    for (chunk, positions) in grid.points.chunks(CHUNK).enumerate() {
        ctx.check_cancelled()?;
        // evaluate checks this allocation against the still-available memory;
        // reserve it immediately afterward for its actual lifetime.
        let values = basis_eval::evaluate(ctx, basis, positions, false)?;
        let _table = qemicore_tensor::workspace::Reservation::new(
            ctx,
            u64::try_from(values.values.len())
                .ok()
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| numeric("basis table size overflow"))?,
        )?;
        for (p, point) in positions.iter().enumerate() {
            if p % 64 == 0 {
                ctx.check_cancelled()?;
            }
            let phi = values.row(p);
            let weighted =
                grid.weights[chunk * CHUNK + p] * quadratic(density, phi, &mut rows, &mut products);
            if !weighted.is_finite() {
                return Err(numeric("nonfinite weighted density"));
            }
            let weights = grid.partition.weights_with(*point, &mut scratch)?;
            if weights
                .iter()
                .any(|w| !w.is_finite() || !(0.0..=1.0).contains(w))
            {
                return Err(numeric("nonfinite or out-of-range partition weight"));
            }
            for (a, weight) in weights.iter().enumerate() {
                terms[a][p] = weighted * weight;
            }
            terms[n][p] = weighted;
            if let Some((alpha, beta)) = spins {
                let difference = quadratic(alpha, phi, &mut rows, &mut products)
                    - quadratic(beta, phi, &mut rows, &mut products);
                let spin = grid.weights[chunk * CHUNK + p] * difference;
                if !spin.is_finite() {
                    return Err(numeric("nonfinite weighted spin density"));
                }
                for (a, weight) in weights.iter().enumerate() {
                    terms[n + 1 + a][p] = spin * weight;
                }
                terms[2 * n + 1][p] = spin;
            }
        }
        for (sum, samples) in totals.iter_mut().zip(&terms) {
            sum.push(reduce::sum(&samples[..positions.len()]));
        }
    }
    let values: Vec<_> = totals.iter().map(|v| reduce::sum(v)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite integrated population"));
    }
    let expected_electrons = f64::from(mol.n_electrons()?);
    let block = BeckeBlock {
        method: METHOD.into(),
        charges: mol
            .atoms
            .iter()
            .zip(&values)
            .map(|(a, p)| f64::from(a.z) - p)
            .collect(),
        populations: values[..n].to_vec(),
        spin: spins.map(|_| values[n + 1..=2 * n].to_vec()),
        electrons: values[n],
        expected_electrons,
        electron_difference: values[n] - expected_electrons,
        integrated_spin: spins.map(|_| values[2 * n + 1]),
        expected_spin: spins.map(|_| occupation.unpaired() as f64),
        grid: grid_spec(settings)?,
        points: grid.len(),
    };
    drop(stage);
    parent.check_cancelled()?;
    Ok(block)
}

fn quadratic<T: Real>(density: &Matrix<T>, phi: &[T], rows: &mut [T], products: &mut [T]) -> T {
    for (i, row) in rows.iter_mut().enumerate() {
        for (j, product) in products.iter_mut().enumerate() {
            *product = density.get(i, j) * phi[j];
        }
        *row = phi[i] * reduce::sum_real(products);
    }
    reduce::sum_real(rows)
}

pub(crate) fn validate_grid(grid: GridSettings) -> Result<()> {
    if grid.radial == 0
        || u32::try_from(grid.radial).is_err()
        || grid.angular_degree < 3
        || grid.angular_degree.is_multiple_of(2)
        || grid.angular_degree > u32::MAX / 3
    {
        return Err(invalid(
            "task.charge_grid",
            "requires a positive u32 radial count and odd angular degree >= 3 within grid arithmetic limits",
        ));
    }
    Ok(())
}

pub(crate) fn grid_spec(grid: GridSettings) -> Result<GridSpec> {
    Ok(GridSpec {
        preset: None,
        radial: Some(
            u32::try_from(grid.radial)
                .map_err(|_| invalid("task.charge_grid.radial", "radial count exceeds u32"))?,
        ),
        angular_degree: Some(grid.angular_degree),
        prune: Some(grid.prune),
    })
}

pub(crate) fn validate_density(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
) -> Result<()> {
    mol.validate()?;
    for (i, atom) in mol.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        for other in &mol.atoms[..i] {
            let distance2 = (atom.position.x - other.position.x).powi(2)
                + (atom.position.y - other.position.y).powi(2)
                + (atom.position.z - other.position.z).powi(2);
            if !distance2.is_finite() || distance2 <= 0.0 {
                return Err(invalid(
                    "becke.molecule",
                    "fuzzy cells require distinct centres at finite separations",
                ));
            }
        }
    }
    let nbf = basis.n_functions();
    if nbf == 0
        || basis
            .shells
            .iter()
            .any(|s| s.atom >= mol.len() || s.center != mol.atoms[s.atom].position)
    {
        return Err(invalid(
            "becke.basis",
            "requires nonempty basis centred on the supplied atoms",
        ));
    }
    let matrices = [Some(density), spins.map(|s| s.0), spins.map(|s| s.1)];
    for matrix in matrices.into_iter().flatten() {
        if matrix.rows() != nbf
            || matrix.cols() != nbf
            || matrix.as_slice().iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "becke.density",
                "requires finite conforming density matrices",
            ));
        }
        let scale = matrix
            .as_slice()
            .iter()
            .fold(0.0_f64, |a, v| a.max(v.abs()));
        for i in 0..nbf {
            if i % 64 == 0 {
                ctx.check_cancelled()?;
            }
            for j in 0..i {
                if (matrix.get(i, j) - matrix.get(j, i)).abs() > 1e-12 * scale {
                    return Err(invalid("becke.density", "density must be symmetric"));
                }
            }
        }
    }
    if let Some((a, b)) = spins {
        let scale = density
            .as_slice()
            .iter()
            .chain(a.as_slice())
            .chain(b.as_slice())
            .fold(0.0_f64, |s, v| s.max(v.abs()));
        if density
            .as_slice()
            .iter()
            .zip(a.as_slice())
            .zip(b.as_slice())
            .any(|((d, a), b)| (d - (a + b)).abs() > 1e-12 * scale)
        {
            return Err(invalid(
                "becke.density",
                "alpha plus beta must equal the total density",
            ));
        }
    }
    Ok(())
}

// A conservative live-storage ceiling: doubled growing grid vectors, four
// angular rules, partition matrices, radial arrays, channel tiles and partials.
// The streamed AO table is separately checked/reserved by the loop.
fn workspace(n: usize, nbf: usize, settings: GridSettings) -> Result<(usize, u64)> {
    let fail = || invalid("task.charge_grid", "quadrature storage size overflow");
    let degree = u64::from(settings.angular_degree.max(5));
    let angular = (degree / 2 + 1).checked_mul(degree + 1).ok_or_else(fail)?;
    let n = u64::try_from(n).map_err(|_| fail())?;
    let radial = u64::try_from(settings.radial).map_err(|_| fail())?;
    let points = n
        .checked_mul(radial)
        .and_then(|v| v.checked_mul(angular))
        .ok_or_else(fail)?;
    let channels = n
        .checked_mul(2)
        .and_then(|v| v.checked_add(2))
        .ok_or_else(fail)?;
    let parts = [
        points.checked_mul(96),
        angular.checked_mul(160),
        n.checked_mul(n).and_then(|v| v.checked_mul(16)),
        n.checked_mul(512),
        radial.checked_mul(32),
        channels
            .checked_mul(points.div_ceil(CHUNK as u64) + CHUNK as u64)
            .and_then(|v| v.checked_mul(8)),
        u64::try_from(nbf).ok().and_then(|v| v.checked_mul(16)),
        Some(4096),
    ];
    let bytes = parts
        .into_iter()
        .try_fold(0_u64, |total, v| total.checked_add(v?))
        .ok_or_else(fail)?;
    Ok((usize::try_from(points).map_err(|_| fail())?, bytes))
}

/// Complete population peak, including the separately admitted AO table.
/// Caller-owned molecule/basis/densities and returned record are additional.
pub(crate) fn workspace_bytes(n: usize, nbf: usize, settings: GridSettings) -> Result<u64> {
    validate_grid(settings)?;
    let (points, retained) = workspace(n, nbf, settings)?;
    points
        .min(CHUNK)
        .checked_mul(nbf)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| retained.checked_add(v))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("task.charge_grid", "population peak size overflow"))
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "Becke population quadrature".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn peak_quote_covers_live_table_and_checks_overflow() {
        let grid = GridSettings::coarse();
        let mol = qemicore_mol::io::xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let density = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
        let bytes = workspace_bytes(1, 1, grid).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        assert!(charges(&ctx, &mol, &basis, &density, None, grid).is_ok());
        assert_eq!(ctx.memory().used(), 0);
        assert!(workspace_bytes(usize::MAX, 1, grid).is_err());
        assert!(workspace_bytes(1, usize::MAX, grid).is_err());
    }

    #[test]
    fn density_contraction_propagates_matrix_and_orbital_duals() {
        let mut p = Matrix::zeros(2, 2);
        p.set(0, 0, Dual::variable(2.0));
        p.set(0, 1, Dual::constant(0.5));
        p.set(1, 0, Dual::constant(0.5));
        p.set(1, 1, Dual::constant(4.0));
        let phi = [Dual::variable(3.0), Dual::constant(1.0)];
        let result = quadratic(
            &p,
            &phi,
            &mut [Dual::constant(0.0); 2],
            &mut [Dual::constant(0.0); 2],
        );
        assert_eq!(result.value.to_bits(), 25.0_f64.to_bits());
        // dP00 contributes 3^2; d(phi0) contributes 2*(2*3+0.5).
        assert_eq!(result.derivative.to_bits(), 22.0_f64.to_bits());
    }
}
