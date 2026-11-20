//! Native reference-density bond indices and cache freshness.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        bond_order::{BondOrderBlock, BondOrderPair, BondOrderResult},
        job::JobSpec,
        result::CalcResult,
    },
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

#[cfg(test)]
mod tests;

/// Converted pair storage has a separate lifetime from the native analysis.
#[derive(Debug)]
pub(crate) struct Owned {
    value: BondOrderResult,
    memory: Ctx,
}

impl Owned {
    pub(crate) fn into_parts(self) -> (BondOrderResult, Ctx) {
        (self.value, self.memory)
    }
}

/// Pair collection/conversion headroom and bounded descriptive strings.
pub(crate) fn output_bytes(atoms: usize) -> Result<u64> {
    let pairs = qemicore_props::bond_order::pair_count(atoms)?;
    u64::try_from(pairs)
        .ok()
        .and_then(|n| n.checked_mul(128))
        .and_then(|n| n.checked_add(16_384))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "task.bond_orders".into(),
            message: "output storage size overflow".into(),
        })
}

const DENSITY: &str = "scf-reference-spin-summed";
const MODEL: &str = "Dimensionless, basis-dependent population indices, not observables or bond classifications. Mayer includes the spin-difference density term; Lowdin-Wiberg uses total density only (not NBO/NAO). All unordered zero-based atom pairs are retained, including zeros and negative Mayer indices. MP2 jobs use the SCF reference density, not a correlated density. No physical error certificate, overlap-root derivative, ECP core reconstruction or relativistic picture change is supplied.";

fn input_bytes(n: usize) -> Result<u64> {
    n.checked_mul(n)
        .and_then(|x| x.checked_mul(8))
        .and_then(|x| {
            n.checked_mul(size_of::<usize>())
                .and_then(|y| x.checked_add(y))
        })
        .and_then(|x| x.checked_add((1 << 20) - 1))
        .and_then(|x| u64::try_from(x).ok())
        .map(|x| (x >> 20).max(1) << 20)
        .ok_or_else(|| QError::InvalidInput {
            field: "task.bond_orders".into(),
            message: "workspace size overflow".into(),
        })
}

pub(crate) fn workspace_bytes(n: usize, atoms: usize) -> Result<u64> {
    qemicore_props::bond_order::workspace_bytes(n, atoms)?
        .checked_add(input_bytes(n)?)
        .ok_or_else(|| QError::InvalidInput {
            field: "task.bond_orders".into(),
            message: "workspace size overflow".into(),
        })
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    total: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    overlap: &Matrix<f64>,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(output_bytes(mol.len())?)?;
    let calculated = (|| {
        let work = ctx.reserve_memory(workspace_bytes(total.rows(), mol.len())?)?;
        calculate(&work, mol, basis, total, spins, overlap)
    })();
    let value = match calculated {
        Ok(data) => BondOrderResult::Computed { data },
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => BondOrderResult::Unavailable { error },
    };
    ctx.check_cancelled()?;
    Ok(Owned { value, memory })
}

fn calculate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    total: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    overlap: &Matrix<f64>,
) -> Result<BondOrderBlock> {
    ctx.check_cancelled()?;
    let n = total.rows();
    let representation = qemicore_basis::view::GaussianBasis::new(ctx, basis)?;
    if representation.dimension() != n {
        return Err(QError::InvalidInput {
            field: "task.bond_orders".into(),
            message: "density and basis function counts differ".into(),
        });
    }
    ctx.memory().check(workspace_bytes(n, mol.len())?)?;
    let _inputs = Reservation::new(ctx, input_bytes(n)?)?;
    // The admitted n-element owner buffer must not grow while flattening a
    // shell iterator whose size hint does not expose the validated dimension.
    let mut owners = Vec::with_capacity(n);
    for shell in representation.shells() {
        ctx.check_cancelled()?;
        owners.extend(std::iter::repeat_n(shell.atom, shell.size()));
    }
    let spin = spins
        .map(|(alpha, beta)| {
            if alpha.rows() != n || alpha.cols() != n || beta.rows() != n || beta.cols() != n {
                return Err(QError::InvalidInput {
                    field: "task.bond_orders".into(),
                    message: "spin density shape mismatch".into(),
                });
            }
            let mut difference = Matrix::zeros(n, n);
            for i in 0..n {
                ctx.check_cancelled()?;
                for j in 0..n {
                    difference.set(i, j, alpha.get(i, j) - beta.get(i, j));
                }
            }
            Ok(difference)
        })
        .transpose()?;
    let native = qemicore_props::bond_order::analyze(
        ctx,
        total,
        spin.as_ref(),
        overlap,
        &owners,
        mol.len(),
    )?;
    Ok(BondOrderBlock {
        method: qemicore_props::bond_order::METHOD.into(),
        density: DENSITY.into(),
        unit: "dimensionless".into(),
        atoms: native.atoms,
        functions: native.functions,
        electrons: native.electrons,
        spin_electrons: native.spin_electrons,
        overlap_root_residual: native.overlap_root_residual,
        pairs: native
            .pairs()
            .iter()
            .map(|p| BondOrderPair {
                atoms: p.atoms,
                mayer: p.mayer,
                mayer_spin: p.mayer_spin,
                wiberg_lowdin: p.wiberg_lowdin,
            })
            .collect(),
        model: MODEL.into(),
    })
}

pub(crate) fn is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    if !spec.task.bond_orders {
        return true;
    }
    let Some(BondOrderResult::Computed { data }) =
        result.props.as_ref().and_then(|p| p.bond_orders.as_ref())
    else {
        return false;
    };
    // A level chosen by task.target is in the resolved spec, not the caller's.
    let Ok(resolved) = crate::settings::resolve(spec) else {
        return false;
    };
    let Ok(mol) = crate::settings::molecule_of(&resolved.spec) else {
        return false;
    };
    let Ok(count) = qemicore_props::bond_order::pair_count(mol.len()) else {
        return false;
    };
    let Ok(basis) = BasisSet::build(
        &crate::settings::largest_rung(&resolved.spec.method.basis),
        &mol,
    ) else {
        return false;
    };
    data.method == qemicore_props::bond_order::METHOD
        && data.density == DENSITY
        && data.model == MODEL
        && data.unit == "dimensionless"
        && data.atoms == mol.len()
        && data.functions == basis.n_functions()
        && data.electrons.is_finite()
        && data.spin_electrons.is_none_or(f64::is_finite)
        && data.overlap_root_residual.is_finite()
        && data.overlap_root_residual >= 0.0
        && data.pairs.len() == count
        && data
            .pairs
            .iter()
            .zip((0..mol.len()).flat_map(|a| (a + 1..mol.len()).map(move |b| [a, b])))
            .all(|(p, atoms)| {
                p.atoms == atoms
                    && p.mayer.is_finite()
                    && p.mayer_spin.is_finite()
                    && (data.spin_electrons.is_some() || p.mayer_spin == 0.0)
                    && p.wiberg_lowdin.is_finite()
                    && p.wiberg_lowdin >= 0.0
            })
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"request": "task.bond_orders = true", "method": qemicore_props::bond_order::METHOD,
        "density": DENSITY, "model": MODEL, "external_runtime": false})
}
