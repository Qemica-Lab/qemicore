//! Canonical requests and result conversion for native compact multipoles.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::MultipoleSpec;
use qemicore_common::schema::result::{
    MultipoleBlock, MultipoleComponent, MultipoleMoment, MultipoleResult,
};
use qemicore_common::{QError, Result};
use qemicore_ints::MAX_CARTESIAN_MOMENT_RANK;
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, reduce};

pub(crate) const DENSITY: &str = "scf-spin-summed";
/// All ranks contain at most 454 components, including conversion overlap.
pub(crate) const OUTPUT_BYTES: u64 = 32_768;

#[derive(Debug)]
pub(crate) struct Owned {
    value: MultipoleResult,
    memory: Ctx,
}

impl Owned {
    pub(crate) fn into_parts(self) -> (MultipoleResult, Ctx) {
        (self.value, self.memory)
    }
}

/// Sequential native ranks and origin scratch; retained result is separate.
pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    request: &MultipoleSpec,
) -> Result<u64> {
    let request = canonical(request)?;
    let mut peak = origin_bytes(mol)?;
    for rank in request.ranks {
        peak = peak.max(qemicore_props::multipole::owned::workspace_bytes(
            ctx, mol, basis, rank,
        )?);
    }
    Ok(peak)
}

pub(crate) fn canonical(request: &MultipoleSpec) -> Result<MultipoleSpec> {
    if request.ranks.is_empty()
        || request.ranks.len() > usize::from(MAX_CARTESIAN_MOMENT_RANK)
        || request
            .ranks
            .iter()
            .any(|r| !(1..=MAX_CARTESIAN_MOMENT_RANK).contains(r))
    {
        return Err(invalid(
            "ranks",
            "provide a nonempty list of unique ranks from 1 through 12",
        ));
    }
    let mut result = request.clone();
    result.ranks.sort_unstable();
    if result.ranks.windows(2).any(|r| r[0] == r[1]) {
        return Err(invalid("ranks", "duplicate ranks are not allowed"));
    }
    if let Some(origin) = result.origin_bohr.as_mut() {
        if origin.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "origin_bohr",
                "expected finite coordinates in bohr",
            ));
        }
        for v in origin {
            if *v == 0.0 {
                *v = 0.0;
            }
        }
    }
    Ok(result)
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    request: &MultipoleSpec,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(OUTPUT_BYTES)?;
    let value = match calculate(ctx, mol, basis, density, request) {
        Ok(data) => MultipoleResult::Computed { data },
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => MultipoleResult::Unavailable {
            ranks: request.ranks.clone(),
            error,
        },
    };
    ctx.check_cancelled()?;
    Ok(Owned { value, memory })
}

fn calculate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    request: &MultipoleSpec,
) -> Result<MultipoleBlock> {
    ctx.check_cancelled()?;
    let request = canonical(request)?;
    mol.validate()?;
    // The caller retains OUTPUT_BYTES through conversion and all later consumers.
    let origin_bohr = match request.origin_bohr {
        Some(origin) => origin,
        None => centre_of_charge(ctx, mol)?,
    };
    let origin = Point::bohr(origin_bohr[0], origin_bohr[1], origin_bohr[2]);
    let mut moments = Vec::with_capacity(request.ranks.len());
    for &rank in &request.ranks {
        ctx.check_cancelled()?;
        let owned =
            qemicore_props::multipole::owned::native(ctx, mol, basis, density, rank, origin)?;
        let moment = owned.value();
        moments.push(MultipoleMoment {
            rank,
            unit: format!("e*bohr^{rank}"),
            components: moment
                .components()
                .iter()
                .map(|c| MultipoleComponent {
                    powers: c.powers,
                    raw_au: c.raw_au,
                    traceless_au: c.traceless_au,
                })
                .collect(),
        });
    }
    Ok(MultipoleBlock {
        convention: qemicore_props::multipole::CONVENTION.into(),
        density: DENSITY.into(),
        origin_kind: origin_kind(&request).into(),
        origin_bohr,
        moments,
    })
}

// Unlike the general Reservation helper, this owns storage below the default
// accounting threshold. Drop still releases it on every `?` or early return.
struct ResultStorage<'a> {
    ctx: &'a Ctx,
    bytes: u64,
}
impl<'a> ResultStorage<'a> {
    fn new(ctx: &'a Ctx, bytes: u64) -> Result<Self> {
        ctx.memory().reserve(bytes)?;
        Ok(Self { ctx, bytes })
    }
}
impl Drop for ResultStorage<'_> {
    fn drop(&mut self) {
        self.ctx.memory().release(self.bytes);
    }
}

fn centre_of_charge(ctx: &Ctx, mol: &Molecule) -> Result<[f64; 3]> {
    // Stable, fixed-index reductions with only one atom-vector on the heap.
    let bytes = origin_bytes(mol)?;
    let _scratch = ResultStorage::new(ctx, bytes)?;
    let mut terms: Vec<_> = mol.atoms.iter().map(|a| f64::from(a.z)).collect();
    let charge = reduce::sum(&terms);
    let mut origin = [0.0; 3];
    for d in 0..3 {
        ctx.check_cancelled()?;
        for (slot, atom) in terms.iter_mut().zip(&mol.atoms) {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            *slot = (f64::from(atom.z) / charge) * r[d];
        }
        origin[d] = reduce::sum(&terms);
    }
    if origin.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "multipoles::origin".into(),
            message: "nonfinite centre of nuclear charge".into(),
        });
    }
    Ok(origin)
}

fn origin_bytes(mol: &Molecule) -> Result<u64> {
    let atoms =
        u64::try_from(mol.len()).map_err(|_| invalid("workspace", "origin size overflow"))?;
    let blocks = u64::try_from(mol.len().div_ceil(reduce::TILE))
        .map_err(|_| invalid("workspace", "origin size overflow"))?;
    atoms
        .checked_mul(8)
        .and_then(|v| blocks.checked_mul(16).and_then(|b| v.checked_add(b)))
        .ok_or_else(|| invalid("workspace", "origin size overflow"))
}

fn origin_kind(request: &MultipoleSpec) -> &'static str {
    if request.origin_bohr.is_some() {
        "explicit-bohr"
    } else {
        "centre-of-nuclear-charge"
    }
}

pub(crate) fn is_current(result: Option<&MultipoleResult>, request: &MultipoleSpec) -> bool {
    let Ok(request) = canonical(request) else {
        return false;
    };
    let Some(MultipoleResult::Computed { data }) = result else {
        return false;
    };
    data.convention == qemicore_props::multipole::CONVENTION
        && data.density == DENSITY
        && data.origin_kind == origin_kind(&request)
        && data.origin_bohr.iter().all(|v| v.is_finite())
        && request
            .origin_bohr
            .is_none_or(|o| data.origin_bohr.map(f64::to_bits) == o.map(f64::to_bits))
        && data.moments.len() == request.ranks.len()
        && data
            .moments
            .iter()
            .zip(&request.ranks)
            .all(|(moment, &rank)| {
                moment.rank == rank
                    && moment.unit == format!("e*bohr^{rank}")
                    && moment.components.len()
                        == (usize::from(rank) + 1) * (usize::from(rank) + 2) / 2
                    && moment
                        .components
                        .iter()
                        .zip(
                            (0..=rank).rev().flat_map(|x| {
                                (0..=rank - x).rev().map(move |y| [x, y, rank - x - y])
                            }),
                        )
                        .all(|(c, p)| {
                            c.powers == p && c.raw_au.is_finite() && c.traceless_au.is_finite()
                        })
            })
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("task.multipoles.{field}"),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_result_reservations_are_released_on_inner_failure_and_cancellation() {
        let mol = qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", qemicore_mol::io::Format::Xyz, 0, 1)
            .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let density = Matrix::identity(1);
        let request = MultipoleSpec {
            ranks: vec![5],
            origin_bohr: None,
        };
        for limit in [1, 32_769] {
            let ctx = Ctx::new().with_memory_limit(limit);
            let result = analyze(&ctx, &mol, &basis, &density, &request);
            assert!(matches!(result, Err(QError::MemoryExceeded { .. })));
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            analyze(&ctx, &mol, &basis, &density, &request),
            Err(QError::Cancelled { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn all_requested_ranks_fit_the_retained_result_admission() {
        let mol = qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", qemicore_mol::io::Format::Xyz, 0, 1)
            .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let request = MultipoleSpec {
            ranks: (1..=12).collect(),
            origin_bohr: None,
        };
        let bytes = OUTPUT_BYTES + workspace_bytes(&Ctx::new(), &mol, &basis, &request).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = analyze(&ctx, &mol, &basis, &Matrix::identity(1), &request).unwrap();
        assert!(is_current(Some(&result.value), &request));
        assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
        drop(result);
        let failed = analyze(&ctx, &mol, &basis, &Matrix::zeros(0, 0), &request).unwrap();
        assert!(matches!(failed.value, MultipoleResult::Unavailable { .. }));
        assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
        drop(failed);
        assert_eq!(ctx.memory().used(), 0);
    }
}
