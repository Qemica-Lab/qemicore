//! Ordinary charge/spin output lifetime, independent of contraction scratch.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, schema::result::Properties};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_props::population::owned::{self, Scheme};

/// Distinct parent-funded output families travel together through outer consumers.
#[derive(Debug)]
pub(super) struct OutputMemory {
    pub(super) _populations: Ctx,
    pub(super) multipoles: Option<Ctx>,
    pub(super) bond_orders: Option<Ctx>,
    pub(super) stockholder: Option<Ctx>,
    pub(super) becke: Option<Ctx>,
    pub(super) ionic: Option<Ctx>,
    pub(super) bader: Option<Ctx>,
    pub(super) resp: Option<Ctx>,
    pub(super) localized: Option<Ctx>,
    pub(super) irreps: Option<Ctx>,
}

/// Two results coexist while an accuracy-contract rung is replaced. This owner
/// stays at the outer ordinary job, through all subsequent consumers. Older
/// results have been dropped by the time the next successful rung is installed.
#[derive(Default)]
pub(super) struct Memory {
    current: Option<OutputMemory>,
    previous: Option<OutputMemory>,
}

impl Memory {
    pub(super) fn retain_irreps(&mut self, memory: Option<Ctx>) {
        self.current
            .as_mut()
            .expect("orbital labels require current populations")
            .irreps = memory;
    }

    pub(super) fn retain_localized(&mut self, memory: Option<Ctx>) {
        self.current
            .as_mut()
            .expect("localized descriptors require current populations")
            .localized = memory;
    }

    pub(super) fn begin(&mut self) {
        // The caller has now installed the last returned result. Only that
        // current result may coexist with the next computation.
        self.previous = None;
    }

    pub(super) fn accept(
        &mut self,
        result: Result<(Properties, OutputMemory)>,
    ) -> Result<Option<Properties>> {
        match result {
            Ok((properties, memory)) => {
                self.previous = self.current.replace(memory);
                Ok(Some(properties))
            }
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => Err(error),
            Err(_) => Ok(None),
        }
    }
}

/// Up to four returned vectors (Mulliken, Lowdin, spin and ESP), allowing
/// twofold collection capacity for each plus fixed document/string headroom.
pub(crate) fn output_bytes(atoms: usize) -> Result<u64> {
    u64::try_from(atoms)
        .ok()
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| QError::Numeric {
            operation: "population".into(),
            message: "ordinary population output size overflow".into(),
        })
}

/// The overlap matrix kept after its integral workspace has been returned.
pub(super) fn overlap_matrix_bytes(functions: usize) -> Result<u64> {
    u64::try_from(functions)
        .ok()
        .and_then(|n| n.checked_mul(n))
        .and_then(|v| v.checked_mul(8))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| QError::Numeric {
            operation: "population".into(),
            message: "retained overlap matrix size overflow".into(),
        })
}

/// The stage's own peak and two output sets.
/// Inputs and other property/SCF consumers have separate planning allowances.
///
/// The stage runs in two parts. The overlap's integral workspace funds the
/// Mulliken, Lowdin and spin contractions, of which Lowdin's is the largest.
/// It is returned before anything later reserves, and the moments then run
/// beside the retained overlap matrix alone. The ordinary quote is the larger
/// part, with the current result's outputs and those of a replaced
/// accuracy-contract rung.
///
/// An ESP fit, bond indices and compact multipoles also run in the second
/// part, one at a time. A larger one replaces the ordinary scratch, the Lowdin
/// contraction's or the moments', and the quote grows by the difference. That
/// is the stage's peak when the second part sets the ordinary one. When the
/// first part does, the quote stays above the option's own peak by the first
/// part's lead, 938 bytes for water in STO-3G.
pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    multipoles: Option<&qemicore_common::schema::job::MultipoleSpec>,
    bond_orders: bool,
    esp: Option<qemicore_props::esp::Scheme>,
    moving_geometry: bool,
) -> Result<u64> {
    let overflow = || QError::Numeric {
        operation: "population".into(),
        message: "ordinary population workspace size overflow".into(),
    };
    let lowdin = owned::workspace_bytes(Scheme::Lowdin, basis, mol)?;
    let ordinary = lowdin.max(qemicore_props::native_moments::workspace_bytes(
        ctx, mol, basis,
    )?);
    // What is held beside that scratch at the ordinary peak: the retained
    // matrix, or the integral workspace by as much as the first part leads.
    let beside = MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?
        .checked_add(lowdin)
        .ok_or_else(overflow)?
        .saturating_sub(ordinary)
        .max(overlap_matrix_bytes(basis.n_functions())?);
    let mut scratch = ordinary;
    let mut output = output_bytes(mol.len())?;
    if let Some(scheme) = esp {
        // Missing radii or unsupported sampling are optional scientific
        // diagnostics. They fail before fitting, not with unpriced allocations.
        let quote = if moving_geometry {
            qemicore_props::esp::geometry_bound_workspace_bytes(mol, scheme)
        } else {
            qemicore_props::esp::workspace_bytes(mol, scheme)
        };
        if let Ok(bytes) = quote {
            scratch = scratch.max(bytes);
        }
    }
    if bond_orders {
        scratch = scratch.max(crate::bond_orders::workspace_bytes(
            basis.n_functions(),
            mol.len(),
        )?);
        output = output
            .checked_add(crate::bond_orders::output_bytes(mol.len())?)
            .ok_or_else(|| QError::Numeric {
                operation: "population".into(),
                message: "population/bond-index output overflow".into(),
            })?;
    }
    if let Some(request) = multipoles {
        scratch = scratch.max(crate::multipoles::workspace_bytes(
            ctx, mol, basis, request,
        )?);
        output = output
            .checked_add(crate::multipoles::OUTPUT_BYTES)
            .ok_or_else(|| QError::Numeric {
                operation: "population".into(),
                message: "population/multipole output overflow".into(),
            })?;
    }
    beside
        .checked_add(scratch)
        .and_then(|v| output.checked_mul(2).and_then(|o| v.checked_add(o)))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

#[cfg(test)]
mod tests;
