use super::super::{self as response, BasisSet, Ctx, Molecule, Site};
use super::{
    PairRefinement, Reference, Result, Settings, WORKSPACE_BYTES, analytic, invalid, mixed, second,
};

/// Pre-SCF admission for constructing one reference and then its Hessian.
/// Caller-owned molecule, basis and potentials are not included.
#[derive(Debug, Clone, Copy)]
pub struct ExecutionPlan {
    /// Reference construction and first-response workspace requirements.
    pub reference: response::WorkPlan,
    /// Additional Hessian requirements while that reference stays charged.
    pub hessian: WorkPlan,
    /// Maximum of construction and retained-reference-plus-Hessian peaks.
    pub required_bytes: u64,
}

/// Validate and price a model Hessian before constructing an SCF reference.
///
/// Reuses bounded local-operator validation and scalar-sized integral planners;
/// no radial quadrature, ERI assembly, SCF or response solve is performed. Raw
/// projector terms (including zeros) determine retained report storage. Only
/// planning scratch must fit the context: the returned execution quote may exceed
/// its ceiling. This is not a rank, convergence or physical-accuracy certificate.
///
/// # Errors
/// Inherits reference/mixed domain and threshold validation, checked sizing,
/// bounded planning-memory admission and cancellation. Inputs remain caller-owned.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    reference_settings: response::Settings,
    settings: Settings,
) -> Result<ExecutionPlan> {
    for_family(ctx, mol, basis, sites, reference_settings, settings, false)
}

pub(in crate::model::response) fn for_family(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    reference_settings: response::Settings,
    settings: Settings,
    restricted: bool,
) -> Result<ExecutionPlan> {
    ctx.check_cancelled()?;
    let reference =
        response::plan::for_family(ctx, mol, basis, sites, reference_settings, restricted)?;
    let mixed_integrals = mixed::work_plan(
        ctx,
        mol,
        basis,
        sites,
        reference_settings.envelope,
        mixed::Settings {
            first: reference_settings.radial,
            mixed_tolerance: settings.mixed_tolerance,
        },
    )?;
    // Validated potentials have bounded channel/term counts. Match the native
    // report topology: a zero coefficient still has a raw report; local-only
    // sites and channels with no corrections contribute none.
    let counts = sites
        .iter()
        .map(|s| {
            s.potential
                .channels()
                .iter()
                .map(|c| c.corrections().len())
                .sum()
        })
        .filter(|&n| n != 0);
    let coordinates = 3 * mol.len();
    let hessian = assemble(
        reference,
        mixed_integrals,
        coordinates,
        output_bytes(coordinates, counts)?,
    )?;
    let required_bytes = reference
        .construction_bytes
        .max(add(response::REFERENCE_BYTES, hessian.additional_bytes)?);
    ctx.check_cancelled()?;
    Ok(ExecutionPlan {
        reference,
        hessian,
        required_bytes,
    })
}

/// Complete additional Hessian admission while the reference remains charged.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Number of atom-major Cartesian first-response systems.
    pub coordinates: usize,
    /// Number of unordered mixed Cartesian pairs, including the diagonal.
    pub pairs: usize,
    /// Native scalar-priced mixed radial workspace and bookkeeping.
    pub mixed_integrals: mixed::WorkPlan,
    /// Retained matrices and all directional/pair/raw-term reports, until drop.
    pub output_bytes: u64,
    /// Full additional peak, including output, compact directions and kernels.
    pub additional_bytes: u64,
}

impl Reference<'_> {
    /// Price a full Hessian without radial quadrature, response or another SCF.
    /// Output pricing covers every raw term report, not just the 3N-square matrix.
    /// Caller inputs and this live reference are additional. Quotes are logical
    /// buffer allowances, not RSS or convergence/stability predictions.
    ///
    /// # Errors
    /// Inherits mixed planning/threshold validation, checked sizing, cancellation
    /// and bounded planning-memory admission. First-order controls cannot change.
    pub fn hessian_work_plan(&self, settings: Settings) -> Result<WorkPlan> {
        self.ctx.check_cancelled()?;
        let mixed_integrals = mixed::work_plan(
            self.ctx,
            self.mol,
            self.basis,
            self.sites,
            self.settings.envelope,
            self.mixed_settings(settings),
        )?;
        let coordinates = 3 * self.mol.len();
        let counts = self
            .state
            .model()
            .refinement
            .iter()
            .map(|r| r.value.terms.len());
        let plan = assemble(
            self.plan,
            mixed_integrals,
            coordinates,
            output_bytes(coordinates, counts)?,
        )?;
        self.ctx.check_cancelled()?;
        Ok(plan)
    }
}

pub(in crate::model::response) fn assemble(
    reference: response::WorkPlan,
    mixed_integrals: mixed::WorkPlan,
    coordinates: usize,
    output_bytes: u64,
) -> Result<WorkPlan> {
    if mixed_integrals.first != reference.integrals {
        return Err(invalid(
            "mixed planner changed the reference domain or first-order mesh",
        ));
    }
    let peak = reference
        .directional_bytes
        .max(mixed_integrals.memory_bytes)
        .max(second::MODEL_WORKSPACE_BYTES);
    let additional_bytes = add(add(output_bytes, WORKSPACE_BYTES)?, peak)?;
    Ok(WorkPlan {
        coordinates,
        pairs: coordinates * (coordinates + 1) / 2,
        mixed_integrals,
        output_bytes,
        additional_bytes,
    })
}

pub(in crate::model) fn output_bytes(
    coordinates: usize,
    counts: impl Iterator<Item = usize>,
) -> Result<u64> {
    // Returned site/term vectors grow geometrically. Twice max(len,4)
    // safely prices capacity, including their minimum nonempty allocation.
    let mut sites = 0;
    let mut term_bytes = 0;
    for count in counts {
        sites += 1;
        term_bytes = add(
            term_bytes,
            mul(capacity(count)?, bytes::<analytic::TermChange>())?,
        )?;
    }
    let site_capacity = capacity(sites)?;
    let first_bytes = add(
        mul(site_capacity, bytes::<analytic::Refinement>())?,
        mul(2, term_bytes)?,
    )?;
    let pair_bytes = add(
        bytes::<PairRefinement>(),
        add(
            mul(site_capacity, bytes::<mixed::Refinement>())?,
            mul(4, term_bytes)?,
        )?,
    )?;
    let coordinates = coordinates as u64;
    let pairs = mul(coordinates, add(coordinates, 1)?)? / 2;
    let reports_bytes = add(mul(coordinates, first_bytes)?, mul(pairs, pair_bytes)?)?;
    let mib = 1 << 20;
    mul(add(add(mib, reports_bytes)?, mib - 1)? / mib, mib)
}

fn bytes<T>() -> u64 {
    size_of::<T>() as u64
}
fn capacity(n: usize) -> Result<u64> {
    if n == 0 {
        Ok(0)
    } else {
        mul(2, n.max(4) as u64)
    }
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| invalid("Hessian memory quote overflow"))
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("Hessian memory quote overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_quote_scales_with_all_raw_terms_and_pairs_and_checks_overflow() {
        let counts = [24; 32];
        let quote = output_bytes(96, counts.into_iter()).unwrap();
        let payload_floor = 4656 * 32 * 4 * 24 * bytes::<analytic::TermChange>();
        assert!(quote > payload_floor);
        assert!(quote > output_bytes(6, counts.into_iter()).unwrap());
        assert!(quote > output_bytes(96, [24].into_iter()).unwrap());
        assert!(output_bytes(usize::MAX, counts.into_iter()).is_err());
        assert_eq!(quote % (1 << 20), 0);
    }
}
