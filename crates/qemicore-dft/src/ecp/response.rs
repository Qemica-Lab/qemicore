//! Native valence KS response with one actual retained functional and grid.
//! Physical nuclei define quadrature, valence densities define XC; no core
//! reconstruction, external runtime or repeated SCF per nuclear direction.
use super::Spin;
use crate::{
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    xc::{XcIntegrator, geometry},
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Molecule;
use qemicore_scf::model::ks::{self, response as native};
use qemicore_tensor::dense::Matrix;

mod contribution;
pub mod hessian;
pub use super::gradient::Settings;
use contribution::{Contribution, Prepared};
pub use native::Response;

/// Shape-only conservative admission; contribution/basis caller inputs excluded.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Whether additional spatial tables for mixed XC curvature are prepared.
    pub second_order: bool,
    /// Actual model/callback controls with conservative grid-derived quotas.
    pub settings: native::Settings,
    /// Native reference/response plan using the unpruned point upper bound.
    pub native: native::WorkPlan,
    /// Requested radial/angular/pruning controls.
    pub grid: GridSettings,
    /// Unpruned maximum point count, not an integration-error certificate.
    pub max_points: usize,
    /// Temporary grid-construction and capacity-growth admission.
    pub grid_bytes: u64,
    /// Upper bound on retained physical geometry and GGA tables, also for LDA.
    pub xc_storage_bytes: u64,
    /// Complete grid/table/reference construction peak.
    pub construction_bytes: u64,
    /// Upper bound on live reference plus one complete response peak.
    pub response_bytes: u64,
    /// Larger construction/response admission class, not process RSS.
    pub memory_bytes: u64,
}

/// One model KS reference owning its actual geometry-prepared XC contribution.
#[derive(Debug)]
pub struct Reference<'a> {
    native: native::Reference<'a, Contribution<'a>>,
    plan: WorkPlan,
}

/// Plan without grid construction, radial integration, SCF or functional calls.
/// Conservatively prices GGA even for LDA and keeps reviewed grid metadata.
/// # Errors
/// Inherits native KS derivative and grid domains, memory/size/cancellation guards.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    grid: GridSettings,
) -> Result<WorkPlan> {
    let energy = super::work_plan(ctx, mol, basis, sites, controls.energy, spin, grid)?;
    let n = energy.native.integrals.functions;
    let p = energy.max_points;
    let kernel = XcIntegrator::estimate_response_workspace(n, p, false)?;
    let mut ks = energy.settings;
    ks.contribution_workspace_bytes = ks.contribution_workspace_bytes.max(kernel);
    let settings = native::Settings {
        ks,
        derivative_tolerance: controls.derivative_tolerance,
        nuclear_workspace_bytes: geometry::Integrator::estimate_workspace_bytes(
            n,
            p,
            mol.len(),
            false,
        )?,
    };
    let native = native::work_plan(ctx, mol, basis, sites, settings, spin, kernel)?;
    let add = |a: u64, b: u64| {
        a.checked_add(b)
            .filter(|&v| isize::try_from(v).is_ok())
            .ok_or_else(|| super::invalid("response admission overflow"))
    };
    // n/atoms<=32 and radial<=90, degree<=41 already checked above. 80 bytes
    // per AO/point funds values, gradients and all six spatial Hessian entries.
    // Existing grid_bytes covers vector capacity growth and physical partition.
    let xc_storage_bytes = add(energy.grid_bytes, 80 * (n * p) as u64 + 8 * n as u64)?;
    let sampling = (16 * 1024 * p.div_ceil(256) as u64)
        .max(40 * mol.len() as u64)
        .max(1 << 20);
    let construction_bytes = add(xc_storage_bytes, sampling)?
        .max(add(xc_storage_bytes, native.construction_bytes)?)
        .max(energy.grid_bytes);
    let retained = add(
        xc_storage_bytes,
        native::REFERENCE_BYTES + native.native.ks.result_bytes,
    )?;
    let response_bytes = add(retained, native.directional_bytes)?;
    Ok(WorkPlan {
        second_order: false,
        settings,
        native,
        grid,
        max_points: p,
        grid_bytes: energy.grid_bytes,
        xc_storage_bytes,
        construction_bytes,
        response_bytes,
        memory_bytes: construction_bytes.max(response_bytes),
    })
}

impl<'a> Reference<'a> {
    /// Build physical quadrature and converge one actual valence RKS/UKS state.
    /// The same owned functional/grid/basis tables serve every subsequent call.
    /// Custom functional persistent storage is caller-funded; its consistency
    /// and immutability remain implementor obligations, not a name/hash claim.
    /// # Errors
    /// Refuses invalid domains/metadata, sampling/refinement/SCF failures,
    /// insufficient complete admission and cancellation without partial output.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        sites: &'a [Site<'a>],
        controls: Settings,
        spin: Spin,
        functional: Box<dyn Functional>,
        grid: GridSettings,
    ) -> Result<Self> {
        let plan = work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
        Self::build(ctx, mol, basis, sites, &plan, spin, functional)
    }

    fn build(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        sites: &'a [Site<'a>],
        plan: &WorkPlan,
        spin: Spin,
        functional: Box<dyn Functional>,
    ) -> Result<Self> {
        ctx.memory().check(plan.construction_bytes)?;
        let stage = ctx.stage("dft/ecp/response");
        let points = {
            let owner = ctx
                .child("dft/ecp/response/grid")
                .reserve_memory(plan.grid_bytes)?;
            MolecularGrid::build(&owner, mol, plan.grid)?
        };
        let xc = if plan.second_order {
            Prepared::Second(geometry::second::Integrator::new(
                ctx, functional, points, basis,
            )?)
        } else {
            Prepared::First(geometry::Integrator::new(ctx, functional, points, basis)?)
        };
        let native = native::Reference::new(
            ctx,
            mol,
            basis,
            sites,
            plan.settings,
            spin,
            Contribution { xc },
        )?;
        drop(stage);
        ctx.check_cancelled()?;
        Ok(Self {
            native,
            plan: *plan,
        })
    }

    /// Actual immutable valence KS state, not an ordinary all-electron reference.
    #[must_use]
    pub fn state(&self) -> &ks::KohnSham<'_> {
        self.native.state()
    }
    /// Actual owned functional, physical grid and atom-attached basis tables.
    #[must_use]
    pub fn integrator(&self) -> &geometry::Integrator<'a> {
        self.native.contribution().xc.first_order()
    }
    /// Pre-grid conservative construction and response plan.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        self.plan
    }
    /// Actual native quote using the retained (possibly pruned) grid point count.
    #[must_use]
    pub fn native_work_plan(&self) -> native::WorkPlan {
        self.native.work_plan()
    }
    /// Physical unshifted spin Focks, including actual XC.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.native.fock()
    }
    /// Physical total Pulay multiplier.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        self.native.weighted_density()
    }
    /// Common AO overlap.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        self.native.overlap()
    }
    /// Relax one nuclear direction without rebuilding the functional or SCF.
    /// Basis centres, grid points and Becke weights move together. No numerical
    /// difference, core reconstruction, root/stability or accuracy certificate.
    /// Existing XC cutoffs are differentiated piecewise; finite displacements
    /// crossing a cutoff need not agree with this local derivative.
    /// # Errors
    /// Propagates native model/CPKS, functional/kernel, memory/cancellation guards.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        self.native.directional(direction)
    }
}
