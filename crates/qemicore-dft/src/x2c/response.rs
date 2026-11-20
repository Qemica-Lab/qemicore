//! First nuclear response on one actual unscreened native X2C KS reference.
//! The owned functional/grid supplies SCF, explicit geometry and density-kernel
//! terms. XC uses the untransformed two-component density; this is not full
//! relativistic DFT or a physical accuracy certificate. Explicit second-order
//! preparation additionally supports the relaxed native nuclear Hessian.

use super::{NuclearModel, Spin};
use crate::{
    functional::Functional,
    grid::MolecularGrid,
    xc::{XcIntegrator, geometry},
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, Repulsion, Screening,
    autodiff::response::{supplied, unrestricted::Terms},
    relativistic::x2c::response::Molecular,
};
use qemicore_mol::Molecule;
use qemicore_scf::{
    cphf, cpks,
    driver::{commutator_error, density_from_coefficients, trace_product},
    x2c::{
        Settings,
        ks::{self, KohnSham},
    },
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Retained native ERI provider, two physical Focks and reference checks.
pub const REFERENCE_BYTES: u64 = 12 << 20;
/// Retained complete explicit spin Focks and small contraction/seed scratch.
/// Integral, XC and CPKS outputs own separate reservations.
pub const OUTPUT_BYTES: u64 = 1 << 20;

pub mod hessian;

#[derive(Debug)]
enum Prepared<'a> {
    First(geometry::Integrator<'a>),
    Second(geometry::second::Integrator<'a>),
}

impl<'a> std::ops::Deref for Prepared<'a> {
    type Target = geometry::Integrator<'a>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::First(first) => first,
            Self::Second(second) => second.first_order(),
        }
    }
}

/// Immutable native X2C state and the actual owned geometry-prepared functional.
#[derive(Debug)]
pub struct Reference<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    xc: Prepared<'a>,
    state: KohnSham<'a>,
    fock: [Matrix<f64>; 2],
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Owned explicit and relaxed first nuclear response, independent of reference lifetime.
#[derive(Debug)]
pub struct Response<'a> {
    /// Complete X2C core/nuclear pair and native hybrid integral derivatives.
    pub integrals: Terms<'a>,
    /// Fixed-density XC energy and both physical spin-potential derivatives.
    pub xc: geometry::Response<'a>,
    /// Full explicit spin Fock derivatives, including XC but not density response.
    pub fock_explicit: [Matrix<f64>; 2],
    /// Coupled metric-transport orbital, density and full Fock derivatives.
    pub relaxed: cpks::directional::Response<'a>,
    /// Stationary total energy derivative in Ha/Bohr of the supplied seed.
    pub energy_derivative: f64,
    /// Primitive lifted-metric defect, not physical uncertainty.
    pub metric_residual: f64,
    _memory: Reservation<'a>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dft.x2c.response".into(),
        message: message.into(),
    }
}

fn sum(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("workspace overflow"))
}

impl<'a> Reference<'a> {
    /// Combined native construction, XC tables and callback admission.
    /// The caller builds the grid before this API; functional implementation-
    /// defined storage and caller-owned molecule/basis are additional. Actual
    /// grid capacities are charged on transfer, including LDA/GGA geometry tables.
    ///
    /// # Errors
    /// Refuses the native X2C/stationary domain, grid/nucleus mismatch or overflow.
    pub fn construction_workspace_bytes(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        settings: Settings,
        spin: Spin,
        nuclei: &NuclearModel,
        grid: &MolecularGrid,
        gga: bool,
    ) -> Result<u64> {
        Self::construction_peak(ctx, mol, basis, settings, spin, nuclei, grid, gga, false)
    }

    /// Combined admission for explicit second-order XC preparation and SCF.
    /// Adds LDA spatial Hessians or GGA third spatial derivatives; ordinary
    /// first-response references retain their smaller existing storage.
    /// # Errors
    /// As [`Self::construction_workspace_bytes`], including extra table bounds.
    pub fn second_order_construction_workspace_bytes(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        settings: Settings,
        spin: Spin,
        nuclei: &NuclearModel,
        grid: &MolecularGrid,
        gga: bool,
    ) -> Result<u64> {
        Self::construction_peak(ctx, mol, basis, settings, spin, nuclei, grid, gga, true)
    }

    fn construction_peak(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        settings: Settings,
        spin: Spin,
        nuclei: &NuclearModel,
        grid: &MolecularGrid,
        gga: bool,
        second: bool,
    ) -> Result<u64> {
        ctx.check_cancelled()?;
        qemicore_scf::x2c::gradient::validate_domain(mol, basis)?;
        if grid.partition.centers().len() != mol.len()
            || grid
                .partition
                .centers()
                .iter()
                .zip(&mol.atoms)
                .any(|(p, a)| *p != a.position)
        {
            return Err(invalid(
                "grid partition must match the ordered molecular nuclei",
            ));
        }
        let native =
            qemicore_scf::x2c::work_plan_with_nuclei(ctx, mol, basis, settings, spin, nuclei)?;
        let n = basis.n_functions();
        let (storage, construction) = if second {
            (
                geometry::second::Integrator::storage_bytes(grid, n, gga)?,
                geometry::second::Integrator::construction_workspace_bytes(grid, n, gga)?,
            )
        } else {
            (
                geometry::Integrator::storage_bytes(grid, n, gga)?,
                geometry::Integrator::construction_workspace_bytes(grid, n, gga)?,
            )
        };
        // For this native integrator only, the unrestricted response estimate
        // also bounds value point terms/task scratch and both returned matrices.
        let callback = XcIntegrator::estimate_response_workspace(n, grid.len(), false)?;
        Ok(sum(
            storage,
            sum(REFERENCE_BYTES, sum(native.memory_bytes, callback)?)?,
        )?
        .max(construction))
    }

    /// Retain the actual functional/grid and converge one unscreened X2C state.
    /// Dense/direct ERIs and point/Gaussian nuclei are supported. Grid topology,
    /// contractions, nuclear radii, functional parameters and occupations stay
    /// fixed during response. Distinct grid centres are required even for
    /// Gaussian nuclei. No ordinary molecular reference is constructed.
    ///
    /// # Errors
    /// Applies combined admission and native 32-atom/AO, 128-expanded-AO,
    /// s/p/d, 12-primitive, full-rank bounds. Propagates XC/SCF failures;
    /// rejects inconsistent energy, spin Focks, orbital frame or stationarity.
    /// Custom functionals must supply consistent values and density kernels.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        settings: Settings,
        spin: Spin,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        nuclei: &NuclearModel,
    ) -> Result<Self> {
        Self::build(
            ctx, mol, basis, settings, spin, functional, grid, nuclei, false,
        )
    }

    /// Converge one native KS state with the actual XC tables needed by Hessians.
    /// This explicitly adds second-order geometry storage. No later functional,
    /// basis or grid substitution or additional SCF is needed by [`Self::hessian`].
    /// # Errors
    /// As [`Self::new`], plus combined second-order table construction admission.
    pub fn new_second_order(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        settings: Settings,
        spin: Spin,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        nuclei: &NuclearModel,
    ) -> Result<Self> {
        Self::build(
            ctx, mol, basis, settings, spin, functional, grid, nuclei, true,
        )
    }

    fn build(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        settings: Settings,
        spin: Spin,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        nuclei: &NuclearModel,
        second: bool,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let exchange = functional.exact_exchange();
        if !(0.0..=1.0).contains(&exchange) {
            return Err(invalid("exact exchange must be finite and in [0,1]"));
        }
        ctx.memory().check(Self::construction_peak(
            ctx,
            mol,
            basis,
            settings,
            spin,
            nuclei,
            &grid,
            functional.needs_gradient(),
            second,
        )?)?;
        let stage = ctx.stage("x2c/ks-response-reference");
        ctx.check_cancelled()?;
        let xc = if second {
            Prepared::Second(geometry::second::Integrator::new(
                ctx, functional, grid, basis,
            )?)
        } else {
            Prepared::First(geometry::Integrator::new(ctx, functional, grid, basis)?)
        };
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let state = ks::run_unscreened_with_nuclei(
            ctx,
            mol,
            basis,
            settings,
            spin,
            xc.integrator(),
            nuclei,
        )?;
        let screening = Screening { threshold: 0. };
        let eri = if settings.direct {
            Repulsion::Direct(Direct::new(ctx, basis, screening)?)
        } else {
            Repulsion::Dense(MdEngine.eri_dense(ctx, basis, screening, Derivative::Value)?)
        };
        let fock = physical_fock(ctx, &state, &eri, &xc)?;
        let result = Self {
            mol,
            basis,
            xc,
            state,
            fock,
            eri,
            _memory: memory,
        };
        result.validate_state()?;
        drop(stage);
        ctx.check_cancelled()?;
        Ok(result)
    }

    /// Distinct immutable native KS state, not an ordinary HF/property reference.
    #[must_use]
    pub fn state(&self) -> &KohnSham<'a> {
        &self.state
    }

    /// Physical unscreened AO Focks including the actual XC potentials.
    #[must_use]
    pub fn fock(&self) -> &[Matrix<f64>; 2] {
        &self.fock
    }

    /// Actual immutable functional, grid and geometry tables used by SCF/response.
    #[must_use]
    pub fn integrator(&self) -> &geometry::Integrator<'a> {
        &self.xc
    }

    /// Peak additional storage beyond the live reference; independent of threads.
    /// Includes X2C preparation/direction, integral traversal, both-spin XC
    /// geometry response, CPKS and 16 MiB native ERI-provider scratch. Only
    /// complete explicit, integral, XC and CPKS outputs remain charged on return.
    /// # Errors
    /// Refuses checked-size overflow or unavailable native callback estimates.
    pub fn workspace_bytes(&self) -> Result<u64> {
        let retained = sum(OUTPUT_BYTES, supplied::OUTPUT_BYTES)?;
        let geometry = sum(retained, self.xc.workspace_bytes(false)?)?;
        let solver = sum(
            sum(retained, self.xc.output_bytes(false)?)?,
            sum(
                cpks::directional::workspace_bytes(self.basis.n_functions(), self.xc.integrator())?,
                16 << 20,
            )?,
        )?;
        // 1 MiB outer + 9 MiB molecular + 38 MiB first X2C derivative.
        Ok((48 << 20).max(geometry).max(solver))
    }

    /// Solve a nuclear direction without another SCF or displaced evaluation.
    /// One finite dimensionless seed per atom selects derivatives per Bohr.
    /// Atoms, basis centres, grid points and Becke weights move together.
    /// Density/XC and two-electron picture change remain omitted explicitly.
    ///
    /// # Errors
    /// Refuses bad seeds, changed exchange fraction, inconsistent reference
    /// values, asymmetric restricted perturbations, failed CPKS, memory or
    /// cancellation. Smooth roots/cutoff branches are required, not certified.
    pub fn directional<'out>(
        &self,
        ctx: &'out Ctx,
        direction: &[[f64; 3]],
    ) -> Result<Response<'out>> {
        ctx.check_cancelled()?;
        if direction.len() != self.mol.len() || direction.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("one finite dimensionless seed per atom required"));
        }
        self.check_exchange()?;
        ctx.memory().check(self.workspace_bytes()?)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let stage = ctx.stage("x2c/ks-response");
        ctx.check_cancelled()?;
        let densities = [&self.state.alpha().density, &self.state.beta().density];
        let integrals;
        let metric_residual;
        {
            let reference = Molecular::new(ctx, self.mol, &self.state.hamiltonian)?;
            let terms = reference.directional(ctx, direction)?;
            integrals = supplied::assemble_hybrid(
                ctx,
                self.mol,
                self.basis,
                densities,
                direction,
                &terms.hcore,
                terms.nuclear,
                self.state.exact_exchange,
            )?;
            metric_residual = terms.metric_residual;
            let mut ds = Matrix::square(terms.overlap.rows());
            for i in 0..ds.rows() {
                for j in 0..ds.cols() {
                    ds.set(i, j, terms.overlap.get(i, j).derivative);
                }
            }
            consistent(&integrals.overlap_derivative, &ds)?;
        }
        consistent(&integrals.overlap, &self.state.hamiltonian.overlap)?;
        consistent(&integrals.core, &self.state.hamiltonian.hcore)?;
        let u: Vec<_> = direction.iter().map(|v| v.map(Length::bohr)).collect();
        // BOTH physical channels, even for RKS: do not hide an asymmetric custom
        // functional's geometry derivative behind the closed-shell shortcut.
        let xc = self.xc.response(ctx, densities, &u)?;
        let fock_explicit = self.explicit_fock(ctx, &integrals.fock_derivative, &xc)?;
        let reference = self.response_reference();
        let relaxed = if self.state.spin == Spin::Restricted {
            if fock_explicit[0].axpy(-1., &fock_explicit[1])?.max_abs() > 2e-12 {
                return Err(invalid(
                    "restricted response requires equal physical spin perturbations",
                ));
            }
            cpks::directional::solve_rks(
                ctx,
                cphf::directional::Reference {
                    overlap: reference.overlap,
                    fock: reference.fock[0],
                    coefficients: reference.coefficients[0],
                    occupied: reference.occupied[0],
                    repulsion: reference.repulsion,
                },
                cphf::directional::Perturbation {
                    overlap: &integrals.overlap_derivative,
                    fock_explicit: &fock_explicit[0],
                },
                self.xc.integrator(),
            )?
        } else {
            cpks::directional::solve_uks(
                ctx,
                reference,
                cpks::directional::Perturbation {
                    overlap: &integrals.overlap_derivative,
                    fock_explicit: fock_explicit.each_ref(),
                },
                self.xc.integrator(),
            )?
        };
        let mut energy_derivative = integrals.nuclear.derivative + xc.energy_derivative;
        for (s, p) in densities.into_iter().enumerate() {
            let w = p.matmul(&self.fock[s])?.matmul(p)?;
            energy_derivative += 0.5
                * (trace_product(p, &integrals.core_derivative)
                    + trace_product(p, &integrals.fock_derivative[s]))
                - trace_product(&w, &integrals.overlap_derivative);
        }
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite energy response"));
        }
        self.check_exchange()?;
        drop(stage);
        ctx.check_cancelled()?;
        Ok(Response {
            integrals,
            xc,
            fock_explicit,
            relaxed,
            energy_derivative,
            metric_residual,
            _memory: memory,
        })
    }

    /// The explicit spin Fock derivatives the solver is handed: the integral
    /// term plus the functional's.
    ///
    /// The functional's term is a quadrature sum: where it vanishes by the
    /// molecule's symmetry its elements are rounding noise of either sign, and
    /// where it partly cancels the integral term the sum is smaller than
    /// either. The solver measures asymmetry against the sum's own largest
    /// element, so the sum is resolved here against the Fock matrix being
    /// differentiated. A sum the solver would have accepted is left bit for
    /// bit as it is.
    fn explicit_fock(
        &self,
        ctx: &Ctx,
        integral: &[Matrix<f64>; 2],
        xc: &geometry::Response<'_>,
    ) -> Result<[Matrix<f64>; 2]> {
        let mut fock = [
            integral[0].axpy(1., xc.potential.alpha())?,
            integral[1].axpy(1., xc.potential.beta())?,
        ];
        for (s, f) in fock.iter_mut().enumerate() {
            cphf::directional::symmetrize_unresolved(
                ctx,
                f,
                self.basis.n_functions(),
                self.fock[s].max_abs(),
            )?;
        }
        Ok(fock)
    }

    fn check_exchange(&self) -> Result<()> {
        if self.xc.integrator().exact_exchange().to_bits() != self.state.exact_exchange.to_bits() {
            return Err(invalid("functional changed its exact-exchange fraction"));
        }
        Ok(())
    }

    fn response_reference(&self) -> cpks::directional::Reference<'_> {
        let channels = [self.state.alpha(), self.state.beta()];
        cpks::directional::Reference {
            overlap: &self.state.hamiltonian.overlap,
            fock: self.fock.each_ref(),
            coefficients: channels.map(|s| &s.coefficients),
            occupied: channels.map(|s| s.n_occupied),
            repulsion: &self.eri,
        }
    }

    fn validate_state(&self) -> Result<()> {
        self.check_exchange()?;
        let n = self.basis.n_functions();
        let overlap = &self.state.hamiltonian.overlap;
        for (s, ch) in [self.state.alpha(), self.state.beta()]
            .into_iter()
            .enumerate()
        {
            let rebuilt = density_from_coefficients(&ch.coefficients, ch.n_occupied, n, 1.);
            consistent(&ch.density, &rebuilt)?;
            let metric = ch
                .coefficients
                .transpose()
                .matmul(overlap)?
                .matmul(&ch.coefficients)?;
            consistent(&metric, &Matrix::identity(n))?;
            let error = commutator_error(&self.fock[s], &ch.density, overlap)?;
            if error
                .as_slice()
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 2e-8)
            {
                return Err(invalid(
                    "reference is not stationary for its physical spin Focks",
                ));
            }
        }
        Ok(())
    }
}

fn physical_fock(
    ctx: &Ctx,
    state: &KohnSham<'_>,
    eri: &Repulsion,
    xc: &geometry::Integrator<'_>,
) -> Result<[Matrix<f64>; 2]> {
    let p = [&state.alpha().density, &state.beta().density];
    let (ja, ka) = eri.build_jk(ctx, p[0])?;
    let (jb, kb) = eri.build_jk(ctx, p[1])?;
    let core = &state.hamiltonian.hcore;
    let common = core.axpy(1., &ja.axpy(1., &jb)?)?;
    let mut fock = [
        common.axpy(-state.exact_exchange, &ka)?,
        common.axpy(-state.exact_exchange, &kb)?,
    ];
    let value = xc.integrator().evaluate(ctx, p[0], p[1])?;
    let mut energy = state.energy_nuclear() + value.energy;
    for (s, potential) in [value.potential.alpha(), value.potential.beta()]
        .into_iter()
        .enumerate()
    {
        energy += 0.5 * (trace_product(p[s], core) + trace_product(p[s], &fock[s]));
        fock[s] = fock[s].axpy(1., potential)?;
        if fock[s].as_slice().iter().any(|x| !x.is_finite()) || !fock[s].is_symmetric(1e-12) {
            return Err(invalid("invalid physical spin Fock"));
        }
    }
    if !energy.is_finite()
        || (energy - state.energy_total()).abs() > 2e-9 * state.energy_total().abs().max(1.)
    {
        return Err(invalid(
            "reconstructed energy differs from the converged reference",
        ));
    }
    if state.spin == Spin::Restricted && fock[0].axpy(-1., &fock[1])?.max_abs() > 2e-12 {
        return Err(invalid(
            "restricted reference requires equal physical spin Focks",
        ));
    }
    Ok(fock)
}

fn consistent(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<()> {
    if a.rows() != b.rows()
        || a.cols() != b.cols()
        || a.as_slice().iter().zip(b.as_slice()).any(|(a, b)| {
            !a.is_finite() || !b.is_finite() || (a - b).abs() > 2e-9 * a.abs().max(1.)
        })
    {
        return Err(invalid("inconsistent reference and explicit values"));
    }
    Ok(())
}
