//! The bridge into the SCF driver.
//!
//! [`qemicore_scf`] defines `FockContribution` and knows nothing about grids or
//! functionals; this implements it. The dependency points that way and not the
//! other, which is the whole reason DFT is a separate crate —
//! adding a functional must never touch the SCF driver.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{
    Contribution, Density as FockDensity, Evaluated, FockContribution, Warmup,
};
use qemicore_tensor::dense::Matrix;

use crate::functional::Functional;
use crate::grid::{GridSettings, MolecularGrid};
use crate::xc::{CoarseQuadrature, XcIntegrator, XcPotential, XcValue};

/// An exchange-correlation functional as a term the SCF driver can add.
#[derive(Debug)]
pub struct XcContribution {
    integrator: XcIntegrator,
    /// The functional on [`GridSettings::coarse`], for the SCF's warm-up;
    /// `None` where that is not cheaper ([`XcIntegrator::coarse_twin`]).
    coarse: Option<CoarseQuadrature>,
}

/// Iterations a warm-up on a grid below the functional's floor may take
/// before the SCF drops it for the plain iteration
/// (`qemicore_scf::fock::Warmup::budget`).
///
/// A functional with a floor has one because coarse grids integrate it
/// badly — SCAN's energy of water is 3.8e-3 Eh off on the default grid — so
/// the coarse grid is a rougher model of it than of a GGA, each refresh of the
/// defect correction gains less, and the warm-up takes more iterations to
/// the same residual: 15 plain iterations become 23 for r²SCAN and 31 to 34
/// for SCAN on ethanol/cc-pVDZ, most of them on the coarse grid at a
/// twentieth of the cost (9.6 s to 4.0 s and 20.4 s to 12.3 s for the whole
/// single point). Forty is above both and two-thirds of the driver's
/// default limit of sixty: a case the coarse grid serves worse than that
/// keeps twenty plain iterations from a density that is by then close.
const BELOW_FLOOR_BUDGET: u32 = 40;

/// Commutator residual below which the coarse-grid stage hands over to the
/// defect-corrected stage (`qemicore_scf` warm-up).
///
/// Early on purpose. The coarse grid's own residual floors near its
/// quadrature error (3e-3 on ethanol/cc-pVDZ), and iterating towards that
/// floor only moves the density towards the coarse grid's solution; handing
/// over while the residual is still well above it lets the correction take
/// the density to the real grid's. Measured on ethanol, B3LYP: any threshold
/// from 1e-1 to 1e-2 gave the same 1.11–1.13 s, against 1.71 s without a
/// warm-up; 1e-3 and below were slower.
const COARSE_RESIDUAL: f64 = 3e-2;

impl XcContribution {
    /// Fixed-grid semilocal AO response for per-spin reference and variation.
    ///
    /// Both arrays are ordered alpha, beta; each matrix is one spin's density.
    /// Exact exchange and the coupled SCF solve are separate. See
    /// [`XcIntegrator::response`] for conventions and ownership accounting.
    ///
    /// # Errors
    /// Refuses a functional of the kinetic-energy density by name: its kernel
    /// has `τ` terms this action does not carry. Propagates invalid
    /// matrices/densities, unsupported kernels, nonfinite output, memory
    /// exhaustion and cancellation.
    pub fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<XcPotential> {
        self.integrator.response(ctx, reference, direction)
    }

    /// Additional peak storage for an unrestricted AO response action.
    ///
    /// Includes scratch and both output matrices; excludes persistent grid,
    /// basis and input matrices. Output lifetime storage is caller-owned.
    ///
    /// # Errors
    /// Refuses overflow in workspace arithmetic.
    pub fn response_workspace_bytes(&self) -> Result<u64> {
        self.integrator.response_workspace_bytes(false)
    }

    /// The complete explicit XC contribution to a nuclear gradient.
    ///
    /// See [`XcIntegrator::gradient`]: includes basis, moving-grid-point and
    /// Becke-weight responses at fixed alpha/beta AO densities, for LDA, GGA
    /// and functionals of the kinetic-energy density.
    ///
    /// # Errors
    /// Propagates memory exhaustion, cancellation and basis/grid failures.
    pub fn gradient(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<Vec<[f64; 3]>> {
        self.integrator.gradient(ctx, basis, alpha, beta)
    }

    /// The exchange-correlation energy alone at a given pair of spin
    /// densities, for tests that hold the density fixed and move the nuclei.
    ///
    /// # Errors
    /// As [`Self::gradient`].
    pub fn evaluate_energy(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<f64> {
        Ok(self.integrator.evaluate(ctx, alpha, beta)?.energy)
    }

    /// The basis term and the grid response apart; see
    /// [`XcIntegrator::gradient_terms`].
    ///
    /// # Errors
    /// As [`Self::gradient`].
    pub fn gradient_terms(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<crate::xc::XcGradient> {
        self.integrator.gradient_terms(ctx, basis, alpha, beta)
    }

    /// The integrator itself: the functional on its grid, for consumers that
    /// need more of the quadrature than the SCF term exposes (the London XC
    /// matrix of a GIAO shielding, [`XcIntegrator::london_potential`]).
    #[must_use]
    pub fn integrator(&self) -> &XcIntegrator {
        &self.integrator
    }

    /// Build the grid and precompute basis values for this molecule and basis.
    ///
    /// # Errors
    /// Refuses a grid coarser than the functional's stated floor
    /// ([`Functional::minimum_grid`]). Propagates grid-construction failures
    /// and cancellation.
    pub fn new(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        functional: Box<dyn Functional>,
        settings: GridSettings,
    ) -> Result<Self> {
        let grid = MolecularGrid::build(ctx, mol, settings)?;
        let integrator = XcIntegrator::new(ctx, functional, grid, basis)?;
        let coarse = if settings == GridSettings::coarse() {
            None
        } else {
            integrator.coarse_twin(ctx, MolecularGrid::build(ctx, mol, GridSettings::coarse())?)?
        };
        Ok(Self { integrator, coarse })
    }

    /// [`XcContribution::new`] on the grid of `scheme`
    /// ([`crate::grid::GridScheme`]); the product scheme is
    /// [`XcContribution::new`] itself.
    ///
    /// Under [`crate::grid::GridScheme::Lebedev`] the warm-up twin stays the
    /// coarse product grid. The twin is a cheaper model of the term and
    /// never the term: the converged state is the same whatever grid it is
    /// built on, and only the path to it differs. Keeping it makes the
    /// approximate stage bit for bit the product scheme's. Measured
    /// (`examples/grid_study.rs iterations`, twelve cases, iterations on the
    /// product grid / the Lebedev grid with this twin / with a coarse
    /// Lebedev twin): identical to the product count on eleven and
    /// 64 / 67 / 64 on the twelfth, where the Lebedev twin took one to six
    /// iterations fewer on eight ordinary molecules and 22 / 22 / 71 on the
    /// small-gap CH2 chain of `tests/tests/dft_scf.rs` with SVWN, past the
    /// driver's limit of sixty. That chain has two solutions and its DIIS
    /// stage is chaotic at rounding level (a Lebedev twin with its points in
    /// another order, a change of summation order alone, moved the count by
    /// nine); the twin decides which basin the first refresh lands in.
    ///
    /// # Errors
    /// As [`XcContribution::new`], with the functional's floor on the scheme
    /// ([`Functional::lebedev_grid`]).
    pub fn new_under(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        functional: Box<dyn Functional>,
        settings: GridSettings,
        scheme: crate::grid::GridScheme,
    ) -> Result<Self> {
        if scheme == crate::grid::GridScheme::Product {
            return Self::new(ctx, mol, basis, functional, settings);
        }
        let grid = MolecularGrid::build_scheme(ctx, mol, settings, scheme)?;
        let integrator = XcIntegrator::new_under(ctx, functional, grid, basis, scheme)?;
        let coarse =
            integrator.coarse_twin(ctx, MolecularGrid::build(ctx, mol, GridSettings::coarse())?)?;
        Ok(Self { integrator, coarse })
    }

    /// The term on a grid the caller built, with the warm-up grid it built
    /// beside it or none: for a comparison of schemes, or a grid built in a
    /// rotated frame. The functional's floor is the product grid's
    /// ([`Functional::minimum_grid`]) whatever built the grid;
    /// [`XcContribution::new_under`] applies a scheme's own.
    ///
    /// # Errors
    /// As [`XcContribution::new`], for the grids given.
    pub fn on_grid(
        ctx: &Ctx,
        basis: &BasisSet,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        coarse: Option<MolecularGrid>,
    ) -> Result<Self> {
        let integrator = XcIntegrator::new(ctx, functional, grid, basis)?;
        let coarse = match coarse {
            Some(coarse) => integrator.coarse_twin(ctx, coarse)?,
            None => None,
        };
        Ok(Self { integrator, coarse })
    }

    /// Grid points, for provenance.
    #[must_use]
    pub fn points(&self) -> usize {
        self.integrator.points()
    }

    /// Electrons the grid recovers for a density, for diagnostics.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub fn electrons(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<f64> {
        // The density-only pass: this used to run the full quadrature —
        // functional at every point plus both potential matrices — to report
        // one scalar. Same value to the bit, a fraction of the work.
        match density {
            FockDensity::Restricted(total) => {
                let half = total.axpy(-0.5, total)?;
                self.integrator.electrons(ctx, &half, &half)
            }
            FockDensity::Unrestricted { alpha, beta } => {
                self.integrator.electrons(ctx, alpha, beta)
            }
        }
    }
}

impl XcIntegrator {
    /// Run the quadrature on whichever spin structure the driver supplied.
    ///
    /// The branch is the point: a restricted density is one matrix, and telling
    /// the integrator so lets it do half the work. Reducing it to a pair of
    /// equal matrices here — which is what this did originally — throws that
    /// away at the only place that still knows.
    fn scf_quadrature(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<XcValue> {
        match density {
            FockDensity::Restricted(total) => {
                // A restricted density is spin-summed, so each spin gets half of
                // it. Getting that factor wrong scales the exchange energy by
                // `2^{4/3}` and is invisible in anything but the total energy.
                let half = total.axpy(-0.5, total)?;
                self.evaluate_closed(ctx, &half)
            }
            FockDensity::Unrestricted { alpha, beta } => self.evaluate(ctx, alpha, beta),
        }
    }
}

impl FockContribution for XcContribution {
    fn name(&self) -> &'static str {
        self.integrator.name()
    }

    fn exact_exchange(&self) -> f64 {
        self.integrator.exact_exchange()
    }

    fn evaluate(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<Evaluated> {
        FockContribution::evaluate(&self.integrator, ctx, density)
    }

    /// The functional on the coarse grid, defect-corrected towards its own
    /// grid, when there is a coarse twin.
    ///
    /// No Hartree–Fock prelude. It was measured and lost: on ethanol/cc-pVDZ
    /// with B3LYP the residual jumps from 3e-2 back to 4e-1 when the
    /// functional takes over from Hartree–Fock, so the prelude's iterations
    /// buy no functional iterations (1.34–1.41 s with it against 1.11–1.16 s
    /// without, from the superposition-of-atoms guess).
    fn warmup(&self) -> Option<Warmup<'_>> {
        let quadrature = self.coarse.as_ref()?;
        let term: Box<dyn FockContribution + '_> = Box::new(Coarse {
            integrator: &self.integrator,
            quadrature,
        });
        Some(Warmup {
            prelude: None,
            approximate: Some((term, COARSE_RESIDUAL)),
            budget: quadrature.below_floor().then_some(BELOW_FLOOR_BUDGET),
        })
    }
}

impl XcContribution {
    /// This functional with its response offered as the density kernel.
    ///
    /// `XcContribution` itself answers [`qemicore_scf::fock::FockResponse`]
    /// but returns no [`FockContribution::density_kernel`]: an ordinary solve
    /// that saw one would take Kohn–Sham Newton and stability paths it does
    /// not take, and move existing results. A caller that needs the
    /// Kohn–Sham Hessian (certify mode) runs on this view, which is the same
    /// functional on the same grid in every other respect, coarse warm-up
    /// included.
    #[must_use]
    pub fn with_kernel(&self) -> WithKernel<'_> {
        WithKernel(self)
    }
}

/// [`XcContribution::with_kernel`].
#[derive(Debug, Clone, Copy)]
pub struct WithKernel<'a>(&'a XcContribution);

impl FockContribution for WithKernel<'_> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn exact_exchange(&self) -> f64 {
        self.0.exact_exchange()
    }

    fn evaluate(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<Evaluated> {
        self.0.evaluate(ctx, density)
    }

    fn warmup(&self) -> Option<Warmup<'_>> {
        self.0.warmup()
    }

    fn density_kernel(&self) -> Option<&dyn qemicore_scf::fock::FockResponse> {
        Some(self.0)
    }
}

/// The functional on its coarse twin's grid, as the SCF's warm-up term.
struct Coarse<'a> {
    integrator: &'a XcIntegrator,
    quadrature: &'a CoarseQuadrature,
}

impl FockContribution for Coarse<'_> {
    fn name(&self) -> &'static str {
        self.integrator.name()
    }

    fn exact_exchange(&self) -> f64 {
        self.integrator.exact_exchange()
    }

    fn evaluate(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<Evaluated> {
        let value = match density {
            FockDensity::Restricted(total) => {
                let half = total.axpy(-0.5, total)?;
                self.integrator
                    .evaluate_closed_on(ctx, self.quadrature, &half)?
            }
            FockDensity::Unrestricted { alpha, beta } => {
                self.integrator
                    .evaluate_on(ctx, self.quadrature, alpha, beta)?
            }
        };
        Ok(Evaluated {
            energy: value.energy,
            fock: Some(match value.potential {
                XcPotential::Same(matrix) => Contribution::Restricted(matrix),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            }),
        })
    }
}

// A geometry-prepared integrator exposes this same immutable object. Using it
// directly retains the actual functional (including custom mixtures) and grid;
// neither SCF nor response needs to rebuild a callback from its display name.
impl FockContribution for XcIntegrator {
    fn name(&self) -> &'static str {
        XcIntegrator::name(self)
    }

    fn exact_exchange(&self) -> f64 {
        XcIntegrator::exact_exchange(self)
    }

    fn evaluate(&self, ctx: &Ctx, density: &FockDensity<'_>) -> Result<Evaluated> {
        let value = self.scf_quadrature(ctx, density)?;
        Ok(Evaluated {
            energy: value.energy,
            fock: Some(match value.potential {
                XcPotential::Same(matrix) => Contribution::Restricted(matrix),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            }),
        })
    }
}

impl qemicore_scf::fock::FockResponse for XcContribution {
    fn response_workspace_bytes(&self) -> Result<u64> {
        XcContribution::response_workspace_bytes(self)
    }

    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<Contribution> {
        qemicore_scf::fock::FockResponse::response(&self.integrator, ctx, reference, direction)
    }
}

impl qemicore_scf::fock::FockResponse for XcIntegrator {
    fn response_workspace_bytes(&self) -> Result<u64> {
        XcIntegrator::response_workspace_bytes(self, false)
    }

    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<Contribution> {
        // A closed shell hands the same matrix for both spins of the
        // reference and of the direction. One spin is then the whole of it:
        // `response_closed` samples and assembles one channel where the open
        // route does two, and its potential is the open route's alpha — and
        // beta — bit for bit.
        let potential = if std::ptr::eq(reference[0], reference[1])
            && std::ptr::eq(direction[0], direction[1])
        {
            XcIntegrator::response_closed(self, ctx, reference[0], direction[0])?
        } else {
            XcIntegrator::response(self, ctx, reference, direction)?
        };
        Ok(match potential {
            XcPotential::Same(matrix) => Contribution::Restricted(matrix),
            XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::lda::{Slater, Svwn};
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Point};
    use qemicore_scf::rhf::{self, ScfSettings};
    use qemicore_scf::stability::StabilityMode;
    use qemicore_scf::uhf;

    mod prepared;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    fn settings() -> ScfSettings {
        let mut s = ScfSettings::default();
        // Stability analysis has no exchange-correlation kernel yet, so it would
        // be answering a Hartree–Fock question about a DFT solution.
        s.stability.mode = StabilityMode::Off;
        s
    }

    fn svwn(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, grid: GridSettings) -> XcContribution {
        XcContribution::new(ctx, mol, basis, Box::new(Svwn), grid).expect("contribution")
    }

    /// SVWN runs end to end and converges.
    #[test]
    fn a_density_functional_calculation_converges() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = svwn(&ctx, &mol, &basis, GridSettings::medium());

        let result = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings(),
            Some(&term),
        )
        .expect("scf");

        assert!(result.residual < settings().convergence);
        assert!(
            result.energy_total.is_finite() && result.energy_total < 0.0,
            "energy {}",
            result.energy_total
        );
    }

    /// A term with no exchange-correlation and full exact exchange must give
    /// Hartree–Fock back, bitwise.
    ///
    /// The guarantee that the new parameter is inert. Anything less would mean
    /// wiring DFT in had perturbed every Hartree–Fock result in the suite.
    #[test]
    fn a_null_contribution_reproduces_hartree_fock_exactly() {
        #[derive(Debug)]
        struct Null;
        impl FockContribution for Null {
            fn name(&self) -> &'static str {
                "null"
            }
            fn evaluate(&self, _ctx: &Ctx, _density: &FockDensity<'_>) -> Result<Evaluated> {
                Ok(Evaluated {
                    energy: 0.0,
                    fock: None,
                })
            }
        }

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let plain = rhf::run(&ctx, &mol, &basis, &engine, settings()).expect("hf");
        let wired = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&Null))
            .expect("hf with a null term");

        assert_eq!(
            plain.energy_total.to_bits(),
            wired.energy_total.to_bits(),
            "{:.17} vs {:.17}",
            plain.energy_total,
            wired.energy_total
        );
        assert_eq!(plain.iterations, wired.iterations);
    }

    /// The converged density must still hold the right number of electrons.
    ///
    /// The SCF has been minimizing an energy that the grid computed, so a grid
    /// that lost electrons would produce a self-consistent solution to the wrong
    /// problem. Checking after convergence rather than before is the point.
    #[test]
    fn the_converged_density_integrates_to_the_electron_count() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = svwn(&ctx, &mol, &basis, GridSettings::medium());
        let result = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings(),
            Some(&term),
        )
        .expect("scf");

        let electrons = term
            .electrons(&ctx, &FockDensity::Restricted(&result.density))
            .expect("electrons");
        assert!(
            (electrons - 10.0).abs() < 1e-5,
            "the converged density integrates to {electrons:.10}"
        );
    }

    /// The answer must not depend on the grid, beyond the grid's own accuracy.
    #[test]
    fn the_energy_is_grid_converged() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_at = |grid| {
            let term = svwn(&ctx, &mol, &basis, grid);
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };
        let medium = energy_at(GridSettings::medium());
        let fine = energy_at(GridSettings::fine());
        assert!(
            (medium - fine).abs() < 1e-6,
            "medium gives {medium:.10}, fine gives {fine:.10}"
        );
    }

    /// A pure functional must actually drop exact exchange.
    ///
    /// Without the hybrid fraction reaching the driver, SVWN would be computed
    /// on top of full Hartree–Fock exchange — a real calculation of a functional
    /// nobody asked for, converging cleanly and reporting a plausible number.
    #[test]
    fn a_pure_functional_removes_exact_exchange() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = svwn(&ctx, &mol, &basis, GridSettings::coarse());
        assert!(
            term.exact_exchange().abs() < 1e-15,
            "SVWN reports {} exact exchange",
            term.exact_exchange()
        );

        // Slater exchange alone replaces Hartree–Fock exchange, so the two
        // energies must differ by well more than any grid error.
        let engine = MdEngine::new();
        let exchange_only =
            XcContribution::new(&ctx, &mol, &basis, Box::new(Slater), GridSettings::coarse())
                .expect("contribution");
        let x_alpha = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            settings(),
            Some(&exchange_only),
        )
        .expect("scf")
        .energy_total;
        let hartree_fock = rhf::run(&ctx, &mol, &basis, &engine, settings())
            .expect("hf")
            .energy_total;
        assert!(
            (x_alpha - hartree_fock).abs() > 1e-3,
            "Slater exchange gives {x_alpha:.8}, indistinguishable from Hartree–Fock \
             at {hartree_fock:.8}"
        );
    }

    /// A closed-shell system must give the same energy through the restricted
    /// and unrestricted paths, which exercises the spin split in
    /// [`spin_densities`].
    ///
    /// The restricted density is spin-summed and the unrestricted ones are not.
    /// Halving it in the wrong place scales the exchange energy by `2^{4/3}`,
    /// and nothing but the total energy would show it.
    #[test]
    fn the_restricted_and_unrestricted_paths_agree() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let term = svwn(&ctx, &mol, &basis, GridSettings::coarse());

        let restricted = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
            .expect("rhf")
            .energy_total;
        let unrestricted = uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
            .expect("uhf")
            .energy_total;

        assert!(
            (restricted - unrestricted).abs() < 1e-8,
            "RHF gives {restricted:.10}, UHF gives {unrestricted:.10}"
        );
    }

    /// A gradient-corrected functional runs end to end.
    ///
    /// The gradient path touches everything: basis gradients on the grid, the
    /// density gradient, the extra Fock term, and the SCF's response to a
    /// potential that now depends on how the density is changing rather than
    /// only on its value.
    #[test]
    fn a_gradient_corrected_calculation_converges() {
        use crate::functional::pbe::PbeExchangeVwn;

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = XcContribution::new(
            &ctx,
            &mol,
            &basis,
            Box::new(PbeExchangeVwn),
            GridSettings::medium(),
        )
        .expect("contribution");

        let result = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings(),
            Some(&term),
        )
        .expect("scf");

        assert!(result.residual < settings().convergence);
        assert!(result.energy_total.is_finite() && result.energy_total < 0.0);

        let electrons = term
            .electrons(&ctx, &FockDensity::Restricted(&result.density))
            .expect("electrons");
        assert!(
            (electrons - 10.0).abs() < 1e-5,
            "the converged density integrates to {electrons:.10}"
        );
    }

    /// The gradient correction must move the total energy by a chemically
    /// significant amount — otherwise the whole gradient path could be inert and
    /// every test above would still pass.
    #[test]
    fn the_gradient_correction_changes_the_total_energy() {
        use crate::functional::pbe::PbeExchangeVwn;

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_of = |functional: Box<dyn crate::functional::Functional>| {
            let term = XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::medium())
                .expect("contribution");
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };
        let local = energy_of(Box::new(Svwn));
        let corrected = energy_of(Box::new(PbeExchangeVwn));
        assert!(
            corrected < local - 0.1,
            "the gradient correction moved the energy from {local:.8} only to \
             {corrected:.8}"
        );
    }

    /// And the gradient-corrected energy must be grid-converged too. Gradients
    /// are harder to integrate than densities, so this is not implied by the
    /// local case.
    #[test]
    fn the_gradient_corrected_energy_is_grid_converged() {
        use crate::functional::pbe::PbeExchangeVwn;

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_at = |grid| {
            let term = XcContribution::new(&ctx, &mol, &basis, Box::new(PbeExchangeVwn), grid)
                .expect("contribution");
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };
        let medium = energy_at(GridSettings::medium());
        let fine = energy_at(GridSettings::fine());
        assert!(
            (medium - fine).abs() < 1e-5,
            "medium gives {medium:.10}, fine gives {fine:.10}"
        );
    }

    /// PBE and PBE0 run end to end.
    ///
    /// PBE0 is the first hybrid here, so it is also the first time the driver
    /// keeps a *fraction* of exact exchange rather than all or none of it.
    #[test]
    fn pbe_and_pbe0_converge() {
        use crate::functional::pbe::{Pbe, Pbe0};

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        for functional in [
            Box::new(Pbe) as Box<dyn crate::functional::Functional>,
            Box::new(Pbe0),
        ] {
            let name = functional.name();
            let term = XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::medium())
                .expect("contribution");
            let result = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .unwrap_or_else(|e| panic!("{name}: {e}"));

            assert!(result.residual < settings().convergence, "{name}");
            assert!(result.energy_total < 0.0, "{name}: {}", result.energy_total);

            let electrons = term
                .electrons(&ctx, &FockDensity::Restricted(&result.density))
                .expect("electrons");
            assert!(
                (electrons - 10.0).abs() < 1e-5,
                "{name}: {electrons:.10} electrons"
            );
        }
    }

    /// The measured ordering of total energies on water/STO-3G:
    ///
    /// ```text
    /// PBE0 −75.24577234  <  PBE −75.22565052  <  HF −74.96306313  <  LDA −74.73210411
    /// ```
    ///
    /// The LDA sitting *highest* is the part worth explaining, because the
    /// opposite was asserted here first. "The LDA overbinds" is a statement
    /// about atomization energies, not total energies: Slater exchange
    /// underestimates the magnitude of exchange, which is the largest single
    /// error in an LDA total energy and puts it well above Hartree–Fock. PBE's
    /// enhancement factor restores most of that magnitude, which is why it drops
    /// below Hartree–Fock despite Hartree–Fock having exact exchange and PBE
    /// having none.
    ///
    /// A reference-free check: it needs no published number, and it fails for a
    /// sign error, a mixing fraction applied backwards, or a correlation
    /// functional that had stopped contributing. The energies themselves are
    /// recorded as unvalidated — no published STO-3G values were confirmed.
    #[test]
    fn the_functionals_order_themselves_correctly() {
        use crate::functional::pbe::{Pbe, Pbe0};

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_of = |functional: Box<dyn crate::functional::Functional>| {
            let term = XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::medium())
                .expect("contribution");
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };

        let hartree_fock = rhf::run(&ctx, &mol, &basis, &engine, settings())
            .expect("hf")
            .energy_total;
        let lda = energy_of(Box::new(Svwn));
        let pbe = energy_of(Box::new(Pbe));
        let pbe0 = energy_of(Box::new(Pbe0));

        assert!(
            hartree_fock < lda,
            "the LDA ({lda:.8}) should sit above Hartree–Fock ({hartree_fock:.8}), \
             because Slater exchange is too small in magnitude"
        );
        assert!(
            pbe < hartree_fock,
            "PBE ({pbe:.8}) should lie below Hartree–Fock ({hartree_fock:.8})"
        );
        assert!(
            pbe0 < pbe,
            "PBE0 ({pbe0:.8}) should lie below PBE ({pbe:.8})"
        );
        // And the gaps are chemically large, so none of this can be satisfied by
        // three functionals that had collapsed onto each other.
        assert!(lda - hartree_fock > 0.1 && hartree_fock - pbe > 0.1);
    }

    /// PBE must be grid-converged, which is a stronger demand than for the LDA
    /// because the correlation correction reads the gradient too.
    #[test]
    fn the_pbe_energy_is_grid_converged() {
        use crate::functional::pbe::Pbe;

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_at = |grid| {
            let term =
                XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), grid).expect("contribution");
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };
        let medium = energy_at(GridSettings::medium());
        let fine = energy_at(GridSettings::fine());
        assert!(
            (medium - fine).abs() < 1e-5,
            "medium gives {medium:.10}, fine gives {fine:.10}"
        );
    }

    /// B3LYP runs end to end, and its energy sits where the mixture implies.
    ///
    /// B3LYP keeps a fifth of the exact exchange against PBE0's quarter, and
    /// pairs it with B88 rather than PBE exchange, so it is a genuinely
    /// different functional rather than a re-parametrization — the test checks it
    /// is distinguishable from both PBE0 and pure PBE by more than grid error.
    #[test]
    fn b3lyp_converges_and_is_distinct() {
        use crate::functional::b3lyp::B3lyp;
        use crate::functional::pbe::{Pbe, Pbe0};

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_of = |functional: Box<dyn crate::functional::Functional>| {
            let term = XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::medium())
                .expect("contribution");
            let result =
                rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term)).expect("scf");
            let electrons = term
                .electrons(&ctx, &FockDensity::Restricted(&result.density))
                .expect("electrons");
            assert!((electrons - 10.0).abs() < 1e-5, "{electrons:.10} electrons");
            (result.energy_total, result.residual)
        };

        let (b3lyp, residual) = energy_of(Box::new(B3lyp));
        assert!(residual < settings().convergence);
        assert!(b3lyp < 0.0 && b3lyp.is_finite());

        let (pbe, _) = energy_of(Box::new(Pbe));
        let (pbe0, _) = energy_of(Box::new(Pbe0));
        assert!(
            (b3lyp - pbe).abs() > 1e-3 && (b3lyp - pbe0).abs() > 1e-3,
            "B3LYP {b3lyp:.8} is indistinguishable from PBE {pbe:.8} or PBE0 {pbe0:.8}"
        );
    }

    /// B3LYP must be grid-converged like the rest.
    #[test]
    fn the_b3lyp_energy_is_grid_converged() {
        use crate::functional::b3lyp::B3lyp;

        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();

        let energy_at = |grid| {
            let term = XcContribution::new(&ctx, &mol, &basis, Box::new(B3lyp), grid)
                .expect("contribution");
            rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
                .expect("scf")
                .energy_total
        };
        let medium = energy_at(GridSettings::medium());
        let fine = energy_at(GridSettings::fine());
        assert!(
            (medium - fine).abs() < 1e-5,
            "medium gives {medium:.10}, fine gives {fine:.10}"
        );
    }
}
