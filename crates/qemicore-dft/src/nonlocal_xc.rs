//! A functional with VV10 nonlocal correlation and no range separation, as a
//! term the SCF driver can add.
//!
//! B97M-V is a semilocal meta-GGA plus VV10 and nothing else: no exact
//! exchange at all. The ordinary bridge into the SCF
//! ([`crate::contribution::XcContribution`]) integrates point values and
//! refuses such a functional, because it would drop the nonlocal term; the
//! range-separated driver ([`crate::range_separated`]) supplies VV10 but
//! exists for two exchange operators the functional does not have. This
//! module is the piece between them: the semilocal quadrature and the VV10
//! energy and potential ([`crate::nonlocal`]) as one
//! [`FockContribution`], beside whatever two-electron interaction the caller
//! runs — dense, direct or density-fitted Coulomb, which is all a pure
//! functional needs.
//!
//! # One assembly, two users
//!
//! `assemble` is the arithmetic: the semilocal energy and potential of the
//! spin densities, the VV10 energy and potential of their sum, and the
//! potential added to each spin's. It was the range-separated driver's
//! before this module existed and is now called by both, so ωB97M-V,
//! ωB97X-V and B97M-V add their nonlocal term through the same lines.
//!
//! # What is here and what is refused
//!
//! Energies and Kohn–Sham matrices of restricted and unrestricted
//! densities. [`NonlocalXcContribution::new`] refuses a range-separated
//! hybrid (its exchange needs [`crate::range_separated`]) and a functional
//! with no nonlocal correlation (it is complete as an
//! [`crate::contribution::XcContribution`], which also has its gradient and
//! warm-up). A global hybrid with VV10 would be admitted — the contribution
//! reports the functional's fraction of exact exchange — though none is
//! defined in this crate.
//!
//! Not here: nuclear gradients (VV10 has none in this crate), any response
//! kernel (the contribution offers no [`FockContribution::density_kernel`],
//! so the SCF's Newton step uses the two-electron Hessian alone and no
//! stability analysis is run), and the coarse-grid warm-up.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_tensor::dense::Matrix;

use crate::functional::{Functional, NonlocalCorrelation};
use crate::grid::{GridSettings, MolecularGrid};
use crate::nonlocal::{Parameters, Vv10};
use crate::xc::{XcIntegrator, XcPotential, scf_workspace_bytes, scf_workspace_bytes_with_kinetic};

/// One evaluation of a semilocal quadrature and, when there is one, the
/// nonlocal correlation beside it.
pub(crate) struct Assembled {
    /// The semilocal exchange-correlation energy.
    pub(crate) semilocal: f64,
    /// The nonlocal correlation energy; zero without one.
    pub(crate) nonlocal: f64,
    /// The potential of both, per spin.
    pub(crate) fock: Contribution,
}

/// The semilocal energy and potential of `density` on `semilocal`, with the
/// VV10 energy and potential of the total density added when `nonlocal` is
/// given.
pub(crate) fn assemble(
    ctx: &Ctx,
    semilocal: &XcIntegrator,
    nonlocal: Option<&Vv10>,
    density: &Density<'_>,
) -> Result<Assembled> {
    let (xc, total) = match density {
        Density::Restricted(total) => {
            let half = total.axpy(-0.5, total)?;
            (semilocal.evaluate_closed(ctx, &half)?, (*total).clone())
        }
        Density::Unrestricted { alpha, beta } => (
            semilocal.evaluate(ctx, alpha, beta)?,
            alpha.axpy(1.0, beta)?,
        ),
    };
    let nonlocal = match nonlocal {
        Some(vv10) => Some(vv10.evaluate(ctx, &total)?),
        None => None,
    };
    let add = |matrix: Matrix<f64>| match &nonlocal {
        Some(value) => matrix.axpy(1.0, &value.potential),
        None => Ok(matrix),
    };
    let fock = match xc.potential {
        XcPotential::Same(matrix) => Contribution::Restricted(add(matrix)?),
        XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted {
            alpha: add(alpha)?,
            beta: add(beta)?,
        },
    };
    Ok(Assembled {
        semilocal: xc.energy,
        nonlocal: nonlocal.map_or(0.0, |value| value.energy),
        fock,
    })
}

/// The two energies of a [`NonlocalXcContribution`] at one density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energies {
    /// The semilocal exchange-correlation energy, in Hartree.
    pub semilocal: f64,
    /// The VV10 nonlocal correlation energy, in Hartree.
    pub nonlocal: f64,
}

/// A functional with VV10 nonlocal correlation and no range separation as a
/// term the SCF driver can add: the semilocal quadrature on one grid, the
/// nonlocal double sum on another.
#[derive(Debug)]
pub struct NonlocalXcContribution {
    semilocal: XcIntegrator,
    nonlocal: Vv10,
    declared: NonlocalCorrelation,
    workspace: u64,
}

impl NonlocalXcContribution {
    /// Build both grids for `functional` on this molecule and basis: the
    /// semilocal part on `grid`, VV10 on `nonlocal_grid`
    /// ([`crate::range_separated::NONLOCAL_GRID`] is the literature's
    /// choice).
    ///
    /// # Errors
    /// Refuses, as [`QError::Unsupported`], a range-separated hybrid, a
    /// functional that declares no nonlocal correlation, and a grid below
    /// the functional's floor; propagates what the grid builder,
    /// [`Parameters::new`] and [`Vv10::new`] refuse (a nonlocal grid over
    /// [`crate::nonlocal::MAX_POINTS`]), memory admission and cancellation.
    pub fn new(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        functional: Box<dyn Functional>,
        grid: GridSettings,
        nonlocal_grid: GridSettings,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let name = functional.name();
        if functional.range_separation().is_some() {
            return Err(QError::Unsupported {
                what: format!("the nonlocal-correlation contribution for {name}"),
                hint: Some(
                    "this functional is a range-separated hybrid; its two exchange operators \
                     and its nonlocal correlation run through qemicore_dft::range_separated"
                        .into(),
                ),
            });
        }
        let Some(declared) = functional.nonlocal_correlation() else {
            return Err(QError::Unsupported {
                what: format!("the nonlocal-correlation contribution for {name}"),
                hint: Some(
                    "this functional declares no nonlocal correlation; run it as an ordinary \
                     exchange-correlation contribution"
                        .into(),
                ),
            });
        };
        let parameters = Parameters::new(declared.b, declared.c)?;
        let open = mol.occupation().is_ok_and(|o| o.alpha != o.beta);
        let quadrature = if functional.needs_kinetic() {
            scf_workspace_bytes_with_kinetic(basis, open)?
        } else {
            scf_workspace_bytes(basis, open, functional.needs_gradient())?
        };
        let semilocal = XcIntegrator::semilocal_part(
            ctx,
            functional,
            MolecularGrid::build(ctx, mol, grid)?,
            basis,
        )?;
        let nonlocal = Vv10::new(ctx, mol, basis, parameters, nonlocal_grid)?;
        let n = basis.n_functions() as u64;
        // The densities and potentials the term forms on the way.
        let matrices = n.saturating_mul(n).saturating_mul(8 * 6);
        let workspace = quadrature
            .saturating_add(nonlocal.workspace_bytes())
            .saturating_add(matrices);
        Ok(Self {
            semilocal,
            nonlocal,
            declared,
            workspace,
        })
    }

    /// The VV10 parameters the functional declared.
    #[must_use]
    pub fn nonlocal_correlation(&self) -> NonlocalCorrelation {
        self.declared
    }

    /// Grid points of the semilocal quadrature.
    #[must_use]
    pub fn points(&self) -> usize {
        self.semilocal.points()
    }

    /// Grid points of the nonlocal double sum.
    #[must_use]
    pub fn nonlocal_points(&self) -> usize {
        self.nonlocal.points()
    }

    /// Transient storage one evaluation reserves: the semilocal block
    /// scratch, the nonlocal double sum and potential, and the matrices
    /// formed on the way. For the caller's memory planning; each part still
    /// runs its own admission.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace
    }

    /// The semilocal and the nonlocal energy at `density`, apart, for a
    /// result to record.
    ///
    /// # Errors
    /// As [`FockContribution::evaluate`].
    pub fn energies(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Energies> {
        let value = assemble(ctx, &self.semilocal, Some(&self.nonlocal), density)?;
        Ok(Energies {
            semilocal: value.semilocal,
            nonlocal: value.nonlocal,
        })
    }
}

impl FockContribution for NonlocalXcContribution {
    fn name(&self) -> &'static str {
        self.semilocal.name()
    }

    /// The functional's own global fraction: zero for B97M-V.
    fn exact_exchange(&self) -> f64 {
        self.semilocal.exact_exchange()
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        let value = assemble(ctx, &self.semilocal, Some(&self.nonlocal), density)?;
        Ok(Evaluated {
            energy: value.semilocal + value.nonlocal,
            fock: Some(value.fock),
        })
    }
}
