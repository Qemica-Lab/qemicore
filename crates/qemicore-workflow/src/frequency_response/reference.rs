//! A single retained primary HF/KS reference for energy, Hessian and analytic IR.
use crate::molecular_response::{
    KohnShamReference as Ks, Reference as Rhf, Response, RestrictedOpenReference as Rohf,
    UnrestrictedReference as Uhf,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx, schema::job::JobSpec};
use qemicore_mol::Molecule;
use qemicore_scf::cphf::block::{BlockSettings, Report, ResponseError};
use qemicore_scf::cphf::directional::{
    molecular, restricted_open::molecular as restricted_open,
    unrestricted::molecular as unrestricted,
};
use qemicore_tensor::dense::Matrix;

pub(crate) enum Reference<'a> {
    Rhf(Box<Rhf<'a>>),
    Uhf(Box<Uhf<'a>>),
    Rohf(Box<Rohf<'a>>),
    Ks(Box<Ks<'a>>),
}

impl<'a> Reference<'a> {
    pub(crate) fn new(
        ctx: &'a Ctx,
        spec: &JobSpec,
        mol: &'a Molecule,
        basis: &'a BasisSet,
    ) -> Result<Self> {
        if super::kohn_sham(spec) {
            Ok(Self::Ks(Box::new(super::ks::reference(
                ctx, spec, mol, basis, true,
            )?)))
        } else if super::unrestricted(spec) {
            Ok(Self::Uhf(Box::new(Uhf::new(ctx, mol, basis)?)))
        } else if super::restricted_open(spec) {
            Ok(Self::Rohf(Box::new(Rohf::new(
                ctx,
                mol,
                basis,
                qemicore_scf::rohf::Convention::Roothaan,
            )?)))
        } else {
            Ok(Self::Rhf(Box::new(Rhf::new(ctx, mol, basis)?)))
        }
    }

    pub(crate) fn rhf(&self) -> Option<&Rhf<'a>> {
        match self {
            Self::Rhf(r) => Some(r),
            Self::Uhf(_) | Self::Rohf(_) | Self::Ks(_) => None,
        }
    }

    pub(crate) fn uhf(&self) -> Option<&Uhf<'a>> {
        match self {
            Self::Uhf(r) => Some(r),
            Self::Rhf(_) | Self::Rohf(_) | Self::Ks(_) => None,
        }
    }

    pub(crate) fn rohf(&self) -> Option<&Rohf<'a>> {
        match self {
            Self::Rohf(r) => Some(r),
            Self::Rhf(_) | Self::Uhf(_) | Self::Ks(_) => None,
        }
    }

    pub(crate) fn ks(&self) -> Option<&Ks<'a>> {
        match self {
            Self::Ks(r) => Some(r),
            _ => None,
        }
    }

    pub(crate) fn iterations(&self) -> u32 {
        match self {
            Self::Rhf(r) => r.state().iterations,
            Self::Uhf(r) => r.state().iterations,
            Self::Rohf(r) => r.state().iterations,
            Self::Ks(r) => r.state().iterations(),
        }
    }

    pub(crate) fn energy(&self) -> f64 {
        match self {
            Self::Rhf(r) => r.state().energy_total,
            Self::Uhf(r) => r.state().energy_total,
            Self::Rohf(r) => r.state().energy_total,
            Self::Ks(r) => r.state().energy_total(),
        }
    }

    pub(crate) fn dipole(&self, direction: &[[f64; 3]]) -> Result<Response> {
        match self {
            Self::Rhf(r) => r.dipole(direction),
            Self::Uhf(r) => r.dipole(direction),
            Self::Rohf(r) => r.dipole(direction),
            Self::Ks(r) => r.dipole(direction),
        }
    }

    pub(crate) fn hessian(&self) -> Result<Hessian<'a>> {
        match self {
            Self::Rhf(r) => r.hessian().map(Hessian::Rhf),
            Self::Uhf(r) => r.hessian().map(Hessian::Uhf),
            Self::Rohf(r) => r.hessian().map(Hessian::Rohf),
            Self::Ks(r) => r.hessian().map(Hessian::Ks),
        }
    }

    /// The Hessian with all responses in one block solve, with the solve's
    /// report, residual error estimate and (on request) relaxed densities.
    pub(crate) fn hessian_block(&self, settings: &BlockSettings) -> Result<(Hessian<'a>, Block)> {
        // Each reference has its own `BlockHessian` type with the same
        // three members beside the Hessian; one arm body for all four.
        macro_rules! split {
            ($variant:ident, $solve:expr) => {
                $solve.map(|b| {
                    let block = Block {
                        report: b.report,
                        error: b.error,
                        densities: b.densities,
                    };
                    (Hessian::$variant(b.hessian), block)
                })
            };
        }
        match self {
            Self::Rhf(r) => split!(Rhf, r.hessian_block(settings)),
            Self::Uhf(r) => split!(Uhf, r.hessian_block(settings)),
            Self::Rohf(r) => split!(Rohf, r.hessian_block(settings)),
            Self::Ks(r) => split!(Ks, r.hessian_block(settings)),
        }
    }

    /// The spin-summed reference density, in the AO basis the relaxed
    /// density derivatives are in.
    pub(crate) fn total_density(&self) -> Result<Matrix<f64>> {
        match self {
            Self::Rhf(r) => Ok(r.state().density.clone()),
            Self::Uhf(r) => {
                let state = r.state();
                state.alpha.density.axpy(1., &state.beta.density)
            }
            Self::Rohf(r) => {
                let state = r.state();
                state.density_alpha.axpy(1., &state.density_beta)
            }
            Self::Ks(r) => {
                let channels = r.state().channels();
                channels[0].density.axpy(1., &channels[1].density)
            }
        }
    }
}

/// What a block solve adds to its Hessian.
pub(crate) struct Block {
    pub report: Report,
    pub error: ResponseError,
    pub densities: Vec<Matrix<f64>>,
}

// Keep the original output reservation alive throughout mode/property assembly.
pub(crate) enum Hessian<'a> {
    Rhf(molecular::hessian::Hessian<'a>),
    Uhf(unrestricted::hessian::Hessian<'a>),
    Rohf(restricted_open::hessian::Hessian<'a>),
    Ks(qemicore_dft::molecular::hessian::Hessian<'a>),
}

pub(crate) struct HessianView<'a> {
    pub matrix: &'a Matrix<f64>,
    pub gradient: &'a [[f64; 3]],
    pub asymmetry: f64,
    pub translational_residual: f64,
    pub iterations: &'a [usize],
    pub residuals: &'a [f64],
}

impl Hessian<'_> {
    pub(crate) fn view(&self) -> HessianView<'_> {
        match self {
            Self::Ks(h) => HessianView {
                matrix: &h.matrix,
                gradient: &h.gradient,
                asymmetry: h.asymmetry,
                translational_residual: h.translational_residual,
                iterations: &h.iterations,
                residuals: &h.residuals,
            },
            Self::Rohf(h) => HessianView {
                matrix: &h.matrix,
                gradient: &h.gradient,
                asymmetry: h.asymmetry,
                translational_residual: h.translational_residual,
                iterations: &h.iterations,
                residuals: &h.residuals,
            },
            Self::Rhf(h) => HessianView {
                matrix: &h.matrix,
                gradient: &h.gradient,
                asymmetry: h.asymmetry,
                translational_residual: h.translational_residual,
                iterations: &h.iterations,
                residuals: &h.residuals,
            },
            Self::Uhf(h) => HessianView {
                matrix: &h.matrix,
                gradient: &h.gradient,
                asymmetry: h.asymmetry,
                translational_residual: h.translational_residual,
                iterations: &h.iterations,
                residuals: &h.residuals,
            },
        }
    }
}
