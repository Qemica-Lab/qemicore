//! Explicit solver-family dispatch; restricted jobs never converge a UHF state.
use super::hessian_view::Hessian;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{ecp::EcpPlan, job::JobSpec, result::CalcResult},
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_scf::model::response::{self, hessian, restricted, restricted_open};

pub(super) enum Reference<'a> {
    Restricted(Box<restricted::Reference<'a>>),
    Unrestricted(Box<response::Reference<'a>>),
    SharedOrbital(Box<restricted_open::Reference<'a>>),
    KohnSham(Box<super::ks::Reference<'a>>),
}

pub(super) struct Summary {
    pub family: &'static str,
    pub convention: Option<&'static str>,
    pub convergence: f64,
    pub max_iterations: u32,
    pub cutoff: f64,
    pub iterations: u32,
    pub energy: f64,
}

impl<'a> Reference<'a> {
    pub(super) fn new(
        ctx: &'a Ctx,
        spec: &JobSpec,
        pair: &'a PairedBasis,
        sites: &'a [Site<'a>],
    ) -> Result<Self> {
        if super::super::ks::requested(spec) {
            Ok(Self::KohnSham(Box::new(super::ks::Reference::new(
                ctx, spec, pair, sites,
            )?)))
        } else if super::restricted(spec) {
            Ok(Self::Restricted(Box::new(restricted::Reference::new(
                ctx,
                pair.molecule(),
                pair.basis(),
                sites,
                super::settings(),
            )?)))
        } else if super::shared_orbital(spec) {
            Ok(Self::SharedOrbital(Box::new(
                restricted_open::Reference::new(
                    ctx,
                    pair.molecule(),
                    pair.basis(),
                    sites,
                    super::settings(),
                    super::super::config::rohf(spec),
                )?,
            )))
        } else if spec.method.method.eq_ignore_ascii_case("ECP-UHF") {
            Ok(Self::Unrestricted(Box::new(response::Reference::new(
                ctx,
                pair.molecule(),
                pair.basis(),
                sites,
                super::settings(),
            )?)))
        } else {
            Err(super::invalid(
                "frequencies",
                "unsupported native frequency reference",
            ))
        }
    }

    pub(super) fn hessian(&self, settings: hessian::Settings) -> Result<Hessian<'a>> {
        match self {
            Self::Restricted(r) => r.hessian(settings).map(Hessian::Hf),
            Self::Unrestricted(r) => r.hessian(settings).map(Hessian::Hf),
            Self::SharedOrbital(r) => r.hessian(settings).map(Hessian::Hf),
            Self::KohnSham(r) => r.native.hessian(settings).map(Hessian::Ks),
        }
    }

    pub(super) fn summary(&self) -> Summary {
        match self {
            Self::KohnSham(r) => {
                let state = r.native.state();
                let s = state.settings().model.scf;
                Summary {
                    family: if state.spin() == qemicore_dft::ecp::Spin::Restricted {
                        "ECP-RKS"
                    } else {
                        "ECP-UKS"
                    },
                    convention: None,
                    convergence: s.convergence,
                    max_iterations: s.max_iterations,
                    cutoff: s.linear_dependency_threshold,
                    iterations: state.iterations(),
                    energy: state.energy_total(),
                }
            }
            Self::SharedOrbital(r) => {
                let s = r.state().settings();
                Summary {
                    family: "ECP-ROHF",
                    convention: Some(match r.state().convention() {
                        qemicore_scf::rohf::Convention::Roothaan => "roothaan",
                        qemicore_scf::rohf::Convention::Davidson => "davidson",
                    }),
                    convergence: s.convergence,
                    max_iterations: s.max_iterations,
                    cutoff: s.linear_dependency_threshold,
                    iterations: r.state().iterations(),
                    energy: r.state().energy_total(),
                }
            }
            Self::Restricted(r) => {
                let s = restricted::scf_settings();
                Summary {
                    family: "ECP-RHF",
                    convention: None,
                    convergence: s.convergence,
                    max_iterations: s.max_iterations,
                    cutoff: s.linear_dependency_threshold,
                    iterations: r.state().scf.iterations,
                    energy: r.state().scf.energy_total,
                }
            }
            Self::Unrestricted(r) => {
                let s = r.state().settings();
                Summary {
                    family: "ECP-UHF",
                    convention: None,
                    convergence: s.convergence,
                    max_iterations: s.max_iterations,
                    cutoff: s.linear_dependency_threshold,
                    iterations: r.state().iterations(),
                    energy: r.state().energy_total(),
                }
            }
        }
    }

    pub(super) fn record(&self, plan: &EcpPlan, result: &mut CalcResult) -> Result<()> {
        match self {
            Self::KohnSham(r) => super::solve::record_ks_state(
                plan,
                result,
                r.native.state(),
                r.diagnostics.clone(),
                qemicore_dft::ecp::OMISSION,
            ),
            Self::Restricted(r) => super::solve::record_rhf(plan, result, r.state()),
            Self::Unrestricted(r) => super::solve::record_uhf(plan, result, r.state()),
            Self::SharedOrbital(r) => super::solve::record_rohf(plan, result, r.state()),
        }
    }

    pub(super) fn ks_metadata(
        &self,
    ) -> Option<qemicore_common::schema::result::KohnShamInfraredBlock> {
        match self {
            Self::KohnSham(r) => Some(r.metadata.clone()),
            _ => None,
        }
    }
}
