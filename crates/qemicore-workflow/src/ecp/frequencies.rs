//! Standalone model-specific HF/KS frequencies, with no electronic fallback.
//!
//! Two Hessians, one harmonic analysis: the LANL2DZ pairs' analytic Hessian
//! (this module and its siblings) and the def2 pairs' central differences of
//! their analytic gradients ([`differenced`]). Both feed the same physical
//! masses, mode analysis, report block, opt-in thermochemistry, omission,
//! stationarity warning and optimization verification.
use super::{Input, invalid, sites, solve};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        ecp::{EcpPlan, frequency::EcpFrequencyPlan},
        job::JobSpec,
        result::CalcResult,
    },
};
use qemicore_opt::vibrations;
use qemicore_scf::model::response::{self, hessian, restricted, restricted_open};

pub(super) mod differenced;
mod hessian_view;
mod infrared;
mod ks;
mod reference;
mod report;
pub(crate) mod thermo;
use reference::Reference;
pub(crate) const CONVENTION: &str = "native-paired-uhf-frequencies/1";
pub(crate) const RHF_CONVENTION: &str = "native-paired-rhf-frequencies/1";
pub(crate) const ROHF_CONVENTION: &str = "native-paired-rohf-frequencies/1";
pub(crate) const RKS_CONVENTION: &str = "native-paired-rks-frequencies/1";
pub(crate) const UKS_CONVENTION: &str = "native-paired-uks-frequencies/1";
pub(crate) const OMISSION: &str = "ECP harmonic modes use physical atomic masses and a frozen-core valence UHF Hessian. Radial comparisons, response residuals and reconstruction defects do not bound frequency errors. Core relaxation, spin-orbit, anharmonicity and physical accuracy are not certified. No IR/Raman, isotope mixtures or thermochemical corrections are implied.";

/// A frequency job on the routes' own harmonic blocks: every method but the
/// correlated and multireference ones, whose numerical Hessian is
/// [`super::numerical`]'s.
pub(super) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("frequencies") && !super::numerical::requested(spec)
}

/// A harmonic reference is built: a frequency job, or an optimization that
/// asked for its final geometry to be checked by one.
pub(super) fn needed(spec: &JobSpec) -> bool {
    requested(spec) || super::optimization::verification_requested(spec)
}

/// IR intensities were asked for, in the route's own words: `analytic` on
/// the LANL2DZ pairs, `finite-difference` on def2.
pub(super) fn infrared_requested(spec: &JobSpec) -> bool {
    if super::general::route(spec) {
        differenced::infrared_requested(spec)
    } else {
        infrared::requested(spec)
    }
}

fn restricted(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case("ECP-RHF")
}

fn shared_orbital(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case("ECP-ROHF")
}

pub(super) fn convention(spec: &JobSpec) -> &'static str {
    if infrared::requested(spec) {
        return infrared::convention(spec);
    }
    if restricted(spec) {
        RHF_CONVENTION
    } else if shared_orbital(spec) {
        ROHF_CONVENTION
    } else if spec.method.method.eq_ignore_ascii_case("ECP-RKS") {
        RKS_CONVENTION
    } else if super::ks::requested(spec) {
        UKS_CONVENTION
    } else {
        CONVENTION
    }
}

/// What the harmonic block does not account for. `thermal` says a
/// thermochemical correction was actually published beside it, which a request
/// alone does not: a refused one leaves the closing sentence as it was.
pub(crate) fn omission(spec: &JobSpec, thermal: bool) -> String {
    if thermal {
        return omission(spec, false).replace(
            ", isotope mixtures or thermochemical corrections are implied.",
            " or isotope mixtures are implied.",
        );
    }
    if infrared_requested(spec) {
        let mut plain = spec.clone();
        plain.engine.ir_response = None;
        return omission(&plain, false).replace(
            "No IR/Raman",
            if super::general::route(spec) {
                differenced::INFRARED_OMISSION
            } else {
                "Effective-ion analytic IR omits core response and effective-operator corrections. No Raman"
            },
        );
    }
    let base = if super::general::route(spec) {
        differenced::OMISSION
    } else {
        OMISSION
    };
    if restricted(spec) {
        base.replace("UHF", "RHF")
    } else if shared_orbital(spec) {
        base.replace("UHF", "ROHF")
    } else if super::ks::requested(spec) {
        base.replace(
            "UHF",
            if super::ks::spin(spec) == qemicore_dft::ecp::Spin::Restricted {
                "RKS"
            } else {
                "UKS"
            },
        )
    } else {
        base.into()
    }
}

pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if !needed(spec) {
        return Ok(());
    }
    let general = super::general::route(spec);
    if general {
        // The def2 Hessian and IR controls, refused in this route's words.
        differenced::validate(spec)?;
    }
    // Only a frequency job carries IR; on any other task the engine
    // validation refuses the field by its absence from the allowed set.
    if !general
        && requested(spec)
        && spec
            .engine
            .ir_response
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("analytic"))
    {
        return Err(invalid(
            "engine.ir_response",
            "paired ECP frequencies support only analytic IR; no numerical fallback",
        ));
    }
    if !(restricted(spec)
        || shared_orbital(spec)
        || super::ks::requested(spec)
        || spec.method.method.eq_ignore_ascii_case("ECP-UHF"))
        || (!general
            && spec
                .engine
                .hessian_response
                .as_ref()
                .is_some_and(|s| !s.eq_ignore_ascii_case("analytic")))
    {
        return Err(invalid(
            "frequencies",
            "requires explicit ECP-RHF/UHF/ROHF/RKS/UKS and analytic Hessian response; no spin-family or numerical fallback",
        ));
    }
    if let Some(t) = &spec.engine.thermo {
        // Reject unbounded programmatic arrays before copying accepted
        // controls: the paired route's four atoms, a geometry's 512 lines.
        let most = if general { 512 } else { 4 };
        if t.masses_u.as_ref().is_some_and(|m| {
            m.is_empty()
                || m.len() > most
                || m.iter()
                    .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
        }) {
            return Err(invalid(
                "engine.thermo.masses_u",
                if general {
                    "requires one finite 1e-6..=1e6 u mass per atom, at most 512"
                } else {
                    "requires one finite 1e-6..=1e6 u mass per atom, at most four"
                },
            ));
        }
        // Conditions on a frequency job, masses alone under verification;
        // named isotopes and rotor controls on neither.
        thermo::validate(spec)?;
    }
    Ok(())
}

/// The canonical Hessian route of a harmonic job (or verified
/// optimization): `analytic` on the LANL2DZ pairs, `finite-difference` on
/// def2; `None` off the harmonic routes.
pub(super) fn hessian_response(spec: &JobSpec) -> Option<String> {
    needed(spec).then(|| {
        if super::general::route(spec) {
            "finite-difference".into()
        } else {
            "analytic".into()
        }
    })
}

/// The canonical central-difference step: def2 harmonic jobs only.
pub(super) fn hessian_step(spec: &JobSpec) -> Option<f64> {
    (needed(spec) && super::general::route(spec)).then(|| differenced::step(spec))
}

/// The canonical `engine.thermo` of a paired job, `None` off the harmonic routes.
pub(super) fn thermo_controls(
    spec: &JobSpec,
) -> Result<Option<qemicore_common::schema::job::ThermoSpec>> {
    if needed(spec) {
        thermo::controls(spec)
    } else {
        Ok(None)
    }
}

fn settings() -> response::Settings {
    response::Settings {
        envelope: super::ENVELOPE,
        ..response::Settings::default()
    }
}

pub(super) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
) -> Result<Option<EcpFrequencyPlan>> {
    if !requested(spec) {
        return Ok(None);
    }
    let mol = pair.molecule();
    let masses_u = qemicore_mol::molecule::masses_u(
        mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    let mixed = hessian::Settings::default();
    // Opt-in; evaluated after the Hessian while its owners are still live.
    let thermochemistry = thermo::plan(ctx, spec, mol, &masses_u)?;
    let admit = |mut plan: EcpFrequencyPlan| -> Result<Option<EcpFrequencyPlan>> {
        if let Some(thermal) = thermochemistry {
            plan.native_required_bytes = plan
                .native_required_bytes
                .checked_add(thermal.additional_bytes)
                .ok_or_else(|| invalid("frequencies", "thermochemistry admission overflow"))?;
            plan.thermochemistry = Some(thermal);
        }
        Ok(Some(plan))
    };
    if super::general::route(spec) {
        return admit(differenced::plan(ctx, spec, pair, masses_u)?);
    }
    if super::ks::requested(spec) {
        return admit(ks::plan(ctx, spec, pair, masses_u)?);
    }
    let planner = if restricted(spec) {
        restricted::hessian::work_plan
    } else if shared_orbital(spec) {
        restricted_open::hessian::work_plan
    } else {
        hessian::work_plan
    };
    let plan = planner(ctx, mol, pair.basis(), &sites(pair), settings(), mixed)?;
    let modes = response::REFERENCE_BYTES
        + plan.hessian.output_bytes
        + vibrations::workspace_bytes(mol.len())?;
    let mut result = EcpFrequencyPlan {
        masses_u,
        mixed_tolerance: mixed.mixed_tolerance,
        coordinates: plan.hessian.coordinates,
        mixed_pairs: plan.hessian.pairs,
        native_required_bytes: plan.required_bytes.max(modes),
        hessian_output_bytes: plan.hessian.output_bytes,
        thermochemistry: None,
    };
    if infrared::requested(spec) {
        result.native_required_bytes += infrared::additional_bytes(
            ctx,
            pair,
            plan.reference.directional_bytes,
            plan.reference.response_output_bytes,
        )?;
    }
    admit(result)
}

pub(super) fn run(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    evaluate(ctx, spec, &input.pair, &input.identity, result)
}

/// One harmonic job on `pair` under `identity`, whose `frequencies` plan was
/// priced for exactly this geometry. A standalone frequency job passes its
/// loaded input; optimization verification passes the final geometry. The
/// def2 route differences its gradients ([`differenced::evaluate`]).
pub(super) fn evaluate(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    identity: &EcpPlan,
    result: &mut CalcResult,
) -> Result<()> {
    if super::general::route(spec) {
        return differenced::evaluate(ctx, spec, pair, identity, result);
    }
    let stage = ctx.stage(if restricted(spec) {
        "ecp-rhf-frequencies"
    } else if shared_orbital(spec) {
        "ecp-rohf-frequencies"
    } else if super::ks::requested(spec) {
        "ecp-ks-frequencies"
    } else {
        "ecp-uhf-frequencies"
    });
    ctx.check_cancelled()?;
    let sites = sites(pair);
    let plan = identity
        .frequencies
        .as_ref()
        .expect("planned ECP frequencies");
    let reference = Reference::new(ctx, spec, pair, &sites)?;
    let owned = reference.hessian(hessian::Settings {
        mixed_tolerance: plan.mixed_tolerance,
    })?;
    let hessian = owned.view();
    if hessian.work_plan.output_bytes != plan.hessian_output_bytes
        || hessian.work_plan.coordinates != plan.coordinates
        || hessian.work_plan.pairs != plan.mixed_pairs
    {
        return Err(invalid(
            "frequencies",
            "native Hessian changed its admitted plan",
        ));
    }
    let modes = vibrations::run_with_masses(ctx, pair.molecule(), hessian.matrix, &plan.masses_u)?;
    let mut block = report::block(spec, pair, &reference, &hessian, &modes)?;
    if infrared::requested(spec) {
        infrared::run(ctx, pair, &reference, &modes, &mut block)?;
    }
    let thermal_warnings = thermal(ctx, spec, pair, plan, &modes.wavenumbers, &mut block)?;
    let max_force = hessian
        .gradient
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0., f64::max);
    // Complete every fallible numerical/report step and the leave callback before
    // publishing model results; cancellation never publishes a partial Hessian.
    drop(stage);
    ctx.check_cancelled()?;
    reference.record(identity, result)?;
    publish(spec, block, max_force, thermal_warnings, result);
    Ok(())
}

/// The opt-in thermochemistry on the published modes, into `block`; its
/// warnings are held back until the result is published, and a refusal keeps
/// the frequencies.
fn thermal(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpFrequencyPlan,
    wavenumbers: &[f64],
    block: &mut qemicore_common::schema::ecp::frequency::EcpFrequencies,
) -> Result<Vec<qemicore_common::error::Warning>> {
    let mut warnings = Vec::new();
    if let Some(admitted) = &plan.thermochemistry {
        block.thermochemistry = thermo::run(
            ctx,
            spec,
            pair.molecule(),
            &plan.masses_u,
            admitted,
            wavenumbers,
            &mut warnings,
        )?;
    }
    Ok(warnings)
}

/// Publish a finished harmonic block on a recorded reference: the block, its
/// omission, the stationarity warning and the thermochemistry's statements.
/// Infallible, so nothing partial is ever left behind.
fn publish(
    spec: &JobSpec,
    block: qemicore_common::schema::ecp::frequency::EcpFrequencies,
    max_force: f64,
    mut thermal_warnings: Vec<qemicore_common::error::Warning>,
    result: &mut CalcResult,
) {
    let thermal = block.thermochemistry.is_some();
    result
        .ecp
        .as_mut()
        .expect("recorded model reference")
        .frequencies = Some(block);
    result.unc.omitted.push(omission(spec, thermal));
    crate::execute::frequency_stationarity_warning(max_force, &mut result.warnings);
    result.warnings.append(&mut thermal_warnings);
    if thermal {
        result.unc.omitted.push(thermo::ROUTE.omission.into());
        result.warnings.push(qemicore_common::error::Warning {
            code: thermo::ROUTE.warning.into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "ecp/thermochemistry".into(),
            message: thermo::ROUTE.omission.into(),
        });
    }
}
