//! Effective-ion IR on the same immutable reference that supplied the Hessian.
use super::reference::Reference;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        ecp::frequency::{EcpDirectionalRefinement, EcpFrequencies, EcpInfrared, EcpInfraredMode},
        frequency::AnalyticFrequencyInfraredBlock,
        job::JobSpec,
        result::InfraredModeResponseBlock,
    },
};
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_props::ecp::directional;

// At <=4 atoms/32 AOs: two spin-summed matrices require <=16 KiB.
const DENSITY_BYTES: u64 = 1 << 20;
// <=12 modes, <=4 sites per direction; full raw-term reports, modes/bands and
// schema copies. Bounded by the same embedded pair/domain as the Hessian.
const REPORT_BYTES: u64 = 8 << 20;

pub(super) fn requested(spec: &JobSpec) -> bool {
    spec.engine
        .ir_response
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("analytic"))
}

pub(super) fn convention(spec: &JobSpec) -> &'static str {
    match spec.method.method.to_ascii_uppercase().as_str() {
        "ECP-RHF" => "native-paired-rhf-frequencies-ir/1",
        "ECP-ROHF" => "native-paired-rohf-frequencies-ir/1",
        "ECP-RKS" => "native-paired-rks-frequencies-ir/1",
        "ECP-UKS" => "native-paired-uks-frequencies-ir/1",
        _ => "native-paired-uhf-frequencies-ir/1",
    }
}

/// Conservatively added to the complete reference/Hessian/mode peak. This
/// deliberately sums directional construction and retained output instead of
/// assuming a smaller overlapping lifetime. No SCF or grid evaluation here.
pub(super) fn additional_bytes(
    ctx: &Ctx,
    pair: &PairedBasis,
    response_peak: u64,
    response_output: u64,
) -> Result<u64> {
    let dipole = directional::workspace_bytes(ctx, pair)?;
    response_peak
        .checked_add(response_output)
        .and_then(|v| v.checked_add(dipole + DENSITY_BYTES + REPORT_BYTES))
        .ok_or_else(|| super::invalid("infrared", "admission overflow"))
}

pub(super) fn run(
    ctx: &Ctx,
    pair: &PairedBasis,
    reference: &Reference<'_>,
    modes: &Vibrations,
    block: &mut EcpFrequencies,
) -> Result<()> {
    let _reports = ctx.reserve_memory(REPORT_BYTES)?;
    let stage = ctx.stage("ecp-analytic-infrared");
    ctx.check_cancelled()?;
    let mut compact = Vec::new();
    let mut evidence = Vec::new();
    let bands = vibrations::infrared_response(ctx, pair.molecule(), modes, |ctx, d| {
        let (mode, raw) = reference.dipole(ctx, pair, d)?;
        let derivative = mode.dipole_derivative_au;
        compact.push(mode);
        evidence.push(raw);
        Ok(derivative)
    })?;
    let mut compact = compact.into_iter();
    let mut evidence = evidence.into_iter();
    let infrared = AnalyticFrequencyInfraredBlock {
        response_evaluations: bands.bands.evaluations,
        origin_bohr: [0.; 3],
        dipole_derivatives_au: bands.bands.dipole_derivatives.clone(),
        intensities_km_mol: bands.bands.intensities.clone(),
        modes: modes
            .wavenumbers
            .iter()
            .map(|w| if *w > 0. { compact.next() } else { None })
            .collect(),
    };
    let raw = EcpInfrared {
        convention: directional::CONVENTION.into(),
        modes: modes
            .wavenumbers
            .iter()
            .map(|w| if *w > 0. { evidence.next() } else { None })
            .collect(),
    };
    drop(stage);
    ctx.check_cancelled()?;
    block.harmonic.infrared = Some(infrared);
    block.harmonic.spectroscopy_screening_threshold = Some(0.);
    block.infrared = Some(raw);
    Ok(())
}

impl Reference<'_> {
    fn dipole(
        &self,
        ctx: &Ctx,
        pair: &PairedBasis,
        direction: &[[f64; 3]],
    ) -> Result<(InfraredModeResponseBlock, EcpInfraredMode)> {
        let _density = ctx.reserve_memory(DENSITY_BYTES)?;
        // Read the actual state and response, including custom functional and
        // ROHF convention. Dropping the native response releases its matrix
        // owners before dual moments; copied densities/reports remain funded.
        let (p, dp, energy, change, iterations, residual, refinement) = match self {
            Self::Restricted(r) => {
                let x = r.directional(direction)?;
                (
                    r.state().scf.density.clone(),
                    x.relaxed.density.clone(),
                    x.energy_derivative,
                    x.energy_consistency_change,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                    x.refinement,
                )
            }
            Self::Unrestricted(r) => {
                let x = r.directional(direction)?;
                (
                    r.state()
                        .alpha()
                        .density
                        .axpy(1., &r.state().beta().density)?,
                    x.relaxed.spin[0]
                        .density
                        .axpy(1., &x.relaxed.spin[1].density)?,
                    x.energy_derivative,
                    x.energy_consistency_change,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                    x.refinement,
                )
            }
            Self::SharedOrbital(r) => {
                let x = r.directional(direction)?;
                (
                    r.state()
                        .density_alpha()
                        .axpy(1., r.state().density_beta())?,
                    x.relaxed.density[0].axpy(1., &x.relaxed.density[1])?,
                    x.energy_derivative,
                    x.energy_consistency_change,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                    x.refinement,
                )
            }
            Self::KohnSham(r) => {
                let x = r.native.directional(direction)?;
                (
                    r.native
                        .state()
                        .alpha()
                        .density
                        .axpy(1., &r.native.state().beta().density)?,
                    x.relaxed.spin[0]
                        .density
                        .axpy(1., &x.relaxed.spin[1].density)?,
                    x.energy_derivative,
                    x.energy_consistency_change,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                    x.refinement,
                )
            }
        };
        let dipole = directional::evaluate(ctx, pair, &p, &dp, direction)?;
        let compact = InfraredModeResponseBlock {
            dipole_derivative_au: dipole.fixed_origin_derivative,
            energy_derivative: energy,
            iterations,
            relative_residual: residual,
        };
        let raw = EcpInfraredMode {
            fixed_origin_dipole_au: dipole.fixed_origin_au,
            moving_origin_dipole_au: dipole.dipole.au,
            moving_origin_bohr: dipole.dipole.origin,
            moving_origin_derivative_au: dipole.moving_origin_derivative,
            origin_derivative: dipole.origin_derivative,
            electron_count: dipole.electron_count,
            electron_count_derivative: dipole.electron_count_derivative,
            energy_consistency_change: change,
            refinement: refinement.iter().map(radial).collect::<Result<_>>()?,
        };
        ctx.check_cancelled()?;
        Ok((compact, raw))
    }
}

fn radial(
    s: &qemicore_ints::relativistic::semilocal::analytic::Refinement,
) -> Result<EcpDirectionalRefinement> {
    Ok(EcpDirectionalRefinement {
        atom: s.atom,
        radial_order: s.radial_order,
        comparison_order: s.comparison_order,
        value: super::solve::changes(&s.value),
        derivative: super::solve::changes(s.derivative.as_ref().ok_or_else(|| {
            super::invalid("infrared", "native directional radial evidence is missing")
        })?),
    })
}
