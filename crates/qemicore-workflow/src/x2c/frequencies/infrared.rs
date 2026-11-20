//! Complete picture-changed IR on the immutable harmonic reference.
use super::{super::Input, reference::Reference};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        frequency::AnalyticFrequencyInfraredBlock,
        job::JobSpec,
        result::InfraredModeResponseBlock,
        x2c::frequency::{Frequencies, Infrared, InfraredMode},
    },
};
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_props::x2c::directional;

// The existing harmonic peak dominates each native first-response peak, even
// with actual KS tables/callbacks. Add one MiB for copied spin sums, one for the
// live Hessian, two for mode/evidence/band storage, plus the complete property
// peak. Native response owners are dropped before the property evaluation.
pub(super) const ADDITIONAL_BYTES: u64 = (4 << 20) + directional::WORKSPACE_BYTES;
pub(crate) const OMISSION: &str = "X2C analytic IR uses complete nuclear picture-change and relaxed density response on the harmonic reference, at fixed coordinate origin zero. Moving charge-centre and raw metric-count evidence are separate. This is the derivative of the native dipole expectation, not a field-energy derivative. Spin-orbit, two-electron/density-XC picture change, correlation, basis error, anharmonicity, electronic stability, branch continuity and physical intensity accuracy remain uncertified. Nonpositive modes have no bands; degenerate-mode subspace sums, not individual bands, are invariant.";

pub(super) fn requested(spec: &JobSpec) -> bool {
    super::requested(spec)
        && spec
            .engine
            .ir_response
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("analytic"))
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    reference: &Reference<'_>,
    modes: &Vibrations,
    block: &mut Frequencies,
) -> Result<()> {
    let _reports = ctx.reserve_memory(2 << 20)?;
    let stage = ctx.stage("x2c-analytic-infrared");
    ctx.check_cancelled()?;
    let mut compact = Vec::new();
    let mut evidence = Vec::new();
    let bands = vibrations::infrared_response(ctx, &input.mol, modes, |ctx, d| {
        let (mode, raw) = reference.dipole(ctx, input, d)?;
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
    let raw = Infrared {
        convention: directional::CONVENTION.into(),
        modes: modes
            .wavenumbers
            .iter()
            .map(|w| if *w > 0. { evidence.next() } else { None })
            .collect(),
    };
    drop(stage);
    ctx.check_cancelled()?;
    block.harmonic.algorithm.push_str("/analytic-ir/1");
    block.harmonic.infrared = Some(infrared);
    block.infrared = Some(raw);
    Ok(())
}

impl Reference<'_> {
    fn dipole(
        &self,
        ctx: &Ctx,
        input: &Input<'_>,
        direction: &[[f64; 3]],
    ) -> Result<(InfraredModeResponseBlock, InfraredMode)> {
        let _density = ctx.reserve_memory(1 << 20)?;
        let (h, p, dp, energy, metric, iterations, residual) = match self {
            Self::Rhf(r) => {
                let x = r.directional(ctx, direction)?;
                (
                    &r.state().hamiltonian,
                    r.state().density().clone(),
                    x.relaxed.density.clone(),
                    x.energy_derivative,
                    x.metric_residual,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                )
            }
            Self::Uhf(r) => {
                let x = r.directional(ctx, direction)?;
                (
                    &r.state().hamiltonian,
                    r.state()
                        .alpha()
                        .density
                        .axpy(1., &r.state().beta().density)?,
                    x.relaxed.spin[0]
                        .density
                        .axpy(1., &x.relaxed.spin[1].density)?,
                    x.energy_derivative,
                    x.metric_residual,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                )
            }
            Self::Rohf(r) => {
                let x = r.directional(ctx, direction)?;
                (
                    &r.state().hamiltonian,
                    r.state()
                        .density_alpha()
                        .axpy(1., r.state().density_beta())?,
                    x.relaxed.density[0].axpy(1., &x.relaxed.density[1])?,
                    x.energy_derivative,
                    x.metric_residual,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                )
            }
            Self::Ks { native: r, .. } => {
                let x = r.directional(ctx, direction)?;
                (
                    &r.state().hamiltonian,
                    r.state()
                        .alpha()
                        .density
                        .axpy(1., &r.state().beta().density)?,
                    x.relaxed.spin[0]
                        .density
                        .axpy(1., &x.relaxed.spin[1].density)?,
                    x.energy_derivative,
                    x.metric_residual,
                    x.relaxed.iterations,
                    x.relaxed.residual,
                )
            }
        };
        let dipole = directional::evaluate(ctx, &input.mol, h, &p, &dp, direction)?;
        let compact = InfraredModeResponseBlock {
            dipole_derivative_au: dipole.fixed_origin_derivative,
            energy_derivative: energy,
            iterations,
            relative_residual: residual,
        };
        let raw = InfraredMode {
            fixed_origin_dipole_au: dipole.fixed_origin_au,
            moving_origin_dipole_au: dipole.dipole.au,
            moving_origin_bohr: dipole.dipole.origin,
            moving_origin_derivative_au: dipole.moving_origin_derivative,
            origin_derivative: dipole.origin_derivative,
            electron_count: dipole.electron_count,
            electron_count_derivative: dipole.electron_count_derivative,
            metric_residual: metric.max(dipole.metric_residual),
        };
        ctx.check_cancelled()?;
        Ok((compact, raw))
    }
}
