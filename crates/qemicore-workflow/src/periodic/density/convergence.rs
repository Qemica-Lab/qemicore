//! Native periodic stability integration; the plane-wave metric fixes traces.
use super::{Complex, Ctx, Grid, Result, Spec, convention, traces};
use qemicore_common::schema::periodic_bader::convergence as wire;
use qemicore_props::bader::periodic::{self, convergence as native};

pub(super) fn settings(s: &Spec) -> Result<Option<native::Settings>> {
    let Some(c) = s.convergence else {
        return Ok(None);
    };
    let (expected_electrons, expected_spin) = traces(s)?;
    Ok(Some(native::Settings {
        radius: s.association_radius,
        convention: convention(s),
        population_tolerance: c.population_tolerance,
        count_tolerance: c.count_tolerance,
        volume_tolerance_bohr3: c.volume_tolerance_bohr3,
        expected_electrons,
        expected_spin,
        max_rounds: c.max_rounds,
        consecutive_rounds: c.consecutive_rounds,
    }))
}

pub(super) fn workspace(s: &Spec, grid: &Grid, sites: usize) -> Result<u64> {
    match settings(s)? {
        Some(settings) => native::workspace_bytes::<Complex>(grid, s.modes.len(), sites, settings),
        None => periodic::workspace_bytes::<Complex>(grid, s.modes.len(), sites),
    }
}

pub(super) fn history_payload(s: &Spec, sites: usize) -> u64 {
    // Called only after native validation: at most 8 rounds and 128 sites.
    // Three site vectors, scalar/coordinate/diagnostic text, both wire copies.
    s.convergence.map_or(0, |c| {
        c.max_rounds as u64 * 16 * (sites as u64 * 256 + 8192)
    })
}

pub(super) fn report(ctx: &Ctx, s: &Spec, r: &native::Analysis<'_>) -> Result<wire::Info> {
    let mut history = Vec::with_capacity(r.history.len());
    for h in &r.history {
        ctx.check_cancelled()?;
        history.push(wire::Round {
            samples: h.samples.each_ref().map(sample),
            charge_range: h.charge_range,
            spin_range: h.spin_range,
            volume_range_bohr3: h.volume_range_bohr3,
            passed: h.passed,
        });
    }
    Ok(wire::Info {
        method: r.method.into(),
        settings: s.convergence.expect("requested convergence").into(),
        initial_counts: s.counts,
        expected_electrons: r.settings.expected_electrons,
        expected_spin: r.settings.expected_spin,
        stop: match &r.stop {
            native::Stop::Converged => wire::Stop::Converged,
            native::Stop::RoundLimit => wire::Stop::RoundLimit,
            native::Stop::GridLimit(error) => wire::Stop::GridLimit(error.clone()),
        },
        history,
    })
}

fn sample(s: &native::Sample) -> wire::Sample {
    wire::Sample {
        origin: s.origin,
        spacing: s.spacing,
        steps: s.steps,
        counts: s.counts,
        phase_mask: s.phase_mask,
        refined: s.refined,
        charges: s.charges.clone(),
        spins: s.spins.clone(),
        volumes_bohr3: s.volumes_bohr3.clone(),
        electron_difference: s.electron_difference,
        spin_difference: s.spin_difference,
        partition_difference: s.partition_difference,
        spin_partition_difference: s.spin_partition_difference,
        volume_difference_bohr3: s.volume_difference_bohr3,
        unassigned_electrons: s.unassigned_electrons,
        unassigned_basins: s.unassigned_basins,
        basins: s.basins,
    }
}
