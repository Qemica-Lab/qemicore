//! The vibronic workflow's quantum step (`vibronic.quantum = true`, research
//! track): the Franck–Condon profile of the relation the vibronic step found,
//! drawn from a simulated Gaussian boson sampler beside the exact profile.
//!
//! The solvers are those of `qemicore_opt::anharmonic::quantum::vibronic`:
//! [`ExactFranckCondon`] (the Sharp–Rosenstock recursion, the classical
//! default) and [`BosonSampling`] (the device of Huh *et al.* 2015, its
//! output amplitudes computed exactly and sampled with a seed), selected
//! through their [`Registry`] under a quantum verdict because the job asked
//! for it. The problem is the relation as the report states it — the
//! Duschinsky matrix `J`, the dimensionless displacement and both states'
//! wavenumbers, the same `max_quanta` — so the sampled histogram and the
//! exact one are binned over the same final states. The photonic figures
//! (squeezing, displacements, mean photons, samples for the sampler's own
//! histogram guarantee) come with the sampled solution from
//! `qemicore_resource::bosonic::photonic`.
//!
//! # What is not here
//!
//! Optical loss, detector inefficiency and photon-number resolution (an
//! ideal device); hot bands and Herzberg–Teller intensities, as in the exact
//! profile; an advantage claim — the library's own verdict, recorded beside
//! the job's, is classical whenever the recursion lists every final state.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::{VibronicAnalysis, VibronicSpec};
use qemicore_common::schema::quantum_solvers::{PhotonicCost, SolverErrorTerm, VibronicQuantum};
use qemicore_common::{QError, Result};
use qemicore_opt::anharmonic::quantum::vibronic::{
    self, BosonSampling, ExactFranckCondon, VibronicProblem,
};
use qemicore_opt::anharmonic::quantum::{Basis, Registry, Route, Solver, Verdict};
use qemicore_tensor::dense::Matrix;

use super::analysis;

/// Samples drawn when the job names none.
pub(crate) const DEFAULT_SAMPLES: u64 = 4096;

/// Most samples a job may ask for.
pub(crate) const MAX_SAMPLES: u64 = 10_000_000;

/// Bin width, cm⁻¹, when the job names none.
pub(crate) const DEFAULT_BIN_WIDTH: f64 = 100.0;

/// The sampler's resolved controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sampling {
    pub(crate) samples: u64,
    pub(crate) bin_width: f64,
    pub(crate) seed: u64,
}

fn invalid(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("vibronic.{member}"),
        message,
    }
}

/// The sampler's controls of a request, checked: `None` without `quantum =
/// true`, and `sampling` refused without it.
///
/// # Errors
/// `INVALID_INPUT` naming the member.
pub(crate) fn controls(request: &VibronicSpec) -> Result<Option<Sampling>> {
    if request.quantum != Some(true) {
        if request.sampling.is_some() {
            return Err(invalid(
                "sampling",
                "the sampler's controls are read with vibronic.quantum = true only; they would \
                 be accepted and discarded"
                    .into(),
            ));
        }
        return Ok(None);
    }
    let given = request.sampling.clone().unwrap_or_default();
    let samples = given.samples.unwrap_or(DEFAULT_SAMPLES);
    if !(1..=MAX_SAMPLES).contains(&samples) {
        return Err(invalid(
            "sampling.samples",
            format!("between 1 and {MAX_SAMPLES}; got {samples}"),
        ));
    }
    let bin_width = given.bin_width.unwrap_or(DEFAULT_BIN_WIDTH);
    if !(bin_width.is_finite() && bin_width > 0.0) {
        return Err(invalid(
            "sampling.bin_width",
            format!("a positive finite width in cm⁻¹; got {bin_width:e}"),
        ));
    }
    Ok(Some(Sampling {
        samples,
        bin_width,
        seed: given.seed.unwrap_or(0),
    }))
}

fn basis_name(basis: Basis) -> &'static str {
    match basis {
        Basis::Measured => "measured",
        Basis::Bound => "bound",
        Basis::Heuristic => "heuristic",
    }
}

/// Sample the profile of `found`, the relation between `initial` and
/// `final_state`, and bin the exact one beside it.
///
/// # Errors
/// What the stored analyses and the solvers refuse; cancellation.
pub(crate) fn run(
    ctx: &Ctx,
    initial: &analysis::State<'_>,
    final_state: &analysis::State<'_>,
    found: &VibronicAnalysis,
    controls: &Sampling,
) -> Result<VibronicQuantum> {
    let ctx = ctx.child("vibronic/sampling");
    let first = analysis::harmonic(initial)?;
    let second = analysis::harmonic(final_state)?;
    let modes = found.modes;
    let mut rotation = Matrix::zeros(modes, modes);
    for (f, row) in found.rotation.iter().enumerate() {
        for (i, value) in row.iter().enumerate() {
            rotation.set(f, i, *value);
        }
    }
    let problem = VibronicProblem {
        initial_wavenumbers: first.vibrations.wavenumbers.clone(),
        final_wavenumbers: second.vibrations.wavenumbers.clone(),
        rotation,
        displacement: found.dimensionless_displacement.clone(),
        max_quanta: found.max_quanta,
        bin_width: controls.bin_width,
        samples: controls.samples,
        seed: controls.seed,
    };
    let library = vibronic::verdict(&problem);
    let exact_solver = ExactFranckCondon;
    let sampler = BosonSampling;
    let registry = Registry::new(&exact_solver)?.with(&sampler);
    let verdict = Verdict::quantum(
        "vibronic.quantum = true: the job asked for the boson sampler (research; an ideal \
         device simulated exactly, then sampled with a seed)",
    );
    let outcome = registry.solve(&ctx, &verdict, &problem)?;
    let sampled = outcome.choice.verdict.route == Route::Quantum && !outcome.choice.fallback;
    let exact = if sampled {
        ExactFranckCondon.solve(&ctx, &problem)?
    } else {
        outcome.solution.clone()
    };
    let solution = &outcome.solution;
    let bins = solution.histogram.len().max(exact.histogram.len());
    let at = |h: &[f64], b: usize| h.get(b).copied().unwrap_or(0.0);
    let largest_bin_deviation = (0..bins)
        .map(|b| (at(&solution.histogram, b) - at(&exact.histogram, b)).abs())
        .fold(0.0_f64, f64::max);
    Ok(VibronicQuantum {
        track: "research".into(),
        choice: outcome.choice.summary(),
        library_verdict: format!("{:?}: {}", library.route, library.reason),
        solver: solution.solver.label(),
        samples: solution.samples,
        seed: controls.seed,
        bin_width: controls.bin_width,
        histogram: solution.histogram.clone(),
        exact_histogram: exact.histogram.clone(),
        overflow: solution.overflow,
        largest_bin_deviation,
        photonic: solution.photonic.as_ref().map(|p| PhotonicCost {
            modes: p.modes,
            squeezing_db: p.squeezing_db.clone(),
            max_squeezing_db: p.max_squeezing_db,
            input_displacement: p.input_displacement.clone(),
            mean_photons: p.mean_photons,
            samples: p.samples,
            model: p.model.clone(),
        }),
        errors: solution
            .errors
            .iter()
            .map(|t| SolverErrorTerm {
                name: t.name.into(),
                value: t.value,
                unit: t.unit.into(),
                basis: basis_name(t.basis).into(),
                detail: t.detail.clone(),
            })
            .collect(),
    })
}

/// What the capabilities document says of the quantum step.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "track": "research",
        "request": "vibronic.quantum = true, with optional vibronic.sampling = {samples, bin_width, seed}",
        "defaults": {"samples": DEFAULT_SAMPLES, "bin_width_cm1": DEFAULT_BIN_WIDTH, "seed": 0},
        "max_samples": MAX_SAMPLES,
        "library": "qemicore_opt::anharmonic::quantum::vibronic: BosonSampling against ExactFranckCondon through their Registry under a quantum verdict; photonic figures from qemicore_resource::bosonic::photonic",
        "max_modes": qemicore_qir::vibronic::MAX_MODES,
        "max_photons": qemicore_qir::vibronic::MAX_PHOTONS,
        "fallback": "above the sampler's modes or photons the exact profile runs, recorded in the choice",
        "result": "graph result vibronic.quantum: the choice record, the library's own verdict, the sampled and the exact histogram on the same bins, their largest difference, the overflow, the photonic figures and the sampler's terms (Hoeffding sampling bound, cutoff, ideal device)"
    })
}
