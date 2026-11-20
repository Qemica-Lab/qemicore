//! What a finished run says about its own reliability.

use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN;

use super::samples::{MIN_BLOCKS, blocking};
use super::{Frame, Record, Settings, Thermostat};

/// Standard errors a thermostatted mean temperature may sit from its target
/// before a warning is raised.
const TEMPERATURE_SIGMAS: f64 = 4.0;

/// Integration and sampling diagnostics of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    /// Least-squares slope of the conserved quantity against time, hartree
    /// per picosecond.
    pub drift_per_ps: f64,
    /// Largest `|H̃(t) − H̃(0)|`, hartree.
    pub max_deviation: f64,
    /// Root-mean-square deviation of the conserved quantity from its mean,
    /// hartree.
    pub rms_fluctuation: f64,
    /// Mean instantaneous temperature over steps `1..`, K.
    pub mean_temperature_k: f64,
    /// Blocking standard error of that mean, K; absent for short runs.
    pub temperature_standard_error_k: Option<f64>,
    /// Observed standard deviation of the instantaneous temperature, K.
    pub temperature_std_k: f64,
    /// Canonical standard deviation `T √(2/N_f)`, K; absent for NVE.
    pub canonical_temperature_std_k: Option<f64>,
    /// Accumulated bound on the work of force errors, hartree.
    pub force_work_bound: f64,
    /// Largest gradient error estimate the source reported, hartree per bohr.
    pub max_gradient_error: f64,
    /// Blocking standard error of the mean potential energy over frames,
    /// hartree; absent for short runs.
    pub potential_standard_error: Option<f64>,
    /// The above as error terms on the mean potential energy.
    pub terms: Vec<ErrorTerm>,
}

pub(super) fn summarize(
    records: &[Record],
    frames: &[Frame],
    settings: &Settings,
    dof: usize,
    force_work_bound: f64,
    max_gradient_error: f64,
    warnings: &mut Vec<String>,
) -> Diagnostics {
    let n = records.len() as f64;
    let dt_ps = settings.dt_fs * 1e-3;
    let initial = records[0].conserved;

    // Least squares on (t, H̃) with t centred, summed serially in step order.
    let t_mean = 0.5 * (n - 1.0) * dt_ps;
    let h_mean = records.iter().map(|r| r.conserved).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut squares, mut max_deviation) = (0.0, 0.0, 0.0, 0.0_f64);
    for (step, record) in records.iter().enumerate() {
        let dt = step as f64 * dt_ps - t_mean;
        let dh = record.conserved - h_mean;
        sxy += dt * dh;
        sxx += dt * dt;
        squares += dh * dh;
        max_deviation = max_deviation.max((record.conserved - initial).abs());
    }
    let drift_per_ps = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let rms_fluctuation = (squares / n).sqrt();

    let temperatures: Vec<f64> = records[1..].iter().map(|r| r.temperature_k).collect();
    let mean_temperature_k = temperatures.iter().sum::<f64>() / temperatures.len() as f64;
    let temperature_std_k = (temperatures
        .iter()
        .map(|t| (t - mean_temperature_k).powi(2))
        .sum::<f64>()
        / temperatures.len() as f64)
        .sqrt();
    let temperature_standard_error_k = blocking(&temperatures).ok().map(|b| b.standard_error);
    let thermostatted = settings.thermostat != Thermostat::Nve;
    let canonical_temperature_std_k =
        thermostatted.then(|| settings.temperature_k * (2.0 / dof as f64).sqrt());
    if thermostatted
        && let Some(error) = temperature_standard_error_k
        && (mean_temperature_k - settings.temperature_k).abs() > TEMPERATURE_SIGMAS * error
    {
        warnings.push(format!(
            "mean temperature {mean_temperature_k:.2} K is more than {TEMPERATURE_SIGMAS} \
             standard errors ({error:.2} K) from the target {} K; the run is not equilibrated \
             or the time step biases the kinetic energy",
            settings.temperature_k
        ));
    }

    let potentials: Vec<f64> = frames.iter().map(|f| f.potential).collect();
    let potential_standard_error = (potentials.len() >= MIN_BLOCKS)
        .then(|| blocking(&potentials).ok().map(|b| b.standard_error))
        .flatten();

    let mut terms = Vec::new();
    let mut term = |magnitude: f64, source: String| {
        let mut term =
            ErrorTerm::symmetric(TermKind::Numeric, magnitude, ConfidenceBasis::Heuristic);
        term.source = Some(source);
        terms.push(term);
    };
    term(
        max_deviation,
        "md integration: largest excursion of the conserved quantity".into(),
    );
    term(
        force_work_bound,
        "md forces: accumulated bound on the work of the source's gradient error".into(),
    );
    if let Some(error) = potential_standard_error {
        term(
            error,
            "md sampling: blocking standard error of the mean potential energy".into(),
        );
    }
    if let Some(error) = temperature_standard_error_k {
        term(
            BOLTZMANN_HARTREE_PER_KELVIN * error,
            "md temperature: blocking standard error of the mean temperature, as k_B dT".into(),
        );
    }

    Diagnostics {
        drift_per_ps,
        max_deviation,
        rms_fluctuation,
        mean_temperature_k,
        temperature_standard_error_k,
        temperature_std_k,
        canonical_temperature_std_k,
        force_work_bound,
        max_gradient_error,
        potential_standard_error,
        terms,
    }
}
