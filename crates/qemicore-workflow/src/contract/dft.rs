//! Native fixed-grid DFT benchmark models and explicitly heuristic timings.
use std::{collections::BTreeMap, sync::LazyLock};

use qemicore_uq::Calibration;
use serde::Deserialize;

const DOCUMENT: &str = include_str!("../../../../data/benchmarks/dft-ladder-reactions.json");
pub(super) static CALIBRATION: LazyLock<Calibration> = LazyLock::new(|| {
    Calibration::from_json(DOCUMENT).expect("vendored native DFT calibration parses")
});

// Deserialize directly, skipping embedded job records rather than buffering a
// flattened serde Value tree in every planning process.
#[derive(Deserialize)]
struct Costs {
    costs: BTreeMap<String, CostFit>,
}

#[derive(Deserialize)]
struct CostFit {
    seconds_per_atom_n2: f64,
    scf_seconds_per_n4: f64,
    sample_count: usize,
    median_ratio: f64,
    minimum_ratio: f64,
    maximum_ratio: f64,
}

static COSTS: LazyLock<Option<Costs>> = LazyLock::new(|| serde_json::from_str(DOCUMENT).ok());

pub(crate) fn named(functional: &str) -> Option<&'static str> {
    match functional.to_ascii_uppercase().as_str() {
        "SVWN" | "LDA" | "LSDA" => Some("SVWN"),
        "PBE" => Some("PBE"),
        "BLYP" => Some("BLYP"),
        "PBE0" => Some("PBE0"),
        "B3LYP" => Some("B3LYP"),
        _ => None,
    }
}

/// Observed training-set upper envelope, never a bound on future wall time.
pub(crate) fn seconds(functional: &str, basis: &str, atoms: usize, n: usize) -> Option<f64> {
    if basis != "6-31G*" || atoms == 0 || n == 0 {
        return None;
    }
    let fit = COSTS
        .as_ref()?
        .costs
        .get(&Calibration::key(named(functional)?, basis))?;
    if fit.sample_count != 32
        || !fit.maximum_ratio.is_finite()
        || !(0.0 < fit.minimum_ratio
            && fit.minimum_ratio <= fit.median_ratio
            && fit.median_ratio <= fit.maximum_ratio)
        || fit.seconds_per_atom_n2.to_bits() != fit.maximum_ratio.to_bits()
        || fit.scf_seconds_per_n4.to_bits() != super::SECONDS_PER_N4_DENSE.to_bits()
    {
        return None;
    }
    let atoms = f64::from(u32::try_from(atoms).ok()?);
    let n = f64::from(u32::try_from(n).ok()?);
    let seconds = fit.scf_seconds_per_n4 * n.powi(4) + fit.seconds_per_atom_n2 * atoms * n.powi(2);
    seconds.is_finite().then_some(seconds)
}
