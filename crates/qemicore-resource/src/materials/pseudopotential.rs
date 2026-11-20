//! The pseudopotential term of the error budget
//! (`ε_pseudopotential`), calibrated on the ACWF all-electron equations of
//! state.
//!
//! # What was measured
//!
//! `examples/acwf_calibration.rs` ran this repository's plane-wave engine
//! with the bundled PseudoDojo 0.4 potentials (`data/pseudo`) on nine
//! elemental crystals of the ACWF unaries set — silicon in its diamond, fcc,
//! bcc and simple-cubic forms, aluminium fcc, bcc and simple cubic, and simple
//! cubic phosphorus and sulphur — at the seven volumes of the ACWF Quantum
//! ESPRESSO PseudoDojo-0.4 run, fitted each equation of state, and compared it
//! with the all-electron average of the ACWF study (WIEN2k and FLEUR) by Δ, ε
//! and ν ([`super::eos`]). The table it wrote,
//! `data/acwf/calibration/pw-pd04-unaries.json`, is embedded here and checked
//! against its BLAKE3 hash in `data/acwf/manifest.json` before it is read.
//!
//! The same table records, per system, Δ between this engine and Quantum
//! ESPRESSO with the same potentials — this engine's own numerical error at
//! its production settings — and the published Quantum ESPRESSO all-electron
//! Δ, and for two systems a rerun at a tighter cutoff and denser mesh. Those
//! say how much of the measured spread is the potential and how much is the
//! numerics; both are in the term, because both are in a job run at such
//! settings.
//!
//! # The rule
//!
//! With the `n` measured Δ values (meV/atom) sorted, the term per atom is the
//! `k`-th smallest, `k = ⌈(n + 1) q⌉` for the requested level `q`
//! ([`DEFAULT_QUANTILE`]); a level that needs `k > n` is refused rather than
//! extrapolated. The term of a cell is that times its atom count, symmetric,
//! in Hartree. The order statistic is the one that would cover a new
//! exchangeable draw with probability at least `q`; nothing makes a job's
//! crystal exchangeable with nine elemental crystals of four light elements,
//! so the basis is [`ConfidenceBasis::Heuristic`] and no coverage is claimed.
//!
//! # What the number means
//!
//! Δ is the root-mean-square difference of two equations of state over
//! `±6 %` of their equilibrium volume with their minima aligned. It measures
//! the error of energy *differences* between nearby volumes and structures,
//! not of an absolute energy — a pseudopotential total energy is not an
//! all-electron total energy and is not meant to be. The term is offered on
//! that reading and its source says so.
//!
//! Elements outside the calibration set are refused: the set says nothing
//! about them.

use std::collections::BTreeSet;

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind},
};
use serde_json::Value;

use super::eos::EV_PER_HARTREE;

/// The measured calibration table.
pub const TABLE: &str = include_str!("../../../../data/acwf/calibration/pw-pd04-unaries.json");

/// The manifest that records the table's identity.
pub const MANIFEST: &str = include_str!("../../../../data/acwf/manifest.json");

/// Path of the table inside `data/acwf`, as the manifest names it.
pub const TABLE_PATH: &str = "calibration/pw-pd04-unaries.json";

/// Quantile level of the term unless the caller states one.
pub const DEFAULT_QUANTILE: f64 = 0.9;

/// Most atoms a term is scaled to.
pub const MAX_ATOMS: usize = 1_000_000;

/// One calibration system.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// ACWF label, e.g. `Si-X/Diamond`.
    pub system: String,
    /// Element symbol.
    pub element: String,
    /// Δ of this engine against the all-electron average, meV/atom.
    pub delta: f64,
    /// ε of this engine against the all-electron average.
    pub epsilon: f64,
    /// ν of this engine against the all-electron average.
    pub nu: f64,
    /// Δ of this engine against Quantum ESPRESSO with the same potentials,
    /// meV/atom: this engine's own numerical error at its settings.
    pub engine_delta: f64,
    /// Δ of Quantum ESPRESSO with the same potentials against the
    /// all-electron average, meV/atom: the published pseudopotential error.
    pub published_delta: f64,
}

/// A convergence check of the calibration: one system rerun tighter.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// ACWF label.
    pub system: String,
    /// Δ between the production and the tighter equation of state, meV/atom.
    pub delta: f64,
}

/// The calibration table, verified and read.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// BLAKE3 of the embedded table, as the manifest records it.
    pub hash: String,
    /// The systems, in table order.
    pub entries: Vec<Entry>,
    /// The convergence checks.
    pub checks: Vec<Check>,
}

impl Calibration {
    /// The elements the calibration covers.
    #[must_use]
    pub fn elements(&self) -> BTreeSet<&str> {
        self.entries.iter().map(|e| e.element.as_str()).collect()
    }
}

/// Verify the embedded table against the manifest and read it.
///
/// # Errors
/// [`QError::Internal`] when the table's hash differs from the manifest's or
/// either document is malformed: the binary carries data it cannot vouch for.
pub fn calibration() -> Result<Calibration> {
    let manifest: Value = serde_json::from_str(MANIFEST).map_err(|e| internal(&e.to_string()))?;
    let recorded = manifest["files"]
        .as_array()
        .and_then(|files| {
            files
                .iter()
                .find(|f| f["file"].as_str() == Some(TABLE_PATH))
        })
        .and_then(|f| f["blake3"].as_str())
        .ok_or_else(|| internal("the manifest records no hash for the calibration table"))?;
    let hash = blake3::hash(TABLE.as_bytes()).to_hex().to_string();
    if hash != recorded {
        return Err(internal(&format!(
            "the embedded calibration table hashes to {hash}, the manifest records {recorded}"
        )));
    }
    let table: Value = serde_json::from_str(TABLE).map_err(|e| internal(&e.to_string()))?;
    let number = |v: &Value, what: &str| {
        v.as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| internal(&format!("{what} is not a finite number")))
    };
    let mut entries = Vec::new();
    for system in table["systems"]
        .as_array()
        .ok_or_else(|| internal("the table has no systems"))?
    {
        let name = system["system"]
            .as_str()
            .ok_or_else(|| internal("a system has no label"))?;
        let element = name
            .split('-')
            .next()
            .filter(|e| !e.is_empty())
            .ok_or_else(|| internal("a system label has no element"))?;
        let comparison = &system["comparison"];
        let ae = &comparison["vs_all_electron"];
        entries.push(Entry {
            system: name.to_string(),
            element: element.to_string(),
            delta: number(&ae["delta_mev_per_atom"], "Δ")?,
            epsilon: number(&ae["epsilon"], "ε")?,
            nu: number(&ae["nu"], "ν")?,
            engine_delta: number(
                &comparison["vs_quantum_espresso_pseudodojo_0_4"]["delta_mev_per_atom"],
                "the engine Δ",
            )?,
            published_delta: number(
                &comparison["quantum_espresso_pseudodojo_0_4_vs_all_electron"]
                    ["delta_mev_per_atom"],
                "the published Δ",
            )?,
        });
    }
    if entries.is_empty() {
        return Err(internal("the table has no systems"));
    }
    let mut checks = Vec::new();
    for check in table["convergence_checks"].as_array().into_iter().flatten() {
        checks.push(Check {
            system: check["system"]
                .as_str()
                .ok_or_else(|| internal("a check has no label"))?
                .to_string(),
            delta: number(
                &check["production_vs_tight"]["delta_mev_per_atom"],
                "a check's Δ",
            )?,
        });
    }
    Ok(Calibration {
        hash,
        entries,
        checks,
    })
}

/// What the term is asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<'a> {
    /// Element symbols present in the cell.
    pub elements: &'a [&'a str],
    /// Atoms in the cell the energy is of.
    pub atoms: usize,
    /// Quantile level `q`, strictly between 0 and 1.
    pub quantile: f64,
}

/// The pseudopotential term of one cell.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// The order statistic, meV per atom.
    pub per_atom: f64,
    /// Its rank `k` among the sorted Δ values, from one.
    pub rank: usize,
    /// Number of calibration systems `n`.
    pub sample: usize,
    /// The term, Hartree, for the cell.
    pub term: ErrorTerm,
}

/// The calibrated pseudopotential term of a cell.
///
/// # Errors
/// [`QError::Cancelled`] when the context is cancelled;
/// [`QError::InvalidInput`] for no elements, an atom count of zero or above
/// [`MAX_ATOMS`], a level outside `(0, 1)` or one whose rank exceeds the
/// number of calibration systems; [`QError::Unsupported`] for an element the
/// calibration does not cover; [`QError::Internal`] when the embedded table
/// fails its hash.
pub fn run(ctx: &Ctx, request: &Request<'_>) -> Result<Estimate> {
    ctx.check_cancelled()?;
    if request.elements.is_empty() {
        return Err(invalid("no elements were given".into()));
    }
    if request.atoms == 0 || request.atoms > MAX_ATOMS {
        return Err(invalid(format!(
            "{} atoms; between 1 and {MAX_ATOMS} are accepted",
            request.atoms
        )));
    }
    let q = request.quantile;
    if !(q > 0.0 && q < 1.0) {
        return Err(invalid(format!(
            "the quantile level is {q}; a level strictly between 0 and 1 is required"
        )));
    }
    let calibration = calibration()?;
    let covered = calibration.elements();
    let missing: Vec<&str> = request
        .elements
        .iter()
        .copied()
        .filter(|e| !covered.contains(e))
        .collect();
    if !missing.is_empty() {
        return Err(QError::Unsupported {
            what: format!(
                "a calibrated pseudopotential term for {}",
                missing.join(", ")
            ),
            hint: Some(format!(
                "the calibration covers {} only; elements outside it are refused rather than assigned the spread of others",
                covered.into_iter().collect::<Vec<_>>().join(", ")
            )),
        });
    }
    let mut deltas: Vec<f64> = calibration.entries.iter().map(|e| e.delta).collect();
    deltas.sort_by(f64::total_cmp);
    let n = deltas.len();
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n is a handful of systems and the product is a positive rank"
    )]
    let rank = ((n as f64 + 1.0) * q).ceil() as usize;
    if rank > n {
        return Err(invalid(format!(
            "the level {q} needs the {rank}-th smallest of {n} values; the calibration has too few systems for it"
        )));
    }
    let per_atom = deltas[rank - 1];
    #[allow(clippy::cast_precision_loss, reason = "at most MAX_ATOMS")]
    let hartree = per_atom * request.atoms as f64 / (1000.0 * EV_PER_HARTREE);
    let mut term = ErrorTerm::symmetric(
        TermKind::Pseudopotential,
        hartree,
        ConfidenceBasis::Heuristic,
    );
    let systems: Vec<&str> = calibration
        .entries
        .iter()
        .map(|e| e.system.as_str())
        .collect();
    let largest_engine = calibration
        .entries
        .iter()
        .map(|e| e.engine_delta)
        .fold(0.0_f64, f64::max);
    let checks: Vec<String> = calibration
        .checks
        .iter()
        .map(|c| format!("{} {:.3}", c.system, c.delta))
        .collect();
    term.source = Some(format!(
        "pseudopotential: the {rank}-th smallest of {n} Δ values of this engine with PseudoDojo 0.4 against the ACWF all-electron equations of state ({}), for level {q}: {per_atom:.4} meV/atom × {} atoms; Δ is the RMS energy difference over ±6 % of the equilibrium volume with the minima aligned, so the term is for energy differences between nearby volumes and structures, not an absolute energy; the measured Δ includes this engine's own numerical error at its calibration settings (up to {largest_engine:.3} meV/atom against Quantum ESPRESSO with the same potentials; production against tighter settings, meV/atom: {}); transfer to other structures, compounds and numerical settings is not validated, so this is a heuristic with no coverage claimed (table blake3 {})",
        systems.join(", "),
        request.atoms,
        checks.join(", "),
        calibration.hash
    ));
    Ok(Estimate {
        per_atom,
        rank,
        sample: n,
        term,
    })
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "materials.pseudopotential".into(),
        message,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "materials/pseudopotential calibration table".into(),
        message: message.to_string(),
    }
}
