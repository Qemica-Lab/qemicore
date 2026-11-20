//! The materials terms of a plane-wave budget, on request:
//! `cell.budget`.
//!
//! # The terms
//!
//! - **Pseudopotential** — `qemicore_resource::materials::pseudopotential`:
//!   an order statistic of the Δ values this engine measured against the ACWF
//!   all-electron equations of state, times the atoms of the cell. An element
//!   outside the calibration is not given the spread of others: the term is
//!   then named in `unc.omitted`, with the elements, and is never zero.
//! - **Extrapolated convergence** — `qemicore_resource::materials::convergence`,
//!   on the ladder of a job with `task.target`, for each axis that ran three
//!   or more rungs: the cutoff axis is the first rung and the cutoff rungs at
//!   the first mesh, its parameter the cutoff in Hartree; the k-mesh axis is
//!   the last cutoff rung and the mesh rungs at that cutoff, its parameter the
//!   divisions along the first direction the mesh step grows (every grown
//!   direction grows by the same step). The energy is the free energy the
//!   ladder compares. A sequence the form does not fit is named in
//!   `unc.omitted` with the module's reason, never given a zero term.
//!
//! The extrapolated terms sit beside the ladder's measured differences of
//! the same kind, which stay: the difference is the last step of the axis,
//! the extrapolated term the last rung's estimated distance from the limit.
//! They describe overlapping quantities, so a linear total of both
//! over-counts the axis — conservative, never narrower than either.
//!
//! # Why opt-in
//!
//! Every pinned plane-wave budget names the pseudopotential as omitted and
//! reports no total. Adding the term by default would change the budget of
//! every plane-wave result already recorded, so the block is asked for, and
//! absent it nothing here runs.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{
            CellBudgetSpec, CellExtrapolateSpec, PlaneWaveBudget, PlaneWaveExtrapolation,
            PlaneWaveLadder, PlaneWaveLadderAxis, PlaneWavePseudopotentialTerm,
        },
        error_term::ErrorTerm,
    },
};
use qemicore_pbc::Crystal;
use qemicore_pw::species::Pseudopotentials;
use qemicore_resource::materials::{
    convergence::{self, Axis, Form, Run},
    pseudopotential::{self, DEFAULT_QUANTILE, Request},
};

use super::invalid;

/// Spellings of the named forms, as `cell.budget.extrapolate` takes them.
pub(crate) const FORMS: [&str; 2] = ["geometric", "power_law"];

/// Fewest rungs on an axis before it is extrapolated.
pub(crate) const MIN_RUNGS: usize = 3;

/// What `unc.omitted` says when the job asked for no extrapolation.
pub(crate) const NO_FORM_OMISSION: &str = "the distance of the last ladder rung from convergence was not estimated: cell.budget.extrapolate names no form";

/// The form a block names.
///
/// # Errors
/// `INVALID_INPUT` under `cell.budget.extrapolate` for an unknown spelling or
/// an exponent that is not finite and positive.
pub(crate) fn form(block: &CellBudgetSpec) -> Result<Option<Form>> {
    match &block.extrapolate {
        None => Ok(None),
        Some(CellExtrapolateSpec::Named(name)) => match name.as_str() {
            "geometric" => Ok(Some(Form::Geometric)),
            "power_law" => Ok(Some(Form::PowerLaw)),
            other => Err(invalid(
                "cell.budget.extrapolate",
                &format!(
                    "{other:?} is not a form; give \"geometric\", \"power_law\" or {{\"fixed_power\": p}}"
                ),
            )),
        },
        Some(CellExtrapolateSpec::FixedPower(fixed)) => {
            let p = fixed.fixed_power;
            if p.is_finite() && p > 0.0 && p <= convergence::MAX_EXPONENT {
                Ok(Some(Form::FixedPower(p)))
            } else {
                Err(invalid(
                    "cell.budget.extrapolate.fixed_power",
                    &format!(
                        "the exponent is {p}; a finite exponent above 0 and at most {} is required",
                        convergence::MAX_EXPONENT
                    ),
                ))
            }
        }
    }
}

/// The quantile a block names, checked.
///
/// # Errors
/// `INVALID_INPUT` under `cell.budget.pseudopotential_quantile` outside
/// `(0, 1)`.
pub(crate) fn quantile(block: &CellBudgetSpec) -> Result<f64> {
    let q = block.pseudopotential_quantile.unwrap_or(DEFAULT_QUANTILE);
    if q > 0.0 && q < 1.0 {
        Ok(q)
    } else {
        Err(invalid(
            "cell.budget.pseudopotential_quantile",
            &format!("the level is {q}; a level strictly between 0 and 1 is required"),
        ))
    }
}

/// The document-level refusals of a budget block: its spellings, and an
/// extrapolation without the ladder it would extrapolate.
///
/// # Errors
/// As [`form`] and [`quantile`]; `INVALID_INPUT` under
/// `cell.budget.extrapolate` without `task.target`.
pub(crate) fn validate(block: &CellBudgetSpec, target: Option<f64>) -> Result<()> {
    quantile(block)?;
    if form(block)?.is_some() && target.is_none() {
        return Err(invalid(
            "cell.budget.extrapolate",
            "an extrapolation is made along the measured (cutoff, k-mesh) ladder of task.target (meV/atom); without one it would be accepted and discarded",
        ));
    }
    Ok(())
}

fn elements(crystal: &Crystal) -> Result<Vec<&'static str>> {
    let mut out: Vec<&'static str> = Vec::new();
    for site in crystal.sites() {
        let symbol = qemicore_mol::element::symbol(site.z)?;
        if !out.contains(&symbol) {
            out.push(symbol);
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// The refusals that need the structure: a level whose rank the calibration
/// does not reach. An element outside the calibration is not refused; it is
/// named as an omission when the job runs.
///
/// # Errors
/// `INVALID_INPUT` under `cell.budget.pseudopotential_quantile`.
pub(crate) fn admit(ctx: &Ctx, crystal: &Crystal, block: &CellBudgetSpec) -> Result<()> {
    let q = quantile(block)?;
    let symbols = elements(crystal)?;
    let request = Request {
        elements: &symbols,
        atoms: crystal.sites().len(),
        quantile: q,
    };
    match pseudopotential::run(ctx, &request) {
        Ok(_) | Err(qemicore_common::QError::Unsupported { .. }) => Ok(()),
        Err(qemicore_common::QError::InvalidInput { message, .. }) => {
            Err(invalid("cell.budget.pseudopotential_quantile", &message))
        }
        Err(other) => Err(other),
    }
}

/// The calibrated pseudopotential term, which measures the standard set: a
/// table choosing another set is refused as uncalibrated, by name.
fn calibrated(
    ctx: &Ctx,
    table: Pseudopotentials,
    request: &Request<'_>,
) -> Result<pseudopotential::Estimate> {
    if table.is_standard() {
        return pseudopotential::run(ctx, request);
    }
    let chosen: Vec<String> = table
        .chosen()
        .iter()
        .map(|&(z, c)| {
            format!(
                "{} ({})",
                qemicore_mol::element::symbol(z).unwrap_or("?"),
                c.id()
            )
        })
        .collect();
    Err(qemicore_common::QError::Unsupported {
        what: format!("the job chooses {}", chosen.join(", ")),
        hint: Some(
            "the calibration measures the standard PseudoDojo v0.4 set against all-electron references; the semicore and refitted-model-core potentials are not in it".into(),
        ),
    })
}

fn axis_name(axis: Axis) -> &'static str {
    match axis {
        Axis::Cutoff => "cutoff",
        Axis::KMesh => "kmesh",
        Axis::Supercell => "supercell",
    }
}

fn form_name(form: Form) -> &'static str {
    match form {
        Form::Geometric => "geometric",
        Form::PowerLaw => "power_law",
        Form::FixedPower(_) => "fixed_power",
    }
}

/// The runs of one axis of a ladder: the rung it starts from and its own.
fn runs(record: &PlaneWaveLadder, axis: Axis) -> Vec<Run> {
    let rungs = &record.rungs;
    let own = match axis {
        Axis::Cutoff => PlaneWaveLadderAxis::Cutoff,
        _ => PlaneWaveLadderAxis::Kmesh,
    };
    let Some(first) = rungs.iter().position(|r| r.axis == own) else {
        return Vec::new();
    };
    // The rung before the axis's first is the one it starts from.
    let sequence = &rungs[first - 1..];
    let sequence: Vec<_> = std::iter::once(&sequence[0])
        .chain(sequence[1..].iter().take_while(|r| r.axis == own))
        .collect();
    let grown = match axis {
        Axis::Cutoff => None,
        _ => sequence
            .get(1)
            .and_then(|second| (0..3).find(|&a| second.divisions[a] != sequence[0].divisions[a])),
    };
    sequence
        .iter()
        .map(|r| Run {
            parameter: match grown {
                None => r.cutoff_ha,
                Some(a) => f64::from(r.divisions[a]),
            },
            energy: r.free_ha,
        })
        .collect()
}

/// The terms a block asks for, appended to `terms`; what could not be
/// estimated replaces the generic pseudopotential omission or is added to
/// `omitted`. `ladder` is the record of a ladder that reached its target,
/// or `None`. The pseudopotential term is calibrated on the standard set
/// only: with a semicore or refitted potential chosen
/// (`cell.plane_wave.pseudopotentials`) it is named as omitted instead.
///
/// # Errors
/// Cancellation, and an embedded calibration table that fails its hash.
pub(crate) fn attach(
    ctx: &Ctx,
    crystal: &Crystal,
    table: Pseudopotentials,
    block: &CellBudgetSpec,
    ladder: Option<&PlaneWaveLadder>,
    terms: &mut Vec<ErrorTerm>,
    omitted: &mut Vec<String>,
) -> Result<PlaneWaveBudget> {
    let q = quantile(block)?;
    let symbols = elements(crystal)?;
    let atoms = crystal.sites().len();
    let request = Request {
        elements: &symbols,
        atoms,
        quantile: q,
    };
    let generic = omitted
        .iter()
        .position(|o| o == super::PSEUDOPOTENTIAL_OMISSION);
    let pseudopotential = match calibrated(ctx, table, &request) {
        Ok(estimate) => {
            if let Some(index) = generic {
                omitted.remove(index);
            }
            let record = PlaneWavePseudopotentialTerm {
                quantile: q,
                per_atom_mev: estimate.per_atom,
                rank: estimate.rank,
                sample: estimate.sample,
                atoms,
                elements: symbols.iter().map(|s| (*s).to_string()).collect(),
                term_ha: estimate.term.plus,
            };
            terms.push(estimate.term);
            Some(record)
        }
        Err(qemicore_common::QError::Unsupported { what, hint }) => {
            let named = format!(
                "pseudopotential error: no calibrated term — {what}{}",
                hint.map_or_else(String::new, |h| format!("; {h}"))
            );
            match generic {
                Some(index) => omitted[index] = named,
                None => omitted.push(named),
            }
            None
        }
        Err(other) => return Err(other),
    };
    let mut extrapolations = Vec::new();
    if let Some(record) = ladder {
        match form(block)? {
            None => omitted.push(NO_FORM_OMISSION.into()),
            Some(form) => {
                for axis in [Axis::Cutoff, Axis::KMesh] {
                    ctx.check_cancelled()?;
                    let sequence = runs(record, axis);
                    if sequence.len() < MIN_RUNGS {
                        omitted.push(format!(
                            "{} extrapolation: the ladder ran {} rung(s) on this axis and an extrapolation needs at least {MIN_RUNGS}; only the measured difference is reported",
                            axis_name(axis),
                            sequence.len()
                        ));
                        continue;
                    }
                    match convergence::run(ctx, axis, form, &sequence) {
                        Ok(fit) => {
                            extrapolations.push(PlaneWaveExtrapolation {
                                axis: axis_name(axis).into(),
                                form: form_name(form).into(),
                                parameters: sequence.iter().map(|r| r.parameter).collect(),
                                energies_ha: sequence.iter().map(|r| r.energy).collect(),
                                limit_ha: fit.limit,
                                tail_ha: fit.tail,
                                exponent: fit.exponent,
                                ratio: fit.ratio,
                                previous_limit_ha: fit.previous_limit,
                            });
                            terms.push(fit.term);
                        }
                        Err(error @ qemicore_common::QError::Cancelled { .. }) => {
                            return Err(error);
                        }
                        Err(error) => omitted.push(format!(
                            "{} extrapolation ({}): {error}",
                            axis_name(axis),
                            form_name(form)
                        )),
                    }
                }
            }
        }
    }
    Ok(PlaneWaveBudget {
        pseudopotential,
        extrapolations,
        downfolding: None,
    })
}
