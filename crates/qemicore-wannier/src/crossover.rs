//! The classical crossover baseline on one Hubbard model: every classical
//! solver this crate has, run on the same half-filled bipartite cluster and
//! reported side by side with the error each one states and the cost it
//! counted. It is the reference a quantum resource estimate for the same
//! model is to be read against; it makes no quantum claim.
//!
//! # The rows
//!
//! - **Exact diagonalisation** ([`crate::ed`]), when the sector fits its
//!   ceiling: the energy with its Lanczos residual (a bound on the distance
//!   to an eigenvalue) and the exact double occupancy.
//! - **AFQMC** ([`crate::afqmc`]): the energy with its reblocked statistical
//!   error (one standard error; the Trotter error is not included), and the
//!   mixed-estimator double occupancy, which is biased by the trial.
//! - **DMFT** ([`crate::dmft`]): single-site DMFT on the density of states of
//!   the same cluster (the eigenvalues of its hopping matrix, equal weights),
//!   at `μ = U/2`. Its energy per site is that of an infinite lattice with
//!   that density of states and a local self-energy, with a discretised bath:
//!   an approximation without an error bar, whose difference from the exact
//!   row is the point of the comparison. Its row carries no error, and says
//!   whether the loop converged.
//!
//! Every energy is per site, in the unit of `t`.
//!
//! # What is not here
//!
//! **DMRG.** The native DMRG is `qemicore_stateprep::dmrg`, in the quantum
//! stack, which this crate may not depend on (the layering test ranks
//! `qemicore-wannier` 13 and `qemicore-stateprep` 19, and every edge must
//! point down). The row is listed in [`Crossover::omitted`] with that reason;
//! a caller above both crates can run it on the same cluster and append it.

use qemicore_common::{Result, ctx::Ctx};
use serde::{Deserialize, Serialize};

use crate::{
    afqmc, dmft, ed,
    hubbard::{Cluster, Filling},
    linear::{invalid, unsupported},
};

/// A method of the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    /// Exact diagonalisation in the sector.
    ExactDiagonalisation,
    /// Constrained-path AFQMC.
    Afqmc,
    /// Single-site DMFT with an exact-diagonalisation impurity solver.
    Dmft,
    /// Density-matrix renormalisation group.
    Dmrg,
}

/// What an error column means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorKind {
    /// A Lanczos residual norm: the distance to an eigenvalue is at most this.
    Residual,
    /// One reblocked standard error, statistical only.
    Statistical,
    /// No error bar: the number is that of an approximation whose error is
    /// not estimated.
    None,
}

/// What a double occupancy is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoubleKind {
    /// The exact ground-state value, averaged over sites.
    Exact,
    /// A mixed estimate `⟨Ψ_T|D|Ψ⟩/⟨Ψ_T|Ψ⟩`, biased by the trial.
    Mixed,
    /// The impurity's value in the local approximation.
    Local,
}

/// One named cost counter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counter {
    /// What is counted.
    pub name: String,
    /// The count.
    pub value: u64,
}

/// One method's line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    /// The method.
    pub method: Method,
    /// Energy per site.
    pub energy_per_site: f64,
    /// Its error per site, when the method states one.
    pub energy_error: Option<f64>,
    /// What that error is.
    pub energy_error_kind: ErrorKind,
    /// Double occupancy `⟨n↑n↓⟩` per site.
    pub double_occupancy: f64,
    /// Its statistical error, when there is one.
    pub double_occupancy_error: Option<f64>,
    /// What that double occupancy is.
    pub double_occupancy_kind: DoubleKind,
    /// The method's own cost counters.
    pub cost: Vec<Counter>,
    /// Qualifications a reader needs.
    pub notes: Vec<String>,
}

/// A method left out, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Omitted {
    /// The method.
    pub method: Method,
    /// Why.
    pub reason: String,
}

/// The comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Crossover {
    /// The cluster.
    pub cluster: Cluster,
    /// The sector, half filling.
    pub filling: Filling,
    /// The rows, in the order ED, AFQMC, DMFT.
    pub rows: Vec<Row>,
    /// Methods not run.
    pub omitted: Vec<Omitted>,
}

/// Controls of the comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// AFQMC controls.
    pub afqmc: afqmc::Settings,
    /// DMFT controls; `u` and `mu` are replaced by the cluster's `U` and
    /// `U/2`.
    pub dmft: dmft::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            afqmc: afqmc::Settings::default(),
            dmft: dmft::Settings::new(0.0, 0.0),
        }
    }
}

fn counter(name: &str, value: u64) -> Counter {
    Counter {
        name: name.into(),
        value,
    }
}

/// Run the comparison on a half-filled bipartite cluster.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed cluster or an
/// odd number of sites; [`qemicore_common::QError::Unsupported`] for a
/// cluster that is not bipartite (half filling is then not at `μ = U/2` and
/// the AFQMC sign argument does not hold); whatever a solver returns —
/// a solver failure fails the comparison rather than dropping its row.
#[allow(clippy::too_many_lines)] // Refusals, then one row per method with its notes and counters.
pub fn run(ctx: &Ctx, cluster: &Cluster, settings: &Settings) -> Result<Crossover> {
    cluster.validate()?;
    let filling = Filling::half(cluster.sites)?;
    if cluster.sublattice().is_none() {
        return Err(unsupported(
            "a crossover on a cluster that is not bipartite",
            "half filling is fixed at μ = U/2 and the sign-free AFQMC argument needs a bipartite cluster",
        ));
    }
    if cluster.u < 0.0 {
        return Err(invalid("crossover.u", "U must be nonnegative"));
    }
    let sites = cluster.sites as f64;
    let mut rows = Vec::new();
    let mut omitted = Vec::new();

    let dimension = ed::dimension(cluster.sites, filling);
    if dimension <= ed::MAX_DIMENSION as u128 {
        let exact = ed::run(&ctx.child("ed"), cluster, filling)?;
        let mut notes = Vec::new();
        if exact.degeneracy > 1 {
            notes.push(format!(
                "degenerate ground state ({} states); observables averaged over it",
                exact.degeneracy
            ));
        }
        rows.push(Row {
            method: Method::ExactDiagonalisation,
            energy_per_site: exact.energy / sites,
            energy_error: Some(exact.residual / sites),
            energy_error_kind: ErrorKind::Residual,
            double_occupancy: exact.double_occupancy,
            double_occupancy_error: None,
            double_occupancy_kind: DoubleKind::Exact,
            cost: vec![
                counter("dimension", exact.cost.dimension),
                counter("nonzeros", exact.cost.nonzeros),
                counter("matvecs", exact.cost.matvecs),
                counter("lanczos_runs", exact.cost.runs),
            ],
            notes,
        });
    } else {
        omitted.push(Omitted {
            method: Method::ExactDiagonalisation,
            reason: format!(
                "the sector holds {dimension} states, above the ceiling of {}",
                ed::MAX_DIMENSION
            ),
        });
    }

    let qmc = afqmc::run(&ctx.child("afqmc"), cluster, filling, &settings.afqmc)?;
    let mut notes = vec![format!(
        "Trotter error O(Δτ²) at Δτ = {} not included",
        qmc.time_step
    )];
    if qmc.constraint_active {
        notes.push(format!(
            "the constraint acted {} times: the energy carries a constrained-path bias",
            qmc.cost.constraint_events
        ));
    }
    if !qmc.plateau {
        notes.push("no reblocking plateau: the error bar may be underestimated".into());
    }
    rows.push(Row {
        method: Method::Afqmc,
        energy_per_site: qmc.energy / sites,
        energy_error: Some(qmc.error / sites),
        energy_error_kind: ErrorKind::Statistical,
        double_occupancy: qmc.mixed_double_occupancy,
        double_occupancy_error: Some(qmc.mixed_double_occupancy_error),
        double_occupancy_kind: DoubleKind::Mixed,
        cost: vec![
            counter("walkers", qmc.cost.walkers),
            counter("steps", qmc.cost.steps),
            counter("field_samples", qmc.cost.field_samples),
            counter("constraint_events", qmc.cost.constraint_events),
            counter("population_controls", qmc.cost.population_controls),
            counter("orthonormalisations", qmc.cost.orthonormalisations),
            counter("local_energies", qmc.cost.local_energies),
        ],
        notes,
    });

    let lattice = dmft::Lattice::from_cluster(ctx, cluster)?;
    let controls = dmft::Settings {
        u: cluster.u,
        mu: 0.5 * cluster.u,
        ..settings.dmft.clone()
    };
    let mean = dmft::run(&ctx.child("dmft"), &lattice, &controls)?;
    let mut notes = vec![
        "local self-energy on the cluster's density of states: an infinite-lattice approximation, no error bar".into(),
        format!(
            "{} bath sites, fit residual {:.1e}, bath mismatch max|G_imp − G_loc| {:.1e}",
            controls.bath_sites, mean.fit_residual, mean.bath_mismatch
        ),
        format!("quasiparticle weight Z = {:.4}", mean.quasiparticle_weight),
    ];
    if !mean.converged {
        notes.push(format!(
            "NOT CONVERGED after {} iterations (last change {:.1e})",
            mean.cost.iterations,
            mean.history.last().copied().unwrap_or(f64::NAN)
        ));
    }
    rows.push(Row {
        method: Method::Dmft,
        energy_per_site: mean.energy_per_site,
        energy_error: None,
        energy_error_kind: ErrorKind::None,
        double_occupancy: mean.double_occupancy,
        double_occupancy_error: None,
        double_occupancy_kind: DoubleKind::Local,
        cost: vec![
            counter("iterations", mean.cost.iterations),
            counter("impurity_solves", mean.cost.impurity_solves),
            counter("largest_dimension", mean.cost.largest_dimension),
            counter("matvecs", mean.cost.matvecs),
            counter("lanczos_runs", mean.cost.lanczos_runs),
            counter("fit_iterations", mean.cost.fit_iterations),
        ],
        notes,
    });

    omitted.push(Omitted {
        method: Method::Dmrg,
        reason: "qemicore_stateprep::dmrg sits in the quantum stack (layer 19), above qemicore-wannier (layer 13); a caller above both must run it and append the row".into(),
    });

    Ok(Crossover {
        cluster: cluster.clone(),
        filling,
        rows,
        omitted,
    })
}

impl Crossover {
    /// The comparison as a plain-text table.
    #[must_use]
    pub fn table(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!(
            "{} sites, U = {}, ({}, {}) electrons\n{:<22} {:>12} {:>11} {:<11} {:>9} {:>9} {:<7}\n",
            self.cluster.sites,
            self.cluster.u,
            self.filling.up,
            self.filling.down,
            "method",
            "E/site",
            "± error",
            "kind",
            "D",
            "± error",
            "D kind"
        );
        for row in &self.rows {
            let err = |e: Option<f64>| e.map_or_else(|| "—".to_string(), |v| format!("{v:.2e}"));
            let _ = writeln!(
                out,
                "{:<22} {:>12.6} {:>11} {:<11} {:>9.5} {:>9} {:<7}",
                format!("{:?}", row.method),
                row.energy_per_site,
                err(row.energy_error),
                format!("{:?}", row.energy_error_kind),
                row.double_occupancy,
                err(row.double_occupancy_error),
                format!("{:?}", row.double_occupancy_kind),
            );
            let costs: Vec<String> = row
                .cost
                .iter()
                .map(|c| format!("{}={}", c.name, c.value))
                .collect();
            let _ = writeln!(out, "    cost: {}", costs.join(", "));
            for note in &row.notes {
                let _ = writeln!(out, "    note: {note}");
            }
        }
        for o in &self.omitted {
            let _ = writeln!(out, "{:?} omitted: {}", o.method, o.reason);
        }
        out
    }
}
