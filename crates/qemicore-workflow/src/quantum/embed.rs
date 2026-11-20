//! The embed verb: a lattice model embedded, and its quantum region handed
//! on.
//!
//! The methods are those of `qemicore_embed`, each a method module with its
//! own card: `lattice` builds the model and its mean field, `periodic_dmet`
//! is density-matrix embedding with the cell as the fragment, `dmft` is the
//! one-band dynamical mean-field loop with the exact-diagonalisation
//! impurity solver of `impurity`, reached through the solver registry of
//! `qemicore_wannier::solver` and its selection recorded
//! ([`crate::solver_choice`]). This file writes a request's numbers into
//! their settings, calls them, and writes down what they returned.
//!
//! # The model
//!
//! A Hubbard-class model with one site per cell on a chain (`cells: [L, 1,
//! 1]`), a square (`[L, L, 1]`) or a cubic cluster, periodic or antiperiodic
//! along each axis. `fragment` merges cells into a supercell before the
//! embedding, so a two-site fragment of a chain is `fragment: [2, 1, 1]`.
//!
//! A lattice from a downfolded solid is **not offered**, and is refused by
//! name: `qemicore_embed::lattice::from_model` takes the whole downfolded
//! model — interactions, filling and its Hubbard-class reduction — and what
//! a downfold job writes is the tight-binding part alone
//! (`qemicore.tight-binding/1`). A lattice built from that file would have
//! its interaction and its filling invented here.
//!
//! # The quantum region
//!
//! With `export_fcidump`, the Hamiltonian the embedding hands a quantum
//! solver is written as FCIDUMP text: for DMET the cluster of fragment and
//! bath orbitals in the sector of its electron pairs; for DMFT the impurity
//! and its bath in the ground sector the solver found. The text is what the
//! `prepare`, `estimate`, `solve` and `circuit` verbs read. Its ground-state
//! energy is the *region's* — the cluster's, or the impurity model's — and
//! not the lattice's energy per site, which is a contraction of the
//! region's densities that the result reports beside it. Its orbitals are
//! the region's own site-like ones, fragment or impurity first: the `hf`
//! state of the prepare verb, which fills the first orbitals of a dump, is
//! then a product state of doubly occupied sites and not the region's
//! Hartree–Fock determinant, whose energy the result reports separately.
//!
//! # Convergence
//!
//! A self-consistency that reaches its iteration limit is returned by both
//! methods with `converged: false` and its whole history, and so it is
//! here: the result is not a failure, and `converged` says what it is.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term;
use qemicore_common::{QError, Result};
use qemicore_embed::impurity::{self, EdSettings, ExactDiagonalisation, Matsubara};
use qemicore_embed::lattice::{self, Basis, Boundary, ErrorTerm, HubbardParameters, Lattice};
use qemicore_embed::pipeline::QuantumRegion;
use qemicore_embed::{ScfSettings, Solver, dmft, periodic_dmet};
use qemicore_interop::fcidump::{self, Fcidump};
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::invalid;

// ───────────────────────────── the request ─────────────────────────────

/// How the cluster closes along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundarySpec {
    /// `ψ(r + L) = ψ(r)`.
    #[default]
    Periodic,
    /// `ψ(r + L) = −ψ(r)`.
    Antiperiodic,
}

const fn one_orbital() -> usize {
    1
}

const fn half_filling() -> f64 {
    1.0
}

const fn no_merge() -> [usize; 3] {
    [1; 3]
}

/// The lattice model an embedding is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EmbedModel {
    /// A Hubbard-class model with one site per cell.
    Hubbard {
        /// Cells along each axis; an axis with one cell has no hopping
        /// along it.
        cells: [usize; 3],
        /// How the cluster closes along each axis; periodic when left out.
        #[serde(default)]
        boundary: [BoundarySpec; 3],
        /// Nearest-neighbour hopping amplitude `t`: the Hamiltonian holds
        /// `−t`.
        hopping: f64,
        /// Intra-orbital repulsion `U`.
        u: f64,
        /// Orbitals on a site; one when left out.
        #[serde(default = "one_orbital")]
        orbitals: usize,
        /// On-site energy of each orbital; empty for all zero.
        #[serde(default)]
        levels: Vec<f64>,
        /// Inter-orbital repulsion `U′`.
        #[serde(default)]
        u_prime: f64,
        /// Hund's exchange and pair hopping `J`.
        #[serde(default)]
        j: f64,
        /// Nearest-neighbour density–density repulsion `V`.
        #[serde(default)]
        v: f64,
        /// Electrons per site, both spins; half filling of one band when
        /// left out.
        #[serde(default = "half_filling")]
        electrons: f64,
        /// Cells merged into the fragment along each axis; none when left
        /// out, so the fragment is one site.
        #[serde(default = "no_merge")]
        fragment: [usize; 3],
    },
    /// A downfolded solid. Named so that it can be refused with the reason;
    /// see the module documentation.
    Wannier {
        /// The model as a downfold job writes it.
        text: String,
        /// Cells of the cluster along each axis.
        cells: [usize; 3],
    },
}

/// The cluster solver of a DMET calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmetSolver {
    /// Exact diagonalisation of the cluster.
    Casci,
    /// The cluster's own Hartree–Fock determinant: no correlation.
    MeanField,
}

/// Which density elements the correlation potential is fitted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmetFit {
    /// Every pair of cluster orbitals.
    FragmentAndBath,
    /// Pairs of fragment orbitals only.
    Fragment,
}

/// The embedding method. Every optional member is resolved to the default
/// of its module.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EmbedMethod {
    /// Density-matrix embedding with the cell as the fragment.
    Dmet {
        /// The cluster solver.
        #[serde(default)]
        solver: Option<DmetSolver>,
        /// `false` stops after the first cluster solve.
        #[serde(default)]
        self_consistent: Option<bool>,
        /// Which density elements the correlation potential is fitted to.
        #[serde(default)]
        fit: Option<DmetFit>,
        /// Largest change of the correlation potential at convergence.
        #[serde(default)]
        potential_convergence: Option<f64>,
        /// Cluster solves allowed.
        #[serde(default)]
        max_iterations: Option<u32>,
        /// Fraction of the fitted change taken at each iteration.
        #[serde(default)]
        damping: Option<f64>,
    },
    /// One-band dynamical mean-field theory with an exact-diagonalisation
    /// impurity solver.
    Dmft {
        /// The chemical potential `μ`. Required: half filling of a
        /// particle–hole symmetric lattice is `U/2` above the local level,
        /// and the module takes no default.
        chemical_potential: f64,
        /// Bath levels.
        #[serde(default)]
        bath_orbitals: Option<usize>,
        /// The fictitious inverse temperature of the Matsubara grid.
        #[serde(default)]
        beta: Option<f64>,
        /// Matsubara frequencies.
        #[serde(default)]
        frequencies: Option<usize>,
        /// The lowest frequencies the bath is fitted on.
        #[serde(default)]
        fit_frequencies: Option<usize>,
        /// The exponent of the fit weight.
        #[serde(default)]
        fit_weight_power: Option<f64>,
        /// Constrain the bath to particle–hole symmetry.
        #[serde(default)]
        particle_hole_symmetric: Option<bool>,
        /// Weight of the new self-energy at each iteration.
        #[serde(default)]
        mixing: Option<f64>,
        /// Largest change of the self-energy at convergence.
        #[serde(default)]
        convergence: Option<f64>,
        /// Impurity solves allowed.
        #[serde(default)]
        max_iterations: Option<u32>,
    },
}

/// The embed verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Embed {
    /// The lattice model.
    pub model: EmbedModel,
    /// The embedding method.
    pub method: EmbedMethod,
    /// Whether the quantum region is written as FCIDUMP text.
    #[serde(default)]
    pub export_fcidump: bool,
}

pub(super) fn resolve_embed(embed: &mut Embed) -> Result<()> {
    match &mut embed.method {
        EmbedMethod::Dmet {
            solver,
            self_consistent,
            fit,
            potential_convergence,
            max_iterations,
            damping,
        } => {
            let defaults = periodic_dmet::Settings::default();
            solver.get_or_insert(match defaults.solver {
                Solver::MeanField => DmetSolver::MeanField,
                _ => DmetSolver::Casci,
            });
            self_consistent.get_or_insert(defaults.self_consistent);
            fit.get_or_insert(match defaults.fit {
                periodic_dmet::Fit::FragmentAndBath => DmetFit::FragmentAndBath,
                periodic_dmet::Fit::Fragment => DmetFit::Fragment,
            });
            potential_convergence.get_or_insert(defaults.potential_convergence);
            max_iterations.get_or_insert(defaults.max_iterations);
            damping.get_or_insert(defaults.damping);
        }
        EmbedMethod::Dmft {
            bath_orbitals,
            beta,
            frequencies,
            fit_frequencies,
            fit_weight_power,
            particle_hole_symmetric,
            mixing,
            convergence,
            max_iterations,
            ..
        } => {
            let defaults = dmft::Settings::default();
            bath_orbitals.get_or_insert(defaults.bath_orbitals);
            beta.get_or_insert(defaults.grid.beta);
            let count = *frequencies.get_or_insert(defaults.grid.count);
            // The module's default fits on half the grid; a shorter grid
            // keeps that proportion and is fitted on no more than it has.
            fit_frequencies.get_or_insert(defaults.fit_frequencies.min(count));
            fit_weight_power.get_or_insert(defaults.fit_weight_power);
            particle_hole_symmetric.get_or_insert(defaults.particle_hole_symmetric);
            mixing.get_or_insert(defaults.mixing);
            convergence.get_or_insert(defaults.convergence);
            max_iterations.get_or_insert(defaults.max_iterations);
            if let EmbedModel::Hubbard { fragment, .. } = &embed.model
                && *fragment != [1; 3]
            {
                return Err(invalid(
                    "embed.model.fragment",
                    "single-site DMFT embeds one site; cluster DMFT is not implemented. Leave \
                     `fragment` out, or use `method: dmet`",
                ));
            }
        }
    }
    Ok(())
}

// ───────────────────────────── the result ─────────────────────────────

/// One typed error term of an embedding.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EmbedTermDoc {
    /// The term's name.
    pub name: &'static str,
    /// The number, when one was obtained.
    pub value: Option<f64>,
    /// Its unit.
    pub unit: &'static str,
    /// `measured`, `bound` or `heuristic`: what the number rests on.
    pub basis: &'static str,
    /// What was compared, or why there is no number.
    pub detail: String,
}

/// The quantum region as FCIDUMP text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionDoc {
    /// The FCIDUMP: `NORB`, `NELEC` and `MS2` are the region's orbitals and
    /// its sector, and the core-energy record is the region's own constant.
    pub text: String,
    /// What the orbitals are.
    pub orbitals_are: &'static str,
    /// Spatial orbitals.
    pub orbitals: usize,
    /// α electrons.
    pub alpha: usize,
    /// β electrons.
    pub beta: usize,
    /// Doubly occupied orbitals frozen outside the region.
    pub frozen_orbitals: usize,
    /// Energy of the region's Hartree–Fock determinant.
    pub mean_field_energy: f64,
    /// The classical solver's ground-state energy of the region in that
    /// sector, where the method's solver produced one.
    pub exact_energy: Option<f64>,
    /// What the dump's ground-state energy is, and what it is not.
    pub note: &'static str,
}

/// What an embedding produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EmbedData {
    /// `dmet` or `dmft`.
    pub method: &'static str,
    /// The method module that produced the numbers.
    pub module: &'static str,
    /// The lattice as it was embedded: cells, orbitals per cell and
    /// electrons per cell after any merge into a fragment.
    pub lattice: Value,
    /// Whether the self-consistency stopped changing within its limit.
    pub converged: bool,
    /// Energy per site.
    pub energy_per_site: f64,
    /// `⟨n↑ n↓⟩`: per fragment orbital for DMET, of the impurity for DMFT.
    pub double_occupancy: Vec<f64>,
    /// The quasiparticle weight `Z`, for DMFT.
    pub quasiparticle_weight: Option<f64>,
    /// Everything else the module returned, member for member.
    pub details: Value,
    /// Every iteration of the self-consistency, in order.
    pub history: Vec<Value>,
    /// The method's own typed error terms.
    pub errors: Vec<EmbedTermDoc>,
    /// The embedding error where a theorem fixes it at zero.
    pub embedding_error: Option<error_term::ErrorTerm>,
    /// Terms the model arrived with.
    pub inherited: Vec<EmbedTermDoc>,
    /// The quantum region, when asked for.
    pub fcidump: Option<RegionDoc>,
}

const REGION_NOTE: &str = "the lowest eigenvalue of this dump in its sector is the region's own \
                           ground-state energy; the lattice's energy per site is a contraction \
                           of the region's densities, reported as energy_per_site. The orbitals \
                           are the region's site-like orbitals and not canonical ones: the `hf` \
                           state of the prepare verb fills the first of them and is not the \
                           determinant mean_field_energy belongs to";

fn term(term: &ErrorTerm) -> EmbedTermDoc {
    EmbedTermDoc {
        name: term.name,
        value: term.value,
        unit: term.unit,
        basis: match term.basis {
            Basis::Measured => "measured",
            Basis::Bound => "bound",
            Basis::Heuristic => "heuristic",
        },
        detail: term.detail.clone(),
    }
}

fn terms(list: &[ErrorTerm]) -> Vec<EmbedTermDoc> {
    list.iter().map(term).collect()
}

fn rows(matrix: &Matrix<f64>) -> Vec<Vec<f64>> {
    (0..matrix.rows())
        .map(|i| (0..matrix.cols()).map(|j| matrix.get(i, j)).collect())
        .collect()
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "quantum::embed".into(),
        message: message.into(),
    }
}

fn resolved<T: Copy>(value: Option<T>, what: &str) -> Result<T> {
    value.ok_or_else(|| internal(&format!("{what} reached the embed verb unresolved")))
}

/// A quantum region as FCIDUMP text.
fn region(
    ctx: &Ctx,
    region: &QuantumRegion,
    orbitals_are: &'static str,
    exact_energy: Option<f64>,
) -> Result<RegionDoc> {
    let hamiltonian = &region.hamiltonian;
    let bytes = u64::try_from(hamiltonian.two_body.len())
        .ok()
        .and_then(|len| len.checked_mul(16))
        .ok_or_else(|| internal("FCIDUMP byte count overflow"))?;
    ctx.memory().check(bytes)?;
    let ms2 = i32::try_from(region.alpha)
        .ok()
        .zip(i32::try_from(region.beta).ok())
        .map(|(alpha, beta)| alpha - beta)
        .ok_or_else(|| internal("sector too large for MS2"))?;
    let text = fcidump::write(&Fcidump {
        orbitals: hamiltonian.one_body.rows(),
        electrons: region.alpha + region.beta,
        ms2,
        orbital_symmetry: Vec::new(),
        state_symmetry: 1,
        one_body: hamiltonian.one_body.clone(),
        two_body: hamiltonian.two_body.clone(),
        core_energy: hamiltonian.core_energy + region.classical_energy,
        orbital_energies: None,
        other_keys: Vec::new(),
    })?;
    Ok(RegionDoc {
        text,
        orbitals_are,
        orbitals: hamiltonian.one_body.rows(),
        alpha: region.alpha,
        beta: region.beta,
        frozen_orbitals: region.frozen_orbitals,
        mean_field_energy: region.mean_field_energy,
        exact_energy,
        note: REGION_NOTE,
    })
}

/// The lattice of a request, merged into its fragment.
fn build_lattice(model: &EmbedModel) -> Result<Lattice> {
    match model {
        EmbedModel::Hubbard {
            cells,
            boundary,
            hopping,
            u,
            orbitals,
            levels,
            u_prime,
            j,
            v,
            electrons,
            fragment,
        } => {
            let boundary = boundary.map(|b| match b {
                BoundarySpec::Periodic => Boundary::Periodic,
                BoundarySpec::Antiperiodic => Boundary::Antiperiodic,
            });
            let site = lattice::hubbard(
                *cells,
                boundary,
                &HubbardParameters {
                    orbitals: *orbitals,
                    hopping: *hopping,
                    levels: levels.clone(),
                    u: *u,
                    u_prime: *u_prime,
                    j: *j,
                    v: *v,
                    electrons: *electrons,
                },
            )?;
            if *fragment == [1; 3] {
                Ok(site)
            } else {
                site.supercell(*fragment)
            }
        }
        EmbedModel::Wannier { .. } => Err(QError::Unsupported {
            what: "an embedding of a downfolded model read from its JSON export".into(),
            hint: Some(
                "qemicore_embed::lattice::from_model takes the whole downfolded model — its \
                 interactions, its filling and its Hubbard-class reduction — and a downfold job \
                 writes the tight-binding part alone (qemicore.tight-binding/1, run --model). \
                 A lattice built from that file would have its interaction and its filling \
                 invented. Name the model's parameters as `kind: hubbard`"
                    .into(),
            ),
        }),
    }
}

fn lattice_doc(lattice: &Lattice) -> Value {
    json!({
        "cells": lattice.cells,
        "orbitals_per_cell": lattice.orbitals,
        "electrons_per_cell": lattice.electrons_per_cell,
        "cluster_orbitals": lattice.size(),
        "boundary": lattice.boundary.map(|b| match b {
            Boundary::Periodic => "periodic",
            Boundary::Antiperiodic => "antiperiodic",
        }),
        "notes": lattice.notes,
    })
}

fn dmet(ctx: &Ctx, lattice: &Lattice, request: &Embed) -> Result<EmbedData> {
    let EmbedMethod::Dmet {
        solver,
        self_consistent,
        fit,
        potential_convergence,
        max_iterations,
        damping,
    } = &request.method
    else {
        return Err(internal("a DMFT request was dispatched to DMET"));
    };
    let settings = periodic_dmet::Settings {
        solver: match resolved(*solver, "solver")? {
            DmetSolver::Casci => Solver::Casci,
            DmetSolver::MeanField => Solver::MeanField,
        },
        self_consistent: resolved(*self_consistent, "self_consistent")?,
        fit: match resolved(*fit, "fit")? {
            DmetFit::FragmentAndBath => periodic_dmet::Fit::FragmentAndBath,
            DmetFit::Fragment => periodic_dmet::Fit::Fragment,
        },
        potential_convergence: resolved(*potential_convergence, "potential_convergence")?,
        max_iterations: resolved(*max_iterations, "max_iterations")?,
        damping: resolved(*damping, "damping")?,
        ..periodic_dmet::Settings::default()
    };
    let result = periodic_dmet::run(ctx, lattice, settings)?;
    let fcidump = request
        .export_fcidump
        .then(|| {
            let handed = result.region(ctx, settings.scf)?;
            region(
                ctx,
                &handed,
                "the cluster orbitals: fragment first, then bath",
                None,
            )
        })
        .transpose()?;
    let cluster = &result.cluster;
    // One band: an orbital of the cell is a site.
    let energy_per_site = result.energy_per_orbital;
    Ok(EmbedData {
        method: "dmet",
        module: "qemicore_embed::periodic_dmet",
        lattice: lattice_doc(lattice),
        converged: result.converged,
        energy_per_site,
        double_occupancy: result.double_occupancy.clone(),
        quasiparticle_weight: None,
        details: json!({
            "energy_per_cell": result.energy_per_cell,
            "mean_field_energy_per_cell": result.mean_field_energy_per_cell,
            "chemical_potential": result.chemical_potential,
            "fermi_level": result.fermi_level,
            "electron_error": result.electron_error,
            "correlation_potential": rows(&result.correlation_potential),
            "singular_values": result.singular_values,
            "dropped_singular_values": result.dropped_singular_values,
            "solver": match result.solver {
                Solver::MeanField => "mean_field",
                _ => "casci",
            },
            "cluster": {
                "orbitals": cluster.one_body.rows(),
                "fragment_orbitals": cluster.fragment_orbitals,
                "pairs": cluster.pairs,
                "core_pairs": cluster.core_pairs,
            },
        }),
        history: result
            .history
            .iter()
            .map(|step| {
                json!({
                    "energy_per_cell": step.energy_per_cell,
                    "chemical_potential": step.chemical_potential,
                    "electron_error": step.electron_error,
                    "gap": step.gap,
                    "fit_residual": step.fit_residual,
                    "potential_change": step.potential_change,
                })
            })
            .collect(),
        errors: terms(&result.errors),
        embedding_error: result.embedding_error.clone(),
        inherited: terms(&result.inherited),
        fcidump,
    })
}

/// The chemical potential and the loop settings of a resolved DMFT method.
fn dmft_settings(method: &EmbedMethod) -> Result<(f64, dmft::Settings)> {
    let EmbedMethod::Dmft {
        chemical_potential,
        bath_orbitals,
        beta,
        frequencies,
        fit_frequencies,
        fit_weight_power,
        particle_hole_symmetric,
        mixing,
        convergence,
        max_iterations,
    } = method
    else {
        return Err(internal("a DMET request was dispatched to DMFT"));
    };
    let settings = dmft::Settings {
        bath_orbitals: resolved(*bath_orbitals, "bath_orbitals")?,
        grid: Matsubara {
            beta: resolved(*beta, "beta")?,
            count: resolved(*frequencies, "frequencies")?,
        },
        fit_frequencies: resolved(*fit_frequencies, "fit_frequencies")?,
        fit_weight_power: resolved(*fit_weight_power, "fit_weight_power")?,
        particle_hole_symmetric: resolved(*particle_hole_symmetric, "particle_hole_symmetric")?,
        mixing: resolved(*mixing, "mixing")?,
        convergence: resolved(*convergence, "convergence")?,
        max_iterations: resolved(*max_iterations, "max_iterations")?,
    };
    Ok((*chemical_potential, settings))
}

fn dmft_run(ctx: &Ctx, lattice: &Lattice, request: &Embed) -> Result<EmbedData> {
    let (chemical_potential, settings) = dmft_settings(&request.method)?;
    let problem = dmft::problem(ctx, lattice, chemical_potential)?;
    // The impurity through the solver registry, selected once on the loop's
    // first impurity; the classical default changes no bit of the loop.
    let classical = ExactDiagonalisation(EdSettings::default());
    let solver = crate::solver_choice::Selected::new(&classical)?;
    let result = dmft::run(ctx, &problem, settings, &solver)?;
    let fcidump = request
        .export_fcidump
        .then(|| {
            let handed = impurity::handoff(
                ctx,
                &result.impurity,
                &result.solution,
                ScfSettings::default(),
            )?;
            region(
                ctx,
                &handed.region,
                "the impurity, then its bath levels",
                Some(handed.exact_energy),
            )
        })
        .transpose()?;
    Ok(EmbedData {
        method: "dmft",
        module: "qemicore_embed::dmft",
        lattice: lattice_doc(lattice),
        converged: result.converged,
        energy_per_site: result.energy_per_site,
        double_occupancy: vec![result.double_occupancy],
        quasiparticle_weight: Some(result.quasiparticle_weight),
        details: json!({
            "filling": result.filling,
            "kinetic_energy": result.kinetic_energy,
            "potential_energy": result.potential_energy,
            "local_level": problem.local_level,
            "chemical_potential": problem.chemical_potential,
            "bath": {
                "levels": result.bath.levels,
                "couplings": result.bath.couplings,
                "residual": result.bath.residual,
                "largest_deviation": result.bath.largest_deviation,
                "steps": result.bath.steps,
                "converged": result.bath.converged,
            },
            "impurity": {
                "level": result.impurity.level,
                "interaction": result.impurity.interaction,
                "bath_levels": result.impurity.bath_levels,
                "bath_couplings": result.impurity.bath_couplings,
            },
            "solver": {
                "name": result.solution.solver,
                "ground_energy": result.solution.ground_energy,
                "largest_sector": result.solution.largest_sector,
                "chain_steps": result.solution.chain_steps,
                "chains_exhausted": result.solution.chains_exhausted,
                "norm_defect": result.solution.norm_defect,
                "selection": solver.summary(),
            },
        }),
        history: result
            .history
            .iter()
            .map(|step| {
                json!({
                    "change": step.change,
                    "fit_deviation": step.fit_deviation,
                    "quasiparticle_weight": step.quasiparticle_weight,
                    "double_occupancy": step.double_occupancy,
                    "filling": step.filling,
                })
            })
            .collect(),
        errors: terms(&result.errors),
        embedding_error: None,
        inherited: terms(&result.inherited),
        fcidump,
    })
}

/// Run a resolved embed request.
pub(super) fn embed(ctx: &Ctx, request: &Embed) -> Result<EmbedData> {
    ctx.check_cancelled()?;
    let lattice = build_lattice(&request.model)?;
    match request.method {
        EmbedMethod::Dmet { .. } => dmet(ctx, &lattice, request),
        EmbedMethod::Dmft { .. } => dmft_run(ctx, &lattice, request),
    }
}

/// What the embed verb offers, for the capability document.
pub(super) fn capabilities() -> Value {
    let (dmet, dmft) = (
        periodic_dmet::Settings::default(),
        dmft::Settings::default(),
    );
    json!({
        "models": {
            "hubbard": {
                "parameters": ["cells", "boundary", "hopping", "u", "orbitals", "levels",
                               "u_prime", "j", "v", "electrons", "fragment"],
                "boundary": ["periodic", "antiperiodic"],
                "cells": "[L, 1, 1] is a chain and [L, L, 1] a square lattice",
                "fragment": "cells merged into the fragment along each axis; must divide \
                             `cells`",
                "max_cell_orbitals": lattice::MAX_CELL_ORBITALS,
                "max_lattice_orbitals": lattice::MAX_LATTICE_ORBITALS,
            },
            "wannier": {
                "offered": false,
                "why": "lattice::from_model takes the whole downfolded model, and a downfold \
                        job writes its tight-binding part alone",
            },
        },
        "methods": {
            "dmet": {
                "module": "qemicore_embed::periodic_dmet",
                "fragment": "the cell, after any merge",
                "solvers": ["casci", "mean_field"],
                "fit": ["fragment_and_bath", "fragment"],
                "default_self_consistent": dmet.self_consistent,
                "default_potential_convergence": dmet.potential_convergence,
                "default_max_iterations": dmet.max_iterations,
                "default_damping": dmet.damping,
                "closed_shell_only": true,
            },
            "dmft": {
                "module": "qemicore_embed::dmft",
                "impurity_solver": "exact diagonalisation (qemicore_embed::impurity)",
                "solver_selection": "qemicore_wannier::solver::Registry with that solver as \
                                     the classical default, selected once on the first \
                                     impurity; the record is details.solver.selection",
                "one_orbital_per_cell": true,
                "chemical_potential": "required",
                "default_bath_orbitals": dmft.bath_orbitals,
                "default_beta": dmft.grid.beta,
                "default_frequencies": dmft.grid.count,
                "default_fit_frequencies": dmft.fit_frequencies,
                "default_mixing": dmft.mixing,
                "default_convergence": dmft.convergence,
                "default_max_iterations": dmft.max_iterations,
                "max_impurity_orbitals": impurity::MAX_ORBITALS,
            },
        },
        "unconverged": "returned with converged: false and its history; not a failure",
        "export_fcidump": {
            "dmet": "the cluster of fragment and bath orbitals, in the sector of its pairs",
            "dmft": "the impurity and its bath, in the ground sector the solver found; an \
                     open-shell ground sector is refused by the module",
            "read_by": ["prepare", "estimate", "solve", "circuit"],
            "note": REGION_NOTE,
        },
    })
}
