//! The downfolded model as one object: hoppings, interactions, filling, the
//! orbitals it is written in, and **what was lost on the way** as typed error
//! terms (`ε_downfolding`).
//!
//! # Error terms
//!
//! Every term names a quantity, carries a number where one was obtained, and
//! says on what the number rests:
//!
//! - [`Basis::Measured`]: computed here against an independent reference —
//!   interpolated bands against first-principles bands at k points that are
//!   not in the mesh, a truncated model against the full one;
//! - [`Basis::Bound`]: a rigorous bound. Nothing in this module qualifies, and
//!   no term claims it;
//! - [`Basis::Heuristic`]: an estimate or an indicator with no guarantee — the
//!   leading finite-size term of a Coulomb integral, the size of `H(R)` at the
//!   supercell boundary, and the downfolding error as a whole, which no
//!   current method bounds.
//!
//! The terms, by name:
//!
//! - `interpolation.inside.max`, `.rms`: for an isolated group, interpolated
//!   band `n` against first-principles band `n` of the group; for entangled
//!   bands, every first-principles eigenvalue inside the frozen window against
//!   the nearest interpolated one;
//! - `interpolation.outer.max`, `.rms` (entangled bands only): every
//!   interpolated eigenvalue against the nearest first-principles eigenvalue —
//!   how far the model's bands outside the frozen window are from being bands
//!   of the solid at all;
//! - `hamiltonian.boundary`: the largest `|H_ij(R)|` among lattice vectors on
//!   the boundary of the Wigner–Seitz supercell or at its largest distance;
//! - `hubbard.dropped_hopping.norm`, `.max` and `hubbard.bands.max`: what the
//!   Hubbard-class reduction removed from `H(R)`, and the largest change of a
//!   band it causes on the sampled k points;
//! - `interaction.finite_size`, `interaction.mesh_convergence` and
//!   `hubbard.dropped_interaction.max`, when interactions were supplied. The
//!   first is the image-charge estimate of [`crate::interactions`] and covers
//!   only that; the second is the measured change of the on-site elements
//!   from a coarser mesh, when one was supplied, and has no number otherwise.
//!   On coarse meshes the second is the larger: the Wannier functions
//!   themselves still change with the mesh;
//! - `screening.effect`, `screening.bands`, `screening.cutoff` and
//!   `screening.head`, when the interactions are screened
//!   ([`crate::crpa`]). The first is the largest `U_bare − U` on site: the
//!   size of the screening, measured in the same assembly. The second and
//!   third are the largest change of an on-site element over the last step
//!   of the band sequence and of the cutoff sequence the screened
//!   interaction was computed with: measured, and without a number when no
//!   sequence was run. The fourth, when the `Q = 0` term was left bare, is
//!   the estimate of what that leaves in every density–density element: a
//!   heuristic; when the term was screened by the limit `q → 0`, it is how
//!   much that term would change were it screened by the head at the
//!   shortest wavevectors of the mesh instead — a heuristic measure of how
//!   far the mesh is from resolving the screening near `q = 0` — and states
//!   the macroscopic tensor and Madelung terms used; when the term of a metal
//!   was screened completely by its Thomas–Fermi limit, it is the larger of
//!   the cell term `1/(D_eff Ω_sc)` that complete screening leaves out and
//!   the term were it screened by the head at the shortest wavevectors
//!   instead, and states the plasma eigenvalues, `D`, `D_eff` and `k_TF`;
//! - `one_body.double_counting`, when interactions were supplied: no number,
//!   [`Basis::Heuristic`]. The one-body part is interpolated from Kohn–Sham
//!   eigenvalues, which already hold the Hartree and exchange–correlation
//!   mean field of the model's own electrons, and it is paired with the
//!   interaction as it stands: that mean field is not subtracted (there is no
//!   double-counting correction and no constrained-GW one-body term), so a
//!   solver that treats the interaction counts it twice. For one band this is
//!   a shift of the chemical potential; for several orbitals it changes the
//!   level splittings of `H(0)`. Its size is not evaluated;
//! - `screening.model`: no number. For bare interactions it says that the
//!   difference to a screened interaction was not evaluated. For screened
//!   ones it names what no term above covers: the static limit and the RPA
//!   itself;
//! - `downfolding.total`: no number, [`Basis::Heuristic`], as required
//!   of a model whose subspace convergence was not measured.
//!
//! # The Hubbard-class reduction
//!
//! Wannier functions whose centres coincide (to [`SITE_TOLERANCE`]) form a
//! site. The reduction keeps `H(0)` within each site, the hoppings between
//! functions at the smallest inter-site centre distance, and — when
//! interactions were supplied — the on-site `U_ii`. Everything else is dropped
//! and reported as a number.

use std::ops::Range;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pw::{bands, basis::Cell, scf::Ground};

use crate::{
    CMatrix,
    bloch::Bloch,
    disentangle::Windows,
    interactions::{Interactions, Rung, ThomasFermi},
    interpolate::{self, TightBinding},
    linear::{dot3, invalid, unsupported},
    mlwf::Wannier,
};

/// Centre distance, in Bohr, below which two Wannier functions share a site.
pub const SITE_TOLERANCE: f64 = 1e-3;

/// What a number rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Computed against an independent reference.
    Measured,
    /// A rigorous bound.
    Bound,
    /// An estimate or indicator without a guarantee.
    Heuristic,
}

/// One typed error term.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorTerm {
    /// Name, as listed in the module docs.
    pub name: &'static str,
    /// The number, when one was obtained.
    pub value: Option<f64>,
    /// Unit of the number.
    pub unit: &'static str,
    /// What the number rests on.
    pub basis: Basis,
    /// What was compared, or why there is no number.
    pub detail: String,
}

/// First-principles bands at k points outside the mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    /// k points in reciprocal fractional coordinates.
    pub kpoints: Vec<[f64; 3]>,
    /// `eigenvalues[k][band]` in Hartree, ascending, from the lowest band.
    pub eigenvalues: Vec<Vec<f64>>,
}

/// How the Wannier subspace was chosen.
#[derive(Debug, Clone, PartialEq)]
pub enum Subspace {
    /// An isolated group: these bands of the Bloch set.
    Isolated(Range<usize>),
    /// Entangled bands disentangled inside these windows.
    Entangled(Windows),
}

/// Everything a model is assembled from.
#[derive(Debug, Clone, Copy)]
pub struct Inputs<'a> {
    /// The Bloch states.
    pub bloch: &'a Bloch,
    /// The localised gauge.
    pub wannier: &'a Wannier,
    /// Its real-space Hamiltonian.
    pub tight_binding: &'a TightBinding,
    /// Its Coulomb interactions, when computed.
    pub interactions: Option<&'a Interactions>,
    /// How the subspace was chosen.
    pub subspace: &'a Subspace,
    /// First-principles bands to measure the interpolation against.
    pub reference: Option<&'a Reference>,
    /// The interactions of the same functions built on a coarser mesh, to
    /// measure their convergence with the mesh.
    pub coarser: Option<&'a Interactions>,
}

/// The Hubbard-class reduction of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct Hubbard {
    /// On-site energies `H_ii(0)` in Hartree.
    pub energies: Vec<f64>,
    /// On-site `U_ii` in Hartree, when interactions were supplied.
    pub u: Option<Vec<f64>>,
    /// The smallest inter-site centre distance, in Bohr.
    pub nearest_distance: f64,
    /// Number of nearest-neighbour hopping elements kept.
    pub kept_hoppings: usize,
    /// The kept part of `H(R)`: on-site blocks and nearest-neighbour hoppings.
    pub tight_binding: TightBinding,
    /// `(Σ |H_ij(R)|²/n_R)^{1/2}` over the dropped elements, in Hartree.
    pub dropped_hopping_norm: f64,
    /// Largest dropped `|H_ij(R)|` in Hartree.
    pub dropped_hopping_max: f64,
    /// Largest dropped interaction element (inter-orbital, exchange or
    /// inter-site) in Hartree, when interactions were supplied.
    pub dropped_interaction_max: Option<f64>,
    /// Largest `|ε_reduced − ε_full|` over the sampled k points, in Hartree.
    pub band_deviation: f64,
}

/// A downfolded model with its provenance and error terms.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// The real-space Hamiltonian in the Wannier basis.
    pub tight_binding: TightBinding,
    /// Coulomb interactions, when computed, with their kind.
    pub interactions: Option<Interactions>,
    /// Electrons per cell in the Wannier subspace, both spins.
    pub filling: f64,
    /// Centres of the Wannier functions, Cartesian, in Bohr.
    pub centres: Vec<[f64; 3]>,
    /// Spreads of the Wannier functions in Bohr².
    pub spreads: Vec<f64>,
    /// Whether the localisation that produced the orbitals converged.
    pub localisation_converged: bool,
    /// The typed error terms.
    pub errors: Vec<ErrorTerm>,
    /// Warnings carried by the inputs: for screened interactions, those of
    /// their convergence sequences ([`crate::interactions::Screening`]).
    pub warnings: Vec<String>,
    /// The Hubbard-class reduction.
    pub hubbard: Hubbard,
}

impl Model {
    /// The error term of that name.
    #[must_use]
    pub fn error(&self, name: &str) -> Option<&ErrorTerm> {
        self.errors.iter().find(|term| term.name == name)
    }
}

/// First-principles bands of `ground` at `kpoints`, for [`Inputs::reference`].
///
/// # Errors
/// Refuses a spin-polarised ground state and everything
/// `qemicore_pw::bands::run` refuses.
pub fn reference(
    ctx: &Ctx,
    ground: &Ground,
    kpoints: &[[f64; 3]],
    band_count: usize,
) -> Result<Reference> {
    let computed = bands::run(ctx, ground, kpoints, band_count)?;
    if computed
        .eigenvalues
        .iter()
        .any(|per_spin| per_spin.len() != 1)
    {
        return Err(unsupported(
            "reference bands of a spin-polarised ground state",
            "only one doubly occupied set of bands is implemented",
        ));
    }
    Ok(Reference {
        kpoints: computed.kpoints,
        eigenvalues: computed
            .eigenvalues
            .into_iter()
            .map(|mut per_spin| per_spin.swap_remove(0))
            .collect(),
    })
}

/// Largest and root-mean-square entry of a list; `None` when it is empty.
fn summary(deviations: &[f64]) -> Option<(f64, f64)> {
    if deviations.is_empty() {
        return None;
    }
    let mut largest: f64 = 0.0;
    let mut square = 0.0;
    for d in deviations {
        largest = largest.max(d.abs());
        square += d * d;
    }
    Some((largest, (square / deviations.len() as f64).sqrt()))
}

fn nearest(value: f64, levels: &[f64]) -> f64 {
    levels
        .iter()
        .map(|x| (x - value).abs())
        .fold(f64::INFINITY, f64::min)
}

fn measured(name: &'static str, value: f64, detail: String) -> ErrorTerm {
    ErrorTerm {
        name,
        value: Some(value),
        unit: "Ha",
        basis: Basis::Measured,
        detail,
    }
}

/// The interpolation terms against the reference bands.
fn interpolation_terms(ctx: &Ctx, inputs: &Inputs<'_>, terms: &mut Vec<ErrorTerm>) -> Result<()> {
    let Some(reference) = inputs.reference else {
        terms.push(ErrorTerm {
            name: "interpolation.inside.max",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "no first-principles bands off the mesh were supplied; the interpolation error was not measured".into(),
        });
        return Ok(());
    };
    if reference.kpoints.len() != reference.eigenvalues.len() || reference.kpoints.is_empty() {
        return Err(invalid(
            "wannier.reference",
            "reference bands need one nonempty list of eigenvalues per k point",
        ));
    }
    let interpolated = interpolate::bands(ctx, inputs.tight_binding, &reference.kpoints)?;
    let points = reference.kpoints.len();
    match inputs.subspace {
        Subspace::Isolated(group) => {
            let mut deviations = Vec::new();
            for (levels, exact) in interpolated.iter().zip(&reference.eigenvalues) {
                if exact.len() < group.end || levels.len() != group.len() {
                    return Err(invalid(
                        "wannier.reference",
                        "reference bands must cover the isolated group, which must have one band per Wannier function",
                    ));
                }
                for (n, level) in levels.iter().enumerate() {
                    deviations.push(level - exact[group.start + n]);
                }
            }
            if let Some((largest, rms)) = summary(&deviations) {
                let detail = format!(
                    "interpolated bands against first-principles bands {group:?} at {points} supplied k points"
                );
                terms.push(measured(
                    "interpolation.inside.max",
                    largest,
                    detail.clone(),
                ));
                terms.push(measured("interpolation.inside.rms", rms, detail));
            }
        }
        Subspace::Entangled(windows) => {
            let mut inside = Vec::new();
            let mut outer = Vec::new();
            for (levels, exact) in interpolated.iter().zip(&reference.eigenvalues) {
                if let Some((low, high)) = windows.frozen {
                    for &energy in exact.iter().filter(|&&e| e >= low && e <= high) {
                        inside.push(nearest(energy, levels));
                    }
                }
                for &level in levels {
                    outer.push(nearest(level, exact));
                }
            }
            match summary(&inside) {
                Some((largest, rms)) => {
                    let detail = format!(
                        "{} first-principles eigenvalues inside the frozen window at {points} supplied k points, each against the nearest interpolated eigenvalue",
                        inside.len()
                    );
                    terms.push(measured("interpolation.inside.max", largest, detail.clone()));
                    terms.push(measured("interpolation.inside.rms", rms, detail));
                }
                None => terms.push(ErrorTerm {
                    name: "interpolation.inside.max",
                    value: None,
                    unit: "Ha",
                    basis: Basis::Heuristic,
                    detail: "no frozen window, or no reference eigenvalue inside it: nothing the model is required to reproduce was sampled".into(),
                }),
            }
            if let Some((largest, rms)) = summary(&outer) {
                let detail = format!(
                    "{} interpolated eigenvalues at {points} supplied k points, each against the nearest first-principles eigenvalue",
                    outer.len()
                );
                terms.push(measured("interpolation.outer.max", largest, detail.clone()));
                terms.push(measured("interpolation.outer.rms", rms, detail));
            }
        }
    }
    Ok(())
}

/// The largest change of an on-site element over the last step of a
/// convergence sequence, as a term.
fn sequence_term(name: &'static str, what: &str, rungs: &[Rung]) -> ErrorTerm {
    let [.., previous, last] = rungs else {
        return ErrorTerm {
            name,
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "no sequence in the {what} was run for this screened interaction; its convergence was not measured"
            ),
        };
    };
    let mut change: f64 = 0.0;
    for (a, b) in last.onsite.iter().zip(&previous.onsite) {
        change = change.max((a - b).abs());
    }
    let listed: Vec<String> = rungs
        .iter()
        .map(|rung| {
            let largest = rung
                .onsite
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            format!("{} bands, {} Ha: {largest:.6}", rung.bands, rung.cutoff)
        })
        .collect();
    measured(
        name,
        change,
        format!(
            "largest change of an on-site element over the last step of the {what} sequence; largest U at each setting, in Ha: {}",
            listed.join("; ")
        ),
    )
}

/// The `screening.head` term of a metal whose `Q = 0` term was screened
/// completely by its Thomas–Fermi limit: the larger of the cell term that
/// complete screening leaves out and the spread of the head.
fn thomas_fermi_term(metal: ThomasFermi) -> ErrorTerm {
    let value = metal
        .spread
        .map_or(metal.cell_term, |spread| spread.abs().max(metal.cell_term));
    ErrorTerm {
        name: "screening.head",
        value: Some(value),
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: format!(
            "the Q = 0 term of this metal is screened completely by its static (Thomas–Fermi) limit: squared plasma frequencies {:.4e}, {:.4e}, {:.4e} Ha² (three directions of conduction), {} Fermi-surface states, density of states {:.6e} Ha⁻¹ Bohr⁻³ ({:.6e} with local fields), k_TF = {:.4} Bohr⁻¹, Madelung term 0 in place of the bare {:.6} Ha; the q = 0 body is the Schur complement of the diverging head. Its finite-mesh error, the q = 0 term 1/(D_eff Ω_sc) = {:.6e} Ha that screening it completely leaves out, falls as 1/N_k; {}. The value is the larger of the two: a heuristic, not a bound",
            metal.plasma_principal[0],
            metal.plasma_principal[1],
            metal.plasma_principal[2],
            metal.states,
            metal.density_of_states,
            metal.effective_density_of_states,
            metal.wavevector,
            -metal.shift,
            metal.cell_term,
            metal.spread.map_or_else(
                || "a mesh of one point samples no other wavevector, so the term were it screened by the head at the shortest wavevectors is not estimated".to_string(),
                |spread| format!("were it screened by the head at the shortest wavevectors of the mesh instead, the Q = 0 term would be {spread:.6e} Ha")
            ),
        ),
    }
}

/// The terms of a screened interaction, and the statement of what none of
/// them covers.
fn screening_terms(interactions: Option<&Interactions>, terms: &mut Vec<ErrorTerm>) -> String {
    let Some((v, screening)) = interactions.and_then(|v| Some((v, v.screening.as_ref()?))) else {
        return "the interactions are bare; no constrained-RPA screening was applied to them, so the difference between the bare and a screened interaction was not evaluated".into();
    };
    let count = v.wannier;
    let mut effect: f64 = 0.0;
    for (i, bare) in screening.bare_onsite.iter().enumerate() {
        effect = effect.max((bare - v.density[i * count + i]).abs());
    }
    terms.push(measured(
        "screening.effect",
        effect,
        format!(
            "largest bare minus screened on-site element, both from one assembly: {} bands, dielectric cutoff {} Ha, mesh {:?}, {} transitions summed and {} removed as internal to bands {:?}{}",
            screening.bands,
            screening.cutoff,
            screening.mesh,
            screening.kept_transitions,
            screening.removed_transitions,
            screening.target,
            if screening.equals_rpa {
                "; nothing was removed, so this is the RPA interaction"
            } else {
                ""
            }
        ),
    ));
    terms.push(sequence_term(
        "screening.bands",
        "band count",
        &screening.band_sequence,
    ));
    terms.push(sequence_term(
        "screening.cutoff",
        "dielectric cutoff",
        &screening.cutoff_sequence,
    ));
    terms.push(match (screening.long_wavelength, screening.thomas_fermi, screening.head) {
        (None, Some(metal), _) => thomas_fermi_term(metal),
        (Some(limit), _, _) => {
            let tensor = limit.macroscopic;
            ErrorTerm {
                name: "screening.head",
                value: limit.spread,
                unit: "Ha",
                basis: Basis::Heuristic,
                detail: format!(
                    "the Q = 0 term is screened by the limit q → 0 of the dielectric matrix (k·p head and wings): macroscopic dielectric principal values {:.4}, {:.4}, {:.4} with local fields ({:.4}, {:.4}, {:.4} without), Madelung term {:.6} Ha in place of the bare {:.6} Ha; the q = 0 body is averaged over directions. The value is how much the Q = 0 term would change were it screened by the head at the shortest wavevectors of the mesh instead: a heuristic measure of how far the mesh is from resolving the screening near q = 0 (no number on a mesh of one point)",
                    tensor.principal[0],
                    tensor.principal[1],
                    tensor.principal[2],
                    tensor.principal_without_local_fields[0],
                    tensor.principal_without_local_fields[1],
                    tensor.principal_without_local_fields[2],
                    limit.madelung,
                    limit.madelung - limit.shift,
                ),
            }
        }
        (None, None, Some(head)) => ErrorTerm {
            name: "screening.head",
            value: Some(head.excess),
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "the Q = 0 term is not screened; with the head of the inverse dielectric matrix at the {} shortest wavevectors of the mesh, {:.4} Bohr⁻¹, between {:.4} and {:.4}, every density-density element is estimated to exceed its value with a screened Q = 0 term by this much",
                head.points, head.wavevector, head.range.0, head.range.1
            ),
        },
        (None, None, None) => ErrorTerm {
            name: "screening.head",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "the Q = 0 term is not screened, and a mesh of one point samples no other wavevector to estimate what that leaves".into(),
        },
    });
    "static screening in the random-phase approximation: the frequency dependence of the interaction and what the RPA itself misses are in no term here".into()
}

/// The Hubbard-class reduction of `tb`.
fn reduce(
    ctx: &Ctx,
    tb: &TightBinding,
    interactions: Option<&Interactions>,
    sample: &[[f64; 3]],
) -> Result<Hubbard> {
    let count = tb.wannier;
    let lattice = qemicore_pbc::Lattice::new(
        tb.lattice
            .map(|row| row.map(qemicore_common::units::Length::bohr)),
    )?;
    let cell = Cell::new(lattice);
    let distance = |r: [i32; 3], i: usize, j: usize| -> f64 {
        let shift = cell.position(r.map(f64::from));
        let d: [f64; 3] = std::array::from_fn(|a| tb.centres[j][a] + shift[a] - tb.centres[i][a]);
        dot3(d, d).sqrt()
    };
    let mut nearest_distance = f64::INFINITY;
    for r in &tb.vectors {
        for i in 0..count {
            for j in 0..count {
                let d = distance(*r, i, j);
                if d > SITE_TOLERANCE {
                    nearest_distance = nearest_distance.min(d);
                }
            }
        }
    }
    let mut kept = tb.clone();
    let mut kept_hoppings = 0;
    let (mut square, mut largest): (f64, f64) = (0.0, 0.0);
    for (index, r) in tb.vectors.iter().enumerate() {
        for i in 0..count {
            for j in 0..count {
                let d = distance(*r, i, j);
                let onsite = d <= SITE_TOLERANCE && *r == [0, 0, 0];
                let neighbour = d > SITE_TOLERANCE
                    && d <= nearest_distance + SITE_TOLERANCE.max(1e-6 * nearest_distance);
                if neighbour {
                    kept_hoppings += 1;
                }
                if !(onsite || neighbour) {
                    let magnitude = tb.hopping(index, i, j).abs();
                    square += magnitude * magnitude / f64::from(tb.degeneracy[index]);
                    largest = largest.max(magnitude);
                    kept.hoppings[index][i * count + j] = [0.0, 0.0];
                }
            }
        }
    }
    let mut band_deviation: f64 = 0.0;
    if !sample.is_empty() {
        let full = interpolate::bands(ctx, tb, sample)?;
        let reduced = interpolate::bands(ctx, &kept, sample)?;
        for (a, b) in full.iter().zip(&reduced) {
            for (x, y) in a.iter().zip(b) {
                band_deviation = band_deviation.max((x - y).abs());
            }
        }
    }
    let origin = tb.position([0, 0, 0]).ok_or_else(|| {
        invalid(
            "wannier.model",
            "the tight-binding model has no R = 0 block",
        )
    })?;
    let dropped_interaction_max = interactions.map(|v| {
        let mut worst: f64 = 0.0;
        for i in 0..count {
            for j in 0..count {
                if i != j {
                    worst = worst.max(v.density[i * count + j].abs());
                    if let Some(x) = v.exchange.get(i * count + j) {
                        worst = worst.max(x.abs());
                    }
                }
            }
        }
        for shell in &v.intersite {
            for x in &shell.values {
                worst = worst.max(x.abs());
            }
        }
        worst
    });
    Ok(Hubbard {
        energies: (0..count).map(|i| tb.hopping(origin, i, i).re).collect(),
        u: interactions.map(|v| (0..count).map(|i| v.density[i * count + i]).collect()),
        nearest_distance,
        kept_hoppings,
        tight_binding: kept,
        dropped_hopping_norm: square.sqrt(),
        dropped_hopping_max: largest,
        dropped_interaction_max,
        band_deviation,
    })
}

/// Assemble the downfolded model and measure its error terms.
///
/// # Errors
/// Refuses inputs that do not belong together (a gauge, tight-binding model
/// or interactions of a different size than the Bloch set and each other),
/// malformed reference bands, and reference bands that do not cover an
/// isolated group; propagates memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // One error term after another, each with its statement.
pub fn run(ctx: &Ctx, inputs: &Inputs<'_>) -> Result<Model> {
    ctx.check_cancelled()?;
    let (bloch, wannier, tb) = (inputs.bloch, inputs.wannier, inputs.tight_binding);
    tb.validate()?;
    let count = tb.wannier;
    let consistent = wannier.gauge.len() == bloch.kpoints()
        && wannier
            .gauge
            .iter()
            .all(|v: &CMatrix| v.rows() == bloch.bands() && v.cols() == count)
        && wannier.centres.len() == count
        && tb.centres.len() == count
        && tb.mesh == bloch.mesh()
        && inputs.interactions.is_none_or(|v| v.wannier == count);
    if !consistent {
        return Err(invalid(
            "wannier.model",
            "the Bloch set, gauge, tight-binding model and interactions do not belong together",
        ));
    }
    // Electrons in the subspace: occupations projected onto the Wannier functions.
    let mut filling = 0.0;
    for k in 0..bloch.kpoints() {
        for (band, &occupation) in bloch.occupations(k).iter().enumerate() {
            let mut weight = 0.0;
            for j in 0..count {
                weight += wannier.gauge[k].get(band, j).norm_sqr();
            }
            filling += occupation * weight;
        }
    }
    filling *= 2.0 / bloch.kpoints() as f64;

    let mut errors = Vec::new();
    interpolation_terms(ctx, inputs, &mut errors)?;

    let farthest = tb.decay.last().map_or(0.0, |shell| shell.distance);
    let cell = bloch.cell();
    let mut boundary: f64 = 0.0;
    for (index, r) in tb.vectors.iter().enumerate() {
        let position = cell.position(r.map(f64::from));
        let at_edge =
            tb.degeneracy[index] > 1 || dot3(position, position).sqrt() >= farthest * (1.0 - 1e-6);
        if at_edge {
            for z in &tb.hoppings[index] {
                boundary = boundary.max(z[0].hypot(z[1]));
            }
        }
    }
    errors.push(ErrorTerm {
        name: "hamiltonian.boundary",
        value: Some(boundary),
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: format!(
            "largest |H(R)| on the boundary of the Wigner–Seitz supercell of mesh {:?} or at its largest distance, {farthest:.3} Bohr: an indicator of what the mesh aliases, not a bound",
            tb.mesh
        ),
    });

    let sample: Vec<[f64; 3]> = inputs.reference.map_or_else(
        || (0..bloch.kpoints()).map(|k| bloch.kpoint(k)).collect(),
        |reference| reference.kpoints.clone(),
    );
    let hubbard = reduce(ctx, tb, inputs.interactions, &sample)?;
    let reduction = format!(
        "on-site blocks and {} hopping elements at the nearest inter-site distance {:.4} Bohr kept",
        hubbard.kept_hoppings, hubbard.nearest_distance
    );
    errors.push(measured(
        "hubbard.dropped_hopping.norm",
        hubbard.dropped_hopping_norm,
        reduction.clone(),
    ));
    errors.push(measured(
        "hubbard.dropped_hopping.max",
        hubbard.dropped_hopping_max,
        reduction.clone(),
    ));
    errors.push(measured(
        "hubbard.bands.max",
        hubbard.band_deviation,
        format!(
            "bands of the reduced model against the full Wannier model at {} k points; {reduction}",
            sample.len()
        ),
    ));
    if let Some(v) = inputs.interactions {
        let mut finite_size: f64 = 0.0;
        for i in 0..count {
            finite_size = finite_size.max(v.density_finite_size[i * count + i]);
        }
        errors.push(ErrorTerm {
            name: "interaction.finite_size",
            value: Some(finite_size),
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "leading Makov–Payne excess of the largest on-site element on a supercell of {:.1} Bohr³: the interaction with periodic images only, isotropic term; the change of the Wannier functions themselves with the mesh is not in it",
                v.supercell_volume
            ),
        });
        match inputs.coarser {
            Some(coarser) if coarser.kind != v.kind => {
                return Err(invalid(
                    "wannier.model",
                    "the coarser interactions are of another kind: a bare and a screened interaction cannot measure each other's convergence",
                ));
            }
            Some(coarser) if coarser.wannier == count => {
                let mut change: f64 = 0.0;
                for i in 0..count {
                    change = change
                        .max((v.density[i * count + i] - coarser.density[i * count + i]).abs());
                }
                errors.push(measured(
                    "interaction.mesh_convergence",
                    change,
                    format!(
                        "largest change of an on-site element from a supercell of {:.1} Bohr³ to this one of {:.1} Bohr³",
                        coarser.supercell_volume, v.supercell_volume
                    ),
                ));
            }
            Some(_) => {
                return Err(invalid(
                    "wannier.model",
                    "the coarser interactions are of a different number of Wannier functions",
                ));
            }
            None => errors.push(ErrorTerm {
                name: "interaction.mesh_convergence",
                value: None,
                unit: "Ha",
                basis: Basis::Heuristic,
                detail: "no interactions from a coarser mesh were supplied; their convergence with the mesh was not measured".into(),
            }),
        }
        if let Some(dropped) = hubbard.dropped_interaction_max {
            errors.push(measured(
                "hubbard.dropped_interaction.max",
                dropped,
                "largest inter-orbital, exchange or inter-site element the on-site-U reduction drops".into(),
            ));
        }
    }
    let uncovered = screening_terms(inputs.interactions, &mut errors);
    if inputs.interactions.is_some() {
        errors.push(ErrorTerm {
            name: "one_body.double_counting",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "the one-body part is interpolated from Kohn-Sham eigenvalues, which already hold the Hartree and exchange-correlation mean field of the model's own electrons; that mean field is not subtracted (no double-counting correction, no constrained-GW one-body term) and its size was not evaluated. For one band it is a shift of the chemical potential; for several orbitals it changes the level splittings of H(0)".into(),
        });
    }
    errors.push(ErrorTerm {
        name: "screening.model",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: uncovered,
    });
    errors.push(ErrorTerm {
        name: "downfolding.total",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: "the error of the model as a model of its parent solid is not bounded by any term here; no larger subspace was run to measure its convergence".into(),
    });
    Ok(Model {
        tight_binding: tb.clone(),
        interactions: inputs.interactions.cloned(),
        filling,
        centres: wannier.centres.clone(),
        spreads: wannier.spreads.clone(),
        localisation_converged: wannier.converged,
        errors,
        warnings: inputs
            .interactions
            .and_then(|v| v.screening.as_ref())
            .map_or_else(Vec::new, |screening| screening.warnings.clone()),
        hubbard,
    })
}
