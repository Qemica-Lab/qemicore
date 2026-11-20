//! The downfolding term of a downfold job's budget, on request:
//! `cell.budget.downfolding` (`ε_downfolding`).
//!
//! # From the model to the term
//!
//! The downfolded model of a one-band downfold job is a hopping `t` and an
//! on-site `U`. Its error terms give their uncertainties, read here by name:
//!
//! - `δU` is the **linear sum** of `screening.bands`, `screening.cutoff`,
//!   `screening.head` and `interaction.mesh_convergence` — the last step of
//!   the band and cutoff sequences, the `q → 0` spread and the change from
//!   the coarser mesh, each in Hartree. A term the job's interactions do not
//!   produce (the screening terms of a bare interaction) is not there and
//!   adds nothing; one that is there **without a number** leaves `δU`
//!   undefined, and the term is then named in `unc.omitted` with that term's
//!   own reason.
//! - `δt` is the larger of `hubbard.dropped_hopping.max` and
//!   `hamiltonian.boundary`: the largest hopping the one-`t` model drops and
//!   the largest `|H(R)|` the mesh aliases, both in Hartree.
//!
//! `t` is the nearest-neighbour element of the model's `H(R)`, `t = −H(R)`
//! (the solvers' `H = −t c†c`), which must be real and the same on every
//! nearest-neighbour vector; `U` is the static on-site element. The model and
//! the two uncertainties go to `qemicore_resource::materials::downfolding::run`
//! with the solver the block names — exact diagonalisation of a chain or
//! rectangle in a stated sector (`"ed"`), or single-site DMFT on the Bethe
//! lattice of half-bandwidth `2|t|` at half filling (`"dmft_bethe"`) — and
//! the term it returns is pushed into `unc.terms` unchanged.
//!
//! # A model of several functions per cell
//!
//! With `solver = "kanamori"` the model goes to
//! `qemicore_resource::materials::downfolding::run_kanamori`, exact
//! diagonalisation of a Hubbard–Kanamori cluster (`qemicore_wannier::kanamori`)
//! in the sector `filling`, the full Kanamori interaction or its
//! density–density part (`form`). The cluster is `cells` cells (one by
//! default), each holding every function of the model as the orbitals of one
//! site:
//!
//! - levels `Re H_aa(0)`, bonds `t = −Re H_ab(0)` inside a cell and
//!   `t = −Re H_ab(a₁)` between neighbouring cells along the first lattice
//!   vector, open at both ends; an element with an imaginary part above
//!   [`HOPPING_SPREAD`] of the largest, or an `R = a₁` shared with an image
//!   of the Wigner–Seitz supercell, is named in `unc.omitted` instead;
//! - `U` the mean of the on-site density–density elements `U_ii`, `U′` the
//!   mean of the off-diagonal ones `U_ij`, `J` the mean of the off-diagonal
//!   exchange elements `J_ij`, with the largest departure of an element from
//!   its mean reported (`element_spread_ha`); `U′ = U − 2J` is not imposed;
//! - `δU` as above; `δU′` and `δJ` the same sum ([`KANAMORI_UNCERTAINTY`]):
//!   the sequences measure on-site elements only, and no term measures `U′`
//!   or `J` apart; `δt` as above, every bond shifted together.
//!
//! The energy is per cell. For a filled shell — silicon's four bond
//! functions with eight electrons in one cell — it is
//! `2Σε + nU + 2n(n−1)U′ − n(n−1)J` whatever the hoppings, so the term is
//! `4δU + 24δU′ + 12δJ` plus the solver's stated errors.
//!
//! # What is named instead of computed
//!
//! With `"ed"` or `"dmft_bethe"`, a model of several Wannier functions has
//! `U′` and `J`, whose sensitivity those one-band solvers refuse: the term is
//! then named in `unc.omitted` quoting that refusal, and has no number. So is
//! every other refusal the library returns at run time (a level crossing
//! inside the stencil, an unconverged DMFT loop), and a model whose
//! nearest-neighbour hoppings are not one real number.
//!
//! # Why opt-in
//!
//! The term needs a model solver the job does not otherwise run; without the
//! block nothing here runs and every budget recorded before it is unchanged.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        cell::{
            CellDownfoldingBudgetSpec, DownfoldResult, DownfoldSpec,
            PlaneWaveDownfoldingSensitivity, PlaneWaveDownfoldingTerm, PlaneWaveKanamoriModel,
            WannierSpec, WannierTrialSpec,
        },
        error_term::{Combination, ErrorTerm},
        lattice_model::ModelBoundarySpec,
    },
};
use qemicore_resource::materials::downfolding::{self, Model, Parameter, Uncertain};
use qemicore_wannier::{
    dmft::{self, Settings},
    ed,
    hubbard::{Bond, Boundary, Cluster, Filling},
    interpolate::TightBinding,
    kanamori::{self, Form},
};

use super::{invalid, unsupported};

/// Spellings of the solvers, as `cell.budget.downfolding.solver` takes them.
pub(crate) const SOLVERS: [&str; 3] = ["ed", "dmft_bethe", "kanamori"];

/// Spellings of the Kanamori forms, as `cell.budget.downfolding.form` takes
/// them.
pub(crate) const FORMS: [&str; 2] = ["full", "density_density"];

/// Spellings of the combinations.
pub(crate) const COMBINATIONS: [&str; 2] = ["linear", "quadrature"];

/// The error terms summed linearly into `δU`.
pub(crate) const U_TERMS: [&str; 4] = [
    "screening.bands",
    "screening.cutoff",
    "screening.head",
    "interaction.mesh_convergence",
];

/// The error terms whose larger value is `δt`.
pub(crate) const T_TERMS: [&str; 2] = ["hubbard.dropped_hopping.max", "hamiltonian.boundary"];

/// Warning code of the library's statements about the term.
pub(crate) const WARNING: &str = "DOWNFOLDING_TERM_WARNING";

/// Relative spread of the nearest-neighbour hoppings accepted as one `t`.
pub(crate) const HOPPING_SPREAD: f64 = 1e-6;

/// The cluster of `"ed"`, without its amplitudes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Chain(usize, Boundary),
    Rectangle(usize, usize, [Boundary; 2]),
}

/// The solver a block names, checked against the document.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Solver {
    Cluster {
        shape: Shape,
        filling: Filling,
    },
    Bethe {
        bath_sites: usize,
    },
    Kanamori {
        cells: usize,
        filling: Filling,
        form: Form,
    },
}

const FIELD: &str = "cell.budget.downfolding";

/// Eigenvectors the Bethe term's admission holds beside the Krylov run. It
/// was the deflation limit of the Fock-space impurity solver removed on
/// 2026-11-18 (`qemicore_wannier::impurity::MAX_DEGENERACY`); the number is
/// kept so that the bytes a job is admitted for do not change.
const BETHE_KRYLOV_VECTORS: u128 = 64;

fn field(member: &str) -> String {
    format!("{FIELD}.{member}")
}

fn boundary(name: &str, member: &str) -> Result<Boundary> {
    match name {
        "open" => Ok(Boundary::Open),
        "periodic" => Ok(Boundary::Periodic),
        other => Err(invalid(
            &field(member),
            &format!("{other:?} is not a boundary; give \"open\" or \"periodic\""),
        )),
    }
}

fn count(value: Option<u32>, member: &str) -> Result<usize> {
    match value {
        Some(n) if n > 0 => Ok(n as usize),
        Some(_) => Err(invalid(&field(member), "must be at least one")),
        None => Err(invalid(
            &field(member),
            "is required by solver = \"ed\"; no cluster is chosen for you",
        )),
    }
}

/// The cluster shape of `"ed"`.
fn shape(block: &CellDownfoldingBudgetSpec, lattice: &str) -> Result<Shape> {
    let lx = count(block.lx, "lx")?;
    Ok(match lattice {
        "chain" => {
            if block.ly.is_some() {
                return Err(invalid(
                    &field("ly"),
                    "a chain has one direction; ly would be accepted and discarded",
                ));
            }
            let edge = match &block.boundary {
                None => Boundary::Open,
                Some(ModelBoundarySpec::Uniform(name)) => boundary(name, "boundary")?,
                Some(ModelBoundarySpec::PerDirection(_)) => {
                    return Err(invalid(
                        &field("boundary"),
                        "a chain has one direction: give one boundary",
                    ));
                }
            };
            Shape::Chain(lx, edge)
        }
        "rectangle" => {
            let ly = count(block.ly, "ly")?;
            let edges = match &block.boundary {
                None => [Boundary::Open; 2],
                Some(ModelBoundarySpec::Uniform(name)) => {
                    let edge = boundary(name, "boundary")?;
                    [edge, edge]
                }
                Some(ModelBoundarySpec::PerDirection([x, y])) => {
                    [boundary(x, "boundary[0]")?, boundary(y, "boundary[1]")?]
                }
            };
            Shape::Rectangle(lx, ly, edges)
        }
        other => {
            return Err(invalid(
                &field("lattice"),
                &format!("{other:?} is not a cluster; give \"chain\" or \"rectangle\""),
            ));
        }
    })
}

/// Refuse the members of solver `"kanamori"` on another solver.
fn kanamori_members(block: &CellDownfoldingBudgetSpec, name: &str) -> Result<()> {
    for (member, present) in [
        ("cells", block.cells.is_some()),
        ("form", block.form.is_some()),
    ] {
        if present {
            return Err(invalid(
                &field(member),
                &format!(
                    "describes the Kanamori cluster of solver = \"kanamori\"; with {name:?} it would be accepted and discarded"
                ),
            ));
        }
    }
    Ok(())
}

/// The sector a cluster solver needs.
fn sector(block: &CellDownfoldingBudgetSpec, name: &str) -> Result<Filling> {
    let [up, down] = block.filling.ok_or_else(|| {
        invalid(
            &field("filling"),
            &format!("solver = {name:?} solves one sector [N↑, N↓]; none is chosen for you"),
        )
    })?;
    Ok(Filling {
        up: up as usize,
        down: down as usize,
    })
}

#[allow(clippy::too_many_lines)] // One arm per solver, each refusing the others' members.
fn solver(block: &CellDownfoldingBudgetSpec) -> Result<Solver> {
    match block.solver.as_str() {
        "kanamori" => {
            for (member, present) in [
                ("lattice", block.lattice.is_some()),
                ("lx", block.lx.is_some()),
                ("ly", block.ly.is_some()),
                ("boundary", block.boundary.is_some()),
                ("bath_sites", block.bath_sites.is_some()),
            ] {
                if present {
                    return Err(invalid(
                        &field(member),
                        "describes the cluster of solver = \"ed\" or the bath of \"dmft_bethe\"; the Kanamori cluster of \"kanamori\" is a row of open-ended cells (cells) and would accept and discard it",
                    ));
                }
            }
            let cells = match block.cells {
                None => 1,
                Some(n) if n >= 1 => n as usize,
                Some(_) => return Err(invalid(&field("cells"), "must be at least one")),
            };
            let form = match block.form.as_deref() {
                None | Some("full") => Form::Full,
                Some("density_density") => Form::DensityDensity,
                Some(other) => {
                    return Err(invalid(
                        &field("form"),
                        &format!("{other:?} is not a form; give one of {}", FORMS.join(", ")),
                    ));
                }
            };
            Ok(Solver::Kanamori {
                cells,
                filling: sector(block, "kanamori")?,
                form,
            })
        }
        "ed" => {
            kanamori_members(block, "ed")?;
            if block.bath_sites.is_some() {
                return Err(invalid(
                    &field("bath_sites"),
                    "bath sites are read by solver = \"dmft_bethe\"; with \"ed\" they would be accepted and discarded",
                ));
            }
            let lattice = block.lattice.as_deref().ok_or_else(|| {
                invalid(
                    &field("lattice"),
                    "solver = \"ed\" needs its cluster: \"chain\" or \"rectangle\"",
                )
            })?;
            let shape = shape(block, lattice)?;
            Ok(Solver::Cluster {
                shape,
                filling: sector(block, "ed")?,
            })
        }
        "dmft_bethe" => {
            kanamori_members(block, "dmft_bethe")?;
            for (member, present) in [
                ("lattice", block.lattice.is_some()),
                ("lx", block.lx.is_some()),
                ("ly", block.ly.is_some()),
                ("boundary", block.boundary.is_some()),
                ("filling", block.filling.is_some()),
            ] {
                if present {
                    return Err(invalid(
                        &field(member),
                        "describes the cluster of solver = \"ed\"; the Bethe lattice of \"dmft_bethe\" is at half filling and would accept and discard it",
                    ));
                }
            }
            let bath_sites = match block.bath_sites {
                None => Settings::new(0.0, 0.0).bath_sites,
                Some(n) if n >= 1 && n as usize <= dmft::MAX_BATH_SITES => n as usize,
                Some(n) => {
                    return Err(invalid(
                        &field("bath_sites"),
                        &format!(
                            "{n} bath sites; the impurity solver takes 1 to {}",
                            dmft::MAX_BATH_SITES
                        ),
                    ));
                }
            };
            Ok(Solver::Bethe { bath_sites })
        }
        other => Err(invalid(
            &field("solver"),
            &format!(
                "{other:?} is not a solver; give one of {}",
                SOLVERS.join(", ")
            ),
        )),
    }
}

fn combination(block: &CellDownfoldingBudgetSpec) -> Result<Combination> {
    match block.combination.as_deref() {
        None | Some("linear") => Ok(Combination::Linear),
        Some("quadrature") => Ok(Combination::Quadrature),
        Some(other) => Err(invalid(
            &field("combination"),
            &format!(
                "{other:?} is not a combination; give one of {}",
                COMBINATIONS.join(", ")
            ),
        )),
    }
}

/// A cluster error is the block's: the shape is the job's input.
fn cluster(shape: Shape, t: f64, u: f64) -> Result<Cluster> {
    match shape {
        Shape::Chain(lx, edge) => Cluster::chain(lx, t, u, edge),
        Shape::Rectangle(lx, ly, edges) => Cluster::rectangle(lx, ly, t, u, edges),
    }
    .map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid(FIELD, &message),
        other => other,
    })
}

/// The Wannier functions a `cell.wannier` block builds: one per trial, four
/// per `sp3` entry.
pub(crate) fn functions(wannier: &WannierSpec) -> usize {
    wannier
        .trials
        .iter()
        .map(|trial| match trial {
            WannierTrialSpec::Sp3 { .. } => 4,
            WannierTrialSpec::Gaussian { .. } | WannierTrialSpec::Atomic { .. } => 1,
        })
        .sum()
}

/// The Kanamori cluster of `cells` cells of `orbitals` orbitals with every
/// amplitude zero: what the solver checks before any number exists.
fn kanamori_probe(cells: usize, orbitals: usize, form: Form) -> kanamori::Model {
    kanamori::Model {
        sites: cells,
        orbitals,
        levels: vec![0.0; cells.saturating_mul(orbitals)],
        bonds: Vec::new(),
        u: 0.0,
        u_prime: 0.0,
        j: 0.0,
        form,
    }
}

/// The refusals of a Kanamori cluster of `orbitals` functions per cell that
/// the document fixes: the solver's sixteen orbitals, a filling that does
/// not fit, and a sector above its ceiling.
fn check_kanamori(cells: usize, orbitals: usize, filling: Filling, form: Form) -> Result<()> {
    let probe = kanamori_probe(cells, orbitals, form);
    probe.validate().map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid(&field("cells"), &message),
        other => other,
    })?;
    let n = probe.total_orbitals();
    if filling.up > n || filling.down > n {
        return Err(invalid(
            &field("filling"),
            &format!(
                "[{}, {}] electrons do not fit in the {n} orbitals of {cells} cell(s) of {orbitals} functions",
                filling.up, filling.down
            ),
        ));
    }
    let dimension = kanamori::dimension(n, filling);
    if dimension > ed::MAX_DIMENSION as u128 {
        return Err(unsupported(
            &format!(
                "the downfolding term by exact diagonalisation of a Kanamori cluster in a sector of {dimension} states ({cells} cell(s) of {orbitals} orbitals, [{}, {}])",
                filling.up, filling.down
            ),
            &format!(
                "the solver's ceiling is {} states; take fewer cells",
                ed::MAX_DIMENSION
            ),
        ));
    }
    Ok(())
}

/// The document-level refusals of `cell.budget.downfolding`: the property and
/// interactions it needs, its spellings, a cluster the solver cannot build
/// or solve, and a sector above the solver's ceiling.
///
/// # Errors
/// `INVALID_INPUT` under the member at fault; `UNSUPPORTED` for a sector
/// above [`ed::MAX_DIMENSION`] or a Kanamori cluster above sixteen orbitals.
pub(crate) fn validate(
    block: &CellDownfoldingBudgetSpec,
    prop: &str,
    downfold: Option<&DownfoldSpec>,
    wannier: Option<&WannierSpec>,
) -> Result<()> {
    let Some(downfold) = downfold.filter(|_| prop == "downfold") else {
        return Err(invalid(
            FIELD,
            "the downfolding term propagates a downfolded model's parameter errors and is read by task.prop = \"downfold\" only; on this job it would be accepted and discarded",
        ));
    };
    if downfold.interactions.as_deref() == Some("none") {
        return Err(invalid(
            FIELD,
            "the term differentiates the model in U as well as t, and cell.downfold.interactions = \"none\" computes no U; ask for \"bare\", \"crpa\" or \"rpa\"",
        ));
    }
    combination(block)?;
    if let Solver::Kanamori {
        cells,
        filling,
        form,
    } = solver(block)?
    {
        if downfold.exchange == Some(false) {
            return Err(invalid(
                FIELD,
                "the Kanamori model needs J, the exchange elements, and cell.downfold.exchange = false computes none",
            ));
        }
        if let Some(wannier) = wannier {
            check_kanamori(cells, functions(wannier), filling, form)?;
        }
    }
    if let Solver::Cluster { shape, filling } = solver(block)? {
        let probe = cluster(shape, 1.0, 0.0)?;
        probe.check_filling(filling).map_err(|error| match error {
            QError::InvalidInput { message, .. } => invalid(&field("filling"), &message),
            other => other,
        })?;
        let dimension = ed::dimension(probe.sites, filling);
        if dimension > ed::MAX_DIMENSION as u128 {
            return Err(unsupported(
                &format!(
                    "the downfolding term by exact diagonalisation in a sector of {dimension} states ({} sites, [{}, {}])",
                    probe.sites, filling.up, filling.down
                ),
                &format!(
                    "the solver's ceiling is {} states; take a smaller cluster, or solver = \"dmft_bethe\"",
                    ed::MAX_DIMENSION
                ),
            ));
        }
    }
    Ok(())
}

/// Krylov storage of one Lanczos run in `dimension` states with `held`
/// eigenvectors besides, as `qemicore_wannier` admits it.
fn krylov_bytes(dimension: u128, held: u128) -> u64 {
    let steps = dimension.min(600);
    u64::try_from(
        (steps + 3 + held)
            .saturating_mul(dimension)
            .saturating_mul(8),
    )
    .unwrap_or(u64::MAX)
}

/// `C(n, k)`, saturating.
fn choose(n: usize, k: usize) -> u128 {
    (0..k).fold(1_u128, |acc, i| {
        acc.saturating_mul((n - i) as u128) / (i as u128 + 1)
    })
}

/// Bytes the term's solver is admitted for: one Lanczos run of the
/// cluster's sector (for a Kanamori cluster, of `functions` orbitals per
/// cell), or of the impurity's largest sector with the DMFT grids. A block
/// that does not validate prices nothing (it is refused).
pub(crate) fn required_bytes(block: &CellDownfoldingBudgetSpec, functions: usize) -> u64 {
    match solver(block) {
        Ok(Solver::Kanamori { cells, filling, .. }) => krylov_bytes(
            kanamori::dimension(cells.saturating_mul(functions), filling),
            ed::MAX_DEGENERACY as u128,
        ),
        Ok(Solver::Cluster { shape, filling }) => {
            let sites = match shape {
                Shape::Chain(lx, _) => lx,
                Shape::Rectangle(lx, ly, _) => lx.saturating_mul(ly),
            };
            krylov_bytes(ed::dimension(sites, filling), ed::MAX_DEGENERACY as u128)
        }
        Ok(Solver::Bethe { bath_sites }) => {
            let orbitals = bath_sites + 1;
            let half = choose(orbitals, orbitals / 2);
            let grids = (Settings::new(0.0, 0.0).frequencies as u64).saturating_mul(16 * 6);
            krylov_bytes(half.saturating_mul(half), BETHE_KRYLOV_VECTORS).saturating_add(grids)
        }
        Err(_) => 0,
    }
}

/// The nearest-neighbour hopping `t = −H(R)` of a one-orbital model, or why
/// there is not one.
fn hopping(model: &TightBinding) -> std::result::Result<f64, String> {
    let lattice = model.lattice;
    let length = |r: &[i32; 3]| {
        let mut x = [0.0; 3];
        for (a, &n) in r.iter().enumerate() {
            for (c, value) in x.iter_mut().enumerate() {
                *value += f64::from(n) * lattice[a][c];
            }
        }
        (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
    };
    let nearest = model
        .vectors
        .iter()
        .filter(|r| **r != [0, 0, 0])
        .map(length)
        .fold(f64::INFINITY, f64::min);
    if !nearest.is_finite() {
        return Err("the model has no lattice vector besides R = 0, so no hopping".into());
    }
    let mut values = Vec::new();
    for (index, r) in model.vectors.iter().enumerate() {
        if *r == [0, 0, 0] || length(r) > nearest * (1.0 + 1e-9) {
            continue;
        }
        if model.degeneracy[index] != 1 {
            return Err(format!(
                "the nearest-neighbour vector {r:?} lies on the boundary of the Wigner–Seitz supercell of mesh {:?} (degeneracy {}), so its hopping is shared with an image; a mesh with more divisions along it gives one t",
                model.mesh, model.degeneracy[index]
            ));
        }
        values.push(model.hoppings[index][0]);
    }
    let scale = values.iter().fold(0.0_f64, |m, h| m.max(h[0].abs()));
    if values.iter().any(|h| h[1].abs() > HOPPING_SPREAD * scale) {
        return Err(format!(
            "a nearest-neighbour hopping has an imaginary part (largest {:e} Ha against {scale:e}); the one-band solvers take a real t",
            values.iter().fold(0.0_f64, |m, h| m.max(h[1].abs()))
        ));
    }
    let first = values[0][0];
    if values
        .iter()
        .any(|h| (h[0] - first).abs() > HOPPING_SPREAD * scale)
    {
        return Err(format!(
            "the {} nearest-neighbour hoppings differ by more than {HOPPING_SPREAD} of their size ({:?} Ha); a model with one t needs one amplitude",
            values.len(),
            values.iter().map(|h| h[0]).collect::<Vec<_>>()
        ));
    }
    let mean = values.iter().fold(0.0, |s, h| s + h[0]) / values.len() as f64;
    Ok(-mean)
}

/// `δU`, `δt` and where they come from, or why `δU` has no number.
fn uncertainties(result: &DownfoldResult) -> std::result::Result<[(f64, String); 2], String> {
    let term = |name: &str| result.errors.iter().find(|e| e.name == name);
    let mut delta_u = 0.0;
    let mut used = Vec::new();
    for name in U_TERMS {
        let Some(entry) = term(name) else { continue };
        match entry.value {
            Some(value) if entry.unit == "Ha" && value.is_finite() => {
                delta_u += value;
                used.push(format!("{name} = {value:e}"));
            }
            Some(value) => {
                return Err(format!(
                    "δU needs {name}, reported as {value} {}, not a finite energy in Hartree",
                    entry.unit
                ));
            }
            None => {
                return Err(format!(
                    "δU needs {name}, which has no number: {}",
                    entry.detail
                ));
            }
        }
    }
    if used.is_empty() {
        return Err(format!(
            "none of {} is among the model's error terms, so δU has no source",
            U_TERMS.join(", ")
        ));
    }
    let mut delta_t: f64 = 0.0;
    let mut sources = Vec::new();
    for name in T_TERMS {
        match term(name).and_then(|e| e.value) {
            Some(value) if value.is_finite() => {
                delta_t = delta_t.max(value);
                sources.push(format!("{name} = {value:e}"));
            }
            _ => {
                return Err(format!(
                    "δt needs {name}, which the model reports without a number"
                ));
            }
        }
    }
    Ok([
        (delta_t, format!("max({})", sources.join(", "))),
        (delta_u, used.join(" + ")),
    ])
}

/// The model the block names at `t` and `U`, and the parameters it
/// differentiates.
fn model(solver: Solver, t: f64, u: f64) -> Result<(Model, Parameter)> {
    match solver {
        Solver::Cluster { shape, filling } => {
            let cluster = cluster(shape, t, u)?;
            let bonds = (0..cluster.bonds.len()).collect();
            Ok((
                Model::Cluster { cluster, filling },
                Parameter::Hopping { bonds },
            ))
        }
        Solver::Bethe { bath_sites } => Ok((
            Model::Bethe {
                half_bandwidth: 2.0 * t.abs(),
                settings: Settings {
                    bath_sites,
                    ..Settings::new(u, 0.5 * u)
                },
            },
            Parameter::Hopping { bonds: Vec::new() },
        )),
        Solver::Kanamori { .. } => Err(QError::Internal {
            location: "plane_wave::downfolding::model".into(),
            message: "the Kanamori cluster is built by kanamori_model, not as a one-band model"
                .into(),
        }),
    }
}

/// The means of a model's interaction matrices the Kanamori model takes:
/// `U` over the diagonal of the density–density elements, `U′` over the
/// rest, `J` over the off-diagonal exchange elements; and the largest
/// departure of an element from the mean it enters.
struct Means {
    u: f64,
    u_prime: f64,
    j: f64,
    spread: f64,
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().fold(0.0, |s, v| s + v) / values.len() as f64
}

fn means(density: &[f64], exchange: &[f64], n: usize) -> std::result::Result<Means, String> {
    if density.len() != n * n {
        return Err(format!(
            "the model carries {} density–density elements for {n} functions",
            density.len()
        ));
    }
    if n > 1 && exchange.len() != n * n {
        return Err(
            "the model carries no exchange elements (cell.downfold.exchange = false), so J is unknown"
                .into(),
        );
    }
    let diagonal: Vec<f64> = (0..n).map(|i| density[i * n + i]).collect();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
        .collect();
    let off: Vec<f64> = pairs.iter().map(|&(i, j)| density[i * n + j]).collect();
    let swaps: Vec<f64> = pairs.iter().map(|&(i, j)| exchange[i * n + j]).collect();
    let (u, u_prime, j) = (mean(&diagonal), mean(&off), mean(&swaps));
    let spread = [(&diagonal, u), (&off, u_prime), (&swaps, j)]
        .iter()
        .flat_map(|(values, centre)| values.iter().map(move |v| (v - centre).abs()))
        .fold(0.0_f64, f64::max);
    Ok(Means {
        u,
        u_prime,
        j,
        spread,
    })
}

/// The Kanamori cluster of `cells` cells of the model's functions: levels
/// `Re H_aa(0)`, bonds `t = −Re H_ab(0)` inside a cell and
/// `t = −Re H_ab(a₁)` between neighbouring cells along the first lattice
/// vector, with `U`, `U′` and `J`; or why the model's `H(R)` gives none.
fn kanamori_model(
    tb: &TightBinding,
    cells: usize,
    form: Form,
    means: &Means,
) -> std::result::Result<kanamori::Model, String> {
    let n = tb.wannier;
    let origin = tb
        .position([0, 0, 0])
        .ok_or("the model has no R = 0 block, so no levels")?;
    let neighbour = if cells > 1 {
        let index = tb.position([1, 0, 0]).ok_or_else(|| {
            format!(
                "a cluster of {cells} cells joins them along the first lattice vector, and the model's H(R) on mesh {:?} holds no R = [1, 0, 0]",
                tb.mesh
            )
        })?;
        if tb.degeneracy[index] != 1 {
            return Err(format!(
                "the vector R = [1, 0, 0] that joins the cells lies on the boundary of the Wigner–Seitz supercell of mesh {:?} (degeneracy {}), so its hoppings are shared with an image; a mesh with more divisions along it gives the inter-cell hoppings",
                tb.mesh, tb.degeneracy[index]
            ));
        }
        Some(index)
    } else {
        None
    };
    let blocks: Vec<usize> = std::iter::once(origin).chain(neighbour).collect();
    let scale = blocks
        .iter()
        .flat_map(|&r| tb.hoppings[r].iter())
        .fold(0.0_f64, |m, z| m.max(z[0].abs()));
    let worst = blocks
        .iter()
        .flat_map(|&r| tb.hoppings[r].iter())
        .fold(0.0_f64, |m, z| m.max(z[1].abs()));
    if worst > HOPPING_SPREAD * scale {
        return Err(format!(
            "an element of H(R) the cluster takes has an imaginary part (largest {worst:e} Ha against {scale:e}); the Kanamori solver takes real levels and hoppings"
        ));
    }
    let mut levels = Vec::with_capacity(cells * n);
    let mut bonds = Vec::new();
    for c in 0..cells {
        for a in 0..n {
            levels.push(tb.hopping(origin, a, a).re);
        }
        for a in 0..n {
            for b in a + 1..n {
                bonds.push(Bond {
                    i: c * n + a,
                    j: c * n + b,
                    t: -tb.hopping(origin, a, b).re,
                });
            }
        }
        if let Some(r) = neighbour.filter(|_| c + 1 < cells) {
            for a in 0..n {
                for b in 0..n {
                    bonds.push(Bond {
                        i: c * n + a,
                        j: (c + 1) * n + b,
                        t: -tb.hopping(r, a, b).re,
                    });
                }
            }
        }
    }
    Ok(kanamori::Model {
        sites: cells,
        orbitals: n,
        levels,
        bonds,
        u: means.u,
        u_prime: means.u_prime,
        j: means.j,
        form,
    })
}

/// What the term produced: its record, or nothing with the omission named.
pub(crate) struct Attached {
    /// The record for `plane_wave.budget.downfolding`.
    pub record: Option<PlaneWaveDownfoldingTerm>,
    /// The library's statements, for the result's warnings.
    pub warnings: Vec<String>,
}

fn omission(reason: &str) -> String {
    format!("downfolding error: no number — {reason}")
}

/// The downfolding term of a built model: pushed into `terms`, or named in
/// `omitted` with the reason it has no number.
///
/// # Errors
/// Cancellation and a memory refusal from the solver; a block that the
/// resolution should have refused.
#[allow(clippy::too_many_lines)] // The model, the uncertainties, the run, then the record.
pub(crate) fn attach(
    ctx: &Ctx,
    block: &CellDownfoldingBudgetSpec,
    result: &DownfoldResult,
    model_hamiltonian: &TightBinding,
    terms: &mut Vec<ErrorTerm>,
    omitted: &mut Vec<String>,
) -> Result<Attached> {
    ctx.check_cancelled()?;
    let nothing = Attached {
        record: None,
        warnings: Vec::new(),
    };
    let solver = solver(block)?;
    let combination = combination(block)?;
    let Some(interactions) = result.interactions.as_ref() else {
        omitted.push(omission(&result.static_refusal.as_ref().map_or_else(
            || "the model carries no static interaction, so U is unknown".to_string(),
            |refusal| {
                format!(
                    "the model carries no static interaction (refused: {refusal}), so U is unknown"
                )
            },
        )));
        return Ok(nothing);
    };
    if let Solver::Kanamori {
        cells,
        filling,
        form,
    } = solver
    {
        return attach_kanamori(
            ctx,
            (cells, filling, form),
            combination,
            result,
            model_hamiltonian,
            terms,
            omitted,
        );
    }
    let count = result.wannier;
    if count != 1 {
        // A multi-orbital model's parameters include U′ and J; the library
        // is asked for them and refuses by name before any solve.
        let u = interactions.density_ha[0];
        let (probe, _) = model(solver, 0.0, u)?;
        let parameters = [
            Uncertain {
                parameter: Parameter::OnSite,
                name: "U".into(),
                uncertainty: 0.0,
                source: "the model".into(),
                step: None,
            },
            Uncertain {
                parameter: Parameter::InterOrbital,
                name: "U′".into(),
                uncertainty: 0.0,
                source: "the model".into(),
                step: None,
            },
            Uncertain {
                parameter: Parameter::Exchange,
                name: "J".into(),
                uncertainty: 0.0,
                source: "the model".into(),
                step: None,
            },
        ];
        let reason = match downfolding::run(ctx, &probe, &parameters, combination) {
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                return Err(error);
            }
            Err(QError::Unsupported { what, hint }) => format!(
                "a model of {count} Wannier functions has U′ and J: {what}{}",
                hint.map_or_else(String::new, |h| format!("; {h}"))
            ),
            Err(other) => format!("a model of {count} Wannier functions: {other}"),
            Ok(_) => {
                return Err(QError::Internal {
                    location: "plane_wave::downfolding::attach".into(),
                    message: "the library differentiated U′ and J of a one-band solver".into(),
                });
            }
        };
        omitted.push(omission(&reason));
        return Ok(nothing);
    }
    let t = match hopping(model_hamiltonian) {
        Ok(t) => t,
        Err(reason) => {
            omitted.push(omission(&reason));
            return Ok(nothing);
        }
    };
    let u = interactions.density_ha[0];
    let [(delta_t, t_source), (delta_u, u_source)] = match uncertainties(result) {
        Ok(found) => found,
        Err(reason) => {
            omitted.push(omission(&reason));
            return Ok(nothing);
        }
    };
    let (solved, hopping_parameter) = model(solver, t, u)?;
    let parameters = [
        Uncertain {
            parameter: hopping_parameter,
            name: "t".into(),
            uncertainty: delta_t,
            source: t_source.clone(),
            step: None,
        },
        Uncertain {
            parameter: Parameter::OnSite,
            name: "U".into(),
            uncertainty: delta_u,
            source: u_source.clone(),
            step: None,
        },
    ];
    let term = match downfolding::run(&ctx.child("downfolding"), &solved, &parameters, combination)
    {
        Ok(term) => term,
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => {
            omitted.push(omission(&error.to_string()));
            return Ok(nothing);
        }
    };
    let solver_text = match &solved {
        Model::Cluster { cluster, filling } => format!(
            "exact diagonalisation of a {}-site Hubbard cluster in sector ({}, {})",
            cluster.sites, filling.up, filling.down
        ),
        Model::Bethe {
            half_bandwidth,
            settings,
        } => format!(
            "single-site DMFT on the Bethe lattice (D = {half_bandwidth}, {} bath sites, β = {}) at half filling",
            settings.bath_sites, settings.beta
        ),
    };
    let record = PlaneWaveDownfoldingTerm {
        solver: solver_text,
        hopping_ha: t,
        u_ha: u,
        hopping_uncertainty_ha: delta_t,
        hopping_source: t_source,
        u_uncertainty_ha: delta_u,
        u_source,
        energy_per_site_ha: term.energy_per_site,
        sites: term.sites,
        combination: combination_name(combination).into(),
        solves: term.solves,
        sensitivities: sensitivities(&term),
        warnings: term.warnings.clone(),
        term_ha: term.term.plus,
        kanamori: None,
    };
    terms.push(term.term);
    Ok(Attached {
        record: Some(record),
        warnings: term.warnings,
    })
}

fn combination_name(combination: Combination) -> &'static str {
    if combination == Combination::Quadrature {
        "quadrature"
    } else {
        "linear"
    }
}

fn sensitivities(term: &downfolding::Downfolding) -> Vec<PlaneWaveDownfoldingSensitivity> {
    term.sensitivities
        .iter()
        .map(|s| PlaneWaveDownfoldingSensitivity {
            name: s.name.clone(),
            value: s.value,
            step: s.step,
            derivative: s.derivative,
            derivative_error: s.derivative_error,
            hellmann_feynman: s.hellmann_feynman,
            curvature: s.curvature,
            uncertainty: s.uncertainty,
            contribution: s.contribution,
        })
        .collect()
}

/// Statement of where `δU′` and `δJ` come from.
pub(crate) const KANAMORI_UNCERTAINTY: &str = "the error terms of δU, applied to U′ and J: the band, cutoff and mesh sequences measure on-site elements only, and no term of the model measures U′ or J separately";

/// The downfolding term of a multi-orbital model on a Kanamori cluster.
#[allow(clippy::too_many_arguments)] // The cluster, the model and the budget it writes into.
#[allow(clippy::too_many_lines)] // The model, the uncertainties, the run, then the record.
fn attach_kanamori(
    ctx: &Ctx,
    (cells, filling, form): (usize, Filling, Form),
    combination: Combination,
    result: &DownfoldResult,
    model_hamiltonian: &TightBinding,
    terms: &mut Vec<ErrorTerm>,
    omitted: &mut Vec<String>,
) -> Result<Attached> {
    let nothing = || Attached {
        record: None,
        warnings: Vec::new(),
    };
    let Some(interactions) = result.interactions.as_ref() else {
        return Err(QError::Internal {
            location: "plane_wave::downfolding::attach_kanamori".into(),
            message: "reached without a static interaction".into(),
        });
    };
    let n = result.wannier;
    let means = match means(&interactions.density_ha, &interactions.exchange_ha, n) {
        Ok(means) => means,
        Err(reason) => {
            omitted.push(omission(&reason));
            return Ok(nothing());
        }
    };
    let cluster = match kanamori_model(model_hamiltonian, cells, form, &means) {
        Ok(cluster) => cluster,
        Err(reason) => {
            omitted.push(omission(&reason));
            return Ok(nothing());
        }
    };
    let [(delta_t, t_source), (delta_u, u_source)] = match uncertainties(result) {
        Ok(found) => found,
        Err(reason) => {
            omitted.push(omission(&reason));
            return Ok(nothing());
        }
    };
    let mut parameters = Vec::with_capacity(4);
    if !cluster.bonds.is_empty() {
        parameters.push(Uncertain {
            parameter: Parameter::Hopping {
                bonds: (0..cluster.bonds.len()).collect(),
            },
            name: "t".into(),
            uncertainty: delta_t,
            source: format!("{t_source}, every bond of the cluster shifted together"),
            step: None,
        });
    }
    parameters.push(Uncertain {
        parameter: Parameter::OnSite,
        name: "U".into(),
        uncertainty: delta_u,
        source: u_source.clone(),
        step: None,
    });
    if n > 1 {
        for (parameter, name) in [(Parameter::InterOrbital, "U′"), (Parameter::Exchange, "J")] {
            parameters.push(Uncertain {
                parameter,
                name: name.into(),
                uncertainty: delta_u,
                source: format!("{u_source} ({KANAMORI_UNCERTAINTY})"),
                step: None,
            });
        }
    }
    let term = match downfolding::run_kanamori(
        &ctx.child("downfolding"),
        &cluster,
        filling,
        &parameters,
        combination,
    ) {
        Ok(term) => term,
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => {
            omitted.push(omission(&error.to_string()));
            return Ok(nothing());
        }
    };
    let form_name = match form {
        Form::Full => "full",
        Form::DensityDensity => "density_density",
    };
    let hopping = if cluster.bonds.is_empty() {
        0.0
    } else {
        mean(&cluster.bonds.iter().map(|b| b.t).collect::<Vec<_>>())
    };
    let record = PlaneWaveDownfoldingTerm {
        solver: format!(
            "exact diagonalisation of a Hubbard–Kanamori cluster of {cells} cell(s) of {n} orbitals ({form_name} interaction) in sector ({}, {})",
            filling.up, filling.down
        ),
        hopping_ha: hopping,
        u_ha: means.u,
        hopping_uncertainty_ha: delta_t,
        hopping_source: t_source,
        u_uncertainty_ha: delta_u,
        u_source,
        energy_per_site_ha: term.energy_per_site,
        sites: term.sites,
        combination: combination_name(combination).into(),
        solves: term.solves,
        sensitivities: sensitivities(&term),
        warnings: term.warnings.clone(),
        term_ha: term.term.plus,
        kanamori: Some(PlaneWaveKanamoriModel {
            cells,
            orbitals: n,
            form: form_name.into(),
            filling: [filling.up, filling.down],
            bonds: cluster.bonds.len(),
            u_prime_ha: means.u_prime,
            j_ha: means.j,
            u_prime_uncertainty_ha: if n > 1 { delta_u } else { 0.0 },
            j_uncertainty_ha: if n > 1 { delta_u } else { 0.0 },
            uncertainty_source: KANAMORI_UNCERTAINTY.into(),
            element_spread_ha: means.spread,
        }),
    };
    terms.push(term.term);
    Ok(Attached {
        record: Some(record),
        warnings: term.warnings,
    })
}
