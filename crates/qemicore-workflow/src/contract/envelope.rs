//! The geometry envelope: a bonded-distance screen of a job against the
//! molecules a benchmark model was fitted on.
//!
//! # What is screened, exactly
//!
//! Every pair of atoms has a ratio: their separation over the sum of their two
//! covalent radii. A geometry's minimum spanning tree under that ratio is its
//! single-linkage skeleton — the `n − 1` links that hold it together at the
//! smallest ratios that do. Two numbers summarise the tree and neither depends
//! on how a tie between equal links is broken: its smallest edge, which is the
//! closest contact in the molecule, and its largest, which is the scale at
//! which the molecule first becomes one connected piece.
//!
//! A population's envelope is the smallest and the largest of those edge
//! ratios over every molecule in it. A job is *inside* when all of its own
//! tree's edge ratios lie in that closed range, and *outside* otherwise. The
//! comparison allows [`ROUNDOFF`] at each end and nothing else, so that a
//! member of the population is inside its own envelope however it is oriented.
//!
//! # What that licenses, and what it does not
//!
//! Outside is a finding: the job has a bonded distance, or a gap between
//! fragments, that no molecule behind the statistic has, and the term is
//! restricted to `out_of_domain` with the pair, its ratio and the range named.
//!
//! Inside is **not** a finding. It is a necessary condition on bonded
//! distances and nothing else: it says nothing about angles, rings,
//! electronic character or single-reference dominance, a status is never
//! raised by it, and `coverage_verified` stays false. The reason recorded on
//! the term says so in the same sentence that reports the pass.
//!
//! The range is the population's own, so no threshold is invented here — and
//! it is as loose as the population's most unusual member. W4-11's upper end
//! is set by its weakly bound species, which is a property of that set to be
//! reported rather than trimmed.
//!
//! Covalent-radius ratios are a convention. The radii are the Cordero 2008
//! table [`qemicore_mol::radii::cordero`] vendors, and [`RADII`] and [`RULE`]
//! are part of every recorded reason, because the same geometry screens
//! differently under another table.
//!
//! # Where the envelopes come from
//!
//! `data/benchmarks/geometry-envelopes.json`, written by `calibrate
//! geometry-envelope` from the geometries already in the repository: the
//! W4-11 species in `data/benchmarks/w4-11.json`, and the systems of the
//! MP2-against-full-CI fit in `tools/calibrate/src/fci.rs`. It is a derived
//! artifact — two ratios, the element pairs seen and the provenance of each —
//! compiled in like the calibrations it sits beside. The W4-11 geometries
//! themselves are not compiled in; `tests/calibration_geometry_envelope.rs`
//! recomputes the range from them with an independent algorithm.
//!
//! The W4-11 envelope is over all 140 molecules of the set. The term the
//! contract composes is fitted on hydrogenation energies of 126 of them; the
//! two species that set the range are both reactants of that fit, which a
//! test holds, so the range is that fit's as well and not merely a looser
//! superset of it.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::LazyLock;

use qemicore_common::schema::error_term::{CalibrationInfo, CalibrationStatus, ErrorTerm};
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// Schema of the vendored envelope file.
pub const SCHEMA: &str = "geometry-envelope/1";
/// The screening rule, recorded in the file and in every reason it produces.
/// A stored reason is held to it (`is_recorded`), so its version moves
/// whenever what the screen compares or declines to compare does —
/// [`MAX_ATOMS`] included.
pub const RULE: &str = "mst-covalent-ratio/1";
/// The covalent-radius table the ratios are taken against.
pub const RADII: &str = "cordero-2008";
/// The vendored file, relative to the workspace root.
pub const FILE: &str = "data/benchmarks/geometry-envelopes.json";
/// The population behind the contract's reference rung.
pub const W4_11: &str = "W4-11";
/// The population behind MP2's method term.
pub const FULL_CI: &str = "full CI";
/// Atoms above which a job is reported as not screened. The screen is
/// `O(n²)` in time with no neighbour list, and [`WORKSPACE_BYTES`] in memory.
pub const MAX_ATOMS: usize = 4096;
/// Peak transient memory of one screen, at [`MAX_ATOMS`]: a radius, a best
/// ratio, a parent index and a flag per atom, 131 kB in all. Not reserved
/// through a `Ctx`: the screen takes none and is infallible. It is bounded by
/// [`MAX_ATOMS`] instead, and the assertion holds it within the figure the
/// planner already counts for the estimator of the same stage, whose own
/// reservation has been released by the time the screen runs.
pub const WORKSPACE_BYTES: u64 = 32 * MAX_ATOMS as u64;
const _: () = assert!(WORKSPACE_BYTES <= super::ESTIMATOR_BYTES);
/// Relative slack on both ends of the range, for round-off only. A member of
/// the population that is rotated, translated or re-read from another unit
/// has its ratios moved in the last bits, and it must still screen as inside
/// its own envelope. Three orders below the six decimals the range is quoted
/// to and the geometries are vendored at; not a chemical tolerance, and
/// nothing a real violation could hide in.
pub const ROUNDOFF: f64 = 1e-9;

/// How every reason this module records begins, so a stored document can be
/// told from one written before the screen existed.
const MARKER: &str = "bonded-distance screen";
/// Why a build without a valid envelope file declines; [`is_recorded`] takes
/// a stored reason that says so only from a build of which it is true.
const NO_ENVELOPE: &str = "this build vendors no valid envelope for the population";
/// What a contract's reason adds once its input geometry has been compared.
/// A contract resolves its level before anything runs, so this is the only
/// geometry it has; a job that then moves the atoms reports its energy at a
/// structure the comparison never saw.
pub const INPUT_ONLY: &str = "; a structure the job then moves to (an optimization, a saddle \
     search, a reaction path or dynamics) is not screened, so for such a job this is a statement \
     about the starting structure and not about the one the energy is reported at";

/// How the reason of a screen that found the geometry outside ends its
/// finding. [`is_recorded`] reads it back: a stored term whose record says
/// this and whose status is anything but `out_of_domain` is not a term this
/// build wrote.
const OUTSIDE: &str = "so the term is out of domain for";
/// Why a contract's input geometry was not there to screen. The resolver
/// passes none only when the request's molecule could not be built.
const UNREADABLE: &str = "the request's geometry could not be read";
/// Why [`assess`] compared nothing when it was handed no molecule.
const NOT_SUPPLIED: &str = "no geometry was supplied";

/// How the reason of a screen that compared something begins.
fn applied_prefix() -> String {
    format!("{MARKER} ({RULE}, {RADII} radii): ")
}

/// How the reason of a screen that compared nothing begins.
fn declined_prefix(population: &str) -> String {
    format!("{MARKER} not applied ({RULE}, {RADII} radii, {population} population): ")
}

/// The range a reason quotes and whose it is. Six decimals, the precision the
/// geometries are vendored at: at three, a ratio just past an end printed as
/// that end.
fn scope(population: &str, envelope: &Population) -> String {
    format!(
        "the measured range {:.6} to {:.6} of the {population} population's {} molecules (at \
         most {} atoms each)",
        envelope.ratio_min, envelope.ratio_max, envelope.molecules, envelope.atoms_max
    )
}

/// The vendored envelopes, or `None` when the file does not validate — in
/// which case every job is reported as not screened rather than passed.
static DOCUMENT: LazyLock<Option<Document>> = LazyLock::new(|| {
    Document::from_json(include_str!(
        "../../../../data/benchmarks/geometry-envelopes.json"
    ))
    .ok()
});

/// The vendored envelope file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    /// [`SCHEMA`].
    pub schema: String,
    /// Engine version that derived it.
    pub engine: String,
    /// [`RULE`].
    pub rule: String,
    /// [`RADII`].
    pub radii: String,
    /// The command that writes the file.
    pub command: String,
    /// What the envelope is and is not.
    pub note: String,
    /// One envelope per calibration population, by name.
    pub populations: BTreeMap<String, Population>,
}

/// One population's envelope and where it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Population {
    /// Where the geometries are.
    pub source: String,
    /// The vendored file that ties the geometries to the fitted model.
    pub source_file: String,
    /// BLAKE3 of that file's bytes when the envelope was derived.
    pub source_blake3: String,
    /// Which members were measured.
    pub selection: String,
    /// Members with at least two atoms: the ones that have a spanning tree.
    pub molecules: usize,
    /// Single-atom members, which contribute nothing to the range.
    pub monatomic: usize,
    /// Atoms in the largest member.
    pub atoms_max: usize,
    /// Spanning-tree edges over all molecules.
    pub edges: usize,
    /// Smallest edge ratio over the population.
    pub ratio_min: f64,
    /// Largest edge ratio over the population.
    pub ratio_max: f64,
    /// The edge that sets [`Self::ratio_min`].
    pub closest: Extreme,
    /// The edge that sets [`Self::ratio_max`].
    pub widest: Extreme,
    /// Element pairs joined by some spanning-tree edge, lighter element first,
    /// ordered by atomic number.
    pub pairs: Vec<String>,
    /// The geometries themselves, when they are the repository's own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometries: Vec<Geometry>,
}

/// The member and edge at one end of a population's range.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Extreme {
    /// The member's name in its set.
    pub species: String,
    /// The element pair, lighter element first.
    pub pair: String,
    /// The separation, in Ångström.
    pub distance_angstrom: f64,
    /// The separation over the sum of the covalent radii.
    pub ratio: f64,
}

/// One member's geometry, as its set declares it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    /// The member's name.
    pub name: String,
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity.
    pub multiplicity: u32,
    /// The bases the fit measured it in.
    pub bases: Vec<String>,
    /// XYZ text, Ångström.
    pub xyz: String,
}

impl Document {
    /// Parse and validate an envelope file.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for malformed JSON, another schema, rule or
    /// radius table, or a population whose range is not `0 < min ≤ max`.
    pub fn from_json(text: &str) -> Result<Self> {
        let document: Self = serde_json::from_str(text).map_err(|e| invalid(e.to_string()))?;
        if document.schema != SCHEMA || document.rule != RULE || document.radii != RADII {
            return Err(invalid(format!(
                "expected {SCHEMA} under {RULE} with {RADII} radii, found {} under {} with {}",
                document.schema, document.rule, document.radii
            )));
        }
        for (name, population) in &document.populations {
            let (lo, hi) = (population.ratio_min, population.ratio_max);
            if !(lo.is_finite() && hi.is_finite() && 0.0 < lo && lo <= hi)
                || population.molecules == 0
                || population.edges < population.molecules
            {
                return Err(invalid(format!(
                    "population {name:?} has no usable range: {lo} to {hi} over {} molecules",
                    population.molecules
                )));
            }
        }
        Ok(document)
    }

    /// The file's text: pretty JSON and a trailing newline.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialization fails, which no value of this
    /// type can cause.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map(|text| text + "\n")
            .map_err(|e| QError::Internal {
                location: "contract::envelope".into(),
                message: e.to_string(),
            })
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "geometry_envelope".into(),
        message,
    }
}

/// The vendored envelope file, when it validates.
#[must_use]
pub fn document() -> Option<&'static Document> {
    DOCUMENT.as_ref()
}

/// The vendored envelope of one population.
#[must_use]
pub fn population(name: &str) -> Option<&'static Population> {
    document()?.populations.get(name)
}

/// One spanning-tree edge of a geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    /// Zero-based atom indices, lower first.
    pub atoms: (usize, usize),
    /// Their atomic numbers, in the same order.
    pub z: (u32, u32),
    /// Separation, in Bohr.
    pub distance_bohr: f64,
    /// Separation over the sum of the two covalent radii.
    pub ratio: f64,
}

impl Link {
    /// The element pair, lighter element first, as [`Population::pairs`] has it.
    #[must_use]
    pub fn pair(&self) -> String {
        pair_name(self.z.0.min(self.z.1), self.z.0.max(self.z.1))
    }

    fn pair_key(&self) -> (u32, u32) {
        (self.z.0.min(self.z.1), self.z.0.max(self.z.1))
    }

    fn describe(&self) -> String {
        format!(
            "atoms {} ({}) and {} ({}) are {:.6} Å apart, {:.6} of their covalent-radius sum",
            self.atoms.0 + 1,
            symbol(self.z.0),
            self.atoms.1 + 1,
            symbol(self.z.1),
            Length::bohr(self.distance_bohr).as_angstrom(),
            self.ratio
        )
    }
}

fn symbol(z: u32) -> String {
    qemicore_mol::element::symbol(z).map_or_else(|_| format!("Z={z}"), str::to_owned)
}

fn pair_name(lighter: u32, heavier: u32) -> String {
    format!("{}-{}", symbol(lighter), symbol(heavier))
}

/// Why a geometry has no spanning tree to screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unscreened {
    /// Fewer than two atoms: there is no bonded distance.
    Monatomic,
    /// More than [`MAX_ATOMS`] atoms.
    TooLarge(usize),
    /// An element the radius table does not cover.
    NoRadius(u32),
}

impl Unscreened {
    fn why(self) -> String {
        match self {
            Self::Monatomic => "a single atom has no bonded distance".to_owned(),
            Self::TooLarge(atoms) => {
                format!("{atoms} atoms exceed the screen's ceiling of {MAX_ATOMS}")
            }
            Self::NoRadius(z) => {
                format!("the {RADII} table has no covalent radius for {}", symbol(z))
            }
        }
    }
}

/// A geometry's spanning tree under the covalent-radius ratio, reduced to the
/// two edges that matter and the element pairs it joins.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    /// Number of edges: one fewer than the atoms.
    pub edges: usize,
    /// The smallest edge: the closest contact in the geometry.
    pub closest: Link,
    /// The largest edge: the link at which the geometry becomes connected.
    pub widest: Link,
    /// Element pairs joined by an edge, lighter element first.
    pub pairs: BTreeSet<(u32, u32)>,
}

/// The minimum spanning tree of `mol` under separation over covalent-radius
/// sum, by Prim's algorithm from the first atom.
///
/// The multiset of edge ratios of a minimum spanning tree is unique, so
/// [`Tree::closest`] and [`Tree::widest`] have well-defined ratios however
/// ties are broken; which of several equal links is *named* is the first one
/// Prim's algorithm adds, growing from the first atom, so two runs on the
/// same atom order name the same pair.
///
/// # Errors
/// [`Unscreened`] when there is nothing to span or no way to measure it.
pub fn spanning_tree(mol: &Molecule) -> std::result::Result<Tree, Unscreened> {
    let n = mol.len();
    if n < 2 {
        return Err(Unscreened::Monatomic);
    }
    if n > MAX_ATOMS {
        return Err(Unscreened::TooLarge(n));
    }
    let table = qemicore_mol::radii::cordero();
    let radius = mol
        .atoms
        .iter()
        .map(|atom| table.get(atom.z).ok_or(Unscreened::NoRadius(atom.z)))
        .collect::<std::result::Result<Vec<f64>, _>>()?;
    let distance = |i: usize, j: usize| mol.atoms[i].position.distance(&mol.atoms[j].position);
    let ratio = |i: usize, j: usize| distance(i, j) / (radius[i] + radius[j]);

    // `best[k]` is the smallest ratio from atom `k` to the tree so far and
    // `parent[k]` the tree atom it is to; `None` marks an atom in the tree.
    let mut best: Vec<Option<f64>> = (0..n).map(|k| (k > 0).then(|| ratio(0, k))).collect();
    let mut parent = vec![0_usize; n];
    let mut tree: Option<Tree> = None;
    for _ in 1..n {
        let mut next: Option<(usize, f64)> = None;
        for (k, candidate) in best.iter().enumerate() {
            if let Some(r) = *candidate
                && next.is_none_or(|(_, smallest)| r < smallest)
            {
                next = Some((k, r));
            }
        }
        let Some((k, r)) = next else { break };
        best[k] = None;
        let from = parent[k];
        let (i, j) = (from.min(k), from.max(k));
        let link = Link {
            atoms: (i, j),
            z: (mol.atoms[i].z, mol.atoms[j].z),
            distance_bohr: distance(i, j),
            ratio: r,
        };
        match tree.as_mut() {
            None => {
                tree = Some(Tree {
                    edges: 1,
                    closest: link,
                    widest: link,
                    pairs: BTreeSet::from([link.pair_key()]),
                });
            }
            Some(tree) => {
                tree.edges += 1;
                if link.ratio < tree.closest.ratio {
                    tree.closest = link;
                }
                if link.ratio > tree.widest.ratio {
                    tree.widest = link;
                }
                tree.pairs.insert(link.pair_key());
            }
        }
        for (other, slot) in best.iter_mut().enumerate() {
            if let Some(current) = slot {
                let r = ratio(k, other);
                if r < *current {
                    *current = r;
                    parent[other] = k;
                }
            }
        }
    }
    tree.ok_or(Unscreened::Monatomic)
}

/// Measure a population: the range of spanning-tree edge ratios over its
/// members, the edges that set it and the element pairs seen. Provenance
/// fields are left empty for the caller, which knows where the members came
/// from.
///
/// # Errors
/// [`QError::InvalidInput`] when a member cannot be measured for any reason
/// but being a single atom — a population screened on part of itself would
/// be a narrower envelope than its name claims — or when no member has two
/// atoms.
pub fn measure(members: &[(String, Molecule)]) -> Result<Population> {
    let mut monatomic = 0;
    let mut molecules = 0;
    let mut edges = 0;
    let mut atoms_max = 0;
    let mut pairs = BTreeSet::new();
    let mut ends: Option<(Extreme, Extreme)> = None;
    for (name, mol) in members {
        atoms_max = atoms_max.max(mol.len());
        let tree = match spanning_tree(mol) {
            Ok(tree) => tree,
            Err(Unscreened::Monatomic) => {
                monatomic += 1;
                continue;
            }
            Err(other) => return Err(invalid(format!("{name}: {}", other.why()))),
        };
        molecules += 1;
        edges += tree.edges;
        pairs.extend(tree.pairs.iter().copied());
        let extreme = |link: &Link| Extreme {
            species: name.clone(),
            pair: link.pair(),
            distance_angstrom: Length::bohr(link.distance_bohr).as_angstrom(),
            ratio: link.ratio,
        };
        match ends.as_mut() {
            None => ends = Some((extreme(&tree.closest), extreme(&tree.widest))),
            Some((closest, widest)) => {
                if tree.closest.ratio < closest.ratio {
                    *closest = extreme(&tree.closest);
                }
                if tree.widest.ratio > widest.ratio {
                    *widest = extreme(&tree.widest);
                }
            }
        }
    }
    let Some((closest, widest)) = ends else {
        return Err(invalid(
            "no member has two atoms, so there is no bonded distance to take a range of".into(),
        ));
    };
    Ok(Population {
        source: String::new(),
        source_file: String::new(),
        source_blake3: String::new(),
        selection: String::new(),
        molecules,
        monatomic,
        atoms_max,
        edges,
        ratio_min: closest.ratio,
        ratio_max: widest.ratio,
        closest,
        widest,
        pairs: pairs.iter().map(|(a, b)| pair_name(*a, *b)).collect(),
        geometries: Vec::new(),
    })
}

/// What the screen found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Every edge ratio is in the population's range. Not a validation.
    Inside,
    /// At least one edge ratio is outside it.
    Outside,
    /// Nothing was compared; see the reason.
    NotScreened,
}

/// One job's screen against one population, ready to record on a term.
#[derive(Debug, Clone, PartialEq)]
pub struct Assessment {
    /// The population screened against.
    pub population: String,
    /// The outcome.
    pub verdict: Verdict,
    /// The job's own spanning tree, when it has one.
    pub tree: Option<Tree>,
    /// The sentence recorded in the term's calibration reasons.
    pub reason: String,
}

impl Assessment {
    fn not_screened(population: &str, subject: &str, why: &str) -> Self {
        Self {
            population: population.to_owned(),
            verdict: Verdict::NotScreened,
            tree: None,
            reason: format!(
                "{}{why}; nothing about {subject} was compared with the benchmark's and the \
                 status is not raised",
                declined_prefix(population)
            ),
        }
    }

    /// Record the screen on a benchmark-derived term: the reason always, and
    /// `out_of_domain` when the geometry is outside. A status is never raised.
    pub fn apply(&self, term: &mut ErrorTerm) {
        if let Some(info) = term.calibration.as_mut() {
            if self.verdict == Verdict::Outside {
                info.status = CalibrationStatus::OutOfDomain;
            }
            info.reasons.push(self.reason.clone());
        }
    }
}

/// How a reason refers to the geometry of a term's own energy.
pub const THIS_GEOMETRY: &str = "this geometry";
/// How a reason refers to the geometry a contract's level was chosen for: the
/// request's, before any optimization moved it.
pub const INPUT_GEOMETRY: &str = "the request's input geometry";

/// Screen `mol` against the vendored envelope of `population`, the reason
/// calling the geometry `subject` ([`THIS_GEOMETRY`] or [`INPUT_GEOMETRY`]).
///
/// Infallible by design: whatever prevents the comparison — no molecule, a
/// single atom, an element without a radius, too many atoms, no vendored
/// envelope — comes back as [`Verdict::NotScreened`] with the reason, never
/// as a pass.
#[must_use]
pub fn assess(population: &str, mol: Option<&Molecule>, subject: &str) -> Assessment {
    assess_or(population, mol, subject, NOT_SUPPLIED)
}

/// [`assess`], with `missing` as the reason recorded when there is no
/// molecule: the caller knows why there is none, and the record states it.
fn assess_or(population: &str, mol: Option<&Molecule>, subject: &str, missing: &str) -> Assessment {
    let Some(envelope) = self::population(population) else {
        return Assessment::not_screened(population, subject, NO_ENVELOPE);
    };
    let Some(mol) = mol else {
        return Assessment::not_screened(population, subject, missing);
    };
    assess_against(population, envelope, mol, subject)
}

/// Screen `mol` against an explicit envelope; [`assess`] with the vendored one.
#[must_use]
pub fn assess_against(
    population: &str,
    envelope: &Population,
    mol: &Molecule,
    subject: &str,
) -> Assessment {
    let tree = match spanning_tree(mol) {
        Ok(tree) => tree,
        Err(unscreened) => {
            return Assessment::not_screened(population, subject, &unscreened.why());
        }
    };
    let (lo, hi) = (envelope.ratio_min, envelope.ratio_max);
    let scope = scope(population, envelope);
    // Written so that a ratio that is not a number counts as outside.
    let below = !matches!(
        tree.closest.ratio.partial_cmp(&(lo * (1.0 - ROUNDOFF))),
        Some(Ordering::Greater | Ordering::Equal)
    );
    let above = !matches!(
        tree.widest.ratio.partial_cmp(&(hi * (1.0 + ROUNDOFF))),
        Some(Ordering::Less | Ordering::Equal)
    );
    let mut reason = applied_prefix();
    let verdict = if below || above {
        // How far outside, as a fraction of the end crossed: a ratio that
        // rounds to the end it is past is still shown to be past it.
        if below {
            let _ = write!(
                reason,
                "{}, below {scope} by {:.1e} of its lower end",
                tree.closest.describe(),
                (lo - tree.closest.ratio) / lo
            );
        }
        if above {
            let _ = write!(
                reason,
                "{}{}, above {} by {:.1e} of its upper end",
                if below { "; and " } else { "" },
                tree.widest.describe(),
                if below { "that range" } else { &scope },
                (tree.widest.ratio - hi) / hi
            );
        }
        let _ = write!(
            reason,
            "; no molecule behind this statistic has a spanning-tree edge at that ratio, \
             {OUTSIDE} {subject}"
        );
        Verdict::Outside
    } else {
        let _ = write!(
            reason,
            "all {} spanning-tree edge ratios of {subject}, {:.6} to {:.6}, lie in {scope}. \
             Only that necessary condition on bonded distances was checked: it does not \
             validate the geometry, its angles or rings, its electronic character or \
             single-reference dominance, and the status is not raised",
            tree.edges, tree.closest.ratio, tree.widest.ratio
        );
        Verdict::Inside
    };
    let unseen: Vec<String> = tree
        .pairs
        .iter()
        .map(|(a, b)| pair_name(*a, *b))
        .filter(|pair| !envelope.pairs.contains(pair))
        .collect();
    if !unseen.is_empty() {
        let _ = write!(
            reason,
            "; no molecule of the population has an edge between {}, so only the pooled range \
             was applied there",
            unseen.join(", ")
        );
    }
    Assessment {
        population: population.to_owned(),
        verdict,
        tree: Some(tree),
        reason,
    }
}

/// The population whose geometries stand behind a term, when this build
/// derives an envelope for it.
#[must_use]
pub fn population_of(info: &CalibrationInfo) -> Option<&'static str> {
    match info.dataset.as_deref()? {
        "data/benchmarks/fci-mp2-calibration.json" => Some(FULL_CI),
        "data/benchmarks/w4-11-hydrogenation-calibration.json"
        | "data/benchmarks/w4-11-calibration.json" => Some(W4_11),
        _ => None,
    }
}

/// Record on a contract term what the screen has to say about it: the
/// selection's assessment for a term measured against the population the
/// selection was screened on, and an explicit "not applied" otherwise — each
/// with its own cause, and an assessment made against another population
/// never demoting a term it was not made for.
pub(crate) fn record(assessment: Option<&Assessment>, term: &mut ErrorTerm) {
    let Some(info) = term.calibration.as_ref() else {
        return;
    };
    match (population_of(info), assessment) {
        (Some(population), Some(assessment)) if assessment.population == population => {
            assessment.apply(term);
        }
        (Some(population), Some(_)) => Assessment::not_screened(
            population,
            INPUT_GEOMETRY,
            "the selection was screened against another population",
        )
        .apply(term),
        (Some(population), None) => Assessment::not_screened(
            population,
            INPUT_GEOMETRY,
            "the level was chosen without a geometry to screen",
        )
        .apply(term),
        (None, _) => {
            let reference = info.reference.clone();
            Assessment::not_screened(
                &reference,
                INPUT_GEOMETRY,
                "this build derives no geometry envelope for that population",
            )
            .apply(term);
        }
    }
}

/// Screen a contract's input geometry: [`assess`] under [`INPUT_GEOMETRY`],
/// with [`INPUT_ONLY`] added to whatever was compared, inside or outside.
/// `None` is a request whose molecule could not be built, and is recorded as
/// that and not as a geometry nobody supplied.
#[must_use]
pub fn assess_input(population: &str, mol: Option<&Molecule>) -> Assessment {
    let mut assessment = assess_or(population, mol, INPUT_GEOMETRY, UNREADABLE);
    if assessment.verdict != Verdict::NotScreened {
        assessment.reason.push_str(INPUT_ONLY);
    }
    assessment
}

/// Whether a stored term carries a record this build's screen could have
/// written, wherever this build would have written one: under [`RULE`] and
/// [`RADII`], and, when something was compared, against the range this build
/// vendors as it is quoted and with the status the record itself states. A
/// document from before the screen has no record; one from a build with
/// another rule, radius table or range has another build's; and one whose
/// record says the term is out of domain while its status says otherwise
/// contradicts itself. The store recomputes each rather than serving its
/// assessment. Every screen record on the term is held to this, so a stale
/// one cannot ride behind a current one.
///
/// What is *not* re-derived is the verdict: the term's geometry is not here
/// to screen again. A record that reports a pass, or that nothing was
/// compared, is taken at its word — a stored document edited to say so about
/// a geometry that is in fact outside is not detected here. That is sound for
/// documents this engine wrote while the verdict is a function of the job's
/// own geometry, the rule, the radii and the range, which is what [`RULE`]
/// versions.
#[must_use]
pub(crate) fn is_recorded(term: &ErrorTerm) -> bool {
    term.calibration.as_ref().is_none_or(|info| {
        let Some(name) = population_of(info) else {
            return true;
        };
        let envelope = population(name);
        let (applied, declined) = (applied_prefix(), declined_prefix(name));
        let quoted = envelope.map(|envelope| scope(name, envelope));
        let current = |record: &String| {
            if record.starts_with(&declined) {
                // "No envelope" is a current record only where there is none.
                record.contains(NO_ENVELOPE) == envelope.is_none()
            } else {
                record.starts_with(&applied)
                    && quoted.as_ref().is_some_and(|range| record.contains(range))
                    && (!record.contains(OUTSIDE) || info.status == CalibrationStatus::OutOfDomain)
            }
        };
        let mut records = info
            .reasons
            .iter()
            .filter(|reason| reason.starts_with(MARKER))
            .peekable();
        records.peek().is_some() && records.all(current)
    })
}
