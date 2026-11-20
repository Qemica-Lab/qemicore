//! A learned SCF starting density, version 3: the converged density's
//! departure from superposed atomic densities, predicted block by block in
//! each atom pair's own frame (`InitialGuessProvider`).
//!
//! # Where it came from
//!
//! The superposition of atomic densities ([`qemicore_scf::guess::sad`])
//! leaves every block of the density between two atoms at zero. The
//! coherence *between* atoms is the larger part of what separates SAD from
//! the converged density, and this model predicts it. Version 2
//! (2026-10-19) did so for s and p shells, six elements, two bases and
//! neutral closed shells; it lowered the iteration count by 3–12% on its 45
//! held-out cases per basis. Version 3 (2026-11-18) is the same model for
//! any angular momentum, the main-group elements H–Cl less the noble gases,
//! five bases, and — where its benchmark admitted them — closed-shell ions.
//! Version 2 was dropped with it: this build has no loader for its file
//! and no provider under its name.
//!
//! # The model
//!
//! The target is `Δ = P − P_SAD`, the converged RHF or UHF density
//! (spin-summed) less the SAD density, over the functions of a basis this
//! engine trained ([`BASES`]). Each shell is cut into its irreducible parts
//! (the `angular` module): a pure shell of angular momentum `l` is one part
//! `λ = l`;
//! a Cartesian shell is the parts `λ = l, l − 2, …` (six Cartesian d
//! functions are a `λ = 2` part and an s-like `r²` part), as
//! `qemicore-basis` orders and normalises them. `Δ` is cut into blocks, one
//! per pair of parts, and each block into the components a rotation leaves
//! unchanged once a frame is fixed:
//!
//! * **Between atoms** `A ≠ B`, in the frame of the bond, `e` the unit
//!   vector from the first part's atom to the second's (the part with the
//!   smaller `(Z, shell, part)` is first): a block of parts `λ₁`, `λ₂` has
//!   the cylindrical components `m = 0 … min(λ₁, λ₂)` — σ, π, δ, … — each
//!   the block's projection on the tensor that is one on the two diagonal
//!   places `±m` of the bond frame. The block is rebuilt from them by
//!   turning those tensors back. For two p shells that is `σ = eᵀMe`,
//!   `π = (tr M − σ)/2` and `σ e eᵀ + π (1 − e eᵀ)`, as in version 2.
//!   Components about the bond that are not cylindrical are not
//!   represented: they are what a third atom adds, and they stay at SAD's
//!   zero.
//! * **On one atom** `A`, the block of two of its parts is a sum over the
//!   other atoms `B` of what each induces along its own bond. The block's
//!   irreducible parts are `L = |λ₁ − λ₂| … λ₁ + λ₂` with `λ₁ + λ₂ + L`
//!   even; `L = 0` (equal `λ` only) is a multiple of the unit matrix, a
//!   constant plus `Σ_B f₀(r_AB)`, and each `L > 0` is
//!   `Σ_B f_L(r_AB) G_L(e_AB)`, with `G_L(e)` the `L` part of the σ tensor
//!   about `e` (Clebsch–Gordan coefficients; for two p shells
//!   `e eᵀ − 1/3`, for an s and a p shell `e`). Each `f_L` depends on the
//!   neighbour's element. The antisymmetric and the odd parts of a block
//!   between two different shells are not represented.
//!
//! For an s/p basis these are version 2's components number for number (a
//! unit test holds them to its formulas), with one difference in the fit:
//! version 2 counted each off-diagonal element of a p–p block's `L = 2`
//! part once, a weighting that depended on the molecule's orientation; the
//! general form counts the whole block.
//!
//! Every function of a distance is `Σ_k w_k φ_k(r)` over Gaussians
//! `φ_k(r) = exp(−(r − μ_k)²/(2 s²))` on a fixed grid of centres
//! ([`Radial`]), each cut to zero beyond [`REACH`] from its centre: a
//! Gaussian process with that finite kernel, its posterior mean the ridge
//! solution `(XᵀX + λ1) w = Xᵀy` with `λ` the noise-to-prior ratio, chosen
//! per basis among [`RIDGES`] by leave-one-family-out cross-validation on
//! the training records alone ([`cross_validate`]). One solve per *group*: a
//! component of one pair of parts of one element pair (between atoms), or
//! of one pair of parts of one element (on an atom, whose unknowns are a
//! constant and a radial block per neighbouring element). A group the
//! training set never saw contributes zero, so the prediction falls back,
//! block by block, to SAD. Far from every centre the Gaussians vanish, and
//! so does the correction: atoms far apart get SAD's zero coherence.
//!
//! The predicted density `P_SAD + Δ̂` is then made idempotent: its natural
//! orbitals (eigenvectors of `Xᵀ S P S X`) are ordered by occupation and
//! the `n_occ` most occupied are filled, one electron per spin each, so the
//! start is a determinant with the exact electron count and the never-worse
//! check of [`qemicore_scf::guess::provider`] sees no occupation outside
//! `[0, 1]`. The charge of an ion enters here and nowhere else: SAD
//! carries the neutral atoms' electrons, the model corrects it as it would
//! a neutral molecule's, and the fill takes the ion's count.
//!
//! **Open shells.** The same machinery fits a second set of groups to the
//! spin density `M = P_α − P_β` of the UHF records, on every record (a
//! closed shell's is zero, which is what tells the fit that a saturated
//! atom carries no spin). The start is two determinants: the `n_α` most
//! occupied natural orbitals of `P_SAD + Δ̂ + M̂` and the `n_β` most
//! occupied of `P_SAD + Δ̂ − M̂`. No change to `qemicore-scf` was needed:
//! [`Guess`] already carries both spins, and the unrestricted driver takes
//! them.
//!
//! Rotation and relabelling: every component is defined in a frame built
//! from the bond vector alone, and rebuilt in the same frame, so the
//! prediction turns with the molecule and does not depend on the atoms'
//! order beyond the ordering the basis itself has. The unit tests hold the
//! decomposition to the engine's own integrals — the overlap between two
//! atoms is exactly cylindrical, and what one nucleus induces on another
//! atom's block of the core Hamiltonian is exactly the coupled tensors —
//! in Cartesian-d and pure-d bases alike.
//!
//! # Refusals (the envelope)
//!
//! A molecule is in one of three classes ([`Class`]): neutral closed shell,
//! closed-shell ion, neutral open shell; a charged open shell is in none.
//! The provider answers only for a class its benchmark admitted in the
//! basis ([`admissions`], the rule below), and then only inside what the
//! class's records cover: its elements, its charges (−1 to +1 for the
//! ions), its multiplicities; no element pair the density's records never
//! saw closer than [`BONDED`] bohr; no pair closer than its training
//! minimum by more than [`COMPRESSION`] bohr. Each refusal is the
//! default's cue: SAD runs.
//!
//! # Training and measurement
//!
//! [`train`] converges RHF or UHF from SAD with the measuring loops of
//! [`crate::training`] on the molecules of [`molecules`] at
//! [`TRAINING_SCALES`] — 82 neutral closed-shell molecules, 27 closed-shell
//! ions, 28 radicals and triplets, built by formula — stores each converged
//! `Δ` (and `M`) as a [`Record`], fits, and then measures on held-out
//! geometries (every training molecule at [`BENCHMARK_SCALES`]) and
//! held-out molecules ([`held_out_molecules`]: 16, 8 and 7 of the three
//! classes, none in training, at [`HELD_OUT_SCALES`]): Fock builds of one
//! plain DIIS loop to `‖FPS − SPF‖ < 1e-8` and the starting density's
//! error `‖(P₀ − P) S‖_F` from SAD, the generalised Wolfsberg–Helmholz and
//! core guesses, and this model.
//!
//! **The acceptance rule.** A class is admitted in a basis only if, over
//! every held-out case of that class and basis, the model's start never
//! took more Fock builds than SAD's, never failed (did not converge, or
//! converged to another state: energy beyond [`SAME_STATE`], `⟨S²⟩` beyond
//! [`SAME_SPIN`]), and took fewer on average. One case above SAD among
//! hundreds refuses the class. The admissions are stored with the
//! benchmark that decided them, and a file whose admissions are not what
//! its benchmark gives does not load.
//!
//! **What a file holds.** The records, not the weights. A record stores
//! its density as the model sees it — each atom's block whole, each atom
//! pair's cylindrical components — in units of [`QUANTUM`], with its
//! geometry to the micro-bohr; a basis keeps a content hash of the groups
//! its records give. The first use of a basis refits its groups from its
//! records and requires that hash, bit for bit
//! ([`PairDensityModel::groups`]; [`PairDensityModel::verify`] does every
//! basis, and the tests call it). Loading itself checks the file's content
//! hash and the admissions only. Measured in a release build: 0.07 s to
//! load the 3.6 MB file, then 0.06 s (STO-3G) to 0.22 s (def2-SVP) for the
//! first use of a basis; refitting all five bases and both densities at
//! load would take 1.6 s.
//!
//! # What was measured (committed weights, 2026-11-18)
//!
//! Mean Fock builds from SAD and from this model, and the held-out cases
//! with fewer / as many / more Fock builds than SAD's and those that
//! failed, without rounding them up (`models/README.md` has the table by
//! held-out geometries and molecules, with GWH, core and the starting
//! errors):
//!
//! | basis | class | cases | SAD | v3 | fewer/equal/more/failed | envelope |
//! |---|---|---|---|---|---|---|
//! | STO-3G | neutral closed shell | 278 | 10.71 | **9.59** | 232/46/0/0 | admitted |
//! | STO-3G | closed-shell ions | 97 | 9.33 | 8.37 | 81/15/1/0 | refused |
//! | STO-3G | neutral open shell | 91 | 13.87 | 14.16 | 67/17/6/1 | refused |
//! | 6-31G | neutral closed shell | 278 | 12.74 | **11.74** | 236/42/0/0 | admitted |
//! | 6-31G | closed-shell ions | 97 | 11.78 | **10.78** | 84/13/0/0 | admitted |
//! | 6-31G | neutral open shell | 93 | 17.35 | 16.13 | 77/12/4/0 | refused |
//! | 6-31G* | neutral closed shell | 278 | 13.62 | **12.48** | 243/35/0/0 | admitted |
//! | 6-31G* | closed-shell ions | 97 | 12.46 | **11.42** | 87/10/0/0 | admitted |
//! | 6-31G* | neutral open shell | 94 | 18.23 | 16.96 | 80/12/1/1 | refused |
//! | def2-SVP | neutral closed shell | 278 | 13.69 | 12.53 | 245/32/1/0 | refused |
//! | def2-SVP | closed-shell ions | 97 | 12.63 | **11.61** | 81/16/0/0 | admitted |
//! | def2-SVP | neutral open shell | 92 | 18.13 | 16.99 | 79/10/3/0 | refused |
//! | cc-pVDZ | neutral closed shell | 278 | 13.68 | **12.41** | 252/26/0/0 | admitted |
//! | cc-pVDZ | closed-shell ions | 97 | 12.57 | **11.49** | 85/12/0/0 | admitted |
//! | cc-pVDZ | neutral open shell | 93 | 18.20 | 16.90 | 77/13/3/0 | refused |
//!
//! Eight of the fifteen combinations are admitted. Where it is admitted
//! the model takes 8–10% fewer Fock builds than SAD (10.4% in STO-3G), on
//! no held-out case more, and every converged energy is SAD's; its
//! starting error is a third to a seventh of SAD's, the held-out molecules
//! at the larger end. That is a measured benefit, and far from the 2–3×
//! the design allows a guess.
//!
//! What was refused, and by how much:
//!
//! - **Closed-shell ions in STO-3G**: one case of 97 (`N3-` at 1.05, ten
//!   Fock builds against nine).
//! - **Neutral closed shells in def2-SVP**: one case of 278 (the held-out
//!   `CH2F2` at 1.00, fifteen against fourteen). The provider therefore
//!   answers for ions and not for neutral molecules in that basis, which is
//!   what the rule says and not what anyone would design.
//! - **Open shells in every basis**: one to six cases above SAD per basis,
//!   and two starts that did not converge (`NF` triplet at 1.18 in STO-3G;
//!   `CN` at 1.05 in 6-31G*, where SAD itself took the loop's last
//!   iteration). No start converged to another UHF solution. On average the
//!   start is better than SAD's in four bases (6–7% fewer Fock builds) and
//!   worse in STO-3G. The spin-density model and the unrestricted start
//!   are built, tested and stored; the envelope refuses them.
//!
//! The measuring loop did not converge from SAD for a few radicals at a
//! few scalings (`CN`, `BO`, `NO2`, `NF`, `HCO`, `NO`, `HO2`, `ClO`,
//! `H2CN`: two to four training records and three to six benchmark cases
//! per basis); they gave no record and no comparison, and each basis lists
//! them ([`BasisModel::skipped`]), with the one benchmark case outside the
//! records' cover (triplet `O2` at 0.95). Every closed-shell molecule
//! converged in every basis.
//!
//! # Choices made on the benchmark
//!
//! The figures above do not hold out from three choices, each made by
//! looking at this benchmark:
//!
//! - **The idempotent final step**, kept from version 2, which chose it
//!   over a scaled-occupation step on its own benchmark.
//! - **One model for neutral molecules and ions, fitted on both**
//!   ([`Rule::density`]). Four candidates were measured in STO-3G and
//!   6-31G before the last changes to how records are stored (their
//!   figures are therefore not the table's): fitting the density on the
//!   neutral records alone admitted neutral STO-3G only; on neutral and
//!   open-shell records, the neutral class in both bases and the ions in
//!   neither; on all three classes, neutral STO-3G only; on neutral and
//!   ion records, the neutral class in both bases and the ions in 6-31G.
//!   The last was taken. No charge-dependent term was tried: the simpler
//!   model passed.
//! - **The spin-density start for open shells** ([`Rule::spin`]), over
//!   filling the natural orbitals of the spin-summed prediction (`n_β`
//!   doubly, the next `n_α − n_β` singly), measured the same way in the
//!   same two bases: 68/16/6/1 and 78/10/5/0 (fewer/equal/more/failed)
//!   against 64/19/8/0 and 74/13/5/1. Neither passes.
//!
//! Each of these verdicts turns on single cases, so a different choice
//! would have moved single entries of the table, not its shape.
//!
//! # What is not here
//!
//! - **A refusal of stretched bonds.** The envelope checks each element
//!   pair's distance against its training range, and water at twice its
//!   bond lengths is inside that range (O–H distances that long occur as
//!   non-bonded pairs in training): it is kept. The never-worse check and
//!   the SCF's rerun from the default start are what stand behind it.
//! - **Three-body terms.** Each block depends on one pair's distance (and,
//!   on an atom, on a sum of pairs). The anisotropy a third atom adds
//!   across a bond, and how a bond's coherence depends on its neighbours,
//!   are not learned.
//! - **Every element pair.** Sixty-seven of the pairs of fifteen elements
//!   were seen; a molecule with another pair closer than [`BONDED`] bohr is
//!   refused. Transition metals, noble gases and anything past chlorine
//!   are outside the training set.
//! - **Charged open shells, charges beyond ±1, multiplicities above
//!   three, bases other than the five.** Refused; SAD runs.
//! - **A conformal interval.** The model is a point prediction behind a
//!   range envelope; the never-worse check and the SCF's rerun from the
//!   default start are what bound its harm.
//! - **A benchmark of retrained weights at retraining.** A model the
//!   flywheel retrains keeps its base's admissions until
//!   `qemicore train --benchmark` measures its own.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::model_card::ModelCard;
use qemicore_common::provenance::record::{ProviderIdentity, ProviderKind, Recorded};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Occupation, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::{Prepared, prepare};
use qemicore_scf::guess::provider::{self, Guess, GuessInputs, InitialGuessProvider};
use qemicore_scf::guess::{InitialGuess, initial_density, sad};
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use crate::model::{self, CardText};
use crate::training::{iterate, iterate_spin};

mod angular;
mod molecules;

pub use molecules::{held_out_molecules, molecules};

/// Schema of the weights file.
pub const SCHEMA: &str = "qemicore.ai.pair-density/2";
/// Schema of the version-2 file, which this build does not read.
pub const SCHEMA_V2: &str = "qemicore.ai.pair-density/1";
/// Provider id.
pub const PROVIDER_ID: &str = "qemicore.ai.guess.pair-density";
/// Version of the committed weights.
pub const VERSION: &str = "v3";
/// Bases a model is trained for, as the basis library spells them.
pub const BASES: [&str; 5] = ["STO-3G", "6-31G", "6-31G*", "def2-SVP", "cc-pVDZ"];
/// The noise-to-prior ratios cross-validation chooses among.
pub const RIDGES: [f64; 7] = [1e-4, 1e-2, 1e-1, 1.0, 3.0, 10.0, 100.0];
/// First radial centre, bohr.
pub const FIRST_CENTRE: f64 = 1.0;
/// Spacing of the radial centres, bohr.
pub const SPACING: f64 = 0.4;
/// Number of radial centres.
pub const CENTRES: usize = 24;
/// Width of each radial Gaussian, bohr.
pub const WIDTH: f64 = 0.4;
/// Beyond this distance from its centre a radial Gaussian is zero, bohr
/// (six widths, where it has fallen to `e⁻¹⁸`).
pub const REACH: f64 = 2.4;
/// An element pair the training set never saw is refused closer than this,
/// bohr.
pub const BONDED: f64 = 4.0;
/// How far below its training minimum a pair's distance may fall, bohr.
pub const COMPRESSION: f64 = 0.15;
/// Bond-length scalings the training molecules are generated at.
pub const TRAINING_SCALES: [f64; 4] = [0.90, 1.00, 1.10, 1.25];
/// Bond-length scalings of the held-out geometries.
pub const BENCHMARK_SCALES: [f64; 3] = [0.95, 1.05, 1.18];
/// Scalings of the held-out molecules.
pub const HELD_OUT_SCALES: [f64; 2] = [1.00, 1.10];
/// The unit a record stores density elements in, electrons.
pub const QUANTUM: f64 = 1e-3;
/// Two starts converged to one state when their energies agree within
/// this, Hartree.
pub const SAME_STATE: f64 = 1e-7;
/// And, for an open shell, when their `⟨S²⟩` agree within this.
pub const SAME_SPIN: f64 = 1e-4;

/// The committed weights.
pub const COMMITTED: &str = include_str!("../models/pair-density.json");

/// The model identifier of a version.
#[must_use]
pub fn model_id(version: &str) -> String {
    format!("{PROVIDER_ID}/{version}")
}

/// What a molecule is to the model, by charge and multiplicity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    /// A neutral closed-shell molecule.
    Neutral,
    /// A closed-shell ion.
    Ion,
    /// A neutral open-shell molecule.
    Open,
}

impl Class {
    /// Every class.
    pub const ALL: [Self; 3] = [Self::Neutral, Self::Ion, Self::Open];

    /// The class of a charge and multiplicity; `None` for a charged open
    /// shell, which no class holds.
    #[must_use]
    pub fn of(charge: i32, multiplicity: u32) -> Option<Self> {
        match (charge, multiplicity) {
            (0, 1) => Some(Self::Neutral),
            (_, 1) => Some(Self::Ion),
            (0, _) => Some(Self::Open),
            _ => None,
        }
    }

    /// What the card calls it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Neutral => "neutral closed-shell molecules",
            Self::Ion => "closed-shell ions",
            Self::Open => "neutral open-shell molecules",
        }
    }
}

/// The radial basis every function of a distance is expanded in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Radial {
    /// Centres `μ_k`, bohr, ascending.
    pub centres: Vec<f64>,
    /// Width `s`, bohr.
    pub width: f64,
    /// Each Gaussian is zero further than this from its centre, bohr.
    pub reach: f64,
}

impl Default for Radial {
    fn default() -> Self {
        Self {
            centres: (0..CENTRES)
                .map(|k| FIRST_CENTRE + SPACING * k as f64)
                .collect(),
            width: WIDTH,
            reach: REACH,
        }
    }
}

impl Radial {
    /// `φ_k(r)` for every centre.
    #[must_use]
    pub fn features(&self, r: f64) -> Vec<f64> {
        let two_s2 = 2.0 * self.width * self.width;
        self.centres
            .iter()
            .map(|mu| {
                if (r - mu).abs() > self.reach {
                    0.0
                } else {
                    (-(r - mu) * (r - mu) / two_s2).exp()
                }
            })
            .collect()
    }

    /// The centres within reach of `r` as their first index and values.
    fn window(&self, r: f64) -> (usize, Vec<f64>) {
        let all = self.features(r);
        let first = all.iter().position(|v| *v != 0.0).unwrap_or(all.len());
        let last = all.iter().rposition(|v| *v != 0.0).map_or(first, |i| i + 1);
        (first, all[first..last].to_vec())
    }
}

/// One converged molecule: what the fit is repeated from.
///
/// The density is stored as the model sees it, in units of [`QUANTUM`]:
/// each atom's own block whole, and each atom pair's block as its
/// cylindrical components. What the model cannot represent of a pair's
/// block is not kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// Unique name: `molecule@scale` for the engine's own data, the run id
    /// for a run read from a store.
    pub id: String,
    /// Where it came from: `engine` (not written to the file) or `store`.
    #[serde(default = "engine", skip_serializing_if = "is_engine")]
    pub source: String,
    /// The basis, as [`BASES`] spells it.
    pub basis: String,
    /// Atomic numbers.
    pub elements: Vec<u32>,
    /// Positions, bohr, `x, y, z` per atom.
    pub positions: Vec<[f64; 3]>,
    /// Charge; zero is not written to the file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub charge: i32,
    /// Spin multiplicity; one is not written to the file.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub multiplicity: u32,
    /// The converged RHF (closed shell) or UHF energy, Hartree to nine
    /// decimals.
    pub energy: f64,
    /// `P_α + P_β − P_SAD` on each atom: packed upper triangles, atom by
    /// atom.
    pub atoms: Vec<i32>,
    /// `P_α + P_β − P_SAD` between atoms: the cylindrical components
    /// `m = 0, 1, …` of each pair of shell parts, in the model's order.
    pub pairs: Vec<i32>,
    /// `P_α − P_β` on each atom; empty, and not written, for a closed
    /// shell.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin_atoms: Vec<i32>,
    /// `P_α − P_β` between atoms; empty, and not written, for a closed
    /// shell.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin_pairs: Vec<i32>,
}

fn engine() -> String {
    "engine".to_owned()
}

fn is_engine(source: &str) -> bool {
    source == "engine"
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's skip_serializing_if calls"
)]
fn is_zero(charge: &i32) -> bool {
    *charge == 0
}

fn one() -> u32 {
    1
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's skip_serializing_if calls"
)]
fn is_one(multiplicity: &u32) -> bool {
    *multiplicity == 1
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's skip_serializing_if calls"
)]
fn is_same(shift: &f64) -> bool {
    *shift == 0.0
}

impl Record {
    /// The molecule.
    ///
    /// # Errors
    /// An element the periodic table does not hold, or an inconsistent
    /// electron count.
    pub fn molecule(&self) -> Result<Molecule> {
        if self.elements.len() != self.positions.len() {
            return Err(model::invalid(
                "pair_density.record",
                format!("{}: elements and positions differ in length", self.id),
            ));
        }
        let atoms = self
            .elements
            .iter()
            .zip(&self.positions)
            .map(|(&z, p)| qemicore_mol::Atom {
                z,
                position: Point::bohr(p[0], p[1], p[2]),
            })
            .collect();
        Molecule::new(atoms, self.charge, self.multiplicity)
    }

    /// Its class.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a charged open shell.
    pub fn class(&self) -> Result<Class> {
        Class::of(self.charge, self.multiplicity).ok_or_else(|| {
            model::invalid(
                "pair_density.record",
                format!("{}: a charged open shell is in no class", self.id),
            )
        })
    }
}

/// One fitted group: a component of a pair of shell parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    /// `off:Z.part-Z.part:m<m>` or `on:Z.part.part:L<L>`; a part is a
    /// shell's index on its atom, with `r<λ>` appended for a Cartesian
    /// shell's lower part.
    pub key: String,
    /// Whether the weights begin with a constant.
    pub constant: bool,
    /// For a group on one atom, the neighbouring elements, one radial block
    /// each in this order; empty for a group between atoms (one block).
    pub neighbours: Vec<u32>,
    /// The weights.
    pub weights: Vec<f64>,
    /// How many blocks fitted it.
    pub observations: usize,
}

/// The distances an element pair was seen at in training.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairRange {
    /// The two atomic numbers, smaller first.
    pub elements: [u32; 2],
    /// Shortest distance, bohr.
    pub min: f64,
    /// Longest distance, bohr.
    pub max: f64,
}

/// What the records of one class cover.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassRange {
    /// The class.
    pub class: Class,
    /// Its records.
    pub records: usize,
    /// Atomic numbers in them.
    pub elements: Vec<u32>,
    /// Least and greatest charge.
    pub charges: [i32; 2],
    /// Multiplicities.
    pub multiplicities: Vec<u32>,
}

/// Whether the envelope admits a class in a basis, and the measurement
/// that decided it ([`admissions`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Admission {
    /// The class.
    pub class: Class,
    /// Admitted: no held-out case took more Fock builds than SAD's or
    /// failed, and the mean is below SAD's.
    pub admitted: bool,
    /// Held-out cases measured.
    pub cases: usize,
    /// Cases with fewer Fock builds than SAD's.
    pub fewer: usize,
    /// Cases with as many.
    pub equal: usize,
    /// Cases with more.
    pub more: usize,
    /// Cases whose start did not converge, or converged to another state
    /// than SAD's.
    pub failed: usize,
    /// Mean Fock builds from SAD over the cases that did not fail.
    pub sad: f64,
    /// Mean Fock builds from the model over the same cases.
    pub learned: f64,
}

/// One start of one held-out molecule, through the measuring loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Start {
    /// `sad`, `gwh`, `core` or `learned:<version>` of the model measured.
    pub guess: String,
    /// Fock builds to convergence; `None` when the loop did not converge.
    pub iterations: Option<u32>,
    /// `‖(P₀ − P) S‖_F` of the spin-summed density against the one
    /// converged from SAD, to six decimals.
    pub error: f64,
    /// The converged energy less the one converged from SAD
    /// ([`Comparison::energy`]), Hartree to nine decimals. Zero — the same
    /// state, and what a loop that did not converge carries — is not
    /// written to the file.
    #[serde(default, skip_serializing_if = "is_same")]
    pub shift: f64,
    /// `⟨S²⟩` of the converged determinant to six decimals, for an open
    /// shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_squared: Option<f64>,
}

/// The starts of one held-out molecule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    /// Molecule and scaling.
    pub id: String,
    /// Its class.
    pub class: Class,
    /// `geometry` (a training molecule at another scaling) or `molecule`
    /// (a molecule not in training).
    pub held_out: String,
    /// The energy converged from SAD, Hartree to nine decimals.
    pub energy: f64,
    /// Every start measured.
    pub starts: Vec<Start>,
}

/// One molecule the model should refuse, and whether it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// What was probed.
    pub id: String,
    /// Whether it was refused.
    pub refused: bool,
    /// The refusal, or empty.
    pub reason: String,
}

/// One candidate `λ` and its cross-validated error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validation {
    /// The candidate.
    pub ridge: f64,
    /// The summed squared error of the held-out families' predicted
    /// components ([`cross_validate`]).
    pub error: f64,
}

/// A molecule that gave no record or no comparison, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skipped {
    /// Molecule and scaling.
    pub id: String,
    /// The reason.
    pub reason: String,
}

/// One basis's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasisModel {
    /// The basis, as [`BASES`] spells it.
    pub basis: String,
    /// The noise-to-prior ratio `λ` of the density fits.
    pub ridge: f64,
    /// Leave-one-family-out cross-validation of `λ` over [`RIDGES`]; empty
    /// when `λ` was inherited (a locally retrained model keeps its base's).
    pub validation: Vec<Validation>,
    /// `λ` of the spin-density fits.
    pub spin_ridge: f64,
    /// Its cross-validation, over the open-shell families; empty when
    /// inherited or when no spin density is fitted.
    pub spin_validation: Vec<Validation>,
    /// The records fitted, in id order.
    pub records: Vec<Record>,
    /// Content hash of the fitted density groups (every key, layout and
    /// weight bit). The file keeps the records and this, not the weights:
    /// the first use of the basis refits the groups from the records and
    /// requires the same hash ([`PairDensityModel::groups`]).
    pub weights: String,
    /// Content hash of the fitted spin-density groups; empty when none is
    /// fitted.
    pub spin_weights: String,
    /// The density groups, fitted and checked on first use.
    #[serde(skip)]
    density: OnceLock<std::result::Result<Vec<Group>, String>>,
    /// The spin-density groups, likewise.
    #[serde(skip)]
    spin: OnceLock<std::result::Result<Vec<Group>, String>>,
    /// Distances seen per element pair.
    pub pairs: Vec<PairRange>,
    /// What each class's records cover.
    pub ranges: Vec<ClassRange>,
    /// Which classes the envelope admits; a class not listed is refused.
    pub admissions: Vec<Admission>,
    /// Held-out comparisons; empty when none was run for these weights.
    pub benchmark: Vec<Comparison>,
    /// Out-of-distribution probes; empty when none was run.
    pub probes: Vec<Probe>,
    /// Training molecules whose reference loop did not converge, and
    /// held-out cases that could not be measured.
    pub skipped: Vec<Skipped>,
}

/// Where the training data came from beyond the engine's own set: what the
/// flywheel read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Content hash of the store's finished runs ([`crate::flywheel`]).
    pub store_hash: String,
    /// Finished runs in the store, after deduplication by run id.
    pub runs: usize,
    /// Runs that gave a record.
    pub used: usize,
}

/// What the fit is told beyond the records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    /// The classes whose records fit the density groups.
    pub density: Vec<Class>,
    /// Whether a spin density is fitted (on every record; a closed shell's
    /// is zero) and the open-shell start built from it. Without it the
    /// open-shell start fills the natural orbitals of the spin-summed
    /// density, `n_β` doubly and the next `n_α − n_β` singly.
    pub spin: bool,
}

impl Default for Rule {
    /// The committed model's rule: one density model for neutral
    /// closed-shell molecules and closed-shell ions, fitted on both, and a
    /// spin density for the open-shell start.
    fn default() -> Self {
        Self {
            density: vec![Class::Neutral, Class::Ion],
            spin: true,
        }
    }
}

/// The weights file's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairDensityModel {
    /// [`model_id`] of the version.
    pub implementation: String,
    /// The version, as the provider's identity carries it and a job names
    /// it (`learned:<version>`).
    pub version: String,
    /// The radial basis.
    pub radial: Radial,
    /// What the fit is told beyond the records.
    pub rule: Rule,
    /// Atomic numbers in the training set.
    pub elements: Vec<u32>,
    /// One model per basis.
    pub bases: Vec<BasisModel>,
    /// Local data the model was retrained on; absent for the committed
    /// weights.
    pub provenance: Option<Provenance>,
}

/// The learned guess as an [`InitialGuessProvider`].
#[derive(Debug, Clone)]
pub struct PairDensityGuess {
    identity: ProviderIdentity,
    card: ModelCard,
    model: PairDensityModel,
}

// ---------------------------------------------------------------- geometry

/// One irreducible part of one shell of one atom.
#[derive(Debug, Clone)]
struct SitePart {
    /// The shell's index on its atom, and `r<λ>` for a lower part.
    label: String,
    /// Shell index and part index: the order parts are compared in.
    rank: (usize, usize),
    lam: usize,
    /// First function of the shell, and its function count.
    offset: usize,
    n: usize,
    /// The shell's kind and the part's place in it.
    kind: usize,
    part: usize,
}

#[derive(Debug, Clone)]
struct Site {
    z: u32,
    position: [f64; 3],
    /// First function of the atom, and its function count.
    first: usize,
    functions: usize,
    parts: Vec<SitePart>,
}

/// One atom seen from another: the radial features of their distance, and
/// the harmonics of the frame along the vector between them, per `λ`.
#[derive(Debug, Clone)]
struct Bond {
    feature: usize,
    rotations: Vec<Vec<f64>>,
}

/// One block between two atoms: the part that comes first, and the second.
#[derive(Debug, Clone, Copy)]
struct OffBlock {
    a: usize,
    p: usize,
    b: usize,
    q: usize,
}

/// What a molecule in a basis looks like to the model.
struct Geometry {
    sites: Vec<Site>,
    kinds: Vec<Vec<angular::Part>>,
    /// `bonds[a * n + b]`: `b` seen from `a`.
    bonds: Vec<Option<Bond>>,
    features: Vec<(usize, Vec<f64>)>,
    couplings: BTreeMap<(usize, usize), Vec<(usize, Vec<f64>)>>,
    functions: usize,
}

impl Geometry {
    fn new(radial: &Radial, basis: &BasisSet, mol: &Molecule) -> Self {
        let offsets = basis.shell_offsets();
        let top = basis.shells.iter().map(|s| s.l).max().unwrap_or(0);
        let harmonics: BTreeMap<u32, angular::Harmonics> =
            (0..=top).map(|l| (l, angular::Harmonics::new(l))).collect();
        let mut kind_of: BTreeMap<(u32, bool), usize> = BTreeMap::new();
        let mut kinds = Vec::new();
        let mut sites: Vec<Site> = mol
            .atoms
            .iter()
            .map(|a| Site {
                z: a.z,
                position: [a.position.x, a.position.y, a.position.z],
                first: usize::MAX,
                functions: 0,
                parts: Vec::new(),
            })
            .collect();
        let mut shells_on = vec![0_usize; sites.len()];
        for (index, shell) in basis.shells.iter().enumerate() {
            // Below d the two conventions are the same functions.
            let pure = shell.pure && shell.l > 1;
            let kind = *kind_of.entry((shell.l, pure)).or_insert_with(|| {
                kinds.push(angular::parts(shell.l, pure, &harmonics));
                kinds.len() - 1
            });
            let site = &mut sites[shell.atom];
            let k = shells_on[shell.atom];
            shells_on[shell.atom] += 1;
            site.first = site.first.min(offsets[index]);
            site.functions += shell.size();
            for (part, found) in kinds[kind].iter().enumerate() {
                site.parts.push(SitePart {
                    label: if part == 0 {
                        k.to_string()
                    } else {
                        format!("{k}r{}", found.lam)
                    },
                    rank: (k, part),
                    lam: found.lam,
                    offset: offsets[index],
                    n: shell.size(),
                    kind,
                    part,
                });
            }
        }
        let n = sites.len();
        let mut bonds: Vec<Option<Bond>> = vec![None; n * n];
        let mut features = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let (pa, pb) = (sites[a].position, sites[b].position);
                let r = distance(pa, pb);
                let e = [
                    (pb[0] - pa[0]) / r,
                    (pb[1] - pa[1]) / r,
                    (pb[2] - pa[2]) / r,
                ];
                features.push(radial.window(r));
                let feature = features.len() - 1;
                for (from, to, sign) in [(a, b, 1.0), (b, a, -1.0)] {
                    let frame = angular::frame([sign * e[0], sign * e[1], sign * e[2]]);
                    bonds[from * n + to] = Some(Bond {
                        feature,
                        rotations: (0..=top).map(|l| harmonics[&l].rotation(&frame)).collect(),
                    });
                }
            }
        }
        let mut couplings = BTreeMap::new();
        for l1 in 0..=top as usize {
            for l2 in 0..=top as usize {
                couplings.insert((l1, l2), angular::coupling(l1, l2));
            }
        }
        Self {
            sites,
            kinds,
            bonds,
            features,
            couplings,
            functions: basis.n_functions(),
        }
    }

    fn part(&self, p: &SitePart) -> &angular::Part {
        &self.kinds[p.kind][p.part]
    }

    /// `b` seen from `a`.
    fn bond(&self, a: usize, b: usize) -> &Bond {
        self.bonds[a * self.sites.len() + b]
            .as_ref()
            .unwrap_or_else(|| unreachable!("a bond between two different atoms"))
    }

    /// Every block between atoms, in the model's order: atom pairs in atom
    /// order, the parts of each. The part with the smaller `(Z, shell,
    /// part)` comes first; a tie keeps the atom order, and is a symmetric
    /// block.
    fn off_blocks(&self) -> Vec<OffBlock> {
        let mut out = Vec::new();
        for (a, sa) in self.sites.iter().enumerate() {
            for (b, sb) in self.sites.iter().enumerate().skip(a + 1) {
                for (p, pa) in sa.parts.iter().enumerate() {
                    for (q, pb) in sb.parts.iter().enumerate() {
                        if (sb.z, pb.rank) < (sa.z, pa.rank) {
                            out.push(OffBlock {
                                a: b,
                                p: q,
                                b: a,
                                q: p,
                            });
                        } else {
                            out.push(OffBlock { a, p, b, q });
                        }
                    }
                }
            }
        }
        out
    }

    /// The cylindrical tensors `m = 0 …` of parts `λ₁` (on `a`) and `λ₂`
    /// about the direction from `a` to `b`.
    fn axials(&self, a: usize, b: usize, lam1: usize, lam2: usize) -> Vec<Vec<f64>> {
        let bond = self.bond(a, b);
        (0..=lam1.min(lam2))
            .map(|m| angular::axial(&bond.rotations[lam1], lam1, &bond.rotations[lam2], lam2, m))
            .collect()
    }

    /// For parts `λ₁`, `λ₂` on atom `a` and each `L > 0` they couple to:
    /// the tensor each other atom induces, in atom order.
    fn induced(&self, a: usize, lam1: usize, lam2: usize) -> Vec<(usize, Vec<Vec<f64>>)> {
        let coupling = &self.couplings[&(lam1, lam2)];
        let mut out: Vec<(usize, Vec<Vec<f64>>)> = coupling
            .iter()
            .filter(|(big, _)| *big > 0)
            .map(|(big, _)| (*big, Vec::new()))
            .collect();
        if out.is_empty() {
            return out;
        }
        for b in (0..self.sites.len()).filter(|b| *b != a) {
            let axials = self.axials(a, b, lam1, lam2);
            for ((_, tensors), (_, coefficients)) in out
                .iter_mut()
                .zip(coupling.iter().filter(|(big, _)| *big > 0))
            {
                let mut tensor = vec![0.0; axials[0].len()];
                for (axial, c) in axials.iter().zip(coefficients) {
                    for (t, x) in tensor.iter_mut().zip(axial) {
                        *t += c * x;
                    }
                }
                tensors.push(tensor);
            }
        }
        out
    }

    /// The block of parts `p` (rows, functions from `row`) and `q` of a
    /// matrix read through `at`, over the parts' harmonics.
    fn block(
        &self,
        at: &dyn Fn(usize, usize) -> f64,
        p: &SitePart,
        row: usize,
        q: &SitePart,
        col: usize,
    ) -> Vec<f64> {
        let (tp, tq) = (self.part(p), self.part(q));
        let (n1, n2) = (2 * p.lam + 1, 2 * q.lam + 1);
        let mut half = vec![0.0; n1 * q.n];
        for a in 0..n1 {
            for i in 0..p.n {
                let c = tp.to[a * p.n + i];
                if c == 0.0 {
                    continue;
                }
                for j in 0..q.n {
                    half[a * q.n + j] += c * at(row + i, col + j);
                }
            }
        }
        let mut out = vec![0.0; n1 * n2];
        for a in 0..n1 {
            for b in 0..n2 {
                let mut acc = 0.0;
                for j in 0..q.n {
                    acc += half[a * q.n + j] * tq.to[b * q.n + j];
                }
                out[a * n2 + b] = acc;
            }
        }
        out
    }

    /// Add a block over the parts' harmonics to `matrix`, and its transpose
    /// when `mirror`.
    fn deposit(
        &self,
        matrix: &mut Matrix<f64>,
        p: &SitePart,
        q: &SitePart,
        block: &[f64],
        mirror: bool,
    ) {
        let (tp, tq) = (self.part(p), self.part(q));
        let (n1, n2) = (2 * p.lam + 1, 2 * q.lam + 1);
        let mut half = vec![0.0; n1 * q.n];
        for a in 0..n1 {
            for b in 0..n2 {
                let c = block[a * n2 + b];
                if c == 0.0 {
                    continue;
                }
                for j in 0..q.n {
                    half[a * q.n + j] += c * tq.back[b * q.n + j];
                }
            }
        }
        for i in 0..p.n {
            for j in 0..q.n {
                let mut acc = 0.0;
                for a in 0..n1 {
                    acc += tp.back[a * p.n + i] * half[a * q.n + j];
                }
                let (r, c) = (p.offset + i, q.offset + j);
                matrix.set(r, c, matrix.get(r, c) + acc);
                if mirror {
                    matrix.set(c, r, matrix.get(c, r) + acc);
                }
            }
        }
    }

    /// A symmetric matrix as the model sees it: each atom's block packed,
    /// and the cylindrical components of each block between atoms.
    fn components(&self, matrix: &Matrix<f64>) -> (Vec<f64>, Vec<f64>) {
        let mut atoms = Vec::new();
        for site in &self.sites {
            for i in 0..site.functions {
                for j in i..site.functions {
                    let (r, c) = (site.first + i, site.first + j);
                    atoms.push(0.5 * (matrix.get(r, c) + matrix.get(c, r)));
                }
            }
        }
        let at = |i: usize, j: usize| matrix.get(i, j);
        let mut pairs = Vec::new();
        for block in self.off_blocks() {
            let (p, q) = (
                &self.sites[block.a].parts[block.p],
                &self.sites[block.b].parts[block.q],
            );
            let values = self.block(&at, p, p.offset, q, q.offset);
            for (m, axial) in self
                .axials(block.a, block.b, p.lam, q.lam)
                .iter()
                .enumerate()
            {
                let dot = values
                    .iter()
                    .zip(axial)
                    .fold(0.0, |acc, (v, x)| acc + v * x);
                pairs.push(if m == 0 { dot } else { 0.5 * dot });
            }
        }
        (atoms, pairs)
    }

    /// How many numbers [`Geometry::components`] gives.
    fn sizes(&self) -> (usize, usize) {
        let atoms = self
            .sites
            .iter()
            .map(|s| s.functions * (s.functions + 1) / 2)
            .sum();
        let pairs = self
            .off_blocks()
            .iter()
            .map(|b| {
                self.sites[b.a].parts[b.p]
                    .lam
                    .min(self.sites[b.b].parts[b.q].lam)
                    + 1
            })
            .sum();
        (atoms, pairs)
    }
}

fn off_key(g: &Geometry, block: OffBlock, m: usize) -> String {
    let (a, b) = (&g.sites[block.a], &g.sites[block.b]);
    format!(
        "off:{}.{}-{}.{}:m{m}",
        a.z, a.parts[block.p].label, b.z, b.parts[block.q].label
    )
}

fn on_key(z: u32, p: &SitePart, q: &SitePart, big: usize) -> String {
    format!("on:{z}.{}.{}:L{big}", p.label, q.label)
}

// ------------------------------------------------------------ observations

/// The observations one block gives one group, reduced to what the normal
/// equations need. Each term is a neighbour's radial function times a
/// tensor; `gram` holds the tensors' inner products and `rhs` each tensor's
/// with the target block, for the density and for the spin density.
#[derive(Debug, Clone)]
struct Batch {
    /// Neighbouring element (zero between atoms) and radial feature.
    terms: Vec<(u32, usize)>,
    gram: Vec<f64>,
    rhs: [Vec<f64>; 2],
    /// For an `L = 0` block, whose tensor is the unit matrix: the mean of
    /// the target's diagonal, the constant's observation.
    constant: Option<[f64; 2]>,
}

/// One record's observations, in the model's block order.
struct Design {
    features: Vec<(usize, Vec<f64>)>,
    batches: Vec<(String, Batch)>,
}

/// The unpacked on-atom blocks of a record, for reading by function index.
fn unpack(g: &Geometry, packed: &[f64]) -> Matrix<f64> {
    let mut out = Matrix::zeros(g.functions, g.functions);
    let mut k = 0;
    for site in &g.sites {
        for i in 0..site.functions {
            for j in i..site.functions {
                let (r, c) = (site.first + i, site.first + j);
                out.set(r, c, packed[k]);
                out.set(c, r, packed[k]);
                k += 1;
            }
        }
    }
    out
}

/// Every observation of a molecule whose density is `atoms`/`pairs` and
/// whose spin density is `spin` (zero when absent), as
/// [`Geometry::components`] orders them.
fn design(g: &Geometry, density: (&[f64], &[f64]), spin: Option<(&[f64], &[f64])>) -> Design {
    let mut batches = Vec::new();
    let on = [
        unpack(g, density.0),
        spin.map_or_else(
            || Matrix::zeros(g.functions, g.functions),
            |s| unpack(g, s.0),
        ),
    ];
    // On one atom.
    for (ai, a) in g.sites.iter().enumerate() {
        let terms: Vec<(u32, usize)> = (0..g.sites.len())
            .filter(|b| *b != ai)
            .map(|b| (g.sites[b].z, g.bond(ai, b).feature))
            .collect();
        let nt = terms.len();
        let mut cache: BTreeMap<(usize, usize), Vec<(usize, Vec<Vec<f64>>)>> = BTreeMap::new();
        for (x, p) in a.parts.iter().enumerate() {
            for q in &a.parts[x..] {
                let blocks = [0, 1].map(|channel| {
                    let m = &on[channel];
                    g.block(&|i, j| m.get(i, j), p, p.offset, q, q.offset)
                });
                let n2 = 2 * q.lam + 1;
                if p.lam == q.lam {
                    let mean = blocks
                        .clone()
                        .map(|b| (0..n2).fold(0.0, |acc, i| acc + b[i * n2 + i]) / n2 as f64);
                    batches.push((
                        on_key(a.z, p, q, 0),
                        Batch {
                            terms: terms.clone(),
                            gram: vec![1.0; nt * nt],
                            rhs: mean.map(|t| vec![t; nt]),
                            constant: Some(mean),
                        },
                    ));
                }
                if nt == 0 {
                    continue;
                }
                let induced = cache
                    .entry((p.lam, q.lam))
                    .or_insert_with(|| g.induced(ai, p.lam, q.lam));
                for (big, tensors) in induced.iter() {
                    let dot =
                        |x: &[f64], y: &[f64]| x.iter().zip(y).fold(0.0, |acc, (a, b)| acc + a * b);
                    let mut gram = vec![0.0; nt * nt];
                    for t in 0..nt {
                        for u in 0..nt {
                            gram[t * nt + u] = dot(&tensors[t], &tensors[u]);
                        }
                    }
                    batches.push((
                        on_key(a.z, p, q, *big),
                        Batch {
                            terms: terms.clone(),
                            gram,
                            rhs: blocks
                                .clone()
                                .map(|b| tensors.iter().map(|t| dot(t, &b)).collect()),
                            constant: None,
                        },
                    ));
                }
            }
        }
    }
    // Between atoms.
    let mut k = 0;
    for block in g.off_blocks() {
        let feature = g.bond(block.a, block.b).feature;
        let least = g.sites[block.a].parts[block.p]
            .lam
            .min(g.sites[block.b].parts[block.q].lam);
        for m in 0..=least {
            batches.push((
                off_key(g, block, m),
                Batch {
                    terms: vec![(0, feature)],
                    gram: vec![1.0],
                    rhs: [vec![density.1[k]], vec![spin.map_or(0.0, |s| s.1[k])]],
                    constant: None,
                },
            ));
            k += 1;
        }
    }
    Design {
        features: g.features.clone(),
        batches,
    }
}

// --------------------------------------------------------------- the fit

/// Solve `A x = b` for symmetric positive-definite `A` (row-major, `n × n`,
/// lower triangle read) by Cholesky, in place, serially: each column's
/// update of the rows below it is elementwise, in one fixed order.
fn solve_spd(a: &mut [f64], b: &mut [f64], n: usize) -> Result<()> {
    let mut column = vec![0.0; n];
    for j in 0..n {
        let diag = a[j * n + j];
        if !(diag.is_finite() && diag > 0.0) {
            return Err(model::invalid(
                "pair_density.fit",
                "the normal equations are not positive definite",
            ));
        }
        let diag = diag.sqrt();
        a[j * n + j] = diag;
        for i in j + 1..n {
            a[i * n + j] /= diag;
            column[i] = a[i * n + j];
        }
        for i in j + 1..n {
            let l = column[i];
            if l == 0.0 {
                continue;
            }
            let row = &mut a[i * n + j + 1..=i * n + i];
            for (x, c) in row.iter_mut().zip(&column[j + 1..=i]) {
                *x -= l * c;
            }
        }
    }
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= a[i * n + k] * b[k];
        }
        b[i] = v / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for k in i + 1..n {
            v -= a[k * n + i] * b[k];
        }
        b[i] = v / a[i * n + i];
    }
    Ok(())
}

/// The normal equations of one group, without the ridge.
#[derive(Debug, Clone)]
struct Normal {
    constant: bool,
    neighbours: Vec<u32>,
    n: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    observations: usize,
}

impl Normal {
    fn new(k: usize, constant: bool, neighbours: Vec<u32>) -> Self {
        let n = usize::from(constant) + neighbours.len().max(1) * k;
        Self {
            constant,
            neighbours,
            n,
            a: vec![0.0; n * n],
            b: vec![0.0; n],
            observations: 0,
        }
    }

    /// Where a neighbour's radial block begins.
    fn block(&self, k: usize, z: u32) -> Option<usize> {
        let index = if self.neighbours.is_empty() {
            0
        } else {
            self.neighbours.iter().position(|&n| n == z)?
        };
        Some(usize::from(self.constant) + index * k)
    }

    fn add(&mut self, k: usize, features: &[(usize, Vec<f64>)], batch: &Batch, channel: usize) {
        let n = self.n;
        let nt = batch.terms.len();
        let places: Vec<Option<(usize, &[f64])>> = batch
            .terms
            .iter()
            .map(|&(z, f)| {
                self.block(k, z)
                    .map(|start| (start + features[f].0, features[f].1.as_slice()))
            })
            .collect();
        for t in 0..nt {
            let Some((st, ft)) = places[t] else { continue };
            let y = batch.rhs[channel][t];
            for (i, fi) in ft.iter().enumerate() {
                self.b[st + i] += y * fi;
            }
            for (u, place) in places.iter().enumerate() {
                let weight = batch.gram[t * nt + u];
                let Some((su, fu)) = *place else { continue };
                if weight == 0.0 {
                    continue;
                }
                for (i, fi) in ft.iter().enumerate() {
                    let c = weight * fi;
                    let row = &mut self.a[(st + i) * n + su..(st + i) * n + su + fu.len()];
                    for (x, f) in row.iter_mut().zip(fu) {
                        *x += c * f;
                    }
                }
            }
            if batch.constant.is_some() && self.constant {
                for (i, fi) in ft.iter().enumerate() {
                    self.a[st + i] += fi;
                    self.a[(st + i) * n] += fi;
                }
            }
        }
        if let Some(target) = batch.constant
            && self.constant
        {
            self.a[0] += 1.0;
            self.b[0] += target[channel];
        }
        self.observations += 1;
    }

    /// The ridge solution, less `other`'s observations when given.
    ///
    /// A radial centre no observation reaches has a zero row and column and
    /// so a zero weight; the solve is over the others.
    fn solve(&self, key: &str, ridge: f64, other: Option<&Self>) -> Result<Group> {
        let n = self.n;
        let at = |i: usize, j: usize| self.a[i * n + j] - other.map_or(0.0, |o| o.a[i * n + j]);
        let live: Vec<usize> = (0..n).filter(|&i| at(i, i) != 0.0).collect();
        let m = live.len();
        let mut a = vec![0.0; m * m];
        let mut b = vec![0.0; m];
        for (r, &i) in live.iter().enumerate() {
            for (c, &j) in live.iter().enumerate().take(r + 1) {
                a[r * m + c] = at(i, j);
            }
            a[r * m + r] += ridge;
            b[r] = self.b[i] - other.map_or(0.0, |o| o.b[i]);
        }
        solve_spd(&mut a, &mut b, m)?;
        let mut weights = vec![0.0; n];
        for (r, &i) in live.iter().enumerate() {
            weights[i] = b[r];
        }
        Ok(Group {
            key: key.to_owned(),
            constant: self.constant,
            neighbours: self.neighbours.clone(),
            weights,
            observations: self.observations - other.map_or(0, |o| o.observations),
        })
    }
}

type Normals = BTreeMap<String, Normal>;

/// The layout of every group the designs touch: a constant or not, and the
/// neighbouring elements.
fn layouts<'a>(
    designs: impl Iterator<Item = &'a Design>,
) -> BTreeMap<String, (bool, BTreeSet<u32>)> {
    let mut out: BTreeMap<String, (bool, BTreeSet<u32>)> = BTreeMap::new();
    for design in designs {
        for (key, batch) in &design.batches {
            // Borrowed lookup first: most keys are already there.
            if !out.contains_key(key.as_str()) {
                out.insert(key.clone(), (false, BTreeSet::new()));
            }
            let Some(entry) = out.get_mut(key.as_str()) else {
                continue;
            };
            entry.0 |= batch.constant.is_some();
            if key.starts_with("on:") {
                entry.1.extend(batch.terms.iter().map(|t| t.0));
            }
        }
    }
    out
}

fn empty_normals(k: usize, layouts: &BTreeMap<String, (bool, BTreeSet<u32>)>) -> Normals {
    layouts
        .iter()
        .map(|(key, (constant, neighbours))| {
            (
                key.clone(),
                Normal::new(k, *constant, neighbours.iter().copied().collect()),
            )
        })
        .collect()
}

fn accumulate(normals: &mut Normals, k: usize, design: &Design, channel: usize) {
    for (key, batch) in &design.batches {
        if let Some(normal) = normals.get_mut(key.as_str()) {
            normal.add(k, &design.features, batch, channel);
        }
    }
}

/// A record against its molecule: the geometry and the numbers, in
/// electrons.
struct Seen {
    class: Class,
    geometry: Geometry,
    atoms: Vec<f64>,
    pairs: Vec<f64>,
    spin: Option<(Vec<f64>, Vec<f64>)>,
}

fn seen(radial: &Radial, basis_name: &str, record: &Record) -> Result<Seen> {
    if !record.basis.eq_ignore_ascii_case(basis_name) {
        return Err(model::invalid(
            "pair_density.records",
            format!(
                "{} is a {} record, not {basis_name}",
                record.id, record.basis
            ),
        ));
    }
    let class = record.class()?;
    let mol = record.molecule()?;
    let basis = BasisSet::build(basis_name, &mol)?;
    let geometry = Geometry::new(radial, &basis, &mol);
    let sizes = geometry.sizes();
    let open = class == Class::Open;
    let spin_sizes = if open { sizes } else { (0, 0) };
    if (record.atoms.len(), record.pairs.len()) != sizes
        || (record.spin_atoms.len(), record.spin_pairs.len()) != spin_sizes
    {
        return Err(model::invalid(
            "pair_density.record",
            format!(
                "{}: its numbers do not fit its molecule in {basis_name}",
                record.id
            ),
        ));
    }
    let real = |v: &[i32]| {
        v.iter()
            .map(|&x| f64::from(x) * QUANTUM)
            .collect::<Vec<_>>()
    };
    Ok(Seen {
        class,
        atoms: real(&record.atoms),
        pairs: real(&record.pairs),
        spin: open.then(|| (real(&record.spin_atoms), real(&record.spin_pairs))),
        geometry,
    })
}

/// What a fit gives.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// The density groups, in key order.
    pub groups: Vec<Group>,
    /// The spin-density groups, in key order; empty when none is fitted.
    pub spin_groups: Vec<Group>,
    /// Distances seen per element pair, over the records the density is
    /// fitted on.
    pub pairs: Vec<PairRange>,
    /// What each class's records cover.
    pub ranges: Vec<ClassRange>,
}

/// The records of one basis, read and designed once: those of the classes
/// asked for, in record order.
struct Designed {
    /// The index of each in the records.
    index: Vec<usize>,
    seen: Vec<Seen>,
    designs: Vec<Design>,
}

fn prepared(
    ctx: &Ctx,
    radial: &Radial,
    basis_name: &str,
    records: &[Record],
    wanted: &dyn Fn(Class) -> bool,
) -> Result<Designed> {
    let mut index = Vec::new();
    let mut all = Vec::new();
    let mut designs = Vec::new();
    for (i, record) in records.iter().enumerate() {
        ctx.check_cancelled()?;
        if !wanted(record.class()?) {
            continue;
        }
        let one = seen(radial, basis_name, record)?;
        designs.push(design(
            &one.geometry,
            (&one.atoms, &one.pairs),
            one.spin.as_ref().map(|(a, p)| (a.as_slice(), p.as_slice())),
        ));
        all.push(one);
        index.push(i);
    }
    Ok(Designed {
        index,
        seen: all,
        designs,
    })
}

/// Which records a channel is fitted on: the density on the rule's
/// classes, the spin density on every record.
fn in_channel(rule: &Rule, channel: usize, class: Class) -> bool {
    channel == 1 || rule.density.contains(&class)
}

fn normals(k: usize, rule: &Rule, data: &Designed, channel: usize) -> Normals {
    let chosen = || {
        data.seen
            .iter()
            .zip(&data.designs)
            .filter(|(s, _)| in_channel(rule, channel, s.class))
            .map(|(_, d)| d)
    };
    let mut out = empty_normals(k, &layouts(chosen()));
    for design in chosen() {
        accumulate(&mut out, k, design, channel);
    }
    out
}

fn solve_all(ctx: &Ctx, normals: &Normals, ridge: f64) -> Result<Vec<Group>> {
    let mut groups = Vec::with_capacity(normals.len());
    for (key, normal) in normals {
        ctx.check_cancelled()?;
        groups.push(normal.solve(key, ridge, None)?);
    }
    Ok(groups)
}

/// What the records cover: the distances of each element pair over the
/// records the density is fitted on, and each class's elements, charges
/// and multiplicities.
fn ranges(rule: &Rule, records: &[Record]) -> Result<(Vec<PairRange>, Vec<ClassRange>)> {
    let mut pairs: BTreeMap<[u32; 2], (f64, f64)> = BTreeMap::new();
    let mut classes: BTreeMap<Class, ClassRange> = BTreeMap::new();
    for record in records {
        let class = record.class()?;
        let range = classes.entry(class).or_insert_with(|| ClassRange {
            class,
            records: 0,
            elements: Vec::new(),
            charges: [record.charge, record.charge],
            multiplicities: Vec::new(),
        });
        range.records += 1;
        range.charges = [
            range.charges[0].min(record.charge),
            range.charges[1].max(record.charge),
        ];
        for z in &record.elements {
            if !range.elements.contains(z) {
                range.elements.push(*z);
            }
        }
        if !range.multiplicities.contains(&record.multiplicity) {
            range.multiplicities.push(record.multiplicity);
        }
        if !rule.density.contains(&class) || record.elements.len() != record.positions.len() {
            continue;
        }
        for (i, (za, a)) in record.elements.iter().zip(&record.positions).enumerate() {
            for (zb, b) in record.elements.iter().zip(&record.positions).skip(i + 1) {
                let r = distance(*a, *b);
                let pair = [*za.min(zb), *za.max(zb)];
                let range = pairs.entry(pair).or_insert((r, r));
                range.0 = range.0.min(r);
                range.1 = range.1.max(r);
            }
        }
    }
    let mut classes: Vec<ClassRange> = classes.into_values().collect();
    for range in &mut classes {
        range.elements.sort_unstable();
        range.multiplicities.sort_unstable();
    }
    Ok((
        pairs
            .into_iter()
            .map(|(elements, (min, max))| PairRange { elements, min, max })
            .collect(),
        classes,
    ))
}

/// The distance between two points, as every part of the model takes it.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Whether a spin density is fitted: the rule asks for one and a record
/// has one.
fn fits_spin(rule: &Rule, data: &Designed) -> bool {
    rule.spin && data.seen.iter().any(|s| s.class == Class::Open)
}

fn fit_prepared(
    ctx: &Ctx,
    radial: &Radial,
    rule: &Rule,
    ridges: (f64, f64),
    records: &[Record],
    data: &Designed,
) -> Result<Fitted> {
    let k = radial.centres.len();
    let groups = solve_all(ctx, &normals(k, rule, data, 0), ridges.0)?;
    let spin_groups = if fits_spin(rule, data) {
        solve_all(ctx, &normals(k, rule, data, 1), ridges.1)?
    } else {
        Vec::new()
    };
    let (pairs, ranges) = ranges(rule, records)?;
    Ok(Fitted {
        groups,
        spin_groups,
        pairs,
        ranges,
    })
}

/// Fit one basis's groups and ranges from its records: `ridges` are `λ` of
/// the density and of the spin density.
///
/// # Errors
/// [`QError::InvalidInput`] for a record of another basis, a record that
/// does not fit its molecule, or a fit that fails.
pub fn fit(
    ctx: &Ctx,
    radial: &Radial,
    rule: &Rule,
    ridges: (f64, f64),
    basis_name: &str,
    records: &[Record],
) -> Result<Fitted> {
    let data = prepared(ctx, radial, basis_name, records, &|class| {
        rule.spin || rule.density.contains(&class)
    })?;
    fit_prepared(ctx, radial, rule, ridges, records, &data)
}

/// The content hash of fitted groups: every key, layout and weight bit.
/// The hash of no groups is the empty string.
fn groups_hash(groups: &[Group]) -> Result<String> {
    if groups.is_empty() {
        return Ok(String::new());
    }
    model::weights_hash(&groups, "qemicore.ai.pair-density.groups/1")
}

// ------------------------------------------------------------ prediction

impl BasisModel {
    fn matches(&self, name: &str) -> bool {
        self.basis.eq_ignore_ascii_case(name)
    }

    /// The admission of a class, if one was decided.
    #[must_use]
    pub fn admission(&self, class: Class) -> Option<&Admission> {
        self.admissions.iter().find(|a| a.class == class)
    }

    /// The groups of one channel (0 the density, 1 the spin density),
    /// refitted from the records on first use and held to the hash, the
    /// pair ranges and the class ranges the file keeps.
    fn fitted(&self, ctx: &Ctx, radial: &Radial, rule: &Rule, channel: usize) -> Result<&[Group]> {
        let slot = if channel == 0 {
            &self.density
        } else {
            &self.spin
        };
        if slot.get().is_none() {
            // A failure of the fit itself (a cancellation among them) is
            // returned, not remembered.
            let k = radial.centres.len();
            let (groups, hash) = if channel == 0 {
                let data = prepared(ctx, radial, &self.basis, &self.records, &|class| {
                    rule.density.contains(&class)
                })?;
                (
                    solve_all(ctx, &normals(k, rule, &data, 0), self.ridge)?,
                    &self.weights,
                )
            } else if rule.spin {
                let data = prepared(ctx, radial, &self.basis, &self.records, &|_| true)?;
                let groups = if fits_spin(rule, &data) {
                    solve_all(ctx, &normals(k, rule, &data, 1), self.spin_ridge)?
                } else {
                    Vec::new()
                };
                (groups, &self.spin_weights)
            } else {
                (Vec::new(), &self.spin_weights)
            };
            let (pairs, ranges) = ranges(rule, &self.records)?;
            let found = if pairs != self.pairs || ranges != self.ranges {
                Err(format!(
                    "the {} ranges are not what their records give",
                    self.basis
                ))
            } else if groups_hash(&groups)? != *hash {
                Err(format!(
                    "the {} weights are not what their records give",
                    self.basis
                ))
            } else {
                Ok(groups)
            };
            let _ = slot.set(found);
        }
        match slot.get() {
            Some(Ok(groups)) => Ok(groups),
            Some(Err(message)) => Err(model::invalid("pair_density.weights", message.clone())),
            None => Err(model::invalid(
                "pair_density.weights",
                "the fit was not kept",
            )),
        }
    }
}

/// `Σ_k w_k φ_k(r)` of one neighbour's radial block of a group.
fn radial_value(k: usize, group: &Group, z: u32, feature: &(usize, Vec<f64>)) -> f64 {
    let block = if group.neighbours.is_empty() {
        Some(0)
    } else {
        group.neighbours.iter().position(|&n| n == z)
    };
    // A neighbour the group never saw contributes nothing.
    let Some(block) = block else { return 0.0 };
    let start = usize::from(group.constant) + block * k + feature.0;
    feature
        .1
        .iter()
        .zip(&group.weights[start..])
        .fold(0.0, |acc, (f, w)| acc + f * w)
}

/// The matrix fitted groups predict on a geometry, with no envelope.
fn predict_groups(k: usize, groups: &BTreeMap<&str, &Group>, g: &Geometry) -> Matrix<f64> {
    let mut out = Matrix::zeros(g.functions, g.functions);
    // On one atom.
    for (ai, a) in g.sites.iter().enumerate() {
        let others: Vec<usize> = (0..g.sites.len()).filter(|b| *b != ai).collect();
        let mut cache: BTreeMap<(usize, usize), Vec<(usize, Vec<Vec<f64>>)>> = BTreeMap::new();
        for (x, p) in a.parts.iter().enumerate() {
            for (y, q) in a.parts.iter().enumerate().skip(x) {
                let (n1, n2) = (2 * p.lam + 1, 2 * q.lam + 1);
                let mut block = vec![0.0; n1 * n2];
                let mut any = false;
                if p.lam == q.lam
                    && let Some(group) = groups.get(on_key(a.z, p, q, 0).as_str())
                {
                    let mut v = if group.constant {
                        group.weights[0]
                    } else {
                        0.0
                    };
                    for &b in &others {
                        v += radial_value(
                            k,
                            group,
                            g.sites[b].z,
                            &g.features[g.bond(ai, b).feature],
                        );
                    }
                    for i in 0..n1 {
                        block[i * n2 + i] = v;
                    }
                    any = true;
                }
                if !others.is_empty() {
                    let induced = cache
                        .entry((p.lam, q.lam))
                        .or_insert_with(|| g.induced(ai, p.lam, q.lam));
                    for (big, tensors) in induced.iter() {
                        let Some(group) = groups.get(on_key(a.z, p, q, *big).as_str()) else {
                            continue;
                        };
                        for (&b, tensor) in others.iter().zip(tensors) {
                            let v = radial_value(
                                k,
                                group,
                                g.sites[b].z,
                                &g.features[g.bond(ai, b).feature],
                            );
                            for (x, t) in block.iter_mut().zip(tensor) {
                                *x += v * t;
                            }
                        }
                        any = true;
                    }
                }
                if any {
                    // The same part with itself is one symmetric block;
                    // every other pair of parts is a block and its mirror.
                    g.deposit(&mut out, p, q, &block, x != y);
                }
            }
        }
    }
    // Between atoms.
    for block in g.off_blocks() {
        let (p, q) = (
            &g.sites[block.a].parts[block.p],
            &g.sites[block.b].parts[block.q],
        );
        let feature = &g.features[g.bond(block.a, block.b).feature];
        let mut values = vec![0.0; (2 * p.lam + 1) * (2 * q.lam + 1)];
        let mut any = false;
        for (m, axial) in g.axials(block.a, block.b, p.lam, q.lam).iter().enumerate() {
            let Some(group) = groups.get(off_key(g, block, m).as_str()) else {
                continue;
            };
            let v = radial_value(k, group, 0, feature);
            for (x, t) in values.iter_mut().zip(axial) {
                *x += v * t;
            }
            any = true;
        }
        if any {
            g.deposit(&mut out, p, q, &values, true);
        }
    }
    out
}

fn by_key(groups: &[Group]) -> BTreeMap<&str, &Group> {
    groups.iter().map(|g| (g.key.as_str(), g)).collect()
}

impl PairDensityModel {
    /// The model for `basis`, if one was trained.
    #[must_use]
    pub fn basis(&self, basis: &str) -> Option<&BasisModel> {
        self.bases.iter().find(|m| m.matches(basis))
    }

    /// The envelope less the class's admission: `Ok` when the molecule is
    /// inside what the records cover.
    fn covers(&self, mol: &Molecule, basis: &BasisSet) -> Result<(&BasisModel, Class)> {
        let Some(model) = self.basis(&basis.name) else {
            return Err(model::out_of_distribution(format!(
                "no pair-density guess was trained for the basis {:?}",
                basis.name
            )));
        };
        let Some(class) = Class::of(mol.charge, mol.multiplicity) else {
            return Err(model::out_of_distribution(
                "the pair-density guess was not trained on charged open-shell molecules",
            ));
        };
        let Some(range) = model.ranges.iter().find(|r| r.class == class) else {
            return Err(model::out_of_distribution(format!(
                "the pair-density guess was not trained on {} in {}",
                class.name(),
                model.basis
            )));
        };
        if mol.charge < range.charges[0] || mol.charge > range.charges[1] {
            return Err(model::out_of_distribution(format!(
                "charge {} is outside the training range {:?} of {}",
                mol.charge,
                range.charges,
                class.name()
            )));
        }
        if !range.multiplicities.contains(&mol.multiplicity) {
            return Err(model::out_of_distribution(format!(
                "multiplicity {} is not among the training multiplicities {:?}",
                mol.multiplicity, range.multiplicities
            )));
        }
        if let Some(atom) = mol.atoms.iter().find(|a| !range.elements.contains(&a.z)) {
            return Err(model::out_of_distribution(format!(
                "element Z = {} is not in the training set {:?} of {}",
                atom.z,
                range.elements,
                class.name()
            )));
        }
        for (i, a) in mol.atoms.iter().enumerate() {
            for b in &mol.atoms[i + 1..] {
                let r = distance(
                    [a.position.x, a.position.y, a.position.z],
                    [b.position.x, b.position.y, b.position.z],
                );
                let pair = [a.z.min(b.z), a.z.max(b.z)];
                match model.pairs.iter().find(|p| p.elements == pair) {
                    None if r < BONDED => {
                        return Err(model::out_of_distribution(format!(
                            "the element pair {pair:?} at {r:.3} bohr was never seen in training"
                        )));
                    }
                    Some(range) if r < range.min - COMPRESSION => {
                        return Err(model::out_of_distribution(format!(
                            "the element pair {pair:?} at {r:.3} bohr is shorter than its \
                             training minimum {:.3} bohr",
                            range.min
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok((model, class))
    }

    /// The envelope: `Ok` when the model may answer for `mol` in `basis`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] naming the first reason it may not.
    pub fn admits(&self, mol: &Molecule, basis: &BasisSet) -> Result<()> {
        let (model, class) = self.covers(mol, basis)?;
        match model.admission(class) {
            Some(a) if a.admitted => Ok(()),
            Some(a) => Err(model::out_of_distribution(format!(
                "{} are not admitted in {}: on {} held-out cases the guess took more Fock \
                 builds than SAD on {}, failed on {}, and averaged {:.2} against SAD's {:.2}",
                class.name(),
                model.basis,
                a.cases,
                a.more,
                a.failed,
                a.learned,
                a.sad
            ))),
            None => Err(model::out_of_distribution(format!(
                "{} were not measured in {} for these weights",
                class.name(),
                model.basis
            ))),
        }
    }

    /// The fitted density groups of `basis`, in key order. The first call
    /// for a basis refits them from its records and requires the hash the
    /// file keeps of them, bit for bit; later calls return the same groups.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a basis with no model, or weights or
    /// ranges that are not what the records give; fit failures.
    pub fn groups(&self, ctx: &Ctx, basis: &str) -> Result<&[Group]> {
        self.channel(ctx, basis, 0)
    }

    /// The fitted spin-density groups of `basis`; empty when the model
    /// fits none. As [`PairDensityModel::groups`].
    ///
    /// # Errors
    /// As [`PairDensityModel::groups`].
    pub fn spin_groups(&self, ctx: &Ctx, basis: &str) -> Result<&[Group]> {
        self.channel(ctx, basis, 1)
    }

    fn channel(&self, ctx: &Ctx, basis: &str, channel: usize) -> Result<&[Group]> {
        let Some(model) = self.basis(basis) else {
            return Err(model::invalid(
                "pair_density.basis",
                format!("no model for the basis {basis:?}"),
            ));
        };
        model.fitted(ctx, &self.radial, &self.rule, channel)
    }

    /// Refit every basis from its records and require the hashes the file
    /// keeps: what the first use of each basis does, for all of them.
    ///
    /// # Errors
    /// As [`PairDensityModel::groups`].
    pub fn verify(&self, ctx: &Ctx) -> Result<()> {
        for basis in &self.bases {
            basis.fitted(ctx, &self.radial, &self.rule, 0)?;
            basis.fitted(ctx, &self.radial, &self.rule, 1)?;
        }
        Ok(())
    }

    /// The predicted `Δ̂` and, when a spin density is fitted, `M̂`, with the
    /// class's admission not consulted.
    fn predict_covered(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
    ) -> Result<(Matrix<f64>, Option<Matrix<f64>>)> {
        let (model, class) = self.covers(mol, basis)?;
        let groups = model.fitted(ctx, &self.radial, &self.rule, 0)?;
        let g = Geometry::new(&self.radial, basis, mol);
        let k = self.radial.centres.len();
        let delta = predict_groups(k, &by_key(groups), &g);
        let spin = if class == Class::Open && !model.spin_weights.is_empty() {
            let groups = model.fitted(ctx, &self.radial, &self.rule, 1)?;
            Some(predict_groups(k, &by_key(groups), &g))
        } else {
            None
        };
        Ok((delta, spin))
    }

    /// The predicted `Δ̂` for `mol` in `basis`, inside the envelope.
    ///
    /// # Errors
    /// As [`PairDensityModel::admits`] and [`PairDensityModel::groups`].
    pub fn predict(&self, ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Matrix<f64>> {
        self.admits(mol, basis)?;
        Ok(self.predict_covered(ctx, mol, basis)?.0)
    }

    /// The predicted spin density `M̂ = P_α − P_β` of an open-shell `mol`,
    /// inside the envelope; `None` when the model fits none.
    ///
    /// # Errors
    /// As [`PairDensityModel::predict`].
    pub fn predict_spin(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
    ) -> Result<Option<Matrix<f64>>> {
        self.admits(mol, basis)?;
        Ok(self.predict_covered(ctx, mol, basis)?.1)
    }
}

/// The projector onto the `n` natural orbitals of largest occupation of
/// `density`: `C Cᵀ` with `C` those orbitals, `S`-orthonormal.
fn projector(
    ctx: &Ctx,
    inputs: &GuessInputs<'_>,
    density: &Matrix<f64>,
    n: usize,
) -> Result<Matrix<f64>> {
    let sx = inputs.overlap.matmul(inputs.x)?;
    let m = sx.transpose().matmul(density)?.matmul(&sx)?;
    // Ascending natural occupations in the orthogonal basis.
    let (_, vectors) = qemicore_tensor::linalg::eigh(ctx, &m)?;
    let k = vectors.rows();
    if n > k {
        return Err(model::invalid(
            "pair_density",
            "more occupied orbitals than functions",
        ));
    }
    let mut occupied = Matrix::zeros(k, n);
    for i in 0..k {
        for j in 0..n {
            occupied.set(i, j, vectors.get(i, k - 1 - j));
        }
    }
    let c = inputs.x.matmul(&occupied)?;
    let p = c.matmul(&c.transpose())?;
    let nbf = p.rows();
    let mut sym = Matrix::zeros(nbf, nbf);
    for i in 0..nbf {
        for j in 0..nbf {
            sym.set(i, j, 0.5 * (p.get(i, j) + p.get(j, i)));
        }
    }
    Ok(sym)
}

fn propose_covered(ctx: &Ctx, model: &PairDensityModel, inputs: &GuessInputs<'_>) -> Result<Guess> {
    if inputs.mol.occupation()? != inputs.occ {
        return Err(model::out_of_distribution(
            "the occupation is not the molecule's charge and multiplicity",
        ));
    }
    let (delta, spin) = model.predict_covered(ctx, inputs.mol, inputs.basis)?;
    let sad = sad::build(ctx, inputs.mol, inputs.basis, inputs.engine)?;
    let total = sad.axpy(1.0, &delta)?;
    let occ = inputs.occ;
    if occ.alpha == occ.beta {
        let p = projector(ctx, inputs, &total, occ.alpha)?;
        return Ok(Guess {
            alpha: p.clone(),
            beta: p,
        });
    }
    match spin {
        Some(spin) => Ok(Guess {
            alpha: projector(ctx, inputs, &total.axpy(1.0, &spin)?, occ.alpha)?,
            beta: projector(ctx, inputs, &total.axpy(-1.0, &spin)?, occ.beta)?,
        }),
        None => Ok(Guess {
            alpha: projector(ctx, inputs, &total, occ.alpha)?,
            beta: projector(ctx, inputs, &total, occ.beta)?,
        }),
    }
}

/// The predicted density `P_SAD + Δ̂`, made idempotent: the starting guess,
/// per spin.
///
/// # Errors
/// As [`PairDensityModel::predict`]; linear-algebra failures.
pub fn propose_density(
    ctx: &Ctx,
    model: &PairDensityModel,
    inputs: &GuessInputs<'_>,
) -> Result<Guess> {
    model.admits(inputs.mol, inputs.basis)?;
    propose_covered(ctx, model, inputs)
}

// --------------------------------------------------------------- provider

impl PairDensityGuess {
    /// The provider over the committed weights.
    ///
    /// # Errors
    /// As [`PairDensityGuess::from_json`].
    pub fn committed(ctx: &Ctx) -> Result<Self> {
        Self::from_json(ctx, COMMITTED)
    }

    /// The provider over a weights file: its content hash checked, and a
    /// benchmark it holds required to give the admissions it holds. The
    /// weights are not in the file: each basis's groups are refitted from
    /// its records on the first proposal in that basis and required to
    /// agree bit for bit with the hash the file keeps of them
    /// ([`PairDensityModel::groups`]; [`PairDensityModel::verify`] does
    /// every basis at once). A basis whose weights fail that check proposes
    /// nothing, and SAD runs.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a file that is not a sealed pair-density
    /// model of this version's schema (a version-2 file is named as one).
    pub fn from_json(ctx: &Ctx, text: &str) -> Result<Self> {
        if model::schema_of(text).as_deref() == Some(SCHEMA_V2) {
            return Err(model::invalid(
                "weights.schema",
                format!(
                    "a version-2 pair-density file ({SCHEMA_V2}); this build reads {SCHEMA} \
                     only and has no loader for the older model: retrain from the store"
                ),
            ));
        }
        let (model, hash): (PairDensityModel, String) = model::open(text, SCHEMA)?;
        Self::new(ctx, model, &hash)
    }

    /// The provider over a model in memory.
    ///
    /// # Errors
    /// As [`PairDensityGuess::from_json`].
    pub fn from_model(ctx: &Ctx, model: PairDensityModel) -> Result<Self> {
        let hash = model::weights_hash(&model, SCHEMA)?;
        Self::new(ctx, model, &hash)
    }

    fn new(ctx: &Ctx, model: PairDensityModel, hash: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        if model.implementation != model_id(&model.version) {
            return Err(model::invalid(
                "pair_density.implementation",
                format!(
                    "{:?} is not {:?}",
                    model.implementation,
                    model_id(&model.version)
                ),
            ));
        }
        if !model.radial.centres.windows(2).all(|w| w[0] < w[1]) {
            return Err(model::invalid(
                "pair_density.radial",
                "the radial centres are not ascending",
            ));
        }
        let own = format!("learned:{}", model.version);
        for basis in &model.bases {
            // A benchmark the file holds decides the admissions it holds.
            if !basis.benchmark.is_empty() && admissions(&basis.benchmark, &own) != basis.admissions
            {
                return Err(model::invalid(
                    "pair_density.admissions",
                    format!(
                        "the {} admissions are not what its benchmark gives",
                        basis.basis
                    ),
                ));
            }
        }
        let card = card(&model, hash);
        let identity = ProviderIdentity {
            id: PROVIDER_ID.to_owned(),
            version: model.version.clone(),
            kind: ProviderKind::Learned,
            model_card: Some(card.reference()?),
        };
        Ok(Self {
            identity,
            card,
            model,
        })
    }

    /// The model card.
    #[must_use]
    pub fn card(&self) -> &ModelCard {
        &self.card
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &PairDensityModel {
        &self.model
    }

    /// Run under the never-worse check of
    /// [`qemicore_scf::guess::provider::recorded`], SAD the fallback.
    ///
    /// # Errors
    /// As that function.
    pub fn recorded(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Recorded<Guess>> {
        provider::recorded(ctx, self, InitialGuess::Sad, inputs)
    }
}

impl InitialGuessProvider for PairDensityGuess {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        propose_density(ctx, &self.model, inputs)
    }
}

/// Mean iterations and errors of one guess over a benchmark, and how many
/// of its starts converged.
#[must_use]
pub fn summary(benchmark: &[Comparison], guess: &str) -> Option<(f64, f64, usize, usize)> {
    let starts: Vec<&Start> = benchmark
        .iter()
        .flat_map(|c| c.starts.iter().filter(|s| s.guess == guess))
        .collect();
    if starts.is_empty() {
        return None;
    }
    let converged: Vec<u32> = starts.iter().filter_map(|s| s.iterations).collect();
    let n = converged.len().max(1) as f64;
    let iterations = converged.iter().map(|&i| f64::from(i)).sum::<f64>() / n;
    let error = starts.iter().map(|s| s.error).sum::<f64>() / starts.len() as f64;
    Some((iterations, error, converged.len(), starts.len()))
}

/// How one comparison's model start stands against its SAD start: the two
/// counts of Fock builds, or `None` when it failed — did not converge, or
/// converged to another state (energy beyond [`SAME_STATE`], or `⟨S²⟩`
/// beyond [`SAME_SPIN`]).
fn verdict(comparison: &Comparison, own: &str) -> Option<(u32, u32)> {
    let find = |g: &str| comparison.starts.iter().find(|s| s.guess == g);
    let (sad, mine) = (find("sad")?, find(own)?);
    let (sad_it, it, shift) = (sad.iterations?, mine.iterations?, mine.shift);
    let spin = match (sad.s_squared, mine.s_squared) {
        (Some(a), Some(b)) => (a - b).abs() <= SAME_SPIN,
        _ => true,
    };
    (shift.abs() <= SAME_STATE && spin).then_some((sad_it, it))
}

/// The acceptance rule, per class, over a benchmark: a class is admitted
/// when its model start failed on no held-out case, took more Fock builds
/// than SAD's on none, and fewer on average. A class with no case is not
/// listed.
#[must_use]
pub fn admissions(benchmark: &[Comparison], own: &str) -> Vec<Admission> {
    let mut out = Vec::new();
    for class in Class::ALL {
        let cases: Vec<&Comparison> = benchmark.iter().filter(|c| c.class == class).collect();
        if cases.is_empty() {
            continue;
        }
        let (mut fewer, mut equal, mut more, mut failed) = (0, 0, 0, 0);
        let (mut sad_sum, mut own_sum) = (0_u32, 0_u32);
        for case in &cases {
            match verdict(case, own) {
                None => failed += 1,
                Some((sad, mine)) => {
                    sad_sum += sad;
                    own_sum += mine;
                    match mine.cmp(&sad) {
                        std::cmp::Ordering::Less => fewer += 1,
                        std::cmp::Ordering::Equal => equal += 1,
                        std::cmp::Ordering::Greater => more += 1,
                    }
                }
            }
        }
        let measured = (cases.len() - failed).max(1) as f64;
        out.push(Admission {
            class,
            admitted: failed == 0 && more == 0 && own_sum < sad_sum,
            cases: cases.len(),
            fewer,
            equal,
            more,
            failed,
            sad: f64::from(sad_sum) / measured,
            learned: f64::from(own_sum) / measured,
        });
    }
    out
}

#[allow(
    clippy::too_many_lines,
    reason = "the six card statements, assembled in order from the model"
)]
fn card(model: &PairDensityModel, hash: &str) -> ModelCard {
    let mut training = Vec::new();
    let mut validity = vec![format!(
        "RHF and UHF starting densities of the classes admitted per basis; the density is \
         fitted on {}{}",
        model
            .rule
            .density
            .iter()
            .map(|c| c.name())
            .collect::<Vec<_>>()
            .join(", "),
        if model.rule.spin {
            ", the spin density on every record"
        } else {
            "; no spin density is fitted"
        }
    )];
    let mut ood = Vec::new();
    let own = format!("learned:{}", model.version);
    for basis in &model.bases {
        let engine = basis
            .records
            .iter()
            .filter(|r| r.source == "engine")
            .count();
        let store = basis.records.len() - engine;
        let chosen = |validation: &[Validation]| {
            if validation.is_empty() {
                "inherited from the base model".to_owned()
            } else {
                format!(
                    "chosen by leave-one-family-out cross-validation over {}",
                    validation
                        .iter()
                        .map(|v| format!("{:e} (error {:.4})", v.ridge, v.error))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        };
        training.push(format!(
            "{}: {} records ({engine} generated by the engine, {store} read from a store), \
             density ridge {:e} {}",
            basis.basis,
            basis.records.len(),
            basis.ridge,
            chosen(&basis.validation),
        ));
        if !basis.spin_weights.is_empty() {
            training.push(format!(
                "{}: spin-density ridge {:e} {}",
                basis.basis,
                basis.spin_ridge,
                chosen(&basis.spin_validation),
            ));
        }
        for range in &basis.ranges {
            let verdict = match basis.admission(range.class) {
                Some(a) if a.admitted => "admitted",
                Some(_) => "refused",
                None => "not measured, refused",
            };
            validity.push(format!(
                "{}, {} ({verdict}): {} records, elements Z in {:?}, charges {} to {}, \
                 multiplicities {:?}",
                basis.basis,
                range.class.name(),
                range.records,
                range.elements,
                range.charges[0],
                range.charges[1],
                range.multiplicities
            ));
        }
        validity.push(format!(
            "{}: element pairs and distances (bohr) {}",
            basis.basis,
            basis
                .pairs
                .iter()
                .map(|p| format!("{:?} {:.2}-{:.2}", p.elements, p.min, p.max))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if basis.probes.is_empty() {
            ood.push(format!("{}: no probes run for these weights", basis.basis));
        } else {
            let refused = basis.probes.iter().filter(|p| p.refused).count();
            ood.push(format!(
                "{}: {refused} of {} probes refused ({})",
                basis.basis,
                basis.probes.len(),
                basis
                    .probes
                    .iter()
                    .map(|p| format!("{} {}", p.id, if p.refused { "refused" } else { "kept" }))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if basis.benchmark.is_empty() {
            training.push(format!(
                "{}: not benchmarked for these weights",
                basis.basis
            ));
            continue;
        }
        for class in Class::ALL {
            for held in ["geometry", "molecule"] {
                let subset: Vec<Comparison> = basis
                    .benchmark
                    .iter()
                    .filter(|c| c.class == class && c.held_out == held)
                    .cloned()
                    .collect();
                if subset.is_empty() {
                    continue;
                }
                let parts: Vec<String> = ["sad", "gwh", "core", own.as_str()]
                    .iter()
                    .filter_map(|g| {
                        summary(&subset, g).map(|(it, err, conv, n)| {
                            format!("{g} {it:.2} iterations ({conv}/{n} converged), error {err:.3}")
                        })
                    })
                    .collect();
                training.push(format!(
                    "{} benchmark, {}, {} held-out {held}s (plain DIIS loop): {}",
                    basis.basis,
                    class.name(),
                    subset.len(),
                    parts.join("; ")
                ));
            }
            if let Some(a) = basis.admission(class) {
                training.push(format!(
                    "{}, {}: {} than SAD on {}/{}/{} of {} cases (fewer/equal/more Fock \
                     builds), {} failed: {}",
                    basis.basis,
                    class.name(),
                    own,
                    a.fewer,
                    a.equal,
                    a.more,
                    a.cases,
                    a.failed,
                    if a.admitted { "admitted" } else { "refused" }
                ));
            }
        }
        if !basis.skipped.is_empty() {
            training.push(format!(
                "{}: {} molecules gave no record or no comparison ({})",
                basis.basis,
                basis.skipped.len(),
                basis
                    .skipped
                    .iter()
                    .map(|s| s.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    let data = match &model.provenance {
        None => format!(
            "converged RHF and UHF densities (less SAD) of the molecules of \
             qemicore_ai::pair_density at bond-length scalings {TRAINING_SCALES:?}, computed by \
             this engine"
        ),
        Some(p) => format!(
            "the engine's own records as in the committed version {VERSION}, plus {} of the \
             {} finished runs of the store with content hash {} (local-first flywheel; nothing \
             left the machine)",
            p.used, p.runs, p.store_hash
        ),
    };
    CardText {
        model_id: model.implementation.clone(),
        weights_hash: hash.to_owned(),
        training_data: format!("{data}; {}", training.join("; ")),
        validity_domain: validity,
        out_of_distribution: ood.join("; "),
        fallback_conditions: vec![
            "a basis with no trained model".into(),
            "a class (neutral closed shell, closed-shell ion, neutral open shell) the benchmark \
             did not admit in the basis; a charged open shell"
                .into(),
            "a charge, a multiplicity or an element outside the class's training records".into(),
            format!("an element pair never seen in training closer than {BONDED} bohr"),
            format!("a pair closer than its training minimum by more than {COMPRESSION} bohr"),
            "a proposal the never-worse check refuses (shape, symmetry, electron count, \
             occupations outside [0, 1] beyond the default's)"
                .into(),
        ],
        deterministic_default: provider::id(InitialGuess::Sad).to_owned(),
    }
    .card()
}

// ---------------------------------------------------------------- training

/// The molecules the provider should refuse or keep ([`measure`]).
fn probes() -> Result<Vec<(String, Molecule)>> {
    molecules::probes()
}

/// A converged molecule, its preparation and its SAD start.
struct Run {
    prep: Prepared,
    occ: Occupation,
    /// The converged spin densities.
    alpha: Matrix<f64>,
    beta: Matrix<f64>,
    energy: f64,
    iterations: u32,
    /// The spin-summed SAD density.
    sad: Matrix<f64>,
}

/// `⟨S²⟩` of a determinant from its spin densities.
fn s_squared(
    occ: Occupation,
    overlap: &Matrix<f64>,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> Result<f64> {
    let cross = alpha.matmul(overlap)?.matmul(beta)?.matmul(overlap)?;
    let trace = (0..cross.rows()).fold(0.0, |acc, i| acc + cross.get(i, i));
    Ok(occ.exact_s_squared() + occ.beta as f64 - trace)
}

fn converge(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
) -> Result<Run> {
    let occ = mol.occupation()?;
    let prep = prepare(ctx, mol, basis, engine, ScfSettings::default(), occ.alpha)?;
    let sad = sad::build(ctx, mol, basis, engine)?;
    let half = sad.axpy(-0.5, &sad)?;
    let (energy, iterations, alpha, beta) = if occ.alpha == occ.beta {
        let (energy, iterations, total) = iterate(ctx, &prep, occ.alpha, &sad)?;
        let half = total.axpy(-0.5, &total)?;
        (energy, iterations, half.clone(), half)
    } else {
        let (energy, iterations, [alpha, beta]) = iterate_spin(ctx, &prep, occ, [&half, &half])?;
        (energy, iterations, alpha, beta)
    };
    Ok(Run {
        prep,
        occ,
        alpha,
        beta,
        energy,
        iterations,
        sad,
    })
}

/// `value` to the nearest `1/scale`: what the file stores of an energy or
/// an error.
fn rounded(value: f64, scale: f64) -> f64 {
    (value * scale).round() / scale
}

fn quantise(values: &[f64]) -> Vec<i32> {
    values
        .iter()
        .map(|v| {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a density element in units of 1e-3 electrons is far inside i32"
            )]
            let q = (v / QUANTUM).round() as i32;
            q
        })
        .collect()
}

/// The record of one molecule: converge RHF (closed shell) or UHF from
/// SAD with the measuring loop, keep `P − P_SAD` and, for an open shell,
/// `P_α − P_β`, as the model sees them.
///
/// # Errors
/// SCF and integral failures; cancellation; a charged open shell.
pub fn record(
    ctx: &Ctx,
    id: &str,
    source: &str,
    mol: &Molecule,
    basis_name: &str,
) -> Result<Record> {
    let Some(class) = Class::of(mol.charge, mol.multiplicity) else {
        return Err(model::invalid(
            "pair_density.record",
            format!("{id}: a charged open shell is in no class"),
        ));
    };
    let engine = qemicore_ints::MdEngine::new();
    let basis = BasisSet::build(basis_name, mol)?;
    let run = converge(ctx, mol, &basis, &engine)?;
    let g = Geometry::new(&Radial::default(), &basis, mol);
    let total = run.alpha.axpy(1.0, &run.beta)?;
    let (atoms, pairs) = g.components(&total.axpy(-1.0, &run.sad)?);
    let (spin_atoms, spin_pairs) = if class == Class::Open {
        g.components(&run.alpha.axpy(-1.0, &run.beta)?)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(Record {
        id: id.to_owned(),
        source: source.to_owned(),
        basis: basis_name.to_owned(),
        elements: mol.atoms.iter().map(|a| a.z).collect(),
        positions: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        charge: mol.charge,
        multiplicity: mol.multiplicity,
        energy: rounded(run.energy, 1e9),
        atoms: quantise(&atoms),
        pairs: quantise(&pairs),
        spin_atoms: quantise(&spin_atoms),
        spin_pairs: quantise(&spin_pairs),
    })
}

/// The engine's own records of one basis, in id order, and the training
/// molecules whose reference loop did not converge.
///
/// # Errors
/// As [`record`], except non-convergence, which is listed.
pub fn records(ctx: &Ctx, basis_name: &str) -> Result<(Vec<Record>, Vec<Skipped>)> {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    for scale in TRAINING_SCALES {
        for (name, mol) in molecules(scale)? {
            match record(ctx, &name, "engine", &mol, basis_name) {
                Ok(record) => out.push(record),
                Err(QError::ScfNoConvergence { .. }) => skipped.push(Skipped {
                    id: name,
                    reason: "training: the reference loop from SAD did not converge".into(),
                }),
                Err(other) => return Err(other),
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok((out, skipped))
}

/// What one basis is fitted from.
#[derive(Debug, Clone)]
pub struct Training {
    /// The basis.
    pub basis: String,
    /// Its records.
    pub records: Vec<Record>,
    /// `λ` of the density, and the validation that chose it (empty when
    /// inherited).
    pub ridge: (f64, Vec<Validation>),
    /// `λ` of the spin density, likewise.
    pub spin_ridge: (f64, Vec<Validation>),
    /// The classes admitted, when inherited from a measured model; a
    /// benchmark of the new weights ([`measure`]) replaces them.
    pub admissions: Vec<Admission>,
    /// Training molecules that gave no record.
    pub skipped: Vec<Skipped>,
}

/// The family of a record: the text before `@` of its id.
fn family(id: &str) -> &str {
    id.split('@').next().unwrap_or(id)
}

/// Choose `λ` of one channel (0 the density, 1 the spin density) among
/// [`RIDGES`] by leave-one-family-out cross-validation: the smallest summed
/// squared error over every held-out record of its predicted components —
/// each atom's block, and each atom pair's cylindrical components weighted
/// as the blocks they rebuild — each predicted by a fit without its family.
/// The families left out are those of the density's classes; for the spin
/// density, the open-shell families. Ties go to the larger `λ` (the one
/// nearer SAD).
fn validate(
    ctx: &Ctx,
    radial: &Radial,
    rule: &Rule,
    records: &[Record],
    data: &Designed,
    channel: usize,
) -> Result<(f64, Vec<Validation>)> {
    let k = radial.centres.len();
    let total = normals(k, rule, data, channel);
    let held = |class: Class| {
        if channel == 1 {
            class == Class::Open
        } else {
            rule.density.contains(&class)
        }
    };
    let families: BTreeSet<&str> = data
        .index
        .iter()
        .zip(&data.seen)
        .filter(|(_, s)| held(s.class))
        .map(|(&i, _)| family(&records[i].id))
        .collect();
    let full: Vec<Vec<Group>> = RIDGES
        .iter()
        .map(|&ridge| solve_all(ctx, &total, ridge))
        .collect::<Result<_>>()?;
    let mut errors = [0.0; RIDGES.len()];
    for name in &families {
        ctx.check_cancelled()?;
        let members: Vec<usize> = (0..data.seen.len())
            .filter(|&i| family(&records[data.index[i]].id) == *name && held(data.seen[i].class))
            .collect();
        // The family's own share of every group it touches.
        let mut own: Normals = BTreeMap::new();
        for &i in &members {
            for (key, _) in &data.designs[i].batches {
                if !own.contains_key(key.as_str())
                    && let Some(whole) = total.get(key.as_str())
                {
                    own.insert(
                        key.clone(),
                        Normal::new(k, whole.constant, whole.neighbours.clone()),
                    );
                }
            }
            accumulate(&mut own, k, &data.designs[i], channel);
        }
        for (index, &ridge) in RIDGES.iter().enumerate() {
            let mut refit = Vec::with_capacity(own.len());
            let mut gone: BTreeSet<&str> = BTreeSet::new();
            for (key, share) in &own {
                let whole = &total[key.as_str()];
                if whole.observations == share.observations {
                    gone.insert(key.as_str());
                } else {
                    refit.push(whole.solve(key, ridge, Some(share))?);
                }
            }
            let mut groups = by_key(&full[index]);
            for key in &gone {
                groups.remove(key);
            }
            for group in &refit {
                groups.insert(group.key.as_str(), group);
            }
            for &i in &members {
                let one = &data.seen[i];
                let g = &one.geometry;
                let predicted = g.components(&predict_groups(k, &groups, g));
                let zeros;
                let truth = if channel == 0 {
                    (&one.atoms, &one.pairs)
                } else if let Some((a, p)) = &one.spin {
                    (a, p)
                } else {
                    zeros = (vec![0.0; one.atoms.len()], vec![0.0; one.pairs.len()]);
                    (&zeros.0, &zeros.1)
                };
                errors[index] += component_error(g, &predicted, truth);
            }
        }
    }
    let validation: Vec<Validation> = RIDGES
        .iter()
        .zip(errors)
        .map(|(&ridge, error)| Validation { ridge, error })
        .collect();
    let best = validation
        .iter()
        .fold(None::<&Validation>, |best, v| match best {
            Some(b) if b.error < v.error => Some(b),
            _ => Some(v),
        })
        .map_or(RIDGES[0], |v| v.ridge);
    Ok((best, validation))
}

/// `‖Δ̂ − Δ‖²` over the components the model holds, weighted as the matrix
/// elements they stand for: an atom's off-diagonal elements twice, a pair's
/// component of order `m` by its tensor's squared norm, twice for the block
/// and its mirror.
fn component_error(
    g: &Geometry,
    predicted: &(Vec<f64>, Vec<f64>),
    truth: (&Vec<f64>, &Vec<f64>),
) -> f64 {
    let mut error = 0.0;
    let mut k = 0;
    for site in &g.sites {
        for i in 0..site.functions {
            for j in i..site.functions {
                let d = predicted.0[k] - truth.0[k];
                error += if i == j { d * d } else { 2.0 * d * d };
                k += 1;
            }
        }
    }
    let mut k = 0;
    for block in g.off_blocks() {
        let least = g.sites[block.a].parts[block.p]
            .lam
            .min(g.sites[block.b].parts[block.q].lam);
        for m in 0..=least {
            let d = predicted.1[k] - truth.1[k];
            error += if m == 0 { 2.0 * d * d } else { 4.0 * d * d };
            k += 1;
        }
    }
    error
}

/// Choose the density's and the spin density's `λ` for one basis's records
/// by leave-one-family-out cross-validation on the records alone.
///
/// # Errors
/// Fit failures; cancellation.
#[allow(clippy::type_complexity)]
pub fn cross_validate(
    ctx: &Ctx,
    radial: &Radial,
    rule: &Rule,
    basis_name: &str,
    records: &[Record],
) -> Result<((f64, Vec<Validation>), (f64, Vec<Validation>))> {
    let data = prepared(ctx, radial, basis_name, records, &|class| {
        rule.spin || rule.density.contains(&class)
    })?;
    let density = validate(ctx, radial, rule, records, &data, 0)?;
    let spin = if fits_spin(rule, &data) {
        validate(ctx, radial, rule, records, &data, 1)?
    } else {
        (density.0, Vec::new())
    };
    Ok((density, spin))
}

/// One basis's model from what it is fitted from, without benchmark or
/// probes.
fn basis_model(ctx: &Ctx, radial: &Radial, rule: &Rule, training: Training) -> Result<BasisModel> {
    let Training {
        basis,
        mut records,
        ridge: (ridge, validation),
        spin_ridge: (spin_ridge, spin_validation),
        admissions,
        skipped,
    } = training;
    records.sort_by(|a, b| a.id.cmp(&b.id));
    let fitted = fit(ctx, radial, rule, (ridge, spin_ridge), &basis, &records)?;
    Ok(BasisModel {
        basis,
        ridge,
        validation,
        spin_ridge,
        spin_validation,
        records,
        weights: groups_hash(&fitted.groups)?,
        spin_weights: groups_hash(&fitted.spin_groups)?,
        // Fitted here, so already what the records give.
        density: OnceLock::from(Ok(fitted.groups)),
        spin: OnceLock::from(Ok(fitted.spin_groups)),
        pairs: fitted.pairs,
        ranges: fitted.ranges,
        admissions,
        benchmark: Vec::new(),
        probes: Vec::new(),
        skipped,
    })
}

/// The atomic numbers in the records of every basis.
fn elements_of(bases: &[BasisModel]) -> Vec<u32> {
    let all: BTreeSet<u32> = bases
        .iter()
        .flat_map(|b| b.records.iter().flat_map(|r| r.elements.iter().copied()))
        .collect();
    all.into_iter().collect()
}

/// Fit a model from records per basis under `rule`, without benchmark or
/// probes.
///
/// # Errors
/// As [`fit`].
pub fn assemble_with(
    ctx: &Ctx,
    version: &str,
    rule: Rule,
    per_basis: Vec<Training>,
    provenance: Option<Provenance>,
) -> Result<PairDensityModel> {
    let radial = Radial::default();
    let bases = per_basis
        .into_iter()
        .map(|training| basis_model(ctx, &radial, &rule, training))
        .collect::<Result<Vec<_>>>()?;
    Ok(PairDensityModel {
        implementation: model_id(version),
        version: version.to_owned(),
        radial,
        rule,
        elements: elements_of(&bases),
        bases,
        provenance,
    })
}

/// `base`'s engine records plus `added`, per basis, deduplicated by id (a
/// record of the base is never replaced), fitted as `version` under the
/// base's rule, ridges and radial basis, with the base's admissions and
/// without benchmark or probes: what the flywheel retrains
/// ([`crate::flywheel::retrain`]).
///
/// A basis `added` holds nothing new for keeps the base's records, and so
/// its weights' hash, ranges and admissions, without a refit: the fit is a
/// function of the records, and they are the same.
///
/// # Errors
/// As [`fit`].
pub fn retrained(
    ctx: &Ctx,
    base: &PairDensityModel,
    version: &str,
    added: &[Record],
    provenance: Option<Provenance>,
) -> Result<PairDensityModel> {
    let mut bases = Vec::with_capacity(base.bases.len());
    for basis in &base.bases {
        let mut records: BTreeMap<String, Record> = BTreeMap::new();
        for record in basis.records.iter().filter(|r| r.source == "engine") {
            records.insert(record.id.clone(), record.clone());
        }
        for record in added
            .iter()
            .filter(|r| r.basis.eq_ignore_ascii_case(&basis.basis))
        {
            records
                .entry(record.id.clone())
                .or_insert_with(|| record.clone());
        }
        let records: Vec<Record> = records.into_values().collect();
        if records == basis.records {
            bases.push(BasisModel {
                validation: Vec::new(),
                spin_validation: Vec::new(),
                benchmark: Vec::new(),
                probes: Vec::new(),
                skipped: Vec::new(),
                ..basis.clone()
            });
            continue;
        }
        bases.push(basis_model(
            ctx,
            &base.radial,
            &base.rule,
            Training {
                basis: basis.basis.clone(),
                records,
                // The base's cross-validated λ, kept: a store of a few runs
                // is too small to choose one on.
                ridge: (basis.ridge, Vec::new()),
                spin_ridge: (basis.spin_ridge, Vec::new()),
                // The base's measured admissions, kept until the retrained
                // weights are benchmarked themselves ([`measure`]).
                admissions: basis.admissions.clone(),
                skipped: Vec::new(),
            },
        )?);
    }
    Ok(PairDensityModel {
        implementation: model_id(version),
        version: version.to_owned(),
        radial: base.radial.clone(),
        rule: base.rule.clone(),
        elements: elements_of(&bases),
        bases,
        provenance,
    })
}

/// [`assemble_with`] under the committed model's rule.
///
/// # Errors
/// As [`fit`].
pub fn assemble(
    ctx: &Ctx,
    version: &str,
    per_basis: Vec<Training>,
    provenance: Option<Provenance>,
) -> Result<PairDensityModel> {
    assemble_with(ctx, version, Rule::default(), per_basis, provenance)
}

/// Generate the data of `bases`, fit under `rule`, benchmark and probe.
///
/// # Errors
/// SCF, integral and fit failures; cancellation.
pub fn train_with(ctx: &Ctx, rule: &Rule, bases: &[&str]) -> Result<PairDensityModel> {
    let radial = Radial::default();
    let mut per_basis = Vec::new();
    for basis in bases {
        let (records, skipped) = records(ctx, basis)?;
        let (ridge, spin_ridge) = cross_validate(ctx, &radial, rule, basis, &records)?;
        per_basis.push(Training {
            basis: (*basis).to_owned(),
            records,
            ridge,
            spin_ridge,
            admissions: Vec::new(),
            skipped,
        });
    }
    let mut model = assemble_with(ctx, VERSION, rule.clone(), per_basis, None)?;
    measure(ctx, &mut model)?;
    Ok(model)
}

/// Generate the data, fit, benchmark and probe; the content of
/// `models/pair-density.json`.
///
/// # Errors
/// SCF, integral and fit failures; cancellation.
pub fn train(ctx: &Ctx) -> Result<PairDensityModel> {
    train_with(ctx, &Rule::default(), &BASES)
}

/// Fill a model's benchmark, admissions and probes: every training
/// molecule at [`BENCHMARK_SCALES`] and every held-out molecule at
/// [`HELD_OUT_SCALES`], then [`admissions`] of what was measured.
///
/// # Errors
/// SCF failures other than non-convergence; cancellation.
pub fn measure(ctx: &Ctx, model: &mut PairDensityModel) -> Result<()> {
    let engine = qemicore_ints::MdEngine::new();
    let own = format!("learned:{}", model.version);
    for index in 0..model.bases.len() {
        let basis_name = model.bases[index].basis.clone();
        let mut benchmark = Vec::new();
        let mut skipped: Vec<Skipped> = model.bases[index]
            .skipped
            .iter()
            .filter(|s| s.reason.starts_with("training:"))
            .cloned()
            .collect();
        let mut cases = Vec::new();
        for scale in BENCHMARK_SCALES {
            for (name, mol) in molecules(scale)? {
                cases.push((name, "geometry", mol));
            }
        }
        for scale in HELD_OUT_SCALES {
            for (name, mol) in held_out_molecules(scale)? {
                cases.push((name, "molecule", mol));
            }
        }
        for (name, held_out, mol) in cases {
            match compare(ctx, model, &name, held_out, &mol, &basis_name, &engine)? {
                Ok(comparison) => benchmark.push(comparison),
                Err(reason) => skipped.push(Skipped { id: name, reason }),
            }
        }
        model.bases[index].admissions = admissions(&benchmark, &own);
        model.bases[index].benchmark = benchmark;
        model.bases[index].skipped = skipped;
        let mut found = Vec::new();
        for (name, mol) in probes()? {
            let basis = BasisSet::build(&basis_name, &mol)?;
            let verdict = model.admits(&mol, &basis);
            found.push(Probe {
                id: name,
                refused: verdict.is_err(),
                reason: verdict.err().map(|e| e.to_string()).unwrap_or_default(),
            });
        }
        model.bases[index].probes = found;
    }
    Ok(())
}

fn start(
    ctx: &Ctx,
    run: &Run,
    guess: &str,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> Result<Start> {
    let total = alpha.axpy(1.0, beta)?;
    let converged = run.alpha.axpy(1.0, &run.beta)?;
    let error = total
        .axpy(-1.0, &converged)?
        .matmul(&run.prep.overlap)?
        .norm();
    let open = run.occ.alpha != run.occ.beta;
    let outcome = if open {
        iterate_spin(ctx, &run.prep, run.occ, [alpha, beta]).and_then(|(e, it, [a, b])| {
            Ok((e, it, Some(s_squared(run.occ, &run.prep.overlap, &a, &b)?)))
        })
    } else {
        iterate(ctx, &run.prep, run.occ.alpha, &total).map(|(e, it, _)| (e, it, None))
    };
    let (iterations, energy, spin) = match outcome {
        Ok((energy, iterations, spin)) => (Some(iterations), Some(energy), spin),
        Err(QError::ScfNoConvergence { .. }) => (None, None, None),
        Err(other) => return Err(other),
    };
    Ok(Start {
        guess: guess.to_owned(),
        iterations,
        error: rounded(error, 1e6),
        // Zero, not minus zero, for the same state.
        shift: energy.map_or(0.0, |e| rounded(e - rounded(run.energy, 1e9), 1e9) + 0.0),
        s_squared: spin.map(|s| rounded(s, 1e6)),
    })
}

/// Every start of one molecule, through the measuring loop, with the
/// class's admission not consulted: the comparison, or why there is none
/// (the reference loop from SAD did not converge, or the molecule is
/// outside what the records cover).
///
/// # Errors
/// SCF failures other than non-convergence; cancellation.
pub fn compare(
    ctx: &Ctx,
    model: &PairDensityModel,
    name: &str,
    held_out: &str,
    mol: &Molecule,
    basis_name: &str,
    engine: &dyn IntegralEngine,
) -> Result<std::result::Result<Comparison, String>> {
    let basis = BasisSet::build(basis_name, mol)?;
    let class = match model.covers(mol, &basis) {
        Ok((_, class)) => class,
        Err(error) => return Ok(Err(format!("outside the records' cover: {error}"))),
    };
    let run = match converge(ctx, mol, &basis, engine) {
        Ok(run) => run,
        Err(QError::ScfNoConvergence { .. }) => {
            return Ok(Err(
                "the reference loop from SAD did not converge".to_owned()
            ));
        }
        Err(other) => return Err(other),
    };
    let inputs = GuessInputs {
        mol,
        basis: &basis,
        engine,
        h_core: &run.prep.h_core,
        overlap: &run.prep.overlap,
        x: &run.prep.x,
        occ: run.occ,
    };
    let open = run.occ.alpha != run.occ.beta;
    let converged = run.alpha.axpy(1.0, &run.beta)?;
    let mut starts = vec![Start {
        guess: "sad".into(),
        iterations: Some(run.iterations),
        error: rounded(
            run.sad
                .axpy(-1.0, &converged)?
                .matmul(&run.prep.overlap)?
                .norm(),
            1e6,
        ),
        shift: 0.0,
        s_squared: if open {
            Some(rounded(
                s_squared(run.occ, &run.prep.overlap, &run.alpha, &run.beta)?,
                1e6,
            ))
        } else {
            None
        },
    }];
    for (label, guess) in [("gwh", InitialGuess::Gwh), ("core", InitialGuess::Core)] {
        let (alpha, beta) = initial_density(
            ctx,
            guess,
            mol,
            &basis,
            engine,
            &run.prep.h_core,
            &run.prep.overlap,
            &run.prep.x,
            inputs.occ,
        )?;
        starts.push(start(ctx, &run, label, &alpha, &beta)?);
    }
    let learned = propose_covered(ctx, model, &inputs)?;
    starts.push(start(
        ctx,
        &run,
        &format!("learned:{}", model.version),
        &learned.alpha,
        &learned.beta,
    )?);
    Ok(Ok(Comparison {
        id: name.to_owned(),
        class,
        held_out: held_out.to_owned(),
        energy: rounded(run.energy, 1e9),
        starts,
    }))
}

#[cfg(test)]
mod tests;
