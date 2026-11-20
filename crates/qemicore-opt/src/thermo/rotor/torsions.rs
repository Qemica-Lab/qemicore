//! Automatic torsion detection and normal-mode assignment for the
//! hindered-rotor solver.
//!
//! # What was missing
//!
//! Everything downstream of a torsion already exists: [`super::geometry`]
//! builds the rigid-fragment rotation about a bridge bond and its
//! zero-momentum kinetic metric, [`super::axial_symmetry`] finds the cyclic
//! order of each top, the scan modules fit a potential, and
//! [`super::replacement`] swaps the harmonic mode for the rotor spectrum. All
//! of them take the bond and the mode as given — "no automatic bond, axis,
//! mode or symmetry assignment", in the workflow's words. A hindered rotor
//! treated as a vibration is the commonest way RRHO thermochemistry goes
//! wrong for a real molecule, so asking the caller to name every torsion by
//! hand meant it was rarely corrected. This module names them.
//!
//! # Detection: rotatable single bonds from geometry alone
//!
//! 1. **Connectivity** from Cordero covalent radii: atoms closer than
//!    [`Settings::bond_fraction`] (1.2, the same fraction
//!    [`qemicore_mol::validate::Policy`] counts as bonded) of their radius sum.
//! 2. **Not in a ring**: cutting the bond must split the molecule in two.
//! 3. **Not terminal**: each pivot needs a neighbour other than the other
//!    pivot, and each side an atom off the bond axis by more than
//!    [`Settings::off_axis_tolerance_bohr`]. This also rejects bonds onto a
//!    linear chain (`CH₃–C≡CH`), where a rotation moves nothing.
//! 4. **Single, not multiple**: a bond counts as multiple when both pivots
//!    have fewer neighbours than their normal valence (C 4, N 3, O 2, …) *and*
//!    it is shorter than [`Settings::multiple_bond_fraction`] (0.93) of the
//!    single-bond radius sum. The length test keeps conjugated single bonds
//!    (butadiene's central bond is 0.96 of the sum, ethylene's double bond
//!    0.88); it classifies amide C–N (about 0.92) as multiple, the usual
//!    convention for its high barrier.
//! 5. **Kind**: a top that is one heavy pivot with only terminal hydrogens
//!    (CH₃, NH₂, SiH₃) is [`Kind::MethylLike`]; one terminal hydrogen
//!    (O–H, S–H, N–H) is [`Kind::TerminalHydrogen`]; anything else is
//!    [`Kind::General`]. The first two can be switched off.
//!
//! The smaller side (fewer atoms, then lighter) is the rotating top and the
//! second pivot of the reported axis, which is the orientation
//! [`super::geometry::run`] moves. Its symmetry number is the LCM of the two
//! tops' cyclic orders from [`super::axial_symmetry`] — the number of
//! equivalent minima per turn and the divisor the Fourier rotor accepts (it
//! must divide every active harmonic). An unresolved top leaves it `None`
//! for the caller to decide.
//!
//! # Assignment: projecting normal modes onto the torsion
//!
//! The torsion coordinate is the zero-momentum Cartesian tangent of the rigid
//! rotation ([`super::geometry::Geometry::tangent`]): the generalized
//! dihedral that rotates every atom of the top together, with the external
//! translation and rotation removed. Mass-weighted and normalized it is a
//! unit vector in the space the normal modes are orthonormal in, so its
//! squared overlaps with the mass-weighted modes sum to one over all modes.
//! A torsion is assigned the mode carrying most of it, greedily by overlap
//! across all torsions so no mode is replaced twice, when that overlap is at
//! least [`Settings::min_overlap`] (0.5, more than all other modes together)
//! and the mode is real and below [`Settings::max_wavenumber`]. Each torsion
//! reports its decision and leading overlaps, so a refusal says why.
//!
//! # What it does not do
//!
//! No scan is run here: the workflow scans each assigned torsion with the
//! existing rigid or relaxed scan modules and passes the spectra to
//! [`super::replacement::run`]. Coupled torsions (two rotors mixed into the
//! same modes) are reported through their overlaps but not treated as a
//! multidimensional rotor. Bond orders, aromaticity and charges are not
//! perceived; the graph handed to the geometry modules labels every bond
//! single, which is all they check on the axis, and puts any net charge on
//! the fixed first pivot so no top's symmetry is broken by it.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Angle;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_mol::topology::{Bond, Topology};

use super::{axial_symmetry, geometry};
use crate::vibrations::Vibrations;

/// Controls of [`detect`] and [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Atoms closer than this fraction of their covalent-radius sum are
    /// bonded.
    pub bond_fraction: f64,
    /// Below this fraction of the radius sum, a bond between two
    /// unsaturated atoms is multiple.
    pub multiple_bond_fraction: f64,
    /// Smallest distance from the axis that counts as off-axis, bohr.
    pub off_axis_tolerance_bohr: f64,
    /// Whether methyl-like tops (CH₃, NH₂, …) are rotors.
    pub include_methyl_like: bool,
    /// Whether single terminal-hydrogen tops (O–H, S–H, …) are rotors.
    pub include_terminal_hydrogen: bool,
    /// Position tolerance of the top symmetry search, bohr. A real methyl
    /// top is not exactly three-fold about the bond: in RHF/STO-3G methanol
    /// its axis tilts and the three-fold permutation misses by 0.17 bohr.
    /// The default 0.3 bohr accepts that and stays an order of magnitude
    /// below the cost of a wrong permutation (about 3 bohr between methyl
    /// hydrogens).
    pub symmetry_tolerance_bohr: f64,
    /// Search ceiling of the top symmetry search, per torsion.
    pub max_search_nodes: u64,
    /// Smallest squared overlap that assigns a mode to a torsion.
    pub min_overlap: f64,
    /// Highest wavenumber a replaced mode may have, cm⁻¹.
    pub max_wavenumber: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bond_fraction: 1.2,
            multiple_bond_fraction: 0.93,
            off_axis_tolerance_bohr: 0.1,
            include_methyl_like: true,
            include_terminal_hydrogen: true,
            symmetry_tolerance_bohr: 0.3,
            max_search_nodes: 100_000,
            min_overlap: 0.5,
            max_wavenumber: 600.0,
        }
    }
}

/// What kind of top rotates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Any rotatable single bond between two larger groups.
    General,
    /// One side is a pivot carrying only terminal hydrogens (two or more).
    MethylLike,
    /// One side is a pivot carrying a single terminal hydrogen.
    TerminalHydrogen,
}

/// Why a bonded pair is not a torsion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// The bond lies in a ring.
    Ring,
    /// A pivot has no other neighbour.
    Terminal,
    /// One side has no atom off the axis.
    Linear,
    /// Both pivots unsaturated and the bond short: a multiple bond.
    MultipleBond,
    /// A rotor of a kind switched off in the settings.
    KindDisabled,
}

/// A bonded pair that was considered and refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rejected {
    /// The pair, ascending.
    pub atoms: [usize; 2],
    /// Why.
    pub reason: Rejection,
}

/// One detected torsion, in the form the scan and rotor modules take.
#[derive(Debug, Clone, PartialEq)]
pub struct Torsion {
    /// Oriented bridge: the second pivot's side is the rotating top.
    pub axis: [usize; 2],
    /// Atoms of the rotating top, sorted, including the second pivot.
    pub moving_atoms: Vec<usize>,
    /// Kind of top.
    pub kind: Kind,
    /// Cyclic orders of the fixed and the rotating top, where resolved.
    pub fragment_orders: [Option<u32>; 2],
    /// LCM of the two orders: equivalent minima per turn, the rotor's
    /// symmetry divisor. `None` when either top is unresolved.
    pub symmetry_number: Option<u32>,
    /// Reduced moment of inertia at this geometry (external motion
    /// removed), electron-mass bohr².
    pub reduced_inertia_au: f64,
    /// Formal charges for the scan topology: zero except the net charge on
    /// the first pivot, which no rotation moves.
    pub formal_charges: Vec<i8>,
    /// Mass-weighted unit torsion vector, one triple per atom.
    pub mass_weighted_direction: Vec<[f64; 3]>,
}

/// Bonds, torsions and refusals of a geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Perceived bonds as `[i, j, order]` with every order 1, the graph the
    /// scan specifications take.
    pub bonds: Vec<[usize; 3]>,
    /// Rotatable bonds.
    pub torsions: Vec<Torsion>,
    /// Bonds considered and refused, with the reason.
    pub rejected: Vec<Rejected>,
}

/// The outcome for one torsion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Its mode is to be replaced by the scanned rotor.
    Replace,
    /// No mode carries at least the minimum overlap (mixed torsion).
    BelowOverlap,
    /// The best mode is above the wavenumber ceiling.
    AboveWavenumber,
    /// The best mode is imaginary (or zero).
    Imaginary,
    /// The best mode was assigned to a torsion with a larger overlap.
    ModeTaken,
}

/// The mode assignment of one torsion.
#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    /// Index into [`Detection::torsions`].
    pub torsion: usize,
    /// What was decided.
    pub decision: Decision,
    /// The replaced mode, for [`Decision::Replace`].
    pub mode: Option<usize>,
    /// The three largest `(mode, squared overlap)`, descending.
    pub leading: Vec<(usize, f64)>,
    /// Sum of squared overlaps over all supplied modes (one when the modes
    /// span the internal space).
    pub captured: f64,
}

/// The rotor-replacement plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The geometric detection.
    pub detection: Detection,
    /// One assignment per torsion, in torsion order.
    pub assignments: Vec<Assignment>,
    /// Modes to replace, ascending — the `mode` fields of the replacement.
    pub replaced_modes: Vec<usize>,
}

/// Normal valence used by the multiple-bond test; `None` means the test
/// treats the atom as saturated.
fn valence(z: u32) -> Option<usize> {
    match z {
        1 | 9 | 17 | 35 | 53 => Some(1),
        8 | 16 => Some(2),
        5 | 7 | 15 => Some(3),
        6 | 14 => Some(4),
        _ => None,
    }
}

fn position(mol: &Molecule, i: usize) -> [f64; 3] {
    let p = mol.atoms[i].position;
    [p.x, p.y, p.z]
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Covalent-radius connectivity, ascending pairs.
fn connectivity(mol: &Molecule, fraction: f64) -> Result<Vec<[usize; 2]>> {
    let radii = qemicore_mol::radii::cordero();
    let n = mol.atoms.len();
    let r: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| {
            radii
                .get(a.z)
                .ok_or_else(|| invalid(format!("no covalent radius for Z = {}", a.z)))
        })
        .collect::<Result<_>>()?;
    let mut bonds = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            if distance(position(mol, i), position(mol, j)) < fraction * (r[i] + r[j]) {
                bonds.push([i, j]);
            }
        }
    }
    Ok(bonds)
}

/// Atoms reachable from `start` without crossing the bond `cut`.
fn side(n: usize, bonds: &[[usize; 2]], cut: [usize; 2], start: usize) -> Vec<bool> {
    let mut seen = vec![false; n];
    let mut queue = vec![start];
    seen[start] = true;
    while let Some(i) = queue.pop() {
        for &[a, b] in bonds {
            if [a, b] == cut {
                continue;
            }
            let j = if a == i {
                b
            } else if b == i {
                a
            } else {
                continue;
            };
            if !seen[j] {
                seen[j] = true;
                queue.push(j);
            }
        }
    }
    seen
}

/// Classify one bond, or say why it is not a torsion.
fn classify(
    mol: &Molecule,
    bonds: &[[usize; 2]],
    degree: &[usize],
    pair: [usize; 2],
    settings: &Settings,
) -> std::result::Result<(Kind, [Vec<usize>; 2]), Rejection> {
    let n = mol.atoms.len();
    let [a, b] = pair;
    if degree[a] < 2 || degree[b] < 2 {
        return Err(Rejection::Terminal);
    }
    let left = side(n, bonds, pair, a);
    if left[b] {
        return Err(Rejection::Ring);
    }
    let right = side(n, bonds, pair, b);
    let sides = [
        (0..n).filter(|&i| left[i]).collect::<Vec<_>>(),
        (0..n).filter(|&i| right[i]).collect::<Vec<_>>(),
    ];
    // Off-axis test on each side, excluding the pivots.
    let (pa, pb) = (position(mol, a), position(mol, b));
    let axis: [f64; 3] = std::array::from_fn(|k| pb[k] - pa[k]);
    let length = distance(pa, pb);
    let off_axis = |i: usize| {
        let r: [f64; 3] = std::array::from_fn(|k| position(mol, i)[k] - pa[k]);
        let along = (0..3).map(|k| r[k] * axis[k]).sum::<f64>() / length;
        ((0..3).map(|k| r[k] * r[k]).sum::<f64>() - along * along)
            .max(0.0)
            .sqrt()
    };
    for (pivot, members) in [(a, &sides[0]), (b, &sides[1])] {
        if !members
            .iter()
            .any(|&i| i != pivot && off_axis(i) > settings.off_axis_tolerance_bohr)
        {
            return Err(Rejection::Linear);
        }
    }
    let unsaturated = |i: usize| valence(mol.atoms[i].z).is_some_and(|v| degree[i] < v);
    let radii = qemicore_mol::radii::cordero();
    let sum = radii.get(mol.atoms[a].z).unwrap_or(0.0) + radii.get(mol.atoms[b].z).unwrap_or(0.0);
    if unsaturated(a) && unsaturated(b) && length < settings.multiple_bond_fraction * sum {
        return Err(Rejection::MultipleBond);
    }
    let top = |pivot: usize, members: &[usize]| {
        let others: Vec<usize> = members.iter().copied().filter(|&i| i != pivot).collect();
        let terminal_h = others
            .iter()
            .all(|&i| mol.atoms[i].z == 1 && degree[i] == 1);
        (terminal_h, others.len())
    };
    let tops = [top(a, &sides[0]), top(b, &sides[1])];
    let kind = if tops.iter().any(|&(h, count)| h && count >= 2) {
        Kind::MethylLike
    } else if tops.iter().any(|&(h, count)| h && count == 1) {
        Kind::TerminalHydrogen
    } else {
        Kind::General
    };
    let enabled = match kind {
        Kind::General => true,
        Kind::MethylLike => settings.include_methyl_like,
        Kind::TerminalHydrogen => settings.include_terminal_hydrogen,
    };
    if !enabled {
        return Err(Rejection::KindDisabled);
    }
    Ok((kind, sides))
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Find the rotatable bonds of a geometry and describe each torsion.
///
/// `masses_u` (one per atom, u) must be the masses the normal modes were
/// computed with; `None` takes the isotope table. Molecules of fewer than
/// four atoms have no torsion and return an empty detection.
///
/// # Errors
/// Refuses invalid settings, elements without a covalent radius and invalid
/// masses, and propagates the geometry and symmetry modules' refusals,
/// memory exhaustion and cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "classification, orientation, geometry, symmetry and the unit vector of one torsion read best in sequence"
)]
pub fn detect(
    ctx: &Ctx,
    mol: &Molecule,
    masses_u: Option<&[f64]>,
    settings: &Settings,
) -> Result<Detection> {
    ctx.check_cancelled()?;
    validate(settings)?;
    mol.validate()?;
    let masses = qemicore_mol::molecule::masses_u(mol, masses_u)?;
    let n = mol.atoms.len();
    let pairs = connectivity(mol, settings.bond_fraction)?;
    let bonds: Vec<[usize; 3]> = pairs.iter().map(|&[i, j]| [i, j, 1]).collect();
    let mut detection = Detection {
        bonds,
        torsions: Vec::new(),
        rejected: Vec::new(),
    };
    if n < 4 {
        return Ok(detection);
    }
    let mut degree = vec![0; n];
    for &[i, j] in &pairs {
        degree[i] += 1;
        degree[j] += 1;
    }
    let graph: Vec<Bond> = pairs
        .iter()
        .map(|&atoms| Bond { atoms, order: 1 })
        .collect();
    let charge = i8::try_from(mol.charge).map_err(|_| invalid("molecular charge exceeds i8"))?;
    for &pair in &pairs {
        ctx.check_cancelled()?;
        let (kind, sides) = match classify(mol, &pairs, &degree, pair, settings) {
            Ok(found) => found,
            Err(reason) => {
                detection.rejected.push(Rejected {
                    atoms: pair,
                    reason,
                });
                continue;
            }
        };
        // The smaller side rotates: fewer atoms, then lighter.
        let weight = |s: &[usize]| (s.len(), s.iter().map(|&i| masses[i]).sum::<f64>());
        let (wa, wb) = (weight(&sides[0]), weight(&sides[1]));
        let axis = if wb.0 < wa.0 || (wb.0 == wa.0 && wb.1 <= wa.1) {
            pair
        } else {
            [pair[1], pair[0]]
        };
        let mut formal_charges = vec![0_i8; n];
        formal_charges[axis[0]] = charge;
        let topology = Topology::new(mol, &graph, &formal_charges, &[])?;
        let rotation = geometry::run(ctx, mol, &topology, axis, &masses, Angle::radians(0.0))?;
        let symmetry = axial_symmetry::run(
            ctx,
            mol,
            &topology,
            axis,
            &masses,
            axial_symmetry::Settings {
                position_tolerance_bohr: settings.symmetry_tolerance_bohr,
                max_search_nodes: settings.max_search_nodes,
            },
        )?;
        let order = |f: &axial_symmetry::Fragment| match f.status {
            axial_symmetry::Status::Resolved(k) => Some(k),
            _ => None,
        };
        let fragment_orders = [order(&symmetry.fragments[0]), order(&symmetry.fragments[1])];
        let symmetry_number = match fragment_orders {
            [Some(p), Some(q)] => Some(p / gcd(p, q) * q),
            _ => None,
        };
        let mut direction: Vec<[f64; 3]> = rotation
            .tangent
            .iter()
            .zip(&masses)
            .map(|(t, m)| t.map(|x| x * m.sqrt()))
            .collect();
        let norm = direction
            .iter()
            .flatten()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(QError::Numeric {
                operation: "thermo.rotor.torsions".into(),
                message: "the torsion tangent vanishes".into(),
            });
        }
        for v in &mut direction {
            *v = v.map(|x| x / norm);
        }
        detection.torsions.push(Torsion {
            axis,
            moving_atoms: rotation.moving_atoms,
            kind,
            fragment_orders,
            symmetry_number,
            reduced_inertia_au: rotation.inertia_au,
            formal_charges,
            mass_weighted_direction: direction,
        });
    }
    Ok(detection)
}

/// Detect the torsions and assign each to the normal mode it is.
///
/// `vibrations` must be the analysis of `mol` with `masses_u` (or the
/// isotope table when `None`). The returned [`Plan::replaced_modes`] are the
/// mode indices to hand, with the scanned spectra, to
/// [`super::replacement::run`]; [`Plan::assignments`] say for every torsion
/// what was decided and why.
///
/// # Errors
/// Propagates [`detect`] errors and refuses vibrations whose atom count
/// differs from the molecule's.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    masses_u: Option<&[f64]>,
    vibrations: &Vibrations,
    settings: &Settings,
) -> Result<Plan> {
    let detection = detect(ctx, mol, masses_u, settings)?;
    let masses = qemicore_mol::molecule::masses_u(mol, masses_u)?;
    let n = mol.atoms.len();
    if vibrations
        .normal_modes
        .iter()
        .any(|m| m.displacements.len() != n)
        || vibrations.normal_modes.len() != vibrations.wavenumbers.len()
    {
        return Err(invalid("normal modes do not match the molecule"));
    }
    // Mass-weighted unit modes.
    let modes: Vec<Vec<[f64; 3]>> = vibrations
        .normal_modes
        .iter()
        .map(|m| {
            let q: Vec<[f64; 3]> = m
                .displacements
                .iter()
                .zip(&masses)
                .map(|(d, w)| d.map(|x| x * w.sqrt()))
                .collect();
            let norm = q.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            q.into_iter().map(|v| v.map(|x| x / norm)).collect()
        })
        .collect();
    let overlaps: Vec<Vec<f64>> = detection
        .torsions
        .iter()
        .map(|t| {
            modes
                .iter()
                .map(|q| {
                    q.iter()
                        .zip(&t.mass_weighted_direction)
                        .map(|(a, b)| (0..3).map(|k| a[k] * b[k]).sum::<f64>())
                        .sum::<f64>()
                        .powi(2)
                })
                .collect()
        })
        .collect();
    // Greedy over all (torsion, mode) pairs by descending overlap.
    let mut candidates: Vec<(usize, usize, f64)> = overlaps
        .iter()
        .enumerate()
        .flat_map(|(t, row)| row.iter().enumerate().map(move |(m, &o)| (t, m, o)))
        .collect();
    candidates.sort_by(|x, y| y.2.total_cmp(&x.2));
    let eligible = |m: usize, o: f64| {
        let w = vibrations.wavenumbers[m];
        o >= settings.min_overlap && w > 0.0 && w <= settings.max_wavenumber
    };
    let mut assigned: Vec<Option<usize>> = vec![None; overlaps.len()];
    let mut taken = vec![false; modes.len()];
    for &(t, m, o) in &candidates {
        if assigned[t].is_none() && !taken[m] && eligible(m, o) {
            assigned[t] = Some(m);
            taken[m] = true;
        }
    }
    let assignments = overlaps
        .iter()
        .enumerate()
        .map(|(t, row)| {
            let mut leading: Vec<(usize, f64)> = row.iter().copied().enumerate().collect();
            leading.sort_by(|x, y| y.1.total_cmp(&x.1));
            leading.truncate(3);
            let decision = match (assigned[t], leading.first()) {
                (Some(_), _) => Decision::Replace,
                (None, None) => Decision::BelowOverlap,
                (None, Some(&(m, o))) => {
                    let w = vibrations.wavenumbers[m];
                    if o < settings.min_overlap {
                        Decision::BelowOverlap
                    } else if w <= 0.0 {
                        Decision::Imaginary
                    } else if w > settings.max_wavenumber {
                        Decision::AboveWavenumber
                    } else {
                        Decision::ModeTaken
                    }
                }
            };
            Assignment {
                torsion: t,
                decision,
                mode: assigned[t],
                leading,
                captured: row.iter().sum(),
            }
        })
        .collect();
    let mut replaced_modes: Vec<usize> = assigned.iter().flatten().copied().collect();
    replaced_modes.sort_unstable();
    Ok(Plan {
        detection,
        assignments,
        replaced_modes,
    })
}

fn validate(s: &Settings) -> Result<()> {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !(positive(s.bond_fraction)
        && positive(s.multiple_bond_fraction)
        && positive(s.off_axis_tolerance_bohr)
        && positive(s.symmetry_tolerance_bohr)
        && positive(s.max_wavenumber)
        && s.min_overlap.is_finite()
        && (0.0..=1.0).contains(&s.min_overlap)
        && s.max_search_nodes > 0)
    {
        return Err(invalid(
            "fractions, tolerances and the wavenumber ceiling must be positive, \
             the overlap in [0, 1] and the search ceiling nonzero",
        ));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.torsions".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
