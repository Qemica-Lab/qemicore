//! Explicit first-shell waters placed where the solute's electrostatic
//! potential wants them.
//!
//! # What the literature does, and what this does instead
//!
//! Cluster–continuum studies put their few explicit waters "at the region of
//! highest interaction": on an anion's lone pairs, on a cation, on an acidic
//! hydrogen (Pliego and Riveros 2001; Thapa and Schlegel 2016, one water
//! hydrogen-bonded to a thiolate's sulfur and then three). Usually that is
//! done by hand. The automated tool of the field, CREST's quantum cluster
//! growth, builds clusters on GFN2-xTB and GFN-FF, which qemicore removed.
//! This module replaces chemical intuition by the quantity it stands for — the
//! solute's electrostatic potential `V(r)` — and does so without any force
//! field of the solute.
//!
//! # The algorithm
//!
//! 1. **Poses.** Around every solute atom `a`, directions `u` on a Fibonacci
//!    sphere (rotated by a seeded random rotation) carry three rigid-water
//!    poses each, at each of [`Settings::rotations`] angles about `u`:
//!    - *donor*: a water hydrogen on `a`'s axis at the contact distance
//!      `s_c (R_a + R_H)`, its O–H bond pointing at `a` — a hydrogen bond to
//!      an acceptor (an anion's lone pair, a carbonyl oxygen);
//!    - *acceptor, aligned*: the water oxygen at `s_c (R_a + R_O)`, the dipole
//!      pointing away — a cation's coordinated water;
//!    - *acceptor, tilted*: the same oxygen with the molecule tilted by half
//!      the tetrahedral angle, so one lone pair points at `a` — a hydrogen
//!      bond from an acidic hydrogen.
//!
//!    `R` are Bondi's van der Waals radii ([`qemicore_mol::radii`]) and
//!    `s_c` is [`Settings::contact_scale`] (0.70: an O–H···O contact of
//!    1.90 Å). The distances are starting points for the optimisation the
//!    caller runs, not predictions.
//! 2. **Clash check.** A pose is kept only if every water atom keeps a floor
//!    distance from every solute atom. The floor depends on the pair: a
//!    pair that can make a hydrogen bond or a coordination bond — water H
//!    with an acceptor atom (N, O, F, P, S, Cl, Se, Br, I), water O with a
//!    hydrogen or a metal — may come to the contact distance `s_c (R_i + R_j)`;
//!    every other pair must stay at `s_n (R_i + R_j)`
//!    ([`Settings::nonbonded_scale`], 0.85: O···N 2.61 Å, H···H 2.04 Å). So a
//!    pose generated on one atom that slides into a crevice of others, where
//!    a point-charge score would reward it for being close to everything, is
//!    refused: an oxygen on the face of NH₄⁺ at 2.15 Å from the nitrogen is
//!    not a site, the oxygen on the N–H axis is. A donor pose on a
//!    non-acceptor, or an acceptor pose on a non-metal heavy atom, fails its
//!    own floor and never reaches the potential.
//! 3. **Score.** The pose's energy in the solute's field,
//!    `E = Σ_k q_k V(r_k)`, with the TIP3P point charges on the water's three
//!    atoms (Jorgensen et al. 1983: `q_H = +0.417`, `q_O = −0.834`, on the
//!    0.9572 Å, 104.52° monomer). An anion's negative potential pulls the
//!    hydrogens in, a cation's positive potential pulls the oxygen in, and an
//!    acidic hydrogen's positive spot does the latter locally — every site
//!    type from one expression, for any element and charge.
//! 4. **Sites.** Poses sorted by `E`, then non-maximum suppression: a pose is
//!    a new site only if its oxygen is [`Settings::site_separation`] (1.0 Å)
//!    from every kept site's. At most [`Settings::max_sites`] survive.
//! 5. **Shells.** A beam search adds one water at a time. An arrangement's
//!    score is the sum of its waters' `E` plus their mutual Coulomb energy,
//!    so a later water feels the earlier ones (a bridging or second-shell
//!    position can win). Waters keep the same pair floors with each other
//!    (an O···H hydrogen bond at contact) and an O···O distance of [`Settings::min_oxygen_separation`]
//!    (2.5 Å). The best [`Settings::beam_width`] distinct arrangements
//!    survive each size; the first [`Settings::candidates`] are returned.
//!
//! Distinct means distinct up to symmetry: two arrangements are the same if
//! the sorted lists of their water–solute and water–water oxygen distances
//! agree within [`Settings::site_separation`]. Symmetry-equivalent copies
//! (the three faces of NH₄⁺, the two oxygens of acetate) therefore count once.
//!
//! # Determinism
//!
//! The only randomness is the rotation of the direction grid, drawn from
//! [`qemicore_sim::rng::SplitMix64`] seeded by [`Settings::seed`]; sorting is
//! by score with ties broken by pose index. One seed gives one set of
//! arrangements, bit for bit; another seed gives a different grid and so a
//! different, equally valid, set of starting points.
//!
//! # The potential is a closure
//!
//! [`run`] takes `Fn(&[Point]) -> Result<Vec<f64>>`, the potential of the
//! whole solute (nuclei and electrons) for a unit positive probe, in Hartree
//! per elementary charge. The job layer passes the SCF density's potential
//! (`qemicore_ints::esp::electron_potential` subtracted from the nuclear
//! term); tests and quick previews pass [`PointCharges`]. All pose points go
//! to the closure in one call.
//!
//! # What it does not do
//!
//! It does not optimise: the arrangements are starting geometries for the
//! caller's optimisation in the continuum, after which they are ranked by
//! free energy ([`super::cycle`]). The score has no polarisation, dispersion
//! or exchange repulsion beyond the clash floor; it ranks electrostatic
//! sites, which is what the first shell of an ion is, and is not a binding
//! energy. Rigid TIP3P waters are the probe; the optimisation relaxes them.

use std::collections::BTreeSet;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_mol::radii::van_der_waals;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_sim::rng::SplitMix64;

/// TIP3P hydrogen charge, elementary charges (Jorgensen et al. 1983).
pub const TIP3P_HYDROGEN_CHARGE: f64 = 0.417;

/// TIP3P oxygen charge, elementary charges: minus twice the hydrogen's.
pub const TIP3P_OXYGEN_CHARGE: f64 = -2.0 * TIP3P_HYDROGEN_CHARGE;

/// The rigid water's O–H bond length, Å (the TIP3P monomer, which is the
/// experimental equilibrium structure).
pub const WATER_OH_ANGSTROM: f64 = 0.9572;

/// The rigid water's H–O–H angle, degrees.
pub const WATER_ANGLE_DEGREES: f64 = 104.52;

/// Default contact scale on the van der Waals sum.
pub const CONTACT_SCALE: f64 = 0.70;

/// Default floor for pairs that cannot bond, on the van der Waals sum.
pub const NONBONDED_SCALE: f64 = 0.85;

/// Hydrogen-bond acceptor elements: a water hydrogen may reach the contact
/// distance of these.
pub const ACCEPTORS: [u32; 9] = [7, 8, 9, 15, 16, 17, 34, 35, 53];

/// Non-metals and metalloids. Everything else is a metal, whose cation a
/// water oxygen may coordinate at the contact distance.
pub const NON_METALS: [u32; 24] = [
    1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86,
];

/// Default directions per solute atom.
pub const DIRECTIONS: usize = 64;

/// Default orientations about each direction.
pub const ROTATIONS: usize = 6;

/// How a water touches its host atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contact {
    /// The water donates a hydrogen bond: one O–H points at the host.
    Donor,
    /// The water's oxygen faces the host with its dipole pointing away.
    Aligned,
    /// The water's oxygen faces the host with one lone pair pointing at it.
    Tilted,
}

/// Settings of [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest shell, `N`.
    pub max_waters: usize,
    /// Arrangements returned per shell size.
    pub candidates: usize,
    /// Arrangements kept per shell size during the search.
    pub beam_width: usize,
    /// Directions per solute atom.
    pub directions: usize,
    /// Orientations about each direction.
    pub rotations: usize,
    /// Seed of the grid rotation.
    pub seed: u64,
    /// Contact distance of a bonding pair, as a fraction of the van der
    /// Waals sum: also that pair's floor.
    pub contact_scale: f64,
    /// Floor of every other pair, as a fraction of the van der Waals sum.
    pub nonbonded_scale: f64,
    /// Oxygen separation that makes two poses distinct sites, Bohr.
    pub site_separation: f64,
    /// Minimum O···O distance between two waters, Bohr.
    pub min_oxygen_separation: f64,
    /// Sites kept after suppression.
    pub max_sites: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_waters: 3,
            candidates: 4,
            beam_width: 16,
            directions: DIRECTIONS,
            rotations: ROTATIONS,
            seed: 0,
            contact_scale: CONTACT_SCALE,
            nonbonded_scale: NONBONDED_SCALE,
            site_separation: Length::angstrom(1.0).as_bohr(),
            min_oxygen_separation: Length::angstrom(2.5).as_bohr(),
            max_sites: 48,
        }
    }
}

/// One placed water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Water {
    /// Oxygen position, Bohr.
    pub oxygen: Point,
    /// Hydrogen positions, Bohr.
    pub hydrogens: [Point; 2],
    /// Index of the solute atom it was placed on.
    pub host: usize,
    /// How it touches the host.
    pub contact: Contact,
    /// Its energy in the solute's potential, Hartree.
    pub energy: f64,
}

impl Water {
    fn atoms(&self) -> [(u32, Point, f64); 3] {
        [
            (8, self.oxygen, TIP3P_OXYGEN_CHARGE),
            (1, self.hydrogens[0], TIP3P_HYDROGEN_CHARGE),
            (1, self.hydrogens[1], TIP3P_HYDROGEN_CHARGE),
        ]
    }
}

/// One candidate shell.
#[derive(Debug, Clone, PartialEq)]
pub struct Arrangement {
    /// The waters, in the order they were added.
    pub waters: Vec<Water>,
    /// Score: field energies plus water–water Coulomb energy, Hartree.
    pub energy: f64,
    /// The solute followed by the waters (O, H, H each), with the solute's
    /// charge and multiplicity: the starting geometry to optimise.
    pub molecule: Molecule,
}

/// The candidates of one shell size.
#[derive(Debug, Clone, PartialEq)]
pub struct Shell {
    /// Number of waters.
    pub n: usize,
    /// Distinct arrangements, best score first.
    pub arrangements: Vec<Arrangement>,
}

/// The result of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// The sites after suppression, best first.
    pub sites: Vec<Water>,
    /// Shells for `n = 1 …`, as far as sites allowed.
    pub shells: Vec<Shell>,
    /// Points the potential was evaluated at.
    pub potential_points: usize,
}

/// A point-charge model of a potential: `V(r) = Σ q_i/|r − r_i|`.
///
/// For tests and previews; the job layer passes the SCF potential.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCharges {
    /// Positions (Bohr) and charges (elementary charges).
    pub charges: Vec<(Point, f64)>,
}

impl PointCharges {
    /// The potential at each point, Hartree per elementary charge.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a point on a charge.
    pub fn potential(&self, points: &[Point]) -> Result<Vec<f64>> {
        points
            .iter()
            .map(|p| {
                let mut v = 0.0;
                for (r, q) in &self.charges {
                    let d = p.distance(r);
                    if d < 1e-8 {
                        return Err(invalid("a potential point sits on a charge".into()));
                    }
                    v += q / d;
                }
                Ok(v)
            })
            .collect()
    }
}

/// A rigid water at the origin's chemistry: oxygen at `oxygen`, in the plane
/// of `bisector` and `plane`, the bisector pointing from O between the Hs.
#[must_use]
pub fn water(oxygen: Point, bisector: [f64; 3], plane: [f64; 3]) -> [Point; 3] {
    let b = normalise(bisector);
    let q = normalise(sub(plane, scale(b, dot(plane, b))));
    let r = Length::angstrom(WATER_OH_ANGSTROM).as_bohr();
    let half = WATER_ANGLE_DEGREES.to_radians() / 2.0;
    let o = [oxygen.x, oxygen.y, oxygen.z];
    let h = |sign: f64| {
        to_point(add(
            o,
            scale(add(scale(b, half.cos()), scale(q, sign * half.sin())), r),
        ))
    };
    [oxygen, h(1.0), h(-1.0)]
}

/// Explicit-shell candidates for `solute` in the potential `potential`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings out of range, an element
/// without a van der Waals radius, or a potential closure returning the wrong
/// number of finite values; propagates the closure's errors and cancellation.
pub fn run<F>(ctx: &Ctx, solute: &Molecule, potential: F, settings: &Settings) -> Result<Placement>
where
    F: Fn(&[Point]) -> Result<Vec<f64>>,
{
    ctx.check_cancelled()?;
    validate(settings)?;
    let radii = solute
        .atoms
        .iter()
        .map(|a| {
            van_der_waals(a.z)
                .ok_or_else(|| invalid(format!("no van der Waals radius for Z = {}", a.z)))
        })
        .collect::<Result<Vec<f64>>>()?;
    let r_h = van_der_waals(1).ok_or_else(|| invalid("no radius for H".into()))?;
    let r_o = van_der_waals(8).ok_or_else(|| invalid("no radius for O".into()))?;

    let poses = generate(solute, &radii, r_h, r_o, settings);
    ctx.check_cancelled()?;
    let poses: Vec<Pose> = poses
        .into_iter()
        .filter(|p| clear_of_solute(p, solute, &radii, r_h, r_o, settings))
        .collect();
    let points: Vec<Point> = poses.iter().flat_map(|p| p.atoms).collect();
    let values = if points.is_empty() {
        Vec::new()
    } else {
        potential(&points)?
    };
    if values.len() != points.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!(
            "the potential closure returned {} values for {} points, or a non-finite value",
            values.len(),
            points.len()
        )));
    }
    ctx.check_cancelled()?;

    // Score every pose, then rank with ties to the earlier pose.
    let mut scored: Vec<Water> = poses
        .iter()
        .zip(values.chunks_exact(3))
        .map(|(p, v)| Water {
            oxygen: p.atoms[0],
            hydrogens: [p.atoms[1], p.atoms[2]],
            host: p.host,
            contact: p.contact,
            energy: TIP3P_OXYGEN_CHARGE * v[0] + TIP3P_HYDROGEN_CHARGE * (v[1] + v[2]),
        })
        .collect();
    scored.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let mut sites: Vec<Water> = Vec::new();
    for w in scored {
        if sites.len() == settings.max_sites {
            break;
        }
        if sites
            .iter()
            .all(|s| s.oxygen.distance(&w.oxygen) >= settings.site_separation)
        {
            sites.push(w);
        }
    }

    let shells = grow(ctx, solute, &sites, settings, r_h, r_o)?;
    Ok(Placement {
        sites,
        shells,
        potential_points: points.len(),
    })
}

fn validate(s: &Settings) -> Result<()> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if s.max_waters == 0 || s.candidates == 0 || s.beam_width < s.candidates {
        return Err(invalid(
            "max_waters and candidates must be at least one, and beam_width at least candidates"
                .into(),
        ));
    }
    if s.directions < 4 || s.rotations == 0 || s.max_sites == 0 {
        return Err(invalid(
            "directions must be at least four, rotations and max_sites at least one".into(),
        ));
    }
    if !(positive(s.nonbonded_scale)
        && positive(s.contact_scale)
        && s.nonbonded_scale >= s.contact_scale
        && positive(s.site_separation)
        && positive(s.min_oxygen_separation))
    {
        return Err(invalid(
            "scales and separations must be positive, and the non-bonded floor at least the \
             contact distance"
                .into(),
        ));
    }
    Ok(())
}

struct Pose {
    atoms: [Point; 3],
    host: usize,
    contact: Contact,
}

/// Every pose, in a fixed order: atom, direction, rotation, kind.
fn generate(solute: &Molecule, radii: &[f64], r_h: f64, r_o: f64, s: &Settings) -> Vec<Pose> {
    let mut rng = SplitMix64::new(s.seed);
    let rotation = random_rotation(&mut rng);
    let phase = rng.next_f64() * std::f64::consts::TAU;
    let tilt = (-1.0_f64 / 3.0).acos() / 2.0;
    let theta = WATER_ANGLE_DEGREES.to_radians();
    let r_oh = Length::angstrom(WATER_OH_ANGSTROM).as_bohr();
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let m = s.directions as f64;
    let mut poses = Vec::with_capacity(solute.atoms.len() * s.directions * s.rotations * 3);
    for (index, atom) in solute.atoms.iter().enumerate() {
        let centre = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..s.directions {
            let fi = i as f64;
            let z = 1.0 - (2.0 * fi + 1.0) / m;
            let rho = (1.0 - z * z).max(0.0).sqrt();
            let u = apply(
                &rotation,
                [rho * (golden * fi).cos(), rho * (golden * fi).sin(), z],
            );
            let (e1, e2) = perpendiculars(u);
            for k in 0..s.rotations {
                let phi = phase + std::f64::consts::TAU * k as f64 / s.rotations as f64;
                let p = add(scale(e1, phi.cos()), scale(e2, phi.sin()));
                // Donor: H on the axis, O beyond it.
                let d = s.contact_scale * (radii[index] + r_h);
                let h1 = add(centre, scale(u, d));
                let o = add(h1, scale(u, r_oh));
                let h2 = add(
                    o,
                    scale(add(scale(u, -theta.cos()), scale(p, theta.sin())), r_oh),
                );
                poses.push(Pose {
                    atoms: [to_point(o), to_point(h1), to_point(h2)],
                    host: index,
                    contact: Contact::Donor,
                });
                // Acceptors: O on the axis, dipole out, aligned or tilted.
                let d = s.contact_scale * (radii[index] + r_o);
                let o = to_point(add(centre, scale(u, d)));
                let normal = cross(u, p);
                for (alpha, contact) in [(0.0, Contact::Aligned), (tilt, Contact::Tilted)] {
                    let bisector = add(scale(u, f64::cos(alpha)), scale(p, f64::sin(alpha)));
                    poses.push(Pose {
                        atoms: water(o, bisector, normal),
                        host: index,
                        contact,
                    });
                }
            }
        }
    }
    poses
}

fn clear_of_solute(
    pose: &Pose,
    solute: &Molecule,
    radii: &[f64],
    r_h: f64,
    r_o: f64,
    s: &Settings,
) -> bool {
    pose.atoms.iter().enumerate().all(|(k, w)| {
        let (zw, rw) = if k == 0 { (8, r_o) } else { (1, r_h) };
        solute
            .atoms
            .iter()
            .zip(radii)
            .all(|(a, ra)| w.distance(&a.position) >= floor_scale(zw, a.z, s) * (rw + ra) - 1e-9)
    })
}

/// The floor scale of a water atom `water` (8 or 1) against an atom `other`.
fn floor_scale(water: u32, other: u32, s: &Settings) -> f64 {
    let bonding = if water == 1 {
        ACCEPTORS.contains(&other)
    } else {
        other == 1 || !NON_METALS.contains(&other)
    };
    if bonding {
        s.contact_scale
    } else {
        s.nonbonded_scale
    }
}

/// A partial shell during the search: site indices, sorted, and the score.
#[derive(Clone)]
struct Candidate {
    sites: Vec<usize>,
    energy: f64,
}

fn grow(
    ctx: &Ctx,
    solute: &Molecule,
    sites: &[Water],
    s: &Settings,
    r_h: f64,
    r_o: f64,
) -> Result<Vec<Shell>> {
    let n_sites = sites.len();
    // Pairwise compatibility and Coulomb energy between sites.
    let mut pair = vec![None; n_sites * n_sites];
    for i in 0..n_sites {
        for j in (i + 1)..n_sites {
            if let Some(e) = interaction(&sites[i], &sites[j], s, r_h, r_o) {
                pair[i * n_sites + j] = Some(e);
                pair[j * n_sites + i] = Some(e);
            }
        }
    }
    let mut beam: Vec<Candidate> = vec![Candidate {
        sites: Vec::new(),
        energy: 0.0,
    }];
    let mut shells = Vec::new();
    for n in 1..=s.max_waters {
        ctx.check_cancelled()?;
        let mut seen = BTreeSet::new();
        let mut next: Vec<Candidate> = Vec::new();
        for c in &beam {
            for j in 0..n_sites {
                if c.sites.contains(&j) {
                    continue;
                }
                let mut energy = c.energy + sites[j].energy;
                let mut compatible = true;
                for &i in &c.sites {
                    if let Some(e) = pair[i * n_sites + j] {
                        energy += e;
                    } else {
                        compatible = false;
                        break;
                    }
                }
                if !compatible {
                    continue;
                }
                let mut set = c.sites.clone();
                set.push(j);
                set.sort_unstable();
                if seen.insert(set.clone()) {
                    next.push(Candidate { sites: set, energy });
                }
            }
        }
        if next.is_empty() {
            break;
        }
        next.sort_by(|a, b| a.energy.total_cmp(&b.energy).then(a.sites.cmp(&b.sites)));
        let mut kept: Vec<(Candidate, Vec<f64>)> = Vec::new();
        for c in next {
            if kept.len() == s.beam_width {
                break;
            }
            let print = fingerprint(solute, sites, &c.sites);
            if kept
                .iter()
                .all(|(_, other)| !same_shape(&print, other, s.site_separation))
            {
                kept.push((c, print));
            }
        }
        beam = kept.into_iter().map(|(c, _)| c).collect();
        let mut arrangements = Vec::new();
        for c in beam.iter().take(s.candidates) {
            arrangements.push(assemble(solute, sites, c)?);
        }
        shells.push(Shell { n, arrangements });
    }
    Ok(shells)
}

/// The Coulomb energy of two waters, or `None` if they clash.
fn interaction(a: &Water, b: &Water, s: &Settings, r_h: f64, r_o: f64) -> Option<f64> {
    if a.oxygen.distance(&b.oxygen) < s.min_oxygen_separation {
        return None;
    }
    let mut energy = 0.0;
    for (za, pa, qa) in a.atoms() {
        for (zb, pb, qb) in b.atoms() {
            let ra = if za == 8 { r_o } else { r_h };
            let rb = if zb == 8 { r_o } else { r_h };
            let d = pa.distance(&pb);
            if d < floor_scale(za, zb, s) * (ra + rb) - 1e-9 {
                return None;
            }
            energy += qa * qb / d;
        }
    }
    Some(energy)
}

/// Sorted water-to-solute and water-to-water oxygen distances: invariant to
/// the order of the waters and to the solute's symmetry operations.
fn fingerprint(solute: &Molecule, sites: &[Water], set: &[usize]) -> Vec<f64> {
    let mut solute_part: Vec<f64> = set
        .iter()
        .flat_map(|&i| {
            solute
                .atoms
                .iter()
                .map(move |a| sites[i].oxygen.distance(&a.position))
        })
        .collect();
    solute_part.sort_by(f64::total_cmp);
    let mut water_part = Vec::new();
    for (k, &i) in set.iter().enumerate() {
        for &j in &set[k + 1..] {
            water_part.push(sites[i].oxygen.distance(&sites[j].oxygen));
        }
    }
    water_part.sort_by(f64::total_cmp);
    solute_part.extend(water_part);
    solute_part
}

fn same_shape(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
}

fn assemble(solute: &Molecule, sites: &[Water], c: &Candidate) -> Result<Arrangement> {
    // Waters in the order of their own field energy, best first.
    let mut order = c.sites.clone();
    order.sort_by(|&a, &b| sites[a].energy.total_cmp(&sites[b].energy).then(a.cmp(&b)));
    let waters: Vec<Water> = order.iter().map(|&i| sites[i]).collect();
    let mut atoms = solute.atoms.clone();
    for w in &waters {
        for (z, position, _) in w.atoms() {
            atoms.push(Atom { z, position });
        }
    }
    let molecule = Molecule::new(atoms, solute.charge, solute.multiplicity)?;
    Ok(Arrangement {
        waters,
        energy: c.energy,
        molecule,
    })
}

/// A uniformly distributed rotation (Shoemake's unit quaternion from three
/// uniforms), as a row-major matrix.
fn random_rotation(rng: &mut SplitMix64) -> [[f64; 3]; 3] {
    let (u1, u2, u3) = (rng.next_f64(), rng.next_f64(), rng.next_f64());
    let tau = std::f64::consts::TAU;
    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
    let (w, x, y, z) = (
        a * (tau * u2).sin(),
        a * (tau * u2).cos(),
        b * (tau * u3).sin(),
        b * (tau * u3).cos(),
    );
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn perpendiculars(u: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let seed = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = normalise(sub(seed, scale(u, dot(seed, u))));
    (e1, cross(u, e1))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalise(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / dot(a, a).sqrt())
}

fn to_point(a: [f64; 3]) -> Point {
    Point::bohr(a[0], a[1], a[2])
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "cluster_continuum.placement".into(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(z: u32, x: f64, y: f64, zc: f64) -> Atom {
        Atom {
            z,
            position: Point::angstrom(x, y, zc),
        }
    }

    fn charges(mol: &Molecule, q: &[f64]) -> PointCharges {
        PointCharges {
            charges: mol
                .atoms
                .iter()
                .map(|a| a.position)
                .zip(q.iter().copied())
                .collect(),
        }
    }

    fn hydroxide() -> (Molecule, PointCharges) {
        let mol =
            Molecule::new(vec![atom(8, 0.0, 0.0, 0.0), atom(1, 0.0, 0.0, 0.97)], -1, 1).unwrap();
        let q = charges(&mol, &[-1.3, 0.3]);
        (mol, q)
    }

    fn ammonium() -> (Molecule, PointCharges) {
        let d = 1.03 / 3.0_f64.sqrt();
        let mol = Molecule::new(
            vec![
                atom(7, 0.0, 0.0, 0.0),
                atom(1, d, d, d),
                atom(1, -d, -d, d),
                atom(1, -d, d, -d),
                atom(1, d, -d, -d),
            ],
            1,
            1,
        )
        .unwrap();
        let q = charges(&mol, &[-0.6, 0.4, 0.4, 0.4, 0.4]);
        (mol, q)
    }

    /// Acetate, planar, the carboxylate in the xz plane.
    fn acetate() -> (Molecule, PointCharges) {
        let mol = Molecule::new(
            vec![
                atom(6, 0.0, 0.0, 0.0),
                atom(8, 1.13, 0.0, 0.62),
                atom(8, -1.13, 0.0, 0.62),
                atom(6, 0.0, 0.0, -1.55),
                atom(1, 0.0, 1.03, -1.92),
                atom(1, 0.89, -0.51, -1.92),
                atom(1, -0.89, -0.51, -1.92),
            ],
            -1,
            1,
        )
        .unwrap();
        let q = charges(&mol, &[0.7, -0.8, -0.8, -0.3, 0.0667, 0.0667, 0.0666]);
        (mol, q)
    }

    fn place(mol: &Molecule, q: &PointCharges, settings: &Settings) -> Placement {
        run(&Ctx::new(), mol, |p: &[Point]| q.potential(p), settings).unwrap()
    }

    fn angstrom(bohr: f64) -> f64 {
        Length::bohr(bohr).as_angstrom()
    }

    /// The rigid water has the stated geometry.
    #[test]
    fn rigid_water_geometry() {
        let [o, h1, h2] = water(Point::bohr(1.0, 2.0, 3.0), [0.0, 0.0, 1.0], [1.0, 0.0, 0.3]);
        assert!((angstrom(o.distance(&h1)) - WATER_OH_ANGSTROM).abs() < 1e-12);
        assert!((angstrom(o.distance(&h2)) - WATER_OH_ANGSTROM).abs() < 1e-12);
        let a = [h1.x - o.x, h1.y - o.y, h1.z - o.z];
        let b = [h2.x - o.x, h2.y - o.y, h2.z - o.z];
        let angle = (dot(a, b) / dot(a, a).sqrt() / dot(b, b).sqrt())
            .acos()
            .to_degrees();
        assert!((angle - WATER_ANGLE_DEGREES).abs() < 1e-9);
    }

    /// OH⁻: the first water donates a hydrogen bond to the oxygen, roughly
    /// anti to the O–H, with its H at the 1.90 Å contact.
    #[test]
    fn hydroxide_first_water_donates_to_oxygen() {
        let (mol, q) = hydroxide();
        let p = place(&mol, &q, &Settings::default());
        assert_eq!(p.shells.len(), 3);
        let first = &p.shells[0].arrangements[0].waters[0];
        assert_eq!(first.host, 0);
        assert_eq!(first.contact, Contact::Donor);
        assert!(first.energy < 0.0);
        let near = first
            .hydrogens
            .iter()
            .map(|h| h.distance(&mol.atoms[0].position))
            .fold(f64::INFINITY, f64::min);
        assert!((angstrom(near) - 0.70 * (1.52 + 1.20)).abs() < 1e-6);
        // Every n has distinct candidates, each a valid molecule.
        for shell in &p.shells {
            assert!(!shell.arrangements.is_empty());
            for a in &shell.arrangements {
                assert_eq!(a.waters.len(), shell.n);
                assert_eq!(a.molecule.atoms.len(), 2 + 3 * shell.n);
                assert_eq!(a.molecule.charge, -1);
            }
        }
        // Three waters: all on the oxygen (donors), none on the hydrogen.
        let three = &p.shells[2].arrangements[0];
        assert!(three.waters.iter().all(|w| w.contact == Contact::Donor));
    }

    /// NH₄⁺: waters accept hydrogen bonds from the N–H hydrogens, the oxygen
    /// on the N–H axis at the 1.90 Å contact.
    #[test]
    fn ammonium_waters_accept_from_the_hydrogens() {
        let (mol, q) = ammonium();
        let p = place(&mol, &q, &Settings::default());
        for w in &p.shells[2].arrangements[0].waters {
            assert!(w.host >= 1, "host {}", w.host);
            assert!(matches!(w.contact, Contact::Aligned | Contact::Tilted));
            let d = angstrom(w.oxygen.distance(&mol.atoms[w.host].position));
            assert!((d - 0.70 * (1.20 + 1.52)).abs() < 1e-6);
            // Roughly on the N–H axis: N···O longer than N–H plus the contact.
            let n_o = angstrom(w.oxygen.distance(&mol.atoms[0].position));
            assert!(n_o > 2.6, "N···O {n_o}");
        }
        // Three waters on three different hydrogens.
        let hosts: BTreeSet<usize> = p.shells[2].arrangements[0]
            .waters
            .iter()
            .map(|w| w.host)
            .collect();
        assert_eq!(hosts.len(), 3);
    }

    /// Acetate: the first two waters hydrogen-bond to the carboxylate
    /// oxygens; candidates are distinct.
    #[test]
    fn acetate_waters_go_to_the_carboxylate() {
        let (mol, q) = acetate();
        let p = place(&mol, &q, &Settings::default());
        let two = &p.shells[1].arrangements[0];
        for w in &two.waters {
            assert!(w.host == 1 || w.host == 2, "host {}", w.host);
            assert_eq!(w.contact, Contact::Donor);
        }
        for shell in &p.shells {
            let a = &shell.arrangements;
            for i in 0..a.len() {
                for j in (i + 1)..a.len() {
                    let fi = fingerprint_of(&mol, &a[i]);
                    let fj = fingerprint_of(&mol, &a[j]);
                    assert!(!same_shape(&fi, &fj, Settings::default().site_separation));
                }
            }
            for k in 1..a.len() {
                assert!(a[k - 1].energy <= a[k].energy);
            }
        }
    }

    fn fingerprint_of(mol: &Molecule, a: &Arrangement) -> Vec<f64> {
        let idx: Vec<usize> = (0..a.waters.len()).collect();
        fingerprint(mol, &a.waters, &idx)
    }

    /// No water clashes with the solute or another water.
    #[test]
    fn arrangements_respect_the_clash_floors() {
        let (mol, q) = acetate();
        let s = Settings::default();
        let p = place(&mol, &q, &s);
        for shell in &p.shells {
            for a in &shell.arrangements {
                for (i, w) in a.waters.iter().enumerate() {
                    for (z, pw, _) in w.atoms() {
                        let rw = van_der_waals(z).unwrap();
                        for at in &mol.atoms {
                            let ra = van_der_waals(at.z).unwrap();
                            assert!(
                                pw.distance(&at.position)
                                    >= floor_scale(z, at.z, &s) * (rw + ra) - 1e-9
                            );
                        }
                    }
                    for v in &a.waters[i + 1..] {
                        assert!(w.oxygen.distance(&v.oxygen) >= s.min_oxygen_separation);
                    }
                }
            }
        }
    }

    /// One seed, one answer, bit for bit; another seed, another valid grid.
    #[test]
    fn placement_is_deterministic_per_seed() {
        let (mol, q) = acetate();
        let a = place(&mol, &q, &Settings::default());
        let b = place(&mol, &q, &Settings::default());
        assert_eq!(a, b);
        let c = place(
            &mol,
            &q,
            &Settings {
                seed: 7,
                ..Settings::default()
            },
        );
        assert_ne!(a.sites[0].oxygen, c.sites[0].oxygen);
        let w = &c.shells[0].arrangements[0].waters[0];
        assert!(w.host == 1 || w.host == 2);
    }

    /// Li⁺: the oxygen coordinates the metal with the dipole pointing away,
    /// and three waters spread around it.
    #[test]
    fn lithium_waters_coordinate_with_the_oxygen() {
        let mol = Molecule::new(vec![atom(3, 0.0, 0.0, 0.0)], 1, 1).unwrap();
        let q = charges(&mol, &[1.0]);
        let p = place(&mol, &q, &Settings::default());
        let three = &p.shells[2].arrangements[0];
        for w in &three.waters {
            assert_eq!(w.contact, Contact::Aligned);
            let d = angstrom(w.oxygen.distance(&mol.atoms[0].position));
            assert!((d - 0.70 * (1.82 + 1.52)).abs() < 1e-6);
        }
        // Mutual repulsion of the dipoles opens the O–Li–O angles well past
        // the 2.5 Å O···O floor.
        let o: Vec<Point> = three.waters.iter().map(|w| w.oxygen).collect();
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(angstrom(o[i].distance(&o[j])) > 3.5);
            }
        }
    }

    /// A water as the solute builds the water clusters of the cluster cycle:
    /// one more water makes the hydrogen-bonded dimer.
    #[test]
    fn water_as_solute_gives_the_hydrogen_bonded_dimer() {
        let [o, h1, h2] = water(Point::bohr(0.0, 0.0, 0.0), [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let mol = Molecule::new(
            vec![
                Atom { z: 8, position: o },
                Atom { z: 1, position: h1 },
                Atom { z: 1, position: h2 },
            ],
            0,
            1,
        )
        .unwrap();
        let q = charges(
            &mol,
            &[
                TIP3P_OXYGEN_CHARGE,
                TIP3P_HYDROGEN_CHARGE,
                TIP3P_HYDROGEN_CHARGE,
            ],
        );
        let p = place(&mol, &q, &Settings::default());
        let w = &p.shells[0].arrangements[0].waters[0];
        let oo = angstrom(w.oxygen.distance(&o));
        assert!(oo > 2.6 && oo < 3.0, "O···O {oo}");
        assert!(w.energy < 0.0);
    }

    #[test]
    fn bad_settings_and_closures_are_refused() {
        let (mol, q) = hydroxide();
        let ctx = Ctx::new();
        let bad = Settings {
            contact_scale: 0.9,
            ..Settings::default()
        };
        assert!(run(&ctx, &mol, |p: &[Point]| q.potential(p), &bad).is_err());
        let short = |p: &[Point]| Ok(vec![0.0; p.len() - 1]);
        assert!(run(&ctx, &mol, short, &Settings::default()).is_err());
        let nan = |p: &[Point]| Ok(vec![f64::NAN; p.len()]);
        assert!(run(&ctx, &mol, nan, &Settings::default()).is_err());
    }
}
