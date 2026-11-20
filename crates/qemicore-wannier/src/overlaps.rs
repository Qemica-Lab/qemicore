//! The inputs of a Wannier construction, computed from Bloch states on a full
//! uniform mesh: finite-difference vectors and weights, the overlaps between
//! neighbouring periodic parts, and the projections onto trial functions.
//!
//! # Finite-difference vectors
//!
//! Derivatives with respect to `k` are taken between mesh neighbours
//! `k → k + b`, with `b = Σ_i s_i B_i/N_i` an integer combination of the mesh
//! steps and weights `w_b` that satisfy the completeness relation of Marzari
//! and Vanderbilt (1997, Appendix B),
//!
//! ```text
//! Σ_b w_b b_α b_β = δ_αβ .
//! ```
//!
//! [`shells`] first searches shells of equal `|b|` in increasing order, adding
//! a shell when it is linearly independent of those already taken and solving
//! for one weight per shell, and accepts the result when the relation holds
//! with positive weights: six vectors for a simple cubic mesh, eight for
//! body-centred steps, twelve for face-centred ones, eight for hexagonal ones.
//! When that search fails — a triclinic mesh, an accidental coincidence of
//! lengths — it falls back to a construction that always exists with positive
//! weights: for an obtuse superbase `v₀ … v₃` of the supercell lattice (four
//! vectors summing to zero with no positive mutual scalar product, reached by
//! Selling's reduction), the six reciprocal vectors `e_ij` orthogonal to the
//! other two superbase vectors satisfy `Σ_{i<j} (−v_i·v_j) e_ij e_ijᵀ = (2π)²`.
//! Either way the relation is then evaluated numerically and the mesh is
//! refused when it is not met to [`COMPLETENESS`]. A direction with a single
//! mesh point takes the whole reciprocal lattice vector as its step, which is
//! the single-point formula of the same finite difference.
//!
//! # Overlaps
//!
//! `M_mn^{(k,b)} = ⟨u_mk|u_n,k+b⟩`. With the periodic parts stored relative to
//! mesh points in `[0, 1)` ([`crate::bloch`]), a neighbour outside that range
//! is `k + b = k' + G₀` and `u_{n,k+b}(r) = exp(−i G₀·r) u_{nk'}(r)`, so
//! `M_mn = Σ_G c_m^k(G)* c_n^{k'}(G + G₀)`. By construction
//! `M^{(k+b,−b)} = M^{(k,b)†}`.
//!
//! # Projections
//!
//! `A_mn^{(k)} = ⟨ψ_mk|g_n⟩` for trial functions `g_n`: real-harmonic
//! Gaussians `r^l exp(−r²/2σ²) Y_lm` at given centres, pseudo-atomic orbitals
//! of the pseudopotential files, and real linear combinations of either (an
//! sp³ hybrid, a bond orbital). Both have closed plane-wave forms,
//! `⟨k+G|g⟩ = (4π/√Ω)(−i)^l R_lm(q) g̃(|q|) exp(−i q·τ)` with `q = k + G`,
//! `R_lm` the real solid harmonic and `g̃` the radial transform — for the
//! normalised Gaussian `√(π/2) σ^{2l+3} exp(−σ²q²/2)` over its norm. The
//! harmonics are indexed as the plane-wave engine indexes them: `l = 1` is
//! `x, y, z`; `l = 2` is `xy, yz, 2z²−x²−y², xz, x²−y²`.

use std::collections::HashMap;
use std::ops::Range;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pbc::Lattice;
use qemicore_pw::{basis::Cell, hamiltonian::inner, species::solid_harmonics};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::{Bloch, mesh_coordinates, mesh_points},
    linear::{CMatrix, dot3, invalid, numeric, solve_real, unsupported},
};

/// Largest accepted deviation of `Σ_b w_b b_α b_β` from `δ_αβ`.
pub const COMPLETENESS: f64 = 1e-10;

/// Largest number of Wannier functions (trial functions) accepted.
pub const MAX_WANNIER: usize = 64;

/// Integer search radius, in mesh steps, of the shell search.
const SEARCH_RADIUS: i32 = 3;

/// Largest number of shells the search examines.
const MAX_SHELLS: usize = 12;

/// One finite-difference vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BVector {
    /// Integer multiples of the three mesh steps `B_i/N_i`.
    pub steps: [i32; 3],
    /// Cartesian components in inverse Bohr.
    pub cartesian: [f64; 3],
    /// Weight `w_b` in Bohr².
    pub weight: f64,
}

/// How a set of finite-difference vectors was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Construction {
    /// Shells of equal length in increasing order, one weight per shell.
    ShellSearch,
    /// The six vector pairs of an obtuse superbase of the supercell lattice.
    ObtuseSuperbase,
}

/// Finite-difference vectors and weights of a mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Shells {
    /// The vectors; every `b` is accompanied by `−b` with the same weight.
    pub vectors: Vec<BVector>,
    /// Which construction produced them.
    pub construction: Construction,
    /// Largest `|Σ_b w_b b_α b_β − δ_αβ|` evaluated from the returned vectors.
    pub completeness: f64,
}

impl Shells {
    /// `Σ_b w_b` in Bohr².
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        let mut total = 0.0;
        for b in &self.vectors {
            total += b.weight;
        }
        total
    }

    /// Index of `−b` for the vector at `index`.
    #[must_use]
    pub fn opposite(&self, index: usize) -> usize {
        let target = self.vectors[index].steps.map(|s| -s);
        self.vectors
            .iter()
            .position(|b| b.steps == target)
            .unwrap_or(index)
    }
}

fn completeness(vectors: &[BVector]) -> f64 {
    let mut worst: f64 = 0.0;
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut total = 0.0;
            for b in vectors {
                total += b.weight * b.cartesian[alpha] * b.cartesian[beta];
            }
            let target = if alpha == beta { 1.0 } else { 0.0 };
            worst = worst.max((total - target).abs());
        }
    }
    worst
}

/// The six independent components of `Σ_{b∈shell} b bᵀ`.
fn shell_tensor(shell: &[([i32; 3], [f64; 3])], scale: f64) -> [f64; 6] {
    let mut t = [0.0; 6];
    for (_, b) in shell {
        let v = b.map(|x| x * scale);
        t[0] += v[0] * v[0];
        t[1] += v[1] * v[1];
        t[2] += v[2] * v[2];
        t[3] += v[0] * v[1];
        t[4] += v[1] * v[2];
        t[5] += v[2] * v[0];
    }
    t
}

fn shell_search(steps: &[[f64; 3]; 3], supercell: &[[f64; 3]; 3]) -> Option<Vec<BVector>> {
    let step = |s: [i32; 3]| -> [f64; 3] {
        std::array::from_fn(|axis| {
            (f64::from(s[0]) * steps[0][axis] + f64::from(s[1]) * steps[1][axis])
                + f64::from(s[2]) * steps[2][axis]
        })
    };
    let mut all: Vec<([i32; 3], [f64; 3], f64)> = Vec::new();
    for s0 in -SEARCH_RADIUS..=SEARCH_RADIUS {
        for s1 in -SEARCH_RADIUS..=SEARCH_RADIUS {
            for s2 in -SEARCH_RADIUS..=SEARCH_RADIUS {
                let s = [s0, s1, s2];
                if s != [0, 0, 0] {
                    let b = step(s);
                    all.push((s, b, dot3(b, b)));
                }
            }
        }
    }
    all.sort_by(|p, q| p.2.total_cmp(&q.2).then(p.0.cmp(&q.0)));
    // A shell is complete only when the sphere through it lies inside the
    // enumerated box: the planes s_i = ±(radius + 1) are at distance
    // 2π (radius + 1)/|A_i| for supercell vector A_i.
    let longest = supercell
        .iter()
        .map(|a| dot3(*a, *a).sqrt())
        .fold(0.0, f64::max);
    let safe = std::f64::consts::TAU * f64::from(SEARCH_RADIUS + 1) / longest * (1.0 - 1e-9);
    let shortest = all.first()?.2.sqrt();
    let scale = 1.0 / shortest;
    let mut shells: Vec<Vec<([i32; 3], [f64; 3])>> = Vec::new();
    let mut current = f64::NEG_INFINITY;
    for (s, b, length2) in all {
        if length2.sqrt() >= safe {
            break;
        }
        if length2 - current > 1e-8 * length2 {
            if shells.len() == MAX_SHELLS {
                break;
            }
            shells.push(Vec::new());
            current = length2;
        }
        if let Some(shell) = shells.last_mut() {
            shell.push((s, b));
        }
    }
    let target = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let mut chosen: Vec<usize> = Vec::new();
    for candidate in 0..shells.len() {
        let mut trial = chosen.clone();
        trial.push(candidate);
        if trial.len() > 6 {
            break;
        }
        let tensors: Vec<[f64; 6]> = trial
            .iter()
            .map(|&s| shell_tensor(&shells[s], scale))
            .collect();
        let n = trial.len();
        let normal: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..6).map(|c| tensors[i][c] * tensors[j][c]).sum())
                    .collect()
            })
            .collect();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (0..6).map(|c| tensors[i][c] * target[c]).sum())
            .collect();
        // A shell whose tensor depends linearly on those already taken adds
        // nothing and is skipped.
        let Some(weights) = solve_real(normal, rhs, 1e-10) else {
            continue;
        };
        let residual = (0..6)
            .map(|c| {
                let fitted: f64 = (0..n).map(|i| weights[i] * tensors[i][c]).sum();
                (fitted - target[c]).abs()
            })
            .fold(0.0, f64::max);
        if residual < 1e-9 {
            if weights.iter().any(|&w| w <= 1e-12) {
                // Complete only with a vanishing or negative weight: leave
                // this shell out and keep looking.
                continue;
            }
            let mut out = Vec::new();
            for (&shell, &w) in trial.iter().zip(&weights) {
                for &(s, b) in &shells[shell] {
                    out.push(BVector {
                        steps: s,
                        cartesian: b,
                        weight: w * scale * scale,
                    });
                }
            }
            return Some(out);
        }
        chosen = trial;
    }
    None
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn superbase(supercell: &[[f64; 3]; 3]) -> Option<Vec<BVector>> {
    let mut v = [
        [
            -(supercell[0][0] + supercell[1][0] + supercell[2][0]),
            -(supercell[0][1] + supercell[1][1] + supercell[2][1]),
            -(supercell[0][2] + supercell[1][2] + supercell[2][2]),
        ],
        supercell[0],
        supercell[1],
        supercell[2],
    ];
    let scale = v.iter().map(|x| dot3(*x, *x)).fold(0.0, f64::max);
    // Selling's reduction: while two superbase vectors make an acute angle,
    // negate one and add it to the two vectors not involved.
    let mut reduced = false;
    for _ in 0..10_000 {
        let mut acute = None;
        'search: for i in 0..4 {
            for j in i + 1..4 {
                if dot3(v[i], v[j]) > 1e-12 * scale {
                    acute = Some((i, j));
                    break 'search;
                }
            }
        }
        let Some((i, j)) = acute else {
            reduced = true;
            break;
        };
        let vi = v[i];
        for (index, vector) in v.iter_mut().enumerate() {
            if index == i {
                *vector = vi.map(|x| -x);
            } else if index != j {
                for axis in 0..3 {
                    vector[axis] += vi[axis];
                }
            }
        }
    }
    if !reduced {
        return None;
    }
    let tau = std::f64::consts::TAU;
    let mut out = Vec::new();
    for i in 0..4 {
        for j in i + 1..4 {
            let weight = -dot3(v[i], v[j]) / (tau * tau);
            if weight <= 1e-12 * scale / (tau * tau) {
                continue;
            }
            let others: Vec<usize> = (0..4).filter(|&x| x != i && x != j).collect();
            let normal = cross(v[others[0]], v[others[1]]);
            let e = normal.map(|x| x * tau / dot3(v[i], normal));
            #[allow(clippy::cast_possible_truncation)] // Small integers by construction.
            let steps: [i32; 3] =
                std::array::from_fn(|axis| (dot3(e, supercell[axis]) / tau).round() as i32);
            for sign in [1.0, -1.0] {
                #[allow(clippy::cast_possible_truncation)]
                let signed = steps.map(|s| s * sign as i32);
                out.push(BVector {
                    steps: signed,
                    cartesian: e.map(|x| x * sign),
                    weight: 0.5 * weight,
                });
            }
        }
    }
    Some(out)
}

/// Finite-difference vectors and weights for a full mesh on `lattice`.
///
/// # Errors
/// Refuses an empty or oversized mesh, and a mesh for which neither
/// construction meets the completeness relation to [`COMPLETENESS`].
pub fn shells(lattice: &Lattice, mesh: [usize; 3]) -> Result<Shells> {
    mesh_points(mesh)?;
    let cell = Cell::new(*lattice);
    let direct = cell.direct();
    let mut unit = [[0.0; 3]; 3];
    for (axis, row) in unit.iter_mut().enumerate() {
        row[axis] = 1.0 / mesh[axis] as f64;
    }
    let steps = unit.map(|n| cell.reciprocal(n));
    let supercell: [[f64; 3]; 3] = std::array::from_fn(|i| direct[i].map(|x| x * mesh[i] as f64));
    let (mut vectors, construction) = match shell_search(&steps, &supercell) {
        Some(found) => (found, Construction::ShellSearch),
        None => (
            superbase(&supercell).ok_or_else(|| {
                numeric(
                    "qemicore_wannier::overlaps::shells",
                    "the superbase reduction of the supercell lattice did not terminate",
                )
            })?,
            Construction::ObtuseSuperbase,
        ),
    };
    // The integer steps are authoritative: rebuild the Cartesian vectors from
    // them so that both constructions give exactly ±pairs.
    for b in &mut vectors {
        b.cartesian = std::array::from_fn(|axis| {
            (f64::from(b.steps[0]) * steps[0][axis] + f64::from(b.steps[1]) * steps[1][axis])
                + f64::from(b.steps[2]) * steps[2][axis]
        });
    }
    let paired = vectors.iter().all(|b| {
        let target = b.steps.map(|s| -s);
        vectors
            .iter()
            .any(|other| other.steps == target && other.weight.to_bits() == b.weight.to_bits())
    });
    let measured = completeness(&vectors);
    let positive = vectors.iter().all(|b| b.weight > 0.0);
    if !paired || !positive || measured.is_nan() || measured > COMPLETENESS {
        return Err(numeric(
            "qemicore_wannier::overlaps::shells",
            format!(
                "no set of finite-difference vectors with positive weights meets the completeness relation for mesh {mesh:?} (deviation {measured:e})"
            ),
        ));
    }
    Ok(Shells {
        vectors,
        construction,
        completeness: measured,
    })
}

/// One primitive trial function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Primitive {
    /// `r^l exp(−r²/2σ²) Y_lm(r̂)`, normalised, at a fractional position.
    Gaussian {
        /// Centre in fractional coordinates of the cell.
        centre: [f64; 3],
        /// Angular momentum, at most 2.
        l: usize,
        /// Index `0..2l+1` of the real harmonic (see the module docs).
        m: usize,
        /// Width `σ` in Bohr.
        width: f64,
    },
    /// A pseudo-atomic orbital of the pseudopotential of one atom.
    PseudoAtomic {
        /// Index of the atom.
        site: usize,
        /// Index into the pseudo-atomic orbitals of its species.
        orbital: usize,
        /// Index `0..2l+1` of the real harmonic.
        m: usize,
    },
}

/// A trial function: a real linear combination of primitives.
#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    /// Coefficient and primitive of every term.
    pub terms: Vec<(f64, Primitive)>,
}

impl Trial {
    /// A single Gaussian with a real harmonic.
    #[must_use]
    pub fn gaussian(centre: [f64; 3], l: usize, m: usize, width: f64) -> Self {
        Self {
            terms: vec![(
                1.0,
                Primitive::Gaussian {
                    centre,
                    l,
                    m,
                    width,
                },
            )],
        }
    }

    /// A single pseudo-atomic orbital.
    #[must_use]
    pub fn atomic(site: usize, orbital: usize, m: usize) -> Self {
        Self {
            terms: vec![(1.0, Primitive::PseudoAtomic { site, orbital, m })],
        }
    }

    /// The four sp³ hybrids of Gaussians at one centre, pointing along
    /// `(1,1,1)`, `(1,−1,−1)`, `(−1,1,−1)` and `(−1,−1,1)`, each multiplied by
    /// `orientation` (use `−1.0` for the other sublattice of a diamond
    /// structure).
    #[must_use]
    pub fn sp3(centre: [f64; 3], width: f64, orientation: f64) -> [Self; 4] {
        let signs = [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        signs.map(|sign| {
            let mut terms = vec![(
                0.5,
                Primitive::Gaussian {
                    centre,
                    l: 0,
                    m: 0,
                    width,
                },
            )];
            for (m, s) in sign.iter().enumerate() {
                terms.push((
                    0.5 * s * orientation,
                    Primitive::Gaussian {
                        centre,
                        l: 1,
                        m,
                        width,
                    },
                ));
            }
            Self { terms }
        })
    }
}

/// Overlaps, projections and the finite-difference vectors they belong to.
#[derive(Debug, Clone)]
pub struct Overlaps {
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Finite-difference vectors and weights.
    pub shells: Shells,
    /// `neighbours[k][b]`: mesh index of `k + b` folded into the mesh.
    pub neighbours: Vec<Vec<usize>>,
    /// `m[k][b]`: the overlap matrix `⟨u_mk|u_n,k+b⟩` over the band group.
    pub m: Vec<Vec<CMatrix>>,
    /// `a[k]`: the projections `⟨ψ_mk|g_n⟩`, bands by trial functions.
    pub a: Vec<CMatrix>,
    /// `frame[k]`: the states the rows of `m` and `a` refer to, as columns
    /// over all bands of the Bloch set — a selection of bands for an isolated
    /// group, the optimal subspace after disentanglement.
    pub frame: Vec<CMatrix>,
    /// Centres of the trial functions, Cartesian, in Bohr.
    pub centres: Vec<[f64; 3]>,
}

impl Overlaps {
    /// Number of states per mesh point (rows of `a`).
    #[must_use]
    pub fn states(&self) -> usize {
        self.a.first().map_or(0, CMatrix::rows)
    }

    /// Number of trial functions (columns of `a`).
    #[must_use]
    pub fn trials(&self) -> usize {
        self.a.first().map_or(0, CMatrix::cols)
    }
}

/// Mesh index and reciprocal-lattice shift `G₀` of `k + b`.
pub(crate) fn neighbour(mesh: [usize; 3], k: usize, steps: [i32; 3]) -> (usize, [i32; 3]) {
    let c = mesh_coordinates(mesh, k);
    let mut folded = [0_usize; 3];
    let mut shift = [0_i32; 3];
    for axis in 0..3 {
        let n = i64::try_from(mesh[axis]).unwrap_or(i64::MAX);
        let moved = i64::try_from(c[axis]).unwrap_or(0) + i64::from(steps[axis]);
        folded[axis] = usize::try_from(moved.rem_euclid(n)).unwrap_or(0);
        shift[axis] = i32::try_from(moved.div_euclid(n)).unwrap_or(0);
    }
    (
        (folded[0] * mesh[1] + folded[1]) * mesh[2] + folded[2],
        shift,
    )
}

/// `Γ(l + 3/2)` for `l ≤ 2`.
fn gamma_half(l: usize) -> f64 {
    let root_pi = std::f64::consts::PI.sqrt();
    match l {
        0 => 0.5 * root_pi,
        1 => 0.75 * root_pi,
        _ => 1.875 * root_pi,
    }
}

/// `(−i)^l`.
fn turn(l: usize) -> Complex {
    match l % 4 {
        0 => Complex::ONE,
        1 => Complex::new(0.0, -1.0),
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::I,
    }
}

fn check_trials(bloch: &Bloch, trials: &[Trial]) -> Result<()> {
    for trial in trials {
        if trial.terms.is_empty() || trial.terms.iter().any(|(c, _)| !c.is_finite()) {
            return Err(invalid(
                "wannier.trials",
                "a trial function needs at least one term and finite coefficients",
            ));
        }
        for (_, primitive) in &trial.terms {
            match *primitive {
                Primitive::Gaussian {
                    centre,
                    l,
                    m,
                    width,
                } => {
                    let fine = centre.iter().all(|x| x.is_finite())
                        && width.is_finite()
                        && width > 0.0
                        && l <= 2
                        && m <= 2 * l;
                    if !fine {
                        return Err(invalid(
                            "wannier.trials",
                            "a Gaussian trial function needs a finite centre, a positive width, l ≤ 2 and m ≤ 2l",
                        ));
                    }
                }
                Primitive::PseudoAtomic { site, orbital, m } => {
                    let atoms = bloch.atoms().ok_or_else(|| {
                        unsupported(
                            "a pseudo-atomic trial function for states that carry no atoms",
                            "pseudo-atomic orbitals exist only for states computed by bloch::run; use Gaussian trial functions",
                        )
                    })?;
                    let l = atoms
                        .sites
                        .get(site)
                        .and_then(|s| atoms.species[s.species].orbitals().get(orbital))
                        .map(|o| o.l);
                    match l {
                        Some(l) if l <= 2 && m <= 2 * l => {}
                        _ => {
                            return Err(invalid(
                                "wannier.trials",
                                "a pseudo-atomic trial function names a site, orbital or harmonic that does not exist (l ≤ 2)",
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Cartesian centre of a trial function: the mean of its primitives' centres
/// weighted by the magnitude of their coefficients.
fn trial_centre(bloch: &Bloch, cell: &Cell, trial: &Trial) -> [f64; 3] {
    let mut centre = [0.0; 3];
    let mut norm = 0.0;
    for (coefficient, primitive) in &trial.terms {
        let fractional = match *primitive {
            Primitive::Gaussian { centre, .. } => centre,
            Primitive::PseudoAtomic { site, .. } => bloch
                .atoms()
                .map_or([0.0; 3], |atoms| atoms.sites[site].fractional),
        };
        let position = cell.position(fractional);
        for axis in 0..3 {
            centre[axis] += coefficient.abs() * position[axis];
        }
        norm += coefficient.abs();
    }
    centre.map(|x| x / norm.max(f64::MIN_POSITIVE))
}

/// `⟨k+G|g⟩` of one trial function for every plane wave of mesh point `k`.
fn trial_column(bloch: &Bloch, cell: &Cell, k: usize, trial: &Trial) -> Vec<Complex> {
    let kpoint = bloch.kpoint(k);
    let prefactor = 4.0 * std::f64::consts::PI / cell.volume().sqrt();
    let modes = bloch.modes(k);
    let mut column = vec![Complex::ZERO; modes.len()];
    for (coefficient, primitive) in &trial.terms {
        let (fractional, l, m) = match *primitive {
            Primitive::Gaussian { centre, l, m, .. } => (centre, l, m),
            Primitive::PseudoAtomic { site, orbital, m } => {
                let Some(atoms) = bloch.atoms() else { continue };
                let s = &atoms.sites[site];
                (
                    s.fractional,
                    atoms.species[s.species].orbitals()[orbital].l,
                    m,
                )
            }
        };
        let phase_turn = turn(l);
        for (value, n) in column.iter_mut().zip(modes) {
            let shifted: [f64; 3] = std::array::from_fn(|a| f64::from(n[a]) + kpoint[a]);
            let q = cell.reciprocal(shifted);
            let length = dot3(q, q).sqrt();
            let radial = match *primitive {
                Primitive::Gaussian { width, l, .. } => {
                    let power = i32::try_from(2 * l + 3).unwrap_or(3);
                    let norm = (0.5 * gamma_half(l) * width.powi(power)).sqrt();
                    (0.5 * std::f64::consts::PI).sqrt()
                        * width.powi(power)
                        * (-0.5 * width * width * length * length).exp()
                        / norm
                }
                Primitive::PseudoAtomic { site, orbital, .. } => {
                    bloch.atoms().map_or(0.0, |atoms| {
                        atoms.species[atoms.sites[site].species].orbital_form(orbital, length)
                    })
                }
            };
            let angle = std::f64::consts::TAU * dot3(shifted, fractional);
            let harmonic = solid_harmonics(l, q)[m].0;
            let amplitude = coefficient * prefactor * harmonic * radial;
            *value += (Complex::new(angle.cos(), -angle.sin()) * phase_turn).scale(amplitude);
        }
    }
    column
}

/// Compute the finite-difference vectors of the mesh of `bloch`, the overlap
/// matrices of the band group `bands` between every mesh point and its
/// neighbours, and the projections of that group onto `trials`.
///
/// # Errors
/// Refuses an empty band range or one outside the Bloch set, no trial
/// function, more trial functions than bands or than [`MAX_WANNIER`],
/// malformed trial functions, pseudo-atomic trial functions for states without
/// atoms, and a mesh without a complete set of finite-difference vectors;
/// propagates memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // Checks, neighbour tables, then one block of overlaps and projections per mesh point.
pub fn run(ctx: &Ctx, bloch: &Bloch, bands: Range<usize>, trials: &[Trial]) -> Result<Overlaps> {
    ctx.check_cancelled()?;
    if bands.is_empty() || bands.end > bloch.bands() {
        return Err(invalid(
            "wannier.bands",
            format!(
                "band range {bands:?} must be nonempty and inside the {} bands of the Bloch set",
                bloch.bands()
            ),
        ));
    }
    let count = bands.len();
    if trials.is_empty() || trials.len() > count || trials.len() > MAX_WANNIER {
        return Err(invalid(
            "wannier.trials",
            format!(
                "{} trial functions for {count} bands: need between 1 and min(bands, {MAX_WANNIER})",
                trials.len()
            ),
        ));
    }
    check_trials(bloch, trials)?;
    let mesh = bloch.mesh();
    let shells = shells(bloch.lattice(), mesh)?;
    let points = bloch.kpoints();
    let per_point = (shells.vectors.len() * count * count + count * trials.len()) as u64 * 16;
    ctx.memory().check(points as u64 * per_point)?;
    let cell = bloch.cell();
    let lookup: Vec<HashMap<[i32; 3], usize>> = (0..points)
        .into_par_iter()
        .map(|k| {
            bloch
                .modes(k)
                .iter()
                .enumerate()
                .map(|(index, n)| (*n, index))
                .collect()
        })
        .collect();
    let neighbours: Vec<Vec<(usize, [i32; 3])>> = (0..points)
        .map(|k| {
            shells
                .vectors
                .iter()
                .map(|b| neighbour(mesh, k, b.steps))
                .collect()
        })
        .collect();
    let computed: Vec<(Vec<CMatrix>, CMatrix)> = (0..points)
        .into_par_iter()
        .map(|k| {
            ctx.check_cancelled()?;
            let modes = bloch.modes(k);
            let mut matrices = Vec::with_capacity(shells.vectors.len());
            for &(other, shift) in &neighbours[k] {
                // Index in the neighbour's sphere of G + G₀ for every G here.
                let partner: Vec<Option<usize>> = modes
                    .iter()
                    .map(|n| {
                        let moved = [n[0] + shift[0], n[1] + shift[1], n[2] + shift[2]];
                        lookup[other].get(&moved).copied()
                    })
                    .collect();
                let mut matrix = CMatrix::zeros(count, count);
                for (column, band) in bands.clone().enumerate() {
                    let right = bloch.coefficients(other, band);
                    for (row, left_band) in bands.clone().enumerate() {
                        let left = bloch.coefficients(k, left_band);
                        let mut total = Complex::ZERO;
                        for (g, slot) in partner.iter().enumerate() {
                            if let Some(index) = *slot {
                                total += left[g].conj() * right[index];
                            }
                        }
                        matrix.set(row, column, total);
                    }
                }
                matrices.push(matrix);
            }
            let mut projections = CMatrix::zeros(count, trials.len());
            for (column, trial) in trials.iter().enumerate() {
                let g = trial_column(bloch, &cell, k, trial);
                for (row, band) in bands.clone().enumerate() {
                    projections.set(row, column, inner(bloch.coefficients(k, band), &g));
                }
            }
            Ok((matrices, projections))
        })
        .collect::<Result<_>>()?;
    let mut m = Vec::with_capacity(points);
    let mut a = Vec::with_capacity(points);
    for (matrices, projections) in computed {
        m.push(matrices);
        a.push(projections);
    }
    let mut selection = CMatrix::zeros(bloch.bands(), count);
    for (column, band) in bands.enumerate() {
        selection.set(band, column, Complex::ONE);
    }
    Ok(Overlaps {
        mesh,
        shells,
        neighbours: neighbours
            .into_iter()
            .map(|row| row.into_iter().map(|(index, _)| index).collect())
            .collect(),
        m,
        a,
        frame: vec![selection; points],
        centres: trials
            .iter()
            .map(|trial| trial_centre(bloch, &cell, trial))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;
    use qemicore_common::units::Length;

    /// One trivial band over a cube of plane waves at Γ: enough to ask for
    /// the plane-wave form of a trial function.
    fn carrier(ctx: &Ctx, side: f64, nmax: i32) -> Bloch {
        let lattice = Lattice::new(
            [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]].map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        let mut modes = Vec::new();
        for n0 in -nmax..=nmax {
            for n1 in -nmax..=nmax {
                for n2 in -nmax..=nmax {
                    modes.push([n0, n1, n2]);
                }
            }
        }
        let mut band = vec![Complex::ZERO; modes.len()];
        band[0] = Complex::ONE;
        let grid = [(2 * nmax + 2) as usize; 3];
        Bloch::new(
            ctx,
            lattice,
            [1, 1, 1],
            grid,
            vec![vec![0.0]],
            vec![vec![1.0]],
            vec![modes],
            vec![vec![band]],
        )
        .unwrap()
    }

    #[test]
    fn gaussian_trial_functions_have_their_closed_real_space_form_and_unit_norm() {
        let ctx = Ctx::new();
        let (side, sigma) = (9.0, 0.8_f64);
        let bloch = carrier(&ctx, side, 12);
        let cell = bloch.cell();
        let centre = [0.3, -0.1, 0.2];
        let origin = cell.position(centre);
        let mut columns = Vec::new();
        for l in 0..=2_usize {
            for m in 0..=2 * l {
                let trial = Trial::gaussian(centre, l, m, sigma);
                let column = trial_column(&bloch, &cell, 0, &trial);
                // g(r) = Ω^{-1/2} Σ_G ⟨G|g⟩ exp(i G·r) against the function
                // itself, N r^l exp(−r²/2σ²) Y_lm with ∫ g² = 1.
                let norm = 1.0 / (0.5 * gamma_half(l) * sigma.powi(2 * l as i32 + 3)).sqrt();
                for offset in [[0.4, 0.2, -0.3], [-0.6, 0.5, 0.1], [0.1, -0.2, 0.9]] {
                    let r: [f64; 3] = std::array::from_fn(|a| origin[a] + offset[a]);
                    let mut value = Complex::ZERO;
                    for (z, n) in column.iter().zip(bloch.modes(0)) {
                        let angle = dot3(cell.reciprocal(n.map(f64::from)), r);
                        value += *z * Complex::new(angle.cos(), angle.sin());
                    }
                    let value = value.scale(1.0 / cell.volume().sqrt());
                    let radius2 = dot3(offset, offset);
                    let expected = norm
                        * (-0.5 * radius2 / (sigma * sigma)).exp()
                        * solid_harmonics(l, offset)[m].0;
                    assert!(
                        (value.re - expected).abs() < 1e-8 && value.im.abs() < 1e-8,
                        "l={l} m={m}: {value:?} vs {expected}"
                    );
                }
                columns.push(column);
            }
        }
        // The nine functions are orthonormal.
        for (a, left) in columns.iter().enumerate() {
            for (b, right) in columns.iter().enumerate() {
                let overlap = inner(left, right);
                let target = f64::from(u8::from(a == b));
                assert!((overlap.re - target).abs() < 1e-8 && overlap.im.abs() < 1e-8);
            }
        }
        // An sp³ hybrid is normalised and points along its direction.
        let hybrids = Trial::sp3(centre, sigma, 1.0);
        let column = trial_column(&bloch, &cell, 0, &hybrids[1]);
        assert!((inner(&column, &column).re - 1.0).abs() < 1e-8);
        let value_at = |direction: [f64; 3]| -> f64 {
            let r: [f64; 3] = std::array::from_fn(|a| origin[a] + 0.5 * direction[a]);
            let mut value = Complex::ZERO;
            for (z, n) in column.iter().zip(bloch.modes(0)) {
                let angle = dot3(cell.reciprocal(n.map(f64::from)), r);
                value += *z * Complex::new(angle.cos(), angle.sin());
            }
            value.re
        };
        assert!(value_at([1.0, -1.0, -1.0]) > value_at([-1.0, 1.0, 1.0]).abs());
    }

    #[test]
    fn a_neighbour_across_the_zone_boundary_carries_its_reciprocal_shift() {
        assert_eq!(neighbour([4, 4, 4], 0, [1, 0, 0]), (16, [0, 0, 0]));
        // Mesh point (3, 0, 2) stepped by (1, −1, 2) is (0, 3, 0) with G₀ = (1, −1, 1).
        assert_eq!(neighbour([4, 4, 4], 50, [1, -1, 2]), (3 * 4, [1, -1, 1]));
        // A single-point direction steps by a whole reciprocal vector.
        assert_eq!(neighbour([3, 1, 1], 2, [0, 1, -1]), (2, [0, 1, -1]));
    }
}
