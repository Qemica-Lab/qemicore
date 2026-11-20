//! Two-scale Brillouin-zone quadrature: a self-consistent density from a
//! coarse k mesh, the Fermi surface from a dense one.
//!
//! # Idea
//!
//! The Kohn–Sham energy is stationary in the density, so the density error of
//! a coarse mesh enters the energy only at second order. The first-order error
//! of a metal's coarse quadrature sits in the occupation-weighted band energy
//! and the smearing entropy — the terms that sample the Fermi surface. Here
//! the converged coarse ground state's bands are interpolated onto a dense
//! mesh, the Fermi level, band energy and entropy are evaluated there, and
//! the coarse ones are replaced:
//!
//! `E₂ = E_c − Σ_c w f ε + Σ_d w f ε`, `F₂ = E₂ − σ_d S_d`,
//!
//! with `c` the coarse and `d` the dense quadrature and the potential held at
//! the coarse self-consistent one. This is the Harris–Foulkes functional of
//! the coarse density with dense-mesh occupations: at a converged coarse state
//! the Harris–Foulkes and direct energies agree, the double-counting terms
//! depend on the density alone and cancel in the replacement, and the error of
//! `E₂` against a dense self-consistent run is second order in the density
//! difference between the two meshes. Forces and stress are not corrected —
//! only energies — so an equation of state is the intended use.
//!
//! The same evaluation at the coarse width gives
//! `ΔF_k = F_d(σ_c) − F_c(σ_c)`, the change the dense mesh makes at fixed
//! width: an a-posteriori estimate of the coarse mesh's quadrature error,
//! which a smeared metal otherwise lacks.
//!
//! # Carrying the bands to the dense mesh
//!
//! Two [`Method`]s. The default, [`Method::ReducedBasis`],
//! interpolates the Hamiltonian rather than the bands: the bands of the
//! converged potential on a small closed grid of k points are reduced to a
//! k-independent basis (Shirley, Phys. Rev. B 54, 16464, 1996), and `H(k)`
//! in that basis — kinetic and local parts built once, projectors at each k —
//! is diagonalised at every dense point, so crossings and near-crossings are
//! as sharp as they are. The basis holds plane waves beyond each k point's
//! cutoff sphere, which lowers its eigenvalues by a smooth, nearly constant
//! amount; the band energy and entropy it replaces are therefore those of the
//! same reduced Hamiltonian at the coarse points, not the coarse run's own,
//! so that offset cancels. What does not cancel is reported as
//! [`TwoScale::node_error`].
//!
//! [`Method::Stars`] expands each band in symmetrised star functions,
//! `ε(k) = Σ_m c_m S_m(k)`, `S_m(k) = |m|⁻¹ Σ_{R∈m} cos(2π k·R)`, over the stars
//! `m` of lattice vectors `R` under the operations the coarse run used and
//! `R → −R` (Koelling and Wood, J. Comput. Phys. 67, 253, 1986; Pickett,
//! Krakauer and Allen, Phys. Rev. B 38, 2721, 1988), passing exactly through
//! the coarse eigenvalues and minimising the roughness
//! `Σ_m ρ_m |c_m|²`, `ρ(R) = (1 − c₁x)² + c₂x³`, `x = (R/R_min)²`,
//! `c₁ = c₂ = ¾`. It is far cheaper, but bands are fitted in energy order, so a
//! crossing leaves a kink the expansion smooths.
//!
//! # Measured
//!
//! ACWF equations of state at the seven volumes (cold smearing 0.01 Ha, dense
//! 64³ at the same width), Δ in meV/atom against Quantum ESPRESSO with the same
//! potentials, coarse → stars → reduced basis: Si SC 13³ 1.87 → 0.060 →
//! 0.067; Si FCC 13³ 0.26 → 0.080 → 0.096; Si BCC 15³ 0.50 → 0.43 → 0.056;
//! Si diamond 7³ 0.035 → 0.047 → 0.033; Al FCC 13³ 0.45 → 0.65 → 0.13; Al BCC
//! 13³ 1.16 → 0.64 → 0.029; Al SC 11³ 0.17 → 0.25 → 0.080; P SC 13³ 0.64 →
//! 0.30 → 0.27; S SC 13³ 0.51 → 0.33 → 0.19. The reduced basis's mean, 0.105,
//! is below the 0.156 of self-consistent runs on 19³–39³ meshes, and against
//! the all-electron references the two agree (0.424 and 0.417 meV/atom),
//! the pseudopotentials' own error, in 1-2 minutes per equation of state
//! against 15-26 for those runs. The star fit fails
//! where the coarse mesh does not resolve nearly-free-electron
//! near-crossings (aluminium), and its half-star spread did not flag it; the
//! reduced basis's node error stayed below 0.25 meV/atom throughout.
//!
//! # Mesh
//!
//! The dense mesh is Γ-centred and reduced by the coarse run's operations and
//! time reversal, exactly as a self-consistent run would reduce it
//! ([`crate::symmetry`]).
//!
//! # Scope
//!
//! Smeared, unpolarised or collinear runs with one Fermi level. Fixed
//! occupations, a fixed moment and hybrid functionals (whose exchange
//! operator is built from coarse-mesh orbitals) are refused; the reduced
//! basis also refuses a functional of the kinetic-energy density and a
//! Hubbard term, whose operators it does not reduce.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_tensor::{dense::Matrix, linalg};
use rayon::prelude::*;

use crate::{
    basis::{invalid, unsupported},
    occupations::{self, Occupations},
    scf::{Ground, TOP_BAND_OCCUPATION},
    symmetry,
};
use qemicore_pbc::symmetry::Operation;
use std::collections::HashMap;

mod basis;

pub use basis::{EXTRA_BASIS_BANDS, FORM_STEP};

/// Default number of star functions per coarse irreducible k point.
pub const DEFAULT_STAR_RATIO: usize = 8;

/// Largest number of dense irreducible points evaluated.
pub const MAX_DENSE_POINTS: usize = 2_000_000;

/// Band energies as smooth functions of k, fitted to a ground state.
#[derive(Debug, Clone)]
pub struct Interpolation {
    /// Lattice vectors of each star after the first (`R = 0`), as integer
    /// fractional coordinates.
    stars: Vec<Vec<[i32; 3]>>,
    /// Largest `|R_i|` over the stars.
    reach: [i32; 3],
    /// Coefficients `[spin][band]`: the constant first, then one per star.
    coefficients: Vec<Vec<Vec<f64>>>,
}

/// Largest `|R_i|` over the stars, per axis.
fn reach(stars: &[Vec<[i32; 3]>]) -> [i32; 3] {
    let mut out = [0; 3];
    for r in stars.iter().flatten() {
        for i in 0..3 {
            out[i] = out[i].max(r[i].abs());
        }
    }
    out
}

/// `S_m(k)` for every star. `cos(2π k·R)` is the real part of the product of
/// the three axis phases `exp(2πi k_i R_i)`, tabulated once per k point for
/// `|R_i|` up to `reach`, so no trigonometric function is evaluated per
/// lattice vector.
fn star_values(stars: &[Vec<[i32; 3]>], reach: [i32; 3], k: [f64; 3]) -> Vec<f64> {
    let tables: Vec<Vec<(f64, f64)>> = (0..3)
        .map(|i| {
            (-reach[i]..=reach[i])
                .map(|n| {
                    let (sin, cos) = (std::f64::consts::TAU * k[i] * f64::from(n)).sin_cos();
                    (cos, sin)
                })
                .collect()
        })
        .collect();
    let at = |i: usize, n: i32| tables[i][usize::try_from(n + reach[i]).unwrap_or(0)];
    stars
        .iter()
        .map(|star| {
            let mut total = 0.0;
            for r in star {
                let (a, b) = at(0, r[0]);
                let (c, d) = at(1, r[1]);
                let (e, f) = at(2, r[2]);
                let (re, im) = (a * c - b * d, a * d + b * c);
                total += re * e - im * f;
            }
            total / star.len() as f64
        })
        .collect()
}

fn rotate(w: &[[i32; 3]; 3], r: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|i| w[i][0] * r[0] + w[i][1] * r[1] + w[i][2] * r[2])
}

fn length(direct: &[[f64; 3]; 3], r: [i32; 3]) -> f64 {
    (0..3)
        .map(|x| {
            let c: f64 = r
                .iter()
                .zip(direct)
                .map(|(&n, a)| f64::from(n) * a[x])
                .sum();
            c * c
        })
        .sum::<f64>()
        .sqrt()
}

/// The `wanted` shortest stars beyond `R = 0` (completed to the end of the
/// last length shell), each with its Cartesian length.
fn stars(
    direct: &[[f64; 3]; 3],
    reciprocal: &[[f64; 3]; 3],
    volume: f64,
    operations: &[Operation],
    wanted: usize,
) -> Result<Vec<(f64, Vec<[i32; 3]>)>> {
    let order = 2 * operations.len().max(1);
    let mut radius =
        (3.0 * volume * (wanted * order) as f64 / (4.0 * std::f64::consts::PI)).cbrt() * 1.2;
    for _ in 0..12 {
        let bounds: [i32; 3] = std::array::from_fn(|i| {
            let b = reciprocal[i].iter().map(|x| x * x).sum::<f64>().sqrt();
            #[allow(clippy::cast_possible_truncation)] // A few hundred at most.
            let n = (radius * b / std::f64::consts::TAU).ceil() as i32;
            n
        });
        let mut found: HashMap<[i32; 3], usize> = HashMap::new();
        let mut list: Vec<(f64, Vec<[i32; 3]>)> = Vec::new();
        for a in -bounds[0]..=bounds[0] {
            for b in -bounds[1]..=bounds[1] {
                for c in -bounds[2]..=bounds[2] {
                    let r = [a, b, c];
                    if r == [0, 0, 0] || found.contains_key(&r) {
                        continue;
                    }
                    let l = length(direct, r);
                    if l > radius {
                        continue;
                    }
                    let mut members: Vec<[i32; 3]> = Vec::new();
                    for op in operations {
                        let image = rotate(&op.rotation, r);
                        for candidate in [image, image.map(|x| -x)] {
                            if !members.contains(&candidate) {
                                members.push(candidate);
                            }
                        }
                    }
                    if operations.is_empty() {
                        members = vec![r, r.map(|x| -x)];
                    }
                    members.sort_unstable();
                    let index = list.len();
                    for m in &members {
                        found.insert(*m, index);
                    }
                    list.push((l, members));
                }
            }
        }
        list.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1[0].cmp(&b.1[0])));
        if list.len() > wanted {
            let edge = list[wanted - 1].0;
            let keep = list
                .iter()
                .take_while(|s| s.0 <= edge * (1.0 + 1e-9))
                .count();
            list.truncate(keep);
            return Ok(list);
        }
        radius *= 1.5;
    }
    Err(invalid(
        "pw.twoscale",
        "could not enumerate enough lattice-vector stars",
    ))
}

impl Interpolation {
    /// Fit every band of `ground` with `ratio` star functions per coarse
    /// irreducible point.
    ///
    /// # Errors
    /// Refuses fewer than two coarse points, a ratio below two, and a
    /// singular fit.
    #[allow(clippy::too_many_lines)] // Stars, the roughness-weighted system and the per-band coefficients, read in order.
    pub fn fit(ctx: &Ctx, ground: &Ground, ratio: usize) -> Result<Self> {
        ctx.check_cancelled()?;
        let points = &ground.kpoints;
        if points.len() < 2 || ratio < 2 {
            return Err(invalid(
                "pw.twoscale",
                "the interpolation needs at least two coarse k points and a star ratio of at least two",
            ));
        }
        let identity = [Operation::IDENTITY];
        let operations = ground.reduction().map_or(&identity[..], |r| r.operations());
        let cell = &ground.system.cell;
        let lattice = cell.lattice();
        let shells = stars(
            &cell.direct(),
            &lattice.reciprocal_vectors(),
            cell.volume(),
            operations,
            ratio * points.len(),
        )?;
        let shortest = shells[0].0;
        let roughness: Vec<f64> = shells
            .iter()
            .map(|(l, _)| {
                let x = (l / shortest).powi(2);
                (1.0 - 0.75 * x).powi(2) + 0.75 * x * x * x
            })
            .collect();
        let stars: Vec<Vec<[i32; 3]>> = shells.into_iter().map(|(_, s)| s).collect();
        let reach_all = reach(&stars);
        let values: Vec<Vec<f64>> = points
            .par_iter()
            .map(|p| star_values(&stars, reach_all, p.fractional))
            .collect();
        let last = points.len() - 1;
        let rows = last;
        // ΔS_{m,p} = S_m(k_p) − S_m(k_last).
        let delta: Vec<Vec<f64>> = (0..rows)
            .map(|p| {
                values[p]
                    .iter()
                    .zip(&values[last])
                    .map(|(a, b)| a - b)
                    .collect()
            })
            .collect();
        let mut h = Matrix::<f64>::zeros(rows, rows);
        for p in 0..rows {
            for q in 0..=p {
                let value: f64 = (0..stars.len())
                    .map(|m| delta[p][m] * delta[q][m] / roughness[m])
                    .sum();
                h.set(p, q, value);
                h.set(q, p, value);
            }
        }
        let (eigenvalues, eigenvectors) = linalg::eigh(ctx, &h)?;
        let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
        if largest.is_nan()
            || largest <= 0.0
            || eigenvalues
                .iter()
                .any(|&v| v.is_nan() || v <= 1e-14 * largest)
        {
            return Err(invalid(
                "pw.twoscale",
                "the coarse points do not determine the interpolation (repeated or equivalent k points)",
            ));
        }
        let solve = |rhs: &[f64]| -> Vec<f64> {
            let mut x = vec![0.0; rows];
            for (m, &value) in eigenvalues.iter().enumerate() {
                let projection: f64 = (0..rows).map(|i| eigenvectors.get(i, m) * rhs[i]).sum();
                for (i, xi) in x.iter_mut().enumerate() {
                    *xi += eigenvectors.get(i, m) * projection / value;
                }
            }
            x
        };
        let spins = points[0].eigenvalues.len();
        let bands = points[0].eigenvalues[0].len();
        let mut coefficients = vec![vec![Vec::new(); bands]; spins];
        for (s, per_spin) in coefficients.iter_mut().enumerate() {
            for (b, slot) in per_spin.iter_mut().enumerate() {
                let reference = points[last].eigenvalues[s][b];
                let rhs: Vec<f64> = (0..rows)
                    .map(|p| points[p].eigenvalues[s][b] - reference)
                    .collect();
                let lambda = solve(&rhs);
                let mut c = vec![0.0; stars.len() + 1];
                for m in 0..stars.len() {
                    let total: f64 = (0..rows).map(|p| lambda[p] * delta[p][m]).sum();
                    c[m + 1] = total / roughness[m];
                }
                let tail: f64 = (0..stars.len()).map(|m| c[m + 1] * values[last][m]).sum();
                c[0] = reference - tail;
                *slot = c;
            }
        }
        Ok(Self {
            stars,
            reach: reach_all,
            coefficients,
        })
    }

    /// Number of star functions beside the constant.
    #[must_use]
    pub fn stars(&self) -> usize {
        self.stars.len()
    }

    /// Interpolated eigenvalues at reciprocal fractional `k`, `[spin][band]`,
    /// in Hartree, each spin sorted ascending.
    #[must_use]
    pub fn eigenvalues(&self, k: [f64; 3]) -> Vec<Vec<f64>> {
        let values = star_values(&self.stars, self.reach, k);
        self.coefficients
            .iter()
            .map(|per_spin| {
                let mut levels: Vec<f64> = per_spin
                    .iter()
                    .map(|c| c[0] + c[1..].iter().zip(&values).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                levels.sort_by(f64::total_cmp);
                levels
            })
            .collect()
    }
}

/// The dense-mesh energies of one interpolation at one width.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dense {
    band_energy: f64,
    entropy: f64,
    fermi_level: f64,
}

/// What the dense quadrature gives.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoScale {
    /// Dense mesh divisions (Γ-centred).
    pub divisions: [u32; 3],
    /// Irreducible points of the dense mesh.
    pub irreducible: usize,
    /// Star functions per band beside the constant, or the size of the
    /// reduced basis (largest over spins).
    pub basis_size: usize,
    /// Occupations on the dense mesh.
    pub occupations: Occupations,
    /// Dense Fermi level, Hartree.
    pub fermi_level: f64,
    /// `Σ w f ε` of the coarse run, Hartree.
    pub coarse_band_energy: f64,
    /// `Σ w f ε` on the dense mesh, Hartree.
    pub dense_band_energy: f64,
    /// `−σ_d S_d` on the dense mesh, Hartree.
    pub dense_entropy: f64,
    /// Two-scale internal energy `E₂`, Hartree.
    pub total: f64,
    /// Two-scale free energy `F₂`, Hartree.
    pub free: f64,
    /// The scheme's `σ → 0` estimate from `E₂` and `F₂`, Hartree.
    pub zero_width: f64,
    /// `F₂` minus the coarse free energy, Hartree.
    pub correction: f64,
    /// `ΔF_k`: the dense minus the coarse free energy at the coarse width,
    /// Hartree — the estimated quadrature error of the coarse mesh.
    pub quadrature_estimate: f64,
    /// Stars only: the change of `F₂` from an interpolation with half the
    /// stars, Hartree — an indicator, measured to miss failures.
    pub interpolation_spread: Option<f64>,
    /// Reduced basis only: the largest deviation, from their mean, of the
    /// interpolated-minus-exact eigenvalues at the coarse self-consistent
    /// points (which are not in the basis grid), over bands below the coarse
    /// Fermi level plus ten widths, Hartree. The mean is the basis's smooth
    /// offset, which the coarse reference cancels; the deviation is not
    /// cancelled.
    pub node_error: Option<f64>,
}

/// How the coarse bands are carried to the dense mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    /// Star-function interpolation of each band, `ratio` stars per coarse
    /// irreducible point: cheap, exact at the coarse points, and blind to band
    /// crossings and near-crossings the coarse mesh does not resolve.
    Stars {
        /// Star functions per coarse irreducible point.
        ratio: usize,
    },
    /// The Hamiltonian reduced to the bands of a closed grid of `grid`
    /// divisions per axis and diagonalised at every dense point: costlier,
    /// and right through crossings.
    ReducedBasis {
        /// Divisions per axis of the closed grid whose bands span the basis.
        grid: u32,
        /// Smallest residual norm, relative to the vector's own, that keeps a
        /// vector in the Gram–Schmidt reduction.
        tolerance: f64,
    },
}

/// The default reduced basis: a 2-division closed grid (27 points), tolerance
/// `1e-3`.
pub const DEFAULT_REDUCED_BASIS: Method = Method::ReducedBasis {
    grid: 2,
    tolerance: 1e-3,
};

fn dense_points(ctx: &Ctx, ground: &Ground, divisions: [u32; 3]) -> Result<Vec<([f64; 3], f64)>> {
    let mesh = MeshSpec {
        divisions,
        centering: Centering::Gamma,
        half_shift: [false; 3],
    };
    let full: u64 = divisions.iter().map(|&d| u64::from(d)).product();
    if divisions.contains(&0) || full == 0 {
        return Err(invalid(
            "pw.twoscale",
            "the dense mesh needs positive divisions",
        ));
    }
    let identity = [Operation::IDENTITY];
    let operations = ground.reduction().map_or(&identity[..], |r| r.operations());
    let classes = symmetry::classes(ctx, mesh, operations)?;
    if classes.len() > MAX_DENSE_POINTS {
        return Err(unsupported(
            format!("{} irreducible dense k points", classes.len()),
            "the two-scale quadrature evaluates at most 2,000,000 points",
        ));
    }
    Ok(classes
        .into_iter()
        .map(|(index, size)| (symmetry::mesh_point(mesh, index), size as f64 / full as f64))
        .collect())
}

fn levels(interpolation: &Interpolation, points: &[([f64; 3], f64)]) -> Vec<Vec<Vec<f64>>> {
    points
        .par_iter()
        .map(|(k, _)| interpolation.eigenvalues(*k))
        .collect()
}

fn evaluate(
    levels: &[Vec<Vec<f64>>],
    points: &[([f64; 3], f64)],
    scheme: Occupations,
    electrons: f64,
    degeneracy: f64,
) -> Result<Dense> {
    let spins = levels.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(points.len() * spins);
    let mut weights = Vec::with_capacity(points.len() * spins);
    for (point, (_, w)) in levels.iter().zip(points) {
        for channel in point {
            flat.push(channel.clone());
            weights.push(w * degeneracy);
        }
    }
    let filled = occupations::occupy(scheme, &flat, &weights, electrons)?;
    if filled
        .occupations
        .iter()
        .any(|f| f.last().is_some_and(|x| x.abs() > TOP_BAND_OCCUPATION))
    {
        return Err(invalid(
            "pw.extra_bands",
            "the highest interpolated band is occupied beyond 1e-4 on the dense mesh; raise extra_bands",
        ));
    }
    let mut band_energy = 0.0;
    for ((f, e), w) in filled.occupations.iter().zip(&flat).zip(&weights) {
        for (x, y) in f.iter().zip(e) {
            band_energy += w * x * y;
        }
    }
    Ok(Dense {
        band_energy,
        entropy: filled.entropy_energy,
        fermi_level: filled.fermi_level,
    })
}

/// Evaluate the two-scale energies of a converged coarse `ground` on a
/// Γ-centred mesh of `divisions` with occupations `scheme`, carrying the bands
/// there by `method`.
///
/// # Errors
/// Refuses an unconverged ground state, fixed occupations (coarse or dense), a
/// fixed moment, a hybrid functional, a dense mesh beyond
/// [`MAX_DENSE_POINTS`] irreducible points, a highest interpolated band that
/// is occupied, what [`Interpolation::fit`] refuses for the star fit, and,
/// for the reduced basis, a grid of zero divisions, a tolerance outside
/// `(0, 1)`, a kinetic-energy-density or Hubbard term, grid bands that do
/// not converge and a basis wider than the density grid.
#[allow(clippy::too_many_lines)] // Checks, the two methods' references and the energies, read in order.
pub fn run(
    ctx: &Ctx,
    ground: &Ground,
    divisions: [u32; 3],
    scheme: Occupations,
    method: Method,
) -> Result<TwoScale> {
    ctx.check_cancelled()?;
    if !ground.converged {
        return Err(invalid(
            "pw.twoscale",
            "the coarse ground state did not reach self-consistency",
        ));
    }
    let coarse_scheme = ground.settings().occupations;
    if coarse_scheme == Occupations::Fixed || scheme == Occupations::Fixed {
        return Err(invalid(
            "pw.twoscale",
            "the two-scale quadrature is for smeared metals; fixed occupations are refused",
        ));
    }
    if ground.fermi_levels.len() != 1 {
        return Err(unsupported(
            "a fixed moment in the two-scale quadrature",
            "it uses one Fermi level for every channel",
        ));
    }
    if ground.exchange.is_some() {
        return Err(unsupported(
            "a hybrid functional in the two-scale quadrature",
            "its exchange operator is built from coarse-mesh orbitals",
        ));
    }
    let spins = ground.kpoints[0].eigenvalues.len();
    let degeneracy = if spins == 1 { 2.0 } else { 1.0 };
    let mut coarse_band_energy = 0.0;
    for k in &ground.kpoints {
        for (levels, filled) in k.eigenvalues.iter().zip(&k.occupations) {
            for (e, f) in levels.iter().zip(filled) {
                coarse_band_energy += k.weight * degeneracy * f * e;
            }
        }
    }
    let points = dense_points(ctx, ground, divisions)?;
    let electrons = ground.electrons;
    let energies = &ground.energies;
    let coarse_weights: Vec<([f64; 3], f64)> = ground
        .kpoints
        .iter()
        .map(|k| (k.fractional, k.weight))
        .collect();
    // `reference` is what the dense quadrature replaces: the coarse run's own
    // band energy and entropy for a star fit, exact at the coarse points; for
    // the reduced basis the same quantities from the reduced Hamiltonian at
    // the coarse points, so the basis's own smooth offset (it holds plane
    // waves beyond each k point's cutoff sphere) cancels in the difference.
    let (fine, reference, basis_size, spread, node_error) = match method {
        Method::Stars { ratio } => {
            let interpolation = Interpolation::fit(ctx, ground, ratio)?;
            let half = Interpolation::fit(ctx, ground, (ratio / 2).max(2))?;
            let check = evaluate(
                &levels(&half, &points),
                &points,
                scheme,
                electrons,
                degeneracy,
            )?;
            (
                levels(&interpolation, &points),
                coarse_band_energy + energies.entropy,
                interpolation.stars(),
                Some(energies.total - coarse_band_energy + check.band_energy + check.entropy),
                None,
            )
        }
        Method::ReducedBasis { grid, tolerance } => {
            let reduced = basis::ReducedBasis::build(ctx, ground, grid, tolerance)?;
            let fine: Vec<Vec<Vec<f64>>> = points
                .par_iter()
                .map(|(k, _)| reduced.eigenvalues(ctx, ground, *k))
                .collect::<Result<_>>()?;
            let at_nodes: Vec<Vec<Vec<f64>>> = coarse_weights
                .par_iter()
                .map(|(k, _)| reduced.eigenvalues(ctx, ground, *k))
                .collect::<Result<_>>()?;
            let ceiling = ground.fermi_levels[0] + 10.0 * coarse_scheme.width().unwrap_or(0.0);
            // The spread of the node errors about their mean: the part of the
            // interpolation error the subtraction does not cancel.
            let mut errors = Vec::new();
            for (k, at) in ground.kpoints.iter().zip(&at_nodes) {
                for (exact, interpolated) in k.eigenvalues.iter().zip(at) {
                    for (a, b) in exact.iter().zip(interpolated) {
                        if *a < ceiling {
                            errors.push(b - a);
                        }
                    }
                }
            }
            let mean = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
            let worst = errors.iter().map(|e| (e - mean).abs()).fold(0.0, f64::max);
            let nodes = evaluate(
                &at_nodes,
                &coarse_weights,
                coarse_scheme,
                electrons,
                degeneracy,
            )?;
            let size = reduced.sizes().into_iter().max().unwrap_or(0);
            (
                fine,
                nodes.band_energy + nodes.entropy,
                size,
                None,
                Some(worst),
            )
        }
    };
    let dense = evaluate(&fine, &points, scheme, electrons, degeneracy)?;
    let at_coarse_width = evaluate(&fine, &points, coarse_scheme, electrons, degeneracy)?;
    drop(fine);
    // F₂ = F_c + (B_d + S_d) − reference, E₂ = F₂ − S_d.
    let free = energies.free + dense.band_energy + dense.entropy - reference;
    let total = free - dense.entropy;
    let coarse_width_free =
        energies.free + at_coarse_width.band_energy + at_coarse_width.entropy - reference;
    Ok(TwoScale {
        divisions,
        irreducible: points.len(),
        basis_size,
        occupations: scheme,
        fermi_level: dense.fermi_level,
        coarse_band_energy,
        dense_band_energy: dense.band_energy,
        dense_entropy: dense.entropy,
        total,
        free,
        zero_width: scheme.zero_width(total, free),
        correction: free - energies.free,
        quadrature_estimate: coarse_width_free - energies.free,
        interpolation_spread: spread.map(|f| (free - f).abs()),
        node_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tight-binding band of a simple cubic lattice is a sum of the first
    /// star's cosines, so a fit through a coarse mesh reproduces it anywhere.
    #[test]
    fn star_functions_of_the_nearest_neighbour_shell_are_cosines() {
        let direct = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let tau = std::f64::consts::TAU;
        let reciprocal = [[tau, 0.0, 0.0], [0.0, tau, 0.0], [0.0, 0.0, tau]];
        // The 48 operations of the cube: signed permutations.
        let mut operations = Vec::new();
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            for signs in 0..8 {
                let mut w = [[0; 3]; 3];
                for i in 0..3 {
                    w[i][perm[i]] = if signs >> i & 1 == 1 { -1 } else { 1 };
                }
                operations.push(Operation {
                    rotation: w,
                    translation: [0.0; 3],
                });
            }
        }
        let shells = stars(&direct, &reciprocal, 1.0, &operations, 5).unwrap();
        assert_eq!(shells[0].1.len(), 6);
        assert_eq!(shells[1].1.len(), 12);
        assert_eq!(shells[2].1.len(), 8);
        let k = [0.13, 0.31, 0.07];
        let list: Vec<Vec<[i32; 3]>> = shells.iter().map(|x| x.1.clone()).collect();
        let s = star_values(&list, reach(&list), k);
        let expected = ((tau * k[0]).cos() + (tau * k[1]).cos() + (tau * k[2]).cos()) / 3.0;
        assert!((s[0] - expected).abs() < 1e-14);
    }
}
