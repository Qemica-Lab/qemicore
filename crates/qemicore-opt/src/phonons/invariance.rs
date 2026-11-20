//! Rotational invariance and equilibrium imposed on second-order force
//! constants, for two-dimensional crystals (Lin, Poncé and Marzari 2022).
//!
//! # Why a 2D crystal needs more than the sum rule
//!
//! The acoustic sum rule makes a uniform translation cost nothing. A flat
//! sheet has a second invariance that matters at long wavelength: a rigid
//! rotation about an in-plane axis, which moves atoms *out of plane* in
//! proportion to their in-plane position. Its frequency is set by the
//! second moment of the out-of-plane force constants; when that moment is
//! not zero the flexural (ZA) branch is linear in `q` instead of quadratic,
//! and when it has the wrong sign — finite-difference noise, an unrelaxed
//! lattice parameter, a residual stress — the branch is imaginary near Γ.
//! A supercell calculation does not make the moment vanish by itself: the
//! frequencies it gets wrong are those of wavelengths far longer than the
//! supercell.
//!
//! # The conditions
//!
//! With `d = r_b + T − r_κ` the nearest-image separation of the pair
//! `(0κ, b)` (averaged over equally near images, with the weights of the
//! Fourier interpolation), Lin, Poncé and Marzari's equations (4), (6) and
//! (16):
//!
//! ```text
//! acoustic sum      Σ_b Φ_αβ(0κ; b) = 0
//! Born–Huang        Σ_b [Φ_αβ(0κ; b) d_γ − Φ_αγ(0κ; b) d_β] = 0
//! Huang             Σ_κ Σ_b [Φ_αβ(0κ; b) d_γ d_δ − Φ_γδ(0κ; b) d_α d_β] = 0
//! ```
//!
//! for every `κ` and Cartesian index. The second is the rotational invariance
//! of the harmonic energy of a structure on which no force acts; the third
//! is the vanishing of its stress. Together they make the linear term of the
//! ZA branch vanish (their equation (40)).
//!
//! # The projection
//!
//! The conditions are linear, `C φ = 0`, in the independent force constants
//! `φ` — one number per pair and its transpose, so that index symmetry is
//! kept by construction, each weighted by how many entries of the
//! force-constant matrix it fills. The corrected force constants are the
//! nearest ones in the Frobenius norm that obey them:
//!
//! ```text
//! φ′ = φ − Cᵀ (C Cᵀ)⁺ C φ
//! ```
//!
//! the projection of their equation (21). Rows of `C` are normalised and the
//! pseudo-inverse drops eigenvalues of `C Cᵀ` below [`RANK_TOLERANCE`] of the
//! largest, so redundant conditions (the symmetric ones repeat each other)
//! cost nothing. The conditions as a set are invariant under the crystal's
//! space group, so the projection keeps every symmetry the force constants
//! had.
//!
//! # Opt-in, and not for a crystal under stress
//!
//! Nothing changes unless [`run`] is called (or `phonons::Settings`
//! asks for it). The Huang conditions assert zero stress: a 3D crystal at a
//! volume other than its equilibrium one — every volume of a quasi-harmonic
//! scan but one — is under stress, and imposing them there would be wrong.
//! In a bulk crystal at equilibrium the conditions hold already to the
//! accuracy of the force constants and the projection changes little; the
//! paper reports a negligible effect on bulk silicon and CaP₃.
//!
//! The long-range dipole–dipole part of a polar crystal is not separated
//! here (the paper's "polar" conditions, its equations (31)–(32)): apply this
//! to short-ranged force constants, or to a non-polar sheet.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use super::force_constants::ForceConstants;
use super::lattice::row_times;

/// Eigenvalue of `C Cᵀ` (rows normalised), relative to the largest, below
/// which a combination of conditions is redundant.
pub const RANK_TOLERANCE: f64 = 1e-10;

/// Which conditions [`run`] imposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// The acoustic sum rule. On by default; the other two assume it.
    pub acoustic_sum: bool,
    /// Born–Huang rotational invariance. On by default.
    pub rotational: bool,
    /// Huang's equilibrium (zero-stress) conditions. On by default.
    pub equilibrium: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            acoustic_sum: true,
            rotational: true,
            equilibrium: true,
        }
    }
}

/// How far a set of force constants is from the conditions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Defects {
    /// Largest `|Σ_b Φ_αβ(0κ; b)|`, Hartree per Bohr².
    pub acoustic_sum: f64,
    /// Largest Born–Huang violation, Hartree per Bohr.
    pub rotational: f64,
    /// Largest Huang violation, Hartree.
    pub equilibrium: f64,
}

/// What the projection did.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The conditions imposed.
    pub settings: Settings,
    /// Defects of the force constants given.
    pub before: Defects,
    /// Defects of the force constants returned.
    pub after: Defects,
    /// Largest change of any force constant, Hartree per Bohr².
    pub largest_change: f64,
    /// Frobenius norm of the change over that of the force constants.
    pub relative_change: f64,
    /// Number of condition rows.
    pub conditions: usize,
    /// Number of independent ones.
    pub rank: usize,
}

/// Force constants on the conditions, and the report.
#[derive(Debug, Clone, PartialEq)]
pub struct Invariant {
    /// The corrected force constants.
    pub force_constants: ForceConstants,
    /// What changed.
    pub report: Report,
}

/// One independent force constant: an entry and, when distinct, its
/// transpose.
struct Variable {
    entries: [usize; 2],
    count: usize,
}

/// The averaged separation and second moments of every home pair.
struct Geometry {
    /// `⟨d⟩` per `(home, other)`.
    first: Vec<[f64; 3]>,
    /// `⟨d_γ d_δ⟩` per `(home, other)`.
    second: Vec<[[f64; 3]; 3]>,
}

fn geometry(fc: &ForceConstants) -> Geometry {
    let supercell = &fc.supercell;
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let lattice = &supercell.primitive_lattice;
    let mut first = Vec::with_capacity(primitive * atoms);
    let mut second = Vec::with_capacity(primitive * atoms);
    for home in 0..primitive {
        let origin = row_times(fc.primitive_fractional[home], lattice);
        for (other, image) in supercell.images.iter().enumerate() {
            let site = fc.primitive_fractional[image.primitive];
            let translations = fc.images(home, other);
            let weight = 1.0 / translations.len() as f64;
            let mut mean = [0.0; 3];
            let mut moment = [[0.0; 3]; 3];
            for l in translations {
                let shifted = [0, 1, 2].map(|i| site[i] + f64::from(l[i]));
                let r = row_times(shifted, lattice);
                let d = [0, 1, 2].map(|i| r[i] - origin[i]);
                for g in 0..3 {
                    mean[g] += weight * d[g];
                    for h in 0..3 {
                        moment[g][h] += weight * d[g] * d[h];
                    }
                }
            }
            first.push(mean);
            second.push(moment);
        }
    }
    Geometry { first, second }
}

/// The index of `Φ_αβ(0κ; b)` in the home rows.
fn slot(atoms: usize, home: usize, other: usize, alpha: usize, beta: usize) -> usize {
    9 * (home * atoms + other) + 3 * alpha + beta
}

/// Pair every entry with its transpose `Φ_βα(0κ′; b′)`.
fn variables(fc: &ForceConstants) -> Vec<Variable> {
    let supercell = &fc.supercell;
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let back: Vec<usize> = supercell
        .translations
        .iter()
        .map(|t| supercell.cell_of(t.map(|x| -x)))
        .collect();
    let mut owner = vec![usize::MAX; 9 * primitive * atoms];
    let mut out = Vec::new();
    for home in 0..primitive {
        for (other, image) in supercell.images.iter().enumerate() {
            let partner_home = image.primitive;
            let partner_other = back[image.cell] * primitive + home;
            for alpha in 0..3 {
                for beta in 0..3 {
                    let a = slot(atoms, home, other, alpha, beta);
                    if owner[a] != usize::MAX {
                        continue;
                    }
                    let b = slot(atoms, partner_home, partner_other, beta, alpha);
                    owner[a] = out.len();
                    owner[b] = out.len();
                    out.push(Variable {
                        entries: [a, b],
                        count: if a == b { 1 } else { 2 },
                    });
                }
            }
        }
    }
    out
}

/// The condition rows, each a dense vector over the home-row entries.
fn rows(fc: &ForceConstants, geometry: &Geometry, settings: Settings) -> Vec<Vec<f64>> {
    let primitive = fc.supercell.primitive_atoms;
    let atoms = fc.supercell.atoms();
    let size = 9 * primitive * atoms;
    let mut out = Vec::new();
    if settings.acoustic_sum {
        for home in 0..primitive {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut row = vec![0.0; size];
                    for other in 0..atoms {
                        row[slot(atoms, home, other, alpha, beta)] = 1.0;
                    }
                    out.push(row);
                }
            }
        }
    }
    if settings.rotational {
        for home in 0..primitive {
            for alpha in 0..3 {
                for beta in 0..3 {
                    for gamma in (beta + 1)..3 {
                        let mut row = vec![0.0; size];
                        for other in 0..atoms {
                            let d = geometry.first[home * atoms + other];
                            row[slot(atoms, home, other, alpha, beta)] += d[gamma];
                            row[slot(atoms, home, other, alpha, gamma)] -= d[beta];
                        }
                        out.push(row);
                    }
                }
            }
        }
    }
    if settings.equilibrium {
        for first in 0..9 {
            for second in (first + 1)..9 {
                let (alpha, beta) = (first / 3, first % 3);
                let (gamma, delta) = (second / 3, second % 3);
                let mut row = vec![0.0; size];
                for home in 0..primitive {
                    for other in 0..atoms {
                        let m = geometry.second[home * atoms + other];
                        row[slot(atoms, home, other, alpha, beta)] += m[gamma][delta];
                        row[slot(atoms, home, other, gamma, delta)] -= m[alpha][beta];
                    }
                }
                out.push(row);
            }
        }
    }
    out
}

/// The defects of home rows `values`.
fn defects(fc: &ForceConstants, geometry: &Geometry, values: &[f64]) -> Defects {
    let all = Settings::default();
    let primitive = fc.supercell.primitive_atoms;
    let rows = rows(fc, geometry, all);
    let value = |row: &Vec<f64>| -> f64 { row.iter().zip(values).map(|(a, b)| a * b).sum() };
    let sums = 9 * primitive;
    let rotations = 9 * primitive;
    let largest = |range: &[Vec<f64>]| range.iter().fold(0.0_f64, |m, r| m.max(value(r).abs()));
    Defects {
        acoustic_sum: largest(&rows[..sums]),
        rotational: largest(&rows[sums..sums + rotations]),
        equilibrium: largest(&rows[sums + rotations..]),
    }
}

/// Impose the conditions of `settings` on second-order force constants.
///
/// The force constants given are those of any route —
/// [`super::force_constants::compute`], [`super::symmetric::run`],
/// [`super::reciprocal::run`] or [`super::regression`].
///
/// # Errors
/// [`QError::InvalidInput`] when no condition is asked for;
/// [`QError::Cancelled`]; and whatever the eigensolver returns.
#[allow(
    clippy::too_many_lines,
    reason = "rows, Gram matrix, projection and report read best in one place"
)]
pub fn run(ctx: &Ctx, force_constants: &ForceConstants, settings: &Settings) -> Result<Invariant> {
    ctx.check_cancelled()?;
    if !(settings.acoustic_sum || settings.rotational || settings.equilibrium) {
        return Err(QError::InvalidInput {
            field: "phonons.invariance".into(),
            message: "ask for at least one of the acoustic sum, rotational and equilibrium \
                      conditions"
                .into(),
        });
    }
    let geometry = geometry(force_constants);
    let values = force_constants.values();
    let before = defects(force_constants, &geometry, values);
    let variables = variables(force_constants);

    // Rows over the scaled independent variables p̃ = √count · p, normalised.
    let raw = rows(force_constants, &geometry, *settings);
    let mut scaled: Vec<Vec<f64>> = Vec::with_capacity(raw.len());
    for row in &raw {
        let mut r: Vec<f64> = variables
            .iter()
            .map(|v| {
                let sum = if v.count == 1 {
                    row[v.entries[0]]
                } else {
                    row[v.entries[0]] + row[v.entries[1]]
                };
                sum / (v.count as f64).sqrt()
            })
            .collect();
        let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for x in &mut r {
                *x /= norm;
            }
            scaled.push(r);
        }
    }
    ctx.check_cancelled()?;
    let p: Vec<f64> = variables
        .iter()
        .map(|v| {
            let mean = if v.count == 1 {
                values[v.entries[0]]
            } else {
                0.5 * (values[v.entries[0]] + values[v.entries[1]])
            };
            mean * (v.count as f64).sqrt()
        })
        .collect();
    let r = scaled.len();
    let mut gram = Matrix::<f64>::zeros(r, r);
    for i in 0..r {
        for j in i..r {
            let g: f64 = scaled[i].iter().zip(&scaled[j]).map(|(a, b)| a * b).sum();
            gram.set(i, j, g);
            gram.set(j, i, g);
        }
    }
    let (eigenvalues, eigenvectors) = eigh(ctx, &gram)?;
    let largest = eigenvalues.last().copied().unwrap_or(0.0);
    let residual: Vec<f64> = scaled
        .iter()
        .map(|row| row.iter().zip(&p).map(|(a, b)| a * b).sum())
        .collect();
    // λ = (C Cᵀ)⁺ C p̃, then p̃′ = p̃ − Cᵀ λ.
    let mut lambda = vec![0.0; r];
    let mut rank = 0;
    for (e, value) in eigenvalues.iter().enumerate() {
        if *value <= RANK_TOLERANCE * largest {
            continue;
        }
        rank += 1;
        let projection: f64 = (0..r).map(|i| eigenvectors.get(i, e) * residual[i]).sum();
        for (i, l) in lambda.iter_mut().enumerate() {
            *l += eigenvectors.get(i, e) * projection / value;
        }
    }
    let mut corrected_p = p.clone();
    for (row, l) in scaled.iter().zip(&lambda) {
        for (c, a) in corrected_p.iter_mut().zip(row) {
            *c -= a * l;
        }
    }
    let mut corrected = values.to_vec();
    for (v, c) in variables.iter().zip(&corrected_p) {
        let value = c / (v.count as f64).sqrt();
        corrected[v.entries[0]] = value;
        corrected[v.entries[1]] = value;
    }
    let largest_change = corrected
        .iter()
        .zip(values)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let change_norm: f64 = corrected
        .iter()
        .zip(values)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let norm: f64 = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    let after = defects(force_constants, &geometry, &corrected);
    let force_constants = force_constants.with_values(corrected);
    Ok(Invariant {
        force_constants,
        report: Report {
            settings: *settings,
            before,
            after,
            largest_change,
            relative_change: if norm > 0.0 { change_norm / norm } else { 0.0 },
            conditions: raw.len(),
            rank,
        },
    })
}
