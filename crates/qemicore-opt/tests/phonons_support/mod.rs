//! Analytic lattice-dynamics models for the `phonons_*` integration tests.
//!
//! Three force engines and the closed forms they are checked against. Nothing
//! here calls the code under test: every engine works from the lattice and the
//! fractional positions it is handed, and identifies atoms by where they are,
//! not by the order the supercell lists them in.
//!
//! # The spring network
//!
//! [`Springs`] is a crystal whose energy is quadratic in the Cartesian
//! displacements `u` from its sites:
//!
//! ```text
//! E = ½ Σ_cells Σ_bonds (u_to,c+l − u_from,c)ᵀ K (u_to,c+l − u_from,c) + ½ Σ_sites uᵀ K₀ u
//! ```
//!
//! A central difference of its forces is exact at any step, so comparisons
//! against it are sharp. In a supercell a bond longer than the supercell
//! wraps round, which is what a periodic calculation of a long-ranged
//! interaction does.
//!
//! # The Lennard-Jones crystal
//!
//! [`LennardJones`] is `E = ½ Σ_ij Σ_T' φ(|r_j − r_i + T|)` with
//! `φ(r) = 4ε[(σ/r)¹² − (σ/r)⁶] s(r)` and a quintic switch `s` from `r_on` to
//! `r_cut`, twice continuously differentiable. `φ′` and `φ″` are written out,
//! and the dynamical matrix and elastic constants of a Bravais lattice are
//! direct lattice sums of them.
//!
//! # The many-body crystal
//!
//! [`ManyBody`] adds to a Gaussian pair repulsion an embedding energy
//! `A Σ_i ρ_i²`, `ρ_i = Σ_j g(r_ij)`. It is translation invariant, but its
//! forces are not pairwise, which is what makes the truncation of a central
//! difference show in the acoustic sum of the symmetrised force constants.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    reason = "each test target uses part of this module; small fixed tables are indexed"
)]

use std::collections::HashMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::{Request, Sample};

pub(crate) type Mat3 = [[f64; 3]; 3];

pub(crate) const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub(crate) fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(crate) fn inverse(m: &Mat3) -> Mat3 {
    let d = det(m);
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            out[i][j] = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
        }
    }
    out
}

/// `v m` for a row vector `v`: fractional to Cartesian with a lattice.
pub(crate) fn row_times(v: [f64; 3], m: &Mat3) -> [f64; 3] {
    [0, 1, 2].map(|j| v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j])
}

/// `m v` for a column vector `v`.
pub(crate) fn times(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(crate) fn product(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub(crate) fn transpose(m: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m[j][i];
        }
    }
    out
}

pub(crate) fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// A proper rotation by `angle` about a general axis.
pub(crate) fn rotation(angle: f64) -> Mat3 {
    let axis = [1.0, 2.0, -0.5];
    let n = norm(axis);
    let u = axis.map(|x| x / n);
    let (s, c) = angle.sin_cos();
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let cross = match (i, j) {
                (0, 1) => -u[2],
                (0, 2) => u[1],
                (1, 0) => u[2],
                (1, 2) => -u[0],
                (2, 0) => -u[1],
                (2, 1) => u[0],
                _ => 0.0,
            };
            out[i][j] = c * IDENTITY[i][j] + s * cross + (1.0 - c) * u[i] * u[j];
        }
    }
    out
}

/// A mass in electron masses.
pub(crate) fn electron_masses(u: f64) -> f64 {
    u * ELECTRON_MASSES_PER_U
}

/// Supercell lattice vectors within reach of a cutoff: the integer ranges
/// that cover every image closer than `cutoff` to a separation wrapped into
/// the cell.
fn image_ranges(lattice: &Mat3, cutoff: f64) -> [i32; 3] {
    let volume = det(lattice).abs();
    [0, 1, 2].map(|i| {
        let (a, b) = (lattice[(i + 1) % 3], lattice[(i + 2) % 3]);
        let normal = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        (cutoff * norm(normal) / volume).ceil() as i32 + 1
    })
}

/// Every separation `r_j − r_i + T` shorter than `cutoff`, self-images
/// included and the zero vector excluded, as `(i, j, vector, length)`.
fn separations(
    lattice: &Mat3,
    fractional: &[[f64; 3]],
    cutoff: f64,
    mut visit: impl FnMut(usize, usize, [f64; 3], f64),
) {
    let ranges = image_ranges(lattice, cutoff);
    for (i, first) in fractional.iter().enumerate() {
        for (j, second) in fractional.iter().enumerate() {
            let wrapped = [0, 1, 2].map(|k| {
                let d = second[k] - first[k];
                d - d.round()
            });
            for n0 in -ranges[0]..=ranges[0] {
                for n1 in -ranges[1]..=ranges[1] {
                    for n2 in -ranges[2]..=ranges[2] {
                        let s = [
                            wrapped[0] + f64::from(n0),
                            wrapped[1] + f64::from(n1),
                            wrapped[2] + f64::from(n2),
                        ];
                        let v = row_times(s, lattice);
                        let r = norm(v);
                        if (1e-9..cutoff).contains(&r) {
                            visit(i, j, v, r);
                        }
                    }
                }
            }
        }
    }
}

// ───────────────────────────── spring network ─────────────────────────────

/// One spring: site `from` of a cell to site `to` of the cell `offset` away.
#[derive(Debug, Clone)]
pub(crate) struct Bond {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) offset: [i32; 3],
    /// Symmetric force-constant matrix, Hartree per Bohr².
    pub(crate) k: Mat3,
}

/// A crystal that is exactly harmonic in Cartesian displacements.
#[derive(Debug, Clone)]
pub(crate) struct Springs {
    pub(crate) crystal: Crystal,
    /// Masses, unified atomic mass units.
    pub(crate) masses: Vec<f64>,
    pub(crate) bonds: Vec<Bond>,
    /// Springs tying a site to its place: `(site, K₀)`.
    pub(crate) onsite: Vec<(usize, Mat3)>,
}

impl Springs {
    /// A chain along `x` with spacing `a`, one atom per cell, and an
    /// isotropic spring `K_n` to the `n`-th neighbour for each entry of
    /// `springs`. The cell is `a × 40 × 44` Bohr, so that along the chain is the
    /// short direction of any supercell up to ten cells long.
    pub(crate) fn chain(a: f64, mass: f64, springs: &[f64]) -> Self {
        Self {
            crystal: Crystal {
                lattice: [[a, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 44.0]],
                fractional: vec![[0.25, 0.5, 0.5]],
                species: vec![0],
            },
            masses: vec![mass],
            bonds: springs
                .iter()
                .enumerate()
                .map(|(n, k)| Bond {
                    from: 0,
                    to: 0,
                    offset: [n as i32 + 1, 0, 0],
                    k: scaled(*k),
                })
                .collect(),
            onsite: Vec::new(),
        }
    }

    /// A chain along `x` of two alternating masses, cell length `a`, joined
    /// by one isotropic nearest-neighbour spring `k`.
    pub(crate) fn diatomic(a: f64, masses: [f64; 2], k: f64) -> Self {
        Self {
            crystal: Crystal {
                lattice: [[a, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 44.0]],
                fractional: vec![[0.1, 0.5, 0.5], [0.6, 0.5, 0.5]],
                species: vec![0, 1],
            },
            masses: masses.to_vec(),
            bonds: vec![
                Bond {
                    from: 0,
                    to: 1,
                    offset: [0, 0, 0],
                    k: scaled(k),
                },
                Bond {
                    from: 1,
                    to: 0,
                    offset: [1, 0, 0],
                    k: scaled(k),
                },
            ],
            onsite: Vec::new(),
        }
    }

    /// Energy and forces in an `n₁ × n₂ × n₃` supercell.
    pub(crate) fn evaluate(&self, repeats: [u32; 3], request: &Request<'_>) -> Sample {
        let to_primitive = inverse(&self.crystal.lattice);
        let sites = &self.crystal.fractional;
        let count = request.fractional.len();
        let mut displacement = vec![[0.0; 3]; count];
        let mut atom_at = HashMap::new();
        let mut place = vec![(0_usize, [0_i32; 3]); count];
        for (atom, s) in request.fractional.iter().enumerate() {
            let p = row_times(row_times(*s, &request.lattice), &to_primitive);
            // The site this atom is nearest to, and how far from it.
            let mut best = (f64::INFINITY, 0, [0_i32; 3], [0.0; 3]);
            for (site, origin) in sites.iter().enumerate() {
                let cell = [0, 1, 2].map(|i| (p[i] - origin[i]).round());
                let rest = [0, 1, 2].map(|i| p[i] - origin[i] - cell[i]);
                let u = row_times(rest, &self.crystal.lattice);
                if norm(u) < best.0 {
                    best = (norm(u), site, cell.map(|c| c as i32), u);
                }
            }
            assert!(best.0 < 0.5, "an atom is not near any site");
            let wrapped = [0, 1, 2].map(|i| best.2[i].rem_euclid(repeats[i] as i32));
            assert!(
                atom_at.insert((best.1, wrapped), atom).is_none(),
                "two atoms at one site"
            );
            place[atom] = (best.1, wrapped);
            displacement[atom] = best.3;
        }
        assert_eq!(
            count,
            sites.len() * (repeats[0] * repeats[1] * repeats[2]) as usize
        );

        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; count];
        for (atom, (site, cell)) in place.iter().enumerate() {
            for bond in self.bonds.iter().filter(|b| b.from == *site) {
                let target =
                    [0, 1, 2].map(|i| (cell[i] + bond.offset[i]).rem_euclid(repeats[i] as i32));
                let other = atom_at[&(bond.to, target)];
                let d = [0, 1, 2].map(|i| displacement[other][i] - displacement[atom][i]);
                let pull = times(&bond.k, d);
                energy += 0.5 * (0..3).map(|i| d[i] * pull[i]).sum::<f64>();
                for i in 0..3 {
                    forces[other][i] -= pull[i];
                    forces[atom][i] += pull[i];
                }
            }
            for (_, k) in self.onsite.iter().filter(|(s, _)| s == site) {
                let pull = times(k, displacement[atom]);
                energy += 0.5 * (0..3).map(|i| displacement[atom][i] * pull[i]).sum::<f64>();
                for i in 0..3 {
                    forces[atom][i] -= pull[i];
                }
            }
        }
        Sample { energy, forces }
    }

    /// The engine closure for an `n₁ × n₂ × n₃` supercell.
    pub(crate) fn engine(
        &self,
        repeats: [u32; 3],
    ) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample> + '_ {
        move |_, request| Ok(self.evaluate(repeats, request))
    }
}

/// `k` times the identity.
pub(crate) fn scaled(k: f64) -> Mat3 {
    [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]]
}

/// `ħω` in Hartree of a chain with `n`-th neighbour springs at the reduced
/// wave number `q` (in units of `2π/a`): `ω² = (4/m) Σ_n K_n sin²(nπq)`.
/// Negative when `ω²` is.
pub(crate) fn chain_frequency(mass: f64, springs: &[f64], q: f64) -> f64 {
    let squared: f64 = springs
        .iter()
        .enumerate()
        .map(|(n, k)| {
            let s = ((n + 1) as f64 * std::f64::consts::PI * q).sin();
            4.0 * k * s * s
        })
        .sum::<f64>()
        / electron_masses(mass);
    squared.abs().sqrt().copysign(squared)
}

// ───────────────────────────── Lennard-Jones ─────────────────────────────

/// A switched Lennard-Jones pair potential.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LennardJones {
    pub(crate) epsilon: f64,
    pub(crate) sigma: f64,
    pub(crate) r_on: f64,
    pub(crate) r_cut: f64,
}

impl LennardJones {
    /// `ε = 0.01` Hartree, `σ = 5` Bohr, switched off between `1.65σ` and
    /// `2.1σ`: three shells of an fcc crystal near its minimum.
    pub(crate) fn short() -> Self {
        Self {
            epsilon: 0.01,
            sigma: 5.0,
            r_on: 1.65 * 5.0,
            r_cut: 2.1 * 5.0,
        }
    }

    /// `φ`, `φ′` and `φ″` at `r`.
    pub(crate) fn derivatives(&self, r: f64) -> [f64; 3] {
        if r >= self.r_cut {
            return [0.0; 3];
        }
        let s6 = (self.sigma / r).powi(6);
        let bare = 4.0 * self.epsilon * (s6 * s6 - s6);
        let bare1 = 4.0 * self.epsilon * (-12.0 * s6 * s6 + 6.0 * s6) / r;
        let bare2 = 4.0 * self.epsilon * (156.0 * s6 * s6 - 42.0 * s6) / (r * r);
        if r <= self.r_on {
            return [bare, bare1, bare2];
        }
        let width = self.r_cut - self.r_on;
        let x = (r - self.r_on) / width;
        let s = 1.0 - 10.0 * x.powi(3) + 15.0 * x.powi(4) - 6.0 * x.powi(5);
        let s1 = (-30.0 * x.powi(2) + 60.0 * x.powi(3) - 30.0 * x.powi(4)) / width;
        let s2 = (-60.0 * x + 180.0 * x.powi(2) - 120.0 * x.powi(3)) / (width * width);
        [
            bare * s,
            bare1 * s + bare * s1,
            bare2 * s + 2.0 * bare1 * s1 + bare * s2,
        ]
    }

    /// Energy, forces and stress `(1/Ω) dE/dη` (tensile positive, the cell
    /// driver's convention) of any periodic arrangement.
    pub(crate) fn evaluate(
        &self,
        lattice: &Mat3,
        fractional: &[[f64; 3]],
    ) -> (f64, Vec<[f64; 3]>, Mat3) {
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; fractional.len()];
        let mut stress = [[0.0; 3]; 3];
        let volume = det(lattice);
        separations(lattice, fractional, self.r_cut, |i, _, v, r| {
            let [value, slope, _] = self.derivatives(r);
            energy += 0.5 * value;
            for a in 0..3 {
                forces[i][a] += slope * v[a] / r;
                for b in 0..3 {
                    stress[a][b] += 0.5 * slope * v[a] * v[b] / (r * volume);
                }
            }
        });
        (energy, forces, stress)
    }

    /// The engine closure.
    pub(crate) fn engine(&self) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample> + '_ {
        move |_, request| {
            let (energy, forces, _) = self.evaluate(&request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        }
    }

    /// The lattice vectors of a Bravais lattice shorter than the cutoff.
    pub(crate) fn shell_vectors(&self, lattice: &Mat3) -> Vec<[f64; 3]> {
        let mut out = Vec::new();
        separations(lattice, &[[0.0; 3]], self.r_cut, |_, _, v, _| out.push(v));
        out
    }

    /// The dynamical matrix of a Bravais lattice at the Cartesian wave vector
    /// `q`, by direct lattice sum, in atomic units:
    /// `D = (1/m) Σ_R [(φ″ − φ′/R) R̂R̂ + (φ′/R) 1] (1 − cos q·R)`.
    pub(crate) fn bravais_dynamical(&self, lattice: &Mat3, mass: f64, q: [f64; 3]) -> Mat3 {
        let mut out = [[0.0; 3]; 3];
        for v in self.shell_vectors(lattice) {
            let r = norm(v);
            let [_, slope, curvature] = self.derivatives(r);
            let phase = 1.0 - (q[0] * v[0] + q[1] * v[1] + q[2] * v[2]).cos();
            for a in 0..3 {
                for b in 0..3 {
                    let radial = (curvature - slope / r) * v[a] * v[b] / (r * r);
                    out[a][b] +=
                        (radial + slope / r * IDENTITY[a][b]) * phase / electron_masses(mass);
                }
            }
        }
        out
    }

    /// The elastic constant `C_abcd` of a Bravais lattice at zero stress, by
    /// direct lattice sum: `(1/2Ω) Σ_R (φ″ − φ′/R) R_a R_b R_c R_d / R²`.
    pub(crate) fn elastic(&self, lattice: &Mat3, indices: [usize; 4]) -> f64 {
        let mut sum = 0.0;
        for v in self.shell_vectors(lattice) {
            let r = norm(v);
            let [_, slope, curvature] = self.derivatives(r);
            let [a, b, c, d] = indices;
            sum += (curvature - slope / r) * v[a] * v[b] * v[c] * v[d] / (r * r);
        }
        sum / (2.0 * det(lattice))
    }

    /// The fcc lattice constant at which the stress vanishes, by bisection of
    /// `Σ_R φ′(R) R` between nearest-neighbour distances `1.0σ` and `1.2σ`.
    pub(crate) fn fcc_lattice_constant(&self) -> f64 {
        let virial = |a: f64| {
            self.shell_vectors(&fcc(a))
                .iter()
                .map(|v| self.derivatives(norm(*v))[1] * norm(*v))
                .sum::<f64>()
        };
        let root2 = std::f64::consts::SQRT_2;
        let (mut low, mut high) = (1.0 * self.sigma * root2, 1.2 * self.sigma * root2);
        assert!(virial(low) < 0.0 && virial(high) > 0.0);
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if virial(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }
}

/// Primitive vectors of the fcc lattice of cubic constant `a`, as rows.
pub(crate) fn fcc(a: f64) -> Mat3 {
    let h = 0.5 * a;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

/// The reduced coordinates, in the primitive reciprocal lattice, of a
/// Cartesian wave vector: `q_i = q · a_i / 2π`.
pub(crate) fn reduced(lattice: &Mat3, q: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| {
        (q[0] * lattice[i][0] + q[1] * lattice[i][1] + q[2] * lattice[i][2]) / std::f64::consts::TAU
    })
}

// ───────────────────────────── many-body ─────────────────────────────

/// Gaussian pair repulsion plus a quadratic embedding energy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ManyBody {
    /// Pair strength `B`: `E_pair = ½ B Σ g(r)`.
    pub(crate) pair: f64,
    /// Embedding strength `A`: `E_emb = A Σ_i ρ_i²`.
    pub(crate) embedding: f64,
    /// Gaussian length `λ`: `g(r) = exp(−r²/λ²)`.
    pub(crate) length: f64,
}

impl ManyBody {
    pub(crate) fn standard() -> Self {
        Self {
            pair: 0.4,
            embedding: 0.15,
            length: 2.0,
        }
    }

    /// A three-atom triclinic crystal with no symmetry but translation.
    ///
    /// Three atoms and not two on purpose. This model treats all atoms
    /// alike, and two alike atoms in a cell always have an inversion centre
    /// midway between them, whatever the lattice. Inversion maps the forward
    /// displacement of one onto the backward displacement of the other, which
    /// cancels the truncation of the central difference out of the acoustic
    /// sum exactly — a two-atom fixture shows a sum-rule defect of round-off
    /// and looks like evidence that the difference is exact.
    pub(crate) fn crystal() -> Crystal {
        Crystal {
            lattice: [[5.6, 0.0, 0.0], [0.7, 6.1, 0.0], [-0.4, 0.9, 6.4]],
            fractional: vec![[0.05, 0.10, 0.15], [0.52, 0.47, 0.61], [0.31, 0.83, 0.36]],
            species: vec![0, 1, 2],
        }
    }

    pub(crate) fn evaluate(&self, lattice: &Mat3, fractional: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
        // Beyond six lengths a Gaussian is below 3e-16 of its peak.
        let cutoff = 6.0 * self.length;
        let g = |r: f64| (-(r / self.length).powi(2)).exp();
        let slope = |r: f64| -2.0 * r / (self.length * self.length) * g(r);
        let mut density = vec![0.0; fractional.len()];
        let mut energy = 0.0;
        separations(lattice, fractional, cutoff, |i, _, _, r| {
            density[i] += g(r);
            energy += 0.5 * self.pair * g(r);
        });
        energy += self.embedding * density.iter().map(|d| d * d).sum::<f64>();
        let mut forces = vec![[0.0; 3]; fractional.len()];
        separations(lattice, fractional, cutoff, |i, j, v, r| {
            // `d/dr` of the pair term counted once per ordered pair, and of
            // `A ρ_i²` through this pair's contribution to `ρ_i`.
            let weight = (0.5 * self.pair + 2.0 * self.embedding * density[i]) * slope(r);
            for a in 0..3 {
                forces[j][a] -= weight * v[a] / r;
                forces[i][a] += weight * v[a] / r;
            }
        });
        (energy, forces)
    }

    /// The engine closure.
    pub(crate) fn engine(&self) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample> + '_ {
        move |_, request| {
            let (energy, forces) = self.evaluate(&request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        }
    }
}
