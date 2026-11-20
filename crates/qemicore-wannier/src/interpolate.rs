//! Wannier interpolation: the Hamiltonian in the Wannier basis, in real
//! space, and bands at arbitrary k from it.
//!
//! # Construction
//!
//! With `V(k)` the gauge (Wannier functions as columns over the bands) and
//! `H^W(k) = V(k)† ε(k) V(k)`,
//!
//! ```text
//! H_ij(R) = ⟨w_i,0|H|w_j,R⟩ = (1/N) Σ_k exp(−i k·R) H^W_ij(k) .
//! ```
//!
//! The mesh fixes `H(R)` only modulo the supercell lattice. The lattice
//! vectors kept are those of the Wigner–Seitz cell of that supercell lattice:
//! every `R` at least as close to the origin as to any other supercell lattice
//! point, a vector on the boundary appearing once for each of its `n_R`
//! equivalent images. The interpolated Hamiltonian is
//!
//! ```text
//! H^W(k) = Σ_R exp(i k·R) H(R) / n_R ,
//! ```
//!
//! which reproduces the mesh eigenvalues exactly at mesh points and is as good
//! between them as `H(R)` is small at the boundary of that cell. That decay is
//! reported, not assumed: [`TightBinding::decay`] lists the largest
//! `|H_ij(R)|` for every distance `|R|`.
//!
//! # Export
//!
//! [`TightBinding`] is the typed model; it serialises to JSON as it is
//! (energies in Hartree, lengths in Bohr). [`TightBinding::to_hr_dat`] writes
//! the same numbers in the `_hr.dat` text layout of Wannier90 — a comment
//! line, the number of Wannier functions, the number of lattice vectors, the
//! degeneracies fifteen to a line, then one line per element with the lattice
//! vector, the row and column indices from one (row fastest) and the real and
//! imaginary parts in electron-volts.

use std::fmt::Write as _;

use qemicore_common::{Result, ctx::Ctx, units::HARTREE_PER_EV};
use qemicore_pbc::Lattice;
use qemicore_pw::basis::Cell;
use qemicore_tensor::complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{
    bloch::{Bloch, mesh_coordinates, mesh_points},
    linear::{CMatrix, adjoint_mul, dot3, eigh, invalid, numeric, unsupported},
    mlwf::Wannier,
};

/// Schema identifier of the serialised model.
pub const SCHEMA: &str = "qemicore.tight-binding/1";

/// Supercell translations searched on each side when the Wigner–Seitz cell is
/// built.
const SEARCH: i32 = 3;

/// The largest matrix element at one distance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Shell {
    /// `|R|` in Bohr.
    pub distance: f64,
    /// Largest `|H_ij(R)|` over the lattice vectors at that distance and all
    /// orbital pairs, in Hartree.
    pub largest: f64,
}

/// A tight-binding model in a Wannier basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TightBinding {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// Lattice vectors as rows, in Bohr.
    pub lattice: [[f64; 3]; 3],
    /// The mesh the model was built on.
    pub mesh: [usize; 3],
    /// Number of Wannier functions per cell.
    pub wannier: usize,
    /// Lattice vectors `R` in units of the lattice vectors, by increasing
    /// length.
    pub vectors: Vec<[i32; 3]>,
    /// Degeneracy `n_R` of every lattice vector.
    pub degeneracy: Vec<u32>,
    /// `hoppings[r][i * wannier + j]` is `H_ij(R_r)` as `[re, im]`, in Hartree.
    pub hoppings: Vec<Vec<[f64; 2]>>,
    /// Centres of the Wannier functions, Cartesian, in Bohr.
    pub centres: Vec<[f64; 3]>,
    /// Spreads of the Wannier functions in Bohr².
    pub spreads: Vec<f64>,
    /// Largest matrix element at every distance, by increasing distance.
    pub decay: Vec<Shell>,
    /// Largest `|H_ij(R) − H_ji(−R)*|` over the model, in Hartree.
    pub hermiticity: f64,
}

/// Lattice vectors of the Wigner–Seitz cell of the supercell lattice of
/// `mesh`, with their degeneracies, by increasing length.
///
/// # Errors
/// Refuses an empty or oversized mesh, and a supercell so skewed that the
/// nearest image of a lattice vector lies at the edge of the search range.
pub fn wigner_seitz(lattice: &Lattice, mesh: [usize; 3]) -> Result<(Vec<[i32; 3]>, Vec<u32>)> {
    let points = mesh_points(mesh)?;
    let cell = Cell::new(*lattice);
    let scale = cell
        .direct()
        .iter()
        .map(|a| dot3(*a, *a))
        .fold(f64::INFINITY, f64::min);
    let divisions: [i32; 3] = std::array::from_fn(|a| i32::try_from(mesh[a]).unwrap_or(i32::MAX));
    let mut found: Vec<([i32; 3], u32, f64)> = Vec::new();
    for index in 0..points {
        let c = mesh_coordinates(mesh, index);
        let base: [i32; 3] = std::array::from_fn(|a| i32::try_from(c[a]).unwrap_or(0));
        let mut images: Vec<([i32; 3], f64, bool)> = Vec::new();
        for t0 in -SEARCH..=SEARCH {
            for t1 in -SEARCH..=SEARCH {
                for t2 in -SEARCH..=SEARCH {
                    let t = [t0, t1, t2];
                    let r: [i32; 3] = std::array::from_fn(|a| base[a] + divisions[a] * t[a]);
                    let position = cell.position(r.map(f64::from));
                    let edge = t.iter().any(|x| x.abs() == SEARCH);
                    images.push((r, dot3(position, position), edge));
                }
            }
        }
        let nearest = images.iter().map(|i| i.1).fold(f64::INFINITY, f64::min);
        let kept: Vec<&([i32; 3], f64, bool)> = images
            .iter()
            .filter(|i| i.1 - nearest <= 1e-8 * scale)
            .collect();
        if kept.iter().any(|i| i.2) {
            return Err(unsupported(
                format!("the Wigner–Seitz supercell of mesh {mesh:?} on this lattice"),
                "the supercell is too skewed for the image search; use a reduced cell or a more isotropic mesh",
            ));
        }
        let degeneracy = u32::try_from(kept.len()).unwrap_or(u32::MAX);
        for image in kept {
            found.push((image.0, degeneracy, image.1));
        }
    }
    found.sort_by(|p, q| p.2.total_cmp(&q.2).then(p.0.cmp(&q.0)));
    let mut total = 0.0;
    for entry in &found {
        total += 1.0 / f64::from(entry.1);
    }
    if (total - points as f64).abs() > 1e-8 {
        return Err(numeric(
            "qemicore_wannier::interpolate::wigner_seitz",
            format!("the degeneracy weights sum to {total}, not to the {points} mesh points"),
        ));
    }
    Ok((
        found.iter().map(|e| e.0).collect(),
        found.iter().map(|e| e.1).collect(),
    ))
}

/// `2π k·R` for mesh coordinates `c` and lattice vector `r`, with the integer
/// part removed exactly.
fn mesh_angle(mesh: [usize; 3], c: [usize; 3], r: [i32; 3]) -> f64 {
    let mut fraction = 0.0;
    for axis in 0..3 {
        let n = i64::try_from(mesh[axis]).unwrap_or(1);
        let product = (i64::try_from(c[axis]).unwrap_or(0) * i64::from(r[axis])).rem_euclid(n);
        fraction += product as f64 / n as f64;
    }
    std::f64::consts::TAU * fraction
}

/// Build the real-space Hamiltonian of the Wannier functions of `wannier`.
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set and a supercell too
/// skewed for [`wigner_seitz`]; propagates memory exhaustion and cancellation.
pub fn run(ctx: &Ctx, bloch: &Bloch, wannier: &Wannier) -> Result<TightBinding> {
    ctx.check_cancelled()?;
    let points = bloch.kpoints();
    let count = wannier.gauge.first().map_or(0, CMatrix::cols);
    let matches = wannier.gauge.len() == points
        && count > 0
        && wannier
            .gauge
            .iter()
            .all(|v| v.rows() == bloch.bands() && v.cols() == count);
    if !matches {
        return Err(invalid(
            "wannier.gauge",
            "the gauge needs one matrix per mesh point with a row per band of the Bloch set",
        ));
    }
    let mesh = bloch.mesh();
    let (vectors, degeneracy) = wigner_seitz(bloch.lattice(), mesh)?;
    ctx.memory()
        .check((vectors.len() * count * count) as u64 * 16)?;
    // H^W(k) = V† ε V.
    let rotated: Vec<CMatrix> = (0..points)
        .map(|k| {
            let v = &wannier.gauge[k];
            let mut weighted = v.clone();
            for (band, &energy) in bloch.eigenvalues(k).iter().enumerate() {
                for j in 0..count {
                    weighted.set(band, j, v.get(band, j).scale(energy));
                }
            }
            adjoint_mul(v, &weighted)
        })
        .collect();
    let cell = bloch.cell();
    let mut hoppings = Vec::with_capacity(vectors.len());
    for r in &vectors {
        ctx.check_cancelled()?;
        let mut block = vec![Complex::ZERO; count * count];
        for (k, matrix) in rotated.iter().enumerate() {
            let angle = mesh_angle(mesh, mesh_coordinates(mesh, k), *r);
            let phase = Complex::new(angle.cos(), -angle.sin());
            for i in 0..count {
                for j in 0..count {
                    block[i * count + j] += matrix.get(i, j) * phase;
                }
            }
        }
        hoppings.push(
            block
                .iter()
                .map(|z| z.scale(1.0 / points as f64).to_pair())
                .collect::<Vec<[f64; 2]>>(),
        );
    }
    let mut decay: Vec<Shell> = Vec::new();
    for (r, block) in vectors.iter().zip(&hoppings) {
        let position = cell.position(r.map(f64::from));
        let distance = dot3(position, position).sqrt();
        let largest = block.iter().map(|z| z[0].hypot(z[1])).fold(0.0, f64::max);
        match decay.last_mut() {
            Some(shell) if (distance - shell.distance).abs() <= 1e-6 * distance.max(1.0) => {
                shell.largest = shell.largest.max(largest);
            }
            _ => decay.push(Shell { distance, largest }),
        }
    }
    let mut model = TightBinding {
        schema: SCHEMA.into(),
        lattice: cell.direct(),
        mesh,
        wannier: count,
        vectors,
        degeneracy,
        hoppings,
        centres: wannier.centres.clone(),
        spreads: wannier.spreads.clone(),
        decay,
        hermiticity: 0.0,
    };
    model.hermiticity = model.hermiticity_defect();
    Ok(model)
}

impl TightBinding {
    /// `H_ij(R)` for the lattice vector at index `r`.
    #[must_use]
    pub fn hopping(&self, r: usize, i: usize, j: usize) -> Complex {
        Complex::from_pair(self.hoppings[r][i * self.wannier + j])
    }

    /// Index of lattice vector `r` in [`Self::vectors`].
    #[must_use]
    pub fn position(&self, r: [i32; 3]) -> Option<usize> {
        self.vectors.iter().position(|v| *v == r)
    }

    fn hermiticity_defect(&self) -> f64 {
        let mut worst: f64 = 0.0;
        for (index, r) in self.vectors.iter().enumerate() {
            let Some(opposite) = self.position(r.map(|x| -x)) else {
                return f64::INFINITY;
            };
            for i in 0..self.wannier {
                for j in 0..self.wannier {
                    let d = self.hopping(index, i, j) - self.hopping(opposite, j, i).conj();
                    worst = worst.max(d.abs());
                }
            }
        }
        worst
    }

    /// Check the shapes and values of a model that was deserialised or built
    /// by hand.
    ///
    /// # Errors
    /// Refuses a wrong schema, no Wannier function, mismatched array lengths,
    /// a zero degeneracy and nonfinite values.
    pub fn validate(&self) -> Result<()> {
        let shaped = self.schema == SCHEMA
            && self.wannier > 0
            && self.vectors.len() == self.degeneracy.len()
            && self.vectors.len() == self.hoppings.len()
            && self
                .hoppings
                .iter()
                .all(|block| block.len() == self.wannier * self.wannier)
            && self.degeneracy.iter().all(|&d| d > 0)
            && self
                .hoppings
                .iter()
                .flatten()
                .all(|z| z[0].is_finite() && z[1].is_finite())
            && self.lattice.iter().flatten().all(|x| x.is_finite());
        if shaped {
            Ok(())
        } else {
            Err(invalid(
                "wannier.model",
                "the tight-binding model has a wrong schema, mismatched shapes, a zero degeneracy or nonfinite values",
            ))
        }
    }

    /// The model as JSON.
    ///
    /// # Errors
    /// Reports a serialisation failure.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| numeric("qemicore_wannier::interpolate::to_json", e.to_string()))
    }

    /// Read a model from JSON and validate it.
    ///
    /// # Errors
    /// Refuses text that is not a model, and everything [`Self::validate`]
    /// refuses.
    pub fn from_json(text: &str) -> Result<Self> {
        let model: Self = serde_json::from_str(text)
            .map_err(|e| invalid("wannier.model", format!("not a tight-binding model: {e}")))?;
        model.validate()?;
        Ok(model)
    }

    /// The model in the `_hr.dat` text layout (see the module docs), in
    /// electron-volts.
    #[must_use]
    pub fn to_hr_dat(&self) -> String {
        let mut out = String::from(" written by qemicore-wannier (energies in eV)\n");
        let _ = writeln!(out, "{:12}", self.wannier);
        let _ = writeln!(out, "{:12}", self.vectors.len());
        for (index, d) in self.degeneracy.iter().enumerate() {
            let _ = write!(out, "{d:5}");
            if (index + 1) % 15 == 0 || index + 1 == self.degeneracy.len() {
                out.push('\n');
            }
        }
        for (index, r) in self.vectors.iter().enumerate() {
            for column in 0..self.wannier {
                for row in 0..self.wannier {
                    let z = self.hopping(index, row, column);
                    let _ = writeln!(
                        out,
                        "{:5}{:5}{:5}{:5}{:5}{:12.6}{:12.6}",
                        r[0],
                        r[1],
                        r[2],
                        row + 1,
                        column + 1,
                        z.re / HARTREE_PER_EV,
                        z.im / HARTREE_PER_EV
                    );
                }
            }
        }
        out
    }

    /// The model with every lattice vector for which `keep` is false removed.
    /// Degeneracies are kept as they are.
    #[must_use]
    pub fn truncated(&self, keep: impl Fn([i32; 3]) -> bool) -> Self {
        let mut out = self.clone();
        let mask: Vec<bool> = self.vectors.iter().map(|r| keep(*r)).collect();
        let filter = |index: &usize| mask[*index];
        out.vectors = (0..mask.len())
            .filter(filter)
            .map(|i| self.vectors[i])
            .collect();
        out.degeneracy = (0..mask.len())
            .filter(filter)
            .map(|i| self.degeneracy[i])
            .collect();
        out.hoppings = (0..mask.len())
            .filter(filter)
            .map(|i| self.hoppings[i].clone())
            .collect();
        out
    }
}

/// The interpolated Hamiltonian `H^W(k)` at reciprocal fractional `k`.
#[must_use]
pub fn hamiltonian(model: &TightBinding, k: [f64; 3]) -> CMatrix {
    let count = model.wannier;
    let mut out = CMatrix::zeros(count, count);
    for (index, r) in model.vectors.iter().enumerate() {
        let angle = std::f64::consts::TAU
            * ((k[0] * f64::from(r[0]) + k[1] * f64::from(r[1])) + k[2] * f64::from(r[2]));
        let phase =
            Complex::new(angle.cos(), angle.sin()).scale(1.0 / f64::from(model.degeneracy[index]));
        for i in 0..count {
            for j in 0..count {
                out.set(i, j, out.get(i, j) + model.hopping(index, i, j) * phase);
            }
        }
    }
    out
}

/// Interpolated bands at each k point (reciprocal fractional coordinates), in
/// Hartree, ascending.
///
/// # Errors
/// Refuses a malformed model and nonfinite k points; propagates cancellation.
pub fn bands(ctx: &Ctx, model: &TightBinding, kpoints: &[[f64; 3]]) -> Result<Vec<Vec<f64>>> {
    model.validate()?;
    if kpoints.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("wannier.kpoints", "k points must be finite"));
    }
    kpoints
        .iter()
        .map(|&k| {
            ctx.check_cancelled()?;
            Ok(eigh(ctx, &hamiltonian(model, k))?.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "tests compare exact small integers and exact sums"
    )]
    use super::*;
    use qemicore_common::units::Length;

    fn lattice(vectors: [[f64; 3]; 3]) -> Lattice {
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap()
    }

    #[test]
    fn the_wigner_seitz_supercell_of_a_cubic_mesh_is_the_textbook_one() {
        let cubic = lattice([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        // Two divisions: every vector with components in {−1, 0, 1}, a
        // component of ±1 lying on a face shared by two images.
        let (vectors, degeneracy) = wigner_seitz(&cubic, [2, 2, 2]).unwrap();
        assert_eq!(vectors.len(), 27);
        assert_eq!(vectors[0], [0, 0, 0]);
        for (r, d) in vectors.iter().zip(&degeneracy) {
            assert!(r.iter().all(|x| x.abs() <= 1));
            let on_faces = r.iter().filter(|x| **x != 0).count();
            assert_eq!(*d, 1 << on_faces);
        }
        // Three divisions: 27 vectors, all inside.
        let (vectors, degeneracy) = wigner_seitz(&cubic, [3, 3, 3]).unwrap();
        assert_eq!(vectors.len(), 27);
        assert!(degeneracy.iter().all(|d| *d == 1));
        // Any lattice: the set is inversion symmetric and the weights sum to
        // the number of mesh points.
        let skew = lattice([[4.1, 0.3, -0.2], [1.2, 5.3, 0.4], [-0.7, 1.9, 6.2]]);
        let (vectors, degeneracy) = wigner_seitz(&skew, [4, 3, 2]).unwrap();
        let total: f64 = degeneracy.iter().map(|d| 1.0 / f64::from(*d)).sum();
        assert!((total - 24.0).abs() < 1e-12);
        for r in &vectors {
            assert!(vectors.contains(&r.map(|x| -x)));
        }
    }
}
