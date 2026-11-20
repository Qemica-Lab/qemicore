//! The generalised coordinates of a crystal and the gradient in them.
//!
//! See the parent module for the definitions and the derivation. This file is
//! the arithmetic: `3 × 3` helpers, the Mandel six-vector, the map from a
//! coordinate vector to a structure, and the assembly of the gradient from
//! forces and stress.

use qemicore_common::Result;

use super::{Crystal, Sample, Settings, invalid, numeric};

pub(super) type Mat3 = [[f64; 3]; 3];

pub(super) const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Tensor indices of the six strain components, in storage order.
pub(super) const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Smallest `|det|` of the unit lattice directions that is not singular.
const SINGULAR: f64 = 1e-12;
/// Two atoms closer than this, in Bohr, are at one site.
const COINCIDENT: f64 = 1e-6;

pub(super) fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(super) fn inverse(m: &Mat3) -> Option<Mat3> {
    let d = det(m);
    if !(d.is_finite() && d != 0.0) {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            // Cofactor of (j, i): the adjugate is the transposed cofactor matrix.
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            *value = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
        }
    }
    Some(out)
}

pub(super) fn product(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub(super) fn transpose(m: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = m[j][i];
        }
    }
    out
}

/// `m v`.
pub(super) fn apply(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn length(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

/// The six components of the symmetric part of `m`, off-diagonals times `√2`.
pub(super) fn to_six(m: &Mat3) -> [f64; 6] {
    let mut out = [0.0; 6];
    for (k, (i, j)) in PAIRS.iter().enumerate() {
        let weight = if i == j {
            1.0
        } else {
            std::f64::consts::SQRT_2
        };
        out[k] = weight * 0.5 * (m[*i][*j] + m[*j][*i]);
    }
    out
}

/// The symmetric tensor of six components; the inverse of [`to_six`].
pub(super) fn from_six(e: &[f64]) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (k, (i, j)) in PAIRS.iter().enumerate() {
        if i == j {
            out[*i][*j] = e[k];
        } else {
            let value = e[k] * std::f64::consts::FRAC_1_SQRT_2;
            out[*i][*j] = value;
            out[*j][*i] = value;
        }
    }
    out
}

/// Whether a symmetric tensor is positive definite, by its leading minors.
pub(super) fn positive_definite(m: &Mat3) -> bool {
    let second = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    m[0][0] > 0.0 && second > 0.0 && det(m) > 0.0
}

pub(super) fn check_lattice(lattice: &Mat3) -> Result<()> {
    if !lattice.iter().flatten().all(|x| x.is_finite()) {
        return Err(invalid("cell.lattice", "non-finite lattice vector".into()));
    }
    let lengths = lattice.map(length);
    if lengths.iter().any(|l| !(1e-6..=1e6).contains(l)) {
        return Err(invalid(
            "cell.lattice",
            "vector lengths must be in 1e-6..=1e6 Bohr".into(),
        ));
    }
    let signed = det(lattice) / (lengths[0] * lengths[1] * lengths[2]);
    if signed.abs() <= SINGULAR {
        return Err(invalid(
            "cell.lattice",
            "singular lattice: the three vectors are coplanar".into(),
        ));
    }
    if signed < 0.0 {
        return Err(invalid(
            "cell.lattice",
            "left-handed lattice: a·(b×c) is negative; exchange two vectors and the \
             matching fractional coordinates"
                .into(),
        ));
    }
    Ok(())
}

pub(super) fn check_distinct(lattice: &Mat3, fractional: &[[f64; 3]]) -> Result<()> {
    let to_cartesian = transpose(lattice);
    for (a, first) in fractional.iter().enumerate() {
        for (b, second) in fractional.iter().enumerate().skip(a + 1) {
            let wrapped = [0, 1, 2].map(|i| {
                let d = first[i] - second[i];
                d - d.round()
            });
            if length(apply(&to_cartesian, wrapped)) < COINCIDENT {
                return Err(invalid(
                    "cell.fractional",
                    format!("atoms {a} and {b} are at the same site"),
                ));
            }
        }
    }
    Ok(())
}

/// Lengths and angles of a cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
    /// `|a|`, `|b|`, `|c|` in Bohr.
    pub lengths: [f64; 3],
    /// `α` between `b` and `c`, `β` between `a` and `c`, `γ` between `a` and
    /// `b`, in radians.
    pub angles: [f64; 3],
}

impl Parameters {
    /// The parameters of a lattice given as rows.
    #[must_use]
    pub fn of(lattice: &[[f64; 3]; 3]) -> Self {
        let lengths = lattice.map(length);
        let angle = |i: usize, j: usize| {
            (dot(lattice[i], lattice[j]) / (lengths[i] * lengths[j]))
                .clamp(-1.0, 1.0)
                .acos()
        };
        Self {
            lengths,
            angles: [angle(1, 2), angle(0, 2), angle(0, 1)],
        }
    }
}

/// The structure a coordinate vector describes.
#[derive(Debug, Clone, PartialEq)]
pub struct Configuration {
    /// Lattice vectors as rows, Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Fractional positions.
    pub fractional: Vec<[f64; 3]>,
    /// Cell volume, Bohr³.
    pub volume: f64,
    /// The symmetric deformation `F` from the starting cell.
    pub deformation: [[f64; 3]; 3],
}

/// The coordinates of one crystal: `3N` positions in the starting cell
/// followed by six scaled strain components.
#[derive(Debug, Clone, PartialEq)]
pub struct Chart {
    reference: Mat3,
    to_fractional: Mat3,
    volume: f64,
    atoms: usize,
    cell_length: f64,
    start: Vec<f64>,
    fractional: Vec<[f64; 3]>,
}

impl Chart {
    /// The chart whose origin is `crystal`.
    ///
    /// # Errors
    /// As [`Crystal::validate`] and [`Settings::validate`].
    pub fn new(crystal: &Crystal, settings: &Settings) -> Result<Self> {
        settings.validate()?;
        crystal.validate()?;
        let reference = crystal.lattice;
        let cartesian = transpose(&reference);
        let to_fractional = inverse(&cartesian)
            .ok_or_else(|| invalid("cell.lattice", "singular lattice".into()))?;
        let volume = det(&reference);
        let atoms = crystal.fractional.len();
        let mut start = Vec::with_capacity(3 * atoms + 6);
        for site in &crystal.fractional {
            start.extend(apply(&cartesian, *site));
        }
        start.extend([0.0; 6]);
        Ok(Self {
            reference,
            to_fractional,
            volume,
            atoms,
            cell_length: (3.0 * volume * settings.bulk_modulus / settings.atomic_curvature).sqrt(),
            start,
            fractional: crystal.fractional.clone(),
        })
    }

    /// Number of coordinates, `3N + 6`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        3 * self.atoms + 6
    }

    /// Number of atoms.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// The length `L` the strain is multiplied by, Bohr.
    #[must_use]
    pub fn cell_length(&self) -> f64 {
        self.cell_length
    }

    /// The starting lattice the strain is measured from, rows in Bohr.
    #[must_use]
    pub fn reference(&self) -> [[f64; 3]; 3] {
        self.reference
    }

    /// Coordinates of the starting structure: its positions and zero strain.
    #[must_use]
    pub fn origin(&self) -> Vec<f64> {
        self.start.clone()
    }

    pub(super) fn to_fractional(&self) -> &Mat3 {
        &self.to_fractional
    }

    /// The deformation `F = 1 + ε` of a coordinate vector.
    pub(super) fn deformation(&self, q: &[f64]) -> Mat3 {
        let six: Vec<f64> = q[3 * self.atoms..]
            .iter()
            .map(|x| x / self.cell_length)
            .collect();
        let mut f = from_six(&six);
        for (i, row) in f.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        f
    }

    fn check(&self, q: &[f64]) -> Result<Mat3> {
        if q.len() != self.dimension() {
            return Err(invalid(
                "cell.coordinates",
                format!("expected {} coordinates, got {}", self.dimension(), q.len()),
            ));
        }
        if !q.iter().all(|x| x.is_finite()) {
            return Err(numeric("non-finite coordinate"));
        }
        let f = self.deformation(q);
        if !positive_definite(&f) {
            return Err(numeric(
                "the deformation of the starting cell is not positive definite",
            ));
        }
        Ok(f)
    }

    /// The structure at `q`.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a vector of the wrong
    /// length; [`qemicore_common::QError::Numeric`] for a non-finite
    /// coordinate or a deformation that is not positive definite.
    pub fn configuration(&self, q: &[f64]) -> Result<Configuration> {
        let deformation = self.check(q)?;
        let lattice = self.reference.map(|vector| apply(&deformation, vector));
        // Measured from the starting positions, so that an atom that has not
        // moved keeps the fractional coordinates it was given, bit for bit.
        let fractional = q[..3 * self.atoms]
            .chunks_exact(3)
            .zip(self.start.chunks_exact(3))
            .zip(&self.fractional)
            .map(|((u, u0), s0)| {
                let moved = apply(
                    &self.to_fractional,
                    [u[0] - u0[0], u[1] - u0[1], u[2] - u0[2]],
                );
                [s0[0] + moved[0], s0[1] + moved[1], s0[2] + moved[2]]
            })
            .collect();
        Ok(Configuration {
            lattice,
            fractional,
            volume: self.volume * det(&deformation),
            deformation,
        })
    }

    /// The gradient of `E + pΩ` with respect to `q`, from the forces and
    /// stress of the structure at `q`.
    ///
    /// # Errors
    /// As [`Chart::configuration`], and for a sample whose force list is not
    /// one triple per atom.
    pub fn gradient(&self, q: &[f64], sample: &Sample, pressure: f64) -> Result<Vec<f64>> {
        let f = self.check(q)?;
        if sample.forces.len() != self.atoms {
            return Err(invalid(
                "cell.forces",
                format!(
                    "the closure returned {} force triples for {} atoms",
                    sample.forces.len(),
                    self.atoms
                ),
            ));
        }
        let inverse = inverse(&f).ok_or_else(|| numeric("singular deformation"))?;
        let mut out = Vec::with_capacity(self.dimension());
        // ∂E/∂u = −Fᵀ f, and F is symmetric.
        for force in &sample.forces {
            out.extend(apply(&f, *force).map(|x| -x));
        }
        // ∂H/∂ε = Ω sym((σ + p) F⁻¹); `to_six` takes the symmetric part.
        let mut loaded = sample.stress;
        for (i, row) in loaded.iter_mut().enumerate() {
            row[i] += pressure;
        }
        let volume = self.volume * det(&f);
        let six = to_six(&product(&loaded, &inverse));
        out.extend(six.map(|x| volume * x / self.cell_length));
        Ok(out)
    }
}
