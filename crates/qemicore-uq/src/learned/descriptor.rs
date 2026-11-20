//! What a descriptor must satisfy, and one reference descriptor.
//!
//! # The contract
//!
//! This crate cannot see a molecule (it depends on no chemistry crate), so a
//! learned rung is a function of a plain feature vector the job layer
//! supplies. A rung is bound to the descriptor it was trained on by a
//! [`Contract`]: a name, a version and a length. A rung refuses to load
//! against any other, because a model evaluated on a descriptor it was not
//! fitted to returns a number with nothing wrong with it but its meaning.
//!
//! A descriptor named in a [`Contract`] promises, and its implementation must
//! test:
//!
//! 1. **fixed length**: every configuration the rung may see maps to a vector
//!    of [`Contract::length`] finite numbers;
//! 2. **invariance**: the vector does not change under translation or
//!    rotation of the geometry or under renumbering of the atoms, since the
//!    energy difference being learned does not;
//! 3. **continuity**: it is a continuous function of the nuclear positions,
//!    since the kernel assumes nearby descriptors mean nearby energies;
//! 4. **a version that moves** whenever the map changes in any digit.
//!
//! For training on gradients the caller also supplies the Jacobian of the
//! descriptor with respect to the Cartesian coordinates, one row per
//! coordinate. Nothing here differentiates a caller's descriptor.
//!
//! What the contract does **not** promise is injectivity: two different
//! geometries may share a descriptor. [`super::gp`] refuses two training
//! configurations that do, since no kernel model can fit both.
//!
//! # The reference descriptor
//!
//! [`run`] is the eigenvalue spectrum of the Coulomb matrix of Rupp,
//! Tkatchenko, Müller and von Lilienfeld (2012),
//!
//! ```text
//! M_AA = ½ Z_A^2.4,        M_AB = Z_A Z_B / |R_A − R_B|,
//! ```
//!
//! in atomic units. The matrix is padded with zero rows to
//! [`Settings::max_atoms`], which adds zero eigenvalues, and the spectrum is
//! sorted in **descending signed order**. Sorted by signed value the spectrum
//! of the padded matrix is a continuous function of the geometry; sorted by
//! magnitude it jumps wherever a positive and a negative eigenvalue pass each
//! other in size.
//!
//! The Jacobian is the Hellmann–Feynman derivative
//! `∂λ_k/∂R = v_kᵀ (∂M/∂R) v_k`, which exists only for a simple eigenvalue.
//! Where two entries of the padded spectrum lie within [`DEGENERACY_GAP`] of
//! each other relative to the largest, the sorted spectrum has a kink and the
//! Jacobian is **refused**; the descriptor itself is still returned on
//! request without one. A molecule with a threefold axis has degenerate
//! Coulomb eigenvalues at its symmetric geometry, so this descriptor supports
//! gradient training only away from such geometries.
//!
//! It is a reference, chosen because it needs nothing outside the tensor
//! core, and it is known to be a weak descriptor: the spectrum has `N`
//! numbers for `3N − 6` degrees of freedom and so cannot be injective beyond
//! four atoms.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use serde::{Deserialize, Serialize};

use super::{MAX_FEATURES, invalid, text, too_large};

/// Name of the reference descriptor.
pub const NAME: &str = "coulomb-eigenvalues";
/// Its version; moves whenever [`run`] would return a different number.
pub const VERSION: u32 = 1;
/// Exponent of the nuclear charge on the Coulomb matrix's diagonal.
pub const DIAGONAL_EXPONENT: f64 = 2.4;
/// Relative gap between two entries of the padded spectrum below which the
/// Jacobian is refused.
pub const DEGENERACY_GAP: f64 = 1e-8;
/// Most atoms the reference descriptor takes.
pub const MAX_ATOMS: usize = MAX_FEATURES;

/// The identity of a descriptor: what a rung is bound to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    /// Name of the map from a geometry to a feature vector.
    pub name: String,
    /// Version of that map.
    pub version: u32,
    /// Length of the feature vector.
    pub length: usize,
}

impl Contract {
    /// Refuse an empty name or a length outside `1..=MAX_FEATURES`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] or [`QError::Unsupported`] accordingly.
    pub fn validate(&self) -> Result<()> {
        text("descriptor.name", &self.name)?;
        if self.length == 0 {
            return Err(invalid("descriptor.length", "a descriptor of length zero"));
        }
        if self.length > MAX_FEATURES {
            return Err(too_large(format!(
                "a descriptor of length {}; the ceiling is {MAX_FEATURES}",
                self.length
            )));
        }
        Ok(())
    }
}

impl std::fmt::Display for Contract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{} (length {})", self.name, self.version, self.length)
    }
}

/// Options of the reference descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Length of the descriptor: the largest molecule the rung will see.
    pub max_atoms: usize,
    /// Also return the Jacobian with respect to the Cartesian coordinates.
    pub jacobian: bool,
}

/// A descriptor and, on request, its Jacobian.
#[derive(Debug, Clone, PartialEq)]
pub struct Descriptor {
    /// What produced it.
    pub contract: Contract,
    /// The feature vector, of length [`Contract::length`].
    pub features: Vec<f64>,
    /// `∂features/∂R`, row-major: one row of [`Contract::length`] entries per
    /// Cartesian coordinate, atoms in input order, `x, y, z` within an atom,
    /// in the descriptor's unit per Bohr.
    pub jacobian: Option<Vec<f64>>,
}

/// The sorted eigenvalue spectrum of the zero-padded Coulomb matrix.
///
/// `charges` are nuclear charges and `coordinates` Cartesian positions in
/// Bohr, in the same atom order.
///
/// # Errors
/// [`QError::InvalidInput`] for no atoms, mismatched lengths, a non-finite or
/// non-positive charge, a non-finite coordinate, or two nuclei at one point;
/// [`QError::Unsupported`] for more atoms than [`Settings::max_atoms`] or
/// than [`MAX_ATOMS`], and for a Jacobian at a degenerate spectrum; and
/// whatever the eigensolver returns, cancellation included.
pub fn run(
    ctx: &Ctx,
    charges: &[f64],
    coordinates: &[[f64; 3]],
    settings: &Settings,
) -> Result<Descriptor> {
    ctx.check_cancelled()?;
    let atoms = charges.len();
    let length = settings.max_atoms;
    if atoms == 0 || coordinates.len() != atoms {
        return Err(invalid(
            "descriptor",
            format!(
                "{atoms} charges and {} positions; one position per atom and at least one atom",
                coordinates.len()
            ),
        ));
    }
    if length > MAX_ATOMS || atoms > length {
        return Err(too_large(format!(
            "{atoms} atoms in a descriptor of length {length}; the descriptor must be at \
             least as long as the molecule and at most {MAX_ATOMS}"
        )));
    }
    if charges.iter().any(|z| !(z.is_finite() && *z > 0.0))
        || coordinates.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "descriptor",
            "nuclear charges must be positive and finite, and coordinates finite",
        ));
    }

    let mut matrix = Matrix::zeros_budgeted(ctx, atoms, atoms)?;
    for a in 0..atoms {
        matrix.set(a, a, 0.5 * charges[a].powf(DIAGONAL_EXPONENT));
        for b in 0..a {
            let distance = separation(&coordinates[a], &coordinates[b]);
            let value = charges[a] * charges[b] / distance;
            if !value.is_finite() {
                return Err(invalid(
                    "descriptor",
                    format!("atoms {b} and {a} coincide, or are too close to represent"),
                ));
            }
            matrix.set(a, b, value);
            matrix.set(b, a, value);
        }
    }
    let (eigenvalues, vectors) = linalg::eigh(ctx, &matrix)?;

    // The padded spectrum, descending: `Some(k)` is eigenvalue `k` of the
    // molecule's own block, `None` a zero from the padding.
    let mut order: Vec<(f64, Option<usize>)> = eigenvalues
        .iter()
        .enumerate()
        .map(|(k, &value)| (value, Some(k)))
        .chain(std::iter::repeat_n((0.0, None), length - atoms))
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let features: Vec<f64> = order.iter().map(|entry| entry.0).collect();

    let jacobian = if settings.jacobian {
        Some(jacobian(ctx, charges, coordinates, &order, &vectors)?)
    } else {
        None
    };

    Ok(Descriptor {
        contract: Contract {
            name: NAME.into(),
            version: VERSION,
            length,
        },
        features,
        jacobian,
    })
}

/// The Hellmann–Feynman Jacobian of the padded, sorted spectrum `order`.
fn jacobian(
    ctx: &Ctx,
    charges: &[f64],
    coordinates: &[[f64; 3]],
    order: &[(f64, Option<usize>)],
    vectors: &Matrix<f64>,
) -> Result<Vec<f64>> {
    let (atoms, length) = (charges.len(), order.len());
    let scale = order
        .iter()
        .fold(0.0_f64, |held, entry| held.max(entry.0.abs()));
    for pair in order.windows(2) {
        let both_padding = pair[0].1.is_none() && pair[1].1.is_none();
        if !both_padding && pair[0].0 - pair[1].0 <= DEGENERACY_GAP * scale {
            return Err(QError::Unsupported {
                what: format!(
                    "the Jacobian of the {NAME} descriptor at a degenerate spectrum: two \
                     entries, {:e} and {:e}, lie within {DEGENERACY_GAP:e} of the largest",
                    pair[0].0, pair[1].0
                ),
                hint: Some(
                    "a sorted eigenvalue has no derivative where it meets another; train on \
                     energies alone at this geometry, or use a descriptor that is \
                     differentiable there"
                        .into(),
                ),
            });
        }
    }
    let mut jacobian = vec![0.0; 3 * atoms * length];
    for (position, entry) in order.iter().enumerate() {
        ctx.check_cancelled()?;
        let Some(k) = entry.1 else { continue };
        let vector = vectors.column(k);
        for a in 0..atoms {
            for b in 0..atoms {
                if a == b {
                    continue;
                }
                let distance = separation(&coordinates[a], &coordinates[b]);
                let factor = -2.0 * vector[a] * vector[b] * charges[a] * charges[b]
                    / (distance * distance * distance);
                for axis in 0..3 {
                    jacobian[(3 * a + axis) * length + position] +=
                        factor * (coordinates[a][axis] - coordinates[b][axis]);
                }
            }
        }
    }
    Ok(jacobian)
}

fn separation(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut sum = 0.0;
    for axis in 0..3 {
        sum += (a[axis] - b[axis]) * (a[axis] - b[axis]);
    }
    sum.sqrt()
}
