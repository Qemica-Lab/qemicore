//! Explicit opt-in graph construction with fixed linear-bend frames.
use super::{
    Coordinates, Primitive, check_count,
    linear_bend::{dot, sub, unit},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use std::collections::BTreeSet;

/// cos(170 degrees): a construction-time choice, never a trajectory switch.
const LINEAR_COSINE: f64 = -0.984_807_753_012_208;
/// Prefer a molecular reference only when its transverse sine is at least 0.1.
const REFERENCE_SINE_SQUARED: f64 = 0.01;

impl Coordinates {
    /// Generate explicit-graph coordinates with smooth near-linear bends.
    ///
    /// Angles >=170 degrees become two transverse components. Prefer a fixed
    /// fourth-atom reference in the same input component; otherwise use a fixed
    /// Cartesian reference and add the three redundant direction components of
    /// that fragment's longest chord. These orientation rows carry a numerical
    /// rotational gauge, not additional physical vibrations or chemical bonds.
    /// Torsions incident to a replaced angle are omitted, not evaluated at a
    /// singular plane. Physical coverage is checked independently by linearize.
    ///
    /// Selections, references and primitives stay fixed during a trajectory.
    /// No reference reset, fragment connection or Cartesian fallback is implied.
    /// Ordinary [`Self::from_bonds`] and all current JobSpec defaults are unchanged.
    ///
    /// # Errors
    /// Invalid graph/geometry, singular references, cancellation, or a raw/final
    /// generated set exceeding 512 primitives. A deficient set remains explicit
    /// through [`super::Linearization::missing_degrees`].
    pub fn from_bonds_with_linear_bends(
        ctx: &Ctx,
        molecule: &Molecule,
        bonds: &[[usize; 2]],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let stage = ctx.stage("internal_linear_graph");
        let ctx = &*stage;
        ctx.check_cancelled()?;
        let mut primitives = Self::graph_primitives(ctx, molecule, bonds)?;
        let labels = components(molecule.len(), &primitives);
        let mut replaced = BTreeSet::new();
        let mut axial_fragments = BTreeSet::new();
        for primitive in primitives.clone() {
            ctx.check_cancelled()?;
            let Primitive::Angle(atoms) = primitive else {
                continue;
            };
            let [a, b, c] = atoms.map(|i| position(molecule, i));
            let cosine = dot(unit(sub(a, b), 1e-8)?, unit(sub(c, b), 1e-8)?);
            if cosine > LINEAR_COSINE {
                continue;
            }
            primitives.remove(&primitive);
            replaced.insert(atoms);
            if let Some(reference) = molecular_reference(ctx, molecule, atoms, &labels)? {
                for component in 0..2 {
                    primitives.insert(Primitive::ReferencedBend {
                        atoms: [atoms[0], atoms[1], atoms[2], reference],
                        component,
                    });
                }
            } else {
                let chord = unit(sub(c, a), 1e-8)?;
                let mut axis: u8 = 0;
                for k in 1..3_u8 {
                    if chord[usize::from(k)].abs() < chord[usize::from(axis)].abs() {
                        axis = k;
                    }
                }
                for component in 0..2 {
                    primitives.insert(Primitive::AxialBend {
                        atoms,
                        axis,
                        component,
                    });
                }
                axial_fragments.insert(labels[atoms[1]]);
            }
        }
        primitives.retain(|p| match p {
            Primitive::Dihedral([a, b, c, d]) => {
                !replaced.contains(&[(*a).min(*c), *b, (*a).max(*c)])
                    && !replaced.contains(&[(*b).min(*d), *c, (*b).max(*d)])
            }
            _ => true,
        });
        for label in axial_fragments {
            let atoms = longest_chord(ctx, molecule, &labels, label)?;
            for axis in 0..3 {
                primitives.insert(Primitive::Direction { atoms, axis });
            }
        }
        check_count(primitives.len())?;
        Self::new(ctx, molecule, primitives.into_iter().collect())
    }
}

fn position(mol: &Molecule, atom: usize) -> [f64; 3] {
    let p = mol.atoms[atom].position;
    [p.x, p.y, p.z]
}

fn components(n: usize, primitives: &BTreeSet<Primitive>) -> Vec<usize> {
    let mut labels: Vec<_> = (0..n).collect();
    for primitive in primitives {
        if let Primitive::Bond([a, b]) = *primitive {
            let (keep, remove) = (labels[a].min(labels[b]), labels[a].max(labels[b]));
            for label in &mut labels {
                if *label == remove {
                    *label = keep;
                }
            }
        }
    }
    labels
}

fn molecular_reference(
    ctx: &Ctx,
    mol: &Molecule,
    atoms: [usize; 3],
    labels: &[usize],
) -> Result<Option<usize>> {
    let [a, b, c] = atoms.map(|i| position(mol, i));
    let chord = unit(sub(c, a), 1e-8)?;
    let mut best = None;
    let mut sine_squared = REFERENCE_SINE_SQUARED;
    for i in 0..mol.len() {
        ctx.check_cancelled()?;
        if atoms.contains(&i) || labels[i] != labels[atoms[1]] {
            continue;
        }
        let Ok(direction) = unit(sub(position(mol, i), b), 1e-8) else {
            continue;
        };
        let candidate = 1. - dot(chord, direction).powi(2);
        if candidate >= REFERENCE_SINE_SQUARED && (best.is_none() || candidate > sine_squared) {
            best = Some(i);
            sine_squared = candidate;
        }
    }
    Ok(best)
}

fn longest_chord(ctx: &Ctx, mol: &Molecule, labels: &[usize], label: usize) -> Result<[usize; 2]> {
    let mut chosen = None;
    let mut longest = 0.;
    for a in 0..mol.len() {
        ctx.check_cancelled()?;
        if labels[a] != label {
            continue;
        }
        for (b, &other_label) in labels.iter().enumerate().skip(a + 1) {
            if other_label != label {
                continue;
            }
            let delta = sub(position(mol, b), position(mol, a));
            let length_squared = dot(delta, delta);
            if !length_squared.is_finite() {
                return Err(super::invalid("nonfinite linear-frame chord"));
            }
            if length_squared > longest {
                chosen = Some([a, b]);
                longest = length_squared;
            }
        }
    }
    chosen.ok_or_else(|| super::invalid("linear frame has no nonzero chord"))
}

#[cfg(test)]
mod tests;
