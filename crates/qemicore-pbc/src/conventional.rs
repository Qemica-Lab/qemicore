//! Native symmetry-oriented conventional lattice bases from primitive crystals.
//!
//! The Laue-axis rules follow section VI B of Togo, Shinohara and Tanaka,
//! <https://arxiv.org/abs/1808.01590>. Axis and perpendicular-plane kernels are
//! solved with native integer arithmetic, not a lookup database or external code.
//! This selects a lattice basis, not a Hall setting, origin or Wyckoff label.

pub mod crystal;
mod integer;
mod orientation;
#[cfg(test)]
mod tests;

use crate::{
    Lattice,
    lattice::invalid,
    niggli,
    point_group::{self, CrystalSystem, PointGroup},
    primitive,
};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use serde::Serialize;

type Vector = [i64; 3];
type Matrix = [Vector; 3];

/// Identity of the native conventional-basis convention.
pub const METHOD: &str = "native-conventional-lattice-basis/1";

/// Translation centering in the returned ordered axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Centering {
    /// Primitive.
    P,
    /// Faces normal to a. Conventional basis selection normalizes this to C.
    A,
    /// Faces normal to b. Conventional basis selection normalizes this to C.
    B,
    /// Faces normal to c.
    C,
    /// Body centered.
    I,
    /// Face centered.
    F,
    /// Rhombohedrally centered hexagonal axes, obverse setting.
    R,
}

/// Explicit numerical work settings; no automatic tolerance tightening.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Niggli controls for the triclinic case. Validated for every call.
    pub niggli: niggli::Settings,
    /// Total swaps/shears across all candidate basal-plane reductions.
    /// Zero accepts only planes already reduced without a transformation.
    pub max_plane_steps: usize,
}

/// Conventional lattice basis relative to the supplied primitive reduction.
/// No sites or electronic quantities are transformed by this result.
#[derive(Debug, Clone, Copy)]
pub struct Basis {
    /// Right-handed vectors in the original Cartesian body frame, without fitting.
    pub lattice: Lattice,
    /// Integer row M: `new[i] = sum_j M[i][j] primitive[j]`.
    /// Its signed determinant compensates input handedness.
    pub transform: Matrix,
    /// Conventional volume divided by primitive volume, exactly |det M|.
    pub index: u32,
    /// Native crystal class of the primitive input's completed detection.
    pub point_group: PointGroup,
    /// Translation centering in the returned axes.
    pub centering: Centering,
    /// Exact translation numerators over `index`, lexically ordered.
    /// Only the first `index` entries are used; unused entries are zero.
    pub translation_numerators: [[i64; 3]; 4],
    /// Actual basal-plane swaps/shears across candidate selection.
    pub plane_steps: usize,
    /// Actual triclinic Niggli transformations, zero in other systems.
    pub niggli_steps: usize,
    /// Measured discrepancy of V_conventional / (index * V_primitive) from one.
    pub relative_volume_residual: f64,
}

/// Select a symmetry-oriented conventional lattice basis from a native primitive result.
///
/// Requiring [`primitive::Reduction`] ties the basis to the completed native
/// motif and symmetry searches. Triclinic cells use Niggli reduction; monoclinic
/// cells use unique b and P/C centering; tetragonal/hexagonal axes use principal c;
/// orthorhombic/cubic cells use symmetry axes. Rhombohedral cells use obverse
/// hexagonal R axes. Cartesian vectors are never idealized, rotated or averaged.
///
/// The integer transform is relative to `primitive.crystal()`, not its original
/// unreduced input. Neither motif expansion nor symmetry-operation conjugation,
/// origin selection, Hall/space-group matching or automatic JobSpec dispatch is
/// performed. Axis signs and equal-length choices are deterministic for this
/// representation, not a universal hash or external-engine setting convention.
///
/// # Errors
/// Refuses invalid settings, exhausted plane/Niggli work, excessive integer
/// entries, inconsistent symmetry axes/centering, intermediate lattice-domain
/// failure, measured volume loss above 1e-8 and cancellation. No partial basis.
pub fn run(ctx: &Ctx, primitive: &primitive::Reduction<'_>, settings: Settings) -> Result<Basis> {
    ctx.check_cancelled()?;
    if !settings.niggli.relative_tolerance.is_finite()
        || !(1e-14..=1e-6).contains(&settings.niggli.relative_tolerance)
    {
        return Err(invalid(
            "conventional.relative_tolerance",
            "expected 1e-14..=1e-6",
        ));
    }
    let class = point_group::from_detection(ctx, primitive.symmetry())?;
    select(
        ctx,
        primitive.crystal().lattice(),
        primitive.symmetry().operations(),
        class,
        settings,
    )
}

fn select(
    ctx: &Ctx,
    lattice: &Lattice,
    operations: &[crate::symmetry::Operation],
    class: PointGroup,
    settings: Settings,
) -> Result<Basis> {
    let mut work = orientation::Work {
        ctx,
        steps: 0,
        limit: settings.max_plane_steps,
    };
    let (transform, niggli_steps) = if class.crystal_system == CrystalSystem::Triclinic {
        let r = niggli::run(ctx, lattice, settings.niggli)?;
        (r.transform, r.steps)
    } else {
        (
            orientation::choose(&mut work, lattice, operations, class)?,
            0,
        )
    };
    let transform = normalize(lattice, transform, class.crystal_system)?;
    let (index, translations) = integer::cosets(transform)?;
    let centering = centering(index, translations)?;
    ensure_centering(class.crystal_system, centering)?;
    let new = transformed(lattice, transform)?;
    let residual = (new.volume_bohr3() / (f64::from(index) * lattice.volume_bohr3()) - 1.).abs();
    if !new.is_right_handed() || !residual.is_finite() || residual > 1e-8 {
        return Err(invalid(
            "conventional.volume",
            "basis reconstruction lost handedness or volume",
        ));
    }
    ctx.check_cancelled()?;
    Ok(Basis {
        lattice: new,
        transform,
        index,
        point_group: class,
        centering,
        translation_numerators: translations,
        plane_steps: work.steps,
        niggli_steps,
        relative_volume_residual: residual,
    })
}

fn transformed(lattice: &Lattice, m: Matrix) -> Result<Lattice> {
    let old = lattice.vectors_bohr();
    Lattice::new(m.map(|row| {
        std::array::from_fn(|i| {
            Length::bohr(
                (row[0] as f64 * old[0][i] + row[1] as f64 * old[1][i]) + row[2] as f64 * old[2][i],
            )
        })
    }))
}

fn centering(index: u32, translations: [[i64; 3]; 4]) -> Result<Centering> {
    use Centering::{A, B, C, F, I, P, R};
    match (index, &translations[..index as usize]) {
        (1, [[0, 0, 0]]) => Ok(P),
        (2, [[0, 0, 0], [0, 1, 1]]) => Ok(A),
        (2, [[0, 0, 0], [1, 0, 1]]) => Ok(B),
        (2, [[0, 0, 0], [1, 1, 0]]) => Ok(C),
        (2, [[0, 0, 0], [1, 1, 1]]) => Ok(I),
        (3, [[0, 0, 0], [1, 2, 2], [2, 1, 1]] | [[0, 0, 0], [1, 2, 1], [2, 1, 2]]) => Ok(R),
        (4, [[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]) => Ok(F),
        _ => Err(invalid(
            "conventional.centering",
            "nonconventional translation quotient",
        )),
    }
}

fn ensure_centering(system: CrystalSystem, c: Centering) -> Result<()> {
    use CrystalSystem::{
        Cubic, Hexagonal, Monoclinic, Orthorhombic, Tetragonal, Triclinic, Trigonal,
    };
    let valid = match system {
        Triclinic | Hexagonal => c == Centering::P,
        Monoclinic => matches!(c, Centering::P | Centering::C),
        Orthorhombic => matches!(c, Centering::P | Centering::C | Centering::I | Centering::F),
        Tetragonal => matches!(c, Centering::P | Centering::I),
        Trigonal => matches!(c, Centering::P | Centering::R),
        Cubic => matches!(c, Centering::P | Centering::I | Centering::F),
    };
    if valid {
        Ok(())
    } else {
        Err(invalid(
            "conventional.centering",
            "centering is inconsistent with the crystal system",
        ))
    }
}

fn normalize(lattice: &Lattice, mut m: Matrix, system: CrystalSystem) -> Result<Matrix> {
    let (index, translations) = integer::cosets(m)?;
    let c = centering(index, translations)?;
    if system == CrystalSystem::Monoclinic {
        match c {
            Centering::A => {
                m.swap(0, 2);
                m[1] = m[1].map(|x| -x);
            }
            Centering::I => {
                let old = m;
                m[0] = integer::subtract(old[0], old[2], -1)?;
                m[2] = old[0].map(|x| -x);
            }
            _ => {}
        }
        if orientation::dot(lattice, m[0], m[2]) > 0. {
            m[2] = m[2].map(|x| -x);
        }
    } else if system == CrystalSystem::Orthorhombic {
        match c {
            Centering::A => m.rotate_left(1),
            Centering::B => m.rotate_right(1),
            _ => {}
        }
    }
    // For rhombohedral axes choose obverse without rotating the Cartesian body.
    if c == Centering::R && translations[1] == [1, 2, 1] {
        m.swap(0, 1);
    }
    if (integer::determinant(m) > 0) != lattice.is_right_handed() {
        // Reverse all axes: metric/centering are unchanged and handedness flips.
        m = m.map(|row| row.map(|x| -x));
    }
    Ok(m)
}
