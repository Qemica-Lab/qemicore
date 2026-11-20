//! Which soft modes need a rotated-grid recheck, and what the recheck says.
//!
//! # Why orientation matters at all
//!
//! Standard atom-centred DFT integration grids are not rotationally
//! invariant. The energy changes, slightly, when the molecule is rotated
//! against the grid; a stiff mode never notices, but a mode below about
//! 100 cm⁻¹ has a curvature small enough that the grid's orientation
//! dependence is a visible fraction of it. Bootsma and Wheeler showed the
//! low-lying frequency of 2-butyne varying with orientation with 90°
//! periodicity on a (75,302) grid, and relative free energies moving by up to
//! about 4 kcal/mol on Gaussian's Fine grid through exactly these modes
//! (ChemRxiv 10.26434/chemrxiv.8864204).
//!
//! The cheapest honest check is to compute the Hessian again with the
//! molecule rotated by a generic rotation and compare the soft modes. This
//! module holds the decision (which modes, whether to recheck at all) and the
//! comparison; the workflow layer owns the recomputation, because only it
//! knows whether the method has a grid. A Hartree–Fock or plane-free method
//! with exact integrals has no grid and needs no recheck — the flag is
//! raised only when the caller says a grid is involved.

use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};

use super::Vibrations;

/// Default soft-mode threshold for the recheck, cm⁻¹ (Bootsma–Wheeler's
/// "modes below 100 cm⁻¹").
pub const DEFAULT_THRESHOLD: f64 = 100.0;

/// A generic rotation for the recheck: Euler angles (z-y-z, radians) chosen
/// to avoid every rotation that maps a Lebedev-type octahedral grid onto
/// itself (no multiple of 90° or of the tetrahedral angles).
pub const DEFAULT_EULER: [f64; 3] = [0.371, 0.913, 1.737];

/// The recheck decision.
#[derive(Debug, Clone, PartialEq)]
pub struct GridRecheck {
    /// Indices (wavenumber order) of the modes that need it.
    pub modes: Vec<usize>,
    /// Their wavenumbers, cm⁻¹, imaginary negative.
    pub wavenumbers: Vec<f64>,
    /// Whether a recheck is recommended at all.
    pub recommended: bool,
    /// Rotation matrix to apply to the geometry for the recheck.
    pub rotation: [[f64; 3]; 3],
}

/// Decide whether a rotated-grid recheck is needed: any mode with
/// `|ν| < threshold` (imaginary included — a small imaginary mode on a grid
/// is exactly the kind that can be an orientation artefact) when the method
/// uses an integration grid.
#[must_use]
pub fn grid_recheck(vibrations: &Vibrations, uses_grid: bool, threshold: f64) -> GridRecheck {
    let modes: Vec<usize> = if uses_grid {
        (0..vibrations.wavenumbers.len())
            .filter(|&k| vibrations.wavenumbers[k].abs() < threshold)
            .collect()
    } else {
        Vec::new()
    };
    GridRecheck {
        wavenumbers: modes.iter().map(|&k| vibrations.wavenumbers[k]).collect(),
        recommended: !modes.is_empty(),
        modes,
        rotation: euler(DEFAULT_EULER),
    }
}

/// The rotation matrix of z-y-z Euler angles.
#[must_use]
pub fn euler(angles: [f64; 3]) -> [[f64; 3]; 3] {
    let (a, b, c) = (angles[0], angles[1], angles[2]);
    let rz = |t: f64| {
        [
            [t.cos(), -t.sin(), 0.0],
            [t.sin(), t.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]
    };
    let ry = |t: f64| {
        [
            [t.cos(), 0.0, t.sin()],
            [0.0, 1.0, 0.0],
            [-t.sin(), 0.0, t.cos()],
        ]
    };
    mul(mul(rz(a), ry(b)), rz(c))
}

fn mul(x: [[f64; 3]; 3], y: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| x[i][k] * y[k][j]).sum()))
}

/// `mol` rotated rigidly about its centroid: the geometry the workflow
/// recomputes the Hessian at.
///
/// # Errors
/// Propagates molecule construction failures.
pub fn rotate(mol: &Molecule, rotation: &[[f64; 3]; 3]) -> Result<Molecule> {
    let n = mol.atoms.len() as f64;
    let centre: [f64; 3] = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z][k])
            .sum::<f64>()
            / n
    });
    let atoms = mol
        .atoms
        .iter()
        .map(|a| {
            let d = [
                a.position.x - centre[0],
                a.position.y - centre[1],
                a.position.z - centre[2],
            ];
            let p: [f64; 3] = std::array::from_fn(|i| {
                centre[i] + (0..3).map(|k| rotation[i][k] * d[k]).sum::<f64>()
            });
            Atom {
                z: a.z,
                position: Point::bohr(p[0], p[1], p[2]),
            }
        })
        .collect();
    Molecule::new(atoms, mol.charge, mol.multiplicity)
}

/// What the recheck found for one mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModeShift {
    /// Mode index in the reference ordering.
    pub mode: usize,
    /// Reference wavenumber, cm⁻¹.
    pub reference: f64,
    /// Matched wavenumber in the rotated calculation, cm⁻¹.
    pub rotated: f64,
    /// Overlap `|d_refᵀ R⁻¹ d_rot|` of the matched modes (1 for a clean match).
    pub overlap: f64,
}

/// The recheck's verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct GridComparison {
    /// One entry per rechecked mode.
    pub shifts: Vec<ModeShift>,
    /// Largest `|rotated − reference|`, cm⁻¹: the orientation (grid) error
    /// term for these modes, usable as a per-mode bound in
    /// [`super::uncertainty`]. It also contains the orientation dependence
    /// of an axis-aligned finite-difference stencil (of the order of the
    /// stencil's truncation), which is an error of the same kind.
    pub max_shift: f64,
}

/// Compare the rechecked modes of a calculation at `rotation · geometry`
/// with the reference, matching each by the largest overlap after rotating
/// the rotated modes back.
///
/// # Errors
/// Refuses mismatched atom counts or mode counts and an out-of-range mode.
pub fn compare(
    reference: &Vibrations,
    rotated: &Vibrations,
    rotation: &[[f64; 3]; 3],
    modes: &[usize],
) -> Result<GridComparison> {
    if reference.normal_modes.len() != rotated.normal_modes.len()
        || modes.iter().any(|k| *k >= reference.normal_modes.len())
    {
        return Err(QError::InvalidInput {
            field: "vibrations.grid_recheck".into(),
            message: "the two analyses must have the same modes and the rechecked modes must exist"
                .into(),
        });
    }
    let back = |d: &[f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|k| rotation[k][i] * d[k]).sum())
    };
    let mut shifts = Vec::new();
    let mut max_shift = 0.0_f64;
    for &k in modes {
        let r = &reference.normal_modes[k].displacements;
        let (mut best, mut overlap) = (0, -1.0_f64);
        for (l, mode) in rotated.normal_modes.iter().enumerate() {
            if mode.displacements.len() != r.len() {
                return Err(QError::InvalidInput {
                    field: "vibrations.grid_recheck".into(),
                    message: "atom counts differ".into(),
                });
            }
            let o: f64 = mode
                .displacements
                .iter()
                .zip(r)
                .map(|(d, e)| {
                    let b = back(d);
                    b[0] * e[0] + b[1] * e[1] + b[2] * e[2]
                })
                .sum::<f64>()
                .abs();
            if o > overlap {
                (best, overlap) = (l, o);
            }
        }
        let shift = ModeShift {
            mode: k,
            reference: reference.wavenumbers[k],
            rotated: rotated.wavenumbers[best],
            overlap,
        };
        max_shift = max_shift.max((shift.rotated - shift.reference).abs());
        shifts.push(shift);
    }
    Ok(GridComparison { shifts, max_shift })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;

    fn morse(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let n = mol.atoms.len();
        let mut e = 0.0;
        let mut g = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
                let v = [q.x - p.x, q.y - p.y, q.z - p.z];
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let x = (-(r - 1.9)).exp();
                e += 0.1 * (1.0 - x).powi(2);
                let de = 0.2 * x * (1.0 - x) / r;
                for k in 0..3 {
                    g[j][k] += de * v[k];
                    g[i][k] -= de * v[k];
                }
            }
        }
        (e, g)
    }

    fn molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.5, 1.0, 0.2)).unwrap(),
                Atom::new("H", Point::bohr(-1.4, 1.1, -0.1)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    #[test]
    fn soft_modes_are_flagged_only_with_a_grid() {
        let ctx = Ctx::new();
        let mol = molecule();
        let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m))).unwrap();
        let v = crate::vibrations::run(&ctx, &mol, &h.matrix).unwrap();
        let threshold = v.wavenumbers[0].abs() + 1.0;
        let with = grid_recheck(&v, true, threshold);
        assert!(with.recommended && with.modes == vec![0]);
        let without = grid_recheck(&v, false, threshold);
        assert!(!without.recommended && without.modes.is_empty());
        let r = with.rotation;
        for i in 0..3 {
            for j in 0..3 {
                let rtr: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
                assert!((rtr - f64::from(u8::from(i == j))).abs() < 1e-14);
            }
        }
    }

    /// A rotation-invariant surface shows no orientation shift: the recheck
    /// matches every mode with overlap one and reports a zero grid term.
    #[test]
    fn an_invariant_surface_recheck_reports_no_shift() {
        let ctx = Ctx::new();
        let mol = molecule();
        let rotation = euler(DEFAULT_EULER);
        let turned = rotate(&mol, &rotation).unwrap();
        let a = crate::vibrations::run(
            &ctx,
            &mol,
            &crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
                .unwrap()
                .matrix,
        )
        .unwrap();
        let b = crate::vibrations::run(
            &ctx,
            &turned,
            &crate::hessian::build(&ctx, &turned, 1e-3, |_, m| Ok(morse(m)))
                .unwrap()
                .matrix,
        )
        .unwrap();
        let cmp = compare(&a, &b, &rotation, &[0, 1, 2]).unwrap();
        // Not zero: the Cartesian finite-difference stencil is itself axis
        // aligned, so its O(h²) truncation changes with orientation (1.1e-3
        // cm-1 here at h = 1e-3 bohr). A real recheck's shift therefore
        // includes the stencil's orientation error; it is far below any grid
        // effect worth flagging, but it sets the floor of what the recheck
        // can resolve.
        assert!(cmp.max_shift < 1e-2, "shift {}", cmp.max_shift);
        assert!(cmp.shifts.iter().all(|s| (s.overlap - 1.0).abs() < 1e-6));
    }
}
