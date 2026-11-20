//! Checked work and capacity planning for the existing native sampling rules.
//!
//! Callers own the surface reservation through its last use. In particular,
//! two-stage and ensemble RESP already fund their surfaces together.

use super::{
    CHELPG_HEAD_SPACE_ANGSTROM, CHELPG_SPACING_ANGSTROM, MK_DENSITY_PER_ANGSTROM2, MK_SHELLS,
    Scheme, admissible, distance,
};
use qemicore_common::{Result, ctx::Ctx, error::QError, units::Length};
use qemicore_mol::Molecule;

const MAX_ATOMS: usize = 256;
const MAX_TRIALS: usize = 1 << 24;
const MAX_POINTS: usize = 1 << 20;

pub(super) struct Plan<'a> {
    molecule: &'a Molecule,
    radii: &'a [f64],
    grid: Option<Grid>,
    capacity: usize,
}

struct Grid {
    counts: [usize; 3],
    origin: [f64; 3],
    spacing: f64,
    head: f64,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "esp.surface".into(),
        message: message.into(),
    }
}

pub(super) fn validate_molecule(mol: &Molecule) -> Result<()> {
    if mol.atoms.is_empty() || mol.atoms.len() > MAX_ATOMS {
        return Err(invalid("native charge surfaces require 1–256 atoms"));
    }
    if mol.atoms.iter().any(|a| {
        [a.position.x, a.position.y, a.position.z]
            .iter()
            .any(|v| !v.is_finite())
    }) {
        return Err(invalid("surface coordinates must be finite"));
    }
    Ok(())
}

impl<'a> Plan<'a> {
    pub(super) fn new(mol: &'a Molecule, radii: &'a [f64], scheme: Scheme) -> Result<Self> {
        validate_molecule(mol)?;
        if radii.len() != mol.atoms.len() || radii.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(invalid("expected one finite positive radius per atom"));
        }
        let grid = if scheme == Scheme::Chelpg {
            Some(Grid::new(mol)?)
        } else {
            None
        };
        let trials = if let Some(grid) = &grid {
            grid.counts.iter().try_fold(1_usize, |n, c| {
                n.checked_mul(*c)
                    .filter(|&v| v <= MAX_TRIALS)
                    .ok_or_else(|| invalid("surface exceeds 16777216 trial points"))
            })?
        } else {
            let mut total = 0_usize;
            for shell in MK_SHELLS {
                for radius in radii {
                    total = total
                        .checked_add(shell_count(radius * shell)?)
                        .filter(|&v| v <= MAX_TRIALS)
                        .ok_or_else(|| invalid("surface exceeds 16777216 trial points"))?;
                }
            }
            total
        };
        Ok(Self {
            molecule: mol,
            radii,
            grid,
            capacity: trials.min(MAX_POINTS),
        })
    }

    /// Point capacity, two potential buffers, inverse distances, solve buffers
    /// and conservative l<=6 native integral scratch. Atom/sample bounds make
    /// these u64 products safe (and the inverse matrix fits a 32-bit usize).
    pub(super) fn workspace_bytes(&self) -> u64 {
        workspace_bytes(self.molecule.len(), self.capacity)
    }

    pub(super) fn points(&self, ctx: Option<&Ctx>) -> Result<Vec<[f64; 3]>> {
        check_cancelled(ctx)?;
        let mol = self.molecule;
        let radii = self.radii;
        let mut out = Vec::with_capacity(self.capacity);
        if let Some(grid) = &self.grid {
            for ix in 0..grid.counts[0] {
                for iy in 0..grid.counts[1] {
                    for iz in 0..grid.counts[2] {
                        if iz % 256 == 0 {
                            check_cancelled(ctx)?;
                        }
                        let point = [
                            grid.origin[0] + grid.spacing * ix as f64,
                            grid.origin[1] + grid.spacing * iy as f64,
                            grid.origin[2] + grid.spacing * iz as f64,
                        ];
                        if admissible(mol, radii, point, grid.head) {
                            push(&mut out, point)?;
                        }
                    }
                }
            }
        } else {
            connolly(ctx, mol, radii, &mut out)?;
        }
        check_cancelled(ctx)?;
        Ok(out)
    }
}

/// Called only after the molecule's bounded atom count has been validated.
pub(super) fn maximum_workspace_bytes(atoms: usize) -> u64 {
    workspace_bytes(atoms, MAX_POINTS)
}

fn workspace_bytes(atoms: usize, capacity: usize) -> u64 {
    (16 << 20) + capacity as u64 * (48 + 8 * atoms as u64) + 128 * (atoms as u64 + 1).pow(2)
}

impl Grid {
    fn new(mol: &Molecule) -> Result<Self> {
        let spacing = Length::angstrom(CHELPG_SPACING_ANGSTROM).as_bohr();
        let head = Length::angstrom(CHELPG_HEAD_SPACE_ANGSTROM).as_bohr();
        let mut low = [f64::MAX; 3];
        let mut high = [f64::MIN; 3];
        for atom in &mol.atoms {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            for k in 0..3 {
                low[k] = low[k].min(r[k] - head);
                high[k] = high[k].max(r[k] + head);
            }
        }
        let mut counts = [0; 3];
        let mut origin = [0.0; 3];
        for k in 0..3 {
            let span = high[k] - low[k];
            counts[k] = bounded_count((span / spacing).floor() + 1.0)?;
            if span <= 0.0 {
                return Err(invalid(
                    "CHELPG padding is not representable at these coordinates",
                ));
            }
            let used = spacing * (counts[k] - 1) as f64;
            origin[k] = low[k] + (span - used) / 2.0;
            if !origin[k].is_finite() {
                return Err(invalid("CHELPG grid origin is not finite"));
            }
        }
        Ok(Self {
            counts,
            origin,
            spacing,
            head,
        })
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "finite integer counts are checked in 1..=2^24 before conversion"
)]
fn bounded_count(value: f64) -> Result<usize> {
    if !value.is_finite() || !(1.0..=MAX_TRIALS as f64).contains(&value) {
        return Err(invalid("surface axis/shell exceeds 16777216 trial points"));
    }
    Ok(value as usize)
}

fn shell_count(radius: f64) -> Result<usize> {
    let density = MK_DENSITY_PER_ANGSTROM2 / Length::angstrom(1.0).as_bohr().powi(2);
    let area = 4.0 * std::f64::consts::PI * radius * radius;
    bounded_count((area * density).round().max(1.0))
}

fn check_cancelled(ctx: Option<&Ctx>) -> Result<()> {
    ctx.map_or(Ok(()), Ctx::check_cancelled)
}

fn push(out: &mut Vec<[f64; 3]>, point: [f64; 3]) -> Result<()> {
    if out.len() == MAX_POINTS {
        return Err(invalid("surface exceeds 1048576 retained points"));
    }
    if point.iter().any(|v| !v.is_finite()) {
        return Err(invalid("surface point is not finite"));
    }
    out.push(point);
    Ok(())
}

fn connolly(
    ctx: Option<&Ctx>,
    mol: &Molecule,
    radii: &[f64],
    out: &mut Vec<[f64; 3]>,
) -> Result<()> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    for shell in MK_SHELLS {
        let scaled: Vec<f64> = radii.iter().map(|r| r * shell).collect();
        for (a, atom) in mol.atoms.iter().enumerate() {
            check_cancelled(ctx)?;
            let radius = scaled[a];
            let count = shell_count(radius)?;
            for i in 0..count {
                if i % 256 == 0 {
                    check_cancelled(ctx)?;
                }
                let z = 1.0 - (2.0 * i as f64 + 1.0) / count as f64;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let theta = golden * i as f64;
                let point = [
                    atom.position.x + radius * r * theta.cos(),
                    atom.position.y + radius * r * theta.sin(),
                    atom.position.z + radius * z,
                ];
                let buried = mol
                    .atoms
                    .iter()
                    .zip(&scaled)
                    .enumerate()
                    .any(|(b, (other, r))| b != a && distance(point, other) < *r);
                if !buried {
                    push(out, point)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
