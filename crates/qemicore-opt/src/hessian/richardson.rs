//! Richardson extrapolation of the finite-difference columns behind the soft
//! modes, and only those.
//!
//! # Why columns, and why only these
//!
//! A central difference carries an `O(h²)` truncation. Halving the step and
//! combining, `H_R = (4 H(h/2) − H(h)) / 3`, removes it at the cost of two
//! more gradients per displaced coordinate. Doing that for the whole matrix
//! doubles the bill for an improvement that is invisible on stiff modes: a
//! curvature error `δk` moves a frequency by `δk / (2ω)`, so a `1e-6` error
//! that is nothing at 3000 cm⁻¹ is the whole answer at 30 cm⁻¹.
//!
//! The columns worth refining are therefore chosen from the soft modes
//! themselves. In mass-weighted coordinates mode `k` is the unit vector `u_k`,
//! and the error of raw row `c` enters its eigenvalue through `u_kc`; the
//! score of coordinate `c` is `Σ_k u_kc²` over the soft (and imaginary)
//! modes, and coordinates are taken in decreasing score until a requested
//! fraction of the soft modes' weight is covered. A methyl torsion picks the
//! three hydrogens' tangential coordinates; a stiff skeleton is left alone.
//!
//! # What the refined matrix is
//!
//! Refined rows replace the original rows, and — before symmetrizing — also
//! the mirrored column entries, so the refined information is not diluted by
//! averaging it with the unrefined route to the same mixed partial. Two
//! refined rows meeting at one element are averaged. The pair difference
//! `H(h) − H(h/2)` is kept: for a central difference `(4/3)(H(h) − H(h/2))`
//! estimates the unrefined truncation, which is the "Richardson pair" input to
//! the frequency error model of [`crate::vibrations::uncertainty`].

use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::diagnostics::{AsymmetryReport, asymmetry};
use super::probe;
use super::{Hessian, finish, validate_stencil};
use crate::project::RigidModes;

/// Which columns to refine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// Modes at or below this wavenumber (cm⁻¹), imaginary ones included,
    /// count as soft.
    pub soft_below: f64,
    /// Fraction of the soft modes' summed weight `Σ_k Σ_c u_kc²` the chosen
    /// columns must cover.
    pub capture: f64,
    /// Upper limit on the number of columns.
    pub max_columns: usize,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            soft_below: 200.0,
            capture: 0.99,
            max_columns: usize::MAX,
        }
    }
}

/// One candidate coordinate and why.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColumnScore {
    /// Cartesian coordinate (row of the raw matrix).
    pub column: usize,
    /// `Σ_k u_kc²` over the soft modes.
    pub score: f64,
}

/// The soft modes' columns, ranked, cut at the requested coverage.
///
/// Empty when no mode is soft.
///
/// # Errors
/// Refuses a mis-shaped or asymmetric Hessian, invalid selection settings and
/// propagates mass lookup and eigensolver errors.
pub fn select_columns(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    masses_u: Option<&[f64]>,
    selection: Selection,
) -> Result<Vec<ColumnScore>> {
    let n = 3 * mol.atoms.len();
    if hessian.rows() != n || hessian.cols() != n || !hessian.is_symmetric(1e-9) {
        return Err(QError::InvalidInput {
            field: "hessian".into(),
            message: format!("a symmetric {n}x{n} Hessian is required"),
        });
    }
    if selection.capture <= 0.0
        || selection.capture > 1.0
        || selection.capture.is_nan()
        || !selection.soft_below.is_finite()
    {
        return Err(QError::InvalidInput {
            field: "hessian.richardson".into(),
            message: "capture must lie in (0, 1] and soft_below must be finite".into(),
        });
    }
    let masses = probe::masses_au(mol, masses_u)?;
    let rigid = RigidModes::mass_weighted(mol, &masses);
    let projected = probe::project(&probe::mass_weight(hessian, &masses), &rigid)?;
    let (values, vectors) = probe::eigh_scaled(ctx, &projected)?;
    let threshold = selection.soft_below / WAVENUMBERS_PER_HARTREE;
    let mut scores = vec![0.0_f64; n];
    for (k, value) in values.iter().enumerate() {
        let column = vectors.column(k);
        if rigid.rigid_fraction(column) > 0.5 {
            continue;
        }
        let wavenumber = value.signum() * value.abs().sqrt();
        if wavenumber > threshold {
            continue;
        }
        for (c, u) in column.iter().enumerate() {
            scores[c] += u * u;
        }
    }
    let total: f64 = scores.iter().sum();
    if total <= 0.0 {
        return Ok(Vec::new());
    }
    let mut ranked: Vec<ColumnScore> = scores
        .iter()
        .enumerate()
        .map(|(column, score)| ColumnScore {
            column,
            score: *score,
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.column.cmp(&b.column)));
    let mut kept = Vec::new();
    let mut covered = 0.0;
    for entry in ranked {
        if covered >= selection.capture * total || kept.len() >= selection.max_columns {
            break;
        }
        covered += entry.score;
        kept.push(entry);
    }
    Ok(kept)
}

/// A Hessian with Richardson-refined rows.
#[derive(Debug, Clone)]
pub struct Refined {
    /// Symmetrized refined Hessian and its standard diagnostics.
    pub hessian: Hessian,
    /// Unsymmetrized matrix after row replacement (before mirroring).
    pub raw: Matrix<f64>,
    /// Element and column asymmetry of [`Refined::raw`].
    pub asymmetry: AsymmetryReport,
    /// Refined coordinates, ascending.
    pub columns: Vec<usize>,
    /// `|H(h) − H(h/2)|` per refined row (row `r` of this matrix is the
    /// `r`-th refined column), Hartree/Bohr²; `(4/3)×` this estimates the
    /// truncation of the unrefined rows.
    pub pair_difference: Matrix<f64>,
    /// Extra gradients spent, `2 × columns` (±h/2 for each).
    pub extra_gradients: usize,
}

/// Refine the given rows of an unsymmetrized central-difference matrix taken
/// at `step`, using two more gradients per row at `step / 2`.
///
/// # Errors
/// Refuses a mis-shaped raw matrix or an out-of-range column, the stencil
/// failures of [`super::build`] at the half step, and propagates the oracle's
/// failures.
pub fn refine<F>(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    raw: &Matrix<f64>,
    columns: &[usize],
    energy_gradient: F,
) -> Result<Refined>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let n = 3 * mol.atoms.len();
    if raw.rows() != n || raw.cols() != n || !raw.all_finite() {
        return Err(QError::InvalidInput {
            field: "hessian.raw".into(),
            message: format!("a finite {n}x{n} raw matrix is required"),
        });
    }
    let mut columns = columns.to_vec();
    columns.sort_unstable();
    columns.dedup();
    if columns.iter().any(|c| *c >= n) {
        return Err(QError::InvalidInput {
            field: "hessian.richardson".into(),
            message: "a refined column is out of range".into(),
        });
    }
    let half = 0.5 * step;
    validate_stencil(mol, half)?;
    let stage = ctx.stage("hessian/richardson");
    let ctx = &*stage;
    let mut refined = raw.clone();
    let mut pair_difference = Matrix::zeros(columns.len(), n);
    for (r, &c) in columns.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut direction = vec![0.0; n];
        direction[c] = 1.0;
        let plus = probe::gradient(
            ctx,
            &probe::displace(mol, &direction, half)?,
            &energy_gradient,
        )?;
        let minus = probe::gradient(
            ctx,
            &probe::displace(mol, &direction, -half)?,
            &energy_gradient,
        )?;
        for i in 0..n {
            let fine = (plus[i] - minus[i]) / (2.0 * half);
            let coarse = raw.get(c, i);
            refined.set(
                c,
                i,
                probe::finite((4.0 * fine - coarse) / 3.0, "Richardson row")?,
            );
            pair_difference.set(r, i, (coarse - fine).abs());
        }
    }
    // Mirror refined rows into their columns before symmetrizing, so the
    // refined route is not averaged with the unrefined one.
    let is_refined = |k: usize| columns.binary_search(&k).is_ok();
    let mut mirrored = refined.clone();
    for &c in &columns {
        for i in 0..n {
            let value = if is_refined(i) && i != c {
                0.5 * (refined.get(c, i) + refined.get(i, c))
            } else {
                refined.get(c, i)
            };
            mirrored.set(c, i, value);
            mirrored.set(i, c, value);
        }
    }
    let hessian = finish(&mirrored, mol.atoms.len(), step)?;
    let asymmetry = asymmetry(&refined)?;
    Ok(Refined {
        hessian,
        raw: refined,
        asymmetry,
        extra_gradients: 2 * columns.len(),
        columns,
        pair_difference,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// Two stiff Morse bonds and a soft bend, with exact gradients: an
    /// anharmonic surface whose soft mode is resolved only by the bend.
    fn surface(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let p: Vec<[f64; 3]> = mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        // Reference values at `molecule()`, so that geometry is a minimum.
        let reference = molecule();
        let q0: Vec<[f64; 3]> = reference
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let length = |q: &[[f64; 3]], h: usize| {
            let v: Vec<f64> = (0..3).map(|k| q[h][k] - q[0][k]).collect();
            probe::norm(&v)
        };
        let mut g = vec![[0.0; 3]; 3];
        let mut e = 0.0;
        for h in [1, 2] {
            let v: Vec<f64> = (0..3).map(|k| p[h][k] - p[0][k]).collect();
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let x = (-1.2 * (r - length(&q0, h))).exp();
            e += 0.2 * (1.0 - x).powi(2);
            let de = 2.0 * 0.2 * 1.2 * x * (1.0 - x) / r;
            for k in 0..3 {
                g[h][k] += de * v[k];
                g[0][k] -= de * v[k];
            }
        }
        // Soft anharmonic bend on cos θ: k (c − c0)² + q (c − c0)⁴.
        let a: Vec<f64> = (0..3).map(|k| p[1][k] - p[0][k]).collect();
        let b: Vec<f64> = (0..3).map(|k| p[2][k] - p[0][k]).collect();
        let (ra, rb) = (probe::norm(&a), probe::norm(&b));
        let c = probe::dot(&a, &b) / (ra * rb);
        let a0: Vec<f64> = (0..3).map(|k| q0[1][k] - q0[0][k]).collect();
        let b0: Vec<f64> = (0..3).map(|k| q0[2][k] - q0[0][k]).collect();
        let c0 = probe::dot(&a0, &b0) / (probe::norm(&a0) * probe::norm(&b0));
        let (kb, q) = (0.004, 0.05);
        let d = c - c0;
        e += kb * d * d + q * d.powi(4);
        let de = 2.0 * kb * d + 4.0 * q * d.powi(3);
        for k in 0..3 {
            let dca = b[k] / (ra * rb) - c * a[k] / (ra * ra);
            let dcb = a[k] / (ra * rb) - c * b[k] / (rb * rb);
            g[1][k] += de * dca;
            g[2][k] += de * dcb;
            g[0][k] -= de * (dca + dcb);
        }
        (e, g)
    }

    fn molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.75, 0.15, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(-0.5, 1.7, 0.1)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    /// The selected columns cover the soft bend; refining only them reduces
    /// the soft eigenvalue error by orders of magnitude while spending fewer
    /// gradients than a full half-step Hessian.
    #[test]
    fn refining_the_soft_columns_removes_the_soft_mode_truncation() {
        let ctx = Ctx::new();
        let mol = molecule();
        let step = 2e-2; // coarse on purpose, so truncation dominates
        let coarse =
            super::super::diagnostics::build_diagnosed(&ctx, &mol, step, |_, m| Ok(surface(m)))
                .unwrap();
        let reference = super::super::build(&ctx, &mol, 1e-4, |_, m| Ok(surface(m))).unwrap();
        let picked = select_columns(
            &ctx,
            &mol,
            &coarse.hessian.matrix,
            None,
            Selection {
                soft_below: 700.0,
                ..Selection::default()
            },
        )
        .unwrap();
        assert!(
            !picked.is_empty() && picked.len() < 9,
            "picked {}",
            picked.len()
        );
        let columns: Vec<usize> = picked.iter().map(|c| c.column).collect();
        let refined = refine(&ctx, &mol, step, &coarse.raw, &columns, |_, m| {
            Ok(surface(m))
        })
        .unwrap();
        assert_eq!(refined.extra_gradients, 2 * columns.len());

        let lowest = |h: &Matrix<f64>| {
            let v = crate::vibrations::run(&ctx, &mol, h).unwrap();
            v.wavenumbers[0]
        };
        let exact = lowest(&reference.matrix);
        let before = (lowest(&coarse.hessian.matrix) - exact).abs();
        let after = (lowest(&refined.hessian.matrix) - exact).abs();
        assert!(exact < 700.0, "the bend must be soft, got {exact}");
        // Measured: 0.88 -> 0.0024 cm-1 from six of nine columns (12 extra
        // gradients against 18 for a whole half-step Hessian).
        assert!(
            after < 0.01 * before,
            "before {before:.3e} cm-1, after {after:.3e} cm-1"
        );
        assert!(refined.pair_difference.max_abs() > 0.0);
    }

    #[test]
    fn no_soft_mode_selects_nothing() {
        let ctx = Ctx::new();
        let mol = molecule();
        let h = super::super::build(&ctx, &mol, 5e-3, |_, m| Ok(surface(m))).unwrap();
        let picked = select_columns(
            &ctx,
            &mol,
            &h.matrix,
            None,
            Selection {
                soft_below: 1.0,
                ..Selection::default()
            },
        )
        .unwrap();
        assert!(picked.is_empty());
    }
}
