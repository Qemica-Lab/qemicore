//! The asymmetry of a finite-difference Hessian, element by element and
//! column by column, as an additive diagnostic.
//!
//! [`super::Hessian::asymmetry`] keeps one number, the largest `|H_ij − H_ji|`.
//! That is the right headline but the wrong input for anything that has to act
//! on it: deciding which columns to refine, or turning the asymmetry into an
//! error model for the frequencies ([`crate::vibrations::uncertainty`]), needs
//! to know *where* the two routes to `∂²E/∂x_i∂x_j` disagree. A large
//! asymmetry confined to the hydrogen columns of a methyl rotor says the
//! torsion is unresolved; the same number spread evenly says the gradient is
//! noisy everywhere.
//!
//! Nothing here changes a number [`super::build`] returns. [`build_diagnosed`]
//! runs exactly the same stencil (the shared `differenced` routine) and keeps
//! the unsymmetrized matrix that `build` discards, which is all the extra
//! information there is: no additional gradients are evaluated.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::{Hessian, differenced, finish, validate_stencil};

/// Where the two routes to each mixed partial disagree.
#[derive(Debug, Clone)]
pub struct AsymmetryReport {
    /// `|H_ij − H_ji|` for every pair, Hartree/Bohr², symmetric, zero diagonal.
    pub elements: Matrix<f64>,
    /// Largest `|H_ij − H_ji|` over `j`, for each coordinate `i` (Hartree/Bohr²).
    ///
    /// Row `i` of the raw matrix comes from displacing coordinate `i`, so a
    /// large entry here names a displacement whose gradients disagree with
    /// the others — the column to refine or recompute.
    pub columns: Vec<f64>,
    /// Largest element of [`AsymmetryReport::elements`]; equal to
    /// [`Hessian::asymmetry`] for a matrix from [`build_diagnosed`].
    pub max: f64,
    /// `(i, j)` of the largest element, `i < j`.
    pub worst: (usize, usize),
    /// `‖H − Hᵀ‖_F / ‖H‖_F` of the raw matrix; zero for a zero matrix.
    pub relative: f64,
}

/// Measure the asymmetry of an unsymmetrized square matrix.
///
/// # Errors
/// Refuses a non-square or nonfinite matrix.
pub fn asymmetry(raw: &Matrix<f64>) -> Result<AsymmetryReport> {
    let n = raw.rows();
    if raw.cols() != n || !raw.all_finite() {
        return Err(qemicore_common::QError::InvalidInput {
            field: "hessian.raw".into(),
            message: "a finite square matrix is required".into(),
        });
    }
    let mut elements = Matrix::zeros(n, n);
    let mut columns = vec![0.0_f64; n];
    let (mut max, mut worst) = (0.0_f64, (0, 0));
    let (mut skew, mut total) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        for j in 0..n {
            total += raw.get(i, j).powi(2);
            if j <= i {
                continue;
            }
            let d = (raw.get(i, j) - raw.get(j, i)).abs();
            elements.set(i, j, d);
            elements.set(j, i, d);
            columns[i] = columns[i].max(d);
            columns[j] = columns[j].max(d);
            skew += 2.0 * d * d;
            if d > max {
                max = d;
                worst = (i, j);
            }
        }
    }
    let relative = if total > 0.0 {
        (skew / total).sqrt()
    } else {
        0.0
    };
    Ok(AsymmetryReport {
        elements,
        columns,
        max,
        worst,
        relative,
    })
}

/// A Hessian together with what [`super::build`] discards.
#[derive(Debug, Clone)]
pub struct Diagnosed {
    /// Bit-identical to what [`super::build`] returns for the same inputs.
    pub hessian: Hessian,
    /// The unsymmetrized central-difference matrix: row `k` is `∂g/∂x_k`.
    pub raw: Matrix<f64>,
    /// Element and column asymmetry of [`Diagnosed::raw`].
    pub asymmetry: AsymmetryReport,
    /// Gradient evaluations spent, `6N`.
    pub gradients: usize,
}

/// [`super::build`], keeping the raw matrix and its asymmetry report.
///
/// # Errors
/// Exactly those of [`super::build`].
pub fn build_diagnosed<F>(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    energy_gradient: F,
) -> Result<Diagnosed>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    validate_stencil(mol, step)?;
    let stage = ctx.stage("hessian");
    let ctx = &*stage;
    let raw = differenced(ctx, mol, step, &energy_gradient)?;
    ctx.check_cancelled()?;
    let hessian = finish(&raw, mol.atoms.len(), step)?;
    let asymmetry = asymmetry(&raw)?;
    ctx.check_cancelled()?;
    Ok(Diagnosed {
        hessian,
        raw,
        asymmetry,
        gradients: 6 * mol.atoms.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// A two-body Morse-like surface with an exact gradient, curved in
    /// Cartesian coordinates so the asymmetry is nonzero.
    fn morse(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let (d, a, re) = (0.2, 1.1, 1.8);
        let n = mol.atoms.len();
        let mut e = 0.0;
        let mut g = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
                let v = [q.x - p.x, q.y - p.y, q.z - p.z];
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let x = (-a * (r - re)).exp();
                e += d * (1.0 - x).powi(2);
                let de = 2.0 * d * a * x * (1.0 - x) / r;
                for k in 0..3 {
                    g[j][k] += de * v[k];
                    g[i][k] -= de * v[k];
                }
            }
        }
        (e, g)
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.1, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.5, 1.2, 0.1)).unwrap(),
                Atom::new("H", Point::bohr(-1.4, 1.1, -0.2)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    /// The diagnosed builder returns `build`'s numbers bit for bit, and its
    /// largest element is `build`'s asymmetry.
    #[test]
    fn diagnosed_build_is_bit_identical_to_build() {
        let ctx = Ctx::new();
        let mol = water();
        let plain = super::super::build(&ctx, &mol, 5e-3, |_, m| Ok(morse(m))).unwrap();
        let diagnosed = build_diagnosed(&ctx, &mol, 5e-3, |_, m| Ok(morse(m))).unwrap();
        assert_eq!(plain.matrix.as_slice(), diagnosed.hessian.matrix.as_slice());
        assert_eq!(plain.asymmetry.to_bits(), diagnosed.asymmetry.max.to_bits());
        assert_eq!(diagnosed.gradients, 18);
        let (i, j) = diagnosed.asymmetry.worst;
        assert!(i < j);
        assert!((diagnosed.asymmetry.elements.get(i, j) - diagnosed.asymmetry.max).abs() < 1e-30);
        let column_max = diagnosed
            .asymmetry
            .columns
            .iter()
            .fold(0.0_f64, |m, v| m.max(*v));
        assert_eq!(column_max.to_bits(), diagnosed.asymmetry.max.to_bits());
        assert!(diagnosed.asymmetry.relative > 0.0 && diagnosed.asymmetry.relative < 1e-3);
    }

    #[test]
    fn a_symmetric_matrix_has_zero_asymmetry_and_a_bad_one_is_refused() {
        let report = asymmetry(&Matrix::identity(4)).unwrap();
        assert!(report.max == 0.0 && report.relative == 0.0);
        assert!(asymmetry(&Matrix::zeros(2, 3)).is_err());
    }
}
