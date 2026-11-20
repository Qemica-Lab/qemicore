//! Fourth-rank electric multipoles in the Buckingham convention.
//!
//! For raw fourth moments M, define W_ij = Σ_a M_ijaa and U = Σ_a W_aa.
//! ```text
//! Φ_ijkl = [35 M_ijkl − 5(δ_ij W_kl + five other pairs)
//!          + (δ_ij δ_kl + δ_ik δ_jl + δ_il δ_jk) U]/8.
//! ```
//!
//! This is Chen, Liu and Yan (2020), Eq. (22c),
//! <https://arxiv.org/abs/2002.03170>, equivalently the fourth-order
//! Legendre term of the Coulomb expansion. A charge q on z at distance d
//! has Φ_zzzz = q d⁴, which fixes the overall normalization.
//!
//! Moments use the centre of nuclear charge. Both nuclear and basis centres
//! are translated before integration, avoiding cancellation in a fourth-order
//! binomial shift. The supplied spin-summed density is contracted as given;
//! its normalization is not replaced by the molecule's nominal electron count.

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_ANGSTROM3_PER_AU_HEXADECAPOLE;
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, IntegralEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::operator::OneBody;
use qemicore_tensor::workspace::Reservation;

/// A Cartesian rank-four tensor, each index ordered x, y, z.
pub type FourthRank = [[[[f64; 3]; 3]; 3]; 3];

/// Symmetric, pair-traceless electric hexadecapole and its stated origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hexadecapole {
    /// Buckingham Φ in e·a₀⁴, not the raw fourth charge moment.
    pub traceless_au: FourthRank,
    /// Centre of nuclear charge, in bohr in the input coordinate frame.
    pub origin: [f64; 3],
}

impl Hexadecapole {
    /// Every Cartesian component in Debye·ångström³.
    #[must_use]
    pub fn debye_angstrom_cubed(&self) -> FourthRank {
        self.traceless_au.map(|cube| {
            cube.map(|plane| plane.map(|row| row.map(|v| v * DEBYE_ANGSTROM3_PER_AU_HEXADECAPOLE)))
        })
    }
}

/// Evaluate the fourth-rank multipole of a finite symmetric spin-summed density.
///
/// Fifteen native fourth-moment matrices are evaluated and dropped in turn;
/// no ERI tensor is formed. Scratch is O(nbf² + basis storage). Translated
/// geometry/basis copies are admitted before allocation and large reservations
/// release on return. Integral matrix admission belongs to the supplied engine.
/// This is a density functional evaluation, not a density-representability,
/// basis-convergence or physical-accuracy certificate. All-electron nuclear
/// charges are used; it does not reconstruct an ECP's missing core density.
///
/// # Errors
/// Refuses invalid density shape/symmetry/finiteness, invalid molecular geometry
/// or nonfinite arithmetic; propagates engine, memory and cancellation errors.
pub fn hexadecapole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<Hexadecapole> {
    let n = crate::moment_validation::basis(ctx, mol, basis)?.dimension();
    if n == 0
        || density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-9)
    {
        return Err(QError::InvalidInput {
            field: "props.hexadecapole.density".into(),
            message: "expected a finite symmetric spin-summed density matching a nonempty basis"
                .into(),
        });
    }
    let mut bytes = std::mem::size_of_val(mol.atoms.as_slice()) as u64
        + std::mem::size_of_val(basis.shells.as_slice()) as u64
        + basis.name.len() as u64;
    for shell in &basis.shells {
        bytes = bytes
            .saturating_add(std::mem::size_of_val(shell.exponents.as_slice()) as u64)
            .saturating_add(std::mem::size_of_val(shell.coefficients.as_slice()) as u64);
    }
    ctx.memory().check(bytes)?;
    let _copies = Reservation::new(ctx, bytes)?;
    let charge: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let mut origin = [0.0; 3];
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        for (out, r) in origin.iter_mut().zip(coords(atom.position)) {
            *out += (f64::from(atom.z) / charge) * r;
        }
    }
    if origin.iter().any(|r| !r.is_finite()) {
        return Err(nonfinite());
    }
    let shifted = |p: Point| Point::bohr(p.x - origin[0], p.y - origin[1], p.z - origin[2]);
    let mut centred_mol = mol.clone();
    let mut centred_basis = basis.clone();
    for atom in &mut centred_mol.atoms {
        ctx.check_cancelled()?;
        atom.position = shifted(atom.position);
    }
    for shell in &mut centred_basis.shells {
        ctx.check_cancelled()?;
        shell.center = shifted(shell.center);
        if coords(shell.center).iter().any(|r| !r.is_finite()) {
            return Err(nonfinite());
        }
    }
    let representation = GaussianBasis::new(ctx, &centred_basis)?;
    let mut raw = [[[[0.0; 3]; 3]; 3]; 3];
    for (i, j, k, l) in Axis::QUADRUPLES {
        ctx.check_cancelled()?;
        let indices = [i.index(), j.index(), k.index(), l.index()];
        let mut value = 0.0;
        for atom in &centred_mol.atoms {
            let r = coords(atom.position);
            value += f64::from(atom.z) * indices.map(|a| r[a]).into_iter().product::<f64>();
        }
        let matrix = MolecularOperator::new(
            representation,
            &centred_mol,
            engine,
            OneElectronOperator::FourthMoment(i, j, k, l),
        )
        .matrix(ctx)?;
        if matrix.rows() != n || matrix.cols() != n || !matrix.all_finite() {
            return Err(nonfinite());
        }
        for mu in 0..n {
            ctx.check_cancelled()?;
            for nu in 0..n {
                value -= density.get(mu, nu) * matrix.get(mu, nu);
            }
        }
        raw[indices[0]][indices[1]][indices[2]][indices[3]] = value;
    }
    let traceless_au = traceless(&symmetric(&raw));
    if traceless_au
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(nonfinite());
    }
    ctx.check_cancelled()?;
    Ok(Hexadecapole {
        traceless_au,
        origin,
    })
}

fn coords(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn nonfinite() -> QError {
    QError::Numeric {
        operation: "props::hexadecapole".into(),
        message: "nonfinite fourth-moment arithmetic or invalid integral matrix".into(),
    }
}

/// Copy each sorted component to all permutations, bitwise identically.
pub(crate) fn symmetric(t: &FourthRank) -> FourthRank {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                std::array::from_fn(|l| {
                    let mut a = [i, j, k, l];
                    a.sort_unstable();
                    t[a[0]][a[1]][a[2]][a[3]]
                })
            })
        })
    })
}

pub(crate) fn traceless(m: &FourthRank) -> FourthRank {
    let w: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|a| m[i][j][a][a]).sum()));
    let u: f64 = (0..3).map(|a| w[a][a]).sum();
    let delta = |i, j| f64::from(u8::from(i == j));
    let mut out = [[[[0.0; 3]; 3]; 3]; 3];
    for (i, j, k, l) in Axis::QUADRUPLES {
        let [i, j, k, l] = [i.index(), j.index(), k.index(), l.index()];
        let pairs = delta(i, j) * w[k][l]
            + delta(i, k) * w[j][l]
            + delta(i, l) * w[j][k]
            + delta(j, k) * w[i][l]
            + delta(j, l) * w[i][k]
            + delta(k, l) * w[i][j];
        let double =
            delta(i, j) * delta(k, l) + delta(i, k) * delta(j, l) + delta(i, l) * delta(j, k);
        out[i][j][k][l] = (35.0 * m[i][j][k][l] - 5.0 * pairs + double * u) / 8.0;
    }
    symmetric(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_charge_fixes_normalization_and_every_pair_trace() {
        let d = 1.7_f64;
        let mut raw = [[[[0.0; 3]; 3]; 3]; 3];
        raw[2][2][2][2] = d.powi(4);
        let t = traceless(&raw);
        for (indices, factor) in [
            ([2, 2, 2, 2], 1.0),
            ([0, 0, 2, 2], -0.5),
            ([0, 0, 0, 0], 0.375),
            ([0, 0, 1, 1], 0.125),
        ] {
            let [i, j, k, l] = indices;
            assert!((t[i][j][k][l] - factor * d.powi(4)).abs() < 1e-13);
        }
        for cube in &t {
            for plane in cube {
                assert!((0..3).map(|a| plane[a][a]).sum::<f64>().abs() < 1e-13);
            }
        }
        // Contract with an arbitrary direction and compare to the independent
        // Legendre P4 expression, which also pins mixed components.
        let r = [0.3_f64, -0.7, 1.2];
        let raw = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| std::array::from_fn(|l| r[i] * r[j] * r[k] * r[l]))
            })
        });
        let t = traceless(&raw);
        let n = [0.6, 0.0, 0.8];
        let mut projection = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        projection += t[i][j][k][l] * n[i] * n[j] * n[k] * n[l];
                        assert_eq!(t[i][j][k][l].to_bits(), t[l][k][j][i].to_bits());
                    }
                }
            }
        }
        let dot: f64 = (0..3).map(|a| r[a] * n[a]).sum();
        let r2: f64 = r.iter().map(|v| v * v).sum();
        assert!(
            (projection - (35.0 * dot.powi(4) - 30.0 * r2 * dot * dot + 3.0 * r2 * r2) / 8.0).abs()
                < 1e-13
        );
    }

    #[test]
    fn isotropic_gaussian_has_the_point_charge_traceless_moment() {
        let ctx = Ctx::new();
        let mol = qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", qemicore_mol::io::Format::Xyz, 0, 1)
            .unwrap();
        let r = [0.3_f64, -0.7, 1.2];
        let raw = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| std::array::from_fn(|l| -0.6 * r[i] * r[j] * r[k] * r[l]))
            })
        });
        let expected = traceless(&raw);
        for exponent in [0.3, 1.7, 5.0] {
            let basis = BasisSet {
                name: "test Gaussian".into(),
                shells: vec![
                    qemicore_basis::Shell::new(
                        0,
                        vec![exponent],
                        &[1.0],
                        Point::bohr(r[0], r[1], r[2]),
                        0,
                    )
                    .unwrap(),
                ],
            };
            let density = Matrix::from_col_major(1, 1, vec![0.6]).unwrap();
            let got = hexadecapole(
                &ctx,
                &qemicore_ints::MdEngine::new(),
                &mol,
                &basis,
                &density,
            )
            .unwrap();
            for (a, b) in got
                .traceless_au
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .zip(expected.iter().flatten().flatten().flatten())
            {
                assert!((a - b).abs() < 1e-12);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn hexadecapole_refuses_invalid_density_geometry_memory_and_cancellation() {
        let ctx = Ctx::new();
        let mut mol =
            qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", qemicore_mol::io::Format::Xyz, 0, 1)
                .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let engine = qemicore_ints::MdEngine::new();
        for density in [
            Matrix::identity(2),
            Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
        ] {
            assert_eq!(
                hexadecapole(&ctx, &engine, &mol, &basis, &density)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut pair_basis = basis.clone();
        pair_basis.shells.push(basis.shells[0].clone());
        let asymmetric = Matrix::from_col_major(2, 2, vec![1.0, 0.2, 0.0, 1.0]).unwrap();
        assert_eq!(
            hexadecapole(&ctx, &engine, &mol, &pair_basis, &asymmetric)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let mut displaced_basis = basis.clone();
        displaced_basis.shells[0].center.x = 10.0;
        let overflow = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
        assert_eq!(
            hexadecapole(&ctx, &engine, &mol, &displaced_basis, &overflow)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
        let density = Matrix::identity(1);
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            hexadecapole(&tiny, &engine, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            hexadecapole(&cancelled, &engine, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        mol.atoms[0].position.x = f64::NAN;
        assert!(hexadecapole(&ctx, &engine, &mol, &basis, &density).is_err());
    }
}
