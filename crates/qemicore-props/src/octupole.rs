//! The electric octupole moment from a converged density.
//!
//! Third moments of the charge distribution, `T_klm = Σ_A Z_A R_Ak R_Al R_Am −
//! Σ_μν P_μν ⟨μ|r_k r_l r_m|ν⟩`, from the engine's third-moment integrals about
//! the coordinate origin, then the **traceless** (Buckingham) tensor
//!
//! ```text
//! Ω_klm = ½ [ 5 T_klm − ( δ_lm W_k + δ_km W_l + δ_kl W_m ) ],   W_a = Σ_d T_dda
//! ```
//!
//! which is the quantity experiment quotes and the leading term of the field of
//! a molecule with no charge, no dipole and no quadrupole — methane and
//! neopentane are the textbook cases, where every lower moment vanishes by
//! symmetry and the octupole is the whole electrostatics.
//!
//! # Why the origin is stated, again
//!
//! An octupole is origin-independent only when the charge, the dipole *and* the
//! quadrupole all vanish, which is a stronger condition than either lower
//! moment needs. So the number is meaningless without its origin, and like the
//! dipole and the quadrupole it is reported about the **centre of nuclear
//! charge**. The shift is closed-form in the lower moments,
//!
//! ```text
//! T'_klm = T_klm − O_k M_lm − O_l M_km − O_m M_kl
//!               + O_k O_l D_m + O_k O_m D_l + O_l O_m D_k
//!               − O_k O_l O_m Q
//! ```
//!
//! with `M` the second moments, `D` the first, and `Q` the total charge, all
//! about the origin — so the integrals are evaluated once, about zero, and
//! three moments come out of one pass rather than three.

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_ANGSTROM2_PER_AU_OCTUPOLE;
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, IntegralEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::operator::OneBody;

/// A traceless octupole moment, in atomic units, with its origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Octupole {
    /// `Ω_klm` in `e·a₀³`, indices `x y z`; symmetric under every permutation
    /// of the three, and traceless in every contracted pair.
    pub traceless_au: [[[f64; 3]; 3]; 3],
    /// The origin, in bohr: the centre of nuclear charge.
    pub origin: [f64; 3],
}

impl Octupole {
    /// `Ω` in Debye·ångström².
    #[must_use]
    pub fn debye_angstrom_squared(&self) -> [[[f64; 3]; 3]; 3] {
        self.traceless_au
            .map(|plane| plane.map(|row| row.map(|c| c * DEBYE_ANGSTROM2_PER_AU_OCTUPOLE)))
    }
}

/// Moments of the charge distribution about the coordinate origin.
///
/// The three orders travel together because the shift to another origin mixes
/// them: an octupole about the centre of nuclear charge needs the quadrupole
/// and the dipole about zero, and computing them separately would evaluate the
/// same one-electron integrals twice.
struct Moments {
    first: [f64; 3],
    second: [[f64; 3]; 3],
    third: [[[f64; 3]; 3]; 3],
    nuclear_charge: f64,
}

/// The octupole of `density` (the spin-summed, `nbf × nbf` density) in `basis`.
///
/// # Errors
/// Propagates the engine's integral failures, a shape mismatch between the
/// density and the basis as [`QError::Numeric`], and a molecule whose electron
/// count cannot be formed.
/// Also refuses malformed Gaussian data, nonfinite density/integrals or trace
/// arithmetic, and propagates memory admission and cancellation failures.
pub fn octupole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<Octupole> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    let n = representation.dimension();
    if density.rows() != n || density.cols() != n {
        return Err(QError::Numeric {
            operation: "props::octupole".into(),
            message: format!(
                "the density is {}×{} but the basis has {n} functions",
                density.rows(),
                density.cols()
            ),
        });
    }
    crate::moment_validation::finite(ctx, "props::octupole", density.as_slice().iter().copied())?;
    let moments = nuclear_moments(ctx, mol)?;
    let origin = moments
        .first
        .map(|c| c / moments.nuclear_charge.max(f64::MIN_POSITIVE));
    // The nuclear first moment divided by the nuclear charge is the centre of
    // nuclear charge only *before* the electronic part is subtracted, which is
    // why `moments` reports the nuclear sum separately and the origin is taken
    // here rather than there.
    let total_charge = moments.nuclear_charge - f64::from(mol.n_electrons()?);
    let mut first = moments.first;
    let mut second = moments.second;
    let mut third = moments.third;
    subtract_electrons(
        ctx,
        engine,
        mol,
        representation,
        density,
        &mut first,
        &mut second,
        &mut third,
    )?;

    let shifted = shift(&first, &second, &third, origin, total_charge);
    let traceless_au = traceless(&shifted);
    crate::moment_validation::finite(
        ctx,
        "props::octupole",
        traceless_au
            .iter()
            .flatten()
            .flatten()
            .copied()
            .chain(origin),
    )?;
    Ok(Octupole {
        traceless_au,
        origin,
    })
}

/// Nuclear contributions to the first three moments, about the origin.
fn nuclear_moments(ctx: &Ctx, mol: &Molecule) -> Result<Moments> {
    let mut out = Moments {
        first: [0.0; 3],
        second: [[0.0; 3]; 3],
        third: [[[0.0; 3]; 3]; 3],
        nuclear_charge: 0.0,
    };
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        let z = f64::from(atom.z);
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            out.first[k] += z * r[k];
            for l in 0..3 {
                out.second[k][l] += z * r[k] * r[l];
                for m in 0..3 {
                    out.third[k][l][m] += z * r[k] * r[l] * r[m];
                }
            }
        }
        out.nuclear_charge += z;
    }
    Ok(out)
}

/// Subtract the electronic moments, `−Σ P_μν ⟨μ|·|ν⟩`, filling every
/// permutation of the symmetric tensors from the distinct components.
fn subtract_electrons(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    representation: GaussianBasis<'_>,
    density: &Matrix<f64>,
    first: &mut [f64; 3],
    second: &mut [[f64; 3]; 3],
    third: &mut [[[f64; 3]; 3]; 3],
) -> Result<()> {
    let expectation = |operator: OneElectronOperator| -> Result<f64> {
        let m = MolecularOperator::new(representation, mol, engine, operator).matrix(ctx)?;
        crate::expectation::density_matrix(ctx, density, &m)
    };
    for axis in Axis::ALL {
        first[axis.index()] -= expectation(OneElectronOperator::Dipole(axis))?;
    }
    for (k, l) in Axis::PAIRS {
        let value = expectation(OneElectronOperator::SecondMoment(k, l))?;
        second[k.index()][l.index()] -= value;
        if k != l {
            second[l.index()][k.index()] -= value;
        }
    }
    for (k, l, m) in Axis::TRIPLES {
        let value = expectation(OneElectronOperator::ThirdMoment(k, l, m))?;
        // Every permutation of a symmetric tensor's index triple, deduplicated:
        // `xxy` fills three slots and `xyz` six, and writing one of them twice
        // would double that component and leave the tensor non-symmetric.
        let indices = [k.index(), l.index(), m.index()];
        let mut written: Vec<[usize; 3]> = Vec::with_capacity(6);
        for permutation in PERMUTATIONS {
            let slot = permutation.map(|i| indices[i]);
            if written.contains(&slot) {
                continue;
            }
            written.push(slot);
            third[slot[0]][slot[1]][slot[2]] -= value;
        }
    }
    Ok(())
}

/// The six permutations of three indices.
const PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Move the third moments to `origin`, in closed form from the lower ones.
fn shift(
    first: &[f64; 3],
    second: &[[f64; 3]; 3],
    third: &[[[f64; 3]; 3]; 3],
    origin: [f64; 3],
    total_charge: f64,
) -> [[[f64; 3]; 3]; 3] {
    let mut out = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                out[k][l][m] = third[k][l][m]
                    - origin[k] * second[l][m]
                    - origin[l] * second[k][m]
                    - origin[m] * second[k][l]
                    + origin[k] * origin[l] * first[m]
                    + origin[k] * origin[m] * first[l]
                    + origin[l] * origin[m] * first[k]
                    - total_charge * origin[k] * origin[l] * origin[m];
            }
        }
    }
    out
}

/// Buckingham's traceless octupole from the third moments about its origin.
pub(crate) fn traceless(moment: &[[[f64; 3]; 3]; 3]) -> [[[f64; 3]; 3]; 3] {
    // `W_a = Σ_d T_dda` is `Σ q |r|² r_a`, the contraction the traceless form
    // subtracts so that every contracted pair of indices vanishes.
    let mut w = [0.0; 3];
    for (a, slot) in w.iter_mut().enumerate() {
        *slot = moment
            .iter()
            .enumerate()
            .map(|(d, plane)| plane[d][a])
            .sum();
    }
    let mut out = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                let delta = f64::from(u8::from(l == m)) * w[k]
                    + f64::from(u8::from(k == m)) * w[l]
                    + f64::from(u8::from(k == l)) * w[m];
                out[k][l][m] = 0.5 * (5.0 * moment[k][l][m] - delta);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The traceless form, against arithmetic done by hand.**
    ///
    /// A single unit charge at `(0, 0, d)` has one nonzero third moment,
    /// `T_zzz = d³`, so `W_z = Σ_d T_ddz = d³` and Buckingham's definition gives
    /// `Ω_zzz = ½(5d³ − 3d³) = d³` and `Ω_xxz = ½(0 − W_z) = −d³/2`, with every
    /// other component zero.
    ///
    /// This is the only check that pins the **coefficients**. The molecular
    /// tests are all symmetry statements: a centrosymmetric molecule's octupole
    /// vanishes whatever the factors are, and methane's `W` is zero by `T_d`, so
    /// the subtracted term never runs there. Tracelessness does pin the `5`
    /// against the `1 + 1 + 3` it cancels — `Σ_d Ω_ddm = ½(c − 5) W_m`, which is
    /// zero for `c = 5` alone whenever `W_m` is nonzero — but the overall `½` is
    /// a convention no invariance can see, and this fixes it.
    #[test]
    fn the_traceless_form_matches_a_point_charge_by_hand() {
        let d = 1.7_f64;
        let mut moment = [[[0.0; 3]; 3]; 3];
        moment[2][2][2] = d.powi(3);
        let omega = traceless(&moment);

        assert!((omega[2][2][2] - d.powi(3)).abs() < 1e-14, "{omega:?}");
        for k in 0..2 {
            assert!(
                (omega[k][k][2] + 0.5 * d.powi(3)).abs() < 1e-14,
                "Ω_{k}{k}z: {omega:?}"
            );
        }
        assert!(omega[0][1][2].abs() < 1e-14, "Ω_xyz: {omega:?}");
        assert!(omega[0][0][0].abs() < 1e-14, "Ω_xxx: {omega:?}");
        for m in 0..3 {
            let contracted: f64 = omega.iter().enumerate().map(|(i, p)| p[i][m]).sum();
            assert!(
                contracted.abs() < 1e-14,
                "contraction over {m}: {contracted}"
            );
        }
    }

    /// The shift is the binomial expansion, and a charge at the origin of the
    /// shift has no moments about it at all.
    ///
    /// A unit charge at `R` has `T = R⊗R⊗R`, `M = R⊗R`, `D = R` and `Q = 1`;
    /// shifting to `R` must give exactly zero. Every one of the eight terms
    /// contributes, so a dropped or mis-signed one leaves a residue.
    #[test]
    fn shifting_to_the_charge_itself_leaves_nothing() {
        let r = [0.3_f64, -1.1, 2.4];
        let mut second = [[0.0; 3]; 3];
        let mut third = [[[0.0; 3]; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                second[k][l] = r[k] * r[l];
                for m in 0..3 {
                    third[k][l][m] = r[k] * r[l] * r[m];
                }
            }
        }
        let shifted = shift(&r, &second, &third, r, 1.0);
        for plane in shifted {
            for row in plane {
                for value in row {
                    assert!(value.abs() < 1e-12, "{shifted:?}");
                }
            }
        }
    }
}
