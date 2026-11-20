//! A model Hessian: what the optimizer knows about molecules before it starts.
//!
//! # Why a guess matters at all
//!
//! A quasi-Newton optimizer takes `H⁻¹g` and refines `H` from the steps it
//! takes. Started from the identity, it spends its first cycles discovering
//! that bonds are roughly a hundred times stiffer than torsions — information
//! every chemist has and every optimizer can be handed for free. Those cycles
//! are not cheap: one cycle is one SCF, or `6N + 1` of them when the gradient
//! underneath is a finite difference.
//!
//! # The model
//!
//! Pairwise stretches with an exponential distance damping, the shape
//! introduced by Lindh, Bernhardsson, Karlström and Malmqvist. For each pair
//! of atoms,
//!
//! ```text
//! k_ij = k_r · exp[ α_ij (r_ref,ij² − r_ij²) ]
//! ```
//!
//! and the Cartesian second-derivative block of `½ k_ij (r_ij − r_ref)²`,
//! evaluated at the reference length where the linear term drops out, is
//! `k_ij · u uᵀ` on the diagonal blocks and its negative off-diagonal, with `u`
//! the unit vector along the bond.
//!
//! The damping is what makes this a *model* rather than a bond list: a pair at
//! bonding distance gets a large force constant and a distant pair gets an
//! exponentially small one, so no connectivity perception is needed and no
//! threshold decides what counts as a bond. Nothing here can misperceive a
//! structure, because nothing here perceives one.
//!
//! # What is omitted, and what that costs
//!
//! **Bends and torsions are not modelled.** Lindh's full model adds angle and
//! dihedral terms with force constants damped by the product of the
//! participating pair factors. They are omitted here because their Cartesian
//! second-derivative blocks need the B-matrix rows of an angle and a dihedral —
//! the same machinery internal coordinates need, which this crate exists to do
//! without for now.
//!
//! The cost is that angular modes come out of this model with **zero**
//! curvature. That is handled in [`crate::rfo`] by a curvature floor applied
//! inside the projected subspace, not here: a floor added to the model would
//! destroy the invariance property below, which is the thing this module is
//! tested on.
//!
//! # Where the parameters come from
//!
//! The functional form above is Lindh *et al.*'s (R. Lindh, A. Bernhardsson,
//! G. Karlström and P.-Å. Malmqvist, Chem. Phys. Lett. 241 (1995) 423). The
//! paper itself has not been read for this crate, so the numbers in [`ALPHA`]
//! and [`R_REF`] were first entered as this crate's own parameters rather than
//! as a citation. On 2026-10-20 they were compared, digit for digit, with the
//! parameter table OpenMolcas — the program Lindh's model ships in — keeps
//! under the comment "Original parameters" (`src/slapaf_util/ddvdt.F90`,
//! LGPL-2.1, read only, nothing copied): the three-by-three `aAV` and `rAV`
//! there are exactly the two tables below. That is a second source agreeing,
//! not the paper; the attribution is stated at that strength.
//!
//! # Rows past argon
//!
//! The 1995 table has three rows — H–He, Li–Ne, Na–Ar — and no fourth. Molpro's
//! manual says its Lindh model Hessian "is parameterized for the elements up to
//! the third row", and OpenMolcas's own row function returns 4 for K–Kr but
//! keeps three-by-three tables, switching a pair with a fourth-row atom to a
//! different, covalent-radius force constant. There is therefore **no published
//! row-4 Lindh parameter to transcribe**. This crate's choice for K–Kr is to
//! use the Na–Ar row's entries, stated as an extrapolation of this crate's
//! rather than attributed to anyone: the damping keeps its shape, and a
//! fourth-row bond (about 2.0–2.7 Å, 3.8–5.1 bohr, against the 3.40 bohr
//! reference) comes out softer than its true curvature, which costs cycles
//! and never the minimum.
//!
//! Rows 5 and 6 (Rb–Xe, Cs–Rn, lanthanides included), added 2026-10-25, take
//! the same Na–Ar entries by the same extrapolation, for the same reason: no
//! published Lindh table has those rows either — the two sources above stop
//! at three rows — and none was found that does. A bond between two heavy
//! atoms is longer than a third-row one, so it sits further past the 3.40 bohr
//! reference and its model force constant is a smaller fraction of its
//! curvature; a bond from a heavy atom to hydrogen can be shorter and come out
//! stiffer. Either way an optimisation of a heavy-element molecule may take
//! more cycles than a light one. That is the whole cost; the minimum is the
//! energy's.
//!
//! What makes an extrapolation acceptable *here* is the role the numbers play:
//! **a model Hessian affects the path, never the destination.** A quasi-Newton
//! optimizer converges to a stationary point of the energy it is given, and
//! the convergence test is on the gradient. Bad parameters cost cycles; they
//! cannot move the minimum. So the justification for these values is the
//! measured step count in [`crate::rfo`]'s tests, which is evidence of exactly
//! the kind the claim needs.

use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Stretch force constant at the reference length, in Hartree per Bohr².
///
/// Roughly the curvature of a single bond: a C–C stretch is near 0.35 and an
/// O–H stretch near 0.5 in these units.
pub const STRETCH: f64 = 0.45;

/// Damping exponent by periodic-table row pair, in inverse Bohr².
///
/// Indexed `[row_i][row_j]` with rows numbered from zero: 0 for H–He, 1 for
/// Li–Ne, 2 for Na–Ar and, by this crate's extrapolation, K–Rn (see the module
/// docs). Symmetric.
pub const ALPHA: [[f64; 3]; 3] = [
    [1.000, 0.3949, 0.3949],
    [0.3949, 0.2800, 0.2800],
    [0.3949, 0.2800, 0.2800],
];

/// Reference bond length by periodic-table row pair, in Bohr.
///
/// Indexed like [`ALPHA`]. A pair at exactly this separation gets the full
/// [`STRETCH`] force constant.
pub const R_REF: [[f64; 3]; 3] = [[1.35, 2.10, 2.53], [2.10, 2.87, 3.40], [2.53, 3.40, 3.40]];

/// Separation below which a pair is skipped rather than divided by, in Bohr.
///
/// Two atoms at the same point have no bond direction. The molecule readers
/// report a close contact as an advisory rather than refusing it — a units
/// mistake is the usual cause and the caller is told — so a degenerate pair can
/// reach here, and it must not become a NaN that propagates into every step.
const MIN_SEPARATION: f64 = 1e-8;

/// Row index into [`ALPHA`] and [`R_REF`], zero-based.
///
/// Lindh's table has three rows; K–Rn use the third (Na–Ar) by the
/// extrapolation the module docs state. Anything heavier also lands there:
/// [`qemicore_mol::element`] stops at radon, so no heavier atom reaches a
/// molecule, and keeping this function total means an optimizer never refuses
/// a job over a model Hessian that is merely a little too soft.
fn row(z: u32) -> usize {
    match z {
        0..=2 => 0,
        3..=10 => 1,
        _ => 2,
    }
}

/// The model Hessian, `3N × 3N`, in Hartree per Bohr².
///
/// Positive semi-definite by construction — a sum of terms
/// `k (e_i − e_j) ⊗ (e_i − e_j) ⊗ u uᵀ`, each of which is — and exactly
/// singular along the six rigid-body modes. Both properties are tested.
#[must_use]
pub fn hessian(mol: &Molecule) -> Matrix<f64> {
    let n = mol.atoms.len();
    let mut h = Matrix::zeros(3 * n, 3 * n);

    for i in 0..n {
        for j in (i + 1)..n {
            let a = mol.atoms[i].position;
            let b = mol.atoms[j].position;
            let d = [b.x - a.x, b.y - a.y, b.z - a.z];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r < MIN_SEPARATION {
                continue;
            }
            let u = [d[0] / r, d[1] / r, d[2] / r];

            let (ri, rj) = (row(mol.atoms[i].z), row(mol.atoms[j].z));
            let reference = R_REF[ri][rj];
            let k = STRETCH * (ALPHA[ri][rj] * (reference * reference - r * r)).exp();

            for (x, ux) in u.iter().enumerate() {
                for (y, uy) in u.iter().enumerate() {
                    let block = k * ux * uy;
                    let (ix, iy) = (3 * i + x, 3 * i + y);
                    let (jx, jy) = (3 * j + x, 3 * j + y);
                    h.set(ix, iy, h.get(ix, iy) + block);
                    h.set(jx, jy, h.get(jx, jy) + block);
                    h.set(ix, jy, h.get(ix, jy) - block);
                    h.set(jx, iy, h.get(jx, iy) - block);
                }
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_mol::{Atom, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    /// A Hessian is a matrix of second derivatives and mixed partials commute.
    #[test]
    fn the_model_hessian_is_symmetric() {
        let h = hessian(&water());
        assert!(h.is_symmetric(1e-14), "the model Hessian must be symmetric");
    }

    /// Sliding or turning the whole molecule changes no bond length, so the
    /// model's energy is unchanged and its Hessian annihilates all six
    /// rigid-body modes.
    ///
    /// This is the property that would break first under a sign slip in the
    /// off-diagonal blocks, and it needs no reference value to check. It is
    /// also why the curvature floor lives in `rfo` rather than here: adding a
    /// constant to this diagonal would give the rigid-body modes curvature and
    /// silently destroy the test.
    #[test]
    fn the_model_hessian_annihilates_translations_and_rotations() {
        let mol = water();
        let h = hessian(&mol);
        let n = mol.atoms.len();

        let mut modes: Vec<Vec<f64>> = Vec::new();
        for axis in 0..3 {
            let mut t = vec![0.0; 3 * n];
            for i in 0..n {
                t[3 * i + axis] = 1.0;
            }
            modes.push(t);
        }
        // Rotation generators about the origin; the model does not care which
        // origin, because a rotation about another point differs by a
        // translation and those are in the list already.
        for axis in 0..3 {
            let mut r = vec![0.0; 3 * n];
            for (i, atom) in mol.atoms.iter().enumerate() {
                let d = [atom.position.x, atom.position.y, atom.position.z];
                let omega = [
                    f64::from(u8::from(axis == 0)),
                    f64::from(u8::from(axis == 1)),
                    f64::from(u8::from(axis == 2)),
                ];
                r[3 * i] = omega[1] * d[2] - omega[2] * d[1];
                r[3 * i + 1] = omega[2] * d[0] - omega[0] * d[2];
                r[3 * i + 2] = omega[0] * d[1] - omega[1] * d[0];
            }
            modes.push(r);
        }

        for (index, mode) in modes.iter().enumerate() {
            let mut worst = 0.0_f64;
            for row_index in 0..3 * n {
                let mut acc = 0.0;
                for (col, value) in mode.iter().enumerate() {
                    acc += h.get(row_index, col) * value;
                }
                worst = worst.max(acc.abs());
            }
            assert!(
                worst < 1e-12,
                "rigid-body mode {index} is not annihilated: {worst:.3e}"
            );
        }
    }

    /// Every eigenvalue is non-negative: the model is a sum of positive
    /// semi-definite pair terms, so a step it produces is downhill.
    #[test]
    fn the_model_hessian_is_positive_semi_definite() {
        let ctx = Ctx::new();
        let (values, _) = qemicore_tensor::linalg::eigh(&ctx, &hessian(&water())).expect("eigh");
        assert!(
            values[0] > -1e-12,
            "lowest model eigenvalue {:.3e} is negative",
            values[0]
        );
    }

    /// The damping is the whole point: a pair at bonding distance is stiff and
    /// a distant pair is not, with no threshold anywhere deciding which is
    /// which.
    #[test]
    fn a_stretched_pair_is_softer_than_a_bonded_one() {
        let bonded = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("H2");
        let stretched = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 6.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("stretched H2");

        let near = hessian(&bonded).get(2, 2);
        let far = hessian(&stretched).get(2, 2);
        assert!(
            near > 20.0 * far,
            "damping must separate a bond ({near:.3e}) from a distant pair ({far:.3e})"
        );
    }

    /// K–Rn take the Na–Ar row's parameters, so a pair of fourth-row atoms at
    /// the Na–Ar reference length gets exactly the full stretch constant, a
    /// pair of xenon or radon atoms the same constant as argon, and a
    /// fourth-row molecule's model keeps the properties every model has.
    #[test]
    fn rows_past_argon_use_the_third_row_parameters() {
        for z in [11, 18, 19, 26, 30, 31, 36, 37, 54, 55, 57, 71, 79, 86] {
            assert_eq!(row(z), 2, "Z = {z}");
        }
        let pair = |a: &str, b: &str| {
            Molecule::new(
                vec![
                    Atom::new(a, Point::bohr(0.0, 0.0, 0.0)).expect("first"),
                    Atom::new(b, Point::bohr(0.0, 0.0, R_REF[2][2])).expect("second"),
                ],
                0,
                1,
            )
            .expect("pair")
        };
        let at_reference = hessian(&pair("Br", "Br")).get(2, 2);
        assert!((at_reference - STRETCH).abs() < 1e-14, "{at_reference}");
        assert_eq!(
            hessian(&pair("Kr", "Kr")).get(2, 2).to_bits(),
            hessian(&pair("Ar", "Ar")).get(2, 2).to_bits(),
            "krypton and argon share a row"
        );
        for heavy in ["Xe", "Rn"] {
            assert_eq!(
                hessian(&pair(heavy, heavy)).get(2, 2).to_bits(),
                hessian(&pair("Ar", "Ar")).get(2, 2).to_bits(),
                "{heavy} takes the Na-Ar row by extrapolation"
            );
        }

        // Hydrogen bromide at its bond length (about 2.67 bohr): symmetric,
        // finite and positive semi-definite like every other model.
        let hbr = Molecule::new(
            vec![
                Atom::new("Br", Point::bohr(0.0, 0.0, 0.0)).expect("Br"),
                Atom::new("H", Point::bohr(0.0, 0.0, 2.67)).expect("H"),
            ],
            0,
            1,
        )
        .expect("HBr");
        let h = hessian(&hbr);
        assert!(h.all_finite() && h.is_symmetric(1e-14));
        let (values, _) = qemicore_tensor::linalg::eigh(&Ctx::new(), &h).expect("eigh");
        assert!(values[0] > -1e-12, "{:.3e}", values[0]);
        assert!(
            h.get(2, 2) > 0.1,
            "a bonded H-Br pair is stiff: {}",
            h.get(2, 2)
        );
    }

    /// Two atoms at one point have no bond direction. The readers report a
    /// close contact as an advisory rather than refusing it, so this input can
    /// arrive, and it must not poison the Hessian with a NaN.
    #[test]
    fn coincident_atoms_are_skipped_rather_than_divided_by() {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("coincident");
        assert!(
            hessian(&mol).all_finite(),
            "a coincident pair must be skipped, not divided by"
        );
    }
}
