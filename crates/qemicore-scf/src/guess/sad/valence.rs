//! Superposed **valence** atomic densities for ECP models.
//!
//! The all-electron guess ([`super::build`]) converges each element in its
//! own basis under the bare nucleus, which a valence basis paired with an
//! effective core potential cannot do: its orbitals were never meant to hold
//! the core, and the operator they belong to is the ECP's. This guess
//! converges each element as an isolated atom of the *model*: kinetic energy,
//! the complete valence attraction of [`general::terms`] for that atom alone
//! (`−Z_eff/r` plus its ECP), the atom's own Coulomb and exchange, and the
//! fractional, spherically averaged occupations of its **valence**
//! configuration: the ground configuration with the subshells the ECP
//! replaces removed. The atomic densities go down the block diagonal of the
//! molecular density exactly as in the all-electron guess.
//!
//! # Configurations
//!
//! Ground configurations of the neutral atoms are those of the NIST Atomic
//! Spectra Database's ground levels (A. Kramida, Yu. Ralchenko, J. Reader and
//! NIST ASD Team, NIST Atomic Spectra Database, version 5.12 (2024),
//! doi:10.18434/T4W30F; Rb–Rn read 2026-10-25, H–Kr as [`super`] reads
//! them), and agree with PySCF's `pyscf.data.elements.CONFIGURATION` for every
//! element used here. Past krypton they are `[Kr] 4dᵃ 5sᵇ 5pᶜ` for Rb–Xe
//! (Nb `4d⁴ 5s¹`, Mo `4d⁵ 5s¹`, Ru `4d⁷ 5s¹`, Rh `4d⁸ 5s¹`, Pd `4d¹⁰`,
//! Ag `4d¹⁰ 5s¹`), `[Xe] 6s¹`, `[Xe] 6s²`, `[Xe] 5d¹ 6s²` for Cs, Ba, La,
//! and `[Xe] 4f¹⁴ 5dᵃ 6sᵇ 6pᶜ` for Hf–Rn (Pt `5d⁹ 6s¹`, Au `5d¹⁰ 6s¹`).
//!
//! The ECP's electrons are removed from the bottom, subshell by subshell in
//! `(n, l)` order — `1s 2s 2p 3s 3p 3d 4s 4p 4d 4f …` — and must use up
//! whole subshells: 10 (`[Ne]`, LANL2DZ), 28 (`n ≤ 3`), 46 (`… 4d`) and 60
//! (`… 4f`), the def2 cores, all do. Any other count is refused by name.
//!
//! # What is not here
//!
//! The lanthanides Ce–Lu (no paired data; their 4f would need an f channel
//! here), open-shell spin polarization in the guess (the atoms are spherical
//! and spin-summed, as in the all-electron guess) and any claim about the
//! converged state, which the molecular SCF alone decides.

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::relativistic::semilocal::{Site, general};
use qemicore_ints::two_electron::build_g;
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::{
    ATOMIC_CONVERGENCE, ATOMIC_LINEAR_DEPENDENCY, ATOMIC_MAX_ITERATIONS, Configuration,
    channel_occupations, diagonalize, fractional_density, ground_configuration,
};

/// `(n, l, electrons)` subshells.
type Subshells = Vec<(u32, usize, u32)>;

/// `[Kr]`, in `(n, l)` order.
const KRYPTON: [(u32, usize, u32); 8] = [
    (1, 0, 2),
    (2, 0, 2),
    (2, 1, 6),
    (3, 0, 2),
    (3, 1, 6),
    (3, 2, 10),
    (4, 0, 2),
    (4, 1, 6),
];

/// Rb–Xe beyond `[Kr]`: `(4d, 5s, 5p)` electrons (NIST ASD ground levels).
const FIFTH_ROW: [(u32, u32, u32); 18] = [
    (0, 1, 0),  // Rb  5s
    (0, 2, 0),  // Sr  5s2
    (1, 2, 0),  // Y   4d 5s2
    (2, 2, 0),  // Zr  4d2 5s2
    (4, 1, 0),  // Nb  4d4 5s
    (5, 1, 0),  // Mo  4d5 5s
    (5, 2, 0),  // Tc  4d5 5s2
    (7, 1, 0),  // Ru  4d7 5s
    (8, 1, 0),  // Rh  4d8 5s
    (10, 0, 0), // Pd  4d10
    (10, 1, 0), // Ag  4d10 5s
    (10, 2, 0), // Cd  4d10 5s2
    (10, 2, 1), // In  5s2 5p
    (10, 2, 2), // Sn  5s2 5p2
    (10, 2, 3), // Sb  5p3
    (10, 2, 4), // Te  5p4
    (10, 2, 5), // I   5s2 5p5
    (10, 2, 6), // Xe  5p6
];

/// Cs, Ba, La beyond `[Xe]`: `(5d, 6s)` electrons.
const SIXTH_ROW_S: [(u32, u32); 3] = [(0, 1), (0, 2), (1, 2)];

/// Hf–Rn beyond `[Xe] 4f¹⁴`: `(5d, 6s, 6p)` electrons.
const SIXTH_ROW: [(u32, u32, u32); 15] = [
    (2, 2, 0),  // Hf  5d2 6s2
    (3, 2, 0),  // Ta  5d3 6s2
    (4, 2, 0),  // W   5d4 6s2
    (5, 2, 0),  // Re  5d5 6s2
    (6, 2, 0),  // Os  5d6 6s2
    (7, 2, 0),  // Ir  5d7 6s2
    (9, 1, 0),  // Pt  5d9 6s
    (10, 1, 0), // Au  5d10 6s
    (10, 2, 0), // Hg  5d10 6s2
    (10, 2, 1), // Tl  6s2 6p
    (10, 2, 2), // Pb  6s2 6p2
    (10, 2, 3), // Bi  6p3
    (10, 2, 4), // Po  6p4
    (10, 2, 5), // At  6p5
    (10, 2, 6), // Rn  6p6
];

fn unsupported(z: u32, why: &str) -> QError {
    QError::Unsupported {
        what: format!("a valence atomic guess for Z = {z}"),
        hint: Some(why.into()),
    }
}

/// The ground configuration of neutral `z` as `(n, l, electrons)` subshells
/// in `(n, l)` order, for H–La and Hf–Rn.
fn ground_subshells(z: u32) -> Result<Subshells> {
    let push = |out: &mut Subshells, n: u32, l: usize, e: u32| {
        if e > 0 {
            out.push((n, l, e));
        }
    };
    let mut out: Subshells = Vec::new();
    match z {
        1..=18 => {
            let mut left = z;
            for (n, l, capacity) in [(1, 0, 2), (2, 0, 2), (2, 1, 6), (3, 0, 2), (3, 1, 6)] {
                let e = left.min(capacity);
                push(&mut out, n, l, e);
                left -= e;
            }
        }
        19..=36 => {
            out.extend_from_slice(&KRYPTON[..5]);
            let [s, p, d] = ground_configuration(z)?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (s4, p4, d3) = (
                s.get(3).copied().unwrap_or(0.0) as u32,
                p.get(2).copied().unwrap_or(0.0) as u32,
                d.first().copied().unwrap_or(0.0) as u32,
            );
            push(&mut out, 3, 2, d3);
            push(&mut out, 4, 0, s4);
            push(&mut out, 4, 1, p4);
        }
        37..=54 => {
            out.extend_from_slice(&KRYPTON);
            let (d, s, p) = FIFTH_ROW[(z - 37) as usize];
            push(&mut out, 4, 2, d);
            push(&mut out, 5, 0, s);
            push(&mut out, 5, 1, p);
        }
        55..=57 | 72..=86 => {
            out.extend_from_slice(&KRYPTON);
            out.extend_from_slice(&[(4, 2, 10), (5, 0, 2), (5, 1, 6)]);
            let (d, s, p) = if z <= 57 {
                let (d, s) = SIXTH_ROW_S[(z - 55) as usize];
                (d, s, 0)
            } else {
                out.push((4, 3, 14));
                SIXTH_ROW[(z - 72) as usize]
            };
            push(&mut out, 5, 2, d);
            push(&mut out, 6, 0, s);
            push(&mut out, 6, 1, p);
        }
        _ => {
            return Err(unsupported(
                z,
                "ground configurations here cover H-La and Hf-Rn; Ce-Lu need an f channel \
                 and have no paired ECP data",
            ));
        }
    }
    out.sort_unstable_by_key(|&(n, l, _)| (n, l));
    Ok(out)
}

/// The valence configuration of neutral `z` whose ECP replaces
/// `core_electrons`: electrons in each successive subshell of the `s`, `p`
/// and `d` channels, lowest first (module docs).
///
/// # Errors
/// Refuses elements outside H–La and Hf–Rn, a core that does not consume
/// whole subshells or exceeds the atom, and a valence with f electrons.
pub fn configuration(z: u32, core_electrons: u32) -> Result<[Vec<f64>; 3]> {
    let mut left = core_electrons;
    let mut valence = Vec::new();
    for (n, l, e) in ground_subshells(z)? {
        if left >= e && left > 0 {
            left -= e;
        } else if left > 0 {
            return Err(unsupported(
                z,
                &format!(
                    "an ECP replacing {core_electrons} electrons does not end at a closed \
                     subshell of the ground configuration (it would split {n}{})",
                    ['s', 'p', 'd', 'f'][l]
                ),
            ));
        } else {
            valence.push((l, e));
        }
    }
    if left > 0 {
        return Err(unsupported(
            z,
            &format!("an ECP replacing {core_electrons} electrons leaves none"),
        ));
    }
    let mut out: Configuration = [Vec::new(), Vec::new(), Vec::new()];
    for (l, e) in valence {
        let channel = out.get_mut(l).ok_or_else(|| {
            unsupported(z, "valence f electrons are outside the s/p/d channels here")
        })?;
        channel.push(f64::from(e));
    }
    Ok(out)
}

/// The block-diagonal superposition of spherical valence atoms, spin-summed
/// (`P_α = P_β = P/2` for the caller to split).
///
/// `sites` carries every atom's complete potential (zero core for
/// all-electron centres). Each element/potential pair is converged once, in
/// the shells of its first atom moved to the origin; atoms without shells
/// contribute nothing.
///
/// # Errors
/// Propagates [`configuration`], [`general::terms`], integral, linear-algebra
/// and cancellation failures, and refuses a basis too small for an atom's
/// valence subshells.
pub fn build(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    quadrature: general::Settings,
) -> Result<Matrix<f64>> {
    let ctx = ctx.child("guess/sad-valence");
    let nbf = basis.n_functions();
    let offsets = basis.shell_offsets();
    let mut span: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for (index, shell) in basis.shells.iter().enumerate() {
        let (start, end) = (offsets[index], offsets[index] + shell.size());
        span.entry(shell.atom)
            .and_modify(|s| {
                s.0 = s.0.min(start);
                s.1 = s.1.max(end);
            })
            .or_insert((start, end));
    }
    let mut cache: Vec<(usize, Matrix<f64>)> = Vec::new();
    let mut density = Matrix::zeros(nbf, nbf);
    for (index, atom) in mol.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        let Some(&(start, end)) = span.get(&index) else {
            continue;
        };
        let site = sites.iter().find(|s| s.atom == index);
        // The same element with the same potential and shells reuses its atom.
        let representative = cache
            .iter()
            .find(|(first, _)| {
                mol.atoms[*first].z == atom.z
                    && sites.iter().find(|s| s.atom == *first).map(|s| s.potential)
                        == site.map(|s| s.potential)
                    && same_shells(basis, *first, index)
            })
            .map(|(_, d)| d.clone());
        let block = if let Some(block) = representative {
            block
        } else {
            let block = atom_density(&ctx, atom.z, basis, index, site, quadrature)?;
            cache.push((index, block.clone()));
            block
        };
        if block.rows() != end - start {
            return Err(QError::InvalidInput {
                field: "basis".into(),
                message: "valence guess: atomic block width does not match the basis".into(),
            });
        }
        for i in 0..block.rows() {
            for j in 0..block.cols() {
                density.set(start + i, start + j, block.get(i, j));
            }
        }
    }
    Ok(density)
}

fn same_shells(basis: &BasisSet, a: usize, b: usize) -> bool {
    let of = |atom: usize| basis.shells.iter().filter(move |s| s.atom == atom);
    of(a).count() == of(b).count()
        && of(a).zip(of(b)).all(|(x, y)| {
            x.l == y.l
                && x.pure == y.pure
                && x.exponents == y.exponents
                && x.coefficients == y.coefficients
        })
}

/// One spherical valence atom in the shells of molecular atom `index`.
fn atom_density(
    ctx: &Ctx,
    z: u32,
    basis: &BasisSet,
    index: usize,
    site: Option<&Site<'_>>,
    quadrature: general::Settings,
) -> Result<Matrix<f64>> {
    let core = site.map_or(0, |s| s.potential.local().core_electrons());
    let configuration = configuration(z, core)?;
    let origin = Point::bohr(0.0, 0.0, 0.0);
    let atom = Molecule::new(
        vec![Atom {
            z,
            position: origin,
        }],
        0,
        if z.is_multiple_of(2) { 1 } else { 2 },
    )?;
    let shells = basis
        .shells
        .iter()
        .filter(|s| s.atom == index)
        .map(|s| {
            let mut s = s.clone();
            s.atom = 0;
            s.center = origin;
            s
        })
        .collect();
    let local = BasisSet {
        shells,
        name: basis.name.clone(),
    };
    let nbf = local.n_functions();
    let needed: usize = configuration
        .iter()
        .enumerate()
        .map(|(l, shells)| shells.len() * (2 * l + 1))
        .sum();
    if needed > nbf {
        return Err(QError::InvalidInput {
            field: "basis".into(),
            message: format!(
                "the basis gives {nbf} functions for Z = {z}, which cannot hold its \
                 {needed} occupied valence orbitals"
            ),
        });
    }
    let engine = MdEngine;
    let one = |op| engine.one_electron(ctx, &atom, &local, op, qemicore_ints::Derivative::Value);
    let overlap = one(qemicore_ints::OneElectronOperator::Overlap)?;
    let kinetic = one(qemicore_ints::OneElectronOperator::Kinetic)?;
    let attraction = if let Some(site) = site {
        let sites = [Site {
            atom: 0,
            potential: site.potential,
        }];
        general::terms(ctx, &atom, &local, &sites, quadrature)?
            .hamiltonian
            .attraction
    } else {
        one(qemicore_ints::OneElectronOperator::NuclearAttraction)?
    };
    let h_core = kinetic.axpy(1.0, &attraction)?;
    let eri = engine.eri_dense(
        ctx,
        &local,
        qemicore_ints::Screening::default(),
        qemicore_ints::Derivative::Value,
    )?;
    let x = linalg::sqrt_inv_sym(ctx, &overlap, ATOMIC_LINEAR_DEPENDENCY)?;
    let (energies, orbitals) = diagonalize(ctx, &h_core, &x)?;
    let mut density = fractional_density(
        &orbitals,
        &channel_occupations(z, nbf, &configuration, &energies)?,
        nbf,
    );
    for _ in 0..ATOMIC_MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let g = build_g(ctx, &density, &eri)?;
        let fock = h_core.axpy(1.0, &g)?;
        let (energies, orbitals) = diagonalize(ctx, &fock, &x)?;
        let next = fractional_density(
            &orbitals,
            &channel_occupations(z, nbf, &configuration, &energies)?,
            nbf,
        );
        let change = next.axpy(-1.0, &density)?.max_abs();
        density = next;
        if change < ATOMIC_CONVERGENCE {
            break;
        }
    }
    if !density.as_slice().iter().all(|v| v.is_finite()) {
        return Err(QError::Numeric {
            operation: "valence atomic guess".into(),
            message: format!("Z = {z}: non-finite atomic density"),
        });
    }
    Ok(density)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(c: &[Vec<f64>; 3]) -> f64 {
        c.iter().flatten().sum()
    }

    /// Every def2 heavy element keeps exactly `Z - core` valence electrons,
    /// in whole subshells, and the NIST exceptions are where NIST puts them.
    #[test]
    fn def2_valence_configurations_count_and_place_the_electrons() {
        for z in (37..=57).chain(72..=86) {
            let core = match z {
                37..=54 => 28,
                55..=57 => 46,
                _ => 60,
            };
            let c = configuration(z, core).expect("in range");
            assert!((total(&c) - f64::from(z - core)).abs() < 1e-12, "Z = {z}");
        }
        // Iodine over ECP28: 4s2 5s2 | 4p6 5p5 | 4d10.
        assert_eq!(
            configuration(53, 28).unwrap(),
            [vec![2.0, 2.0], vec![6.0, 5.0], vec![10.0]]
        );
        // Silver 4d10 5s1, palladium 4d10 and no 5s, gold 5d10 6s1 over ECP60.
        assert_eq!(
            configuration(47, 28).unwrap(),
            [vec![2.0, 1.0], vec![6.0], vec![10.0]]
        );
        assert_eq!(
            configuration(46, 28).unwrap(),
            [vec![2.0], vec![6.0], vec![10.0]]
        );
        assert_eq!(
            configuration(79, 60).unwrap(),
            [vec![2.0, 1.0], vec![6.0], vec![10.0]]
        );
        // Lanthanum over ECP46: 5s2 6s2 | 5p6 | 5d1.
        assert_eq!(
            configuration(57, 46).unwrap(),
            [vec![2.0, 2.0], vec![6.0], vec![1.0]]
        );
        // No ECP: the all-electron ground configuration (Cu 3d10 4s1).
        assert_eq!(
            configuration(29, 0).unwrap(),
            [vec![2.0, 2.0, 2.0, 1.0], vec![6.0, 6.0], vec![10.0]]
        );
        assert_eq!(
            configuration(8, 0).unwrap(),
            [vec![2.0, 2.0], vec![4.0], vec![]]
        );
        // LANL2DZ's [Ne] cores.
        assert_eq!(
            configuration(17, 10).unwrap(),
            [vec![2.0], vec![5.0], vec![]]
        );
    }

    #[test]
    fn cores_that_split_a_subshell_and_unknown_elements_are_refused() {
        for (z, core) in [(53, 20), (53, 33), (79, 46), (37, 40), (1, 2)] {
            let err = configuration(z, core).expect_err("split or exhausted");
            assert_eq!(err.code(), "UNSUPPORTED", "Z = {z}, core {core}");
        }
        for z in [0, 58, 64, 71, 87] {
            assert_eq!(configuration(z, 0).unwrap_err().code(), "UNSUPPORTED");
        }
    }
}
