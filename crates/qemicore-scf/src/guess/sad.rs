//! Superposition of atomic densities.
//!
//! Each element present is converged as an isolated atom, and those densities
//! are laid down the block diagonal of the molecular density. The molecule then
//! starts from something that already has the right number of electrons in
//! roughly the right places, rather than from an operator that has never seen an
//! electron ([`super::InitialGuess::Core`]) or a scaled sketch of one
//! ([`super::gwh`]).
//!
//! # Spherical averaging is the whole point
//!
//! An atom with a partly filled p shell has no single determinant that is
//! spherically symmetric. Occupying `2p_x` and `2p_y` but not `2p_z` — which is
//! what plain aufbau does — hands the molecule a guess with an arbitrary axis
//! baked in, and the SCF then has to undo it. That is precisely the failure this
//! guess exists to fix, so doing it would be self-defeating.
//!
//! Instead the atomic SCF uses **fractional occupations**, spreading a shell's
//! electrons equally over its degenerate orbitals: carbon's two 2p electrons
//! become `2/3` in each of the three. The resulting density is spherical
//! regardless of how the eigensolver happened to orient the degenerate subspace,
//! which also makes the guess independent of that arbitrary choice.
//!
//! # Why this is best-effort by design
//!
//! The atomic SCF is a preconditioner. It cannot change the answer — only where
//! the molecular iteration starts — so an atom that converges slowly is not an
//! error, and its partially-converged density is still a better start than the
//! alternatives. What *would* be a defect is a non-finite guess poisoning the
//! calculation, so that case falls back to [`super::gwh`] rather than
//! propagating.

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::two_electron::build_g;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

mod native;
pub mod valence;
pub use native::NativeAtomPlan;

/// Iterations allowed for one atomic SCF.
///
/// Generous for a five-function atom, and bounded because this is a guess: an
/// atom that has not settled by here contributes what it has.
const ATOMIC_MAX_ITERATIONS: u32 = 50;
/// Density-change threshold that ends an atomic SCF.
///
/// Looser than the molecular criterion on purpose. Tightening it buys nothing —
/// the molecular SCF converges to the same answer from either — and costs time
/// once per element.
const ATOMIC_CONVERGENCE: f64 = 1e-7;
/// Linear-dependency threshold for the atomic orthogonalizer.
const ATOMIC_LINEAR_DEPENDENCY: f64 = 1e-7;

/// Build the superposed atomic density for `mol`.
///
/// Returns the spin-summed density: `P_α = P_β = P/2` for the caller to split.
///
/// # Errors
/// Propagates integral and linear-algebra failures, and cancellation.
pub fn build(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
) -> Result<Matrix<f64>> {
    let ctx = ctx.child("guess/sad");
    let nbf = basis.n_functions();
    let offsets = basis.shell_offsets();

    // One atomic SCF per *element*, not per atom: a sixteen-carbon chain would
    // otherwise repeat the same five-function calculation sixteen times.
    let mut cache: BTreeMap<u32, Matrix<f64>> = BTreeMap::new();

    // Basis functions belonging to each atom, from the shell map.
    let mut atom_span: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for (shell_index, shell) in basis.shells.iter().enumerate() {
        let start = offsets[shell_index];
        let end = start + shell.size();
        atom_span
            .entry(shell.atom)
            .and_modify(|span| {
                span.0 = span.0.min(start);
                span.1 = span.1.max(end);
            })
            .or_insert((start, end));
    }

    let mut density = Matrix::zeros(nbf, nbf);
    for (atom_index, atom) in mol.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        let atomic = if let Some(cached) = cache.get(&atom.z) {
            cached.clone()
        } else {
            let computed = atomic_density(&ctx, atom.z, basis, engine)?;
            cache.insert(atom.z, computed.clone());
            computed
        };

        let Some(&(start, end)) = atom_span.get(&atom_index) else {
            continue;
        };
        let width = end - start;
        // A mismatch would mean the atomic basis and the molecular basis
        // disagree about this element, which is a bug rather than bad input.
        debug_assert_eq!(atomic.rows(), width, "atomic block width mismatch");
        for i in 0..width.min(atomic.rows()) {
            for j in 0..width.min(atomic.cols()) {
                density.set(start + i, start + j, atomic.get(i, j));
            }
        }
    }
    Ok(density)
}

/// Converge one isolated, spherically averaged atom, to the guess's tolerance.
fn atomic_density(
    ctx: &Ctx,
    z: u32,
    molecular_basis: &BasisSet,
    engine: &dyn IntegralEngine,
) -> Result<Matrix<f64>> {
    Ok(spherical_atom(
        ctx,
        z,
        molecular_basis,
        engine,
        ATOMIC_CONVERGENCE,
        ATOMIC_MAX_ITERATIONS,
    )?
    .density)
}

/// An isolated, spherically averaged neutral atom, converged in its own
/// element's block of a molecular basis.
///
/// What the guess lays down the block diagonal, and what a Hirshfeld
/// partition takes as its reference: the same object, so the two cannot
/// disagree about what a free atom looks like.
#[derive(Debug, Clone)]
pub struct SphericalAtom {
    /// The element's basis functions, centred at the origin.
    pub basis: BasisSet,
    /// The spin-summed density, `Tr(P S) = Z`, spherical by construction.
    pub density: Matrix<f64>,
    /// Iterations taken.
    pub iterations: u32,
    /// The largest density change on the last iteration; below the
    /// requested convergence unless the iteration limit was reached first.
    pub change: f64,
}

/// Converge one spherically averaged atom of charge `z` in the element's
/// share of `molecular_basis`, stopping when the largest density change
/// falls below `convergence` or after `max_iterations`.
///
/// Best effort: an atom that has not settled returns what it has, with
/// `change` saying so, because the guess wants the density either way and
/// a caller that needs convergence can read the field and refuse.
///
/// # Errors
/// Propagates integral and linear-algebra failures, a basis too small to
/// hold the atom's electrons, an element past the aufbau sequence, and
/// cancellation.
pub fn spherical_atom(
    ctx: &Ctx,
    z: u32,
    molecular_basis: &BasisSet,
    engine: &dyn IntegralEngine,
    convergence: f64,
    max_iterations: u32,
) -> Result<SphericalAtom> {
    let (atom, basis) = prepare_atom(z, &molecular_basis.name)?;
    spherical_atom_prepared(ctx, &atom, basis, engine, convergence, max_iterations)
}

fn prepare_atom(z: u32, basis_name: &str) -> Result<(Molecule, BasisSet)> {
    // Neutral atom; multiplicity is irrelevant because the fractional
    // occupations below describe the spherical average rather than a
    // determinant, so a closed-shell-looking molecule is the right vehicle.
    let symbol = qemicore_mol::element::symbol(z)?;
    let atom = Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0))?],
        0,
        if z.is_multiple_of(2) { 1 } else { 2 },
    )?;
    let basis = BasisSet::build(basis_name, &atom)?;
    Ok((atom, basis))
}

fn spherical_atom_prepared(
    ctx: &Ctx,
    atom: &Molecule,
    basis: BasisSet,
    engine: &dyn IntegralEngine,
    convergence: f64,
    max_iterations: u32,
) -> Result<SphericalAtom> {
    let nbf = basis.n_functions();

    let overlap = one_electron(ctx, atom, &basis, engine, &Operator::Overlap)?;
    let kinetic = one_electron(ctx, atom, &basis, engine, &Operator::Kinetic)?;
    let nuclear = one_electron(ctx, atom, &basis, engine, &Operator::Nuclear)?;
    let h_core = kinetic.axpy(1.0, &nuclear)?;
    let eri = engine.eri_dense(
        ctx,
        &basis,
        qemicore_ints::Screening::default(),
        qemicore_ints::Derivative::Value,
    )?;
    let x = linalg::sqrt_inv_sym(ctx, &overlap, ATOMIC_LINEAR_DEPENDENCY)?;

    let filling = Filling::of(atom.atoms[0].z, nbf)?;

    // Start from the core Hamiltonian. GWH would do as well; for a single atom
    // there is no inter-atomic coupling for it to improve on.
    let (energies, orbitals) = diagonalize(ctx, &h_core, &x)?;
    let mut density = fractional_density(&orbitals, &filling.occupations(&energies)?, nbf);

    let mut iterations = 0;
    let mut change = f64::INFINITY;
    for _ in 0..max_iterations {
        ctx.check_cancelled()?;
        let g = build_g(ctx, &density, &eri)?;
        let fock = h_core.axpy(1.0, &g)?;
        let (energies, orbitals) = diagonalize(ctx, &fock, &x)?;
        let next = fractional_density(&orbitals, &filling.occupations(&energies)?, nbf);

        change = next.axpy(-1.0, &density)?.max_abs();
        density = next;
        iterations += 1;
        if change < convergence {
            break;
        }
    }
    Ok(SphericalAtom {
        basis,
        density,
        iterations,
        change,
    })
}

/// Which one-electron operator to fetch; a local alias to keep the calls short.
enum Operator {
    Overlap,
    Kinetic,
    Nuclear,
}

fn one_electron(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    operator: &Operator,
) -> Result<Matrix<f64>> {
    use qemicore_ints::{Derivative, OneElectronOperator};
    let op = match *operator {
        Operator::Overlap => OneElectronOperator::Overlap,
        Operator::Kinetic => OneElectronOperator::Kinetic,
        Operator::Nuclear => OneElectronOperator::NuclearAttraction,
    };
    engine.one_electron(ctx, mol, basis, op, Derivative::Value)
}

/// Orbital energies (ascending) and coefficients of `fock` in the
/// orthogonalized basis `x`.
fn diagonalize(ctx: &Ctx, fock: &Matrix<f64>, x: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let f_ortho = x.transpose().matmul(fock)?.matmul(x)?;
    let (energies, c_ortho) = linalg::eigh(ctx, &f_ortho)?;
    Ok((energies, x.matmul(&c_ortho)?))
}

/// `P = Σ_i f_i C_i C_iᵀ`, with `f_i` the fractional occupation of orbital `i`.
///
/// The generalization of the integer-occupation density the drivers use, and the
/// reason SAD gets a spherical atom where they would get an oriented one.
fn fractional_density(coefficients: &Matrix<f64>, occupations: &[f64], nbf: usize) -> Matrix<f64> {
    let mut density = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for (i, &f) in occupations.iter().enumerate() {
                if f != 0.0 {
                    acc += f * coefficients.get(mu, i) * coefficients.get(nu, i);
                }
            }
            density.set(mu, nu, acc);
        }
    }
    density
}

/// How an atom's electrons are placed on its energy-ordered orbitals.
///
/// Hydrogen to argon keep the positional aufbau of [`aufbau_occupations`],
/// bitwise as before. Potassium to krypton need the channel assignment of
/// [`channel_occupations`]: from potassium on, the energy order of `4s` and
/// `3d` is not a property of the element alone — it differs between the bare
/// nucleus the iteration starts from (where `3d` lies below `4s`) and the
/// converged atom, and between the transition metals — so a position in the
/// energy list no longer names a subshell.
enum Filling {
    /// One occupation per orbital, fixed for the whole iteration.
    Positional(Vec<f64>),
    /// Electrons per subshell of each angular-momentum channel, read against
    /// each iteration's orbital energies.
    Channels {
        z: u32,
        nbf: usize,
        configuration: Configuration,
    },
}

impl Filling {
    fn of(z: u32, nbf: usize) -> Result<Self> {
        if z <= 18 {
            return Ok(Self::Positional(aufbau_occupations(z, nbf)?));
        }
        let configuration = ground_configuration(z)?;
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
                     {needed} occupied orbitals; a neutral atom needs at least one orbital \
                     per occupied subshell"
                ),
            });
        }
        Ok(Self::Channels {
            z,
            nbf,
            configuration,
        })
    }

    fn occupations(&self, energies: &[f64]) -> Result<Vec<f64>> {
        match self {
            Self::Positional(occupations) => Ok(occupations.clone()),
            Self::Channels {
                z,
                nbf,
                configuration,
            } => channel_occupations(*z, *nbf, configuration, energies),
        }
    }
}

/// Electrons in each successive subshell of the `s`, `p` and `d` channels,
/// lowest first: `[s, p, d]`.
type Configuration = [Vec<f64>; 3];

/// Occupation numbers for a neutral atom of charge `z`, one per orbital.
///
/// Subshells fill in aufbau order, and the electrons of a partly filled subshell
/// are spread equally over its degenerate orbitals — carbon's `2p²` becomes
/// `2/3, 2/3, 2/3`. That equal spreading is what makes the density spherical no
/// matter how the eigensolver oriented the degenerate subspace.
///
/// # Why this reads the configuration and not the basis
///
/// The returned vector is indexed by *orbital*, and the orbitals come out of
/// [`diagonalize`] in energy order. So the question this function answers is
/// "which energy-ordered orbitals hold the electrons", and the answer is the
/// atom's electron configuration — a fact about the element, not about the
/// basis set.
///
/// An earlier version read it off the basis instead, walking `basis.shells` and
/// filling `shell.size()` orbitals per shell. That gives the same answer for
/// every basis whose shell list happens to run in aufbau order, which covers
/// STO-3G and the whole split-valence Pople family (`1s, 2s, 2p, 3s, 3p, ...`)
/// — every basis this build vendors today. It gives a **wrong** answer for a
/// general contraction, where the shell list is grouped by angular momentum
/// rather than by shell: cc-pVDZ carbon is `s, s, s, p, p, d`, and filling by
/// position puts all six of carbon's electrons in s orbitals, `1s² 2s² 3s²`
/// instead of `1s² 2s² 2p²`. The result is still a density with the right
/// electron count, so nothing downstream would notice — it would just be a
/// conspicuously bad guess, on exactly the basis sets a user reaches for when
/// they want a real answer.
///
/// The aufbau sequence below runs to `3p`, which is argon. Past it the
/// sequence needs `4s` before `3d` and the transition metals need more than
/// aufbau, so potassium to krypton go through [`channel_occupations`]
/// instead ([`Filling`]).
fn aufbau_occupations(z: u32, nbf: usize) -> Result<Vec<f64>> {
    /// `(label, l)` in filling order, through argon.
    const SEQUENCE: [(&str, usize); 5] = [("1s", 0), ("2s", 0), ("2p", 1), ("3s", 0), ("3p", 1)];

    let mut occupations = vec![0.0; nbf];
    let mut remaining = f64::from(z);
    let mut orbital = 0usize;

    for (label, l) in SEQUENCE {
        if remaining <= 0.0 {
            break;
        }
        let degeneracy = 2 * l + 1;
        if orbital + degeneracy > nbf {
            // Not a guess problem — a basis too small to hold the atom's own
            // electrons, which means the basis file is wrong about this element.
            // A `debug_assert` here would drop electrons silently in release.
            return Err(QError::InvalidInput {
                field: "basis".into(),
                message: format!(
                    "the basis gives {nbf} functions for Z = {z}, which cannot \
                     hold its {label} subshell; a neutral atom needs at least \
                     one orbital per occupied subshell"
                ),
            });
        }
        let taken = remaining.min(2.0 * degeneracy as f64);
        let per_orbital = taken / degeneracy as f64;
        for slot in occupations.iter_mut().skip(orbital).take(degeneracy) {
            *slot = per_orbital;
        }
        remaining -= taken;
        orbital += degeneracy;
    }

    if remaining > 0.0 {
        return Err(QError::Unsupported {
            what: format!("a spherically averaged atomic guess for Z = {z}"),
            hint: Some(
                "the positional aufbau sequence in qemicore_scf::guess::sad runs to 3p \
                 (argon); K-Kr take their ground configurations by channel"
                    .into(),
            ),
        });
    }
    Ok(occupations)
}

/// The ground configuration of a neutral atom from potassium to krypton,
/// beyond its `[Ar]` core: `(4s, 3d, 4p)` electrons.
///
/// The configurations of the NIST Atomic Spectra Database's ground levels
/// (A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD Team, NIST Atomic
/// Spectra Database, version 5.12 (2024), doi:10.18434/T4W30F; read
/// 2026-10-20): `[Ar] 4s¹` for K, `3dⁿ 4s²` for Sc–V and Mn–Ni, the two
/// exceptions `3d⁵ 4s¹` (Cr, ⁷S₃) and `3d¹⁰ 4s¹` (Cu, ²S₁/₂), and
/// `3d¹⁰ 4s² 4pⁿ` for Zn–Kr. The guess averages each subshell spherically,
/// so it takes the configuration, never the term.
const FOURTH_ROW: [(u8, u8, u8); 18] = [
    (1, 0, 0),  // K   [Ar] 4s
    (2, 0, 0),  // Ca  [Ar] 4s2
    (2, 1, 0),  // Sc  [Ar] 3d 4s2
    (2, 2, 0),  // Ti  [Ar] 3d2 4s2
    (2, 3, 0),  // V   [Ar] 3d3 4s2
    (1, 5, 0),  // Cr  [Ar] 3d5 4s
    (2, 5, 0),  // Mn  [Ar] 3d5 4s2
    (2, 6, 0),  // Fe  [Ar] 3d6 4s2
    (2, 7, 0),  // Co  [Ar] 3d7 4s2
    (2, 8, 0),  // Ni  [Ar] 3d8 4s2
    (1, 10, 0), // Cu  [Ar] 3d10 4s
    (2, 10, 0), // Zn  [Ar] 3d10 4s2
    (2, 10, 1), // Ga  [Ar] 3d10 4s2 4p
    (2, 10, 2), // Ge  [Ar] 3d10 4s2 4p2
    (2, 10, 3), // As  [Ar] 3d10 4s2 4p3
    (2, 10, 4), // Se  [Ar] 3d10 4s2 4p4
    (2, 10, 5), // Br  [Ar] 3d10 4s2 4p5
    (2, 10, 6), // Kr  [Ar] 3d10 4s2 4p6
];

/// The `[s, p, d]` channels of element `z`'s ground configuration, from
/// potassium to krypton.
fn ground_configuration(z: u32) -> Result<Configuration> {
    let Some(&(s4, d3, p4)) = z.checked_sub(19).and_then(|i| FOURTH_ROW.get(i as usize)) else {
        return Err(QError::Unsupported {
            what: format!("a spherically averaged atomic guess for Z = {z}"),
            hint: Some("ground configurations in qemicore_scf::guess::sad run to krypton".into()),
        });
    };
    let mut s = vec![2.0, 2.0, 2.0];
    s.push(f64::from(s4));
    let mut p = vec![6.0, 6.0];
    if p4 > 0 {
        p.push(f64::from(p4));
    }
    let d = if d3 > 0 {
        vec![f64::from(d3)]
    } else {
        Vec::new()
    };
    Ok([s, p, d])
}

/// Two orbital energies closer than this (relative to the larger magnitude,
/// or absolutely below one Hartree) are one degenerate level.
///
/// The atom is spherical at every iteration — the core Hamiltonian of one
/// nucleus is, and so is every density built from whole channels — so a
/// level's `2l + 1` orbitals agree to the eigensolver's rounding, about
/// `1e-13` of the largest energy. Distinct levels of a real atom lie
/// millihartrees apart or more.
const DEGENERACY_TOLERANCE: f64 = 1e-7;

/// Occupation numbers for potassium to krypton, one per energy-ordered
/// orbital, by angular-momentum channel.
///
/// The orbitals of a spherical atom come in degenerate levels of `2l + 1`, so
/// a level's size names its channel even where the basis is Cartesian (a
/// Cartesian `d` shell's `x² + y² + z²` combination is an `s` orbital, and it
/// comes out as a level of one). Within one channel, energy order is node
/// order — `1s` below `2s` below `3s` below `4s` — whatever the other
/// channels do. So the levels are walked upwards and each one takes the next
/// unfilled subshell of its own channel, spread evenly over its `2l + 1`
/// orbitals; a level whose channel is already full stays empty. That makes
/// iron `3d⁶ 4s²` whether the `3d` level lies below `4s` (the bare nucleus,
/// and the converged atom) or above it, and a general contraction is read
/// the same way as a segmented one.
///
/// # Errors
/// [`QError::Numeric`] when the levels cannot be resolved into channels before
/// every electron is placed — a level of even size, or of more than thirteen
/// (`l > 6`, past every vendored basis), which a spherical atom cannot
/// produce — and [`QError::InvalidInput`] when
/// the levels run out first.
fn channel_occupations(
    z: u32,
    nbf: usize,
    configuration: &Configuration,
    energies: &[f64],
) -> Result<Vec<f64>> {
    let mut occupations = vec![0.0; nbf];
    let mut next = [0usize; 3];
    let pending = |next: &[usize; 3]| (0..3).any(|l| next[l] < configuration[l].len());
    let mut start = 0usize;
    while pending(&next) {
        if start >= energies.len().min(nbf) {
            return Err(QError::InvalidInput {
                field: "basis".into(),
                message: format!(
                    "the basis for Z = {z} has no level left for an occupied subshell; a \
                     neutral atom needs at least one orbital per occupied subshell"
                ),
            });
        }
        let level = energies[start];
        let mut end = start + 1;
        while end < energies.len().min(nbf)
            && (energies[end] - level).abs() <= DEGENERACY_TOLERANCE * level.abs().max(1.0)
        {
            end += 1;
        }
        let size = end - start;
        let l = (size - 1) / 2;
        if size.is_multiple_of(2) || l > 6 {
            return Err(QError::Numeric {
                operation: "spherical-atom guess".into(),
                message: format!(
                    "Z = {z}: a degenerate level of {size} orbitals at {level:.6} Eh is no \
                     single angular-momentum channel"
                ),
            });
        }
        if let Some(&electrons) = configuration.get(l).and_then(|c| c.get(next[l])) {
            let per_orbital = electrons / size as f64;
            for slot in &mut occupations[start..end] {
                *slot = per_orbital;
            }
            next[l] += 1;
        }
        start = end;
    }
    Ok(occupations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ints::MdEngine;

    /// Iron is `[Ar] 3d⁶ 4s²` whichever of its `3d` and `4s` levels lies
    /// lower: the channel, not the position, picks the subshell.
    #[test]
    fn iron_takes_its_ground_configuration_in_either_level_order() {
        let configuration = ground_configuration(26).expect("iron");
        // 1s, 2s, 2p, 3s, 3p, then 3d below 4s, then a virtual 4p.
        let mut d_first = vec![-260.0, -32.0, -28.0, -28.0, -28.0, -4.0, -2.7, -2.7, -2.7];
        d_first.extend([-0.6; 5]);
        d_first.push(-0.25);
        d_first.extend([0.1; 3]);
        // The same levels with 4s below 3d.
        let mut s_first = d_first.clone();
        s_first[9..15].copy_from_slice(&[-0.7, -0.6, -0.6, -0.6, -0.6, -0.6]);
        for energies in [&d_first, &s_first] {
            let occ = channel_occupations(26, energies.len(), &configuration, energies)
                .expect("occupations");
            let total: f64 = occ.iter().sum();
            assert!((total - 26.0).abs() < 1e-12, "{occ:?}");
            let d: Vec<f64> = occ
                .iter()
                .zip(energies.iter())
                .filter(|(_, e)| (**e + 0.6).abs() < 1e-12)
                .map(|(f, _)| *f)
                .collect();
            assert_eq!(d.len(), 5);
            assert!(
                d.iter().all(|f| (f - 1.2).abs() < 1e-12),
                "3d6 spread: {d:?}"
            );
            assert!(occ[occ.len() - 3..].iter().all(|f| *f == 0.0), "4p empty");
        }
    }

    /// The two fourth-row exceptions to `3dⁿ 4s²` in the NIST ground levels.
    #[test]
    fn chromium_and_copper_keep_one_4s_electron() {
        for (z, s4, d3) in [
            (24, 1.0, 5.0),
            (29, 1.0, 10.0),
            (25, 2.0, 5.0),
            (30, 2.0, 10.0),
        ] {
            let [s, p, d] = ground_configuration(z).expect("in range");
            assert_eq!(s, vec![2.0, 2.0, 2.0, s4], "Z = {z}");
            assert_eq!(p, vec![6.0, 6.0], "Z = {z}");
            assert_eq!(d, vec![d3], "Z = {z}");
        }
        let [s, p, d] = ground_configuration(36).expect("krypton");
        assert_eq!((s.len(), p, d.len()), (4, vec![6.0, 6.0, 6.0], 1));
        for z in 19..=36 {
            let total: f64 = ground_configuration(z)
                .expect("K-Kr")
                .iter()
                .flatten()
                .sum();
            assert!(
                (total - f64::from(z)).abs() < 1e-12,
                "Z = {z} holds {total}"
            );
        }
    }

    /// A level of a size no channel has is a broken atom, not a guess to
    /// make.
    #[test]
    fn an_unresolvable_level_is_refused() {
        let configuration = ground_configuration(19).expect("potassium");
        let energies = [
            -130.0, -14.0, -11.0, -11.0, -11.0, -1.5, -0.9, -0.9, -0.9, -0.2, -0.2,
        ];
        let err = channel_occupations(19, energies.len(), &configuration, &energies)
            .expect_err("a level of two");
        assert_eq!(err.code(), "NUMERIC", "{err}");
    }

    fn atom_basis(symbol: &str, mult: u32) -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
            0,
            mult,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    #[test]
    fn occupations_account_for_every_electron() {
        for (symbol, z, mult) in [
            ("H", 1, 2),
            ("He", 2, 1),
            ("Li", 3, 2),
            ("C", 6, 3),
            ("N", 7, 4),
            ("O", 8, 3),
            ("Ne", 10, 1),
            // Third row, where the 3s and 3p subshells enter.
            ("Na", 11, 2),
            ("Si", 14, 3),
            ("P", 15, 4),
            ("S", 16, 3),
            ("Ar", 18, 1),
        ] {
            let (_, basis) = atom_basis(symbol, mult);
            let occ = aufbau_occupations(z, basis.n_functions()).expect("occupations");
            let total: f64 = occ.iter().sum();
            assert!(
                (total - f64::from(z)).abs() < 1e-12,
                "{symbol}: occupations sum to {total}, expected {z}"
            );
            assert!(
                occ.iter().all(|&f| (0.0..=2.0 + 1e-12).contains(&f)),
                "{symbol}: an orbital holds more than two electrons: {occ:?}"
            );
        }
    }

    /// The configuration comes from the element, not from the basis set's
    /// shell order.
    ///
    /// Carbon is `1s² 2s² 2p²` in every basis. The occupations must therefore be
    /// the same vector prefix whether the basis lists its shells in aufbau order
    /// (STO-3G, 6-31G: `s, s, p, ...`) or grouped by angular momentum, which is
    /// what a general contraction like cc-pVDZ does (`s, s, s, p, p, d`). The
    /// version this replaced read the shell list and would have answered
    /// `1s² 2s² 3s²` for the second shape.
    #[test]
    fn the_configuration_does_not_depend_on_the_basis() {
        let reference = aufbau_occupations(6, 5).expect("minimal");
        for nbf in [5, 9, 14, 15, 30] {
            let occ = aufbau_occupations(6, nbf).expect("carbon");
            assert_eq!(occ.len(), nbf);
            assert_eq!(
                &occ[..5],
                &reference[..],
                "carbon's occupied orbitals must not depend on how many virtuals follow"
            );
            assert!(
                occ[5..].iter().all(|&f| f == 0.0),
                "nothing above 2p may be occupied: {occ:?}"
            );
        }
    }

    /// A basis too small to hold the atom's own electrons is an error, not a
    /// silently truncated guess.
    ///
    /// The bound used to be a `debug_assert!` on the electron sum, which is no
    /// check at all in a release build — the exact configuration a user runs.
    #[test]
    fn a_basis_too_small_for_the_atom_is_refused() {
        // Carbon needs 1s, 2s and three 2p orbitals: five, minimum.
        assert!(aufbau_occupations(6, 5).is_ok());
        let err = aufbau_occupations(6, 4).expect_err("four orbitals cannot hold 1s 2s 2p");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("2p"), "{err}");
    }

    /// Past krypton there is no configuration, and the guess says so rather
    /// than dropping the electrons it has no home for. The positional
    /// sequence itself still stops at argon.
    #[test]
    fn elements_past_the_sequence_are_refused() {
        let err = aufbau_occupations(19, 40).expect_err("potassium needs 4s before 3d");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(Filling::of(19, 40).is_ok());
        let err = Filling::of(37, 80).err().expect("rubidium");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("Z = 37"), "{err}");
    }

    /// The fourth row's atoms hold their own electron count and stay
    /// spherical, with pure `d` shells (the row-4 STO-3G file) and with
    /// Cartesian ones (6-31G, whose `x² + y² + z²` combinations are `s`
    /// orbitals and come out as levels of one).
    #[test]
    fn fourth_row_atoms_hold_their_electrons_and_stay_spherical() {
        for (symbol, z, mult, basis_name) in [
            ("K", 19, 2, "STO-3G"),
            ("Ca", 20, 1, "6-31G"),
            ("Fe", 26, 5, "STO-3G"),
            ("Fe", 26, 5, "6-31G"),
            ("Cu", 29, 2, "STO-3G"),
            ("Br", 35, 2, "6-31G"),
        ] {
            let mol = Molecule::new(
                vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
                0,
                mult,
            )
            .expect("molecule");
            let basis = BasisSet::build(basis_name, &mol).expect("basis");
            let engine = MdEngine::new();
            let atom = spherical_atom(&Ctx::new(), z, &basis, &engine, 1e-7, 100).expect("atom");
            assert!(atom.change < 1e-7, "{symbol}: change {}", atom.change);
            let overlap =
                one_electron(&Ctx::new(), &mol, &basis, &engine, &Operator::Overlap).expect("s");
            let electrons = crate::driver::trace_product(&atom.density, &overlap);
            assert!(
                (electrons - f64::from(z)).abs() < 1e-8,
                "{symbol}: Tr(PS) = {electrons}, expected {z}"
            );
            // Spherical: the three components of every p shell carry the
            // same diagonal density and do not mix.
            let offsets = basis.shell_offsets();
            for (shell, offset) in basis.shells.iter().zip(&offsets) {
                if shell.l != 1 {
                    continue;
                }
                let d: Vec<f64> = (0..3)
                    .map(|k| atom.density.get(offset + k, offset + k))
                    .collect();
                assert!(
                    (d[0] - d[1]).abs() < 1e-8 && (d[1] - d[2]).abs() < 1e-8,
                    "{symbol}: p shell at {offset} is not spherical: {d:?}"
                );
            }
        }
    }

    /// The property that makes the guess spherical: every orbital of a
    /// degenerate shell carries the same occupation, so no axis is privileged.
    #[test]
    fn a_partly_filled_p_shell_is_evenly_spread() {
        let (_, basis) = atom_basis("C", 3);
        let occ = aufbau_occupations(6, basis.n_functions()).expect("occupations");
        // 1s, 2s full; the three 2p orbitals share two electrons.
        assert!((occ[0] - 2.0).abs() < 1e-12);
        assert!((occ[1] - 2.0).abs() < 1e-12);
        for p in &occ[2..5] {
            assert!(
                (p - 2.0 / 3.0).abs() < 1e-12,
                "2p occupations must be equal, got {:?}",
                &occ[2..5]
            );
        }
    }

    /// The resulting atomic density must be spherical, which shows up as equal
    /// diagonal entries across the p block and no p-p mixing.
    #[test]
    fn the_atomic_density_is_spherical() {
        let (_, basis) = atom_basis("C", 3);
        let density = atomic_density(&Ctx::new(), 6, &basis, &MdEngine::new()).expect("atomic scf");
        let (px, py, pz) = (density.get(2, 2), density.get(3, 3), density.get(4, 4));
        assert!(
            (px - py).abs() < 1e-9 && (py - pz).abs() < 1e-9,
            "p-block diagonal is not spherical: {px}, {py}, {pz}"
        );
        for i in 2..5 {
            for j in 2..5 {
                if i != j {
                    assert!(
                        density.get(i, j).abs() < 1e-9,
                        "p orbitals should not mix in a spherical atom: ({i},{j})"
                    );
                }
            }
        }
    }

    /// The density must hold the right number of electrons: `Tr(P S) = Z`.
    #[test]
    fn the_atomic_density_holds_the_right_electron_count() {
        for (symbol, z, mult) in [("H", 1, 2), ("C", 6, 3), ("O", 8, 3), ("Ne", 10, 1)] {
            let (mol, basis) = atom_basis(symbol, mult);
            let engine = MdEngine::new();
            let density = atomic_density(&Ctx::new(), z, &basis, &engine).expect("atomic scf");
            let overlap =
                one_electron(&Ctx::new(), &mol, &basis, &engine, &Operator::Overlap).expect("s");
            let electrons = crate::driver::trace_product(&density, &overlap);
            assert!(
                (electrons - f64::from(z)).abs() < 1e-8,
                "{symbol}: Tr(PS) = {electrons}, expected {z}"
            );
        }
    }

    /// Assembled over a molecule, the block-diagonal density still holds every
    /// electron — the check that catches a misplaced block or a wrong offset.
    #[test]
    fn the_molecular_guess_holds_every_electron() {
        const A: f64 = 1.889_726_124_625_770_2;
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 0.7572 * A, 0.5865 * A)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -0.7572 * A, 0.5865 * A)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let density = build(&Ctx::new(), &mol, &basis, &engine).expect("sad");
        let overlap =
            one_electron(&Ctx::new(), &mol, &basis, &engine, &Operator::Overlap).expect("s");
        let electrons = crate::driver::trace_product(&density, &overlap);
        // Exactly ten, not merely close. `Tr(PS)` sums `P_μν S_νμ`, and the
        // superposition is block diagonal, so only within-atom terms survive —
        // each block contributing its own atom's `Tr(P_A S_A) = Z_A`. The
        // inter-atomic overlap never enters, which is why the guess needs no
        // renormalization. An earlier version of this test asserted only
        // `within 1.0` and was measured to be exact.
        assert!(
            (electrons - 10.0).abs() < 1e-9,
            "water SAD guess holds {electrons} electrons, expected exactly 10"
        );
    }

    #[test]
    fn cancellation_is_observed() {
        let (mol, basis) = atom_basis("C", 3);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            build(&ctx, &mol, &basis, &MdEngine::new())
                .expect_err("must cancel")
                .code(),
            "CANCELLED"
        );
    }
}
