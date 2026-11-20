//! DFT+U in the rotationally invariant form of Dudarev and co-workers.
//!
//! # Functional
//!
//! For every chosen atomic shell (an atom `a` and an `l`-shell of its
//! pseudo-atom) and spin `σ`, the occupation matrix is the projection of the
//! occupied Kohn–Sham states on the shell's orbitals,
//!
//! `n^{aσ}_{mm'} = Σ_{k,b} w_k f_{kbσ} ⟨φ^a_m|ψ_{kbσ}⟩⟨ψ_{kbσ}|φ^a_{m'}⟩`,
//!
//! and the energy added to the density functional is
//!
//! `E_U = (U/2) Σ_{a,σ} tr[n^{aσ} (1 − n^{aσ})]`,
//!
//! with `U` the effective parameter `U − J` of the simplified scheme. This
//! expression already contains the double-counting term (the fully localised
//! limit with `J` folded into `U`); nothing else is subtracted. It vanishes
//! for idempotent occupations and penalises fractional ones. Its derivative
//! with respect to `⟨ψ|` is the nonlocal potential
//!
//! `V_U^σ = Σ_{a,mm'} |φ^a_m⟩ U (½ δ_{mm'} − n^{aσ}_{mm'}) ⟨φ^a_{m'}|`,
//!
//! which lowers a filled orbital by `U/2` and raises an empty one by `U/2`.
//!
//! # Projectors
//!
//! `φ^a_m(r) = χ_l(|r − τ_a|) Y_lm` with `χ_l` the pseudo-atomic radial
//! function stored in the pseudopotential file and `Y_lm` the real harmonics
//! of [`crate::species::solid_harmonics`]. They are used **as they are**:
//! not orthogonalised to the orbitals of other atoms and not renormalised on
//! the plane-wave sphere. In a periodic cell the column of an orbital at `k`
//! is its Bloch sum, and two consequences are worth knowing. The eigenvalues
//! of an occupation matrix are bounded by the squared norm of that column,
//! not by one: below one for a compact orbital at a low cutoff, where the
//! truncation removes part of it (0.81 for the 2p shell of a nitrogen atom at
//! 4.5 Ha), and above one for an orbital diffuse enough to overlap its own
//! periodic images and its neighbours (1.39 for the 3p orbital of silicon in
//! its two-atom cell, where the traces come to 2.5 per spin and atom although
//! the cell holds four electrons per spin). The functional is meant for the
//! first kind — the localised shells a Hubbard `U` exists to describe — and
//! is not a meaningful correction for the second; silicon 3p appears in the
//! tests only because it exercises every term cheaply. In return for the
//! simple projector, the column of an atom depends on that atom's position
//! only, which is what keeps the force a single Hellmann–Feynman-like
//! term. Orthogonalised projectors would need the derivative of an inverse
//! square root of the overlap matrix and are not implemented.
//!
//! With time reversal reducing the mesh, `k` stands for `−k` too and the
//! occupation matrix is the real part of the sum above.
//!
//! # Self-consistency and forces
//!
//! The occupation matrices are mixed with the density
//! ([`crate::mixing`]) and their residual enters the convergence test. The
//! Harris–Foulkes energy subtracts `U tr[(½ − n_in) n_in]` from the band sum
//! and adds `E_U[n_in]`. The force is
//!
//! `F_a = −Σ w f 2 Re Σ_{mm'} V_{mm'} (∂_τ⟨φ_m|ψ⟩)* ⟨φ_{m'}|ψ⟩`,
//!
//! with `∂_τ⟨φ_m|ψ⟩ = Σ_G i (k+G) ⟨φ_m|k+G⟩ c_G`, exactly the derivative of
//! `E_U` at fixed wavefunctions. A shell with `U = 0` is tabulated but takes
//! no part in the cycle, so a run with every `U = 0` is the plain run.
//!
//! # Limits
//!
//! s and p shells only. The bundled H–Ar pseudopotentials have no d or f
//! orbital to test a d shell against, so `l ≥ 2` is refused rather than
//! shipped unverified; for the same reason nothing here has been compared
//! with a transition-metal oxide. No stress: a state with a nonzero `U` is
//! refused by [`crate::stress`]. No linear-response determination of `U`.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::element;
use rayon::prelude::*;

use crate::{
    basis::{invalid, unsupported},
    forces::require_converged,
    hamiltonian::KBlock,
    scf::Ground,
    system::System,
};
use qemicore_tensor::complex::Complex;

/// Largest number of distinct `(element, shell)` entries in one run.
pub const MAX_SHELLS: usize = 4;

/// Highest angular momentum of a Hubbard shell.
pub const MAX_L: usize = 1;

/// A Hubbard correction on one shell of one element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shell {
    /// Atomic number of the element.
    pub z: u32,
    /// Principal quantum number of the pseudo-atomic orbital (the `2` of `2P`).
    pub n: u32,
    /// Angular momentum of the shell.
    pub l: usize,
    /// Effective `U − J` in Hartree.
    pub u: f64,
}

/// A Hubbard shell on one atom of the cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteShell {
    /// Index of the atom.
    pub site: usize,
    /// Index of its species in the system.
    pub species: usize,
    /// Index of the pseudo-atomic orbital within the species.
    pub orbital: usize,
    /// Angular momentum.
    pub l: usize,
    /// Effective `U − J` in Hartree.
    pub u: f64,
    /// Occupation of the shell in the generating pseudo-atom, in electrons.
    pub atomic_occupation: f64,
}

/// Occupations of one shell on one atom.
#[derive(Debug, Clone, PartialEq)]
pub struct Occupation {
    /// The shell.
    pub shell: SiteShell,
    /// Occupation matrix of each spin channel, row-major `(2l+1)²`, per spin
    /// state (an unpolarised run has one channel that stands for both spins).
    pub matrices: Vec<Vec<f64>>,
    /// Trace of each spin channel's matrix.
    pub traces: Vec<f64>,
    /// This shell's part of `E_U` in Hartree, both spins included.
    pub energy: f64,
}

/// `(U/2) tr[n (1 − n)]` for one spin channel's row-major matrix.
#[must_use]
pub fn energy(u: f64, occupation: &[f64], size: usize) -> f64 {
    let mut trace = 0.0;
    let mut square = 0.0;
    for a in 0..size {
        trace += occupation[a * size + a];
        for b in 0..size {
            square += occupation[a * size + b] * occupation[b * size + a];
        }
    }
    0.5 * u * (trace - square)
}

/// `V_mm' = U (½ δ_mm' − n_m'm)`, the derivative of [`energy`] with respect to `n_mm'`.
#[must_use]
pub fn potential(u: f64, occupation: &[f64], size: usize) -> Vec<f64> {
    let mut out = vec![0.0; size * size];
    for a in 0..size {
        for b in 0..size {
            let delta = if a == b { 0.5 } else { 0.0 };
            out[a * size + b] = u * (delta - occupation[b * size + a]);
        }
    }
    out
}

/// `U tr[(½ − n) n]`: the band-energy double counting of one spin channel.
pub(crate) fn double_counting(u: f64, occupation: &[f64], size: usize) -> f64 {
    let v = potential(u, occupation, size);
    let mut total = 0.0;
    for a in 0..size {
        for b in 0..size {
            total += v[a * size + b] * occupation[b * size + a];
        }
    }
    total
}

/// Turn the requested shells into one entry per atom that carries them.
///
/// # Errors
/// Refuses a nonfinite `U`, `l` above [`MAX_L`], an element that is not in the
/// cell, a shell the element's pseudopotential has no orbital for, and the
/// same shell requested twice.
pub(crate) fn resolve(
    system: &System,
    shells: &[Option<Shell>; MAX_SHELLS],
) -> Result<Vec<SiteShell>> {
    let requested: Vec<Shell> = shells.iter().flatten().copied().collect();
    let mut kinds = Vec::with_capacity(requested.len());
    for (index, shell) in requested.iter().enumerate() {
        if !shell.u.is_finite() {
            return Err(invalid("pw.hubbard", "the Hubbard U must be finite"));
        }
        if shell.l > MAX_L {
            return Err(unsupported(
                format!("a Hubbard correction on a shell with l = {}", shell.l),
                "only s and p shells are implemented: the bundled H–Ar pseudopotentials carry no d or f orbital to validate a d or f shell against",
            ));
        }
        if requested[..index]
            .iter()
            .any(|other| (other.z, other.n, other.l) == (shell.z, shell.n, shell.l))
        {
            return Err(invalid(
                "pw.hubbard",
                "the same shell is given a Hubbard U twice",
            ));
        }
        let symbol = element::symbol(shell.z)?;
        let species = system
            .species
            .iter()
            .position(|s| s.symbol == symbol)
            .ok_or_else(|| {
                invalid(
                    "pw.hubbard",
                    format!("a Hubbard U is given for {symbol}, which is not in the cell"),
                )
            })?;
        let label = format!("{}{}", shell.n, ["S", "P"][shell.l]);
        let orbitals = system.species[species].orbitals();
        let orbital = orbitals
            .iter()
            .position(|o| o.l == shell.l && o.label.eq_ignore_ascii_case(&label))
            .ok_or_else(|| {
                invalid(
                    "pw.hubbard",
                    format!(
                        "the {symbol} pseudopotential has no {label} orbital; it has {}",
                        orbitals
                            .iter()
                            .map(|o| o.label.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
            })?;
        kinds.push((species, orbital, *shell, orbitals[orbital].occupation));
    }
    let mut out = Vec::new();
    for (site, entry) in system.sites.iter().enumerate() {
        for &(species, orbital, shell, atomic_occupation) in &kinds {
            if entry.species == species {
                out.push(SiteShell {
                    site,
                    species,
                    orbital,
                    l: shell.l,
                    u: shell.u,
                    atomic_occupation,
                });
            }
        }
    }
    Ok(out)
}

/// `Σ_b w_b Re[⟨φ_m|ψ_b⟩ ⟨ψ_b|φ_m'⟩]` for every Hubbard shell of the block.
pub(crate) fn accumulate(
    block: &KBlock,
    vectors: &[Vec<Complex>],
    weights: &[f64],
) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = block
        .hubbard_shells()
        .iter()
        .map(|range| vec![0.0; range.len() * range.len()])
        .collect();
    for (band, &weight) in vectors.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        let projections = block.project_hubbard(band);
        for (range, matrix) in block.hubbard_shells().iter().zip(&mut out) {
            let size = range.len();
            for a in 0..size {
                for b in 0..size {
                    matrix[a * size + b] += weight
                        * (projections[range.start + a] * projections[range.start + b].conj()).re;
                }
            }
        }
    }
    out
}

/// Occupation matrices of every spin channel, `[spin][shell]`, from the
/// stored bands of a ground state, by the same sum the cycle uses but without
/// symmetrisation.
fn project(ground: &Ground, shells: &[SiteShell]) -> Result<Vec<Vec<Vec<f64>>>> {
    let spins = ground.density.len();
    let degeneracy = if spins == 2 { 1.0 } else { 2.0 };
    let tasks: Vec<(usize, usize)> = (0..ground.kpoints.len())
        .flat_map(|k| (0..spins).map(move |s| (k, s)))
        .collect();
    let parts: Vec<Vec<Vec<f64>>> = tasks
        .par_iter()
        .map(|&(k, s)| {
            let weights: Vec<f64> = ground.weights[k][s]
                .iter()
                .map(|w| w / degeneracy)
                .collect();
            Ok(accumulate(ground.block(k), &ground.vectors[k][s], &weights))
        })
        .collect::<Result<_>>()?;
    let mut out: Vec<Vec<Vec<f64>>> = (0..spins)
        .map(|_| {
            shells
                .iter()
                .map(|s| vec![0.0; (2 * s.l + 1) * (2 * s.l + 1)])
                .collect()
        })
        .collect();
    for (&(_, s), part) in tasks.iter().zip(&parts) {
        if part.len() != shells.len() {
            return Err(invalid(
                "pw.hubbard",
                "the ground state was not computed with these Hubbard shells",
            ));
        }
        for (total, matrix) in out[s].iter_mut().zip(part) {
            for (t, m) in total.iter_mut().zip(matrix) {
                *t += m;
            }
        }
    }
    Ok(out)
}

/// The occupation matrices, traces and energies of the Hubbard shells of a
/// converged ground state, recomputed from its bands.
///
/// On a mesh reduced by the space group the matrices of the cycle are
/// symmetrised; this recomputation is symmetrised the same way.
///
/// # Errors
/// Refuses an unconverged ground state and one computed without Hubbard
/// shells; propagates cancellation.
pub fn run(ctx: &Ctx, ground: &Ground) -> Result<Vec<Occupation>> {
    ctx.check_cancelled()?;
    require_converged(ground, "Hubbard occupations")?;
    let shells: Vec<SiteShell> = ground.hubbard.iter().map(|o| o.shell).collect();
    if shells.is_empty() {
        return Err(invalid(
            "pw.hubbard",
            "the ground state has no Hubbard shell; set Settings::hubbard",
        ));
    }
    let mut matrices = project(ground, &shells)?;
    if let Some(reduction) = &ground.reduction {
        let keys: Vec<(usize, usize, usize)> = shells
            .iter()
            .map(|s| (s.site, s.species * 1_000 + s.orbital, s.l))
            .collect();
        for channel in &mut matrices {
            *channel = reduction.symmetrise_shells(&keys, channel)?;
        }
    }
    Ok(tabulate(&shells, &matrices))
}

/// Gather `[spin][shell]` matrices into one record per shell.
pub(crate) fn tabulate(shells: &[SiteShell], matrices: &[Vec<Vec<f64>>]) -> Vec<Occupation> {
    let degeneracy = if matrices.len() == 2 { 1.0 } else { 2.0 };
    shells
        .iter()
        .enumerate()
        .map(|(index, &shell)| {
            let size = 2 * shell.l + 1;
            let per_spin: Vec<Vec<f64>> = matrices.iter().map(|m| m[index].clone()).collect();
            Occupation {
                shell,
                traces: per_spin
                    .iter()
                    .map(|m| (0..size).map(|a| m[a * size + a]).sum())
                    .collect(),
                energy: per_spin
                    .iter()
                    .map(|m| degeneracy * energy(shell.u, m, size))
                    .sum(),
                matrices: per_spin,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;

    /// A full shell and an empty shell cost nothing; the potential is `∓U/2`
    /// on them; a half-filled orbital costs `U/8` and feels no potential.
    #[test]
    fn integer_occupations_cost_nothing_and_shift_levels_by_half_u() {
        let u = 0.3;
        let full = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let empty = [0.0; 9];
        assert_eq!(energy(u, &full, 3), 0.0);
        assert_eq!(energy(u, &empty, 3), 0.0);
        let down = potential(u, &full, 3);
        let up = potential(u, &empty, 3);
        for a in 0..3 {
            for b in 0..3 {
                let expected = if a == b { 0.5 * u } else { 0.0 };
                assert_eq!(down[a * 3 + b], -expected);
                assert_eq!(up[a * 3 + b], expected);
            }
        }
        assert!((energy(u, &[0.5], 1) - u / 8.0).abs() < 1e-16);
        assert_eq!(potential(u, &[0.5], 1), vec![0.0]);
        assert!((double_counting(u, &full, 3) + 1.5 * u).abs() < 1e-15);
    }

    /// The potential is the derivative of the energy with respect to every
    /// element of a general symmetric occupation matrix, and the energy is
    /// invariant under a rotation of the orbitals.
    #[test]
    fn the_potential_is_the_derivative_of_the_energy_and_the_energy_is_rotationally_invariant() {
        let u = 0.21;
        let n = [0.62, 0.11, -0.07, 0.11, 0.35, 0.04, -0.07, 0.04, 0.88];
        let v = potential(u, &n, 3);
        for a in 0..3 {
            for b in 0..3 {
                let h = 1e-6;
                let mut plus = n;
                let mut minus = n;
                plus[a * 3 + b] += h;
                minus[a * 3 + b] -= h;
                let numeric = (energy(u, &plus, 3) - energy(u, &minus, 3)) / (2.0 * h);
                assert!((numeric - v[a * 3 + b]).abs() < 1e-10, "{a}{b}");
            }
        }
        // Rotate by an angle about z and then about x.
        let (s, c) = 0.7_f64.sin_cos();
        let (t, d) = 1.9_f64.sin_cos();
        let about_z = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let about_x = [[1.0, 0.0, 0.0], [0.0, d, -t], [0.0, t, d]];
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| about_x[i][k] * about_z[k][j]).sum();
            }
        }
        let mut rotated = [0.0; 9];
        for a in 0..3 {
            for b in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        rotated[a * 3 + b] += r[a][i] * n[i * 3 + j] * r[b][j];
                    }
                }
            }
        }
        assert!((energy(u, &rotated, 3) - energy(u, &n, 3)).abs() < 1e-15);
    }
}
