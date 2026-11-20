//! Hellmann–Feynman forces of a converged plane-wave ground state.
//!
//! A plane-wave basis does not move with the atoms, so the force on atom `a`
//! is the explicit derivative of the energy with respect to its position at
//! fixed wavefunctions, with four parts:
//!
//! - **local**: `F_a = Σ_G i G ṽ_a(|G|) exp(−i G·τ_a) ρ(G)*`, the derivative
//!   of `∫V_ion ρ`;
//! - **core correction**: the same sum with `ṽ_a → ρ̃_core,a` and
//!   `ρ → V_xc` (the spin average of the exchange–correlation potential),
//!   because the model core density moves with the atom inside `E_xc`; for a
//!   functional of the kinetic-energy density with the von Weizsäcker core
//!   model ([`crate::kinetic`]), the same sum once more with
//!   `ρ̃_core,a → t̃_core,a` and `V_xc → v_τ` (its spin average);
//! - **nonlocal**: `−Σ w f 2 Re Σ_{pq} D_pq (∂_τ⟨p|ψ⟩)* ⟨q|ψ⟩` with
//!   `∂_τ⟨p|ψ⟩ = Σ_G i (k+G) ⟨p|k+G⟩ c_G`;
//! - **ion–ion**: the Ewald forces of the valence charges;
//! - **Hubbard** (DFT+U): the nonlocal expression with the atomic-orbital
//!   columns in place of the projectors and `U(½ − n)` in place of `D`
//!   ([`crate::hubbard`]);
//! - **dipole** (corrected slabs): `−(4πM/Ω) Z_a n̂`, the uniform field of the
//!   sawtooth acting on the ion ([`crate::dipole`]).
//!
//! The term `−½ ∇·(v_τ ∇ψ)` of a functional of the kinetic-energy density adds
//! no force of its own: the valence `τ` depends on the positions only through
//! the wavefunctions, and the energy is stationary in those.
//!
//! Nor does the exact exchange of a hybrid: its kernel depends on the cell
//! and the mesh only, so the energy depends on the positions through the
//! orbitals alone ([`crate::exchange`], "Forces"). The force of a hybrid
//! ground state is the sum above, evaluated on its orbitals and density, with
//! the core-correction term taken against the potential of the semilocal
//! part of the functional. The outer cycle's orbitals minimise the energy
//! with the operator of the previous ones, so the force is first order in
//! the outer cycle's residual: a hybrid that is to be differentiated wants a
//! tight [`crate::exchange::Controls::tolerance`].
//!
//! Each is the exact derivative of the corresponding term of the energy that
//! [`crate::scf`] evaluates, so the total agrees with a finite difference of
//! that energy to the convergence of the wavefunctions. With smearing it is the
//! derivative of the *free* energy. The forces need not sum to zero exactly:
//! the exchange–correlation energy is evaluated on a real-space grid, which is
//! not translation invariant, and the residual net force measures that.
//!
//! On a mesh reduced by the space group ([`crate::symmetry`]) the sums over
//! the irreducible k points are not symmetric by themselves; every part is
//! then averaged over the group. With time-reversal reduction nothing is
//! symmetrised.
//!
//! # Spinor bands
//!
//! [`run_noncollinear`] takes a non-collinear ground state
//! ([`crate::noncollinear`]), with or without spin–orbit coupling: the same
//! local, core, nonlocal and Ewald parts, the nonlocal one summed over both
//! components of every spinor with the `L·σ` couplings of fully relativistic
//! projectors, and the core one against the scalar potential of the local
//! spin frame.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    basis::invalid,
    hamiltonian::ProjectorColumn,
    kinetic::CoreKinetic,
    scf::{Ground, total_density},
    system::{NO_SHELL, System, phase},
};

/// Forces in Hartree/Bohr, in site order, with their decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct Forces {
    /// Total force on each atom.
    pub total: Vec<[f64; 3]>,
    /// Local pseudopotential part.
    pub local: Vec<[f64; 3]>,
    /// Nonlocal pseudopotential part.
    pub nonlocal: Vec<[f64; 3]>,
    /// Nonlinear-core-correction part.
    pub core: Vec<[f64; 3]>,
    /// Ion–ion Ewald part.
    pub ewald: Vec<[f64; 3]>,
    /// Hubbard part; zero without DFT+U.
    pub hubbard: Vec<[f64; 3]>,
    /// Dipole-correction part of a slab; zero otherwise.
    pub dipole: Vec<[f64; 3]>,
    /// Continuum-solvent part: the reaction field on the Gaussian ionic
    /// charges ([`crate::solvation`]); zero in vacuum.
    pub solvation: Vec<[f64; 3]>,
    /// Sum of the total forces over atoms.
    pub net: [f64; 3],
}

pub(crate) fn require_converged(ground: &Ground, what: &str) -> Result<()> {
    if ground.converged {
        Ok(())
    } else {
        Err(invalid(
            "pw.ground",
            format!(
                "{what} need a converged ground state; this one stopped at its iteration limit"
            ),
        ))
    }
}

/// `Σ_G i G f̃_a(|G|) exp(−i G·τ_a) field(G)*` for every atom, with `f̃` taken
/// from `tables[species][shell]`.
fn structure_forces(system: &System, tables: &[Vec<f64>], field: &[[f64; 2]]) -> Vec<[f64; 3]> {
    let grid = &system.grid;
    system
        .sites
        .par_iter()
        .map(|site| {
            let mut force = [0.0; 3];
            for (index, value) in field.iter().enumerate() {
                let shell = system.shell_of[index];
                if shell == NO_SHELL || shell == 0 {
                    continue;
                }
                let n = grid.frequency()[index];
                let (s, c) = phase(n, site.fractional).sin_cos();
                let weight = tables[site.species][shell as usize] * (value[0] * s + value[1] * c);
                let g = system.cell.reciprocal(n.map(f64::from));
                for axis in 0..3 {
                    force[axis] += g[axis] * weight;
                }
            }
            force
        })
        .collect()
}

/// Add to `force` the contribution of one separable column: minus the
/// derivative of `weight · 2 Re[⟨column|ψ⟩* coupled]` with respect to the
/// position of the column's atom, where `coupled` is the sum of the coupling
/// matrix times the projections it multiplies.
fn separable(
    force: &mut [f64; 3],
    column: &ProjectorColumn,
    band: &[Complex],
    q: &[[f64; 3]],
    coupled: Complex,
    weight: f64,
) {
    if coupled.re == 0.0 && coupled.im == 0.0 {
        return;
    }
    // ∂_τ⟨p|ψ⟩ = Σ_G i q conj(P) c.
    let mut derivative = [Complex::ZERO; 3];
    for ((value, c), q) in column.values.iter().zip(band).zip(q) {
        let term = value.conj() * *c;
        for axis in 0..3 {
            derivative[axis] += term.scale(q[axis]);
        }
    }
    for axis in 0..3 {
        // d/dτ of the energy is 2 Re[(i·derivative)* coupled].
        let slope = 2.0 * ((Complex::I * derivative[axis]).conj() * coupled).re;
        force[axis] -= weight * slope;
    }
}

/// Forces of a converged ground state.
///
/// # Errors
/// Refuses an unconverged ground state; propagates transform memory errors and
/// cancellation.
#[allow(clippy::too_many_lines)] // The six parts of the force in the order the module documents them.
pub fn run(ctx: &Ctx, ground: &Ground) -> Result<Forces> {
    ctx.check_cancelled()?;
    require_converged(ground, "forces")?;
    let system = &ground.system;
    let grid = &system.grid;
    let atoms = system.sites.len();
    let density = grid.to_reciprocal(ctx, &total_density(&ground.density))?;
    let local = structure_forces(system, &system.local_table, &density);
    let core = if system.core.is_some() {
        let spins = ground.xc_potential.len() as f64;
        let average: Vec<f64> = (0..grid.len())
            .map(|j| ground.xc_potential.iter().map(|v| v[j]).sum::<f64>() / spins)
            .collect();
        let potential = grid.to_reciprocal(ctx, &average)?;
        let mut core = structure_forces(system, &system.core_table, &potential);
        // The modelled core kinetic-energy density moves with the atom too,
        // inside the same energy, against the spin average of v_τ.
        if let Some(kinetic) = &ground.kinetic_potential
            && ground.settings.core_kinetic == Some(CoreKinetic::Weizsaecker)
        {
            let spins = kinetic.len() as f64;
            let average: Vec<f64> = (0..grid.len())
                .map(|j| kinetic.iter().map(|v| v[j]).sum::<f64>() / spins)
                .collect();
            let potential = grid.to_reciprocal(ctx, &average)?;
            let part = structure_forces(system, &system.core_kinetic_table, &potential);
            for (total, f) in core.iter_mut().zip(&part) {
                for axis in 0..3 {
                    total[axis] += f[axis];
                }
            }
        }
        core
    } else {
        vec![[0.0; 3]; atoms]
    };
    ctx.check_cancelled()?;
    let tasks: Vec<(usize, usize)> = (0..ground.blocks.len())
        .flat_map(|k| (0..ground.vectors[k].len()).map(move |s| (k, s)))
        .collect();
    let parts: Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = tasks
        .par_iter()
        .map(|&(k, s)| {
            let block = &ground.blocks[k];
            let q = block.sphere().q();
            let mut force = vec![[0.0; 3]; atoms];
            let mut hubbard = vec![[0.0; 3]; atoms];
            for (band, &weight) in ground.vectors[k][s].iter().zip(&ground.weights[k][s]) {
                if weight == 0.0 {
                    continue;
                }
                let projections = block.project(band);
                for (p, column) in block.projectors().iter().enumerate() {
                    let mut coupled = Complex::ZERO;
                    for &(other, d) in block.coupling(p) {
                        coupled += projections[other].scale(d);
                    }
                    separable(&mut force[column.site], column, band, q, coupled, weight);
                }
                if let Some(potential) = &ground.hubbard_potential {
                    let projections = block.project_hubbard(band);
                    for (range, matrix) in block.hubbard_shells().iter().zip(&potential[s]) {
                        let size = range.len();
                        for m in 0..size {
                            let mut coupled = Complex::ZERO;
                            for other in 0..size {
                                coupled += projections[range.start + other]
                                    .scale(matrix[m * size + other]);
                            }
                            let column = &block.hubbard_columns()[range.start + m];
                            separable(&mut hubbard[column.site], column, band, q, coupled, weight);
                        }
                    }
                }
            }
            (force, hubbard)
        })
        .collect();
    let mut nonlocal = vec![[0.0; 3]; atoms];
    let mut hubbard = vec![[0.0; 3]; atoms];
    for (part, hubbard_part) in &parts {
        for (total, f) in nonlocal.iter_mut().zip(part) {
            for axis in 0..3 {
                total[axis] += f[axis];
            }
        }
        for (total, f) in hubbard.iter_mut().zip(hubbard_part) {
            for axis in 0..3 {
                total[axis] += f[axis];
            }
        }
    }
    // The uniform field of the sawtooth on each ion.
    let dipole: Vec<[f64; 3]> = match (&system.slab, ground.dipole) {
        (Some(slab), Some(moment)) if ground.settings.dipole_correction => {
            let (_, field) = crate::dipole::energy_and_field(system.cell.volume(), moment);
            system
                .sites
                .iter()
                .map(|site| {
                    let charge = system.species[site.species].z_valence;
                    slab.normal.map(|x| field * charge * x)
                })
                .collect()
        }
        _ => vec![[0.0; 3]; atoms],
    };
    let ewald = system.ions.forces.clone();
    let solvation = crate::solvation::forces(ctx, ground)?;
    let symmetric = |part: Vec<[f64; 3]>| match &ground.reduction {
        Some(reduction) => reduction.symmetrise_forces(&part),
        None => part,
    };
    let (local, core, nonlocal, ewald, hubbard, dipole) = (
        symmetric(local),
        symmetric(core),
        symmetric(nonlocal),
        symmetric(ewald),
        symmetric(hubbard),
        symmetric(dipole),
    );
    let solvation = symmetric(solvation);
    let mut net = [0.0; 3];
    let total: Vec<[f64; 3]> = (0..atoms)
        .map(|a| {
            let force: [f64; 3] = std::array::from_fn(|x| {
                (((local[a][x] + core[a][x]) + nonlocal[a][x]) + ewald[a][x])
                    + (hubbard[a][x] + dipole[a][x])
            });
            let force: [f64; 3] = std::array::from_fn(|x| force[x] + solvation[a][x]);
            for axis in 0..3 {
                net[axis] += force[axis];
            }
            force
        })
        .collect();
    Ok(Forces {
        total,
        local,
        nonlocal,
        core,
        ewald,
        hubbard,
        dipole,
        solvation,
        net,
    })
}

/// Forces of a converged non-collinear ground state
/// ([`crate::noncollinear`]), with or without spin–orbit coupling.
///
/// The parts are those of [`run`] for spinor bands:
///
/// - **local**: from the total charge `n`; the magnetisation does not see the
///   ionic potential;
/// - **core correction**: the model core density enters the local-frame
///   evaluation as half to each spin, so it moves against the scalar
///   exchange–correlation potential `(v↑ + v↓)/2` of the local frame
///   ([`crate::noncollinear::frame`]);
/// - **nonlocal**: both components of every spinor through the projector
///   columns, `−Σ w f Σ_σ 2 Re Σ_p (∂_τ⟨p|ψ_σ⟩)* c_σp` with `c_σp` the
///   column's coefficient in `V_nl ψ` — with spin–orbit coupling the
///   spin-independent part of the `j`-dependent operator and its `L·σ` part
///   together ([`crate::noncollinear::orbit`]), whose couplings are fixed
///   numbers between columns of one atom and so carry no derivative of their
///   own;
/// - **ion–ion**: the Ewald forces.
///
/// The field `B` adds no term: it depends on the positions only through the
/// density and the magnetisation, and the energy is stationary in the
/// spinors. The Hubbard and dipole parts are zero (a non-collinear run
/// refuses both). Nothing is symmetrised: a non-collinear run uses the full
/// mesh. As for [`run`], the total is the derivative of the energy the cycle
/// computes (the free energy under smearing) to the convergence of the
/// spinors.
///
/// # Errors
/// Refuses an unconverged ground state; propagates transform memory errors and
/// cancellation.
pub fn run_noncollinear(ctx: &Ctx, ground: &crate::noncollinear::Ground) -> Result<Forces> {
    ctx.check_cancelled()?;
    if !ground.converged {
        return Err(invalid(
            "pw.ground",
            "forces need a converged ground state; this one stopped at its iteration limit",
        ));
    }
    let system = &ground.system;
    let grid = &system.grid;
    let atoms = system.sites.len();
    let density = grid.to_reciprocal(ctx, &ground.density)?;
    let local = structure_forces(system, &system.local_table, &density);
    let core = if system.core.is_some() {
        let potential = grid.to_reciprocal(ctx, &ground.xc_potential)?;
        structure_forces(system, &system.core_table, &potential)
    } else {
        vec![[0.0; 3]; atoms]
    };
    ctx.check_cancelled()?;
    let orbit = ground.orbit.as_ref();
    let parts: Vec<Vec<[f64; 3]>> = ground
        .blocks
        .par_iter()
        .enumerate()
        .map(|(k, block)| {
            let point = &ground.kpoints[k];
            let size = block.sphere().len();
            let q = block.sphere().q();
            let mut force = vec![[0.0; 3]; atoms];
            for (band, occupation) in ground.vectors[k].iter().zip(&point.occupations[0]) {
                let weight = point.weight * occupation;
                if weight == 0.0 {
                    continue;
                }
                let (up, down) = band.split_at(size);
                let coefficients =
                    crate::noncollinear::spinor::nonlocal_coefficients(block, orbit, up, down);
                for (component, coupled) in [up, down].into_iter().zip(&coefficients) {
                    for (column, &c) in block.projectors().iter().zip(coupled) {
                        separable(&mut force[column.site], column, component, q, c, weight);
                    }
                }
            }
            force
        })
        .collect();
    let mut nonlocal = vec![[0.0; 3]; atoms];
    for part in &parts {
        for (total, f) in nonlocal.iter_mut().zip(part) {
            for axis in 0..3 {
                total[axis] += f[axis];
            }
        }
    }
    let ewald = system.ions.forces.clone();
    let mut net = [0.0; 3];
    let total: Vec<[f64; 3]> = (0..atoms)
        .map(|a| {
            let force: [f64; 3] = std::array::from_fn(|x| {
                ((local[a][x] + core[a][x]) + nonlocal[a][x]) + ewald[a][x]
            });
            for axis in 0..3 {
                net[axis] += force[axis];
            }
            force
        })
        .collect();
    Ok(Forces {
        total,
        local,
        nonlocal,
        core,
        ewald,
        hubbard: vec![[0.0; 3]; atoms],
        dipole: vec![[0.0; 3]; atoms],
        solvation: vec![[0.0; 3]; atoms],
        net,
    })
}
