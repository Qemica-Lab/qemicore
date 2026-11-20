//! The stress tensor of a converged plane-wave ground state.
//!
//! `σ_αβ = (1/Ω) dE/dε_αβ` for a homogeneous strain `r → (1 + ε) r` at fixed
//! fractional atomic positions, fixed plane-wave coefficients and a **fixed set
//! of integer reciprocal vectors** (Nielsen and Martin). Reciprocal vectors
//! transform as `G → (1 − ε) G`, the volume as `Ω → (1 + tr ε) Ω`, and Fourier
//! components of densities as `ρ(G) → (1 − tr ε) ρ(G)`. Term by term:
//!
//! - **kinetic**: `−(1/Ω) Σ w f Σ_G (k+G)_α (k+G)_β |c_G|²`;
//! - **Hartree**: `(1/Ω)[−δ_αβ E_H + 4πΩ Σ_{G≠0} |ρ(G)|² G_α G_β / G⁴]`;
//! - **local**: `(1/Ω)[−δ_αβ E_loc − Σ_{G≠0} Re{ρ(G)* Σ_a e^{−iG·τ_a} ṽ_a'(|G|)} G_α G_β/|G|]`,
//!   where `E_loc` includes the `G = 0` term;
//! - **exchange–correlation**: `(1/Ω) δ_αβ [E_xc − ∫v_xc (ρ + ρ_core)]`, plus
//!   the gradient-direction term `−(1/N) Σ_j Σ_s h_s,α ∂_β ρ_s` of a
//!   gradient-corrected functional, plus the core form-factor term
//!   `−(1/Ω) Σ_{G≠0} Re{V_xc(G)* Σ_a e^{−iG·τ_a} ρ̃_core,a'(|G|)} G_α G_β/|G|`;
//! - **kinetic-energy density** (a functional that reads `τ`, counted with
//!   exchange–correlation): at fixed coefficients
//!   `∂τ/∂ε_αβ = −δ_αβ τ − Σ w f Re[∂_αψ* ∂_βψ]`, the first part from the
//!   `1/Ω` of `|ψ|²` and the second from `(k+G) → (1 − ε)(k+G)` in the
//!   gradient, so the tensor gains
//!   `−(1/Ω) δ_αβ ∫v_τ τ − (1/Ω) ∫v_τ Σ w f Re[∂_αψ* ∂_βψ]`; the modelled core
//!   kinetic-energy density ([`crate::kinetic`]), when used, is treated as the
//!   core density is, with `v_τ` for `V_xc` and `t̃_core,a'` for `ρ̃_core,a'`;
//! - **nonlocal**: `(1/Ω) Σ w f 2 Re Σ_{pq} D_pq (∂_ε⟨p|ψ⟩)* ⟨q|ψ⟩` with
//!   `∂_ε_αβ ⟨k+G|p⟩ = −½ δ_αβ ⟨k+G|p⟩ − (4π/√Ω)(−i)^l e^{−i(k+G)·τ} ∂_α[R_lm g](k+G) (k+G)_β`;
//! - **ion–ion**: the Ewald stress;
//! - **exact exchange** (a hybrid): `α (1/Ω) ∂E_x/∂ε`, from the pair
//!   densities of the occupied states, with the Spencer–Alavi radius following
//!   the volume ([`crate::exchange`], "Strain"); the exchange–correlation term
//!   is then that of the semilocal part of the functional.
//!
//! # What this is the derivative of
//!
//! The energy at a fixed integer basis: the same plane waves and the same grid
//! before and after the strain, which is what [`crate::scf::Settings`]'s
//! `reference_lattice` reproduces in a finite-difference check. It is *not* the
//! derivative of the energy at fixed kinetic cutoff, where plane waves enter
//! and leave the sphere as the cell deforms; the difference is the Pulay
//! stress, which vanishes only as the basis converges. No Pulay correction is
//! applied or estimated here. With smearing this is the derivative of the free
//! energy. On a mesh reduced by the space group every part of the tensor is
//! averaged over the group ([`crate::symmetry`]); otherwise it is returned as
//! computed.
//!
//! # Spinor bands
//!
//! [`run_noncollinear`] takes a non-collinear ground state
//! ([`crate::noncollinear`]), with or without spin–orbit coupling: the
//! kinetic and nonlocal parts sum both components of every spinor (the
//! `L·σ` couplings of fully relativistic projectors strained through their
//! columns), and the exchange–correlation part is the one above taken of the
//! local-frame spin densities `(n ± s)/2`, which is the energy the
//! non-collinear cycle computes.
//!
//! # What is refused
//!
//! A functional other than the one a hybrid ground state was computed with
//! (the semilocal part is re-evaluated from it, and the fraction and
//! screening must match). A slab: the Ewald sum of `qemicore_pbc` has no
//! cell derivative for an open direction, the dipole term is not
//! differentiated here, and a strain along the vacuum is not a physical
//! deformation. A state with a nonzero Hubbard
//! `U`: the strain derivative of the atomic-orbital projectors is not
//! implemented.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::functional::Functional;
use qemicore_tensor::{complex::Complex, reduce};
use rayon::prelude::*;

use crate::{
    basis::{dot, unsupported},
    forces::require_converged,
    hamiltonian::KBlock,
    kinetic,
    scf::{Ground, total_density},
    species::solid_harmonics,
    system::{NO_SHELL, System, phase},
    xc,
};

type Tensor = [[f64; 3]; 3];

/// Stress in Hartree/Bohr³ with its decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stress {
    /// Total stress tensor.
    pub total: Tensor,
    /// Kinetic part.
    pub kinetic: Tensor,
    /// Hartree part.
    pub hartree: Tensor,
    /// Exchange–correlation part, including the core-correction term.
    pub xc: Tensor,
    /// Local pseudopotential part.
    pub local: Tensor,
    /// Nonlocal pseudopotential part.
    pub nonlocal: Tensor,
    /// Ion–ion Ewald part.
    pub ewald: Tensor,
    /// Exact-exchange part of a hybrid, `α (1/Ω) ∂E_x/∂ε`; zero for every
    /// other functional. `xc` then holds the semilocal part only.
    pub exact_exchange: Tensor,
    /// Continuum-solvent part ([`crate::solvation`]); zero in vacuum.
    pub solvation: Tensor,
    /// Pressure `−tr σ / 3`.
    pub pressure: f64,
}

/// `−(1/Ω) Σ_{G≠0} Re{field(G)* Σ_a e^{−iG·τ_a} table_a(|G|)} G_α G_β/|G|`.
fn form_factor_stress(system: &System, tables: &[Vec<f64>], field: &[[f64; 2]]) -> Tensor {
    let grid = &system.grid;
    let mut tensor = [[0.0; 3]; 3];
    for (index, value) in field.iter().enumerate() {
        let shell = system.shell_of[index];
        if shell == NO_SHELL || shell == 0 {
            continue;
        }
        let n = grid.frequency()[index];
        let mut sum = 0.0;
        for site in &system.sites {
            let (s, c) = phase(n, site.fractional).sin_cos();
            // Re{conj(field) e^{−iθ}} = Re(field) cos θ − Im(field) sin θ.
            sum += tables[site.species][shell as usize] * (value[0] * c - value[1] * s);
        }
        let g = system.cell.reciprocal(n.map(f64::from));
        let scale = -sum / (system.shells[shell as usize] * system.cell.volume());
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b] += scale * g[a] * g[b];
            }
        }
    }
    tensor
}

/// The Hartree part `(1/Ω)·4πΩ Σ_{G≠0} |ρ(G)|² G_α G_β / G⁴` without its
/// volume term, and the Hartree energy that term needs.
fn hartree_stress(system: &System, density: &[[f64; 2]]) -> (Tensor, f64) {
    let grid = &system.grid;
    let volume = system.cell.volume();
    let mut hartree = [[0.0; 3]; 3];
    let mut hartree_energy = 0.0;
    for (index, z) in density.iter().enumerate() {
        let g2 = grid.g2()[index];
        if g2 == 0.0 {
            continue;
        }
        let power = z[0] * z[0] + z[1] * z[1];
        hartree_energy += 2.0 * std::f64::consts::PI * volume * power / g2;
        let g = system
            .cell
            .reciprocal(grid.frequency()[index].map(f64::from));
        let scale = 4.0 * std::f64::consts::PI * power / (g2 * g2);
        for a in 0..3 {
            for b in 0..3 {
                hartree[a][b] += scale * g[a] * g[b];
            }
        }
    }
    (hartree, hartree_energy)
}

/// `form(species, |G|)` on every shell but `G = 0`, per species: the radial
/// slopes the form-factor terms need.
fn derivative_table(
    system: &System,
    form: &(dyn Fn(&crate::species::Species, f64) -> f64 + Sync),
) -> Vec<Vec<f64>> {
    system
        .species
        .iter()
        .map(|s| {
            system
                .shells
                .par_iter()
                .map(|&g| if g == 0.0 { 0.0 } else { form(s, g) })
                .collect()
        })
        .collect()
}

/// Strain derivatives `∂_ε_αβ ⟨k+G|p⟩` of every projector column.
fn strained_projectors(system: &System, block: &KBlock) -> Vec<[[Vec<Complex>; 3]; 3]> {
    let sphere = block.sphere();
    let prefactor = 4.0 * std::f64::consts::PI / system.cell.volume().sqrt();
    let lengths: Vec<f64> = sphere.q().iter().map(|&q| dot(q, q).sqrt()).collect();
    // Radial factor and slope once per species channel; every atom of the
    // species and every m reuse them.
    let radial: Vec<Vec<Vec<(f64, f64)>>> = system
        .species
        .iter()
        .map(|kind| {
            (0..kind.projectors().len())
                .map(|channel| {
                    lengths
                        .par_iter()
                        .map(|&q| {
                            (
                                kind.projector_form(channel, q),
                                kind.projector_form_derivative(channel, q),
                            )
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    block
        .projectors()
        .par_iter()
        .map(|column| {
            let site = system.sites[column.site];
            let turn = match column.l % 4 {
                0 => Complex::ONE,
                1 => Complex::new(0.0, -1.0),
                2 => Complex::new(-1.0, 0.0),
                _ => Complex::I,
            };
            let mut out: [[Vec<Complex>; 3]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(sphere.len())));
            for (g, (&q, n)) in sphere.q().iter().zip(sphere.modes()).enumerate() {
                let length = lengths[g];
                let (radial, slope) = radial[site.species][column.channel][g];
                let (value, gradient) = solid_harmonics(column.l, q)[column.m];
                let angle = std::f64::consts::TAU
                    * (0..3)
                        .map(|a| (f64::from(n[a]) + sphere.k()[a]) * site.fractional[a])
                        .sum::<f64>();
                let phase = Complex::new(angle.cos(), -angle.sin()) * turn;
                for a in 0..3 {
                    // ∂_α [R_lm g]; the radial part has no direction at q = 0,
                    // where its slope vanishes.
                    let along = if length > 0.0 {
                        slope * q[a] / length
                    } else {
                        0.0
                    };
                    let derivative = gradient[a] * radial + value * along;
                    for b in 0..3 {
                        let mut entry = phase.scale(-prefactor * derivative * q[b]);
                        if a == b {
                            entry += column.values[g].scale(-0.5);
                        }
                        out[a][b].push(entry);
                    }
                }
            }
            out
        })
        .collect()
}

fn kinetic_and_nonlocal(
    system: &System,
    block: &KBlock,
    vectors: &[Vec<Complex>],
    weights: &[f64],
) -> (Tensor, Tensor) {
    let strained = strained_projectors(system, block);
    let sphere = block.sphere();
    let mut kinetic = [[0.0; 3]; 3];
    let mut nonlocal = [[0.0; 3]; 3];
    for (band, &weight) in vectors.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        for (c, q) in band.iter().zip(sphere.q()) {
            let density = weight * c.norm_sqr();
            for a in 0..3 {
                for b in 0..3 {
                    kinetic[a][b] -= density * q[a] * q[b];
                }
            }
        }
        let projections = block.project(band);
        for (p, columns) in strained.iter().enumerate() {
            let mut coupled = Complex::ZERO;
            for &(other, d) in block.coupling(p) {
                coupled += projections[other].scale(d);
            }
            if coupled.re == 0.0 && coupled.im == 0.0 {
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut derivative = Complex::ZERO;
                    for (value, c) in columns[a][b].iter().zip(band) {
                        derivative += value.conj() * *c;
                    }
                    nonlocal[a][b] += 2.0 * weight * (derivative.conj() * coupled).re;
                }
            }
        }
    }
    (kinetic, nonlocal)
}

/// The hybrid of a hybrid ground state, once `functional` is shown to be the
/// one it was computed with: the semilocal part is re-evaluated from it and
/// the exact-exchange fraction and screening must match the run's.
fn same_hybrid<'a>(
    functional: &dyn Functional,
    ground: &'a Ground,
) -> Result<Option<&'a crate::exchange::Report>> {
    let Some(report) = &ground.exchange else {
        return Ok(None);
    };
    let matches = crate::exchange::check(functional)?.is_some_and(|hybrid| {
        // The same functional gives the same bits.
        hybrid.fraction.to_bits() == report.fraction.to_bits()
            && match report.kernel {
                crate::exchange::Kernel::Truncated { .. } => hybrid.omega.is_none(),
                crate::exchange::Kernel::Screened { omega } => {
                    hybrid.omega.map(f64::to_bits) == Some(omega.to_bits())
                }
            }
    });
    if matches {
        Ok(Some(report))
    } else {
        Err(crate::basis::invalid(
            "pw.functional",
            format!(
                "the stress of a hybrid ground state needs the functional it was computed with; {} does not carry its exact-exchange fraction {} and kernel",
                functional.name(),
                report.fraction
            ),
        ))
    }
}

/// Stress tensor of a converged ground state, with the functional it was
/// computed with (needed again for the gradient-direction term).
///
/// # Errors
/// Refuses an unconverged ground state, a functional with exact exchange for
/// a semilocal ground state or one that is not the hybrid of a hybrid
/// ground state, a slab and a state with a nonzero Hubbard `U`; propagates
/// transform memory errors and cancellation.
#[allow(clippy::too_many_lines)] // The seven terms of the tensor in the order the module documents them.
pub fn run(ctx: &Ctx, functional: &dyn Functional, ground: &Ground) -> Result<Stress> {
    ctx.check_cancelled()?;
    require_converged(ground, "stresses")?;
    let hybrid = same_hybrid(functional, ground)?;
    let system = &ground.system;
    if system.slab.is_some() {
        return Err(unsupported(
            "the stress tensor of a slab",
            "no cell derivative exists for a cell with an open direction; relax the in-plane lattice with a bulk calculation or by finite differences of the energy",
        ));
    }
    if ground.hubbard_potential.is_some() {
        return Err(unsupported(
            "the stress tensor with a nonzero Hubbard U",
            "the strain derivative of the atomic-orbital projectors is not implemented; forces are available",
        ));
    }
    let grid = &system.grid;
    let volume = system.cell.volume();
    let n = grid.len();
    let element = volume / n as f64;
    let total = total_density(&ground.density);
    let density = grid.to_reciprocal(ctx, &total)?;

    let (mut hartree, hartree_energy) = hartree_stress(system, &density);
    ctx.check_cancelled()?;

    // Local pseudopotential.
    let local_slopes = derivative_table(system, &|s, g| s.local_form_derivative(g));
    let mut local = form_factor_stress(system, &local_slopes, &density);
    let local_energy = element * reduce::dot(&system.local, &total);

    // Exchange–correlation.
    let meta = ground.kinetic_potential.is_some();
    let core_kinetic = crate::scf::core_kinetic(system, ground.settings.core_kinetic);
    let evaluated = if meta {
        xc::evaluate_kinetic(
            ctx,
            functional,
            &system.cell,
            grid,
            &ground.density,
            &ground.kinetic_density,
            system.core.as_deref(),
            core_kinetic,
        )?
    } else if hybrid.is_some() {
        // The grid holds the semilocal part; exact exchange is added below.
        xc::evaluate_part(
            ctx,
            functional,
            &system.cell,
            grid,
            &ground.density,
            system.core.as_deref(),
        )?
    } else {
        xc::evaluate(
            ctx,
            functional,
            &system.cell,
            grid,
            &ground.density,
            system.core.as_deref(),
        )?
    };
    let spins = evaluated.potential.len();
    let mut potential_density = 0.0;
    for (v, rho) in evaluated.potential.iter().zip(&ground.density) {
        potential_density += element * reduce::dot(v, rho);
        if let Some(core) = &system.core {
            potential_density += element * reduce::dot(v, core) / spins as f64;
        }
    }
    let mut exchange = evaluated.gradient_stress;
    if system.core.is_some() {
        let average: Vec<f64> = (0..n)
            .map(|j| evaluated.potential.iter().map(|v| v[j]).sum::<f64>() / spins as f64)
            .collect();
        let potential = grid.to_reciprocal(ctx, &average)?;
        let core_slopes = derivative_table(system, &|s, g| s.core_form_derivative(g));
        let core = form_factor_stress(system, &core_slopes, &potential);
        for a in 0..3 {
            for b in 0..3 {
                exchange[a][b] += core[a][b];
            }
        }
    }
    // A functional of the kinetic-energy density: τ scales with the volume
    // as the density does, and the modelled core τ has its own form factor.
    let mut kinetic_density = 0.0;
    if meta {
        for (v, tau) in evaluated
            .kinetic_potential
            .iter()
            .zip(&ground.kinetic_density)
        {
            kinetic_density += element * reduce::dot(v, tau);
        }
        if let Some(core) = core_kinetic {
            let average: Vec<f64> = (0..n)
                .map(|j| {
                    evaluated
                        .kinetic_potential
                        .iter()
                        .map(|v| v[j])
                        .sum::<f64>()
                        / spins as f64
                })
                .collect();
            kinetic_density += element * reduce::dot(&average, core);
            let potential = grid.to_reciprocal(ctx, &average)?;
            let slopes = derivative_table(system, &|s, g| s.core_kinetic_form_derivative(g));
            let part = form_factor_stress(system, &slopes, &potential);
            for a in 0..3 {
                for b in 0..3 {
                    exchange[a][b] += part[a][b];
                }
            }
        }
    }
    for a in 0..3 {
        hartree[a][a] -= hartree_energy / volume;
        local[a][a] -= local_energy / volume;
        exchange[a][a] += (evaluated.energy - potential_density) / volume;
    }
    if meta {
        for (a, row) in exchange.iter_mut().enumerate() {
            row[a] -= kinetic_density / volume;
        }
    }
    ctx.check_cancelled()?;

    // Kinetic and nonlocal: one indexed result per k point and spin, folded in order.
    let tasks: Vec<(usize, usize)> = (0..ground.blocks.len())
        .flat_map(|k| (0..ground.vectors[k].len()).map(move |s| (k, s)))
        .collect();
    let parts: Vec<(Tensor, Tensor)> = tasks
        .par_iter()
        .map(|&(k, s)| {
            kinetic_and_nonlocal(
                system,
                &ground.blocks[k],
                &ground.vectors[k][s],
                &ground.weights[k][s],
            )
        })
        .collect();
    let mut kinetic = [[0.0; 3]; 3];
    let mut nonlocal = [[0.0; 3]; 3];
    for (band_kinetic, band_nonlocal) in &parts {
        for a in 0..3 {
            for b in 0..3 {
                kinetic[a][b] += band_kinetic[a][b] / volume;
                nonlocal[a][b] += band_nonlocal[a][b] / volume;
            }
        }
    }
    // The gradient directions inside τ: one indexed tensor per k point and
    // spin, folded in order.
    if let Some(potential) = &ground.kinetic_potential {
        let parts: Vec<Tensor> = tasks
            .par_iter()
            .map(|&(k, s)| {
                kinetic::potential_stress(
                    ctx,
                    system,
                    &ground.blocks[k],
                    &ground.vectors[k][s],
                    &ground.weights[k][s],
                    &potential[s],
                )
            })
            .collect::<Result<_>>()?;
        for part in &parts {
            for a in 0..3 {
                for b in 0..3 {
                    exchange[a][b] += part[a][b];
                }
            }
        }
    }
    let ewald = system.ions.stress;
    // Exact exchange of a hybrid: its own strain derivative at fixed
    // coefficients, truncation radius included.
    let exact_exchange = match hybrid {
        Some(report) => {
            let occupied = crate::exchange::Occupied::from_ground(ctx, ground)?;
            let part =
                crate::exchange::Exchange::new(report.kernel, occupied).stress(ctx, ground)?;
            part.map(|row| row.map(|x| report.fraction * x))
        }
        None => [[0.0; 3]; 3],
    };
    if let Some(reduction) = &ground.reduction {
        for part in [
            &mut kinetic,
            &mut hartree,
            &mut exchange,
            &mut local,
            &mut nonlocal,
        ] {
            *part = reduction.symmetrise_tensor(*part);
        }
    }
    let mut total = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            total[a][b] = ((((kinetic[a][b] + hartree[a][b]) + exchange[a][b]) + local[a][b])
                + nonlocal[a][b])
                + ewald[a][b]
                + exact_exchange[a][b];
        }
    }
    let solvation = {
        let mut part = crate::solvation::stress(ctx, ground)?;
        if let Some(reduction) = &ground.reduction {
            part = reduction.symmetrise_tensor(part);
        }
        for a in 0..3 {
            for b in 0..3 {
                total[a][b] += part[a][b];
            }
        }
        part
    };
    Ok(Stress {
        total,
        kinetic,
        hartree,
        xc: exchange,
        local,
        nonlocal,
        ewald,
        exact_exchange,
        solvation,
        pressure: -(total[0][0] + total[1][1] + total[2][2]) / 3.0,
    })
}

/// Kinetic and nonlocal parts of the spinor bands of one k point, both
/// components through the same strained columns; with spin–orbit coupling
/// the `L·σ` couplings enter through the coefficients of
/// [`crate::noncollinear::spinor::nonlocal_coefficients`].
fn spinor_kinetic_and_nonlocal(
    system: &System,
    block: &KBlock,
    orbit: Option<&crate::noncollinear::orbit::SpinOrbit>,
    vectors: &[Vec<Complex>],
    weights: &[f64],
) -> (Tensor, Tensor) {
    let strained = strained_projectors(system, block);
    let sphere = block.sphere();
    let size = sphere.len();
    let mut kinetic = [[0.0; 3]; 3];
    let mut nonlocal = [[0.0; 3]; 3];
    for (band, &weight) in vectors.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        for (c, q) in band.iter().zip(sphere.q().iter().chain(sphere.q())) {
            let density = weight * c.norm_sqr();
            for a in 0..3 {
                for b in 0..3 {
                    kinetic[a][b] -= density * q[a] * q[b];
                }
            }
        }
        let (up, down) = band.split_at(size);
        let coefficients =
            crate::noncollinear::spinor::nonlocal_coefficients(block, orbit, up, down);
        for (component, coupled) in [up, down].into_iter().zip(&coefficients) {
            for (columns, &c) in strained.iter().zip(coupled) {
                if c.re == 0.0 && c.im == 0.0 {
                    continue;
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let mut derivative = Complex::ZERO;
                        for (value, x) in columns[a][b].iter().zip(component) {
                            derivative += value.conj() * *x;
                        }
                        nonlocal[a][b] += 2.0 * weight * (derivative.conj() * c).re;
                    }
                }
            }
        }
    }
    (kinetic, nonlocal)
}

/// Stress tensor of a converged non-collinear ground state
/// ([`crate::noncollinear`]), with or without spin–orbit coupling, with the
/// functional it was computed with.
///
/// The parts are those of [`run`] for spinor bands. The kinetic part sums
/// both components; Hartree and local parts see the total charge. The
/// exchange–correlation part is that of the local spin frame
/// ([`crate::noncollinear::frame`]): a strain at fixed coefficients scales
/// the charge and the magnetisation alike, so it scales the signed magnitude
/// `s` and with it the local-frame densities `n↑, n↓ = (n ± s)/2`, and the
/// energy the cycle computes is the collinear grid energy of those two
/// densities. Its strain derivative is therefore the collinear one taken of
/// them — the volume term `δ_αβ [E_xc − Σ_σ ∫v_σ (n_σ + n_core/2)]`, the
/// gradient-direction term of a gradient-corrected functional and the core
/// form-factor term against `(v↑ + v↓)/2` — with no term for the direction
/// `m̂`, whose gradient the local-frame evaluation does not see. The nonlocal
/// part takes both components through the strained projector columns; with
/// spin–orbit coupling the `L·σ` couplings are fixed numbers between columns
/// of one atom, so the `j`-dependent operator is strained through its columns
/// only. The Ewald stress is the collinear one. Nothing is symmetrised: a
/// non-collinear run uses the full mesh. With smearing it is the derivative
/// of the free energy, at a fixed set of plane waves as for [`run`].
///
/// # Errors
/// Refuses an unconverged ground state and a functional a non-collinear run
/// refuses (exact exchange, the kinetic-energy density); propagates transform
/// memory errors and cancellation.
#[allow(clippy::too_many_lines)] // The six terms of the tensor in the order of [`run`].
pub fn run_noncollinear(
    ctx: &Ctx,
    functional: &dyn Functional,
    ground: &crate::noncollinear::Ground,
) -> Result<Stress> {
    ctx.check_cancelled()?;
    if !ground.converged {
        return Err(crate::basis::invalid(
            "pw.ground",
            "stresses need a converged ground state; this one stopped at its iteration limit",
        ));
    }
    let name = functional.name();
    if crate::exchange::check(functional)?.is_some() || functional.needs_kinetic() {
        return Err(unsupported(
            format!("the stress of a non-collinear state with {name}"),
            "a non-collinear ground state is computed with an LDA or GGA functional; pass the one it was run with",
        ));
    }
    let system = &ground.system;
    let grid = &system.grid;
    let volume = system.cell.volume();
    let n = grid.len();
    let element = volume / n as f64;
    let density = grid.to_reciprocal(ctx, &ground.density)?;
    let (mut hartree, hartree_energy) = hartree_stress(system, &density);
    ctx.check_cancelled()?;
    let local_slopes = derivative_table(system, &|s, g| s.local_form_derivative(g));
    let mut local = form_factor_stress(system, &local_slopes, &density);
    let local_energy = element * reduce::dot(&system.local, &ground.density);

    // Exchange–correlation in the local frame.
    let signed = crate::noncollinear::frame::signed_magnitude(
        &ground.magnetisation_density,
        ground.quantisation_axis,
    );
    let spins = crate::noncollinear::frame::local_densities(&ground.density, &signed);
    let evaluated = xc::evaluate_part(
        ctx,
        functional,
        &system.cell,
        grid,
        &spins,
        system.core.as_deref(),
    )?;
    let mut potential_density = 0.0;
    for (v, rho) in evaluated.potential.iter().zip(&spins) {
        potential_density += element * reduce::dot(v, rho);
        if let Some(core) = &system.core {
            potential_density += element * reduce::dot(v, core) / 2.0;
        }
    }
    let mut exchange = evaluated.gradient_stress;
    if system.core.is_some() {
        let average: Vec<f64> = (0..n)
            .map(|j| evaluated.potential.iter().map(|v| v[j]).sum::<f64>() / 2.0)
            .collect();
        let potential = grid.to_reciprocal(ctx, &average)?;
        let core_slopes = derivative_table(system, &|s, g| s.core_form_derivative(g));
        let core = form_factor_stress(system, &core_slopes, &potential);
        for a in 0..3 {
            for b in 0..3 {
                exchange[a][b] += core[a][b];
            }
        }
    }
    for a in 0..3 {
        hartree[a][a] -= hartree_energy / volume;
        local[a][a] -= local_energy / volume;
        exchange[a][a] += (evaluated.energy - potential_density) / volume;
    }
    ctx.check_cancelled()?;

    // Kinetic and nonlocal: one indexed result per k point, folded in order.
    let orbit = ground.orbit.as_ref();
    let parts: Vec<(Tensor, Tensor)> = ground
        .blocks
        .par_iter()
        .enumerate()
        .map(|(k, block)| {
            let point = &ground.kpoints[k];
            let weights: Vec<f64> = point.occupations[0]
                .iter()
                .map(|f| point.weight * f)
                .collect();
            spinor_kinetic_and_nonlocal(system, block, orbit, &ground.vectors[k], &weights)
        })
        .collect();
    let mut kinetic = [[0.0; 3]; 3];
    let mut nonlocal = [[0.0; 3]; 3];
    for (band_kinetic, band_nonlocal) in &parts {
        for a in 0..3 {
            for b in 0..3 {
                kinetic[a][b] += band_kinetic[a][b] / volume;
                nonlocal[a][b] += band_nonlocal[a][b] / volume;
            }
        }
    }
    let ewald = system.ions.stress;
    let mut total = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            total[a][b] = ((((kinetic[a][b] + hartree[a][b]) + exchange[a][b]) + local[a][b])
                + nonlocal[a][b])
                + ewald[a][b];
        }
    }
    Ok(Stress {
        total,
        kinetic,
        hartree,
        xc: exchange,
        local,
        nonlocal,
        ewald,
        exact_exchange: [[0.0; 3]; 3],
        solvation: [[0.0; 3]; 3],
        pressure: -(total[0][0] + total[1][1] + total[2][2]) / 3.0,
    })
}
