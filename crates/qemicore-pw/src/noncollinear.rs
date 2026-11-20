//! Non-collinear magnetism: the self-consistent plane-wave ground state with
//! two-component spinor bands.
//!
//! # State
//!
//! Every band is a spinor ([`spinor`]): spin-up and spin-down coefficients
//! over one plane-wave sphere, occupied by at most one electron. The bands
//! give the spin-density matrix, carried as the charge `n(r)` and the
//! magnetisation vector `m(r)`; the Hamiltonian is
//! `T + V_nl + v(r) + B(r)·σ` with `v = V_ion + V_H + v_xc` and `B` the
//! exchange–correlation field of the local spin frame ([`frame`]). Without
//! spin–orbit coupling nothing ties spin to the lattice, so the energy is
//! invariant under a rigid rotation of every moment, and a state whose
//! moments all lie along one axis is the collinear state of
//! [`crate::scf`] with that axis called `z`.
//!
//! # Cycle
//!
//! As [`crate::scf`] for a collinear run, with these differences:
//!
//! - **start**: the superposed atomic densities scaled to the electron count,
//!   and a magnetisation that is each atom's own atomic density times its
//!   starting moment vector over the atom's valence charge
//!   ([`Options::initial_moments`]);
//! - **bands**: one block Davidson solve per k point on vectors of length
//!   `2 N_pw`, with the kinetic preconditioner applied to both components;
//! - **filling**: one Fermi level for all bands, each state holding one
//!   electron;
//! - **mixing**: the four fields `(n, m_x, m_y, m_z)` by the same Pulay–Kerker
//!   step; the residual that decides convergence is the larger of
//!   `∫|n_out − n_in|` and `∫|m_out − m_in|`;
//! - **energies**: the direct energy of the output density and the
//!   Harris–Foulkes energy of the input density, whose double counting is
//!   `∫(V_H + v_xc) n_in + ∫B·m_in`.
//!
//! # Brillouin zone
//!
//! A magnetic field that is not collinear breaks the symmetry that relates
//! `k` and `−k` (time reversal flips every moment; complex conjugation flips
//! `B_y` only), so the full regular mesh is used, unreduced. Space-group
//! reduction is refused: magnetic space groups are not implemented.
//!
//! # Outputs
//!
//! The total moment vector `∫m` and the absolute magnetisation `∫|m|`, the
//! fields on the grid, and per-atom moment vectors integrated over spheres
//! of a caller's radius ([`Ground::site_moments`]).
//!
//! # Spin–orbit coupling
//!
//! With [`Options::spin_orbit`], [`run`] loads the bundled fully relativistic
//! PseudoDojo 0.4 PBE set instead of the scalar-relativistic one, and the
//! nonlocal term becomes the `j`-dependent operator of [`crate::species`]:
//! its spin-independent part acts on each component through the ordinary
//! projector couplings, and its `L·σ` part ([`orbit`]) mixes the components.
//! Spin is then tied to the lattice, so a rigid rotation of the moments
//! changes the energy, and a non-magnetic state has Kramers-degenerate
//! levels. [`run_with_species`] takes the pseudopotentials from the caller:
//! fully relativistic species without spin–orbit coupling give the exact
//! `j`-average of their operator, a scalar-relativistic Hamiltonian of the
//! fully relativistic data. Spin–orbit coupling with a scalar-relativistic
//! species, and a mixture of the two kinds, are refused by name.
//!
//! With spin–orbit coupling and every starting moment zero the run is held
//! time-reversal invariant ([`Ground::time_reversal_invariant`]): without a
//! field the Hamiltonian commutes with time reversal, filled Kramers pairs
//! carry no magnetisation, and the magnetisation is set to zero each cycle
//! rather than left to rounding in the eigenvectors, which otherwise seeds a
//! spurious moment (as Quantum ESPRESSO's `domag = .false.` does, recalled
//! rather than re-read). A
//! state that may polarise needs a nonzero starting moment.
//!
//! # What is not here
//!
//! Refused: hybrid functionals (the exchange operator of
//! [`crate::exchange`] acts on one collinear channel at a time), functionals
//! of the kinetic-energy density, DFT+U, slabs, space-group reduction and a
//! warm start from an earlier state. Constrained or penalised moment
//! directions are not implemented. Density-functional perturbation theory,
//! densities of states and everything built on a collinear
//! [`crate::scf::Ground`] do not accept a non-collinear state.
//!
//! # Derivatives and bands
//!
//! A converged state has forces ([`crate::forces::run_noncollinear`]), a
//! stress tensor ([`crate::stress::run_noncollinear`]) and bands at any k
//! point ([`crate::bands::run_noncollinear`]), with and without spin–orbit
//! coupling: the spinor bands through the same projector columns, the core
//! correction against the scalar potential of the local frame, and the
//! exchange–correlation stress as the collinear one of the local-frame
//! densities. A magnetic state with spin–orbit coupling converges where
//! nothing turns its moment; a tilted moment that the anisotropy rotates
//! moves a little each cycle and the cycle stops at its iteration limit, so
//! it has none of the three.

pub mod frame;
pub mod orbit;
pub mod spinor;

use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_dft::functional::Functional;
use qemicore_pbc::{Crystal, kpoints};
use qemicore_tensor::{complex::Complex, reduce, workspace::Reservation};
use rayon::prelude::*;

use crate::{
    basis::{Sphere, dot, invalid, unsupported},
    davidson, exchange,
    hamiltonian::KBlock,
    mixing::Mixer,
    occupations::{self, Occupations},
    scf::{self, Energies, Iteration, KPoint, Settings, Spin, Symmetry, TOP_BAND_OCCUPATION},
    species::Species,
    system::{NO_SHELL, Site, System, phase},
};
use orbit::SpinOrbit;
use spinor::SpinPotential;

/// Largest sine of the angle between two starting moments that still counts
/// them as lying along one axis (parallel or antiparallel), which fixes the
/// sign convention of [`frame`].
pub const COLLINEAR_TOLERANCE: f64 = 1e-6;

/// Integrated `|m|` of the bands, in Bohr magnetons, above which a
/// time-reversal-invariant run warns that its occupations split a Kramers
/// pair.
pub const BROKEN_TIME_REVERSAL: f64 = 1e-3;

/// Starting moments squared below this, in Bohr magnetons squared, are
/// treated as zero when the common axis is sought.
const NEGLIGIBLE_MOMENT: f64 = 1e-12;

/// What a non-collinear run needs beyond [`Settings`].
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Starting moment vector of every atom, in site order, Cartesian, in
    /// Bohr magnetons; its length is at most the atom's valence charge. The
    /// final moments are whatever the cycle converges to: nothing is held.
    pub initial_moments: Vec<[f64; 3]>,
    /// Spin–orbit coupling through the `j`-dependent projectors of fully
    /// relativistic pseudopotentials. [`run`] then loads the bundled fully
    /// relativistic set; [`run_with_species`] requires fully relativistic
    /// species.
    pub spin_orbit: bool,
}

impl Options {
    /// Starting moments, no spin–orbit coupling.
    #[must_use]
    pub fn new(initial_moments: Vec<[f64; 3]>) -> Self {
        Self {
            initial_moments,
            spin_orbit: false,
        }
    }
}

/// A non-collinear ground state.
#[derive(Debug, Clone)]
pub struct Ground {
    /// Whether the convergence criteria were met.
    pub converged: bool,
    /// Every cycle, in order.
    pub history: Vec<Iteration>,
    /// Energy decomposition of the last cycle; `hubbard`, `dipole` and
    /// `exact_exchange` are zero.
    pub energies: Energies,
    /// The Fermi level in Hartree; for fixed occupations the highest
    /// occupied eigenvalue.
    pub fermi_level: f64,
    /// Number of electrons.
    pub electrons: f64,
    /// `∫m`, Cartesian, in Bohr magnetons.
    pub magnetisation: [f64; 3],
    /// `∫|m|` in Bohr magnetons.
    pub absolute_magnetisation: f64,
    /// Spinor bands of the full mesh: one channel per k point, occupations
    /// in `[0, 1]` per spinor state.
    pub kpoints: Vec<KPoint>,
    /// Valence charge density on the grid, in electrons/Bohr³.
    pub density: Vec<f64>,
    /// Magnetisation density `m_x, m_y, m_z` on the grid, in Bohr
    /// magnetons/Bohr³.
    pub magnetisation_density: [Vec<f64>; 3],
    /// The axis the sign of the local-frame magnetisation is taken along
    /// ([`frame`]), when every starting moment lies along one; `None`
    /// otherwise.
    pub quantisation_axis: Option<[f64; 3]>,
    time_reversal: bool,
    /// Conditions the caller should know about.
    pub warnings: Vec<String>,
    /// Approximations of this run whose error is not estimated; see
    /// [`scf::Ground::omitted`].
    pub omitted: Vec<String>,
    pub(crate) system: System,
    settings: Settings,
    options: Options,
    pub(crate) blocks: Vec<KBlock>,
    pub(crate) orbit: Option<SpinOrbit>,
    pub(crate) vectors: Vec<Vec<Vec<Complex>>>,
    pub(crate) potential: SpinPotential,
    /// The scalar exchange–correlation potential `(v↑ + v↓)/2` of the output
    /// state in the local frame, core density included: what the model core
    /// density moves against in the forces.
    pub(crate) xc_potential: Vec<f64>,
}

impl Ground {
    /// The state-independent setup.
    #[must_use]
    pub fn system(&self) -> &System {
        &self.system
    }

    /// The settings of the run.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The options of the run.
    #[must_use]
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The basis and projectors at k point `k`.
    #[must_use]
    pub fn block(&self, k: usize) -> &KBlock {
        &self.blocks[k]
    }

    /// Spinor coefficients of band `band` at k point `k`: spin up over the
    /// sphere of [`Self::block`], then spin down.
    #[must_use]
    pub fn coefficients(&self, k: usize, band: usize) -> &[Complex] {
        &self.vectors[k][band]
    }

    /// The total local potential `v` and field `B` of the output state.
    #[must_use]
    pub fn potential(&self) -> &SpinPotential {
        &self.potential
    }

    /// Whether the run was held time-reversal invariant: spin–orbit coupling
    /// with every starting moment zero, the magnetisation and the field held
    /// at zero.
    #[must_use]
    pub fn time_reversal_invariant(&self) -> bool {
        self.time_reversal
    }

    /// The spin–orbit couplings of the run, `None` without spin–orbit
    /// coupling; pass them to [`spinor::apply_with_orbit`] with
    /// [`Self::block`] and [`Self::potential`] to apply the converged
    /// Hamiltonian.
    #[must_use]
    pub fn spin_orbit(&self) -> Option<&SpinOrbit> {
        self.orbit.as_ref()
    }

    /// The moment vector of every atom: `∫m` over the sphere of `radius` Bohr
    /// around it, in Bohr magnetons. Spheres of neighbouring atoms may
    /// overlap; the magnetisation outside every sphere is in no atom's sum.
    ///
    /// # Errors
    /// Refuses a radius that is not positive or not below half the smallest
    /// spacing of the cell's lattice planes (where a sphere would meet its
    /// own periodic image).
    pub fn site_moments(&self, radius: f64) -> Result<Vec<[f64; 3]>> {
        let cell = &self.system.cell;
        let spacing = (0..3)
            .map(|a| {
                let mut unit = [0.0; 3];
                unit[a] = 1.0;
                let b = cell.reciprocal(unit);
                std::f64::consts::TAU / dot(b, b).sqrt()
            })
            .fold(f64::INFINITY, f64::min);
        if !(radius > 0.0 && radius < 0.5 * spacing) {
            return Err(invalid(
                "pw.site_moments",
                format!(
                    "the integration radius must be positive and below half the smallest lattice-plane spacing, {:.4} Bohr",
                    0.5 * spacing
                ),
            ));
        }
        let grid = &self.system.grid;
        let dims = grid.dims();
        let element = cell.volume() / grid.len() as f64;
        let radius2 = radius * radius;
        Ok(self
            .system
            .sites
            .iter()
            .map(|site| {
                let mut moment = [0.0; 3];
                for i in 0..dims[0] {
                    for j in 0..dims[1] {
                        for l in 0..dims[2] {
                            let point = [i, j, l];
                            let shift: [f64; 3] = std::array::from_fn(|a| {
                                let d = point[a] as f64 / dims[a] as f64 - site.fractional[a];
                                d - d.round()
                            });
                            let r = cell.position(shift);
                            if dot(r, r) <= radius2 {
                                let index = (i * dims[1] + j) * dims[2] + l;
                                for (m, field) in moment.iter_mut().zip(&self.magnetisation_density)
                                {
                                    *m += element * field[index];
                                }
                            }
                        }
                    }
                }
                moment
            })
            .collect())
    }
}

/// The axis along which every nonzero starting moment lies, parallel or
/// antiparallel to the first; `None` when they are not collinear or all
/// vanish.
#[must_use]
pub fn common_axis(moments: &[[f64; 3]]) -> Option<[f64; 3]> {
    let mut axis: Option<[f64; 3]> = None;
    for &m in moments {
        let length2 = dot(m, m);
        if length2 <= NEGLIGIBLE_MOMENT {
            continue;
        }
        let unit = m.map(|x| x / length2.sqrt());
        match axis {
            None => axis = Some(unit),
            Some(u) => {
                let cross = [
                    u[1] * unit[2] - u[2] * unit[1],
                    u[2] * unit[0] - u[0] * unit[2],
                    u[0] * unit[1] - u[1] * unit[0],
                ];
                if dot(cross, cross).sqrt() > COLLINEAR_TOLERANCE {
                    return None;
                }
            }
        }
    }
    axis
}

/// Refusals that need nothing but the request.
fn check_request(functional: &dyn Functional, settings: &Settings) -> Result<()> {
    if settings.mixing.preconditioner == crate::mixing::Preconditioner::Ldos {
        return Err(unsupported(
            "the LDOS preconditioner for spinor bands",
            "noncollinear runs mix the magnetisation vector with the Kerker step; the LDOS preconditioner is implemented in the collinear cycle (scf::run)",
        ));
    }
    if settings.spin != Spin::NonCollinear {
        return Err(invalid(
            "pw.spin",
            "noncollinear::run takes settings with Spin::NonCollinear; the starting moments are in Options",
        ));
    }
    let name = functional.name();
    if exchange::check(functional)?.is_some() {
        return Err(unsupported(
            format!("hybrid functional {name} with non-collinear spin"),
            "the exact-exchange operator of qemicore_pw::exchange acts on one collinear spin channel at a time; spinor exchange is not implemented",
        ));
    }
    if functional.needs_kinetic() {
        return Err(unsupported(
            format!("meta-GGA functional {name} with non-collinear spin"),
            "the local-frame evaluation passes densities and gradients only; use an LDA or GGA functional",
        ));
    }
    if settings.hubbard.iter().any(Option::is_some) {
        return Err(unsupported(
            "DFT+U with non-collinear spin",
            "the Hubbard occupation matrices are per collinear spin channel; a spinor form is not implemented",
        ));
    }
    if settings.symmetry == Symmetry::SpaceGroup {
        return Err(unsupported(
            "space-group reduction with non-collinear spin",
            "magnetic space groups are not implemented; use Symmetry::TimeReversal, which for a non-collinear run means the full unreduced mesh",
        ));
    }
    Ok(())
}

/// Refusals that need the pseudopotentials: spin–orbit coupling with a
/// scalar-relativistic species, and a mixture of scalar- and fully
/// relativistic species.
fn check_species(species: &[Species], options: &Options) -> Result<()> {
    let full = species.iter().filter(|s| s.fully_relativistic()).count();
    if full != 0 && full != species.len() {
        let names = |relativistic: bool| {
            species
                .iter()
                .filter(|s| s.fully_relativistic() == relativistic)
                .map(|s| s.symbol.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(unsupported(
            format!(
                "a mixture of fully relativistic ({}) and scalar-relativistic ({}) pseudopotentials",
                names(true),
                names(false)
            ),
            "every species of a non-collinear run must come from one kind of table; use the fully relativistic set for all elements",
        ));
    }
    if options.spin_orbit
        && let Some(scalar) = species.iter().find(|s| !s.fully_relativistic())
    {
        return Err(unsupported(
            format!(
                "spin–orbit coupling with the scalar-relativistic pseudopotential of {}",
                scalar.symbol
            ),
            "a scalar-relativistic pseudopotential has no j-dependent projectors; use fully relativistic species (Species::bundled_relativistic, or noncollinear::run, which loads them when spin_orbit is set)",
        ));
    }
    Ok(())
}

/// Run the self-consistent cycle for `crystal` with spinor bands, from the
/// superposed atomic densities and the starting moment of every atom.
/// `settings.spin` must be [`Spin::NonCollinear`]. With
/// [`Options::spin_orbit`] the bundled fully relativistic pseudopotentials
/// are used, otherwise the scalar-relativistic ones.
///
/// # Errors
/// Refuses settings whose spin is not
/// [`Spin::NonCollinear`], hybrid functionals, functionals of the
/// kinetic-energy density, Hubbard shells, space-group reduction, slabs,
/// wires and isolated cells, a moment list that does not have one finite
/// vector per atom no longer than its valence charge, and everything
/// [`scf::run`] refuses for its settings (cutoff below the source's hint
/// unless allowed, electron count, band count, a smeared top band occupied
/// beyond [`TOP_BAND_OCCUPATION`]); memory exhaustion and cancellation.
/// Non-convergence is not an error: see [`Ground::converged`].
pub fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
    options: &Options,
) -> Result<Ground> {
    ctx.check_cancelled()?;
    check_request(functional, settings)?;
    let mut numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    numbers.sort_unstable();
    numbers.dedup();
    if options.spin_orbit && !settings.pseudopotentials.is_standard() {
        return Err(unsupported(
            "spin–orbit coupling with a semicore or refitted-model-core pseudopotential",
            "the j-dependent projectors come from the fully relativistic standard set only; leave the pseudopotential table standard",
        ));
    }
    let species = numbers
        .iter()
        .map(|&z| {
            if options.spin_orbit {
                Species::bundled_relativistic(ctx, z)
            } else {
                Species::selected(ctx, z, settings.pseudopotentials.get(z))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let sites: Vec<Site> = crystal
        .sites()
        .iter()
        .map(|s| Site {
            species: numbers.binary_search(&s.z).unwrap_or(0),
            fractional: s.fractional,
        })
        .collect();
    run_with_species(ctx, crystal, species, sites, functional, settings, options)
}

/// As [`run`], with caller-supplied pseudopotentials and the species index of
/// every site (as [`System::with_species`]). Fully relativistic species
/// without [`Options::spin_orbit`] give the `j`-averaged operator.
///
/// # Errors
/// As [`run`]; also refuses spin–orbit coupling with a scalar-relativistic
/// species, a mixture of scalar- and fully relativistic species, and a site
/// list that does not match the crystal.
pub fn run_with_species(
    ctx: &Ctx,
    crystal: &Crystal,
    species: Vec<Species>,
    sites: Vec<Site>,
    functional: &dyn Functional,
    settings: &Settings,
    options: &Options,
) -> Result<Ground> {
    ctx.check_cancelled()?;
    check_request(functional, settings)?;
    check_species(&species, options)?;
    let system = System::with_species_on_grid(
        ctx,
        crystal,
        species,
        sites,
        settings.cutoff,
        settings.reference_lattice,
        settings.density_grid_factor,
    )?;
    if system.slab.is_some() {
        return Err(unsupported(
            "a slab with non-collinear spin",
            "the dipole-corrected slab has not been validated with spinor bands; use a cell periodic in all three directions",
        ));
    }
    if options.initial_moments.len() != system.sites.len() {
        return Err(invalid(
            "pw.initial_moments",
            "need one starting moment vector per atom",
        ));
    }
    for (moment, site) in options.initial_moments.iter().zip(&system.sites) {
        let valence = system.species[site.species].z_valence;
        if moment.iter().any(|x| !x.is_finite()) || dot(*moment, *moment).sqrt() > valence {
            return Err(invalid(
                "pw.initial_moments",
                "every starting moment must be finite and no longer than its atom's valence charge",
            ));
        }
    }
    let mesh = kpoints::build(ctx, crystal, settings.kmesh, &[], false, Length::bohr(1e-6))?;
    let points: Vec<([f64; 3], f64)> = mesh
        .points()
        .iter()
        .map(|p| (p.fractional, p.weight))
        .collect();
    solve(ctx, system, &points, functional, settings, options)
}

/// The starting magnetisation: each atom's atomic density times its moment
/// over the charge of that density, all scaled by `scale`.
fn starting_magnetisation(
    ctx: &Ctx,
    system: &System,
    moments: &[[f64; 3]],
    scale: f64,
) -> Result<[Vec<f64>; 3]> {
    let grid = &system.grid;
    let tables: Vec<Vec<f64>> = system
        .species
        .iter()
        .map(|s| system.shells.iter().map(|&g| s.atom_form(g)).collect())
        .collect();
    let charges: Vec<f64> = system.species.iter().map(|s| s.atom_form(0.0)).collect();
    let weights: Vec<[f64; 3]> = system
        .sites
        .iter()
        .zip(moments)
        .map(|(site, m)| {
            let charge = charges[site.species];
            if charge > 0.0 {
                m.map(|x| scale * x / charge)
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let inverse_volume = 1.0 / system.cell.volume();
    let coefficients: Vec<[[f64; 2]; 3]> = (0..grid.len())
        .into_par_iter()
        .map(|index| {
            let shell = system.shell_of[index];
            let mut total = [[0.0; 2]; 3];
            if shell == NO_SHELL {
                return total;
            }
            let n = grid.frequency()[index];
            for (site, w) in system.sites.iter().zip(&weights) {
                let form = tables[site.species][shell as usize] * inverse_volume;
                let (s, c) = phase(n, site.fractional).sin_cos();
                for (t, x) in total.iter_mut().zip(w) {
                    t[0] += x * form * c;
                    t[1] -= x * form * s;
                }
            }
            total
        })
        .collect();
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, slot) in out.iter_mut().enumerate() {
        let component: Vec<[f64; 2]> = coefficients.iter().map(|c| c[axis]).collect();
        *slot = grid.to_real(ctx, &component)?;
    }
    Ok(out)
}

/// Trial spinor bands: the scalar trial bands of [`davidson::start_vectors`]
/// for half the band count, each taken once with spin up and once with spin
/// down along `axis`. Spinors pure along one axis stay pure under a field
/// along that axis, so a collinear start is not tilted by the start vectors.
pub(crate) fn start_spinors(
    seed: u64,
    stream: u64,
    kinetic: &[f64],
    bands: usize,
    axis: [f64; 3],
) -> Result<Vec<Vec<Complex>>> {
    let spatial = davidson::start_vectors(seed, stream, kinetic, bands.div_ceil(2))?;
    // Eigenvectors of u·σ: (cos θ/2, e^{iφ} sin θ/2) and (−e^{−iφ} sin θ/2, cos θ/2).
    let theta = axis[2].clamp(-1.0, 1.0).acos();
    let phi = axis[1].atan2(axis[0]);
    let (sin, cos) = (0.5 * theta).sin_cos();
    let turn = Complex::new(phi.cos(), phi.sin());
    let along = [
        [Complex::real(cos), turn.scale(sin)],
        [-(turn.conj().scale(sin)), Complex::real(cos)],
    ];
    Ok((0..bands)
        .map(|b| {
            let [first, second] = along[b % 2];
            let band = &spatial[b / 2];
            band.iter()
                .map(|c| *c * first)
                .chain(band.iter().map(|c| *c * second))
                .collect()
        })
        .collect())
}

/// Potentials and energies that follow from `(n, m)`.
struct Fields {
    potential: SpinPotential,
    /// The scalar exchange–correlation part of `potential`.
    xc: Vec<f64>,
    xc_energy: f64,
    hartree: f64,
    local: f64,
    /// `∫(V_H + v_xc) n + ∫B·m`.
    hxc_integral: f64,
}

fn fields(
    ctx: &Ctx,
    system: &System,
    functional: &dyn Functional,
    density: &[f64],
    magnetisation: &[Vec<f64>; 3],
    axis: Option<[f64; 3]>,
) -> Result<Fields> {
    let grid = &system.grid;
    let element = system.cell.volume() / grid.len() as f64;
    let (hartree_potential, hartree) = scf::hartree(ctx, &system.cell, grid, density)?;
    let local = element * reduce::dot(&system.local, density);
    let xc = frame::evaluate(
        ctx,
        functional,
        &system.cell,
        grid,
        density,
        magnetisation,
        system.core.as_deref(),
        axis,
    )?;
    let hxc: Vec<f64> = xc
        .potential
        .scalar
        .iter()
        .zip(&hartree_potential)
        .map(|(a, b)| a + b)
        .collect();
    let mut hxc_integral = element * reduce::dot(&hxc, density);
    for (b, m) in xc.potential.field.iter().zip(magnetisation) {
        hxc_integral += element * reduce::dot(b, m);
    }
    let scalar = hxc.iter().zip(&system.local).map(|(a, b)| a + b).collect();
    Ok(Fields {
        potential: SpinPotential {
            scalar,
            field: xc.potential.field,
        },
        xc: xc.potential.scalar,
        xc_energy: xc.energy,
        hartree,
        local,
        hxc_integral,
    })
}

/// `(n, m_x, m_y, m_z)` as mixer components.
fn pack(density: &[f64], magnetisation: &[Vec<f64>; 3]) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(4);
    out.push(density.to_vec());
    out.extend(magnetisation.iter().cloned());
    out
}

#[allow(clippy::too_many_lines)] // One cycle read top to bottom, in the order of scf::solve_inner.
fn solve(
    ctx: &Ctx,
    system: System,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
    settings: &Settings,
    options: &Options,
) -> Result<Ground> {
    ctx.check_cancelled()?;
    let (mut warnings, omitted) = scf::check_settings(&system, functional, settings)?;
    let electrons = system.valence_charge() - settings.charge;
    if !(settings.charge.is_finite() && electrons > 0.0) {
        return Err(invalid(
            "pw.charge",
            "the cell charge must leave a positive, finite electron count",
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // Positive and bounded by the valence charge of the cell.
    let bands = (electrons - 1e-9).ceil().max(1.0) as usize + settings.extra_bands;
    let grid = &system.grid;
    let n = grid.len();
    let cutoff = settings.cutoff.as_hartree();
    let sizes: Vec<usize> = points
        .iter()
        .map(|(k, _)| {
            Sphere::new(ctx, &system.cell, &system.reference, grid, *k, cutoff).map(|s| s.len())
        })
        .collect::<Result<_>>()?;
    let smallest = sizes.iter().copied().min().unwrap_or(0);
    let largest = sizes.iter().copied().max().unwrap_or(0);
    if bands > 2 * smallest {
        return Err(invalid(
            "pw.cutoff",
            format!(
                "{bands} spinor bands requested but a k point has only {smallest} plane waves per spin; raise the cutoff or lower extra_bands"
            ),
        ));
    }
    // Spinor bands and their Davidson workspace, the per-k fields and the
    // four mixed fields with their history.
    let wavefunction_bytes = (points.len() * bands * 2 * largest) as u64
        * 16
        * (2 * settings.davidson.subspace_factor as u64 + 3);
    let field_bytes =
        n as u64 * 8 * (4 * points.len() as u64 + 8 * (settings.mixing.history as u64 + 1) + 24);
    let _memory = Reservation::new(ctx, wavefunction_bytes + field_bytes)?;
    let blocks: Vec<KBlock> = points
        .par_iter()
        .map(|(k, _)| {
            KBlock::new(
                ctx,
                &system.cell,
                &system.reference,
                grid,
                *k,
                cutoff,
                &system.species,
                &system.sites,
            )
        })
        .collect::<Result<_>>()?;
    // The kinetic preconditioner acts alike on both components.
    let orbit = options
        .spin_orbit
        .then(|| SpinOrbit::new(&system.species, &system.sites));
    let kinetic: Vec<Vec<f64>> = blocks
        .iter()
        .map(|b| {
            let t = b.sphere().kinetic();
            t.iter().chain(t).copied().collect()
        })
        .collect();

    let element = system.cell.volume() / n as f64;
    let atomic_charge = element * reduce::sum(&system.atomic);
    if atomic_charge <= 0.0 || atomic_charge.is_nan() {
        return Err(invalid(
            "pw.density",
            "the superposed atomic densities do not integrate to a positive charge",
        ));
    }
    let start_scale = electrons / atomic_charge;
    let mut density_in: Vec<f64> = system.atomic.iter().map(|r| start_scale * r).collect();
    let mut magnetisation_in =
        starting_magnetisation(ctx, &system, &options.initial_moments, start_scale)?;
    let axis = common_axis(&options.initial_moments);
    // Spin–orbit coupling from a non-magnetic start: the Hamiltonian without
    // a field is time-reversal invariant, Kramers pairs are filled alike, and
    // the magnetisation is zero by symmetry; it is held at zero rather than
    // left to the eigensolver's rounding.
    let time_reversal = options.spin_orbit
        && options
            .initial_moments
            .iter()
            .all(|m| m.iter().all(|x| *x == 0.0));
    let mut broken = 0.0;

    let mut mixer = Mixer::new(settings.mixing);
    let mut vectors: Vec<Option<Vec<Vec<Complex>>>> = vec![None; points.len()];
    let mut history: Vec<Iteration> = Vec::new();
    let mut tolerance = settings.davidson.tolerance.max(1e-3);
    let mut previous_energy = f64::NAN;
    loop {
        ctx.check_cancelled()?;
        let fields_in = fields(
            ctx,
            &system,
            functional,
            &density_in,
            &magnetisation_in,
            axis,
        )?;
        let controls = davidson::Controls {
            tolerance,
            ..settings.davidson
        };
        let solved: Vec<davidson::Solution> = blocks
            .par_iter()
            .zip(vectors.par_iter())
            .enumerate()
            .map(|(k, (block, previous))| {
                let start = match previous {
                    Some(v) => v.clone(),
                    None => start_spinors(
                        ctx.seed(),
                        k as u64,
                        block.sphere().kinetic(),
                        bands,
                        axis.unwrap_or([0.0, 0.0, 1.0]),
                    )?,
                };
                davidson::run(
                    ctx,
                    &|trial| {
                        spinor::apply_with_orbit(
                            ctx,
                            grid,
                            block,
                            &fields_in.potential,
                            orbit.as_ref(),
                            trial,
                        )
                    },
                    &kinetic[k],
                    start,
                    controls,
                )
            })
            .collect::<Result<_>>()?;
        let davidson_converged = solved.iter().all(|s| s.converged);
        let applications: u64 = solved.iter().map(|s| s.applications).sum();

        // One Fermi level; every spinor state holds one electron.
        let levels: Vec<Vec<f64>> = solved.iter().map(|s| s.eigenvalues.clone()).collect();
        let k_weights: Vec<f64> = points.iter().map(|p| p.1).collect();
        let filled = occupations::occupy(settings.occupations, &levels, &k_weights, electrons)?;
        if settings.occupations != Occupations::Fixed
            && filled
                .occupations
                .iter()
                .any(|f| f.last().is_some_and(|x| x.abs() > TOP_BAND_OCCUPATION))
        {
            return Err(invalid(
                "pw.extra_bands",
                "the highest band is occupied beyond 1e-4 under this smearing; raise extra_bands",
            ));
        }
        let weights: Vec<Vec<f64>> = filled
            .occupations
            .iter()
            .zip(points)
            .map(|(f, p)| f.iter().map(|x| p.1 * x).collect())
            .collect();

        let sums: Vec<spinor::SpinorSums> = blocks
            .par_iter()
            .enumerate()
            .map(|(k, block)| {
                spinor::band_sums(
                    ctx,
                    grid,
                    system.cell.volume(),
                    block,
                    orbit.as_ref(),
                    &solved[k].vectors,
                    &weights[k],
                )
            })
            .collect::<Result<_>>()?;
        let mut density_out = vec![0.0; n];
        let mut magnetisation_out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let (mut kinetic_energy, mut nonlocal, mut band_energy) = (0.0, 0.0, 0.0);
        for (k, part) in sums.iter().enumerate() {
            for (total, d) in density_out.iter_mut().zip(&part.density) {
                *total += d;
            }
            for (total, part) in magnetisation_out.iter_mut().zip(&part.magnetisation) {
                for (t, d) in total.iter_mut().zip(part) {
                    *t += d;
                }
            }
            kinetic_energy += part.kinetic;
            nonlocal += part.nonlocal;
            for (w, e) in weights[k].iter().zip(&solved[k].eigenvalues) {
                band_energy += w * e;
            }
        }
        drop(sums);
        if time_reversal {
            let magnitudes: Vec<f64> = (0..n)
                .map(|j| {
                    let m: [f64; 3] = std::array::from_fn(|a| magnetisation_out[a][j]);
                    dot(m, m).sqrt()
                })
                .collect();
            broken = element * reduce::sum(&magnitudes);
            for field in &mut magnetisation_out {
                field.fill(0.0);
            }
        }
        let fields_out = fields(
            ctx,
            &system,
            functional,
            &density_out,
            &magnetisation_out,
            axis,
        )?;
        let ewald = system.ions.energy;
        let total = kinetic_energy
            + fields_out.local
            + nonlocal
            + fields_out.hartree
            + fields_out.xc_energy
            + ewald;
        let harris_foulkes =
            band_energy - fields_in.hxc_integral + fields_in.hartree + fields_in.xc_energy + ewald;
        let charge_residual: Vec<f64> = density_out
            .iter()
            .zip(&density_in)
            .map(|(a, b)| (a - b).abs())
            .collect();
        let spin_residual: Vec<f64> = (0..n)
            .map(|j| {
                let d: [f64; 3] =
                    std::array::from_fn(|a| magnetisation_out[a][j] - magnetisation_in[a][j]);
                dot(d, d).sqrt()
            })
            .collect();
        let density_residual =
            (element * reduce::sum(&charge_residual)).max(element * reduce::sum(&spin_residual));
        history.push(Iteration {
            energy: total,
            harris_foulkes,
            density_residual,
            davidson_tolerance: tolerance,
            davidson_converged,
            applications,
        });
        ctx.progress(Some(history.len() as u64), Some(total), None);

        let met = (total - previous_energy).abs() < settings.energy_tolerance
            && density_residual < settings.density_tolerance;
        let tight = tolerance <= settings.davidson.tolerance;
        let converged = met && tight && davidson_converged;
        let exhausted = history.len() >= settings.max_iterations as usize;
        if converged || exhausted {
            let free = total + filled.entropy_energy;
            let energies = Energies {
                kinetic: kinetic_energy,
                local: fields_out.local,
                alpha_z: electrons * system.alpha_potential(),
                nonlocal,
                hartree: fields_out.hartree,
                xc: fields_out.xc_energy,
                ewald,
                entropy: filled.entropy_energy,
                hubbard: 0.0,
                dipole: 0.0,
                exact_exchange: 0.0,
                solvation: 0.0,
                total,
                free,
                zero_width: settings.occupations.zero_width(total, free),
                harris_foulkes,
            };
            let magnetisation: [f64; 3] =
                std::array::from_fn(|a| element * reduce::sum(&magnetisation_out[a]));
            let magnitudes: Vec<f64> = (0..n)
                .map(|j| {
                    let m: [f64; 3] = std::array::from_fn(|a| magnetisation_out[a][j]);
                    dot(m, m).sqrt()
                })
                .collect();
            let kpoints = points
                .iter()
                .zip(&solved)
                .zip(&filled.occupations)
                .map(|((p, s), f)| KPoint {
                    fractional: p.0,
                    weight: p.1,
                    eigenvalues: vec![s.eigenvalues.clone()],
                    occupations: vec![f.clone()],
                })
                .collect();
            if !converged {
                warnings.push(format!(
                    "self-consistency not reached in {} cycles",
                    history.len()
                ));
            }
            if broken > BROKEN_TIME_REVERSAL {
                warnings.push(format!(
                    "the bands of this non-magnetic spin–orbit run carry an integrated |m| of {broken:.2e} μB (occupations that split a Kramers pair), held at zero; give a starting moment to let the state polarise"
                ));
            }
            return Ok(Ground {
                converged,
                history,
                energies,
                fermi_level: filled.fermi_level,
                electrons,
                magnetisation,
                absolute_magnetisation: element * reduce::sum(&magnitudes),
                kpoints,
                density: density_out,
                magnetisation_density: magnetisation_out,
                quantisation_axis: axis,
                time_reversal,
                warnings,
                omitted,
                system,
                settings: *settings,
                options: options.clone(),
                blocks,
                orbit,
                vectors: solved.into_iter().map(|s| s.vectors).collect(),
                potential: fields_out.potential,
                xc_potential: fields_out.xc,
            });
        }
        previous_energy = total;
        // The eigensolver tolerance follows the density residual as in
        // scf::run, and is never loosened.
        tolerance = if met {
            tolerance.min(settings.davidson.tolerance)
        } else {
            tolerance.min((1e-3 * density_residual).clamp(1e-12, 1e-3))
        };
        for (slot, solution) in vectors.iter_mut().zip(solved) {
            *slot = Some(solution.vectors);
        }
        let mixed = mixer.next(
            ctx,
            grid,
            &pack(&density_in, &magnetisation_in),
            &pack(&density_out, &magnetisation_out),
        )?;
        let mut parts = mixed.into_iter();
        density_in = parts.next().unwrap_or_default();
        magnetisation_in = std::array::from_fn(|_| parts.next().unwrap_or_default());
    }
}
