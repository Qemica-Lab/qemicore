//! Everything about a crystal that does not depend on the electronic state:
//! species, the grid, the ionic local potential, the model core density, the
//! superposed atomic density and the ion–ion energy.
//!
//! # Structure-factor sums
//!
//! An atom of species `s` at `τ` contributes `(1/Ω) f̃_s(|G|) exp(−i G·τ)` to a
//! lattice-periodic field, with `f̃_s` the volume-independent form factor of
//! [`crate::species`]. The phase is evaluated from integers and fractional
//! coordinates, `G·τ = 2π n·f`, so it does not change under a homogeneous
//! strain. Form factors are tabulated once per shell of equal `|G|` inside the
//! density sphere and are zero outside it.
//!
//! The `G = 0` component of the ionic local potential is `(1/Ω) Σ_atoms α`:
//! what is left of the electron–ion interaction once its divergence has
//! cancelled against the Hartree and ion–ion terms. The ion–ion energy is the
//! Ewald sum of the valence charges in their own neutralising background
//! (`qemicore_pbc::ewald`), which is the matching convention.
//!
//! # Slabs
//!
//! A crystal with exactly one nonperiodic lattice direction is a slab. It is
//! still represented in the three-dimensionally periodic cell — the Fourier
//! basis has no other form — so every electrostatic term above is the periodic
//! one, including the ion–ion sum, which is the bulk Ewald sum of the same
//! sites. What turns the periodic answer into that of an isolated slab is the
//! dipole correction of [`crate::dipole`], and [`Slab`] holds the geometry it
//! needs: the open direction, the height of the cell along the plane normal,
//! and the plane in the vacuum where the sawtooth coordinate jumps. The
//! two-dimensional Ewald sum of `qemicore_pbc` is not used for the ions: it is
//! defined for a neutral set of charges only, and the ions alone are not
//! neutral. It is the independent reference the correction is tested against.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{Charge, Energy, Length},
};
use qemicore_pbc::{
    Crystal, Lattice,
    ewald::{self, ChargePolicy},
};
use rayon::prelude::*;

use crate::{
    basis::{Cell, DenseGrid, dot, invalid, unsupported},
    species::Species,
};

/// Largest accepted bound on the energy the Ewald cutoffs omit, in Hartree.
pub const EWALD_BOUND: f64 = 1e-9;

/// An atom: its species index and fractional position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Site {
    /// Index into the species list.
    pub species: usize,
    /// Fractional coordinates in the lattice basis.
    pub fractional: [f64; 3],
}

/// Point-charge terms of the valence ions, in the conventions of `qemicore_pbc::ewald`.
#[derive(Debug, Clone, PartialEq)]
pub struct IonIon {
    /// Ewald energy in Hartree, including the uniform-background term.
    pub energy: f64,
    /// Cartesian forces in Hartree/Bohr, in site order.
    pub forces: Vec<[f64; 3]>,
    /// `(1/Ω) dE/dε` in Hartree/Bohr³.
    pub stress: [[f64; 3]; 3],
    /// Rigorous bound on the energy the two Ewald cutoffs omit.
    pub truncation_bound: f64,
}

/// Geometry of a slab cell (see [`crate::dipole`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Slab {
    /// Index of the nonperiodic lattice vector.
    pub axis: usize,
    /// Height of the cell along the normal of the periodic plane, `Ω/A`, in Bohr.
    pub height: f64,
    /// Area of the periodic cell in Bohr².
    pub area: f64,
    /// Unit normal of the periodic plane, along increasing fractional coordinate.
    pub normal: [f64; 3],
    /// Fractional coordinate along `axis` of the plane where the sawtooth
    /// jumps: the middle of the widest gap between atomic planes, moved to the
    /// nearest grid plane or midpoint between two grid planes.
    pub plane: f64,
    /// Width of that gap in Bohr.
    pub vacuum: f64,
    /// `Σ_a Z_a ζ_a`, the ionic part of the cell dipole, in e·Bohr.
    pub ion_dipole: f64,
    /// The sawtooth coordinate `ζ` of every grid point, in Bohr.
    pub(crate) zeta: Vec<f64>,
}

impl Slab {
    /// The sawtooth coordinate of fractional height `f`: the distance along
    /// the normal from the middle of the cell that starts at [`Self::plane`],
    /// in `[−height/2, height/2)`.
    #[must_use]
    pub fn zeta(&self, f: f64) -> f64 {
        let shifted = f - self.plane;
        self.height * (shifted - shifted.floor() - 0.5)
    }

    /// The sawtooth coordinate of every grid point, in grid order.
    #[must_use]
    pub fn grid_zeta(&self) -> &[f64] {
        &self.zeta
    }
}

/// The state-independent part of a plane-wave calculation.
#[derive(Debug, Clone)]
pub struct System {
    pub(crate) cell: Cell,
    pub(crate) reference: Cell,
    pub(crate) cutoff: f64,
    pub(crate) grid_factor: f64,
    pub(crate) grid: DenseGrid,
    pub(crate) species: Vec<Species>,
    pub(crate) sites: Vec<Site>,
    pub(crate) shells: Vec<f64>,
    pub(crate) shell_of: Vec<u32>,
    pub(crate) local_table: Vec<Vec<f64>>,
    pub(crate) core_table: Vec<Vec<f64>>,
    pub(crate) core_kinetic_table: Vec<Vec<f64>>,
    pub(crate) local: Vec<f64>,
    pub(crate) core: Option<Vec<f64>>,
    pub(crate) core_kinetic: Option<Vec<f64>>,
    pub(crate) atomic: Vec<f64>,
    pub(crate) ions: IonIon,
    pub(crate) slab: Option<Slab>,
    pub(crate) periodic: [bool; 3],
    /// The continuum solvent of the run, attached by the cycle when its
    /// settings ask for one ([`crate::solvation`]).
    pub(crate) solvent: Option<crate::solvation::Prepared>,
}

/// Marks a grid point outside the density sphere.
pub(crate) const NO_SHELL: u32 = u32::MAX;

impl System {
    /// Load the bundled pseudopotentials for the crystal's elements and build
    /// every state-independent field at the given wavefunction cutoff.
    ///
    /// # Errors
    /// Refuses a wire or isolated cell, an element outside the bundled set, an
    /// invalid cutoff, a grid beyond the transform ceiling, an Ewald sum whose
    /// truncation bound exceeds [`EWALD_BOUND`], memory exhaustion and
    /// cancellation.
    pub fn new(
        ctx: &Ctx,
        crystal: &Crystal,
        cutoff: Energy,
        reference: Option<Lattice>,
    ) -> Result<Self> {
        Self::new_on_grid(ctx, crystal, cutoff, reference, 1.0)
    }

    /// As [`Self::new`], on a grid sized from `grid_factor` times the density
    /// cutoff `4 × cutoff` ([`DenseGrid::scaled`]); a factor of one is
    /// [`Self::new`] exactly.
    ///
    /// # Errors
    /// As [`Self::new`]; also refuses a factor outside `[1, 16]`.
    pub fn new_on_grid(
        ctx: &Ctx,
        crystal: &Crystal,
        cutoff: Energy,
        reference: Option<Lattice>,
        grid_factor: f64,
    ) -> Result<Self> {
        let mut numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
        numbers.sort_unstable();
        numbers.dedup();
        let species = numbers
            .iter()
            .map(|&z| Species::bundled(ctx, z))
            .collect::<Result<Vec<_>>>()?;
        let sites: Vec<Site> = crystal
            .sites()
            .iter()
            .map(|s| Site {
                species: numbers.binary_search(&s.z).unwrap_or(0),
                fractional: s.fractional,
            })
            .collect();
        Self::with_species_on_grid(ctx, crystal, species, sites, cutoff, reference, grid_factor)
    }

    /// As [`Self::new`], with caller-supplied pseudopotentials and the species
    /// index of every site.
    ///
    /// # Errors
    /// As [`Self::new`]; also refuses a site list that does not match the
    /// crystal or names a species that was not supplied.
    pub fn with_species(
        ctx: &Ctx,
        crystal: &Crystal,
        species: Vec<Species>,
        sites: Vec<Site>,
        cutoff: Energy,
        reference: Option<Lattice>,
    ) -> Result<Self> {
        Self::with_species_on_grid(ctx, crystal, species, sites, cutoff, reference, 1.0)
    }

    /// As [`Self::with_species`], on a grid sized from `grid_factor` times the
    /// density cutoff ([`DenseGrid::scaled`]).
    ///
    /// # Errors
    /// As [`Self::with_species`]; also refuses a factor outside `[1, 16]`.
    #[allow(clippy::too_many_arguments)] // The crystal, its pseudopotentials and the two basis choices are all inputs.
    pub fn with_species_on_grid(
        ctx: &Ctx,
        crystal: &Crystal,
        species: Vec<Species>,
        sites: Vec<Site>,
        cutoff: Energy,
        reference: Option<Lattice>,
        grid_factor: f64,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let periodic = crystal.periodic();
        if periodic.iter().filter(|&&p| p).count() < 2 {
            return Err(unsupported(
                "a plane-wave calculation on a wire or an isolated cell",
                "cells periodic in all three directions, and slabs with exactly one open direction, are supported; no wire or molecular electrostatics is implemented here",
            ));
        }
        if sites.len() != crystal.sites().len() || sites.iter().any(|s| s.species >= species.len())
        {
            return Err(invalid(
                "pw.sites",
                "one species index per crystal site is required",
            ));
        }
        let cell = Cell::new(*crystal.lattice());
        let reference = reference.map_or(cell, Cell::new);
        let cutoff = cutoff.as_hartree();
        let grid = DenseGrid::scaled(ctx, &cell, &reference, cutoff, grid_factor)?;
        ctx.memory().check(grid.len() as u64 * 72)?;
        let (shells, shell_of) = shells(&grid);
        let table = |form: &(dyn Fn(&Species, f64) -> f64 + Sync)| -> Vec<Vec<f64>> {
            species
                .iter()
                .map(|s| shells.par_iter().map(|&g| form(s, g)).collect())
                .collect()
        };
        let local_table = table(&|s, g| if g == 0.0 { s.alpha() } else { s.local_form(g) });
        let core_table = table(&|s, g| s.core_form(g));
        let core_kinetic_table = table(&|s, g| s.core_kinetic_form(g));
        let atomic_table = table(&|s, g| s.atom_form(g));
        ctx.check_cancelled()?;
        let sum = |tables: &[Vec<f64>]| structure_sum(&grid, &cell, &sites, &shell_of, tables);
        let local = grid.to_real(ctx, &sum(&local_table))?;
        let (core, core_kinetic) = if species.iter().any(Species::has_core) {
            (
                Some(grid.to_real(ctx, &sum(&core_table))?),
                Some(grid.to_real(ctx, &sum(&core_kinetic_table))?),
            )
        } else {
            (None, None)
        };
        let atomic = grid.to_real(ctx, &sum(&atomic_table))?;
        let ions = ion_ion(ctx, crystal, &cell, &species, &sites)?;
        let slab = slab(&cell, &grid, periodic, &species, &sites);
        Ok(Self {
            cell,
            reference,
            cutoff,
            grid_factor,
            grid,
            species,
            sites,
            shells,
            shell_of,
            local_table,
            core_table,
            core_kinetic_table,
            local,
            core,
            core_kinetic,
            atomic,
            ions,
            slab,
            periodic,
            solvent: None,
        })
    }

    /// The cell.
    #[must_use]
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    /// The shared FFT grid.
    #[must_use]
    pub fn grid(&self) -> &DenseGrid {
        &self.grid
    }

    /// Species, in increasing atomic number for [`Self::new`].
    #[must_use]
    pub fn species(&self) -> &[Species] {
        &self.species
    }

    /// Sites in crystal order.
    #[must_use]
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    /// Wavefunction cutoff in Hartree.
    #[must_use]
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// The multiple of the density cutoff `4 × cutoff` the grid was sized from.
    #[must_use]
    pub fn grid_factor(&self) -> f64 {
        self.grid_factor
    }

    /// Ionic local potential on the grid in Hartree, including its `G = 0` term.
    #[must_use]
    pub fn local_potential(&self) -> &[f64] {
        &self.local
    }

    /// Model core density on the grid, when any species carries one.
    #[must_use]
    pub fn core_density(&self) -> Option<&[f64]> {
        self.core.as_deref()
    }

    /// The von Weizsäcker kinetic-energy density of every atom's model core
    /// density, superposed on the grid, in Hartree/Bohr³; present when any
    /// species carries a core correction. It is a model ([`crate::kinetic`]),
    /// read only by a functional of the kinetic-energy density and only when
    /// the run asks for it.
    #[must_use]
    pub fn core_kinetic_density(&self) -> Option<&[f64]> {
        self.core_kinetic.as_deref()
    }

    /// Superposed atomic valence densities on the grid (the starting guess).
    #[must_use]
    pub fn atomic_density(&self) -> &[f64] {
        &self.atomic
    }

    /// Ion–ion Ewald terms.
    #[must_use]
    pub fn ions(&self) -> &IonIon {
        &self.ions
    }

    /// Slab geometry, for a crystal with one nonperiodic direction.
    #[must_use]
    pub fn slab(&self) -> Option<&Slab> {
        self.slab.as_ref()
    }

    /// Periodic flags of the crystal, along its lattice vectors.
    #[must_use]
    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }

    /// Total valence charge of the ions.
    #[must_use]
    pub fn valence_charge(&self) -> f64 {
        self.sites
            .iter()
            .map(|s| self.species[s.species].z_valence)
            .sum()
    }

    /// `Σ_atoms α / Ω`, the `G = 0` ionic local potential in Hartree.
    #[must_use]
    pub fn alpha_potential(&self) -> f64 {
        self.sites
            .iter()
            .map(|s| self.local_table[s.species][0])
            .sum::<f64>()
            / self.cell.volume()
    }
}

/// Group the density-sphere grid points into shells of equal `|G|`. Shell zero
/// is always `G = 0`. Two points share a shell when their `|G|²` agree to
/// `1e-12` relative, which only merges lengths equal up to rounding.
fn shells(grid: &DenseGrid) -> (Vec<f64>, Vec<u32>) {
    let mut order: Vec<usize> = (0..grid.len()).filter(|&i| grid.in_sphere()[i]).collect();
    order.sort_by(|&a, &b| grid.g2()[a].total_cmp(&grid.g2()[b]).then(a.cmp(&b)));
    let mut shells = Vec::new();
    let mut shell_of = vec![NO_SHELL; grid.len()];
    let mut current = f64::NEG_INFINITY;
    for index in order {
        let g2 = grid.g2()[index];
        if shells.is_empty() || g2 - current > 1e-12 * current.max(1e-300) {
            current = g2;
            shells.push(g2.sqrt());
        }
        shell_of[index] = u32::try_from(shells.len() - 1).unwrap_or(NO_SHELL);
    }
    (shells, shell_of)
}

/// `(1/Ω) Σ_sites table[species][shell] exp(−i G·τ)` at every grid point.
pub(crate) fn structure_sum(
    grid: &DenseGrid,
    cell: &Cell,
    sites: &[Site],
    shell_of: &[u32],
    tables: &[Vec<f64>],
) -> Vec<[f64; 2]> {
    let inverse_volume = 1.0 / cell.volume();
    (0..grid.len())
        .into_par_iter()
        .map(|index| {
            let shell = shell_of[index];
            if shell == NO_SHELL {
                return [0.0, 0.0];
            }
            let n = grid.frequency()[index];
            let mut total = [0.0, 0.0];
            for site in sites {
                let form = tables[site.species][shell as usize] * inverse_volume;
                let (s, c) = phase(n, site.fractional).sin_cos();
                total[0] += form * c;
                total[1] -= form * s;
            }
            total
        })
        .collect()
}

/// `G·τ = 2π n·f`.
pub(crate) fn phase(n: [i32; 3], fractional: [f64; 3]) -> f64 {
    std::f64::consts::TAU
        * ((f64::from(n[0]) * fractional[0] + f64::from(n[1]) * fractional[1])
            + f64::from(n[2]) * fractional[2])
}

/// Slab geometry of a cell with one open direction; `None` for a bulk cell.
fn slab(
    cell: &Cell,
    grid: &DenseGrid,
    periodic: [bool; 3],
    species: &[Species],
    sites: &[Site],
) -> Option<Slab> {
    let axis = periodic.iter().position(|&p| !p)?;
    // The reciprocal vector of the open direction is normal to the periodic
    // plane, and `r·b̂ = f·2π/|b|`: the height is `2π/|b|` whatever the tilt
    // of the open lattice vector.
    let mut unit = [0.0; 3];
    unit[axis] = 1.0;
    let b = cell.reciprocal(unit);
    let length = dot(b, b).sqrt();
    let height = std::f64::consts::TAU / length;
    // The widest gap between consecutive atomic planes, periodically.
    let mut heights: Vec<f64> = sites
        .iter()
        .map(|s| s.fractional[axis] - s.fractional[axis].floor())
        .collect();
    heights.sort_by(f64::total_cmp);
    let (mut plane, mut gap) = (heights[0] + 0.5, 1.0);
    if heights.len() > 1 {
        gap = 0.0;
        for (index, &low) in heights.iter().enumerate() {
            let high = if index + 1 == heights.len() {
                heights[0] + 1.0
            } else {
                heights[index + 1]
            };
            if high - low > gap {
                gap = high - low;
                plane = 0.5 * (low + high);
            }
        }
    }
    // Snap the plane to a grid plane or to the middle between two, so that it
    // stays put while atoms move by less than a quarter of the grid spacing
    // and so that a mirror-symmetric slab keeps a mirror-symmetric sawtooth.
    let dims = grid.dims();
    let doubled = 2 * i64::try_from(dims[axis]).unwrap_or(i64::MAX / 4);
    #[allow(clippy::cast_possible_truncation)] // A fraction of a grid dimension below 2^24.
    let snapped = ((plane - plane.floor()) * doubled as f64).round() as i64 % doubled;
    let mut out = Slab {
        axis,
        height,
        area: cell.volume() / height,
        normal: b.map(|x| x / length),
        plane: snapped as f64 / doubled as f64,
        vacuum: gap * height,
        ion_dipole: 0.0,
        zeta: Vec::new(),
    };
    out.ion_dipole = sites
        .iter()
        .map(|s| species[s.species].z_valence * out.zeta(s.fractional[axis]))
        .sum();
    // On the grid the sawtooth is evaluated in integers: a grid plane that
    // coincides with the jump takes the mean of the two sides, zero.
    let on_plane = |index: usize| -> f64 {
        let offset = (2 * i64::try_from(index).unwrap_or(0) - snapped).rem_euclid(doubled);
        if offset == 0 {
            0.0
        } else {
            height * (offset as f64 / doubled as f64 - 0.5)
        }
    };
    let mut zeta = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                zeta.push(on_plane([i, j, k][axis]));
            }
        }
    }
    out.zeta = zeta;
    Some(out)
}

fn ion_ion(
    ctx: &Ctx,
    crystal: &Crystal,
    cell: &Cell,
    species: &[Species],
    sites: &[Site],
) -> Result<IonIon> {
    // The periodic representation of a slab is a bulk cell: the ions are
    // summed with the bulk boundary whatever the crystal's flags say.
    let bulk;
    let crystal = if crystal.periodic() == [true; 3] {
        crystal
    } else {
        bulk = Crystal::new(ctx, *crystal.lattice(), [true; 3], crystal.sites().to_vec())?;
        &bulk
    };
    let charges: Vec<Charge> = sites
        .iter()
        .map(|s| Charge::elementary(species[s.species].z_valence))
        .collect();
    // Balanced Gaussian width: both sums are cut where their damping factor is
    // exp(−6.5²), and the truncation bound below is what is actually enforced.
    let width = 0.6 * cell.volume().cbrt();
    let settings = ewald::Settings {
        screening_length: Length::bohr(width),
        real_cutoff: Length::bohr(6.5 * width),
        reciprocal_cutoff: Energy::hartree(84.5 / (width * width)),
        charge_policy: ChargePolicy::UniformBackground,
        max_real_trials: 200_000_000,
        max_reciprocal_trials: 200_000_000,
    };
    let sum = ewald::compute(ctx, crystal, &charges, settings)?;
    let bound = sum
        .truncation_bound()
        .ok_or_else(|| QError::Numeric {
            operation: "qemicore_pw::system::ion_ion".into(),
            message: sum
                .truncation_bound_refusal()
                .unwrap_or("the Ewald truncation bound is unavailable")
                .into(),
        })?
        .total
        .as_hartree();
    if bound.is_nan() || bound > EWALD_BOUND {
        return Err(QError::Numeric {
            operation: "qemicore_pw::system::ion_ion".into(),
            message: format!("Ewald truncation bound {bound:e} Ha exceeds {EWALD_BOUND:e} Ha"),
        });
    }
    let stress = sum.stress().ok_or_else(|| QError::Internal {
        location: "qemicore_pw::system::ion_ion".into(),
        message: "the bulk Ewald sum returned no stress".into(),
    })?;
    Ok(IonIon {
        energy: sum.components().total.as_hartree(),
        forces: sum.forces().to_vec(),
        stress: stress.tensor_hartree_per_bohr3,
        truncation_bound: bound,
    })
}
