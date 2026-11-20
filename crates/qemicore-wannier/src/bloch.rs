//! Bloch states on a full, Γ-centred uniform mesh: the input of every
//! Wannier construction in this crate.
//!
//! # What a [`Bloch`] set is
//!
//! For every point `k = (i/N₁, j/N₂, l/N₃)` of the mesh — all of them, no
//! symmetry reduction, index `(i N₂ + j) N₃ + l` — a set of orthonormal
//! states with their eigenvalues and occupations. A state is stored by the
//! Fourier coefficients of its cell-periodic part,
//! `u_{nk}(r) = Σ_G c_G exp(i G·r)` with `ψ_{nk}(r) = Ω^{-1/2} exp(i k·r)
//! u_{nk}(r)` and `Σ_G |c_G|² = 1`, **relative to the mesh point itself**, whose
//! components lie in `[0, 1)`. The plane-wave engine folds a k point into
//! `[−½, ½)` before it builds its sphere; [`run`] undoes that by shifting the
//! integer vectors, so that the periodic gauge `ψ_{n,k+G} = ψ_{nk}` holds and
//! the overlap with a neighbour across the zone boundary is a plain shift of
//! the coefficient index ([`crate::overlaps`]).
//!
//! # Where the states come from
//!
//! [`run`] diagonalises the fixed-density Kohn–Sham Hamiltonian of a converged
//! plane-wave ground state at every mesh point, with the same cutoff, grid,
//! pseudopotentials and block Davidson solver as the self-consistent run. The
//! ground state may have used any k mesh and any reduction: only its local
//! potential is read, so there is nothing to unfold. [`Bloch::new`] accepts
//! states from anywhere else — a model, another engine — and checks them.
//!
//! # Occupations
//!
//! Per state, in `[0, 1]`, without the spin degeneracy. With fixed filling the
//! lowest `N_el/2` bands are full. With smearing they are the ground state's
//! smearing function at its Fermi level, evaluated on **this** mesh: the
//! electron count they sum to is reported, and differs from the cell's by the
//! difference between the two Brillouin-zone samplings.
//!
//! A set may also carry its occupation function ([`Smearing`]): the
//! Fermi–Dirac or Gaussian function and Fermi level the occupations were
//! evaluated with. [`run`] attaches it for a ground state smeared by either;
//! [`Bloch::with_smearing`] attaches it to supplied states. It is what the
//! static response of a partially filled band needs beyond the occupations —
//! the derivative `∂f/∂ε` that the occupation difference of two states of
//! (nearly) equal energy tends to — and without it a partially filled band
//! outside a target group is refused by [`crate::polarisation`].

use std::collections::HashSet;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pbc::Lattice;
use qemicore_pw::{
    basis::Cell,
    davidson,
    hamiltonian::{self, KBlock, inner},
    occupations::Occupations,
    scf::Ground,
    species::Species,
    system::Site,
};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::linear::{invalid, numeric, unsupported};

/// Largest number of mesh points accepted.
pub const MAX_KPOINTS: usize = 4096;

/// Largest deviation from orthonormality accepted by [`Bloch::new`].
pub const ORTHONORMALITY: f64 = 1e-8;

/// Mesh and band count of a non-self-consistent run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Mesh divisions along the three reciprocal lattice vectors.
    pub mesh: [usize; 3],
    /// Number of lowest bands computed at every mesh point.
    pub bands: usize,
    /// Eigensolver controls; `None` uses those of the ground state.
    pub davidson: Option<davidson::Controls>,
}

/// The atoms behind a set of plane-wave states, kept so that pseudo-atomic
/// orbitals can serve as trial functions.
#[derive(Debug, Clone)]
pub struct Atoms {
    /// Pseudopotential species.
    pub species: Vec<Species>,
    /// Sites, each naming its species.
    pub sites: Vec<Site>,
}

/// The occupation function of a smeared set of states: `f((ε − μ)/σ)` for
/// Fermi–Dirac or Gaussian smearing of width `σ` about the Fermi level `μ`.
///
/// Only the two monotone schemes whose occupations stay in `[0, 1]` are
/// accepted: the response of a partially filled band is built from occupation
/// differences divided by energy differences, which must not change sign.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smearing {
    occupations: Occupations,
    width: f64,
    fermi_level: f64,
}

impl Smearing {
    /// The occupation function of `occupations` about `fermi_level` (Hartree).
    ///
    /// # Errors
    /// Refuses fixed filling, Methfessel–Paxton and cold smearing (not
    /// monotone, or leaving `[0, 1]`), a width that is not positive and
    /// finite, and a Fermi level that is not finite.
    pub fn new(occupations: Occupations, fermi_level: f64) -> Result<Self> {
        let width = match occupations {
            Occupations::FermiDirac { width } | Occupations::Gaussian { width } => width,
            Occupations::Fixed => {
                return Err(invalid(
                    "wannier.smearing",
                    "fixed filling has no occupation function to attach: it is the step, whose derivative is not a function",
                ));
            }
            Occupations::MethfesselPaxton { .. } | Occupations::Cold { .. } => {
                return Err(unsupported(
                    "the response of states smeared by Methfessel–Paxton or cold smearing",
                    "those occupations are not monotone in energy and can leave [0, 1]; use Fermi–Dirac or Gaussian smearing",
                ));
            }
        };
        if !(width.is_finite() && width > 0.0 && fermi_level.is_finite()) {
            return Err(invalid(
                "wannier.smearing",
                format!(
                    "a smearing width {width} Ha must be positive and finite and a Fermi level {fermi_level} Ha finite"
                ),
            ));
        }
        Ok(Self {
            occupations,
            width,
            fermi_level,
        })
    }

    /// The scheme and its width.
    #[must_use]
    pub fn occupations(&self) -> Occupations {
        self.occupations
    }

    /// The width `σ` in Hartree.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.width
    }

    /// The Fermi level `μ` in Hartree.
    #[must_use]
    pub fn fermi_level(&self) -> f64 {
        self.fermi_level
    }

    /// The occupation `f` of a state at `energy` (Hartree), by the plane-wave
    /// engine's own function.
    #[must_use]
    pub fn occupation(&self, energy: f64) -> f64 {
        self.occupations
            .state((energy - self.fermi_level) / self.width)
            .0
    }

    /// `∂f/∂ε` at `energy`, in Hartree⁻¹: `−f(1 − f)/σ` for Fermi–Dirac (from
    /// the smaller of `f` and `1 − f`), `−exp(−x²)/(σ√π)` for Gaussian
    /// smearing. Never positive.
    #[must_use]
    pub fn derivative(&self, energy: f64) -> f64 {
        let x = (energy - self.fermi_level) / self.width;
        let slope = match self.occupations {
            Occupations::FermiDirac { .. } => {
                let small = 1.0 / (x.abs().exp() + 1.0);
                -small * (1.0 - small)
            }
            _ => -(-x * x).exp() / std::f64::consts::PI.sqrt(),
        };
        slope / self.width
    }
}

/// Orthonormal Bloch states on a full uniform mesh (see the module docs).
#[derive(Debug, Clone)]
pub struct Bloch {
    lattice: Lattice,
    mesh: [usize; 3],
    grid: [usize; 3],
    eigenvalues: Vec<Vec<f64>>,
    occupations: Vec<Vec<f64>>,
    modes: Vec<Vec<[i32; 3]>>,
    coefficients: Vec<Vec<Vec<Complex>>>,
    atoms: Option<Atoms>,
    largest_residual: f64,
    smearing: Option<Smearing>,
}

/// Number of points of a mesh, refusing an empty or oversized one.
pub(crate) fn mesh_points(mesh: [usize; 3]) -> Result<usize> {
    let count = mesh
        .iter()
        .try_fold(1_usize, |total, &n| total.checked_mul(n))
        .filter(|&count| count > 0 && count <= MAX_KPOINTS);
    count.ok_or_else(|| {
        invalid(
            "wannier.mesh",
            format!("mesh {mesh:?} must have between 1 and {MAX_KPOINTS} points"),
        )
    })
}

/// Integer coordinates `(i, j, l)` of mesh point `index`.
pub(crate) fn mesh_coordinates(mesh: [usize; 3], index: usize) -> [usize; 3] {
    [
        index / (mesh[1] * mesh[2]),
        (index / mesh[2]) % mesh[1],
        index % mesh[2],
    ]
}

impl Bloch {
    /// Check and wrap states supplied by the caller.
    ///
    /// `grid` is an FFT box that holds every integer vector of `modes`
    /// strictly inside its Nyquist planes; `eigenvalues[k][n]`,
    /// `occupations[k][n]`, `modes[k][g]` and `coefficients[k][n][g]` follow
    /// the conventions of the module docs.
    ///
    /// # Errors
    /// Refuses an empty or oversized mesh, mismatched shapes, a different band
    /// count at different k points, nonfinite values, descending eigenvalues,
    /// repeated or out-of-box integer vectors, and states that are not
    /// orthonormal to [`ORTHONORMALITY`]; propagates memory exhaustion and
    /// cancellation.
    #[allow(clippy::too_many_arguments)] // The states are these seven arrays and nothing else.
    pub fn new(
        ctx: &Ctx,
        lattice: Lattice,
        mesh: [usize; 3],
        grid: [usize; 3],
        eigenvalues: Vec<Vec<f64>>,
        occupations: Vec<Vec<f64>>,
        modes: Vec<Vec<[i32; 3]>>,
        coefficients: Vec<Vec<Vec<Complex>>>,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let count = mesh_points(mesh)?;
        if eigenvalues.len() != count
            || occupations.len() != count
            || modes.len() != count
            || coefficients.len() != count
        {
            return Err(invalid(
                "wannier.bloch",
                "one entry per mesh point is required: the mesh is full, never symmetry-reduced",
            ));
        }
        let bands = eigenvalues[0].len();
        if bands == 0 {
            return Err(invalid("wannier.bloch", "at least one band is required"));
        }
        for k in 0..count {
            ctx.check_cancelled()?;
            let shaped = eigenvalues[k].len() == bands
                && occupations[k].len() == bands
                && coefficients[k].len() == bands
                && coefficients[k].iter().all(|c| c.len() == modes[k].len());
            if !shaped {
                return Err(invalid(
                    "wannier.bloch",
                    format!("mesh point {k} does not hold {bands} bands over its plane waves"),
                ));
            }
            let finite = eigenvalues[k].iter().all(|x| x.is_finite())
                && occupations[k].iter().all(|x| x.is_finite())
                && coefficients[k]
                    .iter()
                    .flatten()
                    .all(|z| z.re.is_finite() && z.im.is_finite());
            if !finite || eigenvalues[k].windows(2).any(|pair| pair[1] < pair[0]) {
                return Err(invalid(
                    "wannier.bloch",
                    format!("mesh point {k} holds nonfinite values or descending eigenvalues"),
                ));
            }
            let mut seen = HashSet::with_capacity(modes[k].len());
            for n in &modes[k] {
                let inside = (0..3).all(|a| 2 * (n[a].unsigned_abs() as usize) < grid[a].max(1));
                if !inside || !seen.insert(*n) {
                    return Err(invalid(
                        "wannier.bloch",
                        format!(
                            "mesh point {k} repeats a plane wave or holds one outside the grid"
                        ),
                    ));
                }
            }
            for a in 0..bands {
                for b in 0..=a {
                    let overlap = inner(&coefficients[k][a], &coefficients[k][b]);
                    let target = if a == b { 1.0 } else { 0.0 };
                    if (overlap.re - target).abs() > ORTHONORMALITY
                        || overlap.im.abs() > ORTHONORMALITY
                    {
                        return Err(invalid(
                            "wannier.bloch",
                            format!("bands {a} and {b} at mesh point {k} are not orthonormal"),
                        ));
                    }
                }
            }
        }
        Ok(Self {
            lattice,
            mesh,
            grid,
            eigenvalues,
            occupations,
            modes,
            coefficients,
            atoms: None,
            largest_residual: 0.0,
            smearing: None,
        })
    }

    /// The same states with their occupation function attached: every
    /// occupation becomes exactly `smearing.occupation(ε)`.
    ///
    /// # Errors
    /// Refuses a set any of whose occupations differs from the function by
    /// more than [`crate::polarisation::OCCUPATION_TOLERANCE`]: the function
    /// must be the one the occupations came from.
    pub fn with_smearing(mut self, smearing: Smearing) -> Result<Self> {
        for (k, (energies, occupations)) in self
            .eigenvalues
            .iter()
            .zip(&mut self.occupations)
            .enumerate()
        {
            for (band, (&energy, occupation)) in
                energies.iter().zip(occupations.iter_mut()).enumerate()
            {
                let exact = smearing.occupation(energy);
                if (exact - *occupation).abs() > crate::polarisation::OCCUPATION_TOLERANCE {
                    return Err(invalid(
                        "wannier.smearing",
                        format!(
                            "band {band} at mesh point {k} has occupation {occupation}, not the {exact} of the smearing function at its energy {energy} Ha"
                        ),
                    ));
                }
                *occupation = exact;
            }
        }
        self.smearing = Some(smearing);
        Ok(self)
    }

    /// The occupation function, when one is attached.
    #[must_use]
    pub fn smearing(&self) -> Option<Smearing> {
        self.smearing
    }

    /// The direct lattice.
    #[must_use]
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }

    /// The cell with its reciprocal basis.
    #[must_use]
    pub fn cell(&self) -> Cell {
        Cell::new(self.lattice)
    }

    /// Mesh divisions.
    #[must_use]
    pub fn mesh(&self) -> [usize; 3] {
        self.mesh
    }

    /// FFT box of one cell.
    #[must_use]
    pub fn grid(&self) -> [usize; 3] {
        self.grid
    }

    /// Number of mesh points.
    #[must_use]
    pub fn kpoints(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Number of bands at every mesh point.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.eigenvalues[0].len()
    }

    /// Reciprocal fractional coordinates of mesh point `index`, in `[0, 1)`.
    #[must_use]
    pub fn kpoint(&self, index: usize) -> [f64; 3] {
        let c = mesh_coordinates(self.mesh, index);
        std::array::from_fn(|a| c[a] as f64 / self.mesh[a] as f64)
    }

    /// Eigenvalues in Hartree at mesh point `k`, ascending.
    #[must_use]
    pub fn eigenvalues(&self, k: usize) -> &[f64] {
        &self.eigenvalues[k]
    }

    /// Occupations per state at mesh point `k`.
    #[must_use]
    pub fn occupations(&self, k: usize) -> &[f64] {
        &self.occupations[k]
    }

    /// Integer reciprocal vectors of the plane waves at mesh point `k`.
    #[must_use]
    pub fn modes(&self, k: usize) -> &[[i32; 3]] {
        &self.modes[k]
    }

    /// Coefficients of band `band` at mesh point `k`, in the order of
    /// [`Self::modes`].
    #[must_use]
    pub fn coefficients(&self, k: usize, band: usize) -> &[Complex] {
        &self.coefficients[k][band]
    }

    /// The atoms, for states that came from [`run`].
    #[must_use]
    pub fn atoms(&self) -> Option<&Atoms> {
        self.atoms.as_ref()
    }

    /// Largest eigenpair residual norm of the run that produced the states,
    /// in Hartree; zero for supplied states.
    #[must_use]
    pub fn largest_residual(&self) -> f64 {
        self.largest_residual
    }

    /// Electrons per cell the occupations sum to on this mesh, with a spin
    /// degeneracy of two.
    #[must_use]
    pub fn electrons(&self) -> f64 {
        let mut total = 0.0;
        for per_k in &self.occupations {
            for f in per_k {
                total += f;
            }
        }
        2.0 * total / self.kpoints() as f64
    }
}

/// Compute the lowest `controls.bands` Kohn–Sham states of `ground` at every
/// point of the full mesh `controls.mesh`, at its fixed self-consistent
/// potential.
///
/// # Errors
/// Refuses a spin-polarised ground state, one with a Hubbard term, one from a
/// meta-GGA functional, a slab, an
/// unconverged ground state, an empty or oversized mesh, more bands than the
/// eigensolver or the smallest basis holds, and any eigenpair that misses the
/// eigensolver tolerance; propagates memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // Refusals, one eigenproblem per mesh point, then occupations, in order.
pub fn run(ctx: &Ctx, ground: &Ground, controls: &Controls) -> Result<Bloch> {
    ctx.check_cancelled()?;
    let potentials = ground.effective_potential();
    if potentials.len() != 1 {
        return Err(unsupported(
            "Wannier functions of a spin-polarised ground state",
            "only one doubly occupied set of bands is implemented; run the ground state unpolarised",
        ));
    }
    if ground.hubbard_potential().is_some() {
        return Err(unsupported(
            "Wannier functions of a DFT+U ground state",
            "the Hubbard term is not carried into the non-self-consistent Hamiltonian here",
        ));
    }
    if ground.kinetic_potential().is_some() {
        return Err(unsupported(
            "Wannier functions of a meta-GGA ground state",
            "the non-multiplicative kinetic-energy-density term of the Hamiltonian is not carried \
             into the non-self-consistent Hamiltonian here, so the bands would silently be those \
             of a different operator; run the ground state with an LDA or GGA functional",
        ));
    }
    let system = ground.system();
    if system.periodic() != [true; 3] {
        return Err(unsupported(
            "Wannier functions of a slab",
            "the sawtooth of the dipole correction is not lattice-periodic; use a cell periodic in all three directions with vacuum",
        ));
    }
    if !ground.converged {
        return Err(invalid(
            "wannier.ground",
            "the ground state did not converge; Bloch states of an unconverged potential are refused",
        ));
    }
    let count = mesh_points(controls.mesh)?;
    if controls.bands == 0 {
        return Err(invalid("wannier.bands", "at least one band is required"));
    }
    let cell = *system.cell();
    let reference = ground.settings().reference_lattice.map_or(cell, Cell::new);
    let davidson_controls = controls.davidson.unwrap_or(ground.settings().davidson);
    let potential = &potentials[0];
    let mesh = controls.mesh;
    let solved: Vec<(Vec<[i32; 3]>, davidson::Solution)> = (0..count)
        .into_par_iter()
        .map(|index| {
            let c = mesh_coordinates(mesh, index);
            let k: [f64; 3] = std::array::from_fn(|a| c[a] as f64 / mesh[a] as f64);
            let block = KBlock::new(
                ctx,
                &cell,
                &reference,
                system.grid(),
                k,
                system.cutoff(),
                system.species(),
                system.sites(),
            )?;
            let sphere = block.sphere();
            let start = davidson::start_vectors(
                ctx.seed(),
                index as u64,
                sphere.kinetic(),
                controls.bands,
            )?;
            let solution = davidson::run(
                ctx,
                &|vectors| hamiltonian::run(ctx, system.grid(), &block, potential, vectors),
                sphere.kinetic(),
                start,
                davidson_controls,
            )?;
            if !solution.converged {
                let worst = solution.residuals.iter().copied().fold(0.0, f64::max);
                return Err(numeric(
                    "qemicore_wannier::bloch::run",
                    format!(
                        "mesh point {index} left a residual of {worst:e} Ha after {} cycles (tolerance {:e})",
                        solution.iterations, davidson_controls.tolerance
                    ),
                ));
            }
            // The engine folded k into [−½, ½); the periodic part relative to
            // the mesh point itself has every integer vector shifted back.
            let folded = sphere.k();
            #[allow(clippy::cast_possible_truncation)] // The fold moves a component by at most one.
            let shift: [i32; 3] = std::array::from_fn(|a| (k[a] - folded[a]).round() as i32);
            let modes = sphere
                .modes()
                .iter()
                .map(|n| std::array::from_fn(|a| n[a] - shift[a]))
                .collect();
            Ok((modes, solution))
        })
        .collect::<Result<_>>()?;
    let width = ground.settings().occupations.width();
    let fermi = ground.fermi_levels.first().copied().unwrap_or(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // Checked against the count just below.
    let filled = (0.5 * ground.electrons).round() as usize;
    if width.is_none() && (2.0 * filled as f64 - ground.electrons).abs() > 1e-8 {
        return Err(invalid(
            "wannier.ground",
            "fixed occupations need an even number of electrons",
        ));
    }
    let mut largest_residual: f64 = 0.0;
    let mut eigenvalues = Vec::with_capacity(count);
    let mut occupations = Vec::with_capacity(count);
    let mut modes = Vec::with_capacity(count);
    let mut coefficients = Vec::with_capacity(count);
    for (k_modes, solution) in solved {
        for r in &solution.residuals {
            largest_residual = largest_residual.max(*r);
        }
        let filling: Vec<f64> = solution
            .eigenvalues
            .iter()
            .enumerate()
            .map(|(band, &energy)| match width {
                None => f64::from(u8::from(band < filled)),
                Some(sigma) => {
                    ground
                        .settings()
                        .occupations
                        .state((energy - fermi) / sigma)
                        .0
                }
            })
            .collect();
        occupations.push(filling);
        eigenvalues.push(solution.eigenvalues);
        modes.push(k_modes);
        coefficients.push(solution.vectors);
    }
    let mut out = Bloch::new(
        ctx,
        cell.lattice(),
        mesh,
        system.grid().dims(),
        eigenvalues,
        occupations,
        modes,
        coefficients,
    )?;
    out.atoms = Some(Atoms {
        species: system.species().to_vec(),
        sites: system.sites().to_vec(),
    });
    out.largest_residual = largest_residual;
    // The occupations above are exactly this function's values.
    out.smearing = match ground.settings().occupations {
        scheme @ (Occupations::FermiDirac { .. } | Occupations::Gaussian { .. }) => {
            Some(Smearing::new(scheme, fermi)?)
        }
        _ => None,
    };
    Ok(out)
}
