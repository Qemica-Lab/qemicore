//! Density-functional perturbation theory at `q = Γ` for insulators: the
//! electronic dielectric tensor `ε∞`, Born effective charges `Z*` and the
//! force constants of the zone centre, from the linear response of a
//! converged ground state of [`crate::scf`].
//!
//! # The Sternheimer equation
//!
//! A perturbation `λ` changes the self-consistent potential by `ΔV_SCF`; the
//! first-order change of an occupied state, projected on the empty manifold,
//! solves (Baroni et al. 2001, eq. 30)
//!
//! `(H − ε_v + α P_v) |Δψ_v⟩ = −P_c ΔV_SCF |ψ_v⟩`,
//!
//! one linear system per occupied state and k point, solved by
//! preconditioned conjugate gradients (`dfpt::sternheimer`); only occupied states
//! enter. The density response is `Δn = Σ_k w_k f Σ_v 2 Re ψ_v* Δψ_v`
//! (eq. 23 with the spin factor in `f = 2`), and the potential response
//! `ΔV_SCF = ΔV_bare + ΔV_H[Δn] + ΔV_xc[Δn + Δρ_core]` (eq. 27) closes the
//! loop: the input density change is mixed by the Pulay step of
//! [`crate::mixing`] until `∫|Δn_out − Δn_in|` falls below
//! [`Settings::density_tolerance`]. The exchange–correlation kernel is the
//! analytic derivative of the potential the grid carries, local or
//! gradient-corrected (`dfpt::kernel`). Projecting on the conduction manifold
//! loses nothing for an insulator: the occupied–occupied part of `Δψ` is a
//! rotation of the occupied manifold and changes neither the density nor any
//! second derivative below.
//!
//! Before the solves, the occupied states of each k point are rotated to the
//! eigenvectors of their own subspace Hamiltonian with the ground state's
//! output potential, so that `ε_v` and `ψ_v` belong to the operator the
//! equation is written with; the largest remaining residual
//! `‖(H − ε_v)ψ_v‖` is reported ([`Report::ground_residual`]).
//!
//! # Atomic displacements and the force constants at Γ
//!
//! Moving atom `κ` along `α` in every cell changes the local
//! pseudopotential, the model core density and the nonlocal projectors
//! (`dfpt::perturbation`). The force constants are the second derivatives of the
//! energy (eqs. 21–22 and 85–86),
//!
//! `Φ_κα,κ′β = ∫ ∂_κα V_loc Δn^κ′β + Σ w f 2 Re ⟨Δψ^κ′β|∂_κα V_NL|ψ⟩ + ∫ ∂_κα ρ_core ΔV_xc^κ′β`
//! `         + δ_κκ′ [∫ n ∂²V_loc + Σ w f ⟨ψ|∂²V_NL|ψ⟩ + ∫ v_xc ∂²ρ_core] + Φ^ion`,
//!
//! with `ΔV_xc^κ′β` the exchange–correlation response to `Δn^κ′β` plus the
//! moving core density, and `Φ^ion` the Ewald second derivatives
//! ([`ewald`]). They are the exact second derivatives of the energy
//! [`crate::scf`] evaluates on its grid — the derivatives of the forces of
//! [`crate::forces`] — so they agree with finite differences of those forces
//! at any cutoff. That energy is not translation invariant (the
//! exchange–correlation energy is a grid sum), so the acoustic sum rule
//! `Σ_κ′ Φ_κα,κ′β = 0` holds only to the grid's resolution: its largest
//! violation is reported, and nothing is imposed here.
//!
//! # The electric field
//!
//! A homogeneous field `E` adds `E·r` to the electrons' potential energy.
//! Its conduction-manifold matrix elements are those of `i ∂/∂k`
//! (eq. 37 with `[H, r] = −i ∂H/∂k`): `P_c r |ψ_v⟩ = i P_c |∂_k u_v⟩`, where
//! `P_c |∂_k u_v⟩` solves its own Sternheimer equation with the right-hand
//! side `−P_c (∂H(k)/∂k) |u_v⟩` — the kinetic `k+G` and the derivative of the
//! nonlocal projectors, which is the commutator `[V_NL, r]`. The field is
//! the screened, macroscopic one: the response loop feeds back only the
//! microscopic (`G ≠ 0`) Hartree potential and the exchange–correlation
//! potential (eqs. 46–47). Then
//!
//! `ε∞_αβ = δ_αβ − (8π/Ω) Σ_k w_k f Σ_v Im ⟨∂_α u_v|Δψ_v^β⟩` (eq. 49),
//!
//! `Z*_κ,γβ = ∂F_κβ/∂E_γ = Z_κ δ_γβ − ∂²E_el/∂E_γ ∂u_κβ`, the mixed
//! derivative taken from the field responses with the displacement
//! operators of the force constants. When a displacement is computed as
//! well, the same charges follow from its response,
//! `Z*_κ,γβ = Ω ∂P_γ/∂u_κβ = Z_κ δ_γβ − 2 Σ_k w_k f Σ_v Im ⟨∂_γ u_v|Δψ_v^κβ⟩`,
//! and [`Column::born_charges`] carries them: the two routes agree to the
//! convergence of the responses. The acoustic sum rule
//! of the charges, `Σ_κ Z*_κ = 0`, is not imposed; its largest violation is
//! [`Dielectric::neutrality_defect`].
//!
//! # Error terms
//!
//! Every result is converged in the k mesh and the cutoff of the ground
//! state it is computed from and in nothing else. Neither incompleteness is
//! estimated here: `ε∞` in particular converges slowly with the k mesh (its
//! sum carries the cube of the direct gap in the denominator), and a
//! convergence ladder is the caller's. The responses are converged to
//! [`Settings::density_tolerance`] and the conjugate-gradient residual to
//! [`Settings::solver_tolerance`]; the achieved values are reported per
//! perturbation ([`Convergence`]) and are not propagated into the results.
//! [`OMITTED`] lists all of this on every [`Report`].
//!
//! # What is not here
//!
//! - **Metals.** Smeared occupations would need the occupation response of
//!   de Gironcoli's scheme and, at Γ, the shift of the Fermi level; refused
//!   by name, as is a closed gap met during the solve.
//! - **`q ≠ Γ`** in this driver: refused by name. The dynamical matrix at a
//!   finite wave vector, with the states at `k+q` and their own Sternheimer
//!   equations, is `dfpt::phonon`; dispersions follow from those matrices on a
//!   grid (`qemicore_opt::phonons::reciprocal`) or from finite-displacement
//!   supercells (`qemicore_opt::phonons`).
//! - **Dynamical quadrupoles** are `dfpt::quadrupole`'s: finite differences
//!   in `q` of the charge response at small `q` under short-circuit
//!   conditions.
//! - **Hybrid, meta-GGA and nonlocal-correlation functionals**, refused by
//!   name: their kernels (exact exchange, the `τ` response, the VV10 kernel)
//!   are not implemented.
//! - **Collinear and non-collinear spin, DFT+U, slabs and space-group
//!   reduced meshes**, refused by name: the first two need spin-resolved or occupation-matrix
//!   responses, a slab's field is not that of a bulk crystal, and a reduced
//!   mesh would need each perturbation's response symmetrised by the
//!   operations that map it to the others.
//! - **Third-order and Raman quantities**, strain perturbations (elastic
//!   and piezoelectric tensors) and the frequency-dependent dielectric
//!   function.

pub mod ewald;
mod kernel;
mod perturbation;
pub mod phonon;
pub mod quadrupole;
mod sternheimer;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_dft::functional::Functional;
use qemicore_tensor::{complex::Complex, dense::Matrix, fft::Direction, hermitian, reduce};
use rayon::prelude::*;

pub use kernel::Kernel;

use crate::{
    basis::{DenseGrid, invalid, unsupported},
    hamiltonian::{self, KBlock, inner},
    mixing::{self, Mixer},
    occupations::Occupations,
    scf::{Ground, Spin},
    symmetry::Symmetry,
    xc,
};

/// Smallest direct gap accepted at any k point where an empty band was
/// computed, in Hartree.
pub const GAP_FLOOR: f64 = 1e-3;

/// What every [`Report`] does not contain or estimate.
pub const OMITTED: [&str; 4] = [
    "k-mesh incompleteness: every response sum runs over the ground state's k mesh, and the dielectric tensor in particular converges slowly with it; not estimated",
    "plane-wave cutoff incompleteness of the ground state and of the first-order wavefunctions, which share its basis; not estimated",
    "incomplete self-consistency of the responses, bounded by the density tolerance and the conjugate-gradient residual reported per perturbation; not propagated into the results",
    "the grid's breaking of translation invariance: the acoustic sum rules of the force constants and of the Born charges hold only to the exchange-correlation grid's resolution; their violations are reported and nothing is imposed",
];

/// Controls of the response cycles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Convergence threshold on `∫|Δn_out − Δn_in|` per unit perturbation
    /// (electrons per Bohr for a displacement, per atomic unit of field for
    /// an electric field).
    pub density_tolerance: f64,
    /// Largest number of response cycles per perturbation.
    pub max_iterations: u32,
    /// Residual norm the conjugate-gradient solve of the final cycle must
    /// reach for every state.
    pub solver_tolerance: f64,
    /// Largest number of conjugate-gradient iterations per solve.
    pub max_solver_iterations: u32,
    /// Pulay mixing of the input density change. Kerker damping is not
    /// needed for an insulator and is off by default.
    pub mixing: mixing::Controls,
    /// Which response potential is fed back.
    pub kernel: Kernel,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            density_tolerance: 1e-8,
            max_iterations: 60,
            solver_tolerance: 1e-10,
            max_solver_iterations: 400,
            mixing: mixing::Controls {
                alpha: 0.7,
                kerker: 0.0,
                history: 8,
                ..mixing::Controls::default()
            },
            kernel: Kernel::Full,
        }
    }
}

/// Which perturbations to compute.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Request {
    /// The phonon wave vector in reduced coordinates of the reciprocal
    /// lattice. [`run`] treats Γ only and refuses anything else by name;
    /// [`phonon::run`] takes any wave vector.
    pub q: [f64; 3],
    /// The three Cartesian electric fields: `ε∞` and the Born charges.
    pub electric_field: bool,
    /// Atomic displacements `(atom, Cartesian axis)`: columns of the force
    /// constants.
    pub displacements: Vec<(usize, usize)>,
}

impl Request {
    /// Every perturbation of a cell with `atoms` atoms: the field and all
    /// `3 × atoms` displacements.
    #[must_use]
    pub fn all(atoms: usize) -> Self {
        Self {
            q: [0.0; 3],
            electric_field: true,
            displacements: (0..atoms)
                .flat_map(|a| (0..3).map(move |x| (a, x)))
                .collect(),
        }
    }

    /// Every displacement of a cell with `atoms` atoms at the phonon wave
    /// vector `q`, without the field: the request of [`phonon::run`].
    #[must_use]
    pub fn phonon(q: [f64; 3], atoms: usize) -> Self {
        Self {
            q,
            electric_field: false,
            ..Self::all(atoms)
        }
    }
}

/// How one perturbation converged.
#[derive(Debug, Clone, PartialEq)]
pub struct Convergence {
    /// `d/dk x`, `field x`, `atom 1 y`, ….
    pub perturbation: String,
    /// Response cycles (one for a `d/dk` solve or independent particles).
    pub iterations: u32,
    /// Final `∫|Δn_out − Δn_in|`; zero for a `d/dk` solve.
    pub density_residual: f64,
    /// Largest conjugate-gradient residual norm of the final cycle.
    pub solver_residual: f64,
    /// Conjugate-gradient iterations over all cycles and states.
    pub solver_iterations: u64,
}

/// The response to a homogeneous electric field.
#[derive(Debug, Clone, PartialEq)]
pub struct Dielectric {
    /// The electronic (clamped-ion) dielectric tensor `ε∞`, Cartesian.
    pub epsilon: [[f64; 3]; 3],
    /// `Z*_κ,γβ = ∂F_κβ/∂E_γ` per atom, rows indexed by the field `γ`, in
    /// elementary charges: the convention of `qemicore_opt::phonons::non_analytic`.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// Largest `|Σ_κ Z*_κ,γβ|`.
    pub neutrality_defect: f64,
}

/// One column of the force constants at Γ: the response to moving one atom
/// along one axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// The moved atom.
    pub atom: usize,
    /// The Cartesian axis it moves along.
    pub axis: usize,
    /// `Φ_κα,(atom,axis)` in Hartree/Bohr², indexed `3κ + α`.
    pub values: Vec<f64>,
    /// The ion–ion (Ewald) part of `values`.
    pub ionic: Vec<f64>,
    /// `Z*_(atom),γ(axis)` for `γ = x, y, z` from this displacement's
    /// response, `Ω ∂P_γ/∂u`, when the field was requested as well: the
    /// second route to the charges of [`Dielectric::born_charges`].
    pub born_charges: Option<[f64; 3]>,
}

/// Force constants at Γ.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceConstants {
    /// The computed columns, in request order.
    pub columns: Vec<Column>,
    /// When every column was requested: the `3N × 3N` matrix, row-major,
    /// made exactly symmetric by averaging the two triangles.
    pub matrix: Option<Vec<f64>>,
    /// Largest `|Φ_ij − Φ_ji|` before the averaging; zero without the matrix.
    pub asymmetry: f64,
    /// Largest `|Σ_κ Φ_κα,(atom,axis)|` over the computed columns: the
    /// acoustic sum rule's violation, in Hartree/Bohr².
    pub acoustic_defect: f64,
}

/// The results of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// `ε∞` and `Z*`, when the field was requested.
    pub dielectric: Option<Dielectric>,
    /// The requested columns of the force constants.
    pub force_constants: Option<ForceConstants>,
    /// Every perturbation, in the order solved.
    pub convergence: Vec<Convergence>,
    /// Smallest direct gap over the k points that carry an empty band, in
    /// Hartree; `None` when the ground state computed no empty band.
    pub direct_gap: Option<f64>,
    /// Largest `‖(H − ε_v)ψ_v‖` of the occupied states after their subspace
    /// rotation: how far the ground state is from the operator the
    /// responses use.
    pub ground_residual: f64,
    /// What the results neither contain nor estimate ([`OMITTED`]).
    pub omitted: Vec<String>,
}

/// The occupied states of one k point, ready for the solves.
struct Point<'a> {
    block: &'a KBlock,
    bands: Vec<Vec<Complex>>,
    energies: Vec<f64>,
    /// `w_k f`: the k weight times the spin degeneracy.
    weight: f64,
    shift: f64,
    real: Vec<Vec<[f64; 2]>>,
    precondition: Vec<Vec<f64>>,
}

struct Prepared<'a> {
    ground: &'a Ground,
    grid: &'a DenseGrid,
    potential: &'a [f64],
    points: Vec<Point<'a>>,
    response: kernel::Response<'a>,
}

/// One perturbation's bare operator.
struct Bare<'b> {
    label: String,
    local: Option<&'b [f64]>,
    core: Option<&'b [f64]>,
    /// `[k][v]` vectors added to `ΔV|ψ_v⟩`; empty for none.
    vectors: &'b [Vec<Vec<Complex>>],
}

/// One perturbation's converged response.
struct Solution {
    psi: Vec<Vec<Vec<Complex>>>,
    density: Vec<f64>,
    xc: Vec<f64>,
    convergence: Convergence,
}

/// The operators of moving one atom along one axis.
struct Displacement {
    local: Vec<f64>,
    core: Option<Vec<f64>>,
    nonlocal: Vec<Vec<Vec<Complex>>>,
}

fn refuse(what: impl Into<String>, hint: &str) -> QError {
    unsupported(what, hint)
}

/// Refuse what this module does not treat.
fn check(ctx: &Ctx, ground: &Ground, functional: &dyn Functional) -> Result<()> {
    crate::forces::require_converged(ground, "density-functional perturbation theory")?;
    crate::exchange::require_semilocal(ground, "density-functional perturbation theory")?;
    if ground.solvation.is_some() {
        return Err(refuse(
            "density-functional perturbation theory in a continuum solvent",
            "the linear response of the generalised Poisson equation (the density dependence of the dielectric under a perturbation) is not implemented; compute the response in vacuum, or finite differences of solvated forces",
        ));
    }
    if functional.exact_exchange() != 0.0 || functional.range_separation().is_some() {
        return Err(refuse(
            format!(
                "density-functional perturbation theory with hybrid functional {}",
                functional.name()
            ),
            "the exact-exchange response kernel is not implemented; use a local or gradient-corrected functional",
        ));
    }
    if functional.needs_kinetic() {
        return Err(refuse(
            format!(
                "density-functional perturbation theory with meta-GGA functional {}",
                functional.name()
            ),
            "the response of the kinetic-energy density is not implemented; use a local or gradient-corrected functional",
        ));
    }
    if functional.nonlocal_correlation().is_some() {
        return Err(refuse(
            format!(
                "density-functional perturbation theory with nonlocal correlation ({})",
                functional.name()
            ),
            "the VV10 response kernel is not implemented",
        ));
    }
    let settings = ground.settings();
    if settings.occupations != Occupations::Fixed {
        return Err(refuse(
            "density-functional perturbation theory of a metal or of smeared occupations",
            "only insulators with fixed occupations are treated; the occupation response and Fermi-level shift of a metal are not implemented",
        ));
    }
    if settings.spin == Spin::NonCollinear {
        return Err(refuse(
            "non-collinear density-functional perturbation theory",
            "the response of spinor bands and of the magnetisation is not implemented; only unpolarised ground states are treated",
        ));
    }
    if settings.spin != Spin::Unpolarised {
        return Err(refuse(
            "spin-polarised density-functional perturbation theory",
            "only unpolarised ground states are treated",
        ));
    }
    if settings.hubbard.iter().any(Option::is_some) {
        return Err(refuse(
            "density-functional perturbation theory with a Hubbard U",
            "the occupation-matrix response of DFT+U is not implemented",
        ));
    }
    if ground.system().slab().is_some() {
        return Err(refuse(
            "density-functional perturbation theory of a slab",
            "cells periodic in all three directions are treated",
        ));
    }
    if settings.symmetry != Symmetry::TimeReversal || ground.reduction().is_some() {
        return Err(refuse(
            "density-functional perturbation theory on a space-group reduced k mesh",
            "the responses are not symmetrised; run the ground state with Symmetry::TimeReversal",
        ));
    }
    // The functional must be the ground state's: its potential is the one the
    // kernel differentiates.
    let system = ground.system();
    let evaluated = xc::evaluate(
        ctx,
        functional,
        &system.cell,
        &system.grid,
        &ground.density,
        system.core.as_deref(),
    )?;
    let scale = ground.xc_potential[0]
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let difference = evaluated.potential[0]
        .iter()
        .zip(&ground.xc_potential[0])
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    if difference > 1e-10 * scale.max(1.0) {
        return Err(invalid(
            "pw.dfpt.functional",
            format!(
                "{} does not reproduce the ground state's exchange-correlation potential (difference {difference:e}); pass the functional the ground state was computed with",
                functional.name()
            ),
        ));
    }
    Ok(())
}

/// Place a band on the grid and return `(1/N) Σ_G c_G exp(i (k+G)·r)`
/// without the Bloch phase.
fn to_grid(ctx: &Ctx, grid: &DenseGrid, block: &KBlock, band: &[Complex]) -> Result<Vec<[f64; 2]>> {
    let mut field = vec![[0.0, 0.0]; grid.len()];
    for (c, &index) in band.iter().zip(block.sphere().grid_index()) {
        field[index] = c.to_pair();
    }
    grid.transform(ctx, &field, Direction::Inverse)
}

/// `V ψ` on the sphere for a real field `V` and a band already on the grid.
fn multiply(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    real: &[[f64; 2]],
    field: &[f64],
) -> Result<Vec<Complex>> {
    let product: Vec<[f64; 2]> = real
        .iter()
        .zip(field)
        .map(|(z, &v)| [z[0] * v, z[1] * v])
        .collect();
    let back = grid.transform(ctx, &product, Direction::Forward)?;
    Ok(block
        .sphere()
        .grid_index()
        .iter()
        .map(|&index| Complex::from_pair(back[index]))
        .collect())
}

/// Rotate the occupied states of every k point to their subspace
/// eigenvectors and collect what the solves need.
#[allow(clippy::type_complexity)] // The points, the residual and the gap, built together.
#[allow(clippy::too_many_lines)] // Occupation checks, the subspace rotation and the solver data of one k point.
#[allow(clippy::needless_range_loop)] // The subspace matrix is indexed by band pairs.
fn prepare<'a>(ctx: &Ctx, ground: &'a Ground) -> Result<(Vec<Point<'a>>, f64, Option<f64>)> {
    let grid = &ground.system.grid;
    let potential = &ground.effective[0];
    let built: Vec<(Point<'a>, f64, Option<f64>)> = (0..ground.blocks.len())
        .into_par_iter()
        .map(|k| -> Result<(Point<'a>, f64, Option<f64>)> {
            let block = &ground.blocks[k];
            let weights = &ground.weights[k][0];
            let occupied = weights.iter().take_while(|&&w| w > 0.0).count();
            let full = 2.0 * ground.kpoints[k].weight;
            if occupied == 0
                || weights[occupied..].iter().any(|&w| w != 0.0)
                || weights[..occupied]
                    .iter()
                    .any(|&w| (w - full).abs() > 1e-12 * full)
            {
                return Err(refuse(
                    "density-functional perturbation theory with partially occupied bands",
                    "only insulators with every band either full or empty are treated",
                ));
            }
            let bands: Vec<Vec<Complex>> = ground.vectors[k][0][..occupied].to_vec();
            let images = hamiltonian::run(ctx, grid, block, potential, &bands)?;
            let mut subspace = Matrix::<Complex>::zeros(occupied, occupied);
            for i in 0..occupied {
                for j in 0..occupied {
                    subspace.set(i, j, inner(&bands[i], &images[j]));
                }
            }
            // Exactly Hermitian before the eigensolver.
            for i in 0..occupied {
                for j in 0..i {
                    let mean = (subspace.get(i, j) + subspace.get(j, i).conj()).scale(0.5);
                    subspace.set(i, j, mean);
                    subspace.set(j, i, mean.conj());
                }
                subspace.set(i, i, Complex::real(subspace.get(i, i).re));
            }
            let (energies, vectors) = hermitian::eigh(ctx, &subspace)?;
            let rotate = |source: &[Vec<Complex>]| -> Vec<Vec<Complex>> {
                (0..occupied)
                    .map(|j| {
                        let mut out = vec![Complex::ZERO; source[0].len()];
                        for (i, band) in source.iter().enumerate() {
                            let u = vectors.get(i, j);
                            for (o, c) in out.iter_mut().zip(band) {
                                *o += *c * u;
                            }
                        }
                        out
                    })
                    .collect()
            };
            let bands = rotate(&bands);
            let images = rotate(&images);
            let mut residual = 0.0_f64;
            for ((band, image), &e) in bands.iter().zip(&images).zip(&energies) {
                let norm: f64 = band
                    .iter()
                    .zip(image)
                    .map(|(c, h)| (*h - c.scale(e)).norm_sqr())
                    .sum();
                residual = residual.max(norm.sqrt());
            }
            let lowest = energies.first().copied().unwrap_or(0.0);
            let highest = energies.last().copied().unwrap_or(0.0);
            let gap = ground.kpoints[k].eigenvalues[0]
                .get(occupied)
                .map(|&empty| empty - highest);
            let real = bands
                .iter()
                .map(|b| to_grid(ctx, grid, block, b))
                .collect::<Result<Vec<_>>>()?;
            let precondition = bands
                .iter()
                .map(|b| sternheimer::preconditioner(block, b))
                .collect();
            Ok((
                Point {
                    block,
                    bands,
                    energies,
                    weight: full,
                    shift: 2.0 * (highest - lowest) + 0.05,
                    real,
                    precondition,
                },
                residual,
                gap,
            ))
        })
        .collect::<Result<_>>()?;
    let mut points = Vec::with_capacity(built.len());
    let mut residual = 0.0_f64;
    let mut gap: Option<f64> = None;
    for (point, r, g) in built {
        residual = residual.max(r);
        if let Some(g) = g {
            gap = Some(gap.map_or(g, |old| old.min(g)));
        }
        points.push(point);
    }
    if let Some(g) = gap
        && g < GAP_FLOOR
    {
        return Err(refuse(
            format!(
                "density-functional perturbation theory of a state with a direct gap of {g:.3e} Ha"
            ),
            "the gap at some k point is below 1e-3 Ha: a metal or a closed gap, which the insulating equations do not treat",
        ));
    }
    Ok((points, residual, gap))
}

impl Prepared<'_> {
    fn element(&self) -> f64 {
        self.ground.system.cell.volume() / self.grid.len() as f64
    }

    /// `Σ_k w_k f Σ_v 2 Re ψ_v*(r) Δψ_v(r)` on the grid.
    fn density(&self, ctx: &Ctx, psi: &[Vec<Vec<Complex>>]) -> Result<Vec<f64>> {
        let n = self.grid.len();
        let scale = n as f64;
        let factor_volume = scale * scale / self.ground.system.cell.volume();
        let parts: Vec<Vec<f64>> = self
            .points
            .par_iter()
            .zip(psi)
            .map(|(point, deltas)| -> Result<Vec<f64>> {
                let mut out = vec![0.0; n];
                let factor = 2.0 * point.weight * factor_volume;
                for (real, delta) in point.real.iter().zip(deltas) {
                    let changed = to_grid(ctx, self.grid, point.block, delta)?;
                    for ((o, a), b) in out.iter_mut().zip(real).zip(&changed) {
                        *o += factor * (a[0] * b[0] + a[1] * b[1]);
                    }
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let mut total = vec![0.0; n];
        for part in &parts {
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        }
        Ok(total)
    }

    /// Solve every state's equation for the right-hand sides `−P_c(V ψ + b)`
    /// with a local field `V` and vectors `b`, warm-started from `psi`.
    fn solve_all(
        &self,
        ctx: &Ctx,
        local: Option<&[f64]>,
        vectors: &[Vec<Vec<Complex>>],
        psi: &[Vec<Vec<Complex>>],
        tolerance: f64,
        settings: &Settings,
    ) -> Result<(Vec<Vec<Vec<Complex>>>, u64, f64)> {
        let tasks: Vec<(usize, usize)> = self
            .points
            .iter()
            .enumerate()
            .flat_map(|(k, p)| (0..p.bands.len()).map(move |v| (k, v)))
            .collect();
        let solved: Vec<(Vec<Complex>, sternheimer::Solved)> = tasks
            .par_iter()
            .map(|&(k, v)| {
                let point = &self.points[k];
                let mut rhs = match local {
                    Some(field) => multiply(ctx, self.grid, point.block, &point.real[v], field)?,
                    None => vec![Complex::ZERO; point.bands[v].len()],
                };
                if let Some(extra) = vectors.get(k).and_then(|b| b.get(v)) {
                    for (r, e) in rhs.iter_mut().zip(extra) {
                        *r += *e;
                    }
                }
                sternheimer::conduction(&point.bands, &mut rhs);
                for r in &mut rhs {
                    *r = -*r;
                }
                let occupied = sternheimer::Occupied {
                    block: point.block,
                    bands: &point.bands,
                    shift: point.shift,
                };
                sternheimer::solve(
                    ctx,
                    self.grid,
                    self.potential,
                    &occupied,
                    point.energies[v],
                    &rhs,
                    &point.precondition[v],
                    psi[k][v].clone(),
                    tolerance,
                    settings.max_solver_iterations,
                )
            })
            .collect::<Result<_>>()?;
        let mut out: Vec<Vec<Vec<Complex>>> = self
            .points
            .iter()
            .map(|p| Vec::with_capacity(p.bands.len()))
            .collect();
        let mut iterations = 0_u64;
        let mut residual = 0.0_f64;
        for ((k, _), (x, report)) in tasks.iter().zip(solved) {
            iterations += u64::from(report.iterations);
            residual = residual.max(report.residual);
            out[*k].push(x);
        }
        Ok((out, iterations, residual))
    }

    fn zeros(&self) -> Vec<Vec<Vec<Complex>>> {
        self.points
            .iter()
            .map(|p| {
                p.bands
                    .iter()
                    .map(|b| vec![Complex::ZERO; b.len()])
                    .collect()
            })
            .collect()
    }

    /// The self-consistent response to one perturbation.
    fn respond(&self, ctx: &Ctx, bare: &Bare<'_>, settings: &Settings) -> Result<Solution> {
        let n = self.grid.len();
        let independent = self.response.kernel() == Kernel::Independent;
        let mut input = vec![0.0; n];
        let mut psi = self.zeros();
        let mut mixer = Mixer::new(settings.mixing);
        let mut previous = f64::INFINITY;
        let mut solver_iterations = 0_u64;
        for iteration in 1..=settings.max_iterations {
            ctx.check_cancelled()?;
            let (hxc, _) = self.response.potential(ctx, self.grid, &input, bare.core)?;
            let local: Vec<f64> = match bare.local {
                Some(field) => field.iter().zip(&hxc).map(|(a, b)| a + b).collect(),
                None => hxc,
            };
            let tolerance = if independent {
                settings.solver_tolerance
            } else {
                settings.solver_tolerance.max((1e-2 * previous).min(1e-5))
            };
            let (next, count, solver_residual) =
                self.solve_all(ctx, Some(&local), bare.vectors, &psi, tolerance, settings)?;
            solver_iterations += count;
            psi = next;
            let output = self.density(ctx, &psi)?;
            let residual = self.element()
                * output
                    .iter()
                    .zip(&input)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            let done = independent
                || (residual <= settings.density_tolerance
                    && tolerance <= settings.solver_tolerance);
            if done {
                let xc = if self.response.kernel() == Kernel::Full {
                    self.response
                        .exchange_correlation(ctx, self.grid, &output, bare.core)?
                } else {
                    vec![0.0; n]
                };
                return Ok(Solution {
                    psi,
                    density: output,
                    xc,
                    convergence: Convergence {
                        perturbation: bare.label.clone(),
                        iterations: iteration,
                        density_residual: if independent { 0.0 } else { residual },
                        solver_residual,
                        solver_iterations,
                    },
                });
            }
            input = mixer.next(ctx, self.grid, &[input], &[output])?.remove(0);
            previous = residual;
        }
        Err(QError::Numeric {
            operation: "qemicore_pw::dfpt".into(),
            message: format!(
                "the response to {} did not converge to {:e} in {} cycles",
                bare.label, settings.density_tolerance, settings.max_iterations
            ),
        })
    }

    /// `Σ_k w_k f Σ_v 2 Re ⟨a|b⟩`.
    fn pair(&self, a: &[Vec<Vec<Complex>>], b: &[Vec<Vec<Complex>>]) -> f64 {
        let mut total = 0.0;
        for ((point, a), b) in self.points.iter().zip(a).zip(b) {
            for (x, y) in a.iter().zip(b) {
                total += 2.0 * point.weight * inner(x, y).re;
            }
        }
        total
    }

    /// `Σ_k w_k f Σ_v Im ⟨a|b⟩`.
    fn imaginary(&self, a: &[Vec<Vec<Complex>>], b: &[Vec<Vec<Complex>>]) -> f64 {
        let mut total = 0.0;
        for ((point, a), b) in self.points.iter().zip(a).zip(b) {
            for (x, y) in a.iter().zip(b) {
                total += point.weight * inner(x, y).im;
            }
        }
        total
    }

    /// `∂²E/∂λ ∂u` for a solved perturbation `λ` and a displacement's
    /// operators, without the terms diagonal in the atom.
    fn mixed(&self, solution: &Solution, displacement: &Displacement) -> f64 {
        let element = self.element();
        let mut total = element * reduce::dot(&displacement.local, &solution.density);
        total += self.pair(&solution.psi, &displacement.nonlocal);
        if let Some(core) = &displacement.core {
            total += element * reduce::dot(core, &solution.xc);
        }
        total
    }
}

/// The operators of moving every atom along every axis.
fn displacements(ctx: &Ctx, prepared: &Prepared<'_>) -> Result<Vec<Displacement>> {
    let system = &prepared.ground.system;
    let atoms = system.sites.len();
    let bytes: usize = prepared
        .points
        .iter()
        .map(|p| p.bands.len() * p.block.sphere().len() * 16)
        .sum();
    ctx.memory()
        .check(((3 * atoms) * (bytes + 16 * system.grid.len())) as u64)?;
    let actions: Vec<Vec<Vec<[Vec<Complex>; 3]>>> = (0..atoms)
        .into_par_iter()
        .map(|atom| {
            prepared
                .points
                .iter()
                .map(|p| {
                    p.bands
                        .iter()
                        .map(|b| perturbation::nonlocal_action(p.block, atom, b))
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(3 * atoms);
    for (atom, per_atom) in actions.into_iter().enumerate() {
        let mut split: [Vec<Vec<Vec<Complex>>>; 3] = std::array::from_fn(|_| Vec::new());
        for per_k in per_atom {
            let mut by_axis: [Vec<Vec<Complex>>; 3] = std::array::from_fn(|_| Vec::new());
            for [x, y, z] in per_k {
                by_axis[0].push(x);
                by_axis[1].push(y);
                by_axis[2].push(z);
            }
            for (slot, part) in split.iter_mut().zip(by_axis) {
                slot.push(part);
            }
        }
        for (axis, nonlocal) in split.into_iter().enumerate() {
            ctx.check_cancelled()?;
            let local = perturbation::site_field(
                ctx,
                system,
                &system.local_table,
                atom,
                perturbation::first(axis),
            )?;
            let core = if system.core.is_some() {
                Some(perturbation::site_field(
                    ctx,
                    system,
                    &system.core_table,
                    atom,
                    perturbation::first(axis),
                )?)
            } else {
                None
            };
            out.push(Displacement {
                local,
                core,
                nonlocal,
            });
        }
    }
    Ok(out)
}

/// One k point's occupied states with their weight `w_k f`, as the terms
/// diagonal in the atom sum them.
type Occupation<'a> = (&'a KBlock, &'a [Vec<Complex>], f64);

/// The terms of the force constants diagonal in the atom:
/// `∫ n ∂²V_loc + Σ w f ⟨ψ|∂²V_NL|ψ⟩ + ∫ v_xc ∂²ρ_core`, per atom. They do
/// not depend on the phonon wave vector: both derivatives move the same atom
/// of the same cell.
#[allow(clippy::needless_range_loop)] // Symmetric 3 × 3 tensors filled by index pairs.
fn diagonal(
    ctx: &Ctx,
    ground: &Ground,
    states: &[Occupation<'_>],
    atom: usize,
) -> Result<[[f64; 3]; 3]> {
    let system = &ground.system;
    let element = system.cell.volume() / system.grid.len() as f64;
    let density = &ground.density[0];
    let mut out = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in a..3 {
            let local = perturbation::site_field(
                ctx,
                system,
                &system.local_table,
                atom,
                perturbation::second(a, b),
            )?;
            let mut value = element * reduce::dot(&local, density);
            if system.core.is_some() {
                let core = perturbation::site_field(
                    ctx,
                    system,
                    &system.core_table,
                    atom,
                    perturbation::second(a, b),
                )?;
                value += element * reduce::dot(&core, &ground.xc_potential[0]);
            }
            out[a][b] = value;
            out[b][a] = value;
        }
    }
    let parts: Vec<[[f64; 3]; 3]> = states
        .par_iter()
        .map(|&(block, bands, weight)| {
            let mut sum = [[0.0; 3]; 3];
            for band in bands {
                let second = perturbation::nonlocal_second(block, atom, band);
                for a in 0..3 {
                    for b in 0..3 {
                        sum[a][b] += weight * second[a][b];
                    }
                }
            }
            sum
        })
        .collect();
    for part in parts {
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] += part[a][b];
            }
        }
    }
    Ok(out)
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// Linear response of a converged insulating ground state at `q = Γ`.
///
/// `functional` must be the one `ground` was computed with; its potential is
/// checked against the ground state's.
///
/// # Errors
/// Refuses an unconverged ground state; a hybrid, meta-GGA or
/// nonlocal-correlation functional, or one that is not the ground state's;
/// smeared or partial occupations and a direct gap below [`GAP_FLOOR`];
/// collinear spin, a Hubbard `U`, a slab and a space-group reduced mesh;
/// atoms or axes outside the cell; responses or conjugate-gradient solves
/// that do not converge within their limits; memory exhaustion and
/// cancellation.
#[allow(clippy::too_many_lines)] // The field, the displacements and the two routes to the charges, in order.
pub fn run(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    request: &Request,
    settings: &Settings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    check(ctx, ground, functional)?;
    if request.q.iter().any(|x| x.rem_euclid(1.0) != 0.0) {
        return Err(refuse(
            "density-functional perturbation theory at a phonon wave vector other than Γ",
            "this driver treats the zone centre only; the dynamical matrix at finite q is dfpt::phonon::run",
        ));
    }
    let system = &ground.system;
    let atoms = system.sites.len();
    if request
        .displacements
        .iter()
        .any(|&(atom, axis)| atom >= atoms || axis >= 3)
    {
        return Err(invalid(
            "pw.dfpt.displacements",
            "a displacement names an atom outside the cell or an axis other than 0, 1, 2",
        ));
    }
    if !(settings.density_tolerance > 0.0 && settings.solver_tolerance > 0.0)
        || settings.max_iterations == 0
        || settings.max_solver_iterations == 0
    {
        return Err(invalid(
            "pw.dfpt.settings",
            "tolerances must be positive and iteration limits nonzero",
        ));
    }
    let (points, ground_residual, direct_gap) = prepare(ctx, ground)?;
    let response = kernel::Response::new(
        ctx,
        functional,
        settings.kernel,
        &system.cell,
        &system.grid,
        &ground.density[0],
        system.core.as_deref(),
    )?;
    let prepared = Prepared {
        ground,
        grid: &system.grid,
        potential: &ground.effective[0],
        points,
        response,
    };
    let operators = displacements(ctx, &prepared)?;
    let volume = system.cell.volume();
    let charge = |a: usize| system.species[system.sites[a].species].z_valence;
    let mut convergence = Vec::new();

    // The field: d/dk, then the three screened-field responses.
    let mut field = None;
    if request.electric_field {
        let velocity: Vec<[Vec<Vec<Complex>>; 3]> = prepared
            .points
            .par_iter()
            .map(|p| {
                let columns = perturbation::velocity_columns(system, p.block);
                let mut out: [Vec<Vec<Complex>>; 3] = std::array::from_fn(|_| Vec::new());
                for band in &p.bands {
                    let [x, y, z] = perturbation::velocity_action(p.block, &columns, band);
                    out[0].push(x);
                    out[1].push(y);
                    out[2].push(z);
                }
                out
            })
            .collect();
        let mut derivatives = Vec::with_capacity(3);
        for axis in 0..3 {
            let vectors: Vec<Vec<Vec<Complex>>> =
                velocity.iter().map(|v| v[axis].clone()).collect();
            let (solved, count, residual) = prepared.solve_all(
                ctx,
                None,
                &vectors,
                &prepared.zeros(),
                settings.solver_tolerance,
                settings,
            )?;
            convergence.push(Convergence {
                perturbation: format!("d/dk {}", AXES[axis]),
                iterations: 1,
                density_residual: 0.0,
                solver_residual: residual,
                solver_iterations: count,
            });
            derivatives.push(solved);
        }
        let mut solutions = Vec::with_capacity(3);
        for axis in 0..3 {
            // P_c r ψ = i P_c ∂u.
            let source: Vec<Vec<Vec<Complex>>> = derivatives[axis]
                .iter()
                .map(|k| {
                    k.iter()
                        .map(|v| v.iter().map(|c| Complex::I * *c).collect())
                        .collect()
                })
                .collect();
            let solution = prepared.respond(
                ctx,
                &Bare {
                    label: format!("field {}", AXES[axis]),
                    local: None,
                    core: None,
                    vectors: &source,
                },
                settings,
            )?;
            convergence.push(solution.convergence.clone());
            solutions.push(solution);
        }
        let mut epsilon = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                epsilon[a][b] = delta
                    - 8.0 * std::f64::consts::PI / volume
                        * prepared.imaginary(&derivatives[a], &solutions[b].psi);
            }
        }
        let mut born = vec![[[0.0; 3]; 3]; atoms];
        for (atom, z) in born.iter_mut().enumerate() {
            for gamma in 0..3 {
                for beta in 0..3 {
                    let delta = if gamma == beta { charge(atom) } else { 0.0 };
                    z[gamma][beta] =
                        delta - prepared.mixed(&solutions[gamma], &operators[3 * atom + beta]);
                }
            }
        }
        let mut total = [[0.0; 3]; 3];
        for z in &born {
            for a in 0..3 {
                for b in 0..3 {
                    total[a][b] += z[a][b];
                }
            }
        }
        let neutrality_defect = total.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
        field = Some((
            derivatives,
            Dielectric {
                epsilon,
                born_charges: born,
                neutrality_defect,
            },
        ));
    }

    // The displacements.
    let mut force_constants = None;
    if !request.displacements.is_empty() {
        let ionic = ewald::force_constants(ctx, system)?;
        let n = 3 * atoms;
        let states: Vec<Occupation<'_>> = prepared
            .points
            .iter()
            .map(|p| (p.block, p.bands.as_slice(), p.weight))
            .collect();
        let mut diagonals = vec![None; atoms];
        let mut columns = Vec::with_capacity(request.displacements.len());
        for &(atom, axis) in &request.displacements {
            let operator = &operators[3 * atom + axis];
            let solution = prepared.respond(
                ctx,
                &Bare {
                    label: format!("atom {atom} {}", AXES[axis]),
                    local: Some(&operator.local),
                    core: operator.core.as_deref(),
                    vectors: &operator.nonlocal,
                },
                settings,
            )?;
            convergence.push(solution.convergence.clone());
            if diagonals[atom].is_none() {
                diagonals[atom] = Some(diagonal(ctx, ground, &states, atom)?);
            }
            let block = diagonals[atom].unwrap_or([[0.0; 3]; 3]);
            let mut values = vec![0.0; n];
            let mut ions = vec![0.0; n];
            for (row, value) in values.iter_mut().enumerate() {
                let (other, alpha) = (row / 3, row % 3);
                let mut electronic = prepared.mixed(&solution, &operators[row]);
                if other == atom {
                    electronic += block[alpha][axis];
                }
                ions[row] = ionic[row * n + 3 * atom + axis];
                *value = electronic + ions[row];
            }
            let born_charges = field.as_ref().map(|(derivatives, _)| {
                std::array::from_fn(|gamma| {
                    let delta = if gamma == axis { charge(atom) } else { 0.0 };
                    delta - 2.0 * prepared.imaginary(&derivatives[gamma], &solution.psi)
                })
            });
            columns.push(Column {
                atom,
                axis,
                values,
                ionic: ions,
                born_charges,
            });
        }
        let acoustic_defect = columns
            .iter()
            .flat_map(|c| {
                (0..3).map(move |alpha| (0..atoms).map(|k| c.values[3 * k + alpha]).sum::<f64>())
            })
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let mut complete = vec![None; n];
        for column in &columns {
            complete[3 * column.atom + column.axis] = Some(&column.values);
        }
        let (matrix, asymmetry) = if complete.iter().all(Option::is_some) {
            let mut raw = vec![0.0; n * n];
            for (j, column) in complete.iter().enumerate() {
                if let Some(values) = column {
                    for i in 0..n {
                        raw[i * n + j] = values[i];
                    }
                }
            }
            let mut asymmetry = 0.0_f64;
            let mut matrix = raw.clone();
            for i in 0..n {
                for j in 0..i {
                    asymmetry = asymmetry.max((raw[i * n + j] - raw[j * n + i]).abs());
                    let mean = 0.5 * (raw[i * n + j] + raw[j * n + i]);
                    matrix[i * n + j] = mean;
                    matrix[j * n + i] = mean;
                }
            }
            (Some(matrix), asymmetry)
        } else {
            (None, 0.0)
        };
        force_constants = Some(ForceConstants {
            columns,
            matrix,
            asymmetry,
            acoustic_defect,
        });
    }
    Ok(Report {
        dielectric: field.map(|(_, d)| d),
        force_constants,
        convergence,
        direct_gap,
        ground_residual,
        omitted: OMITTED.iter().map(|s| (*s).to_owned()).collect(),
    })
}
