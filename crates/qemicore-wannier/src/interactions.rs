//! Bare Coulomb interactions between Wannier functions: the two-body part of
//! an ab-initio Hamiltonian in the Wannier basis, **unscreened**. The same
//! assembly, given the correction of a screened interaction, carries the
//! statically screened elements of [`crate::crpa`].
//!
//! # What is computed
//!
//! With `ρ_i(r) = |w_i(r)|²` and `ρ_ij(r) = w_i(r)* w_j(r)`,
//!
//! ```text
//! U_ij    = ∫∫ ρ_i(r) ρ_j(r') / |r − r'|            (U_ii is the Hubbard U),
//! J_ij    = ∫∫ ρ_ij(r)* ρ_ij(r') / |r − r'|          (Hund's exchange, J_ii = U_ii),
//! V_ij(R) = ∫∫ ρ_i(r) ρ_j(r' − R) / |r − r'|         (inter-site, R ≠ 0).
//! ```
//!
//! [`run`] applies no screening of any kind and returns [`Kind::Bare`].
//! [`crate::crpa`] returns the same elements of the statically screened
//! interaction `W_r`, as [`Kind::CrpaStatic`] or [`Kind::RpaStatic`], with a
//! [`Screening`] record of how they were obtained; both go through the one
//! assembly of this module, so the two differ by the screening and by nothing
//! else. They share the `Q = 0` convention below, except that a screened
//! interaction whose limit `q → 0` was computed replaces the Madelung
//! constant `ξ` by that of the screened kernel ([`LongWavelength`]), and
//! that the static screen of a metal sets it to zero ([`ThomasFermi`]).
//!
//! # How
//!
//! The Wannier functions live on the grid of the Born–von Kármán supercell
//! ([`crate::realspace`]); their densities are formed there and transformed,
//! `ρ̃(Q) = ∫ ρ(r) exp(−i Q·r)` for every reciprocal vector `Q` of the
//! supercell — which are exactly the `q + G` of the mesh — and
//!
//! ```text
//! ∫∫ ρ_a* ρ_b / |r − r'|  ≈  (1/Ω_sc) Σ_{Q≠0} (4π/Q²) ρ̃_a(Q)* ρ̃_b(Q) + ξ ρ̃_a(0)* ρ̃_b(0) .
//! ```
//!
//! # The `Q = 0` term and the finite-size error
//!
//! The sum over `Q ≠ 0` is the interaction of the periodically repeated
//! densities in a neutralising background. Near a unit charge the potential
//! of that array is `1/r − ξ + (2π/3Ω_sc) r² + …`, with `ξ` the Madelung
//! constant of the supercell lattice — minus twice the Ewald energy of one
//! unit charge per supercell in its background, taken from
//! `qemicore_pbc::ewald`. Adding `ξ` for the charges `ρ̃(0)` removes the
//! leading `1/L` error. What remains to leading order is
//!
//! ```text
//! (2π/3Ω_sc) (Ω_a + Ω_b + d²)
//! ```
//!
//! for two unit charges with spreads `Ω_a`, `Ω_b` whose centres are `d` apart
//! (the Makov–Payne quadrupole term): the value returned **exceeds** the
//! infinite-crystal one by about that much. It is reported beside every
//! density–density element as an estimate and is not subtracted; it is the
//! isotropic term only, exact to this order for a cubic supercell. Exchange
//! elements carry no monopole and no such estimate.
//!
//! That estimate is about periodic images only. The mesh is also what defines
//! the Wannier functions, and on a coarse mesh they are still changing: for
//! the bond-centred functions of silicon at a 5 Ha cutoff the on-site element
//! falls `0.496 → 0.466 → 0.456` Ha on meshes of 2, 3 and 4 divisions while the
//! image estimate is `0.007`, `0.003` and `0.001` Ha. Convergence with the
//! mesh has to be measured by running two meshes, which
//! [`crate::model::Inputs::coarser`] turns into a typed term.
//!
//! # A sheet: the slab-truncated interaction
//!
//! For a two-dimensional material in a cell with vacuum along the third
//! lattice vector, the periodic interaction above adds the images across the
//! vacuum, which fall off only as `1/h` with the spacing `h` of the sheets
//! (and, screened, change the screening itself). [`run_with`] with
//! [`Coulomb::Slab`] uses instead the interaction truncated at half the cell
//! height along the normal, `θ(z_c − |z − z'|)/|r − r'|` with
//! `z_c = L/2`, whose transform is
//! `(4π/Q²)[1 − exp(−Q_∥ z_c) cos(Q_z z_c)]` (the slab form of
//! Ismail-Beigi, Phys. Rev. B 73, 233103, 2006): for densities within `L/4`
//! of their plane it is the interaction of the isolated sheet. The `Q = 0`
//! term is then the Madelung constant `ξ_2D` of the in-plane supercell
//! lattice in that convention (Parry's two-dimensional Ewald sum, see the
//! private `sheet` module), and the finite-size estimate is the quadrupole
//! term of the in-plane images, `½ Σ_ab M_ab ⟨u_a u_b⟩`, with
//! `M_ab = Σ_{T≠0} (3T_aT_b − T²δ_ab)/T⁵` and `⟨u u⟩` the covariances of the
//! two densities plus the outer product of their separation (measured on
//! the grid). The mesh must have one division along the third vector, which
//! must be perpendicular to the first two; the largest fraction of any
//! Wannier density farther than `L/4` from its centre along the normal is
//! measured, returned ([`Interactions::confinement`]) and refused above
//! [`SLAB_LEAK`].

use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Charge, Energy, Length},
};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    ewald::{self, ChargePolicy},
};
use qemicore_pw::basis::Cell;
use qemicore_tensor::{complex::Complex, fft::Direction};
use rayon::prelude::*;

use crate::{
    CMatrix,
    bloch::{Bloch, mesh_coordinates},
    interpolate::wigner_seitz,
    linear::{dot3, invalid, numeric, unsupported},
    mlwf::Wannier,
    realspace::{self, signed},
    sheet::Sheet,
    supergrid::Grid,
};

/// Largest accepted bound on what the Ewald cutoffs omit from the Madelung
/// energy, in Hartree.
pub const MADELUNG_BOUND: f64 = 1e-9;

/// Largest accepted deviation of a Wannier function's norm on the grid from one.
pub const NORM_TOLERANCE: f64 = 1e-6;

/// Largest accepted fraction `f` of a Wannier density farther than a quarter
/// of the cell height from its centre along the normal, for
/// [`Coulomb::Slab`]. Two points of densities centred on the plane are
/// farther apart than `z_c` along the normal, where the truncated
/// interaction is zero instead of `1/r < 1/z_c`, only if one of them lies
/// beyond `L/4`; so a density–density element misses at most
/// `(f_a + f_b)/z_c` Hartree, the bound [`Interactions::confinement`] lets a
/// reader evaluate.
pub const SLAB_LEAK: f64 = 1e-2;

/// The Coulomb interaction the elements are computed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Coulomb {
    /// `1/|r − r'|` on the periodic supercell: the densities meet their images
    /// in all three directions, the `Q = 0` term by the Madelung constant of
    /// the supercell (module docs).
    #[default]
    Periodic,
    /// The slab-truncated interaction `θ(z_c − |z − z'|)/|r − r'|`, `z_c` half
    /// the cell height along the third lattice vector: an isolated sheet,
    /// periodic in the plane (module docs, *A sheet*).
    Slab,
}

/// Which interaction the numbers are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The bare Coulomb interaction `1/|r − r'|`.
    Bare,
    /// The static constrained-RPA interaction `W_r(ω = 0)`: screened by every
    /// transition except those inside the target bands.
    CrpaStatic,
    /// The static RPA interaction `W(ω = 0)`: screened by every transition.
    RpaStatic,
}

/// On-site elements at one setting of a convergence sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Rung {
    /// Number of bands in the polarisation.
    pub bands: usize,
    /// Dielectric cutoff in Hartree.
    pub cutoff: f64,
    /// `U_ii` in Hartree at this setting.
    pub onsite: Vec<f64>,
    /// Dimension of the largest dielectric matrix at this setting.
    pub largest_matrix: usize,
}

/// The dielectric response at the shortest wavevectors of the mesh, and what
/// it says about the unscreened `Q = 0` term (see [`crate::crpa`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Head {
    /// Length of the shortest nonzero `q + G` of the mesh, in Bohr⁻¹.
    pub wavevector: f64,
    /// Number of mesh points at that length.
    pub points: usize,
    /// Mean over them of the head `[ε̃⁻¹]₀₀(q)` of the inverse symmetrised
    /// dielectric matrix.
    pub inverse_dielectric: f64,
    /// Smallest and largest value over them.
    pub range: (f64, f64),
    /// `ξ (1 − mean)`, in Hartree: the estimated amount by which every
    /// density–density element exceeds its value with a screened `Q = 0`
    /// term. It has the sign of the Madelung constant `ξ`. Zero when the
    /// `Q = 0` term was screened by the limit `q → 0`
    /// ([`Screening::long_wavelength`] or [`Screening::thomas_fermi`]): the
    /// elements are then that value.
    pub excess: f64,
}

/// The projected constrained polarisation of an entangled subspace: every
/// transition weighted by `1 − p_nk p_mk'` (Şaşıoğlu, Friedrich and Blügel).
#[derive(Debug, Clone, PartialEq)]
pub struct Projected {
    /// Bands with any weight in the subspace at some mesh point.
    pub bands: Vec<usize>,
    /// States `(k, n)` that lie partly in the subspace, with a weight
    /// strictly between zero and one (to the subspace tolerance).
    pub mixed_states: usize,
    /// Transitions whose weight was reduced but not removed.
    pub reduced_transitions: usize,
}

/// The limit `q → 0` of the dielectric matrix that screened the `Q = 0` term
/// of a screened interaction (see [`crate::crpa`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongWavelength {
    /// The velocity operator of the k·p head and wings.
    pub velocities: crate::head::Velocities,
    /// The macroscopic dielectric tensors with and without local fields.
    pub macroscopic: crate::head::Macroscopic,
    /// `ξ_ε = ξ(ε^{-1/2} Λ)/√det ε`, in Hartree: the Madelung constant of the
    /// supercell lattice `Λ` for the screened kernel `4π/(q·ε·q)`, with `ε`
    /// the tensor with local fields. For [`Coulomb::Slab`], `ξ_2D` plus
    /// [`LongWavelength::shift`] (see [`crate::crpa`], *A sheet*).
    pub madelung: f64,
    /// `ξ_ε − ξ`, in Hartree: what the screening of the `Q = 0` term added to
    /// every density–density element (times the two charges). For
    /// [`Coulomb::Slab`], the average over the `q = 0` cell of the screened
    /// head term divided by the supercell volume.
    pub shift: f64,
    /// `|ξ ⟨[ε̃⁻¹]₀₀(q_min)⟩ − ξ_ε|`, in Hartree: how much the `Q = 0` term
    /// would change were it screened by the head at the shortest
    /// wavevectors of the mesh ([`Screening::head`]) instead of its limit. A
    /// heuristic measure of how far the mesh is from resolving the
    /// wavevector dependence of the screening near `q = 0`; `None` on a mesh
    /// of one point. For [`Coulomb::Slab`], how much the head term at
    /// `q → 0` differs from its average over the `q = 0` cell, divided by
    /// the supercell volume: the same kind of measure.
    pub spread: Option<f64>,
}

/// The static (`ω = 0`) limit `q → 0` of a metal that screened the `Q = 0`
/// term of a screened interaction: the Thomas–Fermi limit of
/// [`crate::crpa`], in which the Fermi-surface term makes the head of the
/// dielectric matrix diverge as `4π D/q²`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThomasFermi {
    /// The velocity operator of the plasma tensor that established that the
    /// metal conducts in three directions.
    pub velocities: crate::head::Velocities,
    /// Eigenvalues of the squared plasma frequency tensor `Ω²`, ascending, in
    /// Hartree²: every one positive (three directions of conduction).
    pub plasma_principal: [f64; 3],
    /// Number of partially filled states at the Fermi surface that screen.
    pub states: usize,
    /// `D = −P₀₀(q = 0)` in Hartree⁻¹ Bohr⁻³: the smeared density of states
    /// at the Fermi level per volume, both spins, of the screening states.
    pub density_of_states: f64,
    /// `D_eff = D − σ† v^{1/2} B⁻¹ v^{1/2} σ` in Hartree⁻¹ Bohr⁻³, with `σ`
    /// the Fermi-surface wings and `B` the body of the dielectric matrix:
    /// the density of states with local fields, for which
    /// `W₀₀(q → 0) = 4π/(q² + k_TF²)`. Equal to `D` without local fields.
    pub effective_density_of_states: f64,
    /// `k_TF = √(4π D_eff)` in Bohr⁻¹: the Thomas–Fermi wavevector.
    pub wavevector: f64,
    /// `−ξ`, in Hartree: what screening the `Q = 0` term completely added to
    /// every density–density element (times the two charges).
    pub shift: f64,
    /// `1/(D_eff Ω_sc)` in Hartree: the value the `q = 0` term of the sum
    /// would take with `W₀₀(q = 0) = 1/D_eff` instead of zero — the size of
    /// the finite-mesh error of screening it completely, which falls as
    /// `1/N_k`.
    pub cell_term: f64,
    /// `ξ ⟨[ε̃⁻¹]₀₀(q_min)⟩` in Hartree: how much the `Q = 0` term would be
    /// were it screened by the head at the shortest wavevectors of the mesh
    /// instead of its limit; `None` on a mesh of one point.
    pub spread: Option<f64>,
}

/// How a screened interaction was obtained, and how converged it is.
#[derive(Debug, Clone, PartialEq)]
pub struct Screening {
    /// Number of bands in the polarisation.
    pub bands: usize,
    /// Dielectric cutoff `E_eps` in Hartree.
    pub cutoff: f64,
    /// Mesh divisions: the k mesh of the sum and the q mesh of the result.
    pub mesh: [usize; 3],
    /// Band indices whose internal transitions were removed; empty for RPA.
    pub target: Vec<usize>,
    /// Number of forward transitions summed in the polarisation.
    pub kept_transitions: usize,
    /// Number of forward transitions removed as internal to the target.
    pub removed_transitions: usize,
    /// Whether nothing was removed: the target group is completely full or
    /// completely empty (or absent), and the interaction is the RPA one.
    pub equals_rpa: bool,
    /// Dimension of the largest dielectric matrix.
    pub largest_matrix: usize,
    /// Smallest pivot of the factorisation of any `ε̃(q)`; at least one for a
    /// negative semidefinite polarisation.
    pub smallest_pivot: f64,
    /// The bare `U_ii` in Hartree from the same assembly.
    pub bare_onsite: Vec<f64>,
    /// `U_ii` at ascending band counts and the final cutoff, ending at the
    /// setting of the result; empty when no sequence was run.
    pub band_sequence: Vec<Rung>,
    /// `U_ii` at ascending cutoffs and the final band count, ending at the
    /// setting of the result; empty when no sequence was run.
    pub cutoff_sequence: Vec<Rung>,
    /// The response at the shortest wavevectors; `None` on a mesh of one
    /// point.
    pub head: Option<Head>,
    /// The limit `q → 0` that screened the `Q = 0` term; `None` when that
    /// term was left bare, as it is for states that carry no Hamiltonian.
    pub long_wavelength: Option<LongWavelength>,
    /// The static limit `q → 0` of a metal that screened the `Q = 0` term
    /// completely; `None` for an insulating screen or a bare `Q = 0` term.
    /// At most one of this and [`Screening::long_wavelength`] is present.
    pub thomas_fermi: Option<ThomasFermi>,
    /// For an entangled subspace, how the transitions in it were weighted
    /// (see [`crate::crpa`]); `None` for an isolated band group or the RPA.
    pub projected: Option<Projected>,
    /// What a reader must know before using the numbers: a sequence that is
    /// not monotone, a last step that is large, a `Q = 0` estimate that is.
    pub warnings: Vec<String>,
}

/// An addition to the bare interaction of two transformed densities: the
/// screening part `W − v` of a screened interaction.
pub(crate) trait Correction: Sync {
    /// The addition to `∫∫ ρ_a(r)* ρ_b(r' − R) / |r − r'|`, with `shift` the
    /// lattice vector `R` in units of the cell vectors.
    fn energy(&self, a: &[Complex], b: &[Complex], shift: [i32; 3]) -> Complex;
}

/// What to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Controls {
    /// Number of shells of lattice vectors `R ≠ 0`, by increasing `|R|`, for
    /// which inter-site elements are computed.
    pub shells: usize,
    /// Whether the exchange elements `J_ij` are computed.
    pub exchange: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            shells: 1,
            exchange: true,
        }
    }
}

/// Density–density elements between the home cell and one lattice vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Intersite {
    /// The lattice vector `R`, in units of the lattice vectors.
    pub vector: [i32; 3],
    /// `values[i * J + j]` is `V_ij(R)` in Hartree.
    pub values: Vec<f64>,
    /// The finite-size estimate of every element, in Hartree.
    pub finite_size: Vec<f64>,
}

/// Coulomb interactions between the Wannier functions of one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Interactions {
    /// Which interaction this is.
    pub kind: Kind,
    /// Number of Wannier functions `J`.
    pub wannier: usize,
    /// `density[i * J + j]` is `U_ij` in Hartree.
    pub density: Vec<f64>,
    /// The finite-size estimate of every element of `density`, in Hartree:
    /// the amount by which it is expected to exceed the converged value. It
    /// is the estimate for the bare interaction; a screened one carries it
    /// unchanged, and the term of its own it adds is [`Screening::head`].
    pub density_finite_size: Vec<f64>,
    /// `exchange[i * J + j]` is `J_ij` in Hartree; empty when not requested.
    pub exchange: Vec<f64>,
    /// Inter-site elements, by increasing `|R|`.
    pub intersite: Vec<Intersite>,
    /// The Madelung constant `ξ` of the supercell lattice, in Hartree; for
    /// [`Coulomb::Slab`], `ξ_2D` of its in-plane lattice.
    pub madelung: f64,
    /// Supercell volume in Bohr³.
    pub supercell_volume: f64,
    /// Largest `|∫|w_i|² − 1|` over the Wannier functions on the grid.
    pub norm_defect: f64,
    /// Largest imaginary part discarded from any element, in Hartree.
    pub imaginary: f64,
    /// For a screened interaction, how it was obtained; `None` for the bare
    /// one.
    pub screening: Option<Screening>,
    /// The interaction the elements were computed with.
    pub coulomb: Coulomb,
    /// For [`Coulomb::Slab`], the largest fraction `f` of any Wannier density
    /// farther than a quarter of the cell height from its centre along the
    /// normal (at most [`SLAB_LEAK`]): a bare density–density element misses
    /// at most `2f/z_c` Hartree by the truncation. `None` for the periodic
    /// interaction.
    pub confinement: Option<f64>,
}

/// The Madelung constant `ξ` of a lattice, in Hartree: the potential of a
/// periodic array of unit charges in a neutralising background, near one of
/// them, is `1/r − ξ`.
///
/// # Errors
/// Refuses a lattice whose Ewald sum cannot be bounded to [`MADELUNG_BOUND`];
/// propagates memory exhaustion and cancellation.
pub fn madelung(ctx: &Ctx, lattice: &Lattice) -> Result<f64> {
    let crystal = Crystal::new(
        ctx,
        *lattice,
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )?;
    let width = 0.6 * lattice.volume_bohr3().cbrt();
    let settings = ewald::Settings {
        screening_length: Length::bohr(width),
        real_cutoff: Length::bohr(6.5 * width),
        reciprocal_cutoff: Energy::hartree(84.5 / (width * width)),
        charge_policy: ChargePolicy::UniformBackground,
        max_real_trials: 200_000_000,
        max_reciprocal_trials: 200_000_000,
    };
    let sum = ewald::compute(ctx, &crystal, &[Charge::elementary(1.0)], settings)?;
    let bound = sum.truncation_bound().map(|b| b.total.as_hartree());
    match bound {
        Some(b) if b <= MADELUNG_BOUND => Ok(-2.0 * sum.components().total.as_hartree()),
        _ => Err(numeric(
            "qemicore_wannier::interactions::madelung",
            "the Ewald sum of the supercell lattice could not be bounded to 1e-9 Ha",
        )),
    }
}

/// Fourier transforms of fields on a periodic box and the Coulomb kernel on
/// its reciprocal lattice.
pub struct Kernel {
    dims: [usize; 3],
    plan: Grid,
    volume: f64,
    madelung: f64,
    /// `4π/Q²` (or the truncated kernel) for every grid frequency, zero at
    /// `Q = 0`.
    weights: Vec<f64>,
    coulomb: Coulomb,
}

impl Kernel {
    /// Prepare the kernel of the periodic box `lattice` sampled on `dims`
    /// points per axis.
    ///
    /// # Errors
    /// Refuses grid dimensions without a transform; propagates the refusals
    /// of [`madelung`], memory exhaustion and cancellation.
    pub fn new(ctx: &Ctx, lattice: &Lattice, dims: [usize; 3]) -> Result<Self> {
        Self::with_coulomb(ctx, lattice, dims, Coulomb::Periodic)
    }

    /// As [`Kernel::new`], with the interaction `coulomb`: for
    /// [`Coulomb::Slab`] the box is the supercell of a sheet, its third
    /// vector perpendicular to the first two, and the kernel is truncated at
    /// half its length (module docs, *A sheet*), with `ξ_2D` in place of the
    /// Madelung constant.
    ///
    /// # Errors
    /// As [`Kernel::new`]; for [`Coulomb::Slab`] refuses a third vector that
    /// is not perpendicular to the first two.
    pub fn with_coulomb(
        ctx: &Ctx,
        lattice: &Lattice,
        dims: [usize; 3],
        coulomb: Coulomb,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let plan = Grid::new(dims)?;
        let cell = Cell::new(*lattice);
        let sheet = match coulomb {
            Coulomb::Periodic => None,
            Coulomb::Slab => Some(Sheet::new(cell.direct())?),
        };
        ctx.memory().check(plan.point_count() as u64 * 8)?;
        let mut weights = Vec::with_capacity(plan.point_count());
        for i in 0..dims[0] {
            ctx.check_cancelled()?;
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let n = [signed(i, dims[0]), signed(j, dims[1]), signed(k, dims[2])];
                    #[allow(clippy::cast_precision_loss)] // Grid frequencies are far below 2^53.
                    let q = cell.reciprocal(n.map(|x| x as f64));
                    let q2 = dot3(q, q);
                    weights.push(match &sheet {
                        Some(sheet) => sheet.kernel(q, n[2]),
                        None if q2 > 0.0 => 4.0 * std::f64::consts::PI / q2,
                        None => 0.0,
                    });
                }
            }
        }
        let madelung = match &sheet {
            Some(sheet) => sheet.madelung(ctx)?,
            None => madelung(ctx, lattice)?,
        };
        Ok(Self {
            dims,
            plan,
            volume: cell.volume(),
            madelung,
            weights,
            coulomb,
        })
    }

    /// The interaction of this kernel.
    #[must_use]
    pub fn coulomb(&self) -> Coulomb {
        self.coulomb
    }

    /// The Madelung constant of the box, in Hartree.
    #[must_use]
    pub fn madelung(&self) -> f64 {
        self.madelung
    }

    /// `ρ̃(Q) = ∫ ρ(r) exp(−i Q·r) d³r` of a field sampled on the grid, for
    /// every grid frequency.
    ///
    /// # Errors
    /// Refuses a field of the wrong length or with nonfinite values;
    /// propagates memory exhaustion and cancellation.
    pub fn transform(&self, ctx: &Ctx, field: &[Complex]) -> Result<Vec<Complex>> {
        if field.len() != self.plan.point_count() {
            return Err(invalid(
                "wannier.density",
                "a density needs one value per grid point",
            ));
        }
        let pairs: Vec<[f64; 2]> = field.iter().map(|z| z.to_pair()).collect();
        let out = self.plan.transform(ctx, &pairs, Direction::Forward)?;
        let scale = self.volume / self.plan.point_count() as f64;
        Ok(out
            .iter()
            .map(|z| Complex::from_pair(*z).scale(scale))
            .collect())
    }

    /// `∫∫ ρ_a(r)* ρ_b(r' − R) / |r − r'|` from two transformed densities,
    /// with the `Q = 0` term of the module docs. `shift` is `R` in units of
    /// the box vectors divided by `divisions` (so a lattice vector of a cell
    /// when the box is `divisions` cells along each axis).
    #[must_use]
    pub fn energy(
        &self,
        a: &[Complex],
        b: &[Complex],
        shift: [i32; 3],
        divisions: [usize; 3],
    ) -> Complex {
        let mut total = Complex::ZERO;
        let mut index = 0;
        let moved = shift != [0, 0, 0];
        for i in 0..self.dims[0] {
            for j in 0..self.dims[1] {
                for k in 0..self.dims[2] {
                    let weight = self.weights[index];
                    if weight != 0.0 {
                        let mut term = a[index].conj() * b[index];
                        if moved {
                            // exp(−i Q·R) with Q·R = 2π Σ n_i R_i / N_i.
                            let n = [i, j, k];
                            let mut fraction = 0.0;
                            for axis in 0..3 {
                                let size = i64::try_from(divisions[axis]).unwrap_or(1);
                                let product = (signed(n[axis], self.dims[axis])
                                    * i64::from(shift[axis]))
                                .rem_euclid(size);
                                #[allow(clippy::cast_precision_loss)]
                                {
                                    fraction += product as f64 / size as f64;
                                }
                            }
                            let angle = std::f64::consts::TAU * fraction;
                            term = term * Complex::new(angle.cos(), -angle.sin());
                        }
                        total += term.scale(weight);
                    }
                    index += 1;
                }
            }
        }
        total.scale(1.0 / self.volume) + (a[0].conj() * b[0]).scale(self.madelung)
    }
}

/// The second moments of one Wannier density on the supercell grid, about
/// its centre, by minimum image.
struct SheetMoments {
    /// `∫ |w|² (r − c)_a (r − c)_b`, Cartesian, Bohr².
    covariance: [[f64; 3]; 3],
    /// `∫ |w|²` over the points farther than `L/4` from the centre along the
    /// normal.
    leak: f64,
}

/// [`SheetMoments`] of the function `values` on the grid `dims` of the
/// supercell `supercell`, centred at `centre` (Cartesian, Bohr). Planes of
/// the first axis are summed in parallel and folded in order.
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
fn sheet_moments(
    ctx: &Ctx,
    supercell: &Lattice,
    dims: [usize; 3],
    values: &[Complex],
    centre: [f64; 3],
    sheet: &Sheet,
) -> Result<SheetMoments> {
    ctx.check_cancelled()?;
    let box_cell = Cell::new(*supercell);
    let rows = box_cell.direct();
    let normal = sheet.normal();
    let quarter = 0.25 * sheet.height();
    // Fractional coordinates of the centre in the supercell.
    let inverse = {
        let r = rows;
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        // Columns of the inverse of the matrix whose rows are the vectors:
        // f_i = (r × ...)·x / det, the reciprocal vectors over 2π.
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ]
        };
        [
            cross(r[1], r[2]).map(|x| x / det),
            cross(r[2], r[0]).map(|x| x / det),
            cross(r[0], r[1]).map(|x| x / det),
        ]
    };
    let fraction: [f64; 3] = std::array::from_fn(|i| dot3(inverse[i], centre));
    let plane = dims[1] * dims[2];
    let element = box_cell.volume() / values.len() as f64;
    let partial: Vec<([[f64; 3]; 3], f64)> = values
        .par_chunks(plane)
        .enumerate()
        .map(|(i, slab)| {
            let mut covariance = [[0.0; 3]; 3];
            let mut leak = 0.0;
            for (index, z) in slab.iter().enumerate() {
                let (j, l) = (index / dims[2], index % dims[2]);
                let f = [
                    i as f64 / dims[0] as f64 - fraction[0],
                    j as f64 / dims[1] as f64 - fraction[1],
                    l as f64 / dims[2] as f64 - fraction[2],
                ]
                .map(|x| x - x.round());
                let d: [f64; 3] = box_cell.position(f);
                let weight = z.norm_sqr() * element;
                for a in 0..3 {
                    for b in 0..3 {
                        covariance[a][b] += weight * d[a] * d[b];
                    }
                }
                if dot3(d, normal).abs() > quarter {
                    leak += weight;
                }
            }
            (covariance, leak)
        })
        .collect();
    let mut covariance = [[0.0; 3]; 3];
    let mut leak = 0.0;
    for (c, l) in &partial {
        for a in 0..3 {
            for b in 0..3 {
                covariance[a][b] += c[a][b];
            }
        }
        leak += l;
    }
    Ok(SheetMoments { covariance, leak })
}

/// The leading finite-size excess of a density–density element.
fn excess(volume: f64, spread_a: f64, spread_b: f64, separation2: f64) -> f64 {
    2.0 * std::f64::consts::PI / (3.0 * volume) * (spread_a + spread_b + separation2)
}

/// Compute the bare Coulomb interactions between the Wannier functions of
/// `wannier`, built from `bloch`.
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set, a mesh whose supercell
/// grid has no transform, a cell grid too coarse to hold the products of two
/// states without aliasing, Wannier functions whose norm on the grid misses
/// one by [`NORM_TOLERANCE`], and inter-site shells that reach the boundary
/// of the Wigner–Seitz supercell, where a lattice vector cannot be told from
/// its periodic images; propagates memory exhaustion and cancellation.
pub fn run(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    controls: &Controls,
) -> Result<Interactions> {
    run_with(ctx, bloch, wannier, controls, Coulomb::Periodic)
}

/// As [`run`], with the interaction `coulomb`: [`Coulomb::Periodic`] is
/// [`run`]; [`Coulomb::Slab`] is the slab-truncated interaction of an
/// isolated sheet (module docs, *A sheet*).
///
/// # Errors
/// As [`run`]; for [`Coulomb::Slab`] refuses a mesh with more than one
/// division along the third lattice vector, a third vector that is not
/// perpendicular to the first two, and a Wannier density with more than
/// [`SLAB_LEAK`] of its weight farther than a quarter of the cell height from
/// its centre along the normal.
pub fn run_with(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    controls: &Controls,
    coulomb: Coulomb,
) -> Result<Interactions> {
    let mut all = assemble_with(ctx, bloch, wannier, controls, &[], false, coulomb)?;
    Ok(all.swap_remove(0).0)
}

/// The bare interactions and, for every entry of `corrections`, the same
/// elements with that correction added: entry 0 of the result is what [`run`]
/// returns, entry `c + 1` belongs to `corrections[c]`. Every variant is
/// labelled [`Kind::Bare`] and carries no [`Screening`]; the caller that
/// supplied a correction says what it was.
///
/// # Errors
/// As [`run`].
pub(crate) fn assemble(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    controls: &Controls,
    corrections: &[&dyn Correction],
    coulomb: Coulomb,
) -> Result<Vec<Interactions>> {
    Ok(
        assemble_with(ctx, bloch, wannier, controls, corrections, false, coulomb)?
            .into_iter()
            .map(|(interactions, _)| interactions)
            .collect(),
    )
}

/// The imaginary parts of the elements of an interaction whose kernel is not
/// Hermitian — screened at a real frequency, or by states without
/// time-reversal symmetry — beside the real parts its [`Interactions`]
/// holds.
#[derive(Debug, Clone, PartialEq)]
pub struct ImaginaryParts {
    /// `density[i * J + j]` is `Im U_ij` in Hartree.
    pub density: Vec<f64>,
    /// `exchange[i * J + j]` is `Im J_ij` in Hartree, each order computed
    /// from its own pair density; empty when not requested.
    pub exchange: Vec<f64>,
    /// `Im V_ij(R)` in Hartree, by the lattice vectors of
    /// [`Interactions::intersite`]; the finite-size estimates are zero.
    pub intersite: Vec<Intersite>,
}

/// As [`assemble`], and with `complete` the imaginary parts of every element
/// of every variant, and `J_ji` computed from its own pair density
/// `w_j* w_i` rather than taken equal to `J_ij` (they differ when the kernel
/// is not Hermitian); the discarded imaginary part is then zero.
///
/// # Errors
/// As [`run`].
#[allow(clippy::too_many_lines)] // Densities, on-site, exchange and inter-site elements, in order.
pub(crate) fn assemble_with(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    controls: &Controls,
    corrections: &[&dyn Correction],
    complete: bool,
    coulomb: Coulomb,
) -> Result<Vec<(Interactions, Option<ImaginaryParts>)>> {
    ctx.check_cancelled()?;
    let count = wannier.gauge.first().map_or(0, CMatrix::cols);
    if count == 0 || wannier.spreads.len() != count || wannier.centres.len() != count {
        return Err(invalid(
            "wannier.gauge",
            "the Wannier functions carry no gauge, or centres and spreads that do not match it",
        ));
    }
    let mesh = bloch.mesh();
    let grid = bloch.grid();
    // A product of two states has supercell frequencies up to twice those of
    // one, and they must stay strictly inside the Nyquist planes.
    for k in 0..bloch.kpoints() {
        let coordinates = mesh_coordinates(mesh, k);
        for mode in bloch.modes(k) {
            let aliased = (0..3).any(|a| {
                let frequency = i64::try_from(coordinates[a]).unwrap_or(0)
                    + i64::try_from(mesh[a]).unwrap_or(1) * i64::from(mode[a]);
                4 * frequency.unsigned_abs() >= (mesh[a] * grid[a]) as u64
            });
            if aliased {
                return Err(unsupported(
                    "Coulomb integrals on a cell grid that cannot hold products of two states",
                    "the grid must have more than four times the largest plane-wave index per axis, as the plane-wave engine's density grid does",
                ));
            }
        }
    }
    let cell = bloch.cell();
    let direct = cell.direct();
    let supercell = Lattice::new(std::array::from_fn(|i| {
        std::array::from_fn(|axis| Length::bohr(direct[i][axis] * mesh[i] as f64))
    }))?;
    let sheet = match coulomb {
        Coulomb::Periodic => None,
        Coulomb::Slab => {
            if mesh[2] != 1 {
                return Err(unsupported(
                    format!(
                        "the slab-truncated Coulomb interaction on mesh {mesh:?}, with more than one division along the third lattice vector"
                    ),
                    "a sheet repeats along the vacuum direction only through the cell; use one mesh division along the third vector",
                ));
            }
            // The supercell's sheet: the in-plane vectors times the mesh, the
            // third vector the cell's.
            Some(Sheet::new(std::array::from_fn(|i| {
                std::array::from_fn(|a| direct[i][a] * mesh[i] as f64)
            }))?)
        }
    };
    let (dims, _) = realspace::supercell(bloch)?;
    let kernel = Kernel::with_coulomb(ctx, &supercell, dims, coulomb)?;
    let points: usize = dims.iter().product();
    ctx.memory()
        .check((count as u64 * 2 + 4) * points as u64 * 16)?;

    let functions: Vec<Vec<Complex>> = (0..count)
        .into_par_iter()
        .map(|n| Ok(realspace::wannier_function(ctx, bloch, &wannier.gauge, n)?.values))
        .collect::<Result<_>>()?;
    let densities: Vec<Vec<Complex>> = functions
        .par_iter()
        .map(|w| {
            let rho: Vec<Complex> = w.iter().map(|z| Complex::real(z.norm_sqr())).collect();
            kernel.transform(ctx, &rho)
        })
        .collect::<Result<_>>()?;
    let mut norm_defect: f64 = 0.0;
    for rho in &densities {
        norm_defect = norm_defect.max((rho[0].re - 1.0).abs());
    }
    if norm_defect.is_nan() || norm_defect > NORM_TOLERANCE {
        return Err(numeric(
            "qemicore_wannier::interactions::run",
            format!(
                "a Wannier function integrates to one only within {norm_defect:e} on the supercell grid"
            ),
        ));
    }
    let volume = cell.volume() * bloch.kpoints() as f64;
    // For a sheet: the covariance of every density on the grid, its leak
    // beyond a quarter of the cell height, and the quadrupole tensor of the
    // in-plane images (module docs, *A sheet*).
    let (moments, confinement, quadrupole) = match &sheet {
        Some(sheet) => {
            let moments: Vec<SheetMoments> = functions
                .iter()
                .zip(&wannier.centres)
                .map(|(w, centre)| sheet_moments(ctx, &supercell, dims, w, *centre, sheet))
                .collect::<Result<_>>()?;
            let leak = moments.iter().map(|m| m.leak).fold(0.0_f64, f64::max);
            if leak.is_nan() || leak > SLAB_LEAK {
                return Err(unsupported(
                    format!(
                        "the slab-truncated Coulomb interaction for a Wannier density with {leak:e} of its weight farther than a quarter of the cell height from its centre"
                    ),
                    "the truncation is exact only for densities within L/4 of their plane; use a taller cell",
                ));
            }
            (moments, Some(leak), Some(sheet.quadrupole()))
        }
        None => (Vec::new(), None, None),
    };
    // The finite-size estimate of a density–density element between
    // functions i and j whose centres are `d` apart.
    let estimate = |i: usize, j: usize, d: [f64; 3]| -> f64 {
        match &quadrupole {
            None => excess(volume, wannier.spreads[i], wannier.spreads[j], dot3(d, d)),
            Some(m) => {
                let mut total = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        let second =
                            moments[i].covariance[a][b] + moments[j].covariance[a][b] + d[a] * d[b];
                        total += 0.5 * m[a][b] * second;
                    }
                }
                total
            }
        }
    };
    let variants = corrections.len() + 1;
    // One element in every variant: the bare value, then the bare value plus
    // each correction.
    let element = |a: &[Complex], b: &[Complex], shift: [i32; 3]| -> Vec<Complex> {
        let bare = kernel.energy(a, b, shift, mesh);
        let mut values = Vec::with_capacity(variants);
        values.push(bare);
        for correction in corrections {
            values.push(bare + correction.energy(a, b, shift));
        }
        values
    };
    let mut imaginary = vec![0.0_f64; variants];
    let mut density = vec![vec![0.0; count * count]; variants];
    let mut density_im = vec![vec![0.0; count * count]; variants];
    let mut density_finite_size = vec![0.0; count * count];
    for i in 0..count {
        ctx.check_cancelled()?;
        for j in 0..count {
            let values = element(&densities[i], &densities[j], [0; 3]);
            for (v, value) in values.iter().enumerate() {
                imaginary[v] = imaginary[v].max(value.im.abs());
                density[v][i * count + j] = value.re;
                density_im[v][i * count + j] = value.im;
            }
            let d: [f64; 3] =
                std::array::from_fn(|a| wannier.centres[j][a] - wannier.centres[i][a]);
            density_finite_size[i * count + j] = estimate(i, j, d);
        }
    }
    let mut exchange = vec![Vec::new(); variants];
    let mut exchange_im = vec![Vec::new(); variants];
    if controls.exchange {
        for (per_variant, per_variant_im) in exchange.iter_mut().zip(&mut exchange_im) {
            *per_variant = vec![0.0; count * count];
            *per_variant_im = vec![0.0; count * count];
        }
        // Without `complete` the pairs i > j, J_ji taken equal; with it both
        // orders, each from its own pair density.
        let pairs: Vec<(usize, usize)> = (0..count)
            .flat_map(|i| (0..count).map(move |j| (i, j)))
            .filter(|&(i, j)| j < i || (complete && i < j))
            .collect();
        let computed: Vec<Vec<Complex>> = pairs
            .par_iter()
            .map(|&(i, j)| {
                let product: Vec<Complex> = functions[i]
                    .iter()
                    .zip(&functions[j])
                    .map(|(a, b)| a.conj() * *b)
                    .collect();
                let transformed = kernel.transform(ctx, &product)?;
                Ok(element(&transformed, &transformed, [0; 3]))
            })
            .collect::<Result<_>>()?;
        for (&(i, j), values) in pairs.iter().zip(&computed) {
            for (v, value) in values.iter().enumerate() {
                imaginary[v] = imaginary[v].max(value.im.abs());
                exchange[v][i * count + j] = value.re;
                exchange_im[v][i * count + j] = value.im;
                if !complete {
                    exchange[v][j * count + i] = value.re;
                }
            }
        }
        for (v, (per_variant, diagonal)) in exchange.iter_mut().zip(&density).enumerate() {
            for i in 0..count {
                per_variant[i * count + i] = diagonal[i * count + i];
                exchange_im[v][i * count + i] = density_im[v][i * count + i];
            }
        }
    }
    let mut intersite = vec![Vec::new(); variants];
    let mut intersite_im = vec![Vec::new(); variants];
    if controls.shells > 0 {
        let (vectors, degeneracy) = wigner_seitz(bloch.lattice(), mesh)?;
        let mut shells = 0;
        let mut last = 0.0;
        for (r, &d) in vectors.iter().zip(&degeneracy) {
            if *r == [0, 0, 0] {
                continue;
            }
            let position = cell.position(r.map(f64::from));
            let distance = dot3(position, position).sqrt();
            if distance - last > 1e-6 * distance {
                shells += 1;
                last = distance;
            }
            if shells > controls.shells {
                break;
            }
            if d != 1 {
                return Err(invalid(
                    "wannier.interactions",
                    format!(
                        "lattice vector {r:?} lies on the boundary of the Wigner–Seitz supercell of mesh {mesh:?}: it cannot be told from its periodic images; use a denser mesh or fewer shells"
                    ),
                ));
            }
            ctx.check_cancelled()?;
            let mut values = vec![vec![0.0; count * count]; variants];
            let mut values_im = vec![vec![0.0; count * count]; variants];
            let mut finite_size = vec![0.0; count * count];
            for i in 0..count {
                for j in 0..count {
                    let computed = element(&densities[i], &densities[j], *r);
                    for (v, value) in computed.iter().enumerate() {
                        imaginary[v] = imaginary[v].max(value.im.abs());
                        values[v][i * count + j] = value.re;
                        values_im[v][i * count + j] = value.im;
                    }
                    let d: [f64; 3] = std::array::from_fn(|a| {
                        wannier.centres[j][a] + position[a] - wannier.centres[i][a]
                    });
                    finite_size[i * count + j] = estimate(i, j, d);
                }
            }
            for (per_variant, values) in intersite.iter_mut().zip(values) {
                per_variant.push(Intersite {
                    vector: *r,
                    values,
                    finite_size: finite_size.clone(),
                });
            }
            for (per_variant, values) in intersite_im.iter_mut().zip(values_im) {
                per_variant.push(Intersite {
                    vector: *r,
                    values,
                    finite_size: vec![0.0; count * count],
                });
            }
        }
    }
    let mut out = Vec::with_capacity(variants);
    for (v, (((density, exchange), intersite), imaginary)) in density
        .into_iter()
        .zip(exchange)
        .zip(intersite)
        .zip(imaginary)
        .enumerate()
    {
        let parts = complete.then(|| ImaginaryParts {
            density: density_im[v].clone(),
            exchange: exchange_im[v].clone(),
            intersite: intersite_im[v].clone(),
        });
        out.push((
            Interactions {
                kind: Kind::Bare,
                wannier: count,
                density,
                density_finite_size: density_finite_size.clone(),
                exchange,
                intersite,
                madelung: kernel.madelung(),
                supercell_volume: volume,
                norm_defect,
                imaginary: if complete { 0.0 } else { imaginary },
                screening: None,
                coulomb,
                confinement,
            },
            parts,
        ));
    }
    Ok(out)
}
