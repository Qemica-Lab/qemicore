//! Static constrained RPA: the interactions between Wannier functions,
//! screened by every electronic transition except those inside the model.
//!
//! # What is computed
//!
//! With the polarisation `P_r = P − P_d` of [`crate::polarisation`], in which
//! the transitions inside the target bands are left out (Aryasetiawan et al.
//! 2004), the statically screened interaction is
//!
//! ```text
//! W_r(q) = [1 − v(q) P_r(q)]⁻¹ v(q) = v^{1/2} ε̃(q)⁻¹ v^{1/2} ,
//! ε̃(q)  = 1 − v^{1/2} P_r(q) v^{1/2} ,       v_{GG'}(q) = δ_{GG'} 4π/|q+G|² ,
//! ```
//!
//! and its elements between Wannier densities are
//!
//! ```text
//! ∫∫ ρ_a(r)* W_r(r, r') ρ_b(r') = (1/Ω_sc) Σ_q Σ_{GG'} ρ̃_a(q+G)* W_{r,GG'}(q) ρ̃_b(q+G') ,
//! ```
//!
//! for the same densities, pair densities and lattice vectors as the bare
//! module: `U_ij`, `J_ij` and `V_ij(R)` of [`crate::interactions`]. `ε̃` is
//! Hermitian and, because `P_r` is negative semidefinite, at least one: it is
//! factorised by Cholesky, serially, and a pivot below one is refused. No
//! matrix exceeds [`crate::polarisation::MAX_PLANE_WAVES`] rows.
//!
//! What is assembled is the bare element plus the correction
//! `x_a† (ε̃⁻¹ − 1) x_b` with `x = v^{1/2} ρ̃` inside the dielectric cutoff, so
//! plane waves beyond the cutoff interact bare, and a vanishing polarisation
//! returns the bare interaction exactly.
//!
//! # Isolated and entangled subspaces
//!
//! When the bands with weight in the gauge (above [`TARGET_WEIGHT`]) are as
//! many as the Wannier functions, the subspace is an isolated band group
//! and the transitions inside it are removed. Otherwise — functions from
//! [`crate::disentangle`] — it is entangled, and the constrained
//! polarisation is the projected one of Şaşıoğlu, Friedrich and Blügel
//! (Phys. Rev. B 83, 121101(R), 2011): with `p_nk = Σ_j |V_nj(k)|²` the
//! probability that state `(n, k)` lies in the subspace, a transition lies in
//! it with probability `p_nk p_mk'`, `P_d` is the sum over transitions with
//! that factor, and every term of `P_r = P − P_d` carries `1 − p_nk p_mk'`
//! ([`polarisation::ladder_projected`], [`head::ladder_projected`]). Each
//! factor lies in `[0, 1]`, so `P_r` stays negative semidefinite and between
//! zero and `P`. A transition between two states wholly in the subspace is
//! removed outright, so for weights that are exactly zero or one — an
//! isolated group — the projected polarisation is the removal one bit for
//! bit (tested). The record says which was used
//! ([`interactions::Screening::projected`]). The scheme keeps the band
//! structure as it is; the disentanglement of the bands themselves (Miyake,
//! Aryasetiawan and Imada 2009) is not implemented.
//!
//! # The `Q = 0` term: screened by the limit `q → 0`
//!
//! The bare module replaces the divergent `Q = 0` term by the Madelung
//! constant `ξ` of the supercell times the two charges: the auxiliary-function
//! treatment of the singularity with the Coulomb kernel itself as the
//! auxiliary function. In a solid the neighbourhood of `q = 0` is screened by
//! the head of the inverse dielectric matrix, which needs the head and wings
//! of the polarisation at vanishing `q`; on the supercell the `G = 0` row of
//! `P(q = 0)` vanishes and carries none of that. **For states that carry
//! their Hamiltonian** (from [`crate::bloch::run`]) [`run`] computes the limit
//! by k·p perturbation theory ([`crate::head`], with the nonlocal
//! pseudopotential commutator in the velocity, [`crate::velocity`]) and uses
//! it in two places:
//!
//! - **the head.** With the head `1 − 4π q̂·Π·q̂`, the wings `U(q̂)` and the
//!   body `B` of `ε̃(q̂)`, `[ε̃(q̂)⁻¹]₀₀ = 1/(q̂·ε·q̂)` exactly, with the
//!   macroscopic tensor `ε_ab = δ_ab − 4πΠ_ab − Re(U_a† B⁻¹ U_b)` (local
//!   fields included). The singular term of `W` is then `4π/(q·ε·q)`, the
//!   potential of a charge in a medium of tensor `ε`, and the auxiliary
//!   function is that kernel: the `Q = 0` term becomes `ξ_ε ρ̃_a(0)* ρ̃_b(0)`
//!   with `ξ_ε = ξ(ε^{-1/2} Λ)/√det ε` the Madelung constant of the screened
//!   kernel on the supercell lattice `Λ` (the substitution `r = ε^{1/2} s`
//!   turns `∇·ε∇` into the Laplacian). For an isotropic tensor it is `ξ/ε`.
//!   No average over directions is taken for this term;
//! - **the body at `q = 0`.** By block inversion its inverse is
//!   `B⁻¹ + B⁻¹ U(q̂) U(q̂)† B⁻¹/(q̂·ε·q̂)`, which depends on the direction
//!   of approach; it is averaged over the unit sphere (Gauss–Legendre in
//!   `cos θ` times equally spaced azimuths), the spherical approximation to
//!   the average over the `Γ` cell. The wings of `W` at `q = 0` are odd in
//!   `q̂` and average to zero; they are left out.
//!
//! The record says which treatment was used
//! ([`interactions::Screening::long_wavelength`]), with the tensors with and
//! without local fields, their principal values (the anisotropy), `ξ_ε` and
//! the shift `ξ_ε − ξ` of every density–density element. The head at the
//! shortest wavevectors of the mesh ([`Head`]) is still reported, and the
//! difference between screening the `Q = 0` term with it and with the limit
//! is returned as a heuristic measure of how well the mesh resolves the
//! screening near `q = 0`, with a warning when it exceeds
//! [`CONVERGENCE_FRACTION`] of the screening effect. On a coarse
//! `Γ`-centred mesh it does: silicon's macroscopic constant on a `2³` mesh is
//! about 39 (with local fields; converged values are near 12), because the
//! small direct gap at `Γ` carries an eighth of the weight.
//!
//! **States supplied through [`crate::bloch::Bloch::new`]** carry no
//! Hamiltonian, so no velocity and no limit: for them, and for [`screen`],
//! the `Q = 0` term stays the bare module's, unscreened. The result is then
//! the static RPA of the periodic supercell with the bare module's
//! interaction, which is what makes the limits below theorems; [`Head`]
//! holds `ξ (1 − [ε̃⁻¹]₀₀)` at the shortest wavevectors as an estimate of
//! what the unscreened term costs, not subtracted, with a warning when it is
//! large. [`screen_with_limit`] screens a supplied polarisation with a
//! supplied limit.
//!
//! # A sheet: the slab-truncated interaction
//!
//! [`run_with`] with [`Coulomb::Slab`] screens the slab-truncated
//! interaction `v_c` of [`crate::interactions`] (*A sheet*) instead of
//! `4π/|q+G|²`: `v^{1/2}` in every `ε̃(q)` is `v_c(q+G)^{1/2}` and the bare
//! elements carry `ξ_2D`, so the sheets of neighbouring cells neither
//! interact nor screen each other and no extrapolation in the spacing is
//! needed. The mesh is two-dimensional (one division along the normal), and
//! the limit `q → 0` changes character: `v_c(q) q² = 4π s(q)` with
//! `s = 1 − exp(−q z_c)` vanishes at `q = 0`, so the head and wings of
//! `ε̃` tend to one and zero and nothing is singular. With `X(q̂) =
//! q̂·(ε − 1)·q̂`, `ε` the macroscopic tensor of the k·p limit computed with
//! the truncated body (as above),
//!
//! ```text
//! W₀₀ − v₀₀ = −(4π/q²) s² X/(1 + sX) ,
//! body⁻¹    = B⁻¹ + Σ_ab q̂_a q̂_b s/(1 + sX) B⁻¹ U_a U_b† B⁻¹ ,
//! ```
//!
//! finite and, near `q = 0`, varying on the scale `1/z_c` — comparable to a
//! cell of the mesh. The `q = 0` cell is therefore not represented by its
//! limit but by the average of both over a disc of the cell's area, the
//! first entering as the `Q = 0` shift and the second as the body weights
//! (the wings are odd in `q̂` and average to zero); the difference between
//! the head term at `q → 0` and its average is returned as
//! [`interactions::LongWavelength::spread`]. The averages use the leading
//! order of the k·p limit across the cell. The static limit of a metal is
//! refused with this interaction.
//!
//! # Guaranteed relations
//!
//! For every on-site element `U_ii` (and every `J_ij`), which are quadratic
//! forms in one density, the `Q ≠ 0` part and the `q = 0` body satisfy
//! `U_RPA ≤ U_cRPA ≤ U_bare`, with equality on the right when nothing
//! screens and on the left when nothing is removed; `U_ii` does not rise when
//! bands are added; `W_r(q)` is Hermitian positive semidefinite; the
//! macroscopic tensor has every principal value at least one (checked). The
//! screened `Q = 0` term `ξ_ε` has no such ordering in general: for an
//! isotropic tensor it is `ξ/ε`, below `ξ` when `ξ > 0`, but the Madelung
//! constant of an elongated supercell can be negative, and then screening
//! raises that term — a warning says so. With the bare `Q = 0` term (states
//! without a Hamiltonian) the ordering holds for the whole element.
//! Off-diagonal elements carry no ordering, and neither does the sequence in
//! the cutoff: enlarging the plane-wave basis of `ε̃` usually lowers `U_ii`
//! but need not.
//!
//! # Convergence is measured
//!
//! [`run`] computes the interaction at five settings in one pass over the
//! states — the requested band count and cutoff, two lower band counts and
//! two lower cutoffs, each a stated step apart, each with its own limit
//! `q → 0` — and returns the two sequences of `U_ii` with the result. A
//! sequence that is not monotone, a last step above [`CONVERGENCE_FRACTION`]
//! of the screening effect, steps that grow, and a `Q = 0` estimate or
//! spread above that fraction are written on the result as warnings. [`crate::model`] turns the last steps into measured
//! error terms.
//!
//! # Metals
//!
//! A partially filled band inside the target group is always accepted (its
//! internal transitions are removed). One outside it — the full RPA of a
//! metal, or a constrained calculation whose target leaves a Fermi surface
//! outside — screens through its Fermi-surface term when the states carry
//! their occupation function ([`crate::polarisation`]), at every mesh point
//! of the sum, and at `q = 0` through the intraband term of each partial
//! state with itself.
//!
//! **The static limit `q → 0` (Thomas–Fermi).** At `ω = 0` the intraband
//! term makes `P₀₀(q)` tend to `−D`, minus the smeared density of states at
//! the Fermi level per volume, and `P_G0(q)` to `−σ_G`, the Fermi-surface
//! wings, instead of vanishing as `q²` and `q`; both are already the `G = 0`
//! row of the polarisation at the mesh point `q = 0`. The head of `ε̃` then
//! diverges as `4πD/q²` and its wings as `1/q`, while every interband term
//! of the head and wings is of lower order and drops out of the limit. By
//! block inversion, with `h` the head, `c` and `r` the column and row wings
//! and `B` the body,
//!
//! ```text
//! [ε̃⁻¹]₀₀ = 1/(h − rᵀB⁻¹c) → q²/(4π D_eff) → 0 ,
//! body⁻¹  = (B − c rᵀ/h)⁻¹ → [1 − v^{1/2} (P_body − P_G0 P_0G'/P₀₀) v^{1/2}]⁻¹ ,
//! D_eff   = D − σ† v^{1/2} B⁻¹ v^{1/2} σ ,
//! ```
//!
//! **independent of the direction of approach**: the static limit needs no
//! velocity, no k·p head and no average over directions. [`run`] (for
//! states that carry their Hamiltonian) and [`screen_metal`] use it so:
//!
//! - **the `Q = 0` term is screened completely**: its Madelung term `ξ` is
//!   replaced by zero (the shift `−ξ`). The screened interaction at `q = 0`
//!   is not zero but `W₀₀(q → 0) = 4π/(q² + k_TF²) → 1/D_eff`,
//!   `k_TF² = 4π D_eff`; its share of the sum, `1/(D_eff Ω_sc)`, falls as
//!   `1/N_k` and is reported as the finite-mesh error of the treatment
//!   ([`interactions::ThomasFermi::cell_term`]), with a warning above
//!   [`CONVERGENCE_FRACTION`] of the screening effect;
//! - **the `q = 0` body** is factorised as `1 − v^{1/2} S v^{1/2}` with
//!   `S = P_body − P_G0 P_0G'/P₀₀`, the Schur complement of `P₀₀` in the
//!   polarisation at `q = 0`. It is negative semidefinite whenever that
//!   polarisation is, so the factorisation stays a Cholesky one with pivots
//!   of at least one. For free electrons `σ = 0` and the body is unchanged.
//!
//! The rule for the `Q = 0` term: screened completely **for a metal that
//! conducts in three directions**, established by the Drude limit of the
//! same states ([`head::drude`]: every eigenvalue of the squared plasma
//! tensor above [`CONDUCTING`] of the largest). The Thomas–Fermi limit is
//! isotropic, so an anisotropic three-dimensional conductor needs nothing
//! more. A metal that conducts in fewer than three directions — a chain or
//! a slab across vacuum, a band without dispersion along an axis — is
//! refused by a message beginning with [`METAL_LIMIT`]: across the vacuum
//! its Fermi-surface term at `q → 0` is an artefact of the vanishing
//! hopping, and the anisotropic static limit is not computed. The `−P₀₀`
//! of the polarisation and the density of states of the Drude limit must
//! agree to [`SURFACE_AGREEMENT`], so that a supplied pair describes one
//! Fermi surface.
//!
//! For states **without a Hamiltonian** [`run`] and [`screen`] keep the bare
//! module's `Q = 0` term as they always did, which for a metal is the term
//! most in need of screening, with a warning ([`METAL_WARNING`]) beside the
//! estimate of [`Head`]; [`screen_metal`] screens them with a Drude limit
//! computed with the local velocity.
//!
//! What the limit does not include: the part of the head and wings of order
//! `q⁰` and `q` beyond the Thomas–Fermi term (the interband `ε∞`, the band
//! curvature of the intraband response), which shape `W₀₀(q)` across the
//! `Γ` cell but not its limit; their effect is inside the reported
//! `1/(D_eff Ω_sc)`. The limit is the static one, taken at `ω = 0` before
//! `q → 0`; the other order (the Drude head of [`crate::spectral`]) gives
//! the same complete screening of the `Q = 0` term at `ω = 0` but not this
//! body.

//! # What is not here
//!
//! - **Frequency dependence** is [`crate::frequency`]'s, on the imaginary
//!   axis; this module is static.
//! - The limit `q → 0` for insulating states without a Hamiltonian, the
//!   static limit of a metal that conducts in fewer than three directions
//!   (above), spin polarisation, and symmetry reduction of the mesh.

use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    CMatrix,
    bloch::{Bloch, mesh_coordinates},
    head::{self, Drude, Limit, Macroscopic, Velocities},
    interactions::{
        self, Correction, Coulomb, Head, Interactions, Kind, LongWavelength, Rung, ThomasFermi,
    },
    linear::{dot3, eigh, invalid, numeric, unsupported},
    mlwf::Wannier,
    polarisation::{self, MAX_PLANE_WAVES, Polarisation, QPoint},
    screen::{CONDUCTING, supercell_madelung},
    sheet::Sheet,
};

/// Fraction of the screening effect `U_bare − U` above which the last step of
/// a convergence sequence, or the `Q = 0` estimate, is reported as a warning.
pub const CONVERGENCE_FRACTION: f64 = 0.1;

/// Amount by which a pivot of the factorisation of `ε̃` may fall below one.
pub const PIVOT_TOLERANCE: f64 = 1e-8;

/// Weight `Σ_j |V_nj(k)|²` above which a band belongs to the Wannier
/// functions; more such bands than functions make the subspace entangled.
pub const TARGET_WEIGHT: f64 = 1e-10;

/// Largest accepted deviation of a supplied polarisation from Hermiticity,
/// relative to its largest element.
pub const HERMITICITY: f64 = 1e-10;

/// Step of the trapezoidal rule in `x = ln s` for averages over directions.
pub const AVERAGE_STEP: f64 = 1.0 / 16.0;

/// Largest relative difference between `−P₀₀(q = 0)` of a polarisation and
/// the density of states of a Drude limit for the two to be accepted as the
/// same Fermi surface ([`screen_metal`]).
pub const SURFACE_AGREEMENT: f64 = 1e-6;

/// How the refusal of a metal's limit `q → 0` begins, whichever module
/// refuses it.
pub const METAL_LIMIT: &str = "the polarisation of a metal in the limit q → 0";

/// Which transitions screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screening {
    /// Constrained RPA: every transition except those inside the band group
    /// the Wannier functions were built from.
    Constrained,
    /// RPA: every transition.
    Full,
}

/// What to compute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Which transitions screen.
    pub screening: Screening,
    /// Number of lowest bands of the Bloch set in the polarisation.
    pub bands: usize,
    /// The dielectric cutoff `E_eps` on `|q+G|²/2`, in Hartree.
    pub cutoff: f64,
    /// Step of the band sequence: the interaction is also computed with
    /// `bands − band_step` and `bands − 2 band_step` bands.
    pub band_step: usize,
    /// Step of the cutoff sequence, in Hartree: the interaction is also
    /// computed at `cutoff − cutoff_step` and `cutoff − 2 cutoff_step`.
    pub cutoff_step: f64,
    /// How the matrix elements of the polarisation are obtained.
    pub elements: polarisation::Elements,
    /// Shells and exchange, as for the bare interaction.
    pub interactions: interactions::Controls,
}

/// A screened interaction with the bare one from the same assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct Screened {
    /// The screened elements; its `screening` says how they were obtained.
    pub interactions: Interactions,
    /// The bare elements: what [`interactions::run`] returns.
    pub bare: Interactions,
}

/// `sqrt(4π)/|q+G|`, zero at `Q = 0` (see the module docs).
pub(crate) fn roots(point: &QPoint) -> Vec<f64> {
    point
        .squares
        .iter()
        .map(|&square| {
            if square > 0.0 {
                (4.0 * std::f64::consts::PI / square).sqrt()
            } else {
                0.0
            }
        })
        .collect()
}

/// The sheet of the supercell of `bloch` for the slab-truncated interaction:
/// one mesh division along the third vector, which is perpendicular to the
/// first two.
pub(crate) fn supercell_sheet(bloch: &Bloch) -> Result<Sheet> {
    let mesh = bloch.mesh();
    if mesh[2] != 1 {
        return Err(unsupported(
            format!(
                "the slab-truncated Coulomb interaction on mesh {mesh:?}, with more than one division along the third lattice vector"
            ),
            "a sheet repeats along the vacuum direction only through the cell; use one mesh division along the third vector",
        ));
    }
    let direct = bloch.cell().direct();
    Sheet::new(std::array::from_fn(|i| {
        std::array::from_fn(|a| direct[i][a] * mesh[i] as f64)
    }))
}

/// `v_c(q+G)^{1/2}` of the slab-truncated interaction for every plane wave of
/// mesh point `q`, zero at `Q = 0` (see the module docs, *A sheet*).
fn slab_roots(
    cell: &qemicore_pw::basis::Cell,
    mesh: [usize; 3],
    sheet: &Sheet,
    point: &QPoint,
    q: usize,
) -> Vec<f64> {
    let coordinates = mesh_coordinates(mesh, q);
    point
        .vectors
        .iter()
        .map(|g| {
            let fraction: [f64; 3] = std::array::from_fn(|a| {
                (coordinates[a] as f64 + mesh[a] as f64 * f64::from(g[a])) / mesh[a] as f64
            });
            let index = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
            let m = index(coordinates[2]) + index(mesh[2]) * i64::from(g[2]);
            sheet.kernel(cell.reciprocal(fraction), m).sqrt()
        })
        .collect()
}

/// The Cholesky factor `L` of `ε̃ = 1 − v^{1/2} P v^{1/2}`, column-major with
/// only the lower triangle meaningful, and its smallest pivot.
fn factorise(ctx: &Ctx, point: &QPoint, roots: &[f64]) -> Result<(Vec<Complex>, f64)> {
    let size = roots.len();
    let mut lower = vec![Complex::ZERO; size * size];
    for column in 0..size {
        for row in column..size {
            let screened = point
                .matrix
                .get(row, column)
                .scale(roots[row] * roots[column]);
            lower[column * size + row] = if row == column {
                Complex::real(1.0 - screened.re)
            } else {
                -screened
            };
        }
    }
    let mut smallest = f64::INFINITY;
    for column in 0..size {
        ctx.check_cancelled()?;
        for earlier in 0..column {
            let factor = lower[earlier * size + column].conj();
            if factor.re != 0.0 || factor.im != 0.0 {
                for row in column..size {
                    let update = lower[earlier * size + row] * factor;
                    lower[column * size + row] = lower[column * size + row] - update;
                }
            }
        }
        let pivot = lower[column * size + column].re;
        if pivot.is_nan() || pivot < 1.0 - PIVOT_TOLERANCE {
            return Err(numeric(
                "qemicore_wannier::crpa",
                format!(
                    "the symmetrised dielectric matrix has pivot {pivot} below one at plane wave {column}: the polarisation is not negative semidefinite"
                ),
            ));
        }
        smallest = smallest.min(pivot);
        let diagonal = pivot.sqrt();
        lower[column * size + column] = Complex::real(diagonal);
        for row in column + 1..size {
            lower[column * size + row] = lower[column * size + row].scale(1.0 / diagonal);
        }
    }
    Ok((lower, smallest))
}

/// Solve `L z = x` in place.
fn forward_solve(lower: &[Complex], size: usize, x: &mut [Complex]) {
    for column in 0..size {
        let value = x[column].scale(1.0 / lower[column * size + column].re);
        x[column] = value;
        if value.re != 0.0 || value.im != 0.0 {
            for row in column + 1..size {
                x[row] = x[row] - lower[column * size + row] * value;
            }
        }
    }
}

fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

/// The inverse `ε̃(q)⁻¹` of the symmetrised dielectric matrix of one mesh
/// point, `ε̃ = 1 − v^{1/2} P v^{1/2}` with `v^{1/2} = 0` at `Q = 0`.
///
/// # Errors
/// Refuses a malformed or oversized point and a polarisation that is not
/// negative semidefinite; propagates cancellation.
pub fn inverse_dielectric(ctx: &Ctx, point: &QPoint) -> Result<CMatrix> {
    check_point(point)?;
    let roots = roots(point);
    let size = roots.len();
    let (lower, _) = factorise(ctx, point, &roots)?;
    // Column c of L⁻¹, then ε̃⁻¹ = L⁻† L⁻¹.
    let mut inverse_factor = vec![Complex::ZERO; size * size];
    for column in 0..size {
        let slot = &mut inverse_factor[column * size..(column + 1) * size];
        slot[column] = Complex::ONE;
        forward_solve(&lower, size, slot);
    }
    let mut out = CMatrix::zeros(size, size);
    for column in 0..size {
        for row in column..size {
            let mut total = Complex::ZERO;
            for k in row..size {
                total += inverse_factor[row * size + k].conj() * inverse_factor[column * size + k];
            }
            if row == column {
                out.set(row, row, Complex::real(total.re));
            } else {
                out.set(row, column, total);
                out.set(column, row, total.conj());
            }
        }
    }
    Ok(out)
}

/// The screened interaction `W_{GG'}(q) = v^{1/2} ε̃⁻¹ v^{1/2}` of one mesh
/// point in Hartree Bohr³, Hermitian. Its `Q = 0` row and column are zero:
/// that term is the Madelung term of the assembly, not part of this matrix.
///
/// # Errors
/// As [`inverse_dielectric`].
pub fn screened_interaction(ctx: &Ctx, point: &QPoint) -> Result<CMatrix> {
    let mut out = inverse_dielectric(ctx, point)?;
    let roots = roots(point);
    for column in 0..roots.len() {
        for row in 0..roots.len() {
            out.set(
                row,
                column,
                out.get(row, column).scale(roots[row] * roots[column]),
            );
        }
    }
    Ok(out)
}

/// The dielectric function `1/[ε̃⁻¹]₀₀(q)` of one mesh point with local
/// fields, the head being the shortest `q + G`.
///
/// # Errors
/// As [`inverse_dielectric`], and refuses the mesh point `q = 0`, whose limit
/// is not computed.
pub fn dielectric_function(ctx: &Ctx, point: &QPoint) -> Result<f64> {
    check_point(point)?;
    if point.squares.first().is_none_or(|&square| square <= 0.0) {
        return Err(unsupported(
            "the dielectric function at q = 0",
            "the limit q → 0 of the head of the polarisation is not computed; ask at a nonzero mesh point",
        ));
    }
    let roots = roots(point);
    let (lower, _) = factorise(ctx, point, &roots)?;
    Ok(1.0 / head_of(&lower, roots.len()))
}

/// `[ε̃⁻¹]₀₀ = ‖L⁻¹ e₀‖²`.
fn head_of(lower: &[Complex], size: usize) -> f64 {
    let mut unit = vec![Complex::ZERO; size];
    if let Some(first) = unit.first_mut() {
        *first = Complex::ONE;
    }
    forward_solve(lower, size, &mut unit);
    inner(&unit, &unit).re
}

/// `t_i = ⟨n_i²/(Σ_j λ_j n_j²)⟩` over the unit sphere for positive `λ`:
/// with `1/A = ∫₀^∞ exp(−sA) ds` and a Gaussian average,
/// `t_i = ½ ∫₀^∞ (1 + sλ_i)⁻¹ Π_j (1 + sλ_j)^{-1/2} ds`, evaluated by the
/// trapezoidal rule in `x = ln s` with step [`AVERAGE_STEP`]. The integrand
/// is analytic in the strip `|Im x| < π` for every `λ`, so the rule converges
/// as `exp(−2π²/h)` — to rounding — however anisotropic the tensor; the range
/// is cut where the integrand has fallen below `1e-20` of its scale.
fn direction_moments(values: [f64; 3]) -> [f64; 3] {
    let (low, high) = (
        values.iter().copied().fold(f64::INFINITY, f64::min),
        values.iter().copied().fold(0.0, f64::max),
    );
    let (start, end) = (-high.ln() - 46.0, -low.ln() + 32.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // A few thousand steps.
    let steps = ((end - start) / AVERAGE_STEP).ceil() as usize;
    let mut out = [0.0; 3];
    for step in 0..=steps {
        let s = (start + step as f64 * AVERAGE_STEP).exp();
        let factors = values.map(|value| 1.0 + s * value);
        let common = 0.5 * s * AVERAGE_STEP / (factors[0] * factors[1] * factors[2]).sqrt();
        for i in 0..3 {
            out[i] += common / factors[i];
        }
    }
    out
}

/// `⟨1/(q̂·ε·q̂)⟩` and `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩` over the unit sphere for a
/// positive definite `ε`, in its principal axes by [`direction_moments`].
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
pub(crate) fn sphere_average(ctx: &Ctx, tensor: &[[f64; 3]; 3]) -> Result<(f64, [[f64; 3]; 3])> {
    let (values, vectors, _) = principal_axes(ctx, tensor)?;
    let moments = direction_moments(values);
    let mut out = [[0.0; 3]; 3];
    for (i, &moment) in moments.iter().enumerate() {
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] += moment * (vectors.get(a, i) * vectors.get(b, i).conj()).re;
            }
        }
    }
    Ok(((moments[0] + moments[1]) + moments[2], out))
}

/// Ascending eigenvalues of a real symmetric 3 × 3 tensor and `tensor^{-1/2}`
/// (meaningful for a positive definite one).
pub(crate) fn principal(ctx: &Ctx, tensor: &[[f64; 3]; 3]) -> Result<([f64; 3], [[f64; 3]; 3])> {
    let (values, _, root) = principal_axes(ctx, tensor)?;
    Ok((values, root))
}

/// Ascending eigenvalues, eigenvectors (columns) and `tensor^{-1/2}` of a
/// real symmetric 3 × 3 tensor.
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
fn principal_axes(ctx: &Ctx, tensor: &[[f64; 3]; 3]) -> Result<([f64; 3], CMatrix, [[f64; 3]; 3])> {
    let mut matrix = CMatrix::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            matrix.set(a, b, Complex::real(0.5 * (tensor[a][b] + tensor[b][a])));
        }
    }
    let (values, vectors) = eigh(ctx, &matrix)?;
    let values: [f64; 3] = std::array::from_fn(|i| values[i]);
    let mut root = [[0.0; 3]; 3];
    for (i, &value) in values.iter().enumerate() {
        let scale = 1.0 / value.sqrt();
        for a in 0..3 {
            for b in 0..3 {
                root[a][b] += scale * (vectors.get(a, i) * vectors.get(b, i).conj()).re;
            }
        }
    }
    Ok((values, vectors, root))
}

/// The `q = 0` limit assembled for one factorised body.
struct ZeroLimit {
    /// `z_a = L⁻¹ U_a`, with `U_a` the Cartesian components of the wings of
    /// `ε̃` and `L` the Cholesky factor of the body.
    wings: [Vec<Complex>; 3],
    macroscopic: Macroscopic,
    /// `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩`.
    moments: [[f64; 3]; 3],
}

/// The macroscopic tensor and the averaged body correction of the `q = 0`
/// point `point`, whose body (with `v^{1/2} = 0` at `G = 0`) is factorised in
/// `lower`, from the head and wings `limit` (see the module docs).
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
fn zero_limit(
    ctx: &Ctx,
    point: &QPoint,
    roots: &[f64],
    lower: &[Complex],
    limit: &Limit,
) -> Result<ZeroLimit> {
    let size = roots.len();
    if limit.vectors != point.vectors
        || limit.wings.len() != size
        || point.squares.first().is_none_or(|&square| square != 0.0)
    {
        return Err(invalid(
            "wannier.head",
            "the limit q → 0 was computed on another basis than the q = 0 point of the polarisation",
        ));
    }
    let root = (4.0 * std::f64::consts::PI).sqrt();
    let mut wings: [Vec<Complex>; 3] = std::array::from_fn(|a| {
        (0..size)
            .map(|g| {
                if g == 0 {
                    Complex::ZERO
                } else {
                    limit.wings[g][a].scale(-roots[g] * root)
                }
            })
            .collect()
    });
    for wing in &mut wings {
        forward_solve(lower, size, wing);
    }
    let without = limit.without_local_fields();
    let mut tensor = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            tensor[a][b] = without[a][b] - inner(&wings[a], &wings[b]).re;
        }
    }
    let (values, _) = principal(ctx, &tensor)?;
    let (values_without, _) = principal(ctx, &without)?;
    if values
        .iter()
        .chain(&values_without)
        .any(|value| value.is_nan() || *value < 1.0 - PIVOT_TOLERANCE)
    {
        return Err(numeric(
            "qemicore_wannier::crpa",
            format!(
                "the macroscopic dielectric tensor has principal values {values:?} (without local fields {values_without:?}), not all at least one: the head, wings and body of the polarisation are not one negative semidefinite matrix"
            ),
        ));
    }
    let (average_inverse, moments) = sphere_average(ctx, &tensor)?;
    Ok(ZeroLimit {
        wings,
        macroscopic: Macroscopic {
            tensor,
            without_local_fields: without,
            principal: values,
            principal_without_local_fields: values_without,
            average_inverse,
        },
        moments,
    })
}

/// The macroscopic dielectric tensor, with and without local fields, of the
/// limit `q → 0` of a polarisation: `point` is its mesh point `q = 0` (the
/// body) and `limit` the head and wings from [`head::run`] at the same
/// cutoff.
///
/// # Errors
/// As [`inverse_dielectric`]; refuses a point that is not `q = 0` or whose
/// basis differs from that of `limit`, and a tensor with a principal value
/// below one.
pub fn macroscopic_dielectric(ctx: &Ctx, point: &QPoint, limit: &Limit) -> Result<Macroscopic> {
    check_point(point)?;
    let roots = roots(point);
    let (lower, _) = factorise(ctx, point, &roots)?;
    Ok(zero_limit(ctx, point, &roots, &lower, limit)?.macroscopic)
}

/// `(ξ, ξ_ε)`: the Madelung constant of the supercell of `bloch` and that of
/// the screened kernel `4π/(q·ε·q)` on it, `ξ(ε^{-1/2} Λ)/√det ε`.
pub(crate) fn screened_madelung(
    ctx: &Ctx,
    bloch: &Bloch,
    tensor: &[[f64; 3]; 3],
) -> Result<(f64, f64)> {
    let mesh = bloch.mesh();
    let direct = bloch.cell().direct();
    let vectors: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|a| direct[i][a] * mesh[i] as f64));
    madelung_pair(ctx, vectors, tensor)
}

/// `(ξ, ξ_ε)` of the lattice with Cartesian rows `vectors`.
fn madelung_pair(ctx: &Ctx, vectors: [[f64; 3]; 3], tensor: &[[f64; 3]; 3]) -> Result<(f64, f64)> {
    let lattice = |rows: [[f64; 3]; 3]| {
        Lattice::new(std::array::from_fn(|i| {
            std::array::from_fn(|a| Length::bohr(rows[i][a]))
        }))
    };
    let bare = interactions::madelung(ctx, &lattice(vectors)?)?;
    let (values, root) = principal(ctx, tensor)?;
    let mapped: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|a| {
            (root[a][0] * vectors[i][0] + root[a][1] * vectors[i][1]) + root[a][2] * vectors[i][2]
        })
    });
    let determinant = values[0] * values[1] * values[2];
    let screened = interactions::madelung(ctx, &lattice(mapped)?)? / determinant.sqrt();
    Ok((bare, screened))
}

fn check_point(point: &QPoint) -> Result<()> {
    let size = point.vectors.len();
    if point.squares.len() != size || point.matrix.rows() != size || point.matrix.cols() != size {
        return Err(invalid(
            "wannier.polarisation",
            "a mesh point of the polarisation needs one length and one row and column per plane wave",
        ));
    }
    if size > MAX_PLANE_WAVES {
        return Err(unsupported(
            format!("a dielectric matrix of {size} plane waves"),
            "the dense factorisation is limited to 2048 plane waves per mesh point; lower the dielectric cutoff",
        ));
    }
    let mut largest: f64 = 0.0;
    for z in point.matrix.as_slice() {
        largest = largest.max(z.abs());
    }
    if !largest.is_finite() || point.squares.iter().any(|square| !square.is_finite()) {
        return Err(invalid(
            "wannier.polarisation",
            "the polarisation holds nonfinite values",
        ));
    }
    for column in 0..size {
        for row in column..size {
            let defect =
                (point.matrix.get(row, column) - point.matrix.get(column, row).conj()).abs();
            if defect > HERMITICITY * largest {
                return Err(invalid(
                    "wannier.polarisation",
                    format!(
                        "the polarisation is not Hermitian (defect {defect:e} at ({row}, {column}))"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// The index on the supercell grid of every `q + G` of mesh point `q`,
/// refusing a plane wave beyond the Nyquist planes of the supercell grid and
/// one listed with another length than its own.
pub(crate) fn supercell_indices(bloch: &Bloch, point: &QPoint, q: usize) -> Result<Vec<usize>> {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let cell = bloch.cell();
    let dims: [usize; 3] = std::array::from_fn(|a| mesh[a] * grid[a]);
    let coordinates = mesh_coordinates(mesh, q);
    let mut indices = Vec::with_capacity(point.vectors.len());
    for (g, &square) in point.vectors.iter().zip(&point.squares) {
        let mut index = 0;
        let mut fraction = [0.0; 3];
        for axis in 0..3 {
            let size = i64::try_from(dims[axis]).unwrap_or(i64::MAX);
            let divisions = i64::try_from(mesh[axis]).unwrap_or(1);
            let frequency =
                i64::try_from(coordinates[axis]).unwrap_or(0) + divisions * i64::from(g[axis]);
            if 2 * frequency.abs() >= size {
                return Err(unsupported(
                    format!(
                        "a dielectric cutoff that reaches plane wave {g:?} of mesh point {q}, beyond the Nyquist planes of the supercell grid"
                    ),
                    "the Wannier densities are not resolved there; lower the dielectric cutoff or use a finer cell grid",
                ));
            }
            index = index * dims[axis] + usize::try_from(frequency.rem_euclid(size)).unwrap_or(0);
            fraction[axis] = frequency as f64 / divisions as f64;
        }
        let vector = cell.reciprocal(fraction);
        let expected = dot3(vector, vector);
        if (square - expected).abs() > 1e-9 * expected.max(1.0) {
            return Err(invalid(
                "wannier.polarisation",
                format!(
                    "plane wave {g:?} of mesh point {q} is listed with |q+G|² = {square}, not {expected}"
                ),
            ));
        }
        indices.push(index);
    }
    Ok(indices)
}

/// One mesh point of a screen.
pub(crate) struct Factor {
    coordinates: [usize; 3],
    /// Index on the supercell grid of every `q + G`.
    indices: Vec<usize>,
    roots: Vec<f64>,
    lower: Vec<Complex>,
    pivot: f64,
    head: f64,
    shortest: f64,
    /// At `q = 0` with a limit: `z_a = L⁻¹ U_a`, see [`ZeroLimit`].
    wings: Option<[Vec<Complex>; 3]>,
}

/// What screens the `Q = 0` term of a static screen.
#[derive(Clone, Copy)]
pub(crate) enum Zero<'a> {
    /// Nothing: the bare module's Madelung term.
    Bare,
    /// The k·p limit `q → 0` of an insulating polarisation.
    Limit(&'a Limit),
    /// The static (Thomas–Fermi) limit of a metal, whose Drude limit says
    /// that it conducts in three directions.
    Metal(&'a Drude),
}

/// Refuse a Drude limit with no Fermi surface or one that does not conduct
/// in every direction (see the module docs, *Metals*).
pub(crate) fn check_conducting(drude: &Drude) -> Result<()> {
    let largest = drude.principal[2];
    let conducts = drude.states > 0
        && largest > 0.0
        && drude.principal[0].is_finite()
        && drude.principal[0] > CONDUCTING * largest;
    if conducts {
        Ok(())
    } else {
        Err(unsupported(
            format!(
                "{METAL_LIMIT} at ω = 0 for a metal that conducts in fewer than three directions (squared plasma frequencies {:?} Ha², {} Fermi-surface states)",
                drude.principal, drude.states
            ),
            "the static Thomas–Fermi limit screens the Q = 0 term completely only for a metal that conducts in three directions; across vacuum or along an axis without dispersion its Fermi-surface term is an artefact of the vanishing hopping; put the partially filled bands in the target, or ask spectral::run at ω > 0 on the imaginary axis",
        ))
    }
}

/// The screening part `W_r − v` of a polarisation, ready to be contracted
/// with transformed densities.
pub(crate) struct Screen {
    mesh: [usize; 3],
    volume: f64,
    factors: Vec<Factor>,
    /// `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩` of the `q = 0` limit; zero without one.
    moments: [[f64; 3]; 3],
    /// The limit `q → 0` that screens the `Q = 0` term, if any.
    long_wavelength: Option<LongWavelength>,
    /// The static limit of a metal that screens it completely, if any.
    thomas_fermi: Option<ThomasFermi>,
    /// For the slab-truncated interaction with a limit: how much the `Q = 0`
    /// term at `q → 0` differs from its average over the `q = 0` cell.
    slab_spread: Option<f64>,
}

/// The static limit of a metal at the mesh point `q = 0` (see the module
/// docs, *Metals*): the factor of the body `1 − v^{1/2} S v^{1/2}` with
/// `S = P_body − P_G0 P_0G'/P_00` in place of `factor`'s, and the record.
fn thomas_fermi(
    ctx: &Ctx,
    bloch: &Bloch,
    point: &QPoint,
    factor: &mut Factor,
    drude: &Drude,
) -> Result<ThomasFermi> {
    check_conducting(drude)?;
    let size = factor.roots.len();
    if point.squares.first().is_none_or(|&square| square != 0.0) || point.vectors.len() != size {
        return Err(invalid(
            "wannier.polarisation",
            "the first mesh point of the polarisation is not q = 0 with G = 0 first",
        ));
    }
    let head = point.matrix.get(0, 0).re;
    let density = -head;
    let expected = drude.density_of_states;
    let agrees = density > 0.0
        && expected > 0.0
        && (density - expected).abs() <= SURFACE_AGREEMENT * expected;
    if !agrees {
        return Err(invalid(
            "wannier.head",
            format!(
                "the polarisation at q = 0 holds −P_00 = {density:e} Hartree⁻¹ Bohr⁻³ but the Drude limit a density of states of {expected:e}: they were computed for different Fermi surfaces, bands or targets"
            ),
        ));
    }
    // D_eff = D − x† B⁻¹ x with x = v^{1/2} σ, σ_G = −P_G0, B the body.
    let mut wing: Vec<Complex> = (0..size)
        .map(|g| {
            if g == 0 {
                Complex::ZERO
            } else {
                point.matrix.get(g, 0).scale(-factor.roots[g])
            }
        })
        .collect();
    forward_solve(&factor.lower, size, &mut wing);
    let effective = density - inner(&wing, &wing).re;
    if effective.is_nan() || effective <= PIVOT_TOLERANCE * density {
        return Err(numeric(
            "qemicore_wannier::crpa",
            format!(
                "the Fermi-surface wings leave a density of states with local fields of {effective:e} against {density:e} without: the polarisation at q = 0 is not negative semidefinite"
            ),
        ));
    }
    // S = P_body − P_G0 P_0G'/P_00: the body once the diverging head is
    // eliminated, the Schur complement of P_00 in P(q = 0).
    let mut schur = point.clone();
    for column in 1..size {
        let right = point.matrix.get(0, column).scale(1.0 / head);
        for row in 1..size {
            let value = schur.matrix.get(row, column) - point.matrix.get(row, 0) * right;
            schur.matrix.set(row, column, value);
        }
    }
    let (lower, pivot) = factorise(ctx, &schur, &factor.roots)?;
    factor.head = head_of(&lower, size);
    factor.lower = lower;
    factor.pivot = pivot;
    let madelung = supercell_madelung(ctx, bloch)?;
    let volume = bloch.cell().volume() * bloch.kpoints() as f64;
    Ok(ThomasFermi {
        velocities: drude.velocities,
        plasma_principal: drude.principal,
        states: drude.states,
        density_of_states: density,
        effective_density_of_states: effective,
        wavevector: (4.0 * std::f64::consts::PI * effective).sqrt(),
        shift: -madelung,
        cell_term: 1.0 / (effective * volume),
        spread: None,
    })
}

impl Screen {
    pub(crate) fn new(
        ctx: &Ctx,
        bloch: &Bloch,
        polarisation: &Polarisation,
        zero: Zero<'_>,
    ) -> Result<Self> {
        Self::with_coulomb(ctx, bloch, polarisation, zero, Coulomb::Periodic)
    }

    #[allow(clippy::too_many_lines)] // Every mesh point, then the limit at q = 0.
    pub(crate) fn with_coulomb(
        ctx: &Ctx,
        bloch: &Bloch,
        polarisation: &Polarisation,
        zero: Zero<'_>,
        coulomb: Coulomb,
    ) -> Result<Self> {
        let sheet = match coulomb {
            Coulomb::Periodic => None,
            Coulomb::Slab => {
                if matches!(zero, Zero::Metal(_)) {
                    return Err(unsupported(
                        format!(
                            "{METAL_LIMIT} at ω = 0 with the slab-truncated Coulomb interaction"
                        ),
                        "the static limit of a two-dimensional metal is not derived; put the partially filled bands in the target",
                    ));
                }
                Some(supercell_sheet(bloch)?)
            }
        };
        let mesh = bloch.mesh();
        if polarisation.mesh != mesh || polarisation.points.len() != bloch.kpoints() {
            return Err(invalid(
                "wannier.polarisation",
                "the polarisation was computed on another mesh than the Bloch set",
            ));
        }
        let cell = bloch.cell();
        let mut bytes: u64 = 0;
        for point in &polarisation.points {
            let size = point.vectors.len() as u64;
            bytes = bytes.saturating_add(size * size * 16 + size * 32);
        }
        ctx.memory().check(bytes)?;
        let factors = polarisation
            .points
            .par_iter()
            .enumerate()
            .map(|(q, point)| {
                ctx.check_cancelled()?;
                check_point(point)?;
                let coordinates = mesh_coordinates(mesh, q);
                let indices = supercell_indices(bloch, point, q)?;
                let roots = match &sheet {
                    Some(sheet) => slab_roots(&cell, mesh, sheet, point, q),
                    None => roots(point),
                };
                let (lower, pivot) = factorise(ctx, point, &roots)?;
                let head = head_of(&lower, roots.len());
                Ok(Factor {
                    coordinates,
                    indices,
                    head,
                    shortest: point.squares.first().copied().unwrap_or(0.0),
                    roots,
                    lower,
                    pivot,
                    wings: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut factors = factors;
        let mut moments = [[0.0; 3]; 3];
        let mut long_wavelength = None;
        let mut metal = None;
        let mut slab_spread = None;
        if let Zero::Metal(drude) = zero {
            let (Some(point), Some(factor)) = (polarisation.points.first(), factors.first_mut())
            else {
                return Err(invalid(
                    "wannier.polarisation",
                    "the polarisation holds no mesh point",
                ));
            };
            metal = Some(thomas_fermi(ctx, bloch, point, factor, drude)?);
        }
        if let Zero::Limit(limit) = zero {
            let matches = limit.mesh == polarisation.mesh
                && limit.bands == polarisation.bands
                && limit.cutoff.to_bits() == polarisation.cutoff.to_bits()
                && limit.target == polarisation.target;
            if !matches {
                return Err(invalid(
                    "wannier.head",
                    "the limit q → 0 was computed for other bands, cutoff, target or mesh than the polarisation",
                ));
            }
            let (Some(point), Some(factor)) = (polarisation.points.first(), factors.first_mut())
            else {
                return Err(invalid(
                    "wannier.polarisation",
                    "the polarisation holds no mesh point",
                ));
            };
            let zero = zero_limit(ctx, point, &factor.roots, &factor.lower, limit)?;
            factor.wings = Some(zero.wings);
            if let Some(sheet) = &sheet {
                // A sheet: the head and the body weights averaged over the
                // q = 0 cell (module docs, *A sheet*).
                let (head, weights, at_zero) = sheet.cell_average(&zero.macroscopic.tensor);
                moments = weights;
                let volume = sheet.volume();
                let bare = sheet.madelung(ctx)?;
                long_wavelength = Some(LongWavelength {
                    velocities: limit.velocities,
                    macroscopic: zero.macroscopic,
                    madelung: bare + head / volume,
                    shift: head / volume,
                    spread: None,
                });
                slab_spread = Some((at_zero - head).abs() / volume);
            } else {
                moments = zero.moments;
                let (bare, screened) = screened_madelung(ctx, bloch, &zero.macroscopic.tensor)?;
                long_wavelength = Some(LongWavelength {
                    velocities: limit.velocities,
                    macroscopic: zero.macroscopic,
                    madelung: screened,
                    shift: screened - bare,
                    spread: None,
                });
            }
        }
        Ok(Self {
            mesh,
            volume: cell.volume() * bloch.kpoints() as f64,
            factors,
            moments,
            long_wavelength,
            thomas_fermi: metal,
            slab_spread,
        })
    }

    fn largest(&self) -> usize {
        self.factors
            .iter()
            .map(|factor| factor.roots.len())
            .max()
            .unwrap_or(0)
    }

    fn smallest_pivot(&self) -> f64 {
        self.factors
            .iter()
            .map(|factor| factor.pivot)
            .fold(f64::INFINITY, f64::min)
    }

    /// The response at the shortest nonzero wavevectors of the mesh.
    fn head(&self, madelung: f64) -> Option<Head> {
        let shortest = self
            .factors
            .iter()
            .map(|factor| factor.shortest)
            .filter(|&square| square > 0.0)
            .fold(f64::INFINITY, f64::min);
        if !shortest.is_finite() {
            return None;
        }
        let (mut total, mut points) = (0.0, 0_usize);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for factor in &self.factors {
            if factor.shortest > 0.0 && factor.shortest <= shortest * (1.0 + 1e-9) {
                total += factor.head;
                points += 1;
                low = low.min(factor.head);
                high = high.max(factor.head);
            }
        }
        let mean = total / points as f64;
        Some(Head {
            wavevector: shortest.sqrt(),
            points,
            inverse_dielectric: mean,
            range: (low, high),
            excess: madelung * (1.0 - mean),
        })
    }
}

impl Correction for Screen {
    #[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
    fn energy(&self, a: &[Complex], b: &[Complex], shift: [i32; 3]) -> Complex {
        let mut total = Complex::ZERO;
        let moved = shift != [0, 0, 0];
        for factor in &self.factors {
            let size = factor.roots.len();
            let gather = |density: &[Complex]| -> Vec<Complex> {
                factor
                    .indices
                    .iter()
                    .zip(&factor.roots)
                    .map(|(&index, &root)| density[index].scale(root))
                    .collect()
            };
            let (mut left, mut right) = (gather(a), gather(b));
            let bare = inner(&left, &right);
            forward_solve(&factor.lower, size, &mut left);
            forward_solve(&factor.lower, size, &mut right);
            let mut term = inner(&left, &right) - bare;
            if let Some(wings) = &factor.wings {
                // The body of the inverse at q → 0, averaged over directions:
                // B⁻¹ + Σ_ab ⟨q̂_a q̂_b/(q̂·ε·q̂)⟩ B⁻¹ U_a U_b† B⁻¹.
                let from_left: [Complex; 3] = std::array::from_fn(|a| inner(&left, &wings[a]));
                let to_right: [Complex; 3] = std::array::from_fn(|b| inner(&wings[b], &right));
                for a in 0..3 {
                    for b in 0..3 {
                        term += (from_left[a] * to_right[b]).scale(self.moments[a][b]);
                    }
                }
            }
            if moved {
                // exp(−i q·R) with q·R = 2π Σ m_i R_i / N_i, as in the bare kernel.
                let mut fraction = 0.0;
                for ((&divisions, &coordinate), &step) in
                    self.mesh.iter().zip(&factor.coordinates).zip(&shift)
                {
                    let size = i64::try_from(divisions).unwrap_or(1);
                    let product =
                        (i64::try_from(coordinate).unwrap_or(0) * i64::from(step)).rem_euclid(size);
                    fraction += product as f64 / size as f64;
                }
                let angle = std::f64::consts::TAU * fraction;
                term = term * Complex::new(angle.cos(), -angle.sin());
            }
            total += term;
        }
        let total = total.scale(1.0 / self.volume);
        match (&self.long_wavelength, &self.thomas_fermi) {
            // The Q = 0 term: ξ_ε in place of the bare module's ξ.
            (Some(limit), _) => total + (a[0].conj() * b[0]).scale(limit.shift),
            // A metal at ω = 0: screened completely, −ξ cancels it.
            (None, Some(metal)) => total + (a[0].conj() * b[0]).scale(metal.shift),
            (None, None) => total,
        }
    }
}

pub(crate) fn onsite(interactions: &Interactions) -> Vec<f64> {
    let count = interactions.wannier;
    (0..count)
        .map(|i| interactions.density[i * count + i])
        .collect()
}

/// `" (and n more)"` for a warning that names the first of several functions.
fn others(count: usize) -> String {
    if count > 1 {
        format!(" (and {} more)", count - 1)
    } else {
        String::new()
    }
}

/// The warnings a sequence of on-site elements earns: one per kind of
/// misbehaviour, naming the first function that shows it.
fn assess(name: &str, rungs: &[Rung], bare: &[f64], warnings: &mut Vec<String>) {
    let [.., first, second, last] = rungs else {
        return;
    };
    // (function, earlier step, later step, screening effect) per kind.
    let mut turned: Vec<(usize, f64, f64, f64)> = Vec::new();
    let mut growing = Vec::new();
    let mut large = Vec::new();
    for (i, &unscreened) in bare.iter().enumerate() {
        let entry = (
            i,
            second.onsite[i] - first.onsite[i],
            last.onsite[i] - second.onsite[i],
            unscreened - last.onsite[i],
        );
        let (_, earlier, later, effect) = entry;
        if earlier * later < 0.0 {
            turned.push(entry);
        } else if later.abs() > earlier.abs() {
            growing.push(entry);
        }
        if later.abs() > CONVERGENCE_FRACTION * effect.abs() {
            large.push(entry);
        }
    }
    if let Some(&(i, earlier, later, _)) = turned.first() {
        warnings.push(format!(
            "the {name} sequence of U for function {i}{} is not monotone: steps of {earlier:e} and {later:e} Ha",
            others(turned.len())
        ));
    }
    if let Some(&(i, earlier, later, _)) = growing.first() {
        warnings.push(format!(
            "the steps of the {name} sequence of U for function {i}{} grow: {earlier:e} then {later:e} Ha",
            others(growing.len())
        ));
    }
    if let Some(&(i, _, later, effect)) = large.first() {
        warnings.push(format!(
            "the last step of the {name} sequence of U for function {i}{}, {later:e} Ha, exceeds {CONVERGENCE_FRACTION} of the screening effect {effect:e} Ha",
            others(large.len())
        ));
    }
}

/// The band group of the Wannier functions: the bands with weight in the
/// gauge, which must be as many as the functions.
/// `p_nk = Σ_j |V_nj(k)|²`: the weight of every band of the Bloch set in the
/// subspace of the Wannier functions, per mesh point.
fn projections(bloch: &Bloch, wannier: &Wannier) -> Vec<Vec<f64>> {
    let count = wannier.gauge.first().map_or(0, CMatrix::cols);
    wannier
        .gauge
        .iter()
        .map(|gauge| {
            (0..bloch.bands())
                .map(|band| {
                    let mut weight = 0.0;
                    for j in 0..count {
                        weight += gauge.get(band, j).norm_sqr();
                    }
                    weight
                })
                .collect()
        })
        .collect()
}

/// The subspace of the Wannier functions: an isolated band group, or the
/// weights of an entangled one.
pub(crate) enum Target {
    Group(Vec<usize>),
    Entangled {
        bands: Vec<usize>,
        weights: Vec<Vec<f64>>,
    },
}

/// The band group of the Wannier functions when the bands with weight are as
/// many as the functions; the weights of every band otherwise.
pub(crate) fn target_of(bloch: &Bloch, wannier: &Wannier) -> Target {
    let count = wannier.gauge.first().map_or(0, CMatrix::cols);
    let weights = projections(bloch, wannier);
    let bands: Vec<usize> = (0..bloch.bands())
        .filter(|&band| weights.iter().any(|row| row[band] > TARGET_WEIGHT))
        .collect();
    if bands.len() == count {
        Target::Group(bands)
    } else {
        Target::Entangled { bands, weights }
    }
}

pub(crate) fn check_gauge(bloch: &Bloch, wannier: &Wannier) -> Result<()> {
    let count = wannier.gauge.first().map_or(0, CMatrix::cols);
    let fits = count > 0
        && wannier.gauge.len() == bloch.kpoints()
        && wannier
            .gauge
            .iter()
            .all(|gauge| gauge.rows() == bloch.bands() && gauge.cols() == count);
    if fits {
        Ok(())
    } else {
        Err(invalid(
            "wannier.gauge",
            "the gauge needs one matrix per mesh point with a row per band of the Bloch set",
        ))
    }
}

pub(crate) fn label(polarisation: &Polarisation) -> Kind {
    if polarisation.target.is_empty() {
        Kind::RpaStatic
    } else {
        Kind::CrpaStatic
    }
}

pub(crate) fn record(
    polarisation: &Polarisation,
    screen: &Screen,
    bare: &Interactions,
    projected: Option<interactions::Projected>,
) -> interactions::Screening {
    let reduced = projected
        .as_ref()
        .map_or(0, |projected| projected.reduced_transitions);
    interactions::Screening {
        bands: polarisation.bands,
        cutoff: polarisation.cutoff,
        mesh: polarisation.mesh,
        target: polarisation.target.clone(),
        kept_transitions: polarisation.kept,
        removed_transitions: polarisation.removed,
        equals_rpa: polarisation.removed == 0 && reduced == 0,
        projected,
        largest_matrix: screen.largest(),
        smallest_pivot: screen.smallest_pivot(),
        bare_onsite: onsite(bare),
        band_sequence: Vec::new(),
        cutoff_sequence: Vec::new(),
        head: screen.head(bare.madelung).map(|head| {
            if screen.long_wavelength.is_some() || screen.thomas_fermi.is_some() {
                Head {
                    excess: 0.0,
                    ..head
                }
            } else {
                head
            }
        }),
        long_wavelength: screen.long_wavelength.map(|limit| LongWavelength {
            spread: screen.slab_spread.or_else(|| {
                screen
                    .head(bare.madelung)
                    .map(|head| (bare.madelung * head.inverse_dielectric - limit.madelung).abs())
            }),
            ..limit
        }),
        thomas_fermi: screen.thomas_fermi.map(|metal| ThomasFermi {
            spread: screen
                .head(bare.madelung)
                .map(|head| bare.madelung * head.inverse_dielectric),
            ..metal
        }),
        warnings: Vec::new(),
    }
}

pub(crate) fn head_warning(screening: &mut interactions::Screening, screened: &[f64]) {
    if let Some(metal) = screening.thomas_fermi {
        if metal.shift > 0.0 {
            screening.warnings.push(format!(
                "screening the Q = 0 term raised every density-density element by {:e} Ha: the Madelung constant of this supercell is negative (an elongated supercell), so screening that term completely raises a screened element, which may exceed the bare one",
                metal.shift
            ));
        }
        let large: Vec<(usize, f64)> = screening
            .bare_onsite
            .iter()
            .zip(screened)
            .map(|(unscreened, value)| unscreened - value)
            .enumerate()
            .filter(|(_, effect)| metal.cell_term > CONVERGENCE_FRACTION * effect.abs())
            .collect();
        if let Some(&(i, effect)) = large.first() {
            screening.warnings.push(format!(
                "the Q = 0 term of this metal was screened completely; with the screened interaction at q = 0, 1/D_eff, the q = 0 term of the sum would be {:e} Ha, more than {CONVERGENCE_FRACTION} of the screening effect {effect:e} Ha on U of function {i}{}: the mesh does not resolve the Thomas–Fermi length 1/k_TF = {:.4} Bohr",
                metal.cell_term,
                others(large.len()),
                1.0 / metal.wavevector
            ));
        }
        return;
    }
    if let Some(limit) = screening.long_wavelength {
        if limit.shift > 0.0 {
            screening.warnings.push(format!(
                "screening the Q = 0 term raised every density-density element by {:e} Ha: the Madelung constant of this supercell is negative (an elongated supercell), so a screened element may exceed the bare one",
                limit.shift
            ));
        }
        let large: Vec<(usize, f64)> = screening
            .bare_onsite
            .iter()
            .zip(screened)
            .map(|(unscreened, value)| unscreened - value)
            .enumerate()
            .filter(|(_, effect)| {
                limit
                    .spread
                    .is_some_and(|spread| spread > CONVERGENCE_FRACTION * effect.abs())
            })
            .collect();
        if let (Some(&(i, effect)), Some(spread)) = (large.first(), limit.spread) {
            screening.warnings.push(format!(
                "the Q = 0 term screened by the head at the shortest wavevectors of the mesh instead of its limit q → 0 would differ by {spread:e} Ha, more than {CONVERGENCE_FRACTION} of the screening effect {effect:e} Ha on U of function {i}{}: the mesh does not resolve how the screening varies near q = 0",
                others(large.len())
            ));
        }
        return;
    }
    let Some(head) = screening.head else {
        screening.warnings.push(
            "the mesh has one point: the response at small wavevectors was not sampled and the unscreened Q = 0 term has no estimate".into(),
        );
        return;
    };
    let exceeded: Vec<(usize, f64)> = screening
        .bare_onsite
        .iter()
        .zip(screened)
        .map(|(unscreened, value)| unscreened - value)
        .enumerate()
        .filter(|(_, effect)| head.excess.abs() > CONVERGENCE_FRACTION * effect.abs())
        .collect();
    if let Some(&(i, effect)) = exceeded.first() {
        screening.warnings.push(format!(
            "the unscreened Q = 0 term is estimated to shift U of function {i}{} by {:e} Ha, more than {CONVERGENCE_FRACTION} of the screening effect {effect:e} Ha: the mesh is too coarse for the head of the screened interaction",
            others(exceeded.len()),
            head.excess
        ));
    }
}

/// Whether a partially filled state among the lowest `bands` bands screens:
/// one outside the target group, or not wholly in an entangled subspace, or
/// any for the RPA (`target` `None`).
pub(crate) fn fermi_surface(bloch: &Bloch, bands: usize, target: Option<&Target>) -> bool {
    screening_surface(bloch, 0..bands, target)
}

/// [`fermi_surface`] among the bands in `range` only.
fn screening_surface(
    bloch: &Bloch,
    range: std::ops::Range<usize>,
    target: Option<&Target>,
) -> bool {
    let partial = |f: f64| {
        f.abs() > polarisation::OCCUPATION_TOLERANCE
            && (f - 1.0).abs() > polarisation::OCCUPATION_TOLERANCE
    };
    let end = range.end.min(bloch.bands());
    let start = range.start.min(end);
    (0..bloch.kpoints()).any(|k| {
        bloch.occupations(k)[start..end]
            .iter()
            .enumerate()
            .any(|(offset, &f)| {
                let band = start + offset;
                partial(f)
                    && match target {
                        None => true,
                        Some(Target::Group(group)) => !group.contains(&band),
                        Some(Target::Entangled { weights, .. }) => {
                            weights[k][band] < 1.0 - polarisation::SUBSPACE_TOLERANCE
                        }
                    }
            })
    })
}

/// The warning a screened result of a metal carries when its `Q = 0` term
/// is left bare (states without a Hamiltonian, through [`run`] or
/// [`screen`]; see the module docs).
pub const METAL_WARNING: &str = "a partially filled band outside the target screens (a metal): its Fermi-surface term enters at the mesh points, but the Q = 0 term is left bare — these states carry no Hamiltonian, so the limit q → 0 of the metal, which screens that term completely, was not taken (crpa::screen_metal takes it with a supplied Drude limit) — so every density-density element carries the unscreened Madelung term; the head estimate gives its size";

/// What screens the `Q = 0` term at each band count of [`run`].
enum Stages {
    Bare,
    Limit(Vec<Limit>),
    Metal(Vec<Drude>),
}

/// Screen the interactions between the Wannier functions of `wannier` with a
/// given polarisation, at its one setting and without convergence sequences.
///
/// This is the assembly [`run`] uses, exposed for a polarisation obtained
/// some other way. It labels the result [`Kind::RpaStatic`] when the
/// polarisation names no target group and [`Kind::CrpaStatic`] otherwise, and
/// it does not judge the polarisation: one with every transition removed
/// returns the bare interaction under the constrained label.
///
/// # Errors
/// Refuses a polarisation of another mesh, malformed, not Hermitian, not
/// negative semidefinite, larger than
/// [`crate::polarisation::MAX_PLANE_WAVES`] at a mesh point or reaching
/// beyond the supercell grid, and everything [`interactions::run`] refuses;
/// propagates memory exhaustion and cancellation.
pub fn screen(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    polarisation: &Polarisation,
    controls: &interactions::Controls,
) -> Result<Screened> {
    screen_at(ctx, bloch, wannier, polarisation, Zero::Bare, controls)
}

/// As [`screen`], with the `Q = 0` term screened by the limit `q → 0` of the
/// same polarisation: `limit` is what [`head::run`] returns for the bands,
/// cutoff and target of `polarisation`.
///
/// # Errors
/// As [`screen`]; refuses a limit computed for other bands, cutoff, target,
/// mesh or basis, and one whose macroscopic tensor has a principal value
/// below one; propagates the refusals of the Madelung sum of the screened
/// kernel.
pub fn screen_with_limit(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    polarisation: &Polarisation,
    limit: &Limit,
    controls: &interactions::Controls,
) -> Result<Screened> {
    screen_at(
        ctx,
        bloch,
        wannier,
        polarisation,
        Zero::Limit(limit),
        controls,
    )
}

/// As [`screen`], for the polarisation of a metal at `ω = 0`, with the
/// `Q = 0` term and the `q = 0` body screened by the static (Thomas–Fermi)
/// limit of the same polarisation (see the module docs, *Metals*): `drude`
/// is what [`head::drude`] returns for the bands, cutoff and target of
/// `polarisation`, with any velocity — it is used to establish that the
/// metal conducts in three directions and for the record; the limit itself
/// is the `q = 0` point of `polarisation`. States without a Hamiltonian
/// are accepted with the local velocity.
///
/// # Errors
/// As [`screen`]; refuses, by a message beginning with [`METAL_LIMIT`], a
/// Drude limit with no Fermi surface or one whose plasma tensor has an
/// eigenvalue at or below [`CONDUCTING`] of its largest (fewer than three
/// directions of conduction); refuses a polarisation whose `−P₀₀(q = 0)`
/// differs from the Drude density of states by more than
/// [`SURFACE_AGREEMENT`], and one whose Fermi-surface wings leave no
/// positive density of states with local fields.
pub fn screen_metal(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    polarisation: &Polarisation,
    drude: &Drude,
    controls: &interactions::Controls,
) -> Result<Screened> {
    screen_at(
        ctx,
        bloch,
        wannier,
        polarisation,
        Zero::Metal(drude),
        controls,
    )
}

fn screen_at(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    polarisation: &Polarisation,
    zero: Zero<'_>,
    controls: &interactions::Controls,
) -> Result<Screened> {
    ctx.check_cancelled()?;
    check_gauge(bloch, wannier)?;
    let screen = Screen::new(ctx, bloch, polarisation, zero)?;
    let mut all =
        interactions::assemble(ctx, bloch, wannier, controls, &[&screen], Coulomb::Periodic)?;
    let (Some(mut screened), Some(bare)) = (all.pop(), all.pop()) else {
        return Err(numeric(
            "qemicore_wannier::crpa::screen",
            "the assembly returned no interaction",
        ));
    };
    let mut screening = record(polarisation, &screen, &bare, None);
    screening
        .warnings
        .push("no convergence sequence in bands or cutoff was run for this interaction".into());
    head_warning(&mut screening, &onsite(&screened));
    let named = Target::Group(polarisation.target.clone());
    if matches!(zero, Zero::Bare)
        && fermi_surface(bloch, polarisation.bands.min(bloch.bands()), Some(&named))
    {
        screening.warnings.push(METAL_WARNING.into());
    }
    screened.kind = label(polarisation);
    screened.screening = Some(screening);
    Ok(Screened {
        interactions: screened,
        bare,
    })
}

/// Compute the statically screened interactions between the Wannier functions
/// of `wannier`, built from `bloch`, with their two convergence sequences.
/// For [`Screening::Constrained`] an isolated band group removes its own
/// transitions and an entangled subspace weights every transition by its
/// share outside the subspace (see the module docs). For states that carry
/// their Hamiltonian the `Q = 0` term is screened by the k·p limit of an
/// insulating screen, or, when a partially filled band outside the target
/// screens, by the static (Thomas–Fermi) limit of the metal (module docs,
/// *Metals*).
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set; steps that are zero or
/// leave no band or no cutoff for the lowest setting; a band step that adds
/// no transition and a cutoff step that adds no plane wave; for
/// [`Screening::Constrained`], bands with weight in the subspace outside the
/// lowest band count, a band count whose every transition lies inside the
/// target, and, for states without an occupation function, a partially
/// filled state that does not lie wholly in an entangled subspace; for a
/// metal with a Hamiltonian, a screening Fermi surface at or above the
/// lowest band count and, by a message beginning with [`METAL_LIMIT`], one
/// that conducts in fewer than three directions; everything
/// [`polarisation::ladder`] refuses — metals without an occupation function,
/// occupations outside `[0, 1]`, too few empty bands, matrices over the
/// ceiling, cutoffs beyond the grid — and everything [`interactions::run`]
/// refuses; propagates memory exhaustion and cancellation.
pub fn run(ctx: &Ctx, bloch: &Bloch, wannier: &Wannier, controls: &Controls) -> Result<Screened> {
    run_with(ctx, bloch, wannier, controls, Coulomb::Periodic)
}

/// As [`run`], with the interaction `coulomb`: [`Coulomb::Periodic`] is
/// [`run`]; [`Coulomb::Slab`] screens the slab-truncated interaction of an
/// isolated sheet, bare and screened alike (module docs, *A sheet*).
///
/// # Errors
/// As [`run`]; for [`Coulomb::Slab`] also what [`interactions::run_with`]
/// refuses for it, and, by a message beginning with [`METAL_LIMIT`], a
/// screening Fermi surface of states that carry their Hamiltonian.
#[allow(clippy::too_many_lines)] // Refusals, five settings from one pass, then the record of how converged they are.
pub fn run_with(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    controls: &Controls,
    coulomb: Coulomb,
) -> Result<Screened> {
    ctx.check_cancelled()?;
    if coulomb == Coulomb::Slab {
        supercell_sheet(bloch)?;
    }
    check_gauge(bloch, wannier)?;
    let (bands, cutoff) = (controls.bands, controls.cutoff);
    let lowest = controls
        .band_step
        .checked_mul(2)
        .and_then(|span| bands.checked_sub(span))
        .filter(|&lowest| lowest >= 1 && controls.band_step >= 1);
    let Some(lowest) = lowest else {
        return Err(invalid(
            "wannier.crpa.band_step",
            format!(
                "a band step of {} leaves no band for the lowest of three settings ending at {bands}",
                controls.band_step
            ),
        ));
    };
    let lowest_cutoff = cutoff - 2.0 * controls.cutoff_step;
    if !(controls.cutoff_step > 0.0 && lowest_cutoff > 0.0 && cutoff.is_finite()) {
        return Err(invalid(
            "wannier.crpa.cutoff_step",
            format!(
                "a cutoff step of {} Ha must be positive and leave a positive cutoff for the lowest of three settings ending at {cutoff} Ha",
                controls.cutoff_step
            ),
        ));
    }
    // An isolated group removes its own transitions; an entangled subspace
    // weights every transition by 1 − p p' (Şaşıoğlu, Friedrich and Blügel).
    let subspace = target_of(bloch, wannier);
    let (target, weights) = match controls.screening {
        Screening::Constrained => {
            let (named, target, weights) = match &subspace {
                Target::Group(group) => (group.clone(), group.clone(), None),
                Target::Entangled { bands, weights } => {
                    (bands.clone(), Vec::new(), Some(weights.clone()))
                }
            };
            if named.last().is_some_and(|&last| last >= lowest) {
                return Err(invalid(
                    "wannier.crpa.bands",
                    format!(
                        "the target bands {named:?} must lie inside the lowest band count {lowest} of the sequence"
                    ),
                ));
            }
            (target, weights)
        }
        Screening::Full => (Vec::new(), None),
    };
    let band_counts = [lowest, bands - controls.band_step, bands];
    let sum = polarisation::Controls {
        bands,
        cutoff,
        target,
        elements: controls.elements,
    };
    let screening_target = match controls.screening {
        Screening::Full => None,
        Screening::Constrained => Some(&subspace),
    };
    let metallic = fermi_surface(bloch, bands, screening_target);
    // The limit q → 0 for the states of a pseudopotential Hamiltonian, first,
    // so that what is refused is refused before the polarisation is summed:
    // the k·p limit of an insulating screen, or, for a metal, its Drude
    // limit, which must conduct in three directions (the static limit itself
    // is the q = 0 point of the polarisation). States that carry no
    // Hamiltonian keep the bare Q = 0 term.
    let stages = match (bloch.atoms(), metallic) {
        (None, _) => Stages::Bare,
        (Some(_), true) => {
            if coulomb == Coulomb::Slab {
                return Err(unsupported(
                    format!("{METAL_LIMIT} at ω = 0 with the slab-truncated Coulomb interaction"),
                    "the static limit of a two-dimensional metal is not derived; put the partially filled bands in the target",
                ));
            }
            if screening_surface(bloch, lowest..bands, screening_target) {
                return Err(invalid(
                    "wannier.crpa.bands",
                    format!(
                        "a partially filled band that screens lies at or above the lowest band count {lowest} of the sequence: every setting must hold the whole Fermi surface"
                    ),
                ));
            }
            let drudes = head::drude_ladder(
                ctx,
                bloch,
                &sum,
                &band_counts,
                Velocities::Pseudopotential,
                weights.as_deref(),
            )?;
            for drude in &drudes {
                check_conducting(drude)?;
            }
            Stages::Metal(drudes)
        }
        (Some(_), false) => Stages::Limit(match &weights {
            Some(weights) => head::ladder_projected(
                ctx,
                bloch,
                &sum,
                &band_counts,
                Velocities::Pseudopotential,
                weights,
            )?,
            None => head::ladder(ctx, bloch, &sum, &band_counts, Velocities::Pseudopotential)?,
        }),
    };
    let (ladder, reduced) = match &weights {
        Some(weights) => polarisation::ladder_projected(ctx, bloch, &sum, &band_counts, weights)?,
        None => (
            polarisation::ladder(ctx, bloch, &sum, &band_counts)?,
            Vec::new(),
        ),
    };
    let [first, second, last] = ladder.as_slice() else {
        return Err(numeric(
            "qemicore_wannier::crpa::run",
            "the polarisation did not return three band counts",
        ));
    };
    if first.kept == 0 {
        return Err(invalid(
            "wannier.crpa.bands",
            format!(
                "every transition among the first {lowest} bands lies inside the target group: nothing would screen; compute bands outside the target (too few empty bands)"
            ),
        ));
    }
    if first.kept == second.kept || second.kept == last.kept {
        return Err(invalid(
            "wannier.crpa.band_step",
            format!(
                "a band step of {} adds no transition between two settings of the sequence",
                controls.band_step
            ),
        ));
    }
    let lower = [
        last.truncated(lowest_cutoff)?,
        last.truncated(cutoff - controls.cutoff_step)?,
    ];
    let waves = |polarisation: &Polarisation| -> usize {
        polarisation
            .points
            .iter()
            .map(|point| point.vectors.len())
            .sum()
    };
    if waves(&lower[0]) == waves(&lower[1]) || waves(&lower[1]) == waves(last) {
        return Err(invalid(
            "wannier.crpa.cutoff_step",
            format!(
                "a cutoff step of {} Ha adds no plane wave between two settings of the sequence",
                controls.cutoff_step
            ),
        ));
    }
    let settings = [first, second, &lower[0], &lower[1], last];
    let stages = match stages {
        Stages::Limit(mut stages) => {
            let full = stages.pop().ok_or_else(|| {
                numeric(
                    "qemicore_wannier::crpa::run",
                    "the limit q → 0 did not return three band counts",
                )
            })?;
            stages.push(full.truncated(lowest_cutoff)?);
            stages.push(full.truncated(cutoff - controls.cutoff_step)?);
            stages.push(full);
            Stages::Limit(stages)
        }
        other => other,
    };
    let screens: Vec<Screen> = settings
        .iter()
        .enumerate()
        .map(|(index, polarisation)| {
            // The Drude limit depends on the band count only: the two lower
            // cutoffs share the last one's.
            let zero = match &stages {
                Stages::Bare => Zero::Bare,
                Stages::Limit(limits) => Zero::Limit(&limits[index]),
                Stages::Metal(drudes) => Zero::Metal(&drudes[index.min(2)]),
            };
            Screen::with_coulomb(ctx, bloch, polarisation, zero, coulomb)
        })
        .collect::<Result<_>>()?;
    let corrections: Vec<&dyn Correction> = screens
        .iter()
        .map(|screen| screen as &dyn Correction)
        .collect();
    let mut all = interactions::assemble(
        ctx,
        bloch,
        wannier,
        &controls.interactions,
        &corrections,
        coulomb,
    )?;
    if all.len() != settings.len() + 1 {
        return Err(numeric(
            "qemicore_wannier::crpa::run",
            "the assembly did not return one interaction per setting",
        ));
    }
    let rung = |index: usize| -> Rung {
        Rung {
            bands: settings[index].bands,
            cutoff: settings[index].cutoff,
            onsite: onsite(&all[index + 1]),
            largest_matrix: screens[index].largest(),
        }
    };
    let band_sequence = vec![rung(0), rung(1), rung(4)];
    let cutoff_sequence = vec![rung(2), rung(3), rung(4)];
    let mut screened = all.swap_remove(settings.len());
    let bare = all.swap_remove(0);
    let projected = weights.as_ref().map(|weights| interactions::Projected {
        bands: last.target.clone(),
        mixed_states: weights
            .iter()
            .flat_map(|row| row[..bands].iter())
            .filter(|&&p| {
                p > polarisation::SUBSPACE_TOLERANCE && p < 1.0 - polarisation::SUBSPACE_TOLERANCE
            })
            .count(),
        reduced_transitions: reduced.last().copied().unwrap_or(0),
    });
    let mut screening = record(last, &screens[4], &bare, projected);
    assess(
        "band",
        &band_sequence,
        &screening.bare_onsite,
        &mut screening.warnings,
    );
    assess(
        "cutoff",
        &cutoff_sequence,
        &screening.bare_onsite,
        &mut screening.warnings,
    );
    head_warning(&mut screening, &onsite(&screened));
    if metallic && matches!(stages, Stages::Bare) {
        screening.warnings.push(METAL_WARNING.into());
    }
    screening.band_sequence = band_sequence;
    screening.cutoff_sequence = cutoff_sequence;
    screened.kind = label(last);
    screened.screening = Some(screening);
    Ok(Screened {
        interactions: screened,
        bare,
    })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "the factor of the identity and the untouched Q = 0 row are exact"
    )]
    use super::*;
    use qemicore_tensor::quadrature::gauss_legendre;

    fn rungs(values: [f64; 3]) -> Vec<Rung> {
        values
            .iter()
            .enumerate()
            .map(|(index, &value)| Rung {
                bands: 4 + index,
                cutoff: 1.0,
                onsite: vec![value],
                largest_matrix: 10,
            })
            .collect()
    }

    fn warnings(values: [f64; 3], bare: f64) -> Vec<String> {
        let mut out = Vec::new();
        assess("band", &rungs(values), &[bare], &mut out);
        out
    }

    /// `ξ` of the kernel `4π/(q·ε·q)` by an Ewald sum written here directly
    /// in the original lattice, with the metric `ε` in both sums.
    fn ewald(rows: [[f64; 3]; 3], tensor: [[f64; 3]; 3]) -> f64 {
        use qemicore_tensor::special::erfc;
        let pi = std::f64::consts::PI;
        let det = |m: [[f64; 3]; 3]| {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        };
        let volume = det(rows).abs();
        let d = det(tensor);
        // Inverse of the tensor by cofactors.
        let inverse: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let (a, b) = ((j + 1) % 3, (j + 2) % 3);
                let (c, e) = ((i + 1) % 3, (i + 2) % 3);
                (tensor[a][c] * tensor[b][e] - tensor[a][e] * tensor[b][c]) / d
            })
        });
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ]
        };
        let reciprocal: [[f64; 3]; 3] = std::array::from_fn(|i| {
            cross(rows[(i + 1) % 3], rows[(i + 2) % 3]).map(|x| std::f64::consts::TAU * x / volume)
        });
        let form = |m: &[[f64; 3]; 3], v: [f64; 3]| {
            let mut total = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    total += v[a] * m[a][b] * v[b];
                }
            }
            total
        };
        let eta = 0.3;
        let (mut real, mut recip) = (0.0, 0.0);
        let reach = 14_i32;
        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in -reach..=reach {
                    if (i, j, k) == (0, 0, 0) {
                        continue;
                    }
                    let n = [f64::from(i), f64::from(j), f64::from(k)];
                    let r: [f64; 3] = std::array::from_fn(|a| {
                        n[0] * rows[0][a] + n[1] * rows[1][a] + n[2] * rows[2][a]
                    });
                    let distance = form(&inverse, r).sqrt();
                    real += erfc(eta * distance) / distance;
                    let g: [f64; 3] = std::array::from_fn(|a| {
                        n[0] * reciprocal[0][a] + n[1] * reciprocal[1][a] + n[2] * reciprocal[2][a]
                    });
                    let quadratic = form(&tensor, g);
                    recip += (-quadratic / (4.0 * eta * eta)).exp() / quadratic;
                }
            }
        }
        let potential = real / d.sqrt() + 4.0 * pi / volume * recip
            - 2.0 * eta / (pi.sqrt() * d.sqrt())
            - pi / (volume * eta * eta);
        -potential
    }

    #[test]
    fn the_screened_madelung_constant_equals_a_direct_ewald_sum_of_the_screened_kernel() {
        let ctx = Ctx::new();
        // Simple cubic: ξ L = 2.837297479 (the Madelung constant of a unit
        // charge in a neutralising background), and ξ/ε for an isotropic ε.
        let side = 9.0;
        let cubic = [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]];
        let isotropic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        let (bare, screened) = madelung_pair(&ctx, cubic, &isotropic).unwrap();
        assert!(
            (bare * side - 2.837_297_479).abs() < 1e-8,
            "{}",
            bare * side
        );
        assert!((screened - bare / 4.0).abs() < 1e-12);
        // A triclinic lattice and an anisotropic tensor.
        let rows = [[7.0, 0.0, 0.0], [1.0, 8.0, 0.0], [0.5, 1.0, 9.0]];
        let tensor = [[3.0, 0.4, 0.0], [0.4, 2.0, 0.3], [0.0, 0.3, 5.0]];
        let (bare, screened) = madelung_pair(&ctx, rows, &tensor).unwrap();
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(
            (ewald(rows, unit) - bare).abs() < 1e-10,
            "{} {bare}",
            ewald(rows, unit)
        );
        assert!(
            (ewald(rows, tensor) - screened).abs() < 1e-10,
            "{} {screened}",
            ewald(rows, tensor)
        );
    }

    #[test]
    fn direction_averages_are_exact_for_an_axial_tensor() {
        // ⟨1/(q̂·ε·q̂)⟩ = arctan(√(e − 1))/√(e − 1) for diag(1, 1, e), and the
        // moments sum to it.
        let ctx = Ctx::new();
        for e in [1.0, 2.5, 12.0, 40.0, 0.05, 1e5] {
            let tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, e]];
            let (average, moments) = sphere_average(&ctx, &tensor).unwrap();
            let exact: f64 = if e == 1.0 {
                1.0
            } else if e > 1.0 {
                (e - 1.0).sqrt().atan() / (e - 1.0).sqrt()
            } else {
                (1.0 - e).sqrt().atanh() / (1.0 - e).sqrt()
            };
            assert!(
                (average - exact).abs() < 1e-13 * exact,
                "{e}: {average} {exact}"
            );
            let trace = moments[0][0] + moments[1][1] + moments[2][2];
            assert!((trace - average).abs() < 1e-13 * average);
            assert!(moments[0][1].abs() < 1e-14 && moments[0][2].abs() < 1e-14);
        }
        // A rotated triaxial tensor against a product Gauss–Legendre rule in
        // cos θ and the trapezoid in φ, which converges for mild anisotropy.
        let tensor = [[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 3.0]];
        let (average, moments) = sphere_average(&ctx, &tensor).unwrap();
        let (nodes, weights) = gauss_legendre(64);
        let (mut reference, mut second) = (0.0, [[0.0; 3]; 3]);
        for (&z, &w) in nodes.iter().zip(&weights) {
            let s = (1.0 - z * z).sqrt();
            for j in 0..128 {
                let phi = std::f64::consts::TAU * f64::from(j) / 128.0;
                let n = [s * phi.cos(), s * phi.sin(), z];
                let mut form = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        form += n[a] * tensor[a][b] * n[b];
                    }
                }
                let value = w / 256.0 / form;
                reference += value;
                for a in 0..3 {
                    for b in 0..3 {
                        second[a][b] += value * n[a] * n[b];
                    }
                }
            }
        }
        assert!((average - reference).abs() < 1e-13);
        for a in 0..3 {
            for b in 0..3 {
                assert!((moments[a][b] - second[a][b]).abs() < 1e-13);
            }
        }
    }

    /// `∫∫ g_a(z) g_b(z') exp(−q|z − z'|)` for unit Gaussians of variances
    /// `va`, `vb` centred `d` apart.
    fn overlap(q: f64, va: f64, vb: f64, d: f64) -> f64 {
        use qemicore_tensor::special::erfc;
        let s = (va + vb).sqrt();
        let root = std::f64::consts::SQRT_2 * s;
        0.5 * (0.5 * q * q * s * s).exp()
            * ((-q * d).exp() * erfc((q * s * s - d) / root)
                + (q * d).exp() * erfc((q * s * s + d) / root))
    }

    #[test]
    fn the_truncated_dyson_equation_screens_two_sheets_as_isolated_ones() {
        // A sheet in a square cell of side 8 and height 24 Bohr on a 4 × 4 × 1
        // mesh, at the mesh point q = b₁/4, with the plane waves G = (0, 0, m)
        // (|m| ≤ 40). A polarisable sheet with a Gaussian profile F answers
        // with P_{mm'} = −c f_m f_m'* (f the transform of F): the screened
        // interaction of two modulated Gaussian sheets a, b is then, per
        // cell height, v_ab − c v_aF v_Fb/(1 + c v_FF) with
        // v_xy = (2π/q) ∫∫ x y exp(−q|z − z'|) of the isolated sheets.
        use qemicore_pbc::Lattice;
        use qemicore_pw::basis::Cell;
        let (side, height) = (8.0, 24.0);
        let lattice = Lattice::new(
            [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, height]].map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        let cell = Cell::new(lattice);
        let mesh = [4, 4, 1];
        let sheet = Sheet::new([
            [4.0 * side, 0.0, 0.0],
            [0.0, 4.0 * side, 0.0],
            [0.0, 0.0, height],
        ])
        .unwrap();
        let q = std::f64::consts::TAU / side / 4.0;
        let vectors: Vec<[i32; 3]> = (-40..=40).map(|m| [0, 0, m]).collect();
        let qz = |g: &[i32; 3]| std::f64::consts::TAU * f64::from(g[2]) / height;
        let squares: Vec<f64> = vectors.iter().map(|g| q * q + qz(g) * qz(g)).collect();
        // Gaussian profiles (variance, centre): F, a, b.
        let profile = |variance: f64, centre: f64| -> Vec<Complex> {
            vectors
                .iter()
                .map(|g| {
                    let k = qz(g);
                    let angle = -k * centre;
                    Complex::new(angle.cos(), angle.sin()).scale((-0.5 * variance * k * k).exp())
                })
                .collect()
        };
        let (f, a, b) = (profile(0.8, 0.0), profile(1.0, 0.7), profile(0.6, -1.1));
        let c = 0.05;
        let size = vectors.len();
        let mut matrix = CMatrix::zeros(size, size);
        for row in 0..size {
            for column in 0..size {
                matrix.set(row, column, (f[row] * f[column].conj()).scale(-c / height));
            }
        }
        let point = QPoint {
            vectors,
            squares,
            matrix,
        };
        let index = 4; // mesh coordinates (1, 0, 0)
        let roots = slab_roots(&cell, mesh, &sheet, &point, index);
        let (lower, pivot) = factorise(&Ctx::new(), &point, &roots).unwrap();
        assert!(pivot >= 1.0 - PIVOT_TOLERANCE);
        let gather = |density: &[Complex]| -> Vec<Complex> {
            density
                .iter()
                .zip(&roots)
                .map(|(z, r)| z.scale(*r))
                .collect()
        };
        let (mut left, mut right) = (gather(&a), gather(&b));
        let bare = inner(&left, &right);
        forward_solve(&lower, size, &mut left);
        forward_solve(&lower, size, &mut right);
        let correction = (inner(&left, &right) - bare).scale(1.0 / height);
        let v = |x: (f64, f64), y: (f64, f64)| {
            std::f64::consts::TAU / q * overlap(q, x.0, y.0, x.1 - y.1)
        };
        let (pf, pa, pb) = ((0.8, 0.0), (1.0, 0.7), (0.6, -1.1));
        // The bare element is that of the isolated sheets, without images.
        assert!(
            (bare.re / height - v(pa, pb)).abs() < 1e-10 * v(pa, pb),
            "{bare:?}"
        );
        let expected = -c * v(pa, pf) * v(pf, pb) / (1.0 + c * v(pf, pf));
        assert!(
            (correction.re - expected).abs() < 1e-10 * expected.abs()
                && correction.im.abs() < 1e-12,
            "{correction:?} {expected}"
        );
    }

    #[test]
    fn a_sequence_earns_a_warning_exactly_when_it_misbehaves() {
        // Falling by less at each step, the last step a hundredth of the
        // effect: nothing to say.
        assert!(warnings([0.60, 0.52, 0.519], 1.0).is_empty());
        // Up then down.
        let turned = warnings([0.50, 0.52, 0.519], 1.0);
        assert!(turned.len() == 1 && turned[0].contains("not monotone"));
        // Steps that grow.
        let growing = warnings([0.60, 0.599, 0.59], 1.0);
        assert!(growing.len() == 1 && growing[0].contains("grow"));
        // A last step above a tenth of the effect.
        let large = warnings([0.80, 0.60, 0.50], 1.0);
        assert!(large.len() == 1 && large[0].contains("exceeds 0.1 of the screening effect"));
        // Fewer than three settings: no judgement.
        let mut out = Vec::new();
        assess("band", &rungs([0.5, 0.4, 0.3])[..2], &[1.0], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn the_factor_of_the_identity_is_the_identity_and_a_positive_polarisation_is_refused() {
        let ctx = Ctx::new();
        let mut point = QPoint {
            vectors: vec![[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            squares: vec![0.0, 1.0, 2.0],
            matrix: CMatrix::zeros(3, 3),
        };
        let roots = roots(&point);
        assert_eq!(roots[0], 0.0);
        let (lower, pivot) = factorise(&ctx, &point, &roots).unwrap();
        assert_eq!(pivot, 1.0);
        for column in 0..3 {
            for row in column..3 {
                let expected = if row == column {
                    Complex::ONE
                } else {
                    Complex::ZERO
                };
                assert_eq!(lower[column * 3 + row], expected);
            }
        }
        // 1 − v P with P = −1/(4π) on a diagonal entry of |q+G|² = 1 is 2:
        // the inverse head there is one half.
        point
            .matrix
            .set(1, 1, Complex::real(-0.25 / std::f64::consts::PI));
        let inverse = inverse_dielectric(&ctx, &point).unwrap();
        assert!((inverse.get(1, 1).re - 0.5).abs() < 1e-15);
        assert_eq!(inverse.get(0, 0), Complex::ONE);
        // A positive polarisation makes ε̃ < 1 and is refused.
        point.matrix.set(1, 1, Complex::real(0.01));
        assert!(matches!(
            inverse_dielectric(&ctx, &point).unwrap_err(),
            qemicore_common::QError::Numeric { .. }
        ));
        // The Q = 0 row is untouched by any polarisation: v^{1/2} is zero there.
        point.matrix.set(1, 1, Complex::ZERO);
        point.matrix.set(0, 0, Complex::real(-5.0));
        assert_eq!(
            inverse_dielectric(&ctx, &point).unwrap().get(0, 0),
            Complex::ONE
        );
    }
}
