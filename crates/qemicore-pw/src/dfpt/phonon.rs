//! Density-functional perturbation theory at a finite phonon wave vector:
//! the dynamical matrix `C(q)` of an insulator, column by column, from the
//! linear response to atomic displacements modulated by `e^{iq·R}`.
//!
//! # The perturbation
//!
//! Atom `κ′` of every cell `l` moves along `β` by `e^{iq·R_l}`; the phase
//! carries the lattice translation only. The force constants it yields are
//!
//! `C_κα,κ′β(q) = Σ_l Φ_αβ(0κ; lκ′) e^{iq·R_l}`,
//!
//! the convention of `qemicore_opt::phonons::dynamical`, so that
//! `C(q + G) = C(q)`, `C(q)` is Hermitian and `C(−q) = C(q)*`. The bare
//! potential is `e^{iq·r}` times a lattice-periodic factor whose Fourier
//! coefficients are those of the zone centre (`dfpt::perturbation`) taken
//! at `q + G` instead of `G`, as in the finite-`q` formulation of Baroni et
//! al. (2001):
//! `(1/Ω) ṽ(|q+G|) e^{−i(q+G)·τ} (−i(q+G)_β)` for the local potential and the
//! model core density, and the projector derivatives of the nonlocal
//! operator with `|∂p⟩ = −i (k+q+G) |p⟩` on the plane waves of `k+q`. The
//! form factors are integrated afresh at every `|q+G|`, which at `q ≠ Γ`
//! includes the long-ranged `−4πZ e^{−K²/4}/K²` part at `K = q`: the
//! macroscopic field of the displaced ions, which the response then screens.
//! Which `q + G` enter is decided as the ground state decides for `G`: inside
//! the density sphere in the reference metric, Nyquist planes excluded.
//!
//! # The response at `k+q`
//!
//! The first-order change of `ψ_kv` lives at `k+q` and solves the Sternheimer
//! equation there: `(H_{k+q} − ε_kv + α P_v^{k+q}) |Δψ⟩ =
//! −P_c^{k+q} ΔV_SCF |ψ_kv⟩`, with `α` twice the occupied width of `k` and
//! `k+q` together plus 0.05 Ha, so that the operator is positive definite
//! whenever every empty state at `k+q` lies above every occupied one at `k`.
//! The occupied states at both points are **recomputed** here, by Davidson
//! diagonalisation of the ground state's output potential to
//! [`STATE_TOLERANCE`], not read from the ground state: `k+q` is in general
//! not on its mesh, and recomputing `k` as well makes both sets
//! eigenstates of the one operator the equations are written with. A
//! point that the shifted mesh shares with the original is diagonalised
//! once. The largest residual is reported ([`Dynamical::state_residual`]).
//!
//! When every `k+q` is a point of the mesh ([`Dynamical::commensurate`]) the
//! result is the exact second derivative of the sampled energy: that of the
//! supercell commensurate with `q` on the folded mesh, whose plane waves are
//! exactly the spheres of `k` and `k+q` and whose grid, when its dimensions
//! are multiples of this one's, holds the same points. Otherwise `k+q` is
//! sampled for this calculation alone, and its states are expanded in their
//! own cutoff sphere `|k+q+G|² ≤ 2E_cut`: as `q` changes a plane wave crosses
//! that sphere and the response jumps, by an amount that vanishes with the
//! cutoff. At the low cutoffs of the tests that jump exceeds the `O(q²)`
//! approach to the non-analytic limit unless `q` is small enough that no
//! plane wave crosses.
//!
//! The density response to the `e^{iq·r}` component is
//! `Δn_q = 2 f Σ_k w_k Σ_v ψ_kv* Δψ_{k+q,v}` (time reversal
//! turning the response of `−q` into the conjugate of this one), where the
//! sum runs over the whole mesh, not half of it. The ground state's points
//! carry the weight of `±k` together, so each point `k` with `2k` not a
//! reciprocal lattice vector is split into `k` and `−k` at half the weight;
//! a mesh that already holds both is split twice, which changes nothing.
//! `Δn_q` is complex, and so are the potentials it feeds back: the Hartree
//! response is `4π Δn(q+G)/|q+G|²` with `G = 0` kept unless `q + G` vanishes,
//! and the exchange–correlation kernel acts on `e^{iq·r} Δn_q` with the
//! gradients `(∇ + iq)` of the whole modulated field
//! (`dfpt::kernel`). The complex density change is mixed by the
//! Pulay step of [`crate::mixing`] as two real components.
//!
//! # The dynamical matrix
//!
//! With `W_κα` the bare operator of the row's displacement,
//!
//! `C_κα,κ′β(q) = 2 f Σ_k w_k Σ_v ⟨W_κα ψ_kv|Δψ^κ′β_{k+q,v}⟩ + ∫ (∂_κα ρ_core)* ΔV_xc^κ′β`
//! `            + δ_κκ′ [∫ n ∂²V_loc + Σ w f ⟨ψ|∂²V_NL|ψ⟩ + ∫ v_xc ∂²ρ_core] + C^ion(q)`,
//!
//! the local part of the first term taken as `∫ w_κα* Δn_q`. The terms
//! diagonal in the atom do not depend on `q` (both derivatives move one atom
//! of one cell) and are those of the zone centre; `C^ion` is the Ewald sum at
//! `q` ([`ewald::force_constants_at`]). At `q = Γ` the whole construction is
//! [`super::run`]'s force constants with the occupied states recomputed, and
//! it agrees with them to the convergence of the responses.
//!
//! # The long-wavelength variant
//!
//! `dfpt::quadrupole` differentiates the charge response in `q` and needs
//! two changes, both off for [`run`]: the states at `k+q` expanded on the
//! plane waves of `k` (the same integer vectors at the unfolded `k+q`), so
//! that the response is a smooth function of `q`, and short-circuit
//! electrical boundary conditions, the `G = 0` Hartree response and the
//! Coulomb tail `−4πZ/q²` of the bare local potential at `K = q` dropped.
//! The cell-integrated charge it reads is the ionic point charge minus the
//! integral of the valence response, in the atom-centred phase. The states
//! at `k` and the exchange-correlation kernel do not depend on `q`; they are
//! built once (`long_wave`) and shared by every wave vector, and only the
//! states at `k+q` are diagonalised per wave vector (`charges`).
//!
//! # Error terms
//!
//! As at the zone centre: converged in the k mesh and cutoff of the ground
//! state and nothing else, the responses to [`Settings::density_tolerance`]
//! and [`Settings::solver_tolerance`] (reported per perturbation), the
//! states to [`STATE_TOLERANCE`] (reported), and the Hermiticity of the
//! columns measured before the two triangles are averaged. At `q = Γ` the
//! acoustic sum rule is measured as there. [`OMITTED`] lists all of this on
//! every [`Dynamical`].
//!
//! # What is not here
//!
//! - **The electric field at `q ≠ Γ`** and the long-wavelength limit along a
//!   direction: refused by name; `ε∞` and the Born charges come from
//!   [`super::run`] at Γ, and the non-analytic term from them
//!   (`qemicore_opt::phonons::reciprocal`).
//! - **Metals**, spin, DFT+U, slabs, space-group reduced meshes and
//!   functionals beyond GGA: refused by name exactly as at the zone centre.
//! - **Symmetry.** Nothing reduces the k sum to the little group of `q` or
//!   the q grid to its irreducible star; [`on_grid`] uses time reversal only,
//!   `C(−q) = C(q)*`.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_dft::functional::Functional;
use qemicore_tensor::{complex::Complex, fft::Direction};
use rayon::prelude::*;

use super::{
    AXES, Convergence, GAP_FLOOR, Kernel, Occupation, Request, Settings, check, diagonal, ewald,
    kernel::{self, inverse},
    perturbation, refuse, sternheimer,
};
use crate::{
    basis::{DenseGrid, invalid},
    davidson,
    hamiltonian::{self, KBlock, inner},
    mixing::Mixer,
    scf::Ground,
    species::Species,
};

/// Residual norm `‖Hψ − εψ‖` in Hartree to which the occupied states at `k`
/// and `k+q` are diagonalised.
pub const STATE_TOLERANCE: f64 = 1e-10;

/// Largest number of Davidson cycles per k point.
pub const STATE_ITERATIONS: u32 = 300;

/// Empty bands diagonalised above the occupied ones: the lowest gives the
/// gap the solves see, the second keeps the first converging.
const EXTRA_BANDS: usize = 2;

/// Two reduced wave vectors closer than this modulo a reciprocal lattice
/// vector are the same point.
const SAME_POINT: f64 = 1e-9;

/// How a response differs from the dynamical matrix's own. The default is
/// [`run`]'s: the macroscopic field included. (Where the states at `k+q`
/// live is decided by who built them: [`prepare`] in their own cutoff
/// sphere, [`charges`] on the plane waves of `k`.)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Variant {
    /// Short-circuit electrical boundary conditions: the `G = 0` (`K = q`)
    /// Hartree response and the Coulomb tail `−4πZ/q²` of the bare local
    /// potential at `K = q` are dropped, so that no macroscopic field acts.
    short_circuit: bool,
}

/// What every [`Dynamical`] does not contain or estimate.
pub const OMITTED: [&str; 5] = [
    "k-mesh incompleteness: every response sum runs over the ground state's k mesh completed by time reversal; not estimated",
    "plane-wave cutoff incompleteness of the ground state and of the first-order wavefunctions, which share its basis; not estimated",
    "incomplete self-consistency of the responses, bounded by the density tolerance and the conjugate-gradient residual reported per perturbation, and of the occupied states at k and k+q, bounded by the Davidson residual reported; not propagated into the results",
    "the grid's breaking of translation invariance: at the zone centre the acoustic sum rule holds only to the exchange-correlation grid's resolution; its violation is reported and nothing is imposed",
    "the electric field at q other than zone centre and the non-analytic limit q -> 0: the dynamical matrix at a small q contains the macroscopic field of that q, and the direction-dependent limit is built from the zone-centre Born charges and dielectric tensor, not here",
];

/// One column of the dynamical matrix: the response to moving one atom
/// along one axis with the phase `e^{iq·R_l}` in every cell.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// The moved atom.
    pub atom: usize,
    /// The Cartesian axis it moves along.
    pub axis: usize,
    /// `C_κα,(atom,axis)(q)` in Hartree/Bohr², indexed `3κ + α`.
    pub values: Vec<Complex>,
    /// The ion–ion (Ewald) part of `values`.
    pub ionic: Vec<Complex>,
}

/// The dynamical matrix at one wave vector, before division by the masses.
#[derive(Debug, Clone, PartialEq)]
pub struct Dynamical {
    /// The wave vector in reduced coordinates of the reciprocal lattice, as
    /// requested.
    pub q: [f64; 3],
    /// The computed columns, in request order.
    pub columns: Vec<Column>,
    /// When every column was requested: the `3N × 3N` matrix, row-major,
    /// made exactly Hermitian by averaging `C` and `C†`.
    pub matrix: Option<Vec<Complex>>,
    /// Largest `|C_ij − C_ji*|` before the averaging; zero without the
    /// matrix.
    pub hermitian_defect: f64,
    /// At `q = Γ` only: largest `|Σ_κ C_κα,(atom,axis)|` over the computed
    /// columns, the acoustic sum rule's violation, in Hartree/Bohr².
    pub acoustic_defect: Option<f64>,
    /// Whether this matrix was not computed but taken as the conjugate of
    /// the one at `−q` ([`on_grid`]).
    pub time_reversed: bool,
    /// Every perturbation, in the order solved.
    pub convergence: Vec<Convergence>,
    /// Smallest `ε_c(k+q) − ε_v(k)`, lowest empty state at `k+q` above the
    /// highest occupied one at `k`, over the mesh, in Hartree.
    pub gap: f64,
    /// Largest Davidson residual of the states at `k` and `k+q`, Hartree.
    pub state_residual: f64,
    /// Points of the mesh completed by time reversal that the sums ran over.
    pub kpoints: usize,
    /// Whether every `k+q` is itself a point of that mesh. Then the matrix
    /// is the exact second derivative of the ground state's sampled energy
    /// — that of the supercell whose folded mesh is this one. Otherwise it is
    /// the standard estimate whose sampling error vanishes with the mesh,
    /// and the states at `k+q` live in their own cutoff sphere (see the
    /// module documentation).
    pub commensurate: bool,
    /// What the results neither contain nor estimate ([`OMITTED`]).
    pub omitted: Vec<String>,
}

/// The occupied states of one point, diagonalised afresh.
struct State {
    block: KBlock,
    bands: Vec<Vec<Complex>>,
    energies: Vec<f64>,
    /// The lowest empty eigenvalue.
    empty: f64,
    residual: f64,
}

/// One point `k` of the completed mesh and its partner `k+q`.
struct Pair {
    source: usize,
    target: usize,
    /// `w_k f`.
    weight: f64,
    /// Grid index of each plane wave of the target block, measured from
    /// `e^{i(k+q)·r}` rather than from the target's folded `k′`.
    shifted: Vec<usize>,
    shift: f64,
    /// The occupied periodic parts `u_kv` on the grid.
    real: Vec<Vec<[f64; 2]>>,
    precondition: Vec<Vec<f64>>,
}

struct Prepared<'a> {
    grid: &'a DenseGrid,
    potential: &'a [f64],
    element: f64,
    q: [f64; 3],
    /// The states the pairs index, borrowed so that the long-wavelength
    /// responses can share those at `k` across wave vectors.
    states: &'a [State],
    pairs: Vec<Pair>,
    response: &'a kernel::Response<'a>,
    variant: Variant,
}

/// The bare operators of one modulated displacement.
struct Operator {
    local: Vec<[f64; 2]>,
    core: Option<Vec<[f64; 2]>>,
    /// `[pair][v]` on the target plane waves.
    nonlocal: Vec<Vec<Vec<Complex>>>,
}

struct Solution {
    psi: Vec<Vec<Vec<Complex>>>,
    density: Vec<[f64; 2]>,
    xc: Vec<[f64; 2]>,
    convergence: Convergence,
}

/// `x` folded into `[−½, ½)` as [`crate::basis::Sphere`] folds a k point.
fn fold(x: [f64; 3]) -> [f64; 3] {
    x.map(|v| {
        let folded = v - v.round();
        if folded >= 0.5 { folded - 1.0 } else { folded }
    })
}

fn same(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| {
        let d = a[i] - b[i];
        (d - d.round()).abs() < SAME_POINT
    })
}

/// The ground state's points completed by time reversal, with the weights
/// `w_k` of the completed mesh.
fn completed(ground: &Ground) -> Vec<([f64; 3], f64)> {
    let mut out = Vec::with_capacity(2 * ground.kpoints.len());
    for point in &ground.kpoints {
        let k = fold(point.fractional);
        let minus = k.map(|x| -x);
        if same(k, minus) {
            out.push((k, point.weight));
        } else {
            out.push((k, 0.5 * point.weight));
            out.push((fold(minus), 0.5 * point.weight));
        }
    }
    out
}

/// The number of doubly occupied bands, the same at every point.
fn occupied_count(ground: &Ground) -> Result<usize> {
    let mut count = None;
    for (k, weights) in ground.weights.iter().enumerate() {
        let weights = &weights[0];
        let occupied = weights.iter().take_while(|&&w| w > 0.0).count();
        let full = 2.0 * ground.kpoints[k].weight;
        if occupied == 0
            || weights[occupied..].iter().any(|&w| w != 0.0)
            || weights[..occupied]
                .iter()
                .any(|&w| (w - full).abs() > 1e-12 * full)
            || count.is_some_and(|c| c != occupied)
        {
            return Err(refuse(
                "density-functional perturbation theory with partially occupied bands",
                "only insulators with every band either full or empty, the same number at every k point, are treated",
            ));
        }
        count = Some(occupied);
    }
    count.ok_or_else(|| invalid("pw.kpoints", "the ground state has no k point"))
}

/// Diagonalise the ground state's output potential at `k`.
fn diagonalise(
    ctx: &Ctx,
    ground: &Ground,
    k: [f64; 3],
    occupied: usize,
    stream: u64,
) -> Result<State> {
    let system = &ground.system;
    let block = KBlock::new(
        ctx,
        &system.cell,
        &system.reference,
        &system.grid,
        k,
        system.cutoff,
        &system.species,
        &system.sites,
    )?;
    diagonalise_block(ctx, ground, block, occupied, stream)
}

/// Diagonalise the ground state's output potential on the plane waves of
/// `block`.
fn diagonalise_block(
    ctx: &Ctx,
    ground: &Ground,
    block: KBlock,
    occupied: usize,
    stream: u64,
) -> Result<State> {
    let system = &ground.system;
    let k = block.sphere().k();
    let bands = (occupied + EXTRA_BANDS).min(block.sphere().len());
    if bands <= occupied {
        return Err(invalid(
            "pw.cutoff",
            "the basis at a point of the shifted mesh holds no empty band",
        ));
    }
    let potential = &ground.effective[0];
    let start = davidson::start_vectors(ctx.seed(), stream, block.sphere().kinetic(), bands)?;
    let solution = davidson::run(
        ctx,
        &|vectors: &[Vec<Complex>]| hamiltonian::run(ctx, &system.grid, &block, potential, vectors),
        block.sphere().kinetic(),
        start,
        davidson::Controls {
            max_iterations: STATE_ITERATIONS,
            tolerance: STATE_TOLERANCE,
            subspace_factor: 4,
        },
    )?;
    let residual = solution.residuals.iter().copied().fold(0.0, f64::max);
    if !solution.converged {
        return Err(QError::Numeric {
            operation: "qemicore_pw::dfpt::phonon".into(),
            message: format!(
                "the states at k = {k:?} left a residual of {residual:e} Ha after {} cycles (tolerance {STATE_TOLERANCE:e})",
                solution.iterations
            ),
        });
    }
    let empty = solution.eigenvalues[occupied];
    let mut vectors = solution.vectors;
    vectors.truncate(occupied);
    let mut energies = solution.eigenvalues;
    energies.truncate(occupied);
    Ok(State {
        block,
        bands: vectors,
        energies,
        empty,
        residual,
    })
}

/// Place a band on the grid at the given indices and return
/// `(1/N) Σ c e^{i G·r}`.
fn to_grid_at(
    ctx: &Ctx,
    grid: &DenseGrid,
    indices: &[usize],
    band: &[Complex],
) -> Result<Vec<[f64; 2]>> {
    let mut field = vec![[0.0, 0.0]; grid.len()];
    for (c, &index) in band.iter().zip(indices) {
        field[index] = c.to_pair();
    }
    grid.transform(ctx, &field, Direction::Inverse)
}

/// `(f u)` on the target plane waves for a complex field `f` and a band
/// `u` on the grid.
fn multiply_at(
    ctx: &Ctx,
    grid: &DenseGrid,
    indices: &[usize],
    real: &[[f64; 2]],
    field: &[[f64; 2]],
) -> Result<Vec<Complex>> {
    let product: Vec<[f64; 2]> = real
        .iter()
        .zip(field)
        .map(|(z, v)| [z[0] * v[0] - z[1] * v[1], z[0] * v[1] + z[1] * v[0]])
        .collect();
    let back = grid.transform(ctx, &product, Direction::Forward)?;
    Ok(indices
        .iter()
        .map(|&index| Complex::from_pair(back[index]))
        .collect())
}

/// `Σ_j a_j* b_j` over grid points, in index order.
fn grid_inner(a: &[[f64; 2]], b: &[[f64; 2]]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += Complex::new(x[0] * y[0] + x[1] * y[1], x[0] * y[1] - x[1] * y[0]);
    }
    total
}

/// The number of occupied bands, the ground state's mesh completed by time
/// reversal, its distinct points, and the index of each mesh entry's point.
#[allow(clippy::type_complexity)] // Four tables built together.
fn mesh_points(
    ground: &Ground,
) -> Result<(usize, Vec<([f64; 3], f64)>, Vec<[f64; 3]>, Vec<usize>)> {
    let occupied = occupied_count(ground)?;
    let mesh = completed(ground);
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(2 * mesh.len());
    let mut sources = Vec::with_capacity(mesh.len());
    for &(k, _) in &mesh {
        let index = points.iter().position(|&p| same(p, k)).unwrap_or_else(|| {
            points.push(k);
            points.len() - 1
        });
        sources.push(index);
    }
    Ok((occupied, mesh, points, sources))
}

/// Diagonalise every point and pair `k` with `k+q`.
#[allow(clippy::type_complexity)] // The states, the pairs and three diagnostics, built together.
fn prepare(
    ctx: &Ctx,
    ground: &Ground,
    q: [f64; 3],
) -> Result<(Vec<State>, Vec<Pair>, f64, f64, bool)> {
    let (occupied, mesh, mut points, sources) = mesh_points(ground)?;
    let find = |points: &[[f64; 3]], k: [f64; 3]| points.iter().position(|&p| same(p, k));
    let mut targets = Vec::with_capacity(mesh.len());
    for &(k, _) in &mesh {
        let shifted = fold(std::array::from_fn(|a| k[a] + q[a]));
        let index = find(&points, shifted).unwrap_or_else(|| {
            points.push(shifted);
            points.len() - 1
        });
        targets.push(index);
    }
    let commensurate = targets.iter().all(|t| sources.contains(t));
    ctx.check_cancelled()?;
    let states: Vec<State> = points
        .par_iter()
        .enumerate()
        .map(|(index, &k)| diagonalise(ctx, ground, k, occupied, index as u64))
        .collect::<Result<_>>()?;
    let state_residual = states.iter().map(|s| s.residual).fold(0.0, f64::max);
    let (pairs, gap) = pair_up(ctx, ground, &mesh, &sources, &targets, &states, q, occupied)?;
    Ok((states, pairs, state_residual, gap, commensurate))
}

/// Pair each mesh entry's `k` (`states[sources[i]]`) with its `k+q`
/// (`states[targets[i]]`), and the smallest gap between the empty states at
/// `k+q` and the occupied ones at `k`, refused when it is closed.
#[allow(clippy::too_many_arguments)] // The mesh, its two index tables, the states and q.
fn pair_up(
    ctx: &Ctx,
    ground: &Ground,
    mesh: &[([f64; 3], f64)],
    sources: &[usize],
    targets: &[usize],
    states: &[State],
    q: [f64; 3],
    occupied: usize,
) -> Result<(Vec<Pair>, f64)> {
    let grid = &ground.system.grid;
    let dims = grid.dims();
    let pairs: Vec<Pair> = mesh
        .par_iter()
        .zip(sources.par_iter().zip(targets))
        .map(|(&(_, w), (&source, &target))| -> Result<Pair> {
            let from = &states[source];
            let to = &states[target];
            let k = from.block.sphere().k();
            let t: [f64; 3] = std::array::from_fn(|a| k[a] + q[a]);
            let landed = to.block.sphere().k();
            #[allow(clippy::cast_possible_truncation)] // A small integer vector.
            let offset: [i32; 3] = std::array::from_fn(|a| (t[a] - landed[a]).round() as i32);
            let shifted = to
                .block
                .sphere()
                .modes()
                .iter()
                .map(|m| {
                    let n: [i32; 3] = std::array::from_fn(|a| m[a] - offset[a]);
                    if (0..3).any(|a| 2 * n[a].unsigned_abs() as usize >= dims[a]) {
                        return Err(QError::Internal {
                            location: "qemicore_pw::dfpt::phonon".into(),
                            message: "a plane wave of k+q lies outside the FFT grid".into(),
                        });
                    }
                    Ok(grid.index_of(n))
                })
                .collect::<Result<Vec<_>>>()?;
            let highest = from.energies[occupied - 1].max(to.energies[occupied - 1]);
            let lowest = from.energies[0].min(to.energies[0]);
            let real = from
                .bands
                .iter()
                .map(|b| to_grid_at(ctx, grid, from.block.sphere().grid_index(), b))
                .collect::<Result<Vec<_>>>()?;
            let precondition = from
                .bands
                .iter()
                .map(|b| {
                    sternheimer::on_sphere(
                        to.block.sphere().kinetic(),
                        sternheimer::kinetic_expectation(&from.block, b),
                    )
                })
                .collect();
            Ok(Pair {
                source,
                target,
                weight: 2.0 * w,
                shifted,
                shift: 2.0 * (highest - lowest) + 0.05,
                real,
                precondition,
            })
        })
        .collect::<Result<_>>()?;
    let gap = pairs
        .iter()
        .map(|p| states[p.target].empty - states[p.source].energies[occupied - 1])
        .fold(f64::INFINITY, f64::min);
    if gap < GAP_FLOOR {
        return Err(refuse(
            format!(
                "density-functional perturbation theory at a finite wave vector of a state whose empty states at k+q lie {gap:.3e} Ha above the occupied ones at k"
            ),
            "an empty state at k+q within 1e-3 Ha of an occupied one at k is a metal or a closed gap, which the insulating equations do not treat",
        ));
    }
    Ok((pairs, gap))
}

/// What the long-wavelength responses share across wave vectors: the
/// occupied states at the mesh points and the exchange-correlation kernel,
/// neither of which depends on `q` ([`long_wave`], used by [`charges`]).
pub(super) struct LongWave<'a> {
    occupied: usize,
    mesh: Vec<([f64; 3], f64)>,
    sources: Vec<usize>,
    /// The states at the distinct points of the mesh, in the order of
    /// [`mesh_points`], diagonalised with the streams [`prepare`] would use.
    states: Vec<State>,
    response: kernel::Response<'a>,
}

/// The `q`-independent part of [`charges`]: the states at `k` and the
/// kernel. The caller has checked the ground state, the functional and the
/// settings.
pub(super) fn long_wave<'a>(
    ctx: &Ctx,
    ground: &'a Ground,
    functional: &'a dyn Functional,
    settings: &Settings,
) -> Result<LongWave<'a>> {
    let system = &ground.system;
    let (occupied, mesh, points, sources) = mesh_points(ground)?;
    ctx.check_cancelled()?;
    let states: Vec<State> = points
        .par_iter()
        .enumerate()
        .map(|(index, &k)| diagonalise(ctx, ground, k, occupied, index as u64))
        .collect::<Result<_>>()?;
    let response = kernel::Response::new(
        ctx,
        functional,
        settings.kernel,
        &system.cell,
        &system.grid,
        &ground.density[0],
        system.core.as_deref(),
    )?;
    Ok(LongWave {
        occupied,
        mesh,
        sources,
        states,
        response,
    })
}

/// The states at `k+q` on the plane waves of each `k` of `shared` (the
/// unfolded `k+q` with `k`'s integer vectors), the `index`-th with the
/// stream `count + index` after the `count` states at `k`.
fn shifted_states(
    ctx: &Ctx,
    ground: &Ground,
    shared: &LongWave<'_>,
    q: [f64; 3],
) -> Result<Vec<State>> {
    let system = &ground.system;
    let count = shared.states.len();
    ctx.check_cancelled()?;
    shared
        .states
        .par_iter()
        .enumerate()
        .map(|(index, from)| {
            let k = from.block.sphere().k();
            let sphere = crate::basis::Sphere::with_modes(
                &system.cell,
                &system.grid,
                std::array::from_fn(|a| k[a] + q[a]),
                from.block.sphere().modes(),
            )?;
            let block =
                KBlock::from_sphere(ctx, &system.cell, sphere, &system.species, &system.sites)?;
            diagonalise_block(ctx, ground, block, shared.occupied, (count + index) as u64)
        })
        .collect()
}

/// `ṽ(|q+G|)` of every species at every grid point inside the `q`-shifted
/// density sphere, zero elsewhere and where `q + G` vanishes.
fn forms(
    ground: &Ground,
    q: [f64; 3],
    form: impl Fn(&Species, f64) -> f64 + Sync,
) -> Vec<Vec<f64>> {
    let system = &ground.system;
    let grid = &system.grid;
    let dims = grid.dims();
    let density_cutoff = 4.0 * system.cutoff * system.grid_factor;
    system
        .species
        .iter()
        .map(|species| {
            (0..grid.len())
                .into_par_iter()
                .map(|index| {
                    let n = grid.frequency()[index];
                    if (0..3).any(|a| 2 * n[a].unsigned_abs() as usize == dims[a]) {
                        return 0.0;
                    }
                    let shifted: [f64; 3] = std::array::from_fn(|a| f64::from(n[a]) + q[a]);
                    let reference = system.reference.reciprocal(shifted);
                    if 0.5 * crate::basis::dot(reference, reference) > density_cutoff {
                        return 0.0;
                    }
                    let k = system.cell.reciprocal(shifted);
                    let length = crate::basis::dot(k, k).sqrt();
                    if length == 0.0 {
                        0.0
                    } else {
                        form(species, length)
                    }
                })
                .collect()
        })
        .collect()
}

/// The periodic factor of `Σ_l e^{iq·R_l} ∂f(r − R_l − τ)/∂u_β`:
/// `(1/Ω) Σ_G f̃(|q+G|) e^{−i(q+G)·τ} (−i(q+G)_β) e^{iG·r}`.
fn modulated_field(
    ctx: &Ctx,
    ground: &Ground,
    table: &[Vec<f64>],
    q: [f64; 3],
    atom: usize,
    axis: usize,
) -> Result<Vec<[f64; 2]>> {
    let system = &ground.system;
    let grid = &system.grid;
    let site = system.sites[atom];
    let inverse_volume = 1.0 / system.cell.volume();
    let coefficients: Vec<[f64; 2]> = (0..grid.len())
        .map(|index| {
            let form = table[site.species][index];
            if form == 0.0 {
                return [0.0, 0.0];
            }
            let n = grid.frequency()[index];
            let shifted: [f64; 3] = std::array::from_fn(|a| f64::from(n[a]) + q[a]);
            let k = system.cell.reciprocal(shifted);
            let angle = std::f64::consts::TAU
                * ((shifted[0] * site.fractional[0] + shifted[1] * site.fractional[1])
                    + shifted[2] * site.fractional[2]);
            let (s, c) = angle.sin_cos();
            let value = Complex::new(form * inverse_volume * c, -form * inverse_volume * s)
                * Complex::new(0.0, -k[axis]);
            value.to_pair()
        })
        .collect();
    inverse(ctx, grid, &coefficients)
}

/// The bare operators of every modulated displacement, `3κ + α`.
fn operators(ctx: &Ctx, ground: &Ground, prepared: &Prepared<'_>) -> Result<Vec<Operator>> {
    let system = &ground.system;
    let atoms = system.sites.len();
    let bytes: usize = prepared
        .pairs
        .iter()
        .map(|p| p.real.len() * prepared.states[p.target].block.sphere().len() * 16)
        .sum();
    ctx.memory()
        .check(((3 * atoms) * (bytes + 32 * system.grid.len())) as u64)?;
    let mut local_forms = forms(ground, prepared.q, Species::local_form);
    if prepared.variant.short_circuit {
        // The Coulomb tail at K = q is the macroscopic field of the moving
        // ion; short-circuit conditions remove it with the macroscopic
        // Hartree response, keeping the rest of the form factor.
        let origin = system.grid.index_of([0; 3]);
        let k = system.cell.reciprocal(prepared.q);
        let k2 = crate::basis::dot(k, k);
        for (table, species) in local_forms.iter_mut().zip(&system.species) {
            if table[origin] != 0.0 {
                table[origin] += 4.0 * std::f64::consts::PI * species.z_valence / k2;
            }
        }
    }
    let core_forms = system
        .core
        .is_some()
        .then(|| forms(ground, prepared.q, Species::core_form));
    let actions: Vec<Vec<Vec<[Vec<Complex>; 3]>>> = (0..atoms)
        .into_par_iter()
        .map(|atom| {
            prepared
                .pairs
                .iter()
                .map(|pair| {
                    let from = &prepared.states[pair.source];
                    let to = &prepared.states[pair.target];
                    from.bands
                        .iter()
                        .map(|b| {
                            perturbation::nonlocal_action_between(&from.block, &to.block, atom, b)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(3 * atoms);
    for (atom, per_atom) in actions.into_iter().enumerate() {
        let mut split: [Vec<Vec<Vec<Complex>>>; 3] = std::array::from_fn(|_| Vec::new());
        for per_pair in per_atom {
            let mut by_axis: [Vec<Vec<Complex>>; 3] = std::array::from_fn(|_| Vec::new());
            for [x, y, z] in per_pair {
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
            let local = modulated_field(ctx, ground, &local_forms, prepared.q, atom, axis)?;
            let core = match &core_forms {
                Some(table) => Some(modulated_field(ctx, ground, table, prepared.q, atom, axis)?),
                None => None,
            };
            out.push(Operator {
                local,
                core,
                nonlocal,
            });
        }
    }
    Ok(out)
}

impl Prepared<'_> {
    /// `Δn_q = Σ_k 2 w_k f N²/Ω Σ_v u_kv* Δũ_v` on the grid.
    fn density(&self, ctx: &Ctx, psi: &[Vec<Vec<Complex>>], volume: f64) -> Result<Vec<[f64; 2]>> {
        let n = self.grid.len();
        let scale = n as f64;
        let factor_volume = scale * scale / volume;
        let parts: Vec<Vec<[f64; 2]>> = self
            .pairs
            .par_iter()
            .zip(psi)
            .map(|(pair, deltas)| -> Result<Vec<[f64; 2]>> {
                let mut out = vec![[0.0; 2]; n];
                let factor = 2.0 * pair.weight * factor_volume;
                for (real, delta) in pair.real.iter().zip(deltas) {
                    let changed = to_grid_at(ctx, self.grid, &pair.shifted, delta)?;
                    for ((o, a), b) in out.iter_mut().zip(real).zip(&changed) {
                        o[0] += factor * (a[0] * b[0] + a[1] * b[1]);
                        o[1] += factor * (a[0] * b[1] - a[1] * b[0]);
                    }
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let mut total = vec![[0.0; 2]; n];
        for part in &parts {
            for (t, p) in total.iter_mut().zip(part) {
                t[0] += p[0];
                t[1] += p[1];
            }
        }
        Ok(total)
    }

    /// Solve every state's equation for `−P_c(V u + b)`, warm-started.
    fn solve_all(
        &self,
        ctx: &Ctx,
        local: &[[f64; 2]],
        vectors: &[Vec<Vec<Complex>>],
        psi: &[Vec<Vec<Complex>>],
        tolerance: f64,
        settings: &Settings,
    ) -> Result<(Vec<Vec<Vec<Complex>>>, u64, f64)> {
        let tasks: Vec<(usize, usize)> = self
            .pairs
            .iter()
            .enumerate()
            .flat_map(|(i, p)| (0..p.real.len()).map(move |v| (i, v)))
            .collect();
        let solved: Vec<(Vec<Complex>, sternheimer::Solved)> = tasks
            .par_iter()
            .map(|&(i, v)| {
                let pair = &self.pairs[i];
                let from = &self.states[pair.source];
                let to = &self.states[pair.target];
                let mut rhs = multiply_at(ctx, self.grid, &pair.shifted, &pair.real[v], local)?;
                for (r, e) in rhs.iter_mut().zip(&vectors[i][v]) {
                    *r += *e;
                }
                sternheimer::conduction(&to.bands, &mut rhs);
                for r in &mut rhs {
                    *r = -*r;
                }
                sternheimer::solve(
                    ctx,
                    self.grid,
                    self.potential,
                    &sternheimer::Occupied {
                        block: &to.block,
                        bands: &to.bands,
                        shift: pair.shift,
                    },
                    from.energies[v],
                    &rhs,
                    &pair.precondition[v],
                    psi[i][v].clone(),
                    tolerance,
                    settings.max_solver_iterations,
                )
            })
            .collect::<Result<_>>()?;
        let mut out: Vec<Vec<Vec<Complex>>> = self
            .pairs
            .iter()
            .map(|p| Vec::with_capacity(p.real.len()))
            .collect();
        let mut iterations = 0_u64;
        let mut residual = 0.0_f64;
        for ((i, _), (x, report)) in tasks.iter().zip(solved) {
            iterations += u64::from(report.iterations);
            residual = residual.max(report.residual);
            out[*i].push(x);
        }
        Ok((out, iterations, residual))
    }

    fn zeros(&self) -> Vec<Vec<Vec<Complex>>> {
        self.pairs
            .iter()
            .map(|p| {
                let length = self.states[p.target].block.sphere().len();
                vec![vec![Complex::ZERO; length]; p.real.len()]
            })
            .collect()
    }

    /// The self-consistent response to one modulated displacement.
    fn respond(
        &self,
        ctx: &Ctx,
        label: String,
        operator: &Operator,
        volume: f64,
        settings: &Settings,
    ) -> Result<Solution> {
        let n = self.grid.len();
        let independent = self.response.kernel() == Kernel::Independent;
        let mut input = vec![[0.0; 2]; n];
        let mut psi = self.zeros();
        let mut mixer = Mixer::new(settings.mixing);
        let mut previous = f64::INFINITY;
        let mut solver_iterations = 0_u64;
        for iteration in 1..=settings.max_iterations {
            ctx.check_cancelled()?;
            let (hxc, _) = if self.variant.short_circuit {
                self.response.modulated_potential_with(
                    ctx,
                    self.grid,
                    self.q,
                    &input,
                    operator.core.as_deref(),
                    false,
                )?
            } else {
                self.response.modulated_potential(
                    ctx,
                    self.grid,
                    self.q,
                    &input,
                    operator.core.as_deref(),
                )?
            };
            let local: Vec<[f64; 2]> = operator
                .local
                .iter()
                .zip(&hxc)
                .map(|(a, b)| [a[0] + b[0], a[1] + b[1]])
                .collect();
            let tolerance = if independent {
                settings.solver_tolerance
            } else {
                settings.solver_tolerance.max((1e-2 * previous).min(1e-5))
            };
            let (next, count, solver_residual) =
                self.solve_all(ctx, &local, &operator.nonlocal, &psi, tolerance, settings)?;
            solver_iterations += count;
            psi = next;
            let output = self.density(ctx, &psi, volume)?;
            let residual = self.element
                * output
                    .iter()
                    .zip(&input)
                    .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                    .sum::<f64>();
            let done = independent
                || (residual <= settings.density_tolerance
                    && tolerance <= settings.solver_tolerance);
            if done {
                let xc = if self.response.kernel() == Kernel::Full {
                    self.response.modulated_exchange_correlation(
                        ctx,
                        self.grid,
                        self.q,
                        &output,
                        operator.core.as_deref(),
                    )?
                } else {
                    vec![[0.0; 2]; n]
                };
                return Ok(Solution {
                    psi,
                    density: output,
                    xc,
                    convergence: Convergence {
                        perturbation: label,
                        iterations: iteration,
                        density_residual: if independent { 0.0 } else { residual },
                        solver_residual,
                        solver_iterations,
                    },
                });
            }
            let split = |field: &[[f64; 2]]| -> [Vec<f64>; 2] {
                [
                    field.iter().map(|z| z[0]).collect(),
                    field.iter().map(|z| z[1]).collect(),
                ]
            };
            let mixed = mixer.next(ctx, self.grid, &split(&input), &split(&output))?;
            input = mixed[0]
                .iter()
                .zip(&mixed[1])
                .map(|(&a, &b)| [a, b])
                .collect();
            previous = residual;
        }
        Err(QError::Numeric {
            operation: "qemicore_pw::dfpt::phonon".into(),
            message: format!(
                "the response to {label} did not converge to {:e} in {} cycles",
                settings.density_tolerance, settings.max_iterations
            ),
        })
    }

    /// `2 f Σ_k w_k Σ_v ⟨W ψ|Δψ⟩ + ∫ (∂ρ_core)* ΔV_xc` for the row operator
    /// `W` and a solved column.
    fn mixed(&self, solution: &Solution, operator: &Operator) -> Complex {
        let mut total = grid_inner(&operator.local, &solution.density).scale(self.element);
        for ((pair, row), column) in self.pairs.iter().zip(&operator.nonlocal).zip(&solution.psi) {
            for (a, b) in row.iter().zip(column) {
                total += inner(a, b).scale(2.0 * pair.weight);
            }
        }
        if let Some(core) = &operator.core {
            total += grid_inner(core, &solution.xc).scale(self.element);
        }
        total
    }
}

/// The dynamical matrix of a converged insulating ground state at the
/// phonon wave vector `request.q`, column by column for
/// `request.displacements`.
///
/// `functional` must be the one `ground` was computed with. Any `q` is
/// accepted, Γ included, where the result is the force constants of
/// [`super::run`] with the occupied states recomputed.
///
/// # Errors
/// Everything [`super::run`] refuses about the ground state and the
/// functional; a request for the electric field, by name; a nonfinite `q`;
/// atoms or axes outside the cell; an empty state at some `k+q` within
/// [`GAP_FLOOR`] of an occupied one at `k`; occupied states that do not
/// reach [`STATE_TOLERANCE`]; responses or conjugate-gradient solves that do
/// not converge within their limits; memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // The checks, the preparation, the columns and the matrix, in order.
pub fn run(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    request: &Request,
    settings: &Settings,
) -> Result<Dynamical> {
    ctx.check_cancelled()?;
    check(ctx, ground, functional)?;
    let q = request.q;
    if q.iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "pw.dfpt.q",
            "the phonon wave vector must be finite",
        ));
    }
    if request.electric_field {
        return Err(refuse(
            "the electric-field response at a finite phonon wave vector",
            "the dielectric tensor and the Born charges are zone-centre quantities; compute them with dfpt::run at q = Γ",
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
    let (states, pairs, state_residual, gap, commensurate) = prepare(ctx, ground, q)?;
    let response = kernel::Response::new(
        ctx,
        functional,
        settings.kernel,
        &system.cell,
        &system.grid,
        &ground.density[0],
        system.core.as_deref(),
    )?;
    let volume = system.cell.volume();
    let prepared = Prepared {
        grid: &system.grid,
        potential: &ground.effective[0],
        element: volume / system.grid.len() as f64,
        q,
        states: &states,
        pairs,
        response: &response,
        variant: Variant::default(),
    };
    let kpoints = prepared.pairs.len();
    let mut convergence = Vec::new();
    let mut columns = Vec::with_capacity(request.displacements.len());
    if !request.displacements.is_empty() {
        let operators = operators(ctx, ground, &prepared)?;
        let ionic = ewald::force_constants_at(ctx, system, q)?;
        let n = 3 * atoms;
        let occupation: Vec<Occupation<'_>> = prepared
            .pairs
            .iter()
            .map(|p| {
                let s = &prepared.states[p.source];
                (&s.block, s.bands.as_slice(), p.weight)
            })
            .collect();
        let mut diagonals = vec![None; atoms];
        for &(atom, axis) in &request.displacements {
            let operator = &operators[3 * atom + axis];
            let solution = prepared.respond(
                ctx,
                format!("atom {atom} {} at q", AXES[axis]),
                operator,
                volume,
                settings,
            )?;
            convergence.push(solution.convergence.clone());
            if diagonals[atom].is_none() {
                diagonals[atom] = Some(diagonal(ctx, ground, &occupation, atom)?);
            }
            let block = diagonals[atom].unwrap_or([[0.0; 3]; 3]);
            let mut values = vec![Complex::ZERO; n];
            let mut ions = vec![Complex::ZERO; n];
            for (row, value) in values.iter_mut().enumerate() {
                let (other, alpha) = (row / 3, row % 3);
                let mut electronic = prepared.mixed(&solution, &operators[row]);
                if other == atom {
                    electronic += Complex::real(block[alpha][axis]);
                }
                ions[row] = ionic[row * n + 3 * atom + axis];
                *value = electronic + ions[row];
            }
            columns.push(Column {
                atom,
                axis,
                values,
                ionic: ions,
            });
        }
    }
    let gamma = q.iter().all(|x| x.rem_euclid(1.0) == 0.0);
    let acoustic_defect = gamma.then(|| {
        columns
            .iter()
            .flat_map(|c| {
                (0..3).map(move |alpha| {
                    (0..atoms)
                        .map(|k| c.values[3 * k + alpha])
                        .fold(Complex::ZERO, |s, x| s + x)
                        .abs()
                })
            })
            .fold(0.0_f64, f64::max)
    });
    let (matrix, hermitian_defect) = assemble(&columns, atoms);
    Ok(Dynamical {
        q,
        columns,
        matrix,
        hermitian_defect,
        acoustic_defect,
        time_reversed: false,
        convergence,
        gap,
        state_residual,
        kpoints,
        commensurate,
        omitted: OMITTED.iter().map(|s| (*s).to_owned()).collect(),
    })
}

/// The cell-integrated charge response to moving atoms at a small wave
/// vector, under short-circuit electrical boundary conditions and with the
/// states at `k+q` on the plane waves of `k`: what
/// [`super::quadrupole`] differentiates in `q`.
pub(super) struct Charges {
    /// `ρ_κβ(q) = e^{iq·τ_κ} ∫_cell e^{−iq·r} ρ^κβ(r) d³r` in elementary
    /// charges per Bohr of displacement, ionic point charge included, in the
    /// order of the displacements asked for: the atom-centred convention of
    /// Royo and Stengel (2019), whose expansion is
    /// `−i q_γ Z*_γβ − ½ q_γ q_δ Q^γδ_β + …`.
    pub(super) values: Vec<Complex>,
    /// Every perturbation, in the order solved.
    pub(super) convergence: Vec<Convergence>,
    /// Smallest gap between the empty states at `k+q` and the occupied ones
    /// at `k`, Hartree.
    pub(super) gap: f64,
    /// Largest Davidson residual of the states at `k` and `k+q`, Hartree.
    pub(super) state_residual: f64,
}

/// The charges of [`Charges`] at the reduced wave vector `q` for the
/// displacements `(atom, axis)`, from the states at `k` and the kernel of
/// [`long_wave`]; only the states at `k+q` are diagonalised here. `shared`
/// is returned as it was given, on success and on error. The caller has
/// checked the ground state, the functional and the settings.
pub(super) fn charges(
    ctx: &Ctx,
    ground: &Ground,
    shared: &mut LongWave<'_>,
    q: [f64; 3],
    displacements: &[(usize, usize)],
    settings: &Settings,
) -> Result<Charges> {
    let shifted = shifted_states(ctx, ground, shared, q)?;
    let count = shared.states.len();
    let mut states = std::mem::take(&mut shared.states);
    states.extend(shifted);
    let outcome = charges_with(ctx, ground, shared, &states, q, displacements, settings);
    states.truncate(count);
    shared.states = states;
    outcome
}

/// [`charges`] once the states at `k` (the first `shared.sources`-indexed
/// ones) and at `k+q` (after them, in the same order) are in `states`.
fn charges_with(
    ctx: &Ctx,
    ground: &Ground,
    shared: &LongWave<'_>,
    states: &[State],
    q: [f64; 3],
    displacements: &[(usize, usize)],
    settings: &Settings,
) -> Result<Charges> {
    let system = &ground.system;
    let variant = Variant {
        short_circuit: true,
    };
    let count = states.len() / 2;
    let targets: Vec<usize> = shared.sources.iter().map(|&s| count + s).collect();
    let state_residual = states.iter().map(|s| s.residual).fold(0.0, f64::max);
    let (pairs, gap) = pair_up(
        ctx,
        ground,
        &shared.mesh,
        &shared.sources,
        &targets,
        states,
        q,
        shared.occupied,
    )?;
    let volume = system.cell.volume();
    let prepared = Prepared {
        grid: &system.grid,
        potential: &ground.effective[0],
        element: volume / system.grid.len() as f64,
        q,
        states,
        pairs,
        response: &shared.response,
        variant,
    };
    let operators = operators(ctx, ground, &prepared)?;
    let wave = system.cell.reciprocal(q);
    let mut values = Vec::with_capacity(displacements.len());
    let mut convergence = Vec::with_capacity(displacements.len());
    for &(atom, axis) in displacements {
        let solution = prepared.respond(
            ctx,
            format!("atom {atom} {} at q, short circuit", AXES[axis]),
            &operators[3 * atom + axis],
            volume,
            settings,
        )?;
        let mut mean = Complex::ZERO;
        for z in &solution.density {
            mean += Complex::from_pair(*z);
        }
        let mean = mean.scale(1.0 / solution.density.len() as f64);
        let site = system.sites[atom];
        let angle = std::f64::consts::TAU
            * ((q[0] * site.fractional[0] + q[1] * site.fractional[1]) + q[2] * site.fractional[2]);
        let phase = Complex::new(angle.cos(), angle.sin());
        let ionic = Complex::new(0.0, -wave[axis] * system.species[site.species].z_valence);
        values.push(ionic - (phase * mean).scale(volume));
        convergence.push(solution.convergence);
    }
    Ok(Charges {
        values,
        convergence,
        gap,
        state_residual,
    })
}

/// The Hermitian matrix of a complete set of columns and the defect it was
/// averaged from.
fn assemble(columns: &[Column], atoms: usize) -> (Option<Vec<Complex>>, f64) {
    let n = 3 * atoms;
    let mut complete = vec![None; n];
    for column in columns {
        complete[3 * column.atom + column.axis] = Some(&column.values);
    }
    if !complete.iter().all(Option::is_some) {
        return (None, 0.0);
    }
    let mut raw = vec![Complex::ZERO; n * n];
    for (j, column) in complete.iter().enumerate() {
        if let Some(values) = column {
            for i in 0..n {
                raw[i * n + j] = values[i];
            }
        }
    }
    let mut defect = 0.0_f64;
    let mut matrix = raw.clone();
    for i in 0..n {
        matrix[i * n + i] = Complex::real(raw[i * n + i].re);
        defect = defect.max(raw[i * n + i].im.abs());
        for j in 0..i {
            let (lower, upper) = (raw[i * n + j], raw[j * n + i]);
            defect = defect.max((lower - upper.conj()).abs());
            let mean = (lower + upper.conj()).scale(0.5);
            matrix[i * n + j] = mean;
            matrix[j * n + i] = mean.conj();
        }
    }
    (Some(matrix), defect)
}

/// The `n₁ n₂ n₃` wave vectors `(i/n₁, j/n₂, l/n₃)`, `i` slowest: the grid
/// commensurate with the `n₁ × n₂ × n₃` supercell.
#[must_use]
pub fn grid_points(divisions: [u32; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..divisions[0] {
        for j in 0..divisions[1] {
            for l in 0..divisions[2] {
                out.push([
                    f64::from(i) / f64::from(divisions[0]),
                    f64::from(j) / f64::from(divisions[1]),
                    f64::from(l) / f64::from(divisions[2]),
                ]);
            }
        }
    }
    out
}

/// The complete dynamical matrices on the grid of [`grid_points`]. A
/// wave vector whose negative was computed before it is not computed again:
/// its matrix is the conjugate, [`Dynamical::time_reversed`].
///
/// # Errors
/// A grid with a zero division, and everything [`run`] refuses.
pub fn on_grid(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    divisions: [u32; 3],
    settings: &Settings,
) -> Result<Vec<Dynamical>> {
    if divisions.contains(&0) {
        return Err(invalid(
            "pw.dfpt.grid",
            "every division of the phonon grid must be at least one",
        ));
    }
    let atoms = ground.system.sites.len();
    let mut out: Vec<Dynamical> = Vec::new();
    for q in grid_points(divisions) {
        let minus = q.map(|x| -x);
        if let Some(partner) = out.iter().find(|d| !d.time_reversed && same(d.q, minus)) {
            let conjugate = |values: &[Complex]| values.iter().map(|z| z.conj()).collect();
            let mut copy = partner.clone();
            copy.q = q;
            copy.time_reversed = true;
            copy.matrix = partner.matrix.as_deref().map(conjugate);
            for column in &mut copy.columns {
                column.values = conjugate(&column.values);
                column.ionic = conjugate(&column.ionic);
            }
            out.push(copy);
            continue;
        }
        out.push(run(
            ctx,
            ground,
            functional,
            &Request::phonon(q, atoms),
            settings,
        )?);
    }
    Ok(out)
}
