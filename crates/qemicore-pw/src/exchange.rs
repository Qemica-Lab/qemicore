//! Exact (Fock) exchange in plane waves for k-point sampled crystals, and its
//! adaptively compressed form.
//!
//! # The operator
//!
//! For a spin channel with occupied Bloch states `ψ_mq` of occupation
//! `f_mq ∈ [0, 1]` on a uniform mesh of weights `w_q`,
//!
//! `(V_x ψ_nk)(r) = −Σ_q w_q Σ_m f_mq ψ_mq(r) ∫ ψ*_mq(r') ψ_nk(r') v(r − r') dr'`.
//!
//! The q sum runs over the **full** mesh. The self-consistent cycle reduces
//! its mesh by time reversal only, and the state at `−k` is the complex
//! conjugate of the state at `k` (the Hamiltonian is real and spin-diagonal),
//! so the full mesh is rebuilt from the reduced one by conjugating the
//! periodic parts: a reduced point that is not its own partner becomes two
//! sources of half its weight. Space-group reduction would need the states
//! rotated as well and is refused with a hybrid.
//!
//! Each term is one Poisson problem on the dense grid. With
//! `u(r) = Σ_G c_G exp(iG·r)` the periodic part of a state (normalised as in
//! [`crate::basis`]) and `d = k − q`, the pair density
//! `p(r) = u*_mq(r) u_nk(r)` has Fourier components at the wavevectors
//! `d + n`, its potential is `φ̃ = F⁻¹[v(|d + n|) F[p]]`, and
//!
//! `(V_x ψ_nk)_G = −(1/Ω) F[Σ_q w_q Σ_m f_mq u_mq φ̃_mq]_G`,
//!
//! two transforms per pair. The grid holds every difference of two sphere
//! vectors, so the pair density is represented without aliasing; when `d` is
//! not zero the integer frequency `n` of a component is defined only modulo
//! the grid, and the kernel is evaluated at the shortest `|d + n + N m|`
//! ("minimum image"), which is the true wavevector of every component the
//! basis can produce. The same sum is built without any transform by
//! [`Exchange::dense`] so the two can be compared.
//!
//! The operator is Hermitian and negative semidefinite for any kernel with a
//! nonnegative Fourier transform, which both kernels below have.
//!
//! # The Coulomb singularity
//!
//! `v(K) = 4π/K²` diverges at `K = 0`, which the `q = k` term reaches. The
//! scheme here is the spherical truncation of Spencer and Alavi: the
//! interaction is cut off at the radius `R_c` of the sphere whose volume is
//! that of the Born–von Kármán supercell, `(4π/3) R_c³ = N_k Ω`, which is
//! the cell that a uniform mesh of `N_k` points describes exactly. Its
//! transform is finite everywhere,
//!
//! `v(K) = (4π/K²)(1 − cos K R_c) = 8π sin²(K R_c/2)/K²`, `v(0) = 2π R_c²`,
//!
//! and the exchange energy approaches its converged value exponentially in
//! the supercell size once the exchange hole fits inside `R_c` — for an
//! insulator, or a molecule in a box — rather than as the `N_k^{-1/3}` of a
//! kernel with its `K = 0` term simply dropped. The Gaussian–Bloch code of
//! this repository treats the same divergence with the probe-charge Ewald
//! term instead, whose error falls as `L⁻³`; the two agree in the limit.
//!
//! A screened hybrid's short-range kernel `erfc(ωr)/r` has the finite
//! transform `v(K) = (4π/K²)(1 − exp(−K²/4ω²))`, `v(0) = π/ω²`, and is used
//! untruncated. Its k-mesh error is then the interaction of the exchange
//! hole with its own images in the Born–von Kármán supercell, which falls
//! as `erfc(ω L_s)/L_s` with the supercell edge `L_s`: negligible for
//! `ω L_s ≳ 4`, and not otherwise — at HSE's `ω ≈ 0.11` inverse Bohr a
//! 6 Bohr box at Γ makes the screened exchange energy of H2 larger in
//! magnitude than the truncated Coulomb one (measured in the tests).
//!
//! # Adaptively compressed exchange
//!
//! Applying `V_x` costs two transforms per occupied state per band. Lin's
//! adaptively compressed exchange (ACE) replaces it, for fixed orbitals
//! `Φ`, by a low-rank operator that is exact on `Φ`: with `W = V_x[Φ] Φ`
//! and `M = Φ† W` (Hermitian, negative definite), the Cholesky factor
//! `−M = L L†` gives `ξ = W L^{-†}` and
//!
//! `V_ACE = −ξ ξ†`, so that `V_ACE Φ = W`.
//!
//! `Φ` here is every band the eigensolver computes, empty ones included (the
//! paper's oversampling `N_φ > N_e`), so the eigenvalues of the empty bands —
//! the gap — are exact at self-consistency, not only the occupied ones.
//! Applying `V_ACE` costs one inner product and one update per band of `Φ`.
//! How the cycle uses it is in [`crate::scf`].
//!
//! # Off the mesh
//!
//! Nothing in the operator ties the target to the mesh: at any `k` the
//! sources are still the occupied states of the full self-consistent mesh,
//! each pair is shifted by `d = k − q`, and the kernel is taken at the
//! minimum image of `d + n`. [`crate::bands`] uses this for the bands of a
//! hybrid at arbitrary k points, compressing the operator per target k on
//! the bands it is solving for.
//!
//! # Forces
//!
//! The exchange energy depends on the atomic positions only through the
//! orbitals: the kernel is a function of the cell and the mesh (`R_c`
//! follows the supercell volume, `ω` is fixed), and the plane waves do not
//! move with the atoms. Its explicit derivative is zero, and the
//! Hellmann–Feynman force of a hybrid ground state is the sum of the
//! semilocal terms of [`crate::forces`] evaluated on the hybrid's orbitals
//! and density — exact to the self-consistency of those orbitals.
//!
//! # Strain
//!
//! With `P_{mq,nk}(K)` the transform of a pair density at its true
//! wavevector `K` (the grid's unnormalised forward transform), the
//! exchange energy at full strength is
//!
//! `E_x = −(1/2ΩN²) Σ_{nk} W_nk Σ_{mq} w_q f_mq Σ_K |P_{mq,nk}(K)|² v(|K|; R_c)`,
//!
//! `W_nk` the target weight (k weight, spin degeneracy, occupation). Under a
//! homogeneous strain at fixed coefficients and integer plane waves the
//! pair transforms do not change, `K → (1 − ε)K` so
//! `∂K²/∂ε_αβ = −2 K_α K_β`, `Ω → (1 + tr ε)Ω`, and the Spencer–Alavi
//! radius follows the supercell, `R_c ∝ (N_k Ω)^{1/3}` so
//! `∂R_c/∂ε_αβ = δ_αβ R_c/3`. Then
//!
//! `∂E_x/∂ε_αβ = −δ_αβ E_x − (1/2ΩN²) Σ W w Σ_K |P|² [−2 (∂v/∂K²) K_α K_β + δ_αβ (R_c/3) ∂v/∂R_c]`,
//!
//! with `∂v/∂K²` and `∂v/∂R_c` in closed form on [`Kernel`] (the screened
//! kernel has no radius). The radius term is not small — it is the whole
//! difference between a kernel that follows the cell and one frozen at the
//! unstrained radius, a factor of two in the unit test's contraction. Where
//! two images of a component are equally short the energy has a kink in the
//! strain and the first image's one-sided derivative is used; no check
//! guards against a pair density with weight on such a component.
//!
//! # What is not here
//!
//! Long-range exact exchange of a range-separated hybrid (`erf(ωr)/r`, which
//! is singular and would need its own truncation), exact exchange with
//! spinors (the non-collinear cycle refuses hybrids by name), the
//! exact-exchange response a linear-response calculation would need
//! ([`crate::dfpt`] refuses hybrids), and the exchange of valence with core
//! electrons, which the pseudopotential does not carry.

use std::collections::HashMap;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_dft::functional::Functional;
use qemicore_tensor::{complex::Complex, dense::Matrix, fft::Direction};
use rayon::prelude::*;

use crate::{
    basis::{Cell, DenseGrid, dot, invalid, unsupported},
    hamiltonian::{DENSE_CEILING, KBlock, inner},
    scf::Ground,
};

/// Occupations at or below this magnitude do not enter the exchange
/// operator. Smearing leaves every band a nonzero Fermi–Dirac occupation;
/// a state this empty changes the operator by less than its own rounding.
pub const OCCUPATION_FLOOR: f64 = 1e-12;

/// What every result built on a hybrid ground state must list as an omitted
/// error term: the bundled pseudopotentials were generated with PBE and
/// carry no exact exchange between valence and core electrons.
pub const PSEUDOPOTENTIAL_OMISSION: &str = "exact exchange between valence and core electrons: the hybrid functional runs on pseudopotentials generated with a semilocal functional, an uncontrolled approximation (common practice) whose error is not estimated";

/// The interaction kernel of exact exchange.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel {
    /// `1/r` cut off at `radius` Bohr (Spencer and Alavi).
    Truncated {
        /// Truncation radius `R_c` in Bohr.
        radius: f64,
    },
    /// `erfc(ωr)/r`, untruncated.
    Screened {
        /// Screening parameter `ω` in inverse Bohr.
        omega: f64,
    },
}

impl Kernel {
    /// The Spencer–Alavi truncated Coulomb kernel for a uniform mesh of
    /// `kpoints` points in `cell`: `R_c = (3 N_k Ω / 4π)^{1/3}`.
    ///
    /// # Errors
    /// Refuses an empty mesh.
    pub fn spencer_alavi(cell: &Cell, kpoints: usize) -> Result<Self> {
        if kpoints == 0 {
            return Err(invalid(
                "pw.kpoints",
                "the truncated kernel needs at least one k point",
            ));
        }
        let supercell = kpoints as f64 * cell.volume();
        Ok(Self::Truncated {
            radius: (3.0 * supercell / (4.0 * std::f64::consts::PI)).cbrt(),
        })
    }

    /// The short-range kernel `erfc(ωr)/r`.
    ///
    /// # Errors
    /// Refuses a nonpositive or nonfinite `ω`.
    pub fn screened(omega: f64) -> Result<Self> {
        if omega > 0.0 && omega.is_finite() {
            Ok(Self::Screened { omega })
        } else {
            Err(invalid(
                "pw.exchange",
                "the screening parameter must be positive and finite",
            ))
        }
    }

    /// Fourier transform `v(K) = ∫ v(r) exp(−iK·r) dr` at `K² = k2`, in
    /// Hartree·Bohr³.
    #[must_use]
    pub fn value(&self, k2: f64) -> f64 {
        let four_pi = 4.0 * std::f64::consts::PI;
        match *self {
            Self::Truncated { radius } => {
                if k2 == 0.0 {
                    2.0 * std::f64::consts::PI * radius * radius
                } else {
                    // 1 − cos x = 2 sin²(x/2), without the cancellation.
                    let half = 0.5 * k2.sqrt() * radius;
                    2.0 * four_pi * half.sin().powi(2) / k2
                }
            }
            Self::Screened { omega } => {
                if k2 == 0.0 {
                    std::f64::consts::PI / (omega * omega)
                } else {
                    -four_pi * (-k2 / (4.0 * omega * omega)).exp_m1() / k2
                }
            }
        }
    }

    /// `v(|d + n|)` at every grid point, with `n` the point's frequency taken
    /// at its minimum image `n + N m`, `m ∈ {−1, 0, 1}³`; `d` is a wavevector
    /// shift in reciprocal fractional coordinates.
    #[must_use]
    pub fn on_grid(&self, grid: &DenseGrid, cell: &Cell, d: [f64; 3]) -> Vec<f64> {
        let dims = grid.dims().map(|n| n as f64);
        grid.frequency()
            .iter()
            .map(|n| {
                let g = minimum_image(cell, dims, *n, d);
                self.value(dot(g, g))
            })
            .collect()
    }

    /// `∂v/∂(K²)` at `K² = k2`, in Hartree·Bohr⁵: how the kernel changes when
    /// a wavevector is stretched at fixed truncation radius. With
    /// `y = K R_c`, the truncated kernel's is
    /// `2π R_c⁴ [y sin y − 2(1 − cos y)]/y⁴` (`−π R_c⁴/6` at `K = 0`); with
    /// `x = K²/4ω²`, the screened kernel's is
    /// `(π/4ω⁴)[x e^{−x} − (1 − e^{−x})]/x²` (`−π/8ω⁴` at `K = 0`). Short
    /// series stand in near `K = 0`, where both expressions cancel.
    #[must_use]
    pub fn slope(&self, k2: f64) -> f64 {
        let pi = std::f64::consts::PI;
        match *self {
            Self::Truncated { radius } => {
                let r4 = radius.powi(4);
                let y2 = k2 * radius * radius;
                let ratio = if y2 < 1e-2 {
                    -1.0 / 12.0 + y2 / 180.0 - y2 * y2 / 6720.0
                } else {
                    let y = y2.sqrt();
                    let half = (0.5 * y).sin();
                    (y * y.sin() - 4.0 * half * half) / (y2 * y2)
                };
                2.0 * pi * r4 * ratio
            }
            Self::Screened { omega } => {
                let w4 = omega.powi(4);
                let x = k2 / (4.0 * omega * omega);
                let ratio = if x < 1e-2 {
                    -0.5 + x / 3.0 - x * x / 8.0 + x * x * x / 30.0
                } else {
                    (x * (-x).exp() + (-x).exp_m1()) / (x * x)
                };
                pi / (4.0 * w4) * ratio
            }
        }
    }

    /// `∂v/∂R_c` at `K² = k2`, in Hartree·Bohr²: `4π sin(K R_c)/K`
    /// (`4π R_c` at `K = 0`) for the truncated kernel, whose radius follows
    /// the volume of the Born–von Kármán supercell; zero for the screened
    /// kernel, which has no radius.
    #[must_use]
    pub fn radius_slope(&self, k2: f64) -> f64 {
        match *self {
            Self::Truncated { radius } => {
                let y = k2.sqrt() * radius;
                let sinc = if y == 0.0 { 1.0 } else { y.sin() / y };
                4.0 * std::f64::consts::PI * radius * sinc
            }
            Self::Screened { .. } => 0.0,
        }
    }
}

/// The shortest of the wavevectors `d + n + N m`, `m ∈ {−1, 0, 1}³`, in
/// Cartesian inverse Bohr: the true wavevector of the component `n` of a pair
/// density between states at k points `d` apart. The first of equal lengths
/// is kept.
fn minimum_image(cell: &Cell, dims: [f64; 3], n: [i32; 3], d: [f64; 3]) -> [f64; 3] {
    let mut best = [0.0; 3];
    let mut length = f64::INFINITY;
    for m0 in -1..=1 {
        for m1 in -1..=1 {
            for m2 in -1..=1 {
                let m = [f64::from(m0), f64::from(m1), f64::from(m2)];
                let shifted: [f64; 3] =
                    std::array::from_fn(|a| f64::from(n[a]) + dims[a] * m[a] + d[a]);
                let g = cell.reciprocal(shifted);
                let g2 = dot(g, g);
                if g2 < length {
                    length = g2;
                    best = g;
                }
            }
        }
    }
    best
}

/// What a functional asks of the exact-exchange part of the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hybrid {
    /// Fraction of exact exchange.
    pub fraction: f64,
    /// `Some(ω)` for a screened hybrid (short-range exact exchange only).
    pub omega: Option<f64>,
}

/// Classify `functional`: `None` for a functional without exact exchange,
/// the fraction and screening of a hybrid this engine runs, a refusal
/// otherwise.
///
/// # Errors
/// Refuses nonlocal correlation, range-separated hybrids with long-range
/// exact exchange, hybrids of the kinetic-energy density and a fraction
/// outside `(0, 1]`.
pub fn check(functional: &dyn Functional) -> Result<Option<Hybrid>> {
    let name = functional.name();
    if functional.nonlocal_correlation().is_some() {
        return Err(unsupported(
            format!("functional {name} with nonlocal correlation in the plane-wave engine"),
            "the plane-wave engine has no VV10 term; use a global hybrid such as PBE0 or B3LYP",
        ));
    }
    let hybrid = if let Some(split) = functional.range_separation() {
        if split.long_range != 0.0 {
            return Err(unsupported(
                format!(
                    "range-separated hybrid {name} with long-range exact exchange in the plane-wave engine"
                ),
                "only the short-range kernel erfc(ωr)/r is implemented in plane waves; the long-range erf(ωr)/r is singular and not truncated here",
            ));
        }
        Some(Hybrid {
            fraction: split.short_range,
            omega: Some(split.omega),
        })
    } else {
        let fraction = functional.exact_exchange();
        (fraction != 0.0).then_some(Hybrid {
            fraction,
            omega: None,
        })
    };
    let Some(hybrid) = hybrid else {
        return Ok(None);
    };
    if !(hybrid.fraction > 0.0 && hybrid.fraction <= 1.0) {
        return Err(invalid(
            "pw.functional",
            format!("the exact-exchange fraction of {name} must lie in (0, 1]"),
        ));
    }
    if let Some(omega) = hybrid.omega {
        Kernel::screened(omega)?;
    }
    if functional.needs_kinetic() {
        return Err(unsupported(
            format!("hybrid meta-GGA functional {name} in the plane-wave engine"),
            "exact exchange and the kinetic-energy density are each supported alone, not together",
        ));
    }
    Ok(Some(hybrid))
}

/// One k point of the full mesh as a source of the exchange operator.
#[derive(Debug, Clone)]
struct Source {
    /// Folded reciprocal fractional coordinates.
    k: [f64; 3],
    /// Integer plane-wave vectors of the coefficients, relative to `k`.
    modes: Vec<[i32; 3]>,
    /// `(w_q f_mq, c_m, u_m(r))` of every occupied band.
    bands: Vec<(f64, Vec<Complex>, Vec<Complex>)>,
}

/// The occupied states of every spin channel on the full k mesh, in real
/// space: what defines the exchange operator.
#[derive(Debug, Clone)]
pub struct Occupied {
    /// `[spin][source]`.
    spins: Vec<Vec<Source>>,
    /// Number of points of the full mesh.
    points: usize,
}

/// `u(r_j) = Σ_G c_G exp(iG·r_j)` on the grid.
fn periodic_part(
    ctx: &Ctx,
    grid: &DenseGrid,
    indices: &[usize],
    coefficients: &[Complex],
) -> Result<Vec<Complex>> {
    let mut field = vec![[0.0, 0.0]; grid.len()];
    for (c, &index) in coefficients.iter().zip(indices) {
        field[index] = c.to_pair();
    }
    let scale = grid.len() as f64;
    Ok(grid
        .transform(ctx, &field, Direction::Inverse)?
        .into_iter()
        .map(|z| Complex::from_pair(z).scale(scale))
        .collect())
}

impl Occupied {
    /// Collect the occupied states of a reduced mesh: `points` are the
    /// reduced k points with their weights (summing to one), `blocks` their
    /// bases, `vectors[k][spin][band]` the band coefficients and
    /// `occupations[k][spin][band]` the occupation of each state in `[0, 1]`
    /// (without the spin degeneracy). A point that is not its own
    /// time-reversal partner contributes itself and its partner, each with
    /// half its weight.
    ///
    /// # Errors
    /// Refuses mismatched shapes, a nonuniform full mesh (the truncated
    /// kernel is defined for the supercell of a uniform mesh), memory
    /// exhaustion and cancellation.
    #[allow(clippy::too_many_lines)] // Shape checks, the unfolded mesh and the sources, in order.
    pub fn new(
        ctx: &Ctx,
        grid: &DenseGrid,
        points: &[([f64; 3], f64)],
        blocks: &[KBlock],
        vectors: &[Vec<Vec<Vec<Complex>>>],
        occupations: &[Vec<Vec<f64>>],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let spins = vectors.first().map_or(0, Vec::len);
        let shaped = !points.is_empty()
            && blocks.len() == points.len()
            && vectors.len() == points.len()
            && occupations.len() == points.len()
            && (spins == 1 || spins == 2)
            && vectors.iter().zip(occupations).all(|(v, f)| {
                v.len() == spins
                    && f.len() == spins
                    && v.iter()
                        .zip(f)
                        .all(|(bands, filled)| bands.len() == filled.len())
            });
        if !shaped {
            return Err(invalid(
                "pw.exchange",
                "need one block, one band set per spin and one occupation per band at every k point",
            ));
        }
        // Full-mesh sources first as (reduced point, conjugated, weight).
        let mut layout = Vec::new();
        for (index, (_, weight)) in points.iter().enumerate() {
            let k = blocks[index].sphere().k();
            let own_partner = k.iter().all(|x| {
                let twice = 2.0 * x;
                (twice - twice.round()).abs() < 1e-9
            });
            if own_partner {
                layout.push((index, false, *weight));
            } else {
                layout.push((index, false, 0.5 * weight));
                layout.push((index, true, 0.5 * weight));
            }
        }
        let count = layout.len();
        let uniform = 1.0 / count as f64;
        if layout
            .iter()
            .any(|&(_, _, w)| (w - uniform).abs() > 1e-9 * uniform.max(1e-300))
        {
            return Err(unsupported(
                "exact exchange on a k-point set that does not unfold to a uniform mesh",
                "the truncated Coulomb kernel is defined for the supercell of a uniform mesh; use the regular mesh of scf::run with time-reversal reduction",
            ));
        }
        let occupied_states: usize = layout
            .iter()
            .map(|&(k, _, _)| {
                occupations[k]
                    .iter()
                    .flatten()
                    .filter(|f| f.abs() > OCCUPATION_FLOOR)
                    .count()
            })
            .sum();
        ctx.memory()
            .check(occupied_states as u64 * grid.len() as u64 * 16 * 2)?;
        let mut out = vec![Vec::with_capacity(count); spins];
        for (s, channel) in out.iter_mut().enumerate() {
            let built: Vec<Source> = layout
                .par_iter()
                .map(|&(index, conjugate, weight)| {
                    ctx.check_cancelled()?;
                    let sphere = blocks[index].sphere();
                    let mut bands = Vec::new();
                    for (c, &f) in vectors[index][s].iter().zip(&occupations[index][s]) {
                        if f.abs() <= OCCUPATION_FLOOR {
                            continue;
                        }
                        if c.len() != sphere.len() {
                            return Err(invalid(
                                "pw.exchange",
                                "a band must have one coefficient per plane wave",
                            ));
                        }
                        let u = periodic_part(ctx, grid, sphere.grid_index(), c)?;
                        if conjugate {
                            bands.push((
                                weight * f,
                                c.iter().map(|z| z.conj()).collect(),
                                u.into_iter().map(Complex::conj).collect(),
                            ));
                        } else {
                            bands.push((weight * f, c.clone(), u));
                        }
                    }
                    let (k, modes) = if conjugate {
                        (
                            sphere.k().map(|x| -x),
                            sphere.modes().iter().map(|n| n.map(|x| -x)).collect(),
                        )
                    } else {
                        (sphere.k(), sphere.modes().to_vec())
                    };
                    Ok(Source { k, modes, bands })
                })
                .collect::<Result<_>>()?;
            *channel = built;
        }
        Ok(Self {
            spins: out,
            points: count,
        })
    }

    /// The occupied states of a ground state, on its mesh and with its
    /// occupations.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn from_ground(ctx: &Ctx, ground: &Ground) -> Result<Self> {
        let points: Vec<([f64; 3], f64)> = ground
            .kpoints
            .iter()
            .map(|k| (k.fractional, k.weight))
            .collect();
        let occupations: Vec<Vec<Vec<f64>>> = ground
            .kpoints
            .iter()
            .map(|k| k.occupations.clone())
            .collect();
        Self::new(
            ctx,
            &ground.system.grid,
            &points,
            &ground.blocks,
            &ground.vectors,
            &occupations,
        )
    }

    /// Number of points of the full mesh.
    #[must_use]
    pub fn points(&self) -> usize {
        self.points
    }

    /// Number of spin channels.
    #[must_use]
    pub fn spins(&self) -> usize {
        self.spins.len()
    }
}

/// The exchange operator of a set of occupied states with one kernel, at
/// full strength (the caller scales it by the hybrid's fraction).
#[derive(Debug, Clone)]
pub struct Exchange {
    kernel: Kernel,
    occupied: Occupied,
}

impl Exchange {
    /// Pair a kernel with the states that define the operator.
    #[must_use]
    pub fn new(kernel: Kernel, occupied: Occupied) -> Self {
        Self { kernel, occupied }
    }

    /// The kernel.
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The occupied states.
    #[must_use]
    pub fn occupied(&self) -> &Occupied {
        &self.occupied
    }

    /// The kernel on the grid for every source of spin `spin`, for target
    /// states at the folded k point `k`. [`Self::apply_with`] takes them, so
    /// a caller that applies the operator at one k point many times computes
    /// them once.
    ///
    /// # Errors
    /// Refuses a spin channel the states do not have.
    pub fn kernels(
        &self,
        grid: &DenseGrid,
        cell: &Cell,
        spin: usize,
        k: [f64; 3],
    ) -> Result<Vec<Vec<f64>>> {
        let sources = self.channel(spin)?;
        Ok(sources
            .par_iter()
            .map(|source| {
                let d: [f64; 3] = std::array::from_fn(|a| k[a] - source.k[a]);
                self.kernel.on_grid(grid, cell, d)
            })
            .collect())
    }

    fn channel(&self, spin: usize) -> Result<&[Source]> {
        self.occupied
            .spins
            .get(spin)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("pw.exchange", "no occupied states for this spin channel"))
    }

    /// `V_x` applied to `bands` of spin `spin` in the basis of `block`.
    ///
    /// # Errors
    /// As [`Self::apply_with`].
    pub fn apply(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        cell: &Cell,
        spin: usize,
        block: &KBlock,
        bands: &[Vec<Complex>],
    ) -> Result<Vec<Vec<Complex>>> {
        let kernels = self.kernels(grid, cell, spin, block.sphere().k())?;
        self.apply_with(ctx, grid, cell, spin, block, &kernels, bands)
    }

    /// As [`Self::apply`], with the kernels of [`Self::kernels`] for the
    /// block's k point. Bands are processed independently and returned in
    /// order; each sums its sources serially, so the result does not depend
    /// on the thread count.
    ///
    /// # Errors
    /// Refuses a spin channel the states do not have, kernels or bands of the
    /// wrong shape, memory exhaustion and cancellation.
    #[allow(clippy::too_many_arguments)] // The geometry, the target block and its precomputed kernels.
    pub fn apply_with(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        cell: &Cell,
        spin: usize,
        block: &KBlock,
        kernels: &[Vec<f64>],
        bands: &[Vec<Complex>],
    ) -> Result<Vec<Vec<Complex>>> {
        ctx.check_cancelled()?;
        let sources = self.channel(spin)?;
        if kernels.len() != sources.len() || kernels.iter().any(|k| k.len() != grid.len()) {
            return Err(invalid(
                "pw.exchange",
                "need one kernel on the grid per source k point",
            ));
        }
        let sphere = block.sphere();
        if bands.iter().any(|b| b.len() != sphere.len()) {
            return Err(invalid(
                "pw.bands",
                "a band must have one coefficient per plane wave",
            ));
        }
        let n = grid.len();
        let prefactor = -1.0 / (cell.volume() * n as f64);
        bands
            .par_iter()
            .map(|band| {
                let target = periodic_part(ctx, grid, sphere.grid_index(), band)?;
                let mut total = vec![Complex::ZERO; n];
                let mut pair = vec![[0.0, 0.0]; n];
                for (source, kernel) in sources.iter().zip(kernels) {
                    ctx.check_cancelled()?;
                    for (weight, _, u) in &source.bands {
                        for ((p, a), b) in pair.iter_mut().zip(u).zip(&target) {
                            *p = (a.conj() * *b).to_pair();
                        }
                        let mut transformed = grid.transform(ctx, &pair, Direction::Forward)?;
                        for (z, &v) in transformed.iter_mut().zip(kernel) {
                            z[0] *= v;
                            z[1] *= v;
                        }
                        let potential = grid.transform(ctx, &transformed, Direction::Inverse)?;
                        for ((t, a), phi) in total.iter_mut().zip(u).zip(&potential) {
                            *t += (*a * Complex::from_pair(*phi)).scale(*weight);
                        }
                    }
                }
                let pairs: Vec<[f64; 2]> = total.iter().map(|z| z.to_pair()).collect();
                let back = grid.transform_kept(ctx, &pairs, Direction::Forward, sphere.keep())?;
                Ok(sphere
                    .grid_index()
                    .iter()
                    .map(|&index| Complex::from_pair(back[index]).scale(prefactor))
                    .collect())
            })
            .collect()
    }

    /// The exchange energy at full strength, `½ Σ_nk w_k f_nk ⟨ψ_nk|V_x|ψ_nk⟩`
    /// (with the spin degeneracy of an unpolarised state), of the occupied
    /// bands of `ground` in this operator: the Hartree–Fock exchange energy
    /// of those bands when the operator is built from them. A hybrid's
    /// exact-exchange energy is its fraction times this.
    ///
    /// # Errors
    /// Refuses a ground state with more spin channels than the operator has;
    /// propagates [`Self::apply`].
    pub fn energy(&self, ctx: &Ctx, ground: &Ground) -> Result<f64> {
        let system = &ground.system;
        let mut total = 0.0;
        for (k, block) in ground.blocks.iter().enumerate() {
            for (s, bands) in ground.vectors[k].iter().enumerate() {
                let weights = &ground.weights[k][s];
                let (occupied, kept): (Vec<Vec<Complex>>, Vec<f64>) = bands
                    .iter()
                    .zip(weights)
                    .filter(|(_, w)| **w != 0.0)
                    .map(|(b, w)| (b.clone(), *w))
                    .unzip();
                if occupied.is_empty() {
                    continue;
                }
                let images = self.apply(ctx, &system.grid, &system.cell, s, block, &occupied)?;
                total += expectation(&occupied, &images, &kept);
            }
        }
        Ok(0.5 * total)
    }

    /// The strain derivative `(1/Ω) ∂E_x/∂ε_αβ` of the exchange energy at
    /// full strength of the occupied bands of `ground` in this operator
    /// ([`Self::energy`]), at fixed plane-wave coefficients and a fixed set
    /// of integer plane waves, in Hartree/Bohr³; a hybrid's exact-exchange
    /// stress is its fraction times this. The derivation, including the
    /// truncation radius's dependence on the volume, is in the module
    /// documentation ("Strain").
    ///
    /// Each occupied band of the reduced mesh is one task: its pair densities
    /// with every source are transformed once and their power spectra summed
    /// against the kernel's strain derivatives serially, and the tasks are
    /// folded in index order, so the result does not depend on the thread
    /// count.
    ///
    /// # Errors
    /// Refuses a ground state with more spin channels than the operator has;
    /// propagates memory exhaustion, transform errors and cancellation.
    pub fn stress(&self, ctx: &Ctx, ground: &Ground) -> Result<[[f64; 3]; 3]> {
        let system = &ground.system;
        self.strain_derivative(
            ctx,
            &system.grid,
            &system.cell,
            &ground.blocks,
            &ground.vectors,
            &ground.weights,
        )
    }

    /// [`Self::stress`] of the bands `vectors[k][spin][band]` in `blocks`
    /// with target weights `weights[k][spin][band]` (k weight, spin
    /// degeneracy and occupation; zero skips the band).
    #[allow(clippy::too_many_lines)] // Geometry per source, one task per band, the fold and the formula.
    fn strain_derivative(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        cell: &Cell,
        blocks: &[KBlock],
        vectors: &[Vec<Vec<Vec<Complex>>>],
        weights: &[Vec<Vec<f64>>],
    ) -> Result<[[f64; 3]; 3]> {
        ctx.check_cancelled()?;
        let n = grid.len();
        let dims = grid.dims().map(|d| d as f64);
        let radius = match self.kernel {
            Kernel::Truncated { radius } => radius,
            Kernel::Screened { .. } => 0.0,
        };
        // Σ W w Σ_K |P|² v, Σ W w Σ_K |P|² (−2 ∂v/∂K²) K_α K_β and
        // Σ W w Σ_K |P|² ∂v/∂R_c over targets (W) and sources (w).
        let mut power = 0.0;
        let mut stretch = [[0.0; 3]; 3];
        let mut swell = 0.0;
        for (k, block) in blocks.iter().enumerate() {
            for (s, bands) in vectors[k].iter().enumerate() {
                let sources = self.channel(s)?;
                let occupied: Vec<(f64, &Vec<Complex>)> = bands
                    .iter()
                    .zip(&weights[k][s])
                    .filter(|(_, w)| **w != 0.0)
                    .map(|(b, w)| (*w, b))
                    .collect();
                if occupied.is_empty() {
                    continue;
                }
                ctx.memory()
                    .check(sources.len() as u64 * n as u64 * 8 * 6)?;
                // Per source, at every grid point: the minimum-image
                // wavevector, v, ∂v/∂K² and ∂v/∂R_c.
                let target = block.sphere().k();
                let geometry: Vec<Vec<([f64; 3], f64, f64, f64)>> = sources
                    .par_iter()
                    .map(|source| {
                        let d: [f64; 3] = std::array::from_fn(|a| target[a] - source.k[a]);
                        grid.frequency()
                            .iter()
                            .map(|frequency| {
                                let g = minimum_image(cell, dims, *frequency, d);
                                let g2 = dot(g, g);
                                (
                                    g,
                                    self.kernel.value(g2),
                                    self.kernel.slope(g2),
                                    self.kernel.radius_slope(g2),
                                )
                            })
                            .collect()
                    })
                    .collect();
                let sphere = block.sphere();
                let parts: Vec<(f64, [[f64; 3]; 3], f64)> = occupied
                    .par_iter()
                    .map(|&(weight, band)| {
                        if band.len() != sphere.len() {
                            return Err(invalid(
                                "pw.bands",
                                "a band must have one coefficient per plane wave",
                            ));
                        }
                        let u = periodic_part(ctx, grid, sphere.grid_index(), band)?;
                        let mut pair = vec![[0.0, 0.0]; n];
                        let (mut p, mut t, mut r) = (0.0, [[0.0; 3]; 3], 0.0);
                        for (source, points) in sources.iter().zip(&geometry) {
                            ctx.check_cancelled()?;
                            for (w, _, u_m) in &source.bands {
                                for ((z, a), b) in pair.iter_mut().zip(u_m).zip(&u) {
                                    *z = (a.conj() * *b).to_pair();
                                }
                                let spectrum = grid.transform(ctx, &pair, Direction::Forward)?;
                                let (mut sp, mut st, mut sr) = (0.0, [[0.0; 3]; 3], 0.0);
                                for (z, (g, value, slope, radial)) in spectrum.iter().zip(points) {
                                    let square = z[0] * z[0] + z[1] * z[1];
                                    sp += square * value;
                                    sr += square * radial;
                                    let c = -2.0 * square * slope;
                                    for a in 0..3 {
                                        for b in a..3 {
                                            st[a][b] += c * g[a] * g[b];
                                        }
                                    }
                                }
                                p += w * sp;
                                r += w * sr;
                                for a in 0..3 {
                                    for b in a..3 {
                                        t[a][b] += w * st[a][b];
                                    }
                                }
                            }
                        }
                        for x in t.iter_mut().flatten() {
                            *x *= weight;
                        }
                        Ok((weight * p, t, weight * r))
                    })
                    .collect::<Result<_>>()?;
                for (p, t, r) in &parts {
                    power += p;
                    swell += r;
                    for a in 0..3 {
                        for b in a..3 {
                            stretch[a][b] += t[a][b];
                        }
                    }
                }
            }
        }
        // E_x = −power/(2ΩN²); ∂E_x/∂ε_αβ = −δ_αβ E_x − (stretch_αβ + δ_αβ (R_c/3) swell)/(2ΩN²).
        let volume = cell.volume();
        let scale = 1.0 / (2.0 * volume * volume * (n as f64) * (n as f64));
        let mut out = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                let mut value = -stretch[a][b];
                if a == b {
                    value += power - radius / 3.0 * swell;
                }
                out[a][b] = scale * value;
                out[b][a] = out[a][b];
            }
        }
        Ok(out)
    }

    /// `⟨k+G|V_x|k+G'⟩` of spin `spin` as an explicit matrix, summed over
    /// plane waves without any transform:
    /// `−(1/Ω) Σ_q w_q Σ_m f_mq Σ_G'' c_m(G'') c*_m(G'' + G' − G) v(|k + G − q − G''|)`.
    /// It exists so the transform path has something to be checked against.
    ///
    /// # Errors
    /// Refuses more than [`DENSE_CEILING`] plane waves, a spin channel the
    /// states do not have, memory exhaustion and cancellation.
    pub fn dense(
        &self,
        ctx: &Ctx,
        cell: &Cell,
        spin: usize,
        block: &KBlock,
    ) -> Result<Matrix<Complex>> {
        let sources = self.channel(spin)?;
        let sphere = block.sphere();
        let size = sphere.len();
        if size > DENSE_CEILING {
            return Err(unsupported(
                format!("an explicit exchange matrix over {size} plane waves"),
                "the dense reference stops at 400 plane waves; use Exchange::apply",
            ));
        }
        let k = sphere.k();
        let mut matrix = Matrix::<Complex>::zeros_budgeted(ctx, size, size)?;
        let scale = -1.0 / cell.volume();
        for source in sources {
            ctx.check_cancelled()?;
            let lookup: HashMap<[i32; 3], usize> = source
                .modes
                .iter()
                .enumerate()
                .map(|(i, n)| (*n, i))
                .collect();
            for (weight, c, _) in &source.bands {
                for i in 0..size {
                    let g = sphere.modes()[i];
                    for j in 0..size {
                        let h = sphere.modes()[j];
                        let mut value = Complex::ZERO;
                        for (other, mode) in source.modes.iter().enumerate() {
                            let partner = [
                                mode[0] + h[0] - g[0],
                                mode[1] + h[1] - g[1],
                                mode[2] + h[2] - g[2],
                            ];
                            let Some(&p) = lookup.get(&partner) else {
                                continue;
                            };
                            let wave: [f64; 3] = std::array::from_fn(|a| {
                                k[a] + f64::from(g[a]) - source.k[a] - f64::from(mode[a])
                            });
                            let q = cell.reciprocal(wave);
                            value += (c[other] * c[p].conj()).scale(self.kernel.value(dot(q, q)));
                        }
                        let entry = matrix.get(i, j) + value.scale(scale * weight);
                        matrix.set(i, j, entry);
                    }
                }
            }
        }
        Ok(matrix)
    }
}

/// `Σ_n weights_n Re⟨ψ_n|image_n⟩`: twice the exchange energy when the
/// images are `V_x ψ` and the weights carry the k weight, the spin
/// degeneracy and the occupation.
#[must_use]
pub fn expectation(bands: &[Vec<Complex>], images: &[Vec<Complex>], weights: &[f64]) -> f64 {
    let mut total = 0.0;
    for ((band, image), &w) in bands.iter().zip(images).zip(weights) {
        if w != 0.0 {
            total += w * inner(band, image).re;
        }
    }
    total
}

/// The adaptively compressed exchange operator of one k point and spin.
#[derive(Debug, Clone)]
pub struct Ace {
    /// The projection vectors `ξ_j` on the sphere.
    projectors: Vec<Vec<Complex>>,
}

impl Ace {
    /// Compress `V_x` on the span of `bands`, given `images = V_x bands`.
    ///
    /// # Errors
    /// Refuses mismatched shapes and a matrix `−Φ† W` that is not positive
    /// definite (linearly dependent bands, or a kernel or occupations that
    /// make the operator indefinite).
    pub fn build(bands: &[Vec<Complex>], images: &[Vec<Complex>]) -> Result<Self> {
        let rank = bands.len();
        let size = bands.first().map_or(0, Vec::len);
        if rank == 0 || images.len() != rank || bands.iter().chain(images).any(|v| v.len() != size)
        {
            return Err(invalid(
                "pw.exchange",
                "need one image per band, all of one length",
            ));
        }
        // A = −(M + M†)/2, Hermitian positive definite.
        let mut a = vec![Complex::ZERO; rank * rank];
        for i in 0..rank {
            for j in 0..=i {
                let m = inner(&bands[i], &images[j]);
                let mt = inner(&bands[j], &images[i]).conj();
                let value = (m + mt).scale(-0.5);
                if i == j {
                    a[i * rank + i] = Complex::real(value.re);
                } else {
                    a[i * rank + j] = value;
                    a[j * rank + i] = value.conj();
                }
            }
        }
        let lower = cholesky(&a, rank)?;
        // ξ L† = W, solved column by column: ξ_j = (W_j − Σ_{i<j} ξ_i conj(L_ji)) / L_jj.
        let mut projectors: Vec<Vec<Complex>> = Vec::with_capacity(rank);
        for j in 0..rank {
            let mut column = images[j].clone();
            for (i, xi) in projectors.iter().enumerate() {
                let factor = -lower[j * rank + i].conj();
                for (c, x) in column.iter_mut().zip(xi) {
                    *c += *x * factor;
                }
            }
            let pivot = 1.0 / lower[j * rank + j].re;
            for c in &mut column {
                *c = c.scale(pivot);
            }
            projectors.push(column);
        }
        Ok(Self { projectors })
    }

    /// The rank of the operator: the number of bands it was built from.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.projectors.len()
    }

    /// `V_ACE v = −Σ_j ξ_j ⟨ξ_j|v⟩` for each vector, in order.
    #[must_use]
    pub fn apply(&self, vectors: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
        vectors
            .par_iter()
            .map(|v| {
                let mut out = vec![Complex::ZERO; v.len()];
                for xi in &self.projectors {
                    let weight = -inner(xi, v);
                    for (o, x) in out.iter_mut().zip(xi) {
                        *o += *x * weight;
                    }
                }
                out
            })
            .collect()
    }
}

/// Lower Cholesky factor of a Hermitian positive definite row-major matrix.
fn cholesky(a: &[Complex], n: usize) -> Result<Vec<Complex>> {
    let mut l = vec![Complex::ZERO; n * n];
    let largest = (0..n).map(|i| a[i * n + i].re).fold(0.0_f64, f64::max);
    for j in 0..n {
        let mut diagonal = a[j * n + j].re;
        for k in 0..j {
            diagonal -= l[j * n + k].norm_sqr();
        }
        if !(diagonal > 1e-14 * largest && diagonal.is_finite()) {
            return Err(QError::Numeric {
                operation: "qemicore_pw::exchange::Ace::build".into(),
                message: "the exchange matrix of the bands is not negative definite: the bands are linearly dependent or the operator is indefinite".into(),
            });
        }
        let pivot = diagonal.sqrt();
        l[j * n + j] = Complex::real(pivot);
        for i in j + 1..n {
            let mut value = a[i * n + j];
            for k in 0..j {
                value += -(l[i * n + k] * l[j * n + k].conj());
            }
            l[i * n + j] = value.scale(1.0 / pivot);
        }
    }
    Ok(l)
}

/// How the cycle applies exact exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Application {
    /// Adaptively compressed exchange, rebuilt once per outer cycle.
    Ace,
    /// The full operator in every Hamiltonian application: the reference
    /// ACE is checked against, at many times the cost.
    Full,
}

/// Controls of the outer (exchange) cycle of a hybrid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// How the operator is applied inside the density cycle.
    pub application: Application,
    /// The outer cycle stops when the exact-exchange energy changes by less
    /// than this between outer cycles and the inner energy differs from the
    /// hybrid energy of the same orbitals by less than this, in Hartree.
    pub tolerance: f64,
    /// Largest number of outer cycles (operator rebuilds).
    pub max_cycles: u32,
}

impl Default for Controls {
    /// ACE, `1e-7` Hartree and twenty-five outer cycles.
    fn default() -> Self {
        Self {
            application: Application::Ace,
            tolerance: 1e-7,
            max_cycles: 25,
        }
    }
}

/// One outer cycle of a hybrid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cycle {
    /// Exact-exchange energy `½ α Σ w ⟨ψ|V_x[Ψ]|ψ⟩` of this cycle's orbitals, in Hartree.
    pub exchange_energy: f64,
    /// Hybrid total energy of this cycle's orbitals and density, in Hartree.
    pub energy: f64,
    /// Inner energy (operator of the previous orbitals) minus the hybrid
    /// energy of the same state, in Hartree; infinite for the first cycle,
    /// which had no exchange operator.
    pub error: f64,
    /// Density cycles of the inner loop.
    pub inner_cycles: usize,
}

/// How a hybrid ground state was reached.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Fraction of exact exchange.
    pub fraction: f64,
    /// The kernel.
    pub kernel: Kernel,
    /// How the operator was applied.
    pub application: Application,
    /// Every outer cycle, the first (without exact exchange) included.
    pub cycles: Vec<Cycle>,
}

/// The exact-exchange term a density cycle holds fixed: `α V_x[Φ]`, as ACE
/// per `(k, spin)` or as the full operator.
pub(crate) enum Fock {
    Ace {
        fraction: f64,
        /// `[k][spin]`.
        operators: Vec<Vec<Ace>>,
        reference: f64,
    },
    Full {
        fraction: f64,
        exchange: Box<Exchange>,
        /// `[k][spin]` kernels on the grid.
        kernels: Vec<Vec<Vec<Vec<f64>>>>,
        reference: f64,
    },
}

impl Fock {
    /// `E_x[Φ] = ½ α Σ w ⟨φ|V_x[Φ]|φ⟩`, the exchange energy of the orbitals
    /// that define the operator.
    pub(crate) fn reference(&self) -> f64 {
        match self {
            Self::Ace { reference, .. } | Self::Full { reference, .. } => *reference,
        }
    }

    /// `α V` applied to `vectors` at reduced k point `k`, spin `spin`.
    #[allow(clippy::too_many_arguments)] // The geometry and the target.
    pub(crate) fn apply(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        cell: &Cell,
        k: usize,
        spin: usize,
        block: &KBlock,
        vectors: &[Vec<Complex>],
    ) -> Result<Vec<Vec<Complex>>> {
        let (fraction, images) = match self {
            Self::Ace {
                fraction,
                operators,
                ..
            } => (*fraction, operators[k][spin].apply(vectors)),
            Self::Full {
                fraction,
                exchange,
                kernels,
                ..
            } => (
                *fraction,
                exchange.apply_with(ctx, grid, cell, spin, block, &kernels[k][spin], vectors)?,
            ),
        };
        Ok(images
            .into_iter()
            .map(|v| v.into_iter().map(|z| z.scale(fraction)).collect())
            .collect())
    }
}

/// The Hartree–Fock exchange energy `½ Σ_nk w_k f_nk ⟨ψ_nk|V_x|ψ_nk⟩` of the
/// occupied bands of `ground`, in Hartree, with the operator they define
/// and the Spencer–Alavi kernel of its mesh: the exact-exchange energy of
/// a semilocal ground state, evaluated once and not self-consistently. A
/// hybrid ground state reports its own in [`crate::scf::Energies`].
///
/// # Errors
/// As [`Occupied::from_ground`] and [`Exchange::apply`].
pub fn run(ctx: &Ctx, ground: &Ground) -> Result<f64> {
    ctx.check_cancelled()?;
    let occupied = Occupied::from_ground(ctx, ground)?;
    let kernel = Kernel::spencer_alavi(&ground.system.cell, occupied.points())?;
    Exchange::new(kernel, occupied).energy(ctx, ground)
}

/// Refuse a stage that rebuilds or differentiates the Hamiltonian of a
/// hybrid ground state without its exact exchange.
pub(crate) fn require_semilocal(ground: &Ground, what: &str) -> Result<()> {
    if ground.exchange.is_some() {
        return Err(unsupported(
            format!("{what} of a hybrid ground state"),
            "the exact-exchange operator, and its response to the perturbation, are not part of this stage; it would return the semilocal answer",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
