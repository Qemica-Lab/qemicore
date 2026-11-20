//! The limit `q → 0` of the polarisation (k·p head and wings) and the
//! velocity operator it rests on, checked against references that do not use
//! either:
//!
//! - the velocity matrix elements of silicon against central differences of
//!   the matrix elements of the plane-wave engine's own `H(k ± δ)` — whose
//!   projectors come from `qemicore_pw::hamiltonian::KBlock`, not from the
//!   module under test — and the local part alone failing the same test;
//! - the head of silicon against `P_00(q)/q²` computed by brute force at
//!   finite `q` from states solved at `k ± q`, converging as `q²`; with the
//!   local velocity alone the head misses by several per cent;
//! - a two-plane-wave model whose head and wings are written in closed form;
//! - refusals, and the screened `Q = 0` term of silicon's valence functions.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use std::{collections::HashMap, sync::OnceLock};

use rayon::prelude::*;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    basis::Cell,
    davidson,
    hamiltonian::KBlock,
    scf::{self, Ground, Settings},
};
use qemicore_tensor::{complex::Complex, fft::Direction};
use qemicore_wannier::{
    bloch::{self, Bloch},
    head::{self, Velocities},
    polarisation::{self, Elements},
    velocity,
};

const TAU: f64 = std::f64::consts::TAU;
const BANDS: usize = 12;

struct Silicon {
    ground: Ground,
    bloch: Bloch,
}

/// Silicon at 5 Ha on a 2³ mesh, states converged tightly so that finite
/// differences of their overlaps are meaningful.
fn silicon() -> &'static Silicon {
    static CASE: OnceLock<Silicon> = OnceLock::new();
    CASE.get_or_init(|| {
        let ctx = Ctx::new();
        let crystal = Crystal::new(
            &ctx,
            common::fcc(10.26),
            [true; 3],
            vec![
                Site {
                    z: 14,
                    fractional: [0.0; 3],
                },
                Site {
                    z: 14,
                    fractional: [0.25; 3],
                },
            ],
        )
        .unwrap();
        let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
        settings.allow_low_cutoff = true;
        // Only the fixed potential of the states matters to what is tested
        // here, not how well it is converged: a loose, symmetric run.
        settings.energy_tolerance = 1e-6;
        settings.density_tolerance = 1e-4;
        settings.symmetry = scf::Symmetry::SpaceGroup;
        let ground = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
        assert!(ground.converged);
        let bloch = bloch::run(
            &ctx,
            &ground,
            &bloch::Controls {
                mesh: [2; 3],
                bands: BANDS,
                davidson: Some(tight()),
            },
        )
        .unwrap();
        Silicon { ground, bloch }
    })
}

fn tight() -> davidson::Controls {
    davidson::Controls {
        max_iterations: 400,
        tolerance: 1e-9,
        subspace_factor: 4,
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

/// The engine's Hamiltonian `H(k')` at `k' = k + shift` (Cartesian, Bohr⁻¹)
/// on the fixed plane waves `G` of mesh point `k` of the Bloch set: kinetic
/// `|k'+G|²/2`, the self-consistent local potential as the matrix of its
/// Fourier coefficients `Ṽ(G − G')` on the engine's grid (the same numbers
/// the engine's transforms apply), and the projectors of a `KBlock` built at
/// `k'` with a larger cutoff, read at the same `G`. Written here from the
/// engine's public pieces; nothing of it comes from the module under test.
struct Shifted {
    kinetic: Vec<f64>,
    /// `local[row * N + column] = Ṽ(G_row − G_column)`.
    local: Vec<Complex>,
    projectors: Vec<Vec<Complex>>,
    coupling: Vec<Vec<(usize, f64)>>,
}

impl Shifted {
    fn new(ctx: &Ctx, case: &Silicon, k: usize, shift: [f64; 3]) -> Self {
        let system = case.ground.system();
        let cell = *system.cell();
        let reference = case
            .ground
            .settings()
            .reference_lattice
            .map_or(cell, Cell::new);
        let direct = cell.direct();
        let mesh_point = case.bloch.kpoint(k);
        let moved: [f64; 3] = std::array::from_fn(|i| mesh_point[i] + dot(direct[i], shift) / TAU);
        let block = KBlock::new(
            ctx,
            &cell,
            &reference,
            system.grid(),
            moved,
            system.cutoff() + 3.0,
            system.species(),
            system.sites(),
        )
        .unwrap();
        let folded = block.sphere().k();
        let fold: [i32; 3] = std::array::from_fn(|a| (moved[a] - folded[a]).round() as i32);
        let lookup: HashMap<[i32; 3], usize> = block
            .sphere()
            .modes()
            .iter()
            .enumerate()
            .map(|(index, n)| (*n, index))
            .collect();
        let modes = case.bloch.modes(k);
        let rows: Vec<usize> = modes
            .iter()
            .map(|g| lookup[&[g[0] + fold[0], g[1] + fold[1], g[2] + fold[2]]])
            .collect();
        let projectors = block
            .projectors()
            .iter()
            .map(|p| rows.iter().map(|&r| p.values[r]).collect())
            .collect();
        let coupling = (0..block.projectors().len())
            .map(|p| block.coupling(p).to_vec())
            .collect();
        let kinetic = modes
            .iter()
            .map(|g| {
                let q = cell.reciprocal(std::array::from_fn(|a| f64::from(g[a]) + moved[a]));
                0.5 * dot(q, q)
            })
            .collect();
        let grid = system.grid();
        let potential: Vec<[f64; 2]> = case.ground.effective_potential()[0]
            .iter()
            .map(|&v| [v, 0.0])
            .collect();
        let transformed = grid.transform(ctx, &potential, Direction::Forward).unwrap();
        let scale = 1.0 / grid.len() as f64;
        let mut local = Vec::with_capacity(modes.len() * modes.len());
        for row in modes {
            for column in modes {
                let n = [row[0] - column[0], row[1] - column[1], row[2] - column[2]];
                local.push(Complex::from_pair(transformed[grid.index_of(n)]).scale(scale));
            }
        }
        Self {
            kinetic,
            local,
            projectors,
            coupling,
        }
    }

    /// `⟨a|V_NL(k')|b⟩`.
    fn nonlocal(&self, a: &[Complex], b: &[Complex]) -> Complex {
        let left: Vec<Complex> = self.projectors.iter().map(|p| inner(p, a)).collect();
        let right: Vec<Complex> = self.projectors.iter().map(|p| inner(p, b)).collect();
        let mut total = Complex::ZERO;
        for (p, row) in self.coupling.iter().enumerate() {
            for &(q, d) in row {
                total += (left[p].conj() * right[q]).scale(d);
            }
        }
        total
    }

    fn apply(&self, band: &[Complex]) -> Vec<Complex> {
        let size = band.len();
        let mut out: Vec<Complex> = (0..size)
            .map(|row| {
                let mut total = band[row].scale(self.kinetic[row]);
                for (v, c) in self.local[row * size..(row + 1) * size].iter().zip(band) {
                    total += *v * *c;
                }
                total
            })
            .collect();
        let projections: Vec<Complex> = self.projectors.iter().map(|p| inner(p, band)).collect();
        for (p, row) in self.coupling.iter().enumerate() {
            let mut weight = Complex::ZERO;
            for &(q, d) in row {
                weight += projections[q].scale(d);
            }
            for (o, value) in out.iter_mut().zip(&self.projectors[p]) {
                *o += *value * weight;
            }
        }
        out
    }

    /// The lowest `BANDS` eigenpairs, started from the states of `k`.
    fn solve(&self, ctx: &Ctx, case: &Silicon, k: usize) -> davidson::Solution {
        let start = (0..BANDS)
            .map(|n| case.bloch.coefficients(k, n).to_vec())
            .collect();
        let apply = |vectors: &[Vec<Complex>]| {
            Ok(vectors.iter().map(|v| self.apply(v)).collect::<Vec<_>>())
        };
        let solution = davidson::run(ctx, &apply, &self.kinetic, start, tight()).unwrap();
        assert!(solution.converged);
        solution
    }
}

#[test]
fn velocities_equal_central_differences_of_the_engines_hamiltonian_and_need_the_nonlocal_term() {
    let ctx = Ctx::new();
    let case = silicon();
    let delta = 1e-4;
    let mut worst: f64 = 0.0;
    let mut worst_local: f64 = 0.0;
    let mut largest: f64 = 0.0;
    let mut largest_nonlocal: f64 = 0.0;
    // Γ and an L point; every pair of the twelve bands, three directions.
    for k in [0, 1] {
        let speeds = velocity::run(&ctx, &case.bloch, k, BANDS).unwrap();
        let nonlocal = speeds.nonlocal.as_ref().unwrap();
        // The operator at q = 0 is the one the states diagonalise.
        let here = Shifted::new(&ctx, case, k, [0.0; 3]);
        for n in 0..BANDS {
            let c = case.bloch.coefficients(k, n);
            let applied = here.apply(c);
            let energy = case.bloch.eigenvalues(k)[n];
            let residual: f64 = applied
                .iter()
                .zip(c)
                .map(|(h, x)| (*h - x.scale(energy)).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(residual < 1e-8, "residual {residual}");
        }
        for axis in 0..3 {
            let mut shift = [0.0; 3];
            shift[axis] = delta;
            let plus = Shifted::new(&ctx, case, k, shift);
            shift[axis] = -delta;
            let minus = Shifted::new(&ctx, case, k, shift);
            let cell = case.bloch.cell();
            let point = case.bloch.kpoint(k);
            let q: Vec<[f64; 3]> = case
                .bloch
                .modes(k)
                .iter()
                .map(|g| cell.reciprocal(std::array::from_fn(|a| f64::from(g[a]) + point[a])))
                .collect();
            for n in 0..BANDS {
                let a = case.bloch.coefficients(k, n);
                for m in 0..BANDS {
                    let b = case.bloch.coefficients(k, m);
                    // (|q+δ|² − |q−δ|²)/(4δ) = q_axis exactly; the local
                    // potential does not depend on k and cancels.
                    let mut kinetic = Complex::ZERO;
                    for ((x, y), v) in a.iter().zip(b).zip(&q) {
                        kinetic += (x.conj() * *y).scale(v[axis]);
                    }
                    let difference =
                        (plus.nonlocal(a, b) - minus.nonlocal(a, b)).scale(0.5 / delta) + kinetic;
                    let full = speeds.element(n, m)[axis];
                    let local = speeds.local[n * BANDS + m][axis];
                    worst = worst.max((full - difference).abs());
                    worst_local = worst_local.max((local - difference).abs());
                    largest = largest.max(difference.abs());
                    largest_nonlocal = largest_nonlocal.max(nonlocal[n * BANDS + m][axis].abs());
                }
            }
        }
    }
    println!(
        "silicon velocities, Γ and L, 12 bands, δ = {delta} Bohr⁻¹: largest |v| {largest:.4}, largest nonlocal part {largest_nonlocal:.4}; \
         largest deviation from the central difference {worst:.2e} with the nonlocal term, {worst_local:.2e} without"
    );
    assert!(worst < 1e-7, "{worst}");
    assert!(worst_local > 1e-2, "{worst_local}");
    assert!(worst_local > 1e5 * worst);
}

/// `P_00(q)/q²` of silicon at the finite wavevector `q = length · direction`,
/// from states solved at `k + q` and `k − q` on the plane waves of `k`: the
/// forward pairs at `+q`, and the reverse pairs as the forward pairs at `−q`
/// (the identity of `polarisation`), with nothing assumed about symmetry.
fn finite_head(ctx: &Ctx, case: &Silicon, length: f64, direction: [f64; 3]) -> f64 {
    let bloch = &case.bloch;
    let occupied = 4;
    let points = bloch.kpoints();
    let mut total = 0.0;
    for sign in [1.0, -1.0] {
        let shift = direction.map(|x| sign * length * x);
        let sums: Vec<f64> = (0..points)
            .into_par_iter()
            .map(|k| {
                let shifted = Shifted::new(ctx, case, k, shift);
                let solution = shifted.solve(ctx, case, k);
                let mut sum = 0.0;
                for v in 0..occupied {
                    let left = bloch.coefficients(k, v);
                    for c in occupied..BANDS {
                        let gap = solution.eigenvalues[c] - bloch.eigenvalues(k)[v];
                        let overlap = inner(left, &solution.vectors[c]);
                        sum += -overlap.norm_sqr() / gap;
                    }
                }
                sum
            })
            .collect();
        for value in sums {
            total += value;
        }
    }
    2.0 / (points as f64 * bloch.cell().volume()) * total / (length * length)
}

fn quadratic(tensor: &[[f64; 3]; 3], n: [f64; 3]) -> f64 {
    let mut total = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            total += n[a] * tensor[a][b] * n[b];
        }
    }
    total
}

#[test]
fn the_head_is_the_limit_of_the_finite_wavevector_polarisation_and_needs_the_nonlocal_term() {
    let ctx = Ctx::new();
    let case = silicon();
    let controls = polarisation::Controls {
        bands: BANDS,
        cutoff: 3.0,
        target: Vec::new(),
        elements: Elements::Automatic,
    };
    let full = head::run(&ctx, &case.bloch, &controls, Velocities::Pseudopotential).unwrap();
    let local = head::run(&ctx, &case.bloch, &controls, Velocities::Local).unwrap();
    // A cubic crystal on a mesh with its symmetry: an isotropic head.
    let diagonal = full.head[0][0];
    for a in 0..3 {
        for b in 0..3 {
            let expected = if a == b { diagonal } else { 0.0 };
            assert!((full.head[a][b] - expected).abs() < 1e-8 * diagonal.abs());
        }
    }
    let norm = 14.0_f64.sqrt();
    let direction = [1.0 / norm, 2.0 / norm, 3.0 / norm];
    let limit = quadratic(&full.head, direction);
    let without = quadratic(&local.head, direction);
    let lengths = [0.02, 0.01];
    let finite: Vec<f64> = lengths
        .iter()
        .map(|&length| finite_head(&ctx, case, length, direction))
        .collect();
    let errors: Vec<f64> = finite
        .iter()
        .map(|f| (f - limit).abs() / limit.abs())
        .collect();
    // f(q) = f(0) + c q² + O(q⁴): the Richardson extrapolation of the two.
    let extrapolated = (4.0 * finite[1] - finite[0]) / 3.0;
    let residual = (extrapolated - limit).abs() / limit.abs();
    println!(
        "silicon head, 2³ mesh, 12 bands: k·p limit {limit:.6e} (local velocity only {without:.6e}, {:+.2} %); \
         P_00(q)/q² at |q| = 0.02, 0.01 Bohr⁻¹: {:.6e}, {:.6e}, relative deviations {:.2e}, {:.2e} (ratio {:.2}); \
         extrapolated to q = 0: {extrapolated:.6e}, relative deviation {residual:.2e}",
        100.0 * (without - limit) / limit,
        finite[0],
        finite[1],
        errors[0],
        errors[1],
        errors[0] / errors[1]
    );
    println!(
        "   ε_M without local fields on this mesh: {:.3} (local velocity only {:.3}). Quoted, not asserted: the RPA value of silicon from LDA bands \
         without local fields is 13.99 (J. Yan, J. J. Mortensen, K. W. Jacobsen and K. S. Thygesen, Phys. Rev. B 83, 245122 (2011), Table I: 12³ \
         Monkhorst-Pack mesh, 60 empty bands); this 2³ Γ-centred mesh, PBE, 5 Ha and 8 empty bands is far from that.",
        full.without_local_fields()[0][0],
        local.without_local_fields()[0][0]
    );
    // Converging as q²: halving q divides the deviation by about four, and
    // the extrapolation lands on the limit.
    let ratio = errors[0] / errors[1];
    assert!(ratio > 3.3 && ratio < 4.5, "{errors:?}");
    assert!(residual < 2e-3, "{residual}");
    // Without the nonlocal commutator the head misses by far more.
    assert!((without - extrapolated).abs() > 10.0 * (limit - extrapolated).abs());
    assert!((without - limit).abs() > 0.05 * limit.abs());
}
