//! The bare perturbations: what moving an atom does to the ionic potentials,
//! and what `∂/∂k` does to the Hamiltonian.
//!
//! # Moving atom `κ` along `α`
//!
//! A structure-factor field `(1/Ω) f̃(|G|) exp(−i G·τ_κ)` changes by
//! `−i G_α` times itself, and its second derivative is `−G_α G_β` times
//! itself. This holds for the ionic local potential and for the model core
//! density, on the same density sphere the ground state uses.
//!
//! A projector column `⟨k+G|p⟩ ∝ exp(−i (k+G)·τ_κ)` changes by
//! `−i (k+G)_α` times itself, so
//!
//! `∂_α V_NL |ψ⟩ = Σ_{pq ∈ κ} (|∂_α p⟩ D_pq ⟨q|ψ⟩ + |p⟩ D_pq ⟨∂_α q|ψ⟩)`,
//!
//! and the second derivative's expectation value collects the four products
//! of zeroth, first and second derivatives of the projections.
//!
//! # The derivative with respect to `k`
//!
//! For the periodic parts `u_k`, `∂H(k)/∂k_γ` is `(k+G)_γ` on the diagonal
//! plus the derivative of the nonlocal operator. The phase
//! `exp(−i (k+G)·τ)` of a projector column cancels against its partner's in
//! `|p⟩D⟨q|` (both belong to one atom), so only the angular and radial
//! factors are differentiated:
//!
//! `∂_γ ⟨k+G|β Y_lm⟩ = (4π/√Ω) (−i)^l [∂_γ R_lm(q) g(|q|) + R_lm(q) g′(|q|) q_γ/|q|] exp(−i q·τ)`,
//!
//! `q = k+G`, with the second term zero at `q = 0`, where `g′` vanishes.
//! This is the commutator `[V_NL, r]` the velocity of a nonlocal
//! pseudopotential carries.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;

use crate::{
    basis::dot,
    hamiltonian::{KBlock, inner},
    species::solid_harmonics,
    system::{NO_SHELL, System, phase},
};

/// `(1/Ω) Σ_G table[shell] exp(−i G·τ) m(G)` on the grid, for one atom, as a
/// real field. `m(−G)` must be `m(G)*`.
pub(crate) fn site_field(
    ctx: &Ctx,
    system: &System,
    table: &[Vec<f64>],
    atom: usize,
    multiplier: impl Fn([f64; 3]) -> Complex,
) -> Result<Vec<f64>> {
    let grid = &system.grid;
    let site = system.sites[atom];
    let inverse_volume = 1.0 / system.cell.volume();
    let coefficients: Vec<[f64; 2]> = (0..grid.len())
        .map(|index| {
            let shell = system.shell_of[index];
            if shell == NO_SHELL || shell == 0 {
                return [0.0, 0.0];
            }
            let n = grid.frequency()[index];
            let form = table[site.species][shell as usize] * inverse_volume;
            let (s, c) = phase(n, site.fractional).sin_cos();
            let g = system.cell.reciprocal(n.map(f64::from));
            (Complex::new(form * c, -form * s) * multiplier(g)).to_pair()
        })
        .collect();
    grid.to_real(ctx, &coefficients)
}

/// `−i G_α`.
pub(crate) fn first(axis: usize) -> impl Fn([f64; 3]) -> Complex {
    move |g| Complex::new(0.0, -g[axis])
}

/// `−G_α G_β`.
pub(crate) fn second(a: usize, b: usize) -> impl Fn([f64; 3]) -> Complex {
    move |g| Complex::real(-g[a] * g[b])
}

/// `⟨p|ψ⟩`, `⟨∂_α p|ψ⟩` for the three axes, of every projector column of
/// the block.
fn projections(block: &KBlock, band: &[Complex]) -> (Vec<Complex>, Vec<[Complex; 3]>) {
    let q = block.sphere().q();
    let plain = block.project(band);
    let derived = block
        .projectors()
        .iter()
        .map(|column| {
            // ⟨∂p|ψ⟩ = Σ conj(−i q P) c = i Σ q conj(P) c.
            let mut sum = [Complex::ZERO; 3];
            for ((value, c), q) in column.values.iter().zip(band).zip(q) {
                let term = value.conj() * *c;
                for axis in 0..3 {
                    sum[axis] += term.scale(q[axis]);
                }
            }
            sum.map(|s| Complex::I * s)
        })
        .collect();
    (plain, derived)
}

/// `∂_α V_NL |ψ⟩` for moving atom `atom` along every axis `α`.
pub(crate) fn nonlocal_action(block: &KBlock, atom: usize, band: &[Complex]) -> [Vec<Complex>; 3] {
    let q = block.sphere().q();
    let (plain, derived) = projections(block, band);
    let mut out: [Vec<Complex>; 3] = std::array::from_fn(|_| vec![Complex::ZERO; band.len()]);
    for (p, column) in block.projectors().iter().enumerate() {
        if column.site != atom {
            continue;
        }
        let mut coupled = Complex::ZERO;
        let mut coupled_derived = [Complex::ZERO; 3];
        for &(other, d) in block.coupling(p) {
            coupled += plain[other].scale(d);
            for axis in 0..3 {
                coupled_derived[axis] += derived[other][axis].scale(d);
            }
        }
        for (axis, slot) in out.iter_mut().enumerate() {
            for ((o, value), q) in slot.iter_mut().zip(&column.values).zip(q) {
                // |∂p⟩ = −i q P.
                let derivative = Complex::new(0.0, -q[axis]) * *value;
                *o += derivative * coupled + *value * coupled_derived[axis];
            }
        }
    }
    out
}

/// `Σ_l e^{iq·R_l} ∂V_NL/∂u_{lκα} |ψ_k⟩` for atom `κ = atom` and every axis
/// `α`, on the plane waves of `target`, the block of `k+q` (folded or not:
/// its columns carry the true wave vectors `k+q+G`). The projections are
/// taken at `k` (`source`, where `ψ` lives) and the result expanded in the
/// columns of `k+q`, with `|∂p⟩ = −i (k+q+G) |p⟩` there; the Bloch phases of
/// the moved projector and its partner leave exactly `e^{−iq·R_l}`, which the
/// displacement pattern cancels. With `target` the block of `k` itself this
/// is [`nonlocal_action`].
pub(crate) fn nonlocal_action_between(
    source: &KBlock,
    target: &KBlock,
    atom: usize,
    band: &[Complex],
) -> [Vec<Complex>; 3] {
    let q = target.sphere().q();
    let (plain, derived) = projections(source, band);
    let length = target.sphere().len();
    let mut out: [Vec<Complex>; 3] = std::array::from_fn(|_| vec![Complex::ZERO; length]);
    for (p, column) in target.projectors().iter().enumerate() {
        if column.site != atom {
            continue;
        }
        let mut coupled = Complex::ZERO;
        let mut coupled_derived = [Complex::ZERO; 3];
        for &(other, d) in target.coupling(p) {
            coupled += plain[other].scale(d);
            for axis in 0..3 {
                coupled_derived[axis] += derived[other][axis].scale(d);
            }
        }
        for (axis, slot) in out.iter_mut().enumerate() {
            for ((o, value), q) in slot.iter_mut().zip(&column.values).zip(q) {
                let derivative = Complex::new(0.0, -q[axis]) * *value;
                *o += derivative * coupled + *value * coupled_derived[axis];
            }
        }
    }
    out
}

/// `⟨ψ|∂_α ∂_β V_NL|ψ⟩` for moving atom `atom`, all `α, β`.
pub(crate) fn nonlocal_second(block: &KBlock, atom: usize, band: &[Complex]) -> [[f64; 3]; 3] {
    let q = block.sphere().q();
    let (plain, derived) = projections(block, band);
    // ⟨∂α∂β p|ψ⟩ = −Σ qα qβ conj(P) c.
    let twice: Vec<[[Complex; 3]; 3]> = block
        .projectors()
        .iter()
        .map(|column| {
            let mut sum = [[Complex::ZERO; 3]; 3];
            if column.site != atom {
                return sum;
            }
            for ((value, c), q) in column.values.iter().zip(band).zip(q) {
                let term = value.conj() * *c;
                for a in 0..3 {
                    for b in 0..3 {
                        sum[a][b] += term.scale(-q[a] * q[b]);
                    }
                }
            }
            sum
        })
        .collect();
    let mut out = [[0.0; 3]; 3];
    for (p, column) in block.projectors().iter().enumerate() {
        if column.site != atom {
            continue;
        }
        for &(other, d) in block.coupling(p) {
            for a in 0..3 {
                for b in 0..3 {
                    let value = twice[p][a][b].conj() * plain[other]
                        + derived[p][a].conj() * derived[other][b]
                        + derived[p][b].conj() * derived[other][a]
                        + plain[p].conj() * twice[other][a][b];
                    out[a][b] += d * value.re;
                }
            }
        }
    }
    out
}

/// `(−i)^l`.
fn turn(l: usize) -> Complex {
    match l % 4 {
        0 => Complex::ONE,
        1 => Complex::new(0.0, -1.0),
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::I,
    }
}

/// `∂⟨k+G|p⟩/∂k_γ` of every projector column of the block, for `γ = x, y, z`.
pub(crate) fn velocity_columns(system: &System, block: &KBlock) -> Vec<[Vec<Complex>; 3]> {
    let sphere = block.sphere();
    let prefactor = 4.0 * std::f64::consts::PI / system.cell.volume().sqrt();
    block
        .projectors()
        .iter()
        .map(|column| {
            let site = system.sites[column.site];
            let species = &system.species[site.species];
            let turn = turn(column.l);
            let mut out: [Vec<Complex>; 3] =
                std::array::from_fn(|_| Vec::with_capacity(sphere.len()));
            for (n, &q) in sphere.modes().iter().zip(sphere.q()) {
                let angle = std::f64::consts::TAU
                    * (0..3)
                        .map(|a| (f64::from(n[a]) + sphere.k()[a]) * site.fractional[a])
                        .sum::<f64>();
                let factor = Complex::new(angle.cos(), -angle.sin()) * turn;
                let length = dot(q, q).sqrt();
                let (harmonic, gradient) = solid_harmonics(column.l, q)[column.m];
                let radial = species.projector_form(column.channel, length);
                let slope = if length > 0.0 {
                    species.projector_form_derivative(column.channel, length) / length
                } else {
                    0.0
                };
                for (axis, slot) in out.iter_mut().enumerate() {
                    let value = gradient[axis] * radial + harmonic * slope * q[axis];
                    slot.push(factor.scale(prefactor * value));
                }
            }
            out
        })
        .collect()
}

/// `∂H(k)/∂k_γ |u⟩` for every `γ`, with the derivative columns of
/// [`velocity_columns`].
pub(crate) fn velocity_action(
    block: &KBlock,
    columns: &[[Vec<Complex>; 3]],
    band: &[Complex],
) -> [Vec<Complex>; 3] {
    let q = block.sphere().q();
    let plain = block.project(band);
    let derived: Vec<[Complex; 3]> = columns
        .iter()
        .map(|c| std::array::from_fn(|axis| inner(&c[axis], band)))
        .collect();
    let mut out: [Vec<Complex>; 3] =
        std::array::from_fn(|axis| band.iter().zip(q).map(|(c, q)| c.scale(q[axis])).collect());
    for (p, column) in block.projectors().iter().enumerate() {
        let mut coupled = Complex::ZERO;
        let mut coupled_derived = [Complex::ZERO; 3];
        for &(other, d) in block.coupling(p) {
            coupled += plain[other].scale(d);
            for axis in 0..3 {
                coupled_derived[axis] += derived[other][axis].scale(d);
            }
        }
        for (axis, slot) in out.iter_mut().enumerate() {
            for ((o, value), dvalue) in slot.iter_mut().zip(&column.values).zip(&columns[p][axis]) {
                *o += *dvalue * coupled + *value * coupled_derived[axis];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop, reason = "tests index small fixed tables")]
    use super::*;
    use crate::hamiltonian;
    use qemicore_common::units::{Energy, Length};
    use qemicore_pbc::{Crystal, Lattice, Site};

    fn system(ctx: &Ctx) -> System {
        let h = 0.5 * 10.3;
        let lattice =
            Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]].map(|v| v.map(Length::bohr)))
                .unwrap();
        let crystal = Crystal::new(
            ctx,
            lattice,
            [true; 3],
            vec![
                Site {
                    z: 14,
                    fractional: [0.01, -0.02, 0.03],
                },
                Site {
                    z: 15,
                    fractional: [0.26, 0.24, 0.255],
                },
            ],
        )
        .unwrap();
        System::new(ctx, &crystal, Energy::hartree(2.5), None).unwrap()
    }

    fn block(ctx: &Ctx, system: &System, k: [f64; 3]) -> KBlock {
        KBlock::new(
            ctx,
            &system.cell,
            &system.cell,
            &system.grid,
            k,
            system.cutoff,
            &system.species,
            &system.sites,
        )
        .unwrap()
    }

    fn band(n: usize, seed: f64) -> Vec<Complex> {
        (0..n)
            .map(|i| {
                let x = i as f64 + seed;
                Complex::new((1.3 * x).sin(), (0.7 * x).cos()).scale(1.0 / (1.0 + 0.05 * x))
            })
            .collect()
    }

    #[test]
    fn the_velocity_is_the_k_derivative_of_the_hamiltonian_at_fixed_plane_waves() {
        let ctx = Ctx::new();
        let system = system(&ctx);
        let potential = vec![0.0; system.grid.len()];
        let k = [0.13, -0.21, 0.07];
        let centre = block(&ctx, &system, k);
        let vector = band(centre.sphere().len(), 0.3);
        let columns = velocity_columns(&system, &centre);
        let analytic = velocity_action(&centre, &columns, &vector);
        // Fractional k step h along reciprocal axis j moves Cartesian k by h b_j.
        let h = 1e-4;
        for j in 0..3 {
            let mut images = Vec::new();
            for s in [1.0, -1.0, 2.0, -2.0] {
                let mut shifted = k;
                shifted[j] += s * h;
                let moved = block(&ctx, &system, shifted);
                assert_eq!(moved.sphere().modes(), centre.sphere().modes());
                images.push(
                    hamiltonian::run(
                        &ctx,
                        &system.grid,
                        &moved,
                        &potential,
                        std::slice::from_ref(&vector),
                    )
                    .unwrap()
                    .remove(0),
                );
            }
            let mut unit = [0.0; 3];
            unit[j] = 1.0;
            let b = system.cell.reciprocal(unit);
            for g in 0..vector.len() {
                let numeric =
                    (images[0][g] - images[1][g]).scale(8.0) - (images[2][g] - images[3][g]);
                let numeric = numeric.scale(1.0 / (12.0 * h));
                let mut expected = Complex::ZERO;
                for axis in 0..3 {
                    expected += analytic[axis][g].scale(b[axis]);
                }
                let error = (numeric - expected).abs();
                assert!(error < 1e-7 * expected.abs().max(1.0), "{j} {g}: {error}");
            }
        }
    }

    #[test]
    fn the_nonlocal_derivatives_match_moving_the_atom() {
        let ctx = Ctx::new();
        let reference = system(&ctx);
        let k = [0.13, -0.21, 0.07];
        let centre = block(&ctx, &reference, k);
        let vector = band(centre.sphere().len(), 0.9);
        let expectation = |sites: &[crate::system::Site]| -> f64 {
            let moved = KBlock::new(
                &ctx,
                &reference.cell,
                &reference.cell,
                &reference.grid,
                k,
                reference.cutoff,
                &reference.species,
                sites,
            )
            .unwrap();
            moved.nonlocal_energy(&moved.project(&vector))
        };
        let action = nonlocal_action(&centre, 1, &vector);
        let second = nonlocal_second(&centre, 1, &vector);
        let direct = reference.cell.direct();
        let h = 1e-4;
        for j in 0..3 {
            let at = |s: f64, i: Option<(usize, f64)>| {
                let mut sites = reference.sites.clone();
                sites[1].fractional[j] += s;
                if let Some((i, t)) = i {
                    sites[1].fractional[i] += t;
                }
                expectation(&sites)
            };
            let numeric = (8.0 * (at(h, None) - at(-h, None))
                - (at(2.0 * h, None) - at(-2.0 * h, None)))
                / (12.0 * h);
            let analytic: f64 = (0..3)
                .map(|a| inner(&vector, &action[a]).re * direct[j][a])
                .sum();
            assert!(
                (numeric - analytic).abs() < 1e-7 * analytic.abs().max(1.0),
                "{numeric} {analytic}"
            );
            for i in 0..3 {
                // Mixed central differences, O(h²), Richardson-extrapolated.
                let difference = |h2: f64| {
                    (at(h2, Some((i, h2))) - at(h2, Some((i, -h2))) - at(-h2, Some((i, h2)))
                        + at(-h2, Some((i, -h2))))
                        / (4.0 * h2 * h2)
                };
                let numeric = (4.0 * difference(5e-4) - difference(1e-3)) / 3.0;
                let mut analytic = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        analytic += second[a][b] * direct[j][a] * direct[i][b];
                    }
                }
                assert!(
                    (numeric - analytic).abs() < 1e-6 * analytic.abs().max(1.0),
                    "{j}{i}: {numeric} {analytic}"
                );
            }
        }
    }
}
