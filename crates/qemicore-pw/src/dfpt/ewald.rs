//! The ion–ion force constants at Γ: the second derivatives of the Ewald
//! energy of the valence charges in their neutralising background.
//!
//! With the Ewald pair potential of a charge and its images,
//!
//! `φ(r) = Σ_R erfc(η|r+R|)/|r+R| + (4π/Ω) Σ_{G≠0} exp(−G²/4η²)/G² cos(G·r)`,
//!
//! the energy holds `Z_κ Z_κ′ φ(τ_κ − τ_κ′)` once for every pair of distinct
//! atoms, so for `κ ≠ κ′`
//!
//! `Φ_κα,κ′β = −Z_κ Z_κ′ ∂_α∂_β φ(τ_κ − τ_κ′)`,
//!
//! with `∂_α∂_β [erfc(ηr)/r] = (r_α r_β/r²)(h″ − h′/r) + δ_αβ h′/r` and
//! `∂_α∂_β cos(G·r) = −G_α G_β cos(G·r)`. At Γ every image of an atom moves
//! with it, so an atom's interaction with its own images contributes nothing,
//! and the diagonal blocks follow from translation invariance,
//! `Φ_κκ = −Σ_{κ′≠κ} Φ_κκ′`. The Ewald energy is exactly translation
//! invariant, so this is not an imposed sum rule but the value.
//!
//! The splitting `η` and both cutoffs are fixed here: `η = √π / Ω^{1/3}`, and
//! each sum is cut where its damping factor falls below `exp(−36)`, which
//! leaves terms far below the rounding of the result.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::special::erfc;

use crate::{
    basis::{dot, unsupported},
    system::System,
};

/// Damping exponent at which both Ewald sums are cut: terms below
/// `exp(−CUT²)` are dropped.
const CUT: f64 = 6.0;

/// Largest lattice-vector or reciprocal-vector count per axis.
const MAX_RANGE: i32 = 200;

/// `∂_α∂_β φ(r)` for the Ewald pair potential, without the constant.
fn pair_hessian(system: &System, eta: f64, r: [f64; 3]) -> [[f64; 3]; 3] {
    let cell = &system.cell;
    let direct = cell.direct();
    let volume = cell.volume();
    let mut out = [[0.0; 3]; 3];
    // Real-space part.
    let r_max = CUT / eta;
    let reach: [i32; 3] = std::array::from_fn(|axis| {
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let b = cell.reciprocal(unit);
        #[allow(clippy::cast_possible_truncation)] // Bounded by MAX_RANGE.
        let n =
            ((r_max * dot(b, b).sqrt() / std::f64::consts::TAU).ceil() as i32 + 1).min(MAX_RANGE);
        n
    });
    let root_pi = std::f64::consts::PI.sqrt();
    for n0 in -reach[0]..=reach[0] {
        for n1 in -reach[1]..=reach[1] {
            for n2 in -reach[2]..=reach[2] {
                let shift = cell.position([f64::from(n0), f64::from(n1), f64::from(n2)]);
                let v: [f64; 3] = std::array::from_fn(|a| r[a] + shift[a]);
                let d = dot(v, v).sqrt();
                if d > r_max || d == 0.0 {
                    continue;
                }
                let gauss = 2.0 * eta / root_pi * (-(eta * d) * (eta * d)).exp();
                let e = erfc(eta * d);
                let h1 = -e / (d * d) - gauss / d;
                let h2 = 2.0 * e / (d * d * d) + gauss * (2.0 / (d * d) + 2.0 * eta * eta);
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b { h1 / d } else { 0.0 };
                        out[a][b] += v[a] * v[b] / (d * d) * (h2 - h1 / d) + delta;
                    }
                }
            }
        }
    }
    // Reciprocal-space part.
    let g_max = 2.0 * eta * CUT;
    let reach: [i32; 3] = std::array::from_fn(|axis| {
        let length = dot(direct[axis], direct[axis]).sqrt();
        #[allow(clippy::cast_possible_truncation)] // Bounded by MAX_RANGE.
        let n = ((g_max * length / std::f64::consts::TAU).ceil() as i32 + 1).min(MAX_RANGE);
        n
    });
    let prefactor = 4.0 * std::f64::consts::PI / volume;
    for n0 in -reach[0]..=reach[0] {
        for n1 in -reach[1]..=reach[1] {
            for n2 in -reach[2]..=reach[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let g = cell.reciprocal([f64::from(n0), f64::from(n1), f64::from(n2)]);
                let g2 = dot(g, g);
                if g2 > g_max * g_max {
                    continue;
                }
                let weight = prefactor * (-g2 / (4.0 * eta * eta)).exp() / g2 * dot(g, r).cos();
                for a in 0..3 {
                    for b in 0..3 {
                        out[a][b] -= weight * g[a] * g[b];
                    }
                }
            }
        }
    }
    out
}

/// The ion–ion force constants at Γ in Hartree/Bohr², row-major over
/// `3κ + α` and `3κ′ + β`.
///
/// # Errors
/// Refuses a slab (its ions are summed in the bulk convention, whose second
/// derivatives are not those of an isolated slab) and cancellation.
pub fn force_constants(ctx: &Ctx, system: &System) -> Result<Vec<f64>> {
    if system.slab.is_some() {
        return Err(unsupported(
            "ion-ion force constants of a slab",
            "the bulk Ewald sum of a slab cell is not the isolated slab's; cells periodic in all three directions are supported",
        ));
    }
    let atoms = system.sites.len();
    let n = 3 * atoms;
    let eta = std::f64::consts::PI.sqrt() / system.cell.volume().cbrt();
    let mut out = vec![0.0; n * n];
    let positions: Vec<[f64; 3]> = system
        .sites
        .iter()
        .map(|s| system.cell.position(s.fractional))
        .collect();
    let charge = |a: usize| system.species[system.sites[a].species].z_valence;
    for i in 0..atoms {
        ctx.check_cancelled()?;
        for j in (i + 1)..atoms {
            let r: [f64; 3] = std::array::from_fn(|a| positions[i][a] - positions[j][a]);
            let hessian = pair_hessian(system, eta, r);
            let zz = charge(i) * charge(j);
            for a in 0..3 {
                for b in 0..3 {
                    // φ is even, so its Hessian is too: the (j, i) block is the
                    // transpose, which for a symmetric Hessian is the same.
                    let value = -zz * hessian[a][b];
                    out[(3 * i + a) * n + 3 * j + b] = value;
                    out[(3 * j + a) * n + 3 * i + b] = value;
                }
            }
        }
    }
    for i in 0..atoms {
        for a in 0..3 {
            for b in 0..3 {
                let mut total = 0.0;
                for j in (0..atoms).filter(|&j| j != i) {
                    total += out[(3 * i + a) * n + 3 * j + b];
                }
                out[(3 * i + a) * n + 3 * i + b] = -total;
            }
        }
    }
    Ok(out)
}

/// `∂_α∂_β S_q(r)` for the Bloch-phased lattice sum
/// `S_q(r) = Σ_l e^{iq·R_l} / |r − R_l|`, split as in [`pair_hessian`]:
/// the real-space terms `e^{iq·R_l} erfc(η|r−R_l|)/|r−R_l|` and the
/// reciprocal terms `(4π/Ω) e^{−K²/4η²}/K² e^{iK·r}` over `K = q+G ≠ 0`.
/// `q` is in reduced coordinates. With `own` the term `l = 0` is the atom
/// itself at `r = 0` and is removed: what is left of it,
/// `erfc(ηr)/r − 1/r = −erf(ηr)/r`, has the Hessian `(4η³/3√π) δ_αβ` there.
fn bloch_hessian(
    system: &System,
    eta: f64,
    r: [f64; 3],
    q: [f64; 3],
    own: bool,
) -> [[qemicore_tensor::complex::Complex; 3]; 3] {
    use qemicore_tensor::complex::Complex;
    let cell = &system.cell;
    let direct = cell.direct();
    let volume = cell.volume();
    // The sum is periodic in q; fold it so that the reciprocal reach below
    // covers every K = q + G inside the cut.
    let q = q.map(|x| x - x.round());
    let wave = cell.reciprocal(q);
    let mut out = [[Complex::ZERO; 3]; 3];
    let r_max = CUT / eta;
    let reach: [i32; 3] = std::array::from_fn(|axis| {
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let b = cell.reciprocal(unit);
        #[allow(clippy::cast_possible_truncation)] // Bounded by MAX_RANGE.
        let n =
            ((r_max * dot(b, b).sqrt() / std::f64::consts::TAU).ceil() as i32 + 1).min(MAX_RANGE);
        n
    });
    let root_pi = std::f64::consts::PI.sqrt();
    for n0 in -reach[0]..=reach[0] {
        for n1 in -reach[1]..=reach[1] {
            for n2 in -reach[2]..=reach[2] {
                let lattice = cell.position([f64::from(n0), f64::from(n1), f64::from(n2)]);
                let v: [f64; 3] = std::array::from_fn(|a| r[a] - lattice[a]);
                let d = dot(v, v).sqrt();
                if d > r_max || d == 0.0 {
                    continue;
                }
                let gauss = 2.0 * eta / root_pi * (-(eta * d) * (eta * d)).exp();
                let e = erfc(eta * d);
                let h1 = -e / (d * d) - gauss / d;
                let h2 = 2.0 * e / (d * d * d) + gauss * (2.0 / (d * d) + 2.0 * eta * eta);
                let angle = dot(wave, lattice);
                let phase = Complex::new(angle.cos(), angle.sin());
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b { h1 / d } else { 0.0 };
                        out[a][b] += phase.scale(v[a] * v[b] / (d * d) * (h2 - h1 / d) + delta);
                    }
                }
            }
        }
    }
    if own {
        let value = 4.0 * eta * eta * eta / (3.0 * root_pi);
        for (a, row) in out.iter_mut().enumerate() {
            row[a] += Complex::real(value);
        }
    }
    let g_max = 2.0 * eta * CUT;
    let reach: [i32; 3] = std::array::from_fn(|axis| {
        let length = dot(direct[axis], direct[axis]).sqrt();
        #[allow(clippy::cast_possible_truncation)] // Bounded by MAX_RANGE.
        let n = ((g_max * length / std::f64::consts::TAU).ceil() as i32 + 2).min(MAX_RANGE);
        n
    });
    let prefactor = 4.0 * std::f64::consts::PI / volume;
    for n0 in -reach[0]..=reach[0] {
        for n1 in -reach[1]..=reach[1] {
            for n2 in -reach[2]..=reach[2] {
                let k = cell.reciprocal([
                    f64::from(n0) + q[0],
                    f64::from(n1) + q[1],
                    f64::from(n2) + q[2],
                ]);
                let k2 = dot(k, k);
                if k2 == 0.0 || k2 > g_max * g_max {
                    continue;
                }
                let weight = prefactor * (-k2 / (4.0 * eta * eta)).exp() / k2;
                let angle = dot(k, r);
                let phase = Complex::new(angle.cos(), angle.sin()).scale(weight);
                for a in 0..3 {
                    for b in 0..3 {
                        out[a][b] = out[a][b] - phase.scale(k[a] * k[b]);
                    }
                }
            }
        }
    }
    out
}

/// The ion–ion force constants at the phonon wave vector `q` (reduced
/// coordinates of the reciprocal lattice) in Hartree/Bohr²,
/// `C_κα,κ′β(q) = Σ_l Φ_αβ(0κ; lκ′) e^{iq·R_l}`, row-major over `3κ + α` and
/// `3κ′ + β`: the phase carries the lattice translation only, the
/// convention of `qemicore_opt::phonons::dynamical`.
///
/// With `P_q(r) = ∂∂ S_q(r)` (`bloch_hessian`),
/// `C_κκ′(q) = −Z_κ Z_κ′ P_q(τ_κ − τ_κ′) + δ_κκ′ Z_κ Σ_κ″ Z_κ″ P_0(τ_κ − τ_κ″)`:
/// the first term sums the pair over every cell with its phase (an atom's
/// own images included), the second is the atom's interaction with all the
/// others at rest, which translation invariance fixes. At `q = Γ`, where the
/// `K = 0` term is the compensating background and dropped, this is
/// [`force_constants`]; at `q ≠ Γ` the `K = q` term is kept, and with it
/// the macroscopic field of the displaced ions.
///
/// # Errors
/// Refuses a slab and cancellation.
pub fn force_constants_at(
    ctx: &Ctx,
    system: &System,
    q: [f64; 3],
) -> Result<Vec<qemicore_tensor::complex::Complex>> {
    use qemicore_tensor::complex::Complex;
    if system.slab.is_some() {
        return Err(unsupported(
            "ion-ion force constants of a slab",
            "the bulk Ewald sum of a slab cell is not the isolated slab's; cells periodic in all three directions are supported",
        ));
    }
    let atoms = system.sites.len();
    let n = 3 * atoms;
    let eta = std::f64::consts::PI.sqrt() / system.cell.volume().cbrt();
    let positions: Vec<[f64; 3]> = system
        .sites
        .iter()
        .map(|s| system.cell.position(s.fractional))
        .collect();
    let charge = |a: usize| system.species[system.sites[a].species].z_valence;
    let separation = |i: usize, j: usize| -> [f64; 3] {
        std::array::from_fn(|a| positions[i][a] - positions[j][a])
    };
    let mut out = vec![Complex::ZERO; n * n];
    for i in 0..atoms {
        ctx.check_cancelled()?;
        let mut rest = [[0.0; 3]; 3];
        for j in 0..atoms {
            let at_rest = bloch_hessian(system, eta, separation(i, j), [0.0; 3], i == j);
            let moving = bloch_hessian(system, eta, separation(i, j), q, i == j);
            let zz = charge(i) * charge(j);
            for a in 0..3 {
                for b in 0..3 {
                    rest[a][b] += zz * at_rest[a][b].re;
                    out[(3 * i + a) * n + 3 * j + b] = moving[a][b].scale(-zz);
                }
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                out[(3 * i + a) * n + 3 * i + b] += Complex::real(rest[a][b]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop, reason = "tests index small fixed tables")]
    use super::*;
    use qemicore_common::units::{Energy, Length};
    use qemicore_pbc::{Crystal, Lattice, Site};

    fn crystal(ctx: &Ctx, shift: [f64; 3]) -> Crystal {
        let h = 0.5 * 10.3;
        let lattice =
            Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]].map(|v| v.map(Length::bohr)))
                .unwrap();
        Crystal::new(
            ctx,
            lattice,
            [true; 3],
            vec![
                Site {
                    z: 13,
                    fractional: [0.01, -0.02, 0.03],
                },
                Site {
                    z: 15,
                    fractional: std::array::from_fn(|a| [0.26, 0.24, 0.255][a] + shift[a]),
                },
            ],
        )
        .unwrap()
    }

    /// The cell doubled along `a`, its atoms cell by cell.
    fn doubled(ctx: &Ctx) -> Crystal {
        let h = 0.5 * 10.3;
        let lattice = Lattice::new(
            [[0.0, 2.0 * h, 2.0 * h], [h, 0.0, h], [h, h, 0.0]].map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        // The sites of `crystal(ctx, [0.0; 3])`.
        let primitive = [(13, [0.01, -0.02, 0.03]), (15, [0.26, 0.24, 0.255])];
        let mut sites = Vec::new();
        for cell in 0..2 {
            for &(z, f) in &primitive {
                sites.push(Site {
                    z,
                    fractional: [f64::midpoint(f[0], f64::from(cell)), f[1], f[2]],
                });
            }
        }
        Crystal::new(ctx, lattice, [true; 3], sites).unwrap()
    }

    #[test]
    fn ion_force_constants_at_q_are_the_doubled_cells_fourier_sum() {
        use qemicore_tensor::complex::Complex;
        let ctx = Ctx::new();
        let system =
            System::new(&ctx, &crystal(&ctx, [0.0; 3]), Energy::hartree(2.0), None).unwrap();
        let big = System::new(&ctx, &doubled(&ctx), Energy::hartree(2.0), None).unwrap();
        let supercell = force_constants(&ctx, &big).unwrap();
        // C(q)_{κα,κ′β} = Σ_m Φ^S((m,κ)α; (0,κ′)β) e^{−iq·R_m}, R_1 = a.
        for (q, sign) in [([0.0; 3], 1.0), ([0.5, 0.0, 0.0], -1.0)] {
            let at_q = force_constants_at(&ctx, &system, q).unwrap();
            for i in 0..6 {
                for j in 0..6 {
                    let expected = supercell[i * 12 + j] + sign * supercell[(6 + i) * 12 + j];
                    let value = at_q[i * 6 + j];
                    assert!(
                        (value.re - expected).abs() < 1e-9 && value.im.abs() < 1e-9,
                        "q {q:?} ({i}, {j}): {value:?} vs {expected}"
                    );
                }
            }
        }
        // Γ is the zone-centre routine.
        let gamma = force_constants(&ctx, &system).unwrap();
        let at_gamma = force_constants_at(&ctx, &system, [0.0; 3]).unwrap();
        for (a, b) in gamma.iter().zip(&at_gamma) {
            assert!((a - b.re).abs() < 1e-11 && b.im.abs() < 1e-12);
        }
        // Hermitian, conjugate at −q, periodic in q, at a generic q.
        let q = [0.31, -0.17, 0.23];
        let plus = force_constants_at(&ctx, &system, q).unwrap();
        let minus = force_constants_at(&ctx, &system, q.map(|x| -x)).unwrap();
        let shifted = force_constants_at(&ctx, &system, [q[0] + 1.0, q[1], q[2] - 2.0]).unwrap();
        let scale = plus.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
        for i in 0..6 {
            for j in 0..6 {
                let value: Complex = plus[i * 6 + j];
                assert!((value - plus[j * 6 + i].conj()).abs() < 1e-10 * scale);
                assert!((value - minus[i * 6 + j].conj()).abs() < 1e-10 * scale);
                assert!((value - shifted[i * 6 + j]).abs() < 1e-10 * scale);
            }
        }
    }

    #[test]
    fn ion_force_constants_are_minus_the_derivatives_of_the_ewald_forces() {
        let ctx = Ctx::new();
        let system =
            System::new(&ctx, &crystal(&ctx, [0.0; 3]), Energy::hartree(2.0), None).unwrap();
        let constants = force_constants(&ctx, &system).unwrap();
        // Move atom 1 along each fractional axis and difference the forces.
        let h = 1e-4;
        let direct = system.cell.direct();
        let mut fractional_columns = [[[0.0; 3]; 2]; 3];
        for (axis, column) in fractional_columns.iter_mut().enumerate() {
            let mut forces = Vec::new();
            for sign in [1.0, -1.0, 2.0, -2.0] {
                let mut shift = [0.0; 3];
                shift[axis] = sign * h;
                let moved =
                    System::new(&ctx, &crystal(&ctx, shift), Energy::hartree(2.0), None).unwrap();
                forces.push(moved.ions.forces.clone());
            }
            for atom in 0..2 {
                for x in 0..3 {
                    let d = (8.0 * (forces[0][atom][x] - forces[1][atom][x])
                        - (forces[2][atom][x] - forces[3][atom][x]))
                        / (12.0 * h);
                    column[atom][x] = -d;
                }
            }
        }
        // Analytic: dF/df_axis = Σ_β Φ_{·,1β} a_axis,β.
        for axis in 0..3 {
            for atom in 0..2 {
                for x in 0..3 {
                    let analytic: f64 = (0..3)
                        .map(|b| constants[(3 * atom + x) * 6 + 3 + b] * direct[axis][b])
                        .sum();
                    let numeric = fractional_columns[axis][atom][x];
                    assert!(
                        (analytic - numeric).abs() < 1e-7 * analytic.abs().max(1.0),
                        "axis {axis} atom {atom} x {x}: {analytic} vs {numeric}"
                    );
                }
            }
        }
        // Symmetric and translation invariant.
        for i in 0..6 {
            for j in 0..6 {
                assert!((constants[i * 6 + j] - constants[j * 6 + i]).abs() < 1e-12);
            }
            for b in 0..3 {
                let row: f64 = (0..2).map(|k| constants[i * 6 + 3 * k + b]).sum();
                assert!(row.abs() < 1e-12);
            }
        }
    }
}
