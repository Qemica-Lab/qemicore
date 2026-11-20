//! Velocity matrix elements between Bloch states at one mesh point,
//! including the commutator of the nonlocal pseudopotential with the position.
//!
//! # Definition
//!
//! For the cell-periodic Hamiltonian `H(k) = exp(−ik·r) H exp(ik·r)` the
//! velocity operator is `v̂ = i[H, r]`, and between periodic parts
//!
//! ```text
//! v_nm(k) = ⟨ψ_nk| v̂ |ψ_mk⟩ = ⟨u_nk| ∂H(k)/∂k |u_mk⟩
//!         = ⟨u_nk| (−i∇ + k) |u_mk⟩ + ⟨u_nk| ∂V_NL(k)/∂k |u_mk⟩ ,
//! ```
//!
//! a Cartesian vector in Hartree Bohr (atomic units of velocity times `ħ`).
//! The local potential commutes with `r` and contributes nothing. The
//! separable pseudopotential `V_NL = Σ_{pq} |β_p⟩ D_pq ⟨β_q|` does not:
//! `i[V_NL, r]` is `∂V_NL(k)/∂k`, and with the projector columns of
//! `qemicore_pw::hamiltonian`,
//!
//! ```text
//! ⟨k+G|β⟩ = (4π/√Ω) (−i)^l R_lm(k+G) g(|k+G|) exp(−i(k+G)·τ) ,
//! ∂⟨k+G|β⟩/∂k_a = (4π/√Ω) (−i)^l exp(−i(k+G)·τ)
//!                 [∂_a(R_lm g) − i τ_a R_lm g] ,
//! ∂_a(R_lm g) = (∂_a R_lm) g + R_lm g′(|k+G|) (k+G)_a/|k+G| ,
//! ```
//!
//! so that `⟨u_n|∂_a V_NL|u_m⟩ = Σ_{pq} D_pq (⟨u_n|∂_a β_p⟩⟨β_q|u_m⟩ +
//! ⟨u_n|β_p⟩⟨∂_a β_q|u_m⟩)`. For norm-conserving pseudopotentials this term
//! is not small — for silicon it changes the long-wavelength polarisation by
//! a tenth — and dropping it is a different, wrong, operator.
//!
//! # Where the Hamiltonian comes from
//!
//! The projectors are rebuilt from the species and sites a Bloch set from
//! [`crate::bloch::run`] carries, with the same radial transforms, harmonics
//! and couplings as the plane-wave engine, on the plane waves of the Bloch
//! set itself. States supplied through [`crate::bloch::Bloch::new`] carry no
//! atoms and no Hamiltonian; for them only the local term is returned and
//! [`Velocity::nonlocal`] is `None` — the caller decides whether that is the
//! operator of its states (it is for any multiplicative potential).
//!
//! # Use
//!
//! First-order perturbation theory gives the overlap of periodic parts at
//! neighbouring k, `⟨u_nk|u_m,k+q⟩ = q·v_nm/(ε_mk − ε_nk) + O(q²)` for
//! `ε_n ≠ ε_m`, which is what [`crate::head`] needs for the limit `q → 0` of
//! the polarisation.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pw::species::{MAX_L, solid_harmonics};
use qemicore_tensor::complex::Complex;

use crate::{
    bloch::{Atoms, Bloch},
    linear::{dot3, invalid, unsupported},
};

/// Velocity matrix elements among the lowest bands at one mesh point.
#[derive(Debug, Clone, PartialEq)]
pub struct Velocity {
    /// The mesh point.
    pub kpoint: usize,
    /// Number of bands `B`.
    pub bands: usize,
    /// `local[n * B + m]` is `⟨u_n|(−i∇ + k)|u_m⟩`, Cartesian, in Bohr⁻¹.
    pub local: Vec<[Complex; 3]>,
    /// `nonlocal[n * B + m]` is `⟨u_n|∂V_NL(k)/∂k|u_m⟩` in Hartree Bohr;
    /// `None` for states that carry no atoms.
    pub nonlocal: Option<Vec<[Complex; 3]>>,
}

impl Velocity {
    /// `v_nm`: the local term plus the nonlocal one where it exists.
    #[must_use]
    pub fn element(&self, n: usize, m: usize) -> [Complex; 3] {
        let index = n * self.bands + m;
        let local = self.local[index];
        match &self.nonlocal {
            Some(nonlocal) => std::array::from_fn(|a| local[a] + nonlocal[index][a]),
            None => local,
        }
    }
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

/// `Σ_G a_G* b_G` in basis order.
fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

/// Projections of every band on one projector column and on its three
/// k-derivatives: `(⟨β|u_n⟩, [⟨∂_a β|u_n⟩; 3])` per band.
type Projections = Vec<(Complex, [Complex; 3])>;

/// The nonlocal term of the velocity among `bands` states of mesh point `k`.
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
fn nonlocal_part(
    ctx: &Ctx,
    bloch: &Bloch,
    atoms: &Atoms,
    k: usize,
    bands: usize,
    q: &[[f64; 3]],
) -> Result<Vec<[Complex; 3]>> {
    let cell = bloch.cell();
    let kpoint = bloch.kpoint(k);
    let modes = bloch.modes(k);
    let lengths: Vec<f64> = q.iter().map(|&v| dot3(v, v).sqrt()).collect();
    let prefactor = 4.0 * std::f64::consts::PI / cell.volume().sqrt();
    let mut out = vec![[Complex::ZERO; 3]; bands * bands];
    for site in &atoms.sites {
        ctx.check_cancelled()?;
        let kind = atoms.species.get(site.species).ok_or_else(|| {
            invalid(
                "wannier.atoms",
                "a site names a species the Bloch set does not carry",
            )
        })?;
        let tau = cell.position(site.fractional);
        // exp(−i(k+G)·τ) with (k+G)·τ = 2π Σ (k_a + G_a) f_a.
        let phases: Vec<Complex> = modes
            .iter()
            .map(|n| {
                let mut angle = 0.0;
                for a in 0..3 {
                    angle += (f64::from(n[a]) + kpoint[a]) * site.fractional[a];
                }
                let angle = std::f64::consts::TAU * angle;
                Complex::new(angle.cos(), -angle.sin())
            })
            .collect();
        // One entry per (channel, m), in the engine's order.
        let mut columns: Vec<(usize, usize, usize, Projections)> = Vec::new();
        for (channel, projector) in kind.projectors().iter().enumerate() {
            let l = projector.l;
            if l > MAX_L {
                return Err(unsupported(
                    format!("a velocity operator with a projector of l = {l}"),
                    "projectors are expanded for l up to 2",
                ));
            }
            let radial: Vec<(f64, f64)> = lengths
                .iter()
                .map(|&length| {
                    (
                        kind.projector_form(channel, length),
                        kind.projector_form_derivative(channel, length),
                    )
                })
                .collect();
            let harmonics: Vec<Vec<(f64, [f64; 3])>> =
                q.iter().map(|&v| solid_harmonics(l, v)).collect();
            let turn = turn(l);
            for m in 0..=2 * l {
                let mut value = Vec::with_capacity(q.len());
                let mut slope: [Vec<Complex>; 3] =
                    std::array::from_fn(|_| Vec::with_capacity(q.len()));
                for g in 0..q.len() {
                    let (g_value, g_slope) = radial[g];
                    let (harmonic, gradient) = harmonics[g][m];
                    let phase = (phases[g] * turn).scale(prefactor);
                    let product = harmonic * g_value;
                    value.push(phase.scale(product));
                    for a in 0..3 {
                        // The radial factor has no direction at k+G = 0,
                        // where its slope vanishes.
                        let along = if lengths[g] > 0.0 {
                            g_slope * q[g][a] / lengths[g]
                        } else {
                            0.0
                        };
                        let derivative = gradient[a] * g_value + harmonic * along;
                        slope[a].push(phase * Complex::new(derivative, -tau[a] * product));
                    }
                }
                let projections = (0..bands)
                    .map(|n| {
                        let c = bloch.coefficients(k, n);
                        (
                            inner(&value, c),
                            std::array::from_fn(|a| inner(&slope[a], c)),
                        )
                    })
                    .collect();
                columns.push((channel, l, m, projections));
            }
        }
        for (channel, l, m, left) in &columns {
            for (other, partner_l, partner_m, right) in &columns {
                let d = kind.coupling(*channel, *other);
                if d == 0.0 || partner_l != l || partner_m != m {
                    continue;
                }
                for n in 0..bands {
                    for mm in 0..bands {
                        let slot = &mut out[n * bands + mm];
                        for a in 0..3 {
                            // ⟨u_n|∂β_p⟩⟨β_q|u_m⟩ + ⟨u_n|β_p⟩⟨∂β_q|u_m⟩.
                            let term = left[n].1[a].conj() * right[mm].0
                                + left[n].0.conj() * right[mm].1[a];
                            slot[a] += term.scale(d);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The velocity matrix elements among the lowest `bands` bands at mesh point
/// `k` of `bloch`: the local term always, the nonlocal term when the states
/// carry the atoms of their pseudopotential (see the module docs).
///
/// # Errors
/// Refuses a mesh point or band count outside the Bloch set, a site naming a
/// species that is not carried and a projector with `l` above two;
/// propagates memory exhaustion and cancellation.
pub fn run(ctx: &Ctx, bloch: &Bloch, k: usize, bands: usize) -> Result<Velocity> {
    ctx.check_cancelled()?;
    if k >= bloch.kpoints() || bands == 0 || bands > bloch.bands() {
        return Err(invalid(
            "wannier.velocity",
            format!(
                "mesh point {k} and {bands} bands must lie inside the {} points and {} bands of the Bloch set",
                bloch.kpoints(),
                bloch.bands()
            ),
        ));
    }
    let cell = bloch.cell();
    let kpoint = bloch.kpoint(k);
    let modes = bloch.modes(k);
    // The plane waves, one projector column with its three derivatives and
    // the harmonics of one channel are held at a time.
    ctx.memory()
        .check((modes.len() as u64).saturating_mul(24 + 4 * 16 + 5 * 32 + 16))?;
    let q: Vec<[f64; 3]> = modes
        .iter()
        .map(|n| cell.reciprocal(std::array::from_fn(|a| f64::from(n[a]) + kpoint[a])))
        .collect();
    let mut local = vec![[Complex::ZERO; 3]; bands * bands];
    for n in 0..bands {
        let left = bloch.coefficients(k, n);
        for m in 0..bands {
            let right = bloch.coefficients(k, m);
            let mut total = [Complex::ZERO; 3];
            for ((a, b), v) in left.iter().zip(right).zip(&q) {
                let product = a.conj() * *b;
                for axis in 0..3 {
                    total[axis] += product.scale(v[axis]);
                }
            }
            local[n * bands + m] = total;
        }
    }
    let nonlocal = match bloch.atoms() {
        Some(atoms) => Some(nonlocal_part(ctx, bloch, atoms, k, bands, &q)?),
        None => None,
    };
    Ok(Velocity {
        kpoint: k,
        bands,
        local,
        nonlocal,
    })
}
