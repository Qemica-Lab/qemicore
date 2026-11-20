//! The IPEA shift of the CASPT2 zeroth-order Hamiltonian, and the
//! regularisers of its diagonal denominators.
//!
//! # The IPEA shift
//!
//! The diagonal element of the generalised Fock matrix of an active orbital
//! with occupation `D_pp` is `−½(D_pp·IP_p + (2 − D_pp)·EA_p)`, between
//! minus its ionisation potential and minus its electron affinity. An
//! excitation into the orbital should meet `−EA_p` and one out of it
//! `−IP_p`; Ghigo, Malmqvist and Roos replace the unknown `IP_p − EA_p` by
//! one parameter `ε` for every orbital, which raises a denominator by
//!
//! - `½ D_pp ε` for every excitation into the active orbital `p`, and
//! - `½ (2 − D_pp) ε` for every excitation out of it.
//!
//! The modification is defined on the internally contracted functions and
//! not as an operator: with `Ω_μ` the functions of one set of core and
//! external labels, `S` their overlap and `B` the matrix of `H_0 − E_0`
//! among them, `B_μμ` gains `s_μ S_μμ`, where `s_μ` is the sum above over
//! the active indices of `Ω_μ`. It therefore depends on which functions
//! generate the space, on the active orbitals they are written in, and on
//! how linear dependence among them is removed. The choices here are those
//! of the implementation the shift was published with:
//!
//! | class        | generating functions                  | `2 s / ε`               |
//! |--------------|---------------------------------------|-------------------------|
//! | `V(0)_ij,ab` | —                                     | `0`                     |
//! | `V(−1)_i,ab` | `E_at E_bi ± E_bt E_ai`               | `2 − D_t`               |
//! | `V(+1)_ij,a` | `E_ti E_aj ± E_tj E_ai`               | `D_t`                   |
//! | `V(−2)_ab`   | `E_at E_bu ± E_au E_bt`, `t ≥ u`      | `4 − D_t − D_u`         |
//! | `V(+2)_ij`   | `E_ti E_uj ± E_ui E_tj`, `t ≥ u`      | `D_t + D_u`             |
//! | `V(0)_i,a`   | `E_ai E_tu`, `E_ti E_au`              | `2 − D_u + D_t`         |
//! | `V(−1)_a`    | `E_at E_uv`                           | `4 − D_t − D_v + D_u`   |
//! | `V(+1)_i`    | `E_ti E_uv`                           | `2 − D_v + D_t + D_u`   |
//!
//! with only the `+` combination when the two core, or the two external,
//! labels are one orbital, and without the `−` combination for `t = u`. The
//! active orbitals `t, u, v` are the **quasi-canonical** ones, which
//! diagonalise the active block of the generalised Fock matrix, and `D_t`
//! the diagonal of the one-particle density in them. The generating
//! functions are normalised, their overlap is diagonalised and directions
//! under the overlap threshold are discarded — the canonical
//! orthonormalisation `X` of the unit-diagonal overlap — and the shift is
//! `Xᵀ diag(s) X` in the orthonormal functions.
//!
//! The quasi-canonical orbitals are not rotated into: the generating
//! functions are linear combinations of the functions of
//! `mrpt/contracted.rs` in the supplied active orbitals,
//! `E_{t'i} = Σ_t U_{tt'} E_{ti}`, and [`generators`] returns their
//! coefficients over that list. Where the active Fock block has degenerate
//! eigenvalues the quasi-canonical orbitals are not unique and neither is
//! the shifted energy.
//!
//! The rows for `t = u` or `u = v` shift single excitations: `E_at E_uu|0⟩`
//! is a multiple of `E_at|0⟩` whatever `u`, and is shifted by `ε` more than
//! the out-of-`t` term alone. That is the published definition and is kept.
//!
//! # The regularisers
//!
//! [`regularised`] maps one diagonal denominator `Δ` — an eigenvalue of the
//! label-preserving part of `H_0 − E_0` among the functions of one label
//! set — to the denominator the first-order equations are solved with:
//!
//! - imaginary shift `ε` (Forsberg and Malmqvist): `Δ + ε²/Δ`;
//! - `σ^p` regularisation with parameter `ε`, `p = 1, 2` (Battaglia,
//!   Fransén, Fdez. Galván and Lindh): `Δ / (1 − exp(−(|Δ|/ε)^p))`.
//!
//! Both leave large denominators alone and keep small ones away from zero
//! (the first and `σ²` as `ε²/Δ`, `σ¹` as `±ε`).

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

use super::caspt2::Regulariser;
use super::frame::{dot, internal, numeric};
use super::{Class, NORM_THRESHOLD};

/// The quasi-canonical active orbitals of a reference and the shift.
#[derive(Debug)]
pub(super) struct Canonical {
    /// Quasi-canonical active orbitals as columns over the supplied ones.
    rotation: Matrix<f64>,
    /// Diagonal of the spin-summed one-particle density in them.
    occupations: Vec<f64>,
    /// The IPEA shift `ε`, in Hartree.
    shift: f64,
}

impl Canonical {
    /// Diagonalise the active block `fock` of the generalised Fock matrix
    /// and take the diagonal of `density` in its eigenvectors. A block that
    /// is diagonal already is left as it is.
    ///
    /// # Errors
    /// Cancellation and eigensolver failures.
    pub(super) fn new(
        ctx: &Ctx,
        fock: &Matrix<f64>,
        density: &Matrix<f64>,
        shift: f64,
    ) -> Result<Self> {
        let m = fock.rows();
        let mut block = Matrix::square(m);
        let mut diagonal = true;
        for t in 0..m {
            for u in 0..m {
                let value = 0.5 * (fock.get(t, u) + fock.get(u, t));
                block.set(t, u, value);
                diagonal &= t == u || value == 0.0;
            }
        }
        let rotation = if diagonal {
            Matrix::identity(m)
        } else {
            linalg::eigh(ctx, &block)?.1
        };
        let occupations = (0..m)
            .map(|k| {
                let mut value = 0.0;
                for t in 0..m {
                    for u in 0..m {
                        value += rotation.get(t, k) * density.get(t, u) * rotation.get(u, k);
                    }
                }
                value
            })
            .collect();
        Ok(Self {
            rotation,
            occupations,
            shift,
        })
    }
}

/// The generating functions of one class and coincidence pattern: each a
/// row of coefficients over the functions of `mrpt/contracted.rs` in the
/// order they are listed there, with its shift `s`.
#[derive(Debug)]
pub(super) struct Generators {
    rows: Vec<Vec<f64>>,
    shifts: Vec<f64>,
}

/// The generating functions of the module documentation for a class whose
/// two holes (`paired_holes`) or two particles (`paired_particles`) are one
/// orbital, with (`empty`) or without the single excitations listed for a
/// reference without active electrons. `None` when the class is not
/// shifted.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per row of the table; splitting it would hide the table"
)]
pub(super) fn generators(
    canonical: &Canonical,
    class: Class,
    paired_holes: bool,
    paired_particles: bool,
    empty: bool,
) -> Option<Generators> {
    let m = canonical.occupations.len();
    if m == 0 || class == Class::TwoCoreTwoExternal {
        return None;
    }
    let u = |t: usize, k: usize| canonical.rotation.get(t, k);
    let d = |k: usize| canonical.occupations[k];
    let half = 0.5 * canonical.shift;
    let mut rows = Vec::new();
    let mut shifts = Vec::new();
    match class {
        Class::TwoCoreTwoExternal => {}
        Class::CoreTwoExternal | Class::TwoCoreExternal => {
            let out = class == Class::CoreTwoExternal;
            let paired = if out { paired_particles } else { paired_holes };
            for k in 0..m {
                let shift = half * if out { 2.0 - d(k) } else { d(k) };
                if paired {
                    rows.push((0..m).map(|t| u(t, k)).collect());
                    shifts.push(shift);
                } else {
                    for sign in [1.0, -1.0] {
                        let mut row = vec![0.0; 2 * m];
                        for t in 0..m {
                            row[2 * t] = u(t, k);
                            row[2 * t + 1] = sign * u(t, k);
                        }
                        rows.push(row);
                        shifts.push(shift);
                    }
                }
            }
        }
        Class::TwoExternal | Class::TwoCore => {
            let out = class == Class::TwoExternal;
            let paired = if out { paired_particles } else { paired_holes };
            // Position of `(t, u)`, `t ≤ u`, in the list of a paired group.
            let triangular = |t: usize, u: usize| t * m - t * (t + 1) / 2 + u;
            for k in 0..m {
                for l in 0..=k {
                    let shift = half * if out { 4.0 - d(k) - d(l) } else { d(k) + d(l) };
                    if paired {
                        let mut row = vec![0.0; m * (m + 1) / 2];
                        for t in 0..m {
                            for v in 0..m {
                                row[triangular(t.min(v), t.max(v))] += u(t, k) * u(v, l);
                            }
                        }
                        rows.push(row);
                        shifts.push(shift);
                        continue;
                    }
                    for sign in [1.0, -1.0] {
                        if sign < 0.0 && k == l {
                            continue;
                        }
                        let mut row = vec![0.0; m * m];
                        for t in 0..m {
                            for v in 0..m {
                                row[t * m + v] = u(t, k) * u(v, l) + sign * u(v, k) * u(t, l);
                            }
                        }
                        rows.push(row);
                        shifts.push(shift);
                    }
                }
            }
        }
        Class::CoreExternal => {
            let length = 2 * m * m + usize::from(empty);
            for k in 0..m {
                for l in 0..m {
                    for kind in 0..2 {
                        let mut row = vec![0.0; length];
                        for t in 0..m {
                            for v in 0..m {
                                row[2 * (t * m + v) + kind] = u(t, k) * u(v, l);
                            }
                        }
                        rows.push(row);
                        shifts.push(half * (2.0 - d(l) + d(k)));
                    }
                }
            }
            if empty {
                let mut row = vec![0.0; length];
                row[2 * m * m] = 1.0;
                rows.push(row);
                shifts.push(0.0);
            }
        }
        Class::External | Class::Core => {
            let out = class == Class::External;
            let singles = !out && empty;
            let length = m * m * m + if singles { m } else { 0 };
            for k in 0..m {
                for l in 0..m {
                    for n in 0..m {
                        let mut row = vec![0.0; length];
                        for t in 0..m {
                            for v in 0..m {
                                let pair = u(t, k) * u(v, l);
                                for w in 0..m {
                                    row[(t * m + v) * m + w] = pair * u(w, n);
                                }
                            }
                        }
                        rows.push(row);
                        shifts.push(
                            half * if out {
                                4.0 - d(k) - d(n) + d(l)
                            } else {
                                2.0 - d(n) + d(k) + d(l)
                            },
                        );
                    }
                }
            }
            if singles {
                for k in 0..m {
                    let mut row = vec![0.0; length];
                    for t in 0..m {
                        row[m * m * m + t] = u(t, k);
                    }
                    rows.push(row);
                    shifts.push(half * d(k));
                }
            }
        }
    }
    Some(Generators { rows, shifts })
}

/// The IPEA shift of one label set as a matrix among `basis`, an
/// orthonormal basis of the span of its internally contracted functions.
///
/// `functions` are the functions of `mrpt/contracted.rs` for the label set,
/// every one of them, as built and not normalised, in the order listed;
/// `threshold` is the overlap threshold of the calculation.
///
/// # Errors
/// Cancellation, eigensolver failures, and an internal error when the list
/// of functions is not the one the generators were written for.
pub(super) fn matrix(
    ctx: &Ctx,
    generators: &Generators,
    functions: &[Vec<f64>],
    basis: &[&[f64]],
    threshold: f64,
) -> Result<Matrix<f64>> {
    let kept = basis.len();
    let mut out = Matrix::square(kept);
    let length = functions.first().map_or(0, Vec::len);
    if generators
        .rows
        .iter()
        .any(|row| row.len() != functions.len())
    {
        return Err(internal(
            "the IPEA generating functions disagree with the function list",
        ));
    }
    // The generating functions, normalised.
    let mut generated = Vec::new();
    let mut shifts = Vec::new();
    for (row, &shift) in generators.rows.iter().zip(&generators.shifts) {
        ctx.check_cancelled()?;
        let mut vector = vec![0.0; length];
        for (&factor, function) in row.iter().zip(functions) {
            if factor != 0.0 {
                for (value, &x) in vector.iter_mut().zip(function) {
                    *value += factor * x;
                }
            }
        }
        let norm_squared = dot(&vector, &vector);
        if norm_squared > NORM_THRESHOLD {
            let scale = norm_squared.sqrt().recip();
            for x in &mut vector {
                *x *= scale;
            }
            generated.push(vector);
            shifts.push(shift);
        }
    }
    let count = generated.len();
    if count == 0 || kept == 0 {
        return Ok(out);
    }
    let mut overlap = Matrix::square(count);
    for i in 0..count {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let value = dot(&generated[i], &generated[j]);
            overlap.set(i, j, value);
            overlap.set(j, i, value);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &overlap)?;
    // `weights[i][g] = Σ_k ⟨basis_i|φ_k⟩ X_gk` with `φ_k = Σ_g X_gk G_g` and
    // `X = U λ^{-1/2}` over the directions kept.
    let mut weights = vec![vec![0.0; count]; kept];
    for k in (0..count).filter(|&k| values[k] > threshold) {
        ctx.check_cancelled()?;
        let scale = values[k].sqrt().recip();
        let mut function = vec![0.0; length];
        for (g, vector) in generated.iter().enumerate() {
            let factor = vectors.get(g, k) * scale;
            if factor != 0.0 {
                for (value, &x) in function.iter_mut().zip(vector) {
                    *value += factor * x;
                }
            }
        }
        for (row, bra) in weights.iter_mut().zip(basis) {
            let component = dot(bra, &function);
            for (g, weight) in row.iter_mut().enumerate() {
                *weight += component * vectors.get(g, k) * scale;
            }
        }
    }
    for i in 0..kept {
        for j in 0..=i {
            let mut value = 0.0;
            for (g, &shift) in shifts.iter().enumerate() {
                value += shift * weights[i][g] * weights[j][g];
            }
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    Ok(out)
}

/// The denominator the first-order equations are solved with in place of
/// the diagonal denominator `value`.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] for a diagonal denominator the
/// regulariser has no finite image of: zero.
pub(super) fn regularised(regulariser: Regulariser, value: f64) -> Result<f64> {
    let sigma = |parameter: f64, power: i32| {
        let exponent = (value.abs() / parameter).powi(power);
        value / -(-exponent).exp_m1()
    };
    let image = match regulariser {
        Regulariser::None => value,
        Regulariser::Imaginary(shift) => value + shift * shift / value,
        Regulariser::SigmaOne(parameter) => sigma(parameter, 1),
        Regulariser::SigmaTwo(parameter) => sigma(parameter, 2),
    };
    if image.is_finite() {
        Ok(image)
    } else {
        Err(numeric(
            "corr/mrpt/caspt2",
            format!(
                "the diagonal denominator {value:.3e} Eh has no finite regularised image; the \
                 coupled imaginary shift (Shift::Imaginary) is defined for any spectrum"
            ),
        ))
    }
}
