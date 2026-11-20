//! Derivative integrals contracted into nuclear gradients.
//!
//! The layer between the derivative kernels — which produce blocks for a shell
//! pair or quartet — and an SCF gradient, which is a `3N` vector. What lives
//! here is the contraction and the bookkeeping that sends each derivative to the
//! atom whose motion produced it; what does *not* live here is the energy
//! expression, which belongs to whichever method is being differentiated.
//!
//! # Why the two-electron term is never materialized
//!
//! A four-centre derivative array is `3N × nbf⁴`. For water in 6-31G that is
//! already 2 MB and it grows as the fourth power, so the standard approach —
//! and the one taken here — contracts each shell quartet with the density as
//! soon as it is computed and accumulates into the gradient. The array is never
//! formed, so the memory cost is that of the value integrals alone.
//!
//! # Every centre must be credited, not just visited
//!
//! Each shell pair contributes to two centres and each quartet to four, and only
//! the **first** derivative is computed by a kernel call. The other centres are
//! recovered without further kernel calls, but *how* differs between the two
//! cases, and getting it wrong is the mistake this module was written with:
//!
//! * **One-electron.** The second centre's derivative is obtained from
//!   translational invariance — `∂/∂B = −∂/∂A − Σ_C ∂/∂C` — and added
//!   explicitly. Cheap, exact, and it makes the Hellmann–Feynman term's role
//!   visible rather than implicit.
//!
//! * **Two-electron.** All four centres contribute *equally* once summed over
//!   every ordered quartet, provided `Γ` carries the integral's own
//!   permutational symmetry — so the first centre's total is multiplied by four.
//!   See [`two_electron`], where both that symmetrization and this factor were
//!   bugs before a term-by-term comparison against finite differences found
//!   them.
//!
//! The first draft relied on relabeling alone: because every ordered tuple is
//! visited, the sum over first-centre derivatives *equals* the sum over second-
//! centre ones. True, and not the point — the two must be **added**, not
//! interchanged. The result was a gradient exactly one half (one-electron) and
//! one quarter (two-electron) of the truth, which is the kind of error that
//! looks like a units problem and is not.

use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

/// Which one-electron operator to differentiate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneElectron {
    /// `⟨μ|ν⟩`.
    Overlap,
    /// `⟨μ|−½∇²|ν⟩`.
    Kinetic,
    /// `⟨μ|Σ_A −Z_A/|r−A||ν⟩`, including the Hellmann–Feynman term.
    NuclearAttraction,
}

/// Contract a one-electron derivative against a weight matrix.
///
/// Returns `Σ_μν W_μν ∂⟨μ|O|ν⟩/∂R_A` for every atom `A`, in Hartree per Bohr.
///
/// `weight` is the density for the kinetic and nuclear terms and the
/// **energy-weighted** density for the overlap term; this function does not know
/// or care which, because the contraction is the same operation.
///
/// # Errors
/// Returns [`QError::Numeric`] if `weight` is not `nbf × nbf`.
pub fn one_electron(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    operator: OneElectron,
    weight: &Matrix<f64>,
) -> Result<Vec<[f64; 3]>> {
    let nbf = basis.n_functions();
    if weight.rows() != nbf || weight.cols() != nbf {
        return Err(QError::Numeric {
            operation: "gradient/one_electron".into(),
            message: format!(
                "the weight matrix is {}x{}, not {nbf}x{nbf}",
                weight.rows(),
                weight.cols()
            ),
        });
    }
    let offsets = basis.shell_offsets();
    let mut out = vec![[0.0; 3]; mol.len()];

    // Shells in index order, so the sum is a function of the inputs alone
    // rather than of how the work was scheduled.
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            let (oi, oj) = (offsets[i], offsets[j]);

            // The kernel gives the bra derivative; the ket's comes from
            // translational invariance below.
            let (bra, hellmann) = match operator {
                OneElectron::Overlap => (md::overlap_kinetic_derivative_block(si, sj).0, None),
                OneElectron::Kinetic => (md::overlap_kinetic_derivative_block(si, sj).1, None),
                OneElectron::NuclearAttraction => {
                    let (bra, hf) = md::nuclear_derivative_block(si, sj, mol);
                    (bra, Some(hf))
                }
            };

            for (m, row) in (0..si.size()).enumerate() {
                for (n, col) in (0..sj.size()).enumerate() {
                    let w = weight.get(oi + row, oj + col);
                    if w == 0.0 {
                        continue;
                    }
                    let slot = m * sj.size() + n;
                    for axis in 0..3 {
                        // The bra centre, straight from the kernel.
                        out[si.atom][axis] += w * bra[axis][slot];

                        // The ket centre, from translational invariance:
                        // `∂/∂B = −∂/∂A − Σ_C ∂/∂C`. Sliding everything changes
                        // nothing, so the three derivatives sum to zero — which
                        // is asserted as a test in the kernel module and used
                        // here. Omitting this term halves the gradient.
                        let mut ket = -bra[axis][slot];
                        if let Some(hf) = &hellmann {
                            for terms in hf {
                                ket -= terms[axis][slot];
                            }
                        }
                        out[sj.atom][axis] += w * ket;
                    }

                    // The Hellmann-Feynman term belongs to the nucleus whose
                    // charge the operator carries, not to either basis centre.
                    // It is the contribution an implementation forgets, and its
                    // absence would look like a small systematic error rather
                    // than a bug.
                    if let Some(hf) = &hellmann {
                        for (atom, terms) in hf.iter().enumerate() {
                            for axis in 0..3 {
                                out[atom][axis] += w * terms[axis][slot];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Two-electron contribution to a **closed-shell** nuclear gradient.
///
/// Returns `Σ_μνλσ Γ_μνλσ ∂(μν|λσ)/∂R_A` for every atom, where
///
/// ```text
/// Γ_μνλσ = ½ P_μν P_λσ − ⅛ [ P_μλ P_νσ + P_μσ P_νλ ]
/// ```
///
/// is the closed-shell two-particle density factor implied by
/// `E₂ = ½ Σ P_μν P_λσ [(μν|λσ) − ½(μλ|νσ)]` — the convention
/// `two_electron::build_g` uses, quoted rather than paraphrased.
///
/// # Γ is symmetrized, and that is load-bearing
///
/// The obvious factor, `½ P_μν P_λσ − ¼ P_μλ P_νσ`, does **not** have the
/// integral's 8-fold permutational symmetry: swapping `μ↔ν` turns `P_μλ P_νσ`
/// into `P_νλ P_μσ`, a different number. Averaging the exchange term over that
/// swap restores it and leaves the total unchanged, because the two halves are
/// equal once summed over all indices.
///
/// Without that symmetry the canonical-quartet loop below is simply wrong: it
/// visits one ordering and multiplies by a degeneracy, which is only valid if
/// every ordering contributes alike.
///
/// # Canonical quartets, degeneracy, and screening
///
/// The loop runs over canonical quartets — `i ≥ j`, `k ≤ i`, and `l` bounded so
/// each unordered `(ij|kl)` appears once — exactly as the value path does. Each
/// stands for up to eight ordered quartets, and the degeneracy multiplies the
/// whole four-centre contribution rather than any single term.
///
/// Three derivatives are computed per quartet and the fourth comes from
/// `∂/∂A + ∂/∂B + ∂/∂C + ∂/∂D = 0`. Schwarz screening skips quartets whose
/// bound is negligible, with a **tighter threshold than the value path uses**:
/// differentiating brings down a factor of roughly `2a·R`, so an integral that
/// contributes nothing to the energy can still contribute to its gradient.
///
/// # Closed shell only
///
/// The factor above is the restricted one. An unrestricted reference has
/// separate `α` and `β` densities and a different factor; handing this one a UHF
/// density would produce a gradient that looks entirely reasonable and is wrong.
/// `qemicore_scf::grad::analytic` refuses by taking an `RhfResult`.
///
/// # Errors
/// Returns [`QError::Numeric`] if `density` is not `nbf × nbf`, and
/// [`QError::Cancelled`] on cancellation.
pub fn two_electron(ctx: &Ctx, basis: &BasisSet, density: &Matrix<f64>) -> Result<Vec<[f64; 3]>> {
    // Half the total density in each spin channel is what "closed shell" means,
    // so the restricted case is the unrestricted one with `α = β`. Written as a
    // wrapper rather than a second loop: `coulomb_block`'s own header records
    // that duplicating a contraction for a reduced case is "the obvious
    // implementation and the one that drifts".
    let half = scaled(density, 0.5);
    two_electron_unrestricted(ctx, basis, &half, &half)
}

/// Two-electron contribution to an **unrestricted** nuclear gradient.
///
/// `alpha` and `beta` are the two spin densities, each `P = Σ_occ C Cᵀ` with no
/// factor of two. The factor is
///
/// ```text
/// Γ = ½ Pᵀ_μν Pᵀ_λσ − ¼ [ Pᵅ_μλ Pᵅ_νσ + Pᵅ_μσ Pᵅ_νλ + Pᵝ_μλ Pᵝ_νσ + Pᵝ_μσ Pᵝ_νλ ]
/// ```
///
/// with `Pᵀ = Pᵅ + Pᵝ`, symmetrized over the swap that the canonical-quartet loop
/// requires. Coulomb couples the total density to itself because both electrons
/// see the same charge cloud; exchange couples each spin only to itself, which
/// is the whole content of "same-spin exchange".
///
/// Setting `α = β = P/2` recovers the restricted factor exactly, which is what
/// [`two_electron`] does and what a test asserts.
///
/// # Errors
/// Returns [`QError::Numeric`] if either density is not `nbf × nbf`, and
/// [`QError::Cancelled`] on cancellation.
pub fn two_electron_unrestricted(
    ctx: &Ctx,
    basis: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> Result<Vec<[f64; 3]>> {
    two_electron_scaled(ctx, basis, alpha, beta, 1.0)
}

/// As [`two_electron_unrestricted`], with the exchange term scaled.
///
/// `exact_exchange` is the fraction of Hartree–Fock exchange the method carries:
/// `1.0` for Hartree–Fock, `0.0` for a pure functional like SVWN or PBE, and the
/// mixing coefficient for a hybrid — `0.20` for B3LYP, `0.25` for PBE0.
///
/// Scaling rather than branching, because the Coulomb and exchange terms share
/// the whole quartet loop and separating them would evaluate every derivative
/// twice.
///
/// # Errors
/// As [`two_electron_unrestricted`].
pub fn two_electron_scaled(
    ctx: &Ctx,
    basis: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: f64,
) -> Result<Vec<[f64; 3]>> {
    check_square(basis, alpha)?;
    check_square(basis, beta)?;
    let total = sum(alpha, beta);
    let density = &total;
    let shells = &basis.shells;
    let ns = shells.len();
    let offsets = basis.shell_offsets();
    let bounds = md::schwarz_bounds(ctx, basis, ns)?;
    let n_atoms = shells.iter().map(|s| s.atom).max().unwrap_or(0) + 1;

    // Parallel over the canonical bra pairs `(i, j)`, `j ≤ i`. Each task owns a
    // full per-atom accumulator, so no two threads ever write one slot, and the
    // tasks are then summed in pair order — which is what keeps the result
    // bitwise independent of the thread count. The pair is the
    // unit rather than the quartet because a pair's ket loop is thousands of
    // quartets and a task's scheduling cost is paid once; it is the unit
    // rather than the bra shell because the heaviest pairs, high angular
    // momentum on both shells, would otherwise all land in one task.
    //
    // This loop was serial until 2026-09-02, and the profile of a CH₄/cc-pVDZ
    // optimization showed the worker threads idle for 93% of the job.
    let pairs: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let partials: Vec<Result<Vec<[f64; 3]>>> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let mut out = vec![[0.0; 3]; n_atoms];
            for k in 0..=i {
                let l_max = if k == i { j } else { k };
                for l in 0..=l_max {
                    ctx.check_cancelled()?;
                    if bounds[i * ns + j] * bounds[k * ns + l] < GRADIENT_SCREENING {
                        continue;
                    }

                    // Eight orderings collapse to one canonical quartet; how
                    // many are distinct depends on which indices coincide.
                    let degeneracy = f64::from(u8::from(i != j) + 1)
                        * f64::from(u8::from(k != l) + 1)
                        * f64::from(u8::from((i, j) != (k, l)) + 1);

                    let (si, sj, sk, sl) = (&shells[i], &shells[j], &shells[k], &shells[l]);
                    let d_a = md::coulomb_derivative_block(
                        &md::Distribution::pair(si, sj),
                        &md::Distribution::pair(sk, sl),
                    );
                    // `(ji|kl)` — the first two indices come back transposed.
                    let d_b = md::coulomb_derivative_block(
                        &md::Distribution::pair(sj, si),
                        &md::Distribution::pair(sk, sl),
                    );
                    // `(kl|ij)` — bra and ket exchanged.
                    let d_c = md::coulomb_derivative_block(
                        &md::Distribution::pair(sk, sl),
                        &md::Distribution::pair(si, sj),
                    );

                    let (ni, nj, nk, nl) = (si.size(), sj.size(), sk.size(), sl.size());
                    let (oi, oj, ok, ol) = (offsets[i], offsets[j], offsets[k], offsets[l]);

                    for m in 0..ni {
                        for n in 0..nj {
                            for o in 0..nk {
                                for s in 0..nl {
                                    let (mu, nu, lambda, sigma) = (oi + m, oj + n, ok + o, ol + s);
                                    // Coulomb sees the total density; exchange
                                    // sees each spin separately.
                                    let coulomb = density.get(mu, nu) * density.get(lambda, sigma);
                                    let exchange = alpha.get(mu, lambda) * alpha.get(nu, sigma)
                                        + alpha.get(mu, sigma) * alpha.get(nu, lambda)
                                        + beta.get(mu, lambda) * beta.get(nu, sigma)
                                        + beta.get(mu, sigma) * beta.get(nu, lambda);
                                    let factor = degeneracy
                                        * (0.5 * coulomb - 0.25 * exact_exchange * exchange);
                                    if factor == 0.0 {
                                        continue;
                                    }

                                    // Three layouts, one per permutation, exactly
                                    // as `the_four_centre_derivatives_sum_to_zero`
                                    // indexes them — that test is what validates
                                    // these three expressions.
                                    let ia = ((m * nj + n) * nk + o) * nl + s;
                                    let ib = ((n * ni + m) * nk + o) * nl + s;
                                    let ic = ((o * nl + s) * ni + m) * nj + n;

                                    for axis in 0..3 {
                                        let a = d_a[axis][ia];
                                        let b = d_b[axis][ib];
                                        let c = d_c[axis][ic];
                                        // The fourth by translational invariance.
                                        let d = -(a + b + c);
                                        out[si.atom][axis] += factor * a;
                                        out[sj.atom][axis] += factor * b;
                                        out[sk.atom][axis] += factor * c;
                                        out[sl.atom][axis] += factor * d;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(out)
        })
        .collect();

    let mut out = vec![[0.0; 3]; n_atoms];
    for partial in partials {
        for (acc, contribution) in out.iter_mut().zip(&partial?) {
            for axis in 0..3 {
                acc[axis] += contribution[axis];
            }
        }
    }
    Ok(out)
}

/// Schwarz threshold for gradient quartets.
///
/// Tighter than the value path's default, and deliberately. Differentiating a
/// Gaussian brings down a factor of roughly `2a·R`, so the derivative of an
/// integral can exceed the integral itself by an order of magnitude or more —
/// a quartet that contributes nothing to the energy can still contribute to its
/// gradient. Screening a derivative at the value's threshold is the kind of
/// optimization that is invisible until a gradient is quietly wrong in its last
/// digits, which is exactly where a geometry optimization notices.
const GRADIENT_SCREENING: f64 = 1e-14;

/// The unscreened, unsymmetrized two-electron gradient.
///
/// Every ordered quartet, one derivative each, multiplied by four. Kept because
/// it is obviously correct in a way the optimized loop is not: no degeneracy
/// factors, no permuted layouts, no screening. It is the oracle
/// `the_optimized_two_electron_gradient_matches_the_reference` compares against,
/// which is the same shape `two_electron::build_g_reference` takes for the Fock
/// build.
#[cfg(test)]
fn two_electron_reference(
    ctx: &Ctx,
    basis: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> Result<Vec<[f64; 3]>> {
    check_square(basis, alpha)?;
    check_square(basis, beta)?;
    let density = &sum(alpha, beta);
    let shells = &basis.shells;
    let offsets = basis.shell_offsets();
    let mut out = vec![[0.0; 3]; shells.iter().map(|s| s.atom).max().unwrap_or(0) + 1];

    for (i, si) in shells.iter().enumerate() {
        for (j, sj) in shells.iter().enumerate() {
            for (k, sk) in shells.iter().enumerate() {
                for (l, sl) in shells.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let derivative = md::coulomb_derivative_block(
                        &md::Distribution::pair(si, sj),
                        &md::Distribution::pair(sk, sl),
                    );
                    let (ni, nj, nk, nl) = (si.size(), sj.size(), sk.size(), sl.size());
                    let (oi, oj, ok, ol) = (offsets[i], offsets[j], offsets[k], offsets[l]);
                    for m in 0..ni {
                        for n in 0..nj {
                            for o in 0..nk {
                                for s in 0..nl {
                                    let (mu, nu, lambda, sigma) = (oi + m, oj + n, ok + o, ol + s);
                                    let coulomb = density.get(mu, nu) * density.get(lambda, sigma);
                                    let exchange = alpha.get(mu, lambda) * alpha.get(nu, sigma)
                                        + alpha.get(mu, sigma) * alpha.get(nu, lambda)
                                        + beta.get(mu, lambda) * beta.get(nu, sigma)
                                        + beta.get(mu, sigma) * beta.get(nu, lambda);
                                    let factor = 0.5 * coulomb - 0.25 * exchange;
                                    let idx = ((m * nj + n) * nk + o) * nl + s;
                                    for axis in 0..3 {
                                        out[si.atom][axis] += 4.0 * factor * derivative[axis][idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `a + b`, elementwise.
fn sum(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out.set(i, j, a.get(i, j) + b.get(i, j));
        }
    }
    out
}

/// `scale · m`, elementwise.
fn scaled(m: &Matrix<f64>, scale: f64) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            out.set(i, j, scale * m.get(i, j));
        }
    }
    out
}

fn check_square(basis: &BasisSet, density: &Matrix<f64>) -> Result<usize> {
    let nbf = basis.n_functions();
    if density.rows() != nbf || density.cols() != nbf {
        return Err(QError::Numeric {
            operation: "gradient/two_electron".into(),
            message: format!(
                "the density is {}x{}, not {nbf}x{nbf}",
                density.rows(),
                density.cols()
            ),
        });
    }
    Ok(nbf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::io::Format;

    /// **The exchange scale actually reaches the arithmetic.**
    ///
    /// It did not. `exact_exchange` was accepted and ignored for a while, so
    /// every caller got full Hartree–Fock exchange whatever they asked for — and
    /// nothing complained, because an unused *function parameter* is not an
    /// unused variable and neither rustc nor clippy warns about one. The symptom
    /// was a pure-functional gradient wrong by the exchange term, which is a
    /// perfectly plausible-looking number.
    ///
    /// A configurable constant the arithmetic ignores is worse than a hard-coded
    /// one, because it invites a caller to set it and believe the result changed.
    /// The same test exists in `qemicore_resource::qec` for the same reason.
    #[test]
    fn the_exchange_scale_changes_the_answer() {
        let ctx = Ctx::new();
        let mol = qemicore_mol::io::parse(
            "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
            Format::Xyz,
            0,
            1,
        )
        .expect("mol");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let nbf = basis.n_functions();
        let mut density = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..nbf {
                let value = 0.1 * ((mu * 7 + nu * 3) % 5) as f64 - 0.2;
                density.set(mu, nu, value);
                density.set(nu, mu, value);
            }
        }

        let none = two_electron_scaled(&ctx, &basis, &density, &density, 0.0).expect("none");
        let half = two_electron_scaled(&ctx, &basis, &density, &density, 0.5).expect("half");
        let full = two_electron_scaled(&ctx, &basis, &density, &density, 1.0).expect("full");

        let differs = |a: &[[f64; 3]], b: &[[f64; 3]]| {
            a.iter()
                .zip(b)
                .flat_map(|(x, y)| x.iter().zip(y))
                .any(|(p, q)| (p - q).abs() > 1e-8)
        };
        assert!(differs(&none, &full), "the scale must reach the arithmetic");
        assert!(differs(&none, &half));
        assert!(differs(&half, &full));

        // ...and it is linear in the scale, which is what "a fraction of exact
        // exchange" means. A parameter that changed the answer *some* way would
        // pass the assertions above.
        for (atom, ((n, h), f)) in none.iter().zip(&half).zip(&full).enumerate() {
            for axis in 0..3 {
                let interpolated = 0.5 * (n[axis] + f[axis]);
                assert!(
                    (h[axis] - interpolated).abs() < 1e-12,
                    "atom {atom} axis {axis}: half-exchange is {} where linear \
                     interpolation gives {interpolated}",
                    h[axis]
                );
            }
        }
    }

    /// **The optimized loop equals the obvious one.**
    ///
    /// The reference visits every ordered quartet and takes one derivative; the
    /// production loop visits canonical quartets, multiplies by a degeneracy,
    /// computes three derivatives and infers the fourth, and screens. Those are
    /// different enough that agreement is a real check on all four of those
    /// changes at once — a wrong degeneracy, a transposed layout, or a
    /// too-aggressive screen each break it.
    #[test]
    fn the_optimized_two_electron_gradient_matches_the_reference() {
        let ctx = Ctx::new();
        for (geometry, basis_name) in [
            ("2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G"),
            (
                "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                "STO-3G",
            ),
            // Spherical, so the pure transform is exercised on both paths.
            // H2 rather than HF: the reference is O(shells^4) with three kernel
            // calls each, and a d shell made this case alone a 50-second test.
            ("2\n\nH 0 0 0\nH 0 0 0.74\n", "cc-pVDZ"),
        ] {
            let mol = qemicore_mol::io::parse(geometry, Format::Xyz, 0, 1).expect("mol");
            let basis = BasisSet::build(basis_name, &mol).expect("basis");

            // An arbitrary symmetric density: this contraction does not care
            // whether it is converged, only that it is a density.
            let nbf = basis.n_functions();
            let mut density = Matrix::zeros(nbf, nbf);
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let value = 0.1 * ((mu * 7 + nu * 3) % 5) as f64 - 0.2;
                    density.set(mu, nu, value);
                    density.set(nu, mu, value);
                }
            }

            let half = scaled(&density, 0.5);
            let fast = two_electron(&ctx, &basis, &density).expect("optimized");
            let slow = two_electron_reference(&ctx, &basis, &half, &half).expect("reference");
            for (atom, (f, s)) in fast.iter().zip(&slow).enumerate() {
                for axis in 0..3 {
                    assert!(
                        (f[axis] - s[axis]).abs() < 1e-10,
                        "{basis_name} atom {atom} axis {axis}: optimized {:.12e} vs \
                         reference {:.12e}",
                        f[axis],
                        s[axis]
                    );
                }
            }
        }
    }
}
