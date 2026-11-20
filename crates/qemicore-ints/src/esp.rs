//! The electrostatic potential of an electron density, sampled at points.
//!
//! One quantity: `Σ_μν P_μν ⟨μ| 1/|r − C| |ν⟩` at each probe point `C`. That is
//! the *magnitude* of the electrons' contribution, positive because the density
//! is; the caller subtracts it from the nuclei's `Σ_A Z_A/|C − R_A|` to get the
//! molecular electrostatic potential. Keeping the sign out here means the one
//! place the electron's charge is written down is the property layer, where a
//! reader can see it beside the nuclear term it cancels against.
//!
//! # Why this is not a matrix
//!
//! The obvious implementation asks the engine for a nuclear-attraction matrix
//! with a single unit charge at `C` and traces it against the density, once per
//! point. That is `n²` numbers per point to produce one, and it rebuilds the
//! Hermite expansion of every primitive pair for every point — thousands of
//! times over, for a grid that is deliberately dense. This routine turns the
//! loops inside out: the expansion is built once per primitive pair and reused
//! across a chunk of points, and the density is contracted into the block
//! before it is stored, so nothing of size `n²` is ever held.
//!
//! # Determinism
//!
//! The accumulation order is fixed by construction — chunk, then shell pair in
//! index order, then primitive pair — and does not depend on the point count,
//! the chunk size or the thread count, because there are no threads here. Two
//! runs on the same input give bit-identical potentials, which is what lets the
//! fitted charges downstream be compared between runs at all.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use crate::backend::native::{check_angular_momentum, potential_blocks};

/// Points evaluated per pass over the shell pairs.
///
/// The scratch a pass holds is `CHUNK × cart_i × cart_j`, so this bounds it at
/// a few hundred kilobytes for the largest shell pair this engine admits. The
/// cost of a smaller chunk is rebuilding the Hermite tables once more per pass;
/// the cost of a larger one is scratch that stops fitting in cache. Neither
/// changes the answer — the sum over primitives inside a point is untouched by
/// how the points are grouped — so this is a performance constant, not a
/// numerical one.
pub(crate) const CHUNK: usize = 256;

/// Conservative output and scratch bytes for [`electron_potential`].
///
/// Includes the full electronic output, shell offsets, the maximum serial
/// shell-pair chunk, Cartesian/pure transforms, Hermite/R/Boys tables and cold
/// Boys initialization. Primitive pairs do not retain simultaneous tables.
/// Caller-owned basis, density, probe coordinates and later text are additional.
/// This validates and quotes storage; it neither reserves memory nor changes
/// the evaluator's admission policy. A caller must retain a reservation through
/// evaluation and ownership of the returned values. Not a process-RSS bound.
///
/// # Errors
/// Refuses malformed native bases, checked size overflow and cancellation.
pub fn workspace_bytes(ctx: &Ctx, basis: &BasisSet, points: usize) -> Result<u64> {
    crate::backend::native::mcmurchie_davidson::potential_workspace_bytes(ctx, basis, points)
}

/// The electron density's electrostatic potential at each point, in Hartree per
/// unit probe charge.
///
/// `density` is the total (spin-summed) density matrix in the AO basis, the
/// same one the population analysis and the multipoles take.
///
/// # Errors
/// Returns an error if the basis carries angular momentum this engine does not
/// support, or if the calculation is cancelled.
pub fn electron_potential(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
) -> Result<Vec<f64>> {
    check_angular_momentum(basis)?;
    ctx.check_cancelled()?;

    let offsets = basis.shell_offsets();
    let mut out = vec![0.0; points.len()];

    for start in (0..points.len()).step_by(CHUNK) {
        ctx.check_cancelled()?;
        let end = (start + CHUNK).min(points.len());
        let chunk = &points[start..end];

        for (i, si) in basis.shells.iter().enumerate() {
            for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
                let blocks = potential_blocks(si, sj, chunk);
                let (ni, nj) = (si.size(), sj.size());
                let stride = ni * nj;
                // The lower triangle is walked and the off-diagonal counted
                // twice, as every symmetric contraction in this crate does:
                // `P` and the integral are both symmetric in `μν`.
                let factor = if i == j { 1.0 } else { 2.0 };

                for (q, value) in out[start..end].iter_mut().enumerate() {
                    let block = &blocks[q * stride..(q + 1) * stride];
                    let mut acc = 0.0;
                    for m in 0..ni {
                        for k in 0..nj {
                            acc += density.get(offsets[i] + m, offsets[j] + k) * block[m * nj + k];
                        }
                    }
                    *value += factor * acc;
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::native::MdEngine;
    use crate::backend::native::potential_blocks;
    use crate::engine::{Derivative, IntegralEngine, OneElectronOperator};
    use qemicore_basis::Shell;
    use qemicore_mol::{Atom, Molecule, geometry::Point};

    /// Two atoms carrying a `p` and a pure `d` shell, so the block routine is
    /// exercised where the Cartesian-to-pure transform actually does something.
    fn system() -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("atom"),
                Atom::new("H", Point::bohr(1.1, 0.4, -0.7)).expect("atom"),
            ],
            0,
            2,
        )
        .expect("molecule");
        let basis = BasisSet {
            shells: vec![
                Shell::new_pure(2, vec![1.7, 0.5], &[0.6, 0.5], mol.atoms[0].position, 0)
                    .expect("d shell"),
                Shell::new_pure(1, vec![0.9, 0.3], &[0.7, 0.4], mol.atoms[1].position, 1)
                    .expect("p shell"),
            ],
            name: "d and p".to_string(),
        };
        (mol, basis)
    }

    /// The probe integral is the nuclear-attraction integral without its charge.
    ///
    /// Summing the probe over the nuclei with `−Z` has to reproduce the matrix
    /// the core Hamiltonian is built from, which is the one piece of arithmetic
    /// here that is already validated against quadrature and against the
    /// closed-form engine. Anything wrong in the new loop order — a stale
    /// Hermite table, a block written at the wrong point's offset, a transform
    /// applied before the primitives are summed — breaks this and nothing else
    /// in the crate would.
    #[test]
    fn the_probe_integral_is_the_nuclear_attraction_without_its_charge() {
        let (mol, basis) = system();
        let reference = MdEngine::new()
            .one_electron(
                &Ctx::new(),
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .expect("nuclear attraction");

        let nuclei: Vec<[f64; 3]> = mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let offsets = basis.shell_offsets();

        for (i, si) in basis.shells.iter().enumerate() {
            for (j, sj) in basis.shells.iter().enumerate() {
                let blocks = potential_blocks(si, sj, &nuclei);
                let (ni, nj) = (si.size(), sj.size());
                let stride = ni * nj;
                for m in 0..ni {
                    for k in 0..nj {
                        let built: f64 = mol
                            .atoms
                            .iter()
                            .enumerate()
                            .map(|(a, atom)| -f64::from(atom.z) * blocks[a * stride + m * nj + k])
                            .sum();
                        let want = reference.get(offsets[i] + m, offsets[j] + k);
                        assert!(
                            (built - want).abs() < 1e-12,
                            "block ({i},{j}) element ({m},{k}): probe sum {built:.12} against \
                             the nuclear-attraction matrix's {want:.12}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn caller_owned_potential_quote_preserves_native_bits_and_admission() {
        let (_, basis) = system();
        let n = basis.n_functions();
        let density = Matrix::identity(n);
        let points: Vec<_> = (0..=CHUNK)
            .map(|k| [0.2 + k as f64 * 0.01, -0.3, 0.4])
            .collect();
        let expected = electron_potential(&Ctx::new(), &basis, &density, &points).unwrap();
        let quote = workspace_bytes(&Ctx::new(), &basis, points.len()).unwrap();
        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(
            short.reserve_memory(quote).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        for threads in [1, 2, 8] {
            let ctx = Ctx::new().with_memory_limit(quote);
            let held = ctx.reserve_memory(1).unwrap();
            assert_eq!(
                ctx.reserve_memory(quote).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            drop(held);
            let owner = ctx.reserve_memory(quote).unwrap();
            assert_eq!(ctx.memory().used(), quote);
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| electron_potential(&owner, &basis, &density, &points))
                .unwrap();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(ctx.memory().used(), quote, "returned output stays funded");
            drop(actual);
            owner.cancel_token().cancel();
            assert_eq!(
                electron_potential(&owner, &basis, &density, &points)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            drop(owner);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    /// Far away, any charge distribution looks like its total charge.
    ///
    /// `Σ_μν P_μν ⟨μ|1/|r − C||ν⟩ → (Σ_μν P_μν S_μν)/R` as `R → ∞`, for *any*
    /// symmetric `P` — no SCF, no reference value, and no tolerance chosen to
    /// make it pass: the error falls as `1/R²` and the test asserts that it
    /// does, by measuring it at two distances a factor of four apart.
    ///
    /// This is what pins the overall scale, the `2π/p` prefactor and the
    /// normalization, none of which the comparison above can see — that one
    /// shares every one of them with its reference.
    #[test]
    fn far_from_the_density_the_potential_is_its_population_over_the_distance() {
        let (_, basis) = system();
        let n = basis.n_functions();
        let ctx = Ctx::new();

        // An arbitrary symmetric density. Deliberately not an SCF density:
        // the identity holds for any `P` at all, and using a physical one
        // would let a bug that depends on positivity hide.
        let mut density = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let value = 0.3 + 0.1 * ((a * n + b) % 7) as f64;
                density.set(a, b, value);
                density.set(b, a, value);
            }
        }

        let overlap = MdEngine::new()
            .one_electron(
                &ctx,
                &Molecule::new(
                    vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
                    0,
                    2,
                )
                .expect("molecule"),
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        let population: f64 = (0..n)
            .flat_map(|a| (0..n).map(move |b| (a, b)))
            .map(|(a, b)| density.get(a, b) * overlap.get(a, b))
            .sum();

        let mut errors = Vec::new();
        for r in [400.0, 1600.0] {
            let point = [r / 3.0_f64.sqrt(), r / 3.0_f64.sqrt(), r / 3.0_f64.sqrt()];
            let v = electron_potential(&ctx, &basis, &density, &[point]).expect("potential")[0];
            errors.push((v - population / r).abs() * r);
        }

        // The leading correction is the dipole, `μ/R²`, so `R·|error|` itself
        // falls as `1/R`: sixteen times the distance, sixteenth the residual.
        let ratio = errors[0] / errors[1];
        assert!(
            (3.5..4.5).contains(&ratio),
            "the residual beyond the monopole is {:.3e} at R and {:.3e} at 4R, a ratio of \
             {ratio:.3} where a dipole tail demands 4",
            errors[0],
            errors[1]
        );
    }
}
