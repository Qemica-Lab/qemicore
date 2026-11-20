//! Compact Cartesian electric multipoles of ranks 1 through 12.
//!
//! For a supplied spin-summed density, raw components are
//! `M_abc = Σ_A Z_A (R_A-O)^[a,b,c] − Tr(P ⟨(r-O)^[a,b,c]⟩)`.
//! The traceless convention is fixed by
//! `Q:n^l = ∫ ρ_charge(r) |r-O|^l P_l(n·(r-O)/|r-O|) dr`
//! for a unit direction n. Equivalently Q is `(2l−1)!!/l!` times the
//! symmetric traceless projection of M: the Buckingham normalization used by
//! the existing quadrupole, octupole and hexadecapole APIs.
//!
//! We derive the projection by expanding the Legendre Rodrigues formula
//! ([NIST DLMF §18.5(ii)](https://dlmf.nist.gov/18.5#ii)) and collecting
//! coefficients of the homogeneous polynomial in n. Only `(l+1)(l+2)/2`
//! components are stored, not `3^l`. High-rank cancellation and basis error
//! remain ordinary floating-point/scientific limitations, not certified bounds.

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{
    IntegralEngine, MAX_CARTESIAN_MOMENT_RANK, OneElectronOperator, operator::MolecularOperator,
};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::dual::Real;
use qemicore_tensor::operator::OneBody;
use qemicore_tensor::{reduce, workspace::Reservation};

/// Versioned normalization and compact component convention.
pub const CONVENTION: &str = "cartesian-buckingham-legendre/1";

pub mod directional;
pub mod owned;

/// One permutation-independent Cartesian component, in `e·a₀^rank`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultipoleComponent {
    /// Counts of x, y and z indices. For example `[3,1,1]` means xxxyz.
    pub powers: [u8; 3],
    /// Raw charge moment, without a multinomial factor.
    pub raw_au: f64,
    /// Buckingham traceless tensor component, without a multinomial factor.
    pub traceless_au: f64,
}

/// A symmetric multipole with an explicit origin and compact components.
#[derive(Debug, Clone, PartialEq)]
pub struct Multipole {
    rank: u8,
    origin: Point,
    components: Vec<MultipoleComponent>,
}

impl Multipole {
    /// Tensor rank, between one and [`MAX_CARTESIAN_MOMENT_RANK`].
    pub fn rank(&self) -> u8 {
        self.rank
    }

    /// Origin in bohr, in the input coordinate frame.
    pub fn origin(&self) -> Point {
        self.origin
    }

    /// Unique components in descending x-power, then descending y-power order.
    /// At rank two this is xx, xy, xz, yy, yz, zz. These are tensor components,
    /// not polynomial coefficients: contraction requires multinomial weights.
    pub fn components(&self) -> &[MultipoleComponent] {
        &self.components
    }

    /// Look up a component by index counts; wrong total rank returns `None`.
    pub fn component(&self, powers: [u8; 3]) -> Option<&MultipoleComponent> {
        if powers.into_iter().map(u16::from).sum::<u16>() != u16::from(self.rank) {
            return None;
        }
        self.components.get(index(self.rank, powers))
    }
}

/// Evaluate one rank at an explicitly chosen origin, in native atomic units.
///
/// Geometry and basis centres are translated before integration, avoiding a
/// subtraction of large global-origin moments. One AO integral matrix is held
/// at a time; no ERIs, external data or SCF calculation are required. The
/// origin need not coincide with an atom. All-electron nuclear charges are
/// used: an ECP density is not supplemented with missing core electrons.
/// Density representability, basis convergence and physical error are not
/// certified. Existing automatic workflow multipoles are unchanged.
///
/// # Errors
/// Refuses ranks outside 1–12, malformed basis/density/geometry and nonfinite
/// arithmetic. Propagates memory, cancellation and integral-engine errors.
#[allow(
    clippy::too_many_lines,
    reason = "admission, translated integration and projection are one bounded operation"
)]
pub fn multipole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    rank: u8,
    origin: Point,
) -> Result<Multipole> {
    ctx.check_cancelled()?;
    if !(1..=MAX_CARTESIAN_MOMENT_RANK).contains(&rank) {
        return Err(invalid("rank", "expected a rank from 1 through 12"));
    }
    mol.validate()?;
    if coords(origin).iter().any(|v| !v.is_finite()) {
        return Err(invalid("origin", "expected finite coordinates in bohr"));
    }
    let (n, copies) = validate_basis(ctx, basis, mol.atoms.len())?;
    if n == 0
        || density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-9)
    {
        return Err(invalid(
            "density",
            "expected a finite symmetric matrix matching a nonempty basis",
        ));
    }
    let matrix_bytes = (n as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| invalid("basis", "AO matrix storage overflows"))?;
    // Reserve copies and reduction partials. Native engines admit their matrix
    // separately. The combined check also covers sub-threshold allocations.
    let scratch = copies
        .checked_add(std::mem::size_of_val(mol.atoms.as_slice()) as u64)
        .and_then(|v| v.checked_add(16 * mol.atoms.len().div_ceil(reduce::TILE) as u64))
        .and_then(|v| v.checked_add(matrix_bytes / reduce::TILE as u64 + 16_384))
        .ok_or_else(|| invalid("basis", "workspace storage overflows"))?;
    ctx.memory().check(
        scratch
            .checked_add(matrix_bytes)
            .ok_or_else(|| invalid("basis", "workspace storage overflows"))?,
    )?;
    let _reservation = Reservation::new(ctx, scratch)?;
    let shift = |p: Point| Point::bohr(p.x - origin.x, p.y - origin.y, p.z - origin.z);
    let mut centred_mol = mol.clone();
    let mut centred_basis = basis.clone();
    for atom in &mut centred_mol.atoms {
        atom.position = shift(atom.position);
        if coords(atom.position).iter().any(|v| !v.is_finite()) {
            return Err(nonfinite());
        }
    }
    for shell in &mut centred_basis.shells {
        shell.center = shift(shell.center);
        if coords(shell.center).iter().any(|v| !v.is_finite()) {
            return Err(nonfinite());
        }
    }
    let representation = GaussianBasis::new(ctx, &centred_basis)?;
    let mut raw = Vec::with_capacity(component_count(rank));
    // At most 1024 nuclear terms on the stack, plus fixed-order partials.
    let mut terms = [0.0; reduce::TILE];
    let mut partials = Vec::with_capacity(mol.atoms.len().div_ceil(reduce::TILE));
    for powers in compositions(rank) {
        ctx.check_cancelled()?;
        partials.clear();
        for atoms in centred_mol.atoms.chunks(reduce::TILE) {
            ctx.check_cancelled()?;
            for (slot, atom) in terms.iter_mut().zip(atoms) {
                *slot = f64::from(atom.z) * monomial(coords(atom.position), powers);
            }
            partials.push(reduce::sum(&terms[..atoms.len()]));
        }
        let nuclear = reduce::sum(&partials);
        let integral = MolecularOperator::new(
            representation,
            &centred_mol,
            engine,
            OneElectronOperator::CartesianMoment(powers),
        )
        .matrix(ctx)?;
        if integral.rows() != n || integral.cols() != n || !integral.all_finite() {
            return Err(nonfinite());
        }
        let value = nuclear - reduce::dot(density.as_slice(), integral.as_slice());
        if !value.is_finite() {
            return Err(nonfinite());
        }
        raw.push(value);
    }
    let traceless = project(ctx, rank, &raw)?;
    if traceless.iter().any(|v| !v.is_finite()) {
        return Err(nonfinite());
    }
    let components = compositions(rank)
        .zip(raw)
        .zip(traceless)
        .map(|((powers, raw_au), traceless_au)| MultipoleComponent {
            powers,
            raw_au,
            traceless_au,
        })
        .collect();
    Ok(Multipole {
        rank,
        origin,
        components,
    })
}

fn validate_basis(ctx: &Ctx, basis: &BasisSet, atoms: usize) -> Result<(usize, u64)> {
    let mut n = 0_u64;
    let mut bytes = std::mem::size_of_val(basis.shells.as_slice()) as u64 + basis.name.len() as u64;
    for shell in &basis.shells {
        ctx.check_cancelled()?;
        if shell.atom >= atoms
            || shell.exponents.is_empty()
            || shell.exponents.len() != shell.coefficients.len()
            || shell.exponents.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || shell.coefficients.iter().any(|v| !v.is_finite())
            || coords(shell.center).iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "basis",
                "invalid shell owner, primitives or centre",
            ));
        }
        let l = u64::from(shell.l);
        let size = if shell.pure {
            Some(2 * l + 1)
        } else {
            (l + 1).checked_mul(l + 2).map(|v| v / 2)
        };
        n = size
            .and_then(|s| n.checked_add(s))
            .ok_or_else(|| invalid("basis", "basis dimension overflows"))?;
        bytes = bytes
            .checked_add(std::mem::size_of_val(shell.exponents.as_slice()) as u64)
            .and_then(|v| {
                v.checked_add(std::mem::size_of_val(shell.coefficients.as_slice()) as u64)
            })
            .ok_or_else(|| invalid("basis", "basis storage overflows"))?;
    }
    Ok((
        usize::try_from(n).map_err(|_| invalid("basis", "basis dimension overflows"))?,
        bytes,
    ))
}

fn coords(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn monomial<T: Real>(r: [T; 3], powers: [u8; 3]) -> T {
    let mut value = T::ONE;
    for d in 0..3 {
        for _ in 0..powers[d] {
            value *= r[d];
        }
    }
    value
}

fn component_count(rank: u8) -> usize {
    (usize::from(rank) + 1) * (usize::from(rank) + 2) / 2
}

fn compositions(rank: u8) -> impl Iterator<Item = [u8; 3]> {
    (0..=rank)
        .rev()
        .flat_map(move |x| (0..=rank - x).rev().map(move |y| [x, y, rank - x - y]))
}

fn index(rank: u8, p: [u8; 3]) -> usize {
    let tail = usize::from(rank - p[0]);
    tail * (tail + 1) / 2 + usize::from(p[2])
}

fn factorial(n: u8) -> f64 {
    (1..=n).map(f64::from).product()
}

fn multinomial(p: [u8; 3]) -> f64 {
    factorial(p.into_iter().sum()) / p.into_iter().map(factorial).product::<f64>()
}

/// Expand Σ_k c_lk (n²)^k ∫(r²)^k(n·r)^(l−2k)ρ dr. The coefficient of
/// n^[a,b,c] divided by multinomial(l;a,b,c) is the tensor component.
/// c_lk = (−1)^k (2l−2k)! / (2^l k! (l−k)! (l−2k)!).
fn project<T: Real>(ctx: &Ctx, rank: u8, raw: &[T]) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(component_count(rank));
    for p in compositions(rank) {
        ctx.check_cancelled()?;
        let mut contributions = [T::ZERO; 91];
        let mut count = 0;
        for k in 0..=rank / 2 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let coefficient = sign * factorial(2 * rank - 2 * k)
                / (2.0_f64.powi(i32::from(rank))
                    * factorial(k)
                    * factorial(rank - k)
                    * factorial(rank - 2 * k));
            for a in compositions(k) {
                if (0..3).any(|d| 2 * a[d] > p[d]) {
                    continue;
                }
                let b = [0, 1, 2].map(|d| p[d] - 2 * a[d]);
                let mut traces = [T::ZERO; 28]; // k<=6: at most 28 components
                let mut trace_count = 0;
                for t in compositions(k) {
                    let r = [0, 1, 2].map(|d| b[d] + 2 * t[d]);
                    traces[trace_count] = raw[index(rank, r)] * T::from_f64(multinomial(t));
                    trace_count += 1;
                }
                contributions[count] = reduce::sum_real(&traces[..trace_count])
                    * T::from_f64(coefficient * multinomial(a) * multinomial(b) / multinomial(p));
                count += 1;
            }
        }
        out.push(reduce::sum_real(&contributions[..count]));
    }
    Ok(out)
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("props.multipole.{field}"),
        message: message.into(),
    }
}

fn nonfinite() -> QError {
    QError::Numeric {
        operation: "props::multipole".into(),
        message: "nonfinite moment arithmetic or invalid integral matrix".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    fn legendre(rank: u8, x: f64) -> f64 {
        let (mut previous, mut current) = (1.0, x);
        for l in 2..=rank {
            let next =
                (f64::from(2 * l - 1) * x * current - f64::from(l - 1) * previous) / f64::from(l);
            previous = current;
            current = next;
        }
        current
    }

    #[test]
    fn all_ranks_match_legendre_directional_contractions() {
        let ctx = Ctx::new();
        let r = [0.3_f64, -0.4, 0.8];
        let radius = reduce::dot(&r, &r).sqrt();
        for rank in 1..=MAX_CARTESIAN_MOMENT_RANK {
            let raw: Vec<_> = compositions(rank).map(|p| monomial(r, p)).collect();
            let tensor = project(&ctx, rank, &raw).unwrap();
            for n in [
                [0.0, 0.0, 1.0],
                [0.6, 0.0, 0.8],
                [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
            ] {
                let terms: Vec<_> = compositions(rank)
                    .zip(&tensor)
                    .map(|(p, &q)| multinomial(p) * q * monomial(n, p))
                    .collect();
                let expected =
                    radius.powi(i32::from(rank)) * legendre(rank, reduce::dot(&r, &n) / radius);
                assert!(
                    (reduce::sum(&terms) - expected).abs() < 2e-11,
                    "rank {rank}"
                );
            }
        }
    }

    #[test]
    fn general_tensor_projection_has_every_pair_trace_zero() {
        let ctx = Ctx::new();
        for rank in 2..=MAX_CARTESIAN_MOMENT_RANK {
            // Arbitrary symmetric input, not restricted to a single outer product.
            let raw: Vec<_> = (0..component_count(rank))
                .map(|i| (i as f64 + 0.7).sin())
                .collect();
            let tensor = project(&ctx, rank, &raw).unwrap();
            for p in compositions(rank - 2) {
                let trace = [0, 1, 2].map(|d| {
                    let mut q = p;
                    q[d] += 2;
                    tensor[index(rank, q)]
                });
                assert!(
                    reduce::sum(&trace).abs() < 2e-10,
                    "rank {rank}, {p:?}: {trace:?}"
                );
            }
        }
    }

    #[test]
    fn scalar_generic_projection_preserves_dual_derivatives() {
        let ctx = Ctx::new();
        let r = [0.3, -0.4, 0.8];
        for rank in [5, 6, 12] {
            let raw: Vec<_> = compositions(rank)
                .map(|p| {
                    monomial(
                        r.map(|v| Dual {
                            value: v,
                            derivative: v,
                        }),
                        p,
                    )
                })
                .collect();
            let tensor = project(&ctx, rank, &raw).unwrap();
            let plain: Vec<_> = raw.iter().map(|v| v.value).collect();
            let expected = project(&ctx, rank, &plain).unwrap();
            for (got, value) in tensor.iter().zip(expected) {
                assert!((got.value - value).abs() < 1e-12);
                // Euler's identity for a homogeneous polynomial of degree rank.
                assert!((got.derivative - f64::from(rank) * value).abs() < 2e-10);
            }
        }
    }
}
