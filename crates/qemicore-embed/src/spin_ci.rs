//! Exact diagonalisation of a spin-orbital Hamiltonian with separate α and
//! β orbitals, and its one- and two-particle densities.
//!
//! `qemicore_corr::casci` takes one set of spatial orbitals shared by both
//! spins, which is what a closed-shell cluster has. An unrestricted cluster
//! has two sets — the α bath is not the β bath — so its Hamiltonian is
//! written over **spin orbitals** instead: `n_α` α orbitals first, then
//! `n_β` β orbitals, one index `P` running over both,
//!
//! ```text
//! H = Σ h_PQ a†_P a_Q + ½ Σ (PQ|RS) a†_P a†_R a_S a_Q,
//! ```
//!
//! with `h` block diagonal and `(PQ|RS)` zero unless `P, Q` share a spin and
//! `R, S` share a spin. A determinant is a bit string over the `n_α + n_β`
//! spin orbitals with `N_α` bits among the first `n_α` and `N_β` among the
//! rest; signs count the occupied spin orbitals below, as in
//! [`crate::rdm::ladder`]. The densities are
//!
//! ```text
//! γ_PQ = ⟨a†_P a_Q⟩,   Γ_PQRS = ⟨a†_P a†_R a_S a_Q⟩,
//! ```
//!
//! so that `E = Σ h γ + ½ Σ (PQ|RS) Γ` with no further factor; this is
//! checked against the eigenvalue on every solve.
//!
//! Dense: the sector matrix is built whole and diagonalised, within the same
//! determinant ceiling as `casci` ([`casci::MAX_DETERMINANTS`]) and at most
//! 32 orbitals of each spin. A ground state degenerate within
//! [`DEGENERACY_TOLERANCE`] is refused, because its densities — and every
//! energy partitioned from them — would depend on which vector of the
//! degenerate space the eigensolver returned. Serial throughout, so the
//! result does not depend on the thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::linear::mebibytes;
use crate::rdm::ladder;

/// Smallest gap between the two lowest eigenvalues, in Hartree, for which
/// the ground state counts as unique.
pub(crate) const DEGENERACY_TOLERANCE: f64 = 1e-8;

/// A spin-orbital Hamiltonian over `blocks[0]` α and `blocks[1]` β orbitals.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpinHamiltonian<'a> {
    /// `h_PQ`, `n × n` for `n = n_α + n_β`, block diagonal.
    pub(crate) one_body: &'a Matrix<f64>,
    /// `(PQ|RS)`, flat `n⁴`, zero across spins within a pair.
    pub(crate) two_body: &'a [f64],
    /// Orbitals of each spin: `[n_α, n_β]`.
    pub(crate) blocks: [usize; 2],
}

/// The ground state in one sector.
#[derive(Debug, Clone)]
pub(crate) struct GroundState {
    /// The lowest eigenvalue.
    pub(crate) energy: f64,
    /// Ascending determinant bit strings.
    pub(crate) determinants: Vec<u64>,
    /// Normalised amplitudes, in `determinants` order.
    pub(crate) coefficients: Vec<f64>,
}

/// Spin-orbital densities.
#[derive(Debug, Clone)]
pub(crate) struct SpinDensities {
    /// `γ_PQ`, `n × n`.
    pub(crate) one: Matrix<f64>,
    /// `Γ_PQRS`, flat `n⁴`, indexed `((P·n + Q)·n + R)·n + S`.
    pub(crate) two: Vec<f64>,
}

impl SpinDensities {
    /// The densities of the determinant with spin-orbital density `d`
    /// (block diagonal, a projector): `γ = d`,
    /// `Γ_PQRS = d_PQ d_RS − d_PS d_RQ`.
    pub(crate) fn from_determinant(d: &Matrix<f64>) -> Self {
        let n = d.rows();
        let mut two = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        two[((p * n + q) * n + r) * n + s] =
                            d.get(p, q) * d.get(r, s) - d.get(p, s) * d.get(r, q);
                    }
                }
            }
        }
        Self {
            one: d.clone(),
            two,
        }
    }

    /// `Σ h γ + ½ Σ (PQ|RS) Γ`, summed serially in index order.
    pub(crate) fn energy(&self, one_body: &Matrix<f64>, two_body: &[f64]) -> f64 {
        let mut one = 0.0;
        for (h, g) in one_body.as_slice().iter().zip(self.one.as_slice()) {
            one += h * g;
        }
        let mut two = 0.0;
        for (v, g) in two_body.iter().zip(&self.two) {
            two += v * g;
        }
        one + 0.5 * two
    }
}

fn unsupported(blocks: [usize; 2], electrons: [usize; 2]) -> QError {
    QError::Unsupported {
        what: format!(
            "exact diagonalisation of {} alpha electrons in {} orbitals and {} beta electrons \
             in {}; the dense solver's ceiling is {} determinants and 32 orbitals per spin",
            electrons[0],
            blocks[0],
            electrons[1],
            blocks[1],
            casci::MAX_DETERMINANTS
        ),
        hint: Some("choose a smaller fragment, or the coupled-cluster or mean-field solver".into()),
    }
}

/// `C(n, k)` as a `u128`, or `None` for `k > n`.
fn choose(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return None;
    }
    let k = k.min(n - k);
    Some((1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128))
}

/// Determinants in the sector, after refusing it above the ceiling.
///
/// # Errors
/// [`QError::Unsupported`] for more than 32 orbitals of a spin, more
/// electrons than orbitals, or more than [`casci::MAX_DETERMINANTS`]
/// determinants.
pub(crate) fn dimension(blocks: [usize; 2], electrons: [usize; 2]) -> Result<usize> {
    if blocks[0] > 32 || blocks[1] > 32 {
        return Err(unsupported(blocks, electrons));
    }
    let count = choose(blocks[0], electrons[0])
        .zip(choose(blocks[1], electrons[1]))
        .map(|(a, b)| a * b);
    match count {
        Some(d) if d <= casci::MAX_DETERMINANTS as u128 => {
            usize::try_from(d).map_err(|_| unsupported(blocks, electrons))
        }
        _ => Err(unsupported(blocks, electrons)),
    }
}

/// Bytes the solve admits: the sector matrix, its eigenvectors and one copy
/// (`3D²`) and the vectors (`8D`), rounded up to a mebibyte.
///
/// # Errors
/// As [`dimension`], and [`QError::InvalidInput`] on overflow.
pub(crate) fn workspace_bytes(blocks: [usize; 2], electrons: [usize; 2]) -> Result<u64> {
    let d = dimension(blocks, electrons)? as u128;
    mebibytes(
        d.checked_mul(d)
            .and_then(|s| s.checked_mul(3))
            .and_then(|s| s.checked_add(d.checked_mul(8)?)),
    )
}

/// Every bit string of `count` bits set among the low `width` bits,
/// ascending.
fn strings(width: usize, count: usize) -> Vec<u64> {
    let mut out = Vec::new();
    if count == 0 {
        out.push(0);
        return out;
    }
    if count > width {
        return out;
    }
    // Gosper's hack: the next larger integer with the same popcount.
    let mut v: u64 = (1_u64 << count) - 1;
    let limit: u64 = if width == 64 {
        u64::MAX
    } else {
        1_u64 << width
    };
    while v < limit {
        out.push(v);
        let c = v & v.wrapping_neg();
        let r = v + c;
        if r == 0 {
            break;
        }
        v = (((r ^ v) >> 2) / c) | r;
    }
    out
}

/// The sector's determinants, ascending.
fn determinants(blocks: [usize; 2], electrons: [usize; 2]) -> Vec<u64> {
    let alpha = strings(blocks[0], electrons[0]);
    let beta = strings(blocks[1], electrons[1]);
    let mut out = Vec::with_capacity(alpha.len() * beta.len());
    for &b in &beta {
        for &a in &alpha {
            out.push(a | (b << blocks[0]));
        }
    }
    out.sort_unstable();
    out
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "embed/spin_ci".into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/spin_ci".into(),
        message,
    }
}

/// The spin orbitals of the spin `orbital` belongs to.
fn same_spin(orbital: usize, blocks: [usize; 2]) -> std::ops::Range<usize> {
    if orbital < blocks[0] {
        0..blocks[0]
    } else {
        blocks[0]..blocks[0] + blocks[1]
    }
}

/// The occupied positions of `state`, ascending.
fn occupied(state: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |&k| state & (1_u64 << k) != 0)
}

/// One operator string applied to a determinant.
#[derive(Debug, Clone, Copy)]
enum Term {
    /// `a†_P a_Q`.
    One(usize, usize),
    /// `a†_P a†_R a_S a_Q`, as `(P, Q, R, S)`.
    Two(usize, usize, usize, usize),
}

/// Visit every non-vanishing `⟨bra| a†_P a_Q |ket⟩` and
/// `⟨bra| a†_P a†_R a_S a_Q |ket⟩` of determinant `state` with spin
/// conserved within each pair: `visit(term, bra, sign)`.
fn excitations(state: u64, blocks: [usize; 2], visit: &mut dyn FnMut(Term, u64, f64)) {
    for q in occupied(state) {
        let Some((after_q, sign_q)) = ladder(state, q, false) else {
            continue;
        };
        for p in same_spin(q, blocks) {
            if let Some((bra, sign_p)) = ladder(after_q, p, true) {
                visit(Term::One(p, q), bra, sign_q * sign_p);
            }
        }
        for s in occupied(after_q) {
            let Some((after_s, sign_s)) = ladder(after_q, s, false) else {
                continue;
            };
            for r in same_spin(s, blocks) {
                let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                    continue;
                };
                for p in same_spin(q, blocks) {
                    if let Some((bra, sign_p)) = ladder(after_r, p, true) {
                        visit(
                            Term::Two(p, q, r, s),
                            bra,
                            sign_q * sign_s * sign_r * sign_p,
                        );
                    }
                }
            }
        }
    }
}

/// Refuse a Hamiltonian whose shapes disagree or that couples the spins.
fn check(h: &SpinHamiltonian<'_>) -> Result<usize> {
    let n = h.blocks[0] + h.blocks[1];
    if h.one_body.rows() != n
        || h.one_body.cols() != n
        || n.checked_pow(4) != Some(h.two_body.len())
    {
        return Err(internal(format!(
            "a spin-orbital Hamiltonian over {n} spin orbitals has a {}x{} one-body matrix and \
             {} two-body elements",
            h.one_body.rows(),
            h.one_body.cols(),
            h.two_body.len()
        )));
    }
    if !h.one_body.all_finite() || h.two_body.iter().any(|v| !v.is_finite()) {
        return Err(numeric("the cluster Hamiltonian is not finite".into()));
    }
    let spin = |p: usize| usize::from(p >= h.blocks[0]);
    for p in 0..n {
        for q in 0..n {
            if spin(p) != spin(q) && h.one_body.get(p, q) != 0.0 {
                return Err(internal("the one-body term couples the spins".into()));
            }
        }
    }
    Ok(n)
}

/// The ground state of `h` with `electrons = [N_α, N_β]`.
///
/// # Errors
/// [`QError::Unsupported`] above the ceiling; [`QError::Numeric`] for a
/// non-finite Hamiltonian, a sector matrix that is not symmetric, or a
/// degenerate ground state; [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`].
pub(crate) fn ground_state(
    ctx: &Ctx,
    h: &SpinHamiltonian<'_>,
    electrons: [usize; 2],
) -> Result<GroundState> {
    ctx.check_cancelled()?;
    let n = check(h)?;
    let d = dimension(h.blocks, electrons)?;
    let _workspace = Reservation::new(ctx, workspace_bytes(h.blocks, electrons)?)?;
    let dets = determinants(h.blocks, electrons);
    if dets.len() != d {
        return Err(internal(format!(
            "{} determinants enumerated for a sector of {d}",
            dets.len()
        )));
    }
    let find = |state: u64| {
        dets.binary_search(&state)
            .map_err(|_| internal("an operator string left the determinant sector".into()))
    };
    let mut matrix = Matrix::zeros(d, d);
    let mut failure = None;
    for (ket, &state) in dets.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut add = |bra: u64, value: f64| match find(bra) {
            Ok(row) => matrix.set(row, ket, matrix.get(row, ket) + value),
            Err(error) => failure = Some(error),
        };
        let mut terms: Vec<(u64, f64)> = Vec::new();
        excitations(state, h.blocks, &mut |term, bra, sign| {
            let value = match term {
                Term::One(p, q) => h.one_body.get(p, q),
                Term::Two(p, q, r, s) => 0.5 * h.two_body[((p * n + q) * n + r) * n + s],
            };
            if value != 0.0 {
                terms.push((bra, sign * value));
            }
        });
        for (bra, value) in terms {
            add(bra, value);
        }
    }
    if let Some(error) = failure {
        return Err(error);
    }
    let scale = matrix.max_abs().max(1.0);
    if !matrix.is_symmetric(1e-10 * scale) {
        return Err(numeric(
            "the cluster's sector matrix is not symmetric: the integrals lack the \
             permutational symmetry of a real Hamiltonian"
                .into(),
        ));
    }
    let matrix = crate::linear::symmetrized(&matrix);
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    if values.len() > 1 && values[1] - values[0] < DEGENERACY_TOLERANCE {
        return Err(numeric(format!(
            "the cluster's ground state is degenerate: the two lowest eigenvalues are \
             {:.12} and {:.12} Eh; its densities, and the energy partitioned from them, \
             would depend on the eigensolver's choice of vector",
            values[0], values[1]
        )));
    }
    let coefficients = vectors.column(0).to_vec();
    if !values[0].is_finite() || coefficients.iter().any(|c| !c.is_finite()) {
        return Err(numeric("the cluster's ground state is not finite".into()));
    }
    Ok(GroundState {
        energy: values[0],
        determinants: dets,
        coefficients,
    })
}

/// Both densities of a ground state over `n` spin orbitals in the
/// spin blocks `blocks`.
///
/// # Errors
/// [`QError::Internal`] for an operator string that leaves the sector, and
/// [`QError::Cancelled`].
pub(crate) fn densities(
    ctx: &Ctx,
    blocks: [usize; 2],
    state: &GroundState,
) -> Result<SpinDensities> {
    let n = blocks[0] + blocks[1];
    let dets = &state.determinants;
    let amplitudes = &state.coefficients;
    let mut one = Matrix::zeros(n, n);
    let mut two = vec![0.0; n * n * n * n];
    let mut failure = None;
    for (ket, &det) in dets.iter().enumerate() {
        ctx.check_cancelled()?;
        let c = amplitudes[ket];
        if c == 0.0 {
            continue;
        }
        let amplitude = |bra: u64| match dets.binary_search(&bra) {
            Ok(index) => Some(amplitudes[index]),
            Err(_) => None,
        };
        let mut lost = false;
        excitations(det, blocks, &mut |term, bra, sign| {
            let Some(b) = amplitude(bra) else {
                lost = true;
                return;
            };
            match term {
                Term::One(p, q) => one.set(p, q, one.get(p, q) + b * c * sign),
                Term::Two(p, q, r, s) => two[((p * n + q) * n + r) * n + s] += b * c * sign,
            }
        });
        if lost {
            failure = Some(internal(
                "an operator string left the determinant sector".into(),
            ));
        }
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(SpinDensities { one, two })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdm;
    use qemicore_corr::active::ActiveHamiltonian;
    use qemicore_corr::casci::Sector;

    /// A real model Hamiltonian over `n` spatial orbitals with the eightfold
    /// integral symmetry and no other structure.
    fn model(n: usize) -> ActiveHamiltonian {
        let mut one_body = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..=p {
                let value =
                    ((1 + p * 3 + q * 5) as f64 * 0.83).sin() - if p == q { 1.0 } else { 0.0 };
                one_body.set(p, q, value);
                one_body.set(q, p, value);
            }
        }
        let mut two_body = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let (a, b) = (p.min(q) + n * p.max(q), r.min(s) + n * r.max(s));
                        let key = a.min(b) + n * n * a.max(b);
                        two_body[((p * n + q) * n + r) * n + s] = 0.3 * (key as f64 * 0.57).cos();
                    }
                }
            }
        }
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        }
    }

    /// The spatial Hamiltonian written over spin orbitals, α block then β.
    fn spin_form(h: &ActiveHamiltonian) -> (Matrix<f64>, Vec<f64>) {
        let n = h.one_body.rows();
        let m = 2 * n;
        let mut one = Matrix::zeros(m, m);
        let mut two = vec![0.0; m * m * m * m];
        for sp in 0..2 {
            for p in 0..n {
                for q in 0..n {
                    one.set(sp * n + p, sp * n + q, h.one_body.get(p, q));
                }
            }
        }
        for s1 in 0..2 {
            for s2 in 0..2 {
                for p in 0..n {
                    for q in 0..n {
                        for r in 0..n {
                            for s in 0..n {
                                let (pp, qq, rr, ss) =
                                    (s1 * n + p, s1 * n + q, s2 * n + r, s2 * n + s);
                                two[((pp * m + qq) * m + rr) * m + ss] =
                                    h.two_body[((p * n + q) * n + r) * n + s];
                            }
                        }
                    }
                }
            }
        }
        (one, two)
    }

    /// A spin-independent Hamiltonian written over spin orbitals has the
    /// eigenvalue `casci` finds for it in the same sector, and its
    /// spin-summed densities are the closed-shell contraction's: `casci` and
    /// `rdm` share no code with this module.
    #[test]
    fn a_spin_independent_hamiltonian_matches_casci_and_its_densities() {
        let ctx = Ctx::new();
        for (n, alpha, beta) in [(3, 1, 1), (4, 2, 2), (4, 2, 1), (3, 3, 2), (4, 1, 3)] {
            let h = model(n);
            let (one, two) = spin_form(&h);
            let problem = SpinHamiltonian {
                one_body: &one,
                two_body: &two,
                blocks: [n, n],
            };
            let ground = ground_state(&ctx, &problem, [alpha, beta]).expect("ground state");
            let reference = casci::run(&ctx, &h, Sector { alpha, beta }).expect("casci");
            assert!(
                (ground.energy - reference.active_energy).abs() < 1e-11,
                "{n} {alpha} {beta}: {} vs {}",
                ground.energy,
                reference.active_energy
            );
            let d = densities(&ctx, [n, n], &ground).expect("densities");
            assert!((d.energy(&one, &two) - ground.energy).abs() < 1e-11);
            let closed = rdm::from_ci(&ctx, n, &reference).expect("closed densities");
            let m = 2 * n;
            for p in 0..n {
                for q in 0..n {
                    let summed = d.one.get(p, q) + d.one.get(n + p, n + q);
                    assert!((summed - closed.one.get(p, q)).abs() < 1e-10);
                    for r in 0..n {
                        for s in 0..n {
                            let mut summed = 0.0;
                            for s1 in 0..2 {
                                for s2 in 0..2 {
                                    let (pp, qq, rr, ss) =
                                        (s1 * n + p, s1 * n + q, s2 * n + r, s2 * n + s);
                                    summed += d.two[((pp * m + qq) * m + rr) * m + ss];
                                }
                            }
                            let expected = closed.two[((p * n + q) * n + r) * n + s];
                            assert!((summed - expected).abs() < 1e-10);
                        }
                    }
                }
            }
        }
    }

    /// A one-body Hamiltonian with different α and β operators: the ground
    /// energy is the sum of the lowest `N_σ` eigenvalues of each block.
    #[test]
    fn separate_one_body_operators_fill_each_spin_by_aufbau() {
        let ctx = Ctx::new();
        let (na, nb) = (3, 4);
        let m = na + nb;
        let mut one = Matrix::zeros(m, m);
        for p in 0..m {
            for q in 0..=p {
                if (p < na) == (q < na) {
                    let value = ((2 + 7 * p + 3 * q) as f64 * 0.41).cos();
                    one.set(p, q, value);
                    one.set(q, p, value);
                }
            }
        }
        let two = vec![0.0; m * m * m * m];
        let problem = SpinHamiltonian {
            one_body: &one,
            two_body: &two,
            blocks: [na, nb],
        };
        let block = |start: usize, len: usize| {
            let mut out = Matrix::zeros(len, len);
            for p in 0..len {
                for q in 0..len {
                    out.set(p, q, one.get(start + p, start + q));
                }
            }
            linalg::eigh(&ctx, &out).expect("eigh").0
        };
        let (ea, eb) = (block(0, na), block(na, nb));
        let ground = ground_state(&ctx, &problem, [2, 1]).expect("ground");
        assert!((ground.energy - (ea[0] + ea[1] + eb[0])).abs() < 1e-12);
    }

    /// Above the ceiling, by name; a degenerate ground state is refused.
    #[test]
    fn the_ceiling_and_a_degenerate_ground_state_are_refused() {
        assert_eq!(
            dimension([33, 1], [1, 0]).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(
            dimension([16, 16], [8, 8]).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(dimension([4, 4], [2, 2]).expect("small"), 36);
        let ctx = Ctx::new();
        // Two degenerate α orbitals and one electron.
        let one = Matrix::identity(2);
        let two = vec![0.0; 16];
        let problem = SpinHamiltonian {
            one_body: &one,
            two_body: &two,
            blocks: [2, 0],
        };
        let error = ground_state(&ctx, &problem, [1, 0]).unwrap_err();
        assert_eq!(error.code(), "NUMERIC", "{error}");
    }
}
