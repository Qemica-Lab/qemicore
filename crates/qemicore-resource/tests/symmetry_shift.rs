//! Particle-number symmetry shifts, held to exact diagonalization and to the
//! small-molecule table of Loaiza, Marefat Khah, Wiebe and Izmaylov,
//! arXiv:2208.08272v2, Table I (STO-3G, geometries of its Appendix D).
//!
//! Predeclared gates: sector spectra agree to 1e-9 Ha after the reported
//! offset; no norm increases; unshifted norms reproduce the table to its
//! printed digits; shifted norms are compared with the table as the comments
//! at each assertion say, because the published shifts are not this module's.
use qemicore_common::ctx::Ctx;
use qemicore_resource::encoding::{
    self, BlockEncoding, DEFAULT_COEFFICIENT_BITS, DEFAULT_ROTATION_BITS, DoubleFactorization,
    Inputs, SingleFactorization,
};
use qemicore_resource::hamiltonian;
use qemicore_resource::symmetry_shift::{
    CoefficientNorm, FactorNorm, FactorShiftOptions, ShiftedFactors, SymmetryShift, lambda_pauli,
    shift_factors, shift_integrals,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "symmetry_shift/fixtures.rs"]
mod fixtures;

/// Expand a packed lower triangle and eightfold-unique integrals.
fn unpack(h_packed: &[f64], g_packed: &[f64]) -> (Matrix<f64>, Vec<f64>) {
    let n = (0..=h_packed.len())
        .find(|n| n * (n + 1) / 2 == h_packed.len())
        .unwrap();
    let mut h = Matrix::zeros(n, n);
    let mut next = h_packed.iter();
    for p in 0..n {
        for q in 0..=p {
            let value = *next.next().unwrap();
            h.set(p, q, value);
            h.set(q, p, value);
        }
    }
    let mut g = vec![0.0; n.pow(4)];
    let mut next = g_packed.iter();
    for p in 0..n {
        for q in 0..=p {
            for r in 0..=p {
                for s in 0..=r {
                    if r * (r + 1) / 2 + s > p * (p + 1) / 2 + q {
                        continue;
                    }
                    let value = *next.next().unwrap();
                    for (a, b, c, d) in [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ] {
                        g[((a * n + b) * n + c) * n + d] = value;
                    }
                }
            }
        }
    }
    assert!(next.next().is_none(), "every packed integral is consumed");
    (h, g)
}

fn h2() -> (Matrix<f64>, Vec<f64>) {
    unpack(&fixtures::H2_H, &fixtures::H2_G)
}
fn h4() -> (Matrix<f64>, Vec<f64>) {
    unpack(&fixtures::H4_H, &fixtures::H4_G)
}
fn lih() -> (Matrix<f64>, Vec<f64>) {
    unpack(&fixtures::LIH_H, &fixtures::LIH_G)
}
fn h2o() -> (Matrix<f64>, Vec<f64>) {
    unpack(&fixtures::H2O_H, &fixtures::H2O_G)
}

/// `(pq|rs) = Σ_l W^l_pq W^l_rs` from the eigenvectors of the supermatrix.
fn factors(ctx: &Ctx, g: &[f64], n: usize) -> Vec<Matrix<f64>> {
    let mut supermatrix = Matrix::zeros(n * n, n * n);
    for row in 0..n * n {
        for col in 0..n * n {
            supermatrix.set(row, col, g[row * n * n + col]);
        }
    }
    let (values, vectors) = eigh(ctx, &supermatrix).unwrap();
    let mut out = Vec::new();
    for (k, value) in values.iter().enumerate().rev() {
        assert!(*value > -1e-9, "the supermatrix is positive semidefinite");
        if *value < 1e-10 {
            continue;
        }
        let mut w = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                // Symmetrized: a degenerate eigenvector need not be exactly so.
                let pair = 0.5 * (vectors.get(p * n + q, k) + vectors.get(q * n + p, k));
                w.set(p, q, value.sqrt() * pair);
            }
        }
        out.push(w);
    }
    out
}

fn reconstruct(vectors: &[Matrix<f64>], n: usize) -> Vec<f64> {
    let mut g = vec![0.0; n.pow(4)];
    for w in vectors {
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        g[((p * n + q) * n + r) * n + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    g
}

/// The full Fock-space matrix by the Jordan–Wigner route, which shares no
/// code with the shifts.
fn fock(h: &Matrix<f64>, g: &[f64]) -> Matrix<f64> {
    qemicore_ops::jordan_wigner::hamiltonian(h, g)
        .unwrap()
        .to_matrix()
        .unwrap()
}

/// Every eigenvalue in the sector of `electrons` electrons, all spins.
fn sector_spectrum(ctx: &Ctx, fock: &Matrix<f64>, electrons: usize) -> Vec<f64> {
    let members: Vec<usize> = (0..fock.rows())
        .filter(|index| index.count_ones() as usize == electrons)
        .collect();
    let mut block = Matrix::zeros(members.len(), members.len());
    for (i, row) in members.iter().enumerate() {
        for (j, col) in members.iter().enumerate() {
            block.set(i, j, fock.get(*row, *col));
        }
        // Number conservation: nothing leaves the sector.
        for col in 0..fock.rows() {
            if col.count_ones() as usize != electrons {
                assert!(fock.get(*row, col).abs() < 1e-12);
            }
        }
    }
    eigh(ctx, &block).unwrap().0
}

fn assert_spectra(left: &[f64], right: &[f64], offset: f64, what: &str) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        assert!(
            (a - (b + offset)).abs() < 1e-9,
            "{what}: {a} vs {b} + {offset}"
        );
    }
}

fn shifted(
    ctx: &Ctx,
    norm: FactorNorm,
    electrons: usize,
    h: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> ShiftedFactors {
    shift_factors(
        ctx,
        SymmetryShift::ParticleNumber { electrons },
        norm,
        FactorShiftOptions::default(),
        h,
        vectors,
    )
    .unwrap()
}

/// The formula of `lambda_pauli` is the one-norm of the Pauli sum the
/// Jordan–Wigner transformation actually produces, identity excluded.
#[test]
fn the_pauli_norm_is_the_jordan_wigner_one_norm() {
    for (name, (h, g)) in [("H2", h2()), ("H4", h4())] {
        let sum = qemicore_ops::jordan_wigner::hamiltonian(&h, &g).unwrap();
        let identity: f64 = sum
            .terms()
            .filter(|(string, _)| string.weight() == 0)
            .map(|(_, c)| c.abs())
            .sum();
        let direct = sum.one_norm() - identity;
        let formula = lambda_pauli(&h, &g).unwrap().total();
        assert!(
            (formula - direct).abs() < 1e-9,
            "{name}: {formula} vs {direct}"
        );
    }
}

/// `H − a₁N̂ − a₂N̂²` has the spectrum of `H` moved by `a₁N′ + a₂N′²` in
/// *every* sector `N′`, and by the reported offset in the one shifted for.
#[test]
fn integral_shifts_preserve_every_sector_spectrum() {
    let ctx = Ctx::new();
    for (name, (h, g), sectors) in [("H2", h2(), 1..=3), ("H4", h4(), 2..=5)] {
        let original = fock(&h, &g);
        for norm in [CoefficientNorm::Monomial, CoefficientNorm::Pauli] {
            for electrons in sectors.clone() {
                let out =
                    shift_integrals(SymmetryShift::ParticleNumber { electrons }, norm, &h, &g)
                        .unwrap();
                assert!(out.lambda_after < out.lambda_before, "{name} {norm:?}");
                assert!(out.shift.quadratic != 0.0 && out.shift.linear != 0.0);
                let moved = fock(&out.one_body, &out.two_body);
                assert_spectra(
                    &sector_spectrum(&ctx, &original, electrons),
                    &sector_spectrum(&ctx, &moved, electrons),
                    out.shift.energy_offset,
                    name,
                );
                let other = electrons + 1;
                let count = other as f64;
                assert_spectra(
                    &sector_spectrum(&ctx, &original, other),
                    &sector_spectrum(&ctx, &moved, other),
                    out.shift.linear * count + out.shift.quadratic * count * count,
                    name,
                );
            }
        }
    }
}

/// The factor shift keeps the spectrum of the sector it was made for, at
/// half filling and away from it, where the one-body coupling is live — and
/// only that sector's.
#[test]
fn factor_shifts_preserve_their_sector_spectrum() {
    let ctx = Ctx::new();
    for (name, (h, g), sectors) in [("H2", h2(), 1..=3), ("H4", h4(), 2..=6)] {
        let n = h.rows();
        let vectors = factors(&ctx, &g, n);
        let original = fock(&h, &reconstruct(&vectors, n));
        for norm in [FactorNorm::Single, FactorNorm::Double] {
            for electrons in sectors.clone() {
                let out = shifted(&ctx, norm, electrons, &h, &vectors);
                assert!(
                    out.lambda_after.total() < out.lambda_before.total(),
                    "{name} {norm:?} N = {electrons}"
                );
                assert_eq!(out.electrons, electrons);
                assert!(out.factor_shifts.iter().any(|a| *a != 0.0));
                let moved = fock(&out.one_body, &reconstruct(&out.vectors, n));
                assert_spectra(
                    &sector_spectrum(&ctx, &original, electrons),
                    &sector_spectrum(&ctx, &moved, electrons),
                    out.energy_offset,
                    name,
                );
                let other = sector_spectrum(&ctx, &original, electrons + 1);
                let other_moved = sector_spectrum(&ctx, &moved, electrons + 1);
                assert!(
                    other
                        .iter()
                        .zip(&other_moved)
                        .any(|(a, b)| (a - (b + out.energy_offset)).abs() > 1e-6),
                    "{name}: the offset is the shifted sector's alone"
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Table I, row "Pauli": 1.58, 13.0 and 71.9 unshifted; 0.84, 7.62 and 46.0
/// with the symmetry shift.
///
/// The unshifted norm is a definition and must reproduce the printed digits.
/// The published shift takes the median of `(pp|qq)` and then of the
/// eigenvalues of the corrected one-body operator; this module minimises the
/// Pauli norm itself, so it may land below the table and must not land above.
#[test]
fn pauli_norms_reproduce_the_published_table() {
    for (name, (h, g), electrons, plain, with_shift) in [
        ("H2", h2(), 2, 1.58, 0.84),
        ("LiH", lih(), 4, 13.0, 7.62),
        ("H2O", h2o(), 10, 71.9, 46.0),
    ] {
        let out = shift_integrals(
            SymmetryShift::ParticleNumber { electrons },
            CoefficientNorm::Pauli,
            &h,
            &g,
        )
        .unwrap();
        eprintln!(
            "{name}: Pauli {:.4} -> {:.4} (published {plain} -> {with_shift}); a1 = {:.6}, a2 = {:.6}",
            out.lambda_before, out.lambda_after, out.shift.linear, out.shift.quadratic
        );
        let digit = if plain < 10.0 { 0.005 } else { 0.05 };
        assert!((out.lambda_before - plain).abs() <= digit, "{name}");
        assert!(out.lambda_after <= with_shift + digit, "{name}");
        assert!(out.lambda_after >= 0.99 * with_shift, "{name}");
        assert_eq!(
            out.lambda_after.to_bits(),
            lambda_pauli(&out.one_body, &out.two_body)
                .unwrap()
                .total()
                .to_bits()
        );
    }
}

/// The monomial norm `estimate` scales with: exact medians, never larger.
#[test]
fn monomial_norms_fall_on_every_molecule() {
    for (name, (h, g), electrons) in [
        ("H2", h2(), 2),
        ("H4", h4(), 4),
        ("LiH", lih(), 4),
        ("H2O", h2o(), 10),
    ] {
        let out = shift_integrals(
            SymmetryShift::ParticleNumber { electrons },
            CoefficientNorm::Monomial,
            &h,
            &g,
        )
        .unwrap();
        let lambda = hamiltonian::lambda(&out.one_body, &out.two_body).unwrap();
        eprintln!(
            "{name}: monomial {:.4} -> {:.4}; a1 = {:.6}, a2 = {:.6}",
            out.lambda_before, out.lambda_after, out.shift.linear, out.shift.quadratic
        );
        assert_eq!(lambda.total().to_bits(), out.lambda_after.to_bits());
        assert!(out.lambda_after < out.lambda_before, "{name}");
        let plain = hamiltonian::lambda(&h, &g).unwrap();
        assert_eq!(plain.total().to_bits(), out.lambda_before.to_bits());
        let queries = |lambda| qemicore_resource::estimate(lambda, 1.6e-3).unwrap().queries;
        assert!(queries(lambda) < queries(plain), "{name}");
    }
}

/// Table I, row "DF": 1.37, 9.34 and 53.7 unshifted; 0.75, 4.76 and 32.7
/// with the symmetry shift.
///
/// The unshifted norm is `lambda_double` on the eigenvector factorization
/// and reproduces the table. The published shift subtracts `a₁N̂ + a₂N̂²`
/// from the tensor and factorizes again; `shift_factors` shifts each factor
/// and couples it to the one-body operator. They are different members of
/// the same family, so the shifted norms are bracketed, not matched.
#[test]
fn double_factorized_norms_against_the_published_table() {
    let ctx = Ctx::new();
    for (name, (h, g), electrons, plain, with_shift, low, high) in [
        ("H2", h2(), 2, 1.37, 0.75, 0.73, 0.755),
        ("LiH", lih(), 4, 9.34, 4.76, 4.70, 4.90),
        ("H2O", h2o(), 10, 53.7, 32.7, 26.5, 28.5),
    ] {
        let n = h.rows();
        let vectors = factors(&ctx, &g, n);
        let out = shifted(&ctx, FactorNorm::Double, electrons, &h, &vectors);
        let start = shift_factors(
            &ctx,
            SymmetryShift::ParticleNumber { electrons },
            FactorNorm::Double,
            FactorShiftOptions {
                max_sweeps: 0,
                ..FactorShiftOptions::default()
            },
            &h,
            &vectors,
        )
        .unwrap();
        eprintln!(
            "{name}: DF {:.4} -> {:.4} (published {plain} -> {with_shift}); start {:.4}, \
             {} sweeps, converged {}, mu = {:.6}, offset = {:.6}",
            out.lambda_before.total(),
            out.lambda_after.total(),
            start.lambda_after.total(),
            out.sweeps,
            out.converged,
            out.one_body_shift,
            out.energy_offset
        );
        let digit = if plain < 10.0 { 0.005 } else { 0.05 };
        assert!((out.lambda_before.total() - plain).abs() <= digit, "{name}");
        assert!(out.lambda_after.total() > low && out.lambda_after.total() < high);
        assert!(out.lambda_after.total() <= start.lambda_after.total() + 1e-12);
        assert!(out.converged && out.sweeps <= 16, "{name}");
        assert_eq!(start.sweeps, 0);

        // The existing path, untouched: same bits as the unshifted report.
        let corrected = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
        let existing = encoding::double_factorize(&ctx, &vectors, 0.0).unwrap();
        assert_eq!(
            encoding::lambda_double(&ctx, &corrected, &existing).unwrap(),
            out.lambda_before
        );
        // The shifted pair through the existing functions and cost model.
        let corrected =
            encoding::corrected_one_body_from_vectors(&out.one_body, &out.vectors).unwrap();
        let moved = encoding::double_factorize(&ctx, &out.vectors, 0.0).unwrap();
        assert_eq!(
            encoding::lambda_double(&ctx, &corrected, &moved).unwrap(),
            out.lambda_after
        );
        let cost = |factors: &encoding::DoubleFactors, lambda: f64| {
            DoubleFactorization {
                rank: factors.rank,
                eigenvectors: factors.eigenvectors,
                rotation_bits: DEFAULT_ROTATION_BITS,
            }
            .cost(&Inputs {
                spin_orbitals: 2 * n,
                lambda,
                precision: 1.6e-3,
                coefficient_bits: DEFAULT_COEFFICIENT_BITS,
            })
            .unwrap()
        };
        let before = cost(&existing, out.lambda_before.total());
        let after = cost(&moved, out.lambda_after.total());
        eprintln!(
            "{name}: DF Toffolis {} -> {} (steps {} -> {}, eigenvectors {} -> {})",
            before.toffolis,
            after.toffolis,
            before.steps,
            after.steps,
            existing.eigenvectors,
            moved.eigenvectors
        );
        assert!(after.steps < before.steps, "{name}");
        assert!(after.toffolis < before.toffolis, "{name}");
    }
}

/// The single factorization: entrywise norms, same identity, same guarantee.
#[test]
fn single_factorized_norms_fall_and_feed_the_cost_model() {
    let ctx = Ctx::new();
    for (name, (h, g), electrons) in [
        ("H2", h2(), 2),
        ("H4", h4(), 4),
        ("LiH", lih(), 4),
        ("H2O", h2o(), 10),
    ] {
        let n = h.rows();
        let vectors = factors(&ctx, &g, n);
        let out = shifted(&ctx, FactorNorm::Single, electrons, &h, &vectors);
        let corrected = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
        assert_eq!(
            encoding::lambda_single(&corrected, &vectors).unwrap(),
            out.lambda_before
        );
        let corrected =
            encoding::corrected_one_body_from_vectors(&out.one_body, &out.vectors).unwrap();
        assert_eq!(
            encoding::lambda_single(&corrected, &out.vectors).unwrap(),
            out.lambda_after
        );
        let cost = |lambda: f64| {
            SingleFactorization {
                rank: vectors.len(),
            }
            .cost(&Inputs {
                spin_orbitals: 2 * n,
                lambda,
                precision: 1.6e-3,
                coefficient_bits: DEFAULT_COEFFICIENT_BITS,
            })
            .unwrap()
        };
        let before = cost(out.lambda_before.total());
        let after = cost(out.lambda_after.total());
        eprintln!(
            "{name}: SF {:.4} -> {:.4}, Toffolis {} -> {}, {} sweeps, converged {}",
            out.lambda_before.total(),
            out.lambda_after.total(),
            before.toffolis,
            after.toffolis,
            out.sweeps,
            out.converged
        );
        assert!(
            out.lambda_after.total() < out.lambda_before.total(),
            "{name}"
        );
        assert!(after.toffolis < before.toffolis, "{name}");
    }
}

/// Off is the default, and under it the existing counts are the same bits.
#[test]
fn the_default_reproduces_existing_counts() {
    let ctx = Ctx::new();
    let (h, g) = lih();
    let vectors = factors(&ctx, &g, h.rows());
    assert_eq!(SymmetryShift::default(), SymmetryShift::Off);
    let integrals = shift_integrals(SymmetryShift::Off, CoefficientNorm::Monomial, &h, &g).unwrap();
    assert_eq!(integrals.one_body, h);
    assert_eq!(integrals.two_body, g);
    assert_eq!(
        hamiltonian::lambda(&integrals.one_body, &integrals.two_body).unwrap(),
        hamiltonian::lambda(&h, &g).unwrap()
    );
    for norm in [FactorNorm::Single, FactorNorm::Double] {
        let out = shift_factors(
            &ctx,
            SymmetryShift::Off,
            norm,
            FactorShiftOptions::default(),
            &h,
            &vectors,
        )
        .unwrap();
        assert_eq!(out.one_body, h);
        assert_eq!(out.vectors, vectors);
        assert!(out.factor_shifts.iter().all(|a| a.to_bits() == 0));
        assert_eq!(out.energy_offset.to_bits(), 0);
        assert_eq!(out.lambda_after, out.lambda_before);
        assert_eq!((out.sweeps, out.converged), (0, true));
    }
    assert_eq!(ctx.memory().used(), 0);
}
