//! The product against the dense spin-orbital one, and the Davidson roots
//! against the whole singlet matrix.

use qemicore_tensor::dense::Matrix;

use super::super::hbar::{Hbar, Spatial};
use super::super::sector::Sector;
use super::super::{active_orbitals, schur};
use super::*;
use crate::ao2mo;
use crate::cc::ccsd::CcsdSettings;
use crate::cc::factorized::{Factors, MeanField, Origin};

fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A model Hamiltonian that is exactly its own factorisation: random
/// symmetric vectors, the dense integrals they stand for, a one-electron
/// matrix with spread diagonal so that the lowest orbitals are an aufbau
/// reference, and orthonormal orbitals that mix every basis function.
struct Model {
    n: usize,
    vectors: usize,
    data: Vec<f64>,
    eri: Vec<f64>,
    h: Matrix<f64>,
    overlap: Matrix<f64>,
    coefficients: Matrix<f64>,
    remaining: Vec<f64>,
}

impl Model {
    fn new(n: usize, vectors: usize, scale: f64, seed: u64) -> Self {
        let mut next = stream(seed);
        let mut data = vec![0.0; vectors * n * n];
        for vector in data.chunks_mut(n * n) {
            for p in 0..n {
                for q in 0..=p {
                    let value = scale * next();
                    vector[p * n + q] = value;
                    vector[q * n + p] = value;
                }
            }
        }
        let mut eri = vec![0.0; n.pow(4)];
        for (pq, row) in eri.chunks_mut(n * n).enumerate() {
            for (rs, value) in row.iter_mut().enumerate() {
                for vector in data.chunks(n * n) {
                    *value += vector[pq] * vector[rs];
                }
            }
        }
        let mut h = Matrix::square(n);
        for p in 0..n {
            for q in 0..=p {
                let value = if p == q {
                    -2.5 + 0.9 * p as f64
                } else {
                    0.05 * next()
                };
                h.set(p, q, value);
                h.set(q, p, value);
            }
        }
        let mut generator = Matrix::square(n);
        for p in 0..n {
            for q in 0..p {
                let value = 0.1 * next();
                generator.set(p, q, value);
                generator.set(q, p, -value);
            }
        }
        let coefficients = qemicore_tensor::linalg::expm_skew(&generator).expect("rotation");
        let mut overlap = Matrix::square(n);
        for p in 0..n {
            overlap.set(p, p, 1.0);
        }
        Self {
            n,
            vectors,
            data,
            eri,
            h,
            overlap,
            coefficients,
            remaining: vec![0.0; n * n],
        }
    }

    fn factorised(&self, occupied: usize) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.h,
            overlap: &self.overlap,
            factors: Factors {
                nbf: self.n,
                vectors: self.vectors,
                data: &self.data,
                origin: Origin::Cholesky {
                    threshold: 1e-12,
                    remaining_diagonal: &self.remaining,
                },
            },
            mean_field: MeanField::Factors,
            coefficients: &self.coefficients,
            alpha: occupied,
            beta: occupied,
        }
    }

    fn dense(&self, occupied: usize) -> crate::cc::Reference<'_> {
        crate::cc::Reference {
            core_hamiltonian: &self.h,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            alpha: occupied,
            beta: occupied,
        }
    }
}

fn projected(sector: &Sector, seed: u64) -> Vec<f64> {
    let mut next = stream(seed);
    let mut x: Vec<f64> = (0..sector.len()).map(|_| next()).collect();
    sector.project(&mut x);
    x
}

/// The product from the factorised residual's derivative is the dense
/// spin-orbital `H̄R` extracted to the singlet coordinates, element by
/// element, at amplitudes that solve nothing — the derivative identity
/// does not need converged amplitudes — and so is `⟨Φ|[H̄, R]|Φ⟩`.
#[test]
fn the_product_is_the_dense_spin_orbital_product_element_by_element() {
    let ctx = Ctx::new();
    let model = Model::new(7, 11, 0.35, 5);
    let (o, frozen) = (3, 1);
    let reference = model.factorised(o);
    let shape = factorised::shape(&reference, Some(frozen)).expect("shape");
    let (sys, factored) = factorised::prepare_ccsd(&ctx, &reference, shape).expect("prepare");
    let (oc, v) = (shape.o, shape.v);
    assert_eq!((oc, v), (2, 4));

    let dense_reference = model.dense(o);
    let dense_shape = system::shape(&dense_reference, Some(frozen)).expect("dense shape");
    let dense = system::prepare(&ctx, &dense_reference, dense_shape, false).expect("dense");
    let active = active_orbitals(&dense_reference, &dense).expect("active");
    let integrals = ao2mo::full(&ctx, &model.eri, &active).expect("transform");

    let mut next = stream(9);
    let t1: Vec<f64> = (0..oc * v).map(|_| 0.08 * next()).collect();
    let sector = Sector {
        spin: Spin::Singlet,
        o: oc,
        v,
    };
    let mut amplitudes = projected(&sector, 13);
    for value in &mut amplitudes {
        *value *= 0.08;
    }
    let t2 = amplitudes[oc * v..].to_vec();

    let hbar = Hbar::build(
        &ctx,
        Spatial {
            o: oc,
            v,
            fock: &fock_matrix(&dense),
            eri: integrals,
            reference_energy: dense.reference_energy,
            t1: &t1,
            t2: &t2,
        },
    )
    .expect("hbar");
    let virtuals = Virtuals::Factored(&factored);
    let combined = Combined::new(&sys, virtuals).expect("combined");
    let jacobian = Jacobian {
        sys: &sys,
        combined: &combined,
        virtuals,
        t1: Tensor::from_data(&[oc, v], t1.clone()).expect("t1"),
        t2: Tensor::from_data(&[oc, oc, v, v], t2.clone()).expect("t2"),
    };
    for seed in [21, 22, 23] {
        let x = projected(&sector, seed);
        let (r1, r2) = sector.expand(&x).expect("expand");
        let (s0, s1, s2) = hbar.sigma(&ctx, &r1, &r2).expect("dense product");
        let want = sector.extract(&s1, &s2);
        let got = jacobian.sigma(&ctx, &x).expect("product");
        let scale = want.iter().fold(1.0_f64, |m, y| m.max(y.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!("seed {seed}: largest element {scale:.3}, worst difference {worst:.2e}");
        assert!(worst < 1e-12 * scale, "{worst:e}");
        let reference_product = jacobian.reference_product(&x).expect("r0 product");
        assert!(
            (reference_product - s0).abs() < 1e-12 * s0.abs().max(1.0),
            "{reference_product} against {s0}"
        );
        assert!(
            (hbar.reference_product(&r1, &r2) - s0).abs() < 1e-12 * s0.abs().max(1.0),
            "the dense module's two reference products disagree"
        );
        // The product is linear: twice the vector, twice the product.
        let doubled: Vec<f64> = x.iter().map(|y| 2.0 * y).collect();
        let twice = jacobian.sigma(&ctx, &doubled).expect("product");
        for (a, b) in twice.iter().zip(&got) {
            assert!((a - 2.0 * b).abs() < 1e-12 * scale);
        }
    }
    assert_eq!(
        jacobian
            .sigma(&ctx, &vec![0.0; sector.len()])
            .expect("zero"),
        vec![0.0; sector.len()]
    );
}

/// The Davidson roots of a converged ground state are the lowest
/// eigenvalues of the whole singlet matrix, built column by column from
/// the same product in an orthonormal basis of the sector and
/// diagonalised at once.
#[test]
fn the_davidson_roots_are_the_lowest_of_the_full_singlet_matrix() {
    let ctx = Ctx::new();
    let model = Model::new(6, 9, 0.2, 41);
    let reference = model.factorised(2);
    let ground = crate::cc::factorized::ccsd::run(
        &ctx,
        &reference,
        CcsdSettings {
            energy_tolerance: 1e-12,
            residual_tolerance: 1e-10,
            ..CcsdSettings::default()
        },
    )
    .expect("ccsd");
    let settings = EomSettings {
        singlets: 4,
        residual_tolerance: 1e-9,
        energy_tolerance: 1e-11,
        ..EomSettings::default()
    };
    let result = run(&ctx, &reference, &ground.ccsd, &settings).expect("eom");

    let shape = factorised::shape(&reference, Some(0)).expect("shape");
    let (sys, factored) = factorised::prepare_ccsd(&ctx, &reference, shape).expect("prepare");
    let (o, v) = (shape.o, shape.v);
    let virtuals = Virtuals::Factored(&factored);
    let combined = Combined::new(&sys, virtuals).expect("combined");
    let jacobian = Jacobian {
        sys: &sys,
        combined: &combined,
        virtuals,
        t1: Tensor::from_data(&[o, v], ground.ccsd.t1.clone()).expect("t1"),
        t2: Tensor::from_data(&[o, o, v, v], ground.ccsd.t2.clone()).expect("t2"),
    };
    let sector = Sector {
        spin: Spin::Singlet,
        o,
        v,
    };
    // Unit singles, then one normalised unit vector per independent
    // doubles parameter.
    let mut basis: Vec<Vec<f64>> = (0..o * v).map(|k| sector.unit(k)).collect();
    let diagonal = sector.diagonal(&sys.eo, &sys.ev);
    for index in sector.doubles_guesses(&diagonal) {
        basis.push(sector.unit(index));
    }
    for vector in &mut basis {
        let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in vector.iter_mut() {
            *x /= norm;
        }
    }
    let d = basis.len();
    assert_eq!(d, sector.dimension());
    let images: Vec<Vec<f64>> = basis
        .iter()
        .map(|x| jacobian.sigma(&ctx, x).expect("product"))
        .collect();
    let mut matrix = vec![0.0; d * d];
    for (p, row) in basis.iter().enumerate() {
        for (q, image) in images.iter().enumerate() {
            matrix[p * d + q] = row.iter().zip(image).map(|(a, b)| a * b).sum();
        }
    }
    let eigen = schur::eigen(&matrix, d).expect("full diagonalisation");
    let lowest: Vec<f64> = eigen.iter().take(4).map(|e| e.re).collect();
    assert!(eigen.iter().take(4).all(|e| e.im == 0.0));
    for (state, want) in result.eom.states.iter().zip(&lowest) {
        println!(
            "{:.12} against {:.12} ({:.1e})",
            state.excitation_energy,
            want,
            state.excitation_energy - want
        );
        assert!((state.excitation_energy - want).abs() < 1e-10);
    }
    assert_eq!(result.eom.states.len(), 4);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn triplets_are_refused_by_name_and_the_workspace_has_no_quartic_virtual_term() {
    let dimensions = |o: usize, v: usize| Dimensions {
        basis_functions: o + v,
        orbitals: o + v,
        active_occupied: o,
        virtuals: v,
        vectors: 4 * (o + v),
    };
    let base = EomSettings::default();
    let error = workspace_bytes(
        dimensions(4, 20),
        &EomSettings {
            triplets: 1,
            ..base
        },
        1,
    )
    .expect_err("triplets");
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("triplet")));
    assert_eq!(
        workspace_bytes(dimensions(0, 4), &base, 1)
            .expect_err("nothing to excite")
            .code(),
        "INVALID_INPUT"
    );
    let small = workspace_bytes(dimensions(1, 2), &base, 1).expect("small");
    assert_eq!(small, 1 << 20);
    let one = workspace_bytes(dimensions(4, 100), &base, 1).expect("v = 100");
    let two = workspace_bytes(dimensions(4, 200), &base, 1).expect("v = 200");
    assert!(two < 9 * one, "{one} -> {two}");
    assert_eq!(one % (1 << 20), 0);
    // Above the dense module's ceiling of 64 orbitals and within the
    // factorised one.
    let large = workspace_bytes(dimensions(8, 120), &base, 8).expect("128 orbitals");
    assert!(large <= crate::cc::factorized::MAX_WORKSPACE_BYTES);
    assert_eq!(
        super::super::workspace_bytes(8, 120, &base)
            .expect_err("dense")
            .code(),
        "UNSUPPORTED"
    );
    let huge = Dimensions {
        active_occupied: usize::MAX / 4,
        virtuals: usize::MAX / 4,
        ..dimensions(1, 1)
    };
    assert_eq!(
        workspace_bytes(huge, &base, 1)
            .expect_err("overflow")
            .code(),
        "INVALID_INPUT"
    );
}
