use super::*;

/// A dense symmetric positive-definite operator on one `rows x cols` block.
struct Dense {
    rows: usize,
    cols: usize,
    matrix: Vec<f64>,
    products: Cell<usize>,
}

impl Dense {
    fn new(rows: usize, cols: usize, nonsymmetric: f64) -> Self {
        let dim = rows * cols;
        let mut matrix = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let coupling = 0.3 / (1.0 + (i as f64 - j as f64).abs());
                matrix[i * dim + j] = if i == j {
                    2.0 + i as f64
                } else {
                    coupling + nonsymmetric * (i as f64 - j as f64) / dim as f64
                };
            }
        }
        Self {
            rows,
            cols,
            matrix,
            products: Cell::new(0),
        }
    }

    fn times(&self, v: &Rotation) -> Rotation {
        let dim = self.rows * self.cols;
        let x = v[0].as_slice();
        let y: Vec<f64> = (0..dim)
            .map(|i| (0..dim).map(|j| self.matrix[i * dim + j] * x[j]).sum())
            .collect();
        vec![Matrix::from_col_major(self.rows, self.cols, y).unwrap()]
    }
}

impl Batch for Dense {
    fn apply(&self, vectors: &[Rotation]) -> Result<Vec<Rotation>> {
        self.products.set(self.products.get() + vectors.len());
        Ok(vectors.iter().map(|v| self.times(v)).collect())
    }
    fn diagonal(&self) -> Rotation {
        let dim = self.rows * self.cols;
        let d = (0..dim).map(|i| self.matrix[i * dim + i]).collect();
        vec![Matrix::from_col_major(self.rows, self.cols, d).unwrap()]
    }
}

fn rhs(rows: usize, cols: usize, count: usize) -> Vec<Rotation> {
    (0..count)
        .map(|k| {
            let v = (0..rows * cols)
                .map(|i| ((i * 7 + k * 3) % 11) as f64 - 5.0)
                .collect();
            vec![Matrix::from_col_major(rows, cols, v).unwrap()]
        })
        .collect()
}

#[test]
fn block_solution_satisfies_every_system_and_reports_true_residuals() {
    let ctx = Ctx::new();
    for nonsymmetric in [0.0, 0.05] {
        let op = Dense::new(6, 4, nonsymmetric);
        let b = rhs(6, 4, 5);
        let solved = solve(&ctx, &op, &b, 1e-10, MAX_ROUNDS, &mut |_| Ok(false)).unwrap();
        assert_eq!(solved.products, op.products.get());
        for (k, x) in solved.solutions.iter().enumerate() {
            let r = soscf::axpy(&b[k], -1.0, &op.times(x)).unwrap();
            let relative = soscf::norm(&r) / soscf::norm(&b[k]);
            assert!(relative < 1e-9, "column {k}: {relative}");
            assert!((relative - solved.relative[k]).abs() < 1e-9);
        }
        // The subspace never exceeds the space it lives in.
        assert!(solved.products <= 24);
    }
}

#[test]
fn zero_right_hand_sides_and_bad_controls() {
    let ctx = Ctx::new();
    let op = Dense::new(3, 2, 0.0);
    let zero = vec![vec![Matrix::zeros(3, 2)]; 2];
    let solved = solve(&ctx, &op, &zero, 1e-9, 10, &mut |_| Ok(false)).unwrap();
    assert_eq!(solved.products, 0);
    assert!(solve(&ctx, &op, &zero, 0.0, 10, &mut |_| Ok(false)).is_err());
}

#[test]
fn monitor_can_stop_early_and_first_order_error_is_symmetric() {
    let ctx = Ctx::new();
    let op = Dense::new(6, 4, 0.0);
    let b = rhs(6, 4, 3);
    let solved = solve(&ctx, &op, &b, 1e-12, MAX_ROUNDS, &mut |p| Ok(p.round == 2)).unwrap();
    assert!(solved.stopped_early);
    assert_eq!(solved.rounds, 2);
    let metric = vec![vec![Matrix::zeros(6, 4)]; 3];
    let delta = first_order_error(&solved.solutions, &solved.residuals, &metric).unwrap();
    for a in 0..3 {
        for c in 0..3 {
            assert_eq!(delta.get(a, c).to_bits(), delta.get(c, a).to_bits());
        }
    }
    // Galerkin orthogonality: every solution lies in the shared space and
    // every residual is orthogonal to it, so x̃_Aᵀ r_C vanishes and the
    // contraction b_Aᵀx̃_C is already stationary — its error is second order,
    // (A⁻¹r_A)ᵀ r_C, bounded by ‖r_A‖‖r_C‖/λ_min.
    let dim = 24;
    let mut dense = Matrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            dense.set(i, j, op.matrix[i * dim + j]);
        }
    }
    let lowest = linalg::eigvalsh(&ctx, &dense).unwrap()[0];
    assert!(lowest > 0.0);
    let tight = solve(&ctx, &op, &b, 1e-13, MAX_ROUNDS, &mut |_| Ok(false)).unwrap();
    for (a, b_a) in b.iter().enumerate() {
        for c in 0..3 {
            let orthogonal = soscf::dot(&solved.solutions[a], &solved.residuals[c]);
            assert!(orthogonal.abs() < 1e-10, "{orthogonal:e}");
            let truth =
                soscf::dot(b_a, &solved.solutions[c]) - soscf::dot(b_a, &tight.solutions[c]);
            let bound =
                soscf::norm(&solved.residuals[a]) * soscf::norm(&solved.residuals[c]) / lowest;
            assert!(
                truth.abs() <= bound + 1e-12,
                "({a},{c}) {truth:e} > {bound:e}"
            );
        }
    }
}

#[test]
fn batched_fock_matches_the_provider_one_density_at_a_time() {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
    use qemicore_mol::{Atom, Molecule, Point};
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.22)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.43, -0.89)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.43, -0.89)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 0.0 },
                Derivative::Value,
            )
            .unwrap(),
    );
    let densities: Vec<Matrix<f64>> = (0..3)
        .map(|d| {
            let mut p = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let v = (((i * 5 + j * 3 + d) % 7) as f64 - 3.0) * 0.1;
                    p.set(i, j, v);
                    p.set(j, i, v);
                }
            }
            p
        })
        .collect();
    let batch = FockBatch::new(&ctx, &eri, n).unwrap();
    let built = batch.jk(&densities).unwrap();
    assert_eq!(batch.builds(), 3);
    for (p, (j, k)) in densities.iter().zip(&built) {
        let (jr, kr) = eri.build_jk(&ctx, p).unwrap();
        for (x, y) in j.as_slice().iter().zip(jr.as_slice()) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in k.as_slice().iter().zip(kr.as_slice()) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
