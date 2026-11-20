//! Independent full register circuit: 3e-12 Ha matrix/spectral gates declared
//! before execution. No simulator dependency, normalized-away failure or repair.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::uniform as enclosed;
use qemicore_resource::encoding::{alias, uniform, uniform_nested};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn gate(state: &mut [f64], bit: u32, matrix: [f64; 4]) {
    let stride = 1 << bit;
    for start in (0..state.len()).step_by(2 * stride) {
        for offset in 0..stride {
            let i = start + offset;
            let (a, b) = (state[i], state[i + stride]);
            state[i] = matrix[0] * a + matrix[1] * b;
            state[i + stride] = matrix[2] * a + matrix[3] * b;
        }
    }
}

fn hadamards(state: &mut [f64], first: u32, bits: u32) {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    for bit in first..first + bits {
        gate(state, bit, [h, h, h, -h]);
    }
}

fn zero_reflection(state: &mut [f64], mask: usize) {
    for (i, amplitude) in state.iter_mut().enumerate() {
        if i & mask != 0 {
            *amplitude = -*amplitude;
        }
    }
}

// Ancilla placement is independent of the active index width: unused higher
// index bits stay zero, allowing branch-dependent cardinalities/widths.
fn uniform_gate(state: &mut [f64], p: &uniform::Prepared, first: u32, rot: u32, inverse: bool) {
    let mask = ((1 << p.index_bits()) - 1) << first;
    let Some(angle) = p.angle() else {
        hadamards(state, first, p.index_bits());
        return;
    };
    let theta = angle.numerator as f64 / (1_u128 << p.angle_bits()) as f64 * std::f64::consts::TAU;
    let (s, c) = theta.sin_cos();
    hadamards(state, first, p.index_bits());
    if inverse {
        zero_reflection(state, mask | (1 << rot));
        hadamards(state, first, p.index_bits());
    }
    gate(state, rot, [c, -s, s, c]);
    for (i, amplitude) in state.iter_mut().enumerate() {
        if ((i & mask) >> first) < usize::try_from(p.valid_states()).unwrap() && i & (1 << rot) == 0
        {
            *amplitude = -*amplitude;
        }
    }
    gate(state, rot, [c, s, -s, c]);
    if !inverse {
        hadamards(state, first, p.index_bits());
        zero_reflection(state, mask | (1 << rot));
    }
    hadamards(state, first, p.index_bits());
}

fn label(table: &alias::Table<'_>, row: usize, sigma: u64) -> usize {
    if sigma < table.rows()[row].keep {
        row
    } else {
        table.rows()[row].alternate
    }
}

fn operator(branch: usize, label: usize) -> [f64; 4] {
    if (branch + label).is_multiple_of(5) {
        return [1.0, 0.0, 0.0, 1.0];
    }
    let theta = (1 + 3 * branch + 7 * label) as f64 * 0.17;
    let (s, c) = theta.sin_cos();
    [c, s, s, -c] // Noncommuting, real Hermitian involutions.
}

fn select(state: &mut [f64], branch: usize, table: &alias::Table<'_>) {
    // System bit 0, three padded index bits, rotation bit, sigma bits.
    for (ancilla, pair) in state.chunks_exact_mut(2).enumerate() {
        let row = ancilla & 7;
        if row < table.rows().len() {
            let op = operator(branch, label(table, row, (ancilla >> 4) as u64));
            let (a, b) = (pair[0], pair[1]);
            pair[0] = op[0] * a + op[1] * b;
            pair[1] = op[2] * a + op[3] * b;
        } // Failed conditional flag: exactly identity, not postselection.
    }
}

fn conditional_half(
    state: &mut [f64],
    branch: usize,
    p: &uniform::Prepared,
    table: &alias::Table<'_>,
) {
    uniform_gate(state, p, 1, 4, false);
    hadamards(state, 5, table.bits());
    select(state, branch, table);
    hadamards(state, 5, table.bits());
    uniform_gate(state, p, 1, 4, true);
}

fn circuit(
    root: &uniform::Prepared,
    root_table: &alias::Table<'_>,
    preparations: &[uniform::Prepared],
    tables: &[alias::Table<'_>],
) -> Matrix<f64> {
    let inner_bits = 5 + tables[0].bits();
    let inner_size = 1 << inner_bits;
    let root_size = 1 << (root.index_bits() + 1 + root_table.bits());
    let root_rot = inner_bits + root.index_bits();
    let mut block = Matrix::zeros(2, 2);
    for column in 0..2 {
        let mut state = vec![0.0; inner_size * root_size];
        state[column] = 1.0;
        uniform_gate(&mut state, root, inner_bits, root_rot, false);
        hadamards(&mut state, root_rot + 1, root_table.bits());
        for (root_index, inner) in state.chunks_exact_mut(inner_size).enumerate() {
            let row = root_index & ((1 << root.index_bits()) - 1);
            if row >= root_table.rows().len() {
                continue; // Failed root flag bypasses SELECT AND reflection.
            }
            let sigma = (root_index >> (root.index_bits() + 1)) as u64;
            let branch = label(root_table, row, sigma);
            conditional_half(inner, branch, &preparations[branch], &tables[branch]);
            if branch != 0 {
                // Reflect on ALL conditional ancillas, not just index bits.
                zero_reflection(inner, inner_size - 2);
                conditional_half(inner, branch, &preparations[branch], &tables[branch]);
            }
        }
        hadamards(&mut state, root_rot + 1, root_table.bits());
        uniform_gate(&mut state, root, inner_bits, root_rot, true);
        for (row, &value) in state.iter().take(2).enumerate() {
            block.set(row, column, value);
        }
        let norm: f64 = state.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 3e-12);
    }
    block
}

fn model_block(
    table: &alias::Table<'_>,
    tables: &[alias::Table<'_>],
    encoded: Option<&[uniform::Prepared]>,
    root_failure: f64,
) -> Matrix<f64> {
    let mut block = Matrix::zeros(2, 2);
    for (branch, conditional) in tables.iter().enumerate() {
        let mut a = Matrix::zeros(2, 2);
        for (row, &count) in conditional.counts().iter().enumerate() {
            let op = operator(branch, row);
            let weight = count as f64 / conditional.denominator() as f64;
            for i in 0..2 {
                for j in 0..2 {
                    a.set(i, j, a.get(i, j) + weight * op[2 * i + j]);
                }
            }
        }
        if let Some(preparations) = encoded {
            let failure = preparations[branch].failure_probability();
            a = Matrix::zeros(2, 2)
                .axpy(1.0 - failure, &a)
                .unwrap()
                .axpy(failure, &Matrix::identity(2))
                .unwrap();
        }
        if branch != 0 {
            a = Matrix::zeros(2, 2)
                .axpy(2.0, &a.matmul(&a).unwrap())
                .unwrap()
                .axpy(-1.0, &Matrix::identity(2))
                .unwrap();
        }
        let weight = table.counts()[branch] as f64 / table.denominator() as f64;
        block = block.axpy(weight, &a).unwrap();
    }
    Matrix::zeros(2, 2)
        .axpy(1.0 - root_failure, &block)
        .unwrap()
        .axpy(root_failure, &Matrix::identity(2))
        .unwrap()
}

#[test]
fn coherent_root_alias_select_reflect_inverse_circuit_obeys_composed_bound() {
    let ctx = Ctx::new();
    for keep_bits in [1, 2, 3] {
        let root_table = alias::build(&ctx, &[0.31, 1.9, 0.77], keep_bits).unwrap();
        let tables = [
            vec![0.1, 0.7, 0.2],
            vec![1.0, 0.0, 2.0, 4.0, 0.3],
            vec![1.0],
        ]
        .iter()
        .map(|w| alias::build(&ctx, w, keep_bits).unwrap())
        .collect::<Vec<_>>();
        let ideal = model_block(&root_table, &tables, None, 0.0);
        for root_bits in [1, 3, 8] {
            let root = uniform::prepare(&ctx, 3, 2, root_bits).unwrap();
            for bits in [1, 2, 7, 16] {
                let preparations = [(3, 2), (5, 3), (1, 3)]
                    .map(|(d, n)| uniform::prepare(&ctx, d, n, bits).unwrap());
                let lambda = Energy::hartree(3.7);
                let analysis =
                    uniform_nested::analyze(&ctx, lambda, &root, &root_table, &preparations)
                        .unwrap();
                let evidence = enclosed::run_nested(
                    &ctx,
                    lambda.as_hartree(),
                    enclosed::Control::from_prepared(&root),
                    &root_table,
                    &preparations.map(|p| enclosed::Control::from_prepared(&p)),
                )
                .unwrap();
                let actual = circuit(&root, &root_table, &preparations, &tables);
                let modeled = model_block(
                    &root_table,
                    &tables,
                    Some(&preparations),
                    root.failure_probability(),
                );
                for (a, b) in actual.as_slice().iter().zip(modeled.as_slice()) {
                    assert!((a - b).abs() < 3e-12);
                }
                assert!((actual.get(0, 1) - actual.get(1, 0)).abs() < 3e-12);
                let difference = Matrix::zeros(2, 2)
                    .axpy(lambda.as_hartree(), &actual.axpy(-1.0, &ideal).unwrap())
                    .unwrap();
                for value in eigh(&ctx, &difference).unwrap().0 {
                    assert!(value.abs() <= analysis.bound.as_hartree() + 3e-12);
                    assert!(value.abs() <= evidence.operator_norm_upper_ha() + 3e-12);
                }
                for (a, b) in eigh(&ctx, &actual)
                    .unwrap()
                    .0
                    .iter()
                    .zip(eigh(&ctx, &ideal).unwrap().0)
                {
                    assert!(
                        lambda.as_hartree() * (a - b).abs() <= analysis.bound.as_hartree() + 3e-12
                    );
                    assert!(
                        lambda.as_hartree() * (a - b).abs()
                            <= evidence.operator_norm_upper_ha() + 3e-12
                    );
                }
                println!(
                    "NESTED_UNIFORM_FINGERPRINT {keep_bits} {root_bits} {bits} {:?} {} {} {}",
                    actual
                        .as_slice()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    analysis.root_bound.as_hartree().to_bits(),
                    analysis.conditional_bound.as_hartree().to_bits(),
                    analysis.bound.as_hartree().to_bits()
                );
            }
        }
    }
}

#[test]
fn squared_branch_envelope_is_sharp_and_cannot_be_replaced_by_linear_failure() {
    let ctx = Ctx::new();
    let table = alias::build(&ctx, &[0.0, 1.0], 2).unwrap();
    let root = uniform::prepare(&ctx, 2, 1, 8).unwrap();
    let dummy = uniform::prepare(&ctx, 1, 0, 8).unwrap();
    for (d, n, bits) in [(3, 2, 1), (3, 2, 2), (5, 3, 1), (3, 2, 7), (1, 3, 64)] {
        let p = uniform::prepare(&ctx, d, n, bits).unwrap();
        let result =
            uniform_nested::analyze(&ctx, Energy::hartree(1.0), &root, &table, &[dummy, p])
                .unwrap();
        let f = p.failure_probability();
        let bound = result.branches[1].operator_bound;
        let mut maximum = 0.0_f64;
        for a in [-1.0, 1.0, (1.0 - f) / (2.0 - f)] {
            let b = (1.0 - f) * a + f;
            maximum = maximum.max((2.0 * b * b - 2.0 * a * a).abs());
        }
        assert!((maximum - bound).abs() < 3e-12);
        assert!(bound <= 2.0 + 3e-12);
        if (f - 0.25).abs() < 1e-14 {
            assert!((bound - 1.5).abs() < 3e-12);
            assert!(bound > 2.0 * f); // Incorrect single-LCU reuse would fail.
        }
    }
}

#[test]
fn actual_root_counts_zero_rows_scaling_and_complete_root_failure_are_retained() {
    let ctx = Ctx::new();
    let table = alias::build(&ctx, &[1.0, 0.0, 7.0], 1).unwrap();
    let root = uniform::prepare(&ctx, 3, 2, 7).unwrap();
    let exact = uniform::prepare(&ctx, 1, 0, 8).unwrap();
    let failed = uniform::prepare(&ctx, 3, 2, 1).unwrap();
    for scale in [0.0, 0.5, 1.0, 2.0, 16.0] {
        let p = uniform_nested::analyze(
            &ctx,
            Energy::hartree(scale),
            &root,
            &table,
            &[exact, failed, exact],
        )
        .unwrap();
        assert_eq!(
            p.branches[1].weighted_bound.as_hartree().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            p.conditional_bound.as_hartree().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            p.bound.as_hartree().to_bits(),
            (2.0 * root.failure_probability() * scale).to_bits()
        );
        for (row, b) in p.branches.iter().enumerate() {
            assert_eq!(
                b.probability.to_bits(),
                (table.counts()[row] as f64 / table.denominator() as f64).to_bits()
            );
        }
    }
    let p =
        uniform_nested::analyze(&ctx, Energy::hartree(3.0), &failed, &table, &[failed; 3]).unwrap();
    assert_eq!(p.bound.as_hartree().to_bits(), 6.0_f64.to_bits());
    assert_eq!(
        p.conditional_bound.as_hartree().to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn shape_energy_domain_and_final_overflow_are_refused() {
    let ctx = Ctx::new();
    let table = alias::build(&ctx, &[1.0; 3], 1).unwrap();
    let root = uniform::prepare(&ctx, 3, 2, 1).unwrap();
    let wrong = uniform::prepare(&ctx, 2, 1, 1).unwrap();
    for (scale, r, branches) in [
        (1.0, &wrong, vec![root; 3]),
        (1.0, &root, vec![]),
        (-1.0, &root, vec![root; 3]),
        (f64::NAN, &root, vec![root; 3]),
        (f64::INFINITY, &root, vec![root; 3]),
        (f64::MAX, &root, vec![root; 3]),
    ] {
        assert!(matches!(
            uniform_nested::analyze(&ctx, Energy::hartree(scale), r, &table, &branches),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(uniform_nested::workspace_bytes(0).is_err());
    assert!(uniform_nested::workspace_bytes(usize::MAX).is_err());
}

#[test]
fn retained_memory_short_admission_and_live_cancellation_obey_context() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, _: &Progress) {
            self.0.cancel_token().cancel();
        }
    }
    let input_ctx = Ctx::new();
    let n = 16_384;
    let table = alias::build(&input_ctx, &vec![1.0; n], 1).unwrap();
    let root = uniform::prepare(&input_ctx, n as u64, 14, 8).unwrap();
    let exact = uniform::prepare(&input_ctx, 1, 0, 8).unwrap();
    let inputs = vec![exact; n];
    let bytes = uniform_nested::workspace_bytes(n).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = uniform_nested::analyze(&ctx, Energy::hartree(1.0), &root, &table, &inputs).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(p);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        uniform_nested::analyze(&short, Energy::hartree(1.0), &root, &table, &inputs),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Cancel(base)));
    assert!(matches!(
        uniform_nested::analyze(&cancelled, Energy::hartree(1.0), &root, &table, &inputs),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}
