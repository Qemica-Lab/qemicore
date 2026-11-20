//! Source-bound DF allocation: exhaustive replay, boundary costs and ownership.
use df::allocation::{self, Candidate, Outcome, PreparationWindow, Settings};
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        Active, df, residual, uniform,
    },
    encoding::{
        self, BlockEncoding, DoubleFactorization, DoubleFactorized, Inputs, uniform_encoding,
    },
};
use qemicore_tensor::dense::Matrix;
use std::sync::Arc;

#[path = "df_enclosed_allocation/oracle.rs"]
mod oracle;

fn m(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn scaled(m: &Matrix<f64>, value: f64) -> Matrix<f64> {
    Matrix::zeros(m.rows(), m.cols()).axpy(value, m).unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (
        m([-0.75, 0.125, 0.125, -0.25]),
        vec![
            Matrix::square(2),
            m([0.5, 0.25, 0.25, -0.125]),
            Matrix::square(2),
            m([-0.25, 0.125, 0.125, 0.375]),
            Matrix::square(2),
        ],
    )
}
fn source<'a>(h: &'a Matrix<f64>, f: &'a [Matrix<f64>], scalar_ha: f64) -> Active<'a> {
    Active {
        one_body: h,
        factors: f,
        scalar_ha,
    }
}
fn settings(preparation: bool) -> Settings {
    Settings {
        target: Energy::hartree(100.),
        prior_bound: Energy::hartree(0.125),
        thresholds: vec![
            Energy::hartree(0.),
            Energy::hartree(0.1),
            Energy::hartree(100.),
        ],
        coefficient_bits: [3, 4],
        rotation_bits: [3, 4],
        preparation: preparation.then_some(PreparationWindow {
            root_bits: [3, 4],
            conditional_bits: [3, 4],
        }),
    }
}
fn single(bits: u32, preparation: bool) -> Settings {
    Settings {
        coefficient_bits: [bits, bits],
        rotation_bits: [bits, bits],
        thresholds: vec![Energy::hartree(0.)],
        preparation: preparation.then_some(PreparationWindow {
            root_bits: [bits, bits],
            conditional_bits: [bits, bits],
        }),
        ..settings(false)
    }
}
type Key = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);
fn key(c: &Candidate) -> Option<Key> {
    match c.outcome {
        Outcome::Feasible(v) => Some((
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.eigenvectors,
            c.threshold_index,
            c.settings.coefficient_bits,
            c.settings.rotation_bits,
            c.preparation_bits.map_or(0, |p| p.root),
            c.preparation_bits.map_or(0, |p| p.conditional),
        )),
        _ => None,
    }
}
fn add(a: f64, b: f64) -> f64 {
    residual::compose_correction(a, b, b).unwrap()[0]
}
fn exact_sum_within(a: f64, b: f64, target: f64) {
    let sum = a + b;
    let v = sum - a;
    let error = (a - (sum - v)) + (b - v);
    assert!(sum < target || (sum.to_bits() == target.to_bits() && error <= 0.));
}

fn check_preparation(ctx: &Ctx, t: &Matrix<f64>, spectra: &encoding::DoubleFactors, c: &Candidate) {
    let angles = c.preparation_bits.unwrap();
    let p = uniform_encoding::double(ctx, t, spectra, c.settings.coefficient_bits, angles).unwrap();
    let conditional: Vec<_> = p
        .preparation
        .branches
        .iter()
        .map(|b| uniform::Control::from_prepared(&b.preparation))
        .collect();
    let e = uniform::run_nested(
        ctx,
        p.coefficients.lambda.as_hartree(),
        uniform::Control::from_prepared(&p.preparation.root),
        &p.coefficients.root,
        &conditional,
    )
    .unwrap();
    let actual = c.preparation.as_ref().unwrap();
    assert_eq!(actual.root, e.root());
    assert_eq!(actual.labels, p.coefficients.root_labels);
    assert_eq!(actual.counts, p.coefficients.root.counts());
    assert_eq!(actual.denominator, p.coefficients.root.denominator());
    assert_eq!(actual.branches, e.branches());
    assert_eq!(actual.root_upper_ha.to_bits(), e.root_upper_ha().to_bits());
    assert_eq!(
        actual.conditional_upper_ha.to_bits(),
        e.conditional_upper_ha().to_bits()
    );
    assert_eq!(
        actual.operator_norm_upper_ha.to_bits(),
        e.operator_norm_upper_ha().to_bits()
    );
}
fn check_cost(s: &Settings, c: &Candidate) {
    let e = c.evidence.unwrap();
    let mut used = add(e.operator_norm_upper_ha(), s.prior_bound.as_hartree());
    if let Some(p) = &c.preparation {
        used = add(p.operator_norm_upper_ha, used);
    }
    assert_eq!(
        c.non_qpe_bound.unwrap().as_hartree().to_bits(),
        used.to_bits()
    );
    if let Some(qpe) = c.qpe_precision {
        assert_eq!(
            qpe.as_hartree().to_bits(),
            (s.target.as_hartree() - used).next_down().to_bits()
        );
        exact_sum_within(used, qpe.as_hartree(), s.target.as_hartree());
        let input = Inputs {
            spin_orbitals: 2 * e.orbitals(),
            lambda: e.lambda_ha(),
            coefficient_bits: c.settings.coefficient_bits,
            precision: qpe.as_hartree(),
        };
        let model = DoubleFactorization {
            rank: c.rank,
            eigenvectors: c.eigenvectors,
            rotation_bits: c.settings.rotation_bits,
        };
        let cost = c.preparation_bits.map_or_else(
            || model.cost(&input),
            |p| encoding::uniform_cost::double(model, &input, p),
        );
        if let Outcome::Feasible(v) = c.outcome {
            let actual = cost.unwrap();
            assert_eq!(
                (
                    v.toffolis_per_step,
                    v.steps,
                    v.toffolis,
                    v.logical_qubits,
                    v.preparation_rotation_bits
                ),
                (
                    actual.toffolis_per_step,
                    actual.steps,
                    actual.toffolis,
                    actual.logical_qubits,
                    actual.rotation_bits
                )
            );
        } else {
            assert!(cost.is_err());
            assert_eq!(c.outcome, Outcome::CostUnavailable);
        }
    } else {
        assert_eq!(c.outcome, Outcome::AllowanceExhausted);
    }
}

#[test]
fn complete_ideal_and_finite_families_replay_actual_sources_controls_and_global_cost_minimum() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for finite in [false, true] {
        let s = settings(finite);
        let a = allocation::run(&ctx, source(&h, &f, -0.125), &t, 0.25, &s).unwrap();
        assert_eq!(a.settings(), &s);
        assert_eq!(a.candidates().len(), if finite { 48 } else { 12 });
        assert_eq!(
            a.selected(),
            a.candidates()
                .iter()
                .enumerate()
                .filter_map(|(i, c)| key(c).map(|k| (k, i)))
                .min_by_key(|(k, _)| *k)
                .map(|(_, i)| i)
        );
        assert!(a.selected().is_some());
        let keys: Vec<_> = a
            .candidates()
            .iter()
            .map(|c| {
                (
                    c.threshold_index,
                    c.settings.coefficient_bits,
                    c.settings.rotation_bits,
                    c.preparation_bits.map_or(0, |p| p.root),
                    c.preparation_bits.map_or(0, |p| p.conditional),
                )
            })
            .collect();
        assert!(keys.windows(2).all(|v| v[0] < v[1]));
        for c in a.candidates() {
            let spectral = DoubleFactorized::from_vectors(&ctx, &f, c.settings.threshold).unwrap();
            assert_eq!(
                c.settings.threshold.to_bits(),
                s.thresholds[c.threshold_index].as_hartree().to_bits()
            );
            assert_eq!(
                (c.rank, c.eigenvectors),
                (spectral.summary().rank, spectral.summary().eigenvectors)
            );
            let offsets = encoding::energy_offsets(
                &ctx,
                &t,
                &f,
                spectral.summary(),
                Energy::hartree(0.25),
                Energy::hartree(-0.125),
            )
            .unwrap();
            assert_eq!(c.restored_total_ha.to_bits(), offsets[1].total.to_bits());
            if c.rank == 0 {
                assert_eq!(c.outcome, Outcome::NoRetainedFactors);
                assert!(
                    c.evidence.is_none()
                        && c.preparation.is_none()
                        && c.non_qpe_bound.is_none()
                        && c.qpe_precision.is_none()
                );
                assert_eq!(c.preparation_bits.is_some(), finite);
                continue;
            }
            let base = df::run(
                &ctx,
                source(&h, &f, -0.125),
                &t,
                offsets[1].total,
                0.25,
                c.settings,
            )
            .unwrap();
            assert_eq!(Some(base), c.evidence);
            if finite {
                check_preparation(&ctx, &t, spectral.summary(), c);
            } else {
                assert!(c.preparation.is_none());
            }
            check_cost(&s, c);
        }
        drop(a);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn finite_candidates_bound_independent_full_fock_operators_with_actual_restoration() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let original = oracle::reference(&h, &f, 0.125);
    for finite in [false, true] {
        let a = allocation::run(&ctx, source(&h, &f, -0.125), &t, 0.25, &settings(finite)).unwrap();
        for c in a.candidates().iter().filter(|c| c.evidence.is_some()) {
            let encoded = oracle::encoded(&ctx, &t, &f, c);
            let delta = encoded.axpy(-1., &original).unwrap();
            let b = c.evidence.unwrap().operator_norm_upper_ha()
                + c.preparation
                    .as_ref()
                    .map_or(0., |p| p.operator_norm_upper_ha);
            for value in qemicore_tensor::linalg::eigh(&ctx, &delta).unwrap().0 {
                assert!(value.abs() <= b + 3e-12, "{} > {b}", value.abs());
            }
        }
    }
}

#[test]
fn exhaustion_empty_factors_and_one_ulp_cost_overflow_retain_complete_histories() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for finite in [false, true] {
        let mut s = settings(finite);
        s.target = Energy::hartree(1e-30);
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
        assert!(a.selected().is_none());
        assert!(a.candidates().iter().all(|c| matches!(
            c.outcome,
            Outcome::AllowanceExhausted | Outcome::NoRetainedFactors
        )));
        let mut s = single(64, finite);
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
        s.target = Energy::hartree(
            a.candidates()[0]
                .non_qpe_bound
                .unwrap()
                .as_hartree()
                .next_up(),
        );
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
        assert_eq!(a.candidates()[0].outcome, Outcome::CostUnavailable);
        assert!(a.candidates()[0].qpe_precision.is_some());
        assert!(a.selected().is_none());
        s.thresholds = vec![Energy::hartree(100.)];
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
        assert_eq!(a.candidates()[0].outcome, Outcome::NoRetainedFactors);
    }
    let zeros = vec![Matrix::square(2); 2];
    let a = allocation::run(
        &ctx,
        source(&Matrix::square(2), &zeros, 0.),
        &Matrix::square(2),
        0.,
        &single(8, true),
    )
    .unwrap();
    assert_eq!(a.candidates()[0].outcome, Outcome::NoRetainedFactors);
}

#[test]
fn fine_widths_and_separate_large_scalars_keep_source_discrepancies_once() {
    let ctx = Ctx::new();
    let h = m([-0.5, 0., 0., 0.25]);
    let f = vec![m([0.5, 0., 0., -0.5])];
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for finite in [false, true] {
        let s = Settings {
            target: Energy::hartree(1e-7),
            prior_bound: Energy::hartree(0.),
            ..single(64, finite)
        };
        let a = allocation::run(&ctx, source(&h, &f, 0.125), &t, 0.25, &s).unwrap();
        assert_eq!(a.selected(), Some(0));
        assert!(a.candidates()[0].non_qpe_bound.unwrap().as_hartree() < 1e-7);
        check_cost(&s, &a.candidates()[0]);
        let s = Settings {
            target: Energy::hartree(100.),
            ..s
        };
        let a = allocation::run(&ctx, source(&h, &f, -1e16), &t, 1e16, &s).unwrap();
        let c = &a.candidates()[0];
        let e = df::run(
            &ctx,
            source(&h, &f, -1e16),
            &t,
            c.restored_total_ha,
            1e16,
            c.settings,
        )
        .unwrap();
        assert_eq!(c.evidence, Some(e));
        assert!(e.scalar_upper_ha() > 0.);
        check_cost(&s, c);
    }
}

#[test]
fn compact_labels_and_branch_specific_spectral_registers_are_retained() {
    let ctx = Ctx::new();
    let h = Matrix::identity(3);
    let mut a = Matrix::square(3);
    a.set(0, 0, 0.5);
    let mut b = Matrix::identity(3);
    b = scaled(&b, 0.25);
    let f = vec![
        Matrix::square(3),
        a,
        Matrix::square(3),
        b,
        Matrix::square(3),
    ];
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let r = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &single(8, true)).unwrap();
    let p = r.candidates()[0].preparation.as_ref().unwrap();
    assert_eq!(p.labels, vec![0, 2, 4]);
    assert_eq!(
        p.branches
            .iter()
            .map(|b| b.preparation.control().valid_states)
            .collect::<Vec<_>>(),
        vec![3, 1, 3]
    );
    assert_eq!(p.counts.iter().sum::<u128>(), p.denominator);
    assert_eq!(
        p.branches[1].preparation.failure().map(f64::to_bits),
        [0; 2]
    );
}

#[test]
fn exact_short_occupied_memory_and_retained_history_ownership_are_enforced() {
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for finite in [false, true] {
        let s = settings(finite);
        let bytes = allocation::workspace_bytes(2, f.len(), &s).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
        assert!(ctx.memory().used() > 0 && ctx.memory().used() < bytes);
        assert_eq!(
            allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(a);
        assert_eq!(ctx.memory().used(), 0);
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            allocation::run(&short, source(&h, &f, 0.), &t, 0., &s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn live_search_and_nested_cancellation_never_publish_partial_histories() {
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for stage in [
        "df_enclosed_allocation_validate",
        "df_enclosed_allocation_threshold",
        "df_enclosed_allocation_operator",
        "df_enclosed_allocation_preparation",
        "df_enclosed_allocation_candidate",
        "df_enclosed_allocation_publish",
        "df_enclosure_validate",
        "df_enclosure_eigensystems",
        "df_enclosure_tables",
        "df_enclosure_conditionals",
        "df_enclosure_one_body",
        "df_enclosure_two_body",
        "df_enclosure_publish",
        "uniform_enclosure_validate",
        "uniform_enclosure_root",
        "uniform_enclosure_conditional",
        "uniform_enclosure_accumulate",
        "uniform_enclosure_probability",
        "uniform_enclosure_publish",
        "orbital_enclosure_rotations",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            allocation::run(&live, source(&h, &f, 0.), &t, 0., &single(8, true))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_controls_and_omitted_sources_are_refused_before_any_success() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let s = single(8, true);
    for change in 0..15 {
        let mut bad = s.clone();
        match change {
            0 => bad.target = Energy::hartree(0.),
            1 => bad.target = Energy::hartree(f64::NAN),
            2 => bad.prior_bound = Energy::hartree(-1.),
            3 => bad.prior_bound = Energy::hartree(f64::INFINITY),
            4 => bad.thresholds.clear(),
            5 => bad.thresholds = vec![Energy::hartree(1.), Energy::hartree(0.)],
            6 => bad.thresholds = vec![Energy::hartree(0.); 2],
            7 => bad.thresholds = vec![Energy::hartree(f64::NAN)],
            8 => bad.coefficient_bits = [0, 1],
            9 => bad.coefficient_bits = [1, 65],
            10 => bad.rotation_bits = [2, 8],
            11 => bad.rotation_bits = [9, 8],
            12 => bad.preparation.as_mut().unwrap().root_bits = [2, 8],
            13 => bad.preparation.as_mut().unwrap().conditional_bits = [8, 65],
            _ => bad.rotation_bits = [u32::MAX, u32::MAX],
        }
        assert!(
            allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &bad).is_err(),
            "{change}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut all_empty = s.clone();
    all_empty.thresholds = vec![Energy::hartree(100.)];
    for change in 0..6 {
        let mut h = h.clone();
        let mut f = f.clone();
        let mut t = t.clone();
        let mut core = 0.;
        let mut common = 0.;
        match change {
            0 => f[0].set(0, 1, f64::from_bits(1)),
            1 => h.set(0, 1, 0.125_f64.next_up()),
            2 => t.set(0, 1, f64::NAN),
            3 => core = f64::INFINITY,
            4 => common = f64::NAN,
            _ => f[0] = Matrix::square(3),
        }
        assert!(
            allocation::run(&ctx, source(&h, &f, core), &t, common, &all_empty).is_err(),
            "{change}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, r) in [(1, 1), (9, 1), (2, 0), (2, 1025)] {
        assert!(allocation::workspace_bytes(n, r, &s).is_err());
    }
}

#[test]
fn maximum_native_domain_and_wide_family_admission_remain_bounded() {
    let h = Matrix::identity(8);
    let mut f = vec![Matrix::square(8); 1024];
    f[1] = scaled(&Matrix::identity(8), 0.125);
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let s = single(64, true);
    let bytes = allocation::workspace_bytes(8, 1024, &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &s).unwrap();
    assert_eq!(a.selected(), Some(0));
    assert_eq!(a.candidates()[0].evidence.unwrap().factors(), 1024);
    assert_eq!(
        a.candidates()[0].preparation.as_ref().unwrap().labels,
        vec![0, 2]
    );
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let all = Settings {
        coefficient_bits: [1, 64],
        rotation_bits: [3, 64],
        preparation: Some(PreparationWindow {
            root_bits: [3, 64],
            conditional_bits: [3, 64],
        }),
        ..s
    };
    assert!(allocation::workspace_bytes(8, 1024, &all).unwrap() > bytes);
    assert_eq!(
        allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &all)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
}

#[test]
fn complete_evidence_and_selected_costs_are_bitwise_worker_independent() {
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let run = || {
        let ctx = Ctx::new();
        let a = allocation::run(&ctx, source(&h, &f, 0.), &t, 0., &settings(true)).unwrap();
        (a.candidates().to_vec(), a.selected())
    };
    let expected = run();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(run)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}
