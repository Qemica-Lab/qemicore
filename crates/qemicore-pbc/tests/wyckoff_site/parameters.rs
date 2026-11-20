//! Minimal coordinates, with exact reference-rank and reconstruction checks.
use super::*;
use qemicore_pbc::wyckoff::parameters;

fn check(p: &wyckoff::Position<'_>, r: &parameters::Parameterization) {
    let params = r.parameters();
    assert_eq!(params.len(), usize::from(p.rank));
    assert_eq!(r.assignment().rank, p.rank);
    assert_eq!(r.offset_twenty_fourths(), p.translation_twenty_fourths);
    assert!(params.windows(2).all(|w| w[0].axis < w[1].axis));
    for (i, u) in params.iter().enumerate() {
        assert!((0.0..1.0).contains(&u.value));
        assert_eq!(u.direction, p.coefficients.map(|row| row[u.axis]));
        assert_eq!(
            u.value.to_bits(),
            r.assignment().representative[u.axis].to_bits()
        );
        assert_eq!(p.translation_twenty_fourths[u.axis], 0);
        for (j, v) in params.iter().enumerate() {
            assert_eq!(v.direction[u.axis], i32::from(i == j));
        }
    }
    let mut residual = 0_f64;
    for i in 0..3 {
        let mapped = params
            .iter()
            .map(|u| f64::from(u.direction[i]) * u.value)
            .sum::<f64>()
            + f64::from(p.translation_twenty_fourths[i]) / 24.;
        assert!((mapped - r.reconstructed()[i]).abs() < 1e-14);
        let d = mapped - r.assignment().representative[i];
        residual = residual.max((d - d.round()).abs());
    }
    assert!(residual <= SETTINGS.fractional_tolerance);
    assert!(r.max_residual() <= SETTINGS.fractional_tolerance);
}

#[test]
fn every_reference_returns_exactly_its_independent_parameters() {
    let ctx = Ctx::new().with_memory_limit(0);
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let mut ranks = [0; 4];
    let mut count = 0;
    for p in catalogue.positions() {
        let r = parameters::run(
            &ctx,
            &groups,
            &catalogue,
            p.hall_index,
            generic(p),
            SETTINGS,
        )
        .unwrap();
        assert_eq!(r.assignment().letter, p.letter);
        check(p, &r);
        ranks[r.parameters().len()] += 1;
        count += r.parameters().len();
    }
    assert_eq!(ranks, [1259, 1304, 374, 530]);
    assert_eq!(count, 3642);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn special_points_use_the_actual_position_not_the_generating_parameter_count() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let mut seen = BTreeSet::new();
    let mut rank_reductions = 0;
    for p in catalogue.positions() {
        for u in [
            [0; 3],
            [12; 3],
            [8; 3],
            [6; 3],
            [12, 0, 0],
            [0, 12, 0],
            [0, 0, 12],
            [4, 8, 12],
            [6, 12, 18],
            [3, 9, 15],
        ] {
            let f: [i32; 3] = std::array::from_fn(|i| {
                ((0..3).map(|j| p.coefficients[i][j] * u[j]).sum::<i32>()
                    + p.translation_twenty_fourths[i])
                    .rem_euclid(24)
            });
            if !seen.insert((p.hall_index, f)) {
                continue;
            }
            let positions = catalogue.setting(p.hall_index).unwrap();
            let (letter, multiplicity) =
                exact_letter(groups.entry(p.hall_index).unwrap(), positions, f);
            let expected = positions.iter().find(|p| p.letter == letter).unwrap();
            let r = parameters::run(
                &ctx,
                &groups,
                &catalogue,
                p.hall_index,
                f.map(|v| f64::from(v) / 24.),
                SETTINGS,
            )
            .unwrap();
            assert_eq!(
                (
                    r.assignment().letter,
                    usize::from(r.assignment().multiplicity)
                ),
                (letter, multiplicity)
            );
            check(expected, &r);
            rank_reductions += usize::from(expected.rank < p.rank);
        }
    }
    assert_eq!(seen.len(), 13_221);
    assert!(rank_reductions > 0);
}

struct CancelParameters(Ctx);
impl ProgressSink for CancelParameters {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("wyckoff-parameters") && p.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn original_work_limits_invalid_inputs_and_final_cancellation_are_preserved() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let f = [0.137, 0.291, 0.419];
    let r = parameters::run(&ctx, &groups, &catalogue, 9, f, SETTINGS).unwrap();
    let a = r.assignment();
    assert_eq!((a.pair_tests, a.projector_tests), (6, 4));
    assert_eq!(
        *a,
        site::run(&ctx, &groups, &catalogue, 9, f, SETTINGS).unwrap()
    );
    let exact = site::Settings {
        max_pair_tests: 6,
        max_projector_tests: 4,
        ..SETTINGS
    };
    assert_eq!(
        parameters::run(&ctx, &groups, &catalogue, 9, f, exact).unwrap(),
        r
    );
    for short in [
        site::Settings {
            max_pair_tests: 5,
            ..exact
        },
        site::Settings {
            max_projector_tests: 3,
            ..exact
        },
    ] {
        assert_eq!(
            parameters::run(&ctx, &groups, &catalogue, 9, f, short)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    for (index, point) in [
        (0, f),
        (531, f),
        (1, [f64::NAN; 3]),
        (1, [f64::INFINITY; 3]),
    ] {
        assert_eq!(
            parameters::run(&ctx, &groups, &catalogue, index, point, SETTINGS)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let token = Ctx::new();
    let child = token
        .child("parameters")
        .with_progress(Arc::new(CancelParameters(token.child("cancel"))));
    assert_eq!(
        parameters::run(&child, &groups, &catalogue, 1, f, SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(child.memory().used(), 0);
}

#[test]
fn exact_symmetry_images_and_threads_preserve_minimal_coordinates() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let f = [0.125, 0.25, 0.375];
    let mut previous = None;
    for threads in [1, 2, 8] {
        let expected = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let r = parameters::run(&ctx, &groups, &catalogue, 523, f, SETTINGS).unwrap();
                for op in groups.entry(523).unwrap().operations() {
                    let image = std::array::from_fn(|i| {
                        (0..3)
                            .map(|j| f64::from(op.rotation[i][j]) * f[j])
                            .sum::<f64>()
                            + f64::from(op.translation_twelfths[i]) / 12.
                            + 2.
                    });
                    assert_eq!(
                        parameters::run(&ctx, &groups, &catalogue, 523, image, SETTINGS).unwrap(),
                        r
                    );
                }
                r
            });
        if let Some(old) = previous.replace(expected) {
            assert_eq!(old, expected);
        }
    }
}
