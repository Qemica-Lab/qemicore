//! The streaming owner uses actual retained SCF/resource evaluations, not costs
//! supplied by a mock fitter. Explicit mutation cases test callback refusals.
use super::*;
use qemicore_common::schema::interaction_family::report;
use qemicore_ints::OneElectronOperator;

mod attachment;
mod result;
mod validation;

struct Fixture<'a> {
    input: Input<'a>,
    cd: cholesky::Cholesky,
    vectors: Vec<Matrix<f64>>,
    overlap: Matrix<f64>,
    controls: family_config::Resolved,
    settings: family_driver::Settings,
}

impl<'a> Fixture<'a> {
    fn new(ctx: &'a Ctx) -> Self {
        let spec = family_evaluation::job("MP2", "H 0 0 0\nH 0 0 0.74", 1);
        let input = load(ctx, &spec).unwrap();
        let (cd, vectors) = family_evaluation::source(ctx, &input);
        let overlap = family_evaluation::one(ctx, &input, OneElectronOperator::Overlap);
        let settings = family_driver::Settings {
            allocation: None,
            dependency_threshold: input.resolved.scf.linear_dependency_threshold,
            result_bytes: input.bytes,
        };
        Self {
            input,
            cd,
            vectors,
            overlap,
            controls: family_evaluation::controls(2, "factors"),
            settings,
        }
    }

    fn run(
        &mut self,
        ctx: &Ctx,
        amend: impl FnMut(usize, &mut CalcResult) -> Result<()>,
    ) -> Result<family_driver::Selected> {
        self.run_with_attachment(ctx, amend)
    }

    fn run_with_attachment<T>(
        &mut self,
        ctx: &Ctx,
        mut amend: impl FnMut(usize, &mut CalcResult) -> Result<T>,
    ) -> Result<family_driver::Selected<T>> {
        let Self {
            input,
            cd,
            vectors,
            overlap,
            controls,
            settings,
        } = self;
        family_driver::run_with_attachment(
            ctx,
            overlap,
            vectors,
            controls,
            *settings,
            |index, frame, candidate| {
                input.spec.engine.interaction = Some(controls.request(index)?);
                let model = match &candidate.provider {
                    family_provider::Provider::Spectral { ao, .. } => model::Model::Spectral(*ao),
                    family_provider::Provider::Thc { fit, ao } => model::Model::SelectedThc {
                        fit,
                        ao,
                        back: &frame.back,
                    },
                };
                let mut source = family_evaluation::report(ctx, input, cd, model);
                let record = source.interaction.as_mut().unwrap();
                match &candidate.provider {
                    family_provider::Provider::Spectral { fit, .. } => {
                        record.spectral_eigenvectors = Some(fit.summary().eigenvectors);
                    }
                    family_provider::Provider::Thc { fit, .. } => {
                        record.thc = Some(selection_report::fit(fit));
                    }
                }
                let mut result = initial_result(ctx, input)?;
                evaluate(
                    ctx,
                    input,
                    model,
                    candidate.provider.mean_field_workspace_bytes()?,
                    source,
                    &mut result,
                    ctx,
                )?;
                // Same terminal success fields as ordinary execute. A failed native
                // evaluation propagates above and never becomes a selectable result.
                result.status = Status::Warn;
                result.error = None;
                result.diag.converged = true;
                let attachment = amend(index, &mut result)?;
                Ok((result, attachment))
            },
        )
    }
}

#[test]
fn actual_population_output_is_funded_through_selected_result_consumption() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let baseline = ctx.memory().used();
    let retained = fixture.settings.result_bytes + family_history::workspace_bytes(3).unwrap();
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let result = selected
        .with_result(&ctx, |result| {
            assert_eq!(ctx.memory().used(), baseline + retained);
            let properties = result.props.as_ref().unwrap();
            assert_eq!(properties.mulliken.len(), 2);
            assert_eq!(properties.lowdin.len(), 2);
            assert!(properties.spin.is_none());
            assert!(
                properties
                    .mulliken
                    .iter()
                    .chain(&properties.lowdin)
                    .all(|v| v.is_finite())
            );
            Ok(result)
        })
        .unwrap();
    assert!(result.props.is_some());
    assert_eq!(ctx.memory().used(), baseline);
    drop(fixture);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn actual_streaming_winner_history_replay_and_retained_ownership_agree() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let baseline = ctx.memory().used();
    let retained = fixture.settings.result_bytes + family_history::workspace_bytes(3).unwrap();
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    assert_eq!(ctx.memory().used(), baseline + retained);
    let info = selected.report();
    assert_eq!(info.candidates.len(), 3);
    assert_eq!(info.method, family_history::METHOD);
    assert_eq!(info.outcome, report::Outcome::Met);
    let expected = info
        .candidates
        .iter()
        .enumerate()
        .flat_map(|(i, c)| {
            assert!(c.provider_met);
            c.rows
                .iter()
                .enumerate()
                .map(move |(j, r)| (r.toffolis, r.logical_qubits, r.steps, i, j))
        })
        .min()
        .unwrap();
    assert_eq!(
        (info.selected_candidate, info.selected_encoding.unwrap()),
        (expected.3, expected.4)
    );
    assert_eq!(selected.result().status, Status::Warn);
    assert!(selected.result().error.is_none() && selected.result().diag.converged);
    assert_eq!(
        info.candidates[info.selected_candidate].payload_hash,
        family_history::payload_hash(&ctx, selected.result()).unwrap()
    );
    let wire = serde_json::to_value(info).unwrap();
    let decoded: report::Selection = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(&decoded, info);
    let mut bad = wire;
    bad["external_optimizer"] = serde_json::json!(true);
    assert!(serde_json::from_value::<report::Selection>(bad).is_err());
    let replay = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    assert_eq!(replay.report(), info);
    assert_eq!(ctx.memory().used(), baseline + 2 * retained);
    drop(replay);
    drop(selected);
    assert_eq!(ctx.memory().used(), baseline);
    drop(fixture);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn deterministic_digest_binds_payload_and_execution_profile_but_not_invocation_noise() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let expected = family_history::payload_hash(&ctx, selected.result()).unwrap();
    let mut changed = selected.result().clone();
    changed.run.wall_seconds = 99.;
    changed.run.cached = true;
    changed.run.intent = Some("different caller".into());
    changed.run.experiment = Some("different experiment".into());
    assert_eq!(
        family_history::payload_hash(&ctx, &changed).unwrap(),
        expected
    );
    changed.energy.total += 1e-7;
    assert_ne!(
        family_history::payload_hash(&ctx, &changed).unwrap(),
        expected
    );
    changed.energy = selected.result().energy.clone();
    changed.run.engine.push_str("/changed");
    assert_ne!(
        family_history::payload_hash(&ctx, &changed).unwrap(),
        expected
    );
    changed.run.engine.clone_from(&selected.result().run.engine);
    changed.run.memory_limit_bytes = 1;
    assert_ne!(
        family_history::payload_hash(&ctx, &changed).unwrap(),
        expected
    );
    changed.formula = "x".repeat(9 << 20);
    assert!(family_history::payload_hash(&ctx, &changed).is_err());
}

#[test]
fn complete_price_short_live_and_separate_consumer_admission_are_enforced() {
    let input_ctx = Ctx::new();
    let mut fixture = Fixture::new(&input_ctx);
    let bytes = family_driver::workspace_bytes(
        2,
        fixture.vectors.len(),
        &fixture.controls,
        fixture.settings,
    )
    .unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        fixture.run(&short, |_, _| panic!("short must precede consumer")),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let held = exact.reserve_memory(1).unwrap();
    assert!(matches!(
        fixture.run(&exact, |_, _| panic!("live must precede consumer")),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let admitted = Ctx::new().with_memory_limit(bytes + fixture.input.bytes);
    let selected = fixture.run(&admitted, |_, _| Ok(())).unwrap();
    assert_eq!(
        admitted.memory().used(),
        fixture.settings.result_bytes + family_history::workspace_bytes(3).unwrap()
    );
    drop(selected);
    assert_eq!(admitted.memory().used(), 0);
    for settings in [
        family_driver::Settings {
            result_bytes: 0,
            ..fixture.settings
        },
        family_driver::Settings {
            result_bytes: u64::MAX,
            ..fixture.settings
        },
        family_driver::Settings {
            dependency_threshold: f64::NAN,
            ..fixture.settings
        },
    ] {
        assert!(family_driver::workspace_bytes(2, 3, &fixture.controls, settings).is_err());
    }
    assert!(family_history::workspace_bytes(0).is_err());
    assert!(family_history::workspace_bytes(129).is_err());
}

#[test]
fn later_callback_error_and_cancellation_drop_the_previous_winner() {
    let input_ctx = Ctx::new();
    let mut fixture = Fixture::new(&input_ctx);
    let ctx = Ctx::new();
    let mut calls = 0;
    let result = fixture.run(&ctx, |index, _| {
        calls += 1;
        if index == 1 {
            return Err(invalid("intentional second-candidate error"));
        }
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(calls, 2);
    assert_eq!(ctx.memory().used(), 0);
    calls = 0;
    let result = fixture.run(&ctx, |index, _| {
        calls += 1;
        if index == 1 {
            ctx.cancel_token().cancel();
        }
        Ok(())
    });
    assert!(matches!(result, Err(QError::Cancelled { .. })));
    assert_eq!(calls, 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_callback_results_are_errors_not_uncostable_candidates() {
    let input_ctx = Ctx::new();
    let mut fixture = Fixture::new(&input_ctx);
    for case in 0..5 {
        let ctx = Ctx::new();
        let mut calls = 0;
        let result = fixture.run(&ctx, |_, result| {
            calls += 1;
            match case {
                0 => result.status = Status::Fail,
                1 => result.resource = None,
                2 => result.run.cached = true,
                3 => {
                    result
                        .factorization
                        .as_mut()
                        .unwrap()
                        .interaction
                        .as_mut()
                        .unwrap()
                        .retained_hash = "bad".into();
                }
                _ => result.resource.as_mut().unwrap().encodings[0].toffolis = 0,
            }
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}
