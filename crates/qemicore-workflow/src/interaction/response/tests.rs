use super::super::{config, load, with_provider};
use super::*;
use qemicore_common::{
    QError,
    ctx::{Detail, Progress, ProgressSink},
    schema::{interaction::InteractionInfo, job::JobSpec, result::CalcResult},
    units::Energy,
};
use qemicore_scf::{finite_basis as fb, rohf::Convention};
use qemicore_tensor::mean_field::SpinPair;
use serde_json::json;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn retained_source(result: &CalcResult) -> &InteractionInfo {
    result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
}

fn retained_source_mut(result: &mut CalcResult) -> &mut InteractionInfo {
    result
        .factorization
        .as_mut()
        .unwrap()
        .interaction
        .as_mut()
        .unwrap()
}

#[test]
fn finite_tensor_entries_do_not_license_nonfinite_scalar_summaries() {
    let mut raw = cphf::Response {
        tensor: vec![vec![0.; 3]; 3],
        iterations: vec![0; 3],
        residual: 0.,
    };
    let zero = summarize(&raw).unwrap();
    assert_eq!(zero.isotropic().to_bits(), 0.0_f64.to_bits());
    assert_eq!(zero.anisotropy().to_bits(), 0.0_f64.to_bits());
    for diagonal in [[1e200, 0., 0.], [8e307; 3], [f64::MAX, 0., 0.]] {
        for (i, value) in diagonal.into_iter().enumerate() {
            raw.tensor[i][i] = value;
        }
        assert!(raw.tensor.iter().flatten().all(|v| v.is_finite()));
        assert!(matches!(summarize(&raw), Err(QError::Numeric { .. })));
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        raw.tensor = vec![vec![0.; 3]; 3];
        raw.tensor[0][1] = value;
        assert!(matches!(summarize(&raw), Err(QError::Numeric { .. })));
    }
}

#[test]
fn rebound_cache_digest_does_not_admit_overflowing_scalar_summaries() {
    let mut spec = request("RHF", 0);
    spec.task.prop = "polarizability".into();
    spec.engine.response = Some("analytic".into());
    let ctx = Ctx::new();
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    assert!(base.error.is_none(), "{:?}", base.error);
    for diagonal in [[1e200, 0., 0.], [8e307; 3]] {
        let mut altered = base.clone();
        let altered = altered.as_mut();
        let block = altered.polarizability.as_mut().unwrap();
        block.au =
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j { diagonal[i] } else { 0. }));
        block.asymmetry = 0.;
        let p = Polarizability {
            tensor_au: block.au,
            field: 0.,
            asymmetry: 0.,
        };
        block.isotropic_au = p.isotropic();
        block.anisotropy_au = p.anisotropy();
        assert!(!block.isotropic_au.is_finite() || !block.anisotropy_au.is_finite());
        let source = altered
            .factorization
            .as_mut()
            .unwrap()
            .interaction
            .as_mut()
            .unwrap();
        let properties = source.properties.as_mut().unwrap();
        properties.response.as_mut().unwrap().electronic.raw_au = block.au;
        let properties = source.properties.as_ref().unwrap();
        let digest = binding::report_hash(
            &ctx,
            source,
            properties,
            properties.response.as_ref().unwrap(),
            block,
        )
        .unwrap();
        source
            .properties
            .as_mut()
            .unwrap()
            .response
            .as_mut()
            .unwrap()
            .report_hash = digest;
        let source = retained_source(altered);
        assert!(!current(&ctx, altered, &spec, source));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn self_consistently_rebound_response_still_requires_and_fails_native_audit() {
    use crate::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    use qemicore_common::schema::cache::AuditOutcome;
    let mut spec = request("RHF", 0);
    spec.task.prop = "polarizability".into();
    spec.engine.response = Some("analytic".into());
    let ctx = Ctx::new();
    let mut altered = Box::new(crate::execute(&ctx, &spec).unwrap());
    assert!(altered.error.is_none(), "{:?}", altered.error);
    let block = altered.polarizability.as_mut().unwrap();
    block.au[0][0] += 0.25;
    let p = Polarizability {
        tensor_au: block.au,
        field: 0.,
        asymmetry: block.asymmetry,
    };
    block.isotropic_au = p.isotropic();
    block.anisotropy_au = p.anisotropy();
    let response = retained_source_mut(&mut altered)
        .properties
        .as_mut()
        .unwrap()
        .response
        .as_mut()
        .unwrap();
    response.electronic.raw_au[0][0] += 0.25;
    response.frame_hash = "f".repeat(64);
    let source = retained_source(&altered);
    let properties = source.properties.as_ref().unwrap();
    let digest = binding::report_hash(
        &ctx,
        source,
        properties,
        properties.response.as_ref().unwrap(),
        altered.polarizability.as_ref().unwrap(),
    )
    .unwrap();
    retained_source_mut(&mut altered)
        .properties
        .as_mut()
        .unwrap()
        .response
        .as_mut()
        .unwrap()
        .report_hash = digest;
    let source = retained_source(&altered);
    let digest = super::super::properties::report_hash(
        &ctx,
        source,
        source.properties.as_ref().unwrap(),
        altered.props.as_ref().unwrap(),
    )
    .unwrap();
    retained_source_mut(&mut altered)
        .properties
        .as_mut()
        .unwrap()
        .report_hash = digest;
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &altered, None).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().polarizability,
        altered.polarizability
    );
    assert_eq!(ctx.memory().used(), 0);
}
fn request(method: &str, provider: usize) -> JobSpec {
    let open = method != "RHF";
    JobSpec::from_json(&json!({
        // Off-axis geometries exercise all Cartesian dipoles and cross terms.
        "mol":{"geom":if open {"H 0 0 0\nH 0.2 0.8 0.3\nH -0.5 0.1 1.4"} else {"He 0 0 0\nH 0.2 -0.3 0.77"},
            "charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"interaction":if provider == 0 {
            json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02})
        } else {
            json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if open {6} else {3},"max_iterations":0})
        },"convergence":1e-12,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

#[derive(Default)]
struct Events(Mutex<Vec<String>>);
impl ProgressSink for Events {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::Enter) {
            self.0.lock().unwrap().push(event.stage.clone());
        }
    }
}

fn bits(s: &Solved) -> serde_json::Value {
    json!([
        s.reference,
        s.frame_hash,
        s.raw
            .tensor
            .iter()
            .map(|r| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        s.raw.iterations,
        s.raw.residual.to_bits(),
        s.polarizability.tensor_au.map(|r| r.map(f64::to_bits)),
        s.polarizability.field.to_bits(),
        s.polarizability.asymmetry.to_bits()
    ])
}

fn density(ctx: &Ctx, input: &Input<'_>, h: fb::Hamiltonian<'_>, bytes: u64) -> Matrix<f64> {
    let settings = config::settings(&input.resolved, bytes);
    let occ = input.mol.occupation().unwrap();
    match input.spec.method.method.as_str() {
        "RHF" => {
            fb::run_rhf(ctx, h, occ.alpha, settings, None)
                .unwrap()
                .density
        }
        "UHF" => {
            let s = fb::run_uhf(ctx, h, occ, settings, None).unwrap();
            s.alpha.density.axpy(1., &s.beta.density).unwrap()
        }
        _ => {
            let convention = if input.spec.engine.rohf_convention.as_deref() == Some("davidson") {
                Convention::Davidson
            } else {
                Convention::Roothaan
            };
            let s = fb::run_rohf(ctx, h, occ, settings, convention, None).unwrap();
            s.density_alpha.axpy(1., &s.density_beta).unwrap()
        }
    }
}

fn fields(
    ctx: &Ctx,
    input: &Input<'_>,
    r: &reference::Reference,
    provider: &dyn TwoElectron<Value = f64>,
    bytes: u64,
    actual: &Solved,
) {
    let dipoles = [Axis::X, Axis::Y, Axis::Z].map(|axis| {
        MdEngine
            .one_electron(
                ctx,
                &input.mol,
                &input.basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .unwrap()
    });
    for step in [1e-4, 5e-5] {
        for (i, v) in dipoles.iter().enumerate() {
            let shifted = |sign: f64| {
                let core = r.core.axpy(sign * step, v).unwrap();
                density(
                    ctx,
                    input,
                    fb::Hamiltonian {
                        overlap: &r.overlap,
                        core: &core,
                        interaction: provider,
                        constant: Energy::hartree(r.nuclear),
                    },
                    bytes,
                )
            };
            let difference = shifted(1.).axpy(-1., &shifted(-1.)).unwrap();
            for (j, measured) in dipoles.iter().enumerate() {
                let finite =
                    -qemicore_scf::driver::trace_product(&difference, measured) / (2. * step);
                assert!(
                    (actual.raw.tensor[i][j] - finite).abs() < 2e-6,
                    "{} ({i},{j}), step {step}: {} vs {finite}",
                    actual.reference,
                    actual.raw.tensor[i][j]
                );
            }
        }
    }
}

#[test]
fn retained_reference_response_reuses_one_state_and_matches_same_provider_fields() {
    for (method, convention) in [
        ("RHF", None),
        ("UHF", None),
        ("ROHF", Some("roothaan")),
        ("ROHF", Some("davidson")),
    ] {
        for provider in 0..2 {
            let mut spec = request(method, provider);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let root = Ctx::new();
            {
                let input = load(&root, &spec).unwrap();
                with_provider(&root, &input, |ctx, model, bytes, _| {
                    let r = reference::run(ctx, &input, model.provider(), bytes)?;
                    let before = format!("{r:?}");
                    let events = Arc::new(Events::default());
                    let traced = ctx.clone().with_progress(events.clone());
                    let held = ctx.memory().used();
                    let actual = run(&traced, &input, model.provider(), bytes, &r)?;
                    assert_eq!(ctx.memory().used(), held);
                    assert_eq!(actual.reference, method);
                    assert_eq!(actual.frame_hash.len(), 64);
                    let stages = events.0.lock().unwrap();
                    assert!(stages.iter().any(|s| s.ends_with("response/reference")));
                    assert!(!stages.iter().any(|s| {
                        s.split('/')
                            .any(|p| matches!(p, "scf" | "rhf" | "uhf" | "rohf"))
                            && !s.contains("cphf")
                    }));
                    drop(stages);
                    for threads in [1, 2, 8] {
                        let again = rayon::ThreadPoolBuilder::new()
                            .num_threads(threads)
                            .build()
                            .unwrap()
                            .install(|| run(ctx, &input, model.provider(), bytes, &r))?;
                        assert_eq!(bits(&again), bits(&actual));
                    }
                    assert_eq!(format!("{r:?}"), before, "reference mutation");
                    fields(ctx, &input, &r, model.provider(), bytes, &actual);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(root.memory().used(), 0);
        }
    }
}

struct Probe<'a> {
    inner: &'a dyn TwoElectron<Value = f64>,
    calls: AtomicUsize,
    mode: u8,
}
impl Probe<'_> {
    fn enter(&self, ctx: &Ctx) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.mode == 1 {
            return Err(QError::Numeric {
                operation: "retained-response-test".into(),
                message: "provider refusal".into(),
            });
        }
        if self.mode == 2 {
            ctx.cancel_token().cancel();
        }
        ctx.check_cancelled()
    }
}
impl TwoElectron for Probe<'_> {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        self.inner.build_g(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        self.inner.build_j(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.enter(ctx)?;
        self.inner.build_jk(ctx, p)
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        self.enter(ctx)?;
        self.inner.build_jk_pair(ctx, a, b)
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        self.inner.build_exchange_general(ctx, p)
    }
}

#[test]
fn retained_response_admission_refusals_and_provider_errors_release_the_parent() {
    let source = Ctx::new();
    let spec = request("RHF", 0);
    let input = load(&source, &spec).unwrap();
    with_provider(&source, &input, |ctx, model, bytes, _| {
        let r = reference::run(ctx, &input, model.provider(), bytes)?;
        let quote = workspace(ctx, &input, bytes)?;
        assert!(workspace(ctx, &input, u64::MAX).is_err());
        for mode in 0..3 {
            let probe = Probe {
                inner: model.provider(),
                calls: AtomicUsize::new(0),
                mode,
            };
            let root = Ctx::new().with_memory_limit(quote);
            let held = root.reserve_memory(1)?;
            assert_eq!(root.memory().used(), 1);
            assert_eq!(
                run(&root, &input, &probe, bytes, &r).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(probe.calls.load(Ordering::Relaxed), 0);
            drop(held);
            assert_eq!(root.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(quote - 1);
            assert_eq!(
                run(&short, &input, &probe, bytes, &r).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(probe.calls.load(Ordering::Relaxed), 0);
            let result = run(&root, &input, &probe, bytes, &r);
            if mode == 0 {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert_eq!(
                    result.unwrap_err().code(),
                    if mode == 1 { "NUMERIC" } else { "CANCELLED" }
                );
            }
            assert!(probe.calls.load(Ordering::Relaxed) > 0);
            assert_eq!(root.memory().used(), 0);
            assert_eq!(short.memory().used(), 0);
            let calls = probe.calls.load(Ordering::Relaxed);
            root.cancel_token().cancel();
            assert_eq!(
                run(&root, &input, &probe, bytes, &r).unwrap_err().code(),
                "CANCELLED"
            );
            assert_eq!(probe.calls.load(Ordering::Relaxed), calls);
            assert_eq!(root.memory().used(), 0);
        }
        Ok(())
    })
    .unwrap();
}
