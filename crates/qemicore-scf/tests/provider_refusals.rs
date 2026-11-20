//! What a supplied interaction has not declared, the drivers refuse by name.
//!
//! Each refusal is asserted with its code and with the words that tell a
//! caller which capability was missing and for which interaction. Beside the
//! refusals: the exchange-scaling contract in both of its forms, held to
//! four-index sums; cancellation and memory refusal arriving through the
//! provider's own contractions; and the one route from a supplied-interaction
//! state to a molecular reference.

mod provider_support;

use std::sync::atomic::{AtomicUsize, Ordering};

use provider_support::{
    Fraction, Weighted, closed_shell_energy, dense, molecule, native, opaque, water,
};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild, ScfSettings};
use qemicore_scf::grad::analytic;
use qemicore_scf::provider::{self, Consumer, Exchange, Interaction, first_order};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, rohf};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

fn refusal(error: &QError) -> (&'static str, String) {
    let text = match error {
        QError::Unsupported { what, hint } => {
            format!("{what} | {}", hint.clone().unwrap_or_default())
        }
        QError::InvalidInput { field, message } => format!("{field} | {message}"),
        other => other.to_string(),
    };
    (error.code(), text)
}

fn closed_shell(
    settings: ScfSettings,
    interaction: Interaction<'_>,
) -> Result<provider::Outcome<qemicore_scf::finite_basis::RhfResult>> {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        interaction,
        None,
    )
}

/// The native integrals behind a wrapper that counts contractions and can
/// cancel the run or demand memory from inside one.
struct Probe<'a> {
    inner: &'a Repulsion,
    calls: AtomicUsize,
    cancel_at: Option<usize>,
    demand: u64,
}

impl<'a> Probe<'a> {
    fn new(inner: &'a Repulsion) -> Self {
        Self {
            inner,
            calls: AtomicUsize::new(0),
            cancel_at: None,
            demand: 0,
        }
    }

    fn enter(&self, ctx: &Ctx) -> Result<()> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.cancel_at == Some(call) {
            ctx.cancel_token().cancel();
        }
        ctx.check_cancelled()?;
        ctx.memory().check(self.demand)
    }
}

impl TwoElectron for Probe<'_> {
    type Value = f64;

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        TwoElectron::build_g(self.inner, ctx, density)
    }
    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        TwoElectron::build_j(self.inner, ctx, density)
    }
    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.enter(ctx)?;
        TwoElectron::build_jk(self.inner, ctx, density)
    }
    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        self.enter(ctx)?;
        TwoElectron::build_jk_pair(self.inner, ctx, alpha, beta)
    }
    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter(ctx)?;
        TwoElectron::build_exchange_general(self.inner, ctx, density)
    }
}

#[test]
fn second_order_steps_and_stability_need_the_response_statement() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let probe = Probe::new(&integrals);
    let interaction = || opaque(&probe, "opaque kernel v1", Exchange::Bare);

    // The defaults arm the Newton rescue and analyse stability: refused, the
    // Newton steps first, before a single contraction.
    let error = closed_shell(ScfSettings::default(), interaction()).expect_err("refused");
    let (code, text) = refusal(&error);
    assert_eq!(code, "UNSUPPORTED");
    assert!(text.contains("second-order SCF steps"), "{text}");
    assert!(text.contains("`opaque kernel v1`"), "{text}");
    assert!(text.contains("first_order"), "{text}");

    let mut only_stability = ScfSettings::default();
    only_stability.second_order.mode = SecondOrderMode::Off;
    for mode in [StabilityMode::Check, StabilityMode::Follow] {
        only_stability.stability.mode = mode;
        let error = closed_shell(only_stability, interaction()).expect_err("refused");
        let (code, text) = refusal(&error);
        assert_eq!(code, "UNSUPPORTED");
        assert!(text.contains("stability analysis"), "{text}");
        assert!(text.contains("`opaque kernel v1`"), "{text}");
    }
    let mut only_newton = ScfSettings::default();
    only_newton.stability.mode = StabilityMode::Off;
    only_newton.second_order.mode = SecondOrderMode::Always;
    let error = closed_shell(only_newton, interaction()).expect_err("refused");
    assert!(refusal(&error).1.contains("second-order SCF steps"));
    assert_eq!(
        probe.calls.load(Ordering::SeqCst),
        0,
        "refused before building"
    );

    // Asked for explicitly, first-order DIIS runs, and the result says so.
    let run = closed_shell(first_order(ScfSettings::default()), interaction()).expect("diis");
    assert_eq!(run.provider.second_order, SecondOrderMode::Off);
    assert_eq!(run.provider.stability, StabilityMode::Off);
    assert!(!run.provider.response && !run.provider.native_kernel);
    assert!(run.scf.stability.is_none());
    assert!(probe.calls.load(Ordering::SeqCst) > 0);
    // The provider is the native integrals, so the energy is the native one;
    // the state says whose approximation is not in its budget.
    let native_run = rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        first_order(ScfSettings::default()),
    )
    .expect("native");
    assert_eq!(
        run.scf.energy_total.to_bits(),
        native_run.energy_total.to_bits()
    );
    assert!(
        run.scf
            .budget
            .omitted
            .iter()
            .any(|note| note.contains("`opaque kernel v1`")),
        "{:?}",
        run.scf.budget.omitted
    );
}

#[test]
fn derivative_consumers_are_refused_by_name_without_a_native_kernel() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let run = closed_shell(
        first_order(ScfSettings::default()),
        opaque(&integrals, "grid exchange, level 2", Exchange::Bare),
    )
    .expect("scf");
    for (consumer, words) in [
        (Consumer::Gradient, "an analytic nuclear gradient"),
        (Consumer::Hessian, "an analytic nuclear Hessian"),
        (
            Consumer::Polarizability,
            "an analytic polarizability response",
        ),
    ] {
        let error = run.molecular(consumer).expect_err("refused");
        let (code, text) = refusal(&error);
        assert_eq!(code, "UNSUPPORTED");
        assert!(text.contains(words), "{text}");
        assert!(text.contains("`grid exchange, level 2`"), "{text}");
        assert!(text.contains("a different energy"), "{text}");
        assert_eq!(
            run.provider.require(consumer).expect_err("refused").code(),
            "UNSUPPORTED"
        );
    }

    // Open shells take the same gate. Without the Newton rescue, which this
    // interaction has not declared it can serve, an open shell needs a level
    // shift and patience to converge on DIIS alone.
    let radical = molecule(
        &[("O", [0.0, 0.0, 0.107_851]), ("H", [0.0, 0.0, -0.862_809])],
        0,
        2,
    );
    let radical_basis = BasisSet::build("STO-3G", &radical).expect("basis");
    let radical_integrals = dense(&radical_basis);
    let settings = first_order(ScfSettings {
        level_shift: 0.5,
        max_iterations: 200,
        ..ScfSettings::default()
    });
    let uhf = provider::run_uhf(
        &Ctx::new(),
        &radical,
        &radical_basis,
        &MdEngine::new(),
        settings,
        opaque(&radical_integrals, "grid exchange, level 2", Exchange::Bare),
        None,
    )
    .expect("uhf");
    assert_eq!(
        uhf.molecular(Consumer::Gradient)
            .expect_err("refused")
            .code(),
        "UNSUPPORTED"
    );
    let rohf = provider::run_rohf(
        &Ctx::new(),
        &radical,
        &radical_basis,
        &MdEngine::new(),
        settings,
        opaque(&radical_integrals, "grid exchange, level 2", Exchange::Bare),
        rohf::Convention::default(),
    )
    .expect("rohf");
    assert_eq!(
        rohf.molecular(Consumer::Hessian)
            .expect_err("refused")
            .code(),
        "UNSUPPORTED"
    );

    // With the statement made, the reference handed out is the native one:
    // its analytic gradient has the native run's bits.
    let declared = closed_shell(ScfSettings::default(), native(&integrals, "native dense"))
        .expect("scf")
        .molecular(Consumer::Gradient)
        .expect("a native kernel has a gradient");
    let reference = rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("native");
    let got = analytic::gradient(&Ctx::new(), &mol, &basis, &declared).expect("gradient");
    let want = analytic::gradient(&Ctx::new(), &mol, &basis, &reference).expect("gradient");
    for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
        assert_eq!(g.to_bits(), w.to_bits());
    }
    assert!(declared.eri.is_none() && declared.fitting.is_none());
}

/// The contract on who scales exchange, both ways round, and the mismatch.
#[test]
fn exchange_is_scaled_once_by_whoever_the_interaction_names() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let eri = integrals.as_dense().expect("dense");
    let settings = first_order(ScfSettings::default());
    let half = Fraction(0.5);
    let whole = Fraction(1.0);
    let weighted = Weighted {
        inner: &integrals,
        weight: 0.5,
    };

    // Bare: the driver applies the contribution's fraction to the provider's K.
    let bare = provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings,
        opaque(&integrals, "bare", Exchange::Bare),
        Some(&half),
    )
    .expect("bare");
    assert_eq!(bare.provider.exchange, Exchange::Bare);
    assert!((bare.provider.exact_exchange - 0.5).abs() < f64::EPSILON);

    // Weighted: the provider's K already carries the half; the driver keeps
    // it whole, with no contribution and with one that asks for one.
    for term in [
        None,
        Some(&whole as &dyn qemicore_scf::fock::FockContribution),
    ] {
        let kept = provider::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings,
            opaque(&weighted, "weighted", Exchange::Weighted),
            term,
        )
        .expect("weighted");
        assert_eq!(kept.provider.exchange, Exchange::Weighted);
        assert!((kept.provider.exact_exchange - 1.0).abs() < f64::EPSILON);
        assert!(
            (kept.scf.energy_total - bare.scf.energy_total).abs() < 1e-9,
            "{} vs {}",
            kept.scf.energy_total,
            bare.scf.energy_total
        );
        // Both are the half-exchange functional, summed independently — and
        // neither is the full- or the quarter-exchange one.
        let summed = |fraction| closed_shell_energy(&mol, &basis, eri, &kept.scf.density, fraction);
        assert!((kept.scf.energy_total - summed(0.5)).abs() < 1e-9);
        assert!((kept.scf.energy_total - summed(1.0)).abs() > 1e-2);
        assert!((kept.scf.energy_total - summed(0.25)).abs() > 1e-2);
    }

    // The mismatch: a weighted provider beside a term that scales again.
    let error = provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings,
        opaque(&weighted, "weighted", Exchange::Weighted),
        Some(&half),
    )
    .expect_err("double scaling");
    let (code, text) = refusal(&error);
    assert_eq!(code, "INVALID_INPUT");
    assert!(text.starts_with("scf.provider.exchange"), "{text}");
    assert!(text.contains("applied twice"), "{text}");
    assert!(text.contains("`weighted`") && text.contains("test-exchange-fraction"));

    // A fraction that is no fraction is refused whoever scales.
    for bad in [1.5, -0.1, f64::NAN] {
        let term = Fraction(bad);
        let error = provider::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings,
            opaque(&integrals, "bare", Exchange::Bare),
            Some(&term),
        )
        .expect_err("fraction");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}

#[test]
fn native_storage_settings_and_an_unnamed_interaction_are_refused() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    for fock in [
        FockBuild::DensityFitted {
            auxiliary: DEFAULT_AUXILIARY,
        },
        FockBuild::Direct,
    ] {
        let settings = ScfSettings {
            fock,
            ..ScfSettings::default()
        };
        let error = closed_shell(settings, native(&integrals, "native dense")).expect_err("fock");
        let (code, text) = refusal(&error);
        assert_eq!(code, "UNSUPPORTED");
        assert!(text.contains("the native Fock build"), "{text}");
        assert!(text.contains("no density fit"), "{text}");
    }
    let keep = ScfSettings {
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let error = closed_shell(keep, native(&integrals, "native dense")).expect_err("keep");
    let (code, text) = refusal(&error);
    assert_eq!(code, "UNSUPPORTED");
    assert!(text.contains("keeping the dense integrals"), "{text}");

    for identity in ["", "  "] {
        let error =
            closed_shell(ScfSettings::default(), native(&integrals, identity)).expect_err("name");
        let (code, text) = refusal(&error);
        assert_eq!(code, "INVALID_INPUT");
        assert!(text.starts_with("scf.provider.identity"), "{text}");
    }
}

#[test]
fn cancellation_is_observed_before_and_inside_the_provider() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let settings = first_order(ScfSettings::default());

    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let probe = Probe::new(&integrals);
    let error = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        opaque(&probe, "probe", Exchange::Bare),
        None,
    )
    .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(probe.calls.load(Ordering::SeqCst), 0);

    // Raised from inside the third contraction: the driver stops there.
    let ctx = Ctx::new();
    let probe = Probe {
        cancel_at: Some(3),
        ..Probe::new(&integrals)
    };
    let error = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        opaque(&probe, "probe", Exchange::Bare),
        None,
    )
    .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(probe.calls.load(Ordering::SeqCst), 3);
}

#[test]
fn memory_is_refused_at_admission_and_from_inside_the_provider() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let settings = first_order(ScfSettings::default());
    let limit = 8 << 20;

    // The declared workspace is checked before anything is built.
    let ctx = Ctx::new().with_memory_limit(limit);
    let probe = Probe::new(&integrals);
    let interaction = Interaction {
        workspace_bytes: limit + 1,
        ..opaque(&probe, "probe", Exchange::Bare)
    };
    let error = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        interaction,
        None,
    )
    .expect_err("admission");
    assert!(matches!(
        error,
        QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == limit + 1
    ));
    assert_eq!(probe.calls.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.memory().used(), 0);

    // A workspace that fits is admitted, and runs.
    let fits = Interaction {
        workspace_bytes: limit,
        ..opaque(&probe, "probe", Exchange::Bare)
    };
    provider::run_rhf(&ctx, &mol, &basis, &MdEngine::new(), settings, fits, None).expect("fits");
    assert_eq!(ctx.memory().used(), 0);

    // The provider's own admission, on the driver's context, propagates.
    let greedy = Probe {
        demand: limit + 1,
        ..Probe::new(&integrals)
    };
    let error = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        opaque(&greedy, "probe", Exchange::Bare),
        None,
    )
    .expect_err("provider admission");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(greedy.calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
}
