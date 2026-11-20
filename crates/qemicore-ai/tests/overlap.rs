//! The learned overlap estimator against the committed weights.

use qemicore_ai::model;
use qemicore_ai::overlap::{self, LearnedOverlap};
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{Outcome, ProviderIdentity, ProviderKind};
use qemicore_stateprep::overlap::estimator::{self, OverlapEstimator};
use qemicore_stateprep::overlap::{
    DEFAULT_CONFIDENCE, Kind, Options, Report, Trial, repetitions, run,
};
use qemicore_stateprep::{Expansion, System};
use serde_json::json;

#[test]
fn the_committed_weights_refit_bit_for_bit() {
    let ctx = Ctx::new();
    let estimator = LearnedOverlap::committed(&ctx).expect("weights");
    let refit = overlap::fit(&ctx, &estimator.model().examples).expect("fit");
    assert_eq!(
        serde_json::to_string(&refit).unwrap(),
        serde_json::to_string(&estimator.model().regressor).unwrap()
    );
    assert_eq!(
        model::seal(estimator.model(), overlap::SCHEMA).expect("seal"),
        overlap::COMMITTED
    );
    assert_eq!(estimator.identity().kind, ProviderKind::Learned);
    assert_eq!(
        estimator.card().deterministic_default,
        "qemicore.stateprep.overlap"
    );
}

#[test]
fn an_in_distribution_trial_gets_an_estimate_and_nothing_else() {
    let ctx = Ctx::new();
    let estimator = LearnedOverlap::committed(&ctx).expect("weights");
    let system = overlap::hubbard(6, 2.5, false);
    let trial = overlap::neel(6).expect("neel");
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let out = estimator
        .recorded(&ctx, &system, &Trial::Determinants(&trial), &options)
        .expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    let report = out.value();
    let estimate = report.estimate.expect("an estimate");
    assert!(report.exact.is_none() && report.eckart_bound.is_none());
    assert_eq!(report.qpe.expect("repetitions").kind, Kind::Estimate);
    let interval = estimator
        .predict(&ctx, &system, &Trial::Determinants(&trial))
        .expect("interval");
    assert_eq!(interval.estimate.to_bits(), estimate.to_bits());
    assert!(interval.lower <= estimate && estimate <= interval.upper && interval.upper <= 1.0);
    // The accepted report and its decision record keep the interval.
    let [lower, upper] = report.estimate_interval.expect("an interval");
    assert_eq!(
        (lower.to_bits(), upper.to_bits()),
        (interval.lower.to_bits(), interval.upper.to_bits())
    );
    assert!(lower < estimate && estimate < upper, "[{lower}, {upper}]");
    assert_eq!(
        out.record().decision["estimate_interval"],
        json!([lower, upper])
    );
    assert_eq!(out.record().decision["estimate"], json!(estimate));
    // For the record: the exact figure the estimate stands in for.
    let exact = run(
        &ctx,
        &system,
        &Trial::Determinants(&trial),
        &Options::default(),
    )
    .expect("exact")
    .exact
    .expect("diagonalised")
    .overlap;
    println!(
        "estimate {estimate:.4} in [{:.4}, {:.4}], exact {exact:.4}",
        interval.lower, interval.upper
    );
}

#[test]
fn an_exact_report_passes_through_and_an_outlier_falls_back() {
    let ctx = Ctx::new();
    let estimator = LearnedOverlap::committed(&ctx).expect("weights");
    let system = overlap::hubbard(4, 2.0, false);
    let trial = overlap::neel(4).expect("neel");
    let options = Options::default();
    let out = estimator
        .recorded(&ctx, &system, &Trial::Determinants(&trial), &options)
        .expect("recorded");
    assert_eq!(out.record().outcome, Outcome::Accepted);
    assert_eq!(
        out.value(),
        &run(&ctx, &system, &Trial::Determinants(&trial), &options).unwrap()
    );
    // A strongly interacting eight-site chain: outside the envelope.
    let far = overlap::hubbard(8, 12.0, false);
    let neel = overlap::neel(8).expect("neel");
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let out = estimator
        .recorded(&ctx, &far, &Trial::Determinants(&neel), &options)
        .expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "UNSUPPORTED"),
        "{:?}",
        out.record()
    );
    assert!(out.value().estimate.is_none());
}

/// The learned estimator with its report edited afterwards: what the
/// never-worse check sees from a provider that misstates its interval.
struct Edited<'a, F> {
    learned: &'a LearnedOverlap,
    edit: F,
}

impl<F> OverlapEstimator for Edited<'_, F>
where
    F: Fn(Report) -> Result<Report> + Send + Sync,
{
    fn identity(&self) -> &ProviderIdentity {
        self.learned.identity()
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Report> {
        (self.edit)(self.learned.estimate(ctx, system, trial, options)?)
    }
}

#[test]
fn the_boundary_refuses_an_interval_that_misstates_the_estimate_or_the_bounds() {
    let ctx = Ctx::new();
    let learned = LearnedOverlap::committed(&ctx).expect("weights");

    // The learned interval moved off its own estimate.
    let system = overlap::hubbard(6, 2.5, false);
    let trial = overlap::neel(6).expect("neel");
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let shifted = Edited {
        learned: &learned,
        edit: |mut report: Report| {
            let estimate = report.estimate.expect("a learned estimate");
            let [_, upper] = report.estimate_interval.expect("a learned interval");
            assert!(upper > estimate);
            report.estimate_interval = Some([0.5 * (estimate + upper), upper]);
            Ok(report)
        },
    };
    let out = estimator::recorded(
        &ctx,
        &shifted,
        &system,
        &Trial::Determinants(&trial),
        &options,
    )
    .expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { .. }),
        "{:?}",
        out.record().outcome
    );
    let default = run(&ctx, &system, &Trial::Determinants(&trial), &options).expect("run");
    assert_eq!(out.value(), &default);
    assert!(default.estimate.is_none() && default.estimate_interval.is_none());

    // A proven lower bound: the free-fermion determinant of a weakly
    // interacting four-site chain, with the exact ground and first excited
    // levels as the spectral lower bounds. An estimate and interval wholly
    // below the bound are refused, and the bounded report stands.
    let system =
        overlap::free_fermion_basis(&ctx, &overlap::hubbard(4, 1.0, false)).expect("basis");
    let trial = Expansion::hartree_fock(4, 2, 2).expect("trial");
    let spectrum = run(
        &ctx,
        &system,
        &Trial::Determinants(&trial),
        &Options::default(),
    )
    .expect("exact")
    .exact
    .expect("diagonalised");
    let options = Options {
        exact: false,
        ground_lower_bound: Some(spectrum.ground_energy),
        excited_lower_bound: spectrum.excited_energy,
        ..Options::default()
    };
    let default = run(&ctx, &system, &Trial::Determinants(&trial), &options).expect("run");
    let bound = default
        .eckart_bound
        .into_iter()
        .chain(default.variance_bound)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(bound > 0.0, "no positive bound: {default:?}");
    let below = Edited {
        learned: &learned,
        edit: move |mut report: Report| {
            // The learned estimator passes a bounded report through.
            assert!(report.estimate.is_none() && report.estimate_interval.is_none());
            report.estimate = Some(0.5 * bound);
            report.estimate_interval = Some([0.25 * bound, 0.75 * bound]);
            report.qpe = Some(repetitions(
                0.5 * bound,
                Kind::Estimate,
                DEFAULT_CONFIDENCE,
            )?);
            Ok(report)
        },
    };
    let out = estimator::recorded(
        &ctx,
        &below,
        &system,
        &Trial::Determinants(&trial),
        &options,
    )
    .expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("proven lower bound")),
        "{:?}",
        out.record().outcome
    );
    assert_eq!(out.value(), &default);
}
