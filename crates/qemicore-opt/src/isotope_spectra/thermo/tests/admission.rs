use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

#[test]
fn exact_work_quote_and_malformed_controls_fail_closed() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let q = quote(&source, &part, settings()).unwrap();
    assert_eq!(
        q,
        quote_request(&[1, 1], spectrum_settings(), 2, settings()).unwrap()
    );
    let exact = Settings {
        max_symmetry_work: q.symmetry_work,
        ..settings()
    };
    assert_eq!(run(&Ctx::new(), &source, &part, exact).unwrap().quote(), q);
    let ctx = Ctx::new();
    assert_eq!(
        run(
            &ctx,
            &source,
            &part,
            Settings {
                max_symmetry_work: q.symmetry_work - 1,
                ..settings()
            }
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    assert_eq!(
        run(
            &ctx,
            &source,
            &part,
            Settings {
                max_symmetry_work: 0,
                ..settings()
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    for value in [-1., f64::NAN, f64::INFINITY] {
        for bad in [
            Settings {
                hessian_relative_tolerance: value,
                ..settings()
            },
            Settings {
                frequency_tolerance_cm1: value,
                ..settings()
            },
            Settings {
                inertia_relative_tolerance: value,
                ..settings()
            },
            Settings {
                energy_tolerance_hartree: value,
                ..settings()
            },
            Settings {
                entropy_tolerance_hartree_per_kelvin: value,
                ..settings()
            },
        ] {
            assert_eq!(
                run(&ctx, &source, &part, bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    let bad = Settings {
        conditions: rrho::Conditions {
            temperature: 0.,
            ..settings().conditions
        },
        ..settings()
    };
    assert_eq!(
        run(&ctx, &source, &part, bad).unwrap_err().code(),
        "INVALID_INPUT"
    );
    for g in [0, 65537] {
        assert!(quote_request(&[1, 1], spectrum_settings(), g, settings()).is_err());
    }
    assert!(quote_request(&[19], spectrum_settings(), 1, settings()).is_err());
    assert!(
        quote_request(
            &[1, 1],
            isotope::Settings {
                max_isotopologues: 3,
                ..spectrum_settings()
            },
            2,
            settings()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_parent_identity_and_geometry_are_required() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let ctx = Ctx::new();
    let different = hydrogen(0.02);
    assert_eq!(
        run(&ctx, &different, &part, settings()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let mut changed = source.molecule().clone();
    changed.atoms[0].position.z -= 0.2;
    let different_group = proper_symmetry::run(&Ctx::new(), &changed, group_settings()).unwrap();
    let different_part = species(&source, &different_group);
    assert_eq!(
        run(&ctx, &source, &different_part, settings())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_shared_parent_storage_is_retained_until_drop() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let bytes = quote(&source, &part, settings()).unwrap().required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = run(&ctx, &source, &part, settings()).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        run(&ctx, &source, &part, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, &source, &part, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &source, &part, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);

    let parent_bytes =
        source.quote().required_bytes + group.quote().required_bytes + part.quote().required_bytes;
    let shared = Ctx::new().with_memory_limit(parent_bytes + bytes);
    let owned_source = isotope::run(
        &shared,
        source.molecule(),
        source.hessian(),
        source.dipole_gradient(),
        spectrum_settings(),
    )
    .unwrap();
    let owned_group = proper_symmetry::run(&shared, source.molecule(), group_settings()).unwrap();
    let owned_part = isotope_species::run(
        &shared,
        &owned_group,
        owned_source.mixture(),
        isotope_species::Settings {
            max_action_applications: 1_000_000,
        },
    )
    .unwrap();
    assert_eq!(shared.memory().used(), parent_bytes);
    let owned = run(&shared, &owned_source, &owned_part, settings()).unwrap();
    assert_eq!(shared.memory().used(), parent_bytes + bytes);
    drop(owned);
    assert_eq!(shared.memory().used(), parent_bytes);
    drop(owned_part);
    drop(owned_group);
    drop(owned_source);
    assert_eq!(shared.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    suffix: &'static str,
    index: u64,
}
impl ProgressSink for CancelAt {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.suffix) && p.iteration == Some(self.index) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_model_kernel_components_agreement_and_final_return_frees_added_quota() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &source, &part, settings()).unwrap_err().code(),
        "CANCELLED"
    );
    for (suffix, index) in [
        ("model", 0),
        ("model", 2),
        ("isotope-thermo", 0),
        ("isotope-thermo", 2),
        ("agreement", 1),
        ("combine", 0),
        ("isotope-thermo", 4),
    ] {
        let ctx = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: ctx.clone(),
            suffix,
            index,
        });
        let ctx = ctx.with_progress(sink);
        assert_eq!(
            run(&ctx, &source, &part, settings()).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let shared = Ctx::new();
    let owned_source = isotope::run(
        &shared,
        source.molecule(),
        source.hessian(),
        source.dipole_gradient(),
        spectrum_settings(),
    )
    .unwrap();
    let owned_group = proper_symmetry::run(&shared, source.molecule(), group_settings()).unwrap();
    let owned_part = isotope_species::run(
        &shared,
        &owned_group,
        owned_source.mixture(),
        isotope_species::Settings {
            max_action_applications: 1_000_000,
        },
    )
    .unwrap();
    let parent_bytes = shared.memory().used();
    let sink = Arc::new(CancelAt {
        ctx: shared.clone(),
        suffix: "isotope-thermo",
        index: 2,
    });
    let shared = shared.with_progress(sink);
    assert_eq!(
        run(&shared, &owned_source, &owned_part, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(shared.memory().used(), parent_bytes);
    drop(owned_part);
    drop(owned_group);
    drop(owned_source);
    assert_eq!(shared.memory().used(), 0);
}
