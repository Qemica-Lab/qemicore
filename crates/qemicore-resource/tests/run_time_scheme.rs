//! A scheme chosen at run time flows through every factory scenario.
//!
//! The factory scenarios take `S: QecScheme + Copy` by value. Before
//! `impl QecScheme for &T` a `&dyn QecScheme` could not be passed, so a job
//! could not pick its code at run time. Here every scenario is run three ways
//! on the surface code — the concrete type, a `&dyn QecScheme` (borrowed from
//! a `Box`), and the comparable value [`Scheme`] built from a [`QecSchemeId`] —
//! and the outputs (everything but the echoed controls, whose `Debug` text
//! names the wrapper) are required to be identical as text, which pins every
//! float bit. A memory-only bivariate bicycle code is refused by every
//! scenario, as `Unsupported`, in its own words.

use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::factory::heterogeneous::{self as het, Lane, optimization as hopt};
use qemicore_resource::factory::optimization::{self as opt, Objective};
use qemicore_resource::qec::{QecSchemeId, Scheme, bivariate_bicycle::BivariateBicycle};
use qemicore_resource::{
    Device, QecScheme, SurfaceCode,
    factory::{self, Settings},
};
use std::fmt::Write as _;

const LANES: [Lane; 2] = [
    Lane {
        distance: 3,
        levels: 1,
        states: 3,
    },
    Lane {
        distance: 5,
        levels: 2,
        states: 1,
    },
];

/// Every scenario's output under `code`, as text, without the echoed controls.
#[allow(
    clippy::too_many_lines,
    reason = "one flat list of scenarios is easier to audit than a table of closures"
)]
fn witness<S: QecScheme + Copy>(code: S) -> String {
    let ctx = Ctx::new();
    let mut out = String::new();
    let tight = Settings {
        injection_error: 2e-3,
        target_failure: 1e-3,
        max_levels: 2,
        max_distance: 31,
        toffoli_steps: 3,
    };
    for device in [
        Device::default(),
        Device {
            error_rate: 1e-4,
            cycle_seconds: 2e-7,
        },
        Device {
            error_rate: 2e-2,
            cycle_seconds: 1e-6,
        },
    ] {
        for model in [Settings::default(), tight] {
            for toffolis in [0, 2, 1_000_000] {
                writeln!(
                    out,
                    "serial {:?}",
                    factory::estimate(&ctx, code, device, 100, toffolis, model)
                )
                .unwrap();
                for factories in [1, 2, 4] {
                    writeln!(
                        out,
                        "parallel {:?}",
                        factory::estimate_parallel(
                            &ctx, code, device, 100, toffolis, model, factories
                        )
                    )
                    .unwrap();
                }
                let request = het::Request {
                    code,
                    device,
                    logical_qubits: 10,
                    toffolis,
                    model,
                    data_distance: 7,
                    lanes: &LANES,
                };
                writeln!(
                    out,
                    "heterogeneous {:?} {:?}",
                    het::workspace_bytes(request),
                    het::estimate(&ctx, request).map(|e| format!("{:?}", e.outcome()))
                )
                .unwrap();
            }
            let request = opt::Request {
                code,
                device,
                logical_qubits: 100,
                toffolis: 1_000_000,
                model,
                search: opt::Search {
                    levels: [1, 2],
                    distances: [3, 31],
                    objective: Objective::Qubits,
                    max_qubits: Some(400_000),
                    ..opt::Search::default()
                },
            };
            writeln!(
                out,
                "optimized {:?} {:?}",
                opt::workspace_bytes(request),
                opt::select(&ctx, request).map(|s| format!(
                    "{:?} {:?} {:?} {:?}",
                    s.candidates(),
                    s.frontier(),
                    s.selected_index(),
                    opt::record::copy(&ctx, &s).map(|r| format!("{:?}", r.get()))
                ))
            )
            .unwrap();
            let request = hopt::Request {
                code,
                device,
                logical_qubits: 10,
                toffolis: 2,
                model,
                search: hopt::Search {
                    factories: [1, 2],
                    levels: [1, 2],
                    distances: [3, 5],
                    data_distances: [3, 7],
                    objective: Objective::ExpectedSeconds,
                    ..hopt::Search::default()
                },
            };
            writeln!(
                out,
                "heterogeneous-optimized {:?} {:?}",
                hopt::candidate_count(request),
                hopt::select(&ctx, request).map(|s| format!(
                    "{:?} {:?} {:?} {:?}",
                    s.candidates()
                        .iter()
                        .map(|c| (c.outcome(), c.status()))
                        .collect::<Vec<_>>(),
                    s.frontier(),
                    s.selected_index(),
                    hopt::record::copy(&ctx, &s).map(|r| format!("{:?}", r.get()))
                ))
            )
            .unwrap();
        }
        writeln!(out, "physical {:?}", code.physical(device, 100, 1e9, 0.01)).unwrap();
    }
    out
}

#[test]
fn a_dyn_scheme_and_a_scheme_value_cost_bit_for_bit_what_the_type_costs() {
    let concrete = witness(SurfaceCode::default());
    let boxed: Box<dyn QecScheme> = Box::new(SurfaceCode::default());
    let dynamic: &dyn QecScheme = &*boxed;
    assert_eq!(witness(dynamic), concrete);
    assert_eq!(witness(QecSchemeId::default().scheme()), concrete);
    assert_eq!(witness(Scheme::default()), concrete);
    // The witness is not vacuous: it holds estimates, refusals and records.
    assert!(concrete.contains("Estimated"), "{concrete}");
    assert!(concrete.contains("Unavailable"), "{concrete}");
    assert!(concrete.matches("Ok(").count() > 50, "{concrete}");
    // Another surface code through the same dynamic route moves the numbers.
    let other: &dyn QecScheme = &SurfaceCode {
        threshold: 5e-3,
        prefactor: 0.03,
    };
    assert_ne!(witness(other), concrete);
}

fn unsupported<T: std::fmt::Debug>(result: Result<T, QError>) -> String {
    match result {
        Err(QError::Unsupported { what, hint }) => {
            assert!(what.contains("bivariate-bicycle-[[144,12,12]]"), "{what}");
            hint.unwrap_or_default()
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn a_memory_only_code_is_refused_by_every_factory_scenario() {
    let ctx = Ctx::new();
    let device = Device::default();
    let model = Settings::default();
    let boxed: Box<dyn QecScheme> = Box::new(BivariateBicycle::default());
    let code: &dyn QecScheme = &*boxed;
    // `max_distance` must be one the scheme admits, or the limit check would
    // refuse first; the refusal under test comes before it anyway.
    let hints = [
        unsupported(factory::estimate(&ctx, code, device, 12, 10, model)),
        unsupported(factory::estimate_parallel(
            &ctx, code, device, 12, 10, model, 2,
        )),
        unsupported(
            het::estimate(
                &ctx,
                het::Request {
                    code,
                    device,
                    logical_qubits: 12,
                    toffolis: 1,
                    model,
                    data_distance: 12,
                    lanes: &LANES,
                },
            )
            .map(|_| ()),
        ),
        unsupported(
            opt::select(
                &ctx,
                opt::Request {
                    code,
                    device,
                    logical_qubits: 12,
                    toffolis: 1,
                    model,
                    search: opt::Search::default(),
                },
            )
            .map(|_| ()),
        ),
        unsupported(
            hopt::select(
                &ctx,
                hopt::Request {
                    code,
                    device,
                    logical_qubits: 12,
                    toffolis: 1,
                    model,
                    search: hopt::Search::default(),
                },
            )
            .map(|_| ()),
        ),
    ];
    for hint in hints {
        assert!(hint.contains("memory only"), "{hint}");
        assert!(hint.contains("lattice-surgery"), "{hint}");
    }
    // The same refusal through the comparable run-time value.
    let gross = QecSchemeId::Gross.scheme();
    unsupported(factory::estimate(&ctx, gross, device, 12, 10, model));
}

#[test]
fn the_selector_serializes_to_stable_names_and_defaults_to_the_surface_code() {
    assert_eq!(QecSchemeId::default(), QecSchemeId::SurfaceCode);
    assert_eq!(
        QecSchemeId::default().scheme(),
        Scheme::SurfaceCode(SurfaceCode::default())
    );
    let names: Vec<String> = QecSchemeId::ALL
        .iter()
        .map(|id| serde_json::to_string(id).unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "\"surface_code\"",
            "\"bb_72_12_6\"",
            "\"bb_90_8_10\"",
            "\"bb_108_8_10\"",
            "\"bb_144_12_12\"",
            "\"bb_288_12_18\"",
        ]
    );
    for id in QecSchemeId::ALL {
        let text = serde_json::to_string(&id).unwrap();
        assert_eq!(serde_json::from_str::<QecSchemeId>(&text).unwrap(), id);
        let scheme = id.scheme();
        assert_eq!(scheme.validate(), Ok(()), "{id:?}");
        assert_eq!(
            scheme.logical_operations().is_ok(),
            id == QecSchemeId::SurfaceCode,
            "{id:?}"
        );
    }
    assert!(serde_json::from_str::<QecSchemeId>("\"color_code\"").is_err());
    // Distinct schemes are distinct values, so owned requests stay comparable.
    assert_ne!(QecSchemeId::Gross.scheme(), QecSchemeId::Bb288.scheme());
}
