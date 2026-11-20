//! Factory scenarios costed through `QecScheme`: the surface code unchanged,
//! and a second scheme costed by hand through every scenario.
//!
//! Two halves, and each is an independent reference for the other's subject.
//! The surface code is held to a fingerprint taken from the estimators as they
//! were when its law was written into them, so moving the law behind the trait
//! is shown to have moved nothing. The second scheme shares no relation with
//! the surface code and is costed here by hand, so any module that still held
//! a surface-code relation would return a different number for it.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        parallel_factory::Estimate,
        result::{FactoryInfo, FactoryResources},
    },
};
use qemicore_resource::factory::heterogeneous::{self as het, Lane, optimization as hopt};
use qemicore_resource::factory::optimization::{self as opt, Objective};
use qemicore_resource::qec::{Physical, UNACHIEVABLE};
use qemicore_resource::{
    Device, QecScheme, Relations, SurfaceCode,
    factory::{self, Settings},
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

const CODES: [SurfaceCode; 2] = [
    SurfaceCode {
        threshold: 1e-2,
        prefactor: 0.1,
    },
    SurfaceCode {
        threshold: 5e-3,
        prefactor: 0.03,
    },
];

const DEVICES: [Device; 3] = [
    Device {
        error_rate: 1e-3,
        cycle_seconds: 1e-6,
    },
    Device {
        error_rate: 1e-4,
        cycle_seconds: 2e-7,
    },
    // At or above both thresholds: every scenario must report that, not counts.
    Device {
        error_rate: 2e-2,
        cycle_seconds: 1e-6,
    },
];

fn models() -> [Settings; 3] {
    [
        Settings::default(),
        Settings {
            injection_error: 0.,
            ..Settings::default()
        },
        Settings {
            injection_error: 2e-3,
            target_failure: 1e-3,
            max_levels: 2,
            max_distance: 31,
            toffoli_steps: 3,
        },
    ]
}

const LANES: [Lane; 3] = [
    Lane {
        distance: 3,
        levels: 1,
        states: 2,
    },
    Lane {
        distance: 5,
        levels: 2,
        states: 1,
    },
    Lane {
        distance: 7,
        levels: 1,
        states: 1,
    },
];

const ONE_LANE: [Lane; 1] = [Lane {
    distance: 7,
    levels: 2,
    states: 4,
}];

/// Every public surface-code factory output, as text: counts, float digits,
/// model lines, refusals and their messages.
#[allow(
    clippy::too_many_lines,
    reason = "one flat list of scenarios is easier to audit than a table of closures"
)]
fn surface_witness() -> String {
    let ctx = Ctx::new();
    let mut out = String::new();
    for code in CODES {
        for device in DEVICES {
            for model in models() {
                for toffolis in [0, 2, 1_000_000, 1_000_000_000] {
                    writeln!(
                        out,
                        "serial {:?}",
                        factory::estimate(&ctx, code, device, 100, toffolis, model)
                    )
                    .unwrap();
                    for factories in 0..=5 {
                        writeln!(
                            out,
                            "parallel {factories} {:?}",
                            factory::estimate_parallel(
                                &ctx, code, device, 100, toffolis, model, factories
                            )
                        )
                        .unwrap();
                    }
                }
                for (data_distance, lanes) in [
                    (9, &LANES[..]),
                    (5, &ONE_LANE[..]),
                    (4, &LANES[..]),
                    (model.max_distance + 2, &LANES[..]),
                ] {
                    for toffolis in [0, 2, 1_000_000] {
                        let request = het::Request {
                            code,
                            device,
                            logical_qubits: 10,
                            toffolis,
                            model,
                            data_distance,
                            lanes,
                        };
                        writeln!(
                            out,
                            "heterogeneous {:?} {:?}",
                            het::workspace_bytes(request),
                            het::estimate(&ctx, request).map(|e| format!(
                                "{:?} {:?}",
                                e.controls(),
                                e.outcome()
                            ))
                        )
                        .unwrap();
                    }
                }
                for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
                    for distances in [[3, 31], [5, 9], [4, 8], [3, 33]] {
                        let request = opt::Request {
                            code,
                            device,
                            logical_qubits: 100,
                            toffolis: 1_000_000,
                            model,
                            search: opt::Search {
                                levels: [1, 2],
                                distances,
                                objective,
                                max_qubits: Some(400_000),
                                max_expected_seconds: Some(3e3),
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
                    }
                    for (distances, data_distances) in
                        [([3, 5], [3, 7]), ([5, 5], [9, 9]), ([4, 6], [3, 5])]
                    {
                        let request = hopt::Request {
                            code,
                            device,
                            logical_qubits: 10,
                            toffolis: 2,
                            model,
                            search: hopt::Search {
                                factories: [1, 3],
                                levels: [1, 2],
                                distances,
                                data_distances,
                                objective,
                                max_qubits: Some(9_000),
                                ..hopt::Search::default()
                            },
                        };
                        writeln!(
                            out,
                            "heterogeneous-optimized {:?} {:?} {:?}",
                            hopt::candidate_count(request),
                            hopt::workspace_bytes(request),
                            hopt::select(&ctx, request).map(|s| format!(
                                "{:?} {:?} {:?} {:?}",
                                s.candidates()
                                    .iter()
                                    .map(|c| (c.controls(), c.outcome(), c.status()))
                                    .collect::<Vec<_>>(),
                                s.frontier(),
                                s.selected_index(),
                                hopt::record::copy(&ctx, &s).map(|r| format!("{:?}", r.get()))
                            ))
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    // Refusals whose messages name a code rule or a limit.
    for (code, model) in [
        (
            SurfaceCode {
                threshold: 0.,
                ..CODES[0]
            },
            Settings::default(),
        ),
        (
            SurfaceCode {
                prefactor: 1.5,
                ..CODES[0]
            },
            Settings::default(),
        ),
        (
            CODES[0],
            Settings {
                max_distance: 4,
                ..Settings::default()
            },
        ),
        (
            CODES[0],
            Settings {
                max_distance: 1,
                ..Settings::default()
            },
        ),
        (
            CODES[0],
            Settings {
                max_distance: 257,
                ..Settings::default()
            },
        ),
        (
            CODES[0],
            Settings {
                max_levels: 9,
                ..Settings::default()
            },
        ),
    ] {
        writeln!(
            out,
            "refused {:?} {:?}",
            factory::estimate(&ctx, code, DEVICES[0], 100, 7, model),
            factory::estimate_parallel(&ctx, code, DEVICES[0], 100, 7, model, 2)
        )
        .unwrap();
    }
    out
}

/// The hash was printed by this same function before any estimator took a
/// scheme: `factory.rs` and its children then held `prefactor·(p/p_th)^((d+1)/2)`,
/// `2d²`, `steps·d` and `step_by(2)` at every call site. It covers 978 results:
/// both constants moved, three devices including one above threshold, three
/// models, zero to 10⁹ Toffolis, zero to five factories, feasible, capped,
/// missed-target and above-threshold optimizer rows, record copies, and the
/// refusals for bad windows, lanes, limits and code constants with their
/// messages.
#[test]
fn surface_code_outputs_keep_the_frozen_pre_trait_fingerprint() {
    let text = surface_witness();
    assert_eq!(text.lines().count(), 978);
    let hash = qemicore_common::hash::content_hash(&text, "qec-scheme-factory-surface/1").unwrap();
    println!("SURFACE_FACTORY_WITNESS {hash}");
    assert_eq!(
        hash.to_string(),
        "5bcc6e0409fca29d3e48569496760265ab27636bd3f2f86c5cacd10808d2a25e"
    );
}

/// The words of the two model lines and of the threshold refusal, as they
/// were written out in the estimators before the scheme supplied them.
#[test]
fn surface_code_lines_read_as_they_did_before_the_scheme_supplied_them() {
    let ctx = Ctx::new();
    let code = SurfaceCode::default();
    let device = Device::default();
    let settings = Settings::default();
    let serial = factory::estimate(&ctx, code, device, 100, 1_000_000, settings).unwrap();
    let FactoryInfo::Estimated { model, .. } = &serial else {
        panic!("{serial:?}")
    };
    for clause in [
        "Consumption is an assumed 1 d-cycle steps per Toffoli, not T-depth. ",
        "Eq. (10): p_L=0.1*(p/0.01)^((d+1)/2) per tile per code cycle, p=0.001, cycle=0.000001 s; \
         2d^2 physical qubits per tile. ",
        "First feasible level 1..3, smallest odd d 3..255; not space-time optimized. ",
    ] {
        assert!(model.contains(clause), "{clause}\n{model}");
    }
    let parallel =
        factory::estimate_parallel(&ctx, code, device, 100, 1_000_000, settings, 3).unwrap();
    let Estimate::Estimated { model, .. } = &parallel else {
        panic!("{parallel:?}")
    };
    for clause in [
        "Consumption=1 d-cycle steps per Toffoli. ",
        "p_L=0.1*(p/0.01)^((d+1)/2) per tile per code cycle; p=0.001, cycle=0.000001 s, \
         2d^2 qubits per tile. ",
        "Target=0.01, first feasible level 1..3, smallest odd distance 3..255. ",
    ] {
        assert!(model.contains(clause), "{clause}\n{model}");
    }
    let above = Device {
        error_rate: 2e-2,
        ..device
    };
    let FactoryInfo::Unavailable { reason, .. } =
        factory::estimate(&ctx, code, above, 100, 7, settings).unwrap()
    else {
        panic!("an above-threshold device has no counts")
    };
    assert_eq!(
        reason,
        "physical error is at or above the surface-code threshold"
    );

    // The trait stays usable as an object, as the data-only estimate calls
    // it, and through one it states the tile the serial search just charged:
    // `2d²` qubits for each of its tiles.
    let object: &dyn QecScheme = &code;
    let FactoryInfo::Estimated { resources, .. } = &serial else {
        unreachable!()
    };
    let per_tile = object.tile_qubits(resources.distance).unwrap();
    assert_eq!(per_tile, 2 * u64::from(resources.distance).pow(2));
    let tiles = resources.data_tiles + resources.factory_tiles + resources.buffer_tiles;
    assert_eq!(resources.total_qubits, tiles * per_tile);
}

/// How the second scheme misbehaves, when a test wants it to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    /// It does not.
    Sound,
    /// Below threshold, but states no error rate at any distance.
    Silent,
    /// States a rate that is not a number.
    NanRate,
    /// States a rate below zero, which would lower every modeled failure.
    NegativeRate,
    /// States a rate without bound.
    InfiniteRate,
    /// States a step that lasts no time.
    ZeroStep,
    /// States a step that lasts less than no time.
    NegativeStep,
    /// States a step that never ends.
    InfiniteStep,
    /// Admits no distance at all.
    NoDistance,
}

/// A code that differs from the surface code in everything a factory reads.
///
/// Test-only, and a model of no real code: each relation is chosen to be
/// unlike the surface code's and easy to cost by hand.
///
/// | relation                  | this scheme              | surface code            |
/// |---------------------------|--------------------------|-------------------------|
/// | tile error per code cycle | `prefactor·(p/p_th)^d`   | `A·(p/p_th)^((d+1)/2)`  |
/// | qubits per tile           | `3d² + 1`                | `2d²`                   |
/// | cycles per logical step   | `2d + 1`                 | `d`                     |
/// | admissible distances      | every `d ≥ 2`            | odd `d ≥ 3`             |
/// | threshold, prefactor      | `0.25`, `0.5`            | `0.01`, `0.1`           |
#[derive(Debug, Clone, Copy, PartialEq)]
struct Brick {
    threshold: f64,
    prefactor: f64,
    fault: Fault,
}

const BRICK: Brick = Brick {
    threshold: 0.25,
    prefactor: 0.5,
    fault: Fault::Sound,
};

impl QecScheme for Brick {
    fn name(&self) -> &'static str {
        "brick-code"
    }

    fn model(&self) -> String {
        "brick code: test-only relations".into()
    }

    fn physical(
        &self,
        device: Device,
        logical_qubits: u64,
        logical_operations: f64,
        target_failure: f64,
    ) -> Physical {
        let distance = (2..=255)
            .find(|&d| {
                self.tile_cycle_error(device, d)
                    .is_some_and(|rate| rate * logical_operations <= target_failure)
            })
            .unwrap_or(UNACHIEVABLE);
        Physical {
            distance,
            data_qubits: self
                .tile_qubits(distance)
                .map_or(u64::MAX, |q| logical_qubits.saturating_mul(q)),
            seconds: logical_operations * self.cycles_per_step(distance) * device.cycle_seconds,
            model: self.model(),
        }
    }

    fn validate(&self) -> Result<(), &'static str> {
        if self.threshold > 0. && self.threshold < 1. && self.prefactor > 0. {
            Ok(())
        } else {
            Err("brick threshold must lie in (0, 1) and its prefactor be positive")
        }
    }

    fn below_threshold(&self, device: Device) -> bool {
        device.error_rate < self.threshold
    }

    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64> {
        if !self.below_threshold(device) || !self.admissible_distance(distance) {
            return None;
        }
        let rate = self.prefactor
            * (device.error_rate / self.threshold).powi(i32::try_from(distance).ok()?);
        match self.fault {
            Fault::Silent => None,
            Fault::NanRate => Some(f64::NAN),
            Fault::NegativeRate => Some(-rate),
            Fault::InfiniteRate => Some(f64::INFINITY),
            _ => Some(rate),
        }
    }

    fn tile_qubits(&self, distance: u32) -> Option<u64> {
        let d = u64::from(distance);
        d.checked_mul(d)?.checked_mul(3)?.checked_add(1)
    }

    fn cycles_per_step(&self, distance: u32) -> f64 {
        let cycles = 2. * f64::from(distance) + 1.;
        match self.fault {
            Fault::ZeroStep => 0.,
            Fault::NegativeStep => -cycles,
            Fault::InfiniteStep => f64::INFINITY,
            _ => cycles,
        }
    }

    fn admissible_distance(&self, distance: u32) -> bool {
        distance >= 2 && self.fault != Fault::NoDistance
    }

    fn relations(&self) -> Relations {
        Relations {
            tile_cycle_error: format!("brick p_L={}*(p/{})^d", self.prefactor, self.threshold),
            source: "Brick (test)",
            tile_qubits: "3d^2+1",
            step: "(2d+1)-cycle",
            distances: "integer",
        }
    }
}

/// `p/p_th = 0.1`, so a tile fails with `0.5·10^-d` per cycle. Above the
/// surface code's `0.01` threshold: a module still comparing against that
/// would report no machine at all.
const TENTH: Device = Device {
    error_rate: 0.025,
    cycle_seconds: 1e-6,
};

/// `p/p_th = 0.01`, so a tile fails with `0.5·10^-2d` per cycle.
const HUNDREDTH: Device = Device {
    error_rate: 0.0025,
    cycle_seconds: 1e-6,
};

/// Noiseless injection: every 15-to-1 round accepts and outputs no error, so
/// one level is eleven steps per state, two are `15·11 + 11 = 176`, and the
/// only failure left is the code's. An even ceiling, which the surface code
/// would refuse.
fn noiseless(target_failure: f64, max_levels: u32, max_distance: u32) -> Settings {
    Settings {
        injection_error: 0.,
        target_failure,
        max_levels,
        max_distance,
        toffoli_steps: 1,
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs(),
        "{actual:e} != {expected:e}"
    );
}

fn serial(code: Brick, device: Device, toffolis: u64, settings: Settings) -> FactoryInfo {
    factory::estimate(&Ctx::new(), code, device, 10, toffolis, settings).unwrap()
}

/// Ten logical qubits and five Toffolis, costed on paper.
///
/// Twenty T states. Tiles: 10 data + 1 Toffoli ancilla + 11 factory + 4 ready
/// = 26. Steps: 20·11 preparing + 5·1 consuming = 225. At distance `d` that is
/// `225·(2d+1)` cycles, and the modeled failure is
/// `26 · 225·(2d+1) · 0.5·10^-d = 2925·(2d+1)·10^-d`:
///
/// | d | failure   |
/// |---|-----------|
/// | 5 | 0.32175   |
/// | 6 | 0.038025  |
/// | 7 | 0.0043875 |
///
/// Against a target of 0.05 the answer is `d = 6`: even, so a search stepping
/// odd distances from 3 would return 7 with 3848 qubits instead. At `d = 6` a
/// tile is `3·36 + 1 = 109` qubits and a step is 13 cycles.
#[test]
fn a_second_scheme_is_costed_by_its_own_law_in_the_serial_search() {
    let info = serial(BRICK, TENTH, 5, noiseless(0.05, 1, 6));
    let FactoryInfo::Estimated { resources, model } = &info else {
        panic!("{info:?}")
    };
    let FactoryResources {
        levels,
        distance,
        t_states,
        data_tiles,
        factory_tiles,
        buffer_tiles,
        data_qubits,
        factory_qubits,
        buffer_qubits,
        total_qubits,
        expected_seconds,
        expected_factory_seconds,
        expected_code_cycles,
        expected_raw_states,
        output_error,
        magic_state_failure_estimate,
        logical_failure_estimate,
        total_failure_estimate,
        target_failure,
        level_profiles,
    } = resources;
    assert_eq!((*levels, *distance, *t_states), (1, 6, 20));
    assert_eq!((*data_tiles, *factory_tiles, *buffer_tiles), (11, 11, 4));
    assert_eq!(
        (*data_qubits, *factory_qubits, *buffer_qubits),
        (1199, 1199, 436)
    );
    assert_eq!(*total_qubits, 2834);
    assert_eq!(expected_code_cycles.to_bits(), 2925_f64.to_bits());
    close(*expected_seconds, 2925e-6);
    // 220 preparation steps of 13 cycles each.
    close(*expected_factory_seconds, 2860e-6);
    assert_eq!(expected_raw_states.to_bits(), 300_f64.to_bits());
    assert_eq!(output_error.to_bits(), 0_f64.to_bits());
    assert_eq!(magic_state_failure_estimate.to_bits(), 0_f64.to_bits());
    close(*logical_failure_estimate, 0.038_025);
    close(*total_failure_estimate, 0.038_025);
    assert_eq!(target_failure.to_bits(), 0.05_f64.to_bits());
    assert_eq!(level_profiles.len(), 1);

    // The line states the law that was applied, in the scheme's words, and
    // none of the surface code's.
    for clause in [
        "Consumption is an assumed 1 (2d+1)-cycle steps per Toffoli, not T-depth. ",
        "Brick (test): brick p_L=0.5*(p/0.25)^d per tile per code cycle, p=0.025, \
         cycle=0.000001 s; 3d^2+1 physical qubits per tile. ",
        "First feasible level 1..1, smallest integer d 2..6; not space-time optimized. ",
        // The protocol's clauses are not the scheme's and do not move.
        "one reusable 11-tile, 11-step 15-to-1 block",
    ] {
        assert!(model.contains(clause), "{clause}\n{model}");
    }
    for surface in ["(d+1)/2", "2d^2", "odd", "Eq. (10)", " d-cycle"] {
        assert!(!model.contains(surface), "{surface}\n{model}");
    }

    // One distance short of the answer, the search says so and returns no counts.
    let FactoryInfo::Unavailable { reason, .. } = serial(BRICK, TENTH, 5, noiseless(0.05, 1, 5))
    else {
        panic!("d = 5 misses the target")
    };
    assert_eq!(
        reason,
        "no level/distance within the stated search limits meets the modeled failure target"
    );
    // The tighter target of the table's last row is met at 7, not before.
    let FactoryInfo::Estimated { resources, .. } = serial(BRICK, TENTH, 5, noiseless(0.01, 1, 8))
    else {
        panic!("d = 7 meets 0.01")
    };
    assert_eq!((resources.distance, resources.total_qubits), (7, 26 * 148));
    // No Toffolis: no factory, no time, no failure, and the smallest distance
    // the scheme has, which is 2 and not the surface code's 3. 3·4 + 1 = 13.
    let FactoryInfo::Estimated { resources, .. } = serial(BRICK, TENTH, 0, noiseless(0.05, 1, 6))
    else {
        panic!("zero work is always feasible")
    };
    assert_eq!(
        (resources.distance, resources.levels, resources.total_qubits),
        (2, 0, 130)
    );

    // The threshold is the scheme's: 0.3 is above 0.25, and the reason names it.
    let above = Device {
        error_rate: 0.3,
        ..TENTH
    };
    let FactoryInfo::Unavailable { reason, .. } = serial(BRICK, above, 5, noiseless(0.05, 1, 6))
    else {
        panic!("an above-threshold device has no counts")
    };
    assert_eq!(
        reason,
        "physical error is at or above the brick-code threshold"
    );
    // ...and this workload is one the surface code cannot be asked for at
    // all, which is what makes the numbers above the second scheme's own.
    assert!(matches!(
        factory::estimate(
            &Ctx::new(),
            SurfaceCode::default(),
            TENTH,
            10,
            5,
            noiseless(0.05, 1, 7)
        )
        .unwrap(),
        FactoryInfo::Unavailable { .. }
    ));
}

/// The same workload behind two factories at a barrier.
///
/// Noiseless lanes have no variance, so the barrier takes `ceil(4/2)·11 = 22`
/// steps per Toffoli exactly. Tiles: 11 data and ancilla + 2·11 factory + 4
/// ready = 37. Steps: 5·22 + 5 = 115. Failure `37·115·(2d+1)·0.5·10^-d`:
/// 0.234 at `d = 5`, 0.0276575 at `d = 6`. So `d = 6` again, with
/// `37·109 = 4033` qubits and `115·13 = 1495` cycles.
#[test]
fn a_second_scheme_is_costed_by_its_own_law_at_the_parallel_barrier() {
    let ctx = Ctx::new();
    let settings = noiseless(0.05, 1, 6);
    let estimate = factory::estimate_parallel(&ctx, BRICK, TENTH, 10, 5, settings, 2).unwrap();
    let Estimate::Estimated {
        resources: r,
        model,
    } = &estimate
    else {
        panic!("{estimate:?}")
    };
    assert_eq!(
        (r.factories, r.levels, r.distance, r.t_states),
        (2, 1, 6, 20)
    );
    assert_eq!((r.data_tiles, r.factory_tiles, r.buffer_tiles), (11, 22, 4));
    assert_eq!(r.total_qubits, 4033);
    for bound in [r.expected_code_cycles.lower, r.expected_code_cycles.upper] {
        assert_eq!(bound.to_bits(), 1495_f64.to_bits());
    }
    close(r.expected_seconds.upper, 1495e-6);
    // 110 preparation steps of 13 cycles each.
    close(r.expected_factory_seconds.upper, 1430e-6);
    close(r.logical_failure_upper_estimate, 0.027_657_5);
    close(r.total_failure_upper_estimate, 0.027_657_5);
    for clause in [
        "Consumption=1 (2d+1)-cycle steps per Toffoli. ",
        "brick p_L=0.5*(p/0.25)^d per tile per code cycle; p=0.025, cycle=0.000001 s, \
         3d^2+1 qubits per tile. ",
        "Target=0.05, first feasible level 1..1, smallest integer distance 2..6. ",
    ] {
        assert!(model.contains(clause), "{clause}\n{model}");
    }
    for surface in ["(d+1)/2", "2d^2", "odd", " d-cycle"] {
        assert!(!model.contains(surface), "{surface}\n{model}");
    }

    // One factory is the serial machine of the test above, number for number.
    let Estimate::Estimated { resources: one, .. } =
        factory::estimate_parallel(&ctx, BRICK, TENTH, 10, 5, settings, 1).unwrap()
    else {
        panic!("one factory at d = 6 meets the target")
    };
    assert_eq!((one.distance, one.total_qubits), (6, 2834));
    assert_eq!(one.expected_code_cycles.upper.to_bits(), 2925_f64.to_bits());
    close(one.total_failure_upper_estimate, 0.038_025);

    // The barrier search starts at the scheme's floor, 2, not at the surface
    // code's 3. One Toffoli on the quieter device, where a tile at `d = 2`
    // fails with 0.5e-4 per cycle and a step is 5 cycles: the same 37 tiles
    // for `22 + 1 = 23` steps, 115 cycles, failing with
    // `37·115·0.5e-4 = 0.21275`. Under a target of 0.25 that is the machine,
    // at `37·13 = 481` qubits; a search from 3 would return `37·28 = 1036`.
    let loose = noiseless(0.25, 1, 6);
    let Estimate::Estimated {
        resources: floor, ..
    } = factory::estimate_parallel(&ctx, BRICK, HUNDREDTH, 10, 1, loose, 2).unwrap()
    else {
        panic!("two factories at d = 2 meet 0.25")
    };
    assert_eq!((floor.distance, floor.total_qubits), (2, 481));
    for bound in [
        floor.expected_code_cycles.lower,
        floor.expected_code_cycles.upper,
    ] {
        assert_eq!(bound.to_bits(), 115_f64.to_bits());
    }
    close(floor.total_failure_upper_estimate, 0.212_75);
    // One factory is slower, `44 + 1 = 45` steps on 26 tiles, and misses at
    // the floor with `26·225·0.5e-4 = 0.2925`, so it is not the floor
    // whatever is asked: `d = 3`, `26·28 = 728` qubits, `45·7 = 315` cycles.
    let Estimate::Estimated {
        resources: next, ..
    } = factory::estimate_parallel(&ctx, BRICK, HUNDREDTH, 10, 1, loose, 1).unwrap()
    else {
        panic!("one factory at d = 3 meets 0.25")
    };
    assert_eq!((next.distance, next.total_qubits), (3, 728));
    assert_eq!(next.expected_code_cycles.upper.to_bits(), 315_f64.to_bits());
    close(next.total_failure_upper_estimate, 26. * 315. * 0.5e-6);
    // No Toffolis: ten data tiles and nothing else, at the floor. 10·13.
    let Estimate::Estimated {
        resources: idle, ..
    } = factory::estimate_parallel(&ctx, BRICK, TENTH, 10, 0, settings, 2).unwrap()
    else {
        panic!("zero work is always feasible")
    };
    assert_eq!(
        (idle.distance, idle.factories, idle.total_qubits),
        (2, 0, 130)
    );

    let above = Device {
        error_rate: 0.25,
        ..TENTH
    };
    let Estimate::Unavailable { reason, .. } =
        factory::estimate_parallel(&ctx, BRICK, above, 10, 5, settings, 2).unwrap()
    else {
        panic!("at threshold, distance does not help")
    };
    assert_eq!(
        reason,
        "physical error is at or above the brick-code threshold"
    );
}

fn brick_search(objective: Objective, max_qubits: Option<u64>) -> opt::Request<Brick> {
    opt::Request {
        code: BRICK,
        device: TENTH,
        logical_qubits: 10,
        toffolis: 5,
        model: noiseless(0.05, 1, 8),
        search: opt::Search {
            factories: [1, 2],
            levels: [1, 1],
            // Even at one end, odd at the other: every integer between.
            distances: [4, 7],
            objective,
            max_qubits,
            max_expected_seconds: None,
        },
    }
}

fn admitted(request: opt::Request<Brick>) -> opt::Selection<Brick> {
    let bytes = opt::workspace_bytes(request).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let selection = opt::select(&ctx, request).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    selection
}

/// The exhaustive family of the two machines above, at distances 4 to 7.
///
/// Eight rows, where the surface code's stepping would enumerate four (4 and
/// 6) and its window rule would refuse the even endpoint outright. From the
/// two failure formulas above, `d = 4` and `d = 5` miss 0.05 for either count
/// and `d = 6`, `d = 7` meet it:
///
/// | row | factories | d | qubits        | cycles         |
/// |-----|-----------|---|---------------|----------------|
/// | 2   | 1         | 6 | 26·109 = 2834 | 225·13 = 2925  |
/// | 3   | 1         | 7 | 26·148 = 3848 | 225·15 = 3375  |
/// | 6   | 2         | 6 | 37·109 = 4033 | 115·13 = 1495  |
/// | 7   | 2         | 7 | 37·148 = 5476 | 115·15 = 1725  |
///
/// Fewest qubits is row 2, least time is row 6, and each of rows 3 and 7 is
/// beaten on both counts by the row above it, so the frontier is {2, 6}.
#[test]
fn a_second_scheme_is_enumerated_by_its_own_distance_rule_in_the_optimizer() {
    let expected: [(u32, u32, Option<(u64, f64)>); 8] = [
        (1, 4, None),
        (1, 5, None),
        (1, 6, Some((2834, 2925.))),
        (1, 7, Some((3848, 3375.))),
        (2, 4, None),
        (2, 5, None),
        (2, 6, Some((4033, 1495.))),
        (2, 7, Some((5476, 1725.))),
    ];
    for (objective, winner) in [(Objective::Qubits, 2), (Objective::ExpectedSeconds, 6)] {
        let selection = admitted(brick_search(objective, None));
        assert_eq!(selection.candidates().len(), 8);
        for (row, (factories, distance, cost)) in selection.candidates().iter().zip(expected) {
            assert_eq!(
                (row.factories, row.level, row.distance),
                (factories, 1, distance)
            );
            match (&row.outcome, cost) {
                (opt::Outcome::FailureTarget, None) => {}
                (opt::Outcome::Feasible(r), Some((qubits, cycles))) => {
                    assert_eq!(r.total_qubits, qubits);
                    assert_eq!(r.expected_code_cycles.upper.to_bits(), cycles.to_bits());
                    close(r.expected_seconds.upper, cycles * 1e-6);
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(selection.frontier(), [2, 6]);
        assert_eq!(selection.selected_index(), Some(winner));
    }

    // The admitted history is sized by the same rule that enumerates it: each
    // distance added to the window, odd or even, adds one row per factory
    // count and so the same number of bytes.
    let bytes = |last| {
        let mut request = brick_search(Objective::Qubits, None);
        request.search.distances = [4, last];
        opt::workspace_bytes(request).unwrap()
    };
    let row = bytes(5) - bytes(4);
    assert!(row > 0);
    assert_eq!([bytes(6) - bytes(5), bytes(7) - bytes(6)], [row, row]);

    // An inclusive cap at the cheapest machine's size leaves it alone feasible
    // and keeps the costs of the three it excludes.
    let capped = admitted(brick_search(Objective::ExpectedSeconds, Some(2834)));
    assert_eq!(capped.selected_index(), Some(2));
    assert_eq!(capped.frontier(), [2]);
    for index in [3, 6, 7] {
        assert!(matches!(
            capped.candidates()[index].outcome,
            opt::Outcome::Limited {
                qubits: true,
                expected_time: false,
                ..
            }
        ));
    }

    // Above the scheme's threshold every row says so and nothing is selected.
    let mut hopeless = brick_search(Objective::Qubits, None);
    hopeless.device.error_rate = 0.3;
    let none = admitted(hopeless);
    assert!(
        none.candidates()
            .iter()
            .all(|c| c.outcome == opt::Outcome::AboveThreshold)
    );
    assert_eq!((none.selected_index(), none.frontier()), (None, &[][..]));

    // A window endpoint the scheme does not admit is refused, as is a ceiling.
    let mut below_floor = brick_search(Objective::Qubits, None);
    below_floor.search.distances = [1, 7];
    assert!(matches!(
        opt::select(&Ctx::new(), below_floor),
        Err(QError::InvalidInput { field, .. }) if field == "factory.optimization"
    ));

    // The same history at one, two and eight concurrent searches.
    let reference = admitted(brick_search(Objective::Qubits, None));
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs = (0..workers)
                .map(|_| scope.spawn(|| admitted(brick_search(Objective::Qubits, None))))
                .collect::<Vec<_>>();
            for job in jobs {
                let selection = job.join().unwrap();
                assert_eq!(selection.candidates(), reference.candidates());
                assert_eq!(selection.frontier(), reference.frontier());
                assert_eq!(selection.selected_index(), reference.selected_index());
            }
        });
    }
}

/// The scheme's floor is a window endpoint like any other, and a machine at
/// it can be the answer.
///
/// One Toffoli on the quieter device against a target of 0.25: the two
/// machines of the barrier test at distances 2 and 3 (5 and 7 cycles per step,
/// 13 and 28 qubits per tile, 0.5e-4 and 0.5e-6 per cycle).
///
/// | row | factories | d | tiles·cycles    | failure   |
/// |-----|-----------|---|-----------------|-----------|
/// | 0   | 1         | 2 | 26·(45·5 = 225) | 0.2925    |
/// | 1   | 1         | 3 | 26·(45·7 = 315) | 0.004095  |
/// | 2   | 2         | 2 | 37·(23·5 = 115) | 0.21275   |
/// | 3   | 2         | 3 | 37·(23·7 = 161) | 0.0029785 |
///
/// Row 0 misses. Row 2, at the floor, has the fewest qubits (481 against 728
/// and 1036) and the least time, so it is alone on the frontier and is the
/// optimum for either objective. The surface code's window rule would refuse
/// the endpoint 2 outright.
#[test]
fn the_optimizer_window_may_start_at_the_second_schemes_smallest_distance() {
    for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
        let mut floor = brick_search(objective, None);
        floor.device = HUNDREDTH;
        floor.toffolis = 1;
        floor.model = noiseless(0.25, 1, 8);
        floor.search.distances = [2, 3];
        let selection = admitted(floor);
        let rows: Vec<_> = selection
            .candidates()
            .iter()
            .map(|c| {
                (
                    c.factories,
                    c.distance,
                    c.outcome
                        .resources()
                        .map(|r| (r.total_qubits, r.expected_code_cycles.upper.to_bits())),
                )
            })
            .collect();
        assert_eq!(
            rows,
            [
                (1, 2, None),
                (1, 3, Some((728, 315_f64.to_bits()))),
                (2, 2, Some((481, 115_f64.to_bits()))),
                (2, 3, Some((1036, 161_f64.to_bits()))),
            ]
        );
        assert_eq!(
            selection.candidates()[0].outcome,
            opt::Outcome::FailureTarget
        );
        for (index, failure) in [(1, 0.004_095), (2, 0.212_75), (3, 0.002_978_5)] {
            let opt::Outcome::Feasible(r) = &selection.candidates()[index].outcome else {
                panic!("row {index} meets 0.25")
            };
            close(r.total_failure_upper_estimate, failure);
        }
        assert_eq!(selection.frontier(), [2]);
        assert_eq!(selection.selected_index(), Some(2));

        // The history is admitted by the rule that enumerates it: two
        // distances from the floor are as many rows, and so as many bytes, as
        // two distances anywhere else in the scheme's range.
        let mut elsewhere = floor;
        elsewhere.search.distances = [4, 5];
        assert_eq!(
            opt::workspace_bytes(floor).unwrap(),
            opt::workspace_bytes(elsewhere).unwrap()
        );
    }
}

fn unsupported<T: std::fmt::Debug>(result: qemicore_common::Result<T>) {
    match result {
        Err(QError::Unsupported { what, hint }) => {
            assert!(what.contains("brick-code"), "{what}");
            assert!(hint.is_some_and(|h| h.contains("surface-code threshold and prefactor")));
        }
        other => panic!("a record of another scheme must be refused: {other:?}"),
    }
}

/// The typed records store a surface-code threshold and prefactor. A selection
/// made under another law is a valid selection and an unwritable record.
#[test]
fn a_record_of_a_second_scheme_is_refused_not_written() {
    let ctx = Ctx::new();
    let request = brick_search(Objective::Qubits, None);
    let selection = opt::select(&ctx, request).unwrap();
    assert_eq!(selection.selected_index(), Some(2));
    unsupported(opt::record::workspace_bytes(request));
    unsupported(opt::record::copy(&ctx, &selection));

    // A genuine surface-code record does not vouch for the other scheme either.
    let surface = opt::Request {
        code: SurfaceCode::default(),
        device: Device::default(),
        logical_qubits: 10,
        toffolis: 5,
        model: Settings::default(),
        search: opt::Search {
            distances: [3, 7],
            ..opt::Search::default()
        },
    };
    let record = opt::record::copy(&ctx, &opt::select(&ctx, surface).unwrap()).unwrap();
    unsupported(opt::record::matches(&ctx, &selection, record.get()));
    unsupported(opt::record::replay(&ctx, request, record.get()));
    assert!(opt::record::replay(&ctx, surface, record.get()).unwrap());
    // Refused whatever the record says. A header that already differs in its
    // method or convention text is a plain mismatch for the surface code, and
    // must not turn the other scheme's refusal into that same `false`.
    let mut renamed = record.get().clone();
    renamed.method.push('x');
    let mut reworded = record.get().clone();
    reworded.convention.push('x');
    for altered in [&renamed, &reworded] {
        unsupported(opt::record::matches(&ctx, &selection, altered));
        unsupported(opt::record::replay(&ctx, request, altered));
        assert!(!opt::record::replay(&ctx, surface, altered).unwrap());
    }

    let request = brick_family(Objective::Qubits);
    let selection = hopt::select(&ctx, request).unwrap();
    unsupported(hopt::record::workspace_bytes(request));
    unsupported(hopt::record::copy(&ctx, &selection));
    let surface = hopt::Request {
        code: SurfaceCode::default(),
        device: Device::default(),
        logical_qubits: 10,
        toffolis: 2,
        model: Settings::default(),
        search: hopt::Search {
            distances: [3, 5],
            data_distances: [3, 5],
            ..hopt::Search::default()
        },
    };
    let record = hopt::record::copy(&ctx, &hopt::select(&ctx, surface).unwrap()).unwrap();
    unsupported(hopt::record::matches(&ctx, &selection, record.get()));
    unsupported(hopt::record::replay(&ctx, request, record.get()));
    assert!(hopt::record::replay(&ctx, surface, record.get()).unwrap());
    let mut renamed = record.get().clone();
    renamed.method.push('x');
    let mut reworded = record.get().clone();
    reworded.convention.push('x');
    for altered in [&renamed, &reworded] {
        unsupported(hopt::record::matches(&ctx, &selection, altered));
        unsupported(hopt::record::replay(&ctx, request, altered));
        assert!(!hopt::record::replay(&ctx, surface, altered).unwrap());
    }
}

const BRICK_LANES: [Lane; 3] = [
    Lane {
        distance: 4,
        levels: 1,
        states: 2,
    },
    Lane {
        distance: 5,
        levels: 2,
        states: 1,
    },
    Lane {
        distance: 6,
        levels: 1,
        states: 1,
    },
];

fn brick_lanes() -> het::Request<'static, Brick> {
    het::Request {
        code: BRICK,
        device: HUNDREDTH,
        logical_qubits: 10,
        toffolis: 2,
        model: noiseless(0.01, 2, 8),
        data_distance: 7,
        lanes: &BRICK_LANES,
    }
}

/// Three lanes at three distances, two of them even, costed on paper.
///
/// Ten logical qubits, two Toffolis, data at `d = 7`. Per distance:
///
/// | d | qubits per tile | cycles per step | tile error per cycle |
/// |---|-----------------|-----------------|----------------------|
/// | 4 | 49              | 9               | 0.5e-8               |
/// | 5 | 76              | 11              | 0.5e-10              |
/// | 6 | 109             | 13              | 0.5e-12              |
/// | 7 | 148             | 15              | 0.5e-14              |
///
/// | lane            | tiles       | qubits | cycles per barrier |
/// |-----------------|-------------|--------|--------------------|
/// | d=4, 1 level, 2 | 11          | 539    | 2·9·11 = 198       |
/// | d=5, 2 levels, 1| 11 + 15 = 26| 1976   | 1·11·176 = 1936    |
/// | d=6, 1 level, 1 | 11          | 1199   | 1·13·11 = 143      |
///
/// Data, ancilla and ready states: 15 tiles, 2220 qubits; 5934 in all. With no
/// variance the barrier is its slowest lane, 1936 cycles, so two Toffolis take
/// `2·1936 + 2·15 = 3902` cycles, and every tile is exposed for all of them.
#[test]
fn a_second_scheme_is_costed_lane_by_lane_in_the_heterogeneous_machine() {
    let request = brick_lanes();
    let bytes = het::workspace_bytes(request).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let evaluation = het::estimate(&ctx, request).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        evaluation.controls(),
        &het::Controls {
            code: BRICK,
            device: HUNDREDTH,
            logical_qubits: 10,
            toffolis: 2,
            model: noiseless(0.01, 2, 8),
            data_distance: 7,
            lanes: BRICK_LANES.to_vec(),
        }
    );
    let het::Outcome::Evaluated(r) = evaluation.outcome() else {
        panic!("{evaluation:?}")
    };
    assert_eq!((r.data_tiles, r.ready_tiles, r.t_states), (11, 4, 8));
    assert_eq!(r.data_and_ready_qubits, 2220);
    assert_eq!(r.total_qubits, 5934);
    assert_eq!(r.expected_raw_states.to_bits(), 540_f64.to_bits());
    for bound in [
        r.expected_factory_cycles.lower,
        r.expected_factory_cycles.upper,
    ] {
        assert_eq!(bound.to_bits(), 3872_f64.to_bits());
    }
    for bound in [r.expected_code_cycles.lower, r.expected_code_cycles.upper] {
        assert_eq!(bound.to_bits(), 3902_f64.to_bits());
    }
    close(r.expected_seconds.upper, 3902e-6);
    close(r.data_logical_failure_upper_estimate, 15. * 3902. * 0.5e-14);
    let lanes = [
        (11, 539, 198_f64, 11. * 3902. * 0.5e-8),
        (26, 1976, 1936., 26. * 3902. * 0.5e-10),
        (11, 1199, 143., 11. * 3902. * 0.5e-12),
    ];
    let mut total = 15. * 3902. * 0.5e-14;
    for (lane, (tiles, qubits, mean, failure)) in r.lanes.iter().zip(lanes) {
        assert_eq!((lane.tiles, lane.qubits), (tiles, qubits));
        assert_eq!(lane.mean_cycles_per_barrier.to_bits(), mean.to_bits());
        assert_eq!(lane.variance_cycles_per_barrier.to_bits(), 0_f64.to_bits());
        close(lane.logical_failure_upper_estimate, failure);
        total += failure;
    }
    close(r.logical_failure_upper_estimate, total);
    close(r.total_failure_upper_estimate, total);
    assert!(r.meets_target);
}

/// Which machines are evaluated at all is the scheme's to say: its threshold
/// decides whether there are counts, and its distance rule which lanes exist.
#[test]
fn a_heterogeneous_machine_is_admitted_by_the_scheme_that_was_passed() {
    let request = brick_lanes();
    // Ten times the noise is still under this scheme's threshold, though over
    // the surface code's, so the same machine is still evaluated: same tiles,
    // same cycles, every rate 10^d times larger, and the target missed by a
    // wide margin with the whole costed scenario retained.
    let noisier = het::estimate(
        &Ctx::new(),
        het::Request {
            device: TENTH,
            ..request
        },
    )
    .unwrap();
    let het::Outcome::Evaluated(r) = noisier.outcome() else {
        panic!("0.025 is below the brick threshold: {noisier:?}")
    };
    assert_eq!(r.total_qubits, 5934);
    assert_eq!(r.expected_code_cycles.upper.to_bits(), 3902_f64.to_bits());
    close(
        r.total_failure_upper_estimate,
        3902. * (15. * 0.5e-7 + 11. * 0.5e-4 + 26. * 0.5e-5 + 11. * 0.5e-6),
    );
    assert!(!r.meets_target);

    // The scheme's threshold and the scheme's distances, not the surface code's.
    let mut above = request;
    above.device.error_rate = 0.25;
    assert_eq!(
        het::estimate(&Ctx::new(), above).unwrap().outcome(),
        &het::Outcome::AboveThreshold
    );
    for (data_distance, lanes) in [(9, BRICK_LANES), (1, BRICK_LANES), {
        let mut lanes = BRICK_LANES;
        lanes[0].distance = 1;
        (7, lanes)
    }] {
        match het::estimate(
            &Ctx::new(),
            het::Request {
                data_distance,
                lanes: &lanes,
                ..request
            },
        ) {
            Err(QError::InvalidInput { field, message }) => {
                assert_eq!(field, "factory.heterogeneous");
                assert_eq!(
                    message,
                    "requires integer distances within ceilings and 1–4 valid lanes"
                );
            }
            other => panic!("{other:?}"),
        }
    }
    // The scheme's floor is a distance like any other, for the data and for a
    // lane. Data and the two-state lane at `d = 2` (13 qubits per tile, 5
    // cycles per step, 0.5e-4 per cycle): `15·13 = 195` and `11·13 = 143`
    // qubits beside the other two lanes' 1976 and 1199; that lane takes
    // `2·5·11 = 110` cycles per barrier, the slowest is still 1936, and
    // consumption is 5 cycles per Toffoli, `2·1936 + 2·5 = 3882` in all.
    // Tiles at the floor fail at the floor's rate, far over the target, and
    // the machine is reported as costed and as missing it.
    let mut lanes = BRICK_LANES;
    lanes[0].distance = 2;
    let floor = het::estimate(
        &Ctx::new(),
        het::Request {
            data_distance: 2,
            lanes: &lanes,
            ..request
        },
    )
    .unwrap();
    let het::Outcome::Evaluated(r) = floor.outcome() else {
        panic!("2 is a distance of this scheme: {floor:?}")
    };
    assert_eq!(r.data_and_ready_qubits, 195);
    assert_eq!((r.lanes[0].lane.distance, r.lanes[0].qubits), (2, 143));
    assert_eq!(
        r.lanes[0].mean_cycles_per_barrier.to_bits(),
        110_f64.to_bits()
    );
    assert_eq!(r.total_qubits, 195 + 143 + 1976 + 1199);
    assert_eq!(r.expected_code_cycles.upper.to_bits(), 3882_f64.to_bits());
    close(r.data_logical_failure_upper_estimate, 15. * 3882. * 0.5e-4);
    close(
        r.lanes[0].logical_failure_upper_estimate,
        11. * 3882. * 0.5e-4,
    );
    assert!(!r.meets_target);

    // The surface code is asked the same machine and refuses its even lanes.
    assert!(
        het::estimate(
            &Ctx::new(),
            het::Request {
                code: SurfaceCode::default(),
                device: HUNDREDTH,
                logical_qubits: 10,
                toffolis: 2,
                model: noiseless(0.01, 2, 9),
                data_distance: 7,
                lanes: &BRICK_LANES,
            }
        )
        .is_err()
    );
}

fn brick_family(objective: Objective) -> hopt::Request<Brick> {
    hopt::Request {
        code: BRICK,
        device: HUNDREDTH,
        logical_qubits: 10,
        toffolis: 2,
        // 6e-5 sits between the layouts' failures, well clear of each: see below.
        model: noiseless(6e-5, 1, 8),
        search: hopt::Search {
            factories: [1, 2],
            levels: [1, 1],
            distances: [4, 5],
            data_distances: [6, 7],
            objective,
            ..hopt::Search::default()
        },
    }
}

type Layout = Vec<(u32, u32, u32)>;

/// Every labelled lane tuple, sorted and deduplicated: no canonical recursion,
/// no pruning, and the second scheme's distance rule, which is every integer.
fn labelled(search: hopt::Search) -> BTreeSet<Layout> {
    let mut options = Vec::new();
    for distance in search.distances[0]..=search.distances[1] {
        for levels in search.levels[0]..=search.levels[1] {
            for states in 1..=4 {
                options.push((distance, levels, states));
            }
        }
    }
    let mut all = BTreeSet::new();
    for count in search.factories[0]..=search.factories[1] {
        for mut code in 0..options.len().pow(count) {
            let mut tuple = Vec::new();
            for _ in 0..count {
                tuple.push(options[code % options.len()]);
                code /= options.len();
            }
            if tuple.iter().map(|lane| lane.2).sum::<u32>() == 4 {
                tuple.sort_unstable();
                all.insert(tuple);
            }
        }
    }
    all
}

/// One one-level noiseless machine under the second scheme, from its table:
/// exact qubits, exact cycles and the modeled failure.
fn brick_machine(data_distance: u32, layout: &Layout) -> (u64, f64, f64) {
    let tile = |d: u32| u64::from(3 * d * d + 1);
    let step = |d: u32| f64::from(2 * d + 1);
    let rate = |d: u32| 0.5 * 0.01_f64.powi(i32::try_from(d).unwrap());
    let mut qubits = 15 * tile(data_distance);
    let mut exposure = 15. * rate(data_distance);
    let mut slowest = 0_f64;
    for &(distance, levels, states) in layout {
        assert_eq!(levels, 1);
        qubits += 11 * tile(distance);
        exposure += 11. * rate(distance);
        slowest = slowest.max(f64::from(states) * step(distance) * 11.);
    }
    let cycles = 2. * slowest + 2. * step(data_distance);
    (qubits, cycles, cycles * exposure)
}

/// The exhaustive heterogeneous family, against a brute-force enumeration.
///
/// Lane distances 4 and 5, data distances 6 and 7. One lane must carry all
/// four states: 2 layouts. Two lanes split them 1+3, 2+2 or 3+1 over two
/// distances each: 12 ordered pairs, of which the two `2+2` pairs at equal
/// distance are their own mirror image, so `(12 − 2)/2 + 2 = 7` unordered. Nine
/// layouts, eighteen machines. Stepping the windows by two would find one lane
/// distance and one data distance, and three machines.
///
/// Two of them by hand, at data distance 6 (13 cycles per step, 1635 qubits):
/// * one lane of four states at `d = 4`: `2·(4·9·11) + 2·13 = 818` cycles and
///   `1635 + 539 = 2174` qubits, failing with `818·5.5e-8 ≈ 4.5e-5`;
/// * two lanes of two states at `d = 4`: `2·(2·9·11) + 26 = 422` cycles and
///   `1635 + 2·539 = 2713` qubits, failing with `422·1.1e-7 ≈ 4.6e-5`.
///
/// The first is the fewest qubits of any layout and the second the least time.
/// Splitting 1+3 at `d = 4` takes 620 cycles and fails with `6.8e-5`, over the
/// target, so the family holds feasible and infeasible machines both.
#[test]
fn a_second_scheme_family_matches_brute_force_in_the_heterogeneous_optimizer() {
    for (objective, lanes, qubits, cycles) in [
        (Objective::Qubits, vec![(4, 1, 4)], 2174, 818_f64),
        (
            Objective::ExpectedSeconds,
            vec![(4, 1, 2), (4, 1, 2)],
            2713,
            422.,
        ),
    ] {
        let request = brick_family(objective);
        assert_eq!(hopt::candidate_count(request).unwrap(), 18);
        let bytes = hopt::workspace_bytes(request).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let selection = hopt::select(&ctx, request).unwrap();

        // Data distance, then lane count, then lexicographic lanes.
        let layouts = labelled(request.search);
        assert_eq!(layouts.len(), 9);
        let expected: BTreeSet<(u32, usize, Layout)> = (6..=7)
            .flat_map(|d| layouts.iter().map(move |l| (d, l.len(), l.clone())))
            .collect();
        let visited: Vec<(u32, usize, Layout)> = selection
            .candidates()
            .iter()
            .map(|c| {
                let controls = c.controls();
                (
                    controls.data_distance,
                    controls.lanes.len(),
                    controls
                        .lanes
                        .iter()
                        .map(|l| (l.distance, l.levels, l.states))
                        .collect(),
                )
            })
            .collect();
        assert_eq!(visited, expected.iter().cloned().collect::<Vec<_>>());

        let mut feasible = Vec::new();
        let mut missed = 0;
        for (index, (candidate, (data_distance, _, layout))) in
            selection.candidates().iter().zip(&visited).enumerate()
        {
            let (qubits, cycles, failure) = brick_machine(*data_distance, layout);
            let r = candidate.resources().unwrap();
            assert_eq!(r.total_qubits, qubits);
            assert_eq!(r.expected_code_cycles.upper.to_bits(), cycles.to_bits());
            close(r.total_failure_upper_estimate, failure);
            if failure <= 6e-5 {
                assert_eq!(candidate.status(), hopt::Status::Feasible);
                feasible.push((index, qubits, cycles));
            } else {
                assert_eq!(candidate.status(), hopt::Status::FailureTarget);
                missed += 1;
            }
        }
        assert!(missed > 0 && !feasible.is_empty());

        feasible.sort_by(|a, b| {
            let (q, t) = (a.1.cmp(&b.1), a.2.total_cmp(&b.2));
            match objective {
                Objective::Qubits => q.then(t),
                Objective::ExpectedSeconds => t.then(q),
            }
            .then(a.0.cmp(&b.0))
        });
        assert_eq!(selection.selected_index(), Some(feasible[0].0));
        let chosen = selection.selected().unwrap();
        assert_eq!(chosen.controls().data_distance, 6);
        assert_eq!(visited[feasible[0].0].2, lanes);
        let r = chosen.resources().unwrap();
        assert_eq!(r.total_qubits, qubits);
        assert_eq!(r.expected_code_cycles.upper.to_bits(), cycles.to_bits());
        close(r.expected_seconds.upper, cycles * 1e-6);
    }

    // The same family at one, two and eight concurrent searches.
    let reference = hopt::select(&Ctx::new(), brick_family(Objective::Qubits)).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        hopt::select(&Ctx::new(), brick_family(Objective::Qubits)).unwrap()
                    })
                })
                .collect::<Vec<_>>();
            for job in jobs {
                let selection = job.join().unwrap();
                assert_eq!(selection.selected_index(), reference.selected_index());
                assert_eq!(selection.frontier(), reference.frontier());
                for (a, b) in selection.candidates().iter().zip(reference.candidates()) {
                    assert_eq!(a.controls(), b.controls());
                    assert_eq!(a.outcome(), b.outcome());
                    assert_eq!(a.status(), b.status());
                }
            }
        });
    }
}

/// The exhaustive family two distances lower, both windows starting at the
/// scheme's floor, against the same brute-force enumeration.
///
/// Lane distances 2 and 3, data distances 2 and 3: again nine layouts and
/// eighteen machines, each costed from the scheme's relations. The first is
/// data at `d = 2` beside one lane of four states at `d = 2`:
/// `(15 + 11)·13 = 338` qubits and `2·(4·5·11) + 2·5 = 450` cycles. Every tile
/// here fails at 0.5e-4 or 0.5e-6 per cycle, so every machine misses 6e-5 by
/// orders of magnitude and none is selected. Under the surface code's floor
/// of 3 either window would be refused.
#[test]
fn a_family_at_the_second_schemes_smallest_distances_matches_brute_force() {
    let mut floor = brick_family(Objective::Qubits);
    floor.search.distances = [2, 3];
    floor.search.data_distances = [2, 3];
    assert_eq!(hopt::candidate_count(floor).unwrap(), 18);
    let selection = hopt::select(&Ctx::new(), floor).unwrap();
    let layouts = labelled(floor.search);
    let expected: Vec<(u32, usize, Layout)> = (2..=3)
        .flat_map(|d| layouts.iter().map(move |l| (d, l.len(), l.clone())))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(expected.len(), 18);
    assert_eq!(selection.candidates().len(), 18);
    for (candidate, (data_distance, _, layout)) in selection.candidates().iter().zip(&expected) {
        let controls = candidate.controls();
        assert_eq!(controls.data_distance, *data_distance);
        assert_eq!(
            &controls
                .lanes
                .iter()
                .map(|l| (l.distance, l.levels, l.states))
                .collect::<Layout>(),
            layout
        );
        let (qubits, cycles, failure) = brick_machine(*data_distance, layout);
        let r = candidate.resources().unwrap();
        assert_eq!(r.total_qubits, qubits);
        assert_eq!(r.expected_code_cycles.upper.to_bits(), cycles.to_bits());
        close(r.total_failure_upper_estimate, failure);
        assert_eq!(candidate.status(), hopt::Status::FailureTarget);
    }
    assert_eq!(expected[0], (2, 1, vec![(2, 1, 4)]));
    let first = selection.candidates()[0].resources().unwrap();
    assert_eq!(first.total_qubits, 338);
    assert_eq!(
        first.expected_code_cycles.upper.to_bits(),
        450_f64.to_bits()
    );
    assert_eq!(selection.selected_index(), None);
}

/// A scheme that states no rate, or states nonsense, never yields counts.
#[test]
fn a_scheme_with_no_usable_law_yields_no_counts_in_any_scenario() {
    let ctx = Ctx::new();
    let settings = noiseless(0.05, 2, 8);
    let with = |fault| Brick { fault, ..BRICK };

    // Below threshold, but silent at every distance: no distance can be shown
    // to meet the target, so there is no machine. Not zero error, and not d = 2.
    let silent = with(Fault::Silent);
    assert!(matches!(
        factory::estimate(&ctx, silent, TENTH, 10, 5, settings).unwrap(),
        FactoryInfo::Unavailable { reason, .. }
            if reason.starts_with("no level/distance within the stated search limits")
    ));
    assert!(matches!(
        factory::estimate_parallel(&ctx, silent, TENTH, 10, 5, settings, 2).unwrap(),
        Estimate::Unavailable { reason, .. } if reason.starts_with("no level/distance meets")
    ));
    // Even with nothing to compute: zero work is not evidence of a law.
    assert!(matches!(
        factory::estimate(&ctx, silent, TENTH, 10, 0, settings).unwrap(),
        FactoryInfo::Unavailable { .. }
    ));
    let mut search = brick_search(Objective::Qubits, None);
    search.code = silent;
    let selection = opt::select(&ctx, search).unwrap();
    assert_eq!(selection.candidates().len(), 8);
    assert!(
        selection
            .candidates()
            .iter()
            .all(|c| c.outcome == opt::Outcome::FailureTarget)
    );
    assert_eq!(selection.selected_index(), None);
    assert!(selection.frontier().is_empty());
    // An explicit machine has no other distance to try, so it is refused.
    let explicit = |code| {
        het::estimate(
            &ctx,
            het::Request {
                code,
                device: HUNDREDTH,
                logical_qubits: 10,
                toffolis: 2,
                model: settings,
                data_distance: 7,
                lanes: &BRICK_LANES,
            },
        )
    };
    assert!(matches!(
        explicit(silent),
        Err(QError::InvalidInput { field, message })
            if field == "factory.heterogeneous" && message.contains("no per-cycle tile error")
    ));
    let mut family = brick_family(Objective::Qubits);
    family.code = silent;
    assert!(matches!(
        hopt::select(&ctx, family),
        Err(QError::InvalidInput { field, .. }) if field == "factory.heterogeneous"
    ));

    // A NaN rate would pass every `failure > target` test, a negative one or a
    // negative step would lower the modeled failure below any target, and a
    // step of no duration would make every machine free. An unbounded rate or
    // step is no better: over zero work it multiplies out to NaN. All six are
    // numeric refusals, in every scenario and before any count is returned.
    for fault in [
        Fault::NanRate,
        Fault::NegativeRate,
        Fault::InfiniteRate,
        Fault::ZeroStep,
        Fault::NegativeStep,
        Fault::InfiniteStep,
    ] {
        let broken = with(fault);
        let numeric = |e: &QError| matches!(e, QError::Numeric { message, .. } if message.contains("code scheme"));
        assert!(numeric(
            &factory::estimate(&ctx, broken, TENTH, 10, 5, settings).unwrap_err()
        ));
        assert!(numeric(
            &factory::estimate_parallel(&ctx, broken, TENTH, 10, 5, settings, 2).unwrap_err()
        ));
        // Zero work is where an unguarded 0·∞ would slip through as NaN.
        assert!(numeric(
            &factory::estimate(&ctx, broken, TENTH, 10, 0, settings).unwrap_err()
        ));
        let mut search = brick_search(Objective::Qubits, None);
        search.code = broken;
        assert!(numeric(&opt::select(&ctx, search).unwrap_err()));
        assert!(numeric(&explicit(broken).unwrap_err()));
        let mut family = brick_family(Objective::Qubits);
        family.code = broken;
        assert!(numeric(&hopt::select(&ctx, family).unwrap_err()));
    }
}

/// The distance ceiling and the scheme's parameters are validated by the
/// scheme's rule, and the refusal states that rule.
#[test]
fn limits_are_checked_against_the_scheme_that_was_passed() {
    let ctx = Ctx::new();
    // Even ceilings are distances this scheme has.
    for max_distance in [2, 6, 254, 255] {
        assert!(
            factory::estimate(&ctx, BRICK, TENTH, 10, 0, noiseless(0.05, 1, max_distance)).is_ok()
        );
    }
    // Below its floor, and above the search's own bound.
    for max_distance in [0, 1, 256] {
        for result in [
            factory::estimate(&ctx, BRICK, TENTH, 10, 5, noiseless(0.05, 1, max_distance))
                .map(|_| ()),
            factory::estimate_parallel(
                &ctx,
                BRICK,
                TENTH,
                10,
                5,
                noiseless(0.05, 1, max_distance),
                2,
            )
            .map(|_| ()),
        ] {
            match result {
                Err(QError::InvalidInput { field, message }) => {
                    assert_eq!(field, "factory.limits");
                    assert_eq!(
                        message,
                        "requires 1–8 levels, integer distance 2–255, and positive Toffoli steps"
                    );
                }
                other => panic!("{other:?}"),
            }
        }
    }
    // The same ceilings under the surface code's rule, in its words.
    for max_distance in [2, 6, 254] {
        match factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            5,
            noiseless(0.05, 1, max_distance),
        ) {
            Err(QError::InvalidInput { field, message }) => {
                assert_eq!(field, "factory.limits");
                assert_eq!(
                    message,
                    "requires 1–8 levels, odd distance 3–255, and positive Toffoli steps"
                );
            }
            other => panic!("{other:?}"),
        }
    }
    // A scheme with no distance under the search bound has no ceiling to
    // validate against and no machine to cost; every entry point says so.
    let empty = Brick {
        fault: Fault::NoDistance,
        ..BRICK
    };
    let no_distance = |result: qemicore_common::Result<()>| match result {
        Err(QError::InvalidInput { field, message }) => {
            assert_eq!(field, "factory.code");
            assert_eq!(message, "admits no distance within the search ceiling");
        }
        other => panic!("{other:?}"),
    };
    let settings = noiseless(0.05, 1, 6);
    no_distance(factory::estimate(&ctx, empty, TENTH, 10, 5, settings).map(|_| ()));
    no_distance(factory::estimate_parallel(&ctx, empty, TENTH, 10, 5, settings, 2).map(|_| ()));
    let mut search = brick_search(Objective::Qubits, None);
    search.code = empty;
    no_distance(opt::select(&ctx, search).map(|_| ()));
    let mut lanes = brick_lanes();
    lanes.code = empty;
    no_distance(het::estimate(&ctx, lanes).map(|_| ()));
    let mut family = brick_family(Objective::Qubits);
    family.code = empty;
    no_distance(hopt::select(&ctx, family).map(|_| ()));

    // The scheme's own parameter refusal, under the factory's field.
    let broken = Brick {
        threshold: 1.5,
        ..BRICK
    };
    match factory::estimate(&ctx, broken, TENTH, 10, 5, noiseless(0.05, 1, 6)) {
        Err(QError::InvalidInput { field, message }) => {
            assert_eq!(field, "factory.code");
            assert_eq!(
                message,
                "brick threshold must lie in (0, 1) and its prefactor be positive"
            );
        }
        other => panic!("{other:?}"),
    }
}
