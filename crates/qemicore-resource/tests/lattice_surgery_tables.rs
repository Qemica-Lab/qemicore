//! The lattice-surgery layout model (`qec::surgery`) against Litinski,
//! "A Game of Surface Codes", Quantum 3, 128 (2019), read as
//! arXiv:1808.02892v3: its 100-qubit, 10⁸-`T` example (§4, Table 2).
//!
//! Only numbers printed in the text or a table are compared. Every number is
//! derived from the layout — a data block, its distillation blocks and their
//! storage — through `Layout::estimate`, which charges every tile through the
//! surface code's own `physical` (the paper's Step 3, already held to the same
//! machines given their tile counts in `tests/published_tables.rs`). Rounding
//! as there: a value reproduces a printed one when it rounds to it at the
//! printed precision.
//!
//! Refused by name, because the paper gives them only as figures or does not
//! model them: the tile layouts of Figs. 12–14 beyond their printed totals
//! (in particular the 228 data tiles of the p = 10⁻³ intermediate setup,
//! below), the space-time plot of Fig. 21, and Table 2's schemes L–P, which
//! are the `T`-layer-parallel units of §5 that this model does not lay out.

use qemicore_common::ctx::Ctx;
use qemicore_resource::factory;
use qemicore_resource::qec::Scheme;
use qemicore_resource::qec::bivariate_bicycle::BivariateBicycle;
use qemicore_resource::qec::surgery::{DataBlock, DistillationBlock, Layout};
use qemicore_resource::{Device, QecScheme, SurfaceCode};

/// "With 1 µs per code cycle", §4.3.
const CYCLE_SECONDS: f64 = 1e-6;
/// "The probability of a single logical error ... needs to stay below 1%".
const TARGET: f64 = 0.01;
/// The example: 100 qubits, 10⁸ `T` gates.
const QUBITS: u64 = 100;
const T_COUNT: f64 = 1e8;

fn device(error_rate: f64) -> Device {
    Device {
        error_rate,
        cycle_seconds: CYCLE_SECONDS,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "positive values far below 2^53"
)]
fn nearest(x: f64, unit: f64) -> u64 {
    ((x / unit).round() * unit) as u64
}

/// The 116-to-12 block of §3.3 and §4.2 at `p = 10⁻³`: `n = 116`,
/// `m_x = 17`, `k = 12`, so 99 steps and acceptance `(1 − p)^116`; on the
/// printed 44 tiles (Fig. 15's compact block) or, in its faster form of
/// Fig. 18, 81 tiles and 50 steps.
fn one_sixteen_to_twelve(tiles: u64, steps: f64) -> DistillationBlock {
    DistillationBlock {
        tiles,
        steps,
        ..DistillationBlock::triorthogonal("116-to-12", 116, 17, 12, 1e-3).unwrap()
    }
}

/// §2: "The compact block stores 100 qubits in 153 tiles", the intermediate
/// block "occupies 204 tiles", "this fast block uses 231 tiles"; and the
/// formulas `1.5n + 3`, `2n + 4`, `2n + √(8n) + 1`, the last exact when `n/2`
/// is a perfect square (Fig. 12b's block stores 18 qubits: 49 tiles). The
/// fast block's 231 is the layout's integer count — 50 patches in 7 rows of
/// 8 columns, the last column holding one — where the formula gives 229.3.
#[test]
fn data_block_tiles_are_the_printed_ones() {
    assert_eq!(DataBlock::Compact.tiles(QUBITS), Some(153));
    assert_eq!(DataBlock::Intermediate.tiles(QUBITS), Some(204));
    assert_eq!(DataBlock::Fast.tiles(QUBITS), Some(231));
    for n in [2_u64, 8, 18, 32, 50, 200] {
        let root = (8.0 * f64::from(u32::try_from(n).unwrap())).sqrt();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "small"
        )]
        let formula = 2 * n + root as u64 + 1;
        assert_eq!(DataBlock::Fast.tiles(n), Some(formula), "n = {n}");
        assert_eq!(DataBlock::Compact.tiles(n), Some(3 * n / 2 + 3));
    }
    assert_eq!(DataBlock::Fast.tiles(18), Some(49));
    assert_eq!(DataBlock::Compact.tiles(0), None);
    // "up to 9", "up to 5", "1" time steps per magic state.
    assert_eq!(
        [
            DataBlock::Compact.steps_per_rotation(),
            DataBlock::Intermediate.steps_per_rotation(),
            DataBlock::Fast.steps_per_rotation()
        ],
        [9, 5, 1]
    );
}

/// §3.3: 15-to-1 in "11 tiles" for "11 steps", a space-time cost of
/// `121d³` (Table 1), and the general block of `1.5(m_x + k) + 4` tiles for
/// `n − m_x` steps with acceptance `(1 − p)^n`. For 116-to-12 at p = 10⁻³
/// the general block reproduces the printed 99 steps, "89% success" and "one
/// state every 9.27 steps"; its faster 50-step form "every 4.68 steps", and
/// five of those "0.936". The general tile formula does not give the printed
/// blocks: 11.5 for 15-to-1 (printed 11) and 47.5 for 116-to-12 (printed 44)
/// — the paper's concrete layouts are tighter than its formula, so the
/// printed tiles are passed explicitly wherever a setup uses them.
#[test]
fn distillation_blocks_reproduce_the_printed_rates() {
    let fifteen = DistillationBlock::fifteen_to_one(1.0);
    assert_eq!(fifteen.tiles * 11, 121);
    let general = DistillationBlock::triorthogonal("15-to-1", 15, 4, 1, 1e-4).unwrap();
    assert_eq!(
        (general.tiles, general.steps.to_bits()),
        (12, 11_f64.to_bits())
    );

    let block = DistillationBlock::triorthogonal("116-to-12", 116, 17, 12, 1e-3).unwrap();
    assert_eq!(
        block.tiles, 48,
        "the formula's 47.5, rounded up; printed 44"
    );
    assert_eq!(block.steps.to_bits(), 99_f64.to_bits());
    assert_eq!(format!("{:.0}", 100.0 * block.acceptance), "89");
    assert_eq!(format!("{:.2}", block.steps_per_state()), "9.27");
    let fast = one_sixteen_to_twelve(81, 50.0);
    assert_eq!(format!("{:.2}", fast.steps_per_state()), "4.68");
    assert_eq!(format!("{:.3}", fast.steps_per_state() / 5.0), "0.936");
    assert!(DistillationBlock::triorthogonal("bad", 4, 4, 1, 1e-3).is_err());
}

/// The machines of §4 at p = 10⁻⁴, each a data block beside 15-to-1 blocks.
/// "a magic state every 11 steps" is the ideal-acceptance reading (1.0); the
/// exact acceptance (`factory::fifteen_to_one`, 99.85%) is checked beside it.
///
/// - Minimal setup (§4.2): compact block + one block, "164 tiles", "11 · 10⁸
///   time steps", d = 13, "≈ 55,400 physical qubits", "roughly 4 hours".
/// - Intermediate setup (§4.4): intermediate block + two blocks, "22 tiles
///   for distillation", "226 tiles", "5.5 · 10⁸ time steps", "76,400", "2
///   hours".
/// - Fast setup (§4.4): fast block + 11 blocks with one storage tile each,
///   "11 * 12 = 132 tiles", "363 tiles", "123,000 qubits", "10⁸ steps, i.e.
///   in 21 minutes and 40 seconds"; Table 2 prints 22 min, which the exact
///   acceptance gives (21 min 42 s).
/// - Table 2, scheme C (the slow end of C–K): 90,200 qubits and 79 min. The
///   table does not print its block count; three 15-to-1 blocks on the fast
///   block reproduce both, and no other count from one to eleven does.
#[test]
fn litinskis_p_1e4_machines_are_reproduced_from_their_layouts() {
    let ctx = Ctx::new();
    let code = SurfaceCode::default();
    let exact = factory::fifteen_to_one(&ctx, 1e-4).unwrap().acceptance;
    let layout = |block, factories, storage, acceptance| Layout {
        block,
        qubits: QUBITS,
        distillation: DistillationBlock::fifteen_to_one(acceptance),
        factories,
        storage_per_factory: storage,
        extra_tiles: 0,
    };
    let run = |l: Layout| l.estimate(&code, device(1e-4), T_COUNT, TARGET).unwrap();

    for acceptance in [1.0, exact] {
        let minimal = run(layout(DataBlock::Compact, 1, 0, acceptance));
        assert_eq!(minimal.tiles, 164);
        assert_eq!(nearest(minimal.steps / 1e8, 1.0), 11);
        assert_eq!(minimal.physical.distance, 13);
        assert_eq!(nearest(minimal.physical.data_qubits as f64, 100.0), 55_400);
        assert_eq!(nearest(minimal.physical.seconds / 3600.0, 1.0), 4);
        assert_eq!(minimal.routing_tiles, 53);

        let intermediate = run(layout(DataBlock::Intermediate, 2, 0, acceptance));
        assert_eq!(
            (intermediate.distillation_tiles, intermediate.tiles),
            (22, 226)
        );
        assert_eq!(format!("{:.1}", intermediate.steps / 1e8), "5.5");
        assert_eq!(
            nearest(intermediate.physical.data_qubits as f64, 100.0),
            76_400
        );
        assert_eq!(nearest(intermediate.physical.seconds / 3600.0, 1.0), 2);
    }

    let fast = run(layout(DataBlock::Fast, 11, 1, 1.0));
    assert_eq!((fast.distillation_tiles, fast.tiles), (132, 363));
    assert_eq!(fast.steps.to_bits(), 1e8_f64.to_bits());
    assert_eq!(nearest(fast.physical.data_qubits as f64, 1000.0), 123_000);
    assert!((fast.physical.seconds - (21.0 * 60.0 + 40.0)).abs() < 1e-6);
    let fast_exact = run(layout(DataBlock::Fast, 11, 1, exact));
    assert_eq!(nearest(fast_exact.physical.seconds / 60.0, 1.0), 22);

    let scheme_c: Vec<u32> = (1..=11)
        .filter(|&factories| {
            let c = run(layout(DataBlock::Fast, factories, 1, 1.0));
            #[expect(clippy::cast_precision_loss, reason = "qubit counts")]
            let qubits = c.physical.data_qubits as f64;
            nearest(qubits, 100.0) == 90_200 && nearest(c.physical.seconds / 60.0, 1.0) == 79
        })
        .collect();
    assert_eq!(scheme_c, [3]);
    assert!(fast.model.contains("Litinski"), "{}", fast.model);
}

/// The machines of §4 at p = 10⁻³, with 116-to-12 distillation.
///
/// - Minimal setup (§4.2): compact block (153) + the 44-tile block + 13
///   storage tiles, "210 tiles", "9.27 · 10⁸ time steps", d = 27 with "0.5%"
///   (d = 25: "4.9%"), "≈ 306,000", "roughly 7 hours".
/// - Fast setup (§4.4): fast block + five 81-tile blocks with 12 storage
///   tiles each, "231 tiles for the fast block, 405 distillation tiles and 60
///   storage tiles", "696 tiles", plus "four unused tiles": "roughly
///   1,020,000 physical qubits", "45 minutes".
/// - Intermediate setup (§4.4): **not reproduced in qubits.** The paper
///   prints "228 data tiles, 81 distillation tiles and 13 storage tiles, i.e.
///   a total of 322 tiles", ≈ 469,000 qubits; the intermediate block's
///   `2n + 4` is 204 tiles, so the layout totals 298 and 434,484 qubits. The
///   extra 24 data tiles are Fig. 14b's drawing, which is not modelled. The
///   time, "5 · 10⁸ time steps, i.e. 3.75 hours", is reproduced: the data
///   block's 5 steps bind before the block's 4.68.
#[test]
fn litinskis_p_1e3_machines_are_reproduced_from_their_layouts() {
    let code = SurfaceCode::default();
    let run = |l: Layout| l.estimate(&code, device(1e-3), T_COUNT, TARGET).unwrap();

    let minimal = run(Layout {
        block: DataBlock::Compact,
        qubits: QUBITS,
        distillation: one_sixteen_to_twelve(44, 99.0),
        factories: 1,
        storage_per_factory: 13,
        extra_tiles: 0,
    });
    assert_eq!(minimal.tiles, 210);
    assert_eq!(format!("{:.2}", minimal.steps / 1e8), "9.27");
    assert_eq!(minimal.physical.distance, 27);
    let failure = |d: u32| {
        210.0
            * minimal.steps
            * code.cycles_per_step(d)
            * code.tile_cycle_error(device(1e-3), d).unwrap()
    };
    assert_eq!(format!("{:.1}", 100.0 * failure(27)), "0.5");
    assert_eq!(format!("{:.1}", 100.0 * failure(25)), "4.9");
    assert_eq!(
        nearest(minimal.physical.data_qubits as f64, 1000.0),
        306_000
    );
    assert_eq!(nearest(minimal.physical.seconds / 3600.0, 1.0), 7);

    let fast = Layout {
        block: DataBlock::Fast,
        qubits: QUBITS,
        distillation: one_sixteen_to_twelve(81, 50.0),
        factories: 5,
        storage_per_factory: 12,
        extra_tiles: 0,
    };
    let without_unused = run(fast);
    assert_eq!(without_unused.tiles, 696);
    assert_eq!(without_unused.distillation_tiles, 405 + 60);
    let fast = run(Layout {
        extra_tiles: 4,
        ..fast
    });
    assert_eq!(fast.tiles, 700);
    assert_eq!(fast.steps.to_bits(), 1e8_f64.to_bits());
    assert_eq!(fast.physical.distance, 27);
    assert_eq!(
        nearest(fast.physical.data_qubits as f64, 10_000.0),
        1_020_000
    );
    assert_eq!(nearest(fast.physical.seconds / 60.0, 1.0), 45);

    let intermediate = run(Layout {
        block: DataBlock::Intermediate,
        qubits: QUBITS,
        distillation: one_sixteen_to_twelve(81, 50.0),
        factories: 1,
        storage_per_factory: 13,
        extra_tiles: 0,
    });
    assert_eq!(intermediate.steps.to_bits(), 5e8_f64.to_bits());
    assert!((intermediate.physical.seconds / 3600.0 - 3.75).abs() < 1e-9);
    // The named gap: 298 tiles, not the printed 322.
    assert_eq!(intermediate.tiles, 298);
    assert_eq!(intermediate.physical.data_qubits, 434_484);
    assert_ne!(
        nearest(intermediate.physical.data_qubits as f64, 1000.0),
        469_000
    );
}

/// Routing against the data-only count. `physical` handed the 100 logical
/// qubits and the minimal setup's 11 · 10⁸ steps picks the same d = 13 but
/// counts 33,800 qubits; the layout's 164 tiles are 55,432 — 53 routing
/// tiles of the compact block's ancilla region and 11 distillation tiles,
/// a factor 1.64 the data-only count does not see. At the fast setup's 10⁸
/// steps the factor is 3.63 (363 tiles).
#[test]
fn the_layout_is_the_routing_the_data_only_count_omits() {
    let code = SurfaceCode::default();
    let minimal = Layout {
        block: DataBlock::Compact,
        qubits: QUBITS,
        distillation: DistillationBlock::fifteen_to_one(1.0),
        factories: 1,
        storage_per_factory: 0,
        extra_tiles: 0,
    }
    .estimate(&code, device(1e-4), T_COUNT, TARGET)
    .unwrap();
    let data_only = code.physical(device(1e-4), QUBITS, minimal.steps, TARGET);
    assert_eq!(data_only.distance, minimal.physical.distance);
    assert_eq!(data_only.data_qubits, 33_800);
    assert_eq!(minimal.physical.data_qubits, 55_432);
    assert_eq!(minimal.routing_tiles + minimal.distillation_tiles, 64);
    // The scheme's own text says routing and factories are not counted; the
    // layout's estimate counts both and has to say so beside it.
    assert!(code.model().contains("routing space is not"));
    assert!(minimal.model.contains(&format!(
        "applied per tile to all {} tiles of this layout, routing and distillation blocks included",
        minimal.tiles
    )));
    assert!(
        minimal
            .model
            .contains("not this estimate. Scheme: surface code:")
    );
}

/// Only the surface code is laid out: the trait's rules are Litinski's for
/// it (through a run-time `Scheme` and a reference too), and every bivariate
/// bicycle code is refused with its own reason.
#[test]
fn only_the_surface_code_has_lattice_surgery() {
    let rules = SurfaceCode::default().lattice_surgery().unwrap();
    assert_eq!(rules.pauli_product_measurement_steps, 1);
    assert_eq!(rules.patch_rotation_steps, 3);
    assert_eq!(Scheme::default().lattice_surgery(), Ok(rules));
    let code = SurfaceCode::default();
    let by_reference: &dyn QecScheme = &code;
    assert_eq!((&by_reference).lattice_surgery(), Ok(rules));
    let gross = BivariateBicycle::default();
    assert_eq!(
        gross.lattice_surgery().unwrap_err(),
        gross.logical_operations().unwrap_err()
    );
    let refused = Layout {
        block: DataBlock::Fast,
        qubits: 12,
        distillation: DistillationBlock::fifteen_to_one(1.0),
        factories: 1,
        storage_per_factory: 0,
        extra_tiles: 0,
    }
    .estimate(&gross, device(1e-3), 1e6, TARGET);
    assert!(refused.is_err());
}
