//! Every cost model in `qemicore-resource` against its sources' printed
//! numbers, and the code-and-factory layer's own table checks.
//!
//! # Survey: every cost model and the table it is held to
//!
//! "Reproduced" means the printed figures are recomputed to the precision
//! printed, from inputs the paper states. "Not reproduced" is followed by the
//! measured gap and its reason.
//!
//! | model | published table | status | where |
//! |---|---|---|---|
//! | `encoding::SingleFactorization`, `DoubleFactorization` | Lee *et al.* 2021, Table III (`FeMoCo`, Reiher and Li), to the Toffoli; 64 `OpenFermion` fixture cases | reproduced | `src/encoding.rs` unit tests |
//! | `encoding::TensorHypercontraction` | the two `FeMoCo` THC rows of Lee *et al.* 2021 as fixed by `OpenFermion`'s reference test, to the Toffoli | reproduced | `tests/thc_encoding.rs` |
//! | `counts` (T count, layout, time steps) | Beverland *et al.* 2022, Eq. (D1) worked examples; Lee *et al.* `FeMoCo` rows | reproduced | `tests/logical_counts.rs` |
//! | `hubbard::trotter`, plaquette | Campbell 2022, Table I (W, `N_T`, `N_R`; five sizes) and Table II (`N_Q`; 26 rows) exactly; Table II totals only within 8–18% (batch size not stated) | partly | `tests/hubbard_tables.rs` |
//! | `hubbard::trotter`, split-operator | Campbell 2022, Table I rows "SO-FFFT (from \[8\])" and "SO-FFFT+" (three sizes each); Kivlichan *et al.* Tables 1–2 refused | partly | `tests/hubbard_tables.rs` |
//! | `hubbard` free-fermion norms | Campbell 2022, Table III (fifteen sizes, two rows) | reproduced (29 of 30 entries; one printing slip) | `tests/hubbard_tables.rs` |
//! | `hubbard::qubitization` | Babbush *et al.* 2018, Table VI (walk queries, four rows) and Table IV (T count; two rows to two figures); ancillas not reproduced (Eqs. (62), (64) disagree) | partly | `tests/hubbard_tables.rs` |
//! | `first_quantized` | Su *et al.* 2021, Table VII — **not reproduced**; on four of eight rows the printed Toffoli total is below this model's minimum over every register width, so the gap is not an unprinted width | not reproduced | `tests/first_quantized_tables.rs` |
//! | `bloch::single_factorization` | Rubin *et al.* 2023, Table VI, SF rows: four cubic-mesh rows to three figures (Toffolis) and within 7 qubits; four unequal-mesh rows **not reproduced** under Eq. (A12), reproduced with a declared momentum register | partly | `tests/bloch_tables.rs` |
//! | `bloch::sparse` | Rubin *et al.* 2023, Tables III and VI — **not reproduced** (`d` not printed); a one-unknown consistency check on Table VI's eight rows | not reproduced | `tests/bloch_tables.rs` |
//! | `bloch::double_factorization` | Rubin *et al.* 2023 — **no table row can be recomputed** (`M`, `Ξ`, `ℶ` not printed); hand evaluation of Eqs. (C21)–(C32) only | no table | `tests/bloch_tables.rs` |
//! | `first_quantized::pseudopotential`, `λ_T` and `λ_V` | Berry *et al.* 2024, Tables X and XI (thirteen rows): `λ_T` to seven figures; `λ_V` to seven figures over `ν_i ∈ [−N_i, N_i]`, 1.3–3.3% low over the defined `G₀` | partly | `tests/pseudopotential_tables.rs` |
//! | `first_quantized::pseudopotential`, QPE total | Berry *et al.* 2024, Tables X and XI (thirteen rows) from their printed `λ` and Table IX's cost | reproduced | `tests/pseudopotential_tables.rs` |
//! | `first_quantized::pseudopotential`, block encoding | Berry *et al.* 2024, Table IX — **not reproduced**: leading order, 0.1–5.5% low on thirteen rows | not reproduced | `tests/pseudopotential_tables.rs` |
//! | `qec::SurfaceCode`, the per-tile law the factories read (`tile_cycle_error`, `tile_qubits`, `cycles_per_step`, `admissible_distance`) | Litinski 2019a, §4.3 Eqs. (11)–(12): failure probabilities at four distances; the minimal setups' qubits and times; Table 2, schemes A, B and the fast end of C–K | reproduced | this file |
//! | `qec::SurfaceCode::physical`, the data-only count | Litinski 2019a, §4.3 minimal setups (d = 13 and 27; 55,400 and 306,000 qubits; 4 h and 7 h) and Table 2 schemes A, B and the fast end of C–K, given the paper's tile and step counts | reproduced | this file |
//! | `factory::fifteen_to_one` | Litinski 2019b, §1: the exact ideal output error at p = 10⁻⁴; Litinski 2019a, §§3.5, 4.1–4.2: 98.5% and 99.9% acceptance and the 225-to-1 output error | reproduced | this file |
//! | `factory::estimate` level choice | Litinski 2019a, §4.1: one level suffices at p = 10⁻⁴ and not at 10⁻³ | reproduced | this file |
//! | `qec::bivariate_bicycle` | Bravyi *et al.* 2024, Table 1: `p_L(10⁻⁴)` for all five codes; `p_L(10⁻³)` for three of five (`[[72,12,6]]`, `[[90,8,10]]` missed by the fit's residual, pinned); pseudo-thresholds two of five; Table 3: `k` from the polynomials and the encoding rates; text: 288 and 576 qubits | partly | `tests/bivariate_bicycle_tables.rs` |
//! | `factory::cultivation` | Gidney, Shutty and Jones 2024, comparison table (four rows, transcribed); end-to-end rates, 50x and attempts quoted in the text reproduced from it, except 4 attempts at `d1 = 3` (table gives 5); volume and footprint plotted only, refused | partly | `tests/cultivation_tables.rs` |
//!
//! With **no** published table, and why:
//!
//! - `factory::estimate`'s totals, and the parallel, optimised and
//!   heterogeneous scenarios. Their schedules (serial retries, reserved storage
//!   tiles, Toffoli consumption steps, barriers) are this crate's models, not
//!   a published layout, so no printed machine has their tile count. What they
//!   are assembled from is held above: the distillation probabilities and the
//!   per-tile law. Litinski 2019b's Table 1 costs protocols under circuit-level
//!   noise with separate X, Z and measurement distances, which an ideal-input
//!   model does not represent; it is not compared.
//! - `dynamics`. Childs *et al.* 2021 tabulate asymptotic complexities (Table 1)
//!   and fourth-order coefficients (Table 2), not step counts; Childs *et al.*
//!   2018 plot their counts for a random-field Heisenberg chain and tabulate
//!   only fitted exponents (Table 3). The bound is validated against the exact
//!   propagator instead (`src/dynamics.rs`, `tests/hubbard_tables.rs`).
//! - `sparsity` and `hamiltonian::lambda`. Both are definitions over integrals
//!   the caller supplies: ordered-entry statistics, and `2Σ|h| + 2Σ|(pq|rs)|`.
//!   The published one-norms (Lee *et al.* 2021; Berry *et al.* 2019, Table 1)
//!   are encoding-specific (a `T′` one-body term, factorised or thresholded
//!   operators) and belong to systems whose integrals are not in the
//!   workspace, so none is in this convention or recomputable here. Both are
//!   held to hand counts in their unit tests.
//! - The native `encoding::uniform*`, `*_allocation`, `*_precision` and
//!   enclosure modules: this crate's own constructions, with no external table.
//! - Bloch-orbital tensor hypercontraction (Rubin *et al.* 2023, Appendix D):
//!   refused by name. Kivlichan *et al.* 2020 Tables 1–2 and Rubin *et al.*'s
//!   Table III are held by nothing (see the module docs). Taken as inputs, not
//!   computed: the local and non-local pseudopotential one-norms of Berry *et
//!   al.* 2024, which gives no logical-qubit expression.
//!
//! # Sources of the checks in this file
//!
//! Litinski 2019a: D. Litinski, "A Game of Surface Codes: Large-Scale Quantum
//! Computing with Lattice Surgery", Quantum 3, 128 (2019), read as
//! arXiv:1808.02892v3. Litinski 2019b: D. Litinski, "Magic State Distillation:
//! Not as Costly as You Think", Quantum 3, 205 (2019), read as
//! arXiv:1905.06903v3.
//!
//! # Rounding rule
//!
//! A value reproduces a printed one when it rounds to the printed figure at
//! the printed precision: `3.501 × 10⁻¹¹` to four figures, `19.8%` to a tenth
//! of a percent, `55,400` to the hundred, "roughly 4 hours" to the hour.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::result::FactoryInfo;
use qemicore_resource::factory::{self, Settings};
use qemicore_resource::{Device, QecScheme, SurfaceCode};

/// One microsecond per code cycle, Litinski 2019a §4.3 ("With 1 µs per code
/// cycle").
const CYCLE_SECONDS: f64 = 1e-6;

/// "The probability of a single logical error ... needs to stay below 1%",
/// Litinski 2019a §4.3.
const TARGET: f64 = 0.01;

/// `x` rounded to the nearest multiple of `unit`, as an integer.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "positive values far below 2^53"
)]
fn nearest(x: f64, unit: f64) -> u64 {
    ((x / unit).round() * unit) as u64
}

/// A probability as a percentage to one decimal, as Litinski prints them.
fn percent(p: f64) -> String {
    format!("{:.1}", 100.0 * p)
}

// ---- factory::fifteen_to_one --------------------------------------------------

/// Litinski 2019b, §1: "For the example of p = 10⁻⁴, the approximate output
/// error probability is 35p³ = 3.5 × 10⁻¹¹, whereas the exact result is
/// p_out = 3.501 × 10⁻¹¹." His model is Eq. (1): every one of the fifteen π/8
/// rotations suffers a Z-type error with probability p, the four X checks
/// post-select (Eqs. (2)–(3)), and `p_out` is the infidelity of the accepted
/// state — for a Z error on a T-type magic state, the conditional probability
/// of an odd logical error. That is exactly what [`factory::fifteen_to_one`]
/// computes, by a dynamic program over syndromes rather than a density matrix.
#[test]
fn litinski_exact_fifteen_to_one_output_error_is_reproduced() {
    let ctx = Ctx::new();
    let ideal = factory::fifteen_to_one(&ctx, 1e-4).unwrap();
    assert_eq!(format!("{:.3e}", ideal.output_error), "3.501e-11");
    // The leading order he quotes beside it: 35p³ = 3.5e-11, and the exact
    // value above it by about one part in three thousand.
    assert_eq!(format!("{:.1e}", ideal.output_error), "3.5e-11");
    assert!(ideal.output_error > 35e-12);
}

/// Litinski 2019a, §4.2: "The 15-to-1 distillation block ... outputs a magic
/// state every 11 [steps] with 99.9% success" at p = 10⁻⁴; §3.5: "each of the
/// level-1 15-to-1 blocks finishes with 98.5% success probability" at
/// p = 10⁻³; §4.1: "two levels of 15-to-1, i.e., 225-to-1, yield magic states
/// with an error rate of 1.5 · 10⁻²¹". The last is printed from the
/// leading-order 35(35p³)³; the exact two-level value, 1.514 × 10⁻²¹, rounds
/// to the same two figures.
#[test]
fn litinski_acceptances_and_the_225_to_1_error_are_reproduced() {
    let ctx = Ctx::new();
    let low = factory::fifteen_to_one(&ctx, 1e-4).unwrap();
    assert_eq!(percent(low.acceptance), "99.9");

    let first = factory::fifteen_to_one(&ctx, 1e-3).unwrap();
    assert_eq!(percent(first.acceptance), "98.5");
    let second = factory::fifteen_to_one(&ctx, first.output_error).unwrap();
    assert_eq!(format!("{:.1e}", second.output_error), "1.5e-21");
    assert_eq!(format!("{:.3e}", second.output_error), "1.514e-21");
}

/// Litinski 2019a, §4.1, Step 1: with 10⁸ T gates and a 1% budget "each magic
/// state needs to have an error rate below 10⁻¹⁰. For p = 10⁻⁴, the 15-to-1
/// protocol is sufficient ... For p = 10⁻³, 15-to-1 is not enough." The serial
/// scenario's first-feasible-level rule makes the same decision on the same
/// workload (10⁸ T states are 2.5 × 10⁷ Toffolis at four per Toffoli), and its
/// level profiles carry the numbers above. Only the level is compared: the
/// scenario's layout is not the paper's minimal setup, so its distance and
/// qubits are not his.
#[test]
fn the_serial_factory_makes_litinskis_step_one_level_choice() {
    let ctx = Ctx::new();
    let code = SurfaceCode::default();
    let run = |p: f64| {
        let device = Device {
            error_rate: p,
            cycle_seconds: CYCLE_SECONDS,
        };
        let settings = Settings {
            injection_error: p,
            target_failure: TARGET,
            ..Settings::default()
        };
        match factory::estimate(&ctx, code, device, 100, 25_000_000, settings).unwrap() {
            FactoryInfo::Estimated { resources, .. } => resources,
            FactoryInfo::Unavailable { reason, .. } => panic!("p = {p}: {reason}"),
            other @ FactoryInfo::Cultivated { .. } => panic!("p = {p}: {other:?}"),
        }
    };
    let low = run(1e-4);
    assert_eq!(low.levels, 1);
    assert_eq!(low.t_states, 100_000_000);
    assert_eq!(
        format!("{:.3e}", low.level_profiles[0].output_error),
        "3.501e-11"
    );

    let high = run(1e-3);
    assert_eq!(high.levels, 2);
    assert_eq!(percent(high.level_profiles[0].acceptance), "98.5");
    assert_eq!(
        format!("{:.1e}", high.level_profiles[1].output_error),
        "1.5e-21"
    );
}

// ---- qec::SurfaceCode ---------------------------------------------------------

/// One machine of Litinski 2019a, §4: its tiles, its logical time steps and
/// the physical error rate.
struct Setup {
    error_rate: f64,
    tiles: f64,
    steps: f64,
}

/// The paper's distance rule, Eqs. (11)–(12): the smallest distance at which
/// `tiles · steps · d · p_L(p, d)` stays below 1%. Every code-specific number
/// — `p_L`, the `d` cycles per step, which distances exist, `2d²` qubits — is
/// read from the scheme; the composition is the paper's.
fn failure(code: SurfaceCode, setup: &Setup, distance: u32) -> f64 {
    let device = Device {
        error_rate: setup.error_rate,
        cycle_seconds: CYCLE_SECONDS,
    };
    setup.tiles
        * setup.steps
        * code.cycles_per_step(distance)
        * code.tile_cycle_error(device, distance).unwrap()
}

fn distance(code: SurfaceCode, setup: &Setup) -> u32 {
    (3..=255)
        .filter(|&d| code.admissible_distance(d))
        .find(|&d| failure(code, setup, d) < TARGET)
        .unwrap()
}

#[expect(clippy::cast_precision_loss, reason = "qubit counts below 2^30")]
fn qubits(code: SurfaceCode, setup: &Setup, distance: u32) -> f64 {
    setup.tiles * code.tile_qubits(distance).unwrap() as f64
}

fn seconds(code: SurfaceCode, setup: &Setup, distance: u32) -> f64 {
    setup.steps * code.cycles_per_step(distance) * CYCLE_SECONDS
}

/// Litinski 2019a, §4.3, with the default surface code — whose law is the
/// paper's Eq. (10), `p_L(p, d) = 0.1(100p)^((d+1)/2)` per tile per code cycle,
/// `2d²` physical qubits per tile and `d` code cycles per step.
///
/// - Eq. (11), minimal setup at p = 10⁻⁴ (164 tiles, a T gate every 11 steps,
///   10⁸ T gates): "For distance d = 11, the final error probability is at
///   19.8%. Therefore, distance d = 13 is sufficient, with a final error
///   probability of 0.2%"; "164 · 2 · 13² ≈ 55,400 physical qubits", "13 · 11 ·
///   10⁸ code cycles ... roughly 4 hours".
/// - Eq. (12), minimal setup at p = 10⁻³ (210 tiles, 9.27 steps per T gate):
///   "satisfied for d = 27 with a final error probability of 0.5%. The final
///   error probability for d = 25 is at 4.9%"; "210 · 2 · 27² ≈ 306,000
///   physical qubits", "roughly 7 hours". (Fig. 3 prints the same machine as
///   310,000 qubits, to two figures.)
/// - Table 2, scheme A: 55,400 qubits, 4 h (the first machine above).
///   Scheme B, the intermediate setup of §4.4 (226 tiles, 5.5 × 10⁸ steps):
///   76,400 qubits, 2 h. The fast end of C–K, §4.4 (363 tiles, 10⁸ steps):
///   123,000 qubits, "21 minutes and 40 seconds" in the text, 22 min in the
///   table.
#[test]
fn the_surface_code_law_reproduces_litinskis_distances_and_table_2() {
    let code = SurfaceCode::default();
    let minimal_low = Setup {
        error_rate: 1e-4,
        tiles: 164.0,
        steps: 11e8,
    };
    assert_eq!(percent(failure(code, &minimal_low, 11)), "19.8");
    assert_eq!(percent(failure(code, &minimal_low, 13)), "0.2");
    let d = distance(code, &minimal_low);
    assert_eq!(d, 13);
    assert_eq!(nearest(qubits(code, &minimal_low, d), 100.0), 55_400);
    assert_eq!(nearest(seconds(code, &minimal_low, d) / 3600.0, 1.0), 4);

    let minimal_high = Setup {
        error_rate: 1e-3,
        tiles: 210.0,
        steps: 9.27e8,
    };
    assert_eq!(percent(failure(code, &minimal_high, 25)), "4.9");
    assert_eq!(percent(failure(code, &minimal_high, 27)), "0.5");
    let d = distance(code, &minimal_high);
    assert_eq!(d, 27);
    assert_eq!(nearest(qubits(code, &minimal_high, d), 1000.0), 306_000);
    assert_eq!(nearest(seconds(code, &minimal_high, d) / 3600.0, 1.0), 7);

    let intermediate = Setup {
        error_rate: 1e-4,
        tiles: 226.0,
        steps: 5.5e8,
    };
    let d = distance(code, &intermediate);
    assert_eq!(d, 13);
    assert_eq!(nearest(qubits(code, &intermediate, d), 100.0), 76_400);
    assert_eq!(nearest(seconds(code, &intermediate, d) / 3600.0, 1.0), 2);

    let fast = Setup {
        error_rate: 1e-4,
        tiles: 363.0,
        steps: 1e8,
    };
    let d = distance(code, &fast);
    assert_eq!(d, 13);
    assert_eq!(nearest(qubits(code, &fast, d), 1000.0), 123_000);
    // 13 · 10⁸ cycles of 1 µs: 1300 s, exactly 21 min 40 s.
    assert!((seconds(code, &fast, d) - (21.0 * 60.0 + 40.0)).abs() < 1e-6);
}

/// The data-only count reproduces the same machines when handed the paper's
/// tiles and steps.
///
/// [`QecScheme::physical`] charges every tile it is given in every one of the
/// `d` code cycles of every logical operation — Litinski's Eqs. (11)–(12) — so
/// with his tile and step counts it picks the printed distances and its
/// `tiles · 2d²` is the printed qubit count: d = 13 and 164 · 2 · 13² = 55,432
/// ≈ 55,400 at p = 10⁻⁴; d = 27 and 210 · 2 · 27² = 306,180 ≈ 306,000 at
/// p = 10⁻³; and Table 2's scheme B and the fast end of C–K the same way. The
/// times are its `operations · d` code cycles. In use it is handed logical
/// qubits rather than a layout's tiles, so it then counts and charges only
/// those (the module docs of `qec` say so); here the tile count is the
/// paper's, which is what makes the machines the same.
#[test]
#[expect(clippy::cast_precision_loss, reason = "qubit counts below 2^30")]
fn the_data_only_count_reproduces_litinskis_setups() {
    let code = SurfaceCode::default();
    let at = |error_rate| Device {
        error_rate,
        cycle_seconds: CYCLE_SECONDS,
    };
    let low = code.physical(at(1e-4), 164, 11e8, TARGET);
    assert_eq!((low.distance, low.data_qubits), (13, 55_432));
    assert_eq!(nearest(low.data_qubits as f64, 100.0), 55_400);
    assert_eq!(nearest(low.seconds / 3600.0, 1.0), 4);

    let high = code.physical(at(1e-3), 210, 9.27e8, TARGET);
    assert_eq!((high.distance, high.data_qubits), (27, 306_180));
    assert_eq!(nearest(high.data_qubits as f64, 1000.0), 306_000);
    assert_eq!(nearest(high.seconds / 3600.0, 1.0), 7);

    let intermediate = code.physical(at(1e-4), 226, 5.5e8, TARGET);
    assert_eq!(intermediate.distance, 13);
    assert_eq!(nearest(intermediate.data_qubits as f64, 100.0), 76_400);
    assert_eq!(nearest(intermediate.seconds / 3600.0, 1.0), 2);

    let fast = code.physical(at(1e-4), 363, 1e8, TARGET);
    assert_eq!(fast.distance, 13);
    assert_eq!(nearest(fast.data_qubits as f64, 1000.0), 123_000);
    assert!((fast.seconds - (21.0 * 60.0 + 40.0)).abs() < 1e-6);

    assert!(low.model.contains("per-tile, per-code-cycle logical error"));
}
