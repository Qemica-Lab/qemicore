//! The pseudopotential plane-wave cost model against its source.
//!
//! Berry *et al.*, npj Quantum Information 10, 130 (2024), arXiv:2312.07654v2,
//! read on 2026-10-14. Every number below is typed from that version's Tables
//! IX, X, XI and XVI. What is held, and how firmly:
//!
//! - `λ_T` (Eq. (60)) reproduces Tables X and XI from Table XVI's vectors.
//! - `λ_V` (Eq. (66)) reproduces them over `ν_i ∈ [−N_i, N_i]`, and is
//!   1.3–3.3% low over the `G₀` the paper defines. Both are asserted.
//! - The QPE totals follow from the printed `λ` and block-encoding cost.
//! - The block-encoding cost of Table IX is **not** reproduced: the model is
//!   the source's leading-order costing, and the deviation is held.
//!
//! The survey of every cost model's table coverage is in `published_tables.rs`.

use qemicore_common::ctx::Ctx;
use qemicore_resource::first_quantized::pseudopotential::{
    self, Arithmetic, DifferenceSet, Interpolation, Lattice, Settings, Species,
};
use qemicore_resource::first_quantized::{self, Registers, System};

/// Tables X and XI: "`ε = 1.6 × 10⁻³` Hartree".
const PRECISION: f64 = 1.6e-3;

/// Table XVI prints three rows per system under the headings `g₁ g₂ g₃`: each
/// *column* is one vector (`a_i · g_j = 2πδ_ij` holds only that way).
fn columns(printed: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (row, values) in printed.iter().enumerate() {
        for (column, &value) in values.iter().enumerate() {
            out[column][row] = value;
        }
    }
    out
}

/// Table XVI, the reciprocal-vector block as printed, in inverse bohr.
const C2M: [[f64; 3]; 3] = [
    [0.551_745_45, 0.013_767_19, -0.087_289_16],
    [0.387_932_06, 0.674_332_84, 0.046_469_69],
    [0.177_808_54, -0.177_808_54, 0.704_726_51],
];
const P21C: [[f64; 3]; 3] = [
    [0.649_110_19, 0.0, -0.085_160_76],
    [0.0, 0.573_213_82, 0.0],
    [0.296_056_90, 0.0, 0.711_792_28],
];
const P2C: [[f64; 3]; 3] = [
    [0.702_280_65, 0.0, 0.117_471_03],
    [0.0, 0.577_453_11, 0.0],
    [0.127_331_90, 0.0, 0.709_599_36],
];
const PD_3X3: [[f64; 3]; 3] = [
    [0.396_097_12, 0.0, 0.0],
    [-0.228_686_78, 0.457_373_56, 0.0],
    [0.0, 0.0, 0.228_215_58],
];
const PT_2X2: [[f64; 3]; 3] = [
    [0.593_405_89, 0.0, 0.0],
    [-0.342_603_05, 0.685_206_10, 0.0],
    [0.0, 0.0, 0.252_367_64],
];
const DIAMOND: [[f64; 3]; 3] = [
    [-0.310_711_01, 0.310_711_01, 0.310_711_01],
    [0.310_711_01, -0.310_711_01, 0.310_711_01],
    [0.310_711_01, 0.310_711_01, -0.310_711_01],
];
const ALN: [[f64; 3]; 3] = [
    [0.356_368_54, 0.0, 0.0],
    [0.205_749_47, 0.411_498_94, 0.0],
    [0.0, 0.0, 0.222_551_44],
];

/// One row of Tables IX–XI.
struct Row {
    name: &'static str,
    /// Table XVI.
    reciprocal: [[f64; 3]; 3],
    /// Table IX: `η`, `[n_x, n_y, n_z]`, `C_B.E.`.
    electrons: u64,
    bits: [u32; 3],
    block_encoding: u64,
    /// Tables X, XI: `λ_loc`, `λ_nonloc`, `λ_T`, `λ_V`, QPE Toffolis.
    lambda_local: f64,
    lambda_nonlocal: f64,
    lambda_kinetic: f64,
    lambda_electron: f64,
    toffolis: f64,
}

const fn row(
    name: &'static str,
    reciprocal: [[f64; 3]; 3],
    electrons: u64,
    bits: [u32; 3],
    block_encoding: u64,
    lambdas: [f64; 4],
    toffolis: f64,
) -> Row {
    Row {
        name,
        reciprocal,
        electrons,
        bits,
        block_encoding,
        lambda_local: lambdas[0],
        lambda_nonlocal: lambdas[1],
        lambda_kinetic: lambdas[2],
        lambda_electron: lambdas[3],
        toffolis,
    }
}

/// Table X (the six `LiNiO₂` rows) and seven rows of Table XI, with Table
/// IX's block-encoding cost for each.
const ROWS: [Row; 13] = [
    row(
        "LNO-C2m",
        C2M,
        92,
        [5, 5, 5],
        18_569,
        [
            33_666.644_556_76,
            3_188_341.802_684_61,
            20_230.415_907_38,
            64_010.317_130_00,
        ],
        6.0273e13,
    ),
    row(
        "LNO-C2m",
        C2M,
        92,
        [6, 6, 6],
        21_498,
        [
            33_667.398_961_47,
            3_235_914.700_165_00,
            86_406.354_164_42,
            130_303.256_827_4,
        ],
        7.3580e13,
    ),
    row(
        "LNO-P21c",
        P21C,
        92,
        [5, 5, 5],
        18_419,
        [
            33_722.696_074_91,
            3_219_974.950_078_03,
            17_205.560_621_73,
            65_160.563_669_29,
        ],
        6.0325e13,
    ),
    row(
        "LNO-P21c",
        P21C,
        92,
        [6, 6, 6],
        21_282,
        [
            33_723.090_152_72,
            3_268_231.206_912_54,
            73_486.861_144_39,
            132_593.694_202_3,
        ],
        7.3295e13,
    ),
    row(
        "LNO-P2c",
        P2C,
        92,
        [5, 5, 5],
        18_419,
        [
            33_717.583_786_67,
            3_135_639.288_245_05,
            17_656.053_046_54,
            65_094.733_161_46,
        ],
        5.8807e13,
    ),
    row(
        "LNO-P2c",
        P2C,
        92,
        [6, 6, 6],
        21_282,
        [
            33_717.930_574_76,
            3_180_792.389_622_38,
            75_410.964_345_46,
            132_463.675_379_1,
        ],
        7.1505e13,
    ),
    row(
        "Pd 3x3",
        PD_3X3,
        270,
        [6, 6, 7],
        32_931,
        [
            125_859.764_514_07,
            19_478_925.970_311_71,
            109_324.521_788_50,
            764_307.664_708_76,
        ],
        6.6206e14,
    ),
    row(
        "Pt 2x2",
        PT_2X2,
        120,
        [5, 5, 7],
        19_627,
        [
            32_657.941_748_34,
            8_163_337.033_395_67,
            34_182.049_528_75,
            124_240.266_743_33,
        ],
        1.6097e14,
    ),
    row(
        "PtCO 2x2",
        PT_2X2,
        130,
        [5, 5, 7],
        20_697,
        [
            43_047.306_399_06,
            9_125_932.074_585_12,
            37_030.553_656_15,
            145_904.010_734_29,
        ],
        1.9002e14,
    ),
    row(
        "Pt 2x2",
        PT_2X2,
        120,
        [6, 6, 7],
        20_903,
        [
            32_657.941_748_34,
            8_165_031.783_485_51,
            96_382.389_841_47,
            202_881.282_007_85,
        ],
        1.7436e14,
    ),
    row(
        "PtCO 2x2",
        PT_2X2,
        130,
        [6, 6, 7],
        22_053,
        [
            43_047.372_843_47,
            9_130_475.867_969_79,
            104_414.255_661_59,
            238_257.640_005_02,
        ],
        2.0603e14,
    ),
    row(
        "C (diamond)",
        DIAMOND,
        216,
        [6, 6, 6],
        23_576,
        [
            221_922.985_895_11,
            7_528_714.200_231_93,
            110_218.146_754_63,
            541_362.751_577_25,
        ],
        1.9447e14,
    ),
    row(
        "AlN (wurzite)",
        ALN,
        432,
        [6, 6, 7],
        45_249,
        [
            981_514.124_993_48,
            52_310_984.700_829_29,
            147_908.923_993_08,
            1_806_111.177_486_4,
        ],
        2.4542e15,
    ),
];

fn lattice(r: &Row) -> Lattice {
    Lattice {
        reciprocal: columns(r.reciprocal),
        bits: r.bits,
    }
}

#[test]
fn the_kinetic_one_norm_of_eq_60_reproduces_tables_x_and_xi() {
    for r in &ROWS {
        let got = pseudopotential::lambda_kinetic(r.electrons, &lattice(r)).unwrap();
        // Table XVI prints eight decimals of vectors of order 0.3, so seven
        // figures are what the inputs carry; most rows agree to ten.
        assert!(
            (got / r.lambda_kinetic - 1.0).abs() < 5e-8,
            "{} {:?}: {got} against printed {}",
            r.name,
            r.bits,
            r.lambda_kinetic
        );
    }
    // Read as rows instead of columns the vectors give something else: the
    // check that the table's layout was understood. (Diamond's block is
    // symmetric and cannot tell.)
    let r = &ROWS[7];
    let rows = Lattice {
        reciprocal: r.reciprocal,
        bits: r.bits,
    };
    let wrong = pseudopotential::lambda_kinetic(r.electrons, &rows).unwrap();
    assert!((wrong / r.lambda_kinetic - 1.0).abs() > 0.02, "{wrong}");
}

#[test]
fn the_electron_one_norm_reproduces_the_tables_only_over_the_larger_set() {
    let ctx = Ctx::new();
    for r in &ROWS {
        let lattice = lattice(r);
        let tabulated =
            pseudopotential::lambda_electron(&ctx, r.electrons, &lattice, DifferenceSet::Tabulated)
                .unwrap();
        assert!(
            (tabulated / r.lambda_electron - 1.0).abs() < 1e-7,
            "{} {:?}: {tabulated} against printed {}",
            r.name,
            r.bits,
            r.lambda_electron
        );
        // Over G₀ as Section II defines it: 1.3–3.3% below the table.
        let defined =
            pseudopotential::lambda_electron(&ctx, r.electrons, &lattice, DifferenceSet::Defined)
                .unwrap();
        let ratio = defined / r.lambda_electron;
        assert!(
            (0.967..0.988).contains(&ratio),
            "{} {:?}: {defined} is {ratio} of printed",
            r.name,
            r.bits
        );
    }
    // Diamond, pinned with both numbers: printed 541,362.75; 532,754.7 over
    // the defined G₀ and 541,362.7 over [−N, N]³.
    let diamond = lattice(&ROWS[11]);
    let defined =
        pseudopotential::lambda_electron(&ctx, 216, &diamond, DifferenceSet::Defined).unwrap();
    assert!((defined - 532_754.7).abs() < 0.1, "{defined}");
}

#[test]
fn a_cubic_cell_gives_the_one_norms_of_su_et_al() {
    // Independent of the Gramian sum: for a cube of side Ω^{1/3},
    // k_ν = 2πν/Ω^{1/3} and Eq. (66) is Su et al.'s Eq. (25),
    // λ_V = η(η − 1) λ_ν/(2πΩ^{1/3}), with λ_ν from the existing module's
    // shell table.
    let ctx = Ctx::new();
    let (eta, side) = (46_u64, 1e5_f64.cbrt());
    for n_p in [3_u32, 4, 5] {
        let g = std::f64::consts::TAU / side;
        let cube = Lattice {
            reciprocal: [[g, 0.0, 0.0], [0.0, g, 0.0], [0.0, 0.0, g]],
            bits: [n_p; 3],
        };
        let sums = first_quantized::lattice_sums(&ctx, n_p, 20).unwrap();
        let expected = 46.0 * 45.0 / (std::f64::consts::TAU * side) * sums.lambda_nu;
        let got =
            pseudopotential::lambda_electron(&ctx, eta, &cube, DifferenceSet::Defined).unwrap();
        assert!((got / expected - 1.0).abs() < 1e-11, "n_p = {n_p}: {got}");
        // Eq. (60) on a cube is (3ηπ²/2Ω^{2/3})(2^{n_p} − 2)²: Su et al.'s
        // Eq. (71) with the largest momentum actually on the grid, N − 1,
        // in place of 2^{n_p}.
        let kinetic = pseudopotential::lambda_kinetic(eta, &cube).unwrap();
        let su = 6.0 * 46.0 * std::f64::consts::PI.powi(2) / side.powi(2)
            * 4f64.powi(n_p.cast_signed() - 1);
        let shrink = (1.0 - 2f64.powi(1 - n_p.cast_signed())).powi(2);
        assert!((kinetic / su - shrink).abs() < 1e-12, "n_p = {n_p}");
    }
    // Dimensions: doubling every reciprocal vector (halving the cell edge)
    // multiplies λ_T by four and λ_V by two.
    let base = lattice(&ROWS[4]);
    let mut dense = base;
    for vector in &mut dense.reciprocal {
        for component in vector {
            *component *= 2.0;
        }
    }
    assert!((dense.volume() * 8.0 / base.volume() - 1.0).abs() < 1e-12);
    let t = |l: &Lattice| pseudopotential::lambda_kinetic(92, l).unwrap();
    let v = |l: &Lattice| {
        pseudopotential::lambda_electron(&ctx, 92, l, DifferenceSet::Defined).unwrap()
    };
    assert!((t(&dense) / t(&base) - 4.0).abs() < 1e-12);
    assert!((v(&dense) / v(&base) - 2.0).abs() < 1e-12);
}

#[test]
fn the_qpe_totals_of_tables_x_and_xi_follow_from_their_printed_inputs() {
    for r in &ROWS {
        let lambda = r.lambda_local + r.lambda_nonlocal + r.lambda_kinetic + r.lambda_electron;
        let (steps, toffolis) =
            pseudopotential::qpe_toffolis(r.block_encoding, lambda, PRECISION).unwrap();
        assert_eq!(toffolis, steps * r.block_encoding);
        // Five figures are printed; agreement is to one unit in the fifth.
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
        let ratio = toffolis as f64 / r.toffolis;
        assert!(
            (ratio - 1.0).abs() < 1e-4,
            "{} {:?}: {toffolis} against printed {:e}",
            r.name,
            r.bits,
            r.toffolis
        );
    }
    // The first row, pinned: ⌈3306249.18 π/0.0032⌉ × 18569 = 6.0273 × 10¹³.
    let (steps, toffolis) =
        pseudopotential::qpe_toffolis(18_569, 3_306_249.180_278_75, PRECISION).unwrap();
    assert_eq!(steps, 3_245_902_543);
    assert_eq!(toffolis, 3_245_902_543 * 18_569);
    #[expect(clippy::cast_precision_loss, reason = "a total below 2^55")]
    let printed = format!("{:.4e}", toffolis as f64);
    assert_eq!(printed, "6.0273e13");
}

// ---- the block-encoding cost ---------------------------------------------------

/// Tables XII and XIV, counted as Section VI A counts them:
/// `(local terms, nonlocal terms, l_max, largest projector index)`.
fn species(symbol: &str, nuclei: u64) -> Species {
    let (local_terms, nonlocal_terms, max_angular_momentum, max_projectors) = match symbol {
        // "3 + 1 = 4 — for nuclei like B, C, N, and O".
        "C" | "N" | "O" => (3, 1, 0, 1),
        // "3 + 2 = 5 — for Li".
        "Li" => (3, 2, 1, 1),
        // "2 + 4 = 6 — for Al, Si and Cl".
        "Al" => (2, 4, 1, 2),
        // "1 + 10 = 11 — for examples like Mn and Ni".
        "Ni" => (1, 10, 2, 3),
        // Tables XII, XIV: C₁ ≠ 0, and a 2 × 2 block for each of l = 0, 1, 2.
        "Pd" | "Pt" => (2, 9, 2, 2),
        other => panic!("no species {other} in this test"),
    };
    Species {
        nuclei,
        local_terms,
        nonlocal_terms,
        max_angular_momentum,
        max_projectors,
    }
}

/// Appendix C, case by case: `(norm, dot product)` Toffolis at `b` bits. The
/// dot product doubles the integer products and keeps the multiplications by
/// the `g_ij` ("the squares are replaced with products, and the products are
/// replaced with two products").
fn gramian_costs(name: &str, bits: [u32; 3], b: u64) -> (u64, u64) {
    let [x, y, z] = bits.map(u64::from);
    let (integers, reals) = if name.starts_with("C (diamond)") {
        // Case 6: "the complexity would be 3 max(n_x, n_y, n_z)²", and "no
        // further complexity for multiplications by real numbers".
        (3 * x.max(y).max(z).pow(2), 0)
    } else if name.starts_with("Pd") || name.starts_with("Pt") || name.starts_with("AlN") {
        // Case 3: max(n_x, n_y)² + n_z² + 2n_x n_y, and 2n_z(n_z + b).
        (x.max(y).pow(2) + z * z + 2 * x * y, 2 * z * (z + b))
    } else if name == "LNO-C2m" {
        // Case 1, Eq. (C7) and the expression after it.
        let m = x.max(y);
        (
            m * m + z * z + 2 * x * y + 2 * m * z,
            2 * m * (m + b) + 2 * z * (z + b) + (x + y).pow(2) / 2 + (x + y) * b,
        )
    } else {
        // Case 2 (P2₁/c, P2/c): (n_x + n_z)² + n_y², and
        // 2(n_x² + n_y² + n_z²) + 2b(n_x + n_y + n_z).
        (
            (x + z).pow(2) + y * y,
            2 * (x * x + y * y + z * z) + 2 * b * (x + y + z),
        )
    };
    (integers + reals, 2 * integers + reals)
}

fn arithmetic(name: &str, bits: [u32; 3]) -> Arithmetic {
    let (norm_toffolis, dot_toffolis) = gramian_costs(
        name,
        bits,
        u64::from(pseudopotential::DEFAULT_ARITHMETIC_BITS),
    );
    Arithmetic {
        bits: pseudopotential::DEFAULT_ARITHMETIC_BITS,
        interpolation: Interpolation::Linear,
        interpolation_points: pseudopotential::DEFAULT_INTERPOLATION_POINTS,
        rotation_bits: pseudopotential::DEFAULT_ROTATION_BITS,
        norm_toffolis,
        dot_toffolis,
        box_shifts: [0; 3],
    }
}

/// Table IX's "atoms" column for a row of [`ROWS`].
fn atoms(name: &str) -> Vec<Species> {
    match name {
        "LNO-C2m" | "LNO-P21c" | "LNO-P2c" => {
            vec![species("Li", 4), species("Ni", 4), species("O", 8)]
        }
        "Pd 3x3" => vec![species("Pd", 27)],
        "Pt 2x2" => vec![species("Pt", 12)],
        "PtCO 2x2" => vec![species("Pt", 12), species("C", 1), species("O", 1)],
        "C (diamond)" => vec![species("C", 54)],
        "AlN (wurzite)" => vec![species("Al", 54), species("N", 54)],
        other => panic!("no atoms for {other}"),
    }
}

#[test]
fn table_ix_is_not_reproduced_and_the_deviation_is_held() {
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for r in &ROWS {
        let cost = pseudopotential::block_encoding(
            r.electrons,
            &lattice(r),
            &atoms(r.name),
            &arithmetic(r.name, r.bits),
        )
        .unwrap();
        #[expect(clippy::cast_precision_loss, reason = "costs below 2^20")]
        let ratio = cost.total as f64 / r.block_encoding as f64;
        // NOT agreement to the Toffoli. The source's costing is leading
        // order; this is how far adding up what it prints lands from its
        // table. No term is tuned.
        assert!(
            (0.94..1.0).contains(&ratio),
            "{} {:?}: {} against printed {}",
            r.name,
            r.bits,
            cost.total,
            r.block_encoding
        );
        lowest = lowest.min(ratio);
        highest = highest.max(ratio);
        // Item (iv) is a closed form …
        let bits: u64 = r.bits.iter().map(|&n| u64::from(n)).sum();
        assert_eq!(
            cost.momentum_swaps,
            4 * r.electrons * bits + 4 * r.electrons - 8
        );
        // … and is 32% to 78% of the whole.
        assert!(100 * cost.momentum_swaps > 32 * cost.total);
        assert!(100 * cost.momentum_swaps < 78 * cost.total);
    }
    // The band actually found on these thirteen rows.
    // 0.1% to 5.5% BELOW the table: 23,552 against 23,576 for diamond, 19,561
    // against 20,697 for Pt(111) 2 × 2 with CO at n = (5, 5, 7).
    assert!(lowest > 0.944 && lowest < 0.946, "{lowest}");
    assert!(highest > 0.998 && highest < 1.0, "{highest}");
}

#[test]
fn the_block_encoding_is_the_sum_of_the_printed_items_by_hand() {
    // Diamond 3 × 3 × 3: η = 216, 54 C, n = (6, 6, 6), b = 20, b_r = 7, linear
    // interpolation on 256 points, norm 3·6² = 108 and dot product 216.
    //   (ii)   14·8 + 56 − 36                                        =   132
    //   (iv)   4·216·18 + 864 − 8                                    = 16408
    //   (v)    b                                                     =    20
    //   (vi)   3·108 + 3·400                                         =  1524
    //   (viii) 8·18                                                  =   144
    //   (ix)   108 + 2·18·20                                         =   828
    //   steps 1–4: 𝓔n = 4·6 = 24; (24 + 5·5 + 20) + 24 + (180 + 40) +
    //     (7·6 + 14 − 6) = 363, doubled; step 5: 54; steps 6, 7: 36   =   816
    //   steps 8–14: 108 + 216 + [11¼·400 + 280 − 400 (linear) − 600
    //     (l_max < 2) − 600 (projectors ≤ 2) − 80 (projectors = 1)] + 256
    //     = 324 + 3100 + 256                                         =  3680
    //                                                                  23552
    // Table IX prints 23,576.
    let r = &ROWS[11];
    let cost = pseudopotential::block_encoding(
        216,
        &lattice(r),
        &atoms(r.name),
        &arithmetic(r.name, r.bits),
    )
    .unwrap();
    assert_eq!(
        (
            cost.electron_selection,
            cost.momentum_swaps,
            cost.kinetic_selection,
            cost.electron_preparation,
            cost.momentum_arithmetic,
            cost.phase,
            cost.pseudopotential_preparation,
            cost.pseudopotential_arithmetic,
        ),
        (132, 16_408, 20, 1524, 144, 828, 816, 3680)
    );
    assert_eq!(cost.total, 23_552);
    // "Then the cost is about 5000 Toffolis (the cost of the pseudopotential
    // excluding other parts of the block encoding)" at b = 20, 256 points.
    assert!(
        (4000..5500)
            .contains(&(cost.pseudopotential_preparation + cost.pseudopotential_arithmetic))
    );
    // The stated maximum, 11¼b² + 14b, is what a species with l = 2 and three
    // projectors pays under quadratic interpolation: 4500 + 280 at b = 20.
    let heavy = Arithmetic {
        interpolation: Interpolation::Quadratic,
        interpolation_points: 128,
        ..arithmetic(r.name, r.bits)
    };
    let nickel =
        pseudopotential::block_encoding(216, &lattice(r), &[species("Ni", 54)], &heavy).unwrap();
    assert_eq!(
        nickel.pseudopotential_arithmetic,
        108 + 216 + 4500 + 280 + 128
    );
}

#[test]
fn an_estimate_composes_the_parts_and_says_what_it_was_not_held_to() {
    let ctx = Ctx::new();
    let r = &ROWS[4];
    let settings = Settings {
        electrons: r.electrons,
        lattice: lattice(r),
        species: atoms(r.name),
        arithmetic: arithmetic(r.name, r.bits),
        difference_set: DifferenceSet::Tabulated,
        lambda_local: r.lambda_local,
        lambda_nonlocal: r.lambda_nonlocal,
        precision: PRECISION,
    };
    let e = pseudopotential::run(&ctx, &settings).unwrap();
    // "For LNO the system register requires 1380 logical qubits."
    assert_eq!(e.system_qubits, 1380);
    assert_eq!(e.plane_waves, 31 * 31 * 31);
    assert!((e.lambda_kinetic / r.lambda_kinetic - 1.0).abs() < 2e-8);
    assert!((e.lambda_electron / r.lambda_electron - 1.0).abs() < 1e-7);
    let lambda = e.lambda_kinetic + e.lambda_electron + r.lambda_local + r.lambda_nonlocal;
    assert!((e.lambda - lambda).abs() < 1e-9 * lambda);
    assert_eq!(e.toffolis, e.steps * e.block_encoding.total);
    #[expect(clippy::cast_precision_loss, reason = "steps below 2^40")]
    let steps = e.steps as f64;
    assert!((steps - (e.lambda * std::f64::consts::PI / (2.0 * PRECISION)).ceil()).abs() < 0.5);
    // With the model's own block-encoding cost in place of Table IX's, the
    // QPE total is within the same few percent of Table X.
    #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
    let ratio = e.toffolis as f64 / r.toffolis;
    assert!((0.94..1.01).contains(&ratio), "{ratio}");
    assert_eq!(e.table_check, pseudopotential::TABLE_CHECK);
    for phrase in [
        "UNVERIFIED AGAINST TABLE",
        "LEADING ORDER",
        "AS GIVEN",
        "NOT included",
        "No logical-qubit total",
        "arXiv:2312.07654v2",
    ] {
        assert!(e.model.contains(phrase), "{phrase}: {}", e.model);
    }
    // Deterministic, bit for bit.
    let again = pseudopotential::run(&ctx, &settings).unwrap();
    assert_eq!(e, again);
    assert_eq!(e.lambda_electron.to_bits(), again.lambda_electron.to_bits());
    // The defined G₀ gives a smaller λ_V and so fewer steps.
    let defined = pseudopotential::run(
        &ctx,
        &Settings {
            difference_set: DifferenceSet::Defined,
            ..settings.clone()
        },
    )
    .unwrap();
    assert!(defined.lambda_electron < e.lambda_electron && defined.steps < e.steps);
    // More electrons, a finer grid or more bits never cost less.
    let cost = |electrons, bits: [u32; 3], b| {
        pseudopotential::block_encoding(
            electrons,
            &Lattice {
                bits,
                ..settings.lattice
            },
            &settings.species,
            &Arithmetic {
                bits: b,
                ..settings.arithmetic
            },
        )
        .unwrap()
        .total
    };
    assert!(cost(92, [5, 5, 5], 20) < cost(184, [5, 5, 5], 20));
    assert!(cost(92, [5, 5, 5], 20) < cost(92, [6, 6, 6], 20));
    assert!(cost(92, [5, 5, 5], 20) < cost(92, [5, 5, 5], 27));
}

/// `LiNiO₂` in the P2/c cell at `n = (5, 5, 5)`, as Tables IX and X have it.
fn good_settings() -> Settings {
    let r = &ROWS[4];
    Settings {
        electrons: r.electrons,
        lattice: lattice(r),
        species: atoms(r.name),
        arithmetic: arithmetic(r.name, r.bits),
        difference_set: DifferenceSet::Defined,
        lambda_local: r.lambda_local,
        lambda_nonlocal: r.lambda_nonlocal,
        precision: PRECISION,
    }
}

#[test]
fn inputs_outside_the_stated_domain_are_refused() {
    let ctx = Ctx::new();
    let good = good_settings();
    let coplanar = Lattice {
        reciprocal: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]],
        bits: [5, 5, 5],
    };
    let f_shell = Species {
        max_angular_momentum: 3,
        ..species("Ni", 4)
    };
    let bad = [
        Settings {
            electrons: 1,
            ..good.clone()
        },
        Settings {
            lattice: coplanar,
            ..good.clone()
        },
        Settings {
            lattice: Lattice {
                bits: [1, 5, 5],
                ..good.lattice
            },
            ..good.clone()
        },
        // 1023 × 1023 × 1023 momentum differences: above the ceiling.
        Settings {
            lattice: Lattice {
                bits: [9, 9, 9],
                ..good.lattice
            },
            ..good.clone()
        },
        Settings {
            species: Vec::new(),
            ..good.clone()
        },
        // "for the nuclei we are considering, l ≤ 2".
        Settings {
            species: vec![f_shell],
            ..good.clone()
        },
        Settings {
            species: vec![Species {
                nuclei: 0,
                ..species("O", 1)
            }],
            ..good.clone()
        },
        Settings {
            arithmetic: Arithmetic {
                bits: 5,
                ..good.arithmetic
            },
            ..good.clone()
        },
        Settings {
            arithmetic: Arithmetic {
                interpolation_points: 200,
                ..good.arithmetic
            },
            ..good.clone()
        },
        // A dot product cheaper than a norm.
        Settings {
            arithmetic: Arithmetic {
                dot_toffolis: 10,
                ..good.arithmetic
            },
            ..good.clone()
        },
        // λ_loc and λ_nonloc are inputs; zero is not "none".
        Settings {
            lambda_nonlocal: 0.0,
            ..good.clone()
        },
        Settings {
            lambda_local: f64::NAN,
            ..good.clone()
        },
        Settings {
            precision: 0.0,
            ..good.clone()
        },
    ];
    for settings in &bad {
        let err = pseudopotential::run(&ctx, settings).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{settings:?}: {err}");
    }
}

#[test]
fn missing_one_norms_overflowing_counts_and_cancellation_are_named() {
    let ctx = Ctx::new();
    let good = good_settings();
    let err = pseudopotential::run(
        &ctx,
        &Settings {
            lambda_nonlocal: 0.0,
            ..good.clone()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("not compute"), "{err}");
    assert_eq!(
        pseudopotential::qpe_toffolis(20_000, 1e9, 1e-30)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        pseudopotential::run(&cancelled, &good).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn the_widths_berry_et_al_print_do_not_resolve_su_et_al_table_vii() {
    // Berry et al. print the width behind their tables, b = 20 bits for all
    // coherent arithmetic. It is a width of their algorithm, whose tables
    // carry no error budget; handed to Su et al.'s Theorem 4 as n_M = n_R =
    // n_T it does not reproduce Table VII, it fails Eq. (131): the errors
    // ε_M + ε_R + ε_T already exceed chemical accuracy on every row of that
    // table. So the unverified marker of `first_quantized` stands.
    let ctx = Ctx::new();
    for (electrons, momentum_bits) in [(46_u64, 4_u32), (46, 7), (72, 4), (72, 7)] {
        let err = first_quantized::run(
            &ctx,
            &first_quantized::Settings {
                system: System {
                    electrons,
                    nuclear_charge: electrons,
                    volume: 1e5,
                    momentum_bits,
                },
                precision: 0.0016,
                rotation_bits: pseudopotential::DEFAULT_ROTATION_BITS,
                registers: Some(Registers {
                    inequality_bits: pseudopotential::DEFAULT_ARITHMETIC_BITS,
                    position_bits: pseudopotential::DEFAULT_ARITHMETIC_BITS,
                    selection_bits: pseudopotential::DEFAULT_ARITHMETIC_BITS,
                    amplified: true,
                }),
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{err}");
        assert!(err.to_string().contains("Eq. (131)"), "{err}");
    }
}
