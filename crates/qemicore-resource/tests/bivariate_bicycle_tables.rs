//! The bivariate bicycle scheme against Bravyi *et al.* (2024).
//!
//! Source: S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall and
//! T. J. Yoder, "High-threshold and low-overhead fault-tolerant quantum
//! memory", Nature 627, 778–782 (2024), read in its arXiv v2 LaTeX source
//! (arXiv:2308.07915v2): Table 1 (`table:codes_intro`), Table 3
//! (`table:codes`) and the supplement's Table 4 (`table:fit`). Every expected
//! value below is printed in one of those tables or in the main text; none is
//! read off a plot.
//!
//! | quantity | printed where | status |
//! |---|---|---|
//! | `k` from `ℓ, m, A, B` (GF(2) rank) | Table 3, five codes | reproduced |
//! | net encoding rate `r = k/2n`, rounded down to an inverse integer | Tables 1 and 3, five codes | reproduced |
//! | `2n` physical qubits | main text: 288 (gross), 576 (`[[288,12,18]]`) | reproduced |
//! | `p_L(10⁻⁴)` from the Table 4 fit | Table 1, five codes, one figure | reproduced |
//! | `p_L(10⁻³)` from the Table 4 fit | Table 1, five codes, one figure | 3 of 5; `[[72,12,6]]` and `[[90,8,10]]` not reproduced |
//! | pseudo-threshold `p0`, `p_L(p0) = k·p0` | Table 1, two figures | 2 of 5; gross within one unit of the last figure |
//!
//! The `10⁻³` column is the simulated one ("computed numerically for
//! `p ≥ 10⁻³` and extrapolated to lower error rates", Table 1 caption), and
//! the fit was made with error bars of about `p_L/10`, so a fit that misses a
//! simulated point by a factor 1.2–1.3 is the fit's own residual, not a
//! transcription slip: the same constants reproduce the extrapolated column
//! exactly. The pseudo-thresholds are likewise read from the data and differ
//! from the fit's root on the two small codes.

use qemicore_resource::qec::bivariate_bicycle::{
    BB_72, BB_90, BB_108, BB_288, BivariateBicycle, CODES, GROSS, cheapest_memory, encoded_qubits,
};
use qemicore_resource::{Device, QecScheme};

fn fit(code: qemicore_resource::qec::bivariate_bicycle::Code, p: f64) -> f64 {
    BivariateBicycle { code }
        .logical_error_per_cycle(p)
        .expect("below the pseudo-threshold")
}

/// One significant figure, as Table 1 prints its error rates.
fn one_figure(x: f64) -> String {
    format!("{x:.0e}")
}

/// Table 3: the polynomials encode the printed number of logical qubits.
#[test]
fn table_3_polynomials_encode_the_printed_k() {
    for code in CODES {
        assert_eq!(code.n, 2 * code.l * code.m, "{}", code.label);
        assert_eq!(encoded_qubits(&code), code.k, "{}", code.label);
    }
}

/// Tables 1 and 3: `r = k/2n`, rounded down to the nearest inverse integer.
#[test]
fn net_encoding_rates_are_the_printed_ones() {
    let printed = [12, 23, 27, 24, 48];
    for (code, inverse) in CODES.iter().zip(printed) {
        // Rounding k/2n down to 1/q means q = ceil(2n/k).
        assert_eq!((2 * code.n).div_ceil(code.k), inverse, "{}", code.label);
    }
}

/// Main text: 288 physical qubits encode 12 logical qubits in the gross
/// code, 576 in the distance-18 code.
#[test]
fn the_physical_qubit_counts_in_the_text_are_reproduced() {
    let device = Device::default();
    for (code, qubits) in [(GROSS, 288), (BB_288, 576)] {
        let memory = BivariateBicycle { code }
            .memory(device, 12, 1.0, 0.5)
            .unwrap()
            .unwrap();
        assert_eq!((memory.blocks, memory.physical_qubits), (1, qubits));
    }
}

/// Table 1, `p_L(0.0001)`: 7e-8, 4e-10, 1e-10, 8e-13, 1e-22.
#[test]
fn the_extrapolated_column_is_reproduced_for_every_code() {
    let printed = ["7e-8", "4e-10", "1e-10", "8e-13", "1e-22"];
    for (code, expected) in CODES.iter().zip(printed) {
        assert_eq!(one_figure(fit(*code, 1e-4)), expected, "{}", code.label);
    }
}

/// Table 1, `p_L(0.001)`: 7e-5, 5e-6, 3e-6, 2e-7, 2e-12 — reproduced for the
/// three larger codes. On the two smaller ones the fit gives 9.3e-5 against
/// 7e-5 and 5.9e-6 against 5e-6; both gaps are pinned so a changed constant
/// cannot pass for a closed one. The main text also quotes 2e-7 (gross) and
/// 2e-12 (`[[288,12,18]]`) at this noise.
#[test]
fn the_simulated_column_is_reproduced_for_three_codes_and_the_gap_is_pinned() {
    for (code, expected) in [(BB_108, "3e-6"), (GROSS, "2e-7"), (BB_288, "2e-12")] {
        assert_eq!(one_figure(fit(code, 1e-3)), expected, "{}", code.label);
    }
    let small = fit(BB_72, 1e-3);
    assert_eq!(format!("{small:.1e}"), "9.3e-5");
    assert!((small / 7e-5 - 1.33).abs() < 0.01, "{small:e}");
    let ninety = fit(BB_90, 1e-3);
    assert_eq!(format!("{ninety:.1e}"), "5.9e-6");
    assert!((ninety / 5e-6 - 1.18).abs() < 0.01, "{ninety:e}");
}

/// The root of `p_L(p) = k·p` in `[10⁻³, p0)`, by bisection on the fit.
fn break_even(code: qemicore_resource::qec::bivariate_bicycle::Code, hi: f64) -> f64 {
    let gap = |p: f64| {
        BivariateBicycle { code }
            .logical_error_per_cycle(p)
            .unwrap()
            - f64::from(code.k) * p
    };
    let (mut lo, mut hi) = (1e-3, hi);
    assert!(gap(lo) < 0.0 && gap(hi) > 0.0, "{}", code.label);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if gap(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Table 1, pseudo-thresholds 0.0048, 0.0053, 0.0058, 0.0065, 0.0069: the
/// fit's break-even reproduces 0.0058 and 0.0069, gives 0.0064 for the gross
/// code, and 0.0060 and 0.0056 for the two small codes. The fit is evaluated
/// up to just below the printed value it is compared with, since the scheme
/// refuses it at and above.
#[test]
fn pseudo_thresholds_two_reproduced_one_within_a_digit_two_not() {
    let root = |code: qemicore_resource::qec::bivariate_bicycle::Code| {
        // Search under a scratch copy whose ceiling is above the root.
        let open = qemicore_resource::qec::bivariate_bicycle::Code {
            pseudo_threshold: 0.0080,
            ..code
        };
        format!("{:.4}", break_even(open, 0.0079))
    };
    assert_eq!(root(BB_108), "0.0058");
    assert_eq!(root(BB_288), "0.0069");
    assert_eq!(root(GROSS), "0.0064");
    assert_eq!(root(BB_72), "0.0060");
    assert_eq!(root(BB_90), "0.0056");
}

/// The cheapest code for a memory moves to longer codes as the target
/// tightens, and none meets an impossible one.
#[test]
fn the_cheapest_memory_chooses_among_the_table() {
    let device = Device::default();
    // Twelve logical qubits for 10⁶ cycles at a 1% target: the gross code at
    // 2.4e-7 per cycle gives 0.24, too much; the distance-18 code meets it.
    let memory = cheapest_memory(device, 12, 1e6, 0.01).unwrap().unwrap();
    assert_eq!(memory.code, "[[288,12,18]]");
    // A loose target: the [[72,12,6]] block, 144 qubits, suffices for 10 cycles.
    let memory = cheapest_memory(device, 12, 10.0, 0.01).unwrap().unwrap();
    assert_eq!((memory.code, memory.physical_qubits), ("[[72,12,6]]", 144));
    assert!(cheapest_memory(device, 12, 1e30, 1e-6).unwrap().is_none());
    // Every scheme states its fit and source and refuses logical operations.
    for code in CODES {
        let scheme = BivariateBicycle { code };
        assert!(scheme.relations().source.contains("2308.07915"));
        assert!(scheme.logical_operations().is_err());
    }
}
