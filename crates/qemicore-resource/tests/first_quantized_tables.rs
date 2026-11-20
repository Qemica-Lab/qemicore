//! The first-quantized plane-wave cost model against its source.
//!
//! Su, Berry, Wiebe, Rubin and Babbush, PRX Quantum 2, 040332 (2021),
//! arXiv:2105.12767v3. The paper's one table of totals, Table VII, is **not**
//! reproduced, and the first test below says by how much with both numbers.
//! What *is* held exactly: Theorem 4's step cost and Appendix C's qubit list
//! against a hand evaluation, the lattice sums against brute force over the
//! whole cube, the paper's own statements about them, and the error budget.
//! The second test establishes that the gap is not an unprinted register
//! width. The survey of every cost model's table coverage is in
//! `published_tables.rs`.

use qemicore_common::ctx::Ctx;
use qemicore_resource::first_quantized::{self, Registers, Settings, System};
use qemicore_resource::{Device, QecScheme, SurfaceCode, counts};

/// "Chemical accuracy", the precision of every numerical result in the paper
/// (Section IV A).
const CHEMICAL_ACCURACY: f64 = 0.0016;

fn system(electrons: u64, momentum_bits: u32) -> System {
    System {
        electrons,
        // A neutral all-electron cell: λ_ζ = η.
        nuclear_charge: electrons,
        // Table VII: Ω = 10⁵ a₀³.
        volume: 1e5,
        momentum_bits,
    }
}

fn settings(system: System, registers: Option<Registers>) -> Settings {
    Settings {
        system,
        precision: CHEMICAL_ACCURACY,
        rotation_bits: first_quantized::DEFAULT_ROTATION_BITS,
        registers,
    }
}

/// Table VII, "This work" rows: `(η, n_p, logical qubits, Toffoli count)`.
/// The table prints `N ≈ 2^{12}, 2^{15}, 2^{18}, 2^{21}`, i.e. `n_p = 4..7`;
/// ethylene carbonate has 46 electrons and `LiPF₆` 72.
const TABLE_VII: [(u64, u32, u64, f64); 8] = [
    (46, 4, 1395, 2.5e10),
    (46, 5, 1701, 6.6e10),
    (46, 6, 2021, 1.7e11),
    (46, 7, 2355, 4.2e11),
    (72, 4, 1758, 8.0e10),
    (72, 5, 2150, 2.1e11),
    (72, 6, 2556, 5.1e11),
    (72, 7, 2976, 1.3e12),
];

#[test]
fn table_vii_is_not_reproduced_and_the_deviation_is_held() {
    let ctx = Ctx::new();
    for (electrons, n_p, qubits, toffolis) in TABLE_VII {
        let e = first_quantized::run(&ctx, &settings(system(electrons, n_p), None)).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^50")]
        let (tof, q, printed_q) = (e.toffolis as f64, e.logical_qubits as f64, qubits as f64);
        // NOT two-figure or integer agreement. With Toffoli-minimising widths
        // the Toffoli totals are within 8% of the printed ones …
        assert!(
            (tof / toffolis - 1.0).abs() < 0.08,
            "eta = {electrons}, n_p = {n_p}: {tof:.4e} against printed {toffolis:.1e}"
        );
        // … and the logical qubits are 4–7% ABOVE them on every row. The
        // table's register widths are not printed, and none is tuned here.
        let excess = q / printed_q - 1.0;
        assert!(
            (0.04..0.07).contains(&excess),
            "eta = {electrons}, n_p = {n_p}: {q} qubits against printed {qubits}"
        );
        assert_eq!(e.table_check, first_quantized::TABLE_UNVERIFIED);
        assert!(e.model.contains("UNVERIFIED AGAINST TABLE"));
        assert_eq!(e.toffolis, e.steps * e.toffolis_per_step);
        assert!(
            e.registers.amplified,
            "amplification is cheaper on every row"
        );
    }
    // The first row, pinned with both numbers: printed 1,395 qubits and
    // 2.5e10 Toffolis; this model 1,491 and 2.547e10.
    let e = first_quantized::run(&ctx, &settings(system(46, 4), None)).unwrap();
    assert_eq!(
        e.registers,
        Registers {
            inequality_bits: 27,
            position_bits: 30,
            selection_bits: 31,
            amplified: true
        }
    );
    assert_eq!(
        (e.toffolis_per_step, e.steps, e.logical_qubits),
        (5409, 4_708_948, 1491)
    );
    assert_eq!(e.toffolis, 25_470_699_732);
}

/// Why Table VII does not reproduce: not a register width the paper omits.
///
/// [`first_quantized::run`] without widths returns the Toffoli minimum over
/// every `n_M`, `n_R`, `n_T` up to sixty bits and both choices of `a`. On four
/// rows that minimum is **above** the printed total even after rounding the
/// printed figure up by half its last digit, so no choice of the widths the
/// paper does not print can reach it: the table was computed with something
/// other than Theorem 4 as printed and the stated inputs (`Ω = 10⁵ a₀³`,
/// `ε = 1.6 mHa`, `λ_ζ = η`). A search over `n_M ∈ 20..36`, `n_R, n_T ∈ 24..42`
/// and both `a` (run while writing this test, too slow to keep) also found no
/// widths giving both printed columns on any of the eight rows.
///
/// The paper describes two refinements this module does not implement — the
/// exact `ε_M` of Eq. (135), "about 30% of the bound", and `α ≠ 1`, which
/// removes `ε_T`. Credited generously — two bits off the chosen `n_M` (30%
/// is under two bits), `n_T = 1` and the whole budget given to phase
/// estimation — they bring the two smaller rows within rounding but leave
/// `η = 46, N = 2²¹` (4.36 × 10¹¹ against 4.2) and `η = 72, N = 2¹⁸`
/// (5.17 × 10¹¹ against 5.1) above. So they do not close the table either.
///
/// One more reading is ruled out by the table itself: its `N` column is
/// `2^{3n_p}` (4.1 × 10³ … 2.1 × 10⁶; the ethylene-carbonate row prints
/// 4.2 × 10³), not the `(2^{n_p} − 1)³` plane waves of Eq. (22), which is
/// 3.4 × 10³ at `n_p = 4`. A larger box only raises `λ`, so it cannot lower
/// these totals.
#[test]
fn four_table_vii_rows_are_below_the_theorems_minimum_over_every_width() {
    let ctx = Ctx::new();
    let pi = std::f64::consts::PI;
    // (η, n_p, printed Toffolis, half a unit of the printed last figure).
    for (electrons, n_p, printed, half_unit) in [
        (46, 5, 6.6e10, 0.05e10),
        (46, 6, 1.7e11, 0.05e11),
        (46, 7, 4.2e11, 0.05e11),
        (72, 6, 5.1e11, 0.05e11),
    ] {
        let s = system(electrons, n_p);
        let minimum = first_quantized::run(&ctx, &settings(s, None)).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^50")]
        let least = minimum.toffolis as f64;
        assert!(
            least > printed + half_unit,
            "eta = {electrons}, n_p = {n_p}: minimum {least:.4e} against printed {printed:.1e}"
        );

        // The credited refinements: πλ/(2ε) steps, two bits off n_M, n_T = 1.
        let credited = Registers {
            inequality_bits: minimum.registers.inequality_bits - 2,
            selection_bits: 1,
            ..minimum.registers
        };
        let steps = (pi * minimum.lambda / (2.0 * CHEMICAL_ACCURACY)).ceil();
        #[expect(clippy::cast_precision_loss, reason = "per-step counts below 2^20")]
        let per_step = first_quantized::step_toffolis(&s, &credited, 8).unwrap() as f64;
        let still_above = steps * per_step > printed + half_unit;
        assert_eq!(
            still_above,
            n_p == 7 || electrons == 72,
            "eta = {electrons}, n_p = {n_p}: credited {:.4e} against printed {printed:.1e}",
            steps * per_step
        );
    }
}

#[test]
fn theorem_4_and_appendix_c_match_a_hand_evaluation() {
    // η = λ_ζ = 46, n_p = 4, n_M = 27, n_R = 30, n_T = 31, b_r = 8, a = 3, so
    // n_η = 6 and n_ηζ = ⌈log₂ 138⌉ = 8. Eq. (125), term by term:
    //   2(31 + 32 + 16 − 12)            =  134
    //   14·6 + 64 − 36                  =  112
    //   3[48 + 60 − 7 + 4·27·5]         = 1923
    //   46 + Er(46) = 46 + 14           =   60
    //   2(8 + 16 − 7)                   =   34
    //   12·46·4                         = 2208
    //   5·3 + 2                         =   17
    //   24·4                            =   96
    //   6·4·30                          =  720
    //   18                              =   18
    //   8 + 12 + 24 + 27 + 16           =   87
    //                                     5409
    let registers = Registers {
        inequality_bits: 27,
        position_bits: 30,
        selection_bits: 31,
        amplified: true,
    };
    let s = system(46, 4);
    assert_eq!(
        first_quantized::step_toffolis(&s, &registers, 8).unwrap(),
        5409
    );
    // Without amplification the 1/‖ν‖ preparation is paid once, not thrice.
    let plain = Registers {
        amplified: false,
        ..registers
    };
    assert_eq!(
        first_quantized::step_toffolis(&s, &plain, 8).unwrap(),
        5409 - 2 * 641
    );
    // One more rotation bit: 4 + 8 + 4 in the three terms that carry b_r.
    assert_eq!(
        first_quantized::step_toffolis(&s, &registers, 9).unwrap(),
        5409 + 16
    );

    // Appendix C.1 at the same widths, with ⌈log₂ 4708948⌉ = 23:
    //   1: 552   2: 45   3: max(31, 31) = 31   4, 5: 2   6, 7: 8 + 3 + 3 = 14
    //   8: 17    9: 15 + 4 + 27 + 14 + 9 + 593 + 1 + 2 = 665   10, 11: 4 + 8
    //   12/14/15: max(146, 21) = 146   13, 16: 7                     → 1491
    let e = first_quantized::run(&Ctx::new(), &settings(s, Some(registers))).unwrap();
    assert_eq!(e.logical_qubits, 1491);
    assert_eq!(e.system_qubits, 552);
    assert_eq!(e.plane_waves, 15 * 15 * 15);
    // Table II and Eq. (72) carry 4η − 8 that Eq. (125) does not.
    assert_eq!(e.swap_iteration_toffolis, 4 * 46 - 8);
    assert!(e.model.contains("NOT included"));
}

/// The lattice sums by brute force over every `ν` of the cube, in `f64`.
fn brute_force_sums(n_p: u32, n_m: u32) -> (f64, f64, f64, f64) {
    let reach = (1_i64 << n_p) - 2;
    let m = 2f64.powi(n_m.cast_signed());
    let (mut plain, mut prepared, mut success, mut inverse) = (0.0, 0.0, 0.0, 0.0);
    for x in -reach..=reach {
        for y in -reach..=reach {
            for z in -reach..=reach {
                if (x, y, z) == (0, 0, 0) {
                    continue;
                }
                #[expect(clippy::cast_precision_loss, reason = "components below 2^8")]
                let norm_squared = (x * x + y * y + z * z) as f64;
                let largest = x.abs().max(y.abs()).max(z.abs());
                // Eq. (105): μ = ⌊log₂ max⌋ + 2.
                let mu = largest.ilog2().cast_signed() + 2;
                let ceiling = (m * 4f64.powi(mu - 2) / norm_squared).ceil();
                plain += 1.0 / norm_squared;
                inverse += 1.0 / norm_squared.sqrt();
                // Eq. (123), α = 1.
                prepared += ceiling / (m * 4f64.powi(mu - 2));
                // Eq. (128) with n_μ = n_p + 1.
                success += ceiling / (m * 4f64.powi(mu) * 2f64.powi(n_p.cast_signed() + 2));
            }
        }
    }
    (plain, prepared, success, inverse)
}

#[test]
fn the_lattice_sums_agree_with_brute_force_over_the_whole_cube() {
    let ctx = Ctx::new();
    for n_p in 2..=4 {
        for n_m in [3, 10, 20] {
            let got = first_quantized::lattice_sums(&ctx, n_p, n_m).unwrap();
            let (plain, prepared, success, inverse) = brute_force_sums(n_p, n_m);
            for (name, a, b) in [
                ("lambda_nu", got.lambda_nu, plain),
                ("lambda_nu_prepared", got.lambda_nu_prepared, prepared),
                ("p_nu", got.success_probability, success),
                ("sum 1/|nu|", got.inverse_norm_sum, inverse),
            ] {
                assert!(
                    (a - b).abs() < 1e-11 * b,
                    "{name} at n_p = {n_p}, n_M = {n_m}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn the_papers_own_statements_about_the_sums_hold() {
    let ctx = Ctx::new();
    let mut previous = 0.0;
    for n_p in 3..=7_u32 {
        let sums = first_quantized::lattice_sums(&ctx, n_p, 30).unwrap();
        // "this is a constant around 1/4" (below Eq. (106)) — which is what
        // fixes the reading n_μ = n_p + 1; with 2^{n_p+1} it would be near 1/2.
        // It rises with the cutoff towards the continuum value, the integral
        // of 1/r² over the cube divided by 64: 0.178 at n_p = 3, 0.236 at 7.
        let p = sums.success_probability;
        assert!(p > previous && p < 0.24, "p_nu at n_p = {n_p}: {p}");
        if n_p >= 4 {
            assert!(p > 0.2, "p_nu at n_p = {n_p}: {p}");
        }
        previous = p;
        // The ceiling only rounds weights up, and Eq. (113) bounds by how
        // much: 0 ≤ λ_ν¹ − λ_ν ≤ (4/M)(7·2^{n_p+1} − 9n_p − 11 − 3·2^{−n_p}).
        for n_m in [8_u32, 16, 30] {
            let s = first_quantized::lattice_sums(&ctx, n_p, n_m).unwrap();
            let bound = 4.0 / 2f64.powi(n_m.cast_signed())
                * (7.0 * 2f64.powi(n_p.cast_signed() + 1)
                    - 9.0 * f64::from(n_p)
                    - 11.0
                    - 3.0 * 2f64.powi(-n_p.cast_signed()));
            let excess = s.lambda_nu_prepared - s.lambda_nu;
            assert!(
                excess >= 0.0 && excess <= bound,
                "n_p = {n_p}, n_M = {n_m}: {excess} against {bound}"
            );
            // "computing the actual sum gives a result about 50% of the upper
            // bound" (below Eq. (115)).
            assert!(
                excess > 0.3 * bound && excess < 0.7 * bound,
                "{}",
                excess / bound
            );
        }
    }
}

#[test]
fn the_one_norms_and_the_error_budget_are_what_the_equations_say() {
    let ctx = Ctx::new();
    let registers = Registers {
        inequality_bits: 27,
        position_bits: 30,
        selection_bits: 31,
        amplified: true,
    };
    let s = system(46, 4);
    let e = first_quantized::run(&ctx, &settings(s, Some(registers))).unwrap();
    let pi = std::f64::consts::PI;
    // Eq. (71): λ′_T = 6ηπ² 2^{2(n_p−1)}/Ω^{2/3}.
    let kinetic = 6.0 * 46.0 * pi * pi * 64.0 / 1e5_f64.powf(2.0 / 3.0);
    assert!((e.lambda_kinetic - kinetic).abs() < 1e-9 * kinetic);
    // Eq. (56): λ_U/λ_V = 2λ_ζ/(η − 1).
    assert!((e.lambda_external / e.lambda_electron - 2.0 * 46.0 / 45.0).abs() < 1e-12);
    // Eqs. (126), (129): the amplified branch.
    let amplified = (3.0 * e.sums.success_probability.sqrt().asin())
        .sin()
        .powi(2);
    let lambda = (e.lambda_kinetic + e.lambda_external + e.lambda_electron)
        .max((e.lambda_external + e.lambda_electron / (1.0 - 1.0 / 46.0)) / amplified)
        / e.equal_superposition_success;
    assert!((e.lambda - lambda).abs() < 1e-12 * lambda);
    assert!(e.equal_superposition_success > 0.999 && e.equal_superposition_success <= 1.0);
    // Eq. (131) as an equality, Eq. (134), and Eq. (C1).
    let rest = e.errors.preparation + e.errors.position + e.errors.selection;
    let total = (e.errors.phase_estimation.powi(2) + rest * rest).sqrt();
    assert!((total - CHEMICAL_ACCURACY).abs() < 1e-15);
    assert!((e.errors.selection - pi * e.lambda / 2f64.powi(31)).abs() < 1e-18);
    #[expect(clippy::cast_precision_loss, reason = "steps below 2^40")]
    let steps = e.steps as f64;
    assert!((steps - (pi * e.lambda / (2.0 * e.errors.phase_estimation)).ceil()).abs() < 0.5);

    // Dimensions: doubling the cell edge (Ω → 8Ω) at fixed widths divides the
    // kinetic one-norm by four and the two Coulomb ones by two.
    let big = System { volume: 8e5, ..s };
    let b = first_quantized::run(&ctx, &settings(big, Some(registers))).unwrap();
    assert!((b.lambda_kinetic * 4.0 - e.lambda_kinetic).abs() < 1e-9 * e.lambda_kinetic);
    assert!((b.lambda_external * 2.0 - e.lambda_external).abs() < 1e-9 * e.lambda_external);
    assert!((b.lambda_electron * 2.0 - e.lambda_electron).abs() < 1e-9 * e.lambda_electron);
}

#[test]
fn costs_grow_with_electrons_and_cutoff_and_the_search_is_a_minimum() {
    let ctx = Ctx::new();
    let run = |eta, n_p| first_quantized::run(&ctx, &settings(system(eta, n_p), None)).unwrap();
    let base = run(20, 3);
    for other in [run(40, 3), run(20, 4), run(20, 5)] {
        assert!(other.lambda > base.lambda);
        assert!(other.toffolis > base.toffolis);
        assert!(other.logical_qubits > base.logical_qubits);
    }
    // The system register is 3ηn_p: linear in the electrons, logarithmic in N.
    assert_eq!(
        (run(20, 5).system_qubits, run(40, 5).system_qubits),
        (300, 600)
    );
    // A tighter precision needs more steps of a costlier walk.
    let tight = first_quantized::run(
        &ctx,
        &Settings {
            precision: 1e-5,
            ..settings(system(20, 3), None)
        },
    )
    .unwrap();
    assert!(tight.steps > 100 * base.steps && tight.toffolis_per_step >= base.toffolis_per_step);

    // The chosen widths are a minimum: handing them back reproduces the
    // estimate, and no neighbour that meets the budget is cheaper.
    let chosen = base.registers;
    let again = first_quantized::run(&ctx, &settings(system(20, 3), Some(chosen))).unwrap();
    assert_eq!(again.toffolis, base.toffolis);
    assert_eq!(again.logical_qubits, base.logical_qubits);
    for (d_m, d_r, d_t) in [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ] {
        let neighbour = Registers {
            inequality_bits: chosen.inequality_bits.strict_add_signed(d_m),
            position_bits: chosen.position_bits.strict_add_signed(d_r),
            selection_bits: chosen.selection_bits.strict_add_signed(d_t),
            ..chosen
        };
        match first_quantized::run(&ctx, &settings(system(20, 3), Some(neighbour))) {
            Ok(e) => assert!(e.toffolis >= base.toffolis, "{neighbour:?}"),
            Err(err) => assert_eq!(err.code(), "INVALID_INPUT", "{neighbour:?}"),
        }
    }
}

#[test]
fn the_estimate_feeds_the_existing_physical_layer_unchanged() {
    let ctx = Ctx::new();
    let e = first_quantized::run(&ctx, &settings(system(46, 4), None)).unwrap();
    let cost = e.cost();
    assert_eq!(cost.encoding, "first-quantized-plane-wave");
    assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
    let info = counts::analyze(cost.toffolis, cost.logical_qubits, e.system_qubits).unwrap();
    assert_eq!(info.ancilla_qubits, 1491 - 552);
    #[expect(clippy::cast_precision_loss, reason = "totals below 2^40")]
    let physical = SurfaceCode::default().physical(
        Device::default(),
        cost.logical_qubits,
        cost.toffolis as f64,
        0.01,
    );
    assert!(physical.distance >= 3 && physical.data_qubits > cost.logical_qubits);
}

#[test]
fn inputs_outside_the_theorems_domain_are_refused() {
    let ctx = Ctx::new();
    let ok = system(20, 3);
    for bad in [
        System { electrons: 1, ..ok },
        // The U = 0 electron gas is plotted in the paper, not given as a formula.
        System {
            nuclear_charge: 0,
            ..ok
        },
        System { volume: 0.0, ..ok },
        System {
            volume: f64::INFINITY,
            ..ok
        },
        System {
            momentum_bits: 1,
            ..ok
        },
        System {
            momentum_bits: first_quantized::MAX_MOMENTUM_BITS + 1,
            ..ok
        },
    ] {
        let err = first_quantized::run(&ctx, &settings(bad, None)).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{bad:?}: {err}");
    }
    let err = first_quantized::run(
        &ctx,
        &settings(
            System {
                nuclear_charge: 0,
                ..ok
            },
            None,
        ),
    )
    .unwrap_err();
    assert!(err.to_string().contains("U = 0"), "{err}");

    let fine = Registers {
        inequality_bits: 25,
        position_bits: 30,
        selection_bits: 30,
        amplified: true,
    };
    for bad in [
        // Eq. (97): 6 n_p n_R is the n_R > n_p case.
        Registers {
            position_bits: 3,
            ..fine
        },
        Registers {
            inequality_bits: 0,
            ..fine
        },
        Registers {
            selection_bits: first_quantized::MAX_REGISTER_BITS + 1,
            ..fine
        },
        // Too coarse: ε_M alone exceeds chemical accuracy, Eq. (131).
        Registers {
            inequality_bits: 5,
            ..fine
        },
    ] {
        let err = first_quantized::run(&ctx, &settings(ok, Some(bad))).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{bad:?}: {err}");
    }
    for precision in [0.0, -1.0, f64::NAN] {
        let err = first_quantized::run(
            &ctx,
            &Settings {
                precision,
                ..settings(ok, None)
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT");
    }
    // No width up to sixty bits reaches this precision: refused, not clamped.
    let err = first_quantized::run(
        &ctx,
        &Settings {
            precision: 1e-30,
            ..settings(ok, None)
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "UNSUPPORTED");
    assert_eq!(
        first_quantized::lattice_sums(&ctx, 9, 20)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        first_quantized::lattice_sums(&ctx, 4, 61)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn cancellation_and_the_memory_budget_are_honoured() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = first_quantized::run(&cancelled, &settings(system(20, 4), None)).unwrap_err();
    assert_eq!(err.code(), "CANCELLED");
    // The shell table at n_p = 8 is a little over two megabytes.
    let starved = Ctx::new().with_memory_limit(1 << 20);
    let err = first_quantized::run(&starved, &settings(system(20, 8), None)).unwrap_err();
    assert_eq!(err.code(), "MEM_EXCEEDED");
}

#[test]
fn estimates_are_deterministic() {
    let ctx = Ctx::new();
    let s = settings(system(46, 5), None);
    let (a, b) = (
        first_quantized::run(&ctx, &s).unwrap(),
        first_quantized::run(&ctx, &s).unwrap(),
    );
    assert_eq!(a, b);
    assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
}
