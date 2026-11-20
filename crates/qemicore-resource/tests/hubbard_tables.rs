//! Hubbard-model cost models against their sources' printed tables.
//!
//! # Survey
//!
//! The survey of every cost model in `qemicore-resource` and the published
//! table each is held to — with its status, reproduced or not and why — moved
//! to `tests/published_tables.rs`, beside the surface-code and factory checks.
//!
//! # Rounding rule
//!
//! Campbell and Babbush *et al.* print two significant figures. A value here
//! "reproduces" a printed one when it rounds to the same two figures; where
//! that is not the claim, the tolerance and its reason are beside the
//! assertion.

use qemicore_common::ctx::Ctx;
use qemicore_ops::fock::{evolve_exact, evolve_trotter};
use qemicore_ops::{Complex, PauliSum, complex::distance, jordan_wigner};
use qemicore_resource::dynamics::{self, Order};
use qemicore_resource::encoding::BlockEncoding;
use qemicore_resource::hubbard::qubitization::{self, HubbardQubitization};
use qemicore_resource::hubbard::trotter::{self, Scheme, Settings};
use qemicore_resource::hubbard::{self, Lattice};
use qemicore_resource::{Device, QecScheme, SurfaceCode, counts};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// `x` to two significant figures, as the sources print it.
fn two_figures(x: f64) -> String {
    format!("{x:.1e}")
}

fn lattice(side: usize, u: f64) -> Lattice {
    Lattice {
        side,
        hopping: 1.0,
        interaction: u,
    }
}

fn settings(side: usize, u: f64, scheme: Scheme, precision: f64, hwp_ancillas: u64) -> Settings {
    Settings {
        lattice: lattice(side, u),
        scheme,
        precision,
        synthesis_fraction: trotter::DEFAULT_SYNTHESIS_FRACTION,
        hwp_ancillas,
    }
}

// ---- independent dense free-fermion machinery --------------------------------

/// Hopping matrices of the periodic `L × L` lattice built edge by edge in real
/// space: all edges, the pink plaquette class, the gold class.
fn real_space(side: usize) -> (Matrix<f64>, Matrix<f64>, Matrix<f64>) {
    let n = side * side;
    let index = |x: usize, y: usize| (x % side) * side + (y % side);
    let (mut all, mut pink, mut gold) = (
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    );
    for x in 0..side {
        for y in 0..side {
            for (dx, dy) in [(1, 0), (0, 1)] {
                let (i, j) = (index(x, y), index(x + dx, y + dy));
                // A horizontal edge starting at even x, or a vertical one at
                // even y, lies on a plaquette with an (even, even) corner.
                let is_pink = if dx == 1 { x % 2 == 0 } else { y % 2 == 0 };
                for m in [&mut all, if is_pink { &mut pink } else { &mut gold }] {
                    m.set(i, j, m.get(i, j) + 1.0);
                    m.set(j, i, m.get(j, i) + 1.0);
                }
            }
        }
    }
    (all, pink, gold)
}

fn commutator(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    a.matmul(b)
        .unwrap()
        .axpy(-1.0, &b.matmul(a).unwrap())
        .unwrap()
}

/// Schatten one-norm: the sum of singular values, from the eigenvalues of `MᵀM`.
fn schatten_one(ctx: &Ctx, m: &Matrix<f64>) -> f64 {
    let gram = m.transpose().matmul(m).unwrap();
    let n = gram.rows();
    let mut symmetric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            symmetric.set(i, j, 0.5 * (gram.get(i, j) + gram.get(j, i)));
        }
    }
    let (eigenvalues, _) = eigh(ctx, &symmetric).unwrap();
    eigenvalues.iter().map(|e| e.max(0.0).sqrt()).sum()
}

/// The star of site `i`: its row and column of the hopping matrix.
fn star(r: &Matrix<f64>, i: usize) -> Matrix<f64> {
    let n = r.rows();
    let mut s = Matrix::zeros(n, n);
    for j in 0..n {
        s.set(i, j, r.get(i, j));
        s.set(j, i, r.get(j, i));
    }
    s
}

// ---- Campbell 2022, arXiv:2012.09238v4 ------------------------------------

/// Table III, row one: `‖H_h‖/τ` for `L = 4, 6, …, 32`.
const TABLE_III_HOPPING: [f64; 15] = [
    24.0, 56.0, 100.0, 160.0, 230.0, 320.0, 410.0, 520.0, 650.0, 780.0, 930.0, 1100.0, 1300.0,
    1500.0, 1700.0,
];

/// Table III, row two, as printed: `‖[[H_h^p, H_h^g], H_h^p]‖/τ³`.
const TABLE_III_NESTED_PRINTED: [f64; 15] = [
    0.0, 110.0, 190.0, 300.0, 440.0, 630.0, 810.0, 100.0, 130.0, 160.0, 180.0, 220.0, 250.0, 290.0,
    330.0,
];

#[test]
fn campbell_table_iii_free_fermion_norms_are_reproduced() {
    let ctx = Ctx::new();
    for (k, side) in (4..=32).step_by(2).enumerate() {
        let hopping = hubbard::hopping_norm(side).unwrap();
        assert_eq!(
            two_figures(hopping),
            two_figures(TABLE_III_HOPPING[k]),
            "hopping norm at L = {side}: {hopping}"
        );
        let nested = hubbard::plaquette_commutator_norm(&ctx, side).unwrap();
        // The caption's own bound: "across this range the values are upper
        // bounded by (10/3) L² τ³" (below Eq. (D10)).
        #[expect(clippy::cast_precision_loss, reason = "side is at most 32")]
        let bound = 10.0 / 3.0 * (side * side) as f64;
        assert!(nested <= bound, "L = {side}: {nested} > {bound}");
        let printed = TABLE_III_NESTED_PRINTED[k];
        match side {
            4 => assert!(nested.abs() < 1e-9, "L = 4 is printed as 0; got {nested}"),
            // Printed as 300; the definition gives 318.7, which is 3.2e2. The
            // one entry of thirty that does not reproduce to two figures, held
            // here to the 7% it is off by and reported, not fitted.
            10 => {
                assert_eq!(two_figures(nested), "3.2e2");
                assert!((nested - printed).abs() / printed < 0.07);
            }
            // From L = 18 the row is printed a factor of ten low (100, 130, …
            // where the caption's bound and the trend give 1000, 1300, …).
            18.. => assert_eq!(
                two_figures(nested),
                two_figures(10.0 * printed),
                "L = {side}"
            ),
            _ => assert_eq!(two_figures(nested), two_figures(printed), "L = {side}"),
        }
    }
}

#[test]
fn the_bloch_sum_agrees_with_real_space_matrices_built_edge_by_edge() {
    let ctx = Ctx::new();
    for side in [4, 6, 8] {
        let (all, pink, gold) = real_space(side);
        // Every edge is in exactly one colour class and every site meets two
        // edges of each (Campbell Fig. 1).
        assert!(
            all.axpy(-1.0, &pink)
                .unwrap()
                .axpy(-1.0, &gold)
                .unwrap()
                .max_abs()
                < 1e-15
        );
        let dense_hopping = schatten_one(&ctx, &all);
        let dense_nested = schatten_one(&ctx, &commutator(&commutator(&pink, &gold), &gold));
        let hopping = hubbard::hopping_norm(side).unwrap();
        let nested = hubbard::plaquette_commutator_norm(&ctx, side).unwrap();
        assert!(
            (hopping - dense_hopping).abs() < 1e-8 * hopping,
            "L = {side}: {hopping} vs {dense_hopping}"
        );
        assert!(
            (nested - dense_nested).abs() < 1e-7 * dense_hopping,
            "L = {side}: {nested} vs {dense_nested}"
        );
        // "By symmetry between the pink and gold sets, both commutators have
        // the same norm" (above Eq. (D8)).
        let other = schatten_one(&ctx, &commutator(&commutator(&pink, &gold), &pink));
        assert!((other - dense_nested).abs() < 1e-7 * dense_hopping);
    }
}

#[test]
fn the_star_norms_behind_the_split_operator_bound_are_four_and_four_root_five() {
    // Corollary 1, Eqs. (C30)–(C31): ‖T_i‖ = 4τ and ‖[T_i, H_h]‖ = 4√5 τ², the
    // two constants Eqs. (9)–(10) are built from, recomputed from matrices.
    let ctx = Ctx::new();
    for side in [5, 6] {
        let (all, _, _) = real_space(side);
        let s = star(&all, 0);
        assert!((schatten_one(&ctx, &s) - 4.0).abs() < 1e-8);
        let c = schatten_one(&ctx, &commutator(&s, &all));
        assert!((c - 4.0 * 5f64.sqrt()).abs() < 1e-7, "L = {side}: {c}");
    }
}

#[test]
fn campbell_table_i_is_reproduced_for_all_three_schemes() {
    let ctx = Ctx::new();
    // (L, W, N_T, N_R) at u/τ = 4, as printed.
    let so_ffft = [
        (4, "1.4e3", "2.6e2", "6.8e1"),
        (8, "5.5e3", "1.7e3", "2.9e2"),
        (16, "2.2e4", "1.0e4", "1.2e3"),
    ];
    let so_ffft_plus = [
        (4, "8.7e1", "2.6e2", "3.6e1"),
        (8, "3.5e2", "1.7e3", "1.6e2"),
        (16, "1.4e3", "1.0e4", "7.1e2"),
    ];
    let plaq = [
        (4, "1.3e2", "1.9e2", "6.4e1"),
        (6, "3.0e2", "4.3e2", "1.4e2"),
        (8, "5.3e2", "7.7e2", "2.6e2"),
        (12, "1.2e3", "1.7e3", "5.8e2"),
        (16, "2.1e3", "3.1e3", "1.0e3"),
    ];
    for (scheme, rows) in [
        (Scheme::SplitOperatorFfft, &so_ffft[..]),
        (Scheme::SplitOperatorFfftPlus, &so_ffft_plus[..]),
        (Scheme::Plaquette, &plaq[..]),
    ] {
        for &(side, w, n_t, n_r) in rows {
            let constant = trotter::error_constant(&ctx, &lattice(side, 4.0), scheme).unwrap();
            let step = trotter::step_counts(scheme, side, 0).unwrap();
            assert_eq!(two_figures(constant.value), w, "{scheme:?} W at L = {side}");
            // Table I counts T gates only, Toffolis converted at four each
            // ("If we convert each Toffoli gate into 4 T gates", above
            // Eq. (E17)); only the 16-qubit FFFT has any.
            #[expect(clippy::cast_precision_loss, reason = "counts below 2^20")]
            let t = (step.t_gates + 4 * step.toffolis) as f64;
            assert_eq!(two_figures(t), n_t, "{scheme:?} N_T at L = {side}");
            #[expect(clippy::cast_precision_loss, reason = "counts below 2^20")]
            let r = step.rotations as f64;
            assert_eq!(two_figures(r), n_r, "{scheme:?} N_R at L = {side}");
        }
    }
    // The closed forms behind the plaquette row, exactly.
    for side in [4_usize, 6, 8, 12, 16, 30] {
        let step = trotter::step_counts(Scheme::Plaquette, side, 0).unwrap();
        let sites = (side * side) as u64;
        assert_eq!(
            (step.toffolis, step.t_gates, step.rotations),
            (0, 12 * sites, 4 * sites)
        );
    }
}

/// Table II: `(L, N_Q, N_TOF, N_T)` at `u/τ = 4`, then at `u/τ = 8`.
const TABLE_II: [[(usize, u64, f64, f64); 13]; 2] = [
    [
        (8, 162, 1.8e5, 1.7e6),
        (10, 252, 1.8e5, 1.3e6),
        (12, 362, 1.9e5, 1.2e6),
        (14, 492, 1.9e5, 1.0e6),
        (16, 642, 1.9e5, 9.5e5),
        (18, 812, 1.9e5, 9.0e5),
        (20, 1002, 2.0e5, 8.4e5),
        (22, 1212, 1.9e5, 8.9e5),
        (24, 1442, 1.9e5, 8.5e5),
        (26, 1692, 1.9e5, 8.8e5),
        (28, 1962, 2.0e5, 8.5e5),
        (30, 2252, 2.0e5, 8.7e5),
        (32, 2562, 2.0e5, 8.7e5),
    ],
    [
        (8, 162, 4.3e5, 4.1e6),
        (10, 252, 4.4e5, 3.3e6),
        (12, 362, 4.6e5, 2.9e6),
        (14, 492, 4.6e5, 2.5e6),
        (16, 642, 4.6e5, 2.3e6),
        (18, 812, 4.6e5, 2.2e6),
        (20, 1002, 4.7e5, 2.0e6),
        (22, 1212, 4.6e5, 2.2e6),
        (24, 1442, 4.7e5, 2.1e6),
        (26, 1692, 4.6e5, 2.1e6),
        (28, 1962, 4.6e5, 2.1e6),
        (30, 2252, 4.7e5, 2.1e6),
        (32, 2562, 4.7e5, 2.1e6),
    ],
];

#[test]
fn campbell_table_ii_qubits_are_exact_and_totals_sit_inside_the_stated_band() {
    let ctx = Ctx::new();
    // Half a percent of the ground-state energy: ε = 0.0051 L² at u/τ = 4
    // (Campbell Fig. 2 caption). At u/τ = 8 Campbell cites Kivlichan et al.,
    // whose App. H takes 0.74 per site, so 0.0037 L².
    for (rows, u, per_site) in [(&TABLE_II[0], 4.0, 0.0051), (&TABLE_II[1], 8.0, 0.0037)] {
        for &(side, n_q, n_tof, n_t) in rows {
            let sites = (side * side) as u64;
            #[expect(clippy::cast_precision_loss, reason = "L^2 is at most 1024")]
            let precision = per_site * sites as f64;
            let e = trotter::run(
                &ctx,
                &settings(side, u, Scheme::Plaquette, precision, sites / 2),
            )
            .unwrap();
            // N_Q = 2L² + α + 2 with α = L²/2: exact on all 26 rows.
            assert_eq!(e.logical_qubits, n_q, "N_Q at L = {side}, u = {u}");
            // The batch the stated condition allows: m = L²/2.
            assert_eq!(e.step.batch, sites / 2);
            assert_eq!(e.toffolis, e.steps * e.step.toffolis);
            // NOT two-figure agreement. The table's batch size is unstated;
            // at m = L²/2 the Toffoli totals are within 8% on every row.
            #[expect(clippy::cast_precision_loss, reason = "totals below 2^40")]
            let (tof, t) = (e.toffolis as f64, e.t_gates as f64);
            assert!(
                (tof / n_tof - 1.0).abs() < 0.08,
                "L = {side}, u = {u}: Toffolis {tof:.4e} against printed {n_tof:.1e}"
            );
            // T totals: within 9% up to L = 20. From L = 22 the printed totals
            // stop falling with L and this model's are 7–18% below them.
            let deviation = t / n_t - 1.0;
            if side <= 20 {
                assert!(
                    deviation.abs() < 0.09,
                    "L = {side}, u = {u}: T gates {t:.4e} against printed {n_t:.1e}"
                );
            } else {
                assert!(
                    (-0.19..-0.07).contains(&deviation),
                    "L = {side}, u = {u}: T gates {t:.4e} against printed {n_t:.1e}"
                );
            }
            assert_eq!(e.table_check, trotter::TOTALS_UNVERIFIED);
            assert!(e.model.contains("UNVERIFIED AGAINST TABLE"));
        }
    }
}

#[test]
fn the_documented_discrepancy_rows_carry_both_numbers() {
    // The largest Toffoli discrepancy of Table II, pinned so that a change in
    // either direction is seen: L = 8, u/τ = 4 prints 1.8e5 Toffolis and
    // 1.7e6 T gates; this model, at m = 32, gives 1.9e5 and 1.8e6.
    let ctx = Ctx::new();
    let e = trotter::run(
        &ctx,
        &settings(8, 4.0, Scheme::Plaquette, 0.0051 * 64.0, 32),
    )
    .unwrap();
    assert_eq!((e.step.batch, e.step.ancillas_used), (32, 31));
    assert_eq!(
        (e.step.toffolis, e.step.t_gates, e.step.rotations),
        (248, 768, 48)
    );
    assert_eq!(e.steps, 777);
    assert_eq!(e.toffolis, 777 * 248);
    #[expect(clippy::cast_precision_loss, reason = "totals below 2^32")]
    let (tof, t) = (e.toffolis as f64, e.t_gates as f64);
    assert_eq!(two_figures(tof), "1.9e5");
    assert_eq!(two_figures(t), "1.8e6");
    // Campbell's Fig. 2 measure, N_TOF + N_T/2.
    assert_eq!(e.catalysed_toffolis, e.toffolis + e.t_gates.div_ceil(2));
}

#[test]
fn kivlichan_table_6_is_served_only_where_it_has_a_row() {
    // arXiv:1902.10673v4, Table 6: W_SO at τ = 1.
    for (side, u, w) in [
        (4, 4.0, 1.4e3),
        (8, 4.0, 5.5e3),
        (10, 4.0, 8.5e3),
        (16, 4.0, 2.2e4),
        (4, 8.0, 4.1e3),
        (16, 8.0, 6.6e4),
    ] {
        let got = trotter::kivlichan_error_norm(&lattice(side, u)).unwrap();
        assert!((got - w).abs() < 1e-9 * w);
    }
    // W is an energy cubed: the same u/τ at τ = 2 is eight times larger.
    let scaled = trotter::kivlichan_error_norm(&Lattice {
        side: 8,
        hopping: 2.0,
        interaction: 8.0,
    })
    .unwrap();
    assert!((scaled - 8.0 * 5.5e3).abs() < 1e-6);
    for (side, u) in [(17, 4.0), (8, 6.0), (20, 8.0)] {
        let err = trotter::kivlichan_error_norm(&lattice(side, u)).unwrap_err();
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("Kivlichan"), "{err}");
    }
    // Campbell's analytic bound is the tighter one at every tabulated size:
    // "we find that our bounds are about 16 times better" (below Thm. 1).
    for side in [4, 8, 16] {
        let (so1, so2, _) = trotter::split_operator_bounds(&lattice(side, 4.0)).unwrap();
        let ratio = trotter::kivlichan_error_norm(&lattice(side, 4.0)).unwrap() / so1.min(so2);
        assert!((15.0..17.0).contains(&ratio), "L = {side}: {ratio}");
    }
}

// ---- Babbush et al. 2018, arXiv:1805.03662v2 ------------------------------

#[test]
fn babbush_tables_iv_and_vi_are_reproduced_where_the_source_is_consistent() {
    // u/t = 4 and ΔE = t/100 (Table IV caption), so λ = 4Nt.
    // (L, N, walk queries [Table VI], T count, ancillae, total logical [Table IV])
    let rows = [
        (6, 72_u64, "1.3e5", "9.3e7", 33_u64, 105_u64),
        (8, 128, "2.3e5", "2.9e8", 33, 161),
        (10, 200, "3.6e5", "7.1e8", 36, 236),
        (20, 800, "1.4e6", "1.2e10", 42, 842),
    ];
    for (side, n, queries, t_count, ancillae, total) in rows {
        let model = HubbardQubitization {
            lattice: lattice(side, 4.0),
        };
        let d = model.details(0.01).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "N is at most 800")]
        let n_f = n as f64;
        assert!((d.lambda - 4.0 * n_f).abs() < 1e-9, "lambda = 4Nt");
        #[expect(clippy::cast_precision_loss, reason = "counts below 2^40")]
        let (q, t) = (d.queries as f64, d.t_gates as f64);
        // Table VI, "W Queries": all four rows to two figures.
        assert_eq!(two_figures(q), queries, "queries at N = {n}");
        // Table IV, "T Count". Eq. (63) is 40√2 π·100 N² = 17771.5 N², printed
        // as "< 1.8e4 N²". Every row is below that bound and within the 1.3%
        // by which the constant was rounded up.
        let bound = 1.8e4 * n_f * n_f;
        assert!(t <= bound && t > 0.987 * bound, "N = {n}: {t:.4e}");
        match side {
            8 | 10 => assert_eq!(two_figures(t), t_count, "T count at N = {n}"),
            // Printed from the rounded constant: 9.3e7 and 1.2e10 against
            // 9.2e7 and 1.1e10 from the unrounded one. Both numbers held.
            6 => {
                assert_eq!(two_figures(t), "9.2e7");
                assert_eq!(two_figures(bound), t_count);
            }
            _ => {
                assert_eq!(two_figures(t), "1.1e10");
                assert_eq!(two_figures(bound), t_count);
            }
        }
        // Table IV's ancilla column follows Eq. (64), 12 + 3⌈log₂N⌉, and so
        // does its total. Eq. (62) with Eq. (24) gives m + 3⌈log₂N⌉ with
        // m = ⌈log₂(√2 πλ/(2ΔE))⌉ = 16, 17, 18, 20: more by m − 12. NOT
        // reproduced; the difference is held so it cannot drift silently.
        let index_bits = u64::from(64 - (n - 1).leading_zeros());
        assert_eq!(ancillae, 12 + 3 * index_bits);
        assert_eq!(total, n + ancillae);
        assert_eq!(d.logical_ancillas, u64::from(d.phase_bits) + 3 * index_bits);
        assert_eq!(d.logical_ancillas - ancillae, u64::from(d.phase_bits) - 12);
        assert!(1_u64 << d.phase_bits <= d.queries, "2^m is below the bound");

        let cost = model.cost(&model.inputs(0.01).unwrap()).unwrap();
        assert_eq!(cost.toffolis * 4, d.t_gates, "one AND per four T gates");
        assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
        assert_eq!(cost.toffolis_per_step, 5 * (side * side) as u64);
        assert_eq!(cost.logical_qubits, n + d.logical_ancillas);
        assert!(cost.model.contains(qubitization::LEADING_ORDER));
        assert!(cost.model.contains("UNVERIFIED AGAINST TABLE"));
    }
}

/// The Hubbard Hamiltonian over spin orbitals by Jordan–Wigner, from a hopping
/// matrix (already signed) and an on-site repulsion.
fn jordan_wigner_hubbard(hopping: &Matrix<f64>, u: f64) -> PauliSum {
    let n = hopping.rows();
    let mut eri = vec![0.0; n * n * n * n];
    for i in 0..n {
        eri[((i * n + i) * n + i) * n + i] = u;
    }
    jordan_wigner::hamiltonian(hopping, &eri).unwrap()
}

#[test]
fn the_one_norm_of_eq_60_is_the_pauli_one_norm_of_the_jordan_wigner_hamiltonian() {
    // Independent of the formula: build the 4 × 4 periodic model as a sum of
    // Pauli strings and add up the coefficients. 2Nt from the 2N bonds, and
    // Nu/2 from ZZ (Nu/8), Z (Nu/4) and the identity (Nu/8).
    let (t, u) = (0.7, 3.1);
    let (all, _, _) = real_space(4);
    let mut hop = Matrix::zeros(16, 16);
    for i in 0..16 {
        for j in 0..16 {
            hop.set(i, j, -t * all.get(i, j));
        }
    }
    let h = jordan_wigner_hubbard(&hop, u);
    assert_eq!(h.qubits(), 32);
    let model = HubbardQubitization {
        lattice: Lattice {
            side: 4,
            hopping: t,
            interaction: u,
        },
    };
    let lambda = model.lambda().unwrap();
    assert!((lambda - (2.0 * 32.0 * t + 32.0 * u / 2.0)).abs() < 1e-12);
    assert!(
        (h.one_norm() - lambda).abs() < 1e-9,
        "{} vs {lambda}",
        h.one_norm()
    );
    // λ is an energy: it scales linearly when both couplings do.
    let doubled = HubbardQubitization {
        lattice: Lattice {
            side: 4,
            hopping: 2.0 * t,
            interaction: 2.0 * u,
        },
    };
    assert!((doubled.lambda().unwrap() - 2.0 * lambda).abs() < 1e-12);
}

// ---- the Trotter bound on a tiny instance, against exact evolution ------------

/// Lemmas 1 and 2 of Campbell (Eqs. (C4), (C17)), which "apply to all Hubbard
/// type Hamiltonians", evaluated for an arbitrary hopping matrix: the
/// `(W_SO1, W_SO2)` that Eqs. (9)–(10) specialise to the periodic square
/// lattice.
fn general_split_operator_bounds(ctx: &Ctx, r: &Matrix<f64>, u: f64) -> (f64, f64) {
    let hopping = schatten_one(ctx, r);
    let mut stars = 0.0;
    for i in 0..r.rows() {
        let s = star(r, i);
        let norm = schatten_one(ctx, &s);
        stars += schatten_one(ctx, &commutator(&s, r)) + 2.0 * norm * norm;
    }
    let first = u * u * hopping; // ‖[[H_I, H_h], H_I]‖ ≤ u²‖H_h‖
    let second = u / 2.0 * stars; // ‖[[H_I, H_h], H_h]‖ ≤ (u/2) Σ_i (…)
    (first / 12.0 + second / 24.0, second / 12.0 + first / 24.0)
}

#[test]
fn the_general_lemmas_reduce_to_eqs_9_and_10_from_side_five_and_not_at_four() {
    let ctx = Ctx::new();
    let (all, _, _) = real_space(6);
    let (so1, so2) = general_split_operator_bounds(&ctx, &all, 4.0);
    let (want1, want2, _) = trotter::split_operator_bounds(&lattice(6, 4.0)).unwrap();
    assert!((so1 - want1).abs() < 1e-6 * want1, "{so1} vs {want1}");
    assert!((so2 - want2).abs() < 1e-6 * want2, "{so2} vs {want2}");

    // On the 4 x 4 torus a site's second neighbours coincide and the
    // corollary's 4 sqrt(5) becomes 4 sqrt(6): the lemma gives 87.7 where
    // Eq. (9) gives the 86.6 that Table I prints as 8.7e1. Both held.
    let (all, _, _) = real_space(4);
    let wrapped = schatten_one(&ctx, &commutator(&star(&all, 0), &all));
    assert!((wrapped - 4.0 * 6f64.sqrt()).abs() < 1e-7, "{wrapped}");
    let (lemma, _) = general_split_operator_bounds(&ctx, &all, 4.0);
    let (printed, _, _) = trotter::split_operator_bounds(&lattice(4, 4.0)).unwrap();
    assert!((lemma - 87.730_612).abs() < 1e-5, "{lemma}");
    assert!((printed - 86.592_363).abs() < 1e-5, "{printed}");
    let e = trotter::run(&ctx, &settings(4, 4.0, Scheme::Plaquette, 0.08, 0)).unwrap();
    assert!(e.model.contains(trotter::SIDE_FOUR_NOTE));
    let e = trotter::run(&ctx, &settings(6, 4.0, Scheme::Plaquette, 0.18, 0)).unwrap();
    assert!(!e.model.contains("NOTE L = 4"));
}

/// One symmetric split-operator step `e^{-iA s/2} e^{-iB s} e^{-iA s/2}`,
/// repeated `steps` times, each factor an exact exponential.
fn split_operator(
    ctx: &Ctx,
    outer: &PauliSum,
    inner: &PauliSum,
    state: &[Complex],
    time: f64,
    steps: u64,
) -> Vec<Complex> {
    #[expect(clippy::cast_precision_loss, reason = "a handful of steps")]
    let s = time / steps as f64;
    let mut psi = state.to_vec();
    for _ in 0..steps {
        psi = evolve_exact(ctx, outer, &psi, s / 2.0).unwrap();
        psi = evolve_exact(ctx, inner, &psi, s).unwrap();
        psi = evolve_exact(ctx, outer, &psi, s / 2.0).unwrap();
    }
    psi
}

#[test]
fn the_split_operator_bound_bounds_exact_evolution_on_a_two_site_model() {
    // Two sites, one bond, four qubits by Jordan–Wigner. The periodic-lattice
    // formulas do not apply to a dimer, but the lemmas they come from do, so
    // this checks the chain Eq. (C4) + Eq. (C17) → W_SO against a propagator
    // obtained by diagonalisation, which shares nothing with it.
    let ctx = Ctx::new();
    let (tau, u) = (1.0, 4.0);
    let mut r = Matrix::zeros(2, 2);
    r.set(0, 1, tau);
    r.set(1, 0, tau);
    let mut hop = Matrix::zeros(2, 2);
    hop.set(0, 1, -tau);
    hop.set(1, 0, -tau);
    let h = jordan_wigner_hubbard(&hop, u);
    let h_hop = jordan_wigner_hubbard(&hop, 0.0);
    let h_int = jordan_wigner_hubbard(&Matrix::zeros(2, 2), u);
    let (so1, so2) = general_split_operator_bounds(&ctx, &r, u);

    // A state with weight in every particle-number sector that matters.
    let mut psi = vec![Complex::real(0.0); 16];
    for (basis, amplitude) in [(0b0011, 0.5), (0b0110, 0.5), (0b1001, 0.5), (0b0101, 0.5)] {
        psi[basis] = Complex::real(amplitude);
    }
    for time in [0.05, 0.1, 0.2] {
        let exact = evolve_exact(&ctx, &h, &psi, time).unwrap();
        // Theorem 1: H_h outside is bounded by W_SO1, H_I outside by W_SO2.
        for (outer, inner, w) in [(&h_hop, &h_int, so1), (&h_int, &h_hop, so2)] {
            let error = distance(&split_operator(&ctx, outer, inner, &psi, time, 1), &exact);
            let bound = w * time.powi(3);
            assert!(error <= bound, "t = {time}: {error:.3e} > {bound:.3e}");
            // A bound loose by more than three orders would be decoration.
            assert!(error > 1e-3 * bound, "t = {time}: {error:.3e}");
        }
    }

    // The same step-count rule as `dynamics`, r = ⌈√(t³ W/ε)⌉, with the grouped
    // constant in place of the term-by-term one: it guarantees the error.
    let (time, error) = (1.0, 1e-2);
    let exact = evolve_exact(&ctx, &h, &psi, time).unwrap();
    let grouped = dynamics::CommutatorSums {
        first: 0.0,
        second: so1.min(so2),
    };
    let steps = dynamics::steps_for(Order::Second, time, error, grouped).unwrap();
    let (outer, inner) = if so1 <= so2 {
        (&h_hop, &h_int)
    } else {
        (&h_int, &h_hop)
    };
    let reached = distance(
        &split_operator(&ctx, outer, inner, &psi, time, steps),
        &exact,
    );
    assert!(reached <= error, "{steps} steps gave {reached:.3e}");

    // `dynamics` bounds the formula that splits every Pauli string; it holds
    // on the same Hamiltonian, and both constants are of the same order — the
    // two bounds describe different product formulas and neither implies the
    // other, so what is asserted is that each guarantees its own.
    let d = dynamics::run(
        &h,
        dynamics::Settings {
            time,
            error,
            order: Order::Second,
        },
    )
    .unwrap();
    let pauli = evolve_trotter(&h, &psi, time, d.steps, Order::Second).unwrap();
    assert!(distance(&pauli, &exact) <= error);
    let ratio = d.sums.second / grouped.second;
    assert!((0.05..20.0).contains(&ratio), "S2 / W_SO = {ratio}");
}

// ---- scaling, shape, refusals, determinism -----------------------------------

#[test]
fn costs_scale_as_the_formulas_say() {
    let ctx = Ctx::new();
    // W grows with L and with u; at fixed absolute precision the step count
    // grows as W^{1/2}, and as ε^{-3/2} (Eq. (F7)).
    let run = |side, u, precision| {
        trotter::run(&ctx, &settings(side, u, Scheme::Plaquette, precision, 0)).unwrap()
    };
    let (small, large) = (run(8, 4.0, 0.05), run(16, 4.0, 0.05));
    assert!(large.error_constant.value > small.error_constant.value);
    assert!(large.steps > small.steps && large.t_gates > small.t_gates);
    assert!(run(8, 8.0, 0.05).steps > small.steps);
    #[expect(clippy::cast_precision_loss, reason = "step counts below 2^40")]
    let ratio = run(8, 4.0, 0.0005).steps as f64 / run(8, 4.0, 0.05).steps as f64;
    assert!((ratio - 1000.0).abs() < 2.0, "{ratio}");
    // W is an energy cubed: scaling τ and u together by 2 scales it by 8.
    let scaled = trotter::error_constant(
        &ctx,
        &Lattice {
            side: 8,
            hopping: 2.0,
            interaction: 8.0,
        },
        Scheme::Plaquette,
    )
    .unwrap();
    assert!((scaled.value - 8.0 * small.error_constant.value).abs() < 1e-9 * scaled.value);
    // More ancillas: fewer rotations, more Toffolis, never more T gates.
    let (none, some) = (
        trotter::step_counts(Scheme::Plaquette, 8, 0).unwrap(),
        trotter::step_counts(Scheme::Plaquette, 8, 15).unwrap(),
    );
    assert_eq!(
        (
            some.batch,
            some.ancillas_used,
            some.toffolis,
            some.rotations
        ),
        (16, 15, 240, 80)
    );
    assert!(some.rotations < none.rotations && some.toffolis > none.toffolis);

    // Qubitization: λ and the query count are linear in N, the T count
    // quadratic.
    let q = |side| {
        HubbardQubitization {
            lattice: lattice(side, 4.0),
        }
        .details(0.01)
        .unwrap()
    };
    #[expect(clippy::cast_precision_loss, reason = "counts below 2^50")]
    let t_ratio = q(16).t_gates as f64 / q(8).t_gates as f64;
    assert!((t_ratio - 16.0).abs() < 1e-3, "{t_ratio}");
}

#[test]
fn the_estimate_feeds_the_existing_physical_layer_unchanged() {
    let ctx = Ctx::new();
    let e = trotter::run(
        &ctx,
        &settings(8, 4.0, Scheme::Plaquette, 0.0051 * 64.0, 32),
    )
    .unwrap();
    let cost = e.cost().unwrap();
    assert_eq!(cost.encoding, "hubbard-plaquette-trotter");
    assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
    assert_eq!(cost.logical_qubits, 162);
    // Four T per Toffoli, rounded up per step: the T count the counts layer
    // reports is the all-T total of Eq. (E17) to within three per step.
    let all_t = e.t_gates + 4 * e.toffolis;
    assert!(4 * cost.toffolis >= all_t && 4 * cost.toffolis < all_t + 4 * e.steps);
    let info = counts::analyze(cost.toffolis, cost.logical_qubits, e.system_qubits).unwrap();
    assert_eq!(info.ancilla_qubits, 34);
    assert_eq!(info.t_count, 4 * cost.toffolis);
    #[expect(clippy::cast_precision_loss, reason = "totals below 2^40")]
    let physical = SurfaceCode::default().physical(
        Device::default(),
        cost.logical_qubits,
        cost.toffolis as f64,
        0.01,
    );
    assert!(physical.distance >= 3 && physical.data_qubits > cost.logical_qubits);
    assert!(physical.seconds > 0.0);

    let model = HubbardQubitization {
        lattice: lattice(8, 4.0),
    };
    let q = model.cost(&model.inputs(0.01).unwrap()).unwrap();
    let info = counts::analyze(q.toffolis, q.logical_qubits, 128).unwrap();
    assert_eq!(info.t_count, model.details(0.01).unwrap().t_gates);
}

#[test]
fn what_the_sources_do_not_state_is_refused_by_name() {
    let ctx = Ctx::new();
    let ok = settings(8, 4.0, Scheme::Plaquette, 0.3, 0);
    for (bad, code) in [
        (
            Settings {
                precision: 0.0,
                ..ok
            },
            "INVALID_INPUT",
        ),
        (
            Settings {
                precision: f64::NAN,
                ..ok
            },
            "INVALID_INPUT",
        ),
        (
            Settings {
                synthesis_fraction: 1.0,
                ..ok
            },
            "INVALID_INPUT",
        ),
        (
            Settings {
                synthesis_fraction: 0.0,
                ..ok
            },
            "INVALID_INPUT",
        ),
        // So loose that W t³ > 1: the linearised eigenphase error is not valid.
        (
            Settings {
                precision: 1e5,
                ..ok
            },
            "INVALID_INPUT",
        ),
        // Odd lattice: the plaquette colouring is not stated for it.
        (settings(9, 4.0, Scheme::Plaquette, 0.3, 0), "INVALID_INPUT"),
        (settings(2, 4.0, Scheme::Plaquette, 0.3, 0), "INVALID_INPUT"),
        // FFFT cost stated for 4-, 8- and 16-qubit transforms only.
        (
            settings(12, 4.0, Scheme::SplitOperatorFfftPlus, 0.3, 0),
            "UNSUPPORTED",
        ),
        (
            settings(32, 4.0, Scheme::SplitOperatorFfft, 0.3, 0),
            "UNSUPPORTED",
        ),
        // Kivlichan's W is tabulated at u/τ = 4 and 8 only.
        (
            settings(8, 6.0, Scheme::SplitOperatorFfft, 0.3, 0),
            "UNSUPPORTED",
        ),
        // Hamming weight phasing of a split-operator step is not in closed form.
        (
            settings(8, 4.0, Scheme::SplitOperatorFfftPlus, 0.3, 4),
            "UNSUPPORTED",
        ),
    ] {
        let err = trotter::run(&ctx, &bad).unwrap_err();
        assert_eq!(err.code(), code, "{bad:?}: {err}");
    }
    let err = trotter::run(&ctx, &settings(12, 4.0, Scheme::SplitOperatorFfft, 0.3, 0))
        .unwrap_err()
        .to_string();
    assert!(err.contains("1902.10673"), "{err}");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        trotter::run(&cancelled, &ok).unwrap_err().code(),
        "CANCELLED"
    );

    let model = HubbardQubitization {
        lattice: lattice(8, 4.0),
    };
    let inputs = model.inputs(0.01).unwrap();
    for bad in [
        qemicore_resource::Inputs {
            spin_orbitals: 126,
            ..inputs
        },
        qemicore_resource::Inputs {
            lambda: inputs.lambda * 1.01,
            ..inputs
        },
        qemicore_resource::Inputs {
            precision: -1.0,
            ..inputs
        },
    ] {
        assert_eq!(model.cost(&bad).unwrap_err().code(), "INVALID_INPUT");
    }
    assert_eq!(
        HubbardQubitization {
            lattice: lattice(3, 4.0)
        }
        .lambda()
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn estimates_are_deterministic() {
    let ctx = Ctx::new();
    let s = settings(12, 8.0, Scheme::Plaquette, 0.0037 * 144.0, 72);
    let (a, b) = (
        trotter::run(&ctx, &s).unwrap(),
        trotter::run(&ctx, &s).unwrap(),
    );
    assert_eq!(a, b);
    assert_eq!(
        a.error_constant.value.to_bits(),
        b.error_constant.value.to_bits()
    );
    let model = HubbardQubitization {
        lattice: lattice(12, 8.0),
    };
    let inputs = model.inputs(0.01).unwrap();
    assert_eq!(model.cost(&inputs).unwrap(), model.cost(&inputs).unwrap());
}
