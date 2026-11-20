//! The Bloch-orbital cost models against their source.
//!
//! Rubin *et al.*, PRX Quantum 4, 040303 (2023), arXiv:2302.05531v1, read on
//! 2026-10-14. What is held here, and how firmly:
//!
//! - **Single factorization, Table VI.** The eight SF rows from the table's
//!   printed `λ`, `N` and mesh, `M = 4N` from the text, and `ℵ = 10`,
//!   `b_r = 7`, `ε = 1.6 mHa` (not printed). The four rows with a cubic mesh
//!   reproduce; the four with an unequal mesh do not under Eq. (A12) and do
//!   with a declared register of `3 max ⌈log N_i⌉` bits. Both are asserted.
//! - **Sparse, Table VI.** `d` is not printed, so no row is reproduced. A
//!   consistency check with one unknown is held instead: the `d` that meets a
//!   row's Toffoli count also meets its qubit count.
//! - **Double factorization.** Nothing in a table can be recomputed; the step
//!   cost is held to a hand evaluation of Eqs. (C21)–(C32).
//! - **`λ`.** Eqs. (25)–(27) against the Pauli one-norm of a Jordan–Wigner
//!   Hamiltonian built from `qemicore_ops` ladder operators.
//!
//! Tensor hypercontraction is refused by the crate, by name. The survey of
//! every cost model's table coverage is in `published_tables.rs`.

use qemicore_ops::{Complex, PauliSum, jordan_wigner};
use qemicore_resource::bloch::double_factorization::{self, DoubleFactorization};
use qemicore_resource::bloch::single_factorization::{self, SingleFactorization};
use qemicore_resource::bloch::sparse::{self, Sparse};
use qemicore_resource::bloch::{self, Cell, DEFAULT_ROTATION_BITS};
use qemicore_resource::encoding::{BlockEncoding, Inputs};
use qemicore_resource::{Device, QecScheme, SurfaceCode, counts};

/// "Chemical accuracy"; the value at which Table VI's rows are met. The table
/// does not print it; Table III's caption says "to within 1 kcal / mol".
const CHEMICAL_ACCURACY: f64 = 0.0016;

/// `ℵ`: not printed by the source; the value Lee *et al.* (2021) used and the
/// one at which Table VI's SF rows are met.
const ALEPH: u32 = 10;

fn inputs(cell: &Cell, lambda: f64) -> Inputs {
    Inputs {
        spin_orbitals: usize::try_from(cell.system_qubits()).unwrap(),
        lambda,
        precision: CHEMICAL_ACCURACY,
        coefficient_bits: ALEPH,
    }
}

fn ceil_log2(x: u64) -> u64 {
    u64::from(u64::BITS - (x.max(1) - 1).leading_zeros())
}

/// `x` to three significant figures, as Table VI prints its Toffoli counts.
fn three_figures(x: f64) -> String {
    format!("{x:.2e}")
}

// ---- single factorization ------------------------------------------------------

/// Table VI, SF rows: `(structure, N, mesh, λ, Toffolis, logical qubits)`.
const TABLE_VI_SF: [(&str, u64, [u64; 3], f64, f64, u64); 8] = [
    ("R-3m", 116, [2, 2, 2], 183_778.821, 7.86e13, 89_162),
    ("R-3m", 116, [3, 3, 3], 2_966_279.293, 4.60e15, 404_723),
    ("C2/m", 116, [2, 2, 1], 95_803.204, 2.05e13, 44_657),
    ("C2/m", 116, [4, 4, 2], 2_899_609.300, 5.23e15, 405_310),
    ("P2/c", 464, [1, 1, 1], 201_894.726, 8.74e13, 92_786),
    ("P2/c", 464, [2, 2, 2], 5_666_363.179, 2.07e16, 839_487),
    ("P2_1/c", 232, [1, 2, 1], 271_178.934, 8.92e13, 96_882),
    ("P2_1/c", 232, [2, 4, 2], 7_798_992.981, 2.13e16, 438_080),
];

fn sf(cell: Cell) -> SingleFactorization {
    SingleFactorization {
        cell,
        // "the truncation of the auxiliary basis was set to eight times the
        // number of molecular orbitals" (Section V D): M = 8 · N/2.
        auxiliary_rank: 4 * cell.spin_orbitals,
        rotation_bits: DEFAULT_ROTATION_BITS,
    }
}

#[test]
fn table_vi_sf_rows_with_a_cubic_mesh_are_reproduced() {
    let mut seen = 0;
    for (name, n, mesh, lambda, toffolis, qubits) in TABLE_VI_SF {
        if !(mesh[0] == mesh[1] && mesh[1] == mesh[2]) {
            continue;
        }
        seen += 1;
        let cell = Cell::new(n, mesh);
        let cost = sf(cell).cost(&inputs(&cell, lambda)).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
        let total = cost.toffolis as f64;
        // The Toffoli count to the three figures the table prints.
        assert_eq!(
            three_figures(total),
            three_figures(toffolis),
            "{name} {mesh:?}"
        );
        // The logical qubits within 7 of up to 839,487.
        assert!(
            cost.logical_qubits.abs_diff(qubits) <= 7,
            "{name} {mesh:?}: {} qubits against printed {qubits}",
            cost.logical_qubits
        );
        assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
    }
    assert_eq!(seen, 4);
    // The first row, pinned: 89,162 qubits exactly, 7.864e13 Toffolis against
    // the printed 7.86e13.
    let cell = Cell::new(116, [2, 2, 2]);
    let model = sf(cell);
    let cost = model.cost(&inputs(&cell, 183_778.821)).unwrap();
    assert_eq!(
        (cost.toffolis_per_step, cost.steps, cost.logical_qubits),
        (435_886, 180_424_436, 89_162)
    );
    let details = model.details(&inputs(&cell, 183_778.821)).unwrap();
    // b_p = 2·3 + 4·6 + 10 + 3 (Eq. (B11)); with the 2n_N printed under
    // Eq. (B15) it would be 31 and the row 64,586 qubits.
    assert_eq!(details.inner_output_bits, 43);
    assert_eq!(
        (details.inner_qrom.first, details.inner_qrom.second),
        (16, 128)
    );
}

#[test]
fn table_vi_sf_rows_with_an_unequal_mesh_need_a_wider_momentum_register() {
    let mut seen = 0;
    for (name, n, mesh, lambda, toffolis, qubits) in TABLE_VI_SF {
        if mesh[0] == mesh[1] && mesh[1] == mesh[2] {
            continue;
        }
        seen += 1;
        // Eq. (A12) as printed: NOT the table. Toffolis 2–5% low, qubits
        // 4–8% low.
        let printed = Cell::new(n, mesh);
        let cost = sf(printed).cost(&inputs(&printed, lambda)).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
        let (low, low_qubits) = (
            cost.toffolis as f64 / toffolis,
            cost.logical_qubits as f64 / qubits as f64,
        );
        assert!(
            (0.95..0.985).contains(&low),
            "{name} {mesh:?}: Toffoli ratio {low}"
        );
        assert!(
            (0.91..0.96).contains(&low_qubits),
            "{name} {mesh:?}: qubit ratio {low_qubits}"
        );
        assert!(cost.model.contains("UNVERIFIED AGAINST TABLE"));

        // Three times the widest component, declared: the table, to its three
        // figures and within 8 qubits. Not a rule the paper prints.
        let widest = mesh.iter().map(|&m| ceil_log2(m)).max().unwrap();
        let padded = Cell {
            momentum_register: Some(3 * widest),
            ..printed
        };
        let cost = sf(padded).cost(&inputs(&padded, lambda)).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
        let total = cost.toffolis as f64;
        assert_eq!(
            three_figures(total),
            three_figures(toffolis),
            "{name} {mesh:?}"
        );
        assert!(
            cost.logical_qubits.abs_diff(qubits) <= 8,
            "{name} {mesh:?}: {} qubits against printed {qubits}",
            cost.logical_qubits
        );
        assert!(cost.model.contains("declared by the caller"));
    }
    assert_eq!(seen, 4);
    // C2/m [4,4,2], pinned with both numbers: printed 405,310 qubits; Eq.
    // (A12) (n_k = 5) gives 388,924 and n_k = 6 gives 405,310.
    let printed = Cell::new(116, [4, 4, 2]);
    let padded = Cell {
        momentum_register: Some(6),
        ..printed
    };
    let q = |cell: Cell| {
        sf(cell)
            .cost(&inputs(&cell, 2_899_609.300))
            .unwrap()
            .logical_qubits
    };
    assert_eq!((q(printed), q(padded)), (388_924, 405_310));
}

#[test]
fn the_sf_step_is_the_sum_of_the_appendix_steps_by_hand() {
    // N = 4, mesh [2,1,1], M = 3, ℵ = 10, b_r = 7: NN_k = 8, n_k = 1,
    // n_N = 1, MN_k + 1 = 7, n_MN = 3, P = 16, n_P = 4, η = 4, b_MN = 17,
    // b_p = 2 + 4 + 10 + 3 = 19, ⌈log M⌉ = 2.
    //   step 1: (9 + 14 − 9) + 10 + (1 + 2 + 1) = 28, QROM ⌈7/1⌉ = 7      →  35
    //   steps 2–5, first: prepare (5 + 10 + 4 = 19) + QROM ⌈7/1⌉⌈16/2⌉ + 19
    //     = 75, arithmetic 4; SELECT 4·3 + 1 + 8 = 21; reverse 19 +
    //     ⌈7/1⌉⌈16/8⌉ + 8 = 22, + 4                                       → 164
    //   step 6: 4 + 10 + 5                                                 →  19
    //   step 7: 19 + (6·8 + 19 = 67) + 4 + 21 + 19 + (6·2 + 8 = 20) + 4,
    //     and 4 to control SELECT                                          → 158
    //   step 8: 28 + (⌈7/2⌉ + 2 = 6)                                      →  34
    //   step 9: 3 + 4 + 10 + 10 + 4                                        →  31
    //   step 10                                                            →   2
    //                                                                        443
    let cell = Cell::new(4, [2, 1, 1]);
    let model = SingleFactorization {
        cell,
        auxiliary_rank: 3,
        rotation_bits: 7,
    };
    let input = Inputs {
        spin_orbitals: 8,
        lambda: 10.0,
        precision: 0.01,
        coefficient_bits: 10,
    };
    let details = model.details(&input).unwrap();
    assert_eq!(details.toffolis_per_step, 443);
    assert_eq!(details.inner_items, 16);
    // ⌈π·10/0.02⌉ = 1571 steps, 11 bits. Eq. (B15):
    //   22 + 8 + 3 + 4 + 2 + 4 + 20 + 10 + 7 + 9 + 19·1·2 + ⌈log 7⌉ +
    //   ⌈log(12/2)⌉ = 133, with L = N_k N(N + 2)/4 = 12.
    assert_eq!((details.steps, details.logical_qubits), (1571, 133));
    // One more rotation bit: 2 in each of the six equal superpositions (the
    // outer one twice, the inner one four times), and one phase-gradient qubit.
    let more = SingleFactorization {
        rotation_bits: 8,
        ..model
    }
    .details(&input)
    .unwrap();
    assert_eq!(more.toffolis_per_step, 443 + 12);
    assert_eq!(more.logical_qubits, 134);
}

// ---- sparse ----------------------------------------------------------------------

/// Table VI, sparse rows: `(structure, N, mesh, λ, Toffolis, logical qubits)`.
const TABLE_VI_SPARSE: [(&str, u64, [u64; 3], f64, f64, u64); 8] = [
    ("R-3m", 116, [2, 2, 2], 120_382.037, 6.16e13, 166_946),
    ("R-3m", 116, [3, 3, 3], 718_377.133, 3.57e15, 1_625_295),
    ("C2/m", 116, [2, 2, 1], 58_422.522, 1.03e13, 83_532),
    ("C2/m", 116, [4, 4, 2], 893_339.394, 5.37e15, 3_051_285),
    ("P2/c", 464, [1, 1, 1], 84_977.359, 2.06e13, 99_918),
    ("P2/c", 464, [2, 2, 2], 1_627_121.892, 1.67e16, 3_182_362),
    ("P2_1/c", 232, [1, 2, 1], 105_584.297, 3.39e13, 182_864),
    ("P2_1/c", 232, [2, 4, 2], 1_714_723.913, 1.50e16, 3_116_825),
];

#[test]
fn sparse_eqs_a20_and_a21_match_a_hand_evaluation() {
    // N = 52, mesh [2,2,2], d = 100000, ℵ = 10, b_r = 7: NN_k = 416, n_N = 5,
    // n_k = 3, m = 10 + 40 + 18 + 5 = 73 (Eq. (A16)), ⌈log d⌉ = 17,
    // d = 2⁵·3125 so η = 5. Eq. (A20):
    //   ⌈d/32⌉ + 73·31 = 3125 + 2263        = 5388
    //   ⌈d/256⌉ + 256 = 391 + 256           =  647
    //   6·416                               = 2496
    //   8·5 + 12·3 + 2·10                   =   96
    //   7·17 − 6·5 + 4·7 − 8                =  109
    //                                         8736
    let cell = Cell::new(52, [2, 2, 2]);
    let model = Sparse {
        cell,
        nonzero: 100_000,
        rotation_bits: 7,
    };
    let input = Inputs {
        spin_orbitals: 416,
        lambda: 1000.0,
        precision: 0.0016,
        coefficient_bits: 10,
    };
    let details = model.details(&input).unwrap();
    assert_eq!(details.output_bits, 73);
    assert_eq!(
        (details.preparation.split, details.preparation.toffolis),
        (32, 5388)
    );
    assert_eq!(
        (details.erasure.split, details.erasure.toffolis),
        (256, 647)
    );
    assert_eq!(details.toffolis_per_step, 8736);
    // ⌈π·1000/0.0032⌉ = 981748 steps; ⌈log(𝓘 + 1)⌉ = 20. Eq. (A21):
    //   40 + 416 + 17 + 7 + 10 + 73·32 + ⌈log 3125⌉ + 8 = 2846.
    assert_eq!((details.steps, details.logical_qubits), (981_748, 2846));
    let cost = model.cost(&input).unwrap();
    assert_eq!(cost.toffolis, 8736 * 981_748);
    assert!(cost.model.contains("UNVERIFIED AGAINST TABLE"));
    assert!(cost.model.contains("3 fewer"));
}

#[test]
fn the_d_that_meets_a_table_vi_sparse_toffoli_count_also_meets_its_qubits() {
    // Table VI does not print d. This is NOT a reproduction: one unknown is
    // fitted to one column and the other column is checked. It holds on all
    // eight rows when each momentum component has at least one bit, which is
    // Eq. (A12) on the five rows whose mesh has no axis of a single point.
    for (name, n, mesh, lambda, toffolis, qubits) in TABLE_VI_SPARSE {
        let bits: u64 = mesh.iter().map(|&m| ceil_log2(m).max(1)).sum();
        let cell = Cell {
            momentum_register: Some(bits),
            ..Cell::new(n, mesh)
        };
        if mesh.iter().all(|&m| m > 1) {
            assert_eq!(bits, cell.summed_momentum_bits(), "{name} {mesh:?}");
        }
        let cost = |nonzero: u64| {
            Sparse {
                cell,
                nonzero,
                rotation_bits: DEFAULT_ROTATION_BITS,
            }
            .cost(&inputs(&cell, lambda))
            .unwrap()
        };
        // The smallest d whose Toffoli count reaches the printed one.
        let (mut low, mut high) = (1_u64, 1_u64 << 45);
        while low < high {
            let middle = low.midpoint(high);
            #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
            if (cost(middle).toffolis as f64) < toffolis {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        let fitted = cost(low);
        #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
        let ratio = fitted.toffolis as f64 / toffolis;
        assert!((ratio - 1.0).abs() < 2e-3, "{name} {mesh:?}: {ratio}");
        assert!(
            fitted.logical_qubits.abs_diff(qubits) <= 6,
            "{name} {mesh:?}: d = {low} gives {} qubits against printed {qubits}",
            fitted.logical_qubits
        );
    }
}

// ---- λ against an independent Jordan–Wigner one-norm ------------------------------

/// Two k-points, two bands, two spins: qubit `4σ + 2k + p`.
const QUBITS: usize = 8;

fn orbital(band: usize, k: usize, spin: usize) -> usize {
    4 * spin + 2 * k + band
}

/// `c · a†_i a_j`.
fn hop(i: usize, j: usize, c: Complex) -> PauliSum {
    let mut term = jordan_wigner::ladder(QUBITS, i, true)
        .unwrap()
        .mul(&jordan_wigner::ladder(QUBITS, j, false).unwrap());
    term.scale(c);
    term
}

/// `H₁` of Eq. (7): `Σ_σ Σ_k Σ_pq h_{pk,qk} a†_{pkσ} a_{qkσ}`, `h[k][p][q]`.
fn one_body(h: &[[[Complex; 2]; 2]; 2]) -> PauliSum {
    let mut sum = PauliSum::new(QUBITS).unwrap();
    for spin in 0..2 {
        for (k, block) in h.iter().enumerate() {
            for (p, row) in block.iter().enumerate() {
                for (q, &c) in row.iter().enumerate() {
                    sum.add_sum(&hop(orbital(p, k, spin), orbital(q, k, spin), c));
                }
            }
        }
    }
    sum
}

/// One element `V_{P,Q,R,S}` of Eq. (9) over both spins:
/// `½ Σ_στ V a†_{Pσ} a_{Qσ} a†_{Rτ} a_{Sτ}`, each index a `(band, k)` pair.
fn two_body_element(indices: [(usize, usize); 4], v: Complex) -> PauliSum {
    let [p, q, r, s] = indices;
    let mut sum = PauliSum::new(QUBITS).unwrap();
    for sigma in 0..2 {
        for tau in 0..2 {
            let left = hop(
                orbital(p.0, p.1, sigma),
                orbital(q.0, q.1, sigma),
                Complex::ONE,
            );
            let right = hop(orbital(r.0, r.1, tau), orbital(s.0, s.1, tau), v.scale(0.5));
            sum.add_sum(&left.mul(&right));
        }
    }
    sum
}

/// The coefficient one-norm without the identity, and the largest imaginary
/// part: a Hermitian operator has real Pauli coefficients.
fn pauli_norm(h: &PauliSum) -> f64 {
    assert!(h.max_imaginary() < 1e-12, "{}", h.max_imaginary());
    h.terms()
        .filter(|(string, _)| string.weight() > 0)
        .map(|(_, c)| c.abs())
        .sum()
}

fn hermitian_blocks() -> [[[Complex; 2]; 2]; 2] {
    let c = Complex::new;
    [
        [
            [c(0.31, 0.0), c(-0.42, 0.17)],
            [c(-0.42, -0.17), c(-0.6, 0.0)],
        ],
        [
            [c(-0.25, 0.0), c(0.11, -0.53)],
            [c(0.11, 0.53), c(0.74, 0.0)],
        ],
    ]
}

fn pairs(blocks: &[[[Complex; 2]; 2]; 2]) -> Vec<[f64; 2]> {
    blocks
        .iter()
        .flatten()
        .flatten()
        .map(|c| c.to_pair())
        .collect()
}

#[test]
fn the_sparse_one_norm_is_the_pauli_one_norm_when_no_two_terms_share_a_string() {
    // V_{0k₀, 0k₁, 1k₀, 1k₁} = v: k = k₀, Q = 1, k′ = k₁, four distinct
    // orbitals. Its orbit under the four-fold symmetry (footnote to Eq. (9))
    // is (pq|rs) = (rs|pq) = (qp|sr)* = (sr|qp)*, and nothing else is nonzero.
    let v = Complex::new(0.37, -0.21);
    let (a, b, c, d) = ((0, 0), (0, 1), (1, 0), (1, 1));
    let h = hermitian_blocks();
    let mut operator = one_body(&h);
    let orbit = [
        ([a, b, c, d], v),
        ([c, d, a, b], v),
        ([b, a, d, c], v.conj()),
        ([d, c, b, a], v.conj()),
    ];
    for (indices, value) in orbit {
        operator.add_sum(&two_body_element(indices, value));
    }
    // Eqs. (25)–(27). No V_{pk,qk,rk′,rk′} is nonzero, so h′ = h.
    let two: Vec<[f64; 2]> = orbit.iter().map(|(_, value)| value.to_pair()).collect();
    let lambda = sparse::lambda(&pairs(&h), &two).unwrap();
    assert!((lambda.two_body - 4.0 * (0.37 + 0.21)).abs() < 1e-14);
    // λ_H̃₁ is the one-body Pauli one-norm exactly; λ_H₂ likewise here.
    assert!((pauli_norm(&one_body(&h)) - lambda.one_body).abs() < 1e-12);
    assert!(
        (pauli_norm(&operator) - lambda.total()).abs() < 1e-12,
        "{} against {}",
        pauli_norm(&operator),
        lambda.total()
    );
    // λ is an energy: it scales with the Hamiltonian.
    let doubled: Vec<[f64; 2]> = two.iter().map(|[re, im]| [2.0 * re, 2.0 * im]).collect();
    let scaled = sparse::lambda(&pairs(&h), &doubled).unwrap();
    assert!((scaled.two_body - 2.0 * lambda.two_body).abs() < 1e-14);
}

#[test]
fn the_sparse_one_norm_bounds_the_pauli_one_norm_when_terms_share_strings() {
    // Density–density integrals V_{pk,pk,rk′,rk′} = u[(p,k)][(r,k′)], real
    // and symmetric: Q = 0 with p = q and r = s, the case that feeds the
    // one-body correction of Eq. (A6), h′ = h + Σ_{k′,r} V_{pk,qk,rk′,rk′}.
    let u = [
        [0.9, 0.35, 0.2, 0.15],
        [0.35, 0.8, 0.1, 0.25],
        [0.2, 0.1, 0.7, 0.3],
        [0.15, 0.25, 0.3, 0.6],
    ];
    let site = |index: usize| (index % 2, index / 2);
    let h = hermitian_blocks();
    let mut operator = one_body(&h);
    let mut two = Vec::new();
    for (i, row) in u.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let (p, r) = (site(i), site(j));
            operator.add_sum(&two_body_element([p, p, r, r], Complex::real(value)));
            two.push([value, 0.0]);
        }
    }
    let mut corrected = h;
    for (i, row) in u.iter().enumerate() {
        let (p, k) = site(i);
        corrected[k][p][p] += Complex::real(row.iter().sum());
    }
    let lambda = sparse::lambda(&pairs(&corrected), &two).unwrap();
    let collected = pauli_norm(&operator);
    // The linear combination keeps apart strings the collected sum merges:
    // n_{aσ}n_{aσ} = n_{aσ}, and Z_a from the one- and two-body parts. So the
    // paper's λ is an upper bound on the Pauli one-norm, strictly here.
    assert!(
        collected < lambda.total() - 0.5,
        "{collected} against {}",
        lambda.total()
    );
    assert!(collected > 0.25 * lambda.total());
}

// ---- double factorization -----------------------------------------------------------

#[test]
fn the_df_step_is_the_sum_of_eqs_c21_to_c32_by_hand() {
    // N = 4, mesh [2,1,1], M = 3, LΞ = 20, ℶ = 10, ℵ = 10, b_r = 7: NN_k = 8,
    // n_k = 1, L = 12, n_L = 4, η = 0 (L + 1 = 13), n_Ξ = ⌈log 4⌉ = 2,
    // n_{L,Ξ} = ⌈log 24⌉ = 5, b_p1 = 14, b_o = 1 + 2 + 5 + 7 + 1 = 16,
    // b_p2 = 14, rotation output 4·4·10 + 1 = 161.
    //   (C21): (12 + 14 − 9) + 13 + 10 + 4                                  =  44
    //   (C22): 13                                                           =  13
    //   (C25): 4·22 + 4·4 + (24 + 20) + 4·12                                = 196
    //   (C26): (24 + 20) + (6 + 5 + 2·4) + 4·4 + 16·4·8 + 2·8 + 2           = 609
    //   (C27): 2·22 + 2·4 + 19 + 2·12                                       =  95
    //   (C28): 2 + 10 + 2                                                   =  14
    //   (C29)–(C30): 17 + (4 + 4) + 10 + 4, and 8                           =  47
    //   (C31): 4 + 2 + 10 + 10 + 1                                          =  27
    //   step 10                                                             =   2
    //   (C32): 4·8 + 12                                                     =  44
    //                                                                         1091
    let cell = Cell::new(4, [2, 1, 1]);
    let model = DoubleFactorization {
        cell,
        auxiliary_rank: 3,
        eigenvectors: 20,
        angle_bits: 10,
        rotation_bits: 7,
    };
    let input = Inputs {
        spin_orbitals: 8,
        lambda: 10.0,
        precision: 0.01,
        coefficient_bits: 10,
    };
    let details = model.details(&input).unwrap();
    assert_eq!(details.first_rank, 12);
    assert_eq!(details.offset_output_bits, 16);
    assert_eq!(details.rotation_output_bits, 161);
    assert_eq!(details.rotation_qrom.split, 1);
    assert_eq!(details.toffolis_per_step, 1091);
    // Lee et al. Eq. (C40) with the four stated differences, 1571 steps:
    //   21 + 8 + 6 + 25 + 16 + 4 + 14 + 11 + 161 + 10 + 2 + 4 = 282.
    assert_eq!(details.logical_qubits, 282);
    let cost = model.cost(&input).unwrap();
    assert!(cost.model.contains("UNVERIFIED AGAINST TABLE"));
    assert!(cost.model.contains("no qubit expression"));
    assert_eq!(double_factorization::DEFAULT_ANGLE_BITS, 16);
}

// ---- scaling, refusals, determinism ---------------------------------------------------

#[test]
fn symmetry_adaptation_saves_about_the_square_root_of_the_k_points() {
    // Table II: SF block-encoding Toffolis grow as N_k N^{3/2}, sparse as
    // N_k^{3/2} N² at fixed nonzero density, DF as √N_k N √Ξ. At fixed N and
    // M, going from 2³ to 4³ k-points (N_k × 8):
    let per_step = |mesh: [u64; 3]| {
        let cell = Cell::new(52, mesh);
        sf(cell)
            .cost(&inputs(&cell, 1e4))
            .unwrap()
            .toffolis_per_step
    };
    #[expect(clippy::cast_precision_loss, reason = "step costs below 2^40")]
    let growth = per_step([4, 4, 4]) as f64 / per_step([2, 2, 2]) as f64;
    // N_k¹ = 8 up to the logarithmic growth of the output width; a supercell
    // circuit would grow as N_k^{3/2} = 22.6.
    assert!((8.0..11.0).contains(&growth), "{growth}");

    let cell = Cell::new(52, [2, 2, 2]);
    let df = |eigenvectors: u64| {
        DoubleFactorization {
            cell,
            auxiliary_rank: 208,
            eigenvectors,
            angle_bits: 16,
            rotation_bits: 7,
        }
        .cost(&inputs(&cell, 1e4))
        .unwrap()
    };
    // Four times the data: about twice the QROM, and the QROM dominates.
    #[expect(clippy::cast_precision_loss, reason = "step costs below 2^40")]
    let growth = df(4_000_000).toffolis_per_step as f64 / df(1_000_000).toffolis_per_step as f64;
    assert!((1.8..2.2).contains(&growth), "{growth}");
    assert!(df(4_000_000).logical_qubits > df(1_000_000).logical_qubits);

    // Steps are ⌈πλ/(2ε)⌉ for every representation: linear in λ.
    let one = sf(cell).cost(&inputs(&cell, 1e4)).unwrap();
    let two = sf(cell).cost(&inputs(&cell, 2e4)).unwrap();
    assert_eq!(one.toffolis_per_step, two.toffolis_per_step);
    assert!(two.steps.abs_diff(2 * one.steps) <= 1);
    assert_eq!(one.steps, 9_817_478);
}

#[test]
fn inputs_outside_the_stated_domain_are_refused() {
    let cell = Cell::new(52, [2, 2, 2]);
    let good = inputs(&cell, 1e3);
    let sparse = Sparse {
        cell,
        nonzero: 1000,
        rotation_bits: 7,
    };
    let single = sf(cell);
    let double = DoubleFactorization {
        cell,
        auxiliary_rank: 10,
        eigenvectors: 100,
        angle_bits: 16,
        rotation_bits: 7,
    };
    for bad in [
        // N N_k = 416, not 52.
        Inputs {
            spin_orbitals: 52,
            ..good
        },
        Inputs {
            lambda: 0.0,
            ..good
        },
        Inputs {
            lambda: f64::NAN,
            ..good
        },
        Inputs {
            precision: -1.0,
            ..good
        },
        Inputs {
            coefficient_bits: 0,
            ..good
        },
        Inputs {
            coefficient_bits: 65,
            ..good
        },
    ] {
        for err in [
            sparse.cost(&bad).unwrap_err(),
            single.cost(&bad).unwrap_err(),
            double.cost(&bad).unwrap_err(),
        ] {
            assert_eq!(err.code(), "INVALID_INPUT", "{bad:?}: {err}");
        }
    }
    let invalid = |result: qemicore_common::Result<qemicore_resource::Cost>| {
        let err = result.unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{err}");
    };
    invalid(
        Sparse {
            nonzero: 0,
            ..sparse
        }
        .cost(&good),
    );
    invalid(
        Sparse {
            rotation_bits: 0,
            ..sparse
        }
        .cost(&good),
    );
    invalid(
        SingleFactorization {
            auxiliary_rank: 0,
            ..single
        }
        .cost(&good),
    );
    invalid(
        DoubleFactorization {
            eigenvectors: 0,
            ..double
        }
        .cost(&good),
    );
    // 16N(ℶ − 2) Toffolis for the rotations.
    invalid(
        DoubleFactorization {
            angle_bits: 2,
            ..double
        }
        .cost(&good),
    );
}

#[test]
fn cells_step_counts_and_thc_outside_the_supported_range_are_refused() {
    let cell = Cell::new(52, [2, 2, 2]);
    let good = inputs(&cell, 1e3);
    let single = sf(cell);
    let invalid = |result: qemicore_common::Result<qemicore_resource::Cost>| {
        let err = result.unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{err}");
    };
    // An odd cell, and a register narrower than Eq. (A12).
    let odd = Cell::new(51, [2, 2, 2]);
    invalid(sf(odd).cost(&good));
    let narrow = Cell {
        momentum_register: Some(2),
        ..cell
    };
    invalid(sf(narrow).cost(&good));
    // A precision that needs more than 2^62 steps is a Numeric error, not a
    // saturated count.
    let err = single
        .cost(&Inputs {
            precision: 1e-30,
            ..good
        })
        .unwrap_err();
    assert_eq!(err.code(), "NUMERIC");
    // Tensor hypercontraction: refused by name.
    let err = bloch::tensor_hypercontraction_refusal();
    assert_eq!(err.code(), "UNSUPPORTED");
    assert!(err.to_string().contains("tensor-hypercontraction"));
}

#[test]
fn costs_are_deterministic_and_feed_the_existing_physical_layer() {
    let cell = Cell::new(116, [2, 2, 2]);
    let input = inputs(&cell, 183_778.821);
    let (a, b) = (
        sf(cell).cost(&input).unwrap(),
        sf(cell).cost(&input).unwrap(),
    );
    assert_eq!(a, b);
    assert_eq!(a.encoding, "bloch-single-factorization");
    assert_eq!(a.rotation_bits, DEFAULT_ROTATION_BITS);
    assert!(a.model.contains("arXiv:2302.05531v1"));
    assert!(a.model.contains(single_factorization::TABLE_CHECK));
    let info = counts::analyze(a.toffolis, a.logical_qubits, cell.system_qubits()).unwrap();
    assert_eq!(info.ancilla_qubits, 89_162 - 928);
    #[expect(clippy::cast_precision_loss, reason = "totals below 2^55")]
    let physical = SurfaceCode::default().physical(
        Device::default(),
        a.logical_qubits,
        a.toffolis as f64,
        0.01,
    );
    assert!(physical.distance >= 3 && physical.data_qubits > a.logical_qubits);
    // More data never costs less: d, M and LΞ each raise the step cost.
    let step = |nonzero| {
        Sparse {
            cell,
            nonzero,
            rotation_bits: 7,
        }
        .cost(&input)
        .unwrap()
        .toffolis_per_step
    };
    assert!(step(1_000_001) < step(4_000_001) && step(4_000_001) < step(16_000_001));
    let rank = |auxiliary_rank| {
        SingleFactorization {
            cell,
            auxiliary_rank,
            rotation_bits: 7,
        }
        .cost(&input)
        .unwrap()
        .toffolis_per_step
    };
    assert!(rank(100) < rank(200) && rank(200) < rank(464));
}
