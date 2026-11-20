//! Logical counts against hand arithmetic, the source paper's own worked
//! examples, and brute-force layering of explicit small Toffoli lists.
use qemicore_common::QError;
use qemicore_resource::{
    BlockEncoding, DoubleFactorization, Inputs, SingleFactorization,
    counts::{self, AZURE_KEY_NAMES, METHOD},
    encoding::TensorHypercontraction,
};

fn inputs(n: usize, lambda: f64) -> Inputs {
    Inputs {
        spin_orbitals: n,
        lambda,
        precision: 0.001,
        coefficient_bits: 10,
    }
}

/// The six FeMoCo rows the encoding tests hold (Lee et al. Table III),
/// produced by the costing under test elsewhere, then every count below
/// written out by hand: `4 x`, `3 x`, the subtraction,
/// `ceil(T / floor(Q / 3))` and Eq. (D1). The Li double-factorization qubit
/// count is the reference implementation's 6405 where the paper prints 6,404,
/// so that row's ancilla and layout figures follow the reference.
#[test]
fn the_femoco_rows_have_hand_counted_logical_counts() {
    let sf = |rank, n, lambda| SingleFactorization { rank }.cost(&inputs(n, lambda));
    let df = |rank, eigenvectors, rotation_bits, n, lambda| {
        DoubleFactorization {
            rank,
            eigenvectors,
            rotation_bits,
        }
        .cost(&inputs(n, lambda))
    };
    let thc = |rank, rotation_bits, n, lambda| {
        TensorHypercontraction {
            rank,
            rotation_bits,
        }
        .cost(&inputs(n, lambda))
    };
    // (cost, system, [toffolis, qubits], [ancilla, T count, width layers,
    //  layout qubits, three-step lower bound])
    for (cost, system, held, hand) in [
        (
            sf(200, 108, 4258.0),
            108,
            [94_868_988_984_u64, 3320],
            [3212_u64, 379_475_955_936, 85_776_663, 6804, 284_606_966_952],
        ),
        (
            sf(275, 152, 3071.8),
            152,
            [117_714_920_508, 3628],
            [3476, 470_859_682_032, 97_365_526, 7428, 353_144_761_524],
        ),
        (
            df(360, 13031, 16, 108, 294.8),
            108,
            [10_073_183_463, 3725],
            [3617, 40_292_733_852, 8_116_990, 7624, 30_219_550_389],
        ),
        (
            df(394, 20115, 20, 152, 1171.2),
            152,
            [64_410_331_887, 6405],
            [6253, 257_641_327_548, 30_168_774, 13038, 193_230_995_661],
        ),
        (
            thc(350, 16, 108, 306.3),
            108,
            [5_250_145_120, 2142],
            [2034, 21_000_580_480, 7_353_145, 4416, 15_750_435_360],
        ),
        (
            thc(450, 20, 152, 1201.5),
            152,
            [31_938_980_976, 2196],
            [2044, 127_755_923_904, 43_632_488, 4526, 95_816_942_928],
        ),
    ] {
        let cost = cost.unwrap();
        assert_eq!([cost.toffolis, cost.logical_qubits], held);
        let c = counts::analyze(cost.toffolis, cost.logical_qubits, system).unwrap();
        assert_eq!(
            [c.system_qubits, c.logical_qubits, c.toffolis],
            [system, held[1], held[0]]
        );
        assert_eq!(
            [
                c.ancilla_qubits,
                c.t_count,
                c.width_layer_count,
                c.azure.layout_qubits,
                c.azure.logical_time_steps_lower
            ],
            hand
        );
        // One T layer per Toffoli in sequence; Eq. (D4) with Toffolis only.
        assert_eq!(c.t_depth_serial, held[0]);
        assert_eq!(c.azure.t_states, hand[1]);
        let a = c.azure.counts;
        assert_eq!((a.num_qubits, a.ccz_count), (held[1], held[0]));
        assert_eq!(
            (a.t_count, a.rotation_count, a.rotation_depth, a.ccix_count),
            (0, 0, 0, 0)
        );
    }
}

/// The width count is three orders of magnitude under the serial figure at
/// FeMoCo, which is why it is not offered as a T-depth bound.
#[test]
fn the_two_depth_figures_are_far_apart_on_a_published_row() {
    let c = counts::analyze(94_868_988_984, 3320, 108).unwrap();
    let ratio = c.t_depth_serial / c.width_layer_count;
    // floor(3320 / 3) = 1106 Toffolis fit one register-disjoint layer.
    assert!((1105..=1106).contains(&ratio), "{ratio}");
    assert!(c.model.contains("NOT a T-depth lower bound"));
    assert!(c.model.contains("NOT a compiled or minimal T-depth"));
}

/// Beverland et al., arXiv:2211.07629v1, Appendix F: the three applications'
/// algorithm qubits and the tile counts the paper derives from Eq. (D1) —
/// quantum dynamics `Q_alg = 100 -> Q = 230`, quantum chemistry
/// `1318 -> 2740`, factoring `12581 -> 25481`.
#[test]
fn the_papers_worked_layout_examples_are_reproduced() {
    for (algorithm, tiles) in [(100, 230), (1318, 2740), (12581, 25481)] {
        assert_eq!(counts::layout_qubits(algorithm).unwrap(), tiles);
        let c = counts::analyze(0, algorithm, algorithm).unwrap();
        assert_eq!(c.azure.layout_qubits, tiles);
    }
}

/// The same appendix's quantum-chemistry example prints, to three figures,
/// `M_Tof = 1.35e11`, `M_meas = 1.37e9`, `C_min = 4.10e11` and `M = 5.44e11`.
///
/// The Toffoli terms alone must sit just inside those totals: `4 M_Tof` under
/// the T-state count with the rotations and T gates making up the rest, and
/// `3 M_Tof` under the time steps by at least the measurement term this
/// export does not carry. That gap is what makes the reported figure a lower
/// bound. The margins exceed what three-figure rounding of the inputs can
/// move. (The factoring example is not used here: its printed `M_Tof` is ten
/// times too large for its own printed totals.)
#[test]
fn toffoli_terms_sit_inside_the_papers_printed_chemistry_totals() {
    let (toffolis, measurements) = (135_000_000_000_u64, 1_370_000_000_u64);
    let (printed_steps, printed_t_states) = (410_000_000_000_u64, 544_000_000_000_u64);
    // The paper does not split its 1318 qubits; the split enters neither figure.
    let c = counts::analyze(toffolis, 1318, 1318).unwrap();
    assert_eq!(c.azure.layout_qubits, 2740);
    assert_eq!(c.azure.t_states, 540_000_000_000);
    assert!(c.azure.t_states <= printed_t_states);
    assert!(printed_t_states - c.azure.t_states < printed_t_states / 100);
    assert_eq!(c.azure.logical_time_steps_lower, 405_000_000_000);
    assert!(c.azure.logical_time_steps_lower + measurements <= printed_steps);
    assert!(printed_steps - c.azure.logical_time_steps_lower < printed_steps / 50);
}

/// `ceil(sqrt(8Q))` against a search that only ever squares and compares.
#[test]
fn the_layout_root_matches_an_integer_search_over_a_million_registers() {
    let mut root = 0_u64;
    for q in 1..=1_000_000_u64 {
        while root * root < 8 * q {
            root += 1;
        }
        assert_eq!(counts::layout_qubits(q).unwrap(), 2 * q + root + 1, "{q}");
    }
}

#[test]
fn the_layout_is_exact_or_refused_at_the_top_of_the_integer_range() {
    for q in [1_u64 << 40, (1 << 52) + 1, 1 << 62, (1 << 62) + 12345] {
        let tiles = counts::layout_qubits(q).unwrap();
        let root = u128::from(tiles - 2 * q - 1);
        let argument = 8 * u128::from(q);
        assert!(root * root >= argument, "{q}");
        assert!((root - 1) * (root - 1) < argument, "{q}");
    }
    // 2Q alone passes 2^64 here, and just under it the root does.
    for q in [u64::MAX, 1 << 63, u64::MAX / 2] {
        assert!(matches!(
            counts::layout_qubits(q),
            Err(QError::Numeric { .. })
        ));
        assert!(matches!(
            counts::analyze(0, q, 1),
            Err(QError::Numeric { .. })
        ));
    }
    assert!(matches!(
        counts::layout_qubits(0),
        Err(QError::InvalidInput { .. })
    ));
}

/// Layers of pairwise register-disjoint Toffolis, by exhaustive search: the
/// fewest colours that separate every two gates sharing a qubit.
fn fewest_disjoint_layers(gates: &[[usize; 3]]) -> u64 {
    fn conflict(a: &[usize; 3], b: &[usize; 3]) -> bool {
        a.iter().any(|q| b.contains(q))
    }
    fn place(gates: &[[usize; 3]], layer: &mut Vec<usize>, limit: usize) -> bool {
        let next = layer.len();
        if next == gates.len() {
            return true;
        }
        for candidate in 0..limit {
            if (0..next).all(|g| layer[g] != candidate || !conflict(&gates[g], &gates[next])) {
                layer.push(candidate);
                if place(gates, layer, limit) {
                    return true;
                }
                layer.pop();
            }
        }
        false
    }
    let layers = (0..=gates.len())
        .find(|&limit| place(gates, &mut Vec::new(), limit))
        .unwrap();
    u64::try_from(layers).unwrap()
}

/// Depth when the listed order must be kept between gates sharing a qubit:
/// each gate goes one layer after the latest earlier gate it touches.
fn ordered_depth(gates: &[[usize; 3]], qubits: usize) -> u64 {
    let mut busy_until = vec![0_u64; qubits];
    let mut depth = 0;
    for gate in gates {
        let layer = 1 + gate.iter().map(|&q| busy_until[q]).max().unwrap();
        for &q in gate {
            busy_until[q] = layer;
        }
        depth = depth.max(layer);
    }
    depth
}

#[test]
fn width_and_serial_figures_enclose_brute_force_disjoint_layerings() {
    // A fixed linear congruential stream: the lists are data, not randomness.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut draw = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).unwrap() % bound
    };
    let mut attained = [false; 2];
    for qubits in 3..=9 {
        for count in 0..=8 {
            for _ in 0..12 {
                let gates: Vec<[usize; 3]> = (0..count)
                    .map(|_| {
                        let a = draw(qubits);
                        let b = (a + 1 + draw(qubits - 1)) % qubits;
                        let c = (0..qubits)
                            .filter(|q| *q != a && *q != b)
                            .nth(draw(qubits - 2))
                            .unwrap();
                        [a, b, c]
                    })
                    .collect();
                let c = counts::analyze(
                    u64::try_from(count).unwrap(),
                    u64::try_from(qubits).unwrap(),
                    1,
                )
                .unwrap();
                let free = fewest_disjoint_layers(&gates);
                let ordered = ordered_depth(&gates, qubits);
                assert!(c.width_layer_count <= free, "{gates:?}");
                assert!(free <= ordered, "{gates:?}");
                assert!(ordered <= c.t_depth_serial, "{gates:?}");
                attained[0] |= count > 1 && c.width_layer_count == free;
                attained[1] |= count > 1 && ordered == c.t_depth_serial;
            }
        }
    }
    assert_eq!(attained, [true; 2]);
}

#[test]
fn each_figure_is_attained_by_an_explicit_list() {
    // Three disjoint triples fill a nine-qubit register in one layer.
    let full = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
    let c = counts::analyze(3, 9, 2).unwrap();
    assert_eq!(fewest_disjoint_layers(&full), 1);
    assert_eq!(ordered_depth(&full, 9), 1);
    assert_eq!(c.width_layer_count, 1);
    // Every gate through qubit 0: nothing can share a layer.
    let chain = [[0, 1, 2], [0, 3, 4], [0, 5, 6], [0, 7, 8]];
    let c = counts::analyze(4, 9, 2).unwrap();
    assert_eq!(fewest_disjoint_layers(&chain), 4);
    assert_eq!(ordered_depth(&chain, 9), 4);
    assert_eq!(c.t_depth_serial, 4);
    assert_eq!(c.width_layer_count, 2);
}

#[test]
fn a_row_without_toffolis_has_no_depth_at_any_width() {
    for (qubits, system) in [(1, 1), (2, 1), (2, 2), (3, 3), (4000, 216)] {
        let c = counts::analyze(0, qubits, system).unwrap();
        assert_eq!(
            (c.t_count, c.t_depth_serial, c.width_layer_count),
            (0, 0, 0)
        );
        assert_eq!((c.azure.t_states, c.azure.logical_time_steps_lower), (0, 0));
        assert_eq!(c.ancilla_qubits, qubits - system);
    }
}

#[test]
fn impossible_registers_and_overflow_are_typed_refusals() {
    for (toffolis, qubits, system, field) in [
        (0, 4, 0, "counts.system_qubits"),
        (5, 4, 0, "counts.system_qubits"),
        (0, 3, 4, "counts.logical_qubits"),
        (9, 107, 108, "counts.logical_qubits"),
        (1, 2, 1, "counts.logical_qubits"),
        (1, 2, 2, "counts.logical_qubits"),
        (0, 0, 1, "counts.logical_qubits"),
    ] {
        match counts::analyze(toffolis, qubits, system) {
            Err(QError::InvalidInput { field: got, .. }) => assert_eq!(got, field),
            other => panic!("{toffolis} {qubits} {system}: {other:?}"),
        }
    }
    // The last Toffoli count whose T count fits, and the first that does not.
    let last = u64::MAX / 4;
    let c = counts::analyze(last, 3, 1).unwrap();
    assert_eq!(c.t_count, u64::MAX - 3);
    assert_eq!(c.width_layer_count, last);
    for toffolis in [last + 1, u64::MAX / 3, u64::MAX] {
        match counts::analyze(toffolis, 3320, 108) {
            Err(QError::Numeric { operation, message }) => {
                assert_eq!(operation, "logical counts");
                assert!(message.contains("no saturated count"), "{message}");
            }
            other => panic!("{toffolis}: {other:?}"),
        }
    }
}

#[test]
fn the_model_states_the_gadget_the_pin_and_every_omission() {
    let c = counts::analyze(7, 10, 4).unwrap();
    assert!(c.model.starts_with(METHOD));
    assert_eq!(c.azure.key_names, AZURE_KEY_NAMES);
    assert_eq!(c.azure.omitted, ["measurementCount"]);
    for phrase in [
        AZURE_KEY_NAMES,
        "no circuit is compiled",
        "a declared assumption",
        "were not checked against that release",
        "measurementCount is omitted, not zero",
        "arxiv.org/abs/2211.07629v1",
        "Eq. (D1)",
        "a LOWER bound on Eq. (D3)",
        "No Azure Quantum Resource Estimator run was made or compared",
        "nothing here enters an energy budget",
    ] {
        assert!(c.model.contains(phrase), "{phrase}");
    }
    // The same inputs give the same record, strings included.
    assert_eq!(counts::analyze(7, 10, 4).unwrap(), c);
}
