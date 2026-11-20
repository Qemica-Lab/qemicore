//! Selected CI against results that are exact by construction.
//!
//! No external number appears here: no published selected-CI or full-CI
//! energy is asserted. Every reference is one of
//!
//! - **The operator algebra.** `sci_support::operator_matrix` applies every
//!   term of the second-quantised Hamiltonian to every determinant with a
//!   fermion operator written in the test; it contains no Slater–Condon rule
//!   and none of the crate's code. Matrix elements, variational energies of
//!   a selected space, the selection criteria and the second-order sum are
//!   all recomputed from it.
//! - **Full CI.** `casci::run`, a dense eigensolve over the whole sector.
//! - **A two-level system**, whose second-order energy is `−t²/Δ`.
//! - **Theorems.** Nested spaces give energies that never rise; a space
//!   closed under the Hamiltonian is exact.

mod cc_support;
mod sci_support;

use cc_support::{Molecular, molecular, molecule};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci::{self, Criterion, SciResult, Settings};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use sci_support::{operator_matrix, random_hamiltonian, sector_determinants};

/// The Hamiltonian of every orbital above `frozen` core orbitals.
fn frozen_core(ctx: &Ctx, mol: &Molecular, frozen: usize) -> (ActiveHamiltonian, Sector) {
    let pairs = mol.occupied - frozen;
    let space = ActiveSpace {
        core: (0..frozen).collect(),
        active: (frozen..mol.nmo()).collect(),
        electrons: 2 * pairs,
    };
    let h = active::hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
        .expect("active Hamiltonian");
    (
        h,
        Sector {
            alpha: pairs,
            beta: pairs,
        },
    )
}

fn water(ctx: &Ctx, basis: &str) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), basis)
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn h4(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("H", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.8]),
        ("H", [0.0, 0.2, 3.9]),
        ("H", [0.3, 0.0, 5.6]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn settings(criterion: Criterion, epsilon: f64) -> Settings {
    Settings {
        criterion,
        epsilon_variational: epsilon,
        epsilon_perturbative: 0.0,
        residual_tolerance: 1e-10,
        ..Settings::default()
    }
}

fn select(h: &ActiveHamiltonian, sector: Sector, criterion: Criterion, epsilon: f64) -> SciResult {
    sci::run(&Ctx::new(), h, sector, &[], &settings(criterion, epsilon)).expect("sci")
}

/// A determinant with open shells of both spins: it overlaps every total
/// spin the sector holds, so the state found from it is the lowest of all.
fn open_shell_start(sector: Sector) -> u64 {
    let mut state = 0_u64;
    for p in 0..sector.alpha {
        state |= 1 << (2 * p);
    }
    for p in 0..sector.beta {
        // β electrons skip orbital 1, leaving it singly occupied.
        let orbital = if p == 0 { 0 } else { p + 1 };
        state |= 1 << (2 * orbital + 1);
    }
    state
}

#[test]
fn slater_condon_elements_equal_the_operator_algebra_for_every_pair() {
    let ctx = Ctx::new();
    let mut cases = vec![
        (random_hamiltonian(4, 3), Sector { alpha: 2, beta: 2 }),
        (random_hamiltonian(4, 5), Sector { alpha: 3, beta: 1 }),
        (random_hamiltonian(4, 7), Sector { alpha: 1, beta: 2 }),
        (random_hamiltonian(5, 9), Sector { alpha: 3, beta: 2 }),
        (random_hamiltonian(5, 11), Sector { alpha: 0, beta: 2 }),
    ];
    cases.push(frozen_core(&ctx, &h4(&ctx), 0));
    for (h, sector) in &cases {
        let n = h.one_body.rows();
        let states = sector_determinants(n, *sector);
        assert_eq!(
            states.len(),
            casci::dimension(n, *sector).expect("dimension")
        );
        let rules = sci::hamiltonian_matrix(&ctx, h, *sector, &states).expect("matrix");
        let algebra = operator_matrix(h, &states);
        let mut nonzero = 0;
        let mut negative = 0;
        for i in 0..states.len() {
            for j in 0..states.len() {
                let (ours, theirs) = (rules.get(i, j), algebra.get(i, j));
                assert!(
                    (ours - theirs).abs() < 1e-13,
                    "{:#b} {:#b}: {ours} against {theirs}",
                    states[i],
                    states[j]
                );
                assert_eq!(ours.to_bits(), rules.get(j, i).to_bits());
                if i != j && theirs.abs() > 1e-6 {
                    nonzero += 1;
                    negative += usize::from(theirs < 0.0);
                }
            }
        }
        // The comparison saw phases of both signs, not a matrix of zeros.
        assert!(nonzero > states.len() && negative > 0 && negative < nonzero);
    }
}

#[test]
fn with_no_threshold_it_is_full_ci_and_the_same_wavefunction() {
    let ctx = Ctx::new();
    let mut cases: Vec<(&str, ActiveHamiltonian, Sector, Vec<u64>)> = Vec::new();
    for (name, mol, frozen) in [
        ("H4", h4(&ctx), 0),
        ("LiH", lih(&ctx), 0),
        ("H2O", water(&ctx, "STO-3G"), 1),
        (
            "BeH2",
            molecular(
                &ctx,
                &molecule(
                    &[
                        ("Be", [0.0, 0.0, 0.0]),
                        ("H", [0.0, 0.0, 2.5]),
                        ("H", [0.0, 0.0, -2.5]),
                    ],
                    0,
                ),
                "STO-3G",
            ),
            1,
        ),
    ] {
        let (h, sector) = frozen_core(&ctx, &mol, frozen);
        cases.push((name, h, sector, Vec::new()));
    }
    for (seed, sector) in [
        (21, Sector { alpha: 2, beta: 2 }),
        (23, Sector { alpha: 3, beta: 2 }),
        (25, Sector { alpha: 3, beta: 1 }),
    ] {
        cases.push((
            "random",
            random_hamiltonian(5, seed),
            sector,
            vec![open_shell_start(sector)],
        ));
    }

    for (name, h, sector, start) in &cases {
        let n = h.one_body.rows();
        let exact = casci::run(&ctx, h, *sector).expect("full CI");
        for criterion in [Criterion::HeatBath, Criterion::Perturbative] {
            let result = sci::run(&ctx, h, *sector, start, &settings(criterion, 0.0)).expect("sci");
            assert!(
                (result.energy_variational - exact.energy).abs() < 1e-10,
                "{name} {criterion:?}: {} against {}",
                result.energy_variational,
                exact.energy
            );
            assert!(
                result.energy_pt2.abs() < f64::MIN_POSITIVE,
                "{name}: nothing is left to perturb"
            );
            assert_eq!(
                result.energy_total.to_bits(),
                result.energy_variational.to_bits()
            );
            assert_eq!(result.sector_dimension, exact.determinants.len() as u128);
            assert_eq!(
                result.complete,
                result.determinants.len() == exact.determinants.len()
            );
            if *name == "random" {
                // No symmetry: every determinant is connected and selected.
                assert!(result.complete, "{name}");
                assert_eq!(result.determinants, exact.determinants);
            }

            // The same state: selected amplitudes are full CI's up to one
            // global sign, and what was not selected has none.
            let mut overlap = 0.0;
            for (state, amplitude) in result.determinants.iter().zip(&result.coefficients) {
                let index = exact
                    .determinants
                    .binary_search(state)
                    .expect("in the sector");
                overlap += amplitude * exact.coefficients[index];
            }
            assert!(
                (overlap.abs() - 1.0).abs() < 1e-10,
                "{name}: overlap {overlap}"
            );
            for (state, amplitude) in exact.determinants.iter().zip(&exact.coefficients) {
                match result.determinants.binary_search(state) {
                    Ok(index) => assert!(
                        (result.coefficients[index] - overlap.signum() * amplitude).abs() < 1e-7
                    ),
                    Err(_) => assert!(amplitude.abs() < 1e-7, "{name}: {state:#b} {amplitude}"),
                }
            }

            // And the same one-particle density, by the dense module's own
            // contraction.
            let density = casci::one_particle_density(&ctx, n, *sector, &exact).expect("density");
            for (ours, theirs) in [
                (&result.density.alpha, &density.alpha),
                (&result.density.beta, &density.beta),
            ] {
                for (x, y) in ours.as_slice().iter().zip(theirs.as_slice()) {
                    assert!((x - y).abs() < 1e-7, "{name}");
                }
            }
            let electrons: f64 = result.natural_occupations.iter().sum();
            assert!((electrons - (sector.alpha + sector.beta) as f64).abs() < 1e-9);
            assert!(result.natural_occupations.windows(2).all(|w| w[0] >= w[1]));
        }
    }
}

#[test]
fn the_variational_energy_falls_with_the_threshold_and_pt2_brings_it_closer() {
    let ctx = Ctx::new();
    for (name, mol, frozen) in [
        ("LiH", lih(&ctx), 0),
        ("H2O", water(&ctx, "STO-3G"), 1),
        ("H4", h4(&ctx), 0),
    ] {
        let (h, sector) = frozen_core(&ctx, &mol, frozen);
        let exact = casci::run(&ctx, &h, sector).expect("full CI").energy;
        for criterion in [Criterion::HeatBath, Criterion::Perturbative] {
            // The perturbative criterion is an energy, the heat-bath one an
            // amplitude-weighted element: comparable thresholds differ.
            let thresholds: &[f64] = match criterion {
                Criterion::HeatBath => &[3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4],
                Criterion::Perturbative => &[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8],
            };
            let mut previous: Option<SciResult> = None;
            let mut improved = 0;
            for &epsilon in thresholds {
                let result = select(&h, sector, criterion, epsilon);
                let label = format!("{name} {criterion:?} {epsilon:e}");
                // Variational: above full CI. Not above a looser run either,
                // which is a theorem only when the spaces are nested — and
                // they are, as checked, for thresholds this far apart.
                assert!(result.energy_variational >= exact - 1e-10, "{label}");
                assert!(result.energy_pt2 <= 0.0, "{label}: {}", result.energy_pt2);
                assert!(result.smallest_denominator.is_none_or(|gap| gap > 0.1));
                if let Some(looser) = &previous {
                    assert!(
                        result.energy_variational <= looser.energy_variational + 1e-10,
                        "{label}"
                    );
                    assert!(result.determinants.len() >= looser.determinants.len());
                    assert!(
                        looser
                            .determinants
                            .iter()
                            .all(|state| result.determinants.binary_search(state).is_ok()),
                        "{label}: a tighter threshold keeps what a looser one selected"
                    );
                }
                // The second-order energy is closer to full CI than the
                // variational one, wherever there is anything to correct.
                let (bare, corrected) = (
                    (result.energy_variational - exact).abs(),
                    (result.energy_total - exact).abs(),
                );
                if bare > 1e-9 {
                    assert!(corrected < bare, "{label}: {corrected:e} against {bare:e}");
                    improved += 1;
                } else {
                    assert!(corrected < 1e-8, "{label}");
                }
                // Within one run the nested spaces only lower the energy.
                for pair in result.history.windows(2) {
                    assert!(pair[1].energy <= pair[0].energy + 1e-10, "{label}");
                    assert_eq!(pair[1].dimension, pair[0].dimension + pair[0].added);
                }
                assert_eq!(result.history.last().expect("history").added, 0);
                previous = Some(result);
            }
            assert!(improved >= 3, "{name} {criterion:?}: {improved}");
            let tightest = previous.expect("ran");
            assert!((tightest.energy_variational - exact).abs() < 1e-6);
        }
    }
}

/// What the test recomputes about a selected space from the operator
/// algebra alone.
struct Recomputed {
    /// Lowest eigenvalue of the Hamiltonian in the selected determinants.
    variational: f64,
    /// `Σ_a ⟨a|H|Ψ⟩² / (E − H_aa)` over every other determinant.
    second_order: f64,
    /// `max_a max_i |H_ai c_i|` over external `a`, selected `i`.
    largest_element: f64,
    /// `max_a ⟨a|H|Ψ⟩² / |E − H_aa|` over external `a`.
    largest_contribution: f64,
}

fn recompute(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector, result: &SciResult) -> Recomputed {
    let n = h.one_body.rows();
    let states = sector_determinants(n, sector);
    let dense = operator_matrix(h, &states);
    let position: Vec<usize> = result
        .determinants
        .iter()
        .map(|state| states.binary_search(state).expect("in the sector"))
        .collect();
    let d = position.len();
    let mut block = Matrix::square(d);
    for (i, &row) in position.iter().enumerate() {
        for (j, &column) in position.iter().enumerate() {
            let value = 0.5 * dense.get(row, column) + 0.5 * dense.get(column, row);
            block.set(i, j, value);
        }
    }
    let variational = linalg::eigh(ctx, &block).expect("eigh").0[0];
    let energy = result.energy_variational - result.core_energy;
    let mut out = Recomputed {
        variational,
        second_order: 0.0,
        largest_element: 0.0,
        largest_contribution: 0.0,
    };
    for (a, state) in states.iter().enumerate() {
        if result.determinants.binary_search(state).is_ok() {
            continue;
        }
        let mut coupling = 0.0;
        for (&i, amplitude) in position.iter().zip(&result.coefficients) {
            let term = dense.get(a, i) * amplitude;
            coupling += term;
            out.largest_element = out.largest_element.max(term.abs());
        }
        let gap = energy - dense.get(a, a);
        out.second_order += coupling * coupling / gap;
        out.largest_contribution = out
            .largest_contribution
            .max(coupling * coupling / gap.abs());
    }
    out
}

#[test]
fn energies_and_selection_are_what_the_operator_algebra_gives() {
    let ctx = Ctx::new();
    let mut cases = vec![
        (
            "random",
            random_hamiltonian(5, 31),
            Sector { alpha: 2, beta: 2 },
        ),
        (
            "random",
            random_hamiltonian(5, 33),
            Sector { alpha: 3, beta: 2 },
        ),
        (
            "random",
            random_hamiltonian(4, 35),
            Sector { alpha: 2, beta: 1 },
        ),
    ];
    let (h, sector) = frozen_core(&ctx, &h4(&ctx), 0);
    cases.push(("H4", h, sector));
    let (h, sector) = frozen_core(&ctx, &lih(&ctx), 0);
    cases.push(("LiH", h, sector));
    let mut partial = 0;
    for (name, h, sector) in &cases {
        for (criterion, epsilon) in [
            (Criterion::HeatBath, 6e-2),
            (Criterion::HeatBath, 1e-2),
            (Criterion::Perturbative, 3e-3),
            (Criterion::Perturbative, 1e-4),
        ] {
            let result = select(h, *sector, criterion, epsilon);
            let label = format!("{name} {sector:?} {criterion:?} {epsilon:e}");
            let check = recompute(&ctx, h, *sector, &result);
            // The variational energy is the lowest eigenvalue of the
            // selected block of the operator-algebra matrix.
            assert!(
                (result.energy_variational - result.core_energy - check.variational).abs() < 1e-10,
                "{label}"
            );
            // With ε₂ = 0 the correction is the whole second-order sum.
            assert!(
                (result.energy_pt2 - check.second_order).abs() < 1e-12,
                "{label}: {} against {}",
                result.energy_pt2,
                check.second_order
            );
            // The space is closed under its own criterion: nothing left
            // outside passes it.
            match criterion {
                Criterion::HeatBath => assert!(check.largest_element < epsilon, "{label}"),
                Criterion::Perturbative => {
                    assert!(check.largest_contribution < epsilon, "{label}");
                }
            }
            let outside = result.sector_dimension - result.determinants.len() as u128;
            assert!(result.external_determinants as u128 <= outside);
            if outside > 0 && result.determinants.len() > 1 {
                partial += 1;
                assert!(result.energy_pt2 < 0.0, "{label}");
            }
            let norm: f64 = result.coefficients.iter().map(|c| c * c).sum();
            assert!((norm - 1.0).abs() < 1e-12);
        }
    }
    assert!(
        partial >= 12,
        "most cases must be genuinely selected: {partial}"
    );
}

#[test]
fn a_two_level_system_has_its_closed_form_second_order_energy() {
    let ctx = Ctx::new();
    let (t, gap) = (0.05, 0.8);
    // One α electron in two orbitals: H = [[0, t], [t, Δ]], no interaction.
    let h = ActiveHamiltonian {
        one_body: Matrix::from_col_major(2, 2, vec![0.0, t, t, gap]).expect("matrix"),
        two_body: vec![0.0; 16],
        core_energy: -1.25,
    };
    let sector = Sector { alpha: 1, beta: 0 };
    // A threshold above t keeps the excited determinant outside.
    let outside = select(&h, sector, Criterion::HeatBath, 0.1);
    assert_eq!(outside.determinants, vec![0b01]);
    assert_eq!(outside.energy_variational.to_bits(), (-1.25_f64).to_bits());
    assert!((outside.energy_pt2 + t * t / gap).abs() < 1e-16);
    assert_eq!(outside.external_determinants, 1);
    assert_eq!(outside.smallest_denominator, Some(gap));
    assert!((outside.spin_squared - 0.75).abs() < 1e-15);
    // A threshold below t brings it in, and the answer is the eigenvalue.
    let inside = select(&h, sector, Criterion::HeatBath, 0.01);
    let exact = 0.5 * (gap - (gap * gap + 4.0 * t * t).sqrt());
    assert_eq!(inside.determinants, vec![0b01, 0b100]);
    assert!((inside.energy_variational + 1.25 - exact).abs() < 1e-14);
    assert!(inside.complete && inside.energy_pt2.abs() < f64::MIN_POSITIVE);
    assert!(inside.coefficients[0] > 0.99);

    // ε₂ screens individual terms: above |t·c| nothing is summed.
    let screened = sci::run(
        &ctx,
        &h,
        sector,
        &[],
        &Settings {
            epsilon_variational: 0.1,
            epsilon_perturbative: 0.06,
            ..Settings::default()
        },
    )
    .expect("sci");
    assert!(screened.energy_pt2.abs() < f64::MIN_POSITIVE);
    assert_eq!(screened.external_determinants, 0);
}

#[test]
fn the_order_of_starting_determinants_does_not_matter_and_spin_becomes_pure() {
    let ctx = Ctx::new();
    let (h, sector) = frozen_core(&ctx, &lih(&ctx), 0);
    // The closed-shell determinant and two pair excitations of it.
    let listed = [0b0000_0000_1111_u64, 0b0000_1100_0011, 0b0011_0000_0011];
    let run = |start: &[u64]| {
        sci::run(
            &ctx,
            &h,
            sector,
            start,
            &settings(Criterion::HeatBath, 3e-3),
        )
        .expect("sci")
    };
    let first = run(&listed);
    for other in [
        vec![listed[2], listed[0], listed[1]],
        vec![listed[1], listed[2], listed[0], listed[1], listed[0]],
    ] {
        let again = run(&other);
        assert_eq!(again.determinants, first.determinants);
        assert_eq!(
            again.energy_variational.to_bits(),
            first.energy_variational.to_bits()
        );
        assert_eq!(again.energy_pt2.to_bits(), first.energy_pt2.to_bits());
        assert!(
            again
                .coefficients
                .iter()
                .zip(&first.coefficients)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    // The supplied determinants are kept whether or not the criterion
    // would have chosen them.
    assert!(
        listed
            .iter()
            .all(|state| first.determinants.binary_search(state).is_ok())
    );

    // ⟨S²⟩ of a singlet: zero in a spin-complete space, and it gets there.
    let (h, sector) = frozen_core(
        &ctx,
        &molecular(
            &ctx,
            &molecule(&[("N", [0.0; 3]), ("N", [0.0, 0.0, 2.074])], 0),
            "STO-3G",
        ),
        2,
    );
    let spin: Vec<f64> = [3e-2, 3e-3, 1e-4, 0.0]
        .iter()
        .map(|&epsilon| select(&h, sector, Criterion::HeatBath, epsilon).spin_squared)
        .collect();
    assert!(
        spin[0] > 1e-4,
        "a loose space is spin-contaminated: {spin:?}"
    );
    assert!(spin.windows(2).all(|pair| pair[1] <= pair[0]), "{spin:?}");
    assert!(
        spin[3].abs() < 1e-9 && spin.iter().all(|&s| s > -1e-12),
        "{spin:?}"
    );
    // The same expectation value of a full-CI vector from the dense solver.
    let (h, sector) = frozen_core(&ctx, &lih(&ctx), 0);
    let exact = casci::run(&ctx, &h, sector).expect("full CI");
    let pure = sci::spin_squared(&ctx, 6, &exact.determinants, &exact.coefficients).expect("S²");
    assert!(pure.abs() < 1e-9, "{pure}");
}

#[test]
fn the_state_found_is_the_lowest_one_the_start_overlaps() {
    let ctx = Ctx::new();

    // Two electrons in two degenerate orbitals with exchange K > 0: the
    // triplet, J − K, is below every singlet, and full CI returns it.
    let (direct, pair, exchange, mixing) = (0.6, 0.4, 0.1, 0.05);
    let mut two_body = vec![0.0; 16];
    for (p, q, r, s, value) in [
        (0, 0, 0, 0, direct),
        (1, 1, 1, 1, direct),
        (0, 0, 1, 1, pair),
        (0, 1, 0, 1, exchange),
        (0, 0, 0, 1, mixing),
        (1, 1, 0, 1, mixing),
    ] {
        for (a, b, c, d) in [
            (p, q, r, s),
            (q, p, r, s),
            (p, q, s, r),
            (q, p, s, r),
            (r, s, p, q),
            (s, r, p, q),
            (r, s, q, p),
            (s, r, q, p),
        ] {
            two_body[((a * 2 + b) * 2 + c) * 2 + d] = value;
        }
    }
    let h = ActiveHamiltonian {
        one_body: Matrix::square(2),
        two_body,
        core_energy: 0.0,
    };
    let sector = Sector { alpha: 1, beta: 1 };
    let exact = casci::run(&ctx, &h, sector).expect("full CI");
    assert!((exact.energy - (pair - exchange)).abs() < 1e-14);
    // The lowest singlet, from the operator-algebra matrix: the lowest
    // eigenvector with ⟨S²⟩ = 0.
    let states = sector_determinants(2, sector);
    let (values, vectors) = linalg::eigh(&ctx, &operator_matrix(&h, &states)).expect("eigh");
    let singlet = (0..4)
        .find(|&k| {
            let vector: Vec<f64> = (0..4).map(|i| vectors.get(i, k)).collect();
            sci::spin_squared(&ctx, 2, &states, &vector)
                .expect("S²")
                .abs()
                < 1e-10
        })
        .expect("a singlet exists");
    assert!(values[singlet] > exact.energy + 0.05);

    // A closed-shell start is a singlet: the lowest singlet is the answer,
    // with every determinant selected and the triplet still below.
    let closed = sci::run(&ctx, &h, sector, &[], &settings(Criterion::HeatBath, 0.0)).expect("sci");
    assert!(closed.complete);
    assert!((closed.energy_variational - values[singlet]).abs() < 1e-12);
    assert!(closed.spin_squared.abs() < 1e-10);
    assert!(
        closed
            .states_below
            .iter()
            .all(|&e| (e - exact.energy).abs() < 1e-8)
    );
    // An open-shell start overlaps both multiplicities: the triplet.
    let open = sci::run(
        &ctx,
        &h,
        sector,
        &[0b1001],
        &settings(Criterion::HeatBath, 0.0),
    )
    .expect("sci");
    assert!((open.energy_variational - exact.energy).abs() < 1e-12);
    assert!((open.spin_squared - 2.0).abs() < 1e-10);
    assert!(open.states_below.is_empty());
}

#[test]
fn a_closed_shell_start_passes_the_quintet_of_stretched_nitrogen() {
    let ctx = Ctx::new();
    // The π space of stretched N2, CAS(4,4): a quintet with no weight on
    // the closed-shell determinant lies below that determinant's energy and
    // above the singlet ground state. The solver must pass it.
    let nitrogen = molecular(
        &ctx,
        &molecule(&[("N", [0.0; 3]), ("N", [0.0, 0.0, 3.2])], 0),
        "STO-3G",
    );
    let space = active::window(nitrogen.occupied, nitrogen.nmo(), 4, 4).expect("window");
    let h = active::hamiltonian(
        &ctx,
        &nitrogen.core,
        &nitrogen.eri,
        &nitrogen.coefficients,
        &space,
    )
    .expect("active Hamiltonian");
    let sector = Sector { alpha: 2, beta: 2 };
    let exact = casci::run(&ctx, &h, sector).expect("full CI");
    let ground = sci::spin_squared(&ctx, 4, &exact.determinants, &exact.coefficients).expect("S²");
    assert!(
        ground.abs() < 1e-10,
        "the ground state is a singlet: {ground}"
    );
    let dense = sci::hamiltonian_matrix(&ctx, &h, sector, &exact.determinants).expect("matrix");
    let (values, vectors) = linalg::eigh(&ctx, &dense).expect("eigh");
    let closed_shell = exact
        .determinants
        .binary_search(&0b1111)
        .expect("in the sector");
    let intruders = (1..values.len())
        .filter(|&k| {
            values[k] < dense.get(closed_shell, closed_shell)
                && vectors.get(closed_shell, k).abs() < 1e-10
        })
        .count();
    assert!(intruders >= 2, "{intruders} states to pass");
    for criterion in [Criterion::HeatBath, Criterion::Perturbative] {
        let result = sci::run(&ctx, &h, sector, &[], &settings(criterion, 0.0)).expect("sci");
        assert!(
            (result.energy_variational - exact.energy).abs() < 1e-10,
            "{criterion:?}: {} against {}",
            result.energy_variational,
            exact.energy
        );
        assert!(result.spin_squared.abs() < 1e-9);
        assert!(result.states_below.is_empty());
    }
}

#[test]
fn a_sector_beyond_the_dense_ceiling_converges_with_the_threshold() {
    let ctx = Ctx::new();
    // All fourteen electrons of N2 in ten orbitals: 120² = 14400
    // determinants. And water in 6-31G above a frozen core: 495² = 245025.
    let nitrogen = molecular(
        &ctx,
        &molecule(&[("N", [0.0; 3]), ("N", [0.0, 0.0, 2.074])], 0),
        "STO-3G",
    );
    for (name, mol, frozen, dimension, thresholds) in [
        (
            "N2/STO-3G",
            nitrogen,
            0,
            14_400_u128,
            &[3e-2, 1e-2, 3e-3, 1e-3, 3e-4][..],
        ),
        (
            "H2O/6-31G",
            water(&ctx, "6-31G"),
            1,
            245_025,
            &[3e-2, 1e-2, 3e-3, 1e-3][..],
        ),
    ] {
        let (h, sector) = frozen_core(&ctx, &mol, frozen);
        assert!(casci::dimension(h.one_body.rows(), sector).is_err());
        let runs: Vec<SciResult> = thresholds
            .iter()
            .map(|&epsilon| {
                sci::run(
                    &ctx,
                    &h,
                    sector,
                    &[],
                    &Settings {
                        epsilon_variational: epsilon,
                        epsilon_perturbative: 1e-7,
                        ..Settings::default()
                    },
                )
                .expect("sci")
            })
            .collect();
        println!("{name}: {dimension} determinants in the sector");
        println!(
            "  eps1      selected  external   E_var            E_PT2          E_var+PT2        <S2>"
        );
        for (epsilon, run) in thresholds.iter().zip(&runs) {
            println!(
                "  {epsilon:<8.0e}  {:>8}  {:>8}  {:>15.9}  {:>13.9}  {:>15.9}  {:.1e}",
                run.determinants.len(),
                run.external_determinants,
                run.energy_variational + mol.nuclear,
                run.energy_pt2,
                run.energy_total + mol.nuclear,
                run.spin_squared
            );
        }
        let last = runs.last().expect("ran");
        assert_eq!(last.sector_dimension, dimension);
        assert!(!last.complete && (last.determinants.len() as u128) < dimension / 10);
        // Correlation is recovered: below the Hartree–Fock determinant.
        assert!(
            last.energy_variational < mol.scf_electronic - 0.05,
            "{name}"
        );
        for pair in runs.windows(2) {
            // The variational energy and the size of what is left both fall
            // monotonically as the threshold does.
            assert!(
                pair[1].energy_variational < pair[0].energy_variational,
                "{name}"
            );
            assert!(
                pair[1].energy_pt2.abs() < pair[0].energy_pt2.abs(),
                "{name}"
            );
            assert!(pair[1].energy_pt2 < 0.0);
            assert!(pair[1].determinants.len() > pair[0].determinants.len());
        }
        // The corrected energy has converged an order tighter than the
        // variational one at every threshold, measured against the tightest.
        for run in &runs[..runs.len() - 1] {
            let bare = (run.energy_variational - last.energy_variational).abs();
            let corrected = (run.energy_total - last.energy_total).abs();
            assert!(
                corrected < 0.25 * bare,
                "{name}: {corrected:e} against {bare:e}"
            );
        }
        // The first determinant is the Hartree–Fock one, with its energy.
        assert!(
            (runs[0].history[0].energy - mol.scf_electronic).abs() < 1e-8,
            "{name}"
        );
    }
}

/// A fixed space is diagonalised as given: on the whole sector this is full
/// CI, and on a subset of it the energy is the lowest eigenvalue of the
/// operator-algebra matrix over that subset that the guess overlaps —
/// for these closed-shell-dominated problems, the lowest of all. Its
/// density is that of the returned vector.
#[test]
fn a_fixed_space_is_diagonalised_as_given() {
    let ctx = Ctx::new();
    for (seed, sector) in [
        (13, Sector { alpha: 2, beta: 2 }),
        (17, Sector { alpha: 3, beta: 2 }),
    ] {
        let h = random_hamiltonian(5, seed);
        let n = h.one_body.rows();
        let all = sector_determinants(n, sector);
        let exact = casci::run(&ctx, &h, sector).expect("full CI");
        let whole = sci::diagonalise_space(&ctx, &h, sector, &all, &sci::SpaceSettings::default())
            .expect("whole sector");
        assert!((whole.energy - exact.energy).abs() < 1e-10, "{seed}");
        assert_eq!(whole.determinants, all);
        assert_eq!(whole.sector_dimension, all.len() as u128);

        // Every third determinant, given out of order and with repeats.
        let mut subset: Vec<u64> = all.iter().copied().step_by(3).collect();
        let given: Vec<u64> = subset.iter().rev().chain(subset.iter()).copied().collect();
        let found =
            sci::diagonalise_space(&ctx, &h, sector, &given, &sci::SpaceSettings::default())
                .expect("subset");
        subset.sort_unstable();
        assert_eq!(found.determinants, subset);
        let (values, _) = linalg::eigh(&ctx, &operator_matrix(&h, &subset)).expect("dense");
        assert!(
            (found.energy - h.core_energy - values[0]).abs() < 1e-10,
            "{seed}: {} against {}",
            found.energy - h.core_energy,
            values[0]
        );
        assert!(found.energy >= exact.energy - 1e-12, "variational");
        let norm: f64 = found.coefficients.iter().map(|c| c * c).sum();
        assert!((norm - 1.0).abs() < 1e-12);
        let electrons: f64 = (0..n)
            .map(|p| found.density.alpha.get(p, p) + found.density.beta.get(p, p))
            .sum();
        assert!((electrons - (sector.alpha + sector.beta) as f64).abs() < 1e-10);

        // The same start with a criterion that adds nothing: the same energy.
        let settings = Settings {
            epsilon_variational: f64::MAX,
            ..Settings::default()
        };
        let selected = sci::run(&ctx, &h, sector, &given, &settings).expect("sci");
        assert_eq!(
            selected.energy_variational.to_bits(),
            found.energy.to_bits()
        );
    }
    let h = random_hamiltonian(4, 3);
    let sector = Sector { alpha: 2, beta: 2 };
    for bad in [vec![], vec![0b0101_u64]] {
        assert!(
            sci::diagonalise_space(&ctx, &h, sector, &bad, &sci::SpaceSettings::default()).is_err()
        );
    }
}
