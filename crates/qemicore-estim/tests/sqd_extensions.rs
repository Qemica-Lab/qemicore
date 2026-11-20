//! The additions to sample-based diagonalisation — individual-determinant
//! selection, the time-evolution sampler, imported counts and the
//! diagnostics — against exact diagonalisation.
//!
//! The systems are the CAS(4,4) Hamiltonian of water in STO-3G (8 qubits,
//! 36 determinants), the CAS(5e,4o) Hamiltonian of its cation (8 qubits,
//! the open-shell sector (3, 2), 24 determinants), minimal-basis H2 (4
//! qubits) and three orbitals with random integrals (6 qubits). Full CI is
//! `qemicore_corr::casci`, and the energy of any reported space is checked
//! against a dense eigensolve of the Slater–Condon matrix over it.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "bitwise comparisons, small test counts, tests that list their cases"
)]

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci;
use qemicore_estim::sample_diagonalisation::{
    self as sqd, BitOrder, Classical, DiagnosticOptions, KrylovOptions, Options, Origin, Reference,
    Selection, SpinOrbitals, Start,
};
use qemicore_estim::sector::{Simulator, Spins};
use qemicore_ops::{Complex, fock, jordan_wigner};
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::linalg;

const CAS44: &str =
    include_str!("../../qemicore-interop/tests/fixtures/pyscf/h2o_sto3g_cas44.fcidump");
const CATION: &str = include_str!("../../qemicore-props/tests/fixtures/h2o_cation_cas54.fcidump");
const QISKIT_COUNTS: &str = include_str!("fixtures/qiskit_counts/xx_plus_yy_counts.json");

fn dump(text: &str, sector: Sector) -> (ActiveHamiltonian, Sector) {
    let (one_body, two_body, core_energy, electrons) = support::read_fcidump(text);
    assert_eq!(electrons, sector.alpha + sector.beta);
    (
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy,
        },
        sector,
    )
}

fn water() -> (ActiveHamiltonian, Sector, casci::Reference) {
    let (h, sector) = dump(CAS44, Sector { alpha: 2, beta: 2 });
    let exact = casci::run(&Ctx::new(), &h, sector).unwrap();
    (h, sector, exact)
}

fn cation() -> (ActiveHamiltonian, Sector, casci::Reference) {
    let (h, sector) = dump(CATION, Sector { alpha: 3, beta: 2 });
    let exact = casci::run(&Ctx::new(), &h, sector).unwrap();
    (h, sector, exact)
}

/// `shots` determinants drawn from `|c|²` of a reference, as counts.
fn sample(reference: &casci::Reference, shots: usize, seed: u64) -> Vec<(u64, u64)> {
    let ctx = Ctx::new();
    let orbitals = (64 - reference.determinants.iter().max().unwrap().leading_zeros()).div_ceil(2);
    let sector = Sector {
        alpha: (reference.determinants[0] & 0x5555_5555_5555_5555).count_ones() as usize,
        beta: (reference.determinants[0] & 0xAAAA_AAAA_AAAA_AAAA).count_ones() as usize,
    };
    let simulator = Simulator::new(&ctx, orbitals as usize, sector).unwrap();
    let state = simulator
        .from_determinants(&ctx, &reference.determinants, &reference.coefficients)
        .unwrap();
    qemicore_estim::sector::counts(simulator.sample(&ctx, &state, shots, seed).unwrap())
}

fn one_batch(sector: Sector, samples: usize) -> Options {
    Options {
        samples_per_batch: samples,
        batches: 1,
        iterations: 1,
        ..Options::new(sector)
    }
}

/// The lowest eigenvalue of the Slater–Condon matrix over `determinants`,
/// core energy included.
fn dense_energy(h: &ActiveHamiltonian, sector: Sector, determinants: &[u64]) -> f64 {
    let ctx = Ctx::new();
    let matrix = sci::hamiltonian_matrix(&ctx, h, sector, determinants).unwrap();
    linalg::eigh(&ctx, &matrix).unwrap().0[0] + h.core_energy
}

fn field(error: QError) -> String {
    match error {
        QError::InvalidInput { field, .. } => field,
        other => panic!("{other}"),
    }
}

fn alpha_string(state: u64) -> u64 {
    (0..32).fold(0, |acc, p| acc | ((state >> (2 * p)) & 1) << p)
}

fn flipped(state: u64) -> u64 {
    let (a, b) = (alpha_string(state), alpha_string(state >> 1));
    (0..32).fold(0, |acc, p| {
        acc | ((b >> p) & 1) << (2 * p) | ((a >> p) & 1) << (2 * p + 1)
    })
}

#[test]
fn the_product_selection_is_the_existing_run_to_the_bit() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts = sample(&exact, 400, 3);
    let options = Options {
        samples_per_batch: 4,
        batches: 3,
        iterations: 2,
        seed: 5,
        ..Options::new(sector)
    };
    let old = sqd::run(&ctx, &h, sector, &counts, &options).unwrap();
    let new = sqd::run_with(&ctx, &h, sector, &counts, &options, Selection::Product).unwrap();
    assert_eq!(old.solution.energy.to_bits(), new.solution.energy.to_bits());
    assert_eq!(old.rounds, new.rounds);
    assert_eq!(old.state.determinants, new.state.determinants);
    assert_eq!(
        support::bits(&old.state.coefficients),
        support::bits(&new.state.coefficients)
    );
    assert_eq!(
        (old.best_round, old.best_batch),
        (new.best_round, new.best_batch)
    );
    assert_eq!(Selection::default(), Selection::Product);
}

#[test]
fn individual_determinants_give_a_subspace_of_the_product() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    // Every determinant once: full CI by either selection.
    let all: Vec<(u64, u64)> = exact.determinants.iter().map(|&s| (s, 1)).collect();
    let full = sqd::run_with(
        &ctx,
        &h,
        sector,
        &all,
        &one_batch(sector, 36),
        Selection::Determinants,
    )
    .unwrap();
    assert!((full.solution.energy - exact.energy).abs() < 1e-10);
    assert_eq!(full.state.determinants.len(), 36);

    for (shots, seed) in [(20, 1), (60, 2), (200, 3)] {
        let counts = sample(&exact, shots, seed);
        for symmetrise in [false, true] {
            let options = Options {
                spin_symmetrise: symmetrise,
                ..one_batch(sector, 1000)
            };
            let run = |selection| sqd::run_with(&ctx, &h, sector, &counts, &options, selection);
            let (product, single) = (
                run(Selection::Product).unwrap(),
                run(Selection::Determinants).unwrap(),
            );
            let batch = single.rounds[0].batches[0];
            // The space is the sampled determinants, closed under the spin
            // flip when asked, and nothing else.
            let mut expected: Vec<u64> = counts.iter().map(|&(s, _)| s).collect();
            if symmetrise {
                expected.extend(counts.iter().map(|&(s, _)| flipped(s)));
            }
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(single.state.determinants, expected);
            assert_eq!(batch.dimension, expected.len());
            assert!(batch.alpha_strings * batch.beta_strings >= batch.dimension);
            // It lies inside the product space, so its energy is no lower.
            assert!(
                expected
                    .iter()
                    .all(|s| product.state.determinants.binary_search(s).is_ok())
            );
            assert!(single.state.determinants.len() <= product.state.determinants.len());
            assert!(single.solution.energy >= product.solution.energy - 1e-10);
            assert!(product.solution.energy >= exact.energy - 1e-10);
            // And it is the dense eigenvalue of that space.
            let dense = dense_energy(&h, sector, &single.state.determinants);
            assert!(
                (single.solution.energy - dense).abs() < 1e-9,
                "{shots} shots: {} against {dense}",
                single.solution.energy
            );
        }
    }
    // Five determinants drawn are fewer than the product of their strings.
    let few = sample(&exact, 500, 13);
    assert_eq!(few.len(), 5);
    let options = Options {
        spin_symmetrise: false,
        ..one_batch(sector, 1000)
    };
    let single = sqd::run_with(&ctx, &h, sector, &few, &options, Selection::Determinants).unwrap();
    let product = sqd::run(&ctx, &h, sector, &few, &options).unwrap();
    assert!(single.state.determinants.len() < product.state.determinants.len());

    // An open-shell sector, where there is no symmetrisation to ask for.
    let (h, sector, exact) = cation();
    let counts = sample(&exact, 100, 4);
    let out = sqd::run_with(
        &ctx,
        &h,
        sector,
        &counts,
        &one_batch(sector, 1000),
        Selection::Determinants,
    )
    .unwrap();
    assert_eq!(out.state.determinants.len(), counts.len());
    assert!(out.solution.energy >= exact.energy - 1e-10);
    let dense = dense_energy(&h, sector, &out.state.determinants);
    assert!((out.solution.energy - dense).abs() < 1e-9);
    // The ceiling counts determinants, not a product of strings.
    let tight = Options {
        space: sci::SpaceSettings {
            max_determinants: counts.len() - 1,
            ..sci::SpaceSettings::default()
        },
        ..one_batch(sector, 1000)
    };
    assert!(matches!(
        sqd::run_with(&ctx, &h, sector, &counts, &tight, Selection::Determinants),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn time_evolved_samples_follow_the_exact_distribution() {
    let ctx = Ctx::new();
    let (h, sector, _) = water();
    let shots = 20_000;
    let options = KrylovOptions {
        dimension: 2,
        shots_per_state: shots,
        seed: 7,
        ..KrylovOptions::default()
    };
    let start = 0b0000_1111_u64;
    let out =
        sqd::sample_time_evolution(&ctx, &h, sector, Start::Determinant(start), &options).unwrap();
    // The default step is π over the width of the enclosure.
    let width = out.bounds.1 - out.bounds.0;
    assert!((out.time_step - std::f64::consts::PI / width).abs() < 1e-15);
    assert_eq!(out.shots, 2 * shots as u64);
    assert_eq!(out.sector_dimension, 36);
    // State 0 is the reference: one determinant, every shot.
    assert_eq!(
        (
            out.states[0].distinct,
            out.states[0].new_distinct,
            out.states[0].terms
        ),
        (1, 1, 0)
    );
    assert_eq!(out.states[0].survival, 1.0);
    assert!(out.states[1].survival < 1.0 && out.states[1].distinct > 1);
    assert!(out.states[1].truncation_bound <= 1e-10 / 2.0);
    assert!(out.states[1].norm_error.abs() < 1e-10);
    // State 1 against the spectral evolution of the Jordan–Wigner
    // Hamiltonian: every count within five standard deviations.
    let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
    let mut initial = vec![Complex::ZERO; 256];
    initial[start as usize] = Complex::ONE;
    let evolved = fock::evolve_exact(&ctx, &pauli, &initial, out.time_step).unwrap();
    let survival = evolved[start as usize].norm_sqr();
    // The step is evolved to half of the 1e-10 asked for.
    assert!((out.states[1].survival - survival).abs() < 1e-9);
    let mut seen = 0;
    for (word, amplitude) in evolved.iter().enumerate() {
        let p = amplitude.norm_sqr();
        let mut count = out
            .counts
            .binary_search_by_key(&(word as u64), |&(s, _)| s)
            .map_or(0, |at| out.counts[at].1);
        if word as u64 == start {
            count -= shots as u64;
        }
        seen += count;
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
        assert!(
            (count as f64 - shots as f64 * p).abs() <= 5.0 * sigma + 1e-9,
            "{word:#b}: {count} against {}",
            shots as f64 * p
        );
    }
    assert_eq!(seen, shots as u64);
}

#[test]
fn the_time_evolution_sampler_reaches_full_ci() {
    let ctx = Ctx::new();
    // Water CAS(4,4) from its Hartree–Fock determinant.
    let (h, sector, exact) = water();
    let hartree_fock = dense_energy(&h, sector, &[0b0000_1111]);
    let mut energies = Vec::new();
    let mut dimensions = Vec::new();
    for dimension in [1, 2, 4, 8] {
        let options = KrylovOptions {
            dimension,
            shots_per_state: 2000,
            seed: 11,
            ..KrylovOptions::default()
        };
        let samples =
            sqd::sample_time_evolution(&ctx, &h, sector, Start::Determinant(0b0000_1111), &options)
                .unwrap();
        // Every outcome is in the sector: nothing to recover.
        let out = sqd::run(&ctx, &h, sector, &samples.counts, &one_batch(sector, 1000)).unwrap();
        assert_eq!(out.rounds[0].valid_shots, samples.shots);
        energies.push(out.solution.energy);
        dimensions.push(out.state.determinants.len());
        // A longer Krylov space holds the shorter one's samples.
        assert_eq!(samples.states.len(), dimension);
        assert_eq!(
            samples.states.iter().map(|s| s.new_distinct).sum::<usize>(),
            samples.counts.len()
        );
    }
    println!(
        "water CAS(4,4): E_HF = {hartree_fock:.8}, E_FCI = {:.8}",
        exact.energy
    );
    for (d, (e, dim)) in [1, 2, 4, 8].iter().zip(energies.iter().zip(&dimensions)) {
        println!(
            "  d = {d}: {dim} determinants, E - E_FCI = {:.3e}",
            e - exact.energy
        );
    }
    // One state is the reference alone: the Hartree–Fock energy.
    assert!((energies[0] - hartree_fock).abs() < 1e-10);
    assert_eq!(dimensions[0], 1);
    // The spaces are nested, so the energy never rises, and it stays
    // above full CI.
    assert!(energies.windows(2).all(|w| w[1] <= w[0] + 1e-10));
    assert!(dimensions.windows(2).all(|w| w[1] >= w[0]));
    assert!(energies.iter().all(|&e| e >= exact.energy - 1e-10));
    // Eight states recover the correlation energy to a microhartree.
    assert!(
        energies[3] - exact.energy < 1e-6,
        "{}",
        energies[3] - exact.energy
    );
    assert!(hartree_fock - energies[3] > 1e-3);

    // Minimal-basis H2: two states are enough for the two determinants of
    // the ground state.
    let model = support::h2(&ctx);
    let h2 = ActiveHamiltonian {
        one_body: model.one_body,
        two_body: model.two_body,
        core_energy: 0.0,
    };
    let sector = Sector { alpha: 1, beta: 1 };
    let samples = sqd::sample_time_evolution(
        &ctx,
        &h2,
        sector,
        Start::Determinant(0b0011),
        &KrylovOptions {
            dimension: 2,
            // A longer step than the default, so that the doubly excited
            // determinant is seen in a few thousand shots.
            time_step: Some(3.0),
            shots_per_state: 4000,
            ..KrylovOptions::default()
        },
    )
    .unwrap();
    let out = sqd::run(&ctx, &h2, sector, &samples.counts, &one_batch(sector, 100)).unwrap();
    assert!((out.solution.energy - model.energy).abs() < 1e-10);

    // The open-shell cation from a vector start: its own leading
    // determinant, given as a one-term vector.
    let (h, sector, exact) = cation();
    let leading = exact
        .determinants
        .iter()
        .zip(&exact.coefficients)
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(&d, _)| d)
        .unwrap();
    let samples = sqd::sample_time_evolution(
        &ctx,
        &h,
        sector,
        Start::Vector {
            determinants: &[leading],
            coefficients: &[1.0],
        },
        &KrylovOptions {
            dimension: 8,
            shots_per_state: 2000,
            ..KrylovOptions::default()
        },
    )
    .unwrap();
    let out = sqd::run_with(
        &ctx,
        &h,
        sector,
        &samples.counts,
        &one_batch(sector, 1000),
        Selection::Determinants,
    )
    .unwrap();
    let gap = out.solution.energy - exact.energy;
    println!(
        "cation CAS(5e,4o): {} determinants, E - E_FCI = {gap:.3e}",
        out.state.determinants.len()
    );
    assert!((-1e-10..1e-4).contains(&gap), "{gap}");
}

#[test]
fn the_sampler_is_deterministic_and_its_states_do_not_depend_on_their_number() {
    let ctx = Ctx::new();
    let (h, sector, _) = water();
    let options = KrylovOptions {
        dimension: 5,
        shots_per_state: 300,
        seed: 21,
        ..KrylovOptions::default()
    };
    let run = |options: &KrylovOptions| {
        sqd::sample_time_evolution(&ctx, &h, sector, Start::Determinant(0b0000_1111), options)
            .unwrap()
    };
    let first = run(&options);
    assert_eq!(first, run(&options));
    assert_eq!(first, support::with_threads(1, || run(&options)));
    assert_eq!(first, support::with_threads(5, || run(&options)));
    assert_ne!(
        first.counts,
        run(&KrylovOptions {
            seed: 22,
            ..options
        })
        .counts
    );
    // The first three states of five are the three states of three.
    let shorter = run(&KrylovOptions {
        dimension: 3,
        ..options
    });
    assert_eq!(shorter.states[..], first.states[..3]);
    assert_eq!(shorter.time_step.to_bits(), first.time_step.to_bits());
}

#[test]
fn a_malformed_sampler_request_is_refused() {
    let ctx = Ctx::new();
    let (h, sector, _) = water();
    let good = KrylovOptions {
        shots_per_state: 10,
        ..KrylovOptions::default()
    };
    let refuse = |start: Start<'_>, options: &KrylovOptions| {
        field(sqd::sample_time_evolution(&ctx, &h, sector, start, options).unwrap_err())
    };
    let hf = Start::Determinant(0b0000_1111);
    for (options, name) in [
        (
            KrylovOptions {
                dimension: 0,
                ..good
            },
            "dimension",
        ),
        (
            KrylovOptions {
                dimension: sqd::MAX_KRYLOV_DIMENSION + 1,
                ..good
            },
            "dimension",
        ),
        (
            KrylovOptions {
                shots_per_state: 0,
                ..good
            },
            "shots_per_state",
        ),
        (
            KrylovOptions {
                time_step: Some(0.0),
                ..good
            },
            "time_step",
        ),
        (
            KrylovOptions {
                time_step: Some(f64::NAN),
                ..good
            },
            "time_step",
        ),
        (
            KrylovOptions {
                tolerance: 0.0,
                ..good
            },
            "tolerance",
        ),
        (
            KrylovOptions {
                tolerance: 2.0,
                ..good
            },
            "tolerance",
        ),
    ] {
        assert_eq!(
            refuse(hf, &options),
            format!("estim.sample_diagonalisation.krylov.{name}")
        );
    }
    // A start outside the sector, and a vector that is not normalised.
    assert_eq!(
        refuse(Start::Determinant(0b0001_0111), &good),
        "estim.sector.determinant"
    );
    assert_eq!(
        refuse(
            Start::Vector {
                determinants: &[0b0000_1111, 0b0011_1100],
                coefficients: &[1.0, 1.0],
            },
            &good
        ),
        "estim.sector.amplitudes"
    );
    // More shots in all than one run draws.
    assert!(matches!(
        sqd::sample_time_evolution(
            &ctx,
            &h,
            sector,
            hf,
            &KrylovOptions {
                dimension: 256,
                shots_per_state: usize::MAX / 2,
                ..good
            }
        ),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn diagnostics_count_the_sample_and_compare_it_with_a_classical_selection() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let reference = Reference {
        determinants: &exact.determinants,
        coefficients: &exact.coefficients,
    };
    let settings = DiagnosticOptions {
        origin: Origin::ClassicalState,
        selection: Selection::Product,
        classical: true,
        reference: Some(reference),
    };
    let options = one_batch(sector, 1000);
    let mut variations = Vec::new();
    for shots in [50, 500, 5000] {
        let counts = sample(&exact, shots, 13);
        let out = sqd::run(&ctx, &h, sector, &counts, &options).unwrap();
        let d = sqd::diagnose(&ctx, &h, sector, &counts, &out, &options, &settings).unwrap();
        // The counts, recounted.
        assert_eq!((d.shots, d.valid_shots), (shots as u64, shots as u64));
        assert_eq!(
            (d.distinct_outcomes, d.distinct_valid),
            (counts.len(), counts.len())
        );
        assert_eq!(d.sector_dimension, 36);
        assert!((d.sector_fraction - counts.len() as f64 / 36.0).abs() < 1e-15);
        let singletons = counts.iter().filter(|&&(_, c)| c == 1).count();
        assert_eq!(d.singletons, singletons);
        assert_eq!(d.unseen_probability, singletons as f64 / shots as f64);
        // The discovery curve rises to the distinct count and flattens.
        let last = d.discovery.last().unwrap();
        assert_eq!(last.shots, shots as u64);
        assert!((last.expected_distinct - counts.len() as f64).abs() < 1e-9);
        assert_eq!(last.new_per_shot, d.unseen_probability);
        assert_eq!(d.discovery[0].shots, 1);
        assert!((d.discovery[0].expected_distinct - 1.0).abs() < 1e-12);
        assert!(
            d.discovery
                .windows(2)
                .all(|w| w[0].expected_distinct < w[1].expected_distinct + 1e-12
                    && w[0].shots < w[1].shots)
        );
        assert!(
            d.discovery[..d.discovery.len() - 1]
                .windows(2)
                .all(|w| w[1].new_per_shot <= w[0].new_per_shot + 1e-12)
        );
        // The ladder ends on the space the run diagonalised and never
        // rises: its spaces are nested.
        let top = d.ladder.last().unwrap();
        assert_eq!(top.determinants, counts.len());
        assert_eq!(top.dimension, out.state.determinants.len());
        assert_eq!(top.energy.to_bits(), out.solution.energy.to_bits());
        assert_eq!(d.ladder[0].determinants, 1);
        assert!(
            d.ladder
                .windows(2)
                .all(|w| w[1].energy <= w[0].energy + 1e-10 && w[1].dimension >= w[0].dimension)
        );
        // The classical selection at the dimension of the sampled space.
        let Classical::Compared(c) = &d.classical else {
            panic!("{:?}", d.classical);
        };
        assert_eq!(c.sampled_dimension, out.state.determinants.len());
        assert_eq!(c.sampled_energy.to_bits(), out.solution.energy.to_bits());
        assert!(c.dimension <= c.sampled_dimension && c.dimension <= c.selected);
        // Heat-bath selection from the Aufbau determinant stays in its
        // spatial symmetry: it closes on 18 of the 36 determinants, which
        // hold the whole ground state, and is truncated only when the
        // sampled space is smaller than that.
        assert_eq!(c.dimension, c.sampled_dimension.min(c.selected));
        assert!(c.selected <= 18 && !c.complete);
        assert!(c.energy >= exact.energy - 1e-10);
        assert_eq!(c.difference, c.sampled_energy - c.energy);
        println!(
            "{shots} shots: {} distinct, space {} with E - E_FCI = {:.3e}; heat-bath at {} \
             (eps {:.1e}, {} selected): {:.3e}; new/shot {:.3e}",
            d.distinct_valid,
            c.sampled_dimension,
            c.sampled_energy - exact.energy,
            c.dimension,
            c.epsilon,
            c.selected,
            c.energy - exact.energy,
            d.unseen_probability
        );
        // Coverage of the full-CI state, recomputed from its amplitudes.
        let coverage = d.reference.unwrap();
        let weight_on = |determinants: &[u64]| -> f64 {
            exact
                .determinants
                .iter()
                .zip(&exact.coefficients)
                .filter(|(s, _)| determinants.binary_search(s).is_ok())
                .map(|(_, c)| c * c)
                .sum()
        };
        let sampled: Vec<u64> = counts.iter().map(|&(s, _)| s).collect();
        assert!((coverage.sampled_weight - weight_on(&sampled)).abs() < 1e-13);
        assert!((coverage.space_weight - weight_on(&out.state.determinants)).abs() < 1e-13);
        assert!(coverage.space_weight >= coverage.sampled_weight - 1e-13);
        assert!((0.0..=1.0).contains(&coverage.total_variation));
        variations.push(coverage.total_variation);
        // What was said about it.
        assert_eq!(d.origin, Origin::ClassicalState);
        assert_eq!(d.classically_produced, Some(true));
        assert!(d.statement.contains("produced classically"));
        assert!(d.statement.contains("Heat-bath selected CI truncated to"));
    }
    // More shots of the reference look more like the reference.
    assert!(variations[2] < variations[1] && variations[1] < variations[0]);
    assert!(variations[2] < 0.05, "{variations:?}");
}

#[test]
fn diagnostics_state_what_they_cannot_know() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    // The whole sector, once each: both selections are full CI and agree.
    let all: Vec<(u64, u64)> = exact.determinants.iter().map(|&s| (s, 1)).collect();
    let options = one_batch(sector, 36);
    let out = sqd::run(&ctx, &h, sector, &all, &options).unwrap();
    let imported = DiagnosticOptions {
        origin: Origin::Imported,
        selection: Selection::Product,
        classical: true,
        reference: None,
    };
    let d = sqd::diagnose(&ctx, &h, sector, &all, &out, &options, &imported).unwrap();
    assert_eq!(d.classically_produced, None);
    assert!(d.statement.contains("cannot tell"));
    assert!(d.reference.is_none());
    let Classical::Compared(c) = &d.classical else {
        panic!("{:?}", d.classical);
    };
    // The classical selection closes on the 18 determinants of the ground
    // state's symmetry, and those are enough for the full-CI energy.
    assert_eq!((c.dimension, c.selected, c.complete), (18, 18, false));
    assert!((c.energy - exact.energy).abs() < 1e-9);
    assert!(c.difference.abs() < 1e-9 && d.statement.contains("the two agree"));
    assert!((d.sector_fraction - 1.0).abs() < f64::EPSILON);
    // Every determinant was seen once: the estimate says the sample is far
    // from exhausted, which is what a uniform sample of 36 looks like.
    assert_eq!(d.unseen_probability, 1.0);

    // A simulated evolution is declared as one; no comparison when none is
    // asked for; individual selection builds the ladder its own way.
    let samples = sqd::sample_time_evolution(
        &ctx,
        &h,
        sector,
        Start::Determinant(0b0000_1111),
        &KrylovOptions {
            dimension: 4,
            shots_per_state: 500,
            ..KrylovOptions::default()
        },
    )
    .unwrap();
    let options = Options {
        spin_symmetrise: false,
        ..one_batch(sector, 1000)
    };
    let out = sqd::run_with(
        &ctx,
        &h,
        sector,
        &samples.counts,
        &options,
        Selection::Determinants,
    )
    .unwrap();
    let evolved = DiagnosticOptions {
        origin: Origin::SimulatedEvolution,
        selection: Selection::Determinants,
        classical: false,
        reference: None,
    };
    let d = sqd::diagnose(&ctx, &h, sector, &samples.counts, &out, &options, &evolved).unwrap();
    assert_eq!(d.classically_produced, Some(true));
    assert!(
        d.statement
            .contains("simulated exactly on a classical computer")
    );
    assert_eq!(d.classical, Classical::NotRequested);
    assert!(
        d.ladder
            .iter()
            .all(|rung| rung.dimension == rung.determinants)
    );
    assert_eq!(
        d.ladder.last().unwrap().energy.to_bits(),
        out.solution.energy.to_bits()
    );

    // Outcomes with the wrong electron count are counted apart.
    let mut noisy = sample(&exact, 200, 17);
    noisy.push((0b0000_0111, 9));
    noisy.sort_unstable();
    let options = one_batch(sector, 1000);
    let out = sqd::run(&ctx, &h, sector, &noisy, &options).unwrap();
    let d = sqd::diagnose(&ctx, &h, sector, &noisy, &out, &options, &imported).unwrap();
    assert_eq!((d.shots, d.valid_shots), (209, 200));
    assert_eq!(d.distinct_outcomes, d.distinct_valid + 1);

    // The diagnostics do not depend on the thread count.
    let again = support::with_threads(1, || {
        sqd::diagnose(&ctx, &h, sector, &noisy, &out, &options, &imported).unwrap()
    });
    assert_eq!(d, again);

    // A reference that is not a state of the sector is refused by name.
    for (determinants, coefficients) in [
        (vec![0b0000_1111_u64], vec![1.0, 0.0]),
        (vec![0b0000_0111], vec![1.0]),
        (vec![0b0000_1111, 0b0000_1111], vec![0.6, 0.8]),
        (vec![0b0000_1111], vec![0.0]),
    ] {
        let settings = DiagnosticOptions {
            reference: Some(Reference {
                determinants: &determinants,
                coefficients: &coefficients,
            }),
            ..imported
        };
        assert_eq!(
            field(sqd::diagnose(&ctx, &h, sector, &noisy, &out, &options, &settings).unwrap_err()),
            "estim.sample_diagonalisation.diagnostics.reference"
        );
    }
    // And counts the run itself would refuse.
    assert!(sqd::diagnose(&ctx, &h, sector, &[], &out, &options, &imported).is_err());
    assert!(sqd::diagnose(&ctx, &h, sector, &[(0b1, 3)], &out, &options, &imported).is_err());
}

/// A count dictionary written by Qiskit, in the alpha-then-beta register
/// and Qiskit's key order, against the sector simulator's probabilities
/// for the same circuit (`fixtures/qiskit_counts/README.md`).
#[test]
fn counts_written_by_qiskit_are_read_in_its_conventions() {
    let ctx = Ctx::new();
    let imported = sqd::import_counts(QISKIT_COUNTS, 3).unwrap();
    assert_eq!(imported.shots, 4096);
    assert_eq!(imported.qubits, 6);
    assert_eq!(imported.bit_order, BitOrder::QubitZeroLast);
    assert_eq!(imported.spin_orbitals, SpinOrbitals::AlphaThenBeta);
    assert!(
        imported
            .source
            .as_deref()
            .unwrap()
            .starts_with("qiskit 2.4.2")
    );
    // The same circuit here: α on orbitals 0, 1 and β on orbital 0, then
    // XXPlusYYGate(θ) moves an excitation with probability sin²(θ/2).
    let sector = Sector { alpha: 2, beta: 1 };
    let simulator = Simulator::new(&ctx, 3, sector).unwrap();
    let mut state = simulator.determinant(&ctx, 0b00_0111).unwrap();
    simulator
        .givens(&ctx, &mut state, Spins::Alpha, 1, 2, 0.5 * 1.1)
        .unwrap();
    simulator
        .givens(&ctx, &mut state, Spins::Beta, 0, 1, 0.5 * 2.0)
        .unwrap();
    let mut live = 0;
    for word in simulator.space().determinants() {
        let p = simulator.amplitude(&state, word).unwrap().norm_sqr();
        let count = imported
            .counts
            .binary_search_by_key(&word, |&(s, _)| s)
            .map_or(0, |at| imported.counts[at].1);
        let sigma = (4096.0 * p * (1.0 - p)).sqrt();
        assert!(
            (count as f64 - 4096.0 * p).abs() <= 5.0 * sigma + 1e-9,
            "{word:#b}: {count} against {}",
            4096.0 * p
        );
        live += usize::from(count > 0);
    }
    // Four outcomes, every one in the sector.
    assert_eq!((live, imported.counts.len()), (4, 4));
    // α{0,1} β{1}, the likeliest: bits 0, 2 and 3.
    assert_eq!(
        imported.counts.iter().max_by_key(|&&(_, c)| c).unwrap(),
        &(0b00_1101, 2072)
    );
}

#[test]
fn imported_counts_run_as_native_ones_in_every_spelling() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts = sample(&exact, 300, 23);
    let options = Options {
        samples_per_batch: 5,
        batches: 2,
        iterations: 2,
        ..Options::new(sector)
    };
    let native = sqd::run(&ctx, &h, sector, &counts, &options).unwrap();
    // The same counts written four ways.
    let key = |state: u64, order: BitOrder, layout: SpinOrbitals| -> String {
        let qubit_of = |bit: usize| match layout {
            SpinOrbitals::Interleaved => bit,
            // Bit 2p (α of p) is qubit p; bit 2p + 1 (β of p) is qubit 4 + p.
            SpinOrbitals::AlphaThenBeta => bit / 2 + 4 * (bit % 2),
        };
        let mut register = 0_u64;
        for bit in 0..8 {
            register |= (state >> bit & 1) << qubit_of(bit);
        }
        (0..8)
            .map(|position| {
                let qubit = match order {
                    BitOrder::QubitZeroLast => 7 - position,
                    BitOrder::QubitZeroFirst => position,
                };
                if register >> qubit & 1 == 1 { '1' } else { '0' }
            })
            .collect()
    };
    for (order, order_name) in [
        (BitOrder::QubitZeroLast, "qubit_0_last"),
        (BitOrder::QubitZeroFirst, "qubit_0_first"),
    ] {
        for (layout, layout_name) in [
            (SpinOrbitals::Interleaved, "interleaved"),
            (SpinOrbitals::AlphaThenBeta, "alpha_then_beta"),
        ] {
            let entries: Vec<String> = counts
                .iter()
                .rev()
                .map(|&(state, count)| format!("\"{}\": {count}", key(state, order, layout)))
                .collect();
            let text = format!(
                "{{\"schema\": \"qemicore.sqd-counts/1\", \"qubits\": 8, \"bit_order\": \
                 \"{order_name}\", \"spin_orbitals\": \"{layout_name}\", \"counts\": {{{}}}}}",
                entries.join(", ")
            );
            let imported = sqd::import_counts(&text, 4).unwrap();
            assert_eq!(imported.counts, counts, "{order_name}, {layout_name}");
            assert_eq!(imported.shots, 300);
            assert_eq!(imported.source, None);
            let out = sqd::run(&ctx, &h, sector, &imported.counts, &options).unwrap();
            assert_eq!(
                out.solution.energy.to_bits(),
                native.solution.energy.to_bits()
            );
            assert_eq!(out.rounds, native.rounds);
        }
    }
    // Hexadecimal keys are the integer whose bit j is qubit j.
    let entries: Vec<String> = counts
        .iter()
        .map(|&(state, count)| format!("\"{state:#x}\": {count}"))
        .collect();
    let text = format!(
        "{{\"schema\": \"qemicore.sqd-counts/1\", \"qubits\": 8, \"bit_order\": \
         \"qubit_0_first\", \"spin_orbitals\": \"interleaved\", \"source\": \"hex\", \
         \"counts\": {{{}}}}}",
        entries.join(", ")
    );
    let imported = sqd::import_counts(&text, 4).unwrap();
    assert_eq!(imported.counts, counts);
    assert_eq!(imported.source.as_deref(), Some("hex"));
}

#[test]
fn malformed_counts_are_refused_by_name() {
    let document = |schema: &str, qubits: &str, order: &str, layout: &str, counts: &str| {
        format!(
            "{{\"schema\": \"{schema}\", \"qubits\": {qubits}, \"bit_order\": \"{order}\", \
             \"spin_orbitals\": \"{layout}\", \"counts\": {counts}}}"
        )
    };
    let good = |counts: &str| {
        document(
            sqd::COUNTS_SCHEMA,
            "4",
            "qubit_0_last",
            "interleaved",
            counts,
        )
    };
    let refused = |text: &str| field(sqd::import_counts(text, 2).unwrap_err());
    let name = |part: &str| format!("estim.sample_diagonalisation.import.{part}");
    assert!(sqd::import_counts(&good("{\"0011\": 3}"), 2).is_ok());
    // Not JSON, a missing field, an unknown field, a count that is not a
    // non-negative integer.
    for text in [
        "counts: 0011 3".to_string(),
        "{\"schema\": \"qemicore.sqd-counts/1\", \"qubits\": 4}".to_string(),
        good("{\"0011\": 3}").replace("\"qubits\"", "\"shots\": 3, \"qubits\""),
        good("{\"0011\": 3.5}"),
        good("{\"0011\": -3}"),
        good("{\"0011\": \"3\"}"),
        good("[[\"0011\", 3]]"),
    ] {
        assert_eq!(refused(&text), name("json"), "{text}");
    }
    assert_eq!(
        refused(&document(
            "qemicore.sqd-counts/2",
            "4",
            "qubit_0_last",
            "interleaved",
            "{\"0011\": 3}"
        )),
        name("schema")
    );
    // A register that is not the Hamiltonian's.
    assert_eq!(
        refused(&document(
            sqd::COUNTS_SCHEMA,
            "6",
            "qubit_0_last",
            "interleaved",
            "{\"000011\": 3}"
        )),
        name("qubits")
    );
    assert_eq!(
        field(sqd::import_counts(&good("{\"0011\": 3}"), 40).unwrap_err()),
        name("qubits")
    );
    assert_eq!(
        refused(&document(
            sqd::COUNTS_SCHEMA,
            "4",
            "little",
            "interleaved",
            "{\"0011\": 3}"
        )),
        name("bit_order")
    );
    assert_eq!(
        refused(&document(
            sqd::COUNTS_SCHEMA,
            "4",
            "qubit_0_last",
            "blocked",
            "{\"0011\": 3}"
        )),
        name("spin_orbitals")
    );
    // Counts: none, a key of the wrong width or alphabet, a zero count, one
    // outcome twice under one spelling or two, a total past 64 bits.
    for counts in [
        "{}",
        "{\"011\": 3}",
        "{\"00112\": 3}",
        "{\"0a11\": 3}",
        "{\"0x1f\": 3}",
        "{\"0x\": 3}",
        "{\"0011\": 0}",
        "{\"0011\": 3, \"0011\": 4}",
        "{\"0011\": 3, \"0x3\": 4}",
        "{\"0011\": 18446744073709551615, \"0101\": 1}",
    ] {
        assert_eq!(refused(&good(counts)), name("counts"), "{counts}");
    }
}

/// A random three-orbital Hamiltonian, where no determinant dominates:
/// individual selection from a sample that holds the whole sector is full
/// CI, and the diagnostics say that the sector was exhausted.
#[test]
fn an_exhausted_sector_is_reported_as_one() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(77);
    let (one_body, two_body) = support::random_integrals(&mut rng, 3);
    let h = ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: -0.2,
    };
    let sector = Sector { alpha: 2, beta: 1 };
    let exact = casci::run(&ctx, &h, sector).unwrap();
    let counts = sample(&exact, 3000, 31);
    assert_eq!(counts.len(), 9);
    let options = one_batch(sector, 100);
    let out = sqd::run_with(&ctx, &h, sector, &counts, &options, Selection::Determinants).unwrap();
    assert!((out.solution.energy - exact.energy).abs() < 1e-10);
    let d = sqd::diagnose(
        &ctx,
        &h,
        sector,
        &counts,
        &out,
        &options,
        &DiagnosticOptions {
            origin: Origin::ClassicalState,
            selection: Selection::Determinants,
            classical: true,
            reference: Some(Reference {
                determinants: &exact.determinants,
                coefficients: &exact.coefficients,
            }),
        },
    )
    .unwrap();
    assert!((d.sector_fraction - 1.0).abs() < f64::EPSILON);
    assert_eq!((d.singletons, d.unseen_probability), (0, 0.0));
    let coverage = d.reference.unwrap();
    assert!((coverage.sampled_weight - 1.0).abs() < 1e-12);
    assert!((coverage.space_weight - 1.0).abs() < 1e-12);
    let Classical::Compared(c) = d.classical else {
        panic!("no comparison");
    };
    assert!(c.complete && c.difference.abs() < 1e-9);
}
