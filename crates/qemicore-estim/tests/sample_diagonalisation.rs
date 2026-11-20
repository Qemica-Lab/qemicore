//! Sample-based quantum diagonalisation against results that are exact by
//! construction.
//!
//! The system is water in the minimal basis, all seven orbitals and ten
//! electrons (`h2o_sto3g_full.fcidump`, written by PySCF for the interop
//! tests): a sector of 441 determinants, small enough for full CI by
//! `qemicore_corr::casci` and large enough that a few hundred shots of its
//! ground state do not return every determinant. The references are
//!
//! - **full CI**, which every batch energy lies above and which a sample
//!   holding the whole sector reproduces;
//! - **a dense eigensolve** of the Slater–Condon matrix over the space the
//!   result reports, which the Davidson energy of that space equals;
//! - **set inclusion**: a space that contains another has an energy no
//!   higher, which is what spin symmetrisation and every round after the
//!   first rely on.
//!
//! Samples are drawn here from `|c_I|²` of the full-CI vector, with a bit-flip
//! channel on top for the recovery tests: no circuit is involved.

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci;
use qemicore_estim::measure::derive_seed;
use qemicore_estim::sample_diagonalisation::{self as sqd, Options};
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

const WATER: &str =
    include_str!("../../qemicore-interop/tests/fixtures/pyscf/h2o_sto3g_full.fcidump");

/// The integrals of an FCIDUMP, every symmetry image written out. Enough of
/// the format for the fixture: one record per line after `&END`.
fn read_dump(text: &str) -> (ActiveHamiltonian, Sector) {
    let header = text.split("&END").next().expect("a header");
    let key = |name: &str| -> usize {
        let at = header.find(name).expect("key") + name.len();
        header[at..]
            .trim_start_matches(|c: char| c == '=' || c.is_whitespace())
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .expect("value")
            .parse()
            .expect("integer")
    };
    let n = key("NORB");
    let electrons = key("NELEC");
    let mut one_body = Matrix::square(n);
    let mut two_body = vec![0.0; n * n * n * n];
    let mut core_energy = 0.0;
    for line in text.split("&END").nth(1).expect("records").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 5 {
            continue;
        }
        let value: f64 = fields[0].parse().expect("value");
        let [i, j, k, l] = [1, 2, 3, 4].map(|f| fields[f].parse::<usize>().expect("index"));
        match (i, j, k, l) {
            (0, 0, 0, 0) => core_energy = value,
            (_, _, 0, 0) => {
                one_body.set(i - 1, j - 1, value);
                one_body.set(j - 1, i - 1, value);
            }
            _ => {
                let (i, j, k, l) = (i - 1, j - 1, k - 1, l - 1);
                for (a, b, c, d) in [
                    (i, j, k, l),
                    (j, i, k, l),
                    (i, j, l, k),
                    (j, i, l, k),
                    (k, l, i, j),
                    (l, k, i, j),
                    (k, l, j, i),
                    (l, k, j, i),
                ] {
                    two_body[((a * n + b) * n + c) * n + d] = value;
                }
            }
        }
    }
    let sector = Sector {
        alpha: electrons / 2,
        beta: electrons / 2,
    };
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
    let ctx = Ctx::new();
    let (h, sector) = read_dump(WATER);
    let exact = casci::run(&ctx, &h, sector).expect("full CI");
    (h, sector, exact)
}

/// `shots` outcomes of the state, as distinct outcomes with counts; each bit
/// then flipped independently with probability `flip`.
fn sample(reference: &casci::Reference, shots: u64, flip: f64, seed: u64) -> Vec<(u64, u64)> {
    let mut cumulative = Vec::with_capacity(reference.coefficients.len());
    let mut running = 0.0;
    for c in &reference.coefficients {
        running += c * c;
        cumulative.push(running);
    }
    let mut rng = SplitMix64::new(seed);
    let mut outcomes = Vec::with_capacity(usize::try_from(shots).unwrap());
    for _ in 0..shots {
        let r = rng.next_f64() * running;
        let at = cumulative
            .partition_point(|&c| c <= r)
            .min(cumulative.len() - 1);
        let mut state = reference.determinants[at];
        for bit in 0..14 {
            if rng.next_f64() < flip {
                state ^= 1 << bit;
            }
        }
        outcomes.push(state);
    }
    outcomes.sort_unstable();
    let mut counts: Vec<(u64, u64)> = Vec::new();
    for state in outcomes {
        match counts.last_mut() {
            Some((last, count)) if *last == state => *count += 1,
            _ => counts.push((state, 1)),
        }
    }
    counts
}

fn options(sector: Sector) -> Options {
    Options {
        samples_per_batch: 60,
        batches: 3,
        iterations: 1,
        ..Options::new(sector)
    }
}

#[test]
fn a_sample_holding_the_whole_sector_is_full_ci() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    assert_eq!(exact.determinants.len(), 441);
    let counts: Vec<(u64, u64)> = exact.determinants.iter().map(|&s| (s, 1)).collect();
    let out = sqd::run(
        &ctx,
        &h,
        sector,
        &counts,
        &Options {
            samples_per_batch: 441,
            batches: 1,
            iterations: 1,
            ..Options::new(sector)
        },
    )
    .expect("sqd");
    assert!(
        (out.solution.energy - exact.energy).abs() < 1e-10,
        "{} against {}",
        out.solution.energy,
        exact.energy
    );
    assert_eq!(out.state.determinants.len(), 441);
    assert_eq!(out.sector_dimension, 441);
    assert!(out.state.spin_squared.abs() < 1e-8);
    assert_eq!(out.shots, 441);
    assert_eq!(out.solution.cost.repetitions, 441);
    assert!(out.solution.error.is_none());
}

#[test]
fn samples_of_the_ground_state_give_energies_above_full_ci_that_fall_with_shots() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let mut previous = f64::INFINITY;
    for shots in [30, 300, 3000] {
        let counts = sample(&exact, shots, 0.0, 11);
        let out = sqd::run(
            &ctx,
            &h,
            sector,
            &counts,
            &Options {
                samples_per_batch: 1000,
                batches: 1,
                ..options(sector)
            },
        )
        .expect("sqd");
        let energy = out.solution.energy;
        assert!(
            energy >= exact.energy - 1e-12,
            "{shots}: {energy} below {}",
            exact.energy
        );
        // One batch takes every distinct outcome, and the outcomes of fewer
        // shots are a subset of those of more (one stream): nested spaces.
        assert!(
            energy <= previous + 1e-12,
            "{shots}: {energy} above {previous}"
        );
        previous = energy;

        // The Davidson energy of the reported space is its dense eigenvalue.
        let matrix =
            sci::hamiltonian_matrix(&ctx, &h, sector, &out.state.determinants).expect("matrix");
        let (values, _) = linalg::eigh(&ctx, &matrix).expect("dense");
        assert!(
            (values[0] + h.core_energy - energy).abs() < 1e-10,
            "{shots}: {} against {energy}",
            values[0] + h.core_energy
        );
        // Every valid outcome was postselected; none was recovered.
        let round = &out.rounds[0];
        assert_eq!(round.valid_shots, shots);
        assert_eq!(round.recovered_shots, 0);
    }
    // Thirty shots return Hartree–Fock alone (the whole correlation energy,
    // 4.9e-2, is missing); three thousand return 21 determinants, a space of
    // 100, within 3.3e-4 of full CI.
    assert!(
        previous - exact.energy < 1e-3,
        "{}",
        previous - exact.energy
    );
}

#[test]
fn recovery_repairs_noisy_outcomes_and_never_raises_the_energy() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts = sample(&exact, 400, 0.02, 5);
    let postselected = sqd::run(&ctx, &h, sector, &counts, &options(sector)).expect("one round");
    let recovered = sqd::run(
        &ctx,
        &h,
        sector,
        &counts,
        &Options {
            iterations: 3,
            ..options(sector)
        },
    )
    .expect("three rounds");
    // The first round is the same in both runs.
    assert_eq!(recovered.rounds[0], postselected.rounds[0]);
    let first = &recovered.rounds[0];
    assert!(
        first.valid_shots < 400,
        "the noise left every outcome valid"
    );
    for round in &recovered.rounds[1..] {
        assert!(round.recovered);
        assert_eq!(round.valid_shots + round.recovered_shots, 400);
        assert!(round.distinct >= first.distinct);
        for occupation in round
            .alpha_occupations
            .iter()
            .chain(&round.beta_occupations)
        {
            assert!((-1e-12..=1.0 + 1e-12).contains(occupation));
        }
        let electrons: f64 = round.alpha_occupations.iter().sum();
        assert!((electrons - sector.alpha as f64).abs() < 1e-9);
    }
    assert!(recovered.solution.energy <= postselected.solution.energy);
    assert!(recovered.solution.energy >= exact.energy - 1e-12);
    assert_eq!(recovered.rounds.len(), 3);
}

#[test]
fn spin_symmetrisation_enlarges_the_space_and_lowers_the_energy() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts = sample(&exact, 200, 0.0, 23);
    let symmetric = sqd::run(&ctx, &h, sector, &counts, &options(sector)).expect("symmetric");
    let plain = sqd::run(
        &ctx,
        &h,
        sector,
        &counts,
        &Options {
            spin_symmetrise: false,
            ..options(sector)
        },
    )
    .expect("plain");
    for (s, p) in symmetric.rounds[0]
        .batches
        .iter()
        .zip(&plain.rounds[0].batches)
    {
        assert_eq!(s.drawn, p.drawn);
        assert_eq!(s.alpha_strings, s.beta_strings);
        assert!(s.alpha_strings >= p.alpha_strings.max(p.beta_strings));
        assert!(s.energy <= p.energy + 1e-12);
    }
    assert!(symmetric.solution.energy >= exact.energy - 1e-12);
}

#[test]
fn the_result_does_not_depend_on_the_order_of_the_counts_or_the_threads() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts = sample(&exact, 300, 0.02, 9);
    // Batches smaller than the distinct outcomes, so that the draw matters.
    let small = Options {
        iterations: 2,
        samples_per_batch: 6,
        ..options(sector)
    };
    let run = |counts: &[(u64, u64)]| sqd::run(&ctx, &h, sector, counts, &small).expect("sqd");
    let forward = run(&counts);
    let mut shuffled = counts.clone();
    let mut rng = SplitMix64::new(derive_seed(1, 2, 3));
    for i in (1..shuffled.len()).rev() {
        let j = usize::try_from(rng.next_u64() % (i as u64 + 1)).unwrap();
        shuffled.swap(i, j);
    }
    let backward = run(&shuffled);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| run(&counts));
    for other in [&backward, &one] {
        assert_eq!(
            other.solution.energy.to_bits(),
            forward.solution.energy.to_bits()
        );
        assert_eq!(other.rounds, forward.rounds);
        assert_eq!(other.state.determinants, forward.state.determinants);
    }
    assert!(forward.rounds[0].distinct > small.samples_per_batch);
    let reseeded = sqd::run(&ctx, &h, sector, &counts, &Options { seed: 1, ..small }).expect("sqd");
    assert_ne!(
        reseeded.rounds, forward.rounds,
        "the seed draws the batches"
    );
}

#[test]
fn malformed_requests_are_refused() {
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let good = sample(&exact, 50, 0.0, 1);
    let refuse = |counts: &[(u64, u64)], options: &Options| {
        sqd::run(&ctx, &h, sector, counts, options).expect_err("refused")
    };
    let defaults = options(sector);
    // No counts, a zero count, a repeated outcome, an outcome off the register.
    refuse(&[], &defaults);
    refuse(&[(good[0].0, 0)], &defaults);
    refuse(&[good[0], good[0]], &defaults);
    refuse(&[(1 << 14, 1)], &defaults);
    // Nothing in the sector to postselect: one electron short in every outcome.
    refuse(&[(0b1, 3)], &defaults);
    // Options out of range.
    for bad in [
        Options {
            batches: 0,
            ..defaults
        },
        Options {
            iterations: 0,
            ..defaults
        },
        Options {
            samples_per_batch: 0,
            ..defaults
        },
        Options {
            batches: sqd::MAX_BATCHES + 1,
            ..defaults
        },
    ] {
        refuse(&good, &bad);
    }
    // A space above its ceiling.
    let tight = Options {
        space: sci::SpaceSettings {
            max_determinants: 2,
            ..sci::SpaceSettings::default()
        },
        ..defaults
    };
    refuse(&good, &tight);
    // Symmetrisation needs equal spin counts.
    let open = Sector { alpha: 5, beta: 4 };
    assert!(
        sqd::run(
            &ctx,
            &h,
            open,
            &[(0b01_0101_0101_0101 ^ 0b10, 1)],
            &Options::new(sector)
        )
        .is_err()
    );
}

/// **qiskit-addon-sqd on the same fixed space.** The fixture holds the 15
/// heaviest full-CI determinants of water and the energy
/// `qiskit_addon_sqd.fermion.solve_fermion` gives in the symmetrised product
/// of their spin strings (`tests/fixtures/qiskit_addon_sqd/README.md`).
/// Given those determinants once each, one batch takes them all and builds
/// the same 49-determinant space.
#[test]
fn a_fixed_space_matches_qiskit_addon_sqd() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/qiskit_addon_sqd/water_fixed_space.json"
    ))
    .expect("fixture");
    let ctx = Ctx::new();
    let (h, sector, exact) = water();
    let counts: Vec<(u64, u64)> = fixture["determinants"]
        .as_array()
        .expect("list")
        .iter()
        .map(|d| (d.as_u64().expect("determinant"), 1))
        .collect();
    let out = sqd::run(
        &ctx,
        &h,
        sector,
        &counts,
        &Options {
            samples_per_batch: 1000,
            batches: 1,
            iterations: 1,
            ..Options::new(sector)
        },
    )
    .expect("sqd");
    let theirs = fixture["energy"].as_f64().expect("energy");
    assert_eq!(
        out.state.determinants.len() as u64,
        fixture["space_dimension"].as_u64().unwrap()
    );
    assert!(
        (out.solution.energy - theirs).abs() < 1e-9,
        "{} against qiskit-addon-sqd {theirs}",
        out.solution.energy
    );
    assert!((out.state.spin_squared - fixture["spin_squared"].as_f64().unwrap()).abs() < 1e-7);
    assert!((exact.energy - fixture["full_ci_energy"].as_f64().unwrap()).abs() < 1e-9);
}
