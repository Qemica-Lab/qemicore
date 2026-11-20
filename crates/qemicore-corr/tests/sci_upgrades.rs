//! The selected-CI options beyond the default calculation, each against
//! what it must reproduce: the batched second-order sum against the one held
//! in memory, bit for bit; the sampled tail against the
//! deterministic sum it estimates, within its own error, and against
//! itself for a seed; the extrapolation against full CI; and the spin
//! closure against the spin it must make pure; the two-particle density
//! against the dense solver's and against the variational energy.
//!
//! No external number appears here. References are the default calculation
//! of `sci::run`, which `sci_exact.rs` ties to the operator algebra, and
//! full CI by `casci::run`.

mod cc_support;
mod sci_support;

use cc_support::{Molecular, molecular, molecule};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf;
use qemicore_corr::sci::{self, Criterion, Options, SciResult, Semistochastic, Settings};
use sci_support::random_hamiltonian;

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

fn nitrogen(ctx: &Ctx) -> Molecular {
    let atoms = [("N", [0.0; 3]), ("N", [0.0, 0.0, 2.074])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Every number of two results, bit for bit.
fn assert_identical(a: &SciResult, b: &SciResult, what: &str) {
    assert_eq!(a.determinants, b.determinants, "{what}");
    assert_eq!(a.history, b.history, "{what}");
    assert_eq!(a.hamiltonian_entries, b.hamiltonian_entries, "{what}");
    assert_eq!(a.external_determinants, b.external_determinants, "{what}");
    assert_eq!(
        a.energy_variational.to_bits(),
        b.energy_variational.to_bits(),
        "{what}"
    );
    assert_eq!(a.energy_pt2.to_bits(), b.energy_pt2.to_bits(), "{what}");
    assert_eq!(a.energy_total.to_bits(), b.energy_total.to_bits(), "{what}");
    assert_eq!(a.spin_squared.to_bits(), b.spin_squared.to_bits(), "{what}");
    assert_eq!(
        a.residual_norm.to_bits(),
        b.residual_norm.to_bits(),
        "{what}"
    );
    assert_eq!(
        a.smallest_denominator.map(f64::to_bits),
        b.smallest_denominator.map(f64::to_bits),
        "{what}"
    );
    assert!(same_bits(&a.coefficients, &b.coefficients), "{what}");
    assert!(
        same_bits(&a.natural_occupations, &b.natural_occupations),
        "{what}"
    );
    assert!(same_bits(&a.states_below, &b.states_below), "{what}");
}

fn batched(batch: usize) -> Options {
    Options {
        pt2_batch: Some(batch),
        ..Options::default()
    }
}

/// The second-order sum in batches is the sum held in memory: the same
/// energy, count and smallest denominator to the bit at every batch size,
/// on any number of threads.
#[test]
fn the_batched_second_order_sum_is_the_unbatched_one_bit_for_bit() {
    let ctx = Ctx::new();
    let (n2, n2_sector) = frozen_core(&ctx, &nitrogen(&ctx), 0);
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "6-31G"), 1);
    let open = Sector { alpha: 3, beta: 2 };
    let cases: Vec<(&str, ActiveHamiltonian, Sector, Criterion, f64, f64)> = vec![
        ("N2/STO-3G", n2, n2_sector, Criterion::HeatBath, 3e-3, 1e-7),
        (
            "H2O/6-31G",
            h2o,
            h2o_sector,
            Criterion::HeatBath,
            1e-2,
            1e-7,
        ),
        (
            "random (3,2) of 6",
            random_hamiltonian(6, 29),
            open,
            Criterion::HeatBath,
            5e-2,
            0.0,
        ),
        (
            "random (3,2) of 6 CIPSI",
            random_hamiltonian(6, 31),
            open,
            Criterion::Perturbative,
            1e-3,
            0.0,
        ),
    ];
    println!("  case                      selected  external     batch  batches  passes");
    for (name, h, sector, criterion, epsilon, screen) in &cases {
        let settings = Settings {
            criterion: *criterion,
            epsilon_variational: *epsilon,
            epsilon_perturbative: *screen,
            ..Settings::default()
        };
        let whole = sci::run(&ctx, h, *sector, &[], &settings).expect("sci");
        let external = whole.external_determinants;
        assert!(external > 100 && whole.energy_pt2 < 0.0, "{name}");
        assert_eq!((whole.pt2_batches, whole.pt2_passes), (1, 1), "{name}");
        for batch in [
            1,
            7,
            100,
            external / 8,
            external - 1,
            external,
            external + 1,
            usize::MAX,
        ] {
            // A batch costs an expansion: keep their number small.
            if external / batch > 40 && external > 1000 {
                continue;
            }
            let parts =
                sci::run_with(&ctx, h, *sector, &[], &settings, &batched(batch)).expect("batched");
            assert_identical(&whole, &parts, &format!("{name}, batches of {batch}"));
            println!(
                "  {name:<24}  {:>8}  {external:>8}  {batch:>8}  {:>7}  {:>6}",
                whole.determinants.len(),
                parts.pt2_batches,
                parts.pt2_passes
            );
            // No batch holds more than its ceiling, so there are at least
            // this many; one that fits everything is one expansion.
            assert!(parts.pt2_batches >= external.div_ceil(batch), "{name}");
            assert!(parts.pt2_passes >= parts.pt2_batches, "{name}");
            // Cutting at the median wastes at most one expansion a cut.
            assert!(parts.pt2_passes < 2 * parts.pt2_batches, "{name}");
            if batch >= external {
                assert_eq!((parts.pt2_batches, parts.pt2_passes), (1, 1), "{name}");
            } else {
                assert!(parts.pt2_batches > 1, "{name}");
            }
        }
        // The thread count does not enter.
        for threads in [1, 8] {
            let pooled = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    sci::run_with(&ctx, h, *sector, &[], &settings, &batched(external / 6 + 1))
                        .expect("batched")
                });
            assert_identical(&whole, &pooled, &format!("{name}, {threads} threads"));
        }
    }
}

/// Batches are what bounds the memory of the stage: a calculation whose
/// external space passes `max_external`, or whose map does not fit the
/// memory budget, is refused whole and runs in batches, to the same energy.
#[test]
fn batches_bound_the_memory_of_the_second_order_sum() {
    let ctx = Ctx::new();
    let (h, sector) = frozen_core(&ctx, &water(&ctx, "6-31G"), 1);
    let settings = Settings {
        epsilon_variational: 1e-3,
        epsilon_perturbative: 1e-7,
        ..Settings::default()
    };
    let whole = sci::run(&ctx, &h, sector, &[], &settings).expect("sci");
    assert!(whole.external_determinants > 40_000);

    // A ceiling the external space passes.
    let capped = Settings {
        max_external: 4096,
        ..settings
    };
    let error = sci::run(&ctx, &h, sector, &[], &capped).expect_err("over the ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    let parts = sci::run_with(&ctx, &h, sector, &[], &capped, &batched(4096)).expect("batched");
    assert_identical(&whole, &parts, "past max_external");
    assert!(parts.pt2_batches >= 11);

    // A memory budget the map of the whole external space does not fit:
    // 64 bytes for each determinant the sector holds outside the space,
    // 15 MiB here, where a batch of 4096 is a quarter of a mebibyte.
    let limit = 12 << 20;
    let starved = Ctx::new().with_memory_limit(limit);
    let error = sci::run(&starved, &h, sector, &[], &settings).expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let parts = sci::run_with(&starved, &h, sector, &[], &settings, &batched(4096)).expect("fits");
    assert_identical(&whole, &parts, "within the budget");
    assert_eq!(starved.memory().used(), 0);

    // The bound a plan prices follows: with the selected space capped
    // where it closed, the external map is the larger alternative of the
    // third term and batches replace it by the eigensolver's subspace.
    let closed = Settings {
        max_determinants: whole.determinants.len(),
        ..settings
    };
    let orbitals = h.one_body.rows();
    let unbatched = sci::workspace_bytes(orbitals, sector, &closed).expect("bound");
    let in_batches =
        sci::workspace_bytes_with(orbitals, sector, &closed, &batched(4096)).expect("bound");
    // The bound allows the external map every determinant of the sector
    // but one, the smallest space a run could have selected from.
    let outside = whole.sector_dimension - 1;
    let subspace = 53 * 8 * whole.determinants.len() as u128;
    assert_eq!(
        u128::from(unbatched - in_batches),
        64 * outside - subspace,
        "{unbatched} against {in_batches}"
    );

    // A batch of nothing is not a batch.
    let error = sci::run_with(&ctx, &h, sector, &[], &settings, &batched(0)).expect_err("empty");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("corr.sci.pt2_batch"), "{error}");
    assert!(sci::workspace_bytes_with(orbitals, sector, &settings, &batched(0)).is_err());
}

fn sampled(plan: Semistochastic) -> Options {
    Options {
        pt2_tail: Some(plan),
        ..Options::default()
    }
}

/// The semistochastic second-order energy estimates the deterministic one:
/// its deterministic part is the sum at the looser screen to the bit, and
/// the whole lies within three of its own standard errors of the sum at
/// the tight screen for every seed tried, where the tail it samples is
/// many standard errors large.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of cases and seeds, and everything the result reports about each"
)]
fn a_sampled_tail_is_within_three_standard_errors_of_the_deterministic_sum() {
    let ctx = Ctx::new();
    let (n2, n2_sector) = frozen_core(&ctx, &nitrogen(&ctx), 0);
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "6-31G"), 1);
    println!(
        "  case        seed  E_PT2 exact     E_D(eps_d)      tail            std error   \
         deviation/sigma"
    );
    for (name, h, sector, epsilon, loose, draws, samples, seeds) in [
        (
            "N2/STO-3G",
            &n2,
            n2_sector,
            1e-2,
            2e-3,
            60,
            600,
            &[1_u64, 2, 3, 5, 8][..],
        ),
        (
            "H2O/6-31G",
            &h2o,
            h2o_sector,
            3e-2,
            3e-3,
            60,
            100,
            &[1_u64, 2][..],
        ),
    ] {
        let tight = Settings {
            epsilon_variational: epsilon,
            epsilon_perturbative: 1e-7,
            ..Settings::default()
        };
        let exact = sci::run(&ctx, h, sector, &[], &tight).expect("sci");
        assert!(exact.pt2_tail.is_none() && exact.budget.terms.len() == 1);
        let coarse = sci::run(
            &ctx,
            h,
            sector,
            &[],
            &Settings {
                epsilon_perturbative: loose,
                ..tight
            },
        )
        .expect("sci");
        // What the samples have to recover.
        let missing = exact.energy_pt2 - coarse.energy_pt2;
        assert!(missing < -1e-4, "{name}: {missing:e}");
        assert!(draws < exact.determinants.len(), "{name}");

        for &seed in seeds {
            let plan = Semistochastic {
                epsilon_deterministic: loose,
                draws,
                samples,
                seed,
            };
            let result = sci::run_with(&ctx, h, sector, &[], &tight, &sampled(plan)).expect("sci");
            let tail = result.pt2_tail.expect("a tail was asked for");
            // The variational stage is untouched.
            assert_eq!(
                result.energy_variational.to_bits(),
                exact.energy_variational.to_bits()
            );
            assert_eq!(result.determinants, exact.determinants);
            // The report: the seed, the counts, the screen, the parts.
            assert_eq!(
                (tail.seed, tail.samples, tail.draws),
                (seed, samples, draws)
            );
            assert_eq!(tail.epsilon_deterministic.to_bits(), loose.to_bits());
            assert_eq!(tail.deterministic.to_bits(), coarse.energy_pt2.to_bits());
            assert_eq!(result.external_determinants, coarse.external_determinants);
            assert_eq!(
                result.energy_pt2.to_bits(),
                (tail.deterministic + tail.correction).to_bits()
            );
            assert_eq!(
                result.energy_total.to_bits(),
                (result.energy_variational + result.energy_pt2).to_bits()
            );
            assert!(tail.largest_sample > 0 && tail.largest_sample <= exact.external_determinants);
            // The error is carried in the budget beside the method term.
            let terms = result.budget.terms;
            assert_eq!(terms.len(), 2);
            assert_eq!(terms[1].plus.to_bits(), tail.standard_error.to_bits());
            assert!(
                terms[1]
                    .source
                    .as_deref()
                    .is_some_and(|text| text.contains(&format!("seed {seed}")))
            );

            let deviation = (result.energy_pt2 - exact.energy_pt2) / tail.standard_error;
            println!(
                "  {name}  {seed:>4}  {:>14.9}  {:>14.9}  {:>14.9}  {:>10.2e}  {deviation:>6.2}",
                exact.energy_pt2, tail.deterministic, tail.correction, tail.standard_error
            );
            assert!(tail.standard_error > 0.0 && tail.standard_error.is_finite());
            assert!(deviation.abs() <= 3.0, "{name}, seed {seed}: {deviation}");
            // Not a trivial agreement: the tail is resolved, and without
            // it the deterministic part alone is far outside the error.
            assert!(
                missing.abs() > 5.0 * tail.standard_error,
                "{name}, seed {seed}: {missing:e} against {:e}",
                tail.standard_error
            );
        }
    }
}

/// A seed fixes the sampled energy to the bit, on any number of threads;
/// another seed gives another sample.
#[test]
fn a_seed_reproduces_its_sampled_energy_bit_for_bit_on_any_number_of_threads() {
    let ctx = Ctx::new();
    let (h, sector) = frozen_core(&ctx, &nitrogen(&ctx), 0);
    let settings = Settings {
        epsilon_variational: 1e-3,
        epsilon_perturbative: 1e-7,
        ..Settings::default()
    };
    let plan = Semistochastic {
        epsilon_deterministic: 1e-5,
        // More distinct determinants than one parallel block of the
        // expansion, where a scheduling dependence would show.
        draws: 2000,
        samples: 6,
        seed: 20_170_316,
    };
    let on = |threads: usize, plan: Semistochastic| -> SciResult {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                sci::run_with(&ctx, &h, sector, &[], &settings, &sampled(plan)).expect("sci")
            })
    };
    let one = on(1, plan);
    assert!(one.determinants.len() > 400);
    let tail = one.pt2_tail.expect("tail");
    assert!(tail.standard_error > 0.0);
    for threads in [1, 2, 8] {
        let again = on(threads, plan);
        assert_identical(&one, &again, &format!("{threads} threads"));
        assert_eq!(again.pt2_tail, one.pt2_tail, "{threads} threads");
        let other = again.pt2_tail.expect("tail");
        assert_eq!(other.correction.to_bits(), tail.correction.to_bits());
        assert_eq!(
            other.standard_error.to_bits(),
            tail.standard_error.to_bits()
        );
    }
    // Batching the deterministic part changes nothing either.
    let batched_too = sci::run_with(
        &ctx,
        &h,
        sector,
        &[],
        &settings,
        &Options {
            pt2_batch: Some(50),
            ..sampled(plan)
        },
    )
    .expect("sci");
    assert_eq!(batched_too.energy_pt2.to_bits(), one.energy_pt2.to_bits());
    assert_eq!(batched_too.pt2_tail, one.pt2_tail);
    assert!(batched_too.pt2_batches > 1);

    // Another seed, another sample; a neighbouring seed is no closer.
    for seed in [20_170_317, 0, u64::MAX] {
        let other = on(2, Semistochastic { seed, ..plan });
        let moved = other.pt2_tail.expect("tail");
        assert_ne!(moved.correction.to_bits(), tail.correction.to_bits());
        assert_eq!(moved.deterministic.to_bits(), tail.deterministic.to_bits());
        assert_eq!(moved.seed, seed);
    }
}

/// Where the estimator has no variance it is the sum itself: a space of one
/// determinant is drawn with certainty, and a tail between equal screens
/// is empty. And what cannot be sampled is refused.
#[test]
fn the_sampled_tail_is_exact_where_it_has_no_variance_and_refuses_what_it_cannot_do() {
    let ctx = Ctx::new();
    let h = random_hamiltonian(6, 29);
    let sector = Sector { alpha: 3, beta: 2 };
    let plan = Semistochastic {
        epsilon_deterministic: 5e-2,
        draws: 7,
        samples: 5,
        seed: 3,
    };

    // One determinant: p = 1 and w = N_d in every sample.
    let single = Settings {
        epsilon_variational: 10.0,
        epsilon_perturbative: 0.0,
        ..Settings::default()
    };
    let exact = sci::run(&ctx, &h, sector, &[], &single).expect("sci");
    assert_eq!(exact.determinants.len(), 1);
    let result = sci::run_with(&ctx, &h, sector, &[], &single, &sampled(plan)).expect("sci");
    let tail = result.pt2_tail.expect("tail");
    assert!(tail.correction < -1e-3, "{}", tail.correction);
    assert!((result.energy_pt2 - exact.energy_pt2).abs() < 1e-13);
    assert!(tail.standard_error < 1e-15, "{:e}", tail.standard_error);
    assert_eq!(tail.largest_sample, exact.external_determinants);

    // Equal screens: nothing between them.
    let selected = Settings {
        epsilon_variational: 5e-2,
        epsilon_perturbative: 1e-4,
        ..Settings::default()
    };
    let exact = sci::run(&ctx, &h, sector, &[], &selected).expect("sci");
    assert!(exact.determinants.len() > 50);
    let same = Semistochastic {
        epsilon_deterministic: 1e-4,
        ..plan
    };
    let result = sci::run_with(&ctx, &h, sector, &[], &selected, &sampled(same)).expect("sci");
    let tail = result.pt2_tail.expect("tail");
    assert_eq!(tail.correction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(tail.standard_error.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.energy_pt2.to_bits(), exact.energy_pt2.to_bits());

    // A whole sector leaves nothing to sample.
    let everything = Settings {
        epsilon_variational: 0.0,
        ..selected
    };
    let full = sci::run_with(&ctx, &h, sector, &[], &everything, &sampled(same)).expect("sci");
    assert!(full.complete && full.pt2_tail.is_none() && full.budget.terms.len() == 1);

    // Refusals, by name.
    for (bad, field) in [
        (Semistochastic { draws: 1, ..plan }, "pt2_tail.draws"),
        (Semistochastic { samples: 1, ..plan }, "pt2_tail.samples"),
        (
            Semistochastic {
                epsilon_deterministic: 1e-5,
                ..plan
            },
            "pt2_tail.epsilon_deterministic",
        ),
    ] {
        let error =
            sci::run_with(&ctx, &h, sector, &[], &selected, &sampled(bad)).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains(field), "{error}");
        let orbitals = h.one_body.rows();
        assert!(sci::workspace_bytes_with(orbitals, sector, &selected, &sampled(bad)).is_err());
    }
    // A sample that reaches more than the ceiling is not truncated. The
    // deterministic part is batched so that only the sample meets it.
    let capped = Settings {
        max_external: 20,
        ..selected
    };
    let error = sci::run_with(
        &ctx,
        &h,
        sector,
        &[],
        &capped,
        &Options {
            pt2_batch: Some(20),
            ..sampled(Semistochastic { draws: 500, ..plan })
        },
    )
    .expect_err("over the ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("nothing was truncated"),
        "{error}"
    );
}

/// A ladder of thresholds extrapolated to no correction lands near full CI:
/// several times closer than the variational energy of its best rung, and
/// within a few of the fit's own residuals, which are reported with the
/// distance extrapolated.
#[test]
fn a_ladder_extrapolates_to_full_ci() {
    let ctx = Ctx::new();
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "STO-3G"), 0);
    let (n2, n2_sector) = frozen_core(&ctx, &nitrogen(&ctx), 2);
    println!(
        "  case            E_FCI            extrapolated     error      best E_var error  best \
         E_var+PT2 error  rms residual  distance"
    );
    for (name, h, sector, thresholds) in [
        ("H2O/STO-3G", &h2o, h2o_sector, [1e-1, 5e-2, 3e-2, 2e-2]),
        ("N2/STO-3G fc", &n2, n2_sector, [5e-2, 2e-2, 1e-2, 5e-3]),
    ] {
        let exact = casci::lowest_with(&ctx, h, sector, casci::Solver::Direct)
            .expect("full CI")
            .energy;
        let settings = Settings {
            epsilon_perturbative: 0.0,
            ..Settings::default()
        };
        let ladder = sci::extrapolated(
            &ctx,
            h,
            sector,
            &[],
            &settings,
            &Options::default(),
            &thresholds,
        )
        .expect("ladder");
        let fit = &ladder.extrapolation;
        assert_eq!(ladder.rungs.len(), 4);
        assert_eq!(fit.points, 4);
        // Each rung is the calculation at its threshold.
        for (rung, &epsilon) in ladder.rungs.iter().zip(&thresholds) {
            let alone = sci::run(
                &ctx,
                h,
                sector,
                &[],
                &Settings {
                    epsilon_variational: epsilon,
                    ..settings
                },
            )
            .expect("sci");
            assert_identical(rung, &alone, name);
            // Variational: never below full CI.
            assert!(rung.energy_variational >= exact - 1e-10, "{name}");
            assert!(!rung.complete && rung.energy_pt2 < 0.0, "{name}");
        }
        // And the line is the one through their energies.
        let pairs: Vec<(f64, f64)> = ladder
            .rungs
            .iter()
            .map(|rung| (rung.energy_variational, rung.energy_pt2))
            .collect();
        assert_eq!(&sci::extrapolate(&pairs).expect("fit"), fit);

        let best = ladder.rungs.last().expect("rungs");
        let error = fit.energy - exact;
        let variational = best.energy_variational - exact;
        let corrected = best.energy_total - exact;
        println!(
            "  {name:<14}  {exact:>15.9}  {:>15.9}  {error:>9.2e}  {variational:>9.2e}         \
             {corrected:>9.2e}            {:>9.2e}     {:>9.2e}",
            fit.energy, fit.residual_rms, fit.distance
        );
        // The line removes most of the variational error of the best
        // rung, and its residual is an honest scale for what is left.
        assert!(error.abs() < 0.2 * variational.abs(), "{name}: {error:e}");
        assert!(error.abs() < 3.0 * fit.residual_rms, "{name}: {error:e}");
        // It is not a better number than that rung's own corrected energy
        // here: these sectors are so small that the correction overshoots
        // and changes sign along the ladder, and the fit averages that.
        assert!(corrected.abs() < error.abs(), "{name}: {corrected:e}");
        // The distance is the gap to the best rung's total.
        assert!(fit.residual_rms > 0.0 && fit.residual_max >= fit.residual_rms);

        assert_eq!(
            fit.distance.to_bits(),
            (fit.energy - best.energy_total).to_bits()
        );
    }
}

/// What gives no line, or would hide an error, is refused.
#[test]
fn a_ladder_that_cannot_be_extrapolated_is_refused() {
    let ctx = Ctx::new();
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "STO-3G"), 0);
    // A sampled correction is not extrapolated, and one rung is no ladder.
    let plan = Semistochastic {
        epsilon_deterministic: 1e-3,
        draws: 10,
        samples: 4,
        seed: 1,
    };
    let sampled_ladder = sci::extrapolated(
        &ctx,
        &h2o,
        h2o_sector,
        &[],
        &Settings::default(),
        &sampled(plan),
        &[1e-2, 1e-3],
    )
    .expect_err("sampled");
    assert_eq!(sampled_ladder.code(), "UNSUPPORTED");
    let single = sci::extrapolated(
        &ctx,
        &h2o,
        h2o_sector,
        &[],
        &Settings::default(),
        &Options::default(),
        &[1e-2],
    )
    .expect_err("one rung");
    assert_eq!(single.code(), "INVALID_INPUT");
    // Thresholds that both select the whole sector leave nothing to fit.
    let complete = sci::extrapolated(
        &ctx,
        &h2o,
        h2o_sector,
        &[],
        &Settings::default(),
        &Options::default(),
        &[0.0, 1e-14],
    )
    .expect_err("no correction");
    assert_eq!(complete.code(), "INVALID_INPUT");
}

/// The spatial configuration of a determinant and its α count.
fn configuration(state: u64) -> (u64, u64, u32) {
    let mask = 0x5555_5555_5555_5555_u64;
    let (alpha, beta) = (state & mask, (state >> 1) & mask);
    (alpha & beta, alpha ^ beta, alpha.count_ones())
}

/// With the space closed under spin flips the state is a spin eigenfunction
/// to the accuracy of the diagonalisation, where the same selection without
/// the closure is contaminated; the space holds every determinant of each
/// of its configurations; and the energy is still an upper bound.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of cases and the properties each must have"
)]
fn spin_closure_makes_the_selected_state_a_spin_eigenfunction() {
    let ctx = Ctx::new();
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "6-31G"), 1);
    let (n2, n2_sector) = frozen_core(&ctx, &nitrogen(&ctx), 2);
    let doublet = Sector { alpha: 3, beta: 2 };
    let triplet = Sector { alpha: 4, beta: 2 };
    // One α and one β electron in different orbitals above a closed shell:
    // half singlet, half triplet, so the lowest state of either spin.
    let open_start = vec![0b01_1011_u64];
    // (name, Hamiltonian, sector, start, eps1, S(S+1) when the start fixes it)
    let cases: Vec<(&str, ActiveHamiltonian, Sector, Vec<u64>, f64, Option<f64>)> = vec![
        ("H2O/6-31G", h2o, h2o_sector, vec![], 1e-2, Some(0.0)),
        ("N2/STO-3G fc", n2, n2_sector, vec![], 1e-2, Some(0.0)),
        (
            "random (3,2) of 6",
            random_hamiltonian(6, 29),
            doublet,
            vec![],
            5e-2,
            Some(0.75),
        ),
        (
            "random (4,2) of 6",
            random_hamiltonian(6, 37),
            triplet,
            vec![],
            5e-2,
            Some(2.0),
        ),
        (
            "random (2,2) of 5, open start",
            random_hamiltonian(5, 41),
            Sector { alpha: 2, beta: 2 },
            open_start,
            5e-2,
            None,
        ),
    ];
    println!(
        "  case                           selected  <S2>            closed  added  <S2> closed      \
         E_var - E_var(closed)"
    );
    for (name, h, sector, start, epsilon, spin) in &cases {
        let settings = Settings {
            epsilon_variational: *epsilon,
            epsilon_perturbative: 1e-7,
            residual_tolerance: 1e-10,
            ..Settings::default()
        };
        let open = sci::run(&ctx, h, *sector, start, &settings).expect("sci");
        assert_eq!(open.closure_determinants, 0);
        let closed = sci::run_with(
            &ctx,
            h,
            *sector,
            start,
            &settings,
            &Options {
                spin_closure: true,
                ..Options::default()
            },
        )
        .expect("closed");
        println!(
            "  {name:<29}  {:>8}  {:<14.3e}  {:>6}  {:>5}  {:<14.3e}  {:.3e}",
            open.determinants.len(),
            open.spin_squared,
            closed.determinants.len(),
            closed.closure_determinants,
            closed.spin_squared,
            open.energy_variational - closed.energy_variational
        );

        // The space is closed: each determinant's configuration is there
        // in full, counted by the binomial coefficient.
        let mut configurations: Vec<(u64, u64, u32)> = closed
            .determinants
            .iter()
            .map(|&state| configuration(state))
            .collect();
        configurations.sort_unstable();
        let mut start_of = 0;
        while start_of < configurations.len() {
            let (doubly, singly, alpha) = configurations[start_of];
            let held = configurations[start_of..]
                .iter()
                .take_while(|&&key| key == (doubly, singly, alpha))
                .count();
            let open_shells = singly.count_ones();
            let up = alpha - doubly.count_ones();
            let whole = (1..=up).fold(1_u32, |count, i| count * (open_shells - up + i) / i);
            assert_eq!(held, whole as usize, "{name}: {doubly:#b} {singly:#b}");
            start_of += held;
        }
        assert!(closed.closure_determinants > 0, "{name}");
        assert!(!closed.complete, "{name}");

        // Spin: contaminated without the closure, pure with it.
        let target = spin.unwrap_or_else(|| {
            // S(S+1) for the whole S nearest the closed state's.
            let s = (0.5 * ((1.0 + 4.0 * closed.spin_squared).sqrt() - 1.0)).round();
            s * (s + 1.0)
        });
        let contamination = (open.spin_squared - target).abs();
        let purity = (closed.spin_squared - target).abs();
        assert!(contamination > 1e-5, "{name}: {contamination:e}");
        assert!(purity < 1e-9, "{name}: {purity:e}");

        // Still the Hamiltonian in a subspace: not below full CI, where
        // full CI is in reach of the dense solver.
        if casci::dimension(h.one_body.rows(), *sector).is_ok_and(|d| d <= 400) {
            let exact = casci::run(&ctx, h, *sector).expect("full CI").energy;
            assert!(closed.energy_variational >= exact - 1e-10, "{name}");
            assert!(closed.energy_total < closed.energy_variational, "{name}");
        }
        // The history counts what closure brought along.
        let added: usize = closed.history.iter().map(|step| step.added).sum();
        assert_eq!(
            closed.history[0].dimension + added,
            closed.determinants.len(),
            "{name}"
        );
    }
}

/// Closure adds nothing to a space that is closed already — a whole
/// sector — and its additions count towards the ceiling.
#[test]
fn spin_closure_is_idle_on_a_closed_space_and_respects_the_ceiling() {
    let ctx = Ctx::new();
    let h = random_hamiltonian(5, 41);
    let sector = Sector { alpha: 2, beta: 2 };
    let closing = Options {
        spin_closure: true,
        ..Options::default()
    };
    let everything = Settings {
        epsilon_variational: 0.0,
        ..Settings::default()
    };
    let plain = sci::run(&ctx, &h, sector, &[], &everything).expect("sci");
    let closed = sci::run_with(&ctx, &h, sector, &[], &everything, &closing).expect("closed");
    assert!(plain.complete && closed.complete);
    assert_eq!(closed.determinants, plain.determinants);
    assert!((closed.energy_variational - plain.energy_variational).abs() < 1e-10);

    // An open-shell start is closed before anything is diagonalised: the
    // first space holds both determinants of its configuration.
    let selected = Settings {
        epsilon_variational: 5e-2,
        ..Settings::default()
    };
    let start = [0b01_1011_u64];
    let run = sci::run_with(&ctx, &h, sector, &start, &selected, &closing).expect("closed");
    assert_eq!(run.history[0].dimension, 2);
    assert!(run.determinants.contains(&0b10_0111));

    // One determinant short of what the closed space needs is refused,
    // exactly what it needs is not, and nothing is truncated.
    let needed = run.determinants.len();
    let short = Settings {
        max_determinants: needed - 1,
        ..selected
    };
    let error = sci::run_with(&ctx, &h, sector, &start, &short, &closing).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    let exact = Settings {
        max_determinants: needed,
        ..selected
    };
    let again = sci::run_with(&ctx, &h, sector, &start, &exact, &closing).expect("fits");
    assert_identical(&run, &again, "at the ceiling");
    // A start that cannot be closed within the ceiling is refused as input.
    let tiny = Settings {
        max_determinants: 1,
        ..selected
    };
    let error = sci::run_with(&ctx, &h, sector, &start, &tiny, &closing).expect_err("start");
    assert_eq!(error.code(), "INVALID_INPUT");
}

/// `Σ h D + ½ Σ (tu|vw) Γ` plus the core energy.
fn energy_of_densities(h: &ActiveHamiltonian, one: &casci::OneParticleDensity, two: &[f64]) -> f64 {
    let m = h.one_body.rows();
    let mut energy = h.core_energy;
    for t in 0..m {
        for u in 0..m {
            energy += h.one_body.get(t, u) * (one.alpha.get(t, u) + one.beta.get(t, u));
        }
    }
    for (integral, density) in h.two_body.iter().zip(two) {
        energy += 0.5 * integral * density;
    }
    energy
}

/// The two-particle density of a selected wavefunction: the dense
/// solver's tensor when the space is the whole sector, and in every space
/// the tensor whose contraction with the integrals is the variational
/// energy.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "whole sectors, then selected spaces, each against what the tensor must satisfy"
)]
fn the_two_particle_density_is_the_dense_solvers_and_gives_the_variational_energy() {
    let ctx = Ctx::new();
    let (h2o, h2o_sector) = frozen_core(&ctx, &water(&ctx, "STO-3G"), 1);
    let (n2, n2_sector) = frozen_core(&ctx, &nitrogen(&ctx), 0);
    let largest = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
    };

    // Full CI, closed and open shell. With no threshold selection reaches
    // every determinant the Hamiltonian connects to the start: the whole
    // sector of a Hamiltonian without symmetry, and in water the symmetry
    // block of the ground state — the same state, with the other blocks
    // left out of the list at amplitude zero.
    let doublet = Sector { alpha: 3, beta: 2 };
    let low = Sector { alpha: 1, beta: 3 };
    for (name, h, sector, start, whole) in [
        ("H2O/STO-3G fc", h2o.clone(), h2o_sector, vec![], false),
        (
            "random (3,2) of 5",
            random_hamiltonian(5, 21),
            doublet,
            vec![open_start(doublet)],
            true,
        ),
        (
            "random (1,3) of 5",
            random_hamiltonian(5, 43),
            low,
            vec![open_start(low)],
            true,
        ),
    ] {
        let m = h.one_body.rows();
        let reference = casci::run(&ctx, &h, sector).expect("full CI");
        let dense = casscf::two_particle_density(&ctx, m, sector, &reference).expect("dense");
        // The same vector: the same tensor.
        let listed =
            sci::two_particle_density(&ctx, m, &reference.determinants, &reference.coefficients)
                .expect("listed");
        let same_vector = largest(&listed, &dense);
        // The vector selected CI finds for the whole sector.
        let settings = Settings {
            epsilon_variational: 0.0,
            residual_tolerance: 1e-11,
            ..Settings::default()
        };
        let full = sci::run(&ctx, &h, sector, &start, &settings).expect("sci");
        assert_eq!(full.complete, whole, "{name}");
        assert!(
            (full.energy_variational - reference.energy).abs() < 1e-10,
            "{name}"
        );
        let selected = sci::two_particle_density(&ctx, m, &full.determinants, &full.coefficients)
            .expect("selected");
        let own_vector = largest(&selected, &dense);
        println!(
            "  {name}: {} of {} determinants; same vector {same_vector:.1e}, selected-CI vector \
             {own_vector:.1e}",
            full.determinants.len(),
            full.sector_dimension
        );
        assert!(same_vector < 1e-14, "{name}: {same_vector:e}");
        assert!(own_vector < 1e-10, "{name}: {own_vector:e}");
        let one = sci::one_particle_density(&ctx, m, &full.determinants, &full.coefficients)
            .expect("one");
        assert!(largest(one.alpha.as_slice(), full.density.alpha.as_slice()) < 1e-15);
        let energy = energy_of_densities(&h, &one, &selected);
        assert!((energy - reference.energy).abs() < 1e-10, "{name}");
    }

    // Selected spaces: the densities reproduce E_var, and the tensor has
    // the symmetries and the partial trace of a two-particle density.
    for (name, h, sector, epsilon, closure) in [
        ("H2O/STO-3G fc", &h2o, h2o_sector, 2e-2, false),
        ("N2/STO-3G", &n2, n2_sector, 1e-2, false),
        ("N2/STO-3G closed", &n2, n2_sector, 1e-2, true),
    ] {
        let m = h.one_body.rows();
        let run = sci::run_with(
            &ctx,
            h,
            sector,
            &[],
            &Settings {
                epsilon_variational: epsilon,
                residual_tolerance: 1e-10,
                ..Settings::default()
            },
            &Options {
                spin_closure: closure,
                ..Options::default()
            },
        )
        .expect("sci");
        assert!(!run.complete && run.energy_pt2 < -1e-4, "{name}");
        let two =
            sci::two_particle_density(&ctx, m, &run.determinants, &run.coefficients).expect("two");
        let energy = energy_of_densities(h, &run.density, &two);
        println!(
            "  {name}: {} of {} determinants, E(densities) - E_var = {:.1e}",
            run.determinants.len(),
            run.sector_dimension,
            energy - run.energy_variational
        );
        // The variational energy, to the eigenvector's residual squared —
        // and not the corrected one.
        assert!((energy - run.energy_variational).abs() < 1e-10, "{name}");
        assert!((energy - run.energy_total).abs() > 1e-4, "{name}");
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * m + u) * m + v) * m + w;
        let electrons = (sector.alpha + sector.beta) as f64;
        for t in 0..m {
            for u in 0..m {
                let mut trace = 0.0;
                for v in 0..m {
                    trace += two[at(t, u, v, v)];
                    for w in 0..m {
                        let value = two[at(t, u, v, w)];
                        assert!((value - two[at(v, w, t, u)]).abs() < 1e-13, "{name}");
                        assert!((value - two[at(u, t, w, v)]).abs() < 1e-13, "{name}");
                    }
                }
                let density = run.density.alpha.get(t, u) + run.density.beta.get(t, u);
                assert!(
                    (trace - (electrons - 1.0) * density).abs() < 1e-12,
                    "{name}: {trace} against {density}"
                );
            }
        }
    }

    // A list that is not a wavefunction is refused as the spin is.
    let error =
        sci::two_particle_density(&ctx, 2, &[0b1001, 0b0110], &[1.0, 0.0]).expect_err("descending");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(sci::two_particle_density(&ctx, 2, &[0b0011, 0b0111], &[1.0, 0.0]).is_err());
    assert!(sci::one_particle_density(&ctx, 2, &[0b0011], &[f64::NAN]).is_err());
    assert!(sci::two_particle_density(&ctx, 33, &[0b0011], &[1.0]).is_err());
}

/// A determinant with open shells of both spins, when the sector has room
/// for one: it overlaps every total spin, so the state found from it is
/// the lowest of all, the one the dense solver returns.
fn open_start(sector: Sector) -> u64 {
    let mut state = 0_u64;
    for p in 0..sector.alpha {
        state |= 1 << (2 * p);
    }
    for p in 0..sector.beta {
        let orbital = if p == 0 || sector.alpha <= 1 {
            p
        } else {
            p + 1
        };
        state |= 1 << (2 * orbital + 1);
    }
    state
}
