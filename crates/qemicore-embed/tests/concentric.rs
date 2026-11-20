//! Concentric localisation of the virtual space in projection embedding:
//! the limit of all shells against the untruncated calculation, convergence
//! with the number of shells, and what the truncation admits and refuses.
//!
//! The low level is Hartree–Fock throughout, so the untruncated embedded
//! calculation is the reference the truncation is measured against and
//! nothing else changes between the two.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::CcsdSettings;
use qemicore_embed::projection::{
    self, ConcentricSettings, HighLevel, ProjectionResult, ProjectionSettings,
};
use qemicore_embed::{ScfSettings, Solver};
use support::{ANGSTROM, METHANOL_OH, Molecular, hartree_fock, in_pool, methanol};

fn settings(solver: Solver) -> ProjectionSettings {
    ProjectionSettings {
        high_level: HighLevel::Wavefunction(solver),
        scf: ScfSettings {
            convergence: 1e-9,
            ..ScfSettings::default()
        },
        ccsd: CcsdSettings {
            energy_tolerance: 1e-11,
            residual_tolerance: 1e-9,
            ..CcsdSettings::default()
        },
        ..ProjectionSettings::default()
    }
}

fn shells(count: usize) -> ConcentricSettings {
    ConcentricSettings {
        shells: count,
        ..ConcentricSettings::default()
    }
}

/// Four hydrogen molecules stacked along z, 1.4 bohr long and 2.0 bohr
/// apart: the first is the subsystem.
fn hydrogen_stack() -> Vec<(&'static str, [f64; 3])> {
    (0..4)
        .flat_map(|k| {
            let z = 3.4 * f64::from(k);
            [("H", [0.0, 0.0, z]), ("H", [0.0, 0.0, z + 1.4])]
        })
        .collect()
}

/// The water dimer of the S22 set, in bohr: the donor first.
fn water_dimer() -> Vec<(&'static str, [f64; 3])> {
    [
        ("O", [-1.551_007, -0.114_520, 0.0]),
        ("H", [-1.934_259, 0.762_503, 0.0]),
        ("H", [-0.599_677, 0.040_712, 0.0]),
        ("O", [1.350_625, 0.111_469, 0.0]),
        ("H", [1.680_398, -0.373_741, -0.758_561]),
        ("H", [1.680_398, -0.373_741, 0.758_561]),
    ]
    .into_iter()
    .map(|(symbol, r)| (symbol, r.map(|x| x * ANGSTROM)))
    .collect()
}

fn truncated(
    ctx: &Ctx,
    hf: &Molecular,
    subsystem: &[usize],
    solver: Solver,
    count: usize,
) -> ProjectionResult {
    projection::run_concentric(
        ctx,
        &hf.reference(),
        None,
        subsystem,
        settings(solver),
        shells(count),
    )
    .expect("truncated embedding")
}

/// The three systems the truncation is measured on: name, reference,
/// subsystem atoms.
fn systems(ctx: &Ctx) -> Vec<(&'static str, Molecular, Vec<usize>)> {
    vec![
        (
            "(H2)4 6-31G, first molecule",
            hartree_fock(ctx, &hydrogen_stack(), "6-31G"),
            vec![0, 1],
        ),
        (
            "methanol 6-31G, hydroxyl",
            hartree_fock(ctx, &methanol(METHANOL_OH), "6-31G"),
            vec![1, 2],
        ),
        (
            "water dimer 6-31G, donor",
            hartree_fock(ctx, &water_dimer(), "6-31G"),
            vec![0, 1, 2],
        ),
    ]
}

/// The untruncated entry point is untouched: it reports no truncation.
#[test]
fn the_plain_entry_point_reports_no_truncation() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let plain = projection::run(&ctx, &hf.reference(), None, &[1, 2], settings(Solver::Mp2))
        .expect("embedding");
    assert!(plain.virtual_truncation.is_none());
}

/// Shell 0 is as large as the subsystem's basis allows, later shells are no
/// larger than the one before, the sizes add up, and everything but the
/// correlation energy is the untruncated calculation's to the bit: the
/// truncation touches the correlated method's orbital space and nothing
/// else.
#[test]
fn the_shells_have_the_sizes_the_construction_fixes() {
    let ctx = Ctx::new();
    for (name, hf, subsystem) in systems(&ctx) {
        let plain = projection::run(
            &ctx,
            &hf.reference(),
            None,
            &subsystem,
            settings(Solver::Mp2),
        )
        .expect("embedding");
        let functions = hf
            .function_atoms
            .iter()
            .filter(|atom| subsystem.contains(atom))
            .count();
        let virtuals = hf.nmo() - hf.occupied;
        let mut previous = 0;
        for count in 1..=8 {
            let out = truncated(&ctx, &hf, &subsystem, Solver::Mp2, count);
            let kept = out.virtual_truncation.as_ref().expect("report");
            assert_eq!(kept.total, virtuals, "{name}");
            assert_eq!(
                kept.environment_orbitals_removed,
                plain.environment_orbitals
            );
            assert_eq!(kept.shells_requested, count);
            assert!(kept.shell_sizes.len() <= count);
            assert_eq!(kept.shell_sizes[0], functions.min(virtuals), "{name}");
            if kept.decoupled_remainder == 0 {
                assert!(kept.shell_sizes.windows(2).all(|w| w[1] <= w[0]), "{name}");
            }
            assert_eq!(kept.shell_sizes.iter().sum::<usize>(), kept.retained);
            assert!(kept.retained >= previous && kept.retained <= kept.total);
            previous = kept.retained;
            assert_eq!(
                out.embedded_mean_field_energy.to_bits(),
                plain.embedded_mean_field_energy.to_bits()
            );
            assert_eq!(
                out.level_shift_correction.to_bits(),
                plain.level_shift_correction.to_bits()
            );
            assert_eq!(
                (out.energy_total - out.correlation_energy).to_bits(),
                (plain.energy_total - plain.correlation_energy).to_bits()
            );
            if kept.is_complete() {
                break;
            }
        }
        assert_eq!(previous, virtuals, "{name}: eight shells exhaust the space");
    }
}

/// Malformed truncations are refused with the reason, before any work.
#[test]
fn malformed_truncations_are_refused_by_name() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let refused = |settings: ProjectionSettings, concentric: ConcentricSettings, needle: &str| {
        let error =
            projection::run_concentric(&ctx, &hf.reference(), None, &[1, 2], settings, concentric)
                .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{error}");
        assert_eq!(ctx.memory().used(), 0);
    };
    refused(settings(Solver::Mp2), shells(0), "at least one shell");
    for threshold in [0.0, -1e-9, 0.1, f64::NAN] {
        refused(
            settings(Solver::Mp2),
            ConcentricSettings {
                shells: 2,
                threshold,
            },
            "singular-value threshold",
        );
    }
    refused(
        settings(Solver::MeanField),
        shells(2),
        "correlated high level",
    );
    refused(
        ProjectionSettings {
            high_level: HighLevel::SameAsLowLevel,
            ..settings(Solver::Mp2)
        },
        shells(2),
        "correlated high level",
    );
}

/// The result is the same to the last bit on one, two and eight workers.
#[test]
fn the_truncated_result_is_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &hydrogen_stack(), "6-31G");
    let bits = |threads: usize| {
        in_pool(threads, || {
            let out = truncated(&ctx, &hf, &[0, 1], Solver::CcsdT, 2);
            [
                out.energy_total.to_bits(),
                out.correlation_energy.to_bits(),
                out.triples_energy.expect("(T)").to_bits(),
            ]
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

/// The correlation energy of the untruncated calculation and of each shell
/// count up to the whole space, with the virtuals retained.
fn ladder(
    ctx: &Ctx,
    hf: &Molecular,
    subsystem: &[usize],
    solver: Solver,
) -> (f64, Vec<(usize, f64)>) {
    let plain = projection::run(ctx, &hf.reference(), None, subsystem, settings(solver))
        .expect("embedding")
        .correlation_energy;
    let mut steps = Vec::new();
    for count in 1..=8 {
        let out = truncated(ctx, hf, subsystem, solver, count);
        let kept = out.virtual_truncation.as_ref().expect("report");
        steps.push((kept.retained, out.correlation_energy));
        if kept.is_complete() {
            break;
        }
    }
    (plain, steps)
}

/// The truncation's two properties, on three systems.
///
/// With every shell kept the correlation energy is the untruncated one, up
/// to the environment's level-shifted orbitals, which the truncation removes
/// and the untruncated calculation correlates: a few `1e-9` Eh at the
/// default shift. With fewer shells the error falls monotonically and is
/// positive — correlation energy is lost, never gained.
///
/// Measured, correlation-energy error against the untruncated calculation
/// in Eh (retained/total virtuals in brackets):
///
/// | system, subsystem | method | 1 shell | 2 shells | 3 shells |
/// |---|---|---|---|---|
/// | (H2)4 6-31G, one H2 | MP2 | 1.79e-4 (4/12) | 4.9e-7 (8/12) | 2.1e-9 (12/12) |
/// | (H2)4 6-31G, one H2 | CCSD(T) | 2.19e-4 (4/12) | 7.4e-7 (8/12) | 2.5e-9 (12/12) |
/// | methanol 6-31G, OH | MP2 | 7.72e-4 (11/17) | 3.8e-9 (17/17) | |
/// | methanol 6-31G, OH | CCSD(T) | 8.95e-4 (11/17) | 4.1e-9 (17/17) | |
/// | water dimer 6-31G, donor | MP2 | 6.7e-7 (13/16) | 1.3e-9 (16/16) | |
/// | water dimer 6-31G, donor | CCSD(T) | 8.4e-7 (13/16) | 1.3e-9 (16/16) | |
///
/// These are tiny systems in a double-ζ basis, where shell 0 is already
/// most of the virtual space; they show the limit and the direction, not
/// the saving on a large environment.
#[test]
fn every_shell_recovers_the_untruncated_energy_and_fewer_converge_to_it() {
    let ctx = Ctx::new();
    for (name, hf, subsystem) in systems(&ctx) {
        let solvers: &[Solver] = if name.starts_with("water") {
            // The dimer's CCSD(T) row above was measured once; MP2 keeps the
            // suite fast.
            &[Solver::Mp2]
        } else {
            &[Solver::Mp2, Solver::CcsdT]
        };
        for &solver in solvers {
            let (plain, steps) = ladder(&ctx, &hf, &subsystem, solver);
            let errors: Vec<f64> = steps.iter().map(|(_, e)| e - plain).collect();
            let last = *errors.last().expect("at least one shell");
            assert!(last.abs() < 1e-8, "{name} {}: {last:e}", solver.name());
            assert!(steps.len() >= 2, "{name}: more than one shell");
            for pair in errors.windows(2) {
                assert!(
                    pair[1] < pair[0] && pair[0] > 0.0,
                    "{name} {}: {errors:?}",
                    solver.name()
                );
            }
            assert!(
                steps.windows(2).all(|w| w[0].0 < w[1].0),
                "{name}: {steps:?}"
            );
        }
    }

    // The stack has three shells; the numbers of the table are pinned.
    let hf = hartree_fock(&ctx, &hydrogen_stack(), "6-31G");
    let (plain, steps) = ladder(&ctx, &hf, &[0, 1], Solver::CcsdT);
    assert_eq!(
        steps.iter().map(|(kept, _)| *kept).collect::<Vec<_>>(),
        [4, 8, 12]
    );
    assert!((steps[0].1 - plain - 2.186e-4).abs() < 1e-6);
    assert!((steps[1].1 - plain - 7.36e-7).abs() < 2e-8);
    assert_eq!(ctx.memory().used(), 0);
}

/// What separates the all-shell limit from the untruncated calculation is
/// the environment's level-shifted orbitals, whose amplitudes are of order
/// `1/μ`: the gap grows as the shift is lowered.
#[test]
fn the_gap_at_every_shell_is_the_level_shifted_orbitals() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &hydrogen_stack(), "6-31G");
    let gap = |level_shift: f64| {
        let settings = ProjectionSettings {
            level_shift,
            ..settings(Solver::Mp2)
        };
        let plain = projection::run(&ctx, &hf.reference(), None, &[0, 1], settings)
            .expect("embedding")
            .correlation_energy;
        let all =
            projection::run_concentric(&ctx, &hf.reference(), None, &[0, 1], settings, shells(8))
                .expect("truncated embedding");
        assert!(
            all.virtual_truncation
                .as_ref()
                .is_some_and(projection::VirtualTruncation::is_complete)
        );
        all.correlation_energy - plain
    };
    let (low, default) = (gap(1e4), gap(1e6));
    assert!(default > 0.0 && default < 1e-8, "{default:e}");
    assert!(
        low > 30.0 * default && low < 300.0 * default,
        "{low:e} {default:e}"
    );
}

/// The correlated method is admitted for the space it is handed. Under a
/// budget of 8 MiB the untruncated CCSD of the donor in the water dimer is
/// refused (it needs 9.5 MiB: 5 occupied orbitals, 16 virtuals and the
/// acceptor's 5 shifted orbitals), and the truncated one runs — with one
/// shell (4.5 MiB) and with both (6.0 MiB, the shifted orbitals gone).
#[test]
fn memory_admission_follows_the_truncated_space() {
    let free = Ctx::new();
    let hf = hartree_fock(&free, &water_dimer(), "6-31G");
    let donor = [0, 1, 2];
    let budget = 8 << 20;

    let short = Ctx::new().with_memory_limit(budget);
    let error = projection::run(
        &short,
        &hf.reference(),
        None,
        &donor,
        settings(Solver::Ccsd),
    )
    .unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);

    for count in [1, 2] {
        let ctx = Ctx::new().with_memory_limit(budget);
        let out = truncated(&ctx, &hf, &donor, Solver::Ccsd, count);
        assert!(out.virtual_truncation.is_some());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        projection::concentric_workspace_bytes(26).expect("bytes"),
        1 << 20
    );
    assert!(projection::concentric_workspace_bytes(usize::MAX).is_err());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = projection::run_concentric(
        &cancelled,
        &hf.reference(),
        None,
        &donor,
        settings(Solver::Mp2),
        shells(1),
    )
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
}
