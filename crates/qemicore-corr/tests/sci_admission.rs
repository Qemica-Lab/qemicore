//! The storage bound of selected CI: `sci::workspace_bytes` against what
//! `sci::run` charges the memory budget.
//!
//! `run` admits its storage as the selected space grows, so the bound cannot
//! be read off a run that selected little. It is tested where it is
//! attained — a Hamiltonian with no vanishing element, selected to the last
//! determinant of its sector at a ceiling equal to the sector — against a
//! budget of exactly the bound and of one byte less, and against the count
//! of matrix entries the run reports, which is arithmetic the bound does not
//! share. Then where it is not attained, as an upper bound.

mod sci_support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::Sector;
use qemicore_corr::sci::{self, Criterion, Settings};
use sci_support::random_hamiltonian;

/// Singles and doubles of one determinant, counted from the definition.
fn excitations(n: usize, sector: Sector) -> u64 {
    let pairs = |k: usize| (k * k.saturating_sub(1) / 2) as u64;
    let (a, b) = (sector.alpha, sector.beta);
    let (va, vb) = (n - a, n - b);
    (a * va + b * vb) as u64
        + pairs(a) * pairs(va)
        + pairs(b) * pairs(vb)
        + (a * b * va * vb) as u64
}

fn binomial(n: usize, k: usize) -> u64 {
    (1..=k).fold(1_u64, |count, i| count * (n - k + i) as u64 / i as u64)
}

/// Select the whole sector of a dense random Hamiltonian at a ceiling equal
/// to the sector, and check the bound is what the run reserves: it fits a
/// budget of exactly the bound, not one of a byte less, and the bound is the
/// arithmetic of the entries the run stored.
fn attained(n: usize, sector: Sector, seed: u64, solver_accounted: bool) {
    let h = random_hamiltonian(n, seed);
    let dimension = binomial(n, sector.alpha) * binomial(n, sector.beta);
    let settings = Settings {
        epsilon_variational: 0.0,
        epsilon_perturbative: 0.0,
        max_determinants: usize::try_from(dimension).expect("dimension"),
        ..Settings::default()
    };
    let bound = sci::workspace_bytes(n, sector, &settings).expect("bound");

    let exact = Ctx::new().with_memory_limit(bound);
    let result = sci::run(&exact, &h, sector, &[], &settings).expect("fits exactly");
    assert!(
        result.complete,
        "{} of {dimension}",
        result.determinants.len()
    );
    assert_eq!(exact.memory().used(), 0);

    // Sixteen bytes an entry, both triangles; a diagonal element and a
    // 24-byte list header a row; and the solver's 2·(24 + 2) + 1 vectors
    // when they pass the mebibyte from which a reservation is accounted.
    let entries = result.hamiltonian_entries as u64;
    assert_eq!(entries, dimension * excitations(n, sector));
    let solver = 53 * dimension * 8;
    assert_eq!(solver >= 1 << 20, solver_accounted);
    let expected = 16 * entries + 32 * dimension + if solver_accounted { solver } else { 0 };
    assert_eq!(bound, expected);

    let short = Ctx::new().with_memory_limit(bound - 1);
    let error = sci::run(&short, &h, sector, &[], &settings).expect_err("one byte short");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn the_bound_is_attained_at_exact_fit_and_refused_one_byte_short() {
    // 400 determinants: the matrix alone is accounted.
    attained(6, Sector { alpha: 3, beta: 3 }, 5, false);
    // 3136 determinants: the eigensolver's subspace passes a mebibyte too.
    attained(8, Sector { alpha: 3, beta: 3 }, 6, true);
}

/// Where the selection stops short of its ceiling the bound is an upper
/// bound, for both criteria: the run fits a budget of the bound, and what it
/// stored is below the matrix term alone.
#[test]
fn the_bound_holds_for_a_selection_that_stops_early() {
    let n = 8;
    let sector = Sector { alpha: 4, beta: 4 };
    let h = random_hamiltonian(n, 9);
    for criterion in [Criterion::HeatBath, Criterion::Perturbative] {
        let settings = Settings {
            criterion,
            epsilon_variational: 1e-2,
            max_determinants: 3000,
            max_external: 1 << 16,
            ..Settings::default()
        };
        let bound = sci::workspace_bytes(n, sector, &settings).expect("bound");
        let ctx = Ctx::new().with_memory_limit(bound);
        let result = sci::run(&ctx, &h, sector, &[], &settings).expect("fits the bound");
        let selected = result.determinants.len() as u64;
        assert!(
            !result.complete && selected > 50 && selected < 3000,
            "{selected}"
        );
        let stored = 16 * result.hamiltonian_entries as u64 + 32 * selected;
        assert!(stored < bound, "{stored} stored, bound {bound}");
        // 360 excitations a determinant; the solver's 53 vectors at 3000
        // pass a mebibyte; the 4899 determinants the sector holds outside
        // one, at 64 bytes, do not.
        assert_eq!(excitations(n, sector), 360);
        assert_eq!(bound, 3000 * 360 * 16 + 3000 * 32 + 53 * 3000 * 8);
    }
}

/// The bound grows with every ceiling, never exceeds the sector, and counts
/// the heat-bath tables once they pass a mebibyte.
#[test]
fn the_bound_follows_the_ceilings_and_the_sector() {
    let sector = Sector { alpha: 5, beta: 5 };
    let at = |n: usize, max_determinants: usize, max_external: usize| {
        let settings = Settings {
            max_determinants,
            max_external,
            ..Settings::default()
        };
        sci::workspace_bytes(n, sector, &settings).expect("bound")
    };
    assert!(at(10, 1000, 1 << 20) < at(10, 2000, 1 << 20));
    // 4096 external determinants are under a mebibyte and the solver's
    // subspace at 4000 decides; 32768 are two, and they do.
    assert_eq!(at(10, 4000, 1 << 12), at(10, 4000, 1));
    assert!(at(10, 4000, 1 << 12) < at(10, 4000, 1 << 15));
    // 63504 determinants in the sector: a larger ceiling adds nothing.
    assert_eq!(at(10, 1 << 16, 1 << 20), at(10, 1 << 18, 1 << 20));
    // Twelve orbitals: 276 pairs of spin orbitals, 276² candidates of
    // sixteen bytes, 1.2 MiB of tables on top of the same matrix term —
    // here one determinant, which has no matrix.
    let one = Settings {
        max_determinants: 1,
        max_external: 1,
        ..Settings::default()
    };
    let tables = 276 * 276 * 16;
    assert_eq!(
        sci::workspace_bytes(12, sector, &one).expect("bound"),
        tables + 32
    );
    assert_eq!(sci::workspace_bytes(10, sector, &one).expect("bound"), 32);
    // The largest problem the method accepts has a bound that fits 64 bits.
    let widest = Settings {
        max_determinants: sci::MAX_SELECTED,
        ..Settings::default()
    };
    let half = Sector {
        alpha: 16,
        beta: 16,
    };
    // 94848 excitations a determinant, 2016 pairs of spin orbitals, and the
    // default four million external determinants: 371 GiB, most of it a
    // matrix no calculation of this size would fill.
    assert_eq!(
        sci::workspace_bytes(32, half, &widest).expect("bound"),
        (1 << 18) * 94_848 * 16 + (1 << 18) * 32 + 2016 * 2016 * 16 + (1 << 22) * 64
    );
}

#[test]
fn the_bound_refuses_what_the_method_refuses() {
    let sector = Sector { alpha: 2, beta: 2 };
    let default = Settings::default();
    let code = |n: usize, sector: Sector, settings: &Settings| {
        sci::workspace_bytes(n, sector, settings)
            .expect_err("refused")
            .code()
    };
    assert_eq!(
        code(0, Sector { alpha: 0, beta: 0 }, &default),
        "INVALID_INPUT"
    );
    assert_eq!(code(33, sector, &default), "UNSUPPORTED");
    assert_eq!(
        code(4, Sector { alpha: 5, beta: 1 }, &default),
        "INVALID_INPUT"
    );
    for bad in [
        Settings {
            max_determinants: 0,
            ..default
        },
        Settings {
            max_determinants: sci::MAX_SELECTED + 1,
            ..default
        },
        Settings {
            epsilon_variational: -1.0,
            ..default
        },
        Settings {
            residual_tolerance: 0.0,
            ..default
        },
    ] {
        assert_eq!(code(4, sector, &bad), "INVALID_INPUT");
        // The same settings are refused by the calculation itself.
        let h = random_hamiltonian(4, 3);
        let error = sci::run(&Ctx::new(), &h, sector, &[], &bad).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}
