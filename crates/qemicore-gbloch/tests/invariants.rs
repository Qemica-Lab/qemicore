//! Symmetries the answer must have, the neutrality of the density, bitwise
//! thread independence, and every refusal.

mod common;

use common::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, overlap, rhf};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Point;
use qemicore_pbc::{Crystal, Lattice, Site};

/// Every identity in this file is exact at any lattice-sum threshold, because
/// the cuts depend only on the geometry of each term; loose ones keep it fast.
fn solve(vectors: [[f64; 3]; 3], atoms: &[(u32, [f64; 3])], divisions: [u32; 3]) -> rhf::RhfResult {
    let settings = Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    };
    energy_per_cell(vectors, atoms, [1, 1, 1], divisions, "STO-3G", &settings)
}

/// `F(k)` is Hermitian, `F(−k) = F(k)*`, the bands are even in `k`, and the
/// density holds the cell's electrons.
#[test]
fn fock_matrices_are_hermitian_and_time_reversal_symmetric() {
    let result = solve(SKEW, &h2_he(), [3, 1, 1]);
    // Mesh points 1/3 and 2/3 along the first reciprocal vector are k and −k.
    let (plus, minus) = (&result.fock[1], &result.fock[2]);
    let mut worst = 0.0_f64;
    for i in 0..plus.rows() {
        for j in 0..plus.cols() {
            worst = worst.max((plus.get(i, j) - minus.get(i, j).conj()).abs());
        }
    }
    assert!(worst < 1e-9, "F(−k) differs from F(k)* by {worst:e}");
    assert!(
        plus.as_slice().iter().any(|v| v.im.abs() > 1e-3),
        "F(k) is real; nothing tested"
    );
    for fock in &result.fock {
        assert!(fock.anti_hermitian_norm() < 1e-12);
    }
    for (a, b) in result.orbital_energies[1]
        .iter()
        .zip(&result.orbital_energies[2])
    {
        assert!((a - b).abs() < 1e-9, "bands at k and −k: {a} against {b}");
    }
    assert!(
        (result.electrons - 4.0).abs() < 1e-10,
        "electrons per cell: {}",
        result.electrons
    );
    assert_eq!(result.occupied, 2);
}

/// Moving every atom by a vector incommensurate with the lattice changes
/// nothing; neither does describing the same lattice by other vectors with
/// the atoms moved by lattice translations.
#[test]
fn the_energy_is_invariant_to_translation_and_to_the_choice_of_cell() {
    let reference = solve(SKEW, &h2_he(), [1, 1, 1]).energy_total;
    let shift = [0.731, -1.213, 2.057];
    let moved: Vec<(u32, [f64; 3])> = h2_he()
        .iter()
        .map(|&(z, r)| (z, [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]))
        .collect();
    let translated = solve(SKEW, &moved, [1, 1, 1]).energy_total;
    println!("translation: {:+.2e}", translated - reference);
    assert!((translated - reference).abs() < 1e-9);

    // a' = a + b, b' = b, c' = c − a is unimodular: the same lattice.
    let add =
        |x: [f64; 3], y: [f64; 3], s: f64| [x[0] + s * y[0], x[1] + s * y[1], x[2] + s * y[2]];
    let other = [
        add(SKEW[0], SKEW[1], 1.0),
        SKEW[1],
        add(SKEW[2], SKEW[0], -1.0),
    ];
    let mut atoms = h2_he();
    atoms[2].1 = add(atoms[2].1, SKEW[1], 1.0);
    atoms[0].1 = add(atoms[0].1, SKEW[0], -2.0);
    atoms[1].1 = add(atoms[1].1, SKEW[0], -2.0);
    let equivalent = solve(other, &atoms, [1, 1, 1]).energy_total;
    println!("equivalent cell: {:+.2e}", equivalent - reference);
    assert!((equivalent - reference).abs() < 1e-9);
}

/// One, two and eight threads give the same bits.
#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| solve(SKEW, &h2_he(), [2, 1, 1]))
    };
    let one = run(1);
    for threads in [2, 8] {
        let many = run(threads);
        assert_eq!(
            one.energy_total.to_bits(),
            many.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(one.history.len(), many.history.len());
        for (a, b) in one.fock.iter().zip(&many.fock) {
            let same =
                a.as_slice().iter().zip(b.as_slice()).all(|(x, y)| {
                    x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
                });
            assert!(same, "{threads} threads changed the Fock matrix");
        }
    }
}

/// The overlap lattice sum against the molecular engine in the limit of a
/// large cell, and its reported tails against what tightening actually moves.
#[test]
fn lattice_summed_overlap_and_kinetic_matrices_respect_their_bounds() {
    let ctx = Ctx::new();
    let atoms = [(1, [1.0, 2.0, 3.0]), (1, [1.0, 2.0, 4.4])];
    let crystal = crystal(cube(40.0), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let one = overlap::run(&ctx, &cell, &gamma, &Settings::default()).expect("overlap");
    let mol = molecule(&atoms);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let get = |op| {
        MdEngine::new()
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .expect("matrix")
    };
    let (s, t) = (
        get(OneElectronOperator::Overlap),
        get(OneElectronOperator::Kinetic),
    );
    for i in 0..4 {
        for j in 0..4 {
            assert!((one.overlap[0].get(i, j).re - s.get(i, j)).abs() < 1e-12);
            assert!((one.kinetic[0].get(i, j).re - t.get(i, j)).abs() < 1e-12);
        }
    }

    let crystal = crystal_of_skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 2, 1])).expect("mesh");
    let at = |threshold: f64| {
        let settings = Settings {
            pair_threshold: threshold,
            ..Settings::default()
        };
        overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap")
    };
    let (loose, tight) = (at(1e-5), at(1e-12));
    let (mut ds, mut dt) = (0.0_f64, 0.0_f64);
    for k in 0..kpoints.len() {
        for i in 0..3 {
            for j in 0..3 {
                ds = ds.max((loose.overlap[k].get(i, j) - tight.overlap[k].get(i, j)).abs());
                dt = dt.max((loose.kinetic[k].get(i, j) - tight.kinetic[k].get(i, j)).abs());
            }
        }
    }
    println!(
        "threshold 1e-5: S moves {ds:.2e} (bound {:.2e}), T moves {dt:.2e} (bound {:.2e}), \
         asymmetry {:.2e}, {} images",
        loose.overlap_tail, loose.kinetic_tail, loose.asymmetry, loose.pair_images
    );
    assert!(
        ds > 1e-9 && dt > 1e-9,
        "the loose threshold cut nothing; the bound is untested"
    );
    assert!(ds <= loose.overlap_tail + tight.overlap_tail);
    assert!(dt <= loose.kinetic_tail + tight.kinetic_tail);
    assert!(
        loose.asymmetry < 1e-12,
        "the pair cut is not symmetric: {:e}",
        loose.asymmetry
    );
    assert!(tight.overlap_tail < 1e-9 && loose.pair_images < tight.pair_images);
    assert!(loose.dropped.iter().all(|&d| d == 0));
}

fn crystal_of_skew() -> Crystal {
    crystal(SKEW, &h2_he())
}

fn code<T>(result: qemicore_common::Result<T>) -> (String, String) {
    let error = result.err().expect("a refusal");
    (error.code().to_string(), error.to_string())
}

/// What the route does not do, it says by name before computing anything.
#[test]
fn unsupported_cells_are_refused_by_name() {
    let ctx = Ctx::new();
    let crystal = crystal_of_skew();
    let (kind, message) = code(Cell::new(&ctx, &crystal, 1, "STO-3G", JKFIT));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("net charge 1"), "{message}");

    let lone = common::crystal(SKEW, &[(1, [0.0; 3])]);
    let (kind, message) = code(Cell::new(&ctx, &lone, 0, "STO-3G", JKFIT));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("1 electrons per cell"), "{message}");

    let lattice = Lattice::new(SKEW.map(|v| v.map(Length::bohr))).expect("lattice");
    let sites = vec![Site {
        z: 2,
        fractional: [0.1, 0.2, 0.5],
    }];
    let slab = Crystal::new(&ctx, lattice, [true, true, false], sites).expect("slab");
    let (kind, message) = code(Cell::new(&ctx, &slab, 0, "STO-3G", JKFIT));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("slab, wire or isolated"), "{message}");

    // A g shell in the orbital basis is above the validated ceiling; cc-pVQZ,
    // whose highest shell on hydrogen and helium is f, is admitted.
    let mol = molecule(&h2_he());
    let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let centre = Point::bohr(2.9, 3.1, 3.3);
    basis
        .shells
        .push(Shell::new_pure(4, vec![1.0], &[1.0], centre, 2).expect("g"));
    let (kind, message) = code(Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("l = 4 in the orbital basis"), "{message}");
    Cell::new(&ctx, &crystal, 0, "cc-pVQZ", JKFIT).expect("f shells are admitted");

    // An h shell in the auxiliary basis is above its own ceiling.
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let mut auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    auxiliary
        .shells
        .push(Shell::new_pure(5, vec![1.0], &[1.0], centre, 2).expect("h"));
    let (kind, message) = code(Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("l = 5 in the auxiliary basis"),
        "{message}"
    );

    // A Cartesian d shell cannot be compensated by a d Gaussian.
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let mut auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let centre = Point::bohr(2.9, 3.1, 3.3);
    auxiliary
        .shells
        .push(Shell::new(2, vec![1.0], &[1.0], centre, 2).expect("d"));
    let (kind, message) = code(Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("Cartesian auxiliary shell"), "{message}");

    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let (kind, message) = code(KPoints::new(&ctx, &cell, mesh([9, 9, 9])));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("729 k-points exceed the ceiling of 512"),
        "{message}"
    );

    let shifted = qemicore_pbc::kpoints::MeshSpec {
        divisions: [2, 2, 2],
        centering: qemicore_pbc::kpoints::Centering::MonkhorstPack,
        half_shift: [false; 3],
    };
    let (kind, message) = code(KPoints::new(&ctx, &cell, shifted));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("does not contain the zone centre"),
        "{message}"
    );

    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let (kind, _) = code(rhf::run(
        &ctx,
        &cell,
        &gamma,
        &Settings {
            eta: -1.0,
            ..Settings::default()
        },
    ));
    assert_eq!(kind, "INVALID_INPUT");
}

/// A linearly dependent Bloch basis is refused, not projected and continued.
#[test]
fn a_linearly_dependent_basis_is_refused() {
    let ctx = Ctx::new();
    let crystal = crystal_of_skew();
    let mol = molecule(&h2_he());
    let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let twin = basis.shells[0].clone();
    basis.shells.push(twin);
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let (kind, message) = code(overlap::run(&ctx, &cell, &gamma, &Settings::default()));
    assert_eq!(kind, "NUMERIC");
    assert!(
        message.contains("linearly dependent at k-point 0"),
        "{message}"
    );

    // Between the two thresholds a direction is projected out and counted.
    let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let mut near = basis.shells[2].clone();
    near.center = Point::bohr(2.9, 3.1, 3.3004);
    basis.shells.push(near);
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let (kind, _) = code(Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary));
    assert_eq!(
        kind, "INVALID_INPUT",
        "a shell off its atom must be refused"
    );
}

/// Fixed occupations are refused when the gap is below the stated floor.
#[test]
fn a_gap_below_the_floor_is_refused_as_metallic() {
    let ctx = Ctx::new();
    let crystal = crystal_of_skew();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = Settings {
        minimum_gap: 5.0,
        ..Settings::default()
    };
    let (kind, message) = code(rhf::run(&ctx, &cell, &gamma, &settings));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("metallic or nearly gapless"), "{message}");
    assert!(message.contains("smearing"), "{message}");
}

/// Memory admission, cancellation, and a cycle cut short with its history.
#[test]
fn budgets_cancellation_and_non_convergence_are_reported() {
    let crystal = crystal_of_skew();
    let ctx = Ctx::new();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let settings = Settings::default();
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");

    // The fitted tensors over every k-pair: 16 N_k² (N_aux + 1) N² bytes, and
    // the fit needs twice that. A 3×3×3 mesh puts it above the megabyte from
    // which the budget counts, and the refusal comes before any integral.
    let naux = cell.auxiliary().n_functions();
    let dense = KPoints::new(&ctx, &cell, mesh([3, 3, 3])).expect("mesh");
    let dense_one = overlap::run(&ctx, &cell, &dense, &settings).expect("overlap");
    let formal = fitting::formal_bytes(dense.len(), naux, 3).expect("bytes");
    assert_eq!(formal, 16 * 729 * (naux as u64 + 1) * 9);
    let small = Ctx::new().with_memory_limit(formal);
    let (kind, _) = code(fitting::run(&small, &cell, &dense, &dense_one, &settings));
    assert_eq!(kind, "MEM_EXCEEDED");
    let formal = fitting::formal_bytes(kpoints.len(), naux, 3).expect("bytes");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let (kind, _) = code(rhf::run(&cancelled, &cell, &kpoints, &settings));
    assert_eq!(kind, "CANCELLED");

    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    assert_eq!(fitted.tensor_bytes, formal);
    assert_eq!(fitted.rank.len(), 3);
    let short = Settings {
        max_iterations: 2,
        ..settings
    };
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &short).expect("state");
    assert!(!state.converged);
    assert_eq!(state.history.len(), 2);
    assert!(state.history[1].residual < state.history[0].residual);
    let (kind, message) = code(rhf::run(&ctx, &cell, &kpoints, &short));
    assert_eq!(kind, "SCF_NO_CONV");
    assert!(message.contains("2 iterations"), "{message}");
}
