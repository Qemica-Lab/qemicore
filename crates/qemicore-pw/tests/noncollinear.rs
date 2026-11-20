//! Non-collinear spin against what it must reduce to: the collinear cycle for
//! moments along one axis, the same energy for a rigidly rotated
//! arrangement, zero magnetisation for a closed shell, the explicit spinor
//! matrix for the FFT-applied operator, and the thread-count determinism
//! contract.
//!
//! Hydrogen in small boxes at 4 Ha, Γ only: the systems are crude and only
//! the agreements between runs are asserted.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and keep one scenario per function"
)]

mod common;

use qemicore_common::{
    QError,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_dft::functional::{
    Functional,
    lda::Svwn,
    pbe::{Pbe, Pbe0},
    scan::Scan,
};
use qemicore_pbc::{Lattice, pseudo::library};
use qemicore_pw::{
    basis::{Cell, DenseGrid},
    hamiltonian::{self, KBlock},
    hubbard::Shell,
    noncollinear::{
        self, Options,
        spinor::{self, SpinPotential},
    },
    occupations::Occupations,
    scf::{self, Settings, Spin, Symmetry},
    species::Species,
    system::Site,
};
use qemicore_tensor::hermitian;

fn loose(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 1;
    settings
}

fn spinor(settings: &Settings) -> Settings {
    let mut s = *settings;
    s.spin = Spin::NonCollinear;
    s
}

/// A rotation by `angle` about the unit vector `axis`, applied to `v`.
fn rotate(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let d = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let cross = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    std::array::from_fn(|a| v[a] * c + cross[a] * s + axis[a] * d * (1.0 - c))
}

/// The hydrogen atom run with spinors and its moment along z is the
/// collinear polarised atom: the same energy, eigenvalue and moment, for a
/// local and for a gradient-corrected functional.
#[test]
fn moments_along_z_reproduce_the_collinear_run() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.5; 3])]);
    let mut collinear = loose(4.0);
    collinear.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    for (name, functional) in [("SVWN", &Svwn as &dyn Functional), ("PBE", &Pbe)] {
        let reference = scf::run(&ctx, &atom, functional, &collinear).unwrap();
        let ground = noncollinear::run(
            &ctx,
            &atom,
            functional,
            &spinor(&loose(4.0)),
            &Options::new(vec![[0.0, 0.0, 1.0]]),
        )
        .unwrap();
        assert!(reference.converged && ground.converged);
        let (moment, _) = reference.magnetisation.unwrap();
        println!(
            "{name}: collinear {:.10} Ha, spinor {:.10} Ha in {} cycles, moment {:?}",
            reference.energies.total,
            ground.energies.total,
            ground.history.len(),
            ground.magnetisation
        );
        assert_eq!(ground.quantisation_axis, Some([0.0, 0.0, 1.0]));
        assert!((ground.energies.total - reference.energies.total).abs() < 1e-7);
        assert!((ground.energies.total - ground.energies.harris_foulkes).abs() < 1e-7);
        assert!((ground.magnetisation[2] - moment).abs() < 1e-7);
        assert!(ground.magnetisation[0].abs() < 1e-9 && ground.magnetisation[1].abs() < 1e-9);
        let spinor_level = ground.kpoints[0].eigenvalues[0][0];
        let collinear_level = reference.kpoints[0].eigenvalues[0][0];
        assert!((spinor_level - collinear_level).abs() < 1e-6);
    }
}

/// Two hydrogen atoms 4.8 Bohr apart (in a 6 × 6 × 10 Bohr box at 3 Ha)
/// with opposite moments, along z and along
/// a generic direction: without spin–orbit coupling the energy, the
/// eigenvalues and the moment magnitudes do not change, and every moment
/// turns with the rotation.
#[test]
fn a_rigid_rotation_of_every_moment_leaves_the_energy_unchanged() {
    let ctx = Ctx::new();
    let lattice = common::lattice([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 10.0]]);
    let pair = common::crystal(
        &ctx,
        lattice,
        &[
            (1, [0.5, 0.5, 0.5 - 2.4 / 10.0]),
            (1, [0.5, 0.5, 0.5 + 2.4 / 10.0]),
        ],
    );
    // The two runs follow rotated images of one path, so their agreement does
    // not need tight convergence of either.
    let mut settings = spinor(&loose(3.0));
    settings.density_tolerance = 1e-5;
    settings.energy_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-6;
    let axis = [0.6, -0.48, 0.64];
    let angle = 1.1;
    let up = [0.0, 0.0, 0.8];
    let turned = rotate(up, axis, angle);
    let along_z = noncollinear::run(
        &ctx,
        &pair,
        &Pbe,
        &settings,
        &Options::new(vec![up, up.map(|x| -x)]),
    )
    .unwrap();
    let rotated = noncollinear::run(
        &ctx,
        &pair,
        &Pbe,
        &settings,
        &Options::new(vec![turned, turned.map(|x| -x)]),
    )
    .unwrap();
    assert!(along_z.converged && rotated.converged);
    let moments_z = along_z.site_moments(2.0).unwrap();
    let moments_rotated = rotated.site_moments(2.0).unwrap();
    println!(
        "antiparallel H…H: {:.10} Ha along z, {:.10} Ha rotated ({} and {} cycles); site moments {:?} and {:?}; ∫|m| = {:.6}",
        along_z.energies.total,
        rotated.energies.total,
        along_z.history.len(),
        rotated.history.len(),
        moments_z,
        moments_rotated,
        along_z.absolute_magnetisation
    );
    assert!((along_z.energies.total - rotated.energies.total).abs() < 1e-7);
    for (a, b) in along_z.kpoints[0].eigenvalues[0]
        .iter()
        .zip(&rotated.kpoints[0].eigenvalues[0])
    {
        assert!((a - b).abs() < 1e-6);
    }
    // A broken-symmetry antiparallel state: large opposite moments, none in total.
    assert!(along_z.magnetisation.iter().all(|m| m.abs() < 1e-6));
    assert!(along_z.absolute_magnetisation > 1.0);
    assert!(moments_z[0][2] > 0.3 && (moments_z[0][2] + moments_z[1][2]).abs() < 1e-6);
    for (z, r) in moments_z.iter().zip(&moments_rotated) {
        let expected = rotate(*z, axis, angle);
        for a in 0..3 {
            assert!((expected[a] - r[a]).abs() < 1e-5, "{expected:?} vs {r:?}");
        }
    }
    assert!((along_z.absolute_magnetisation - rotated.absolute_magnetisation).abs() < 1e-5);
}

/// Starting moments at right angles on a closed-shell molecule: the cycle
/// removes them, and the state is the unpolarised one.
#[test]
fn a_closed_shell_loses_any_starting_magnetisation() {
    let ctx = Ctx::new();
    let molecule = common::crystal(
        &ctx,
        common::cubic(7.0),
        &[(1, [0.5, 0.5, 0.4]), (1, [0.5, 0.5, 0.6])],
    );
    let unpolarised = scf::run(&ctx, &molecule, &Pbe, &loose(4.0)).unwrap();
    let ground = noncollinear::run(
        &ctx,
        &molecule,
        &Pbe,
        &spinor(&loose(4.0)),
        &Options::new(vec![[0.3, 0.0, 0.0], [0.0, 0.3, 0.0]]),
    )
    .unwrap();
    assert!(unpolarised.converged && ground.converged);
    println!(
        "H2: unpolarised {:.10} Ha, spinor {:.10} Ha in {} cycles, ∫m = {:?}, ∫|m| = {:.3e}",
        unpolarised.energies.total,
        ground.energies.total,
        ground.history.len(),
        ground.magnetisation,
        ground.absolute_magnetisation
    );
    assert_eq!(ground.quantisation_axis, None);
    assert!(ground.absolute_magnetisation < 1e-5);
    assert!(ground.magnetisation.iter().all(|m| m.abs() < 1e-6));
    assert!((ground.energies.total - unpolarised.energies.total).abs() < 1e-7);
    // Each spatial level is a degenerate spinor pair.
    let levels = &ground.kpoints[0].eigenvalues[0];
    assert!((levels[0] - levels[1]).abs() < 1e-6);
    assert!((levels[0] - unpolarised.kpoints[0].eigenvalues[0][0]).abs() < 1e-6);
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

/// A tilted moment under smearing, on one and on three threads.
#[test]
fn the_spinor_ground_state_is_bitwise_identical_on_one_and_three_threads() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.45, 0.5, 0.52])]);
    let mut settings = spinor(&loose(4.0));
    settings.occupations = Occupations::Gaussian { width: 0.002 };
    let options = Options::new(vec![[0.3, -0.2, 0.4]]);
    let run = |threads| {
        in_pool(threads, || {
            noncollinear::run(&ctx, &atom, &Pbe, &settings, &options).unwrap()
        })
    };
    let one = run(1);
    let three = run(3);
    assert!(one.converged);
    let moment = one.magnetisation;
    let length = (moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2]).sqrt();
    println!(
        "tilted H atom: E = {:.10} Ha, moment {moment:?}",
        one.energies.total
    );
    assert!((length - 1.0).abs() < 1e-6);
    // The moment keeps the starting direction.
    let start = [0.3, -0.2, 0.4];
    let start_length = (0.29_f64).sqrt();
    for a in 0..3 {
        assert!((moment[a] / length - start[a] / start_length).abs() < 1e-6);
    }
    assert_eq!(one.energies.total.to_bits(), three.energies.total.to_bits());
    assert_eq!(one.history, three.history);
    assert_eq!(one.kpoints, three.kpoints);
    for (a, b) in one
        .magnetisation_density
        .iter()
        .flatten()
        .zip(three.magnetisation_density.iter().flatten())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

/// The FFT-applied spinor operator against the explicit matrix built from
/// Fourier coefficients, with silicon and oxygen projectors and a field that
/// is not collinear; with no field the spectrum is the scalar one twice.
#[test]
fn the_spinor_hamiltonian_matches_its_explicit_matrix() {
    let ctx = Ctx::new();
    let cell = Cell::new(
        Lattice::new(
            [[5.1, 0.0, 0.0], [0.7, 4.6, 0.0], [-0.4, 0.9, 5.6]].map(|v| v.map(Length::bohr)),
        )
        .unwrap(),
    );
    let cutoff = 2.5;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let species = vec![
        Species::bundled(&ctx, 14).unwrap(),
        Species::bundled(&ctx, 8).unwrap(),
    ];
    let sites = [
        Site {
            species: 0,
            fractional: [0.1, 0.2, 0.3],
        },
        Site {
            species: 1,
            fractional: [0.6, 0.55, 0.7],
        },
    ];
    let block = KBlock::new(
        &ctx,
        &cell,
        &cell,
        &grid,
        [0.13, -0.21, 0.08],
        cutoff,
        &species,
        &sites,
    )
    .unwrap();
    let dims = grid.dims();
    let field = |f: &dyn Fn([f64; 3]) -> f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(grid.len());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for l in 0..dims[2] {
                    let x = [
                        i as f64 / dims[0] as f64,
                        j as f64 / dims[1] as f64,
                        l as f64 / dims[2] as f64,
                    ];
                    out.push(f(x.map(|t| std::f64::consts::TAU * t)));
                }
            }
        }
        out
    };
    let potential = SpinPotential {
        scalar: field(&|x| -0.3 * x[0].cos() + 0.2 * (x[1] - x[2]).sin()),
        field: [
            field(&|x| 0.11 * (x[0] + x[1]).cos()),
            field(&|x| -0.07 * x[2].sin() + 0.02),
            field(&|x| 0.05 * (x[0] - x[2]).cos() - 0.03 * x[1].sin()),
        ],
    };
    let n = block.sphere().len();
    let matrix = spinor::dense(&ctx, &grid, &block, &potential).unwrap();
    assert_eq!(matrix.rows(), 2 * n);
    let mut largest = 0.0_f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            let d = matrix.get(i, j) - matrix.get(j, i).conj();
            largest = largest.max(d.abs());
        }
    }
    assert!(largest < 1e-14, "not Hermitian: {largest}");
    let columns: Vec<Vec<qemicore_tensor::complex::Complex>> = (0..2 * n)
        .step_by(7)
        .map(|j| {
            let mut unit = vec![qemicore_tensor::complex::Complex::ZERO; 2 * n];
            unit[j] = qemicore_tensor::complex::Complex::ONE;
            unit
        })
        .collect();
    let images = spinor::apply(&ctx, &grid, &block, &potential, &columns).unwrap();
    let mut error = 0.0_f64;
    for (column, image) in (0..2 * n).step_by(7).zip(&images) {
        for (i, value) in image.iter().enumerate() {
            error = error.max((*value - matrix.get(i, column)).abs());
        }
    }
    println!("{n} plane waves: |H_FFT − H_dense| = {error:.2e}");
    assert!(error < 1e-12);
    // No field: every eigenvalue of the scalar operator, twice.
    let scalar = SpinPotential::scalar(potential.scalar.clone());
    let (spinor_levels, _) =
        hermitian::eigh(&ctx, &spinor::dense(&ctx, &grid, &block, &scalar).unwrap()).unwrap();
    let (levels, _) = hermitian::eigh(
        &ctx,
        &hamiltonian::dense(&ctx, &grid, &block, &potential.scalar).unwrap(),
    )
    .unwrap();
    for (i, e) in levels.iter().enumerate() {
        assert!(
            (spinor_levels[2 * i] - e).abs() < 1e-10
                && (spinor_levels[2 * i + 1] - e).abs() < 1e-10
        );
    }
}

#[test]
fn unsupported_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.5; 3])]);
    let settings = spinor(&loose(4.0));
    let options = Options::new(vec![[0.0, 0.0, 1.0]]);
    let refused = |result: qemicore_common::Result<noncollinear::Ground>, needle: &str| match result
    {
        Err(QError::Unsupported { what, hint }) => assert!(
            what.contains(needle) || hint.as_deref().is_some_and(|h| h.contains(needle)),
            "{what} / {hint:?}"
        ),
        other => panic!(
            "expected Unsupported({needle}), got {:?}",
            other.map(|g| g.converged)
        ),
    };
    let invalid = |result: qemicore_common::Result<noncollinear::Ground>, needle: &str| match result
    {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, needle),
        other => panic!(
            "expected InvalidInput({needle}), got {:?}",
            other.map(|g| g.converged)
        ),
    };
    // The collinear entry point names the spinor one.
    match scf::run(&ctx, &atom, &Pbe, &settings) {
        Err(QError::Unsupported { hint, .. }) => {
            assert!(hint.unwrap().contains("noncollinear::run"));
        }
        other => panic!("{:?}", other.map(|g| g.converged)),
    }
    let mut mismatch = settings;
    mismatch.allow_functional_mismatch = true;
    refused(
        noncollinear::run(&ctx, &atom, &Pbe0, &mismatch, &options),
        "hybrid functional PBE0 with non-collinear spin",
    );
    refused(
        noncollinear::run(&ctx, &atom, &Scan, &mismatch, &options),
        "with non-collinear spin",
    );
    let mut hubbard = settings;
    hubbard.hubbard[0] = Some(Shell {
        z: 1,
        n: 1,
        l: 0,
        u: 0.1,
    });
    refused(
        noncollinear::run(&ctx, &atom, &Pbe, &hubbard, &options),
        "DFT+U with non-collinear spin",
    );
    let mut symmetric = settings;
    symmetric.symmetry = Symmetry::SpaceGroup;
    refused(
        noncollinear::run(&ctx, &atom, &Pbe, &symmetric, &options),
        "magnetic space groups",
    );
    let slab = qemicore_pbc::Crystal::new(
        &ctx,
        common::cubic(7.0),
        [true, true, false],
        vec![qemicore_pbc::Site {
            z: 1,
            fractional: [0.5; 3],
        }],
    )
    .unwrap();
    refused(
        noncollinear::run(&ctx, &slab, &Pbe, &settings, &options),
        "a slab with non-collinear spin",
    );
    invalid(
        noncollinear::run(&ctx, &atom, &Pbe, &loose(4.0), &options),
        "pw.spin",
    );
    invalid(
        noncollinear::run(&ctx, &atom, &Pbe, &settings, &Options::new(vec![])),
        "pw.initial_moments",
    );
    invalid(
        noncollinear::run(
            &ctx,
            &atom,
            &Pbe,
            &settings,
            &Options::new(vec![[0.0, 1.2, 0.0]]),
        ),
        "pw.initial_moments",
    );
    // A spin–orbit flag on scalar-relativistic data is refused with the reason.
    let loaded = library::load(&ctx, library::COLLECTION, "H").unwrap();
    let mut document = loaded.document().clone();
    document.payload.header.insert("has_so".into(), "T".into());
    match Species::from_document(&document) {
        Err(QError::Unsupported { what, hint }) => {
            assert!(what.contains("has_so flag and relativistic attribute disagree"));
            assert!(hint.unwrap().contains("fully relativistic files only"));
        }
        other => panic!("{:?}", other.map(|s| s.symbol)),
    }
    // The common axis: parallel and antiparallel count, a right angle does not.
    assert_eq!(
        noncollinear::common_axis(&[[0.0, 0.0, 2.0], [0.0, 0.0, -1.0], [0.0; 3]]),
        Some([0.0, 0.0, 1.0])
    );
    assert_eq!(
        noncollinear::common_axis(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        None
    );
    assert_eq!(noncollinear::common_axis(&[[0.0; 3]]), None);
}
