//! Spin–orbit coupling in the plane-wave engine, from the bundled fully
//! relativistic PseudoDojo 0.4 PBE table, against what it must reduce to:
//!
//! - **the `j`-averaged limit**: the fully relativistic operator without its
//!   `L·σ` part, compared with the scalar-relativistic table for the argon
//!   atom (two different pseudopotentials generated from the same atom, so
//!   agreement is approximate, at the level the generator's own atomic
//!   eigenvalues agree), and the `j`-weighted centre of the split levels
//!   against the unsplit one (exact to first order in the coupling);
//! - **the atomic splitting**: the 3p `j = 1/2` / `j = 3/2` splitting of argon
//!   and chlorine in a box at Γ, against the splitting of the generating
//!   pseudo-atom recorded in each file (the ONCVPSP fully relativistic
//!   eigenvalues, which reproduce the all-electron scalar-plus-Dirac atom of
//!   the generator by construction; this is the published table's own
//!   reference, not an independent all-electron calculation of Qemicore);
//! - **Kramers and time reversal**: doubly degenerate levels of the
//!   non-magnetic argon atom, and `E(k) = E(−k)` without inversion symmetry;
//! - **the operator**: the FFT-applied spinor Hamiltonian with spin–orbit
//!   coupling against its explicit matrix;
//! - **determinism**: a magnetic run with spin–orbit coupling on one and three
//!   threads.
//!
//! Small boxes far below the cutoff hints (6–7 Bohr, 6–8 Ha), Γ only.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "tests compare exact values, keep one scenario per function and index small grids"
)]

mod common;

use qemicore_common::{
    QError,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice};
use qemicore_pw::{
    basis::{Cell, DenseGrid},
    hamiltonian::KBlock,
    noncollinear::{
        self, Ground, Options,
        orbit::SpinOrbit,
        spinor::{self, SpinPotential},
    },
    occupations::Occupations,
    scf::{Settings, Spin},
    species::Species,
    system::Site,
};
use qemicore_tensor::{complex::Complex, hermitian};

fn settings(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.spin = Spin::NonCollinear;
    settings
}

fn with_orbit(moments: Vec<[f64; 3]>) -> Options {
    let mut options = Options::new(moments);
    options.spin_orbit = true;
    options
}

/// `ε(j = 1/2) − ε(j = 3/2)` of the 3p pseudo-orbitals of the generating atom,
/// in Hartree, as the fully relativistic file records them.
fn generator_splitting(species: &Species) -> f64 {
    let level = |j: f64| {
        species
            .orbitals()
            .iter()
            .find(|o| o.l == 1 && o.j() == Some(j))
            .unwrap()
            .energy
    };
    level(1.5) - level(0.5)
}

/// The levels of a closed-shell atom: s pair, p1/2 pair, p3/2 quartet.
fn shells(ground: &Ground) -> (f64, f64, f64) {
    let e = &ground.kpoints[0].eigenvalues[0];
    (
        e[0],
        0.5 * (e[2] + e[3]),
        0.25 * (e[4] + e[5] + e[6] + e[7]),
    )
}

fn atom(ctx: &Ctx, z: u32, edge: f64) -> Crystal {
    common::crystal(ctx, common::cubic(edge), &[(z, [0.5; 3])])
}

/// Argon at 6 Bohr / 6 Ha. Without spin–orbit coupling, the fully
/// relativistic operator is its exact `j`-average (`w_j D`, `w = (l+1)/(2l+1)`
/// and `l/(2l+1)`); it is compared with the scalar-relativistic table run the
/// same way. The generating atoms of the two tables differ by 2.5e-5 Ha in the
/// 3p level (the j-weighted mean of the fully relativistic pair against the
/// scalar one) and 7e-5 Ha in 3s, which is the agreement to expect, not
/// identity. With spin–orbit coupling the j-weighted centre
/// `(4 ε_{3/2} + 2 ε_{1/2})/6` stays at the averaged level up to second order.
#[test]
fn the_j_average_reproduces_the_scalar_relativistic_atom() {
    let ctx = Ctx::new();
    let argon = atom(&ctx, 18, 6.0);
    let settings = settings(6.0);
    let scalar =
        noncollinear::run(&ctx, &argon, &Pbe, &settings, &Options::new(vec![[0.0; 3]])).unwrap();
    let full = Species::bundled_relativistic(&ctx, 18).unwrap();
    let sites = vec![Site {
        species: 0,
        fractional: [0.5; 3],
    }];
    let averaged = noncollinear::run_with_species(
        &ctx,
        &argon,
        vec![full],
        sites,
        &Pbe,
        &settings,
        &Options::new(vec![[0.0; 3]]),
    )
    .unwrap();
    let coupled =
        noncollinear::run(&ctx, &argon, &Pbe, &settings, &with_orbit(vec![[0.0; 3]])).unwrap();
    assert!(scalar.converged && averaged.converged && coupled.converged);
    let (s_scalar, p_scalar, _) = shells(&scalar);
    let (s_avg, p_avg, p_avg_quartet) = shells(&averaged);
    let (s_so, p_half, p_three_halves) = shells(&coupled);
    let centre = (4.0 * p_three_halves + 2.0 * p_half) / 6.0;
    println!(
        "Ar 6 Bohr 6 Ha: scalar table E = {:.8}, s = {s_scalar:.6}, p = {p_scalar:.6}; \
         j-averaged E = {:.8}, s = {s_avg:.6}, p = {p_avg:.6}; \
         with SOC E = {:.8}, s = {s_so:.6}, p1/2 = {p_half:.6}, p3/2 = {p_three_halves:.6}, centre {centre:.6}",
        scalar.energies.total, averaged.energies.total, coupled.energies.total
    );
    // Without L·σ, p stays sixfold.
    assert!((p_avg - p_avg_quartet).abs() < 1e-7);
    // The two tables agree at the level of their generating atoms.
    assert!((p_avg - p_scalar).abs() < 3e-4, "{p_avg} vs {p_scalar}");
    assert!((s_avg - s_scalar).abs() < 3e-4, "{s_avg} vs {s_scalar}");
    // The spin–orbit term is traceless: the centre and the s level stay.
    assert!((centre - p_avg).abs() < 1e-4, "{centre} vs {p_avg}");
    assert!((s_so - s_avg).abs() < 1e-4);
    // A closed shell has no first-order spin–orbit energy.
    assert!((coupled.energies.total - averaged.energies.total).abs() < 1e-3);
}

/// Argon at 7 Bohr / 8 Ha with spin–orbit coupling: the 3p level splits into
/// a lower `j = 1/2` pair and a `j = 3/2` quartet by the splitting of the
/// generating pseudo-atom (6.45 mHa, 0.176 eV) to within 5% — the run gives
/// 6.60 mHa here and 6.54 mHa at 8 Bohr / 20 Ha (release build, by hand), so
/// the residual is cutoff and box. Every level is a Kramers pair and the
/// state stays non-magnetic.
#[test]
fn argon_3p_splitting_matches_the_generating_atom_and_levels_are_kramers_pairs() {
    let ctx = Ctx::new();
    let ground = noncollinear::run(
        &ctx,
        &atom(&ctx, 18, 7.0),
        &Pbe,
        &settings(8.0),
        &with_orbit(vec![[0.0; 3]]),
    )
    .unwrap();
    assert!(ground.converged);
    assert!(ground.spin_orbit().is_some_and(|o| !o.is_empty()));
    let reference = generator_splitting(&Species::bundled_relativistic(&ctx, 18).unwrap());
    let (_, p_half, p_three_halves) = shells(&ground);
    let splitting = p_three_halves - p_half;
    let levels = &ground.kpoints[0].eigenvalues[0];
    println!(
        "Ar 7 Bohr 8 Ha: levels {levels:?}; splitting {splitting:.6} Ha against the generator's {reference:.6} Ha"
    );
    assert!(reference > 0.006 && reference < 0.007);
    // The generators' own splittings grow with the nuclear charge.
    let lighter: Vec<f64> = [16, 17]
        .map(|z| generator_splitting(&Species::bundled_relativistic(&ctx, z).unwrap()))
        .to_vec();
    assert!(
        lighter[0] < lighter[1] && lighter[1] < reference,
        "{lighter:?}"
    );
    assert!(splitting > 0.0);
    assert!(
        (splitting / reference - 1.0).abs() < 0.05,
        "{splitting} vs {reference}"
    );
    // Kramers pairs, and the cubic box keeps the quartet together.
    for pair in levels.chunks_exact(2) {
        assert!((pair[0] - pair[1]).abs() < 1e-7, "{pair:?}");
    }
    assert!((levels[4] - levels[7]).abs() < 1e-7);
    assert!(ground.time_reversal_invariant() && ground.absolute_magnetisation == 0.0);
    assert!(
        ground.warnings.iter().all(|w| !w.contains("Kramers")),
        "{:?}",
        ground.warnings
    );
}

/// Chlorine (3p⁵) at 7 Bohr / 8 Ha with a little smearing: the hole sits in the
/// quartet, the splitting is positive, within 8% of the generating atom's
/// (whose occupations are j-weighted, 10/3 and 5/3, rather than this run's 3
/// and 2) and smaller than argon's, as the nuclear charge orders it. The run
/// gives 4.82 mHa against 4.55 mHa; it takes 18 cycles, about 35 s in a debug
/// build.
#[test]
#[ignore = "about 35 s in a debug build (18 smeared cycles); run with --ignored"]
fn chlorine_splitting_is_positive_and_below_argon() {
    let ctx = Ctx::new();
    let mut settings = settings(8.0);
    settings.occupations = Occupations::Gaussian { width: 0.001 };
    let ground = noncollinear::run(
        &ctx,
        &atom(&ctx, 17, 7.0),
        &Pbe,
        &settings,
        &with_orbit(vec![[0.0; 3]]),
    )
    .unwrap();
    assert!(ground.converged);
    let (_, p_half, p_three_halves) = shells(&ground);
    let splitting = p_three_halves - p_half;
    let chlorine = generator_splitting(&Species::bundled_relativistic(&ctx, 17).unwrap());
    let argon = generator_splitting(&Species::bundled_relativistic(&ctx, 18).unwrap());
    let sulfur = generator_splitting(&Species::bundled_relativistic(&ctx, 16).unwrap());
    println!(
        "Cl 7 Bohr 8 Ha: splitting {splitting:.6} Ha; generators S {sulfur:.6}, Cl {chlorine:.6}, Ar {argon:.6} Ha"
    );
    assert!(sulfur < chlorine && chlorine < argon);
    assert!(splitting > 0.0 && splitting < argon);
    assert!(
        (splitting / chlorine - 1.0).abs() < 0.08,
        "{splitting} vs {chlorine}"
    );
    let occupied: f64 = ground.kpoints[0].occupations[0][4..8].iter().sum();
    assert!((occupied - 3.0).abs() < 1e-6, "{occupied}");
}

fn grid_field(grid: &DenseGrid, f: &dyn Fn([f64; 3]) -> f64) -> Vec<f64> {
    let dims = grid.dims();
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
}

/// Fully relativistic chlorine and argon in an oblique cell with no inversion
/// centre: the FFT-applied operator with spin–orbit coupling equals its
/// explicit matrix under a non-collinear field; without a field the spectrum
/// at `−k` is the spectrum at `k` (time reversal), while at this `k` the
/// spin–orbit term splits the Kramers pairs that the `j`-averaged operator
/// keeps.
#[test]
fn the_spin_orbit_operator_matches_its_matrix_and_respects_time_reversal() {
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
        Species::bundled_relativistic(&ctx, 17).unwrap(),
        Species::bundled_relativistic(&ctx, 18).unwrap(),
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
    let orbit = SpinOrbit::new(&species, &sites);
    assert!(!orbit.is_empty());
    let block =
        |k: [f64; 3]| KBlock::new(&ctx, &cell, &cell, &grid, k, cutoff, &species, &sites).unwrap();
    let k = [0.13, -0.21, 0.08];
    let here = block(k);
    assert_eq!(orbit.columns(), here.projectors().len());
    let potential = SpinPotential {
        scalar: grid_field(&grid, &|x| -0.3 * x[0].cos() + 0.2 * (x[1] - x[2]).sin()),
        field: [
            grid_field(&grid, &|x| 0.11 * (x[0] + x[1]).cos()),
            grid_field(&grid, &|x| -0.07 * x[2].sin() + 0.02),
            grid_field(&grid, &|x| 0.05 * (x[0] - x[2]).cos() - 0.03 * x[1].sin()),
        ],
    };
    let n = here.sphere().len();
    let matrix = spinor::dense_with_orbit(&ctx, &grid, &here, &potential, Some(&orbit)).unwrap();
    let mut largest = 0.0_f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            largest = largest.max((matrix.get(i, j) - matrix.get(j, i).conj()).abs());
        }
    }
    assert!(largest < 1e-13, "not Hermitian: {largest}");
    let columns: Vec<Vec<Complex>> = (0..2 * n)
        .step_by(5)
        .map(|j| {
            let mut unit = vec![Complex::ZERO; 2 * n];
            unit[j] = Complex::ONE;
            unit
        })
        .collect();
    let images =
        spinor::apply_with_orbit(&ctx, &grid, &here, &potential, Some(&orbit), &columns).unwrap();
    let mut error = 0.0_f64;
    for (column, image) in (0..2 * n).step_by(5).zip(&images) {
        for (i, value) in image.iter().enumerate() {
            error = error.max((*value - matrix.get(i, column)).abs());
        }
    }
    println!("{n} plane waves: |H_FFT − H_dense| with spin–orbit = {error:.2e}");
    assert!(error < 1e-12);
    // The spin–orbit part is not zero: it changes the matrix.
    let plain = spinor::dense(&ctx, &grid, &here, &potential).unwrap();
    let mut change = 0.0_f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            change = change.max((matrix.get(i, j) - plain.get(i, j)).abs());
        }
    }
    assert!(change > 1e-4, "{change}");
    // Time reversal without a field.
    let scalar = SpinPotential::scalar(potential.scalar.clone());
    let spectrum = |k: [f64; 3], orbit: Option<&SpinOrbit>| {
        let b = block(k);
        hermitian::eigh(
            &ctx,
            &spinor::dense_with_orbit(&ctx, &grid, &b, &scalar, orbit).unwrap(),
        )
        .unwrap()
        .0
    };
    let forward = spectrum(k, Some(&orbit));
    let backward = spectrum(k.map(|x| -x), Some(&orbit));
    let mut gap = 0.0_f64;
    for (i, (a, b)) in forward.iter().zip(&backward).enumerate() {
        assert!((a - b).abs() < 1e-10, "level {i}: {a} vs {b}");
        if i % 2 == 0 {
            gap = gap.max(forward[i + 1] - forward[i]);
        }
    }
    println!("largest splitting of a spin pair at k: {gap:.3e} Ha");
    assert!(gap > 1e-5, "{gap}");
    for pair in spectrum(k, None).chunks_exact(2) {
        assert!((pair[0] - pair[1]).abs() < 1e-10);
    }
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

/// The fully relativistic hydrogen atom with a tilted moment and spin–orbit
/// coupling (its p projectors couple through `L·σ`), smeared, on one and on
/// three threads: bitwise identical.
#[test]
fn a_spin_orbit_run_is_bitwise_identical_on_one_and_three_threads() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.45, 0.5, 0.52])]);
    let mut settings = settings(4.0);
    settings.extra_bands = 1;
    settings.occupations = Occupations::Gaussian { width: 0.002 };
    let options = with_orbit(vec![[0.3, -0.2, 0.4]]);
    let run = |threads| {
        in_pool(threads, || {
            noncollinear::run(&ctx, &atom, &Pbe, &settings, &options).unwrap()
        })
    };
    let one = run(1);
    let three = run(3);
    assert!(one.converged);
    println!(
        "tilted H atom with SOC: E = {:.10} Ha, moment {:?}",
        one.energies.total, one.magnetisation
    );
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

#[test]
fn spin_orbit_with_scalar_species_and_mixtures_are_refused_by_name() {
    let ctx = Ctx::new();
    let pair = common::crystal(
        &ctx,
        common::cubic(7.0),
        &[(1, [0.5, 0.5, 0.4]), (17, [0.5, 0.5, 0.6])],
    );
    let settings = settings(4.0);
    let sites = vec![
        Site {
            species: 0,
            fractional: [0.5, 0.5, 0.4],
        },
        Site {
            species: 1,
            fractional: [0.5, 0.5, 0.6],
        },
    ];
    let unsupported = |result: qemicore_common::Result<Ground>, needle: &str| match result {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains(needle), "{what}"),
        other => panic!(
            "expected Unsupported({needle}), got {:?}",
            other.map(|g| g.converged)
        ),
    };
    let scalar = || {
        vec![
            Species::bundled(&ctx, 1).unwrap(),
            Species::bundled(&ctx, 17).unwrap(),
        ]
    };
    unsupported(
        noncollinear::run_with_species(
            &ctx,
            &pair,
            scalar(),
            sites.clone(),
            &Pbe,
            &settings,
            &with_orbit(vec![[0.0; 3]; 2]),
        ),
        "spin–orbit coupling with the scalar-relativistic pseudopotential of H",
    );
    let mixed = vec![
        Species::bundled(&ctx, 1).unwrap(),
        Species::bundled_relativistic(&ctx, 17).unwrap(),
    ];
    for options in [
        Options::new(vec![[0.0; 3]; 2]),
        with_orbit(vec![[0.0; 3]; 2]),
    ] {
        unsupported(
            noncollinear::run_with_species(
                &ctx,
                &pair,
                mixed.clone(),
                sites.clone(),
                &Pbe,
                &settings,
                &options,
            ),
            "a mixture of fully relativistic (Cl) and scalar-relativistic (H)",
        );
    }
}

/// The fully relativistic data as the species reads it: every projector
/// carries `j = l ± 1/2`, and the spin-independent and `L·σ` couplings
/// recombine into `D` on each `j` (`w + s l = 1` on `j = l + 1/2`,
/// `w − s (l+1) = 1` on `j = l − 1/2`, with `L·σ` equal to `l` and `−(l+1)`
/// there).
#[test]
fn fully_relativistic_couplings_recombine_into_the_file_operator() {
    let ctx = Ctx::new();
    let loaded = qemicore_pbc::pseudo::library::load(
        &ctx,
        qemicore_pbc::pseudo::library::FR_COLLECTION,
        "Cl",
    )
    .unwrap();
    let raw = &loaded.document().payload.arrays["PP_DIJ"].values;
    let species = Species::from_document(loaded.document()).unwrap();
    assert!(species.fully_relativistic());
    let count = species.projectors().len();
    for (i, p) in species.projectors().iter().enumerate() {
        let j = p.j().unwrap();
        let l = p.l as f64;
        assert!((j - l).abs() == 0.5 && j > 0.0);
        let lsigma = if j > l { l } else { -(l + 1.0) };
        let d = species.coupling(i, i) + lsigma * species.spin_orbit_coupling(i, i);
        assert!((d - raw[i * count + i]).abs() < 1e-14 * raw[i * count + i].abs().max(1.0));
    }
    assert!(species.orbitals().iter().all(|o| o.j().is_some()));
    let scalar = Species::bundled(&ctx, 17).unwrap();
    assert!(!scalar.fully_relativistic());
    assert!(scalar.projectors().iter().all(|p| p.j().is_none()));
    assert_eq!(scalar.spin_orbit_coupling(0, 0), 0.0);
}
