//! f shells in the orbital basis, through every stage an energy reads.
//!
//! The lattice kernels are written for any angular momentum, and the kernel
//! tests beside them pin overlap, kinetic, point-charge and fitted Coulomb
//! blocks with f shells to the molecular engine. What is tested here is the
//! periodic route above them.
//!
//! - Against the molecular code in a large cell: the overlap and kinetic
//!   lattice sums and the Bloch functions on the quadrature grid, which then
//!   have no image terms at all; the lattice-summed nuclear attraction, whose
//!   image terms are a closed form in the molecular moment integrals; and the
//!   Hartree–Fock energy, on the `L⁻³` law of `tests/molecular_limit.rs`.
//!   These use the vendored cc-pVQZ set on hydrogen (4s3p2d1f), the smallest
//!   vendored atom set that holds an f shell, spherical as distributed and
//!   Cartesian; the tests that sum Coulomb integrals put it on one atom of
//!   H2 and STO-3G on the other, which keeps a debug build to seconds.
//! - By identities that hold for any basis: rigid motion of the crystal, a
//!   k-mesh against the supercell it folds to (Hartree–Fock and MP2), the
//!   quadrature of Bloch products against the analytic lattice sums, the two
//!   fit schemes against each other, and bit identity across thread counts.
//!   These use a compact test basis, STO-3G with one f primitive per cell,
//!   Cartesian or spherical, over the compact fitting set of the folding
//!   tests, to which the folding test here adds f and g primitives. It is
//!   not a basis for any energy that is compared with a reference.
//! - Against another program: [`PYSCF`].
//! - The linear-dependency gate on triple-ζ solids is measured, not asserted
//!   to pass: see [`measure_triple_zeta_rock_salt`].

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::grid;
use qemicore_gbloch::{C, Cell, FitScheme, KPoints, Settings, fitting, mp2, overlap, rhf, xc};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Point;
use qemicore_scf::driver::{FockBuild, ScfSettings};

/// Fitting set of the tests that compare an energy with the molecular code:
/// on hydrogen it holds f shells, which the default test set does not.
const RIFIT: &str = "cc-pVTZ-RIFIT";

/// Madelung constant of a point charge in a unit cube with its images and a
/// neutralising background: `ψ(r) → 1/r − ξ/L` at the charge.
const MADELUNG: f64 = 2.837_297_479_480_62;

fn h2() -> [(u32, [f64; 3]); 2] {
    [(1, [0.0, 0.0, 0.0]), (1, [0.3, -0.2, 1.4])]
}

fn shifted(atoms: &[(u32, [f64; 3])], by: [f64; 3]) -> Vec<(u32, [f64; 3])> {
    atoms
        .iter()
        .map(|&(z, r)| (z, [r[0] + by[0], r[1] + by[1], r[2] + by[2]]))
        .collect()
}

/// cc-pVQZ on the atoms, spherical as distributed or with the shells of the
/// atoms in `cartesian` made Cartesian.
fn quadruple_zeta(atoms: &[(u32, [f64; 3])], cartesian: &[usize]) -> BasisSet {
    let mut basis = BasisSet::build("cc-pVQZ", &molecule(atoms)).expect("basis");
    for shell in &mut basis.shells {
        if cartesian.contains(&shell.atom) {
            shell.pure = false;
        }
    }
    assert!(basis.shells.iter().any(|s| s.l == 3));
    basis
}

/// cc-pVQZ on the first atom, spherical or Cartesian, and STO-3G on the
/// others.
fn mixed(atoms: &[(u32, [f64; 3])], cartesian: bool) -> BasisSet {
    let mol = molecule(atoms);
    let mut basis = BasisSet::build("cc-pVQZ", &mol).expect("basis");
    basis.shells.retain(|s| s.atom == 0);
    for shell in &mut basis.shells {
        shell.pure = !cartesian;
    }
    let minimal = BasisSet::build("STO-3G", &mol).expect("basis");
    basis
        .shells
        .extend(minimal.shells.into_iter().filter(|s| s.atom != 0));
    basis.name = "cc-pVQZ on the first atom, STO-3G on the others".into();
    assert!(basis.shells.iter().any(|s| s.l == 3 && s.pure != cartesian));
    basis
}

fn fitting_set(atoms: &[(u32, [f64; 3])], name: &str) -> BasisSet {
    BasisSet::build(name, &molecule(atoms)).expect("auxiliary")
}

/// Whether each function of `basis` belongs to an f shell.
fn in_f_shell(basis: &BasisSet) -> Vec<bool> {
    basis
        .shells
        .iter()
        .flat_map(|s| std::iter::repeat_n(s.l == 3, s.size()))
        .collect()
}

/// Which f primitive the compact test basis carries in every cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Ten Cartesian functions on the first atom of the cell, a hydrogen.
    Cartesian,
    /// Seven spherical functions on the third atom of the cell, the helium.
    Spherical,
}

/// The compact test basis: STO-3G and one f primitive per cell of [`SKEW`].
fn compact_f_basis(atoms: &[(u32, [f64; 3])], kind: Kind) -> BasisSet {
    let mut basis = BasisSet::build("STO-3G", &molecule(atoms)).expect("basis");
    for (index, &(_, r)) in atoms.iter().enumerate() {
        let centre = Point::bohr(r[0], r[1], r[2]);
        let shell = match (index % 3, kind) {
            (0, Kind::Cartesian) => Shell::new(3, vec![F_EXPONENTS[0]], &[1.0], centre, index),
            (2, Kind::Spherical) => Shell::new_pure(3, vec![F_EXPONENTS[1]], &[1.0], centre, index),
            _ => continue,
        };
        basis.shells.push(shell.expect("f"));
    }
    basis.name = "STO-3G with an f primitive".into();
    basis
}

/// Exponents of the f primitives of [`compact_f_basis`].
const F_EXPONENTS: [f64; 2] = [1.8, 2.2];

/// The compact fitting set of the folding tests and, with `high`, one
/// spherical f and one spherical g primitive on the third atom of every
/// cell, so that the fit meets an f orbital shell with auxiliary shells up to
/// its ceiling.
fn compact_f_auxiliary(atoms: &[(u32, [f64; 3])], high: bool) -> BasisSet {
    let mut auxiliary = compact_auxiliary(atoms);
    for (index, &(_, r)) in atoms.iter().enumerate() {
        if !high || index % 3 != 2 {
            continue;
        }
        let centre = Point::bohr(r[0], r[1], r[2]);
        auxiliary
            .shells
            .push(Shell::new_pure(3, vec![1.5], &[1.0], centre, index).expect("f"));
        auxiliary
            .shells
            .push(Shell::new_pure(4, vec![2.0], &[1.0], centre, index).expect("g"));
    }
    auxiliary.name = "compact test auxiliary".into();
    auxiliary
}

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    }
}

struct Solved {
    state: rhf::RhfResult,
    correlation: f64,
    /// Whether the fit kept every auxiliary function at every transfer.
    whole: bool,
    /// The fit's own estimate of its lattice-sum error.
    estimate: f64,
}

/// The compact problem: which f primitive, and whether the fitting set
/// reaches g.
#[derive(Debug, Clone, Copy)]
struct Compact {
    kind: Kind,
    high: bool,
}

/// Hartree–Fock and MP2 of `n` copies of a cell in the compact test basis.
fn solve(
    compact: Compact,
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    n: [u32; 3],
    divisions: [u32; 3],
    settings: &Settings,
) -> Solved {
    let ctx = Ctx::new();
    let (v, all) = replicate(vectors, atoms, n);
    let crystal = crystal(v, &all);
    let basis = compact_f_basis(&all, compact.kind);
    let auxiliary = compact_f_auxiliary(&all, compact.high);
    let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit");
    let mut state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings).expect("RHF");
    assert!(state.converged);
    let correlated = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
    let cells = f64::from(n[0] * n[1] * n[2]);
    state.energy_total /= cells;
    Solved {
        whole: fitted.rank.iter().all(|&r| r == fitted.auxiliary_functions),
        estimate: fitted.coulomb_estimate(),
        correlation: correlated.energy_correlation / cells,
        state,
    }
}

/// In a cell no image reaches across, `S(Γ)` and `T(Γ)` with f shells are
/// the molecular matrices, and every function is normalised: spherical f on
/// one atom and Cartesian f on the other.
#[test]
fn overlap_and_kinetic_sums_with_f_shells_are_the_molecular_matrices_in_a_large_cell() {
    let ctx = Ctx::new();
    let atoms = shifted(&h2(), [1.0, 2.0, 3.0]);
    let basis = quadruple_zeta(&atoms, &[1]);
    let (n, is_f) = (basis.n_functions(), in_f_shell(&basis));
    assert_eq!(is_f.iter().filter(|&&f| f).count(), 7 + 10);
    let mol = molecule(&atoms);
    let get = |op| {
        MdEngine::new()
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .expect("matrix")
    };
    let (s, t) = (
        get(OneElectronOperator::Overlap),
        get(OneElectronOperator::Kinetic),
    );
    let crystal = crystal(cube(40.0), &atoms);
    let auxiliary = fitting_set(&atoms, JKFIT);
    let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let one = overlap::run(&ctx, &cell, &gamma, &Settings::default()).expect("overlap");
    let (mut worst_s, mut worst_t, mut norm) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        norm = norm.max((one.overlap[0].get(i, i).re - 1.0).abs());
        for j in 0..n {
            if is_f[i] || is_f[j] {
                worst_s = worst_s.max((one.overlap[0].get(i, j) - C::real(s.get(i, j))).abs());
                worst_t = worst_t.max((one.kinetic[0].get(i, j) - C::real(t.get(i, j))).abs());
            }
        }
    }
    println!(
        "{n} functions: S within {worst_s:.1e}, T within {worst_t:.1e} of the molecular \
         matrices on the elements with an f function; self-overlaps within {norm:.1e} of one"
    );
    assert!(worst_s < 1e-12 && worst_t < 1e-12 && norm < 1e-12);
}

/// The lattice-summed nuclear attraction with f shells against a closed form
/// in molecular integrals. The potential of a point charge with its images
/// and background, without its cell average, is `1/r − ξ/L + (2π/3L³) r² +
/// O(r⁴/L⁵)` in a cube, so
///
/// ```text
/// V(Γ)_μν = V_μν − Σ_A Z_A [ −(ξ/L) S_μν + (2π/3L³) ⟨μ|(r − R_A)²|ν⟩ ] + O(L⁻⁵)
/// ```
///
/// with every matrix on the right from the molecular engine.
#[test]
fn the_nuclear_attraction_sum_with_f_shells_has_its_closed_form_in_a_large_cell() {
    let ctx = Ctx::new();
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    let mut residuals = Vec::new();
    for l in [16.0, 24.0] {
        let atoms = shifted(&h2(), [0.37 * l, 0.41 * l, 0.45 * l]);
        let basis = mixed(&atoms, true);
        let (n, is_f) = (basis.n_functions(), in_f_shell(&basis));
        let mol = molecule(&atoms);
        let get = |op| {
            MdEngine::new()
                .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
                .expect("matrix")
        };
        let s = get(OneElectronOperator::Overlap);
        let v = get(OneElectronOperator::NuclearAttraction);
        let moments: Vec<_> = Axis::ALL
            .into_iter()
            .map(|axis| {
                (
                    axis.index(),
                    get(OneElectronOperator::Dipole(axis)),
                    get(OneElectronOperator::SecondMoment(axis, axis)),
                )
            })
            .collect();
        let crystal = crystal(cube(l), &atoms);
        // The attraction is summed exactly, not fitted: one s function per
        // atom is all the fit needs to exist.
        let auxiliary = BasisSet {
            shells: (0..atoms.len())
                .map(|index| {
                    let r = atoms[index].1;
                    let centre = Point::bohr(r[0], r[1], r[2]);
                    Shell::new(0, vec![1.0], &[1.0], centre, index).expect("s")
                })
                .collect(),
            name: "one s primitive per atom".into(),
        };
        let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
        let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
        let one = overlap::run(&ctx, &cell, &gamma, &settings).expect("overlap");
        let fitted = fitting::run_pairs(
            &ctx,
            &cell,
            &gamma,
            &one,
            &settings,
            fitting::Pairs::Diagonal,
        )
        .expect("fit");
        let (mut bare, mut corrected, mut others) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..n {
            for j in 0..n {
                let mut images = 0.0;
                for &(z, r) in &atoms {
                    let mut spread = 0.0;
                    for (axis, dipole, second) in &moments {
                        let x = r[*axis];
                        spread +=
                            second.get(i, j) - 2.0 * x * dipole.get(i, j) + x * x * s.get(i, j);
                    }
                    images -= f64::from(z)
                        * (-MADELUNG / l * s.get(i, j) + 2.0 * PI / (3.0 * l.powi(3)) * spread);
                }
                let periodic = fitted.nuclear[0].get(i, j);
                let residual = (periodic - C::real(v.get(i, j) + images)).abs();
                if is_f[i] || is_f[j] {
                    bare = bare.max((periodic - C::real(v.get(i, j))).abs());
                    corrected = corrected.max(residual);
                } else {
                    others = others.max(residual);
                }
            }
        }
        println!(
            "L {l:4.1}: V(Γ) − V_mol on elements with an f function {bare:.2e}; after the \
             image terms {corrected:.2e} (elements without one: {others:.2e})"
        );
        residuals.push((bare, corrected, others));
    }
    let (near, far) = (residuals[0], residuals[1]);
    assert!(far.0 > 1e-2, "the image terms are not being tested");
    assert!(far.1 < 1e-5, "L = 24: {:e}", far.1);
    // What is left is the next order of the expansion: it falls as L⁻⁵, a
    // factor of 7.6 between the two cells, and is no larger than on the
    // elements without an f function.
    let ratio = near.1 / far.1;
    assert!((6.5..8.5).contains(&ratio), "ratio {ratio}");
    assert!(far.1 <= far.2);
}

/// Energy, occupied-orbital spread and squared dipole of the isolated
/// molecule: `common::isolated` for an explicit basis and a named fit.
fn isolated_in(atoms: &[(u32, [f64; 3])], basis: &BasisSet) -> (f64, f64, f64) {
    let mol = molecule(atoms);
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: RIFIT },
        // The default guess rebuilds each atom in the basis the set is named
        // after, which a basis put together from two sets is not.
        guess: qemicore_scf::guess::InitialGuess::Gwh,
        ..ScfSettings::default()
    };
    let scf = qemicore_scf::rhf::run(&ctx, &mol, basis, &engine, settings).expect("RHF");
    let (n, occupied) = (basis.n_functions(), scf.n_occupied);
    let expectation = |operator, i: usize, j: usize| {
        let m = engine
            .one_electron(&ctx, &mol, basis, operator, Derivative::Value)
            .expect("moment");
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                acc += scf.coefficients.get(mu, i) * m.get(mu, nu) * scf.coefficients.get(nu, j);
            }
        }
        acc
    };
    let (mut spread, mut dipole_squared) = (0.0, 0.0);
    for axis in Axis::ALL {
        let mut dipole: f64 = atoms
            .iter()
            .map(|&(z, r)| f64::from(z) * r[axis.index()])
            .sum();
        for i in 0..occupied {
            spread += expectation(OneElectronOperator::SecondMoment(axis, axis), i, i);
            dipole -= 2.0 * expectation(OneElectronOperator::Dipole(axis), i, i);
            for j in 0..occupied {
                spread -= expectation(OneElectronOperator::Dipole(axis), i, j).powi(2);
            }
        }
        dipole_squared += dipole * dipole;
    }
    (scf.energy_total, spread, dipole_squared)
}

/// `E(L) − E_mol` for the molecule in a cube of edge `l`.
fn excess(atoms: &[(u32, [f64; 3])], cartesian: bool, l: f64, reference: f64) -> f64 {
    let ctx = Ctx::new();
    let placed = shifted(atoms, [0.37 * l, 0.41 * l, 0.45 * l]);
    let crystal = crystal(cube(l), &placed);
    let (basis, auxiliary) = (mixed(&placed, cartesian), fitting_set(&placed, RIFIT));
    let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    let result = rhf::run(&ctx, &cell, &kpoints, &settings).expect("RHF");
    assert_eq!(result.overlap_dropped, [0]);
    result.energy_total - reference
}

/// H2 with cc-pVQZ (4s3p2d1f) on one atom over a fitting set with f shells:
/// the energy approaches the molecular one on the `L⁻³` law derived in
/// `tests/molecular_limit.rs`, dipole term included, with spherical shells
/// and with Cartesian ones (whose molecular energy is another number).
#[test]
fn hydrogen_with_f_shells_approaches_the_molecular_energy_by_the_derived_law() {
    let atoms = h2();
    for (cartesian, edges) in [(false, &[12.0, 16.0][..]), (true, &[16.0][..])] {
        let (energy, spread, dipole_squared) = isolated_in(&atoms, &mixed(&atoms, cartesian));
        let law = -(4.0 * PI / 3.0) * spread - (2.0 * PI / 3.0) * dipole_squared;
        println!(
            "Cartesian {cartesian}: molecular RHF {energy:.10}, spread {spread:.6}, |μ|² \
             {dipole_squared:.6}, predicted coefficient {law:.6}"
        );
        let mut rows = Vec::new();
        for &l in edges {
            let d = excess(&atoms, cartesian, l, energy);
            let (coefficient, corrected) = (d * l.powi(3), d - law / l.powi(3));
            println!(
                "L {l:5.1}  E − E_mol {d:+.3e}  × L³ {coefficient:+.6}  after the L⁻³ law \
                 {corrected:+.3e}"
            );
            rows.push((coefficient, corrected));
        }
        let last = rows[rows.len() - 1];
        assert!((last.0 / law - 1.0).abs() < 5e-3, "coefficient at L = 16");
        assert!(last.1.abs() < 2e-5, "L = 16: {:e}", last.1);
        assert!(rows[0].1.abs() >= last.1.abs());
    }
}

/// A proper rotation about a skew axis.
fn rotation() -> [[f64; 3]; 3] {
    let axis = [0.36, -0.48, 0.8];
    let (sin, cos) = 0.83_f64.sin_cos();
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let cross = match (i, j) {
                (0, 1) => -axis[2],
                (1, 0) => axis[2],
                (0, 2) => axis[1],
                (2, 0) => -axis[1],
                (1, 2) => -axis[0],
                (2, 1) => axis[0],
                _ => 0.0,
            };
            let unit = f64::from(u8::from(i == j));
            r[i][j] = cos * unit + sin * cross + (1.0 - cos) * axis[i] * axis[j];
        }
    }
    r
}

fn rotate(r: &[[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| r[i][0] * x[0] + r[i][1] * x[1] + r[i][2] * x[2])
}

/// Translating the atoms by a vector incommensurate with the lattice, or
/// rotating the whole crystal, changes neither energy. A rotation mixes the
/// seven spherical f functions among themselves.
#[test]
fn energies_with_f_shells_are_invariant_to_translation_and_rotation() {
    let (settings, compact) = (
        loose(),
        Compact {
            kind: Kind::Spherical,
            high: false,
        },
    );
    let run = |vectors, atoms: &[(u32, [f64; 3])]| {
        solve(compact, vectors, atoms, [1, 1, 1], [2, 1, 1], &settings)
    };
    let reference = run(SKEW, &h2_he());
    let translated = run(SKEW, &shifted(&h2_he(), [0.731, -1.213, 2.057]));
    let r = rotation();
    let turned: Vec<(u32, [f64; 3])> = h2_he().iter().map(|&(z, x)| (z, rotate(&r, x))).collect();
    let rotated = run(SKEW.map(|v| rotate(&r, v)), &turned);
    for (label, other) in [("translation", &translated), ("rotation", &rotated)] {
        let hf = other.state.energy_total - reference.state.energy_total;
        let correlation = other.correlation - reference.correlation;
        println!(
            "{label}: RHF {:.10} moves {hf:+.2e}, MP2 {:.10} moves {correlation:+.2e}",
            reference.state.energy_total, reference.correlation
        );
        assert!(hf.abs() < 1e-10 && correlation.abs() < 1e-10, "{label}");
    }
}

/// The energy per cell on a two-point mesh equals that of the doubled cell
/// at Γ, Hartree–Fock and MP2, with a Cartesian f shell in the basis and f
/// and g shells in a fit the metric keeps whole.
#[test]
fn a_two_point_mesh_with_f_shells_equals_the_doubled_cell() {
    let (settings, compact) = (
        loose(),
        Compact {
            kind: Kind::Cartesian,
            high: true,
        },
    );
    let folded = solve(compact, SKEW, &h2_he(), [1, 1, 1], [2, 1, 1], &settings);
    let unfolded = solve(compact, SKEW, &h2_he(), [2, 1, 1], [1, 1, 1], &settings);
    let hf = folded.state.energy_total - unfolded.state.energy_total;
    let correlation = folded.correlation - unfolded.correlation;
    println!(
        "2x1x1: RHF mesh {:.10} supercell {:.10} difference {hf:+.2e}; MP2 mesh {:.10} \
         supercell {:.10} difference {correlation:+.2e} ({} cycles)",
        folded.state.energy_total,
        unfolded.state.energy_total,
        folded.correlation,
        unfolded.correlation,
        folded.state.history.len()
    );
    assert!(folded.state.history.len() > 2);
    assert!(
        folded.whole && unfolded.whole,
        "the fit discarded functions"
    );
    assert!(hf.abs() < 1e-11 && correlation.abs() < 1e-11);
    // Without the f shell the same cell and fit correlate a quarter less:
    // the identity is tested on integrals over f functions.
    assert!(folded.correlation < -0.013);
}

/// One, two and eight threads give the same bits with f shells. Bit identity
/// holds at any threshold; loose ones keep one thread fast.
#[test]
fn results_with_f_shells_are_bitwise_identical_on_one_two_and_eight_threads() {
    let settings = Settings {
        pair_threshold: 1e-4,
        short_range_threshold: 1e-4,
        reciprocal_threshold: 1e-6,
        convergence: 1e-7,
        ..Settings::default()
    };
    let compact = Compact {
        kind: Kind::Cartesian,
        high: false,
    };
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| solve(compact, SKEW, &h2_he(), [1, 1, 1], [2, 1, 1], &settings))
    };
    let one = run(1);
    for threads in [2, 8] {
        let many = run(threads);
        assert_eq!(
            one.state.energy_total.to_bits(),
            many.state.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(
            one.correlation.to_bits(),
            many.correlation.to_bits(),
            "{threads} threads"
        );
        for (a, b) in one.state.fock.iter().zip(&many.state.fock) {
            let same =
                a.as_slice().iter().zip(b.as_slice()).all(|(x, y)| {
                    x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
                });
            assert!(same, "{threads} threads changed the Fock matrix");
        }
    }
}

/// The range-separated fit takes an f shell through its compact and diffuse
/// parts: its energies approach those of the compensated fit as the
/// thresholds tighten, by the bar of `tests/range_separated.rs`, which the
/// same cell without f shells meets with differences of the same size.
#[test]
fn the_two_fit_schemes_agree_with_f_shells() {
    let at = |threshold: f64, fit: FitScheme| Settings {
        pair_threshold: threshold,
        short_range_threshold: threshold,
        reciprocal_threshold: threshold * 1e-2,
        convergence: 1e-9,
        fit,
        ..Settings::default()
    };
    let compact = Compact {
        kind: Kind::Cartesian,
        high: false,
    };
    let run = |settings: Settings| solve(compact, SKEW, &h2_he(), [1, 1, 1], [2, 1, 1], &settings);
    let mut previous = f64::INFINITY;
    for threshold in [1e-5, 1e-7] {
        let old = run(at(threshold, FitScheme::Compensated));
        let new = run(at(threshold, FitScheme::range_separated()));
        let hf = (new.state.energy_total - old.state.energy_total).abs();
        let correlation = (new.correlation - old.correlation).abs();
        let estimate = old.estimate + new.estimate;
        println!(
            "thresholds {threshold:e}: RHF {:.12}, |ΔE| {hf:.2e}; MP2 {:.12}, |ΔE_c| \
             {correlation:.2e}; estimates sum to {estimate:.2e}",
            old.state.energy_total, old.correlation
        );
        assert!(hf < 20.0 * estimate, "{hf:e} against {estimate:e}");
        assert!(
            correlation < estimate,
            "{correlation:e} against {estimate:e}"
        );
        assert!(hf < 0.1 * previous, "{hf:e} after {previous:e}");
        previous = hf;
    }
}

/// The Bloch functions of f shells on the quadrature grid: at Γ in a large
/// cell they are the molecular functions, values and gradients, spherical
/// and Cartesian; on a mesh with complex phases the quadrature of
/// `φ*_μk φ_νk` and of `½ ∇φ*_μk · ∇φ_νk` over the cell are the analytic
/// `S(k)` and `T(k)`.
#[test]
fn bloch_functions_of_f_shells_on_the_grid_are_the_molecular_ones_and_integrate_to_the_sums() {
    let ctx = Ctx::new();
    let atoms = shifted(&h2(), [20.0, 20.3, 19.6]);
    let basis = quadruple_zeta(&atoms, &[1]);
    let is_f = in_f_shell(&basis);
    let crystal_large = crystal(cube(40.0), &atoms);
    let cell = Cell::from_basis_sets(
        &ctx,
        &crystal_large,
        0,
        basis.clone(),
        fitting_set(&atoms, JKFIT),
    )
    .expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    let grid = grid::run(&ctx, &cell, coarse_grid(16, 9)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-13).expect("sample");
    let points: Vec<Point> = grid
        .points
        .iter()
        .map(|p| Point::bohr(p[0], p[1], p[2]))
        .collect();
    let reference =
        qemicore_dft::basis_eval::evaluate(&ctx, &basis, &points, true).expect("molecular");
    let (mut worst_value, mut worst_gradient, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for p in 0..grid.len() {
        for mu in (0..basis.n_functions()).filter(|&mu| is_f[mu]) {
            let value = sampled.value(p, 0, mu);
            let gradient = sampled.gradient(p, 0, mu);
            let expected = reference.gradient(p, mu);
            worst_value = worst_value.max((value.re - reference.row(p)[mu]).abs() + value.im.abs());
            largest = largest.max(value.re.abs());
            for axis in 0..3 {
                worst_gradient = worst_gradient
                    .max((gradient[axis].re - expected[axis]).abs() + gradient[axis].im.abs());
            }
        }
    }
    println!(
        "{} points: f functions within {worst_value:.1e}, their gradients within \
         {worst_gradient:.1e} of the molecular evaluation (largest value {largest:.2})",
        grid.len()
    );
    assert!(largest > 0.1);
    assert!(worst_value < 1e-13 && worst_gradient < 1e-12);

    let atoms = h2_he();
    let crystal_small = crystal(SKEW, &atoms);
    let cell = Cell::from_basis_sets(
        &ctx,
        &crystal_small,
        0,
        compact_f_basis(&atoms, Kind::Cartesian),
        compact_f_auxiliary(&atoms, false),
    )
    .expect("cell");
    let n = cell.basis().n_functions();
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 2])).expect("mesh");
    let grid = grid::run(&ctx, &cell, coarse_grid(60, 29)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-12).expect("sample");
    let one = overlap::run(&ctx, &cell, &kpoints, &Settings::default()).expect("overlap");
    let (mut worst_overlap, mut worst_kinetic, mut complex) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..kpoints.len() {
        for mu in 3..n {
            for nu in 0..n {
                let (mut s, mut kinetic) = (C::ZERO, C::ZERO);
                for (p, &w) in grid.weights.iter().enumerate() {
                    s += (sampled.value(p, k, mu).conj() * sampled.value(p, k, nu)).scale(w);
                    let (a, b) = (sampled.gradient(p, k, mu), sampled.gradient(p, k, nu));
                    for axis in 0..3 {
                        kinetic += (a[axis].conj() * b[axis]).scale(0.5 * w);
                    }
                }
                complex = complex.max(s.im.abs());
                worst_overlap = worst_overlap.max((s - one.overlap[k].get(mu, nu)).abs());
                worst_kinetic = worst_kinetic.max((kinetic - one.kinetic[k].get(mu, nu)).abs());
            }
        }
    }
    println!(
        "quadrature of S(k) within {worst_overlap:.1e}, of T(k) within {worst_kinetic:.1e} on \
         the rows of the f functions (largest imaginary part {complex:.2})"
    );
    assert!(complex > 1e-3, "the sums are real; nothing tested");
    // Quadrature level: the f primitives are steeper than STO-3G.
    assert!(worst_overlap < 5e-5 && worst_kinetic < 2e-4);
}

/// PySCF 2.13.0 (2026-11-18, one-time output of a local
/// installation; no test runs Python): `(divisions, E_HF, E_corr)` per cell
/// in Hartree for H2 in a 6 Bohr cube, cc-pVQZ on the first atom and STO-3G
/// on the second over cc-pVTZ-RIFIT. Both programs hold the same shells: the
/// script reads them from this repository's `data/basis/*.qbas` files, where
/// a contraction is a column padded with zeros.
///
/// ```python
/// import sys, numpy as np
/// from pyscf.pbc import gto, scf, mp, df
///
/// def qbas(path, element):
///     shells, current, inside = [], None, False
///     for line in open(path):
///         words = line.split()
///         if not words:
///             continue
///         if words[0] == "element":
///             inside = words[1] == element
///         elif inside and words[0] == "shell":
///             current = ["spdfghi".index(words[1])]
///             shells.append(current)
///         elif inside and current is not None and float(words[1]) != 0.0:
///             current.append([float(w) for w in words])
///     return shells
///
/// root = sys.argv[1]  # data/basis
/// cell = gto.Cell()
/// cell.unit = "Bohr"
/// cell.a = np.eye(3) * 6.0
/// cell.atom = [["H@1", (1.5, 1.5, 1.5)], ["H@2", (1.5, 1.5, 2.9)]]
/// cell.basis = {"H@1": qbas(root + "/cc-pvqz.qbas", "H"),
///               "H@2": qbas(root + "/sto-3g.qbas", "H")}
/// cell.precision = 1e-12
/// cell.build()
/// for n in ([1, 1, 1], [2, 1, 1]):
///     kpts = cell.make_kpts(n)
///     mf = scf.KRHF(cell, kpts, exxdiv="ewald")
///     mf.with_df = df.GDF(cell, kpts)
///     mf.with_df.auxbasis = {"H": qbas(root + "/cc-pvtz-rifit.qbas", "H")}
///     mf.conv_tol = 1e-12
///     e_hf = mf.kernel()
///     pt = mp.KMP2(mf)
///     pt.kernel()
///     print(n, f"{e_hf:.12f} {pt.e_corr:.12f}")
/// ```
const PYSCF: [([u32; 3], f64, f64); 2] = [
    ([1, 1, 1], -1.258_104_947_391, -0.023_104_838_067),
    ([2, 1, 1], -1.208_200_576_132, -0.025_964_336_288),
];

/// Hartree–Fock and MP2 of the cell of [`PYSCF`]: the energies, and the
/// fit's estimate of its lattice-sum error.
fn against_pyscf(divisions: [u32; 3], settings: &Settings) -> (f64, f64, f64) {
    let ctx = Ctx::new();
    let atoms = [(1, [1.5, 1.5, 1.5]), (1, [1.5, 1.5, 2.9])];
    let crystal = crystal(cube(6.0), &atoms);
    let (basis, auxiliary) = (mixed(&atoms, false), fitting_set(&atoms, RIFIT));
    let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit");
    assert!(fitted.rank.iter().all(|&r| r == fitted.auxiliary_functions));
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings).expect("RHF");
    let result = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
    (
        state.energy_total,
        result.energy_correlation,
        fitted.coulomb_estimate(),
    )
}

/// A cell with an f shell against another periodic Gaussian program, at the
/// zone centre and the default thresholds: the Hartree–Fock energy agrees
/// within the fit's own estimate of its lattice-sum error. Measured:
/// +3.9e-8 Hartree against an estimate of 7.4e-8, and +3.5e-10 on the
/// correlation energy; [`measure_against_pyscf`] has the tighter numbers.
#[test]
fn an_f_shell_cell_reproduces_another_program() {
    let settings = Settings {
        convergence: 1e-10,
        ..Settings::default()
    };
    let (divisions, hf, correlation) = PYSCF[0];
    let (energy, e2, estimate) = against_pyscf(divisions, &settings);
    println!(
        "{divisions:?}: HF {energy:.12} (PySCF {:+.2e}, estimate {estimate:.1e}), E2 {e2:.12} \
         ({:+.2e})",
        energy - hf,
        e2 - correlation
    );
    assert!((energy - hf).abs() < estimate && estimate < 1e-7);
    assert!((e2 - correlation).abs() < 1e-8);
}

/// A measurement, not a test: both meshes of [`PYSCF`] at the default
/// thresholds, at thresholds a thousand times tighter and on the
/// range-separated fit. Run with `--ignored --nocapture`.
#[test]
#[ignore = "a one-off measurement against PySCF, minutes in a debug build"]
fn measure_against_pyscf() {
    let tight = Settings {
        pair_threshold: 1e-12,
        short_range_threshold: 1e-12,
        reciprocal_threshold: 1e-13,
        ..Settings::default()
    };
    let separated = Settings {
        fit: FitScheme::range_separated(),
        ..Settings::default()
    };
    for (divisions, hf, correlation) in PYSCF {
        for (label, settings) in [
            ("default", Settings::default()),
            ("tight", tight),
            ("range-separated", separated),
        ] {
            let settings = Settings {
                convergence: 1e-10,
                ..settings
            };
            let (energy, e2, estimate) = against_pyscf(divisions, &settings);
            println!(
                "{divisions:?} {label}: HF {energy:.12} (PySCF {:+.2e}, estimate {estimate:.1e}), \
                 E2 {e2:.12} ({:+.2e})",
                energy - hf,
                e2 - correlation
            );
        }
    }
}

/// A measurement, not a test: what the linear-dependency gate says about
/// triple-ζ sets, f shells included, on rock-salt LiH at its experimental
/// lattice constant. Run with `--ignored --nocapture`.
#[test]
#[ignore = "a one-off measurement of the condition-number gate"]
fn measure_triple_zeta_rock_salt() {
    let ctx = Ctx::new();
    let (vectors, atoms) = lih(7.72);
    let crystal = crystal(vectors, &atoms);
    for name in ["cc-pVDZ", "def2-SVP", "def2-TZVP", "def2-TZVPP", "cc-pVTZ"] {
        let cell = match Cell::new(&ctx, &crystal, 0, name, JKFIT) {
            Ok(cell) => cell,
            Err(error) => {
                println!("{name}: refused at the cell: {error}");
                continue;
            }
        };
        let lmax = cell.basis().shells.iter().map(|s| s.l).max().unwrap_or(0);
        for divisions in [[1, 1, 1], [2, 2, 2]] {
            let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
            let started = std::time::Instant::now();
            match overlap::run(&ctx, &cell, &kpoints, &Settings::default()) {
                Ok(one) => println!(
                    "{name} ({} functions, l ≤ {lmax}), mesh {divisions:?}: admitted; smallest \
                     eigenvalue of S(k) {:.2e}, directions projected out {:?}, {} images, {:.1} s",
                    cell.basis().n_functions(),
                    one.smallest_eigenvalue
                        .iter()
                        .fold(f64::INFINITY, |m, &v| m.min(v)),
                    one.dropped,
                    one.pair_images,
                    started.elapsed().as_secs_f64()
                ),
                Err(error) => println!(
                    "{name} ({} functions, l ≤ {lmax}), mesh {divisions:?}: {error}",
                    cell.basis().n_functions()
                ),
            }
        }
    }
}
