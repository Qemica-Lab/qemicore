//! The stability solver against the whole orbital Hessian, on molecules.
//!
//! Every reference here is an eigenvalue of the Hessian built densely: one
//! product per unit rotation, symmetrized, diagonalized by the dense solver.
//! That costs as many products as there are rotations, which is what the
//! Davidson solve in `qemicore_scf::stability` exists to avoid, so the
//! molecules are small; and it shares nothing with the solve but the product
//! itself.
//!
//! What it holds the solver to, class by class and on dense, density-fitted
//! and integral-direct two-electron providers alike: the eigenvalue it calls
//! lowest is the lowest, and where an unrestricted determinant has the zero
//! mode of a spin rotation, that mode (or something below it) is what is
//! returned.
//!
//! And what it holds the cost to. A class of at most 48 rotations is
//! diagonalized, not searched: exactly one product per rotation, and a record
//! that says exhaustive. A larger class is searched, its record never says
//! exhaustive, and it may spend at most [`COST_MULTIPLE`] times the products
//! the single-root solve spends on the same Hessian. The figures the solver's
//! constants were chosen on come from Hessians that are not in the
//! repository; these bounds are the part of that claim the tree can repeat.
//!
//! # The two misses this was written against
//!
//! Both are ethynyl, and both are reproduced below with a port of the solve
//! that made them ([`single_root`]): one followed root, started from one dense
//! vector and the six softest coordinates.
//!
//! *The spin-flip class.* For density-fitted UHF/cc-pVDZ it returned `+0.058`
//! Ha, converged — the degenerate pair that is the *second* eigenvalue — and
//! `-6e-11` over exact integrals. The fitted Hessian was not at fault: built
//! densely it has the zero mode too, and the fitted and exact spectra agree
//! to `2e-6` Ha. The followed root met its residual tolerance (`7.5e-6`
//! against `1e-5`) at the ninth iteration, when the zero mode was a `5e-5`
//! admixture of it; over exact integrals the residual was still `4.8e-5` at
//! the eighth and the zero mode took the root's place at the ninth. Of
//! STO-3G, 6-31G, 6-31G* and cc-pVDZ, cc-pVDZ is the smallest basis in which
//! this happened. The zero mode is soft through exchange alone — its
//! coordinates' diagonal is of the order of a Hartree — so the solver is now
//! handed the generator of the spin rotation as a start.
//!
//! *The real class.* For fitted UHF/6-31G* it returned `+0.247`, converged,
//! again a degenerate pair, where the lowest eigenvalue is `+0.229`: a
//! combination of eight π→π* rotations whose diagonals are near `1.3` Ha, of
//! which the six softest coordinates hold half. No sign was wrong, but the
//! eigenvalue was not the lowest. The solver now starts from the sixteen
//! softest coordinates with their shell completed and follows four roots.
//!
//! *Where they are reproduced.* At the production tolerance both misses
//! were a coin toss. Whether the followed root met `1e-5` at the ninth
//! iteration, or carried on to the twentieth and found the lower one, turned
//! on the last bits of the Hessian. Over a ±0.04 Å grid of C≡C and C–H
//! lengths it came out either way at neighbouring points on both providers,
//! and the last-bit changes to the integral kernel of commit bfbcde0 turned
//! both recorded misses into finds. At [`TRAP_TOLERANCE`] the miss is robust:
//! measured 2026-11-01 on a ±4e-4 Å grid of both lengths around the W4-11
//! geometry, the single-root solve returned the pair for every point,
//! provider and class (50 of 50 each). The window is `3e-4` to `1e-3` for the
//! real class and `3e-4` to `3e-3` for the spin flip. So the fixtures below
//! show the trap there, and hold the present solver to the lowest root at
//! the same tolerance.

use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::{
    ScfSettings,
    driver::{DEFAULT_AUXILIARY, FockBuild, Prepared, prepare},
    rhf, rohf,
    soscf::{self, Rotation, SecondOrder},
    stability::{FOLLOWED_ROOTS, MAX_SUBSPACE, Mode, Search, StabilitySettings, lowest_mode},
    uhf,
};
use qemicore_tensor::{dense::Matrix, linalg};

/// Largest admitted difference between the solver's lowest eigenvalue and the
/// dense one, in Hartree. The solves run at the production residual tolerance
/// of `1e-5`; a Ritz value is second-order in its residual.
const AGREEMENT: f64 = 1e-7;

/// Largest magnitude at which an eigenvalue is read as the spin-rotation zero
/// mode: the noise of a density converged to the default SCF tolerance, which
/// is `5e-9` Ha at worst on the references below.
const ZERO_MODE: f64 = 1e-7;

/// Most Hessian-vector products a searched class may spend, as a multiple of
/// what the single-root solve this replaced ([`single_root`]) spends on the
/// same Hessian at the same controls. Each product is a Fock-like build, so
/// this is the cost of the analysis; a change that doubled it would fail
/// here. Three is the worst case of the measurement the solver's constants
/// rest on, which is not in the repository; the cases below are.
const COST_MULTIPLE: u32 = 3;

/// The residual tolerance at which the single-root solve's misses on ethynyl
/// are reproduced: the middle, on a log scale, of the window in which they
/// are robust to last-bit changes (see the module documentation).
const TRAP_TOLERANCE: f64 = 5e-4;

const DENSE: (&str, FockBuild) = ("dense", FockBuild::Dense);
const FITTED: (&str, FockBuild) = (
    "fitted",
    FockBuild::DensityFitted {
        auxiliary: DEFAULT_AUXILIARY,
    },
);
const DIRECT: (&str, FockBuild) = ("direct", FockBuild::Direct);

fn molecule(xyz: &str, multiplicity: u32) -> Molecule {
    qemicore_mol::io::xyz::parse(xyz, 0, multiplicity).expect("geometry")
}

// W4-11 geometries, in Angstrom, but for the stretched hydrogen molecule and
// the three minimal-basis radicals after ethynyl.
const H2_STRETCHED: &str = "2\nh2\nH 0.0 0.0 0.0\nH 0.0 0.0 2.0\n";
const BH: &str = "2\nbh\nB 0.000000 0.000000 0.205543\nH 0.000000 0.000000 -1.027713\n";
const OH: &str = "2\noh\nO 0.000000 0.000000 0.107851\nH 0.000000 0.000000 -0.862809\n";
const CH2: &str = "3\nch2\nC 0.000000 0.000000 0.106011\nH 0.000000 0.990291 -0.318032\n\
                   H 0.000000 -0.990291 -0.318032\n";
const CCH: &str = "3\ncch\nC 0.000000 0.000000 0.734134\nC 0.000000 0.000000 -0.477182\n\
                   H 0.000000 0.000000 -1.541710\n";
const CH3: &str = "4\nch3\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.934441 0.0\n\
                   H -0.5395 -0.934441 0.0\n";
const NH2: &str = "3\nnh2\nN 0.0 0.0 0.141\nH 0.0 0.802 -0.494\nH 0.0 -0.802 -0.494\n";
const O2: &str = "2\no2\nO 0.0 0.0 0.0\nO 0.0 0.0 1.208\n";
const C_ATOM: &str = "1\nc\nC 0.0 0.0 0.0\n";
const BECL2: &str = "3\nbecl2\nBe 0.000000 0.000000 0.000000\nCl 0.000000 0.000000 1.799840\n\
                     Cl 0.000000 0.000000 -1.799840\n";

fn settings(fock: FockBuild) -> ScfSettings {
    ScfSettings {
        fock,
        ..ScfSettings::default()
    }
}

/// The reference's own operators, rebuilt: the two-electron provider it was
/// converged with and the Fock matrices of its densities.
struct Operators {
    prep: Prepared,
    fock: [Matrix<f64>; 2],
}

fn operators(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    fock: FockBuild,
    densities: [&Matrix<f64>; 2],
) -> Operators {
    let occupation = mol.occupation().expect("occupation");
    let prep =
        prepare(ctx, mol, basis, &MdEngine, settings(fock), occupation.alpha).expect("integrals");
    let (j_alpha, k_alpha, j_beta, k_beta) = prep
        .eri
        .build_jk_pair(ctx, densities[0], densities[1])
        .expect("JK");
    let coulomb = j_alpha.axpy(1.0, &j_beta).expect("J");
    let of = |exchange: &Matrix<f64>| {
        prep.h_core
            .axpy(1.0, &coulomb)
            .and_then(|f| f.axpy(-1.0, exchange))
            .expect("Fock")
    };
    let fock = [of(&k_alpha), of(&k_beta)];
    Operators { prep, fock }
}

fn flatten(rotation: &Rotation) -> Vec<f64> {
    rotation
        .iter()
        .flat_map(|block| block.as_slice().to_vec())
        .collect()
}

/// The whole Hessian from one product per unit rotation, and its spectrum.
fn spectrum(ctx: &Ctx, problem: &dyn SecondOrder, label: &str) -> (Vec<f64>, Matrix<f64>) {
    let shape = problem.preconditioner();
    let n: usize = shape.iter().map(|m| m.rows() * m.cols()).sum();
    let mut dense = Matrix::zeros(n, n);
    let mut column = 0;
    for (channel, block) in shape.iter().enumerate() {
        for index in 0..block.rows() * block.cols() {
            let mut unit = soscf::zeros_like(&shape);
            let mut values = vec![0.0; block.rows() * block.cols()];
            values[index] = 1.0;
            unit[channel] =
                Matrix::from_col_major(block.rows(), block.cols(), values).expect("unit");
            let image = flatten(&problem.hessian_vector(&unit).expect("product"));
            for (row, value) in image.iter().enumerate() {
                dense.set(row, column, *value);
            }
            column += 1;
        }
    }
    for i in 0..n {
        for j in 0..i {
            let (upper, lower) = (dense.get(j, i), dense.get(i, j));
            assert!(
                (upper - lower).abs() < 1e-9,
                "{label}: the Hessian is not symmetric at ({i}, {j}): {upper:e} vs {lower:e}"
            );
            let mean = 0.5 * (upper + lower);
            dense.set(i, j, mean);
            dense.set(j, i, mean);
        }
    }
    linalg::eigh(ctx, &dense).expect("dense spectrum")
}

/// Solve at the production controls and hold the result to the dense
/// spectrum; `reported` is what the SCF driver's own analysis published for
/// this class.
fn held_to_the_dense_spectrum(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    reported: Option<f64>,
    label: &str,
) -> (Mode, Vec<f64>, Matrix<f64>) {
    let controls = StabilitySettings::default();
    let (values, vectors) = spectrum(ctx, problem, label);
    let mode = lowest_mode(ctx, problem, controls.max_iterations, controls.tolerance)
        .expect("stability solve");
    assert!(mode.converged, "{label}: not converged, {:?}", mode.search);
    assert!(
        (mode.eigenvalue - values[0]).abs() < AGREEMENT,
        "{label} ({} rotations): the solver gives {:e}, the dense Hessian {:e} then {:e}; {:?}",
        values.len(),
        mode.eigenvalue,
        values[0],
        values.get(1).copied().unwrap_or(f64::NAN),
        mode.search
    );
    assert_eq!(
        mode.search.roots as usize,
        FOLLOWED_ROOTS.min(values.len()),
        "{label}"
    );
    if values.len() <= MAX_SUBSPACE {
        // Diagonalized, not searched: a product per rotation and no more, and
        // the record says the eigenvalue is the lowest there is.
        assert!(mode.search.exhaustive, "{label}: {:?}", mode.search);
        assert_eq!(mode.search.products as usize, values.len(), "{label}");
        assert_eq!(mode.iterations, 1, "{label}");
    } else {
        // Searched: never called exhaustive, and inside the stated cost.
        assert!(!mode.search.exhaustive, "{label}: {:?}", mode.search);
        let (_, _, _, single) =
            single_root(ctx, problem, controls.max_iterations, controls.tolerance);
        assert!(
            mode.search.products <= COST_MULTIPLE * single,
            "{label} ({} rotations): {} products where the single-root solve spent {single}; {:?}",
            values.len(),
            mode.search.products,
            mode.search
        );
    }
    let reported = reported.unwrap_or_else(|| panic!("{label}: the driver did not report"));
    assert!(
        (reported - values[0]).abs() < AGREEMENT,
        "{label}: the driver reports {reported:e}, the dense Hessian has {:e}",
        values[0]
    );
    (mode, values, vectors)
}

/// **The driver's report carries what its solves searched.** `classes` holds
/// this suite's own solve of each class the driver analysed, and the size of
/// the class from the dense Hessian. The report's record must be the classes
/// added up: the roots followed are four a class (or the whole of a smaller
/// one) and all resolved, the supplied directions are those the solves here
/// were handed, and it is exhaustive exactly when every class is small enough
/// to diagonalize, in which case its starts and products are the rotations
/// counted here.
fn the_report_says_what_was_searched(searched: Search, classes: &[(Mode, usize)], label: &str) {
    let count = |n: usize| u32::try_from(n).expect("a small count");
    let roots: u32 = classes
        .iter()
        .map(|(_, n)| count(FOLLOWED_ROOTS.min(*n)))
        .sum();
    let supplied: u32 = classes
        .iter()
        .map(|(mode, _)| mode.search.supplied_starts)
        .sum();
    let whole = classes.iter().all(|(_, n)| *n <= MAX_SUBSPACE);
    assert_eq!(searched.exhaustive, whole, "{label}: {searched:?}");
    assert_eq!(searched.roots, roots, "{label}: {searched:?}");
    assert_eq!(searched.roots_converged, roots, "{label}: {searched:?}");
    assert_eq!(searched.supplied_starts, supplied, "{label}: {searched:?}");
    assert!(
        searched.starts > 0 && searched.products >= searched.starts,
        "{label}: {searched:?}"
    );
    if whole {
        let rotations: u32 = classes.iter().map(|(_, n)| count(*n)).sum();
        assert_eq!(
            (searched.starts, searched.products, searched.restarts),
            (rotations, rotations, 0),
            "{label}: {searched:?}"
        );
    } else {
        // At least the dense vector and sixteen coordinates in a searched
        // class.
        assert!(searched.starts > 16, "{label}: {searched:?}");
    }
}

/// A restricted closed-shell reference: singlet and triplet, real and
/// imaginary.
fn closed_shell(xyz: &str, basis_name: &str, (provider, fock): (&str, FockBuild)) {
    let ctx = Ctx::new();
    let mol = molecule(xyz, 1);
    let basis = BasisSet::build(basis_name, &mol).expect("basis");
    let state = rhf::run(&ctx, &mol, &basis, &MdEngine, settings(fock)).expect("RHF");
    let report = state.stability.expect("analysed");
    assert!(report.converged);
    let half = Matrix::from_col_major(
        state.density.rows(),
        state.density.cols(),
        state.density.as_slice().iter().map(|v| 0.5 * v).collect(),
    )
    .expect("spin density");
    let ops = operators(&ctx, &mol, &basis, fock, [&half, &half]);
    let (f, c, n, eri) = (
        &ops.fock[0],
        &state.coefficients,
        state.n_occupied,
        &ops.prep.eri,
    );
    let label = |class: &str| format!("RHF {basis_name} {provider} {class} of {xyz:?}");
    let problems: [(&str, Option<f64>, Box<dyn SecondOrder + '_>); 4] = [
        (
            "real",
            Some(report.internal),
            Box::new(soscf::Rhf::new(&ctx, f, c, n, eri).expect("singlet")),
        ),
        (
            "spin",
            report.spin,
            Box::new(soscf::RhfTriplet::new(&ctx, f, c, n, eri).expect("triplet")),
        ),
        (
            "complex",
            report.complex,
            Box::new(soscf::RhfComplex::new(&ctx, f, c, n, eri).expect("imaginary")),
        ),
        (
            "spin-flip",
            report.spin_flip,
            Box::new(soscf::RhfTripletComplex::new(&ctx, f, c, n, eri).expect("imaginary triplet")),
        ),
    ];
    let mut classes = Vec::new();
    for (class, reported, problem) in &problems {
        let (mode, values, _) =
            held_to_the_dense_spectrum(&ctx, problem.as_ref(), *reported, &label(class));
        classes.push((mode, values.len()));
    }
    the_report_says_what_was_searched(report.search, &classes, &label("report"));
}

/// The generator of a rotation of the total spin, from the overlap matrix:
/// `u = C^β_v† S C^α_o`, `v = −C^α_v† S C^β_o`, flattened as a rotation is.
fn spin_rotation(
    overlap: &Matrix<f64>,
    coefficients: [&Matrix<f64>; 2],
    occupied: [usize; 2],
) -> Vec<f64> {
    let cross = coefficients[1]
        .transpose()
        .matmul(overlap)
        .and_then(|m| m.matmul(coefficients[0]))
        .expect("C_beta^T S C_alpha");
    let n_mo = cross.rows();
    let mut generator = Vec::new();
    for i in 0..occupied[0] {
        for a in occupied[1]..n_mo {
            generator.push(cross.get(a, i));
        }
    }
    for i in 0..occupied[1] {
        for a in occupied[0]..n_mo {
            generator.push(-cross.get(i, a));
        }
    }
    generator
}

fn overlap_of(vectors: &Matrix<f64>, root: usize, with: &[f64]) -> f64 {
    let length = with.iter().map(|v| v * v).sum::<f64>().sqrt();
    with.iter()
        .enumerate()
        .map(|(i, v)| vectors.get(i, root) * v)
        .sum::<f64>()
        / length
}

/// An unrestricted reference: real, complex and spin-flip, and for unpaired
/// spin the zero mode of the spin rotation. Returns the spin-flip spectrum.
fn unrestricted(
    xyz: &str,
    multiplicity: u32,
    basis_name: &str,
    (provider, fock): (&str, FockBuild),
) -> Vec<f64> {
    let ctx = Ctx::new();
    let mol = molecule(xyz, multiplicity);
    let basis = BasisSet::build(basis_name, &mol).expect("basis");
    let state = uhf::run(&ctx, &mol, &basis, &MdEngine, settings(fock)).expect("UHF");
    let report = state.stability.expect("analysed");
    assert!(report.converged);
    let ops = operators(
        &ctx,
        &mol,
        &basis,
        fock,
        [&state.alpha.density, &state.beta.density],
    );
    let f = [&ops.fock[0], &ops.fock[1]];
    let c = [&state.alpha.coefficients, &state.beta.coefficients];
    let n = [state.alpha.n_occupied, state.beta.n_occupied];
    let eri = &ops.prep.eri;
    let label = |class: &str| format!("UHF {basis_name} {provider} {class} of {xyz:?}");

    let mut classes = Vec::new();
    let real = soscf::Uhf::new(&ctx, f, c, n, eri).expect("real");
    let (mode, values, _) =
        held_to_the_dense_spectrum(&ctx, &real, Some(report.internal), &label("real"));
    classes.push((mode, values.len()));
    let complex = soscf::UhfComplex::new(&ctx, f, c, n, eri).expect("complex");
    let (mode, values, _) =
        held_to_the_dense_spectrum(&ctx, &complex, report.complex, &label("complex"));
    classes.push((mode, values.len()));

    let flip = soscf::SpinFlip::new(&ctx, f, c, n, eri).expect("spin flip");
    let (mode, values, vectors) =
        held_to_the_dense_spectrum(&ctx, &flip, report.spin_flip, &label("spin-flip"));
    classes.push((mode.clone(), values.len()));
    the_report_says_what_was_searched(report.search, &classes, &label("report"));
    if multiplicity > 1 {
        // The dense Hessian has the zero mode, and it is the spin rotation.
        let generator = spin_rotation(&ops.prep.overlap, c, n);
        let root = (0..values.len())
            .find(|&k| overlap_of(&vectors, k, &generator).abs() > 1.0 - 1e-6)
            .unwrap_or_else(|| panic!("{}: no spin-rotation eigenvector", label("spin-flip")));
        assert!(
            values[root].abs() < ZERO_MODE,
            "{}: {:e}",
            label("spin-flip"),
            values[root]
        );
        // So the solver returns it, or the root below it; never one above.
        assert!(
            mode.eigenvalue < ZERO_MODE,
            "{}: the zero mode was missed, {:e} returned",
            label("spin-flip"),
            mode.eigenvalue
        );
        assert_eq!(mode.search.supplied_starts, 1, "{}", label("spin-flip"));
    } else {
        // Paired spins hold the same orbitals: there is no generator to offer.
        assert_eq!(mode.search.supplied_starts, 0, "{}", label("spin-flip"));
    }
    values
}

/// A restricted open-shell reference: real, complex and spin-flip. The spin
/// rotation is flat here too but need not be an eigenvector, so the bound is
/// its curvature, taken from the dense Hessian.
fn restricted_open(
    xyz: &str,
    multiplicity: u32,
    basis_name: &str,
    (provider, fock): (&str, FockBuild),
) {
    let ctx = Ctx::new();
    let mol = molecule(xyz, multiplicity);
    let basis = BasisSet::build(basis_name, &mol).expect("basis");
    let state = rohf::run(&ctx, &mol, &basis, &MdEngine, settings(fock)).expect("ROHF");
    let report = state.stability.expect("analysed");
    assert!(report.converged);
    let ops = operators(
        &ctx,
        &mol,
        &basis,
        fock,
        [&state.density_alpha, &state.density_beta],
    );
    let f = [&ops.fock[0], &ops.fock[1]];
    let c = &state.coefficients;
    let n = [state.occupation.alpha, state.occupation.beta];
    let eri = &ops.prep.eri;
    let label = |class: &str| format!("ROHF {basis_name} {provider} {class} of {xyz:?}");

    let mut classes = Vec::new();
    let real = soscf::Rohf::new(&ctx, f, c, n, eri).expect("real");
    let (mode, values, _) =
        held_to_the_dense_spectrum(&ctx, &real, Some(report.internal), &label("real"));
    classes.push((mode, values.len()));
    let complex = soscf::RohfComplex::new(&ctx, f, c, n, eri).expect("complex");
    let (mode, values, _) =
        held_to_the_dense_spectrum(&ctx, &complex, report.complex, &label("complex"));
    classes.push((mode, values.len()));
    let flip = soscf::SpinFlip::new(&ctx, f, [c, c], n, eri).expect("spin flip");
    let (mode, values, vectors) =
        held_to_the_dense_spectrum(&ctx, &flip, report.spin_flip, &label("spin-flip"));
    classes.push((mode.clone(), values.len()));
    the_report_says_what_was_searched(report.search, &classes, &label("report"));

    // One shared orbital set: the generator is a unit entry per open orbital,
    // alpha-occupied onto the beta-virtual of the same index, and nothing else.
    let supplied = flip.soft_directions().expect("generator");
    assert_eq!(supplied.len(), 1);
    let generator = flatten(&supplied[0]);
    let n_beta_virtual = c.cols() - n[1];
    for (index, value) in generator.iter().enumerate() {
        let (a, i) = (index % n_beta_virtual, index / n_beta_virtual);
        let open = index < n_beta_virtual * n[0] && i >= n[1] && a == i - n[1];
        assert!(
            (value - f64::from(u8::from(open))).abs() < 1e-9,
            "{}: generator entry {index} is {value:e}",
            label("spin-flip")
        );
    }
    // Its curvature, summed over the dense spectrum: zero, and an upper bound
    // on what the solver may return.
    let curvature: f64 = (0..values.len())
        .map(|k| values[k] * overlap_of(&vectors, k, &generator).powi(2))
        .sum();
    assert!(curvature.abs() < ZERO_MODE, "{curvature:e}");
    assert!(mode.eigenvalue <= curvature + 1e-9);
}

/// **Closed shells, every class.** Hydrogen at 2 Å is the spin-unstable case
/// (a negative triplet eigenvalue), on all three providers; boron hydride is
/// the larger space, exact and fitted. Each is analysed again as an
/// unrestricted determinant of the same orbitals.
#[test]
fn closed_shell_solves_return_the_lowest_eigenvalue_of_every_class() {
    for provider in [DENSE, FITTED, DIRECT] {
        closed_shell(H2_STRETCHED, "cc-pVTZ", provider);
        unrestricted(H2_STRETCHED, 1, "cc-pVTZ", provider);
    }
    for provider in [DENSE, FITTED] {
        closed_shell(BH, "cc-pVDZ", provider);
        unrestricted(BH, 1, "cc-pVDZ", provider);
    }
}

/// **Minimal-basis radicals on all three providers**, unrestricted and
/// restricted-open: small enough that the integral-direct provider, which
/// re-evaluates the integrals for every product, can build a whole Hessian.
#[test]
fn minimal_basis_radicals_return_the_lowest_eigenvalue_on_every_provider() {
    for provider in [DENSE, FITTED, DIRECT] {
        for (xyz, multiplicity) in [(OH, 2), (CH3, 2), (NH2, 2), (O2, 3), (C_ATOM, 3), (CCH, 2)] {
            unrestricted(xyz, multiplicity, "STO-3G", provider);
            restricted_open(xyz, multiplicity, "STO-3G", provider);
        }
    }
}

/// **Hydroxyl and triplet methylene in cc-pVDZ**, exact and fitted,
/// unrestricted and restricted-open.
#[test]
fn open_shell_solves_return_the_lowest_eigenvalue_of_every_class() {
    for provider in [DENSE, FITTED] {
        for (xyz, multiplicity) in [(OH, 2), (CH2, 3)] {
            unrestricted(xyz, multiplicity, "cc-pVDZ", provider);
            restricted_open(xyz, multiplicity, "cc-pVDZ", provider);
        }
    }
}

/// The problem with its soft directions withheld: what the guards find
/// unaided.
struct Unaided<'a>(&'a dyn SecondOrder);

impl SecondOrder for Unaided<'_> {
    fn gradient(&self) -> Result<Rotation> {
        self.0.gradient()
    }
    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        self.0.hessian_vector(kappa)
    }
    fn preconditioner(&self) -> Rotation {
        self.0.preconditioner()
    }
}

fn flat_dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Two passes of Gram-Schmidt on the candidate as it comes, unnormalized;
/// `None` when what remains is shorter than `1e-8`.
fn independent(candidate: &[f64], basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let mut vector = candidate.to_vec();
    for _ in 0..2 {
        for existing in basis {
            let overlap = flat_dot(&vector, existing);
            for (v, e) in vector.iter_mut().zip(existing) {
                *v -= overlap * e;
            }
        }
    }
    let length = flat_dot(&vector, &vector).sqrt();
    (length >= 1e-8).then(|| vector.iter().map(|v| v / length).collect())
}

/// The golden-ratio dense vector and the unit vectors on the six softest
/// coordinates, softest first with ties by channel, row and column.
fn single_root_starts(shape: &Rotation, diagonal: &[f64]) -> Vec<Vec<f64>> {
    const GOLDEN: f64 = 0.618_033_988_749_895;
    let n = diagonal.len();
    let mut softest: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    let mut offset = 0;
    for (channel, block) in shape.iter().enumerate() {
        for i in 0..block.cols() {
            for a in 0..block.rows() {
                let index = offset + i * block.rows() + a;
                softest.push((diagonal[index], channel, a, i, index));
            }
        }
        offset += block.rows() * block.cols();
    }
    softest.sort_by(|x, y| {
        x.0.partial_cmp(&y.0)
            .expect("finite diagonal")
            .then_with(|| (x.1, x.2, x.3).cmp(&(y.1, y.2, y.3)))
    });
    let mut starts = vec![
        (1..=n)
            .map(|k| (k as f64 * GOLDEN).fract() - 0.5)
            .collect::<Vec<f64>>(),
    ];
    for entry in softest.iter().take(6) {
        let mut unit = vec![0.0; n];
        unit[entry.4] = 1.0;
        starts.push(unit);
    }
    starts
}

/// The solve this suite was written against, kept as the reference for what
/// it got wrong: one followed root from the dense vector and the six softest
/// coordinates, converged when that root's residual meets the tolerance, the
/// subspace thrown away at 24 vectors. A port, vectors flattened, of the
/// routine `lowest_mode` replaced; it shares nothing with the present one but
/// the product. Returns the eigenvalue, whether it called itself converged,
/// the iterations it took and the products it spent.
fn single_root(
    ctx: &Ctx,
    problem: &dyn SecondOrder,
    max_iterations: u32,
    tolerance: f64,
) -> (f64, bool, u32, u32) {
    let shape = problem.preconditioner();
    let diagonal = flatten(&shape);
    let n = diagonal.len();
    let shaped = |flat: &[f64]| -> Rotation {
        let mut at = 0;
        shape
            .iter()
            .map(|block| {
                let len = block.rows() * block.cols();
                let values = flat[at..at + len].to_vec();
                at += len;
                Matrix::from_col_major(block.rows(), block.cols(), values).expect("block")
            })
            .collect()
    };
    let combine = |vectors: &[Vec<f64>], coefficients: &Matrix<f64>| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (k, vector) in vectors.iter().enumerate() {
            for (o, v) in out.iter_mut().zip(vector) {
                *o += coefficients.get(k, 0) * v;
            }
        }
        out
    };

    let starts = single_root_starts(&shape, &diagonal);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for start in &starts {
        if let Some(vector) = independent(start, &basis) {
            basis.push(vector);
        }
    }
    let mut products: Vec<Vec<f64>> = Vec::new();
    let mut spent = 0;
    let mut best = (f64::INFINITY, false, 0, 0);
    for iteration in 1..=max_iterations {
        while products.len() < basis.len() {
            let image = problem
                .hessian_vector(&shaped(&basis[products.len()]))
                .expect("product");
            products.push(flatten(&image));
            spent += 1;
        }
        let m = basis.len();
        let mut projected = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..=i {
                let value =
                    0.5 * (flat_dot(&basis[i], &products[j]) + flat_dot(&basis[j], &products[i]));
                projected.set(i, j, value);
                projected.set(j, i, value);
            }
        }
        let (values, vectors) = linalg::eigh(ctx, &projected).expect("projected");
        let theta = values[0];
        let x = combine(&basis, &vectors);
        let image = combine(&products, &vectors);
        let residual: Vec<f64> = image.iter().zip(&x).map(|(h, v)| h - theta * v).collect();
        let converged = flat_dot(&residual, &residual).sqrt() <= tolerance;
        best = (theta, converged, iteration, spent);
        if converged {
            return best;
        }
        let correction: Vec<f64> = residual
            .iter()
            .zip(&diagonal)
            .map(|(r, d)| {
                let gap = d - theta;
                r / if gap.abs() < 1e-3 { 1e-3 } else { gap }
            })
            .collect();
        if basis.len() >= 24 {
            basis = vec![x];
            if let Some(vector) = independent(&starts[0], &basis) {
                basis.push(vector);
            }
            products.clear();
            continue;
        }
        match independent(&correction, &basis) {
            Some(vector) => basis.push(vector),
            None => return best,
        }
    }
    best
}

/// **The ethynyl radical, where the miss was measured.** UHF/cc-pVDZ at the
/// W4-11 geometry, exact and density-fitted. On both the dense spin-flip
/// Hessian has the spin-rotation zero mode below a degenerate pair at
/// `0.0585` Ha, and the solver returns the zero mode on both, with the
/// supplied generator and without it. The real and complex classes are held
/// to their dense spectra by the same call.
///
/// The miss itself is reproduced, so that the fixture is known to be the
/// trap: at [`TRAP_TOLERANCE`] the single-root solve this replaced returns the
/// pair, converged, on both providers, and the present solver at the same
/// tolerance returns the zero mode.
#[test]
fn ethynyl_returns_its_spin_rotation_zero_mode_on_exact_and_fitted_integrals() {
    for (provider, fock) in [DENSE, FITTED] {
        let values = unrestricted(CCH, 2, "cc-pVDZ", (provider, fock));
        assert!(values[0].abs() < ZERO_MODE, "{provider}: {:e}", values[0]);
        for pair in &values[1..3] {
            assert!(
                (pair - 0.0585).abs() < 1e-4,
                "{provider}: the pair above the zero mode is at {pair:e}"
            );
        }

        // Again without the generator: the seed and the guards find it
        // unaided.
        let ctx = Ctx::new();
        let mol = molecule(CCH, 2);
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let state = uhf::run(&ctx, &mol, &basis, &MdEngine, settings(fock)).expect("UHF");
        let ops = operators(
            &ctx,
            &mol,
            &basis,
            fock,
            [&state.alpha.density, &state.beta.density],
        );
        let flip = soscf::SpinFlip::new(
            &ctx,
            [&ops.fock[0], &ops.fock[1]],
            [&state.alpha.coefficients, &state.beta.coefficients],
            [state.alpha.n_occupied, state.beta.n_occupied],
            &ops.prep.eri,
        )
        .expect("spin flip");
        let controls = StabilitySettings::default();
        // What the solve this replaced made of the same Hessian.
        let (was, converged, _, _) =
            single_root(&ctx, &flip, controls.max_iterations, TRAP_TOLERANCE);
        assert!(converged, "{provider}");
        assert!(
            (was - values[1]).abs() < 1e-4 && was > 0.05,
            "{provider}: the single root gave {was:e}; the fixture no longer misses"
        );
        for tolerance in [1e-3, TRAP_TOLERANCE, 1e-4, controls.tolerance, 1e-6] {
            let unaided = lowest_mode(&ctx, &Unaided(&flip), controls.max_iterations, tolerance)
                .expect("unaided");
            assert!(unaided.converged, "{provider} at {tolerance:e}");
            assert_eq!(unaided.search.supplied_starts, 0);
            assert!(
                (unaided.eigenvalue - values[0]).abs() < tolerance.max(AGREEMENT),
                "{provider} at {tolerance:e}: unaided {:e}, dense {:e}",
                unaided.eigenvalue,
                values[0]
            );
        }

        // The generator the problem supplies is the overlap-metric one, and
        // the Hessian annihilates it.
        let supplied = flip.soft_directions().expect("generator");
        assert_eq!(supplied.len(), 1);
        let got = flatten(&supplied[0]);
        let want = spin_rotation(
            &ops.prep.overlap,
            [&state.alpha.coefficients, &state.beta.coefficients],
            [state.alpha.n_occupied, state.beta.n_occupied],
        );
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "{provider}: {g:e} vs {w:e}");
        }
        let image = flip.hessian_vector(&supplied[0]).expect("product");
        assert!(soscf::norm(&image) < 1e-7 * soscf::norm(&supplied[0]));
    }
}

/// **Ethynyl's lowest real mode is collective, and is found.** UHF in 6-31G
/// and 6-31G*, exact and fitted. The dense real Hessian has one eigenvalue
/// below a degenerate pair, and the six softest coordinates hold half of its
/// eigenvector; the solver returns it on all four. In 6-31G*, at
/// [`TRAP_TOLERANCE`], the single-root solve this replaced returns the pair,
/// converged, on both providers, and the present solver at the same
/// tolerance returns the lowest.
#[test]
fn ethynyl_returns_its_collective_real_mode_below_the_soft_pair() {
    for basis_name in ["6-31G", "6-31G*"] {
        for (provider, fock) in [DENSE, FITTED] {
            unrestricted(CCH, 2, basis_name, (provider, fock));

            let ctx = Ctx::new();
            let mol = molecule(CCH, 2);
            let basis = BasisSet::build(basis_name, &mol).expect("basis");
            let state = uhf::run(&ctx, &mol, &basis, &MdEngine, settings(fock)).expect("UHF");
            let ops = operators(
                &ctx,
                &mol,
                &basis,
                fock,
                [&state.alpha.density, &state.beta.density],
            );
            let real = soscf::Uhf::new(
                &ctx,
                [&ops.fock[0], &ops.fock[1]],
                [&state.alpha.coefficients, &state.beta.coefficients],
                [state.alpha.n_occupied, state.beta.n_occupied],
                &ops.prep.eri,
            )
            .expect("real");
            let label = format!("{basis_name} {provider}");
            let (values, vectors) = spectrum(&ctx, &real, &label);
            // One root, then a pair more than a hundredth of a Hartree up.
            assert!(values[1] - values[0] > 0.01, "{label}: {values:?}");
            assert!((values[2] - values[1]).abs() < 1e-6, "{label}");
            // Collective, and beyond the old seed: the six softest
            // coordinates hold half of it, the sixteen softest nine tenths.
            let diagonal = flatten(&real.preconditioner());
            let mut softest: Vec<usize> = (0..diagonal.len()).collect();
            softest.sort_by(|&x, &y| {
                diagonal[x]
                    .partial_cmp(&diagonal[y])
                    .expect("finite")
                    .then(x.cmp(&y))
            });
            let held = |count: usize| -> f64 {
                softest[..count]
                    .iter()
                    .map(|&i| vectors.get(i, 0).powi(2))
                    .sum()
            };
            assert!(held(6) < 0.6, "{label}: six hold {}", held(6));
            assert!(held(16) > 0.85, "{label}: sixteen hold {}", held(16));

            let controls = StabilitySettings::default();
            let (was, converged, _, _) =
                single_root(&ctx, &real, controls.max_iterations, controls.tolerance);
            assert!(converged, "{label}");
            // Never below the lowest, whichever root it stopped on.
            assert!(was > values[0] - 1e-7, "{label}");
            if basis_name == "6-31G*" {
                let (was, converged, _, _) =
                    single_root(&ctx, &real, controls.max_iterations, TRAP_TOLERANCE);
                assert!(converged, "{label}");
                assert!(
                    (was - values[1]).abs() < 1e-4,
                    "{label}: the single root gave {was:e} at {TRAP_TOLERANCE:e}; the fixture \
                     no longer misses"
                );
                let found = lowest_mode(&ctx, &real, controls.max_iterations, TRAP_TOLERANCE)
                    .expect("guarded solve");
                assert!(found.converged, "{label}");
                assert!(
                    (found.eigenvalue - values[0]).abs() < TRAP_TOLERANCE,
                    "{label}: the guarded solve gave {:e} at {TRAP_TOLERANCE:e}, the lowest is \
                     {:e}",
                    found.eigenvalue,
                    values[0]
                );
            }
        }
    }
}

/// **A closed shell with a dense spectrum converges inside the iteration
/// budget.** Fitted RHF BeCl2 in cc-pVDZ, 589 rotations per class: the fourth
/// eigenvalue of its triplet Hessian has neighbours within `4e-3` Ha, and
/// with every guard held to the lowest root's tolerance the solve ran out of
/// the default forty iterations there. `closed_shell` asserts that the
/// driver's analysis converged and that every class is the dense lowest.
#[test]
fn beryllium_chloride_converges_its_guards_inside_the_iteration_budget() {
    closed_shell(BECL2, "cc-pVDZ", FITTED);
}

/// **The analysis is the same bits at one, two and eight workers.** Fitted
/// UHF ethynyl in 6-31G: the SCF, the three solves and the generator's
/// least-squares frame expansion, inside pools of each size.
#[test]
fn the_report_is_the_same_bits_at_one_two_and_eight_workers() {
    let run = |workers: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("pool")
            .install(|| {
                let ctx = Ctx::new();
                let mol = molecule(CCH, 2);
                let basis = BasisSet::build("6-31G", &mol).expect("basis");
                let state =
                    uhf::run(&ctx, &mol, &basis, &MdEngine, settings(FITTED.1)).expect("UHF");
                let report = state.stability.expect("analysed");
                assert!(report.converged);
                [
                    state.energy_total,
                    report.internal,
                    report.complex.expect("complex"),
                    report.spin_flip.expect("spin-flip"),
                ]
                .map(f64::to_bits)
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
    assert!(f64::from_bits(one[3]).abs() < ZERO_MODE);
}
