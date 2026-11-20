//! The Gaussian-Bloch bridge against the limits that define it.
//!
//! * A mesh folded to its supercell is the supercell computed at Γ: matrix
//!   by matrix, and in every energy.
//! * With every atom in a fragment and the full bath, the fragments' MP2
//!   energy is the periodic code's own k-point MP2, and their CCSD(T) energy
//!   is the molecular coupled-cluster code's on the supercell Hamiltonian;
//!   by translational symmetry the atoms of one cell carry one cell's share.
//! * With two electrons in the cell the high level is exact, so the
//!   correction is full configuration interaction minus MP2.
//! * Molecular data passed through the bridge give the molecular embedding,
//!   and a molecule in a growing box tends to it.
//! * The correction converges with the bath threshold.
//!
//! No external periodic coupled-cluster number is compared with: none was
//! found in a primary source for cells this small, so the references are the
//! periodic MP2 of `qemicore_gbloch` and the molecular solvers of
//! `qemicore_corr` on the same Hamiltonian.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_embed::Solver;
use qemicore_embed::periodic_sie::{self, Correction, Folded, MolecularForm, Settings, Supercell};
use qemicore_embed::sie::{self, SieSettings};
use qemicore_gbloch::{Cell, KPoints, fitting, mp2, overlap, rhf};
use qemicore_mol::Point;
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_tensor::dense::Matrix;
use support::{hartree_fock, hydrogen_chain};

const JKFIT: &str = "def2-universal-JKFIT";

fn tight() -> CcsdSettings {
    CcsdSettings {
        energy_tolerance: 1e-11,
        residual_tolerance: 1e-9,
        ..CcsdSettings::default()
    }
}

fn settings(solver: Solver, bno_threshold: f64) -> Settings {
    Settings {
        solver,
        bno_threshold,
        ccsd: tight(),
        ..Settings::default()
    }
}

/// Lattice sums cut loosely: the fold and its supercell keep the same terms
/// whatever the cuts are, and the bridge reads whatever fit it is given.
fn loose() -> qemicore_gbloch::Settings {
    qemicore_gbloch::Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-10,
        ..qemicore_gbloch::Settings::default()
    }
}

/// One tilted, off-centre H2 molecule in an orthorhombic cell that is short
/// along z: a chain of molecules 3.5 bohr apart, 7 bohr from its neighbours.
const CHAIN: [[f64; 3]; 3] = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 4.9]];

fn h2() -> Vec<(u32, [f64; 3])> {
    vec![(1, [0.3, 0.2, 0.1]), (1, [0.5, 0.35, 1.5])]
}

/// `n[0] × n[1] × n[2]` copies of a cell, cell by cell in the bridge's order.
fn replicate(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    n: [u32; 3],
) -> ([[f64; 3]; 3], Vec<(u32, [f64; 3])>) {
    let mut out = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let f = [f64::from(i), f64::from(j), f64::from(k)];
                for &(z, r) in atoms {
                    out.push((
                        z,
                        [0, 1, 2].map(|c| {
                            r[c] + f[0] * vectors[0][c]
                                + f[1] * vectors[1][c]
                                + f[2] * vectors[2][c]
                        }),
                    ));
                }
            }
        }
    }
    (
        [0, 1, 2].map(|i| vectors[i].map(|x| x * f64::from(n[i]))),
        out,
    )
}

/// A converged periodic Hartree–Fock state, its k-point MP2 energy per cell
/// and its fold.
struct Periodic {
    folded: Folded,
    mp2_per_cell: f64,
    whole_fit: bool,
}

fn periodic(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    divisions: [u32; 3],
    basis: &str,
    settings: &qemicore_gbloch::Settings,
) -> Periodic {
    let ctx = Ctx::new();
    let lattice = Lattice::new(vectors.map(|v| v.map(Length::bohr))).expect("lattice");
    let sites = atoms
        .iter()
        .map(|&(z, r)| Site {
            z,
            fractional: lattice
                .fractional(Point::bohr(r[0], r[1], r[2]))
                .expect("fractional"),
        })
        .collect();
    let crystal = Crystal::new(&ctx, lattice, [true; 3], sites).expect("crystal");
    let cell = Cell::new(&ctx, &crystal, 0, basis, JKFIT).expect("cell");
    let kpoints = KPoints::new(
        &ctx,
        &cell,
        MeshSpec {
            divisions,
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
    )
    .expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings).expect("RHF");
    let second_order = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
    let folded = periodic_sie::fold(&ctx, &cell, &kpoints, &one, &fitted, &state).expect("fold");
    Periodic {
        folded,
        mp2_per_cell: second_order.energy_correlation,
        whole_fit: state
            .auxiliary_retained
            .iter()
            .all(|&rank| rank == state.auxiliary_functions),
    }
}

/// The supercell's CCSD and `(T)` correlation energies by the molecular
/// coupled-cluster code on the bridge's Hamiltonian, and that Hamiltonian.
fn coupled_cluster(ctx: &Ctx, supercell: &Supercell<'_>) -> (f64, f64, MolecularForm) {
    let form = periodic_sie::molecular_form(ctx, supercell).expect("molecular form");
    let reference = cc::Reference {
        core_hamiltonian: &form.core_hamiltonian,
        overlap: supercell.overlap,
        eri: &form.eri,
        coefficients: &form.coefficients,
        alpha: form.occupied,
        beta: form.occupied,
    };
    let singles_doubles = ccsd::run(ctx, &reference, tight()).expect("ccsd");
    let perturbative = triples::run(ctx, &reference, &singles_doubles).expect("(T)");
    (
        singles_doubles.correlation,
        perturbative.correction,
        form.clone(),
    )
}

fn correct(supercell: &Supercell<'_>, fragments: &[Vec<usize>], settings: Settings) -> Correction {
    periodic_sie::run(&Ctx::new(), supercell, fragments, settings).expect("correction")
}

fn largest_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.axpy(-1.0, b).expect("same shape").max_abs()
}

/// Bloch's theorem, at the level of the bridge's own arrays: the fold of a
/// two-point mesh is the doubled cell at Γ in the same function order.
#[test]
fn a_folded_mesh_is_its_supercell_at_gamma() {
    let n = [1, 1, 2];
    let mesh = periodic(CHAIN, &h2(), n, "6-31G", &loose());
    let (vectors, atoms) = replicate(CHAIN, &h2(), n);
    let gamma = periodic(vectors, &atoms, [1, 1, 1], "6-31G", &loose());
    assert!(
        mesh.whole_fit && gamma.whole_fit,
        "the fit discarded functions"
    );
    let (a, b) = (&mesh.folded, &gamma.folded);
    assert_eq!((a.cells, b.cells), (2, 1));
    assert_eq!(a.function_atoms, b.function_atoms);
    assert_eq!((a.atoms, a.occupied), (b.atoms, b.occupied));
    let overlap = largest_difference(&a.overlap, &b.overlap);
    let core = largest_difference(&a.core_hamiltonian, &b.core_hamiltonian);
    let fock = largest_difference(&a.fock, &b.fock);
    let integrals = a
        .eri
        .iter()
        .zip(&b.eri)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    println!(
        "fold 1x1x2: S {overlap:.2e} T+V {core:.2e} F {fock:.2e} (μν|λσ) {integrals:.2e}; \
         imaginary {:.2e} / {:.2e}; ξ {:.6} / {:.6}; E {:.10} / {:.10}; MP2 {:.10} / {:.10}",
        a.imaginary,
        b.imaginary,
        a.madelung,
        b.madelung,
        a.energy_per_cell,
        b.energy_per_cell / 2.0,
        mesh.mp2_per_cell,
        gamma.mp2_per_cell / 2.0,
    );
    assert!(overlap < 1e-10 && core < 1e-8 && fock < 1e-7 && integrals < 1e-8);
    assert!((a.madelung - b.madelung).abs() < 1e-12);
    assert!(a.imaginary < 1e-12 && b.imaginary < 1e-14);
    let fragments = [vec![0, 1]];
    let at = settings(Solver::CcsdT, 1e-4);
    let (x, y) = (
        correct(&a.supercell(), &fragments, at),
        correct(&b.supercell(), &fragments, at),
    );
    println!(
        "fold 1x1x2: correction {:.10} / {:.10}; Fock defect {:.2e} / {:.2e}",
        x.correction, y.correction, x.fock_defect, y.fock_defect
    );
    assert!((x.correction - y.correction).abs() < 1e-8);
    assert!((x.mp2 - y.mp2).abs() < 1e-8 && (x.high - y.high).abs() < 1e-8);
}

/// The defining limit. Every atom in a fragment and the full bath: the MP2
/// energy is the periodic code's on the mesh, the CCSD(T) energy the
/// molecular code's on the supercell, and one cell's atoms carry one cell's
/// share of both.
#[test]
fn the_full_bath_is_the_periodic_mp2_and_the_supercell_coupled_cluster() {
    let ctx = Ctx::new();
    let state = periodic(CHAIN, &h2(), [1, 1, 2], "6-31G", &loose());
    let supercell = state.folded.supercell();
    let (singles_doubles, perturbative, form) = coupled_cluster(&ctx, &supercell);
    let cells = state.folded.cells as f64;
    let all = correct(
        &supercell,
        &[vec![0, 1], vec![2, 3]],
        settings(Solver::CcsdT, 0.0),
    );
    println!(
        "H2 6-31G 1x1x2: gap {:.6} ξ {:.6} Fock defect {:.2e}; MP2 {:.12} against k-MP2 {:.12}; \
         CCSD(T) {:.12} against {:.12}; (T) {:.3e} against {:.3e}",
        form.gap,
        all.madelung,
        all.fock_defect,
        all.mp2,
        cells * state.mp2_per_cell,
        all.high,
        singles_doubles + perturbative,
        all.triples.expect("(T)"),
        perturbative,
    );
    assert!(all.covers_supercell && all.full_bath);
    assert!((all.mp2 - cells * state.mp2_per_cell).abs() < 1e-9);
    assert!((all.high - singles_doubles - perturbative).abs() < 1e-9);
    assert!((all.triples.expect("(T)") - perturbative).abs() < 1e-10);
    assert!(
        (all.correction - (singles_doubles + perturbative - cells * state.mp2_per_cell)).abs()
            < 1e-9
    );

    // One cell stands for both.
    let one = correct(&supercell, &[vec![0, 1]], settings(Solver::CcsdT, 0.0));
    assert!(!one.covers_supercell && one.full_bath);
    assert!((one.mp2 - state.mp2_per_cell).abs() < 1e-9);
    assert!((cells * one.high - all.high).abs() < 1e-9);
    let composite =
        periodic_sie::composite(state.folded.energy_per_cell, state.mp2_per_cell, &one, 1)
            .expect("composite");
    println!("H2 6-31G 1x1x2 composite: {composite:?}");
    // k-MP2 + [CCSD(T) − MP2] with nothing left out is CCSD(T) per cell.
    assert!((composite.correlation_energy - (singles_doubles + perturbative) / cells).abs() < 1e-9);
    assert!(
        (composite.energy_total
            - composite.reference_energy
            - composite.periodic_mp2
            - composite.fragment_high
            + composite.fragment_mp2)
            .abs()
            < 1e-14
    );
    let whole = periodic_sie::composite(
        state.folded.energy_per_cell,
        state.mp2_per_cell,
        &all,
        state.folded.cells,
    )
    .expect("composite");
    assert!((whole.energy_total - composite.energy_total).abs() < 1e-9);
}

/// A mesh with a k-point that is not its own time reverse, whose Fock
/// matrices are genuinely complex, in a triclinic cell; and all three
/// directions at once. The fold is real, its Fock matrix is the
/// Hartree–Fock one of the folded integrals, and one cell's atoms with the
/// full bath carry the k-point MP2 energy per cell and one cell's share of
/// the supercell's CCSD(T).
#[test]
fn complex_and_three_dimensional_meshes_fold() {
    let ctx = Ctx::new();
    let skew = [[4.5, 0.0, 0.0], [0.5, 5.0, 0.0], [0.0, 0.7, 5.5]];
    let atoms = [(1, [0.3, 0.2, 0.1]), (1, [1.3, 0.9, 0.6])];
    for (n, basis) in [([1, 3, 1], "6-31G"), ([2, 2, 2], "STO-3G")] {
        let start = std::time::Instant::now();
        let state = periodic(skew, &atoms, n, basis, &loose());
        let supercell = state.folded.supercell();
        let cells = state.folded.cells as f64;
        let (singles_doubles, perturbative, form) = coupled_cluster(&ctx, &supercell);
        let one = correct(&supercell, &[vec![0, 1]], settings(Solver::CcsdT, 0.0));
        println!(
            "H2 {basis} {n:?}: {} functions, imaginary {:.2e}, Fock defect {:.2e}, gap {:.4}, ξ \
             {:.5}; MP2 {:.12} against k-MP2 {:.12}; CCSD(T) {:.12} against {:.12} per cell; in \
             {:?}",
            form.coefficients.rows(),
            state.folded.imaginary,
            one.fock_defect,
            one.gap,
            one.madelung,
            one.mp2,
            state.mp2_per_cell,
            one.high,
            (singles_doubles + perturbative) / cells,
            start.elapsed()
        );
        assert!(state.folded.imaginary < 1e-12, "{n:?}");
        assert!(one.fock_defect < 1e-9, "{n:?}");
        assert!(one.full_bath && !one.covers_supercell);
        assert!((one.mp2 - state.mp2_per_cell).abs() < 1e-9, "{n:?}");
        assert!(
            (cells * one.high - singles_doubles - perturbative).abs() < 1e-8,
            "{n:?}"
        );
    }
}

/// Two electrons: CCSD is exact and `(T)` vanishes, so the correction is
/// full configuration interaction minus MP2, with the exact energy from the
/// determinant solver and the MP2 energy from the periodic code.
#[test]
fn two_electrons_give_the_exact_difference() {
    let ctx = Ctx::new();
    let state = periodic(CHAIN, &h2(), [1, 1, 1], "6-31G", &loose());
    let supercell = state.folded.supercell();
    let (_, _, form) = coupled_cluster(&ctx, &supercell);
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..form.coefficients.cols()).collect(),
        electrons: 2,
    };
    let h = active::hamiltonian(
        &ctx,
        &form.core_hamiltonian,
        &form.eri,
        &form.coefficients,
        &space,
    )
    .expect("active Hamiltonian");
    let exact = casci::run(&ctx, &h, Sector { alpha: 1, beta: 1 })
        .expect("full CI")
        .energy;
    let reference = cc::Reference {
        core_hamiltonian: &form.core_hamiltonian,
        overlap: supercell.overlap,
        eri: &form.eri,
        coefficients: &form.coefficients,
        alpha: 1,
        beta: 1,
    };
    let determinant = ccsd::run(&ctx, &reference, tight())
        .expect("ccsd")
        .reference_energy;
    let out = correct(&supercell, &[vec![0, 1]], settings(Solver::CcsdT, 0.0));
    println!(
        "H2 6-31G at Γ: FCI − HF {:.12}, fragment CCSD(T) {:.12}, (T) {:.2e}; k-MP2 {:.12}, \
         fragment MP2 {:.12}; correction {:.12}",
        exact - determinant,
        out.high,
        out.triples.expect("(T)"),
        state.mp2_per_cell,
        out.mp2,
        out.correction
    );
    assert!((out.high - (exact - determinant)).abs() < 1e-9);
    assert!(out.triples.expect("(T)").abs() < 1e-12);
    assert!((out.mp2 - state.mp2_per_cell).abs() < 1e-9);
    assert!((out.correction - (exact - determinant - state.mp2_per_cell)).abs() < 1e-9);
    // MP2 as the high level: nothing to correct, exactly.
    let none = correct(&supercell, &[vec![0, 1]], settings(Solver::Mp2, 0.0));
    assert_eq!(none.correction.to_bits(), 0.0_f64.to_bits());
    assert!(none.triples.is_none());
}

/// The correction of one cell of a four-cell chain against the bath
/// threshold: clusters grow, and the error against the full bath falls.
#[test]
fn the_correction_converges_with_the_bath() {
    let ctx = Ctx::new();
    let start = std::time::Instant::now();
    let state = periodic(CHAIN, &h2(), [1, 1, 4], "6-31G", &loose());
    println!("H2 6-31G 1x1x4: periodic part in {:?}", start.elapsed());
    let supercell = state.folded.supercell();
    let (singles_doubles, perturbative, form) = coupled_cluster(&ctx, &supercell);
    let fragment = [vec![0, 1]];
    let full = correct(&supercell, &fragment, settings(Solver::CcsdT, 0.0));
    println!(
        "H2 6-31G 1x1x4: {} functions, gap {:.6}, ξ {:.6}, Fock defect {:.2e}, imaginary {:.2e}; \
         HF {:.10}, k-MP2 {:.10} per cell; supercell CCSD {:.10} (T) {:.3e}; full bath: MP2 \
         {:.10} CCSD(T) {:.10} correction {:.10} in {:?}",
        form.coefficients.rows(),
        form.gap,
        full.madelung,
        full.fock_defect,
        state.folded.imaginary,
        state.folded.energy_per_cell,
        state.mp2_per_cell,
        singles_doubles,
        perturbative,
        full.mp2,
        full.high,
        full.correction,
        start.elapsed()
    );
    assert!((full.mp2 - state.mp2_per_cell).abs() < 1e-9);
    assert!((4.0 * full.high - singles_doubles - perturbative).abs() < 1e-8);
    let mut previous: Option<(usize, f64)> = None;
    for eta in [1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
        let out = correct(&supercell, &fragment, settings(Solver::CcsdT, eta));
        let cluster = &out.fragments[0].high;
        let size = cluster.cluster_occupied + cluster.cluster_virtual;
        let error = out.correction - full.correction;
        let composite =
            periodic_sie::composite(state.folded.energy_per_cell, state.mp2_per_cell, &out, 1)
                .expect("composite");
        println!(
            "  η {eta:.0e}: cluster {}o {}v, MP2 {:.10} CCSD(T) {:.10}, correction {:.10} (error \
             {error:+.3e}), composite correlation {:.10} (error {:+.3e})",
            cluster.cluster_occupied,
            cluster.cluster_virtual,
            out.mp2,
            out.high,
            out.correction,
            composite.correlation_energy,
            composite.correlation_energy - (singles_doubles + perturbative) / 4.0,
        );
        if let Some((smaller, larger_error)) = previous {
            assert!(size >= smaller, "the cluster shrank at η = {eta:e}");
            assert!(
                error.abs() <= larger_error.abs() + 1e-10,
                "the error grew at η = {eta:e}: {error:e} after {larger_error:e}"
            );
        } else {
            // The DMET bath alone leaves something to converge.
            assert!(error.abs() > 1e-4, "{error:e}");
        }
        previous = Some((size, error));
    }
    let (_, last) = previous.expect("thresholds");
    assert!(last.abs() < 1e-9, "{last:e}");
}

/// The bridge on a molecule's own arrays — exact integrals, no Madelung
/// constant, its Fock matrix — is the molecular embedding.
#[test]
fn molecular_data_give_the_molecular_embedding() {
    let ctx = Ctx::new();
    let hf = hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "6-31G");
    let n = hf.overlap.rows();
    // F = S C ε Cᵀ S.
    let sc = hf.overlap.matmul(&hf.coefficients).expect("SC");
    let mut scaled = sc.clone();
    for p in 0..scaled.cols() {
        for mu in 0..n {
            scaled.set(mu, p, sc.get(mu, p) * hf.orbital_energies[p]);
        }
    }
    let fock = scaled.matmul(&sc.transpose()).expect("F");
    let supercell = Supercell {
        core_hamiltonian: &hf.core,
        overlap: &hf.overlap,
        fock: &fock,
        eri: &hf.eri,
        madelung: 0.0,
        occupied: hf.occupied,
        function_atoms: &hf.function_atoms,
        atoms: hf.atoms,
    };
    let fragments = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
    for eta in [1.0, 0.0] {
        let out = correct(&supercell, &fragments, settings(Solver::CcsdT, eta));
        let molecular = |solver| {
            sie::run(
                &ctx,
                &hf.reference(),
                &fragments,
                SieSettings {
                    solver,
                    bno_threshold: eta,
                    ccsd: tight(),
                    ..SieSettings::default()
                },
            )
            .expect("molecular embedding")
        };
        let (low, high) = (molecular(Solver::Mp2), molecular(Solver::CcsdT));
        println!(
            "H6 6-31G η {eta:e}: bridge MP2 {:.12} CCSD(T) {:.12}; molecular {:.12} {:.12}; Fock \
             defect {:.2e}",
            out.mp2, out.high, low.correlation_energy, high.correlation_energy, out.fock_defect
        );
        assert!((out.mp2 - low.correlation_energy).abs() < 1e-9);
        assert!((out.high - high.correlation_energy).abs() < 1e-9);
        assert!((out.correction - (high.correlation_energy - low.correlation_energy)).abs() < 1e-9);
        assert!(out.covers_supercell);
        assert_eq!(out.full_bath, eta == 0.0);
    }
}

/// A molecule's density-fitted Hartree–Fock state as bridge data: the
/// molecular fit contracted by [`periodic_sie::integrals`], no Madelung
/// constant, and the Fock matrix of the fitted SCF.
struct FittedMolecule {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    fock: Matrix<f64>,
    eri: Vec<f64>,
    occupied: usize,
    function_atoms: Vec<usize>,
    atoms: usize,
}

fn fitted_molecule(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> FittedMolecule {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, df};
    use qemicore_scf::driver::FockBuild;
    let mol = support::molecule(atoms);
    let orbital = BasisSet::build(basis, &mol).expect("basis");
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &orbital, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let overlap = one(OneElectronOperator::Overlap);
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let mut scf_settings = support::scf_settings();
    scf_settings.fock = FockBuild::DensityFitted { auxiliary: JKFIT };
    let scf = qemicore_scf::rhf::run(ctx, &mol, &orbital, &engine, scf_settings).expect("scf");
    let fit = df::fit(ctx, &orbital, &auxiliary).expect("fit");
    let n = fit.nbf;
    let sc = overlap.matmul(&scf.coefficients).expect("SC");
    let mut scaled = sc.clone();
    for p in 0..scaled.cols() {
        for mu in 0..n {
            scaled.set(mu, p, sc.get(mu, p) * scf.orbital_energies[p]);
        }
    }
    FittedMolecule {
        fock: scaled.matmul(&sc.transpose()).expect("F"),
        eri: periodic_sie::integrals(ctx, &fit.b, n).expect("integrals"),
        core,
        overlap,
        occupied: scf.n_occupied,
        function_atoms: qemicore_embed::fragment::function_atoms(&orbital),
        atoms: mol.atoms.len(),
    }
}

/// The molecular limit. A chain of six hydrogen atoms in a growing cubic
/// cell at Γ, two atoms per fragment with the DMET bath alone: both levels
/// approach the same embedding of the isolated molecule over the same
/// auxiliary set, the difference falling with the cell — the interaction of
/// the molecule's transition dipoles with their images.
#[test]
fn a_molecule_in_a_large_cell_approaches_the_molecular_embedding() {
    let ctx = Ctx::new();
    let chain = hydrogen_chain(6, 1.8);
    let fragments = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
    let at = settings(Solver::CcsdT, 1.0);
    let isolated = fitted_molecule(&ctx, &chain, "STO-3G");
    let molecule = correct(
        &Supercell {
            core_hamiltonian: &isolated.core,
            overlap: &isolated.overlap,
            fock: &isolated.fock,
            eri: &isolated.eri,
            madelung: 0.0,
            occupied: isolated.occupied,
            function_atoms: &isolated.function_atoms,
            atoms: isolated.atoms,
        },
        &fragments,
        at,
    );
    // The same embedding over the exact integrals: what the molecular tests
    // pin. It differs by the fitting error alone.
    let exact = {
        let hf = hartree_fock(&ctx, &chain, "STO-3G");
        let run = |solver| {
            sie::run(
                &ctx,
                &hf.reference(),
                &fragments,
                SieSettings {
                    solver,
                    bno_threshold: 1.0,
                    ccsd: tight(),
                    ..SieSettings::default()
                },
            )
            .expect("molecular embedding")
            .correlation_energy
        };
        (run(Solver::Mp2), run(Solver::CcsdT))
    };
    println!(
        "H6 STO-3G molecule: fitted MP2 {:.10} CCSD(T) {:.10} (Fock defect {:.2e}); exact \
         integrals {:.10} {:.10}",
        molecule.mp2, molecule.high, molecule.fock_defect, exact.0, exact.1
    );
    assert!((molecule.mp2 - exact.0).abs() < 1e-4 && (molecule.high - exact.1).abs() < 1e-4);
    let atoms: Vec<(u32, [f64; 3])> = chain
        .iter()
        .map(|(_, r)| (1, [r[0] + 3.1, r[1] + 3.3, r[2] + 2.0]))
        .collect();
    let gbloch = qemicore_gbloch::Settings {
        eta: 0.1,
        convergence: 1e-10,
        ..qemicore_gbloch::Settings::default()
    };
    let edges = [20.0_f64, 24.0];
    let mut excess = Vec::new();
    for edge in edges {
        let start = std::time::Instant::now();
        let cube = [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]];
        let state = periodic(cube, &atoms, [1, 1, 1], "STO-3G", &gbloch);
        let out = correct(&state.folded.supercell(), &fragments, at);
        println!(
            "H6 STO-3G in a cube of {edge}: MP2 {:.10} ({:+.2e}) CCSD(T) {:.10} ({:+.2e}) \
             correction {:.10} ({:+.2e}); ξ {:.5}, Fock defect {:.2e}, in {:?}",
            out.mp2,
            out.mp2 - molecule.mp2,
            out.high,
            out.high - molecule.high,
            out.correction,
            out.correction - molecule.correction,
            out.madelung,
            out.fock_defect,
            start.elapsed()
        );
        assert_eq!(
            out.fragments[0].high.cluster_occupied,
            molecule.fragments[0].high.cluster_occupied
        );
        excess.push([
            out.mp2 - molecule.mp2,
            out.high - molecule.high,
            out.correction - molecule.correction,
        ]);
    }
    // E(L) − E(molecule) = a L⁻³: nearly constant times L³ between the two
    // cells, and what the law leaves at infinite volume is the periodic
    // limit minus the molecule.
    let (x0, x1) = (edges[0].powi(-3), edges[1].powi(-3));
    for (term, name) in ["MP2", "CCSD(T)", "correction"].into_iter().enumerate() {
        let (near, far) = (excess[0][term], excess[1][term]);
        let ratio = (far / x1) / (near / x0);
        let limit = (far * x0 - near * x1) / (x0 - x1);
        println!("  {name}: excess × L³ ratio {ratio:.4}, limit on L⁻³ {limit:+.2e}");
        assert!(far.abs() < near.abs(), "{name}: {excess:?}");
        assert!((ratio - 1.0).abs() < 0.15, "{name}: {ratio}");
        assert!(limit.abs() < 1e-4, "{name}: {limit:e}");
    }
}

/// What the bridge cannot answer, by name.
#[test]
fn what_cannot_be_answered_is_refused() {
    let ctx = Ctx::new();
    let state = periodic(CHAIN, &h2(), [1, 1, 1], "STO-3G", &loose());
    let good = state.folded.supercell();
    let refuse = |supercell: &Supercell<'_>, fragments: &[Vec<usize>], settings: Settings| {
        periodic_sie::run(&ctx, supercell, fragments, settings).expect_err("refused")
    };
    // Another lattice's Madelung constant: the Fock matrix is not this
    // Hamiltonian's.
    let wrong = Supercell {
        madelung: good.madelung + 0.01,
        ..good
    };
    let error = refuse(&wrong, &[vec![0, 1]], Settings::default());
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("Fock"), "{error}");
    // A solver without amplitudes, overlapping fragments, an atom that is
    // not there.
    let error = refuse(&good, &[vec![0, 1]], settings(Solver::Casci, 0.0));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    let error = refuse(&good, &[vec![0], vec![0, 1]], Settings::default());
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let error = refuse(&good, &[vec![2]], Settings::default());
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    // No empty orbital.
    let full = Supercell {
        occupied: 2,
        ..good
    };
    let error = refuse(&full, &[vec![0, 1]], Settings::default());
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    // Integrals of another size.
    let short = Supercell {
        eri: &good.eri[1..],
        ..good
    };
    let error = refuse(&short, &[vec![0, 1]], Settings::default());
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    // A composite over no cell.
    let out = correct(&good, &[vec![0, 1]], Settings::default());
    let error: QError = periodic_sie::composite(-1.0, -0.01, &out, 0).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    // Factors that are not slabs, or not symmetric.
    let error = periodic_sie::integrals(&ctx, &[0.0; 7], 2).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let error = periodic_sie::integrals(&ctx, &[1.0, 0.5, 0.0, 1.0], 2).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let eri = periodic_sie::integrals(&ctx, &[1.0, 0.5, 0.5, 2.0], 2).expect("integrals");
    assert_eq!(eri.len(), 16);
    assert!((eri[1] - 0.5).abs() < 1e-15 && (eri[15] - 4.0).abs() < 1e-15);
}
