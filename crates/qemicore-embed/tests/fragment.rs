//! Fragments as orthogonal local orbitals: the partition, the electron
//! bookkeeping and the refusals.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_embed::Reference;
use qemicore_embed::fragment::{self, OVERLAP_THRESHOLD};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use support::{hartree_fock, moved};

/// The water molecule of the Crawford programming projects, in bohr.
const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, -0.143_225_816_552, 0.0]),
    ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
];

/// The three properties the embeddings rely on, on water: the fragment
/// orbital sets are disjoint and cover the basis; the orthogonalised
/// functions are orthonormal and the determinant's density in them is a
/// projector holding the electron pairs; and the fragments' electrons add up
/// to the molecule's. The two hydrogens are mirror images and must hold the
/// same charge — a closed form no part of the code is built from.
#[test]
fn atoms_partition_the_orbitals_and_the_electrons() {
    let ctx = Ctx::new();
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let result =
        fragment::run(&ctx, &water.reference(), &[vec![2], vec![0], vec![1]]).expect("fragments");
    assert!(result.is_complete());
    assert_eq!(result.electrons, 10);
    let sizes: Vec<usize> = result.fragments.iter().map(|f| f.orbitals.len()).collect();
    assert_eq!(sizes, [1, 5, 1]);
    let mut seen = [false; 7];
    for f in &result.fragments {
        for &i in &f.orbitals {
            assert!(!seen[i], "orbital {i} is in two fragments");
            seen[i] = true;
        }
    }
    assert!(seen.iter().all(|s| *s));

    // XᵀSX = 1, X symmetric.
    let x = &result.orthogonalizer;
    let unit = x
        .transpose()
        .matmul(&water.overlap.matmul(x).expect("sx"))
        .expect("xsx");
    let d2 = result.density.matmul(&result.density).expect("d2");
    let mut trace = 0.0;
    for i in 0..7 {
        trace += result.density.get(i, i);
        for j in 0..7 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((unit.get(i, j) - target).abs() < 1e-12);
            assert!((x.get(i, j) - x.get(j, i)).abs() < 1e-12);
            assert!((d2.get(i, j) - result.density.get(i, j)).abs() < 1e-9);
        }
    }
    assert!((trace - 5.0).abs() < 1e-10);

    let electrons: f64 = result.fragments.iter().map(|f| f.electrons).sum();
    assert!((electrons - 10.0).abs() < 1e-10);
    let (h_a, oxygen, h_b) = (
        result.fragments[0].electrons,
        result.fragments[1].electrons,
        result.fragments[2].electrons,
    );
    println!("O {oxygen:.6}  H {h_a:.6}  H {h_b:.6}");
    assert!((h_a - h_b).abs() < 1e-8);
    // Oxygen draws charge from the hydrogens; a sign error in the
    // orthogonaliser would reverse this.
    assert!(oxygen > 8.0 && h_a < 1.0);
    assert!(result.smallest_overlap_eigenvalue > OVERLAP_THRESHOLD);
    assert_eq!(result.fragments[1].atoms, [0]);
    assert_eq!(ctx.memory().used(), 0);
}

/// The Löwdin populations against their definition evaluated another way:
/// `N_A = Σ_{μ∈A} (S^{1/2} γ S^{1/2})_μμ` with the square root from the
/// eigenvectors of the overlap here, where the module builds its
/// orthogonaliser once and reuses it.
#[test]
fn populations_match_an_independent_evaluation() {
    let ctx = Ctx::new();
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let result =
        fragment::run(&ctx, &water.reference(), &[vec![0], vec![1], vec![2]]).expect("fragments");
    let (values, vectors) = linalg::eigh(&ctx, &water.overlap).expect("eigh");
    let n = 7;
    let mut half = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for (k, value) in values.iter().enumerate() {
                acc += vectors.get(i, k) * value.sqrt() * vectors.get(j, k);
            }
            half.set(i, j, acc);
        }
    }
    let occupied = half.matmul(&water.coefficients).expect("half c");
    for f in &result.fragments {
        let mut population = 0.0;
        for &mu in &f.orbitals {
            for k in 0..water.occupied {
                population += 2.0 * occupied.get(mu, k) * occupied.get(mu, k);
            }
        }
        assert!((population - f.electrons).abs() < 1e-10);
    }
}

/// Fragments that leave atoms out are valid — one fragment in its
/// environment is what an impurity calculation uses — and the result says
/// which atoms are left.
#[test]
fn an_incomplete_set_of_fragments_is_reported_not_refused() {
    let ctx = Ctx::new();
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let result = fragment::run(&ctx, &water.reference(), &[vec![1]]).expect("fragments");
    assert!(!result.is_complete());
    assert_eq!(result.unassigned_atoms, [0, 2]);
    assert_eq!(result.fragments[0].orbitals.len(), 1);
}

/// A rigid motion of the molecule changes no fragment's electron count:
/// the fragment space of an atom is all of its shells, and a rotation mixes
/// functions only within a shell.
#[test]
fn populations_are_invariant_to_rotation_and_translation() {
    let ctx = Ctx::new();
    let atoms = [vec![0], vec![1], vec![2]];
    let here = hartree_fock(&ctx, &WATER, "STO-3G");
    let there = hartree_fock(&ctx, &moved(&WATER), "STO-3G");
    let a = fragment::run(&ctx, &here.reference(), &atoms).expect("here");
    let b = fragment::run(&ctx, &there.reference(), &atoms).expect("there");
    for (x, y) in a.fragments.iter().zip(&b.fragments) {
        assert!((x.electrons - y.electrons).abs() < 1e-8);
    }
}

/// A two-function model reference with overlap `s` between its functions.
struct Model {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    atoms: Vec<usize>,
}

impl Model {
    fn new(ctx: &Ctx, s: f64, threshold: f64) -> Self {
        let mut overlap = Matrix::identity(2);
        overlap.set(0, 1, s);
        overlap.set(1, 0, s);
        let mut core = Matrix::zeros(2, 2);
        core.set(0, 0, -1.0);
        core.set(1, 1, -0.5);
        Self {
            core,
            coefficients: linalg::sqrt_inv_sym(ctx, &overlap, threshold).expect("orthogonaliser"),
            overlap,
            eri: vec![0.0; 16],
            atoms: vec![0, 1],
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            alpha: 1,
            beta: 1,
            function_atoms: &self.atoms,
            atoms: 2,
            nuclear_repulsion: 0.0,
        }
    }
}

/// A basis too close to linear dependence is refused with its smallest
/// overlap eigenvalue, and so is a reference whose SCF dropped a function:
/// in neither case do orthogonalised functions belong to atoms.
#[test]
fn near_linear_dependence_is_refused() {
    let ctx = Ctx::new();
    let fragments = [vec![0], vec![1]];

    let healthy = Model::new(&ctx, 0.5, 1e-12);
    let fine = fragment::run(&ctx, &healthy.reference(), &fragments).expect("fragments");
    assert!((fine.smallest_overlap_eigenvalue - 0.5).abs() < 1e-12);
    let electrons: f64 = fine.fragments.iter().map(|f| f.electrons).sum();
    assert!((electrons - 2.0).abs() < 1e-10);

    let dependent = Model::new(&ctx, 1.0 - 5e-7, 1e-12);
    let error = fragment::run(&ctx, &dependent.reference(), &fragments).unwrap_err();
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(
        error.to_string().contains("smallest overlap eigenvalue"),
        "{error}"
    );

    // The SCF's own orthogonaliser dropped the dependent combination.
    let reduced = Model::new(&ctx, 0.5, 0.75);
    assert_eq!(reduced.coefficients.cols(), 1);
    let error = fragment::run(&ctx, &reduced.reference(), &fragments).unwrap_err();
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(error.to_string().contains("dropped"), "{error}");
}

/// Fragments that cannot be honoured, an atom with no basis function, an
/// open-shell reference, a budget too small and a cancelled context.
#[test]
fn malformed_fragments_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let model = Model::new(&ctx, 0.3, 1e-12);
    let reference = model.reference();
    for (fragments, needle) in [
        (vec![], "no fragments"),
        (vec![vec![0], vec![]], "has no atoms"),
        (vec![vec![0], vec![0, 1]], "overlap"),
        (vec![vec![1, 1]], "twice"),
        (vec![vec![2]], "names atom 2"),
    ] {
        let error = fragment::run(&ctx, &reference, &fragments).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{error}");
    }

    // Both functions on atom 0 of a three-atom molecule: atom 2 has none.
    let crowded = [0, 0];
    let mut bare = reference;
    bare.function_atoms = &crowded;
    bare.atoms = 3;
    let error = fragment::run(&ctx, &bare, &[vec![0], vec![2]]).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("no basis functions"), "{error}");

    let mut open = reference;
    open.beta = 0;
    let error = fragment::run(&ctx, &open, &[vec![0]]).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("open-shell"), "{error}");

    // 400 functions: eight matrices are 9.8 MiB, admitted before any work.
    let bytes = fragment::workspace_bytes(400).expect("bytes");
    assert_eq!(bytes, 10 << 20);
    assert!(fragment::workspace_bytes(usize::MAX).is_err());
    let water = hartree_fock(&ctx, &WATER, "STO-3G");
    let short = Ctx::new().with_memory_limit(fragment::workspace_bytes(7).expect("bytes") - 1);
    let error = fragment::run(&short, &water.reference(), &[vec![0]]).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = fragment::run(&cancelled, &water.reference(), &[vec![0]]).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(ctx.memory().used(), 0);
}
