//! The batched seminumerical-exchange kernel against the per-point one, the
//! exchange it builds against the exact exchange, and the RI-J + COSX
//! composition against its two halves.
//!
//! The per-point kernel is the reference for the batched one: the same
//! integrals under the same screening rule, summed in another order, so the
//! two must agree to rounding and must have evaluated exactly the same
//! shell-pair blocks. The exact reference is the dense four-index
//! contraction of the same density, which shares nothing with either kernel.
//!
//! The quadrature is the fixtures' own (`seminumerical_support`), not a
//! production grid level.

mod seminumerical_support;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::rij::split::SplitRij;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::{Batched, Options, Quadrature};
use qemicore_ints::seminumerical_k::exchange::{
    Exchange, Fitting, Kernel, Settings, Spin, Symmetry, trace_product,
};
use qemicore_ints::seminumerical_k::route::{Coulomb, JK};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Repulsion, Screening, df};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;
use seminumerical_support::{Grid, model_density, overlap, water};

struct Fixture {
    mol: Molecule,
    basis: BasisSet,
    overlap: Matrix<f64>,
    density: Matrix<f64>,
}

impl Fixture {
    fn water(basis: &str) -> Self {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let overlap = overlap(&ctx, &mol, &basis);
        let density = model_density(&ctx, &overlap, 5);
        Self {
            mol,
            basis,
            overlap,
            density,
        }
    }

    fn grid(&self, radial: usize, degree: usize) -> Grid {
        Grid::new(&Ctx::new(), &self.mol, &self.basis, radial, degree)
    }

    fn exchange(&self, grid: &Grid, settings: Settings) -> Exchange {
        Exchange::new(
            &Ctx::new(),
            &self.basis,
            grid.quadrature(),
            &self.overlap,
            settings,
            "a fixture grid",
        )
        .expect("exchange")
    }

    fn dense(&self) -> Repulsion {
        Repulsion::Dense(
            MdEngine::new()
                .eri_dense(
                    &Ctx::new(),
                    &self.basis,
                    Screening { threshold: 1e-14 },
                    Derivative::Value,
                )
                .expect("eri"),
        )
    }
}

fn settings(fitting: Fitting, screening: PairScreening, kernel: Kernel) -> Settings {
    Settings {
        fitting,
        screening,
        kernel,
    }
}

fn batched() -> Kernel {
    Kernel::Batched(Options::default())
}

fn largest_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.axpy(-1.0, b).expect("difference").max_abs()
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// A density with no symmetry: the model density times a fixed unsymmetric
/// perturbation.
fn general_density(symmetric: &Matrix<f64>) -> Matrix<f64> {
    let n = symmetric.rows();
    let mut out = symmetric.clone();
    for mu in 0..n {
        for nu in 0..n {
            let wobble = 0.05 * ((3 * mu + 7 * nu) as f64 * 0.37).sin();
            out.set(mu, nu, symmetric.get(mu, nu) + wobble);
        }
    }
    out
}

#[test]
fn the_batched_kernel_gives_the_per_point_exchange_to_rounding() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("cc-pvdz");
    let grid = fixture.grid(16, 9);
    let general = general_density(&fixture.density);
    let mut worst = 0.0_f64;
    for fitting in [Fitting::None, Fitting::Overlap] {
        for screening in [
            PairScreening::Unscreened,
            PairScreening::default(),
            // Loose enough that many pairs have no stored Hermite form and
            // are built where the screening keeps them.
            PairScreening::Rigorous { threshold: 1e-4 },
        ] {
            let reference = fixture.exchange(&grid, settings(fitting, screening, Kernel::PerPoint));
            let fast = fixture.exchange(&grid, settings(fitting, screening, batched()));
            for symmetry in [Symmetry::Symmetric, Symmetry::General] {
                let density = match symmetry {
                    Symmetry::Symmetric => &fixture.density,
                    Symmetry::General => &general,
                };
                let a = reference.build(&ctx, &[density], symmetry).expect("a");
                let b = fast.build(&ctx, &[density], symmetry).expect("b");
                let difference = largest_difference(&a.exchange[0], &b.exchange[0]);
                worst = worst.max(difference);
                assert!(
                    difference < 2e-12,
                    "{fitting:?} {screening:?} {symmetry:?}: the kernels differ by {difference:e}"
                );
                // The same rule on the same threshold keeps the same blocks.
                assert_eq!(a.stats, b.stats, "{fitting:?} {screening:?} {symmetry:?}");
                let scale = a.neglected.max(b.neglected);
                assert!(
                    (a.neglected - b.neglected).abs() <= 1e-9 * scale,
                    "neglected bounds {} and {}",
                    a.neglected,
                    b.neglected
                );
                if screening == PairScreening::Unscreened {
                    assert!(b.neglected.abs() < f64::MIN_POSITIVE, "nothing was skipped");
                }
            }
        }
    }
    println!("largest element difference between the kernels: {worst:.3e}");
}

#[test]
fn the_batched_exchange_keeps_the_symmetries_of_the_estimator() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("cc-pvdz");
    let grid = fixture.grid(16, 9);
    let fast = fixture.exchange(
        &grid,
        settings(Fitting::Overlap, PairScreening::default(), batched()),
    );
    let k = fast.exchange(&ctx, &fixture.density).expect("k");
    assert!(
        k.is_symmetric(1e-11),
        "K of a symmetric density is symmetric"
    );
    let general = general_density(&fixture.density);
    let forward = fast.exchange_general(&ctx, &general).expect("forward");
    let backward = fast
        .exchange_general(&ctx, &general.transpose())
        .expect("backward");
    let difference = largest_difference(&forward.transpose(), &backward);
    assert!(difference < 1e-11, "K(P)ᵀ = K(Pᵀ) off by {difference:e}");
}

#[test]
fn the_exchange_converges_on_the_exact_one_with_the_grid() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("cc-pvdz");
    let exact = fixture
        .dense()
        .build_exchange_general(&ctx, &fixture.density)
        .expect("exact");
    let reference = -0.25 * trace_product(&fixture.density, &exact);
    let atoms = fixture.mol.atoms.len() as f64;
    let mut errors = Vec::new();
    for (radial, degree) in [(16, 9), (24, 13), (32, 17)] {
        let grid = fixture.grid(radial, degree);
        let fast = fixture.exchange(
            &grid,
            settings(Fitting::Overlap, PairScreening::default(), batched()),
        );
        let energy = fast
            .exchange_energy(&ctx, Spin::Restricted(&fixture.density))
            .expect("energy");
        let error = (energy - reference).abs() * 1e6 / atoms;
        println!(
            "{radial} shells, degree {degree}: {} points, exchange-energy error {error:.2} µEh \
             per atom",
            grid.points.len()
        );
        errors.push(error);
    }
    assert!(
        errors[0] < 500.0,
        "coarsest grid: {} µEh per atom",
        errors[0]
    );
    assert!(errors[2] < 20.0, "finest grid: {} µEh per atom", errors[2]);
    assert!(
        errors[2] < errors[0],
        "the error does not fall with the grid"
    );
}

#[test]
fn the_batched_exchange_does_not_depend_on_the_thread_count() {
    let fixture = Fixture::water("cc-pvdz");
    let grid = fixture.grid(12, 7);
    let fast = fixture.exchange(
        &grid,
        settings(Fitting::Overlap, PairScreening::default(), batched()),
    );
    let general = general_density(&fixture.density);
    let build = || {
        let ctx = Ctx::new();
        let symmetric = fast.exchange(&ctx, &fixture.density).expect("symmetric");
        let unsymmetric = fast.exchange_general(&ctx, &general).expect("general");
        (bits(&symmetric), bits(&unsymmetric))
    };
    let reference = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(build);
    for threads in [2, 5, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(build);
        assert_eq!(got, reference, "{threads} threads changed the bits");
    }
}

#[test]
fn a_function_cutoff_shortens_the_lists_and_moves_little() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("cc-pvdz");
    let grid = fixture.grid(16, 9);
    let n = fixture.basis.n_functions();
    let matrix: Vec<f64> = (0..n * n)
        .map(|k| fixture.density.get(k / n, k % n))
        .collect();
    let run = |cutoff: f64| {
        Batched::new(
            &ctx,
            &fixture.basis,
            PairScreening::default(),
            Options {
                function_cutoff: cutoff,
            },
        )
        .expect("kernel")
        .exchange(&ctx, grid.quadrature(), &[&matrix])
        .expect("raw")
    };
    let exact = run(0.0);
    let cut = run(1e-8);
    assert_eq!(exact.batches, cut.batches);
    assert!(
        cut.significant < exact.significant,
        "the cutoff dropped no function: {} of {}",
        cut.significant,
        exact.significant
    );
    let difference = exact.matrices[0]
        .iter()
        .zip(&cut.matrices[0])
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "function cutoff 1e-8: mean list {:.1} of {n} functions (exact zeros only: {:.1}), \
         largest raw element change {difference:.3e}",
        cut.significant as f64 / cut.batches as f64,
        exact.significant as f64 / exact.batches as f64,
    );
    assert!(difference > 0.0, "the cutoff changed nothing");
    assert!(
        difference < 1e-7,
        "the cutoff moved an element by {difference:e}"
    );
}

#[test]
fn the_route_is_its_two_halves() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("cc-pvdz");
    let grid = fixture.grid(12, 7);
    let exchange = fixture.exchange(
        &grid,
        settings(Fitting::Overlap, PairScreening::default(), batched()),
    );
    let auxiliary = BasisSet::build("def2-universal-jkfit", &fixture.mol).expect("auxiliary");
    let stored = Repulsion::Fitted(df::fit(&ctx, &fixture.basis, &auxiliary).expect("fit"));
    let split = SplitRij::new(&ctx, &fixture.basis, &auxiliary).expect("split");
    let p = &fixture.density;
    let k = exchange.exchange(&ctx, p).expect("k");

    let route = JK::new(Coulomb::Stored(&stored), &exchange).expect("route");
    let (j, k_route) = route.build_jk(&ctx, p).expect("jk");
    assert_eq!(
        bits(&j),
        bits(&stored.build_j(&ctx, p).expect("j")),
        "the route's J is the stored fit's"
    );
    assert_eq!(bits(&k_route), bits(&k), "the route's K is the exchange's");
    let g = route.build_g(&ctx, p).expect("g");
    assert_eq!(bits(&g), bits(&j.axpy(-0.5, &k).expect("g")));
    assert!(!route.supports_density_differences());
    let identity = route.identity("def2-universal-JKFIT");
    assert!(identity.contains("RI-J from the stored fitted tensor"));
    assert!(identity.contains("def2-universal-JKFIT"));
    assert!(identity.contains("a fixture grid"));
    assert!(identity.contains("Batched"));

    // The split build is the same fitted operator without the tensor.
    let route = JK::new(Coulomb::Split(&split), &exchange).expect("split route");
    let j_split = route.build_j(&ctx, p).expect("j");
    assert_eq!(bits(&j_split), bits(&split.coulomb(&ctx, p).expect("j")));
    let apart = largest_difference(&j_split, &j);
    assert!(apart < 1e-9, "split and stored J differ by {apart:e}");
    assert!(
        route
            .identity("def2-universal-JKFIT")
            .contains("split RI-J")
    );

    // A spin pair is two independent builds.
    let half = {
        let n = p.rows();
        let mut m = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                m.set(a, b, 0.5 * p.get(a, b));
            }
        }
        m
    };
    let (ja, ka, jb, kb) = route.build_jk_pair(&ctx, &half, &half).expect("pair");
    assert_eq!(bits(&ja), bits(&jb));
    assert_eq!(bits(&ka), bits(&kb));
    let single = exchange.exchange(&ctx, &half).expect("k");
    assert!(largest_difference(&ka, &single) < 1e-12);

    // A general density goes to the grid, and J is never asked of it.
    let general = general_density(p);
    let response = route.build_exchange_general(&ctx, &general).expect("k");
    let direct = exchange.exchange_general(&ctx, &general).expect("k");
    assert_eq!(bits(&response), bits(&direct));
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let fixture = Fixture::water("sto-3g");
    let grid = fixture.grid(8, 5);
    let n = fixture.basis.n_functions();
    let field = |err: QError| match err {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected InvalidInput, got {other:?}"),
    };

    let negative = Batched::new(
        &ctx,
        &fixture.basis,
        PairScreening::default(),
        Options {
            function_cutoff: -1.0,
        },
    )
    .expect_err("negative cutoff");
    assert_eq!(field(negative), "integrals.point_potential.function_cutoff");

    let kernel = Batched::new(
        &ctx,
        &fixture.basis,
        PairScreening::default(),
        Options::default(),
    )
    .expect("kernel");
    let matrix = vec![0.0; n * n];
    let short = Quadrature {
        points: &grid.points,
        weights: &grid.weights[1..],
        values: &grid.values,
    };
    assert_eq!(
        field(
            kernel
                .exchange(&ctx, short, &[&matrix])
                .expect_err("weights")
        ),
        "integrals.point_potential.weights"
    );
    let ragged = Quadrature {
        points: &grid.points,
        weights: &grid.weights,
        values: &grid.values[1..],
    };
    assert_eq!(
        field(
            kernel
                .exchange(&ctx, ragged, &[&matrix])
                .expect_err("values")
        ),
        "integrals.point_potential.values"
    );
    assert_eq!(
        field(
            kernel
                .exchange(&ctx, grid.quadrature(), &[])
                .expect_err("no matrices")
        ),
        "integrals.point_potential.matrices"
    );
    assert_eq!(
        field(
            kernel
                .exchange(&ctx, grid.quadrature(), &[&matrix[1..]])
                .expect_err("short matrix")
        ),
        "integrals.point_potential.matrices"
    );

    let unlabelled = Exchange::new(
        &ctx,
        &fixture.basis,
        grid.quadrature(),
        &fixture.overlap,
        Settings::default(),
        "  ",
    )
    .expect_err("label");
    assert_eq!(field(unlabelled), "integrals.seminumerical_exchange.label");

    let exchange = fixture.exchange(
        &grid,
        settings(Fitting::Overlap, PairScreening::default(), batched()),
    );

    // Over the memory budget: refused before anything is built.
    let larger = Fixture::water("cc-pvdz");
    let larger_grid = larger.grid(12, 7);
    let accounted = larger.exchange(
        &larger_grid,
        settings(Fitting::Overlap, PairScreening::default(), batched()),
    );
    let quote = accounted.workspace_bytes(2).expect("quote");
    assert!(quote > 1 << 20, "the fixture is too small to be accounted");
    let tight = Ctx::new().with_memory_limit(quote - 1);
    assert!(matches!(
        accounted.exchange(&tight, &larger.density),
        Err(QError::MemoryExceeded { .. })
    ));

    // An exact handle is not the stored fit.
    let dense = fixture.dense();
    let refused = JK::new(Coulomb::Stored(&dense), &exchange).expect_err("stored");
    assert_eq!(field(refused), "integrals.seminumerical_exchange.coulomb");
    assert!(JK::new(Coulomb::Provider(&dense), &exchange).is_ok());
}
