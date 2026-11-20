//! The seminumerical exchange build two ways — the per-point kernel and the
//! batched one — and the RI-J + COSX composition beside the stored RI-JK
//! build: wall time of one build each, and how far the matrices are apart.
//!
//! ```text
//! cargo run --release -p qemicore-ints --example cosx_kernel_timing \
//!     [-- radial degree repeats]
//! ```
//!
//! Anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ over
//! def2-universal-JKFIT, on the test fixtures' atom-centred quadrature
//! (`tests/seminumerical_support`; defaults: 24 radial shells of angular
//! degree 13 per atom). That is a caller's grid, not a production grid
//! level: the production levels are `qemicore_dft::cosx`'s, a crate above
//! this one. The density is that of 13 orthonormal orbitals from the
//! overlap's orthogonaliser, as in `split_rij_timing`: the cost of a build
//! does not depend on its values.

#[path = "../tests/seminumerical_support/mod.rs"]
mod seminumerical_support;

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::rij::split::SplitRij;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::Options;
use qemicore_ints::seminumerical_k::exchange::{
    Exchange, Fitting, Kernel, Settings, Symmetry, trace_product,
};
use qemicore_ints::seminumerical_k::route::{Coulomb, JK};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Repulsion, Screening, df};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;
use seminumerical_support::{Grid, ethanol, model_density, overlap};

/// The best wall time of `repeats` runs, and the last result.
fn best<T>(repeats: usize, mut f: impl FnMut() -> T) -> (T, f64) {
    let mut seconds = f64::INFINITY;
    let mut out = None;
    for _ in 0..repeats.max(1) {
        let start = Instant::now();
        out = Some(f());
        seconds = seconds.min(start.elapsed().as_secs_f64());
    }
    (out.expect("at least one run"), seconds)
}

fn largest_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.axpy(-1.0, b).expect("difference").max_abs()
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("an integer argument"))
        .collect();
    let radial = args.first().copied().unwrap_or(24);
    let degree = args.get(1).copied().unwrap_or(13);
    let repeats = args.get(2).copied().unwrap_or(3);

    let ctx = Ctx::new();
    let mol = ethanol();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let auxiliary = BasisSet::build("def2-universal-JKFIT", &mol).expect("auxiliary");
    let s = overlap(&ctx, &mol, &basis);
    let density = model_density(&ctx, &s, 13);
    let grid = Grid::new(&ctx, &mol, &basis, radial, degree);
    let atoms = mol.atoms.len() as f64;
    println!(
        "ethanol / cc-pVDZ: {} functions in {} shells; {} grid points ({radial} shells of \
         degree {degree} per atom); {} threads",
        basis.n_functions(),
        basis.n_shells(),
        grid.points.len(),
        rayon::current_num_threads()
    );

    let make = |kernel: Kernel| {
        Exchange::new(
            &ctx,
            &basis,
            grid.quadrature(),
            &s,
            Settings {
                fitting: Fitting::Overlap,
                screening: PairScreening::default(),
                kernel,
            },
            "a fixture grid",
        )
        .expect("exchange")
    };
    let per_point = make(Kernel::PerPoint);
    let batched = make(Kernel::Batched(Options::default()));

    let (reference, t_reference) = best(repeats, || {
        per_point
            .build(&ctx, &[&density], Symmetry::Symmetric)
            .expect("per-point")
    });
    let (fast, t_fast) = best(repeats, || {
        batched
            .build(&ctx, &[&density], Symmetry::Symmetric)
            .expect("batched")
    });
    println!(
        "K, per-point kernel   {t_reference:8.3} s   {} blocks evaluated, {} skipped",
        reference.stats.evaluated, reference.stats.skipped
    );
    println!(
        "K, batched kernel     {t_fast:8.3} s   {} blocks evaluated, {} skipped   ({:.2}x)",
        fast.stats.evaluated,
        fast.stats.skipped,
        t_reference / t_fast
    );
    println!(
        "largest element difference between the kernels {:.3e}; exchange energies {:.3e} Eh \
         apart",
        largest_difference(&reference.exchange[0], &fast.exchange[0]),
        0.25 * (trace_product(&density, &reference.exchange[0])
            - trace_product(&density, &fast.exchange[0]))
        .abs()
    );

    let dense = Repulsion::Dense(
        MdEngine::new()
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 1e-14 },
                Derivative::Value,
            )
            .expect("eri"),
    );
    let exact = dense
        .build_exchange_general(&ctx, &density)
        .expect("exact K");
    println!(
        "exchange-energy error of this grid against exact K: {:+.2} µEh per atom",
        -0.25
            * (trace_product(&density, &fast.exchange[0]) - trace_product(&density, &exact))
            * 1e6
            / atoms
    );

    routes(
        &ctx,
        &basis,
        &auxiliary,
        &density,
        [&per_point, &batched],
        repeats,
    );
}

/// One Coulomb-and-exchange build each way: the stored RI-JK tensor, and the
/// RI-J + COSX composition with each kernel and each Coulomb half.
fn routes(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    density: &Matrix<f64>,
    [per_point, batched]: [&Exchange; 2],
    repeats: usize,
) {
    let stored = Repulsion::Fitted(df::fit(ctx, basis, auxiliary).expect("fit"));
    let split = SplitRij::new(ctx, basis, auxiliary).expect("split");
    let (_, t_rijk) = best(repeats, || {
        TwoElectron::build_jk(&stored, ctx, density).expect("RI-JK")
    });
    println!("J + K, stored RI-JK                       {t_rijk:8.3} s");
    for (label, coulomb, exchange) in [
        (
            "stored RI-J + COSX (per-point)",
            Coulomb::Stored(&stored),
            per_point,
        ),
        (
            "stored RI-J + COSX (batched)  ",
            Coulomb::Stored(&stored),
            batched,
        ),
        (
            "split RI-J + COSX (batched)   ",
            Coulomb::Split(&split),
            batched,
        ),
    ] {
        let route = JK::new(coulomb, exchange).expect("route");
        let (_, t) = best(repeats, || route.build_jk(ctx, density).expect("J + K"));
        println!("J + K, {label}     {t:8.3} s");
    }
}
