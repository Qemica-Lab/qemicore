//! Density-weighted screening of the direct build against the unscreened
//! build, with the reported bound held to what it claims.
//!
//! The reference is the same direct digestion with nothing skipped (a zero
//! threshold on the default path), which is itself held to the dense
//! four-index builders here and in the direct module's own tests.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::screening::{self, Build, DensityScreening};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, OneElectronOperator, Screening, two_electron,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// `count` water molecules in a hydrogen-bonded zigzag, 5.6 Bohr between
/// oxygens.
fn water_cluster(count: usize) -> Molecule {
    let mut atoms = Vec::new();
    for k in 0..count {
        let shift = 5.6 * k as f64;
        let flip = if k % 2 == 0 { 1.0 } else { -1.0 };
        atoms.push(("O", [0.3 * flip, 0.0, shift]));
        atoms.push(("H", [0.3 * flip, 1.43 * flip, shift + 1.11]));
        atoms.push(("H", [0.3 * flip, -1.43 * flip, shift + 1.11]));
    }
    molecule(&atoms)
}

/// `count` hydrogen molecules end to end along `x`: bond 1.4 Bohr, centres
/// 6 Bohr apart. The system where distant shell pairs carry no density.
fn hydrogen_chain(count: usize) -> Molecule {
    let atoms: Vec<(&str, [f64; 3])> = (0..count)
        .flat_map(|k| {
            let x = 6.0 * k as f64;
            [("H", [x - 0.7, 0.0, 0.0]), ("H", [x + 0.7, 0.0, 0.0])]
        })
        .collect();
    molecule(&atoms)
}

struct System {
    mol: Molecule,
    basis: BasisSet,
    core: Matrix<f64>,
    /// Canonical orthogonaliser.
    x: Matrix<f64>,
}

impl System {
    fn new(mol: Molecule, basis: &str) -> Self {
        let ctx = Ctx::new();
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .expect("one-electron")
        };
        let overlap = one(OneElectronOperator::Overlap);
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core");
        let x = linalg::sqrt_inv_sym(&ctx, &overlap, 1e-8).expect("orthogonaliser");
        Self {
            mol,
            basis,
            core,
            x,
        }
    }

    fn occupied(&self) -> usize {
        self.mol.occupation().expect("occupation").alpha
    }

    /// The closed-shell density of the lowest orbitals of `fock`.
    fn density(&self, fock: &Matrix<f64>) -> Matrix<f64> {
        let ctx = Ctx::new();
        let transformed = self
            .x
            .transpose()
            .matmul(fock)
            .and_then(|m| m.matmul(&self.x))
            .expect("transform");
        let symmetric = transformed
            .axpy(1.0, &transformed.transpose())
            .expect("axpy");
        let m = symmetric.rows();
        let mut half = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                half.set(i, j, 0.5 * symmetric.get(i, j));
            }
        }
        let (values, vectors) = linalg::eigh(&ctx, &half).expect("eigh");
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        let coefficients = self.x.matmul(&vectors).expect("back-transform");
        let n = self.basis.n_functions();
        let mut density = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let mut acc = 0.0;
                for &k in order.iter().take(self.occupied()) {
                    acc += coefficients.get(a, k) * coefficients.get(b, k);
                }
                density.set(a, b, 2.0 * acc);
            }
        }
        density
    }

    /// The core-Hamiltonian density: idempotent, the right electron count,
    /// and the decay of a real one, without an SCF.
    fn core_density(&self) -> Matrix<f64> {
        self.density(&self.core)
    }

    fn unscreened(&self) -> Direct {
        Direct::new(&Ctx::new(), &self.basis, Screening { threshold: 0.0 }).expect("direct")
    }
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            acc += a.get(i, j) * b.get(i, j);
        }
    }
    acc
}

/// Where the unscreened iterations stop: energy change, density step.
const TIGHT: (f64, f64) = (1e-9, 1e-5);

/// Difference builds between full rebuilds: the SCF layer's
/// `incremental::REBUILD_EVERY`, restated because this crate sits below it.
const REBUILD_EVERY: usize = 10;

/// Roothaan iterations on a difference-density chain: `G` is carried as the
/// running sum of builds of `P_n − P_{n−1}` and rebuilt from the full
/// density every [`REBUILD_EVERY`] steps, as the SCF layer's incremental
/// wrapper carries it, so the bound on the carried `G` is the last full
/// build's plus the increments' since. `build` returns `(G(D), bound on it)`;
/// `tolerance` is the energy change and the density step to stop at.
/// Returns `(electronic energy, density, G, accumulated bound, iterations)`.
///
/// The rebuild is not decoration. Without it the chain at a threshold of
/// `1e-5` accumulates what each increment neglects, the energy starts to
/// rise after some twenty steps and the iteration never settles — which is
/// the accumulated error the bound exists to make visible.
fn roothaan(
    system: &System,
    tolerance: (f64, f64),
    mut build: impl FnMut(&Matrix<f64>) -> (Matrix<f64>, Matrix<f64>),
) -> (f64, Matrix<f64>, Matrix<f64>, Matrix<f64>, usize) {
    let n = system.basis.n_functions();
    let mut density = system.core_density();
    let mut previous = Matrix::zeros(n, n);
    let mut g = Matrix::zeros(n, n);
    let mut bound = Matrix::zeros(n, n);
    let mut energy = f64::INFINITY;
    for iteration in 1..=200 {
        let delta = density.axpy(-1.0, &previous).expect("axpy");
        if iteration % REBUILD_EVERY == 1 {
            (g, bound) = build(&density);
        } else {
            let (increment, increment_bound) = build(&delta);
            g = g.axpy(1.0, &increment).expect("axpy");
            bound = bound.axpy(1.0, &increment_bound).expect("axpy");
        }
        let fock = system.core.axpy(1.0, &g).expect("axpy");
        let next_energy = 0.5 * (trace(&density, &system.core) + trace(&density, &fock));
        if (next_energy - energy).abs() < tolerance.0 && delta.max_abs() < tolerance.1 {
            return (next_energy, density, g, bound, iteration);
        }
        energy = next_energy;
        previous = density;
        // Half of the old density damps the oscillation plain Roothaan
        // steps fall into; the fixed point is unchanged.
        let fresh = system.density(&fock);
        density = fresh
            .axpy(0.5, &previous.axpy(-1.0, &fresh).expect("axpy"))
            .expect("axpy");
    }
    panic!("the test's Roothaan iteration did not converge in 200 steps");
}

fn pseudo_random(n: usize, seed: u64) -> Matrix<f64> {
    let mut state = seed;
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            m.set(i, j, ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
        }
    }
    m
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// `(largest error, largest bound, largest error/bound over elements)`, after
/// asserting the bound element by element.
fn within(name: &str, got: &Matrix<f64>, exact: &Matrix<f64>, bound: &Matrix<f64>) -> (f64, f64) {
    let n = got.rows();
    let mut worst = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            let error = (got.get(a, b) - exact.get(a, b)).abs();
            // The bound is exact arithmetic's; the slack is the rounding of
            // two differently ordered sums of the evaluated quartets.
            assert!(
                error <= bound.get(a, b) + 1e-13,
                "{name} ({a},{b}): error {error:.3e} above the bound {:.3e}",
                bound.get(a, b)
            );
            worst = worst.max(error);
        }
    }
    (worst, bound.max_abs())
}

/// **With a vanishing threshold the screened build is the unscreened one, bit
/// for bit**, for symmetric, general and paired densities, and both equal the
/// dense builders.
#[test]
fn a_vanishing_threshold_reproduces_the_unscreened_build_bitwise() {
    let ctx = Ctx::new();
    let system = System::new(water_cluster(1), "cc-pVDZ");
    let n = system.basis.n_functions();
    let direct = system.unscreened();
    let r = pseudo_random(n, 5);
    let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
    let general = pseudo_random(n, 9);
    let tiny = DensityScreening {
        threshold: f64::MIN_POSITIVE,
    };

    let (j, k) = direct.coulomb_exchange(&ctx, &symmetric).expect("direct");
    let screened = screening::run(&ctx, &direct, &[&symmetric], Build::Both, tiny).expect("run");
    let c = &screened.contractions[0];
    assert_eq!(
        bits(&c.coulomb),
        bits(&j),
        "J differs from the unscreened build"
    );
    assert_eq!(
        bits(&c.exchange),
        bits(&k),
        "K differs from the unscreened build"
    );
    assert!(c.coulomb_bound.max_abs() <= 0.0);
    assert!(c.exchange_bound.max_abs() <= 0.0);
    assert_eq!(screened.counts.evaluated, screened.counts.quartets);
    assert_eq!(screened.counts.coulomb, screened.counts.quartets);
    assert_eq!(screened.counts.exchange, screened.counts.quartets);
    let ns = system.basis.shells.len() as u64;
    let pairs = ns * (ns + 1) / 2;
    assert_eq!(screened.counts.quartets, pairs * (pairs + 1) / 2);

    let dense = MdEngine::new()
        .eri_dense(
            &ctx,
            &system.basis,
            Screening { threshold: 0.0 },
            Derivative::Value,
        )
        .expect("eri");
    let (j_dense, k_dense) = two_electron::build_jk(&ctx, &symmetric, &dense).expect("dense");
    assert!(c.coulomb.axpy(-1.0, &j_dense).expect("axpy").max_abs() < 1e-10);
    assert!(c.exchange.axpy(-1.0, &k_dense).expect("axpy").max_abs() < 1e-10);

    let (ja, ka, jb, kb) = direct
        .coulomb_exchange_pair(&ctx, &symmetric, &general)
        .expect("pair");
    let pair =
        screening::run(&ctx, &direct, &[&symmetric, &general], Build::Both, tiny).expect("run");
    assert_eq!(bits(&pair.contractions[0].coulomb), bits(&ja));
    assert_eq!(bits(&pair.contractions[0].exchange), bits(&ka));
    assert_eq!(bits(&pair.contractions[1].coulomb), bits(&jb));
    assert_eq!(bits(&pair.contractions[1].exchange), bits(&kb));

    let k_only = screening::run(&ctx, &direct, &[&general], Build::Exchange, tiny).expect("run");
    assert_eq!(
        bits(&k_only.contractions[0].exchange),
        bits(&direct.exchange(&ctx, &general).expect("direct"))
    );
    assert!(k_only.contractions[0].coulomb.max_abs() <= 0.0);
    assert_eq!(k_only.counts.coulomb, 0);
    let j_only = screening::run(&ctx, &direct, &[&symmetric], Build::Coulomb, tiny).expect("run");
    assert_eq!(
        bits(&j_only.contractions[0].coulomb),
        bits(&direct.coulomb(&ctx, &symmetric).expect("direct"))
    );
    assert_eq!(j_only.counts.exchange, 0);
}

/// **For every finite threshold the error of every element is within the
/// reported bound**: water clusters with converged densities, a hydrogen
/// chain, and a density with no symmetry. The bound's looseness and the
/// fraction of quartets skipped are printed.
#[test]
fn the_screened_matrices_are_within_the_reported_bound() {
    let ctx = Ctx::new();
    let cases = [
        ("water/6-31G", System::new(water_cluster(1), "6-31G")),
        ("(H2O)2/6-31G", System::new(water_cluster(2), "6-31G")),
        ("(H2O)3/STO-3G", System::new(water_cluster(3), "STO-3G")),
        ("(H2)6/6-31G", System::new(hydrogen_chain(6), "6-31G")),
    ];
    for (name, system) in &cases {
        let direct = system.unscreened();
        let exact_g = |p: &Matrix<f64>| {
            let (j, k) = direct.coulomb_exchange(&ctx, p).expect("direct");
            (
                j.axpy(-0.5, &k).expect("axpy"),
                Matrix::zeros(p.rows(), p.cols()),
            )
        };
        let (_, density, ..) = roothaan(system, TIGHT, exact_g);
        let (j, k) = direct.coulomb_exchange(&ctx, &density).expect("direct");
        for threshold in [1e-4, 1e-6, 1e-8, 1e-10] {
            let screened = screening::run(
                &ctx,
                &direct,
                &[&density],
                Build::Both,
                DensityScreening { threshold },
            )
            .expect("run");
            let c = &screened.contractions[0];
            let (j_error, j_bound) = within(name, &c.coulomb, &j, &c.coulomb_bound);
            let (k_error, k_bound) = within(name, &c.exchange, &k, &c.exchange_bound);
            let counts = screened.counts;
            let fraction = |kept: u64| 1.0 - kept as f64 / counts.quartets as f64;
            println!(
                "screening {name} τ={threshold:e}: skipped {:.1}% of {} quartets (J {:.1}%, K \
                 {:.1}%) | J error {j_error:.2e} ≤ bound {j_bound:.2e} (×{:.0}) | K error \
                 {k_error:.2e} ≤ bound {k_bound:.2e} (×{:.0})",
                100.0 * fraction(counts.evaluated),
                counts.quartets,
                100.0 * fraction(counts.coulomb),
                100.0 * fraction(counts.exchange),
                j_bound / j_error.max(1e-300),
                k_bound / k_error.max(1e-300),
            );
            // Not uselessly loose: the bound stays within a fixed factor of
            // the threshold times the work it accounts for.
            assert!(
                j_bound < threshold * counts.quartets as f64
                    && k_bound < threshold * counts.quartets as f64,
                "{name}: a bound of ({j_bound:.3e}, {k_bound:.3e}) at τ={threshold:e}"
            );
            let energy_error = (0.5
                * trace(&density, &c.coulomb.axpy(-0.5, &c.exchange).expect("g"))
                - 0.5 * trace(&density, &j.axpy(-0.5, &k).expect("g")))
            .abs();
            let energy_bound = 0.5 * c.trace_bound(&density, 1.0, 0.5).expect("bound");
            assert!(
                energy_error <= energy_bound + 1e-12,
                "{name}: energy error {energy_error:.3e} above the bound {energy_bound:.3e}"
            );
            assert!(
                (c.combined_bound(1.0, 0.5)
                    - c.coulomb_bound
                        .axpy(0.5, &c.exchange_bound)
                        .expect("axpy")
                        .max_abs())
                .abs()
                    < 1e-300
            );
        }
    }

    // No symmetry: the exchange of a general density reads `D_qs` in one
    // orientation only, and the bound must follow it.
    let (name, system) = &cases[1];
    let n = system.basis.n_functions();
    let direct = system.unscreened();
    let general = pseudo_random(n, 31);
    let core = system.core_density();
    let (ja, ka, jb, kb) = direct
        .coulomb_exchange_pair(&ctx, &general, &core)
        .expect("pair");
    let screened = screening::run(
        &ctx,
        &direct,
        &[&general, &core],
        Build::Both,
        DensityScreening { threshold: 1e-5 },
    )
    .expect("run");
    for (c, (j, k)) in screened.contractions.iter().zip([(&ja, &ka), (&jb, &kb)]) {
        within(name, &c.coulomb, j, &c.coulomb_bound);
        within(name, &c.exchange, k, &c.exchange_bound);
    }
}

/// Least-squares slope of `ln y` against `ln x`.
fn exponent(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for &(x, y) in points {
        let (lx, ly) = (x.ln(), y.ln());
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// **What is evaluated grows more slowly than what exists**, on a hydrogen
/// chain: quartet counts against chain length, with the fitted exponents
/// printed. Counts of work, not timings.
#[test]
fn the_evaluated_quartets_scale_below_the_quartet_count_on_a_chain() {
    let ctx = Ctx::new();
    let screening = DensityScreening { threshold: 1e-8 };
    let mut all = Vec::new();
    let mut coulomb = Vec::new();
    let mut exchange = Vec::new();
    let mut previous_fraction = 0.0;
    for molecules in [2, 4, 8, 12, 16] {
        let system = System::new(hydrogen_chain(molecules), "STO-3G");
        let direct = system.unscreened();
        let density = system.core_density();
        let built =
            screening::run(&ctx, &direct, &[&density], Build::Both, screening).expect("run");
        let counts = built.counts;
        let skipped = 1.0 - counts.evaluated as f64 / counts.quartets as f64;
        println!(
            "screening chain (H2){molecules}/STO-3G τ=1e-8: {} quartets, evaluated {} ({:.1}% \
             skipped), into J {}, into K {}; bounds J {:.2e}, K {:.2e}",
            counts.quartets,
            counts.evaluated,
            100.0 * skipped,
            counts.coulomb,
            counts.exchange,
            built.contractions[0].coulomb_bound.max_abs(),
            built.contractions[0].exchange_bound.max_abs(),
        );
        assert!(
            skipped >= previous_fraction,
            "the skipped fraction fell as the chain grew"
        );
        previous_fraction = skipped;
        if molecules >= 4 {
            let n = molecules as f64;
            all.push((n, counts.quartets as f64));
            coulomb.push((n, counts.coulomb as f64));
            exchange.push((n, counts.exchange as f64));
        }
    }
    let (total, j, k) = (exponent(&all), exponent(&coulomb), exponent(&exchange));
    println!(
        "screening chain exponents over (H2)4..16: all quartets n^{total:.2}, digested into J \
         n^{j:.2}, into K n^{k:.2}"
    );
    assert!(
        total > 3.5,
        "the quartet count should grow as the fourth power"
    );
    assert!(j < 2.6, "Coulomb work grew as n^{j:.2}");
    assert!(
        k < j,
        "exchange work should grow more slowly than Coulomb's"
    );
    assert!(
        previous_fraction > 0.8,
        "a sixteen-molecule chain skipped only {previous_fraction:.2}"
    );
}

/// **A screened SCF's energy is within the bound propagated from its
/// builds.** Roothaan iterations on a difference-density chain, screened and
/// not. Three statements, in decreasing order of rigour:
///
/// 1. the carried `G` is within the summed bound of an unscreened build of
///    the same density, element by element;
/// 2. so the screened energy is within `½ Σ |P| · bound` of the exact energy
///    functional at the screened density — asserted with no slack beyond
///    rounding;
/// 3. and that exact functional value lies above the unscreened SCF energy
///    (it is variational) by an amount second order in the neglected part,
///    which is printed.
///
/// A screened iteration cannot be converged below the noise its own
/// screening leaves — every increment whose blocks fall under the threshold
/// is dropped whole — so its stopping tolerance scales with the threshold.
#[test]
fn a_screened_scf_energy_is_within_the_propagated_bound() {
    let ctx = Ctx::new();
    let system = System::new(water_cluster(1), "6-31G");
    let n = system.basis.n_functions();
    let direct = system.unscreened();
    let exact_g = |p: &Matrix<f64>| {
        let (j, k) = direct.coulomb_exchange(&ctx, p).expect("direct");
        (j.axpy(-0.5, &k).expect("axpy"), Matrix::zeros(n, n))
    };
    let (exact_energy, ..) = roothaan(&system, TIGHT, exact_g);

    for threshold in [1e-6, 1e-8, 1e-10] {
        let mut evaluated = 0_u64;
        let mut tested = 0_u64;
        let screened_g = |p: &Matrix<f64>| {
            let built = screening::run(
                &ctx,
                &direct,
                &[p],
                Build::Both,
                DensityScreening { threshold },
            )
            .expect("run");
            evaluated += built.counts.evaluated;
            tested += built.counts.quartets;
            let c = &built.contractions[0];
            (
                c.coulomb.axpy(-0.5, &c.exchange).expect("axpy"),
                c.coulomb_bound.axpy(0.5, &c.exchange_bound).expect("axpy"),
            )
        };
        let tolerance = (
            TIGHT.0.max(100.0 * threshold),
            TIGHT.1.max(300.0 * threshold),
        );
        let (energy, density, g, bound, iterations) = roothaan(&system, tolerance, screened_g);

        // 1. The carried G against an unscreened build of the final density.
        let (j, k) = direct.coulomb_exchange(&ctx, &density).expect("direct");
        let reference = j.axpy(-0.5, &k).expect("axpy");
        let (g_error, g_bound) = within("chain G", &g, &reference, &bound);

        // 2. The screened energy against the exact functional at its density.
        let functional = trace(&density, &system.core) + 0.5 * trace(&density, &reference);
        let mut propagated = 0.0;
        for a in 0..n {
            for b in 0..n {
                propagated += 0.5 * density.get(a, b).abs() * bound.get(a, b);
            }
        }
        let own_error = (energy - functional).abs();
        assert!(
            own_error <= propagated + 1e-12,
            "τ={threshold:e}: the screened energy is {own_error:.3e} from the exact functional, \
             above the propagated bound {propagated:.3e}"
        );

        // 3. The functional at the screened density against the SCF minimum.
        let above = functional - exact_energy;
        assert!(
            above > -1e-8,
            "τ={threshold:e}: the functional fell {above:.3e} below the minimum"
        );
        let difference = (energy - exact_energy).abs();
        assert!(difference <= propagated + above.abs() + 1e-8);
        println!(
            "screening scf water/6-31G τ={threshold:e}: {iterations} iterations, {:.1}% of \
             quartet tests skipped | G error {g_error:.2e} ≤ summed bound {g_bound:.2e} | \
             |E − E[P]| {own_error:.2e} ≤ propagated {propagated:.2e} (×{:.0}) | E[P] − E_min \
             {above:.2e} | |E − E_unscreened| {difference:.2e}",
            100.0 * (1.0 - evaluated as f64 / tested as f64),
            propagated / own_error.max(1e-300)
        );
    }
}

/// **A handle with the screening selected builds what [`screening::run`]
/// builds**, records it in its ledger, and shares the ledger with its
/// clones.
#[test]
fn a_handle_with_the_screening_selected_records_its_builds() {
    let ctx = Ctx::new();
    let system = System::new(water_cluster(2), "STO-3G");
    let density = system.core_density();
    let plain = system.unscreened();
    assert!(
        plain.screening_ledger().is_none(),
        "the default handle keeps no ledger"
    );
    let selected = DensityScreening { threshold: 1e-6 };
    let handle = plain
        .clone()
        .with_density_screening(selected)
        .expect("handle");
    let clone = handle.clone();

    let reference = screening::run(&ctx, &plain, &[&density], Build::Both, selected).expect("run");
    let (j, k) = handle.coulomb_exchange(&ctx, &density).expect("handle");
    assert_eq!(bits(&j), bits(&reference.contractions[0].coulomb));
    assert_eq!(bits(&k), bits(&reference.contractions[0].exchange));
    let j_only = clone.coulomb(&ctx, &density).expect("clone");
    assert_eq!(
        bits(&j_only),
        bits(
            &screening::run(&ctx, &plain, &[&density], Build::Coulomb, selected)
                .expect("run")
                .contractions[0]
                .coulomb
        )
    );

    let ledger = handle.screening_ledger().expect("ledger");
    assert_eq!(
        ledger,
        clone.screening_ledger().expect("ledger"),
        "clones share a ledger"
    );
    assert_eq!(ledger.builds, 2);
    assert_eq!(ledger.counts.quartets, 2 * reference.counts.quartets);
    assert!(
        ledger.counts.evaluated < ledger.counts.quartets,
        "nothing was skipped"
    );
    let first = reference.contractions[0].coulomb_bound.max_abs();
    assert!(first > 0.0);
    assert!(ledger.total_coulomb_bound >= first);
    assert!(
        (ledger.total_exchange_bound - reference.contractions[0].exchange_bound.max_abs()).abs()
            < 1e-300,
        "the Coulomb-only build added no exchange bound"
    );
    assert!(ledger.last_exchange_bound <= 0.0);
    assert!(
        plain.screening_ledger().is_none(),
        "selecting on a clone left the original alone"
    );
}

/// **Bitwise the same on one, two and eight threads**: matrices, bounds and
/// counts.
#[test]
fn the_screened_build_does_not_depend_on_the_thread_count() {
    let system = System::new(water_cluster(2), "6-31G");
    let direct = system.unscreened();
    let density = system.core_density();
    let general = pseudo_random(system.basis.n_functions(), 3);
    let build = || {
        let built = screening::run(
            &Ctx::new(),
            &direct,
            &[&density, &general],
            Build::Both,
            DensityScreening { threshold: 1e-6 },
        )
        .expect("run");
        let mut out = Vec::new();
        for c in &built.contractions {
            for m in [&c.coulomb, &c.exchange, &c.coulomb_bound, &c.exchange_bound] {
                out.extend(bits(m));
            }
        }
        out.extend([
            built.counts.evaluated,
            built.counts.coulomb,
            built.counts.exchange,
        ]);
        out
    };
    let reference = build();
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(build);
        assert_eq!(got, reference, "{threads} threads changed the bits");
    }
}

/// Non-positive and non-finite thresholds, malformed densities, the memory
/// ceiling and cancellation are refused.
#[test]
fn refusals() {
    let ctx = Ctx::new();
    let system = System::new(water_cluster(1), "cc-pVDZ");
    let n = system.basis.n_functions();
    let direct = system.unscreened();
    let density = system.core_density();
    for threshold in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
        let bad = DensityScreening { threshold };
        assert_eq!(
            screening::run(&ctx, &direct, &[&density], Build::Both, bad)
                .expect_err("threshold")
                .code(),
            "INVALID_INPUT",
            "threshold {threshold}"
        );
        assert_eq!(
            direct
                .clone()
                .with_density_screening(bad)
                .expect_err("threshold")
                .code(),
            "INVALID_INPUT"
        );
    }
    let screening = DensityScreening::default();
    assert!(screening.threshold > 0.0);
    assert_eq!(
        screening::run(&ctx, &direct, &[], Build::Both, screening)
            .expect_err("no densities")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        screening::run(
            &ctx,
            &direct,
            &[&Matrix::zeros(n + 1, n + 1)],
            Build::Both,
            screening
        )
        .expect_err("shape")
        .code(),
        "NUMERIC"
    );
    let mut poisoned = density.clone();
    poisoned.set(1, 2, f64::NAN);
    assert_eq!(
        screening::run(&ctx, &direct, &[&poisoned], Build::Both, screening)
            .expect_err("NaN")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        screening::run(&ctx, &direct, &[&density], Build::Both, screening)
            .expect("fine")
            .contractions[0]
            .trace_bound(&Matrix::zeros(n + 1, n + 1), 1.0, 0.5)
            .expect_err("shape")
            .code(),
        "INVALID_INPUT"
    );

    // Two densities' accumulators pass the accounting threshold; a budget
    // below them refuses before any task starts.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert_eq!(
        screening::run(
            &tight,
            &direct,
            &[&density, &density],
            Build::Both,
            screening
        )
        .expect_err("memory")
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        screening::run(&cancelled, &direct, &[&density], Build::Both, screening)
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
}
