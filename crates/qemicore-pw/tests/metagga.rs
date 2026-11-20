//! Functionals of the kinetic-energy density in the plane-wave engine, against
//! references that do not come from it: closed-form matrix elements, exact
//! relations of functionals built for the purpose, exact properties of SCAN,
//! finite differences of the energy, and the full mesh.
//!
//! Cutoffs are far below the pseudopotentials' hints so the suite stays fast
//! in debug. Nothing asserted here depends on the basis being converged: each
//! statement is exact, or a derivative of the energy computed at this basis.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use qemicore_common::{
    QError,
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
    units::Length,
};
use qemicore_dft::functional::{
    Density, Functional, Kinetic, MetaValue, Value,
    lda::Svwn,
    pbe::Pbe,
    scan::{Scan, ScanCorrelation, ScanExchange},
};
use qemicore_pbc::{Crystal, Lattice, kpoints::Centering};
use qemicore_pw::{
    bands,
    basis::{Cell, DenseGrid},
    davidson::{self, Controls},
    dos, forces,
    hamiltonian::{self, KBlock},
    kinetic::CoreKinetic,
    ladder,
    occupations::Occupations,
    scf::{self, Ground, Settings, Spin, Symmetry},
    stress, xc,
};
use qemicore_tensor::{complex::Complex, hermitian};

/// PBE answering through the kinetic channel: it is handed `τ` and ignores
/// it. Everything the engine does for a functional of `τ` runs, and the
/// result must be PBE's.
struct PbeThroughKinetic;

impl Functional for PbeThroughKinetic {
    fn name(&self) -> &'static str {
        "PBE"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn needs_kinetic(&self) -> bool {
        true
    }

    fn evaluate(&self, _density: &Density) -> Value {
        Value {
            e: f64::NAN,
            ..Value::default()
        }
    }

    fn evaluate_kinetic(&self, density: &Density, _kinetic: &Kinetic) -> MetaValue {
        MetaValue {
            value: Pbe.evaluate(density),
            v_tau_alpha: 0.0,
            v_tau_beta: 0.0,
        }
    }
}

/// `e = e_SVWN(ρ) + c (τ_α + τ_β)`: the local functional plus a multiple of
/// the kinetic-energy density, whose `v_τ = c` turns the kinetic operator
/// into `(1 + c)` times itself.
struct KineticScaled(f64);

impl Functional for KineticScaled {
    fn name(&self) -> &'static str {
        "SVWN+c·τ"
    }

    fn needs_kinetic(&self) -> bool {
        true
    }

    fn evaluate(&self, _density: &Density) -> Value {
        Value {
            e: f64::NAN,
            ..Value::default()
        }
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        let mut value = Svwn.evaluate(density);
        value.e += self.0 * (kinetic.tau_alpha + kinetic.tau_beta);
        MetaValue {
            value,
            v_tau_alpha: self.0,
            v_tau_beta: self.0,
        }
    }
}

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.allow_functional_mismatch = true;
    settings.core_kinetic = Some(CoreKinetic::Weizsaecker);
    settings.extra_bands = 0;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings
}

fn converge(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
) -> Ground {
    let ground = scf::run(ctx, crystal, functional, settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

fn displaced_silicon(ctx: &Ctx, shift: [f64; 3]) -> Crystal {
    let first = [0.01, -0.02, 0.015];
    common::crystal(
        ctx,
        common::fcc(10.26),
        &[
            (14, std::array::from_fn(|a| first[a] + shift[a])),
            (14, [0.26, 0.235, 0.255]),
        ],
    )
}

fn lithium_hydride(ctx: &Ctx, lattice: Lattice) -> Crystal {
    common::crystal(ctx, lattice, &[(3, [0.0; 3]), (1, [0.52, 0.49, 0.5])])
}

fn skew() -> Cell {
    Cell::new(
        Lattice::new(
            [[5.1, 0.0, 0.0], [0.7, 4.6, 0.0], [-0.4, 0.9, 5.6]].map(|v| v.map(Length::bohr)),
        )
        .unwrap(),
    )
}

/// `offset + Σ 2A cos(n·r + 0.4)` on the grid.
fn cosine_field(grid: &DenseGrid, offset: f64, terms: &[([i32; 3], f64)]) -> Vec<f64> {
    let dims = grid.dims();
    let mut field = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [
                    i as f64 / dims[0] as f64,
                    j as f64 / dims[1] as f64,
                    k as f64 / dims[2] as f64,
                ];
                let mut value = offset;
                for (n, amplitude) in terms {
                    let phase = std::f64::consts::TAU
                        * (f64::from(n[0]) * f[0]
                            + f64::from(n[1]) * f[1]
                            + f64::from(n[2]) * f[2]);
                    value += 2.0 * amplitude * (phase + 0.4).cos();
                }
                field.push(value);
            }
        }
    }
    field
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The term `−½ ∇·(v_τ ∇ψ)` for a cosine field has the closed-form matrix
/// elements `½ A e^{iφ} (k+G)·(k+G')` for `G − G' = n` and `½ v̄ |k+G|²` on the
/// diagonal. The explicit matrix must be that, the FFT route must reproduce
/// the explicit matrix, the operator must be Hermitian, and Davidson must find
/// the dense spectrum.
#[test]
fn the_kinetic_potential_term_matches_its_closed_form_and_davidson_matches_dense() {
    let ctx = Ctx::new();
    let cell = skew();
    let cutoff = 5.5;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let local = cosine_field(&grid, 0.3, &[([1, 0, 0], -0.21), ([0, 1, -1], 0.13)]);
    let terms = [([1, 0, 0], 0.11), ([0, 1, 1], -0.07), ([1, -1, 0], 0.05)];
    let mean = 0.35;
    let kinetic = cosine_field(&grid, mean, &terms);
    let k = [0.17, 0.4, -0.26];
    let block = KBlock::new(&ctx, &cell, &cell, &grid, k, cutoff, &[], &[]).unwrap();
    let n = block.sphere().len();
    assert!(n > 40 && n <= hamiltonian::DENSE_CEILING, "{n}");
    let plain = hamiltonian::dense(&ctx, &grid, &block, &local).unwrap();
    let matrix = hamiltonian::dense_with(&ctx, &grid, &block, &local, Some(&kinetic)).unwrap();
    hermitian::validate(&ctx, &matrix).unwrap();
    let modes = block.sphere().modes();
    let q = block.sphere().q();
    for i in 0..n {
        for j in 0..n {
            let d = [
                modes[i][0] - modes[j][0],
                modes[i][1] - modes[j][1],
                modes[i][2] - modes[j][2],
            ];
            let mut want = Complex::ZERO;
            if d == [0; 3] {
                want = Complex::real(mean);
            }
            for (m, amplitude) in terms {
                if d == m {
                    want = Complex::new(amplitude * 0.4_f64.cos(), amplitude * 0.4_f64.sin());
                } else if d == m.map(|x| -x) {
                    want = Complex::new(amplitude * 0.4_f64.cos(), -amplitude * 0.4_f64.sin());
                }
            }
            let want = want.scale(0.5 * dot(q[i], q[j]));
            let got = matrix.get(i, j) - plain.get(i, j);
            assert!((got - want).abs() < 1e-12, "({i},{j}): {got:?} vs {want:?}");
        }
    }
    // The FFT route against the explicit matrix, and its Hermiticity, for
    // unrelated vectors.
    let trial = davidson::start_vectors(3, 11, block.sphere().kinetic(), 3).unwrap();
    let images =
        hamiltonian::apply(&ctx, &grid, &block, &local, Some(&kinetic), None, &trial).unwrap();
    let mut worst: f64 = 0.0;
    for (vector, image) in trial.iter().zip(&images) {
        for g in 0..n {
            let mut want = Complex::ZERO;
            for h in 0..n {
                want += matrix.get(g, h) * vector[h];
            }
            worst = worst.max((image[g] - want).abs());
        }
    }
    println!("FFT-applied against explicit H with the τ term: largest difference {worst:.2e}");
    assert!(worst < 1e-10);
    for a in 0..3 {
        for b in 0..a {
            let ab = hamiltonian::inner(&trial[a], &images[b]);
            let ba = hamiltonian::inner(&trial[b], &images[a]);
            assert!((ab - ba.conj()).abs() < 1e-12, "{ab:?} vs {ba:?}");
        }
    }
    let (reference, _) = hermitian::eigh(&ctx, &matrix).unwrap();
    let start = davidson::start_vectors(ctx.seed(), 7, block.sphere().kinetic(), 6).unwrap();
    let solution = davidson::run(
        &ctx,
        &|vectors| hamiltonian::apply(&ctx, &grid, &block, &local, Some(&kinetic), None, vectors),
        block.sphere().kinetic(),
        start,
        Controls {
            tolerance: 1e-10,
            ..Controls::default()
        },
    )
    .unwrap();
    assert!(solution.converged, "residuals {:?}", solution.residuals);
    for (value, want) in solution.eigenvalues.iter().zip(&reference) {
        assert!((value - want).abs() < 1e-9, "{value} vs {want}");
    }
    // A constant field rescales the kinetic operator: with no potential the
    // bands are (1 + c)|k+G|²/2 exactly, and no field at all is the plain
    // operator bit for bit.
    let zero = vec![0.0; grid.len()];
    let constant = vec![0.25; grid.len()];
    let images =
        hamiltonian::apply(&ctx, &grid, &block, &zero, Some(&constant), None, &trial).unwrap();
    for (vector, image) in trial.iter().zip(&images) {
        for g in 0..n {
            let want = vector[g].scale(1.25 * block.sphere().kinetic()[g]);
            assert!((image[g] - want).abs() < 1e-13);
        }
    }
    let with = hamiltonian::apply(&ctx, &grid, &block, &local, None, None, &trial).unwrap();
    let without = hamiltonian::run(&ctx, &grid, &block, &local, &trial).unwrap();
    assert_eq!(with, without);
    // Malformed fields are refused.
    assert!(matches!(
        hamiltonian::apply(
            &ctx,
            &grid,
            &block,
            &local,
            Some(&kinetic[1..]),
            None,
            &trial
        ),
        Err(QError::InvalidInput { .. })
    ));
    let mut bad = kinetic.clone();
    bad[5] = f64::NAN;
    assert!(hamiltonian::dense_with(&ctx, &grid, &block, &local, Some(&bad)).is_err());
}

/// A functional that is handed `τ` and ignores it must give what the plain
/// path gives. One evaluation is compared bit for bit; the self-consistent
/// run, whose mixer also carries `τ`, to its convergence.
#[test]
fn pbe_through_the_kinetic_channel_reproduces_pbe() {
    let ctx = Ctx::new();
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    let mut settings = tight(2.2, [2, 1, 1]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    let plain = converge(&ctx, &silicon, &Pbe, &settings);
    let through = converge(&ctx, &silicon, &PbeThroughKinetic, &settings);
    assert!(plain.kinetic_density.is_empty() && plain.kinetic_potential().is_none());
    assert_eq!(through.kinetic_density.len(), 1);
    let (a, b) = (plain.energies, through.energies);
    println!(
        "PBE {:.12} Ha, PBE through the τ channel {:.12} Ha, difference {:.1e}",
        a.total,
        b.total,
        a.total - b.total
    );
    assert!((a.total - b.total).abs() < 1e-9);
    assert!((a.xc - b.xc).abs() < 1e-8 && (a.kinetic - b.kinetic).abs() < 1e-8);
    assert!((b.total - b.harris_foulkes).abs() < 1e-7);
    // One evaluation on the same fields: the same bits.
    let system = plain.system();
    let direct = xc::evaluate(
        &ctx,
        &Pbe,
        system.cell(),
        system.grid(),
        &plain.density,
        system.core_density(),
    )
    .unwrap();
    let routed = xc::evaluate_kinetic(
        &ctx,
        &PbeThroughKinetic,
        system.cell(),
        system.grid(),
        &plain.density,
        &through.kinetic_density,
        system.core_density(),
        system.core_kinetic_density(),
    )
    .unwrap();
    assert_eq!(direct.energy.to_bits(), routed.energy.to_bits());
    assert_eq!(direct.potential, routed.potential);
    assert_eq!(direct.gradient_stress, routed.gradient_stress);
    assert!(routed.kinetic_potential.iter().flatten().all(|v| *v == 0.0));
    // Forces and stress through the new terms, all of which vanish here.
    let (f, g) = (
        forces::run(&ctx, &plain).unwrap(),
        forces::run(&ctx, &through).unwrap(),
    );
    for (x, y) in f.total.iter().flatten().zip(g.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-6, "{x} vs {y}");
    }
    let (s, t) = (
        stress::run(&ctx, &Pbe, &plain).unwrap(),
        stress::run(&ctx, &PbeThroughKinetic, &through).unwrap(),
    );
    for (x, y) in s.total.iter().flatten().zip(t.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-8, "{x} vs {y}");
    }
    // The plain evaluation refuses a functional of τ by name.
    assert!(matches!(
        xc::evaluate(
            &ctx,
            &PbeThroughKinetic,
            system.cell(),
            system.grid(),
            &plain.density,
            system.core_density(),
        ),
        Err(QError::Unsupported { .. })
    ));
}

/// `e = e_SVWN + c τ` has `v_τ = c`: the Hamiltonian is the SVWN one with the
/// kinetic operator multiplied by `1 + c`. Exactly, then: `E_xc` is the SVWN
/// energy of the density plus `c` times the kinetic energy; each eigenvalue is
/// the expectation value of the plain operator plus `c` times the band's
/// kinetic energy; and the Harris–Foulkes expression, whose double counting
/// must remove `∫v_τ τ = c T`, agrees with the direct one.
#[test]
fn a_functional_linear_in_tau_rescales_the_kinetic_operator_exactly() {
    let ctx = Ctx::new();
    let c = 0.3;
    let functional = KineticScaled(c);
    let crystal = lithium_hydride(&ctx, common::fcc(7.4));
    let mut settings = tight(3.0, [2, 1, 1]);
    settings.core_kinetic = None;
    settings.extra_bands = 2;
    let ground = converge(&ctx, &crystal, &functional, &settings);
    let e = ground.energies;
    let system = ground.system();
    let svwn = xc::evaluate(
        &ctx,
        &Svwn,
        system.cell(),
        system.grid(),
        &ground.density,
        system.core_density(),
    )
    .unwrap();
    println!(
        "E_xc {:.10}, E_SVWN[ρ] + c T {:.10}; E {:.10}, Harris–Foulkes {:.10}",
        e.xc,
        svwn.energy + c * e.kinetic,
        e.total,
        e.harris_foulkes
    );
    assert!((e.xc - (svwn.energy + c * e.kinetic)).abs() < 1e-11);
    assert!((e.total - e.harris_foulkes).abs() < 1e-7);
    // ∫τ is the kinetic energy.
    let element = system.cell().volume() / system.grid().len() as f64;
    let integral: f64 = ground.kinetic_density[0].iter().sum::<f64>() * element;
    assert!(
        (integral - e.kinetic).abs() < 1e-11,
        "{integral} vs {}",
        e.kinetic
    );
    let field = ground.kinetic_potential().unwrap();
    assert!(field[0].iter().all(|v| *v == c));
    // Eigenvalues against the plain operator.
    let mut worst: f64 = 0.0;
    for (k, point) in ground.kpoints.iter().enumerate() {
        let block = ground.block(k);
        for band in 0..point.eigenvalues[0].len() {
            let vector = ground.coefficients(k, 0, band).to_vec();
            let image = hamiltonian::run(
                &ctx,
                system.grid(),
                block,
                &ground.effective_potential()[0],
                std::slice::from_ref(&vector),
            )
            .unwrap();
            let plain = hamiltonian::inner(&vector, &image[0]).re;
            let band_kinetic: f64 = vector
                .iter()
                .zip(block.sphere().kinetic())
                .map(|(z, t)| z.norm_sqr() * t)
                .sum();
            worst = worst.max((point.eigenvalues[0][band] - (plain + c * band_kinetic)).abs());
        }
    }
    println!("eigenvalues against ⟨T + V⟩ + c⟨T⟩: largest difference {worst:.2e}");
    assert!(worst < 1e-8);
    // And against the same crystal with c = 0, which is SVWN through the
    // kinetic channel: the energy must move, by about c T.
    let reference = converge(&ctx, &crystal, &KineticScaled(0.0), &settings);
    let plain = converge(&ctx, &crystal, &Svwn, &settings);
    assert!((reference.energies.total - plain.energies.total).abs() < 1e-9);
    assert!(e.total - plain.energies.total > 0.5 * c * e.kinetic);
}

/// Fourth-order central difference of `f` at zero with step `h`. The four
/// evaluations are independent self-consistent runs and are made side by side.
fn derivative(f: &(dyn Fn(f64) -> f64 + Sync), h: f64) -> f64 {
    let mut values = [0.0; 4];
    std::thread::scope(|scope| {
        for (value, factor) in values.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            scope.spawn(move || *value = f(factor * h));
        }
    });
    (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
}

/// The cheap SCAN problem most tests here share: two displaced silicon atoms
/// at 2.2 Ha (a 12³ grid, some fifty plane waves) at Γ.
fn scan_settings() -> Settings {
    tight(2.2, [1, 1, 1])
}

const SILICON: [(u32, [f64; 3]); 2] = [(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])];

/// Two hydrogen atoms with both electrons in one spin channel: two filled
/// bands of one spin and none of the other, with no core correction.
const TRIPLET: [(u32, [f64; 3]); 2] = [(1, [0.01, -0.02, 0.015]), (1, [0.52, 0.49, 0.5])];

fn triplet_settings() -> Settings {
    let mut settings = tight(3.0, [1, 1, 1]);
    settings.core_kinetic = None;
    settings.spin = Spin::Collinear {
        initial_moment: 2.0,
        fixed_moment: Some(2.0),
    };
    settings
}

/// SCAN's self-consistent state has the properties a variational method must
/// have, none of which is true of a potential that is not the derivative of
/// its energy: the two energy expressions agree at convergence; the direct
/// energy of every cycle lies above the converged one; the Harris–Foulkes
/// energy errs at second order in the density residual; and a start from
/// another functional's ground state arrives at the same energy.
#[test]
fn the_scan_ground_state_is_stationary_and_its_two_energies_agree() {
    let ctx = Ctx::new();
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    let settings = scan_settings();
    let ground = converge(&ctx, &silicon, &Scan, &settings);
    let e = ground.energies;
    println!(
        "SCAN Si at 2.2 Ha: E = {:.10} Ha, Harris–Foulkes {:.10} Ha, {} cycles",
        e.total,
        e.harris_foulkes,
        ground.history.len()
    );
    assert!((e.total - e.harris_foulkes).abs() < 1e-7);
    let mut quadratic: f64 = 0.0;
    for cycle in &ground.history {
        let r = cycle.density_residual;
        assert!(cycle.energy - e.total > -1e-9, "{cycle:?}");
        assert!(
            (cycle.harris_foulkes - e.total).abs() < 0.3 * r * r + 1e-9,
            "{cycle:?}"
        );
        if r > 1e-3 {
            quadratic = quadratic.max((cycle.harris_foulkes - e.total).abs() / (r * r));
        }
    }
    println!("  largest Harris–Foulkes error over residual squared: {quadratic:.3}");
    // What the result must say about itself.
    assert!(
        ground
            .warnings
            .iter()
            .any(|w| w.contains("uncontrolled approximation"))
    );
    assert!(ground.warnings.iter().any(|w| w.contains("Weizsaecker")));
    // ∫τ is the kinetic energy, and τ is nowhere negative.
    let system = ground.system();
    let element = system.cell().volume() / system.grid().len() as f64;
    let integral: f64 = ground.kinetic_density[0].iter().sum::<f64>() * element;
    assert!((integral - e.kinetic).abs() < 1e-10);
    assert!(ground.kinetic_density[0].iter().all(|t| *t >= 0.0));
    // From PBE's ground state, and from its own.
    let pbe = converge(&ctx, &silicon, &Pbe, &settings);
    let warm = scf::run_from(&ctx, &silicon, &Scan, &settings, &pbe).unwrap();
    assert!(warm.converged);
    assert!((warm.energies.total - e.total).abs() < 1e-8);
    let again = scf::run_from(&ctx, &silicon, &Scan, &settings, &ground).unwrap();
    assert!(
        again.converged && again.history.len() <= 3,
        "{}",
        again.history.len()
    );
    assert!(again.history[0].density_residual < 1e-4);
    assert!((again.energies.total - e.total).abs() < 1e-8);
    println!(
        "  cold {} cycles, from PBE {}, from itself {}; E(SCAN) − E(PBE) = {:.6} Ha",
        ground.history.len(),
        warm.history.len(),
        again.history.len(),
        e.total - pbe.energies.total
    );
    // The fixed-density bands at the mesh points are the self-consistent ones:
    // the band Hamiltonian carries the same v_τ.
    let points: Vec<[f64; 3]> = ground.kpoints.iter().map(|k| k.fractional).collect();
    let computed = bands::run(&ctx, &ground, &points, 4).unwrap();
    for (k, point) in ground.kpoints.iter().enumerate() {
        for band in 0..4 {
            let (a, b) = (computed.eigenvalues[k][0][band], point.eigenvalues[0][band]);
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }
    // Without v_τ they are not: the multiplicative part alone is another
    // operator.
    let block = ground.block(0);
    let vector = ground.coefficients(0, 0, 3).to_vec();
    let expectation = |kinetic: Option<&[f64]>| {
        let image = hamiltonian::apply(
            &ctx,
            system.grid(),
            block,
            &ground.effective_potential()[0],
            kinetic,
            None,
            std::slice::from_ref(&vector),
        )
        .unwrap();
        hamiltonian::inner(&vector, &image[0]).re
    };
    let level = ground.kpoints[0].eigenvalues[0][3];
    let field = ground.kinetic_potential().unwrap();
    assert!((expectation(Some(&field[0])) - level).abs() < 1e-6);
    assert!((expectation(None) - level).abs() > 1e-3);
    // A density of states from those bands holds the electrons.
    let weights: Vec<f64> = ground.kpoints.iter().map(|k| k.weight).collect();
    let states = dos::run(
        &ctx,
        &computed.eigenvalues,
        &weights,
        0.01,
        (level - 1.5, level + 0.1),
        400,
    )
    .unwrap();
    let held = states.integrated[0].last().copied().unwrap();
    assert!((held - 8.0).abs() < 2e-2, "{held}");
}

/// The force on one atom along a generic direction, analytic and by a
/// fourth-order difference of the energy with fractional step `h`.
fn force_and_difference(
    functional: &dyn Functional,
    sites: [(u32, [f64; 3]); 2],
    lattice: Lattice,
    settings: &Settings,
    h: f64,
) -> (f64, f64) {
    let ctx = Ctx::new();
    let at = |step: f64| {
        let direction = [0.6, -0.3, 0.5];
        let mut moved = sites;
        for (x, d) in moved[0].1.iter_mut().zip(direction) {
            *x += d * step;
        }
        common::crystal(&ctx, lattice, &moved)
    };
    let ground = converge(&ctx, &at(0.0), functional, settings);
    let computed = forces::run(&ctx, &ground).unwrap();
    let vectors = lattice.vectors_bohr();
    let cartesian: [f64; 3] = std::array::from_fn(|x| {
        [0.6, -0.3, 0.5]
            .iter()
            .zip(&vectors)
            .map(|(d, v)| d * v[x])
            .sum::<f64>()
    });
    let energy = |step: f64| {
        converge(&ctx, &at(step), functional, settings)
            .energies
            .total
    };
    let numeric = -derivative(&energy, h);
    let analytic: f64 = (0..3).map(|x| computed.total[0][x] * cartesian[x]).sum();
    println!(
        "{} force along the probe direction: analytic {analytic:.9}, finite difference {numeric:.9} (step {h:e}); core part {:?}",
        functional.name(),
        computed.core[0]
    );
    (analytic, numeric)
}

/// Forces with SCAN, the core correction and the modelled core kinetic-energy
/// density against finite differences of the energy. The term `−½∇·(v_τ∇ψ)`
/// adds no force of its own; the core model adds one.
///
/// The step is an eighth of the one the PBE test uses. SCAN's energy has much
/// larger high derivatives along a displacement — its switching function
/// turns on over a few hundredths in `α` — and the fourth-order difference
/// converges to the analytic force as `h⁴` only below about `5e-4`: measured
/// at 3 Ha, the disagreement was `2e-6`, `3e-7`, `2e-7`, `5e-8` Hartree per
/// unit fractional step at `h = 2e-3, 1e-3, 5e-4, 2.5e-4` with this core
/// model and `2e-5`, `2e-6`, `1e-7`, `8e-9` with [`CoreKinetic::ValenceOnly`].
#[test]
fn scan_forces_match_finite_differences_of_the_energy() {
    let (analytic, numeric) =
        force_and_difference(&Scan, SILICON, common::fcc(10.26), &scan_settings(), 2.5e-4);
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 1e-6, "{analytic} vs {numeric}");
}

/// The same with two filled bands of one spin and none of the other: each
/// spin has its own `τ` and `v_τ`.
#[test]
fn scan_forces_and_stress_match_finite_differences_with_spin() {
    let settings = triplet_settings();
    let (analytic, numeric) =
        force_and_difference(&Scan, TRIPLET, common::fcc(8.0), &settings, 1e-3);
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 1e-6, "{analytic} vs {numeric}");
    check_stress(&Scan, &TRIPLET, common::fcc(8.0), &settings, false);
}

fn strained(lattice: Lattice, strain: [[f64; 3]; 3], step: f64) -> Lattice {
    let vectors = lattice.vectors_bohr();
    common::lattice(std::array::from_fn(|i| {
        std::array::from_fn(|x| {
            vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
        })
    }))
}

fn contract(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| a[i][j] * b[i][j])
        .sum()
}

/// A symmetric strain with a trace, a shear in every plane and unequal axes.
const GENERIC: [[f64; 3]; 3] = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];

/// `Ω σ:S` against `dE/dh` for the strain `ε = h S` at a fixed set of plane
/// waves; returns the entropy term of the unstrained state.
fn check_stress(
    functional: &dyn Functional,
    sites: &[(u32, [f64; 3])],
    lattice: Lattice,
    settings: &Settings,
    use_free_energy: bool,
) -> f64 {
    let ctx = Ctx::new();
    let mut settings = *settings;
    settings.reference_lattice = Some(lattice);
    let ground = converge(
        &ctx,
        &common::crystal(&ctx, lattice, sites),
        functional,
        &settings,
    );
    let computed = stress::run(&ctx, functional, &ground).unwrap();
    for a in 0..3 {
        for b in 0..a {
            assert!((computed.total[a][b] - computed.total[b][a]).abs() < 1e-9);
        }
    }
    let volume = lattice.volume_bohr3();
    let energy = |step: f64| {
        let crystal = common::crystal(&ctx, strained(lattice, GENERIC, step), sites);
        let ground = converge(&ctx, &crystal, functional, &settings);
        if use_free_energy {
            ground.energies.free
        } else {
            ground.energies.total
        }
    };
    let numeric = derivative(&energy, 2e-3) / volume;
    let analytic = contract(computed.total, GENERIC);
    println!(
        "{} stress : strain  analytic {analytic:.10}  finite difference {numeric:.10}; xc part : strain {:.10}",
        functional.name(),
        contract(computed.xc, GENERIC)
    );
    assert!((analytic - numeric).abs() < 2e-7, "{analytic} vs {numeric}");
    ground.energies.entropy
}

/// The stress with SCAN, the core correction and the modelled core
/// kinetic-energy density against finite differences of the energy under a
/// generic strain at a fixed set of plane waves; and with a functional linear
/// in `τ`, where the new terms are the whole difference from SVWN.
#[test]
fn scan_stress_matches_finite_differences_at_fixed_plane_waves() {
    check_stress(&Scan, &SILICON, common::fcc(10.26), &scan_settings(), false);
    let mut settings = scan_settings();
    settings.core_kinetic = Some(CoreKinetic::ValenceOnly);
    check_stress(
        &KineticScaled(0.3),
        &SILICON,
        common::fcc(10.26),
        &settings,
        false,
    );
}

/// A smeared metal with SCAN: the stress is the strain derivative of the free
/// energy, with fractional occupations weighting `τ` as they weight the
/// density.
#[test]
fn scan_stress_of_a_smeared_metal_is_the_derivative_of_the_free_energy() {
    let mut settings = tight(2.2, [2, 2, 1]);
    settings.occupations = Occupations::Gaussian { width: 0.05 };
    settings.extra_bands = 6;
    let entropy = check_stress(&Scan, &[(13, [0.0; 3])], common::fcc(7.6), &settings, true);
    assert!(
        entropy < -1e-4,
        "the occupations must be fractional: {entropy}"
    );
}

/// Two spin channels with no moment must be the unpolarised calculation: each
/// carries half the density and half of `τ`, and SCAN is evaluated through its
/// spin-resolved form.
#[test]
fn zero_moment_polarised_scan_equals_unpolarised_scan() {
    let ctx = Ctx::new();
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    let settings = scan_settings();
    let restricted = converge(&ctx, &silicon, &Scan, &settings);
    let mut polarised = settings;
    polarised.spin = Spin::Collinear {
        initial_moment: 0.0,
        fixed_moment: Some(0.0),
    };
    let two = converge(&ctx, &silicon, &Scan, &polarised);
    println!(
        "SCAN Si: unpolarised {:.10} Ha, two channels with no moment {:.10} Ha",
        restricted.energies.total, two.energies.total
    );
    assert!((restricted.energies.total - two.energies.total).abs() < 1e-8);
    assert_eq!(two.kinetic_density.len(), 2);
    for j in (0..restricted.kinetic_density[0].len()).step_by(37) {
        let (whole, up, down) = (
            restricted.kinetic_density[0][j],
            two.kinetic_density[0][j],
            two.kinetic_density[1][j],
        );
        assert!((whole - (up + down)).abs() < 1e-6 && (up - down).abs() < 1e-6);
    }
    // Forces and stress, whose core terms use the spin average of v_τ.
    let (a, b) = (
        forces::run(&ctx, &restricted).unwrap(),
        forces::run(&ctx, &two).unwrap(),
    );
    for (x, y) in a.total.iter().flatten().zip(b.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
    let (s, t) = (
        stress::run(&ctx, &Scan, &restricted).unwrap(),
        stress::run(&ctx, &Scan, &two).unwrap(),
    );
    for (x, y) in s.total.iter().flatten().zip(t.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-7, "{x} vs {y}");
    }
}

/// On a mesh reduced by the space group the density and `τ` are symmetrised
/// together, and the result must be the full mesh's.
#[test]
fn scan_from_the_irreducible_wedge_equals_the_full_mesh() {
    let ctx = Ctx::new();
    let diamond = common::diamond(&ctx, 14, 10.26);
    let full_settings = tight(2.2, [2, 2, 2]);
    let mut wedge_settings = full_settings;
    wedge_settings.symmetry = Symmetry::SpaceGroup;
    let full = converge(&ctx, &diamond, &Scan, &full_settings);
    let wedge = converge(&ctx, &diamond, &Scan, &wedge_settings);
    println!(
        "SCAN diamond Si: full mesh {} k points {:.10} Ha, wedge {} k points {:.10} Ha",
        full.kpoints.len(),
        full.energies.total,
        wedge.kpoints.len(),
        wedge.energies.total
    );
    assert!(wedge.kpoints.len() < full.kpoints.len());
    assert!((full.energies.total - wedge.energies.total).abs() < 1e-8);
    let n = full.kinetic_density[0].len();
    let largest = (0..n)
        .map(|j| (full.kinetic_density[0][j] - wedge.kinetic_density[0][j]).abs())
        .fold(0.0, f64::max);
    assert!(largest < 1e-6, "{largest}");
    let (a, b) = (
        stress::run(&ctx, &Scan, &full).unwrap(),
        stress::run(&ctx, &Scan, &wedge).unwrap(),
    );
    for (x, y) in a.total.iter().flatten().zip(b.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-7, "{x} vs {y}");
    }
    for (x, y) in a.xc.iter().flatten().zip(b.xc.iter().flatten()) {
        assert!((x - y).abs() < 1e-7, "{x} vs {y}");
    }
    let forces = forces::run(&ctx, &wedge).unwrap();
    assert!(forces.total.iter().flatten().all(|x| x.abs() < 1e-6));
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

#[test]
fn the_scan_ground_state_is_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    // Bitwise identity does not depend on the basis or on how tightly the
    // cycle is converged; the single-thread run sets the wall time.
    let mut settings = tight(2.2, [2, 1, 1]);
    settings.occupations = Occupations::Gaussian { width: 0.01 };
    settings.extra_bands = 2;
    settings.density_tolerance = 1e-3;
    settings.energy_tolerance = 1e-5;
    settings.davidson.tolerance = 1e-5;
    let run = |threads| {
        in_pool(threads, || {
            let ground = scf::run(&ctx, &silicon, &Scan, &settings).unwrap();
            let forces = forces::run(&ctx, &ground).unwrap();
            let stress = stress::run(&ctx, &Scan, &ground).unwrap();
            (ground, forces, stress)
        })
    };
    let (one, forces_one, stress_one) = run(1);
    assert!(one.converged);
    for threads in [2, 8] {
        let (other, forces, stress) = run(threads);
        assert_eq!(one.energies.total.to_bits(), other.energies.total.to_bits());
        assert_eq!(one.energies.free.to_bits(), other.energies.free.to_bits());
        assert_eq!(one.history.len(), other.history.len());
        for (a, b) in [
            (&one.density[0], &other.density[0]),
            (&one.kinetic_density[0], &other.kinetic_density[0]),
            (
                &one.kinetic_potential().unwrap()[0],
                &other.kinetic_potential().unwrap()[0],
            ),
        ] {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        assert_eq!(one.kpoints, other.kpoints);
        assert_eq!(forces_one, forces);
        assert_eq!(stress_one, stress);
    }
}

/// One electron in one spin channel is the density SCAN's correlation is
/// built to vanish on: a single orbital has `τ = τ_W` (`α = 0`) and is fully
/// polarised, and the functional's `α = 0`, `ζ = 1` limit is zero. That holds
/// for the pseudo-atom's nodeless orbital as for the true one, and it tests
/// `τ` on the grid against the density's own gradient. The exchange energy is
/// exactly −0.3125 Ha only on the true 1s density; here it is printed.
#[test]
fn scan_correlation_vanishes_for_the_spin_polarised_hydrogen_pseudo_atom() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(6.0), &[(1, [0.5; 3])]);
    let mut settings = tight(3.0, [1, 1, 1]);
    settings.core_kinetic = None;
    settings.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    let ground = converge(&ctx, &atom, &Scan, &settings);
    let system = ground.system();
    let part = |functional: &dyn Functional| {
        xc::evaluate_kinetic(
            &ctx,
            functional,
            system.cell(),
            system.grid(),
            &ground.density,
            &ground.kinetic_density,
            None,
            None,
        )
        .unwrap()
        .energy
    };
    let (exchange, correlation) = (part(&ScanExchange), part(&ScanCorrelation));
    println!(
        "H pseudo-atom, SCAN: E = {:.6} Ha, E_x = {exchange:.6} Ha (exact 1s density: −0.3125), E_c = {correlation:.2e} Ha, E_x + E_H = {:.6} Ha",
        ground.energies.total,
        exchange + ground.energies.hartree
    );
    assert!(correlation.abs() < 1e-7, "{correlation}");
    assert!((exchange + correlation - ground.energies.xc).abs() < 1e-10);
    assert!(ground.density[1].iter().all(|x| *x == 0.0));
    assert!(ground.kinetic_density[1].iter().all(|x| *x == 0.0));
    // PBE's correlation on the same density does not vanish.
    let pbe = xc::evaluate(
        &ctx,
        &qemicore_dft::functional::pbe::PbeCorrelation,
        system.cell(),
        system.grid(),
        &ground.density,
        None,
    )
    .unwrap();
    assert!(pbe.energy < -1e-3);
}

/// The model core kinetic-energy density is the von Weizsäcker one of the
/// tabulated core density. For a Gaussian core `A exp(−a r²)` it is
/// `½ a² r² A exp(−a r²)`, whose transform is closed-form.
#[test]
fn the_core_kinetic_form_factor_of_a_gaussian_core_is_its_closed_form() {
    use qemicore_pbc::pseudo::library;
    use qemicore_pw::species::Species;
    let ctx = Ctx::new();
    let loaded = library::load(&ctx, library::COLLECTION, "Si").unwrap();
    let mut document = loaded.document().clone();
    let (amplitude, a) = (0.8, 1.7);
    let mesh = document.payload.arrays["PP_R"].values.clone();
    document.payload.arrays.get_mut("PP_NLCC").unwrap().values = mesh
        .iter()
        .map(|r| amplitude * (-a * r * r).exp())
        .collect();
    let species = Species::from_document(&document).unwrap();
    let pi = std::f64::consts::PI;
    for g in [0.0_f64, 0.7, 1.9, 3.4] {
        let gaussian = (pi / a).powf(1.5) * (-g * g / (4.0 * a)).exp();
        let want = 0.5 * a * a * amplitude * gaussian * (1.5 / a - g * g / (4.0 * a * a));
        let got = species.core_kinetic_form(g);
        assert!(
            (got - want).abs() < 1e-7 * want.abs().max(1.0),
            "{got} vs {want}"
        );
        // And its slope against a difference of itself.
        let h = 1e-4;
        let slope = (species.core_kinetic_form(g + h) - species.core_kinetic_form((g - h).abs()))
            / if g == 0.0 { h } else { 2.0 * h };
        if g > 0.0 {
            assert!((species.core_kinetic_form_derivative(g) - slope).abs() < 1e-6);
        }
        assert!((species.core_form(g) - amplitude * gaussian).abs() < 1e-8);
    }
    // No core correction, no model.
    let hydrogen = Species::bundled(&ctx, 1).unwrap();
    assert!(!hydrogen.has_core() && hydrogen.core_kinetic_form(1.0) == 0.0);
    // On the grid the modelled τ keeps α non-negative: τ_W of the core
    // density alone never exceeds it by more than the Fourier truncation.
    let silicon = Species::bundled(&ctx, 14).unwrap();
    assert!(silicon.has_core() && silicon.core_kinetic_form(0.0) > 0.0);
}

struct CancelAfter {
    events: AtomicU64,
    limit: u64,
    ctx: std::sync::OnceLock<Ctx>,
}

impl ProgressSink for CancelAfter {
    fn emit(&self, _progress: &Progress) {
        if self.events.fetch_add(1, Ordering::SeqCst) + 1 >= self.limit
            && let Some(ctx) = self.ctx.get()
        {
            ctx.cancel_token().cancel();
        }
    }
}

/// What is refused, and what the caller has to say first.
#[test]
fn meta_gga_runs_need_their_acknowledgements_and_unvalidated_combinations_are_refused() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let unsupported = |result: qemicore_common::Result<Ground>, needle: &str| match result {
        Err(QError::Unsupported { what, hint }) => {
            assert!(
                what.contains(needle) || hint.as_deref().is_some_and(|h| h.contains(needle)),
                "{what} / {hint:?}"
            );
        }
        other => panic!(
            "expected Unsupported({needle}), got {:?}",
            other.map(|g| g.converged)
        ),
    };
    let base = tight(3.0, [1, 1, 1]);
    // The functional mismatch with the pseudopotentials.
    let mut silent = base;
    silent.allow_functional_mismatch = false;
    unsupported(
        scf::run(&ctx, &silicon, &Scan, &silent),
        "Si pseudopotential, which was generated with PBE",
    );
    unsupported(
        scf::run(&ctx, &silicon, &Scan, &silent),
        "allow_functional_mismatch",
    );
    // The core kinetic-energy density.
    let mut coreless = base;
    coreless.core_kinetic = None;
    unsupported(
        scf::run(&ctx, &silicon, &Scan, &coreless),
        "nonlinear core correction of Si",
    );
    // A species without a core correction needs no such choice.
    let hydride = lithium_hydride(&ctx, common::fcc(7.4));
    let mut plain = tight(3.0, [1, 1, 1]);
    plain.core_kinetic = None;
    plain.max_iterations = 2;
    let started = scf::run(&ctx, &hydride, &Scan, &plain).unwrap();
    assert!(started.warnings.iter().all(|w| !w.contains("core kinetic")));
    assert!(
        started
            .warnings
            .iter()
            .any(|w| w.contains("uncontrolled approximation"))
    );
    // A functional of τ that matches the pseudopotentials needs no flag.
    let mut matched = base;
    matched.allow_functional_mismatch = false;
    matched.max_iterations = 1;
    assert!(scf::run(&ctx, &silicon, &PbeThroughKinetic, &matched).is_ok());
    // DFT+U and slabs are not validated with τ.
    let mut hubbard = base;
    hubbard.hubbard[0] = Some(qemicore_pw::hubbard::Shell {
        z: 14,
        n: 3,
        l: 1,
        u: 0.1,
    });
    unsupported(scf::run(&ctx, &silicon, &Scan, &hubbard), "Hubbard U");
    let slab = Crystal::new(
        &ctx,
        common::lattice([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 24.0]]),
        [true, true, false],
        vec![qemicore_pbc::Site {
            z: 14,
            fractional: [0.0, 0.0, 0.5],
        }],
    )
    .unwrap();
    unsupported(scf::run(&ctx, &slab, &Scan, &base), "for a slab");
    // An unconverged state has neither forces nor stress nor bands.
    let mut short = base;
    short.max_iterations = 2;
    let stopped = scf::run(&ctx, &silicon, &Scan, &short).unwrap();
    assert!(!stopped.converged && stopped.kinetic_potential().is_some());
    assert!(forces::run(&ctx, &stopped).is_err());
    assert!(stress::run(&ctx, &Scan, &stopped).is_err());
    assert!(bands::run(&ctx, &stopped, &[[0.0; 3]], 4).is_err());
    // The density grid: factors below one and absurd ones are refused, and a
    // prepared system must be on the grid the settings name.
    for factor in [0.5, f64::NAN, 17.0] {
        let mut bad = base;
        bad.density_grid_factor = factor;
        assert!(matches!(
            scf::run(&ctx, &silicon, &Scan, &bad),
            Err(QError::InvalidInput { .. })
        ));
    }
    let cell = Cell::new(common::fcc(10.26));
    let coarse = DenseGrid::new(&ctx, &cell, &cell, 3.0).unwrap();
    let same = DenseGrid::scaled(&ctx, &cell, &cell, 3.0, 1.0).unwrap();
    let fine = DenseGrid::scaled(&ctx, &cell, &cell, 3.0, 2.0).unwrap();
    assert_eq!(coarse.dims(), same.dims());
    assert!(fine.len() > coarse.len());
    let system =
        qemicore_pw::system::System::new_on_grid(&ctx, &silicon, Energy::hartree(3.0), None, 2.0)
            .unwrap();
    assert_eq!(system.grid_factor(), 2.0);
    assert!(matches!(
        scf::run_with(&ctx, system, &[([0.0; 3], 1.0)], &Scan, &base),
        Err(QError::InvalidInput { .. })
    ));
    // Cancellation before the run, and inside the cycle after its second
    // progress event.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        scf::run(&cancelled, &silicon, &Scan, &base),
        Err(QError::Cancelled { .. })
    ));
    let sink = Arc::new(CancelAfter {
        events: AtomicU64::new(0),
        limit: 2,
        ctx: std::sync::OnceLock::new(),
    });
    let watched = Ctx::new().with_progress(sink.clone());
    sink.ctx.set(watched.clone()).unwrap();
    assert!(matches!(
        scf::run(&watched, &silicon, &Scan, &base),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(sink.events.load(Ordering::SeqCst), 2);
    // What a result says about itself, for a species without a core
    // correction: one omitted term; and none for PBE.
    assert_eq!(
        started.omitted,
        vec![qemicore_pw::kinetic::FUNCTIONAL_MISMATCH_OMISSION.to_string()]
    );
    assert!(
        scf::run(&ctx, &hydride, &Pbe, &plain)
            .unwrap()
            .omitted
            .is_empty()
    );
    let mut cored = base;
    cored.max_iterations = 1;
    assert_eq!(
        scf::run(&ctx, &silicon, &Scan, &cored).unwrap().omitted,
        vec![
            qemicore_pw::kinetic::FUNCTIONAL_MISMATCH_OMISSION.to_string(),
            qemicore_pw::kinetic::CORE_KINETIC_OMISSION.to_string()
        ]
    );
}

/// Memory admission: a functional of `τ` reserves, beyond what the same run
/// reserves without it, one field per k point and spin, six fields and
/// sixteen more per spin channel set, and the mixer's history of `τ`.
#[test]
fn a_functional_of_tau_reserves_its_extra_fields_before_it_starts() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = tight(12.0, [4, 4, 4]);
    settings.extra_bands = 4;
    let system = qemicore_pw::system::System::new(&ctx, &silicon, settings.cutoff, None).unwrap();
    let n = system.grid().len() as u64;
    let small = Ctx::new().with_memory_limit(24 << 20);
    let requested =
        |functional: &dyn Functional| match scf::run(&small, &silicon, functional, &settings) {
            Err(QError::MemoryExceeded {
                requested_bytes, ..
            }) => requested_bytes,
            other => panic!(
                "expected a memory refusal, got {:?}",
                other.map(|g| g.converged)
            ),
        };
    let (plain, with_tau) = (requested(&Pbe), requested(&PbeThroughKinetic));
    // The k points of the reduced mesh, from a run that only has to start.
    let mut probe = settings;
    probe.cutoff = Energy::hartree(1.5);
    probe.max_iterations = 1;
    let tasks = scf::run(&ctx, &silicon, &Pbe, &probe)
        .unwrap()
        .kpoints
        .len() as u64;
    let history = settings.mixing.history as u64;
    let extra = n * 8 * (tasks + 6 + 16) + n * 16 * (history + 1);
    println!(
        "reservation without τ {plain} B, with τ {with_tau} B; {n} grid points, {tasks} k points"
    );
    assert_eq!(with_tau - plain, extra);
}

/// The convergence ladder and a finer density grid with a functional of `τ`.
#[test]
fn the_ladder_and_the_density_grid_factor_work_with_scan() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let base = tight(1.6, [1, 1, 1]);
    let rungs = [
        (Energy::hartree(1.6), [1, 1, 1]),
        (Energy::hartree(2.2), [1, 1, 1]),
    ];
    let computed = ladder::run(&ctx, &silicon, &Scan, &base, &rungs).unwrap();
    let mut second = base;
    second.cutoff = Energy::hartree(2.2);
    let direct = converge(&ctx, &silicon, &Scan, &second);
    println!(
        "SCAN ladder steps {:?} meV/atom; second rung warm {:.9} Ha, cold {:.9} Ha",
        computed.steps_mev_per_atom, computed.rungs[1].free, direct.energies.free
    );
    assert!(computed.rungs[1].warm);
    assert!((computed.rungs[1].free - direct.energies.free).abs() < 1e-7);
    assert!(computed.steps_mev_per_atom[0] < 0.0);
    // The same plane waves on a grid of twice the density cutoff: the basis
    // is unchanged, and the energy moves by what the exchange–correlation
    // quadrature and the larger density sphere of the form factors are worth
    // at this cutoff.
    let mut fine = second;
    fine.density_grid_factor = 2.0;
    let finer = converge(&ctx, &silicon, &Scan, &fine);
    let (a, b) = (direct.system().grid().dims(), finer.system().grid().dims());
    println!(
        "grid {a:?} → {b:?}: E {:.8} → {:.8} Ha, E_xc {:.8} → {:.8} Ha",
        direct.energies.total, finer.energies.total, direct.energies.xc, finer.energies.xc
    );
    assert!(b[0] > a[0]);
    assert_eq!(
        direct.block(0).sphere().len(),
        finer.block(0).sphere().len()
    );
    assert!((direct.energies.total - finer.energies.total).abs() < 5e-2);
    assert!((finer.energies.total - finer.energies.harris_foulkes).abs() < 1e-7);
}
