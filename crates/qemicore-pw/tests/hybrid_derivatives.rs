//! Forces, stress and band structures of a hybrid ground state against what
//! does not come from them: finite differences of the hybrid total energy,
//! the self-consistent eigenvalues on the mesh, an explicit Hamiltonian with
//! the exchange matrix summed over plane waves, the semilocal functional the
//! hybrid modifies, and the thread-count determinism contract.
//!
//! Cutoffs and boxes are far below converged so the suite stays fast in
//! debug. That does not weaken the derivative checks: forces and stress are
//! derivatives of the energy the code computes at *this* basis, and the
//! comparison is with finite differences of that same energy.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::{
    Functional,
    pbe::{Pbe, Pbe0},
};
use qemicore_pbc::{Crystal, Lattice, kpoints::Centering};
use qemicore_pw::{
    bands,
    exchange::{Exchange, Occupied},
    forces, hamiltonian,
    hamiltonian::KBlock,
    scf::{self, Ground, Settings},
    stress,
};
use qemicore_tensor::hermitian;

/// Tight self-consistency, inner and outer: a force is first order in the
/// error of the orbitals, and the outer cycle's orbitals `Ψ` minimise the
/// energy with the operator of the previous ones.
fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.allow_functional_mismatch = true;
    settings.extra_bands = 1;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings.exchange.tolerance = 1e-10;
    settings.exchange.max_cycles = 40;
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

/// Fourth-order central difference of `f` at zero with step `h`. The four
/// evaluations are independent self-consistent runs, made side by side.
fn derivative(f: &(dyn Fn(f64) -> f64 + Sync), h: f64) -> f64 {
    let mut values = [0.0; 4];
    std::thread::scope(|scope| {
        for (value, factor) in values.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            scope.spawn(move || *value = f(factor * h));
        }
    });
    (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
}

/// `−dE/ds` against the analytic force on atom 0 projected on the Cartesian
/// displacement per unit step of the fractional `direction`.
fn check_force(
    ctx: &Ctx,
    lattice: Lattice,
    sites: &[(u32, [f64; 3])],
    settings: &Settings,
    direction: [f64; 3],
    step: f64,
) -> (f64, f64) {
    let ground = converge(ctx, &common::crystal(ctx, lattice, sites), &Pbe0, settings);
    assert!(ground.exchange.is_some());
    let computed = forces::run(ctx, &ground).unwrap();
    let vectors = lattice.vectors_bohr();
    let cartesian: [f64; 3] =
        std::array::from_fn(|x| (0..3).map(|i| direction[i] * vectors[i][x]).sum::<f64>());
    let energy = |s: f64| {
        let mut moved = sites.to_vec();
        moved[0].1 = std::array::from_fn(|a| sites[0].1[a] + s * direction[a]);
        converge(ctx, &common::crystal(ctx, lattice, &moved), &Pbe0, settings)
            .energies
            .total
    };
    let numeric = -derivative(&energy, step);
    let analytic: f64 = (0..3).map(|x| computed.total[0][x] * cartesian[x]).sum();
    println!(
        "  local {:?} nonlocal {:?} core {:?} ewald {:?}; net {:?}",
        computed.local[0], computed.nonlocal[0], computed.core[0], computed.ewald[0], computed.net
    );
    (analytic, numeric)
}

/// H2 off-centre in a 6 Bohr box at 3 Ha, Γ only: the PBE0 force on one
/// atom along a generic direction is the derivative of the PBE0 energy. The
/// exact exchange contributes no explicit term — the Fock operator does not
/// depend on the ions — so this checks that the existing terms, evaluated on
/// the hybrid's orbitals and density, are the whole force.
#[test]
fn hybrid_forces_on_h2_match_finite_differences_of_the_hybrid_energy() {
    let ctx = Ctx::new();
    let h = 0.7 / 6.0;
    let (analytic, numeric) = check_force(
        &ctx,
        common::cubic(6.0),
        &[(1, [0.52, 0.49, 0.5 - h]), (1, [0.5, 0.5, 0.5 + h])],
        &tight(3.0, [1, 1, 1]),
        [0.6, -0.3, 0.5],
        2e-3,
    );
    println!(
        "H2 PBE0 force along the probe: analytic {analytic:.9}, finite difference {numeric:.9}"
    );
    assert!(analytic.abs() > 1e-2, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 1e-5, "{analytic} vs {numeric}");
}

/// Silicon with one atom displaced, Γ only at 2.2 Ha (core correction, s,
/// p and d projectors): the PBE0 force is the derivative of the PBE0 energy
/// (measured: −0.086828929 analytic, −0.086828858 by differences).
#[test]
#[ignore = "about 35 s in a debug build; run with --ignored"]
fn hybrid_forces_on_displaced_silicon_match_finite_differences_of_the_hybrid_energy() {
    let ctx = Ctx::new();
    let (analytic, numeric) = check_force(
        &ctx,
        common::fcc(10.26),
        &[(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])],
        &tight(2.2, [1, 1, 1]),
        [0.6, -0.3, 0.5],
        2e-3,
    );
    println!(
        "Si PBE0 force along the probe: analytic {analytic:.9}, finite difference {numeric:.9}"
    );
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 1e-5, "{analytic} vs {numeric}");
}

fn strained(lattice: Lattice, strain: [[f64; 3]; 3], step: f64) -> Lattice {
    let vectors = lattice.vectors_bohr();
    common::lattice(std::array::from_fn(|i| {
        std::array::from_fn(|x| {
            vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
        })
    }))
}

/// A symmetric strain with a trace, a shear in every plane and unequal axes.
const GENERIC: [[f64; 3]; 3] = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];

/// At a fixed set of plane waves, the PBE0 stress contracted with a
/// generic strain against a fourth-order difference of the PBE0 energy,
/// with the Spencer–Alavi radius following the volume. Returns the
/// analytic and numeric contractions and the exact-exchange part's.
fn check_stress(
    ctx: &Ctx,
    lattice: Lattice,
    sites: &[(u32, [f64; 3])],
    settings: &Settings,
) -> (f64, f64, f64) {
    let mut settings = *settings;
    settings.reference_lattice = Some(lattice);
    let ground = converge(ctx, &common::crystal(ctx, lattice, sites), &Pbe0, &settings);
    let computed = stress::run(ctx, &Pbe0, &ground).unwrap();
    // The semilocal functional is not the one the state was computed with.
    assert!(stress::run(ctx, &Pbe, &ground).is_err());
    for a in 0..3 {
        for b in 0..a {
            assert!((computed.total[a][b] - computed.total[b][a]).abs() < 1e-9);
            assert_eq!(computed.exact_exchange[a][b], computed.exact_exchange[b][a]);
        }
    }
    let energy = |step: f64| {
        let crystal = common::crystal(ctx, strained(lattice, GENERIC, step), sites);
        converge(ctx, &crystal, &Pbe0, &settings).energies.total
    };
    let numeric = derivative(&energy, 2e-3) / lattice.volume_bohr3();
    let contract = |t: [[f64; 3]; 3]| -> f64 {
        (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| t[a][b] * GENERIC[a][b])
            .sum()
    };
    let total: f64 = (0..3).map(|a| computed.total[a][a]).sum();
    assert!((computed.pressure + total / 3.0).abs() < 1e-15);
    println!(
        "  exact exchange {:?}\n  xc {:?}",
        computed.exact_exchange, computed.xc
    );
    (
        contract(computed.total),
        numeric,
        contract(computed.exact_exchange),
    )
}

/// H2 off-centre in a 6 Bohr box at 3 Ha, Γ only: the PBE0 stress is the
/// strain derivative of the PBE0 energy, and the exact-exchange part (with
/// its truncation-radius term) is a sizeable share of it.
#[test]
fn hybrid_stress_on_h2_matches_finite_differences_of_the_hybrid_energy() {
    let ctx = Ctx::new();
    let h = 0.7 / 6.0;
    let (analytic, numeric, exchange) = check_stress(
        &ctx,
        common::cubic(6.0),
        &[(1, [0.52, 0.49, 0.5 - h]), (1, [0.5, 0.5, 0.5 + h])],
        &tight(3.0, [1, 1, 1]),
    );
    println!(
        "H2 PBE0 stress : strain analytic {analytic:.12}, finite difference {numeric:.12}; exact-exchange part {exchange:.12}"
    );
    assert!((analytic - numeric).abs() < 2e-8, "{analytic} vs {numeric}");
    assert!(exchange.abs() > 0.1 * analytic.abs());
}

/// Displaced silicon at Γ, 2.2 Ha (core correction, s, p and d
/// projectors): as for H2 (measured: both −0.0003088063 Hartree/Bohr³ to the
/// tenth decimal, the exact-exchange part 0.00029).
#[test]
#[ignore = "about 37 s in a debug build; run with --ignored"]
fn hybrid_stress_on_silicon_matches_finite_differences_of_the_hybrid_energy() {
    let ctx = Ctx::new();
    let (analytic, numeric, exchange) = check_stress(
        &ctx,
        common::fcc(10.26),
        &[(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])],
        &tight(2.2, [1, 1, 1]),
    );
    println!(
        "Si PBE0 stress : strain analytic {analytic:.12}, finite difference {numeric:.12}; exact-exchange part {exchange:.12}"
    );
    assert!((analytic - numeric).abs() < 2e-8, "{analytic} vs {numeric}");
    assert!(exchange.abs() > 0.1 * analytic.abs());
}

/// Silicon at Γ, 2.2 Ha, PBE and PBE0. The hybrid bands at the mesh point
/// reproduce the self-consistent eigenvalues; at X (off the mesh, where the
/// operator pairs the X states with the Γ occupied ones) they are the
/// eigenvalues of the explicit matrix `H_sl + α V_x` summed over plane
/// waves; and PBE0 opens the gaps PBE gives at Γ and X and the Γ→X gap.
#[test]
fn hybrid_bands_reproduce_the_mesh_and_the_explicit_hamiltonian_and_open_the_gap() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = tight(2.2, [1, 1, 1]);
    settings.extra_bands = 2;
    let pbe = converge(&ctx, &silicon, &Pbe, &settings);
    let pbe0 = converge(&ctx, &silicon, &Pbe0, &settings);
    let x = [0.5, 0.0, 0.5];
    let count = 6;
    let semilocal = bands::run(&ctx, &pbe, &[[0.0; 3], x], count).unwrap();
    let hybrid = bands::run(&ctx, &pbe0, &[[0.0; 3], x], count).unwrap();
    assert!(hybrid.largest_residual < settings.davidson.tolerance);
    // The mesh point.
    for (a, b) in hybrid.eigenvalues[0][0]
        .iter()
        .zip(&pbe0.kpoints[0].eigenvalues[0])
    {
        assert!((a - b).abs() < 1e-8, "{a} vs {b}");
    }
    // The explicit Hamiltonian at X.
    let system = pbe0.system();
    let block = KBlock::new(
        &ctx,
        system.cell(),
        system.cell(),
        system.grid(),
        x,
        system.cutoff(),
        system.species(),
        system.sites(),
    )
    .unwrap();
    let report = pbe0.exchange.as_ref().unwrap();
    let operator = Exchange::new(report.kernel, Occupied::from_ground(&ctx, &pbe0).unwrap());
    let mut matrix =
        hamiltonian::dense(&ctx, system.grid(), &block, &pbe0.effective_potential()[0]).unwrap();
    let exchange = operator.dense(&ctx, system.cell(), 0, &block).unwrap();
    let size = block.sphere().len();
    for i in 0..size {
        for j in 0..size {
            let symmetric = (exchange.get(i, j) + exchange.get(j, i).conj()).scale(0.5);
            matrix.set(i, j, matrix.get(i, j) + symmetric.scale(report.fraction));
        }
    }
    let (exact, _) = hermitian::eigh(&ctx, &matrix).unwrap();
    println!(
        "Si PBE0 at X over {size} plane waves: bands {:?}, explicit {:?}",
        hybrid.eigenvalues[1][0],
        &exact[..count]
    );
    for (a, b) in hybrid.eigenvalues[1][0].iter().zip(&exact) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    // The gaps open.
    let levels = |b: &bands::Bands, k: usize| b.eigenvalues[k][0].clone();
    let (sl_gamma, sl_x, hy_gamma, hy_x) = (
        levels(&semilocal, 0),
        levels(&semilocal, 1),
        levels(&hybrid, 0),
        levels(&hybrid, 1),
    );
    let direct = |l: &[f64]| l[4] - l[3];
    let indirect = |g: &[f64], x: &[f64]| x[4] - g[3];
    println!(
        "Si at Γ, 2.2 Ha: gap at Γ PBE {:.5} PBE0 {:.5}; at X PBE {:.5} PBE0 {:.5}; Γ→X PBE {:.5} PBE0 {:.5} Ha",
        direct(&sl_gamma),
        direct(&hy_gamma),
        direct(&sl_x),
        direct(&hy_x),
        indirect(&sl_gamma, &sl_x),
        indirect(&hy_gamma, &hy_x)
    );
    assert!(direct(&hy_gamma) > direct(&sl_gamma) + 0.05);
    assert!(direct(&hy_x) > direct(&sl_x) + 0.03);
    assert!(indirect(&hy_gamma, &hy_x) > indirect(&sl_gamma, &sl_x) + 0.05);
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

/// H2 in a 6 Bohr box at 3 Ha on the 1×1×2 Monkhorst–Pack mesh `±¼`, whose one reduced
/// point stands for itself and its time-reversal partner: the hybrid bands
/// at both points of the full mesh reproduce the self-consistent
/// eigenvalues, and forces, stress and bands are bitwise identical on one,
/// two and three threads.
#[test]
fn hybrid_derivatives_and_bands_are_bitwise_identical_across_threads() {
    let ctx = Ctx::new();
    let h = 0.7 / 6.0;
    let molecule = common::crystal(
        &ctx,
        common::cubic(6.0),
        &[(1, [0.52, 0.49, 0.5 - h]), (1, [0.5, 0.5, 0.5 + h])],
    );
    let mut settings = tight(3.0, [1, 1, 2]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    let ground = converge(&ctx, &molecule, &Pbe0, &settings);
    assert_eq!(ground.kpoints.len(), 1);
    let k = ground.kpoints[0].fractional;
    let partner = k.map(|x| -x);
    let points = [k, partner, [0.1, -0.2, 0.3]];
    let run = |threads| {
        in_pool(threads, || {
            (
                forces::run(&ctx, &ground).unwrap(),
                stress::run(&ctx, &Pbe0, &ground).unwrap(),
                bands::run(&ctx, &ground, &points, 2).unwrap(),
            )
        })
    };
    let one = run(1);
    for (point, levels) in one.2.eigenvalues.iter().take(2).enumerate() {
        for (a, b) in levels[0].iter().zip(&ground.kpoints[0].eigenvalues[0]) {
            assert!((a - b).abs() < 1e-8, "point {point}: {a} vs {b}");
        }
    }
    for threads in [2, 3] {
        let other = run(threads);
        let bits =
            |f: &[[f64; 3]]| -> Vec<u64> { f.iter().flatten().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(&one.0.total), bits(&other.0.total));
        assert_eq!(bits(&one.1.total), bits(&other.1.total));
        assert_eq!(bits(&one.1.exact_exchange), bits(&other.1.exact_exchange));
        let levels = |b: &bands::Bands| -> Vec<u64> {
            b.eigenvalues
                .iter()
                .flatten()
                .flatten()
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(levels(&one.2), levels(&other.2));
    }
}
