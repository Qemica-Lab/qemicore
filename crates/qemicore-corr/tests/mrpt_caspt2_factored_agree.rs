//! The factored evaluation of CASPT2 against the determinant frame.
//!
//! The frame writes every internally contracted function as a vector over
//! determinants of all orbitals, holds the zeroth-order operator as a dense
//! matrix among them and diagonalises it; it is validated in
//! `mrpt_exact.rs` against an independent dense implementation. The
//! factored evaluation never forms such a vector or matrix: it holds the
//! active part of each function, takes the coupling between sets of core
//! and external labels from operator strings applied to the reference, and
//! solves the first-order equations iteratively. The two share the
//! reference solver and the semicanonical rotation and nothing after it, so
//! their agreement on every case the frame is validated on — total, class
//! by class, first-order norm, reference weight, smallest denominator and
//! the counts beside them, without a shift and with a real and an imaginary
//! one — is the test of the factored working equations.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::{Stream, orbital_hamiltonian, set_symmetric};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf;
use qemicore_corr::mrpt::caspt2::{self, Caspt2Result, Evaluation, Shift};
use qemicore_corr::mrpt::{Class, Reference};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn chain(count: usize, spacing: f64) -> Vec<(&'static str, [f64; 3])> {
    (0..count)
        .map(|k| ("H", [0.0, 0.0, spacing * k as f64]))
        .collect()
}

fn water_atoms() -> [(&'static str, [f64; 3]); 3] {
    [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ]
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: factored {actual} against frame {expected}, difference {:e}",
        actual - expected
    );
}

fn agree(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    shift: Shift,
) -> Caspt2Result {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let settings = |evaluation| caspt2::Settings {
        frozen_core: frozen,
        shift,
        evaluation,
        ..caspt2::Settings::default()
    };
    let old = caspt2::run(ctx, &reference, &settings(Evaluation::Frame)).expect("frame");
    let report =
        caspt2::run_report(ctx, &reference, &settings(Evaluation::Factored)).expect("factored");
    assert_eq!(report.evaluation, Evaluation::Factored);
    let new = report.result;
    let solve = report.solve.expect("solve");
    println!(
        "{name} {shift:?}: E2 {:.10}, {:.1e} from the frame; {} unknowns, {} iterations to \
         {:.1e}; smallest denominator {:?} in {} iterations",
        new.correction,
        new.correction - old.correction,
        solve.unknowns,
        solve.iterations,
        solve.residual,
        new.smallest_denominator,
        solve.denominator_iterations,
    );
    assert!(solve.residual <= solve.tolerance, "{name}: residual");
    close(new.reference_energy, old.reference_energy, 1e-11, name);
    close(
        new.zeroth_order_energy,
        old.zeroth_order_energy,
        1e-10,
        name,
    );
    close(new.correction, old.correction, 1e-9, name);
    for class in Class::ALL {
        close(
            new.classes[class.index()],
            old.classes[class.index()],
            1e-9,
            &format!("{name} {}", class.label()),
        );
    }
    close(new.first_order_norm, old.first_order_norm, 1e-9, name);
    close(new.reference_weight, old.reference_weight, 1e-9, name);
    assert_eq!(
        (new.functions, new.retained, new.discarded, new.support),
        (old.functions, old.retained, old.discarded, old.support),
        "{name}: counts"
    );
    match (new.smallest_denominator, old.smallest_denominator) {
        (Some(new), Some(old)) => close(new, old, 1e-8, &format!("{name} smallest denominator")),
        (None, None) => {}
        other => panic!("{name}: smallest denominators {other:?}"),
    }
    new
}

fn agree_all(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
) {
    for shift in [Shift::None, Shift::Real(0.3), Shift::Imaginary(0.2)] {
        agree(ctx, name, h, space, sector, frozen, shift);
    }
}

#[test]
fn small_molecules_singlet_triplet_and_frozen_core() {
    let ctx = Ctx::new();
    let h4 = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h4);
    agree_all(
        &ctx,
        "H4 CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    let triplet = Sector { alpha: 2, beta: 0 };
    agree_all(&ctx, "H4 triplet", &h, &window(1, 2, triplet), triplet, 0);
    let down = Sector { alpha: 0, beta: 2 };
    agree_all(
        &ctx,
        "H4 triplet, M_S = -1",
        &h,
        &window(1, 2, down),
        down,
        0,
    );
    let all = Sector { alpha: 2, beta: 2 };
    let c = agree(
        &ctx,
        "H4 all active",
        &h,
        &window(0, 4, all),
        all,
        0,
        Shift::None,
    );
    assert_eq!(c.correction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(c.support, 0);

    let lih = molecular(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0),
        "STO-3G",
    );
    let h = hamiltonian(&ctx, &lih);
    agree_all(
        &ctx,
        "LiH CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    agree_all(
        &ctx,
        "LiH CAS(2,2) frozen 1s",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        1,
    );
    agree_all(
        &ctx,
        "LiH CAS(2,3)",
        &h,
        &window(1, 3, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    let closed = Sector { alpha: 0, beta: 0 };
    for frozen in [0, 1] {
        agree_all(
            &ctx,
            "LiH no active",
            &h,
            &window(lih.occupied, 0, closed),
            closed,
            frozen,
        );
    }
}

#[test]
fn water_and_hydrogen_chains_with_every_class() {
    let ctx = Ctx::new();
    let water = molecular(&ctx, &molecule(&water_atoms(), 0), "STO-3G");
    let h = hamiltonian(&ctx, &water);
    let quartet = Sector { alpha: 2, beta: 2 };
    agree_all(&ctx, "H2O CAS(4,3)", &h, &window(3, 3, quartet), quartet, 0);
    agree_all(
        &ctx,
        "H2O CAS(4,3) frozen 1s",
        &h,
        &window(3, 3, quartet),
        quartet,
        1,
    );
    let closed = Sector { alpha: 0, beta: 0 };
    agree_all(
        &ctx,
        "H2O no active",
        &h,
        &window(water.occupied, 0, closed),
        closed,
        1,
    );

    let h6 = molecular(&ctx, &molecule(&chain(6, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h6);
    let c = agree(
        &ctx,
        "H6 CAS(4,4)",
        &h,
        &window(1, 4, quartet),
        quartet,
        0,
        Shift::None,
    );
    assert!(c.classes.iter().all(|&e| e < 0.0));
    agree(
        &ctx,
        "H6 CAS(4,4)",
        &h,
        &window(1, 4, quartet),
        quartet,
        0,
        Shift::Real(0.3),
    );
    agree(
        &ctx,
        "H6 CAS(4,4)",
        &h,
        &window(1, 4, quartet),
        quartet,
        0,
        Shift::Imaginary(0.2),
    );
    agree_all(
        &ctx,
        "H6 CAS(2,2)",
        &h,
        &window(2, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    for sector in [
        Sector { alpha: 2, beta: 1 },
        Sector { alpha: 1, beta: 2 },
        Sector { alpha: 3, beta: 0 },
    ] {
        let name = format!("H6 CAS(3,3) ({}, {})", sector.alpha, sector.beta);
        agree_all(&ctx, &name, &h, &window(1, 3, sector), sector, 0);
    }
    let turned = rotated(&rotated(&h6.coefficients, 0, 1, 0.61), 4, 5, -0.27);
    let h = orbital_hamiltonian(&ctx, &h6.core, &h6.eri, &turned);
    let space = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3],
        electrons: 2,
    };
    agree_all(
        &ctx,
        "H6 rotated core and external",
        &h,
        &space,
        SINGLET_PAIR,
        0,
    );
    agree_all(&ctx, "H6 rotated, one frozen", &h, &space, SINGLET_PAIR, 1);
    let order = [4, 2, 0, 5, 3, 1];
    let mut shuffled = Matrix::zeros(6, 6);
    for (slot, &source) in order.iter().enumerate() {
        for row in 0..6 {
            shuffled.set(row, slot, turned.get(row, source));
        }
    }
    let h = orbital_hamiltonian(&ctx, &h6.core, &h6.eri, &shuffled);
    let space = ActiveSpace {
        core: vec![2, 5],
        active: vec![1, 4],
        electrons: 2,
    };
    agree_all(&ctx, "H6 shuffled columns", &h, &space, SINGLET_PAIR, 0);
}

fn optimise(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    sector: Sector,
) -> casscf::CasscfResult {
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    let settings = casscf::Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..casscf::Settings::default()
    };
    casscf::run(ctx, &reference, space, sector, settings).expect("casscf")
}

#[test]
fn casscf_references_of_the_physics_cases() {
    let ctx = Ctx::new();
    let quartet = Sector { alpha: 2, beta: 2 };
    let agree = |name: &str, result: &casscf::CasscfResult| {
        agree_all(
            &ctx,
            name,
            &result.orbital_hamiltonian,
            &result.space,
            result.sector,
            0,
        );
    };
    for factor in [1.0, 2.0] {
        let bond = factor * 1.811;
        let half = 0.5 * 104.5_f64.to_radians();
        let (x, y) = (bond * half.sin(), bond * half.cos());
        let atoms = [("O", [0.0; 3]), ("H", [x, y, 0.0]), ("H", [-x, y, 0.0])];
        let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
        let lone = (0..mol.nmo())
            .find(|&p| mol.coefficients.get(4, p).abs() > 0.99)
            .expect("the out-of-plane lone pair");
        let mut core = vec![0, 1, lone];
        core.sort_unstable();
        let space = ActiveSpace {
            active: (0..mol.nmo()).filter(|p| !core.contains(p)).collect(),
            core,
            electrons: 4,
        };
        let result = optimise(&ctx, &mol, &space, quartet);
        agree(&format!("H2O CASSCF(4,4) at {factor} Re"), &result);
    }
    for spacing in [1.8, 3.0] {
        let mol = molecular(&ctx, &molecule(&chain(6, spacing), 0), "STO-3G");
        let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
        let result = optimise(&ctx, &mol, &space, quartet);
        agree(&format!("H6 CASSCF(4,4) spacing {spacing}"), &result);
    }
    let mol = molecular(&ctx, &molecule(&chain(4, 2.0), 0), "STO-3G");
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    for sector in [SINGLET_PAIR, Sector { alpha: 2, beta: 0 }] {
        let result = optimise(&ctx, &mol, &space, sector);
        agree(
            &format!("H4 CASSCF(2,2) ({}, {})", sector.alpha, sector.beta),
            &result,
        );
    }
}

/// The model of `mrpt_exact.rs` in which `H|0⟩` reaches one class only.
fn isolating_model(class: Class, core: usize, external: usize, seed: u64) -> ActiveHamiltonian {
    const CORE: usize = 0;
    const ACTIVE: usize = 1;
    const EXTERNAL: usize = 2;
    let n = core + 2 + external;
    let kind = |p: usize| {
        if p < core {
            CORE
        } else if p < core + 2 {
            ACTIVE
        } else {
            EXTERNAL
        }
    };
    let pair = |p: usize, q: usize| (kind(p).min(kind(q)), kind(p).max(kind(q)));
    let (ca, ce, ae, aa) = (
        (CORE, ACTIVE),
        (CORE, EXTERNAL),
        (ACTIVE, EXTERNAL),
        (ACTIVE, ACTIVE),
    );
    let patterns: &[((usize, usize), (usize, usize))] = match class {
        Class::TwoCoreTwoExternal => &[(ce, ce)],
        Class::CoreTwoExternal => &[(ce, ae)],
        Class::TwoCoreExternal => &[(ca, ce)],
        Class::TwoExternal => &[(ae, ae)],
        Class::TwoCore => &[(ca, ca)],
        Class::CoreExternal => &[(ce, aa), (ca, ae)],
        Class::External => &[(aa, ae)],
        Class::Core => &[(ca, aa)],
    };
    let driven = match class {
        Class::CoreExternal => Some(ce),
        Class::External => Some(ae),
        Class::Core => Some(ca),
        _ => None,
    };
    let mut stream = Stream(seed);
    let mut g = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..=p {
            for r in 0..=p {
                for s in 0..=r {
                    if (r, s) > (p, q) {
                        continue;
                    }
                    let (left, right) = (pair(p, q), pair(r, s));
                    let (first, second) = (left.min(right), left.max(right));
                    let value = 0.15 * stream.next();
                    if (first, second) == (aa, aa) || patterns.contains(&(first, second)) {
                        set_symmetric(&mut g, n, [p, q, r, s], value);
                    }
                }
            }
        }
    }
    let eri = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut h = Matrix::square(n);
    for p in 0..n {
        let level = match kind(p) {
            CORE => -2.0 - 0.4 * p as f64,
            ACTIVE => -0.6 + 0.25 * (p - core) as f64,
            _ => 1.0 + 0.5 * (p - core - 2) as f64,
        };
        h.set(p, p, level);
        for q in 0..p {
            let fold: f64 = (0..core)
                .map(|i| 2.0 * eri(p, q, i, i) - eri(p, i, i, q))
                .sum();
            let drive = 0.1 * stream.next();
            let value = if pair(p, q) == aa {
                drive
            } else if kind(p) == kind(q) {
                0.0
            } else if driven == Some(pair(p, q)) {
                drive - fold
            } else {
                -fold
            };
            h.set(p, q, value);
            h.set(q, p, value);
        }
    }
    ActiveHamiltonian {
        one_body: h,
        two_body: g,
        core_energy: 0.0,
    }
}

#[test]
fn each_class_in_isolation() {
    let ctx = Ctx::new();
    let layouts = [
        (Class::TwoCoreTwoExternal, 2, 2),
        (Class::CoreTwoExternal, 1, 2),
        (Class::TwoCoreExternal, 2, 1),
        (Class::TwoExternal, 0, 2),
        (Class::TwoCore, 2, 0),
        (Class::CoreExternal, 2, 1),
        (Class::External, 0, 2),
        (Class::Core, 2, 0),
    ];
    for (class, core, external) in layouts {
        let h = isolating_model(class, core, external, 17 + class.index() as u64);
        let space = window(core, 2, SINGLET_PAIR);
        let name = format!("only {}", class.label());
        agree_all(&ctx, &name, &h, &space, SINGLET_PAIR, 0);
    }
}

/// The frame on water in 6-31G takes about six minutes in a debug build — a
/// dense matrix over 1881 kept functions, diagonalised — so its numbers
/// were measured once, both evaluations in one run, and are pinned here:
/// with RHF orbitals `E2 = −0.1398314384` by both, the two differing by
/// `1.9e-16`; with CASSCF(4,4) orbitals `−0.0767168551` by both, and
/// `−0.0780985893` by both with the coupling between label sets left out.
/// The factored evaluation takes an eighth of a second and is run.
#[test]
fn a_split_valence_molecule_with_linear_dependence_among_contracted_functions() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water_atoms(), 0), "6-31G");
    let h = hamiltonian(&ctx, &mol);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector,
    };
    let report =
        caspt2::run_report(&ctx, &reference, &settings(Evaluation::Factored)).expect("factored");
    let c = &report.result;
    close(c.correction, -0.139_831_438_4, 1e-9, "H2O/6-31G CAS(4,4)");
    close(
        c.smallest_denominator.expect("coupled"),
        0.889_729_594_360,
        1e-8,
        "smallest denominator",
    );
    assert!(c.discarded > 0 && c.discarded < c.functions);
    assert_eq!(c.retained, 1881);
    assert!(report.solve.expect("iterations").iterations <= 6);
}

fn settings(evaluation: Evaluation) -> caspt2::Settings {
    caspt2::Settings {
        evaluation,
        ..caspt2::Settings::default()
    }
}

/// The second-order energy with and without the coupling between label
/// sets.
fn with_and_without(
    ctx: &Ctx,
    result: &casscf::CasscfResult,
    evaluation: Evaluation,
) -> (Caspt2Result, caspt2::BlockDiagonal) {
    let reference = Reference::from_casscf(result);
    let full = caspt2::run(ctx, &reference, &settings(evaluation)).expect("caspt2");
    let without =
        caspt2::block_diagonal(ctx, &reference, &settings(evaluation)).expect("block diagonal");
    (full, without)
}

/// The independent check of the coupling term. With the core–active,
/// active–external and core–external blocks of the Fock operator left out
/// of both evaluations they must still agree — that part of the factored
/// evaluation is then a direct solve per label set — and what the coupling
/// adds must be the same in both.
///
/// The three references are those the coupling was first measured on, when
/// it was found to stand between CASPT2 and a factored evaluation: the
/// frame gave `−1.38e-3`, `+3.6e-5` and `+4.0e-4` Eh for the energy without
/// the coupling less the energy with it. LiH is run by both evaluations
/// here. Water is run by the factored one against the frame's numbers,
/// measured once (see above). Nitrogen in a minimal basis with CAS(6,6)
/// was measured once by both, a two-minute debug run, and is not repeated:
/// `−0.0115049595` with and `−0.0111016585` without the coupling by both
/// evaluations, `+4.033e-4` between them.
#[test]
fn the_coupling_between_label_sets_is_measured_alike_by_both_evaluations() {
    let ctx = Ctx::new();
    let pair = Sector { alpha: 1, beta: 1 };
    let mol = molecular(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0),
        "6-31G",
    );
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let result = optimise(&ctx, &mol, &space, pair);
    let (frame, frame_without) = with_and_without(&ctx, &result, Evaluation::Frame);
    let (factored, without) = with_and_without(&ctx, &result, Evaluation::Factored);
    println!(
        "LiH/6-31G CASSCF(2,2): E2 {:.10} (frame {:.10}); without the coupling {:.10} (frame \
         {:.10}); the coupling moves it by {:.3e} (frame {:.3e})",
        factored.correction,
        frame.correction,
        without.correction,
        frame_without.correction,
        without.correction - factored.correction,
        frame_without.correction - frame.correction,
    );
    close(factored.correction, frame.correction, 1e-9, "LiH");
    close(
        without.correction,
        frame_without.correction,
        1e-9,
        "LiH without",
    );
    for class in Class::ALL {
        close(
            without.classes[class.index()],
            frame_without.classes[class.index()],
            1e-9,
            &format!("LiH without, {}", class.label()),
        );
    }
    close(
        without.first_order_norm,
        frame_without.first_order_norm,
        1e-9,
        "LiH without, norm",
    );
    close(
        without.smallest_denominator.expect("coupled"),
        frame_without.smallest_denominator.expect("coupled"),
        1e-8,
        "LiH without, smallest denominator",
    );
    let moved = without.correction - factored.correction;
    close(
        moved,
        frame_without.correction - frame.correction,
        1e-9,
        "LiH",
    );
    assert!((moved - 3.6e-5).abs() < 1e-6, "{moved:e}");

    let mol = molecular(&ctx, &molecule(&water_atoms(), 0), "6-31G");
    let quartet = Sector { alpha: 2, beta: 2 };
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let result = optimise(&ctx, &mol, &space, quartet);
    let (factored, without) = with_and_without(&ctx, &result, Evaluation::Factored);
    let moved = without.correction - factored.correction;
    println!(
        "H2O/6-31G CASSCF(4,4): E2 {:.10}; without the coupling {:.10}; the coupling moves it \
         by {moved:.3e}; smallest denominator {:?} with it and {:?} without",
        factored.correction,
        without.correction,
        factored.smallest_denominator,
        without.smallest_denominator
    );
    // The CASSCF orbitals are converged to a gradient of 1e-8, and the
    // second-order energy follows them to about that.
    close(factored.correction, -0.076_716_855_1, 5e-9, "H2O");
    close(without.correction, -0.078_098_589_3, 5e-9, "H2O without");
    assert!((moved + 1.382e-3).abs() < 1e-6, "{moved:e}");
    // The smallest denominator the first measurement recorded: 1.05 with
    // the coupling, 1.34 without it. The frame's value with it, measured
    // once in a release build, is 1.0502915000; under it the coupled
    // operator has two eigenvalues of other symmetries, 0.570 and 0.657,
    // which the frame leaves out by their coupling and which must not be
    // returned here.
    close(
        factored.smallest_denominator.expect("coupled"),
        1.050_291_500_0,
        1e-7,
        "H2O smallest coupled denominator",
    );
    assert!((without.smallest_denominator.expect("coupled") - 1.34).abs() < 0.01);
}

/// Two half-filled sites with a strong on-site repulsion and one external
/// orbital at `level`: the intruder model of `mrpt_physics.rs`.
fn two_sites_and_a_level(level: f64) -> ActiveHamiltonian {
    let n = 3;
    let mut h = Matrix::square(n);
    let mut g = vec![0.0; n.pow(4)];
    let mut stream = Stream(5);
    h.set(0, 1, -0.1);
    h.set(1, 0, -0.1);
    h.set(2, 2, level);
    for site in 0..2 {
        set_symmetric(&mut g, n, [site, site, site, site], 1.0);
        let coupling = 0.05 + 0.02 * stream.next();
        h.set(2, site, coupling);
        h.set(site, 2, coupling);
        set_symmetric(&mut g, n, [2, site, site, site], 0.03 * stream.next());
    }
    ActiveHamiltonian {
        one_body: h,
        two_body: g,
        core_energy: 0.0,
    }
}

#[test]
fn an_intruder_is_detected_refused_and_shifted_away_as_in_the_frame() {
    let ctx = Ctx::new();
    let space = ActiveSpace {
        core: Vec::new(),
        active: vec![0, 1],
        electrons: 2,
    };
    let run = |h: &ActiveHamiltonian, evaluation: Evaluation, shift: Shift| {
        let reference = Reference {
            hamiltonian: h,
            space: &space,
            sector: SINGLET_PAIR,
        };
        let settings = caspt2::Settings {
            shift,
            evaluation,
            ..caspt2::Settings::default()
        };
        caspt2::run(&ctx, &reference, &settings)
    };

    // Close to the reference: both evaluations report the same small
    // denominator, with the same contribution and class, shifted or not.
    let near = two_sites_and_a_level(0.6);
    for shift in [Shift::None, Shift::Real(0.3), Shift::Imaginary(0.2)] {
        let new = agree(&ctx, "intruder near", &near, &space, SINGLET_PAIR, 0, shift);
        let old = run(&near, Evaluation::Frame, shift).expect("frame");
        let smallest = new.intruder().expect("detected");
        assert!(smallest > 0.0 && smallest < 0.05, "{smallest}");
        close(
            smallest,
            old.intruder().expect("detected"),
            1e-9,
            "intruder",
        );
        assert_eq!(new.small_denominators.len(), 1);
        let (listed, expected) = (new.small_denominators[0], old.small_denominators[0]);
        assert_eq!(listed.value.to_bits(), smallest.to_bits());
        assert_eq!(listed.class, expected.class);
        assert_eq!(listed.class, Class::External);
        close(
            listed.contribution,
            expected.contribution,
            1e-9,
            "contribution",
        );
    }
    assert!(
        run(&near, Evaluation::Factored, Shift::None)
            .expect("defined")
            .reference_weight
            < 0.2
    );

    // Below the reference: no plain energy, by the same refusal; a real
    // shift past it restores the frame's back-corrected energy, one short
    // of it is refused, and an imaginary shift is always defined.
    let crossed = two_sites_and_a_level(0.55);
    for evaluation in [Evaluation::Frame, Evaluation::Factored] {
        for shift in [Shift::None, Shift::Real(0.01)] {
            let error = run(&crossed, evaluation, shift).expect_err("an intruder below");
            assert_eq!(error.code(), "NUMERIC");
            assert!(error.to_string().contains("intruder state"), "{error}");
        }
    }
    for shift in [Shift::Real(0.3), Shift::Imaginary(0.2)] {
        let new = agree(
            &ctx,
            "intruder crossed",
            &crossed,
            &space,
            SINGLET_PAIR,
            0,
            shift,
        );
        assert!(new.smallest_denominator.expect("reported") < 0.0);
    }
}
