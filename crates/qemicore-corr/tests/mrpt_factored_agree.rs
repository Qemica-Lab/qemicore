//! The factored evaluation of NEVPT2 against the determinant frame.
//!
//! The frame writes every function of the first-order space as a vector
//! over determinants of all orbitals and is validated in `mrpt_exact.rs`
//! against an independent dense implementation. The factored evaluation
//! never forms such a vector: it combines integrals carrying the core and
//! external labels with operator strings applied to the reference in the
//! active space. The two share the reference solver and the semicanonical
//! rotation and nothing after it, so their agreement on every case the
//! frame is validated on — total, class by class, smallest denominator,
//! reference weight and the counts beside them — is the test of the
//! factored working equations.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::{Stream, orbital_hamiltonian, set_symmetric};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf;
use qemicore_corr::mrpt::nevpt2::{self, Evaluation, Nevpt2Result, Variant};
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

/// Where the two evaluations are compared less tightly than the energies.
#[derive(Clone, Copy)]
struct Loose {
    /// Tolerance on the smallest denominator.
    denominator: f64,
    /// Whether the number of nonzero perturbers is compared.
    perturbers: bool,
}

const TIGHT: Loose = Loose {
    denominator: 1e-9,
    perturbers: true,
};

fn same_variant(new: &Variant, old: &Variant, tolerance: f64, denominator: f64, what: &str) {
    close(new.correction, old.correction, tolerance, what);
    close(new.total, old.total, tolerance, what);
    for class in Class::ALL {
        close(
            new.classes[class.index()],
            old.classes[class.index()],
            tolerance,
            &format!("{what} {}", class.label()),
        );
    }
    close(
        new.first_order_norm,
        old.first_order_norm,
        tolerance,
        &format!("{what} first-order norm"),
    );
    close(
        new.reference_weight,
        old.reference_weight,
        tolerance,
        &format!("{what} reference weight"),
    );
    match (new.smallest_denominator, old.smallest_denominator) {
        (Some(new), Some(old)) => close(
            new,
            old,
            denominator,
            &format!("{what} smallest denominator"),
        ),
        (None, None) => {}
        other => panic!("{what}: smallest denominators {other:?}"),
    }
}

/// Run both evaluations with every contraction and assert that they agree:
/// strongly contracted and uncontracted to 1e-10, partially contracted to
/// 1e-9.
fn agree(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
) -> Nevpt2Result {
    agree_within(ctx, name, h, space, sector, frozen, TIGHT)
}

fn agree_within(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    loose: Loose,
) -> Nevpt2Result {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let settings = |evaluation| nevpt2::Settings {
        frozen_core: frozen,
        partially_contracted: true,
        uncontracted: true,
        evaluation,
        ..nevpt2::Settings::default()
    };
    let old = nevpt2::run(ctx, &reference, &settings(Evaluation::Frame)).expect("frame");
    let new = nevpt2::run(ctx, &reference, &settings(Evaluation::Factored)).expect("factored");
    close(new.reference_energy, old.reference_energy, 1e-11, name);
    same_variant(
        &new.strongly_contracted,
        &old.strongly_contracted,
        1e-10,
        loose.denominator,
        &format!("{name} SC"),
    );
    same_variant(
        new.uncontracted.as_ref().expect("uc"),
        old.uncontracted.as_ref().expect("uc"),
        1e-10,
        loose.denominator,
        &format!("{name} UC"),
    );
    same_variant(
        new.partially_contracted.as_ref().expect("pc"),
        old.partially_contracted.as_ref().expect("pc"),
        1e-9,
        loose.denominator,
        &format!("{name} PC"),
    );
    if loose.perturbers {
        assert_eq!(new.perturbers, old.perturbers, "{name}: perturbers");
    }
    assert_eq!(new.support, old.support, "{name}: support");
    assert_eq!(
        (new.contracted_functions, new.discarded_functions),
        (old.contracted_functions, old.discarded_functions),
        "{name}: contracted functions"
    );
    assert_eq!(new.frozen_core, old.frozen_core);
    assert!(new.reference_residual_norm < 1e-9, "{name}: residual");
    // The same semicanonical orbitals, to the bit: where a Fock block is
    // degenerate that is what makes the strongly contracted energies equal.
    assert_eq!(
        new.rotation
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        old.rotation
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "{name}: rotation"
    );
    println!(
        "{name}: SC {:.10} PC {:.10} UC {:.10}; max |SC difference| {:.1e}",
        new.strongly_contracted.correction,
        new.partially_contracted.as_ref().expect("pc").correction,
        new.uncontracted.as_ref().expect("uc").correction,
        (new.strongly_contracted.correction - old.strongly_contracted.correction).abs()
    );
    new
}

#[test]
fn small_molecules_singlet_triplet_and_frozen_core() {
    let ctx = Ctx::new();
    let h4 = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h4);
    agree(
        &ctx,
        "H4 CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    let triplet = Sector { alpha: 2, beta: 0 };
    agree(&ctx, "H4 triplet", &h, &window(1, 2, triplet), triplet, 0);
    let down = Sector { alpha: 0, beta: 2 };
    agree(
        &ctx,
        "H4 triplet, M_S = -1",
        &h,
        &window(1, 2, down),
        down,
        0,
    );
    // Every orbital active: nothing to correct, in either evaluation.
    let all = Sector { alpha: 2, beta: 2 };
    let n = agree(&ctx, "H4 all active", &h, &window(0, 4, all), all, 0);
    assert_eq!(
        n.strongly_contracted.correction.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(n.support, 0);

    // LiH has a degenerate pair of external orbitals.
    let lih = molecular(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0),
        "STO-3G",
    );
    let h = hamiltonian(&ctx, &lih);
    agree(
        &ctx,
        "LiH CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    agree(
        &ctx,
        "LiH CAS(2,2) frozen 1s",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        1,
    );
    agree(
        &ctx,
        "LiH CAS(2,3)",
        &h,
        &window(1, 3, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    // No active orbital: both are MP2.
    let closed = Sector { alpha: 0, beta: 0 };
    for frozen in [0, 1] {
        agree(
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
    agree(&ctx, "H2O CAS(4,3)", &h, &window(3, 3, quartet), quartet, 0);
    agree(
        &ctx,
        "H2O CAS(4,3) frozen 1s",
        &h,
        &window(3, 3, quartet),
        quartet,
        1,
    );
    let closed = Sector { alpha: 0, beta: 0 };
    agree(
        &ctx,
        "H2O no active",
        &h,
        &window(water.occupied, 0, closed),
        closed,
        1,
    );

    let h6 = molecular(&ctx, &molecule(&chain(6, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h6);
    let n = agree(&ctx, "H6 CAS(4,4)", &h, &window(1, 4, quartet), quartet, 0);
    assert!(n.strongly_contracted.classes.iter().all(|&e| e < 0.0));
    agree(
        &ctx,
        "H6 CAS(2,2)",
        &h,
        &window(2, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
    );
    // Odd numbers of active electrons, with either spin in the majority,
    // and a high-spin quartet.
    for sector in [
        Sector { alpha: 2, beta: 1 },
        Sector { alpha: 1, beta: 2 },
        Sector { alpha: 3, beta: 0 },
    ] {
        let name = format!("H6 CAS(3,3) ({}, {})", sector.alpha, sector.beta);
        agree(&ctx, &name, &h, &window(1, 3, sector), sector, 0);
    }
    // Orbitals that are not canonical inside the core and external spaces,
    // and core, active and external columns interleaved.
    let turned = rotated(&rotated(&h6.coefficients, 0, 1, 0.61), 4, 5, -0.27);
    let h = orbital_hamiltonian(&ctx, &h6.core, &h6.eri, &turned);
    let space = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3],
        electrons: 2,
    };
    agree(
        &ctx,
        "H6 rotated core and external",
        &h,
        &space,
        SINGLET_PAIR,
        0,
    );
    agree(&ctx, "H6 rotated, one frozen", &h, &space, SINGLET_PAIR, 1);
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
    agree(&ctx, "H6 shuffled columns", &h, &space, SINGLET_PAIR, 0);
}

#[test]
fn a_split_valence_molecule_with_linear_dependence_among_contracted_functions() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water_atoms(), 0), "6-31G");
    let h = hamiltonian(&ctx, &mol);
    let sector = Sector { alpha: 2, beta: 2 };
    let n = agree(
        &ctx,
        "H2O/6-31G CAS(4,4)",
        &h,
        &window(3, 4, sector),
        sector,
        0,
    );
    assert!(n.discarded_functions > 0 && n.discarded_functions < n.contracted_functions);
    agree(
        &ctx,
        "H2O/6-31G CAS(4,4) frozen 1s",
        &h,
        &window(3, 4, sector),
        sector,
        1,
    );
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
    // In optimised orbitals the one-electron classes are driven by the
    // residual of the generalised Brillouin condition alone: perturbers of
    // squared norm near 1e-18, formed by cancellation among terms of order
    // 0.1. Their energies are far below any tolerance, but when one of them
    // carries the smallest denominator its direction — and so its Dyall
    // energy — is defined to about 1e-8 only, in either evaluation.
    let converged = Loose {
        denominator: 1e-6,
        perturbers: true,
    };
    let agree = |name: &str, result: &casscf::CasscfResult| {
        agree_within(
            &ctx,
            name,
            &result.orbital_hamiltonian,
            &result.space,
            result.sector,
            0,
            converged,
        )
    };
    // Water with both bonds at one and two times equilibrium, CAS(4,4) with
    // a core that is not the lowest orbitals.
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
        let name = format!("H2O CASSCF(4,4) at {factor} Re");
        agree(&name, &result);
    }
    for spacing in [1.8, 3.0] {
        let mol = molecular(&ctx, &molecule(&chain(6, spacing), 0), "STO-3G");
        let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
        let result = optimise(&ctx, &mol, &space, quartet);
        let name = format!("H6 CASSCF(4,4) spacing {spacing}");
        agree(&name, &result);
    }
    let mol = molecular(&ctx, &molecule(&chain(4, 2.0), 0), "STO-3G");
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    for sector in [SINGLET_PAIR, Sector { alpha: 2, beta: 0 }] {
        let result = optimise(&ctx, &mol, &space, sector);
        let name = format!("H4 CASSCF(2,2) ({}, {})", sector.alpha, sector.beta);
        agree(&name, &result);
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
fn each_class_in_isolation_and_a_model_with_no_core() {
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
        // The couplings switched off are zero up to the roundoff of the
        // model's own cancellations, which the two evaluations sum in
        // different orders: a perturber one finds exactly zero the other may
        // find at 1e-34, so the count of nonzero perturbers is not compared.
        let exact_zeros = Loose {
            perturbers: false,
            ..TIGHT
        };
        let n = agree_within(&ctx, &name, &h, &space, SINGLET_PAIR, 0, exact_zeros);
        for variant in [
            &n.strongly_contracted,
            n.partially_contracted.as_ref().expect("pc"),
            n.uncontracted.as_ref().expect("uc"),
        ] {
            assert!(
                variant.correction < -1e-5,
                "{name}: the class is switched on"
            );
            for other in Class::ALL {
                let expected = if other == class {
                    variant.correction
                } else {
                    0.0
                };
                assert!(
                    (variant.classes[other.index()] - expected).abs() < 1e-13,
                    "{name} {}",
                    other.label()
                );
            }
        }
    }

    // Two half-filled sites and one external level: no core at all.
    let n = 3;
    let mut h = Matrix::square(n);
    let mut g = vec![0.0; n.pow(4)];
    let mut stream = Stream(5);
    h.set(0, 1, -0.1);
    h.set(1, 0, -0.1);
    h.set(2, 2, 0.6);
    for site in 0..2 {
        set_symmetric(&mut g, n, [site, site, site, site], 1.0);
        let coupling = 0.05 + 0.02 * stream.next();
        h.set(2, site, coupling);
        h.set(site, 2, coupling);
        set_symmetric(&mut g, n, [2, site, site, site], 0.03 * stream.next());
    }
    let model = ActiveHamiltonian {
        one_body: h,
        two_body: g,
        core_energy: 0.0,
    };
    let space = ActiveSpace {
        core: Vec::new(),
        active: vec![0, 1],
        electrons: 2,
    };
    agree(
        &ctx,
        "two sites and a level",
        &model,
        &space,
        SINGLET_PAIR,
        0,
    );
}
