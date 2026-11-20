//! The contract of the multireference perturbation entry points: what they
//! refuse, where their ceilings are, cancellation, memory admission,
//! thread-count independence, and the shape of the baseline.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf;
use qemicore_corr::mrpt::{self, Class, Reference, caspt2, nevpt2};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn chain(ctx: &Ctx, count: usize) -> Molecular {
    let atoms: Vec<_> = (0..count)
        .map(|k| ("H", [0.0, 0.0, 1.8 * k as f64]))
        .collect();
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn every_variant() -> nevpt2::Settings {
    nevpt2::Settings {
        partially_contracted: true,
        uncontracted: true,
        ..nevpt2::Settings::default()
    }
}

/// An empty Hamiltonian of the given size: enough for every refusal that is
/// decided by the shape alone.
fn blank(orbitals: usize) -> ActiveHamiltonian {
    ActiveHamiltonian {
        one_body: Matrix::square(orbitals),
        two_body: vec![0.0; orbitals.pow(4)],
        core_energy: 0.0,
    }
}

#[test]
fn malformed_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let mol = chain(&ctx, 4);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let space = window(1, 2, SINGLET_PAIR);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: SINGLET_PAIR,
    };
    let nevpt = |settings: nevpt2::Settings| nevpt2::run(&ctx, &reference, &settings);
    let caspt = |settings: caspt2::Settings| caspt2::run(&ctx, &reference, &settings);

    // More frozen orbitals than core orbitals.
    let error = nevpt(nevpt2::Settings {
        frozen_core: 2,
        ..nevpt2::Settings::default()
    })
    .expect_err("frozen");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("frozen"), "{error}");
    let error = caspt(caspt2::Settings {
        frozen_core: 2,
        ..caspt2::Settings::default()
    })
    .expect_err("frozen");
    assert_eq!(error.code(), "INVALID_INPUT");

    // Thresholds and shifts out of range.
    for threshold in [0.0, 1.0, -1e-8, f64::NAN] {
        let error = nevpt(nevpt2::Settings {
            overlap_threshold: threshold,
            ..every_variant()
        })
        .expect_err("threshold");
        assert_eq!(error.code(), "INVALID_INPUT", "{threshold}");
        let error = caspt(caspt2::Settings {
            overlap_threshold: threshold,
            ..caspt2::Settings::default()
        })
        .expect_err("threshold");
        assert_eq!(error.code(), "INVALID_INPUT", "{threshold}");
    }
    for shift in [0.0, -0.1, f64::INFINITY, f64::NAN] {
        for shift in [caspt2::Shift::Real(shift), caspt2::Shift::Imaginary(shift)] {
            let error = caspt(caspt2::Settings {
                shift,
                ..caspt2::Settings::default()
            })
            .expect_err("shift");
            assert_eq!(error.code(), "INVALID_INPUT", "{shift:?}");
            assert!(error.to_string().contains("shift"), "{error}");
        }
    }

    // A sector that does not hold the declared electrons, an orbital that
    // does not exist, and a Hamiltonian that is not symmetric.
    let wrong_sector = Reference {
        sector: Sector { alpha: 2, beta: 1 },
        ..reference
    };
    let outside = ActiveSpace {
        core: vec![0],
        active: vec![1, 9],
        electrons: 2,
    };
    let wrong_space = Reference {
        space: &outside,
        ..reference
    };
    let mut skewed = h.clone();
    skewed.one_body.set(0, 1, h.one_body.get(0, 1) + 0.1);
    let wrong_integrals = Reference {
        hamiltonian: &skewed,
        ..reference
    };
    for bad in [wrong_sector, wrong_space, wrong_integrals] {
        let error = nevpt2::run(&ctx, &bad, &nevpt2::Settings::default()).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
        let error = caspt2::run(&ctx, &bad, &caspt2::Settings::default()).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_ceilings_are_enforced_from_the_shape_alone() {
    let ctx = Ctx::new();
    let triple = Sector { alpha: 3, beta: 3 };

    // CASPT2: more internally contracted functions than the dense matrix holds.
    let space = window(4, 6, triple);
    let large = blank(28);
    let reference = Reference {
        hamiltonian: &large,
        space: &space,
        sector: triple,
    };
    // That matrix is the frame's; the factored evaluation has none
    // (`mrpt_caspt2_factored_contract.rs`).
    let caspt2_in_frame = caspt2::Settings {
        evaluation: caspt2::Evaluation::Frame,
        ..caspt2::Settings::default()
    };
    let error = caspt2::run(&ctx, &reference, &caspt2_in_frame).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("internally contracted functions"),
        "{error}"
    );
    assert!(caspt2::workspace_bytes(28, &space, triple, &caspt2_in_frame).is_err());
    // NEVPT2 has no such matrix and admits the same shape.
    assert!(nevpt2::workspace_bytes(28, &space, triple, &nevpt2::Settings::default()).is_ok());

    // The first-order space itself, where it is stored: in the frame. The
    // factored evaluation, the default, never forms it and admits the shape
    // (`mrpt_factored_contract.rs`).
    let in_frame = nevpt2::Settings {
        evaluation: nevpt2::Evaluation::Frame,
        ..nevpt2::Settings::default()
    };
    let space = window(10, 6, triple);
    let error = nevpt2::workspace_bytes(32, &space, triple, &in_frame).expect_err("support");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("first-order space"), "{error}");
    assert!(nevpt2::workspace_bytes(32, &space, triple, &nevpt2::Settings::default()).is_ok());
    let huge = blank(32);
    let reference = Reference {
        hamiltonian: &huge,
        space: &space,
        sector: triple,
    };
    let error = nevpt2::run(&ctx, &reference, &in_frame).expect_err("support");
    assert_eq!(error.code(), "UNSUPPORTED");

    // A perturber sector over the dense determinant ceiling: (3,3) in eight
    // orbitals fits, (4,4) — two core electrons promoted — does not.
    let space = window(1, 8, triple);
    let error = nevpt2::workspace_bytes(10, &space, triple, &nevpt2::Settings::default())
        .expect_err("sector");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("perturber sector"), "{error}");
    // Without a core there is nothing to promote and the shape is admitted.
    assert!(
        nevpt2::workspace_bytes(
            10,
            &window(0, 8, triple),
            triple,
            &nevpt2::Settings::default()
        )
        .is_ok()
    );

    // More orbitals than a determinant word holds: refused by the frame,
    // for either theory.
    let space = window(1, 2, SINGLET_PAIR);
    let error = nevpt2::workspace_bytes(33, &space, SINGLET_PAIR, &in_frame).expect_err("orbitals");
    assert_eq!(error.code(), "INVALID_INPUT");
    let error =
        caspt2::workspace_bytes(33, &space, SINGLET_PAIR, &caspt2_in_frame).expect_err("orbitals");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_and_memory_admission_are_honoured() {
    let mol = chain(&Ctx::new(), 6);
    let quiet = Ctx::new();
    let h = orbital_hamiltonian(&quiet, &mol.core, &mol.eri, &mol.coefficients);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(1, 4, sector);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector,
    };

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = nevpt2::run(&cancelled, &reference, &every_variant()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    let error =
        caspt2::run(&cancelled, &reference, &caspt2::Settings::default()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);

    let need = nevpt2::workspace_bytes(6, &space, sector, &every_variant()).expect("workspace");
    let starved = Ctx::new().with_memory_limit(need - 1);
    let error = nevpt2::run(&starved, &reference, &every_variant()).expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(need);
    nevpt2::run(&exact, &reference, &every_variant()).expect("fits the stated workspace");
    assert_eq!(exact.memory().used(), 0);

    let settings = caspt2::Settings::default();
    let need = caspt2::workspace_bytes(6, &space, sector, &settings).expect("workspace");
    let starved = Ctx::new().with_memory_limit(need - 1);
    let error = caspt2::run(&starved, &reference, &settings).expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(need);
    caspt2::run(&exact, &reference, &settings).expect("fits the stated workspace");
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = chain(&ctx, 6);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(1, 4, sector);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let reference = Reference {
                    hamiltonian: &h,
                    space: &space,
                    sector,
                };
                let n = nevpt2::run(&ctx, &reference, &every_variant()).expect("nevpt2");
                let c = caspt2::run(
                    &ctx,
                    &reference,
                    &caspt2::Settings {
                        shift: caspt2::Shift::Imaginary(0.1),
                        ..caspt2::Settings::default()
                    },
                )
                .expect("caspt2");
                let mut bits = Vec::new();
                for variant in [
                    &n.strongly_contracted,
                    n.partially_contracted.as_ref().expect("pc"),
                    n.uncontracted.as_ref().expect("uc"),
                ] {
                    bits.push(variant.correction.to_bits());
                    bits.push(variant.first_order_norm.to_bits());
                    bits.push(variant.smallest_denominator.expect("gap").to_bits());
                    bits.extend(variant.classes.iter().map(|e| e.to_bits()));
                }
                bits.push(c.correction.to_bits());
                bits.push(c.first_order_norm.to_bits());
                bits.push(c.smallest_denominator.expect("gap").to_bits());
                bits.extend(c.classes.iter().map(|e| e.to_bits()));
                (bits, n.discarded_functions, c.retained)
            })
    };
    let one = on(1);
    assert!(one.2 > 50);
    for threads in [2, 8] {
        assert_eq!(on(threads), one, "{threads} threads");
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one baseline, inspected field by field"
)]
fn the_baseline_lists_each_theory_beside_casscf_with_its_budget() {
    let ctx = Ctx::new();
    let mol = chain(&ctx, 4);
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 4,
        nuclear_repulsion: mol.nuclear,
    };
    let settings = casscf::Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..casscf::Settings::default()
    };
    let casscf = casscf::run(&ctx, &reference, &space, SINGLET_PAIR, settings).expect("casscf");

    // The default is the parameter-free theory alone.
    let default = mrpt::run(&ctx, &casscf, &mrpt::Settings::default()).expect("baseline");
    let names: Vec<_> = default.entries.iter().map(|e| e.method.as_str()).collect();
    assert_eq!(names, ["CASSCF", "SC-NEVPT2"]);
    assert!(default.caspt2.is_none());

    let all = mrpt::Settings {
        nevpt2: Some(every_variant()),
        caspt2: Some(caspt2::Settings {
            shift: caspt2::Shift::Real(0.25),
            ..caspt2::Settings::default()
        }),
    };
    let baseline = mrpt::run(&ctx, &casscf, &all).expect("baseline");
    let names: Vec<_> = baseline.entries.iter().map(|e| e.method.as_str()).collect();
    assert_eq!(
        names,
        [
            "CASSCF",
            "SC-NEVPT2",
            "PC-NEVPT2",
            "uncontracted NEVPT2",
            "CASPT2 (real shift 0.25)"
        ]
    );
    assert_eq!(
        baseline.energy_nuclear.to_bits(),
        casscf.energy_nuclear.to_bits()
    );
    let n = baseline.nevpt2.as_ref().expect("nevpt2");
    let c = baseline.caspt2.as_ref().expect("caspt2");
    assert!((n.reference_energy - casscf.energy_electronic).abs() < 1e-9);
    assert_eq!(c.shift, caspt2::Shift::Real(0.25));
    assert_eq!(c.ipea_shift.to_bits(), 0.0_f64.to_bits());
    assert!((c.overlap_threshold - mrpt::OVERLAP_THRESHOLD).abs() < f64::EPSILON);
    assert_eq!(c.functions, c.retained + c.discarded);

    let casscf_entry = &baseline.entries[0];
    assert_eq!(
        casscf_entry.energy_total.to_bits(),
        casscf.energy_total.to_bits()
    );
    assert_eq!(casscf_entry.correction.to_bits(), 0.0_f64.to_bits());
    assert!(
        !casscf_entry.budget.omitted.is_empty(),
        "CASSCF omits dynamic correlation"
    );
    for entry in &baseline.entries[1..] {
        assert!(entry.correction < 0.0);
        assert!(
            (entry.energy_total - (casscf.energy_total + entry.correction)).abs() < 1e-9,
            "{}",
            entry.method
        );
        // The theory's own heuristic first, then the CASSCF convergence.
        let method = &entry.budget.terms[0];
        assert_eq!(method.kind, TermKind::Method);
        assert_eq!(method.basis, ConfidenceBasis::Heuristic);
        let expected = mrpt::METHOD_ERROR_FRACTION * entry.correction.abs();
        assert!((method.plus - expected).abs() < 1e-15 && (method.minus - expected).abs() < 1e-15);
        assert!(
            method
                .source
                .as_deref()
                .expect("source")
                .contains("uncalibrated")
        );
        assert!(
            entry
                .budget
                .terms
                .iter()
                .any(|term| term.kind == TermKind::Numeric)
        );
        assert!(entry.budget.omitted.is_empty());
        let (minus, plus) = entry.budget.total();
        assert!(minus.is_finite() && plus >= expected);
    }
    // The per-class energies add up, class by class in the documented order.
    let sum: f64 = Class::ALL
        .iter()
        .map(|class| n.strongly_contracted.classes[class.index()])
        .sum();
    assert!((sum - n.strongly_contracted.correction).abs() < 1e-14);
    assert!((c.classes.iter().sum::<f64>() - c.correction).abs() < 1e-13);
    assert_eq!(Class::from_counts(1, 2), Some(Class::CoreTwoExternal));
    assert_eq!(Class::from_counts(3, 0), None);
    assert_eq!(Class::CoreTwoExternal.label(), "V(-1)_i,ab");

    // A result that is not the state the orbitals belong to is refused.
    let mut other = casscf.clone();
    other.energy_electronic += 1e-4;
    let error = mrpt::run(&ctx, &other, &mrpt::Settings::default()).expect_err("another state");
    assert_eq!(error.code(), "NUMERIC");
    assert!(
        error.to_string().contains("not the CASSCF energy"),
        "{error}"
    );
}
