//! The contract of the factored NEVPT2 evaluation: what it refuses, where
//! its ceilings are and where they are not, memory admission, cancellation
//! and determinism.
//!
//! The ceiling under test is the point of the evaluation: the frame is
//! bounded by the 32 orbitals of a determinant word and by its first-order
//! support, the factored evaluation by the memory of the integrals it
//! keeps. The formula that memory follows is asserted, not just described.

mod cc_support;
mod mrpt_support;

use std::sync::{Arc, Mutex};

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::{Stream, orbital_hamiltonian, set_symmetric};
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::mrpt::nevpt2::{self, Evaluation, Nevpt2Result};
use qemicore_corr::mrpt::{self, Reference};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };
const TRIPLE: Sector = Sector { alpha: 3, beta: 3 };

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

fn factored() -> nevpt2::Settings {
    nevpt2::Settings {
        evaluation: Evaluation::Factored,
        ..nevpt2::Settings::default()
    }
}

fn every_variant() -> nevpt2::Settings {
    nevpt2::Settings {
        partially_contracted: true,
        uncontracted: true,
        ..factored()
    }
}

fn in_frame() -> nevpt2::Settings {
    nevpt2::Settings {
        evaluation: Evaluation::Frame,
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
fn the_default_evaluation_is_the_factored_one() {
    assert_eq!(nevpt2::Settings::default().evaluation, Evaluation::Factored);
    assert_eq!(Evaluation::default(), Evaluation::Factored);
    assert_eq!(mrpt::FRAME_ORBITALS, 32);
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
    let error = nevpt2::run(
        &ctx,
        &reference,
        &nevpt2::Settings {
            frozen_core: 2,
            ..factored()
        },
    )
    .expect_err("frozen");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("frozen"), "{error}");
    for threshold in [0.0, 1.0, -1e-8, f64::NAN] {
        let settings = nevpt2::Settings {
            overlap_threshold: threshold,
            ..every_variant()
        };
        let error = nevpt2::run(&ctx, &reference, &settings).expect_err("threshold");
        assert_eq!(error.code(), "INVALID_INPUT", "{threshold}");
        assert!(nevpt2::workspace_bytes(4, &space, SINGLET_PAIR, &settings).is_err());
    }

    // A sector that does not hold the declared electrons; an orbital that
    // does not exist; lists that overlap or are out of order; integrals
    // that are not symmetric or of the wrong size.
    let wrong_sector = Reference {
        sector: Sector { alpha: 2, beta: 1 },
        ..reference
    };
    let spaces = [
        ActiveSpace {
            core: vec![0],
            active: vec![1, 9],
            electrons: 2,
        },
        ActiveSpace {
            core: vec![1],
            active: vec![1, 2],
            electrons: 2,
        },
        ActiveSpace {
            core: vec![0],
            active: vec![2, 1],
            electrons: 2,
        },
    ];
    let mut skewed = h.clone();
    skewed.one_body.set(0, 1, h.one_body.get(0, 1) + 0.1);
    let mut twisted = h.clone();
    twisted.two_body[1] += 1e-3;
    let mut short = h.clone();
    short.two_body.pop();
    let mut bad = vec![wrong_sector];
    bad.extend(spaces.iter().map(|space| Reference { space, ..reference }));
    bad.extend([&skewed, &twisted, &short].map(|hamiltonian| Reference {
        hamiltonian,
        ..reference
    }));
    for (at, bad) in bad.iter().enumerate() {
        let error = nevpt2::run(&ctx, bad, &every_variant()).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT", "case {at}: {error}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_active_space_keeps_its_ceiling_and_the_orbital_count_has_none() {
    let ctx = Ctx::new();
    // The frame: 32 orbitals, and the first-order support.
    let small = window(1, 2, SINGLET_PAIR);
    let error = nevpt2::workspace_bytes(33, &small, SINGLET_PAIR, &in_frame()).expect_err("word");
    assert_eq!(error.code(), "INVALID_INPUT");
    let wide = window(10, 6, TRIPLE);
    let error = nevpt2::workspace_bytes(32, &wide, TRIPLE, &in_frame()).expect_err("support");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("first-order space"), "{error}");
    // The factored evaluation admits both shapes, and far larger ones.
    for (orbitals, space, sector) in [
        (33, &small, SINGLET_PAIR),
        (32, &wide, TRIPLE),
        (128, &wide, TRIPLE),
        (1000, &wide, TRIPLE),
    ] {
        let bytes = nevpt2::workspace_bytes(orbitals, space, sector, &every_variant());
        assert!(bytes.is_ok(), "{orbitals} orbitals: {bytes:?}");
    }
    // And runs one: 40 orbitals of nothing have no correlation energy.
    let empty = blank(40);
    let reference = Reference {
        hamiltonian: &empty,
        space: &wide,
        sector: TRIPLE,
    };
    let n = nevpt2::run(&ctx, &reference, &factored()).expect("forty orbitals");
    assert_eq!(
        n.strongly_contracted.correction.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(n.perturbers, 0);
    assert!(n.support > mrpt::MAX_SUPPORT);
    assert!(nevpt2::run(&ctx, &reference, &in_frame()).is_err());

    // The active space is bounded as before. A perturber sector over the
    // dense determinant ceiling: (3,3) in eight orbitals fits, (4,4) — two
    // core electrons promoted — does not.
    let space = window(1, 8, TRIPLE);
    let error = nevpt2::workspace_bytes(10, &space, TRIPLE, &factored()).expect_err("sector");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("perturber sector"), "{error}");
    assert!(
        error
            .to_string()
            .contains(&casci::MAX_DETERMINANTS.to_string())
    );
    let reference = Reference {
        hamiltonian: &blank(10),
        space: &space,
        sector: TRIPLE,
    };
    let error = nevpt2::run(&ctx, &reference, &factored()).expect_err("sector");
    assert_eq!(error.code(), "UNSUPPORTED");
    // Frozen, that core orbital promotes nothing; and without a core there
    // is nothing to promote.
    let frozen = nevpt2::Settings {
        frozen_core: 1,
        ..factored()
    };
    assert!(nevpt2::workspace_bytes(10, &space, TRIPLE, &frozen).is_ok());
    assert!(nevpt2::workspace_bytes(10, &window(0, 8, TRIPLE), TRIPLE, &factored()).is_ok());
    // A reference sector over the ceiling.
    let quadruple = Sector { alpha: 4, beta: 4 };
    let error = nevpt2::workspace_bytes(12, &window(0, 9, quadruple), quadruple, &factored())
        .expect_err("reference");
    assert_eq!(error.code(), "INVALID_INPUT");
    // A size whose byte count does not fit 64 bits is refused, not wrapped.
    let error = nevpt2::workspace_bytes(1 << 40, &wide, TRIPLE, &factored()).expect_err("overflow");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("overflows"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_admission_follows_the_retained_integrals() {
    // Strongly contracted only, so that nothing else in the admission
    // depends on the number of external orbitals: with c correlated core,
    // m active and v external orbitals the retained two-electron array is
    // 8 (m+v)^2 (c+m)^2 bytes, held twice while it is rotated, beside eight
    // n x n matrices.
    let (core, frozen, active) = (10, 2, 6);
    let space = window(core, active, TRIPLE);
    let settings = nevpt2::Settings {
        frozen_core: frozen,
        ..factored()
    };
    let bytes = |orbitals: usize| {
        nevpt2::workspace_bytes(orbitals, &space, TRIPLE, &settings).expect("admitted")
    };
    let formula = |orbitals: usize| {
        let particles = (orbitals - core) as u64;
        let holes = (core - frozen + active) as u64;
        16 * particles.pow(2) * holes.pow(2) + 64 * (orbitals as u64).pow(2)
    };
    for (lower, upper) in [(100, 200), (200, 400), (128, 129)] {
        assert_eq!(
            bytes(upper) - bytes(lower),
            formula(upper) - formula(lower),
            "{lower} to {upper} orbitals"
        );
    }
    println!(
        "CAS(6,6), 8 correlated core orbitals, strongly contracted: {} MiB at 128 orbitals, {} \
         MiB at 400",
        bytes(128) >> 20,
        bytes(400) >> 20
    );

    // The ceiling on the total number of orbitals is whatever that
    // admission allows: the last count that fits.
    for budget in [64_u64 << 20, 1 << 30, 16 << 30] {
        let ceiling = nevpt2::orbital_ceiling(budget, &space, TRIPLE, &settings).expect("fits");
        assert!(bytes(ceiling) <= budget && bytes(ceiling + 1) > budget);
        println!(
            "within {} MiB the ceiling is {ceiling} orbitals",
            budget >> 20
        );
        assert!(ceiling > mrpt::FRAME_ORBITALS);
    }
    let every = nevpt2::Settings {
        frozen_core: frozen,
        ..every_variant()
    };
    let all = nevpt2::orbital_ceiling(1 << 30, &space, TRIPLE, &every).expect("fits");
    let strong = nevpt2::orbital_ceiling(1 << 30, &space, TRIPLE, &settings).expect("fits");
    assert!(all <= strong && all > mrpt::FRAME_ORBITALS);
    // The frame's ceiling is its word, whatever the memory.
    let framed = nevpt2::Settings {
        frozen_core: frozen,
        ..in_frame()
    };
    let small = window(1, 2, SINGLET_PAIR);
    assert_eq!(
        nevpt2::orbital_ceiling(u64::MAX, &small, SINGLET_PAIR, &in_frame()).expect("fits"),
        mrpt::FRAME_ORBITALS
    );
    let word = nevpt2::orbital_ceiling(1 << 30, &space, TRIPLE, &framed).expect("fits");
    assert!(word <= mrpt::FRAME_ORBITALS && word < strong, "{word}");
    // A budget the smallest problem does not fit.
    let error = nevpt2::orbital_ceiling(1 << 10, &space, TRIPLE, &settings).expect_err("small");
    assert_eq!(error.code(), "MEM_EXCEEDED");
}

#[test]
fn memory_is_admitted_at_exactly_the_stated_workspace() {
    let quiet = Ctx::new();
    let mol = chain(&quiet, 6);
    let h = orbital_hamiltonian(&quiet, &mol.core, &mol.eri, &mol.coefficients);
    let cases = [
        (Sector { alpha: 2, beta: 2 }, 1, 4, every_variant()),
        (Sector { alpha: 2, beta: 2 }, 1, 4, factored()),
        // Sectors large enough for the retained arrays to be charged.
        (TRIPLE, 0, 6, factored()),
    ];
    for (sector, core, active, settings) in cases {
        let space = window(core, active, sector);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector,
        };
        let need = nevpt2::workspace_bytes(6, &space, sector, &settings).expect("workspace");
        let starved = Ctx::new().with_memory_limit(need - 1);
        let error = nevpt2::run(&starved, &reference, &settings).expect_err("one byte short");
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(starved.memory().used(), 0);
        let exact = Ctx::new().with_memory_limit(need);
        nevpt2::run(&exact, &reference, &settings).expect("fits the stated workspace");
        assert_eq!(exact.memory().used(), 0);
    }
    // Eight hydrogens with six active orbitals: sector matrices of 400
    // determinants, charged against the budget while they live.
    let mol = chain(&quiet, 8);
    let h = orbital_hamiltonian(&quiet, &mol.core, &mol.eri, &mol.coefficients);
    let space = window(1, 6, TRIPLE);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: TRIPLE,
    };
    let need = nevpt2::workspace_bytes(8, &space, TRIPLE, &factored()).expect("workspace");
    assert!(need > 8 << 20, "{need}");
    let starved = Ctx::new().with_memory_limit(need - 1);
    let error = nevpt2::run(&starved, &reference, &factored()).expect_err("one byte short");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(need);
    let n = nevpt2::run(&exact, &reference, &factored()).expect("fits the stated workspace");
    assert!(n.strongly_contracted.classes.iter().all(|&e| e < 0.0));
    assert_eq!(exact.memory().used(), 0);
}

/// A progress sink that records the stages of the evaluation and cancels
/// the run when it sees stage `at`.
struct CancelAt {
    ctx: Ctx,
    at: u64,
    seen: Mutex<Vec<u64>>,
}

impl ProgressSink for CancelAt {
    fn emit(&self, progress: &Progress) {
        if let Some(stage) = progress.iteration
            && progress.stage.ends_with("corr/mrpt/nevpt2")
        {
            self.seen.lock().expect("lock").push(stage);
            if stage == self.at {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn cancellation_stops_the_run_before_and_between_its_stages() {
    let quiet = Ctx::new();
    let mol = chain(&quiet, 6);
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
    assert!(error.to_string().contains("corr/mrpt/nevpt2"), "{error}");
    assert_eq!(cancelled.memory().used(), 0);

    // Cancelled from outside while running: the sink pulls the token when
    // stage `at` is reported and no later stage is.
    for at in 1..=4 {
        let base = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: base.clone(),
            at,
            seen: Mutex::new(Vec::new()),
        });
        let ctx = base.with_progress(sink.clone());
        let error = nevpt2::run(&ctx, &reference, &every_variant()).expect_err("mid-run");
        assert_eq!(error.code(), "CANCELLED", "stage {at}");
        let expected: Vec<u64> = (1..=at).collect();
        assert_eq!(*sink.seen.lock().expect("lock"), expected);
        assert_eq!(ctx.memory().used(), 0);
    }
    // Left alone it reports all five and returns.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        at: u64::MAX,
        seen: Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    nevpt2::run(&ctx, &reference, &every_variant()).expect("uncancelled");
    assert_eq!(*sink.seen.lock().expect("lock"), [1, 2, 3, 4, 5]);
}

fn bits(n: &Nevpt2Result) -> Vec<u64> {
    let mut bits = vec![
        n.reference_energy.to_bits(),
        n.reference_residual_norm.to_bits(),
        n.perturbers as u64,
        n.support as u64,
        n.contracted_functions as u64,
        n.discarded_functions as u64,
    ];
    for variant in [
        &n.strongly_contracted,
        n.partially_contracted.as_ref().expect("pc"),
        n.uncontracted.as_ref().expect("uc"),
    ] {
        bits.push(variant.correction.to_bits());
        bits.push(variant.total.to_bits());
        bits.push(variant.first_order_norm.to_bits());
        bits.push(variant.reference_weight.to_bits());
        bits.push(variant.smallest_denominator.expect("gap").to_bits());
        bits.extend(variant.classes.iter().map(|e| e.to_bits()));
    }
    bits.extend(n.rotation.as_slice().iter().map(|x| x.to_bits()));
    bits
}

#[test]
fn results_are_the_same_bits_every_time_and_on_any_number_of_threads() {
    let ctx = Ctx::new();
    let mol = chain(&ctx, 6);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(1, 4, sector);
    let run = || {
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector,
        };
        bits(&nevpt2::run(&ctx, &reference, &every_variant()).expect("nevpt2"))
    };
    let first = run();
    assert_eq!(run(), first, "a second run");
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        assert_eq!(pool.install(run), first, "{threads} threads");
    }
}

#[test]
fn a_perturber_below_the_reference_is_refused_by_both_evaluations() {
    // Two half-filled sites and one external level far below them: the
    // perturbers that move an active electron there lie under the reference
    // in the Dyall Hamiltonian, and no second-order energy is defined.
    let n = 3;
    let mut h = Matrix::square(n);
    let mut g = vec![0.0; n.pow(4)];
    let mut stream = Stream(5);
    h.set(0, 1, -0.1);
    h.set(1, 0, -0.1);
    h.set(2, 2, -5.0);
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
    let reference = Reference {
        hamiltonian: &model,
        space: &space,
        sector: SINGLET_PAIR,
    };
    let ctx = Ctx::new();
    for settings in [factored(), in_frame(), every_variant()] {
        let error = nevpt2::run(&ctx, &reference, &settings).expect_err("below the reference");
        assert_eq!(error.code(), "NUMERIC", "{error}");
        assert!(error.to_string().contains("below the reference"), "{error}");
    }
    assert_eq!(ctx.memory().used(), 0);
}
