//! What CASSCF refuses, and what it promises about how it runs: inputs that
//! are inconsistent are named, a calculation that does not converge is an
//! error carrying its history, memory is admitted before it is used,
//! cancellation is honoured, and the result does not depend on the thread
//! count or on where the caller put the columns.

mod cc_support;

use std::sync::{Arc, Mutex};

use cc_support::{Molecular, molecular, molecule};
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult, Settings};
use qemicore_tensor::dense::Matrix;

fn water(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "6-31G")
}

fn reference_with<'a>(mol: &'a Molecular, coefficients: &'a Matrix<f64>) -> casscf::Reference<'a> {
    casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    }
}

const SECTOR: Sector = Sector { alpha: 2, beta: 2 };

/// The CAS(4,4) window of water: three core, four active, six virtual.
fn window(mol: &Molecular) -> ActiveSpace {
    active::window(mol.occupied, mol.nmo(), 4, 4).expect("window")
}

fn run(ctx: &Ctx, mol: &Molecular, settings: Settings) -> CasscfResult {
    casscf::run(
        ctx,
        &reference_with(mol, &mol.coefficients),
        &window(mol),
        SECTOR,
        settings,
    )
    .expect("casscf")
}

#[test]
fn inconsistent_partitions_and_electron_counts_are_refused_by_name() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let good = window(&mol);
    let reference = reference_with(&mol, &mol.coefficients);
    let code = |reference: &casscf::Reference<'_>, space: &ActiveSpace, sector: Sector| {
        casscf::run(&ctx, reference, space, sector, Settings::default())
            .expect_err("must be refused")
    };

    // The sector does not hold the electrons the space declares.
    let error = code(&reference, &good, Sector { alpha: 2, beta: 1 });
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("the sector holds 3 electrons"));
    // The partition drops two of the molecule's electrons.
    let fewer = ActiveSpace {
        core: vec![0, 1],
        ..good.clone()
    };
    let error = code(&reference, &fewer, SECTOR);
    assert!(error.to_string().contains("the molecule has 10"), "{error}");
    // The molecule is said to have a different electron count.
    let cation = casscf::Reference {
        electrons: 9,
        ..reference
    };
    assert_eq!(code(&cation, &good, SECTOR).code(), "INVALID_INPUT");
    // More electrons of one spin than active orbitals.
    let crowded = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3, 4],
        electrons: 6,
    };
    let error = code(&reference, &crowded, Sector { alpha: 4, beta: 2 });
    assert!(error.to_string().contains("do not fit 3 active orbitals"));

    for bad in [
        // An orbital in both lists, an orbital the basis does not have, an
        // unsorted list, and no active orbital at all.
        ActiveSpace {
            core: vec![0, 1, 3],
            ..good.clone()
        },
        ActiveSpace {
            active: vec![3, 4, 5, 13],
            ..good.clone()
        },
        ActiveSpace {
            active: vec![4, 3, 5, 6],
            ..good.clone()
        },
        ActiveSpace {
            core: vec![0, 1, 2, 3, 4],
            active: Vec::new(),
            electrons: 0,
        },
    ] {
        let sector = if bad.electrons == 0 {
            Sector { alpha: 0, beta: 0 }
        } else {
            SECTOR
        };
        let error = code(&reference, &bad, sector);
        assert_eq!(error.code(), "INVALID_INPUT", "{bad:?}: {error}");
    }

    // More frozen orbitals than core orbitals.
    let error = casscf::run(
        &ctx,
        &reference,
        &good,
        SECTOR,
        Settings {
            frozen_core: 4,
            ..Settings::default()
        },
    )
    .expect_err("must be refused");
    assert!(
        error
            .to_string()
            .contains("4 frozen orbitals requested of 3")
    );
}

#[test]
fn an_active_space_above_the_determinant_ceiling_is_unsupported() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    // Eight electrons in nine orbitals: 126² = 15876 determinants.
    let space = active::window(mol.occupied, mol.nmo(), 8, 9).expect("window");
    let sector = Sector { alpha: 4, beta: 4 };
    assert!(casci::dimension(9, sector).is_err());
    let error = casscf::run(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &space,
        sector,
        Settings::default(),
    )
    .expect_err("must be refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("at most 4096 determinants"));
}

#[test]
fn malformed_references_and_settings_are_refused() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = window(&mol);
    let reference = reference_with(&mol, &mol.coefficients);
    let refuse = |reference: &casscf::Reference<'_>, settings: Settings| {
        casscf::run(&ctx, reference, &space, SECTOR, settings).expect_err("must be refused")
    };

    // Orbitals that are not orthonormal: one column stretched by a percent.
    let mut stretched = mol.coefficients.clone();
    for mu in 0..stretched.rows() {
        stretched.set(mu, 5, 1.01 * stretched.get(mu, 5));
    }
    let error = refuse(&reference_with(&mol, &stretched), Settings::default());
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("not orthonormal"), "{error}");
    let gradient =
        casscf::orbital_gradient(&ctx, &reference_with(&mol, &stretched), &space, SECTOR, 0);
    assert_eq!(gradient.expect_err("refused").code(), "INVALID_INPUT");

    // An integral array of the wrong length, and a non-finite constant.
    let short = casscf::Reference {
        eri: &mol.eri[1..],
        ..reference
    };
    assert_eq!(refuse(&short, Settings::default()).code(), "INVALID_INPUT");
    let poisoned = casscf::Reference {
        nuclear_repulsion: f64::NAN,
        ..reference
    };
    assert_eq!(
        refuse(&poisoned, Settings::default()).code(),
        "INVALID_INPUT"
    );
    // An asymmetric core Hamiltonian.
    let mut skewed = mol.core.clone();
    skewed.set(0, 1, skewed.get(0, 1) + 1e-3);
    let asymmetric = casscf::Reference {
        core_hamiltonian: &skewed,
        ..reference
    };
    assert_eq!(
        refuse(&asymmetric, Settings::default()).code(),
        "INVALID_INPUT"
    );

    let default = Settings::default();
    for settings in [
        Settings {
            energy_tolerance: 0.0,
            ..default
        },
        Settings {
            gradient_tolerance: f64::NAN,
            ..default
        },
        Settings {
            trust_radius: -0.1,
            ..default
        },
        Settings {
            trust_radius: 2.0,
            max_trust_radius: 1.0,
            ..default
        },
        Settings {
            max_iterations: 0,
            ..default
        },
    ] {
        assert_eq!(
            refuse(&reference, settings).code(),
            "INVALID_INPUT",
            "{settings:?}"
        );
    }
}

#[test]
fn failing_to_converge_is_an_error_that_carries_the_history() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let error = casscf::run(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &window(&mol),
        SECTOR,
        Settings {
            max_iterations: 3,
            ..Settings::default()
        },
    )
    .expect_err("three iterations are not enough");
    assert_eq!(error.code(), "NUMERIC");
    let message = error.to_string();
    assert!(message.contains("did not converge in 3 macro-iterations"));
    assert!(message.contains("corr/casscf"));
    // One bracketed record per macro-iteration, energies included.
    assert_eq!(message.matches('[').count(), 3);
    assert!(message.contains("[1 -75.9557472"), "{message}");
}

/// A progress sink that cancels the run when it sees iteration 2.
struct CancelAt {
    ctx: Ctx,
    seen: Mutex<Vec<u64>>,
}
impl ProgressSink for CancelAt {
    fn emit(&self, progress: &Progress) {
        if let Some(iteration) = progress.iteration {
            self.seen.lock().expect("lock").push(iteration);
            if iteration == 2 {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn cancellation_and_memory_admission_are_honoured() {
    let mol = water(&Ctx::new());
    let space = window(&mol);
    let reference = reference_with(&mol, &mol.coefficients);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = casscf::run(&cancelled, &reference, &space, SECTOR, Settings::default())
        .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");

    // Cancelled from outside while iterating: the sink sees the progress
    // event of macro-iteration 2 and pulls the token; no later one reports.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error = casscf::run(&ctx, &reference, &space, SECTOR, Settings::default())
        .expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert!(error.to_string().contains("corr/casscf"), "{error}");
    assert_eq!(*sink.seen.lock().expect("lock"), [1, 2]);
    assert_eq!(ctx.memory().used(), 0);

    let need = casscf::workspace_bytes(13, 13, 3, 4, 0, SECTOR).expect("workspace");
    assert!(need >= 2 * 8 * 13_u64.pow(4));
    let starved = Ctx::new().with_memory_limit(need - 1);
    let error = casscf::run(&starved, &reference, &space, SECTOR, Settings::default())
        .expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);

    // Exactly the stated figure is enough, and nothing stays reserved.
    let exact = Ctx::new().with_memory_limit(need);
    let result = casscf::run(&exact, &reference, &space, SECTOR, Settings::default())
        .expect("fits the stated workspace");
    assert_eq!(exact.memory().used(), 0);
    assert!(result.energy_total < mol.scf_total);

    assert!(casscf::workspace_bytes(13, 13, 10, 4, 0, SECTOR).is_err());
    assert!(casscf::workspace_bytes(13, 13, 3, 4, 4, SECTOR).is_err());
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(&ctx, &mol, Settings::default()))
    };
    let one = on(1);
    assert!(one.iterations > 5);
    for threads in [2, 8] {
        let many = on(threads);
        assert_eq!(many.energy_total.to_bits(), one.energy_total.to_bits());
        assert_eq!(many.iterations, one.iterations);
        assert_eq!(many.gradient_norm.to_bits(), one.gradient_norm.to_bits());
        assert_eq!(many.history, one.history, "{threads} threads");
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(
            many.coefficients.as_slice(),
            one.coefficients.as_slice()
        ));
        assert!(same(
            &many.wavefunction.coefficients,
            &one.wavefunction.coefficients
        ));
        assert!(same(&many.two_particle_density, &one.two_particle_density));
        assert!(same(&many.natural_occupations, &one.natural_occupations));
    }
}

#[test]
fn converged_orbitals_are_a_fixed_point_and_columns_keep_their_places() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = window(&mol);
    let tight = Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..Settings::default()
    };
    let first = run(&ctx, &mol, tight);

    // Restarting from the answer evaluates once and changes nothing.
    let again = casscf::run(
        &ctx,
        &reference_with(&mol, &first.coefficients),
        &space,
        SECTOR,
        tight,
    )
    .expect("restart");
    assert_eq!(again.iterations, 1);
    assert!((again.energy_total - first.energy_total).abs() < 1e-11);

    // The same problem with an active and a virtual column exchanged in the
    // input: the partition names the new places, the energy is the same, and
    // the output keeps the caller's places.
    let mut swapped = mol.coefficients.clone();
    for mu in 0..swapped.rows() {
        swapped.set(mu, 4, mol.coefficients.get(mu, 9));
        swapped.set(mu, 9, mol.coefficients.get(mu, 4));
    }
    let scattered = ActiveSpace {
        core: vec![0, 1, 2],
        active: vec![3, 5, 6, 9],
        electrons: 4,
    };
    let result = casscf::run(
        &ctx,
        &reference_with(&mol, &swapped),
        &scattered,
        SECTOR,
        tight,
    )
    .expect("scattered");
    assert!(
        (result.energy_total - first.energy_total).abs() < 1e-9,
        "{} against {}",
        result.energy_total,
        first.energy_total
    );
    assert_eq!(result.space, scattered);
    let h = active::hamiltonian(&ctx, &mol.core, &mol.eri, &result.coefficients, &scattered)
        .expect("active");
    let fixed = casci::run(&ctx, &h, SECTOR).expect("casci").energy + mol.nuclear;
    assert!((fixed - result.energy_total).abs() < 1e-9);
}
