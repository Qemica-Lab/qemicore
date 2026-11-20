//! What the property-operator module refuses, its ceilings, memory admission,
//! cancellation, and that its output does not depend on the thread count.

mod operators_support;

use operators_support::Water;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_props::operators::{
    self, ActiveFrame, ActiveOperator, MAX_ACTIVE_ORBITALS, MAX_OPERATORS, MomentUnits,
    ORTHONORMALITY_TOLERANCE, OperatorSet, Orbitals, Origin, Request, Scheme, Sector, Weights,
};
use qemicore_tensor::dense::Matrix;

const CORE: [usize; 2] = [0, 1];
const ACTIVE: [usize; 4] = [2, 3, 4, 5];
const SECTOR: Sector = Sector { alpha: 3, beta: 2 };

fn invalid<T: std::fmt::Debug>(result: Result<T, QError>, needle: &str) {
    match result {
        Err(QError::InvalidInput { message, .. }) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}");
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn orbitals_that_are_not_orthonormal_are_refused() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let frame = |coefficients: &Matrix<f64>| {
        ActiveFrame::with_overlap(
            &ctx,
            &water.overlap,
            &Orbitals {
                coefficients,
                core: &CORE,
                active: &ACTIVE,
                sector: SECTOR,
            },
        )
    };
    assert!(frame(&water.coefficients).is_ok());

    // The atomic orbitals themselves: normalised, not orthogonal.
    invalid(frame(&Matrix::identity(7)), "orthonormality");
    // One active orbital stretched by a part in a million: far above the
    // tolerance, far below anything a glance at the numbers would catch.
    let mut stretched = water.coefficients.clone();
    for mu in 0..7 {
        stretched.set(mu, 3, water.coefficients.get(mu, 3) * (1.0 + 1e-6));
    }
    invalid(frame(&stretched), "orthonormality");
    // A core orbital mixed into an active one: each still normalised.
    let mut mixed = water.coefficients.clone();
    for mu in 0..7 {
        let value = water.coefficients.get(mu, 2) + 1e-4 * water.coefficients.get(mu, 0);
        mixed.set(mu, 2, value);
    }
    invalid(frame(&mixed), "orthonormality");
    // A discarded virtual is not looked at: it carries no density.
    let mut virtual_only = water.coefficients.clone();
    for mu in 0..7 {
        virtual_only.set(mu, 6, 3.0 * water.coefficients.get(mu, 6));
    }
    assert!(frame(&virtual_only).is_ok());
    // Rounding-level defects pass: the tolerance is not zero.
    let mut rounding = water.coefficients.clone();
    for mu in 0..7 {
        let scale = 1.0 + 0.01 * ORTHONORMALITY_TOLERANCE;
        rounding.set(mu, 3, water.coefficients.get(mu, 3) * scale);
    }
    assert!(frame(&rounding).is_ok());
}

#[test]
fn a_partition_that_disagrees_with_the_molecule_is_refused() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let run = |mol, core: &[usize], active: &[usize], sector| {
        operators::run(
            &ctx,
            &water.engine,
            mol,
            &water.basis,
            &Orbitals {
                coefficients: &water.coefficients,
                core,
                active,
                sector,
            },
            &Request::default(),
        )
    };
    assert!(run(&cation, &CORE, &ACTIVE, SECTOR).is_ok());
    // Nine electrons in the cation: the neutral count, a core too many and a
    // sector of the wrong size are all another molecule.
    invalid(
        run(&water.neutral, &CORE, &ACTIVE, SECTOR),
        "the molecule has 10",
    );
    invalid(run(&cation, &[0], &ACTIVE, SECTOR), "the molecule has 9");
    invalid(
        run(&cation, &CORE, &ACTIVE, Sector { alpha: 3, beta: 3 }),
        "the molecule has 9",
    );
    // The sector must fit the active orbitals.
    invalid(
        run(&cation, &CORE, &[2, 3], Sector { alpha: 3, beta: 2 }),
        "do not fit",
    );
    // Index lists: out of range, repeated within a list, shared between the
    // lists, and no active orbital at all.
    invalid(
        run(&cation, &CORE, &[2, 3, 4, 7], SECTOR),
        "beyond the 7 columns",
    );
    invalid(run(&cation, &CORE, &[2, 3, 3, 5], SECTOR), "named twice");
    invalid(run(&cation, &CORE, &[1, 3, 4, 5], SECTOR), "named twice");
    invalid(run(&cation, &CORE, &[], SECTOR), "no active orbitals");
    // A request for nothing.
    let nothing = Request {
        electrons: false,
        spin_z: false,
        dipole: false,
        quadrupole: false,
        mulliken: false,
        lowdin: false,
        ..Request::default()
    };
    invalid(
        operators::run(
            &ctx,
            &water.engine,
            &cation,
            &water.basis,
            &water.orbitals(&CORE, &ACTIVE, SECTOR),
            &nothing,
        ),
        "names no operator",
    );
    // The builders make the same electron check on their own.
    let frame = ActiveFrame::with_overlap(
        &ctx,
        &water.overlap,
        &water.orbitals(&CORE, &ACTIVE, SECTOR),
    )
    .unwrap();
    invalid(
        operators::atomic(&ctx, &water.neutral, &water.basis, &frame, Scheme::Mulliken),
        "the molecule has 10",
    );
    invalid(
        operators::dipole(
            &ctx,
            &water.engine,
            &water.neutral,
            &water.basis,
            &frame,
            Origin::NuclearCharge,
            MomentUnits::Atomic,
        ),
        "the molecule has 10",
    );
    invalid(
        operators::dipole(
            &ctx,
            &water.engine,
            &cation,
            &water.basis,
            &frame,
            Origin::Point([0.0, f64::NAN, 0.0]),
            MomentUnits::Atomic,
        ),
        "origin is not finite",
    );
}

#[test]
fn malformed_matrices_are_refused() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let orbitals = water.orbitals(&CORE, &ACTIVE, SECTOR);
    let frame = ActiveFrame::with_overlap(&ctx, &water.overlap, &orbitals).unwrap();
    let kinetic = water
        .engine
        .one_electron(
            &ctx,
            &water.neutral,
            &water.basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let export = |ao: &Matrix<f64>, name: &str, weights| {
        frame.one_electron(&ctx, name, "hartree", ao, weights)
    };
    assert!(export(&kinetic, "kinetic", Weights::electrons()).is_ok());

    // Not symmetric: refused, not symmetrised.
    let mut skew = kinetic.clone();
    skew.set(0, 1, kinetic.get(0, 1) + 1e-3);
    invalid(export(&skew, "skew", Weights::electrons()), "not symmetric");
    // The wrong shape, a nonfinite entry, no name, nonfinite weights.
    invalid(
        export(&Matrix::identity(6), "small", Weights::electrons()),
        "not 7x7",
    );
    let mut holed = kinetic.clone();
    holed.set(2, 2, f64::NAN);
    invalid(export(&holed, "holed", Weights::electrons()), "nonfinite");
    invalid(export(&kinetic, "", Weights::electrons()), "needs a name");
    invalid(
        export(&kinetic, "weights", Weights::charge(f64::INFINITY)),
        "not finite",
    );

    // The frame's own inputs.
    let frame_with = |overlap: &Matrix<f64>, coefficients: &Matrix<f64>| {
        ActiveFrame::with_overlap(
            &ctx,
            overlap,
            &Orbitals {
                coefficients,
                core: &CORE,
                active: &ACTIVE,
                sector: SECTOR,
            },
        )
    };
    let mut skew_overlap = water.overlap.clone();
    skew_overlap.set(0, 1, water.overlap.get(0, 1) + 1e-3);
    invalid(
        frame_with(&skew_overlap, &water.coefficients),
        "not symmetric",
    );
    invalid(
        frame_with(&Matrix::zeros(7, 6), &water.coefficients),
        "not square",
    );
    invalid(
        frame_with(&Matrix::identity(6), &water.coefficients),
        "against 6 basis functions",
    );
    let mut holed = water.coefficients.clone();
    holed.set(1, 1, f64::INFINITY);
    invalid(frame_with(&water.overlap, &holed), "nonfinite");
    // Densities handed to an operator.
    let operator = export(&kinetic, "kinetic", Weights::electrons()).unwrap();
    assert!(
        operator
            .expectation(&ctx, &Matrix::identity(3), &Matrix::identity(4))
            .is_err()
    );
    assert!(frame.spin_density(&ctx, &Matrix::identity(3)).is_err());
}

#[test]
fn the_ceilings_are_enforced() {
    let ctx = Ctx::new();
    // One more active orbital than the ceiling, in an orthonormal basis.
    let n = MAX_ACTIVE_ORBITALS + 1;
    let identity = Matrix::identity(n);
    let all: Vec<usize> = (0..n).collect();
    let frame = |active: &[usize]| {
        ActiveFrame::with_overlap(
            &ctx,
            &identity,
            &Orbitals {
                coefficients: &identity,
                core: &[],
                active,
                sector: Sector { alpha: 1, beta: 1 },
            },
        )
    };
    assert!(matches!(frame(&all), Err(QError::Unsupported { .. })));
    let at_ceiling = frame(&all[..MAX_ACTIVE_ORBITALS]).expect("the ceiling itself is accepted");
    assert_eq!(at_ceiling.orbitals(), MAX_ACTIVE_ORBITALS);

    // One more operator than a set holds.
    let small = frame(&all[..1]).unwrap();
    let operator = operators::electrons(&ctx, &small).unwrap();
    let many = |count: usize| -> Vec<ActiveOperator> {
        (0..count)
            .map(|k| ActiveOperator {
                name: format!("o{k}"),
                ..operator.clone()
            })
            .collect()
    };
    assert!(matches!(
        OperatorSet::new(&small, many(MAX_OPERATORS + 1)),
        Err(QError::Unsupported { .. })
    ));
    assert!(OperatorSet::new(&small, many(MAX_OPERATORS)).is_ok());
    // A set must agree with its frame about the active space.
    let wide = frame(&all[..2]).unwrap();
    assert!(OperatorSet::new(&wide, many(1)).is_err());
    assert!(OperatorSet::new(&small, Vec::new()).is_err());
}

#[test]
fn memory_is_admitted_before_anything_is_held() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let orbitals = water.orbitals(&CORE, &ACTIVE, SECTOR);
    let frame = ActiveFrame::with_overlap(&ctx, &water.overlap, &orbitals).unwrap();
    let kinetic = water
        .engine
        .one_electron(
            &ctx,
            &water.neutral,
            &water.basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();

    // A budget too small for the retained blocks: the frame holds 8·nbf·(nbf
    // + 2(n_core + m)) = 1064 bytes, an operator 16·m² = 256.
    let tight = Ctx::new().with_memory_limit(200);
    let memory = |result: Result<(), QError>| {
        assert!(
            matches!(result, Err(QError::MemoryExceeded { .. })),
            "{result:?}"
        );
        assert_eq!(tight.memory().used(), 0, "a refusal holds nothing");
    };
    memory(ActiveFrame::with_overlap(&tight, &water.overlap, &orbitals).map(drop));
    memory(
        frame
            .one_electron(&tight, "kinetic", "hartree", &kinetic, Weights::electrons())
            .map(drop),
    );
    memory(operators::electrons(&tight, &frame).map(drop));
    memory(operators::atomic(&tight, &cation, &water.basis, &frame, Scheme::Lowdin).map(drop));
    memory(frame.spin_density(&tight, &Matrix::identity(4)).map(drop));
    memory(
        operators::run(
            &tight,
            &water.engine,
            &cation,
            &water.basis,
            &orbitals,
            &Request::default(),
        )
        .map(drop),
    );
    // The same calls fit a budget that covers them, and release their
    // scratch.
    let roomy = Ctx::new().with_memory_limit(64 << 20);
    assert!(
        operators::run(
            &roomy,
            &water.engine,
            &cation,
            &water.basis,
            &orbitals,
            &Request::default()
        )
        .is_ok()
    );
    assert_eq!(roomy.memory().used(), 0);
}

#[test]
fn cancellation_is_honoured_at_every_entry() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let orbitals = water.orbitals(&CORE, &ACTIVE, SECTOR);
    let frame = ActiveFrame::with_overlap(&ctx, &water.overlap, &orbitals).unwrap();
    let kinetic = water
        .engine
        .one_electron(
            &ctx,
            &water.neutral,
            &water.basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let stopped = |result: Result<(), QError>| {
        assert!(
            matches!(result, Err(QError::Cancelled { .. })),
            "{result:?}"
        );
    };
    stopped(ActiveFrame::with_overlap(&cancelled, &water.overlap, &orbitals).map(drop));
    stopped(
        frame
            .one_electron(&cancelled, "kinetic", "hartree", &kinetic, Weights::spin())
            .map(drop),
    );
    stopped(
        operators::atomic(&cancelled, &cation, &water.basis, &frame, Scheme::Mulliken).map(drop),
    );
    stopped(
        operators::dipole(
            &cancelled,
            &water.engine,
            &cation,
            &water.basis,
            &frame,
            Origin::NuclearCharge,
            MomentUnits::Atomic,
        )
        .map(drop),
    );
    stopped(
        operators::quadrupole(
            &cancelled,
            &water.engine,
            &cation,
            &water.basis,
            &frame,
            Origin::NuclearCharge,
            MomentUnits::Debye,
        )
        .map(drop),
    );
    stopped(
        frame
            .spin_density(&cancelled, &Matrix::identity(4))
            .map(drop),
    );
    stopped(
        operators::run(
            &cancelled,
            &water.engine,
            &cation,
            &water.basis,
            &orbitals,
            &Request::default(),
        )
        .map(drop),
    );
}

/// The module is serial; the integral engine beneath it is not. The document
/// — every number of every operator, and the orbital hash — is the same
/// bytes at one, two and eight threads.
#[test]
fn the_document_is_bitwise_identical_at_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let request = Request {
        quadrupole: true,
        ..Request::default()
    };
    let document = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
            .install(|| {
                operators::run(
                    &Ctx::new(),
                    &water.engine,
                    &cation,
                    &water.basis,
                    &water.orbitals(&CORE, &ACTIVE, SECTOR),
                    &request,
                )
                .expect("operators")
                .to_json()
                .expect("document")
            })
    };
    let one = document(1);
    assert_eq!(one, document(2));
    assert_eq!(one, document(8));
}
