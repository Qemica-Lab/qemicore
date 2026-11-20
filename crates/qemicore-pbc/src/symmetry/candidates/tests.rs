use super::*;
use crate::symmetry::Operation;
use qemicore_common::{
    ctx::{MemoryBudget, Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

mod arithmetic;

#[test]
fn source_derived_enclosed_frame_retains_hidden_primitive_quarter_turn() {
    use interval::{Frame, Interval};
    for hand in [-1., 1.] {
        // A doubled x supercell has no integer quarter-turn rotation, whereas
        // its exact primitive basis diag(3*hand, 3, 5) does.
        let source = [[6. * hand, 0., 0.], [0., 3., 0.], [0., 0., 5.]];
        let mut basis = [[Interval::ZERO; 3]; 3];
        for i in 0..3 {
            let ratio = Interval::point(if i == 0 { 1. } else { 2. })
                .unwrap()
                .over(Interval::point(2.).unwrap())
                .unwrap();
            for j in 0..3 {
                basis[i][j] = ratio.times(Interval::point(source[i][j]).unwrap()).unwrap();
            }
        }
        let geometry = Geometry::from_frame(&Frame::from_enclosed(basis).unwrap(), 0.).unwrap();
        let a = geometry.column(0, [0, 1, 0]).unwrap().unwrap();
        let b = geometry.column(1, [-1, 0, 0]).unwrap().unwrap();
        let c = geometry.column(2, [0, 0, 1]).unwrap().unwrap();
        assert!(geometry.accepts_gram([&a, &b, &c]).unwrap());
        let original = Geometry::new(source, 0.).unwrap();
        assert!(original.column(0, [0, 1, 0]).unwrap().is_none());
    }
}

const LIMITS: Limits = Limits {
    vector_trials: 1_000_000,
    rotation_trials: 1_000_000,
};

fn lattice(shear: i32, handedness: f64, strain: f64) -> Lattice {
    let scales = [
        1. / (1. + strain),
        1. / (1. - strain),
        1. / (1. + strain / 2.),
    ];
    let basis = [
        [handedness, 0., 0.],
        [-f64::from(shear) * handedness, 1., 0.],
        [0., 0., 1.],
    ];
    Lattice::new(basis.map(|row| std::array::from_fn(|i| Length::bohr(row[i] * scales[i]))))
        .unwrap()
}

fn multiply(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

// Independent exact signed permutations and integer basis conjugation. Neither
// the candidate bounds, determinant helper, nor embedded Hall tables are reused.
fn cubic_rotations(shear: i32) -> Vec<[[i32; 3]; 3]> {
    let p = [[1, shear, 0], [0, 1, 0], [0, 0, 1]];
    let inverse = [[1, -shear, 0], [0, 1, 0], [0, 0, 1]];
    let mut rotations = Vec::new();
    for permutation in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for signs in 0..8 {
            let mut r = [[0; 3]; 3];
            for i in 0..3 {
                r[i][permutation[i]] = if signs & (1 << i) == 0 { 1 } else { -1 };
            }
            rotations.push(multiply(multiply(p, r), inverse));
        }
    }
    rotations.sort_unstable();
    rotations
}

#[test]
fn exact_cubic_pool_equals_all_48_independent_signed_permutations() {
    let ctx = Ctx::new();
    let out = run(&ctx, &lattice(0, 1., 0.), 0., LIMITS).unwrap();
    assert_eq!(out.rotations(), cubic_rotations(0));
    assert_eq!(out.column_bounds(), [[1; 3]; 3]);
    assert_eq!(out.vector_trials(), 81);
    assert_eq!(out.rotation_trials(), 216);
    assert!(out.rotations().windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn boundary_strains_shears_and_both_handednesses_retain_known_rotations() {
    let ctx = Ctx::new();
    for shear in [0, 5, -5] {
        let expected = cubic_rotations(shear);
        for handedness in [1., -1.] {
            for strain in [0., 0.02, 0.2, MAX_STRAIN] {
                let basis = lattice(shear, handedness, strain);
                let out = run(&ctx, &basis, strain, LIMITS).unwrap();
                for r in &expected {
                    assert!(
                        out.rotations().binary_search(r).is_ok(),
                        "lost {r:?}, shear={shear}, hand={handedness}, strain={strain}"
                    );
                }
                assert_eq!(basis, lattice(shear, handedness, strain));
            }
        }
    }
}

#[test]
fn pool_is_conservative_not_a_finite_group_or_physical_certificate() {
    let ctx = Ctx::new();
    let out = run(&ctx, &lattice(0, 1., 0.), MAX_STRAIN, LIMITS).unwrap();
    // Infinite-order shear can satisfy the necessary length/Gram bounds. It
    // cannot preserve any positive-definite metric; downstream closure and
    // metric/site fitting must not treat this candidate as physical symmetry.
    let shear = [[1, 1, 0], [0, 1, 0], [0, 0, 1]];
    assert!(out.rotations().binary_search(&shear).is_ok());
    let squared = multiply(shear, shear);
    assert!(out.rotations().binary_search(&squared).is_err());
    assert!(out.rotations().contains(&Operation::IDENTITY.rotation));
}

#[test]
fn complete_work_admission_is_exact_and_one_short_refuses() {
    let ctx = Ctx::new();
    let basis = lattice(0, 1., 0.);
    let exact = Limits {
        vector_trials: 81,
        rotation_trials: 216,
    };
    let out = run(&ctx, &basis, 0., exact).unwrap();
    assert_eq!(out.rotations().len(), 48);
    for short in [
        Limits {
            vector_trials: 80,
            ..exact
        },
        Limits {
            rotation_trials: 215,
            ..exact
        },
    ] {
        assert_eq!(
            run(&ctx, &basis, 0., short).unwrap_err().code(),
            "UNSUPPORTED"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_domains_coefficient_boxes_and_unresolved_inverse_refuse() {
    let ctx = Ctx::new();
    let basis = lattice(0, 1., 0.);
    for strain in [-0.01, MAX_STRAIN.next_up(), f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(&ctx, &basis, strain, LIMITS).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for limits in [
        Limits {
            vector_trials: 0,
            ..LIMITS
        },
        Limits {
            rotation_trials: 0,
            ..LIMITS
        },
    ] {
        assert!(run(&ctx, &basis, 0., limits).is_err());
    }
    assert!(Geometry::new([[1., 0., 0.], [0., 1024., 0.], [0., 0., 1.]], 0.).is_ok());
    assert!(Geometry::new([[1., 0., 0.], [0., 1025., 0.], [0., 0., 1.]], 0.).is_err());
    assert!(Geometry::new([[1., 0., 0.], [1., 0., 0.], [0., 0., 1.]], 0.).is_err());
    assert!(Geometry::new([[f64::NAN; 3]; 3], 0.).is_err());
    assert!(bounds::vector_trials([[i32::MAX; 3]; 3]).is_err());
    assert!(bounds::vector_trials([[-1; 3]; 3]).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelStage {
    ctx: Ctx,
    iteration: u64,
}
impl ProgressSink for CancelStage {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/candidates") && event.iteration == Some(self.iteration) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn large_workspaces_retained_output_and_final_cancellation_are_accounted() {
    assert!(size_of::<Column>() <= 64);
    assert!(size_of::<[[i32; 3]; 3]>() <= 64);
    let basis = lattice(6, 1., 0.2);
    let ctx = Ctx::new();
    let out = run(&ctx, &basis, 0.2, LIMITS).unwrap();
    let scratch = 128 * out.vector_trials() + 4096;
    let retained = 64 * out.rotation_trials() + 4096;
    assert!(scratch >= MemoryBudget::THRESHOLD);
    assert!(retained >= MemoryBudget::THRESHOLD);
    assert_eq!(ctx.memory().used(), retained);
    let expected = out.rotations().to_vec();
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(scratch + retained - 1);
    assert_eq!(
        run(&short, &basis, 0.2, LIMITS).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(scratch + retained);
    let out = run(&exact, &basis, 0.2, LIMITS).unwrap();
    assert_eq!(out.rotations(), expected);
    assert_eq!(exact.memory().used(), retained);
    drop(out);
    assert_eq!(exact.memory().used(), 0);
    for iteration in [1, 2] {
        let ctx = Ctx::new().with_memory_limit(scratch + retained);
        let cancelling = ctx.clone().with_progress(Arc::new(CancelStage {
            ctx: ctx.clone(),
            iteration,
        }));
        assert_eq!(
            run(&cancelling, &basis, 0.2, LIMITS).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            run(&ctx, &basis, 0.2, LIMITS).unwrap_err().code(),
            "CANCELLED"
        );
    }
}

#[test]
fn thread_counts_preserve_candidate_order_bounds_and_work() {
    let ctx = Ctx::new();
    let basis = lattice(-5, -1., 0.2);
    let expected = run(&ctx, &basis, 0.2, LIMITS).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let out = pool.install(|| run(&ctx, &basis, 0.2, LIMITS).unwrap());
        assert_eq!(out.rotations(), expected.rotations());
        assert_eq!(out.column_bounds(), expected.column_bounds());
        assert_eq!(out.vector_trials(), expected.vector_trials());
        assert_eq!(out.rotation_trials(), expected.rotation_trials());
    }
}
