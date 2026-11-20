//! Exact transformed fixtures; no external integral/chemistry library.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::ConfidenceBasis,
};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space, transformed as bound,
};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

const ONE: Sector = Sector { alpha: 1, beta: 0 };
const FIRST: Space = Space { core: 0, active: 1 };
fn fixture() -> (Matrix<f64>, Matrix<f64>) {
    let h = Matrix::from_col_major(3, 3, vec![0., 0., 2., 0., 20., 0., 2., 0., 3.]).unwrap();
    let c = Matrix::from_col_major(3, 2, vec![1., 0., 0., 0., 0., -1.]).unwrap();
    (h, c)
}

#[test]
fn rectangular_signed_selection_encloses_sharp_ground_loss() {
    let (h, c) = fixture();
    let r = bound::run(&Ctx::new(), &h, &[0.; 81], &c, ONE, FIRST, &[1.]).unwrap();
    assert!(r.loss_upper_ha() >= 1. && r.loss_upper_ha() < 1. + 1e-12);
    assert!(r.coupling_norm_upper_ha() >= 2.);
    assert!(r.complement_lower_ha().unwrap() <= 3.);
    assert_eq!(r.ao_functions(), 3);
    assert_eq!(r.orbitals(), 2);
    assert_eq!(r.dimensions(), (2, 1));
    assert_eq!(r.sector(), ONE);
    assert_eq!(r.space(), FIRST);
    assert_eq!(r.term().basis, ConfidenceBasis::Bound);
    assert_eq!(r.term().plus.to_bits(), 0_f64.to_bits());
    assert!(
        r.term()
            .source
            .unwrap()
            .contains("enclosed orbital transform")
    );
}

#[test]
fn dense_orthogonal_orbitals_and_interactions_match_independent_spectra() {
    let ctx = Ctx::new();
    // First two columns of a 4x4 Hadamard matrix divided by 2: exactly orthonormal.
    let c = Matrix::from_col_major(4, 2, vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5]).unwrap();
    for interaction in [0., 1., 3.] {
        let mut h = Matrix::square(4);
        let mut g = vec![0.; 256];
        for i in 0..4 {
            h.set(i, i, 2. * i as f64 - 2.);
            g[((i * 4 + i) * 4 + i) * 4 + i] = interaction;
        }
        let mh = Matrix::from_col_major(2, 2, vec![1., -2., -2., 1.]).unwrap();
        let mut mg = vec![0.; 16];
        // On-site AO ERIs give a single-index quartic transform; dyadic exact.
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        mg[((p * 2 + q) * 2 + r) * 2 + s] = (0..4)
                            .map(|i| {
                                interaction * c.get(i, p) * c.get(i, q) * c.get(i, r) * c.get(i, s)
                            })
                            .sum();
                    }
                }
            }
        }
        let full = qemicore_ops::jordan_wigner::hamiltonian(&mh, &mg)
            .unwrap()
            .to_matrix()
            .unwrap();
        let states = [3, 6, 9, 12];
        let mut sector = Matrix::square(4);
        for i in 0..4 {
            for j in 0..4 {
                sector.set(i, j, full.get(states[i], states[j]));
            }
        }
        let (roots, _) = linalg::eigh(&ctx, &sector).unwrap();
        let selected = sector.get(0, 0);
        let r = bound::run(
            &ctx,
            &h,
            &g,
            &c,
            Sector { alpha: 1, beta: 1 },
            Space { core: 1, active: 0 },
            &[1.],
        )
        .unwrap();
        assert!(r.loss_upper_ha() >= selected - roots[0] - 1e-12);
        assert!(r.trial_energy_upper_ha() >= selected);
        assert!(r.loss_upper_ha() < 20.);
    }
}

#[test]
fn full_and_vacuum_spaces_have_zero_loss() {
    let (h, c) = fixture();
    let full = bound::run(
        &Ctx::new(),
        &h,
        &[0.; 81],
        &c,
        ONE,
        Space { core: 0, active: 3 },
        &[1., 2.],
    )
    .unwrap();
    assert_eq!(full.loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert!(full.complement_lower_ha().is_none());
    let empty = Matrix::square(0);
    let v = bound::run(
        &Ctx::new(),
        &empty,
        &[],
        &empty,
        Sector { alpha: 0, beta: 0 },
        Space { core: 0, active: 0 },
        &[1.],
    )
    .unwrap();
    assert_eq!(v.loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert_eq!(v.trial_energy_upper_ha().to_bits(), 0_f64.to_bits());
}

#[test]
fn finite_extreme_input_scales_and_invalid_arithmetic_are_explicit() {
    let (h, c) = fixture();
    for scale in [1e-200, 1e200, f64::from_bits(128)] {
        let mut scaled = h.clone();
        for i in 0..3 {
            for j in 0..3 {
                scaled.set(i, j, h.get(i, j) * scale);
            }
        }
        let r = bound::run(&Ctx::new(), &scaled, &[0.; 81], &c, ONE, FIRST, &[f64::MAX]).unwrap();
        assert!(r.loss_upper_ha() >= scale && r.loss_upper_ha() < 2. * scale);
    }
    let mut bad = c.clone();
    bad.set(0, 0, f64::MAX);
    assert!(bound::run(&Ctx::new(), &h, &[0.; 81], &bad, ONE, FIRST, &[1.]).is_err());
}

#[test]
fn shapes_symmetry_coefficients_and_selection_are_checked() {
    let ctx = Ctx::new();
    let (h, c) = fixture();
    for a in [33, usize::MAX] {
        assert!(bound::work_plan(a, 2, ONE, FIRST).is_err());
    }
    assert!(bound::work_plan(1, 2, ONE, FIRST).is_err());
    assert!(bound::work_plan(32, 9, ONE, FIRST).is_err());
    for (bad_h, bad_g, bad_c) in [
        (Matrix::zeros(3, 2), vec![0.; 81], c.clone()),
        (h.clone(), vec![0.; 80], c.clone()),
        (h.clone(), vec![0.; 81], Matrix::zeros(2, 2)),
    ] {
        assert!(bound::run(&ctx, &bad_h, &bad_g, &bad_c, ONE, FIRST, &[1.]).is_err());
    }
    for x in [f64::NAN, f64::INFINITY] {
        let mut bad = c.clone();
        bad.set(0, 0, x);
        assert!(bound::run(&ctx, &h, &[0.; 81], &bad, ONE, FIRST, &[1.]).is_err());
    }
    let mut bad = h.clone();
    bad.set(0, 2, 2_f64.next_up());
    assert!(bound::run(&ctx, &bad, &[0.; 81], &c, ONE, FIRST, &[1.]).is_err());
    let mut g = [0.; 81];
    g[1] = f64::from_bits(1);
    assert!(bound::run(&ctx, &h, &g, &c, ONE, FIRST, &[1.]).is_err());
    for t in [vec![], vec![0.], vec![f64::NAN]] {
        assert!(bound::run(&ctx, &h, &[0.; 81], &c, ONE, FIRST, &t).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn admission_and_every_transform_assembly_bound_stage_release_owners() {
    let (h, c) = fixture();
    let bytes = bound::work_plan(3, 2, ONE, FIRST).unwrap().bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(bound::run(&ctx, &h, &[0.; 81], &c, ONE, FIRST, &[1.]).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [true, false] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            bound::run(&ctx, &h, &[0.; 81], &c, ONE, FIRST, &[1.])
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "entry",
        "determinant_bound_validate",
        "orbital_bound_one_body",
        "orbital_bound_two_body",
        "orbital_bound_symmetry",
        "determinant_bound_states",
        "determinant_bound_assembly",
        "active_subspace_validate",
        "active_subspace_rayleigh",
        "active_subspace_complement",
        "active_subspace_publish",
        "determinant_bound_publish",
        "orbital_bound_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::run(&live, &h, &[0.; 81], &c, ONE, FIRST, &[1.])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn fingerprint(r: bound::Evidence) -> String {
    qemicore_common::hash::content_hash(
        &(
            r.ao_functions(),
            r.orbitals(),
            r.dimensions(),
            r.sector().alpha,
            r.sector().beta,
            r.space().core,
            r.space().active,
            r.loss_upper_ha().to_bits(),
            r.trial_energy_upper_ha().to_bits(),
            r.complement_lower_ha().map(f64::to_bits),
            r.coupling_norm_upper_ha().to_bits(),
        ),
        "transformed-bound-evidence/1",
    )
    .unwrap()
    .to_hex()
}
#[test]
fn complete_evidence_is_bit_identical_at_one_two_and_eight_workers() {
    let calculate = || {
        let (h, c) = fixture();
        bound::run(&Ctx::new(), &h, &[0.; 81], &c, ONE, FIRST, &[1.]).unwrap()
    };
    let expected = calculate();
    for workers in [1, 2, 8] {
        let threads: Vec<_> = (0..workers)
            .map(|_| std::thread::spawn(calculate))
            .collect();
        for thread in threads {
            let actual = thread.join().unwrap();
            assert_eq!(actual, expected);
            assert_eq!(fingerprint(actual), fingerprint(expected));
        }
    }
    eprintln!("transformed bound witness: {}", fingerprint(expected));
}
