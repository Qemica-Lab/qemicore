//! Native integral restriction checks, independent Pauli spectra and ownership.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::ConfidenceBasis,
};
use qemicore_resource::budget::active_subspace::determinants::{self as bound, Sector, Space};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

fn pair(a: f64, b: f64, c: f64) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![a, b, b, c]).unwrap()
}
const ONE: Sector = Sector { alpha: 1, beta: 0 };
const FIRST: Space = Space { core: 0, active: 1 };

#[test]
fn one_electron_sharp_bound_and_lower_excluded_root() {
    for (h, expected) in [(pair(0., 2., 3.), 1.), (pair(2., 0., -3.), 5.)] {
        let r = bound::run(&Ctx::new(), &h, &[0.; 16], ONE, FIRST, &[1.]).unwrap();
        assert!(
            r.loss_upper_ha() >= expected && r.loss_upper_ha() < expected + 1e-12,
            "{r:?}"
        );
        assert_eq!(r.dimensions(), (2, 1));
        assert_eq!(r.orbitals(), 2);
        assert_eq!(r.sector(), ONE);
        assert_eq!(r.space(), FIRST);
        assert_eq!(r.term().basis, ConfidenceBasis::Bound);
        assert_eq!(r.term().plus.to_bits(), 0_f64.to_bits());
        assert!(
            r.term()
                .source
                .unwrap()
                .contains("enclosed determinant assembly")
        );
    }
}

#[test]
fn interacting_hubbard_pair_and_frozen_core_restriction() {
    let mut g = [0.; 16];
    g[0] = 3.;
    g[15] = 3.;
    // Exact full-sector ground energy is (U-sqrt(U²+16t²))/2=-1.
    // Selecting the doubly occupied first orbital has energy U=3, hence loss4.
    let r = bound::run(
        &Ctx::new(),
        &pair(0., 1., 0.),
        &g,
        Sector { alpha: 1, beta: 1 },
        Space { core: 1, active: 0 },
        &[1.],
    )
    .unwrap();
    assert_eq!(r.dimensions(), (4, 1));
    assert!(r.trial_energy_upper_ha() >= 3. && r.trial_energy_upper_ha() < 3. + 1e-12);
    assert!(r.loss_upper_ha() >= 4. && r.loss_upper_ha() < 8.);
}

fn fixture(n: usize, seed: usize) -> (Matrix<f64>, Vec<f64>) {
    let mut h = Matrix::square(n);
    let mut w = Matrix::square(n);
    for q in 0..n {
        for p in 0..=q {
            let a = ((p + 3 * q + seed) % 7) as f64 / 8. - 0.5;
            let b = ((2 * p + q + seed) % 5) as f64 / 4. - 0.5;
            h.set(p, q, a);
            h.set(q, p, a);
            w.set(p, q, b);
            w.set(q, p, b);
        }
    }
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] = w.get(p, q) * w.get(r, s);
                }
            }
        }
    }
    (h, g)
}

fn restrict(h: &Matrix<f64>, indices: &[usize]) -> Matrix<f64> {
    let mut a = Matrix::square(indices.len());
    for (i, &p) in indices.iter().enumerate() {
        for (j, &q) in indices.iter().enumerate() {
            a.set(i, j, h.get(p, q));
        }
    }
    a
}
fn indices(n: usize, sector: Sector, space: Space) -> (Vec<usize>, Vec<usize>) {
    let mut full = Vec::new();
    let mut selected = Vec::new();
    for state in 0..1_usize << (2 * n) {
        let alpha = (0..n).filter(|&p| state & (1 << (2 * p)) != 0).count();
        let beta = (0..n).filter(|&p| state & (2 << (2 * p)) != 0).count();
        if (alpha, beta) != (sector.alpha, sector.beta) {
            continue;
        }
        full.push(state);
        if (0..n).all(|p| {
            let occupation = (state >> (2 * p)) & 3;
            if space.core & (1 << p) != 0 {
                occupation == 3
            } else {
                space.active & (1 << p) != 0 || occupation == 0
            }
        }) {
            selected.push(state);
        }
    }
    (full, selected)
}

#[test]
fn independent_pauli_spectra_cover_core_active_external_and_open_shell_sectors() {
    let ctx = Ctx::new();
    for (sector, space) in [
        (Sector { alpha: 1, beta: 1 }, Space { core: 0, active: 5 }),
        (Sector { alpha: 2, beta: 1 }, Space { core: 1, active: 6 }),
        (Sector { alpha: 1, beta: 2 }, Space { core: 1, active: 6 }),
        (Sector { alpha: 2, beta: 2 }, Space { core: 2, active: 1 }),
    ] {
        for seed in 0..5 {
            let (h, g) = fixture(3, seed);
            let pauli = qemicore_ops::jordan_wigner::hamiltonian(&h, &g)
                .unwrap()
                .to_matrix()
                .unwrap();
            let (full, selected) = indices(3, sector, space);
            let (ef, _) = linalg::eigh(&ctx, &restrict(&pauli, &full)).unwrap();
            let (ea, ca) = linalg::eigh(&ctx, &restrict(&pauli, &selected)).unwrap();
            let trial: Vec<_> = (0..selected.len()).map(|i| ca.get(i, 0)).collect();
            let r = bound::run(&ctx, &h, &g, sector, space, &trial).unwrap();
            assert_eq!(r.dimensions(), (full.len(), selected.len()));
            assert!(
                ea[0] - ef[0] >= -1e-12 && ea[0] - ef[0] <= r.loss_upper_ha() + 1e-12,
                "{r:?}"
            );
            assert!(ea[0] <= r.trial_energy_upper_ha() + 1e-12);
        }
    }
}

#[test]
fn full_vacuum_and_fully_occupied_spaces_have_zero_truncation() {
    for n in 0..=3 {
        for sector in [Sector { alpha: 0, beta: 0 }, Sector { alpha: n, beta: n }] {
            let space = Space {
                core: 0,
                active: (1 << n) - 1,
            };
            let (h, g) = fixture(n, 2);
            let r = bound::run(&Ctx::new(), &h, &g, sector, space, &[1.]).unwrap();
            assert_eq!(r.loss_upper_ha().to_bits(), 0_f64.to_bits());
            assert!(r.complement_lower_ha().is_none());
        }
    }
    let (h, g) = fixture(3, 1);
    let r = bound::run(
        &Ctx::new(),
        &h,
        &g,
        Sector { alpha: 1, beta: 1 },
        Space { core: 0, active: 7 },
        &[1.; 9],
    )
    .unwrap();
    assert_eq!(r.loss_upper_ha().to_bits(), 0_f64.to_bits());
}

#[test]
fn tiny_integrals_are_not_pruned_and_spin_interchange_preserves_bound() {
    for scale in [1e-200, 1e200, f64::from_bits(16)] {
        let h = pair(0., 2. * scale, 3. * scale);
        let a = bound::run(&Ctx::new(), &h, &[0.; 16], ONE, FIRST, &[f64::from_bits(1)]).unwrap();
        let b = bound::run(
            &Ctx::new(),
            &h,
            &[0.; 16],
            Sector { alpha: 0, beta: 1 },
            FIRST,
            &[-f64::MAX],
        )
        .unwrap();
        assert!(a.loss_upper_ha() >= scale && a.loss_upper_ha() <= 2. * scale);
        assert!(b.loss_upper_ha() >= scale && b.loss_upper_ha() <= 2. * scale);
    }
}

#[test]
fn invalid_masks_sectors_integral_symmetry_trials_and_overflow_refuse() {
    for (n, s, p) in [
        (9, ONE, FIRST),
        (2, Sector { alpha: 3, beta: 0 }, FIRST),
        (2, ONE, Space { core: 1, active: 1 }),
        (2, ONE, Space { core: 0, active: 4 }),
        (2, ONE, Space { core: 1, active: 2 }),
        (2, ONE, Space { core: 0, active: 0 }),
        (
            8,
            Sector { alpha: 4, beta: 4 },
            Space {
                core: 0,
                active: 255,
            },
        ),
    ] {
        assert!(bound::work_plan(n, s, p).is_err());
    }
    let ctx = Ctx::new();
    let h = pair(0., 2., 3.);
    for trial in [vec![], vec![0.], vec![f64::NAN], vec![1., 2.]] {
        assert!(bound::run(&ctx, &h, &[0.; 16], ONE, FIRST, &trial).is_err());
    }
    for value in [2_f64.next_up(), f64::INFINITY, f64::NAN] {
        let mut bad = h.clone();
        bad.set(0, 1, value);
        assert!(bound::run(&ctx, &bad, &[0.; 16], ONE, FIRST, &[1.]).is_err());
    }
    for slot in [1, 2, 4, 8] {
        let mut g = [0.; 16];
        g[slot] = f64::from_bits(1);
        assert!(bound::run(&ctx, &h, &g, ONE, FIRST, &[1.]).is_err());
    }
    assert!(bound::run(&ctx, &h, &[0.; 15], ONE, FIRST, &[1.]).is_err());
    assert!(bound::run(&ctx, &Matrix::zeros(2, 3), &[0.; 16], ONE, FIRST, &[1.]).is_err());
    assert!(
        bound::run(
            &ctx,
            &pair(f64::MAX, 0., -f64::MAX),
            &[0.; 16],
            ONE,
            FIRST,
            &[1.]
        )
        .is_err()
    );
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
fn exact_short_occupied_and_all_staged_cancellation_release_memory() {
    let bytes = bound::work_plan(2, ONE, FIRST).unwrap().bytes;
    let h = pair(0., 2., 3.);
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(bound::run(&ctx, &h, &[0.; 16], ONE, FIRST, &[1.]).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [false, true] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            bound::run(&ctx, &h, &[0.; 16], ONE, FIRST, &[1.])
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
        "determinant_bound_states",
        "determinant_bound_assembly",
        "active_subspace_validate",
        "active_subspace_rayleigh",
        "active_subspace_complement",
        "active_subspace_publish",
        "determinant_bound_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::run(&live, &h, &[0.; 16], ONE, FIRST, &[1.])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_evidence_is_reproducible_with_one_two_and_eight_workers() {
    let calculate =
        || bound::run(&Ctx::new(), &pair(0., 2., 3.), &[0.; 16], ONE, FIRST, &[1.]).unwrap();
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
    eprintln!("determinant bound witness: {}", fingerprint(expected));
}

fn fingerprint(expected: bound::Evidence) -> String {
    qemicore_common::hash::content_hash(
        &(
            expected.orbitals(),
            expected.dimensions(),
            expected.sector().alpha,
            expected.sector().beta,
            expected.space().core,
            expected.space().active,
            expected.loss_upper_ha().to_bits(),
            expected.trial_energy_upper_ha().to_bits(),
            expected.complement_lower_ha().map(f64::to_bits),
            expected.coupling_norm_upper_ha().to_bits(),
        ),
        "determinant-bound-evidence/1",
    )
    .unwrap()
    .to_hex()
}
