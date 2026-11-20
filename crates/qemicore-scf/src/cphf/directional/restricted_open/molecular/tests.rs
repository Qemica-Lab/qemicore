use super::*;
use crate::rohf::Convention;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const CONVENTIONS: [Convention; 2] = [Convention::Roothaan, Convention::Davidson];
const DIRECTION: [[f64; 3]; 2] = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];

fn radical() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(2.1, 0.4, 2.2)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap()
}

fn displaced(m: &Molecule, b: &BasisSet, d: &[[f64; 3]], t: f64) -> (Molecule, BasisSet) {
    let mut m = m.clone();
    for (a, d) in m.atoms.iter_mut().zip(d) {
        a.position = Point::bohr(
            a.position.x + t * d[0],
            a.position.y + t * d[1],
            a.position.z + t * d[2],
        );
    }
    let mut b = b.clone();
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tol, "{a} vs {b}, gate {tol}");
    }
}

fn bits(r: &Response<'_>) -> Vec<u64> {
    r.relaxed
        .density
        .iter()
        .chain(&r.relaxed.fock)
        .chain(&r.relaxed.mo_fock)
        .chain([&r.relaxed.coefficients])
        .flat_map(Matrix::as_slice)
        .map(|x| x.to_bits())
        .chain([r.energy_derivative.to_bits(), r.relaxed.residual.to_bits()])
        .collect()
}

fn metric_and_energy(reference: &Reference<'_>, response: &Response<'_>) {
    let s = &reference.overlap;
    let ds = &response.explicit.overlap_derivative;
    let c = &reference.state.coefficients;
    let dc = &response.relaxed.coefficients;
    let normalization = dc
        .transpose()
        .matmul(s)
        .unwrap()
        .matmul(c)
        .unwrap()
        .axpy(1., &c.transpose().matmul(s).unwrap().matmul(dc).unwrap())
        .unwrap()
        .axpy(1., &c.transpose().matmul(ds).unwrap().matmul(c).unwrap())
        .unwrap();
    near(&normalization, &Matrix::square(c.cols()), 2e-9);
    let trace = crate::driver::trace_product;
    // Independent full energy chain rule includes the relaxed P', not W S'.
    let mut chain_rule = response.explicit.nuclear.derivative;
    for (spin, p) in [
        &reference.state.density_alpha,
        &reference.state.density_beta,
    ]
    .into_iter()
    .enumerate()
    {
        let dp = &response.relaxed.density[spin];
        assert!((trace(dp, s) + trace(p, ds)).abs() < 2e-9);
        let idempotency = dp
            .matmul(s)
            .unwrap()
            .matmul(p)
            .unwrap()
            .axpy(1., &p.matmul(s).unwrap().matmul(dp).unwrap())
            .unwrap()
            .axpy(1., &p.matmul(ds).unwrap().matmul(p).unwrap())
            .unwrap()
            .axpy(-1., dp)
            .unwrap();
        near(&idempotency, &Matrix::square(p.rows()), 2e-9);
        chain_rule += trace(dp, &reference.fock[spin])
            + 0.5
                * (trace(p, &response.explicit.core_derivative)
                    + trace(p, &response.explicit.fock_derivative[spin]));
    }
    assert!((chain_rule - response.energy_derivative).abs() < 2e-9);
    let [a, b] = response.relaxed.mo_fock.each_ref();
    let occ = reference.state.occupation;
    for i in 0..occ.beta {
        for j in occ.beta..occ.alpha {
            assert!(b.get(j, i).abs() < 2e-8);
        }
        for j in occ.alpha..c.cols() {
            assert!((a.get(j, i) + b.get(j, i)).abs() < 2e-8);
        }
    }
    for i in occ.beta..occ.alpha {
        for j in occ.alpha..c.cols() {
            assert!(a.get(j, i).abs() < 2e-8);
        }
    }
}

fn check_displaced(mol: &Molecule) {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let direction: Vec<_> = (0..mol.len()).map(|i| DIRECTION[i % 2]).collect();
    let mut answers = Vec::new();
    for convention in CONVENTIONS {
        let reference = Reference::new(&ctx, mol, &basis, convention).unwrap();
        assert_eq!(reference.convention(), convention);
        let response = reference.directional(&direction).unwrap();
        // Fixed before first run: density/Fock 2e-6, energy 2e-7, two step sizes.
        for step in [1e-4, 5e-5] {
            let (mp, bp) = displaced(mol, &basis, &direction, step);
            let (mm, bm) = displaced(mol, &basis, &direction, -step);
            let plus = Reference::new(&ctx, &mp, &bp, convention).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm, convention).unwrap();
            for (spin, (p, m)) in [
                (&plus.state.density_alpha, &minus.state.density_alpha),
                (&plus.state.density_beta, &minus.state.density_beta),
            ]
            .into_iter()
            .enumerate()
            {
                near(
                    &response.relaxed.density[spin],
                    &crate::soscf::scaled(&p.axpy(-1., m).unwrap(), 0.5 / step),
                    2e-6,
                );
                near(
                    &response.relaxed.fock[spin],
                    &crate::soscf::scaled(
                        &plus.fock[spin].axpy(-1., &minus.fock[spin]).unwrap(),
                        0.5 / step,
                    ),
                    2e-6,
                );
            }
            let fd = (plus.state.energy_total - minus.state.energy_total) / (2. * step);
            assert!(
                (response.energy_derivative - fd).abs() < 2e-7,
                "{convention:?}: {} vs {fd}",
                response.energy_derivative
            );
        }
        metric_and_energy(&reference, &response);
        answers.push(response);
    }
    assert!((answers[0].energy_derivative - answers[1].energy_derivative).abs() < 2e-8);
    for spin in 0..2 {
        near(
            &answers[0].relaxed.density[spin],
            &answers[1].relaxed.density[spin],
            2e-7,
        );
        near(
            &answers[0].relaxed.fock[spin],
            &answers[1].relaxed.fock[spin],
            2e-7,
        );
    }
}

#[test]
fn charged_multioccupied_radical_matches_two_step_reconvergence_in_both_conventions() {
    check_displaced(&radical());
}

#[test]
fn asymmetric_water_cation_matches_two_step_reconvergence_in_both_conventions() {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, 0., 0.2)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4, -0.8)).unwrap(),
            Atom::new("H", Point::bohr(0.1, -1.3, -0.9)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    check_displaced(&mol);
}

#[test]
fn closed_empty_and_fully_polarized_spin_limits_match_unrestricted_response() {
    let ctx = Ctx::new();
    for (charge, multiplicity) in [(0, 1), (1, 2), (0, 3), (2, 1)] {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(1.4, 0.2, -0.1)).unwrap(),
            ],
            charge,
            multiplicity,
        )
        .unwrap();
        let b = BasisSet::build("STO-3G", &mol).unwrap();
        let uhf =
            super::super::super::unrestricted::molecular::Reference::new(&ctx, &mol, &b).unwrap();
        let u = uhf.directional(&DIRECTION).unwrap();
        for convention in CONVENTIONS {
            let rohf = Reference::new(&ctx, &mol, &b, convention).unwrap();
            let r = rohf.directional(&DIRECTION).unwrap();
            for spin in 0..2 {
                near(
                    &r.relaxed.density[spin],
                    &u.relaxed.spin[spin].density,
                    2e-9,
                );
                near(&r.relaxed.fock[spin], &u.relaxed.spin[spin].fock, 2e-9);
            }
            assert!((r.energy_derivative - u.energy_derivative).abs() < 2e-9);
            metric_and_energy(&rohf, &r);
        }
    }
}

#[test]
fn translation_linearity_internal_gauge_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for convention in CONVENTIONS {
        let mut reference = Reference::new(&ctx, &mol, &b, convention).unwrap();
        let base = reference.directional(&DIRECTION).unwrap();
        for scale in [0., -1.7] {
            let current = reference
                .directional(&DIRECTION.map(|d| d.map(|v| scale * v)))
                .unwrap();
            assert!((current.energy_derivative - scale * base.energy_derivative).abs() < 2e-9);
            for spin in 0..2 {
                near(
                    &current.relaxed.density[spin],
                    &crate::soscf::scaled(&base.relaxed.density[spin], scale),
                    2e-9,
                );
            }
        }
        let translated = reference.directional(&[[0.2, -0.3, 0.1]; 2]).unwrap();
        assert!(translated.energy_derivative.abs() < 2e-9);
        for dp in &translated.relaxed.density {
            near(dp, &Matrix::square(b.n_functions()), 2e-9);
        }
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let current = pool.install(|| {
                let rebuilt = Reference::new(&ctx, &mol, &b, convention).unwrap();
                assert_eq!(
                    rebuilt.state.energy_total.to_bits(),
                    reference.state.energy_total.to_bits()
                );
                rebuilt.directional(&DIRECTION).unwrap()
            });
            assert_eq!(bits(&current), bits(&base));
        }
        // Noncanonical virtual rotation; densities remain fixed. Orbital-energy
        // labels deliberately stay unchanged and must not enter the response.
        let mut rotation = Matrix::identity(b.n_functions());
        let (s, c) = 0.41_f64.sin_cos();
        for (i, j, v) in [(2, 2, c), (3, 3, c), (3, 2, s), (2, 3, -s)] {
            rotation.set(i, j, v);
        }
        reference.state.coefficients = reference.state.coefficients.matmul(&rotation).unwrap();
        let weighted = shared_multiplier(
            &ctx,
            &reference.fock,
            &reference.state.coefficients,
            reference.state.occupation,
        )
        .unwrap();
        near(&weighted, &reference.weighted, 2e-10);
        let rotated = reference.directional(&DIRECTION).unwrap();
        for spin in 0..2 {
            near(
                &rotated.relaxed.density[spin],
                &base.relaxed.density[spin],
                2e-9,
            );
            near(&rotated.relaxed.fock[spin], &base.relaxed.fock[spin], 2e-9);
        }
        near(
            &rotated.relaxed.coefficients,
            &base.relaxed.coefficients.matmul(&rotation).unwrap(),
            2e-9,
        );
        assert!((rotated.energy_derivative - base.energy_derivative).abs() < 2e-10);
    }
}

#[test]
fn physical_multiplier_retains_cross_blocks_and_rejects_nonstationarity() {
    let ctx = Ctx::new();
    let mut f = [Matrix::square(4), Matrix::square(4)];
    for i in 0..4 {
        f[0].set(i, i, i as f64 - 3.);
        f[1].set(i, i, 0.2 + 0.7 * (i as f64 - 3.));
    }
    for (i, j, a, b) in [(0, 1, 0.2, -0.1), (1, 2, 0.3, 0.), (0, 3, 0.1, -0.1)] {
        for (spin, value) in [a, b].into_iter().enumerate() {
            f[spin].set(i, j, value);
            f[spin].set(j, i, value);
        }
    }
    let occ = qemicore_mol::Occupation { alpha: 3, beta: 2 };
    let identity = Matrix::identity(4);
    let w = shared_multiplier(&ctx, &f, &identity, occ).unwrap();
    assert!((w.get(1, 2) - 0.3).abs() < 1e-14);
    let mut d = Matrix::square(4);
    for i in 0..4 {
        for j in 0..4 {
            d.set(i, j, 0.03 * (1 + i + 2 * j) as f64);
        }
    }
    let energy = |t| {
        let c = identity.axpy(t, &d).unwrap();
        let mut e = 0.;
        for (f, count) in [(&f[0], occ.alpha), (&f[1], occ.beta)] {
            for orbital in 0..count {
                for i in 0..4 {
                    for j in 0..4 {
                        e += c.get(i, orbital) * f.get(i, j) * c.get(j, orbital);
                    }
                }
            }
        }
        e
    };
    let metric_motion = d.axpy(1., &d.transpose()).unwrap();
    let derivative = crate::driver::trace_product(&w, &metric_motion);
    assert!((derivative - (energy(1e-4) - energy(-1e-4)) / 2e-4).abs() < 1e-9);
    let mut c = identity;
    let (s, cosine) = 0.37_f64.sin_cos();
    for (i, j, v) in [(0, 0, cosine), (1, 1, cosine), (1, 0, s), (0, 1, -s)] {
        c.set(i, j, v);
    }
    near(&w, &shared_multiplier(&ctx, &f, &c, occ).unwrap(), 1e-12);
    f[1].set(1, 2, 0.1);
    f[1].set(2, 1, 0.1);
    assert_eq!(
        shared_multiplier(&ctx, &f, &c, occ).unwrap_err().code(),
        "NUMERIC"
    );
}

struct Sink {
    watcher: Ctx,
    scf: AtomicUsize,
    cancel_stage: Option<&'static str>,
}
impl ProgressSink for Sink {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(p.detail, Detail::Enter)
            && self.cancel_stage.is_some_and(|s| p.stage.ends_with(s))
        {
            self.watcher.cancel_token().cancel();
        }
    }
}

#[test]
fn reuse_has_one_scf_history_and_live_cancellation_releases_response_storage() {
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for cancel_stage in [
        None,
        Some("molecular-rohf-explicit"),
        Some("cphf/directional/rohf"),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            scf: AtomicUsize::new(0),
            cancel_stage,
        });
        let ctx = base.with_progress(sink.clone());
        let reference = Reference::new(&ctx, &mol, &b, Convention::Roothaan).unwrap();
        let count = sink.scf.load(Ordering::Relaxed);
        assert!(count > 0);
        if cancel_stage.is_some() {
            assert_eq!(
                reference.directional(&DIRECTION).unwrap_err().code(),
                "CANCELLED"
            );
        } else {
            drop(reference.directional(&DIRECTION).unwrap());
            drop(reference.directional(&[[0.1; 3]; 2]).unwrap());
        }
        assert_eq!(sink.scf.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_retained_admission_and_invalid_reference_cleanup() {
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let creation = REFERENCE_BYTES + REFERENCE_SCRATCH_BYTES;
    let low = Ctx::new().with_memory_limit(creation - 1);
    assert_eq!(
        Reference::new(&low, &mol, &b, Convention::Roothaan)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(creation);
    drop(Reference::new(&exact, &mol, &b, Convention::Roothaan).unwrap());
    assert_eq!(exact.memory().used(), 0);
    let peak =
        REFERENCE_BYTES + autodiff::response::OUTPUT_BYTES + autodiff::response::WORKSPACE_BYTES;
    let ctx = Ctx::new().with_memory_limit(peak);
    let reference = Reference::new(&ctx, &mol, &b, Convention::Roothaan).unwrap();
    let response = reference.directional(&DIRECTION).unwrap();
    assert_eq!(
        ctx.memory().used(),
        REFERENCE_BYTES
            + autodiff::response::OUTPUT_BYTES
            + super::super::output_bytes(b.n_functions()).unwrap()
    );
    assert_eq!(
        reference.directional(&DIRECTION).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(response);
    for bad in [vec![], vec![[f64::NAN; 3]; 2], vec![[f64::INFINITY; 3]; 2]] {
        assert!(reference.directional(&bad).is_err());
        assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
    }
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    let reference = Reference::new(&short, &mol, &b, Convention::Roothaan).unwrap();
    assert_eq!(
        reference.directional(&DIRECTION).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(reference);
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    let mut duplicate = b.clone();
    duplicate.shells.push(duplicate.shells[0].clone());
    assert!(
        Reference::new(&ctx, &mol, &duplicate, Convention::Roothaan)
            .unwrap_err()
            .to_string()
            .contains("rank")
    );
    assert_eq!(ctx.memory().used(), 0);
    let mut reference = Reference::new(&ctx, &mol, &b, Convention::Roothaan).unwrap();
    reference.fock[1].set(0, 0, reference.fock[1].get(0, 0) + 0.01);
    assert!(
        reference
            .directional(&DIRECTION)
            .unwrap_err()
            .to_string()
            .contains("does not match")
    );
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        Reference::new(&ctx, &mol, &b, Convention::Roothaan)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
