use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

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
        .spin
        .iter()
        .flat_map(|s| [&s.density, &s.coefficients, &s.fock, &s.mo_fock])
        .flat_map(Matrix::as_slice)
        .map(|x| x.to_bits())
        .chain([r.energy_derivative.to_bits()])
        .collect()
}
fn check_displaced(mol: &Molecule) {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let reference = Reference::new(&ctx, mol, &basis).unwrap();
    let direction: Vec<_> = (0..mol.len())
        .map(|i| {
            if i == 0 {
                [0.1, -0.2, 0.3]
            } else {
                [-0.3, 0.2, 0.1]
            }
        })
        .collect();
    let response = reference.directional(&direction).unwrap();
    // Gates fixed before comparison: density/Fock 2e-6, energy 2e-7, two steps.
    for step in [1e-4, 5e-5] {
        let (mp, bp) = displaced(mol, &basis, &direction, step);
        let (mm, bm) = displaced(mol, &basis, &direction, -step);
        let plus = Reference::new(&ctx, &mp, &bp).unwrap();
        let minus = Reference::new(&ctx, &mm, &bm).unwrap();
        for (spin, (p, m)) in [
            (&plus.state.alpha.density, &minus.state.alpha.density),
            (&plus.state.beta.density, &minus.state.beta.density),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &response.relaxed.spin[spin].density,
                &crate::soscf::scaled(&p.axpy(-1., m).unwrap(), 0.5 / step),
                2e-6,
            );
            near(
                &response.relaxed.spin[spin].fock,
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
            "{} vs {fd}",
            response.energy_derivative
        );
    }
    let analytic =
        crate::grad::analytic::gradient_unrestricted(&ctx, mol, &basis, &reference.state).unwrap();
    let projected = analytic
        .iter()
        .zip(&direction)
        .flat_map(|(g, d)| g.iter().zip(d))
        .fold(0., |s, (g, d)| s + g * d);
    assert!((response.energy_derivative - projected).abs() < 2e-8);
    check_metric(&reference, &response);
}
fn check_metric(reference: &Reference<'_>, response: &Response<'_>) {
    let s = &reference.overlap;
    let ds = &response.explicit.overlap_derivative;
    for (spin, state) in [&reference.state.alpha, &reference.state.beta]
        .into_iter()
        .enumerate()
    {
        let c = &state.coefficients;
        let p = &state.density;
        let dc = &response.relaxed.spin[spin].coefficients;
        let dp = &response.relaxed.spin[spin].density;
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
        near(&normalization, &Matrix::zeros(c.cols(), c.cols()), 2e-9);
        let trace = crate::driver::trace_product;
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
        near(&idempotency, &Matrix::zeros(p.rows(), p.cols()), 2e-9);
    }
}

#[test]
fn charged_multioccupied_radical_matches_reconvergence_and_analytic_gradient() {
    check_displaced(&radical());
}

#[test]
fn asymmetric_water_cation_matches_reconvergence_and_analytic_gradient() {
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
fn one_electron_and_fully_polarized_limits_include_nuclear_and_pulay_terms() {
    for (first, charge, mult) in [("H", 1, 2), ("He", 1, 3)] {
        let mol = Molecule::new(
            vec![
                Atom::new(first, Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(1.7, 0.2, -0.1)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap();
        check_displaced(&mol);
    }
}

#[test]
fn closed_shell_limit_matches_restricted_nuclear_response() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.2, -0.1)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];
    let uhf = Reference::new(&ctx, &mol, &b).unwrap();
    let rhf = super::super::super::molecular::Reference::new(&ctx, &mol, &b).unwrap();
    let u = uhf.directional(&d).unwrap();
    let r = rhf.directional(&d).unwrap();
    near(
        &u.relaxed.spin[0]
            .density
            .axpy(1., &u.relaxed.spin[1].density)
            .unwrap(),
        &r.relaxed.density,
        2e-9,
    );
    assert!((u.energy_derivative - r.energy_derivative).abs() < 2e-9);
}

#[test]
fn noncanonical_spin_gauges_direction_scaling_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let mut reference = Reference::new(&ctx, &mol, &b).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];
    let base = reference.directional(&d).unwrap();
    let translated = reference.directional(&[[0.2, -0.3, 0.1]; 2]).unwrap();
    assert!(translated.energy_derivative.abs() < 2e-9);
    for s in &translated.relaxed.spin {
        near(
            &s.density,
            &Matrix::zeros(b.n_functions(), b.n_functions()),
            2e-9,
        );
    }
    let scaled = reference
        .directional(&d.map(|d| d.map(|v| -1.7 * v)))
        .unwrap();
    assert!((scaled.energy_derivative + 1.7 * base.energy_derivative).abs() < 2e-9);
    for spin in 0..2 {
        near(
            &scaled.relaxed.spin[spin].density,
            &crate::soscf::scaled(&base.relaxed.spin[spin].density, -1.7),
            2e-9,
        );
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let current = pool.install(|| {
            let rebuilt = Reference::new(&ctx, &mol, &b).unwrap();
            assert_eq!(
                rebuilt.state.energy_total.to_bits(),
                reference.state.energy_total.to_bits()
            );
            rebuilt.directional(&d).unwrap()
        });
        assert_eq!(bits(&current), bits(&base));
    }
    // Mix nondegenerate occupied alpha and virtual beta orbitals; labels stay
    // canonical deliberately, so using them for Pulay weights would be wrong.
    let mut rotations = [
        Matrix::identity(b.n_functions()),
        Matrix::identity(b.n_functions()),
    ];
    for (spin, start, angle) in [(0, 0, 0.41_f64), (1, 1, -0.32)] {
        let (s, c) = angle.sin_cos();
        let r = &mut rotations[spin];
        r.set(start, start, c);
        r.set(start + 1, start + 1, c);
        r.set(start + 1, start, s);
        r.set(start, start + 1, -s);
    }
    reference.state.alpha.coefficients = reference
        .state
        .alpha
        .coefficients
        .matmul(&rotations[0])
        .unwrap();
    reference.state.beta.coefficients = reference
        .state
        .beta
        .coefficients
        .matmul(&rotations[1])
        .unwrap();
    let rotated = reference.directional(&d).unwrap();
    assert!((rotated.energy_derivative - base.energy_derivative).abs() < 2e-10);
    for (spin, r) in rotations.iter().enumerate() {
        near(
            &rotated.relaxed.spin[spin].density,
            &base.relaxed.spin[spin].density,
            2e-9,
        );
        near(
            &rotated.relaxed.spin[spin].coefficients,
            &base.relaxed.spin[spin].coefficients.matmul(r).unwrap(),
            2e-9,
        );
    }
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
            && self
                .cancel_stage
                .is_some_and(|target| p.stage.ends_with(target))
        {
            self.watcher.cancel_token().cancel();
        }
    }
}

#[test]
fn one_scf_history_reuse_live_cancellation_and_reference_integrity() {
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let d = [[0.1, 0.2, -0.1]; 2];
    for cancel_stage in [
        None,
        Some("molecular-uhf-explicit"),
        Some("cphf/directional/uhf"),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            scf: AtomicUsize::new(0),
            cancel_stage,
        });
        let ctx = base.with_progress(sink.clone());
        let reference = Reference::new(&ctx, &mol, &b).unwrap();
        let count = sink.scf.load(Ordering::Relaxed);
        assert!(count > 0);
        if cancel_stage.is_some() {
            assert_eq!(reference.directional(&d).unwrap_err().code(), "CANCELLED");
        } else {
            drop(reference.directional(&d).unwrap());
            drop(
                reference
                    .directional(&d.map(|v| v.map(|x| 2. * x)))
                    .unwrap(),
            );
        }
        assert_eq!(sink.scf.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let mut reference = Reference::new(&ctx, &mol, &b).unwrap();
    reference.fock[1].set(0, 0, reference.fock[1].get(0, 0) + 0.01);
    assert!(
        reference
            .directional(&d)
            .unwrap_err()
            .to_string()
            .contains("does not match")
    );
    assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
}

#[test]
fn exact_short_live_admission_bad_seeds_and_projected_reference_cleanup() {
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let creation = REFERENCE_BYTES + REFERENCE_SCRATCH_BYTES;
    let low = Ctx::new().with_memory_limit(creation - 1);
    assert_eq!(
        Reference::new(&low, &mol, &b).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(creation);
    drop(Reference::new(&exact, &mol, &b).unwrap());
    assert_eq!(exact.memory().used(), 0);
    let peak =
        REFERENCE_BYTES + autodiff::response::OUTPUT_BYTES + autodiff::response::WORKSPACE_BYTES;
    let ctx = Ctx::new().with_memory_limit(peak);
    let reference = Reference::new(&ctx, &mol, &b).unwrap();
    let response = reference.directional(&[[0.1, -0.2, 0.3]; 2]).unwrap();
    assert_eq!(
        ctx.memory().used(),
        REFERENCE_BYTES
            + autodiff::response::OUTPUT_BYTES
            + super::super::output_bytes(b.n_functions()).unwrap()
    );
    assert_eq!(
        reference.directional(&[[0.; 3]; 2]).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(response);
    for bad in [vec![], vec![[f64::NAN; 3]; 2]] {
        assert!(reference.directional(&bad).is_err());
    }
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    let reference = Reference::new(&short, &mol, &b).unwrap();
    assert_eq!(
        reference.directional(&[[0.; 3]; 2]).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(reference);
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    let mut duplicate = b.clone();
    duplicate.shells.push(duplicate.shells[0].clone());
    assert!(
        Reference::new(&ctx, &mol, &duplicate)
            .unwrap_err()
            .to_string()
            .contains("rank")
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        Reference::new(&ctx, &mol, &b).unwrap_err().code(),
        "CANCELLED"
    );
}
