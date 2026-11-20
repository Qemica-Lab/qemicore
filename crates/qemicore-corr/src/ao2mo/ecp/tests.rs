use super::*;
use qemicore_basis::ecp_library;
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_scf::{model::extended, rohf::Convention};

fn pair(ctx: &Ctx, geom: &str, charge: i32, mult: u32) -> PairedBasis {
    let mol = qemicore_mol::io::xyz::parse(geom, charge, mult).unwrap();
    ecp_library::build(ctx, "LANL2DZ+6-31G", &mol).unwrap()
}
fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}
fn controls() -> extended::Settings {
    extended::Settings {
        envelope: extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: qemicore_scf::model::Settings {
            convergence: 1e-11,
            ..Default::default()
        },
    }
}
fn rhf(ctx: &Ctx, pair: &PairedBasis) -> qemicore_scf::rhf::analytic_model::ModelRhfResult {
    extended::run_rhf(ctx, pair.molecule(), pair.basis(), &sites(pair), controls())
        .unwrap()
        .result
}
fn one(ctx: &Ctx, p: &PairedBasis, op: OneElectronOperator) -> Matrix<f64> {
    MdEngine
        .one_electron(ctx, p.molecule(), p.basis(), op, Derivative::Value)
        .unwrap()
}
fn density_in_frame(
    ctx: &Ctx,
    p: &PairedBasis,
    c: &Matrix<f64>,
    density: &Matrix<f64>,
) -> Matrix<f64> {
    let sc = one(ctx, p, OneElectronOperator::Overlap).matmul(c).unwrap();
    super::super::one_electron(density, &sc).unwrap()
}
fn energy(h: &Hamiltonian, a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let n = a.rows();
    let mut e = h.ion_repulsion();
    for p in 0..n {
        for q in 0..n {
            e += (a.get(p, q) + b.get(p, q)) * h.one_body().get(p, q);
            for r in 0..n {
                for s in 0..n {
                    let coulomb = h.two_body()[((p * n + q) * n + r) * n + s];
                    let exchange = h.two_body()[((p * n + r) * n + q) * n + s];
                    e += 0.5
                        * ((a.get(p, q) + b.get(p, q)) * (a.get(r, s) + b.get(r, s)) * coulomb
                            - (a.get(p, q) * a.get(r, s) + b.get(p, q) * b.get(r, s)) * exchange);
                }
            }
        }
    }
    e
}

#[test]
fn paired_rhf_uses_valence_operator_not_fock_or_physical_ions() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "Na 0 0 0\nH 1.85 0.1 -0.05", 0, 1);
    let r = rhf(&ctx, &p);
    let h = assemble(&ctx, &p, &r.model.hamiltonian, &r.scf.coefficients).unwrap();
    assert_eq!(h.occupation().total(), 2);
    assert_eq!(p.molecule().n_electrons().unwrap(), 12);
    let mut spin = r.scf.density.clone();
    for p in 0..spin.rows() {
        for q in 0..spin.cols() {
            spin.set(p, q, 0.5 * spin.get(p, q));
        }
    }
    let d = density_in_frame(&ctx, &p, &r.scf.coefficients, &spin);
    assert!((energy(&h, &d, &d) - r.scf.energy_total).abs() < 2e-9);
    let t = one(&ctx, &p, OneElectronOperator::Kinetic);
    let core = t.axpy(1., &r.model.hamiltonian.attraction).unwrap();
    let direct = r
        .scf
        .coefficients
        .transpose()
        .matmul(&core)
        .unwrap()
        .matmul(&r.scf.coefficients)
        .unwrap();
    for (a, b) in direct.as_slice().iter().zip(h.one_body().as_slice()) {
        assert!((a - b).abs() < 2e-12);
    }
    let wrong = t
        .axpy(1., &one(&ctx, &p, OneElectronOperator::NuclearAttraction))
        .unwrap();
    assert!(
        wrong
            .as_slice()
            .iter()
            .zip(core.as_slice())
            .any(|(a, b)| (a - b).abs() > 1.)
    );
    assert!(h.metric_residual() < 1e-10);
}

#[test]
fn unrestricted_common_alpha_frame_and_both_rohf_conventions_recover_hf_energy() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "Na 0 0 0\nH 1.85 0.1 -0.05", -1, 2);
    let r = extended::run_uhf(&ctx, p.molecule(), p.basis(), &sites(&p), controls())
        .unwrap()
        .result;
    let c = &r.alpha().coefficients;
    let h = assemble(&ctx, &p, &r.model().hamiltonian, c).unwrap();
    let a = density_in_frame(&ctx, &p, c, &r.alpha().density);
    let b = density_in_frame(&ctx, &p, c, &r.beta().density);
    assert!((energy(&h, &a, &b) - r.energy_total()).abs() < 2e-9);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = extended::run_rohf(
            &ctx,
            p.molecule(),
            p.basis(),
            &sites(&p),
            controls(),
            convention,
        )
        .unwrap()
        .result;
        let c = r.coefficients();
        let h = assemble(&ctx, &p, &r.model().hamiltonian, c).unwrap();
        let a = density_in_frame(&ctx, &p, c, r.density_alpha());
        let b = density_in_frame(&ctx, &p, c, r.density_beta());
        assert!((energy(&h, &a, &b) - r.energy_total()).abs() < 2e-9);
    }
}

#[test]
fn all_electron_limit_and_direct_eight_loop_transform() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "H 0 0 0\nH 0 0 0.74", 0, 1);
    let r = rhf(&ctx, &p);
    let c = &r.scf.coefficients;
    let h = assemble(&ctx, &p, &r.model.hamiltonian, c).unwrap();
    assert_eq!(p.removed_core_electrons(), 0);
    let v = one(&ctx, &p, OneElectronOperator::NuclearAttraction);
    for (a, b) in v
        .as_slice()
        .iter()
        .zip(r.model.hamiltonian.attraction.as_slice())
    {
        assert!((a - b).abs() < 2e-12);
    }
    let eri = MdEngine
        .eri_dense(
            &ctx,
            p.basis(),
            Screening { threshold: 0. },
            Derivative::Value,
        )
        .unwrap();
    let n = c.rows();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let mut value = 0.;
                    for a in 0..n {
                        for b in 0..n {
                            for d in 0..n {
                                for e in 0..n {
                                    value += c.get(a, p)
                                        * c.get(b, q)
                                        * c.get(d, r)
                                        * c.get(e, s)
                                        * eri[((a * n + b) * n + d) * n + e];
                                }
                            }
                        }
                    }
                    assert!((value - h.two_body()[((p * n + q) * n + r) * n + s]).abs() < 2e-12);
                }
            }
        }
    }
}

#[test]
fn refuses_wrong_model_metadata_and_malformed_frames() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "Na 0 0 0\nH 1.85 0.1 -0.05", 0, 1);
    let r = rhf(&ctx, &p);
    for fault in 0..10 {
        let mut m = r.model.hamiltonian.clone();
        match fault {
            0 => m.occupation.alpha += 1,
            1 => m.removed_core_electrons = 0,
            2 => m.effective_charges[0] = 11,
            3 => m.nuclear_repulsion *= 11.,
            4 => m.attraction.set(0, 1, f64::NAN),
            5 => m.attraction.set(0, 1, m.attraction.get(0, 1) + 0.01),
            6 => m.attraction = Matrix::square(1),
            7 => m.nuclear_repulsion = f64::NAN,
            8 => m.effective_charges.clear(),
            _ => m.attraction.set(0, 0, f64::INFINITY),
        }
        assert!(assemble(&ctx, &p, &m, &r.scf.coefficients).is_err());
    }
    let n = r.scf.coefficients.rows();
    for fault in 0..3 {
        let mut c = r.scf.coefficients.clone();
        match fault {
            0 => c = Matrix::zeros(n, n - 1),
            1 => c.set(0, 0, f64::INFINITY),
            _ => c.set(0, 0, c.get(0, 0) + 0.01),
        }
        assert!(assemble(&ctx, &p, &r.model.hamiltonian, &c).is_err());
    }
}

#[test]
fn full_frame_rotation_preserves_the_same_interacting_expectation() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "H 0 0 0\nH 0 0 0.74", 0, 1);
    let r = rhf(&ctx, &p);
    let mut c = r.scf.coefficients.clone();
    let (sine, cosine) = 0.37_f64.sin_cos();
    for row in 0..c.rows() {
        let (a, b) = (c.get(row, 0), c.get(row, 1));
        c.set(row, 0, cosine * a + sine * b);
        c.set(row, 1, -sine * a + cosine * b);
    }
    let h = assemble(&ctx, &p, &r.model.hamiltonian, &c).unwrap();
    let mut spin = density_in_frame(&ctx, &p, &c, &r.scf.density);
    for p in 0..spin.rows() {
        for q in 0..spin.cols() {
            spin.set(p, q, 0.5 * spin.get(p, q));
        }
    }
    assert!(spin.get(0, 1).abs() > 0.1);
    assert!((energy(&h, &spin, &spin) - r.scf.energy_total).abs() < 2e-9);
}

#[test]
fn exact_short_parent_and_retained_output_admission() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "H 0 0 0\nH 0 0 0.74", 0, 1);
    let r = rhf(&ctx, &p);
    let bytes = workspace_bytes(&ctx, &p).unwrap();
    let [output, _] = regions(&ctx, &p).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let h = assemble(&exact, &p, &r.model.hamiltonian, &r.scf.coefficients).unwrap();
    assert_eq!(exact.memory().used(), output);
    drop(h);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        assemble(&short, &p, &r.model.hamiltonian, &r.scf.coefficients)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(bytes);
    let held = parent.reserve_memory(1).unwrap();
    assert_eq!(
        assemble(&parent, &p, &r.model.hamiltonian, &r.scf.coefficients)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(parent.memory().used(), 1);
    drop(held);
    let funded = parent.reserve_memory(bytes).unwrap();
    let h = assemble(&funded, &p, &r.model.hamiltonian, &r.scf.coefficients).unwrap();
    drop(funded);
    assert_eq!(parent.memory().used(), bytes);
    drop(h);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn cancellation_and_worker_bits() {
    let ctx = Ctx::new();
    let p = pair(&ctx, "H 0 0 0\nH 0 0 0.74", 0, 1);
    let r = rhf(&ctx, &p);
    let reference = assemble(&ctx, &p, &r.model.hamiltonian, &r.scf.coefficients).unwrap();
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let h = pool
            .install(|| assemble(&ctx, &p, &r.model.hamiltonian, &r.scf.coefficients))
            .unwrap();
        for (a, b) in h.one_body().as_slice().iter().chain(h.two_body()).zip(
            reference
                .one_body()
                .as_slice()
                .iter()
                .chain(reference.two_body()),
        ) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        workspace_bytes(&cancelled, &p).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        assemble(&cancelled, &p, &r.model.hamiltonian, &r.scf.coefficients)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn staged_cancellation_refunds_output_and_scratch_and_domain_is_bounded() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        root: Ctx,
        leave: bool,
        seen: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            assert!(
                !p.stage.contains("scf"),
                "assembly must not solve a reference"
            );
            if !p.stage.ends_with("ao2mo/ecp") {
                return;
            }
            let leave = match p.detail {
                Detail::Enter => false,
                Detail::Leave { .. } => true,
                _ => return,
            };
            if leave == self.leave {
                self.seen.fetch_add(1, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let p = pair(&ctx, "H 0 0 0\nH 0 0 0.74", 0, 1);
    let r = rhf(&ctx, &p);
    for leave in [false, true] {
        let root = Ctx::new().with_memory_limit(workspace_bytes(&ctx, &p).unwrap());
        let watch = Arc::new(Watch {
            root: root.clone(),
            leave,
            seen: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(watch.clone());
        assert_eq!(
            assemble(&ctx, &p, &r.model.hamiltonian, &r.scf.coefficients)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(watch.seen.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
    for (geom, mult) in [
        ("H 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\nH 0 0 4", 2),
        ("Fe 0 0 0\nFe 0 0 2", 1),
    ] {
        let oversized = pair(&ctx, geom, 0, mult);
        assert!(workspace_bytes(&ctx, &oversized).is_err());
    }
}
