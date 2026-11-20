use super::*;
use response::hessian::{self, MixedContribution};

#[test]
fn hessian_exact_short_and_escaped_mixed_callback_ownership() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let term = Term::new(&m, 0.35);
    term.fault.store(16, Ordering::SeqCst);
    let plan = hessian::work_plan(
        &Ctx::new(),
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        hessian::Settings::default(),
        term.response_workspace_bytes().unwrap(),
        term.mixed_workspace_bytes().unwrap(),
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.required_bytes);
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        term,
    )
    .unwrap();
    let live = r.hessian_work_plan(hessian::Settings::default()).unwrap();
    assert_eq!(live.additional_bytes, plan.hessian.additional_bytes);
    let used = ctx.memory().used();
    let free = ctx.memory().limit() - used;
    let held = ctx
        .reserve_memory(free - live.additional_bytes + 1)
        .unwrap();
    assert_eq!(
        r.hessian(hessian::Settings::default()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let out = r.hessian(hessian::Settings::default()).unwrap();
    let escaped = std::mem::take(&mut *r.contribution().saved.lock().unwrap());
    assert_eq!(escaped.len(), 1);
    assert_eq!(
        ctx.memory().used(),
        used + live.output_bytes + live.mixed_contribution_bytes
    );
    drop(r);
    assert_eq!(
        ctx.memory().used(),
        live.output_bytes + live.mixed_contribution_bytes
    );
    drop(out);
    drop(escaped);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn hessian_invalid_mixed_controls_and_zero_or_overflowing_quotas_fail_planning() {
    let ctx = Ctx::new();
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let bad = hessian::Settings {
        mixed_tolerance: f64::NAN,
    };
    assert!(
        hessian::work_plan(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            bad,
            1 << 20,
            1 << 20
        )
        .is_err()
    );
    assert!(
        hessian::work_plan(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            hessian::Settings::default(),
            1 << 20,
            u64::MAX
        )
        .is_err()
    );
    assert!(
        hessian::work_plan(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            hessian::Settings::default(),
            1 << 20,
            0
        )
        .is_err()
    );
}

#[test]
fn hessian_hf_limit_matches_native_uhf_and_worker_bits() {
    let (m, b, e) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let ctx = Ctx::new();
    let hf = qemicore_scf::model::response::Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        qemicore_scf::model::response::Settings::default(),
    )
    .unwrap();
    let expected = hf.hessian(hessian::Settings::default()).unwrap();
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let mut term = Term::new(&m, 1.);
                term.null = true;
                let r = Reference::new(
                    &ctx,
                    &m,
                    &b,
                    &sites,
                    Settings::default(),
                    Spin::Unrestricted,
                    term,
                )
                .unwrap();
                let h = r.hessian(hessian::Settings::default()).unwrap();
                near(&h.matrix, &expected.matrix, 2e-8);
                let bits: Vec<_> = h
                    .matrix
                    .as_slice()
                    .iter()
                    .chain(h.gradient.iter().flatten())
                    .chain(h.residuals.iter())
                    .map(|v| v.to_bits())
                    .collect();
                if let Some(b) = &baseline {
                    assert_eq!(b, &bits);
                } else {
                    baseline = Some(bits);
                }
                drop(h);
                drop(r);
                assert_eq!(ctx.memory().used(), 0);
            });
    }
}

#[test]
fn hessian_all_electron_and_pure_cartesian_d_domains_reconverge() {
    let m = qemicore_mol::io::parse(
        "H 0 0 0\nH 0.8 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &m).unwrap();
    super::hessian::check(&m, &basis, &[], Spin::Restricted, Settings::default());
    let (m, base, e) = fixture(0, 1);
    for pure in [false, true] {
        let mut b = base.clone();
        let mut shell = Shell::new(2, vec![0.5], &[1.], m.atoms[0].position, 0).unwrap();
        shell.pure = pure;
        b.shells.push(shell);
        super::hessian::check(
            &m,
            &b,
            &[Site {
                atom: 0,
                potential: &e,
            }],
            Spin::Restricted,
            Settings::default(),
        );
    }
}
