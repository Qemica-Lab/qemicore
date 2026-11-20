use super::*;

#[test]
fn shifted_iteration_retains_physical_unshifted_response() {
    let ctx = Ctx::new();
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let mut settings = Settings::default();
    settings.ks.level_shift = 0.2;
    check_model(&ctx, &m, &b, &sites, settings, Spin::Restricted, 0.35);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_nah_reconverges_on_the_actual_embedded_model() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut settings = Settings::default();
    settings.ks.model.envelope =
        qemicore_ints::relativistic::semilocal::analytic::extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        };
    check_model(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites,
        settings,
        Spin::Restricted,
        0.35,
    );
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cartesian_and_pure_spd_response_reconverges() {
    for pure in [false, true] {
        let ctx = Ctx::new();
        let (m, mut b, e) = fixture(0, 1);
        for (l, atom) in [(1, 1), (2, 0)] {
            let mut shell = Shell::new(
                l,
                vec![0.8, 0.35],
                &[0.7, -0.2],
                m.atoms[atom].position,
                atom,
            )
            .unwrap();
            shell.pure = pure;
            b.shells.push(shell);
        }
        let sites = [Site {
            atom: 0,
            potential: &e,
        }];
        check_model(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            0.35,
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_electron_limit_reconverges_with_no_sites() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "H 0 0 0\nH 0.8 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let b = BasisSet::build("6-31G", &m).unwrap();
    check_model(
        &ctx,
        &m,
        &b,
        &[],
        Settings::default(),
        Spin::Restricted,
        0.35,
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn metric_identities_seed_linearity_and_worker_bits() {
    let (m, b, e) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let r = Reference::new(
                    &ctx,
                    &m,
                    &b,
                    &sites,
                    Settings::default(),
                    Spin::Unrestricted,
                    Term::new(&m, 0.35),
                )
                .unwrap();
                let out = r.directional(&D).unwrap();
                let negative = r.directional(&D.map(|d| d.map(|v| -0.5 * v))).unwrap();
                near(
                    &negative.weighted_density,
                    &scaled(&out.weighted_density, -0.5),
                    2e-9,
                );
                for (s, ch) in [r.state().alpha(), r.state().beta()]
                    .into_iter()
                    .enumerate()
                {
                    let p = &ch.density;
                    let dp = &out.relaxed.spin[s].density;
                    let metric = r.overlap();
                    let ds = &out.explicit.overlap_derivative;
                    let idempotency = dp
                        .matmul(metric)
                        .unwrap()
                        .matmul(p)
                        .unwrap()
                        .axpy(1., &p.matmul(metric).unwrap().matmul(dp).unwrap())
                        .unwrap()
                        .axpy(1., &p.matmul(ds).unwrap().matmul(p).unwrap())
                        .unwrap();
                    near(&idempotency, dp, 2e-8);
                }
                let bits: Vec<_> = out
                    .relaxed
                    .spin
                    .iter()
                    .flat_map(|s| [&s.density, &s.coefficients, &s.fock, &s.mo_fock])
                    .chain([&out.weighted_density])
                    .flat_map(Matrix::as_slice)
                    .map(|v| v.to_bits())
                    .chain([
                        out.energy_derivative.to_bits(),
                        out.energy_consistency_change.to_bits(),
                    ])
                    .collect();
                if let Some(expected) = &baseline {
                    assert_eq!(expected, &bits);
                } else {
                    baseline = Some(bits);
                }
                drop(negative);
                drop(out);
                drop(r);
                assert_eq!(ctx.memory().used(), 0);
            });
    }
}
