use super::*;
use response::hessian::{self, HessianSettings};

fn check(m: &Molecule, b: &BasisSet, sites: &[Site<'_>], spin: Spin, index: usize) {
    let ctx = Ctx::new();
    let r = Reference::new_second_order(
        &ctx,
        m,
        b,
        sites,
        settings(),
        spin,
        functional(index),
        grid(),
    )
    .unwrap();
    let h = r.hessian(HessianSettings::default()).unwrap();
    assert!(h.asymmetry < 2e-8, "asymmetry {}", h.asymmetry);
    assert!(
        h.translational_residual < 2e-8,
        "translation {}",
        h.translational_residual
    );
    assert!(h.energy_consistency_change < 1e-8);
    assert!(h.gradient_consistency_change < 1e-8);
    assert_eq!(h.iterations.len(), 6);
    assert_eq!(h.refinement.len(), 21);
    let steps = if index == 0 {
        [1e-5, 5e-6]
    } else {
        [1e-4, 5e-5]
    };
    for step in steps {
        for col in 0..6 {
            let samples = [-step, step].map(|shift| {
                let mut moved = m.clone();
                let p = &mut moved.atoms[col / 3].position;
                match col % 3 {
                    0 => p.x += shift,
                    1 => p.y += shift,
                    _ => p.z += shift,
                }
                let mut basis = b.clone();
                for s in &mut basis.shells {
                    s.center = moved.atoms[s.atom].position;
                }
                ecp::gradient::run(
                    &ctx,
                    &moved,
                    &basis,
                    sites,
                    settings(),
                    spin,
                    functional(index),
                    grid(),
                )
                .unwrap()
                .state
                .gradient
            });
            for row in 0..6 {
                let numeric =
                    (samples[1][row / 3][row % 3] - samples[0][row / 3][row % 3]) / (2. * step);
                assert!(
                    (h.matrix.get(row, col) - numeric).abs() < 5e-6,
                    "functional {index}, spin {spin:?}, step {step:e}, ({row},{col}): {} vs {numeric}",
                    h.matrix.get(row, col)
                );
            }
        }
    }
    drop(h);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_rks_hessians_match_independent_lda_gga_hybrid_and_custom_gradients() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    for index in [0, 1, 2, 3, 4, 5] {
        check(&m, pair.basis(), &sites, Spin::Restricted, index);
    }
}

#[test]
fn paired_open_and_empty_beta_hessians_match_independent_gradients() {
    let base = Ctx::new();
    for charge in [-1, 1] {
        let m = molecule(charge, 2);
        let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        check(&m, pair.basis(), &sites, Spin::Unrestricted, 2);
    }
}

#[test]
fn second_order_all_electron_hessian_matches_existing_molecular_route() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "He 0 0 0\nH 0.8 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        1,
        1,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &m).unwrap();
    let r = Reference::new_second_order(
        &ctx,
        &m,
        &b,
        &[],
        settings(),
        Spin::Restricted,
        functional(2),
        grid(),
    )
    .unwrap();
    let ordinary = qemicore_dft::molecular::Reference::new_second_order(
        &ctx,
        &m,
        &b,
        functional(2),
        qemicore_dft::grid::MolecularGrid::build(&ctx, &m, grid()).unwrap(),
        qemicore_dft::molecular::Spin::Restricted,
    )
    .unwrap();
    let a = r.hessian(HessianSettings::default()).unwrap();
    let b = ordinary.hessian().unwrap();
    near(&a.matrix, &b.matrix, 2e-8);
    for (a, b) in a.gradient.iter().flatten().zip(b.gradient.iter().flatten()) {
        assert!((a - b).abs() < 2e-9);
    }
    let bits = |h: &hessian::Hessian<'_>| {
        h.matrix
            .as_slice()
            .iter()
            .chain(h.gradient.iter().flatten())
            .chain(h.residuals.iter())
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let expected = bits(&a);
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let basis = BasisSet::build("STO-3G", &m).unwrap();
                let r = Reference::new_second_order(
                    &ctx,
                    &m,
                    &basis,
                    &[],
                    settings(),
                    Spin::Restricted,
                    functional(2),
                    grid(),
                )
                .unwrap();
                let h = r.hessian(HessianSettings::default()).unwrap();
                assert_eq!(bits(&h), expected);
            });
    }
}

#[test]
fn second_order_planning_exact_live_ownership_and_first_order_refusal() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let plan = hessian::work_plan(
        &base,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        grid(),
        HessianSettings::default(),
    )
    .unwrap();
    let short = Ctx::new().with_memory_limit(plan.reference.construction_bytes - 1);
    assert_eq!(
        Reference::new_second_order(
            &short,
            &m,
            pair.basis(),
            &sites,
            settings(),
            Spin::Restricted,
            functional(2),
            grid()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(plan.memory_bytes);
    let first = Reference::new(
        &ctx,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        functional(2),
        grid(),
    )
    .unwrap();
    assert_eq!(
        first
            .hessian(HessianSettings::default())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let first_energy = first.state().energy_total();
    drop(first);
    let r = Reference::new_second_order(
        &ctx,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        functional(2),
        grid(),
    )
    .unwrap();
    assert_eq!(first_energy.to_bits(), r.state().energy_total().to_bits());
    let live = r.hessian_work_plan(HessianSettings::default()).unwrap();
    assert!(live.additional_bytes <= plan.hessian.additional_bytes);
    let used = ctx.memory().used();
    let available = ctx.memory().limit() - used;
    assert!(available >= live.additional_bytes);
    let held = ctx
        .reserve_memory(available - live.additional_bytes + 1)
        .unwrap();
    assert_eq!(
        r.hessian(HessianSettings::default()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let held = ctx
        .reserve_memory(available - live.additional_bytes)
        .unwrap();
    let h = r.hessian(HessianSettings::default()).unwrap();
    assert_eq!(
        ctx.memory().used(),
        used + available - live.additional_bytes + live.output_bytes
    );
    drop(held);
    drop(r);
    assert_eq!(ctx.memory().used(), live.output_bytes);
    drop(h);
    assert_eq!(ctx.memory().used(), 0);
}
