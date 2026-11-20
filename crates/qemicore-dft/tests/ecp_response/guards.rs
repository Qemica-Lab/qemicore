use super::*;

#[test]
fn exact_short_and_retained_response_ownership() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let plan = response::work_plan(
        &base,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        grid(),
    )
    .unwrap();
    let short = Ctx::new().with_memory_limit(plan.construction_bytes - 1);
    assert_eq!(
        Reference::new(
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
    let exact = Ctx::new().with_memory_limit(plan.construction_bytes);
    let r = Reference::new(
        &exact,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        functional(2),
        grid(),
    )
    .unwrap();
    assert!(r.integrator().integrator().points() <= plan.max_points);
    assert!(r.native_work_plan().construction_bytes <= plan.native.construction_bytes);
    drop(r);
    assert_eq!(exact.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(plan.memory_bytes);
    let r = Reference::new(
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
    let used = ctx.memory().used();
    let native = r.native_work_plan();
    let free = ctx.memory().limit() - used;
    assert!(free >= native.directional_bytes);
    let held = ctx
        .reserve_memory(free - native.directional_bytes + 1)
        .unwrap();
    assert_eq!(r.directional(&D).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    let out = r.directional(&D).unwrap();
    assert_eq!(ctx.memory().used(), used + native.response_output_bytes);
    drop(r);
    assert_eq!(ctx.memory().used(), native.response_output_bytes);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
}

/// Paired iron has reviewed grid data since the grid reached krypton
/// (2026-10-20), so its response is planned; invalid controls still fail
/// before construction.
#[test]
fn paired_fe_is_planned_and_invalid_controls_fail_before_construction() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse("Fe 0 0 0", qemicore_mol::io::Format::Xyz, 0, 5).unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    assert!(
        response::work_plan(
            &ctx,
            &m,
            pair.basis(),
            &sites,
            settings(),
            Spin::Unrestricted,
            grid()
        )
        .is_ok()
    );
    let m = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut bad = grid();
    bad.radial = 0;
    assert!(
        response::work_plan(
            &ctx,
            &m,
            pair.basis(),
            &sites,
            settings(),
            Spin::Restricted,
            bad
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        Reference::new(
            &ctx,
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
        "CANCELLED"
    );
}
