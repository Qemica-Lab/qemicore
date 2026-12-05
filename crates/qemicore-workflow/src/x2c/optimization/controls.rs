use super::{JobSpec, Result, invalid, requested};
use qemicore_common::schema::job::OptSpec;
use qemicore_mol::Molecule;

pub(in crate::x2c) fn validate(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        if spec.engine.opt.is_some() {
            return Err(invalid("engine.opt", "requires an X2C optimization job"));
        }
        return Ok(());
    }
    if spec.task.charges.is_some()
        || spec.task.bader.is_some()
        || spec.task.bader_convergence.is_some()
    {
        return Err(invalid(
            "task.charges",
            "X2C optimization does not combine population analysis",
        ));
    }
    if let Some(o) = &spec.engine.opt
        && (o
            .coordinates
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("cartesian"))
            || o.bonds.is_some()
            || o.fragment_completion.is_some()
            || o.linear_bends.is_some()
            || o.reset_interval.is_some()
            || o.follow.is_some()
            || o.scf_start.is_some()
            || o.recompute_hessian.is_some()
            || o.max_cycles.is_some_and(|n| n > 256)
            || o.constraints.as_ref().is_some_and(|rows| {
                rows.len() > 96 || rows.iter().any(|c| c.kind.len() > 16 || c.atoms.len() > 4)
            }))
    {
        return Err(invalid(
            "engine.opt",
            "requires Cartesian controls, at most 256 cycles and 3N bond/angle/dihedral constraints; internal coordinates and saddle controls are unsupported",
        ));
    }
    Ok(())
}

pub(super) fn settings(spec: &JobSpec) -> Result<qemicore_opt::Settings> {
    crate::settings::resolve_opt(spec)?.ok_or_else(|| invalid("engine.opt", "requires optimize"))
}

pub(in crate::x2c) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    let s = settings(spec)?;
    let native = crate::settings::resolve_constraints(spec)?;
    let mut constraints = spec
        .engine
        .opt
        .as_ref()
        .and_then(|o| o.constraints.clone())
        .unwrap_or_default();
    for (row, c) in constraints.iter_mut().zip(&native) {
        row.kind = c.kind().into();
        if row.value.is_none() {
            row.value = Some(crate::settings::constraint_display(c, c.target()));
        }
    }
    spec.engine.opt = Some(OptSpec {
        coordinates: Some("cartesian".into()),
        verify: Some(super::verification_requested(spec)),
        constraints: (!constraints.is_empty()).then_some(constraints),
        max_cycles: Some(
            u32::try_from(s.max_cycles).map_err(|_| invalid("engine.opt", "cycle overflow"))?,
        ),
        max_force: Some(s.max_force),
        rms_force: Some(s.rms_force),
        max_displacement: Some(s.max_displacement),
        rms_displacement: Some(s.rms_displacement),
        trust_radius: Some(s.trust_radius),
        max_trust: Some(s.max_trust),
        ..OptSpec::default()
    });
    crate::settings::resolve_constraints(spec)?;
    Ok(())
}

pub(in crate::x2c) fn validate_molecule(spec: &JobSpec, mol: &Molecule) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if mol.len() > 32 {
        return Err(invalid(
            "mol",
            "X2C optimization retains the 32-atom analytic-gradient limit",
        ));
    }
    let constraints =
        qemicore_opt::Constraints::new(crate::settings::resolve_constraints(spec)?, mol)?;
    if constraints.items().len() > 3 * mol.len() {
        return Err(invalid(
            "engine.opt.constraints",
            "requires at most 3N constraints",
        ));
    }
    Ok(())
}
