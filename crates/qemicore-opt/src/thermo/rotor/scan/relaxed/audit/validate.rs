use super::{Scan, finite, invalid};
use crate::{Constraint, Constraints, constraints::ENFORCE_TOLERANCE, internal};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::molecule::validate_masses;
use std::f64::consts::{PI, TAU};

// Native source bookkeeping uses an exact copy and an exact subtraction, not
// independently approximated electronic quantities. Do not loosen this gate.
#[allow(clippy::float_cmp)]
pub(super) fn source(ctx: &Ctx, scan: &Scan, masses: &[f64]) -> Result<()> {
    super::super::workspace_bytes(scan.settings)?;
    if let Some(policy) = scan.resolution {
        policy.validate(scan.settings.optimization.max_cycles)?;
    }
    let n = scan.settings.scan.points;
    if scan.training.len() != n || scan.midpoints.len() != n {
        return Err(invalid(
            "source must contain the complete training and midpoint grids",
        ));
    }
    let first = &scan.training[0];
    let molecule = &first.molecule;
    if !(4..=internal::MAX_ATOMS).contains(&molecule.len()) {
        return Err(invalid("expected 4..=32 source atoms"));
    }
    validate_masses(molecule, masses)?;
    if scan.reference_energy.as_hartree() != first.energy.as_hartree() {
        return Err(invalid(
            "source reference must equal its zero-displacement energy",
        ));
    }
    let points = scan
        .training
        .iter()
        .enumerate()
        .map(|(i, p)| (p, TAU * i as f64 / n as f64))
        .chain(
            scan.midpoints
                .iter()
                .enumerate()
                .map(|(i, p)| (p, TAU * (i as f64 + 0.5) / n as f64)),
        )
        .chain(std::iter::once((&scan.closure, TAU)));
    for (point, displacement) in points {
        let m = &point.molecule;
        m.validate()?;
        if m.len() != molecule.len()
            || m.charge != molecule.charge
            || m.multiplicity != molecule.multiplicity
            || m.atoms.iter().zip(&molecule.atoms).any(|(a, b)| a.z != b.z)
            || point.gradient.len() != m.len()
            || point.gradient.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "source molecular identity or raw gradient is inconsistent",
            ));
        }
        let relative = finite(point.energy.as_hartree() - scan.reference_energy.as_hartree())?;
        if point.relative_energy.as_hartree() != relative
            || finite(point.displacement.as_radians() - displacement)?.abs() > 1e-12
        {
            return Err(invalid(
                "source relative energy or grid displacement is inconsistent",
            ));
        }
        let held = Constraint::Dihedral {
            atoms: scan.torsion,
            target: point.target.as_radians(),
        };
        Constraints::new(vec![held], m)?;
        internal::Coordinates::new(ctx, m, vec![internal::Primitive::Dihedral(scan.torsion)])?;
        // Check geometry as well as metadata; wrapped progression crosses +/-pi.
        let expected = first.target.as_radians() + displacement;
        let progression = (finite(held.value(m) - expected)? + PI).rem_euclid(TAU) - PI;
        if finite(held.residual(m))?.abs() > ENFORCE_TOLERANCE
            || progression.abs() > ENFORCE_TOLERANCE
        {
            return Err(invalid(
                "source held geometry or absolute-dihedral progression is inconsistent",
            ));
        }
    }
    Ok(())
}
