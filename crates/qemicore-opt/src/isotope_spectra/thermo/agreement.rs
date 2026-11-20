use super::{Ctx, Partition, Result, Settings, Spectrum, finite, rrho, unreachable};

/// Maximum measured component deviations from one orbit's canonical member.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitAgreement {
    /// Original assignment index of the canonical representative.
    pub representative: usize,
    /// Maximum absolute sorted-mode difference, cm^-1; sign branches must match.
    pub frequency_difference_cm1: f64,
    /// Maximum normalized principal-moment difference.
    pub inertia_relative_difference: f64,
    /// Maximum absolute ZPE/U/H/G correction difference, Hartree.
    pub energy_difference_hartree: f64,
    /// Maximum absolute difference in any entropy term, Hartree/K.
    pub entropy_difference_hartree_per_kelvin: f64,
}

pub(super) fn check(
    ctx: &Ctx,
    source: &Spectrum,
    partition: &Partition<'_>,
    components: &[rrho::Thermochemistry],
    settings: Settings,
) -> Result<Vec<OrbitAgreement>> {
    let mut evidence = Vec::with_capacity(partition.orbits().len());
    for (index, orbit) in partition.orbits().iter().enumerate() {
        ctx.progress(Some(index as u64), None, None);
        ctx.check_cancelled()?;
        let reference = &components[orbit.representative];
        let waves = &source.components()[orbit.representative]
            .vibrations
            .wavenumbers;
        let mut item = OrbitAgreement {
            representative: orbit.representative,
            frequency_difference_cm1: 0.,
            inertia_relative_difference: 0.,
            energy_difference_hartree: 0.,
            entropy_difference_hartree_per_kelvin: 0.,
        };
        for &member in &orbit.members {
            ctx.check_cancelled()?;
            let component = &components[member];
            for (&a, &b) in source.components()[member]
                .vibrations
                .wavenumbers
                .iter()
                .zip(waves)
            {
                if (a > 0.) != (b > 0.) || (a < 0.) != (b < 0.) {
                    return Err(unreachable(
                        "consistent isotope species mode signs",
                        format!(
                            "assignment {member} and representative {} have different signed branches",
                            orbit.representative
                        ),
                    ));
                }
                item.frequency_difference_cm1 =
                    item.frequency_difference_cm1.max(finite((a - b).abs())?);
            }
            let scale = reference.inertia[2].abs().max(component.inertia[2].abs());
            if scale > 0. {
                for (a, b) in component.inertia.iter().zip(reference.inertia) {
                    item.inertia_relative_difference = item
                        .inertia_relative_difference
                        .max(finite((a / scale - b / scale).abs())?);
                }
            }
            for (a, b) in energies(component).into_iter().zip(energies(reference)) {
                item.energy_difference_hartree =
                    item.energy_difference_hartree.max(finite((a - b).abs())?);
            }
            for (a, b) in entropies(component).into_iter().zip(entropies(reference)) {
                item.entropy_difference_hartree_per_kelvin = item
                    .entropy_difference_hartree_per_kelvin
                    .max(finite((a - b).abs())?);
            }
        }
        for (label, value, tolerance) in [
            (
                "frequency",
                item.frequency_difference_cm1,
                settings.frequency_tolerance_cm1,
            ),
            (
                "inertia",
                item.inertia_relative_difference,
                settings.inertia_relative_tolerance,
            ),
            (
                "energy",
                item.energy_difference_hartree,
                settings.energy_tolerance_hartree,
            ),
            (
                "entropy",
                item.entropy_difference_hartree_per_kelvin,
                settings.entropy_tolerance_hartree_per_kelvin,
            ),
        ] {
            if value > tolerance {
                return Err(unreachable(
                    "consistent isotope species corrections",
                    format!("orbit {index}: {label} deviation {value:e} exceeds {tolerance:e}"),
                ));
            }
        }
        evidence.push(item);
    }
    Ok(evidence)
}

fn energies(c: &rrho::Thermochemistry) -> [f64; 4] {
    [c.zero_point_energy, c.thermal_energy, c.enthalpy, c.gibbs]
}
fn entropies(c: &rrho::Thermochemistry) -> [f64; 4] {
    [
        c.entropy.translational,
        c.entropy.rotational,
        c.entropy.vibrational,
        c.entropy.electronic,
    ]
}
