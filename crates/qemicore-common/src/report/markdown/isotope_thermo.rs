use crate::schema::isotope::spectrum::thermo::IsotopeThermoBlock;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, result: &IsotopeThermoBlock) {
    out.push_str("## Fixed-composition isotope mixture thermochemistry\n\n");
    let _ = writeln!(
        out,
        "`{}` ordered assignments in `{}` proper-action species; `{}` full proper operations and `{}` local harmonic checks. `{}` additional SCFs.\n",
        result.components.len(),
        result.species.len(),
        result.operations.len(),
        result.model_checks.len(),
        result.additional_scf_evaluations
    );
    if let Some(c) = result.components.first() {
        let _ = writeln!(
            out,
            "Common temperature `{:.2}` K and total pressure `{:.2}` Pa; `{}` native vibrational entropy. Electronic energy `{:.10}` Eh is separate; the primary-reference thermochemistry is unchanged.\n",
            c.correction.temperature,
            c.correction.pressure,
            c.correction.entropy_model,
            result.reference_energy_hartree
        );
    }
    out.push_str("| mixture correction | value |\n|---|---:|\n");
    let c = result.correction;
    for (name, value, unit) in [
        ("zero-point energy", c.zero_point_energy, "Eh"),
        ("U - E_elec", c.thermal_energy, "Eh"),
        ("H - E_elec", c.enthalpy, "Eh"),
        ("G - E_elec", c.gibbs, "Eh"),
        (
            "weighted translational entropy",
            c.entropy_translational,
            "Eh/K",
        ),
        ("weighted rotational entropy", c.entropy_rotational, "Eh/K"),
        (
            "weighted vibrational entropy",
            c.entropy_vibrational,
            "Eh/K",
        ),
        ("weighted electronic entropy", c.entropy_electronic, "Eh/K"),
        ("species mixing entropy (once)", c.entropy_mixing, "Eh/K"),
        ("total entropy", c.entropy, "Eh/K"),
    ] {
        let _ = writeln!(out, "| {name} | `{value:.10e}` {unit} |");
    }
    let warnings: usize = result.components.iter().map(|c| c.warnings.len()).sum();
    let _ = writeln!(
        out,
        "\n`{warnings}` component warnings retained. Complete permutations, maps/stabilizers, probabilities, actual-mass thermal components/inertia, soft-mode warnings and numerical model/agreement evidence are in `freq_analytic.isotope_thermo`; original modes and licensed source attribution remain in sibling `isotope_spectrum`.\n\n{}\n",
        result.model_note
    );
}
