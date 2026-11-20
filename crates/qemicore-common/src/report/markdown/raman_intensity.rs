//! A view of the two absolute cross-section conventions, never a recomputation.
use crate::schema::raman::{RamanIntensityBlock, RamanIntensityChannel};
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, report: &RamanIntensityBlock) {
    out.push_str("### Harmonic Raman cross sections\n\n");
    let _ = writeln!(
        out,
        "Method `{}`. Vacuum laser wavelength `{:.6}` nm; population temperature `{:.6}` K. Incident energy `{:.9e}` Hartree; thermal energy `{:.9e}` Hartree.\n",
        report.method,
        report.laser_wavelength_nm,
        report.temperature_kelvin,
        report.incident_energy_hartree,
        report.thermal_energy_hartree
    );
    let _ = writeln!(out, "Geometry: {}.\n", report.geometry);
    out.push_str("| mode | channel | scattered energy / Hartree | power cross section / m^2 sr^-1 | photon cross section / m^2 sr^-1 |\n|---:|---|---:|---:|---:|\n");
    for (index, line) in report.lines.iter().enumerate() {
        if let Some(line) = line {
            channel(out, index + 1, "Stokes", line.stokes);
            channel(out, index + 1, "anti-Stokes", Some(line.anti_stokes));
        } else {
            let _ = writeln!(
                out,
                "| `{}` | not a positive-frequency band | — | — | — |",
                index + 1
            );
        }
    }
    out.push_str("\nPower is scattered power per incident irradiance; photon is scattered photon rate per incident photon flux. These are differential cross sections, not measured counts. Static off-resonant double-harmonic vibrational envelopes only; no resonance, rotational lines, broadening, apparatus response or calibrated intensity uncertainty. Conditions do not reweight the reported activities, IR or thermochemistry.\n\n");
}

fn channel(out: &mut String, mode: usize, name: &str, value: Option<RamanIntensityChannel>) {
    if let Some(value) = value {
        let _ = writeln!(
            out,
            "| `{mode}` | {name} | `{:.9e}` | `{:.9e}` | `{:.9e}` |",
            value.scattered_energy_hartree, value.power_m2_sr, value.photon_m2_sr
        );
    } else {
        let _ = writeln!(
            out,
            "| `{mode}` | {name}: energetically closed | — | — | — |"
        );
    }
}
