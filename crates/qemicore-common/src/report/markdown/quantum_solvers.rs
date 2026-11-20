//! Report sections of the quantum solver steps inside classical workflows
//! (research track): the finite-temperature DMFT loop's temperature and
//! terms, the plane-wave point-defect embedding, the bosonic simulation and
//! wavepacket of an anharmonic job, and the boson-sampled vibronic profile.
//!
//! Views of their blocks and of nothing else; every block carries the
//! solver registry's record of its selection, which is quoted as written.

use std::fmt::Write as _;

use crate::schema::lattice_model::ModelDmft;
use crate::schema::quantum_solvers::{
    AnharmonicQuantumInfo, PlaneWaveQdet, QdetSolved, SolverErrorTerm, VibronicQuantum,
    WavepacketInfo,
};

fn terms(out: &mut String, list: &[SolverErrorTerm]) {
    if list.is_empty() {
        return;
    }
    out.push_str("| term | value | unit | basis |\n|---|---:|---|---|\n");
    for term in list {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            term.name,
            term.value
                .map_or_else(|| "—".to_owned(), |v| format!("`{v:.3e}`")),
            term.unit,
            term.basis
        );
    }
    out.push('\n');
}

/// The finite-temperature part of a DMFT block; nothing for a
/// zero-temperature one.
pub(super) fn dmft(out: &mut String, block: &ModelDmft) {
    let Some(temperature) = &block.temperature else {
        return;
    };
    let _ = writeln!(
        out,
        "Finite temperature: β = `{}`, T = `{:.6e}`{} ({}). Impurity solver: {}.\n",
        temperature.beta,
        temperature.temperature,
        temperature
            .kelvin
            .map_or_else(String::new, |k| format!(" = `{k}` K")),
        temperature.library,
        block.solver.as_deref().unwrap_or("—")
    );
    terms(out, &block.errors);
}

fn state_rows(out: &mut String, states: &[crate::schema::quantum_solvers::QdetState]) {
    out.push_str(
        "| state | E / Eh | excitation / eV | ⟨S²⟩ | 2S+1 |\n|---:|---:|---:|---:|---:|\n",
    );
    for (i, state) in states.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {i} | `{:.6}` | `{:.4}` | `{:.4}` | {} |",
            state.energy_ha,
            state.excitation_ev,
            state.spin_squared,
            state
                .multiplicity
                .map_or_else(|| "—".to_owned(), |m| m.to_string())
        );
    }
    out.push('\n');
}

fn solved(out: &mut String, label: &str, block: &QdetSolved) {
    let _ = writeln!(
        out,
        "{label} interaction (`{}`), solved by {}:\n",
        block.screening, block.solver
    );
    state_rows(out, &block.states);
    for sector in &block.spin_sectors {
        let _ = writeln!(
            out,
            "{label} interaction, sector (Nα, Nβ) = (`{}`, `{}`), solved by {}; excitation \
             energies from the lowest `S_z = 0` state:\n",
            sector.alpha, sector.beta, sector.solver
        );
        state_rows(out, &sector.states);
    }
    if let Some(exact) = &block.exact {
        let _ = writeln!(
            out,
            "{label} interaction: exact double counting at the G₀W₀ level (`{}`), the \
             self-energy a closed-form sum over the `{}` RPA poles of the computed bands \
             (lowest excitation `{:.6}` Eh), static at the quasiparticle energies. Smallest \
             quasiparticle weight `{:.4}`; nearest pole {}; largest change of the one-body \
             term from the Hartree–Fock double counting `{:.3e}` Eh.\n",
            block.double_counting.as_deref().unwrap_or("exact_g0w0"),
            exact.transitions,
            exact.lowest_excitation_ha,
            exact.smallest_weight,
            exact.pole_distance_ha.map_or_else(
                || "none (no environment)".to_owned(),
                |d| format!("`{d:.3e}` Eh away")
            ),
            exact.hartree_fock_difference_ha
        );
        out.push_str(
            "| orbital | ε(KS) / Eh | Σx / Eh | v_xc / Eh | Σc(E) / Eh | E(QP) / Eh | Z |\n\
             |---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for q in &exact.quasiparticles {
            let _ = writeln!(
                out,
                "| {} | `{:.6}` | `{:.6}` | `{:.6}` | `{:.6}` | `{:.6}` | `{:.4}` |",
                q.orbital,
                q.reference_ha,
                q.exchange_ha,
                q.potential_ha,
                q.correlation_ha,
                q.energy_ha,
                q.weight
            );
        }
        out.push('\n');
    }
}

/// Quantum defect embedding (`plane_wave.qdet`).
pub(super) fn qdet(out: &mut String, block: &PlaneWaveQdet) {
    out.push_str("### Quantum defect embedding (research track)\n\n");
    let what = block.substituent.map_or_else(
        || format!("vacancy at site {}", block.site),
        |z| {
            format!(
                "substitution of Z = {} by Z = {z} at site {}",
                block.host, block.site
            )
        },
    );
    let _ = writeln!(
        out,
        "{what} in a {}×{}×{} supercell of `{}` atoms, charge `{}`; supercell energy `{:.8}` Eh. \
         Active orbitals `{:?}` (`{}` electrons), sphere `{}` Bohr, threshold `{}`, `{}` \
         screening transitions.\n",
        block.supercell[0],
        block.supercell[1],
        block.supercell[2],
        block.atoms,
        block.charge,
        block.total_energy_ha,
        block.active,
        block.active_electrons,
        block.radius_bohr,
        block.threshold,
        block.screening_transitions
    );
    solved(out, "Bare", &block.bare);
    if let Some(screened) = &block.screened {
        solved(out, "Screened", screened);
    }
    if let Some(head) = &block.head {
        let _ = writeln!(
            out,
            "Screened head: the `G = 0` term of the screened interaction is the Madelung \
             constant of `4π/(q·ε·q)`, ξ_ε = `{:.8}` Eh, in place of the supercell's ξ = \
             `{:.8}` Eh; ε from `{}` transitions with local fields inside `{}` Eh, principal \
             values `{:.6}`, `{:.6}`, `{:.6}` (this repository's own convention; the wings \
             coupling the head to the body are dropped).\n",
            head.xi_screened_ha,
            head.xi_ha,
            head.transitions,
            head.cutoff_ha,
            head.principal[0],
            head.principal[1],
            head.principal[2]
        );
        out.push_str("| ε | x | y | z |\n|---|---:|---:|---:|\n");
        for (axis, row) in ["x", "y", "z"].iter().zip(&head.tensor) {
            let _ = writeln!(
                out,
                "| {axis} | `{:.6}` | `{:.6}` | `{:.6}` |",
                row[0], row[1], row[2]
            );
        }
        out.push('\n');
    }
    for choice in &block.choices {
        let _ = writeln!(out, "- Solver selection: {choice}");
    }
    out.push('\n');
    terms(out, &block.errors);
}

fn quantum(out: &mut String, block: &AnharmonicQuantumInfo) {
    out.push_str("### Bosonic Hamiltonian simulation (research track)\n\n");
    let _ = writeln!(
        out,
        "Selection: {}. Library verdict: {}.\n",
        block.choice, block.library_verdict
    );
    out.push_str("| mode | solver ν / cm⁻¹ | VCI ν / cm⁻¹ |\n|---:|---:|---:|\n");
    for (i, (q, c)) in block
        .fundamentals
        .iter()
        .zip(&block.vci_fundamentals)
        .enumerate()
    {
        let _ = writeln!(out, "| {i} | `{q:.3}` | `{c:.3}` |");
    }
    let r = &block.resource;
    let _ = writeln!(
        out,
        "\nFault-tolerant cost of the {}-encoded operator (`{}` qubits, `{}` Pauli terms) at \
         `{}` cm⁻¹ resolution: `{}` Trotter steps (order {}), `{}` rotations, `{}` T gates.\n",
        r.encoding, r.qubits, r.terms, r.resolution, r.steps, r.order, r.rotations, r.t_count
    );
    terms(out, &block.errors);
}

fn wavepacket(out: &mut String, block: &WavepacketInfo) {
    let _ = writeln!(
        out,
        "### Wavepacket along mode {} ({})\n",
        block.mode, block.track
    );
    let _ = writeln!(
        out,
        "Selection: {}. `{}` grid qubits, step `{:.4e}` cm × `{}`; final ⟨q⟩ `{:.4}`, norm \
         `{:.12}`, |⟨ψ(0)|ψ(t)⟩| at the end `{:.6}`{}.\n",
        block.choice,
        block.qubits,
        block.time_step,
        block.steps,
        block.final_position,
        block.final_norm,
        block.autocorrelation.last().copied().unwrap_or(f64::NAN),
        block
            .classical_deviation
            .map_or_else(String::new, |d| format!(
                "; largest difference from the split-operator `{d:.2e}`"
            ))
    );
    terms(out, &block.errors);
}

/// The quantum sections of an anharmonic block.
pub(super) fn anharmonic(out: &mut String, block: &crate::schema::result::AnharmonicInfo) {
    if let Some(found) = &block.quantum {
        quantum(out, found);
    }
    if let Some(found) = &block.wavepacket {
        wavepacket(out, found);
    }
}

/// The boson-sampled vibronic profile (`vibronic.quantum`).
pub(super) fn vibronic(out: &mut String, block: &VibronicQuantum) {
    out.push_str("### Boson-sampled profile (research track)\n\n");
    let _ = writeln!(
        out,
        "Selection: {}. Library verdict: {}. Bin width `{}` cm⁻¹, seed `{}`, samples {}; \
         largest bin difference from the exact profile `{:.3e}`, overflow `{:.3e}`.\n",
        block.choice,
        block.library_verdict,
        block.bin_width,
        block.seed,
        block
            .samples
            .map_or_else(|| "— (exact profile)".to_owned(), |s| format!("`{s}`")),
        block.largest_bin_deviation,
        block.overflow
    );
    if let Some(device) = &block.photonic {
        let _ = writeln!(
            out,
            "Photonic device: `{}` modes, largest squeezing `{:.2}` dB, `{:.3}` mean photons per \
             shot, `{}` samples for the sampler's histogram guarantee.\n",
            device.modes, device.max_squeezing_db, device.mean_photons, device.samples
        );
    }
    terms(out, &block.errors);
}
