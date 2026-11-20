//! The plane-wave block of a report: what a `PW-DFT` cell job adds to the
//! result table and below it.
//!
//! A view of [`PlaneWaveResult`] and of nothing else. Arrays that are data —
//! eigenvalues at every k point, a band structure, a density of states, the
//! matrices of a downfolded model — stay in the canonical payload; what is
//! rendered is what a reader decides from: which energy was reported and why,
//! the decomposition, the gap, the forces and stress, every rung of a ladder
//! and every typed error term of a model.

use std::fmt::Write as _;

use crate::schema::cell::{
    CellRelaxation, DfptPhononResult, DielectricResult, DownfoldResult, DownfoldSpectral,
    PhononModes, PhononResult, PlaneWaveDownfoldingTerm, PlaneWaveFixedPotential, PlaneWaveGap,
    PlaneWaveLadder, PlaneWaveLadderAxis, PlaneWaveResult, PlaneWaveSolvation,
};
use crate::units::HARTREE_PER_EV;

fn ev(hartree: f64) -> f64 {
    hartree / HARTREE_PER_EV
}

/// The rows the block adds to the result table.
pub(super) fn rows(out: &mut String, block: &PlaneWaveResult) {
    let e = &block.energies;
    let _ = writeln!(out, "| E(internal) | `{:.10}` | Eh | |", e.total);
    let _ = writeln!(out, "| F = E − σS | `{:.10}` | Eh | |", e.free);
    let _ = writeln!(out, "| E(σ→0) | `{:.10}` | Eh | |", e.zero_width);
    if let Some(x) = &block.exchange {
        let _ = writeln!(
            out,
            "| E(exact exchange) | `{:.10}` | Eh | |",
            e.exact_exchange
        );
        let _ = writeln!(
            out,
            "| outer cycles ({}) | `{}` | | |",
            x.application,
            x.cycles.len()
        );
    }
    for (spin, level) in block.fermi_levels_ha.iter().enumerate() {
        let _ = writeln!(out, "| E_F[{spin}] | `{level:.8}` | Eh | |");
    }
    if let Some(m) = &block.magnetisation {
        let _ = writeln!(out, "| ∫(ρ↑−ρ↓) | `{:.6}` | μ_B | |", m.total);
        let _ = writeln!(out, "| ∫\\|ρ↑−ρ↓\\| | `{:.6}` | μ_B | |", m.absolute);
    }
}

fn gaps(out: &mut String, sampled: &str, gaps: &[PlaneWaveGap], note: Option<&str>) {
    for gap in gaps {
        if gap.metallic {
            let _ = writeln!(
                out,
                "Spin channel `{}`: the band edges overlap on the {sampled} (valence maximum \
                 `{:.6}` Eh at point `{}`, conduction minimum `{:.6}` Eh at point `{}`).",
                gap.spin,
                gap.valence_maximum_ha,
                gap.valence_kpoint,
                gap.conduction_minimum_ha,
                gap.conduction_kpoint
            );
        } else {
            let _ = writeln!(
                out,
                "Spin channel `{}`: {} gap `{:.4}` eV over the {sampled} (valence maximum at \
                 point `{}`, conduction minimum at point `{}`); smallest direct gap `{:.4}` eV \
                 at point `{}`. An extremum between sampled points is not found.",
                gap.spin,
                if gap.indirect { "indirect" } else { "direct" },
                ev(gap.indirect_ha),
                gap.valence_kpoint,
                gap.conduction_kpoint,
                ev(gap.direct_ha),
                gap.direct_kpoint
            );
        }
    }
    if let Some(note) = note {
        let _ = writeln!(out, "No band gap is reported: {note}.");
    }
    out.push('\n');
}

fn ladder(out: &mut String, ladder: &PlaneWaveLadder) {
    out.push_str("### Convergence ladder\n\n");
    let _ = writeln!(
        out,
        "Target `{}` meV/atom on the free energy, `{}` atoms; each axis must change by no \
         more than `{}` meV/atom between its last two rungs. {} of {} planned rungs were run; \
         the target was {}. Nothing is extrapolated: the last rung's own distance from \
         convergence is not known.\n",
        ladder.target_mev_per_atom,
        ladder.atoms,
        ladder.axis_share_mev_per_atom,
        ladder.rungs.len(),
        ladder.planned.len(),
        if ladder.reached {
            "reached"
        } else {
            "**not reached**"
        }
    );
    out.push_str(
        "| rung | axis | cutoff / Eh | mesh | k points | plane waves | F / Eh | step / meV·atom⁻¹ | cycles |\n|---:|---|---:|---|---:|---:|---:|---:|---:|\n",
    );
    for (index, rung) in ladder.rungs.iter().enumerate() {
        let axis = match rung.axis {
            PlaneWaveLadderAxis::Base => "base",
            PlaneWaveLadderAxis::Cutoff => "cutoff",
            PlaneWaveLadderAxis::Kmesh => "k mesh",
        };
        let step = rung
            .step_mev_per_atom
            .map_or_else(|| "—".to_string(), |s| format!("`{s:.4}`"));
        let _ = writeln!(
            out,
            "| {index} | {axis} | `{}` | {}×{}×{} | {} | {} | `{:.10}` | {step} | {} |",
            rung.cutoff_ha,
            rung.divisions[0],
            rung.divisions[1],
            rung.divisions[2],
            rung.kpoints,
            rung.plane_waves,
            rung.free_ha,
            rung.cycles
        );
    }
    out.push('\n');
}

#[allow(clippy::too_many_lines)] // One paragraph or table per member of the model, in its order.
fn downfold(out: &mut String, model: &DownfoldResult) {
    out.push_str("### Downfolded model\n\n");
    let _ = writeln!(
        out,
        "`{}` Wannier function{} from an {} band group of `{}` bands on a {}×{}×{} mesh, \
         holding `{:.6}` electrons per cell. Localisation {} in `{}` steps: total spread \
         `{:.6}` → `{:.6}` Bohr² (invariant `{:.6}`, off-diagonal `{:.6}`, diagonal `{:.6}`).\n",
        model.wannier,
        if model.wannier == 1 { "" } else { "s" },
        model.subspace,
        model.bands,
        model.mesh[0],
        model.mesh[1],
        model.mesh[2],
        model.filling,
        if model.localisation.converged {
            "converged"
        } else {
            "**did not converge**"
        },
        model.localisation.steps,
        model.localisation.initial_spread_bohr2,
        model.localisation.final_spread_bohr2,
        model.spread.invariant,
        model.spread.off_diagonal,
        model.spread.diagonal
    );
    if let Some(d) = &model.disentanglement {
        let _ = writeln!(
            out,
            "Disentanglement {} in `{}` iterations: Ω_I = `{:.6}` Bohr², subspace \
             orthonormal to `{:.1e}`.\n",
            if d.converged {
                "converged"
            } else {
                "**did not converge**"
            },
            d.iterations,
            d.invariant_spread_bohr2,
            d.orthonormality
        );
    }
    out.push_str("| function | centre x / Bohr | y | z | spread / Bohr² | H_ii(0) / Eh |");
    let onsite = model.hubbard.u_ha.as_ref();
    if onsite.is_some() {
        out.push_str(" U_ii / Eh |");
    }
    out.push_str("\n|---:|---:|---:|---:|---:|---:|");
    if onsite.is_some() {
        out.push_str("---:|");
    }
    out.push('\n');
    for (n, (centre, spread)) in model
        .centres_bohr
        .iter()
        .zip(&model.spreads_bohr2)
        .enumerate()
    {
        let _ = write!(
            out,
            "| {n} | `{:.6}` | `{:.6}` | `{:.6}` | `{spread:.6}` | `{:.8}` |",
            centre[0],
            centre[1],
            centre[2],
            model
                .hubbard
                .energies_ha
                .get(n)
                .copied()
                .unwrap_or(f64::NAN)
        );
        if let Some(u) = onsite {
            let _ = write!(out, " `{:.8}` |", u.get(n).copied().unwrap_or(f64::NAN));
        }
        out.push('\n');
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "`H(R)` on `{}` lattice vectors, Hermitian to `{:.1e}` Eh; its largest element falls \
         from `{:.3e}` Eh at `{:.3}` Bohr to `{:.3e}` Eh at `{:.3}` Bohr.\n",
        model.lattice_vectors,
        model.hermiticity_ha,
        model.decay.first().map_or(f64::NAN, |d| d.largest_ha),
        model.decay.first().map_or(f64::NAN, |d| d.distance_bohr),
        model.decay.last().map_or(f64::NAN, |d| d.largest_ha),
        model.decay.last().map_or(f64::NAN, |d| d.distance_bohr)
    );
    if let Some(interactions) = &model.interactions {
        let j = model.wannier;
        let diagonal: Vec<f64> = (0..j)
            .filter_map(|i| interactions.density_ha.get(i * j + i).copied())
            .collect();
        let largest = |values: &[f64], diagonal: bool| {
            (0..j * j)
                .filter(|index| (index / j == index % j) == diagonal)
                .filter_map(|index| values.get(index).copied())
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let _ = writeln!(
            out,
            "Interactions (`{}`): largest on-site U `{:.6}` Eh, largest inter-orbital U′ \
             `{:.6}` Eh{}; `{}` inter-site vector{}. Madelung constant of the supercell \
             `{:.6}` Eh.",
            interactions.kind,
            diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            largest(&interactions.density_ha, false),
            if interactions.exchange_ha.is_empty() {
                String::new()
            } else {
                format!(
                    ", largest exchange J `{:.6}` Eh",
                    largest(&interactions.exchange_ha, false)
                )
            },
            interactions.intersite.len(),
            if interactions.intersite.len() == 1 {
                ""
            } else {
                "s"
            },
            interactions.madelung_ha
        );
        if let Some(screening) = &interactions.screening {
            let _ = writeln!(
                out,
                "Screened with `{}` bands and a dielectric cutoff of `{}` Eh{}.{}",
                screening.bands,
                screening.cutoff_ha,
                if screening.equals_rpa {
                    "; no transition was removed, so this is the RPA interaction"
                } else {
                    ""
                },
                match (
                    &screening.long_wavelength,
                    &screening.thomas_fermi,
                    screening.head_excess_ha,
                ) {
                    (None, None, Some(excess)) => format!(
                        " The `Q = 0` term is left unscreened; the engine estimates that it \
                         leaves `{excess:.6}` Eh in every density–density element."
                    ),
                    _ => String::new(),
                }
            );
            if let Some(limit) = &screening.long_wavelength {
                let p = limit.principal;
                let q = limit.principal_without_local_fields;
                let _ = writeln!(
                    out,
                    "The `Q = 0` term is screened by the k·p limit `q → 0` of the constrained \
                     polarisation ({} velocity): principal values of the macroscopic tensor \
                     `{:.4}`, `{:.4}`, `{:.4}` with local fields and `{:.4}`, `{:.4}`, `{:.4}` \
                     without; Madelung constant `{:.6}` Eh bare and `{:.6}` Eh screened, so \
                     every density–density element moved by `{:.6}` Eh{}.",
                    limit.velocities,
                    p[0],
                    p[1],
                    p[2],
                    q[0],
                    q[1],
                    q[2],
                    limit.madelung_ha,
                    limit.screened_madelung_ha,
                    limit.shift_ha,
                    limit.spread_ha.map_or_else(
                        || "; the mesh has one point, so no spread is reported".to_string(),
                        |spread| format!(
                            "; screening it by the head at the shortest wavevectors of the \
                             mesh instead would differ by `{spread:.6}` Eh (a heuristic spread)"
                        )
                    )
                );
            }
            if let Some(metal) = &screening.thomas_fermi {
                let p = metal.plasma_principal_ha2;
                let _ = writeln!(
                    out,
                    "The `Q = 0` term of this metal is screened completely by its static \
                     (Thomas–Fermi) limit ({} velocity): squared plasma frequencies `{:.4e}`, \
                     `{:.4e}`, `{:.4e}` Eh², `{}` Fermi-surface states, `k_TF = {:.4}` bohr⁻¹; \
                     every density–density element moved by `{:.6}` Eh, and the `q = 0` term \
                     complete screening leaves out of the sum is `{:.6}` Eh (it falls as \
                     `1/N_k`){}.",
                    metal.velocities,
                    p[0],
                    p[1],
                    p[2],
                    metal.states,
                    metal.wavevector_per_bohr,
                    metal.shift_ha,
                    metal.cell_term_ha,
                    metal.spread_ha.map_or_else(String::new, |spread| format!(
                        "; screened by the head at the shortest wavevectors of the mesh \
                         instead it would be `{spread:.6}` Eh (a heuristic spread)"
                    ))
                );
            }
            if let Some(projected) = &screening.projected {
                let _ = writeln!(
                    out,
                    "Entangled subspace, screened by the weighted scheme of Şaşıoğlu, Friedrich \
                     and Blügel: bands {:?} carry weight in it, `{}` states lie partly in it and \
                     `{}` transitions were reduced but not removed.",
                    projected.bands, projected.mixed_states, projected.reduced_transitions
                );
            }
        }
        out.push('\n');
    }
    let h = &model.hubbard;
    let _ = writeln!(
        out,
        "Hubbard-class reduction: `{}` nearest-neighbour hopping{} kept at `{:.4}` Bohr; \
         dropped hoppings have norm `{:.3e}` Eh (largest `{:.3e}` Eh) and move a band by at \
         most `{:.3e}` Eh on the sampled points.\n",
        h.kept_hoppings,
        if h.kept_hoppings == 1 { "" } else { "s" },
        h.nearest_distance_bohr,
        h.dropped_hopping_norm_ha,
        h.dropped_hopping_max_ha,
        h.band_deviation_ha
    );
    out.push_str("| error term | value | unit | basis | detail |\n|---|---:|---|---|---|\n");
    for term in &model.errors {
        let value = term
            .value
            .map_or_else(|| "no number".to_string(), |v| format!("`{v:.6e}`"));
        let _ = writeln!(
            out,
            "| {} | {value} | {} | {} | {} |",
            term.name,
            term.unit,
            term.basis,
            term.detail.replace('|', "\\|")
        );
    }
    out.push('\n');
    for warning in &model.warnings {
        let _ = writeln!(out, "- model warning: {warning}");
    }
    if !model.warnings.is_empty() {
        out.push('\n');
    }
    if let Some(refusal) = &model.static_refusal {
        let _ = writeln!(
            out,
            "The static interaction of this metal was refused by the engine and the model \
             carries none: {refusal}\n"
        );
    }
    for axis in [&model.real_axis, &model.imaginary_axis]
        .into_iter()
        .flatten()
    {
        spectral(out, axis);
    }
    if !model.exports.is_empty() {
        let _ = writeln!(
            out,
            "Written beside this result: {}.\n",
            model.exports.join(", ")
        );
    }
}

/// The on-site element of the first function at every complex frequency;
/// every element is in the canonical payload.
fn spectral(out: &mut String, block: &DownfoldSpectral) {
    let _ = writeln!(
        out,
        "Screened interaction on the {} axis (`{}`{}, `{}` bands, dielectric cutoff `{}` Eh), \
         no analytic continuation; largest odd part `{:.2e}`, largest `|U_ij − U_ji|` \
         `{:.2e}` Eh{}.\n",
        block.axis,
        block.kind,
        block
            .broadening_ha
            .map_or_else(String::new, |eta| format!(", η = `{eta}` Eh")),
        block.bands,
        block.cutoff_ha,
        block.analytic.odd,
        block.analytic.asymmetry_ha,
        block.crossover_ha.map_or_else(String::new, |scale| format!(
            "; Drude crossover v_F q_min `{scale:.3e}` Eh"
        ))
    );
    out.push_str("| ω / Eh | Re U₀₀ / Eh | Im U₀₀ / Eh | Q = 0 term |\n|---:|---:|---:|---|\n");
    for point in &block.points {
        let _ = writeln!(
            out,
            "| `{}` | `{:.6}` | `{:.3e}` | {} |",
            point.frequency_ha,
            point
                .interactions
                .density_ha
                .first()
                .copied()
                .unwrap_or(f64::NAN),
            point
                .imaginary
                .density_ha
                .first()
                .copied()
                .unwrap_or(f64::NAN),
            point.dielectric.treatment
        );
    }
    out.push('\n');
    for warning in &block.warnings {
        let _ = writeln!(out, "- {} axis warning: {warning}", block.axis);
    }
    if !block.warnings.is_empty() {
        out.push('\n');
    }
}

/// The downfolding term of the budget: the model, its uncertainties and the
/// term.
fn downfolding(out: &mut String, term: &PlaneWaveDownfoldingTerm) {
    let _ = writeln!(
        out,
        "Downfolding term (budget): t = `{:.6}` ± `{:.3e}` Eh ({}), U = `{:.6}` ± `{:.3e}` Eh \
         ({}), propagated through {} by central differences, combined {}: `{:.3e}` Eh per site \
         over `{}` solver runs{}. It covers these parameter errors only, not the subspace \
         truncation.\n",
        term.hopping_ha,
        term.hopping_uncertainty_ha,
        term.hopping_source,
        term.u_ha,
        term.u_uncertainty_ha,
        term.u_source,
        term.solver,
        term.combination,
        term.term_ha,
        term.solves,
        term.kanamori.as_ref().map_or_else(String::new, |k| format!(
            "; U′ = `{:.6}` ± `{:.3e}` Eh and J = `{:.6}` ± `{:.3e}` Eh ({}), the elements \
             departing from their means by at most `{:.3e}` Eh",
            k.u_prime_ha,
            k.u_prime_uncertainty_ha,
            k.j_ha,
            k.j_uncertainty_ha,
            k.uncertainty_source,
            k.element_spread_ha
        ))
    );
}

/// The section the block adds below the result table, on a finished or a
/// failed job: a ladder that missed its target is evidence either way.
#[allow(clippy::too_many_lines)] // One paragraph or table per member of the block, in its order.
pub(super) fn detail(out: &mut String, block: &PlaneWaveResult) {
    out.push_str("## Plane-wave DFT\n\n");
    let _ = writeln!(
        out,
        "Functional `{}` at a cutoff of `{}` Eh on a {}×{}×{} mesh: `{}` k point{} after \
         reduction{}, at most `{}` plane waves, `{}` band{} in `{}` spin channel{}, `{}` \
         electrons, density grid {}×{}×{}. Self-consistency {} in `{}` cycles (last energy \
         change `{:.2e}` Eh, density residual `{:.2e}` e, direct minus Harris–Foulkes \
         `{:.2e}` Eh).\n",
        block.functional,
        block.cutoff_ha,
        block.divisions[0],
        block.divisions[1],
        block.divisions[2],
        block.kpoints.len(),
        if block.kpoints.len() == 1 { "" } else { "s" },
        block
            .symmetry_operations
            .map_or_else(String::new, |n| format!(" by `{n}` space-group operations")),
        block.plane_waves,
        block.bands,
        if block.bands == 1 { "" } else { "s" },
        block.spin_channels,
        if block.spin_channels == 1 { "" } else { "s" },
        block.electrons,
        block.grid[0],
        block.grid[1],
        block.grid[2],
        if block.converged {
            "converged"
        } else {
            "**did not converge**"
        },
        block.history.cycles,
        block.history.last_energy_change_ha,
        block.history.last_density_residual,
        block.history.harris_foulkes_gap_ha
    );
    let _ = writeln!(
        out,
        "**E** is `energies.{}`: {}.\n",
        block.reported, block.reported_because
    );
    out.push_str("| pseudopotential | valence charge | generated with | cutoff hints (low, normal, high) / Eh |\n|---|---:|---|---|\n");
    for p in &block.pseudopotentials {
        let hints = p.cutoff_hints_ha.map_or_else(
            || "none stated".to_string(),
            |[low, normal, high]| format!("{low}, {normal}, {high}"),
        );
        let _ = writeln!(
            out,
            "| {} | `{}` | {} | {hints} |",
            p.symbol, p.z_valence, p.functional
        );
    }
    out.push_str(
        "\nNorm-conserving, bundled. The pseudopotential error against an all-electron \
         calculation is not calibrated and is listed as omitted in the budget.\n\n",
    );
    let e = &block.energies;
    out.push_str("| term | Eh |\n|---|---:|\n");
    for (name, value) in [
        ("kinetic", e.kinetic),
        ("local pseudopotential (with G = 0)", e.local),
        ("  of which G = 0 (alpha Z)", e.alpha_z),
        ("nonlocal pseudopotential", e.nonlocal),
        ("Hartree", e.hartree),
        ("exchange–correlation", e.xc),
        ("ion–ion Ewald", e.ewald),
        ("Hubbard", e.hubbard),
        ("slab dipole correction", e.dipole),
        ("−σS", e.entropy),
        ("Harris–Foulkes", e.harris_foulkes),
    ] {
        let _ = writeln!(out, "| {name} | `{value:.10}` |");
    }
    if block.solvation.is_some() {
        let _ = writeln!(out, "| continuum solvation | `{:.10}` |", e.solvation);
    }
    out.push('\n');
    if let Some(solvent) = &block.solvation {
        solvation(out, solvent);
    }
    if let Some(record) = &block.fixed_potential {
        fixed_potential(out, record);
    }
    gaps(
        out,
        "self-consistent mesh",
        &block.gaps,
        block.gap_note.as_deref(),
    );
    if let Some(dipole) = block.slab_dipole {
        let _ = writeln!(
            out,
            "Slab dipole along the open direction: `{dipole:.6}` e·Bohr.\n"
        );
    }
    for shell in &block.hubbard {
        let _ = writeln!(
            out,
            "Hubbard shell on atom `{}` (l = `{}`, U = `{}` Eh): occupation {:?}, energy \
             `{:.8}` Eh.",
            shell.site, shell.l, shell.u_ha, shell.traces, shell.energy_ha
        );
    }
    if !block.hubbard.is_empty() {
        out.push('\n');
    }
    for warning in &block.warnings {
        let _ = writeln!(out, "- engine warning: {warning}");
    }
    if !block.warnings.is_empty() {
        out.push('\n');
    }
    if let Some(forces) = &block.forces {
        out.push_str("### Forces\n\n");
        out.push_str(
            "Hellmann–Feynman forces, the derivative of the reported energy; `gradient` in \
             the payload is their negative.\n\n| atom | F_x / Eh·Bohr⁻¹ | F_y | F_z |\n|---:|---:|---:|---:|\n",
        );
        for (atom, f) in forces.total.iter().enumerate() {
            let _ = writeln!(
                out,
                "| {atom} | `{:.8}` | `{:.8}` | `{:.8}` |",
                f[0], f[1], f[2]
            );
        }
        let _ = writeln!(
            out,
            "\nNet force `[{:.2e}, {:.2e}, {:.2e}]` Eh/Bohr: the residual of the real-space \
             exchange–correlation grid.\n",
            forces.net[0], forces.net[1], forces.net[2]
        );
    }
    if let Some(stress) = &block.stress {
        out.push_str("### Stress\n\n");
        out.push_str(
            "`(1/Ω) dE/dε` at a fixed set of integer reciprocal vectors, positive under \
             tension. No Pulay correction is applied or estimated.\n\n| | x | y | z |\n|---|---:|---:|---:|\n",
        );
        for (axis, row) in ["x", "y", "z"].iter().zip(stress.total_gpa) {
            let _ = writeln!(
                out,
                "| {axis} | `{:.6}` | `{:.6}` | `{:.6}` |",
                row[0], row[1], row[2]
            );
        }
        let _ = writeln!(
            out,
            "\nIn GPa. Pressure `{:.6}` GPa (`{:.6e}` Eh/Bohr³).\n",
            stress.pressure_gpa, stress.pressure_ha_per_bohr3
        );
        if let Some(x) = stress.exact_exchange {
            let _ = writeln!(
                out,
                "Exact-exchange part (diagonal) `{:.6e}`, `{:.6e}`, `{:.6e}` Eh/Bohr³, included \
                 above.\n",
                x[0][0], x[1][1], x[2][2]
            );
        }
    }
    if let Some(refusal) = &block.stress_refusal {
        let _ = writeln!(out, "No stress is reported: {refusal}\n");
    }
    if let Some(bands) = &block.band_structure {
        out.push_str("### Band structure\n\n");
        let _ = writeln!(
            out,
            "`{}` k point{} at fixed density{}, `{}` band{} each, eigenpairs converged to \
             `{:.1e}` Eh; path length `{:.6}` Bohr⁻¹. The eigenvalues are in the canonical \
             payload.\n",
            bands.kpoints.len(),
            if bands.kpoints.len() == 1 { "" } else { "s" },
            bands
                .standard_path
                .as_ref()
                .map_or_else(String::new, |name| format!(
                    " along the standard `{name}` path"
                )),
            bands
                .eigenvalues_ha
                .first()
                .and_then(|k| k.first())
                .map_or(0, Vec::len),
            if bands
                .eigenvalues_ha
                .first()
                .and_then(|k| k.first())
                .map_or(0, Vec::len)
                == 1
            {
                ""
            } else {
                "s"
            },
            bands.largest_residual_ha,
            bands.distance_per_bohr.last().copied().unwrap_or(0.0)
        );
        if !bands.labels.is_empty() {
            let labels: Vec<String> = bands
                .labels
                .iter()
                .map(|l| format!("{} at `{}`", l.label, l.index))
                .collect();
            let _ = writeln!(out, "Special points: {}.\n", labels.join(", "));
        }
        gaps(out, "path", &bands.gaps, bands.gap_note.as_deref());
    }
    if let Some(dos) = &block.dos {
        out.push_str("### Density of states\n\n");
        let _ = writeln!(
            out,
            "Gaussian broadening of `{}` Eh on `{}` samples from `{:.6}` to `{:.6}` Eh. The \
             integrated curve reaches {:?} at the top of the window, of `{}` states per spin \
             channel in the computed bands; the cell holds `{}` electrons. The curves are in \
             the canonical payload.\n",
            dos.width_ha,
            dos.energies_ha.len(),
            dos.window_ha[0],
            dos.window_ha[1],
            dos.integrated_at_top,
            dos.states,
            dos.electrons
        );
    }
    if let Some(block) = &block.ladder {
        ladder(out, block);
    }
    if let Some(model) = &block.downfold {
        downfold(out, model);
    }
    if let Some(term) = block.budget.as_ref().and_then(|b| b.downfolding.as_ref()) {
        downfolding(out, term);
    }
    if let Some(relaxed) = &block.relaxation {
        relaxation(out, relaxed);
    }
    if let Some(result) = &block.phonons {
        phonons(out, result);
    }
    if let Some(result) = &block.dfpt_phonons {
        dfpt_phonons(out, result);
    }
    if let Some(result) = &block.dielectric {
        dielectric(out, result);
    }
    if let Some(result) = &block.dfpt {
        super::research::dfpt(out, result);
    }
    if let Some(result) = &block.noncollinear {
        super::research::noncollinear(out, result);
    }
    if let Some(result) = &block.gw {
        super::research::plane_wave_gw(out, result);
    }
    if let Some(result) = &block.qdet {
        super::quantum_solvers::qdet(out, result);
    }
}

/// The continuum solvent's decomposition and, with the vacuum reference,
/// the solvation free energy.
fn solvation(out: &mut String, s: &PlaneWaveSolvation) {
    let _ = writeln!(
        out,
        "Continuum solvent (SCCS, preset `{}`, ε₀ = {}): electrostatic `{:.8}`, cavitation \
         `{:.8}`, pressure–volume `{:.8}`, total `{:.8}` Eh at the converged density; quantum \
         surface `{:.3}` Bohr², volume `{:.3}` Bohr³; Poisson {} `{:.2e}` Eh after {} \
         iteration{}; ionic overlap `{:.2e}`.\n",
        s.preset,
        s.permittivity,
        s.electrostatic,
        s.cavitation,
        s.pressure_volume,
        s.total,
        s.surface_bohr2,
        s.volume_bohr3,
        if s.poisson_error_rigorous {
            "bound"
        } else {
            "estimate"
        },
        s.poisson_error,
        s.iterations,
        if s.iterations == 1 { "" } else { "s" },
        s.ion_overlap
    );
    if let Some(charge) = s.electrolyte_charge {
        let _ = writeln!(out, "Electrolyte charge `{charge:.6}` e.\n");
    }
    if let Some(i) = &s.isolated {
        let _ = writeln!(
            out,
            "Isolated-boundary correction `{:.8}` Eh (monopole `{:.8}` Eh).\n",
            i.correction, i.monopole
        );
    }
    if let Some(v) = &s.vacuum {
        let _ = writeln!(
            out,
            "Vacuum reference `{:.10}` Eh ({} cycles): ΔG(solv) = `{:.8}` Eh (`{:.3}` \
             kcal/mol). The continuum's model-form error is not estimated.\n",
            v.energy,
            v.iterations,
            v.free_energy_solvation,
            v.free_energy_solvation / crate::units::HARTREE_PER_KCAL_MOL
        );
    }
}

/// The grand-canonical loop.
fn fixed_potential(out: &mut String, f: &PlaneWaveFixedPotential) {
    let _ = writeln!(
        out,
        "Fixed potential: {} after {} cycle{}, charge `{:+.6}` e ({} electrons), electron \
         potential `{:.5}` eV (target `{:.5}` ± `{:.1e}`), electrode potential `{:.5}` V \
         against the solvent far field{}.\n",
        if f.converged {
            "on target"
        } else {
            "off target"
        },
        f.cycles.len(),
        if f.cycles.len() == 1 { "" } else { "s" },
        f.charge,
        f.electrons,
        f.electron_potential_ev,
        f.target_ev,
        f.tolerance_ev,
        f.electrode_potential_v,
        f.against_reference
            .as_ref()
            .map_or(String::new(), |r| format!(
                ", `{:.5}` V against {}",
                r.electrode_potential_v, r.label
            ))
    );
}

/// One table row per mode.
fn mode_rows(out: &mut String, gamma: &PhononModes) {
    for (mode, wavenumber) in gamma.wavenumbers_cm1.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {mode} | `{wavenumber:.4}` | `{:.6}` | `{:.6}` |",
            gamma.terahertz.get(mode).copied().unwrap_or(f64::NAN),
            gamma
                .millielectronvolts
                .get(mode)
                .copied()
                .unwrap_or(f64::NAN)
        );
    }
}

/// Phonons by perturbation theory on a wave-vector grid: the grid, the
/// transform's diagnostics, the dipole term, the zone centre and what was
/// built on the force constants.
fn dfpt_phonons(out: &mut String, result: &DfptPhononResult) {
    out.push_str("### Phonons (DFPT)\n\n");
    let computed = result.points.iter().filter(|p| !p.time_reversed).count();
    let _ = writeln!(
        out,
        "{}\n\nGrid {}×{}×{}: `{}` wave vectors, `{computed}` computed and the rest taken as the \
         conjugate of their partner. Hermiticity defect `{:.3e}`, time-reversal defect \
         `{:.3e}`, imaginary residue `{:.3e}` Eh/Bohr²; acoustic-sum-rule defect `{:.3e}` \
         Eh/Bohr², the projection {}.\n",
        result.theory,
        result.q_grid[0],
        result.q_grid[1],
        result.q_grid[2],
        result.points.len(),
        result.hermitian_defect,
        result.time_reversal_defect,
        result.imaginary_residual,
        result.force_constants.acoustic_sum_defect,
        if result.force_constants.acoustic_sum_corrected {
            "applied"
        } else {
            "not applied"
        }
    );
    if let Some(d) = &result.dipoles {
        let _ = writeln!(
            out,
            "Dipole–dipole term from the zone-centre field response: `{}` Born charge tensors, \
             neutrality defect `{:.3e}` e (corrected by `{:.3e}`), splitting `{:.4}` Bohr⁻¹.\n",
            d.born_charges.len(),
            d.neutrality_defect,
            d.neutrality_correction,
            d.splitting_per_bohr
        );
    }
    if let Some(q) = &result.quadrupoles {
        let _ = writeln!(
            out,
            "Dynamical quadrupoles in the long-range term: `{}` tensors from `{}` finite-q \
             responses at `{}` wave vectors (step `{}` Bohr⁻¹, {}), largest step error {}, Born \
             charges of the same responses within `{:.3e}` e of the field response's. The \
             tensors are in the canonical payload.\n",
            q.tensors.len(),
            q.responses,
            q.wave_vectors,
            q.step_per_bohr,
            if q.richardson {
                "Richardson-extrapolated from h and 2h"
            } else {
                "not extrapolated"
            },
            q.largest_step_error.map_or_else(
                || "not estimated".to_owned(),
                |e| format!("`{e:.3e}` e·Bohr")
            ),
            q.born_charge_deviation
        );
    }
    out.push_str(
        "Zone-centre modes, analytic (an imaginary frequency is negative):\n\n| mode | cm⁻¹ | THz | meV |\n|---:|---:|---:|---:|\n",
    );
    mode_rows(out, &result.gamma);
    out.push('\n');
    if let Some(dispersion) = &result.dispersion {
        let _ = writeln!(
            out,
            "Dispersion: `{}` wave vectors along the path, the dipole–dipole term restored. The \
             frequencies are in the canonical payload.\n",
            dispersion.points.len()
        );
    }
    if let Some(thermo) = &result.thermodynamics {
        let _ = writeln!(
            out,
            "Harmonic thermodynamics per primitive cell from the force constants: zero-point \
             energy `{:.8}` Eh.\n",
            thermo.zero_point_energy_ha
        );
    }
    if let Some(reason) = &result.mesh_omitted {
        let _ = writeln!(
            out,
            "No mesh, density of states or thermodynamics: {reason}\n"
        );
    }
    for warning in &result.warnings {
        let _ = writeln!(out, "- phonon warning: {warning}");
    }
    if !result.warnings.is_empty() {
        out.push('\n');
    }
    out.push_str("**Not in these phonons:**\n\n");
    for entry in &result.omitted {
        let _ = writeln!(out, "- {entry}");
    }
    out.push('\n');
}

/// The dielectric section: the tensor with and without local fields, what it
/// was sampled with, and what it is not converged in.
fn dielectric(out: &mut String, result: &DielectricResult) {
    out.push_str("### Macroscopic dielectric tensor\n\n");
    let _ = writeln!(
        out,
        "{}. Bloch states on a {}×{}×{} mesh, `{}` bands (eigenpairs to `{:.1e}` Eh), \
         dielectric cutoff `{}` Eh (`{}` plane waves at `q = 0`), `{}` transitions with \
         the smallest gap `{:.6}` Eh, {} velocity.\n",
        result.theory,
        result.mesh[0],
        result.mesh[1],
        result.mesh[2],
        result.bands,
        result.bloch_residual_ha,
        result.cutoff_ha,
        result.plane_waves,
        result.transitions,
        result.smallest_gap_ha,
        result.velocities
    );
    out.push_str(
        "| | with local fields: x | y | z | without: x | y | z |\n|---|---:|---:|---:|---:|---:|---:|\n",
    );
    for (axis, (with, without)) in ["x", "y", "z"].iter().zip(
        result
            .tensor
            .iter()
            .zip(&result.tensor_without_local_fields),
    ) {
        let _ = writeln!(
            out,
            "| {axis} | `{:.6}` | `{:.6}` | `{:.6}` | `{:.6}` | `{:.6}` | `{:.6}` |",
            with[0], with[1], with[2], without[0], without[1], without[2]
        );
    }
    let p = result.principal;
    let q = result.principal_without_local_fields;
    let _ = writeln!(
        out,
        "\nPrincipal values `{:.6}`, `{:.6}`, `{:.6}` with local fields and `{:.6}`, `{:.6}`, \
         `{:.6}` without; direction average of the inverse `{:.6}`.\n",
        p[0], p[1], p[2], q[0], q[1], q[2], result.average_inverse
    );
    let _ = writeln!(out, "**Convergence:** {}\n", result.convergence);
}

/// The phonon section: what was displaced, what the force constants say of
/// themselves, the zone-centre frequencies, the thermodynamic functions, and
/// what the numbers do not contain.
#[allow(clippy::too_many_lines)] // One paragraph or table per member of the block, in its order.
fn phonons(out: &mut String, result: &PhononResult) {
    out.push_str("### Phonons\n\n");
    let fc = &result.force_constants;
    let _ = writeln!(
        out,
        "Finite displacements of `{}` Bohr in a {}×{}×{} supercell of `{}` atoms: `{}` displaced \
         ground states, each on a {}×{}×{} k mesh ({}). {}\n",
        result.step_bohr,
        result.supercell[0],
        result.supercell[1],
        result.supercell[2],
        result.supercell_atoms,
        result.evaluations,
        result.supercell_kmesh[0],
        result.supercell_kmesh[1],
        result.supercell_kmesh[2],
        result.kmesh_rule,
        result.displaced_symmetry
    );
    let _ = writeln!(
        out,
        "Force constants: index-symmetry defect `{:.3e}` Eh/Bohr², acoustic-sum-rule defect \
         `{:.3e}` Eh/Bohr² before any correction; the translation projection was {} (largest \
         change `{:.3e}`, residual `{:.3e}` Eh/Bohr²). Force implied at the undisplaced \
         structure `{:.3e}` Eh/Bohr. Both defects diagnose and bound nothing.\n",
        fc.index_symmetry_defect,
        fc.acoustic_sum_defect,
        if fc.acoustic_sum_corrected {
            "applied"
        } else {
            "not applied"
        },
        fc.acoustic_sum_correction,
        fc.acoustic_sum_residual,
        fc.residual_force
    );
    out.push_str(
        "Zone-centre modes (an imaginary frequency is negative):\n\n| mode | cm⁻¹ | THz | meV |\n|---:|---:|---:|---:|\n",
    );
    mode_rows(out, &result.gamma);
    let _ = writeln!(
        out,
        "\nMesh {}×{}×{}: `{}` wave vectors, of which `{}` are commensurate with the supercell \
         and exact; the rest are Fourier-interpolated. Lowest frequency on the mesh `{:.3e}` \
         Eh.\n",
        result.mesh.divisions[0],
        result.mesh.divisions[1],
        result.mesh.divisions[2],
        result.mesh.points,
        result.mesh.exact_points,
        result.mesh.lowest_ha
    );
    let thermo = &result.thermodynamics;
    let _ = writeln!(
        out,
        "Harmonic thermodynamics per primitive cell: zero-point energy `{:.8}` Eh; `{}` zero \
         and `{}` imaginary mode{} of the mesh excluded.\n",
        thermo.zero_point_energy_ha,
        thermo.zero_modes,
        thermo.imaginary_modes,
        if thermo.imaginary_modes == 1 { "" } else { "s" }
    );
    out.push_str(
        "| T / K | F / Eh | U / Eh | S / Eh·K⁻¹ | C_v / Eh·K⁻¹ |\n|---:|---:|---:|---:|---:|\n",
    );
    for state in &thermo.states {
        let _ = writeln!(
            out,
            "| {} | `{:.8}` | `{:.8}` | `{:.6e}` | `{:.6e}` |",
            state.temperature_k,
            state.free_energy_ha,
            state.internal_energy_ha,
            state.entropy_ha_per_k,
            state.heat_capacity_ha_per_k
        );
    }
    out.push('\n');
    if let Some(dos) = &result.dos {
        let _ = writeln!(
            out,
            "Density of states: Gaussian width `{}` Eh on `{}` samples, integrating to `{:.6}` \
             states (`{:.3e}` at negative energy). The curve is in the canonical payload.\n",
            dos.width_ha,
            dos.energies_ha.len(),
            dos.integral,
            dos.negative_weight
        );
    }
    if let Some(reason) = &result.dos_omitted {
        let _ = writeln!(out, "No density of states is in the document: {reason}\n");
    }
    if let Some(dispersion) = &result.dispersion {
        let exact = dispersion.exact.iter().filter(|e| **e).count();
        let _ = writeln!(
            out,
            "Dispersion: `{}` wave vectors along the path, `{exact}` of them exact. The \
             frequencies are in the canonical payload.\n",
            dispersion.points.len()
        );
    }
    for sound in &result.sound {
        let _ = writeln!(
            out,
            "Sound along `[{:.4}, {:.4}, {:.4}]`: `{:.1}`, `{:.1}`, `{:.1}` m/s.",
            sound.direction[0],
            sound.direction[1],
            sound.direction[2],
            sound.velocities_m_per_s[0],
            sound.velocities_m_per_s[1],
            sound.velocities_m_per_s[2]
        );
    }
    if !result.sound.is_empty() {
        out.push('\n');
    }
    for warning in &result.warnings {
        let _ = writeln!(out, "- phonon warning: {warning}");
    }
    if !result.warnings.is_empty() {
        out.push('\n');
    }
    out.push_str("**Not in these phonons:**\n\n");
    for entry in &result.omitted {
        let _ = writeln!(out, "- {entry}");
    }
    out.push('\n');
}

fn relaxation(out: &mut String, relaxed: &CellRelaxation) {
    out.push_str("### Cell relaxation\n\n");
    let _ = writeln!(
        out,
        "The cell and the atoms were relaxed by `qemicore_opt::cell` and {}: stop `{}` after \
         `{}` evaluations of the engine in `{}` macro-cycle{} (each relaxes the cell at one \
         fixed set of plane waves). Largest free force `{:.3e}` Eh/Bohr, largest free stress \
         `{:.4}` GPa at an external pressure of `{}` GPa. Everything above is the ground state \
         of the structure reached.\n",
        if relaxed.converged {
            "converged"
        } else {
            "**did not converge**"
        },
        relaxed.stop,
        relaxed.evaluations,
        relaxed.macro_cycles,
        if relaxed.macro_cycles == 1 { "" } else { "s" },
        relaxed.max_force_ha_per_bohr,
        relaxed.max_stress_gpa,
        relaxed.pressure_gpa
    );
    let _ = writeln!(
        out,
        "Final cell: a, b, c = `{:.6}`, `{:.6}`, `{:.6}` Bohr; α, β, γ = `{:.4}`, `{:.4}`, \
         `{:.4}`°; volume `{:.6}` Bohr³; E = `{:.10}` Eh, H = E + pΩ = `{:.10}` Eh.{}\n",
        relaxed.lengths_bohr[0],
        relaxed.lengths_bohr[1],
        relaxed.lengths_bohr[2],
        relaxed.angles_deg[0],
        relaxed.angles_deg[1],
        relaxed.angles_deg[2],
        relaxed.volume_bohr3,
        relaxed.energy_ha,
        relaxed.enthalpy_ha,
        relaxed
            .reference_mismatch
            .map_or_else(String::new, |m| format!(
                " The final lattice differs from the reference lattice of its plane waves by \
             `{m:.2e}`; no Pulay stress is corrected or estimated."
            ))
    );
    if !relaxed.held.is_empty() {
        let _ = writeln!(
            out,
            "Held: {} (`{}` coordinates free); the constraints hold against at most \
             `{:.3e}` Eh/Bohr and `{:.3e}` Eh/Bohr³.\n",
            relaxed.held.join(", "),
            relaxed.free_dimension,
            relaxed.held_force_ha_per_bohr,
            relaxed.held_stress_ha_per_bohr3
        );
    }
    out.push_str(
        "| record | kind | macro-cycle | H / Eh | volume / Bohr³ | max force / Eh·Bohr⁻¹ | max stress / Eh·Bohr⁻³ |\n|---:|---|---:|---:|---:|---:|---:|\n",
    );
    for (index, step) in relaxed.history.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {index} | {} | {} | `{:.10}` | `{:.6}` | `{:.3e}` | `{:.3e}` |",
            step.kind,
            step.macro_cycle,
            step.enthalpy_ha,
            step.volume_bohr3,
            step.max_force_ha_per_bohr,
            step.max_stress_ha_per_bohr3
        );
    }
    let _ = writeln!(
        out,
        "\nThe optimiser's final model curvature along a uniform dilation is `{:.4e}` \
         Eh/Bohr³: a by-product of the search, not a bulk modulus.\n",
        relaxed.optimizer_cell_curvature_ha_per_bohr3
    );
}
