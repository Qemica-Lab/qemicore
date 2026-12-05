//! The Markdown report (`report.md`) — the human artifact for every job.
//!
//! Constraints that are contracts, not style:
//!
//! - **Restricted CommonMark subset**: headings, paragraphs, GFM pipe tables,
//!   fenced code, inline code, bold, links. No raw HTML, no reference links, no
//!   setext headings, no nested blockquotes. Godot renders BBCode rather than
//!   Markdown, so Qemica needs a converter — and this subset is small enough
//!   that a few hundred lines of GDScript covers all of it. A format the GUI can
//!   only partly render is worse than a smaller one it renders exactly.
//! - **Every numeric in a code span**, so a renderer applies a monospace face by
//!   rule. Matches Qemica's convention (JetBrains Mono for numbers, Inter for
//!   prose): the Markdown encodes the rule so the GUI need not re-derive it.
//! - **TOML front matter** (`+++`), never YAML — the engine does not emit YAML.
//! - **Embedded canonical payload** in a tagged fenced block, so a consumer
//!   holding only the `.md` still has typed data and never needs a regex.
//! - **Fixed heading slugs**, so a GUI maps sections to tabs without guessing.
//!
//! The renderer depends on nothing but [`crate::schema`] types, which is what
//! makes it *provably a view*: a number can only reach the report by coming from
//! a field.

mod anharmonic;
mod answer;
mod automatic_symmetry;
mod correlation_extras;
mod excitations;
mod force_cost;
mod fragmentation;
mod frequency_summary;
mod gaussian_bloch;
pub mod graph;
mod heterogeneous_optimization;
mod interaction_family;
mod isotope_thermo;
mod isotopes;
mod logical_counts;
mod model;
mod multireference;
mod periodic_bader;
mod plane_wave;
mod pno;
mod quantum_solvers;
mod raman_intensity;
mod research;
mod resp_mapped;
mod rotors;
mod scf_stability;
mod space_group;
mod spectroscopy;

use std::fmt::Write as _;

use crate::schema::error_term::Budget;
use crate::schema::result::{
    CalcResult, DynamicsInfo, FrequencyBlock, IrcBlock, IrcEndpoint, NebBlock, OptimizationBlock,
    ResourceInfo, Status, ThermoBlock,
};
use crate::units::{Energy, Length};

/// Render a result as `report.md`.
///
/// # Errors
/// Returns [`crate::QError::Internal`] if the embedded JSON cannot be produced.
pub fn render(result: &CalcResult) -> crate::Result<String> {
    let mut out = String::with_capacity(2048);
    let populations = result.cell.as_ref().and_then(|c| c.bader.as_ref());

    // ── front matter (TOML) ──────────────────────────────────────────────
    out.push_str("+++\n");
    let _ = writeln!(out, "qemicore = {:?}", result.run.version);
    let _ = writeln!(out, "run      = {:?}", result.run.id);
    // The two free-text values. The others are engine-written ASCII, where
    // Rust's `Debug` quoting and a TOML basic string are the same bytes.
    if let Some(intent) = &result.run.intent {
        let _ = writeln!(out, "intent   = {}", toml_string(intent));
    }
    if let Some(experiment) = &result.run.experiment {
        let _ = writeln!(out, "experiment = {}", toml_string(experiment));
    }
    let _ = writeln!(out, "schema   = {:?}", result.schema);
    let _ = writeln!(out, "status   = {:?}", status_word(result.status));
    let _ = writeln!(out, "formula  = {:?}", result.formula);
    front_matter_values(&mut out, result, populations.is_none());
    out.push_str("+++\n\n");

    // ── heading ──────────────────────────────────────────────────────────
    let _ = writeln!(out, "# {} — {}\n", result.formula, result.plan.level);
    let _ = writeln!(
        out,
        "run `{}` · engine `{}` · det `{}`\n",
        result.run.id, result.run.engine, result.run.determinism
    );

    if result.status == Status::Fail {
        render_failure(&mut out, result);
        // A ladder that missed its target, or a cycle that did not converge,
        // is the evidence the failure is read against.
        if let Some(block) = &result.plane_wave {
            plane_wave::detail(&mut out, block);
        }
        if let Some(block) = &result.gaussian_bloch {
            gaussian_bloch::detail(&mut out, block);
        }
    } else {
        if let Some(populations) = populations {
            periodic_bader::render(&mut out, populations);
        } else if let Some(block) = &result.answer {
            answer::render(&mut out, block);
        } else if let Some(block) = &result.model {
            model::render(&mut out, block);
        } else {
            render_result(&mut out, result);
        }
        render_periodic_diagnostics(&mut out, result);
        render_plan(&mut out, result);
        if populations.is_none() && result.answer.is_none() && result.model.is_none() {
            render_uncertainty(&mut out, &result.unc);
            render_diagnostics(&mut out, result);
        }
        render_interaction(&mut out, result);
        render_retained_gradient(&mut out, result);
    }

    // Rendered on both paths, and deliberately so. An optimization that ran out
    // of cycles is a failure that produced the single most useful thing a
    // caller could want — the structure it reached — and a report that showed
    // the error while hiding the geometry would send them back to the input.
    if let Some(audit) = &result.cache_audit {
        render_cache_audit(&mut out, audit);
    }
    if let Some(opt) = &result.opt {
        render_optimization(&mut out, opt, result.energy.total);
        if result.status == Status::Fail {
            render_ecp(&mut out, result);
            if let Some(x) = &result.x2c {
                render_x2c(&mut out, x);
            }
        }
    }
    if let Some(freq) = &result.freq {
        render_frequencies(&mut out, freq);
    }
    if let Some(freq) = &result.freq_analytic {
        render_analytic_frequencies(&mut out, freq, "freq_analytic");
    }
    if let Some(thermo) = &result.thermo {
        render_thermochemistry(&mut out, thermo, result.energy.total);
    }
    if let Some(block) = &result.anharmonic {
        anharmonic::render(&mut out, block);
        quantum_solvers::anharmonic(&mut out, block);
    }
    if let Some(neb) = &result.neb {
        render_band(&mut out, neb);
    }
    if let Some(resource) = &result.resource {
        render_resource(&mut out, resource);
    }
    if let Some(dynamics) = &result.dynamics {
        render_dynamics(&mut out, dynamics);
    }
    if let Some(md) = &result.md {
        research::md(&mut out, md);
    }
    if let Some(irc) = &result.irc {
        render_reaction_path(&mut out, irc);
    }

    render_warnings(&mut out, result);
    render_remediation(&mut out, result);

    // ── embedded canonical payload ───────────────────────────────────────
    // The anti-cclib move: a consumer parses *this*, never the prose above.
    out.push_str("## Data\n\n");
    out.push_str("```json qemicore-result\n");
    out.push_str(&result.to_json()?);
    out.push_str("\n```\n");

    Ok(out)
}

/// The value lines of the front matter: an answer job's answer, or the
/// energy and its uncertainty of every other successful run.
fn front_matter_values(out: &mut String, result: &CalcResult, energies: bool) {
    if result.status != Status::Fail
        && let Some(block) = &result.answer
    {
        answer::front_matter(out, block);
    } else if result.status != Status::Fail && energies {
        // Quoted when non-finite: a bare `NaN` or `inf` is not valid TOML, and
        // the front matter's whole purpose is to be machine-readable. A finite
        // value stays a number.
        if result.energy.total.is_finite() {
            let _ = writeln!(out, "e_total  = {:.10}", result.energy.total);
        } else {
            let _ = writeln!(out, "e_total  = \"{}\"", result.energy.total);
        }
        let (_, plus) = result.unc.total();
        if plus.is_finite() {
            let _ = writeln!(out, "unc      = {plus:.10}");
        } else {
            let _ = writeln!(out, "unc      = \"{plus}\"");
        }
        out.push_str("unit     = \"Eh\"\n");
    }
}

fn render_periodic_diagnostics(out: &mut String, result: &CalcResult) {
    let Some(cell) = &result.cell else { return };
    if let Some(symmetry) = &cell.symmetry {
        render_cell_symmetry(out, symmetry);
    }
    if let Some(report) = &cell.automatic_symmetry {
        automatic_symmetry::render(out, report);
    }
    if let Some(mesh) = &cell.kmesh {
        render_cell_kmesh(out, mesh);
    }
    if let Some(bound) = &cell.ewald_truncation_bound {
        // The bound is derived for the bulk sum only. A block stored beside a
        // document of another boundary, or naming another, was not produced by
        // this code and is never presented as a bound on that energy.
        let summed = cell.ewald.as_ref().map(|e| e.boundary.as_str());
        if summed == Some("3d_tin_foil") && summed == Some(bound.boundary.as_str()) {
            render_ewald_truncation_bound(out, bound);
        } else {
            let _ = writeln!(
                out,
                "## Point-charge truncation block not reported\n\nThe result carries `cell.ewald_truncation_bound` for boundary `{}`, but its point-charge sum is `{}`. The bound is derived for the `3d_tin_foil` sum only, so nothing is reported as a bound on this energy.\n",
                bound.boundary,
                summed.unwrap_or("absent")
            );
        }
    }
    if let Some(stress) = cell.ewald.as_ref().and_then(|e| e.stress.as_ref()) {
        render_ewald_stress(out, stress);
    }
    if let Some(ewald) = cell.ewald.as_ref().filter(|e| e.boundary == "2d_vacuum") {
        render_ewald_slab(out, cell.periodic, ewald);
    }
    if let Some(ewald) = cell.ewald.as_ref().filter(|e| e.boundary == "1d_vacuum") {
        render_ewald_wire(out, cell.periodic, ewald);
    }
}

// Printed only when the result carries a bound: never for a slab or wire, and not for
// a bulk result whose bound was refused or that predates it.
fn render_ewald_truncation_bound(
    out: &mut String,
    bound: &crate::schema::cell::EwaldTruncationBound,
) {
    out.push_str("## Point-charge energy truncation bound\n\n");
    let _ = writeln!(
        out,
        "Method `{}`, boundary `{}`. The real and reciprocal cutoffs omit at most `{:.3e}` Hartree of the energy (real-space part `{:.3e}`, reciprocal part `{:.3e}`).\n",
        bound.method,
        bound.boundary,
        bound.total_hartree.as_hartree(),
        bound.real_hartree.as_hartree(),
        bound.reciprocal_hartree.as_hartree()
    );
    out.push_str("This is a rigorous bound in exact arithmetic at the given screening length, entered in the budget as a `bnd` term. It is deliberately loose: every omitted term is counted at its largest magnitude, so it is a certificate and not an estimate of the actual error. It does not cover floating-point rounding of the retained sums, forces, stress or any electronic contribution, so the budget stays incomplete.\n\n");
}

// The slab section describes a boundary; the bulk boundary has none of its own.
fn render_ewald_slab(
    out: &mut String,
    periodic: [bool; 3],
    ewald: &crate::schema::cell::EwaldResult,
) {
    let axes = |wanted: bool| {
        (1..=3)
            .zip(periodic)
            .filter(|(_, flag)| *flag == wanted)
            .map(|(axis, _)| axis.to_string())
            .collect::<Vec<_>>()
            .join(" and ")
    };
    out.push_str("## Point-charge slab sum\n\n");
    let _ = writeln!(
        out,
        "Boundary `{}` (schema `{}`): periodic along lattice vectors {} only, with vacuum on both sides along the normal of that plane. Lattice vector {} only locates sites and is never wrapped.\n",
        ewald.boundary,
        ewald.schema,
        axes(true),
        axes(false)
    );
    out.push_str("The reciprocal sum runs over the two-dimensional reciprocal lattice of the periodic vectors, and the reported reciprocal component includes the zero-wavevector planar term. Neutral cells only: no uniform background exists for a slab. Forces are Cartesian point-charge forces, including the component along the normal. No cell stress is reported for this boundary. Cutoff convergence is not certified.\n\n");
}

// The wire section describes a boundary, as the slab section does.
fn render_ewald_wire(
    out: &mut String,
    periodic: [bool; 3],
    ewald: &crate::schema::cell::EwaldResult,
) {
    let axes = |wanted: bool| {
        (1..=3)
            .zip(periodic)
            .filter(|(_, flag)| *flag == wanted)
            .map(|(axis, _)| axis.to_string())
            .collect::<Vec<_>>()
            .join(" and ")
    };
    out.push_str("## Point-charge wire sum\n\n");
    let _ = writeln!(
        out,
        "Boundary `{}` (schema `{}`): periodic along lattice vector {} only, with vacuum in every direction across it. Lattice vectors {} only locate sites and are never wrapped.\n",
        ewald.boundary,
        ewald.schema,
        axes(true),
        axes(false)
    );
    out.push_str("The reciprocal sum runs over the wavevectors of the periodic vector, and the reported reciprocal component includes the zero-wavevector line term. Neutral cells only: no uniform background exists for a wire. Forces are Cartesian point-charge forces, along and across the axis. No cell stress is reported for this boundary. Cutoff convergence is not certified.\n\n");
}

fn render_interaction(out: &mut String, result: &CalcResult) {
    let Some(model) = result
        .factorization
        .as_ref()
        .and_then(|f| f.interaction.as_ref())
    else {
        return;
    };
    let _ = writeln!(
        out,
        "\n### Retained SCF/correlation interaction\n\n`{}`; AO basis `{}`; retained factors `{}`.\n\n{}\n",
        model.convention, model.basis_hash, model.retained_hash, model.limitations
    );
    if let Some(fit) = &model.thc {
        let _ = writeln!(
            out,
            "THC stopped at `{}`; relative objective residual `{:.6e}`, factor residual `{:.6e}`. This is not a molecular energy-error bound.\n",
            fit.stop, fit.relative_residual, fit.factor_relative_residual
        );
    }
    if let Some(selection) = &model.selection {
        render_interaction_selection(out, selection);
    }
    if let Some(family) = &model.family {
        interaction_family::render(out, family);
    }
    if let Some(properties) = &model.properties {
        let _ = writeln!(
            out,
            "SCF-reference properties: `{}`; `{}` density; density `{}`; property report `{}`.\n\n{}\n",
            properties.convention,
            properties.reference,
            properties.density_hash,
            properties.report_hash,
            properties.model
        );
        if let Some(frame) = &properties.occupied_orbitals_hash {
            let _ = writeln!(out, "Localization starting occupied frame: `{frame}`.\n");
        }
        if let Some(response) = &properties.response {
            let e = &response.electronic;
            let _ = writeln!(
                out,
                "Retained static response: `{}` `{}`; full reference frame `{}`; response report `{}`. CG recurrence relative residual `{:.3e}` (ceiling `{:.1e}`); no additional SCF.\n\n{}\n",
                e.algorithm,
                e.reference,
                response.frame_hash,
                response.report_hash,
                e.relative_residual,
                e.tolerance,
                response.limitations
            );
        }
        for failure in &properties.failures {
            let _ = writeln!(
                out,
                "Unavailable `{}`: {}.\n",
                failure.property, failure.error
            );
        }
    }
    if let Some(resource) = &model.resource {
        let _ = writeln!(
            out,
            "Resource transport: `{}` frame, `{}` source AOs to `{}` retained spatial orbitals. Request `{}`; orbital frame `{}`; target factors `{}`; resource report `{}`. No target-frame refit or transferred AO error bound.\n",
            resource.frame,
            resource.source_orbitals,
            resource.orbitals,
            resource.request_hash,
            resource.coefficients_hash,
            resource.factors_hash,
            resource.report_hash
        );
        if let Some(active) = &resource.active {
            let _ = writeln!(
                out,
                "Active projection `{}`: core indices `{:?}`, selected indices `{:?}` in a `{}`-orbital reference. Selected frame `{}`; core frame `{}`; folded one-body/constants `{}`. Classical frozen-core/FNO controls do not choose this space.\n",
                active.convention,
                active.core,
                active.selected,
                active.reference_orbitals,
                active.coefficients_hash,
                active.core_hash,
                active.one_body_hash
            );
        }
    }
}

fn render_retained_gradient(out: &mut String, result: &CalcResult) {
    let Some(gradient) = &result.gradient else {
        return;
    };
    let Some(journal) = &gradient.retained else {
        return;
    };
    let displacement = gradient.step.map_or_else(
        || "unavailable (not recorded)".into(),
        |step| format!("`{step}` bohr"),
    );
    let _ = writeln!(
        out,
        "## Retained nuclear gradient\n\nMethod `{}`; displacement {}; maximum component `{:.6e}` Eh/bohr. Complete native displaced energies `{}`; journal `{}`. Exact Bohr geometries, energies, source/reference diagnostics and ordered bindings are retained in `gradient.retained` in the embedded JSON.\n\n{}\n",
        gradient.method,
        displacement,
        gradient.max_component,
        journal.records.len(),
        journal.report_hash,
        journal.limitations
    );
}

fn render_interaction_selection(
    out: &mut String,
    selection: &crate::schema::interaction::InteractionSelection,
) {
    let search = &selection.rank_search;
    let _ = writeln!(
        out,
        "Full canonical overlap rank search: `{}` to at most `{}` leaves; selected `{}`. Replacement allowance `{:.6e}` Ha: **{}**; selected expression `{:.6e}` Ha. Local fit residuals above belong to this orthonormal frame, not the AO source.\n\nFrame `{}`; inverse `{}`; metric/inverse residuals `{:.6e}` / `{:.6e}` (acceptance `{:.6e}`). Complete candidate history is retained in JSON.\n\n{}\n",
        search.min_rank,
        search.max_rank,
        search.selected_rank,
        search.replacement_target_ha,
        if search.met { "met" } else { "not met" },
        selection.replacement_bound_ha,
        selection.orthogonalizer_hash,
        selection.inverse_map_hash,
        selection.metric_residual,
        selection.inverse_residual,
        selection.identity_tolerance,
        selection.limitations
    );
}

fn render_cache_audit(out: &mut String, audit: &crate::schema::cache::CacheAudit) {
    use crate::schema::cache::AuditOutcome;
    let outcome = match audit.outcome {
        AuditOutcome::NotReused => "not reused (no audit comparison)",
        AuditOutcome::NotSelected => "not selected (no audit comparison)",
        AuditOutcome::Matched => "matched",
        AuditOutcome::Mismatch => "mismatch — stored entry left intact",
        AuditOutcome::RecomputeFailed => "recomputation failed — stored entry left intact",
    };
    let _ = writeln!(
        out,
        "## Native cache audit\n\nOutcome: {outcome}. Method: `{}`. Sampling: `1/{}` distinct keys. Compared fields: `{}`.\n",
        audit.method, audit.sample_every, audit.compared_fields
    );
    for (label, digest) in [
        ("Cached", &audit.cached_digest),
        ("Recomputed", &audit.recomputed_digest),
    ] {
        if let Some(digest) = digest {
            let _ = writeln!(out, "{label} digest: `{digest}`.\n");
        }
    }
    if !audit.differing_fields.is_empty() {
        let _ = writeln!(
            out,
            "Differing fields: `{}`.\n",
            audit.differing_fields.join("`, `")
        );
    }
    let _ = writeln!(out, "{}\n", audit.model);
}

fn render_cell_symmetry(out: &mut String, symmetry: &crate::schema::cell::CellSymmetryResult) {
    let clean = |s: &str| s.replace(['`', '\n', '\r'], " ");
    out.push_str("## Crystal geometry diagnostics\n\n");
    if let Some(fit) = &symmetry.fit {
        let _ = writeln!(
            out,
            "Separate fitted geometry: supplied Hall constraint `{}`, method `{}`. This constraint is not a detected maximal space group. Original source `{}`; fitted source `{}`.\n\nLargest absolute principal strain `{:.6e}`; internal site displacement `{:.6e}` Bohr (excludes homogeneous strain). Initial/final site residuals `{:.6e}` / `{:.6e}` Bohr; relative metric residual `{:.6e}`. Both validation passes consumed `{}` site tests and `{}` permutation/image products. No physical noise or accuracy certificate is implied.\n",
            fit.hall_index,
            clean(&fit.method),
            clean(&fit.source_crystal_hash),
            clean(&fit.crystal_hash),
            fit.principal_strain,
            fit.max_site_displacement_bohr.as_bohr(),
            fit.input_residual_bohr.as_bohr(),
            fit.output_residual_bohr.as_bohr(),
            fit.metric_residual,
            fit.site_tests,
            fit.permutation_products
        );
    }
    let _ = writeln!(
        out,
        "Point-group class `{}`; crystal system `{}`; `{}` distinct rotations and `{}` affine operations. Matching tolerance `{:.6e}` Bohr.\n",
        clean(&symmetry.point_group.symbol),
        clean(&symmetry.point_group.crystal_system),
        symmetry.point_group.order,
        symmetry.operations.len(),
        symmetry.settings.tolerance_bohr.as_bohr()
    );
    if let Some(primitive) = &symmetry.primitive {
        let _ = writeln!(
            out,
            "Operations act in the separate primitive basis: `{}` sites, multiplicity `{}`, maximum site residual `{:.6e}` Bohr. This source-relative basis is not a standardized cell.\n",
            primitive.sites.len(),
            primitive.multiplicity,
            primitive.max_site_residual_bohr.as_bohr()
        );
        if let Some(source) = &primitive.source_crystal_hash {
            let _ = writeln!(
                out,
                "Primitive transforms and reconstruction refer to fitted source `{}`, not the original calculation geometry. Original site indices/species remain the lineage.\n",
                clean(source)
            );
        }
    } else if symmetry.fit.is_some() {
        out.push_str("Operations act in the separate fitted-cell basis, not the original calculation geometry; a nonprimitive lattice can hide rotations.\n\n");
    } else {
        out.push_str("Operations act in the original calculation-cell basis; a nonprimitive input lattice can hide rotations.\n\n");
    }
    if let Some(conventional) = &symmetry.conventional {
        let _ = writeln!(
            out,
            "Separate conventional basis: centering `{}`, `{}` sites, primitive volume index `{}`, `{}` affine operations in this basis. Maximum Cartesian reconstruction residual `{:.6e}` Bohr; matching-work upper bound `{}`. Source indices refer to the retained primitive sites; the top-level operations remain in their primitive basis. This conversion applies no additional origin shift or metric fitting.\n",
            clean(&conventional.centering),
            conventional.sites.len(),
            conventional.index,
            conventional.operations.len(),
            conventional.max_cartesian_residual_bohr.as_bohr(),
            conventional.matching_steps_bound
        );
    }
    if let Some(assigned) = &symmetry.space_group {
        space_group::render(out, assigned);
        out.push_str("Element-resolved geometry only: not point-charge, spin or electronic symmetry. The Ewald cell, charges, energy, forces and stress are unchanged. No physical-accuracy certificate is implied.\n\n");
    } else {
        out.push_str("Element-resolved geometry only: not point-charge, spin or electronic symmetry. The Ewald cell, charges, energy, forces and stress are unchanged. No space-group/Hall or Wyckoff assignment and no physical-accuracy certificate are implied.\n\n");
    }
}

// The table is a bounded preview; the embedded result payload holds every
// representative, and the mesh hash covers the full-to-irreducible map.
fn render_cell_kmesh(out: &mut String, mesh: &crate::schema::cell::CellKmeshResult) {
    use crate::schema::cell::KmeshCentering;
    const ROWS: usize = 32;
    let clean = |s: &str| s.replace(['`', '\n', '\r'], " ");
    let settings = &mesh.settings;
    out.push_str("## Reciprocal mesh diagnostic\n\n");
    let shifted = (1..=3)
        .zip(settings.half_shift)
        .filter(|(_, shift)| *shift)
        .map(|(axis, _)| axis.to_string())
        .collect::<Vec<_>>();
    let _ = writeln!(
        out,
        "{} mesh `{} x {} x {}`{}: `{}` points reduce to `{}` irreducible representatives under `{}` detected structural operations{}. Mesh identity `{}` (`{}`); method `{}`; matching tolerance `{:.6e}` Bohr.\n",
        match settings.centering {
            KmeshCentering::Gamma => "Gamma-centred",
            KmeshCentering::MonkhorstPack => "Monkhorst-Pack",
        },
        settings.divisions[0],
        settings.divisions[1],
        settings.divisions[2],
        if shifted.is_empty() {
            String::new()
        } else {
            format!(
                ", additional half-step shift on axis {}",
                shifted.join(" and ")
            )
        },
        mesh.full_points,
        mesh.points.len(),
        mesh.operations,
        if settings.time_reversal {
            " and the asserted time reversal `k -> -k`"
        } else {
            "; time reversal was not asserted"
        },
        clean(&mesh.mesh_hash),
        clean(&mesh.mesh_schema),
        clean(&mesh.method),
        settings.tolerance_bohr.as_bohr()
    );
    out.push_str("| # | k1 | k2 | k3 | multiplicity | weight |\n|---:|---:|---:|---:|---:|---:|\n");
    for (index, point) in mesh.points.iter().take(ROWS).enumerate() {
        let _ = writeln!(
            out,
            "| {} | {:.6} | {:.6} | {:.6} | {} | {:.8} |",
            index + 1,
            point.fractional[0],
            point.fractional[1],
            point.fractional[2],
            point.multiplicity,
            point.weight
        );
    }
    if mesh.points.len() > ROWS {
        let _ = writeln!(
            out,
            "\nFirst `{ROWS}` of `{}` representatives; the result payload holds all of them.",
            mesh.points.len()
        );
    }
    out.push_str("\nReciprocal fractional coordinates in `[0,1)` of the calculation cell, not a first-zone wedge; weights carry no spin factor. ");
    if mesh.full_to_irreducible.is_none() {
        let _ = write!(
            out,
            "The full-to-irreducible map is stored only up to `{}` points and is covered here by the mesh identity alone. ",
            mesh.full_to_irreducible_limit
        );
    }
    out.push_str("Geometry only: no electronic calculation samples these points, no k-point convergence is implied, and the reduction is relative to the operations the native search found in the supplied cell basis. The Ewald cell, charges, energy, forces and stress are unchanged.\n\n");
}

fn render_ewald_stress(out: &mut String, stress: &crate::schema::cell::EwaldStress) {
    out.push_str("## Point-charge cell stress\n\n");
    let _ = writeln!(
        out,
        "Algorithm `{}`; convention `{}`.\n",
        stress.algorithm, stress.convention
    );
    out.push_str("Positive energy derivative per volume at fixed fractional sites, charges and screening width. Cartesian strain acts on both lattice and sites; off-diagonal entries are tensor components, not engineering shear. Valid away from cutoff crossings.\n\n| Hartree/Bohr^3 | x | y | z |\n|---|---:|---:|---:|\n");
    for (axis, row) in ["x", "y", "z"]
        .into_iter()
        .zip(stress.tensor_hartree_per_bohr3)
    {
        let _ = writeln!(
            out,
            "| {axis} | `{:.10e}` | `{:.10e}` | `{:.10e}` |",
            row[0], row[1], row[2]
        );
    }
    let _ = writeln!(
        out,
        "\nConfigurational pressure `{:.10e}` Hartree/Bohr^3 = minus one third the stress trace. Includes the explicit uniform-background correction when selected; excludes electronic and kinetic contributions. Cutoff convergence is not certified.\n",
        stress.pressure_hartree_per_bohr3
    );
}

/// The optimized structure and how it was reached.
///
/// # Angstrom here, Bohr in the payload
///
/// Every number this engine computes is in atomic units and the embedded JSON
/// keeps them, because that block is the machine contract. The table is for a
/// person, and a person reads bond lengths in Angstrom — which is also the unit
/// [`crate::schema::job::MoleculeSpec::geom`] takes, so the table below can be
/// pasted straight back in as the input to another job. The column header names
/// the unit rather than leaving it to be inferred, since the two differ by a
/// factor of 1.89 and a wrong guess produces a chemistry that merely looks
/// slightly compressed.
fn render_optimization(out: &mut String, opt: &OptimizationBlock, final_energy: f64) {
    let heading = if opt.sought == "saddle" {
        "## Transition state\n\n"
    } else {
        "## Geometry\n\n"
    };
    out.push_str(heading);
    render_internal_optimization(out, opt);
    let verdict = if opt.converged {
        "Converged"
    } else {
        "**Did not converge**"
    };
    if let Some(v) = &opt.verification {
        let character = match (v.imaginary, v.expected) {
            (0, 0) => "a minimum, as sought".to_owned(),
            (1, 1) => "a transition state, as sought".to_owned(),
            (found, 0) => format!("**not a minimum**: {found} imaginary mode(s)"),
            (found, _) => format!("**not a transition state**: {found} imaginary mode(s)"),
        };
        let _ = writeln!(
            out,
            "Verified by a computed Hessian (step `{:.4}` bohr): {character}; lowest modes {} cm⁻¹.\n",
            v.step,
            v.lowest_wavenumbers
                .iter()
                .map(|w| format!("`{w:.1}`"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if !opt.constraints.is_empty() {
        let held: Vec<String> = opt
            .constraints
            .iter()
            .map(|c| {
                let atoms = c
                    .atoms
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("-");
                let unit = if c.kind == "bond" { " Å" } else { "°" };
                format!(
                    "{} {atoms} at `{:.4}{unit}` (`{:.4}{unit}` reached)",
                    c.kind, c.target, c.value
                )
            })
            .collect();
        let _ = writeln!(out, "Held: {}.\n", held.join("; "));
    }
    // Stated as a drop rather than as two energies, because "was this structure
    // worth optimizing?" is the question, and it is answered by the difference.
    // The final energy comes from the caller rather than the block: it is the
    // single point that ran at the optimized geometry, which is the number the
    // rest of the report quotes, and a second copy inside the block could
    // disagree with it.
    if final_energy.is_finite() && opt.initial_energy.is_finite() {
        let _ = writeln!(
            out,
            "{verdict} after `{}` cycles. Energy {} by `{:.6}` Eh from the input \
             structure.\n",
            opt.cycles,
            // A saddle search goes uphill along the reaction coordinate, so
            // "fell" is wrong there about half the time and reads as a bug.
            if final_energy <= opt.initial_energy {
                "fell"
            } else {
                "rose"
            },
            (opt.initial_energy - final_energy).abs()
        );
    } else {
        let _ = writeln!(out, "{verdict} after `{}` cycles.\n", opt.cycles);
    }
    let _ = writeln!(out, "| measure | reached |\n|---|---:|");
    let _ = writeln!(out, "| max force | `{:.3e}` Eh/a0 |", opt.max_force);
    let _ = writeln!(out, "| rms force | `{:.3e}` Eh/a0 |", opt.rms_force);
    let _ = writeln!(
        out,
        "| max displacement | `{:.3e}` a0 |",
        opt.max_displacement
    );
    let _ = writeln!(
        out,
        "| rms displacement | `{:.3e}` a0 |",
        opt.rms_displacement
    );
    let _ = writeln!(out, "| last dE | `{:.3e}` Eh |", opt.energy_change);
    out.push('\n');

    out.push_str("| atom | x (A) | y (A) | z (A) |\n|---|---:|---:|---:|\n");
    for (symbol, position) in opt.symbols.iter().zip(&opt.geometry) {
        let _ = writeln!(
            out,
            "| {symbol} | `{:.6}` | `{:.6}` | `{:.6}` |",
            Length::bohr(position[0]).as_angstrom(),
            Length::bohr(position[1]).as_angstrom(),
            Length::bohr(position[2]).as_angstrom()
        );
    }
    out.push('\n');
}

fn render_internal_optimization(out: &mut String, opt: &OptimizationBlock) {
    if let Some(info) = &opt.internal {
        let _ = writeln!(
            out,
            "Internal-coordinate RFO/BFGS (`{}`): {} primitives, rank {}, {} energy/gradient evaluations, {} accepted fitting corrections.\n",
            info.algorithm, info.primitives, info.rank, info.evaluations, info.accepted_corrections
        );
        if let Some(f) = &info.fragment_completion {
            let _ = writeln!(
                out,
                "Fragment completion (`{}`): {} input fragments; numerical links {:?} (1-based, not chemical bond assignments).\n",
                f.algorithm,
                f.fragments.len(),
                f.links
            );
        }
        if let Some(c) = &info.constraints {
            let _ = writeln!(
                out,
                "Held internal coordinates (`{}`): rank {}, {} initial feasibility corrections before the first energy evaluation. Initial energy refers to the feasible start; these corrections are not optimization cycles or accepted fitting corrections. Forces remove analytic held-coordinate reactions; the reported gradient remains raw.\n",
                c.algorithm, c.rank, c.initial_corrections
            );
        }
        if let Some(r) = &info.chart_resets {
            let _ = writeln!(
                out,
                "Periodic chart resets (`{}`): interval {} accepted cycles; {} replacements; raw rank {} → {}. Scalar energy-Hessian history is transported; constrained steps refit multipliers and analytic held curvature. Bonds and initial fragment links stay fixed. Evaluated reset geometries and final primitive definitions are retained in `opt.internal.chart_resets`; no reset is performed after convergence or at the cycle limit.\n",
                r.algorithm,
                r.interval,
                r.records.len(),
                r.initial_rank,
                info.rank
            );
        }
        if let Some(f) = &info.linear_bends {
            let label = if info.chart_resets.is_some() {
                "Initial linear frames"
            } else {
                "Fixed linear frames"
            };
            let _ = writeln!(
                out,
                "{label} (`{}`): physical dimensions {} → {}; orientation gauge {} → {}. Raw chart rank includes gauge rows, not vibrational modes. Initial primitive definitions are retained in `opt.internal.linear_bends.coordinates`; direction rows are not chemical bonds.\n",
                f.algorithm,
                f.initial_non_rigid,
                f.final_non_rigid,
                f.initial_rotational_gauge,
                f.final_rotational_gauge
            );
        }
    }
}

/// Harmonic frequencies, led by mode counts and their interpretation limits.
fn render_analytic_frequencies(
    out: &mut String,
    freq: &crate::schema::frequency::AnalyticFrequencyBlock,
    path: &str,
) {
    let _ = write!(
        out,
        "## Frequencies\n\nNative analytic {} Hessian. No Hessian displacement or displaced-gradient SCFs.\n\n",
        freq.reference
    );
    if let Some(convention) = &freq.reference_convention {
        let _ = writeln!(
            out,
            "ROHF effective-Fock convention: `{convention}`; response uses shared stationary orbitals and physical spin Focks.\n"
        );
    }
    if let Some(ks) = &freq.kohn_sham {
        let _ = writeln!(
            out,
            "KS functional `{}`; exact exchange `{:.6}`; grid radial `{:?}`, angular degree `{:?}`, pruning `{:?}`, retained points `{:?}`. Residual convention `{}`; ordered mixed XC traversals `{:?}`. Custom coefficients belong to the canonical job identity.\n",
            ks.functional,
            ks.exact_exchange,
            ks.grid.radial,
            ks.grid.angular_degree,
            ks.grid.prune,
            ks.grid_points,
            ks.residual_convention,
            freq.mixed_xc_evaluations
        );
    }
    let _ = writeln!(
        out,
        "Algorithm `{}`; basis `{}`; `{}` shared unscreened SCF reference for {}. SCF convergence `{:.1e}`, maximum iterations `{}`, overlap cutoff `{:.1e}`.\n",
        freq.algorithm,
        freq.basis,
        freq.scf_evaluations,
        if path == "freq_analytic" {
            "primary energy, gradient, Hessian and analytic IR"
        } else {
            "primary valence energy, gradient and Hessian"
        },
        freq.reference_convergence,
        freq.reference_max_iterations,
        freq.reference_linear_dependency_threshold
    );
    let residual = freq
        .response_residuals
        .iter()
        .fold(0.0_f64, |a, &b| a.max(b));
    let gradient = freq
        .gradient_hartree_per_bohr
        .iter()
        .flatten()
        .fold(0.0_f64, |a, &b| a.max(b.abs()));
    let _ = writeln!(
        out,
        "`{}` imaginary modes; zero-point energy `{:.6}` Eh. Interpret harmonic modes only at a stationary geometry; mode signs alone do not establish a minimum or transition state.\n",
        freq.imaginary, freq.zero_point_energy
    );
    let _ = writeln!(
        out,
        "`{}` Cartesian response solves; `{}` mixed integral contractions. Largest {} residual `{residual:.3e}`, gradient component `{gradient:.3e}` Eh/a0, Hessian asymmetry `{:.3e}` Eh/a0^2 and translational residual `{:.3e}` Eh/a0^2. These are diagnostics, not certified error or global stability bounds.\n",
        freq.response_evaluations,
        freq.mixed_evaluations,
        if freq.kohn_sham.is_some() {
            "true GMRES"
        } else {
            "CG recurrence"
        },
        freq.asymmetry,
        freq.translational_residual
    );
    out.push_str("| mode | cm-1 | effective mass / u |\n|---:|---:|---:|\n");
    for (i, (&w, m)) in freq
        .wavenumbers
        .iter()
        .zip(&freq.normal_modes.modes)
        .enumerate()
    {
        let _ = writeln!(
            out,
            "| `{}` | `{w:.2}` | `{:.6}` |",
            i + 1,
            m.reduced_mass_u
        );
    }
    let _ = writeln!(
        out,
        "\nSigned Cartesian modes, isotope masses, reference geometry, gradient and full Hessian are in `{path}` in the embedded JSON. Patterns have unit Cartesian norm and follow input atom order; compare degenerate modes as a subspace.\n"
    );
    render_analytic_frequency_spectra(out, freq);
    if let Some(spectrum) = &freq.isotope_spectrum {
        render_isotope_spectrum(out, spectrum);
    }
    if let Some(spectrum) = &freq.isotope_raman {
        render_isotope_raman(out, spectrum);
    }
    if let Some(thermo) = &freq.isotope_thermo {
        isotope_thermo::render(out, thermo);
    }
}

fn render_isotope_raman(
    out: &mut String,
    spectrum: &crate::schema::isotope::spectrum::raman::IsotopeRamanBlock,
) {
    let _ = writeln!(
        out,
        "### Complete isotope-resolved harmonic Raman\n\n{}\n",
        spectrum.model_note
    );
    let _ = writeln!(
        out,
        "{} ordered components; {} additional displaced SCFs; Cartesian step {:.8e} Bohr; laser {:.8} nm; oscillator temperature {:.8} K. Response `{}`.\n\n{}\n",
        spectrum.components.len(),
        spectrum.additional_scf_evaluations,
        spectrum.request.cartesian_step_bohr,
        spectrum.request.laser_wavelength_nm,
        spectrum.request.temperature_kelvin,
        spectrum.response,
        spectrum.geometry
    );
    out.push_str("| component (0-based) | mode (0-based) | cm-1 | weighted Stokes power m2/sr | weighted anti-Stokes power m2/sr |\n|---:|---:|---:|---:|---:|\n");
    for stick in &spectrum.sticks {
        let stokes = stick
            .weighted
            .stokes
            .map_or_else(|| "closed".into(), |c| format!("{:.8e}", c.power_m2_sr));
        let _ = writeln!(
            out,
            "| {} | {} | {:.8} | {} | {:.8e} |",
            stick.isotopologue,
            stick.mode,
            stick.wavenumber_cm1,
            stokes,
            stick.weighted.anti_stokes.power_m2_sr
        );
    }
    out.push_str("\nComplete raw displaced geometries/tensors/solver evidence, common tensor gradients, component activities and both power/photon channels are retained in `freq_analytic.isotope_raman`. Actual masses, source attribution and probabilities refer to the sibling `isotope_spectrum` block. No mixture thermochemistry is inferred.\n\n");
}

fn render_isotope_spectrum(
    out: &mut String,
    spectrum: &crate::schema::isotope::spectrum::IsotopeSpectrumBlock,
) {
    let _ = writeln!(
        out,
        "### Complete isotope-resolved harmonic IR\n\n{}\n",
        spectrum.model_note
    );
    let _ = writeln!(
        out,
        "{} ordered assignments; {} shared-reference Cartesian responses; {} additional SCF evaluations. Total probability `{:.17}`; dense-mode work proxy `{}`.\n",
        spectrum.components.len(),
        spectrum.cartesian_responses.len(),
        spectrum.additional_scf_evaluations,
        spectrum.total_probability,
        spectrum.mode_work
    );
    for source in [&spectrum.mass_source, &spectrum.abundance_source] {
        let _ = writeln!(
            out,
            "Source `{}`; SHA-256 `{}`. {} ([publication]({})); [{}]({}).\n",
            source.dataset,
            source.data_sha256,
            source.citation,
            source.url,
            source.license,
            source.license_url
        );
    }
    let _ = writeln!(
        out,
        "Normalization: `{}`. Raw elemental percentage sums: {:?}.\n",
        spectrum
            .request
            .normalization
            .as_deref()
            .unwrap_or("unspecified"),
        spectrum
            .elements
            .iter()
            .map(|e| (e.atomic_number, e.source_sum_percent))
            .collect::<Vec<_>>()
    );
    out.push_str("| component (0-based) | mode (0-based) | probability | cm-1 | raw km/mol | weighted km/mol |\n|---:|---:|---:|---:|---:|---:|\n");
    for stick in &spectrum.sticks {
        let probability = spectrum.components.get(stick.isotopologue).map_or_else(
            || "unavailable".into(),
            |c| format!("{:.8e}", c.probability),
        );
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.8} | {:.8e} | {:.8e} |",
            stick.isotopologue,
            stick.mode,
            probability,
            stick.wavenumber_cm1,
            stick.intensity_km_mol,
            stick.weighted_intensity_km_mol
        );
    }
    out.push_str("\nFull source choices, actual isotope masses, signed modes, raw dipole gradients and response diagnostics are retained in `freq_analytic.isotope_spectrum` in the embedded JSON. Primary thermochemistry is reference-only, not mixture thermochemistry.\n\n");
}

fn render_analytic_frequency_spectra(
    out: &mut String,
    freq: &crate::schema::frequency::AnalyticFrequencyBlock,
) {
    if let Some(ir) = &freq.infrared {
        let _ = writeln!(
            out,
            "### Native analytic harmonic IR intensities\n\n`{}` mode response solves reuse the primary reference; no additional SCF or dipole finite-difference step. Fixed origin `{:?}` bohr.\n",
            ir.response_evaluations, ir.origin_bohr
        );
    }
    if let Some(ir) = &freq.infrared_finite_difference {
        let _ = writeln!(
            out,
            "### Harmonic infrared intensities\n\nDipole displacement `{:.3e}` bohr; `{}` additional unscreened SCFs, fixed origin `{:?}` bohr.\n",
            ir.step_bohr, ir.dipole_evaluations, ir.origin_bohr
        );
    }
    if let Some(intensities) = freq
        .infrared
        .as_ref()
        .map(|ir| &ir.intensities_km_mol)
        .or_else(|| {
            freq.infrared_finite_difference
                .as_ref()
                .map(|ir| &ir.intensities_km_mol)
        })
    {
        out.push_str("| mode | IR / km mol-1 |\n|---:|---:|\n");
        for (i, v) in intensities.iter().enumerate() {
            let value = v.map_or_else(|| "not an absorption band".into(), |v| format!("`{v:.6}`"));
            let _ = writeln!(out, "| `{}` | {value} |", i + 1);
        }
        out.push_str("\nUnscaled harmonic electric-dipole strengths only; nonpositive modes have no band. No broadening, anharmonic correction or calibrated intensity uncertainty.\n\n");
    }
    if let Some(r) = &freq.raman {
        let _ = writeln!(
            out,
            "### Raman activities\n\nResponse `{}`; nuclear mode displacement `{:.3e}` bohr, `{}` polarizability evaluations and `{}` additional unscreened SCFs. Maximum response asymmetry `{:.3e}` a.u.\n",
            r.response,
            r.step_bohr,
            r.polarizability_evaluations,
            r.scf_evaluations.unwrap_or(0),
            r.max_response_asymmetry_au
        );
        if let Some(field) = r.field_au {
            let _ = writeln!(out, "Finite electric-field step `{field:.3e}` a.u.\n");
        }
        out.push_str(
            "| mode | activity / Angstrom^4/u | depolarization ratio |\n|---:|---:|---:|\n",
        );
        for (i, (a, r)) in r
            .activities_angstrom4_u
            .iter()
            .zip(&r.depolarization_ratios)
            .enumerate()
        {
            let value =
                |v: &Option<f64>| v.map_or_else(|| "undefined".into(), |v| format!("`{v:.6}`"));
            let _ = writeln!(out, "| `{}` | {} | {} |", i + 1, value(a), value(r));
        }
        out.push_str("\nStatic off-resonance activities, not laser-dependent intensities. Raman nuclear derivatives remain central differences. No thermal weighting, frequency scaling, broadening or calibrated uncertainty; electronic-root continuity is not certified.\n\n");
        if let Some(intensity) = &r.intensity {
            raman_intensity::render(out, intensity);
        }
    }
}

fn render_frequencies(out: &mut String, freq: &FrequencyBlock) {
    out.push_str("## Frequencies\n\n");
    frequency_summary::render(out, freq);
    let _ = writeln!(
        out,
        "Zero-point energy `{:.6}` Eh, over the real modes.\n",
        freq.zero_point_energy
    );

    out.push_str("| mode | cm-1 |\n|---:|---:|\n");
    for (index, wavenumber) in freq.wavenumbers.iter().enumerate() {
        // Imaginary modes are negative in the payload and marked here, because
        // a bare minus sign in a frequency table is easy to read as a typo.
        let tag = if *wavenumber < 0.0 {
            " (imaginary)"
        } else {
            ""
        };
        let _ = writeln!(out, "| {} | `{wavenumber:.1}`{tag} |", index + 1);
    }
    out.push('\n');

    // Display complementary diagnostics together. They can expose numerical
    // or stationarity problems, but small values are not total-error bounds.
    let rigid = freq.rigid.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    let _ = writeln!(out, "| check | value | should be |\n|---|---:|---:|");
    let _ = writeln!(out, "| largest rigid-body mode | `{rigid:.2}` cm-1 | `0` |");
    let _ = writeln!(
        out,
        "| Hessian asymmetry | `{:.2e}` Eh/a0^2 | `0` |",
        freq.asymmetry
    );
    let _ = writeln!(
        out,
        "| translational residual | `{:.2e}` Eh/a0^2 | `0` |",
        freq.translational_residual
    );
    let _ = writeln!(out, "| displacement | `{:.1e}` a0 | |", freq.step);
    out.push('\n');
    if let Some(normal) = &freq.normal_modes {
        out.push_str("Normal-mode vectors are in `freq.normal_modes` in the embedded JSON, in the same order as the frequencies. Cartesian patterns have unit sum of squares and follow the supplied atom order and frame; multiply by an amplitude in bohr to displace the included reference geometry. These are directions, not thermal amplitudes. Degenerate modes should be compared as a subspace.\n\n");
        out.push_str("| mode | effective mass / u |\n|---:|---:|\n");
        for (i, mode) in normal.modes.iter().enumerate() {
            let _ = writeln!(out, "| `{}` | `{:.6}` |", i + 1, mode.reduced_mass_u);
        }
        out.push('\n');
    }
    if let Some(ir) = &freq.infrared {
        out.push_str("### Harmonic infrared intensities\n\n");
        let _ = writeln!(
            out,
            "Central dipole differences along unit Cartesian modes, step `{:.3e}` bohr; `{}` additional dipole evaluations. Fixed dipole origin `{:?}` bohr. Derivatives in e/sqrt(m_e) are retained in `freq.infrared`.\n",
            ir.step_bohr, ir.dipole_evaluations, ir.origin_bohr
        );
        out.push_str("| mode | IR / km mol-1 |\n|---:|---:|\n");
        for (i, intensity) in ir.intensities_km_mol.iter().enumerate() {
            if let Some(value) = intensity {
                let _ = writeln!(out, "| {} | `{value:.6}` |", i + 1);
            } else {
                let _ = writeln!(out, "| {} | not an absorption band |", i + 1);
            }
        }
        out.push_str("\nHarmonic electric-dipole strengths only: no Raman activity, broadening, anharmonic correction or calibrated intensity uncertainty. Nonpositive modes have no absorption band. Thermochemical frequency scaling is not applied. Compare summed intensities for degenerate subspaces; finite-difference and SCF noise may leave small forbidden-mode residues.\n\n");
    }
    render_analytic_ir(out, freq);
    render_raman(out, freq);
}

fn render_analytic_ir(out: &mut String, freq: &FrequencyBlock) {
    let Some(ir) = &freq.infrared_analytic else {
        return;
    };
    out.push_str("### Native analytic harmonic IR intensities\n\n");
    if let Some(convention) = &ir.reference_convention {
        let _ = writeln!(out, "ROHF effective-Fock convention: `{convention}`.\n");
    }
    let _ = writeln!(
        out,
        "Algorithm `{}`; `{}` additional unscreened {} SCF reference, reused for `{}` nuclear response solves. Basis `{}`, SCF convergence `{:.1e}`, fixed origin `{:?}` bohr. No dipole finite-difference step. Signed derivatives and raw mode diagnostics are in `freq.infrared_analytic`.\n",
        ir.algorithm,
        ir.scf_evaluations,
        ir.reference,
        ir.response_evaluations,
        ir.basis,
        ir.reference_convergence,
        ir.origin_bohr
    );
    let residual = ir
        .modes
        .iter()
        .flatten()
        .map(|m| m.relative_residual)
        .fold(0.0_f64, f64::max);
    if let (Some(density), Some(energy)) = (
        ir.primary_density_max_difference,
        ir.primary_energy_difference_hartree,
    ) {
        let _ = writeln!(
            out,
            "Primary {} consistency: maximum AO spin-density difference `{density:.3e}`; energy difference `{energy:.3e}` Ha. These checks do not certify root continuity or physical accuracy.\n",
            ir.reference
        );
    }
    if let Some(ks) = &ir.kohn_sham {
        let _ = writeln!(
            out,
            "Functional `{}`; exact exchange `{:.6}`; grid {:?}; points {:?}. Largest true relative GMRES orbital-equation residual `{residual:.3e}`. XC basis, moving-grid and density response use the same functional and grid as the reference.\n",
            ks.functional, ks.exact_exchange, ks.grid, ks.grid_points
        );
        out.push_str("The electronic dipole response includes basis, nuclear and relaxed density motion. The nuclear Hessian and frequencies remain numerical, using the job's gradient/Hessian settings; the IR reference uses the explicitly recorded unscreened Hamiltonian and tighter SCF settings.\n\n");
    } else {
        let _ = writeln!(
            out,
            "Largest CG recurrence relative residual `{residual:.3e}` (not independently recomputed). The electronic dipole response includes basis, nuclear and relaxed density motion. The nuclear Hessian and frequencies remain numerical, using the job's gradient/Hessian settings; the IR reference uses the explicitly recorded unscreened Hamiltonian and tighter SCF settings.\n"
        );
    }
    out.push_str("| mode | IR / km mol-1 |\n|---:|---:|\n");
    for (i, intensity) in ir.intensities_km_mol.iter().enumerate() {
        if let Some(value) = intensity {
            let _ = writeln!(out, "| {} | `{value:.6}` |", i + 1);
        } else {
            let _ = writeln!(out, "| {} | not an absorption band |", i + 1);
        }
    }
    out.push_str("\nNo analytic Hessian, global electronic stability or root-continuity certificate, empirical frequency scaling, broadening or calibrated intensity uncertainty. Compare summed intensities for degenerate mode subspaces.\n\n");
}

fn render_raman(out: &mut String, freq: &FrequencyBlock) {
    if let Some(raman) = &freq.raman {
        out.push_str("### Static harmonic Raman activities\n\n");
        let _ = writeln!(
            out,
            "Response `{}`, mode step `{:.3e}` bohr; `{}` additional polarizability evaluations. Largest displaced-response asymmetry `{:.3e}` a0^3 (a diagnostic, not an activity error bound).\n",
            raman.response,
            raman.step_bohr,
            raman.polarizability_evaluations,
            raman.max_response_asymmetry_au
        );
        if let Some(field) = raman.field_au {
            let _ = writeln!(
                out,
                "Finite-field strength `{field:.3e}` a.u.; `{}` additional field-perturbed SCFs. Two nested central differences amplify SCF/grid noise; refine the field and mode steps separately. Electronic-root and overlap-rank continuity are not certified.\n",
                raman
                    .scf_evaluations
                    .map_or_else(|| "unrecorded".into(), |n| n.to_string())
            );
        }
        if let Some(responses) = &raman.kohn_sham {
            let residual = responses
                .iter()
                .fold(0.0_f64, |r, ks| r.max(ks.relative_residual));
            let _ = writeln!(
                out,
                "Native CPKS: `{}` displaced SCFs; largest true relative residual `{residual:.3e}`. Raw tensors and residuals are retained in `freq.raman.kohn_sham`, positive-mode order, +step then -step. Screened-XC asymmetry is not solely solver noise. Electronic response is analytic at each fixed geometry/grid; nuclear mode derivatives remain central differences. Neither electronic-root continuity nor global stability is certified.\n",
                raman.scf_evaluations.unwrap_or(0)
            );
        }
        if let Some(responses) = &raman.hartree_fock {
            let residual = responses
                .iter()
                .fold(0.0_f64, |r, hf| r.max(hf.relative_residual));
            let _ = writeln!(
                out,
                "Native open-shell CPHF: `{}` displaced SCFs; largest CG recurrence relative residual `{residual:.3e}` (not an independently recomputed true residual). Raw tensors and iteration counts are retained in `freq.raman.hartree_fock`, positive-mode order, +step then -step. ROHF uses shared orbital rotations. Nuclear mode derivatives remain central differences; global stability and electronic-root continuity are not certified.\n",
                raman.scf_evaluations.unwrap_or(0)
            );
        }
        out.push_str(
            "| mode | activity / Angstrom^4/u | depolarization ratio |\n|---:|---:|---:|\n",
        );
        for (i, activity) in raman.activities_angstrom4_u.iter().enumerate() {
            let ratio = raman
                .depolarization_ratios
                .get(i)
                .copied()
                .flatten()
                .map_or_else(|| "undefined".into(), |r| format!("`{r:.6}`"));
            if let Some(value) = activity {
                let _ = writeln!(out, "| {} | `{value:.6}` | {ratio} |", i + 1);
            } else {
                let _ = writeln!(out, "| {} | not a vibrational band | undefined |", i + 1);
            }
        }
        out.push_str("\nStatic off-resonance activities, not laser-dependent intensities or cross sections. Ratios use linearly polarized incident light; a zero activity has undefined ratio. Derivative tensors in a0^2/sqrt(m_e) are retained in `freq.raman`. No thermal weighting, frequency scaling, broadening, resonance correction or calibrated uncertainty is applied. Compare activity sums for degenerate subspaces.\n\n");
        if let Some(intensity) = &raman.intensity {
            raman_intensity::render(out, intensity);
        }
    }
}

/// Thermochemistry, led by the free energy because that is what the calculation
/// was run to produce.
///
/// # Units
///
/// Energies in both Hartree and kcal/mol, entropy in cal/(mol·K). Atomic units
/// are what the payload carries and what everything else in this report quotes,
/// but nobody reads a free energy in Hartree and nobody at all reads an entropy
/// in Hartree per Kelvin. The conversions use constants that already exist, so
/// there is one definition of each rather than a second set of numbers that
/// could drift from the first.
fn render_thermochemistry(out: &mut String, thermo: &ThermoBlock, electronic: f64) {
    let kcal = |e: f64| e / crate::units::HARTREE_PER_KCAL_MOL;

    out.push_str("## Thermochemistry\n\n");
    if let Some(isotopes) = &thermo.isotopes {
        isotopes::render(out, isotopes);
    }
    if let Some(masses) = &thermo.masses_u {
        let _ = writeln!(
            out,
            "Explicit nuclear masses (input atom order): `{masses:?}` u. Frequencies, translation and inertia use these masses; the rotational symmetry number preserves both element and exact mass. Electronic energy and electronic symmetry are unchanged. Nuclear-spin statistical weights are not included.\n"
        );
    }
    if let Some(scale) = thermo.frequency_scale {
        let _ = writeln!(
            out,
            "User-supplied vibrational frequency scale: `{scale}`. Applied to thermochemical \
             ZPE, thermal vibrational energy and entropy (each unless independently overridden below), including quasi-RRHO damping and \
             low-frequency diagnostics. Raw frequencies, frequency-section ZPE, and normal \
             modes remain unscaled. This factor is not calibrated or validated by Qemicore.\n"
        );
    }
    if let Some(scale) = thermo.zpe_scale {
        let _ = writeln!(
            out,
            "Independent zero-point-energy scale: `{scale}`. Applied to raw positive modes, \
             not multiplied by the thermal-frequency scale. Changes thermochemical ZPE and \
             its additive contribution to U/H/G only; entropy, low-frequency diagnostics, \
             raw frequencies, IR and Raman are unchanged. User-supplied, not calibrated by Qemicore.\n"
        );
    }
    render_independent_thermal_scales(out, thermo);
    if let Some(rotors) = &thermo.rotors {
        rotors::render(out, rotors);
    }
    if let Some(scans) = &thermo.rotor_scans {
        rotors::render_scans(out, scans);
    }
    let _ = writeln!(
        out,
        "Rigid rotor / {} oscillator at `{:.2}` K and `{:.0}` Pa. \
         {} molecule{}.\n",
        match thermo.entropy_model.as_str() {
            "quasi-rrho" => "quasi-harmonic",
            _ => "harmonic",
        },
        thermo.temperature,
        thermo.pressure,
        thermo.shape,
        match thermo.symmetry_number {
            Some(sigma) => format!(", symmetry number `{sigma}`"),
            None => String::new(),
        }
    );

    out.push_str("| quantity | Eh | kcal/mol |\n|---|---:|---:|\n");
    let _ = writeln!(out, "| E(elec) | `{electronic:.8}` | |");
    for (label, value) in [
        (
            if thermo.rotors.is_some() || thermo.rotor_scans.is_some() {
                "remaining harmonic ZPE"
            } else {
                "ZPE"
            },
            thermo.zero_point_energy,
        ),
        ("U - E(elec)", thermo.thermal_energy),
        ("H - E(elec)", thermo.enthalpy),
        ("G - E(elec)", thermo.gibbs),
    ] {
        let _ = writeln!(out, "| {label} | `{value:.8}` | `{:.3}` |", kcal(value));
    }
    let _ = writeln!(
        out,
        "| **G total** | `{:.8}` | |",
        electronic + thermo.gibbs
    );
    out.push('\n');

    render_entropy_breakdown(out, thermo);
    render_soft_mode_warning(out, thermo);
}

fn render_entropy_breakdown(out: &mut String, thermo: &ThermoBlock) {
    // Hartree per Kelvin per molecule to cal/(mol K).
    let entropy_units = |s: f64| s / crate::units::HARTREE_PER_KJ_MOL * 1000.0 / 4.184;
    out.push_str("| entropy | cal/(mol K) |\n|---|---:|\n");
    for (label, value) in [
        ("translational", thermo.entropy_translational),
        ("rotational", thermo.entropy_rotational),
        ("vibrational", thermo.entropy_vibrational),
        ("electronic", thermo.entropy_electronic),
    ] {
        let _ = writeln!(out, "| {label} | `{:.3}` |", entropy_units(value));
    }
    if let Some(rotors) = &thermo.rotors {
        let _ = writeln!(
            out,
            "| torsional | `{:.3}` |",
            entropy_units(rotors.entropy_torsional_hartree_per_kelvin)
        );
    }
    if let Some(scans) = &thermo.rotor_scans {
        let _ = writeln!(
            out,
            "| scan-derived torsional | `{:.3}` |",
            entropy_units(scans.entropy_torsional_hartree_per_kelvin)
        );
    }
    let _ = writeln!(
        out,
        "| **total** | `{:.3}` |",
        entropy_units(thermo.entropy)
    );
    out.push('\n');
}

fn render_soft_mode_warning(out: &mut String, thermo: &ThermoBlock) {
    if !thermo.low_frequencies.is_empty() {
        let lowest = thermo
            .low_frequencies
            .iter()
            .fold(f64::INFINITY, |m, w| m.min(*w));
        let count = thermo.low_frequencies.len();
        if thermo.entropy_model == "quasi-rrho" {
            let _ = writeln!(
                out,
                "`{count}` mode(s) below 100 cm-1, the lowest at `{lowest:.1}`, damped \
                 toward a free rotor. Their harmonic entropy would have diverged; this \
                 is bounded, and empirical.\n"
            );
        } else {
            let _ = writeln!(
                out,
                "**`{count}` mode(s) below 100 cm-1**, the lowest at `{lowest:.1}`. The \
                 harmonic entropy of a soft mode diverges as its frequency goes to zero, \
                 so the vibrational term above — and the free energy through it — is not \
                 one this approximation is entitled to. Set \
                 `engine.thermo.entropy = \"quasi-rrho\"` to damp it.\n"
            );
        }
    }
}

/// Explain independently scaled populations and entropy without implying calibration.
fn render_independent_thermal_scales(out: &mut String, thermo: &ThermoBlock) {
    if let Some(scale) = thermo.thermal_scale {
        let _ = writeln!(
            out,
            "Independent thermal vibrational frequency scale: `{scale}`. Applied to raw positive modes in thermal populations above ZPE, not multiplied into the energy or by the inherited frequency scale. Changes U/H/G; ZPE and entropy are unchanged.\n"
        );
    }
    if let Some(scale) = thermo.entropy_scale {
        let _ = writeln!(
            out,
            "Independent vibrational entropy frequency scale: `{scale}`. Applied to raw positive modes in entropy, quasi-RRHO damping and low-frequency diagnostics. Changes S and G; ZPE, U and H are unchanged.\n"
        );
    }
    if thermo.thermal_scale.is_some() || thermo.entropy_scale.is_some() {
        out.push_str("Independent scales are user-supplied, not calibrated by Qemicore. They leave raw frequencies, IR and Raman unchanged. Differently scaled energy and entropy are empirical corrections, not a single partition function; thermodynamic derivative consistency is not guaranteed.\n\n");
    }
}

/// The reaction path, led by the barrier and by whether the ends are distinct.
///
/// The barrier is what a chemist quotes, and it is meaningless if the two ends
/// of the path are the same structure — so the verdict comes first and the
/// numbers second, the same order the frequency section uses.
fn render_irc_hessian_policy(out: &mut String, irc: &IrcBlock) {
    if let Some(corrector) = &irc.corrector {
        let count = |pick: fn(&IrcEndpoint) -> Option<usize>| {
            pick(&irc.forward).unwrap_or(0) + pick(&irc.reverse).unwrap_or(0)
        };
        let _ = writeln!(
            out,
            "Gonzalez-Schlegel corrector: up to `{}` iterations per path step, ending below \
             `{:e}` of the arclength. Corrector gradients beyond the one per step: `{}`; steps \
             that did not reach the tolerance: `{}`. Corrector geometries are not trajectory \
             points.\n",
            corrector.max_iterations,
            corrector.tolerance,
            count(|end| end.corrector_evaluations),
            count(|end| end.corrector_unconverged),
        );
    } else {
        out.push_str(
            "Each path step is one constrained minimum on the local quadratic model \
             (Gonzalez-Schlegel predictor, no corrector iterations).\n\n",
        );
    }
    if irc.retain_hessians == Some(true) {
        out.push_str(
            "Actual Cartesian Hessians are retained in Eh/bohr², as rows indexed by \
             3 * atom + axis in input order. They are not mass-weighted or rigid-projected \
             and are never Bofill estimates; this is not a reaction-path Hamiltonian.\n\n",
        );
    }
    if irc.complete_hessians == Some(true) {
        let _ = writeln!(
            out,
            "Complete Hessian coverage: missing samples, including endpoints, are computed \
             after both paths finish, using a `{:.4}` bohr displacement. Each added sample \
             costs six gradient evaluations per atom; propagation is unchanged.\n",
            irc.step
        );
    } else if irc.retain_hessians == Some(true) {
        out.push_str("Only saddle and scheduled refresh Hessians are retained; endpoints have no extra Hessian.\n\n");
    }
    if let Some(interval) = irc.recompute_hessian {
        let _ = writeln!(
            out,
            "Hessian recomputation every `{interval}` path steps per direction when continuing, \
             using a `{:.4}` bohr displacement. Each refresh costs six gradient evaluations \
             per atom; displaced stencil geometries are not retained trajectory points.\n",
            irc.step
        );
    }
}

fn render_reaction_path(out: &mut String, irc: &IrcBlock) {
    let kcal = |e: f64| e / crate::units::HARTREE_PER_KCAL_MOL;
    out.push_str("## Reaction path\n\n");
    render_irc_hessian_policy(out, irc);
    if irc.endpoint_opt.is_some() {
        out.push_str("Endpoint refinement is a separate unconstrained RFO optimization after both paths and any Hessian completion. Original trajectories, endpoint barriers and connectivity below are unchanged. Refined structures are in JSON; convergence is not Hessian verification of a minimum.\n\n");
    }
    if irc
        .endpoint_opt
        .as_ref()
        .is_some_and(|o| o.verify == Some(true))
    {
        out.push_str("Refinement Hessian verification is enabled: a fresh native Hessian at each converged refined geometry, costing six gradient evaluations per atom. Unconverged refinements are not checked. Path Hessians are not reused, and verification does not establish global minimality or reaction connectivity.\n\n");
    }
    if irc.connects {
        let _ = writeln!(
            out,
            "The two directions reach **distinct structures**, so this saddle connects \
             them. Descended along the mode at `{:.1}` cm-1.\n",
            irc.transition_wavenumber
        );
    } else {
        out.push_str(
            "**The two directions ended at the same structure.** The path slid off one \
             side of the saddle and back, so the barriers below are between a structure \
             and itself and the connectivity is not established.\n\n",
        );
    }

    out.push_str("| | barrier (kcal/mol) | E (Eh) | steps | s | in a basin |\n");
    out.push_str("|---|---:|---:|---:|---:|:--:|\n");
    let mut row = |label: &str, end: &IrcEndpoint| {
        let _ = writeln!(
            out,
            "| {label} | `{:.3}` | `{:.8}` | `{}` | `{:.1}` | {} |",
            kcal(end.barrier),
            end.energy,
            end.steps,
            end.arclength,
            if end.reached_basin { "yes" } else { "**no**" }
        );
    };
    row("forward", &irc.forward);
    row("reverse", &irc.reverse);
    let _ = writeln!(out, "| saddle | | `{:.8}` | | | |", irc.transition_energy);
    out.push('\n');

    // The endpoints themselves, because "which minima" is the question and a
    // barrier without them is a number about structures nobody has seen.
    for (label, end) in [("Forward", &irc.forward), ("Reverse", &irc.reverse)] {
        let _ = writeln!(out, "**{label} endpoint**\n");
        render_irc_refinement(out, end);
        if let Some(count) = end.hessian_completions {
            let _ = writeln!(out, "Hessians added after propagation: `{count}`.\n");
        }
        if let Some(count) = end.hessian_recomputations {
            let _ = writeln!(out, "Fresh Hessians after leaving the saddle: `{count}`.\n");
        }
        if let Some(points) = &end.trajectory {
            if irc.retain_hessians == Some(true) {
                let count = points.iter().filter(|p| p.hessian.is_some()).count();
                let _ = writeln!(
                    out,
                    "Retained Cartesian Hessians: `{count}` (including saddle).\n"
                );
            }
            let _ = writeln!(
                out,
                "Retained trajectory: `{}` evaluated points, including the starting saddle \
                 and this endpoint. Coordinates (bohr), energies (Eh), outward accumulated \
                 step lengths (sqrt(me) bohr), and projected mass-weighted gradient norms \
                 (Eh/(sqrt(me) bohr)) are in the result JSON and embedded JSON below.\n",
                points.len()
            );
            let gradients = points.iter().filter(|p| p.gradient.is_some()).count();
            if gradients > 0 {
                let _ = writeln!(
                    out,
                    "Cartesian energy gradients: `{gradients}` points in Eh/bohr, in input \
                     atom/axis order, available in JSON. These are dE/dx, not forces; \
                     neither mass-weighted nor rigid-projected. The gradient_norm field \
                     remains the projected mass-weighted convergence diagnostic.\n"
                );
            }
        }
        out.push_str("| atom | x (A) | y (A) | z (A) |\n|---|---:|---:|---:|\n");
        for (symbol, position) in end.symbols.iter().zip(&end.geometry) {
            let _ = writeln!(
                out,
                "| {symbol} | `{:.6}` | `{:.6}` | `{:.6}` |",
                Length::bohr(position[0]).as_angstrom(),
                Length::bohr(position[1]).as_angstrom(),
                Length::bohr(position[2]).as_angstrom()
            );
        }
        out.push('\n');
    }
}

fn render_irc_refinement(out: &mut String, end: &IrcEndpoint) {
    if let Some(r) = &end.refinement {
        let _ = writeln!(
            out,
            "Separate endpoint refinement: {} after `{}` cycles; E = `{:.10}` Eh, electronic barrier = `{:.6}` Eh, maximum projected force = `{:.3e}` Eh/bohr.\n",
            if r.converged {
                "converged"
            } else {
                "**not converged**"
            },
            r.cycles,
            r.energy,
            r.barrier,
            r.max_force
        );
        if let Some(v) = &r.verification {
            let _ = writeln!(
                out,
                "Refinement Hessian character: `{}` imaginary modes (expected `{}`); {}. Lowest wavenumbers: `{:?}` cm^-1; displacement `{:.4}` bohr.\n",
                v.imaginary,
                v.expected,
                if v.imaginary == v.expected {
                    "consistent with a local minimum at the requested convergence thresholds"
                } else {
                    "**character mismatch**"
                },
                v.lowest_wavenumbers,
                v.step
            );
        } else {
            out.push_str("No minimum-character verification.\n\n");
        }
    }
}

/// The band, led by the barrier and by whether an image actually sits at the
/// saddle.
///
/// The profile is the point of a band — a single barrier number says nothing
/// about whether the path has one maximum or three — so every image gets a row
/// with its energy relative to the reactant.
fn render_neb_verification(
    out: &mut String,
    endpoints: &crate::schema::result::NebEndpointOptimizations,
) {
    if endpoints.settings.verify != Some(true) {
        return;
    }
    out.push_str("Endpoint Hessian character: fresh native checks at converged optimized geometries, before alignment. These diagnose local curvature, not global minima or distinct basins.\n\n");
    for (name, endpoint) in [
        ("reactant", &endpoints.reactant),
        ("product", &endpoints.product),
    ] {
        if let Some(v) = &endpoint.optimization.verification {
            let evaluations = endpoint
                .verification_evaluations
                .map_or_else(|| "unavailable".into(), |n| n.to_string());
            let _ = writeln!(
                out,
                "{name}: `{}` imaginary modes (expected `{}`); displacement `{:.6}` bohr; lowest wavenumbers `{:?}` cm⁻¹; additional gradient evaluations `{evaluations}`.\n",
                v.imaginary, v.expected, v.step, v.lowest_wavenumbers
            );
        } else if !endpoint.optimization.converged {
            let _ = writeln!(
                out,
                "{name}: Hessian check skipped because endpoint optimization did not converge; no minimum-character claim.\n"
            );
        } else {
            let _ = writeln!(
                out,
                "{name}: Hessian verification record unavailable; absence is not successful verification.\n"
            );
        }
    }
}

fn render_band_adaptation(out: &mut String, a: &crate::schema::result::NebAdaptation) {
    if let Some(p) = &a.prune {
        let _ = writeln!(
            out,
            "Native image pruning: `{}` removed; minimum `{}` interior images; adjacent-distance eligibility `{:.6}` bohr. Endpoints, the climbing image, the first highest interior image and strict sampled energy extrema are protected. The minimum is a floor, not a target; pruning does not certify path accuracy.\n",
            p.removals, p.min_images, p.min_spacing
        );
    }
    let _ = writeln!(
        out,
        "Geometric adaptive insertion: `{}` initial interior images, `{}` inserted, cap `{}`. Largest final adjacent-image distance `{:.6}` bohr; requested `{:.6}` bohr; spacing satisfied `{}`. Distances use full 3N Cartesians, not atom RMSD. Spacing and force convergence are independent; neither certifies the reaction channel or an energy error bound.\n",
        a.initial_images,
        a.insertions,
        a.max_images,
        a.largest_spacing,
        a.max_spacing,
        a.spacing_satisfied
    );
    if let (Some(limit), Some(gap), Some(satisfied)) = (
        a.max_energy_gap,
        a.largest_energy_gap,
        a.energy_gap_satisfied,
    ) {
        let _ = writeln!(
            out,
            "Energy-aware insertion: largest final absolute adjacent-image energy gap `{gap:.6e}` Eh; requested `{limit:.6e}` Eh; energy gap satisfied `{satisfied}`. Violating energy gaps take priority over geometric spacing; the largest gap wins, with exact ties resolved by lowest segment index. This sampling heuristic does not bound barrier errors or detect unsampled extrema.\n"
        );
    }
}

fn render_band(out: &mut String, neb: &NebBlock) {
    let kcal = |e: f64| e / crate::units::HARTREE_PER_KCAL_MOL;
    out.push_str("## Reaction band\n\n");
    if let Some(a) = &neb.adaptive {
        render_band_adaptation(out, a);
    }
    if let Some(endpoints) = &neb.endpoint_opt {
        out.push_str("Native RFO endpoint optimization was requested before alignment and interpolation. Endpoint records retain their original frames; the product is then aligned for the band. The barrier references the prepared reactant, while top-level electronic results describe the input reactant. Force convergence does not verify minimum character or distinct basins.\n\n");
        out.push_str("| endpoint | converged | cycles | evaluations | initial E / Eh | final E / Eh |\n|---|:---:|---:|---:|---:|---:|\n");
        for (name, endpoint) in [
            ("reactant", &endpoints.reactant),
            ("product", &endpoints.product),
        ] {
            let _ = writeln!(
                out,
                "| {name} | {} | {} | {} | `{:.8}` | `{:.8}` |",
                endpoint.optimization.converged,
                endpoint.optimization.cycles,
                endpoint.evaluations,
                endpoint.optimization.initial_energy,
                endpoint.energy
            );
        }
        out.push_str("\nCycle-limited endpoints remain in the band with explicit warnings; band convergence only tests interior images. Full initial/final coordinates and gradients are in the embedded JSON.\n\n");
        render_neb_verification(out, endpoints);
    }
    let verdict = match neb.climbing {
        Some(_) if neb.converged => {
            "A climbing image converged at the top, so the barrier is an estimate \
                    of the saddle."
        }
        Some(_) => "A climbing image was engaged but did not converge; the barrier is provisional.",
        None => {
            "**No climbing image**: the band brackets the saddle without reaching \
                 it, so the barrier is a lower bound."
        }
    };
    let _ = writeln!(
        out,
        "{verdict} {} after `{}` iterations.\n",
        if neb.converged {
            "Converged"
        } else {
            "**Did not converge**"
        },
        neb.iterations
    );
    let _ = writeln!(
        out,
        "Barrier `{:.3}` kcal/mol; reaction energy `{:.3}` kcal/mol.\n",
        kcal(neb.barrier),
        kcal(neb.reaction_energy)
    );

    out.push_str("| image | dE (kcal/mol) | max force | |\n|---:|---:|---:|:--|\n");
    for (i, image) in neb.images.iter().enumerate() {
        let mark = match (Some(i) == neb.climbing, i == neb.highest) {
            (true, _) => " climbing",
            (false, true) => " highest",
            _ => "",
        };
        let _ = writeln!(
            out,
            "| {i} | `{:.3}` | `{:.2e}` |{mark} |",
            kcal(image.relative_energy),
            image.max_force
        );
    }
    out.push('\n');

    // The transition-state guess itself, because that is what the next job
    // takes and a barrier without it is a number nobody can act on. A stored
    // document whose `highest` names no image has no guess to print; the
    // engine never writes one, and a foreign file must not panic the reader.
    let Some(guess) = neb.images.get(neb.highest) else {
        return;
    };
    let _ = writeln!(
        out,
        "**Transition-state guess** (image `{}`)\n",
        neb.highest
    );
    out.push_str("| atom | x (A) | y (A) | z (A) |\n|---|---:|---:|---:|\n");
    for (symbol, position) in neb.symbols.iter().zip(&guess.geometry) {
        let _ = writeln!(
            out,
            "| {symbol} | `{:.6}` | `{:.6}` | `{:.6}` |",
            Length::bohr(position[0]).as_angstrom(),
            Length::bohr(position[1]).as_angstrom(),
            Length::bohr(position[2]).as_angstrom()
        );
    }
    out.push('\n');
}

fn status_word(status: Status) -> &'static str {
    match status {
        Status::Ok => "ok",
        Status::Warn => "warn",
        Status::Fail => "fail",
    }
}

/// Free text as a TOML basic string, quotes included.
///
/// Not `{:?}`: Rust's `Debug` writes `\0` for NUL and the braced `\u{200b}`
/// form for the other control, format and combining characters it escapes,
/// and TOML reads neither.
/// Controls become `\uXXXX` here and all other Unicode is written as it is.
/// Text that `Debug` left alone, or escaped only as `\"`, `\\`, `\t`, `\n` or
/// `\r`, comes out byte for byte as before.
fn toml_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn render_spectral(out: &mut String, s: &crate::schema::spectral::SpectralInfo) {
    let _ = writeln!(
        out,
        "### Native spectral-sector diagnostic\n\n`{}` alpha / `{}` beta electrons in `{}` orbitals (`{}` determinants). Total Ritz energy `{:.12}` Ha; electronic `{:.12}`, nuclear `{:.12}`, folded core `{:.12}` Ha.\n\nStop: `{:?}`; measured electronic residual `{:.6e}` Ha after `{}` Ritz solves and `{}` actions (`{}` restarts, final subspace `{}`).\n\n{}\n",
        s.alpha_electrons,
        s.beta_electrons,
        s.orbitals,
        s.determinants,
        s.total_energy_ha,
        s.electronic_energy_ha,
        s.nuclear_repulsion_ha,
        s.core_energy_ha,
        s.stop,
        s.residual_norm_ha,
        s.iterations,
        s.operator_applications,
        s.restarts,
        s.subspace_dimension,
        s.model
    );
    if let Some(block) = &s.roots {
        render_spectral_roots(out, block);
    }
}

fn render_resource(out: &mut String, r: &ResourceInfo) {
    out.push_str("## Resource estimate\n\n");
    let _ = writeln!(
        out,
        "`{}` spatial orbitals, `{}` system qubits; `λ = {:.4}` Ha (one-body `{:.4}`, two-body \
         `{:.4}`) to `ε = {:.1e}` Ha: **`{:.3e}` walk-operator queries**, surface-code distance \
         `{}`, `{}` physical data qubits, `{:.3e}` s. Among the shared pre-encoding terms, precision {} dominant.",
        r.orbitals,
        r.system_qubits,
        r.lambda,
        r.lambda_one_body,
        r.lambda_two_body,
        r.precision,
        r.queries,
        r.code_distance,
        r.physical_qubits,
        r.seconds,
        if r.precision_is_dominant {
            "is"
        } else {
            "is not"
        }
    );
    render_resource_budget(out, r);
    render_resource_encodings(out, r);
    render_df_allocation(out, r);
    render_df_enclosed_allocation(out, r);
    render_resource_joint_allocation(out, r);
    render_resource_diagnostics(out, r);
    if let Some(force) = &r.force_cost {
        force_cost::render(out, force);
    }
    if let Some(layout) = &r.layout {
        render_resource_layout(out, layout);
    }
}

/// Each encoding row laid out by lattice surgery (`resource.layout`).
fn render_resource_layout(out: &mut String, layout: &crate::schema::costing::LayoutInfo) {
    let _ = writeln!(
        out,
        "\n### Lattice-surgery layout\n\nA `{}` data block beside `{}` `{}` block(s) \
         (acceptance `{:.6}`), `{}` storage tile(s) each and `{}` extra tile(s); every tile \
         charged in every code cycle, `T` = `4` per Toffoli.\n",
        layout.block,
        layout.factories,
        layout.distillation,
        layout.acceptance,
        layout.storage_per_factory,
        layout.extra_tiles
    );
    out.push_str(
        "| encoding | logical qubits | T | tiles (data / distillation) | steps per T | d | \
         physical qubits | seconds |\n|---|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for row in &layout.rows {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{:.4e}` | `{}` (`{}` / `{}`) | `{:.4}` | `{}` | `{}` | `{:.4e}` |",
            row.encoding,
            row.logical_qubits,
            row.t_count,
            row.tiles,
            row.data_tiles,
            row.distillation_tiles,
            row.steps_per_t,
            row.code_distance,
            row.physical_qubits,
            row.seconds
        );
    }
}

/// The resource-level budget: what it omits, its terms, and the ladder record
/// behind a basis term when one was composed.
fn render_resource_budget(out: &mut String, r: &ResourceInfo) {
    if !r.budget_omits.is_empty() {
        let _ = writeln!(out, "\nThe budget omits: {}.", r.budget_omits.join("; "));
    }
    if let Some(budget) = &r.budget {
        out.push_str(
            "\nProspective quantum-energy budget (not the classical energy uncertainty):\n\n",
        );
        out.push_str("| term | − Eh | + Eh | basis |\n|---|---:|---:|---|\n");
        for term in &budget.terms {
            let _ = writeln!(
                out,
                "| {:?} | `{:.6e}` | `{:.6e}` | {} |",
                term.kind,
                term.minus,
                term.plus,
                term.basis.tag()
            );
        }
        let _ = writeln!(
            out,
            "\nCombined by `{:?}`. Omissions above still apply{}.\n",
            budget.combination,
            if budget.omitted.is_empty() {
                ""
            } else {
                ", so no total and no overall confidence label is stated"
            }
        );
    }
    if let Some(basis) = &r.basis {
        let _ = writeln!(
            out,
            "Basis term: the Hamiltonian is built in `{}`, the largest of `{}` ladder rungs. Last \
             Hartree–Fock increment `{:.6e}` Ha, MP2 correlation distance from its extrapolated \
             limit `{:.6e}` Ha, extrapolation residual `{:.6e}` Ha; their sum on the lower side \
             only. A Hartree–Fock/MP2-level heuristic for the exact-in-basis energy, not a bound.\n",
            basis.largest,
            basis.rungs,
            basis.reference_residual_ha,
            basis.correlation_gap_ha,
            basis.correlation_residual_ha
        );
    }
}

fn render_resource_joint_allocation(out: &mut String, r: &ResourceInfo) {
    if let Some(a) = &r.joint_allocation {
        let _ = writeln!(
            out,
            "\nJoint allocation at `{:.6e}` Ha: {}.\n\n{}\n",
            a.target,
            a.selected.map_or_else(
                || "no feasible family; reference rows are unallocated".to_string(),
                |r| format!("selected {r:?}")
            ),
            a.convention
        );
        out.push_str("| family | candidate | rank-history index | Toffolis | logical qubits |\n|---|---:|---:|---:|---:|\n");
        for f in &a.families {
            let _ = writeln!(
                out,
                "| {:?} | {:?} | {:?} | {} | {} |",
                f.representation,
                f.candidate,
                f.rank_index,
                f.counts
                    .map_or_else(|| "unavailable".into(), |c| c.toffolis.to_string()),
                f.counts
                    .map_or_else(|| "unavailable".into(), |c| c.logical_qubits.to_string())
            );
            if f.unavailable {
                let _ = writeln!(
                    out,
                    "\n{:?} is unavailable on this retained provider; no allocation history or cost was fabricated.\n",
                    f.representation
                );
            }
        }
    }
}

fn render_resource_encodings(out: &mut String, r: &ResourceInfo) {
    if !r.encodings.is_empty() {
        out.push('\n');
        out.push_str(
            "| encoding | L | Ξ | λ | Toffolis/step | Toffolis | logical qubits | distance | \
             physical data qubits | seconds |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for e in &r.encodings {
            let _ = writeln!(
                out,
                "| {} | {} | {} | `{:.4}` | `{}` | `{:.3e}` | `{}` | `{}` | `{}` | `{:.3e}` |",
                e.encoding,
                e.rank,
                e.eigenvectors
                    .map_or_else(|| "—".to_string(), |xi| xi.to_string()),
                e.lambda,
                e.toffolis_per_step,
                e.toffolis,
                e.logical_qubits,
                e.code_distance,
                e.physical_qubits,
                e.seconds
            );
        }
        for e in &r.encodings {
            let _ = writeln!(out, "\n{}", e.model);
            let precision = if e.encoding == "double-factorization" {
                r.df_allocation
                    .as_ref()
                    .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
                    .and_then(|c| c.qpe_precision)
                    .or_else(|| {
                        r.df_enclosed_allocation
                            .as_ref()
                            .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
                            .and_then(|c| c.qpe_precision_ha)
                    })
                    .unwrap_or(r.precision)
            } else if let Some(qpe) = e
                .thc_allocation
                .as_ref()
                .and_then(crate::schema::thc_allocation::Report::selected_qpe)
            {
                qpe
            } else {
                r.precision
            };
            render_coefficient_precision(out, e, precision);
            if let Some(fit) = &e.thc_fit {
                render_thc_fit(out, fit);
            }
            if let Some(offset) = &e.energy_offset {
                let _ = writeln!(
                    out,
                    "\n### {} energy restoration\n\nAdd `{:.12}` Ha to the **unnormalized ideal encoded eigenvalue**, not to the classical total energy. Contributions (Ha): one-body trace `{:.12}`, factor centering `{:.12}`, amplification identity `{:.12}`, nuclei `{:.12}`, electronic core `{:.12}`.\n\n{}\n",
                    e.encoding,
                    offset.total,
                    offset.one_body_trace,
                    offset.factor_centering,
                    offset.amplification,
                    offset.nuclear_repulsion,
                    offset.core_energy,
                    offset.convention
                );
            }
            if let Some(budget) = &e.budget {
                render_encoding_budget(out, &e.encoding, budget);
            }
            if let Some(factory) = &e.factory {
                render_factory(out, &e.encoding, factory);
            }
            if let Some(factory) = &e.parallel_factory {
                render_parallel_factory(out, &e.encoding, factory);
            }
            if let Some(factory) = &e.factory_optimization {
                render_factory_optimization(out, &e.encoding, factory);
            }
            if let Some(factory) = &e.heterogeneous_optimization {
                heterogeneous_optimization::render(out, &e.encoding, factory);
            }
            if let Some(counts) = &e.logical_counts {
                logical_counts::render(out, &e.encoding, counts);
            }
        }
    }
}

fn render_df_enclosed_allocation(out: &mut String, r: &ResourceInfo) {
    let Some(a) = &r.df_enclosed_allocation else {
        return;
    };
    let _ = writeln!(
        out,
        "\n### Enclosed DF allocation\n\n`{}` evaluated {} candidates against the original source. Thresholds (Ha): `{:?}`; coefficient bits `{:?}`; orbital bits `{:?}`. Target `{:.6e}` Ha; outward AO/active prior `{:.6e}` Ha.\n\n{}\n",
        a.method,
        a.candidates.len(),
        a.thresholds_ha,
        a.coefficient_bits,
        a.rotation_bits,
        a.target_ha,
        a.prior_bound_ha,
        a.model
    );
    if let Some(c) = a.selected.and_then(|i| a.candidates.get(i)) {
        let energy = |value: Option<f64>| {
            value.map_or_else(|| "not recorded".into(), |v| format!("{v:.6e}"))
        };
        let _ = writeln!(
            out,
            "Selected threshold `{:.6e}` Ha, {} factors / {} eigenvalues, coefficient/orbital bits `{}/{}`, preparation bits `{:?}`. Non-QPE bound `{}` Ha; downward QPE remainder `{}` Ha; actual restoration `{:.12}` Ha. Costs and the live DF enclosure describe this candidate.\n",
            c.threshold_ha,
            c.rank,
            c.eigenvectors,
            c.coefficient_bits,
            c.rotation_bits,
            c.preparation_bits,
            energy(c.non_qpe_bound_ha),
            energy(c.qpe_precision_ha),
            c.restored_total_ha
        );
    } else {
        out.push_str("No feasible candidate: the unallocated reference DF row or its absence is retained. This is not successful allocation.\n");
    }
}

fn render_df_allocation(out: &mut String, r: &crate::schema::result::ResourceInfo) {
    let Some(a) = &r.df_allocation else { return };
    let widths = match (a.min_rotation_bits, a.max_rotation_bits) {
        (Some(min), Some(max)) => format!(
            "rotation-width search `{min}`–`{max}`; reference rotation bits `{}`",
            a.rotation_bits
        ),
        _ => format!("fixed rotation bits `{}` (cost-only)", a.rotation_bits),
    };
    let family = if a.uniform_preparation.is_some() {
        "threshold/coefficient/orbital/root/conditional combinations"
    } else if a.min_rotation_bits.is_some() {
        "threshold/coefficient/rotation triples"
    } else {
        "threshold/width pairs"
    };
    let _ = writeln!(
        out,
        "\n### DF joint algorithmic allocation\n\n`{}` evaluated `{}` {}. C41 thresholds (Ha): `{:?}`; coefficient bits `{}`–`{}`; {}. Algorithmic allowance `{:.6e}` Ha; inherited bounded factorization `{:.6e}` Ha.\n",
        a.method,
        a.candidates.len(),
        family,
        a.thresholds,
        a.min_bits,
        a.max_bits,
        widths,
        a.target,
        a.fixed_bound
    );
    if let Some(w) = a.uniform_preparation {
        let _ = writeln!(
            out,
            "Preparation-width search: root `{}`–`{}`, conditional `{}`–`{}`; every declared combination is retained.\n",
            w.min_root_bits, w.max_root_bits, w.min_conditional_bits, w.max_conditional_bits
        );
    }
    if let Some(c) = a.selected.and_then(|i| a.candidates.get(i)) {
        let energy = |value: Option<f64>| {
            value.map_or_else(|| "not recorded".into(), |v| format!("{v:.6e}"))
        };
        let mut rotation = c.rotation_bits.map_or_else(String::new, |bits| {
            format!(
                " + rotation bound `{}` Ha (orbital bits `{bits}`)",
                energy(c.rotation_bound)
            )
        });
        if let Some(p) = c.uniform_preparation {
            let _ = write!(
                rotation,
                " + uniform preparation bound `{}` Ha (root bits `{}`, conditional bits `{}`)",
                energy(p.bound),
                p.root_bits,
                p.conditional_bits
            );
        }
        let _ = writeln!(
            out,
            "Selected threshold `{:.6e}` Ha, retained factors `{}`, eigenvalues `{}`, coefficient bits `{}`, QPE precision `{}` Ha. Reconstructed-factor bound `{:.6e}` Ha + fixed-T-prime shift `{:.6e}` Ha + coefficient bound `{}` Ha{}, together with the inherited term, give `{}` Ha before QPE. The DF cost, factory and energy restoration describe this selected candidate.\n",
            c.threshold,
            c.rank,
            c.eigenvectors,
            c.coefficient_bits,
            energy(c.qpe_precision),
            c.second_factorization_bound,
            c.one_body_bound,
            energy(c.coefficient_bound),
            rotation,
            energy(c.non_qpe_bound)
        );
    } else {
        out.push_str("No feasible representable DF candidate was selected. The reference DF row, or its absence, is retained; the algorithmic allowance is not reported as met.\n\n");
    }
    out.push_str("All candidate records, including unsupported empty factorizations, remain in the result document. Resource-level precision and other encodings retain their own controls. This is not a complete chemical- or circuit-accuracy certificate.\n\n");
    let _ = writeln!(out, "{}\n", a.convention);
}

fn render_uniform_preparation(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    if let Some(p) = &e.uniform_preparation {
        let accounting = if p.enclosure.is_some() {
            "Descriptive legacy uniform diagnostic only; the outward enclosure below replaces this point-arithmetic Numeric contribution."
        } else {
            "Uniform-only contribution, included once in the Numeric budget; coefficient and orbital errors remain separate."
        };
        let _ = writeln!(
            out,
            "\n### {} uniform preparation\n\n`{}` with matching `{}` costs: root/conditional angle widths {}/{} bits. Root failure probability `{:.6e}`; root bound `{:.6e}` Ha + conditional bound `{:.6e}` Ha = **`{:.6e}` Ha**. {accounting} QPE allowance is not a total accuracy target.\n\n{}\n",
            e.encoding,
            p.method,
            p.cost_method,
            p.root_bits,
            p.conditional_bits,
            p.root.failure_probability,
            p.root_bound,
            p.conditional_bound,
            p.bound,
            p.convention
        );
        if let Some(b) = &p.enclosure {
            let _ = writeln!(
                out,
                "\n#### Source-bound uniform enclosure\n\n`{}` using `{}`. Base `{}` is the pre-uniform reference. Root alias denominator `{}`; actual integer controls and inclusive probabilities are retained in JSON. Root upper `{:.10e}` Ha + conditional upper `{:.10e}` Ha gives uniform-only upper `{:.10e}` Ha, included once.\n\nOutward-composed AO/active/encoding/uniform correction: `[-{:.10e}, +{:.10e}]` Ha. This final correction supersedes the pre-uniform combined correction below, not its independent budget term.\n\n{}\n",
                b.method,
                b.native_method,
                b.base_method,
                b.denominator,
                b.root_upper_ha,
                b.conditional_upper_ha,
                b.operator_norm_upper_ha,
                b.combined_minus_ha,
                b.combined_plus_ha,
                b.model
            );
        }
        if p.enclosure
            .as_ref()
            .map_or(p.bound, |b| b.operator_norm_upper_ha)
            > precision
        {
            let _ = writeln!(
                out,
                "Uniform preparation error bound exceeds the requested QPE allowance.\n"
            );
        }
    }
}

fn render_coefficient_precision(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    render_uniform_preparation(out, e, precision);
    render_df_coefficient_precision(out, e, precision);
    render_thc_coefficient_precision(out, e, precision);
    render_thc_rotation_precision(out, e, precision);
    render_thc_preparation(out, e, precision);
    render_df_rotation_precision(out, e, precision);
    render_df_operator_bound(out, e);
    render_thc_operator_bound(out, e);
    render_sf_allocation(out, e);
    render_thc_allocation(out, e);
    let precision = e
        .allocation
        .as_ref()
        .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
        .and_then(|c| c.qpe_precision)
        .or_else(|| {
            e.sf_enclosed_allocation
                .as_ref()
                .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
                .and_then(|c| c.qpe_precision_ha)
        })
        .unwrap_or(precision);
    if let Some(p) = &e.coefficient_precision {
        let accounting = if e.sf_operator_bound.is_some() {
            "Descriptive legacy coefficient diagnostic only; replaced in the Numeric budget by the finite-table SF operator enclosure below, not added again."
        } else {
            "Included once in this encoding's Numeric budget term; not a full circuit-accuracy certificate."
        };
        let _ = writeln!(
            out,
            "\n### {} coefficient precision\n\n`{}`: {} keep bits, {} root branches and {} unique orbital pairs. Root-weight error `{:.6e}` Ha + conditional-operator error `{:.6e}` Ha = **`{:.6e}` Ha**. {}\n\n{}\n",
            e.encoding,
            p.method,
            p.coefficient_bits,
            p.branches.len(),
            p.orbital_pairs,
            p.root_bound,
            p.conditional_bound,
            p.bound,
            accounting,
            p.convention
        );
        if p.bound > precision {
            out.push_str("\nThis coefficient bound exceeds the requested QPE precision; additional phase-estimation steps cannot reduce it.\n");
        }
    }
    if let Some(b) = &e.sf_operator_bound {
        let _ = writeln!(
            out,
            "\n### Enclosed finite-table SF operator\n\n`{}` using `{}`: {} orbitals, {} factors, {} keep bits and actual lambda `{:.6e}` Ha. Scalar / one-body / two-body discrepancy bounds: `{:.6e}` / `{:.6e}` / `{:.6e}` Ha; outward norm bound `{:.6e}` Ha. Actual restored total `{:.6e}` Ha is compared with separate core `{:.6e}` and nuclear `{:.6e}` constants.\n\nOutward-composed AO/active/SF correction about the finite SF ground energy: `[-{:.6e}, +{:.6e}]` Ha.\n\n{}\n",
            b.method,
            b.native_method,
            b.orbitals,
            b.factors,
            b.coefficient_bits,
            b.lambda_ha,
            b.scalar_upper_ha,
            b.one_body_upper_ha,
            b.two_body_upper_ha,
            b.operator_norm_upper_ha,
            b.restored_total_ha,
            b.reference_scalar_ha,
            b.common_scalar_ha,
            b.combined_minus_ha,
            b.combined_plus_ha,
            b.model
        );
    }
}

fn render_thc_coefficient_precision(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    let Some(p) = &e.thc_coefficient_precision else {
        return;
    };
    let accounting = if e.thc_operator_bound.is_some() {
        "Descriptive legacy coefficient diagnostic only; replaced by the enclosed THC operator term, not added again."
    } else {
        "included once in this encoding's Numeric budget."
    };
    let _ = writeln!(
        out,
        "\n### tensor-hypercontraction coefficient precision\n\n`{}`: {} keep bits and {} retained one-body/triangular labels. Direct coefficient replacement bound **`{:.6e}` Ha**, {accounting} Probability L1 `{:.6e}` is a separate diagnostic. Exact sampler outcomes use decimal strings; witness `{}`. Ideal lambda and electronic/nuclear/core offsets stay fixed. Not a full circuit-accuracy certificate.\n\n{}\n",
        p.method,
        p.coefficient_bits,
        p.branches.len(),
        p.bound,
        p.probability_l1,
        p.witness_hash,
        p.convention
    );
    if p.bound > precision {
        out.push_str("\nThis coefficient bound exceeds the requested QPE precision; additional phase-estimation steps cannot reduce it.\n");
    }
}

fn render_thc_preparation(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    let Some(p) = &e.thc_preparation else {
        return;
    };
    let r = &p.register;
    let accounting = if p.enclosure.is_some() {
        "Descriptive legacy preparation diagnostic only; replaced by the enclosed THC/preparation total, not added again."
    } else {
        "included once."
    };
    let _ = writeln!(
        out,
        "\n### tensor-hypercontraction flagged preparation\n\n`{}`: two {}-bit label registers, {} valid labels and {} preparation bits. Failure probability `{:.6e}`; preparation-only bound `{:.6e}` Ha, {accounting} Coefficient/rotation/preparation combined bound `{:.6e}` Ha. Failure identity weight `{:.6e}` Ha remains separate from original scalar restoration. Cost variant `{}`; witness `{}`.\n\n{}\n",
        p.method,
        r.register_bits,
        r.entries,
        r.angle_bits,
        r.failure_probability,
        p.preparation_bound,
        p.combined_bound,
        p.failure_identity,
        p.cost_method,
        p.witness_hash,
        p.convention
    );
    if !r.exact_target_reachable {
        out.push_str("\nThis padded layout retains a one-round failure floor even with arbitrarily fine preparation angles.\n");
    }
    if p.combined_bound > precision {
        out.push_str("\nThe composed replacement bound exceeds QPE precision; additional QPE steps cannot reduce it.\n");
    }
    render_thc_preparation_enclosure(out, p);
}

fn render_thc_preparation_enclosure(
    out: &mut String,
    p: &crate::schema::thc_precision::PreparationInfo,
) {
    let Some(i) = &p.enclosure else {
        return;
    };
    let r = &i.register;
    let _ = writeln!(
        out,
        "\n### Enclosed THC preparation\n\n`{}` / `{}`: {} orbitals, {} leaves, {} valid labels in {} index bits; exact turn `{}` / 2^{}. Failure in `[{:.6e}, {:.6e}]`, success in `[{:.6e}, {:.6e}]`. Failure identity in `[{:.6e}, {:.6e}]` Ha; preparation-only upper `{:.6e}` Ha. Total finite THC/preparation operator bound `{:.6e}` Ha replaces the base THC and legacy preparation terms. Base THC evidence remains the unchanged pre-preparation reference. Lambda `{:.6e}` Ha and original restoration `{:.6e}` Ha remain fixed.\n\nOutward-composed AO/active/THC/preparation correction: `[-{:.6e}, +{:.6e}]` Ha.\n\n{}\n",
        i.method,
        i.native_method,
        i.orbitals,
        i.leaves,
        r.valid_states,
        r.index_bits,
        r.numerator.as_deref().unwrap_or("none"),
        r.angle_bits,
        r.failure[0],
        r.failure[1],
        r.success[0],
        r.success[1],
        i.failure_identity_ha[0],
        i.failure_identity_ha[1],
        i.preparation_upper_ha,
        i.operator_norm_upper_ha,
        i.lambda_ha,
        i.restored_total_ha,
        i.combined_minus_ha,
        i.combined_plus_ha,
        i.model
    );
}

fn render_thc_rotation_precision(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    let Some(p) = &e.thc_rotation_precision else {
        return;
    };
    let accounting = if e.thc_operator_bound.is_some() {
        "Descriptive legacy rotation diagnostic only; replaced by the enclosed THC operator term, not added again."
    } else {
        "included once as a separate Numeric budget term."
    };
    let _ = writeln!(
        out,
        "\n### tensor-hypercontraction orbital rotation precision\n\n`{}`: {} coefficient bits and {} angle bits. Rotation-only bound **`{:.6e}` Ha**, {accounting} Coefficient plus rotation bound `{:.6e}` Ha; coefficient error is not counted twice. Complete orbital/angle witnesses use exact signed decimal turn numerators; binding `{}`. Not a full circuit-accuracy certificate.\n\n{}\n",
        p.method,
        p.coefficient_bits,
        p.rotation_bits,
        p.rotation_bound,
        p.combined_bound,
        p.witness_hash,
        p.convention
    );
    if p.combined_bound > precision {
        out.push_str("\nThe combined coefficient/rotation bound exceeds this encoding's QPE precision; additional phase-estimation steps cannot reduce it.\n");
    }
}

fn render_df_rotation_precision(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    let Some(p) = &e.df_rotation_precision else {
        return;
    };
    let accounting = if e.df_operator_bound.is_some() {
        "Descriptive legacy rotation diagnostic only; replaced by the enclosed DF operator term, not added again."
    } else {
        "Included once as a separate Numeric budget term."
    };
    let _ = writeln!(
        out,
        "\n### double-factorization orbital rotation precision\n\n`{}`: {} coefficient bits and {} angle bits. Rotation-only bound **`{:.6e}` Ha**. {} Coefficient plus rotation bound `{:.6e}` Ha; the coefficient term is not counted twice. Not a full circuit-accuracy certificate.\n\n{}\n",
        p.method,
        p.coefficient_bits,
        p.rotation_bits,
        p.rotation_bound,
        accounting,
        p.combined_bound,
        p.convention
    );
    if p.combined_bound > precision {
        out.push_str("\nThe combined coefficient/rotation bound exceeds this encoding's QPE precision; additional phase-estimation steps cannot reduce it.\n");
    }
}

fn render_df_coefficient_precision(
    out: &mut String,
    e: &crate::schema::result::EncodingInfo,
    precision: f64,
) {
    let Some(p) = &e.df_coefficient_precision else {
        return;
    };
    let accounting = if e.df_operator_bound.is_some() {
        "Descriptive legacy coefficient diagnostic only; replaced by the enclosed DF operator term, not added again."
    } else {
        "Included once in this encoding's Numeric budget term at fixed ideal rotations; not a full circuit-accuracy certificate."
    };
    let _ = writeln!(
        out,
        "\n### double-factorization coefficient precision\n\n`{}`: {} keep bits and {} compact root rows. Root-row to original branch labels: `{:?}`. Conditional eigenvalue counts (one-body, then all original factors): `{:?}`. Root-weight error `{:.6e}` Ha + conditional-spectrum error `{:.6e}` Ha = **`{:.6e}` Ha**. {}\n\n{}\n",
        p.method,
        p.coefficient_bits,
        p.root_labels.len(),
        p.root_labels,
        p.conditional_eigenvalues,
        p.root_bound,
        p.conditional_bound,
        p.bound,
        accounting,
        p.convention
    );
    if p.bound > precision {
        out.push_str("\nThis coefficient bound exceeds the requested QPE precision; additional phase-estimation steps cannot reduce it.\n");
    }
}

fn render_df_operator_bound(out: &mut String, e: &crate::schema::result::EncodingInfo) {
    let Some(b) = &e.df_operator_bound else {
        return;
    };
    let _ = writeln!(
        out,
        "\n### Enclosed finite-table/integer-angle DF operator\n\n`{}` using `{}`: {} orbitals, {} original / {} retained factors, {} retained columns, C41 threshold `{:.6e}` Ha, keep/angle bits {}/{} and actual lambda `{:.6e}` Ha. Scalar / one-body / two-body discrepancy bounds: `{:.6e}` / `{:.6e}` / `{:.6e}` Ha; outward norm bound `{:.6e}` Ha. Actual restored total `{:.6e}` Ha is compared with separate core `{:.6e}` and nuclear `{:.6e}` constants.\n\nOutward-composed AO/active/DF correction about the finite DF ground energy: `[-{:.6e}, +{:.6e}]` Ha.\n\n{}\n",
        b.method,
        b.native_method,
        b.orbitals,
        b.factors,
        b.retained_factors,
        b.eigenvectors,
        b.threshold_ha,
        b.coefficient_bits,
        b.rotation_bits,
        b.lambda_ha,
        b.scalar_upper_ha,
        b.one_body_upper_ha,
        b.two_body_upper_ha,
        b.operator_norm_upper_ha,
        b.restored_total_ha,
        b.reference_scalar_ha,
        b.common_scalar_ha,
        b.combined_minus_ha,
        b.combined_plus_ha,
        b.model
    );
}

fn render_thc_operator_bound(out: &mut String, e: &crate::schema::result::EncodingInfo) {
    let Some(b) = &e.thc_operator_bound else {
        return;
    };
    let _ = writeln!(
        out,
        "\n### Enclosed finite-table/integer-angle THC operator\n\n`{}` using `{}`: {} orbitals, {} original factors, {} selected leaves; keep/angle widths {}/{} and lambda `{:.6e}` Ha. Scalar / one-body / two-body bounds `{:.6e}` / `{:.6e}` / `{:.6e}` Ha; outward norm `{:.6e}` Ha. Actual restored total `{:.6e}` Ha uses separate core `{:.6e}` and nuclear `{:.6e}`.\n\nOutward-composed AO/active/THC correction about the finite THC ground energy: `[-{:.6e}, +{:.6e}]` Ha.\n\nThe legacy fit replacement diagnostic is included in this operator bound, not added again.\n\n{}\n",
        b.method,
        b.native_method,
        b.orbitals,
        b.factors,
        b.leaves,
        b.coefficient_bits,
        b.rotation_bits,
        b.lambda_ha,
        b.scalar_upper_ha,
        b.one_body_upper_ha,
        b.two_body_upper_ha,
        b.operator_norm_upper_ha,
        b.restored_total_ha,
        b.reference_scalar_ha,
        b.common_scalar_ha,
        b.combined_minus_ha,
        b.combined_plus_ha,
        b.model
    );
    if e.thc_preparation
        .as_ref()
        .is_some_and(|p| p.enclosure.is_some())
    {
        out.push_str("\nThis is the unchanged pre-preparation reference. The enclosed THC/preparation total replaces its budget term; do not add both.\n");
    }
}

fn render_thc_allocation(out: &mut String, e: &crate::schema::result::EncodingInfo) {
    use crate::schema::thc_allocation::Report;
    let Some(a) = &e.thc_allocation else { return };
    if let Report::Enclosed { history } = a {
        let count: usize = history.ranks.iter().map(|r| r.candidates.len()).sum();
        let _ = writeln!(
            out,
            "\n### Enclosed THC allocation\n\nTarget `{:.6e}` Ha; `{}` fit(s), `{count}` complete width candidates. Outward AO/active prior `{:.6e}` Ha.\n",
            history.settings.algorithm_target_ha.as_hartree(),
            history.ranks.len(),
            history.prior_bound_ha
        );
        if let Some((rank, c)) = a.enclosed_selected() {
            let _ = writeln!(
                out,
                "Selected rank `{}`, coefficient/orbital/preparation bits `{:?}`, downward-rounded QPE `{:.6e}` Ha. One total THC/preparation discrepancy `{:.6e}` Ha gives outward non-QPE allowance `{:.6e}` Ha. Fitting and legacy representation bounds are not added again. Logical and physical/factory counts describe this selected candidate.\n",
                rank.rank,
                c.bits,
                c.qpe_precision.unwrap_or(f64::NAN),
                c.operator_norm_upper_ha,
                c.non_qpe_bound
            );
        } else {
            out.push_str("No feasible representable candidate. The THC row retains an unallocated reference estimate; the requested allowance is not met.\n\n");
        }
        let _ = writeln!(
            out,
            "{}\n\nComplete histories are retained in the result document. Resource-level QPE and other encodings remain references. Directional report corrections can use a different outward addition order; allocation uses the recorded prior-plus-total non-QPE bound.\n",
            history.model
        );
        return;
    }
    let (target, ranks, candidates) = match a {
        Report::Fixed { history } => (history.settings.target, 1, history.candidates.len()),
        Report::Family { history } => (
            history.settings.target,
            history.ranks.len(),
            history
                .ranks
                .iter()
                .map(|r| r.allocation.candidates.len())
                .sum(),
        ),
        Report::Enclosed { .. } => unreachable!("rendered above"),
    };
    let _ = writeln!(
        out,
        "\n### THC algorithmic allocation\n\nTarget `{target:.6e}` Ha; `{ranks}` fit(s), `{candidates}` complete width candidates. This is not a complete chemical- or circuit-accuracy certificate.\n"
    );
    if let Some((info, c)) = a.selected() {
        let _ = writeln!(
            out,
            "Selected rank `{}`, coefficient/orbital/preparation bits `{:?}`, QPE `{:.6e}` Ha. Fixed allowance `{:.6e}` Ha plus separate coefficient `{:.6e}`, orbital `{:.6e}` and preparation `{:.6e}` bounds give `{:.6e}` Ha before QPE. Logical and physical/factory counts describe this selected candidate.\n",
            info.rank,
            c.bits,
            c.qpe_precision.unwrap_or(f64::NAN),
            info.settings.fixed_bound,
            c.coefficient_bound,
            c.rotation_bound,
            c.preparation_bound,
            c.non_qpe_bound
        );
    } else {
        out.push_str("No feasible representable candidate. The THC row retains an unallocated reference estimate; the requested allowance is not met.\n\n");
    }
    out.push_str("Complete histories are retained in the result document. Resource-level QPE and other encodings remain references. Retained SCF providers are not refitted. Active/source/physical errors, synthesis/catalyst creation and roundoff enclosure remain excluded. Cache reuse requires complete native recomputation.\n\n");
}

fn render_sf_allocation(out: &mut String, e: &crate::schema::result::EncodingInfo) {
    if let Some(a) = &e.sf_enclosed_allocation {
        let _ = writeln!(
            out,
            "\n### Enclosed SF allocation\n\n`{}` evaluated {} original-source prefix/width candidates. Target `{:.6e}` Ha; outward AO/active prior `{:.6e}` Ha.\n",
            a.method,
            a.candidates.len(),
            a.target_ha,
            a.prior_bound_ha
        );
        if let Some(c) = a.selected.and_then(|i| a.candidates.get(i)) {
            let _ = writeln!(
                out,
                "Selected rank `{}`, coefficient bits `{}`, remaining QPE `{:.6e}` Ha. One source-to-operator discrepancy `{:.6e}` Ha includes truncation, coefficients, normal ordering and restoration once. Costs describe this selected candidate.\n",
                c.rank,
                c.coefficient_bits,
                c.qpe_precision_ha.unwrap_or(f64::NAN),
                c.operator_norm_upper_ha
            );
            if let Some(p) = &c.uniform_preparation {
                let _ = writeln!(
                    out,
                    "Selected root/conditional preparation bits `{}/{}` add one enclosed uniform-only term `{:.6e}` Ha before QPE. Total SF/preparation discrepancy `{:.6e}` Ha.\n",
                    p.root.angle_bits,
                    p.conditional.angle_bits,
                    p.operator_norm_upper_ha,
                    p.total_operator_upper_ha
                );
            }
        } else {
            out.push_str("No feasible representable candidate. The SF row retains an unallocated reference estimate; the allowance is not met.\n\n");
        }
        let _ = writeln!(out, "{}\n", a.model);
        return;
    }
    let Some(a) = &e.allocation else { return };
    let _ = writeln!(
        out,
        "\n### SF joint algorithmic allocation\n\n`{}` evaluated `{}` rank/width pairs: ranks `{}`–`{}`, coefficient bits `{}`–`{}`. Algorithmic allowance `{:.6e}` Ha; inherited bounded factorization `{:.6e}` Ha. This is not a complete chemical- or circuit-accuracy certificate.\n",
        a.method,
        a.candidates.len(),
        a.min_rank,
        a.max_rank,
        a.min_bits,
        a.max_bits,
        a.target,
        a.fixed_bound
    );
    if let Some(c) = a.selected.and_then(|i| a.candidates.get(i)) {
        let _ = writeln!(
            out,
            "Selected rank `{}`, coefficient bits `{}`, QPE precision `{:.6e}` Ha. Discarded factors `{:.6e}` Ha + fixed-T-prime one-body shift `{:.6e}` Ha + coefficient error `{:.6e}` Ha, together with inherited and any separately reported preparation terms, give `{:.6e}` Ha before QPE. The SF cost, factory and restoration records describe this selected candidate.\n",
            c.rank,
            c.coefficient_bits,
            c.qpe_precision.unwrap_or(f64::NAN),
            c.discarded_bound,
            c.one_body_bound,
            c.coefficient_bound,
            c.non_qpe_bound
        );
        if let Some(p) = c.uniform_preparation {
            let _ = writeln!(
                out,
                "Selected preparation bits: root `{}`, conditional `{}`; uniform-only error `{:.6e}` Ha is included before allocating QPE.\n",
                p.root_bits, p.conditional_bits, p.bound
            );
        }
    } else {
        out.push_str("No feasible representable candidate was selected. The SF row retains the unallocated reference estimate; the requested allowance is not reported as met.\n\n");
    }
    out.push_str("The resource-level QPE precision and other encodings remain reference estimates. Complete candidate records are retained in the result document.\n\n");
    if let Some(w) = a.uniform_preparation {
        let _ = writeln!(
            out,
            "Preparation search: root bits `{}`–`{}`, conditional bits `{}`–`{}`. Every declared rank/coefficient/root/conditional combination was evaluated.\n",
            w.min_root_bits, w.max_root_bits, w.min_conditional_bits, w.max_conditional_bits
        );
    }
    let _ = writeln!(out, "{}\n", a.convention);
}

fn render_spectral_roots(out: &mut String, block: &crate::schema::spectral::SpectralRootsInfo) {
    let _ = writeln!(
        out,
        "\n### Native spectral roots\n\nMethod `{}`; measured orthogonality error `{:.6e}`; `{}` coordinate completions. Root indices describe energy order, not spin or spectroscopic assignments.\n\n| root | electronic (Ha) | total (Ha) | residual (Ha) |\n|---:|---:|---:|---:|",
        block.method, block.orthogonality_error, block.coordinate_completions
    );
    for (i, root) in block.states.iter().enumerate() {
        let _ = writeln!(
            out,
            "| `{}` | `{:.12}` | `{:.12}` | `{:.6e}` |",
            i, root.electronic_energy_ha, root.total_energy_ha, root.residual_norm_ha
        );
    }
    out.push('\n');
}

fn render_retained_active_source(
    out: &mut String,
    input: &crate::schema::active_bound::RetainedInput,
) {
    let r = &input.source_residual;
    let _ = writeln!(
        out,
        "\nRetained-provider source `{}`: {} reconstructed AO factors, {} actual active factors; full selected-frame hash `{}`. Native composition `{}`; original AO source `{}` with screening `{:.6e}`.\n\nMaximum AO residual <= `{:.6e}` Ha; weighted residual <= `{:.6e}` Ha; prior operator norm <= `{:.6e}` Ha. Outward original-AO-to-actual-active ground correction: `[-{:.12e}, +{:.12e}]` Ha. No provider refit or Cholesky-threshold inference; classical calculation unchanged. Later encoding, circuit, QPE and physical accuracy are not certified; ordinary budget summation is not an enclosure.\n",
        input.provider,
        input.source_factors,
        input.actual_factors,
        input.full_frame_hash,
        input.native_method,
        r.source,
        r.screening_threshold,
        r.maximum_residual_upper_ha,
        r.weighted_residual_upper_ha,
        r.operator_norm_upper_ha,
        r.combined_minus_ha,
        r.combined_plus_ha
    );
}

fn render_resource_diagnostics(out: &mut String, r: &ResourceInfo) {
    let _ = writeln!(out, "\n{}\n", r.model);
    if let Some(b) = r.active_space.as_ref().and_then(|a| a.bound.as_ref()) {
        if let Some(input) = &b.retained_input {
            render_retained_active_source(out, input);
        }
        if let Some(input) = &b.factor_input {
            let _ = writeln!(
                out,
                "\nFactor-input reference: {} AO factors; actual final post-recompression operator: {} factors; Cholesky threshold `{:.6e}`. Active recompression is included only in the enclosed mismatch.\n",
                input.source_factors, input.actual_factors, input.cholesky_threshold
            );
            if let Some(source) = &input.source_residual {
                let _ = writeln!(
                    out,
                    "\nActual AO source `{}` (screening `{:.6e}`), residual method `{}`. Maximum AO residual <= `{:.6e}` Ha; weighted residual <= `{:.6e}` Ha; prior operator norm <= `{:.6e}` Ha.\n\nOutward-composed AO-source-to-actual-active ground correction: `[-{:.12e}, +{:.12e}]` Ha. This combines only the prior AO residual and active comparison, not QPE, circuits or physical input errors. Ordinary aggregate budget summation is not an enclosure certificate.\n",
                    source.source,
                    source.screening_threshold,
                    source.method,
                    source.maximum_residual_upper_ha,
                    source.weighted_residual_upper_ha,
                    source.operator_norm_upper_ha,
                    source.combined_minus_ha,
                    source.combined_plus_ha
                );
            }
        }
        if let Some(construction) = &b.operator_construction {
            let _ = writeln!(
                out,
                "\nExplicit resource-operator construction `{construction}`: one point per enclosed Hermitian symmetry orbit; classical SCF operator unchanged.\n"
            );
        }
        let _ = writeln!(
            out,
            "\n### Enclosed active-space finite-model bound\n\nMethod `{}`; {} AO functions, {} full orbitals; full alpha/beta sector ({}, {}), dimension {} -> {}.\n\nCore {:?}; active {:?}. First selected determinant trial upper `{:.12e}` Ha; excluded lower `{:?}` Ha; coupling upper `{:.12e}` Ha.\n\nRestriction loss L <= `{:.12e}` Ha; actual-operator mismatch delta <= `{:.12e}` Ha; electronic scalar `{:.12e}` Ha. Correction about the actual active ground energy: `[-{:.12e}, +{:.12e}]` Ha.\n\n{}\n",
            b.method,
            b.ao_functions,
            b.full_orbitals,
            b.alpha_electrons,
            b.beta_electrons,
            b.full_dimension,
            b.selected_dimension,
            b.core,
            b.active,
            b.trial_upper_ha,
            b.complement_lower_ha,
            b.coupling_upper_ha,
            b.restriction_loss_upper_ha,
            b.operator_mismatch_upper_ha,
            b.active_scalar_ha,
            b.minus_ha,
            b.plus_ha,
            b.model
        );
    }
    if let Some(c) = r.active_space.as_ref().and_then(|a| a.correction.as_ref()) {
        let _ = writeln!(
            out,
            "\n### Selected-space correlated diagnostic\n\nMethod `{}`; `{}` full spatial orbitals; `{}` active alpha and `{}` active beta electrons.\n\nReference `{:.12}` Ha; correction `{:.12}` Ha; diagnostic total `{:.12}` Ha.\n\nProjected reference residual `{:.6e}` Ha; `{}` nonzero perturbers.\n\n{}\n",
            c.method,
            c.full_orbitals,
            c.alpha_electrons,
            c.beta_electrons,
            c.reference_energy_ha,
            c.correction_energy_ha,
            c.total_energy_ha,
            c.reference_residual_norm_ha,
            c.perturber_count,
            c.model
        );
        if let Some(gap) = c.minimum_gap_ha {
            let _ = writeln!(out, "Minimum contracted gap `{gap:.6e}` Ha.\n");
        }
        let _ = writeln!(
            out,
            "Input representation `{:?}`; reference-inactive slots `{:?}`; selected active slots `{:?}`. The electronic diagnostic uses the full selected provider before core folding and any later active-factor recompression or encoding replacement. Nuclear energy is not included in these diagnostic totals.\n",
            c.input, c.core, c.active
        );
    }
    if let Some(spectral) = &r.spectral {
        render_spectral(out, spectral);
    }
    if let Some(sparsity) = &r.sparsity {
        render_sparsity(out, sparsity);
    }
    if let Some(shift) = &r.symmetry_shift {
        render_symmetry_shift(out, shift);
    }
}

fn render_symmetry_shift(out: &mut String, s: &crate::schema::symmetry_shift::SymmetryShiftInfo) {
    let _ = writeln!(
        out,
        "\n### Particle-number symmetry shift\n\nShift `{}` for `{}` electrons, minimising the \
         `{}` coefficient norm: `a1 = {:.10}` Ha, `a2 = {:.10}` Ha. One-norm `{:.6}` Ha before \
         and `{:.6}` Ha after; add `{:.10}` Ha to an eigenvalue of the shifted Hamiltonian in \
         that sector to recover the unshifted one.\n",
        s.kind,
        s.electrons,
        s.norm,
        s.linear_ha,
        s.quadratic_ha,
        s.lambda_before,
        s.lambda_after,
        s.energy_offset_ha
    );
    if !s.encodings.is_empty() {
        out.push_str(
            "| encoding | λ before (Ha) | λ after (Ha) | factors shifted | constant κ (Ha) | passes | descent stopped |\n|---|---:|---:|---:|---:|---:|---|\n",
        );
        for e in &s.encodings {
            let _ = writeln!(
                out,
                "| `{}` | `{:.6}` | `{:.6}` | `{}` | `{:.10}` | `{}` | {} |",
                e.encoding,
                e.lambda_before,
                e.lambda_after,
                e.factors_shifted,
                e.energy_offset_ha,
                e.sweeps,
                if e.converged { "yes" } else { "no" }
            );
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{}\n", s.statement);
}

fn render_sparsity(out: &mut String, s: &crate::schema::sparsity::SparsityInfo) {
    let _ = writeln!(
        out,
        "\n### Native Hamiltonian sparsity\n\nMethod `{}`; source `{}`; `{}` spatial orbitals.\n\n{}\n\nOrdered coefficients: `{}` of `{}` one-body and `{}` of `{}` two-body entries are nonzero.\n\n| threshold (Ha) | one-body kept | two-body kept | discarded monomial L1 (Ha) |\n|---:|---:|---:|---:|",
        s.method,
        s.source,
        s.orbitals,
        s.model,
        s.one_body.nonzero,
        s.one_body.entries,
        s.two_body.nonzero,
        s.two_body.entries
    );
    for ((h, g), weight) in s
        .one_body
        .cuts
        .iter()
        .zip(&s.two_body.cuts)
        .zip(&s.discarded_monomial_l1_ha)
    {
        let _ = writeln!(
            out,
            "| `{:.6e}` | `{}` | `{}` | `{:.6e}` |",
            h.threshold_ha, h.kept, g.kept, weight
        );
    }
    out.push('\n');
}

fn render_thc_fit(out: &mut String, fit: &crate::schema::result::ThcFitInfo) {
    let control =
        |value: Option<f64>| value.map_or_else(|| "not recorded".into(), |v| format!("{v:.6e}"));
    let _ = writeln!(
        out,
        "\n### Native THC fit\n\nAlgorithm `{}`, leaf rank M `{}`, stop `{}`, accepted steps `{}`. Relative {} residual `{:.6e}`, projected-gradient norm `{:.6e}`, metric eigenvalue ratio `{:.6e}`.\n\nRequested residual target `{}`, gradient tolerance `{}`, metric cutoff `{}`, iteration limit `{}`. Fixed-normal-ordered-h replacement bound `{:.6e}` Ha. Local stationarity or an iteration/line-search limit is not residual success or chemical accuracy. Full accepted-loss history is retained in JSON.\n",
        fit.method,
        fit.rank_search
            .as_ref()
            .map_or(fit.settings.rank, |s| s.selected_rank),
        fit.stop,
        fit.accepted_steps,
        if fit.settings.objective == Some(crate::schema::job::ThcObjective::Integrals) {
            "integral"
        } else {
            "factor"
        },
        fit.relative_residual,
        fit.gradient_norm,
        fit.metric_ratio,
        control(fit.settings.residual_target),
        control(fit.settings.gradient_tolerance),
        control(fit.settings.metric_cutoff),
        fit.settings
            .max_iterations
            .map_or_else(|| "not recorded".into(), |n| n.to_string()),
        fit.replacement_error.magnitude()
    );
    if let Some(residual) = fit.factor_relative_residual {
        let _ = writeln!(
            out,
            "The separate relative factor residual is `{residual:.6e}`; the optimized integral residual and this factor diagnostic are distinct quantities.\n"
        );
    }
    if let Some(search) = &fit.rank_search {
        let _ = writeln!(
            out,
            "#### THC rank search\n\nAlgorithm `{}`, searched from `{}` to at most `{}` leaves; selected `{}`. THC-only replacement allowance `{:.6e}` Ha: **{}**. This is a fixed-one-body replacement decision, not a complete chemical-error budget or a globally minimal-rank certificate.\n\n| Rank | Local stop | Accepted steps | Relative objective residual | Replacement bound (Ha) |\n|---|---|---|---|---|",
            search.method,
            search.min_rank,
            search.max_rank,
            search.selected_rank,
            search.replacement_target_ha,
            if search.met { "met" } else { "not met" }
        );
        for candidate in &search.candidates {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.6e} | {:.6e} |",
                candidate.rank,
                candidate.stop,
                candidate.accepted_steps,
                candidate.relative_residual,
                candidate.replacement_bound_ha
            );
        }
        out.push('\n');
    }
}

fn render_factory_optimization(
    out: &mut String,
    encoding: &str,
    factory: &crate::schema::factory_optimization::Info,
) {
    use crate::schema::factory_optimization::Outcome;
    let _ = writeln!(
        out,
        "\n### {encoding}: optimized magic-state factory scenario\n"
    );
    let _ = writeln!(
        out,
        "Method: `{}`. Objective: `{:?}`. {} declared candidates; {} Pareto representatives.\n",
        factory.method,
        factory.controls.objective,
        factory.candidates.len(),
        factory.frontier.len()
    );
    if let Some((index, row)) = factory
        .selected
        .and_then(|i| factory.candidates.get(i).map(|r| (i, r)))
        && let Outcome::Feasible { resources } = &row.outcome
    {
        let _ = writeln!(
            out,
            "Selected candidate {index}: {} factories, level {}, distance {}; {} physical qubits; upper expected runtime {:.6e} s.\n",
            row.factories,
            row.level,
            row.distance,
            resources.total_qubits,
            resources.expected_seconds.upper
        );
    } else {
        out.push_str("No feasible factory candidate in the declared family and caps.\n\n");
    }
    let _ = writeln!(
        out,
        "{}\nComplete controls, outcomes, profiles and frontier indices are retained in the structured result.\n",
        factory.convention
    );
}

fn render_parallel_factory(
    out: &mut String,
    encoding: &str,
    factory: &crate::schema::parallel_factory::Info,
) {
    use crate::schema::parallel_factory::Estimate;
    let _ = writeln!(
        out,
        "\n### {encoding} parallel magic-state factory scenario\n"
    );
    let _ = writeln!(
        out,
        "Requested independent factories: `{}`. Separate from the unchanged serial scenario.\n",
        factory.controls.factories
    );
    match &factory.estimate {
        Estimate::Estimated {
            resources: r,
            model,
        } => {
            let _ = writeln!(
                out,
                "Active factories `{}`, levels `{}`, distance `{}`; physical qubits `{}`. Expected runtime bounds `[{:.3e}, {:.3e}]` s, including preparation `[{:.3e}, {:.3e}]` s. These are expectations, not runtime deadlines or confidence intervals.\n\nReserved tiles: data `{}`, factory `{}`, storage `{}`. Expected code cycles `[{:.3e}, {:.3e}]`; raw states `{:.3e}`. Modeled failure upper estimate `{:.3e}` against target `{:.3e}`; not a hardware certificate or an energy-error term.\n\n{model}\n",
                r.factories,
                r.levels,
                r.distance,
                r.total_qubits,
                r.expected_seconds.lower,
                r.expected_seconds.upper,
                r.expected_factory_seconds.lower,
                r.expected_factory_seconds.upper,
                r.data_tiles,
                r.factory_tiles,
                r.buffer_tiles,
                r.expected_code_cycles.lower,
                r.expected_code_cycles.upper,
                r.expected_raw_states,
                r.total_failure_upper_estimate,
                r.target_failure
            );
        }
        Estimate::Unavailable { reason, model } => {
            let _ = writeln!(
                out,
                "Parallel factory scenario unavailable: {reason}\n\n{model}\n"
            );
        }
    }
}

fn render_factory(out: &mut String, encoding: &str, factory: &crate::schema::result::FactoryInfo) {
    use crate::schema::result::FactoryInfo;
    let _ = writeln!(out, "\n### {encoding} magic-state factory scenario\n");
    match factory {
        FactoryInfo::Estimated {
            resources: r,
            model,
        } => {
            let _ = writeln!(
                out,
                "Heuristic serial scenario: `{}` distillation levels, distance `{}`, `{}` T states. \
                **`{}` physical qubits** (data `{}`, factory `{}`, storage `{}`); \
                **expected runtime `{:.3e}` s**, including `{:.3e}` s of factory preparation. \
                This is not a runtime deadline or a compiled layout.\n",
                r.levels,
                r.distance,
                r.t_states,
                r.total_qubits,
                r.data_qubits,
                r.factory_qubits,
                r.buffer_qubits,
                r.expected_seconds,
                r.expected_factory_seconds
            );
            let _ = writeln!(
                out,
                "Modeled failure `{:.3e}` = ideal magic-state `{:.3e}` + tile-cycle faults `{:.3e}` \
                (target `{:.3e}`). This is a heuristic probability, not a hardware guarantee or an energy uncertainty.\n\n{}\n",
                r.total_failure_estimate,
                r.magic_state_failure_estimate,
                r.logical_failure_estimate,
                r.target_failure,
                model
            );
        }
        FactoryInfo::Unavailable { reason, model } => {
            let _ = writeln!(out, "Factory scenario unavailable: {reason}.\n\n{model}\n");
        }
        FactoryInfo::Cultivated {
            resources: r,
            model,
        } => {
            let _ = writeln!(
                out,
                "Magic-state cultivation from a printed table row: noise `{:e}`, fault distance \
                `{}` escaped into distance `{}`, `{}` T states at `{:.1e}` error each, discard \
                rate `{}`, **`{:.3e}` expected attempts** (`{:.3}` per kept state). Modeled \
                failure `{:.3e}` (target `{:.3e}`). No physical qubits or time are reported for \
                cultivation.\n\n{}\n",
                r.noise,
                r.fault_distance,
                r.final_distance,
                r.t_states,
                r.t_state_error,
                r.discard_rate,
                r.expected_attempts,
                r.attempts_per_state,
                r.magic_state_failure,
                r.target_failure,
                model
            );
        }
    }
}

fn render_encoding_budget(out: &mut String, encoding: &str, budget: &Budget) {
    let _ = writeln!(out, "\n### {encoding} energy budget\n");
    out.push_str(
        "This budget belongs to this encoding, not the classical energy or the other encoding.\n\n",
    );
    out.push_str("| term | − Eh | + Eh | basis | source |\n|---|---:|---:|---|---|\n");
    for term in &budget.terms {
        let _ = writeln!(
            out,
            "| {:?} | `{:.6e}` | `{:.6e}` | {} | {} |",
            term.kind,
            term.minus,
            term.plus,
            term.basis.tag(),
            term.source
                .as_deref()
                .unwrap_or("unspecified")
                .replace('|', "\\|")
        );
    }
    let _ = writeln!(out, "\nCombined by `{:?}`.\n", budget.combination);
    if !budget.omitted.is_empty() {
        let _ = writeln!(
            out,
            "Overall encoding-energy uncertainty: **not estimated**. Unestimated contributions: {}.\n",
            budget.omitted.join("; ")
        );
    }
}

fn render_dynamics(out: &mut String, d: &DynamicsInfo) {
    out.push_str("## Dynamics\n\n");
    let _ = writeln!(
        out,
        "`exp(-iHt)` for `t = {:.4}` a.u. (`{:.4}` fs) on `{}` qubits, `{}` Pauli terms: \
         **{} steps** of the {}-order product formula guarantee an operator-norm error of \
         `{:.1e}` (a bound). First order would need `{}`, second `{}`; `{}` exponentials in all.",
        d.time_au,
        d.time_fs,
        d.qubits,
        d.terms,
        d.steps,
        d.order,
        d.error,
        d.steps_first_order,
        d.steps_second_order,
        d.exponentials
    );
    out.push('\n');
    out.push_str("| sum | value |\n|---|---:|\n");
    let _ = writeln!(
        out,
        "| S₁ = Σ‖[H_γ,H_γ']‖ | `{:.4e}` |",
        d.commutator_sum_first
    );
    let _ = writeln!(
        out,
        "| S₂ (nested, bound) | `{:.4e}` |",
        d.commutator_sum_second
    );
    let _ = writeln!(out, "| Σ\\|c\\| | `{:.4e}` |", d.one_norm);
    out.push('\n');
    let _ = writeln!(out, "{}\n", d.model);
}

/// The coupled-cluster energies, as rows of the result table: what `E(corr)`
/// above them is the sum of.
fn render_coupled_cluster_rows(out: &mut String, result: &CalcResult) {
    let Some(cc) = &result.coupled_cluster else {
        return;
    };
    if let Some(mp2) = cc.mp2_correlation {
        let _ = writeln!(out, "| E(MP2 corr) | `{mp2:.10}` | Eh | |");
    }
    let _ = writeln!(
        out,
        "| E(CCSD corr) | `{:.10}` | Eh | |",
        cc.ccsd_correlation
    );
    if let Some(triples) = cc.triples_correction {
        let _ = writeln!(out, "| E(T) | `{triples:.10}` | Eh | |");
    }
    if let Some(block) = &cc.pno {
        pno::rows(out, block);
    }
    if let Some(fno) = &cc.frozen_natural {
        let _ = writeln!(
            out,
            "| ΔE(MP2, FNO) | `{:.10}` | Eh | full minus kept space; added, `heur` |",
            fno.correction
        );
    }
    if let Some(block) = &cc.focal_point {
        let _ = writeln!(
            out,
            "| E(MP2 corr, {}) | `{:.10}` | Eh | focal point, low level |",
            block.low_level_basis, block.mp2_correlation
        );
        let _ = writeln!(
            out,
            "| Δ({} − MP2, {}) | `{:.10}` | Eh | focal point, increment |",
            block.method, block.high_level_basis, block.increment
        );
    }
}

/// The frozen-natural-orbital paragraph of a coupled-cluster result.
fn render_frozen_natural(
    out: &mut String,
    fno: &crate::schema::result::CoupledClusterFrozenNatural,
) {
    let beta = match (fno.kept_beta, fno.virtuals_beta) {
        (Some(kept), Some(virtuals)) => format!(" (β: `{kept}` of `{virtuals}`)"),
        _ => String::new(),
    };
    let _ = writeln!(
        out,
        "Frozen natural orbitals: `{}` of `{}` virtuals kept{beta} at occupation ≥ `{:e}` \
         (`{:.2e}` discarded), semicanonicalised; the amplitudes above are in the kept space. \
         MP2 correlation `{:.10}` Eh in the full space and `{:.10}` Eh in the kept one; their \
         difference `{:+.10}` Eh is added to the coupled-cluster energy (uncorrected \
         `{:.10}` Eh). Budgeted truncation error `{:.2e}` Eh, basis `{}`: {}.\n",
        fno.kept,
        fno.virtuals,
        fno.threshold,
        fno.discarded_occupation,
        fno.mp2_full,
        fno.mp2_truncated,
        fno.correction,
        fno.uncorrected_correlation,
        fno.error_estimate,
        fno.error_basis.tag(),
        fno.error_label
    );
    if let Some(naf) = &fno.auxiliary {
        let _ = writeln!(
            out,
            "Natural auxiliary functions: `{}` of `{}` fitting functions kept at eigenvalue ≥ \
             `{:e}` Eh (largest dropped `{:.2e}` Eh). MP2 in the kept virtuals over every \
             function `{:.10}` Eh; the functions' part of the correction is `{:+.3e}` Eh and \
             of the budgeted error `{:.2e}` Eh.\n",
            naf.kept,
            naf.vectors,
            naf.threshold,
            naf.largest_discarded,
            naf.mp2_all_vectors,
            naf.correction,
            naf.error_estimate
        );
    }
}

/// The focal-point paragraph: the composite, piece by piece.
fn render_focal_point(out: &mut String, result: &CalcResult) {
    let Some(block) = result
        .coupled_cluster
        .as_ref()
        .and_then(|cc| cc.focal_point.as_ref())
    else {
        return;
    };
    let _ = writeln!(
        out,
        "Focal-point composite (basis `{}`): E(HF/{low}) `{:.10}` + E(MP2 corr/{low}{}) \
         `{:.10}` + [E({method} corr/{high}) `{:.10}` − E(MP2 corr/{high}) `{:.10}`] = \
         `{:.10}` Eh; the increment is `{:+.10}` Eh and {method}/{high} alone is `{:.10}` Eh. \
         {} Not estimated: {} MP2 part: run `{}`.\n",
        block.basis.tag(),
        block.reference_energy,
        if block.rungs > 1 {
            ", extrapolated"
        } else {
            ""
        },
        block.mp2_correlation,
        block.high_level_correlation,
        block.high_level_mp2_correlation,
        block.total,
        block.increment,
        block.high_level_total,
        block.statement,
        block.not_estimated,
        block.low_level_run_id,
        low = block.low_level_basis,
        high = block.high_level_basis,
        method = block.method,
    );
}

/// The open-shell paragraph of a coupled-cluster result: the reference, the
/// three spin figures with what each is, and `(T)` by spin case.
fn render_open_shell(out: &mut String, open: &crate::schema::result::CoupledClusterOpenShell) {
    let _ = writeln!(
        out,
        "Open shell, on a `{}` reference: {} α and {} β correlated occupied orbitals, {} α \
         and {} β virtuals (the counts above are the α ones). ⟨S²⟩ of the reference \
         determinant `{:.6}`; of a spin-pure state `{:.6}`; projected on the reference \
         from the coupled-cluster wavefunction `{:.6}` — {}\n",
        open.reference,
        open.active_occupied[0],
        open.active_occupied[1],
        open.virtuals[0],
        open.virtuals[1],
        open.s_squared_reference,
        open.s_squared_exact,
        open.s_squared_projected,
        open.s_squared_projected_meaning
    );
    if !open.triples_by_spin_case.is_empty() {
        out.push_str("(T) by spin case:");
        for case in &open.triples_by_spin_case {
            let _ = write!(
                out,
                " {} `{:+.10}` Eh ({} triples);",
                case.spins, case.correction, case.triples
            );
        }
        if out.ends_with(';') {
            out.pop();
        }
        out.push_str(".\n\n");
    }
    if let Some(record) = &open.semicanonical {
        let _ = writeln!(
            out,
            "Semicanonical orbitals: the occupied and virtual blocks of each spin's Fock matrix \
             ({}) diagonalised; largest off-diagonal element before the rotation `{:.3e}` Eh, \
             largest occupied–virtual element left `{:.3e}` Eh. {}.\n",
            record.mean_field,
            record.off_diagonal_before,
            open.brillouin_violation,
            record.statement
        );
    }
}

/// The coupled-cluster paragraph: the space, the convergence, the `T₁`
/// diagnostic against its threshold, and the leading amplitudes.
fn render_coupled_cluster(out: &mut String, result: &CalcResult) {
    let Some(cc) = &result.coupled_cluster else {
        return;
    };
    let _ = writeln!(
        out,
        "Coupled cluster ({}): {} correlated occupied and {} virtual orbital{}, {} frozen core \
         orbital{}; amplitudes converged in {} iteration{} to a residual of `{:.2e}` Eh. The \
         reference determinant's energy recomputed from the orbitals differs from the SCF's by \
         `{:.1e}` Eh.\n",
        cc.method,
        cc.active_occupied,
        cc.virtuals,
        if cc.virtuals == 1 { "" } else { "s" },
        cc.frozen_core,
        if cc.frozen_core == 1 { "" } else { "s" },
        cc.iterations,
        if cc.iterations == 1 { "" } else { "s" },
        cc.residual_norm,
        cc.reference_energy_deviation
    );
    let _ = writeln!(
        out,
        "T1 diagnostic: `{:.4}` against a threshold of `{}` — {}.\n",
        cc.t1_diagnostic,
        cc.t1_threshold,
        if cc.suspect_reference() {
            "**above it: a single-reference treatment is suspect for this molecule**"
        } else {
            "below it"
        }
    );
    if !cc.largest_singles.is_empty() || !cc.largest_doubles.is_empty() {
        out.push_str("Largest amplitudes (zero-based orbitals in energy order):");
        for single in &cc.largest_singles {
            let _ = write!(
                out,
                " t({}→{}) `{:+.5}`;",
                single.occupied, single.virtual_orbital, single.amplitude
            );
        }
        for double in &cc.largest_doubles {
            let _ = write!(
                out,
                " t({},{}→{},{}) `{:+.5}`;",
                double.occupied[0],
                double.occupied[1],
                double.virtual_orbitals[0],
                double.virtual_orbitals[1],
                double.amplitude
            );
        }
        if out.ends_with(';') {
            out.pop();
        }
        out.push_str(".\n\n");
    }
    if let Some(open) = &cc.open_shell {
        render_open_shell(out, open);
    }
    if let Some(fno) = &cc.frozen_natural {
        render_frozen_natural(out, fno);
    }
    if let Some(block) = &cc.pno {
        pno::detail(out, cc, block);
    }
    if let Some(factors) = &cc.factorization {
        let made = match (factors.threshold, factors.auxiliary.as_deref()) {
            (Some(threshold), _) => format!(
                "a pivoted Cholesky decomposition at `{threshold:e}` Eh (largest remaining \
                 diagonal `{:.2e}` Eh)",
                factors.residual.unwrap_or(f64::NAN)
            ),
            (None, Some(auxiliary)) => format!(
                "density fitting over `{auxiliary}` ({} functions offered)",
                factors.auxiliary_offered.unwrap_or(0)
            ),
            (None, None) => factors.kind.clone(),
        };
        let _ = writeln!(
            out,
            "Factorised integrals: `{}` three-index vectors from {made}; neither the nbf⁴ array \
             nor the v⁴ block was formed. Mean field: {}. Budgeted factorisation error \
             `{:.2e}` Eh on the correlation energy, basis `{}`: {}.\n",
            factors.vectors,
            factors.mean_field,
            factors.error_estimate,
            factors.error_basis.tag(),
            factors.error_label
        );
    }
}

/// The model's display name: the job's lower-case spelling written the way
/// the literature writes it.
fn solvation_model_name(model: &str) -> &str {
    match model {
        "cpcm" => "C-PCM",
        "cosmo" => "COSMO",
        "smd" => "SMD",
        "sccs" => "SCCS",
        other => other,
    }
}

/// The environment's energies, as rows of the result table: the gas-phase
/// energy and the solvation free energy `E` is to be read against, and the
/// interaction with external charges `E` contains.
fn render_environment_rows(out: &mut String, result: &CalcResult) {
    if let Some(s) = &result.solvation {
        let _ = writeln!(out, "| E(gas phase) | `{:.10}` | Eh | |", s.energy_gas);
        let _ = writeln!(
            out,
            "| ΔG(solv, electrostatic) | `{:.10}` | Eh | |",
            s.free_energy_electrostatic
        );
        let _ = writeln!(
            out,
            "| E(reaction field) | `{:.10}` | Eh | |",
            s.reaction_field_energy
        );
        if let Some(smd) = &s.smd {
            let _ = writeln!(out, "| G(CDS) | `{:.10}` | Eh | |", smd.cds);
            let _ = writeln!(
                out,
                "| ΔG(solv) | `{:.10}` | Eh | |",
                smd.free_energy_solvation
            );
        }
        if let Some(c) = &s.corrected {
            let _ = writeln!(
                out,
                "| ΔG(solv, {}) | `{:.10}` | Eh | `[{:.8}, {:.8}]` ({:.0}%) |",
                if c.applied {
                    "corrected"
                } else {
                    "correction withheld"
                },
                c.value,
                c.lower,
                c.upper,
                100.0 * c.coverage
            );
        }
    }
    if let Some(d) = &result.dispersion {
        let _ = writeln!(
            out,
            "| E(dispersion, {}) | `{:.10}` | Eh | |",
            d.model, d.energy
        );
    }
    if let Some(e) = &result.embedding {
        let _ = writeln!(
            out,
            "| E(molecule–charges) | `{:.10}` | Eh | |",
            e.interaction
        );
    }
}

/// The implicit-solvent paragraph: the model and its dielectric constant,
/// which energy `E` is, the free energy in both units, the cavity, Gauss's
/// law, and what the model leaves out.
fn render_solvation(out: &mut String, result: &CalcResult) {
    let Some(s) = &result.solvation else {
        return;
    };
    let _ = writeln!(
        out,
        "Implicit solvent ({}, ε = {}, f(ε) = `{:.6}`): **E and E(scf) are the energy in \
         solvent**, reaction-field energy included. The electrostatic solvation free energy \
         `{:.8}` Eh (`{:.3}` kcal/mol) is that energy less the gas-phase one, converged in \
         the same job in {} iteration{} to a residual of `{:.2e}`; the reaction-field energy \
         alone is `{:.8}` Eh.\n",
        solvation_model_name(&s.model),
        s.dielectric,
        s.screening_factor,
        s.free_energy_electrostatic,
        s.free_energy_electrostatic / crate::units::HARTREE_PER_KCAL_MOL,
        s.gas_iterations,
        if s.gas_iterations == 1 { "" } else { "s" },
        s.gas_residual,
        s.reaction_field_energy
    );
    if let Some(sccs) = &s.sccs {
        let _ = writeln!(
            out,
            "SCCS continuum (preset `{}`, ρ = [{:e}, {:e}] a.u., γ = {} dyn/cm, β = {} GPa) on a \
             {}×{}×{} box of spacing {} Bohr: electrostatic `{:.8}`, cavitation `{:.8}`, \
             pressure–volume `{:.8}` Eh, all three in E; quantum surface `{:.4}` Bohr², volume \
             `{:.4}` Bohr³; polarisation charge `{:.6}` e for a solute of charge `{}` e; \
             Poisson estimate `{:.2e}` Eh. The box quadrature and the model form are not \
             estimated.\n",
            sccs.preset,
            sccs.rho_min,
            sccs.rho_max,
            sccs.surface_tension_dyn_cm,
            sccs.pressure_gpa,
            sccs.dims[0],
            sccs.dims[1],
            sccs.dims[2],
            sccs.spacing,
            sccs.electrostatic,
            sccs.cavitation,
            sccs.pressure_volume,
            sccs.surface,
            sccs.volume,
            sccs.polarisation_charge,
            sccs.solute_charge,
            sccs.poisson_error
        );
        return;
    }
    let _ = writeln!(
        out,
        "Cavity: van der Waals radii × {}, icosahedral frequency {}, {} surface element{}, \
         area `{:.4}` Bohr², volume `{:.4}` Bohr³. Surface charge `{:.6}` e against `{:.6}` e \
         from Gauss's law (defect `{:.2e}` e; no outlying-charge correction is applied).\n",
        s.radius_scale,
        s.frequency,
        s.surface_elements,
        if s.surface_elements == 1 { "" } else { "s" },
        s.cavity_area,
        s.cavity_volume,
        s.surface_charge,
        s.ideal_surface_charge,
        s.gauss_defect
    );
    let Some(smd) = &s.smd else {
        out.push_str(
            "Non-electrostatic solvation terms (cavitation, dispersion, repulsion) are excluded: \
             the model defines none, and this is not a solvation free energy comparable with \
             experiment without them.\n\n",
        );
        return;
    };
    let _ = writeln!(
        out,
        "SMD in {} ({} electrostatics): G(CDS) `{:.8}` Eh over a solvent-accessible area of \
         `{:.3}` Å², σ[M] = `{:.4}` cal mol⁻¹ Å⁻²; ΔG(solv) = ΔG(EP) + G(CDS) = `{:.8}` Eh \
         (`{:.3}` kcal/mol), 1 mol/L in both phases. G(CDS) is in no total above. {}.\n",
        smd.solvent,
        smd.electrostatics,
        smd.cds,
        smd.total_area,
        smd.molecular_surface_tension,
        smd.free_energy_solvation,
        smd.free_energy_solvation / crate::units::HARTREE_PER_KCAL_MOL,
        smd.deviation
    );
}

/// The dispersion paragraph: the model, its row, its parts and the data it
/// read.
fn render_dispersion(out: &mut String, result: &CalcResult) {
    let Some(d) = &result.dispersion else {
        return;
    };
    let _ = writeln!(
        out,
        "Dispersion ({}, row `{}`: s6 {}, s8 {}, a1 {}, a2 {} Bohr, s9 {}): **E includes** \
         `{:.10}` Eh (two-body `{:.10}`, three-body `{:.10}`); E(scf) does not.{}{}{}\n",
        d.model,
        d.parameters_label,
        d.parameters.s6,
        d.parameters.s8,
        d.parameters.a1,
        d.parameters.a2,
        d.parameters.s9,
        d.energy,
        d.two_body,
        d.three_body,
        if d.gradient_added {
            " Its gradient is in the gradient at every geometry."
        } else {
            ""
        },
        d.hessian
            .as_deref()
            .map_or_else(String::new, |h| format!(" Hessian: {h}.")),
        d.environment
            .as_deref()
            .map_or_else(String::new, |e| format!(" Environment: {e}."))
    );
}

/// How many charges the embedding paragraph tabulates before it points at
/// the canonical payload for the rest.
const EMBEDDING_ROWS: usize = 12;

/// The point-charge embedding paragraph: the interaction energy by origin,
/// what is excluded, and the molecule's potential, field and force at the
/// charges.
fn render_embedding(out: &mut String, result: &CalcResult) {
    let Some(e) = &result.embedding else {
        return;
    };
    let _ = writeln!(
        out,
        "Point-charge embedding ({} external charge{}, total `{:+.6}` e; contract `{}`): **E \
         and E(scf) include the molecule–charge interaction** `{:.10}` Eh — electrons \
         `{:.10}` Eh, nuclei `{:.10}` Eh. E(nuc) is the molecule's own nuclear repulsion. The \
         Coulomb energy of the external charges with one another is excluded.\n",
        e.charges,
        if e.charges == 1 { "" } else { "s" },
        e.total_charge,
        e.schema,
        e.interaction,
        e.electronic,
        e.nuclear
    );
    out.push_str(
        "| charge | potential / Eh e⁻¹ | field / Eh e⁻¹ Bohr⁻¹ | force on charge / Eh Bohr⁻¹ |\n\
         |---:|---:|---|---|\n",
    );
    let vector = |v: &[f64; 3]| format!("`{:+.8}` `{:+.8}` `{:+.8}`", v[0], v[1], v[2]);
    for (index, ((potential, field), force)) in e
        .potential
        .iter()
        .zip(&e.field)
        .zip(&e.forces_on_charges)
        .take(EMBEDDING_ROWS)
        .enumerate()
    {
        let _ = writeln!(
            out,
            "| {} | `{:+.8}` | {} | {} |",
            index + 1,
            potential,
            vector(field),
            vector(force)
        );
    }
    out.push('\n');
    if e.charges > EMBEDDING_ROWS {
        let _ = writeln!(
            out,
            "The first {EMBEDDING_ROWS} of {} charges are shown; every one is in the canonical \
             payload.\n",
            e.charges
        );
    }
}

/// The rows a method or an environment adds to the result table, below the
/// energies every job reports.
fn render_method_rows(out: &mut String, result: &CalcResult) {
    render_coupled_cluster_rows(out, result);
    if let Some(block) = &result.multireference {
        multireference::rows(out, block);
    }
    if let Some(block) = &result.excitations {
        excitations::rows(out, block);
    }
    if let Some(block) = &result.fragmentation {
        fragmentation::rows(out, block);
    }
    render_environment_rows(out, result);
}

/// The paragraphs a method or an environment adds below the result table.
fn render_method_detail(out: &mut String, result: &CalcResult) {
    render_coupled_cluster(out, result);
    render_focal_point(out, result);
    if let Some(block) = &result.multireference {
        multireference::detail(out, block);
    }
    if let Some(block) = &result.excitations {
        excitations::detail(out, block);
    }
    render_solvation(out, result);
    render_dispersion(out, result);
    render_embedding(out, result);
    if let Some(block) = &result.fragmentation {
        fragmentation::detail(out, block);
    }
    if let Some(block) = &result.plane_wave {
        plane_wave::detail(out, block);
    }
    if let Some(block) = &result.gaussian_bloch {
        gaussian_bloch::detail(out, block);
    }
}

/// The rows below **E** that say what the energy is made of: the SCF and
/// nuclear energies of a molecule, the decomposition of a plane-wave run, or
/// the statement that a point-charge sum has neither.
fn render_reference_rows(out: &mut String, result: &CalcResult) {
    if result.cell.is_none() {
        let _ = writeln!(out, "| E(scf) | `{:.10}` | Eh | |", result.energy.scf);
        let _ = writeln!(out, "| E(nuc) | `{:.10}` | Eh | |", result.energy.nuclear);
    } else if let Some(block) = &result.plane_wave {
        plane_wave::rows(out, block);
    } else if let Some(block) = &result.gaussian_bloch {
        gaussian_bloch::rows(out, block);
    } else {
        out.push_str("\nExplicit point-charge energy only; no electronic SCF or nuclear-repulsion energy is reported. Cell geometry, charge order, decomposition and Cartesian forces are in the canonical payload.\n");
    }
}

/// What a second-order result says beyond conventional MP2: the named
/// variant with its coefficients, and the itemised energy of a double hybrid.
fn render_second_order(out: &mut String, info: &crate::schema::result::CorrelationInfo) {
    if let Some(variant) = &info.variant {
        let strength = match (variant.kappa, variant.sigma) {
            (Some(kappa), _) => format!(", κ = `{kappa}` Eh⁻¹"),
            (None, Some(sigma)) => format!(", σ = `{sigma}` Eh⁻²"),
            (None, None) => String::new(),
        };
        let _ = writeln!(
            out,
            "Second-order variant: {} — `{}` × opposite-spin + `{}` × same-spin{strength}; the components above are before any coefficient.",
            variant.name, variant.opposite_spin_coefficient, variant.same_spin_coefficient
        );
        if let Some(conventional) = &variant.conventional {
            let _ = writeln!(
                out,
                "Conventional MP2 components of the same pair sum: same-spin `{:.8}` Eh, opposite-spin `{:.8}` Eh.",
                conventional.same_spin, conventional.opposite_spin
            );
        }
        let _ = writeln!(out, "Method error: {}.\n", variant.method_error);
    }
    if let Some(sum) = &info.double_hybrid {
        let _ = writeln!(
            out,
            "Double hybrid {}: Kohn–Sham step `{:.10}` Eh ({} exact exchange, {} semilocal correlation) + `{}` × E(OS) = `{:.10}` Eh + `{}` × E(SS) = `{:.10}` Eh{} = `{:.10}` Eh. No singles term; {} frozen core orbital{} in the perturbative step.\n\nConventions of the published parameters: {}\n",
            sum.functional,
            sum.scf,
            sum.exact_exchange,
            sum.semilocal_correlation,
            sum.opposite_spin_coefficient,
            sum.opposite_spin,
            sum.same_spin_coefficient,
            sum.same_spin,
            sum.dispersion.map_or_else(String::new, |energy| format!(
                " + dispersion `{energy:.10}` Eh"
            )),
            sum.total,
            sum.frozen_core,
            if sum.frozen_core == 1 { "" } else { "s" },
            sum.conventions
        );
    }
}

fn render_result(out: &mut String, result: &CalcResult) {
    let (_, plus) = result.unc.total();
    out.push_str("## Result\n\n");
    out.push_str("| quantity | value | unit | ± |\n|---|---:|---|---:|\n");
    if plus.is_finite() {
        let _ = writeln!(
            out,
            "| **E** | `{:.10}` | Eh | `{:.2e}` |",
            result.energy.total, plus
        );
    } else {
        let _ = writeln!(
            out,
            "| **E** | `{:.10}` | Eh | not estimated |",
            result.energy.total
        );
    }
    render_reference_rows(out, result);
    if let Some(corr) = result.energy.correlation {
        let _ = writeln!(out, "| E(corr) | `{corr:.10}` | Eh | |");
    }
    render_method_rows(out, result);
    out.push('\n');
    render_x2c_section(out, result);
    render_ecp(out, result);
    render_multipoles(out, result);
    render_bond_orders(out, result);
    render_polarizability(out, result);
    render_hyperpolarizability(out, result);
    if let Some(block) = &result.spectroscopy {
        spectroscopy::render(out, block);
    }
    render_esp(out, result);
    render_hirshfeld(out, result);
    render_hirshfeld_i(out, result);
    render_counterpoise(out, result);
    render_becke(out, result);
    render_bader(out, result);
    render_irreps(out, result);
    render_localized(out, result);
    if let Some(info) = &result.correlation {
        let _ = writeln!(
            out,
            "Correlation: {} frozen core orbital{}; same-spin `{:.8}` Eh, opposite-spin \
             `{:.8}` Eh; smallest orbital-energy denominator `{:.4}` Eh.\n",
            info.frozen_core,
            if info.frozen_core == 1 { "" } else { "s" },
            info.same_spin,
            info.opposite_spin,
            info.smallest_denominator
        );
        if let Some(fno) = &info.fno {
            let _ = writeln!(
                out,
                "Frozen natural orbitals: {} of {} virtuals kept (occupation ≥ `{:.1e}`, \
                 `{:.2e}` discarded); the full MP2 correlation is `{:.8}` Eh, the correction \
                 to it `{:.8}` Eh, exact.\n",
                fno.kept,
                fno.kept + fno.discarded,
                fno.threshold,
                fno.discarded_occupation,
                fno.full_correlation,
                fno.correction
            );
        }
        render_second_order(out, info);
    }
    research::molecular(out, result);
    render_method_detail(out, result);
    if let Some(fit) = &result.fitting {
        let _ = writeln!(
            out,
            "Two-electron integrals density-fitted over `{}` ({} of {} auxiliary \
             functions, {:.1}× smaller than the dense array); fitting error budgeted \
             at `{:.1e}` Eh as a heuristic.",
            fit.auxiliary, fit.retained, fit.offered, fit.compression, fit.error_estimate
        );
        if let Some(corr) = &fit.correlation {
            let _ = writeln!(
                out,
                "Correlation integrals fitted over `{}` ({} of {} auxiliary functions); \
                 fitting error budgeted at `{:.1e}` Eh as a heuristic.",
                corr.auxiliary, corr.retained, corr.offered, corr.error_estimate
            );
        }
        out.push('\n');
    }

    // The `±` earns the same visual weight as the number itself; burying it
    // would waste the entire error-budget investment. But a budget with no terms has
    // no `±` to state: the old banner rendered `**±-0.000 kcal/mol** — weakest
    // basis \`unknown\``, which reads as an extraordinarily confident answer
    // and means the opposite.
    if !result.unc.omitted.is_empty() {
        out.push_str("The error budget is incomplete; no total uncertainty is estimated.\n\n");
        return;
    }
    if result.unc.terms.is_empty() {
        out.push_str("No error budget was reported for this result.\n\n");
        return;
    }
    let kcal = Energy::hartree(plus).as_kcal_per_mol();
    let basis = result
        .unc
        .basis()
        .map_or("unknown", crate::schema::error_term::ConfidenceBasis::tag);
    let _ = writeln!(out, "**±{kcal:.3} kcal/mol** — weakest basis `{basis}`.\n");
}

fn render_ecp(out: &mut String, result: &CalcResult) {
    if let Some(ecp) = &result.ecp {
        let _ = writeln!(
            out,
            "### Paired scalar ECP\n\nEmbedded LANL2DZ pair (`{}`); data licence `{}`. Physical electrons: {}; removed core: {}; explicit valence alpha/beta: {}/{}. `E(nuc)` is effective-ion repulsion, not bare physical-Z repulsion.\n\nHamiltonian fingerprint: `{}`. Radial changes and stationary gradients are numerical diagnostics; physical accuracy and stability are not certified.\n",
            ecp.plan.identity.data_hash,
            ecp.plan.data_license,
            ecp.plan.physical_electrons,
            ecp.plan.removed_core_electrons,
            ecp.plan.alpha_electrons,
            ecp.plan.beta_electrons,
            ecp.hamiltonian_hash
        );
        if let Some(block) = &ecp.stability {
            scf_stability::render(out, "ecp", block);
        }
        if let Some(f) = &ecp.frequencies {
            render_ecp_frequencies(out, f);
        }
        if let (Some(plan), Some(r)) = (&ecp.plan.resource, &ecp.resource) {
            let _ = writeln!(
                out,
                "{} resource Hamiltonian (`{}`): {}. Bare kinetic plus ECP attraction and Coulomb interaction; no Fock/XC operator. Effective-ion constant `{:.12}` Ha; MO Cholesky rank `{}` and reconstruction residual `{:.3e}`. Frame `{}`; operator `{}`; factors `{}`. Physical/circuit omissions preclude a precision-dominance claim.\n",
                if r.active.is_some() {
                    "Active-valence"
                } else {
                    "Full-valence"
                },
                plan.convention,
                plan.frame,
                r.ion_repulsion_hartree,
                r.rank,
                r.reconstruction_residual,
                r.frame_hash,
                r.operator_hash,
                r.factors_hash
            );
            let _ = writeln!(
                out,
                "Hermitian factor projection: maximum entry change `{:.3e}` sqrt(Ha); raw factors `{}`. Original-minus-projected reconstruction is included in the factorization budget; no eigensolver tolerance relaxation.\n",
                r.factor_symmetry_change, r.raw_factors_hash
            );
            if let Some(a) = &r.active {
                render_ecp_active(out, a);
            }
            render_ecp_factor(out, r.active_factor_residual.as_ref());
        }
        if let (Some(plan), Some(ks)) = (&ecp.plan.ks, &ecp.ks) {
            let _ = writeln!(
                out,
                "Valence ECP-DFT (`{}`): functional `{}` (definition hash `{}`, exact exchange `{:.8}`). Restricted: `{}`; explicit virtual shift `{:.8}` Ha. Grid: `{:?}`, retained points `{}`. Raw valence electrons `{:.12}`; XC energy `{:.12}` Ha. Final equations are unshifted. No reconstructed core density or nonlinear core correction; grid/functional errors and transferability are unestimated.\n",
                plan.density_model,
                plan.functional,
                plan.functional_hash,
                plan.exact_exchange,
                plan.restricted,
                plan.level_shift,
                plan.grid,
                ks.grid_points,
                ks.integrated_electrons,
                ks.xc_energy
            );
            if let Some(g) = &ecp.gradient {
                let _ = writeln!(
                    out,
                    "Analytic valence KS gradient (`{}`): common-finest-mesh stationary reference with XC basis, moving-grid-point and Becke-weight response. Cartesian components are dE/dR in Ha/Bohr; forces have the opposite sign. No numerical-gradient fallback or force-accuracy certificate.\n",
                    g.convention
                );
            }
        }
        if let Some(d) = &ecp.dipole {
            let _ = writeln!(
                out,
                "Frozen-core ECP electric dipole (`{}`): `{:?}` e·Bohr, `{:?}` Debye; magnitude `{:.10}` Debye. Origin (Bohr, physical nuclear charge centre): `{:?}`. Density/metric valence electrons: `{:.12}`.\n",
                d.convention, d.au, d.debye, d.magnitude_debye, d.origin_bohr, d.electron_count
            );
        }
        if let Some(q) = &ecp.quadrupole {
            let _ = writeln!(
                out,
                "Frozen-core ECP electric quadrupole (`{}`): Buckingham Theta = (3 M - identity trace(M))/2. Tensor (e·Bohr²): `{:?}`; tensor (Debye·angstrom): `{:?}`. Origin (Bohr, physical nuclear charge centre): `{:?}`. Density/metric valence electrons: `{:.12}`.\n",
                q.convention, q.traceless_au, q.debye_angstrom, q.origin_bohr, q.electron_count
            );
        }
        render_ecp_moment_scope(out, ecp);
        if let Some(p) = &ecp.polarizability {
            render_ecp_polarizability(out, p);
        }
        if let Some(opt) = &ecp.optimization {
            render_ecp_optimization(out, opt);
        }
    }
}

/// The paired search and, when it was asked for, its harmonic verification.
fn render_ecp_optimization(out: &mut String, opt: &crate::schema::ecp::EcpOptimization) {
    let _ = writeln!(
        out,
        "Native Cartesian optimization `{}`: {} analytic energy/gradient evaluations (including rejected trials), {} accepted cycles, and an independent exact final-state replay. The ECP basis/Hamiltonian metadata describes the final geometry; the run ID describes the original request. Constrained convergence does not certify a minimum or electronic stability.\n",
        opt.convention,
        opt.evaluations.len(),
        opt.cycles.len()
    );
    if let Some(v) = &opt.verification {
        let _ = writeln!(
            out,
            "ECP full-space harmonic verification `{}`: minimum-compatible **{}**; full-force stationary **{}**, positive non-rigid curvature **{}**, reference agreement **{}**. Max/RMS force {:.6e}/{:.6e} Ha/Bohr; {} imaginary modes; independent energy/gradient differences {:.6e} Ha / {:.6e} Ha/Bohr.\n",
            v.convention,
            opt.minimum_verified,
            v.stationary,
            v.positive_vibrational_curvature,
            v.reference_consistent,
            v.max_force,
            v.rms_force,
            v.frequencies.harmonic.imaginary,
            v.energy_difference,
            v.gradient_difference
        );
        out.push_str("The full analytic valence Hessian and modes at the exact final geometry are in JSON. This is not constrained-surface curvature, electronic stability, finite-grid rotational invariance or a physical minimum certificate.\n\n");
    }
}

fn render_ecp_polarizability(out: &mut String, p: &crate::schema::ecp::EcpPolarizability) {
    let _ = writeln!(
        out,
        "Valence-model ECP static polarizability (`{}`, `{}`, {} reference): tensor (e²·Bohr²/Eh) `{:?}`; isotropic `{:.10}`, anisotropy `{:.10}`. Raw asymmetry `{:.3e}`; CG iterations `{:?}`, relative residual `{:.3e}` against `{:.1e}`; reference energy rebuilt to `{:.3e}` Ha. Position origin (Bohr, physical nuclear charge centre; the tensor does not depend on it): `{:?}`. The field acts on the explicit valence electrons only: the {} electrons the potentials replace do not respond, and no core polarization, core-polarization potential or effective property-operator correction is included. Not an all-electron or experimental polarizability; the energy budget does not bound this tensor and its physical accuracy is not certified.\n",
        p.convention,
        p.algorithm,
        p.reference,
        p.au,
        p.isotropic_au,
        p.anisotropy_au,
        p.asymmetry,
        p.iterations,
        p.relative_residual,
        p.tolerance,
        p.reference_energy_change,
        p.origin_bohr,
        p.replaced_core_electrons
    );
}

fn render_ecp_factor(
    out: &mut String,
    info: Option<&crate::schema::ecp::factor::EcpFactorResidual>,
) {
    if let Some(f) = info {
        let _ = writeln!(
            out,
            "Active-target factor residual (`{}`): maximum `{:.6e}` Ha; spatial one-norm `{:.6e}` Ha; operator norm `{:.6e}` Ha. Explicit outward source-to-factor correction `[-{:.6e}, +{:.6e}]` Ha about the factor-product lowest eigenvalue. {}\n",
            f.method,
            f.maximum_residual_upper_ha,
            f.weighted_residual_upper_ha,
            f.operator_norm_upper_ha,
            f.combined_minus_ha,
            f.combined_plus_ha,
            f.model
        );
    }
}

fn render_ecp_active(out: &mut String, a: &crate::schema::ecp::EcpActiveResource) {
    if let Some(source) = &a.ao_source_hash {
        let _ = writeln!(
            out,
            "Enclosed bare AO source `{source}` (distinct from rounded MO arrays).\n"
        );
    }
    let _ = writeln!(
        out,
        "Additional valence-core folding: core `{:?}`, active `{:?}`, occupation `{:?}`; electronic core `{:.12}` Ha (not the removed ECP core). Source operator `{}`; selected full frame `{}`. {}\n",
        a.core,
        a.selected,
        a.occupation,
        a.core_energy,
        a.source_operator_hash,
        a.selected_frame_hash,
        a.model
    );
}

fn render_ecp_frequencies(out: &mut String, f: &crate::schema::ecp::frequency::EcpFrequencies) {
    render_analytic_frequencies(out, &f.harmonic, "ecp.frequencies.harmonic");
    let _ = writeln!(
        out,
        "Physical atomic masses (u): `{:?}`. Frozen-core valence {}; no reconstructed core response{}. Mixed radial tolerance `{:.1e}` Ha/Bohr²; energy/gradient reconstruction changes `{:.3e}` Ha / `{:.3e}` Ha/Bohr. Complete value/first/mixed raw radial evidence for {} directions and {} pairs is retained in `ecp.frequencies`. These diagnostics do not certify frequency accuracy or stability.\n",
        f.harmonic.normal_modes.masses_u,
        f.harmonic
            .reference
            .strip_prefix("ECP-")
            .unwrap_or(&f.harmonic.reference),
        match (f.infrared.is_some(), f.thermochemistry.is_some()) {
            (false, false) => ", IR/Raman or thermochemical corrections",
            (true, false) => ", Raman or thermochemical corrections",
            (false, true) => " or IR/Raman",
            (true, true) => " or Raman",
        },
        f.mixed_tolerance,
        f.energy_consistency_change,
        f.gradient_consistency_change,
        f.directional_refinement.len(),
        f.mixed_refinement.len()
    );
    if f.infrared.is_some() {
        out.push_str("Effective-ion analytic IR reuses the Hessian reference without additional SCF. Fixed origin is coordinate zero; moving-origin, metric electron-count/tangent and complete per-mode radial evidence are retained in `ecp.frequencies.infrared`. No core polarization or effective-operator correction is included.\n\n");
    }
    if let Some(t) = &f.thermochemistry {
        render_route_thermochemistry(out, "ecp", t, f.harmonic.reference_energy_hartree);
    }
}

/// A route's opt-in RRHO block: the ordinary table, then the route's own limits.
fn render_route_thermochemistry(
    out: &mut String,
    route: &str,
    t: &crate::schema::x2c::frequency::Thermochemistry,
    electronic: f64,
) {
    render_thermochemistry(out, &t.correction, electronic);
    let _ = writeln!(
        out,
        "`{}`: the table above is the ordinary rigid-rotor/harmonic-oscillator correction evaluated on this job's own harmonic wavenumbers, geometry and masses, with the electronic term from the reference spin multiplicity `{}` alone. It is retained in `{route}.frequencies.thermochemistry`. No anharmonic, hindered-rotor or low-lying-state correction is included, the energy uncertainty does not bound these numbers, and no physical thermochemical accuracy is claimed.\n",
        t.method, t.multiplicity
    );
}

fn render_x2c_frequencies(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    if let Some(f) = &x.frequencies {
        let h = &f.harmonic;
        let _ = writeln!(
            out,
            "\n### Native X2C analytic harmonic analysis\n\n{}; one unscreened reference, {} first responses and {} mixed pairs. No physical accuracy or minimum certificate.\n",
            h.reference, h.response_evaluations, h.mixed_evaluations
        );
        let _ = writeln!(
            out,
            "Wavenumbers (cm⁻¹): {:?}. Imaginary modes: {}. ZPE: {:.10} Ha.\n",
            h.wavenumbers, h.imaginary, h.zero_point_energy
        );
        let _ = writeln!(
            out,
            "Energy reconstruction: {:.3e} Ha; primitive metric defect: {:.3e}; Hessian asymmetry: {:.3e}; translation residual: {:.3e} Ha/Bohr².\n",
            f.energy_consistency, f.metric_residual, h.asymmetry, h.translational_residual
        );
        if f.infrared.is_some() {
            render_analytic_frequency_spectra(out, h);
            out.push_str("Complete large/small picture-change and relaxed density response reuse this harmonic reference. Fixed dipole origin is coordinate zero. Moving-origin, metric electron-count/tangent and lifted-metric diagnostics are retained in `x2c.frequencies.infrared`; these are not intensity-error bounds or field-energy response certificates.\n\n");
        }
        if let Some(t) = &f.thermochemistry {
            render_route_thermochemistry(out, "x2c", t, h.reference_energy_hartree);
        }
    }
}

/// The X2C section, closed by the opt-in stability evidence when it ran.
fn render_x2c_section(out: &mut String, result: &CalcResult) {
    if let Some(x) = &result.x2c {
        render_x2c(out, x);
        if let Some(block) = &x.stability {
            scf_stability::render(out, "x2c", block);
        }
    }
}

fn render_x2c(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    render_x2c_resource(out, x);
    render_x2c_frequencies(out, x);
    out.push_str("### Relativistic Hamiltonian\n\n");
    render_x2c_optimization(out, x);
    if let Some(nuclei) = &x.plan.nuclei
        && nuclei.model == "gaussian"
    {
        let radii = nuclei
            .rms_radii_bohr
            .iter()
            .map(|r| format!("`{:.12e}`", r.as_bohr()))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "Gaussian RMS charge radii (Bohr, atom order): {radii}. Pair energy excludes nuclear self energies; isotope/radius suitability is not certified.\n"
        );
    }
    let _ = writeln!(
        out,
        "Convention `{}`; nuclei `{}`, two-electron model `{}` (`{}`). Original AOs `{}`, shared primitive AOs `{}`.\n",
        x.plan.convention,
        x.nuclear_model,
        x.two_electron_model,
        x.fock,
        x.plan.original_functions,
        x.plan.primitive_functions
    );
    let _ = writeln!(
        out,
        "Hamiltonian hash `{}`; basis hash `{}`; speed of light `{:.12}` a.u.\n",
        x.hamiltonian_hash, x.plan.basis_hash, x.speed_of_light_au
    );
    let _ = writeln!(
        out,
        "Electronic branch gap `{:.6e}` Eh; primitive metric/eigenproblem residuals `{:.3e}` / `{:.3e}`; lifted molecular metric residual `{:.3e}`.\n",
        x.branch_gap,
        x.primitive_metric_residual,
        x.primitive_eigen_residual,
        x.molecular_metric_residual
    );
    let _ = writeln!(
        out,
        "Basis suitability validated `{}`; SCF stability analysed `{}`. One-electron spin-free transformation only; {}\n",
        x.basis_suitability_validated,
        x.stability_analyzed,
        if x.frequencies.is_some() {
            "the requested analytic Hessian and same-reference gradient include decoupling and relaxation; no field response or minimum certificate is reported."
        } else if x.gradient.is_some() {
            "the requested analytic nuclear gradient includes decoupling and Pulay response; no field response is reported."
        } else if x2c_electric_expectation(x) {
            "the requested electric expectation is below; no gradient or field response is reported."
        } else if x.bader.is_some() {
            "the requested scalar-density populations are below; no gradient or field response is reported."
        } else {
            "no relativistic property or gradient is reported."
        }
    );
    if let Some(spin) = &x.spin {
        let _ = writeln!(
            out,
            "Spin convention `{}`; alpha/beta electrons `{}` / `{}`. S² below is a two-component collinear determinant diagnostic, not a picture-changed four-component spin observable.\n",
            spin.convention, spin.alpha_electrons, spin.beta_electrons
        );
    }
    if let Some(rohf) = &x.rohf {
        let _ = writeln!(
            out,
            "ROHF diagonal convention `{}`; orbital interpretation `{}`. The shared-orbital two-component determinant has S(S+1) by construction, not from a spin measurement. Effective orbital energies (Eh): `{:?}`. These convention-dependent values are not ionization energies and are not reported as generic HOMO/LUMO.\n",
            rohf.diagonal_convention,
            rohf.orbital_energy_interpretation,
            rohf.effective_orbital_energies
        );
    }
    render_x2c_ks(out, x);
    render_x2c_bader(out, x);
    render_x2c_moments(out, x);
    if let Some(g) = &x.gradient {
        let _ = writeln!(
            out,
            "Nuclear-gradient convention `{}` (`{}`). Stationary energy reconstruction discrepancy `{:.3e}` Eh; differentiated metric residual `{:.3e}`. Fixed contractions and nuclear RMS radii, ordinary Coulomb/exchange derivatives and full one-electron decoupling/Pulay response; no extra SCF solve or numerical fallback. These residuals are numerical checks, not a physical gradient error bound or stability certificate. The energy budget does not bound the gradient.\n",
            g.convention, g.interpretation, g.energy_consistency, g.metric_residual
        );
        if x.ks.is_some() {
            out.push_str("KS gradients include scaled exact exchange and auxiliary-AO-density XC basis/grid response from the actual SCF functional and quadrature. Density/XC picture change is omitted; grid membership and the stationary branch must remain smooth.\n\n");
        }
    }
    if let Some(d) = &x.dipole {
        let _ = writeln!(
            out,
            "Picture-changed electric dipole (`{}`, `{}`): `{:?}` e·Bohr, `{:?}` Debye; magnitude `{:.10}` Debye. Origin (Bohr, nuclear charge centre): `{:?}`. Density/metric electrons: `{:.12}`. Both primitive large and RKB small components contribute. This is not a field-energy derivative, relaxed response, spin-orbit/two-electron correction or physical-accuracy certificate; the energy budget does not bound this dipole.\n",
            d.convention,
            d.interpretation,
            d.moment.au,
            d.moment.debye,
            d.moment.magnitude_debye,
            d.moment.origin_bohr,
            d.electron_count
        );
    }
}

fn render_x2c_resource(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    if let (Some(plan), Some(r)) = (&x.plan.resource, &x.resource) {
        let _ = writeln!(
            out,
            "X2C {} resource Hamiltonian (`{}`): {}. Bare recontracted X2C core and ordinary Coulomb interaction, never a Fock/XC operator. All-electron alpha/beta counts `{}/{}`; physical nuclear pair constant `{:.12}` Ha without self energies. MO Cholesky rank `{}`, measured reconstruction residual `{:.3e}` Ha, factor symmetry change `{:.3e}` and frame metric residual `{:.3e}`. Frame `{}`; operator `{}`; Hermitian factors `{}`; report `{}`. Classical HF/KS energy and its budget remain separate. Physical and complete circuit-error omissions preclude a precision-dominance claim.\n",
            if r.active.is_some() {
                "active-space"
            } else {
                "full-space"
            },
            plan.convention,
            plan.frame,
            r.alpha_electrons,
            r.beta_electrons,
            r.nuclear_repulsion_hartree,
            r.rank,
            r.reconstruction_residual,
            r.factor_symmetry_change,
            r.metric_residual,
            r.frame_hash,
            r.operator_hash,
            r.factors_hash,
            r.report_hash
        );
        if let Some(a) = &r.active {
            if let Some(source) = &a.ao_source_hash {
                let _ = writeln!(
                    out,
                    "Enclosed bare AO source `{source}` (distinct from rounded MO arrays).\n"
                );
            }
            let _ = writeln!(
                out,
                "Restricted selected frame `{}` from source operator `{}`; core {:?}, active {:?}, active alpha/beta {:?}, electronic core {:.12} Ha (separate from nuclei). {}\n",
                a.selected_frame_hash,
                a.source_operator_hash,
                a.core,
                a.selected,
                a.occupation,
                a.core_energy,
                a.model
            );
        }
        // The same record as the paired route's, named for the X2C source.
        render_ecp_factor(out, r.active_factor_residual.as_ref());
    }
}

fn render_x2c_optimization(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    if let Some(o) = &x.optimization {
        let _ = writeln!(
            out,
            "X2C Cartesian optimization `{}`: {} complete native trial evaluations, {} accepted cycles, independently replayed final state. Initial basis hash `{}`; final basis hash `{}`.\n",
            o.convention,
            o.evaluations.len(),
            o.cycles.len(),
            o.starting_plan.basis_hash,
            x.plan.basis_hash
        );
        out.push_str("Fixed contractions/nuclear radii and native analytic gradients; rejected trials remain in JSON. Constrained stationarity is not a minimum, electronic stability, branch-continuity or physical-accuracy certificate.\n\n");
        if let Some(v) = &o.verification {
            let _ = writeln!(
                out,
                "X2C full-space harmonic verification `{}`: minimum-compatible **{}**; full-force stationary **{}**, positive non-rigid curvature **{}**, reference agreement **{}**. Max/RMS force {:.6e}/{:.6e} Ha/Bohr; {} imaginary modes; independent energy/gradient differences {:.6e} Ha / {:.6e} Ha/Bohr.\n",
                v.convention,
                o.minimum_verified,
                v.stationary,
                v.positive_vibrational_curvature,
                v.reference_consistent,
                v.max_force,
                v.rms_force,
                v.frequencies.harmonic.imaginary,
                v.energy_difference,
                v.gradient_difference
            );
            out.push_str("The full analytic Hessian and modes at the exact final geometry are in JSON. This is not constrained-surface curvature, electronic stability, finite-grid rotational invariance or a physical minimum certificate.\n\n");
        }
    }
}

fn render_x2c_bader(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    if let Some(bader) = &x.bader {
        let _ = writeln!(
            out,
            "\n### Picture-changed scalar-density populations\n\nConvention `{}`; interpretation `{}`; total-density/Hamiltonian hash `{}`. No four-component spin populations are reported. The KS energy/XC density model is unchanged. The energy uncertainty does not bound these charges.\n",
            bader.convention, bader.interpretation, bader.density_hash
        );
        render_bader_block(out, &bader.populations);
    }
}

fn render_x2c_quadrupole(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    let Some(q) = &x.quadrupole else {
        return;
    };
    let _ = writeln!(
        out,
        "Picture-changed electric quadrupole (`{}`, `{}`): Buckingham Theta = (3 M - identity trace(M))/2. Tensor (e·Bohr²): `{:?}`; tensor (Debye·angstrom): `{:?}`. Origin (Bohr, nuclear charge centre): `{:?}`. Density/metric electrons: `{:.12}`. Both primitive large and RKB small components contribute; spherical nuclear widths cancel from the traceless nuclear tensor. This is not a relaxed field-gradient response, spin-orbit/two-electron correction or physical-accuracy certificate; the energy budget does not bound this quadrupole.\n",
        q.convention,
        q.interpretation,
        q.moment.au,
        q.moment.debye_angstrom,
        q.moment.origin_bohr,
        q.electron_count
    );
}

/// The ten distinct components of a fully symmetric third-rank tensor.
fn distinct_octupole(t: &[[[f64; 3]; 3]; 3]) -> String {
    format!(
        "`xxx {:.6}`, `yyy {:.6}`, `zzz {:.6}`, `xxy {:.6}`, `xxz {:.6}`, `xyy {:.6}`, \
         `yyz {:.6}`, `xzz {:.6}`, `yzz {:.6}`, `xyz {:.6}`",
        t[0][0][0],
        t[1][1][1],
        t[2][2][2],
        t[0][0][1],
        t[0][0][2],
        t[0][1][1],
        t[1][1][2],
        t[0][2][2],
        t[1][2][2],
        t[0][1][2]
    )
}

/// The fifteen distinct components of a fully symmetric fourth-rank tensor.
fn distinct_hexadecapole(t: &[[[[f64; 3]; 3]; 3]; 3]) -> String {
    const AXES: [char; 3] = ['x', 'y', 'z'];
    let mut out = String::new();
    for i in 0..3 {
        for j in i..3 {
            for k in j..3 {
                for l in k..3 {
                    if !out.is_empty() {
                        out.push_str(", ");
                    }
                    let _ = write!(
                        out,
                        "`{}{}{}{} {:.6}`",
                        AXES[i], AXES[j], AXES[k], AXES[l], t[i][j][k][l]
                    );
                }
            }
        }
    }
    out
}

/// Whether any picture-changed electric moment was requested and published.
fn x2c_electric_expectation(x: &crate::schema::x2c::X2cResult) -> bool {
    x.dipole.is_some() || x.quadrupole.is_some() || x.octupole.is_some() || x.hexadecapole.is_some()
}

/// The quadrupole, then the one higher rank a job may have asked for instead.
fn render_x2c_moments(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    render_x2c_quadrupole(out, x);
    render_x2c_higher_moments(out, x);
}

fn render_x2c_higher_moments(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    const SCOPE: &str = "The electronic moment is the trace of the two-component density with the full multiplicative moment lifted through both the primitive large and RKB small components, about the same origin and in the same Buckingham form as the ordinary moment; spherical nuclear widths cancel from the traceless nuclear tensor. The value depends on the origin unless every lower moment vanishes. This is not a relaxed field-gradient response, a derivative of field-dependent decoupling, a spin-orbit/two-electron correction or a physical-accuracy certificate; the energy budget does not bound this moment.";
    if let Some(o) = &x.octupole {
        let _ = writeln!(
            out,
            "Picture-changed electric octupole (`{}`, `{}`), traceless Buckingham tensor. Distinct components (e·Bohr³): {}; (Debye·angstrom²): {}. Origin (Bohr, nuclear charge centre): `{:?}`. Density/metric electrons: `{:.12}`. {SCOPE}\n",
            o.convention,
            o.interpretation,
            distinct_octupole(&o.moment.au),
            distinct_octupole(&o.moment.debye_angstrom_squared),
            o.moment.origin_bohr,
            o.electron_count
        );
    }
    if let Some(h) = &x.hexadecapole {
        let _ = writeln!(
            out,
            "Picture-changed electric hexadecapole (`{}`, `{}`), traceless Buckingham tensor. Distinct components (e·Bohr⁴): {}; (Debye·angstrom³): {}. Origin (Bohr, nuclear charge centre): `{:?}`. Density/metric electrons: `{:.12}`. {SCOPE}\n",
            h.convention,
            h.interpretation,
            distinct_hexadecapole(&h.moment.au),
            distinct_hexadecapole(&h.moment.debye_angstrom_cubed),
            h.moment.origin_bohr,
            h.electron_count
        );
    }
}

/// The requested higher moment with its own scope, then the scope sentence of
/// a dipole or quadrupole. One rank is present per job.
fn render_ecp_moment_scope(out: &mut String, ecp: &crate::schema::ecp::EcpResult) {
    render_ecp_higher_moments(out, ecp);
    if ecp.dipole.is_some() || ecp.quadrupole.is_some() {
        out.push_str("Valence density plus effective point ions with frozen spherical cores; no core polarization, reconstructed core density, effective property-operator correction or spin-orbit contribution. The energy budget does not bound these moments; physical property accuracy is not certified.\n\n");
    }
}

fn render_ecp_higher_moments(out: &mut String, ecp: &crate::schema::ecp::EcpResult) {
    if let Some(o) = &ecp.octupole {
        let _ = writeln!(
            out,
            "Valence-model ECP electric octupole (`{}`), traceless Buckingham tensor. Distinct components (e·Bohr³): {}; (Debye·angstrom²): {}. Origin (Bohr, physical nuclear charge centre): `{:?}`. Density/metric valence electrons: `{:.12}`; replaced core electrons: `{}`.\n",
            o.convention,
            distinct_octupole(&o.traceless_au),
            distinct_octupole(&o.debye_angstrom_squared),
            o.origin_bohr,
            o.electron_count,
            o.replaced_core_electrons
        );
    }
    if let Some(h) = &ecp.hexadecapole {
        let _ = writeln!(
            out,
            "Valence-model ECP electric hexadecapole (`{}`), traceless Buckingham tensor. Distinct components (e·Bohr⁴): {}; (Debye·angstrom³): {}. Origin (Bohr, physical nuclear charge centre): `{:?}`. Density/metric valence electrons: `{:.12}`; replaced core electrons: `{}`.\n",
            h.convention,
            distinct_hexadecapole(&h.traceless_au),
            distinct_hexadecapole(&h.debye_angstrom_cubed),
            h.origin_bohr,
            h.electron_count,
            h.replaced_core_electrons
        );
    }
    if ecp.octupole.is_some() || ecp.hexadecapole.is_some() {
        out.push_str("This is a moment of the valence pseudo-density plus effective point ions of charge Z minus the replaced core, about the physical nuclear charge centre; it depends on that origin unless every lower moment of the model vanishes. The replaced electrons contribute only through the ion charges: no core density is reconstructed, the core does not polarize, and no effective property-operator correction is applied to the pseudo-orbitals. It is not an all-electron moment or a relaxed field-gradient response. The energy budget does not bound these moments; physical property accuracy is not certified.\n\n");
    }
}

fn render_x2c_ks(out: &mut String, x: &crate::schema::x2c::X2cResult) {
    let (Some(plan), Some(ks)) = (&x.plan.ks, &x.ks) else {
        return;
    };
    let _ = writeln!(
        out,
        "KS functional `{}`; specification hash `{}`; exact-exchange fraction `{:.12}`. Density model `{}`.\n",
        plan.functional, plan.functional_hash, ks.exact_exchange, ks.density_model
    );
    let _ = writeln!(
        out,
        "Grid: radial `{:?}`, angular degree `{:?}`, prune `{:?}`; actual/maximum points `{}` / `{}`. Integrated auxiliary electrons `{:.10}`; XC energy `{:.12}` Eh. Electron-count recovery is not an energy-error bound.\n",
        plan.grid.radial,
        plan.grid.angular_degree,
        plan.grid.prune,
        ks.grid_points,
        plan.max_points,
        ks.integrated_electrons,
        ks.xc_energy
    );
    let _ = writeln!(
        out,
        "Orbital interpretation `{}`. Alpha/beta generalized-KS eigenvalues (Eh): `{:?}` / `{:?}`. These are not ionization energies and are not reported as generic HOMO/LUMO. The auxiliary determinant spin is not a physical four-component observable.\n",
        ks.orbital_energy_interpretation, ks.alpha_orbital_energies, ks.beta_orbital_energies
    );
}

fn render_plan(out: &mut String, result: &CalcResult) {
    out.push_str("## Plan\n\n");
    let _ = writeln!(
        out,
        "`{}` — {}.\n",
        result.plan.level, result.plan.rationale
    );
    if let Some(d) = &result.run.distributed {
        let _ = writeln!(
            out,
            "Fock builds distributed over `{}` worker(s) at `{}` task(s) per tile: `{}` builds, \
             `{}` tiles computed locally, {}{}.\n",
            d.workers.len(),
            d.tile_tasks,
            d.builds,
            d.tiles_local,
            d.tiles_remote
                .iter()
                .map(|w| format!("`{}` from `{}`", w.tiles, w.address))
                .collect::<Vec<_>>()
                .join(", "),
            if d.lost.is_empty() {
                String::new()
            } else {
                format!("; lost: {}", d.lost.join("; "))
            }
        );
    }
    // The contract's accounting as a small table, because the rationale
    // sentence above carries the same numbers and a table is what a reader
    // compares two jobs with. Kept apart from the Uncertainty section on
    // purpose: these are relative-energy terms and that budget is absolute.
    if let Some(contract) = &result.plan.contract {
        out.push_str("| contract | -kcal/mol | +kcal/mol | basis | coverage |\n");
        out.push_str("|---|---:|---:|---|---:|\n");
        let mut row = |label: &str, term: &crate::schema::error_term::ErrorTerm| {
            let _ = writeln!(
                out,
                "| {label} | `{:.2}` | `{:.2}` | {} | {} |",
                Energy::hartree(term.minus).as_kcal_per_mol(),
                Energy::hartree(term.plus).as_kcal_per_mol(),
                term.basis.tag(),
                term.coverage
                    .map_or_else(|| "—".to_string(), |c| format!("`{:.0}%`", 100.0 * c))
            );
        };
        row(
            &format!("{} vs {}", result.plan.level, contract.reference_level),
            &contract.level,
        );
        if let Some(reference) = &contract.reference {
            row(&format!("{} vs truth", contract.reference_level), reference);
        }
        out.push('\n');
        render_calibration(out, &contract.level);
        if let Some(reference) = &contract.reference {
            render_calibration(out, reference);
        }
        let _ = writeln!(
            out,
            "Numerical planning target met: `{}`; job coverage verified: `{}`.\n",
            contract.met, contract.coverage_verified
        );
        if let Some(learned) = &contract.learned {
            let _ = writeln!(
                out,
                "Learned rung `{}` ({} towards {}): **{}**: {}.\n",
                &learned.model_hash[..learned.model_hash.len().min(8)],
                learned.low_level,
                learned.high_level,
                learned.outcome,
                learned.reason
            );
        }
    }
}

fn render_uncertainty(out: &mut String, budget: &Budget) {
    out.push_str("## Uncertainty\n\n");
    if !budget.omitted.is_empty() {
        let _ = writeln!(
            out,
            "Unestimated contributions: {}. No combined accuracy claim is available.\n",
            budget.omitted.join("; ")
        );
    }
    if budget.terms.is_empty() {
        out.push_str("No error terms were reported.\n\n");
        return;
    }
    out.push_str("| term | ± kcal/mol | basis | |\n|---|---:|---|---|\n");
    // By identity, not kind: two terms of the same kind used to *both* get
    // the marker, and "dominant" loses its meaning in the plural.
    let dominant = budget.dominant();
    for term in &budget.terms {
        let marker = if dominant.is_some_and(|d| std::ptr::eq(d, term)) {
            "**dominant**"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "| {:?} | `{:.4}` | {} | {marker} |",
            term.kind,
            Energy::hartree(term.magnitude()).as_kcal_per_mol(),
            term.basis.tag()
        );
    }
    let _ = writeln!(out, "\nCombined by `{:?}`.\n", budget.combination);
    for term in &budget.terms {
        render_calibration(out, term);
    }
}

fn render_calibration(out: &mut String, term: &crate::schema::error_term::ErrorTerm) {
    if let Some(info) = &term.calibration {
        if let Some(split) = &info.split_artifact {
            let _ = writeln!(
                out,
                "\nExplicit split artifact `{}`: {} training, {} calibration, {}/{} validation observations covered. Validation is descriptive, not certified job coverage.\n",
                split.source_plan_hash,
                split.training_count,
                split.calibration_count,
                split.covered_count,
                split.validation_count
            );
        }
        if let Some(record) = &info.estimator {
            let _ = writeln!(
                out,
                "\nEstimator `{}`; model `{}`; request `{}`; declared class `{}`; residual units `{}`; Hartree scale `{:?}`. These identities do not certify job applicability.\n",
                record.implementation,
                record.model_hash,
                record.request_hash,
                record.system_class,
                record.residual_units,
                record.scale_hartree
            );
        }
        let _ = writeln!(
            out,
            "Calibration applicability: `{:?}` for `{}`; {} samples of {} against {}. \
             Nominal benchmark coverage `{:.0}%` is not certified coverage for this job. {}\n",
            info.status,
            info.model,
            info.sample_count,
            info.quantity,
            info.reference,
            100.0 * info.nominal_coverage,
            info.reasons.join("; ")
        );
    }
}

fn render_diagnostics(out: &mut String, result: &CalcResult) {
    out.push_str("## Diagnostics\n\n");
    let _ = writeln!(
        out,
        "converged `{}` in `{}` iterations, residual `{:.2e}`.\n",
        result.diag.converged, result.diag.iterations, result.diag.residual
    );
    match (result.diag.homo, result.diag.lumo) {
        (Some(homo), Some(lumo)) => {
            let _ = writeln!(
                out,
                "HOMO `{homo:.6}` Eh · LUMO `{lumo:.6}` Eh · gap `{:.6}` Eh\n",
                lumo - homo
            );
        }
        // A minimal-basis atom can fill every orbital: there is a HOMO and no
        // LUMO, and the old `if let (Some, Some)` dropped both.
        (Some(homo), None) => {
            let _ = writeln!(out, "HOMO `{homo:.6}` Eh · no unoccupied orbitals\n");
        }
        _ => {}
    }
    // Spin state, for open-shell methods. Contamination is stated explicitly
    // rather than left for the reader to subtract, because an unnoticed
    // contaminated determinant describes a different state than the one asked
    // for (degradation is always surfaced).
    if let (Some(actual), Some(exact)) = (result.diag.s_squared, result.diag.s_squared_exact) {
        if result.x2c.as_ref().is_some_and(|x| x.rohf.is_some()) {
            let _ = writeln!(
                out,
                "ROHF two-component spin identity `S(S+1)` = `{exact:.4}` (not a spin measurement).\n"
            );
        } else if result.x2c.as_ref().is_some_and(|x| x.ks.is_some()) {
            let _ = writeln!(
                out,
                "Auxiliary KS determinant `S^2` = `{actual:.4}`, reference `S(S+1)` = `{exact:.4}` (not a four-component spin measurement).\n"
            );
        } else {
            let _ = writeln!(
                out,
                "spin expectation `S^2` = `{actual:.4}`, against `{exact:.4}` for a pure \
                 state — contamination `{:.4}`\n",
                actual - exact
            );
        }
    }
    if let Some(route) = &result.diag.mean_field {
        render_mean_field(out, route);
    }
}

/// A functional's energy on the Hartree–Fock density, and the density
/// sensitivity when the job asked for it.
fn render_density_corrected(out: &mut String, block: &crate::schema::result::DensityCorrectedInfo) {
    let _ = writeln!(
        out,
        "Density-corrected DFT: `{}` (exact-exchange fraction `{}`) evaluated on the \
         converged Hartree–Fock density, on `{}` radial shells at angular degree `{}` \
         (`{:.6}` electrons). E(HF) `{:.10}` Eh; E[{}] on the HF density `{:.10}` Eh \
         (semilocal exchange-correlation `{:.10}` Eh, exact exchange of the density \
         `{:.10}` Eh), before any dispersion correction. {}\n",
        block.functional,
        block.exact_exchange_fraction,
        block.grid.radial,
        block.grid.angular_degree,
        block.grid_electrons,
        block.energy_hf,
        block.functional,
        block.energy_on_hf_density,
        block.xc_energy,
        block.exact_exchange_energy,
        block.statement
    );
    if let Some(sensitivity) = &block.sensitivity {
        let _ = writeln!(
            out,
            "Density sensitivity: E[{}] on the self-consistent SVWN density `{:.10}` Eh \
             (E(SVWN) `{:.10}` Eh); `S = |E[n_LDA] − E[n_HF]|` = `{:.4}` kcal/mol against \
             a cutoff of `{}` kcal/mol: {}. {}\n",
            block.functional,
            sensitivity.energy_on_lda_density,
            sensitivity.energy_lda,
            sensitivity.sensitivity_kcal_per_mol,
            sensitivity.cutoff_kcal_per_mol,
            if sensitivity.sensitive {
                "**density sensitive**"
            } else {
                "not density sensitive"
            },
            sensitivity.source
        );
    }
}

/// What a mean-field route says about itself: the interaction the SCF ran
/// on, a quadrature with a floor, a range-separated hybrid and its nonlocal
/// correlation, seminumerical exchange and density-weighted screening.
fn render_mean_field(out: &mut String, route: &crate::schema::result::MeanFieldInfo) {
    if let Some(interaction) = &route.interaction {
        let _ = write!(out, "Two-electron interaction: {interaction}");
        if let Some(mode) = &route.second_order {
            let _ = write!(out, "; second-order mode `{mode}`");
        }
        out.push_str(".\n\n");
    }
    if let Some(grid) = &route.xc_grid {
        let _ = write!(
            out,
            "Exchange-correlation grid: `{}` radial shells at angular degree `{}`{}",
            grid.radial,
            grid.angular_degree,
            if grid.prune { ", pruned" } else { "" }
        );
        if let Some(points) = grid.points {
            let _ = write!(out, ", `{points}` points");
        }
        if let Some((radial, degree)) = grid.floor {
            let _ = write!(out, "; the functional's floor is `({radial}, {degree})`");
        }
        render_grid_scheme(out, grid);
        out.push_str(".\n\n");
    }
    if let Some(block) = &route.density_corrected {
        render_density_corrected(out, block);
    }
    if let Some(split) = &route.range_separation {
        let _ = writeln!(
            out,
            "Range separation: ω = `{}` /Bohr, exact exchange `{}` at short range and `{}` at \
             long range; exact-exchange energy `{:.8}` Eh, semilocal `{:.8}` Eh. The driver's \
             energy and the functional re-assembled at its density differ by `{:.1e}` Eh.\n",
            split.omega,
            split.short_range_exchange,
            split.long_range_exchange,
            split.exact_exchange_energy,
            split.semilocal_energy,
            split.reassembly_deviation
        );
    }
    if let Some(nonlocal) = &route.nonlocal {
        let _ = writeln!(
            out,
            "Nonlocal correlation ({}): b = `{}`, C = `{}`, energy `{:.8}` Eh on `{}` radial \
             shells at degree `{}`{}.\n",
            nonlocal.model,
            nonlocal.b,
            nonlocal.c,
            nonlocal.energy,
            nonlocal.grid.radial,
            nonlocal.grid.angular_degree,
            nonlocal
                .grid
                .points
                .map_or_else(String::new, |points| format!(" (`{points}` points)"))
        );
    }
    if let Some(exchange) = &route.exchange {
        let _ = writeln!(
            out,
            "Seminumerical exchange: grid level `{}` (`{}` points), fitting `{}`, Coulomb \
             `{}`, exact-exchange fraction `{}`. Moving to level `{}` changes the energy at \
             the converged density by `{:+.2e}` Eh: {}.\n",
            exchange.grid_level,
            exchange.points,
            exchange.fitting,
            exchange.coulomb,
            exchange.exact_exchange,
            exchange.check_level,
            exchange.grid_change,
            exchange.grid_change_label
        );
    }
    if let Some(route) = &route.rijcosx {
        render_rijcosx(out, route);
    }
    if let Some(coulomb) = &route.coulomb {
        render_split_coulomb(out, coulomb);
    }
    if let Some(screening) = &route.screening {
        let _ = writeln!(
            out,
            "Density-weighted screening at `{:e}` Eh: `{}` builds, `{}` quartets tested, `{}` \
             evaluated (`{}` into J, `{}` into K); summed element bounds `{:.2e}` (J) and \
             `{:.2e}` (K). Energy bound `{:.2e}` Eh — {}.\n",
            screening.threshold,
            screening.builds,
            screening.quartets_tested,
            screening.quartets_evaluated,
            screening.quartets_coulomb,
            screening.quartets_exchange,
            screening.coulomb_bound,
            screening.exchange_bound,
            screening.energy_bound,
            screening.energy_bound_label
        );
    }
}

/// The scheme of a quadrature built on the Lebedev scheme
/// (`engine.grid_scheme = "lebedev"`); nothing for the product grid.
fn render_grid_scheme(out: &mut String, grid: &crate::schema::result::QuadratureGrid) {
    let Some(scheme) = &grid.scheme else {
        return;
    };
    let _ = write!(out, "; grid scheme `{scheme}`");
    if let (Some(rule), Some(product)) = (grid.lebedev_rule_points, grid.product_rule_points) {
        let _ = write!(
            out,
            " (the `{rule}`-point Lebedev rule where the product rule has `{product}` points"
        );
        if let Some(shells) = grid.light_element_radial {
            let _ = write!(out, ", `{shells}` shells on hydrogen and helium");
        }
        out.push(')');
    }
    out.push_str(
        " — opt-in: more accurate at a named level on more points, not cheaper, and validated \
         for single-point energies only",
    );
}

/// The RI-J + COSX route of a job that asked for it (`engine.cosx`).
fn render_rijcosx(out: &mut String, route: &crate::schema::result::RijcosxInfo) {
    let _ = write!(
        out,
        "RI-J + COSX route: `{}` kernel, Coulomb `{}` over `{}`, exact-exchange fraction `{}`, \
         iterations on exchange grid level `{}` (`{}` points)",
        route.kernel,
        route.coulomb,
        route.auxiliary,
        route.exact_exchange,
        route.iterations_level,
        route.iterations_points
    );
    match (&route.schedule, route.final_level) {
        (Some(step), Some(level)) => {
            let _ = write!(
                out,
                "; reported energy with the exchange of level `{level}` (`{}` points): \
                 `{:.10}` Eh on the iteration grid, `{:.10}` Eh reported, step `{:+.2e}` Eh \
                 (exchange energies `{:.10}` and `{:.10}` Eh; largest exchange-matrix change \
                 `{:.2e}`) — **a measurement of the step, not a bound on the final grid's \
                 error**",
                step.points_final,
                step.energy_iterations,
                step.energy_final,
                step.change,
                step.exchange_iterations,
                step.exchange_final,
                step.matrix_change
            );
        }
        _ => out.push_str("; no final-grid step"),
    }
    let _ = writeln!(out, ". {}\n", route.statement);
}

/// The split Coulomb build of a job that asked for it
/// (`engine.coulomb = "split"`).
fn render_split_coulomb(out: &mut String, coulomb: &crate::schema::result::SplitCoulombInfo) {
    let _ = writeln!(
        out,
        "Coulomb build: `{}` — the fitted Coulomb matrix over `{}` (`{}` of `{}` auxiliary \
         functions, metric applied by `{}`) from three-centre integrals contracted as they \
         are evaluated; `{}` bytes held against `{}` for the stored tensor. The same fitted \
         Hamiltonian up to the order of the sums; slower per build, a memory route.\n",
        coulomb.build,
        coulomb.auxiliary,
        coulomb.auxiliary_functions,
        coulomb.auxiliary_offered,
        coulomb.metric_solve,
        coulomb.held_bytes,
        coulomb.stored_tensor_bytes
    );
}

fn render_failure(out: &mut String, result: &CalcResult) {
    out.push_str("## Status — fail\n\n");
    if let Some(error) = &result.error {
        let _ = writeln!(out, "`{}` — {}\n", error.code(), error);
        let _ = writeln!(
            out,
            "Exit code `{}`. Replay: `qemicore rerun {}`\n",
            error.exit_code(),
            result.run.id
        );
    }
}

/// The dipole through hexadecapole, each about the centre of nuclear
/// charge and each absent from the report when the run did not produce one.
///
/// Its own function because the multipoles together are longer than the rest of the
/// result rendering put together, and a reader looking for the energy line
/// should not have to scroll past the multipole conventions to find it.
fn render_bond_orders(out: &mut String, result: &CalcResult) {
    use crate::schema::bond_order::BondOrderResult;
    let Some(indices) = result.props.as_ref().and_then(|p| p.bond_orders.as_ref()) else {
        return;
    };
    out.push_str("\n### Native bond indices\n\n");
    match indices {
        BondOrderResult::Unavailable { error } => {
            let _ = writeln!(out, "Unavailable: `{}` — {error}.\n", error.code());
        }
        BondOrderResult::Computed { data } => {
            let _ = writeln!(
                out,
                "Method `{}`; density `{}`.\n\n{}\n\nElectron count `{:.9}`; overlap-root residual `{:.6e}` (not an index-error bound).\n\n| atoms (zero-based) | Mayer | Mayer spin term | Lowdin-Wiberg |\n|---|---:|---:|---:|",
                data.method, data.density, data.model, data.electrons, data.overlap_root_residual
            );
            for p in &data.pairs {
                let _ = writeln!(
                    out,
                    "| `{}, {}` | `{:.9}` | `{:.9}` | `{:.9}` |",
                    p.atoms[0], p.atoms[1], p.mayer, p.mayer_spin, p.wiberg_lowdin
                );
            }
            out.push('\n');
        }
    }
}

fn render_multipoles(out: &mut String, result: &CalcResult) {
    if let Some(dipole) = result.props.as_ref().and_then(|p| p.dipole.as_ref()) {
        let _ = writeln!(
            out,
            "Dipole moment `{:.4}` D (`{:.4}`, `{:.4}`, `{:.4}` D), about the centre of \
             nuclear charge.\n",
            dipole.magnitude_debye, dipole.debye[0], dipole.debye[1], dipole.debye[2]
        );
    }
    if let Some(q) = result.props.as_ref().and_then(|p| p.quadrupole.as_ref()) {
        let t = &q.debye_angstrom;
        let _ = writeln!(
            out,
            "Quadrupole moment (traceless, Buckingham) about the centre of nuclear charge, \
             D·Å: `xx {:.4}`, `yy {:.4}`, `zz {:.4}`, `xy {:.4}`, `xz {:.4}`, `yz {:.4}`.\n",
            t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2]
        );
    }
    if let Some(o) = result.props.as_ref().and_then(|p| p.octupole.as_ref()) {
        let t = &o.debye_angstrom_squared;
        // The ten distinct components, in the order a symmetric third-rank
        // tensor's independent entries are listed. Printing all twenty-seven
        // would be seventeen repetitions of numbers already on the line.
        let _ = writeln!(
            out,
            "Octupole moment (traceless, Buckingham) about the centre of nuclear charge, \
             D·Å²: `xxx {:.4}`, `yyy {:.4}`, `zzz {:.4}`, `xxy {:.4}`, `xxz {:.4}`, \
             `xyy {:.4}`, `yyz {:.4}`, `xzz {:.4}`, `yzz {:.4}`, `xyz {:.4}`.\n",
            t[0][0][0],
            t[1][1][1],
            t[2][2][2],
            t[0][0][1],
            t[0][0][2],
            t[0][1][1],
            t[1][1][2],
            t[0][2][2],
            t[1][2][2],
            t[0][1][2]
        );
    }
    if let Some(h) = result.props.as_ref().and_then(|p| p.hexadecapole.as_ref()) {
        render_hexadecapole(out, h);
    }
    if let Some(m) = result.props.as_ref().and_then(|p| p.multipoles.as_ref()) {
        render_compact_multipoles(out, m);
    }
}

fn render_compact_multipoles(out: &mut String, result: &crate::schema::result::MultipoleResult) {
    use crate::schema::result::MultipoleResult;
    let _ = writeln!(out, "### Requested compact multipoles\n");
    let data = match result {
        MultipoleResult::Computed { data } => data,
        MultipoleResult::Unavailable { ranks, error } => {
            let _ = writeln!(
                out,
                "Ranks {ranks:?} unavailable: `{}` — {error}.\n",
                error.code()
            );
            return;
        }
    };
    let _ = writeln!(
        out,
        "Convention `{}`; density `{}`. Origin `{}` at `({:.8}, {:.8}, {:.8})` bohr.\n",
        data.convention,
        data.density,
        data.origin_kind,
        data.origin_bohr[0],
        data.origin_bohr[1],
        data.origin_bohr[2]
    );
    let _ = writeln!(
        out,
        "These are reference-density moments, including on correlated-energy jobs; not correlated-density or response properties. Basis convergence and numerical accuracy are not certified.\n"
    );
    for moment in &data.moments {
        let _ = writeln!(
            out,
            "Rank {}, units `{}`. Index counts specify x/y/z powers; values are tensor components without multinomial factors.\n",
            moment.rank, moment.unit
        );
        let _ = writeln!(
            out,
            "| x/y/z powers | Raw | Buckingham traceless |\n|---|---:|---:|"
        );
        for c in &moment.components {
            let _ = writeln!(
                out,
                "| `{}/{}/{}` | `{:.10e}` | `{:.10e}` |",
                c.powers[0], c.powers[1], c.powers[2], c.raw_au, c.traceless_au
            );
        }
        let _ = writeln!(out);
    }
}

fn render_hexadecapole(out: &mut String, h: &crate::schema::result::HexadecapoleBlock) {
    let _ = writeln!(
        out,
        "Hexadecapole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å³:"
    );
    let axes = ['x', 'y', 'z'];
    for i in 0..3 {
        for j in i..3 {
            for k in j..3 {
                for l in k..3 {
                    let _ = write!(
                        out,
                        " `{}{}{}{} {:.4}`",
                        axes[i], axes[j], axes[k], axes[l], h.debye_angstrom_cubed[i][j][k][l]
                    );
                }
            }
        }
    }
    let _ = writeln!(out, ".\n");
}

/// The electrostatic-potential charges, when the job asked for them.
///
/// The residual and the conditioning are printed beside the charges rather than
/// under a diagnostics heading, because they are what says whether the numbers
/// mean anything: a fit that reproduces two percent of the field, or one whose
/// system is ill-conditioned by six orders of magnitude, has produced charges
/// that should not be used, and a reader who sees only the charges cannot tell.
fn render_esp(out: &mut String, result: &CalcResult) {
    render_resp(out, result);
    let Some(fit) = result.props.as_ref().and_then(|p| p.esp.as_ref()) else {
        return;
    };
    let charges = fit
        .charges
        .iter()
        .map(|q| format!("`{q:+.4}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        out,
        "Electrostatic-potential charges ({}), fitted at {} points: {charges}. \
         Residual `{:.2e}` Eh, `{:.2}%` of the potential; conditioning `{:.1e}`.\n",
        fit.scheme,
        fit.points,
        fit.rms,
        100.0 * fit.relative_rms,
        fit.conditioning
    );
}

fn render_resp(out: &mut String, result: &CalcResult) {
    use crate::schema::result::RespResult;
    let Some(result) = result.props.as_ref().and_then(|p| p.resp.as_ref()) else {
        return;
    };
    let _ = writeln!(out, "### Explicit two-stage RESP\n");
    let data = match result {
        RespResult::Computed { data } => data,
        RespResult::ComputedMapped { data } => {
            resp_mapped::render(out, data);
            return;
        }
        RespResult::Unavailable { error } => {
            let _ = writeln!(out, "Unavailable: `{}` — {error}.\n", error.code());
            return;
        }
    };
    let _ = writeln!(
        out,
        "Method `{}`, density `{}`, `{}` shared samples. Stage-two charges are final.\n",
        data.method, data.density, data.points
    );
    let _ = writeln!(
        out,
        "Zero-based resolved constraints: stage-one equivalences `{:?}`; stage-two free atoms `{:?}`; stage-two equivalences `{:?}`. All other charges retain their stage-one values.\n",
        data.settings.stage_one_equivalences,
        data.settings.stage_two_free,
        data.settings.stage_two_equivalences
    );
    for (index, stage) in [&data.stage_one, &data.stage_two].into_iter().enumerate() {
        let conditioning = stage
            .conditioning
            .map_or_else(|| "not solved".into(), |v| format!("{v:.6e}"));
        let _ = writeln!(
            out,
            "Stage {}: strength `{}`, width `{}` e, `{}` iterations, RMS `{:.6e}` Eh, relative RMS `{:.6e}`, conditioning `{}`, scaled stationarity `{:.6e}`, charge residual `{:.6e}` e.\n",
            index + 1,
            stage.strength,
            stage.width,
            stage.iterations,
            stage.rms,
            stage.relative_rms,
            conditioning,
            stage.stationarity,
            stage.charge_residual
        );
    }
    let _ = writeln!(
        out,
        "| Atom (zero-based) | Stage one (e) | Stage two (e) |\n|---|---:|---:|"
    );
    for (i, (one, two)) in data
        .stage_one
        .charges
        .iter()
        .zip(&data.stage_two.charges)
        .enumerate()
    {
        let _ = writeln!(out, "| `{i}` | `{one:+.10}` | `{two:+.10}` |");
    }
    if data.stage_two_skipped {
        let _ = writeln!(
            out,
            "\nStage two skipped: all charges fixed at stage one; no matrix condition number is reported.\n"
        );
    }
    if let Some(topology) = &data.topology {
        let _ = writeln!(
            out,
            "\nConnectivity-only assignment from `{}` supplied bonds, orbit method `{}`, `{}` search nodes. Orbits: `{:?}`. Bond orders and isotope/formal-charge labels are caller inputs; stereochemistry and bonds from coordinates are not inferred.\n",
            topology.input.bonds.len(),
            topology.orbit_method,
            topology.search_nodes,
            topology.orbits
        );
    } else {
        let _ = writeln!(out, "\nChemical equivalence is supplied, not inferred.\n");
    }
    if let Some(ensemble) = &data.ensemble {
        render_resp_ensemble(out, ensemble);
    }
    let _ = writeln!(
        out,
        "SCF-reference density only, not a correlated-density fit. These diagnostics do not certify per-atom accuracy or AMBER compatibility.\n"
    );
}

fn render_resp_ensemble(out: &mut String, ensemble: &crate::schema::result::RespEnsembleBlock) {
    if let Some(retained) = &ensemble.retained {
        let _ = writeln!(
            out,
            "\nRetained-reference ensemble `{}`. {}\n",
            retained.convention, retained.model
        );
        for (i, r) in retained.references.iter().enumerate() {
            let _ = writeln!(
                out,
                "Conformer `{i}`: `{}` reference, provider `{}`, basis `{}`, retained factors `{}`, full density `{}`.\n",
                r.reference,
                r.source.convention,
                r.source.basis_hash,
                r.source.retained_hash,
                r.density_hash
            );
            if let Some(s) = &r.source.selection {
                let _ = writeln!(
                    out,
                    "Conformer `{i}` independent rank search: replacement target met `{}`. This is not a physical-accuracy certificate.\n",
                    s.rank_search.met
                );
            }
        }
    }
    if ensemble.input.variables.is_some() {
        let _ = writeln!(
            out,
            "\nMapped-conformer fit with native basis `{}`. Only explicitly declared sites share charges. Weights sum to one and multiply both residual and restraint sums; sample counts are not normalized per conformer. Global stage RMS values are weighted; this table is unweighted. Conformer `0` uses the root SCF diagnostics. Dipoles are per-conformer, not an ensemble average.\n",
            ensemble.basis
        );
    } else {
        let _ = writeln!(
            out,
            "\nShared-conformer fit with native basis `{}`. All atomic charges are shared in both stages. Weights sum to one; sample counts are not normalized per conformer. Global stage RMS values are weighted; the table below is unweighted. Conformer 0 is mol.geom and uses the root SCF diagnostics. The top-level fitted dipole refers to conformer 0, not an ensemble average.\n",
            ensemble.basis
        );
    }
    let _ = writeln!(
        out,
        "| Conformer | Weight | Points | Stage one RMS (Eh) | Stage two RMS (Eh) | Dipole (e bohr) |\n|---|---:|---:|---:|---:|---|"
    );
    for (i, c) in ensemble.conformers.iter().enumerate() {
        let _ = writeln!(
            out,
            "| `{i}` | `{:.8}` | `{}` | `{:.6e}` | `{:.6e}` | `{:?}` |",
            c.weight, c.points, c.stage_one_rms, c.stage_two_rms, c.dipole_au
        );
    }
    let _ = writeln!(out);
    for (i, c) in ensemble.conformers.iter().enumerate() {
        let _ = writeln!(
            out,
            "Conformer `{i}`: molecule `{}`, relative RMS (one/two) `{:.6e}` / `{:.6e}`.\n",
            c.molecule_hash, c.stage_one_relative_rms, c.stage_two_relative_rms
        );
        if let Some(s) = &c.scf {
            let _ = writeln!(
                out,
                "Native reference SCF: `{:.12}` Eh, `{}` iterations, residual `{:.6e}`, stability `{}`.\n",
                s.energy_hartree, s.iterations, s.residual, s.stability
            );
        }
    }
    let _ = writeln!(
        out,
        "Atom correspondence and weights are caller assertions. No conformers, bonds or atom mappings are generated.\n"
    );
}

/// The static polarizability, described in the terms of the route that
/// produced it.
fn render_polarizability(out: &mut String, result: &CalcResult) {
    let Some(a) = &result.polarizability else {
        return;
    };
    let t = &a.au;
    // The two routes are described in their own terms: a field and a
    // central difference belong to one of them and to nothing else.
    let (how, noise) = if a.kohn_sham.is_some() {
        (
            "by the coupled-perturbed solve".to_owned(),
            "a screened-XC/solver diagnostic, not an error bound",
        )
    } else if a.method == "analytic" {
        (
            "by the coupled-perturbed solve".to_owned(),
            "the solver's own residue",
        )
    } else {
        (
            format!("at a field of `{:.1e}` a.u.", a.field_au),
            "the central difference's own noise",
        )
    };
    let _ = writeln!(
        out,
        "Static polarizability {how}, in `e²a₀²/E_h`: \
         mean `{:.4}`, anisotropy `{:.4}`; `xx {:.4}`, `yy {:.4}`, `zz {:.4}`, \
         `xy {:.4}`, `xz {:.4}`, `yz {:.4}`. Asymmetry before symmetrizing \
         `{:.2e}`, which is {noise}.\n",
        a.isotropic_au,
        a.anisotropy_au,
        t[0][0],
        t[1][1],
        t[2][2],
        t[0][1],
        t[0][2],
        t[1][2],
        a.asymmetry
    );
    if let Some(ks) = &a.kohn_sham {
        let _ = writeln!(
            out,
            "Native `{}` `{}` response: true relative orbital-equation residual `{:.3e}` (ceiling `{:.1e}`). The raw unsymmetrized field-row tensor is retained in JSON. Convergence does not certify global stability, grid/basis convergence or physical accuracy.\n",
            ks.reference, ks.algorithm, ks.relative_residual, ks.tolerance
        );
    }
}

/// Ten distinct components of the fully symmetric static rank-three response.
fn render_hyperpolarizability(out: &mut String, result: &CalcResult) {
    let Some(b) = &result.hyperpolarizability else {
        return;
    };
    let _ = writeln!(
        out,
        "Static first hyperpolarizability by finite field, in `e³ a₀³ / E_h²`, at `{:.1e}` a.u. ({} dipole evaluations). Convention: `β_ijk = −∂³E/∂F_i∂F_j∂F_k`.\n",
        b.field_au, b.evaluations
    );
    for (label, i, j, k) in [
        ("xxx", 0, 0, 0),
        ("xxy", 0, 0, 1),
        ("xxz", 0, 0, 2),
        ("xyy", 0, 1, 1),
        ("xyz", 0, 1, 2),
        ("xzz", 0, 2, 2),
        ("yyy", 1, 1, 1),
        ("yyz", 1, 1, 2),
        ("yzz", 1, 2, 2),
        ("zzz", 2, 2, 2),
    ] {
        let _ = write!(out, "`{label} {:.6}`; ", b.au[i][j][k]);
    }
    let _ = writeln!(
        out,
        "permutation spread before averaging `{:.2e}`. Fixed-geometry electronic response only. Truncation is O(F²); dipole noise grows as 1/F². Check field and SCF convergence and electronic-state continuity. Neither this spread nor the energy budget certifies response accuracy.\n",
        b.asymmetry
    );
}

/// The density partition, when the job asked for it.
fn render_hirshfeld(out: &mut String, result: &CalcResult) {
    let Some(block) = result.props.as_ref().and_then(|p| p.hirshfeld.as_ref()) else {
        return;
    };
    let list = |charges: &[f64]| {
        charges
            .iter()
            .map(|q| format!("`{q:+.4}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        out,
        "Hirshfeld charges, integrated at {} points (`{:.5}` electrons; promolecule \
         `{:.5}`): {}.",
        block.points,
        block.electrons,
        block.promolecule_electrons,
        list(&block.charges)
    );
    if let Some(cm5) = &block.cm5 {
        let _ = writeln!(out, "CM5 charges (Marenich et al. 2012): {}.", list(cm5));
    }
    out.push('\n');
}

fn render_counterpoise(out: &mut String, result: &CalcResult) {
    use crate::schema::counterpoise::CounterpoiseResult;
    let Some(block) = &result.counterpoise else {
        return;
    };
    let data = match block {
        CounterpoiseResult::Computed { data } => data,
        CounterpoiseResult::Unavailable { error } => {
            let _ = writeln!(
                out,
                "\nCounterpoise unavailable: `{}` — {}.\n",
                error.code(),
                error
            );
            return;
        }
    };
    let _ = writeln!(
        out,
        "\n### Fixed-geometry counterpoise\n\nMethod `{}`. Uncorrected interaction {:.10} Eh; counterpoise interaction {:.10} Eh; BSSE correction {:+.10} Eh. Corrected complex total {:.10} Eh. The ordinary complex energy and absolute uncertainty are unchanged.\n\nFragments retain their geometry in the complex. No deformation/relaxation energy, remaining CBS-error bound or ground-state/root certificate is implied. Ghost functions carry no nuclear charge or electrons.\n\n| fragment | atoms (zero-based) | reference | own basis energy (Eh) | full basis energy (Eh) |\n|---|---|---|---:|---:|",
        data.method,
        data.uncorrected_interaction,
        data.corrected_interaction,
        data.correction,
        data.corrected_total
    );
    for (i, f) in data.fragments.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | {:?} | {} | {:.10} | {:.10} |",
            i + 1,
            f.fragment.atoms,
            f.ghost.reference,
            f.own.total,
            f.ghost.total
        );
    }
    out.push('\n');
}

fn render_hirshfeld_i(out: &mut String, result: &CalcResult) {
    use crate::schema::hirshfeld_i::HirshfeldIResult;
    let Some(block) = result.props.as_ref().and_then(|p| p.hirshfeld_i.as_ref()) else {
        return;
    };
    let data = match block {
        HirshfeldIResult::Computed { data } => data,
        HirshfeldIResult::Unavailable { error } => {
            let _ = writeln!(
                out,
                "\nHirshfeld-I populations unavailable: `{}` — {}.\n",
                error.code(),
                error
            );
            return;
        }
    };
    let _ = writeln!(
        out,
        "\n### Iterative Hirshfeld populations\n\nMethod `{}`; converged: {}; {} iterations, unmixed residual {:.6e} e (threshold {:.6e}), mixing {:.6}.\n\n{} grid points; integrated electrons {:.9}, expected {:.0}, promolecule {:.9}, unassigned {:.6e}. Raw, unrenormalized quadrature. Native finite-basis RHF/ROHF ions with analytic spherical averaging; no atomic ground-state, free-anion binding or charge-accuracy certificate. Grid and basis convergence require separate checks.\n\n| atom | charge | electrons | reference electrons |\n|---|---:|---:|---:|",
        data.method,
        data.converged,
        data.iterations,
        data.residual,
        data.convergence,
        data.mixing,
        data.points,
        data.electrons,
        data.expected_electrons,
        data.promolecule_electrons,
        data.unassigned_electrons
    );
    for (i, ((charge, population), reference)) in data
        .charges
        .iter()
        .zip(&data.populations)
        .zip(&data.reference_populations)
        .enumerate()
    {
        let _ = writeln!(
            out,
            "| {} | {charge:+.6} | {population:.9} | {reference:.9} |",
            i + 1
        );
    }
    out.push('\n');
}

fn render_bader(out: &mut String, result: &CalcResult) {
    let Some(block) = result.props.as_ref().and_then(|p| p.bader.as_ref()) else {
        return;
    };
    render_bader_block(out, block);
}

fn render_bader_block(out: &mut String, block: &crate::schema::bader::BaderResult) {
    use crate::schema::bader::BaderResult;
    let data = match block {
        BaderResult::Computed { data } => data,
        BaderResult::Unavailable { error } => {
            let _ = writeln!(
                out,
                "\nBader populations unavailable: `{}` — {}.\n",
                error.code(),
                error
            );
            return;
        }
    };
    let _ = writeln!(
        out,
        "\n### Bader attraction-basin populations\n\nMethod `{}`, {} points, spacing {:.6} Bohr, padding {:.6} Bohr, association radius {:.6} Bohr.\n\nIntegrated electrons {:.9}, expected {:.0}, signed discrepancy {:+.6e}; partition roundoff discrepancy {:+.6e}. Unassigned electrons {:.9}. Boundary-layer electrons {:.6e}, maximum boundary density {:.6e} e/Bohr³.\n\nRaw, unrenormalized finite-box integrals. Geometric association is not a physical topology or per-atom accuracy certificate. Refine and enlarge the grid independently. Boundary-layer density does not bound the missing exterior tail. Unresolved atomic charges are not zero.\n\n| atom | charge | spin |\n|---|---:|---:|",
        data.method,
        data.points,
        data.spacing_bohr,
        data.padding_bohr,
        data.association_radius_bohr,
        data.electrons,
        data.expected_electrons,
        data.electron_difference,
        data.partition_difference,
        data.unassigned_electrons,
        data.boundary_electrons,
        data.boundary_max_density
    );
    for (i, charge) in data.charges.iter().enumerate() {
        let spin = data.spin.as_ref().and_then(|s| s.get(i)).copied().flatten();
        let _ = writeln!(
            out,
            "| {} | {} | {} |",
            i + 1,
            charge.map_or_else(|| "unresolved".into(), |v| format!("{v:+.6}")),
            spin.map_or_else(|| "—".into(), |v| format!("{v:+.6}"))
        );
    }
    out.push_str("\n| basin | atom | electrons | volume (Bohr³) | assignment | maximum samples | boundary maximum |\n|---|---|---:|---:|---|---:|---|\n");
    for (i, b) in data.basins.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | {} | {:.9} | {:.6} | {} | {} | {} |",
            i + 1,
            b.atom
                .map_or_else(|| "unresolved".into(), |a| (a + 1).to_string()),
            b.population,
            b.volume_bohr3,
            b.assignment,
            b.maximum_points,
            b.boundary_maximum
        );
    }
    if let (Some(spin), Some(expected)) = (data.integrated_spin, data.expected_spin) {
        let _ = writeln!(
            out,
            "\nIntegrated spin {spin:.9}, expected {expected:.0}.\n"
        );
    }
    if let Some(info) = &data.convergence {
        render_bader_convergence(out, info);
    }
}

fn render_bader_convergence(
    out: &mut String,
    info: &crate::schema::bader_convergence::BaderConvergenceInfo,
) {
    use crate::schema::bader_convergence::{BaderConvergenceChanges, BaderConvergenceStop};
    let stop = match &info.stop {
        BaderConvergenceStop::Converged => "converged (numerical grid stability only)",
        BaderConvergenceStop::RoundLimit => "not converged: round limit",
        BaderConvergenceStop::GridLimit(_) => "not converged: grid-domain limit",
    };
    let _ = writeln!(
        out,
        "\n#### Independent Bader grid/box convergence\n\nMethod `{}`; {stop}. Population tolerance {:.6e} electrons; raw-count tolerance {:.6e}; required consecutive passes {}. Initial padding above is the requested starting margin, not the final box. No continuum or chemical-error certificate.\n\n| round | charge spacing change | charge box change | spin spacing change | spin box change | passed |\n|---|---:|---:|---:|---:|---|",
        info.method,
        info.settings.population_tolerance,
        info.settings.count_tolerance,
        info.settings.consecutive_rounds
    );
    let display = |c: Option<BaderConvergenceChanges>, spacing: bool| {
        c.map_or_else(
            || "unavailable".into(),
            |c| format!("{:.6e}", if spacing { c.spacing } else { c.extent }),
        )
    };
    for (index, round) in info.history.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            index + 1,
            display(round.charge_changes, true),
            display(round.charge_changes, false),
            display(round.spin_changes, true),
            display(round.spin_changes, false),
            round.passed
        );
    }
    if let Some(last) = info.history.last() {
        let sample = &last.samples[3];
        let _ = writeln!(
            out,
            "\nFinal physical cell faces (Bohr): {:?} to {:?}; grid {:?}, spacing {:.6} Bohr.\n",
            sample.bounds_bohr[0], sample.bounds_bohr[1], sample.counts, sample.spacing_bohr
        );
    }
    if let BaderConvergenceStop::GridLimit(error) = &info.stop {
        let _ = writeln!(
            out,
            "Next complete grid comparison refused: `{}` — {}.\n",
            error.code(),
            error
        );
    }
}

fn render_becke(out: &mut String, result: &CalcResult) {
    use crate::schema::result::BeckeResult;
    let Some(block) = result.props.as_ref().and_then(|p| p.becke.as_ref()) else {
        return;
    };
    let data = match block {
        BeckeResult::Computed { data } => data,
        BeckeResult::Unavailable { error } => {
            let _ = writeln!(
                out,
                "\nBecke populations unavailable: `{}` — {}.\n",
                error.code(),
                error
            );
            return;
        }
    };
    let _ = writeln!(
        out,
        "\n### Becke fuzzy-cell populations\n\nMethod `{}`, {} points. Integrated electrons `{:.9}`, expected `{:.0}`, signed discrepancy `{:+.6e}`. Radial shells {}, angular degree {}, pruning {}.\n\nCharges are partition-dependent, unrenormalized quadrature results, not observables or certified per-atom errors. Refine the independent charge grid to check convergence.\n\n| atom | electrons | charge | spin |\n|---|---:|---:|---:|",
        data.method,
        data.points,
        data.electrons,
        data.expected_electrons,
        data.electron_difference,
        data.grid
            .radial
            .map_or_else(|| "not recorded".into(), |v| v.to_string()),
        data.grid
            .angular_degree
            .map_or_else(|| "not recorded".into(), |v| v.to_string()),
        data.grid
            .prune
            .map_or_else(|| "not recorded".into(), |v| v.to_string())
    );
    for (i, (population, charge)) in data.populations.iter().zip(&data.charges).enumerate() {
        let spin = data
            .spin
            .as_ref()
            .and_then(|s| s.get(i))
            .map_or_else(|| "—".into(), |s| format!("{s:+.6}"));
        let _ = writeln!(
            out,
            "| {} | {:.6} | {:+.6} | {} |",
            i + 1,
            population,
            charge,
            spin
        );
    }
    if let (Some(spin), Some(expected)) = (data.integrated_spin, data.expected_spin) {
        let _ = writeln!(
            out,
            "\nIntegrated spin `{spin:.9}`, expected `{expected:.0}`."
        );
    }
    out.push('\n');
}

/// Orbital symmetry labels, numbered within each irrep as codes print
/// them, when the job asked for them.
fn render_irreps(out: &mut String, result: &CalcResult) {
    let Some(block) = result.props.as_ref().and_then(|p| p.irreps.as_ref()) else {
        return;
    };
    let numbered = |labels: &[String]| {
        let mut seen: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        labels
            .iter()
            .map(|label| {
                let n = seen.entry(label.as_str()).or_insert(0);
                *n += 1;
                format!("{n}{}", label.to_lowercase())
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let _ = writeln!(
        out,
        "Orbital symmetry in {} (operations {}): {}.",
        block.group,
        block.operations.join(", "),
        numbered(&block.labels)
    );
    if let Some(beta) = &block.beta_labels {
        let _ = writeln!(out, "Beta: {}.", numbered(beta));
    }
    let _ = writeln!(out, "Characters within `{:.1e}` of ±1.\n", block.deviation);
}

/// Localised orbitals, one row each, when the job asked for them.
fn render_localized(out: &mut String, result: &CalcResult) {
    if let Some(local) = result.props.as_ref().and_then(|p| p.localized.as_ref()) {
        let _ = writeln!(
            out,
            "Localized orbitals ({}), {} sweeps, functional `{:.4}` from `{:.4}`:\n",
            local.scheme, local.sweeps, local.functional_after, local.functional_before
        );
        out.push_str("| # | centroid (bohr) | spread (bohr²) | atoms (population ≥ 0.1) |\n|---:|---|---:|---|\n");
        for (i, orbital) in local.orbitals.iter().enumerate() {
            let atoms: Vec<String> = orbital
                .populations
                .iter()
                .enumerate()
                .filter(|(_, q)| **q >= 0.1)
                .map(|(a, q)| format!("{a}: {q:.2}"))
                .collect();
            let _ = writeln!(
                out,
                "| {} | ({:.3}, {:.3}, {:.3}) | {:.3} | {} |",
                i + 1,
                orbital.centroid_bohr[0],
                orbital.centroid_bohr[1],
                orbital.centroid_bohr[2],
                orbital.spread_bohr2,
                atoms.join(", ")
            );
        }
        out.push('\n');
    }
}

fn render_warnings(out: &mut String, result: &CalcResult) {
    if result.warnings.is_empty() {
        return;
    }
    out.push_str("## Warnings\n\n");
    out.push_str("| code | stage | detail |\n|---|---|---|\n");
    for w in &result.warnings {
        // Escaped: a `|` or newline in a message silently breaks the row into
        // extra columns, and warning text quotes user input.
        let cell = |text: &str| text.replace('|', "\\|").replace('\n', " ");
        let _ = writeln!(
            out,
            "| `{}` | `{}` | {} |",
            cell(&w.code),
            cell(&w.stage),
            cell(&w.message)
        );
    }
    out.push('\n');
}

/// The way through each refusal and warning, as the JSON carries it: a patch
/// an agent applies, or an alternative a person types.
fn render_remediation(out: &mut String, result: &CalcResult) {
    if result.remediation.is_empty() {
        return;
    }
    out.push_str("## Remediation\n\n");
    out.push_str("| for | action | effect | leads to |\n|---|---|---|---|\n");
    let cell = |text: &str| text.replace('|', "\\|").replace('\n', " ");
    for r in &result.remediation {
        let action = match &r.action {
            crate::schema::remediation::Action::Patch { patch } => {
                let ops: Vec<String> = patch
                    .iter()
                    .map(|op| match &op.value {
                        Some(value) => format!("{} `{}` = `{value}`", op.op, op.path),
                        None => format!("{} `{}`", op.op, op.path),
                    })
                    .collect();
                ops.join("; ")
            }
            crate::schema::remediation::Action::Alternative { name } => {
                format!("`{}`", cell(name))
            }
        };
        let effect = match &r.cost {
            Some(cost) => format!("{} ({})", cell(&r.effect), cell(cost)),
            None => cell(&r.effect),
        };
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            cell(&r.trigger),
            cell(&action),
            effect,
            cell(&r.closes)
        );
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{QError, Severity, Warning};
    use crate::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
    use crate::schema::result::{Diagnostics, Energies, PlanInfo, RunInfo};
    use crate::schema::version::RESULT_SCHEMA;

    #[allow(clippy::too_many_lines)] // One line per result field: the literal is the list.
    fn sample() -> CalcResult {
        let mut unc = Budget::new();
        unc.push(ErrorTerm::symmetric(
            TermKind::Basis,
            1.2e-3,
            ConfidenceBasis::Calibrated,
        ));
        unc.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            1e-8,
            ConfidenceBasis::Bound,
        ));
        CalcResult {
            basis_adaptation: None,
            basis_selection: None,
            cache_audit: None,
            counterpoise: None,
            ecp: None,
            x2c: None,
            cell: None,
            plane_wave: None,
            gaussian_bloch: None,
            model: None,
            schema: RESULT_SCHEMA.to_string(),
            status: Status::Ok,
            run: RunInfo {
                id: "9f3a2c1e".into(),
                cached: false,
                version: "0.0.0".into(),
                numerical_convention: None,
                engine: "native-s".into(),
                wall_seconds: 0.01,
                determinism: "strong/fp64".into(),
                memory_limit_bytes: 4 << 30,
                intent: None,
                experiment: None,
                distributed: None,
                files: Vec::new(),
            },
            formula: "H2".into(),
            plan: PlanInfo {
                level: "RHF/STO-3G".into(),
                contract: None,
                rationale: "pinned".into(),
            },
            energy: Energies {
                total: -1.116_714_3,
                scf: -1.116_714_3,
                nuclear: 0.714_285_714,
                correlation: None,
            },
            unc,
            diag: Diagnostics {
                converged: true,
                iterations: 7,
                residual: 1e-9,
                homo: Some(-0.578),
                lumo: Some(0.670),
                xc_electrons: None,
                s_squared: Some(0.7531),
                s_squared_exact: Some(0.75),
                stability: None,
                mean_field: None,
            },
            gradient: None,
            opt: None,
            freq: None,
            freq_analytic: None,
            thermo: None,
            irc: None,
            neb: None,
            factorization: None,
            fitting: None,
            correlation: None,
            coupled_cluster: None,
            multireference: None,
            field_dipole: None,
            excitations: None,
            answer: None,
            anharmonic: None,
            solvation: None,
            embedding: None,
            dispersion: None,
            fragmentation: None,
            symmetry: None,
            polarizability: None,
            hyperpolarizability: None,
            spectroscopy: None,
            gw: None,
            rpa: None,
            basis_correction: None,
            md: None,
            resource: None,
            dynamics: None,
            props: None,
            orbitals: None,
            decisions: Vec::new(),
            remediation: Vec::new(),
            warnings: vec![Warning {
                code: "DISPERSION_UNAVAILABLE".into(),
                severity: Severity::Warning,
                stage: "scf".into(),
                message: "no dispersion correction applied".into(),
            }],
            error: None,
        }
    }

    #[test]
    fn retained_gradient_displacement_is_readable_without_inventing_missing_metadata() {
        use crate::schema::{
            interaction_nuclear::{Geometry, Journal},
            result::GradientBlock,
        };

        let mut result = sample();
        assert!(
            !render(&result)
                .unwrap()
                .contains("## Retained nuclear gradient")
        );
        // Presentation fixture only: the renderer does not certify a journal.
        result.gradient = Some(GradientBlock {
            components: vec![[0.0; 3]],
            method: "finite-difference".into(),
            step: Some(0.001),
            max_component: 0.0,
            net: [0.0; 3],
            charges: None,
            learned: None,
            retained: Some(Box::new(Journal {
                convention: "presentation-fixture".into(),
                primary_request_hash: "request".into(),
                primary_payload_hash: "primary".into(),
                primary_geometry: Geometry {
                    atomic_numbers: vec![2],
                    positions_bohr: vec![[0.0; 3]],
                    charge: 0,
                    multiplicity: 1,
                },
                records: Vec::new(),
                report_hash: "journal".into(),
                limitations: "No branch continuity or physical accuracy certificate.".into(),
            })),
        });
        for step in [Some(0.001), None] {
            result.gradient.as_mut().unwrap().step = step;
            let before = result.clone();
            let md = render(&result).unwrap();
            let expected = if step.is_some() {
                "displacement `0.001` bohr;"
            } else {
                "displacement unavailable (not recorded);"
            };
            assert!(md.contains(expected));
            assert!(!md.contains("Some(0.001)"));
            assert!(md.contains("No branch continuity or physical accuracy certificate."));
            let json = md.split_once("```json qemicore-result").unwrap().1;
            let payload = json.split_once("```").unwrap().0.trim();
            assert_eq!(CalcResult::from_json(payload).unwrap(), before);
            assert_eq!(result, before);
        }
        result.gradient.as_mut().unwrap().retained = None;
        assert!(
            !render(&result)
                .unwrap()
                .contains("## Retained nuclear gradient")
        );
    }

    #[test]
    fn front_matter_is_toml_not_yaml() {
        let md = render(&sample()).expect("render");
        assert!(
            md.starts_with("+++\n"),
            "front matter must be TOML-delimited"
        );
        assert!(!md.starts_with("---"), "YAML front matter is banned");
    }

    #[test]
    fn the_canonical_payload_is_embedded_and_tagged() {
        let md = render(&sample()).expect("render");
        assert!(
            md.contains("```json qemicore-result"),
            "a consumer must be able to find typed data without a regex"
        );
        // And it must actually parse back to the same result.
        let start = md.find("```json qemicore-result").expect("fence");
        let body = &md[start + "```json qemicore-result".len()..];
        let end = body.find("```").expect("closing fence");
        let parsed = CalcResult::from_json(body[..end].trim()).expect("embedded json parses");
        assert_eq!(parsed, sample());
    }

    #[test]
    fn every_numeric_sits_in_a_code_span() {
        // The typographic contract: a bare number in prose would be set in the
        // GUI's proportional face.
        let md = render(&sample()).expect("render");
        for line in md.lines() {
            if !line.starts_with('|') || line.contains("---") {
                continue;
            }
            for cell in line.split('|').map(str::trim).filter(|c| !c.is_empty()) {
                let looks_numeric = cell
                    .trim_start_matches(['*', '-'])
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit());
                if looks_numeric {
                    assert!(
                        cell.starts_with('`') || cell.starts_with("**`"),
                        "numeric cell not in a code span: {cell:?} (line: {line})"
                    );
                }
            }
        }
    }

    #[test]
    fn headings_use_the_fixed_slugs() {
        let md = render(&sample()).expect("render");
        for slug in [
            "## Result",
            "## Plan",
            "## Uncertainty",
            "## Diagnostics",
            "## Data",
        ] {
            assert!(md.contains(slug), "missing section {slug}");
        }
    }

    #[test]
    fn the_dominant_term_is_marked() {
        let md = render(&sample()).expect("render");
        assert!(
            md.contains("**dominant**"),
            "the dominant marker must be rendered"
        );
        // Basis (1.2e-3) dominates Numeric (1e-8).
        let line = md.lines().find(|l| l.contains("Basis")).expect("basis row");
        assert!(line.contains("**dominant**"), "wrong term marked: {line}");
    }

    #[test]
    fn warnings_are_surfaced_never_dropped() {
        let md = render(&sample()).expect("render");
        assert!(md.contains("## Warnings"));
        assert!(md.contains("DISPERSION_UNAVAILABLE"));
    }

    #[test]
    fn no_raw_html_or_unsupported_constructs() {
        let md = render(&sample()).expect("render");
        assert!(!md.contains('<'), "raw HTML is outside the declared subset");
        assert!(
            !md.contains("\n==="),
            "setext headings are outside the subset"
        );
        assert!(!md.contains("\n> "), "blockquotes are outside the subset");
    }

    #[test]
    fn a_failure_renders_its_code_and_exit_status() {
        let r = CalcResult::failed(
            sample().run,
            "H2".into(),
            QError::ScfNoConvergence {
                iterations: 60,
                residual: 4.1e-5,
                threshold: 1e-8,
                stage: "scf/diis".into(),
            },
        );
        let md = render(&r).expect("render");
        assert!(md.contains("## Status — fail"));
        assert!(md.contains("SCF_NO_CONV"));
        assert!(md.contains("Exit code `10`"));
    }

    /// The five renderer defects the audit found, pinned together: each was a
    /// way for the report to say something the result does not.
    #[test]
    fn the_renderer_survives_the_audit_fixtures() {
        // An empty budget must state its absence, not render ±-0.000.
        let mut r = sample();
        r.unc = Budget::new();
        let text = render(&r).expect("render");
        assert!(
            !text.contains("±-0.000") && !text.contains("**±0.000"),
            "an empty budget still rendered a confident banner"
        );
        assert!(text.contains("No error budget was reported"));

        // HOMO must survive a missing LUMO (a filled minimal basis).
        let mut r = sample();
        r.diag.lumo = None;
        let text = render(&r).expect("render");
        assert!(
            text.contains("no unoccupied orbitals"),
            "HOMO was dropped with the missing LUMO"
        );

        // Two terms of one kind: exactly one dominant marker.
        let mut r = sample();
        r.unc = Budget::new();
        r.unc.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            1e-4,
            ConfidenceBasis::Bound,
        ));
        r.unc.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            2e-4,
            ConfidenceBasis::Bound,
        ));
        let text = render(&r).expect("render");
        assert_eq!(
            text.matches("**dominant**").count(),
            1,
            "duplicate-kind terms must not all be dominant"
        );

        // A pipe in a warning must not add a table column.
        let mut r = sample();
        r.warnings.push(crate::error::Warning {
            code: "X".into(),
            severity: crate::error::Severity::Warning,
            stage: "scf".into(),
            message: "a |(mu nu| pipe".into(),
        });
        let text = render(&r).expect("render");
        let row = text
            .lines()
            .find(|l| l.contains("(mu nu"))
            .expect("warning row present");
        assert!(row.contains("\\|"), "the pipe was not escaped: {row}");
        let unescaped = row.replace("\\|", "").matches('|').count();
        assert_eq!(unescaped, 4, "the row grew extra columns: {row}");

        // A NaN energy quotes itself in the front matter (bare NaN is not TOML).
        let mut r = sample();
        r.energy.total = f64::NAN;
        let text = render(&r).expect("render");
        assert!(
            text.contains("e_total  = \"NaN\""),
            "a bare NaN reached the TOML front matter"
        );
    }

    /// Free text reaches the front matter as TOML whatever it contains, and
    /// text `{:?}` already quoted correctly keeps the same bytes.
    #[test]
    fn free_text_in_the_front_matter_parses_as_toml() {
        let mut r = sample();
        r.run.intent = Some("barrier \"A\"\\B".into());
        let text = render(&r).expect("render");
        assert!(
            text.contains("intent   = \"barrier \\\"A\\\"\\\\B\"\n"),
            "plain quoting changed"
        );

        // A zero-width space, a variation selector, a combining accent and two
        // controls: `{:?}` wrote each as `\u{..}`, which is not a TOML escape.
        let free = "zero\u{200b}width \u{2764}\u{fe0f} e\u{301}\ttab\nline \u{1b}\u{7f}";
        r.run.intent = Some(free.into());
        r.run.experiment = Some(free.into());
        let text = render(&r).expect("render");
        let (front, _) = text
            .strip_prefix("+++\n")
            .and_then(|rest| rest.split_once("\n+++\n"))
            .expect("front matter");
        let table: toml::Table = toml::from_str(front).expect("front matter is TOML");
        assert_eq!(table["intent"].as_str(), Some(free));
        assert_eq!(table["experiment"].as_str(), Some(free));
    }

    /// A stored band whose `highest` names no image still renders: the
    /// transition-state table is left out, not indexed past the end.
    #[test]
    fn a_band_without_an_image_at_its_highest_index_renders_without_a_guess() {
        let mut r = sample();
        r.neb = Some(NebBlock {
            adaptive: None,
            endpoint_opt: None,
            interpolation: "linear".into(),
            symbols: vec!["H".into(), "H".into()],
            images: Vec::new(),
            highest: 1,
            climbing: None,
            barrier: 0.0,
            reaction_energy: 0.0,
            converged: false,
            iterations: 0,
        });
        let text = render(&r).expect("render");
        assert!(text.contains("## Reaction band"));
        assert!(!text.contains("Transition-state guess"));
    }

    /// A coupled-cluster result renders its energies as rows of the result
    /// table and its diagnostics as a paragraph, with the `T₁` diagnostic
    /// flagged only above its threshold; a result without the block renders
    /// none of it.
    #[test]
    fn a_coupled_cluster_block_renders_its_energies_and_its_t1_diagnostic() {
        use crate::schema::result::{
            CoupledClusterDouble, CoupledClusterInfo, CoupledClusterSingle,
        };

        let plain = render(&sample()).expect("render");
        assert!(!plain.contains("Coupled cluster"));
        assert!(!plain.contains("T1 diagnostic"));

        let mut r = sample();
        r.plan.level = "CCSD(T)/STO-3G".into();
        r.energy.correlation = Some(-0.070_779_965_648);
        r.coupled_cluster = Some(CoupledClusterInfo {
            factorization: None,
            open_shell: None,
            frozen_natural: None,
            focal_point: None,
            method: "CCSD(T)".into(),
            frozen_core: 0,
            active_occupied: 5,
            virtuals: 2,
            mp2_correlation: Some(-0.049_149_636_120),
            ccsd_correlation: -0.070_680_088_376,
            triples_correction: Some(-0.000_099_877_272),
            t1_diagnostic: 0.0061,
            t1_threshold: 0.02,
            iterations: 14,
            residual_norm: 2.5e-8,
            reference_energy_deviation: 3e-12,
            largest_singles: vec![CoupledClusterSingle {
                occupied: 3,
                virtual_orbital: 5,
                amplitude: -0.012_34,
            }],
            largest_doubles: vec![CoupledClusterDouble {
                occupied: [4, 4],
                virtual_orbitals: [5, 5],
                amplitude: -0.056_78,
            }],
            pno: None,
        });
        let text = render(&r).expect("render");
        assert!(text.contains("| E(corr) | `-0.0707799656` | Eh | |"));
        assert!(text.contains("| E(MP2 corr) | `-0.0491496361` | Eh | |"));
        assert!(text.contains("| E(CCSD corr) | `-0.0706800884` | Eh | |"));
        assert!(text.contains("| E(T) | `-0.0000998773` | Eh | |"));
        assert!(text.contains(
            "Coupled cluster (CCSD(T)): 5 correlated occupied and 2 virtual orbitals, 0 frozen \
             core orbitals; amplitudes converged in 14 iterations to a residual of `2.50e-8` Eh."
        ));
        assert!(text.contains("T1 diagnostic: `0.0061` against a threshold of `0.02` — below it."));
        assert!(text.contains("t(3→5) `-0.01234`; t(4,4→5,5) `-0.05678`."));
        // No second-order paragraph for a method that is not second order.
        assert!(!text.contains("same-spin"));

        let block = r.coupled_cluster.as_mut().expect("block");
        block.method = "CCSD".into();
        block.mp2_correlation = None;
        block.triples_correction = None;
        block.t1_diagnostic = 0.0312;
        block.largest_singles.clear();
        block.largest_doubles.clear();
        let text = render(&r).expect("render");
        assert!(!text.contains("E(MP2 corr)"));
        assert!(!text.contains("| E(T) |"));
        assert!(!text.contains("Largest amplitudes"));
        assert!(text.contains(
            "T1 diagnostic: `0.0312` against a threshold of `0.02` — **above it: a \
             single-reference treatment is suspect for this molecule**."
        ));
    }

    /// An excitation job renders its states as a table — both units, the
    /// wavelength, the oscillator strength or the reason there is none — with
    /// the statement of what `E` is; a PNO job adds its corrections to the
    /// coupled-cluster rows and its truncation account, evidence labels
    /// included, below. A result with neither renders none of it.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "two literal blocks and the lines each must render"
    )]
    fn the_excitation_and_pno_blocks_render_their_tables() {
        use crate::schema::result::{
            CoupledClusterInfo, EomGroundInfo, ExcitationContribution, ExcitationSolve,
            ExcitationsInfo, ExcitedStateInfo, PnoDomainCriterionInfo, PnoDomainWork,
            PnoDomainsInfo, PnoInfo, PnoTriplesInfo, PnoTruncationTerm, SpectrumInfo,
        };

        let plain = render(&sample()).expect("render");
        for absent in ["Excited states", "Pair natural orbitals", "ΔE(PNO)", "ω₁"] {
            assert!(!plain.contains(absent), "{absent} rendered without a block");
        }

        let state = |spin: &str, energy: f64, strength: Option<f64>| ExcitedStateInfo {
            spin: spin.into(),
            energy,
            energy_ev: energy * 27.211_386_245_988,
            wavelength_nm: Some(1_239.841_984_332 / (energy * 27.211_386_245_988)),
            spin_forbidden: strength.is_none(),
            symmetry: None,
            oscillator_strength: strength,
            transition_dipole: None,
            transition_moments: None,
            x_norm: None,
            y_norm: None,
            r0: Some(0.0),
            singles_weight: Some(0.941),
            residual: 3.1e-7,
            contributions: vec![ExcitationContribution {
                occupied: 4,
                virtual_orbital: 5,
                amplitude: 0.672,
                deexcitation: None,
                weight: None,
            }],
            doubles: Vec::new(),
            budget: None,
            solvent: None,
        };
        let mut r = sample();
        r.excitations = Some(ExcitationsInfo {
            method: "EOM-CCSD".into(),
            ground_state: "the CCSD ground-state energy".into(),
            spin: "both".into(),
            roots: 1,
            approximation: None,
            integrals: "dense".into(),
            symmetry_group: None,
            occupied: 4,
            virtuals: 19,
            frozen_core: Some(1),
            gauge: "length".into(),
            tolerance: 1e-6,
            solves: vec![ExcitationSolve {
                spin: "singlet".into(),
                algorithm: "non-symmetric Davidson".into(),
                iterations: 9,
                products: 22,
                restarts: None,
                exhaustive: None,
            }],
            states: vec![
                state("triplet", 0.275_715_94, None),
                state("singlet", 0.300_571_67, Some(0.012_345_6)),
            ],
            sum_rule: None,
            eom: Some(EomGroundInfo {
                amplitude_residual: 4.2e-8,
                energy_tolerance: 1e-8,
                lambda_iterations: Some(11),
                lambda_residual: Some(2e-7),
                singles_weight_threshold: 0.85,
            }),
            method_error: "a heuristic, uncalibrated".into(),
            budget: None,
            spectrum: Some(SpectrumInfo {
                shape: "gaussian".into(),
                fwhm_ev: 0.4,
                energies_ev: vec![6.0, 8.0, 10.0],
                intensity_per_ev: vec![0.0, 0.02, 0.0],
            }),
            factorization: None,
            solvent: None,
        });
        let text = render(&r).expect("render");
        assert!(text.contains("| ω₁ (EOM-CCSD, triplet) | `0.2757159400` | Eh | |"));
        assert!(text.contains(
            "Excited states (EOM-CCSD; both): `1` root per spin over `4` occupied and `19` \
             virtual orbitals, `1` frozen core orbital, dense integrals, length gauge, converged \
             to a residual of `1.0e-6` Eh. **E** is the CCSD ground-state energy;"
        ));
        assert!(text.contains(
            "| state | spin | ω / Eh | ω / eV | λ / nm | f | residual / Eh | character |"
        ));
        assert!(text.contains(
            "| 1 | triplet | `0.27571594` | `7.5026` | `165.25` | spin-forbidden | `3.1e-7` | \
             4→5 (+0.672); singles weight 0.941 |"
        ));
        assert!(text.contains(
            "| 2 | singlet | `0.30057167` | `8.1790` | `151.59` | `0.012346` | `3.1e-7` |"
        ));
        assert!(text.contains(
            "Solve (singlet): non-symmetric Davidson, `9` iterations, `22` operator applications."
        ));
        assert!(text.contains("Method error: a heuristic, uncalibrated."));
        assert!(text.contains("sampled at `3` points from `6` to `10` eV"));
        assert!(!text.contains("Sum rule"));
        assert!(!text.contains("Factorised integrals"));
        if let Some(block) = r.excitations.as_mut() {
            block.integrals = "cholesky".into();
            block.factorization = Some(crate::schema::result::ExcitationFactorization {
                factors: crate::schema::result::FactorSet {
                    kind: "cholesky".into(),
                    vectors: 27,
                    threshold: Some(1e-6),
                    residual: Some(8e-7),
                    auxiliary: None,
                    auxiliary_offered: None,
                    integral_bound: Some(8e-7),
                    error_estimate: 4e-6,
                    error_basis: ConfidenceBasis::Heuristic,
                    error_label: "Cholesky".into(),
                },
                excitation_error: 4e-6,
                excitation_error_basis: ConfidenceBasis::Heuristic,
                excitation_error_label: "the correlation-energy scale".into(),
                workspace_bytes: 1 << 20,
                not_computed: "triplets and transition properties".into(),
            });
        }
        let text = render(&r).expect("render");
        assert!(text.contains(
            "Factorised integrals (EOM-CCSD): Cholesky vectors at threshold `1e-6` Eh (`27` \
             vectors, largest remaining diagonal `8.0e-7` Eh); every excitation energy carries a \
             factorisation term of `4.0e-6` Eh (the correlation-energy scale), a heuristic, not \
             a bound. Not computed on this route: triplets and transition properties."
        ));

        let mut r = sample();
        r.coupled_cluster = Some(CoupledClusterInfo {
            factorization: None,
            open_shell: None,
            frozen_natural: None,
            focal_point: None,
            method: "PNO-CCSD(T)".into(),
            frozen_core: 0,
            active_occupied: 5,
            virtuals: 19,
            mp2_correlation: Some(-0.204_0),
            ccsd_correlation: -0.213_1,
            triples_correction: Some(-0.003_0),
            t1_diagnostic: 0.0061,
            t1_threshold: 0.02,
            iterations: 14,
            residual_norm: 2.5e-8,
            reference_energy_deviation: 3e-12,
            largest_singles: Vec::new(),
            largest_doubles: Vec::new(),
            pno: Some(PnoInfo {
                extrapolation: None,
                model: "PNO-LCCSD(T) on dense integrals, at canonical cost.".into(),
                cut_pno: 3.33e-7,
                cut_pairs: 1e-4,
                cut_tno: Some(1e-9),
                singles_scale: 0.03,
                localization: "Foster-Boys".into(),
                localization_sweeps: 9,
                strong_pairs: 14,
                weak_pairs: 1,
                pair_natural_orbitals: vec![11, 17, 19],
                singles_spaces: vec![19; 5],
                strong_pair_correlation: -0.212_5,
                weak_pair_correlation: -0.000_2,
                pno_correction: -0.000_4,
                truncated_mp2_correlation: -0.203_6,
                triples: Some(PnoTriplesInfo {
                    mode: "t0".into(),
                    evaluated: 30,
                    skipped: 5,
                    neglected_fock: 0.31,
                    approximation: Some("(T0) is an approximation to (T).".into()),
                    semicanonical: None,
                    iterations: None,
                }),
                truncation: vec![
                    PnoTruncationTerm {
                        source: "second-order pair natural orbitals".into(),
                        applied: -0.000_4,
                        uncertainty: 0.0,
                        evidence: "exact".into(),
                        note: "restores canonical MP2".into(),
                    },
                    PnoTruncationTerm {
                        source: "weak pairs".into(),
                        applied: 0.0,
                        uncertainty: 0.000_2,
                        evidence: "heuristic".into(),
                        note: "their whole MP2 energy".into(),
                    },
                ],
                truncation_uncertainty: 0.000_2,
                domains: Some(PnoDomainsInfo {
                    cut_mulliken: Some(1e-3),
                    criterion: Some(PnoDomainCriterionInfo {
                        kind: "mulliken".into(),
                        cut: 1e-3,
                        smallest_included: Some(2.5e-3),
                        largest_excluded: 4e-4,
                        grid_points: 0,
                        norm_deviation: 0.0,
                    }),
                    cut_orthogonal: 1e-7,
                    cut_distant: 1e-6,
                    measure_full_space: false,
                    fit: "local".into(),
                    auxiliary: Some("cc-pVDZ-RIFIT".into()),
                    distant_pairs: 2,
                    distant_pair_correlation: -1.5e-7,
                    domain_mp2_correlation: -0.201,
                    orbital_domains: vec![vec![0, 1], vec![0, 2]],
                    work: PnoDomainWork {
                        transformation: 1,
                        fitting: 2,
                        domains: 3,
                        measurement: 0,
                        local_mp2: 4,
                        per_iteration: 5,
                        iterations_total: 50,
                        triples: 6,
                        canonical_ladder: 70,
                        mean_domain_paos: 12.5,
                        largest_domain_paos: 14,
                        mean_pnos: 8.0,
                        largest_pnos: 9,
                        mean_touching: 2.0,
                        largest_touching: 3,
                        coupled_spaces: 20,
                        contexts: 7,
                        mean_fitting_atoms: 2.5,
                        largest_fitting_atoms: 3,
                    },
                }),
            }),
        });
        let text = render(&r).expect("render");
        assert!(text.contains("| E(strong pairs) | `-0.2125000000` | Eh | |"));
        assert!(text.contains("| E(weak pairs, MP2) | `-0.0002000000` | Eh | |"));
        assert!(text.contains("| ΔE(PNO) | `-0.0004000000` | Eh | |"));
        assert!(
            text.contains("Pair natural orbitals: PNO-LCCSD(T) on dense integrals, at canonical")
        );
        assert!(text.contains(
            "Thresholds as used: T_CutPNO `3.33e-7`, T_CutPairs `1e-4` Eh, T_CutTNO `1e-9`, \
             singles at `0.03` of T_CutPNO. Localisation: Foster-Boys in `9` sweeps. `14` strong \
             and `1` weak pair; `11`–`19` pair natural orbitals per strong pair of `19` virtual \
             orbitals, `19` per singles space."
        ));
        assert!(text.contains(
            "Triples (`t0`): `30` evaluated, `5` skipped with a weak pair; largest off-diagonal \
             occupied Fock element `3.10e-1` Eh. **(T0) is an approximation to (T).**"
        ));
        assert!(text.contains(
            "| second-order pair natural orbitals | `-4.000e-4` | `0.000e0` | exact | restores \
             canonical MP2 |"
        ));
        assert!(text.contains("| weak pairs | `+0.000e0` | `2.000e-4` | heuristic |"));
        assert!(text.contains("The heuristic lines sum to `2.000e-4` Eh"));
        assert!(text.contains(
            "Domains: T_CutMKN `1e-3`, T_CutOrth `1e-7`, T_CutDistant `1e-6` Eh, fitted \
             locally over `cc-pVDZ-RIFIT` in `7` contexts of `2.5` atoms (largest `3`). `2` \
             distant pairs at `-1.500e-7` Eh by their dipole estimates; local MP2 in the \
             domains `-0.2010000000` Eh. Nearest decisions: smallest score kept `2.500e-3`, \
             largest left out `4.000e-4`."
        ));
        let mut overlap = r.clone();
        if let Some(domains) = overlap
            .coupled_cluster
            .as_mut()
            .and_then(|block| block.pno.as_mut())
            .and_then(|pno| pno.domains.as_mut())
        {
            domains.cut_mulliken = None;
            domains.criterion = Some(PnoDomainCriterionInfo {
                kind: "differential_overlap".into(),
                cut: 1e-2,
                smallest_included: Some(1.2e-2),
                largest_excluded: 8e-3,
                grid_points: 31_000,
                norm_deviation: 2e-8,
            });
        }
        let text = render(&overlap).expect("render");
        assert!(text.contains(
            "Domains: T_CutDO `1e-2` (differential overlap with the PAOs on `31000` grid points, \
             largest norm departure `2.0e-8`), T_CutOrth `1e-7`"
        ));
        assert!(!text.contains("T_CutMKN"));
        assert!(text.contains(
            "Work counted, not timed: `5` multiply-adds per CCSD evaluation (`50` in all) \
             against `70` for one canonical particle ladder; `6` for the triples."
        ));
    }

    /// A solvated result says which energy `E` is, reports the gas-phase
    /// energy and the free energy beside it in both units, and states what
    /// the model excludes; an embedded one splits the interaction, names the
    /// excluded self-energy and tabulates the reply at the charges. A result
    /// with neither block renders none of it.
    #[test]
    fn the_environment_blocks_render_their_energies_and_their_exclusions() {
        use crate::schema::result::{EmbeddingInfo, Exclusion, ReportedEnergy, SolvationInfo};

        let plain = render(&sample()).expect("render");
        for absent in ["Implicit solvent", "E(gas phase)", "Point-charge embedding"] {
            assert!(!plain.contains(absent), "{absent} rendered without a block");
        }

        let mut r = sample();
        r.solvation = Some(SolvationInfo {
            model: "cpcm".into(),
            dielectric: 78.39,
            screening_factor: 77.39 / 78.39,
            radius_scale: 1.2,
            frequency: 3,
            surface_elements: 190,
            cavity_area: 140.5,
            cavity_volume: 151.25,
            energy_reported: ReportedEnergy::Solvated,
            energy_solvated: -75.997_5,
            energy_gas: -75.984_25,
            gas_iterations: 11,
            gas_residual: 4e-9,
            free_energy_electrostatic: -0.013_25,
            reaction_field_energy: -0.015_5,
            surface_charge: 0.012_5,
            ideal_surface_charge: 0.0,
            gauss_defect: 0.012_5,
            non_electrostatic: Exclusion::Excluded,
            smd: None,
            solvent_name: None,
            solver: None,
            ief_diagonal: None,
            certificate: None,
            outlying: None,
            conductor: None,
            corrected: None,
            sccs: None,
        });
        let text = render(&r).expect("render");
        assert!(text.contains("| E(gas phase) | `-75.9842500000` | Eh | |"));
        assert!(text.contains("| ΔG(solv, electrostatic) | `-0.0132500000` | Eh | |"));
        assert!(text.contains("| E(reaction field) | `-0.0155000000` | Eh | |"));
        assert!(text.contains(
            "Implicit solvent (C-PCM, ε = 78.39, f(ε) = `0.987243`): **E and E(scf) are the \
             energy in solvent**"
        ));
        assert!(text.contains("`-0.01325000` Eh (`-8.315` kcal/mol)"));
        assert!(text.contains("converged in the same job in 11 iterations"));
        assert!(text.contains(
            "Cavity: van der Waals radii × 1.2, icosahedral frequency 3, 190 surface elements, \
             area `140.5000` Bohr², volume `151.2500` Bohr³."
        ));
        assert!(text.contains("(defect `1.25e-2` e; no outlying-charge correction is applied)"));
        assert!(text.contains(
            "Non-electrostatic solvation terms (cavitation, dispersion, repulsion) are excluded"
        ));
        r.solvation.as_mut().expect("block").model = "cosmo".into();
        assert!(
            render(&r)
                .expect("render")
                .contains("Implicit solvent (COSMO,")
        );

        let mut r = sample();
        r.embedding = Some(EmbeddingInfo {
            schema: "qemicore.embedding/1".into(),
            charges: 14,
            total_charge: -0.5,
            electronic: 0.25,
            nuclear: -0.125,
            interaction: 0.125,
            charge_self_energy: Exclusion::Excluded,
            potential: vec![0.5; 14],
            field: vec![[0.0, 0.0, 0.25]; 14],
            forces_on_charges: vec![[0.0, 0.0, -0.125]; 14],
        });
        let text = render(&r).expect("render");
        assert!(text.contains("| E(molecule–charges) | `0.1250000000` | Eh | |"));
        assert!(text.contains(
            "Point-charge embedding (14 external charges, total `-0.500000` e; contract \
             `qemicore.embedding/1`): **E and E(scf) include the molecule–charge interaction** \
             `0.1250000000` Eh — electrons `0.2500000000` Eh, nuclei `-0.1250000000` Eh."
        ));
        assert!(
            text.contains(
                "The Coulomb energy of the external charges with one another is excluded."
            )
        );
        assert!(text.contains(
            "| 12 | `+0.50000000` | `+0.00000000` `+0.00000000` `+0.25000000` | `+0.00000000` \
             `+0.00000000` `-0.12500000` |"
        ));
        assert!(!text.contains("| 13 | `"));
        assert!(text.contains("The first 12 of 14 charges are shown"));
    }
}
