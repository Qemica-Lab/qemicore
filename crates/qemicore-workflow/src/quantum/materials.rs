//! Records of plane-wave and Wannier files, for the convert verb.
//!
//! Every reader is a method module of `qemicore_interop::materials` with its
//! own card, and returns a plain structure that is not serialisable. This
//! file writes each structure out as JSON **member for member, under the
//! reader's own member names**, so the reader's documentation is the
//! record's: `energies_ev` is in electronvolts and `position_bohr` in bohr
//! because that is what the member is called there. Nothing is converted,
//! reordered or left out, with three additions that the readers themselves
//! define as methods of a `CHGCAR` — `lattice_angstrom`,
//! `cell_volume_angstrom3` and `electrons` — and one conventions for the
//! enumerations, which are written as the lower-case name of the variant
//! (with its value beside it where it carries one).
//!
//! A value the reader holds as optional is `null` when the file does not
//! have it.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_interop::materials::wannier90::{self, LengthUnit, amn, eig, hr, mmn, win};
use qemicore_interop::materials::{chgcar, outcar, qe_xml, vasprun};
use serde_json::{Value, json};

use super::Format;

fn structure(structure: &vasprun::Structure) -> Value {
    json!({
        "lattice_angstrom": structure.lattice_angstrom,
        "positions_fractional": structure.positions_fractional,
    })
}

fn vasprun_record(file: &vasprun::Vasprun) -> Value {
    let step = file.final_step.as_ref().map(|step| {
        json!({
            "structure": step.structure.as_ref().map(structure),
            "forces_ev_per_angstrom": step.forces_ev_per_angstrom,
            "stress_kb": step.stress_kb,
            "energies_ev": step.energies_ev.iter().map(|energy| json!({
                "name": energy.name,
                "value_ev": energy.value_ev,
            })).collect::<Vec<_>>(),
            "eigenvalues": step.eigenvalues.as_ref().map(|e| json!({
                "spins": e.spins,
                "kpoints": e.kpoints,
                "bands": e.bands,
                "energies_ev": e.energies_ev,
                "occupations": e.occupations,
            })),
            "fermi_energy_ev": step.fermi_energy_ev,
        })
    });
    json!({
        "species": file.species.iter().map(|species| json!({
            "element": species.element,
            "atoms": species.atoms,
            "mass_u": species.mass_u,
            "valence_electrons": species.valence_electrons,
            "pseudopotential": species.pseudopotential,
        })).collect::<Vec<_>>(),
        "atoms": file.atoms.iter().map(|atom| json!({
            "element": atom.element,
            "species": atom.species,
        })).collect::<Vec<_>>(),
        "final_structure": structure(&file.final_structure),
        "kpoints": file.kpoints,
        "kpoint_weights": file.kpoint_weights,
        "parameters": {
            "ispin": file.parameters.ispin,
            "noncollinear": file.parameters.noncollinear,
            "nbands": file.parameters.nbands,
            "nelect": file.parameters.nelect,
        },
        "ionic_steps": file.ionic_steps,
        "final_step": step,
    })
}

fn outcar_record(file: &outcar::Outcar) -> Value {
    json!({
        "ionic_steps": file.ionic_steps,
        "force_tables": file.force_tables,
        "stress_blocks": file.stress_blocks,
        "energies": file.energies.map(|energies| json!({
            "line": energies.line,
            "free_energy_toten_ev": energies.free_energy_toten_ev,
            "energy_without_entropy_ev": energies.energy_without_entropy_ev,
            "energy_sigma_to_zero_ev": energies.energy_sigma_to_zero_ev,
        })),
        "forces": file.forces.as_ref().map(|forces| json!({
            "line": forces.line,
            "positions_angstrom": forces.positions_angstrom,
            "total_force_ev_per_angstrom": forces.total_force_ev_per_angstrom,
            "total_drift_ev_per_angstrom": forces.total_drift_ev_per_angstrom,
        })),
        "stress": file.stress.map(|stress| json!({
            "line": stress.line,
            "total_ev": stress.total_ev,
            "in_kb": stress.in_kb,
        })),
        "pressure": file.pressure.map(|pressure| json!({
            "line": pressure.line,
            "external_pressure_kb": pressure.external_pressure_kb,
            "pulay_stress_kb": pressure.pulay_stress_kb,
        })),
        "flags": file.flags,
    })
}

fn chgcar_record(file: &chgcar::Chgcar) -> Value {
    let scaling = match file.scaling {
        chgcar::Scaling::Uniform(factor) => json!({"kind": "uniform", "value": factor}),
        chgcar::Scaling::TargetVolume(volume) => {
            json!({"kind": "target_volume", "value": volume})
        }
        chgcar::Scaling::PerAxis(factors) => json!({"kind": "per_axis", "value": factors}),
    };
    json!({
        "comment": file.comment,
        "scaling": scaling,
        "lattice_as_written": file.lattice_as_written,
        "species": file.species,
        "counts": file.counts,
        "coordinate_mode": match file.coordinate_mode {
            chgcar::CoordinateMode::Direct => "direct",
            chgcar::CoordinateMode::Cartesian => "cartesian",
        },
        "positions_as_written": file.positions_as_written,
        "selective_dynamics": file.selective_dynamics,
        "grid": file.grid,
        "density_times_volume": file.density_times_volume,
        "unread_tail": file.unread_tail.map(|tail| json!({
            "first_line": tail.first_line,
            "lines": tail.lines,
        })),
        "lattice_angstrom": file.lattice_angstrom(),
        "cell_volume_angstrom3": file.cell_volume_angstrom3(),
        "electrons": file.electrons(),
    })
}

fn qe_record(file: &qe_xml::QeXml) -> Value {
    let bands = &file.bands;
    json!({
        "units": file.units,
        "steps": file.steps,
        "scf_converged": file.scf_converged,
        "optimization_converged": file.optimization_converged,
        "species": file.species.iter().map(|species| json!({
            "name": species.name,
            "pseudo_file": species.pseudo_file,
        })).collect::<Vec<_>>(),
        "alat_bohr": file.alat_bohr,
        "cell_bohr": file.cell_bohr,
        "atoms": file.atoms.iter().map(|atom| json!({
            "name": atom.name,
            "position_bohr": atom.position_bohr,
        })).collect::<Vec<_>>(),
        "total_energy_hartree": file.total_energy_hartree,
        "energy_terms_hartree": file.energy_terms_hartree.iter().map(|term| json!({
            "name": term.name,
            "value_hartree": term.value_hartree,
        })).collect::<Vec<_>>(),
        "bands": {
            "lsda": bands.lsda,
            "noncolin": bands.noncolin,
            "spinorbit": bands.spinorbit,
            "nbnd": bands.nbnd,
            "nbnd_up": bands.nbnd_up,
            "nbnd_dw": bands.nbnd_dw,
            "nelec": bands.nelec,
            "fermi_energy_hartree": bands.fermi_energy_hartree,
            "highest_occupied_level_hartree": bands.highest_occupied_level_hartree,
            "lowest_unoccupied_level_hartree": bands.lowest_unoccupied_level_hartree,
            "two_fermi_energies_hartree": bands.two_fermi_energies_hartree,
            "occupations_kind": bands.occupations_kind,
            "values_per_kpoint": bands.values_per_kpoint,
            "kpoints": bands.kpoints.iter().map(|kpoint| json!({
                "coordinates": kpoint.coordinates,
                "weight": kpoint.weight,
                "eigenvalues_hartree": kpoint.eigenvalues_hartree,
                "occupations": kpoint.occupations,
            })).collect::<Vec<_>>(),
        },
        "forces_hartree_per_bohr": file.forces_hartree_per_bohr,
    })
}

const fn unit(unit: LengthUnit) -> &'static str {
    match unit {
        LengthUnit::Angstrom => "angstrom",
        LengthUnit::Bohr => "bohr",
    }
}

fn win_record(file: &win::Win) -> Value {
    json!({
        "num_wann": file.num_wann,
        "num_bands": file.num_bands,
        "mp_grid": file.mp_grid,
        "unit_cell": file.unit_cell.map(|cell| json!({
            "unit": unit(cell.unit),
            "vectors": cell.vectors,
        })),
        "atoms": file.atoms.as_ref().map(|atoms| json!({
            "coordinates": match atoms.coordinates {
                win::Coordinates::Fractional => json!({"kind": "fractional"}),
                win::Coordinates::Cartesian(length) => {
                    json!({"kind": "cartesian", "unit": unit(length)})
                }
            },
            "sites": atoms.sites.iter().map(|site| json!({
                "symbol": site.symbol,
                "position": site.position,
            })).collect::<Vec<_>>(),
        })),
        "kpoints": file.kpoints,
        "projections": file.projections,
        "unread": file.unread.iter().map(|unread| json!({
            "line": unread.line,
            "keyword": unread.keyword,
            "value": unread.value,
            "block": unread.block,
        })).collect::<Vec<_>>(),
    })
}

fn mmn_record(file: &mmn::Mmn) -> Value {
    json!({
        "comment": file.comment,
        "num_bands": file.num_bands,
        "num_kpts": file.num_kpts,
        "nntot": file.nntot,
        "blocks": file.blocks.iter().map(|block| json!({
            "k": block.k,
            "neighbour": block.neighbour,
            "g": block.g,
            "overlap": block.overlap,
        })).collect::<Vec<_>>(),
    })
}

fn amn_record(file: &amn::Amn) -> Value {
    json!({
        "comment": file.comment,
        "num_bands": file.num_bands,
        "num_kpts": file.num_kpts,
        "num_wann": file.num_wann,
        "projections": file.projections,
    })
}

fn hr_record(file: &hr::Hr) -> Value {
    json!({
        "comment": file.comment,
        "num_wann": file.num_wann,
        "vectors": file.vectors,
        "degeneracy": file.degeneracy,
        "hoppings_ev": file.hoppings_ev,
    })
}

/// Read `text` with the reader of `format` and write what it returned as a
/// record. The first member, `file`, names the format.
///
/// # Errors
/// Everything the reader refuses, unchanged; [`QError::Internal`] for a
/// format that is not a plane-wave or Wannier file, which the resolver does
/// not dispatch here.
pub(super) fn record(ctx: &Ctx, format: Format, text: &str) -> Result<Value> {
    ctx.check_cancelled()?;
    let mut record = match format {
        Format::Vasprun => vasprun_record(&vasprun::run(ctx, text)?),
        Format::Outcar => outcar_record(&outcar::run(ctx, text)?),
        Format::Chgcar => chgcar_record(&chgcar::run(ctx, text)?),
        Format::QeXml => qe_record(&qe_xml::run(ctx, text)?),
        Format::Wannier90Win => win_record(&wannier90::win::run(ctx, text)?),
        Format::Wannier90Eig => {
            let file = eig::run(ctx, text)?;
            json!({
                "num_kpts": file.num_kpts(),
                "num_bands": file.num_bands(),
                "energies_ev": file.energies_ev,
            })
        }
        Format::Wannier90Mmn => mmn_record(&mmn::run(ctx, text)?),
        Format::Wannier90Amn => amn_record(&amn::run(ctx, text)?),
        Format::Wannier90Hr => hr_record(&hr::run(ctx, text)?),
        other => {
            return Err(QError::Internal {
                location: "quantum::materials".into(),
                message: format!("{} was dispatched to the record writers", other.name()),
            });
        }
    };
    ctx.check_cancelled()?;
    if let Value::Object(members) = &mut record {
        members.insert("file".into(), format.name().into());
    }
    Ok(record)
}
