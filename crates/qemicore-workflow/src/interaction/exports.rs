//! Actual full-reference artifacts with independent parent-funded ownership.
use super::{Ctx, Input, Result, invalid, reference::State};
use crate::{
    cubes,
    execute::{Exports, Flavour},
    settings::Resolved,
};
use qemicore_basis::BasisSet;
use qemicore_mol::Molecule;
use qemicore_props::{
    cube::{CubeGrid, DEFAULT_PADDING, DEFAULT_SPACING},
    molden,
};
use qemicore_tensor::dense::Matrix;

pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "requests": ["task.cubes", "task.molden"],
        "result": "separate workflow artifacts",
        "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "properties": ["energy", "resource", "polarizability", "gradient", "optimize", "frequencies"],
        "cube_fields": [
            "density", "spin-density", "esp", "homo", "lumo", "mo:N",
            "alpha-homo", "alpha-lumo", "beta-homo", "beta-lumo", "alpha:N", "beta:N"
        ],
        "spin_density": "actual full reference alpha-minus-beta electron-number density, e/bohr^3; zero for restricted closed shells; not magnetization",
        "orbital_cube_reference": "RHF, UHF and ROHF, each by its own spelling; no default spin",
        "orbital_cube_spellings": {
            "RHF": "homo, lumo, mo:N; the one doubly occupied set",
            "UHF": "alpha-homo, alpha-lumo, beta-homo, beta-lumo, alpha:N, beta:N; each spin's own set",
            "ROHF": "mo:N on the one shared spatial set; alpha-homo, alpha-lumo, beta-homo, beta-lumo by occupation; energies, and the mixing of orbitals within the doubly occupied and virtual blocks, from the selected native ROHF convention"
        },
        "orbital_cube_refusals": "before any SCF: a spelling of another reference, a HOMO of a spin with no electrons, a LUMO of a spin whose electrons fill the basis, an index of zero or past the basis",
        "orbital_indexing": "one-based",
        "density": "full retained SCF reference; alpha plus beta for open shells",
        "orbital_frame": "full canonical SCF reference, not localized or active-space orbitals",
        "molden_restrictions": "angular momentum through g; one pure/Cartesian convention per d/f/g angular momentum",
        "molden_spin_sets": {
            "RHF": "Alpha; occupations 2/0",
            "UHF": "Alpha and Beta; occupations 1/0 per spin",
            "ROHF": "Alpha spatial set; occupations 2/1/0; selected native ROHF energies"
        },
        "max_cube_fields": 132, "max_field_name_bytes": 32,
        "max_grid_points": 20_000_000,
        "grid_spacing_bohr": DEFAULT_SPACING, "grid_padding_bohr": DEFAULT_PADDING,
        "fixed_output_owners": 1,
        "automatic_family": {
            "properties": ["resource"], "artifacts": "actual selected candidate",
            "retained_output_owners": 2
        },
        "memory": "parent-funded logical quota through workflow handoff; returned artifacts caller-owned",
        "cache": "bypass", "cache_audit": false,
        "open_shell_orbital_cubes": true, "additional_scf": false,
        "correlated_density": false, "failure_partial_payload": false,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false
    })
}

#[derive(Debug, Default)]
pub(super) struct Plan {
    pub bytes: u64,
    scratch: u64,
    grid: Option<CubeGrid>,
}

/// Original native inputs are borrowed; only a spin-summed density and up to
/// two occupation vectors are additional. Both rendered outputs remain live.
/// An open-shell orbital cube borrows the retained spin sets as they are, so a
/// spin-labelled field is priced exactly as a plain one.
pub(super) fn plan(
    ctx: &Ctx,
    resolved: &Resolved,
    mol: &Molecule,
    basis: &BasisSet,
    flavour: Flavour,
) -> Result<Plan> {
    ctx.check_cancelled()?;
    if resolved.cubes.is_empty() && !resolved.molden {
        return Ok(Plan::default());
    }
    // One family of names per reference, decided from the method and the
    // electron count alone: a plain name on two spin sets, or a spin-labelled
    // one on a closed shell, is refused here and never reaches the retained SCF.
    let occupation = mol.occupation()?;
    cubes::admit(
        &resolved.cubes,
        flavour.into(),
        [occupation.alpha, occupation.beta],
    )?;
    let n = basis.n_functions();
    if resolved.cubes.iter().any(|field| {
        matches!(
            field,
            cubes::Field::Orbital(index)
            | cubes::Field::SpinOrbital(_, cubes::Which::Index(index))
                if *index == 0 || *index > n
        )
    }) {
        return Err(invalid(
            "retained orbital cube index is outside the full AO basis",
        ));
    }
    // The same count settles a LUMO: a spin whose electrons fill every
    // function has no virtual orbital, and that too is known before the SCF.
    cubes::admit_in_basis(
        &resolved.cubes,
        flavour.into(),
        [occupation.alpha, occupation.beta],
        n,
    )?;
    let mut bytes = 0;
    let grid = if resolved.cubes.is_empty() {
        None
    } else {
        let grid = CubeGrid::around(mol, DEFAULT_SPACING, DEFAULT_PADDING)?;
        bytes = cubes::workspace_bytes(ctx, mol, basis, &resolved.cubes, &grid)?;
        Some(grid)
    };
    if resolved.molden {
        let orbitals = n
            .checked_mul(if flavour == Flavour::Uhf { 2 } else { 1 })
            .ok_or_else(|| invalid("retained export orbital count overflow"))?;
        bytes = add(
            bytes,
            molden::text_workspace_bytes_for_orbitals(ctx, mol, basis, orbitals, 5)?,
        )?;
    }
    let n = u64::try_from(n).map_err(|_| invalid("retained export shape overflow"))?;
    // Include overlapping vector growth, not just the final matrix/vector sizes.
    let mut scratch = add(
        n.checked_mul(n)
            .and_then(|v| v.checked_mul(24))
            .ok_or_else(|| invalid("retained export density overflow"))?,
        add(
            n.checked_mul(48)
                .ok_or_else(|| invalid("retained export occupation overflow"))?,
            4096,
        )?,
    )?;
    if resolved.cubes.contains(&cubes::Field::SpinDensity) && flavour != Flavour::Rhf {
        scratch = add(
            scratch,
            cubes::SpinDifference::workspace_bytes(basis.n_functions())?,
        )?;
    }
    Ok(Plan {
        bytes: add(bytes, scratch)?,
        scratch,
        grid,
    })
}

pub(super) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|v| isize::try_from(*v).is_ok())
        .ok_or_else(|| invalid("retained export workspace overflow"))
}

/// Bound unknown final geometry using the existing native cube domain. The
/// one-dimensional grid is a storage-only shape, never sampled or rendered.
/// Molden's quote already covers all finite coordinates and fixed basis shape.
pub(super) fn geometry_bound_bytes(ctx: &Ctx, input: &Input<'_>) -> Result<u64> {
    ctx.check_cancelled()?;
    let Some(grid) = &input.exports.grid else {
        return Ok(input.exports.bytes);
    };
    let old = cubes::workspace_bytes(ctx, &input.mol, &input.basis, &input.resolved.cubes, grid)?;
    let maximum = CubeGrid {
        origin: [0.; 3],
        spacing: [DEFAULT_SPACING; 3],
        counts: [qemicore_props::cube::MAX_POINTS, 1, 1],
    };
    let bound = cubes::workspace_bytes(
        ctx,
        &input.mol,
        &input.basis,
        &input.resolved.cubes,
        &maximum,
    )?;
    add(
        input
            .exports
            .bytes
            .checked_sub(old)
            .ok_or_else(|| invalid("invalid starting export envelope"))?,
        bound,
    )
}

#[derive(Debug, Default)]
pub(super) struct Owned {
    cubes: Option<cubes::OwnedCubes>,
    molden: Option<molden::OwnedMolden>,
    // Drop every output and its child reservation before releasing this owner.
    _memory: Option<Ctx>,
}

impl Owned {
    /// Bind artifact bytes while their independent owners remain live.
    pub(super) fn hash(&self, ctx: &Ctx) -> Result<String> {
        hash_parts(
            ctx,
            self.cubes.as_ref().map_or(&[], |c| c.files()),
            self.molden
                .as_ref()
                .map(qemicore_props::molden::OwnedMolden::as_str),
        )
    }
    /// Only the outer workflow return transfers files into caller-owned storage.
    pub(super) fn into_exports(self) -> Exports {
        Exports {
            cubes: self
                .cubes
                .map(cubes::OwnedCubes::into_files)
                .unwrap_or_default(),
            molden: self.molden.map(molden::OwnedMolden::into_text),
            // Refused at the door on a retained-interaction job.
            fcidump: None,
            ..Exports::default()
        }
    }
}

/// Streaming file-byte protocol, not bounded typed-JSON serialization. Native
/// artifact admission limits sizes; hashing never clones or concatenates text.
pub(super) fn hash_parts(
    ctx: &Ctx,
    cubes: &[crate::cubes::CubeFile],
    molden: Option<&str>,
) -> Result<String> {
    let mut hash = blake3::Hasher::new();
    hash.update(b"qemicore-retained-optimization-artifacts/1\0");
    hash.update(&(cubes.len() as u64).to_le_bytes());
    let mut text = |value: &str| -> Result<()> {
        hash.update(&(value.len() as u64).to_le_bytes());
        for bytes in value.as_bytes().chunks(65_536) {
            ctx.check_cancelled()?;
            hash.update(bytes);
        }
        Ok(())
    };
    for cube in cubes {
        text(&cube.name)?;
        text(&cube.contents)?;
    }
    if let Some(molden) = molden {
        text(molden)?;
    }
    hash.update(&[u8::from(molden.is_some())]);
    ctx.check_cancelled()?;
    Ok(hash.finalize().to_hex().to_string())
}

/// `ctx` must be the outer parent, not the provider's lexical/unfunded child or
/// a transient family consumer. This reservation survives both of those scopes.
#[allow(clippy::too_many_lines)] // Three explicit native spin conventions; no state reconstruction.
pub(super) fn render(ctx: &Ctx, input: &Input<'_>, state: &State) -> Result<Owned> {
    ctx.check_cancelled()?;
    let plan = &input.exports;
    if plan.bytes == 0 {
        return Ok(Owned::default());
    }
    let memory = ctx.reserve_memory(plan.bytes)?;
    let stage = memory.stage("interaction/exports");
    let scratch = stage.reserve_memory(plan.scratch)?;
    let n = input.basis.n_functions();
    let mut cubes = None;
    let mut molden = None;
    match state {
        State::Restricted(s) => {
            validate_columns(n, &s.coefficients, s.n_occupied)?;
            if let Some(grid) = &plan.grid {
                cubes = Some(crate::cubes::render_owned_with_spin(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &s.density,
                    Some(crate::cubes::SpinDensity::ClosedShell),
                    Some(crate::cubes::Orbitals {
                        coefficients: &s.coefficients,
                        energies: &s.orbital_energies,
                        occupied: s.n_occupied,
                    }),
                    &input.resolved.cubes,
                    grid,
                )?);
            }
            if input.resolved.molden {
                let occupations = occupations(s.coefficients.cols(), s.n_occupied, s.n_occupied);
                molden = Some(qemicore_props::molden::write_owned(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &[qemicore_props::molden::OrbitalSet {
                        spin: "Alpha",
                        coefficients: &s.coefficients,
                        energies: &s.orbital_energies,
                        occupations: &occupations,
                    }],
                )?);
            }
        }
        State::Unrestricted(s) => {
            validate_columns(n, &s.alpha.coefficients, s.alpha.n_occupied)?;
            validate_columns(n, &s.beta.coefficients, s.beta.n_occupied)?;
            if let Some(grid) = &plan.grid {
                let density = s.alpha.density.axpy(1., &s.beta.density)?;
                let spin = input
                    .resolved
                    .cubes
                    .contains(&cubes::Field::SpinDensity)
                    .then(|| {
                        cubes::SpinDifference::new(&scratch, &s.alpha.density, &s.beta.density)
                    })
                    .transpose()?;
                cubes = Some(crate::cubes::render_owned_with_orbitals(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &density,
                    spin.as_ref()
                        .map(|spin| cubes::SpinDensity::Difference(&spin.density)),
                    Some(cubes::OrbitalSource::Unrestricted {
                        alpha: cubes::Orbitals {
                            coefficients: &s.alpha.coefficients,
                            energies: &s.alpha.orbital_energies,
                            occupied: s.alpha.n_occupied,
                        },
                        beta: cubes::Orbitals {
                            coefficients: &s.beta.coefficients,
                            energies: &s.beta.orbital_energies,
                            occupied: s.beta.n_occupied,
                        },
                    }),
                    &input.resolved.cubes,
                    grid,
                )?);
            }
            if input.resolved.molden {
                let alpha = occupations(s.alpha.coefficients.cols(), s.alpha.n_occupied, 0);
                let beta = occupations(s.beta.coefficients.cols(), s.beta.n_occupied, 0);
                molden = Some(qemicore_props::molden::write_owned(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &[
                        qemicore_props::molden::OrbitalSet {
                            spin: "Alpha",
                            coefficients: &s.alpha.coefficients,
                            energies: &s.alpha.orbital_energies,
                            occupations: &alpha,
                        },
                        qemicore_props::molden::OrbitalSet {
                            spin: "Beta",
                            coefficients: &s.beta.coefficients,
                            energies: &s.beta.orbital_energies,
                            occupations: &beta,
                        },
                    ],
                )?);
            }
        }
        State::Rohf(s) => {
            validate_columns(n, &s.coefficients, s.occupation.alpha)?;
            if s.occupation.beta > s.occupation.alpha {
                return Err(invalid("invalid retained ROHF occupation"));
            }
            if let Some(grid) = &plan.grid {
                let density = s.density_alpha.axpy(1., &s.density_beta)?;
                let spin = input
                    .resolved
                    .cubes
                    .contains(&cubes::Field::SpinDensity)
                    .then(|| {
                        cubes::SpinDifference::new(&scratch, &s.density_alpha, &s.density_beta)
                    })
                    .transpose()?;
                cubes = Some(crate::cubes::render_owned_with_orbitals(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &density,
                    spin.as_ref()
                        .map(|spin| cubes::SpinDensity::Difference(&spin.density)),
                    // The one spatial set Molden is given below, with both
                    // occupied counts rather than a 2/1/0 row to read them from.
                    Some(cubes::OrbitalSource::RestrictedOpen {
                        coefficients: &s.coefficients,
                        energies: &s.orbital_energies,
                        alpha: s.occupation.alpha,
                        beta: s.occupation.beta,
                    }),
                    &input.resolved.cubes,
                    grid,
                )?);
            }
            if input.resolved.molden {
                let occupations =
                    occupations(s.coefficients.cols(), s.occupation.alpha, s.occupation.beta);
                molden = Some(qemicore_props::molden::write_owned(
                    &stage,
                    &input.mol,
                    &input.basis,
                    &[qemicore_props::molden::OrbitalSet {
                        spin: "Alpha",
                        coefficients: &s.coefficients,
                        energies: &s.orbital_energies,
                        occupations: &occupations,
                    }],
                )?);
            }
        }
    }
    stage.check_cancelled()?;
    drop(scratch);
    drop(stage);
    Ok(Owned {
        cubes,
        molden,
        _memory: Some(memory),
    })
}

fn validate_columns(n: usize, coefficients: &Matrix<f64>, occupied: usize) -> Result<()> {
    if coefficients.rows() != n || coefficients.cols() > n || occupied > coefficients.cols() {
        Err(invalid(
            "retained export orbitals exceed the admitted native basis",
        ))
    } else {
        Ok(())
    }
}

fn occupations(columns: usize, alpha: usize, beta: usize) -> Vec<f64> {
    (0..columns)
        .map(|i| f64::from(u8::from(i < alpha)) + f64::from(u8::from(i < beta)))
        .collect()
}

#[cfg(test)]
mod tests;
