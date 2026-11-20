//! Cube and Molden files of a spin-free one-electron X2C reference.
//!
//! An X2C calculation has two pictures of the same electrons, and a file has
//! to say which one it holds.
//!
//! **Densities are picture-changed.** The `density` cube is the scalar
//! restricted-kinetic-balance density at fixed decoupling,
//! [`qemicore_props::x2c::density`]: the large-component term plus the
//! small-component gradient terms, sampled in the primitive basis the
//! decoupling was done in. It is the field the X2C Bader populations integrate
//! and the density the picture-changed dipole and quadrupole belong to. The
//! *untransformed* density — the contracted orbitals squared, which is what the
//! SCF iterates on and what the Kohn–Sham functional is evaluated with — is a
//! different function near a nucleus. It is not exported under any name: one
//! `density.cube` per job, and it is the picture-changed one.
//!
//! **`spin-density`** is the same evaluator applied to the alpha-minus-beta
//! matrix, which by linearity is the difference of the two picture-changed
//! spin densities of the collinear determinant. It is a signed scalar channel
//! and the file says it is not a four-component spin observable. A closed
//! shell writes exact zeros.
//!
//! **Orbitals are not picture-changed.** A picture-changed orbital is four
//! channels, not one signed amplitude, so there is no scalar field to put in
//! a cube. What an orbital cube and the Molden file hold are the orbitals of
//! the decoupled Hamiltonian in the contracted basis — the coefficients the
//! SCF returned. Their squares do *not* sum to `density.cube`, and each file
//! says so. They are named and refused exactly as an ordinary job's are, by
//! [`crate::cubes`].
//!
//! # What is refused
//!
//! An `esp` cube: the potential of the picture-changed density needs the
//! picture-changed Coulomb operator, which this build does not have, and the
//! potential of the untransformed density would be the other picture under
//! this one's name. Files on a gradient, optimization, frequency or resource
//! job.

use super::{Input, invalid};
use crate::cubes::{
    self, CubeFile, Field,
    reference::{self as shared, Rendered},
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, schema::job::JobSpec};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_ints::relativistic::x2c::{MAX_AOS, MolecularHamiltonian};
use qemicore_mol::{Molecule, Point};
use qemicore_props::{
    cube::{CubeGrid, DEFAULT_PADDING, DEFAULT_SPACING},
    molden,
    x2c::density::{self, Density},
};
use qemicore_tensor::dense::Matrix;

pub(super) use shared::{Plan, Reference, requested};

/// Named in an internal error about this route's files.
pub(super) const LOCATION: &str = "x2c::exports";
/// The progress stage the files are drawn in.
const STAGE: &str = "x2c/exports";
/// Points sampled per pass; bounds the typed-coordinate buffer.
const CHUNK: usize = 8192;
/// Appended to the plan rationale of a job that asks for files.
pub(super) const RATIONALE: &str = "; cube and Molden exports of the returned reference: picture-changed scalar density at fixed decoupling, orbitals of the decoupled Hamiltonian in the contracted basis without picture change; no four-component spinors, untransformed-density or electrostatic-potential cube";

const POTENTIAL: &str = "an \"esp\" cube is not available on an X2C job: the potential of the \
     picture-changed density needs the picture-changed Coulomb operator, which this build \
     does not have, and the potential of the untransformed density would be a different \
     picture under the same name. \"density\", \"spin-density\" and the orbital fields are \
     available";

const DENSITY_NOTE: &str = "electron density, e/bohr^3; spin-free one-electron X2C \
     picture-changed scalar density at fixed decoupling (sf-x2c-rkb-scalar-density/1), the \
     field the X2C Bader populations integrate; not the untransformed two-component AO \
     density, which this build does not export";
const SPIN_NOTE: &str = "alpha-minus-beta electron-number density, e/bohr^3; not \
     magnetization; picture-changed scalar channel of the collinear two-component determinant \
     at fixed decoupling (sf-x2c-rkb-scalar-density/1), not a four-component spin observable";
const CLOSED_SPIN_NOTE: &str = "alpha-minus-beta electron-number density, e/bohr^3; not \
     magnetization; exactly zero for this closed-shell restricted X2C reference";
const ORBITAL_NOTE: &str = "; spin-free one-electron X2C orbital of the decoupled \
     two-component Hamiltonian in the contracted basis, without picture change: not a \
     four-component spinor, and the squares of these orbitals do not sum to the \
     picture-changed density.cube";
const MOLDEN_NOTE: &str = ": spin-free one-electron X2C orbitals of the decoupled two-component \
     Hamiltonian in the contracted basis, without picture change; not four-component spinors, \
     and their density is not the picture-changed density this build reports";

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "requests": ["task.cubes", "task.molden"],
        "result": "separate workflow artifacts",
        "methods": [super::METHOD, super::UHF_METHOD, super::ROHF_METHOD, super::RKS_METHOD, super::UKS_METHOD],
        "properties": shared::PROPERTIES,
        "cube_fields": [
            "density", "spin-density", "homo", "lumo", "mo:N",
            "alpha-homo", "alpha-lumo", "beta-homo", "beta-lumo", "alpha:N", "beta:N"
        ],
        "density": "picture-changed scalar density at fixed decoupling, alpha plus beta; the field X2C Bader integrates",
        "density_convention": density::METHOD,
        "untransformed_density": false,
        "spin_density": "the same picture-changed evaluator on the alpha-minus-beta matrix of the collinear determinant; exact zeros for X2C-RHF/RKS; a signed scalar channel, not a four-component spin observable or magnetization",
        "orbitals": "orbitals of the decoupled two-component Hamiltonian in the contracted basis, without picture change; not four-component spinors; their squares do not sum to the density cube",
        "orbital_cube_spellings": {
            "X2C-RHF, X2C-RKS": "homo, lumo, mo:N; the one doubly occupied set",
            "X2C-UHF, X2C-UKS": "alpha-homo, alpha-lumo, beta-homo, beta-lumo, alpha:N, beta:N; each spin's own set",
            "X2C-ROHF": "mo:N on the one shared spatial set; alpha-homo, alpha-lumo, beta-homo, beta-lumo by occupation; energies, and the mixing within the doubly occupied and virtual blocks, from the selected ROHF convention"
        },
        "orbital_cube_refusals": "before any SCF: a spelling of another reference, a HOMO of a spin with no electrons, a LUMO of a spin whose electrons fill the basis, an index of zero or past the basis",
        "esp": false,
        "esp_refusal": "no picture-changed Coulomb operator; the untransformed potential is not exported under this name",
        "molden": "contracted basis and the decoupled-Hamiltonian orbitals; the title says they are not four-component spinors and carry no picture change",
        "molden_spin_sets": {
            "X2C-RHF, X2C-RKS": "Alpha; occupations 2/0",
            "X2C-UHF, X2C-UKS": "Alpha and Beta; occupations 1/0 per spin",
            "X2C-ROHF": "Alpha spatial set; occupations 2/1/0; selected effective-Fock energies"
        },
        "molden_restrictions": "angular momentum through g; one pure/Cartesian convention per d/f/g angular momentum",
        "max_cube_fields": shared::MAX_FIELDS, "max_field_name_bytes": shared::MAX_FIELD_BYTES,
        "max_grid_points": qemicore_props::cube::MAX_POINTS,
        "grid_spacing_bohr": DEFAULT_SPACING, "grid_padding_bohr": DEFAULT_PADDING,
        "memory": "parent-funded logical quota, admitted at planning and held through workflow handoff; returned artifacts caller-owned",
        "cache": "bypass", "cache_audit": false,
        "additional_scf": false, "two_electron_picture_change": false,
        "failure_partial_payload": false, "physical_accuracy_certified": false,
        "external_resources_required": false,
        "unsupported": [
            "esp cubes",
            "untransformed-density cubes",
            "exports on gradient, optimize, frequencies and resource jobs",
            "fchk and other wavefunction-file formats"
        ]
    })
}

/// Validate the request and write the canonical field names into the identity.
pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if let Some(request) = shared::request(spec, "X2C", POTENTIAL)? {
        spec.task.cubes = request.fields.iter().map(|f| f.name()).collect();
    }
    Ok(())
}

fn kind(spec: &JobSpec) -> cubes::Reference {
    if super::restricted_open(spec) {
        cubes::Reference::RestrictedOpen
    } else if super::unrestricted(spec) {
        cubes::Reference::Unrestricted
    } else {
        cubes::Reference::ClosedShell
    }
}

/// Admit the request against the reference and price its storage.
///
/// Orbital spellings and indices are checked by the function an ordinary job
/// uses, from the method, the electron count and the contracted basis. The two
/// density fields are sampled here rather than by the shared renderer, so
/// their storage is quoted here: the values, one coordinate chunk, the
/// primitive sampler's fixed allowance and the text.
pub(super) fn plan(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, basis: &BasisSet) -> Result<Plan> {
    ctx.check_cancelled()?;
    let Some(request) = shared::request(spec, "X2C", POTENTIAL)? else {
        return Ok(Plan::default());
    };
    let kind = kind(spec);
    let occupation = mol.occupation()?;
    let occupied = [occupation.alpha, occupation.beta];
    let functions = basis.n_functions();
    cubes::admit_in_basis(&request.fields, kind, occupied, functions)?;
    let overflow = || invalid("exports", "X2C export workspace overflow");
    let mut bytes = 0;
    let grid = if request.fields.is_empty() {
        None
    } else {
        let grid = CubeGrid::around(mol, DEFAULT_SPACING, DEFAULT_PADDING)?;
        let orbitals: Vec<Field> = request
            .fields
            .iter()
            .copied()
            .filter(|f| f.needs_orbitals())
            .collect();
        let sampled =
            u64::try_from(request.fields.len() - orbitals.len()).map_err(|_| overflow())?;
        bytes = shared::add(
            cubes::workspace_bytes(ctx, mol, basis, &orbitals, &grid)?,
            shared::relabel_bytes(mol, basis, &grid, request.fields.len())?,
        )?;
        if sampled > 0 {
            let points = u64::try_from(grid.len()).map_err(|_| overflow())?;
            let chunk = u64::try_from(CHUNK.min(grid.len()) * size_of::<Point>())
                .map_err(|_| overflow())?;
            // The same text quote that relabelling uses, per sampled field,
            // over the values and the sampler's primitive-basis preparation.
            let text = shared::relabel_bytes(mol, basis, &grid, 1)?;
            let sampling = points
                .checked_mul(8)
                .and_then(|v| v.checked_add(chunk))
                .and_then(|v| v.checked_add(crate::bader::x2c::PREPARATION_BYTES))
                .and_then(|v| v.checked_add(density::WORKSPACE_BYTES))
                .ok_or_else(overflow)?;
            bytes = shared::add(
                bytes,
                shared::add(sampled.checked_mul(text).ok_or_else(overflow)?, sampling)?,
            )?;
        }
        Some(grid)
    };
    if request.molden {
        let sets = Plan::molden_sets(kind);
        bytes = shared::add(bytes, shared::molden_bytes(ctx, mol, basis, sets)?)?;
    }
    let scratch = shared::scratch_bytes(
        functions,
        kind != cubes::Reference::ClosedShell && request.fields.contains(&Field::SpinDensity),
    )?;
    ctx.check_cancelled()?;
    Plan::admitted(request, kind, occupied, grid, bytes, scratch)
}

/// Render the requested files from the converged reference and its
/// Hamiltonian.
///
/// The files stay with the plan, under their own reservation, until
/// [`Plan::take`]. An error fails the job rather than dropping a file.
pub(super) fn record(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &MolecularHamiltonian<'_>,
    reference: Reference<'_>,
) -> Result<()> {
    let plan = &input.exports;
    let Some(kind) = plan.kind else {
        return Ok(());
    };
    ctx.check_cancelled()?;
    let (mol, basis) = (&input.mol, &input.basis);
    reference.admitted(kind, plan.occupied, basis.n_functions())?;
    let memory = ctx.reserve_memory(plan.bytes)?;
    let stage = memory.stage(STAGE);
    let scratch = stage.reserve_memory(plan.scratch)?;
    let mut files = Vec::with_capacity(plan.fields.len());
    if let Some(grid) = &plan.grid {
        let total = reference.total()?;
        let difference = reference.difference(&scratch, &plan.fields)?;
        let electrons = plan.occupied[0] + plan.occupied[1];
        let unpaired = plan.occupied[0].abs_diff(plan.occupied[1]);
        for field in &plan.fields {
            stage.check_cancelled()?;
            let file = match field {
                Field::Density => sampled(
                    *field,
                    basis,
                    mol,
                    grid,
                    &picture_changed(&stage, mol, h, &total, electrons, grid)?,
                    DENSITY_NOTE,
                )?,
                Field::SpinDensity => match &difference {
                    Some(difference) => sampled(
                        *field,
                        basis,
                        mol,
                        grid,
                        &picture_changed(&stage, mol, h, &difference.density, unpaired, grid)?,
                        SPIN_NOTE,
                    )?,
                    None if reference.closed_shell() => sampled(
                        *field,
                        basis,
                        mol,
                        grid,
                        &vec![0.; grid.len()],
                        CLOSED_SPIN_NOTE,
                    )?,
                    None => return Err(unadmitted()),
                },
                Field::Potential => return Err(unadmitted()),
                orbital => {
                    // One field at a time keeps the files in the order asked
                    // for; the density argument is shape-checked and not read.
                    let mut drawn = cubes::render_owned_with_orbitals(
                        &stage,
                        mol,
                        basis,
                        &total,
                        None,
                        Some(reference.orbitals),
                        std::slice::from_ref(orbital),
                        grid,
                    )?
                    .into_files();
                    let (Some(mut file), None) = (drawn.pop(), drawn.pop()) else {
                        return Err(unadmitted());
                    };
                    shared::relabel(&mut file, ORBITAL_NOTE)?;
                    file
                }
            };
            files.push(file);
        }
    }
    let molden = if plan.molden {
        let rows = reference.occupation_rows();
        let mut text =
            molden::write_owned(&stage, mol, basis, &reference.molden_sets(&rows))?.into_text();
        shared::molden_title(&mut text, MOLDEN_NOTE)?;
        Some(text)
    } else {
        None
    };
    stage.check_cancelled()?;
    drop(scratch);
    drop(stage);
    plan.keep(Rendered::new(files, molden, memory), LOCATION)
}

fn unadmitted() -> QError {
    QError::Internal {
        location: LOCATION.into(),
        message: "a cube field reached rendering that planning does not admit".into(),
    }
}

/// The picture-changed scalar field of `matrix` on the cube grid.
///
/// The sampler is the one the X2C Bader job binds to the Hamiltonian's
/// primitive expansion, with the same structural checks. `electrons` is the
/// analytic count the matrix must carry under the X2C metric — the electron
/// count for a total density, the excess of alpha over beta for a spin
/// difference — and a state that disagrees is refused rather than drawn.
/// Points are walked serially in the grid's own order, so the values do not
/// depend on the worker count.
fn picture_changed(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    matrix: &Matrix<f64>,
    electrons: usize,
    grid: &CubeGrid,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let primitive = h.expansion.basis();
    if primitive.shells.len() > MAX_AOS
        || primitive.shells.iter().any(|s| {
            s.exponents.len() != 1 || mol.atoms.get(s.atom).is_none_or(|a| a.position != s.center)
        })
    {
        return Err(invalid(
            "exports",
            "a picture-changed cube requires the matching atom-attached native primitive expansion",
        ));
    }
    let gaussian = Gaussian::new(ctx, primitive)?;
    let sampler = Density::new(ctx, h, &gaussian, matrix)?;
    let expected = electrons as f64;
    if (sampler.electron_count() - expected).abs() > 1e-7 * expected.max(1.) {
        return Err(invalid(
            "exports",
            "the density's electron count under the X2C metric disagrees with the reference",
        ));
    }
    let [_, ny, nz] = grid.counts;
    let mut values = vec![0.; grid.len()];
    let mut positions = Vec::with_capacity(CHUNK.min(values.len()));
    for (chunk, output) in values.chunks_mut(CHUNK).enumerate() {
        ctx.check_cancelled()?;
        positions.clear();
        for offset in 0..output.len() {
            // The inverse of `CubeGrid::index`: third axis fastest.
            let flat = chunk * CHUNK + offset;
            let point = grid.point(flat / (ny * nz), (flat / nz) % ny, flat % nz);
            positions.push(Point::bohr(point[0], point[1], point[2]));
        }
        sampler.density_into(ctx, &positions, output)?;
    }
    ctx.check_cancelled()?;
    Ok(values)
}

/// A cube of values this module sampled itself, titled as the shared renderer
/// titles its own.
fn sampled(
    field: Field,
    basis: &BasisSet,
    mol: &Molecule,
    grid: &CubeGrid,
    values: &[f64],
    subtitle: &str,
) -> Result<CubeFile> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "X2C cube export".into(),
            message: "nonfinite cube values".into(),
        });
    }
    let title = format!("{} in {}, {} points", field.name(), basis.name, grid.len());
    Ok(CubeFile {
        name: field.file_name(),
        contents: qemicore_props::cube::write(mol, grid, values, &title, subtitle)?,
    })
}
