//! `task.prop = "phonons"`: phonons by finite displacement in a supercell
//! (`qemicore_opt::phonons`), with the plane-wave engine as the closure it
//! drives.
//!
//! # The closure
//!
//! For each of the `6 N_prim` displaced supercells the method asks for, the
//! closure builds the crystal from the request's lattice and fractional
//! positions (species cell by cell, in primitive order within a cell, as the
//! method orders its atoms), runs the ground state — cold the first time,
//! from the previous displaced state afterwards — and returns the free energy
//! and the forces. That is the recipe the method's own documentation gives
//! for this engine. A displaced ground state whose self-consistency does not
//! converge is an error of the job, never a sample.
//!
//! # The supercell's controls
//!
//! The supercell is diagonal, `n₁ × n₂ × n₃` repeats of the primitive cell,
//! and its ground states use the primitive job's controls with three rules:
//!
//! - **The k-mesh is the primitive mesh divided by the supercell**:
//!   `N_i / n_i` divisions, Γ-centred. A Γ-centred mesh of `N_i` points folds
//!   exactly onto the Γ-centred mesh of `N_i / n_i` points of the supercell,
//!   so the supercell samples the Brillouin zone exactly as the primitive job
//!   does. A mesh that does not divide, or one that is not Γ-centred and
//!   unshifted, is refused: no folding of it is exact.
//! - **Time reversal only.** A displacement breaks the crystal's symmetry,
//!   and the space group of the undisplaced cell would reduce the mesh of a
//!   structure it does not describe; the displaced supercells are therefore
//!   reduced by time reversal alone, whatever the primitive job asked for.
//! - **Extensive controls scale with the cells**: the cell charge, the extra
//!   bands and a spin moment are per cell, so the supercell carries `det M`
//!   times each.
//!
//! The masses are the element table's (H to Kr; a plane-wave cell holds H to
//! Ar, the bundled pseudopotentials) unless `cell.phonons.masses_u`
//! gives one per primitive-cell atom.
//!
//! # The space group
//!
//! With `cell.phonons.symmetry = "detect"` the operations of the structure
//! are found as a relaxation finds them (`qemicore_pbc::spacegroup::detect`
//! at the engine's site tolerance) and handed to the method as
//! `phonons::Settings::symmetry`: only the symmetry-inequivalent atoms are
//! displaced, along as few axes as their site groups allow, and the rest of
//! the force constants are rebuilt by the operations
//! (`qemicore_opt::phonons::symmetric`). The plan counts the engine calls
//! from the same reduction, and the result records both counts and the
//! residual by which the operations miss the structure.
//!
//! # The non-analytic term
//!
//! With `cell.phonons.born_charges`, `epsilon_infinity` and `nac_directions`
//! — supplied, never computed — the zone centre approached along each
//! direction is `qemicore_opt::phonons::non_analytic::run` on the force
//! constants, one `zone_centre` record per direction. The term is added
//! there only: the dispersion, mesh, density of states and thermodynamics
//! still omit it, and say so.
//!
//! # By perturbation theory
//!
//! `cell.phonons.method = "dfpt"` with `q_grid` replaces the displaced
//! supercells by the dynamical matrices of the primitive cell on that grid
//! ([`dfpt`]); finite displacement stays the default, and its documents
//! and identities are unchanged.
//!
//! # Beyond the harmonic force constants
//!
//! Opt-in, each absent by default and then changing nothing ([`extended`],
//! [`qha`]): `regression` fits the force constants (orders one to four) to
//! a systematic or random displacement design; `invariance` imposes the
//! rotational and zero-stress conditions of a two-dimensional crystal;
//! `convergence` measures the displacement amplitude as a rung whose terms
//! join the budget; `qha` repeats the phonons over a scan of volumes;
//! `tdep` runs the self-consistent sampling loop at a temperature; and
//! `conductivity` takes the three-phonon thermal conductivity from the
//! fit's second and third orders.
//!
//! # What is refused
//!
//! By name, the restrictions this route takes from the engine and from its
//! own rules: a slab (the folding and scaling rules above are stated for
//! bulk cells) unless `cell.phonons.invariance` asks for the conditions of a
//! sheet — the mesh then takes one division along the open direction, which
//! the k-mesh folding already forces on the supercell — a ground state with
//! a Hubbard term (the occupations of a
//! displaced supercell are not validated) and a functional of the
//! kinetic-energy density (SCAN, whose forces are not validated). A polar
//! crystal is **not** refused: the method omits the non-analytic term, so
//! there is no LO–TO splitting unless the charges are supplied, and every
//! result says so in its `omitted` list and, for a cell of more than one
//! element, in a warning.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::cell::{
        CellPhononPathSpec, CellPhononSpec, CellRelaxationSymmetry, KmeshCentering,
        PhononDispersion, PhononDos, PhononForceConstants, PhononMesh, PhononModes,
        PhononPathVertex, PhononResult, PhononSound, PhononSymmetry, PhononThermalState,
        PhononThermodynamics, PhononZoneCentre, PlaneWaveSymmetry,
    },
    units::{Length, STANDARD_TEMPERATURE_KELVIN},
};
use qemicore_opt::cell::Operation;
use qemicore_opt::phonons::{
    self, Path, Supercell, Vertex, dispersion, force_constants, mesh, non_analytic, symmetric,
    thermo,
};
use qemicore_pbc::{Crystal, Lattice, Site};

use super::{Resolved, invalid, unsupported};

pub(super) mod dfpt;
pub(super) mod extended;
pub(super) mod qha;

pub(super) use dfpt::{polar, requested as by_response, run as run_dfpt};

/// The property name.
pub(crate) const PROPERTY: &str = "phonons";
/// The written spelling of the default method.
pub(crate) const FINITE_DISPLACEMENT: &str = "finite_displacement";
/// Smallest Gaussian width of the density of states, Hartree: about 2 cm⁻¹,
/// which keeps the density of states of any crystal of light elements to a
/// few thousand samples.
pub(crate) const MIN_BROADENING_HA: f64 = 1e-5;
/// Largest displacement, Bohr.
pub(crate) const MAX_STEP_BOHR: f64 = 0.2;
/// Largest density-of-states record of a result; a longer one is omitted
/// with the reason stated, never truncated.
pub(crate) const MAX_DOS_RECORD: usize = 65_536;
/// What a result states about the supercell's k-mesh.
pub(crate) const KMESH_RULE: &str = "the primitive Γ-centred mesh divided by the supercell, N_i / n_i along each lattice vector: it folds exactly onto the primitive mesh";
/// What a result states about the symmetry of the displaced supercells.
pub(crate) const DISPLACED_SYMMETRY: &str = "Displaced supercells are reduced by time reversal only: a displacement breaks the crystal's symmetry, so the space group of the undisplaced cell is not used for them.";
/// Warning raised for a cell of more than one element.
pub(crate) const LO_TO_WARNING: &str = "PHONON_NO_LO_TO_SPLITTING";
/// Warning code of the method's own warnings.
pub(crate) const PHONON_WARNING: &str = "PHONON_WARNING";
/// The spellings of `cell.phonons.symmetry`: whether the space group of the
/// structure reduces the displacements.
pub(crate) const SYMMETRY: [(&str, bool); 2] = [("none", false), ("detect", true)];
/// Most directions a job may approach the zone centre along.
pub(crate) const MAX_NAC_DIRECTIONS: usize = 64;

/// Validate `cell.phonons` against the property and the plane-wave controls,
/// and write its canonical spelling into the document.
///
/// # Errors
/// `INVALID_INPUT` naming the member, `UNSUPPORTED` for a slab, a Hubbard
/// term or SCAN.
#[allow(clippy::too_many_lines)] // One paragraph per member of the block.
pub(super) fn resolve(resolved: &mut Resolved) -> Result<()> {
    let prop = resolved.spec.task.prop.clone();
    let cell = resolved.cell();
    let block = match (&cell.phonons, prop == PROPERTY) {
        (Some(_), false) => {
            return Err(invalid(
                "cell.phonons",
                &format!(
                    "read only by task.prop = \"{PROPERTY}\" of a plane-wave cell job; on this job it would be accepted and discarded"
                ),
            ));
        }
        (None, true) => {
            return Err(invalid(
                "cell.phonons",
                "task.prop = \"phonons\" needs cell.phonons with the supercell, the mesh and broadening_ha; none of the three has a default",
            ));
        }
        (None, false) => return Ok(()),
        (Some(block), true) => block.clone(),
    };
    let plane_wave = resolved.block();
    let periodic = cell.periodic == [true; 3];
    // A sheet — a slab, exactly one open direction (the door refuses fewer
    // than two periodic ones) — is admitted only with the invariance
    // conditions its flexural branch needs; every phonon job before them
    // refused it, and still does.
    let sheet = !periodic && block.invariance.is_some();
    let hubbard = plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty());
    let meta = resolved.spec.method.functional == super::resolve::SCAN;
    if (!periodic && !sheet) || hubbard || meta {
        return Err(unsupported(
            &format!(
                "task.prop = \"phonons\" on {} with the plane-wave engine",
                if !periodic {
                    "a slab"
                } else if hubbard {
                    "a ground state with a Hubbard term"
                } else {
                    "a meta-GGA (SCAN) ground state"
                }
            ),
            "phonons are differenced from the forces of displaced bulk supercells of an LDA or PBE ground state without DFT+U; a slab is admitted with cell.phonons.invariance, the conditions of a two-dimensional crystal",
        ));
    }
    let by_response = match block.method.as_deref().map(str::trim) {
        None => false,
        Some(name) if name.eq_ignore_ascii_case(FINITE_DISPLACEMENT) => false,
        Some(name) if name.eq_ignore_ascii_case(super::dfpt::DFPT) => true,
        Some(name) => {
            return Err(invalid(
                "cell.phonons.method",
                &format!(
                    "expected \"{FINITE_DISPLACEMENT}\" (displaced supercells, the default) or \"dfpt\" (density-functional perturbation theory on cell.phonons.q_grid); got {name:?}"
                ),
            ));
        }
    };
    if by_response {
        for (member, present) in [
            ("regression", block.regression.is_some()),
            ("invariance", block.invariance.is_some()),
            ("convergence", block.convergence.is_some()),
            ("qha", block.qha.is_some()),
            ("tdep", block.tdep.is_some()),
            ("conductivity", block.conductivity.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!("cell.phonons.{member}"),
                    "read by finite displacement only; with method = \"dfpt\" the force constants come from the dynamical matrices on cell.phonons.q_grid. Remove it",
                ));
            }
        }
        return dfpt::resolve(resolved, &block);
    }
    if block.quadrupoles.is_some() {
        return Err(invalid(
            "cell.phonons.quadrupoles",
            "the dynamical quadrupoles enter the long-range term of the Fourier interpolation of method = \"dfpt\"; finite displacement's non-analytic term is the dipole one alone, and quadrupoles accepted and discarded are not offered. Remove it, or use method = \"dfpt\" on a polar crystal",
        ));
    }
    if block.q_grid.is_some() {
        return Err(invalid(
            "cell.phonons.q_grid",
            "the wave-vector grid of method = \"dfpt\"; finite displacement samples the supercell, and a grid accepted and discarded is not offered",
        ));
    }
    let mesh_spec = plane_wave.kmesh;
    if mesh_spec.centering.unwrap_or(KmeshCentering::Gamma) != KmeshCentering::Gamma
        || mesh_spec.half_shift.unwrap_or([false; 3]) != [false; 3]
    {
        return Err(invalid(
            "cell.plane_wave.kmesh",
            "a phonon job needs a Γ-centred, unshifted mesh: only such a mesh folds exactly onto the mesh of the supercell",
        ));
    }
    let supercell = block.supercell;
    if supercell.contains(&0)
        || supercell
            .iter()
            .any(|n| i32::try_from(*n).map_or(true, |n| n > limits::MAX_ENTRY))
    {
        return Err(invalid(
            "cell.phonons.supercell",
            &format!("each repeat at least 1 and at most {}", limits::MAX_ENTRY),
        ));
    }
    let divisions = mesh_spec.divisions;
    if divisions.iter().zip(supercell).any(|(n, s)| n % s != 0) {
        return Err(invalid(
            "cell.phonons.supercell",
            &format!(
                "the supercell's k-mesh is {KMESH_RULE}; {}×{}×{} does not divide {}×{}×{}. Choose a supercell whose repeats divide the mesh, or a mesh they divide",
                supercell[0], supercell[1], supercell[2], divisions[0], divisions[1], divisions[2]
            ),
        ));
    }
    check_mesh(&block)?;
    if sheet {
        sheet_rules(cell.periodic, &block)?;
    }
    let step = block.step_bohr.unwrap_or(force_constants::DEFAULT_STEP);
    if !(step.is_finite() && step > 0.0 && step <= MAX_STEP_BOHR) {
        return Err(invalid(
            "cell.phonons.step_bohr",
            &format!("a positive displacement of at most {MAX_STEP_BOHR} Bohr"),
        ));
    }
    let temperatures = temperatures_and_path(&block)?;
    if let Some(directions) = &block.sound_directions
        && directions
            .iter()
            .any(|d| d.iter().any(|x| !x.is_finite()) || d.iter().all(|x| *x == 0.0))
    {
        return Err(invalid(
            "cell.phonons.sound_directions",
            "finite, nonzero Cartesian directions",
        ));
    }
    check_masses(&block)?;
    let reduce = match block.symmetry.as_deref() {
        None => false,
        Some(name) => SYMMETRY
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
            .map(|(_, detect)| *detect)
            .ok_or_else(|| {
                invalid(
                    "cell.phonons.symmetry",
                    &format!(
                        "unknown value {name:?}: \"detect\" displaces only the atoms the space group of the structure does not generate, \"none\" makes all 6 N_prim displacements"
                    ),
                )
            })?,
    };
    non_analytic_inputs(&block)?;
    if block.born.is_some() {
        super::dfpt::admit(
            resolved,
            "the Born charges of the non-analytic term (cell.phonons.born = \"dfpt\")",
        )?;
    }
    let extensions = extended::resolve(&block, step, &temperatures, sheet)?;
    let scan = qha::resolve_block(&block, sheet)?;
    let canonical = CellPhononSpec {
        supercell,
        mesh: block.mesh,
        broadening_ha: block.broadening_ha,
        step_bohr: Some(step),
        acoustic_sum_rule: Some(block.acoustic_sum_rule.unwrap_or(true)),
        temperatures_k: Some(temperatures),
        path: block.path.clone(),
        sound_directions: block.sound_directions.clone().filter(|d| !d.is_empty()),
        masses_u: block.masses_u.clone(),
        // Written only when it reduces anything, so that the identity of
        // every phonon job from before the reduction existed is unchanged.
        symmetry: reduce.then(|| "detect".to_owned()),
        born: block.born.as_ref().map(|_| super::dfpt::DFPT.to_owned()),
        born_charges: block.born_charges.clone(),
        epsilon_infinity: block.epsilon_infinity,
        nac_directions: block.nac_directions.clone(),
        method: None,
        q_grid: None,
        regression: extensions.regression,
        invariance: extensions.invariance,
        convergence: extensions.convergence,
        qha: scan,
        tdep: extensions.tdep,
        conductivity: extensions.conductivity,
        quadrupoles: None,
    };
    resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell")
        .phonons = Some(canonical);
    Ok(())
}

/// What a sheet's phonons need beyond a bulk cell's: one division of the
/// mesh along the open direction, and a path that does not leave the plane
/// of wave vectors the sheet has.
fn sheet_rules(periodic: [bool; 3], block: &CellPhononSpec) -> Result<()> {
    for axis in (0..3).filter(|&a| !periodic[a]) {
        if block.mesh[axis] != 1 {
            return Err(invalid(
                "cell.phonons.mesh",
                "a slab has no wave vectors along its open direction: the mesh takes exactly one division there",
            ));
        }
        if block
            .path
            .as_ref()
            .is_some_and(|p| p.vertices.iter().any(|v| v.q[axis] != 0.0))
        {
            return Err(invalid(
                "cell.phonons.path",
                "a slab has no wave vectors along its open direction: every vertex has a zero reduced coordinate there",
            ));
        }
    }
    Ok(())
}

/// The mesh and the broadening, read by either method.
fn check_mesh(block: &CellPhononSpec) -> Result<()> {
    let points = block
        .mesh
        .iter()
        .try_fold(1_usize, |total, n| total.checked_mul(*n as usize));
    if block.mesh.contains(&0) || points.is_none_or(|n| n > mesh::MAX_MESH_POINTS) {
        return Err(invalid(
            "cell.phonons.mesh",
            &format!(
                "every division at least 1 and at most {} wave vectors in all",
                mesh::MAX_MESH_POINTS
            ),
        ));
    }
    if !(block.broadening_ha.is_finite() && block.broadening_ha >= MIN_BROADENING_HA) {
        return Err(invalid(
            "cell.phonons.broadening_ha",
            &format!(
                "a finite Gaussian width of at least {MIN_BROADENING_HA:e} Hartree; none is assumed"
            ),
        ));
    }
    Ok(())
}

/// The temperatures, resolved against their default, and the path, read by
/// either method.
fn temperatures_and_path(block: &CellPhononSpec) -> Result<Vec<f64>> {
    let temperatures = block
        .temperatures_k
        .clone()
        .unwrap_or_else(|| vec![0.0, STANDARD_TEMPERATURE_KELVIN]);
    if temperatures.is_empty()
        || temperatures.len() > thermo::MAX_TEMPERATURES
        || temperatures.iter().any(|t| !(t.is_finite() && *t >= 0.0))
    {
        return Err(invalid(
            "cell.phonons.temperatures_k",
            &format!(
                "between 1 and {} finite, nonnegative temperatures in Kelvin",
                thermo::MAX_TEMPERATURES
            ),
        ));
    }
    if let Some(path) = &block.path {
        let points =
            (path.vertices.len().saturating_sub(1)).saturating_mul(path.intervals as usize);
        if path.vertices.len() < 2
            || path.intervals == 0
            || points > dispersion::MAX_PATH_POINTS
            || path
                .vertices
                .iter()
                .any(|v| v.label.trim().is_empty() || v.q.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "cell.phonons.path",
                &format!(
                    "at least two labelled vertices with finite reduced coordinates, at least one interval a segment, and at most {} points",
                    dispersion::MAX_PATH_POINTS
                ),
            ));
        }
    }
    Ok(temperatures)
}

/// The masses, read by either method.
fn check_masses(block: &CellPhononSpec) -> Result<()> {
    if let Some(masses) = &block.masses_u
        && (masses.is_empty()
            || masses
                .iter()
                .any(|m| !m.is_finite() || !(1e-6..=1e6).contains(m)))
    {
        return Err(invalid(
            "cell.phonons.masses_u",
            "one finite mass per primitive-cell atom, each in 1e-6..=1e6 u",
        ));
    }
    Ok(())
}

/// The non-analytic inputs: the charges, the tensor and the directions
/// together or not at all, each finite, and the directions nonzero. The
/// charges are counted against the structure by [`charges`].
fn non_analytic_inputs(block: &CellPhononSpec) -> Result<()> {
    if let Some(born) = block.born.as_deref() {
        if !born.trim().eq_ignore_ascii_case(super::dfpt::DFPT) {
            return Err(invalid(
                "cell.phonons.born",
                &format!(
                    "expected \"dfpt\" (the charges and ε∞ by density-functional perturbation theory at Γ); got {born:?}. Supplied charges are born_charges with epsilon_infinity"
                ),
            ));
        }
        for (member, present) in [
            ("born_charges", block.born_charges.is_some()),
            ("epsilon_infinity", block.epsilon_infinity.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!("cell.phonons.{member}"),
                    "computed with born = \"dfpt\"; a supplied value beside it would be accepted and discarded. Remove it, or drop born to supply both",
                ));
            }
        }
        if block.nac_directions.is_none() {
            return Err(invalid(
                "cell.phonons.nac_directions",
                "born = \"dfpt\" computes the charges of the non-analytic term, which is evaluated along these directions; none is assumed",
            ));
        }
    }
    let given = [
        block.born_charges.is_some(),
        block.epsilon_infinity.is_some(),
        block.nac_directions.is_some(),
    ];
    if block.born.is_none() && given.iter().any(|g| *g) && !given.iter().all(|g| *g) {
        return Err(invalid(
            "cell.phonons.born_charges",
            "the non-analytic term needs born_charges, epsilon_infinity and nac_directions together: the charges and the high-frequency dielectric tensor are supplied, never computed, and the directions say where the zone centre is approached from",
        ));
    }
    let finite = |m: &[[f64; 3]; 3]| m.iter().flatten().all(|x| x.is_finite());
    if let Some(charges) = &block.born_charges
        && (charges.is_empty() || !charges.iter().all(finite))
    {
        return Err(invalid(
            "cell.phonons.born_charges",
            "one finite 3×3 tensor per primitive-cell atom, field index first, in elementary charges",
        ));
    }
    if let Some(tensor) = &block.epsilon_infinity
        && !finite(tensor)
    {
        return Err(invalid(
            "cell.phonons.epsilon_infinity",
            "a finite, symmetric 3×3 tensor whose eigenvalues are at least one",
        ));
    }
    if let Some(directions) = &block.nac_directions
        && (directions.is_empty()
            || directions.len() > MAX_NAC_DIRECTIONS
            || directions
                .iter()
                .any(|d| d.iter().any(|x| !x.is_finite()) || d.iter().all(|x| *x == 0.0)))
    {
        return Err(invalid(
            "cell.phonons.nac_directions",
            &format!("between 1 and {MAX_NAC_DIRECTIONS} finite, nonzero Cartesian directions"),
        ));
    }
    Ok(())
}

/// The charges and tensor of a DFPT field response, as the non-analytic
/// term takes them.
pub(super) fn computed_charges(
    response: &qemicore_common::schema::materials::DfptResult,
) -> non_analytic::Dielectric {
    non_analytic::Dielectric {
        born_charges: response.born_charges.clone(),
        epsilon_infinity: response.epsilon_infinity,
    }
}

/// The supplied charges and tensor, counted against the structure.
///
/// # Errors
/// `INVALID_INPUT` for a count of charges that is not the cell's.
pub(super) fn charges(
    crystal: &Crystal,
    block: &CellPhononSpec,
) -> Result<Option<non_analytic::Dielectric>> {
    let (Some(born_charges), Some(epsilon_infinity)) =
        (&block.born_charges, block.epsilon_infinity)
    else {
        return Ok(None);
    };
    let atoms = crystal.sites().len();
    if born_charges.len() != atoms {
        return Err(invalid(
            "cell.phonons.born_charges",
            &format!(
                "{} tensors for a primitive cell of {atoms} atoms; give one per atom in result site order",
                born_charges.len()
            ),
        ));
    }
    Ok(Some(non_analytic::Dielectric {
        born_charges: born_charges.clone(),
        epsilon_infinity,
    }))
}

/// The space-group reduction of a phonon job: the detected operations, their
/// record, and what the method would displace with them.
pub(super) struct Reduction {
    /// The operations, as the method takes them.
    pub(super) operations: Vec<Operation>,
    /// What the detection found.
    pub(super) detected: CellRelaxationSymmetry,
    /// The displacements the method makes with them.
    pub(super) plan: symmetric::Plan,
}

/// The reduction `cell.phonons.symmetry = "detect"` asks for, or `None`.
///
/// # Errors
/// The detection's refusals, and the method's refusal of operations that do
/// not map the supercell lattice onto itself.
pub(super) fn reduction(
    ctx: &Ctx,
    crystal: &Crystal,
    block: &CellPhononSpec,
) -> Result<Option<Reduction>> {
    if block.symmetry.as_deref() != Some("detect") {
        return Ok(None);
    }
    let (operations, detected) = super::relax::detected(ctx, crystal)?;
    let plan = symmetric::plan(
        &primitive(crystal),
        &settings(block).displacement,
        &operations,
    )?;
    Ok(Some(Reduction {
        operations,
        detected,
        plan,
    }))
}

/// The supercell constants the door checks against.
mod limits {
    /// Largest repeat along one lattice vector.
    pub(super) const MAX_ENTRY: i32 = qemicore_opt::phonons::supercell::MAX_MATRIX_ENTRY;
}

/// The canonical phonon block of a resolved phonon job.
pub(super) fn block(resolved: &Resolved) -> Result<&CellPhononSpec> {
    resolved
        .cell()
        .phonons
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "plane_wave::phonons".into(),
            message: "a phonon job was resolved without its block".into(),
        })
}

/// The masses of the primitive-cell atoms and where they came from.
///
/// # Errors
/// `INVALID_INPUT` for a count that is not the cell's, and the element
/// table's refusal of an element it has no mass for.
pub(super) fn masses(crystal: &Crystal, block: &CellPhononSpec) -> Result<(Vec<f64>, String)> {
    let atoms = crystal.sites().len();
    match &block.masses_u {
        Some(masses) if masses.len() == atoms => {
            Ok((masses.clone(), "cell.phonons.masses_u, as given".into()))
        }
        Some(masses) => Err(invalid(
            "cell.phonons.masses_u",
            &format!(
                "{} masses for a primitive cell of {atoms} atoms; give one per atom in result site order",
                masses.len()
            ),
        )),
        None => Ok((
            crystal
                .sites()
                .iter()
                .map(|site| qemicore_mol::element::mass(site.z))
                .collect::<Result<Vec<_>>>()?,
            "the element table of qemicore_mol (most-abundant-isotope masses, H to Kr)".into(),
        )),
    }
}

/// The primitive crystal as the method takes it.
pub(super) fn primitive(crystal: &Crystal) -> qemicore_opt::cell::Crystal {
    qemicore_opt::cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: crystal.sites().iter().map(|s| s.z).collect(),
    }
}

/// The supercell the method builds, for sizing before anything runs.
///
/// # Errors
/// The method's refusals of the supercell, and the crystal's of its sites.
pub(super) fn supercell(
    ctx: &Ctx,
    crystal: &Crystal,
    block: &CellPhononSpec,
) -> Result<(Supercell, Crystal)> {
    let cell = Supercell::diagonal(&primitive(crystal), block.supercell)?;
    let species: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    let built = build(
        ctx,
        &cell.lattice,
        &cell.fractional,
        &species,
        crystal.periodic(),
    )?;
    Ok((cell, built))
}

/// The supercell crystal of a request: species cell by cell, in primitive
/// order within a cell, periodic as the primitive cell is.
fn build(
    ctx: &Ctx,
    lattice: &[[f64; 3]; 3],
    fractional: &[[f64; 3]],
    primitive: &[u32],
    periodic: [bool; 3],
) -> Result<Crystal> {
    let lattice = Lattice::new(lattice.map(|v| v.map(Length::bohr)))?;
    let sites = fractional
        .iter()
        .enumerate()
        .map(|(index, &fractional)| Site {
            z: primitive[index % primitive.len()],
            fractional,
        })
        .collect();
    Crystal::new(ctx, lattice, periodic, sites)
}

/// The document of the supercell's ground state: the primitive job's
/// controls with the supercell's mesh, time reversal, and the extensive
/// controls scaled by the cells.
pub(super) fn supercell_document(
    resolved: &Resolved,
    block: &CellPhononSpec,
) -> qemicore_common::schema::job::JobSpec {
    let cells = block.supercell.iter().product::<u32>();
    let mut spec = resolved.spec.clone();
    spec.task.prop = "energy".into();
    let cell = spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell");
    cell.phonons = None;
    let plane_wave = cell
        .plane_wave
        .as_mut()
        .expect("a resolved plane-wave job has its controls");
    for (n, s) in plane_wave.kmesh.divisions.iter_mut().zip(block.supercell) {
        *n /= s;
    }
    plane_wave.symmetry = Some(PlaneWaveSymmetry::TimeReversal);
    plane_wave.extra_bands = plane_wave.extra_bands.map(|n| n.saturating_mul(cells));
    plane_wave.charge = plane_wave.charge.map(|q| q * f64::from(cells));
    if let Some(spin) = plane_wave.spin.as_mut() {
        spin.initial_moment = spin.initial_moment.map(|m| m * f64::from(cells));
        spin.fixed_moment = spin.fixed_moment.map(|m| m * f64::from(cells));
    }
    spec
}

pub(super) fn path(block: &CellPhononPathSpec) -> Path {
    Path {
        vertices: block
            .vertices
            .iter()
            .map(|v| Vertex {
                label: v.label.clone(),
                q: v.q,
            })
            .collect(),
        intervals: block.intervals as usize,
    }
}

/// The method's settings a canonical block stands for.
pub(super) fn settings(block: &CellPhononSpec) -> phonons::Settings {
    let mut settings = phonons::Settings::new(
        qemicore_opt::phonons::supercell::diagonal_matrix(block.supercell),
        block.mesh.map(|n| n as usize),
        block.broadening_ha,
    );
    settings.displacement.step = block.step_bohr.unwrap_or(force_constants::DEFAULT_STEP);
    settings.displacement.correct_acoustic_sum = block.acoustic_sum_rule.unwrap_or(true);
    if let Some(temperatures) = &block.temperatures_k {
        settings.temperatures.clone_from(temperatures);
    }
    settings.path = block.path.as_ref().map(path);
    settings.sound_directions = block.sound_directions.clone().unwrap_or_default();
    settings.invariance =
        block
            .invariance
            .as_ref()
            .map(|c| qemicore_opt::phonons::invariance::Settings {
                acoustic_sum: c.acoustic_sum.unwrap_or(true),
                rotational: c.rotational.unwrap_or(true),
                equilibrium: c.equilibrium.unwrap_or(true),
            });
    settings
}

/// The phonons of a job and what its opt-in members computed beside them.
pub(super) struct Outcome {
    /// The phonons of the undisplaced crystal.
    pub(super) phonons: phonons::Phonons,
    /// The fit, the amplitude rung, TDEP and the conductivity, as asked.
    pub(super) extras: extended::Extras,
}

/// The phonons of `crystal`, with `supercell` — the resolution of
/// [`supercell_document`] — giving the engine controls of every displaced
/// supercell: the force constants by the block's method
/// ([`extended::harmonic`]), everything evaluated from them
/// (`phonons::evaluate`), then the opt-in stages ([`extended::extras`]).
/// Without the opt-in members this is `phonons::run` with the plane-wave
/// closure, call for call.
///
/// # Errors
/// Everything the method and the engine refuse, a displaced ground state
/// that does not converge, and cancellation.
pub(super) fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    block: &CellPhononSpec,
    supercell: &Resolved,
    reduction: Option<&Reduction>,
) -> Result<Outcome> {
    let (masses, _) = masses(crystal, block)?;
    let functional = supercell.functional.as_ref();
    let fresh = || extended::Engine::new(crystal, functional, &supercell.settings);
    let settings = settings(block);
    let operations: Vec<Operation> = reduction.map(|r| r.operations.clone()).unwrap_or_default();
    let engine = fresh();
    let harmonic = extended::harmonic(
        ctx,
        &primitive(crystal),
        &masses,
        block,
        &settings,
        &operations,
        extended::amplitude(block),
        &engine,
    )?;
    let computed = phonons::evaluate(ctx, harmonic.force_constants, harmonic.plan, &settings)?;
    let extras = extended::extras(
        ctx,
        crystal,
        &masses,
        block,
        &settings,
        &operations,
        &computed,
        harmonic.fit,
        &fresh,
    )?;
    Ok(Outcome {
        phonons: computed,
        extras,
    })
}

/// The zone centre along every requested direction, with the non-analytic
/// term of the supplied charges: `non_analytic::run` on the force constants
/// at the method's default neutrality settings.
///
/// # Errors
/// The method's refusals of the charges, the tensor and the directions.
pub(super) fn zone_centre(
    ctx: &Ctx,
    computed: &phonons::Phonons,
    dielectric: &non_analytic::Dielectric,
    block: &CellPhononSpec,
) -> Result<Vec<non_analytic::ZoneCentre>> {
    block
        .nac_directions
        .iter()
        .flatten()
        .map(|direction| {
            non_analytic::run(
                ctx,
                &computed.force_constants,
                dielectric,
                *direction,
                &non_analytic::Settings::default(),
            )
        })
        .collect()
}

pub(super) fn modes(modes: &phonons::Modes) -> PhononModes {
    let convert = |factor: f64| modes.frequencies.iter().map(|w| w * factor).collect();
    PhononModes {
        q: modes.q,
        exact: modes.exact,
        frequencies_ha: modes.frequencies.clone(),
        wavenumbers_cm1: convert(phonons::WAVENUMBERS_PER_HARTREE),
        terahertz: convert(phonons::TERAHERTZ_PER_HARTREE),
        millielectronvolts: convert(phonons::MILLIELECTRONVOLTS_PER_HARTREE),
    }
}

/// The diagnostics of force constants, as a result carries them.
pub(super) fn force_constant_record(fc: &phonons::ForceConstants) -> PhononForceConstants {
    PhononForceConstants {
        index_symmetry_defect: fc.index_symmetry_defect,
        acoustic_sum_defect: fc.acoustic_sum_defect,
        acoustic_sum_corrected: fc.acoustic_sum_corrected,
        acoustic_sum_correction: fc.acoustic_sum_correction,
        acoustic_sum_residual: fc.acoustic_sum_residual,
        residual_force: fc.residual_force,
        inscribed_radius_bohr: fc.truncation.inscribed_radius,
        largest: fc.truncation.largest,
        boundary: fc.truncation.boundary,
        boundary_threshold: fc.truncation.threshold,
    }
}

/// A frequency mesh, as a result carries it.
#[allow(clippy::cast_possible_truncation)] // Divisions the door bounded far below 2^32.
pub(super) fn mesh_record(mesh: &phonons::Mesh) -> PhononMesh {
    PhononMesh {
        divisions: mesh.divisions.map(|n| n as u32),
        points: mesh.points.len(),
        exact_points: mesh.exact_points,
        modes: mesh.modes,
        lowest_ha: mesh.lowest(),
    }
}

/// A density of states, or why it is not carried.
pub(super) fn dos_record(dos: &phonons::DensityOfStates) -> (Option<PhononDos>, Option<String>) {
    if dos.energies.len() > MAX_DOS_RECORD {
        (
            None,
            Some(format!(
                "the density of states has {} samples, above the {MAX_DOS_RECORD} a result carries; widen cell.phonons.broadening_ha. It is omitted, not truncated",
                dos.energies.len()
            )),
        )
    } else {
        (
            Some(PhononDos {
                energies_ha: dos.energies.clone(),
                density: dos.density.clone(),
                width_ha: dos.width,
                spacing_ha: dos.spacing,
                integral: dos.integral,
                negative_weight: dos.negative_weight,
            }),
            None,
        )
    }
}

/// Harmonic thermodynamics, as a result carries them.
pub(super) fn thermo_record(thermo: &phonons::Thermodynamics) -> PhononThermodynamics {
    PhononThermodynamics {
        zero_point_energy_ha: thermo.zero_point_energy,
        states: thermo
            .states
            .iter()
            .map(|s| PhononThermalState {
                temperature_k: s.temperature,
                free_energy_ha: s.free_energy,
                internal_energy_ha: s.internal_energy,
                entropy_ha_per_k: s.entropy,
                heat_capacity_ha_per_k: s.heat_capacity,
            })
            .collect(),
        points: thermo.points,
        zero_modes: thermo.zero_modes,
        imaginary_modes: thermo.imaginary_modes,
        lowest_imaginary_ha: thermo.lowest_imaginary,
        zero_wavenumber_cm1: thermo.zero_wavenumber,
    }
}

/// A dispersion, as a result carries it.
pub(super) fn dispersion_record(d: &phonons::Dispersion) -> PhononDispersion {
    PhononDispersion {
        points: d.points.clone(),
        distance: d.distance.clone(),
        vertices: d
            .vertices
            .iter()
            .map(|(point, label)| PhononPathVertex {
                point: *point,
                label: label.clone(),
            })
            .collect(),
        frequencies_ha: d.frequencies.clone(),
        exact: d.exact.clone(),
    }
}

/// The block a result carries, from what the method returned.
pub(super) fn record(
    computed: &phonons::Phonons,
    block: &CellPhononSpec,
    supercell: &Resolved,
    masses_source: String,
    reduction: Option<&Reduction>,
    zone_centre: &[non_analytic::ZoneCentre],
    extras: &extended::Extras,
) -> PhononResult {
    let fc = &computed.force_constants;
    let (dos_block, dos_omitted) = dos_record(&computed.density_of_states);
    PhononResult {
        supercell: block.supercell,
        supercell_atoms: fc.supercell.atoms(),
        supercell_kmesh: supercell.settings.kmesh.divisions,
        kmesh_rule: KMESH_RULE.into(),
        displaced_symmetry: DISPLACED_SYMMETRY.into(),
        step_bohr: fc.step,
        evaluations: fc.evaluations,
        masses_u: fc.masses.clone(),
        masses_source,
        force_constants: force_constant_record(fc),
        gamma: modes(&computed.gamma),
        mesh: mesh_record(&computed.mesh),
        dos: dos_block,
        dos_omitted,
        thermodynamics: thermo_record(&computed.thermodynamics),
        dispersion: computed.dispersion.as_ref().map(dispersion_record),
        sound: computed
            .sound
            .iter()
            .map(|s| PhononSound {
                direction: s.direction,
                velocities_m_per_s: s
                    .velocities
                    .map(|v| v * dispersion::METRES_PER_SECOND_PER_ATOMIC_VELOCITY),
                longitudinal: s.longitudinal,
                slope_change_m_per_s: s
                    .slope_change
                    .map(|v| v * dispersion::METRES_PER_SECOND_PER_ATOMIC_VELOCITY),
                wave_vector: s.wave_vector,
            })
            .collect(),
        warnings: computed.warnings.clone(),
        omitted: computed.omitted.clone(),
        symmetry: computed
            .symmetry
            .as_ref()
            .zip(reduction)
            .map(|(plan, reduction)| PhononSymmetry {
                operations: plan.operations,
                point_group: reduction.detected.point_group.clone(),
                detection_tolerance_bohr: reduction.detected.detection_tolerance_bohr,
                full_evaluations: plan.full_evaluations,
                evaluations: plan.evaluations,
                symmetry_residual_bohr: plan.symmetry_residual,
                representatives: plan.representatives.clone(),
            }),
        zone_centre: zone_centre
            .iter()
            .map(|centre| PhononZoneCentre {
                direction: centre.direction,
                modes: modes(&centre.modes),
                analytic: modes(&centre.analytic),
                neutrality_defect: centre.neutrality_defect,
                neutrality_correction: centre.neutrality_correction,
                screening: centre.screening,
                omitted: centre.omitted.clone(),
            })
            .collect(),
        regression: extras.fit.as_ref().map(|fitted| {
            extended::regression_record(
                fitted,
                block
                    .regression
                    .as_ref()
                    .and_then(|r| r.design.as_deref())
                    .unwrap_or(extended::SYSTEMATIC),
            )
        }),
        invariance: computed
            .invariance
            .as_ref()
            .map(extended::invariance_record),
        amplitude_convergence: extras.amplitude.as_ref().map(|(measured, calls)| {
            extended::amplitude_record(measured, *calls, fc.supercell.commensurate_points().len())
        }),
        qha: None,
        tdep: extras
            .tdep
            .as_ref()
            .map(|(effective, gamma)| extended::tdep_record(effective, gamma)),
        conductivity: extras
            .conductivity
            .as_ref()
            .zip(block.conductivity.as_ref())
            .map(|(computed, asked)| extended::conductivity_record(computed, asked)),
    }
}

/// The bytes the method itself reserves beside the engine: the force
/// constants' workspace — the reduced scheme's at its evaluation count when
/// the space group is used — and the mesh of frequencies.
pub(super) fn workspace_bytes(
    primitive_atoms: usize,
    supercell_atoms: usize,
    block: &CellPhononSpec,
    reduction: Option<&Reduction>,
) -> u64 {
    let points = block.mesh.iter().map(|n| *n as usize).product::<usize>();
    let constants = reduction.map_or_else(
        || force_constants::workspace_bytes(primitive_atoms, supercell_atoms),
        |r| symmetric::workspace_bytes(primitive_atoms, supercell_atoms, r.plan.evaluations),
    );
    constants.saturating_add(mesh::workspace_bytes(points, 3 * primitive_atoms))
}
