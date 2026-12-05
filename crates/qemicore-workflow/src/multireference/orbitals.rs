//! The orbitals of a multireference job, for a molden file and for cubes.
//!
//! A CASSCF, NEVPT2 or CASPT2 job optimises its orbitals. `task.molden` and
//! `task.cubes` on such a job write **those** orbitals, not the Hartree–Fock
//! reference's:
//!
//! - the doubly occupied core orbitals as the optimisation left them,
//!   occupation 2;
//! - the **natural orbitals of the active space**, by descending occupation,
//!   with their occupation numbers — the orbitals that diagonalise the active
//!   one-particle density, spanning the optimised active orbitals;
//! - the external orbitals as the optimisation left them, occupation 0.
//!
//! One set, in that order: the orbital table of the result
//! (`orbitals.reference = "natural"`) lists them the same way, and `mo:<n>`
//! names the n-th of them.
//!
//! # The energies are expectation values
//!
//! A molden file and the orbital table carry one energy per orbital, and a
//! multireference wavefunction has no orbital energies. What is written is
//! `ε_p = ⟨p| h + J[D] − ½K[D] |p⟩` with `D` the job's own one-particle
//! density, core and active together: the diagonal of the mean-field Fock
//! operator of that density in the exported orbitals. For a space the
//! electrons fill, `D` is the Hartree–Fock density and these are the
//! Hartree–Fock orbital energies (tested). Otherwise they are not eigenvalues
//! of anything — the core and external orbitals are not rotated to diagonalise
//! the operator — and they order the orbitals only roughly.
//!
//! # What is exported, and of which state
//!
//! The orbitals are the CASSCF's: NEVPT2 and CASPT2 correct the energy and do
//! not relax them. For a state average the natural orbitals and occupations
//! are those of the weighted average density, which is what the orbitals were
//! optimised for. The density cube is the density above, the spin-density cube
//! its alpha-minus-beta part, and the potential cube the potential of the
//! density and the nuclei.
//!
//! # Refused
//!
//! Selected CI and a CASSCF on a selected wavefunction (no natural orbitals of
//! a complete active space are built), MC-PDFT (its own door admits no
//! export: [`crate::mcpdft::validate_request`]), every `task.prop` but the
//! energy, and
//! the factorised routes, which hold no four-index array to build the operator
//! above from. A cube is named by number: `homo` and `lumo` do not say which
//! orbital of a fractionally occupied set is meant.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{OrbitalSetInfo, OrbitalsBlock};
use qemicore_common::{QError, Result};
use qemicore_corr::casscf::CasscfResult;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::{Controls, Method, Route, refuse, route};
use crate::cubes::{CubeFile, Field, SpinDensity};

/// `orbitals.reference` of a multireference job's table.
pub(crate) const REFERENCE: &str = "natural";

/// The orbitals a multireference job exports, with everything a writer needs.
pub(crate) struct Exported {
    /// `nbf × nmo`: core, active natural, external.
    pub(crate) coefficients: Matrix<f64>,
    /// `⟨p|F|p⟩` of each column (module docs), Hartree.
    pub(crate) energies: Vec<f64>,
    /// 2, the natural occupations, 0.
    pub(crate) occupations: Vec<f64>,
    /// The one-particle density in the atomic-orbital basis, both spins.
    pub(crate) density: Matrix<f64>,
    /// Its alpha-minus-beta part.
    pub(crate) spin: Matrix<f64>,
    /// Core orbital count: the first columns.
    pub(crate) core: usize,
    /// Active orbital count: the columns after them.
    pub(crate) active: usize,
}

/// Whether the job asks for an orbital file or a cube.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.molden || !spec.task.cubes.is_empty()
}

/// The export's door: which multireference jobs write their orbitals.
///
/// # Errors
/// [`QError::Unsupported`] naming the member asked for, for the cases the
/// module docs list.
pub(super) fn validate(spec: &JobSpec, method: Method, controls: &Controls) -> Result<()> {
    const HINT: &str = "the orbitals of a multireference job are written for a CASSCF, NEVPT2 \
        or CASPT2 energy on the dense route: the optimised core and external orbitals \
        and the natural orbitals of the active space, with their occupations. Drop the member, \
        or request it on such a job";
    if !requested(spec) {
        return Ok(());
    }
    let field = if spec.task.molden {
        "task.molden"
    } else {
        "task.cubes"
    };
    let name = method.label();
    let refusal = |why: String| refuse(format!("{field} on {why}"), HINT);
    if !method.optimises_orbitals() {
        return Err(refusal(format!(
            "a {name} job, which runs in the reference's orbitals and builds no natural \
             orbitals of a complete active space"
        )));
    }
    if controls.selected.is_some() {
        return Err(refusal(format!(
            "a {name} on a selected wavefunction (method.multireference.selected)"
        )));
    }
    if spec.task.prop != "energy" {
        return Err(refusal(format!(
            "a {name} job with task.prop = {:?}: the orbitals are written beside an energy",
            spec.task.prop
        )));
    }
    if route(spec) != Route::Dense {
        return Err(refusal(format!(
            "a factorised {name} job (engine.fock = \"df\" or engine.cholesky_threshold), which \
             holds no four-index array to build the orbitals' Fock expectation values from"
        )));
    }
    for requested in &spec.task.cubes {
        let cube = Field::parse(requested)?;
        if matches!(cube, Field::Homo | Field::Lumo | Field::SpinOrbital(..)) {
            return Err(refuse(
                format!("the cube {:?} on a {name} job", cube.name()),
                "the orbitals of a multireference job are one set with fractional occupations \
                 in the active space, where no orbital is the highest occupied one. Name the \
                 orbital by its number, \"mo:<n>\": the core orbitals come first, then the \
                 active natural orbitals by descending occupation (multireference.space gives \
                 both counts), then the external ones",
            ));
        }
    }
    Ok(())
}

/// The orbitals of a converged CASSCF in the order they are exported, their
/// occupations, the density they carry and its Fock expectation values.
///
/// # Errors
/// Memory admission for the matrices, [`QError::Internal`] for a result whose
/// natural orbitals do not match its active space, and the failures of the
/// Coulomb and exchange build.
pub(super) fn assemble(
    ctx: &Ctx,
    core_hamiltonian: &Matrix<f64>,
    eri: &[f64],
    found: &CasscfResult,
) -> Result<Exported> {
    let optimised = &found.coefficients;
    let (nbf, nmo) = (optimised.rows(), optimised.cols());
    let active = found.space.active.len();
    let naturals = &found.natural_orbitals;
    if naturals.rows() != nbf
        || naturals.cols() != active
        || found.natural_occupations.len() != active
    {
        return Err(QError::Internal {
            location: "multireference::orbitals".into(),
            message: format!(
                "{} natural orbitals of {} functions and {} occupations for an active space of \
                 {active} orbitals in {nbf} functions",
                naturals.cols(),
                naturals.rows(),
                found.natural_occupations.len()
            ),
        });
    }
    // Five matrices of the basis and one of the orbitals.
    let bytes = u64::try_from(nbf)
        .ok()
        .and_then(|n| n.checked_mul(n)?.checked_mul(48))
        .ok_or_else(|| QError::Internal {
            location: "multireference::orbitals".into(),
            message: "byte count of the orbital export overflows".into(),
        })?;
    ctx.memory().check(bytes)?;

    let core = found.space.core.len();
    let mut coefficients = Matrix::zeros(nbf, nmo);
    let mut occupations = Vec::with_capacity(nmo);
    let mut place = |column: &[f64], occupation: f64, occupations: &mut Vec<f64>| {
        let index = occupations.len();
        for (row, value) in column.iter().enumerate() {
            coefficients.set(row, index, *value);
        }
        occupations.push(occupation);
    };
    for &orbital in &found.space.core {
        place(optimised.column(orbital), 2.0, &mut occupations);
    }
    for (natural, occupation) in found.natural_occupations.iter().enumerate() {
        place(naturals.column(natural), *occupation, &mut occupations);
    }
    for orbital in 0..nmo {
        if !found.space.core.contains(&orbital) && !found.space.active.contains(&orbital) {
            place(optimised.column(orbital), 0.0, &mut occupations);
        }
    }

    let density = weighted(&coefficients, &occupations);
    let spin = spin_density(found);
    let (coulomb, exchange) = qemicore_ints::two_electron::build_jk(ctx, &density, eri)?;
    let mut fock = Matrix::zeros(nbf, nbf);
    for row in 0..nbf {
        for col in 0..nbf {
            fock.set(
                row,
                col,
                core_hamiltonian.get(row, col) + coulomb.get(row, col)
                    - 0.5 * exchange.get(row, col),
            );
        }
    }
    let energies = (0..nmo)
        .map(|orbital| expectation(&fock, coefficients.column(orbital)))
        .collect();
    Ok(Exported {
        coefficients,
        energies,
        occupations,
        density,
        spin,
        core,
        active,
    })
}

/// For each active orbital the optimisation started from (the columns
/// `start_active` of `start`), the fraction of it inside the optimised active
/// space: `Σ_u ⟨φ_t|S|φ_u⟩²` over the optimised active orbitals `u`.
///
/// A rotation among the active orbitals leaves every value at one. A value
/// near zero says the converged space no longer holds that orbital: a pick of
/// σ and σ* that converged to π and π*, say.
pub(super) fn retained(
    start: &Matrix<f64>,
    start_active: &[usize],
    overlap: &Matrix<f64>,
    found: &CasscfResult,
) -> Vec<f64> {
    let nbf = start.rows();
    let optimised = &found.coefficients;
    // S·C for the optimised active columns, once.
    let projected: Vec<Vec<f64>> = found
        .space
        .active
        .iter()
        .map(|&orbital| {
            let column = optimised.column(orbital);
            (0..nbf)
                .map(|row| {
                    column
                        .iter()
                        .enumerate()
                        .map(|(col, value)| overlap.get(row, col) * value)
                        .sum()
                })
                .collect()
        })
        .collect();
    start_active
        .iter()
        .map(|&orbital| {
            let column = start.column(orbital);
            projected
                .iter()
                .map(|image| {
                    let overlap: f64 = column.iter().zip(image).map(|(a, b)| a * b).sum();
                    overlap * overlap
                })
                .sum()
        })
        .collect()
}

/// Under this fraction of a starting active orbital left in the optimised
/// space, the orbital is said to be gone from it and a warning is raised.
///
/// A canonical virtual orbital is a poor first guess at a correlating one and
/// is routinely replaced in part — water's and N₂'s windows keep between a
/// sixth and all of each starting orbital — so only an orbital that is
/// essentially absent is warned about; the fractions themselves are always
/// reported.
pub(super) const MOVED: f64 = 0.1;

/// `Σ_k n_k c_k c_kᵀ`, symmetric to the last bit.
fn weighted(coefficients: &Matrix<f64>, occupations: &[f64]) -> Matrix<f64> {
    let nbf = coefficients.rows();
    let mut density = Matrix::zeros(nbf, nbf);
    for row in 0..nbf {
        for col in 0..=row {
            let mut sum = 0.0;
            for (orbital, occupation) in occupations.iter().enumerate() {
                if *occupation != 0.0 {
                    sum += occupation
                        * (coefficients.get(row, orbital) * coefficients.get(col, orbital));
                }
            }
            density.set(row, col, sum);
            density.set(col, row, sum);
        }
    }
    density
}

/// The alpha-minus-beta density of the active wavefunction in the atomic
/// orbitals: `C_act (γ_α − γ_β) C_actᵀ`. The core carries no spin.
fn spin_density(found: &CasscfResult) -> Matrix<f64> {
    let optimised = &found.coefficients;
    let nbf = optimised.rows();
    let orbitals = &found.space.active;
    let mut out = Matrix::zeros(nbf, nbf);
    for row in 0..nbf {
        for col in 0..=row {
            let mut sum = 0.0;
            for (t, &left) in orbitals.iter().enumerate() {
                for (u, &right) in orbitals.iter().enumerate() {
                    let difference = found.density.alpha.get(t, u) - found.density.beta.get(t, u);
                    // Both orderings of the pair, so the matrix is symmetric
                    // for a density that is.
                    sum += 0.5
                        * difference
                        * (optimised.get(row, left) * optimised.get(col, right)
                            + optimised.get(col, left) * optimised.get(row, right));
                }
            }
            out.set(row, col, sum);
            out.set(col, row, sum);
        }
    }
    out
}

/// `cᵀ F c`.
fn expectation(fock: &Matrix<f64>, column: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (row, left) in column.iter().enumerate() {
        let mut inner = 0.0;
        for (col, right) in column.iter().enumerate() {
            inner += fock.get(row, col) * right;
        }
        sum += left * inner;
    }
    sum
}

/// The files and the table of one export.
pub(crate) struct Written {
    /// The orbital table the result carries.
    pub(crate) table: OrbitalsBlock,
    /// The molden text, when asked for.
    pub(crate) molden: Option<String>,
    /// The cubes, in the order asked for.
    pub(crate) cubes: Vec<CubeFile>,
}

/// The orbital table of an export: one set, `reference = "natural"`. The HOMO
/// is the last orbital holding one electron or more, the LUMO the one after.
pub(crate) fn table(found: &Exported) -> OrbitalsBlock {
    let homo = found.occupations.iter().rposition(|&n| n >= 1.0);
    let lumo = match homo {
        Some(h) => (h + 1 < found.occupations.len()).then_some(h + 1),
        None => (!found.occupations.is_empty()).then_some(0),
    };
    OrbitalsBlock {
        reference: REFERENCE.to_owned(),
        sets: vec![OrbitalSetInfo {
            spin: None,
            energies: found.energies.clone(),
            occupations: found.occupations.clone(),
            homo,
            lumo,
        }],
    }
}

/// What the cube of orbital `index` (zero-based) says of itself.
fn subtitle(found: &Exported, index: usize) -> String {
    let number = index + 1;
    let energy = found.energies[index];
    if index < found.core {
        format!(
            "core orbital {number} of a multireference job (doubly occupied), Fock expectation \
             value {energy:.6} Eh"
        )
    } else if index < found.core + found.active {
        format!(
            "active natural orbital {number} ({} of {}), occupation {:.6}, Fock expectation \
             value {energy:.6} Eh",
            number - found.core,
            found.active,
            found.occupations[index]
        )
    } else {
        format!(
            "external orbital {number} of a multireference job (empty), Fock expectation value \
             {energy:.6} Eh"
        )
    }
}

/// Write the molden file and the cubes a job asked for, from `found`.
///
/// # Errors
/// An orbital number past the orbitals, and everything the writers refuse.
pub(crate) fn write(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    found: &Exported,
    molden: bool,
    fields: &[Field],
) -> Result<Written> {
    let molden = molden
        .then(|| {
            qemicore_props::molden::write(
                mol,
                basis,
                &[qemicore_props::molden::OrbitalSet {
                    spin: "Alpha",
                    coefficients: &found.coefficients,
                    energies: &found.energies,
                    occupations: &found.occupations,
                }],
            )
        })
        .transpose()?;
    let mut cubes = Vec::with_capacity(fields.len());
    if !fields.is_empty() {
        let grid = qemicore_props::cube::CubeGrid::around(
            mol,
            qemicore_props::cube::DEFAULT_SPACING,
            qemicore_props::cube::DEFAULT_PADDING,
        )?;
        for field in fields {
            ctx.check_cancelled()?;
            if let Field::Orbital(number) = *field {
                let orbitals = found.coefficients.cols();
                if number == 0 || number > orbitals {
                    return Err(QError::InvalidInput {
                        field: "task.cubes".into(),
                        message: format!(
                            "\"mo:{number}\" names no orbital: this job has {orbitals}, numbered \
                             from one"
                        ),
                    });
                }
                cubes.push(crate::cubes::render_column(
                    ctx,
                    mol,
                    basis,
                    &found.coefficients,
                    number - 1,
                    *field,
                    &subtitle(found, number - 1),
                    &grid,
                )?);
            } else {
                cubes.extend(crate::cubes::render_with_orbitals(
                    ctx,
                    mol,
                    basis,
                    &found.density,
                    Some(SpinDensity::Difference(&found.spin)),
                    None,
                    std::slice::from_ref(field),
                    &grid,
                )?);
            }
        }
    }
    Ok(Written {
        table: table(found),
        molden,
        cubes,
    })
}
