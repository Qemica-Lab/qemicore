//! Automatic auxiliary sets: `engine.auxiliary` and
//! `engine.auxiliary_correlation` naming `"auto"`, `"auto-small"`,
//! `"auto-large"` or `"auto-very-large"` in place of a vendored fitting set.
//!
//! The generator is [`qemicore_ints::autoaux`], with its own card: a set
//! made from the orbital basis alone, for an orbital basis or an element
//! that has no vendored fitting set. `"auto"` is the unpruned primitive set
//! at the default Cholesky threshold; the other three are the published
//! pruned and contracted settings. The spelling is the member's canonical
//! value, so a job that names one has its own identity and no other job's
//! moves.
//!
//! The fitted Fock build and the fitted MP2 take the generated set through
//! [`qemicore_ints::autoaux::fitting_basis`], the same call that builds a
//! vendored set for every other name.
//!
//! # What is refused
//!
//! [`validate_request`] is a positive list: a molecular single-point energy
//! by Hartree–Fock, Kohn–Sham or MP2 with `engine.fock = "df"`. Every other
//! property and route that reads a fitting set by name — gradients,
//! response, coupled cluster on factors, multireference perturbation
//! theory, cells — was not measured with a generated set and is refused by
//! name.
//!
//! Two refusals follow from the method itself:
//!
//! - **An orbital basis without polarization functions on any atom.** The
//!   candidates are products of functions on one centre, so such an atom
//!   gets no auxiliary angular momentum for products on two centres: the
//!   measured error of the Hartree–Fock plus MP2 energy stays near 70 to 80
//!   μEh per electron on water in STO-3G and 6-31G, above the fitting
//!   allowance the budget states. Refused, naming the atom.
//! - **The unpruned set of an orbital basis with `g` functions** would carry
//!   auxiliary shells above the fitting kernel's ceiling; the library
//!   refuses it and the refusal is surfaced here with the pruned spellings.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{GeneratedAuxiliaryAtom, GeneratedAuxiliaryInfo};
use qemicore_common::{QError, Result};
use qemicore_ints::autoaux;
use qemicore_mol::Molecule;

/// The two members that may name a generated set.
pub(crate) const FIELDS: [&str; 2] = ["engine.auxiliary", "engine.auxiliary_correlation"];

/// What a generated set says of itself.
pub(crate) const STATEMENT: &str = "Generated from the orbital basis alone by a pivoted Cholesky \
    decomposition of the one-centre product space (Lehtola 2021; pruned and contracted settings \
    of Lehtola 2023). It is for coverage, not speed: the unpruned set is several times the size \
    of a hand-optimized fitting set, and a vendored set is the better choice where one exists. \
    Measured in the library at the default threshold: 1.3 microhartree per electron on water in \
    cc-pVDZ for the Hartree-Fock plus MP2 energy. The fitting allowance in the budget is the one \
    a vendored set carries and was not recalibrated for generated sets.";

const HINT: &str = "an automatic auxiliary set is wired on a molecular single-point energy by \
    Hartree-Fock, Kohn-Sham or MP2 with engine.fock = \"df\" on one basis set (method.method, \
    functional, basis, frozen_core; engine.grid and SCF controls). Name a vendored fitting set \
    for the named member's route, or drop the member";

/// Members of `method` a job with a generated set reads.
const METHOD: [&str; 4] = ["method", "functional", "basis", "frozen_core"];

/// Members of `engine` it reads: the SCF controls, the fit and the
/// quadrature.
const ENGINE: [&str; 12] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "auxiliary",
    "auxiliary_correlation",
    "second_order",
    "stability",
    "grid",
];

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The members of the request that name a generated set, each with its
/// spelling and options.
fn named(spec: &JobSpec) -> Vec<(&'static str, &'static str, autoaux::Options)> {
    [
        (FIELDS[0], spec.engine.auxiliary.as_deref()),
        (FIELDS[1], spec.engine.auxiliary_correlation.as_deref()),
    ]
    .into_iter()
    .filter_map(|(field, name)| {
        name.and_then(autoaux::named)
            .map(|(spelling, options)| (field, spelling, options))
    })
    .collect()
}

/// The highest angular momentum of the shells on each atom of `basis`.
fn highest_l(mol: &Molecule, basis: &BasisSet) -> Vec<Option<u32>> {
    (0..mol.atoms.len())
        .map(|atom| {
            basis
                .shells
                .iter()
                .filter(|shell| shell.atom == atom)
                .map(|shell| shell.l)
                .max()
        })
        .collect()
}

/// Refuse an orbital basis that leaves an atom without polarization
/// functions: no shell above the highest angular momentum occupied in the
/// element's ground state.
fn admit_polarization(field: &str, spelling: &str, mol: &Molecule, basis: &BasisSet) -> Result<()> {
    for (index, (atom, highest)) in mol.atoms.iter().zip(highest_l(mol, basis)).enumerate() {
        let Some(highest) = highest else { continue };
        let occupied = autoaux::occupied_l(atom.z);
        if highest <= occupied {
            let symbol = qemicore_mol::element::symbol(atom.z).unwrap_or("?");
            return Err(refuse(
                format!(
                    "{field} = \"{spelling}\" on the orbital basis {}: atom {} ({symbol}) carries \
                     no polarization functions (its highest shell is l = {highest}, and l = \
                     {occupied} is occupied in its ground state)",
                    basis.name,
                    index + 1
                ),
                "the generated set is made of one-centre products, so an atom without \
                 polarization functions gets no auxiliary angular momentum for products on two \
                 centres: the measured fitting error stays near 70 microhartree per electron on \
                 6-31G and STO-3G, above the fitting allowance. Name a vendored fitting set \
                 (def2-universal-JKFIT), or use a polarized orbital basis such as cc-pVDZ",
            ));
        }
    }
    Ok(())
}

/// Generate the set a slot names, with the library's refusal of an unpruned
/// set above the kernel's ceiling surfaced under the member's name.
fn generate(
    ctx: &Ctx,
    field: &str,
    spelling: &str,
    options: &autoaux::Options,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<autoaux::Generated> {
    autoaux::generate(ctx, mol, basis, options).map_err(|error| match error {
        QError::Unsupported { what, .. } => refuse(
            format!(
                "{field} = \"{spelling}\" on the orbital basis {}: {what}",
                basis.name
            ),
            "the unpruned set of an orbital basis with g functions needs auxiliary shells above \
             the fitting kernel's ceiling; name a pruned set, \"auto-large\" or \
             \"auto-very-large\" (or \"auto-small\"), or a vendored fitting set",
        ),
        other => other,
    })
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::Unsupported`] naming the member of the request a generated set
/// is not wired with, an atom without polarization functions, and a set the
/// generator refuses.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let slots = named(spec);
    let Some((first, spelling, _)) = slots.first().copied() else {
        return Ok(());
    };
    let subject = format!("{first} = \"{spelling}\"");
    if let Some(member) = crate::mp2_variants::outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(refuse(format!("{subject} on a job with {member}"), HINT));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF" | "MP2") {
        return Err(refuse(
            format!("{subject} with method.method = {:?}", spec.method.method),
            HINT,
        ));
    }
    if crate::mean_field::named(spec).is_some()
        || crate::double_hybrid::named(spec).is_some()
        || crate::double_hybrid::resembles(spec.method.functional.trim())
    {
        return Err(refuse(
            format!(
                "{subject} with the functional {}",
                spec.method.functional.trim()
            ),
            HINT,
        ));
    }
    if spec.engine.fock.as_deref() != Some("df") {
        return Err(refuse(
            format!(
                "{subject} without engine.fock = \"df\" (engine.fock is {:?})",
                spec.engine.fock.as_deref().unwrap_or("absent")
            ),
            "a generated set fits a density-fitted Fock build and the correlation integrals of \
             the MP2 that follows it; set engine.fock = \"df\"",
        ));
    }
    // The structure-dependent refusals. A molecule or basis that cannot be
    // built is the ordinary route's refusal, in its own words.
    let Ok(mol) = crate::settings::molecule_of(spec) else {
        return Ok(());
    };
    let Ok(basis) = BasisSet::build(&spec.method.basis, &mol) else {
        return Ok(());
    };
    let ctx = Ctx::new();
    for (field, spelling, options) in slots {
        admit_polarization(field, spelling, &mol, &basis)?;
        generate(&ctx, field, spelling, &options, &mol, &basis)?;
    }
    Ok(())
}

/// The record of every generated set among `slots`: `(member, name)` pairs
/// as the run resolved them. Empty for a job that names vendored sets.
///
/// # Errors
/// As [`autoaux::generate`].
pub(crate) fn generated(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    slots: &[(&str, Option<&str>)],
) -> Result<Vec<GeneratedAuxiliaryInfo>> {
    let mut out = Vec::new();
    for (field, name) in slots {
        let Some((spelling, options)) = name.and_then(autoaux::named) else {
            continue;
        };
        let set = generate(ctx, field, spelling, &options, mol, basis)?;
        out.push(GeneratedAuxiliaryInfo {
            slot: (*field).to_owned(),
            requested: spelling.to_owned(),
            name: set.basis.name.clone(),
            functions: set.basis.n_functions(),
            atoms: set
                .atoms
                .iter()
                .map(|atom| GeneratedAuxiliaryAtom {
                    atom: atom.atom,
                    element: qemicore_mol::element::symbol(atom.z)
                        .unwrap_or("?")
                        .to_owned(),
                    candidates: atom.candidates.clone(),
                    primitives: atom.primitives.clone(),
                    shells: atom.shells.clone(),
                })
                .collect(),
            statement: STATEMENT.to_owned(),
        });
    }
    Ok(out)
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "members": FIELDS,
        "values": autoaux::NAMED.map(|(name, _)| name),
        "library": "qemicore_ints::autoaux",
        "auto": "the unpruned primitive set at the default Cholesky threshold (1e-7)",
        "auto-small": "l_inc = 0, contraction 1e-4",
        "auto-large": "l_inc = 1, contraction 1e-5",
        "auto-very-large": "l_inc = 1, contraction 1e-6",
        "request": "engine.fock = \"df\" with engine.auxiliary and/or engine.auxiliary_correlation naming one of the values, on a molecular single-point energy by Hartree-Fock, Kohn-Sham or MP2",
        "written_back": "the spelling, in lower case; a job that names a vendored set is the job it was",
        "reported": "fitting.generated: per slot the generated basis's name (options and orbital basis), its function count, and per atom the candidates, primitives and shells of each angular momentum",
        "refused": "an orbital basis that leaves an atom without polarization functions (the fitting error stays near 70 microhartree per electron on 6-31G and STO-3G); the unpruned set of an orbital basis with g functions (name a pruned set); every property but the energy; coupled cluster, multireference, excitations and response on fitted integrals; cells, ECP and X2C; solvent and embedding; basis-set ladders and the contract",
        "statement": STATEMENT
    })
}
