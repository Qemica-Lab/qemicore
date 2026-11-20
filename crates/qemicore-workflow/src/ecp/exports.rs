//! Cube and Molden files of a paired ECP reference: valence pseudo-fields only.
//!
//! Both ECP models export through this module: the LANL2DZ pairs and, since
//! 2026-10-27, the def2 pairs ([`super::general`]), whose spherical d and f
//! shells the shared Molden writer flags `[5D]` `[7F]`. The def2 files were
//! read back by PySCF's Molden loader (`tests/fixtures/def2-ecp-props`).
//!
//! A paired ECP job solves for the valence electrons alone. The core electrons
//! each potential replaces are not frozen orbitals kept somewhere out of sight:
//! they do not exist in this model, and neither does the nodal structure a
//! valence orbital would have inside the core. So every file written here is a
//! *valence pseudo* quantity, and says so where a reader will see it:
//!
//! * a `density` cube integrates to the valence electron count, not to the
//!   physical one;
//! * an orbital cube is numbered within the valence set — `mo:1` is the lowest
//!   valence pseudo-orbital, not a 1s;
//! * the atom records of every cube carry the atomic number and then the
//!   *effective ion charge*, the nuclear charge less the replaced core
//!   electrons, which is the charge the valence density balances;
//! * the Molden title carries the valence electron count and says the core is
//!   replaced, and a `[Pseudo]` section lists each atom's effective charge.
//!
//! # What is refused
//!
//! An `esp` cube. The shared evaluator adds bare nuclear charges to the
//! potential of the density it is given; handed a valence density it would
//! draw a molecule carrying the charge of its missing core electrons. A
//! potential built from the effective ion charges is not implemented, and the
//! request is refused rather than answered with the other one.
//!
//! Files on a gradient, optimization, frequency or resource job: the reference
//! exported is the one single-point SCF of an energy, dipole or quadrupole job.
//!
//! # When nothing is replaced
//!
//! A molecule of hydrogen and helium alone through the composite pair has no
//! potential on any atom. Its files are then all-electron files of the pair's
//! basis, and each says that instead of describing a core that is not there.
//!
//! # What is shared
//!
//! The fields themselves are drawn by [`crate::cubes`] — the same sampler,
//! the same spin-labelled orbital names and the same refusals as an ordinary
//! job, checked by [`cubes::admit_in_basis`] before any integral. Nothing here
//! re-implements them; this module supplies the valence reference, relabels
//! what comes back and says what it means. The request parsing, the
//! [`Reference`] view, the plan that owns the files and the comment-line edits
//! are route-neutral and live in [`crate::cubes::reference`].

use crate::cubes::{
    self, CubeFile, Field,
    reference::{
        self as shared, MAX_FIELD_BYTES, MAX_FIELDS, PROPERTIES, Rendered, layout, molden_title,
        relabel,
    },
};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{QError, Result, ctx::Ctx, schema::job::JobSpec};
use qemicore_mol::{Molecule, element::symbol};
use qemicore_props::{
    cube::{CubeGrid, DEFAULT_PADDING, DEFAULT_SPACING},
    molden,
};
use std::fmt::Write as _;

pub(super) use shared::{Plan, Reference, requested};

/// Named in an internal error about this route's files.
pub(super) const LOCATION: &str = "ecp::exports";
/// The progress stage the files are drawn in.
const STAGE: &str = "ecp/exports";
/// Appended to the plan rationale of a job that asks for files.
pub(super) const RATIONALE: &str = "; cube and Molden exports of the returned valence pseudo-reference: replaced core electrons and core orbitals are absent, atom records and the Molden [Pseudo] section carry effective ion charges, no electrostatic-potential cube";

const POTENTIAL: &str = "an \"esp\" cube is not available on a paired ECP job: the cube \
     evaluator adds bare nuclear charges to the potential of the density it is given, and \
     here that density is the valence pseudo-density, so the file would show a molecule \
     carrying the charge of its replaced core electrons. A potential from the effective ion \
     charges is not implemented; \"density\", \"spin-density\" and the orbital fields are \
     available";

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "requests": ["task.cubes", "task.molden"],
        "result": "separate workflow artifacts",
        "methods": super::METHODS,
        "properties": PROPERTIES,
        "cube_fields": [
            "density", "spin-density", "homo", "lumo", "mo:N",
            "alpha-homo", "alpha-lumo", "beta-homo", "beta-lumo", "alpha:N", "beta:N"
        ],
        "density": "valence pseudo-density of the returned reference, alpha plus beta; the replaced core electrons are absent, so the field integrates to the valence electron count over all space (the cube's own box may cut its tail) and is not the all-electron density inside the core radii",
        "no_replaced_core": "a molecule of H and He alone through LANL2DZ+6-31G has no potential on any atom; its files are all-electron files of the pair's basis and their comment line and title say so",
        "spin_density": "actual valence alpha-minus-beta electron-number density, e/bohr^3; zero for ECP-RHF/RKS; the replaced closed cores add none; not magnetization",
        "orbitals": "valence pseudo-orbitals, numbered from one within the valence set; no core orbitals exist and the nodal structure inside the core radii is not the all-electron one",
        "orbital_cube_spellings": {
            "ECP-RHF, ECP-RKS": "homo, lumo, mo:N; the one doubly occupied valence set",
            "ECP-UHF, ECP-UKS": "alpha-homo, alpha-lumo, beta-homo, beta-lumo, alpha:N, beta:N; each spin's own valence set",
            "ECP-ROHF": "mo:N on the one shared spatial set; alpha-homo, alpha-lumo, beta-homo, beta-lumo by occupation; energies, and the mixing within the doubly occupied and virtual blocks, from the selected ROHF convention"
        },
        "orbital_cube_refusals": "before any SCF: a spelling of another reference, a HOMO of a spin with no valence electrons, a LUMO of a spin whose electrons fill the basis, an index of zero or past the basis",
        "cube_atom_records": "atomic number, then the effective ion charge (nuclear charge minus replaced core electrons)",
        "esp": false,
        "esp_refusal": "the shared evaluator uses bare nuclear charges, which a valence density does not balance; an effective-ion potential is not implemented",
        "molden": "valence basis, valence orbitals and valence occupations; the title carries the valence electron count and says the core is replaced; a [Pseudo] section lists every atom's effective ion charge; [Atoms] keeps the physical atomic number",
        "molden_spin_sets": {
            "ECP-RHF, ECP-RKS": "Alpha; occupations 2/0",
            "ECP-UHF, ECP-UKS": "Alpha and Beta; occupations 1/0 per spin",
            "ECP-ROHF": "Alpha spatial set; occupations 2/1/0; selected ROHF energies"
        },
        "molden_restrictions": "angular momentum through g; one pure/Cartesian convention per d/f/g angular momentum",
        "max_cube_fields": MAX_FIELDS, "max_field_name_bytes": MAX_FIELD_BYTES,
        "max_grid_points": qemicore_props::cube::MAX_POINTS,
        "grid_spacing_bohr": DEFAULT_SPACING, "grid_padding_bohr": DEFAULT_PADDING,
        "memory": "parent-funded logical quota, admitted at planning and held through workflow handoff; returned artifacts caller-owned",
        "cache": "bypass", "cache_audit": false,
        "additional_scf": false, "core_density_reconstruction": false,
        "failure_partial_payload": false, "physical_accuracy_certified": false,
        "external_resources_required": false,
        "unsupported": [
            "esp cubes",
            "exports on gradient, optimize, frequencies and resource jobs",
            "fchk and other wavefunction-file formats"
        ]
    })
}

/// Validate the request and write the canonical field names into the identity.
pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if let Some(request) = shared::request(spec, "paired ECP", POTENTIAL)? {
        spec.task.cubes = request.fields.iter().map(|f| f.name()).collect();
    }
    Ok(())
}

fn kind(spec: &JobSpec) -> cubes::Reference {
    let method = &spec.method.method;
    if method.eq_ignore_ascii_case("ECP-RHF") || method.eq_ignore_ascii_case("ECP-RKS") {
        cubes::Reference::ClosedShell
    } else if method.eq_ignore_ascii_case("ECP-ROHF") {
        cubes::Reference::RestrictedOpen
    } else {
        cubes::Reference::Unrestricted
    }
}

/// Admit the request against the valence reference and price its storage.
///
/// The spelling of every orbital field is checked here against the method and
/// the *valence* occupation, and its index against the valence basis, by the
/// function an ordinary job uses. The grid, the text of every cube and the
/// Molden text are quoted from the molecule and the basis alone, so a plan
/// carries the export peak and a run that cannot hold it is refused before the
/// SCF.
pub(super) fn plan(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<Plan> {
    ctx.check_cancelled()?;
    let Some(request) = shared::request(spec, "paired ECP", POTENTIAL)? else {
        return Ok(Plan::default());
    };
    let (mol, basis) = (pair.molecule(), pair.basis());
    let kind = kind(spec);
    let occupation = pair.occupation();
    let occupied = [occupation.alpha, occupation.beta];
    let functions = basis.n_functions();
    cubes::admit_in_basis(&request.fields, kind, occupied, functions)?;
    let mut bytes = 0;
    let grid = if request.fields.is_empty() {
        None
    } else {
        let grid = CubeGrid::around(mol, DEFAULT_SPACING, DEFAULT_PADDING)?;
        bytes = shared::add(
            cubes::workspace_bytes(ctx, mol, basis, &request.fields, &grid)?,
            shared::relabel_bytes(mol, basis, &grid, request.fields.len())?,
        )?;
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

/// Render the requested files from the converged valence reference.
///
/// `reference` is only built when files were asked for. The files stay with
/// the plan, under their own reservation, until [`Plan::take`]; an error here
/// fails the job, because a caller who asked for a picture and got a silent
/// result has no way to tell it did not work.
pub(super) fn record<'a>(
    ctx: &Ctx,
    plan: &Plan,
    pair: &PairedBasis,
    reference: impl FnOnce() -> Reference<'a>,
) -> Result<()> {
    let Some(kind) = plan.kind else {
        return Ok(());
    };
    ctx.check_cancelled()?;
    let (mol, basis) = (pair.molecule(), pair.basis());
    let reference = reference();
    reference.admitted(kind, plan.occupied, basis.n_functions())?;
    let charges = effective_charges(pair, plan.occupied)?;
    let memory = ctx.reserve_memory(plan.bytes)?;
    let stage = memory.stage(STAGE);
    let scratch = stage.reserve_memory(plan.scratch)?;
    let mut files = Vec::new();
    if let Some(grid) = &plan.grid {
        let total = reference.total()?;
        let difference = reference.difference(&scratch, &plan.fields)?;
        let spin = match &difference {
            Some(difference) => Some(cubes::SpinDensity::Difference(&difference.density)),
            None => reference
                .closed_shell()
                .then_some(cubes::SpinDensity::ClosedShell),
        };
        files = cubes::render_owned_with_orbitals(
            &stage,
            mol,
            basis,
            &total,
            spin,
            Some(reference.orbitals),
            &plan.fields,
            grid,
        )?
        .into_files();
        for (file, field) in files.iter_mut().zip(&plan.fields) {
            stage.check_cancelled()?;
            relabel(
                file,
                &note(*field, pair.removed_core_electrons(), plan.occupied),
            )?;
            ion_records(file, mol, &charges)?;
        }
    }
    let molden = if plan.molden {
        let rows = reference.occupation_rows();
        let mut text =
            molden::write_owned(&stage, mol, basis, &reference.molden_sets(&rows))?.into_text();
        molden_title(
            &mut text,
            &molden_note(pair.removed_core_electrons(), plan.occupied),
        )?;
        pseudo_section(&mut text, mol, &charges)?;
        Some(text)
    } else {
        None
    };
    stage.check_cancelled()?;
    drop(scratch);
    drop(stage);
    plan.keep(Rendered::new(files, molden, memory), LOCATION)
}

/// Each atom's effective ion charge, checked against the valence count.
///
/// The files state that the valence density balances these charges. That is
/// only true if they sum to the valence electrons plus the molecular charge,
/// so the sum is verified rather than assumed from the pair's tables.
fn effective_charges(pair: &PairedBasis, occupied: [usize; 2]) -> Result<Vec<u32>> {
    let charges: Vec<u32> = pair
        .potentials()
        .iter()
        .map(|p| p.local().effective_charge())
        .collect();
    let mol = pair.molecule();
    let ions: i64 = charges.iter().map(|z| i64::from(*z)).sum();
    let valence = i64::try_from(occupied[0] + occupied[1]).ok();
    if charges.len() != mol.len() || valence != Some(ions - i64::from(mol.charge)) {
        return Err(QError::Internal {
            location: LOCATION.into(),
            message: "the pair's effective ion charges do not balance its valence electrons \
                      and the molecular charge"
                .into(),
        });
    }
    Ok(charges)
}

/// `count` electrons in words: "1 valence electron", "8 valence electrons".
fn electrons(count: usize, kind: &str) -> String {
    let plural = if count == 1 { "" } else { "s" };
    format!("{count} {kind}electron{plural}")
}

/// What a paired ECP field is, beyond what the shared line already says.
///
/// The count a density is said to integrate to is the integral of the field
/// over all space; the file's own box stops three bohr past the atoms and can
/// cut a valence tail, so the line says both. With no core replaced anywhere
/// in the molecule there is nothing "pseudo" to warn about, and the line says
/// that instead.
fn note(field: Field, core: u32, occupied: [usize; 2]) -> String {
    let valence = occupied[0] + occupied[1];
    let records = "atom records give the atomic number, then the effective ion charge";
    if core == 0 {
        let none = "paired ECP route with no core electrons replaced in this molecule";
        let records = format!("{records}, here the full nuclear charge");
        return match field {
            Field::SpinDensity => format!(
                "; {none}: this is the all-electron spin density of the pair's basis; {records}"
            ),
            field if field.needs_orbitals() => format!(
                "; {none}: this is an all-electron orbital of the pair's basis, numbered from \
                 the lowest; {records}"
            ),
            _ => format!(
                "; {none}: this is the all-electron density of the pair's basis; the field \
                 integrates to {} over all space and this box may cut its tail; {records}",
                electrons(valence, "")
            ),
        };
    }
    match field {
        Field::SpinDensity => format!(
            "; paired ECP valence pseudo-orbital spin density: the {core} replaced core \
             electrons are absent and, being closed shells, add none; {records}"
        ),
        field if field.needs_orbitals() => format!(
            "; paired ECP valence pseudo-orbital, numbered within the valence set: the {core} \
             replaced core electrons have no orbitals here and the nodal structure inside the \
             core radii is not the all-electron one; {records}"
        ),
        _ => format!(
            "; paired ECP valence pseudo-density: the {core} core electrons replaced by the \
             potential are absent, and inside the core radii this is not the all-electron \
             density; the field integrates to {} over all space and this box may cut its tail; \
             {records}",
            electrons(valence, "valence ")
        ),
    }
}

/// What the Molden title adds: the valence electron count, and whether a core
/// is replaced.
fn molden_note(core: u32, occupied: [usize; 2]) -> String {
    let count = format!(
        "{} ({} alpha, {} beta)",
        electrons(occupied[0] + occupied[1], "valence "),
        occupied[0],
        occupied[1]
    );
    if core == 0 {
        return format!(
            ": paired ECP route, {count}; no core electrons are replaced in this molecule, so \
             these are all-electron orbitals of the pair's basis; [Pseudo] lists the full \
             nuclear charges"
        );
    }
    format!(
        ": paired ECP valence pseudo-orbitals, {count}; {core} core electrons are replaced by \
         the effective core potential and have no orbitals here; [Pseudo] lists effective ion \
         charges"
    )
}

/// One cube atom record, in the shared writer's layout.
fn atom_record(out: &mut String, atom: &qemicore_mol::Atom, charge: f64) {
    let _ = writeln!(
        out,
        "{:5} {:12.6} {:12.6} {:12.6} {:12.6}",
        atom.z, charge, atom.position.x, atom.position.y, atom.position.z
    );
}

/// Replace the bare nuclear charge in each atom record with the effective ion
/// charge.
///
/// The shared writer has no notion of a replaced core and writes the nuclear
/// charge twice. Left alone, the second column would claim a charge the
/// density in the file does not balance. The block is replaced only if it is
/// byte for byte what that writer produces today; a layout this does not
/// recognise is an internal error, never a guess at which column to edit.
fn ion_records(file: &mut CubeFile, mol: &Molecule, charges: &[u32]) -> Result<()> {
    let mut starts = file.contents.match_indices('\n').map(|(at, _)| at + 1);
    let begin = starts.nth(5);
    let end = match mol.len() {
        0 => begin,
        atoms => starts.nth(atoms - 1),
    };
    let (Some(begin), Some(end)) = (begin, end) else {
        return Err(layout("a cube without its atom records"));
    };
    let (mut bare, mut ions) = (String::new(), String::new());
    for (atom, charge) in mol.atoms.iter().zip(charges) {
        atom_record(&mut bare, atom, f64::from(atom.z));
        atom_record(&mut ions, atom, f64::from(*charge));
    }
    if file.contents.get(begin..end) != Some(bare.as_str()) {
        return Err(layout("cube atom records in an unrecognised layout"));
    }
    file.contents.replace_range(begin..end, &ions);
    Ok(())
}

/// Insert a `[Pseudo]` section, one line per atom, ahead of the basis.
///
/// `[Atoms]` keeps the physical atomic number, which is what identifies the
/// element; this section is the format's own place for the charge the valence
/// electrons see. Every atom is listed, an all-electron one with its full
/// nuclear charge, so the section alone sums to the valence count.
fn pseudo_section(text: &mut String, mol: &Molecule, charges: &[u32]) -> Result<()> {
    let mut anchors = text.match_indices("\n[GTO]\n").map(|(at, _)| at + 1);
    let (Some(at), None) = (anchors.next(), anchors.next()) else {
        return Err(layout("a Molden text without exactly one basis section"));
    };
    let mut section = String::from("[Pseudo]\n");
    for (index, (atom, charge)) in mol.atoms.iter().zip(charges).enumerate() {
        let _ = writeln!(
            section,
            "{:<2} {:5} {:4}",
            symbol(atom.z)?,
            index + 1,
            charge
        );
    }
    text.insert_str(at, &section);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("Cl", Point::bohr(0., 0., 4.5)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    fn cube(mol: &Molecule) -> CubeFile {
        let grid = CubeGrid::around(mol, 2., 1.).unwrap();
        let values = vec![0.25; grid.len()];
        CubeFile {
            name: "density.cube".into(),
            contents: qemicore_props::cube::write(mol, &grid, &values, "title", "what").unwrap(),
        }
    }

    /// The edits touch the second comment line and the charge column of the
    /// atom records, and nothing else: every other byte of the shared
    /// writer's text survives, so a reader finds the same grid and values.
    #[test]
    fn relabelling_changes_only_the_comment_and_the_charge_column() {
        let mol = molecule();
        let original = cube(&mol);
        let mut edited = cube(&mol);
        relabel(&mut edited, "; valence only\nstill one line").unwrap();
        ion_records(&mut edited, &mol, &[1, 7]).unwrap();
        let before: Vec<&str> = original.contents.lines().collect();
        let after: Vec<&str> = edited.contents.lines().collect();
        assert_eq!(before.len(), after.len());
        assert_eq!(after[1], "what; valence only still one line");
        // Atomic number, then the charge: 11 and 17 stay, 1 and 7 replace them.
        let record = |line: &str| -> Vec<f64> {
            line.split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect()
        };
        assert_eq!(record(before[6])[..2], [11., 11.]);
        assert_eq!(record(after[6])[..2], [11., 1.]);
        assert_eq!(record(after[7])[..2], [17., 7.]);
        assert_eq!(record(before[7])[2..], record(after[7])[2..]);
        for (index, (a, b)) in before.iter().zip(&after).enumerate() {
            assert!(a == b || [1, 6, 7].contains(&index), "line {index} changed");
        }
    }

    /// A layout these edits do not recognise is an internal error that leaves
    /// the text alone, never a guess at which column or line to rewrite.
    #[test]
    fn an_unrecognised_layout_is_refused_untouched() {
        let mol = molecule();
        // Atom records that are not the bare-charge records the writer emits.
        let mut shifted = cube(&mol);
        shifted.contents = shifted.contents.replacen("   11.000000", "   10.000000", 1);
        let kept = shifted.contents.clone();
        assert_eq!(
            ion_records(&mut shifted, &mol, &[1, 7]).unwrap_err().code(),
            "INTERNAL"
        );
        assert_eq!(shifted.contents, kept);
        let mut short = CubeFile {
            name: "x.cube".into(),
            contents: "one line\n".into(),
        };
        assert_eq!(
            relabel(&mut short, "; note").unwrap_err().code(),
            "INTERNAL"
        );
        assert_eq!(
            ion_records(&mut short, &mol, &[1, 7]).unwrap_err().code(),
            "INTERNAL"
        );
        assert_eq!(short.contents, "one line\n");

        for text in [
            "[Molden Format]\n[Atoms] AU\n",
            "[Molden Format]\n[Title]\nNaCl",
        ] {
            let mut text = text.to_owned();
            let kept = text.clone();
            assert_eq!(
                molden_title(&mut text, ": note").unwrap_err().code(),
                "INTERNAL"
            );
            assert_eq!(text, kept);
        }
        for text in ["[Molden Format]\n[MO]\n", "a\n[GTO]\nb\n[GTO]\nc\n"] {
            let mut text = text.to_owned();
            let kept = text.clone();
            assert_eq!(
                pseudo_section(&mut text, &mol, &[1, 7]).unwrap_err().code(),
                "INTERNAL"
            );
            assert_eq!(text, kept);
        }
    }

    /// The Molden edits land in the title line and in a section of their own
    /// ahead of the basis, one line per atom with its effective charge.
    #[test]
    fn the_molden_title_and_pseudo_section_are_inserted_where_readers_look() {
        let mol = molecule();
        let mut text =
            "[Molden Format]\n[Title]\nNaCl in LANL2DZ\n[Atoms] AU\nNa 1 11 0 0 0\n[GTO]\n[MO]\n"
                .to_owned();
        molden_title(&mut text, ": 8 valence electrons").unwrap();
        pseudo_section(&mut text, &mol, &[1, 7]).unwrap();
        assert_eq!(
            text,
            "[Molden Format]\n[Title]\nNaCl in LANL2DZ: 8 valence electrons\n[Atoms] AU\n\
             Na 1 11 0 0 0\n[Pseudo]\nNa     1    1\nCl     2    7\n[GTO]\n[MO]\n"
        );
    }

    /// Each line says what is true of the molecule it describes: a replaced
    /// core where there is one, an all-electron file where there is none, and
    /// a count that is the field's integral over all space, not the box's.
    #[test]
    fn notes_describe_a_replaced_core_only_where_one_is_replaced() {
        let orbital = Field::Orbital(1);
        for field in [Field::Density, Field::SpinDensity, orbital] {
            let replaced = note(field, 10, [4, 4]);
            assert!(replaced.contains("valence pseudo-"), "{replaced}");
            assert!(replaced.ends_with("then the effective ion charge"));
            let none = note(field, 0, [1, 1]);
            assert!(none.contains("no core electrons replaced in this molecule"));
            assert!(none.contains("all-electron"), "{none}");
            assert!(none.ends_with("here the full nuclear charge"));
            for word in ["pseudo", "absent", "core radii", "valence"] {
                assert!(!none.contains(word), "{word:?} in {none}");
            }
            for text in [replaced, none] {
                assert!(text.starts_with("; ") && !text.contains('\n'));
                assert!(text.len() < shared::SUBTITLE_BYTES / 2);
            }
        }
        let density = note(Field::Density, 10, [4, 4]);
        assert!(density.contains("the 10 core electrons replaced by the potential are absent"));
        assert!(density.contains("inside the core radii this is not the all-electron density"));
        assert!(density.contains(
            "the field integrates to 8 valence electrons over all space and this box may cut \
             its tail"
        ));
        // One electron is not "1 electrons".
        assert!(note(Field::Density, 10, [1, 0]).contains("to 1 valence electron over"));
        assert!(note(Field::Density, 0, [1, 0]).contains("to 1 electron over"));
        assert!(note(Field::Density, 0, [1, 1]).contains("to 2 electrons over"));

        assert_eq!(
            molden_note(10, [4, 3]),
            ": paired ECP valence pseudo-orbitals, 7 valence electrons (4 alpha, 3 beta); 10 \
             core electrons are replaced by the effective core potential and have no orbitals \
             here; [Pseudo] lists effective ion charges"
        );
        assert!(molden_note(10, [1, 0]).contains(" 1 valence electron (1 alpha, 0 beta);"));
        let none = molden_note(0, [1, 1]);
        assert!(none.contains("2 valence electrons (1 alpha, 1 beta)"));
        assert!(none.contains("no core electrons are replaced in this molecule"));
        assert!(none.contains("all-electron orbitals"));
        assert!(!none.contains("pseudo-orbitals") && !none.contains("effective ion"));
    }
}
