//! `vasprun.xml`, on fixtures typed by hand from the VASP Wiki's description
//! of the file. No file here was written by VASP; every expected number
//! below was typed by hand beside the fixture it is in.

#![allow(
    clippy::float_cmp,
    reason = "a decimal read from a fixture is compared with the same decimal typed here; \
              both are its correctly rounded double"
)]

mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::materials::vasprun::{self, Atom, Energy, Parameters, Vasprun};
use qemicore_interop::materials::xml;

/// A single-point run: one `<calculation>`, no spin polarisation.
const SI2: &str = include_str!("fixtures/materials/vasprun_si2.xml");
/// Two ionic steps in `<calculation>` blocks, collinear spin polarisation.
const FEO: &str = include_str!("fixtures/materials/vasprun_feo_spin.xml");
/// Two ionic steps as flat blocks under `<modeling>`, the wiki's layout.
const MD: &str = include_str!("fixtures/materials/vasprun_md_flat.xml");

/// `count` pieces of text, one after another.
fn repeated(count: usize, piece: impl Fn(usize) -> String) -> String {
    let mut text = String::new();
    for index in 0..count {
        text.push_str(&piece(index));
    }
    text
}

fn read(text: &str) -> Vasprun {
    vasprun::run(&Ctx::new(), text).unwrap_or_else(|error| panic!("{error}"))
}

/// `text` with its first `from` replaced by `to`.
fn edit(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "the fixture has no {from:?}");
    text.replacen(from, to, 1)
}

/// `text` with its last `from` replaced by `to`.
fn edit_last(text: &str, from: &str, to: &str) -> String {
    let at = text
        .rfind(from)
        .unwrap_or_else(|| panic!("the fixture has no {from:?}"));
    format!("{}{to}{}", &text[..at], &text[at + from.len()..])
}

/// `text` without everything from its first `from` through the next `to`.
fn cut(text: &str, from: &str, to: &str) -> String {
    let start = text
        .find(from)
        .unwrap_or_else(|| panic!("the fixture has no {from:?}"));
    let end = start
        + text[start..]
            .find(to)
            .unwrap_or_else(|| panic!("the fixture has no {to:?}"))
        + to.len();
    format!("{}{}", &text[..start], &text[end..])
}

/// `(kind, line, message)` of the refusal of `text`.
fn refusal(text: &str) -> (&'static str, usize, String) {
    let line = |located: &str| {
        located
            .strip_prefix("vasprun:line ")
            .and_then(|rest| rest.split(':').next())
            .and_then(|number| number.parse::<usize>().ok())
            .unwrap_or_else(|| panic!("no line in {located:?}"))
    };
    match vasprun::run(&Ctx::new(), text).expect_err("the text was read") {
        QError::InvalidInput { field, message } => ("invalid", line(&field), message),
        QError::Unsupported { what, hint } => (
            "unsupported",
            line(&what),
            format!("{what} {}", hint.unwrap_or_default()),
        ),
        other => panic!("unexpected error {other:?}"),
    }
}

fn names(energies: &[Energy]) -> Vec<(&str, f64)> {
    energies
        .iter()
        .map(|energy| (energy.name.as_str(), energy.value_ev))
        .collect()
}

#[test]
fn a_single_point_file_reads_field_by_field() {
    let run = read(SI2);

    assert_eq!(run.species.len(), 1);
    let silicon = &run.species[0];
    assert_eq!(silicon.element, "Si");
    assert_eq!(silicon.atoms, 2);
    assert_eq!(silicon.mass_u, 28.085);
    assert_eq!(silicon.valence_electrons, 4.0);
    assert_eq!(silicon.pseudopotential, "PAW_PBE Si 05Jan2001");
    let atom = Atom {
        element: "Si".to_owned(),
        species: 0,
    };
    assert_eq!(run.atoms, [atom.clone(), atom]);

    // `finalpos`, not `initialpos`, whose basis is 2.7.
    assert_eq!(
        run.final_structure.lattice_angstrom,
        [
            [0.0, 2.715, 2.715],
            [2.715, 0.0, 2.715],
            [2.715, 2.715, 0.0]
        ]
    );
    assert_eq!(
        run.final_structure.positions_fractional,
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    );

    assert_eq!(run.kpoints, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]);
    assert_eq!(run.kpoint_weights, [0.25, 0.75]);
    assert_eq!(
        run.parameters,
        Parameters {
            ispin: Some(1),
            noncollinear: Some(false),
            nbands: Some(3),
            nelect: Some(8.0),
        }
    );

    assert_eq!(run.ionic_steps, 1);
    let step = run.final_step.expect("one step");
    assert_eq!(step.structure.as_ref(), Some(&run.final_structure));
    assert_eq!(
        step.forces_ev_per_angstrom.as_deref(),
        Some(&[[0.0125, -0.005, 0.0], [-0.0125, 0.005, 0.0]][..])
    );
    assert_eq!(
        step.stress_kb,
        Some([[-1.5, 0.25, 0.0], [0.25, -1.5, 0.0], [0.0, 0.0, -2.75]])
    );
    // Each energy under its own name, in file order; the 99.0 of the
    // electronic step inside `<scstep>` is not one of them.
    assert_eq!(
        names(&step.energies_ev),
        [
            ("e_fr_energy", -10.845),
            ("e_wo_entrp", -10.8425),
            ("e_0_energy", -10.84375),
        ]
    );
    assert_eq!(step.fermi_energy_ev, Some(5.875));

    let bands = step.eigenvalues.expect("eigenvalues");
    assert_eq!((bands.spins, bands.kpoints, bands.bands), (1, 2, 3));
    assert_eq!(bands.energies_ev, [-6.25, 5.75, 8.125, -4.5, 2.375, 9.0]);
    assert_eq!(bands.occupations, [1.0, 1.0, 0.0, 1.0, 0.5, 0.0]);
    assert_eq!(bands.band(0, 1, 1), Some((2.375, 0.5)));
    assert_eq!(bands.band(0, 0, 2), Some((8.125, 0.0)));
    assert_eq!(bands.band(1, 0, 0), None);
    assert_eq!(bands.band(0, 2, 0), None);
    assert_eq!(bands.band(0, 0, 3), None);
}

#[test]
fn spin_polarised_bands_are_two_sets_and_the_last_step_is_read() {
    let run = read(FEO);
    assert_eq!(
        run.atoms,
        [
            Atom {
                element: "Fe".to_owned(),
                species: 0
            },
            Atom {
                element: "O".to_owned(),
                species: 1
            },
        ]
    );
    assert_eq!(run.species[0].mass_u, 55.847);
    assert_eq!(run.species[1].valence_electrons, 6.0);
    assert_eq!(run.species[1].pseudopotential, "PAW_PBE O 08Apr2002");
    assert_eq!(run.parameters.ispin, Some(2));
    assert_eq!(run.parameters.nelect, Some(14.0));

    // Two `<calculation>` blocks; every field is from the second.
    assert_eq!(run.ionic_steps, 2);
    let step = run.final_step.expect("two steps");
    let structure = step.structure.expect("the step's structure");
    assert_eq!(structure.lattice_angstrom[2], [0.0, 0.0, 4.125]);
    assert_eq!(structure.positions_fractional[1], [0.5, 0.5, 0.4375]);
    assert_eq!(
        step.forces_ev_per_angstrom.as_deref(),
        Some(&[[0.0, 0.0, 0.015_625], [0.0, 0.0, -0.015_625]][..])
    );
    assert_eq!(
        step.stress_kb,
        Some([[3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, -0.25]])
    );
    assert_eq!(
        names(&step.energies_ev),
        [
            ("e_fr_energy", -12.5),
            ("e_wo_entrp", -12.375),
            ("e_0_energy", -12.4375),
        ]
    );
    assert_eq!(step.fermi_energy_ev, Some(0.625));

    let bands = step.eigenvalues.expect("eigenvalues");
    assert_eq!((bands.spins, bands.kpoints, bands.bands), (2, 2, 3));
    assert_eq!(
        bands.energies_ev,
        [
            -7.5, -1.25, 2.5, -7.0, -0.5, 3.0, // spin 1: k-point 1, k-point 2
            -6.5, 0.25, 4.5, -6.0, 1.0, 5.0, // spin 2
        ]
    );
    assert_eq!(
        bands.occupations,
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.75, 0.0, 1.0, 0.25, 0.0]
    );
    assert_eq!(bands.band(1, 0, 1), Some((0.25, 0.75)));
    assert_eq!(bands.band(1, 1, 2), Some((5.0, 0.0)));
    assert_eq!(bands.band(0, 1, 0), Some((-7.0, 1.0)));
}

#[test]
fn the_flat_layout_of_the_wiki_reads_its_last_step() {
    let run = read(MD);
    assert_eq!(run.ionic_steps, 2);
    assert_eq!(run.atoms.len(), 2);
    assert_eq!(run.species[0].element, "Ar");
    assert_eq!(run.kpoints, [[0.0, 0.0, 0.0]]);
    assert_eq!(run.kpoint_weights, [1.0]);
    // No `<parameters>` block in this file.
    assert_eq!(
        run.parameters,
        Parameters {
            ispin: None,
            noncollinear: None,
            nbands: None,
            nelect: None,
        }
    );
    // The step's own structure and `finalpos` are different geometries
    // here, and both are returned.
    assert_eq!(
        run.final_structure.positions_fractional,
        [[0.03125, 0.0, 0.0], [0.46875, 0.0, 0.0]]
    );
    let step = run.final_step.expect("two steps");
    assert_eq!(
        step.structure.expect("structure").positions_fractional,
        [[0.015_625, 0.0, 0.0], [0.484_375, 0.0, 0.0]]
    );
    assert_eq!(
        step.forces_ev_per_angstrom.as_deref(),
        Some(&[[0.125, 0.0, -0.0625], [-0.125, 0.0, 0.0625]][..])
    );
    assert_eq!(
        step.stress_kb,
        Some([[2.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 3.0]])
    );
    assert_eq!(
        names(&step.energies_ev),
        [
            ("e_fr_energy", -1.25),
            ("e_wo_entrp", -1.25),
            ("e_0_energy", -1.25),
            ("kinetic", 0.75),
            ("lattice kinetic", 0.0),
            ("total", -0.5),
        ]
    );
    assert_eq!(step.eigenvalues, None);
    assert_eq!(step.fermi_energy_ev, None);
}

#[test]
fn absent_optional_sections_are_none_and_spinor_bands_are_marked() {
    // No ionic step at all.
    let run = read(&cut(SI2, " <calculation>", " </calculation>\n"));
    assert_eq!((run.ionic_steps, run.final_step), (0, None));
    assert_eq!(run.atoms.len(), 2);

    // A step with nothing but its eigenvalues.
    let mut bare = cut(SI2, "  <structure>", "  </structure>\n");
    for (from, to) in [
        ("  <varray name=\"forces\" >", "  </varray>\n"),
        ("  <varray name=\"stress\" >", "  </varray>\n"),
        (
            "  <energy>\n   <i name=\"e_fr_energy\">    -10.8",
            "  </energy>\n",
        ),
        ("  <dos>", "  </dos>\n"),
    ] {
        bare = cut(&bare, from, to);
    }
    let step = read(&bare).final_step.expect("one step");
    assert_eq!(step.structure, None);
    assert_eq!(step.forces_ev_per_angstrom, None);
    assert_eq!(step.stress_kb, None);
    assert!(step.energies_ev.is_empty());
    assert_eq!(step.fermi_energy_ev, None);
    assert_eq!(step.eigenvalues.expect("eigenvalues").bands, 3);

    // Without `<parameters>` nothing is cross-checked and nothing is known.
    let run = read(&cut(SI2, " <parameters>", " </parameters>\n"));
    assert_eq!(run.parameters.noncollinear, None);
    assert_eq!(run.parameters.ispin, None);
    assert_eq!(run.final_step.unwrap().eigenvalues.unwrap().spins, 1);

    // A noncollinear run: `ISPIN` is ignored by the program, the one set of
    // bands is spinors, and the record says so.
    let spinor = edit(
        SI2,
        "name=\"LNONCOLLINEAR\"> F ",
        "name=\"LNONCOLLINEAR\"> T ",
    );
    let spinor = edit(&spinor, "name=\"ISPIN\">     1<", "name=\"ISPIN\">     2<");
    let run = read(&spinor);
    assert_eq!(run.parameters.noncollinear, Some(true));
    assert_eq!(run.final_step.unwrap().eigenvalues.unwrap().spins, 1);

    // Fortran's `D` exponent is a number; an attribute label may be padded.
    let run = read(&edit(SI2, "      5.87500000 </i>", " 0.5875D+01 </i>"));
    assert_eq!(run.final_step.unwrap().fermi_energy_ev, Some(5.875));
    let run = read(&edit(SI2, "name=\"efermi\"", "name=\" efermi \""));
    assert_eq!(run.final_step.unwrap().fermi_energy_ev, Some(5.875));
}

#[test]
fn an_overflowed_fortran_field_refuses_the_file_at_its_line() {
    // Never zero, never skipped: the band, a force, the Fermi energy, a mass.
    for (from, to, line) in [
        ("    5.7500    1.0000", "    ******    1.0000", 118),
        ("    2.3750    0.5000", "    2.3750    ******", 123),
        (
            "       0.01250000      -0.00500000",
            "       **********      -0.00500000",
            94,
        ),
        ("      5.87500000 </i>", " *************** </i>", 131),
        ("<c>     28.08500000</c>", "<c>     ***********</c>", 56),
        ("    -10.84250000 </i>", "    ************ </i>", 104),
    ] {
        let (kind, at, message) = refusal(&edit(SI2, from, to));
        assert_eq!((kind, at), ("invalid", line), "{to}: {message}");
        assert!(
            message.contains("overflowed its Fortran format"),
            "{to}: {message}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_numbers_and_shapes_are_refused_with_their_line() {
    let cases: &[(&str, &str, usize, &str)] = &[
        // Numbers.
        (
            "      -0.00500000       0.00000000 </v>",
            "      NaN       0.00000000 </v>",
            94,
            "`NaN` in `<v>` is not a finite number",
        ),
        (
            "    9.0000    0.0000 </r>",
            "    1e400    0.0000 </r>",
            124,
            "`1e400` in `<r>` is not a finite number",
        ),
        (
            "    -10.84375000 </i>",
            "    -10.84375000-100 </i>",
            105,
            "is not a finite number",
        ),
        (
            "name=\"NELECT\">      8.00000000<",
            "name=\"NELECT\">eight<",
            29,
            "`eight` in `<i>`",
        ),
        (
            "<c>      4.00000000</c>",
            "<c>      inf</c>",
            56,
            "`inf` in `<c>`",
        ),
        // Vectors of the wrong length.
        (
            "<v>       0.25000000 </v>",
            "<v>       0.25000000 0.5 </v>",
            22,
            "more than the 1 numbers expected",
        ),
        (
            "       0.01250000      -0.00500000       0.00000000",
            "       0.01250000      -0.00500000",
            94,
            "holds 2 numbers where 3 are expected",
        ),
        (
            "<v>       0.50000000       0.00000000       0.00000000 </v>",
            "<v> 0.5 0.0 0.0 0.0 </v>",
            19,
            "more than the 3 numbers expected",
        ),
        (
            "    8.1250    0.0000 </r>",
            "    8.1250 </r>",
            119,
            "holds 1 numbers where 2 are expected",
        ),
        (
            "      5.87500000 </i>",
            " </i>",
            131,
            "holds 0 numbers where 1 are expected",
        ),
        // Counts that disagree.
        (
            "   <v>       0.75000000 </v>\n",
            "",
            21,
            "1 weights for 2 k-points",
        ),
        (
            "   <v>      -0.01250000       0.00500000       0.00000000 </v>\n",
            "",
            93,
            "1 forces for the 2 atoms",
        ),
        (
            "   <v>       0.00000000       0.00000000      -2.75000000 </v>\n",
            "",
            97,
            "the stress tensor holds 2 rows where 3",
        ),
        (
            "       <r>    9.0000    0.0000 </r>\n",
            "",
            121,
            "2 bands at this k-point where earlier ones have 3",
        ),
        (
            "name=\"NBANDS\">     3<",
            "name=\"NBANDS\">     4<",
            108,
            "3 bands per k-point where `NBANDS` is 4",
        ),
        (
            "name=\"ISPIN\">     1<",
            "name=\"ISPIN\">     2<",
            108,
            "1 spin sets where `ISPIN` is 2",
        ),
        (
            "<atoms>       2 </atoms>",
            "<atoms>       3 </atoms>",
            39,
            "2 rows in the `atoms` table for the 3 of `<atoms>`",
        ),
        (
            "<types>       1 </types>",
            "<types>       2 </types>",
            48,
            "1 rows in the `atomtypes` table for the 2 of `<types>`",
        ),
        (
            "<rc><c>   2</c><c>Si</c>",
            "<rc><c>   3</c><c>Si</c>",
            39,
            "2 atoms of `Si` in the `atoms` table where `atomspertype` says 3",
        ),
        // Parameters.
        (
            "name=\"ISPIN\">     1<",
            "name=\"ISPIN\">     3<",
            31,
            "`ISPIN` is `3`, neither 1 nor 2",
        ),
        (
            "name=\"LNONCOLLINEAR\"> F ",
            "name=\"LNONCOLLINEAR\"> .FALSE. ",
            32,
            "neither `T` nor `F`",
        ),
        (
            "<i type=\"logical\" name=\"LNONCOLLINEAR\"> F  </i>",
            "<i type=\"int\" name=\"ISPIN\">     1</i>",
            32,
            "`ISPIN` appears twice in `<parameters>`",
        ),
        (
            "name=\"NBANDS\">     3<",
            "name=\"NBANDS\">    -3<",
            28,
            "is not a count",
        ),
        // The atom tables.
        (
            "<atoms>       2 </atoms>",
            "<atoms>  two </atoms>",
            37,
            "`two` in `<atoms>` is not a count",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>Si</c><c>   2</c></rc>",
            44,
            "atom type 2 where the `atomtypes` table has 1 rows",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>Si</c><c>   0</c></rc>",
            44,
            "atom type 0 where",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>Ge</c><c>   1</c></rc>",
            44,
            "an atom `Ge` of type 1, which the `atomtypes` table calls `Si`",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>Si</c></rc>",
            44,
            "an `<rc>` row with 1 cells where 2 are expected",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>Si</c><c>1</c><c>1</c></rc>",
            44,
            "holds 2 `<c>` cells and nothing else",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<r><c>Si</c><c>   1</c></r>",
            44,
            "`<r>` where an `<rc>` row is expected",
        ),
        (
            "<rc><c>Si</c><c>   1</c></rc>",
            "<rc><c>  </c><c>   1</c></rc>",
            44,
            "an empty element symbol",
        ),
        (
            "<field type=\"int\">atomtype</field>",
            "<field type=\"int\">species</field>",
            42,
            "field `species` where field 2 of this array is read as `atomtype`",
        ),
        (
            "<dimension dim=\"1\">ion</dimension>",
            "<dimension dim=\"1\">atom</dimension>",
            40,
            "dimension `atom`",
        ),
        (
            "   <field>mass</field>\n",
            "",
            52,
            "field `valence` where field 3 of this array is read as `mass`",
        ),
        // The eigenvalue array must declare itself as the one read.
        (
            "<dimension dim=\"1\">band</dimension>",
            "<dimension dim=\"1\">kpoint</dimension>",
            109,
            "dimension `kpoint` (dim \"1\") where dimension 1 of this array is read as `band`",
        ),
        (
            "<dimension dim=\"3\">spin</dimension>",
            "<dimension dim=\"1\">spin</dimension>",
            111,
            "where dimension 3 of this array is read as `spin`",
        ),
        (
            "    <dimension dim=\"3\">spin</dimension>\n",
            "",
            108,
            "declares 2 dimensions and 2 fields where 3 and 2 are expected",
        ),
        (
            "<field>occ</field>",
            "<field>weight</field>",
            113,
            "field `weight` where field 2 of this array is read as `occ`",
        ),
        (
            "<field>eigene</field>",
            "<field>eigene</field><field>eigene</field>",
            112,
            "field `eigene` where field 2",
        ),
        (
            "    <field>occ</field>\n",
            "",
            108,
            "declares 3 dimensions and 1 fields",
        ),
        (
            "<set comment=\"spin 1\">",
            "<set comment=\"spin 2\">",
            115,
            "a set labelled `spin 2` where `spin 1` is expected",
        ),
        (
            "<set comment=\"kpoint 2\">",
            "<set comment=\"kpoint 3\">",
            121,
            "a set labelled `kpoint 3` where `kpoint 2` is expected",
        ),
        (
            "<set comment=\"kpoint 1\">",
            "<set comment=\"ion 1\">",
            116,
            "a set labelled `ion 1` where `kpoint 1` is expected",
        ),
        (
            "<r>    2.3750    0.5000 </r>",
            "<x>    2.3750    0.5000 </x>",
            123,
            "`<x>` where an `<r>` row",
        ),
        (
            "  <eigenvalues>\n   <array>",
            "  <eigenvalues>\n   <array/><array>",
            108,
            "a second `<array>` in the `<eigenvalues>` opened on line 107",
        ),
        // Blocks of a step.
        (
            "  <varray name=\"stress\" >",
            "  <varray name=\"forces\" >",
            97,
            "a second `<varray name=\"forces\">` in one ionic step",
        ),
        (
            "<i name=\"e_wo_entrp\">",
            "<i name=\"e_fr_energy\">",
            104,
            "`e_fr_energy` appears twice in one `<energy>`",
        ),
        (
            "<i name=\"e_0_energy\">",
            "<i>",
            105,
            "an `<i>` without a name in `<energy>`",
        ),
        (
            "   <i name=\"efermi\">      5.87500000 </i>\n",
            "   <i name=\"efermi\"> 1.0 </i>\n   <i name=\"efermi\"> 2.0 </i>\n",
            132,
            "a second `<i name=\"efermi\">` in `<dos>`",
        ),
        // Required sections.
        (
            "<structure name=\"finalpos\" >",
            "<structure name=\"lastpos\" >",
            4,
            "`<modeling>` holds no `<structure name=\"finalpos\">`",
        ),
        (
            "  <atoms>       2 </atoms>\n",
            "",
            36,
            "`<atominfo>` holds no `<atoms>`",
        ),
        (
            "  <varray name=\"weights\" >",
            "  <varray name=\"weight\" >",
            13,
            "`<kpoints>` holds no `<varray name=\"weights\">`",
        ),
        (
            "  <varray name=\"kpointlist\" >",
            "  <varray name=\"klist\" >",
            13,
            "`<kpoints>` holds no `<varray name=\"kpointlist\">`",
        ),
    ];
    for (from, to, line, why) in cases {
        let (kind, at, message) = refusal(&edit(SI2, from, to));
        assert_eq!((kind, at), ("invalid", *line), "{to:?}: {message}");
        assert!(message.contains(why), "{to:?}: {message}");
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn missing_and_repeated_sections_are_refused_by_name() {
    let check = |text: &str, kind: &str, line: usize, why: &str| {
        let (found, at, message) = refusal(text);
        assert_eq!((found, at), (kind, line), "{why}: {message}");
        assert!(message.contains(why), "{why}: {message}");
    };
    let renamed = |name: &str| {
        let open = edit(SI2, &format!(" <{name}>"), &format!(" <x{name}>"));
        edit(&open, &format!(" </{name}>"), &format!(" </x{name}>"))
    };
    check(
        &renamed("atominfo"),
        "invalid",
        4,
        "`<modeling>` holds no `<atominfo>`",
    );
    check(
        &renamed("kpoints"),
        "invalid",
        4,
        "`<modeling>` holds no `<kpoints>`",
    );
    check(
        &edit(
            &edit(SI2, "<modeling>", "<modelling>"),
            "</modeling>",
            "</modelling>",
        ),
        "invalid",
        4,
        "the root element is `<modelling>`, not `<modeling>`",
    );
    // The `finalpos` structure, which comes third of the three.
    check(
        &edit_last(
            SI2,
            "  <v>       0.25000000       0.25000000       0.25000000 </v>\n",
            "",
        ),
        "invalid",
        143,
        "1 positions for the 2 atoms of `<atominfo>`",
    );
    check(
        &edit_last(
            SI2,
            "   <v>       2.71500000       2.71500000       0.00000000 </v>\n",
            "",
        ),
        "invalid",
        136,
        "the basis holds 2 rows where 3 are expected",
    );
    check(
        &edit_last(SI2, "  <crystal>", "  <crystal/><crystal>"),
        "invalid",
        135,
        "a second `<crystal>`",
    );
    check(
        &edit(SI2, " <kpoints>", " <kpoints/>\n <kpoints>"),
        "invalid",
        14,
        "a second `<kpoints>` in the `<modeling>` opened on line 4",
    );
    // The second k-point set of the one spin set, lines 121 to 125.
    check(
        &cut(SI2, "      <set comment=\"kpoint 2\">", "      </set>\n"),
        "invalid",
        115,
        "1 k-point sets for the 2 k-points of `<kpoints>`",
    );
    // Spinor bands cannot come in two spin sets.
    check(
        &edit(
            FEO,
            "name=\"LNONCOLLINEAR\"> F ",
            "name=\"LNONCOLLINEAR\"> T ",
        ),
        "invalid",
        139,
        "2 spin sets in a run with `LNONCOLLINEAR` set",
    );
    // One spin set in a run that says it has two.
    check(
        &cut(
            FEO,
            "     <set comment=\"spin 2\">\n      <set comment=\"kpoint 1\">\n       <r> -6.5",
            "       <r> 5.0 0.0 </r>\n      </set>\n     </set>\n",
        ),
        "invalid",
        139,
        "1 spin sets where `ISPIN` is 2",
    );

    // Valid, and outside what is read.
    check(
        &edit(
            SI2,
            "     </set>\n    </set>\n   </array>",
            "     </set>\n     <set comment=\"spin 2\"/>\n     <set comment=\"spin 3\"/>\n    </set>\n   </array>",
        ),
        "unsupported",
        114,
        "an eigenvalue array of 3 spin sets",
    );
    check(
        &edit(SI2, " </calculation>\n", " </calculation>\n <structure/>\n"),
        "unsupported",
        134,
        "both `<calculation>` blocks and unnamed `<structure>` blocks",
    );
    let crowded = repeated(vasprun::MAX_ENERGY_TERMS + 1, |term| {
        format!("   <i name=\"term{term}\"> 1.0 </i>\n")
    });
    check(
        &edit(
            SI2,
            "   <i name=\"e_0_energy\">    -10.84375000 </i>\n",
            &crowded,
        ),
        "unsupported",
        105 + vasprun::MAX_ENERGY_TERMS - 2,
        "an `<energy>` block of more than 64 values",
    );
}

#[test]
fn text_that_is_not_the_xml_read_is_refused_by_the_xml_reader() {
    // A file cut short, as an interrupted run leaves it.
    for keep in [SI2.len() / 4, SI2.len() / 2, SI2.len() - 12] {
        let (kind, _, message) = refusal(&SI2[..keep]);
        assert_eq!(kind, "invalid", "{message}");
        assert!(message.contains("never closed"), "{message}");
    }
    let (kind, line, message) = refusal(&edit(
        SI2,
        "<modeling>",
        "<!DOCTYPE modeling [<!ENTITY e \"1.0\">]>\n<modeling>",
    ));
    assert_eq!((kind, line), ("unsupported", 4), "{message}");
    assert!(message.contains("document type declaration"), "{message}");
    let (kind, line, message) = refusal(&edit(
        SI2,
        "<r>    5.7500    1.0000 </r>",
        "<r><![CDATA[5.75 1.0]]></r>",
    ));
    assert_eq!((kind, line), ("unsupported", 118), "{message}");
    assert!(message.contains("a CDATA section"), "{message}");
    let (kind, line, message) = refusal(&edit(SI2, "  <crystal>", "  stray <crystal>"));
    assert_eq!((kind, line), ("unsupported", 61), "{message}");
    assert!(message.contains("mixed content"), "{message}");
    let (kind, line, message) = refusal(&edit(SI2, "    5.7500    1.0000", "    &half;    1.0000"));
    assert_eq!((kind, line), ("unsupported", 118), "{message}");
    assert!(
        message.contains("the entity reference `&half;`"),
        "{message}"
    );
    let (kind, line, message) = refusal(&edit(SI2, " </kpoints>", " </kpoint>"));
    assert_eq!((kind, line), ("invalid", 25), "{message}");
    assert!(
        message.contains("`</kpoint>` closes the `<kpoints>` opened on line 13"),
        "{message}"
    );
    // Something else altogether.
    for other in ["", "ISPIN = 2\nENCUT = 500\n", "{\"modeling\": {}}"] {
        assert!(matches!(
            vasprun::run(&Ctx::new(), other),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(matches!(
        vasprun::run(&Ctx::new(), "<vasprun/>"),
        Err(QError::InvalidInput { .. })
    ));
}

/// A run of one hydrogen atom at one k-point with `bands` bands, band `b`
/// at energy `b + 0.5` eV.
fn many_bands(bands: usize) -> String {
    let rows = repeated(bands, |band| format!("<r> {band}.5 1.0 </r>\n"));
    format!(
        "<modeling>\n\
         <kpoints><varray name=\"kpointlist\"><v>0 0 0</v></varray>\
         <varray name=\"weights\"><v>1</v></varray></kpoints>\n\
         <atominfo><atoms>1</atoms><types>1</types>\
         <array name=\"atoms\"><dimension dim=\"1\">ion</dimension>\
         <field>element</field><field>atomtype</field>\
         <set><rc><c>H</c><c>1</c></rc></set></array>\
         <array name=\"atomtypes\"><dimension dim=\"1\">type</dimension>\
         <field>atomspertype</field><field>element</field><field>mass</field>\
         <field>valence</field><field>pseudopotential</field>\
         <set><rc><c>1</c><c>H</c><c>1.0</c><c>1.0</c><c>H</c></rc></set></array></atominfo>\n\
         <calculation><eigenvalues><array>\
         <dimension dim=\"1\">band</dimension><dimension dim=\"2\">kpoint</dimension>\
         <dimension dim=\"3\">spin</dimension><field>eigene</field><field>occ</field>\
         <set><set comment=\"spin 1\"><set comment=\"kpoint 1\">\n{rows}\
         </set></set></set></array></eigenvalues></calculation>\n\
         <structure name=\"finalpos\"><crystal><varray name=\"basis\">\
         <v>1 0 0</v><v>0 1 0</v><v>0 0 1</v></varray></crystal>\
         <varray name=\"positions\"><v>0 0 0</v></varray></structure>\n\
         </modeling>\n"
    )
}

#[test]
fn the_reader_honours_its_context() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        vasprun::run(&cancelled, SI2),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(64);
    assert!(matches!(
        vasprun::run(&starved, SI2),
        Err(QError::MemoryExceeded { .. })
    ));

    // The eigenvalue arrays are admitted on top of the tree, which is held
    // while the file is read: 16 bytes per band, to the byte.
    let bands = 1000;
    let text = many_bands(bands);
    let reserved = {
        let ctx = Ctx::new();
        let document = xml::parse(&ctx, "vasprun", &text).unwrap();
        document.reserved_bytes()
    };
    let needed = 16 * u64::try_from(bands).unwrap();
    let enough = Ctx::new().with_memory_limit(reserved + needed);
    let run = vasprun::run(&enough, &text).unwrap();
    let eigenvalues = run.final_step.unwrap().eigenvalues.unwrap();
    assert_eq!(eigenvalues.bands, bands);
    assert_eq!(eigenvalues.band(0, 0, 0), Some((0.5, 1.0)));
    assert_eq!(eigenvalues.band(0, 0, 999), Some((999.5, 1.0)));
    // Nothing is held once the record is returned.
    assert_eq!(enough.memory().used(), 0);

    let short = Ctx::new().with_memory_limit(reserved + needed - 1);
    assert!(matches!(
        vasprun::run(&short, &text),
        Err(QError::MemoryExceeded { requested_bytes, .. }) if requested_bytes == needed
    ));
    assert_eq!(short.memory().used(), 0);
}

const DICTIONARY: [&str; 40] = [
    "<",
    ">",
    "</",
    "/>",
    "<v>",
    "</v>",
    "<r>",
    "</r>",
    "<set>",
    "</set>",
    "<calculation>",
    "</calculation>",
    "<structure>",
    "</structure>",
    " name=\"forces\"",
    " comment=\"spin 2\"",
    "<i name=\"ISPIN\">2</i>",
    "<i name=\"LNONCOLLINEAR\"> T </i>",
    "\"",
    "'",
    "=",
    "&",
    "&amp;",
    "&#x31;",
    "&#",
    ";",
    "<!--",
    "-->",
    "--",
    "<![CDATA[",
    "]]>",
    "<!DOCTYPE x>",
    "<?x ?>",
    "*****",
    "nan",
    "1e400",
    " ",
    "\n",
    " 0.5 ",
    "99999999999999999999",
];

#[test]
fn mutated_files_return_and_never_panic() {
    let mut rng = Rng::new(0x7a59);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let seeds = [SI2, FEO, MD];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..4500 {
        let mutated = mutate(&mut rng, seeds[round % seeds.len()], &DICTIONARY);
        match vasprun::run(&ctx, &mutated) {
            // What is accepted has the shape its counts say.
            Ok(run) => {
                accepted += 1;
                let atoms = run.atoms.len();
                assert_eq!(run.final_structure.positions_fractional.len(), atoms);
                assert_eq!(run.kpoint_weights.len(), run.kpoints.len());
                assert_eq!(
                    run.species
                        .iter()
                        .map(|species| species.atoms)
                        .sum::<usize>(),
                    atoms
                );
                assert_eq!(run.final_step.is_some(), run.ionic_steps > 0);
                if let Some(step) = run.final_step {
                    if let Some(forces) = step.forces_ev_per_angstrom {
                        assert_eq!(forces.len(), atoms);
                    }
                    if let Some(bands) = step.eigenvalues {
                        let total = bands.spins * bands.kpoints * bands.bands;
                        assert_eq!(bands.energies_ev.len(), total);
                        assert_eq!(bands.occupations.len(), total);
                        assert_eq!(bands.kpoints, run.kpoints.len());
                        assert!(bands.energies_ev.iter().all(|energy| energy.is_finite()));
                    }
                }
            }
            Err(_) => refused += 1,
        }
        // Every refusal released what the tree had reserved.
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        accepted > 150 && refused > 1500,
        "{accepted} accepted, {refused} refused"
    );
}

#[test]
fn mutated_documents_go_through_the_xml_reader_and_never_panic() {
    let mut rng = Rng::new(0x0c0f_fee5);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let small = "<?xml version=\"1.0\"?>\n<a k=\"v\" q='w'>\n <b>1 2 &lt; 3</b>\n \
                 <!-- c -->\n <c x=\"&amp;\"/>\n <d>\r\n  <e>&#65;</e>\n </d>\n</a>\n";
    let seeds = [small, SI2, MD];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..6000 {
        let mutated = mutate(&mut rng, seeds[round % seeds.len()], &DICTIONARY);
        match xml::parse(&ctx, "xml", &mutated) {
            Ok(document) => {
                accepted += 1;
                // Walk the whole tree: every element is reached once, no
                // deeper than the ceiling, and its text and tokens read.
                let mut pending = vec![(document.root(), 1usize)];
                let mut seen = 0;
                while let Some((element, depth)) = pending.pop() {
                    seen += 1;
                    assert!(depth <= xml::MAX_DEPTH);
                    assert!(!element.name().is_empty());
                    assert!(element.line() >= 1);
                    let tokens = element.tokens().count();
                    assert_eq!(tokens, element.text().split_ascii_whitespace().count());
                    let mut last = element.line();
                    for (line, _) in element.tokens() {
                        assert!(line >= last);
                        last = line;
                    }
                    let _ = element.attribute("name");
                    pending.extend(element.children().map(|child| (child, depth + 1)));
                }
                assert_eq!(seen, document.elements());
            }
            Err(error) => {
                refused += 1;
                assert!(
                    matches!(
                        error,
                        QError::InvalidInput { .. } | QError::Unsupported { .. }
                    ),
                    "{error:?}"
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        accepted > 300 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}
