//! Quantum ESPRESSO's `data-file-schema.xml`, on fixtures typed by hand from
//! the `qes` schema. No file here was written by Quantum ESPRESSO; every
//! expected number below was typed by hand beside the fixture it is in.

#![allow(
    clippy::float_cmp,
    reason = "a decimal read from a fixture is compared with the same decimal typed here; \
              both are its correctly rounded double"
)]

mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::materials::qe_xml::{self, Atom, EnergyTerm, QeXml, Species};
use qemicore_interop::materials::xml;

/// Two silicon atoms, no spin polarisation, forces, one intermediate step.
const SI2: &str = include_str!("fixtures/materials/qe_si2.xml");
/// One iron atom with `lsda`, vectors of six values, no forces.
const FE: &str = include_str!("fixtures/materials/qe_fe_lsda.xml");

/// `count` pieces of text, one after another.
fn repeated(count: usize, piece: impl Fn(usize) -> String) -> String {
    let mut text = String::new();
    for index in 0..count {
        text.push_str(&piece(index));
    }
    text
}

fn read(text: &str) -> QeXml {
    qe_xml::run(&Ctx::new(), text).unwrap_or_else(|error| panic!("{error}"))
}

/// `text` with its last `from` replaced by `to`: the fixture repeats its
/// structure in `input` and `step`, and `output` comes last.
fn edit(text: &str, from: &str, to: &str) -> String {
    let at = text
        .rfind(from)
        .unwrap_or_else(|| panic!("the fixture has no {from:?}"));
    format!("{}{to}{}", &text[..at], &text[at + from.len()..])
}

/// `text` without everything from its last `from` through the next `to`.
fn cut(text: &str, from: &str, to: &str) -> String {
    let start = text
        .rfind(from)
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
            .strip_prefix("qe_xml:line ")
            .and_then(|rest| rest.split(':').next())
            .and_then(|number| number.parse::<usize>().ok())
            .unwrap_or_else(|| panic!("no line in {located:?}"))
    };
    match qe_xml::run(&Ctx::new(), text).expect_err("the text was read") {
        QError::InvalidInput { field, message } => ("invalid", line(&field), message),
        QError::Unsupported { what, hint } => (
            "unsupported",
            line(&what),
            format!("{what} {}", hint.unwrap_or_default()),
        ),
        other => panic!("unexpected error {other:?}"),
    }
}

fn terms(terms: &[EnergyTerm]) -> Vec<(&str, f64)> {
    terms
        .iter()
        .map(|term| (term.name.as_str(), term.value_hartree))
        .collect()
}

#[test]
fn a_file_without_spin_polarisation_reads_field_by_field() {
    let run = read(SI2);
    assert_eq!(run.units.as_deref(), Some("Hartree atomic units"));
    // One `step`, counted; nothing below is from it or from `input`, whose
    // `alat` is 10.0, whose second atom is at 2.5 and whose energy is -7.0.
    assert_eq!(run.steps, 1);
    assert_eq!(run.scf_converged, Some(true));
    assert_eq!(run.optimization_converged, Some(false));

    assert_eq!(
        run.species,
        [Species {
            name: "Si".to_owned(),
            pseudo_file: "Si.hand.upf".to_owned(),
        }]
    );
    assert_eq!(run.alat_bohr, Some(10.25));
    assert_eq!(
        run.cell_bohr,
        [
            [-5.125, 0.0, 5.125],
            [0.0, 5.125, 5.125],
            [-5.125, 5.125, 0.0]
        ]
    );
    assert_eq!(
        run.atoms,
        [
            Atom {
                name: "Si".to_owned(),
                position_bohr: [0.0, 0.0, 0.0],
            },
            Atom {
                name: "Si".to_owned(),
                position_bohr: [2.5625, 2.5625, 2.5625],
            },
        ]
    );

    assert_eq!(run.total_energy_hartree, -7.875);
    assert_eq!(
        terms(&run.energy_terms_hartree),
        [
            ("eband", 0.3125),
            ("ehart", 0.5625),
            ("vtxc", -1.5),
            ("etxc", -2.375),
            ("ewald", -8.25),
        ]
    );

    let bands = &run.bands;
    assert_eq!(
        (bands.lsda, bands.noncolin, bands.spinorbit),
        (false, false, false)
    );
    assert_eq!(
        (bands.nbnd, bands.nbnd_up, bands.nbnd_dw),
        (Some(3), None, None)
    );
    assert_eq!(bands.nelec, 8.0);
    assert_eq!(bands.fermi_energy_hartree, None);
    assert_eq!(bands.highest_occupied_level_hartree, Some(0.21875));
    assert_eq!(bands.lowest_unoccupied_level_hartree, None);
    assert_eq!(bands.two_fermi_energies_hartree, None);
    assert_eq!(bands.occupations_kind, "fixed");
    assert_eq!(bands.values_per_kpoint, 3);
    assert_eq!(bands.kpoints.len(), 2);
    let first = &bands.kpoints[0];
    assert_eq!(first.coordinates, [0.0, 0.0, 0.0]);
    assert_eq!(first.weight, Some(0.5));
    // A vector that runs over two lines, one value with an exponent.
    assert_eq!(first.eigenvalues_hartree, [-0.1875, 0.21875, 0.3125]);
    assert_eq!(first.occupations, [1.0, 1.0, 0.0]);
    let second = &bands.kpoints[1];
    assert_eq!(second.coordinates, [-0.5, 0.5, -0.5]);
    assert_eq!(second.weight, Some(1.5));
    assert_eq!(second.eigenvalues_hartree, [-0.125, 0.0625, 0.375]);
    assert_eq!(second.occupations, [1.0, 1.0, 0.0]);

    // The output's forces, not the step's 0.25.
    assert_eq!(
        run.forces_hartree_per_bohr.as_deref(),
        Some(
            &[
                [0.001_953_125, 0.0, -0.003_906_25],
                [-0.001_953_125, 0.0, 0.003_906_25]
            ][..]
        )
    );
}

#[test]
fn with_lsda_each_vector_is_returned_whole() {
    let run = read(FE);
    // No `Units` attribute, no `step`, no `convergence_info`, no `forces`.
    assert_eq!(run.units, None);
    assert_eq!(run.steps, 0);
    assert_eq!(
        (run.scf_converged, run.optimization_converged),
        (None, None)
    );
    assert_eq!(run.forces_hartree_per_bohr, None);

    // A species label that is not an element symbol is kept as written.
    assert_eq!(run.species[0].name, "Fe1");
    assert_eq!(run.species[0].pseudo_file, "Fe.hand.upf");
    assert_eq!(run.atoms.len(), 1);
    assert_eq!(run.atoms[0].name, "Fe1");
    assert_eq!(run.alat_bohr, Some(5.375));
    assert_eq!(run.cell_bohr[2], [-2.6875, -2.6875, 2.6875]);
    assert_eq!(run.total_energy_hartree, -55.5);
    assert_eq!(
        terms(&run.energy_terms_hartree),
        [("demet", -0.000_976_562_5)]
    );

    let bands = &run.bands;
    assert!(bands.lsda && !bands.noncolin && !bands.spinorbit);
    assert_eq!(
        (bands.nbnd, bands.nbnd_up, bands.nbnd_dw),
        (None, Some(3), Some(3))
    );
    assert_eq!(bands.fermi_energy_hartree, Some(0.65625));
    assert_eq!(bands.two_fermi_energies_hartree, Some([0.6875, 0.625]));
    assert_eq!(bands.occupations_kind, "smearing");
    // Both spin channels in one vector, in file order, not split.
    assert_eq!(bands.values_per_kpoint, 6);
    assert_eq!(
        bands.kpoints[0].eigenvalues_hartree,
        [0.25, 0.5, 0.75, 0.3125, 0.5625, 0.8125]
    );
    assert_eq!(
        bands.kpoints[0].occupations,
        [1.0, 1.0, 0.25, 1.0, 0.75, 0.0]
    );
    assert_eq!(bands.kpoints[0].weight, Some(0.25));
    assert_eq!(bands.kpoints[1].coordinates, [0.0, 0.0, 1.0]);
    assert_eq!(
        bands.kpoints[1].eigenvalues_hartree,
        [0.375, 0.4375, 0.875, 0.40625, 0.46875, 0.9375]
    );
    assert_eq!(bands.kpoints[1].occupations, [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn what_the_schema_leaves_optional_may_be_absent() {
    // A root without a prefix binds no namespace and is read.
    let bare = edit(SI2, "</qes:espresso>", "</espresso>").replace(
        "<qes:espresso xmlns:qes=\"http://www.quantum-espresso.org/ns/qes/qes-1.0\" Units=\"Hartree atomic units\">",
        "<espresso Units=\"Hartree atomic units\">",
    );
    assert_eq!(read(&bare), read(SI2));
    // The prefix is the file's to choose; the namespace is not.
    let renamed = SI2.replace("qes:", "q:").replace("xmlns:qes", "xmlns:q");
    assert_eq!(read(&renamed), read(SI2));

    let run = read(&cut(SI2, "    <forces rank", "    </forces>\n"));
    assert_eq!(run.forces_hartree_per_bohr, None);
    let run = read(&cut(
        SI2,
        "    <convergence_info>",
        "    </convergence_info>\n",
    ));
    assert_eq!(
        (run.scf_converged, run.optimization_converged),
        (None, None)
    );
    let run = read(&cut(SI2, "      <opt_conv>", "      </opt_conv>\n"));
    assert_eq!(
        (run.scf_converged, run.optimization_converged),
        (Some(true), None)
    );
    // A run that did not converge reads, and says so.
    let run = read(&edit(
        SI2,
        "<convergence_achieved>true</convergence_achieved>",
        "<convergence_achieved> 0 </convergence_achieved>",
    ));
    assert_eq!(run.scf_converged, Some(false));
    assert_eq!(run.total_energy_hartree, -7.875);

    // Atoms without `index`, a structure without `nat` or `alat`, k-points
    // without weights, a band structure without `nbnd`.
    let mut plain = SI2.replace(" index=\"1\"", "").replace(" index=\"2\"", "");
    for (from, to) in [
        (" nat=\"2\" alat=\"10.25\"", ""),
        (" ntyp=\"1\"", ""),
        (" weight=\"0.5\"", ""),
        ("      <nbnd>3</nbnd>\n", ""),
    ] {
        plain = edit(&plain, from, to);
    }
    let run = read(&plain);
    assert_eq!(run.alat_bohr, None);
    assert_eq!(run.bands.nbnd, None);
    assert_eq!(run.bands.kpoints[0].weight, None);
    assert_eq!(run.bands.kpoints[1].weight, Some(1.5));
    assert_eq!(run.atoms, read(SI2).atoms);

    // `two_chem` with its flag off describes an ordinary calculation.
    let off = edit(
        SI2,
        "  </output>",
        "    <two_chem><twochem>false</twochem></two_chem>\n  </output>",
    );
    assert_eq!(read(&off), read(SI2));
    // A noncollinear run is read, its flags beside its bands.
    let spinor = edit(
        SI2,
        "<noncolin>false</noncolin>",
        "<noncolin>true</noncolin>",
    );
    let spinor = edit(
        &spinor,
        "<spinorbit>false</spinorbit>",
        "<spinorbit>1</spinorbit>",
    );
    let run = read(&spinor);
    assert!(run.bands.noncolin && run.bands.spinorbit && !run.bands.lsda);
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_numbers_and_shapes_are_refused_with_their_line() {
    let cases: &[(&str, &str, usize, &str)] = &[
        // Numbers, at the line of the token and not of the element.
        (
            "0.3125\n        </eigenvalues>",
            "NaN\n        </eigenvalues>",
            105,
            "`NaN` in `<eigenvalues>` is not a finite number",
        ),
        (
            "-1.875E-01 0.21875",
            "-1.875E-01 INF",
            104,
            "`INF` in `<eigenvalues>` is not a finite number",
        ),
        (
            "-1.875E-01 0.21875",
            "-1.875D-01 0.21875",
            104,
            "`-1.875D-01` in `<eigenvalues>` is not a finite number",
        ),
        (
            "-1.875E-01 0.21875",
            "******* 0.21875",
            104,
            "overflowed its Fortran format",
        ),
        (
            "<nelec>8.0</nelec>",
            "<nelec>eight</nelec>",
            93,
            "`eight` in `<nelec>`",
        ),
        (
            "<etxc>-2.375</etxc>",
            "<etxc>-2.375 1.0</etxc>",
            85,
            "more than the 1 numbers expected",
        ),
        (
            "<ewald>-8.25</ewald>",
            "<ewald/>",
            86,
            "holds 0 numbers where 1 are expected",
        ),
        (
            "weight=\"1.5\"",
            "weight=\"heavy\"",
            110,
            "attribute `weight` of `<k_point>` is `heavy`, not a finite number",
        ),
        (
            "alat=\"10.25\"",
            "alat=\"nan\"",
            69,
            "attribute `alat` of `<atomic_structure>` is `nan`",
        ),
        (
            "<lsda>false</lsda>",
            "<lsda>no</lsda>",
            89,
            "`no` in `<lsda>` is not a boolean",
        ),
        (
            "<convergence_achieved>true</convergence_achieved>",
            "<convergence_achieved>.true.</convergence_achieved>",
            50,
            "is not a boolean",
        ),
        (
            "<nks>2</nks>",
            "<nks>two</nks>",
            98,
            "`two` in `<nks>` is not a count",
        ),
        ("<nbnd>3</nbnd>", "<nbnd>-3</nbnd>", 92, "is not a count"),
        // Vectors of the wrong length.
        (
            "          0.3125\n",
            "          0.3125 0.5\n",
            105,
            "`<eigenvalues>` holds more than the 3 numbers it declares",
        ),
        (
            "          0.3125\n",
            "",
            103,
            "`<eigenvalues>` holds 2 numbers where it declares 3",
        ),
        (
            "size=\"3\">1.0 1.0 0.0</occupations>",
            "size=\"3\">1.0 1.0</occupations>",
            113,
            "`<occupations>` holds 2 numbers where it declares 3",
        ),
        (
            "<eigenvalues size=\"3\">-0.125",
            "<eigenvalues size=\"4\">-0.125",
            112,
            "`<eigenvalues>` of size 4 where earlier vectors have 3",
        ),
        (
            "<occupations size=\"3\">1.0 1.0 0.0</occupations>",
            "<occupations>1.0 1.0 0.0</occupations>",
            113,
            "`<occupations>` carries no `size`",
        ),
        (
            "<occupations size=\"3\">1.0 1.0 0.0</occupations>",
            "<occupations size=\"three\">1.0 1.0 0.0</occupations>",
            113,
            "attribute `size` of `<occupations>` is `three`, not a count",
        ),
        (
            "2.5625 2.5625 2.5625",
            "2.5625 2.5625",
            72,
            "`<atom>` holds 2 numbers where 3 are expected",
        ),
        (
            "<a2>0.0 5.125 5.125</a2>",
            "<a2>0.0 5.125 5.125 1.0</a2>",
            76,
            "`<a2>` holds more than the 3 numbers expected",
        ),
        (
            "<k_point weight=\"1.5\">-0.5 0.5 -0.5</k_point>",
            "<k_point weight=\"1.5\">-0.5 0.5</k_point>",
            110,
            "`<k_point>` holds 2 numbers where 3",
        ),
        (
            "      -0.001953125 0.0 0.00390625\n",
            "",
            116,
            "`<forces>` holds 3 numbers where it declares 6",
        ),
        (
            "      -0.001953125 0.0 0.00390625\n",
            "      -0.001953125 0.0 0.00390625\n      0.0\n",
            119,
            "`<forces>` holds more than the 6 numbers it declares",
        ),
        // Counts that disagree.
        (
            "<nks>2</nks>",
            "<nks>3</nks>",
            88,
            "2 `<ks_energies>` elements where `nks` is 3",
        ),
        (
            "<nbnd>3</nbnd>",
            "<nbnd>4</nbnd>",
            88,
            "vectors of 3 values where `nbnd` is 4",
        ),
        (
            "nat=\"2\" alat=\"10.25\"",
            "nat=\"3\" alat=\"10.25\"",
            69,
            "2 atoms where `nat` is 3",
        ),
        (
            "ntyp=\"1\"",
            "ntyp=\"2\"",
            63,
            "1 species where `ntyp` is 2",
        ),
        // Atoms and species.
        (
            "<atom name=\"Si\" index=\"2\">2.5625",
            "<atom name=\"Ge\" index=\"2\">2.5625",
            72,
            "an atom named `Ge`, which is none of the species listed",
        ),
        (
            "index=\"2\">2.5625",
            "index=\"1\">2.5625",
            72,
            "atom 2 of the list carries `index` 1",
        ),
        (
            "<atom name=\"Si\" index=\"2\">2.5625 2.5625 2.5625</atom>",
            "<site name=\"Si\">2.5625 2.5625 2.5625</site>",
            72,
            "`<site>` in `<atomic_positions>`",
        ),
        (
            "<species name=\"Si\">",
            "<species name=\" \">",
            64,
            "a `<species>` without a name",
        ),
        (
            "      </species>\n",
            "      </species>\n      <species name=\"Si\"><pseudo_file>x</pseudo_file></species>\n",
            68,
            "the species `Si` is listed twice",
        ),
        (
            "        <pseudo_file>Si.hand.upf</pseudo_file>\n",
            "",
            64,
            "`<species>` holds no `<pseudo_file>`",
        ),
        // Elements the schema requires, and elements it has once.
        (
            "        <a3>-5.125 5.125 0.0</a3>\n",
            "",
            74,
            "`<cell>` holds no `<a3>`",
        ),
        (
            "      <etot>-7.875</etot>\n",
            "",
            80,
            "`<total_energy>` holds no `<etot>`",
        ),
        (
            "<etot>-7.875</etot>",
            "<etot>-7.875</etot><etot>-7.875</etot>",
            81,
            "`<etot>` appears twice in `<total_energy>`",
        ),
        (
            "<ehart>0.5625</ehart>",
            "<eband>0.5625</eband>",
            83,
            "`<eband>` appears twice in `<total_energy>`",
        ),
        (
            "      <nelec>8.0</nelec>\n",
            "",
            88,
            "`<band_structure>` holds no `<nelec>`",
        ),
        (
            "      <lsda>false</lsda>\n",
            "",
            88,
            "`<band_structure>` holds no `<lsda>`",
        ),
        (
            "      <occupations_kind>fixed</occupations_kind>\n",
            "",
            88,
            "`<band_structure>` holds no `<occupations_kind>`",
        ),
        (
            "        <npw>120</npw>\n        <eigenvalues size=\"3\">-0.125 0.0625 0.375</eigenvalues>\n",
            "        <npw>120</npw>\n",
            109,
            "`<ks_energies>` holds no `<eigenvalues>`",
        ),
        (
            "        <k_point weight=\"1.5\">-0.5 0.5 -0.5</k_point>\n",
            "",
            109,
            "`<ks_energies>` holds no `<k_point>`",
        ),
        (
            "<nbnd>3</nbnd>",
            "<nbnd>3</nbnd><nbnd>3</nbnd>",
            92,
            "a second `<nbnd>` in the `<band_structure>` opened on line 88",
        ),
        (
            "  </output>\n",
            "  </output>\n  <output/>\n",
            126,
            "a second `<output>`",
        ),
        (
            "        <convergence_achieved>true</convergence_achieved>\n",
            "",
            49,
            "`<scf_conv>` holds no `<convergence_achieved>`",
        ),
        (
            "<noncolin>false</noncolin>",
            "<noncolin>true</noncolin><lsda>true</lsda>",
            90,
            "a second `<lsda>`",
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
fn missing_sections_and_other_layouts_are_refused_by_name() {
    let check = |text: &str, kind: &str, line: usize, why: &str| {
        let (found, at, message) = refusal(text);
        assert_eq!((found, at), (kind, line), "{why}: {message}");
        assert!(message.contains(why), "{why}: {message}");
    };
    // A file with no `output` records no finished calculation.
    let unfinished = edit(
        &edit(SI2, "  <output>", "  <outpu>"),
        "  </output>",
        "  </outpu>",
    );
    check(&unfinished, "invalid", 5, "the file holds no `<output>`");
    check(
        &cut(SI2, "    <band_structure>", "    </band_structure>\n"),
        "invalid",
        47,
        "`<output>` holds no `<band_structure>`",
    );
    check(
        &cut(SI2, "    <atomic_species", "    </atomic_species>\n"),
        "invalid",
        47,
        "`<output>` holds no `<atomic_species>`",
    );
    check(
        &cut(
            SI2,
            "      <ks_energies>\n        <k_point weight=\"0.5\"",
            "      </ks_energies>\n      <ks_energies>\n        <k_point weight=\"1.5\">-0.5 0.5 -0.5</k_point>\n        <npw>120</npw>\n        <eigenvalues size=\"3\">-0.125 0.0625 0.375</eigenvalues>\n        <occupations size=\"3\">1.0 1.0 0.0</occupations>\n      </ks_energies>\n",
        ),
        "invalid",
        88,
        "`<band_structure>` holds no band energies",
    );
    let other_root = SI2.replace("qes:espresso", "qes:espress");
    check(
        &other_root,
        "invalid",
        5,
        "the root element is `<qes:espress>`, not `espresso`",
    );
    let both = edit(SI2, "<lsda>false</lsda>", "<lsda>true</lsda>");
    let both = edit(
        &both,
        "<noncolin>false</noncolin>",
        "<noncolin>true</noncolin>",
    );
    check(&both, "invalid", 88, "both `lsda` and `noncolin` are true");

    // Well-formed, and outside what is read.
    check(
        &edit(
            SI2,
            "Units=\"Hartree atomic units\"",
            "Units=\"Rydberg atomic units\"",
        ),
        "unsupported",
        5,
        "a file whose `Units` are `Rydberg atomic units`",
    );
    check(
        &edit(SI2, "ns/qes/qes-1.0\"", "ns/qes/qes-2.0\""),
        "unsupported",
        5,
        "a root whose prefix `qes` is bound to `http://www.quantum-espresso.org/ns/qes/qes-2.0`",
    );
    check(
        &edit(
            SI2,
            " xmlns:qes=\"http://www.quantum-espresso.org/ns/qes/qes-1.0\"",
            "",
        ),
        "unsupported",
        5,
        "bound to `(nothing)`",
    );
    for other in ["crystal_positions", "wyckoff_positions"] {
        let moved = edit(SI2, "<atomic_positions>", &format!("<{other}>"));
        let moved = edit(&moved, "</atomic_positions>", &format!("</{other}>"));
        check(
            &moved,
            "unsupported",
            70,
            &format!("positions given as `<{other}>`"),
        );
    }
    for (from, to) in [
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"3 2\" order=\"C\">\n      0.001953125",
        ),
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"3 2\">\n      0.001953125",
        ),
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"2 3\" order=\"F\">\n      0.001953125",
        ),
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"3 3\" order=\"F\">\n      0.001953125",
        ),
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"3 2 1\" order=\"F\">\n      0.001953125",
        ),
        (
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"6\" order=\"F\">\n      0.001953125",
        ),
        (
            "rank=\"2\" dims=\"3 2\" order=\"F\">\n      0.001953125",
            "rank=\"1\" dims=\"3 2\" order=\"F\">\n      0.001953125",
        ),
        (
            "rank=\"2\" dims=\"3 2\" order=\"F\">\n      0.001953125",
            "dims=\"3 2\" order=\"F\">\n      0.001953125",
        ),
    ] {
        let text = edit(SI2, from, to);
        check(
            &text,
            "unsupported",
            116,
            "the one layout read is rank=\"2\" dims=\"3 nat\" order=\"F\"",
        );
    }
    check(
        &edit(
            SI2,
            "  </output>",
            "    <two_chem><twochem>true</twochem><nbnd_cond>1</nbnd_cond></two_chem>\n  </output>",
        ),
        "unsupported",
        125,
        "a calculation with two chemical potentials",
    );
    let crowded = repeated(qe_xml::MAX_ENERGY_TERMS, |term| {
        format!("      <term{term}>1.0</term{term}>\n")
    });
    check(
        &edit(SI2, "      <eband>0.3125</eband>\n", &crowded),
        "unsupported",
        82 + qe_xml::MAX_ENERGY_TERMS - 1,
        "a `<total_energy>` of more than 64 values",
    );
    let many = repeated(qe_xml::MAX_SPECIES, |kind| {
        format!("<species name=\"X{kind}\"><pseudo_file>x</pseudo_file></species>")
    });
    check(
        &edit(
            SI2,
            "      <species name=\"Si\">",
            &format!("{many}\n      <species name=\"Si\">"),
        ),
        "unsupported",
        65,
        "more than 1024 species",
    );
}

#[test]
fn text_that_is_not_the_xml_read_is_refused_by_the_xml_reader() {
    for keep in [SI2.len() / 3, SI2.len() / 2, SI2.len() - 20] {
        let (kind, _, message) = refusal(&SI2[..keep]);
        assert_eq!(kind, "invalid", "{message}");
        assert!(message.contains("never closed"), "{message}");
    }
    let doctype = SI2.replace(
        "<qes:espresso xmlns",
        "<!DOCTYPE espresso SYSTEM \"qes.dtd\">\n<qes:espresso xmlns",
    );
    let (kind, line, message) = refusal(&doctype);
    assert_eq!((kind, line), ("unsupported", 5), "{message}");
    assert!(message.contains("document type declaration"), "{message}");
    let (kind, line, message) = refusal(&edit(
        SI2,
        "<etot>-7.875</etot>",
        "<etot>&minus;7.875</etot>",
    ));
    assert_eq!((kind, line), ("unsupported", 81), "{message}");
    assert!(
        message.contains("the entity reference `&minus;`"),
        "{message}"
    );
    let (kind, line, message) = refusal(&edit(SI2, "<nks>2</nks>", "<nks>2</nk>"));
    assert_eq!((kind, line), ("invalid", 98), "{message}");
    assert!(
        message.contains("`</nk>` closes the `<nks>` opened on line 98"),
        "{message}"
    );
    for other in ["", "&control\n calculation='scf'\n/\n", "<modeling/>"] {
        assert!(matches!(
            qe_xml::run(&Ctx::new(), other),
            Err(QError::InvalidInput { .. })
        ));
    }
}

/// A file of one atom and one k-point with `values` band energies, value
/// `i` being `i + 0.25` hartree, eight to a line.
fn many_values(values: usize) -> String {
    let end = |value: usize| if value % 8 == 7 { "\n" } else { " " };
    let energies = repeated(values, |value| format!("{value}.25{}", end(value)));
    let occupations = repeated(values, |value| format!("1.0{}", end(value)));
    format!(
        "<espresso>\n<output>\n\
         <atomic_species><species name=\"H\"><pseudo_file>H.upf</pseudo_file></species>\
         </atomic_species>\n\
         <atomic_structure><atomic_positions><atom name=\"H\">0 0 0</atom></atomic_positions>\
         <cell><a1>9 0 0</a1><a2>0 9 0</a2><a3>0 0 9</a3></cell></atomic_structure>\n\
         <total_energy><etot>-0.5</etot></total_energy>\n\
         <band_structure><lsda>false</lsda><noncolin>false</noncolin>\
         <spinorbit>false</spinorbit><nbnd>{values}</nbnd><nelec>1.0</nelec><nks>1</nks>\
         <occupations_kind>fixed</occupations_kind>\n\
         <ks_energies><k_point weight=\"2.0\">0 0 0</k_point>\n\
         <eigenvalues size=\"{values}\">\n{energies}</eigenvalues>\n\
         <occupations size=\"{values}\">\n{occupations}</occupations>\n\
         </ks_energies></band_structure>\n</output>\n</espresso>\n"
    )
}

#[test]
fn the_reader_honours_its_context() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        qe_xml::run(&cancelled, SI2),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(64);
    assert!(matches!(
        qe_xml::run(&starved, SI2),
        Err(QError::MemoryExceeded { .. })
    ));

    // The band arrays are admitted from their declared sizes on top of the
    // tree, which is held while the file is read: 16 bytes per value.
    let values = 1000;
    let text = many_values(values);
    let reserved = {
        let ctx = Ctx::new();
        let document = xml::parse(&ctx, "qe_xml", &text).unwrap();
        document.reserved_bytes()
    };
    let needed = 16 * u64::try_from(values).unwrap();
    let enough = Ctx::new().with_memory_limit(reserved + needed);
    let run = qe_xml::run(&enough, &text).unwrap();
    let point = &run.bands.kpoints[0];
    assert_eq!(run.bands.values_per_kpoint, values);
    assert_eq!(point.eigenvalues_hartree.len(), values);
    assert_eq!(point.eigenvalues_hartree[0], 0.25);
    assert_eq!(point.eigenvalues_hartree[999], 999.25);
    assert_eq!(point.occupations[999], 1.0);
    assert_eq!(enough.memory().used(), 0);

    let short = Ctx::new().with_memory_limit(reserved + needed - 1);
    assert!(matches!(
        qe_xml::run(&short, &text),
        Err(QError::MemoryExceeded { requested_bytes, .. }) if requested_bytes == needed
    ));
    assert_eq!(short.memory().used(), 0);

    // A `size` the text does not honour is admitted as declared and then
    // refused by count; it never becomes an allocation of its own.
    let lying = many_values(8).replace("size=\"8\"", "size=\"4000000000000\"");
    let lying = lying.replace("<nbnd>8</nbnd>", "");
    assert!(matches!(
        qe_xml::run(&Ctx::new().with_memory_limit(1 << 30), &lying),
        Err(QError::MemoryExceeded { .. })
    ));
    let (kind, line, message) = refusal(&lying);
    assert_eq!((kind, line), ("invalid", 8), "{message}");
    assert!(
        message.contains("holds 8 numbers where it declares 4000000000000"),
        "{message}"
    );
}

#[test]
fn mutated_files_return_and_never_panic() {
    let dictionary = [
        "<",
        ">",
        "</",
        "/>",
        "<atom name=\"Si\">0 0 0</atom>",
        "</ks_energies>",
        "<ks_energies>",
        "<lsda>true</lsda>",
        "<noncolin>true</noncolin>",
        "<output>",
        "</output>",
        "<step>",
        " size=\"3\"",
        " size=\"99999999999\"",
        " order=\"C\"",
        " dims=\"3 3\"",
        " Units=\"Rydberg\"",
        "true",
        "false",
        "\"",
        "'",
        "=",
        "&",
        "&amp;",
        "&#x31;",
        ";",
        "<!--",
        "-->",
        "--",
        "<![CDATA[",
        "]]>",
        "<!DOCTYPE x>",
        "<?x ?>",
        "*****",
        "NaN",
        "INF",
        "1e400",
        " ",
        "\n",
        " 0.5 ",
        "99999999999999999999",
    ];
    let mut rng = Rng::new(0x9e5_0a11);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let seeds = [SI2, FE];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..4500 {
        let mutated = mutate(&mut rng, seeds[round % seeds.len()], &dictionary);
        match qe_xml::run(&ctx, &mutated) {
            // What is accepted has the shape its counts say.
            Ok(run) => {
                accepted += 1;
                assert!(!run.atoms.is_empty() && !run.species.is_empty());
                for atom in &run.atoms {
                    assert!(run.species.iter().any(|species| species.name == atom.name));
                }
                if let Some(forces) = &run.forces_hartree_per_bohr {
                    assert_eq!(forces.len(), run.atoms.len());
                }
                let bands = &run.bands;
                assert!(!(bands.lsda && bands.noncolin));
                assert!(bands.values_per_kpoint > 0 && !bands.kpoints.is_empty());
                for point in &bands.kpoints {
                    assert_eq!(point.eigenvalues_hartree.len(), bands.values_per_kpoint);
                    assert_eq!(point.occupations.len(), bands.values_per_kpoint);
                    assert!(point.eigenvalues_hartree.iter().all(|e| e.is_finite()));
                }
                assert!(run.total_energy_hartree.is_finite());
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
