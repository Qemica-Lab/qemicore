//! VASP text files: the density grid of a `CHGCAR` against closed forms, the
//! last ionic step of an `OUTCAR` against a file written by hand, and every
//! refusal with its line.
//!
//! The fixtures are hand-written to the VASP wiki's description of the two
//! files; none is the output of a program.

mod common;

use std::fmt::Debug;

use common::{Rng, mutate};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_interop::materials::chgcar::{
    self, Chgcar, CoordinateMode, MAX_GRID_POINTS, MAX_SPECIES, Scaling, UnreadTail,
};
use qemicore_interop::materials::outcar::{self, Energies, Forces, Outcar, Pressure, Stress};
use qemicore_interop::text::MAX_SOURCE_BYTES;

/// A 2 x 3 x 4 grid in a 2 x 3 x 4 Å box whose every value is
/// `ix + 10·iy + 100·iz`, written five to a line.
const INDEX_GRID: &str = include_str!("fixtures/materials/chgcar_index_grid.vasp");

/// A 2 x 2 x 2 grid whose values sum to 64, so to eight electrons, in a box
/// written as 1 x 1.5 x 2 with a scaling of 2; then two lines where the wiki
/// places the augmentation occupancies, which the reader does not interpret.
const EIGHT_ELECTRONS: &str = include_str!("fixtures/materials/chgcar_eight_electrons.vasp");

/// Two ionic steps, each a stress block, a force table and an energy block,
/// after an electronic-step block that must not be mistaken for one.
const TWO_STEPS: &str = include_str!("fixtures/materials/outcar_two_steps.txt");

/// Nine lines of structure and a blank one: a grid appended to it begins on
/// line 11.
const STRUCTURE: &str =
    "hand-written\n1.0\n2.0 0.0 0.0\n0.0 3.0 0.0\n0.0 0.0 4.0\nSi\n1\nDirect\n0.0 0.0 0.0\n\n";

fn chg(text: &str) -> Chgcar {
    chgcar::run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn out(text: &str) -> Outcar {
    outcar::run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn refusal<T: Debug>(result: Result<T>) -> String {
    match result.expect_err("a refusal") {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

fn check_refusals<T: Debug>(run: impl Fn(&str) -> Result<T>, cases: &[(&str, &str, String)]) {
    for (location, needle, text) in cases {
        let message = refusal(run(text));
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}\n{text}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

fn exact(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap())
}

/// Lines `from..=to` of `text`, counted from one.
fn lines(text: &str, from: usize, to: usize) -> String {
    let mut out = String::new();
    for line in text.lines().skip(from - 1).take(to + 1 - from) {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// `text` with line `at`, counted from one, replaced; the numbering of the
/// other lines is unchanged.
fn with_line(text: &str, at: usize, replacement: &str) -> String {
    let mut out = String::new();
    for (index, line) in text.lines().enumerate() {
        out.push_str(if index + 1 == at { replacement } else { line });
        out.push('\n');
    }
    out
}

// ───────────────────────────── CHGCAR ─────────────────────────────

#[test]
fn the_grid_is_in_fortran_order_with_x_fastest() {
    let file = chg(INDEX_GRID);
    assert_eq!(file.grid, [2, 3, 4]);
    assert_eq!(file.density_times_volume.len(), 24);
    // Every value says where it belongs, independently of the reader.
    for iz in 0..4 {
        for iy in 0..3 {
            for ix in 0..2 {
                let at = file.index(ix, iy, iz).unwrap();
                assert_eq!(at, ix + 2 * (iy + 3 * iz));
                let expected = exact(ix + 10 * iy + 100 * iz);
                assert_eq!(
                    file.density_times_volume[at].to_bits(),
                    expected.to_bits(),
                    "({ix}, {iy}, {iz})"
                );
                // The cell is 2 x 3 x 4 = 24 cubic ångström.
                let density = file.density(ix, iy, iz).unwrap();
                assert!((density - expected / 24.0).abs() < 1e-13);
            }
        }
    }
    for [ix, iy, iz] in [[2, 0, 0], [0, 3, 0], [0, 0, 4], [usize::MAX; 3]] {
        assert_eq!(file.index(ix, iy, iz), None);
        assert_eq!(file.density(ix, iy, iz), None);
    }
    assert_eq!(file.unread_tail, None);
}

#[test]
fn the_structure_block_is_kept_as_written_with_the_files_symbols() {
    let file = chg(INDEX_GRID);
    assert_eq!(
        file.comment,
        "hand-written: every value is ix + 10 iy + 100 iz"
    );
    assert_eq!(file.scaling, Scaling::Uniform(1.0));
    // Platinum is outside the elements the molecular crates know; a record of
    // a file keeps whatever the file names.
    assert_eq!(file.species, ["Pt", "O"]);
    assert_eq!(file.counts, [1, 2]);
    assert_eq!(file.coordinate_mode, CoordinateMode::Direct);
    assert_eq!(
        file.positions_as_written,
        vec![[0.0, 0.0, 0.0], [0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]
    );
    assert_eq!(file.selective_dynamics, None);
    assert_eq!(
        file.lattice_angstrom().to_vec(),
        vec![[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]
    );
    // Fractions of a 2 x 3 x 4 box.
    assert_eq!(
        file.cartesian_positions_angstrom(),
        vec![[0.0, 0.0, 0.0], [0.5, 1.5, 2.0], [1.5, 1.5, 2.0]]
    );
}

#[test]
fn the_values_are_the_density_times_the_cell_volume() {
    let file = chg(EIGHT_ELECTRONS);
    // The box is written 1 x 1.5 x 2 and scaled by 2: 2 x 3 x 4 = 24 Å³.
    let volume = 24.0;
    assert!((file.cell_volume_angstrom3() - volume).abs() < 1e-13);
    assert_eq!(file.scaling, Scaling::Uniform(2.0));
    assert_eq!(
        file.lattice_as_written.to_vec(),
        vec![[1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]]
    );
    // The values sum to 64 over 8 points: 8 electrons, the wiki's check
    // NELECT = Σ data / N.
    assert_eq!(file.electrons().to_bits(), 8.0_f64.to_bits());
    // The same number as an integral of the density, done here: each of the
    // 8 points stands for a volume element of 24/8 = 3 Å³.
    let mut integral = 0.0;
    for iz in 0..2 {
        for iy in 0..2 {
            for ix in 0..2 {
                integral += file.density(ix, iy, iz).unwrap() * 3.0;
            }
        }
    }
    assert!((integral - 8.0).abs() < 1e-12, "{integral}");
    // The first value is 4: a density of 4/24 electrons per Å³.
    assert!((file.density(0, 0, 0).unwrap() - 1.0 / 6.0).abs() < 1e-15);
    // A Cartesian position is multiplied by the scaling.
    assert_eq!(file.coordinate_mode, CoordinateMode::Cartesian);
    assert_eq!(file.cartesian_positions_angstrom(), vec![[1.0, 1.5, 2.0]]);
    assert_eq!(file.species, ["Ne"]);
}

#[test]
fn what_follows_the_density_is_counted_and_not_read() {
    // Lines 14 and 15 of the fixture stand where the wiki places the
    // augmentation occupancies. The wiki gives no layout for them, so the
    // reader takes no number from them: text that could not be any such
    // block is counted just the same.
    let file = chg(EIGHT_ELECTRONS);
    assert_eq!(
        file.unread_tail,
        Some(UnreadTail {
            first_line: 14,
            lines: 2
        })
    );
    let grid = "2 2 2\n4 12 6 10 8\n8 2 14\n";
    let nonsense = chg(&format!(
        "{STRUCTURE}{grid}\nnot a number\n\n*** nan 1e999\n1 2 3\n"
    ));
    assert_eq!(
        nonsense.unread_tail,
        Some(UnreadTail {
            first_line: 15,
            lines: 3
        })
    );
    assert_eq!(nonsense.density_times_volume, file.density_times_volume);
    // Trailing blank lines are no tail.
    assert_eq!(chg(&format!("{STRUCTURE}{grid}\n\n  \n")).unread_tail, None);
}

#[test]
fn a_further_data_set_is_refused_by_name() {
    let grid = "2 2 2\n4 12 6 10 8\n8 2 14\n";
    // The layout the wiki gives for a file without augmentation blocks: a
    // blank line, the dimensions again, the magnetisation.
    let directly = format!("{STRUCTURE}{grid}\n  2  2  2\n1 1 1 1 1 1 1 1\n");
    // And beyond text of the kind the reader cannot step over.
    let beyond = format!("{STRUCTURE}{grid}some block 1 2\n 0.5 0.5\n2 2 2\n1 1 1 1 1 1 1 1\n");
    for (text, line) in [(directly, 15), (beyond, 16)] {
        let error = chgcar::run(&Ctx::new(), &text).unwrap_err();
        assert!(matches!(error, QError::Unsupported { .. }), "{error:?}");
        let message = refusal::<Chgcar>(Err(error));
        assert!(
            message.starts_with(&format!("chgcar:line {line}: a further data set")),
            "{message}"
        );
        assert!(message.contains("magnetisation"), "{message}");
    }
}

#[test]
fn the_scaling_line_is_applied_in_each_of_its_three_forms() {
    // A sheared cell of unit volume: a = (1,0,0), b = (1,1,0), c = (1,1,1).
    let file = |scaling: &str, mode: &str| {
        chg(&format!(
            "sheared\n{scaling}\n1 0 0\n1 1 0\n1 1 1\nXe\n1\n{mode}\n0.5 0.5 0.5\n\n1 1 1\n54.0\n"
        ))
    };
    let close = |got: [f64; 3], expected: [f64; 3]| {
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 1e-12, "{got:?} is not {expected:?}");
        }
    };
    // One positive number scales every component: the volume is 3³.
    let uniform = file("3.0", "Direct");
    assert_eq!(uniform.scaling, Scaling::Uniform(3.0));
    assert!((uniform.cell_volume_angstrom3() - 27.0).abs() < 1e-12);
    close(uniform.lattice_angstrom()[2], [3.0, 3.0, 3.0]);
    // (a + b + c)/2 = (3, 2, 1)/2, times 3.
    close(uniform.cartesian_positions_angstrom()[0], [4.5, 3.0, 1.5]);
    assert!((uniform.density(0, 0, 0).unwrap() - 2.0).abs() < 1e-12);

    // One negative number is the volume wanted: -27 is the same cell.
    let volume = file("-27.0", "Direct");
    assert_eq!(volume.scaling, Scaling::TargetVolume(27.0));
    assert!((volume.cell_volume_angstrom3() - 27.0).abs() < 1e-12);
    for (got, expected) in volume
        .lattice_angstrom()
        .iter()
        .zip(uniform.lattice_angstrom())
    {
        close(*got, expected);
    }
    close(volume.cartesian_positions_angstrom()[0], [4.5, 3.0, 1.5]);

    // Three numbers scale the Cartesian components: a = (2,0,0),
    // b = (2,3,0), c = (2,3,4), of volume 24.
    let per_axis = file("2.0 3.0 4.0", "Direct");
    assert_eq!(per_axis.scaling, Scaling::PerAxis([2.0, 3.0, 4.0]));
    assert!((per_axis.cell_volume_angstrom3() - 24.0).abs() < 1e-12);
    close(per_axis.lattice_angstrom()[1], [2.0, 3.0, 0.0]);
    close(per_axis.cartesian_positions_angstrom()[0], [3.0, 3.0, 2.0]);
    assert!((per_axis.density(0, 0, 0).unwrap() - 2.25).abs() < 1e-12);

    // Cartesian positions take the same factors and not the lattice.
    close(
        file("3.0", "Cartesian").cartesian_positions_angstrom()[0],
        [1.5, 1.5, 1.5],
    );
    close(
        file("2.0 3.0 4.0", "kartesisch").cartesian_positions_angstrom()[0],
        [1.0, 1.5, 2.0],
    );
    // The electron count does not depend on the cell at all.
    for file in [&uniform, &volume, &per_axis] {
        assert_eq!(file.electrons().to_bits(), 54.0_f64.to_bits());
    }
}

#[test]
fn how_the_numbers_are_laid_out_on_lines_does_not_matter() {
    let expected = [4.0, 12.0, 6.0, 10.0, 8.0, 8.0, 2.0, 14.0];
    let layouts = [
        "2 2 2\n4 12 6 10 8\n8 2 14\n",
        "2 2 2\n4\n12\n6\n10\n8\n8\n2\n14\n",
        "2 2 2\n4 12 6 10 8 8 2 14",
        "   2   2   2\n 0.4D+01 0.12D+02\n\n 0.6E+01 1.0e1 8.\n\t8.0 +2 14.000\n",
        "2 2 2\r\n4 12 6 10 8\r\n8 2 14\r\n",
    ];
    for layout in layouts {
        let file = chg(&format!("{STRUCTURE}{layout}"));
        assert_eq!(file.density_times_volume, expected, "{layout:?}");
    }
}

#[test]
fn the_optional_lines_of_the_structure_block_are_read() {
    let grid = "\n1 1 1\n1.0\n";
    // Selective dynamics: three flags after each position.
    let selective = chg(&format!(
        "c\n1\n1 0 0\n0 1 0\n0 0 1\nFe O\n1 1\nSelective dynamics\nDirect\n0 0 0 T F T\n\
         0.5 0.5 0.5 F F F\n{grid}"
    ));
    assert_eq!(
        selective.selective_dynamics,
        Some(vec![[true, false, true], [false, false, false]])
    );
    assert_eq!(selective.positions_as_written.len(), 2);
    // No species names: the line is optional in the format.
    let nameless = chg(&format!(
        "c\n1\n1 0 0\n0 1 0\n0 0 1\n2 1\nd\n0 0 0\n0 0 0.5\n0.5 0 0\n{grid}"
    ));
    assert!(nameless.species.is_empty());
    assert_eq!(nameless.counts, [2, 1]);
    // A species with no ions is the file's to declare.
    let empty = chg(&format!(
        "c\n1\n1 0 0\n0 1 0\n0 0 1\nA B\n0 1\nd\n0 0 0\n{grid}"
    ));
    assert_eq!(empty.counts, [0, 1]);
    // The comment may be empty.
    assert_eq!(
        chg(&format!("\n1\n1 0 0\n0 1 0\n0 0 1\nA\n1\nd\n0 0 0\n{grid}")).comment,
        ""
    );
}

#[test]
fn malformed_density_blocks_are_refused_with_the_line() {
    let with = |body: &str| format!("{STRUCTURE}{body}");
    let cases = [
        // Fewer values than declared: the line where the data ended.
        (
            "chgcar:line 13",
            "declares 8 values and the file holds 7",
            with("2 2 2\n4 12 6 10 8\n8 2\n"),
        ),
        (
            "chgcar:line 13",
            "holds 7",
            with("2 2 2\n4 12 6 10 8\n8 2\n\n\n"),
        ),
        ("chgcar:line 11", "holds 0", with("2 2 2\n")),
        // A short grid that runs into whatever follows it.
        (
            "chgcar:line 14",
            "value 8 of 8 does not read",
            with("2 2 2\n4 12 6 10 8\n8 2\naugmentation occupancies 1 2\n"),
        ),
        (
            "chgcar:line 12",
            "goes on past the last",
            with("2 2 2\n4 12 6 10 8 8 2 14 99\n"),
        ),
        // Dimensions.
        (
            "chgcar:line 11",
            "expected the FFT-grid dimensions",
            with("2 2\n1 1 1 1\n"),
        ),
        (
            "chgcar:line 11",
            "expected the FFT-grid dimensions",
            with("2 2 2 2\n"),
        ),
        (
            "chgcar:line 11",
            "expected the FFT-grid dimensions",
            with("0.0 0.0 0.0 0.0\n"),
        ),
        ("chgcar:line 11", "not a positive integer", with("2 0 2\n")),
        ("chgcar:line 11", "not a positive integer", with("2 -2 2\n")),
        (
            "chgcar:line 11",
            "not a positive integer",
            with("2 2.0 2\n"),
        ),
        // Velocities, which a POSCAR may hold after its positions.
        (
            "chgcar:line 11",
            "not a positive integer",
            with("0.0 0.0 0.0\n"),
        ),
        (
            "chgcar:line 11",
            "not a positive integer in range",
            with("99999999999999999999999 1 1\n"),
        ),
        (
            "chgcar:line 11",
            "more points than can be counted",
            with("4294967296 4294967296 4294967296\n"),
        ),
        (
            "chgcar:line 11",
            "more points than can be counted",
            with(&format!("{} 2 1\n", usize::MAX)),
        ),
        (
            "chgcar:line 11",
            "a grid of 67108864 points",
            with("1024 1024 64\n"),
        ),
        // Values.
        (
            "chgcar:line 12",
            "value 3 of 8 is a field that overflowed to asterisks",
            with("2 2 2\n4 12 ***************** 10 8\n8 2 14\n"),
        ),
        (
            "chgcar:line 13",
            "value 6 of 8 does not read",
            with("2 2 2\n4 12 6 10 8\nnan 2 14\n"),
        ),
        (
            "chgcar:line 13",
            "not a finite number",
            with("2 2 2\n4 12 6 10 8\n8 1e999 14\n"),
        ),
        // Two fields run together are one token and not two numbers.
        (
            "chgcar:line 12",
            "value 1 of 8 does not read",
            with("2 2 2\n0.4E+01-0.12E+02 6 10 8\n8 2 14\n"),
        ),
        ("chgcar", "no FFT-grid dimensions", STRUCTURE.to_owned()),
    ];
    check_refusals(|text| chgcar::run(&Ctx::new(), text), &cases);
}

#[test]
fn malformed_structure_blocks_are_refused_with_the_line() {
    let grid = "\n1 1 1\n1.0\n";
    let file = |lines: [&str; 9]| format!("{}\n{grid}", lines.join("\n"));
    let good = [
        "c", "1.0", "1 0 0", "0 1 0", "0 0 1", "Si", "1", "Direct", "0 0 0",
    ];
    assert_eq!(chg(&file(good)).counts, [1]);
    let change = |at: usize, replacement: &'static str| {
        let mut lines = good;
        lines[at - 1] = replacement;
        file(lines)
    };
    let many = vec!["X"; MAX_SPECIES + 1].join(" ");
    let cases = [
        ("chgcar:line 2", "scaling line", change(2, "0.0")),
        ("chgcar:line 2", "scaling line", change(2, "1.0 2.0")),
        ("chgcar:line 2", "scaling line", change(2, "1.0 -2.0 1.0")),
        ("chgcar:line 2", "scaling line", change(2, "one")),
        ("chgcar:line 2", "scaling line", change(2, "")),
        ("chgcar:line 2", "scaling line", change(2, "inf")),
        ("chgcar:line 4", "three numbers", change(4, "0 1")),
        ("chgcar:line 4", "three numbers", change(4, "0 1 0 ! b")),
        ("chgcar:line 3", "not a finite number", change(3, "1 0 x")),
        // Coplanar vectors hold no volume to divide by.
        (
            "chgcar:line 5",
            "no finite nonzero volume",
            change(5, "1 1 0"),
        ),
        // A scaling that takes the volume out of range.
        (
            "chgcar:line 5",
            "no finite nonzero volume",
            change(2, "1e200"),
        ),
        ("chgcar:line 6", "mixes species names", change(6, "Si 2")),
        ("chgcar:line 7", "not a count", change(7, "one")),
        ("chgcar:line 7", "not a count", change(7, "-1")),
        ("chgcar:line 7", "no ion at all", change(7, "0")),
        ("chgcar:line 7", "no ion at all", change(7, "")),
        (
            "chgcar:line 7",
            "1 species names and 2 counts",
            change(7, "1 0"),
        ),
        (
            "chgcar:line 7",
            "overflow when summed",
            change(7, "18446744073709551615 1"),
        ),
        ("chgcar:line 8", "coordinate mode", change(8, "0 0 0")),
        ("chgcar:line 8", "coordinate mode", change(8, "")),
        ("chgcar:line 9", "three numbers", change(9, "0 0")),
        // A species label after a position, which VASP's own reader skips.
        ("chgcar:line 9", "three numbers", change(9, "0 0 0 Si")),
        ("chgcar:line 9", "not a finite number", change(9, "0 0 nan")),
        // A fraction of a lattice vector that overflows when multiplied out.
        (
            "chgcar:line 9",
            "is not finite",
            "c\n1e100\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n1e300 0 0\n".to_owned(),
        ),
        (
            "chgcar:line 10",
            "three numbers and three `T`/`F` flags",
            "c\n1\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nSelective\nDirect\n0 0 0\n".to_owned(),
        ),
        (
            "chgcar:line 10",
            "flag is `T` or `F`",
            "c\n1\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nSelective\nDirect\n0 0 0 T F .TRUE.\n".to_owned(),
        ),
        // The file stops inside the block.
        ("chgcar", "the file is empty", String::new()),
        ("chgcar:line 1", "before the scaling line", "c\n".to_owned()),
        (
            "chgcar:line 4",
            "before the three lattice vectors",
            "c\n1\n1 0 0\n0 1 0\n".to_owned(),
        ),
        (
            "chgcar:line 9",
            "before position 2 of 2",
            "c\n1\n1 0 0\n0 1 0\n0 0 1\nSi\n2\nDirect\n0 0 0\n".to_owned(),
        ),
    ];
    check_refusals(|text| chgcar::run(&Ctx::new(), text), &cases);
    // More names than any file has.
    let crowded = format!("c\n1\n1 0 0\n0 1 0\n0 0 1\n{many}\n1\nd\n0 0 0\n{grid}");
    let error = chgcar::run(&Ctx::new(), &crowded).unwrap_err();
    assert!(matches!(error, QError::Unsupported { .. }), "{error:?}");
    let message = refusal::<Chgcar>(Err(error));
    assert!(
        message.starts_with("chgcar:line 6: more than 256 species names"),
        "{message}"
    );
}

#[test]
fn a_chgcar_is_admitted_before_anything_is_allocated_for_it() {
    // A header that declares 256³ points, 128 MiB of doubles, in a file of a
    // hundred bytes: refused from the three numbers, for exactly the bytes
    // the grid and the one position would take.
    let huge = format!("{STRUCTURE}256 256 256\n");
    let starved = Ctx::new().with_memory_limit(1 << 20);
    match chgcar::run(&starved, &huge) {
        Err(QError::MemoryExceeded {
            requested_bytes, ..
        }) => assert_eq!(requested_bytes, 256 * 256 * 256 * 8 + 24),
        other => panic!("{other:?}"),
    }
    // With the budget to hold it the same file is a short grid, at the line
    // of its dimensions, and nothing near 128 MiB was reserved for it: the
    // reserve is bounded by the bytes the source has.
    let message = refusal(chgcar::run(&Ctx::new(), &huge));
    assert!(message.starts_with("chgcar:line 11"), "{message}");
    assert!(message.contains("declares 16777216 values"), "{message}");

    // The same for a count of ions the file cannot hold.
    let crowded = "c\n1\n1 0 0\n0 1 0\n0 0 1\nSi\n1000000000\nDirect\n0 0 0\n";
    match chgcar::run(&starved, crowded) {
        Err(QError::MemoryExceeded {
            requested_bytes, ..
        }) => assert_eq!(requested_bytes, 24_000_000_000),
        other => panic!("{other:?}"),
    }
    let message = refusal(chgcar::run(&Ctx::new(), crowded));
    assert!(message.starts_with("chgcar:line 9"), "{message}");

    // The ceiling: one point over what a source under the crate's limit can
    // hold is refused by name, whatever the budget.
    assert_eq!(MAX_GRID_POINTS, MAX_SOURCE_BYTES / 2);
    let over = format!("{STRUCTURE}{} 1 1\n", MAX_GRID_POINTS + 1);
    assert!(matches!(
        chgcar::run(&Ctx::new(), &over),
        Err(QError::Unsupported { .. })
    ));
    let at = format!("{STRUCTURE}{MAX_GRID_POINTS} 1 1\n");
    assert!(matches!(
        chgcar::run(&starved, &at),
        Err(QError::MemoryExceeded { .. })
    ));

    // A budget smaller than the source refuses before a line is read.
    assert!(matches!(
        chgcar::run(&Ctx::new().with_memory_limit(64), INDEX_GRID),
        Err(QError::MemoryExceeded { .. })
    ));
    assert!(chgcar::run(&Ctx::new().with_memory_limit(1 << 20), INDEX_GRID).is_ok());
}

#[test]
fn both_readers_honour_cancellation_and_the_source_ceiling() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        chgcar::run(&cancelled, INDEX_GRID),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        outcar::run(&cancelled, TWO_STEPS),
        Err(QError::Cancelled { .. })
    ));

    let oversized = " ".repeat(MAX_SOURCE_BYTES + 1);
    assert!(matches!(
        chgcar::run(&Ctx::new(), &oversized),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        outcar::run(&Ctx::new(), &oversized),
        Err(QError::Unsupported { .. })
    ));

    assert!(matches!(
        outcar::run(&Ctx::new().with_memory_limit(1024), TWO_STEPS),
        Err(QError::MemoryExceeded { .. })
    ));
    assert!(outcar::run(&Ctx::new().with_memory_limit(1 << 20), TWO_STEPS).is_ok());
}

fn check_chgcar(file: &Chgcar) {
    let [nx, ny, nz] = file.grid;
    assert_eq!(file.density_times_volume.len(), nx * ny * nz);
    assert_eq!(
        file.index(nx - 1, ny - 1, nz - 1),
        Some(file.density_times_volume.len() - 1)
    );
    assert!(file.density_times_volume.iter().all(|v| v.is_finite()));
    assert_eq!(
        file.positions_as_written.len(),
        file.counts.iter().sum::<usize>()
    );
    assert!(file.species.is_empty() || file.species.len() == file.counts.len());
    if let Some(flags) = &file.selective_dynamics {
        assert_eq!(flags.len(), file.positions_as_written.len());
    }
    let volume = file.cell_volume_angstrom3();
    assert!(volume.is_finite() && volume > 0.0, "{volume}");
    assert!(
        file.cartesian_positions_angstrom()
            .iter()
            .flatten()
            .all(|x| x.is_finite())
    );
    if let Some(tail) = file.unread_tail {
        assert!(tail.lines > 0 && tail.first_line > 8);
    }
}

#[test]
fn mutated_chgcars_return_and_never_panic() {
    let dictionary = [
        "\n",
        "\n\n",
        " ",
        "-",
        ".",
        "0",
        "1 1",
        "2 3 4",
        "2 2 2",
        "  2  2  2\n",
        "0.5",
        "E+00",
        "D+01",
        "1e400",
        "nan",
        "*****",
        "99999999999999999999",
        "4294967296 4294967296 4294967296",
        "Direct",
        "Cartesian",
        "Selective dynamics\n",
        " T T F",
        "Si",
        "augmentation occupancies 1 2",
    ];
    let mut rng = Rng::new(0xc46_ca2);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let seeds = [INDEX_GRID, EIGHT_ELECTRONS];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..3000 {
        let mutated = mutate(&mut rng, seeds[round % 2], &dictionary);
        match chgcar::run(&ctx, &mutated) {
            Ok(file) => {
                accepted += 1;
                check_chgcar(&file);
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 100 && refused > 1000,
        "{accepted} accepted, {refused} refused"
    );
}

// ───────────────────────────── OUTCAR ─────────────────────────────

#[test]
fn an_outcar_gives_its_last_step_under_the_files_own_names() {
    let log = out(TWO_STEPS);
    assert_eq!(
        (log.ionic_steps, log.force_tables, log.stress_blocks),
        (2, 2, 2)
    );
    // Each energy under its own name: none is "the" energy. The block of the
    // electronic step, headed in lower case with -99 in it, is not read.
    assert_eq!(
        log.energies,
        Some(Energies {
            line: 58,
            free_energy_toten_ev: -10.75,
            energy_without_entropy_ev: -10.5,
            energy_sigma_to_zero_ev: -10.625,
        })
    );
    assert_eq!(
        log.forces,
        Some(Forces {
            line: 51,
            positions_angstrom: vec![[0.01, -0.02, 0.03], [1.24, 1.27, 1.22]],
            total_force_ev_per_angstrom: vec![[0.001, -0.002, 0.003], [-0.0015, 0.0025, -0.0035]],
            total_drift_ev_per_angstrom: Some([-0.0005, 0.0005, -0.0005]),
        })
    );
    // Components in the order of the column heading, XX YY ZZ XY YZ ZX,
    // with the signs printed.
    assert_eq!(
        log.stress,
        Some(Stress {
            line: 41,
            total_ev: [0.02, 0.04, -0.06, 0.0025, -0.005, 0.0075],
            in_kb: [0.8, 1.6, -2.4, 0.1, -0.2, 0.3],
        })
    );
    assert_eq!(
        log.pressure,
        Some(Pressure {
            line: 49,
            external_pressure_kb: 0.0,
            pulay_stress_kb: Some(0.5),
        })
    );
    assert!(log.flags.is_empty(), "{:?}", log.flags);
}

#[test]
fn the_first_step_alone_reads_as_the_first_step() {
    let log = out(&lines(TWO_STEPS, 1, 38));
    assert_eq!(
        (log.ionic_steps, log.force_tables, log.stress_blocks),
        (1, 1, 1)
    );
    assert_eq!(
        log.energies,
        Some(Energies {
            line: 33,
            free_energy_toten_ev: -10.5,
            energy_without_entropy_ev: -10.25,
            energy_sigma_to_zero_ev: -10.375,
        })
    );
    let forces = log.forces.unwrap();
    assert_eq!(
        forces.total_force_ev_per_angstrom,
        vec![[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]]
    );
    assert_eq!(forces.total_drift_ev_per_angstrom, Some([0.0; 3]));
    assert_eq!(
        log.stress.unwrap().in_kb.to_vec(),
        vec![16.0, 20.0, 24.0, 0.4, -0.8, 1.2]
    );
    assert_eq!(
        log.pressure,
        Some(Pressure {
            line: 24,
            external_pressure_kb: 20.0,
            pulay_stress_kb: Some(0.0),
        })
    );
    assert!(log.flags.is_empty(), "{:?}", log.flags);
}

#[test]
fn conditions_that_change_what_the_numbers_mean_are_flagged() {
    let has = |log: &Outcar, needle: &str| {
        assert!(
            log.flags.iter().any(|flag| flag.contains(needle)),
            "{needle:?} not in {:?}",
            log.flags
        );
    };
    // Cut after the second force table and before the second energy block:
    // the forces are of step two and the energies of step one.
    let cut = out(&lines(TWO_STEPS, 1, 56));
    assert_eq!((cut.ionic_steps, cut.force_tables), (1, 2));
    assert_eq!(cut.energies.unwrap().line, 33);
    assert_eq!(cut.forces.as_ref().unwrap().line, 51);
    has(&cut, "2 force table(s) and 1 energy block(s)");
    has(&cut, "2 stress block(s) and 1 energy block(s)");

    // Nothing recognised: an empty record that says so twice.
    let empty = out("a file that is not an OUTCAR\n");
    assert_eq!(
        (empty.ionic_steps, empty.force_tables, empty.stress_blocks),
        (0, 0, 0)
    );
    assert!(empty.energies.is_none() && empty.forces.is_none());
    assert!(empty.stress.is_none() && empty.pressure.is_none());
    assert_eq!(empty.flags.len(), 2, "{:?}", empty.flags);
    has(&empty, "no energy is returned");
    has(&empty, "no forces are returned");
    assert_eq!(out("").flags.len(), 2);

    // A run without stress is not flagged for it: lines 26 to 38 are one
    // step's force table and energy block.
    let no_stress = out(&lines(TWO_STEPS, 26, 38));
    assert!(no_stress.stress.is_none());
    assert!(no_stress.flags.is_empty(), "{:?}", no_stress.flags);

    // Machine-learned force-field blocks are passed over, and said to be.
    let learned = out(&format!(
        "{TWO_STEPS}  ML FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n  \
         ---------------------------------------------------\n  \
         free  energy ML TOTEN  =        -1.00000000 eV\n"
    ));
    assert_eq!(
        learned.energies.unwrap().free_energy_toten_ev.to_bits(),
        (-10.75_f64).to_bits()
    );
    assert_eq!(learned.ionic_steps, 2);
    has(&learned, "1 machine-learned force-field energy block(s)");

    // A heading that begins like one of the two and is not it.
    let variant = out(&format!(
        "{TWO_STEPS} POSITION      TOTAL-FORCE (eV/Angst) (other)\n \
         ---------------------------------------------\n   0.0 0.0 0.0  9.0 9.0 9.0\n \
         ---------------------------------------------\n"
    ));
    assert_eq!(variant.force_tables, 2);
    assert_eq!(variant.forces.as_ref().unwrap().line, 51);
    has(&variant, "1 force or stress heading(s)");

    // A table with a different number of rows from the one before.
    let fewer = out(&format!(
        "{TWO_STEPS} POSITION      TOTAL-FORCE (eV/Angst)\n \
         ---------------------------------------------\n   0.0 0.0 0.0  0.5 0.5 0.5\n \
         ---------------------------------------------\n"
    ));
    assert_eq!(fewer.force_tables, 3);
    assert_eq!(fewer.forces.as_ref().unwrap().positions_angstrom.len(), 1);
    // No drift line under the last table: none is carried over from the one
    // before.
    assert_eq!(
        fewer.forces.as_ref().unwrap().total_drift_ev_per_angstrom,
        None
    );
    has(
        &fewer,
        "line 65: this force table has 1 rows and the one before it had 2",
    );
    has(&fewer, "3 force table(s) and 2 energy block(s)");
}

#[test]
fn the_documented_lines_read_however_they_are_spaced() {
    let rule = "---------------------------------------------------";
    let block = |toten: &str, rest: &str| {
        format!("FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n{rule}\n{toten}\n{rest}\n")
    };
    let expected = Some(Energies {
        line: 1,
        free_energy_toten_ev: -1.5,
        energy_without_entropy_ev: -1.25,
        energy_sigma_to_zero_ev: -1.375,
    });
    let spellings = [
        // As the tutorial prints the two lines, one under the other.
        block(
            " free  energy   TOTEN  =        -1.50000000 eV",
            " energy  without entropy=       -1.25000000  energy(sigma->0) =       -1.37500000",
        ),
        // A sign against the equals sign; a space before it; a blank line
        // between the two; Fortran exponents.
        block(
            "free energy TOTEN =-1.5 eV",
            "\nenergy without entropy =-1.25 energy(sigma->0) =-1.375",
        ),
        block(
            "  free  energy   TOTEN  =  -0.15D+01 eV",
            "\n\n  energy  without entropy=  -0.125E+01  energy(sigma->0) =  -1.375",
        ),
    ];
    for text in spellings {
        assert_eq!(out(&text).energies, expected, "{text}");
    }

    // The pressure line with and without its second half.
    let alone = out("  external pressure =    -100.29567 kB\n");
    assert_eq!(
        alone.pressure,
        Some(Pressure {
            line: 1,
            external_pressure_kb: -100.295_67,
            pulay_stress_kb: None,
        })
    );
    let both = out(" external pressure =-2.34 kB  Pullay stress =0.25 kB\n");
    assert_eq!(
        both.pressure,
        Some(Pressure {
            line: 1,
            external_pressure_kb: -2.34,
            pulay_stress_kb: Some(0.25),
        })
    );
    // A drift line with no table above it belongs to nothing.
    assert!(out("    total drift:   0.1 0.2 0.3\n").forces.is_none());
}

fn change(at: usize, replacement: &str) -> String {
    with_line(TWO_STEPS, at, replacement)
}

#[test]
fn energy_blocks_that_do_not_parse_are_errors_with_their_line() {
    let cases = [
        // The energy block: heading 33, rule, TOTEN 35, blank, 37.
        (
            "outcar:line 35",
            "TOTEN is a field that overflowed to asterisks",
            change(35, "  free  energy   TOTEN  =  **************** eV"),
        ),
        (
            "outcar:line 35",
            "expected `free  energy   TOTEN",
            change(35, "  free  energy ML TOTEN  =       -10.50000000 eV"),
        ),
        (
            "outcar:line 35",
            "expected `free  energy   TOTEN",
            change(35, "  free  energy   TOTEN  =       -10.50000000"),
        ),
        (
            "outcar:line 35",
            "not a finite number",
            change(35, "  free  energy   TOTEN  =       nan eV"),
        ),
        (
            "outcar:line 37",
            "expected `energy  without entropy",
            change(37, "  energy  without entropy=      -10.25000000"),
        ),
        (
            "outcar:line 37",
            "energy(sigma->0) is a field that overflowed",
            change(
                37,
                "  energy  without entropy=  -10.25  energy(sigma->0) =  ********",
            ),
        ),
        (
            "outcar:line 33",
            "energy block is cut short",
            lines(TWO_STEPS, 1, 34),
        ),
        (
            "outcar:line 33",
            "energy block is cut short",
            lines(TWO_STEPS, 1, 36),
        ),
    ];
    check_refusals(|text| outcar::run(&Ctx::new(), text), &cases);
}

#[test]
fn force_tables_that_do_not_parse_are_errors_with_their_line() {
    let cases = [
        // The force table: heading 26, rule 27, rows 28 and 29, rule 30.
        (
            "outcar:line 28",
            "three position and three force components",
            change(
                28,
                "      0.00000      0.00000      0.00000         0.100000     -0.200000",
            ),
        ),
        // Two columns run together, as wide values do in fixed fields.
        (
            "outcar:line 28",
            "three position and three force components",
            change(
                28,
                "      0.00000      0.00000      0.00000      0.100000-1234.200000      0.3",
            ),
        ),
        (
            "outcar:line 29",
            "a force component is a field that overflowed to asterisks",
            change(
                29,
                "      1.25000      1.25000      1.25000   ********   0.200000   -0.300000",
            ),
        ),
        (
            "outcar:line 29",
            "a position: \"x\" is not a finite number",
            change(
                29,
                "      1.25000      x      1.25000   0.1   0.200000   -0.300000",
            ),
        ),
        (
            "outcar:line 27",
            "not followed by its rule",
            change(27, " no rule here"),
        ),
        (
            "outcar:line 26",
            "force table is cut short",
            lines(TWO_STEPS, 1, 28),
        ),
        (
            "outcar:line 26",
            "force table is cut short",
            lines(TWO_STEPS, 1, 26),
        ),
        (
            "outcar:line 26",
            "no rows",
            format!("{}{}", lines(TWO_STEPS, 1, 27), lines(TWO_STEPS, 30, 38)),
        ),
        (
            "outcar:line 31",
            "`total drift:` line that does not read",
            change(
                31,
                "    total drift:                                0.000000      0.000000",
            ),
        ),
        (
            "outcar:line 31",
            "a drift component",
            change(31, "    total drift:     0.000000      0.000000    ******"),
        ),
    ];
    check_refusals(|text| outcar::run(&Ctx::new(), text), &cases);
}

#[test]
fn stress_blocks_that_do_not_parse_are_errors_with_their_line() {
    let cases = [
        // The stress block: heading 16, columns 17, Total 22, in kB 23.
        (
            "outcar:line 17",
            "expected the column heading",
            change(
                17,
                "  Direction    XX          YY          ZZ          XY          ZX          YZ",
            ),
        ),
        (
            "outcar:line 22",
            "`Total` row that is not six numbers",
            change(22, "  Total       0.40000     0.50000     0.60000"),
        ),
        (
            "outcar:line 22",
            "a `Total` component",
            change(22, "  Total   0.4  0.5  0.6  0.01  -0.02  *******"),
        ),
        (
            "outcar:line 23",
            "expected the `in kB` row",
            change(
                23,
                "  in GPa      1.60000     2.00000     2.40000     0.04000    -0.08000     0.12000",
            ),
        ),
        (
            "outcar:line 23",
            "expected the `in kB` row",
            change(
                23,
                "  in kB      16.00000    20.00000    24.00000-12345.40000    -0.80000     1.20000",
            ),
        ),
        (
            "outcar:line 23",
            "an `in kB` component",
            change(23, "  in kB   16.0  20.0  24.0  0.4  -0.8  inf"),
        ),
        // No `Total` row: the block runs into the next line it knows.
        (
            "outcar:line 16",
            "no `Total` row before line 24",
            change(22, ""),
        ),
        (
            "outcar:line 16",
            "stress block is cut short",
            lines(TWO_STEPS, 1, 20),
        ),
        (
            "outcar:line 16",
            "stress block is cut short",
            lines(TWO_STEPS, 1, 22),
        ),
        (
            "outcar:line 24",
            "`external pressure` line that does not read",
            change(24, "  external pressure =       20.00 GPa"),
        ),
        (
            "outcar:line 24",
            "`external pressure` line that does not read",
            change(
                24,
                "  external pressure =       20.00 kB  Pulay stress =        0.00 kB",
            ),
        ),
        (
            "outcar:line 24",
            "the external pressure is a field that overflowed",
            change(
                24,
                "  external pressure =  ******** kB  Pullay stress =        0.00 kB",
            ),
        ),
    ];
    check_refusals(|text| outcar::run(&Ctx::new(), text), &cases);
}

fn check_outcar(log: &Outcar) {
    assert_eq!(log.energies.is_some(), log.ionic_steps > 0);
    assert_eq!(log.forces.is_some(), log.force_tables > 0);
    assert_eq!(log.stress.is_some(), log.stress_blocks > 0);
    if let Some(energies) = log.energies {
        assert!(energies.line > 0);
        assert!(
            [
                energies.free_energy_toten_ev,
                energies.energy_without_entropy_ev,
                energies.energy_sigma_to_zero_ev
            ]
            .iter()
            .all(|e| e.is_finite())
        );
    } else {
        assert!(log.flags.iter().any(|f| f.contains("no energy")));
    }
    if let Some(forces) = &log.forces {
        assert!(!forces.positions_angstrom.is_empty());
        assert_eq!(
            forces.positions_angstrom.len(),
            forces.total_force_ev_per_angstrom.len()
        );
        assert!(
            forces
                .positions_angstrom
                .iter()
                .chain(&forces.total_force_ev_per_angstrom)
                .flatten()
                .chain(forces.total_drift_ev_per_angstrom.iter().flatten())
                .all(|x| x.is_finite())
        );
    } else {
        assert!(log.flags.iter().any(|f| f.contains("no forces")));
    }
    if let Some(stress) = log.stress {
        assert!(
            stress
                .total_ev
                .iter()
                .chain(&stress.in_kb)
                .all(|x| x.is_finite())
        );
    }
    if let Some(pressure) = log.pressure {
        assert!(pressure.external_pressure_kb.is_finite());
        assert!(pressure.pulay_stress_kb.is_none_or(f64::is_finite));
    }
    if log.ionic_steps != log.force_tables {
        assert!(!log.flags.is_empty());
    }
}

#[test]
fn mutated_outcars_return_and_never_panic() {
    let dictionary = [
        "\n",
        "\n\n",
        " ",
        "-",
        ".",
        "=",
        "0.5",
        "1e400",
        "nan",
        "********",
        "99999999999999999999",
        " kB",
        " eV",
        "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n",
        "  ML FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n",
        "  free  energy   TOTEN  =  ",
        "  energy  without entropy=  ",
        "energy(sigma->0) =",
        " POSITION      TOTAL-FORCE (eV/Angst)\n",
        " POSITION      TOTAL-FORCE (eV/Angst) (other)\n",
        "  FORCE on cell =-STRESS in cart. coord.  units (eV):\n",
        "  Direction    XX          YY          ZZ          XY          YZ          ZX\n",
        "  Total  ",
        "  in kB  ",
        "    total drift:  ",
        "  external pressure = ",
        " ---------------------------------------------------\n",
    ];
    let mut rng = Rng::new(0x0c7_ca2);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (mut accepted, mut refused) = (0, 0);
    for _ in 0..3000 {
        let mutated = mutate(&mut rng, TWO_STEPS, &dictionary);
        match outcar::run(&ctx, &mutated) {
            Ok(log) => {
                accepted += 1;
                check_outcar(&log);
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 300 && refused > 1000,
        "{accepted} accepted, {refused} refused"
    );
}
