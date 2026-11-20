//! The Wannier90 file set: where each number of a hand-written file lands,
//! the round trips on the bits, every refusal with its line, the contexts,
//! and mutated inputs.
//!
//! The fixtures under `fixtures/wannier90/` were typed by hand from the
//! layouts of the Wannier90 user guide; no program wrote them. The values the
//! tests expect are typed here a second time, beside the index each must
//! land at, so a reader that swapped two indices would not agree with them.

mod common;

use common::{Rng, mutate};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_interop::materials::wannier90::amn::{self, Amn};
use qemicore_interop::materials::wannier90::eig::{self, Eig};
use qemicore_interop::materials::wannier90::hr::{self, DEGENERACIES_PER_LINE, Hr};
use qemicore_interop::materials::wannier90::mmn::{self, Block, Mmn};
use qemicore_interop::materials::wannier90::win::{
    self, Atoms, Coordinates, Site, UnitCell, Unread, Win,
};
use qemicore_interop::materials::wannier90::{LengthUnit, consistent};

const WIN: &str = include_str!("fixtures/wannier90/chain.win");
const EIG: &str = include_str!("fixtures/wannier90/chain.eig");
const MMN: &str = include_str!("fixtures/wannier90/chain.mmn");
const AMN: &str = include_str!("fixtures/wannier90/chain.amn");
const HR: &str = include_str!("fixtures/wannier90/chain_hr.dat");

// ───────────────────────────── helpers ─────────────────────────────

fn read<T>(run: impl Fn(&Ctx, &str) -> Result<T>, text: &str) -> T {
    run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn message(error: QError) -> String {
    match error {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        other => panic!("unexpected error {other:?}"),
    }
}

/// Each case is refused, at exactly the location named (`eig:line 3`, or
/// `eig` for a refusal of the whole file), with the phrase in its message.
fn assert_refused<T: std::fmt::Debug>(
    run: impl Fn(&Ctx, &str) -> Result<T>,
    cases: &[(&str, &str, &str)],
) {
    for (location, needle, text) in cases {
        let message = message(run(&Ctx::new(), text).expect_err(text));
        let located = message
            .strip_prefix(location)
            .is_some_and(|rest| rest.starts_with(": "));
        assert!(
            located,
            "{location:?} is not where {message:?} points\n{text}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

fn bit(values: [f64; 2]) -> [u64; 2] {
    values.map(f64::to_bits)
}

fn bits<'a>(values: impl IntoIterator<Item = &'a [f64; 2]>) -> Vec<u64> {
    values
        .into_iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect()
}

fn mmn_bits(record: &Mmn) -> Vec<u64> {
    bits(record.blocks.iter().flat_map(|block| &block.overlap))
}

fn amn_bits(record: &Amn) -> Vec<u64> {
    bits(record.projections.iter().flatten())
}

fn hr_bits(record: &Hr) -> Vec<u64> {
    bits(record.hoppings_ev.iter().flatten())
}

fn eig_bits(record: &Eig) -> Vec<u64> {
    record
        .energies_ev
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect()
}

fn win_bits(record: &Win) -> Vec<u64> {
    let cell = record.unit_cell.iter().flat_map(|cell| cell.vectors);
    let atoms = record
        .atoms
        .iter()
        .flat_map(|atoms| atoms.sites.iter().map(|site| site.position));
    record
        .kpoints
        .iter()
        .copied()
        .chain(cell)
        .chain(atoms)
        .flatten()
        .map(f64::to_bits)
        .collect()
}

/// Values a formatter gets wrong first: both zeros, the subnormal and
/// overflow edges, and numbers with no short decimal.
const AWKWARD: [f64; 12] = [
    0.0,
    -0.0,
    5e-324,
    f64::MIN_POSITIVE,
    f64::MAX,
    f64::MIN,
    1.0 / 3.0,
    0.1,
    1e-7,
    1e16,
    -123_456_789.123_456_79,
    std::f64::consts::PI,
];

fn value(rng: &mut Rng) -> f64 {
    match rng.below(8) {
        0 => 0.0,
        1 => -0.0,
        2 | 3 => rng.finite(),
        4 => AWKWARD[rng.below(AWKWARD.len())],
        _ => rng.unit(),
    }
}

fn complex(rng: &mut Rng) -> [f64; 2] {
    [value(rng), value(rng)]
}

fn triple(rng: &mut Rng) -> [f64; 3] {
    [value(rng), value(rng), value(rng)]
}

fn small(rng: &mut Rng) -> i32 {
    i32::try_from(rng.below(7)).unwrap() - 3
}

fn shuffle<T>(rng: &mut Rng, items: &mut [T]) {
    for last in (1..items.len()).rev() {
        items.swap(last, rng.below(last + 1));
    }
}

fn random_eig(rng: &mut Rng, kpts: usize, bands: usize) -> Eig {
    Eig {
        energies_ev: (0..kpts)
            .map(|_| (0..bands).map(|_| value(rng)).collect())
            .collect(),
    }
}

fn random_mmn(rng: &mut Rng, bands: usize, kpts: usize, nntot: usize) -> Mmn {
    let mut blocks = Vec::new();
    for k in 0..kpts {
        for b in 0..nntot {
            blocks.push(Block {
                k,
                neighbour: rng.below(kpts),
                // The first component is the neighbour's ordinal, so no two
                // blocks of a k-point name the same pair and G.
                g: [i32::try_from(b).unwrap(), small(rng), small(rng)],
                overlap: (0..bands * bands).map(|_| complex(rng)).collect(),
            });
        }
    }
    // The format fixes no order of blocks; the record keeps the file's.
    shuffle(rng, &mut blocks);
    Mmn {
        comment: format!("random overlaps {}", rng.below(1000)),
        num_bands: bands,
        num_kpts: kpts,
        nntot,
        blocks,
    }
}

fn random_amn(rng: &mut Rng, bands: usize, kpts: usize, wann: usize) -> Amn {
    Amn {
        comment: format!("random projections {}", rng.below(1000)),
        num_bands: bands,
        num_kpts: kpts,
        num_wann: wann,
        projections: (0..kpts)
            .map(|_| (0..bands * wann).map(|_| complex(rng)).collect())
            .collect(),
    }
}

fn random_hr(rng: &mut Rng, wann: usize, nrpts: usize) -> Hr {
    let mut vectors: Vec<[i32; 3]> = (0..nrpts)
        .map(|r| [i32::try_from(r).unwrap() - 7, small(rng), small(rng)])
        .collect();
    shuffle(rng, &mut vectors);
    Hr {
        comment: format!("random hamiltonian {}", rng.below(1000)),
        num_wann: wann,
        vectors,
        degeneracy: (0..nrpts)
            .map(|_| u32::try_from(rng.below(6)).unwrap() + 1)
            .collect(),
        hoppings_ev: (0..nrpts)
            .map(|_| (0..wann * wann).map(|_| complex(rng)).collect())
            .collect(),
    }
}

fn random_win(rng: &mut Rng) -> Win {
    let unit = |rng: &mut Rng| {
        if rng.below(2) == 0 {
            LengthUnit::Angstrom
        } else {
            LengthUnit::Bohr
        }
    };
    let sites = |rng: &mut Rng| {
        (0..rng.below(4))
            .map(|_| Site {
                symbol: ["H", "Si", "Fe", "X1"][rng.below(4)].to_owned(),
                position: triple(rng),
            })
            .collect()
    };
    let atoms = match rng.below(3) {
        0 => None,
        1 => Some(Atoms {
            coordinates: Coordinates::Fractional,
            sites: sites(rng),
        }),
        _ => Some(Atoms {
            coordinates: Coordinates::Cartesian(unit(rng)),
            sites: sites(rng),
        }),
    };
    let projections = [
        None,
        Some(String::new()),
        Some("random\n".to_owned()),
        Some("Bohr\nSi:sp3  ! four\n\n  f=0.25,0.25,0.25:s # one\n".to_owned()),
    ];
    Win {
        num_wann: 1 + rng.below(9),
        num_bands: (rng.below(2) == 0).then(|| 1 + rng.below(20)),
        mp_grid: [1 + rng.below(4), 1 + rng.below(4), 1 + rng.below(4)],
        unit_cell: (rng.below(3) > 0).then(|| UnitCell {
            unit: unit(rng),
            vectors: [triple(rng), triple(rng), triple(rng)],
        }),
        atoms,
        kpoints: (0..=rng.below(5)).map(|_| triple(rng)).collect(),
        projections: projections[rng.below(projections.len())].clone(),
        unread: Vec::new(),
    }
}

// ───────────────────────────── .win ─────────────────────────────

#[test]
fn the_master_input_gives_its_eight_keywords_and_keeps_the_rest() {
    let record = read(win::run, WIN);
    assert_eq!(record.num_wann, 2);
    assert_eq!(record.num_bands, Some(2));
    assert_eq!(record.mp_grid, [2, 1, 1]);
    let cell = record.unit_cell.expect("the file has a cell");
    assert_eq!(cell.unit, LengthUnit::Bohr);
    assert_eq!(
        cell.vectors,
        [[4.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    );
    let atoms = record.atoms.expect("the file has atoms");
    assert_eq!(atoms.coordinates, Coordinates::Fractional);
    assert_eq!(
        atoms.sites,
        [
            Site {
                symbol: "H".into(),
                position: [0.0, 0.0, 0.0]
            },
            Site {
                symbol: "He".into(),
                position: [0.5, 0.0, 0.0]
            },
        ]
    );
    assert_eq!(record.kpoints, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]);
    // The projections are text, comment and all, and nothing is read in it.
    assert_eq!(
        record.projections.as_deref(),
        Some("H:s\nf=0.5,0.0,0.0:s   # kept as written\n")
    );
    // What the module does not read is kept with its line, not dropped.
    assert_eq!(
        record.unread,
        [
            Unread {
                line: 6,
                keyword: "dis_num_iter".into(),
                value: "0".into(),
                block: false,
            },
            Unread {
                line: 30,
                keyword: "kpoint_path".into(),
                value: "G 0.0 0.0 0.0  X 0.5 0.0 0.0\n".into(),
                block: true,
            },
        ]
    );
}

fn minimal_win(extra: &str) -> String {
    format!("num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 0\nend kpoints\n{extra}")
}

#[test]
fn the_master_input_reads_in_every_spelling_the_guide_allows() {
    let plain = read(win::run, &minimal_win(""));
    assert_eq!((plain.num_wann, plain.num_bands), (1, None));
    assert!(plain.unit_cell.is_none() && plain.atoms.is_none() && plain.projections.is_none());
    assert!(plain.unread.is_empty());
    let spellings = [
        "num_wann 1\nmp_grid 1 1 1\nbegin kpoints\n0 0 0\nend kpoints\n",
        "NUM_WANN:1\nMp_Grid:1 1 1\nBEGIN KPOINTS\n0 0 0\nEND KPOINTS\n",
        "\tnum_wann\t=\t1 # one\n mp_grid  :  1  1  1 ! grid\n\nBegin Kpoints ! open\n\n  \
         0.0 0.0D0 0e0 # gamma\n# a comment line\nEnd Kpoints\n",
        // Order is not significant.
        "begin kpoints\n0 0 0\nend kpoints\nmp_grid = 1 1 1\nnum_wann = 1\n",
        "num_wann = 1\r\nmp_grid = 1 1 1\r\nbegin kpoints\r\n0 0 0\r\nend kpoints\r\n",
    ];
    for spelling in spellings {
        assert_eq!(read(win::run, spelling), plain, "{spelling}");
    }

    // The unit line is optional and ångström when absent; atoms_frac has none.
    let ang = "begin unit_cell_cart\n1 0 0\n0 2 0\n0 0 3\nend unit_cell_cart\n";
    let cell = read(win::run, &minimal_win(ang)).unit_cell.unwrap();
    assert_eq!(cell.unit, LengthUnit::Angstrom);
    assert_eq!(
        cell.vectors[1].map(f64::to_bits),
        [0.0, 2.0, 0.0].map(f64::to_bits)
    );
    for (word, unit) in [
        ("Ang", LengthUnit::Angstrom),
        ("ANG", LengthUnit::Angstrom),
        ("bohr", LengthUnit::Bohr),
        ("Bohr", LengthUnit::Bohr),
    ] {
        let cart = format!("begin atoms_cart\n{word}\nC 0.25 0.5 0.75\nend atoms_cart\n");
        let atoms = read(win::run, &minimal_win(&cart)).atoms.unwrap();
        assert_eq!(atoms.coordinates, Coordinates::Cartesian(unit));
        assert_eq!(
            atoms.sites[0].position.map(f64::to_bits),
            [0.25, 0.5, 0.75].map(f64::to_bits)
        );
    }
    let cart = "begin atoms_cart\nC 0.25 0.5 0.75\nend atoms_cart\n";
    assert_eq!(
        read(win::run, &minimal_win(cart))
            .atoms
            .unwrap()
            .coordinates,
        Coordinates::Cartesian(LengthUnit::Angstrom)
    );
}

#[test]
fn keywords_outside_the_subset_are_kept_verbatim_and_in_order() {
    let extra = "Exclude_Bands : 1-4, 7   ! shallow core\nspinors = .true.\nbegin nnkpts\n1 1 0 \
                 0 1 # up\n\nend nnkpts\nexclude_bands 9\n";
    let record = read(win::run, &minimal_win(extra));
    let kept: Vec<(usize, &str, &str, bool)> = record
        .unread
        .iter()
        .map(|u| (u.line, u.keyword.as_str(), u.value.as_str(), u.block))
        .collect();
    assert_eq!(
        kept,
        [
            (6, "exclude_bands", "1-4, 7", false),
            (7, "spinors", ".true.", false),
            (8, "nnkpts", "1 1 0 0 1 # up\n\n", true),
            // A keyword outside the subset given twice is two entries: which
            // one holds is for whoever interprets it.
            (12, "exclude_bands", "9", false),
        ]
    );
    // And the writer will not emit a record that stands for more than it
    // writes.
    let refusal = win::export(&record).unwrap_err();
    let QError::InvalidInput { field, message } = refusal else {
        panic!("wrong variant");
    };
    assert_eq!(field, "win.unread");
    assert!(message.contains("4 keyword(s)") && message.contains("`exclude_bands` from line 6"));
    let mut cleared = record;
    cleared.unread.clear();
    assert_eq!(
        win::export(&cleared).unwrap(),
        win::export(&read(win::run, &minimal_win(""))).unwrap()
    );
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_master_inputs_are_refused_with_the_line() {
    let cell =
        |rows: &str| minimal_win(&format!("begin unit_cell_cart\n{rows}end unit_cell_cart\n"));
    let cases = [
        (
            "win",
            "no `num_wann`",
            "mp_grid = 1 1 1\nbegin kpoints\n0 0 0\nend kpoints\n".to_owned(),
        ),
        (
            "win",
            "no `mp_grid`",
            "num_wann = 1\nbegin kpoints\n0 0 0\nend kpoints\n".to_owned(),
        ),
        (
            "win",
            "no `kpoints`",
            "num_wann = 1\nmp_grid = 1 1 1\n".to_owned(),
        ),
        ("win", "no `num_wann`", String::new()),
        (
            "win",
            "`kpoints` block is empty",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\nend kpoints\n".to_owned(),
        ),
        (
            "win:line 6",
            "`num_wann` is given twice",
            minimal_win("NUM_WANN 1\n"),
        ),
        (
            "win:line 7",
            "`num_bands` is given twice",
            minimal_win("num_bands 3\nnum_bands 3\n"),
        ),
        (
            "win:line 6",
            "`mp_grid` is given twice",
            minimal_win("mp_grid 1 1 1\n"),
        ),
        (
            "win:line 1",
            "num_wann = \"0\" is not a positive integer",
            "num_wann = 0\n".to_owned(),
        ),
        (
            "win:line 1",
            "not a positive integer",
            "num_wann = 1.5\n".to_owned(),
        ),
        (
            "win:line 1",
            "not a positive integer",
            "num_wann = 4 5\n".to_owned(),
        ),
        (
            "win:line 1",
            "not a positive integer",
            "num_wann = = 4\n".to_owned(),
        ),
        (
            "win:line 1",
            "not a positive integer",
            "num_wann = -4\n".to_owned(),
        ),
        (
            "win:line 2",
            "expected `mp_grid n1 n2 n3`",
            "num_wann = 1\nmp_grid = 1 1\n".to_owned(),
        ),
        (
            "win:line 2",
            "mp_grid = \"0\"",
            "num_wann = 1\nmp_grid = 1 0 1\n".to_owned(),
        ),
        (
            "win:line 2",
            "expected `mp_grid n1 n2 n3`",
            "num_wann = 1\nmp_grid = 2,2,2\n".to_owned(),
        ),
        ("win:line 1", "has no value", "num_wann\n".to_owned()),
        ("win:line 1", "has no value", "num_wann = ! 4\n".to_owned()),
        (
            "win:line 6",
            "neither `keyword value` nor",
            minimal_win("0.0 0.0 0.0\n"),
        ),
        (
            "win:line 6",
            "neither `keyword value` nor",
            minimal_win("= 4\n"),
        ),
        (
            "win:line 6",
            "closes no open block",
            minimal_win("end kpoints\n"),
        ),
        (
            "win:line 6",
            "`begin` takes the name of one block",
            minimal_win("begin\n"),
        ),
        (
            "win:line 6",
            "`begin` takes the name of one block",
            minimal_win("begin two names\n"),
        ),
        (
            "win:line 6",
            "`end` takes the name of one block",
            minimal_win("end\n"),
        ),
        (
            "win:line 6",
            "`kpoints` is a block",
            minimal_win("kpoints = 3\n"),
        ),
        (
            "win:line 6",
            "`projections` is a block",
            minimal_win("projections : H:s\n"),
        ),
        (
            "win:line 6",
            "is a keyword with a value on its line",
            minimal_win("begin num_wann\n4\nend num_wann\n"),
        ),
        (
            "win:line 3",
            "`kpoints` opened here is never closed",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 0\n".to_owned(),
        ),
        (
            "win:line 6",
            "`projections` opened here is never closed",
            minimal_win("begin projections\nH:s\n"),
        ),
        (
            "win:line 5",
            "`end atoms_frac` where the block `kpoints` opened at line 3",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 0\nend atoms_frac\n".to_owned(),
        ),
        (
            "win:line 4",
            "`begin` inside the block `kpoints` opened at line 3",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\nbegin atoms_frac\n".to_owned(),
        ),
        (
            "win:line 7",
            "`end` takes the name of one block",
            minimal_win("begin projections\nend\n"),
        ),
        (
            "win:line 4",
            "expected `x y z`",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0\nend kpoints\n".to_owned(),
        ),
        (
            "win:line 4",
            "expected `x y z`",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 0 1.0\nend kpoints\n".to_owned(),
        ),
        (
            "win:line 5",
            "\"nan\" is not a finite number",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 0\n0 nan 0\nend kpoints\n"
                .to_owned(),
        ),
        (
            "win:line 4",
            "\"1e999\" is not a finite number",
            "num_wann = 1\nmp_grid = 1 1 1\nbegin kpoints\n0 0 1e999\nend kpoints\n".to_owned(),
        ),
        (
            "win:line 6",
            "`kpoints` is given twice",
            minimal_win("begin kpoints\n0 0 0\nend kpoints\n"),
        ),
        (
            "win:line 9",
            "closes with 2 lattice vectors, not three",
            cell("1 0 0\n0 1 0\n"),
        ),
        (
            "win:line 10",
            "a fourth lattice vector",
            cell("1 0 0\n0 1 0\n0 0 1\n1 1 1\n"),
        ),
        (
            "win:line 7",
            "\"angstrom\" is not a unit",
            cell("angstrom\n1 0 0\n0 1 0\n0 0 1\n"),
        ),
        (
            "win:line 8",
            "expected `x y z`",
            cell("1 0 0\nbohr\n0 1 0\n0 0 1\n"),
        ),
        (
            "win:line 8",
            "expected `x y z`",
            cell("ang\nbohr\n1 0 0\n0 1 0\n0 0 1\n"),
        ),
        (
            "win:line 11",
            "`unit_cell_cart` is given twice",
            cell("1 0 0\n0 1 0\n0 0 1\nend unit_cell_cart\nbegin unit_cell_cart\n"),
        ),
        (
            "win:line 9",
            "may not both be given",
            minimal_win("begin atoms_frac\nH 0 0 0\nend atoms_frac\nbegin atoms_cart\n"),
        ),
        (
            "win:line 9",
            "may not both be given",
            minimal_win("begin atoms_cart\nH 0 0 0\nend atoms_cart\nbegin atoms_frac\n"),
        ),
        (
            "win:line 9",
            "`atoms_frac` is given twice",
            minimal_win("begin atoms_frac\nH 0 0 0\nend atoms_frac\nbegin atoms_frac\n"),
        ),
        (
            "win:line 7",
            "expected `symbol x y z`",
            minimal_win("begin atoms_frac\nH 0 0\nend atoms_frac\n"),
        ),
        (
            "win:line 7",
            "expected `symbol x y z`",
            minimal_win("begin atoms_frac\nang\nH 0 0 0\nend atoms_frac\n"),
        ),
        (
            "win:line 7",
            "expected `symbol x y z`",
            minimal_win("begin atoms_cart\n0 0 0\nend atoms_cart\n"),
        ),
        (
            "win:line 7",
            "\"angstrom\" is not a unit",
            minimal_win("begin atoms_cart\nangstrom\nH 0 0 0\nend atoms_cart\n"),
        ),
        (
            "win:line 7",
            "\"x\" is not a finite number",
            minimal_win("begin atoms_cart\nH 0 x 0\nend atoms_cart\n"),
        ),
        (
            "win:line 9",
            "`projections` is given twice",
            minimal_win("begin projections\nH:s\nend projections\nBegin Projections\n"),
        ),
    ];
    let cases: Vec<(&str, &str, &str)> = cases
        .iter()
        .map(|(location, needle, text)| (*location, *needle, text.as_str()))
        .collect();
    assert_refused(win::run, &cases);
}

#[test]
fn a_master_input_written_and_read_is_the_same_record_on_the_bits() {
    let mut rng = Rng::new(0x0077_696e);
    for _ in 0..200 {
        let record = random_win(&mut rng);
        let text = win::export(&record).unwrap();
        let back = read(win::run, &text);
        assert_eq!(back, record, "{text}");
        assert_eq!(win_bits(&back), win_bits(&record), "{text}");
        assert_eq!(win::export(&back).unwrap(), text);
    }
    // The fixture, once the entries the module did not read are set aside.
    let mut record = read(win::run, WIN);
    record.unread.clear();
    let text = win::export(&record).unwrap();
    assert!(text.starts_with("num_wann = 2\nnum_bands = 2\nmp_grid = 2 1 1\n\nbegin unit_cell_cart\nbohr\n4.0  0.0  0.0\n"));
    assert!(text.contains(
        "\nbegin projections\nH:s\nf=0.5,0.0,0.0:s   # kept as written\nend projections\n"
    ));
    assert_eq!(read(win::run, &text), record);
}

#[test]
fn the_master_input_writer_refuses_what_would_not_read_back() {
    let good = read(win::run, &minimal_win(""));
    assert!(win::export(&good).is_ok());
    let refused = |change: &dyn Fn(&mut Win), part: &str| {
        let mut record = good.clone();
        change(&mut record);
        match win::export(&record) {
            Err(QError::InvalidInput { field, .. }) => assert_eq!(field, format!("win.{part}")),
            other => panic!("{part}: {other:?}"),
        }
    };
    refused(&|w| w.num_wann = 0, "counts");
    refused(&|w| w.num_bands = Some(0), "counts");
    refused(&|w| w.mp_grid[2] = 0, "counts");
    refused(&|w| w.kpoints.clear(), "kpoints");
    refused(&|w| w.kpoints[0][1] = f64::NAN, "kpoints");
    refused(
        &|w| {
            w.unit_cell = Some(UnitCell {
                unit: LengthUnit::Bohr,
                vectors: [[1.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0], [0.0, 0.0, 1.0]],
            });
        },
        "unit_cell",
    );
    for symbol in ["", "H e", "end", "C!", "Begin"] {
        refused(
            &|w| {
                w.atoms = Some(Atoms {
                    coordinates: Coordinates::Fractional,
                    sites: vec![Site {
                        symbol: symbol.to_owned(),
                        position: [0.0; 3],
                    }],
                });
            },
            "atoms",
        );
    }
    for body in ["H:s", "H:s\nend projections\n", "H:s\r\n", "  Begin x\n"] {
        refused(&|w| w.projections = Some(body.to_owned()), "projections");
    }
    refused(
        &|w| {
            w.unread.push(Unread {
                line: 1,
                keyword: "spinors".into(),
                value: "true".into(),
                block: false,
            });
        },
        "unread",
    );
}

// ───────────────────────────── .eig ─────────────────────────────

#[test]
fn eigenvalues_land_at_their_k_point_and_band() {
    let record = read(eig::run, EIG);
    assert_eq!((record.num_kpts(), record.num_bands()), (2, 2));
    // `band k energy`: the second line is band 2 of k-point 1.
    assert_eq!(record.energies_ev[0][0].to_bits(), (-1.5_f64).to_bits());
    assert_eq!(record.energies_ev[0][1].to_bits(), 2.25_f64.to_bits());
    assert_eq!(record.energies_ev[1][0].to_bits(), (-0.5_f64).to_bits());
    // A Fortran `D` exponent is a number.
    assert_eq!(record.energies_ev[1][1].to_bits(), 1.0_f64.to_bits());
    // Blank lines carry nothing.
    let spaced = "\n1 1 -1.5\n\n2 1 2.25\n   \n1 2 -0.5\n2 2 1.0\n\n";
    assert_eq!(read(eig::run, spaced), record);
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_eigenvalue_files_are_refused_with_the_line() {
    let cases = [
        ("eig", "no eigenvalue", ""),
        ("eig", "no eigenvalue", "\n  \n"),
        ("eig:line 1", "expected `band k energy`", "1 1\n"),
        ("eig:line 1", "expected `band k energy`", "1 1 0.5 7\n"),
        (
            "eig:line 2",
            "\"nan\" is not a finite number",
            "1 1 0.5\n2 1 nan\n",
        ),
        (
            "eig:line 1",
            "\"1e999\" is not a finite number",
            "1 1 1e999\n",
        ),
        ("eig:line 1", "\"inf\" is not a finite number", "1 1 inf\n"),
        (
            "eig:line 1",
            "the band index \"-1\" is not a whole number",
            "-1 1 0.5\n",
        ),
        (
            "eig:line 1",
            "the band index \"1.0\" is not a whole number",
            "1.0 1 0.5\n",
        ),
        (
            "eig:line 1",
            "the k-point index \"k\" is not a whole number",
            "1 k 0.5\n",
        ),
        // Counting starts at one.
        (
            "eig:line 1",
            "expected band 1 of k-point 1, found band 0 of k-point 1",
            "0 1 0.5\n",
        ),
        (
            "eig:line 1",
            "expected band 1 of k-point 1, found band 1 of k-point 0",
            "1 0 0.5\n",
        ),
        (
            "eig:line 1",
            "expected band 1 of k-point 1, found band 2",
            "2 1 0.5\n",
        ),
        (
            "eig:line 1",
            "expected band 1 of k-point 1, found band 1 of k-point 2",
            "1 2 0.5\n",
        ),
        // A repeated line and a missing one are both out of sequence.
        (
            "eig:line 2",
            "expected band 2 of k-point 1 or band 1 of k-point 2, found band 1 of k-point 1",
            "1 1 0.5\n1 1 0.7\n",
        ),
        (
            "eig:line 2",
            "found band 3 of k-point 1",
            "1 1 0.5\n3 1 0.7\n",
        ),
        (
            "eig:line 3",
            "expected band 3 of k-point 1 or band 1 of k-point 2, found band 2 of k-point 2",
            "1 1 0.5\n2 1 0.5\n2 2 0.5\n",
        ),
        (
            "eig:line 4",
            "expected band 2 of k-point 2, found band 1 of k-point 2",
            "1 1 0.5\n2 1 0.5\n1 2 0.5\n1 2 0.5\n",
        ),
        (
            "eig:line 5",
            "expected band 1 of k-point 3, found band 1 of k-point 4",
            "1 1 0.5\n2 1 0.5\n1 2 0.5\n2 2 0.5\n1 4 0.5\n",
        ),
        // k-point fastest is the other order, and is not sorted into place.
        (
            "eig:line 3",
            "expected band 1 of k-point 3, found band 2 of k-point 1",
            "1 1 0.5\n1 2 0.5\n2 1 0.5\n2 2 0.5\n",
        ),
        // A third band where the first k-point had two.
        (
            "eig:line 5",
            "expected band 1 of k-point 3, found band 3 of k-point 2",
            "1 1 0.5\n2 1 0.5\n1 2 0.5\n2 2 0.5\n3 2 0.5\n",
        ),
        // Truncation inside a k-point.
        (
            "eig:line 3",
            "ends inside k-point 2: 1 of 2 bands",
            "1 1 0.5\n2 1 0.5\n1 2 0.5\n",
        ),
        (
            "eig:line 6",
            "ends inside k-point 2: 1 of 2 bands",
            "1 1 0.5\n2 1 0.5\n1 2 0.5\n\n\n\n",
        ),
        (
            "eig:line 5",
            "expected `band k energy`",
            "1 1 0.5\n\n\n2 1 0.25\nx\n",
        ),
    ];
    assert_refused(eig::run, &cases);
}

#[test]
fn eigenvalues_written_and_read_are_the_same_bits() {
    let mut rng = Rng::new(0x0065_6967);
    for round in 0..60 {
        let record = random_eig(&mut rng, 1 + round % 5, 1 + round % 7);
        let text = eig::export(&record).unwrap();
        let back = read(eig::run, &text);
        assert_eq!(eig_bits(&back), eig_bits(&record), "{text}");
        assert_eq!(back, record);
        assert_eq!(eig::export(&back).unwrap(), text);
    }
    let awkward = Eig {
        energies_ev: vec![AWKWARD.to_vec(), AWKWARD.iter().rev().copied().collect()],
    };
    let text = eig::export(&awkward).unwrap();
    assert_eq!(eig_bits(&read(eig::run, &text)), eig_bits(&awkward));
    // The layout: band, k-point, energy, bands fastest.
    let two = Eig {
        energies_ev: vec![vec![-1.5, 2.25], vec![-0.5, 1.0]],
    };
    assert_eq!(
        eig::export(&two).unwrap(),
        "    1     1  -1.5\n    2     1  2.25\n    1     2  -0.5\n    2     2  1.0\n"
    );
    assert_eq!(read(eig::run, EIG), two);

    for bad in [
        Eig {
            energies_ev: vec![],
        },
        Eig {
            energies_ev: vec![vec![]],
        },
        Eig {
            energies_ev: vec![vec![1.0, 2.0], vec![1.0]],
        },
        Eig {
            energies_ev: vec![vec![f64::NAN]],
        },
        Eig {
            energies_ev: vec![vec![f64::NEG_INFINITY]],
        },
    ] {
        assert!(matches!(
            eig::export(&bad),
            Err(QError::InvalidInput { field, .. }) if field == "eig.energies_ev"
        ));
    }
}

// ───────────────────────────── .mmn ─────────────────────────────

#[test]
fn overlaps_land_with_the_first_index_fastest() {
    let record = read(mmn::run, MMN);
    assert_eq!(
        record.comment,
        "written by hand: two bands, two k-points, two neighbours each"
    );
    assert_eq!((record.num_bands, record.num_kpts, record.nntot), (2, 2, 2));
    assert_eq!(record.blocks.len(), 4);
    // Block headers: k and its neighbour from zero, G as written.
    let pairs: Vec<(usize, usize, [i32; 3])> = record
        .blocks
        .iter()
        .map(|block| (block.k, block.neighbour, block.g))
        .collect();
    assert_eq!(
        pairs,
        [
            (0, 1, [0, 0, 0]),
            (0, 1, [-1, 0, 0]),
            (1, 0, [0, 0, 0]),
            (1, 0, [1, 0, 0]),
        ]
    );
    // The four lines of the first block are M11, M21, M12, M22: the second
    // line, 0.1 - 0.2i, is row 2 column 1, at overlap[1 * 2 + 0].
    let first = &record.blocks[0].overlap;
    assert_eq!(bit(first[0]), bit([0.9, 0.0]));
    assert_eq!(bit(first[2]), bit([0.1, -0.2]));
    assert_eq!(bit(first[1]), bit([-0.1, -0.2]));
    assert_eq!(bit(first[3]), bit([0.8, 0.1]));
    let last = &record.blocks[3].overlap;
    assert_eq!(bit(last[2]), bit([0.0, 0.25]));
    assert_eq!(bit(last[1]), bit([0.0, -0.25]));
    assert_eq!(bit(last[3]), bit([0.6, 0.3]));
    assert_eq!(record.of(1).count(), 2);
    assert_eq!(record.of(1).next().unwrap().g, [0, 0, 0]);

    // The fixture was typed to satisfy M(k,b)† = M(k+b,-b): each block of
    // k-point 1 is the adjoint of the block of k-point 2 with the opposite G.
    for (forward, backward) in [(0, 2), (1, 3)] {
        let (m, w) = (&record.blocks[forward], &record.blocks[backward]);
        assert_eq!((m.k, m.neighbour), (w.neighbour, w.k));
        assert_eq!(m.g.map(|g| -g), w.g);
        for row in 0..2 {
            for column in 0..2 {
                let [re, im] = m.overlap[row * 2 + column];
                // `0.0 - im` and not `-im`: the conjugate of a zero imaginary
                // part is the zero the file holds, not its negative.
                assert_eq!(bit(w.overlap[column * 2 + row]), bit([re, 0.0 - im]));
            }
        }
    }
}

const MMN_ONE_BAND: &str = "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n";

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_overlap_files_are_refused_with_the_line() {
    assert_eq!(read(mmn::run, MMN_ONE_BAND).blocks.len(), 2);
    let cases = [
        ("mmn", "the file is empty", ""),
        (
            "mmn:line 1",
            "ends here, where the line `num_bands num_kpts nntot` was expected",
            "c\n",
        ),
        (
            "mmn:line 3",
            "ends here, where the line `num_bands num_kpts nntot`",
            "c\n\n\n",
        ),
        (
            "mmn:line 2",
            "expected `num_bands num_kpts nntot`",
            "c\n1 2\n",
        ),
        (
            "mmn:line 2",
            "expected `num_bands num_kpts nntot`",
            "c\n1 2 1 1\n",
        ),
        (
            "mmn:line 2",
            "num_bands = \"0\" is not a positive integer",
            "c\n0 2 1\n",
        ),
        (
            "mmn:line 2",
            "num_kpts = \"2.0\" is not a positive integer",
            "c\n1 2.0 1\n",
        ),
        (
            "mmn:line 2",
            "nntot = \"-1\" is not a positive integer",
            "c\n1 2 -1\n",
        ),
        (
            "mmn:line 2",
            "num_bands = \"99999999999999999999\"",
            "c\n99999999999999999999 1 1\n",
        ),
        // Counts that multiply past the address space, before anything is
        // allocated: num_bands squared, and num_kpts times nntot.
        (
            "mmn:line 2",
            "num_bands = 4294967296, num_kpts = 1, nntot = 1 overflow",
            "c\n4294967296 1 1\n1 1 0 0 0\n0 0\n",
        ),
        (
            "mmn:line 2",
            "overflow",
            "c\n1 9223372036854775807 3\n1 1 0 0 0\n0 0\n",
        ),
        // A header the text is too short to honour: refused at the last line,
        // again before anything is allocated.
        (
            "mmn:line 6",
            "4 line(s) after its header, which promises at least 8: 4 blocks of one line and 1 elements",
            "c\n1 2 2\n1 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 4",
            "which promises at least 12000012000",
            "c\n1000 1000 12\n1 2 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 5",
            "3 line(s) after its header, which promises at least 4",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n",
        ),
        (
            "mmn:line 7",
            "a line after the last of the 2 blocks",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n0.5 0.0\n",
        ),
        (
            "mmn:line 3",
            "expected `k k+b G1 G2 G3`",
            "c\n1 2 1\n1 2 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 5",
            "expected `k k+b G1 G2 G3`",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n0.5 0.0\n2 1 0 0 0\n",
        ),
        (
            "mmn:line 3",
            "the k-point \"3\" is not in 1..=2",
            "c\n1 2 1\n3 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 3",
            "the k-point \"0\" is not in 1..=2",
            "c\n1 2 1\n0 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 5",
            "the k-point of k+b \"0\" is not in 1..=2",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n2 0 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 3",
            "G1 \"0.5\" is not an integer",
            "c\n1 2 1\n1 2 0.5 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 3",
            "G3 \"2147483648\" is not an integer",
            "c\n1 2 1\n1 2 0 0 2147483648\n0.5 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        // The first k-point twice and the second never.
        (
            "mmn:line 5",
            "k-point 1 already has its nntot = 1 blocks",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n1 2 1 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 5",
            "k-point 1 with neighbour 1 and G = 1 0 0 is given twice",
            "c\n1 1 2\n1 1 1 0 0\n0.5 0\n1 1 1 0 0\n0.5 0\n",
        ),
        (
            "mmn:line 4",
            "expected `Re Im`",
            "c\n1 2 1\n1 2 0 0 0\n0.5\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 4",
            "expected `Re Im`",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
        (
            "mmn:line 6",
            "\"inf\" is not a finite number",
            "c\n1 2 1\n1 2 0 0 0\n0.5 0.0\n2 1 0 0 0\n0.5 inf\n",
        ),
        (
            "mmn:line 4",
            "\"NaN\" is not a finite number",
            "c\n1 2 1\n1 2 0 0 0\nNaN 0.0\n2 1 0 0 0\n0.5 0.0\n",
        ),
    ];
    assert_refused(mmn::run, &cases);
}

#[test]
fn overlaps_written_and_read_are_the_same_bits() {
    let mut rng = Rng::new(0x006d_6d6e);
    for round in 0..60 {
        let record = random_mmn(&mut rng, 1 + round % 4, 1 + round % 3, 1 + round % 5);
        let text = mmn::export(&record).unwrap();
        let back = read(mmn::run, &text);
        assert_eq!(mmn_bits(&back), mmn_bits(&record), "{text}");
        assert_eq!(back, record);
        assert_eq!(mmn::export(&back).unwrap(), text);
    }
    let awkward = Mmn {
        comment: String::new(),
        num_bands: 2,
        num_kpts: 1,
        nntot: 3,
        blocks: (0..3_usize)
            .map(|b| Block {
                k: 0,
                neighbour: 0,
                g: [i32::MIN, i32::MAX, i32::try_from(b).unwrap()],
                overlap: (0..4)
                    .map(|at| [AWKWARD[4 * b + at], AWKWARD[11 - 4 * b - at]])
                    .collect(),
            })
            .collect(),
    };
    let text = mmn::export(&awkward).unwrap();
    let back = read(mmn::run, &text);
    assert_eq!(mmn_bits(&back), mmn_bits(&awkward), "{text}");
    assert_eq!(back, awkward);
    // The fixture is a fixed point of read, write, read.
    let fixture = read(mmn::run, MMN);
    let text = mmn::export(&fixture).unwrap();
    assert_eq!(read(mmn::run, &text), fixture);
    assert_eq!(text.lines().count(), MMN.lines().count());
}

#[test]
fn the_overlap_writer_refuses_a_record_that_disagrees_with_itself() {
    let mut rng = Rng::new(5);
    let good = random_mmn(&mut rng, 2, 2, 2);
    assert!(mmn::export(&good).is_ok());
    let refused = |change: &dyn Fn(&mut Mmn), part: &str| {
        let mut record = good.clone();
        change(&mut record);
        match mmn::export(&record) {
            Err(QError::InvalidInput { field, .. }) => assert_eq!(field, format!("mmn.{part}")),
            other => panic!("{part}: {other:?}"),
        }
    };
    refused(&|m| m.num_bands = 0, "counts");
    refused(&|m| m.num_kpts = usize::MAX, "counts");
    refused(&|m| m.nntot = 3, "blocks");
    refused(
        &|m| {
            m.blocks.pop();
        },
        "blocks",
    );
    refused(&|m| m.blocks[0].k = 2, "blocks");
    refused(&|m| m.blocks[0].neighbour = 2, "blocks");
    refused(&|m| m.blocks[0].k = 1 - m.blocks[0].k, "blocks");
    refused(&|m| m.blocks[1] = m.blocks[0].clone(), "blocks");
    refused(
        &|m| {
            m.blocks[3].overlap.pop();
        },
        "overlap",
    );
    refused(&|m| m.blocks[3].overlap[0][1] = f64::NAN, "overlap");
    refused(&|m| m.comment = "two\nlines".into(), "comment");
    refused(&|m| m.comment = "carriage\r".into(), "comment");
}

// ───────────────────────────── .amn ─────────────────────────────

#[test]
fn projections_land_at_band_row_and_trial_column() {
    let record = read(amn::run, AMN);
    assert_eq!(
        record.comment,
        "written by hand: two bands, two k-points, two trial functions"
    );
    assert_eq!(
        (record.num_bands, record.num_kpts, record.num_wann),
        (2, 2, 2)
    );
    // `m n k Re Im`: the line `2 1 1 0.5 -0.125` is band 2, trial function 1
    // at k-point 1, at projections[0][1 * 2 + 0].
    let first = &record.projections[0];
    assert_eq!(bit(first[0]), bit([0.75, 0.0]));
    assert_eq!(bit(first[2]), bit([0.5, -0.125]));
    assert_eq!(bit(first[1]), bit([-0.5, 0.125]));
    assert_eq!(bit(first[3]), bit([0.875, 0.0]));
    let second = &record.projections[1];
    assert_eq!(bit(second[0]), bit([0.625, 0.25]));
    assert_eq!(bit(second[2]), bit([0.0, 0.1]));
    assert_eq!(bit(second[1]), bit([0.0, -0.1]));
    assert_eq!(bit(second[3]), bit([0.5, 0.5]));
}

#[test]
fn projections_are_placed_by_their_indices_in_any_order_of_lines() {
    let record = read(amn::run, AMN);
    let mut lines: Vec<&str> = AMN.lines().collect();
    let body = lines.split_off(2);
    let mut rng = Rng::new(0x0061_6d6e);
    for _ in 0..20 {
        let mut shuffled = body.clone();
        shuffle(&mut rng, &mut shuffled);
        let text = format!("{}\n{}\n\n{}\n", lines[0], lines[1], shuffled.join("\n\n"));
        assert_eq!(read(amn::run, &text), record, "{text}");
    }
    // A rectangular case, three bands on two trial functions: rows are
    // bands. A(3,2) = 32 + 0.5i is at projections[0][2 * 2 + 1].
    let text =
        "c\n3 1 2\n1 1 1 11 0\n2 1 1 21 0\n3 1 1 31 0\n1 2 1 12 0\n2 2 1 22 0\n3 2 1 32 0.5\n";
    let rectangular = read(amn::run, text);
    let reals: Vec<f64> = rectangular.projections[0].iter().map(|v| v[0]).collect();
    assert_eq!(reals, [11.0, 12.0, 21.0, 22.0, 31.0, 32.0]);
    assert_eq!(bit(rectangular.projections[0][5]), bit([32.0, 0.5]));
    assert_eq!(
        read(amn::run, &amn::export(&rectangular).unwrap()),
        rectangular
    );
}

const AMN_ONE_BAND: &str = "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 2 0.25 0.0\n";

#[test]
fn malformed_projection_files_are_refused_with_the_line() {
    assert_eq!(read(amn::run, AMN_ONE_BAND).projections.len(), 2);
    let cases = [
        ("amn", "the file is empty", ""),
        (
            "amn:line 1",
            "ends here, where the line `num_bands num_kpts num_wann` was expected",
            "c\n",
        ),
        (
            "amn:line 2",
            "expected `num_bands num_kpts num_wann`",
            "c\n1 2\n",
        ),
        (
            "amn:line 2",
            "num_bands = \"0\" is not a positive integer",
            "c\n0 2 1\n",
        ),
        (
            "amn:line 2",
            "num_kpts = \"two\" is not a positive integer",
            "c\n1 two 1\n",
        ),
        (
            "amn:line 2",
            "num_wann = \"-1\" is not a positive integer",
            "c\n1 2 -1\n",
        ),
        (
            "amn:line 2",
            "num_bands = 4294967296, num_kpts = 1, num_wann = 4294967296 overflow",
            "c\n4294967296 1 4294967296\n1 1 1 0 0\n",
        ),
        (
            "amn:line 2",
            "overflow",
            "c\n3 9223372036854775807 1\n1 1 1 0 0\n",
        ),
        (
            "amn:line 3",
            "1 line(s) after its header, which promises at least 2",
            "c\n1 2 1\n1 1 1 0.5 0.0\n",
        ),
        (
            "amn:line 3",
            "which promises at least 1000000000000000",
            "c\n100000 100000 100000\n1 1 1 0 0\n",
        ),
        (
            "amn:line 5",
            "a line after the last of the 2",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 2 0.25 0.0\n1 1 2 0.25 0.0\n",
        ),
        // The first element twice, which leaves the second missing.
        (
            "amn:line 4",
            "A(1,1) at k-point 1 is given twice",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 1 0.25 0.0\n",
        ),
        (
            "amn:line 3",
            "the band index \"2\" is not in 1..=1",
            "c\n1 2 1\n2 1 1 0.5 0.0\n1 1 2 0.25 0.0\n",
        ),
        (
            "amn:line 3",
            "the band index \"0\" is not in 1..=1",
            "c\n1 2 1\n0 1 1 0.5 0.0\n1 1 2 0.25 0.0\n",
        ),
        (
            "amn:line 4",
            "the projection index \"2\" is not in 1..=1",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 2 2 0.25 0.0\n",
        ),
        (
            "amn:line 4",
            "the k-point \"3\" is not in 1..=2",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 3 0.25 0.0\n",
        ),
        (
            "amn:line 3",
            "expected `m n k Re Im`",
            "c\n1 2 1\n1 1 1 0.5\n1 1 2 0.25 0.0\n",
        ),
        (
            "amn:line 4",
            "expected `m n k Re Im`",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 2 0.25 0.0 0.0\n",
        ),
        (
            "amn:line 3",
            "\"nan\" is not a finite number",
            "c\n1 2 1\n1 1 1 nan 0.0\n1 1 2 0.25 0.0\n",
        ),
        (
            "amn:line 4",
            "\"1e999\" is not a finite number",
            "c\n1 2 1\n1 1 1 0.5 0.0\n1 1 2 0.25 1e999\n",
        ),
    ];
    assert_refused(amn::run, &cases);
}

#[test]
fn projections_written_and_read_are_the_same_bits() {
    let mut rng = Rng::new(0x0041_6d6e);
    for round in 0..60 {
        let record = random_amn(&mut rng, 1 + round % 5, 1 + round % 4, 1 + round % 3);
        let text = amn::export(&record).unwrap();
        let back = read(amn::run, &text);
        assert_eq!(amn_bits(&back), amn_bits(&record), "{text}");
        assert_eq!(back, record);
        assert_eq!(amn::export(&back).unwrap(), text);
    }
    let awkward = Amn {
        comment: "  spaces kept  ".into(),
        num_bands: 3,
        num_kpts: 2,
        num_wann: 2,
        projections: (0..2)
            .map(|k| {
                (0..6)
                    .map(|at| [AWKWARD[6 * k + at], AWKWARD[11 - 6 * k - at]])
                    .collect()
            })
            .collect(),
    };
    let text = amn::export(&awkward).unwrap();
    let back = read(amn::run, &text);
    assert_eq!(amn_bits(&back), amn_bits(&awkward), "{text}");
    assert_eq!(back, awkward);
    let fixture = read(amn::run, AMN);
    assert_eq!(read(amn::run, &amn::export(&fixture).unwrap()), fixture);

    let refused = |change: &dyn Fn(&mut Amn), part: &str| {
        let mut record = fixture.clone();
        change(&mut record);
        match amn::export(&record) {
            Err(QError::InvalidInput { field, .. }) => assert_eq!(field, format!("amn.{part}")),
            other => panic!("{part}: {other:?}"),
        }
    };
    refused(&|a| a.num_wann = 0, "counts");
    refused(&|a| a.num_bands = usize::MAX, "counts");
    refused(&|a| a.num_kpts = 3, "projections");
    refused(&|a| a.num_wann = 3, "projections");
    refused(
        &|a| {
            a.projections[1].pop();
        },
        "projections",
    );
    refused(&|a| a.projections[0][0][0] = f64::INFINITY, "projections");
    refused(&|a| a.comment = "a\nb".into(), "comment");
}

// ───────────────────────────── _hr.dat ─────────────────────────────

#[test]
fn hoppings_land_at_their_lattice_vector_row_and_column() {
    let record = read(hr::run, HR);
    assert_eq!(
        record.comment,
        "written by hand: two Wannier functions, three lattice vectors"
    );
    assert_eq!(record.num_wann, 2);
    assert_eq!(record.vectors, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]);
    assert_eq!(record.degeneracy, [2, 1, 2]);
    // `R1 R2 R3 m n Re Im`: the line `-1 0 0 2 1 0.125 -0.5` is row 2,
    // column 1 of H(R = -1), at hoppings_ev[0][1 * 2 + 0].
    let left = &record.hoppings_ev[0];
    assert_eq!(bit(left[0]), bit([-0.25, 0.0]));
    assert_eq!(bit(left[2]), bit([0.125, -0.5]));
    assert_eq!(bit(left[1]), bit([0.0625, 0.0]));
    assert_eq!(bit(left[3]), bit([0.3, 0.0]));
    let home = &record.hoppings_ev[1];
    assert_eq!(bit(home[2]), bit([0.2, 0.1]));
    assert_eq!(bit(home[1]), bit([0.2, -0.1]));
    assert_eq!(bit(home[3]), bit([1.5, 0.0]));
    let right = &record.hoppings_ev[2];
    assert_eq!(bit(right[2]), bit([0.0625, 0.0]));
    assert_eq!(bit(right[1]), bit([0.125, 0.5]));

    // The fixture was typed Hermitian, H(-R) = H(R)†, so the Bloch sum
    // H(k) = Σ_R exp(i k·R) H(R) / degeneracy(R) is Hermitian at every k. At
    // k = 0 the sum is of the matrices over their degeneracies; by hand,
    // H11 = -0.125 - 1.0 - 0.125 and H21 = 0.0625 + 0.2 + 0.03125 with
    // imaginary part -0.25 + 0.1.
    let mut sum = [[0.0_f64; 2]; 4];
    for (matrix, degeneracy) in record.hoppings_ev.iter().zip(&record.degeneracy) {
        for (total, [re, im]) in sum.iter_mut().zip(matrix) {
            total[0] += re / f64::from(*degeneracy);
            total[1] += im / f64::from(*degeneracy);
        }
    }
    assert!((sum[0][0] - (-1.25)).abs() < 1e-15 && sum[0][1].abs() < 1e-15);
    assert!((sum[2][0] - 0.29375).abs() < 1e-15 && (sum[2][1] - (-0.15)).abs() < 1e-15);
    assert!((sum[1][0] - sum[2][0]).abs() < 1e-15 && (sum[1][1] + sum[2][1]).abs() < 1e-15);
}

const HR_ONE: &str = "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n";
const HR_TWO: &str = "c\n2\n1\n1\n0 0 0 1 1 1 0\n0 0 0 2 1 2 0\n0 0 0 1 2 3 0\n0 0 0 2 2 4 0\n";

#[test]
fn the_degeneracy_list_is_delimited_by_its_count() {
    let record = read(hr::run, HR_ONE);
    assert_eq!(record.degeneracy, [1, 2]);
    // The same list one to a line reads the same: the count delimits it.
    let split = "c\n1\n2\n1\n2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n";
    assert_eq!(read(hr::run, split), record);
    // Lines inside a run may come in any order: each names its m and n.
    let reordered = "c\n2\n1\n1\n0 0 0 2 2 4 0\n0 0 0 1 2 3 0\n0 0 0 1 1 1 0\n0 0 0 2 1 2 0\n";
    let two = read(hr::run, HR_TWO);
    assert_eq!(read(hr::run, reordered), two);
    let reals: Vec<f64> = two.hoppings_ev[0].iter().map(|v| v[0]).collect();
    assert_eq!(reals, [1.0, 3.0, 2.0, 4.0]);
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_hamiltonian_files_are_refused_with_the_line() {
    let cases = [
        ("hr", "the file is empty", ""),
        (
            "hr:line 1",
            "ends here, where the line holding num_wann was expected",
            "c\n",
        ),
        (
            "hr:line 2",
            "ends here, where the line holding nrpts was expected",
            "c\n1\n",
        ),
        ("hr:line 2", "expected `num_wann`", "c\n1 1\n2\n"),
        (
            "hr:line 2",
            "num_wann = \"0\" is not a positive integer",
            "c\n0\n2\n",
        ),
        (
            "hr:line 3",
            "nrpts = \"0\" is not a positive integer",
            "c\n1\n0\n",
        ),
        (
            "hr:line 3",
            "nrpts = \"2.5\" is not a positive integer",
            "c\n1\n2.5\n",
        ),
        (
            "hr:line 3",
            "num_wann = 4294967296, nrpts = 1 overflow",
            "c\n4294967296\n1\n1\n0 0 0 1 1 0.5 0.0\n",
        ),
        (
            "hr:line 3",
            "overflow",
            "c\n3\n9223372036854775807\n1\n0 0 0 1 1 0.5 0.0\n",
        ),
        // Too short for its header: refused at the last line before anything
        // is allocated.
        (
            "hr:line 5",
            "2 line(s) after its header, which promises at least 3",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n",
        ),
        (
            "hr:line 5",
            "which promises at least 4000000001",
            "c\n2000\n1000\n1 2\n0 0 0 1 1 0.5 0.0\n",
        ),
        (
            "hr:line 4",
            "\"0\" is not a degeneracy, a positive integer; 1 of the 2 have been read",
            "c\n1\n2\n1 0\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 4",
            "\"x\" is not a degeneracy",
            "c\n1\n2\nx 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 4",
            "\"-1\" is not a degeneracy",
            "c\n1\n2\n1 -1\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 4",
            "runs past nrpts = 2 on this line",
            "c\n1\n2\n1 2 3\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        // A list one short: the first matrix line is read as degeneracies.
        (
            "hr:line 5",
            "\"0\" is not a degeneracy, a positive integer; 1 of the 2 have been read",
            "c\n1\n2\n1\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 5",
            "expected `R1 R2 R3 m n Re Im`",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 6",
            "expected `R1 R2 R3 m n Re Im`",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0 0.0\n",
        ),
        (
            "hr:line 5",
            "R1 \"0.0\" is not an integer",
            "c\n1\n2\n1 2\n0.0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 5",
            "the index m \"2\" is not in 1..=1",
            "c\n1\n2\n1 2\n0 0 0 2 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 6",
            "the index n \"0\" is not in 1..=1",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 0 0.25 0.0\n",
        ),
        (
            "hr:line 6",
            "\"-inf\" is not a finite number",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 -inf 0.0\n",
        ),
        // The same lattice vector in two runs.
        (
            "hr:line 6",
            "R = 0 0 0 opens a second run of lines",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n0 0 0 1 1 0.25 0.0\n",
        ),
        (
            "hr:line 7",
            "a line after the last of the 2 lattice vectors",
            "c\n1\n2\n1 2\n0 0 0 1 1 0.5 0.0\n1 0 0 1 1 0.25 0.0\n2 0 0 1 1 0.5 0.0\n",
        ),
        // Two Wannier functions: an element twice, which leaves one missing,
        // and a lattice vector that changes inside its run.
        (
            "hr:line 7",
            "H(2,1) at R = 0 0 0 is given twice",
            "c\n2\n1\n1\n0 0 0 1 1 1 0\n0 0 0 2 1 2 0\n0 0 0 2 1 3 0\n0 0 0 2 2 4 0\n",
        ),
        (
            "hr:line 6",
            "R = 1 0 0 interrupts the run of R = 0 0 0, which has 1 of its 4 elements",
            "c\n2\n1\n1\n0 0 0 1 1 1 0\n1 0 0 2 1 2 0\n0 0 0 1 2 3 0\n0 0 0 2 2 4 0\n",
        ),
        (
            "hr:line 7",
            "4 line(s) after its header, which promises at least 5",
            "c\n2\n1\n1\n0 0 0 1 1 1 0\n0 0 0 2 1 2 0\n0 0 0 1 2 3 0\n",
        ),
    ];
    assert_refused(hr::run, &cases);
}

#[test]
fn hoppings_written_and_read_are_the_same_bits() {
    let mut rng = Rng::new(0x0068_725f);
    for round in 0..60 {
        // Up to 37 lattice vectors, so the degeneracy list runs to a second
        // and a third line.
        let record = random_hr(&mut rng, 1 + round % 3, 1 + (round * 5) % 37);
        let text = hr::export(&record).unwrap();
        let back = read(hr::run, &text);
        assert_eq!(hr_bits(&back), hr_bits(&record), "{text}");
        assert_eq!(back, record);
        assert_eq!(hr::export(&back).unwrap(), text);
        let list_lines = record.vectors.len().div_ceil(DEGENERACIES_PER_LINE);
        let matrix_lines = record.vectors.len() * record.num_wann * record.num_wann;
        assert_eq!(text.lines().count(), 3 + list_lines + matrix_lines);
    }
    let awkward = Hr {
        comment: String::new(),
        num_wann: 2,
        vectors: vec![[i32::MIN, 0, i32::MAX], [0, 0, 0], [1, -1, 1]],
        degeneracy: vec![1, u32::MAX, 7],
        hoppings_ev: (0..3)
            .map(|r| {
                (0..4)
                    .map(|at| [AWKWARD[4 * r + at], AWKWARD[11 - 4 * r - at]])
                    .collect()
            })
            .collect(),
    };
    let text = hr::export(&awkward).unwrap();
    let back = read(hr::run, &text);
    assert_eq!(hr_bits(&back), hr_bits(&awkward), "{text}");
    assert_eq!(back, awkward);
    let fixture = read(hr::run, HR);
    let text = hr::export(&fixture).unwrap();
    assert_eq!(read(hr::run, &text), fixture);
    assert_eq!(text.lines().count(), HR.lines().count());

    let refused = |change: &dyn Fn(&mut Hr), part: &str| {
        let mut record = fixture.clone();
        change(&mut record);
        match hr::export(&record) {
            Err(QError::InvalidInput { field, .. }) => assert_eq!(field, format!("hr.{part}")),
            other => panic!("{part}: {other:?}"),
        }
    };
    refused(&|h| h.num_wann = 0, "counts");
    refused(&|h| h.num_wann = usize::MAX, "counts");
    refused(
        &|h| {
            h.vectors.clear();
            h.degeneracy.clear();
            h.hoppings_ev.clear();
        },
        "counts",
    );
    refused(
        &|h| {
            h.degeneracy.pop();
        },
        "vectors",
    );
    refused(
        &|h| {
            h.hoppings_ev.pop();
        },
        "vectors",
    );
    refused(&|h| h.vectors[2] = h.vectors[0], "vectors");
    refused(&|h| h.degeneracy[1] = 0, "degeneracy");
    refused(&|h| h.num_wann = 3, "hoppings_ev");
    refused(&|h| h.hoppings_ev[1][3][1] = f64::NAN, "hoppings_ev");
    refused(&|h| h.comment = "x\ny".into(), "comment");
}

// ───────────────────────────── the set ─────────────────────────────

#[test]
fn the_fixtures_are_one_calculation_and_a_foreign_file_is_noticed() {
    let master = read(win::run, WIN);
    let energies = read(eig::run, EIG);
    let overlaps = read(mmn::run, MMN);
    let projections = read(amn::run, AMN);
    let hamiltonian = read(hr::run, HR);
    consistent(
        &master,
        Some(&energies),
        Some(&overlaps),
        Some(&projections),
        Some(&hamiltonian),
    )
    .unwrap();
    consistent(&master, None, None, None, None).unwrap();

    let refusal = |result: Result<()>| match result {
        Err(QError::InvalidInput { field, message }) => {
            assert_eq!(field, "wannier90.set");
            message
        }
        other => panic!("{other:?}"),
    };
    let mut wide = overlaps.clone();
    wide.num_bands = 3;
    assert_eq!(
        refusal(consistent(&master, None, Some(&wide), None, None)),
        "num_bands is 3 in .mmn and 2 in .win"
    );
    let mut long = projections.clone();
    long.num_kpts = 8;
    assert_eq!(
        refusal(consistent(&master, None, None, Some(&long), None)),
        "the k-point count is 8 in .amn and 2 in .win"
    );
    let mut more = hamiltonian.clone();
    more.num_wann = 5;
    assert_eq!(
        refusal(consistent(&master, None, None, None, Some(&more))),
        "num_wann is 5 in _hr.dat and 2 in .win"
    );
    let one = Eig {
        energies_ev: vec![vec![0.0, 1.0]],
    };
    assert_eq!(
        refusal(consistent(&master, Some(&one), None, None, None)),
        "the k-point count is 1 in .eig and 2 in .win"
    );
    // Without num_bands the guide's default is num_wann.
    let mut defaulted = master.clone();
    defaulted.num_bands = None;
    defaulted.num_wann = 3;
    assert_eq!(
        refusal(consistent(&defaulted, None, Some(&overlaps), None, None)),
        "num_bands is 2 in .mmn and 3 in .win"
    );
}

// ───────────────────────────── contexts ─────────────────────────────

#[test]
fn every_reader_stops_when_cancelled() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(matches!(win::run(&ctx, WIN), Err(QError::Cancelled { .. })));
    assert!(matches!(eig::run(&ctx, EIG), Err(QError::Cancelled { .. })));
    assert!(matches!(mmn::run(&ctx, MMN), Err(QError::Cancelled { .. })));
    assert!(matches!(amn::run(&ctx, AMN), Err(QError::Cancelled { .. })));
    assert!(matches!(hr::run(&ctx, HR), Err(QError::Cancelled { .. })));
}

#[test]
fn every_reader_is_admitted_against_the_memory_budget() {
    let starved = |bytes: u64| Ctx::new().with_memory_limit(bytes);
    let exceeded = |error: QError| matches!(error, QError::MemoryExceeded { .. });

    // The matrix files are sized from their headers. The .mmn fixture is
    // four blocks of four elements: 4 * (4 * 16 + 64) = 512 bytes.
    assert!(exceeded(mmn::run(&starved(511), MMN).unwrap_err()));
    assert!(mmn::run(&starved(512), MMN).is_ok());
    // The .amn fixture is two k-points of four elements: 2 * (4 * 16 + 24).
    assert!(exceeded(amn::run(&starved(175), AMN).unwrap_err()));
    assert!(amn::run(&starved(176), AMN).is_ok());
    // The _hr.dat fixture is three vectors of four elements: 3 * (4 * 16 + 40).
    assert!(exceeded(hr::run(&starved(311), HR).unwrap_err()));
    assert!(hr::run(&starved(312), HR).is_ok());

    // A larger file against a budget below what its header asks for: 12
    // k-points, 8 neighbours, 6 bands need 96 * (36 * 16 + 64) = 61440 bytes.
    let mut rng = Rng::new(9);
    let large = mmn::export(&random_mmn(&mut rng, 6, 12, 8)).unwrap();
    assert!(exceeded(mmn::run(&starved(61_439), &large).unwrap_err()));
    assert!(mmn::run(&starved(61_440), &large).is_ok());

    // The two files without a header are admitted by the length of the text:
    // sixteen bytes a byte for .eig, forty-eight for .win.
    let eig_bytes = u64::try_from(EIG.len()).unwrap() * 16;
    assert!(exceeded(
        eig::run(&starved(eig_bytes - 1), EIG).unwrap_err()
    ));
    assert!(eig::run(&starved(eig_bytes), EIG).is_ok());
    let win_bytes = u64::try_from(WIN.len()).unwrap() * 48;
    assert!(exceeded(
        win::run(&starved(win_bytes - 1), WIN).unwrap_err()
    ));
    assert!(win::run(&starved(win_bytes), WIN).is_ok());
}

#[test]
fn a_header_larger_than_its_text_is_refused_before_it_is_believed() {
    // Each header asks for petabytes; each is refused for the text being too
    // short, with an unlimited budget, without allocating what it asks for.
    let ctx = Ctx::new();
    let overlaps = "c\n3000 3000 3000\n1 1 0 0 0\n0 0\n";
    let projections = "c\n3000000 3000 3000000\n1 1 1 0 0\n";
    let hamiltonian = "c\n3000000\n3000\n1\n0 0 0 1 1 0 0\n";
    for error in [
        mmn::run(&ctx, overlaps).unwrap_err(),
        amn::run(&ctx, projections).unwrap_err(),
        hr::run(&ctx, hamiltonian).unwrap_err(),
    ] {
        assert!(message(error).contains("which promises at least"));
    }
}

// ───────────────────────────── mutation ─────────────────────────────

const NUMBERS: [&str; 14] = [
    "\n",
    " ",
    "-",
    ".",
    "0",
    "1",
    "2",
    "3",
    "1e400",
    "NaN",
    "inf",
    "D+00",
    "99999999999999999999",
    "4294967296",
];

/// Mutate each seed in turn `rounds` times and hand the result to `each`,
/// which says whether it was accepted. Returns `(accepted, refused)`.
fn mutations(
    seed: u64,
    rounds: usize,
    seeds: &[String],
    dictionary: &[&str],
    mut each: impl FnMut(&str) -> bool,
) -> (usize, usize) {
    let mut rng = Rng::new(seed);
    let mut accepted = 0;
    for round in 0..rounds {
        let mutated = mutate(&mut rng, &seeds[round % seeds.len()], dictionary);
        if each(&mutated) {
            accepted += 1;
        }
    }
    (accepted, rounds - accepted)
}

#[test]
fn mutated_master_inputs_return_and_never_panic() {
    let mut dictionary = NUMBERS.to_vec();
    dictionary.extend([
        "begin ",
        "end ",
        "begin kpoints\n",
        "end kpoints\n",
        "begin projections\n",
        "end projections\n",
        "begin atoms_cart\n",
        "unit_cell_cart",
        "num_wann = 3\n",
        "num_bands",
        "mp_grid",
        "bohr\n",
        "ang\n",
        "=",
        ":",
        "!",
        "#",
        "\r",
        "spinors = true\n",
    ]);
    let mut rng = Rng::new(0x77);
    let seeds = [
        WIN.to_owned(),
        win::export(&random_win(&mut rng)).unwrap(),
        win::export(&random_win(&mut rng)).unwrap(),
    ];
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (accepted, refused) = mutations(0x3317, 4000, &seeds, &dictionary, |text| {
        let Ok(record) = win::run(&ctx, text) else {
            return false;
        };
        assert!(record.num_wann >= 1 && !record.kpoints.is_empty());
        assert!(
            win_bits(&record)
                .iter()
                .all(|b| f64::from_bits(*b).is_finite())
        );
        // The writer refuses two records by design: one that stands for
        // more than is written, and verbatim text that would lose a trailing
        // carriage return.
        if let Ok(written) = win::export(&record) {
            let back = read(win::run, &written);
            assert_eq!(back, record, "{text}");
            assert_eq!(win_bits(&back), win_bits(&record));
        } else {
            let lossy = record
                .projections
                .iter()
                .flat_map(|body| body.split_terminator('\n'))
                .any(|line| line.ends_with('\r'));
            assert!(!record.unread.is_empty() || lossy, "{text}");
        }
        true
    });
    assert!(
        accepted > 100 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}

#[test]
fn mutated_eigenvalue_files_return_and_never_panic() {
    let mut rng = Rng::new(0x78);
    let seeds = [
        EIG.to_owned(),
        eig::export(&random_eig(&mut rng, 3, 4)).unwrap(),
        eig::export(&random_eig(&mut rng, 6, 1)).unwrap(),
    ];
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (accepted, refused) = mutations(0x3318, 4000, &seeds, &NUMBERS, |text| {
        let Ok(record) = eig::run(&ctx, text) else {
            return false;
        };
        let bands = record.num_bands();
        assert!(bands >= 1 && record.energies_ev.iter().all(|row| row.len() == bands));
        let written = eig::export(&record).unwrap();
        assert_eq!(eig_bits(&read(eig::run, &written)), eig_bits(&record));
        true
    });
    assert!(
        accepted > 100 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}

#[test]
fn mutated_overlap_files_return_and_never_panic() {
    let mut rng = Rng::new(0x79);
    let seeds = [
        MMN.to_owned(),
        mmn::export(&random_mmn(&mut rng, 2, 3, 2)).unwrap(),
        mmn::export(&random_mmn(&mut rng, 1, 2, 4)).unwrap(),
    ];
    let mut dictionary = NUMBERS.to_vec();
    dictionary.extend([
        "1 1 1\n",
        "2 2 2\n",
        "1 2 0 0 0\n",
        "0.5 0.0\n",
        "3000 3000 3000\n",
    ]);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (accepted, refused) = mutations(0x3319, 4000, &seeds, &dictionary, |text| {
        let Ok(record) = mmn::run(&ctx, text) else {
            return false;
        };
        assert_eq!(record.blocks.len(), record.num_kpts * record.nntot);
        for k in 0..record.num_kpts {
            assert_eq!(record.of(k).count(), record.nntot);
        }
        match mmn::export(&record) {
            Ok(written) => {
                let back = read(mmn::run, &written);
                assert_eq!(back, record, "{text}");
                assert_eq!(mmn_bits(&back), mmn_bits(&record));
            }
            Err(_) => assert!(record.comment.ends_with('\r'), "{text}"),
        }
        true
    });
    assert!(
        accepted > 100 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}

#[test]
fn mutated_projection_files_return_and_never_panic() {
    let mut rng = Rng::new(0x7a);
    let seeds = [
        AMN.to_owned(),
        amn::export(&random_amn(&mut rng, 3, 2, 2)).unwrap(),
        amn::export(&random_amn(&mut rng, 1, 5, 1)).unwrap(),
    ];
    let mut dictionary = NUMBERS.to_vec();
    dictionary.extend(["1 1 1 0.5 0.0\n", "2 2 2\n", "3000000 3000 3000000\n"]);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (accepted, refused) = mutations(0x331a, 4000, &seeds, &dictionary, |text| {
        let Ok(record) = amn::run(&ctx, text) else {
            return false;
        };
        assert_eq!(record.projections.len(), record.num_kpts);
        let elements = record.num_bands * record.num_wann;
        assert!(record.projections.iter().all(|m| m.len() == elements));
        match amn::export(&record) {
            Ok(written) => {
                let back = read(amn::run, &written);
                assert_eq!(back, record, "{text}");
                assert_eq!(amn_bits(&back), amn_bits(&record));
            }
            Err(_) => assert!(record.comment.ends_with('\r'), "{text}"),
        }
        true
    });
    assert!(
        accepted > 100 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}

#[test]
fn mutated_hamiltonian_files_return_and_never_panic() {
    let mut rng = Rng::new(0x7b);
    let seeds = [
        HR.to_owned(),
        hr::export(&random_hr(&mut rng, 2, 4)).unwrap(),
        hr::export(&random_hr(&mut rng, 1, 17)).unwrap(),
    ];
    let mut dictionary = NUMBERS.to_vec();
    dictionary.extend(["0 0 0 1 1 0.5 0.0\n", "1 1 1\n", "3000000\n", "    1"]);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (accepted, refused) = mutations(0x331b, 4000, &seeds, &dictionary, |text| {
        let Ok(record) = hr::run(&ctx, text) else {
            return false;
        };
        let nrpts = record.vectors.len();
        assert!(nrpts >= 1 && record.degeneracy.len() == nrpts);
        assert!(record.degeneracy.iter().all(|d| *d >= 1));
        let elements = record.num_wann * record.num_wann;
        assert_eq!(record.hoppings_ev.len(), nrpts);
        assert!(record.hoppings_ev.iter().all(|m| m.len() == elements));
        match hr::export(&record) {
            Ok(written) => {
                let back = read(hr::run, &written);
                assert_eq!(back, record, "{text}");
                assert_eq!(hr_bits(&back), hr_bits(&record));
            }
            Err(_) => assert!(record.comment.ends_with('\r'), "{text}"),
        }
        true
    });
    assert!(
        accepted > 100 && refused > 2000,
        "{accepted} accepted, {refused} refused"
    );
}
