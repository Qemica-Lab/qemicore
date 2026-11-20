//! Formatted checkpoint export: the fixed-width layout, column by column,
//! and the refusals.

use std::collections::BTreeMap;

use qemicore_basis::shell::Shell;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::fchk::{
    FchkAtom, FchkData, FchkOrbitals, FchkShell, MAX_ANGULAR_MOMENTUM, MAX_BASIS_FUNCTIONS,
    function_map, run, shell_from_native,
};
use qemicore_mol::Point;

/// H2 at R = 1.4 bohr in STO-3G: the standard hydrogen exponents and
/// contraction coefficients (zeta = 1.24), and the symmetry-determined
/// orbitals 1/sqrt(2(1 +/- S)) with overlap S = 0.6593, as in Szabo and
/// Ostlund, Modern Quantum Chemistry, chapter 3.
fn h2() -> FchkData {
    let shell = |atom| FchkShell {
        atom,
        angular_momentum: 0,
        pure: false,
        exponents: vec![3.425_250_91, 0.623_913_73, 0.168_855_40],
        coefficients: vec![0.154_328_97, 0.535_328_14, 0.444_634_54],
    };
    FchkData {
        title: "H2 STO-3G".into(),
        job_type: "SP".into(),
        method: "RHF".into(),
        basis_name: "STO-3G".into(),
        atoms: vec![
            FchkAtom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            FchkAtom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.4],
            },
        ],
        charge: 0,
        multiplicity: 1,
        shells: vec![shell(0), shell(1)],
        total_energy: -1.116_714,
        alpha: Some(FchkOrbitals {
            energies: vec![-0.5782, 0.6703],
            coefficients: vec![0.5489, 0.5489, 1.2115, -1.2115],
        }),
        beta: None,
    }
}

/// A line with `name` from column 1, the type letter in column 44 and `tail`
/// ending at column `end` — the layout `A40,3X,A1,…` stated as columns.
fn entry(name: &str, kind: char, tail: &str, end: usize) -> String {
    let mut line = format!("{name:<43}{kind}");
    while line.len() + tail.len() < end {
        line.push(' ');
    }
    line + tail
}

fn scalar(name: &str, value: &str) -> String {
    // A40,3X,A1,5X,I12: the value ends in column 61.
    entry(name, 'I', value, 61)
}

fn array(name: &str, kind: char, count: usize) -> String {
    // A40,3X,A1,3X,'N=',I12: `N=` in columns 48-49, the count ending in column 61.
    let line = entry(name, kind, "N=", 49);
    format!("{line}{count:>12}")
}

#[test]
fn the_file_is_the_fixed_width_layout_line_for_line() {
    let text = run(&Ctx::new(), &h2()).unwrap();
    let zero = "  0.00000000E+00";
    let expected = [
        "H2 STO-3G".to_owned(),
        // A10,A30,A30.
        format!("SP{}RHF{}STO-3G", " ".repeat(8), " ".repeat(27)),
        scalar("Number of atoms", "2"),
        scalar("Charge", "0"),
        scalar("Multiplicity", "1"),
        scalar("Number of electrons", "2"),
        scalar("Number of alpha electrons", "1"),
        scalar("Number of beta electrons", "1"),
        scalar("Number of basis functions", "2"),
        array("Atomic numbers", 'I', 2),
        "           1           1".to_owned(),
        array("Nuclear charges", 'R', 2),
        "  1.00000000E+00  1.00000000E+00".to_owned(),
        array("Current cartesian coordinates", 'R', 6),
        zero.repeat(5),
        "  1.40000000E+00".to_owned(),
        scalar("Number of contracted shells", "2"),
        scalar("Number of primitive shells", "6"),
        scalar("Highest angular momentum", "0"),
        scalar("Largest degree of contraction", "3"),
        array("Shell types", 'I', 2),
        "           0           0".to_owned(),
        array("Number of primitives per shell", 'I', 2),
        "           3           3".to_owned(),
        array("Shell to atom map", 'I', 2),
        "           1           2".to_owned(),
        array("Primitive exponents", 'R', 6),
        "  3.42525091E+00  6.23913730E-01  1.68855400E-01  3.42525091E+00  6.23913730E-01"
            .to_owned(),
        "  1.68855400E-01".to_owned(),
        array("Contraction coefficients", 'R', 6),
        "  1.54328970E-01  5.35328140E-01  4.44634540E-01  1.54328970E-01  5.35328140E-01"
            .to_owned(),
        "  4.44634540E-01".to_owned(),
        array("Coordinates of each shell", 'R', 6),
        zero.repeat(5),
        "  1.40000000E+00".to_owned(),
        // A40,3X,A1,5X,1PE22.15: the value ends in column 71.
        entry("Total Energy", 'R', "-1.116714000000000E+00", 71),
        array("Alpha Orbital Energies", 'R', 2),
        " -5.78200000E-01  6.70300000E-01".to_owned(),
        array("Alpha MO coefficients", 'R', 4),
        "  5.48900000E-01  5.48900000E-01  1.21150000E+00 -1.21150000E+00".to_owned(),
    ];
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), expected.len());
    for (number, (got, want)) in lines.iter().zip(&expected).enumerate() {
        assert_eq!(got.trim_end(), want, "line {}", number + 1);
    }
    // The header fields are padded to their full widths.
    assert_eq!(lines[1].len(), 70);
    assert!(text.ends_with('\n'));
}

/// A reader of the layout written independently of the writer: entries by
/// column, values by fixed-width field.
fn read_back(text: &str) -> BTreeMap<String, Vec<f64>> {
    let mut entries = BTreeMap::new();
    let mut lines = text.lines().skip(2).peekable();
    while let Some(line) = lines.next() {
        let name = line[..40].trim_end().to_owned();
        let kind = &line[43..44];
        let width = if kind == "I" { 12 } else { 16 };
        if &line[47..49] == "N=" {
            let count: usize = line[49..61].trim().parse().unwrap();
            let mut values = Vec::new();
            while values.len() < count {
                let row = lines.next().unwrap();
                assert_eq!(row.len() % width, 0, "{row:?}");
                assert!(row.len() <= if kind == "I" { 72 } else { 80 });
                for start in (0..row.len()).step_by(width) {
                    let field = &row[start..start + width];
                    if kind == "R" {
                        assert_eq!(&field[3..4], ".");
                        assert_eq!(&field[12..13], "E");
                    }
                    values.push(field.trim().parse::<f64>().unwrap());
                }
            }
            assert_eq!(values.len(), count, "{name}");
            entries.insert(name, values);
        } else {
            entries.insert(name, vec![line[49..].trim().parse::<f64>().unwrap()]);
        }
    }
    entries
}

#[test]
fn a_larger_file_reads_back_with_every_count_and_value_in_place() {
    // Water in a minimal s-and-p basis: five shells, seven functions, an
    // unrestricted pair of orbital blocks with made-up coefficients.
    let functions = 7;
    let coefficient = |i: usize, mu: usize, spin: f64| {
        #[allow(clippy::cast_precision_loss, reason = "small indices")]
        let x = (i * functions + mu) as f64;
        spin * (0.37 * x).sin() * 10f64.powf(x.rem_euclid(5.0) - 3.0)
    };
    let block = |spin: f64| FchkOrbitals {
        energies: (0..functions)
            .map(|i| -20.5 + 3.25 * f64::from(u8::try_from(i).unwrap()))
            .collect(),
        coefficients: (0..functions)
            .flat_map(|i| (0..functions).map(move |mu| coefficient(i, mu, spin)))
            .collect(),
    };
    let shell = |atom, l, exponents: &[f64]| FchkShell {
        atom,
        angular_momentum: l,
        pure: false,
        exponents: exponents.to_vec(),
        coefficients: exponents.iter().map(|e| 1.0 / (1.0 + e)).collect(),
    };
    let data = FchkData {
        title: "water cation".into(),
        job_type: "SP".into(),
        method: "UHF".into(),
        basis_name: "minimal".into(),
        atoms: vec![
            FchkAtom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.2226],
            },
            FchkAtom {
                atomic_number: 1,
                position: [0.0, 1.4276, -0.8904],
            },
            FchkAtom {
                atomic_number: 1,
                position: [0.0, -1.4276, -0.8904],
            },
        ],
        charge: 1,
        multiplicity: 2,
        shells: vec![
            shell(0, 0, &[130.7, 23.8, 6.44]),
            shell(0, 0, &[5.03, 1.17]),
            shell(0, 1, &[5.03, 1.17, 0.38]),
            shell(1, 0, &[3.43, 0.62, 0.17]),
            shell(2, 0, &[3.43, 0.62, 0.17]),
        ],
        total_energy: -74.512_345_678_901_2,
        alpha: Some(block(1.0)),
        beta: Some(block(-1.0)),
    };
    let text = run(&Ctx::new(), &data).unwrap();
    let entries = read_back(&text);
    let one = |name: &str| entries[name][0];
    assert!((one("Number of atoms") - 3.0).abs() < 1e-15);
    assert!((one("Number of electrons") - 9.0).abs() < 1e-15);
    assert!((one("Number of alpha electrons") - 5.0).abs() < 1e-15);
    assert!((one("Number of beta electrons") - 4.0).abs() < 1e-15);
    assert!((one("Number of basis functions") - 7.0).abs() < 1e-15);
    assert!((one("Number of primitive shells") - 14.0).abs() < 1e-15);
    assert!((one("Highest angular momentum") - 1.0).abs() < 1e-15);
    // Sixteen significant digits for a scalar.
    assert!((one("Total Energy") - data.total_energy).abs() < 1e-13);
    assert_eq!(entries["Shell types"], [0.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(entries["Shell to atom map"], [1.0, 1.0, 1.0, 2.0, 3.0]);
    assert_eq!(
        entries["Number of primitives per shell"],
        [3.0, 2.0, 3.0, 3.0, 3.0]
    );
    assert_eq!(entries["Atomic numbers"], [8.0, 1.0, 1.0]);
    // The shell centres are the atoms', in shell order.
    assert_eq!(
        &entries["Coordinates of each shell"][6..9],
        [0.0, 0.0, 0.2226]
    );
    assert_eq!(
        &entries["Coordinates of each shell"][9..12],
        [0.0, 1.4276, -0.8904]
    );
    // Nine significant digits for an array, orbital by orbital.
    for (name, spin) in [
        ("Alpha MO coefficients", 1.0),
        ("Beta MO coefficients", -1.0),
    ] {
        let written = &entries[name];
        assert_eq!(written.len(), functions * functions);
        for i in 0..functions {
            for mu in 0..functions {
                let want = coefficient(i, mu, spin);
                let got = written[i * functions + mu];
                assert!(
                    (got - want).abs() <= 5.1e-9 * want.abs(),
                    "{name} {i} {mu}: {got} vs {want}"
                );
            }
        }
    }
    assert_eq!(entries["Alpha Orbital Energies"].len(), functions);
    assert!(!entries.contains_key("Total SCF Density"));
}

fn refused(data: &FchkData) -> String {
    match run(&Ctx::new(), data).expect_err("a refusal") {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn what_the_format_or_this_writer_cannot_hold_is_refused() {
    let with = |change: &dyn Fn(&mut FchkData)| {
        let mut data = h2();
        change(&mut data);
        refused(&data)
    };
    // g and higher shells: the format's description stops at f.
    let message = with(&|d| d.shells[1].angular_momentum = 4);
    assert!(
        message.contains("shell 1 has angular momentum 4"),
        "{message}"
    );
    assert!(
        message.contains("through angular momentum 3 (f)"),
        "{message}"
    );
    assert_eq!(MAX_ANGULAR_MOMENTUM, 3);
    // A d shell changes the function count, so the orbitals no longer fit.
    let message = with(&|d| d.shells[1].angular_momentum = 2);
    assert!(
        message.contains("2 orbitals x 7 basis functions"),
        "{message}"
    );

    let cases: Vec<(&str, Box<dyn Fn(&mut FchkData)>)> = vec![
        ("fchk.atoms", Box::new(|d| d.atoms.clear())),
        ("fchk.atoms", Box::new(|d| d.atoms[0].atomic_number = 0)),
        ("fchk.multiplicity", Box::new(|d| d.multiplicity = 2)),
        ("fchk.multiplicity", Box::new(|d| d.multiplicity = 0)),
        ("fchk.multiplicity", Box::new(|d| d.charge = 3)),
        ("fchk.title", Box::new(|d| d.title = "x".repeat(73))),
        ("fchk.title", Box::new(|d| d.title = "two\nlines".into())),
        ("fchk.job_type", Box::new(|d| d.job_type = "x".repeat(11))),
        ("fchk.method", Box::new(|d| d.method = "x".repeat(31))),
        (
            "fchk.basis_name",
            Box::new(|d| d.basis_name = "x".repeat(31)),
        ),
        ("fchk.shells", Box::new(|d| d.shells[0].atom = 2)),
        (
            "fchk.shells",
            Box::new(|d| d.shells[0].coefficients.pop().map_or((), |_| ())),
        ),
        ("fchk.shells", Box::new(|d| d.shells[0].exponents.clear())),
        ("fchk.shells", Box::new(|d| d.shells[0].exponents[0] = -1.0)),
        (
            "fchk.shells",
            Box::new(|d| d.shells[0].exponents[0] = f64::NAN),
        ),
        (
            "fchk.alpha",
            Box::new(|d| d.alpha.as_mut().unwrap().coefficients.truncate(3)),
        ),
        (
            "fchk.alpha",
            Box::new(|d| d.alpha.as_mut().unwrap().energies.push(1.0)),
        ),
        ("fchk.alpha", Box::new(|d| d.shells.clear())),
        ("fchk.beta", Box::new(|d| d.beta = d.alpha.take())),
        ("fchk.Total Energy", Box::new(|d| d.total_energy = f64::NAN)),
        (
            "fchk.Alpha MO coefficients",
            Box::new(|d| d.alpha.as_mut().unwrap().coefficients[0] = f64::INFINITY),
        ),
        (
            "fchk.Current cartesian coordinates",
            Box::new(|d| d.atoms[0].position[0] = f64::NAN),
        ),
        (
            "fchk: the value 1e-120 in `Alpha MO coefficients`",
            Box::new(|d| d.alpha.as_mut().unwrap().coefficients[0] = 1e-120),
        ),
        (
            "fchk: the value 1e150 in `Total Energy`",
            Box::new(|d| d.total_energy = 1e150),
        ),
    ];
    for (location, change) in cases {
        let message = with(&*change);
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
    }
}

#[test]
fn a_file_without_a_basis_holds_the_structure_and_the_energy() {
    let mut data = h2();
    data.shells.clear();
    data.alpha = None;
    let text = run(&Ctx::new(), &data).unwrap();
    let entries = read_back(&text);
    assert_eq!(entries.len(), 10);
    assert!(!entries.contains_key("Number of basis functions"));
    assert!((entries["Total Energy"][0] - data.total_energy).abs() < 1e-15);
}

#[test]
fn the_ceiling_and_the_context_are_honoured() {
    let mut data = h2();
    data.alpha = None;
    let template = data.shells[0].clone();
    data.shells = vec![template; MAX_BASIS_FUNCTIONS + 1];
    assert!(matches!(
        run(&Ctx::new(), &data),
        Err(QError::Unsupported { .. })
    ));
    data.shells.pop();
    assert!(run(&Ctx::new(), &data).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &h2()),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(1024);
    assert!(matches!(
        run(&starved, &h2()),
        Err(QError::MemoryExceeded { .. })
    ));
}

// ───────────── d and f shells: order, sign and normalisation ─────────────
//
// What follows rebuilds basis functions twice, by two routes that share only
// the one-dimensional Gaussian integral written here. The native route uses
// this workspace's shells, component norms and Cartesian-to-pure matrices.
// The file route uses nothing but the text of a written file — shell types,
// exponents, coefficients, centres — and polynomials typed by hand from the
// names the format's description gives its functions, in its order.

/// `n!!` for odd `n`, with `(-1)!! = 1`.
fn odd_double_factorial(n: i64) -> f64 {
    let mut value = 1.0;
    let mut k = n;
    while k > 1 {
        #[allow(clippy::cast_precision_loss, reason = "small integers")]
        {
            value *= k as f64;
        }
        k -= 2;
    }
    value
}

fn binomial(n: u32, k: u32) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * f64::from(n - i) / f64::from(i + 1))
}

/// `∫ (x−A)^i (x−B)^j exp(−a(x−A)² − b(x−B)²) dx`, by expanding both powers
/// about the product centre `P` and using
/// `∫ (x−P)^k exp(−p(x−P)²) dx = (k−1)!! (2p)^{−k/2} √(π/p)` for even `k`.
fn overlap_1d(i: u32, j: u32, a: f64, b: f64, xa: f64, xb: f64) -> f64 {
    let p = a + b;
    let centre = (a * xa + b * xb) / p;
    let (pa, pb) = (centre - xa, centre - xb);
    let mut sum = 0.0;
    for s in 0..=i {
        for t in 0..=j {
            let k = (i - s) + (j - t);
            if k % 2 == 1 {
                continue;
            }
            sum += binomial(i, s)
                * pa.powi(i32::try_from(s).unwrap())
                * binomial(j, t)
                * pb.powi(i32::try_from(t).unwrap())
                * odd_double_factorial(i64::from(k) - 1)
                / (2.0 * p).powi(i32::try_from(k / 2).unwrap());
        }
    }
    sum * (std::f64::consts::PI / p).sqrt() * (-a * b / p * (xa - xb) * (xa - xb)).exp()
}

/// One term of a basis function: `weight · x^i y^j z^k · exp(−α r²)` about
/// `centre`.
#[derive(Clone)]
struct Term {
    weight: f64,
    alpha: f64,
    powers: [u32; 3],
    centre: [f64; 3],
}

type Function = Vec<Term>;

fn overlap(f: &Function, g: &Function) -> f64 {
    let mut total = 0.0;
    for a in f {
        for b in g {
            let mut product = a.weight * b.weight;
            for axis in 0..3 {
                product *= overlap_1d(
                    a.powers[axis],
                    b.powers[axis],
                    a.alpha,
                    b.alpha,
                    a.centre[axis],
                    b.centre[axis],
                );
            }
            total += product;
        }
    }
    total
}

fn overlap_matrix(functions: &[Function]) -> Vec<Vec<f64>> {
    functions
        .iter()
        .map(|f| functions.iter().map(|g| overlap(f, g)).collect())
        .collect()
}

/// `(2α/π)^{3/4} √((4α)^l / (2l−1)!!)`: the norm of a primitive in the
/// `(l, 0, 0)` sense, which is what "normalized primitive" means in a
/// basis-set table.
fn primitive_norm(alpha: f64, l: u32) -> f64 {
    (2.0 * alpha / std::f64::consts::PI).powf(0.75)
        * ((4.0 * alpha).powi(i32::try_from(l).unwrap())
            / odd_double_factorial(2 * i64::from(l) - 1))
        .sqrt()
}

/// The functions of a shell of the file, in the file's order, as polynomials
/// in bare monomials: typed from "S, X,Y,Z, XX,YY,ZZ,XY,XZ,YZ,
/// XXX,YYY,ZZZ,XYY,XXY,XXZ,XZZ,YZZ,YYZ,XYZ" and "3ZZ-RR,XZ,YZ,XX-YY,XY,
/// ZZZ-ZRR,XZZ-XRR,YZZ-YRR,XXZ-YYZ,XYZ,XXX-XYY,XXY-YYY", each pure one
/// written out as the real solid harmonic of that name with its leading
/// term positive.
fn file_polynomials(shell_type: i64) -> Vec<Vec<(f64, [u32; 3])>> {
    let one = |powers: [u32; 3]| vec![(1.0, powers)];
    match shell_type {
        0 => vec![one([0, 0, 0])],
        1 => vec![one([1, 0, 0]), one([0, 1, 0]), one([0, 0, 1])],
        2 => vec![
            one([2, 0, 0]),
            one([0, 2, 0]),
            one([0, 0, 2]),
            one([1, 1, 0]),
            one([1, 0, 1]),
            one([0, 1, 1]),
        ],
        -2 => vec![
            // 3zz − rr = 2zz − xx − yy
            vec![(2.0, [0, 0, 2]), (-1.0, [2, 0, 0]), (-1.0, [0, 2, 0])],
            one([1, 0, 1]),
            one([0, 1, 1]),
            vec![(1.0, [2, 0, 0]), (-1.0, [0, 2, 0])],
            one([1, 1, 0]),
        ],
        3 => vec![
            one([3, 0, 0]),
            one([0, 3, 0]),
            one([0, 0, 3]),
            one([1, 2, 0]),
            one([2, 1, 0]),
            one([2, 0, 1]),
            one([1, 0, 2]),
            one([0, 1, 2]),
            one([0, 2, 1]),
            one([1, 1, 1]),
        ],
        -3 => vec![
            // z(5zz − 3rr) = 2zzz − 3xxz − 3yyz
            vec![(2.0, [0, 0, 3]), (-3.0, [2, 0, 1]), (-3.0, [0, 2, 1])],
            // x(5zz − rr) = 4xzz − xxx − xyy
            vec![(4.0, [1, 0, 2]), (-1.0, [3, 0, 0]), (-1.0, [1, 2, 0])],
            // y(5zz − rr) = 4yzz − xxy − yyy
            vec![(4.0, [0, 1, 2]), (-1.0, [2, 1, 0]), (-1.0, [0, 3, 0])],
            // z(xx − yy)
            vec![(1.0, [2, 0, 1]), (-1.0, [0, 2, 1])],
            one([1, 1, 1]),
            // x(xx − 3yy)
            vec![(1.0, [3, 0, 0]), (-3.0, [1, 2, 0])],
            // y(3xx − yy)
            vec![(3.0, [2, 1, 0]), (-1.0, [0, 3, 0])],
        ],
        other => panic!("shell type {other}"),
    }
}

/// The basis functions a written file describes, each normalised to one.
fn functions_of_file(entries: &BTreeMap<String, Vec<f64>>) -> Vec<Function> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "small integers read back from the file"
    )]
    let whole = |name: &str| -> Vec<i64> { entries[name].iter().map(|v| *v as i64).collect() };
    let types = whole("Shell types");
    let counts = whole("Number of primitives per shell");
    let exponents = &entries["Primitive exponents"];
    let coefficients = &entries["Contraction coefficients"];
    let centres = &entries["Coordinates of each shell"];
    let mut functions = Vec::new();
    let mut primitive = 0_usize;
    for (shell, (shell_type, count)) in types.iter().zip(&counts).enumerate() {
        let l = u32::try_from(shell_type.abs()).unwrap();
        let count = usize::try_from(*count).unwrap();
        let centre = [
            centres[3 * shell],
            centres[3 * shell + 1],
            centres[3 * shell + 2],
        ];
        for polynomial in file_polynomials(*shell_type) {
            let mut function = Function::new();
            for k in primitive..primitive + count {
                for (weight, powers) in &polynomial {
                    function.push(Term {
                        weight: weight * coefficients[k] * primitive_norm(exponents[k], l),
                        alpha: exponents[k],
                        powers: *powers,
                        centre,
                    });
                }
            }
            let norm = overlap(&function, &function).sqrt();
            for term in &mut function {
                term.weight /= norm;
            }
            functions.push(function);
        }
        primitive += count;
    }
    functions
}

/// The basis functions of native shells, in this workspace's order and with
/// its own normalisation: nothing is renormalised here.
fn functions_of_native(shells: &[Shell]) -> Vec<Function> {
    let mut functions = Vec::new();
    for shell in shells {
        let centre = [shell.center.x, shell.center.y, shell.center.z];
        let components = qemicore_basis::ordering::cartesian_components(shell.l);
        let cartesian: Vec<Function> = components
            .iter()
            .map(|&(i, j, k)| {
                shell
                    .exponents
                    .iter()
                    .zip(&shell.coefficients)
                    .map(|(alpha, coefficient)| Term {
                        weight: coefficient * shell.component_norm(i, j, k),
                        alpha: *alpha,
                        powers: [i, j, k],
                        centre,
                    })
                    .collect()
            })
            .collect();
        let transform = shell.transform();
        let size = shell.size();
        for column in 0..size {
            let mut function = Function::new();
            for (row, component) in cartesian.iter().enumerate() {
                let weight = transform[row * size + column];
                if weight != 0.0 {
                    function.extend(component.iter().cloned().map(|mut term| {
                        term.weight *= weight;
                        term
                    }));
                }
            }
            functions.push(function);
        }
    }
    functions
}

/// Six shells on three centres off every axis: `s`, `p`, Cartesian `d`,
/// pure `d`, Cartesian `f` and pure `f`, with contractions of one to three
/// primitives. Thirty-two functions.
fn mixed_shells() -> (Vec<FchkAtom>, Vec<Shell>) {
    let positions = [[0.1, -0.2, 0.3], [1.3, 0.9, -0.4], [-0.8, 1.1, 1.2]];
    let atoms = positions
        .iter()
        .zip([8, 1, 1])
        .map(|(position, atomic_number)| FchkAtom {
            atomic_number,
            position: *position,
        })
        .collect();
    let at = |atom: usize| Point::bohr(positions[atom][0], positions[atom][1], positions[atom][2]);
    let shells = vec![
        Shell::new(0, vec![5.0, 1.2, 0.3], &[0.2, 0.5, 0.4], at(0), 0).unwrap(),
        Shell::new(1, vec![2.1, 0.45], &[0.35, 0.75], at(0), 0).unwrap(),
        Shell::new(2, vec![1.7, 0.6], &[0.4, 0.7], at(0), 0).unwrap(),
        Shell::new_pure(2, vec![0.9], &[1.0], at(1), 1).unwrap(),
        Shell::new(3, vec![1.1], &[1.0], at(2), 2).unwrap(),
        Shell::new_pure(3, vec![1.4, 0.5], &[0.3, 0.8], at(1), 1).unwrap(),
    ];
    (atoms, shells)
}

#[test]
fn the_function_order_of_each_shell_is_the_formats() {
    let map_of = |l: u32, pure: bool| {
        let shell = FchkShell {
            atom: 0,
            angular_momentum: l,
            pure,
            exponents: vec![1.0],
            coefficients: vec![1.0],
        };
        (
            shell.shell_type(),
            shell.functions(),
            function_map(&[shell]).unwrap(),
        )
    };
    // Native Cartesian order is decreasing power of x, then y:
    //   d: xx xy xz yy yz zz        f: xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz
    // The file's is XX YY ZZ XY XZ YZ and XXX YYY ZZZ XYY XXY XXZ XZZ YZZ YYZ XYZ.
    assert_eq!(map_of(0, false).2.source, [0]);
    assert_eq!(map_of(1, false).2.source, [0, 1, 2]);
    assert_eq!(map_of(1, true).0, 1, "a pure p shell is a p shell");
    let (code, count, d) = map_of(2, false);
    assert_eq!((code, count), (2, 6));
    assert_eq!(d.source, [0, 3, 5, 1, 2, 4]);
    let (code, count, f) = map_of(3, false);
    assert_eq!((code, count), (3, 10));
    assert_eq!(f.source, [0, 6, 9, 3, 1, 2, 5, 8, 7, 4]);
    assert!(
        d.sign
            .iter()
            .chain(&f.sign)
            .all(|sign| sign.to_bits() == 1.0_f64.to_bits())
    );
    // Native pure order is ascending m; the file's is 0, +1, −1, +2, −2, +3, −3.
    let (code, count, d) = map_of(2, true);
    assert_eq!((code, count), (-2, 5));
    assert_eq!(d.source, [2, 3, 1, 4, 0]);
    let (code, count, f) = map_of(3, true);
    assert_eq!((code, count), (-3, 7));
    assert_eq!(f.source, [3, 4, 2, 5, 1, 6, 0]);
    assert!(
        d.sign
            .iter()
            .chain(&f.sign)
            .all(|sign| sign.abs().to_bits() == 1.0_f64.to_bits())
    );
}

#[test]
fn a_native_shell_becomes_coefficients_of_normalised_primitives() {
    // A single normalised primitive has coefficient one in any table.
    for l in 0..=3 {
        let shell = Shell::new(l, vec![0.73], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap();
        let converted = shell_from_native(&shell).unwrap();
        assert!((converted.coefficients[0] - 1.0).abs() < 1e-14, "l = {l}");
        assert_eq!(converted.angular_momentum, l);
    }
    // The hydrogen STO-3G contraction is tabulated normalised: it comes back.
    let table = [0.154_328_97, 0.535_328_14, 0.444_634_54];
    let shell = Shell::new(
        0,
        vec![3.425_250_91, 0.623_913_73, 0.168_855_40],
        &table,
        Point::bohr(0.0, 0.0, 0.0),
        0,
    )
    .unwrap();
    let converted = shell_from_native(&shell).unwrap();
    for (got, want) in converted.coefficients.iter().zip(table) {
        assert!((got - want).abs() < 1e-7, "{got} against {want}");
    }
    let g = Shell::new(4, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap();
    assert!(matches!(
        shell_from_native(&g),
        Err(QError::Unsupported { .. })
    ));
}

/// Orbitals orthonormal in a basis of overlap `s`, laid out orbital by
/// orbital: `S = L Lᵀ` and `C = L⁻ᵀ`, so that `Cᵀ S C = 1`.
fn orthonormal_orbitals(s_native: &[Vec<f64>]) -> Vec<f64> {
    let n = s_native.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                let pivot = s_native[i][i] - sum;
                assert!(pivot > 1e-8, "the test basis is linearly dependent at {i}");
                pivot.sqrt()
            } else {
                (s_native[i][j] - sum) / lower[j][j]
            };
        }
    }
    // Column i of C solves Lᵀ c = e_i.
    let mut native_orbitals = vec![0.0; n * n];
    for orbital in 0..n {
        let mut column = vec![0.0; n];
        for row in (0..n).rev() {
            let known: f64 = (row + 1..n).map(|k| lower[k][row] * column[k]).sum();
            let unit = if row == orbital { 1.0 } else { 0.0 };
            column[row] = (unit - known) / lower[row][row];
        }
        native_orbitals[orbital * n..(orbital + 1) * n].copy_from_slice(&column);
    }
    native_orbitals
}

#[test]
fn a_written_file_describes_the_native_basis_and_orthonormal_orbitals() {
    let (atoms, native) = mixed_shells();
    let shells: Vec<FchkShell> = native
        .iter()
        .map(|s| shell_from_native(s).unwrap())
        .collect();
    let map = function_map(&shells).unwrap();
    let n = map.len();
    assert_eq!(n, 1 + 3 + 6 + 5 + 10 + 7);

    // Native functions are normalised as they stand.
    let native_functions = functions_of_native(&native);
    let s_native = overlap_matrix(&native_functions);
    for (index, row) in s_native.iter().enumerate() {
        assert!(
            (row[index] - 1.0).abs() < 1e-12,
            "function {index}: {}",
            row[index]
        );
    }

    let native_orbitals = orthonormal_orbitals(&s_native);

    let data = FchkData {
        title: "s, p, d and f shells of both kinds".into(),
        job_type: "SP".into(),
        method: "RHF".into(),
        basis_name: "test".into(),
        atoms,
        charge: 0,
        multiplicity: 1,
        shells,
        total_energy: -1.0,
        alpha: Some(FchkOrbitals {
            #[allow(clippy::cast_precision_loss, reason = "small integers")]
            energies: (0..n).map(|i| i as f64 - 5.0).collect(),
            coefficients: map.orbitals(&native_orbitals).unwrap(),
        }),
        beta: None,
    };
    let text = run(&Ctx::new(), &data).unwrap();
    let entries = read_back(&text);
    assert_eq!(
        entries["Shell types"],
        [0.0, 1.0, 2.0, -2.0, 3.0, -3.0],
        "0=s, 1=p, 2=6d, -2=5d, 3=10f, -3=7f"
    );
    assert_eq!(entries["Highest angular momentum"], [3.0]);
    assert_eq!(
        entries["Number of basis functions"][0].to_bits(),
        32.0_f64.to_bits()
    );
    assert_eq!(entries["Shell to atom map"], [1.0, 1.0, 1.0, 2.0, 3.0, 2.0]);

    // The overlap matrix of what the file says, built from its text alone,
    // is the native one carried through the map. The file holds nine
    // significant digits, which sets the tolerance.
    let file_functions = functions_of_file(&entries);
    assert_eq!(file_functions.len(), n);
    let s_file = overlap_matrix(&file_functions);
    let mut largest: f64 = 0.0;
    for f in 0..n {
        for g in 0..n {
            let carried = map.sign[f] * map.sign[g] * s_native[map.source[f]][map.source[g]];
            assert!(
                (s_file[f][g] - carried).abs() < 1e-7,
                "S[{f}][{g}] is {} in the file and {carried} natively",
                s_file[f][g]
            );
            if f != g {
                largest = largest.max(carried.abs());
            }
        }
    }
    // The comparison is not of a diagonal matrix with itself.
    assert!(largest > 0.2, "{largest}");
    // A wrong order would not survive: the map is not the identity.
    assert!(
        map.source
            .iter()
            .enumerate()
            .any(|(f, source)| f != *source)
    );

    // And the orbitals as written are orthonormal in the file's own basis.
    let written = &entries["Alpha MO coefficients"];
    assert_eq!(written.len(), n * n);
    for a in 0..n {
        for b in 0..=a {
            let mut value = 0.0;
            for f in 0..n {
                for g in 0..n {
                    value += written[a * n + f] * s_file[f][g] * written[b * n + g];
                }
            }
            let want = if a == b { 1.0 } else { 0.0 };
            assert!((value - want).abs() < 1e-5, "<{a}|{b}> = {value}");
        }
    }
    // Reordering is a permutation with signs: it is undone by its inverse.
    let mut back = vec![0.0; n * n];
    let carried = map.orbitals(&native_orbitals).unwrap();
    for orbital in 0..n {
        for f in 0..n {
            back[orbital * n + map.source[f]] = map.sign[f] * carried[orbital * n + f];
        }
    }
    assert_eq!(back, native_orbitals);
    assert!(map.orbitals(&native_orbitals[1..]).is_err());
}
