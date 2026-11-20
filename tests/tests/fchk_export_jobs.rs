//! The formatted checkpoint of a job (`task.fchk`): the orbitals of a
//! Hartree–Fock or Kohn–Sham single point in the conventions of the format.
//!
//! The property held here is the one the writer's own tests hold, reached
//! through a job: **the orbitals a file holds are orthonormal in the basis
//! the same file describes.** The basis functions are rebuilt in this file
//! from nothing but the text — shell types, exponents, contraction
//! coefficients and centres — as polynomials typed by hand from the names
//! the format's description gives its functions, in its order, and their
//! overlap matrix is integrated here with a one-dimensional Gaussian
//! integral written here. `CᵀSC = 1` in that matrix says the function
//! order, the signs of the pure functions and the normalisation all crossed
//! from the engine's conventions to the file's. It is checked for Cartesian
//! `d` functions (6-31G*) and pure ones (cc-pVDZ), restricted and
//! unrestricted.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use std::collections::BTreeMap;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_interop::fchk;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn job(mult: u32, charge: i32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult},"charge":{charge}}},{body}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn export(spec: &JobSpec) -> (CalcResult, String) {
    let ctx = Ctx::new();
    let (result, exports) = workflow::execute_with_exports(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    assert!(exports.molden.is_none() && exports.fcidump.is_none());
    (result, exports.fchk.expect("the checkpoint"))
}

fn refusal(spec: &JobSpec) -> QError {
    match workflow::execute_with_exports(&Ctx::new(), spec) {
        Err(error) => error,
        Ok((result, _)) => result.error.expect("the job was refused"),
    }
}

/// A reader of the layout written independently of the writer: entries by
/// column, values by fixed-width field.
fn read_back(text: &str) -> BTreeMap<String, Vec<f64>> {
    let mut entries = BTreeMap::new();
    let mut lines = text.lines().skip(2);
    while let Some(line) = lines.next() {
        let name = line[..40].trim_end().to_owned();
        let kind = &line[43..44];
        let width = if kind == "I" { 12 } else { 16 };
        if &line[47..49] == "N=" {
            let count: usize = line[49..61].trim().parse().expect("count");
            let mut values = Vec::new();
            while values.len() < count {
                let row = lines.next().expect("a row");
                assert_eq!(row.len() % width, 0, "{row:?}");
                for start in (0..row.len()).step_by(width) {
                    values.push(
                        row[start..start + width]
                            .trim()
                            .parse::<f64>()
                            .expect("value"),
                    );
                }
            }
            assert_eq!(values.len(), count, "{name}");
            entries.insert(name, values);
        } else {
            entries.insert(
                name,
                vec![line[49..].trim().parse::<f64>().expect("scalar")],
            );
        }
    }
    entries
}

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
                * pa.powi(i32::try_from(s).expect("small"))
                * binomial(j, t)
                * pb.powi(i32::try_from(t).expect("small"))
                * odd_double_factorial(i64::from(k) - 1)
                / (2.0 * p).powi(i32::try_from(k / 2).expect("small"));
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

/// `(2α/π)^{3/4} √((4α)^l / (2l−1)!!)`: the norm of a primitive in the
/// `(l, 0, 0)` sense, which is what "normalized primitive" means in a
/// basis-set table.
fn primitive_norm(alpha: f64, l: u32) -> f64 {
    (2.0 * alpha / std::f64::consts::PI).powf(0.75)
        * ((4.0 * alpha).powi(i32::try_from(l).expect("small"))
            / odd_double_factorial(2 * i64::from(l) - 1))
        .sqrt()
}

/// The functions of a shell of the file, in the file's order, as polynomials
/// in bare monomials: typed from "S, X,Y,Z, XX,YY,ZZ,XY,XZ,YZ" and
/// "3ZZ-RR,XZ,YZ,XX-YY,XY" of the format's description, each pure one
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
        other => panic!("shell type {other} is not in these tests"),
    }
}

/// The basis functions a written file describes, each normalised to one.
fn functions_of_file(entries: &BTreeMap<String, Vec<f64>>) -> Vec<Function> {
    #[allow(
        clippy::cast_possible_truncation,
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
        let l = u32::try_from(shell_type.abs()).expect("angular momentum");
        let count = usize::try_from(*count).expect("count");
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

/// Largest `|CᵀSC − 1|` of the orbitals stored under `name`, in the overlap
/// of the file's own basis.
fn orthonormality(entries: &BTreeMap<String, Vec<f64>>, overlap: &[Vec<f64>], name: &str) -> f64 {
    let n = overlap.len();
    let coefficients = &entries[name];
    assert_eq!(coefficients.len() % n, 0, "{name}: whole orbitals");
    let orbitals: Vec<&[f64]> = coefficients.chunks_exact(n).collect();
    let mut worst = 0.0_f64;
    for (i, left) in orbitals.iter().enumerate() {
        // S·c_j once per column would be faster; this is small.
        for (j, right) in orbitals.iter().enumerate().take(i + 1) {
            let mut value = 0.0;
            for mu in 0..n {
                let mut row = 0.0;
                for nu in 0..n {
                    row += overlap[mu][nu] * right[nu];
                }
                value += left[mu] * row;
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((value - expected).abs());
        }
    }
    worst
}

struct Read {
    entries: BTreeMap<String, Vec<f64>>,
    overlap: Vec<Vec<f64>>,
}

fn read(text: &str) -> Read {
    let entries = read_back(text);
    let functions = functions_of_file(&entries);
    let overlap = functions
        .iter()
        .map(|f| functions.iter().map(|g| self::overlap(f, g)).collect())
        .collect();
    Read { entries, overlap }
}

fn whole(read: &Read, name: &str) -> Vec<i64> {
    #[allow(clippy::cast_possible_truncation, reason = "integers of the file")]
    read.entries[name].iter().map(|v| *v as i64).collect()
}

/// **A restricted job in each kind of `d` shell.** The file holds the job's
/// energy and geometry, a basis with the shell type the basis set has, and
/// orbitals orthonormal in that basis as rebuilt from the text.
#[test]
fn a_restricted_job_writes_orbitals_orthonormal_in_the_files_own_basis() {
    for (basis, d_type, functions, functional) in [
        ("6-31G*", 2, 19_u32, ""),
        ("cc-pVDZ", -2, 24_u32, r#","functional":"PBE""#),
    ] {
        let spec = job(
            1,
            0,
            &format!(
                r#""method":{{"method":"RHF","basis":"{basis}"{functional}}},"task":{{"fchk":true}}"#
            ),
        );
        let (result, text) = export(&spec);
        let lines: Vec<&str> = text.lines().collect();
        let method = if functional.is_empty() { "RHF" } else { "RPBE" };
        assert_eq!(lines[0].trim_end(), format!("qemicore {method}/{basis}"));
        assert!(lines[1].starts_with("SP "), "{:?}", lines[1]);
        assert!(lines[1].contains(method) && lines[1].contains(basis));

        let file = read(&text);
        let scalar = |name: &str| file.entries[name][0];
        assert_eq!(scalar("Number of atoms"), 3.0);
        assert_eq!(scalar("Charge"), 0.0);
        assert_eq!(scalar("Multiplicity"), 1.0);
        assert_eq!(scalar("Number of electrons"), 10.0);
        assert_eq!(scalar("Number of basis functions"), f64::from(functions));
        assert_eq!(
            scalar("Total Energy").to_bits(),
            result.energy.total.to_bits(),
            "the scalar layout holds every digit of the job's energy"
        );
        assert_eq!(whole(&file, "Atomic numbers"), [8, 1, 1]);
        // The geometry is the job's, in bohr.
        let coordinates = &file.entries["Current cartesian coordinates"];
        for (found, angstrom) in coordinates
            .iter()
            .zip([0.0, 0.0, 0.0, 0.0, 0.757, 0.587, 0.0, -0.757, 0.587])
        {
            assert!(
                (found - angstrom * BOHR_PER_ANGSTROM).abs() < 1e-7,
                "{found} against {angstrom} angstrom"
            );
        }
        // The basis set's own kind of d shell, on the oxygen.
        let types = whole(&file, "Shell types");
        assert_eq!(types.iter().filter(|t| t.abs() == 2).count(), 1);
        assert!(types.contains(&d_type), "{basis}: {types:?}");
        assert_eq!(file.overlap.len(), functions as usize);

        // The property: orthonormal in the overlap rebuilt from the text.
        let worst = orthonormality(&file.entries, &file.overlap, "Alpha MO coefficients");
        assert!(worst < 5e-7, "{basis}: |CtSC - 1| = {worst:e}");
        assert!(!file.entries.contains_key("Beta MO coefficients"));
        // The orbital energies are the job's: the frontier pair it reports.
        let energies = &file.entries["Alpha Orbital Energies"];
        assert_eq!(energies.len(), functions as usize);
        let homo = result.diag.homo.expect("HOMO");
        assert!(
            (energies[4] - homo).abs() < 1e-8,
            "{} against {homo}",
            energies[4]
        );
        assert!(energies.windows(2).all(|pair| pair[0] <= pair[1]));

        // The file is the writer's, called here on the same wavefunction
        // conventions: every shell is `shell_from_native` of the job's.
        let resolved = workflow::resolve(&spec).expect("resolve");
        let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
        let mol = qemicore::mol::io::parse(&spec.mol.geom, format, 0, 1).expect("mol");
        let native = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
        let shells: Vec<_> = native
            .shells
            .iter()
            .map(|shell| fchk::shell_from_native(shell).expect("a shell of the file"))
            .collect();
        let expected: Vec<i64> = shells.iter().map(fchk::FchkShell::shell_type).collect();
        assert_eq!(types, expected);
    }
}

/// **An unrestricted job writes two blocks**, each orthonormal in the
/// file's basis, and they are not the same orbitals.
#[test]
fn an_unrestricted_job_writes_alpha_and_beta_orbitals() {
    let spec = job(
        2,
        1,
        r#""method":{"method":"UHF","basis":"6-31G*"},"task":{"fchk":true}"#,
    );
    let (result, text) = export(&spec);
    assert!(text.lines().next().expect("title").contains("UHF/6-31G*"));
    let file = read(&text);
    assert_eq!(file.entries["Multiplicity"][0], 2.0);
    assert_eq!(file.entries["Charge"][0], 1.0);
    assert_eq!(file.entries["Number of electrons"][0], 9.0);
    assert_eq!(file.entries["Number of alpha electrons"][0], 5.0);
    assert_eq!(file.entries["Number of beta electrons"][0], 4.0);
    assert_eq!(
        file.entries["Total Energy"][0].to_bits(),
        result.energy.total.to_bits()
    );
    for name in ["Alpha MO coefficients", "Beta MO coefficients"] {
        let worst = orthonormality(&file.entries, &file.overlap, name);
        assert!(worst < 5e-7, "{name}: |CtSC - 1| = {worst:e}");
    }
    assert_ne!(
        file.entries["Alpha MO coefficients"],
        file.entries["Beta MO coefficients"]
    );
    assert_eq!(file.entries["Beta Orbital Energies"].len(), 19);
}

/// **The export is part of the run id and changes nothing else**, and the
/// jobs whose wavefunction the file cannot hold are refused by name — a `g`
/// shell in the writer's own words, before the SCF.
#[test]
fn the_checkpoint_is_in_the_run_id_and_refused_where_the_file_cannot_hold_the_job() {
    let plain = job(1, 0, r#""method":{"method":"RHF","basis":"STO-3G"}"#);
    let asked = job(
        1,
        0,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"fchk":true}"#,
    );
    assert_ne!(
        plain.content_hash().expect("hash"),
        asked.content_hash().expect("hash")
    );
    let ctx = Ctx::new();
    let without = workflow::execute(&ctx, &plain).expect("runs");
    let (with, text) = export(&asked);
    assert_ne!(without.run.id, with.run.id);
    assert_eq!(without.energy.total.to_bits(), with.energy.total.to_bits());
    // Minimal basis: s and p shells only, and still a well-formed file.
    let file = read(&text);
    assert!(orthonormality(&file.entries, &file.overlap, "Alpha MO coefficients") < 5e-7);
    // One request, one file.
    assert_eq!(export(&asked).1, text);

    for (mult, body, expected) in [
        (
            3,
            r#""method":{"method":"ROHF","basis":"STO-3G"},"task":{"fchk":true}"#,
            "task.fchk on an ROHF job",
        ),
        (
            1,
            r#""method":{"method":"MP2","basis":"STO-3G"},"task":{"fchk":true}"#,
            "task.fchk on a MP2 job",
        ),
        (
            1,
            r#""method":{"method":"CASSCF","basis":"STO-3G"},"task":{"fchk":true,"active_space":{"electrons":2,"orbitals":2}}"#,
            "task.fchk on a CASSCF job",
        ),
        (
            1,
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"fchk":true,"prop":"gradient"}"#,
            "task.fchk on a job with task.prop = \"gradient\"",
        ),
        (
            1,
            r#""method":{"method":"X2C-RHF","basis":"STO-3G"},"task":{"fchk":true}"#,
            "task.fchk on an X2C job",
        ),
        (
            1,
            r#""method":{"method":"RHF","basis":"cc-pV[DT]Z"},"task":{"fchk":true}"#,
            "task.fchk on a basis-set ladder",
        ),
        (
            1,
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"fchk":true,"target":"1 kcal/mol"}"#,
            "task.fchk on an accuracy contract",
        ),
        (
            1,
            r#""method":{"method":"RHF","ecp":{"data_hash":"x","convention":"y"}},"task":{"fchk":true}"#,
            "task.fchk on an ECP job",
        ),
        (
            1,
            r#""cell":{"periodic":[true,true,true],"charges_e":[0.0,0.0,0.0]},"task":{"fchk":true}"#,
            "task.fchk on a periodic job",
        ),
    ] {
        let spec = job(mult, 0, body);
        let error = refusal(&spec);
        assert_eq!(error.code(), "UNSUPPORTED", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
        let planned = workflow::plan::plan(&spec, u64::MAX).expect_err("the plan refuses too");
        assert!(planned.to_string().contains(expected), "{planned}");
    }

    // Neon in cc-pVQZ has a g shell: the writer's refusal, unchanged.
    let neon = JobSpec::from_json(
        r#"{"mol":{"geom":"Ne 0 0 0"},"method":{"method":"RHF","basis":"cc-pVQZ"},"task":{"fchk":true}}"#,
    )
    .expect("job document");
    let error = refusal(&neon);
    let format = qemicore::mol::io::Format::classify("Ne 0 0 0").expect("format");
    let mol = qemicore::mol::io::parse("Ne 0 0 0", format, 0, 1).expect("mol");
    let native = BasisSet::build("cc-pVQZ", &mol).expect("basis");
    let direct = native
        .shells
        .iter()
        .find_map(|shell| fchk::shell_from_native(shell).err())
        .expect("the writer refuses a g shell");
    assert_eq!(error.to_string(), direct.to_string());
    assert!(error.to_string().contains("angular momentum 4"), "{error}");

    let capabilities = workflow::capabilities::capabilities_document().expect("capabilities");
    assert_eq!(capabilities["fchk"]["max_angular_momentum"], 3);
    assert_eq!(capabilities["fchk"]["total_scf_density"], false);
}
