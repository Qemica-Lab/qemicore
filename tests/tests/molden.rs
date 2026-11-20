//! Molden export: that the orbitals in the file are the orbitals that were
//! computed, read back by a reader that shares nothing with the writer.
//!
//! A molden file crosses three conventions on the way out — contraction
//! coefficients, the order of the pure functions, the normalization of the
//! Cartesian ones — and a mistake in any of them produces a file that parses,
//! loads in every viewer, and shows a wrong orbital with nothing on it saying
//! so. The only check worth having is therefore an independent one. The reader
//! here is written from the format's definitions and the textbook table of real
//! solid harmonics, not from `qemicore_props::molden` or from
//! `qemicore_basis::ordering`; where it agrees with the writer, it is because
//! both got the convention right.
//!
//! Two things are then asserted. Every molecular orbital, evaluated from the
//! file at arbitrary points, equals the same orbital evaluated from the engine's
//! own basis — which catches the permutation, the rescaling, the primitive
//! normalization and the phases at once. And the orbitals in the file are
//! orthonormal under an overlap computed from the file alone by quadrature,
//! which never touches the engine's basis functions at all.

use std::path::PathBuf;
use std::process::Command;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::MdEngine;
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::molden::{OrbitalSet, write};
use qemicore_scf::{ScfSettings, rhf, uhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n";

fn molecule(xyz: &str, charge: i32, mult: u32) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, charge, mult).expect("molecule")
}

// ---------------------------------------------------------------------------
// An independent molden reader.
// ---------------------------------------------------------------------------

/// One contracted shell as the file declares it.
struct FileShell {
    l: u32,
    centre: [f64; 3],
    exponents: Vec<f64>,
    /// Against normalized primitives, as the format specifies.
    coefficients: Vec<f64>,
}

struct FileOrbital {
    spin: String,
    energy: f64,
    occupation: f64,
    coefficients: Vec<f64>,
}

struct MoldenFile {
    atoms: Vec<(String, u32, [f64; 3])>,
    shells: Vec<FileShell>,
    pure: [bool; 5],
    orbitals: Vec<FileOrbital>,
}

fn parse(text: &str) -> MoldenFile {
    let mut atoms = Vec::new();
    let mut shells = Vec::new();
    let mut orbitals: Vec<FileOrbital> = Vec::new();
    let mut pure = [false; 5];
    let mut section = "";
    let mut current_atom = 0usize;
    let mut pending: Option<(u32, usize)> = None;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let key = line.to_ascii_uppercase();
            if key.starts_with("[ATOMS]") {
                assert!(
                    key.contains("AU"),
                    "coordinates must be flagged as Bohr: {line}"
                );
                section = "atoms";
            } else if key == "[GTO]" {
                section = "gto";
            } else if key == "[MO]" {
                section = "mo";
            } else if key == "[5D]" || key == "[5D7F]" {
                pure[2] = true;
                pure[3] = true;
                section = "";
            } else if key == "[5D10F]" {
                pure[2] = true;
                pure[3] = false;
                section = "";
            } else if key == "[7F]" || key == "[9G]" {
                pure[if key == "[7F]" { 3 } else { 4 }] = true;
                section = "";
            } else {
                section = "";
            }
            continue;
        }
        match section {
            "atoms" => {
                let t: Vec<&str> = line.split_whitespace().collect();
                atoms.push((
                    t[0].to_owned(),
                    t[2].parse().expect("Z"),
                    [
                        t[3].parse().expect("x"),
                        t[4].parse().expect("y"),
                        t[5].parse().expect("z"),
                    ],
                ));
            }
            "gto" => gto_line(line, &atoms, &mut shells, &mut pending, &mut current_atom),
            "mo" => mo_line(line, &mut orbitals),
            _ => {}
        }
    }
    MoldenFile {
        atoms,
        shells,
        pure,
        orbitals,
    }
}

/// One line of the `[GTO]` section: an atom header, a shell header, or a
/// primitive.
fn gto_line(
    line: &str,
    atoms: &[(String, u32, [f64; 3])],
    shells: &mut Vec<FileShell>,
    pending: &mut Option<(u32, usize)>,
    current_atom: &mut usize,
) {
    let t: Vec<&str> = line.split_whitespace().collect();
    if let Some((l, remaining)) = pending.as_mut() {
        let shell: &mut FileShell = shells.last_mut().expect("a shell in progress");
        assert_eq!(shell.l, *l);
        shell.exponents.push(t[0].parse().expect("exponent"));
        shell.coefficients.push(t[1].parse().expect("coefficient"));
        *remaining -= 1;
        if *remaining == 0 {
            *pending = None;
        }
    } else if t.len() == 2 && t[1] == "0" {
        *current_atom = t[0].parse::<usize>().expect("atom index") - 1;
    } else {
        let l = match t[0] {
            "s" => 0,
            "p" => 1,
            "d" => 2,
            "f" => 3,
            "g" => 4,
            other => panic!("unknown shell letter {other}"),
        };
        let count: usize = t[1].parse().expect("primitive count");
        shells.push(FileShell {
            l,
            centre: atoms[*current_atom].2,
            exponents: Vec::new(),
            coefficients: Vec::new(),
        });
        *pending = Some((l, count));
    }
}

/// One line of the `[MO]` section: a tag, or one AO coefficient.
fn mo_line(line: &str, orbitals: &mut Vec<FileOrbital>) {
    if let Some(rest) = line.strip_prefix("Sym=") {
        let _ = rest;
        orbitals.push(FileOrbital {
            spin: String::new(),
            energy: f64::NAN,
            occupation: f64::NAN,
            coefficients: Vec::new(),
        });
    } else if let Some(rest) = line.strip_prefix("Ene=") {
        orbitals.last_mut().expect("orbital").energy = rest.trim().parse().expect("energy");
    } else if let Some(rest) = line.strip_prefix("Spin=") {
        rest.trim()
            .clone_into(&mut orbitals.last_mut().expect("orbital").spin);
    } else if let Some(rest) = line.strip_prefix("Occup=") {
        orbitals.last_mut().expect("orbital").occupation = rest.trim().parse().expect("occupation");
    } else {
        let t: Vec<&str> = line.split_whitespace().collect();
        let orbital = orbitals.last_mut().expect("orbital");
        let index: usize = t[0].parse().expect("AO index");
        assert_eq!(
            index,
            orbital.coefficients.len() + 1,
            "AO rows must be contiguous"
        );
        orbital
            .coefficients
            .push(t[1].parse().expect("coefficient"));
    }
}

/// One spin channel of an unrestricted result as a molden orbital set.
fn set<'a>(spin: &'a str, channel: &'a uhf::SpinChannel, occupations: &'a [f64]) -> OrbitalSet<'a> {
    OrbitalSet {
        spin,
        coefficients: &channel.coefficients,
        energies: &channel.orbital_energies,
        occupations,
    }
}

fn double_factorial_odd(n: u32) -> f64 {
    (1..=n).map(|k| f64::from(2 * k - 1)).product()
}

/// `N_l(a)`: the normalization of a primitive `x^l e^{-a r²}`, the convention
/// molden's coefficients are written against.
fn primitive_norm(l: u32, a: f64) -> f64 {
    (2.0 * a / std::f64::consts::PI).powf(0.75) * (4.0 * a).powf(f64::from(l) / 2.0)
        / double_factorial_odd(l).sqrt()
}

impl FileShell {
    /// The contracted radial part at squared distance `r2`, normalized so the
    /// `(l,0,0)` function has unit self-overlap — the normalization every
    /// molden reader applies.
    fn radial(&self, r2: f64) -> f64 {
        let lf = f64::from(self.l);
        let mut norm_sq = 0.0;
        for (i, &a) in self.exponents.iter().enumerate() {
            for (j, &b) in self.exponents.iter().enumerate() {
                let p = a + b;
                norm_sq += self.coefficients[i]
                    * self.coefficients[j]
                    * primitive_norm(self.l, a)
                    * primitive_norm(self.l, b)
                    * double_factorial_odd(self.l)
                    / (2.0 * p).powf(lf)
                    * (std::f64::consts::PI / p).powf(1.5);
            }
        }
        let value: f64 = self
            .exponents
            .iter()
            .zip(&self.coefficients)
            .map(|(&a, &c)| c * primitive_norm(self.l, a) * (-a * r2).exp())
            .sum();
        value / norm_sq.sqrt()
    }

    /// Number of functions this shell contributes.
    fn size(&self, pure: bool) -> usize {
        if pure && self.l >= 2 {
            2 * self.l as usize + 1
        } else {
            ((self.l + 1) * (self.l + 2) / 2) as usize
        }
    }

    /// This shell's functions at a point, in molden's order.
    ///
    /// Cartesian functions all carry the shell's common normalization, which is
    /// the Gaussian/molden convention. The pure functions are the textbook real
    /// solid harmonics written in terms of those Cartesians; their prefactors
    /// are what make each one unit-normalized *given* that convention, which
    /// is why no further normalization appears here.
    fn values(&self, pure: bool, point: [f64; 3]) -> Vec<f64> {
        let x = point[0] - self.centre[0];
        let y = point[1] - self.centre[1];
        let z = point[2] - self.centre[2];
        let radial = self.radial(x * x + y * y + z * z);
        let mono = |i: u32, j: u32, k: u32| {
            x.powi(i.cast_signed()) * y.powi(j.cast_signed()) * z.powi(k.cast_signed())
        };

        let angular: Vec<f64> = match (self.l, pure) {
            (0, _) => vec![1.0],
            (1, _) => vec![x, y, z],
            (2, false) => vec![
                mono(2, 0, 0),
                mono(0, 2, 0),
                mono(0, 0, 2),
                mono(1, 1, 0),
                mono(1, 0, 1),
                mono(0, 1, 1),
            ],
            (2, true) => {
                let (xx, yy, zz, xy, xz, yz) = (
                    mono(2, 0, 0),
                    mono(0, 2, 0),
                    mono(0, 0, 2),
                    mono(1, 1, 0),
                    mono(1, 0, 1),
                    mono(0, 1, 1),
                );
                // 0, +1, -1, +2, -2.
                vec![
                    (2.0 * zz - xx - yy) / 2.0,
                    3.0_f64.sqrt() * xz,
                    3.0_f64.sqrt() * yz,
                    3.0_f64.sqrt() / 2.0 * (xx - yy),
                    3.0_f64.sqrt() * xy,
                ]
            }
            (3, false) => vec![
                mono(3, 0, 0),
                mono(0, 3, 0),
                mono(0, 0, 3),
                mono(1, 2, 0),
                mono(2, 1, 0),
                mono(2, 0, 1),
                mono(1, 0, 2),
                mono(0, 1, 2),
                mono(0, 2, 1),
                mono(1, 1, 1),
            ],
            (3, true) => {
                let m = |i, j, k| mono(i, j, k);
                // 0, +1, -1, +2, -2, +3, -3.
                vec![
                    (2.0 * m(0, 0, 3) - 3.0 * m(2, 0, 1) - 3.0 * m(0, 2, 1)) / 2.0,
                    (3.0_f64 / 8.0).sqrt() * (4.0 * m(1, 0, 2) - m(3, 0, 0) - m(1, 2, 0)),
                    (3.0_f64 / 8.0).sqrt() * (4.0 * m(0, 1, 2) - m(2, 1, 0) - m(0, 3, 0)),
                    15.0_f64.sqrt() / 2.0 * (m(2, 0, 1) - m(0, 2, 1)),
                    15.0_f64.sqrt() * m(1, 1, 1),
                    (5.0_f64 / 8.0).sqrt() * (m(3, 0, 0) - 3.0 * m(1, 2, 0)),
                    (5.0_f64 / 8.0).sqrt() * (3.0 * m(2, 1, 0) - m(0, 3, 0)),
                ]
            }
            (4, false) => vec![
                mono(4, 0, 0),
                mono(0, 4, 0),
                mono(0, 0, 4),
                mono(3, 1, 0),
                mono(3, 0, 1),
                mono(1, 3, 0),
                mono(0, 3, 1),
                mono(1, 0, 3),
                mono(0, 1, 3),
                mono(2, 2, 0),
                mono(2, 0, 2),
                mono(0, 2, 2),
                mono(2, 1, 1),
                mono(1, 2, 1),
                mono(1, 1, 2),
            ],
            (4, true) => {
                let r2 = x * x + y * y + z * z;
                vec![
                    (35. * z.powi(4) - 30. * z * z * r2 + 3. * r2 * r2) / 8.,
                    (5.0_f64 / 8.).sqrt() * x * z * (7. * z * z - 3. * r2),
                    (5.0_f64 / 8.).sqrt() * y * z * (7. * z * z - 3. * r2),
                    5.0_f64.sqrt() / 4. * (x * x - y * y) * (7. * z * z - r2),
                    5.0_f64.sqrt() / 2. * x * y * (7. * z * z - r2),
                    (35.0_f64 / 8.).sqrt() * x * z * (x * x - 3. * y * y),
                    (35.0_f64 / 8.).sqrt() * y * z * (3. * x * x - y * y),
                    35.0_f64.sqrt() / 8. * (x.powi(4) - 6. * x * x * y * y + y.powi(4)),
                    35.0_f64.sqrt() / 2. * x * y * (x * x - y * y),
                ]
            }
            (l, _) => panic!("the test reader stops at g; got l = {l}"),
        };
        angular.into_iter().map(|a| a * radial).collect()
    }
}

impl MoldenFile {
    fn n_functions(&self) -> usize {
        self.shells
            .iter()
            .map(|s| s.size(self.pure[s.l as usize]))
            .sum()
    }

    /// Every basis function at a point, in the file's AO order.
    fn basis_at(&self, point: [f64; 3]) -> Vec<f64> {
        self.shells
            .iter()
            .flat_map(|s| s.values(self.pure[s.l as usize], point))
            .collect()
    }

    /// One orbital at a point.
    fn orbital_at(&self, index: usize, point: [f64; 3]) -> f64 {
        self.basis_at(point)
            .iter()
            .zip(&self.orbitals[index].coefficients)
            .map(|(chi, c)| chi * c)
            .sum()
    }
}

// ---------------------------------------------------------------------------
// The engine side.
// ---------------------------------------------------------------------------

fn restricted(mol: &Molecule, basis_name: &str) -> (BasisSet, rhf::RhfResult) {
    let basis = BasisSet::build(basis_name, mol).expect("basis");
    let result = rhf::run(
        &Ctx::new(),
        mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf");
    (basis, result)
}

fn written(mol: &Molecule, basis: &BasisSet, scf: &rhf::RhfResult) -> String {
    let occupations: Vec<f64> = (0..scf.coefficients.cols())
        .map(|i| if i < scf.n_occupied { 2.0 } else { 0.0 })
        .collect();
    write(
        mol,
        basis,
        &[OrbitalSet {
            spin: "Alpha",
            coefficients: &scf.coefficients,
            energies: &scf.orbital_energies,
            occupations: &occupations,
        }],
    )
    .expect("molden")
}

/// A handful of points spread through the molecule, deterministic and off any
/// symmetry element so no component is accidentally zero.
fn probe_points() -> Vec<[f64; 3]> {
    vec![
        [0.31, 0.72, -0.45],
        [-0.83, 1.10, 0.20],
        [0.55, -1.30, 0.95],
        [1.42, 0.33, -1.15],
        [-0.27, -0.61, 0.08],
        [0.10, 2.05, -0.72],
    ]
}

/// **Every orbital in the file is the orbital that was computed.**
///
/// Evaluated two ways at points chosen off every symmetry element: from the
/// file by the reader above, and from the engine's own basis. The two share no
/// code — different normalization formulas, different function order, a
/// different table of harmonics — so agreement to `1e-8` is agreement of two
/// conventions, not of one implementation with itself. Run over a pure basis
/// (cc-pVDZ, `d` on oxygen) and a Cartesian one (6-31G*, `d` on oxygen), since
/// the two take different paths through the writer.
#[test]
fn every_orbital_reads_back_as_itself() {
    let mol = molecule(WATER, 0, 1);
    for basis_name in ["cc-pVDZ", "6-31G*"] {
        let (basis, scf) = restricted(&mol, basis_name);
        let file = parse(&written(&mol, &basis, &scf));
        assert_eq!(
            file.pure[2],
            basis.shells.iter().any(|s| s.pure && s.l >= 2),
            "{basis_name}: the [5D] flag must match the basis"
        );
        assert_eq!(file.n_functions(), basis.n_functions(), "{basis_name}");
        assert_eq!(file.orbitals.len(), scf.coefficients.cols(), "{basis_name}");

        let points = probe_points();
        let coordinates: Vec<Point> = points
            .iter()
            .map(|p| Point::bohr(p[0], p[1], p[2]))
            .collect();
        let engine = qemicore_dft::basis_eval::evaluate(&Ctx::new(), &basis, &coordinates, false)
            .expect("basis values");

        let mut worst: f64 = 0.0;
        for mo in 0..scf.coefficients.cols() {
            // `Ene=` is written to ten decimals.
            assert!(
                (file.orbitals[mo].energy - scf.orbital_energies[mo]).abs() < 1e-9,
                "{basis_name} orbital {}: the file's energy is not the computed one",
                mo + 1
            );
            for (p, point) in points.iter().enumerate() {
                let from_engine: f64 = (0..basis.n_functions())
                    .map(|mu| scf.coefficients.get(mu, mo) * engine.row(p)[mu])
                    .sum();
                let from_file = file.orbital_at(mo, *point);
                let gap = (from_engine - from_file).abs();
                worst = worst.max(gap);
                assert!(
                    gap < 1e-8,
                    "{basis_name} orbital {} at {point:?}: engine {from_engine:.10} against the \
                     file's {from_file:.10}",
                    mo + 1
                );
            }
        }
        eprintln!("{basis_name}: orbitals from the file agree with the engine to {worst:.1e}");
    }
}

fn custom_round_trip(mol: &Molecule, basis: &BasisSet) {
    use qemicore_tensor::dense::Matrix;
    let n = basis.n_functions();
    let alpha = Matrix::identity(n);
    let mut beta = Matrix::zeros(n, 3);
    for row in 0..n {
        for column in 0..3 {
            beta.set(row, column, ((row * 7 + column * 3) as f64).sin());
        }
    }
    let energies = vec![0.; n];
    let occupations = vec![0.; n];
    let sets = [
        OrbitalSet {
            spin: "Alpha",
            coefficients: &alpha,
            energies: &energies,
            occupations: &occupations,
        },
        OrbitalSet {
            spin: "Beta",
            coefficients: &beta,
            energies: &energies[..3],
            occupations: &occupations[..3],
        },
    ];
    let text = write(mol, basis, &sets).unwrap();
    let owned = qemicore_props::molden::write_owned(&Ctx::new(), mol, basis, &sets).unwrap();
    assert_eq!(owned.as_str(), text);
    let file = parse(&text);
    assert_eq!(file.n_functions(), n);
    for shell in &basis.shells {
        if shell.l >= 2 {
            assert_eq!(
                file.pure[shell.l as usize], shell.pure,
                "l={} convention",
                shell.l
            );
        }
    }
    let points = probe_points();
    let coordinates: Vec<_> = points
        .iter()
        .map(|p| Point::bohr(p[0], p[1], p[2]))
        .collect();
    let values =
        qemicore_dft::basis_eval::evaluate(&Ctx::new(), basis, &coordinates, false).unwrap();
    let mut orbital = 0;
    for set in sets {
        for column in 0..set.coefficients.cols() {
            assert_eq!(file.orbitals[orbital].spin, set.spin);
            for (point, &coordinates) in points.iter().enumerate() {
                let expected: f64 = (0..n)
                    .map(|row| values.row(point)[row] * set.coefficients.get(row, column))
                    .sum();
                let got = file.orbital_at(orbital, coordinates);
                assert!(
                    (got - expected).abs() < 1e-8,
                    "orbital {orbital}: {got} != {expected}"
                );
            }
            orbital += 1;
        }
    }
}

#[test]
fn interleaved_atom_shells_preserve_the_exported_wavefunction() {
    use qemicore_basis::Shell;
    let mol = molecule("2\nHe2\nHe 0.1 0.2 0.3\nHe 0.7 -0.3 1.1\n", 0, 1);
    let make = |l, atom: usize| {
        Shell::new(
            l,
            vec![0.8, 0.3],
            &[0.7, 0.4],
            mol.atoms[atom].position,
            atom,
        )
        .unwrap()
    };
    let basis = BasisSet {
        name: "interleaved".into(),
        shells: vec![make(1, 1), make(0, 0), make(0, 1), make(2, 0)],
    };
    custom_round_trip(&mol, &basis);
}

#[test]
fn mixed_angular_conventions_preserve_every_d_f_g_component() {
    use qemicore_basis::Shell;
    let mol = molecule("1\nHe\nHe 0.1 -0.2 0.3\n", 0, 1);
    for flags in 0..8_u32 {
        let shells = (2..=4)
            .map(|l| {
                if flags & (1 << (l - 2)) == 0 {
                    Shell::new(l, vec![0.8, 0.3], &[0.7, 0.4], mol.atoms[0].position, 0).unwrap()
                } else {
                    Shell::new_pure(l, vec![0.8, 0.3], &[0.7, 0.4], mol.atoms[0].position, 0)
                        .unwrap()
                }
            })
            .collect();
        custom_round_trip(
            &mol,
            &BasisSet {
                name: format!("mixed-{flags}"),
                shells,
            },
        );
    }
}

#[test]
fn malformed_or_displaced_bases_and_nonfinite_orbitals_are_refused() {
    use qemicore_basis::Shell;
    use qemicore_tensor::dense::Matrix;
    let mol = molecule("1\nHe\nHe 0 0 0\n", 0, 1);
    let valid = BasisSet {
        name: "one s".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let coefficients = Matrix::identity(1);
    let set = OrbitalSet {
        spin: "Alpha",
        coefficients: &coefficients,
        energies: &[-0.5],
        occupations: &[2.],
    };
    for case in 0..6 {
        let mut basis = valid.clone();
        let code = match case {
            0 => {
                basis.shells[0].center.x = 0.1;
                "UNSUPPORTED"
            }
            1 => {
                basis.shells[0].atom = 1;
                "INVALID_INPUT"
            }
            2 => {
                basis.shells[0].exponents.clear();
                "INVALID_INPUT"
            }
            3 => {
                basis.shells[0].coefficients[0] = f64::NAN;
                "INVALID_INPUT"
            }
            4 => {
                basis.shells[0].exponents[0] = 1e-300;
                // Finite stored values, but division by the tiny primitive
                // normalization must overflow during export conversion.
                basis.shells[0].coefficients[0] = 1e300;
                "NUMERIC"
            }
            _ => {
                // An infinite normalization would otherwise turn a finite
                // stored coefficient into a silently exported zero.
                basis.shells[0].exponents[0] = f64::MAX;
                "NUMERIC"
            }
        };
        assert_eq!(write(&mol, &basis, &[set]).unwrap_err().code(), code);
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(
            qemicore_props::molden::write_owned(&ctx, &mol, &basis, &[set])
                .unwrap_err()
                .code(),
            code
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let energies = [bad];
        let broken = OrbitalSet {
            energies: &energies,
            ..set
        };
        assert_eq!(
            write(&mol, &valid, &[broken]).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}

/// **The file's orbitals are orthonormal under the file's own overlap.**
///
/// `Cᵀ S C = I` with `S` computed by quadrature from the reader's basis
/// functions alone — nothing from the engine enters. This is the check a
/// consumer of the file could run without this code, and it is what a wrong
/// relative normalization between `d` components, or a wrong phase on one of
/// them, fails: the orbitals stop being orthogonal. Run on cc-pVTZ, whose
/// oxygen `f` shell exercises the `l = 3` permutation the first test does not.
#[test]
fn the_files_orbitals_are_orthonormal_under_the_files_own_overlap() {
    let mol = molecule(WATER, 0, 1);
    let (basis, scf) = restricted(&mol, "cc-pVTZ");
    let file = parse(&written(&mol, &basis, &scf));
    assert!(
        file.shells.iter().any(|s| s.l == 3),
        "cc-pVTZ must carry an f shell for this test to mean anything"
    );

    let ctx = Ctx::new();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).expect("grid");
    let n = file.n_functions();
    let mut overlap = vec![0.0; n * n];
    for (point, weight) in grid.points.iter().zip(&grid.weights) {
        let chi = file.basis_at([point.x, point.y, point.z]);
        for a in 0..n {
            for b in 0..n {
                overlap[a * n + b] += weight * chi[a] * chi[b];
            }
        }
    }

    let nmo = file.orbitals.len();
    let mut worst_diagonal: f64 = 0.0;
    let mut worst_off: f64 = 0.0;
    for i in 0..nmo {
        for j in 0..nmo {
            let mut acc = 0.0;
            for a in 0..n {
                for b in 0..n {
                    acc += file.orbitals[i].coefficients[a]
                        * overlap[a * n + b]
                        * file.orbitals[j].coefficients[b];
                }
            }
            if i == j {
                worst_diagonal = worst_diagonal.max((acc - 1.0).abs());
            } else {
                worst_off = worst_off.max(acc.abs());
            }
        }
    }
    // Quadrature accuracy on a fine grid, not machine precision: the core
    // functions are sharp and the grid was built for densities, not overlaps.
    assert!(
        worst_diagonal < 1e-4,
        "an orbital's norm from the file is off by {worst_diagonal:.2e}"
    );
    assert!(
        worst_off < 1e-4,
        "two orbitals in the file overlap by {worst_off:.2e}"
    );
    eprintln!(
        "water RHF/cc-pVTZ: CᵀSC from the file alone is the identity to {:.1e}",
        worst_diagonal.max(worst_off)
    );
}

/// **An unrestricted reference writes two spins, and the file says which.**
#[test]
fn an_unrestricted_reference_writes_both_spins() {
    let hydroxyl = molecule("2\nOH\nO 0 0 0\nH 0 0 0.97\n", 0, 2);
    let basis = BasisSet::build("STO-3G", &hydroxyl).expect("basis");
    let scf = uhf::run(
        &Ctx::new(),
        &hydroxyl,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("uhf");
    let occ = |channel: &uhf::SpinChannel| -> Vec<f64> {
        (0..channel.coefficients.cols())
            .map(|i| if i < channel.n_occupied { 1.0 } else { 0.0 })
            .collect()
    };
    let (alpha_occ, beta_occ) = (occ(&scf.alpha), occ(&scf.beta));
    let text = write(
        &hydroxyl,
        &basis,
        &[
            set("Alpha", &scf.alpha, &alpha_occ),
            set("Beta", &scf.beta, &beta_occ),
        ],
    )
    .expect("molden");
    let file = parse(&text);

    let nbf = basis.n_functions();
    assert_eq!(file.orbitals.len(), 2 * nbf);
    let alpha: Vec<_> = file.orbitals.iter().filter(|o| o.spin == "Alpha").collect();
    let beta: Vec<_> = file.orbitals.iter().filter(|o| o.spin == "Beta").collect();
    assert_eq!(alpha.len(), nbf);
    assert_eq!(beta.len(), nbf);
    let electrons = |set: &[&FileOrbital]| set.iter().map(|o| o.occupation).sum::<f64>();
    assert!(
        (electrons(&alpha) - 5.0).abs() < 1e-12,
        "OH has five alpha electrons"
    );
    assert!((electrons(&beta) - 4.0).abs() < 1e-12, "and four beta");
    assert!(
        alpha
            .iter()
            .all(|o| (o.occupation - 1.0).abs() < 1e-12 || o.occupation.abs() < 1e-12),
        "unrestricted occupations are one or zero"
    );
    // `Ene=` is written to ten decimals, each channel's own energies in order.
    for (read, channel) in [(&alpha, &scf.alpha), (&beta, &scf.beta)] {
        for (orbital, &energy) in read.iter().zip(&channel.orbital_energies) {
            assert!(
                (orbital.energy - energy).abs() < 1e-9,
                "{} orbital energy",
                orbital.spin
            );
        }
    }
    // The header is the molecule.
    assert_eq!(file.atoms.len(), 2);
    assert_eq!(file.atoms[0].1, 8);
    assert_eq!(file.atoms[1].0, "H");
    assert!((file.atoms[1].2[2] - hydroxyl.atoms[1].position.z).abs() < 1e-9);
}

/// **What molden cannot spell is refused.**
///
/// A basis mixing pure and Cartesian shells at one `l` has no molden
/// representation, because the `[5D]` flag is per file. No vendored set does
/// this, so the case is built by hand.
#[test]
fn a_basis_molden_cannot_express_is_refused() {
    use qemicore_basis::Shell;
    let mol = molecule("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1);
    let basis = BasisSet {
        shells: vec![
            Shell::new_pure(2, vec![0.8], &[1.0], mol.atoms[0].position, 0).expect("shell"),
            Shell::new(2, vec![0.8], &[1.0], mol.atoms[1].position, 1).expect("shell"),
        ],
        name: "mixed".into(),
    };
    let n = basis.n_functions();
    let coefficients = qemicore_tensor::dense::Matrix::zeros(n, n);
    let zeros = vec![0.0; n];
    let error = write(
        &mol,
        &basis,
        &[OrbitalSet {
            spin: "Alpha",
            coefficients: &coefficients,
            energies: &zeros,
            occupations: &zeros,
        }],
    )
    .expect_err("must refuse");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("[5D]"), "{error}");
}

/// **Reachable, and the request is inside the job's identity.**
#[test]
fn the_job_spec_reaches_it_and_the_request_is_identity() {
    let ctx = Ctx::new();
    let plain = JobSpec::from_json(&request("")).expect("spec");
    let bare = qemicore::workflow::execute(&ctx, &plain).expect("run");

    let asked = JobSpec::from_json(&request(",\"molden\":true")).expect("spec");
    let (result, exports) = qemicore::workflow::execute_with_exports(&ctx, &asked).expect("run");
    let text = exports.molden.expect("a molden file");
    assert!(exports.cubes.is_empty(), "no cubes were asked for");
    let file = parse(&text);
    assert_eq!(file.atoms.len(), 2);
    assert_eq!(
        file.orbitals.len(),
        6,
        "H and F in STO-3G span six functions"
    );
    assert!(
        (file.orbitals.iter().map(|o| o.occupation).sum::<f64>() - 10.0).abs() < 1e-12,
        "HF has ten electrons"
    );
    assert_ne!(
        result.run.id, bare.run.id,
        "a job that writes the wavefunction is not the job that does not"
    );
    assert!((result.energy.total - bare.energy.total).abs() < 1e-12);
}

/// The command line writes the file where it is told, sets the request from
/// the flag alone, and refuses a request with nowhere to go.
#[test]
fn the_command_line_writes_the_file() {
    let Some(bin) = binary() else { return };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "qemicore-molden-test-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("unique test dir");
    let job = dir.join("job.json");
    let out = dir.join("result.json");
    let molden = dir.join("orbitals.molden");

    // The flag alone is the request: the document does not mention molden.
    std::fs::write(&job, request("")).expect("write");
    let run = Command::new(&bin)
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .args(["--molden".as_ref(), molden.as_os_str()])
        .output()
        .expect("run");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let file = parse(&std::fs::read_to_string(&molden).expect("molden file"));
    assert_eq!(file.orbitals.len(), 6);

    // A document that asks, with no flag saying where, is refused.
    std::fs::write(&job, request(",\"molden\":true")).expect("write");
    let refused = Command::new(&bin)
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .output()
        .expect("run");
    assert!(
        !refused.status.success(),
        "a molden request with no path must fail rather than pick a name"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn request(extra: &str) -> String {
    format!(
        "{{\"mol\":{{\"geom\":\"H 0 0 0\\nF 0 0 0.917\\n\"}},\
          \"method\":{{\"method\":\"RHF\",\"basis\":\"STO-3G\"}},\
          \"task\":{{\"prop\":\"energy\"{extra}}}}}"
    )
}
