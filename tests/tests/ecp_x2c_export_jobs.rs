//! Cube and Molden files of paired ECP and X2C jobs: that each file holds the
//! field its own comment line says it holds.
//!
//! These routes export quantities that are easy to mislabel — a valence
//! pseudo-density that looks like a density, a picture-changed density beside
//! orbitals that are not picture-changed — so nothing here reads a file for
//! plausibility. Every check sets one artifact against something that did not
//! come from the code that wrote it:
//!
//! * the Molden file is read back by a reader written here, with its own
//!   normalization and its own Gaussians, and the density it implies is
//!   compared point by point with the cube, which was contracted from the
//!   density matrix and read no orbital;
//! * that same independently evaluated density is integrated on a box wide
//!   enough to hold it, and must give the *valence* electron count;
//! * the dipole of the valence density against the charges in the cube's own
//!   atom records must be the dipole the job reports, which only holds if
//!   those records carry effective ion charges;
//! * with no core to remove, the ECP route must write the fields the ordinary
//!   route writes for the same molecule, and say that nothing was replaced;
//! * the X2C density and spin-density cubes are compared with the scalar
//!   restricted-kinetic-balance formula evaluated here — this file's own
//!   primitive Gaussians, its own gradients and its own contraction — from the
//!   lift matrices of an X2C state converged here, and shown to differ at the
//!   nucleus from the untransformed density the Molden orbitals imply;
//! * the first moment of an X2C density cube, against the nuclear charges in
//!   its atom records, must be the dipole the job reports, and its second
//!   moment, more loosely, the quadrupole.

use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_mol::{Molecule, Point, io};
use qemicore_props::{
    cube::{CubeGrid, DEFAULT_PADDING, DEFAULT_SPACING},
    x2c::density::Density,
};
use qemicore_scf::x2c::{self as native, NuclearModel, Settings};
use qemicore_workflow::{
    execute::{Exports, execute_with_exports},
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, SqliteStore},
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn spec(value: &Value) -> JobSpec {
    serde_json::from_value(value.clone()).unwrap()
}

fn job(geom: &str, mult: u32, method: &str, basis: &str, task: Value) -> Value {
    let mut value =
        json!({"mol":{"geom":geom,"mult":mult},"method":{"method":method,"basis":basis}});
    value["task"] = task;
    value
}

fn hcl(method: &str, task: Value) -> Value {
    job("H 0 0 0\nCl 0 0 1.2746", 1, method, "LANL2DZ+6-31G", task)
}

/// Run a job that must succeed and hand back every file it asked for.
fn exported(value: &Value) -> (CalcResult, Exports) {
    let job = spec(value);
    let ctx = Ctx::new();
    let (result, files) = execute_with_exports(&ctx, &job).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.error.is_none() && result.diag.converged);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(files.cubes.len(), job.task.cubes.len());
    assert_eq!(files.molden.is_some(), job.task.molden);
    (result, files)
}

/// A cube file parsed back out of its text, comment lines included.
struct Cube {
    subtitle: String,
    counts: [usize; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    /// Atomic number, the charge column, position.
    atoms: Vec<(u32, f64, [f64; 3])>,
    values: Vec<f64>,
}

impl Cube {
    fn parse(text: &str) -> Self {
        let lines: Vec<&str> = text.lines().collect();
        let numbers = |line: &str| -> Vec<f64> {
            line.split_whitespace()
                .map(|t| t.parse().expect("number"))
                .collect()
        };
        let count = |line: &str| -> usize {
            line.split_whitespace()
                .next()
                .expect("a leading count")
                .parse()
                .expect("an integer count")
        };
        let head = numbers(lines[2]);
        let natoms = count(lines[2]);
        let mut counts = [0; 3];
        let mut spacing = [0.; 3];
        for k in 0..3 {
            counts[k] = count(lines[3 + k]);
            spacing[k] = numbers(lines[3 + k])[1 + k];
        }
        let atoms = (0..natoms)
            .map(|i| {
                let row = numbers(lines[6 + i]);
                (
                    u32::try_from(count(lines[6 + i])).unwrap(),
                    row[1],
                    [row[2], row[3], row[4]],
                )
            })
            .collect();
        let values: Vec<f64> = lines[6 + natoms..]
            .iter()
            .flat_map(|l| l.split_whitespace())
            .map(|t| t.parse().expect("value"))
            .collect();
        assert_eq!(values.len(), counts.iter().product::<usize>());
        Self {
            subtitle: lines[1].to_owned(),
            counts,
            origin: [head[1], head[2], head[3]],
            spacing,
            atoms,
            values,
        }
    }

    /// Position of flat index `i`: the format runs the third axis fastest.
    fn point(&self, i: usize) -> [f64; 3] {
        let [_, ny, nz] = self.counts;
        let index = [i / (ny * nz), (i / nz) % ny, i % nz];
        std::array::from_fn(|k| self.origin[k] + self.spacing[k] * index[k] as f64)
    }

    fn volume(&self) -> f64 {
        self.spacing.iter().product()
    }

    /// Riemann sum of `f(position, value)` over the grid.
    fn integral(&self, f: impl Fn([f64; 3], f64) -> f64) -> f64 {
        let mut sum = 0.;
        for (i, value) in self.values.iter().enumerate() {
            sum += f(self.point(i), *value);
        }
        sum * self.volume()
    }

    fn peak(&self) -> f64 {
        self.values.iter().fold(0., |m, v| m.max(v.abs()))
    }
}

struct Shell {
    center: [f64; 3],
    l: i32,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
}

struct Orbital {
    energy: f64,
    spin: String,
    occupation: f64,
    coefficients: Vec<f64>,
}

/// A Molden file read back by this test's own reader.
///
/// It knows the format, not the engine: primitives are normalized here, the
/// contraction is normalized here, and the functions are evaluated here. Only
/// `s` and `p` shells occur in the molecules below, and anything else fails
/// the parse rather than being guessed at.
struct Molden {
    title: String,
    /// Symbol, atomic number, position in Bohr.
    atoms: Vec<(String, u32, [f64; 3])>,
    /// Symbol, one-based atom number, effective charge.
    pseudo: Vec<(String, usize, u32)>,
    shells: Vec<Shell>,
    orbitals: Vec<Orbital>,
    /// The `[GTO]` section verbatim, for comparing two files' bases.
    gto: String,
}

impl Molden {
    fn parse(text: &str) -> Self {
        let mut file = Self {
            title: String::new(),
            atoms: Vec::new(),
            pseudo: Vec::new(),
            shells: Vec::new(),
            orbitals: Vec::new(),
            gto: String::new(),
        };
        let mut section = "";
        let mut atom = 0;
        for line in text.lines() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('[') {
                section = line.split(']').next().unwrap();
                assert!(
                    section != "[Atoms" || line == "[Atoms] AU",
                    "coordinates must be flagged as Bohr"
                );
                continue;
            }
            match section {
                "[Title" => file.title.push_str(line),
                "[Atoms" => file.atoms.push((
                    tokens[0].to_owned(),
                    tokens[2].parse().unwrap(),
                    std::array::from_fn(|k| tokens[3 + k].parse().unwrap()),
                )),
                "[Pseudo" => file.pseudo.push((
                    tokens[0].to_owned(),
                    tokens[1].parse().unwrap(),
                    tokens[2].parse().unwrap(),
                )),
                "[GTO" => {
                    file.gto.push_str(line);
                    file.gto.push('\n');
                    match tokens.as_slice() {
                        [] => {}
                        [index, "0"] => atom = index.parse::<usize>().unwrap() - 1,
                        [letter, _, _] if letter.chars().all(char::is_alphabetic) => {
                            file.shells.push(Shell {
                                center: file.atoms[atom].2,
                                l: match *letter {
                                    "s" => 0,
                                    "p" => 1,
                                    other => panic!("this reader has no {other} shells"),
                                },
                                exponents: Vec::new(),
                                coefficients: Vec::new(),
                            });
                        }
                        [exponent, coefficient] => {
                            let shell = file.shells.last_mut().unwrap();
                            shell.exponents.push(exponent.parse().unwrap());
                            shell.coefficients.push(coefficient.parse().unwrap());
                        }
                        other => panic!("unexpected basis line {other:?}"),
                    }
                }
                "[MO" => match tokens.as_slice() {
                    ["Sym=", _] => file.orbitals.push(Orbital {
                        energy: f64::NAN,
                        spin: String::new(),
                        occupation: f64::NAN,
                        coefficients: Vec::new(),
                    }),
                    ["Ene=", value] => {
                        file.orbitals.last_mut().unwrap().energy = value.parse().unwrap();
                    }
                    ["Spin=", value] => {
                        (*value).clone_into(&mut file.orbitals.last_mut().unwrap().spin);
                    }
                    ["Occup=", value] => {
                        file.orbitals.last_mut().unwrap().occupation = value.parse().unwrap();
                    }
                    [row, value] => {
                        let orbital = file.orbitals.last_mut().unwrap();
                        assert_eq!(
                            row.parse::<usize>().unwrap(),
                            orbital.coefficients.len() + 1
                        );
                        orbital.coefficients.push(value.parse().unwrap());
                    }
                    other => panic!("unexpected orbital line {other:?}"),
                },
                other => panic!("this reader does not know section {other}]"),
            }
        }
        file
    }

    /// Every basis function at a point, in the file's row order.
    fn basis_at(&self, point: [f64; 3]) -> Vec<f64> {
        let mut out = Vec::new();
        for shell in &self.shells {
            let d: [f64; 3] = std::array::from_fn(|k| point[k] - shell.center[k]);
            let r2 = d.iter().map(|x| x * x).sum::<f64>();
            let l = shell.l;
            // A normalized primitive x^l exp(-a r^2), and the self-overlap of
            // two of them: (pi/p)^(3/2) for s, the same over 2p for p.
            let norm = |a: f64| {
                (2. * a / std::f64::consts::PI).powf(0.75) * (4. * a).powf(f64::from(l) / 2.)
            };
            let overlap = |p: f64| (std::f64::consts::PI / p).powf(1.5) / (2. * p).powi(l);
            let mut radial = 0.;
            let mut square = 0.;
            for (a, c) in shell.exponents.iter().zip(&shell.coefficients) {
                radial += c * norm(*a) * (-a * r2).exp();
                for (b, e) in shell.exponents.iter().zip(&shell.coefficients) {
                    square += c * e * norm(*a) * norm(*b) * overlap(a + b);
                }
            }
            let radial = radial / square.sqrt();
            if shell.l == 0 {
                out.push(radial);
            } else {
                out.extend(d.iter().map(|x| x * radial));
            }
        }
        out
    }

    /// `sum_i weight(orbital_i) * psi_i(point)^2`.
    fn density_at(&self, point: [f64; 3], weight: impl Fn(&Orbital) -> f64) -> f64 {
        let basis = self.basis_at(point);
        let mut sum = 0.;
        for orbital in &self.orbitals {
            let weight = weight(orbital);
            if weight != 0. {
                assert_eq!(orbital.coefficients.len(), basis.len());
                let mut psi = 0.;
                for (c, phi) in orbital.coefficients.iter().zip(&basis) {
                    psi += c * phi;
                }
                sum += weight * psi * psi;
            }
        }
        sum
    }

    fn orbital_at(&self, index: usize, point: [f64; 3]) -> f64 {
        let mut psi = 0.;
        for (c, phi) in self.orbitals[index]
            .coefficients
            .iter()
            .zip(self.basis_at(point))
        {
            psi += c * phi;
        }
        psi
    }

    /// The file's own electron count on a box `padding` Bohr past the atoms.
    fn electrons(&self, padding: f64, weight: impl Fn(&Orbital) -> f64) -> f64 {
        self.moments(padding, weight)[0]
    }

    /// Riemann sums of the file's own density, and of each coordinate times
    /// it, on a box `padding` Bohr past the atoms — wide enough, unlike a
    /// cube's three, to hold a valence tail.
    fn moments(&self, padding: f64, weight: impl Fn(&Orbital) -> f64) -> [f64; 4] {
        let step = 0.2;
        let low: [f64; 3] = std::array::from_fn(|k| {
            self.atoms.iter().map(|a| a.2[k]).fold(f64::MAX, f64::min) - padding
        });
        let high: [f64; 3] = std::array::from_fn(|k| {
            self.atoms.iter().map(|a| a.2[k]).fold(f64::MIN, f64::max) + padding
        });
        // Points at `low + step * i` until the far face is reached.
        let counts: [usize; 3] = std::array::from_fn(|k| {
            let mut count = 1;
            while low[k] + step * (count - 1) as f64 <= high[k] {
                count += 1;
            }
            count
        });
        let mut sums = [0.; 4];
        for ix in 0..counts[0] {
            for iy in 0..counts[1] {
                for iz in 0..counts[2] {
                    let point = [
                        low[0] + step * ix as f64,
                        low[1] + step * iy as f64,
                        low[2] + step * iz as f64,
                    ];
                    let rho = self.density_at(point, &weight);
                    sums[0] += rho;
                    for axis in 0..3 {
                        sums[axis + 1] += point[axis] * rho;
                    }
                }
            }
        }
        sums.map(|sum| sum * step.powi(3))
    }
}

/// A cube prints six significant digits, so two evaluations of one field
/// agree to a few parts in a million of the value, and no better.
fn assert_same_field(cube: &Cube, reference: impl Fn([f64; 3]) -> f64, what: &str) {
    let floor = 1e-9 + 2e-6 * cube.peak();
    // Every seventh point of the flat order still visits every plane.
    for i in (0..cube.values.len()).step_by(7) {
        let (got, want) = (cube.values[i], reference(cube.point(i)));
        assert!(
            (got - want).abs() <= floor + 2e-5 * want.abs(),
            "{what}: point {i} is {got:e} in the cube and {want:e} from the reference"
        );
    }
}

fn occupation(orbital: &Orbital) -> f64 {
    orbital.occupation
}

/// Occupations are written as exact 2/1/0 literals, so their sums are exact.
fn exactly(sum: f64, want: f64) {
    assert_eq!(sum.to_bits(), want.to_bits(), "{sum} is not {want}");
}

/// The Molden file names the valence model in its own words.
fn assert_hcl_molden_names_the_valence_model(molden: &Molden) {
    assert!(
        molden
            .title
            .contains("8 valence electrons (4 alpha, 4 beta)")
    );
    assert!(molden.title.contains("10 core electrons are replaced"));
    assert_eq!(
        molden
            .atoms
            .iter()
            .map(|a| (a.0.as_str(), a.1))
            .collect::<Vec<_>>(),
        [("H", 1), ("Cl", 17)]
    );
    assert_eq!(molden.pseudo, [("H".into(), 1, 1), ("Cl".into(), 2, 7)]);
    assert_eq!(molden.orbitals.len(), 10);
    assert!(molden.orbitals.iter().all(|o| o.spin == "Alpha"));
    exactly(molden.orbitals.iter().map(occupation).sum(), 8.);
    assert!(
        molden
            .orbitals
            .windows(2)
            .all(|w| w[0].energy <= w[1].energy)
    );
}

/// The density cube is the function the Molden orbitals imply, though it
/// never saw an orbital.
fn assert_hcl_density_is_the_valence_density(density: &Cube, molden: &Molden) {
    assert!(
        density
            .subtitle
            .starts_with("electron density, e/bohr^3; paired ECP valence")
    );
    assert!(
        density
            .subtitle
            .contains("the 10 core electrons replaced by the potential are absent")
    );
    // The count is the field's over all space; the line does not claim it of
    // the box, which the sum below shows holds a little less.
    assert!(density.subtitle.contains(
        "the field integrates to 8 valence electrons over all space and this box may cut its tail"
    ));
    assert!(
        density
            .subtitle
            .contains("inside the core radii this is not the all-electron density")
    );
    assert_same_field(density, |p| molden.density_at(p, occupation), "density");
    // The cube's own three-bohr box cuts a little of the valence tail.
    let inside = density.integral(|_, rho| rho);
    assert!(inside < 8. && inside > 7.8, "{inside}");
}

#[test]
fn the_paired_density_orbitals_and_molden_are_valence_only_and_agree() {
    // The request shipped as the manual's example: HCl, chlorine's ten core
    // electrons replaced, a dipole and four cubes and the Molden file asked for.
    let example: Value =
        serde_json::from_str(include_str!("../../doc/examples/ecp-hcl-exports.json")).unwrap();
    let asked = hcl(
        "ECP-RHF",
        json!({"prop":"dipole","cubes":["density","homo","lumo","mo:1"],"molden":true}),
    );
    assert_eq!(
        serde_json::to_value(spec(&example)).unwrap(),
        serde_json::to_value(spec(&asked)).unwrap()
    );
    let (result, files) = exported(&example);
    let plan = &result.ecp.as_ref().unwrap().plan;
    assert_eq!(
        (plan.physical_electrons, plan.removed_core_electrons),
        (18, 10)
    );
    assert_eq!((plan.alpha_electrons, plan.beta_electrons), (4, 4));
    assert_eq!(plan.effective_charges, [1, 7]);
    assert!(result.plan.rationale.contains("valence pseudo-reference"));

    let names: Vec<&str> = files.cubes.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["density.cube", "homo.cube", "lumo.cube", "mo-1.cube"]
    );
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    let molden = Molden::parse(files.molden.as_deref().unwrap());

    assert_hcl_molden_names_the_valence_model(&molden);

    // Its orbitals, read back and squared, hold the valence electrons and no
    // more: eight on a box that contains them, where eighteen would be the
    // physical count and the answer a core-bearing density gives.
    let moments = molden.moments(9., occupation);
    assert!((moments[0] - 8.).abs() < 1e-4, "{}", moments[0]);

    let density = &cubes[0];
    assert_hcl_density_is_the_valence_density(density, &molden);

    // Atom records: the element, then the charge the valence density balances.
    for cube in &cubes {
        let records: Vec<(u32, f64)> = cube.atoms.iter().map(|a| (a.0, a.1)).collect();
        assert_eq!(records, [(1, 1.), (17, 7.)]);
        assert!(cube.subtitle.contains("then the effective ion charge"));
    }
    // With those charges, the density this cube was just shown to hold has
    // the dipole the job reports. The cube's box cuts the valence tail, so the
    // moment is taken of the same function on the wide box, where it is
    // neutral and the origin drops out. With the nuclear charge in that column
    // chlorine would add ten electrons' worth of moment, 24 e bohr.
    let reported = result.ecp.as_ref().unwrap().dipole.as_ref().unwrap();
    assert!((reported.electron_count - 8.).abs() < 1e-8);
    for axis in 0..3 {
        let ions: f64 = density.atoms.iter().map(|a| a.1 * a.2[axis]).sum();
        let moment = ions - moments[axis + 1];
        assert!(
            (moment - reported.au[axis]).abs() < 1e-4,
            "axis {axis}: {moment} from the files, {} reported",
            reported.au[axis]
        );
    }

    // Orbital cubes are valence pseudo-orbitals numbered within the valence
    // set: mo:1 is the file's first orbital, the HOMO its fourth.
    for (cube, index, word) in [
        (&cubes[1], 3, "molecular orbital 4 (occupied)"),
        (&cubes[2], 4, "molecular orbital 5 (virtual)"),
        (&cubes[3], 0, "molecular orbital 1 (occupied)"),
    ] {
        assert!(cube.subtitle.starts_with(word), "{}", cube.subtitle);
        assert!(cube.subtitle.contains("numbered within the valence set"));
        assert!(cube.subtitle.contains("have no orbitals here"));
        assert_same_field(cube, |p| molden.orbital_at(index, p), word);
    }
}

/// A chlorine atom through the plain pair: seven valence electrons, one
/// unpaired. A functional makes it a Kohn-Sham job on a small grid.
fn chlorine(method: &str, functional: Option<&str>, cubes: &Value) -> Exports {
    let mut value = job(
        "Cl 0 0 0",
        2,
        method,
        "LANL2DZ",
        json!({"cubes":cubes,"molden":true}),
    );
    if let Some(functional) = functional {
        value["method"]["functional"] = json!(functional);
        value["engine"] = json!({"grid":{"radial":40,"angular_degree":17}});
    }
    let (result, files) = exported(&value);
    let record = result.ecp.as_ref().unwrap();
    assert_eq!(record.ks.is_some(), functional.is_some());
    assert_eq!(
        (record.plan.alpha_electrons, record.plan.beta_electrons),
        (4, 3)
    );
    files
}

#[test]
fn open_shell_paired_fields_carry_the_spin_their_names_claim() {
    let spin_labelled = || {
        json!([
            "density",
            "spin-density",
            "alpha-homo",
            "beta-homo",
            "beta:1"
        ])
    };
    for (method, functional, cubes) in [
        ("ECP-UHF", None, spin_labelled()),
        // The Kohn-Sham pair of spin densities goes through the same exact
        // symmetry check and the same unrestricted naming as the HF pair.
        ("ECP-UKS", Some("PBE"), spin_labelled()),
        (
            "ECP-ROHF",
            None,
            json!(["density", "spin-density", "alpha-homo", "beta-homo", "mo:1"]),
        ),
    ] {
        let files = chlorine(method, functional, &cubes);
        let cubes: Vec<Cube> = files
            .cubes
            .iter()
            .map(|c| Cube::parse(&c.contents))
            .collect();
        let molden = Molden::parse(files.molden.as_deref().unwrap());
        assert!(
            molden
                .title
                .contains("7 valence electrons (4 alpha, 3 beta)")
        );
        assert_eq!(molden.pseudo, [("Cl".into(), 1, 7)]);

        // Per-orbital alpha and beta weights, read from the file's own
        // occupation rows: one row of 2/1/0, or two rows of 1/0.
        let unrestricted = method != "ECP-ROHF";
        let alpha = |o: &Orbital| match (unrestricted, o.spin.as_str()) {
            (true, "Alpha") => o.occupation,
            (true, _) => 0.,
            (false, _) => o.occupation.min(1.),
        };
        let beta = |o: &Orbital| match (unrestricted, o.spin.as_str()) {
            (true, "Beta") => o.occupation,
            (true, _) => 0.,
            (false, _) => (o.occupation - 1.).max(0.),
        };
        exactly(molden.orbitals.iter().map(alpha).sum(), 4.);
        exactly(molden.orbitals.iter().map(beta).sum(), 3.);
        if unrestricted {
            assert_eq!(molden.orbitals.len(), 16);
        } else {
            let row: Vec<f64> = molden.orbitals.iter().map(occupation).collect();
            assert_eq!(row, [2., 2., 2., 1., 0., 0., 0., 0.]);
        }
        let total = molden.electrons(9., |o| alpha(o) + beta(o));
        let unpaired = molden.electrons(9., |o| alpha(o) - beta(o));
        assert!((total - 7.).abs() < 1e-4, "{method}: {total}");
        assert!((unpaired - 1.).abs() < 1e-4, "{method}: {unpaired}");

        assert_same_field(
            &cubes[0],
            |p| molden.density_at(p, |o| alpha(o) + beta(o)),
            "density",
        );
        assert!(
            cubes[1]
                .subtitle
                .contains("valence pseudo-orbital spin density")
        );
        assert_same_field(
            &cubes[1],
            |p| molden.density_at(p, |o| alpha(o) - beta(o)),
            "spin density",
        );
        // The last occupied orbital of each spin, found from the file's rows.
        let last = |weight: &dyn Fn(&Orbital) -> f64| {
            molden
                .orbitals
                .iter()
                .rposition(|o| weight(o) > 0.)
                .unwrap()
        };
        assert_same_field(
            &cubes[2],
            |p| molden.orbital_at(last(&alpha), p),
            "alpha HOMO",
        );
        assert_same_field(
            &cubes[3],
            |p| molden.orbital_at(last(&beta), p),
            "beta HOMO",
        );
        let first_beta = if unrestricted { 8 } else { 0 };
        assert_same_field(&cubes[4], |p| molden.orbital_at(first_beta, p), "first");
        for cube in &cubes {
            assert_eq!((cube.atoms[0].0, cube.atoms[0].1), (17, 7.));
        }
    }
}

#[test]
fn with_no_core_to_remove_the_paired_route_writes_the_ordinary_fields_and_says_so() {
    let geom = "H 0 0 0\nH 0 0 0.74";
    let task = json!({"cubes":["density","homo"],"molden":true});
    let (paired, paired_files) = exported(&job(geom, 1, "ECP-RHF", "LANL2DZ+6-31G", task.clone()));
    assert_eq!(paired.ecp.as_ref().unwrap().plan.removed_core_electrons, 0);
    let ordinary = spec(&job(geom, 1, "RHF", "6-31G", task));
    let (plain, plain_files) = execute_with_exports(&Ctx::new(), &ordinary).unwrap();
    assert_ne!(plain.status, Status::Fail, "{:?}", plain.error);
    assert!((paired.energy.total - plain.energy.total).abs() < 1e-8);

    for (ours, theirs) in paired_files.cubes.iter().zip(&plain_files.cubes) {
        assert_eq!(ours.name, theirs.name);
        let (ours, theirs) = (Cube::parse(&ours.contents), Cube::parse(&theirs.contents));
        // The comment line does not describe a core that is not there: it
        // extends the ordinary line by saying the file is all-electron.
        let said = ours
            .subtitle
            .strip_prefix(theirs.subtitle.as_str())
            .unwrap();
        assert!(said.starts_with("; paired ECP route with no core electrons replaced"));
        assert!(said.contains("all-electron"), "{said}");
        assert!(said.ends_with("here the full nuclear charge"), "{said}");
        for word in ["pseudo", "absent", "core radii"] {
            assert!(!said.contains(word), "{word:?} in {said}");
        }
        // The grid and, with nothing removed, the atom records are identical.
        assert_eq!(
            (ours.counts, ours.origin, ours.spacing),
            (theirs.counts, theirs.origin, theirs.spacing)
        );
        assert_eq!(ours.atoms, theirs.atoms);
        // An orbital is defined up to a sign; the two solvers need not agree
        // on it, so the larger of the two overlaps decides.
        let sign = if ours.name_is_orbital() {
            ours.values
                .iter()
                .zip(&theirs.values)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .signum()
        } else {
            1.
        };
        let floor = 2e-6 * theirs.peak();
        for (a, b) in ours.values.iter().zip(&theirs.values) {
            assert!(
                (sign * a - b).abs() <= floor + 2e-5 * b.abs(),
                "{a:e} {b:e}"
            );
        }
    }
    let ours = Molden::parse(paired_files.molden.as_deref().unwrap());
    let theirs = Molden::parse(plain_files.molden.as_deref().unwrap());
    assert_eq!(ours.gto, theirs.gto);
    assert_eq!(ours.atoms, theirs.atoms);
    assert_eq!(ours.pseudo, [("H".into(), 1, 1), ("H".into(), 2, 1)]);
    assert!(theirs.pseudo.is_empty());
    // The title differs, as the `[Pseudo]` section does, and neither claims
    // a replaced core.
    assert!(
        ours.title
            .contains("2 valence electrons (1 alpha, 1 beta); no core electrons are replaced")
    );
    assert!(
        ours.title
            .contains("all-electron orbitals of the pair's basis")
    );
    assert!(!ours.title.contains("pseudo-orbitals"));
    assert_eq!(ours.orbitals.len(), theirs.orbitals.len());
    for (a, b) in ours.orbitals.iter().zip(&theirs.orbitals) {
        assert_eq!(
            (a.spin.as_str(), a.occupation),
            (b.spin.as_str(), b.occupation)
        );
        assert!(
            (a.energy - b.energy).abs() < 1e-7,
            "{} {}",
            a.energy,
            b.energy
        );
        let sign = a
            .coefficients
            .iter()
            .zip(&b.coefficients)
            .map(|(x, y)| x * y)
            .sum::<f64>()
            .signum();
        for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
            assert!((sign * x - y).abs() < 1e-6, "{x} {y}");
        }
    }
}

impl Cube {
    /// Whether the shared renderer's comment line names an orbital.
    fn name_is_orbital(&self) -> bool {
        self.subtitle.contains("molecular orbital")
    }
}

#[test]
fn a_paired_kohn_sham_reference_exports_its_one_doubly_occupied_set() {
    let mut value = hcl(
        "ECP-RKS",
        json!({"cubes":["density","spin-density","homo"],"molden":true}),
    );
    value["method"]["functional"] = json!("SVWN");
    value["engine"] = json!({"grid":{"radial":40,"angular_degree":17}});
    let (_, files) = exported(&value);
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    let molden = Molden::parse(files.molden.as_deref().unwrap());
    exactly(molden.orbitals.iter().map(occupation).sum(), 8.);
    assert!(molden.orbitals.iter().all(|o| o.spin == "Alpha"));
    assert_same_field(&cubes[0], |p| molden.density_at(p, occupation), "density");
    assert!(cubes[1].values.iter().all(|v| v.to_bits() == 0));
    assert_same_field(&cubes[2], |p| molden.orbital_at(3, p), "HOMO");
}

fn molecule(geom: &str, mult: u32) -> Molecule {
    io::parse(geom, io::Format::classify(geom).unwrap(), 0, mult).unwrap()
}

/// The picture-changed scalar field of `matrix` on the default cube grid,
/// from the property evaluator called directly on a state converged here.
fn picture_changed(
    ctx: &Ctx,
    mol: &Molecule,
    h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    matrix: &qemicore_tensor::dense::Matrix<f64>,
) -> Vec<f64> {
    let gaussian = Gaussian::new(ctx, h.expansion.basis()).unwrap();
    let sampler = Density::new(ctx, h, &gaussian, matrix).unwrap();
    let grid = CubeGrid::around(mol, DEFAULT_SPACING, DEFAULT_PADDING).unwrap();
    let points: Vec<Point> = grid
        .points()
        .iter()
        .map(|p| Point::bohr(p[0], p[1], p[2]))
        .collect();
    let mut values = vec![0.; points.len()];
    sampler.density_into(ctx, &points, &mut values).unwrap();
    values
}

/// The scalar restricted-kinetic-balance density of `matrix` at every point of
/// `cube`, by this file's own arithmetic.
///
/// With `L` and `K` the Hamiltonian's large- and small-component lifts from
/// contracted coefficients to its primitive basis,
/// `rho = sum_ij P_ij (a_i a_j + sum_d b_di b_dj / 4c^2)`, where `a = L^T phi`
/// and `b_d = K^T d(phi)/dx_d`. The primitives are normalized Cartesian `s`
/// and `p` Gaussians written out here with their gradients, at positions read
/// from the cube's own header, so nothing of the evaluator that drew the file
/// is reused: not its basis functions, its derivatives, its contraction order
/// or its grid walk. The lifts come from a state the caller converged.
fn scalar_rkb_density(
    cube: &Cube,
    h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    matrix: &qemicore_tensor::dense::Matrix<f64>,
) -> Vec<f64> {
    // The speed of light in atomic units, CODATA 2018.
    const C: f64 = 137.035_999_084;
    let shells = &h.expansion.basis().shells;
    let (large, small) = (&h.large_component, &h.small_component);
    let columns = matrix.rows();
    assert_eq!((large.cols(), small.cols()), (columns, columns));
    let mut out = Vec::with_capacity(cube.values.len());
    for index in 0..cube.values.len() {
        let point = cube.point(index);
        // One row per primitive function: its value, then its gradient.
        let mut primitives: Vec<[f64; 4]> = Vec::with_capacity(large.rows());
        for shell in shells {
            assert_eq!(shell.exponents.len(), 1, "a primitive basis");
            let a = shell.exponents[0];
            let d = [
                point[0] - shell.center.x,
                point[1] - shell.center.y,
                point[2] - shell.center.z,
            ];
            let r2 = d.iter().map(|x| x * x).sum::<f64>();
            let s = (2. * a / std::f64::consts::PI).powf(0.75) * (-a * r2).exp();
            match shell.l {
                0 => primitives.push([
                    s,
                    -2. * a * d[0] * s,
                    -2. * a * d[1] * s,
                    -2. * a * d[2] * s,
                ]),
                1 => {
                    let p = s * (4. * a).sqrt();
                    for k in 0..3 {
                        let mut row = [d[k] * p, 0., 0., 0.];
                        for m in 0..3 {
                            let delta = if m == k { 1. } else { 0. };
                            row[1 + m] = (delta - 2. * a * d[k] * d[m]) * p;
                        }
                        primitives.push(row);
                    }
                }
                other => panic!("this formula is written out for s and p, not l = {other}"),
            }
        }
        assert_eq!(primitives.len(), large.rows());
        // Per contracted function: the large channel and three small ones.
        let mut channels = vec![[0.; 4]; columns];
        for (column, channel) in channels.iter_mut().enumerate() {
            for (row, primitive) in primitives.iter().enumerate() {
                channel[0] += large.get(row, column) * primitive[0];
                for axis in 1..4 {
                    channel[axis] += small.get(row, column) * primitive[axis];
                }
            }
        }
        let mut rho = 0.;
        for (i, left) in channels.iter().enumerate() {
            for (j, right) in channels.iter().enumerate() {
                let mut pair = left[0] * right[0];
                for axis in 1..4 {
                    pair += left[axis] * right[axis] / (4. * C * C);
                }
                rho += matrix.get(i, j) * pair;
            }
        }
        out.push(rho);
    }
    out
}

/// Away from a nucleus the picture change is invisible at this precision, so
/// a picture-changed cube must there be the density the Molden orbitals imply.
fn assert_far_field(cube: &Cube, molden: &Molden, weight: impl Fn(&Orbital) -> f64, what: &str) {
    let mut seen = 0;
    for i in (0..cube.values.len()).step_by(11) {
        let point = cube.point(i);
        if point.iter().map(|c| c * c).sum::<f64>() > 1. {
            let want = molden.density_at(point, &weight);
            assert!(
                (cube.values[i] - want).abs() <= 1e-3 * want.abs() + 1e-7,
                "{what}: {} in the cube and {want} from the orbitals at {point:?}",
                cube.values[i]
            );
            seen += 1;
        }
    }
    assert!(seen > 1000, "{what}: only {seen} points compared");
}

fn assert_same_values(cube: &Cube, reference: &[f64], what: &str) {
    assert_eq!(cube.values.len(), reference.len());
    let floor = 1e-12 + 2e-6 * cube.peak();
    for (i, (got, want)) in cube.values.iter().zip(reference).enumerate() {
        assert!(
            (got - want).abs() <= floor + 2e-5 * want.abs(),
            "{what}: point {i} is {got:e} in the cube and {want:e} from the evaluator"
        );
    }
}

#[test]
fn the_x2c_density_cube_is_the_picture_changed_density_and_says_so() {
    // The request shipped as the manual's example.
    let geom = "Ne 0 0 0";
    let example = serde_json::to_value(
        JobSpec::from_toml(include_str!("../../doc/examples/x2c-ne-exports.toml")).unwrap(),
    )
    .unwrap();
    let asked = spec(&job(
        geom,
        1,
        "X2C-RHF",
        "STO-3G",
        json!({"cubes":["density","spin-density","homo","mo:1"],"molden":true}),
    ));
    assert_eq!(example, serde_json::to_value(&asked).unwrap());
    let (result, files) = exported(&example);
    assert!(
        result
            .plan
            .rationale
            .contains("picture-changed scalar density")
    );
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    let molden = Molden::parse(files.molden.as_deref().unwrap());

    // The evaluator the Bader route samples, on an X2C state converged here.
    let ctx = Ctx::new();
    let mol = molecule(geom, 1);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let state = native::run_rhf_with_nuclei(
        &ctx,
        &mol,
        &basis,
        Settings::default(),
        &NuclearModel::Point,
    )
    .unwrap();
    assert_eq!(
        state.energy_total().to_bits(),
        result.energy.total.to_bits()
    );
    let reference = picture_changed(&ctx, &mol, &state.hamiltonian, state.density());
    let density = &cubes[0];
    assert!(
        density
            .subtitle
            .contains("picture-changed scalar density at fixed decoupling")
    );
    assert!(
        density
            .subtitle
            .contains("not the untransformed two-component AO density")
    );
    assert_same_values(density, &reference, "density");
    // And it is that field: the scalar formula written out in this file, on
    // the same state, gives the cube.
    let formula = scalar_rkb_density(density, &state.hamiltonian, state.density());
    assert_same_values(density, &formula, "density by the formula");

    // It is not the untransformed density. The file's own orbitals give that
    // one, and the two part company where the picture change acts — at the
    // nucleus, by far more than a cube's six digits — and nowhere else.
    let nucleus = (0..density.values.len())
        .find(|&i| density.point(i).iter().all(|c| c.abs() < 1e-9))
        .expect("the default grid has a point on the atom");
    let untransformed = molden.density_at([0.; 3], occupation);
    let shift = (density.values[nucleus] - untransformed) / untransformed;
    assert!(shift.abs() > 1e-3 && shift.abs() < 0.1, "{shift}");
    assert!((formula[nucleus] - untransformed).abs() > 1e-3 * untransformed);
    assert_far_field(density, &molden, occupation, "density");
    exactly(molden.orbitals.iter().map(occupation).sum(), 10.);
    assert!(molden.title.contains("not four-component spinors"));
    assert!(molden.title.contains("without picture change"));
    assert!(molden.pseudo.is_empty());
    assert_eq!(density.atoms, [(10, 10., [0.; 3])]);

    // A closed shell has no spin density, exactly.
    assert!(cubes[1].subtitle.contains("exactly zero"));
    assert!(cubes[1].values.iter().all(|v| v.to_bits() == 0));
    // Orbital cubes are the file's orbitals, and say they are the other picture.
    for (cube, index) in [(&cubes[2], 4), (&cubes[3], 0)] {
        assert!(cube.subtitle.contains("without picture change"));
        assert!(
            cube.subtitle
                .contains("do not sum to the picture-changed density.cube")
        );
        assert_same_field(cube, |p| molden.orbital_at(index, p), "orbital");
    }
}

#[test]
fn the_x2c_density_cube_holds_every_electron() {
    // Helium in a split-valence basis: tight enough to sit inside the box and
    // smooth enough for its grid, so the sum is the count to better than a
    // part in a thousand. (A heavier atom's core is sharper than the default
    // spacing, and a Riemann sum of any all-electron cube overcounts it.)
    for (method, extra) in [
        ("X2C-RHF", json!({})),
        ("X2C-RKS", json!({"functional":"PBE"})),
        // An explicit finite nucleus changes the Hamiltonian, not the count.
        (
            "X2C-UHF",
            json!({"nuclei":{"model":"gaussian","rms_radii_bohr":[3.2e-5]}}),
        ),
    ] {
        let mut value = job("He 0 0 0", 1, method, "6-31G", json!({"cubes":["density"]}));
        for (key, item) in extra.as_object().unwrap() {
            value["method"][key] = item.clone();
        }
        let (_, files) = exported(&value);
        let density = Cube::parse(&files.cubes[0].contents);
        let electrons = density.integral(|_, rho| rho);
        assert!((electrons - 2.).abs() < 1e-3, "{method}: {electrons}");
        assert!(density.values.iter().all(|v| *v >= 0.));
    }
}

#[test]
fn x2c_files_accompany_a_bader_request_without_changing_either() {
    // The Bader populations and the density cube sample one field. Asking for
    // both gives the files of the job without the populations, byte for byte,
    // and the populations of the job without the files.
    let bader = json!({"spacing":0.7,"padding":2.1,"association_radius":0.5});
    let task = |files: bool, populations: bool| {
        let mut task = json!({});
        if files {
            task["cubes"] = json!(["density", "homo"]);
            task["molden"] = json!(true);
        }
        if populations {
            task["charges"] = json!("bader");
            task["bader"] = bader.clone();
        }
        job("He 0 0 0", 1, "X2C-RHF", "STO-3G", task)
    };
    let (both, files) = exported(&task(true, true));
    let (_, alone) = exported(&task(true, false));
    let (populations, none) = exported(&task(false, true));
    assert_eq!(files, alone);
    assert_eq!(none, Exports::default());
    let record = |result: &CalcResult| {
        serde_json::to_value(result.x2c.as_ref().unwrap().bader.as_ref().unwrap()).unwrap()
    };
    assert_eq!(record(&both), record(&populations));
    assert_eq!(
        both.energy.total.to_bits(),
        populations.energy.total.to_bits()
    );
}

#[test]
fn open_shell_x2c_fields_are_the_picture_changed_spin_channels() {
    let geom = "Li 0 0 0";
    let ctx = Ctx::new();
    let mol = molecule(geom, 2);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let state = native::run_uhf_with_nuclei(
        &ctx,
        &mol,
        &basis,
        Settings::default(),
        &NuclearModel::Point,
    )
    .unwrap();
    let (alpha, beta) = (&state.alpha().density, &state.beta().density);
    let total = picture_changed(
        &ctx,
        &mol,
        &state.hamiltonian,
        &alpha.axpy(1., beta).unwrap(),
    );
    let spin = picture_changed(
        &ctx,
        &mol,
        &state.hamiltonian,
        &alpha.axpy(-1., beta).unwrap(),
    );

    let (result, files) = exported(&job(
        geom,
        2,
        "X2C-UHF",
        "STO-3G",
        json!({"cubes":["spin-density","density","alpha-homo","beta-lumo","alpha:1"],"molden":true}),
    ));
    assert_eq!(
        state.energy_total().to_bits(),
        result.energy.total.to_bits()
    );
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    let names: Vec<&str> = files.cubes.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names[..2], ["spin-density.cube", "density.cube"]);
    assert!(
        cubes[0]
            .subtitle
            .contains("not a four-component spin observable")
    );
    assert_same_values(&cubes[0], &spin, "spin density");
    assert_same_values(&cubes[1], &total, "density");
    // The same two fields from the formula written out in this file.
    let h = &state.hamiltonian;
    assert_same_values(
        &cubes[0],
        &scalar_rkb_density(&cubes[0], h, &alpha.axpy(-1., beta).unwrap()),
        "spin density by the formula",
    );
    assert_same_values(
        &cubes[1],
        &scalar_rkb_density(&cubes[1], h, &alpha.axpy(1., beta).unwrap()),
        "density by the formula",
    );

    let molden = Molden::parse(files.molden.as_deref().unwrap());
    // Beyond a bohr both are what the file's own orbitals give, each spin
    // weighted by its own occupation row; the spin channel is signed.
    let signed = |o: &Orbital| match o.spin.as_str() {
        "Alpha" => o.occupation,
        _ => -o.occupation,
    };
    assert_far_field(&cubes[0], &molden, signed, "spin density");
    assert_far_field(&cubes[1], &molden, occupation, "density");
    let spins: Vec<&str> = molden.orbitals.iter().map(|o| o.spin.as_str()).collect();
    assert_eq!(spins[..5], ["Alpha"; 5]);
    assert_eq!(spins[5..], ["Beta"; 5]);
    let row: Vec<f64> = molden.orbitals.iter().map(occupation).collect();
    assert_eq!(row, [1., 1., 0., 0., 0., 1., 0., 0., 0., 0.]);
    for (cube, index, word) in [
        (&cubes[2], 1, "alpha molecular orbital 2 (occupied)"),
        (&cubes[3], 6, "beta molecular orbital 2 (virtual)"),
        (&cubes[4], 0, "alpha molecular orbital 1 (occupied)"),
    ] {
        assert!(cube.subtitle.starts_with(word), "{}", cube.subtitle);
        assert!(cube.subtitle.contains("without picture change"));
        assert_same_field(cube, |p| molden.orbital_at(index, p), word);
    }
}

#[test]
fn restricted_open_x2c_fields_name_the_one_shared_set() {
    let geom = "Li 0 0 0";
    let ctx = Ctx::new();
    let mol = molecule(geom, 2);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    // The restricted open-shell reference: one shared set, 2/1/0.
    let (_, files) = exported(&job(
        geom,
        2,
        "X2C-ROHF",
        "STO-3G",
        json!({"cubes":["mo:2","beta-homo","spin-density"],"molden":true}),
    ));
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    let molden = Molden::parse(files.molden.as_deref().unwrap());
    let row: Vec<f64> = molden.orbitals.iter().map(occupation).collect();
    assert_eq!(row, [2., 1., 0., 0., 0.]);
    assert!(
        cubes[0]
            .subtitle
            .contains("ROHF spatial orbital 2 (singly occupied)")
    );
    assert_same_field(&cubes[0], |p| molden.orbital_at(1, p), "open shell");
    assert!(
        cubes[1]
            .subtitle
            .starts_with("beta HOMO: ROHF spatial orbital 1")
    );
    assert_same_field(&cubes[1], |p| molden.orbital_at(0, p), "beta HOMO");
    let rohf = native::run_rohf_with_nuclei(
        &ctx,
        &mol,
        &basis,
        Settings::default(),
        qemicore_scf::rohf::Convention::default(),
        &NuclearModel::Point,
    )
    .unwrap();
    let spin = picture_changed(
        &ctx,
        &mol,
        &rohf.hamiltonian,
        &rohf.density_alpha().axpy(-1., rohf.density_beta()).unwrap(),
    );
    assert_same_values(&cubes[2], &spin, "ROHF spin density");
    assert_same_values(
        &cubes[2],
        &scalar_rkb_density(
            &cubes[2],
            &rohf.hamiltonian,
            &rohf.density_alpha().axpy(-1., rohf.density_beta()).unwrap(),
        ),
        "ROHF spin density by the formula",
    );
    // The one singly occupied orbital of the shared set carries the spin.
    assert_far_field(
        &cubes[2],
        &molden,
        |o| o.occupation.min(1.) - (o.occupation - 1.).max(0.),
        "ROHF spin density",
    );
}

#[test]
fn an_x2c_kohn_sham_pair_exports_the_same_picture_changed_channels() {
    // The unrestricted Kohn-Sham state is a pair of spin channels from another
    // solver; its densities go through the same exact-symmetry check and the
    // same sampler as the Hartree-Fock pair, and must give the same fields.
    let geom = "Li 0 0 0";
    let mut value = job(
        geom,
        2,
        "X2C-UKS",
        "STO-3G",
        json!({"cubes":["spin-density","density","alpha-homo","beta-lumo"],"molden":true}),
    );
    value["method"]["functional"] = json!("PBE");
    value["engine"] = json!({"grid":{"preset":"coarse"}});
    let (result, files) = exported(&value);
    assert!(result.x2c.as_ref().unwrap().plan.ks.is_some());

    let ctx = Ctx::new();
    let mol = molecule(geom, 2);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = qemicore_dft::x2c::run(
        &ctx,
        &mol,
        &basis,
        Settings::default(),
        qemicore_dft::x2c::Spin::Unrestricted,
        Box::new(qemicore_dft::functional::pbe::Pbe),
        qemicore_dft::grid::GridSettings::coarse(),
    )
    .unwrap();
    let state = &reference.state;
    assert_eq!(
        state.energy_total().to_bits(),
        result.energy.total.to_bits()
    );
    let (alpha, beta) = (&state.alpha().density, &state.beta().density);
    let cubes: Vec<Cube> = files
        .cubes
        .iter()
        .map(|c| Cube::parse(&c.contents))
        .collect();
    assert!(
        cubes[0]
            .subtitle
            .contains("not a four-component spin observable")
    );
    assert!(
        cubes[1]
            .subtitle
            .contains("picture-changed scalar density at fixed decoupling")
    );
    assert_same_values(
        &cubes[0],
        &scalar_rkb_density(
            &cubes[0],
            &state.hamiltonian,
            &alpha.axpy(-1., beta).unwrap(),
        ),
        "UKS spin density by the formula",
    );
    assert_same_values(
        &cubes[1],
        &scalar_rkb_density(
            &cubes[1],
            &state.hamiltonian,
            &alpha.axpy(1., beta).unwrap(),
        ),
        "UKS density by the formula",
    );

    let molden = Molden::parse(files.molden.as_deref().unwrap());
    let spins: Vec<&str> = molden.orbitals.iter().map(|o| o.spin.as_str()).collect();
    assert_eq!(spins[..5], ["Alpha"; 5]);
    assert_eq!(spins[5..], ["Beta"; 5]);
    let row: Vec<f64> = molden.orbitals.iter().map(occupation).collect();
    assert_eq!(row, [1., 1., 0., 0., 0., 1., 0., 0., 0., 0.]);
    let signed = |o: &Orbital| match o.spin.as_str() {
        "Alpha" => o.occupation,
        _ => -o.occupation,
    };
    assert_far_field(&cubes[0], &molden, signed, "UKS spin density");
    assert_far_field(&cubes[1], &molden, occupation, "UKS density");
    for (cube, index, word) in [
        (&cubes[2], 1, "alpha molecular orbital 2 (occupied)"),
        (&cubes[3], 6, "beta molecular orbital 2 (virtual)"),
    ] {
        assert!(cube.subtitle.starts_with(word), "{}", cube.subtitle);
        assert!(cube.subtitle.contains("without picture change"));
        assert_same_field(cube, |p| molden.orbital_at(index, p), word);
    }
}

#[test]
fn the_moments_of_an_x2c_density_cube_are_the_ones_the_job_reports() {
    // Hydrogen fluoride with fluorine on a grid point at the origin. A Riemann
    // sum on a 0.2-bohr grid overcounts fluorine's sharp core, but that excess
    // sits symmetrically about the origin and carries no first moment there,
    // and what the three-bohr box cuts of the tail is below the tolerance
    // used here. So the moment of the cube against the nuclear
    // charges in its own atom records is the job's dipole, a number the job
    // got from operator integrals and no grid.
    let (result, files) = exported(&job(
        "F 0 0 0\nH 0 0 0.92",
        1,
        "X2C-RHF",
        "6-31G",
        json!({"prop":"dipole","cubes":["density"],"molden":true}),
    ));
    let density = Cube::parse(&files.cubes[0].contents);
    assert!(
        density
            .subtitle
            .contains("picture-changed scalar density at fixed decoupling")
    );
    assert_eq!(density.atoms[0], (9, 9., [0.; 3]));
    assert_eq!((density.atoms[1].0, density.atoms[1].1), (1, 1.));
    assert!(
        (0..density.values.len()).any(|i| density.point(i).iter().all(|c| c.abs() < 1e-9)),
        "fluorine is on a grid point"
    );
    let reported = result.x2c.as_ref().unwrap().dipole.as_ref().unwrap();
    assert!((reported.electron_count - 10.).abs() < 1e-8);
    let mut moment = [0.; 3];
    for (axis, slot) in moment.iter_mut().enumerate() {
        let ions: f64 = density.atoms.iter().map(|a| a.1 * a.2[axis]).sum();
        *slot = ions - density.integral(|p, rho| p[axis] * rho);
        assert!(
            (*slot - reported.moment.au[axis]).abs() < 5e-4,
            "axis {axis}: {} from the cube, {} reported",
            *slot,
            reported.moment.au[axis]
        );
    }
    assert!(reported.moment.au[2].abs() > 0.5, "a polar molecule");
    // What this does not show: which picture the cube holds. For so light a
    // molecule the two densities' first moments agree to within what a cube's
    // six digits resolve; the untransformed moment, from the Molden orbitals
    // on the same points, passes the same comparison. The picture is told
    // apart at the nucleus and by the formula, in the tests above.
    let molden = Molden::parse(files.molden.as_deref().unwrap());
    let mut untransformed = 0.;
    for i in 0..density.values.len() {
        let point = density.point(i);
        untransformed += point[2] * molden.density_at(point, occupation);
    }
    let untransformed = density.atoms[1].2[2] - untransformed * density.volume();
    assert!((untransformed - moment[2]).abs() < 1e-5);

    // The second moment the same way, more loosely. Moments are summed about
    // fluorine, where the overcounted core adds nothing, and moved to the
    // centre of nuclear charge with the exact electron count, not the sum's.
    // The box cuts a tail that r squared weights heavily, so the Buckingham
    // zz component is recovered to a hundredth of an atomic unit and no
    // better: enough to catch a wrong sign, unit or axis, and nothing finer.
    let (result, files) = exported(&job(
        "F 0 0 0\nH 0 0 0.92",
        1,
        "X2C-RHF",
        "6-31G",
        json!({"prop":"quadrupole","cubes":["density"]}),
    ));
    let cube = Cube::parse(&files.cubes[0].contents);
    let reported = &result
        .x2c
        .as_ref()
        .unwrap()
        .quadrupole
        .as_ref()
        .unwrap()
        .moment;
    let centre = reported.origin_bohr[2];
    let hydrogen = cube.atoms[1].2[2];
    // The centre of nuclear charge, from positions the cube prints to six
    // decimals.
    assert!((centre - hydrogen / 10.).abs() < 1e-6);
    let second = |axis: usize| cube.integral(|p, rho| p[axis] * p[axis] * rho);
    let first = cube.integral(|p, rho| p[2] * rho);
    let electronic = second(2) - 2. * centre * first + 10. * centre * centre
        - f64::midpoint(second(0), second(1));
    let nuclear = 9. * centre * centre + (hydrogen - centre).powi(2);
    let zz = nuclear - electronic;
    assert!(
        (zz - reported.au[2][2]).abs() < 2e-2,
        "{zz} from the cube, {} reported",
        reported.au[2][2]
    );
    assert!(reported.au[2][2] > 1.);
}

fn refused(value: &Value, needle: &str) {
    let job = spec(value);
    for error in [
        canonical_spec(&job).unwrap_err(),
        qemicore_workflow::plan(&job, u64::MAX).unwrap_err(),
        execute_with_exports(&Ctx::new(), &job).unwrap_err(),
    ] {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains(needle),
            "{needle:?} not in {error}"
        );
    }
}

/// A request the reference itself rules out: the spelling is canonical, so the
/// job has an identity, and it is refused by the plan and — as a failed result
/// with no iteration run and no file — by the run, as an ordinary job's is.
fn refused_at_planning(value: &Value, needle: &str) {
    let job = spec(value);
    assert!(canonical_spec(&job).is_ok());
    let (failed, files) = execute_with_exports(&Ctx::new(), &job).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.diag.iterations, 0);
    assert_eq!(files, Exports::default());
    for error in [
        qemicore_workflow::plan(&job, u64::MAX).unwrap_err(),
        failed.error.unwrap(),
    ] {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains(needle),
            "{needle:?} not in {error}"
        );
    }
}

#[test]
fn requests_neither_route_can_label_truthfully_are_refused_before_any_scf() {
    let x2c = |method: &str, mult: u32, task: Value| job("Li 0 0 0", mult, method, "STO-3G", task);
    let cl = |method: &str, task: Value| job("Cl 0 0 0", 2, method, "LANL2DZ", task);

    // No electrostatic potential on either route, each for its own reason.
    refused(
        &hcl("ECP-RHF", json!({"cubes":["density","esp"]})),
        "effective ion",
    );
    refused(
        &hcl("ECP-RHF", json!({"cubes":["potential"]})),
        "bare nuclear charges",
    );
    refused(
        &x2c("X2C-UHF", 2, json!({"cubes":["esp"]})),
        "picture-changed Coulomb operator",
    );
    // Files belong to the single-point reference.
    for prop in ["gradient", "optimize", "frequencies", "resource"] {
        let needle = "energy, dipole or quadrupole job";
        refused(&hcl("ECP-RHF", json!({"prop":prop,"molden":true})), needle);
        refused(
            &hcl("ECP-RHF", json!({"prop":prop,"cubes":["density"]})),
            needle,
        );
        refused(
            &x2c("X2C-UHF", 2, json!({"prop":prop,"molden":true})),
            needle,
        );
        refused(
            &x2c("X2C-UHF", 2, json!({"prop":prop,"cubes":["density"]})),
            needle,
        );
    }
    // The shared spin-label rule, by the family that ran.
    for value in [
        cl("ECP-UHF", json!({"cubes":["homo"]})),
        cl("ECP-UHF", json!({"cubes":["mo:1"]})),
        x2c("X2C-UHF", 2, json!({"cubes":["lumo"]})),
    ] {
        refused_at_planning(&value, "does not say which spin");
    }
    for value in [
        hcl("ECP-RHF", json!({"cubes":["alpha-homo"]})),
        x2c("X2C-RHF", 1, json!({"cubes":["beta:1"]})),
    ] {
        let mut value = value;
        if value["method"]["method"] == "X2C-RHF" {
            value["mol"] = json!({"geom":"He 0 0 0"});
        }
        refused_at_planning(&value, "names a spin");
    }
    refused_at_planning(
        &cl("ECP-ROHF", json!({"cubes":["alpha:1"]})),
        "write \"mo:1\"",
    );
    refused_at_planning(
        &x2c("X2C-ROHF", 2, json!({"cubes":["homo"]})),
        "does not say which spin",
    );
    // Counts come from the valence model: sodium has five physical beta
    // electrons and no valence one, and eight valence functions.
    let sodium = |cubes: Value| job("Na 0 0 0", 2, "ECP-UHF", "LANL2DZ", json!({"cubes":cubes}));
    refused_at_planning(&sodium(json!(["beta-homo"])), "no beta electrons");
    refused_at_planning(
        &sodium(json!(["alpha:9"])),
        "orbital 9 was asked for and this basis has 8",
    );
    refused_at_planning(
        &hcl("ECP-RHF", json!({"cubes":["mo:11"]})),
        "this basis has 10",
    );
    refused_at_planning(
        &x2c("X2C-UHF", 2, json!({"cubes":["beta:6"]})),
        "orbital 6 was asked for and this basis has 5",
    );
    // Bounded and unambiguous requests only.
    refused(
        &hcl("ECP-RHF", json!({"cubes":["density"," DENSITY "]})),
        "asked for twice",
    );
    refused(
        &x2c("X2C-UHF", 2, json!({"cubes":["density","density"]})),
        "asked for twice",
    );
    let many: Vec<String> = (1..=133).map(|n| format!("mo:{n}")).collect();
    refused(
        &hcl("ECP-RHF", json!({"cubes":many})),
        "at most 132 cube fields",
    );
    refused(
        &hcl("ECP-RHF", json!({"cubes":["x".repeat(33)]})),
        "at most 32 bytes",
    );
    refused(
        &hcl("ECP-RHF", json!({"cubes":["fchk"]})),
        "unknown cube field",
    );

    // No other wavefunction format has a request at all; the free-form
    // parameter map such a request would arrive in is refused on both routes.
    for mut value in [hcl("ECP-RHF", json!({})), x2c("X2C-UHF", 2, json!({}))] {
        value["params"] = json!({"fchk":true});
        let job = spec(&value);
        assert!(canonical_spec(&job).is_err());
        assert!(execute_with_exports(&Ctx::new(), &job).is_err());
    }
}

#[test]
fn a_job_without_exports_keeps_the_identity_it_had_before_exports_existed() {
    // Run ids printed by `qemicore plan` from the tree before this feature.
    let li = |method: &str, task: Value| job("Li 0 0 0", 2, method, "STO-3G", task);
    let mut rks = job("He 0 0 0", 1, "X2C-RKS", "STO-3G", json!({}));
    rks["method"]["functional"] = json!("PBE");
    let mut paired_rks = hcl("ECP-RKS", json!({}));
    paired_rks["method"]["functional"] = json!("PBE");
    let pinned = [
        (hcl("ECP-RHF", json!({})), "7a827338"),
        (
            job(
                "Na 0 0 0\nCl 0 0 2.38",
                1,
                "ECP-RHF",
                "LANL2DZ",
                json!({"prop":"dipole"}),
            ),
            "8e57a056",
        ),
        (
            job("Cl 0 0 0", 2, "ECP-UHF", "LANL2DZ", json!({})),
            "1c0af7f2",
        ),
        (
            job("Cl 0 0 0", 2, "ECP-ROHF", "LANL2DZ", json!({})),
            "cc4c8477",
        ),
        (paired_rks, "8a010a01"),
        (
            job("H 0 0 0\nH 0 0 0.74", 1, "X2C-RHF", "6-31G", json!({})),
            "82430b44",
        ),
        (li("X2C-UHF", json!({})), "3a29bfa9"),
        (li("X2C-ROHF", json!({"prop":"dipole"})), "f867d477"),
        (rks, "0f9c25db"),
    ];
    for (value, id) in &pinned {
        let canonical = canonical_spec(&spec(value)).unwrap();
        assert_eq!(canonical.content_hash().unwrap().short(), *id, "{value}");
        let written = serde_json::to_value(&canonical).unwrap();
        assert!(written["task"].get("cubes").is_none(), "{written}");
        assert!(written["task"].get("molden").is_none(), "{written}");
        let plan = plan_with_ctx(&Ctx::new(), &spec(value)).unwrap();
        assert_eq!(plan.run_id, *id);
        assert!(!plan.plan.rationale.contains("exports"));

        // Asking for files is a different job, under one spelling.
        let mut asked = value.clone();
        asked["task"]["cubes"] = json!([" DENSITY "]);
        asked["task"]["molden"] = json!(true);
        let asked = canonical_spec(&spec(&asked)).unwrap();
        assert_eq!(asked.task.cubes, ["density"]);
        assert_ne!(asked.content_hash().unwrap().short(), *id);
        let mut respelled = value.clone();
        respelled["task"]["cubes"] = json!(["density"]);
        respelled["task"]["molden"] = json!(true);
        assert_eq!(
            canonical_spec(&spec(&respelled))
                .unwrap()
                .content_hash()
                .unwrap(),
            asked.content_hash().unwrap()
        );
    }
}

/// Cancels the run the moment the export stage of `route` is entered, which
/// is after the SCF has converged and before any file exists.
struct CancelAtExports {
    root: Ctx,
    route: &'static str,
    seen: AtomicBool,
}

impl ProgressSink for CancelAtExports {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with(self.route) && matches!(progress.detail, Detail::Enter) {
            self.seen.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn export_storage_is_planned_and_a_run_that_cannot_hold_it_writes_nothing() {
    let li = |task: Value| job("Li 0 0 0", 2, "X2C-UHF", "STO-3G", task);
    for (plain, asked, stage) in [
        (
            hcl("ECP-RHF", json!({})),
            hcl("ECP-RHF", json!({"cubes":["density","homo"],"molden":true})),
            "ecp/exports",
        ),
        (
            li(json!({})),
            li(json!({"cubes":["density","alpha-homo"],"molden":true})),
            "x2c/exports",
        ),
    ] {
        let without = plan_with_ctx(&Ctx::new(), &spec(&plain)).unwrap();
        let with = plan_with_ctx(&Ctx::new(), &spec(&asked)).unwrap();
        assert!(with.memory.required_bytes > without.memory.required_bytes);
        assert_eq!(with.basis.functions, without.basis.functions);
        assert!(with.plan.rationale.contains("exports"));

        // Under the ceiling of the plain job the request is seen not to fit,
        // and the run stops at admission with no file and nothing reserved.
        let limit = without.memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(limit);
        assert!(!plan_with_ctx(&ctx, &spec(&asked)).unwrap().memory.fits);
        let (failed, files) = execute_with_exports(&ctx, &spec(&asked)).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(failed.diag.iterations, 0);
        assert_eq!(files, Exports::default());
        assert_eq!(ctx.memory().used(), 0);

        // The planned figure is enough, not merely more than too little: under
        // a ceiling of exactly that many bytes the job runs and every file
        // comes back.
        let ctx = Ctx::new().with_memory_limit(with.memory.required_bytes);
        assert!(plan_with_ctx(&ctx, &spec(&asked)).unwrap().memory.fits);
        let (done, files) = execute_with_exports(&ctx, &spec(&asked)).unwrap();
        assert_eq!(done.status, Status::Warn, "{:?}", done.error);
        assert_eq!(files.cubes.len(), 2);
        assert!(files.molden.is_some());
        assert_eq!(ctx.memory().used(), 0);

        // Cancelled as the files start to be drawn, with the SCF behind it:
        // the job fails, no file leaves it and nothing stays reserved.
        let root = Ctx::new();
        let sink = Arc::new(CancelAtExports {
            root: root.clone(),
            route: stage,
            seen: AtomicBool::new(false),
        });
        let watched = root.clone().with_progress(sink.clone());
        let (cancelled, files) = execute_with_exports(&watched, &spec(&asked)).unwrap();
        assert!(
            sink.seen.load(Ordering::SeqCst),
            "{stage} was never entered"
        );
        assert_eq!(cancelled.status, Status::Fail);
        assert_eq!(cancelled.error.as_ref().unwrap().code(), "CANCELLED");
        assert!(!cancelled.diag.converged);
        assert_eq!(files, Exports::default());
        assert_eq!(root.memory().used(), 0);
    }
    // An iron pair mixes pure d shells with the light atoms' Cartesian s
    // shells; Molden can spell that, and the plan says so without an SCF.
    let iron = job(
        "Fe 0 0 0\nH 0 0 1.6",
        4,
        "ECP-UHF",
        "LANL2DZ+6-31G",
        json!({"cubes":["density","alpha-homo"],"molden":true}),
    );
    assert!(
        plan_with_ctx(&Ctx::new(), &spec(&iron))
            .unwrap()
            .memory
            .required_bytes
            > 0
    );
}

#[test]
fn files_are_bitwise_identical_at_one_two_and_eight_workers() {
    for value in [
        job(
            "H 0 0 0\nH 0 0 0.74",
            1,
            "ECP-RHF",
            "LANL2DZ+6-31G",
            json!({"cubes":["density","spin-density","homo"],"molden":true}),
        ),
        // A real replaced core: the semilocal potential's radial quadrature
        // and the relabelled atom records are in these files.
        hcl("ECP-RHF", json!({"cubes":["density","homo"],"molden":true})),
        job(
            "Li 0 0 0",
            2,
            "X2C-UHF",
            "STO-3G",
            json!({"cubes":["density","spin-density","alpha-homo"],"molden":true}),
        ),
    ] {
        let runs: Vec<(CalcResult, Exports)> = [1, 2, 8]
            .into_iter()
            .map(|workers| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| exported(&value))
            })
            .collect();
        for (result, files) in &runs[1..] {
            assert_eq!(
                result.energy.total.to_bits(),
                runs[0].0.energy.total.to_bits()
            );
            assert_eq!(files, &runs[0].1);
        }
    }
}

#[test]
fn an_export_job_is_never_served_from_or_written_to_the_result_store() {
    for value in [
        job(
            "H 0 0 0\nH 0 0 0.74",
            1,
            "ECP-RHF",
            "LANL2DZ+6-31G",
            json!({"cubes":["density"]}),
        ),
        job("He 0 0 0", 1, "X2C-RHF", "STO-3G", json!({"molden":true})),
    ] {
        let job = spec(&value);
        let mut db = SqliteStore::in_memory().unwrap();
        let ctx = Ctx::new();
        for _ in 0..2 {
            let result = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
            assert_eq!(result.status, Status::Warn, "{:?}", result.error);
            assert!(!result.run.cached);
        }
        assert_eq!(ctx.memory().used(), 0);
        // The same job without files is cached, so the bypass is the request's.
        let mut plain = value.clone();
        plain["task"] = json!({});
        let plain = spec(&plain);
        assert!(
            !store::execute_cached(&ctx, &plain, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        assert!(
            store::execute_cached(&ctx, &plain, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
    }
}
