//! Files written and read by a real third-party program: `PySCF` 2.13.0.
//!
//! Everything under `tests/fixtures/pyscf/` was produced once, offline, by
//! the script printed in that directory's `README.md`, which ran `PySCF` and
//! wrote its results to `pyscf_results.json`. These tests never run Python;
//! they read what `PySCF` wrote and what it said about files written here.
//!
//! Two directions are checked:
//!
//! - **`PySCF` writes, this crate reads.** The FCIDUMP files `PySCF`'s
//!   `tools.fcidump` wrote for water are read by [`fcidump::run`] and compared
//!   with the integral arrays `PySCF` printed beside them, and a native
//!   configuration-interaction solve on the import reproduces `PySCF`'s FCI and
//!   CASCI energies. `PySCF` input scripts are read and translated, and the
//!   job is compared with the molecule, method and functional `PySCF` built
//!   when it ran the same scripts.
//! - **This workspace writes, `PySCF` reads.** An FCIDUMP from
//!   [`fcidump::write`], two molden files and a cube file from
//!   `qemicore_props` were written before the script ran and are committed
//!   here. `PySCF` loaded each and recorded what it found. Each test first
//!   rebuilds the file from the current code and requires it to be the one
//!   `PySCF` read — same text, numbers to the stated tolerance — so the
//!   verdict is about today's writer, not an old one.
//!
//! The molecule is one water geometry in bohr, rotated off every axis so that
//! a swapped axis or a transposed grid cannot pass by symmetry.

use std::path::{Path, PathBuf};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_interop::chem::{pyscf_input, translate};
use qemicore_interop::fcidump::{self, Fcidump};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::cube::CubeGrid;
use qemicore_props::molden::{self, OrbitalSet};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;
use serde_json::Value;

/// Water, bohr: the geometry the generator script gives `PySCF` with
/// `unit='Bohr'`, digit for digit.
const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.1173, -0.2061, 0.3127]),
    ("H", [0.7092, -0.6513, 1.9629]),
    ("H", [-1.2332, -1.3646, -0.0126]),
];

/// Grid of the cube files: spacing and padding in bohr, coarse so the file
/// stays small; the conventions do not depend on the resolution.
const CUBE_SPACING: f64 = 0.5;
const CUBE_PADDING: f64 = 2.0;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pyscf")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn results() -> Value {
    serde_json::from_str(&fixture("pyscf_results.json")).expect("pyscf_results.json")
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .flat_map(|v| match v.as_array() {
            Some(row) => row.iter().map(number).collect::<Vec<_>>(),
            None => vec![number(v)],
        })
        .collect()
}

fn water() -> Molecule {
    Molecule::new(
        WATER
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// A converged native RHF and the integrals it was converged in.
struct Reference {
    mol: Molecule,
    basis: BasisSet,
    core: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    energies: Vec<f64>,
    occupied: usize,
    nuclear: f64,
}

fn reference(ctx: &Ctx, basis: &str) -> Reference {
    let mol = water();
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    let scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("scf");
    Reference {
        mol,
        basis,
        core,
        eri,
        coefficients: scf.coefficients,
        energies: scf.orbital_energies,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
    }
}

/// The closed-shell density `2 Σ_occ C C^T`, exactly symmetric.
fn density(r: &Reference) -> Matrix<f64> {
    let n = r.coefficients.rows();
    let mut d = Matrix::<f64>::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut sum = 0.0;
            for i in 0..r.occupied {
                sum += r.coefficients.get(mu, i) * r.coefficients.get(nu, i);
            }
            d.set(mu, nu, 2.0 * sum);
            d.set(nu, mu, 2.0 * sum);
        }
    }
    d
}

fn our_molden(ctx: &Ctx, basis: &str) -> String {
    let r = reference(ctx, basis);
    let occupations: Vec<f64> = (0..r.coefficients.cols())
        .map(|i| if i < r.occupied { 2.0 } else { 0.0 })
        .collect();
    molden::write(
        &r.mol,
        &r.basis,
        &[OrbitalSet {
            spin: "Alpha",
            coefficients: &r.coefficients,
            energies: &r.energies,
            occupations: &occupations,
        }],
    )
    .expect("molden")
}

fn our_cube(ctx: &Ctx) -> String {
    let r = reference(ctx, "sto-3g");
    let grid = CubeGrid::around(&r.mol, CUBE_SPACING, CUBE_PADDING).expect("grid");
    let representation = qemicore_dft::basis_eval::Gaussian::new(ctx, &r.basis).expect("basis");
    let points: Vec<Point> = grid
        .points()
        .iter()
        .map(|p| Point::bohr(p[0], p[1], p[2]))
        .collect();
    let mut values = vec![0.0; points.len()];
    qemicore_props::field::density_into(ctx, &representation, &density(&r), &points, &mut values)
        .expect("density");
    qemicore_props::cube::write(
        &r.mol,
        &grid,
        &values,
        "water RHF/STO-3G electron density",
        "electron density, e/bohr^3",
    )
    .expect("cube")
}

/// Native full-space integrals of water in STO-3G, as an FCIDUMP.
fn our_fcidump(ctx: &Ctx) -> String {
    let r = reference(ctx, "sto-3g");
    let n = r.coefficients.cols();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..n).collect(),
        electrons: 2 * r.occupied,
    };
    let (h, _) = active::hamiltonian_symmetric(ctx, &r.core, &r.eri, &r.coefficients, &space)
        .expect("integrals");
    fcidump::write(&Fcidump {
        orbitals: n,
        electrons: 2 * r.occupied,
        ms2: 0,
        orbital_symmetry: vec![1; n],
        state_symmetry: 1,
        one_body: h.one_body,
        two_body: h.two_body,
        core_energy: r.nuclear + h.core_energy,
        orbital_energies: Some(r.energies.clone()),
        other_keys: Vec::new(),
    })
    .expect("fcidump")
}

/// Whitespace-separated tokens of two texts agree: numbers to `tolerance`
/// relative to the larger of one and their size, everything else exactly.
fn same_tokens(ours: &str, theirs: &str, tolerance: f64) {
    let (a, b): (Vec<&str>, Vec<&str>) = (
        ours.split_whitespace().collect(),
        theirs.split_whitespace().collect(),
    );
    assert_eq!(a.len(), b.len(), "token counts differ");
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        match (x.parse::<f64>(), y.parse::<f64>()) {
            (Ok(u), Ok(v)) => assert!(
                (u - v).abs() <= tolerance * v.abs().max(1.0),
                "token {k}: {x} against {y}"
            ),
            _ => assert_eq!(x, y, "token {k}"),
        }
    }
}

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    assert!(
        (a - b).abs() <= tolerance,
        "{what}: {a} against {b}, off by {:e}",
        (a - b).abs()
    );
}

// ─────────────────────── FCIDUMP: PySCF writes, we read ───────────────────────

#[test]
fn pyscf_fcidumps_read_to_the_arrays_pyscf_printed_beside_them() {
    let results = results();
    for key in ["fcidump_full", "fcidump_cas44"] {
        let expected = &results[key];
        let file = expected["file"].as_str().unwrap();
        let dump = fcidump::run(&Ctx::new(), &fixture(file)).unwrap_or_else(|e| panic!("{e}"));
        let n = usize::try_from(expected["norb"].as_u64().unwrap()).unwrap();
        assert_eq!(dump.orbitals, n, "{file}");
        assert_eq!(
            dump.electrons,
            usize::try_from(expected["nelec"].as_u64().unwrap()).unwrap()
        );
        assert_eq!((dump.ms2, dump.state_symmetry), (0, 1));
        assert_eq!(dump.orbital_symmetry, vec![1; n]);
        assert!(dump.orbital_energies.is_none());
        // `%.16g`: sixteen significant digits, so a record is within a few
        // parts in 10^16 of the array entry it was printed from. PySCF's
        // arrays are symmetric only to rounding — `h[p][q]` and `h[q][p]`, and
        // the eight orders of `(pq|rs)`, differ in the last digit — and it
        // writes one triangle of `h` and both `(ij|kl)` and `(kl|ij)`. So each
        // slot we fill must equal, to the printed digits, one of PySCF's
        // entries for the same symmetry class; and those entries are checked
        // to agree among themselves to rounding, which bounds how far any
        // choice between them can move a number.
        let printed = |got: f64, want: f64| (got - want).abs() <= 1e-15 * want.abs().max(1.0);
        let h1 = numbers(&expected["h1"]);
        for p in 0..n {
            for q in 0..n {
                let (a, b) = (h1[p * n + q], h1[q * n + p]);
                assert!((a - b).abs() <= 1e-14, "{file}: PySCF's h is not symmetric");
                let got = dump.one_body.get(p, q);
                assert!(
                    printed(got, a) || printed(got, b),
                    "{file} h[{p}][{q}]: {got} against {a} / {b}"
                );
            }
        }
        // PySCF's array is the full n⁴ tensor its `ao2mo.restore` built; ours
        // is the eight-fold expansion of the records. Every slot is compared.
        let eri = numbers(&expected["eri"]);
        assert_eq!(eri.len(), n * n * n * n);
        let at = |[p, q, r, s]: [usize; 4]| ((p * n + q) * n + r) * n + s;
        let mut spread = 0.0_f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let class: Vec<f64> = [
                            [p, q, r, s],
                            [q, p, r, s],
                            [p, q, s, r],
                            [q, p, s, r],
                            [r, s, p, q],
                            [s, r, p, q],
                            [r, s, q, p],
                            [s, r, q, p],
                        ]
                        .into_iter()
                        .map(|index| eri[at(index)])
                        .collect();
                        for v in &class {
                            spread = spread.max((v - class[0]).abs());
                        }
                        let got = dump.two_body[at([p, q, r, s])];
                        assert!(
                            class.iter().any(|&want| printed(got, want)),
                            "{file} ({p}{q}|{r}{s}): {got} against {class:?}"
                        );
                    }
                }
            }
        }
        assert!(
            spread <= 1e-14,
            "{file}: PySCF's partners spread by {spread:e}"
        );
        assert_eq!(
            dump.core_energy.to_bits(),
            number(&expected["ecore"]).to_bits()
        );
    }
}

#[test]
fn native_configuration_interaction_on_the_pyscf_fcidumps_gives_pyscfs_energies() {
    let ctx = Ctx::new();
    let results = results();
    for (key, energy, pairs) in [
        ("fcidump_full", "e_fci", 5),
        ("fcidump_cas44", "e_casci", 2),
    ] {
        let expected = &results[key];
        let dump = fcidump::run(&ctx, &fixture(expected["file"].as_str().unwrap())).unwrap();
        assert_eq!((dump.alpha(), dump.beta()), (pairs, pairs));
        let h = ActiveHamiltonian {
            one_body: dump.one_body.clone(),
            two_body: dump.two_body.clone(),
            core_energy: dump.core_energy,
        };
        let ci = casci::run(
            &ctx,
            &h,
            Sector {
                alpha: pairs,
                beta: pairs,
            },
        )
        .unwrap();
        // PySCF's FCI solver ran to 1e-13; the native one diagonalises the
        // 441- or 36-determinant matrix outright. Measured: 3e-14 Eh apart.
        close(ci.energy, number(&expected[energy]), 1e-10, key);
    }
}

// ─────────────────────── FCIDUMP: we write, PySCF reads ───────────────────────

#[test]
fn pyscf_reads_our_fcidump_as_the_hamiltonian_we_wrote() {
    let ctx = Ctx::new();
    let file = "ours_h2o_sto3g.fcidump";
    same_tokens(&our_fcidump(&ctx), &fixture(file), 1e-9);
    let verdict = &results()["pyscf_reads_our_fcidump"];
    assert_eq!(verdict["file"], file);
    assert_eq!(
        (verdict["norb"].as_u64(), verdict["nelec"].as_u64()),
        (Some(7), Some(10))
    );
    assert_eq!(verdict["ms2"].as_u64(), Some(0));
    // The file lists orbital energies as `i 0 0 0` records, before the core
    // energy. PySCF's reader keeps the last record with three zero indices as
    // the core energy, so this is the claim that the order is right.
    close(
        number(&verdict["ecore"]),
        number(&verdict["energy_nuc"]),
        1e-12,
        "core energy",
    );
    assert_eq!(verdict["h1_symmetric"], true);
    // The integrals are over our orbitals and PySCF's over its own, so they
    // are compared through what a rotation of orbitals leaves alone: the
    // spectrum of h, the norm of (pq|rs), and the full-CI energy. They differ
    // at 1e-7 because the two STO-3G data sets differ in their printed
    // digits — the RHF energies differ by 2.4e-8 Eh with the same geometry.
    let (ours, theirs) = (
        numbers(&verdict["h1_eigenvalues_ours"]),
        numbers(&verdict["h1_eigenvalues_pyscf"]),
    );
    for (a, b) in ours.iter().zip(&theirs) {
        close(*a, *b, 5e-7, "eigenvalue of h");
    }
    close(
        number(&verdict["eri_norm_ours"]),
        number(&verdict["eri_norm_pyscf"]),
        5e-7,
        "norm of (pq|rs)",
    );
    close(
        number(&verdict["e_fci_from_our_file"]),
        number(&verdict["e_fci_pyscf"]),
        5e-8,
        "full CI",
    );
}

// ─────────────────────── molden: we write, PySCF reads ───────────────────────

fn molden_verdict(file: &str) -> Value {
    results()["pyscf_reads_our_molden"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["file"] == file)
        .unwrap_or_else(|| panic!("no verdict for {file}"))
        .clone()
}

#[test]
fn pyscf_reads_our_pure_d_molden_as_the_same_wavefunction() {
    let file = "ours_h2o_ccpvdz.molden";
    same_tokens(&our_molden(&Ctx::new(), "cc-pvdz"), &fixture(file), 1e-9);
    let v = molden_verdict(file);
    // `[5D]` and `[7F]` were honoured, and the 24 functions came back.
    assert_eq!(v["cart_pyscf_read"], false);
    assert_eq!((v["nao"].as_u64(), v["nmo"].as_u64()), (Some(24), Some(24)));
    assert!(number(&v["atoms_max_deviation_bohr"]) < 1e-12);
    close(
        number(&v["electrons_from_occupations"]),
        10.0,
        0.0,
        "electrons",
    );
    // In PySCF's own overlap matrix the orbitals are orthonormal, solve
    // PySCF's Roothaan equations with the energies written beside them, and
    // give PySCF's RHF energy: the shells, the pure-function order
    // 0, +1, −1, +2, −2 and the contraction normalisation all mean what the
    // writer meant. The limits are the eleven digits the file carries.
    assert!(number(&v["ctsc_max_deviation"]) < 1e-9);
    assert!(number(&v["roothaan_residual_max"]) < 1e-8);
    assert!(number(&v["mo_energy_max_deviation"]) < 1e-8);
    close(
        number(&v["e_tot_from_our_orbitals"]),
        number(&v["e_tot_pyscf"]),
        1e-8,
        "RHF energy",
    );
}

#[test]
fn pyscf_reads_cartesian_d_in_our_molden_with_another_normalisation() {
    // Recorded disagreement, not a pass. The writer gives the six Cartesian d
    // functions the normalisation of d_xx, so d_xy has norm 1/√3 and its
    // coefficient is multiplied by √3 on the way out (qemicore_props::molden).
    // PySCF 2.13.0 reads every Cartesian component of a molden file as
    // individually normalised (its loader rescales by the overlap diagonal
    // and its writer does the reverse), so it reads this file as other
    // orbitals: not orthonormal, not a Roothaan solution, and an energy below
    // PySCF's own RHF minimum in the same basis, which no orthonormal
    // determinant can reach. Which convention the molden format means was not
    // settled here; the file is pinned so that the verdict stays attached to
    // the writer that produced it.
    let file = "ours_h2o_631gs.molden";
    same_tokens(&our_molden(&Ctx::new(), "6-31g*"), &fixture(file), 1e-9);
    let v = molden_verdict(file);
    assert_eq!(v["cart_pyscf_read"], true);
    assert_eq!((v["nao"].as_u64(), v["nmo"].as_u64()), (Some(19), Some(19)));
    assert!(number(&v["ctsc_max_deviation"]) > 1.0);
    assert!(number(&v["roothaan_residual_max"]) > 0.1);
    assert!(number(&v["e_tot_from_our_orbitals"]) < number(&v["e_tot_pyscf"]) - 1e-3);
    // The orbital energies are plain numbers in the file and still agree.
    assert!(number(&v["mo_energy_max_deviation"]) < 1e-6);
}

// ─────────────────────── cube: both programs, one grid ───────────────────────

#[test]
fn pyscf_samples_the_density_of_our_cube_where_the_header_puts_it() {
    let file = "ours_h2o_sto3g_density.cube";
    same_tokens(&our_cube(&Ctx::new()), &fixture(file), 1e-9);
    let v = &results()["pyscf_reads_our_cube"];
    assert_eq!(v["counts"], serde_json::json!([13, 12, 13]));
    assert_eq!(v["shape_pyscf_read"], v["counts"]);
    // PySCF evaluated its own RHF density at origin + i·step in bohr, z
    // fastest, and compared with the values in the file: origin, units, axis
    // order and the density agree to the five digits the format prints.
    assert!(number(&v["max_rel_deviation_where_rho_gt_1e-3"]) < 2e-5);
    assert!(number(&v["max_abs_deviation"]) < 1e-5);
    // PySCF's `Cube.read` keeps `n·step` as the box and spaces `n` points
    // over it end to end, so its own coordinates of the last point are half
    // a bohr past the format's on this grid: recorded as a defect of that
    // method, which the comparison above does not use.
    let theirs = numbers(&v["pyscf_read_last_point"]);
    let format = numbers(&v["format_last_point"]);
    for k in 0..3 {
        close(theirs[k] - format[k], 0.5, 1e-9, "Cube.read stretch");
    }
}

#[test]
fn our_cube_and_pyscfs_cube_on_the_same_grid_agree_line_for_line() {
    let ours = fixture("ours_h2o_sto3g_density.cube");
    let theirs = fixture("pyscf_h2o_sto3g_density.cube");
    let (ours, theirs): (Vec<&str>, Vec<&str>) = (ours.lines().collect(), theirs.lines().collect());
    assert_eq!(
        ours.len(),
        theirs.len(),
        "same layout: six values a line, a fresh line per z run"
    );
    // Lines 3 to 6: atom count and origin, then each axis's count and step.
    for k in 2..6 {
        same_tokens(ours[k], theirs[k], 1e-12);
    }
    // The atom lines: PySCF writes 0.0 for the nuclear charge where this
    // writer repeats the atomic number. Both are read as the same atom.
    for k in 6..9 {
        let (a, b): (Vec<&str>, Vec<&str>) = (
            ours[k].split_whitespace().collect(),
            theirs[k].split_whitespace().collect(),
        );
        assert_eq!(a[0], b[0]);
        assert_eq!(b[1], "0.000000");
        assert_eq!(
            a[1].parse::<f64>().unwrap().to_bits(),
            a[0].parse::<f64>().unwrap().to_bits()
        );
        same_tokens(&a[2..].join(" "), &b[2..].join(" "), 1e-12);
    }
    // The values: two programs' densities, each printed to five digits.
    for k in 9..ours.len() {
        for (x, y) in ours[k].split_whitespace().zip(theirs[k].split_whitespace()) {
            let (u, v): (f64, f64) = (x.parse().unwrap(), y.parse().unwrap());
            assert!(
                (u - v).abs() <= 2e-5 * v.abs().max(1e-3),
                "line {}: {x} against {y}",
                k + 1
            );
        }
    }
}

// ─────────────────────── PySCF scripts: what they mean ───────────────────────

/// Bohr per ångström as the reader converts (CODATA 2018). PySCF 2.13.0
/// uses 0.52917721092 Å (CODATA 2010), recorded in the results: a geometry
/// given in ångström lands 3·10⁻¹¹ relatively apart in the two programs.
const BOHR_ANGSTROM: f64 = 0.529_177_210_903;

fn job_of(name: &str) -> (Option<Value>, translate::Report) {
    let ctx = Ctx::new();
    let script = fixture(&format!("scripts/{name}"));
    let job = pyscf_input::run(&ctx, &script).unwrap_or_else(|e| panic!("{name}: {e}"));
    let translation = translate::run(&ctx, &job).unwrap();
    (
        translation
            .job
            .as_ref()
            .map(|spec: &JobSpec| serde_json::to_value(spec).unwrap()),
        translation.report,
    )
}

#[test]
fn pyscf_scripts_translate_to_the_molecule_and_method_pyscf_ran() {
    let scripts = results()["scripts"].clone();
    let scripts = scripts.as_object().unwrap();
    assert_eq!(scripts.len(), 6);
    for (name, meant) in scripts {
        let (job, report) = job_of(name);
        if name == "h3o_cation_b3lyp.py" {
            // The one that must not translate: see the functional test below.
            assert!(job.is_none());
            assert_eq!(report.blocking.len(), 1, "{name}: {:?}", report.blocking);
            assert_eq!(report.blocking[0].keyword, "b3lyp");
            continue;
        }
        let doc = job.unwrap_or_else(|| panic!("{name}: {:?}", report.blocking));
        let mol = &doc["mol"];
        assert_eq!(mol["charge"], meant["charge"], "{name}");
        assert_eq!(
            mol["mult"].as_u64().unwrap(),
            meant["spin"].as_u64().unwrap() + 1,
            "{name}: PySCF's spin is 2S"
        );
        let geom = mol["geom"].as_str().unwrap();
        let symbols: Vec<&Value> = meant["symbols"].as_array().unwrap().iter().collect();
        let coords = meant["coords_bohr"].as_array().unwrap();
        let lines: Vec<&str> = geom.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), symbols.len(), "{name}");
        for ((line, symbol), xyz) in lines.iter().zip(&symbols).zip(coords) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(fields[0], symbol.as_str().unwrap(), "{name}");
            for k in 0..3 {
                let ours = fields[k + 1].parse::<f64>().unwrap() / BOHR_ANGSTROM;
                close(ours, number(&xyz[k]), 1e-9, name);
            }
        }
        let method = &doc["method"];
        let basis = method["basis"].as_str().unwrap();
        assert!(
            basis.eq_ignore_ascii_case(meant["basis"].as_str().unwrap()),
            "{name}"
        );
        let class = meant["class"].as_str().unwrap();
        let (reference, functional) = match (class, meant["xc"].as_str()) {
            ("RHF" | "UHF" | "ROHF", None) => (class, None),
            ("RKS", Some(xc)) => ("RHF", Some(xc.to_ascii_lowercase())),
            other => panic!("{name}: {other:?}"),
        };
        assert_eq!(method["method"], reference, "{name}");
        match functional.as_deref() {
            None => assert!(
                method.get("functional").is_none_or(Value::is_null),
                "{name}"
            ),
            Some("pbe0") => assert_eq!(method["functional"], "PBE0"),
            Some("lda,vwn") => assert_eq!(method["functional"], "SVWN"),
            Some(other) => panic!("{name}: unexpected functional {other}"),
        }
        // PySCF made every basis spherical; only the 6-31G* job is told that
        // the native set of that name is Cartesian.
        assert_eq!(meant["cart"], false);
        assert_eq!(
            report
                .differences
                .iter()
                .any(|e| e.keyword == "d functions"),
            basis.eq_ignore_ascii_case("6-31g*"),
            "{name}"
        );
        assert_eq!(meant["converged"], true);
    }
}

#[test]
fn the_translated_water_job_reproduces_pyscfs_rhf_energy() {
    // The job's own geometry and basis, run through the native RHF.
    let (job, _) = job_of("h2o_rhf_sto3g.py");
    let doc = job.unwrap();
    let mut atoms = Vec::new();
    for line in doc["mol"]["geom"].as_str().unwrap().lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() == 4 {
            let x: Vec<f64> = f[1..]
                .iter()
                .map(|v| v.parse::<f64>().unwrap() / BOHR_ANGSTROM)
                .collect();
            atoms.push(Atom::new(f[0], Point::bohr(x[0], x[1], x[2])).unwrap());
        }
    }
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let ctx = Ctx::new();
    let basis = BasisSet::build(doc["method"]["basis"].as_str().unwrap(), &mol).unwrap();
    let settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    let scf = rhf::run(&ctx, &mol, &basis, &MdEngine::new(), settings).unwrap();
    // The two STO-3G data sets differ in their last printed digits, which
    // moves the energy by a few 1e-8 Eh; a misread unit or atom would move it
    // by millihartree.
    close(
        scf.energy_total,
        number(&results()["scripts"]["h2o_rhf_sto3g.py"]["e_tot"]),
        1e-7,
        "RHF/STO-3G water",
    );
}

#[test]
fn pyscf_decomposes_each_functional_name_as_the_translation_table_assumes() {
    let results = results();
    let xc = &results["xc"];
    // libxc ids and weights, as PySCF's `parse_xc` returned them. The alias
    // table of the installed `pyscf/dft/libxc.py` names 7 as `VWN5`, 8 as
    // `VWN3` and `VWNRPA`, 106 as `B88`, 402 as `B3LYP` and `B3LYPG` ("used
    // by Gaussian") and 406 as `PBE0`.
    let terms = |name: &str| -> Vec<(u64, f64)> {
        xc[name]["terms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t[0].as_u64().unwrap(), number(&t[2])))
            .collect()
    };
    // `b3lyp` is the same libxc functional as Gaussian's `b3lypg`, and the
    // setting that would make it the VWN5 form is off: refused, as the
    // translation does.
    assert_eq!(results["B3LYP_WITH_VWN5"], false);
    assert_eq!(terms("b3lyp"), [(402, 1.0)]);
    assert_eq!(terms("b3lypg"), terms("b3lyp"));
    let (_, report) = job_of("h3o_cation_b3lyp.py");
    assert!(report.blocking[0].note.contains("VWN-RPA"));
    // `b3lyp5`: 20 % exact exchange, 0.08 Slater + 0.72 B88, 0.81 LYP +
    // 0.19 VWN5 — the native B3LYP.
    assert_eq!(
        number(&xc["b3lyp5"]["hf_exchange"]).to_bits(),
        0.2_f64.to_bits()
    );
    assert_eq!(
        terms("b3lyp5"),
        [(1, 0.08), (106, 0.72), (131, 0.81), (7, 0.19)]
    );
    // `lda,vwn` (the default) and `svwn` are Slater + VWN5, the native SVWN;
    // a bare `lda` is Slater exchange alone, which the translation refuses.
    assert_eq!(terms("lda,vwn"), [(1, 1.0), (7, 1.0)]);
    assert_eq!(terms("svwn"), terms("lda,vwn"));
    assert_eq!(terms("lda"), [(1, 1.0)]);
    assert_eq!(terms("pbe"), [(101, 1.0), (130, 1.0)]);
    assert_eq!(terms("pbe0"), [(406, 1.0)]);
    assert_eq!(terms("blyp"), [(106, 1.0), (131, 1.0)]);
    // The script that set no functional ran with the package default, the
    // reader's `DEFAULT_XC`.
    assert!(
        results["scripts"]["lih_rks_default_xc.py"]["xc"]
            .as_str()
            .unwrap()
            .eq_ignore_ascii_case(pyscf_input::DEFAULT_XC)
    );
}
