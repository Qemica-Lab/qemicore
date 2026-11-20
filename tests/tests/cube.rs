//! Volumetric fields: that the numbers in a cube file are the field it names.
//!
//! A cube file is easy to write and hard to check by eye — a picture that looks
//! plausible is the failure mode. So nothing here inspects the text for
//! plausibility. Every check is an integral or an identity:
//!
//! * A density cube integrates to the electron count, and *converges* to it as
//!   the grid tightens, which distinguishes a correct field sampled coarsely
//!   from a wrong one.
//! * An orbital cube integrates to one, and two different orbitals integrate to
//!   zero against each other — orthonormality, which no scaling error survives.
//! * An open-shell orbital cube carries the spin its name claims: squared and
//!   summed with that sign, the occupied ones rebuild the density and the spin
//!   density, which are contracted from density matrices and read no orbital.
//! * A potential cube agrees with the routine the ESP charges are fitted
//!   against, to the last bit, because it is the same routine.
//! * The voxel a value lands in is checked against the geometry rather than
//!   against the writer: a field evaluated correctly and written in the wrong
//!   order is still a wrong picture.

use std::path::PathBuf;
use std::process::Command;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_ints::MdEngine;
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::cube::{CubeGrid, DEFAULT_PADDING, DEFAULT_SPACING};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_workflow::cubes::{Field, Orbitals, render};

#[path = "cube/spin.rs"]
mod spin;
#[path = "cube/spin_orbitals.rs"]
mod spin_orbitals;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n";

fn molecule(xyz: &str) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, 0, 1).expect("molecule")
}

fn converged(mol: &Molecule, basis_name: &str) -> (BasisSet, rhf::RhfResult) {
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

/// The values a cube file carries, parsed back out of it.
///
/// A second reader rather than a look at the writer's inputs: everything
/// between the two — the header, the line breaks, the ordering — is what a
/// visualizer depends on, and only a round trip exercises it.
struct Parsed {
    counts: [usize; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    atoms: Vec<(u32, [f64; 3])>,
    values: Vec<f64>,
}

fn parse(text: &str) -> Parsed {
    let lines: Vec<&str> = text.lines().collect();
    let numbers = |line: &str| -> Vec<f64> {
        line.split_whitespace()
            .map(|t| t.parse().expect("number"))
            .collect()
    };
    // The count fields are integers in the format and are parsed as integers
    // here. Reading them as floats and truncating would turn a malformed file
    // into a plausible one, which is exactly what this parser exists to catch.
    let leading_count = |line: &str| -> usize {
        line.split_whitespace()
            .next()
            .expect("a leading count")
            .parse()
            .expect("an integer count")
    };
    let head = numbers(lines[2]);
    let natoms = leading_count(lines[2]);
    let origin = [head[1], head[2], head[3]];
    let mut counts = [0usize; 3];
    let mut spacing = [0.0; 3];
    for k in 0..3 {
        let axis = numbers(lines[3 + k]);
        counts[k] = leading_count(lines[3 + k]);
        spacing[k] = axis[1 + k];
    }
    let atoms = (0..natoms)
        .map(|i| {
            let row = numbers(lines[6 + i]);
            let z: u32 = lines[6 + i]
                .split_whitespace()
                .next()
                .expect("an atomic number")
                .parse()
                .expect("an integer atomic number");
            (z, [row[2], row[3], row[4]])
        })
        .collect();
    let values = lines[6 + natoms..]
        .iter()
        .flat_map(|l| l.split_whitespace())
        .map(|t| t.parse::<f64>().expect("value"))
        .collect();
    Parsed {
        counts,
        origin,
        spacing,
        atoms,
        values,
    }
}

/// Riemann sum of a parsed cube.
fn integrate(p: &Parsed, f: impl Fn(f64) -> f64) -> f64 {
    let volume = p.spacing[0] * p.spacing[1] * p.spacing[2];
    p.values.iter().map(|v| f(*v)).sum::<f64>() * volume
}

fn cubes_of(mol: &Molecule, basis_name: &str, fields: &[Field], spacing: f64) -> Vec<String> {
    let (basis, scf) = converged(mol, basis_name);
    let grid = CubeGrid::around(mol, spacing, DEFAULT_PADDING).expect("grid");
    let orbitals = Orbitals {
        coefficients: &scf.coefficients,
        energies: &scf.orbital_energies,
        occupied: scf.n_occupied,
    };
    render(
        &Ctx::new(),
        mol,
        &basis,
        &scf.density,
        Some(orbitals),
        fields,
        &grid,
    )
    .expect("cubes")
    .into_iter()
    .map(|c| c.contents)
    .collect()
}

/// **The density integrates to the electron count, and converges to it.**
///
/// One integral at one spacing proves little: a field wrong by a constant
/// factor would still be a smooth function, and a tolerance loose enough to
/// admit a coarse grid is loose enough to admit that. Two spacings settle it —
/// the coarse grid's error must *shrink* when the grid tightens, which a
/// scaling error cannot imitate because it does not depend on the spacing at
/// all.
#[test]
fn the_density_cube_integrates_to_the_electron_count() {
    let mol = molecule(WATER);
    let electrons = f64::from(mol.n_electrons().expect("electrons"));

    let coarse = parse(&cubes_of(&mol, "STO-3G", &[Field::Density], 0.4)[0]);
    let fine = parse(&cubes_of(&mol, "STO-3G", &[Field::Density], 0.2)[0]);

    let coarse_error = (integrate(&coarse, |v| v) - electrons).abs();
    let fine_error = (integrate(&fine, |v| v) - electrons).abs();
    assert!(
        fine_error < 0.05 * electrons,
        "the density integrates to {:.4} against {electrons} electrons",
        integrate(&fine, |v| v)
    );
    assert!(
        fine_error < coarse_error,
        "halving the spacing must improve the integral, not merely keep it inside a \
         tolerance: {coarse_error:.4} at 0.4 bohr against {fine_error:.4} at 0.2"
    );
    // The density is a probability density and cannot be negative anywhere.
    assert!(
        fine.values.iter().all(|v| *v > -1e-12),
        "a negative density voxel means the contraction, not the grid, is wrong"
    );
    eprintln!(
        "water RHF/STO-3G: ∫ρ = {:.4} at 0.4 bohr, {:.4} at 0.2, against {electrons}",
        integrate(&coarse, |v| v),
        integrate(&fine, |v| v)
    );
}

/// **Orbitals are orthonormal, which is what a scaling error cannot survive.**
///
/// `∫|φ_i|² = 1` fixes the normalization the density integral alone would let
/// slide, and `∫φ_i φ_j = 0` for `i ≠ j` fixes the coefficients: two orbitals
/// that were both scaled, or both taken from the wrong column, still integrate
/// to one each and would only fail here.
#[test]
fn orbital_cubes_are_orthonormal() {
    let mol = molecule(WATER);
    let (basis, scf) = converged(&mol, "STO-3G");
    let grid = CubeGrid::around(&mol, 0.2, DEFAULT_PADDING).expect("grid");
    let orbitals = Orbitals {
        coefficients: &scf.coefficients,
        energies: &scf.orbital_energies,
        occupied: scf.n_occupied,
    };
    let rendered = render(
        &Ctx::new(),
        &mol,
        &basis,
        &scf.density,
        Some(orbitals),
        &[Field::Homo, Field::Lumo],
        &grid,
    )
    .expect("cubes");
    assert_eq!(rendered[0].name, "homo.cube");
    assert_eq!(rendered[1].name, "lumo.cube");

    let homo = parse(&rendered[0].contents);
    let lumo = parse(&rendered[1].contents);
    let volume = homo.spacing[0] * homo.spacing[1] * homo.spacing[2];

    for (name, cube) in [("homo", &homo), ("lumo", &lumo)] {
        let norm = integrate(cube, |v| v * v);
        assert!(
            (norm - 1.0).abs() < 0.05,
            "∫|{name}|² = {norm:.4}, not one; the coefficients or the normalization are wrong"
        );
    }
    let overlap: f64 = homo
        .values
        .iter()
        .zip(&lumo.values)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        * volume;
    assert!(
        overlap.abs() < 0.02,
        "the HOMO and LUMO overlap by {overlap:.4}; converged orbitals are orthogonal"
    );
    eprintln!(
        "water RHF/STO-3G: ∫|HOMO|² = {:.4}, ∫|LUMO|² = {:.4}, ⟨HOMO|LUMO⟩ = {overlap:.4}",
        integrate(&homo, |v| v * v),
        integrate(&lumo, |v| v * v)
    );
}

/// **The potential cube is the same quantity the charges are fitted to.**
///
/// Not "close to" — the cube's electron term is the routine the ESP fit calls,
/// so away from the nuclei the two must agree to the file's own five decimal
/// digits. Points near a nucleus are excluded because the cube clamps the
/// nuclear singularity, which is a documented difference rather than a
/// disagreement, and a test that ignored it would be asserting the clamp does
/// not exist.
#[test]
fn the_potential_cube_agrees_with_the_routine_the_charges_use() {
    let mol = molecule(WATER);
    let (basis, scf) = converged(&mol, "STO-3G");
    let text = &cubes_of(&mol, "STO-3G", &[Field::Potential], 0.5)[0];
    let cube = parse(text);

    // A handful of voxels spread through the box, each checked against a fresh
    // evaluation at the coordinate the header says it sits at.
    let mut checked = 0;
    for (ix, iy, iz) in [(3, 4, 5), (7, 2, 9), (10, 10, 10), (1, 12, 6)] {
        if ix >= cube.counts[0] || iy >= cube.counts[1] || iz >= cube.counts[2] {
            continue;
        }
        let point = [
            cube.origin[0] + cube.spacing[0] * ix as f64,
            cube.origin[1] + cube.spacing[1] * iy as f64,
            cube.origin[2] + cube.spacing[2] * iz as f64,
        ];
        let nearest = mol
            .atoms
            .iter()
            .map(|a| {
                let d = [
                    point[0] - a.position.x,
                    point[1] - a.position.y,
                    point[2] - a.position.z,
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .fold(f64::MAX, f64::min);
        if nearest < 0.5 {
            continue;
        }

        let electronic =
            qemicore_ints::esp::electron_potential(&Ctx::new(), &basis, &scf.density, &[point])
                .expect("potential")[0];
        let nuclear: f64 = mol
            .atoms
            .iter()
            .map(|a| {
                let d = [
                    point[0] - a.position.x,
                    point[1] - a.position.y,
                    point[2] - a.position.z,
                ];
                f64::from(a.z) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .sum();
        let expected = nuclear - electronic;

        let index = (ix * cube.counts[1] + iy) * cube.counts[2] + iz;
        let written = cube.values[index];
        assert!(
            (written - expected).abs() < 1e-5 * expected.abs().max(1e-3),
            "voxel ({ix},{iy},{iz}) at {point:?} holds {written:.8} where the routine the \
             charge fit uses gives {expected:.8}"
        );
        checked += 1;
    }
    assert!(
        checked >= 3,
        "only {checked} voxels were far enough to check"
    );

    // And the geometry in the file is the molecule that was run: a cube with
    // the right field over the wrong atoms is a picture of nothing.
    assert_eq!(cube.atoms.len(), mol.atoms.len());
    for ((z, position), atom) in cube.atoms.iter().zip(&mol.atoms) {
        assert_eq!(*z, atom.z);
        assert!((position[2] - atom.position.z).abs() < 1e-5);
    }
}

/// **Refusals: what cannot be drawn says so.**
///
/// A plain orbital name with no restricted set behind it is the one that
/// matters. UHF has two sets of orbitals, and a code that quietly renders the
/// alpha set produces a picture that is right half the time with nothing on it
/// saying which half — exactly the plausible-but-wrong output this engine
/// refuses to return. The refusal names the spin-labelled spelling that does
/// say which, and `cube/spin_orbitals.rs` checks that spelling. The density and
/// the potential are unaffected, and the test asserts that too, since a refusal
/// that took the whole job with it would be worse than the silence it replaced.
#[test]
fn what_cannot_be_drawn_is_refused_and_the_rest_still_is() {
    let mol = molecule(WATER);
    let (basis, scf) = converged(&mol, "STO-3G");
    let grid = CubeGrid::around(&mol, 0.6, DEFAULT_PADDING).expect("grid");
    let ctx = Ctx::new();

    let no_orbitals = render(
        &ctx,
        &mol,
        &basis,
        &scf.density,
        None,
        &[Field::Homo],
        &grid,
    )
    .expect_err("must refuse");
    assert_eq!(no_orbitals.code(), "INVALID_INPUT");
    assert!(
        no_orbitals.to_string().contains("restricted"),
        "the refusal must say why: {no_orbitals}"
    );
    assert!(
        no_orbitals.to_string().contains("\"alpha-homo\""),
        "the refusal must say how an open-shell orbital is asked for: {no_orbitals}"
    );

    // Without orbitals the density and the potential are still available.
    let still = render(
        &ctx,
        &mol,
        &basis,
        &scf.density,
        None,
        &[Field::Density, Field::Potential],
        &grid,
    )
    .expect("density and potential need no orbitals");
    assert_eq!(still.len(), 2);

    let orbitals = Orbitals {
        coefficients: &scf.coefficients,
        energies: &scf.orbital_energies,
        occupied: scf.n_occupied,
    };
    let past_the_end = render(
        &ctx,
        &mol,
        &basis,
        &scf.density,
        Some(orbitals),
        &[Field::Orbital(999)],
        &grid,
    )
    .expect_err("must refuse");
    assert_eq!(past_the_end.code(), "INVALID_INPUT");

    assert!(
        Field::parse("mo:0").is_err(),
        "orbitals are numbered from one"
    );
    assert!(Field::parse("mo:x").is_err(), "an index must parse");
    let unknown = Field::parse("wavefunction").expect_err("unknown");
    assert!(
        unknown.to_string().contains("density"),
        "the refusal must list what exists: {unknown}"
    );
    for (name, field) in [
        ("density", Field::Density),
        ("esp", Field::Potential),
        ("homo", Field::Homo),
        ("lumo", Field::Lumo),
    ] {
        assert_eq!(Field::parse(name).expect("parse"), field);
        assert_eq!(field.name(), name);
    }
    assert_eq!(Field::parse("potential").expect("alias"), Field::Potential);
    assert_eq!(Field::Orbital(5).file_name(), "mo-5.cube");
    // The unknown-name refusal lists the open-shell spellings too.
    assert!(unknown.to_string().contains("\"alpha:<n>\""), "{unknown}");
}

/// **Reachable, and the request is inside the job's identity.**
///
/// The reachability rule again. The fields are hashed because a job that produces files
/// is not the job that does not; the *directory* is not, because a path is a
/// property of the invocation. Both halves are asserted, since getting the
/// second one wrong would fork the run id of every cube job by where someone
/// chose to put its output.
#[test]
fn the_job_spec_reaches_it_and_the_fields_are_identity() {
    let ctx = Ctx::new();
    let plain = JobSpec::from_json(&request("")).expect("spec");
    let bare = qemicore::workflow::execute(&ctx, &plain).expect("run");

    let asked = JobSpec::from_json(&request(",\"cubes\":[\"density\",\"homo\"]")).expect("spec");
    let (result, exports) = qemicore::workflow::execute_with_exports(&ctx, &asked).expect("run");
    let cubes = exports.cubes;
    assert!(exports.molden.is_none(), "no molden file was asked for");
    assert_eq!(cubes.len(), 2);
    assert_eq!(cubes[0].name, "density.cube");
    assert_eq!(cubes[1].name, "homo.cube");
    assert!(
        cubes[0].contents.contains("density"),
        "the title names the field"
    );
    assert_ne!(
        result.run.id, bare.run.id,
        "a job that renders files is not the job that does not"
    );
    // The energy is untouched by asking for a picture of it.
    assert!(
        (result.energy.total - bare.energy.total).abs() < 1e-12,
        "a cube request must not move the energy: {} against {}",
        result.energy.total,
        bare.energy.total
    );

    // A different field list is a different job.
    let other = JobSpec::from_json(&request(",\"cubes\":[\"density\"]")).expect("spec");
    let single = qemicore::workflow::execute(&ctx, &other).expect("run");
    assert_ne!(single.run.id, result.run.id);

    // `execute` runs the same job and simply drops the files.
    let dropped = qemicore::workflow::execute(&ctx, &asked).expect("run");
    assert_eq!(dropped.run.id, result.run.id);

    let repeated =
        JobSpec::from_json(&request(",\"cubes\":[\"density\",\"density\"]")).expect("spec");
    let refused = qemicore::workflow::execute(&ctx, &repeated).expect_err("must refuse");
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert!(refused.to_string().contains("twice"), "{refused}");
}

/// The command line writes the files, and refuses to guess where they go.
#[test]
fn the_command_line_writes_the_files() {
    let Some(bin) = binary() else { return };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("qemicore-cube-test-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let job = dir.join("job.json");
    let out = dir.join("result.json");
    let cubes = dir.join("cubes");
    std::fs::write(
        &job,
        request(",\"cubes\":[\"density\",\"spin-density\",\"esp\"]"),
    )
    .expect("write");

    // Without a directory the run is refused rather than writing somewhere
    // chosen for the caller.
    let missing = Command::new(&bin)
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .output()
        .expect("run");
    assert!(
        !missing.status.success(),
        "a cube request with nowhere to put the files must fail"
    );

    let run = Command::new(&bin)
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .args(["--cube-dir".as_ref(), cubes.as_os_str()])
        .output()
        .expect("run");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    for name in ["density.cube", "spin-density.cube", "esp.cube"] {
        let path = cubes.join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let parsed = parse(&text);
        if name == "spin-density.cube" {
            assert!(parsed.values.iter().all(|v| v.to_bits() == 0));
        }
        assert_eq!(parsed.atoms.len(), 2, "{name} must carry the molecule");
        assert_eq!(
            parsed.values.len(),
            parsed.counts[0] * parsed.counts[1] * parsed.counts[2],
            "{name} must carry every voxel it declares"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn representation_field_dispatch_refuses_malformed_shapes_and_admits_combined_workspace() {
    use qemicore_tensor::dense::Matrix;
    let mol = molecule("1\nhelium\nHe 0 0 0\n");
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::identity(1);
    let grid = CubeGrid {
        origin: [0.; 3],
        spacing: [0.2; 3],
        counts: [1; 3],
    };
    let ctx = Ctx::new();
    let bad_density = Matrix::square(0);
    assert_eq!(
        render(
            &ctx,
            &mol,
            &basis,
            &bad_density,
            None,
            &[Field::Density],
            &grid
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let coefficients = Matrix::zeros(1, 0);
    let bad_orbitals = Orbitals {
        coefficients: &coefficients,
        energies: &[],
        occupied: 1,
    };
    for field in [Field::Orbital(0), Field::Homo] {
        assert_eq!(
            render(
                &ctx,
                &mol,
                &basis,
                &density,
                Some(bad_orbitals),
                &[field],
                &grid
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let too_large = CubeGrid {
        counts: [usize::MAX; 3],
        ..grid.clone()
    };
    assert_eq!(
        render(
            &ctx,
            &mol,
            &basis,
            &density,
            None,
            &[Field::Density],
            &too_large
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    // One point: 24-byte raw coordinate, 8-byte output, 24-byte typed point,
    // and the property sampler's fixed one-MiB working class.
    let bytes = (1 << 20) + 56;
    let small = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        render(
            &small,
            &mol,
            &basis,
            &density,
            None,
            &[Field::Density],
            &grid
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(
        render(
            &exact,
            &mol,
            &basis,
            &density,
            None,
            &[Field::Density],
            &grid
        )
        .is_ok()
    );
    assert_eq!(exact.memory().used(), 0);
}

/// The grid the executor builds is the documented default, and it moves with
/// the molecule.
#[test]
fn the_default_grid_is_the_documented_one() {
    let mol = molecule(WATER);
    let grid = CubeGrid::around(&mol, DEFAULT_SPACING, DEFAULT_PADDING).expect("grid");
    assert!((grid.spacing[0] - DEFAULT_SPACING).abs() < 1e-12);
    assert!(grid.cell_volume() > 0.0);
    assert!(!grid.is_empty());

    let moved = Molecule::new(
        mol.atoms
            .iter()
            .map(|a| qemicore_mol::Atom {
                z: a.z,
                position: Point::bohr(a.position.x + 5.0, a.position.y, a.position.z),
            })
            .collect(),
        0,
        1,
    )
    .expect("translated");
    let shifted = CubeGrid::around(&moved, DEFAULT_SPACING, DEFAULT_PADDING).expect("grid");
    assert_eq!(
        grid.counts, shifted.counts,
        "a translated molecule needs the same box, in a different place"
    );
    assert!((shifted.origin[0] - grid.origin[0] - 5.0).abs() < 1e-9);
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
