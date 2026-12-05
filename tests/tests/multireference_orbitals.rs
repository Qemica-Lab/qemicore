//! The orbitals a multireference job exports: its own, not the reference's.
//!
//! `task.molden` and `task.cubes` on a CASSCF, NEVPT2 or CASPT2 energy write
//! the optimised core and external orbitals and the natural orbitals of the
//! active space, with their occupations (`qemicore_workflow::multireference::
//! orbitals`). These tests hold the files to the result beside them and to
//! two independent facts: a space its electrons fill gives the Hartree–Fock
//! orbital energies, and a density cube is the occupation-weighted sum of the
//! squared orbital cubes.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow::{self, Exports};

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";
/// Stretched, so the two natural occupations are far from 2 and 0.
const H2: &str = "H 0 0 0\\nH 0 0 1.4\\n";

fn run(geometry: &str, mult: u32, method: &str, basis: &str, task: &str) -> (CalcResult, Exports) {
    let json = format!(
        r#"{{"mol":{{"geom":"{geometry}","mult":{mult}}},"method":{method},"task":{task}}}"#,
        method = method.replace("BASIS", basis)
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    let (result, exports) = workflow::execute_with_exports(&Ctx::new(), &spec).expect("execute");
    // Stretched H₂ carries a reference-instability warning; a failure does not pass.
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.error.is_none(), "{:?}", result.error);
    (result, exports)
}

fn refused(geometry: &str, method: &str, task: &str) -> String {
    let json = format!(r#"{{"mol":{{"geom":"{geometry}"}},"method":{method},"task":{task}}}"#);
    let spec = JobSpec::from_json(&json).expect("spec");
    match workflow::execute_with_exports(&Ctx::new(), &spec) {
        Err(e) => e.to_string(),
        Ok((result, _)) => {
            assert_ne!(result.status, Status::Ok, "the job ran");
            format!("{:?}", result.error)
        }
    }
}

const CASSCF: &str = r#"{"method":"CASSCF","basis":"BASIS"}"#;

/// The values of a cube and the volume of one voxel.
fn cube(text: &str) -> (Vec<f64>, f64) {
    let lines: Vec<&str> = text.lines().collect();
    let numbers = |line: &str| -> Vec<f64> {
        line.split_whitespace()
            .map(|t| t.parse().expect("number"))
            .collect()
    };
    let atoms: usize = lines[2]
        .split_whitespace()
        .next()
        .expect("atom count")
        .parse()
        .expect("an integer");
    let volume: f64 = (0..3).map(|k| numbers(lines[3 + k])[1 + k]).product();
    let values = lines[6 + atoms..]
        .iter()
        .flat_map(|l| l.split_whitespace())
        .map(|t| t.parse::<f64>().expect("value"))
        .collect();
    (values, volume)
}

fn occupations_of(molden: &str) -> Vec<f64> {
    molden
        .lines()
        .filter_map(|line| line.trim().strip_prefix("Occup="))
        .map(|value| value.trim().parse().expect("occupation"))
        .collect()
}

/// **The file and the table are the job's own orbitals.** Water, CAS(4,4) in
/// 6-31G: three core orbitals at occupation 2, the four natural orbitals of
/// the active space at the occupations the result reports, six external ones
/// at 0 — in the table, in the molden file and in the cube's own line. A
/// second run writes the same bytes.
#[test]
fn the_export_is_the_jobs_own_orbitals() {
    let task = r#"{"prop":"energy","molden":true,"cubes":["density","mo:4","mo:8"],"active_space":{"electrons":4,"orbitals":4}}"#;
    let (result, exports) = run(WATER, 1, CASSCF, "6-31G", task);
    let block = result.multireference.as_ref().expect("multireference");
    let natural = &block.casscf.as_ref().expect("casscf").natural_occupations;
    let table = result.orbitals.as_ref().expect("orbital table");
    assert_eq!(table.reference, "natural");
    assert_eq!(table.sets.len(), 1);
    let set = &table.sets[0];
    assert_eq!(set.spin, None);
    let mut expected = vec![2.0; block.space.core_orbitals];
    expected.extend(natural);
    expected.resize(13, 0.0);
    assert_eq!(bits(&set.occupations), bits(&expected));
    assert_eq!(set.energies.len(), 13);
    assert!(set.energies.iter().all(|e| e.is_finite()));
    let electrons: f64 = set.occupations.iter().sum();
    assert!((electrons - 10.0).abs() < 1e-10, "{electrons}");
    // The last orbital holding one electron or more, and the one after it.
    assert_eq!((set.homo, set.lumo), (Some(4), Some(5)));
    // PySCF 2.13.1, CASSCF(4,4) on the same geometry and basis (E within 1e-8
    // Eh of this job's): `cas_natorb()` orbitals and `⟨p| h + veff(make_rdm1())
    // |p⟩`. The active values one by one; the core and external ones by their
    // sums, which a rotation inside either block leaves alone.
    for (found, pyscf) in set.energies[3..7]
        .iter()
        .zip([-0.836_760, -0.704_148, 0.758_629, 0.738_494])
    {
        assert!(
            (found - pyscf).abs() < 2e-5,
            "{found} against PySCF {pyscf}"
        );
    }
    let core: f64 = set.energies[..3].iter().sum();
    let external: f64 = set.energies[7..].iter().sum();
    assert!((core + 22.130_762).abs() < 2e-5, "core sum {core}");
    assert!(
        (external - 6.692_619).abs() < 2e-5,
        "external sum {external}"
    );
    for (found, pyscf) in natural
        .iter()
        .zip([1.978_214, 1.975_204, 0.023_577, 0.023_006])
    {
        assert!(
            (found - pyscf).abs() < 2e-6,
            "{found} against PySCF {pyscf}"
        );
    }

    let molden = exports.molden.as_deref().expect("molden");
    let written = occupations_of(molden);
    assert_eq!(written.len(), 13);
    for (file, table) in written.iter().zip(&set.occupations) {
        assert!((file - table).abs() < 1e-6, "{file} against {table}");
    }

    let names: Vec<&str> = exports.cubes.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["density.cube", "mo-4.cube", "mo-8.cube"]);
    let line = |index: usize| {
        exports.cubes[index]
            .contents
            .lines()
            .nth(1)
            .expect("subtitle")
    };
    assert!(
        line(1).starts_with("active natural orbital 4 (1 of 4), occupation 1.97"),
        "{}",
        line(1)
    );
    assert!(line(2).starts_with("external orbital 8"), "{}", line(2));

    let (again, repeated) = run(WATER, 1, CASSCF, "6-31G", task);
    assert_eq!(repeated.molden.as_deref(), Some(molden));
    assert_eq!(again.orbitals, result.orbitals);
    for (a, b) in repeated.cubes.iter().zip(&exports.cubes) {
        assert_eq!(a.contents, b.contents, "{}", a.name);
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// **A space the electrons fill gives the Hartree–Fock orbital energies.**
/// CAS(2,1) holds one configuration: the density is the Hartree–Fock one and
/// the orbitals are the reference's, so the Fock expectation values written
/// for them are the canonical orbital energies of an RHF job — computed here
/// by another route (`h + J − ½K` of the exported density against the SCF's
/// own eigenvalues).
#[test]
fn a_filled_space_gives_the_hartree_fock_orbital_energies() {
    let (cas, _) = run(
        WATER,
        1,
        CASSCF,
        "STO-3G",
        r#"{"prop":"energy","molden":true,"active_space":{"electrons":2,"orbitals":1}}"#,
    );
    let (rhf, _) = run(
        WATER,
        1,
        r#"{"method":"RHF","basis":"BASIS"}"#,
        "STO-3G",
        r#"{"prop":"energy","molden":true}"#,
    );
    let natural = &cas.orbitals.as_ref().expect("table").sets[0];
    let canonical = &rhf.orbitals.as_ref().expect("table").sets[0];
    assert_eq!(natural.occupations, canonical.occupations);
    assert_eq!(natural.energies.len(), canonical.energies.len());
    for (found, expected) in natural.energies.iter().zip(&canonical.energies) {
        assert!(
            (found - expected).abs() < 1e-7,
            "{found} against the RHF orbital energy {expected}"
        );
    }
    assert!((cas.energy.total - rhf.energy.total).abs() < 1e-9);
}

/// **The density cube is the occupation-weighted sum of the squared orbital
/// cubes.** Stretched H₂, CAS(2,2), no core: `ρ = n₁φ₁² + n₂φ₂²` at every
/// voxel, with the occupations of the result. The orbitals are orthonormal on
/// the grid, and the density integrates to two electrons. A density taken
/// from the Hartree–Fock reference would be `2φ₁²`.
#[test]
fn the_density_cube_is_the_natural_orbitals_density() {
    let (result, exports) = run(
        H2,
        1,
        CASSCF,
        "6-31G",
        r#"{"prop":"energy","cubes":["density","mo:1","mo:2","spin-density"],"active_space":{"electrons":2,"orbitals":2}}"#,
    );
    let set = &result.orbitals.as_ref().expect("table").sets[0];
    let (n1, n2) = (set.occupations[0], set.occupations[1]);
    assert!(n1 < 1.95 && n2 > 0.05, "a correlated pair: {n1}, {n2}");
    assert!((n1 + n2 - 2.0).abs() < 1e-10);
    let (density, volume) = cube(&exports.cubes[0].contents);
    let (first, _) = cube(&exports.cubes[1].contents);
    let (second, _) = cube(&exports.cubes[2].contents);
    let (spin, _) = cube(&exports.cubes[3].contents);
    let mut worst = 0.0_f64;
    let mut reference_gap = 0.0_f64;
    for ((rho, a), b) in density.iter().zip(&first).zip(&second) {
        worst = worst.max((rho - (n1 * a * a + n2 * b * b)).abs());
        reference_gap = reference_gap.max((rho - 2.0 * a * a).abs());
    }
    // Cube values are printed to six significant figures.
    assert!(worst < 2e-6, "ρ − Σ n φ² reaches {worst:e}");
    assert!(
        reference_gap > 1e-3,
        "the density is not 2φ₁²: {reference_gap:e}"
    );
    let integral = |values: &[f64], other: &[f64]| -> f64 {
        values.iter().zip(other).map(|(a, b)| a * b).sum::<f64>() * volume
    };
    let electrons = density.iter().sum::<f64>() * volume;
    // The default box cuts the tails: about one per cent of the density.
    assert!((electrons - 2.0).abs() < 0.05, "∫ρ = {electrons}");
    assert!((integral(&first, &first) - 1.0).abs() < 0.05);
    assert!((integral(&second, &second) - 1.0).abs() < 0.05);
    assert!(integral(&first, &second).abs() < 1e-3);
    // A singlet has no spin density anywhere.
    assert!(spin.iter().all(|v| v.abs() < 1e-9));
    eprintln!(
        "H2 CAS(2,2)/6-31G at 1.4 Å: n = {n1:.4}, {n2:.4}; ∫ρ = {electrons:.4}; \
         max |ρ − Σnφ²| = {worst:e}"
    );
}

/// **An open shell.** Triplet H₂ in CAS(2,2): one electron in each natural
/// orbital, the spin density integrates to two, and it is the density.
#[test]
fn a_triplet_writes_its_spin_density() {
    let (result, exports) = run(
        H2,
        3,
        CASSCF,
        "6-31G",
        r#"{"prop":"energy","molden":true,"cubes":["density","spin-density"],"active_space":{"electrons":2,"orbitals":2}}"#,
    );
    let set = &result.orbitals.as_ref().expect("table").sets[0];
    assert!((set.occupations[0] - 1.0).abs() < 1e-10 && (set.occupations[1] - 1.0).abs() < 1e-10);
    assert_eq!((set.homo, set.lumo), (Some(1), Some(2)));
    let (density, volume) = cube(&exports.cubes[0].contents);
    let (spin, _) = cube(&exports.cubes[1].contents);
    let unpaired = spin.iter().sum::<f64>() * volume;
    assert!((unpaired - 2.0).abs() < 0.05, "∫(ρα − ρβ) = {unpaired}");
    let worst = density
        .iter()
        .zip(&spin)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        worst < 2e-6,
        "two parallel spins: ρ = ρα − ρβ, off by {worst:e}"
    );
    assert_eq!(
        occupations_of(exports.molden.as_deref().expect("molden")).len(),
        4
    );
}

/// **The perturbation theories export the CASSCF's orbitals**, which they do
/// not relax, and a state average its averaged natural orbitals.
#[test]
fn nevpt2_and_a_state_average_export_too() {
    let task = r#"{"prop":"energy","molden":true,"active_space":{"electrons":2,"orbitals":2}}"#;
    let (casscf, plain) = run(H2, 1, CASSCF, "6-31G", task);
    let (nevpt2, corrected) = run(
        H2,
        1,
        r#"{"method":"NEVPT2","basis":"BASIS"}"#,
        "6-31G",
        task,
    );
    assert_eq!(nevpt2.orbitals, casscf.orbitals);
    assert_eq!(corrected.molden, plain.molden);
    assert!(nevpt2.energy.total < casscf.energy.total);

    let (averaged, files) = run(
        H2,
        1,
        r#"{"method":"CASSCF","basis":"BASIS","multireference":{"states":2}}"#,
        "6-31G",
        task,
    );
    let set = &averaged.orbitals.as_ref().expect("table").sets[0];
    assert_eq!(
        averaged.orbitals.as_ref().expect("table").reference,
        "natural"
    );
    let electrons: f64 = set.occupations.iter().sum();
    assert!((electrons - 2.0).abs() < 1e-10);
    // Two states share the pair: the average is less polarised than one state.
    assert!(set.occupations[1] > casscf.orbitals.as_ref().expect("table").sets[0].occupations[1]);
    assert!(files.molden.is_some());
}

/// **A CASSCF says how much of its starting space it kept.** N₂ started on a
/// pick of the σ pair (orbitals 5 and 10) converges to the π pair — the
/// energy is the π window's to the last digits — and the result used to name
/// the picked orbitals and say nothing. `start_retained` is zero for both,
/// and `ACTIVE_SPACE_MOVED` warns. Stretched H₂ keeps its σ and σ*; water's
/// four-orbital window loses its out-of-plane lone pair to the core.
#[test]
fn a_casscf_reports_how_much_of_its_starting_space_it_kept() {
    let n2 = "N 0 0 0\\nN 0 0 1.0977";
    let casscf = |geometry: &str, basis: &str, space: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"{geometry}"}},"method":{{"method":"CASSCF","basis":"{basis}"}},"task":{{"prop":"energy","active_space":{space}}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        assert!(result.error.is_none(), "{:?}", result.error);
        result
    };
    let kept = |result: &CalcResult| {
        result
            .multireference
            .as_ref()
            .and_then(|block| block.casscf.as_ref())
            .expect("casscf")
            .start_retained
            .clone()
    };
    let moved = |result: &CalcResult| {
        result
            .warnings
            .iter()
            .any(|w| w.code == "ACTIVE_SPACE_MOVED")
    };

    let picked = casscf(
        n2,
        "cc-pVDZ",
        r#"{"selection":"picked","picked_orbitals":[5,10]}"#,
    );
    let window = casscf(n2, "cc-pVDZ", r#"{"electrons":2,"orbitals":2}"#);
    assert!(
        (picked.energy.total - window.energy.total).abs() < 1e-7,
        "the σ pick {} against the π window {}",
        picked.energy.total,
        window.energy.total
    );
    let lost = kept(&picked);
    assert_eq!(lost.len(), 2);
    assert!(lost.iter().all(|fraction| *fraction < 0.01), "{lost:?}");
    assert!(moved(&picked));
    let warning = picked
        .warnings
        .iter()
        .find(|w| w.code == "ACTIVE_SPACE_MOVED")
        .expect("the warning");
    assert!(
        warning
            .message
            .contains("starting active orbitals 1 (0%), 2 (0%) of 2"),
        "{}",
        warning.message
    );

    // The π window starts on one orbital of a degenerate pair and may end on
    // another orientation of it: its fractions are anything between 0 and 1,
    // which is why only an orbital that is essentially gone is warned about.
    let rotated = kept(&window);
    assert!(
        rotated.iter().all(|f| (0.0..=1.0 + 1e-10).contains(f)),
        "{rotated:?}"
    );

    // A space with nothing to rotate into keeps its orbitals: stretched H₂'s
    // σ and σ* stay σ and σ*.
    let hydrogen = casscf(H2, "6-31G", r#"{"electrons":2,"orbitals":2}"#);
    let stayed = kept(&hydrogen);
    assert!(stayed.iter().all(|fraction| *fraction > 0.9), "{stayed:?}");
    assert!(!moved(&hydrogen));

    // Water's four-orbital window holds the out-of-plane lone pair, which has
    // no partner of its symmetry among the four: the optimisation puts it in
    // the core and takes the other O–H bonding orbital in its place. By
    // symmetry nothing of it is left, and the job says which orbital.
    let water = casscf(WATER, "6-31G", r#"{"electrons":4,"orbitals":4}"#);
    let fractions = kept(&water);
    assert_eq!(fractions.len(), 4);
    assert!(fractions[1] < 1e-10, "{fractions:?}");
    for kept in [fractions[0], fractions[2], fractions[3]] {
        assert!((0.1..=1.0 + 1e-10).contains(&kept), "{fractions:?}");
    }
    let said = water
        .warnings
        .iter()
        .find(|w| w.code == "ACTIVE_SPACE_MOVED")
        .expect("the warning");
    assert!(
        said.message.contains("starting active orbital 2 (0%) of 4"),
        "{}",
        said.message
    );
    eprintln!(
        "N2 σ pick kept {lost:?}; π window {rotated:?}; H2 {stayed:?}; water CAS(4,4) \
         {fractions:?}"
    );
}

/// **What is not exported is refused by name**: selected CI, a factorised
/// route, a derivative job, and a frontier name on a fractionally occupied
/// set.
#[test]
fn refusals() {
    let space = r#""active_space":{"electrons":2,"orbitals":2}"#;
    for (name, method, task, says) in [
        (
            "selected CI",
            r#"{"method":"SCI","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"energy","molden":true,{space}}}"#),
            "task.molden on a SCI job",
        ),
        (
            "a fitted job",
            r#"{"method":"CASSCF","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"energy","molden":true,{space}}}"#),
            "",
        ),
        (
            "a gradient",
            r#"{"method":"CASSCF","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"gradient","cubes":["density"],{space}}}"#),
            "task.cubes on a CASSCF job with task.prop = \"gradient\"",
        ),
        (
            "a frontier name",
            r#"{"method":"CASSCF","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"energy","cubes":["homo"],{space}}}"#),
            "the cube \"homo\" on a CASSCF job",
        ),
        (
            "a charge analysis is still the reference's",
            r#"{"method":"CASSCF","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"energy","charges":"mulliken",{space}}}"#),
            "task.charges on a multireference job",
        ),
        (
            "the pair-density energy admits no export at its own door",
            r#"{"method":"MC-PDFT","basis":"6-31G"}"#.to_string(),
            format!(r#"{{"prop":"energy","molden":true,{space}}}"#),
            "MC-PDFT on a job with task.molden",
        ),
    ] {
        if says.is_empty() {
            continue;
        }
        let text = refused(H2, &method, &task);
        assert!(text.contains(says), "{name}: {text}");
    }
    // The factorised route, which the engine block names.
    let json = format!(
        r#"{{"mol":{{"geom":"{H2}"}},"method":{{"method":"CASSCF","basis":"6-31G"}},"engine":{{"fock":"df"}},"task":{{"prop":"energy","molden":true,{space}}}}}"#
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    let text = match workflow::execute_with_exports(&Ctx::new(), &spec) {
        Err(e) => e.to_string(),
        Ok((result, _)) => format!("{:?}", result.error),
    };
    assert!(
        text.contains("task.molden on a factorised CASSCF job"),
        "{text}"
    );
    // An orbital past the set.
    let text = refused(
        H2,
        r#"{"method":"CASSCF","basis":"6-31G"}"#,
        &format!(r#"{{"prop":"energy","cubes":["mo:9"],{space}}}"#),
    );
    assert!(text.contains("orbital 9 was asked for"), "{text}");
}
