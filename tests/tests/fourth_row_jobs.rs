//! The fourth row (K–Kr) through the public job surface, against PySCF.
//!
//! Every job below is an ordinary [`JobSpec`] run by [`workflow::execute`]: the
//! row-4 basis files, the default SAD guess (now with the K–Kr ground
//! configurations), the conventional frozen core (ORCA's: `[Ne]` for K–Zn,
//! `[Ar]` for Ga–Kr), the molecular grid's K–Kr Bragg–Slater radii and the X2C
//! route all reached from a job, not from a library call.
//!
//! The references are `tests/fixtures/fourth-row/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's own basis numbers
//! (the fixture's README has the script, versions and date). No test runs
//! Python.
//!
//! - RHF, UHF, X2C-RHF and frozen-core MP2 agree to [`TOL`] = 1e-8 Eh.
//! - PBE is held to the grid: PySCF integrates on its level-9 grid
//!   (converged to 1e-12 against (300, 974)); qemicore on its fine preset
//!   (Mura–Knowles 90 × Gauss–Legendre degree 41, unpruned) to
//!   [`FINE_GRID_TOL`] and on (150, 59) to [`DENSE_GRID_TOL`].
//!
//! - The X2C operator on Zn and Kr is compared by the eigenvalues of its core
//!   Hamiltonian to the same 1e-8 (relative), which no SCF state can blur.
//!
//! What is not compared, and why, is in the README: Zn and Cu in STO-3G have
//! broken-symmetry SCF solutions far below their spherical states, so only
//! their 6-31G states are SCF references; Sc and Fe atoms (one d electron,
//! one beta d electron) have orientation-dependent UHF states; and X2C in
//! 6-31G on Zn and Kr is refused by qemicore's decontracted-metric floor
//! (1e-10), which PySCF's canonical orthogonalisation passes.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Energy agreement for SCF, X2C and MP2, Hartree.
const TOL: f64 = 1e-8;
/// PBE agreement on qemicore's fine preset, unpruned, Hartree (measured
/// 1.4e-6).
const FINE_GRID_TOL: f64 = 2e-6;
/// PBE agreement on a (150, 59) unpruned grid, Hartree (measured 1.1e-8).
const DENSE_GRID_TOL: f64 = 5e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/fourth-row/pyscf-reference.json"))
        .expect("fixture")
}

fn system<'a>(fixture: &'a Value, label: &str) -> &'a Value {
    fixture["systems"]
        .as_array()
        .expect("systems")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

/// The fixture's geometry as an XYZ body, in its own Å.
fn geometry(system: &Value) -> String {
    system["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn run(system: &Value, method: &Value, engine: &Value) -> CalcResult {
    let spec: JobSpec = serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": method,
        "task": {"prop": "energy"},
        "engine": engine,
    }))
    .expect("job");
    let result = workflow::execute(&Ctx::new(), &spec).expect("job runs");
    assert_ne!(
        result.status,
        Status::Fail,
        "{}: {:?}",
        system["label"],
        result.error
    );
    assert!(
        result.diag.converged,
        "{} did not converge",
        system["label"]
    );
    result
}

fn tight() -> Value {
    json!({"convergence": 1e-10, "max_iterations": 256})
}

fn method_for(system: &Value) -> Value {
    let name = match system["method"].as_str().unwrap() {
        "rhf" => "RHF",
        "uhf" => "UHF",
        "x2c-rhf" => "X2C-RHF",
        other => panic!("{other}"),
    };
    json!({"method": name, "basis": system["basis"]})
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:28} qemicore {got:.10}  PySCF {want:.10}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

/// K and Ca: the 4s elements in a minimal and a split-valence basis.
#[test]
fn potassium_and_calcium_atoms_match_pyscf() {
    let fixture = reference();
    for label in [
        "K atom UHF STO-3G",
        "Ca atom RHF STO-3G",
        "K atom UHF 6-31G",
        "Ca atom RHF 6-31G",
    ] {
        let s = system(&fixture, label);
        let result = run(s, &method_for(s), &tight());
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
    }
}

/// The 3d metals whose SCF state is fixed by the spin or a closed shell.
#[test]
fn transition_metal_atoms_and_copper_hydride_match_pyscf() {
    let fixture = reference();
    for label in [
        "Mn atom UHF STO-3G",
        "Cu atom UHF 6-31G",
        "Zn atom RHF 6-31G",
        "CuH RHF 6-31G",
    ] {
        let s = system(&fixture, label);
        let result = run(s, &method_for(s), &tight());
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
        if let Some(s2) = s["s2"].as_f64() {
            let got = result.diag.s_squared.expect("<S^2>");
            assert!((got - s2).abs() < 1e-6, "{label}: <S^2> {got} vs {s2}");
        }
    }
}

/// Ga–Kr: hydrides of the 4p elements and krypton.
#[test]
fn fourth_row_p_block_molecules_match_pyscf() {
    let fixture = reference();
    for label in [
        "HBr RHF 6-31G",
        "Kr atom RHF 6-31G",
        "GeH4 RHF 6-31G",
        "AsH3 RHF 6-31G",
    ] {
        let s = system(&fixture, label);
        let result = run(s, &method_for(s), &tight());
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
    }
}

/// `method.frozen_core = "conventional"` on HBr freezes bromine's `[Ar]`
/// core, nine orbitals, as PySCF's `frozen=9` does.
#[test]
fn frozen_core_mp2_on_hydrogen_bromide_matches_pyscf() {
    let fixture = reference();
    let s = system(&fixture, "HBr RHF 6-31G");
    let result = run(
        s,
        &json!({"method": "MP2", "basis": "6-31G", "frozen_core": "conventional"}),
        &tight(),
    );
    let correlation = result.correlation.as_ref().expect("MP2 block");
    assert_eq!(correlation.frozen_core, 9);
    let mp2 = &s["mp2"];
    assert_eq!(mp2["frozen_orbitals"], 9);
    agree(
        "HBr MP2 correlation (fc 9)",
        result.energy.correlation.expect("correlation"),
        mp2["correlation"].as_f64().unwrap(),
        TOL,
    );
    agree(
        "HBr MP2 total (fc 9)",
        result.energy.total,
        mp2["total"].as_f64().unwrap(),
        TOL,
    );
}

/// Spin-free X2C-1e: krypton's SCF energy in STO-3G (closed 4p⁶, no virtual
/// orbital, so no SCF state to choose), through the job route.
#[test]
fn x2c_on_krypton_matches_pyscf() {
    let fixture = reference();
    let label = "Kr atom X2C-RHF STO-3G";
    let s = system(&fixture, label);
    let result = run(s, &method_for(s), &tight());
    agree(
        label,
        result.energy.total,
        s["energy"].as_f64().unwrap(),
        TOL,
    );
}

/// The X2C operator itself on a 3d and a 4p atom: the eigenvalues of the
/// spin-free X2C-1e core Hamiltonian in its own overlap, `h c = S c e`,
/// which depend on neither AO order, normalisation and sign nor on an SCF
/// state (zinc's STO-3G SCF has broken-symmetry solutions, README).
#[test]
fn the_x2c_core_hamiltonian_of_zinc_and_krypton_matches_pyscf() {
    use qemicore::basis::BasisSet;
    use qemicore::ints::relativistic::x2c::point_nuclear_hamiltonian;
    use qemicore::mol::{Atom, Molecule, Point};
    use qemicore::tensor::linalg;
    let fixture = reference();
    for symbol in ["Zn", "Kr"] {
        let s = system(&fixture, &format!("{symbol} X2C core Hamiltonian STO-3G"));
        let mol = Molecule::new(
            vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let ctx = Ctx::new();
        let h = point_nuclear_hamiltonian(&ctx, &mol, &basis).expect("X2C");
        let x = linalg::sqrt_inv_sym(&ctx, &h.overlap, 1e-10).expect("S^-1/2");
        let orthogonal = x
            .transpose()
            .matmul(&h.hcore)
            .and_then(|m| m.matmul(&x))
            .expect("product");
        let (got, _) = linalg::eigh(&ctx, &orthogonal).expect("eigh");
        let want: Vec<f64> = s["eigenvalues"]
            .as_array()
            .expect("eigenvalues")
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(got.len(), want.len(), "{symbol}");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        println!(
            "{symbol} X2C hcore: lowest {:.10} vs {:.10}, worst relative {worst:.1e}",
            got[0], want[0]
        );
        assert!(worst < TOL, "{symbol}: {worst:e}");
    }
}

/// PBE on HBr: the molecular grid with bromine's Bragg–Slater radius.
///
/// Measured on 2026-10-26 against PySCF's converged grid, with PBE
/// correlation on libxc's `LDA_C_PW_MOD` constants as PySCF's is: qemicore's
/// medium preset is 9.9e-6 Eh low, the fine preset unpruned (90, 41)
/// 1.4e-6 low, (150, 59) unpruned 1.1e-8 and (300, 59) 1.2e-8 high, and
/// (400, 89) 3.8e-11 high: the energy converges onto the reference.
///
/// Until that date the grid dropped every point whose product weight
/// (radial × angular × Becke) was under 1e-14. Those weights shrink as the
/// grid is refined and are smallest on the innermost shells, where the
/// density is largest, so the cut removed a ball around the bromine nucleus
/// that grew with the grid, and the energy rose away from the reference as
/// the grid grew: (150, 59) 1.1e-5, (300, 59) 2.4e-5, (400, 89) 7.1e-5 Eh
/// above it, in SVWN and BLYP alike. The grid now cuts on the Becke share
/// alone (`qemicore_dft::grid`), as a function of where a point is and not of
/// how many points there are.
#[test]
fn pbe_on_hydrogen_bromide_matches_pyscf_to_grid_precision() {
    let fixture = reference();
    let s = system(&fixture, "HBr RKS PBE 6-31G");
    let want = s["energy"].as_f64().unwrap();
    assert!((want - s["energy_finer_grid"].as_f64().unwrap()).abs() < 1e-9);
    for (grid, tolerance) in [
        (json!({"preset": "fine", "prune": false}), FINE_GRID_TOL),
        (
            json!({"radial": 150, "angular_degree": 59, "prune": false}),
            DENSE_GRID_TOL,
        ),
    ] {
        let mut engine = tight();
        engine["grid"] = grid.clone();
        let result = run(
            s,
            &json!({"method": "RHF", "basis": "6-31G", "functional": "PBE"}),
            &engine,
        );
        agree(
            &format!("HBr PBE {grid}"),
            result.energy.total,
            want,
            tolerance,
        );
    }
}

/// The fourth-row SAD guess is a better start than the core Hamiltonian:
/// zinc in 6-31G converges to the same energy in fewer iterations.
#[test]
fn the_fourth_row_sad_guess_shortens_the_scf() {
    let fixture = reference();
    let s = system(&fixture, "Zn atom RHF 6-31G");
    let sad = run(s, &method_for(s), &tight());
    let mut engine = tight();
    engine["guess"] = json!("core");
    let core = run(s, &method_for(s), &engine);
    println!(
        "Zn 6-31G iterations: SAD {}, core {}",
        sad.diag.iterations, core.diag.iterations
    );
    assert!((sad.energy.total - core.energy.total).abs() < TOL);
    assert!(
        sad.diag.iterations < core.diag.iterations,
        "SAD {} vs core {}",
        sad.diag.iterations,
        core.diag.iterations
    );
}

/// Hirshfeld and Hirshfeld-I on HBr: the free-atom references of bromine
/// (the channel-resolved SAD atom) and its integer ions (Br⁻ to Br²⁺ of the
/// 4s 3d 4p Hund sequence) are built, and the charges are those of a polar
/// H–Br bond. CM5 stays H–Ar (its parameters past argon are not vendored).
#[test]
fn stockholder_charges_reach_bromine() {
    use qemicore::common::schema::hirshfeld_i::HirshfeldIResult;
    let fixture = reference();
    let s = system(&fixture, "HBr RHF 6-31G");
    for scheme in ["hirshfeld", "hirshfeld-i"] {
        let mut task = json!({"charges": scheme});
        if scheme == "hirshfeld-i" {
            task["charge_grid"] = json!({"preset": "medium"});
        }
        let spec: JobSpec = serde_json::from_value(json!({
            "mol": {"geom": geometry(s)},
            "method": {"method": "RHF", "basis": "6-31G"},
            "engine": {"stability": {"mode": "off"}},
            "task": task,
        }))
        .expect("job");
        let result = workflow::execute(&Ctx::new(), &spec).expect("job runs");
        assert_ne!(result.status, Status::Fail, "{scheme}: {:?}", result.error);
        let props = result.props.as_ref().expect("props");
        let charges = if scheme == "hirshfeld" {
            let block = props.hirshfeld.as_ref().expect("hirshfeld");
            assert!(block.cm5.is_none(), "CM5 must not reach bromine");
            block.charges.clone()
        } else {
            let Some(HirshfeldIResult::Computed { data }) = props.hirshfeld_i.as_ref() else {
                panic!("{:?}", props.hirshfeld_i);
            };
            assert!(data.converged);
            data.charges.clone()
        };
        println!("HBr {scheme}: Br {:+.4}, H {:+.4}", charges[0], charges[1]);
        assert!(
            (charges[0] + charges[1]).abs() < 1e-3,
            "{scheme}: {charges:?}"
        );
        assert!(
            charges[1] > 0.0 && charges[0] < 0.0,
            "{scheme}: {charges:?}"
        );
    }
}
