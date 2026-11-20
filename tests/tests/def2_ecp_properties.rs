//! Single-point properties of def2-SVP / def2-TZVP with the def2 ECP through
//! the public job surface, against PySCF: the four electric moments, the
//! static valence polarizability (both HF and KS), the opt-in stability
//! analysis (HF) and cube/Molden files.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow`]; the def2 route
//! answers each with the paired LANL2DZ route's semantics and result blocks
//! (`ecp.dipole` … `ecp.hexadecapole`, `ecp.polarizability`,
//! `ecp.stability`, valence-pseudo cube and Molden files).
//!
//! References: `tests/fixtures/def2-ecp-props/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's basis and ECP
//! numbers and, for KS, qemicore's own fine-grid points and weights; the
//! Molden and cube records are PySCF reading back files qemicore wrote
//! (`dump_files_for_the_fixture_script` below). The fixture's README has the
//! script, versions, date and the measurements behind every tolerance here.
//! No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow::{self, execute::Exports};
use serde_json::{Value, json};

/// SCF energy agreement, Hartree (HF; KS on the same grid).
const ENERGY: f64 = 1e-8;
/// Moment agreement relative to `max(1, |component|)`, atomic units:
/// measured on 2026-10-27 at most 6.6e-10 (HF, SrH UHF) and 2.7e-9 (KS on
/// qemicore's own grid, SrH UKS).
const MOMENT: f64 = 1e-8;
/// HF polarizability agreement relative to `max(1, |component|)`: measured
/// at most 4.4e-10 (SrH UHF) against an exact solve of the same response
/// equations (PySCF's iterative cphf solver stops about 2e-8 short).
const POLARIZABILITY: f64 = 1e-8;
/// The same for KS on qemicore's own grid: measured at most 9.0e-9 (SrH
/// UKS PBE, α ≈ 185 au; the GMRES solve's true residual is 1e-9).
const KS_POLARIZABILITY: f64 = 5e-8;
/// Lowest orbital-Hessian eigenvalue agreement, Hartree: measured at most
/// 1.5e-11 against PySCF's dense Hessians.
const EIGENVALUE: f64 = 1e-9;
/// The same against central differences of the exact ROHF gradient (step
/// 1e-4): measured 7.2e-10, the differences' own error.
const FINITE_DIFFERENCE_EIGENVALUE: f64 = 1e-7;
/// The energy of the orbitals of a Molden file as PySCF evaluates them,
/// Hartree: measured at most 1.7e-10 (the file prints ten digits).
const MOLDEN_ENERGY: f64 = 1e-9;
/// A density cube's voxel sum plus the tail outside its box, against the
/// valence count: the 0.2-bohr Riemann sum's own error, measured at most
/// 2.8e-3 (HI: the hydrogen cusp).
const CUBE_QUADRATURE: f64 = 5e-3;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-props/pyscf-reference.json"
    ))
    .expect("fixture")
}

/// The def2 ECP fixture's geometries (Å, rotated off every axis).
fn geometries() -> Value {
    serde_json::from_str(include_str!("../fixtures/def2-ecp/pyscf-reference.json"))
        .expect("fixture")
}

fn find<'a>(list: &'a Value, label: &str) -> &'a Value {
    list.as_array()
        .expect("list")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture record {label}"))
}

/// An `[[symbol, [x, y, z]]]` list (Å) as an XYZ body.
fn xyz(atoms: &Value) -> String {
    atoms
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

fn method_name(record: &Value) -> &'static str {
    match record["method"].as_str().unwrap() {
        "rhf" => "ECP-RHF",
        "uhf" => "ECP-UHF",
        "rohf" => "ECP-ROHF",
        "rks" => "ECP-RKS",
        "uks" => "ECP-UKS",
        other => panic!("{other}"),
    }
}

/// One job on the def2 route; KS jobs on the fine grid, a polarizability
/// with the analytic response it requires.
#[allow(clippy::too_many_arguments)]
fn job(
    atoms: &Value,
    family: &str,
    state: (i64, i64),
    method: &str,
    functional: &str,
    prop: &str,
    cubes: &[&str],
    molden: bool,
) -> JobSpec {
    let mut document = json!({
        "mol": {"geom": xyz(atoms), "charge": state.0, "mult": state.1},
        "method": {"method": method, "basis": family},
        "task": {"prop": prop, "cubes": cubes, "molden": molden},
        "engine": {},
    });
    // Every job keeps the route's 1e-11 stationarity default.
    if !functional.is_empty() {
        document["method"]["functional"] = json!(functional);
        document["engine"]["grid"] = json!({"preset": "fine"});
    }
    if prop == "polarizability" {
        document["engine"]["response"] = json!("analytic");
    }
    serde_json::from_value(document).expect("job")
}

/// The job of a fixture record.
fn record_job(record: &Value, prop: &str) -> JobSpec {
    job(
        &record["atoms"],
        record["family"].as_str().unwrap(),
        (
            record["charge"].as_i64().unwrap(),
            record["multiplicity"].as_i64().unwrap(),
        ),
        method_name(record),
        record["functional"].as_str().unwrap_or(""),
        prop,
        &[],
        false,
    )
}

fn run(spec: &JobSpec) -> (CalcResult, Exports) {
    let (result, files) =
        workflow::execute::execute_with_exports(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.diag.converged);
    (result, files)
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) -> f64 {
    let error = (got - want).abs();
    assert!(error <= tolerance, "{label}: {got} vs {want} ({error:e})");
    error
}

/// Every component of two tensors, flattened in the same order.
fn components(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(components).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        other => panic!("not a tensor: {other}"),
    }
}

fn tensors_agree(label: &str, got: &Value, want: &Value, relative: f64) -> f64 {
    let (got, want) = (components(got), components(want));
    assert_eq!(got.len(), want.len(), "{label}");
    got.iter()
        .zip(&want)
        .map(|(g, w)| agree(label, *g, *w, relative * w.abs().max(1.)) / w.abs().max(1.))
        .fold(0., f64::max)
}

/// Run the four moment jobs of a record and compare each rank, its origin,
/// electron count and the energy.
fn moments_agree(record: &Value) {
    let label = record["label"].as_str().unwrap();
    let mut worst: f64 = 0.;
    for prop in ["dipole", "quadrupole", "octupole", "hexadecapole"] {
        let (result, _) = run(&record_job(record, prop));
        agree(
            &format!("{label} energy"),
            result.energy.total,
            record["energy"].as_f64().unwrap(),
            ENERGY,
        );
        let ecp = result.ecp.as_ref().expect("ecp block");
        assert_eq!(
            u64::from(ecp.plan.removed_core_electrons),
            record["ecp_core_electrons"].as_u64().unwrap()
        );
        assert!(!ecp.physical_accuracy_certified);
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|s| s.contains("valence density and effective point ions")),
            "{label} {prop}: moment omission"
        );
        // One rank per job, as on the paired route.
        let published = [
            ecp.dipole.is_some(),
            ecp.quadrupole.is_some(),
            ecp.octupole.is_some(),
            ecp.hexadecapole.is_some(),
        ];
        assert_eq!(
            published.iter().filter(|p| **p).count(),
            1,
            "{label} {prop}"
        );
        let (got, origin, count) = match prop {
            "dipole" => {
                let d = ecp.dipole.as_ref().unwrap();
                (json!(d.au), d.origin_bohr, d.electron_count)
            }
            "quadrupole" => {
                let q = ecp.quadrupole.as_ref().unwrap();
                (json!(q.traceless_au), q.origin_bohr, q.electron_count)
            }
            "octupole" => {
                let o = ecp.octupole.as_ref().unwrap();
                assert_eq!(
                    u64::from(o.replaced_core_electrons),
                    record["ecp_core_electrons"].as_u64().unwrap()
                );
                assert!(!o.core_density && !o.property_operator_correction);
                (json!(o.traceless_au), o.origin_bohr, o.electron_count)
            }
            _ => {
                let h = ecp.hexadecapole.as_ref().unwrap();
                (json!(h.traceless_au), h.origin_bohr, h.electron_count)
            }
        };
        assert_eq!(
            ecp.dipole
                .as_ref()
                .map(|d| d.convention.as_str())
                .or(ecp.quadrupole.as_ref().map(|q| q.convention.as_str()))
                .or(ecp.octupole.as_ref().map(|o| o.convention.as_str()))
                .or(ecp.hexadecapole.as_ref().map(|h| h.convention.as_str())),
            Some("paired-ecp-frozen-spherical-core-moments/1")
        );
        tensors_agree(
            &format!("{label} origin"),
            &json!(origin),
            &record["origin_bohr"],
            1e-12,
        );
        agree(
            &format!("{label} electrons"),
            count,
            record["electron_count"].as_f64().unwrap(),
            1e-9,
        );
        worst = worst.max(tensors_agree(
            &format!("{label} {prop}"),
            &got,
            &record[prop],
            MOMENT,
        ));
    }
    println!("{label:26} moments: worst relative |Δ| {worst:.1e}");
}

/// Dipole to hexadecapole of HF references across the range — 5p (HI,
/// H2Te), 4d (AgH), 5d (AuH), 6p (PbH4, whose first nonzero moment is the
/// octupole), the triple-zeta pair (HI def2-TZVP, f shells) and the SrH σ
/// radical in UHF and ROHF — against PySCF's valence density with effective
/// ions about the physical nuclear charge centre.
#[test]
fn hartree_fock_moments_match_pyscf() {
    let fixture = fixture();
    for record in fixture["moments"].as_array().unwrap() {
        if record["functional"].is_null() {
            moments_agree(record);
        }
    }
}

/// The same for valence Kohn–Sham (HI PBE, AuH PBE0, SrH UKS PBE): PySCF on
/// qemicore's own fine grid, so no grid difference enters.
#[test]
fn kohn_sham_moments_match_pyscf_on_the_same_grid() {
    let fixture = fixture();
    for record in fixture["moments"].as_array().unwrap() {
        if !record["functional"].is_null() {
            moments_agree(record);
            // PySCF's level-9 grid moves the dipole by at most 8e-7 au: the
            // fine grid's own error, not a disagreement.
            let shift = tensors_agree(
                &format!("{} level 9", record["label"]),
                &record["level9_dipole"],
                &record["dipole"],
                1e-5,
            );
            println!(
                "{:26} level-9 dipole shift {shift:.1e}",
                record["label"].as_str().unwrap()
            );
        }
    }
}

/// Static valence polarizability against PySCF's coupled-perturbed response
/// with the same ECP in the Fock operator: HF (HI, AgH, Xe, HI def2-TZVP in
/// RHF; SrH in UHF) and KS (HI PBE and AuH PBE0 in RKS, SrH PBE in UKS, with
/// PySCF's kernel on qemicore's own fine grid).
#[test]
fn polarizability_matches_pyscf() {
    let fixture = fixture();
    for record in fixture["polarizability"].as_array().unwrap() {
        let label = record["label"].as_str().unwrap();
        let ks = !record["functional"].is_null();
        let (result, _) = run(&record_job(record, "polarizability"));
        agree(
            &format!("{label} energy"),
            result.energy.total,
            record["energy"].as_f64().unwrap(),
            ENERGY,
        );
        let ecp = result.ecp.as_ref().unwrap();
        let block = ecp.polarizability.as_ref().expect("polarizability block");
        assert_eq!(
            block.convention,
            "paired-ecp-valence-static-dipole-polarizability/1"
        );
        assert!(!block.core_response);
        assert_eq!(
            block.replaced_core_electrons,
            ecp.plan.removed_core_electrons
        );
        assert!(block.reference_energy_change <= 1e-8);
        tensors_agree(
            &format!("{label} origin"),
            &json!(block.origin_bohr),
            &record["origin_bohr"],
            1e-12,
        );
        let tolerance = if ks {
            KS_POLARIZABILITY
        } else {
            POLARIZABILITY
        };
        let worst = tensors_agree(
            &format!("{label} alpha"),
            &json!(block.au),
            &record["tensor_au"],
            tolerance,
        );
        agree(
            &format!("{label} isotropic"),
            block.isotropic_au,
            record["isotropic_au"].as_f64().unwrap(),
            tolerance * record["isotropic_au"].as_f64().unwrap(),
        );
        // The def2 statement, not the paired route's (whose bases have
        // no polarization functions), naming the response it is.
        let response = if ks {
            "coupled-perturbed Kohn-Sham response"
        } else {
            "coupled-perturbed Hartree-Fock response"
        };
        assert!(result.unc.omitted.iter().any(
            |s| s.contains(response) && s.contains("def2-SVP and def2-TZVP carry polarization")
        ));
        assert_eq!(
            block.algorithm,
            if ks {
                "general-ecp-valence-static-cpks-gmres/1"
            } else {
                "paired-ecp-valence-static-cphf-cg/1"
            }
        );
        assert_eq!(
            block.reference,
            method_name(record).trim_start_matches("ECP-")
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "BASIS_NOT_DIFFUSE" && w.message.contains("def2-SVPD"))
        );
        println!(
            "{label:26} alpha_iso {:.8}  worst relative |Δ| {worst:.1e}",
            block.isotropic_au
        );
    }
}

/// The Kohn–Sham polarizability is a function of the request: the coupled-
/// perturbed solve with the sampled valence XC kernel (its grid batches run
/// on the worker pool) reproduces the tensor, its diagnostics and the
/// reference bit for bit at one and three workers. HI RKS PBE on the coarse
/// grid keeps it small.
#[test]
fn kohn_sham_polarizability_is_bitwise_across_worker_counts() {
    let all = geometries();
    let hi = &find(&all["systems"], "HI RHF def2-SVP")["atoms"];
    let mut spec = job(
        hi,
        "def2-SVP",
        (0, 1),
        "ECP-RKS",
        "PBE",
        "polarizability",
        &[],
        false,
    );
    spec.engine.grid = Some(serde_json::from_value(json!({"preset": "coarse"})).unwrap());
    let at = |workers: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| run(&spec).0)
    };
    let one = at(1);
    let three = at(3);
    let block = one.ecp.as_ref().unwrap().polarizability.as_ref().unwrap();
    assert_eq!(block.algorithm, "general-ecp-valence-static-cpks-gmres/1");
    assert_eq!(
        serde_json::to_string(&one.ecp).unwrap(),
        serde_json::to_string(&three.ecp).unwrap()
    );
    assert_eq!(one.energy.total.to_bits(), three.energy.total.to_bits());
    assert_eq!(one.unc, three.unc);
    println!("HI RKS PBE coarse alpha_iso {:.10}", block.isotropic_au);
}

/// The lowest eigenvalue of each class of qemicore's orbital Hessian against
/// the dense Hessians PySCF's stability operators give, in qemicore's
/// normalization. PySCF scales its operators differently by class; the
/// factors are exact and the same for every system: RHF real = internal,
/// spin = 2 × triplet, complex = 4 × real-to-complex, spin-flip = 2 ×
/// imaginary triplet; UHF/ROHF real = internal, UHF complex = 2 ×
/// real-to-complex, UHF spin-flip = UHF-to-GHF. The ROHF real class is held
/// against the exact ROHF Hessian (central differences of the exact
/// gradient), since PySCF's ROHF Newton operator omits the shared-rotation
/// term.
#[test]
fn stability_eigenvalues_match_pyscf() {
    let fixture = fixture();
    for record in fixture["stability"].as_array().unwrap() {
        let label = record["label"].as_str().unwrap();
        let mut spec = record_job(record, "energy");
        spec.engine.stability = Some(serde_json::from_value(json!({"mode": "check"})).unwrap());
        let (result, _) = run(&spec);
        agree(
            &format!("{label} energy"),
            result.energy.total,
            record["energy"].as_f64().unwrap(),
            ENERGY,
        );
        let ecp = result.ecp.as_ref().unwrap();
        assert!(ecp.stability_analyzed);
        let block = ecp.stability.as_ref().expect("stability block");
        let classes: &[(&str, &str, f64)] = match record["method"].as_str().unwrap() {
            "rhf" => &[
                ("real", "rhf_internal", 1.),
                ("spin", "rhf_triplet", 2.),
                ("complex", "rhf_real2complex", 4.),
                ("spin-flip", "rhf_imaginary_triplet", 2.),
            ],
            "uhf" => &[
                ("real", "uhf_internal", 1.),
                ("complex", "uhf_real2complex", 2.),
                ("spin-flip", "uhf_ghf", 1.),
            ],
            // PySCF's ROHF Newton operator is the projected UHF Hessian
            // without the shared-rotation term (0.10438 here, 3e-4 above the
            // exact curvature); the fixture's exact ROHF Hessian is central
            // differences of the exact ROHF gradient.
            _ => &[("real", "rohf_exact_finite_difference", 1.)],
        };
        let mut lowest = f64::INFINITY;
        for (class, key, scale) in classes {
            let got = block
                .checked
                .iter()
                .find(|c| c.class == *class)
                .and_then(|c| c.lowest_eigenvalue)
                .unwrap_or_else(|| panic!("{label}: no {class} eigenvalue"));
            let want = scale * record[*key][0].as_f64().unwrap();
            // Central differences of the exact ROHF gradient (step 1e-4).
            let tolerance = if key.ends_with("finite_difference") {
                FINITE_DIFFERENCE_EIGENVALUE
            } else {
                EIGENVALUE
            };
            let error = agree(&format!("{label} {class}"), got, want, tolerance);
            println!("{label:26} {class:9} {got:+.8}  PySCF {want:+.8}  |Δ| {error:.1e}");
            lowest = lowest.min(want);
        }
        // The status is the block's own lowest eigenvalue against the
        // threshold; where PySCF has every class qemicore checks, its
        // eigenvalues give the same verdict. PySCF has no external analysis
        // of ROHF: qemicore's ROHF spin-flip class (-3.0e-3 here, the
        // spin-polarized UHF determinant lies 3.7e-4 Eh lower) is reported,
        // not compared.
        let own = block
            .checked
            .iter()
            .filter_map(|c| c.lowest_eigenvalue)
            .fold(f64::INFINITY, f64::min);
        let unstable = own < -block.threshold;
        if record["method"] != "rohf" {
            assert_eq!(unstable, lowest < -block.threshold, "{label}");
        }
        assert_eq!(
            block.status,
            if unstable { "unstable" } else { "stable" },
            "{label}"
        );
        // The known case: stretched HI's RHF wants to break spin symmetry.
        assert_eq!(
            label.starts_with("HI 3.0 A"),
            record["method"] == "rhf" && unstable
        );
        assert_eq!(
            result.warnings.iter().any(|w| w.code.contains("UNSTABLE")),
            unstable,
            "{label}: {:?}",
            result.warnings
        );
    }
}

/// Parse a cube's values and voxel volume; the atom records' charge column.
fn cube(text: &str) -> (Vec<f64>, f64, Vec<(u32, f64)>) {
    let lines: Vec<&str> = text.lines().collect();
    let atoms: usize = lines[2].split_whitespace().next().unwrap().parse().unwrap();
    let axis = |i: usize| -> Vec<f64> {
        lines[3 + i]
            .split_whitespace()
            .skip(1)
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let (a, b, c) = (axis(0), axis(1), axis(2));
    let volume = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        .abs();
    let records = lines[6..6 + atoms]
        .iter()
        .map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            (words[0].parse().unwrap(), words[1].parse().unwrap())
        })
        .collect();
    let values = lines[6 + atoms..]
        .iter()
        .flat_map(|line| line.split_whitespace())
        .map(|v| v.parse().unwrap())
        .collect();
    (values, volume, records)
}

/// Molden files read back by PySCF's loader (with the def2 ECP attached from
/// the same data, since Molden carries none) reproduce the energy; density,
/// spin-density and orbital cubes match PySCF's own fields point by point
/// and, with the tail their box cuts off, integrate to the valence count.
#[test]
fn molden_and_cube_files_read_back_in_pyscf() {
    let fixture = fixture();
    let all = geometries();
    for (label, geometry, method, functional, state, fields) in EXPORTS {
        let record = find(&fixture["exports"], label);
        let atoms = &find(&all["systems"], geometry)["atoms"];
        let (result, files) = run(&job(
            atoms, "def2-SVP", state, method, functional, "energy", fields, true,
        ));
        let ecp = result.ecp.as_ref().unwrap();
        let core = ecp.plan.removed_core_electrons;
        let valence = ecp.plan.alpha_electrons + ecp.plan.beta_electrons;
        let read = &record["molden_read_back"];
        // The orbitals in the file are qemicore's: their energy as PySCF
        // evaluates it is qemicore's energy (Molden prints ten digits).
        let error = agree(
            &format!("{label} Molden read-back energy"),
            result.energy.total,
            read["energy"].as_f64().unwrap(),
            MOLDEN_ENERGY,
        );
        agree(
            &format!("{label} Molden electrons"),
            read["electrons"].as_f64().unwrap(),
            valence as f64,
            1e-8,
        );
        assert!(read["overlap_vs_reference"].as_f64().unwrap() < 1e-10);
        assert!(read["orthonormality"].as_f64().unwrap() < 1e-9);
        println!("{label:26} Molden read back |ΔE| {error:.1e}");

        // Valence labelling: the title says what is replaced, [Pseudo] has
        // the effective charges, pure d and f flags for def2.
        let molden = files.molden.as_deref().expect("molden text");
        assert!(
            molden.contains(&format!("{valence} valence electrons")),
            "{label}"
        );
        assert!(
            molden.contains(&format!("{core} core electrons are replaced")),
            "{label}"
        );
        assert!(
            molden.contains("[5D]") && molden.contains("[7F]"),
            "{label}"
        );
        let pseudo = molden.split("[Pseudo]\n").nth(1).expect("[Pseudo]");
        let charges: Vec<u32> = pseudo
            .lines()
            .take_while(|l| !l.starts_with('['))
            .map(|l| l.split_whitespace().nth(2).unwrap().parse().unwrap())
            .collect();
        assert_eq!(charges, ecp.plan.effective_charges, "{label}");
        if label.starts_with("AuH") {
            // def2-SVP gold carries an f shell; the read-back above covers it.
            assert!(molden.contains("\n f "), "{label}: no f shell");
        }

        cubes_agree(label, record, &result, &files, fields);
    }
}

/// The cube files of one export job against the fixture's PySCF samples and
/// integrals.
fn cubes_agree(label: &str, record: &Value, result: &CalcResult, files: &Exports, fields: &[&str]) {
    let ecp = result.ecp.as_ref().unwrap();
    let valence = ecp.plan.alpha_electrons + ecp.plan.beta_electrons;
    assert_eq!(files.cubes.len(), fields.len());
    for (file, field) in files.cubes.iter().zip(fields) {
        let entry = record["cubes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["field"] == *field)
            .unwrap();
        let (values, volume, ions) = cube(&file.contents);
        assert_eq!(values.len() as u64, entry["points"].as_u64().unwrap());
        assert_eq!(
            ions.iter().map(|(_, q)| *q).collect::<Vec<_>>(),
            ecp.plan
                .effective_charges
                .iter()
                .map(|&q| f64::from(q))
                .collect::<Vec<_>>()
        );
        // Six significant digits are printed.
        let indices = entry["sample_indices"].as_array().unwrap();
        let samples = entry["sample_pyscf"].as_array().unwrap();
        for (index, want) in indices.iter().zip(samples) {
            let index = usize::try_from(index.as_u64().unwrap()).unwrap();
            let want = want.as_f64().unwrap();
            // Plus the header: it prints the origin to 1e-6 bohr, so PySCF
            // samples points up to 5e-7 bohr from qemicore's (measured at
            // most 4.1e-7 of the field's largest value, AuH's HOMO).
            agree(
                &format!("{label} {field} point {index}"),
                values[index],
                want,
                6e-6 * want.abs() + 1e-6 * entry["max_abs_pyscf"].as_f64().unwrap(),
            );
        }
        if *field == "homo" {
            continue;
        }
        let sum = values.iter().sum::<f64>() * volume;
        agree(
            &format!("{label} {field} voxel sum against PySCF on the same points"),
            sum,
            entry["box_integral_pyscf"].as_f64().unwrap(),
            1e-6 * sum.abs().max(1.),
        );
        let expected = if *field == "density" {
            valence as f64
        } else {
            (ecp.plan.alpha_electrons - ecp.plan.beta_electrons) as f64
        };
        let tail = entry["tail_integral_pyscf_grid"].as_f64().unwrap();
        let error = agree(
            &format!("{label} {field} voxel sum + tail"),
            sum + tail,
            expected,
            CUBE_QUADRATURE,
        );
        println!(
            "{label:26} {field:12} voxel sum {sum:.6} + tail {tail:.6} = {:.6} (expected {expected}, |Δ| {error:.1e})",
            sum + tail
        );
    }
}

/// What the def2 route keeps refusing, each by name.
#[test]
fn unimplemented_property_requests_are_refused_by_name() {
    let refusal = |spec: &JobSpec| -> String {
        match workflow::execute(&Ctx::new(), spec) {
            Err(error) => error.to_string(),
            Ok(result) => {
                assert_eq!(result.status, Status::Fail);
                result.error.expect("named refusal").to_string()
            }
        }
    };
    let all = geometries();
    let hi = &find(&all["systems"], "HI RHF def2-SVP")["atoms"];
    let simple = |method: &str, functional: &str, prop: &str| {
        job(hi, "def2-SVP", (0, 1), method, functional, prop, &[], false)
    };
    // Resource estimates stay with the LANL2DZ pairs (frequencies run since
    // 2026-10-27, def2_ecp_frequencies.rs).
    let text = refusal(&simple("ECP-RHF", "", "resource"));
    assert!(text.contains("not implemented on the def2 route"), "{text}");
    // Kohn-Sham stability: every probe is the Hartree-Fock kernel, as on
    // the paired route.
    let mut ks = simple("ECP-RKS", "PBE", "energy");
    ks.engine.stability = Some(serde_json::from_value(json!({"mode": "check"})).unwrap());
    let text = refusal(&ks);
    assert!(text.contains("Kohn-Sham"), "{text}");
    // The analytic response is required; the finite-field route is not here.
    let mut field = simple("ECP-RHF", "", "polarizability");
    field.engine.response = Some("finite-field".into());
    assert!(refusal(&field).contains("finite-field"));
    // Field-relaxed higher moments.
    let mut relaxed = simple("ECP-RHF", "", "octupole");
    relaxed.engine.response = Some("analytic".into());
    assert!(refusal(&relaxed).contains("field-relaxed"));
    // Files come from single points; no esp cube of a valence density.
    let text = refusal(&job(
        hi,
        "def2-SVP",
        (0, 1),
        "ECP-RHF",
        "",
        "gradient",
        &[],
        true,
    ));
    assert!(text.contains("does not export files"), "{text}");
    let text = refusal(&job(
        hi,
        "def2-SVP",
        (0, 1),
        "ECP-RHF",
        "",
        "energy",
        &["esp"],
        false,
    ));
    assert!(text.contains("\"esp\" cube is not available"), "{text}");
    // The analysis reads a single point's reference.
    let mut gradient = simple("ECP-RHF", "", "gradient");
    gradient.engine.stability = Some(serde_json::from_value(json!({"mode": "check"})).unwrap());
    assert!(refusal(&gradient).contains("energy, dipole and quadrupole jobs only"));
}

/// The jobs whose files the fixture script reads back: label, def2 ECP
/// fixture geometry, method, functional, charge and multiplicity, cubes.
const EXPORTS: [(&str, &str, &str, &str, (i64, i64), &[&str]); 5] = [
    (
        "HI RHF def2-SVP",
        "HI RHF def2-SVP",
        "ECP-RHF",
        "",
        (0, 1),
        &["density"],
    ),
    (
        "AuH RHF def2-SVP",
        "AuH RHF def2-SVP",
        "ECP-RHF",
        "",
        (0, 1),
        &["density", "homo"],
    ),
    (
        "SrH UHF def2-SVP",
        "SrH UHF def2-SVP",
        "ECP-UHF",
        "",
        (0, 2),
        &["density", "spin-density"],
    ),
    (
        "SrH ROHF def2-SVP",
        "SrH ROHF def2-SVP",
        "ECP-ROHF",
        "",
        (0, 2),
        &[],
    ),
    (
        "AgH RKS PBE def2-SVP",
        "AgH RHF def2-SVP",
        "ECP-RKS",
        "PBE",
        (0, 1),
        &["density"],
    ),
];

/// The def2 ECP fixture geometries whose fine grids the script needs.
const GRIDS: [&str; 4] = [
    "HI RHF def2-SVP",
    "AuH RHF def2-SVP",
    "SrH UHF def2-SVP",
    "AgH RHF def2-SVP",
];

fn file_name(label: &str) -> String {
    label.replace(' ', "_")
}

/// Fixture generation: write the Molden and cube files of [`EXPORTS`], their
/// energies, and the fine molecular grids of [`GRIDS`] for the PySCF script.
/// Run once, before the script:
///
/// ```sh
/// QEMICORE_DEF2_PROPS_DIR=<dir> cargo test -p qemicore-tests --test def2_ecp_properties \
///     -- --ignored dump_files_for_the_fixture_script
/// ```
#[test]
#[ignore = "fixture generation: writes files for tests/fixtures/def2-ecp-props"]
fn dump_files_for_the_fixture_script() {
    use qemicore::dft::grid::{GridSettings, MolecularGrid};
    use std::io::Write;
    let dir = std::env::var("QEMICORE_DEF2_PROPS_DIR").expect("set QEMICORE_DEF2_PROPS_DIR");
    let all = geometries();
    let mut energies = serde_json::Map::new();
    for (label, geometry, method, functional, state, cubes) in EXPORTS {
        let atoms = &find(&all["systems"], geometry)["atoms"];
        let (result, files) = run(&job(
            atoms, "def2-SVP", state, method, functional, "energy", cubes, true,
        ));
        let name = file_name(label);
        std::fs::write(
            format!("{dir}/{name}.molden"),
            files.molden.as_ref().unwrap(),
        )
        .unwrap();
        for (cube, field) in files.cubes.iter().zip(cubes) {
            std::fs::write(format!("{dir}/{name}-{field}.cube"), &cube.contents).unwrap();
        }
        energies.insert(label.into(), json!(result.energy.total));
        println!("{label}: {:.12}", result.energy.total);
    }
    std::fs::write(
        format!("{dir}/energies.json"),
        serde_json::to_string_pretty(&energies).unwrap(),
    )
    .unwrap();
    for geometry in GRIDS {
        let system = find(&all["systems"], geometry);
        let mult = u32::try_from(system["multiplicity"].as_u64().unwrap()).unwrap();
        let mol = qemicore::mol::io::parse(
            &xyz(&system["atoms"]),
            qemicore::mol::io::Format::Xyz,
            0,
            mult,
        )
        .unwrap();
        let built = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::fine()).unwrap();
        let path = format!("{dir}/{}-fine.txt", file_name(geometry));
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for (p, w) in built.points.iter().zip(&built.weights) {
            writeln!(file, "{:e} {:e} {:e} {:e}", p.x, p.y, p.z, w).unwrap();
        }
        println!("{path}: {} points", built.points.len());
    }
}
