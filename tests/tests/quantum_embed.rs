//! The embed verb: a Hubbard-class lattice model embedded by DMET or DMFT,
//! and its quantum region handed to the other quantum verbs.
//!
//! What is held here, and against what:
//!
//! - **The verb is the library.** Every number of a result is the number of
//!   `qemicore_embed::periodic_dmet::run` or `dmft::run` called directly on
//!   the same lattice, to the bit.
//! - **Closed forms.** The Hubbard dimer as one fragment is
//!   `U/2 − (U²/4 + 16t²)^½` per cell of the two-site ring; one-site DMET of
//!   a half-filled ring is the two-site Anderson model in closed form; DMFT
//!   without interaction has `Z = 1` and `⟨n↑n↓⟩ = ¼`.
//! - **The chain.** The FCIDUMP of a two-site fragment and its bath, read by
//!   `prepare` with the CASCI state, has the energy an exact diagonalisation
//!   of the library's own cluster Hamiltonian has, done here with
//!   `qemicore_corr::casci`; and the impurity dump of a DMFT run has the
//!   energy its exact-diagonalisation solver reported.
//! - **Refusals by name**, in the words of the module that makes them.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::impurity::{self, EdSettings, ExactDiagonalisation, Matsubara};
use qemicore_embed::lattice::{self, Boundary, HubbardParameters, Lattice};
use qemicore_embed::{ScfSettings, dmft, periodic_dmet};
use serde_json::{Value, json};

fn run(task: &Value) -> Value {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &request).expect("a result");
    serde_json::from_str(&execution.document).expect("JSON")
}

fn ok(task: &Value) -> Value {
    let document = run(task);
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    document
}

fn bits(value: &Value) -> u64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
        .to_bits()
}

/// A half-filled one-band ring of `sites` sites cut into fragments of
/// `fragment`.
fn ring(sites: usize, fragment: usize, t: f64, u: f64) -> Lattice {
    lattice::hubbard(
        [sites, 1, 1],
        [Boundary::Periodic; 3],
        &HubbardParameters::one_band(t, u),
    )
    .expect("ring")
    .supercell([fragment, 1, 1])
    .expect("fragments")
}

fn hubbard(sites: usize, fragment: usize, t: f64, u: f64) -> Value {
    json!({"kind": "hubbard", "cells": [sites, 1, 1], "hopping": t, "u": u,
           "fragment": [fragment, 1, 1]})
}

/// The energy of the CASCI state of a dump, through the prepare verb.
fn casci_of(dump: &str) -> f64 {
    let prepared = ok(&json!({
        "verb": "prepare",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "state": {"kind": "ci", "source": {"kind": "casci"}},
    }));
    prepared["data"]["state"]["energy"]
        .as_f64()
        .expect("energy")
}

/// **A two-site fragment of a six-site ring.** The result is the library's,
/// to the bit, and the exported cluster — two fragment and two bath
/// orbitals — has through `prepare` the energy its exact diagonalisation
/// has here.
#[test]
fn a_dmet_fragment_is_the_library_and_its_cluster_reaches_prepare() {
    let ctx = Ctx::new();
    let document = ok(&json!({
        "verb": "embed",
        "model": hubbard(6, 2, 1.0, 4.0),
        "method": {"kind": "dmet"},
        "export_fcidump": true,
    }));
    let direct = periodic_dmet::run(
        &ctx,
        &ring(6, 2, 1.0, 4.0),
        periodic_dmet::Settings::default(),
    )
    .expect("direct");
    let data = &document["data"];
    assert_eq!(data["method"], "dmet");
    assert_eq!(data["module"], "qemicore_embed::periodic_dmet");
    assert_eq!(data["converged"], direct.converged);
    assert!(direct.converged);
    assert_eq!(
        bits(&data["energy_per_site"]),
        direct.energy_per_orbital.to_bits()
    );
    let details = &data["details"];
    assert_eq!(
        bits(&details["energy_per_cell"]),
        direct.energy_per_cell.to_bits()
    );
    assert_eq!(
        bits(&details["mean_field_energy_per_cell"]),
        direct.mean_field_energy_per_cell.to_bits()
    );
    assert_eq!(
        bits(&details["chemical_potential"]),
        direct.chemical_potential.to_bits()
    );
    assert_eq!(details["singular_values"], json!(direct.singular_values));
    assert_eq!(data["double_occupancy"], json!(direct.double_occupancy));
    assert_eq!(details["cluster"]["orbitals"], 4);
    assert_eq!(details["cluster"]["fragment_orbitals"], 2);
    assert_eq!(details["cluster"]["pairs"], direct.cluster.pairs);
    assert_eq!(details["cluster"]["core_pairs"], direct.cluster.core_pairs);
    for (i, row) in details["correlation_potential"]
        .as_array()
        .expect("rows")
        .iter()
        .enumerate()
    {
        for (j, entry) in row.as_array().expect("row").iter().enumerate() {
            assert_eq!(
                bits(entry),
                direct.correlation_potential.get(i, j).to_bits()
            );
        }
    }
    let history = data["history"].as_array().expect("history");
    assert_eq!(history.len(), direct.history.len());
    for (doc, step) in history.iter().zip(&direct.history) {
        assert_eq!(
            bits(&doc["energy_per_cell"]),
            step.energy_per_cell.to_bits()
        );
        assert_eq!(bits(&doc["gap"]), step.gap.to_bits());
        assert_eq!(
            doc["fit_residual"].as_f64().map(f64::to_bits),
            step.fit_residual.map(f64::to_bits)
        );
    }
    let errors = data["errors"].as_array().expect("errors");
    assert_eq!(errors.len(), direct.errors.len());
    for (doc, term) in errors.iter().zip(&direct.errors) {
        assert_eq!(doc["name"], term.name);
        assert_eq!(doc["detail"], term.detail.as_str());
        assert_eq!(
            doc["value"].as_f64().map(f64::to_bits),
            term.value.map(f64::to_bits)
        );
    }
    assert_eq!(data["lattice"]["cells"], json!([3, 1, 1]));
    assert_eq!(data["lattice"]["orbitals_per_cell"], 2);
    // Correlated: below the mean field, with fewer doubly occupied sites
    // than the uncorrelated quarter.
    assert!(direct.energy_per_cell < direct.mean_field_energy_per_cell);
    assert!(
        direct
            .double_occupancy
            .iter()
            .all(|d| *d > 0.0 && *d < 0.25)
    );

    // The region: the cluster Hamiltonian in the sector of its pairs.
    let region = &data["fcidump"];
    assert_eq!(region["orbitals"], 4);
    assert_eq!(region["alpha"], direct.cluster.pairs);
    assert_eq!(region["beta"], direct.cluster.pairs);
    assert!(region["exact_energy"].is_null());
    let exact = casci::run(
        &ctx,
        &ActiveHamiltonian {
            one_body: direct.cluster.one_body.clone(),
            two_body: direct.cluster.two_body.clone(),
            core_energy: 0.0,
        },
        Sector {
            alpha: direct.cluster.pairs,
            beta: direct.cluster.pairs,
        },
    )
    .expect("the cluster, diagonalised here")
    .energy;
    let through = casci_of(region["text"].as_str().expect("the dump"));
    assert!(
        (through - exact).abs() < 1e-9,
        "prepare gives {through}, the cluster's own diagonalisation {exact}"
    );
    // The dump's orbitals are fragment and bath orbitals, so the `hf` state
    // of the prepare verb is both fragment sites doubly occupied and not the
    // region's Hartree-Fock determinant, which lies below it: the result
    // says so and reports that determinant's energy itself.
    let filled = ok(&json!({
        "verb": "prepare",
        "hamiltonian": {"format": "fcidump", "text": region["text"]},
        "state": {"kind": "hf"},
    }));
    let doubly = filled["data"]["state"]["energy"].as_f64().expect("energy");
    let mean_field = region["mean_field_energy"].as_f64().expect("energy");
    assert!(
        through < mean_field && mean_field < doubly,
        "{through} {mean_field} {doubly}"
    );
    assert!(
        region["note"]
            .as_str()
            .expect("note")
            .contains("is not the determinant mean_field_energy belongs to")
    );

    // Every default is in the identity, and the request without the export
    // is another request with the same numbers.
    let method = &document["identity"]["task"]["method"];
    assert_eq!(method["solver"], "casci");
    assert_eq!(method["self_consistent"], true);
    assert_eq!(method["fit"], "fragment_and_bath");
    assert_eq!(
        method["max_iterations"],
        periodic_dmet::Settings::default().max_iterations
    );
    let plain = ok(&json!({
        "verb": "embed",
        "model": hubbard(6, 2, 1.0, 4.0),
        "method": {"kind": "dmet"},
    }));
    assert_ne!(plain["content_hash"], document["content_hash"]);
    assert!(plain["data"]["fcidump"].is_null());
    assert_eq!(plain["data"]["details"], document["data"]["details"]);
}

/// **Two closed forms through the verb.** The dimer as one fragment is
/// exact, and one-site DMET of a half-filled ring is a two-site Anderson
/// model whose ground state is known.
#[test]
fn dmet_through_the_verb_meets_its_closed_forms() {
    // The two-site ring as one fragment: its one bond counts twice.
    let (t, u) = (1.0_f64, 3.0_f64);
    let document = ok(&json!({
        "verb": "embed", "model": hubbard(2, 2, t, u), "method": {"kind": "dmet"},
    }));
    let exact = 0.5 * u - (0.25 * u * u + 16.0 * t * t).sqrt();
    let found = document["data"]["details"]["energy_per_cell"]
        .as_f64()
        .expect("energy");
    assert!((found - exact).abs() < 1e-11, "{found} against {exact}");
    assert_eq!(document["data"]["details"]["singular_values"], json!([]));

    // One site of a ten-site ring: v is the band energy per site, and with
    // R = (U^2/16 + 4v^2)^(1/2) the double occupancy is (1 - U/4R)/4 and the
    // energy per site -2v^2/R + U <n_up n_down>.
    let sites = 10_usize;
    #[allow(clippy::cast_precision_loss, reason = "ten")]
    let v = -4.0 / (sites as f64 * (std::f64::consts::PI / sites as f64).sin());
    for u in [1.0_f64, 4.0, 8.0] {
        let document = ok(&json!({
            "verb": "embed", "model": hubbard(sites, 1, 1.0, u), "method": {"kind": "dmet"},
        }));
        let r = (u * u / 16.0 + 4.0 * v * v).sqrt();
        let doubles = 0.25 * (1.0 - u / (4.0 * r));
        let energy = -2.0 * v * v / r + u * doubles;
        let data = &document["data"];
        let found = data["double_occupancy"][0]
            .as_f64()
            .expect("double occupancy");
        assert!(
            (found - doubles).abs() < 1e-8,
            "U = {u}: {found} against {doubles}"
        );
        let found = data["energy_per_site"].as_f64().expect("energy");
        assert!(
            (found - energy).abs() < 1e-8,
            "U = {u}: {found} against {energy}"
        );
        assert_eq!(data["converged"], true);
    }
}

/// **DMFT of a ring through the verb**: the library to the bit, the
/// non-interacting limit, and the impurity model handed to `prepare`.
#[test]
fn a_dmft_loop_is_the_library_and_its_impurity_reaches_prepare() {
    let ctx = Ctx::new();
    let method = |u: f64| {
        json!({"kind": "dmft", "chemical_potential": 0.5 * u, "bath_orbitals": 3,
               "beta": 50.0, "frequencies": 64, "particle_hole_symmetric": true})
    };
    let u = 2.0;
    let document = ok(&json!({
        "verb": "embed",
        "model": hubbard(6, 1, 1.0, u),
        "method": method(u),
        "export_fcidump": true,
    }));
    let chain = ring(6, 1, 1.0, u);
    let problem = dmft::problem(&ctx, &chain, 0.5 * u).expect("problem");
    let defaults = dmft::Settings::default();
    let settings = dmft::Settings {
        bath_orbitals: 3,
        grid: Matsubara {
            beta: 50.0,
            count: 64,
        },
        fit_frequencies: defaults.fit_frequencies.min(64),
        particle_hole_symmetric: true,
        ..defaults
    };
    let solver = ExactDiagonalisation(EdSettings::default());
    let direct = dmft::run(&ctx, &problem, settings, &solver).expect("direct");
    let data = &document["data"];
    assert_eq!(data["method"], "dmft");
    assert_eq!(data["converged"], direct.converged);
    assert_eq!(
        bits(&data["energy_per_site"]),
        direct.energy_per_site.to_bits()
    );
    assert_eq!(
        bits(&data["quasiparticle_weight"]),
        direct.quasiparticle_weight.to_bits()
    );
    assert_eq!(
        bits(&data["double_occupancy"][0]),
        direct.double_occupancy.to_bits()
    );
    let details = &data["details"];
    // The impurity solver came from the registry, selected once and recorded,
    // and changed no bit of the loop above.
    let selection = details["solver"]["selection"].as_str().expect("the record");
    assert!(
        selection.starts_with(
            "exact diagonalisation (qemicore_wannier::active_ed, classical_exact) chosen \
             (Undetermined verdict: "
        ),
        "{selection}"
    );
    assert!(!selection.contains("fell back"), "{selection}");
    assert_eq!(bits(&details["filling"]), direct.filling.to_bits());
    assert_eq!(
        bits(&details["kinetic_energy"]),
        direct.kinetic_energy.to_bits()
    );
    assert_eq!(details["bath"]["levels"], json!(direct.bath.levels));
    assert_eq!(details["bath"]["couplings"], json!(direct.bath.couplings));
    assert_eq!(
        bits(&details["bath"]["residual"]),
        direct.bath.residual.to_bits()
    );
    assert_eq!(
        details["impurity"]["bath_levels"],
        json!(direct.impurity.bath_levels)
    );
    let history = data["history"].as_array().expect("history");
    assert_eq!(history.len(), direct.history.len());
    for (doc, step) in history.iter().zip(&direct.history) {
        assert_eq!(bits(&doc["change"]), step.change.to_bits());
        assert_eq!(
            bits(&doc["quasiparticle_weight"]),
            step.quasiparticle_weight.to_bits()
        );
    }
    assert_eq!(
        data["errors"].as_array().expect("errors").len(),
        direct.errors.len()
    );
    // Half filling, and a correlated metal: 0 < Z < 1.
    assert!((direct.filling - 1.0).abs() < 1e-6, "{}", direct.filling);
    assert!(direct.quasiparticle_weight > 0.0 && direct.quasiparticle_weight < 1.0);
    assert_eq!(
        document["identity"]["task"]["method"]["fit_frequencies"], 64,
        "fitted on no more frequencies than the grid has"
    );

    // The impurity and its three bath levels: the dump's CASCI energy is
    // the energy the exact-diagonalisation solver reported.
    let handed = impurity::handoff(
        &ctx,
        &direct.impurity,
        &direct.solution,
        ScfSettings::default(),
    )
    .expect("handoff");
    let region = &data["fcidump"];
    assert_eq!(region["orbitals"], 4);
    assert_eq!(region["alpha"], handed.sector.alpha);
    assert_eq!(region["beta"], handed.sector.beta);
    assert_eq!(bits(&region["exact_energy"]), handed.exact_energy.to_bits());
    let through = casci_of(region["text"].as_str().expect("the dump"));
    assert!(
        (through - handed.exact_energy).abs() < 1e-8,
        "prepare gives {through}, the impurity solver {}",
        handed.exact_energy
    );

    // Without interaction there is nothing to renormalise.
    let free = ok(&json!({
        "verb": "embed", "model": hubbard(6, 1, 1.0, 0.0), "method": method(0.0),
    }));
    let data = &free["data"];
    assert_eq!(data["converged"], true);
    assert_eq!(data["history"].as_array().expect("history").len(), 1);
    let z = data["quasiparticle_weight"].as_f64().expect("Z");
    assert!((z - 1.0).abs() < 1e-6, "{z}");
    let doubles = data["double_occupancy"][0]
        .as_f64()
        .expect("double occupancy");
    assert!((doubles - 0.25).abs() < 1e-6, "{doubles}");
}

/// **What is not offered is refused by name.**
#[test]
fn what_the_embedding_cannot_do_is_refused_by_name() {
    let ctx = Ctx::new();
    let refused = |task: &Value| -> String {
        let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
        quantum::execute_json(&Ctx::new(), &request)
            .expect_err("refused before an identity exists")
            .to_string()
    };
    // A downfolded model from its JSON export.
    let document = run(&json!({
        "verb": "embed",
        "model": {"kind": "wannier", "text": "{}", "cells": [2, 2, 2]},
        "method": {"kind": "dmet"},
    }));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["error_code"], "UNSUPPORTED");
    let message = document["error"].to_string();
    assert!(
        message.contains("an embedding of a downfolded model read from its JSON export")
            && message.contains("writes the tight-binding part alone"),
        "{message}"
    );

    // Cluster DMFT, and DMFT without a chemical potential.
    let message = refused(&json!({
        "verb": "embed", "model": hubbard(6, 2, 1.0, 2.0),
        "method": {"kind": "dmft", "chemical_potential": 1.0},
    }));
    assert!(
        message.contains("cluster DMFT is not implemented"),
        "{message}"
    );
    let message = refused(&json!({
        "verb": "embed", "model": hubbard(6, 1, 1.0, 2.0), "method": {"kind": "dmft"},
    }));
    assert!(message.contains("chemical_potential"), "{message}");
    let message = refused(&json!({
        "verb": "embed", "model": hubbard(6, 1, 1.0, 2.0),
        "method": {"kind": "dmet", "bath_orbitals": 3},
    }));
    assert!(message.contains("bath_orbitals"), "{message}");

    // The library's own refusals, unchanged: an open shell, a fragment that
    // does not divide the ring, and a symmetry the problem does not have.
    let open_shell = lattice::hubbard(
        [4, 1, 1],
        [Boundary::Periodic; 3],
        &HubbardParameters::one_band(1.0, 4.0),
    )
    .expect("ring");
    let direct = periodic_dmet::run(&ctx, &open_shell, periodic_dmet::Settings::default())
        .expect_err("a half-filled ring of four sites is an open shell");
    let document = run(&json!({
        "verb": "embed", "model": hubbard(4, 1, 1.0, 4.0), "method": {"kind": "dmet"},
    }));
    assert_eq!(document["status"], "fail");
    assert_eq!(
        document["error"],
        serde_json::to_value(&direct).expect("JSON")
    );
    // Closed antiperiodically the same ring is a closed shell.
    let mut closed = hubbard(4, 1, 1.0, 4.0);
    closed["boundary"] = json!(["antiperiodic", "periodic", "periodic"]);
    assert_eq!(
        ok(&json!({"verb": "embed", "model": closed, "method": {"kind": "dmet"}}))["data"]["converged"],
        true
    );

    let direct = lattice::hubbard(
        [6, 1, 1],
        [Boundary::Periodic; 3],
        &HubbardParameters::one_band(1.0, 4.0),
    )
    .expect("ring")
    .supercell([4, 1, 1])
    .expect_err("four does not divide six");
    let document = run(&json!({
        "verb": "embed", "model": hubbard(6, 4, 1.0, 4.0), "method": {"kind": "dmet"},
    }));
    assert_eq!(
        document["error"],
        serde_json::to_value(&direct).expect("JSON")
    );

    let document = run(&json!({
        "verb": "embed", "model": hubbard(6, 1, 1.0, 2.0),
        "method": {"kind": "dmft", "chemical_potential": 0.3, "bath_orbitals": 2,
                   "frequencies": 32, "particle_hole_symmetric": true},
    }));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["error_code"], "INVALID_INPUT");

    let capabilities = quantum::capabilities();
    assert!(
        capabilities["verbs"]
            .as_array()
            .expect("verbs")
            .contains(&json!("embed"))
    );
    assert_eq!(capabilities["embed"]["models"]["wannier"]["offered"], false);
    assert_eq!(
        capabilities["embed"]["methods"]["dmft"]["default_bath_orbitals"],
        dmft::Settings::default().bath_orbitals
    );
}
