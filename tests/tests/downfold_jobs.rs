//! Wannierisation and downfolding of a periodic cell through the job layer.
//!
//! The methods are validated where they live, in `qemicore-wannier`. What is
//! held here is the wiring: that a `task.prop = "downfold"` job reaches the
//! pipeline with the ground state, the mesh, the band group, the trial
//! functions and the interaction controls it describes; that the model it
//! reports is the model the crate returns; and that the files it writes are
//! read back by the readers that exist for them.
//!
//! # The references
//!
//! - **Direct.** The pipeline called here step by step — `scf::run`,
//!   `bloch::run`, `overlaps::run`, `mlwf::run`, `interpolate::run`,
//!   `interactions::run`, `model::reference`, `model::run` — on the crystal
//!   the job's text parses to must give the job's centres, spreads,
//!   interactions and error terms to the bit.
//! - **Symmetry.** The four valence Wannier functions of diamond-structure
//!   silicon sit on the four bond midpoints and are equivalent.
//! - **The readers.** `_hr.dat` is read back by
//!   `qemicore_interop::materials::wannier90::hr::run`, and the model's JSON
//!   by `TightBinding::from_json`.
//!
//! Silicon at 5 Ha on 2×2×2 meshes: nothing here is converged.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::common::units::{Energy, HARTREE_PER_EV};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_interop::materials::wannier90::hr;
use qemicore_pbc::poscar;
use qemicore_pw::scf::{self, Settings};
use qemicore_resource::materials::downfolding;
use qemicore_wannier::{
    bloch, crpa, disentangle, dmft, frequency,
    head::Velocities,
    hubbard::{Bond, Boundary, Cluster, Filling},
    interactions,
    interpolate::{self, TightBinding},
    kanamori, mlwf,
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
    polarisation::{Axis, Elements},
    spectral,
};
use serde_json::{Value, json};

const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";
/// The bond midpoints of the atom at the origin, in fractional coordinates.
const MIDPOINTS: [[f64; 3]; 4] = [
    [0.125, 0.125, 0.125],
    [-0.375, 0.125, 0.125],
    [0.125, -0.375, 0.125],
    [0.125, 0.125, -0.375],
];
const PATH: [[f64; 3]; 2] = [[0.1, 0.1, 0.1], [0.3, 0.3, 0.3]];

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

/// The four valence bands of silicon as bond-centred functions.
fn downfold_job(downfold: &Value) -> Value {
    let trials: Vec<Value> = MIDPOINTS
        .iter()
        .map(|c| json!({"kind": "gaussian", "centre": c, "l": 0, "m": 0, "width_bohr": 1.5}))
        .collect();
    json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "downfold"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 5.0, "kmesh": {"divisions": [2, 2, 2]},
                           "allow_low_cutoff": true},
            "wannier": {"mesh": [2, 2, 2], "bands": 4, "group": [0, 4], "trials": trials},
            "downfold": downfold
        }
    })
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// **A downfold job is the crate's pipeline, to the bit**, and the files it
/// writes are read back by their readers.
#[test]
fn a_downfold_job_is_the_wannier_pipeline_and_its_files_read_back() {
    let document = downfold_job(&json!({
        "interactions": "bare",
        "shells": 0,
        "reference_path": {"kpoints": PATH},
        "export": ["json", "hr_dat"]
    }));
    let job = spec(&document);
    let (result, exports) = workflow::execute_with_exports(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.downfold.as_ref().expect("the model");

    // The pipeline, step by step.
    let ctx = Ctx::new();
    let silicon = poscar::parse(&ctx, SILICON, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).expect("the ground state");
    assert!(ground.converged);
    assert_eq!(
        result.energy.total.to_bits(),
        ground.energies.total.to_bits()
    );
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 4,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials: Vec<Trial> = MIDPOINTS
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    let overlap = overlaps::run(&ctx, &states, 0..4, &trials).expect("overlaps");
    let wannier = mlwf::run(&ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    let tight_binding = interpolate::run(&ctx, &states, &wannier).expect("H(R)");
    // No inter-site shell: on a 2×2×2 mesh the first one lies on the
    // boundary of the Wigner–Seitz supercell, which the crate refuses.
    let on_site = interactions::Controls {
        shells: 0,
        exchange: true,
    };
    let bare = interactions::run(&ctx, &states, &wannier, &on_site).expect("interactions");
    let reference = model::reference(&ctx, &ground, &PATH, 4).expect("reference bands");
    let subspace = Subspace::Isolated(0..4);
    let direct = model::run(
        &ctx,
        &Inputs {
            bloch: &states,
            wannier: &wannier,
            tight_binding: &tight_binding,
            interactions: Some(&bare),
            subspace: &subspace,
            reference: Some(&reference),
            coarser: None,
        },
    )
    .expect("the model");

    assert_eq!(reported.centres_bohr, direct.centres);
    assert_eq!(reported.spreads_bohr2, direct.spreads);
    assert_eq!(reported.centres_bohr, wannier.centres);
    assert_eq!(
        reported.spread.total.to_bits(),
        wannier.spread.total.to_bits()
    );
    assert_eq!(
        reported.spread.invariant.to_bits(),
        wannier.spread.invariant.to_bits()
    );
    assert_eq!(reported.localisation.converged, wannier.converged);
    assert_eq!(reported.localisation.steps, wannier.history.len() - 1);
    assert_eq!(
        reported.localisation.initial_spread_bohr2.to_bits(),
        wannier.history[0].total.to_bits()
    );
    assert_eq!(reported.localisation.reality, wannier.reality);
    assert_eq!(
        (reported.wannier, reported.bands, reported.mesh),
        (4, 4, [2, 2, 2])
    );
    assert_eq!(reported.subspace, "isolated");
    assert_eq!(reported.filling.to_bits(), direct.filling.to_bits());
    assert!((reported.filling - 8.0).abs() < 1e-10);
    assert_eq!(reported.lattice_vectors, tight_binding.vectors.len());
    assert_eq!(
        reported.hermiticity_ha.to_bits(),
        tight_binding.hermiticity.to_bits()
    );
    assert_eq!(reported.decay.len(), tight_binding.decay.len());
    for (shell, expected) in reported.decay.iter().zip(&tight_binding.decay) {
        assert_eq!(shell.largest_ha.to_bits(), expected.largest.to_bits());
        assert_eq!(shell.distance_bohr.to_bits(), expected.distance.to_bits());
    }
    assert_eq!(reported.reference_kpoints, 2);
    // U, U′, J and V are the crate's.
    let coulomb = reported.interactions.as_ref().expect("interactions");
    assert_eq!(coulomb.kind, "bare");
    assert_eq!(coulomb.density_ha, bare.density);
    assert_eq!(coulomb.exchange_ha, bare.exchange);
    assert!(coulomb.intersite.is_empty() && bare.intersite.is_empty());
    assert_eq!(coulomb.madelung_ha.to_bits(), bare.madelung.to_bits());
    assert!(coulomb.screening.is_none());
    // The Hubbard reduction and every typed error term.
    assert_eq!(reported.hubbard.energies_ha, direct.hubbard.energies);
    assert_eq!(reported.hubbard.u_ha, direct.hubbard.u);
    assert_eq!(reported.hubbard.kept_hoppings, direct.hubbard.kept_hoppings);
    assert_eq!(
        reported.hubbard.dropped_hopping_norm_ha.to_bits(),
        direct.hubbard.dropped_hopping_norm.to_bits()
    );
    assert_eq!(reported.errors.len(), direct.errors.len());
    for (term, expected) in reported.errors.iter().zip(&direct.errors) {
        assert_eq!(term.name, expected.name);
        assert_eq!(
            term.value.map(f64::to_bits),
            expected.value.map(f64::to_bits)
        );
        assert_eq!(term.unit, expected.unit);
        assert_eq!(term.detail, expected.detail);
        let basis = match expected.basis {
            Basis::Measured => "measured",
            Basis::Bound => "bound",
            Basis::Heuristic => "heuristic",
        };
        assert_eq!(term.basis, basis);
    }
    // The interpolation was measured on the path, and the total stays a
    // heuristic without a number, as required.
    let measured = reported
        .errors
        .iter()
        .find(|t| t.name == "interpolation.inside.max")
        .expect("the interpolation term");
    assert!(measured.basis == "measured" && measured.value.is_some());
    let total = reported
        .errors
        .iter()
        .find(|t| t.name == "downfolding.total")
        .expect("the total");
    assert!(total.basis == "heuristic" && total.value.is_none());
    assert_eq!(reported.warnings, direct.warnings);

    // Symmetry: four equivalent functions on the bond midpoints, a/8 from
    // the atom along (1,1,1), (1,−1,−1), (−1,1,−1), (−1,−1,1).
    let a = 2.0 * silicon.lattice().vectors_bohr()[0][1];
    let signs = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    for (n, centre) in reported.centres_bohr.iter().enumerate() {
        for axis in 0..3 {
            assert!(
                (centre[axis] - signs[n][axis] * a / 8.0).abs() < 1e-5,
                "{centre:?}"
            );
        }
        assert!((reported.spreads_bohr2[n] / reported.spreads_bohr2[0] - 1.0).abs() < 1e-6);
    }
    let u = reported.hubbard.u_ha.as_ref().expect("U");
    assert!(u.iter().all(|x| (x / u[0] - 1.0).abs() < 1e-6 && *x > 0.0));

    // The files: asked for in the document, returned beside the result.
    assert_eq!(reported.exports, ["hr_dat", "json"]);
    let read = TightBinding::from_json(exports.model_json.as_ref().expect("the model"))
        .expect("the crate reads its own JSON");
    assert_eq!(read, direct.tight_binding);
    let text = exports.hr_dat.as_ref().expect("_hr.dat");
    let parsed = hr::run(&ctx, text).expect("the interop reader reads it back");
    assert_eq!(parsed.num_wann, 4);
    assert_eq!(parsed.vectors, tight_binding.vectors);
    assert_eq!(parsed.degeneracy, tight_binding.degeneracy);
    assert!(parsed.comment.contains(&result.run.id));
    let mut largest: f64 = 0.0;
    for (written, expected) in parsed.hoppings_ev.iter().zip(&tight_binding.hoppings) {
        for (w, e) in written.iter().zip(expected) {
            largest = largest
                .max((w[0] - e[0] / HARTREE_PER_EV).abs())
                .max((w[1] - e[1] / HARTREE_PER_EV).abs());
        }
    }
    assert!(largest < 1e-9, "H(R) in eV read back to {largest}");

    // The document, the report and the identity.
    let json = result.to_json().expect("json");
    assert_eq!(
        qemicore::common::schema::result::CalcResult::from_json(&json)
            .expect("read back")
            .plane_wave,
        result.plane_wave
    );
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    for expected in [
        "### Downfolded model",
        "`4` Wannier functions from an isolated band group",
        "Interactions (`bare`)",
        "| downfolding.total | no number |",
        "Written beside this result: hr_dat, json.",
    ] {
        assert!(report.contains(expected), "{expected}\n{report}");
    }
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    let cell = canonical.cell.as_ref().unwrap();
    let written = cell.downfold.as_ref().unwrap();
    assert_eq!(written.shells, Some(0));
    assert_eq!(written.exchange, Some(true));
    assert_eq!(written.reference_path.as_ref().unwrap().bands, Some(4));
    let localise = cell.wannier.as_ref().unwrap().localise.as_ref().unwrap();
    assert_eq!(localise.method.as_deref(), Some("conjugate_gradient"));
    assert_eq!(
        localise.max_iterations,
        Some(mlwf::Controls::default().max_iterations)
    );
    assert_eq!(result.run.id, canonical.content_hash().unwrap().short());
    let id = |d: &Value| workflow::plan(&spec(d), u64::MAX).expect("a plan").run_id;
    let mut other = document.clone();
    other["cell"]["wannier"]["trials"][0]["width_bohr"] = json!(1.6);
    assert_ne!(id(&other), result.run.id);
    let mut other = document.clone();
    other["cell"]["downfold"]["export"] = json!(["json"]);
    assert_ne!(id(&other), result.run.id);
    let mut other = document.clone();
    other["cell"]["downfold"]["exchange"] = json!(true);
    assert_eq!(id(&other), result.run.id, "a default spelled out");

    // A screened interaction the crate refuses: its refusal, verbatim, on a
    // failed result — every transition of four bands lies inside the target.
    let controls = crpa::Controls {
        screening: crpa::Screening::Constrained,
        bands: 4,
        cutoff: 1.0,
        band_step: 1,
        cutoff_step: 0.25,
        elements: Elements::Automatic,
        interactions: on_site,
    };
    let refusal = crpa::run(&ctx, &states, &wannier, &controls).expect_err("refused by the crate");
    let screened = downfold_job(&json!({
        "interactions": "crpa",
        "shells": 0,
        "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1, "cutoff_step_ha": 0.25}
    }));
    let failed = workflow::execute(&Ctx::new(), &spec(&screened)).expect("a failed result");
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(
        failed.error.as_ref().unwrap().to_string(),
        refusal.to_string()
    );
}

/// **Refusals at the door**, the same from the run, the plan and the
/// canonical document.
#[test]
fn downfold_requests_the_pipeline_cannot_take_are_refused_by_name() {
    let base = downfold_job(&json!({"interactions": "bare", "shells": 0}));
    let patch = |pointer: &str, value: Value| {
        let mut out = base.clone();
        let mut at = &mut out;
        let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
        for part in &parts[..parts.len() - 1] {
            at = at.get_mut(*part).expect("an object on the way");
        }
        at[parts[parts.len() - 1]] = value;
        out
    };
    let mut wrong = Vec::new();
    for (document, code, names) in [
        (
            patch("/cell/wannier", Value::Null),
            "INVALID_INPUT",
            "cell.wannier",
        ),
        (
            patch("/cell/wannier/group", json!([0, 3])),
            "INVALID_INPUT",
            "exactly that many trial",
        ),
        (
            patch("/cell/wannier/group", json!([2, 6])),
            "INVALID_INPUT",
            "cell.wannier.group",
        ),
        (
            patch("/cell/wannier/group", Value::Null),
            "INVALID_INPUT",
            "exactly one of group",
        ),
        (
            patch("/cell/wannier/trials", json!([])),
            "INVALID_INPUT",
            "trial functions",
        ),
        (
            patch("/cell/wannier/mesh", json!([0, 2, 2])),
            "INVALID_INPUT",
            "cell.wannier.mesh",
        ),
        (
            patch("/cell/wannier/mesh", json!([64, 64, 64])),
            "INVALID_INPUT",
            "4096",
        ),
        (
            patch("/cell/wannier/bands", json!(1000)),
            "INVALID_INPUT",
            "eigensolver's ceiling",
        ),
        (
            patch("/cell/downfold/interactions", json!("gw")),
            "INVALID_INPUT",
            "none, bare, crpa, rpa",
        ),
        (
            patch("/cell/downfold/interactions", json!("crpa")),
            "INVALID_INPUT",
            "screening",
        ),
        (
            patch("/cell/downfold/export", json!(["cube"])),
            "INVALID_INPUT",
            "is not an export",
        ),
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "none", "shells": 2}),
            ),
            "INVALID_INPUT",
            "accepted and discarded",
        ),
        (
            patch("/cell/downfold", json!({"coarser_mesh": [2, 2, 2]})),
            "INVALID_INPUT",
            "coarser_mesh",
        ),
        (
            patch(
                "/cell/plane_wave/spin",
                json!({"polarised": true, "fixed_moment": 0.0}),
            ),
            "UNSUPPORTED",
            "spin-polarised ground state",
        ),
        (
            patch("/cell/periodic", json!([true, true, false])),
            "INVALID_INPUT",
            "open axis",
        ),
        (
            patch(
                "/cell/plane_wave/hubbard",
                json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
            ),
            "UNSUPPORTED",
            "Hubbard term",
        ),
        (
            patch("/task/prop", json!("energy")),
            "INVALID_INPUT",
            "task.prop = \"downfold\"",
        ),
        // Imaginary frequencies belong to a screened interaction, and the
        // grid and band count are held to the engine's rules at the door.
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "bare", "shells": 0, "frequencies": [0.0, 1.0]}),
            ),
            "INVALID_INPUT",
            "cell.downfold.frequencies",
        ),
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "bare", "shells": 0, "frequency_bands": 4}),
            ),
            "INVALID_INPUT",
            "cell.downfold.frequency_bands",
        ),
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "rpa", "shells": 0, "frequencies": [1.0, 0.5],
                       "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                                     "cutoff_step_ha": 0.25}}),
            ),
            "INVALID_INPUT",
            "strictly ascending",
        ),
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "rpa", "shells": 0, "frequencies": [-0.5],
                       "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                                     "cutoff_step_ha": 0.25}}),
            ),
            "INVALID_INPUT",
            "cell.downfold.frequencies",
        ),
        (
            patch(
                "/cell/downfold",
                json!({"interactions": "rpa", "shells": 0, "frequencies": [0.0],
                       "frequency_bands": 5,
                       "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                                     "cutoff_step_ha": 0.25}}),
            ),
            "INVALID_INPUT",
            "cell.downfold.frequency_bands",
        ),
    ] {
        let error = refused(&document);
        let text = error.to_string();
        if error.code() != code || !text.contains(names) {
            wrong.push(format!("({code}, {names:?}): {text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // A slab with its open axis written correctly is refused by name.
    let mut slab = base.clone();
    slab["cell"]["periodic"] = json!([true, true, false]);
    slab["cell"]["plane_wave"]["kmesh"]["divisions"] = json!([2, 2, 1]);
    let error = refused(&slab);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("\"downfold\" on a slab"),
        "{error}"
    );
    // The plan prices the Bloch states and the functions on the supercell grid.
    let energy = {
        let mut document = base.clone();
        document["task"]["prop"] = json!("energy");
        document["cell"].as_object_mut().unwrap().remove("wannier");
        document["cell"].as_object_mut().unwrap().remove("downfold");
        workflow::plan(&spec(&document), u64::MAX).expect("a plan")
    };
    let planned = workflow::plan(&spec(&base), u64::MAX).expect("a plan");
    assert!(planned.memory.required_bytes > energy.memory.required_bytes);
}

/// Silicon's four valence functions with eight Bloch bands, for a screened
/// interaction: the polarisation needs empty bands.
fn screened_job(wannier: &Value, screening_bands: u32) -> Value {
    let mut document = downfold_job(&json!({
        "interactions": "crpa",
        "shells": 0,
        "screening": {"bands": screening_bands, "cutoff_ha": 1.0, "band_step": 1,
                      "cutoff_step_ha": 0.25}
    }));
    for (key, value) in wannier.as_object().expect("an object") {
        document["cell"]["wannier"][key] = value.clone();
    }
    document
}

/// The screened model of a job against `crpa::run` on the direct chain.
fn assert_screened_is_direct(
    reported: &qemicore::common::schema::cell::DownfoldResult,
    screened: &interactions::Interactions,
) {
    let coulomb = reported.interactions.as_ref().expect("interactions");
    assert_eq!(coulomb.kind, "crpa_static");
    assert_eq!(
        coulomb
            .density_ha
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        screened
            .density
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(coulomb.exchange_ha, screened.exchange);
    let record = coulomb.screening.as_ref().expect("the screening record");
    let expected = screened.screening.as_ref().expect("the crate's record");
    assert_eq!(record.bands, expected.bands);
    assert_eq!(record.target, expected.target);
    assert_eq!(record.bare_onsite_ha, expected.bare_onsite);
    // The Q = 0 term was screened by the k·p limit, and the record is the
    // crate's to the bit.
    assert_eq!(record.q0_treatment.as_deref(), Some("kp_head"));
    let limit = expected
        .long_wavelength
        .as_ref()
        .expect("the crate's limit");
    let written = record.long_wavelength.as_ref().expect("the limit");
    assert_eq!(written.velocities, "pseudopotential");
    assert_eq!(
        written.principal.map(f64::to_bits),
        limit.macroscopic.principal.map(f64::to_bits)
    );
    assert_eq!(
        written.principal_without_local_fields.map(f64::to_bits),
        limit
            .macroscopic
            .principal_without_local_fields
            .map(f64::to_bits)
    );
    assert_eq!(written.tensor, limit.macroscopic.tensor);
    assert_eq!(
        written.screened_madelung_ha.to_bits(),
        limit.madelung.to_bits()
    );
    assert_eq!(written.shift_ha.to_bits(), limit.shift.to_bits());
    assert_eq!(written.madelung_ha.to_bits(), screened.madelung.to_bits());
    assert_eq!(
        written.spread_ha.map(f64::to_bits),
        limit.spread.map(f64::to_bits)
    );
    assert!(written.principal.iter().all(|&e| e >= 1.0));
    // Screened below bare, on site.
    let j = reported.wannier;
    for i in 0..j {
        assert!(
            coulomb.density_ha[i * j + i] < record.bare_onsite_ha[i],
            "U_{i}{i} = {} against bare {}",
            coulomb.density_ha[i * j + i],
            record.bare_onsite_ha[i]
        );
    }
}

/// The codes the result gives the model's and the frequency grid's
/// warnings: the statements about a screened `Q = 0` term, a metal and the
/// grid carry their own.
fn assert_warning_codes(result: &qemicore::common::schema::result::CalcResult) {
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    let grid = reported.frequency.as_ref().map(|f| &f.warnings);
    let real = reported.real_axis.as_ref().map(|f| &f.warnings);
    let metal = reported.imaginary_axis.as_ref().map(|f| &f.warnings);
    for message in reported
        .warnings
        .iter()
        .chain(grid.into_iter().flatten())
        .chain(real.into_iter().flatten())
        .chain(metal.into_iter().flatten())
    {
        let code = &result
            .warnings
            .iter()
            .find(|w| &w.message == message)
            .expect("every model warning is on the result")
            .code;
        let expected = if message.starts_with("screening the Q = 0 term raised") {
            "DOWNFOLD_Q0_SCREENING_RAISED"
        } else if message.contains("the mesh does not resolve how the screening varies") {
            "DOWNFOLD_Q0_SPREAD"
        } else if message == crpa::METAL_WARNING {
            "DOWNFOLD_METAL_Q0_UNSCREENED"
        } else if message.starts_with("an on-site U falls by") {
            "DOWNFOLD_FREQUENCY_NOT_MONOTONE"
        } else if message.starts_with("the largest frequency does not reach") {
            "DOWNFOLD_FREQUENCY_TAIL"
        } else if message.starts_with("the polarisation at imaginary frequencies sums every band") {
            "DOWNFOLD_FREQUENCY_ODD_PART"
        } else if message.starts_with("an on-site U has a positive imaginary part") {
            "DOWNFOLD_SPECTRAL_ABSORPTION"
        } else if message.starts_with("frequencies below") {
            "DOWNFOLD_SPECTRAL_CROSSOVER"
        } else if message.starts_with("the Q = 0 term of this metal was screened completely") {
            "DOWNFOLD_THOMAS_FERMI_CELL_TERM"
        } else {
            "DOWNFOLD_MODEL_WARNING"
        };
        assert_eq!(code, expected, "{message}");
    }
}

/// **A screened downfold job is `crpa::run` on the direct chain, to the
/// bit**, with its `Q = 0` term screened by the k·p head and that recorded.
#[test]
fn a_screened_downfold_job_screens_its_q0_term_by_the_kp_head() {
    let document = screened_job(&json!({"bands": 8}), 8);
    let job = spec(&document);
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");

    let ctx = Ctx::new();
    let silicon = poscar::parse(&ctx, SILICON, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 8,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials: Vec<Trial> = MIDPOINTS
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    let overlap = overlaps::run(&ctx, &states, 0..4, &trials).expect("overlaps");
    let wannier = mlwf::run(&ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    let screened = crpa::run(
        &ctx,
        &states,
        &wannier,
        &crpa::Controls {
            screening: crpa::Screening::Constrained,
            bands: 8,
            cutoff: 1.0,
            band_step: 1,
            cutoff_step: 0.25,
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 0,
                exchange: true,
            },
        },
    )
    .expect("the screened interaction");
    assert_screened_is_direct(reported, &screened.interactions);
    let record = reported
        .interactions
        .as_ref()
        .and_then(|c| c.screening.as_ref())
        .expect("the record");
    assert!(
        record.projected.is_none(),
        "an isolated group is not projected"
    );
    assert_eq!(record.head_excess_ha, Some(0.0));
    assert_warning_codes(&result);

    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(
        report.contains("screened by the k·p limit `q → 0` of the constrained polarisation"),
        "{report}"
    );
    assert!(!report.contains("left unscreened"), "{report}");
}

/// **A disentangled screened downfold job runs**, by the weighted scheme of
/// Şaşıoğlu, Friedrich and Blügel, and is `crpa::run` on the direct chain to
/// the bit. The outer window holds the four valence bands at Γ, one
/// conduction band at L and two at X, and stops below the next band at every
/// mesh point (Γ15 at 0.331 Ha, L at 0.361 Ha at this cutoff), so six bands
/// carry weight in a four-function subspace.
#[test]
fn a_disentangled_screened_downfold_job_runs_by_the_weighted_scheme() {
    let window = json!({"min": -1.0, "max": 0.32});
    let document = screened_job(
        &json!({"bands": 8, "group": null, "outer_window_ha": window}),
        8,
    );
    let job = spec(&document);
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    assert_eq!(reported.subspace, "entangled");

    let ctx = Ctx::new();
    let silicon = poscar::parse(&ctx, SILICON, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 8,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials: Vec<Trial> = MIDPOINTS
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    let overlap = overlaps::run(&ctx, &states, 0..8, &trials).expect("overlaps");
    let subspace = disentangle::run(
        &ctx,
        &states,
        &overlap,
        &disentangle::Windows {
            outer: (-1.0, 0.32),
            frozen: None,
        },
        &disentangle::Controls::default(),
    )
    .expect("the subspace");
    let wannier = mlwf::run(
        &ctx,
        &states,
        &subspace.overlaps,
        &mlwf::Controls::default(),
    )
    .expect("MLWF");
    let screened = crpa::run(
        &ctx,
        &states,
        &wannier,
        &crpa::Controls {
            screening: crpa::Screening::Constrained,
            bands: 8,
            cutoff: 1.0,
            band_step: 1,
            cutoff_step: 0.25,
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 0,
                exchange: true,
            },
        },
    )
    .expect("the screened interaction");
    assert_screened_is_direct(reported, &screened.interactions);
    let record = reported
        .interactions
        .as_ref()
        .and_then(|c| c.screening.as_ref())
        .expect("the record");
    let projected = record.projected.as_ref().expect("the projection record");
    let expected = screened
        .interactions
        .screening
        .as_ref()
        .and_then(|s| s.projected.as_ref())
        .expect("the crate's projection");
    assert_eq!(projected.bands, expected.bands);
    assert_eq!(projected.bands, [0, 1, 2, 3, 4, 5]);
    assert_eq!(projected.mixed_states, expected.mixed_states);
    assert_eq!(projected.reduced_transitions, expected.reduced_transitions);
    assert!(projected.mixed_states > 0 && projected.reduced_transitions > 0);
    assert_warning_codes(&result);
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(
        report.contains("Entangled subspace, screened by the weighted scheme"),
        "{report}"
    );
}

/// Silicon's Bloch states on the 2×2×2 mesh with eight bands and the four
/// valence functions, built step by step as the job builds them.
fn silicon_functions(ctx: &Ctx) -> (bloch::Bloch, mlwf::Wannier) {
    let silicon = poscar::parse(ctx, SILICON, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(ctx, &silicon, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        ctx,
        &ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 8,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials: Vec<Trial> = MIDPOINTS
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    let overlap = overlaps::run(ctx, &states, 0..4, &trials).expect("overlaps");
    let wannier = mlwf::run(ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    (states, wannier)
}

/// The frequency block of a job against `frequency::run`, to the bit.
fn assert_frequencies_are_direct(
    reported: &qemicore::common::schema::cell::DownfoldFrequency,
    direct: &frequency::Dynamic,
    kind: &str,
) {
    assert_eq!(reported.kind, kind);
    assert_eq!(reported.points.len(), direct.points.len());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (point, expected) in reported.points.iter().zip(&direct.points) {
        assert_eq!(point.frequency_ha.to_bits(), expected.frequency.to_bits());
        assert_eq!(point.odd.to_bits(), expected.odd.to_bits());
        let elements = &point.interactions;
        assert_eq!(elements.kind, kind);
        assert_eq!(
            bits(&elements.density_ha),
            bits(&expected.interactions.density)
        );
        assert_eq!(
            bits(&elements.exchange_ha),
            bits(&expected.interactions.exchange)
        );
        assert_eq!(
            elements.madelung_ha.to_bits(),
            expected.interactions.madelung.to_bits()
        );
        let record = elements.screening.as_ref().expect("the record");
        let screening = expected.interactions.screening.as_ref().expect("screening");
        assert_eq!(record.bands, screening.bands);
        assert_eq!(bits(&record.bare_onsite_ha), bits(&screening.bare_onsite));
        assert_eq!(point.warnings, screening.warnings);
    }
    let analytic = &reported.analytic;
    assert_eq!(
        analytic.imaginary_ha.to_bits(),
        direct.analytic.imaginary.to_bits()
    );
    assert_eq!(analytic.odd.to_bits(), direct.analytic.odd.to_bits());
    assert_eq!(
        analytic.largest_fall_ha.to_bits(),
        direct.analytic.largest_fall.to_bits()
    );
    assert_eq!(
        bits(&analytic.remaining_ha),
        bits(&direct.analytic.remaining)
    );
    assert_eq!(bits(&analytic.tail_ha3), bits(&direct.analytic.tail));
    assert_eq!(
        analytic.tail_change.map(f64::to_bits),
        direct.analytic.tail_change.map(f64::to_bits)
    );
    for message in &direct.warnings {
        assert!(reported.warnings.contains(message), "{message}");
    }
}

/// **`U(iω)` of a downfold job is `frequency::run` on the direct chain, to
/// the bit**: silicon's valence functions, cRPA at three imaginary
/// frequencies beside the static model, which is unchanged by them. The
/// static point equals the static model's elements, and every on-site `U`
/// rises toward the bare one. The band count is the whole Bloch set, so the
/// multiplet check could not run, and the result says so under its code;
/// one that splits Γ₁₅ is refused by name.
#[test]
fn a_downfold_job_at_imaginary_frequencies_is_the_frequency_module_to_the_bit() {
    let frequencies = [0.0, 0.5, 2.0];
    let mut document = screened_job(&json!({"bands": 8}), 8);
    document["cell"]["downfold"]["frequencies"] = json!(frequencies);
    let job = spec(&document);
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    let downfold = canonical
        .cell
        .as_ref()
        .and_then(|c| c.downfold.as_ref())
        .expect("the block");
    assert_eq!(downfold.frequency_bands, Some(8), "written back");
    let mut spelled = document.clone();
    spelled["cell"]["downfold"]["frequency_bands"] = json!(8);
    let id = |document: &Value| {
        workflow::plan(&spec(document), u64::MAX)
            .expect("a plan")
            .run_id
    };
    assert_eq!(id(&document), id(&spelled));
    let without = screened_job(&json!({"bands": 8}), 8);
    assert_ne!(id(&document), id(&without));
    assert!(
        workflow::plan(&job, u64::MAX)
            .expect("a plan")
            .memory
            .required_bytes
            > workflow::plan(&spec(&without), u64::MAX)
                .expect("a plan")
                .memory
                .required_bytes
    );

    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    let grid = reported.frequency.as_ref().expect("the frequency block");

    let ctx = Ctx::new();
    let (states, wannier) = silicon_functions(&ctx);
    let direct = frequency::run(
        &ctx,
        &states,
        &wannier,
        &frequency::Controls {
            screening: crpa::Screening::Constrained,
            bands: 8,
            cutoff: 1.0,
            frequencies: frequencies.to_vec(),
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 0,
                exchange: true,
            },
        },
    )
    .expect("U(iω)");
    assert_frequencies_are_direct(grid, &direct, "crpa_imaginary");
    assert_eq!((grid.bands, grid.cutoff_ha), (8, 1.0));
    // The static model is the one a job without frequencies reports.
    let static_elements = reported.interactions.as_ref().expect("the static model");
    assert_eq!(static_elements.kind, "crpa_static");
    let static_point = &grid.points[0].interactions.density_ha;
    let largest = static_point
        .iter()
        .zip(&static_elements.density_ha)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "silicon cRPA U(iω) at ω = 0, 0.5, 2 Ha: {:.6}, {:.6}, {:.6} (bare {:.6}); ω = 0 against \
         the static model {largest:.1e}; tail change {:?}",
        grid.points[0].interactions.density_ha[0],
        grid.points[1].interactions.density_ha[0],
        grid.points[2].interactions.density_ha[0],
        static_elements
            .screening
            .as_ref()
            .map_or(f64::NAN, |s| s.bare_onsite_ha[0]),
        grid.analytic.tail_change
    );
    assert!(largest < 1e-12, "{largest:e}");
    let j = reported.wannier;
    for i in 0..j {
        let onsite: Vec<f64> = grid
            .points
            .iter()
            .map(|p| p.interactions.density_ha[i * j + i])
            .collect();
        assert!(onsite.windows(2).all(|w| w[0] <= w[1]), "{onsite:?}");
    }
    let codes: Vec<&str> = result.warnings.iter().map(|w| w.code.as_str()).collect();
    assert!(codes.contains(&"DOWNFOLD_FREQUENCY_ODD_PART"), "{codes:?}");
    assert_warning_codes(&result);

    // Six bands keep two of the three Γ₁₅ states: refused by the engine,
    // by name.
    let mut split = document.clone();
    split["cell"]["downfold"]["frequency_bands"] = json!(6);
    let error = match workflow::execute(&Ctx::new(), &spec(&split)) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error
            .to_string()
            .contains("U(iω) with a band count that splits a degenerate multiplet"),
        "{error}"
    );
}

/// A chain of hydrogen atoms in a box, one atom per cell: one half-filled
/// band, a metal, smeared by a Gaussian of 0.02 Ha.
const CHAIN: &str = "H\n1.0\n1.852 0 0\n0 4.7626 0\n0 0 4.7626\nH\n1\nDirect\n0 0 0\n";

fn chain_job(interactions: &str) -> Value {
    json!({
        "mol": {"geom": CHAIN, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "downfold"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 6.0, "kmesh": {"divisions": [8, 1, 1]},
                           "allow_low_cutoff": true,
                           "occupations": {"kind": "gaussian", "width_ha": 0.02}},
            "wannier": {"mesh": [4, 1, 1], "bands": 4, "group": [0, 1],
                        "trials": [{"kind": "gaussian", "centre": [0.0, 0.0, 0.0], "l": 0,
                                    "m": 0, "width_bohr": 1.5}]},
            "downfold": {
                "interactions": interactions,
                "shells": 0,
                "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                              "cutoff_step_ha": 0.25},
                "frequencies": [0.0, 1.0]
            }
        }
    })
}

/// **A smeared metal is screened when its Fermi surface lies inside the
/// target**: the hydrogen chain's half-filled band is the one-band model's
/// target, and the job is `crpa::run` and `frequency::run` on the smeared
/// direct chain, to the bit. Its static full RPA needs the limit `q → 0` of
/// a metal, which the engine refuses by name, and a job without frequencies
/// passes that refusal through.
#[test]
fn a_smeared_metal_is_screened_inside_its_target_and_its_full_rpa_is_refused() {
    let job = spec(&chain_job("crpa"));
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");

    let ctx = Ctx::new();
    let chain = poscar::parse(&ctx, CHAIN, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(6.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = qemicore_pw::occupations::Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).expect("the ground state");
    assert_eq!(
        result.energy.total.to_bits(),
        ground.energies.free.to_bits()
    );
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [4, 1, 1],
            bands: 4,
            davidson: None,
        },
    )
    .expect("Bloch states");
    assert!(
        states.smearing().is_some(),
        "the occupation function is attached"
    );
    // A metal: the band is partly filled at the mesh points.
    assert!((0..4).any(|k| {
        let f = states.occupations(k)[0];
        f > 1e-3 && f < 1.0 - 1e-3
    }));
    let trials = [Trial::gaussian([0.0; 3], 0, 0, 1.5)];
    let overlap = overlaps::run(&ctx, &states, 0..1, &trials).expect("overlaps");
    let wannier = mlwf::run(&ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    let controls = interactions::Controls {
        shells: 0,
        exchange: true,
    };
    let screened = crpa::run(
        &ctx,
        &states,
        &wannier,
        &crpa::Controls {
            screening: crpa::Screening::Constrained,
            bands: 4,
            cutoff: 1.0,
            band_step: 1,
            cutoff_step: 0.25,
            elements: Elements::Automatic,
            interactions: controls,
        },
    )
    .expect("the screened interaction of a metal");
    let coulomb = reported.interactions.as_ref().expect("interactions");
    assert_eq!(coulomb.kind, "crpa_static");
    assert_eq!(
        coulomb
            .density_ha
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        screened
            .interactions
            .density
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    let record = coulomb.screening.as_ref().expect("the record");
    assert_eq!(record.q0_treatment.as_deref(), Some("kp_head"));
    assert!(coulomb.density_ha[0] < record.bare_onsite_ha[0]);
    let direct = frequency::run(
        &ctx,
        &states,
        &wannier,
        &frequency::Controls {
            screening: crpa::Screening::Constrained,
            bands: 4,
            cutoff: 1.0,
            frequencies: vec![0.0, 1.0],
            elements: Elements::Automatic,
            interactions: controls,
        },
    )
    .expect("U(iω) of a metal");
    assert_frequencies_are_direct(
        reported.frequency.as_ref().expect("the grid"),
        &direct,
        "crpa_imaginary",
    );
    println!(
        "hydrogen chain (smeared metal), one-band cRPA U = {:.6} Ha (bare {:.6}); U(i·1 Ha) = {:.6}",
        coulomb.density_ha[0], record.bare_onsite_ha[0], direct.points[1].interactions.density[0]
    );
    assert_warning_codes(&result);

    // The full RPA of the same metal without frequencies: the static limit
    // q → 0 is refused by name (with frequencies the job goes on to the
    // spectral module: a_full_rpa_metal_with_frequencies_goes_to_the_spectral_module).
    let mut full = chain_job("rpa");
    full["cell"]["downfold"]
        .as_object_mut()
        .expect("the block")
        .remove("frequencies");
    let error = match workflow::execute(&Ctx::new(), &spec(&full)) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error
            .to_string()
            .contains("the polarisation of a metal in the limit q → 0"),
        "{error}"
    );
}

/// A spectral block of a job against `spectral::run`, to the bit: every
/// point's real and imaginary parts, its dielectric treatment, and the run's
/// analytic properties, Drude limit and crossover.
fn assert_spectral_is_direct(
    reported: &qemicore::common::schema::cell::DownfoldSpectral,
    direct: &spectral::Spectrum,
    kind: &str,
) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(reported.kind, kind);
    assert_eq!(reported.points.len(), direct.points.len());
    for (point, expected) in reported.points.iter().zip(&direct.points) {
        assert_eq!(point.frequency_ha.to_bits(), expected.frequency.to_bits());
        assert_eq!(point.odd.to_bits(), expected.odd.to_bits());
        assert_eq!(point.interactions.kind, kind);
        assert_eq!(
            bits(&point.interactions.density_ha),
            bits(&expected.interactions.density)
        );
        assert_eq!(
            bits(&point.interactions.exchange_ha),
            bits(&expected.interactions.exchange)
        );
        assert_eq!(
            bits(&point.imaginary.density_ha),
            bits(&expected.imaginary.density)
        );
        assert_eq!(
            bits(&point.imaginary.exchange_ha),
            bits(&expected.imaginary.exchange)
        );
        let d = &expected.dielectric;
        assert_eq!(
            point.dielectric.madelung_ha.map(f64::to_bits),
            [d.madelung.re.to_bits(), d.madelung.im.to_bits()]
        );
        assert_eq!(
            point.dielectric.shift_ha.map(f64::to_bits),
            [d.shift.re.to_bits(), d.shift.im.to_bits()]
        );
        let treatment = match d.treatment {
            spectral::Treatment::Bare => "bare",
            spectral::Treatment::RealTensor => "real_tensor",
            spectral::Treatment::Isotropic { .. } => "isotropic",
            spectral::Treatment::ScreenedCompletely => "screened_completely",
        };
        assert_eq!(point.dielectric.treatment, treatment);
        let screening = expected.interactions.screening.as_ref().expect("screening");
        assert_eq!(point.warnings, screening.warnings);
    }
    let a = &direct.analytic;
    assert_eq!(reported.analytic.odd.to_bits(), a.odd.to_bits());
    assert_eq!(
        reported.analytic.absorption_ha.map(f64::to_bits),
        a.absorption.map(f64::to_bits)
    );
    assert_eq!(
        reported.analytic.reality_ha.map(f64::to_bits),
        a.reality.map(f64::to_bits)
    );
    assert_eq!(
        reported.analytic.asymmetry_ha.to_bits(),
        a.asymmetry.to_bits()
    );
    assert_eq!(
        reported.crossover_ha.map(f64::to_bits),
        direct.crossover.map(f64::to_bits)
    );
    match (&reported.drude, &direct.drude) {
        (Some(got), Some(expected)) => {
            assert_eq!(got.plasma_ha2, expected.plasma);
            assert_eq!(got.principal_ha2, expected.principal);
            assert_eq!(got.states, expected.states);
            assert_eq!(
                got.density_of_states.to_bits(),
                expected.density_of_states.to_bits()
            );
        }
        (None, None) => {}
        other => panic!("the Drude limits differ: {other:?}"),
    }
    assert_eq!(reported.warnings, direct.warnings);
}

/// **`U(ω + iη)` of a downfold job is `spectral::run` on the real axis, to
/// the bit**: silicon's valence functions in cRPA at two real frequencies,
/// real and imaginary parts of every element, beside the static model. At
/// `ω > 0` the absorptive part is not positive (the supercell's Madelung
/// constant is positive). The grid's spellings are refused by name.
#[test]
fn a_downfold_job_on_the_real_axis_is_the_spectral_module_to_the_bit() {
    let frequencies = [0.0, 0.4];
    let eta = 0.05;
    let mut document = screened_job(&json!({"bands": 8}), 8);
    document["cell"]["downfold"]["real_frequencies"] = json!(frequencies);
    document["cell"]["downfold"]["broadening_ha"] = json!(eta);
    let job = spec(&document);
    let without = screened_job(&json!({"bands": 8}), 8);
    let plan = |document: &Value| workflow::plan(&spec(document), u64::MAX).expect("a plan");
    assert_ne!(plan(&document).run_id, plan(&without).run_id);
    assert!(plan(&document).memory.required_bytes > plan(&without).memory.required_bytes);
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    let written = canonical
        .cell
        .as_ref()
        .and_then(|c| c.downfold.as_ref())
        .expect("the block");
    assert_eq!(written.frequency_bands, Some(8), "written back");
    assert_eq!(written.broadening_ha, Some(eta));

    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    assert!(reported.frequency.is_none() && reported.imaginary_axis.is_none());
    let axis = reported.real_axis.as_ref().expect("the real axis");
    assert_eq!(
        (axis.axis.as_str(), axis.broadening_ha),
        ("real", Some(eta))
    );

    let ctx = Ctx::new();
    let (states, wannier) = silicon_functions(&ctx);
    let direct = spectral::run(
        &ctx,
        &states,
        &wannier,
        &spectral::Controls {
            screening: crpa::Screening::Constrained,
            bands: 8,
            cutoff: 1.0,
            axis: Axis::Real { broadening: eta },
            frequencies: frequencies.to_vec(),
            velocities: Some(Velocities::Pseudopotential),
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 0,
                exchange: true,
            },
        },
    )
    .expect("U(ω + iη)");
    assert_spectral_is_direct(axis, &direct, "crpa_real");
    assert_eq!((axis.bands, axis.cutoff_ha), (8, 1.0));
    let j = reported.wannier;
    let last = axis.points.last().expect("a point");
    for i in 0..j {
        assert!(last.imaginary.density_ha[i * j + i] <= 1e-12, "{last:?}");
    }
    println!(
        "silicon cRPA U(ω + i·{eta}) at ω = 0, 0.4 Ha: {:.6} {:+.3e}i, {:.6} {:+.3e}i ({})",
        axis.points[0].interactions.density_ha[0],
        axis.points[0].imaginary.density_ha[0],
        last.interactions.density_ha[0],
        last.imaginary.density_ha[0],
        last.dielectric.treatment
    );
    assert_warning_codes(&result);

    for (change, field) in [
        (
            json!({"broadening_ha": null}),
            "cell.downfold.broadening_ha",
        ),
        (
            json!({"broadening_ha": -0.1}),
            "cell.downfold.broadening_ha",
        ),
        (
            json!({"real_frequencies": [0.4, 0.0]}),
            "cell.downfold.real_frequencies",
        ),
        (
            json!({"real_frequencies": [-0.1]}),
            "cell.downfold.real_frequencies",
        ),
        (
            json!({"real_frequencies": null, "broadening_ha": 0.05}),
            "cell.downfold.broadening_ha",
        ),
        (
            json!({"real_frequencies": null, "frequency_bands": 8}),
            "cell.downfold.frequency_bands",
        ),
    ] {
        let mut bad = document.clone();
        for (key, value) in change.as_object().expect("an object") {
            if value.is_null() {
                bad["cell"]["downfold"]
                    .as_object_mut()
                    .expect("the block")
                    .remove(key);
            } else {
                bad["cell"]["downfold"][key] = value.clone();
            }
        }
        let error = refused(&bad);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
    let mut bare = downfold_job(&json!({"interactions": "bare"}));
    bare["cell"]["downfold"]["real_frequencies"] = json!([0.1]);
    bare["cell"]["downfold"]["broadening_ha"] = json!(0.05);
    let error = refused(&bare);
    assert!(
        error.to_string().contains("cell.downfold.real_frequencies"),
        "{error}"
    );
    let document = workflow::capabilities_document().expect("capabilities");
    let section = &document["periodic"]["plane_wave"]["downfold"]["real_frequencies"];
    assert!(
        section["engine_call"]
            .as_str()
            .is_some_and(|s| s.contains("spectral::run(Axis::Real")),
        "{section}"
    );
}

/// The hydrogen chain's Bloch states and its one function, as the job
/// builds them on the smeared ground state.
fn chain_functions(ctx: &Ctx, mesh: [usize; 3]) -> (bloch::Bloch, mlwf::Wannier) {
    let chain = poscar::parse(ctx, CHAIN, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(6.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = qemicore_pw::occupations::Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(ctx, &chain, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        ctx,
        &ground,
        &bloch::Controls {
            mesh,
            bands: 4,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials = [Trial::gaussian([0.0; 3], 0, 0, 1.5)];
    let overlap = overlaps::run(ctx, &states, 0..1, &trials).expect("overlaps");
    let wannier = mlwf::run(ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    (states, wannier)
}

/// **A smeared metal in full RPA with frequencies is accepted**: the
/// engine's refusal of its static limit is recorded and warned, the static
/// model carries no interactions, and `U(iω)` is `spectral::run` on the
/// imaginary axis with the metal's Drude limit, to the bit. At `ω = 0` the
/// chain — a metal that conducts in one direction — is refused by name.
#[test]
fn a_full_rpa_metal_with_frequencies_goes_to_the_spectral_module() {
    let mut document = chain_job("rpa");
    document["cell"]["downfold"]["frequencies"] = json!([0.5, 1.0]);
    let result = workflow::execute(&Ctx::new(), &spec(&document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    let refusal = reported.static_refusal.as_deref().expect("the refusal");
    assert!(
        refusal.contains("the polarisation of a metal in the limit q → 0"),
        "{refusal}"
    );
    assert!(reported.interactions.is_none());
    assert!(reported.frequency.is_none());
    let codes: Vec<&str> = result.warnings.iter().map(|w| w.code.as_str()).collect();
    assert!(
        codes.contains(&"DOWNFOLD_METAL_STATIC_REFUSED"),
        "{codes:?}"
    );
    let axis = reported
        .imaginary_axis
        .as_ref()
        .expect("U(iω) of the metal");

    let ctx = Ctx::new();
    let (states, wannier) = chain_functions(&ctx, [4, 1, 1]);
    let direct = spectral::run(
        &ctx,
        &states,
        &wannier,
        &spectral::Controls {
            screening: crpa::Screening::Full,
            bands: 4,
            cutoff: 1.0,
            axis: Axis::Imaginary,
            frequencies: vec![0.5, 1.0],
            velocities: Some(Velocities::Pseudopotential),
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 0,
                exchange: true,
            },
        },
    )
    .expect("U(iω) of a metal");
    assert_spectral_is_direct(axis, &direct, "rpa_imaginary");
    let drude = axis.drude.as_ref().expect("the Drude limit");
    assert!(
        drude.states > 0 && drude.principal_ha2[2] > 0.0,
        "{drude:?}"
    );
    println!(
        "hydrogen chain, full RPA: U(i·0.5 Ha) = {:.6}, U(i·1 Ha) = {:.6}; Ω² = {:?} Ha²",
        axis.points[0].interactions.density_ha[0],
        axis.points[1].interactions.density_ha[0],
        drude.principal_ha2
    );
    assert_warning_codes(&result);

    // ω = 0: the Drude head screens completely only a metal conducting in
    // three directions; the chain is refused there, by the engine, by name.
    let error = match workflow::execute(&Ctx::new(), &spec(&chain_job("rpa"))) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error
            .to_string()
            .contains("a metal that conducts in fewer than three directions"),
        "{error}"
    );
}

/// Simple cubic hydrogen, one atom in a cell of 3 Bohr (1.5875316327 Å):
/// one partly filled band, a metal that conducts in three directions,
/// smeared by a Gaussian of 0.03 Ha.
const CUBIC: &str =
    "H\n1.0\n1.5875316327 0 0\n0 1.5875316327 0\n0 0 1.5875316327\nH\n1\nDirect\n0 0 0\n";

/// The cubic metal's one-band full-RPA model on a 3×3×3 mesh, at 6 Ha.
fn cubic_job(frequencies: Option<&[f64]>) -> Value {
    let mut document = json!({
        "mol": {"geom": CUBIC, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "downfold"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 6.0, "kmesh": {"divisions": [3, 3, 3]},
                           "allow_low_cutoff": true,
                           "occupations": {"kind": "gaussian", "width_ha": 0.03}},
            "wannier": {"mesh": [3, 3, 3], "bands": 4, "group": [0, 1],
                        "trials": [{"kind": "gaussian", "centre": [0.0, 0.0, 0.0], "l": 0,
                                    "m": 0, "width_bohr": 1.5}]},
            "downfold": {
                "interactions": "rpa",
                "shells": 0,
                "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                              "cutoff_step_ha": 0.25}
            }
        }
    });
    if let Some(frequencies) = frequencies {
        document["cell"]["downfold"]["frequencies"] = json!(frequencies);
    }
    document
}

/// The cubic metal's Bloch states and its one function, as the job builds
/// them on the smeared ground state.
fn cubic_functions(ctx: &Ctx) -> (bloch::Bloch, mlwf::Wannier) {
    let crystal = poscar::parse(ctx, CUBIC, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(6.0), [3, 3, 3]);
    settings.allow_low_cutoff = true;
    settings.occupations = qemicore_pw::occupations::Occupations::Gaussian { width: 0.03 };
    let ground = scf::run(ctx, &crystal, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        ctx,
        &ground,
        &bloch::Controls {
            mesh: [3, 3, 3],
            bands: 4,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials = [Trial::gaussian([0.0; 3], 0, 0, 1.5)];
    let overlap = overlaps::run(ctx, &states, 0..1, &trials).expect("overlaps");
    let wannier = mlwf::run(ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    (states, wannier)
}

/// The on-site controls of the cubic metal's job.
const CUBIC_INTERACTIONS: interactions::Controls = interactions::Controls {
    shells: 0,
    exchange: true,
};

/// **The static full RPA of a metal that conducts in three directions is
/// screened by its Thomas–Fermi limit, and is `crpa::run` to the bit**: the
/// `Q = 0` term screened completely and recorded as such — `D`, `D_eff`,
/// `k_TF = √(4π D_eff)`, the plasma eigenvalues, the shift `−ξ`, the cell
/// term `1/(D_eff Ω_sc)` — and the model's `screening.head` term states
/// that treatment with the larger of its cell term and spread.
#[test]
fn a_static_full_rpa_of_a_three_dimensional_metal_is_its_thomas_fermi_limit() {
    let result = workflow::execute(&Ctx::new(), &spec(&cubic_job(None))).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    assert!(reported.static_refusal.is_none());

    let ctx = Ctx::new();
    let (states, wannier) = cubic_functions(&ctx);
    // A metal: the band is partly filled at the mesh points.
    assert!((0..states.kpoints()).any(|k| {
        let f = states.occupations(k)[0];
        f > 1e-3 && f < 1.0 - 1e-3
    }));
    let screened = crpa::run(
        &ctx,
        &states,
        &wannier,
        &crpa::Controls {
            screening: crpa::Screening::Full,
            bands: 4,
            cutoff: 1.0,
            band_step: 1,
            cutoff_step: 0.25,
            elements: Elements::Automatic,
            interactions: CUBIC_INTERACTIONS,
        },
    )
    .expect("the static screen of a three-dimensional metal");
    let coulomb = reported.interactions.as_ref().expect("interactions");
    assert_eq!(coulomb.kind, "rpa_static");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&coulomb.density_ha),
        bits(&screened.interactions.density)
    );
    assert_eq!(
        bits(&coulomb.exchange_ha),
        bits(&screened.interactions.exchange)
    );
    let record = coulomb.screening.as_ref().expect("the record");
    assert_eq!(record.q0_treatment.as_deref(), Some("thomas_fermi"));
    assert!(record.long_wavelength.is_none());
    assert_eq!(record.head_excess_ha, Some(0.0));
    let expected = screened
        .interactions
        .screening
        .as_ref()
        .and_then(|s| s.thomas_fermi.as_ref())
        .expect("the crate's Thomas–Fermi limit");
    let metal = record
        .thomas_fermi
        .as_ref()
        .expect("the Thomas–Fermi record");
    assert_eq!(metal.velocities, "pseudopotential");
    assert_eq!(
        metal.plasma_principal_ha2.map(f64::to_bits),
        expected.plasma_principal.map(f64::to_bits)
    );
    assert_eq!(metal.states, expected.states);
    assert_eq!(
        (
            metal.density_of_states.to_bits(),
            metal.effective_density_of_states.to_bits(),
            metal.wavevector_per_bohr.to_bits(),
            metal.shift_ha.to_bits(),
            metal.cell_term_ha.to_bits(),
        ),
        (
            expected.density_of_states.to_bits(),
            expected.effective_density_of_states.to_bits(),
            expected.wavevector.to_bits(),
            expected.shift.to_bits(),
            expected.cell_term.to_bits(),
        )
    );
    assert_eq!(
        metal.spread_ha.map(f64::to_bits),
        expected.spread.map(f64::to_bits)
    );
    // The identities of the limit: three directions of conduction,
    // k_TF² = 4π D_eff, the shift cancels the bare Madelung term, and the
    // cell term is 1/(D_eff Ω_sc) with Ω_sc = 27 cells of 27 Bohr³.
    assert!(metal.plasma_principal_ha2.iter().all(|&p| p > 0.0));
    assert!(metal.states > 0);
    let pi4 = 4.0 * std::f64::consts::PI;
    assert!(
        (metal.wavevector_per_bohr.powi(2) - pi4 * metal.effective_density_of_states).abs()
            <= 1e-12 * metal.wavevector_per_bohr.powi(2)
    );
    assert!(
        (metal.shift_ha + coulomb.madelung_ha).abs() <= 1e-10 * coulomb.madelung_ha.abs(),
        "shift {} against ξ {}",
        metal.shift_ha,
        coulomb.madelung_ha
    );
    let supercell = 27.0 * 27.0;
    assert!(
        (metal.cell_term_ha * metal.effective_density_of_states * supercell - 1.0).abs() < 1e-8
    );
    // Screened below bare, on site.
    assert!(coulomb.density_ha[0] < record.bare_onsite_ha[0]);
    // The model's term names the treatment and takes the larger number.
    let head = reported
        .errors
        .iter()
        .find(|e| e.name == "screening.head")
        .expect("the term");
    let larger = metal
        .spread_ha
        .map_or(metal.cell_term_ha, |s| s.abs().max(metal.cell_term_ha));
    assert_eq!(head.value.map(f64::to_bits), Some(larger.to_bits()));
    assert_eq!(head.basis, "heuristic");
    assert!(
        head.detail.contains("Thomas–Fermi") && !head.detail.contains("not screened"),
        "{}",
        head.detail
    );
    assert_warning_codes(&result);
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    assert!(
        report.contains("screened completely by its static"),
        "{report}"
    );
    assert!(!report.contains("left unscreened"), "{report}");
    println!(
        "cubic hydrogen, static full RPA: U = {:.6} Ha (bare {:.6}); k_TF = {:.4} Bohr⁻¹, cell term {:.3e} Ha",
        coulomb.density_ha[0],
        record.bare_onsite_ha[0],
        metal.wavevector_per_bohr,
        metal.cell_term_ha
    );
}

/// **The regression: a three-dimensional metal in full RPA with frequencies
/// keeps its static model and goes to the spectral module.** The static
/// screen is the Thomas–Fermi limit, so nothing is refused statically; the
/// frequency module refuses `ω > 0` of the metal by a message beginning with
/// `crpa::METAL_LIMIT`, and the job computes the grid by `spectral::run` on
/// the imaginary axis with the Drude limit, to the bit.
#[test]
fn a_three_dimensional_metal_with_frequencies_goes_to_the_spectral_module() {
    let frequencies = [0.5, 1.0];
    let result =
        workflow::execute(&Ctx::new(), &spec(&cubic_job(Some(&frequencies)))).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .expect("the model");
    assert!(reported.static_refusal.is_none());
    assert!(reported.frequency.is_none());
    let record = reported
        .interactions
        .as_ref()
        .and_then(|c| c.screening.as_ref())
        .expect("the static model's record");
    assert_eq!(record.q0_treatment.as_deref(), Some("thomas_fermi"));
    let axis = reported
        .imaginary_axis
        .as_ref()
        .expect("U(iω) of the metal");

    let ctx = Ctx::new();
    let (states, wannier) = cubic_functions(&ctx);
    let refusal = frequency::run(
        &ctx,
        &states,
        &wannier,
        &frequency::Controls {
            screening: crpa::Screening::Full,
            bands: 4,
            cutoff: 1.0,
            frequencies: frequencies.to_vec(),
            elements: Elements::Automatic,
            interactions: CUBIC_INTERACTIONS,
        },
    )
    .expect_err("the frequency module screens a metal at ω = 0 only");
    assert!(
        matches!(&refusal, QError::Unsupported { what, .. } if what.starts_with(crpa::METAL_LIMIT)),
        "{refusal}"
    );
    let direct = spectral::run(
        &ctx,
        &states,
        &wannier,
        &spectral::Controls {
            screening: crpa::Screening::Full,
            bands: 4,
            cutoff: 1.0,
            axis: Axis::Imaginary,
            frequencies: frequencies.to_vec(),
            velocities: Some(Velocities::Pseudopotential),
            elements: Elements::Automatic,
            interactions: CUBIC_INTERACTIONS,
        },
    )
    .expect("U(iω) of a metal");
    assert_spectral_is_direct(axis, &direct, "rpa_imaginary");
    let drude = axis.drude.as_ref().expect("the Drude limit");
    assert!(drude.principal_ha2.iter().all(|&p| p > 0.0), "{drude:?}");
    assert_warning_codes(&result);
}

/// The nearest-neighbour hopping of a one-orbital model, `t = −H(R)`
/// averaged over the nearest vectors, as the job reads it.
fn nearest_hopping(model: &TightBinding) -> f64 {
    let length = |r: &[i32; 3]| {
        let mut x = [0.0_f64; 3];
        for (a, &n) in r.iter().enumerate() {
            for (c, value) in x.iter_mut().enumerate() {
                *value += f64::from(n) * model.lattice[a][c];
            }
        }
        (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
    };
    let nearest = model
        .vectors
        .iter()
        .filter(|r| **r != [0, 0, 0])
        .map(length)
        .fold(f64::INFINITY, f64::min);
    let values: Vec<f64> = model
        .vectors
        .iter()
        .zip(&model.hoppings)
        .filter(|(r, _)| **r != [0, 0, 0] && length(r) <= nearest * (1.0 + 1e-9))
        .map(|(_, h)| h[0][0])
        .collect();
    -(values.iter().fold(0.0, |s, h| s + h) / values.len() as f64)
}

/// The chain's one-band cRPA model with its mesh-convergence term and the
/// downfolding term of `budget`.
fn chain_budget_job(budget: &Value) -> Value {
    let mut document = chain_job("crpa");
    let block = document["cell"]["downfold"]
        .as_object_mut()
        .expect("the block");
    block.remove("frequencies");
    block.insert("coarser_mesh".into(), json!([2, 1, 1]));
    block.insert("export".into(), json!(["json"]));
    document["cell"]["budget"] = json!({"downfolding": budget});
    document
}

/// The parameters the job builds from its reported error terms.
fn reported_parameters(
    reported: &qemicore::common::schema::cell::DownfoldResult,
    hopping: downfolding::Parameter,
) -> Vec<downfolding::Uncertain> {
    let value = |name: &str| {
        reported
            .errors
            .iter()
            .find(|e| e.name == name)
            .and_then(|e| e.value)
    };
    let delta_u = [
        "screening.bands",
        "screening.cutoff",
        "screening.head",
        "interaction.mesh_convergence",
    ]
    .iter()
    .map(|name| value(name).expect("a number"))
    .fold(0.0, |s, v| s + v);
    let delta_t = ["hubbard.dropped_hopping.max", "hamiltonian.boundary"]
        .iter()
        .map(|name| value(name).expect("a number"))
        .fold(0.0_f64, f64::max);
    vec![
        downfolding::Uncertain {
            parameter: hopping,
            name: "t".into(),
            uncertainty: delta_t,
            source: String::new(),
            step: None,
        },
        downfolding::Uncertain {
            parameter: downfolding::Parameter::OnSite,
            name: "U".into(),
            uncertainty: delta_u,
            source: String::new(),
            step: None,
        },
    ]
}

/// **The downfolding term of a one-band downfold job is the library's, to
/// the bit**, by both solvers: the hydrogen chain's cRPA model, `δU` the
/// linear sum of its screening and mesh-convergence terms, `δt` the larger
/// of its dropped hopping and boundary terms, `t` from its exported `H(R)`;
/// exact diagonalisation of a periodic four-site chain at half filling, and
/// DMFT on the Bethe lattice with three bath sites. The term is in
/// `unc.terms`, and a job without the block has neither.
#[test]
fn the_downfolding_term_of_a_one_band_job_is_the_library_term() {
    let budget = json!({"solver": "ed", "lattice": "chain", "lx": 4, "boundary": "periodic",
                        "filling": [2, 2]});
    let (result, exports) =
        workflow::execute_with_exports(&Ctx::new(), &spec(&chain_budget_job(&budget)))
            .expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.downfold.as_ref().expect("the model");
    let model = TightBinding::from_json(exports.model_json.as_ref().expect("the model's JSON"))
        .expect("the model reads back");
    let t = nearest_hopping(&model);
    let u = reported.interactions.as_ref().expect("U").density_ha[0];
    let cluster = Cluster::chain(4, t, u, Boundary::Periodic).expect("the cluster");
    let bonds = (0..cluster.bonds.len()).collect();
    let direct = downfolding::run(
        &Ctx::new(),
        &downfolding::Model::Cluster {
            cluster,
            filling: Filling { up: 2, down: 2 },
        },
        &reported_parameters(reported, downfolding::Parameter::Hopping { bonds }),
        qemicore::common::schema::error_term::Combination::Linear,
    )
    .expect("the library term");
    let record = block
        .budget
        .as_ref()
        .and_then(|b| b.downfolding.as_ref())
        .expect("the term");
    assert_eq!(record.hopping_ha.to_bits(), t.to_bits());
    assert_eq!(record.u_ha.to_bits(), u.to_bits());
    assert_eq!(record.term_ha.to_bits(), direct.term.plus.to_bits());
    assert_eq!(
        record.energy_per_site_ha.to_bits(),
        direct.energy_per_site.to_bits()
    );
    for (got, expected) in record.sensitivities.iter().zip(&direct.sensitivities) {
        assert_eq!(got.derivative.to_bits(), expected.derivative.to_bits());
        assert_eq!(got.contribution.to_bits(), expected.contribution.to_bits());
    }
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| term.kind == direct.term.kind)
        .expect("the term in the budget");
    // The term itself to the bit; its source names where δU and δt came
    // from, which the direct call here leaves blank.
    assert_eq!(
        (term.minus.to_bits(), term.plus.to_bits(), term.basis),
        (
            direct.term.minus.to_bits(),
            direct.term.plus.to_bits(),
            direct.term.basis
        )
    );
    let source = term.source.as_deref().expect("the source");
    assert!(
        source.contains("screening.bands = ")
            && source.contains("interaction.mesh_convergence = ")
            && source.contains("max(hubbard.dropped_hopping.max = "),
        "{source}"
    );
    println!(
        "hydrogen chain: t = {t:.6}, U = {u:.6} Ha; δt = {:.3e}, δU = {:.3e} Ha; ED term {:.3e} Ha/site",
        record.hopping_uncertainty_ha, record.u_uncertainty_ha, record.term_ha
    );

    let budget = json!({"solver": "dmft_bethe", "bath_sites": 3});
    let (result, _) =
        workflow::execute_with_exports(&Ctx::new(), &spec(&chain_budget_job(&budget)))
            .expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.downfold.as_ref().expect("the model");
    let direct = downfolding::run(
        &Ctx::new(),
        &downfolding::Model::Bethe {
            half_bandwidth: 2.0 * t.abs(),
            settings: dmft::Settings {
                bath_sites: 3,
                ..dmft::Settings::new(u, 0.5 * u)
            },
        },
        &reported_parameters(
            reported,
            downfolding::Parameter::Hopping { bonds: Vec::new() },
        ),
        qemicore::common::schema::error_term::Combination::Linear,
    )
    .expect("the library term");
    let record = block
        .budget
        .as_ref()
        .and_then(|b| b.downfolding.as_ref())
        .expect("the term");
    assert_eq!(record.term_ha.to_bits(), direct.term.plus.to_bits());
    assert_eq!(record.warnings, direct.warnings);
    let codes: Vec<&str> = result.warnings.iter().map(|w| w.code.as_str()).collect();
    if !direct.warnings.is_empty() {
        assert!(codes.contains(&"DOWNFOLDING_TERM_WARNING"), "{codes:?}");
    }
    println!(
        "hydrogen chain, DMFT on the Bethe lattice: term {:.3e} Ha/site",
        record.term_ha
    );
}

/// **A multi-orbital model has no downfolding number**: silicon's four
/// bond functions have `U′` and `J`, and the term is named in `unc.omitted`
/// quoting the library's refusal.
#[test]
fn a_multi_orbital_model_names_the_downfolding_term_with_the_refusal() {
    let mut document = downfold_job(&json!({"interactions": "bare", "shells": 0}));
    document["cell"]["budget"] = json!({"downfolding": {"solver": "dmft_bethe"}});
    let result = workflow::execute(&Ctx::new(), &spec(&document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let omitted = result
        .unc
        .omitted
        .iter()
        .find(|o| o.starts_with("downfolding error: no number"))
        .expect("the omission");
    assert!(
        omitted.contains("4 Wannier functions") && omitted.contains("U′"),
        "{omitted}"
    );
    assert!(
        omitted.contains("multi-orbital model needs a multi-orbital solver"),
        "{omitted}"
    );
    assert!(
        result
            .plane_wave
            .as_ref()
            .and_then(|b| b.budget.as_ref())
            .is_some_and(|b| b.downfolding.is_none())
    );
}

/// A mean as the job takes it: summed in order, divided by the count.
fn mean(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |s, v| s + v) / values.len() as f64
}

/// **The downfolding term of a multi-orbital model is the Kanamori
/// cluster's, to the bit, and silicon's filled shell is a closed form.**
/// Silicon's four bond functions with their eight electrons, one cell: `U`,
/// `U′` and `J` the means of the model's elements, the levels and bonds its
/// `H(0)`, `δU = δU′ = δJ` the mesh-convergence term from a Γ-only coarser
/// mesh, `δt` as for one band. The term is `run_kanamori` on the cluster
/// built here from the exported `H(R)`; the shell has one state, so its
/// energy is `2Σε + 4U + 24U′ − 12J` whatever the hoppings: the exact
/// Hellmann–Feynman derivatives are 4, 24 and −12 and the term is
/// `4δU + 24δU′ + 12δJ` within the solver's stated errors. With `ed` or
/// `dmft_bethe` the same model is named in `unc.omitted` quoting the
/// library's refusal.
#[test]
fn a_multi_orbital_model_goes_to_the_kanamori_cluster() {
    let mut document = downfold_job(&json!({
        "interactions": "bare",
        "shells": 0,
        "coarser_mesh": [1, 1, 1],
        "export": ["json"]
    }));
    document["cell"]["budget"] = json!({"downfolding": {"solver": "kanamori", "filling": [4, 4]}});
    let (result, exports) =
        workflow::execute_with_exports(&Ctx::new(), &spec(&document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.downfold.as_ref().expect("the model");
    let record = block
        .budget
        .as_ref()
        .and_then(|b| b.downfolding.as_ref())
        .unwrap_or_else(|| panic!("the term; omitted: {:?}", result.unc.omitted));
    let shell = record.kanamori.as_ref().expect("the Kanamori record");
    assert_eq!((shell.cells, shell.orbitals), (1, 4));
    assert_eq!(shell.form, "full");
    assert_eq!(shell.filling, [4, 4]);

    // The means of the reported elements.
    let coulomb = reported.interactions.as_ref().expect("interactions");
    let n = 4;
    let diagonal: Vec<f64> = (0..n).map(|i| coulomb.density_ha[i * n + i]).collect();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
        .collect();
    let off: Vec<f64> = pairs
        .iter()
        .map(|&(i, j)| coulomb.density_ha[i * n + j])
        .collect();
    let swaps: Vec<f64> = pairs
        .iter()
        .map(|&(i, j)| coulomb.exchange_ha[i * n + j])
        .collect();
    let (u, u_prime, j) = (mean(&diagonal), mean(&off), mean(&swaps));
    assert_eq!(record.u_ha.to_bits(), u.to_bits());
    assert_eq!(shell.u_prime_ha.to_bits(), u_prime.to_bits());
    assert_eq!(shell.j_ha.to_bits(), j.to_bits());
    // Four equivalent bond functions: every element sits at its mean.
    assert!(
        shell.element_spread_ha < 1e-3 * u,
        "{}",
        shell.element_spread_ha
    );
    assert!(u > u_prime && u_prime > j && j > 0.0);

    // The cluster from the exported H(R), and the uncertainties by name.
    let model = TightBinding::from_json(exports.model_json.as_ref().expect("the model's JSON"))
        .expect("the model reads back");
    let origin = model.position([0, 0, 0]).expect("R = 0");
    let levels: Vec<f64> = (0..n).map(|a| model.hopping(origin, a, a).re).collect();
    let mut bonds = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            bonds.push(Bond {
                i: a,
                j: b,
                t: -model.hopping(origin, a, b).re,
            });
        }
    }
    let value = |name: &str| {
        reported
            .errors
            .iter()
            .find(|e| e.name == name)
            .and_then(|e| e.value)
            .expect("a number")
    };
    let delta = value("interaction.mesh_convergence");
    let delta_t = value("hubbard.dropped_hopping.max").max(value("hamiltonian.boundary"));
    assert_eq!(record.u_uncertainty_ha.to_bits(), delta.to_bits());
    assert_eq!(shell.u_prime_uncertainty_ha.to_bits(), delta.to_bits());
    assert_eq!(shell.j_uncertainty_ha.to_bits(), delta.to_bits());
    assert_eq!(record.hopping_uncertainty_ha.to_bits(), delta_t.to_bits());
    let cluster = kanamori::Model {
        sites: 1,
        orbitals: n,
        levels: levels.clone(),
        bonds: bonds.clone(),
        u,
        u_prime,
        j,
        form: kanamori::Form::Full,
    };
    let uncertain = |parameter, name: &str, uncertainty| downfolding::Uncertain {
        parameter,
        name: name.into(),
        uncertainty,
        source: String::new(),
        step: None,
    };
    let direct = downfolding::run_kanamori(
        &Ctx::new(),
        &cluster,
        Filling { up: 4, down: 4 },
        &[
            uncertain(
                downfolding::Parameter::Hopping {
                    bonds: (0..bonds.len()).collect(),
                },
                "t",
                delta_t,
            ),
            uncertain(downfolding::Parameter::OnSite, "U", delta),
            uncertain(downfolding::Parameter::InterOrbital, "U′", delta),
            uncertain(downfolding::Parameter::Exchange, "J", delta),
        ],
        qemicore::common::schema::error_term::Combination::Linear,
    )
    .expect("the library term");
    assert_eq!(record.term_ha.to_bits(), direct.term.plus.to_bits());
    assert_eq!(
        record.energy_per_site_ha.to_bits(),
        direct.energy_per_site.to_bits()
    );
    assert_eq!(record.sensitivities.len(), 4);
    for (got, expected) in record.sensitivities.iter().zip(&direct.sensitivities) {
        assert_eq!(got.name, expected.name);
        assert_eq!(got.derivative.to_bits(), expected.derivative.to_bits());
        assert_eq!(got.contribution.to_bits(), expected.contribution.to_bits());
    }
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| term.kind == direct.term.kind)
        .expect("the term in the budget");
    assert_eq!(term.plus.to_bits(), direct.term.plus.to_bits());

    // The closed form of the filled shell, independent of the solver.
    let energy = 2.0 * levels.iter().fold(0.0, |s, e| s + e) + 4.0 * u + 24.0 * u_prime - 12.0 * j;
    assert!(
        (record.energy_per_site_ha - energy).abs() < 1e-9,
        "{} against {energy}",
        record.energy_per_site_ha
    );
    let mut stated = 0.0;
    for (sensitivity, exact) in record.sensitivities[1..].iter().zip([4.0, 24.0, -12.0]) {
        let hf = sensitivity.hellmann_feynman.expect("the exact derivative");
        assert!((hf - exact).abs() < 1e-9, "{}: {hf}", sensitivity.name);
        assert!(
            (sensitivity.derivative - exact).abs() <= sensitivity.derivative_error + 1e-9,
            "{}: {}",
            sensitivity.name,
            sensitivity.derivative
        );
        stated += 2.0 * sensitivity.derivative_error * delta
            + 0.5 * sensitivity.curvature.abs() * delta * delta;
    }
    let hopping = &record.sensitivities[0];
    assert!(hopping.hellmann_feynman.expect("exact").abs() < 1e-9);
    let closed = 4.0 * delta + 24.0 * delta + 12.0 * delta;
    assert!(
        (record.term_ha - closed).abs() <= stated + hopping.contribution + 1e-9,
        "term {} against 4δU + 24δU′ + 12δJ = {closed}",
        record.term_ha
    );
    println!(
        "silicon, one-cell Kanamori shell: U = {u:.6}, U′ = {u_prime:.6}, J = {j:.6} Ha; δ = {delta:.3e} Ha; term {:.3e} Ha/cell (40δ = {closed:.3e})",
        record.term_ha
    );
}

/// The hydrogen chain of [`CHAIN`] with fifteen Bohr of height along the
/// third vector, so that its Wannier density stays inside a quarter of it.
const TALL_CHAIN: &str = "H\n1.0\n1.852 0 0\n0 4.7626 0\n0 0 7.9377\nH\n1\nDirect\n0 0 0\n";

fn slab_job(downfold: &Value) -> Value {
    json!({
        "mol": {"geom": TALL_CHAIN, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "downfold"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 6.0, "kmesh": {"divisions": [8, 1, 1]},
                           "allow_low_cutoff": true,
                           "occupations": {"kind": "gaussian", "width_ha": 0.02}},
            "wannier": {"mesh": [4, 1, 1], "bands": 4, "group": [0, 1],
                        "trials": [{"kind": "gaussian", "centre": [0.0, 0.0, 0.0], "l": 0,
                                    "m": 0, "width_bohr": 1.5}]},
            "downfold": downfold
        }
    })
}

/// **`cell.downfold.coulomb = "slab"` is `interactions::run_with` with
/// [`interactions::Coulomb::Slab`], to the bit**, and the result records the
/// interaction and the confinement of the densities. The slab interaction
/// reads the static elements only: resolution refuses it with frequencies,
/// without interactions, and on a mesh across the vacuum, and refuses a name
/// it does not know.
#[test]
fn a_slab_downfold_job_is_the_truncated_interaction_to_the_bit() {
    let job = spec(&slab_job(
        &json!({"interactions": "bare", "shells": 1, "coulomb": "slab"}),
    ));
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.downfold.as_ref())
        .and_then(|d| d.interactions.as_ref())
        .expect("the interactions");

    let ctx = Ctx::new();
    let chain = poscar::parse(&ctx, TALL_CHAIN, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(6.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = qemicore_pw::occupations::Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).expect("the ground state");
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [4, 1, 1],
            bands: 4,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let trials = [Trial::gaussian([0.0; 3], 0, 0, 1.5)];
    let overlap = overlaps::run(&ctx, &states, 0..1, &trials).expect("overlaps");
    let wannier = mlwf::run(&ctx, &states, &overlap, &mlwf::Controls::default()).expect("MLWF");
    let controls = interactions::Controls {
        shells: 1,
        ..interactions::Controls::default()
    };
    let direct = interactions::run_with(
        &ctx,
        &states,
        &wannier,
        &controls,
        interactions::Coulomb::Slab,
    )
    .expect("the slab interactions");
    let periodic = interactions::run(&ctx, &states, &wannier, &controls).expect("periodic");

    assert_eq!(reported.coulomb.as_deref(), Some("slab"));
    let confinement = reported.confinement.expect("the confinement");
    assert_eq!(
        confinement.to_bits(),
        direct.confinement.expect("measured").to_bits()
    );
    assert!(confinement <= interactions::SLAB_LEAK, "{confinement}");
    assert_eq!(reported.madelung_ha.to_bits(), direct.madelung.to_bits());
    for (got, expected) in reported.density_ha.iter().zip(&direct.density) {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    for (got, expected) in reported
        .density_finite_size_ha
        .iter()
        .zip(&direct.density_finite_size)
    {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    assert_eq!(reported.intersite.len(), direct.intersite.len());
    for (got, expected) in reported.intersite.iter().zip(&direct.intersite) {
        assert_eq!(got.vector, expected.vector);
        for (a, b) in got.values_ha.iter().zip(&expected.values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    // The truncation removes the images across the vacuum, which the
    // periodic interaction adds.
    assert_ne!(
        reported.density_ha[0].to_bits(),
        periodic.density[0].to_bits()
    );
    println!(
        "tall chain: U slab {:.6} Ha, periodic {:.6} Ha; confinement {confinement:.2e}",
        reported.density_ha[0], periodic.density[0]
    );

    let mut wrong = Vec::new();
    for (downfold, mesh, names) in [
        (
            json!({"interactions": "bare", "coulomb": "wire"}),
            [4, 1, 1],
            "one of periodic, slab",
        ),
        (
            json!({"interactions": "none", "coulomb": "slab"}),
            [4, 1, 1],
            "interactions = \"none\"",
        ),
        (
            json!({"interactions": "crpa", "coulomb": "slab", "frequencies": [0.0, 1.0],
                   "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                                 "cutoff_step_ha": 0.25}}),
            [4, 1, 1],
            "frequencies and real_frequencies use the periodic interaction",
        ),
        (
            json!({"interactions": "bare", "coulomb": "slab"}),
            [4, 1, 2],
            "one division along the third",
        ),
    ] {
        let mut document = slab_job(&downfold);
        document["cell"]["wannier"]["mesh"] = json!(mesh);
        let error = refused(&document);
        let text = error.to_string();
        if !text.contains("cell.downfold.coulomb") || !text.contains(names) {
            wrong.push(format!("{names:?}: {text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
