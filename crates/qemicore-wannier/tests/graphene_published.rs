//! The measured cRPA interaction of graphene against the published one:
//! Wehling, Şaşıoğlu, Friedrich, Lichtenstein, Katsnelson and Blügel,
//! Phys. Rev. Lett. 106, 236805 (2011), and its supplementary information.
//!
//! Nothing is computed here: the table in `tests/data/graphene-crpa/` was
//! measured once by `examples/graphene_crpa.rs` in release (about 44 minutes
//! on fourteen threads), and this test reads it back, checks it against the
//! hash in its manifest, and compares it with the published numbers, which
//! were transcribed from the paper and supplement
//! (page and table given beside each constant).
//!
//! # What agrees and what does not (measured)
//!
//! "Reproduced" here means within [`TOLERANCE`] = 5 %: the paper's own
//! sensitivity to the Wannier construction, 2–3 % (supplement, section I),
//! plus 2 % for what this table leaves unconverged (orbital cutoff 0.4 %,
//! bands 0.6 %, dielectric cutoff 0.1 %, mesh about 1 %, each measured
//! below). The tolerance was fixed before the comparison and is not
//! widened to rescue a number.
//!
//! - At the supplement's own settings (10 × 10 mesh, sheets 10.6 Å apart,
//!   maximally localised functions with a ±2 eV frozen window): bare `U00`
//!   and `U01` and screened `U01` are within 5 %, and the screening of `U01`
//!   (bare minus cRPA) agrees to 0.1 eV — but the screened on-site `U00` is
//!   9.69 eV against 8.7, 11 % high. Of that 1.0 eV, 0.46 eV is already in
//!   the bare value and 0.5 eV is on-site screening this calculation does
//!   not produce. Bands (to 126 eV) and the dielectric cutoff (to 10 Ha) are
//!   converged to 0.03 eV on a 4 × 4 mesh and are not the cause.
//! - Extrapolated to isolated sheets (`U(h) = U∞ + b/h`, the supplement's
//!   ansatz, here through 10.6 and 15.9 Å) and to a dense mesh (`1/N²`
//!   through 8 and 10): bare `U00`–`U03` (17.21, 8.82, 5.56, 4.85 eV) and
//!   screened `U02`, `U03` (4.14, 3.77) are within 5 % of the supplement's
//!   Table II; the screened `U01` is 5.78 eV against 5.48, 5.5 % high, just
//!   outside; the screened `U00` is 10.24 eV against 9.283, 10 % high.
//!
//! **The published cRPA `U00` is therefore not reproduced, and `U01` only
//! marginally misses**; the assertions below pin that pattern so that a
//! change in it is noticed.
//!
//! # With the slab-truncated interaction (second round)
//!
//! Twelve more runs use the interaction truncated at half the cell height
//! (`coulomb = "slab"`), which gives the isolated sheet directly, at 10.6 Å,
//! on meshes up to the paper's 16 × 16:
//!
//! - Maximally localised functions (the supplement's ±2 eV frozen window),
//!   16 × 16 corrected for cutoff (8 × 8, 20 → 37 Ha), mesh (10 → 16) and
//!   bands: bare `U00`–`U03` within 0.4–3.6 % of Table II, screened `U01`
//!   within 0.2 %, `U03` −4.9 %, but **screened `U00` 9.85 eV against
//!   9.283, +6.1 %** (from +10.3 %), and `U02` −6.4 %. Of the 0.39 eV the
//!   estimate fell, 0.30 eV is the height extrapolation, which on 8 × 8
//!   overshoots the truncated result by about 0.3 eV for every element, and
//!   0.10 eV the denser mesh. The bare on-site value now agrees; what
//!   remains is 0.5 eV of on-site screening.
//! - The two bands of largest `p_z` weight (π, π*) at every k, whose cRPA
//!   removes exactly the π → π* transitions: screened `U00` within 1.1 %,
//!   but bare `U00` −5.8 % and the functions spread more on every denser
//!   mesh — not a converged construction.
//! - Six constructions on 8 × 8 spread the screened `U00` over 5.6 %, the
//!   bare one over 11 %: the unstated window is a larger uncertainty here
//!   than the supplement's 2–3 %.

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "a table read back: exact recorded values, fixed small indices"
)]

use std::path::{Path, PathBuf};

use serde_json::Value;

/// Relative deviation within which a published number counts as reproduced
/// (see the module docs for where 5 % comes from).
const TOLERANCE: f64 = 0.05;

/// Supplementary information, p. 2, Table II: freestanding graphene, the
/// supercell height extrapolated to infinity, projection Wannier functions
/// on a 16 × 16 × 1 mesh. `(U00, U01, U02, U03)` in eV.
const TABLE_II_BARE: [f64; 4] = [17.048, 8.494, 5.38, 4.73];
/// The same table, cRPA column.
const TABLE_II_CRPA: [f64; 4] = [9.283, 5.48, 4.08, 3.59];
/// Fit uncertainties of Table II's cRPA column (±), eV.
const TABLE_II_CRPA_FIT: [f64; 4] = [0.007, 0.02, 0.08, 0.03];

/// Supplementary information, p. 1, Table I, row "10 × 10 × 1 MLWF"
/// (sheets 10.6 Å apart, ±2 eV disentanglement window): bare `U00`, `U01`,
/// cRPA `U00`, `U01`, in eV, printed to 0.1 eV.
const TABLE_I_MLWF_10: [f64; 4] = [16.9, 8.7, 8.7, 5.0];
/// Row "10 × 10 × 1 PWF" of the same table.
const TABLE_I_PWF_10: [f64; 4] = [17.3, 8.6, 8.8, 4.9];

/// The paper, p. 236805-2, Table I, graphene: bare and cRPA
/// `(U00, U01, U02, U03)`, eV — Table II rounded.
const PRL_TABLE_I_BARE: [f64; 4] = [17.0, 8.5, 5.4, 4.7];
const PRL_TABLE_I_CRPA: [f64; 4] = [9.3, 5.5, 4.1, 3.6];

/// The paper's lattice constant, Å (p. 236805-2).
const A0: f64 = 2.47;

const SHELLS: [&str; 4] = ["u00", "u01", "u02", "u03"];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/graphene-crpa")
        .join(name)
}

fn table() -> Value {
    serde_json::from_slice(&std::fs::read(data("measured.json")).unwrap()).unwrap()
}

fn run<'a>(table: &'a Value, label: &str) -> &'a Value {
    table["runs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["label"] == label)
        .unwrap_or_else(|| panic!("no run {label}"))
}

fn u(run: &Value, kind: &str, shell: usize) -> f64 {
    run[kind][SHELLS[shell]].as_f64().unwrap()
}

fn deviation(ours: f64, published: f64) -> f64 {
    ours / published - 1.0
}

/// The best estimate of the isolated-sheet, dense-mesh value of one element
/// from the table, with the corrections it is built from:
/// `(estimate, cutoff, height, bands, mesh)`.
fn estimate(t: &Value, kind: &str, shell: usize) -> (f64, f64, f64, f64, f64) {
    let main = run(t, "h10.6-n10-mlwf");
    // Orbital cutoff 20 → 37 Ha (the PseudoDojo low hint), on a 4 × 4 mesh.
    let cutoff = u(run(t, "cutoff-37"), kind, shell) - u(run(t, "cutoff-20"), kind, shell);
    // U(h) = U∞ + b/h through h₁ = 10.6 and h₂ = 15.9 Å on an 8 × 8 mesh:
    // U∞ − U(h₁) = (U(h₂) − U(h₁)) h₂/(h₂ − h₁).
    let (h1, h2) = (10.6, 15.9);
    let low = run(t, "h10.6-n8");
    let high = run(t, "h15.9-n8");
    assert_eq!(low["height_angstrom"].as_f64(), Some(h1));
    assert_eq!(high["height_angstrom"].as_f64(), Some(h2));
    let height = (u(high, kind, shell) - u(low, kind, shell)) * h2 / (h2 - h1);
    // Band tail, U = U∞ + c/N_b through the last two rungs of the main run;
    // only the on-site element carries a band sequence.
    let bands = if kind == "crpa" && shell == 0 {
        let seq = main["band_sequence_u00"].as_array().unwrap();
        let (n1, u1) = (seq[1][0].as_f64().unwrap(), seq[1][1].as_f64().unwrap());
        let (n2, u2) = (seq[2][0].as_f64().unwrap(), seq[2][1].as_f64().unwrap());
        (u2 - u1) * (1.0 / n2) / (1.0 / n1 - 1.0 / n2)
    } else {
        0.0
    };
    // Mesh, U = U∞ + c/N² through 8 and 10. The two runs also differ in
    // bands (64, 80) and dielectric cutoff (6, 8 Ha), which for the screened
    // U00 accounts for about 0.03 eV of the 0.05 eV difference.
    let mesh =
        (u(main, kind, shell) - u(low, kind, shell)) * (1.0 / 100.0) / (1.0 / 64.0 - 1.0 / 100.0);
    let value = u(main, kind, shell) + cutoff + height + bands + mesh;
    (value, cutoff, height, bands, mesh)
}

#[test]
fn the_measured_table_matches_its_manifest_hash() {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(data("manifest.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    let bytes = std::fs::read(data(files[0]["path"].as_str().unwrap())).unwrap();
    assert_eq!(
        blake3::hash(&bytes).to_hex().as_str(),
        files[0]["blake3"].as_str().unwrap()
    );
    let t = table();
    assert_eq!(t["schema"], "qemicore-graphene-crpa/1");
    assert_eq!(t["engine"]["lattice_constant_angstrom"].as_f64(), Some(A0));
}

#[test]
fn the_table_holds_the_honeycomb_shells_and_the_orderings_every_setting_must_obey() {
    let t = table();
    // The four shells are the honeycomb's: 0, a/√3, a, 2a/√3.
    let expected = [0.0, A0 / 3.0_f64.sqrt(), A0, 2.0 * A0 / 3.0_f64.sqrt()];
    for r in t["runs"].as_array().unwrap() {
        let distances = r["shell_distances_angstrom"].as_array().unwrap();
        for (d, e) in distances.iter().zip(expected) {
            assert!((d.as_f64().unwrap() - e).abs() < 1e-5, "{d} {e}");
        }
        for s in 0..4 {
            let (bare, crpa) = (u(r, "bare", s), u(r, "crpa", s));
            assert!(0.0 < crpa && crpa < bare, "{} {s}", r["label"]);
            if s > 0 {
                assert!(u(r, "bare", s) < u(r, "bare", s - 1));
                assert!(u(r, "crpa", s) < u(r, "crpa", s - 1));
            }
        }
        // No mesh contains K, so fixed filling sees a gap on every mesh.
        let mesh = r["mesh"][0].as_u64().unwrap();
        assert!(!mesh.is_multiple_of(3));
        // (0.5 eV: on 16 × 16 the nearest point lies 1/48 of a reciprocal
        // vector from K.)
        assert!(r["gap_on_mesh_ev"].as_f64().unwrap() > 0.5);
        // The constrained in-plane dielectric constant of the stack exceeds
        // its out-of-plane one, and both exceed one.
        let p: Vec<f64> = r["macroscopic_principal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert!(1.0 < p[0] && p[0] < p[1] && (p[1] - p[2]).abs() < 1e-5);
    }
    // The main paper's Table I is Table II of the supplement rounded.
    for s in 0..4 {
        assert!((PRL_TABLE_I_BARE[s] - TABLE_II_BARE[s]).abs() <= 0.05);
        assert!((PRL_TABLE_I_CRPA[s] - TABLE_II_CRPA[s]).abs() <= 0.05);
    }
}

#[test]
fn the_convergence_steps_behind_the_tolerance_are_the_measured_ones() {
    let t = table();
    // Orbital cutoff 20 → 37 Ha moves the screened U00 by 0.4 %.
    let (_, cutoff, ..) = estimate(&t, "crpa", 0);
    assert!(cutoff.abs() / TABLE_II_CRPA[0] < 0.005, "{cutoff}");
    // Bands to 126 eV and the dielectric cutoff to 10 Ha on a 4 × 4 mesh:
    // the last band step (144 → 192) and the last cutoff step (8 → 10 Ha)
    // each move U00 by less than 0.01 eV.
    let check = run(&t, "bands-192");
    let bands = check["band_sequence_u00"].as_array().unwrap();
    let eps = check["eps_sequence_u00"].as_array().unwrap();
    assert!((bands[2][1].as_f64().unwrap() - bands[1][1].as_f64().unwrap()).abs() < 0.01);
    assert!((eps[2][2].as_f64().unwrap() - eps[1][2].as_f64().unwrap()).abs() < 0.01);
    // The band tail of the main run is about 0.6 %.
    let (_, _, _, tail, _) = estimate(&t, "crpa", 0);
    assert!(
        tail < 0.0 && tail.abs() / TABLE_II_CRPA[0] < 0.007,
        "{tail}"
    );
    // The height shift is common to every element (interlayer screening is
    // long-ranged): the four shifts agree to 0.1 eV.
    let shifts: Vec<f64> = (0..4).map(|s| estimate(&t, "crpa", s).2).collect();
    let spread = shifts.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - shifts.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread < 0.1, "{shifts:?}");
}

#[test]
fn at_the_supplements_own_settings_the_nonlocal_terms_agree_and_the_screened_onsite_term_does_not()
{
    let t = table();
    let mlwf = run(&t, "h10.6-n10-mlwf");
    let pwf = run(&t, "h10.6-n10-pwf");
    for r in [mlwf, pwf] {
        assert_eq!(r["mesh"][0].as_u64(), Some(10));
        assert_eq!(r["height_angstrom"].as_f64(), Some(10.6));
    }
    assert_eq!(mlwf["frozen_halfwidth_ev"].as_f64(), Some(2.0));
    let ours = [
        u(mlwf, "bare", 0),
        u(mlwf, "bare", 1),
        u(mlwf, "crpa", 0),
        u(mlwf, "crpa", 1),
    ];
    let dev: Vec<f64> = ours
        .iter()
        .zip(TABLE_I_MLWF_10)
        .map(|(&o, p)| deviation(o, p))
        .collect();
    println!(
        "10 × 10, h = 10.6 Å, MLWF: bare U00 {:.3} (published {}), U01 {:.3} ({}); cRPA U00 {:.3} ({}), U01 {:.3} ({}); deviations {:?}",
        ours[0],
        TABLE_I_MLWF_10[0],
        ours[1],
        TABLE_I_MLWF_10[1],
        ours[2],
        TABLE_I_MLWF_10[2],
        ours[3],
        TABLE_I_MLWF_10[3],
        dev.iter()
            .map(|d| format!("{:+.1} %", 100.0 * d))
            .collect::<Vec<_>>()
    );
    assert!(dev[0].abs() < TOLERANCE && dev[1].abs() < TOLERANCE && dev[3].abs() < TOLERANCE);
    // The screening of the nearest-neighbour term, bare minus cRPA, agrees
    // within the rounding of the two printed numbers (0.05 eV each).
    let screening = ours[1] - ours[3];
    let published = TABLE_I_MLWF_10[1] - TABLE_I_MLWF_10[3];
    assert!(
        (screening - published).abs() < 0.1,
        "{screening} {published}"
    );
    // The screened on-site term is not reproduced: 11 % high.
    assert!(dev[2] > TOLERANCE && dev[2] < 0.15, "{}", dev[2]);
    // The projection functions here (projected onto every state to 20 eV
    // above the Dirac point) are not the paper's: their bare U00 is 5.7 %
    // below the published one while the paper's projections gave a higher
    // value than its MLWF. Their screened U00 lies within 5 % only because
    // of that lower bare value; the nearest-neighbour terms agree.
    let pwf_dev: Vec<f64> = [
        u(pwf, "bare", 0),
        u(pwf, "bare", 1),
        u(pwf, "crpa", 0),
        u(pwf, "crpa", 1),
    ]
    .iter()
    .zip(TABLE_I_PWF_10)
    .map(|(&o, p)| deviation(o, p))
    .collect();
    assert!(pwf_dev[0] < -TOLERANCE, "{pwf_dev:?}");
    assert!(pwf_dev[1].abs() < TOLERANCE && pwf_dev[3].abs() < TOLERANCE);
}

#[test]
fn extrapolated_to_isolated_sheets_the_published_crpa_u00_and_u01_are_not_reproduced() {
    let t = table();
    let mut lines = Vec::new();
    for (kind, published, label) in [
        ("bare", TABLE_II_BARE, "bare"),
        ("crpa", TABLE_II_CRPA, "cRPA"),
    ] {
        for s in 0..4 {
            let (value, cutoff, height, bands, mesh) = estimate(&t, kind, s);
            let d = deviation(value, published[s]);
            lines.push(format!(
                "{label} {}: {value:.3} eV (10 × 10 at 10.6 Å {:.3}; cutoff {cutoff:+.3}, height {height:+.3}, bands {bands:+.3}, mesh {mesh:+.3}) against {} — {:+.1} %",
                SHELLS[s].to_uppercase(),
                u(run(&t, "h10.6-n10-mlwf"), kind, s),
                published[s],
                100.0 * d
            ));
            let reproduced = d.abs() < TOLERANCE;
            if kind == "crpa" && s == 0 {
                // Not reproduced: about 0.95 eV (10 %) above 9.283 ± 0.007.
                assert!(!reproduced && d > 0.0 && d < 0.15, "{d}");
                assert!(value - published[0] > 10.0 * TABLE_II_CRPA_FIT[0]);
            } else if kind == "crpa" && s == 1 {
                // Just outside: 0.30 eV (5.5 %) above 5.48 ± 0.02.
                assert!(!reproduced && d > 0.0 && d < 0.07, "{d}");
            } else {
                assert!(reproduced, "{kind} {s}: {d}");
            }
        }
    }
    println!("{}", lines.join("\n"));
}

/// The isolated-sheet estimate of one element from the slab runs of one
/// construction (`mlwf` or `pi`): the 16 × 16 value, corrected for the
/// orbital cutoff (20 → 37 Ha, measured on 8 × 8), the mesh (`U∞ + c/N²`
/// through 10 and 16) and, for the screened `U00`, the band tail
/// (`U∞ + c/N_b` through the last two rungs of the 16 × 16 run):
/// `(estimate, 16 × 16 value, cutoff, mesh, bands)`. No height
/// extrapolation: the truncated interaction has no images across the vacuum.
fn slab_estimate(
    t: &Value,
    construction: &str,
    kind: &str,
    shell: usize,
) -> (f64, f64, f64, f64, f64) {
    let main = run(t, &format!("slab-n16-{construction}"));
    let coarse = run(t, &format!("slab-n10-{construction}"));
    let cutoff = u(run(t, &format!("slab-n8-c37-{construction}")), kind, shell)
        - u(run(t, &format!("slab-n8-{construction}")), kind, shell);
    let mesh = (u(main, kind, shell) - u(coarse, kind, shell)) * (1.0 / 256.0)
        / (1.0 / 100.0 - 1.0 / 256.0);
    let bands = if kind == "crpa" && shell == 0 {
        let seq = main["band_sequence_u00"].as_array().unwrap();
        let (n1, u1) = (seq[1][0].as_f64().unwrap(), seq[1][1].as_f64().unwrap());
        let (n2, u2) = (seq[2][0].as_f64().unwrap(), seq[2][1].as_f64().unwrap());
        (u2 - u1) * (1.0 / n2) / (1.0 / n1 - 1.0 / n2)
    } else {
        0.0
    };
    let value = u(main, kind, shell);
    (value + cutoff + mesh + bands, value, cutoff, mesh, bands)
}

fn spread(r: &Value) -> f64 {
    r["spread_bohr2"].as_f64().unwrap()
}

#[test]
fn with_the_truncated_interaction_the_isolated_sheet_misses_the_published_crpa_u00_by_six_percent()
{
    let t = table();
    let slab: Vec<&Value> = t["runs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["coulomb"] == "slab")
        .collect();
    assert_eq!(slab.len(), 12);
    for r in &slab {
        assert_eq!(r["height_angstrom"].as_f64(), Some(10.6));
        // Every density within the stated leak; for the maximally
        // localised functions the truncation bound 2f/z_c is below 0.01 eV.
        let leak = r["confinement"].as_f64().unwrap();
        assert!(leak < 1e-2);
        if r["mode"] == "mlwf" {
            let zc = 0.5 * 10.6 / 0.529_177_210_903;
            assert!(2.0 * leak / zc * 27.211_386_245_988 < 0.01, "{leak}");
        }
    }
    let mut lines = Vec::new();
    for (construction, label) in [("mlwf", "MLWF"), ("pi", "pi bands")] {
        for (kind, published, name) in [
            ("bare", TABLE_II_BARE, "bare"),
            ("crpa", TABLE_II_CRPA, "cRPA"),
        ] {
            for s in 0..4 {
                let (value, raw, cutoff, mesh, bands) = slab_estimate(&t, construction, kind, s);
                let d = deviation(value, published[s]);
                lines.push(format!(
                    "{label} {name} {}: {value:.3} eV (16 × 16 slab {raw:.3}; cutoff {cutoff:+.3}, mesh {mesh:+.3}, bands {bands:+.3}) against {} — {:+.1} %",
                    SHELLS[s].to_uppercase(),
                    published[s],
                    100.0 * d
                ));
                let reproduced = d.abs() < TOLERANCE;
                match (construction, kind, s) {
                    // The screened on-site term: 0.57 eV (6.1 %) above 9.283,
                    // with the bare one within 0.4 %.
                    ("mlwf", "crpa", 0) => assert!(!reproduced && d > 0.05 && d < 0.07, "{d}"),
                    ("mlwf", "bare", 0) => assert!(d.abs() < 0.01, "{d}"),
                    // The next-nearest screened term falls below (−6.4 %).
                    ("mlwf", "crpa", 2) => assert!(!reproduced && d < -0.05 && d > -0.08, "{d}"),
                    // The two π bands: the screened on-site term within
                    // 1.1 %, but the bare one 5.8 % low and the farther
                    // screened terms 6.7–8.5 % low.
                    ("pi", "crpa", 0) => assert!(reproduced && d.abs() < 0.02, "{d}"),
                    ("pi", "bare", 0) | ("pi", "crpa", 2 | 3) => {
                        assert!(
                            !reproduced && d < -0.05 && d > -0.09,
                            "{construction} {kind} {s}: {d}"
                        );
                    }
                    _ => assert!(reproduced, "{construction} {kind} {s}: {d}"),
                }
            }
        }
    }
    println!("{}", lines.join("\n"));
    // The π-band functions do not converge with the mesh: their spread
    // grows (4.8, 5.4, 8.7 Bohr² on 8, 10, 16) where the maximally localised
    // ones settle (3.03, 3.09, 3.21).
    let pi: Vec<f64> = ["slab-n8-pi", "slab-n10-pi", "slab-n16-pi"]
        .iter()
        .map(|l| spread(run(&t, l)))
        .collect();
    let mlwf: Vec<f64> = ["slab-n8-mlwf", "slab-n10-mlwf", "slab-n16-mlwf"]
        .iter()
        .map(|l| spread(run(&t, l)))
        .collect();
    assert!(pi[0] < pi[1] && pi[1] < pi[2] && pi[2] > 8.0, "{pi:?}");
    assert!(mlwf[2] - mlwf[0] < 0.2, "{mlwf:?}");
    // The π-band cRPA removes exactly one transition per pair of mesh
    // points (π at k to π* at k + q) and weights none partially.
    for (l, points) in [
        ("slab-n8-pi", 64_u64),
        ("slab-n10-pi", 100),
        ("slab-n16-pi", 256),
    ] {
        let r = run(&t, l);
        assert_eq!(r["removed_transitions"].as_u64(), Some(points * points));
        assert_eq!(r["reduced_transitions"].as_u64(), Some(0));
    }
    // How well the mesh resolves the q = 0 cell: the head term at q → 0
    // against its cell average, 0.41, 0.23 and 0.064 eV on 8, 10 and 16.
    let q0: Vec<f64> = ["slab-n8-mlwf", "slab-n10-mlwf", "slab-n16-mlwf"]
        .iter()
        .map(|l| run(&t, l)["q0_spread_ev"].as_f64().unwrap())
        .collect();
    assert!(q0[0] > q0[1] && q0[1] > q0[2] && q0[2] < 0.1, "{q0:?}");
}

#[test]
#[allow(clippy::needless_range_loop)] // A shell indexes the table and its names.
fn the_isolated_sheet_lies_below_the_height_extrapolation_and_depends_on_the_wannier_window() {
    let t = table();
    // On 8 × 8 at 20 Ha the truncated interaction gives every screened
    // element about 0.3 eV below U(h) = U∞ + b/h through 10.6 and 15.9 Å:
    // part of the earlier 10 % excess of U00 was the extrapolation.
    let slab = run(&t, "slab-n8-mlwf");
    let (low, high) = (run(&t, "h10.6-n8"), run(&t, "h15.9-n8"));
    for s in 0..4 {
        let extrapolated =
            u(low, "crpa", s) + (u(high, "crpa", s) - u(low, "crpa", s)) * 15.9 / (15.9 - 10.6);
        let gap = extrapolated - u(slab, "crpa", s);
        println!(
            "8 × 8 cRPA {}: slab {:.3}, 1/h extrapolation {extrapolated:.3} ({gap:+.3})",
            SHELLS[s].to_uppercase(),
            u(slab, "crpa", s)
        );
        assert!(gap > 0.2 && gap < 0.4, "{s}: {gap}");
        // The bare elements agree with the extrapolation within 0.15 eV.
        let bare =
            u(low, "bare", s) + (u(high, "bare", s) - u(low, "bare", s)) * 15.9 / (15.9 - 10.6);
        assert!((bare - u(slab, "bare", s)).abs() < 0.15, "{s}");
    }
    // Six constructions on 8 × 8 (frozen window ±2, ±1, none; outer window
    // to 12 instead of 20 eV; the two π bands; projections): bare U00 spans
    // 16.1–17.9 eV and screened U00 9.57–10.11 eV, a 5.6 % spread against
    // the 2–3 % the supplement reports for its constructions. A wider
    // frozen window or a narrower outer one lowers the bare value much more
    // than the screened one.
    let labels = [
        "slab-n8-mlwf",
        "slab-n8-mlwf-f1",
        "slab-n8-mlwf-f0",
        "slab-n8-mlwf-o12",
        "slab-n8-pi",
        "slab-n8-pwf",
    ];
    let bare: Vec<f64> = labels.iter().map(|l| u(run(&t, l), "bare", 0)).collect();
    let crpa: Vec<f64> = labels.iter().map(|l| u(run(&t, l), "crpa", 0)).collect();
    let range = |v: &[f64]| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    println!("8 × 8 constructions {labels:?}: bare U00 {bare:?}, cRPA U00 {crpa:?}");
    assert!(range(&bare) > 1.8 && range(&crpa) > 0.5 && range(&crpa) < 0.6);
    assert!(bare[2] > bare[1] && bare[1] > bare[0] && bare[0] > bare[3]);
    assert!(range(&crpa) < 0.35 * range(&bare));
}
