//! The BLYP and Hartree–Fock damping rows of D3(BJ) and D4 against the
//! upstream libraries' own results on the water dimer and benzene, with PBE
//! as the control.
//!
//! The rows were transcribed from simple-dftd3 v1.6.0 and dftd4 v4.3.0
//! `assets/parameters.toml` (`data/dispersion/d3bj-parameters.txt`,
//! `d4bj-parameters.txt`); the references in `dispersion_crosscheck_support`
//! were written by dftd3 1.4.0 and dftd4 4.2.0 loading the same rows by name
//! from their compiled tables. The rows are equal in the two releases
//! (simple-dftd3 `param.f90` lines 329 and 359, dftd4 `param.f90` lines 406
//! and 473, read for this comparison).
//!
//! Measured here (printed): every energy agrees to `6e-14` Hartree (a
//! relative `7e-13`, benzene with the HF row) and every gradient component to
//! `9e-14` Hartree/Bohr, for the new rows and the PBE control alike — the
//! newer libraries carry no trace of the `2.2e-7` length rescaling of the
//! older validation files (`dispersion_d3.rs`). The assertion is `1e-12`
//! Hartree and `5e-13` Hartree/Bohr.

#![allow(clippy::float_cmp)]

mod dispersion_crosscheck_support;

use dispersion_crosscheck_support::{self as fixtures, Reference};
use qemicore_common::ctx::Ctx;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_mol::{Atom, Point};

fn atoms(list: &[(u32, [f64; 3])]) -> Vec<Atom> {
    list.iter()
        .map(|&(z, r)| Atom {
            z,
            position: Point::bohr(r[0], r[1], r[2]),
        })
        .collect()
}

fn compare(name: &str, molecule: &[Atom], references: &[Reference]) {
    let ctx = Ctx::new();
    for reference in references {
        let functional = reference.functional;
        let found = match reference.model {
            "d3bj" => d3::run(
                &ctx,
                molecule,
                &Parameters::for_functional(functional).unwrap(),
                Cutoffs::default(),
                Derivatives::Gradient,
            ),
            "d3bj-atm" => d3::run(
                &ctx,
                molecule,
                &Parameters::for_functional(functional)
                    .and_then(Parameters::with_three_body)
                    .unwrap(),
                Cutoffs::default(),
                Derivatives::Gradient,
            ),
            "d4" => d4::run(
                &ctx,
                molecule,
                0,
                &d4::parameters_for_functional(functional).unwrap(),
                d4::default_cutoffs(),
                Derivatives::Gradient,
            ),
            other => panic!("unknown model {other}"),
        }
        .unwrap();
        let de = (found.energy - reference.energy).abs();
        let dg = found
            .gradient
            .as_ref()
            .unwrap()
            .iter()
            .zip(reference.gradient)
            .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0_f64, f64::max);
        println!(
            "{name} {} {functional}: E {:.15e} (ref {:.15e}), |dE| {de:.1e}, max |dg| {dg:.1e}",
            reference.model, found.energy, reference.energy
        );
        assert!(de < 1e-12, "{name} {} {functional}: {de}", reference.model);
        assert!(dg < 5e-13, "{name} {} {functional}: {dg}", reference.model);
    }
}

#[test]
fn blyp_and_hartree_fock_rows_reproduce_the_upstream_libraries_on_the_water_dimer() {
    compare(
        "water dimer",
        &atoms(&fixtures::WATER_DIMER),
        &fixtures::WATER_DIMER_REFERENCE,
    );
}

#[test]
fn blyp_and_hartree_fock_rows_reproduce_the_upstream_libraries_on_benzene() {
    compare(
        "benzene",
        &atoms(&fixtures::BENZENE),
        &fixtures::BENZENE_REFERENCE,
    );
}

/// The decimals of each new row, read off the upstream files by eye and
/// against the transcription: simple-dftd3 `assets/parameters.toml` line 23
/// (`blyp`: `a1=0.4298, s8=2.6996, a2=4.2359`) and line 77 (`hf`:
/// `a1=0.3385, s8=0.9171, a2=2.8830`), both DOI 10.1002/jcc.21759 (Grimme,
/// Ehrlich and Goerigk 2011, Table 2); dftd4 `assets/parameters.toml` line 66
/// (`blyp`: `s8=2.34076671, a1=0.44488865, a2=4.09330090`) and line 137
/// (`hf`: `s8=1.61679827, a1=0.44959224, a2=3.35743605`), DOI
/// 10.1063/1.5090222 (Caldeweyher et al. 2019).
#[test]
fn the_new_rows_carry_the_upstream_decimals() {
    let blyp = Parameters::for_functional("BLYP").unwrap();
    assert_eq!(
        (blyp.label.as_str(), blyp.a1, blyp.s8, blyp.a2, blyp.s9),
        ("blyp", 0.4298, 2.6996, 4.2359, 0.0)
    );
    let hf = Parameters::for_functional("hf").unwrap();
    assert_eq!(
        (hf.label.as_str(), hf.a1, hf.s8, hf.a2, hf.s9),
        ("hf", 0.3385, 0.9171, 2.8830, 0.0)
    );
    let blyp = d4::parameters_for_functional("blyp").unwrap();
    assert_eq!(
        (blyp.label.as_str(), blyp.a1, blyp.s8, blyp.a2, blyp.s9),
        ("blyp-d4", 0.444_888_65, 2.340_766_71, 4.093_300_90, 1.0)
    );
    let hf = d4::parameters_for_functional("HF").unwrap();
    assert_eq!(
        (hf.label.as_str(), hf.a1, hf.s8, hf.a2, hf.s9, hf.alp),
        ("hf-d4", 0.449_592_24, 1.616_798_27, 3.357_436_05, 1.0, 16.0)
    );
    let table = qemicore_dft::dispersion::data::bj_table().unwrap();
    let lines: Vec<(&str, u32, &str)> = table
        .rows
        .iter()
        .map(|r| (r.key.as_str(), r.upstream_line, r.doi.as_str()))
        .collect();
    assert!(lines.contains(&("blyp", 23, "10.1002/jcc.21759")));
    assert!(lines.contains(&("hf", 77, "10.1002/jcc.21759")));
    let table = qemicore_dft::dispersion::data::d4_bj_table().unwrap();
    let lines: Vec<(&str, u32)> = table
        .rows
        .iter()
        .map(|r| (r.key.as_str(), r.upstream_line))
        .collect();
    assert!(lines.contains(&("blyp", 66)));
    assert!(lines.contains(&("hf", 137)));
}

/// A local functional has no published D3(BJ) or D4 row, and the refusal
/// says which methods do.
#[test]
fn a_local_functional_is_refused_naming_the_rows_that_exist() {
    for name in ["SVWN", "LDA"] {
        let d3 = Parameters::for_functional(name).unwrap_err().to_string();
        let d4 = d4::parameters_for_functional(name).unwrap_err().to_string();
        for text in [d3, d4] {
            assert!(text.contains(name), "{text}");
            assert!(
                text.contains("PBE, PBE0, B3LYP, BLYP, SCAN and Hartree-Fock (HF)"),
                "{text}"
            );
        }
    }
}
