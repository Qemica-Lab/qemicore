//! One adapted set for all the species of a reaction: does sharing the set
//! restore the cancellation of basis-set error that separately adapted sets
//! lose? A measurement record, not a test.
//!
//! The species of a reaction are adapted together
//! (`qemicore_scf::basis_adapt::run_shared`): one set, minimising the sum of
//! their Hartree–Fock energies; each species is then run alone in that set.
//! Errors are against density-fitted RHF/cc-pVQZ, as in `basis_adapt_reactions.rs`, whose separately adapted numbers these are
//! to be read beside.
//!
//! ```sh
//! cargo run --release --offline -p qemicore-scf --example basis_adapt_shared
//! ```

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::basis_adapt::{self, Options};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::rhf;
use qemicore_scf::stability::{StabilityMode, StabilitySettings};

const KCAL: f64 = 627.509_474;

/// The species: a label and its atoms as `symbol x y z` in ångström,
/// separated by `;`. Methane is tetrahedral with r(CH) = 1.087.
const SPECIES: &[(&str, &str)] = &[
    ("H2", "H 0 0 0; H 0 0 0.741"),
    ("H2O", "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467"),
    (
        "NH3",
        "N 0 0 0.116; H 0 0.939 -0.271; H 0.813 -0.470 -0.271; H -0.813 -0.470 -0.271",
    ),
    (
        "CH4",
        "C 0 0 0; H 0.62758 0.62758 0.62758; H 0.62758 -0.62758 -0.62758; H -0.62758 0.62758 -0.62758; H -0.62758 -0.62758 0.62758",
    ),
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("CO", "C 0 0 0; O 0 0 1.128"),
    ("CO2", "C 0 0 0; O 0 0 1.160; O 0 0 -1.160"),
    ("N2", "N 0 0 0; N 0 0 1.098"),
    ("HCN", "H 0 0 -1.064; C 0 0 0; N 0 0 1.156"),
    (
        "C2H2",
        "C 0 0 0.6015; C 0 0 -0.6015; H 0 0 1.6635; H 0 0 -1.6635",
    ),
    (
        "C2H4",
        "C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321",
    ),
    (
        "C2H6",
        "C 0 0 0.7655; C 0 0 -0.7655; H 1.0192 0 1.1573; H -0.5096 0.8826 1.1573; H -0.5096 -0.8826 1.1573; H -1.0192 0 -1.1573; H 0.5096 -0.8826 -1.1573; H 0.5096 0.8826 -1.1573",
    ),
    (
        "H2CO",
        "C 0 0 0; O 0 0 1.205; H 0 0.9429 -0.5876; H 0 -0.9429 -0.5876",
    ),
];

fn molecules() -> Vec<(&'static str, Molecule)> {
    SPECIES
        .iter()
        .map(|&(label, text)| {
            let atoms = text
                .split(';')
                .map(|atom| {
                    let words: Vec<&str> = atom.split_whitespace().collect();
                    let coordinate = |i: usize| words[i].parse::<f64>().expect("a coordinate");
                    Atom::new(
                        words[0],
                        Point::angstrom(coordinate(1), coordinate(2), coordinate(3)),
                    )
                    .expect("atom")
                })
                .collect();
            (label, Molecule::new(atoms, 0, 1).expect("molecule"))
        })
        .collect()
}

/// `(label, [(molecule, stoichiometric coefficient)])`, products positive.
fn reactions() -> Vec<(&'static str, Vec<(&'static str, f64)>)> {
    vec![
        (
            "N2 + 3 H2 -> 2 NH3",
            vec![("N2", -1.0), ("H2", -3.0), ("NH3", 2.0)],
        ),
        (
            "CO + 3 H2 -> CH4 + H2O",
            vec![("CO", -1.0), ("H2", -3.0), ("CH4", 1.0), ("H2O", 1.0)],
        ),
        (
            "CO2 + 4 H2 -> CH4 + 2 H2O",
            vec![("CO2", -1.0), ("H2", -4.0), ("CH4", 1.0), ("H2O", 2.0)],
        ),
        (
            "CO + H2O -> CO2 + H2",
            vec![("CO", -1.0), ("H2O", -1.0), ("CO2", 1.0), ("H2", 1.0)],
        ),
        (
            "HCN + 3 H2 -> CH4 + NH3",
            vec![("HCN", -1.0), ("H2", -3.0), ("CH4", 1.0), ("NH3", 1.0)],
        ),
        (
            "C2H2 + H2 -> C2H4",
            vec![("C2H2", -1.0), ("H2", -1.0), ("C2H4", 1.0)],
        ),
        (
            "C2H4 + H2 -> C2H6",
            vec![("C2H4", -1.0), ("H2", -1.0), ("C2H6", 1.0)],
        ),
        (
            "C2H6 + H2 -> 2 CH4",
            vec![("C2H6", -1.0), ("H2", -1.0), ("CH4", 2.0)],
        ),
        (
            "H2CO + 2 H2 -> CH4 + H2O",
            vec![("H2CO", -1.0), ("H2", -2.0), ("CH4", 1.0), ("H2O", 1.0)],
        ),
        (
            "CO + H2 -> H2CO",
            vec![("CO", -1.0), ("H2", -1.0), ("H2CO", 1.0)],
        ),
    ]
}

/// Density-fitted RHF/cc-pVQZ energy of every species.
fn reference_energies(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    species: &[(&'static str, Molecule)],
) -> BTreeMap<&'static str, f64> {
    let fitted = ScfSettings {
        fock: FockBuild::DensityFitted {
            auxiliary: "def2-universal-JKFIT",
        },
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    species
        .iter()
        .map(|(label, mol)| {
            let basis = BasisSet::build("cc-pVQZ", mol).expect("cc-pVQZ");
            let energy = rhf::run(ctx, mol, &basis, engine, fitted)
                .expect("reference")
                .energy_total;
            (*label, energy)
        })
        .collect()
}

fn main() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let species = molecules();
    let by_label: BTreeMap<&str, &Molecule> = species.iter().map(|(l, m)| (*l, m)).collect();
    let reference = reference_energies(&ctx, &engine, &species);
    let exponents_too = std::env::var("EXPONENTS").is_ok();
    let names: Vec<String> = std::env::var("BASES")
        .unwrap_or_else(|_| "STO-3G,3-21G,6-31G,def2-SVP,cc-pVDZ".into())
        .split(',')
        .map(str::to_string)
        .collect();
    for name in &names {
        println!("\n{name}: reaction-energy errors in kcal/mol against RHF/cc-pVQZ (fitted)");
        println!(
            "{:28} {:>10} | {:>10} {:>12} {:>12} | additivity Eh, moves, s",
            "reaction", "reference", "published", "shared coef", "shared exp"
        );
        let mut sum = [0.0f64; 3];
        let mut worst = [0.0f64; 3];
        let all = reactions();
        for (label, terms) in &all {
            let started = std::time::Instant::now();
            let members: Vec<Molecule> = terms.iter().map(|(m, _)| by_label[m].clone()).collect();
            let exact: f64 = terms.iter().map(|(m, c)| c * reference[m]).sum::<f64>() * KCAL;
            let shared = basis_adapt::run_shared(
                &ctx,
                &members,
                name,
                &engine,
                &Options {
                    primitive_bound: false,
                    exponents: exponents_too,
                    ..Options::default()
                },
            )
            .expect("shared adaptation");
            let reaction = |energy: fn(&basis_adapt::Species) -> f64| -> f64 {
                terms
                    .iter()
                    .zip(&shared.species)
                    .map(|((_, c), s)| c * energy(s))
                    .sum::<f64>()
                    * KCAL
                    - exact
            };
            // The energy of the species together against the sum of theirs.
            let alone: f64 = shared.species.iter().map(|s| s.energy_adapted).sum();
            let adapted = reaction(|s| s.energy_adapted);
            let errors = if exponents_too {
                [reaction(|s| s.energy_published), f64::NAN, adapted]
            } else {
                [reaction(|s| s.energy_published), adapted, f64::NAN]
            };
            println!(
                "{label:28} {exact:10.2} | {:10.2} {:12.2} {:12.2} | {:9.1e} {:3} {:5.1}{}",
                errors[0],
                errors[1],
                errors[2],
                shared.together.energy_adapted - alone,
                shared.together.exponent_steps,
                started.elapsed().as_secs_f64(),
                if shared.together.converged {
                    ""
                } else {
                    " (limit)"
                }
            );
            for (i, error) in errors.iter().enumerate() {
                sum[i] += error.abs();
                worst[i] = worst[i].max(error.abs());
            }
        }
        let n = all.len() as f64;
        println!(
            "mean |error|: {:.2} / {:.2} / {:.2}; largest: {:.2} / {:.2} / {:.2}",
            sum[0] / n,
            sum[1] / n,
            sum[2] / n,
            worst[0],
            worst[1],
            worst[2]
        );
    }
}
