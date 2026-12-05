//! How much more accurate is a basis set adapted to each molecule — for the
//! total energy, and for *reaction* energies?
//!
//! A measurement record, not a test. Hartree–Fock is variational, so the set
//! that gives the lower total energy is the more accurate one for it, and an
//! adapted set is never above the published contraction. The first line a
//! basis prints is that accuracy on its own scale: each molecule's total
//! energy above the best variational energy available here, density-fitted
//! RHF in cc-pVQZ at the same geometry, for the published contraction, for
//! the set with adapted coefficients, and for the set with adapted
//! coefficients and exponents (`qemicore_scf::basis_adapt`).
//!
//! A reaction energy is a difference, and the variational principle bounds
//! neither its sign nor its size: each molecule has its own adapted set, and
//! the errors of two sides need not fall together. The table that follows is
//! the RHF reaction energy of closed-shell hydrogenation and exchange
//! reactions in the published and in the two adapted sets, against the same
//! reference.
//!
//! ```sh
//! cargo run --release --offline -p qemicore-scf --example basis_adapt_reactions
//! ```
//!
//! Geometries are fixed, approximate experimental structures in ångström,
//! typed here; the comparison is of basis sets at one geometry, so their
//! exactness does not matter to it.

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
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

/// The reaction-energy errors of the three sets of one basis, with their
/// mean and largest absolute values.
fn report_reactions(
    name: &str,
    titles: &[&str; 3],
    sets: &[BTreeMap<&str, f64>; 3],
    reference: &BTreeMap<&str, f64>,
) {
    let reaction_energy = |energies: &BTreeMap<&str, f64>, terms: &[(&str, f64)]| -> f64 {
        terms.iter().map(|(m, c)| c * energies[m]).sum::<f64>() * KCAL
    };
    println!("{name}: reaction energies in kcal/mol, errors against RHF/cc-pVQZ (fitted)");
    println!(
        "{:28} {:>10} | {:>10} {:>12} {:>10}",
        "reaction", "reference", titles[0], titles[1], titles[2]
    );
    let mut sum = [0.0f64; 3];
    let mut worst = [0.0f64; 3];
    let all = reactions();
    for (label, terms) in &all {
        let exact = reaction_energy(reference, terms);
        let errors: Vec<f64> = sets
            .iter()
            .map(|energies| reaction_energy(energies, terms) - exact)
            .collect();
        println!(
            "{label:28} {exact:10.2} | {:10.2} {:12.2} {:10.2}",
            errors[0], errors[1], errors[2]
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

fn main() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let species = molecules();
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
    let mut reference: BTreeMap<&str, f64> = BTreeMap::new();
    for (label, mol) in &species {
        let basis = BasisSet::build("cc-pVQZ", mol).expect("cc-pVQZ");
        let energy = rhf::run(&ctx, mol, &basis, &engine, fitted)
            .expect("reference")
            .energy_total;
        reference.insert(label, energy);
    }

    for name in ["STO-3G", "3-21G", "6-31G", "def2-SVP", "cc-pVDZ"] {
        // Published contraction, adapted coefficients, adapted coefficients
        // and exponents: one run gives all three.
        let mut sets: [BTreeMap<&str, f64>; 3] = Default::default();
        let mut unconverged = 0;
        let started = std::time::Instant::now();
        for (label, mol) in &species {
            let out = basis_adapt::run(
                &ctx,
                mol,
                name,
                &engine,
                &Options {
                    primitive_bound: false,
                    exponents: true,
                    ..Options::default()
                },
            )
            .expect("adaptation");
            sets[0].insert(label, out.energy_published);
            sets[1].insert(label, out.energy_coefficients);
            sets[2].insert(label, out.energy_adapted);
            unconverged += usize::from(!out.converged);
        }
        // Total energies: the variational measure.
        let above = |energies: &BTreeMap<&str, f64>| -> Vec<f64> {
            species
                .iter()
                .map(|(label, _)| (energies[label] - reference[label]) * 1e3)
                .collect()
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let largest = |v: &[f64]| v.iter().copied().fold(f64::MIN, f64::max);
        let ordered = species
            .iter()
            .filter(|(label, _)| {
                sets[2][label] <= sets[1][label] && sets[1][label] <= sets[0][label]
            })
            .count();
        let titles = ["published", "coefficients", "exponents"];
        println!("\n{name}: total energy above RHF/cc-pVQZ (fitted), mEh per molecule:");
        for (title, energies) in titles.iter().zip(&sets) {
            let v = above(energies);
            println!(
                "  {title:13} mean {:8.1}  largest {:8.1}",
                mean(&v),
                largest(&v)
            );
        }
        println!(
            "  exponents <= coefficients <= published for {ordered} of {}; {unconverged} at the move limit; {:.0} s",
            species.len(),
            started.elapsed().as_secs_f64()
        );
        report_reactions(name, &titles, &sets, &reference);
    }
}
