//! Does a contraction taken from the molecule's MP2 natural orbitals give a
//! lower MP2 total energy than the published one, or than the contraction
//! adapted to the Hartree–Fock energy? A measurement record, not a test.
//!
//! ```sh
//! cargo run --release --offline -p qemicore-corr --example basis_natural_probe
//! ```

use qemicore_basis::BasisSet;
use qemicore_basis::auto::adapt::Plan;
use qemicore_basis::library;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::basis_adapt::{self, Options};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::rhf;
use qemicore_tensor::dense::Matrix;

const SPECIES: &[(&str, &str)] = &[
    ("H2O", "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467"),
    (
        "NH3",
        "N 0 0 0.116; H 0 0.939 -0.271; H 0.813 -0.470 -0.271; H -0.813 -0.470 -0.271",
    ),
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("CO", "C 0 0 0; O 0 0 1.128"),
    ("N2", "N 0 0 0; N 0 0 1.098"),
];

fn molecule(text: &str) -> Molecule {
    let atoms = text
        .split(';')
        .map(|atom| {
            let w: Vec<&str> = atom.split_whitespace().collect();
            let c = |i: usize| w[i].parse::<f64>().expect("a coordinate");
            Atom::new(w[0], Point::angstrom(c(1), c(2), c(3))).expect("atom")
        })
        .collect();
    Molecule::new(atoms, 0, 1).expect("molecule")
}

/// RHF and MP2 in a named set: `(E_HF, E_MP2 total, the SCF)`.
fn energies(
    ctx: &Ctx,
    mol: &Molecule,
    engine: &dyn IntegralEngine,
    name: &str,
) -> (f64, f64, rhf::RhfResult) {
    let basis = BasisSet::build(name, mol).expect("basis");
    let settings = ScfSettings {
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let scf = rhf::run(ctx, mol, &basis, engine, settings).expect("scf");
    let occupied = (mol.n_electrons().expect("electrons") / 2) as usize;
    let eri = scf.eri.as_ref().expect("integrals kept");
    let mp2 = mp2::run_exact(
        ctx,
        eri,
        &scf.coefficients,
        &scf.orbital_energies,
        occupied,
        Mp2Settings::default(),
    )
    .expect("mp2");
    (scf.energy_total, scf.energy_total + mp2.correlation, scf)
}

fn main() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    for &(label, text) in SPECIES {
        let mol = molecule(text);
        println!("{label}");
        for name in ["STO-3G", "3-21G", "6-31G", "def2-SVP", "cc-pVDZ"] {
            let plan = Plan::new(name, &mol).expect("plan");
            let (hf_pub, mp2_pub, _) = energies(&ctx, &mol, &engine, name);
            let adapted = basis_adapt::run(
                &ctx,
                &mol,
                name,
                &engine,
                &Options {
                    primitive_bound: false,
                    ..Options::default()
                },
            )
            .expect("adapt");
            let (hf_ad, mp2_ad, _) = energies(&ctx, &mol, &engine, &adapted.name);
            // The primitives: RHF, MP2, and the MP2 natural orbitals.
            let (hf_prim, mp2_prim, scf) = energies(&ctx, &mol, &engine, plan.primitive_name());
            let occupied = (mol.n_electrons().expect("electrons") / 2) as usize;
            let naturals = active::natural_orbitals(
                &ctx,
                scf.eri.as_ref().expect("kept"),
                &scf.coefficients,
                &scf.orbital_energies,
                occupied,
            )
            .expect("naturals");
            let n = scf.coefficients.rows();
            let mut density = Matrix::zeros(n, n);
            for (k, &occupation) in naturals.occupations.iter().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        let value = density.get(i, j)
                            + occupation
                                * naturals.coefficients.get(i, k)
                                * naturals.coefficients.get(j, k);
                        density.set(i, j, value);
                    }
                }
            }
            let overlap = engine
                .one_electron(
                    &ctx,
                    &mol,
                    plan.primitive(),
                    OneElectronOperator::Overlap,
                    Derivative::Value,
                )
                .expect("overlap");
            let metrics = plan.metrics(&overlap).expect("metrics");
            let coefficients = plan.natural(&ctx, &density, &metrics).expect("natural");
            let file = plan.file(&coefficients, "mp2-natural probe").expect("file");
            let natural_name = library::register_derived(&file.text).expect("register");
            let (hf_nat, mp2_nat, _) = energies(&ctx, &mol, &engine, &natural_name);
            println!(
                "  {name:9} HF  pub {hf_pub:.6}  hf-adapted {:+8.3}  natural {:+8.3}  primitive {:+8.3} mEh",
                (hf_ad - hf_pub) * 1e3,
                (hf_nat - hf_pub) * 1e3,
                (hf_prim - hf_pub) * 1e3
            );
            println!(
                "  {:9} MP2 pub {mp2_pub:.6}  hf-adapted {:+8.3}  natural {:+8.3}  primitive {:+8.3} mEh",
                "",
                (mp2_ad - mp2_pub) * 1e3,
                (mp2_nat - mp2_pub) * 1e3,
                (mp2_prim - mp2_pub) * 1e3
            );
        }
    }
}
