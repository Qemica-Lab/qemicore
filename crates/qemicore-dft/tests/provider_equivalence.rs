//! Kohn–Sham runs on a supplied interaction.
//!
//! Two statements. A supplied interaction that is the native dense integrals
//! gives `rhf::run_with` and `uhf::run_with` back **to the bit** for a hybrid
//! functional — the driver scales the provider's exchange by the functional's
//! fraction in the same operation it scales the native one. And a hybrid
//! functional on the screened direct build lands within the propagated bound
//! of the unscreened energy functional at its own density, assembled here
//! from four-index sums and one evaluation of the quadrature.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::Pbe0;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::screening::DensityScreening;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::provider::{self, Capabilities, Exchange, Interaction, screened};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};
use qemicore_tensor::dense::Matrix;

const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [0.0, 0.757, 0.587]),
    ("H", [0.0, -0.757, 0.587]),
];

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, r)| Atom::new(s, Point::angstrom(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// The native integrals as the native preparation builds them: in the
/// engine's packed storage, which is what a `FockBuild::Dense` run contracts.
fn dense(basis: &BasisSet) -> Repulsion {
    Repulsion::Packed(
        MdEngine::new()
            .eri_packed(&Ctx::new(), basis, Screening::default(), Derivative::Value)
            .expect("integrals")
            .expect("the native engine has packed storage"),
    )
}

fn native(provider: &Repulsion) -> Interaction<'_> {
    Interaction {
        provider,
        identity: "native dense",
        capabilities: Capabilities {
            exchange: Exchange::Bare,
            response: true,
            native_kernel: true,
        },
        workspace_bytes: 0,
    }
}

fn functional(mol: &Molecule, basis: &BasisSet, functional: Box<dyn Functional>) -> XcContribution {
    XcContribution::new(&Ctx::new(), mol, basis, functional, GridSettings::coarse())
        .expect("contribution")
}

fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!(a.as_slice().len(), b.as_slice().len());
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

#[test]
fn hybrid_kohn_sham_on_the_native_integrals_is_the_native_run_to_the_bit() {
    let engine = MdEngine::new();
    let mol = molecule(&WATER, 0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let b3lyp = functional(&mol, &basis, Box::new(B3lyp));
    let mut newton = ScfSettings::default();
    newton.second_order.mode = SecondOrderMode::Always;
    for (label, settings) in [("defaults", ScfSettings::default()), ("newton", newton)] {
        let want = rhf::run_with(&Ctx::new(), &mol, &basis, &engine, settings, Some(&b3lyp))
            .expect("native");
        let got = provider::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings,
            native(&integrals),
            Some(&b3lyp),
        )
        .expect("supplied");
        assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
        assert_eq!(got.scf.iterations, want.iterations, "{label}");
        assert_eq!(got.scf.residual.to_bits(), want.residual.to_bits());
        for (g, w) in got.scf.orbital_energies.iter().zip(&want.orbital_energies) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
        same_bits(&got.scf.coefficients, &want.coefficients);
        same_bits(&got.scf.density, &want.density);
        assert!(got.scf.stability.is_none() && want.stability.is_none());
        assert_eq!(got.provider.contribution, Some(b3lyp.name()));
        assert!((got.provider.exact_exchange - b3lyp.exact_exchange()).abs() < f64::EPSILON);
        println!(
            "RKS B3LYP water/STO-3G ({label}): E = {:.10} Eh, {} iterations, residual {:.2e}, \
             HOMO {:.8}; supplied path bitwise equal",
            want.energy_total,
            want.iterations,
            want.residual,
            want.homo().expect("homo")
        );
    }

    let cation = molecule(&WATER, 1, 2);
    let pbe0 = functional(&cation, &basis, Box::new(Pbe0));
    let settings = ScfSettings::default();
    let want = uhf::run_with(&Ctx::new(), &cation, &basis, &engine, settings, Some(&pbe0))
        .expect("native");
    let got = provider::run_uhf(
        &Ctx::new(),
        &cation,
        &basis,
        &engine,
        settings,
        native(&integrals),
        Some(&pbe0),
    )
    .expect("supplied");
    assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
    assert_eq!(got.scf.iterations, want.iterations);
    assert_eq!(got.scf.residual.to_bits(), want.residual.to_bits());
    for (g, w) in [(&got.scf.alpha, &want.alpha), (&got.scf.beta, &want.beta)] {
        for (x, y) in g.orbital_energies.iter().zip(&w.orbital_energies) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        same_bits(&g.coefficients, &w.coefficients);
    }
    println!(
        "UKS PBE0 water+/STO-3G: E = {:.10} Eh, {} iterations, residual {:.2e}; supplied path \
         bitwise equal",
        want.energy_total, want.iterations, want.residual
    );
}

/// `Tr[P h] + ½ Σ (P_ab P_cd − ½ a P_ac P_bd)(ab|cd) + E_nn`, by four-index
/// sums: the Kohn–Sham energy without its exchange-correlation term.
fn two_electron_energy(mol: &Molecule, basis: &BasisSet, p: &Matrix<f64>, fraction: f64) -> f64 {
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let one = |operator| {
        engine
            .one_electron(&ctx, mol, basis, operator, Derivative::Value)
            .expect("one-electron")
    };
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core");
    let eri = engine
        .eri_dense(&ctx, basis, Screening { threshold: 0.0 }, Derivative::Value)
        .expect("integrals");
    let mut energy = mol.nuclear_repulsion().expect("repulsion");
    for a in 0..n {
        for b in 0..n {
            energy += p.get(a, b) * h.get(a, b);
            for c in 0..n {
                for d in 0..n {
                    energy += (0.5 * p.get(a, b) * p.get(c, d)
                        - 0.25 * fraction * p.get(a, c) * p.get(b, d))
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    energy
}

#[test]
fn hybrid_kohn_sham_on_the_screened_direct_build_lies_within_its_bound() {
    let engine = MdEngine::new();
    let mut atoms = WATER.to_vec();
    atoms.extend(WATER.iter().map(|(s, r)| (*s, [r[0] + 6.0, r[1], r[2]])));
    let mol = molecule(&atoms, 0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let b3lyp = functional(&mol, &basis, Box::new(B3lyp));
    let fraction = b3lyp.exact_exchange();
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;

    let unscreened =
        rhf::run_with(&Ctx::new(), &mol, &basis, &engine, settings, Some(&b3lyp)).expect("dense");
    let run = screened::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings,
        DensityScreening { threshold: 1e-9 },
        Some(&b3lyp),
    )
    .expect("screened");
    let state = &run.outcome.scf;
    let quadrature = b3lyp
        .evaluate(&Ctx::new(), &Density::Restricted(&state.density))
        .expect("quadrature")
        .energy;
    let at_density = two_electron_energy(&mol, &basis, &state.density, fraction) + quadrature;
    let error = (state.energy_total - at_density).abs();
    let converged = (state.energy_total - unscreened.energy_total).abs();
    println!(
        "RKS B3LYP (H2O)2/STO-3G, screened direct at 1e-9: {} iterations (dense {}), {} of {} \
         quartet tests digested into K; |E - E_unscreened[P]| = {error:.2e}, \
         |E - E_converged| = {converged:.2e}, bound {:.2e} Eh",
        state.iterations,
        unscreened.iterations,
        run.screening.ledger.counts.exchange,
        run.screening.ledger.counts.quartets,
        run.screening.energy_bound
    );
    assert!(run.screening.ledger.counts.exchange < run.screening.ledger.counts.quartets);
    assert!(run.screening.energy_bound > 0.0);
    assert!(error <= run.screening.energy_bound + 1e-10, "{error:e}");
    assert!(
        converged <= run.screening.energy_bound + 1e-7,
        "{converged:e}"
    );
    assert!((run.outcome.provider.exact_exchange - fraction).abs() < f64::EPSILON);
    assert!(run.outcome.provider.native_kernel);
    assert!(
        run.outcome
            .provider
            .identity
            .contains("density-weighted Schwarz screening")
    );
}
