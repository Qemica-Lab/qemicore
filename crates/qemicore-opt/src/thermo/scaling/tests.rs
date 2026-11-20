#![allow(
    clippy::float_cmp,
    reason = "rows are compared bit for bit with the values printed by the sources"
)]

use super::*;
use crate::thermo::{self, EntropyModel};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_mol::symmetry::MolecularGroup;
use qemicore_mol::{Atom, Molecule, Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.017_886)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.432_468, 1.219_368)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.432_468, 1.219_368)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

/// Rows pinned against the sources as read: CCCBDB HF/6-31G* 0.899 ±
/// 0.025 (272 molecules, 2739 vibrations) and Kesharwani et al. B3LYP/
/// def2-TZVP (Table 1 1.0044, Table 2 26.76, Table 3 0.9671, Table 4 19.65,
/// Table 5 0.9896, Table 6 0.092).
#[test]
fn lookup_finds_the_transcribed_rows_under_common_spellings() {
    let hf = lookup("hf", "6-31G(d)");
    assert_eq!(hf.len(), 1);
    assert_eq!(hf[0].source, Source::Cccbdb);
    assert_eq!(
        hf[0].fundamental,
        Some(Factor {
            value: 0.899,
            uncertainty: Uncertainty::Relative(0.025)
        })
    );
    assert!(hf[0].zero_point.is_none() && hf[0].harmonic.is_none());

    let b3 = lookup("B3LYP", "def2-TZVP");
    assert_eq!(b3.len(), 1);
    let e = b3[0];
    assert_eq!(e.source, Source::KesharwaniBrauerMartin2015);
    assert_eq!(e.harmonic.unwrap().value, 1.0044);
    assert_eq!(
        e.harmonic.unwrap().uncertainty,
        Uncertainty::WavenumberRmsd(26.76)
    );
    assert_eq!(e.fundamental.unwrap().value, 0.9671);
    assert_eq!(
        e.fundamental.unwrap().uncertainty,
        Uncertainty::WavenumberRmsd(19.65)
    );
    assert_eq!(e.zero_point.unwrap().value, 0.9896);
    assert_eq!(
        e.zero_point.unwrap().uncertainty,
        Uncertainty::ZeroPointRmsdKcalMol(0.092)
    );

    // Both sources have B3LYP/6-31G(d); both rows come back, CCCBDB first.
    let both = lookup("b3lyp", "6-31g*");
    assert_eq!(both.len(), 2);
    assert_eq!(both[0].fundamental.unwrap().value, 0.960);
    assert_eq!(both[1].fundamental.unwrap().value, 0.9636);
    assert_eq!(
        lookup("ωB97X-D", "def2-tzvp")[0].zero_point.unwrap().value,
        0.9791
    );
    assert!(lookup("CCSD(T)", "def2-TZVP").is_empty(), "never inferred");
    // Every row is a plausible multiplier with a positive spread.
    for e in TABLE {
        for f in [e.harmonic, e.fundamental, e.zero_point]
            .into_iter()
            .flatten()
        {
            assert!((0.8..1.05).contains(&f.value), "{e:?}");
            let spread = match f.uncertainty {
                Uncertainty::Relative(x)
                | Uncertainty::WavenumberRmsd(x)
                | Uncertainty::ZeroPointRmsdKcalMol(x) => x,
            };
            assert!(spread > 0.0, "{e:?}");
        }
    }
}

#[test]
fn applying_a_row_sets_only_the_scales() {
    let base = thermo::Conditions {
        temperature: 350.0,
        entropy_model: EntropyModel::QuasiRrho,
        ..thermo::Conditions::default()
    };
    let kbm = lookup("B3LYP", "def2-TZVP")[0].conditions(base).unwrap();
    assert_eq!(kbm.frequency_scale, 0.9671);
    assert_eq!(kbm.zpe_scale, Some(0.9896));
    assert_eq!(
        (kbm.temperature, kbm.entropy_model),
        (350.0, EntropyModel::QuasiRrho)
    );
    let nist = lookup("HF", "STO-3G")[0].conditions(base).unwrap();
    assert_eq!((nist.frequency_scale, nist.zpe_scale), (0.817, None));
}

/// A CCCBDB relative spread moved coherently on every mode is the same as
/// moving the factor itself by `u`, so the linear-sum (`bound`) budget must
/// equal a finite difference of the full thermochemistry in the factor.
#[test]
fn the_correlated_budget_is_the_derivative_in_the_factor() {
    let ctx = Ctx::new();
    let raw = [-200.0, 1800.0, 4100.0];
    let entry = lookup("HF", "6-31G*")[0];
    for model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
        let conditions = entry
            .conditions(thermo::Conditions {
                entropy_model: model,
                ..thermo::Conditions::default()
            })
            .unwrap();
        let budget = propagate(entry, &raw, &conditions).unwrap();
        let at = |c: f64| {
            thermo::run(
                &ctx,
                &water(),
                MolecularGroup::Cnv(2),
                &raw,
                1,
                thermo::Conditions {
                    frequency_scale: c,
                    ..conditions
                },
            )
            .unwrap()
        };
        let (h, u) = (1e-4, 0.025);
        let (up, down) = (at(0.899 + h), at(0.899 - h));
        let derivative = |a: f64, b: f64| (a - b).abs() / (2.0 * h) * u;
        for (bound, expected) in [
            (
                budget.zero_point_energy.bound,
                derivative(up.zero_point_energy, down.zero_point_energy),
            ),
            (
                budget.enthalpy.bound,
                derivative(up.enthalpy, down.enthalpy),
            ),
            (
                budget.entropy.bound,
                derivative(up.entropy.total(), down.entropy.total()),
            ),
            (budget.gibbs.bound, derivative(up.gibbs, down.gibbs)),
        ] {
            let bound = bound.unwrap();
            assert!(
                (bound / expected - 1.0).abs() < 1e-5,
                "{model:?} {bound:e} {expected:e}"
            );
        }
        // ZPE of linear sum: u times the unscaled ZPE, analytically.
        let zpe = 0.5 * (1800.0 + 4100.0) / WAVENUMBERS_PER_HARTREE;
        assert!((budget.zero_point_energy.bound.unwrap() - u * zpe).abs() < 1e-15);
        assert!(budget.gibbs.sigma.unwrap() < budget.gibbs.bound.unwrap());
    }
}

/// A row with a ZPVE spread puts exactly that spread on the ZPE, and the
/// frequency spread reaches the thermal and entropy terms only.
#[test]
fn a_zero_point_rmsd_replaces_the_frequency_spread_on_the_zpe() {
    let entry = lookup("B2PLYP", "def2-TZVP")[0];
    let conditions = entry.conditions(thermo::Conditions::default()).unwrap();
    let raw = [150.0, 1700.0, 3800.0];
    let budget = propagate(entry, &raw, &conditions).unwrap();
    let zpe = 0.065 * HARTREE_PER_KCAL_MOL;
    assert_eq!(budget.zero_point_energy.sigma, Some(zpe));
    assert_eq!(budget.zero_point_energy.bound, Some(zpe));
    let thermal = budget.thermal.sigma.unwrap();
    let enthalpy = budget.enthalpy.sigma.unwrap();
    assert!((enthalpy - thermal.hypot(zpe)).abs() < 1e-18);
    assert!(budget.entropy.sigma.unwrap() > 0.0);
    // Combining with another budget adds sigma in quadrature, bounds linearly.
    let twice = combine(&budget, &budget);
    assert!((twice.gibbs.sigma.unwrap() - budget.gibbs.sigma.unwrap() * 2f64.sqrt()).abs() < 1e-18);
    assert!((twice.gibbs.bound.unwrap() - 2.0 * budget.gibbs.bound.unwrap()).abs() < 1e-18);
}

/// The per-mode budget is the per-mode derivative of the full
/// thermochemistry, under every enthalpy model: each mode's raw wavenumber
/// is moved alone by central differences and `Σ |∂X/∂ν_i| σ_i` must equal
/// the linear-sum `bound`. Under Li et al. eq 4 the energy carries the
/// *damped* zero-point level, so a budget built from the reported ZPE's
/// derivative would be wrong on the soft mode.
#[test]
fn the_per_mode_budget_follows_every_enthalpy_model() {
    let ctx = Ctx::new();
    let raw = [150.0, 1800.0, 4100.0];
    let entry = lookup("HF", "6-31G*")[0];
    for model in [
        thermo::EnthalpyModel::Harmonic,
        thermo::EnthalpyModel::HeadGordon,
        thermo::EnthalpyModel::HeadGordonUndampedZpe,
    ] {
        let conditions = entry
            .conditions(thermo::Conditions {
                enthalpy_model: model,
                ..thermo::Conditions::default()
            })
            .unwrap();
        let budget = propagate(entry, &raw, &conditions).unwrap();
        let at = |modes: &[f64]| {
            thermo::run(&ctx, &water(), MolecularGroup::Cnv(2), modes, 1, conditions).unwrap()
        };
        let h = 1e-3;
        let (mut enthalpy, mut gibbs) = (0.0, 0.0);
        for i in 0..raw.len() {
            let (mut up, mut down) = (raw, raw);
            up[i] += h;
            down[i] -= h;
            let (a, b) = (at(&up), at(&down));
            let sigma = 0.025 * raw[i] / 0.899;
            enthalpy += ((a.enthalpy - b.enthalpy) / (2.0 * h)).abs() * sigma;
            gibbs += ((a.gibbs - b.gibbs) / (2.0 * h)).abs() * sigma;
        }
        for (bound, expected) in [
            (budget.enthalpy.bound.unwrap(), enthalpy),
            (budget.gibbs.bound.unwrap(), gibbs),
        ] {
            assert!(
                (bound / expected - 1.0).abs() < 1e-6,
                "{model:?} {bound:e} {expected:e}"
            );
        }
    }
}
