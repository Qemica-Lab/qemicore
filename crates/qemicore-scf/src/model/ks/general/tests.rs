//! A zero contribution with full exact exchange is Hartree–Fock: the
//! general-model KS solve and gradient reproduce the general HF ones on HI
//! (def2-SVP with the def2 ECP on iodine). Tiny systems only.

use super::*;
use crate::{
    fock::{Density, Evaluated},
    model::{
        general::{self as hf, Guess},
        ks::gradient::{NuclearContribution, NuclearTerms},
    },
};
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_mol::{Atom, Point};

/// A contribution that contributes nothing and keeps full exact exchange
/// (in a module so it is a test fixture, not a method, to the card gate).
mod zero {
    use super::*;

    pub(super) struct Zero;
    impl FockContribution for Zero {
        fn name(&self) -> &'static str {
            "zero"
        }
        fn evaluate(&self, ctx: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            ctx.check_cancelled()?;
            Ok(Evaluated {
                energy: 0.,
                fock: None,
            })
        }
    }
    impl NuclearContribution for Zero {
        fn nuclear_terms(&self, _: &Ctx, p: [&Matrix<f64>; 2]) -> Result<NuclearTerms> {
            let atoms = 2;
            assert_eq!(p[0].rows(), p[1].rows());
            Ok(NuclearTerms {
                energy: 0.,
                gradient: vec![[0.; 3]; atoms],
            })
        }
    }
}
use zero::Zero;

fn hi(charge: i32, mult: u32) -> Molecule {
    Molecule::new(
        vec![
            Atom {
                z: 1,
                position: Point::bohr(0.1, -0.2, 0.05),
            },
            Atom {
                z: 53,
                position: Point::bohr(0.0, 0.3, 3.04),
            },
        ],
        charge,
        mult,
    )
    .unwrap()
}

fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn settings(guess: Guess) -> Settings {
    Settings {
        model: hf::Settings {
            scf: crate::model::Settings {
                convergence: 1e-10,
                max_iterations: 128,
                ..crate::model::Settings::default()
            },
            quadrature: general::Settings::default(),
            guess,
        },
        ..Settings::default()
    }
}

#[test]
fn zero_contribution_is_general_hartree_fock() {
    let ctx = Ctx::new();
    for guess in [Guess::Core, Guess::Sad] {
        let mol = hi(0, 1);
        let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
        let sites = sites(&pair);
        let s = settings(guess);
        let ks = run(&ctx, &mol, pair.basis(), &sites, s, Spin::Restricted, &Zero).unwrap();
        let rhf = hf::run_rhf(&ctx, &mol, pair.basis(), &sites, s.model).unwrap();
        let (a, b) = (ks.energy_total(), rhf.scf.energy_total);
        assert!((a - b).abs() < 1e-10, "{guess:?}: {a} vs {b}");
        assert_eq!(ks.general().unwrap().guess, guess);
        assert_eq!(ks.occupation(), pair.occupation());
        assert_eq!(ks.model().refinement.len(), 1);
        // The cation: unrestricted KS with no contribution is UHF.
        let cation = hi(1, 2);
        let pair = ecp_library::build(&ctx, "def2-SVP", &cation).unwrap();
        let sites = self::sites(&pair);
        let ks = run(
            &ctx,
            &cation,
            pair.basis(),
            &sites,
            s,
            Spin::Unrestricted,
            &Zero,
        )
        .unwrap();
        let uhf = hf::run_uhf(&ctx, &cation, pair.basis(), &sites, s.model).unwrap();
        let (a, b) = (ks.energy_total(), uhf.energy_total());
        assert!((a - b).abs() < 1e-9, "{guess:?} cation: {a} vs {b}");
        assert!((ks.s_squared() - uhf.s_squared()).abs() < 1e-7);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn zero_contribution_gradient_is_the_general_hf_gradient() {
    let ctx = Ctx::new();
    let mol = hi(0, 1);
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let sites = sites(&pair);
    let got = gradient::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        gradient::Settings::default(),
        Spin::Restricted,
        &Zero,
    )
    .unwrap();
    let want = hf::gradient_rhf(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        general::Settings::default(),
    )
    .unwrap();
    for (g, w) in got.gradient.iter().zip(&want.gradient) {
        for axis in 0..3 {
            assert!((g[axis] - w[axis]).abs() < 1e-9, "{g:?} vs {w:?}");
        }
    }
    let total = got.reference.energy_total() - want.reference.scf.energy_total;
    assert!(total.abs() < 1e-9, "{total:e}");
    // The valence guess is an energy control only.
    let mut sad = gradient::Settings::default();
    sad.ks.model.guess = Guess::Sad;
    let error =
        gradient::work_plan(&ctx, &mol, pair.basis(), &sites, sad, Spin::Restricted).unwrap_err();
    assert!(error.to_string().contains("core guess"), "{error}");
    drop((got, want));
    drop(sites);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn plans_refuse_impossible_valence_populations() {
    let ctx = Ctx::new();
    let mol = hi(0, 1);
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let sites = sites(&pair);
    let plan = work_plan(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        Settings::default(),
        Spin::Restricted,
    )
    .unwrap();
    assert_eq!(plan.occupation, pair.occupation());
    assert_eq!(plan.functions, pair.basis().n_functions());
    assert_eq!(plan.eri_bytes, 8 * (plan.functions as u64).pow(4));
    let doublet = hi(1, 2);
    let open = ecp_library::build(&ctx, "def2-SVP", &doublet).unwrap();
    assert!(
        work_plan(
            &ctx,
            &doublet,
            open.basis(),
            &self::sites(&open),
            Settings::default(),
            Spin::Restricted,
        )
        .is_err()
    );
    let shifted = Settings {
        level_shift: 2.0,
        ..Settings::default()
    };
    assert!(work_plan(&ctx, &mol, pair.basis(), &sites, shifted, Spin::Restricted).is_err());
}
