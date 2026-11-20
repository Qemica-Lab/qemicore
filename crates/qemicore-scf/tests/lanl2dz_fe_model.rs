//! Published transition-metal parameters; native consistency is not accuracy.
#[path = "lanl2dz_fe_model/determinism.rs"]
mod determinism;
#[path = "../../qemicore-ints/tests/fixtures/lanl2dz_fe.rs"]
mod fixture;
#[path = "lanl2dz_fe_model/gradient.rs"]
mod gradient;
#[path = "lanl2dz_fe_model/initial.rs"]
mod initial;

use qemicore_basis::{BasisSet, ecp::SemilocalEcp};
use qemicore_common::{ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::{Molecule, Point};
use qemicore_scf::{
    model::{self, extended},
    rohf::Convention,
};
use qemicore_tensor::dense::Matrix;

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};
fn settings() -> extended::Settings {
    extended::Settings {
        envelope: ENVELOPE,
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..Default::default()
        },
    }
}
fn sites(models: &[SemilocalEcp]) -> Vec<Site<'_>> {
    models
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}
fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    (0..a.rows())
        .flat_map(|i| (0..a.cols()).map(move |j| a.get(i, j) * b.get(j, i)))
        .sum()
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:e} != {b:e}; tolerance {tolerance:e}"
    );
}
fn check(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    terms: &analytic::Terms,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    total: f64,
) {
    let one = |op| {
        MdEngine
            .one_electron(ctx, mol, basis, op, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &terms.hamiltonian.attraction)
        .unwrap();
    for (p, electrons) in [
        (alpha, terms.hamiltonian.occupation.alpha),
        (beta, terms.hamiltonian.occupation.beta),
    ] {
        close(
            trace(p, &s),
            f64::from(u32::try_from(electrons).unwrap()),
            1e-9,
        );
        assert!(
            p.matmul(&s)
                .unwrap()
                .matmul(p)
                .unwrap()
                .axpy(-1., p)
                .unwrap()
                .norm()
                < 1e-8
        );
    }
    let p = alpha.axpy(1., beta).unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let mut energy = terms.hamiltonian.nuclear_repulsion + trace(&p, &h);
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    energy += 0.5
                        * (p.get(a, b) * p.get(c, d)
                            - alpha.get(a, c) * alpha.get(b, d)
                            - beta.get(a, c) * beta.get(b, d))
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    close(energy, total, 2e-9);
}
fn families(mol: &Molecule, basis: &BasisSet, models: &[SemilocalEcp]) {
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::SOURCES[0].contains("10.1063/1.448975"));
    assert!(fixture::SOURCES[1].contains("10.1063/1.448800"));
    let ctx = Ctx::new();
    let sites = sites(models);
    {
        let u = extended::run_uhf(&ctx, mol, basis, &sites, settings())
            .unwrap()
            .result;
        assert!(u.residual() < 1e-11);
        assert_eq!(u.budget().basis(), None);
        assert!(!u.budget().terms.is_empty() && !u.budget().omitted.is_empty());
        assert!(
            u.budget()
                .terms
                .iter()
                .all(|t| t.basis == ConfidenceBasis::Heuristic)
        );
        check(
            &ctx,
            mol,
            basis,
            u.model(),
            &u.alpha().density,
            &u.beta().density,
            u.energy_total(),
        );
        eprintln!(
            "UHF atoms={} E={:.15} residual={:e}",
            mol.len(),
            u.energy_total(),
            u.residual()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = extended::run_rohf(&ctx, mol, basis, &sites, settings(), convention)
            .unwrap()
            .result;
        assert!(r.residual() < 1e-11);
        assert_eq!(r.convention(), convention);
        assert_eq!(r.budget().basis(), None);
        assert!(!r.budget().terms.is_empty() && !r.budget().omitted.is_empty());
        assert!(
            r.budget()
                .terms
                .iter()
                .all(|t| t.basis == ConfidenceBasis::Heuristic)
        );
        check(
            &ctx,
            mol,
            basis,
            r.model(),
            r.density_alpha(),
            r.density_beta(),
            r.energy_total(),
        );
        eprintln!(
            "ROHF {convention:?} atoms={} E={:.15} residual={:e}",
            mol.len(),
            r.energy_total(),
            r.residual()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn iron_quintet_spin_densities_and_energies_reconstruct() {
    let (mol, basis) = fixture::atom(26);
    families(&mol, &basis, &[fixture::potential(26)]);
}

#[test]
fn fecl_sextet_spin_densities_and_energies_reconstruct() {
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    families(
        &mol,
        &basis,
        &[fixture::potential(26), fixture::potential(17)],
    );
}
