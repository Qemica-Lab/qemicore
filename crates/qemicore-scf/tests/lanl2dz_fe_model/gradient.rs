use super::{
    BasisSet, Convention, Ctx, ENVELOPE, Matrix, Molecule, Point, SemilocalEcp, close, extended,
    fixture, settings, sites,
};
use qemicore_scf::model::extended::gradient;

fn controls() -> gradient::Settings {
    gradient::Settings {
        envelope: ENVELOPE,
        ..Default::default()
    }
}

struct State {
    energy: f64,
    gradient: Vec<[f64; 3]>,
    coefficients: Option<Matrix<f64>>,
    density: Matrix<f64>,
}

fn full(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    models: &[SemilocalEcp],
    convention: Option<Convention>,
) -> State {
    let sites = sites(models);
    let state = if let Some(convention) = convention {
        let result = gradient::rohf(ctx, mol, basis, &sites, controls(), convention)
            .unwrap()
            .result;
        assert!(
            result
                .energy_consistency_change
                .iter()
                .flatten()
                .all(|x| *x < 1e-8)
        );
        assert!(ctx.memory().used() >= 16 << 20);
        State {
            energy: result.reference.energy_total(),
            gradient: result.gradient.clone(),
            coefficients: Some(result.reference.coefficients().clone()),
            density: result
                .reference
                .density_alpha()
                .axpy(1., result.reference.density_beta())
                .unwrap(),
        }
    } else {
        let result = gradient::uhf(ctx, mol, basis, &sites, controls())
            .unwrap()
            .result;
        assert!(
            result
                .energy_consistency_change
                .iter()
                .flatten()
                .all(|x| *x < 1e-8)
        );
        assert!(ctx.memory().used() >= 16 << 20);
        State {
            energy: result.reference.energy_total(),
            gradient: result.gradient.clone(),
            coefficients: None,
            density: result
                .reference
                .alpha()
                .density
                .axpy(1., &result.reference.beta().density)
                .unwrap(),
        }
    };
    assert_eq!(ctx.memory().used(), 0);
    state
}

// Continuous near-identity metric transport, independent of the SCF eigensolver.
// This is test setup, not hidden repair by the production seeded API.
fn transported(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, c: &Matrix<f64>) -> Matrix<f64> {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    let s = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let delta = c
        .transpose()
        .matmul(&s)
        .unwrap()
        .matmul(c)
        .unwrap()
        .axpy(-1., &Matrix::identity(c.cols()))
        .unwrap();
    assert!(delta.norm() < 0.01);
    let mut correction = Matrix::identity(c.cols());
    let mut power = Matrix::identity(c.cols());
    let mut coefficient = 1.;
    for order in 1..=12 {
        power = power.matmul(&delta).unwrap();
        coefficient *= (-0.5 - f64::from(order - 1)) / f64::from(order);
        correction = correction.axpy(coefficient, &power).unwrap();
    }
    let c = c.matmul(&correction).unwrap();
    assert!(
        c.transpose()
            .matmul(&s)
            .unwrap()
            .matmul(&c)
            .unwrap()
            .axpy(-1., &Matrix::identity(c.cols()))
            .unwrap()
            .norm()
            < 1e-11
    );
    c
}

fn energy(ctx: &Ctx, distance: f64, convention: Option<Convention>, reference: &State) -> f64 {
    let (mol, basis) = fixture::molecule(distance, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    let sites = sites(&models);
    if let Some(convention) = convention {
        let seed = transported(ctx, &mol, &basis, reference.coefficients.as_ref().unwrap());
        let got =
            extended::run_rohf_with_guess(ctx, &mol, &basis, &sites, settings(), convention, &seed)
                .unwrap()
                .result;
        assert_eq!(got.initial_orbitals_hash().unwrap().len(), 64);
        let density = got.density_alpha().axpy(1., got.density_beta()).unwrap();
        assert!(
            density.axpy(-1., &reference.density).unwrap().norm() < 0.05,
            "reconvergence changed the occupied branch"
        );
        let h = distance - 4.5;
        close(
            got.energy_total(),
            reference.energy + reference.gradient[1][2] * h,
            h * h + 1e-8,
        );
        got.energy_total()
    } else {
        extended::run_uhf(ctx, &mol, &basis, &sites, settings())
            .unwrap()
            .result
            .energy_total()
    }
}

fn molecular(convention: Option<Convention>) {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    let reference = full(&ctx, &mol, &basis, &models, convention);
    let g = &reference.gradient;
    close(
        reference.energy,
        energy(&ctx, 4.5, convention, &reference),
        2e-9,
    );
    assert_eq!(g.len(), 2);
    assert!(g[1][2].abs() > 1e-4);
    for (&a, &b) in g[0].iter().zip(&g[1]) {
        close(a + b, 0., 2e-8);
    }
    for row in g {
        close(row[0], 0., 2e-8);
        close(row[1], 0., 2e-8);
    }
    for step in [4e-4, 2e-4] {
        let difference = (energy(&ctx, 4.5 + step, convention, &reference)
            - energy(&ctx, 4.5 - step, convention, &reference))
            / (2. * step);
        close(difference, g[1][2], 3e-6);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fecl_uhf_stationary_gradient_matches_two_step_energies() {
    molecular(None);
}
#[test]
fn fecl_roothaan_stationary_gradient_matches_two_step_energies() {
    molecular(Some(Convention::Roothaan));
}
#[test]
fn fecl_davidson_stationary_gradient_matches_two_step_energies() {
    molecular(Some(Convention::Davidson));
}

#[test]
fn iron_full_spin_gradients_vanish_under_translation() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::atom(26);
    for convention in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let g = full(&ctx, &mol, &basis, &[fixture::potential(26)], convention).gradient;
        assert_eq!(g.len(), 1);
        assert!(g[0].iter().all(|x| x.abs() < 1e-10));
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelScf(Ctx);
impl qemicore_common::ctx::ProgressSink for CancelScf {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if matches!(
            event.detail,
            qemicore_common::ctx::Detail::ScfIteration { .. }
        ) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn iron_native_failures_refund_parent_and_gradient_owners() {
    let (mol, basis) = fixture::atom(26);
    let models = [fixture::potential(26)];
    let sites = sites(&models);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let parent = ctx.reserve_memory((128 << 20) - 1).unwrap();
    let error = gradient::uhf(&ctx, &mol, &basis, &sites, controls()).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), (128 << 20) - 1);
    drop(parent);
    assert_eq!(ctx.memory().used(), 0);
    let mut short = settings();
    short.scf.max_iterations = 1;
    assert_eq!(
        extended::run_uhf(&ctx, &mol, &basis, &sites, short)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
    // Cancellation must reach SCF, independently of the low-memory probe.
    let ctx = Ctx::new();
    let ctx = ctx
        .clone()
        .with_progress(std::sync::Arc::new(CancelScf(ctx)));
    assert_eq!(
        gradient::uhf(&ctx, &mol, &basis, &sites, controls())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
}
