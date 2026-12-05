//! Independent polynomial quadrature and unchanged native molecular consumers.
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_dft::{
    basis_eval::Gaussian,
    functional::{
        Density, Functional, Value,
        lda::Svwn,
        pbe::{Pbe, Pbe0},
    },
    grid::{GridSettings, MolecularGrid},
    xc::{
        XcIntegrator, XcValue,
        sampled::{self, Integrator},
    },
};
use qemicore_scf::fock::{Density as SpinDensity, FockContribution};
use qemicore_tensor::{basis::Basis, dense::Matrix, quadrature::gauss_legendre};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct Polynomial {
    calls: AtomicUsize,
    bad: bool,
    extra: u64,
    retained: Mutex<Option<Ctx>>,
    retain: bool,
}
impl Basis for Polynomial {
    type Value = f64;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&"1,x", "test-polynomial/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        values: &mut [f64],
        gradients: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let _workspace = if self.extra > 0 {
            Some(ctx.reserve_memory(self.extra)?)
        } else {
            None
        };
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.retain {
            *self.retained.lock().unwrap() = Some(ctx.clone());
        }
        values[0] = if self.bad { f64::NAN } else { 1. };
        values[1] = p[0].as_bohr();
        if let Some(g) = gradients {
            g.fill(0.);
            g[3] = 1.;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct FunctionalPolynomial(bool);
impl Functional for FunctionalPolynomial {
    fn linearize(
        &self,
        d: &Density,
        delta: &Density,
    ) -> Result<qemicore_dft::functional::kernel::LinearizedValue> {
        Ok(qemicore_dft::functional::kernel::LinearizedValue {
            potential: self.evaluate(d),
            change: Value {
                e: (2. * d.rho_alpha + 0.3 * d.rho_beta) * delta.rho_alpha
                    + (2. * d.rho_beta + 0.3 * d.rho_alpha) * delta.rho_beta
                    + if self.0 {
                        0.4 * (delta.sigma_aa + delta.sigma_bb) + 0.2 * delta.sigma_ab
                    } else {
                        0.
                    },
                v_rho_alpha: 2. * delta.rho_alpha + 0.3 * delta.rho_beta,
                v_rho_beta: 2. * delta.rho_beta + 0.3 * delta.rho_alpha,
                ..Value::default()
            },
        })
    }
    fn name(&self) -> &'static str {
        "independent-polynomial"
    }
    fn needs_gradient(&self) -> bool {
        self.0
    }
    fn evaluate(&self, d: &Density) -> Value {
        let (a, b) = (d.rho_alpha, d.rho_beta);
        let g = if self.0 { 1. } else { 0. };
        Value {
            e: a * a
                + b * b
                + 0.3 * a * b
                + g * (0.4 * (d.sigma_aa + d.sigma_bb) + 0.2 * d.sigma_ab),
            v_rho_alpha: 2. * a + 0.3 * b,
            v_rho_beta: 2. * b + 0.3 * a,
            v_sigma_aa: 0.4 * g,
            v_sigma_ab: 0.2 * g,
            v_sigma_bb: 0.4 * g,
        }
    }
}
fn grid(n: usize) -> (Vec<[Length; 3]>, Vec<f64>) {
    let (x, w) = gauss_legendre(n);
    (
        x.into_iter()
            .map(|x| [Length::bohr(x), Length::bohr(0.), Length::bohr(0.)])
            .collect(),
        w,
    )
}
fn densities() -> [Matrix<f64>; 2] {
    [vec![0.8, 0.1, 0.1, 0.4], vec![0.3, -0.04, -0.04, 0.2]]
        .map(|v| Matrix::from_col_major(2, 2, v).unwrap())
}
fn make(ctx: &Ctx, gga: bool) -> Integrator {
    let (p, w) = grid(5);
    Integrator::new(
        ctx,
        Box::new(FunctionalPolynomial(gga)),
        &Polynomial::default(),
        &p,
        &w,
        0,
    )
    .unwrap()
}
fn integrate_product(a: &[f64], b: &[f64]) -> f64 {
    let mut value = 0.;
    for (i, a) in a.iter().enumerate() {
        for (j, b) in b.iter().enumerate() {
            if (i + j) % 2 == 0 {
                value += a * b * 2. / ((i + j + 1) as f64);
            }
        }
    }
    value
}
fn oracle(a: &Matrix<f64>, b: &Matrix<f64>, gga: bool) -> f64 {
    let coefficients = |m: &Matrix<f64>| [m.get(0, 0), m.get(0, 1) + m.get(1, 0), m.get(1, 1)];
    let (a, b) = (coefficients(a), coefficients(b));
    let mut e =
        integrate_product(&a, &a) + integrate_product(&b, &b) + 0.3 * integrate_product(&a, &b);
    if gga {
        let (a, b) = ([a[1], 2. * a[2]], [b[1], 2. * b[2]]);
        e += 0.4 * (integrate_product(&a, &a) + integrate_product(&b, &b))
            + 0.2 * integrate_product(&a, &b);
    }
    e
}
fn bits(v: &XcValue) -> Vec<u64> {
    [v.energy, v.electrons]
        .into_iter()
        .chain(v.potential.alpha().as_slice().iter().copied())
        .chain(v.potential.beta().as_slice().iter().copied())
        .map(f64::to_bits)
        .collect()
}

#[test]
fn polynomial_lda_gga_energies_and_every_potential_entry_match_independent_integrals() {
    let ctx = Ctx::new();
    let [a, b] = densities();
    for gga in [false, true] {
        let xc = make(&ctx, gga);
        let value = xc.evaluate(&ctx, &a, &b).unwrap();
        assert!((value.energy - oracle(&a, &b, gga)).abs() < 2e-14);
        assert!((value.electrons - (2. * (0.8 + 0.3) + 2. / 3. * (0.4 + 0.2))).abs() < 2e-14);
        for spin in 0..2 {
            for i in 0..2 {
                for j in 0..2 {
                    for step in [1e-4, 5e-5] {
                        let mut plus = [a.clone(), b.clone()];
                        let mut minus = plus.clone();
                        plus[spin].set(i, j, plus[spin].get(i, j) + step);
                        minus[spin].set(i, j, minus[spin].get(i, j) - step);
                        let independent = (oracle(&plus[0], &plus[1], gga)
                            - oracle(&minus[0], &minus[1], gga))
                            / (2. * step);
                        let actual =
                            [value.potential.alpha(), value.potential.beta()][spin].get(i, j);
                        assert!((actual - independent).abs() < 2e-10, "spin {spin}, {i},{j}");
                    }
                }
            }
        }
        assert_eq!(
            bits(&xc.evaluate_closed(&ctx, &a).unwrap()),
            bits(&xc.evaluate(&ctx, &a, &a).unwrap())
        );
        let total = a.axpy(1., &a).unwrap();
        let fock = FockContribution::evaluate(&xc, &ctx, &SpinDensity::Restricted(&total)).unwrap();
        assert_eq!(
            fock.energy.to_bits(),
            xc.evaluate_closed(&ctx, &a).unwrap().energy.to_bits()
        );
    }
}

/// `got` and `want` agree to a rounding-size relative tolerance in the energy,
/// the electron count and every potential element.
fn close(got: &XcValue, want: &XcValue, label: &str) {
    let near = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-12 * scale.max(f64::MIN_POSITIVE);
    assert!(
        near(got.energy, want.energy, want.energy.abs()),
        "{label}: E"
    );
    assert!(
        near(got.electrons, want.electrons, want.electrons.abs()),
        "{label}: N"
    );
    for (a, b) in [
        (got.potential.alpha(), want.potential.alpha()),
        (got.potential.beta(), want.potential.beta()),
    ] {
        let scale = b.max_abs();
        for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
            assert!(near(*x, *y, scale), "{label}: V {x:e} vs {y:e}");
        }
    }
}

/// Every element of `got` within a rounding-size fraction of the largest
/// magnitude in `want`.
fn close_elements(got: &[f64], want: &[f64], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let scale = want.iter().fold(f64::MIN_POSITIVE, |m, x| m.max(x.abs()));
    for (x, y) in got.iter().zip(want) {
        assert!((x - y).abs() <= 1e-12 * scale, "{label}: {x:e} vs {y:e}");
    }
}

/// The native integrator against the sampled one over the same Gaussian
/// basis and grid.
///
/// Neither the energy and potential nor the response kernel keep every bit:
/// the native integrator takes all three through blocked GEMMs over screened,
/// on-the-fly basis values (`xc/blocked.rs`), while the sampled integrator
/// keeps the point loop over its table, so the two agree to rounding instead.
#[test]
fn native_gaussian_lda_gga_hybrid_consumers_agree_to_rounding() {
    use qemicore_mol::{Atom, Molecule, Point};
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.1, 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.7, -0.1, 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
    let functions: [fn() -> Box<dyn Functional>; 3] =
        [|| Box::new(Svwn), || Box::new(Pbe), || Box::new(Pbe0)];
    let [a, b] = densities();
    for make in functions {
        let native = XcIntegrator::new(&ctx, make(), grid.clone(), &basis).unwrap();
        let sampled = Integrator::new(
            &ctx,
            make(),
            &Gaussian::new(&ctx, &basis).unwrap(),
            &grid.points,
            &grid.weights,
            0,
        )
        .unwrap();
        close(
            &native.evaluate(&ctx, &a, &b).unwrap(),
            &sampled.evaluate(&ctx, &a, &b).unwrap(),
            "open",
        );
        close(
            &native.evaluate_closed(&ctx, &a).unwrap(),
            &sampled.evaluate_closed(&ctx, &a).unwrap(),
            "closed",
        );
        assert_eq!(
            FockContribution::exact_exchange(&sampled).to_bits(),
            native.exact_exchange().to_bits()
        );
        let native_response = native.response(&ctx, [&a, &b], [&b, &a]).unwrap();
        let sampled_response = sampled.response(&ctx, [&a, &b], [&b, &a]).unwrap();
        for (x, y) in [
            (native_response.alpha(), sampled_response.alpha()),
            (native_response.beta(), sampled_response.beta()),
        ] {
            close_elements(x.as_slice(), y.as_slice(), "open response");
        }
        let native_closed = native.response_closed(&ctx, &a, &b).unwrap();
        let sampled_closed = sampled.response_closed(&ctx, &a, &b).unwrap();
        close_elements(
            native_closed.alpha().as_slice(),
            sampled_closed.alpha().as_slice(),
            "closed response",
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[path = "sampled_xc/response.rs"]
mod response;

#[test]
fn sampling_and_evaluation_have_exact_separate_lifetime_admission() {
    let (points, weights) = grid(5);
    let retained = sampled::storage_bytes(2, 5, true).unwrap();
    let scratch = sampled::sampling_workspace_bytes(2, 5, true, 0).unwrap();
    let basis = Polynomial::default();
    for short in [true, false] {
        let ctx = Ctx::new().with_memory_limit(retained + scratch - u64::from(short));
        let result = Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(true)),
            &basis,
            &points,
            &weights,
            0,
        );
        if short {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
            assert_eq!(basis.calls.load(Ordering::SeqCst), 0);
        } else {
            let value = result.unwrap();
            assert_eq!(ctx.memory().used(), retained);
            drop(value);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let value = make(&ctx, true);
    let [a, b] = densities();
    let peak = value.workspace_bytes(false).unwrap();
    for short in [true, false] {
        let work = Ctx::new().with_memory_limit(peak - u64::from(short));
        let r = value.evaluate(&work, &a, &b);
        if short {
            assert_eq!(r.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            r.unwrap();
        }
        assert_eq!(work.memory().used(), 0);
    }
    let work = Ctx::new().with_memory_limit(peak);
    let occupied = work.reserve_memory(1).unwrap();
    assert_eq!(
        value.evaluate(&work, &a, &b).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(work.memory().used(), 1);
    drop(occupied);
    assert_eq!(ctx.memory().used(), retained);
    drop(value);
    assert_eq!(ctx.memory().used(), 0);
    assert!(sampled::storage_bytes(usize::MAX, usize::MAX, true).is_err());
    assert!(sampled::sampling_workspace_bytes(2, 5, false, u64::MAX).is_err());
    assert!(sampled::storage_bytes(0, 5, false).is_err());
}

#[test]
fn provider_allowance_and_retained_contexts_are_parent_funded() {
    let (points, weights) = grid(1);
    let quota = sampled::sampling_workspace_bytes(2, 1, false, 0).unwrap();
    let provider = Polynomial {
        extra: quota + 1,
        ..Polynomial::default()
    };
    let ctx = Ctx::new();
    assert_eq!(
        Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(false)),
            &provider,
            &points,
            &weights,
            0
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let xc = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(false)),
        &provider,
        &points,
        &weights,
        1,
    )
    .unwrap();
    drop(xc);
    assert_eq!(ctx.memory().used(), 0);
    let provider = Polynomial {
        retain: true,
        ..Polynomial::default()
    };
    let xc = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(false)),
        &provider,
        &points,
        &weights,
        0,
    )
    .unwrap();
    assert_eq!(
        ctx.memory().used(),
        quota + sampled::storage_bytes(2, 1, false).unwrap()
    );
    drop(xc);
    assert_eq!(ctx.memory().used(), quota);
    provider.retained.lock().unwrap().take();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_sampling_density_and_nonfinite_outputs_are_refused() {
    let (mut points, mut weights) = grid(5);
    let provider = Polynomial::default();
    let ctx = Ctx::new();
    assert!(
        Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(true)),
            &provider,
            &points,
            &weights[..4],
            0
        )
        .is_err()
    );
    weights[4] = f64::NAN;
    assert!(
        Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(true)),
            &provider,
            &points,
            &weights,
            0
        )
        .is_err()
    );
    weights[4] = 1.;
    points[4][0] = Length::bohr(f64::INFINITY);
    assert!(
        Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(true)),
            &provider,
            &points,
            &weights,
            0
        )
        .is_err()
    );
    assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.memory().used(), 0);
    let (points, weights) = grid(5);
    let provider = Polynomial {
        bad: true,
        ..Polynomial::default()
    };
    assert_eq!(
        Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(true)),
            &provider,
            &points,
            &weights,
            0
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    let xc = make(&ctx, true);
    let [a, b] = densities();
    assert_eq!(
        xc.evaluate(&ctx, &Matrix::zeros(1, 1), &b)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut bad = a.clone();
    bad.set(0, 0, f64::NAN);
    assert_eq!(
        xc.evaluate(&ctx, &a, &bad).unwrap_err().code(),
        "INVALID_INPUT"
    );
    bad.set(0, 0, 1e200);
    assert_eq!(xc.evaluate(&ctx, &bad, &b).unwrap_err().code(), "NUMERIC");
    assert_eq!(
        ctx.memory().used(),
        sampled::storage_bytes(2, 5, true).unwrap()
    );
}

#[test]
fn signed_zero_and_empty_rules_preserve_order_and_worker_bits() {
    let (points, mut weights) = grid(1025);
    weights[0] = 0.;
    weights[3] *= -1.;
    let [a, b] = densities();
    let mut expected = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            let ctx = Ctx::new();
            let xc = Integrator::new(
                &ctx,
                Box::new(FunctionalPolynomial(true)),
                &Polynomial::default(),
                &points,
                &weights,
                0,
            )
            .unwrap();
            bits(&xc.evaluate(&ctx, &a, &b).unwrap())
        });
        if let Some(old) = &expected {
            assert_eq!(old, &actual);
        } else {
            expected = Some(actual);
        }
    }
    let ctx = Ctx::new();
    let points: Vec<[Length; 3]> = vec![];
    let xc = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(true)),
        &Polynomial::default(),
        &points,
        &[],
        0,
    )
    .unwrap();
    assert!(
        bits(&xc.evaluate(&ctx, &a, &b).unwrap())
            .iter()
            .all(|&v| v == 0)
    );
}

#[test]
fn owner_and_caller_cancellation_refund_temporary_storage() {
    let owner = Ctx::new();
    let xc = make(&owner, true);
    let [a, b] = densities();
    let caller = Ctx::new();
    caller.cancel_token().cancel();
    assert_eq!(
        xc.evaluate(&caller, &a, &b).unwrap_err().code(),
        "CANCELLED"
    );
    let caller = Ctx::new();
    owner.cancel_token().cancel();
    assert_eq!(
        xc.evaluate(&caller, &a, &b).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(caller.memory().used(), 0);
    drop(xc);
    assert_eq!(owner.memory().used(), 0);
}

#[test]
fn sampled_non_gaussian_functional_reaches_restricted_and_unrestricted_scf() {
    use qemicore_scf::finite_basis::{Hamiltonian, contributed};
    let ctx = Ctx::new();
    let xc = make(&ctx, false);
    let s = Matrix::from_col_major(2, 2, vec![2., 0., 0., 2. / 3.]).unwrap();
    let h = Matrix::from_col_major(2, 2, vec![-2., 0., 0., 1.]).unwrap();
    let eri = qemicore_ints::Repulsion::Dense(vec![0.; 16]);
    let hamiltonian = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.),
    };
    let controls = contributed::Settings {
        contribution_workspace_bytes: xc.workspace_bytes(false).unwrap(),
        ..contributed::Settings::default()
    };
    let r = contributed::run_rhf(&ctx, hamiltonian, 1, controls, None, &xc).unwrap();
    let u = contributed::run_uhf(
        &ctx,
        hamiltonian,
        qemicore_mol::Occupation { alpha: 1, beta: 1 },
        controls,
        None,
        &xc,
    )
    .unwrap();
    // One electron of each spin in phi_0/sqrt(2): rho_a=rho_b=1/2,
    // so E_xc=2*(1/4+1/4+0.3/4)=1.15 and h contributes -2.
    assert!((r.scf.energy_total + 0.85).abs() < 2e-12);
    assert!((u.scf.energy_total - r.scf.energy_total).abs() < 2e-12);
    assert!(!r.scf.budget.omitted.is_empty());
}

#[test]
fn multi_mib_tables_terms_and_outputs_obey_combined_admission() {
    let points = vec![[Length::bohr(0.2), Length::bohr(0.), Length::bohr(0.)]; 32769];
    let weights = vec![1. / 32769.; points.len()];
    let owned = sampled::storage_bytes(2, points.len(), true).unwrap();
    let scratch = sampled::sampling_workspace_bytes(2, points.len(), true, 0).unwrap();
    assert!(owned > 2 * (1 << 20));
    let ctx = Ctx::new().with_memory_limit(owned + scratch);
    let xc = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(true)),
        &Polynomial::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), owned);
    let [a, b] = densities();
    let peak = xc.workspace_bytes(false).unwrap();
    assert!(peak > 2 * (1 << 20));
    assert_eq!(
        xc.evaluate(&ctx, &a, &b).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), owned);
    for short in [false, true] {
        let work = Ctx::new().with_memory_limit(peak - u64::from(short));
        let result = xc.evaluate(&work, &a, &b);
        if short {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            assert!(result.unwrap().energy.is_finite());
        }
        assert_eq!(work.memory().used(), 0);
    }
    drop(xc);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_during_functional_evaluation_returns_no_partial_value() {
    struct Cancelling(Ctx);
    impl Functional for Cancelling {
        fn name(&self) -> &'static str {
            "cancelling-test-functional"
        }
        fn evaluate(&self, density: &Density) -> Value {
            self.0.cancel_token().cancel();
            FunctionalPolynomial(false).evaluate(density)
        }
    }
    let owner = Ctx::new();
    let caller = Ctx::new();
    let (points, weights) = grid(5);
    let xc = Integrator::new(
        &owner,
        Box::new(Cancelling(caller.clone())),
        &Polynomial::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    let [a, b] = densities();
    assert_eq!(
        xc.evaluate(&caller, &a, &b).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(caller.memory().used(), 0);
    assert_eq!(
        owner.memory().used(),
        sampled::storage_bytes(2, 5, false).unwrap()
    );
    drop(xc);
    assert_eq!(owner.memory().used(), 0);
}

#[test]
fn nonfinite_functional_components_and_closed_spin_mismatch_are_not_discarded() {
    struct Bad(usize);
    impl Functional for Bad {
        fn name(&self) -> &'static str {
            "bad-functional"
        }
        fn needs_gradient(&self) -> bool {
            true
        }
        fn evaluate(&self, d: &Density) -> Value {
            let mut v = FunctionalPolynomial(true).evaluate(d);
            match self.0 {
                0 => v.e = f64::NAN,
                1 => v.v_rho_alpha = f64::INFINITY,
                2 => v.v_rho_beta = f64::NAN,
                3 => v.v_sigma_aa = f64::NAN,
                4 => v.v_sigma_ab = f64::NAN,
                5 => v.v_sigma_bb = f64::INFINITY,
                6 => v.v_rho_beta += 1.,
                _ => v.v_sigma_bb += 1.,
            }
            v
        }
    }
    let ctx = Ctx::new();
    let (points, weights) = grid(5);
    let [a, _] = densities();
    for kind in 0..8 {
        let xc = Integrator::new(
            &ctx,
            Box::new(Bad(kind)),
            &Polynomial::default(),
            &points,
            &weights,
            0,
        )
        .unwrap();
        assert_eq!(xc.evaluate_closed(&ctx, &a).unwrap_err().code(), "NUMERIC");
        if kind < 6 {
            assert_eq!(xc.evaluate(&ctx, &a, &a).unwrap_err().code(), "NUMERIC");
        } else {
            assert!(xc.evaluate(&ctx, &a, &a).is_ok());
        }
        drop(xc);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_functional_metadata_is_refused_before_sampling() {
    struct Metadata(&'static str, f64);
    impl Functional for Metadata {
        fn name(&self) -> &'static str {
            self.0
        }
        fn exact_exchange(&self) -> f64 {
            self.1
        }
        fn evaluate(&self, _: &Density) -> Value {
            panic!("invalid model must not evaluate")
        }
    }
    let (points, weights) = grid(5);
    let basis = Polynomial::default();
    let ctx = Ctx::new();
    for (name, fraction) in [
        (" ", 0.),
        ("invalid", f64::NAN),
        ("invalid", f64::INFINITY),
        ("invalid", -0.1),
        ("invalid", 1.1),
    ] {
        assert_eq!(
            Integrator::new(
                &ctx,
                Box::new(Metadata(name, fraction)),
                &basis,
                &points,
                &weights,
                0
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(basis.calls.load(Ordering::SeqCst), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}
