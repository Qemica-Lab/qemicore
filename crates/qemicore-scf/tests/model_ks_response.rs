//! Independent native reconvergence for retained contributed valence response.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    fock::{Contribution, Density, Evaluated, FockContribution, FockResponse},
    model::ks::{
        Spin,
        response::{self, NuclearContribution, NuclearTerms, Reference, Settings},
    },
};
use qemicore_tensor::dense::Matrix;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

#[path = "model_ks_response/guards.rs"]
mod guards;
#[path = "model_ks_response/hessian.rs"]
mod hessian;
#[path = "model_ks_response/hessian_limits.rs"]
mod hessian_limits;
#[path = "model_ks_response/limits.rs"]
mod limits;
#[path = "model_ks_response/resolution.rs"]
mod resolution;

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
fn fixture(charge: i32, multiplicity: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let m = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2., 0.3, -0.2)).unwrap(),
        ],
        charge,
        multiplicity,
    )
    .unwrap();
    let b = BasisSet {
        name: "original retained KS response".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], m.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], m.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], m.atoms[1].position, 1).unwrap(),
        ],
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.6, 0.03).unwrap()]).unwrap()],
    )
    .unwrap();
    (m, b, ecp)
}

#[derive(Debug)]
struct Term {
    lambda: f64,
    delta: [f64; 3],
    exchange: f64,
    null: bool,
    calls: AtomicUsize,
    fault: AtomicU8,
    saved: Mutex<Vec<Ctx>>,
}
impl Term {
    fn new(m: &Molecule, exchange: f64) -> Self {
        let a = m.atoms[0].position;
        let b = m.atoms[1].position;
        let delta = [a.x - b.x, a.y - b.y, a.z - b.z];
        Self {
            lambda: 0.005 + 0.002 * delta.iter().map(|v| v * v).sum::<f64>(),
            delta,
            exchange,
            null: false,
            calls: AtomicUsize::new(0),
            fault: AtomicU8::new(0),
            saved: Mutex::new(Vec::new()),
        }
    }
    fn norm(p: [&Matrix<f64>; 2]) -> f64 {
        p.into_iter()
            .flat_map(Matrix::as_slice)
            .map(|v| v * v)
            .sum()
    }
}
impl FockContribution for Term {
    fn name(&self) -> &'static str {
        "original-nonlinear-geometry-dependent-AO-term"
    }
    fn exact_exchange(&self) -> f64 {
        if self.fault.load(Ordering::SeqCst) == 1 {
            0.9
        } else {
            self.exchange
        }
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fault.load(Ordering::SeqCst) == 9 {
            self.saved.lock().unwrap().push(ctx.clone());
        }
        if self.null {
            return Ok(Evaluated {
                energy: 0.,
                fock: None,
            });
        }
        let (a, b) = match density {
            Density::Restricted(p) => {
                let half = scaled(p, 0.5);
                (half.clone(), half)
            }
            Density::Unrestricted { alpha, beta } => ((*alpha).clone(), (*beta).clone()),
        };
        Ok(Evaluated {
            energy: 0.123 + self.lambda * Self::norm([&a, &b]),
            fock: Some(Contribution::Unrestricted {
                alpha: scaled(&a, 2. * self.lambda),
                beta: scaled(&b, 2. * self.lambda),
            }),
        })
    }
}
impl FockResponse for Term {
    fn response_workspace_bytes(&self) -> Result<u64> {
        Ok(if self.fault.load(Ordering::SeqCst) == 2 {
            2 << 20
        } else {
            1 << 20
        })
    }
    fn response(
        &self,
        ctx: &Ctx,
        _reference: [&Matrix<f64>; 2],
        d: [&Matrix<f64>; 2],
    ) -> Result<Contribution> {
        ctx.check_cancelled()?;
        let _memory = qemicore_tensor::workspace::Reservation::new(ctx, 1 << 20)?;
        let factor = if self.null { 0. } else { 2. * self.lambda };
        Ok(Contribution::Unrestricted {
            alpha: scaled(d[0], factor),
            beta: scaled(d[1], factor),
        })
    }
}
impl NuclearContribution for Term {
    fn nuclear_terms(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
        d: &[[f64; 3]],
    ) -> Result<NuclearTerms> {
        if self.fault.load(Ordering::SeqCst) == 9 {
            self.saved.lock().unwrap().push(ctx.clone());
        }
        let derivative = if self.null {
            0.
        } else {
            0.004
                * (0..3)
                    .map(|k| self.delta[k] * (d[0][k] - d[1][k]))
                    .sum::<f64>()
        };
        let mut t = NuclearTerms {
            energy_derivative: derivative * Self::norm(p),
            fock: [scaled(p[0], 2. * derivative), scaled(p[1], 2. * derivative)],
        };
        match self.fault.load(Ordering::SeqCst) {
            3 => t.energy_derivative = f64::NAN,
            4 => t.fock[0] = Matrix::square(1),
            5 => t.fock[1].set(0, 0, f64::INFINITY),
            6 => ctx.cancel_token().cancel(),
            7 => {
                let _memory =
                    qemicore_tensor::workspace::Reservation::new(ctx, ctx.memory().limit() + 1)?;
            }
            8 => t.fock[1].set(0, 0, t.fock[1].get(0, 0) + 0.1),
            _ => (),
        }
        Ok(t)
    }
}
fn scaled(a: &Matrix<f64>, x: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|v| v * x).collect(),
    )
    .unwrap()
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tolerance, "error {error:e}, gate {tolerance:e}");
}
fn moved(m: &Molecule, b: &BasisSet, h: f64) -> (Molecule, BasisSet) {
    let mut m = m.clone();
    let mut b = b.clone();
    for (a, d) in m.atoms.iter_mut().zip(D) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn check(charge: i32, multiplicity: u32, spin: Spin, exchange: f64) {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(charge, multiplicity);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    check_model(&ctx, &m, &b, &sites, Settings::default(), spin, exchange);
    assert_eq!(ctx.memory().used(), 0);
}
fn check_model(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    spin: Spin,
    exchange: f64,
) {
    let r = Reference::new(ctx, m, b, sites, settings, spin, Term::new(m, exchange)).unwrap();
    let calls = r.contribution().calls.load(Ordering::SeqCst);
    let response = r.directional(&D).unwrap();
    assert_eq!(r.contribution().calls.load(Ordering::SeqCst), calls + 1);
    assert!(response.energy_consistency_change < 1e-10);
    assert!(response.relaxed.residual < 1e-8);
    for h in [1e-4, 5e-5] {
        let (mp, bp) = moved(m, b, h);
        let (mm, bm) = moved(m, b, -h);
        let plus = Reference::new(
            ctx,
            &mp,
            &bp,
            sites,
            settings,
            spin,
            Term::new(&mp, exchange),
        )
        .unwrap();
        let minus = Reference::new(
            ctx,
            &mm,
            &bm,
            sites,
            settings,
            spin,
            Term::new(&mm, exchange),
        )
        .unwrap();
        let de = (plus.state().energy_total() - minus.state().energy_total()) / (2. * h);
        assert!(
            (de - response.energy_derivative).abs() < 2e-7,
            "energy error {}",
            de - response.energy_derivative
        );
        for (s, (p, n)) in [
            (plus.state().alpha(), minus.state().alpha()),
            (plus.state().beta(), minus.state().beta()),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &response.relaxed.spin[s].density,
                &scaled(&p.density.axpy(-1., &n.density).unwrap(), 0.5 / h),
                2e-6,
            );
            near(
                &response.relaxed.spin[s].fock,
                &scaled(&plus.fock()[s].axpy(-1., minus.fock()[s]).unwrap(), 0.5 / h),
                2e-6,
            );
        }
        near(
            &response.weighted_density,
            &scaled(
                &plus
                    .weighted_density()
                    .axpy(-1., minus.weighted_density())
                    .unwrap(),
                0.5 / h,
            ),
            3e-6,
        );
    }
    drop(response);
    drop(r);
}

#[test]
fn restricted_nonlinear_hybrid_two_step_reconvergence() {
    check(0, 1, Spin::Restricted, 0.35);
}
#[test]
fn unrestricted_nonlinear_hybrid_two_step_reconvergence() {
    check(-1, 2, Spin::Unrestricted, 0.35);
}
#[test]
fn empty_beta_semilocal_two_step_reconvergence() {
    check(1, 2, Spin::Unrestricted, 0.);
}

#[test]
fn zero_contribution_matches_native_uhf_response() {
    let ctx = Ctx::new();
    let (m, b, e) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let mut term = Term::new(&m, 1.);
    term.null = true;
    let ks = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Unrestricted,
        term,
    )
    .unwrap();
    let hf = qemicore_scf::model::response::Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        qemicore_scf::model::response::Settings::default(),
    )
    .unwrap();
    let k = ks.directional(&D).unwrap();
    let h = hf.directional(&D).unwrap();
    assert!((ks.state().energy_total() - hf.state().energy_total()).abs() < 1e-10);
    for s in 0..2 {
        near(&k.relaxed.spin[s].density, &h.relaxed.spin[s].density, 2e-8);
    }
    near(&k.weighted_density, &h.weighted_density, 2e-8);
    assert!((k.energy_derivative - h.energy_derivative).abs() < 1e-10);
}

#[test]
fn translation_and_zero_directions_have_no_response() {
    let ctx = Ctx::new();
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        Term::new(&m, 0.35),
    )
    .unwrap();
    for d in [[[0.; 3]; 2], [[0.3, -0.2, 0.1]; 2]] {
        let v = r.directional(&d).unwrap();
        assert!(v.energy_derivative.abs() < 1e-12);
        for s in &v.relaxed.spin {
            assert!(s.density.max_abs() < 1e-10);
            assert!(s.fock.max_abs() < 1e-10);
        }
    }
}
