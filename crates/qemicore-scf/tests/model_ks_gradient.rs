//! Independent reconverged native checks of contributed ECP gradients.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    fock::{Contribution, Density, Evaluated, FockContribution},
    model::{
        extended,
        ks::{
            self, Spin,
            gradient::{self, NuclearContribution, NuclearTerms},
        },
    },
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[path = "model_ks_gradient/guards.rs"]
mod guards;

fn fixture(charge: i32, multiplicity: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2., 0.3, -0.2)).unwrap(),
        ],
        charge,
        multiplicity,
    )
    .unwrap();
    let basis = BasisSet {
        name: "original contributed derivative test".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], mol.atoms[1].position, 1).unwrap(),
        ],
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.6, 0.03).unwrap()]).unwrap()],
    )
    .unwrap();
    (mol, basis, ecp)
}

struct Term {
    exchange: f64,
    lambda: f64,
    delta: [f64; 3],
    null: bool,
    fault: u8,
    retain: bool,
    metadata_calls: AtomicUsize,
    nuclear_calls: AtomicUsize,
    saved: Mutex<[Option<Ctx>; 2]>,
}

impl Term {
    fn new(mol: &Molecule, exchange: f64) -> Self {
        let a = mol.atoms[0].position;
        let b = mol.atoms[1].position;
        let delta = [a.x - b.x, a.y - b.y, a.z - b.z];
        Self {
            exchange,
            lambda: 0.005 + 0.002 * delta.iter().map(|x| x * x).sum::<f64>(),
            delta,
            null: false,
            fault: 0,
            retain: false,
            metadata_calls: AtomicUsize::new(0),
            nuclear_calls: AtomicUsize::new(0),
            saved: Mutex::new([None, None]),
        }
    }
    fn norm(p: [&Matrix<f64>; 2]) -> f64 {
        p.into_iter()
            .flat_map(Matrix::as_slice)
            .map(|x| x * x)
            .sum()
    }
}

impl FockContribution for Term {
    fn name(&self) -> &'static str {
        "original-geometry-dependent-nonlinear-term"
    }
    fn exact_exchange(&self) -> f64 {
        self.metadata_calls.fetch_add(1, Ordering::SeqCst);
        self.exchange
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        if self.retain {
            self.saved.lock().unwrap()[0] = Some(ctx.clone());
        }
        if self.null {
            return Ok(Evaluated {
                energy: 0.,
                fock: None,
            });
        }
        let (a, b) = match density {
            Density::Restricted(p) => {
                let half = p.axpy(-0.5, p)?;
                (half.clone(), half)
            }
            Density::Unrestricted { alpha, beta } => ((*alpha).clone(), (*beta).clone()),
        };
        // E_c = 0.123 + lambda(R) sum_sigma ||P_sigma||².
        // This original AO functional is not a named physical density functional.
        Ok(Evaluated {
            energy: 0.123 + self.lambda * Self::norm([&a, &b]),
            fock: Some(Contribution::Unrestricted {
                alpha: Matrix::square(a.rows()).axpy(2. * self.lambda, &a)?,
                beta: Matrix::square(b.rows()).axpy(2. * self.lambda, &b)?,
            }),
        })
    }
}

impl NuclearContribution for Term {
    fn nuclear_terms(&self, ctx: &Ctx, p: [&Matrix<f64>; 2]) -> Result<NuclearTerms> {
        self.nuclear_calls.fetch_add(1, Ordering::SeqCst);
        if self.retain {
            self.saved.lock().unwrap()[1] = Some(ctx.clone());
        }
        let norm = Self::norm(p);
        let g = self
            .delta
            .map(|d| if self.null { 0. } else { 0.004 * d * norm });
        let mut result = NuclearTerms {
            energy: if self.null {
                0.
            } else {
                0.123 + self.lambda * norm
            },
            gradient: vec![g, g.map(|v| -v)],
        };
        match self.fault {
            1 => result.energy = f64::NAN,
            2 => result.gradient[0][0] = f64::INFINITY,
            3 => {
                result.gradient.pop();
            }
            4 => result.energy += 1.,
            5 => ctx.cancel_token().cancel(),
            6 => {
                let _held = Reservation::new(ctx, ctx.memory().limit() + (1 << 20))?;
            }
            7 => {
                return Err(QError::Unsupported {
                    what: "synthetic nuclear refusal".into(),
                    hint: None,
                });
            }
            _ => {}
        }
        Ok(result)
    }
}

fn moved(
    mol: &Molecule,
    basis: &BasisSet,
    atom: usize,
    axis: usize,
    h: f64,
) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    let p = mol.atoms[atom].position;
    let mut xyz = [p.x, p.y, p.z];
    xyz[axis] += h;
    mol.atoms[atom].position = Point::bohr(xyz[0], xyz[1], xyz[2]);
    let mut basis = basis.clone();
    for s in &mut basis.shells {
        s.center = mol.atoms[s.atom].position;
    }
    (mol, basis)
}

#[test]
fn restricted_open_and_empty_beta_gradients_match_two_reconverged_energy_steps() {
    let ctx = Ctx::new();
    for (charge, mult, spin, exchange) in [
        (0, 1, Spin::Restricted, 0.25),
        (0, 1, Spin::Unrestricted, 0.),
        (-1, 2, Spin::Unrestricted, 0.73),
        (1, 2, Spin::Unrestricted, 0.25),
    ] {
        let (mol, basis, ecp) = fixture(charge, mult);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let term = Term::new(&mol, exchange);
        let settings = gradient::Settings::default();
        let got = gradient::run(&ctx, &mol, &basis, &sites, settings, spin, &term).unwrap();
        assert_eq!(term.metadata_calls.load(Ordering::SeqCst), 1);
        assert_eq!(term.nuclear_calls.load(Ordering::SeqCst), 1);
        assert!(
            got.energy_consistency_change
                .iter()
                .flatten()
                .all(|v| *v < 1e-9)
        );
        assert!(
            got.reference
                .model()
                .refinement
                .iter()
                .all(|r| r.derivative.is_none())
        );
        let explicit = term
            .nuclear_terms(
                &ctx,
                [
                    &got.reference.alpha().density,
                    &got.reference.beta().density,
                ],
            )
            .unwrap();
        assert!(explicit.gradient[0][0].abs() > 1e-3);
        for atom in 0..2 {
            for axis in 0..3 {
                for step in [2e-4, 1e-4] {
                    let energy = |h| {
                        let (m, b) = moved(&mol, &basis, atom, axis, h);
                        ks::run(
                            &ctx,
                            &m,
                            &b,
                            &sites,
                            settings.ks,
                            spin,
                            &Term::new(&m, exchange),
                        )
                        .unwrap()
                        .energy_total()
                    };
                    let fd = (energy(step) - energy(-step)) / (2. * step);
                    assert!(
                        (got.gradient[atom][axis] - fd).abs() < 2e-6,
                        "charge={charge}, axis={axis}, step={step}: {} vs {fd}",
                        got.gradient[atom][axis]
                    );
                }
                assert_eq!(
                    got.forces()[atom][axis].to_bits(),
                    (-got.gradient[atom][axis]).to_bits()
                );
            }
        }
        for axis in 0..3 {
            assert!((got.gradient[0][axis] + got.gradient[1][axis]).abs() < 1e-10);
        }
        for atom in &got.refinement {
            for axis in atom {
                for (r, v) in axis.iter().zip(&got.reference.model().refinement) {
                    assert_eq!(r.radial_order, v.radial_order);
                    assert_eq!(r.comparison_order, v.comparison_order);
                }
            }
        }
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn null_full_exchange_matches_existing_hf_gradients_and_closed_spin_reduction() {
    let ctx = Ctx::new();
    for (charge, mult, spin) in [(0, 1, Spin::Restricted), (-1, 2, Spin::Unrestricted)] {
        let (mol, basis, ecp) = fixture(charge, mult);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let mut term = Term::new(&mol, 1.);
        term.null = true;
        let got = gradient::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            gradient::Settings::default(),
            spin,
            &term,
        )
        .unwrap();
        let (energy, vector) = if spin == Spin::Restricted {
            let hf = extended::gradient::rhf(
                &ctx,
                &mol,
                &basis,
                &sites,
                extended::gradient::Settings::default(),
            )
            .unwrap();
            (hf.result.reference.scf.energy_total, hf.result.gradient)
        } else {
            let hf = extended::gradient::uhf(
                &ctx,
                &mol,
                &basis,
                &sites,
                extended::gradient::Settings::default(),
            )
            .unwrap();
            (
                hf.result.reference.energy_total(),
                hf.result.gradient.clone(),
            )
        };
        assert_eq!(got.reference.energy_total().to_bits(), energy.to_bits());
        for (g, h) in got.gradient.iter().flatten().zip(vector.iter().flatten()) {
            assert!((g - h).abs() < 1e-10);
        }
        if spin == Spin::Restricted {
            let unrestricted = gradient::run(
                &ctx,
                &mol,
                &basis,
                &sites,
                gradient::Settings::default(),
                Spin::Unrestricted,
                &term,
            )
            .unwrap();
            for (g, h) in got
                .gradient
                .iter()
                .flatten()
                .zip(unrestricted.gradient.iter().flatten())
            {
                assert!((g - h).abs() < 1e-10);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn explicit_level_shift_uses_unshifted_stationary_gradient_and_worker_bits() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let term = Term::new(&mol, 0.25);
    let get = |shift| {
        let mut settings = gradient::Settings::default();
        settings.ks.level_shift = shift;
        gradient::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings,
            Spin::Restricted,
            &term,
        )
        .unwrap()
    };
    let original = get(0.);
    let shifted = get(0.3);
    assert!((original.reference.energy_total() - shifted.reference.energy_total()).abs() < 1e-10);
    for (a, b) in original
        .gradient
        .iter()
        .flatten()
        .zip(shifted.gradient.iter().flatten())
    {
        assert!((a - b).abs() < 1e-8);
    }
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let got = pool.install(|| get(0.3));
        assert_eq!(
            got.reference.energy_total().to_bits(),
            shifted.reference.energy_total().to_bits()
        );
        for (a, b) in got
            .gradient
            .iter()
            .flatten()
            .zip(shifted.gradient.iter().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
