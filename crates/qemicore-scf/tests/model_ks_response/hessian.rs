use super::*;
use qemicore_tensor::dual::HyperDual;
use response::hessian::{self, MixedContribution};

impl MixedContribution for Term {
    fn mixed_workspace_bytes(&self) -> Result<u64> {
        Ok(if self.fault.load(Ordering::SeqCst) == 16 {
            64 << 20
        } else {
            1 << 20
        })
    }
    fn mixed_energy(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
        d: [&[[f64; 3]]; 2],
    ) -> Result<HyperDual> {
        ctx.check_cancelled()?;
        if self.fault.load(Ordering::SeqCst) == 16 {
            let mut saved = self.saved.lock().unwrap();
            saved.clear();
            saved.push(ctx.clone());
        }
        let _memory = qemicore_tensor::workspace::Reservation::new(ctx, 1 << 20)?;
        if self.null {
            return Ok(HyperDual::directions(0., 0., 0.));
        }
        let seeds = d.map(|v| std::array::from_fn::<_, 3, _>(|k| v[0][k] - v[1][k]));
        let norm = Self::norm(p);
        let first = seeds.map(|s| 0.004 * norm * (0..3).map(|k| self.delta[k] * s[k]).sum::<f64>());
        let mut value = HyperDual::directions(0.123 + self.lambda * norm, first[0], first[1]);
        value.derivative.derivative =
            0.004 * norm * (0..3).map(|k| seeds[0][k] * seeds[1][k]).sum::<f64>();
        match self.fault.load(Ordering::SeqCst) {
            10 => value.value.value += 0.1,
            11 => value.value.derivative += 0.1,
            12 => value.derivative.value += 0.1,
            13 => value.derivative.derivative = f64::NAN,
            14 => ctx.cancel_token().cancel(),
            15 => {
                let _over = ctx.reserve_memory(ctx.memory().limit() + 1)?;
            }
            _ => (),
        }
        Ok(value)
    }
}

impl qemicore_scf::model::ks::gradient::NuclearContribution for Term {
    fn nuclear_terms(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
    ) -> Result<qemicore_scf::model::ks::gradient::NuclearTerms> {
        ctx.check_cancelled()?;
        let n = Self::norm(p);
        let g = self.delta.map(|v| 0.004 * n * v);
        Ok(qemicore_scf::model::ks::gradient::NuclearTerms {
            energy: if self.null {
                0.
            } else {
                0.123 + self.lambda * n
            },
            gradient: if self.null {
                vec![[0.; 3]; 2]
            } else {
                vec![g, g.map(|v| -v)]
            },
        })
    }
}

pub(super) fn check(
    m: &Molecule,
    b: &BasisSet,
    sites: &[Site<'_>],
    spin: Spin,
    settings: Settings,
) {
    let ctx = Ctx::new();
    let r = Reference::new(&ctx, m, b, sites, settings, spin, Term::new(m, 0.35)).unwrap();
    let h = r.hessian(hessian::Settings::default()).unwrap();
    assert!(h.asymmetry < 2e-8);
    assert!(h.translational_residual < 2e-8);
    assert!(h.energy_consistency_change < 1e-8);
    assert!(h.gradient_consistency_change < 1e-8);
    assert_eq!(h.iterations.len(), 3 * m.len());
    assert_eq!(h.refinement.len(), 21);
    assert_eq!(h.directional_refinement.len(), 6);
    for step in [1e-4, 5e-5] {
        for coordinate in 0..6 {
            let samples = [-step, step].map(|shift| {
                let mut moved = m.clone();
                let p = &mut moved.atoms[coordinate / 3].position;
                match coordinate % 3 {
                    0 => p.x += shift,
                    1 => p.y += shift,
                    _ => p.z += shift,
                }
                let mut basis = b.clone();
                for s in &mut basis.shells {
                    s.center = moved.atoms[s.atom].position;
                }
                qemicore_scf::model::ks::gradient::run(
                    &ctx,
                    &moved,
                    &basis,
                    sites,
                    settings,
                    spin,
                    &Term::new(&moved, 0.35),
                )
                .unwrap()
                .gradient
            });
            for row in 0..6 {
                let numeric =
                    (samples[1][row / 3][row % 3] - samples[0][row / 3][row % 3]) / (2. * step);
                assert!(
                    (h.matrix.get(row, coordinate) - numeric).abs() < 4e-6,
                    "spin {spin:?}, step {step:e}, ({row},{coordinate}): {} vs {numeric}",
                    h.matrix.get(row, coordinate)
                );
            }
        }
    }
    drop(h);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonlinear_rks_open_uks_and_empty_beta_hessians_match_independent_gradients() {
    for (charge, mult, spin) in [
        (0, 1, Spin::Restricted),
        (-1, 2, Spin::Unrestricted),
        (1, 2, Spin::Unrestricted),
    ] {
        let (m, b, e) = fixture(charge, mult);
        check(
            &m,
            &b,
            &[Site {
                atom: 0,
                potential: &e,
            }],
            spin,
            Settings::default(),
        );
    }
}

#[test]
fn paired_model_hessian_matches_independent_gradients() {
    let base = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut settings = Settings::default();
    settings.ks.model.envelope = qemicore_scf::model::extended::Envelope {
        exponent_ratio: 65536,
        scaled_displacement: 256,
    };
    check(&m, pair.basis(), &sites, Spin::Restricted, settings);
}

#[test]
fn hessian_callback_errors_and_live_budget_refund_every_temporary() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    for fault in 10..=15 {
        let ctx = Ctx::new();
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
        let used = ctx.memory().used();
        r.contribution().fault.store(fault, Ordering::SeqCst);
        let error = r.hessian(hessian::Settings::default()).unwrap_err();
        assert_eq!(
            error.code(),
            match fault {
                14 => "CANCELLED",
                15 => "MEM_EXCEEDED",
                _ => "INVALID_INPUT",
            }
        );
        assert_eq!(ctx.memory().used(), used);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}
