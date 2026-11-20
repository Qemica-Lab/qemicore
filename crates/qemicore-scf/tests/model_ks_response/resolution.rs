//! The matrix the solver is handed is resolved, not only the term added to it.
use super::*;
use qemicore_scf::cphf::directional::SYMMETRY_TOLERANCE;

/// The fixture's contribution with a matrix per spin added to the potential
/// derivative its nuclear terms return. Value, kernel and energy derivative
/// are the fixture's own.
#[derive(Debug)]
struct Added {
    term: Term,
    extra: Mutex<Option<[Matrix<f64>; 2]>>,
}
impl FockContribution for Added {
    fn name(&self) -> &'static str {
        self.term.name()
    }
    fn exact_exchange(&self) -> f64 {
        self.term.exact_exchange()
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        self.term.evaluate(ctx, density)
    }
}
impl FockResponse for Added {
    fn response_workspace_bytes(&self) -> Result<u64> {
        self.term.response_workspace_bytes()
    }
    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        d: [&Matrix<f64>; 2],
    ) -> Result<Contribution> {
        self.term.response(ctx, reference, d)
    }
}
impl NuclearContribution for Added {
    fn nuclear_terms(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
        d: &[[f64; 3]],
    ) -> Result<NuclearTerms> {
        let mut t = self.term.nuclear_terms(ctx, p, d)?;
        if let Some(extra) = self.extra.lock().unwrap().as_ref() {
            for (f, x) in t.fock.iter_mut().zip(extra) {
                *f = f.axpy(1., x)?;
            }
        }
        Ok(t)
    }
}

/// `(max |M_kl|, max |M_ij - M_ji|)`, by definition and over every pair.
fn measured(m: &Matrix<f64>) -> (f64, f64) {
    let mut largest = 0.0_f64;
    let mut defect = 0.0_f64;
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            largest = largest.max(m.get(i, j).abs());
            defect = defect.max((m.get(i, j) - m.get(j, i)).abs());
        }
    }
    (largest, defect)
}

/// Noise of `e` in every element, of either sign and unrelated on the two
/// sides of the diagonal, as a quadrature that does not sum in a symmetric
/// order leaves it.
fn noise(n: usize, e: f64) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            #[allow(clippy::cast_precision_loss, reason = "small test dimensions")]
            m.set(i, j, e * ((3 * i + 7 * j + 1) as f64).sin());
        }
    }
    m
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// One relaxed output of a direction, of spin `s` where it has a spin.
type Pick = for<'a> fn(&'a response::Response<'_>, usize) -> &'a Matrix<f64>;
fn density<'a>(r: &'a response::Response<'_>, s: usize) -> &'a Matrix<f64> {
    &r.relaxed.spin[s].density
}
fn fock<'a>(r: &'a response::Response<'_>, s: usize) -> &'a Matrix<f64> {
    &r.relaxed.spin[s].fock
}
fn weighted<'a>(r: &'a response::Response<'_>, _: usize) -> &'a Matrix<f64> {
    &r.weighted_density
}

#[test]
fn a_term_left_as_returned_does_not_leave_its_cancelling_sum_refused() {
    // 1e-11 on the relaxed density, Fock and weighted density, against a
    // prediction that never passes through the resolution. The noise put in
    // is 1.3e-14 and the response to it is of that order over the gaps;
    // measured 2026-10-12, at most 6.5e-14 on outputs of 0.03 to 0.37.
    //
    // The contribution's potential derivative is made to cancel 29/30 of the
    // explicit Fock derivative and carries noise at half the tolerance of its
    // own largest element. Alone it is symmetric enough and is left as it was
    // returned. The sum the solver measures is a thirtieth of the explicit
    // derivative and smaller than the term, so the same noise is over three
    // times the tolerance against it, and it is under the resolution of the
    // Fock matrix: the sum is taken as its symmetric part and answered. Each
    // of those three sizes is asserted below. Before the sum was resolved
    // this was refused under `cphf.open_shell`.
    //
    // The response is affine in the explicit derivative. Two solves at twice
    // and three times the remaining fraction, with no noise and nothing to
    // resolve, predict the one under test: R(1) = 2 R(2) - R(3).
    const FRACTION: f64 = 1. / 30.;
    for (charge, multiplicity, spin) in [(0, 1, Spin::Restricted), (-1, 2, Spin::Unrestricted)] {
        let ctx = Ctx::new();
        let (m, b, e) = fixture(charge, multiplicity);
        let sites = [Site {
            atom: 0,
            potential: &e,
        }];
        let n = b.n_functions();
        let r = Reference::new(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            spin,
            Added {
                term: Term::new(&m, 0.35),
                extra: Mutex::new(None),
            },
        )
        .unwrap();
        let plain = r.directional(&D).unwrap();
        let explicit = plain.fock_explicit.clone();
        let returned = plain.contribution.fock.clone();
        let integral = plain.explicit.fock_derivative.clone();
        drop(plain);
        let set = |multiple: f64, e: [f64; 2]| {
            *r.contribution().extra.lock().unwrap() = Some([0, 1].map(|s| {
                scaled(&explicit[s], multiple * FRACTION - 1.)
                    .axpy(1., &noise(n, e[s]))
                    .unwrap()
            }));
        };
        // No noise at two and three times the fraction: nothing is resolved,
        // and the sum handed on is the sum as assembled, to the bit.
        let mut controls = Vec::new();
        for multiple in [2., 3.] {
            set(multiple, [0.; 2]);
            let out = r.directional(&D).unwrap();
            for (s, integral) in integral.iter().enumerate() {
                let assembled = integral.axpy(1., &out.contribution.fock[s]).unwrap();
                assert_eq!(bits(&out.fock_explicit[s]), bits(&assembled));
                let (largest, defect) = measured(&assembled);
                assert!(defect < 1e-3 * SYMMETRY_TOLERANCE * largest, "{defect:e}");
            }
            controls.push(out);
        }
        // The case: each term's own largest element sets the size of its noise.
        let term = [0, 1].map(|s| {
            returned[s]
                .axpy(1., &scaled(&explicit[s], FRACTION - 1.))
                .unwrap()
                .max_abs()
        });
        set(1., term.map(|largest| 0.3 * SYMMETRY_TOLERANCE * largest));
        let out = r.directional(&D).unwrap();
        for (s, integral) in integral.iter().enumerate() {
            let resolution = r.fock()[s].max_abs();
            // The term went on as the contribution returned it: symmetric to
            // its own scale, with the noise still on it.
            let (largest, defect) = measured(&out.contribution.fock[s]);
            assert!(
                defect > 0.2 * SYMMETRY_TOLERANCE * largest
                    && defect < 0.9 * SYMMETRY_TOLERANCE * largest,
                "term {s}: {defect:e} of {largest:e}"
            );
            // The sum as assembled: over the tolerance of its own largest
            // element, far under that of the Fock matrix.
            let assembled = integral.axpy(1., &out.contribution.fock[s]).unwrap();
            let (largest, defect) = measured(&assembled);
            assert!(
                defect > 3. * SYMMETRY_TOLERANCE * largest,
                "sum {s}: {defect:e} of {largest:e}"
            );
            assert!(
                defect < 0.9 * SYMMETRY_TOLERANCE * resolution,
                "sum {s}: {defect:e} against {resolution:e}"
            );
            // What the solver was handed is its symmetric part, exactly.
            for i in 0..n {
                for j in 0..n {
                    let part = 0.5 * (assembled.get(i, j) + assembled.get(j, i));
                    assert_eq!(out.fock_explicit[s].get(i, j).to_bits(), part.to_bits());
                }
            }
            for pick in [density as Pick, fock, weighted] {
                let predicted = scaled(pick(&controls[0], s), 2.)
                    .axpy(-1., pick(&controls[1], s))
                    .unwrap();
                near(pick(&out, s), &predicted, 1e-11);
            }
            // The explicit derivative moves the answer: the prediction is not
            // one a refused or dropped perturbation would also meet.
            let moved = density(&controls[0], s)
                .axpy(-1., density(&controls[1], s))
                .unwrap()
                .max_abs();
            assert!(moved > 1e-4, "{moved:e}");
        }
        assert!(out.relaxed.residual < 1e-8);
        drop(out);
        drop(controls);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn an_asymmetry_the_fock_matrix_resolves_is_still_refused() {
    // The same cancelling pair with noise a thousand times the tolerance of
    // the Fock matrix's largest element. That is not rounding: it is refused
    // under the directional field, in words that name a Fock derivative, with
    // no output left behind.
    let ctx = Ctx::new();
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let n = b.n_functions();
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        Added {
            term: Term::new(&m, 0.35),
            extra: Mutex::new(None),
        },
    )
    .unwrap();
    let plain = r.directional(&D).unwrap();
    let explicit = plain.fock_explicit.clone();
    drop(plain);
    let resolution = r.fock()[0].max_abs();
    let live = ctx.memory().used();
    *r.contribution().extra.lock().unwrap() = Some([0, 1].map(|s| {
        scaled(&explicit[s], 1. / 30. - 1.)
            .axpy(1., &noise(n, 1e3 * SYMMETRY_TOLERANCE * resolution))
            .unwrap()
    }));
    let error = r.directional(&D).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(
        text.contains("cphf.directional: explicit Fock derivative"),
        "{text}"
    );
    assert_eq!(ctx.memory().used(), live);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
