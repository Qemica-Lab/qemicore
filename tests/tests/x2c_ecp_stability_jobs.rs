//! Opt-in orbital-Hessian evidence on the X2C and paired-ECP Hartree–Fock
//! routes.
//!
//! No eigenvalue here is checked against the code that produced it. The
//! references are a dense Hessian built by central differences of a
//! brute-force generalized-determinant energy (four-index contractions over
//! the dense integrals, complex two-component orbitals, a Taylor-series
//! exponential — none of the Fock builders, rotations or Hessian operators of
//! the engine), the analytic one-electron limit, the ordinary all-electron
//! route where the model potential is switched off, and — far more loosely —
//! the ordinary route on hydrogen, where the X2C core is the ordinary one to
//! a measured few `(Zα)²`. The restricted-open Hessian operators both routes
//! borrow are also compared with that brute-force Hessian element by element,
//! on the ordinary route and away from stationarity, where every term of
//! their shared-rotation correction is nonzero.

use qemicore_basis::{BasisSet, ecp_library};
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
        x2c::ScfStability,
    },
};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::{Atom, Molecule, Point, io};
use qemicore_scf::{
    ScfSettings, driver,
    guess::InitialGuess,
    model::{self, extended},
    rhf, rohf,
    rohf::Convention,
    soscf::{self, SecondOrder},
    stability::{Classes, Report, StabilityMode, StabilitySettings},
    uhf, x2c,
};
use qemicore_tensor::{dense::Matrix, linalg};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

/// Agreement asked of a Davidson eigenvalue against the finite-difference one.
/// The Richardson-extrapolated differences below are good to about `1e-8`,
/// and the bound is tight on purpose: the term the imaginary ROHF Hessian was
/// missing moved its lowest eigenvalue on LiH+ by `1.2e-6`.
const CURVATURE: f64 = 2e-7;

mod brute {
    //! A generalized (two-component, complex) single-determinant energy and
    //! its finite-difference Hessian, written without the engine.

    /// A complex number; the standard library has none.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Z {
        pub(crate) re: f64,
        pub(crate) im: f64,
    }

    impl Z {
        pub(crate) const ZERO: Self = Self { re: 0.0, im: 0.0 };
        pub(crate) const ONE: Self = Self { re: 1.0, im: 0.0 };
        fn add(self, o: Self) -> Self {
            Self {
                re: self.re + o.re,
                im: self.im + o.im,
            }
        }
        fn mul(self, o: Self) -> Self {
            Self {
                re: self.re * o.re - self.im * o.im,
                im: self.re * o.im + self.im * o.re,
            }
        }
        fn conj(self) -> Self {
            Self {
                re: self.re,
                im: -self.im,
            }
        }
        fn scale(self, s: f64) -> Self {
            Self {
                re: self.re * s,
                im: self.im * s,
            }
        }
    }

    /// Which determinant family the rotation parameters belong to.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Family {
        /// One orbital set, doubly occupied.
        Restricted,
        /// Two orbital sets, rotated independently.
        Unrestricted,
        /// One orbital set, both spins rotated by the same spatial generator.
        RestrictedOpen,
    }

    /// Which rotations: the four classes the report names, as the report
    /// means them, and the non-collinear rotations as such.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Class {
        Real,
        Spin,
        Complex,
        /// What the report calls `spin-flip`: alpha-into-beta rotations for
        /// the open-shell families, the imaginary triplet for the restricted
        /// one.
        SpinFlip,
        /// Occupied alpha into virtual beta and occupied beta into virtual
        /// alpha, real generators, whatever the family.
        NonCollinear,
        /// The same rotations with imaginary generators.
        NonCollinearImaginary,
    }

    /// A converged reference seen as numbers only: integrals, orbitals,
    /// occupations. Row-major throughout.
    pub(crate) struct Frame {
        /// Atomic orbitals.
        pub n: usize,
        /// Molecular orbitals per spin.
        pub m: usize,
        /// One-electron Hamiltonian of the route, `n × n`.
        pub h: Vec<f64>,
        /// `(μν|λσ)` at `((μ·n + ν)·n + λ)·n + σ`.
        pub eri: Vec<f64>,
        /// Nuclear or effective-ion repulsion.
        pub(crate) constant: f64,
        /// Alpha and beta orbital coefficients, `n × m`.
        pub orbitals: [Vec<f64>; 2],
        /// Alpha and beta electron counts.
        pub occupied: [usize; 2],
        pub family: Family,
    }

    impl Frame {
        /// Number of rotation parameters of a class.
        pub(crate) fn dimension(&self, class: Class) -> usize {
            self.pairs(class).len()
        }

        /// The (row, column, alpha factor, beta factor | spin-flip) list that
        /// defines one class: each entry is one parameter.
        fn pairs(&self, class: Class) -> Vec<Parameter> {
            let m = self.m;
            let [na, nb] = self.occupied;
            let mut out = Vec::new();
            let turns_spin_over = match class {
                Class::NonCollinear | Class::NonCollinearImaginary => true,
                Class::SpinFlip => self.family != Family::Restricted,
                Class::Real | Class::Spin | Class::Complex => false,
            };
            if turns_spin_over {
                // u: alpha-occupied into beta-virtual; v: beta-occupied into
                // alpha-virtual. Spin-orbital index is `spin·m + orbital`.
                for i in 0..na {
                    for a in nb..m {
                        out.push(Parameter::single(m + a, i));
                    }
                }
                for i in 0..nb {
                    for a in na..m {
                        out.push(Parameter::single(a, m + i));
                    }
                }
                return out;
            }
            match self.family {
                Family::Restricted => {
                    // Same-sign for the singlet classes, opposite and
                    // normalized for the triplet ones.
                    let (alpha, beta) = match class {
                        Class::Real | Class::Complex => (1.0, 1.0),
                        // The non-collinear classes returned above.
                        Class::Spin
                        | Class::SpinFlip
                        | Class::NonCollinear
                        | Class::NonCollinearImaginary => (
                            std::f64::consts::FRAC_1_SQRT_2,
                            -std::f64::consts::FRAC_1_SQRT_2,
                        ),
                    };
                    for i in 0..na {
                        for a in na..m {
                            out.push(Parameter {
                                entries: vec![(a, i, alpha), (m + a, m + i, beta)],
                            });
                        }
                    }
                }
                Family::Unrestricted => {
                    for i in 0..na {
                        for a in na..m {
                            out.push(Parameter::single(a, i));
                        }
                    }
                    for i in 0..nb {
                        for a in nb..m {
                            out.push(Parameter::single(m + a, m + i));
                        }
                    }
                }
                Family::RestrictedOpen => {
                    // closed→open, closed→virtual, open→virtual, each applied
                    // to both spins.
                    let both = |p: usize, q: usize| Parameter {
                        entries: vec![(p, q, 1.0), (m + p, m + q, 1.0)],
                    };
                    for i in 0..nb {
                        for t in nb..na {
                            out.push(both(t, i));
                        }
                    }
                    for i in 0..nb {
                        for a in na..m {
                            out.push(both(a, i));
                        }
                    }
                    for t in nb..na {
                        for a in na..m {
                            out.push(both(a, t));
                        }
                    }
                }
            }
            out
        }

        /// The anti-Hermitian generator of a parameter vector, `2m × 2m`.
        fn generator(&self, class: Class, theta: &[f64]) -> Vec<Z> {
            let dim = 2 * self.m;
            let imaginary = match class {
                Class::Complex | Class::NonCollinearImaginary => true,
                Class::SpinFlip => self.family == Family::Restricted,
                Class::Real | Class::Spin | Class::NonCollinear => false,
            };
            let mut a = vec![Z::ZERO; dim * dim];
            for (parameter, &value) in self.pairs(class).iter().zip(theta) {
                for &(p, q, factor) in &parameter.entries {
                    let x = value * factor;
                    if imaginary {
                        // `iΛ` with `Λ` real symmetric.
                        a[p * dim + q].im += x;
                        a[q * dim + p].im += x;
                    } else {
                        // Real skew-symmetric.
                        a[p * dim + q].re += x;
                        a[q * dim + p].re -= x;
                    }
                }
            }
            a
        }

        /// Energy of the determinant whose occupied spin orbitals are the
        /// reference's, rotated by `exp(A)`.
        pub(crate) fn energy(&self, class: Class, theta: &[f64]) -> f64 {
            let (n, m) = (self.n, self.m);
            let dim = 2 * m;
            let generator = self.generator(class, theta);
            // Density blocks D^{στ}_{μν} = Σ_i c_{μσ,i} conj(c_{ντ,i}).
            let mut density = vec![vec![Z::ZERO; n * n]; 4];
            for spin in 0..2 {
                for q in 0..self.occupied[spin] {
                    let column = exponential_column(&generator, dim, spin * m + q);
                    let mut amplitude = vec![Z::ZERO; 2 * n];
                    for sigma in 0..2 {
                        for mu in 0..n {
                            let mut sum = Z::ZERO;
                            for p in 0..m {
                                sum = sum.add(
                                    column[sigma * m + p].scale(self.orbitals[sigma][mu * m + p]),
                                );
                            }
                            amplitude[sigma * n + mu] = sum;
                        }
                    }
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            let block = &mut density[2 * sigma + tau];
                            for mu in 0..n {
                                for nu in 0..n {
                                    block[mu * n + nu] = block[mu * n + nu].add(
                                        amplitude[sigma * n + mu]
                                            .mul(amplitude[tau * n + nu].conj()),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            // The charge density's real part is all Coulomb and the
            // one-electron term can see: both operators are real symmetric.
            let total: Vec<f64> = (0..n * n)
                .map(|k| density[0][k].re + density[3][k].re)
                .collect();
            let mut energy = self.constant;
            for mu in 0..n {
                for nu in 0..n {
                    energy += self.h[mu * n + nu] * total[nu * n + mu];
                    let mut coulomb = 0.0;
                    for lam in 0..n {
                        for sig in 0..n {
                            coulomb += self.eri[((mu * n + nu) * n + lam) * n + sig]
                                * total[lam * n + sig];
                        }
                    }
                    energy += 0.5 * total[mu * n + nu] * coulomb;
                }
            }
            // Exchange, over all four spin blocks:
            // Σ (μν|λκ) conj(D^{στ}_{μκ}) D^{στ}_{νλ}.
            for block in &density {
                if block.iter().all(|z| *z == Z::ZERO) {
                    continue;
                }
                for mu in 0..n {
                    for kap in 0..n {
                        let mut sum = Z::ZERO;
                        for nu in 0..n {
                            for lam in 0..n {
                                sum = sum.add(
                                    block[nu * n + lam]
                                        .scale(self.eri[((mu * n + nu) * n + lam) * n + kap]),
                                );
                            }
                        }
                        energy -= 0.5 * block[mu * n + kap].conj().mul(sum).re;
                    }
                }
            }
            energy
        }

        /// `F_σ = h + J(P_α + P_β) − K(P_σ)` at these orbitals, in the atomic
        /// basis, by explicit four-index contraction.
        pub(crate) fn spin_focks(&self) -> [Vec<f64>; 2] {
            let (n, m) = (self.n, self.m);
            let density = |spin: usize| {
                let c = &self.orbitals[spin];
                let mut p = vec![0.0; n * n];
                for mu in 0..n {
                    for nu in 0..n {
                        p[mu * n + nu] = (0..self.occupied[spin])
                            .map(|i| c[mu * m + i] * c[nu * m + i])
                            .sum();
                    }
                }
                p
            };
            let spin_density = [density(0), density(1)];
            [0, 1].map(|spin| {
                let mut fock = self.h.clone();
                for mu in 0..n {
                    for nu in 0..n {
                        let mut sum = 0.0;
                        for lam in 0..n {
                            for sig in 0..n {
                                let total =
                                    spin_density[0][lam * n + sig] + spin_density[1][lam * n + sig];
                                sum += self.eri[((mu * n + nu) * n + lam) * n + sig] * total
                                    - self.eri[((mu * n + lam) * n + nu) * n + sig]
                                        * spin_density[spin][lam * n + sig];
                            }
                        }
                        fock[mu * n + nu] += sum;
                    }
                }
                fock
            })
        }

        /// First derivatives of [`Frame::energy`] at these orbitals, by
        /// central differences at two steps and one Richardson extrapolation.
        pub(crate) fn gradient(&self, class: Class) -> Vec<f64> {
            let dim = self.dimension(class);
            let slope = |p: usize, step: f64| {
                let mut theta = vec![0.0; dim];
                theta[p] = step;
                let forward = self.energy(class, &theta);
                theta[p] = -step;
                (forward - self.energy(class, &theta)) / (2.0 * step)
            };
            (0..dim)
                .map(|p| (4.0 * slope(p, STEP) - slope(p, 2.0 * STEP)) / 3.0)
                .collect()
        }

        /// Largest closed–virtual element of `F_β − F_α` in the orbital basis,
        /// which is the exchange of the open shell: `Σ_t (a t|t i)`. Zero
        /// unless closed, open and virtual orbitals are all present.
        pub(crate) fn closed_virtual_spin_gap(&self) -> f64 {
            let (n, m) = (self.n, self.m);
            let [na, nb] = self.occupied;
            let c = &self.orbitals[0];
            let mut largest = 0.0_f64;
            for i in 0..nb {
                for a in na..m {
                    let mut sum = 0.0;
                    for t in nb..na {
                        for mu in 0..n {
                            for nu in 0..n {
                                for lam in 0..n {
                                    for sig in 0..n {
                                        sum += c[mu * m + a]
                                            * c[nu * m + t]
                                            * c[lam * m + t]
                                            * c[sig * m + i]
                                            * self.eri[((mu * n + nu) * n + lam) * n + sig];
                                    }
                                }
                            }
                        }
                    }
                    largest = largest.max(sum.abs());
                }
            }
            largest
        }

        /// What a restricted-open Hessian would be if it were only the
        /// unrestricted one seen through shared rotations: the finite-difference
        /// Hessian of the two-orbital-set energy at these orbitals, projected
        /// onto closed→open (a beta rotation), closed→virtual (both spins) and
        /// open→virtual (an alpha rotation).
        ///
        /// It is not the restricted-open Hessian. A shared rotation also turns
        /// occupied alpha orbitals among themselves and virtual beta orbitals
        /// among themselves, which the unrestricted parameters cannot express,
        /// and at a restricted-open solution the two spins still carry equal
        /// and opposite gradients for those turns to couple to.
        pub(crate) fn projected_unrestricted_hessian(&self, class: Class) -> Vec<Vec<f64>> {
            assert_eq!(self.family, Family::RestrictedOpen);
            let m = self.m;
            let [na, nb] = self.occupied;
            let unrestricted = Self {
                n: self.n,
                m,
                h: self.h.clone(),
                eri: self.eri.clone(),
                constant: self.constant,
                orbitals: self.orbitals.clone(),
                occupied: self.occupied,
                family: Family::Unrestricted,
            }
            .hessian(class);
            let alpha = |i: usize, a: usize| i * (m - na) + (a - na);
            let beta = |i: usize, a: usize| na * (m - na) + i * (m - nb) + (a - nb);
            // Each shared parameter as the unrestricted parameters it moves,
            // in the order `pairs` lists the shared ones.
            let mut embedding: Vec<Vec<usize>> = Vec::new();
            for i in 0..nb {
                for t in nb..na {
                    embedding.push(vec![beta(i, t)]);
                }
            }
            for i in 0..nb {
                for a in na..m {
                    embedding.push(vec![alpha(i, a), beta(i, a)]);
                }
            }
            for t in nb..na {
                for a in na..m {
                    embedding.push(vec![alpha(t, a)]);
                }
            }
            assert_eq!(embedding.len(), self.dimension(class));
            embedding
                .iter()
                .map(|p| {
                    embedding
                        .iter()
                        .map(|q| {
                            p.iter()
                                .flat_map(|&x| q.iter().map(move |&y| (x, y)))
                                .map(|(x, y)| unrestricted[x][y])
                                .sum()
                        })
                        .collect()
                })
                .collect()
        }

        /// Dense Hessian of [`Frame::energy`] at the reference, by central
        /// differences at two steps and one Richardson extrapolation.
        pub(crate) fn hessian(&self, class: Class) -> Vec<Vec<f64>> {
            let coarse = self.differences(class, 2.0 * STEP);
            let fine = self.differences(class, STEP);
            fine.iter()
                .zip(&coarse)
                .map(|(f, c)| f.iter().zip(c).map(|(f, c)| (4.0 * f - c) / 3.0).collect())
                .collect()
        }

        fn differences(&self, class: Class, step: f64) -> Vec<Vec<f64>> {
            let dim = self.dimension(class);
            let at = |moves: &[(usize, f64)]| {
                let mut theta = vec![0.0; dim];
                for &(index, amount) in moves {
                    theta[index] += amount;
                }
                self.energy(class, &theta)
            };
            let origin = at(&[]);
            let second = |p: usize, q: usize| {
                if p == q {
                    (at(&[(p, step)]) - 2.0 * origin + at(&[(p, -step)])) / (step * step)
                } else {
                    (at(&[(p, step), (q, step)])
                        - at(&[(p, step), (q, -step)])
                        - at(&[(p, -step), (q, step)])
                        + at(&[(p, -step), (q, -step)]))
                        / (4.0 * step * step)
                }
            };
            let mut out = vec![vec![0.0; dim]; dim];
            for (p, q) in (0..dim).flat_map(|p| (0..=p).map(move |q| (p, q))) {
                let value = second(p, q);
                out[p][q] = value;
                out[q][p] = value;
            }
            out
        }
    }

    /// Finite-difference step in radians.
    const STEP: f64 = 4e-3;

    /// One rotation parameter: the generator entries it sets, with factors.
    struct Parameter {
        entries: Vec<(usize, usize, f64)>,
    }

    impl Parameter {
        fn single(p: usize, q: usize) -> Self {
            Self {
                entries: vec![(p, q, 1.0)],
            }
        }
    }

    /// Column `q` of `exp(A)` by its Taylor series.
    fn exponential_column(a: &[Z], dim: usize, q: usize) -> Vec<Z> {
        let mut term = vec![Z::ZERO; dim];
        term[q] = Z::ONE;
        let mut sum = term.clone();
        for order in 1..200 {
            let mut next = vec![Z::ZERO; dim];
            for (p, slot) in next.iter_mut().enumerate() {
                let mut value = Z::ZERO;
                for (r, t) in term.iter().enumerate() {
                    value = value.add(a[p * dim + r].mul(*t));
                }
                *slot = value.scale(1.0 / f64::from(order));
            }
            term = next;
            let mut largest = 0.0_f64;
            for (s, t) in sum.iter_mut().zip(&term) {
                *s = s.add(*t);
                largest = largest.max(t.re.abs()).max(t.im.abs());
            }
            if largest < 1e-18 {
                break;
            }
        }
        sum
    }
}

use brute::{Class, Family, Frame};

fn row_major(matrix: &Matrix<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(matrix.rows() * matrix.cols());
    for i in 0..matrix.rows() {
        for j in 0..matrix.cols() {
            out.push(matrix.get(i, j));
        }
    }
    out
}

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap()
}

fn dense_integrals(ctx: &Ctx, basis: &BasisSet) -> Vec<f64> {
    MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap()
}

/// Tight Davidson controls: the comparison is of eigenvalues, so the solver's
/// own tolerance must not be the larger error.
fn check() -> StabilitySettings {
    StabilitySettings {
        mode: StabilityMode::Check,
        tolerance: 1e-7,
        max_iterations: 200,
        ..StabilitySettings::default()
    }
}

/// Lowest eigenvalue of the finite-difference Hessian; `+∞` for a class with
/// nothing to rotate, which is the solver's own convention for an empty space.
fn lowest(ctx: &Ctx, frame: &Frame, class: Class) -> f64 {
    let dim = frame.dimension(class);
    if dim == 0 {
        return f64::INFINITY;
    }
    lowest_of(ctx, &frame.hessian(class))
}

/// Lowest eigenvalue of a dense symmetric matrix held as rows.
fn lowest_of(ctx: &Ctx, hessian: &[Vec<f64>]) -> f64 {
    let dim = hessian.len();
    let mut dense = Matrix::zeros(dim, dim);
    for (p, row) in hessian.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            dense.set(p, q, *value);
        }
    }
    linalg::eigh(ctx, &dense).unwrap().0[0]
}

/// What a restricted-open fixture is worth as a test of the shared-rotation
/// curvature terms: how far the lowest eigenvalue of each class would be off
/// without them, from brute force alone. A fixture on which that is inside
/// [`CURVATURE`] would pass with the terms missing — as the imaginary ones
/// once were. On LiH+ the real class moves by `1.0e-5` and the imaginary one
/// by `1.2e-6`.
fn shared_rotation_terms_are_resolved(ctx: &Ctx, label: &str, frame: &Frame) {
    for class in [Class::Real, Class::Complex] {
        let exact = lowest(ctx, frame, class);
        let projected = lowest_of(ctx, &frame.projected_unrestricted_hessian(class));
        assert!(
            (exact - projected).abs() > 3.0 * CURVATURE,
            "{label} {class:?}: the projected unrestricted Hessian gives {projected:.10}, \
             the restricted-open one {exact:.10}; the fixture cannot tell them apart"
        );
    }
}

fn agree(label: &str, got: f64, want: f64) {
    if want.is_infinite() {
        assert!(got.is_infinite() && got > 0.0, "{label}: got {got}");
        return;
    }
    assert!(
        (got - want).abs() < CURVATURE,
        "{label}: Davidson gives {got:.10}, finite differences give {want:.10}"
    );
}

/// Every class a report carries, against the brute-force Hessian of the same
/// class on the same frame.
fn compare(ctx: &Ctx, label: &str, frame: &Frame, report: &Report, reference_energy: f64) {
    let at_reference = frame.energy(Class::Real, &vec![0.0; frame.dimension(Class::Real)]);
    assert!(
        (at_reference - reference_energy).abs() < 1e-9,
        "{label}: the brute-force energy {at_reference:.12} is not the reference's \
         {reference_energy:.12}"
    );
    assert!(report.converged, "{label}: Davidson did not converge");
    assert_eq!(report.follows, 0);
    agree(
        &format!("{label} real"),
        report.internal,
        lowest(ctx, frame, Class::Real),
    );
    match frame.family {
        Family::Restricted => {
            agree(
                &format!("{label} spin"),
                report.spin.expect("spin class"),
                lowest(ctx, frame, Class::Spin),
            );
            closed_shell_spin_flip_is_half_an_answer(ctx, label, frame, report);
        }
        Family::Unrestricted | Family::RestrictedOpen => assert!(report.spin.is_none()),
    }
    agree(
        &format!("{label} complex"),
        report.complex.expect("complex class"),
        lowest(ctx, frame, Class::Complex),
    );
    agree(
        &format!("{label} spin-flip"),
        report.spin_flip.expect("spin-flip class"),
        lowest(ctx, frame, Class::SpinFlip),
    );
}

/// Every eigenvalue of a dense symmetric matrix held as rows, ascending.
fn spectrum(ctx: &Ctx, hessian: &[Vec<f64>]) -> Vec<f64> {
    let dim = hessian.len();
    let mut dense = Matrix::zeros(dim, dim);
    for (p, row) in hessian.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            dense.set(p, q, *value);
        }
    }
    linalg::eigh(ctx, &dense).unwrap().0
}

/// What a closed-shell report's `spin-flip` is, and is not, from brute force.
///
/// The comparison in [`compare`] rotates the brute-force determinant the way
/// the report's class is defined — the imaginary triplet — so by itself it
/// cannot say whether that class answers the non-collinear question. This
/// does: the Hessian over the genuine spin-flip rotations (occupied alpha
/// into virtual beta and occupied beta into virtual alpha, twice the
/// parameters) has the real-triplet and imaginary-triplet spectra together as
/// its spectrum, with real and with imaginary generators alike. So the lowest
/// non-collinear eigenvalue of a closed shell is the lower of the report's
/// `spin` and `spin-flip`, never `spin-flip` alone — which is why a request
/// for `spin_flip` without `real` is refused on RHF. And the imaginary
/// triplet is half the imaginary singlet: `spin-flip` carries no number the
/// `complex` class does not.
fn closed_shell_spin_flip_is_half_an_answer(
    ctx: &Ctx,
    label: &str,
    frame: &Frame,
    report: &Report,
) {
    let (spin, spin_flip) = (report.spin.unwrap(), report.spin_flip.unwrap());
    let genuine = spectrum(ctx, &frame.hessian(Class::NonCollinear));
    let mut halves = spectrum(ctx, &frame.hessian(Class::Spin));
    halves.extend(spectrum(ctx, &frame.hessian(Class::SpinFlip)));
    halves.sort_by(f64::total_cmp);
    assert_eq!(genuine.len(), halves.len(), "{label}");
    for (index, (whole, half)) in genuine.iter().zip(&halves).enumerate() {
        assert!(
            (whole - half).abs() < CURVATURE,
            "{label}: non-collinear eigenvalue {index} is {whole:.10}, the two triplets \
             together give {half:.10}"
        );
    }
    agree(
        &format!("{label} non-collinear = min(spin, spin-flip)"),
        spin.min(spin_flip),
        genuine[0],
    );
    agree(
        &format!("{label} non-collinear, imaginary generators"),
        spin.min(spin_flip),
        lowest(ctx, frame, Class::NonCollinearImaginary),
    );
    agree(
        &format!("{label} spin-flip = complex / 2"),
        spin_flip,
        0.5 * lowest(ctx, frame, Class::Complex),
    );
}

fn tight() -> x2c::Settings {
    x2c::Settings {
        convergence: 1e-11,
        ..x2c::Settings::default()
    }
}

fn x2c_frame(
    ctx: &Ctx,
    basis: &BasisSet,
    hamiltonian: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    constant: f64,
    orbitals: [&Matrix<f64>; 2],
    occupied: [usize; 2],
    family: Family,
) -> Frame {
    Frame {
        n: basis.n_functions(),
        m: orbitals[0].cols(),
        h: row_major(&hamiltonian.hcore),
        eri: dense_integrals(ctx, basis),
        constant,
        orbitals: [row_major(orbitals[0]), row_major(orbitals[1])],
        occupied,
        family,
    }
}

#[test]
fn x2c_rhf_eigenvalues_match_the_finite_difference_hessian_in_all_four_classes() {
    let ctx = Ctx::new();
    for (label, atoms, basis) in [
        (
            "H2/6-31G",
            vec![("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
            "6-31G",
        ),
        (
            "LiH/STO-3G",
            vec![("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.0])],
            "STO-3G",
        ),
    ] {
        let mol = molecule(&atoms, 0, 1);
        let basis = BasisSet::build(basis, &mol).unwrap();
        let state = x2c::run_rhf(&ctx, &mol, &basis, tight()).unwrap();
        let report = x2c::stability::rhf(&ctx, &mol, &basis, &state, check()).unwrap();
        let frame = x2c_frame(
            &ctx,
            &basis,
            &state.hamiltonian,
            state.energy_nuclear(),
            [state.coefficients(), state.coefficients()],
            [state.n_occupied(); 2],
            Family::Restricted,
        );
        compare(&ctx, label, &frame, &report, state.energy_total());
        // Near equilibrium every class is a minimum, and says so.
        assert!(!report.is_unstable(1e-6), "{label}: {report:?}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn x2c_open_shell_eigenvalues_match_the_finite_difference_hessian() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.0])], 1, 2);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();

    let state = x2c::run_uhf(&ctx, &mol, &basis, tight()).unwrap();
    let report = x2c::stability::uhf(&ctx, &mol, &basis, &state, check()).unwrap();
    let frame = x2c_frame(
        &ctx,
        &basis,
        &state.hamiltonian,
        state.energy_nuclear(),
        [&state.alpha().coefficients, &state.beta().coefficients],
        [state.alpha().n_occupied, state.beta().n_occupied],
        Family::Unrestricted,
    );
    compare(&ctx, "LiH+ UHF", &frame, &report, state.energy_total());
    drop(state);

    for convention in [Convention::Roothaan, Convention::Davidson] {
        let state = x2c::run_rohf(&ctx, &mol, &basis, tight(), convention).unwrap();
        let report = x2c::stability::rohf(&ctx, &mol, &basis, &state, check()).unwrap();
        let occupation = state.occupation();
        let frame = x2c_frame(
            &ctx,
            &basis,
            &state.hamiltonian,
            state.energy_nuclear(),
            [state.coefficients(), state.coefficients()],
            [occupation.alpha, occupation.beta],
            Family::RestrictedOpen,
        );
        shared_rotation_terms_are_resolved(&ctx, "LiH+ ROHF", &frame);
        compare(
            &ctx,
            &format!("LiH+ ROHF {convention:?}"),
            &frame,
            &report,
            state.energy_total(),
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

// ---------------------------------------------------------------------------
// The paired-ECP route.
// ---------------------------------------------------------------------------

fn pair(ctx: &Ctx, name: &str, mol: &Molecule) -> ecp_library::PairedBasis {
    ecp_library::build(ctx, name, mol).unwrap()
}

fn sites(pair: &ecp_library::PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

/// The controls a paired job resolves to.
fn model_settings() -> extended::Settings {
    extended::Settings {
        envelope: ENVELOPE,
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..model::Settings::default()
        },
    }
}

/// The model route's own one-electron operator, assembled here from the
/// kinetic integrals and the attraction the reference retained.
fn model_core(ctx: &Ctx, pair: &ecp_library::PairedBasis, terms: &analytic::Terms) -> Matrix<f64> {
    let kinetic = MdEngine
        .one_electron(
            ctx,
            pair.molecule(),
            pair.basis(),
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    kinetic.axpy(1.0, &terms.hamiltonian.attraction).unwrap()
}

fn model_frame(
    ctx: &Ctx,
    pair: &ecp_library::PairedBasis,
    terms: &analytic::Terms,
    orbitals: [&Matrix<f64>; 2],
    occupied: [usize; 2],
    family: Family,
) -> Frame {
    Frame {
        n: pair.basis().n_functions(),
        m: orbitals[0].cols(),
        h: row_major(&model_core(ctx, pair, terms)),
        eri: dense_integrals(ctx, pair.basis()),
        constant: terms.hamiltonian.nuclear_repulsion,
        orbitals: [row_major(orbitals[0]), row_major(orbitals[1])],
        occupied,
        family,
    }
}

/// Sodium hydride with the sodium core replaced: two valence electrons in ten
/// functions, so the two-electron part of every class is exercised with the
/// semilocal projectors inside the Fock matrix.
#[test]
fn ecp_rhf_eigenvalues_match_the_finite_difference_hessian_in_all_four_classes() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Na", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.4])], 0, 1);
    let pair = pair(&ctx, "LANL2DZ+6-31G", &mol);
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());
    let state = extended::run_rhf(&ctx, mol, basis, &sites, model_settings())
        .unwrap()
        .result;
    let report =
        extended::stability::rhf(&ctx, mol, basis, &state, model_settings(), check()).unwrap();
    let frame = model_frame(
        &ctx,
        &pair,
        &state.model,
        [&state.scf.coefficients, &state.scf.coefficients],
        [state.scf.n_occupied; 2],
        Family::Restricted,
    );
    assert_eq!((frame.n, frame.occupied), (10, [1, 1]));
    compare(&ctx, "NaH ECP-RHF", &frame, &report, state.scf.energy_total);
    // The analysis returns everything it reserved; the pair keeps its own.
    let held = ctx.memory().used();
    extended::stability::rhf(&ctx, mol, basis, &state, model_settings(), check()).unwrap();
    assert_eq!(ctx.memory().used(), held);
    // The closed-shell entry refuses what the X2C one does: a negative
    // threshold, and the imaginary triplet without the real one.
    for bad in [
        StabilitySettings {
            threshold: -1e-6,
            ..check()
        },
        StabilitySettings {
            classes: Classes {
                real: false,
                complex: true,
                spin_flip: true,
            },
            ..check()
        },
    ] {
        let error =
            extended::stability::rhf(&ctx, mol, basis, &state, model_settings(), bad).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error:?}");
    }
    assert_eq!(ctx.memory().used(), held);
}

/// The same molecule as a valence triplet: both open-shell families, with two
/// electrons of one spin so that exchange between them is in the Hessian.
#[test]
fn ecp_open_shell_eigenvalues_match_the_finite_difference_hessian() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Na", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.4])], 0, 3);
    let pair = pair(&ctx, "LANL2DZ+6-31G", &mol);
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());

    let state = extended::run_uhf(&ctx, mol, basis, &sites, model_settings())
        .unwrap()
        .result;
    let report = extended::stability::uhf(&ctx, mol, basis, &state, check()).unwrap();
    let frame = model_frame(
        &ctx,
        &pair,
        state.model(),
        [&state.alpha().coefficients, &state.beta().coefficients],
        [state.alpha().n_occupied, state.beta().n_occupied],
        Family::Unrestricted,
    );
    assert_eq!(frame.occupied, [2, 0]);
    compare(
        &ctx,
        "NaH triplet ECP-UHF",
        &frame,
        &report,
        state.energy_total(),
    );
    drop(state);

    let state = extended::run_rohf(
        &ctx,
        mol,
        basis,
        &sites,
        model_settings(),
        Convention::Roothaan,
    )
    .unwrap()
    .result;
    let report = extended::stability::rohf(&ctx, mol, basis, &state, check()).unwrap();
    let frame = model_frame(
        &ctx,
        &pair,
        state.model(),
        [state.coefficients(), state.coefficients()],
        [2, 0],
        Family::RestrictedOpen,
    );
    compare(
        &ctx,
        "NaH triplet ECP-ROHF",
        &frame,
        &report,
        state.energy_total(),
    );
}

/// Sodium–helium: the helium pair closed under one open sodium electron. The
/// only fixture on this route whose restricted-open reference has closed, open
/// and virtual orbitals at once, so that the two spin Fock matrices differ in
/// the closed–virtual block (by `3e-3` Eh) with the semilocal projectors
/// inside them.
///
/// What it does not do is resolve the shared-rotation curvature terms: its
/// lowest modes do not involve them, and the projected unrestricted Hessian
/// has the same lowest real eigenvalue to `1e-12`. That resolution is
/// established on LiH+ above, through the analysis both routes share.
#[test]
fn ecp_doublet_over_a_closed_shell_matches_the_finite_difference_hessian() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Na", [0.0, 0.0, 0.0]), ("He", [0.0, 0.0, 3.0])], 0, 2);
    let pair = pair(&ctx, "LANL2DZ+6-31G", &mol);
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());

    let state = extended::run_uhf(&ctx, mol, basis, &sites, model_settings())
        .unwrap()
        .result;
    let report = extended::stability::uhf(&ctx, mol, basis, &state, check()).unwrap();
    let frame = model_frame(
        &ctx,
        &pair,
        state.model(),
        [&state.alpha().coefficients, &state.beta().coefficients],
        [state.alpha().n_occupied, state.beta().n_occupied],
        Family::Unrestricted,
    );
    assert_eq!(frame.occupied, [2, 1]);
    compare(&ctx, "NaHe ECP-UHF", &frame, &report, state.energy_total());
    drop(state);

    for convention in [Convention::Roothaan, Convention::Davidson] {
        let state = extended::run_rohf(&ctx, mol, basis, &sites, model_settings(), convention)
            .unwrap()
            .result;
        let report = extended::stability::rohf(&ctx, mol, basis, &state, check()).unwrap();
        let frame = model_frame(
            &ctx,
            &pair,
            state.model(),
            [state.coefficients(), state.coefficients()],
            [2, 1],
            Family::RestrictedOpen,
        );
        // The fixture is only worth having if the spin Fock matrices really
        // differ where the correction acts: the closed–virtual block of
        // `F_β − F_α` in the orbital basis, rebuilt here by brute force.
        assert!(
            frame.closed_virtual_spin_gap() > 1e-3,
            "the closed-virtual spin gap is negligible on this fixture"
        );
        compare(
            &ctx,
            &format!("NaHe ECP-ROHF {convention:?}"),
            &frame,
            &report,
            state.energy_total(),
        );
    }
}

/// One valence electron has no electron repulsion to speak of: the determinant
/// energy is `⟨φ|h|φ⟩`, the converged orbital is the lowest eigenvector of the
/// model core Hamiltonian, and the orbital Hessian is known in closed form.
/// Real and imaginary rotations both cost `2(ε₁ − ε₀)`; turning the spin over
/// in the same spatial orbital costs nothing, so the spin-flip class has an
/// exact zero mode.
#[test]
fn one_valence_electron_reaches_the_analytic_limit_on_the_ecp_route() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Na", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.4])], 1, 2);
    let pair = pair(&ctx, "LANL2DZ+6-31G", &mol);
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());

    let uhf_state = extended::run_uhf(&ctx, mol, basis, &sites, model_settings())
        .unwrap()
        .result;
    // Generalized eigenvalues of the model core Hamiltonian, by symmetric
    // orthogonalization: no SCF, no Fock builder.
    let core = model_core(&ctx, &pair, uhf_state.model());
    let overlap = MdEngine
        .one_electron(
            &ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let x = linalg::sqrt_inv_sym(&ctx, &overlap, 1e-10).unwrap();
    let levels = linalg::eigh(
        &ctx,
        &x.transpose().matmul(&core).unwrap().matmul(&x).unwrap(),
    )
    .unwrap()
    .0;
    let gap = 2.0 * (levels[1] - levels[0]);
    assert!(gap > 1e-3, "the fixture has a degenerate ground level");

    let limit = |label: &str, report: &Report| {
        assert!(report.converged, "{label}");
        for (class, got, want) in [
            ("real", report.internal, gap),
            ("complex", report.complex.unwrap(), gap),
            ("spin-flip", report.spin_flip.unwrap(), 0.0),
        ] {
            assert!(
                (got - want).abs() < 1e-7,
                "{label} {class}: {got:.10} against the closed form {want:.10}"
            );
        }
        assert!(report.spin.is_none());
        // A zero mode is not an instability at the default threshold.
        assert!(!report.is_unstable(1e-6));
    };
    limit(
        "NaH+ ECP-UHF",
        &extended::stability::uhf(&ctx, mol, basis, &uhf_state, check()).unwrap(),
    );
    drop(uhf_state);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let state = extended::run_rohf(&ctx, mol, basis, &sites, model_settings(), convention)
            .unwrap()
            .result;
        limit(
            "NaH+ ECP-ROHF",
            &extended::stability::rohf(&ctx, mol, basis, &state, check()).unwrap(),
        );
    }
}

fn ordinary(mode: StabilitySettings) -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        guess: InitialGuess::Core,
        stability: mode,
        ..ScfSettings::default()
    }
}

fn same(label: &str, got: &Report, want: &Report) {
    assert!(got.converged && want.converged, "{label}");
    let pairs = got.eigenvalues();
    let reference = want.eigenvalues();
    assert_eq!(pairs.len(), reference.len(), "{label}: {got:?} vs {want:?}");
    for ((class, value), (expected_class, expected)) in pairs.into_iter().zip(reference) {
        assert_eq!(class, expected_class, "{label}");
        assert!(
            (value - expected).abs() < 1e-8,
            "{label} {class}: this route gives {value:.12}, the ordinary route {expected:.12}"
        );
    }
}

/// Hydrogen in the composite pair carries no potential and no removed core,
/// so the paired route's operator is the ordinary all-electron one and its
/// analysis must reproduce the ordinary route's own report — the two code
/// paths meet here, including the unrestricted sequence this route repeats
/// instead of calling.
#[test]
fn without_a_potential_the_ecp_route_reproduces_the_ordinary_reports() {
    let ctx = Ctx::new();
    let engine = MdEngine;
    for (label, separation, multiplicity) in [
        ("H2", 1.4, 1),
        ("stretched H2", 4.8, 1),
        ("triplet H2", 1.4, 3),
    ] {
        let mol = molecule(
            &[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, separation])],
            0,
            multiplicity,
        );
        let ordinary_basis = BasisSet::build("6-31G", &mol).unwrap();
        let pair = pair(&ctx, "LANL2DZ+6-31G", &mol);
        let sites = sites(&pair);
        let (model_mol, basis) = (pair.molecule(), pair.basis());

        if multiplicity == 1 {
            let reference = rhf::run(&ctx, &mol, &ordinary_basis, &engine, ordinary(check()))
                .unwrap()
                .stability
                .unwrap();
            let state = extended::run_rhf(&ctx, model_mol, basis, &sites, model_settings())
                .unwrap()
                .result;
            let report =
                extended::stability::rhf(&ctx, model_mol, basis, &state, model_settings(), check())
                    .unwrap();
            same(&format!("{label} RHF"), &report, &reference);
            // The stretched bond is the textbook restricted saddle: stable
            // against restricted rotations, unstable against breaking spin.
            assert_eq!(
                report.needs_unrestricted(1e-6),
                separation > 4.0,
                "{label}: {report:?}"
            );
        }

        let reference = uhf::run(&ctx, &mol, &ordinary_basis, &engine, ordinary(check()))
            .unwrap()
            .stability
            .unwrap();
        let state = extended::run_uhf(&ctx, model_mol, basis, &sites, model_settings())
            .unwrap()
            .result;
        let report = extended::stability::uhf(&ctx, model_mol, basis, &state, check()).unwrap();
        same(&format!("{label} UHF"), &report, &reference);
        // From the core guess both spins start alike, so the stretched
        // singlet converges onto the restricted saddle, and the unrestricted
        // real class is where that shows.
        assert_eq!(
            report.is_followable(1e-6),
            separation > 4.0 && multiplicity == 1,
            "{label}: {report:?}"
        );
        drop(state);

        if multiplicity == 3 {
            let reference = rohf::run_with(
                &ctx,
                &mol,
                &ordinary_basis,
                &engine,
                ordinary(check()),
                Convention::Roothaan,
            )
            .unwrap()
            .stability
            .unwrap();
            let state = extended::run_rohf(
                &ctx,
                model_mol,
                basis,
                &sites,
                model_settings(),
                Convention::Roothaan,
            )
            .unwrap()
            .result;
            let report =
                extended::stability::rohf(&ctx, model_mol, basis, &state, check()).unwrap();
            same(&format!("{label} ROHF"), &report, &reference);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Largest eigenvalue, in magnitude, of `h_X2C − (T + V)` over the
/// orthonormalized basis: how far the decoupled core is from the ordinary one,
/// as an operator, from ordinary one-electron integrals built here.
fn core_shift(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, decoupled: &Matrix<f64>) -> f64 {
    let one = |operator| {
        MdEngine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .unwrap()
    };
    let ordinary = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let x = linalg::sqrt_inv_sym(ctx, &one(OneElectronOperator::Overlap), 1e-10).unwrap();
    let difference = decoupled.axpy(-1.0, &ordinary).unwrap();
    let levels = linalg::eigh(
        ctx,
        &x.transpose()
            .matmul(&difference)
            .unwrap()
            .matmul(&x)
            .unwrap(),
    )
    .unwrap()
    .0;
    levels.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Hydrogen is as close to the non-relativistic limit as the X2C route comes
/// through its public surface: the speed of light is pinned, so the limit is
/// approached through the nuclear charge instead. How close is measured, not
/// assumed: `δ`, the norm of the difference between the decoupled core and the
/// ordinary `T + V`, is `2.5e-4` Eh at 1.4 bohr, a few `(Zα)²`. Every curvature
/// must then sit within a small multiple of `δ` of the ordinary route's own
/// report, since the core is the only thing that differs (the largest shift
/// seen is `0.72 δ`, on the triplet; a wrong operator would be off by tenths
/// of a Hartree) — and must not coincide with it, or the analysis would not be
/// reading the decoupled operator at all. This is a consistency check of
/// order `δ`, far looser than the finite-difference comparisons above.
#[test]
fn hydrogen_on_the_x2c_route_is_the_ordinary_report_to_the_size_of_the_core_shift() {
    const ALPHA_SQUARED: f64 = 5.325_135_4e-5;
    let ctx = Ctx::new();
    let engine = MdEngine;
    let near = |label: &str, got: &Report, want: &Report, delta: f64| {
        assert!(got.converged && want.converged, "{label}");
        assert!(
            delta > 0.01 * ALPHA_SQUARED && delta < 10.0 * ALPHA_SQUARED,
            "{label}: the core shift {delta:.3e} is not of order alpha squared"
        );
        let (pairs, reference) = (got.eigenvalues(), want.eigenvalues());
        assert_eq!(pairs.len(), reference.len(), "{label}: {got:?} vs {want:?}");
        let mut moved = 0.0_f64;
        for ((class, value), (expected_class, expected)) in pairs.into_iter().zip(reference) {
            assert_eq!(class, expected_class, "{label}");
            let shift = (value - expected).abs();
            assert!(
                shift < 4.0 * delta,
                "{label} {class}: X2C gives {value:.10}, the ordinary route {expected:.10}, \
                 core shift {delta:.3e}"
            );
            moved = moved.max(shift);
        }
        assert!(
            moved > 1e-3 * delta,
            "{label}: the X2C report is the ordinary one to {moved:.1e}"
        );
    };
    for (label, separation, multiplicity) in [
        ("H2", 1.4, 1),
        ("stretched H2", 4.8, 1),
        ("triplet H2", 1.4, 3),
    ] {
        let mol = molecule(
            &[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, separation])],
            0,
            multiplicity,
        );
        let basis = BasisSet::build("6-31G", &mol).unwrap();
        if multiplicity == 1 {
            let reference = rhf::run(&ctx, &mol, &basis, &engine, ordinary(check()))
                .unwrap()
                .stability
                .unwrap();
            let state = x2c::run_rhf(&ctx, &mol, &basis, tight()).unwrap();
            let delta = core_shift(&ctx, &mol, &basis, &state.hamiltonian.hcore);
            let report = x2c::stability::rhf(&ctx, &mol, &basis, &state, check()).unwrap();
            near(&format!("{label} RHF"), &report, &reference, delta);
            assert_eq!(
                report.needs_unrestricted(1e-6),
                reference.needs_unrestricted(1e-6)
            );
        }
        let reference = uhf::run(&ctx, &mol, &basis, &engine, ordinary(check()))
            .unwrap()
            .stability
            .unwrap();
        let state = x2c::run_uhf(&ctx, &mol, &basis, tight()).unwrap();
        let delta = core_shift(&ctx, &mol, &basis, &state.hamiltonian.hcore);
        let report = x2c::stability::uhf(&ctx, &mol, &basis, &state, check()).unwrap();
        near(&format!("{label} UHF"), &report, &reference, delta);
        drop(state);
        if multiplicity == 3 {
            let reference = rohf::run_with(
                &ctx,
                &mol,
                &basis,
                &engine,
                ordinary(check()),
                Convention::Roothaan,
            )
            .unwrap()
            .stability
            .unwrap();
            let state = x2c::run_rohf(&ctx, &mol, &basis, tight(), Convention::Roothaan).unwrap();
            let delta = core_shift(&ctx, &mol, &basis, &state.hamiltonian.hcore);
            let report = x2c::stability::rohf(&ctx, &mol, &basis, &state, check()).unwrap();
            near(&format!("{label} ROHF"), &report, &reference, delta);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

// ---------------------------------------------------------------------------
// The restricted-open operators themselves, element by element.
// ---------------------------------------------------------------------------

fn from_row_major(n: usize, data: &[f64]) -> Matrix<f64> {
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            out.set(mu, nu, data[mu * n + nu]);
        }
    }
    out
}

/// One restricted-open rotation as the three blocks the engine takes, from a
/// vector in the brute-force parameter order: closed→open, closed→virtual,
/// open→virtual, the lower orbital index outermost.
fn blocks(theta: &[f64], [closed, open, virtual_]: [usize; 3]) -> soscf::Rotation {
    let mut kappa = vec![
        Matrix::zeros(open, closed),
        Matrix::zeros(virtual_, closed),
        Matrix::zeros(virtual_, open),
    ];
    let mut next = theta.iter();
    for i in 0..closed {
        for t in 0..open {
            kappa[0].set(t, i, *next.next().unwrap());
        }
    }
    for i in 0..closed {
        for a in 0..virtual_ {
            kappa[1].set(a, i, *next.next().unwrap());
        }
    }
    for t in 0..open {
        for a in 0..virtual_ {
            kappa[2].set(a, t, *next.next().unwrap());
        }
    }
    assert!(next.next().is_none());
    kappa
}

/// The inverse of [`blocks`].
fn flat(kappa: &soscf::Rotation, [closed, open, virtual_]: [usize; 3]) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..closed {
        for t in 0..open {
            out.push(kappa[0].get(t, i));
        }
    }
    for i in 0..closed {
        for a in 0..virtual_ {
            out.push(kappa[1].get(a, i));
        }
    }
    for t in 0..open {
        for a in 0..virtual_ {
            out.push(kappa[2].get(a, t));
        }
    }
    out
}

/// A Hessian operator applied to every unit rotation: row `q`, column `p` is
/// component `q` of its action on unit rotation `p`.
fn applied(problem: &dyn SecondOrder, shape: [usize; 3]) -> Vec<Vec<f64>> {
    let dim = shape[0] * shape[1] + shape[0] * shape[2] + shape[1] * shape[2];
    let mut out = vec![vec![0.0; dim]; dim];
    for p in 0..dim {
        let mut unit = vec![0.0; dim];
        unit[p] = 1.0;
        let column = flat(
            &problem.hessian_vector(&blocks(&unit, shape)).unwrap(),
            shape,
        );
        for (q, value) in column.into_iter().enumerate() {
            out[q][p] = value;
        }
    }
    out
}

/// Largest difference between two matrices over the rows of one parameter
/// block and the columns of another.
fn largest_gap(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) -> f64 {
    rows.flat_map(|p| columns.clone().map(move |q| (p, q)))
        .map(|(p, q)| (a[p][q] - b[p][q]).abs())
        .fold(0.0, f64::max)
}

/// Orbitals turned in planes that mix closed, open and virtual: still
/// orthonormal in their metric, no longer stationary.
fn turned_away(orbitals: &Matrix<f64>) -> Matrix<f64> {
    let mut turned = orbitals.clone();
    for (p, q, angle) in [
        (0, 1, 0.21_f64),
        (0, 3, -0.17),
        (1, 2, 0.13),
        (1, 4, 0.19),
        (0, 5, 0.11),
        (1, 5, -0.08),
    ] {
        let (sin, cos) = angle.sin_cos();
        for mu in 0..turned.rows() {
            let (x, y) = (turned.get(mu, p), turned.get(mu, q));
            turned.set(mu, p, cos * x - sin * y);
            turned.set(mu, q, sin * x + cos * y);
        }
    }
    turned
}

/// First derivatives: zero at the converged reference, not at the turned
/// one, and the engine's sign and block conventions are the brute-force ones.
fn gradient_matches(
    label: &str,
    frame: &Frame,
    problem: &dyn SecondOrder,
    shape: [usize; 3],
    stationary: bool,
) {
    let slope = frame.gradient(Class::Real);
    let largest = slope.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    assert_eq!(
        largest < 1e-7,
        stationary,
        "{label}: gradient {largest:.3e}"
    );
    if !stationary {
        assert!(largest > 1e-2, "{label}: gradient {largest:.3e}");
    }
    for (index, (got, want)) in flat(&problem.gradient().unwrap(), shape)
        .iter()
        .zip(&slope)
        .enumerate()
    {
        assert!(
            (got - want).abs() < CURVATURE,
            "{label} gradient {index}: {got:.10} against finite differences {want:.10}"
        );
    }
}

/// What the shared-rotation correction is worth on a frame, block by block,
/// from brute force alone: the spin-difference term couples closed→open with
/// open→virtual, the alpha open–virtual Fock block closed→open with
/// closed→virtual, the beta closed–open one closed→virtual with open→virtual.
/// The last two vanish with the gradient, and nothing else separates the
/// restricted-open Hessian from the projected unrestricted one: the
/// correction has no diagonal block.
fn correction_terms_are_resolved(
    label: &str,
    exact: &[Vec<f64>],
    projected: &[Vec<f64>],
    stationary: bool,
) {
    // Parameter ranges of the three blocks of LiH+, in the brute-force order.
    let (co, cv, ov) = (0..1, 1..5, 5..9);
    let spin_difference = largest_gap(exact, projected, co.clone(), ov.clone());
    assert!(
        spin_difference > 100.0 * CURVATURE,
        "{label}: spin-difference term {spin_difference:.3e}"
    );
    for (name, term) in [
        (
            "alpha",
            largest_gap(exact, projected, co.clone(), cv.clone()),
        ),
        (
            "beta",
            largest_gap(exact, projected, cv.clone(), ov.clone()),
        ),
    ] {
        assert_eq!(
            term < CURVATURE,
            stationary,
            "{label}: {name} gradient term {term:.3e}"
        );
        if !stationary {
            assert!(
                term > 100.0 * CURVATURE,
                "{label}: {name} gradient term {term:.3e}"
            );
        }
    }
    for block in [&co, &cv, &ov] {
        let same = largest_gap(exact, projected, block.clone(), block.clone());
        assert!(same < CURVATURE, "{label}: {same:.3e}");
    }
}

/// The restricted-open Hessians, every element, against finite differences.
///
/// The eigenvalue comparisons above see the shared-rotation correction only
/// through one lowest eigenvalue, and only its spin-difference term: the two
/// terms that carry the alpha open–virtual and beta closed–open Fock blocks
/// vanish at a converged reference. Here the operators `soscf::Rohf` and
/// `soscf::RohfComplex` are applied to every unit rotation and compared with
/// the brute-force Hessian element by element — at the converged ordinary
/// LiH+ reference, and at the same orbitals turned by a few tenths of a
/// radian, where the reference is not stationary and all three terms act.
/// The Fock matrices the operators are given are built here by four-index
/// contraction, not by the engine.
///
/// What the fixture resolves is measured, not assumed: without the
/// correction an operator would be the unrestricted Hessian projected onto
/// shared rotations, and the brute-force projection differs from the
/// brute-force Hessian in exactly the three blocks the correction fills.
#[test]
fn restricted_open_hessians_match_finite_differences_element_by_element() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.0])], 1, 2);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = rohf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine,
        ordinary(check()),
        Convention::Roothaan,
    )
    .unwrap();
    let prep = driver::prepare(&ctx, &mol, &basis, &MdEngine, ordinary(check()), 2).unwrap();
    let (n, m) = (basis.n_functions(), reference.coefficients.cols());
    let occupied = [reference.occupation.alpha, reference.occupation.beta];
    assert_eq!((m, occupied), (6, [2, 1]));
    let shape = [1, 1, 4];
    let frame_at = |orbitals: &Matrix<f64>| Frame {
        n,
        m,
        h: row_major(&prep.h_core),
        eri: dense_integrals(&ctx, &basis),
        constant: prep.e_nuclear,
        orbitals: [row_major(orbitals), row_major(orbitals)],
        occupied,
        family: Family::RestrictedOpen,
    };

    // The ordinary route's own report at this reference: the corrected
    // imaginary operator, pinned where ordinary ROHF jobs use it.
    let converged = frame_at(&reference.coefficients);
    shared_rotation_terms_are_resolved(&ctx, "ordinary LiH+ ROHF", &converged);
    compare(
        &ctx,
        "ordinary LiH+ ROHF",
        &converged,
        reference.stability.as_ref().unwrap(),
        reference.energy_total,
    );

    let turned = turned_away(&reference.coefficients);

    for (label, orbitals, stationary) in [
        ("converged", &reference.coefficients, true),
        ("turned", &turned, false),
    ] {
        let frame = frame_at(orbitals);
        let [fock_alpha, fock_beta] = frame.spin_focks().map(|f| from_row_major(n, &f));
        let fock = [&fock_alpha, &fock_beta];
        let real = soscf::Rohf::new(&ctx, fock, orbitals, occupied, &prep.eri).unwrap();
        let imaginary = soscf::RohfComplex::new(&ctx, fock, orbitals, occupied, &prep.eri).unwrap();

        gradient_matches(label, &frame, &real, shape, stationary);

        for (class, problem) in [
            (Class::Real, &real as &dyn SecondOrder),
            (Class::Complex, &imaginary as &dyn SecondOrder),
        ] {
            let exact = frame.hessian(class);
            let got = applied(problem, shape);
            for (p, q) in (0..9).flat_map(|p| (0..9).map(move |q| (p, q))) {
                assert!(
                    (got[p][q] - exact[p][q]).abs() < CURVATURE,
                    "{label} {class:?} [{p}][{q}]: the operator gives {:.10}, finite \
                     differences {:.10}",
                    got[p][q],
                    exact[p][q]
                );
            }
            correction_terms_are_resolved(
                &format!("{label} {class:?}"),
                &exact,
                &frame.projected_unrestricted_hessian(class),
                stationary,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// A reference that must be flagged.
// ---------------------------------------------------------------------------

/// Stretched hydrogen on the X2C route: the restricted solution is a saddle
/// against breaking spin. Three independent things must agree with the report:
/// the finite-difference curvature of the brute-force energy, a genuinely lower
/// unrestricted energy along the finite-difference Hessian's own lowest
/// eigenvector, and the unrestricted reference's real class, which reaches the
/// same saddle through a different operator.
#[test]
fn stretched_hydrogen_is_flagged_and_a_lower_unrestricted_energy_exists() {
    let ctx = Ctx::new();
    let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 4.8])], 0, 1);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let state = x2c::run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    let report = x2c::stability::rhf(&ctx, &mol, &basis, &state, check()).unwrap();
    let frame = x2c_frame(
        &ctx,
        &basis,
        &state.hamiltonian,
        state.energy_nuclear(),
        [state.coefficients(), state.coefficients()],
        [1, 1],
        Family::Restricted,
    );
    compare(
        &ctx,
        "stretched H2 X2C-RHF",
        &frame,
        &report,
        state.energy_total(),
    );

    let spin = report.spin.unwrap();
    assert!(spin < -1e-2, "the spin class is not unstable: {spin}");
    assert!(report.internal > 1e-2, "{report:?}");
    assert!(report.is_unstable(1e-6) && report.needs_unrestricted(1e-6));

    // Walk down the finite-difference Hessian's own lowest eigenvector.
    let dim = frame.dimension(Class::Spin);
    let hessian = frame.hessian(Class::Spin);
    let mut dense = Matrix::zeros(dim, dim);
    for (p, row) in hessian.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            dense.set(p, q, *value);
        }
    }
    let (values, vectors) = linalg::eigh(&ctx, &dense).unwrap();
    assert!((values[0] - spin).abs() < CURVATURE);
    let along = |t: f64| {
        let theta: Vec<f64> = (0..dim).map(|p| t * vectors.get(p, 0)).collect();
        frame.energy(Class::Spin, &theta)
    };
    let restricted = along(0.0);
    assert!((restricted - state.energy_total()).abs() < 1e-9);
    let lowest_found = (1..=12)
        .map(|k| along(0.1 * f64::from(k)))
        .fold(f64::INFINITY, f64::min);
    assert!(
        lowest_found < restricted - 1e-3,
        "no lower unrestricted energy along the unstable mode: {lowest_found} vs {restricted}"
    );
    // Second-order agreement at a small step, as a direct reading of the mode.
    let t = 0.02;
    let curvature = (along(t) - 2.0 * restricted + along(-t)) / (t * t);
    assert!((curvature - spin).abs() < 1e-3, "{curvature} vs {spin}");

    // The unrestricted reference from the core guess is the same determinant,
    // and its own real rotations contain the direction the restricted report
    // had to name separately.
    let unrestricted = x2c::run_uhf(&ctx, &mol, &basis, tight()).unwrap();
    assert!((unrestricted.energy_total() - state.energy_total()).abs() < 1e-9);
    let report = x2c::stability::uhf(&ctx, &mol, &basis, &unrestricted, check()).unwrap();
    assert!((report.internal - spin).abs() < 1e-8, "{report:?}");
    assert!(report.is_followable(1e-6));
}

/// What the native entry points refuse.
#[test]
fn native_analyses_refuse_follow_off_bad_controls_and_foreign_references() {
    let ctx = Ctx::new();
    let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 0, 1);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let state = x2c::run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    let refused = |settings: StabilitySettings| {
        let error = x2c::stability::rhf(&ctx, &mol, &basis, &state, settings).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error:?}");
        error.to_string()
    };
    assert!(
        refused(StabilitySettings {
            mode: StabilityMode::Follow,
            ..check()
        })
        .contains("following an instability is not implemented")
    );
    refused(StabilitySettings {
        mode: StabilityMode::Off,
        ..check()
    });
    for bad in [
        StabilitySettings {
            threshold: f64::NAN,
            ..check()
        },
        // A negative threshold would report this minimum as unstable.
        StabilitySettings {
            threshold: -1e-6,
            ..check()
        },
        StabilitySettings {
            tolerance: 0.0,
            ..check()
        },
        StabilitySettings {
            tolerance: f64::INFINITY,
            ..check()
        },
        StabilitySettings {
            max_iterations: 0,
            ..check()
        },
    ] {
        refused(bad);
    }
    // Another geometry's molecule is not this reference's: the rebuilt energy
    // differs, and the analysis refuses instead of probing a mismatch.
    let moved = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.5])], 0, 1);
    assert!(x2c::stability::rhf(&ctx, &moved, &basis, &state, check()).is_err());
    let cation = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 1, 2);
    assert!(x2c::stability::rhf(&ctx, &cation, &basis, &state, check()).is_err());
    let small = BasisSet::build("STO-3G", &mol).unwrap();
    assert!(x2c::stability::rhf(&ctx, &mol, &small, &state, check()).is_err());
    // A class switched off is absent from the report, not reported stable.
    let narrow = x2c::stability::rhf(
        &ctx,
        &mol,
        &basis,
        &state,
        StabilitySettings {
            classes: Classes::real_only(),
            ..check()
        },
    )
    .unwrap();
    assert!(narrow.spin.is_some() && narrow.complex.is_none() && narrow.spin_flip.is_none());
    // On a closed shell `spin_flip` is the imaginary triplet, half of the
    // non-collinear answer; without the real triplet that `real` switches it
    // is refused, and with neither both are simply absent.
    let half = |real: bool, spin_flip: bool| StabilitySettings {
        classes: Classes {
            real,
            complex: true,
            spin_flip,
        },
        ..check()
    };
    assert!(refused(half(false, true)).contains("imaginary triplet only"));
    let neither = x2c::stability::rhf(&ctx, &mol, &basis, &state, half(false, false)).unwrap();
    assert!(neither.spin.is_none() && neither.spin_flip.is_none() && neither.complex.is_some());
    // A zero threshold is the boundary, and is accepted.
    x2c::stability::rhf(
        &ctx,
        &mol,
        &basis,
        &state,
        StabilitySettings {
            threshold: 0.0,
            ..check()
        },
    )
    .unwrap();
    // Memory: the analysis reserves the SCF's own scratch class — so it is
    // admitted wherever its reference was — refuses below it, and returns
    // everything it took either way.
    let starved = Ctx::new().with_memory_limit(x2c::stability::WORKSPACE_BYTES - 1);
    let error = x2c::stability::rhf(&starved, &mol, &basis, &state, check()).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let held = ctx.memory().used();
    assert!(held > 0, "the reference retains its Hamiltonian");
    x2c::stability::rhf(&ctx, &mol, &basis, &state, check()).unwrap();
    assert_eq!(ctx.memory().used(), held);
    drop(state);
    assert_eq!(ctx.memory().used(), 0);
}

// ---------------------------------------------------------------------------
// Jobs.
// ---------------------------------------------------------------------------

fn spec(value: &Value) -> JobSpec {
    serde_json::from_value(value.clone()).unwrap()
}

fn with_engine(mut value: Value, engine: Value) -> Value {
    value["engine"] = engine;
    value
}

fn checked() -> Value {
    json!({"stability":{"mode":"check"}})
}

fn x2c_job(geom: &str, method: &str, basis: &str, charge: i32, mult: u32) -> Value {
    json!({"mol":{"geom":geom,"charge":charge,"mult":mult},
        "method":{"method":method,"basis":basis}})
}

fn ecp_job(geom: &str, method: &str, basis: &str, charge: i32, mult: u32) -> Value {
    json!({"mol":{"geom":geom,"charge":charge,"mult":mult},
        "method":{"method":method,"basis":basis}})
}

fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.error.is_none() && result.diag.converged);
}

fn block(result: &CalcResult) -> &ScfStability {
    let (analyzed, block) = match (&result.x2c, &result.ecp) {
        (Some(x), None) => (x.stability_analyzed, x.stability.as_ref()),
        (None, Some(e)) => (e.stability_analyzed, e.stability.as_ref()),
        _ => panic!("neither route recorded a reference"),
    };
    assert!(analyzed, "the flag was not flipped");
    block.expect("no stability block")
}

fn unanalysed(result: &CalcResult) {
    let (analyzed, block) = match (&result.x2c, &result.ecp) {
        (Some(x), None) => (x.stability_analyzed, x.stability.is_some()),
        (None, Some(e)) => (e.stability_analyzed, e.stability.is_some()),
        _ => panic!("neither route recorded a reference"),
    };
    assert!(!analyzed && !block);
    assert!(
        result
            .warnings
            .iter()
            .all(|w| w.code != "SCF_UNSTABLE" && w.code != "SCF_STABILITY_UNCONVERGED")
    );
}

fn eigenvalue(block: &ScfStability, class: &str) -> f64 {
    block
        .checked
        .iter()
        .find(|c| c.class == class)
        .unwrap_or_else(|| panic!("{class} was not checked: {block:?}"))
        .lowest_eigenvalue
        .unwrap()
}

fn parsed(job: &JobSpec) -> Molecule {
    io::parse(
        &job.mol.geom,
        io::Format::classify(&job.mol.geom).unwrap(),
        job.mol.charge,
        job.mol.mult,
    )
    .unwrap()
}

/// The canonical side of a request: what "no analysis" has always been
/// written as on each route, that every way of not asking is that same
/// document, and that asking writes its defaults down and moves the id.
fn asked_job(plain: &Value, x2c_route: bool) -> JobSpec {
    let canonical = canonical_spec(&spec(plain)).unwrap();
    let written = serde_json::to_value(&canonical).unwrap();
    if x2c_route {
        assert_eq!(written["engine"]["stability"], json!({"mode":"off"}));
    } else {
        assert!(written["engine"].get("stability").is_none(), "{written}");
    }
    for off in [json!({}), json!({"mode":"off"}), json!({"mode":"OFF"})] {
        let same = canonical_spec(&spec(&with_engine(plain.clone(), json!({"stability":off}))));
        let same = same.unwrap();
        assert_eq!(same, canonical);
        assert_eq!(
            same.content_hash().unwrap(),
            canonical.content_hash().unwrap()
        );
    }
    let asked = spec(&with_engine(plain.clone(), checked()));
    let asked_canonical = canonical_spec(&asked).unwrap();
    assert_eq!(asked_canonical, canonical_spec(&asked_canonical).unwrap());
    assert_ne!(
        asked_canonical.content_hash().unwrap(),
        canonical.content_hash().unwrap()
    );
    assert_eq!(
        serde_json::to_value(&asked_canonical).unwrap()["engine"]["stability"],
        json!({"mode":"check","threshold":1e-6,"max_iterations":60,"tolerance":1e-5,
            "classes":{"real":true,"complex":true,"spin_flip":true}})
    );
    asked
}

/// The executed side: the plain job carries nothing new, and the asking job is
/// that same job plus the evidence — the analysis reads the reference and does
/// not move it.
fn only_evidence_differs(ctx: &Ctx, plain: &Value, asked: &JobSpec, x2c_route: bool) {
    let before = execute(ctx, &spec(plain)).unwrap();
    passed(&before);
    unanalysed(&before);
    let text = serde_json::to_value(&before).unwrap();
    let route = if x2c_route { "x2c" } else { "ecp" };
    assert!(text[route].get("stability").is_none());
    assert_eq!(text[route]["stability_analyzed"], json!(false));
    assert!(!before.plan.rationale.contains("orbital-Hessian"));

    let after = execute(ctx, asked).unwrap();
    passed(&after);
    assert_eq!(block(&after).convention, "hf-orbital-hessian-davidson/1");
    assert!(
        after
            .plan
            .rationale
            .contains("not a ground-state or physical certificate")
    );
    assert_ne!(after.run.id, before.run.id);
    assert_eq!(after.energy.total.to_bits(), before.energy.total.to_bits());
    assert_eq!(after.diag.iterations, before.diag.iterations);
    assert_eq!(
        after.diag.residual.to_bits(),
        before.diag.residual.to_bits()
    );
    assert_eq!(after.unc, before.unc);
    let (mut left, mut right) = (after.clone(), before);
    for result in [&mut left, &mut right] {
        if let Some(x) = &mut result.x2c {
            x.stability = None;
            x.stability_analyzed = false;
        }
        if let Some(e) = &mut result.ecp {
            e.stability = None;
            e.stability_analyzed = false;
        }
        result.warnings.retain(|w| w.code != "SCF_UNSTABLE");
    }
    assert_eq!(left.x2c, right.x2c);
    assert_eq!(left.ecp, right.ecp);
    assert_eq!(left.warnings, right.warnings);

    // The plan prices the analysis and says what it is.
    let cheap = plan_with_ctx(ctx, &spec(plain)).unwrap();
    let priced = plan_with_ctx(ctx, asked).unwrap();
    assert_eq!(priced.run_id, after.run.id);
    assert_eq!(
        priced.memory.required_bytes - cheap.memory.required_bytes,
        if x2c_route {
            x2c::stability::WORKSPACE_BYTES
        } else {
            extended::stability::WORKSPACE_BYTES
        }
    );
    assert!(priced.plan.rationale.contains("reported, never followed"));
}

/// A job that does not ask is the job it was: the same canonical document and
/// id for an absent, empty or explicit-off block, no new key in its result,
/// and — when another job does ask — the same energy to the bit.
#[test]
fn absent_requests_keep_their_identity_and_requests_only_add_evidence() {
    let ctx = Ctx::new();
    for (plain, x2c_route) in [
        (
            x2c_job("H 0 0 0\nH 0 0 0.74", "X2C-RHF", "6-31G", 0, 1),
            true,
        ),
        (
            x2c_job("Li 0 0 0\nH 0 0 1.6", "X2C-UHF", "STO-3G", 1, 2),
            true,
        ),
        (
            x2c_job("Li 0 0 0\nH 0 0 1.6", "X2C-ROHF", "STO-3G", 1, 2),
            true,
        ),
        (
            ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
            false,
        ),
        (ecp_job("Na 0 0 0", "ECP-UHF", "LANL2DZ", 0, 2), false),
        (ecp_job("Na 0 0 0", "ECP-ROHF", "LANL2DZ", 0, 2), false),
    ] {
        let asked = asked_job(&plain, x2c_route);
        only_evidence_differs(&ctx, &plain, &asked, x2c_route);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// A published block against the native report it came from: the same
/// classes in the same order and the same numbers to the bit.
fn is_report(label: &str, result: &CalcResult, report: &Report, family: &str) {
    let evidence = block(result);
    assert_eq!(evidence.family, family, "{label}");
    let native = report.eigenvalues();
    assert_eq!(evidence.checked.len(), native.len(), "{label}");
    for (found, (class, value)) in evidence.checked.iter().zip(native) {
        assert_eq!(found.class, class, "{label}");
        assert_eq!(
            found.lowest_eigenvalue.map(f64::to_bits),
            value.is_finite().then(|| value.to_bits()),
            "{label} {class}"
        );
    }
    assert_eq!(evidence.converged, report.converged);
    assert_eq!(evidence.threshold.to_bits(), 1e-6_f64.to_bits());
    assert_eq!(evidence.tolerance.to_bits(), 1e-5_f64.to_bits());
    assert_eq!(evidence.max_iterations, 60);
    assert_eq!(
        evidence.status,
        if report.is_unstable(1e-6) {
            "unstable"
        } else {
            "stable"
        }
    );
    // ROHF never examines the unrestricted question, and says so.
    assert_eq!(
        evidence.not_checked,
        if family == "rohf" {
            vec!["spin"]
        } else {
            Vec::<&str>::new()
        }
    );
}

/// The native analysis of the reference an X2C job converges.
fn x2c_report(ctx: &Ctx, job: &JobSpec, family: &str, controls: StabilitySettings) -> Report {
    let mol = parsed(job);
    let basis = BasisSet::build(&job.method.basis, &mol).unwrap();
    let settings = x2c::Settings::default();
    match family {
        "rhf" => {
            let state = x2c::run_rhf(ctx, &mol, &basis, settings).unwrap();
            x2c::stability::rhf(ctx, &mol, &basis, &state, controls).unwrap()
        }
        "uhf" => {
            let state = x2c::run_uhf(ctx, &mol, &basis, settings).unwrap();
            x2c::stability::uhf(ctx, &mol, &basis, &state, controls).unwrap()
        }
        _ => {
            let state = x2c::run_rohf(ctx, &mol, &basis, settings, Convention::Roothaan).unwrap();
            x2c::stability::rohf(ctx, &mol, &basis, &state, controls).unwrap()
        }
    }
}

/// The native analysis of the reference a paired job converges.
fn ecp_report(ctx: &Ctx, job: &JobSpec, family: &str, controls: StabilitySettings) -> Report {
    let mol = parsed(job);
    let pair = pair(ctx, &job.method.basis, &mol);
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());
    let settings = model_settings();
    match family {
        "rhf" => {
            let state = extended::run_rhf(ctx, mol, basis, &sites, settings).unwrap();
            extended::stability::rhf(ctx, mol, basis, &state.result, settings, controls).unwrap()
        }
        "uhf" => {
            let state = extended::run_uhf(ctx, mol, basis, &sites, settings).unwrap();
            extended::stability::uhf(ctx, mol, basis, &state.result, controls).unwrap()
        }
        _ => {
            let state = extended::run_rohf(ctx, mol, basis, &sites, settings, Convention::Roothaan)
                .unwrap();
            extended::stability::rohf(ctx, mol, basis, &state.result, controls).unwrap()
        }
    }
}

/// The published block is the native report: same classes in the same order,
/// same numbers to the bit, the controls that produced them, and the classes
/// that were not examined by name.
#[test]
fn job_evidence_is_the_native_report_for_every_family_on_both_routes() {
    let ctx = Ctx::new();
    let controls = StabilitySettings {
        mode: StabilityMode::Check,
        ..StabilitySettings::default()
    };
    for (method, family) in [("X2C-RHF", "rhf"), ("X2C-UHF", "uhf"), ("X2C-ROHF", "rohf")] {
        let (charge, mult) = if family == "rhf" { (0, 1) } else { (1, 2) };
        let job = spec(&with_engine(
            x2c_job("Li 0 0 0\nH 0 0 1.6", method, "STO-3G", charge, mult),
            checked(),
        ));
        let result = execute(&ctx, &job).unwrap();
        passed(&result);
        let report = x2c_report(&ctx, &job, family, controls);
        is_report(method, &result, &report, family);
    }
    for (method, family) in [("ECP-RHF", "rhf"), ("ECP-UHF", "uhf"), ("ECP-ROHF", "rohf")] {
        let mult = if family == "rhf" { 1 } else { 3 };
        let job = spec(&with_engine(
            ecp_job("Na 0 0 0\nH 0 0 1.8", method, "LANL2DZ+6-31G", 0, mult),
            checked(),
        ));
        let result = execute(&ctx, &job).unwrap();
        passed(&result);
        let report = ecp_report(&ctx, &job, family, controls);
        is_report(method, &result, &report, family);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// An unstable job: flagged in the block and in a warning whose lead names
/// the lowest eigenvalue, followed by every class below the threshold with its
/// value — and none of the ordinary route's remedies, which do not exist here.
fn flagged(result: &CalcResult, classes: &[&str]) {
    passed(result);
    let evidence = block(result);
    assert_eq!(evidence.status, "unstable");
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "SCF_UNSTABLE")
        .expect("no SCF_UNSTABLE warning");
    // The lead names the lowest eigenvalue the block carries, whichever
    // class holds it; every unstable class is then named with its value.
    let (lowest_class, lowest) = evidence
        .checked
        .iter()
        .filter_map(|c| Some((c.class.as_str(), c.lowest_eigenvalue?)))
        .fold(
            ("", f64::INFINITY),
            |best, c| if c.1 < best.1 { c } else { best },
        );
    assert!(classes.contains(&lowest_class), "{evidence:?}");
    assert!(
        warning.message.starts_with(&format!(
            "the converged solution is a saddle point, not a minimum: the lowest \
             {lowest_class} Hessian eigenvalue is {lowest:.4e}"
        )),
        "{}",
        warning.message
    );
    for class in classes {
        let value = eigenvalue(evidence, class);
        assert!(value < -1e-2, "{class}: {value}");
        assert!(
            warning
                .message
                .contains(&format!("{class} ({value:.4e}): ")),
            "{}",
            warning.message
        );
    }
    for found in &evidence.checked {
        if !classes.contains(&found.class.as_str()) {
            assert!(found.lowest_eigenvalue.unwrap() > 1e-6, "{evidence:?}");
            assert!(!warning.message.contains(&format!("{} (", found.class)));
        }
    }
    assert!(
        warning
            .message
            .ends_with("above this model's Hartree-Fock minimum")
    );
    assert!(!warning.message.contains("--stability follow"));
    assert!(!warning.message.contains("rerun as UHF"));
}

/// The typed way through a result, as a cache audit would attach it: on these
/// routes an instability has none, because the ordinary one — a patch to
/// `follow` — is a request this route refuses.
fn names_no_remedy(result: &CalcResult, job: &JobSpec) {
    assert!(result.remediation.is_empty(), "{:?}", result.remediation);
    let suggested = qemicore_workflow::remediation::suggest(result, job);
    assert!(suggested.is_empty(), "{suggested:?}");
    let mut followed = serde_json::to_value(job).unwrap();
    followed["engine"]["stability"]["mode"] = json!("follow");
    assert!(canonical_spec(&spec(&followed)).is_err());
}

/// A saddle is flagged on both routes, with the class, the number and an
/// honest consequence — and the job still returns its energy as a warning,
/// not a failure, exactly as the ordinary route does.
#[test]
fn unstable_references_are_flagged_with_their_class_and_never_followed() {
    let ctx = Ctx::new();
    let stretched = "H 0 0 0\nH 0 0 2.54";
    // X2C-RHF: stable against its own rotations, unstable against spin.
    let plain = x2c_job(stretched, "X2C-RHF", "6-31G", 0, 1);
    let asked = spec(&with_engine(plain.clone(), checked()));
    let rhf_result = execute(&ctx, &asked).unwrap();
    // The real triplet — and only it: restricted, imaginary and
    // imaginary-triplet rotations are all minima at this geometry.
    flagged(&rhf_result, &["spin"]);
    names_no_remedy(&rhf_result, &asked);
    let unasked = execute(&ctx, &spec(&plain)).unwrap();
    unanalysed(&unasked);
    assert_eq!(
        rhf_result.energy.total.to_bits(),
        unasked.energy.total.to_bits()
    );
    assert_eq!(rhf_result.warnings.len(), unasked.warnings.len() + 1);

    // X2C-UHF from the core guess is the same determinant; the direction is
    // now one of its own real rotations, and the two eigenvalues are one. Its
    // spin-flip class is unstable too and degenerate with it, as it must be:
    // tilting the two spins apart about x or y instead of z is the same
    // symmetry breaking seen from a rotated axis. Which of the two a solver
    // finds lower is rounding, which is why the warning names both.
    let uhf_result = execute(
        &ctx,
        &spec(&with_engine(
            x2c_job(stretched, "X2C-UHF", "6-31G", 0, 1),
            checked(),
        )),
    )
    .unwrap();
    flagged(&uhf_result, &["real", "spin-flip"]);
    assert!((uhf_result.energy.total - rhf_result.energy.total).abs() < 1e-9);
    let broken = eigenvalue(block(&rhf_result), "spin");
    for class in ["real", "spin-flip"] {
        assert!(
            (eigenvalue(block(&uhf_result), class) - broken).abs() < 1e-7,
            "{class}"
        );
    }

    // The paired route, on the composite pair's all-electron hydrogens.
    let ecp_rhf = execute(
        &ctx,
        &spec(&with_engine(
            ecp_job(stretched, "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
            checked(),
        )),
    )
    .unwrap();
    flagged(&ecp_rhf, &["spin"]);
    let asked = spec(&with_engine(
        ecp_job(stretched, "ECP-UHF", "LANL2DZ+6-31G", 0, 1),
        checked(),
    ));
    let ecp_uhf = execute(&ctx, &asked).unwrap();
    flagged(&ecp_uhf, &["real", "spin-flip"]);
    names_no_remedy(&ecp_uhf, &asked);

    // Only the classes asked for are examined, and the rest are named. With
    // both triplets off the same saddle reads "stable" — for the classes
    // checked, which is why they are listed, and neither `spin` nor
    // `spin-flip` is among them.
    let narrow = execute(
        &ctx,
        &spec(&with_engine(
            plain,
            json!({"stability":{"mode":"check","classes":{"real":false,"spin_flip":false}}}),
        )),
    )
    .unwrap();
    passed(&narrow);
    let evidence = block(&narrow);
    assert_eq!(evidence.status, "stable");
    assert_eq!(
        evidence
            .checked
            .iter()
            .map(|c| c.class.as_str())
            .collect::<Vec<_>>(),
        ["real", "complex"]
    );
    assert_eq!(evidence.not_checked, ["spin", "spin-flip"]);
    assert!(narrow.warnings.iter().all(|w| w.code != "SCF_UNSTABLE"));
    assert_eq!(ctx.memory().used(), 0);
}

/// On a closed shell the report's `spin-flip` is half of the non-collinear
/// answer, and a request for it without the other half is refused.
///
/// At the stretched-hydrogen saddle the restricted `spin-flip` — the
/// imaginary triplet — is positive, exactly half the `complex` eigenvalue,
/// while the unrestricted report of the same determinant has its spin-flip
/// class unstable. The lower of the restricted `spin` and `spin-flip` is that
/// unrestricted number. With `spin` switched off and `spin-flip` left on, the
/// block would read "spin-flip examined, stable" on this very saddle.
#[test]
fn spin_flip_without_spin_is_refused_on_a_closed_shell() {
    let ctx = Ctx::new();
    let stretched = "H 0 0 0\nH 0 0 2.54";
    let run = |method: &str| {
        let job = with_engine(x2c_job(stretched, method, "6-31G", 0, 1), checked());
        execute(&ctx, &spec(&job)).unwrap()
    };
    let (rhf_result, uhf_result) = (run("X2C-RHF"), run("X2C-UHF"));
    assert_eq!(
        rhf_result.energy.total.to_bits(),
        uhf_result.energy.total.to_bits()
    );
    let restricted = block(&rhf_result);
    let (spin, imaginary_triplet) = (
        eigenvalue(restricted, "spin"),
        eigenvalue(restricted, "spin-flip"),
    );
    assert!(spin < -1e-2 && imaginary_triplet > 1e-2, "{restricted:?}");
    assert!(
        (imaginary_triplet - 0.5 * eigenvalue(restricted, "complex")).abs() < 1e-12,
        "{restricted:?}"
    );
    let non_collinear = eigenvalue(block(&uhf_result), "spin-flip");
    assert!((spin.min(imaginary_triplet) - non_collinear).abs() < 1e-7);

    for (base, route) in [
        (x2c_job(stretched, "X2C-RHF", "6-31G", 0, 1), "x2c"),
        (ecp_job(stretched, "ECP-RHF", "LANL2DZ+6-31G", 0, 1), "ecp"),
    ] {
        for classes in [
            json!({"real":false}),
            json!({"real":false,"complex":false}),
            json!({"real":false,"spin_flip":true}),
        ] {
            let half = spec(&with_engine(
                base.clone(),
                json!({"stability":{"mode":"check","classes":classes}}),
            ));
            let error = canonical_spec(&half).unwrap_err();
            let text = serde_json::to_value(&error).unwrap().to_string();
            assert!(
                text.contains(&format!("{route}.engine.stability.classes.real")),
                "{text}"
            );
            assert!(text.contains("imaginary triplet only"), "{text}");
            assert!(plan_with_ctx(&ctx, &half).is_err());
            assert!(execute(&ctx, &half).is_err());
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// A Davidson solve that misses its tolerance is "unconverged", with a
/// warning, and never "stable".
///
/// One iteration at `1e-12` on references whose rotation spaces are larger
/// than the solver's subspace (water in 6-31G*, 70 rotations a class; a
/// hydrogen chloride dimer, 96), so that the roots it follows are left
/// unresolved in fact. Both geometries are without symmetry: in a symmetric
/// molecule a whole symmetry block of the Hessian can sit inside the starting
/// vectors and be exact after one step. Until 2026-10-12 this ran lithium
/// hydride and sodium hydride, eight and nine rotations, which the solver now
/// diagonalizes whole; the next test holds those.
#[test]
fn an_unconverged_davidson_is_reported_unconverged_never_stable() {
    let ctx = Ctx::new();
    for job in [
        x2c_job(
            "O 0 0 0\nH 0 0.76 0.59\nH 0.21 -0.83 0.44",
            "X2C-RHF",
            "6-31G*",
            0,
            1,
        ),
        ecp_job(
            "Cl 0 0 0\nH 0 0 1.28\nCl 0.9 3.4 0.6\nH 1.9 3.9 1.3",
            "ECP-RHF",
            "LANL2DZ+6-31G",
            0,
            1,
        ),
    ] {
        let result = execute(
            &ctx,
            &spec(&with_engine(
                job,
                json!({"stability":{"mode":"check","max_iterations":1,"tolerance":1e-12}}),
            )),
        )
        .unwrap();
        passed(&result);
        let evidence = block(&result);
        assert!(!evidence.converged);
        assert_eq!(evidence.status, "unconverged");
        assert_eq!((evidence.max_iterations, evidence.tolerance), (1, 1e-12));
        let warning = result
            .warnings
            .iter()
            .find(|w| w.code == "SCF_STABILITY_UNCONVERGED")
            .expect("no warning");
        assert!(
            warning
                .message
                .contains("neither stability nor an instability is established")
        );
        assert!(result.warnings.iter().all(|w| w.code != "SCF_UNSTABLE"));
    }
}

/// A rotation space of at most 48 parameters is diagonalized whole, and an
/// exact answer is not an unresolved one: lithium hydride in a minimal basis
/// (eight rotations a class) and sodium hydride (nine) are "stable" after the
/// single iteration they are allowed, at `1e-12` and at a tolerance no
/// residual can meet, and their eigenvalues are those of an unhurried solve.
/// Asked of a seven-vector start, `1e-12` used to leave these "unconverged".
#[test]
fn a_space_diagonalized_whole_is_converged_whatever_the_tolerance() {
    let ctx = Ctx::new();
    for job in [
        x2c_job("Li 0 0 0\nH 0 0 1.6", "X2C-RHF", "STO-3G", 0, 1),
        ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
    ] {
        let unhurried = execute(&ctx, &spec(&with_engine(job.clone(), checked()))).unwrap();
        passed(&unhurried);
        assert_eq!(block(&unhurried).status, "stable");
        for tolerance in [1e-12, 1e-300] {
            let result = execute(
                &ctx,
                &spec(&with_engine(
                    job.clone(),
                    json!({"stability":{"mode":"check","max_iterations":1,"tolerance":tolerance}}),
                )),
            )
            .unwrap();
            passed(&result);
            let evidence = block(&result);
            assert!(evidence.converged, "{tolerance:e}");
            assert_eq!(evidence.status, "stable");
            assert_eq!(evidence.checked.len(), block(&unhurried).checked.len());
            for (one, many) in evidence.checked.iter().zip(&block(&unhurried).checked) {
                assert_eq!(one.class, many.class);
                assert_eq!(
                    one.lowest_eigenvalue.map(f64::to_bits),
                    many.lowest_eigenvalue.map(f64::to_bits),
                    "{}",
                    one.class
                );
            }
            assert!(
                result
                    .warnings
                    .iter()
                    .all(|w| w.code != "SCF_STABILITY_UNCONVERGED" && w.code != "SCF_UNSTABLE")
            );
        }
    }
}

/// Everything the routes do not do is refused where the job is read, by
/// field, before any integral — in canonicalization, planning and execution.
#[test]
fn unsupported_stability_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let x2c_base = || x2c_job("H 0 0 0\nH 0 0 0.74", "X2C-RHF", "6-31G", 0, 1);
    let ecp_base = || ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1);
    let refused = |value: Value, field: &str, needle: &str| {
        let job = spec(&value);
        let error = canonical_spec(&job).unwrap_err();
        let text = serde_json::to_value(&error).unwrap().to_string();
        assert!(text.contains(field), "{value}: {text}");
        assert!(text.contains(needle), "{value}: {text}");
        assert!(plan_with_ctx(&ctx, &job).is_err(), "planned {value}");
        assert!(execute(&ctx, &job).is_err(), "ran {value}");
    };
    for (base, route) in [(x2c_base(), "x2c"), (ecp_base(), "ecp")] {
        let mode = format!("{route}.engine.stability.mode");
        let whole = format!("{route}.engine.stability");
        refused(
            with_engine(base.clone(), json!({"stability":{"mode":"follow"}})),
            &mode,
            "follow is not implemented on this route",
        );
        refused(
            with_engine(base.clone(), json!({"stability":{"mode":"rescue"}})),
            &mode,
            "requires off or check",
        );
        refused(
            with_engine(base.clone(), json!({"stability":{"threshold":1e-5}})),
            &whole,
            "require mode check",
        );
        refused(
            with_engine(
                base.clone(),
                json!({"stability":{"mode":"off","classes":{"complex":false}}}),
            ),
            &whole,
            "require mode check",
        );
        for (control, value) in [("max_follows", json!(2)), ("follow_step", json!(0.3))] {
            let mut engine = checked();
            engine["stability"][control] = value;
            refused(
                with_engine(base.clone(), engine),
                &whole,
                "belong to follow mode",
            );
        }
        refused(
            with_engine(
                base.clone(),
                json!({"stability":{"mode":"check","max_iterations":0}}),
            ),
            &format!("{whole}.max_iterations"),
            "at least one",
        );
        refused(
            with_engine(
                base.clone(),
                json!({"stability":{"mode":"check","tolerance":0.0}}),
            ),
            &format!("{whole}.tolerance"),
            "positive tolerance",
        );
        // Tasks that converge their own references are not wired.
        for prop in ["gradient", "optimize", "frequencies", "resource"] {
            let mut value = with_engine(base.clone(), checked());
            value["task"] = json!({"prop":prop});
            refused(value, &mode, "energy, dipole and quadrupole jobs only");
        }
        // The properties that share the single-point reference are.
        for prop in ["dipole", "quadrupole"] {
            let mut value = with_engine(base.clone(), checked());
            value["task"] = json!({"prop":prop});
            assert!(canonical_spec(&spec(&value)).is_ok(), "{value}");
        }
    }
    // `classes.real` switches the RHF spin probe and nothing on UHF/ROHF.
    for (method, mult) in [("X2C-UHF", 2), ("X2C-ROHF", 2)] {
        refused(
            with_engine(
                x2c_job("Li 0 0 0\nH 0 0 1.6", method, "STO-3G", 1, mult),
                json!({"stability":{"mode":"check","classes":{"real":false}}}),
            ),
            "x2c.engine.stability.classes.real",
            "always examined",
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn kohn_sham_stability_requests_are_refused_or_admitted_by_route() {
    let ctx = Ctx::new();
    let refused = |value: Value, field: &str, needle: &str| {
        let job = spec(&value);
        let error = canonical_spec(&job).unwrap_err();
        let text = serde_json::to_value(&error).unwrap().to_string();
        assert!(text.contains(field), "{value}: {text}");
        assert!(text.contains(needle), "{value}: {text}");
        assert!(plan_with_ctx(&ctx, &job).is_err(), "planned {value}");
        assert!(execute(&ctx, &job).is_err(), "ran {value}");
    };
    // The probes of these routes are Hartree–Fock kernels, so X2C refuses
    // every Kohn–Sham method. The paired ECP route has an analysis of its own
    // with the functional's kernel, for ECP-UKS alone (`ecp_fe_ks_jobs` runs
    // it); the restricted one is refused.
    let kohn_sham = |method: &str, geom: &str, basis: &str| {
        let mut value = with_engine(x2c_job(geom, method, basis, 0, 1), checked());
        value["method"]["functional"] = json!("PBE");
        value
    };
    for method in ["X2C-RKS", "X2C-UKS"] {
        refused(
            kohn_sham(method, "H 0 0 0\nH 0 0 0.74", "6-31G"),
            "x2c.engine.stability.mode",
            "not available for Kohn-Sham references",
        );
    }
    let sodium_hydride = |method: &str| kohn_sham(method, "Na 0 0 0\nH 0 0 1.8", "LANL2DZ+6-31G");
    refused(
        sodium_hydride("ECP-RKS"),
        "ecp.engine.stability.mode",
        "implemented for ECP-UKS only",
    );
    let admitted = canonical_spec(&spec(&sodium_hydride("ECP-UKS"))).unwrap();
    let written = admitted.engine.stability.as_ref().unwrap();
    assert_eq!(written.mode.as_deref(), Some("check"));
    // Its classes are the real rotations; the others have no kernel there.
    let mut spin_flip = sodium_hydride("ECP-UKS");
    spin_flip["engine"]["stability"]["classes"] = json!({"spin_flip":true});
    refused(
        spin_flip,
        "ecp.engine.stability.classes",
        "no Kohn-Sham kernel on this route",
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// A negative threshold counts positive eigenvalues as instabilities: at
/// `-10` every class of an equilibrium minimum would be published as
/// "unstable", under a warning that calls it a saddle point. The ordinary
/// route takes the threshold signed; these routes refuse it by field, and
/// accept zero, the boundary. Every eigenvalue of the fixture is positive, so
/// the refused request is exactly the one that would have been wrong.
#[test]
fn a_negative_threshold_is_refused_instead_of_calling_a_minimum_a_saddle() {
    let ctx = Ctx::new();
    for (base, route) in [
        (
            x2c_job("H 0 0 0\nH 0 0 0.74", "X2C-RHF", "6-31G", 0, 1),
            "x2c",
        ),
        (
            ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
            "ecp",
        ),
    ] {
        let with_threshold = |threshold: f64| {
            spec(&with_engine(
                base.clone(),
                json!({"stability":{"mode":"check","threshold":threshold}}),
            ))
        };
        for threshold in [-10.0, -1e-9] {
            let job = with_threshold(threshold);
            let error = canonical_spec(&job).unwrap_err();
            let text = serde_json::to_value(&error).unwrap().to_string();
            assert!(
                text.contains(&format!("{route}.engine.stability.threshold")),
                "{text}"
            );
            assert!(text.contains("finite non-negative value"), "{text}");
            assert!(plan_with_ctx(&ctx, &job).is_err());
            assert!(execute(&ctx, &job).is_err());
        }
        let boundary = execute(&ctx, &with_threshold(0.0)).unwrap();
        passed(&boundary);
        let evidence = block(&boundary);
        assert_eq!(
            (evidence.status.as_str(), evidence.threshold),
            ("stable", 0.0)
        );
        assert!(
            evidence
                .checked
                .iter()
                .all(|c| c.lowest_eigenvalue.unwrap() > 1e-2),
            "{evidence:?}"
        );
        assert!(boundary.warnings.iter().all(|w| w.code != "SCF_UNSTABLE"));
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The analysis is a function of the job and nothing else: the same bits at
/// one, two and eight workers.
#[test]
fn evidence_is_bitwise_identical_at_one_two_and_eight_workers() {
    let jobs = [
        with_engine(
            x2c_job("Li 0 0 0\nH 0 0 1.6", "X2C-UHF", "STO-3G", 1, 2),
            checked(),
        ),
        with_engine(
            x2c_job("H 0 0 0\nH 0 0 2.54", "X2C-RHF", "6-31G", 0, 1),
            checked(),
        ),
        with_engine(
            ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
            checked(),
        ),
        with_engine(
            ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-ROHF", "LANL2DZ+6-31G", 0, 3),
            checked(),
        ),
    ];
    let run = |workers: usize| -> Vec<(u64, String)> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            jobs.iter()
                .map(|job| {
                    let result = execute(&Ctx::new(), &spec(job)).unwrap();
                    passed(&result);
                    let evidence = block(&result);
                    let bits: Vec<Option<u64>> = evidence
                        .checked
                        .iter()
                        .map(|c| c.lowest_eigenvalue.map(f64::to_bits))
                        .collect();
                    (
                        result.energy.total.to_bits(),
                        format!("{bits:?} {}", serde_json::to_string(evidence).unwrap()),
                    )
                })
                .collect()
        })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

/// A stored X2C result is served only if its evidence is what the job would
/// publish; the paired route replays natively and compares the whole block.
#[test]
fn caches_serve_only_evidence_the_job_would_publish() {
    let ctx = Ctx::new();
    let job = spec(&with_engine(
        x2c_job("H 0 0 0\nH 0 0 2.54", "X2C-RHF", "6-31G", 0, 1),
        checked(),
    ));
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    passed(&fresh);
    assert_eq!(block(&fresh).status, "unstable");
    let hit = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.x2c, fresh.x2c);
    assert_eq!(hit.warnings, fresh.warnings);
    let corruptions: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().stability = None,
        |r| r.x2c.as_mut().unwrap().stability_analyzed = false,
        |r| r.x2c.as_mut().unwrap().stability.as_mut().unwrap().status = "stable".into(),
        |r| {
            r.x2c.as_mut().unwrap().stability.as_mut().unwrap().checked[1].lowest_eigenvalue =
                Some(0.1);
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .stability
                .as_mut()
                .unwrap()
                .threshold = 1.0;
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .stability
                .as_mut()
                .unwrap()
                .not_checked = vec!["spin".into()];
        },
        |r| r.warnings.retain(|w| w.code != "SCF_UNSTABLE"),
        |r| {
            for w in &mut r.warnings {
                if w.code == "SCF_UNSTABLE" {
                    w.message = "the converged solution is fine".into();
                }
            }
        },
    ];
    for corrupt in corruptions {
        let mut stale = fresh.clone();
        corrupt(&mut stale);
        store.record(&key, &stale, None).unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!got.run.cached, "a corrupted entry was served");
        assert_eq!(got.x2c, fresh.x2c);
    }
    // A result that carries evidence nobody asked for is not this job's.
    let mut plain = job.clone();
    plain.engine.stability = None;
    let plain_key = CacheKey::of(&plain).unwrap();
    let honest = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
    unanalysed(&honest);
    let mut forged = honest.clone();
    forged.x2c.as_mut().unwrap().stability = fresh.x2c.as_ref().unwrap().stability.clone();
    forged.x2c.as_mut().unwrap().stability_analyzed = true;
    store.record(&plain_key, &forged, None).unwrap();
    let got = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
    assert!(!got.run.cached);
    unanalysed(&got);

    let paired = spec(&with_engine(
        ecp_job("H 0 0 0\nH 0 0 2.54", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
        checked(),
    ));
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &paired, Some(&mut store)).unwrap();
    passed(&fresh);
    let hit = execute_cached(&ctx, &paired, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.ecp, fresh.ecp);
    assert_eq!(block(&hit).status, "unstable");
    assert_eq!(ctx.memory().used(), 0);
}

/// The request is admitted against memory before anything runs, and a refusal
/// leaves no reservation behind.
#[test]
fn the_analysis_is_admitted_against_memory_and_releases_everything() {
    for (plain, bytes) in [
        (
            x2c_job("H 0 0 0\nH 0 0 0.74", "X2C-RHF", "6-31G", 0, 1),
            x2c::stability::WORKSPACE_BYTES,
        ),
        (
            ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1),
            extended::stability::WORKSPACE_BYTES,
        ),
    ] {
        let asked = spec(&with_engine(plain.clone(), checked()));
        let need = plan_with_ctx(&Ctx::new(), &asked)
            .unwrap()
            .memory
            .required_bytes;
        let without = plan_with_ctx(&Ctx::new(), &spec(&plain))
            .unwrap()
            .memory
            .required_bytes;
        assert_eq!(need - without, bytes);
        // Enough for the plain job, not for the analysis on top of it.
        let low = Ctx::new().with_memory_limit(need - 1);
        let refused = execute(&low, &asked).unwrap();
        assert_eq!(refused.status, Status::Fail);
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(low.memory().used(), 0);
        let enough = Ctx::new().with_memory_limit(need);
        passed(&execute(&enough, &asked).unwrap());
        assert_eq!(enough.memory().used(), 0);
    }
}

/// The analysis follows the reference's own route through the job: direct
/// integrals give the dense numbers, a property request rides on the same
/// reference and so carries the same block, and a finite nucleus — a different
/// Hamiltonian and pair energy — passes the energy-identity guard and moves
/// the curvature by no more than it moves anything else.
#[test]
fn direct_integrals_property_jobs_and_finite_nuclei_carry_consistent_evidence() {
    let ctx = Ctx::new();
    let base = x2c_job("Li 0 0 0\nH 0 0 1.6", "X2C-RHF", "STO-3G", 0, 1);
    let dense = execute(&ctx, &spec(&with_engine(base.clone(), checked()))).unwrap();
    passed(&dense);
    assert_eq!(block(&dense).status, "stable");

    let direct = execute(
        &ctx,
        &spec(&with_engine(
            base.clone(),
            json!({"fock":"direct","stability":{"mode":"check"}}),
        )),
    )
    .unwrap();
    passed(&direct);
    assert_eq!(direct.x2c.as_ref().unwrap().fock, "direct");
    for class in ["real", "spin", "complex", "spin-flip"] {
        let (a, b) = (
            eigenvalue(block(&dense), class),
            eigenvalue(block(&direct), class),
        );
        assert!((a - b).abs() < 1e-8, "{class}: dense {a}, direct {b}");
    }

    for prop in ["dipole", "quadrupole"] {
        let mut value = with_engine(base.clone(), checked());
        value["task"] = json!({"prop":prop});
        let result = execute(&ctx, &spec(&value)).unwrap();
        passed(&result);
        let x = result.x2c.as_ref().unwrap();
        assert!(x.dipole.is_some() || x.quadrupole.is_some());
        assert_eq!(block(&result), block(&dense), "{prop}");
    }

    let mut finite = with_engine(base, checked());
    finite["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[4.6e-5, 1.6e-5]});
    let finite = execute(&ctx, &spec(&finite)).unwrap();
    passed(&finite);
    assert_eq!(finite.x2c.as_ref().unwrap().nuclear_model, "gaussian");
    assert_ne!(finite.energy.total.to_bits(), dense.energy.total.to_bits());
    for class in ["real", "spin", "complex", "spin-flip"] {
        let (a, b) = (
            eigenvalue(block(&dense), class),
            eigenvalue(block(&finite), class),
        );
        assert!((a - b).abs() < 1e-5, "{class}: point {a}, Gaussian {b}");
    }

    // The paired route's property jobs share their reference the same way.
    let paired = ecp_job("Na 0 0 0\nH 0 0 1.8", "ECP-RHF", "LANL2DZ+6-31G", 0, 1);
    let energy = execute(&ctx, &spec(&with_engine(paired.clone(), checked()))).unwrap();
    let mut value = with_engine(paired, checked());
    value["task"] = json!({"prop":"dipole"});
    let dipole = execute(&ctx, &spec(&value)).unwrap();
    passed(&dipole);
    assert!(dipole.ecp.as_ref().unwrap().dipole.is_some());
    assert_eq!(block(&dipole), block(&energy));
    assert_eq!(ctx.memory().used(), 0);
}

/// The shipped example: sextet FeCl with the iron core replaced, the open-shell
/// transition-metal reference this evidence exists for. What can be said
/// without trusting the code under test is the symmetry content: a high-spin
/// collinear determinant can be turned over as a whole at no cost, so its
/// spin-flip class has an exact zero mode — neither positive nor an
/// instability — and nothing may be reported below the threshold unflagged.
#[test]
fn the_fecl_example_runs_and_reports_the_spin_zero_mode() {
    let job: JobSpec = serde_json::from_str(include_str!(
        "../../doc/examples/ecp-fecl-uhf-stability.json"
    ))
    .unwrap();
    let canonical = canonical_spec(&job).unwrap();
    assert_eq!(canonical.method.method, "ECP-UHF");
    assert_eq!(
        canonical.engine.stability.as_ref().unwrap().mode.as_deref(),
        Some("check")
    );
    let ctx = Ctx::new();
    let result = execute(&ctx, &job).unwrap();
    passed(&result);
    let evidence = block(&result);
    assert_eq!(evidence.family, "uhf");
    assert!(evidence.converged);
    assert_eq!(
        evidence
            .checked
            .iter()
            .map(|c| c.class.as_str())
            .collect::<Vec<_>>(),
        ["real", "complex", "spin-flip"]
    );
    assert!(evidence.not_checked.is_empty());
    assert!(
        eigenvalue(evidence, "spin-flip").abs() < 1e-6,
        "{evidence:?}"
    );
    let lowest = evidence
        .checked
        .iter()
        .filter_map(|c| c.lowest_eigenvalue)
        .fold(f64::INFINITY, f64::min);
    assert_eq!(
        evidence.status,
        if lowest < -1e-6 { "unstable" } else { "stable" }
    );
    assert_eq!(
        result.warnings.iter().any(|w| w.code == "SCF_UNSTABLE"),
        evidence.status == "unstable"
    );
    // Sextet: five unpaired valence electrons, and a determinant that is one.
    assert_eq!(result.diag.s_squared_exact, Some(8.75));
    assert_eq!(ctx.memory().used(), 0);
}
