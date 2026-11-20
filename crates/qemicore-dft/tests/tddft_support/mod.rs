//! Shared fixtures for the TDA/TDDFT integration tests, and the independent
//! route to the response matrices that those tests hold the code to.
//!
//! The independent route never touches `qemicore_dft::tddft::operator` or
//! the analytic kernel in `functional/kernel.rs`: it transforms the SCF's own
//! dense AO integrals to the MO basis with explicit loops, and obtains the
//! exchange-correlation kernel by differentiating the Kohn–Sham potential
//! matrix numerically with respect to the density matrix.
#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::{Molecular, Reference, Spin};
use qemicore_ints::{MdEngine, eri_index};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| {
                Atom::new(symbol, Point::angstrom(*x, *y, *z)).expect("atom")
            })
            .collect(),
        charge,
        1,
    )
    .expect("molecule")
}

pub(crate) fn h2() -> Molecule {
    molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.74])], 0)
}

pub(crate) fn heh_plus() -> Molecule {
    molecule(&[("He", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.7743])], 1)
}

pub(crate) fn lih() -> Molecule {
    molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.5957])], 0)
}

pub(crate) fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("H", [0.0, -0.757, 0.587]),
        ],
        0,
    )
}

pub(crate) fn formaldehyde() -> Molecule {
    molecule(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 1.208]),
            ("H", [0.0, 0.943, -0.587]),
            ("H", [0.0, -0.943, -0.587]),
        ],
        0,
    )
}

pub(crate) fn ethylene() -> Molecule {
    molecule(
        &[
            ("C", [0.0, 0.0, 0.6695]),
            ("C", [0.0, 0.0, -0.6695]),
            ("H", [0.0, 0.9289, 1.2321]),
            ("H", [0.0, -0.9289, 1.2321]),
            ("H", [0.0, 0.9289, -1.2321]),
            ("H", [0.0, -0.9289, -1.2321]),
        ],
        0,
    )
}

/// A converged closed-shell SCF and everything it was run with.
pub(crate) struct Case {
    pub(crate) ctx: Ctx,
    pub(crate) mol: Molecule,
    pub(crate) basis: BasisSet,
    pub(crate) settings: ScfSettings,
    pub(crate) xc: Option<XcContribution>,
    pub(crate) scf: RhfResult,
}

pub(crate) fn scf_settings() -> ScfSettings {
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    settings
}

impl Case {
    /// Hartree–Fock when `functional` is `None`.
    pub(crate) fn new(
        mol: Molecule,
        basis: &str,
        functional: Option<Box<dyn Functional>>,
        grid: GridSettings,
    ) -> Self {
        Self::with_settings(Ctx::new(), mol, basis, functional, grid, scf_settings())
    }

    pub(crate) fn with_settings(
        ctx: Ctx,
        mol: Molecule,
        basis: &str,
        functional: Option<Box<dyn Functional>>,
        grid: GridSettings,
        settings: ScfSettings,
    ) -> Self {
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let xc = functional
            .map(|f| XcContribution::new(&ctx, &mol, &basis, f, grid).expect("functional"));
        let scf = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings,
            xc.as_ref().map(|x| x as &dyn FockContribution),
        )
        .expect("scf");
        Self {
            ctx,
            mol,
            basis,
            settings,
            xc,
            scf,
        }
    }

    pub(crate) fn exchange(&self) -> f64 {
        self.xc
            .as_ref()
            .map_or(1.0, FockContribution::exact_exchange)
    }

    /// Run `body` with the validated reference of this case.
    pub(crate) fn with_reference<T>(&self, body: impl FnOnce(&Ctx, &Reference<'_>) -> T) -> T {
        self.with_reference_in(&self.ctx, body)
    }

    /// As [`Self::with_reference`], in another context (a budget, a token).
    pub(crate) fn with_reference_in<T>(
        &self,
        ctx: &Ctx,
        body: impl FnOnce(&Ctx, &Reference<'_>) -> T,
    ) -> T {
        let molecular = Molecular::new(
            ctx,
            &self.mol,
            &self.basis,
            &MdEngine::new(),
            self.settings,
            &self.scf,
            self.xc.as_ref(),
        )
        .expect("molecular");
        let interaction = molecular.interaction(ctx).expect("interaction");
        let reference = molecular
            .reference(ctx, &self.scf, &interaction)
            .expect("reference");
        body(ctx, &reference)
    }
}

/// `A` and `B` over the SCF's own orbitals, indexed `i * n_virtual + a`.
pub(crate) struct Independent {
    pub(crate) a: Matrix<f64>,
    pub(crate) b: Matrix<f64>,
    pub(crate) occupied: usize,
    pub(crate) virtuals: usize,
}

/// All MO integrals `(pq|rs)` by four explicit quarter transformations.
fn mo_integrals(n: usize, orbitals: usize, ao: &[f64], c: &Matrix<f64>) -> Vec<f64> {
    assert_eq!(n, orbitals, "the fixtures have no linear dependencies");
    let mut current = ao.to_vec();
    for position in 0..4 {
        let next: Vec<f64> = (0..current.len())
            .map(|index| {
                let mut digits = [
                    index / (n * n * n),
                    index / (n * n) % n,
                    index / n % n,
                    index % n,
                ];
                let mo = digits[position];
                let mut total = 0.0;
                for mu in 0..n {
                    digits[position] = mu;
                    total += c.get(mu, mo)
                        * current[eri_index(n, digits[0], digits[1], digits[2], digits[3])];
                }
                total
            })
            .collect();
        current = next;
    }
    current
}

/// The alpha exchange-correlation potential matrix at a pair of spin densities.
fn alpha_potential(case: &Case, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Matrix<f64> {
    let xc = case.xc.as_ref().expect("a functional");
    let evaluated =
        FockContribution::evaluate(xc, &case.ctx, &Density::Unrestricted { alpha, beta })
            .expect("xc evaluation");
    evaluated.fock.expect("a potential").alpha().clone()
}

/// Add the numerically differentiated kernel block to `A` and `B`.
fn add_kernel(case: &Case, spin: Spin, step: f64, a: &mut Matrix<f64>, b: &mut Matrix<f64>) {
    let c = &case.scf.coefficients;
    let (n, orbitals) = (c.rows(), c.cols());
    let (o, v) = (case.scf.n_occupied, orbitals - case.scf.n_occupied);
    let mut occupied = Matrix::zeros(n, o);
    for mu in 0..n {
        for i in 0..o {
            occupied.set(mu, i, c.get(mu, i));
        }
    }
    let half = occupied.matmul(&occupied.transpose()).expect("density");
    let sign = match spin {
        Spin::Singlet => 1.0,
        Spin::Triplet => -1.0,
    };
    for j in 0..o {
        for bv in 0..v {
            let pb = o + bv;
            let mut direction = Matrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..n {
                    direction.set(
                        mu,
                        nu,
                        0.5 * (c.get(mu, j) * c.get(nu, pb) + c.get(mu, pb) * c.get(nu, j)),
                    );
                }
            }
            let displaced = |t: f64| {
                alpha_potential(
                    case,
                    &half.axpy(t, &direction).expect("alpha"),
                    &half.axpy(sign * t, &direction).expect("beta"),
                )
            };
            let (p1, m1) = (displaced(step), displaced(-step));
            let (p2, m2) = (displaced(2.0 * step), displaced(-2.0 * step));
            let mut derivative = Matrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..n {
                    derivative.set(
                        mu,
                        nu,
                        (8.0 * (p1.get(mu, nu) - m1.get(mu, nu))
                            - (p2.get(mu, nu) - m2.get(mu, nu)))
                            / (12.0 * step),
                    );
                }
            }
            let projected = c
                .transpose()
                .matmul(&derivative)
                .expect("left")
                .matmul(c)
                .expect("right");
            for i in 0..o {
                for av in 0..v {
                    let (row, column) = (i * v + av, j * v + bv);
                    let kernel = projected.get(i, o + av);
                    a.set(row, column, a.get(row, column) + kernel);
                    b.set(row, column, b.get(row, column) + kernel);
                }
            }
        }
    }
}

/// The response matrices by an independent route.
///
/// `step` is the finite-difference step in the density matrix. The kernel
/// block is `K_{ia,jb} = c_iᵀ (dV_α/dt) c_a` for the density direction
/// `δP_α = t S_jb`, `δP_β = ±t S_jb` (`+` singlet, `−` triplet), with
/// `S_jb = ½(c_j c_bᵀ + c_b c_jᵀ)`, by a five-point central stencil.
pub(crate) fn independent(case: &Case, spin: Spin, step: f64) -> Independent {
    let scf = &case.scf;
    let c = &scf.coefficients;
    let (n, orbitals) = (c.rows(), c.cols());
    let (o, v) = (scf.n_occupied, orbitals - scf.n_occupied);
    let eri = scf.eri.as_ref().expect("kept integrals");
    let mo = mo_integrals(n, orbitals, eri, c);
    let g = |p: usize, q: usize, r: usize, s: usize| mo[eri_index(n, p, q, r, s)];
    let exchange = case.exchange();
    let coulomb = match spin {
        Spin::Singlet => 2.0,
        Spin::Triplet => 0.0,
    };
    let dimension = o * v;
    let mut a = Matrix::zeros(dimension, dimension);
    let mut b = Matrix::zeros(dimension, dimension);
    for i in 0..o {
        for av in 0..v {
            for j in 0..o {
                for bv in 0..v {
                    let (row, column) = (i * v + av, j * v + bv);
                    let (pa, pb) = (o + av, o + bv);
                    let mut a_value = coulomb * g(i, pa, j, pb) - exchange * g(i, j, pa, pb);
                    if row == column {
                        a_value += scf.orbital_energies[pa] - scf.orbital_energies[i];
                    }
                    a.set(row, column, a_value);
                    b.set(
                        row,
                        column,
                        coulomb * g(i, pa, j, pb) - exchange * g(i, pb, j, pa),
                    );
                }
            }
        }
    }
    if case.xc.is_some() {
        add_kernel(case, spin, step, &mut a, &mut b);
    }
    Independent {
        a,
        b,
        occupied: o,
        virtuals: v,
    }
}

pub(crate) fn symmetrize(m: &Matrix<f64>) -> Matrix<f64> {
    let n = m.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, 0.5 * (m.get(i, j) + m.get(j, i)));
        }
    }
    out
}

pub(crate) fn eigenvalues(m: &Matrix<f64>) -> Vec<f64> {
    linalg::eigh(&Ctx::new(), &symmetrize(m)).expect("eigh").0
}

impl Independent {
    pub(crate) fn plus(&self) -> Matrix<f64> {
        self.a.axpy(1.0, &self.b).expect("A+B")
    }

    pub(crate) fn minus(&self) -> Matrix<f64> {
        self.a.axpy(-1.0, &self.b).expect("A-B")
    }

    /// Tamm–Dancoff excitation energies: the eigenvalues of `A`.
    pub(crate) fn tamm_dancoff(&self) -> Vec<f64> {
        eigenvalues(&self.a)
    }

    /// `ω²` of the full problem by the form `(A+B)^{1/2}(A−B)(A+B)^{1/2}` —
    /// the square root of the *other* matrix from the one the code takes.
    pub(crate) fn squared(&self) -> Vec<f64> {
        let ctx = Ctx::new();
        let (weights, frame) = linalg::eigh(&ctx, &symmetrize(&self.plus())).expect("eigh");
        assert!(
            weights[0] > 0.0,
            "A+B is not positive definite: {}",
            weights[0]
        );
        let n = weights.len();
        let mut scaled = Matrix::zeros(n, n);
        for (j, weight) in weights.iter().enumerate() {
            for i in 0..n {
                scaled.set(i, j, frame.get(i, j) * weight.sqrt());
            }
        }
        let half = scaled.matmul(&frame.transpose()).expect("root");
        eigenvalues(
            &half
                .matmul(&self.minus())
                .expect("left")
                .matmul(&half)
                .expect("right"),
        )
    }
}

pub(crate) fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}
