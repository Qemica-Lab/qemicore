//! Diagnosis of the lattice DMET of the half-filled Hubbard chain: is the
//! distance from the Bethe ansatz the method's, or the implementation's?
//!
//! ```sh
//! cargo run --release --offline -p qemicore-embed --example hubbard_dmet_diagnosis
//! ```
//!
//! # The reference
//!
//! G. Knizia and G. K.-L. Chan, Phys. Rev. Lett. 109, 186404 (2012),
//! arXiv:1204.5783v2. The numbers in [`PUBLISHED`] are **read from the
//! figures**: Figs. 1(a) and 2 of the arXiv version are vector graphics, and
//! the vertices of the plotted curves at `⟨n⟩ = 1` were converted with the
//! axes' own tick coordinates. The Bethe-ansatz curve of the same figure,
//! read the same way, gives `−1.040360`, `−0.573716`, `−0.327519` against the
//! Lieb–Wu `−1.040369`, `−0.573729`, `−0.327531`: the reading is good to
//! `2e-5`.
//! The paper's lattice is 480 sites with antiperiodic boundaries, its bath is
//! non-interacting, its fit is over the whole impurity-plus-bath density
//! (its eq. 5), and its text gives the one-site error as 0.12 % at `U = 1`
//! and 4 % at `U = 4`.
//!
//! # The second implementation
//!
//! [`Chain`] is DMET of the half-filled chain written a second time, sharing
//! nothing with `qemicore_embed::periodic_dmet` but the exact cluster solver:
//! the lattice determinant from a dense real-space diagonalisation (the
//! library sums over k), the bath from the eigenvectors of `D_EFᵀ D_EF` (the
//! library takes a singular-value decomposition), the double occupancy from
//! the CI vector's bit strings (the library contracts a two-particle
//! density), and its own least-squares fit. It works in the particle–hole
//! symmetric gauge, the fragment's level at `−U/2` and the bath's at zero,
//! which differs from the library's (bath at the Hartree level `U/2`) by a
//! constant on a cluster of fixed electron number. Each hypothesis about what
//! might be wrong is one switch of it.

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::lattice::{self, Boundary, HubbardParameters, Lattice};
use qemicore_embed::periodic_dmet::{self, DmetResult, Fit, Settings};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// `(U, sites in the fragment, energy per site, double occupancy)` at half
/// filling, read from Figs. 1(a) and 2 of arXiv:1204.5783v2 (see the module
/// docs for how, and to what accuracy). Fig. 1(a) has no curve at `U = 2`.
const PUBLISHED: [(f64, usize, Option<f64>, f64); 12] = [
    (1.0, 1, Some(-1.041_571), 0.225_574),
    (1.0, 2, Some(-1.040_668), 0.221_737),
    (1.0, 4, Some(-1.040_468), 0.218_184),
    (2.0, 1, None, 0.201_834),
    (2.0, 2, None, 0.191_697),
    (2.0, 4, None, 0.182_790),
    (4.0, 1, Some(-0.550_653), 0.158_619),
    (4.0, 2, Some(-0.551_517), 0.118_432),
    (4.0, 4, Some(-0.560_792), 0.103_974),
    (8.0, 1, Some(-0.236_654), 0.095_584),
    (8.0, 2, Some(-0.291_383), 0.037_737),
    (8.0, 4, Some(-0.312_723), 0.036_005),
];

/// `J_n(x)` by the trapezoidal rule on its integral representation.
fn bessel(n: f64, x: f64) -> f64 {
    let panels = 256;
    let mut acc = 0.0;
    for k in 0..=panels {
        let tau = std::f64::consts::PI * f64::from(k) / f64::from(panels);
        let weight = if k == 0 || k == panels { 0.5 } else { 1.0 };
        acc += weight * (n * tau - x * tau.sin()).cos();
    }
    acc / f64::from(panels)
}

/// The Lieb–Wu energy per site of the half-filled chain, hopping one
/// (E. H. Lieb and F. Y. Wu, Phys. Rev. Lett. 20, 1445 (1968)).
fn bethe_ansatz(u: f64) -> f64 {
    let panels = 20_000;
    let upper = 90.0 / u + 10.0;
    let step = upper / f64::from(panels);
    let integrand = |omega: f64| {
        if omega == 0.0 {
            0.25
        } else {
            bessel(0.0, omega) * bessel(1.0, omega) / (omega * (1.0 + (0.5 * omega * u).exp()))
        }
    };
    let mut acc = integrand(0.0) + integrand(upper);
    for k in 1..panels {
        acc += integrand(step * f64::from(k)) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    -4.0 * acc * step / 3.0
}

/// The library's model of a ring of `sites` sites in fragments of `fragment`.
fn ring(sites: usize, fragment: usize, antiperiodic: bool, u: f64) -> Lattice {
    let mut boundary = [Boundary::Periodic; 3];
    if antiperiodic {
        boundary[0] = Boundary::Antiperiodic;
    }
    lattice::hubbard(
        [sites, 1, 1],
        boundary,
        &HubbardParameters::one_band(1.0, u),
    )
    .expect("chain")
    .supercell([fragment, 1, 1])
    .expect("fragments")
}

fn library(ctx: &Ctx, model: &Lattice, settings: Settings) -> DmetResult {
    periodic_dmet::run(ctx, model, settings).expect("library DMET")
}

/// The cluster Hamiltonian the solver is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bath {
    /// Interaction on the fragment only; the correlation potential on every
    /// cell but the fragment's. The paper's, and the library's.
    NonInteracting,
    /// The same with the correlation potential left on the fragment too.
    PotentialOnFragment,
    /// The chain's own interaction projected onto the whole cluster and the
    /// core's mean field in the one-body term; the potential shapes the bath
    /// only.
    Interacting,
}

/// Which density elements the correlation potential is fitted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Match {
    /// All pairs of cluster orbitals.
    Cluster,
    /// Pairs of fragment orbitals.
    Fragment,
}

/// A half-filled Hubbard ring and its fragment, for the second
/// implementation.
#[derive(Debug, Clone, Copy)]
struct Chain {
    sites: usize,
    antiperiodic: bool,
    u: f64,
    fragment: usize,
}

/// One solved cluster.
struct Solved {
    /// Spin-summed density over the cluster.
    gamma: Matrix<f64>,
    /// `⟨n↑n↓⟩` on each fragment site.
    double: Vec<f64>,
    /// The bare hopping over the cluster.
    hopping: Matrix<f64>,
    /// The one-body term the solver was given.
    one_body: Matrix<f64>,
    /// The cluster orbitals over the sites.
    orbitals: Matrix<f64>,
}

/// A converged (or one-shot) calculation of the second implementation.
struct Outcome {
    solved: Solved,
    potential: Matrix<f64>,
    residual: f64,
    iterations: usize,
    converged: bool,
}

/// The symmetric cell matrix with `values` in the upper-triangle `slots`.
fn cell_potential(n: usize, slots: &[(usize, usize)], values: &[f64]) -> Matrix<f64> {
    let mut u = Matrix::zeros(n, n);
    for (&(a, b), &value) in slots.iter().zip(values) {
        u.set(a, b, value);
        u.set(b, a, value);
    }
    u
}

/// Every upper-triangle element of the cell.
fn all_slots(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|a| (a..n).map(move |b| (a, b))).collect()
}

/// Solve `a x = b` by Gaussian elimination with partial pivoting.
fn linear_solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot =
            (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[pivot * n + col].abs() < 1e-300 {
            return None;
        }
        for k in 0..n {
            a.swap(col * n + k, pivot * n + k);
        }
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = b[row];
        for k in (row + 1)..n {
            acc -= a[row * n + k] * x[k];
        }
        x[row] = acc / a[row * n + row];
    }
    Some(x)
}

/// Damped Gauss–Newton from `start`; `None` from `residual` marks a point
/// where it is not defined. Returns the parameters and `Σ r²`.
fn least_squares(start: &[f64], residual: &dyn Fn(&[f64]) -> Option<Vec<f64>>) -> (Vec<f64>, f64) {
    let cost_of = |r: &[f64]| r.iter().fold(0.0, |s, x| s + x * x);
    let p = start.len();
    let mut x = start.to_vec();
    let mut r = residual(&x).expect("the fit starts where the residual is defined");
    let mut cost = cost_of(&r);
    let mut damping = 1e-3;
    for _ in 0..200 {
        let m = r.len();
        let mut jacobian = vec![0.0; m * p];
        for j in 0..p {
            let h = 1e-5;
            let mut shifted = x.clone();
            shifted[j] = x[j] + h;
            let plus = residual(&shifted).expect("defined at the difference point");
            shifted[j] = x[j] - h;
            let minus = residual(&shifted).expect("defined at the difference point");
            for i in 0..m {
                jacobian[i * p + j] = (plus[i] - minus[i]) / (2.0 * h);
            }
        }
        let mut normal = vec![0.0; p * p];
        let mut gradient = vec![0.0; p];
        for a in 0..p {
            for b in 0..p {
                for i in 0..m {
                    normal[a * p + b] += jacobian[i * p + a] * jacobian[i * p + b];
                }
            }
            for i in 0..m {
                gradient[a] -= jacobian[i * p + a] * r[i];
            }
        }
        let largest = (0..p).fold(0.0_f64, |s, a| s.max(normal[a * p + a]));
        if largest == 0.0 {
            break;
        }
        let mut accepted = false;
        let mut moved = 0.0_f64;
        while damping < 1e12 {
            let mut shifted = normal.clone();
            for a in 0..p {
                shifted[a * p + a] += damping * largest;
            }
            if let Some(step) = linear_solve(shifted, gradient.clone()) {
                let trial: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
                if let Some(candidate) = residual(&trial) {
                    let trial_cost = cost_of(&candidate);
                    if trial_cost < cost {
                        moved = step.iter().fold(0.0, |s, d| s.max(d.abs()));
                        (x, r, cost) = (trial, candidate, trial_cost);
                        accepted = true;
                        break;
                    }
                }
            }
            damping *= 10.0;
        }
        if !accepted || moved < 1e-11 {
            break;
        }
        damping = (damping * 0.1).max(1e-12);
    }
    (x, cost)
}

impl Chain {
    /// The hopping matrix over the sites: `−1` between neighbours, with the
    /// sign of the bond that closes the ring reversed when antiperiodic.
    fn hopping(&self) -> Matrix<f64> {
        let l = self.sites;
        let mut t = Matrix::zeros(l, l);
        for i in 0..l {
            let j = (i + 1) % l;
            let value = if j == 0 && self.antiperiodic {
                1.0
            } else {
                -1.0
            };
            t.set(i, j, value);
            t.set(j, i, value);
        }
        t
    }

    /// `cell` on every fragment-sized cell; on every cell but the first when
    /// `skip_fragment`.
    fn replicated(&self, cell: &Matrix<f64>, skip_fragment: bool) -> Matrix<f64> {
        let (l, n) = (self.sites, self.fragment);
        let mut out = Matrix::zeros(l, l);
        for c in usize::from(skip_fragment)..l / n {
            for a in 0..n {
                for b in 0..n {
                    out.set(c * n + a, c * n + b, cell.get(a, b));
                }
            }
        }
        out
    }

    /// Per-spin density of the half-filled ground state of `t + u`; `None`
    /// when the highest occupied and lowest empty levels are closer than
    /// `1e-8`. The uniform Hartree level `U/2` changes nothing and is left
    /// out.
    fn density(&self, ctx: &Ctx, cell: &Matrix<f64>) -> Option<Matrix<f64>> {
        let l = self.sites;
        let h = self
            .hopping()
            .axpy(1.0, &self.replicated(cell, false))
            .expect("shape");
        let (levels, vectors) = eigh(ctx, &h).expect("diagonalisation");
        let pairs = l / 2;
        if levels[pairs] - levels[pairs - 1] < 1e-8 {
            return None;
        }
        let mut d = Matrix::zeros(l, l);
        for i in 0..l {
            for j in 0..=i {
                let mut acc = 0.0;
                for k in 0..pairs {
                    acc += vectors.get(i, k) * vectors.get(j, k);
                }
                d.set(i, j, acc);
                d.set(j, i, acc);
            }
        }
        Some(d)
    }

    /// Fragment sites as unit columns, then the bath: `D_EF v_k / σ_k` for
    /// the eigenpairs `(σ_k², v_k)` of `D_EFᵀ D_EF`, largest first.
    fn cluster_orbitals(&self, ctx: &Ctx, d: &Matrix<f64>) -> Matrix<f64> {
        let (l, n) = (self.sites, self.fragment);
        let mut gram = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let mut acc = 0.0;
                for e in n..l {
                    acc += d.get(e, a) * d.get(e, b);
                }
                gram.set(a, b, acc);
            }
        }
        let (squares, vectors) = eigh(ctx, &gram).expect("bath");
        let kept: Vec<usize> = (0..n).rev().filter(|&k| squares[k] > 1e-12).collect();
        let mut w = Matrix::zeros(l, n + kept.len());
        for a in 0..n {
            w.set(a, a, 1.0);
        }
        for (column, &k) in kept.iter().enumerate() {
            let sigma = squares[k].sqrt();
            for e in n..l {
                let mut acc = 0.0;
                for a in 0..n {
                    acc += d.get(e, a) * vectors.get(a, k);
                }
                w.set(e, n + column, acc / sigma);
            }
        }
        w
    }

    /// Build and solve the cluster of the determinant `d` (the ground state
    /// of `t + cell` on every cell).
    fn solve(&self, ctx: &Ctx, d: &Matrix<f64>, cell: &Matrix<f64>, bath: Bath) -> Solved {
        let (l, n) = (self.sites, self.fragment);
        let w = self.cluster_orbitals(ctx, d);
        let m = w.cols();
        let project = |x: &Matrix<f64>| {
            w.transpose()
                .matmul(&x.matmul(&w).expect("shape"))
                .expect("shape")
        };
        let t = self.hopping();
        let hopping = project(&t);
        let cluster_density = project(d);
        let mut trace = 0.0;
        for p in 0..m {
            trace += cluster_density.get(p, p);
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the trace of a projector on at most 32 orbitals"
        )]
        let pairs = trace.round() as usize;
        assert!((trace - trace.round()).abs() < 1e-8, "{trace}");

        let mut eri = vec![0.0; m * m * m * m];
        let mut one_body = match bath {
            Bath::NonInteracting | Bath::PotentialOnFragment => {
                for p in 0..n {
                    eri[((p * m + p) * m + p) * m + p] = self.u;
                }
                let outside = self.replicated(cell, bath == Bath::NonInteracting);
                project(&t.axpy(1.0, &outside).expect("shape"))
            }
            Bath::Interacting => {
                // The core determinant's Hartree level on every site, then
                // the uniform chemical potential U/2 below.
                let core = d
                    .axpy(
                        -1.0,
                        &w.matmul(&cluster_density)
                            .expect("shape")
                            .matmul(&w.transpose())
                            .expect("shape"),
                    )
                    .expect("shape");
                let mut dressed = t.clone();
                for i in 0..l {
                    dressed.set(i, i, self.u * core.get(i, i));
                }
                for p in 0..m {
                    for q in 0..m {
                        for r in 0..m {
                            for s in 0..m {
                                let mut acc = 0.0;
                                for i in 0..l {
                                    acc += w.get(i, p) * w.get(i, q) * w.get(i, r) * w.get(i, s);
                                }
                                eri[((p * m + q) * m + r) * m + s] = self.u * acc;
                            }
                        }
                    }
                }
                project(&dressed)
            }
        };
        // Particle–hole symmetric gauge. Non-interacting bath: fragment level
        // −U/2 against a bath at zero. Interacting bath: the chain's chemical
        // potential U/2 on every orbital, a constant at fixed electron number.
        let shifted = if bath == Bath::Interacting { m } else { n };
        for p in 0..shifted {
            one_body.set(p, p, one_body.get(p, p) - 0.5 * self.u);
        }
        let sector = Sector {
            alpha: pairs,
            beta: pairs,
        };
        let exact = casci::run(
            ctx,
            &ActiveHamiltonian {
                one_body: one_body.clone(),
                two_body: eri,
                core_energy: 0.0,
            },
            sector,
        )
        .expect("cluster");
        let density = casci::one_particle_density(ctx, m, sector, &exact).expect("density");
        let gamma = density.alpha.axpy(1.0, &density.beta).expect("shape");
        let double = (0..n)
            .map(|p| {
                let both = (1_u64 << (2 * p)) | (1_u64 << (2 * p + 1));
                exact
                    .determinants
                    .iter()
                    .zip(&exact.coefficients)
                    .filter(|(state, _)| *state & both == both)
                    .fold(0.0, |s, (_, c)| s + c * c)
            })
            .collect();
        Solved {
            gamma,
            double,
            hopping,
            one_body,
            orbitals: w,
        }
    }

    /// Fit the potential in `slots` to `solved`, from `start`.
    fn fit(
        &self,
        ctx: &Ctx,
        solved: &Solved,
        slots: &[(usize, usize)],
        start: &[f64],
        matching: Match,
    ) -> (Vec<f64>, f64) {
        let n = self.fragment;
        let span = match matching {
            Match::Cluster => solved.orbitals.cols(),
            Match::Fragment => n,
        };
        let residual = |values: &[f64]| -> Option<Vec<f64>> {
            let d = self.density(ctx, &cell_potential(n, slots, values))?;
            let projected = solved
                .orbitals
                .transpose()
                .matmul(&d.matmul(&solved.orbitals).expect("shape"))
                .expect("shape");
            let mut r = Vec::new();
            for a in 0..span {
                for b in a..span {
                    let weight = if a == b {
                        1.0
                    } else {
                        std::f64::consts::SQRT_2
                    };
                    r.push(weight * (projected.get(a, b) - 0.5 * solved.gamma.get(a, b)));
                }
            }
            Some(r)
        };
        let (values, cost) = least_squares(start, &residual);
        (values, cost.sqrt())
    }

    /// One-shot (`matching = None`) or self-consistent DMET from the
    /// potential `start` in `slots`; `None` when a potential on the way has
    /// no closed-shell determinant.
    fn try_run(
        &self,
        ctx: &Ctx,
        bath: Bath,
        matching: Option<Match>,
        slots: &[(usize, usize)],
        start: &[f64],
    ) -> Option<Outcome> {
        let n = self.fragment;
        let mut values = start.to_vec();
        let mut iterations = 0;
        loop {
            iterations += 1;
            let cell = cell_potential(n, slots, &values);
            let d = self.density(ctx, &cell)?;
            let solved = self.solve(ctx, &d, &cell, bath);
            let Some(matching) = matching else {
                return Some(Outcome {
                    solved,
                    potential: cell,
                    residual: f64::NAN,
                    iterations,
                    converged: true,
                });
            };
            let (mut fitted, residual) = self.fit(ctx, &solved, slots, &values, matching);
            // Traceless, as the library keeps it.
            let diagonal: Vec<usize> = (0..slots.len())
                .filter(|&k| slots[k].0 == slots[k].1)
                .collect();
            if diagonal.len() == n {
                let mean = diagonal.iter().fold(0.0, |s, &k| s + fitted[k]) / n as f64;
                for &k in &diagonal {
                    fitted[k] -= mean;
                }
            }
            let change = fitted
                .iter()
                .zip(&values)
                .fold(0.0_f64, |s, (a, b)| s.max((a - b).abs()));
            if change < 1e-7 || iterations == 400 {
                return Some(Outcome {
                    solved,
                    potential: cell,
                    residual,
                    iterations,
                    converged: change < 1e-7,
                });
            }
            values = fitted;
        }
    }

    /// [`Self::try_run`] where every determinant on the way is closed-shell.
    fn run(
        &self,
        ctx: &Ctx,
        bath: Bath,
        matching: Option<Match>,
        slots: &[(usize, usize)],
        start: &[f64],
    ) -> Outcome {
        self.try_run(ctx, bath, matching, slots, start)
            .expect("a closed-shell lattice determinant")
    }
}

impl Solved {
    fn fragment(&self) -> usize {
        self.double.len()
    }

    /// `Σ_{p∈F} γ_pp`.
    fn electrons(&self) -> f64 {
        (0..self.fragment()).fold(0.0, |s, p| s + self.gamma.get(p, p))
    }

    fn interaction(&self, u: f64) -> f64 {
        u * self.double.iter().fold(0.0, |s, d| s + d)
    }

    /// `Σ_{p∈F} Σ_{q∈rows} x_pq γ_pq` with `q` over the fragment (`inside`)
    /// or the bath.
    fn contraction(&self, x: &Matrix<f64>, inside: bool) -> f64 {
        let n = self.fragment();
        let range = if inside { 0..n } else { n..self.gamma.cols() };
        let mut acc = 0.0;
        for p in 0..n {
            for q in range.clone() {
                acc += x.get(p, q) * self.gamma.get(p, q);
            }
        }
        acc
    }

    /// The democratic energy per site: the bare hopping with one index on
    /// the fragment, and the fragment's interaction. This is what the
    /// library reports.
    fn democratic(&self, u: f64) -> f64 {
        (self.contraction(&self.hopping, true)
            + self.contraction(&self.hopping, false)
            + self.interaction(u))
            / self.fragment() as f64
    }

    /// Eq. (6) of the paper read literally: `v⟨a†b + b†a⟩`, both orders of
    /// the fragment–bath hopping.
    fn both_orders(&self, u: f64) -> f64 {
        (self.contraction(&self.hopping, true)
            + 2.0 * self.contraction(&self.hopping, false)
            + self.interaction(u))
            / self.fragment() as f64
    }

    /// The solver's own one-body term in place of the bare hopping: whatever
    /// potential sits on the fragment enters the energy. `gauge` is added
    /// back to the fragment's diagonal first (the `U/2` of this
    /// implementation's gauge), so that only a correlation potential is left
    /// to make a difference.
    fn with_potential(&self, u: f64, gauge: f64) -> f64 {
        (self.contraction(&self.one_body, true)
            + gauge * self.electrons()
            + self.contraction(&self.one_body, false)
            + self.interaction(u))
            / self.fragment() as f64
    }
}

fn relative(value: f64, exact: f64) -> f64 {
    100.0 * (value - exact) / exact.abs()
}

/// Section 0: the second implementation where it must be exact: four sites closed
/// antiperiodically, cut in two, make a cluster that is the whole ring, so
/// the interacting bath has to return the ring's own ground-state energy.
fn sanity(ctx: &Ctx) {
    println!(
        "\n== 0. Second implementation, interacting bath, cluster = whole ring (4 sites, antiperiodic) =="
    );
    for u in [1.0, 4.0, 8.0] {
        let chain = Chain {
            sites: 4,
            antiperiodic: true,
            u,
            fragment: 2,
        };
        let out = chain.run(ctx, Bath::Interacting, None, &all_slots(2), &[0.0; 3]);
        let mut two_body = vec![0.0; 256];
        for p in 0..4 {
            two_body[((p * 4 + p) * 4 + p) * 4 + p] = u;
        }
        let exact = casci::run(
            ctx,
            &ActiveHamiltonian {
                one_body: chain.hopping(),
                two_body,
                core_energy: 0.0,
            },
            Sector { alpha: 2, beta: 2 },
        )
        .expect("ring")
        .active_energy
            / 4.0;
        println!(
            "U = {u}: embedded {:.10}, exact diagonalisation {exact:.10}, difference {:+.1e}",
            out.solved.democratic(u),
            out.solved.democratic(u) - exact
        );
    }
}

/// Section 1: the library on the paper's lattice against the paper's figures.
fn published(ctx: &Ctx) {
    println!(
        "\n== 1. Library on 480 sites, antiperiodic, against arXiv:1204.5783v2 Figs. 1(a), 2 =="
    );
    println!(
        "U  sites  E(paper)   E(library)  diff       d(paper)  d(library) diff      rel.err vs BA"
    );
    for (u, fragment, energy, double) in PUBLISHED {
        let exact = bethe_ansatz(u);
        let paper = energy.map_or("   --    ".to_owned(), |e| format!("{e:.6}"));
        if fragment == 4 {
            println!(
                "{u:<2} {fragment:<6} {paper:<10} (4900 determinants: above the ceiling)  {double:<9.6}                      {}",
                energy.map_or(String::new(), |e| format!(
                    "{:+.2} % (paper)",
                    relative(e, exact)
                ))
            );
            continue;
        }
        let result = library(ctx, &ring(480, fragment, true, u), Settings::default());
        println!(
            "{u:<2} {fragment:<6} {paper:<10} {:<11.6} {:<10} {double:<9.6} {:<10.6} {:<+9.1e} {:+.2} %",
            result.energy_per_orbital,
            energy.map_or(String::new(), |e| format!(
                "{:+.1e}",
                result.energy_per_orbital - e
            )),
            result.double_occupancy[0],
            result.double_occupancy[0] - double,
            relative(result.energy_per_orbital, exact)
        );
    }
}

/// Section 2: the second implementation against the library, and the energy
/// formulas (hypotheses a and f).
fn formulas(ctx: &Ctx) {
    println!("\n== 2. Second implementation vs library; energy formulas (102 sites, periodic) ==");
    println!(
        "U  sites  library      second       diff      both-orders  with-potential  Bethe ansatz  N_frag"
    );
    for u in [0.0, 1.0, 2.0, 4.0, 8.0] {
        for fragment in [1, 2] {
            let chain = Chain {
                sites: 102,
                antiperiodic: false,
                u,
                fragment,
            };
            let slots = all_slots(fragment);
            let start = vec![0.0; slots.len()];
            let own = chain.run(
                ctx,
                Bath::NonInteracting,
                Some(Match::Cluster),
                &slots,
                &start,
            );
            let reference = library(ctx, &ring(102, fragment, false, u), Settings::default());
            let exact = if u == 0.0 {
                -4.0 / (102.0 * (std::f64::consts::PI / 102.0).sin())
            } else {
                bethe_ansatz(u)
            };
            println!(
                "{u:<2} {fragment:<6} {:<12.8} {:<12.8} {:<+9.1e} {:<12.6} {:<15.6} {exact:<13.8} {:.9}",
                reference.energy_per_orbital,
                own.solved.democratic(u),
                own.solved.democratic(u) - reference.energy_per_orbital,
                own.solved.both_orders(u),
                own.solved.with_potential(u, 0.5 * u),
                own.solved.electrons()
            );
        }
    }
}

/// Section 3: the Hamiltonian the solver sees (hypothesis b).
fn hamiltonians(ctx: &Ctx) {
    println!("\n== 3. Cluster Hamiltonian variants, two-site fragments, 50 sites periodic ==");
    println!(
        "U  variant                                        E/site      rel.err   E(with u)   u01       residual  it  N_frag"
    );
    for u in [1.0, 2.0, 4.0, 8.0] {
        let chain = Chain {
            sites: 50,
            antiperiodic: false,
            u,
            fragment: 2,
        };
        let exact = bethe_ansatz(u);
        let slots = all_slots(2);
        let start = [0.0; 3];
        for (name, bath, matching) in [
            (
                "non-interacting bath, cluster fit (paper)",
                Bath::NonInteracting,
                Some(Match::Cluster),
            ),
            (
                "  same, u kept on the fragment",
                Bath::PotentialOnFragment,
                Some(Match::Cluster),
            ),
            (
                "non-interacting bath, one-shot (u = 0)",
                Bath::NonInteracting,
                None,
            ),
            (
                "interacting bath, one-shot (u = 0)",
                Bath::Interacting,
                None,
            ),
            (
                "interacting bath, fragment fit",
                Bath::Interacting,
                Some(Match::Fragment),
            ),
            (
                "interacting bath, cluster fit",
                Bath::Interacting,
                Some(Match::Cluster),
            ),
        ] {
            let out = chain.run(ctx, bath, matching, &slots, &start);
            let energy = out.solved.democratic(u);
            println!(
                "{u:<2} {name:<46} {energy:<11.6} {:<+8.2}% {:<11.6} {:<+9.5} {:<9.4} {:<3} {:.8}{}",
                relative(energy, exact),
                out.solved.with_potential(u, 0.5 * u),
                out.potential.get(0, 1),
                out.residual,
                out.iterations,
                out.solved.electrons(),
                if out.converged { "" } else { "  NOT CONVERGED" }
            );
        }
    }
}

/// Section 4, the fit (hypothesis c): what is matched, where the loop
/// starts, and whether the residual left over is a minimum.
fn fits(ctx: &Ctx) {
    println!("\n== 4. The fit, two-site fragments, non-interacting bath, 50 sites periodic ==");
    for u in [4.0, 8.0] {
        let chain = Chain {
            sites: 50,
            antiperiodic: false,
            u,
            fragment: 2,
        };
        starts(ctx, &chain);
        landscape(ctx, &chain);
    }
    continuation(ctx);
}

/// The self-consistency from several starting potentials.
fn starts(ctx: &Ctx, chain: &Chain) {
    let bond = [(0, 1)];
    let u = chain.u;
    let exact = bethe_ansatz(u);
    println!("U = {u}: starts of the self-consistency (bond parameter only)");
    for start in [-2.0, -1.0, -0.3, 0.0, 0.3, 1.0, 1.5, 2.5] {
        for matching in [Match::Cluster, Match::Fragment] {
            let Some(out) =
                chain.try_run(ctx, Bath::NonInteracting, Some(matching), &bond, &[start])
            else {
                println!(
                    "   start u01 = {start:<+5} {matching:<8?} -> a determinant on the way is not closed-shell"
                );
                continue;
            };
            println!(
                "   start u01 = {start:<+5} {matching:<8?} -> u01 = {:<+10.6} E = {:<10.6} ({:+.2} %) residual {:.4} in {} iterations{}",
                out.potential.get(0, 1),
                out.solved.democratic(u),
                relative(out.solved.democratic(u), exact),
                out.residual,
                out.iterations,
                if out.converged { "" } else { "  NOT CONVERGED" }
            );
        }
    }
    // All three parameters, started from a staggered (charge-density)
    // pattern and a bond.
    let slots = all_slots(2);
    let out = chain.run(
        ctx,
        Bath::NonInteracting,
        Some(Match::Cluster),
        &slots,
        &[0.3, 0.2, -0.3],
    );
    println!(
        "   start u = [[0.3, 0.2], [0.2, -0.3]], cluster fit -> u00 = {:+.6}, u01 = {:+.6}, u11 = {:+.6}, E = {:.6}, N_frag = {:.8}, {} iterations{}",
        out.potential.get(0, 0),
        out.potential.get(0, 1),
        out.potential.get(1, 1),
        out.solved.democratic(u),
        out.solved.electrons(),
        out.iterations,
        if out.converged { "" } else { "  NOT CONVERGED" }
    );
}

/// The landscape of the cluster fit at the fixed point: its cost on a grid of
/// the bond parameter, the cluster and its density held fixed.
fn landscape(ctx: &Ctx, chain: &Chain) {
    let bond = [(0, 1)];
    let fixed = chain.run(
        ctx,
        Bath::NonInteracting,
        Some(Match::Cluster),
        &bond,
        &[0.0],
    );
    let mut best = (f64::INFINITY, 0.0);
    let mut minima = 0;
    let mut previous = [f64::INFINITY; 2];
    for step in -300_i32..=300 {
        let trial = 0.01 * f64::from(step);
        let mut cost = f64::INFINITY;
        if let Some(d) = chain.density(ctx, &cell_potential(2, &bond, &[trial])) {
            let w = &fixed.solved.orbitals;
            let projected = w
                .transpose()
                .matmul(&d.matmul(w).expect("shape"))
                .expect("shape");
            cost = 0.0;
            for a in 0..w.cols() {
                for b in 0..w.cols() {
                    let r = projected.get(a, b) - 0.5 * fixed.solved.gamma.get(a, b);
                    cost += r * r;
                }
            }
        }
        if cost < best.0 {
            best = (cost, trial);
        }
        if previous[1] < previous[0] && previous[1] < cost {
            minima += 1;
        }
        previous = [previous[1], cost];
    }
    println!(
        "   grid of u01 in [-3, 3] at the fixed point's cluster: {minima} interior minimum(a), lowest residual {:.4} at u01 = {:+.2}; the loop's own: {:.4} at {:+.4}",
        best.0.sqrt(),
        best.1,
        fixed.residual,
        fixed.potential.get(0, 1)
    );
}

/// The fixed point followed in `U`, each start the previous fixed point,
/// beside the one reached from zero.
fn continuation(ctx: &Ctx) {
    let bond = [(0, 1)];
    println!(
        "continuation in U (bond parameter, cluster fit), each start the previous fixed point:"
    );
    let mut start = 0.0;
    for step in 1..=16 {
        let u = 0.5 * f64::from(step);
        let chain = Chain {
            sites: 50,
            antiperiodic: false,
            u,
            fragment: 2,
        };
        let out = chain.run(
            ctx,
            Bath::NonInteracting,
            Some(Match::Cluster),
            &bond,
            &[start],
        );
        let fresh = chain.run(
            ctx,
            Bath::NonInteracting,
            Some(Match::Cluster),
            &bond,
            &[0.0],
        );
        start = out.potential.get(0, 1);
        if step % 2 == 0 {
            println!(
                "   U = {u:<4} continued: u01 = {:+.6}, E = {:.6}; from zero: u01 = {:+.6}, E = {:.6}",
                start,
                out.solved.democratic(u),
                fresh.potential.get(0, 1),
                fresh.solved.democratic(u)
            );
        }
    }
}

/// Section 5: size and boundary (hypothesis d), from the library.
fn sizes(ctx: &Ctx) {
    println!("\n== 5. Lattice size and boundary (library), energy per site ==");
    println!("U  sites  boundary      1-site        2-site");
    for u in [1.0, 4.0, 8.0] {
        for (sites, antiperiodic) in [
            (30, false),
            (50, false),
            (102, false),
            (202, false),
            (482, false),
            (48, true),
            (100, true),
            (200, true),
            (480, true),
        ] {
            let one = library(ctx, &ring(sites, 1, antiperiodic, u), Settings::default());
            let two = library(ctx, &ring(sites, 2, antiperiodic, u), Settings::default());
            println!(
                "{u:<2} {sites:<6} {:<13} {:<13.8} {:<13.8}",
                if antiperiodic {
                    "antiperiodic"
                } else {
                    "periodic"
                },
                one.energy_per_orbital,
                two.energy_per_orbital
            );
        }
    }
}

/// Section 6: the final table, from the library.
fn table(ctx: &Ctx) {
    println!(
        "\n== 6. Library, 102 sites periodic: energy per site and relative error to the Bethe ansatz =="
    );
    println!("U  sites  variant            E/site       rel.err    residual  iterations  d");
    for u in [1.0, 2.0, 4.0, 8.0] {
        let exact = bethe_ansatz(u);
        println!("{u:<2} Bethe ansatz             {exact:.8}");
        for fragment in [1, 2, 3] {
            for (name, settings) in [
                ("cluster fit", Settings::default()),
                (
                    "fragment fit",
                    Settings {
                        fit: Fit::Fragment,
                        ..Settings::default()
                    },
                ),
                (
                    "one-shot",
                    Settings {
                        self_consistent: false,
                        ..Settings::default()
                    },
                ),
            ] {
                let settings = Settings {
                    max_iterations: 300,
                    ..settings
                };
                match periodic_dmet::run(ctx, &ring(102, fragment, false, u), settings) {
                    Ok(result) => println!(
                        "{u:<2} {fragment:<6} {name:<18} {:<12.8} {:<+9.3}% {:<9.4} {:<11} {:.6}{}",
                        result.energy_per_orbital,
                        relative(result.energy_per_orbital, exact),
                        result.errors[0].value.unwrap_or(f64::NAN),
                        result.history.len(),
                        result.double_occupancy.iter().fold(0.0, |s, d| s + d) / fragment as f64,
                        if result.converged {
                            ""
                        } else {
                            "  NOT CONVERGED"
                        }
                    ),
                    Err(error) => println!("{u:<2} {fragment:<6} {name:<18} refused: {error}"),
                }
            }
        }
    }
}

fn main() {
    let ctx = Ctx::new();
    let sections: Vec<String> = std::env::args().skip(1).collect();
    let wanted = |name: &str| sections.is_empty() || sections.iter().any(|s| s == name);
    if wanted("sanity") {
        sanity(&ctx);
    }
    if wanted("published") {
        published(&ctx);
    }
    if wanted("formulas") {
        formulas(&ctx);
    }
    if wanted("hamiltonians") {
        hamiltonians(&ctx);
    }
    if wanted("fits") {
        fits(&ctx);
    }
    if wanted("sizes") {
        sizes(&ctx);
    }
    if wanted("table") {
        table(&ctx);
    }
}
