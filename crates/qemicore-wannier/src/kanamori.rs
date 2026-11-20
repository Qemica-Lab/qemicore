//! Exact diagonalisation of a multi-orbital Hubbard–Kanamori cluster in one
//! sector of fixed `(N↑, N↓)`: the model solver for a downfolded model with
//! several orbitals per site, `U`, `U′` and `J`.
//!
//! # The model
//!
//! `sites` sites of `orbitals` orbitals each; orbital `a` of site `s` is the
//! global orbital `p = s·orbitals + a`. The Hamiltonian is
//!
//! ```text
//! H = Σ_{pσ} ε_p n_pσ − Σ_{bonds (p,q)} t_pq Σ_σ (c†_pσ c_qσ + c†_qσ c_pσ)
//!   + Σ_sites [ U Σ_a n_a↑ n_a↓ + U′ Σ_{a≠b} n_a↑ n_b↓ + (U′ − J) Σ_{a<b,σ} n_aσ n_bσ
//!             − J Σ_{a≠b} c†_a↑ c_a↓ c†_b↓ c_b↑ + J Σ_{a≠b} c†_a↑ c†_a↓ c_b↓ c_b↑ ]
//! ```
//!
//! — the interaction of Kanamori (1963) in the form reviewed by Georges,
//! de' Medici and Mravlje (2013), with the same `J` in front of the
//! Ising, spin-flip and pair-hopping terms (true for real orbitals). A bond
//! may join two orbitals of one site (a hybridisation) or of two sites.
//!
//! **Which form.** [`Form::Full`] keeps the spin-flip and pair-hopping terms:
//! the full Kanamori interaction, which is invariant under spin rotations for
//! any `U`, `U′`, `J`, and in addition under orbital rotations when
//! `U′ = U − 2J`. [`Form::DensityDensity`] drops those two terms, as
//! density-density impurity solvers do; it breaks spin-rotation invariance
//! (the `S_z = 0` member of a triplet is no longer degenerate with the others).
//!
//! **`U′ = U − 2J` is not imposed.** `U`, `U′` and `J` are three independent
//! inputs, because a downfold reports three numbers and their errors
//! separately; [`rotationally_invariant_u_prime`] gives the conventional value
//! for a caller who wants it.
//!
//! # What is computed
//!
//! As [`crate::ed`]: the lowest eigenvalue of `H` in the sector by the shared
//! fully reorthogonalised Lanczos engine (`fock.rs`, with the inter-orbital
//! terms added to its sector), every further state within
//! [`crate::ed::DEGENERACY_TOLERANCE`] times the energy scale by deflation,
//! and equal-weight manifold averages of:
//!
//! - the spin-summed one-body density matrix `ρ_pq = Σ_σ ⟨c†_pσ c_qσ⟩`, and
//!   the one-body energy `Σ_pq K_pq ρ_pq`;
//! - the Hellmann–Feynman derivatives `∂E/∂U = ⟨Σ n_a↑ n_a↓⟩`,
//!   `∂E/∂U′` and `∂E/∂J` (the expectation values of the operators that
//!   multiply them in `H`), and, through [`Exact::hopping_derivative`],
//!   `∂E/∂t` for any group of bonds, `−2 Σ_b ρ_{p_b q_b}`. `H` is linear in
//!   its parameters, so `E = Σ K ρ + U ∂_U E + U′ ∂_U′ E + J ∂_J E` exactly — an
//!   identity the tests hold;
//! - `⟨S²⟩ = ‖S⁺ψ‖² + S_z² + S_z`, by the ladder operators;
//! - the Lanczos residual, which bounds the distance of the energy from an
//!   eigenvalue of `H`.
//!
//! With one orbital per site there is no inter-orbital term and the sector is
//! built exactly as [`crate::ed::run`] builds it, so the energy is the same
//! to the bit.
//!
//! # Ceilings
//!
//! At most [`crate::ed::MAX_DIMENSION`] states in the sector and sixteen
//! orbitals in all (`sites × orbitals`); the Krylov storage is admitted
//! against the context's memory budget. A single site of four orbitals is
//! `C(4, N↑)·C(4, N↓) ≤ 36` states; two such sites at half filling are 4900.
//! Both ceilings are refused, never truncated.

use qemicore_common::{Result, ctx::Ctx};
use serde::{Deserialize, Serialize};

use crate::{
    ed::{self, Cost, DEGENERACY_TOLERANCE, MAX_DEGENERACY, MAX_DIMENSION},
    fock::{self, Multiorbital, Operator, Sector, Work},
    hubbard::{Bond, Cluster, Filling},
    linear::{invalid, unsupported},
};

/// Which interaction terms are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Form {
    /// The full Kanamori interaction: density–density, spin-flip and
    /// pair-hopping terms.
    Full,
    /// Density–density terms only (`U`, `U′`, `U′ − J`).
    DensityDensity,
}

/// A multi-orbital Hubbard–Kanamori cluster. Energies in one unit, whatever
/// the caller gives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// Number of sites.
    pub sites: usize,
    /// Orbitals per site.
    pub orbitals: usize,
    /// On-site energies `ε_p`, one per global orbital (`sites × orbitals`).
    pub levels: Vec<f64>,
    /// Hopping bonds between global orbitals `i < j`; the matrix element is
    /// `−t`. Each pair at most once.
    pub bonds: Vec<Bond>,
    /// Intra-orbital interaction `U`.
    pub u: f64,
    /// Inter-orbital interaction `U′`.
    pub u_prime: f64,
    /// Hund's exchange `J`.
    pub j: f64,
    /// Which terms are kept.
    pub form: Form,
}

/// The conventional `U′ = U − 2J` of a rotationally invariant interaction
/// among degenerate orbitals: offered, never imposed.
#[must_use]
pub fn rotationally_invariant_u_prime(u: f64, j: f64) -> f64 {
    u - 2.0 * j
}

impl Model {
    /// The one-orbital model of a Hubbard cluster: zero levels, the
    /// cluster's bonds and `U`, no `U′` or `J`.
    #[must_use]
    pub fn from_cluster(cluster: &Cluster) -> Self {
        Self {
            sites: cluster.sites,
            orbitals: 1,
            levels: vec![0.0; cluster.sites],
            bonds: cluster.bonds.clone(),
            u: cluster.u,
            u_prime: 0.0,
            j: 0.0,
            form: Form::Full,
        }
    }

    /// Orbitals in all, `sites × orbitals`.
    #[must_use]
    pub fn total_orbitals(&self) -> usize {
        self.sites.saturating_mul(self.orbitals)
    }

    /// Check the model.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no sites or orbitals,
    /// levels of the wrong length, a bond outside the orbitals, a self-bond or
    /// a duplicated pair, or a nonfinite number;
    /// [`qemicore_common::QError::Unsupported`] for more than sixteen orbitals
    /// in all.
    pub fn validate(&self) -> Result<()> {
        if self.sites == 0 || self.orbitals == 0 {
            return Err(invalid(
                "kanamori.sites",
                "a model needs at least one site and one orbital per site",
            ));
        }
        let n = self.total_orbitals();
        if n > fock::MAX_ORBITALS {
            return Err(unsupported(
                format!(
                    "exact diagonalisation of {} sites of {} orbitals: {n} orbitals",
                    self.sites, self.orbitals
                ),
                "the Fock engine holds at most 16 orbitals in all",
            ));
        }
        if self.levels.len() != n {
            return Err(invalid(
                "kanamori.levels",
                format!("{} levels for {n} orbitals", self.levels.len()),
            ));
        }
        if [self.u, self.u_prime, self.j]
            .iter()
            .chain(&self.levels)
            .any(|x| !x.is_finite())
        {
            return Err(invalid(
                "kanamori.parameters",
                "U, U′, J and the levels must be finite",
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for b in &self.bonds {
            if b.i >= b.j || b.j >= n {
                return Err(invalid(
                    "kanamori.bonds",
                    format!(
                        "bond ({}, {}) must join two distinct orbitals below {n} with i < j",
                        b.i, b.j
                    ),
                ));
            }
            if !b.t.is_finite() {
                return Err(invalid(
                    "kanamori.bonds",
                    "hopping amplitudes must be finite",
                ));
            }
            if !seen.insert((b.i, b.j)) {
                return Err(invalid(
                    "kanamori.bonds",
                    format!("bond ({}, {}) is listed twice", b.i, b.j),
                ));
            }
        }
        Ok(())
    }

    /// The one-body matrix `K = diag(ε) − Σ_bonds t`, row-major.
    #[must_use]
    pub fn one_body(&self) -> Vec<f64> {
        let n = self.total_orbitals();
        let mut k = vec![0.0; n * n];
        for (p, e) in self.levels.iter().enumerate() {
            k[p * n + p] = *e;
        }
        for b in &self.bonds {
            k[b.i * n + b.j] = -b.t;
            k[b.j * n + b.i] = -b.t;
        }
        k
    }

    /// The largest of `1` and every `|ε|`, `|t|`, `|U|`, `|U′|`, `|J|`.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.levels
            .iter()
            .chain(self.bonds.iter().map(|b| &b.t))
            .chain([&self.u, &self.u_prime, &self.j])
            .fold(1.0_f64, |m, x| m.max(x.abs()))
    }

    fn operator(&self, one_body: Vec<f64>, u: f64) -> Operator {
        Operator {
            orbitals: self.total_orbitals(),
            one_body,
            hubbard: vec![u; self.total_orbitals()],
        }
    }

    fn multiorbital(&self, u_prime: f64, j: f64) -> Option<Multiorbital> {
        (self.orbitals > 1).then_some(Multiorbital {
            per_site: self.orbitals,
            u_prime,
            j,
            exchange_terms: self.form == Form::Full,
        })
    }
}

/// The exact ground state of a sector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exact {
    /// The sector.
    pub filling: Filling,
    /// Lowest eigenvalue of `H` in the sector.
    pub energy: f64,
    /// Number of states in the ground manifold.
    pub degeneracy: usize,
    /// Largest Lanczos residual norm over the manifold, in energy units.
    pub residual: f64,
    /// `Σ_pq K_pq ρ_pq`, the one-body energy (levels and hoppings).
    pub one_body: f64,
    /// Spin-summed `ρ_pq = Σ_σ ⟨c†_pσ c_qσ⟩`, row-major, manifold-averaged.
    pub density_matrix: Vec<f64>,
    /// `∂E/∂U = ⟨Σ_p n_p↑ n_p↓⟩`, the whole cluster.
    pub intra: f64,
    /// `∂E/∂U′ = ⟨Σ_sites [Σ_{a≠b} n_a↑ n_b↓ + Σ_{a<b,σ} n_aσ n_bσ]⟩`.
    pub inter: f64,
    /// `∂E/∂J = ⟨Σ_sites [−Σ_{a<b,σ} n_aσ n_bσ − spin flip + pair hopping]⟩`
    /// (spin flip and pair hopping only in [`Form::Full`]).
    pub exchange: f64,
    /// `⟨S²⟩` averaged over the manifold.
    pub spin_squared: f64,
    /// What it cost.
    pub cost: Cost,
}

impl Exact {
    /// `∂E/∂h` when every bond in `bonds` (indices into `model.bonds`) moves
    /// by the common shift `h`: `−2 Σ_b ρ_{i_b j_b}`, by Hellmann–Feynman.
    /// An index outside the model's bonds contributes nothing.
    #[must_use]
    pub fn hopping_derivative(&self, model: &Model, bonds: &[usize]) -> f64 {
        let n = model.total_orbitals();
        bonds
            .iter()
            .filter_map(|&b| model.bonds.get(b))
            .fold(0.0, |s, b| s - 2.0 * self.density_matrix[b.i * n + b.j])
    }
}

/// Dimension of the sector `(N↑, N↓)` on `orbitals` orbitals.
#[must_use]
pub fn dimension(orbitals: usize, filling: Filling) -> u128 {
    ed::dimension(orbitals, filling)
}

/// `Σ_p c†_p↑ c_p↓ |ψ⟩` (`S⁺ψ`) squared norm, for `ψ` in `sector`.
fn raised_norm(op: &Operator, sector: &Sector, psi: &[f64]) -> f64 {
    let (up, down) = (sector.up_count, sector.down_count);
    if down == 0 || up == op.orbitals {
        return 0.0;
    }
    let middle = Sector::new(op, up, down - 1);
    let target = Sector::new(op, up + 1, down - 1);
    let mut raised = vec![0.0; target.dimension()];
    for p in 0..op.orbitals {
        let lowered = sector.ladder(psi, p, false, false, &middle);
        let step = middle.ladder(&lowered, p, true, true, &target);
        for (r, s) in raised.iter_mut().zip(&step) {
            *r += s;
        }
    }
    raised.iter().fold(0.0, |s, x| s + x * x)
}

/// `Σ_σ ⟨ψ|c†_pσ c_qσ|ψ⟩`, row-major, added into `rho`.
fn add_density_matrix(op: &Operator, sector: &Sector, psi: &[f64], rho: &mut [f64]) {
    let n = op.orbitals;
    for up in [true, false] {
        let count = if up {
            sector.up_count
        } else {
            sector.down_count
        };
        if count == 0 {
            continue;
        }
        let middle = if up {
            Sector::new(op, sector.up_count - 1, sector.down_count)
        } else {
            Sector::new(op, sector.up_count, sector.down_count - 1)
        };
        for q in 0..n {
            let removed = sector.ladder(psi, q, up, false, &middle);
            if removed.iter().all(|x| *x == 0.0) {
                continue;
            }
            for p in 0..n {
                let back = middle.ladder(&removed, p, up, true, sector);
                rho[p * n + q] += back.iter().zip(psi).fold(0.0, |s, (a, b)| s + a * b);
            }
        }
    }
}

/// The exact ground state of `model` in the sector `filling`.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed model or a
/// filling that does not fit; [`qemicore_common::QError::Unsupported`] above
/// [`MAX_DIMENSION`] states or sixteen orbitals;
/// [`qemicore_common::QError::MemoryExceeded`] when the Krylov storage does
/// not fit the budget; [`qemicore_common::QError::Numeric`] when Lanczos does
/// not converge or the manifold exceeds [`MAX_DEGENERACY`];
/// [`qemicore_common::QError::Cancelled`].
pub fn run(ctx: &Ctx, model: &Model, filling: Filling) -> Result<Exact> {
    model.validate()?;
    let n = model.total_orbitals();
    if filling.up > n || filling.down > n {
        return Err(invalid(
            "kanamori.filling",
            format!(
                "({}, {}) electrons do not fit in {n} orbitals",
                filling.up, filling.down
            ),
        ));
    }
    let dim = dimension(n, filling);
    if dim > MAX_DIMENSION as u128 {
        return Err(unsupported(
            format!(
                "exact diagonalisation of {n} orbitals in sector ({}, {}): {dim} states",
                filling.up, filling.down
            ),
            "the ceiling is 250000 states",
        ));
    }
    let op = model.operator(model.one_body(), model.u);
    fock::check(&op)?;
    let sector = Sector::with_multiorbital(
        &op,
        filling.up,
        filling.down,
        model.multiorbital(model.u_prime, model.j),
    );
    // With one orbital per site the scale is the one `ed::run` uses, so the
    // two runs are the same computation.
    let scale = if model.orbitals == 1 {
        op.scale()
    } else {
        model.scale()
    };
    let mut work = Work::default();
    let (energy, manifold) = fock::ground_manifold_of(
        ctx,
        vec![sector],
        scale,
        DEGENERACY_TOLERANCE * scale,
        MAX_DEGENERACY,
        &mut work,
    )?;

    // The operators multiplying each parameter, applied in the same sector.
    let zero = vec![0.0; n * n];
    let intra_op = model.operator(zero.clone(), 1.0);
    let plain = model.operator(zero, 0.0);
    let intra_sector = Sector::new(&intra_op, filling.up, filling.down);
    let parts = [model.multiorbital(1.0, 0.0), model.multiorbital(0.0, 1.0)]
        .map(|m| m.map(|m| Sector::with_multiorbital(&plain, filling.up, filling.down, Some(m))));

    let mut rho = vec![0.0; n * n];
    let (mut intra, mut inter, mut exchange, mut spin) = (0.0, 0.0, 0.0, 0.0);
    let mut residual = 0.0_f64;
    let mut count = 0_u32;
    let mut nonzeros = 0;
    let sz = 0.5 * (filling.up as f64 - filling.down as f64);
    for (sector, states) in &manifold {
        nonzeros = sector.nonzeros();
        for state in states {
            ctx.check_cancelled()?;
            residual = residual.max(state.residual);
            add_density_matrix(&op, sector, &state.vector, &mut rho);
            intra += intra_sector.expectation(&state.vector);
            if let [Some(a), Some(b)] = &parts {
                inter += a.expectation(&state.vector);
                exchange += b.expectation(&state.vector);
            }
            spin += raised_norm(&op, sector, &state.vector) + sz * sz + sz;
            count += 1;
        }
    }
    let weight = 1.0 / f64::from(count.max(1));
    for r in &mut rho {
        *r *= weight;
    }
    let one_body = op
        .one_body
        .iter()
        .zip(&rho)
        .fold(0.0, |s, (k, r)| s + k * r);
    Ok(Exact {
        filling,
        energy,
        degeneracy: count as usize,
        residual,
        one_body,
        density_matrix: rho,
        intra: intra * weight,
        inter: inter * weight,
        exchange: exchange * weight,
        spin_squared: spin * weight,
        cost: Cost {
            dimension: u64::try_from(dim).unwrap_or(u64::MAX),
            nonzeros: nonzeros as u64,
            matvecs: work.matvecs,
            runs: work.runs,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(orbitals: usize, u: f64, u_prime: f64, j: f64, form: Form) -> Model {
        Model {
            sites: 1,
            orbitals,
            levels: vec![0.0; orbitals],
            bonds: Vec::new(),
            u,
            u_prime,
            j,
            form,
        }
    }

    #[test]
    fn two_electrons_in_two_orbitals_have_the_textbook_multiplets() {
        // Atomic limit, general U, U′, J: triplet U′ − J (three states),
        // singlets U′ + J, U − J and U + J.
        let (u, up, j) = (3.0, 1.7, 0.4);
        let m = atom(2, u, up, j, Form::Full);
        let ctx = Ctx::new();
        // (2, 0): only the triplet's S_z = 1 member.
        let a = run(&ctx, &m, Filling { up: 2, down: 0 }).unwrap();
        assert!((a.energy - (up - j)).abs() < 1e-12);
        assert!((a.spin_squared - 2.0).abs() < 1e-12);
        // (1, 1): the S_z = 0 triplet member is the lowest, a triplet.
        let b = run(&ctx, &m, Filling { up: 1, down: 1 }).unwrap();
        assert!((b.energy - (up - j)).abs() < 1e-12);
        assert_eq!(b.degeneracy, 1);
        assert!((b.spin_squared - 2.0).abs() < 1e-12);
        // Hellmann–Feynman of the triplet: ∂E/∂U′ = 1, ∂E/∂J = −1, ∂E/∂U = 0.
        assert!((b.inter - 1.0).abs() < 1e-12);
        assert!((b.exchange + 1.0).abs() < 1e-12);
        assert!(b.intra.abs() < 1e-12);
    }

    #[test]
    fn one_orbital_per_site_is_the_one_band_solver_to_the_bit() {
        let c = Cluster::chain(4, 1.0, 3.0, crate::hubbard::Boundary::Open).unwrap();
        let f = Filling { up: 2, down: 2 };
        let one = ed::run(&Ctx::new(), &c, f).unwrap();
        let multi = run(&Ctx::new(), &Model::from_cluster(&c), f).unwrap();
        assert_eq!(one.energy.to_bits(), multi.energy.to_bits());
        assert_eq!(one.cost.matvecs, multi.cost.matvecs);
        assert!((multi.intra / 4.0 - one.double_occupancy).abs() < 1e-12);
    }
}
