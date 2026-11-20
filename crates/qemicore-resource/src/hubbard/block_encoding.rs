//! The Hubbard-model LCU block encoding that [`super::qubitization`] costs,
//! **constructed** as a circuit for tiny instances, with its normalisation
//! and gate counts set beside the cost model's.
//!
//! # The encoding
//!
//! The Hamiltonian of [`super`] on a bond graph of `S` sites and `B` bonds,
//!
//! ```text
//! H = −t Σ_{(i,j),σ} (a†_iσ a_jσ + a†_jσ a_iσ) + u Σ_i n_i↑ n_i↓,
//! ```
//!
//! is mapped to qubits by Jordan–Wigner with spin orbital `(i, σ)` on qubit
//! `σS + i` (every spin-up orbital before every spin-down one) and written
//! term by term as Babbush *et al.* (2018) write it for Eq. (60):
//!
//! ```text
//! −t (a†_p a_q + a†_q a_p) = −(t/2) (X_p Z…Z X_q + Y_p Z…Z Y_q)      (p < q)
//! u n_p n_r                = (u/4) (1 − Z_p − Z_r + Z_p Z_r)
//! ```
//!
//! so `λ = Σ |α_l| = 2Bt + Su` — two strings at `t/2` per bond and spin, four
//! at `u/4` per site, the identity included. On the periodic `L × L` lattice
//! of the cost model (`B = 2L² = N`, `S = N/2`) that is Eq. (60),
//! `λ = 2Nt + Nu/2`, and the tests require the constructed `λ` of the
//! `4 × 4` torus to equal [`super::qubitization::HubbardQubitization::lambda`].
//! The `S` identity terms are merged into one, which leaves `λ` unchanged.
//!
//! The circuit is `PREPARE† · SELECT · PREPARE` of
//! [`qemicore_qir::block_encoding`] on those `L = 4B + 3S + 1` strings:
//! PREPARE a rotation tree on `⌈log₂ L⌉` selection qubits, SELECT a unary
//! iteration over the string index with Toffoli uncomputation. It is exact,
//! and `(⟨0| ⊗ 1) U (|0⟩ ⊗ 1) = H/λ` on the `N = 2S` system qubits is what
//! the tests verify, column by column, on a dense state vector, against a
//! Hamiltonian built from fermionic ladder operators with no Pauli string in
//! between.
//!
//! # What this construction is not
//!
//! It is the same block (the same strings, the same `λ`) as the cost model's,
//! but **not the same circuit**. The cost model's figure, `10N` T gates per
//! walk query at leading order (Babbush *et al.* Fig. 19, Eq. (61): two
//! selected Majorana operators at `4N` and one indexed operation at `2N`,
//! compute-ANDs at four T gates with measurement-based uncomputation, and
//! PREPARE uncosted) belongs to a SELECT that indexes the Hamiltonian by
//! orbital registers. This SELECT indexes the `L` strings directly, so it
//! costs `2 Σ_{ℓ=1}^{m−1} ⌈L/2^ℓ⌉ ≈ 2L` Toffolis, with `L ≈ 5.5N` on the
//! torus — about `11N` Toffolis against the model's `10N/4`. [`Construction`]
//! reports both, with PREPARE's rotations, which the model leaves out.
//!
//! # Ceilings
//!
//! At most [`MAX_SITES`] sites (`2S ≤ 16` system qubits) for a circuit that
//! is lowered, and the circuit is admitted against the gate ceiling of
//! [`qemicore_qir`]. [`operator`] builds the Pauli sum of any instance up to
//! the 64-qubit limit of a string, which is what the `λ` comparison with the
//! `4 × 4` torus (32 qubits) uses without lowering anything.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::{Gate, block_encoding::LcuBlockEncoding, program::Lowered};

use super::qubitization::T_PER_SPIN_ORBITAL;
use crate::counts::T_PER_TOFFOLI;

/// Most sites of an instance whose circuit is lowered: sixteen system qubits.
pub const MAX_SITES: usize = 8;

/// Most sites of an instance whose operator is built: 64 qubits.
pub const MAX_OPERATOR_SITES: usize = 32;

/// A Hubbard model on an explicit bond graph, the cost model's energy unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// Number of sites `S`.
    pub sites: usize,
    /// Bonds `(i, j)`, `i < j`, each at most once.
    pub bonds: Vec<(usize, usize)>,
    /// Hopping `t > 0`.
    pub hopping: f64,
    /// On-site repulsion `u > 0`.
    pub interaction: f64,
}

impl Instance {
    /// An open chain of `sites` sites.
    ///
    /// # Errors
    /// As [`Instance::validate`].
    pub fn chain(sites: usize, hopping: f64, interaction: f64) -> Result<Self> {
        let instance = Self {
            sites,
            bonds: (1..sites).map(|i| (i - 1, i)).collect(),
            hopping,
            interaction,
        };
        instance.validate()?;
        Ok(instance)
    }

    /// The periodic `side × side` square lattice the cost model takes, site
    /// `(x, y)` at `y·side + x`; `side ≥ 3`, so that every bond is distinct.
    ///
    /// # Errors
    /// As [`Instance::validate`], and for a side below three.
    pub fn torus(side: usize, hopping: f64, interaction: f64) -> Result<Self> {
        if side < 3 {
            return Err(invalid(format!(
                "a periodic side of {side}: below three the wrap-around bonds repeat the open ones"
            )));
        }
        let index = |x: usize, y: usize| y * side + x;
        let mut bonds = Vec::with_capacity(2 * side * side);
        for y in 0..side {
            for x in 0..side {
                for (a, b) in [
                    (index(x, y), index((x + 1) % side, y)),
                    (index(x, y), index(x, (y + 1) % side)),
                ] {
                    bonds.push((a.min(b), a.max(b)));
                }
            }
        }
        let instance = Self {
            sites: side * side,
            bonds,
            hopping,
            interaction,
        };
        instance.validate()?;
        Ok(instance)
    }

    /// Spin orbitals, `N = 2S`: the system register.
    #[must_use]
    pub fn spin_orbitals(&self) -> usize {
        2 * self.sites
    }

    /// `λ = 2Bt + Su`, the one-norm of the strings (Eq. (60) of Babbush
    /// *et al.* when `B = N`, `S = N/2`).
    #[must_use]
    pub fn lambda(&self) -> f64 {
        2.0 * self.bonds.len() as f64 * self.hopping + self.sites as f64 * self.interaction
    }

    /// Check the instance.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no sites, more than
    /// [`MAX_OPERATOR_SITES`], a bond outside the sites, a self-bond or a
    /// repeated pair, or a hopping or interaction that is not positive and
    /// finite (the domain of the cost model).
    pub fn validate(&self) -> Result<()> {
        if self.sites == 0 || self.sites > MAX_OPERATOR_SITES {
            return Err(invalid(format!(
                "{} sites; 1 to {MAX_OPERATOR_SITES} fit the 64-qubit strings",
                self.sites
            )));
        }
        for (name, value) in [("hopping", self.hopping), ("interaction", self.interaction)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(format!(
                    "{name} {value} must be positive and finite, as the cost model assumes"
                )));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for &(i, j) in &self.bonds {
            if i >= j || j >= self.sites || !seen.insert((i, j)) {
                return Err(invalid(format!(
                    "bond ({i}, {j}) must join two sites below {} with i < j, once",
                    self.sites
                )));
            }
        }
        Ok(())
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "hubbard.block_encoding".into(),
        message,
    }
}

/// `X_p Z…Z X_q` (`y = false`) or `Y_p Z…Z Y_q` (`y = true`), `p < q`.
fn hop_string(p: usize, q: usize, y: bool) -> PauliString {
    let ends = (1_u64 << p) | (1_u64 << q);
    let between = ((1_u64 << q) - 1) & !((1_u64 << (p + 1)) - 1);
    PauliString {
        x: ends,
        z: between | if y { ends } else { 0 },
    }
}

/// The Jordan–Wigner Pauli sum of the instance, term by term as in the
/// module documentation.
///
/// # Errors
/// As [`Instance::validate`].
pub fn operator(instance: &Instance) -> Result<PauliSum> {
    instance.validate()?;
    let s = instance.sites;
    let mut h = PauliSum::new(instance.spin_orbitals())?;
    let half_t = Complex::real(-0.5 * instance.hopping);
    for spin in 0..2 {
        for &(i, j) in &instance.bonds {
            let (p, q) = (spin * s + i, spin * s + j);
            h.add(hop_string(p, q, false), half_t);
            h.add(hop_string(p, q, true), half_t);
        }
    }
    let quarter_u = 0.25 * instance.interaction;
    for i in 0..s {
        let (up, down) = (i, s + i);
        h.add(PauliString::IDENTITY, Complex::real(quarter_u));
        h.add(PauliString { x: 0, z: 1 << up }, Complex::real(-quarter_u));
        h.add(
            PauliString { x: 0, z: 1 << down },
            Complex::real(-quarter_u),
        );
        h.add(
            PauliString {
                x: 0,
                z: (1 << up) | (1 << down),
            },
            Complex::real(quarter_u),
        );
    }
    Ok(h)
}

/// The constructed block encoding and its counts beside the cost model's.
#[derive(Debug, Clone)]
pub struct Construction {
    /// The circuit, its registers and its structural counts.
    pub lowered: Lowered,
    /// `λ` the circuit normalises by, `Σ |α_l|` of the strings it selects.
    pub lambda: f64,
    /// `2Bt + Su` from the instance, which `lambda` equals.
    pub lambda_formula: f64,
    /// Strings selected, `4B + 3S + 1`.
    pub strings: usize,
    /// Toffoli gates in the circuit (all in SELECT).
    pub toffolis: usize,
    /// Single-qubit `Ry` rotations in the circuit (PREPARE and its adjoint).
    pub rotations: usize,
    /// Gates of every kind in the circuit.
    pub gates: usize,
    /// The cost model's leading-order Toffolis per walk query, `10N/4`
    /// (Babbush *et al.* Eq. (61) at four T gates per compute-AND), for the
    /// same `N`: the figure the construction is set beside, not one it meets.
    pub model_toffolis: f64,
}

/// Build and lower the Hubbard LCU block encoding of `instance`.
///
/// # Errors
/// As [`Instance::validate`]; [`QError::Unsupported`] above [`MAX_SITES`]
/// sites or past the circuit gate ceiling; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, instance: &Instance) -> Result<Construction> {
    instance.validate()?;
    if instance.sites > MAX_SITES {
        return Err(QError::Unsupported {
            what: format!(
                "a lowered Hubbard block encoding on {} sites ({} system qubits)",
                instance.sites,
                instance.spin_orbitals()
            ),
            hint: Some(format!(
                "circuits are lowered for at most {MAX_SITES} sites, the size the dense check \
                 reaches; operator() builds the strings of larger instances, and \
                 hubbard::qubitization costs the walk"
            )),
        });
    }
    ctx.check_cancelled()?;
    let h = operator(instance)?;
    let encoding = LcuBlockEncoding::new(&h)?;
    let circuit = encoding.lower(ctx, false)?;
    let toffolis = circuit.count(|g| matches!(g, Gate::Ccx | Gate::Ccz));
    let rotations = circuit.count(|g| matches!(g, Gate::Ry(_)));
    let gates = circuit.len();
    let model_t = T_PER_SPIN_ORBITAL * instance.spin_orbitals() as u64;
    Ok(Construction {
        lambda: encoding.normalisation(),
        lambda_formula: instance.lambda(),
        strings: encoding.terms().len(),
        toffolis,
        rotations,
        gates,
        model_toffolis: model_t as f64 / T_PER_TOFFOLI as f64,
        lowered: Lowered {
            counts: encoding.counts(false),
            layout: encoding.layout(false),
            circuit,
        },
    })
}
