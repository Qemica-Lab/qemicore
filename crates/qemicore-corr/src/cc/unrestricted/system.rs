//! The unrestricted reference, measured: shape checks, the two Fock matrices,
//! the spin overlaps, and the antisymmetrised integral blocks.
//!
//! The counterpart of `cc::system` for a determinant with separate α and β
//! orbitals. A [`Shape`] is what the sizes alone decide and is where every
//! refusal that needs no arithmetic is made; a [`System`] is the prepared
//! problem both unrestricted methods read.
//!
//! # Integrals
//!
//! The atomic-orbital integrals are transformed three times over the
//! correlated orbitals — `(αα|αα)`, `(ββ|ββ)` and `(αα|ββ)`, each an `n⁴`
//! array in chemists' notation — and sorted into antisymmetrised blocks in
//! physicists' notation,
//!
//! ```text
//! ⟨pq‖rs⟩ = ⟨pq|rs⟩ − ⟨pq|sr⟩,   ⟨pq|rs⟩ = (pr|qs) δ(σ_p, σ_r) δ(σ_q, σ_s)
//! ```
//!
//! one dense block per spin pattern that conserves `S_z`. The first two
//! indices of every block are the bra and the last two the ket, so the same
//! six patterns occur in all of them.
//!
//! # Frozen core
//!
//! As in the closed-shell code, frozen orbitals enter exactly once, through
//! the densities the Fock matrices are built from, and through the spin
//! overlaps, which are properties of the whole determinant. Every index of
//! every block already means "correlated occupied" or "virtual".

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::blocks::{
    AA, AAAA, ABAB, ALPHA, BB, BBBB, BETA, Blocked, Key, Spaces, conserving, spin_at,
};
use super::{MAX_ACTIVE_ORBITALS, Reference};
use crate::cc::ORTHONORMALITY_TOLERANCE;
use crate::cc::system::transform;
use crate::cc::tensor::Tensor;

/// The names of the two spins, for messages.
pub(super) const SPIN_NAMES: [&str; 2] = ["alpha", "beta"];

/// The sizes of an unrestricted coupled-cluster problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    /// Atomic-orbital basis functions.
    pub(super) nbf: usize,
    /// Molecular orbitals of each spin.
    pub(super) nmo: usize,
    /// Occupied orbitals per spin, frozen ones included.
    pub(super) occupied: [usize; 2],
    /// Occupied orbitals of each spin excluded from the correlation
    /// treatment.
    pub(super) frozen: usize,
    /// Correlated occupied and virtual orbitals per spin.
    pub(super) spaces: Spaces,
}

impl Shape {
    /// Correlated orbitals of each spin: active occupied plus virtual.
    pub(super) fn correlated(&self) -> usize {
        self.nmo - self.frozen
    }

    /// Whether any excitation exists: a correlated occupied orbital and a
    /// virtual of one spin.
    pub(super) fn correlates(&self) -> bool {
        (0..2).any(|spin| self.spaces.o[spin] > 0 && self.spaces.v[spin] > 0)
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The one-electron matrices and both coefficient matrices: conforming,
/// finite, symmetric where they must be.
fn check_matrices(reference: &Reference<'_>, nbf: usize) -> Result<()> {
    for (name, matrix) in [
        ("core Hamiltonian", reference.core_hamiltonian),
        ("overlap", reference.overlap),
    ] {
        if matrix.rows() != nbf || matrix.cols() != nbf {
            return Err(invalid(
                "corr.reference",
                format!(
                    "the {name} matrix is {}x{}, not {nbf}x{nbf}",
                    matrix.rows(),
                    matrix.cols()
                ),
            ));
        }
        if !matrix.all_finite() {
            return Err(invalid(
                "corr.reference",
                format!("the {name} matrix has a non-finite element"),
            ));
        }
        if !matrix.is_symmetric(1e-10 * matrix.max_abs().max(1.0)) {
            return Err(invalid(
                "corr.reference",
                format!("the {name} matrix is not symmetric"),
            ));
        }
    }
    for (name, orbitals) in SPIN_NAMES.iter().zip([reference.alpha, reference.beta]) {
        if !orbitals.coefficients.all_finite() {
            return Err(invalid(
                "corr.reference",
                format!("the {name} orbital coefficients have a non-finite element"),
            ));
        }
    }
    Ok(())
}

/// Decide everything that the sizes decide.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for α and β orbital sets of different
/// shape, arrays that disagree with one another, non-finite or asymmetric
/// matrices, no electron, more occupied orbitals than orbitals, or a frozen
/// count above either spin's occupation; and [`QError::Unsupported`] for a
/// problem above [`MAX_ACTIVE_ORBITALS`].
pub(super) fn shape(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    let shape = sizes(reference, frozen_core)?;
    let nbf = shape.nbf;
    if shape.correlated() > MAX_ACTIVE_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "dense unrestricted coupled cluster over {} correlated orbitals of each spin; \
                 the ceiling is {MAX_ACTIVE_ORBITALS}",
                shape.correlated()
            ),
            hint: Some(
                "three four-index molecular-orbital arrays and every spin block of the \
                 integrals are stored whole; a larger open-shell problem needs factorised \
                 integrals, which cc::unrestricted::factorized takes"
                    .into(),
            ),
        });
    }
    if nbf.checked_pow(4) != Some(reference.eri.len()) {
        return Err(invalid(
            "corr.reference",
            format!(
                "the integral array holds {} elements, not nbf^4 for {nbf} basis functions",
                reference.eri.len()
            ),
        ));
    }
    Ok(shape)
}

/// What [`shape`] decides without the integral array and without the dense
/// ceiling: the matrices, the orbitals and the counts. The factorised form
/// reads it, with its own checks of the factors and its own ceiling.
///
/// # Errors
/// As [`shape`], less the two refusals named.
pub(super) fn sizes(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    let (alpha, beta) = (reference.alpha.coefficients, reference.beta.coefficients);
    let (nbf, nmo) = (alpha.rows(), alpha.cols());
    if beta.rows() != nbf || beta.cols() != nmo {
        return Err(invalid(
            "corr.reference",
            format!(
                "the alpha orbitals are a {nbf}x{nmo} matrix and the beta orbitals {}x{}; the \
                 two sets must be over one basis and span one space",
                beta.rows(),
                beta.cols()
            ),
        ));
    }
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            "corr.reference",
            format!("{nmo} molecular orbitals over {nbf} basis functions"),
        ));
    }
    check_matrices(reference, nbf)?;

    let occupied = [reference.alpha.occupied, reference.beta.occupied];
    if occupied == [0, 0] {
        return Err(invalid(
            "corr.reference",
            "no occupied orbital of either spin: there are no electrons to correlate".into(),
        ));
    }
    for (name, count) in SPIN_NAMES.iter().zip(occupied) {
        if count > nmo {
            return Err(invalid(
                "corr.reference",
                format!("{count} occupied {name} orbitals out of {nmo}"),
            ));
        }
    }
    let frozen = frozen_core.unwrap_or(0);
    if frozen > occupied[ALPHA].min(occupied[BETA]) {
        return Err(invalid(
            "corr.frozen_core",
            format!(
                "{frozen} frozen orbitals of each spin, but {} alpha and {} beta orbitals are \
                 occupied; the frozen core of an unrestricted reference is the same number of \
                 lowest orbitals of both spins",
                occupied[ALPHA], occupied[BETA]
            ),
        ));
    }
    let spaces = Spaces {
        o: [occupied[ALPHA] - frozen, occupied[BETA] - frozen],
        v: [nmo - occupied[ALPHA], nmo - occupied[BETA]],
    };
    Ok(Shape {
        nbf,
        nmo,
        occupied,
        frozen,
        spaces,
    })
}

/// The overlaps between the α and the β orbitals that `⟨S²⟩` is made of.
///
/// With `Δ_pq = ⟨p_α|q_β⟩`, all of them over the whole determinant: the
/// frozen orbitals are occupied and count.
#[derive(Debug)]
pub(super) struct SpinOverlap {
    /// `⟨Φ|S²|Φ⟩ = S_z(S_z + 1) + N_β − Σ_ij Δ_ij²` over the occupied
    /// orbitals of both spins.
    pub(super) reference: f64,
    /// `S(S + 1)` for `S = |N_α − N_β| / 2`: what a pure state of the
    /// reference's `S_z` and lowest admissible multiplicity has.
    pub(super) exact: f64,
    /// `Δ_ib`: correlated α occupied against β virtual, `[o_α, v_β]`.
    pub(super) occupied_virtual: Vec<f64>,
    /// `Δ_aj`: α virtual against correlated β occupied, `[v_α, o_β]`.
    pub(super) virtual_occupied: Vec<f64>,
    /// `Σ_k Δ_ik Δ_ak` over every occupied β orbital `k`, `[o_α, v_α]`.
    pub(super) singles_alpha: Vec<f64>,
    /// `Σ_k Δ_ki Δ_ka` over every occupied α orbital `k`, `[o_β, v_β]`.
    pub(super) singles_beta: Vec<f64>,
}

/// The integral blocks only CCSD's doubles equation needs.
#[derive(Debug)]
pub(super) struct Ladder {
    /// `⟨mn‖ij⟩`, layout `[m, n, i, j]`.
    pub(super) oooo: Blocked,
    /// `⟨mb‖ej⟩`, layout `[m, b, e, j]`.
    pub(super) ovvo: Blocked,
    /// `⟨ab‖ef⟩`, layout `[a, b, e, f]`, in its three canonical spin blocks
    /// only: αααα, ββββ and `[a_α, b_β, e_α, f_β]`.
    pub(super) vvvv: Blocked,
}

/// A prepared unrestricted coupled-cluster problem.
#[derive(Debug)]
pub(super) struct System {
    /// The sizes.
    pub(super) shape: Shape,
    /// Electronic energy of the reference determinant, without nuclear
    /// repulsion.
    pub(super) reference_energy: f64,
    /// Fock matrices, occupied–occupied blocks, `[i, j]`.
    pub(super) f_oo: Blocked,
    /// Fock matrices, occupied–virtual blocks, `[i, a]`.
    pub(super) f_ov: Blocked,
    /// Fock matrices, virtual–virtual blocks, `[a, b]`.
    pub(super) f_vv: Blocked,
    /// Diagonals of the occupied–occupied blocks, per spin.
    pub(super) eo: [Vec<f64>; 2],
    /// Diagonals of the virtual–virtual blocks, per spin.
    pub(super) ev: [Vec<f64>; 2],
    /// Largest `|f_ia|` of either spin.
    pub(super) brillouin: f64,
    /// Largest `|f_ij|`, `|f_ab|` off the diagonal, either spin.
    pub(super) off_diagonal: f64,
    /// The spin overlaps.
    pub(super) spin: SpinOverlap,
    /// `⟨mn‖ef⟩`, layout `[m, n, e, f]`.
    pub(super) oovv: Blocked,
    /// `⟨mn‖ie⟩`, layout `[m, n, i, e]`.
    pub(super) ooov: Blocked,
    /// `⟨ma‖ef⟩`, layout `[m, a, e, f]`.
    pub(super) ovvv: Blocked,
    /// The remaining blocks, when the caller asked for them.
    pub(super) ladder: Option<Ladder>,
}

impl System {
    /// Whether the reference is canonical unrestricted Hartree–Fock within
    /// `tolerance`: both spins satisfy the Brillouin condition and have
    /// diagonal occupied and virtual Fock blocks.
    pub(super) fn is_canonical(&self, tolerance: f64) -> bool {
        self.brillouin <= tolerance && self.off_diagonal <= tolerance
    }

    /// The ladder blocks.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the system was prepared without them.
    pub(super) fn ladder(&self) -> Result<&Ladder> {
        self.ladder.as_ref().ok_or_else(|| QError::Internal {
            location: "corr/cc/unrestricted/system".into(),
            message: "the doubles equation was reached without the ladder integral blocks".into(),
        })
    }
}

/// Largest deviation of `CᵀSC` from the identity.
fn orthonormality_error(overlap: &Matrix<f64>, coefficients: &Matrix<f64>) -> Result<f64> {
    let sc = overlap.matmul(coefficients)?;
    let csc = coefficients.transpose().matmul(&sc)?;
    let mut worst = 0.0_f64;
    for p in 0..csc.rows() {
        for q in 0..csc.cols() {
            let target = if p == q { 1.0 } else { 0.0 };
            worst = worst.max((csc.get(p, q) - target).abs());
        }
    }
    Ok(worst)
}

/// Both Fock matrices over the correlated orbitals of their spin, row-major
/// `n × n`, and the reference determinant's electronic energy.
///
/// `F_σ = h + J[P_α + P_β] − K[P_σ]` with `P_σ = C_σ,occ C_σ,occᵀ` over
/// *every* occupied orbital of that spin, frozen ones included, and
/// `E = Σ_σ Tr P_σ (h + ½ G_σ)` with `G_σ = F_σ − h`.
pub(super) fn mean_field(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
) -> Result<([Vec<f64>; 2], f64)> {
    let (nbf, eri) = (shape.nbf, reference.eri);
    let coefficients = [reference.alpha.coefficients, reference.beta.coefficients];
    let density = |spin: usize| -> Vec<f64> {
        let c = coefficients[spin];
        let mut out = vec![0.0; nbf * nbf];
        for lambda in 0..nbf {
            for sigma in 0..nbf {
                let mut acc = 0.0;
                for k in 0..shape.occupied[spin] {
                    acc += c.get(lambda, k) * c.get(sigma, k);
                }
                out[lambda * nbf + sigma] = acc;
            }
        }
        out
    };
    let densities = [density(ALPHA), density(BETA)];

    // One task per row; the row holds `G_α[μ, ·]` then `G_β[μ, ·]`, and each
    // element is one ordered sum over the densities.
    let mut g = vec![0.0; 2 * nbf * nbf];
    g.par_chunks_mut(2 * nbf)
        .enumerate()
        .try_for_each(|(mu, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for nu in 0..nbf {
                let (mut coulomb, mut exchange_alpha, mut exchange_beta) = (0.0, 0.0, 0.0);
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let (pa, pb) = (
                            densities[ALPHA][lambda * nbf + sigma],
                            densities[BETA][lambda * nbf + sigma],
                        );
                        let k = eri[((mu * nbf + lambda) * nbf + nu) * nbf + sigma];
                        coulomb += (pa + pb) * eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                        exchange_alpha += pa * k;
                        exchange_beta += pb * k;
                    }
                }
                row[nu] = coulomb - exchange_alpha;
                row[nbf + nu] = coulomb - exchange_beta;
            }
            Ok(())
        })?;

    let h = reference.core_hamiltonian;
    let two_electron = |spin: usize, mu: usize, nu: usize| g[(2 * mu + spin) * nbf + nu];
    let mut reference_energy = 0.0;
    for spin in [ALPHA, BETA] {
        for mu in 0..nbf {
            for nu in 0..nbf {
                reference_energy += densities[spin][mu * nbf + nu]
                    * (h.get(mu, nu) + 0.5 * two_electron(spin, mu, nu));
            }
        }
    }

    // f_pq = Σ_μν C_μp F_μν C_νq over the correlated orbitals of each spin.
    let n = shape.correlated();
    let fock = |spin: usize| -> Vec<f64> {
        let c = coefficients[spin];
        let mut half = vec![0.0; nbf * n];
        for mu in 0..nbf {
            for q in 0..n {
                let mut acc = 0.0;
                for nu in 0..nbf {
                    acc +=
                        (h.get(mu, nu) + two_electron(spin, mu, nu)) * c.get(nu, shape.frozen + q);
                }
                half[mu * n + q] = acc;
            }
        }
        let mut out = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                let mut acc = 0.0;
                for mu in 0..nbf {
                    acc += c.get(mu, shape.frozen + p) * half[mu * n + q];
                }
                out[p * n + q] = acc;
            }
        }
        out
    };
    Ok(([fock(ALPHA), fock(BETA)], reference_energy))
}

/// One spin's Fock matrix over its correlated orbitals, cut into blocks.
struct SpinFock {
    f_oo: Tensor,
    f_ov: Tensor,
    f_vv: Tensor,
    eo: Vec<f64>,
    ev: Vec<f64>,
    off_diagonal: f64,
}

impl SpinFock {
    /// Cut the row-major `(o+v) × (o+v)` matrix, and refuse a reference
    /// whose amplitude denominators would not all be negative.
    fn split(fock: &[f64], o: usize, v: usize, spin: &str) -> Result<Self> {
        let n = o + v;
        let f = |p: usize, q: usize| fock[p * n + q];
        let mut f_oo = Tensor::zeros(&[o, o]);
        let mut f_ov = Tensor::zeros(&[o, v]);
        let mut f_vv = Tensor::zeros(&[v, v]);
        let mut off_diagonal = 0.0_f64;
        for i in 0..o {
            for j in 0..o {
                f_oo.data_mut()[i * o + j] = f(i, j);
                if i != j {
                    off_diagonal = off_diagonal.max(f(i, j).abs());
                }
            }
            for a in 0..v {
                f_ov.data_mut()[i * v + a] = f(i, o + a);
            }
        }
        for a in 0..v {
            for b in 0..v {
                f_vv.data_mut()[a * v + b] = f(o + a, o + b);
                if a != b {
                    off_diagonal = off_diagonal.max(f(o + a, o + b).abs());
                }
            }
        }
        let eo: Vec<f64> = (0..o).map(|i| f(i, i)).collect();
        let ev: Vec<f64> = (0..v).map(|a| f(o + a, o + a)).collect();
        let highest_occupied = eo.iter().fold(f64::NEG_INFINITY, |m, e| m.max(*e));
        let lowest_virtual = ev.iter().fold(f64::INFINITY, |m, e| m.min(*e));
        if o > 0 && v > 0 && (lowest_virtual.is_nan() || lowest_virtual <= highest_occupied) {
            return Err(QError::Numeric {
                operation: "ucc/fock".into(),
                message: format!(
                    "the lowest virtual {spin} Fock diagonal {lowest_virtual:.6e} does not lie \
                     above the highest correlated occupied one {highest_occupied:.6e}; the \
                     reference is not an aufbau ground state and its amplitude denominators \
                     change sign"
                ),
            });
        }
        Ok(Self {
            f_oo,
            f_ov,
            f_vv,
            eo,
            ev,
            off_diagonal,
        })
    }
}

/// `⟨S²⟩` of the determinant and the overlaps its coupled-cluster
/// counterpart needs.
pub(super) fn spin_overlap(reference: &Reference<'_>, shape: &Shape) -> Result<SpinOverlap> {
    let delta = reference
        .alpha
        .coefficients
        .transpose()
        .matmul(&reference.overlap.matmul(reference.beta.coefficients)?)?;
    let [n_alpha, n_beta] = shape.occupied;
    let (frozen, spaces) = (shape.frozen, shape.spaces);
    let mut paired = 0.0;
    for i in 0..n_alpha {
        for j in 0..n_beta {
            paired += delta.get(i, j) * delta.get(i, j);
        }
    }
    let sz = 0.5 * (n_alpha as f64 - n_beta as f64);
    let s = sz.abs();

    let (oa, ob, va, vb) = (
        spaces.o[ALPHA],
        spaces.o[BETA],
        spaces.v[ALPHA],
        spaces.v[BETA],
    );
    let mut occupied_virtual = Vec::with_capacity(oa * vb);
    for i in 0..oa {
        for b in 0..vb {
            occupied_virtual.push(delta.get(frozen + i, n_beta + b));
        }
    }
    let mut virtual_occupied = Vec::with_capacity(va * ob);
    for a in 0..va {
        for j in 0..ob {
            virtual_occupied.push(delta.get(n_alpha + a, frozen + j));
        }
    }
    let mut singles_alpha = Vec::with_capacity(oa * va);
    for i in 0..oa {
        for a in 0..va {
            let mut acc = 0.0;
            for k in 0..n_beta {
                acc += delta.get(frozen + i, k) * delta.get(n_alpha + a, k);
            }
            singles_alpha.push(acc);
        }
    }
    let mut singles_beta = Vec::with_capacity(ob * vb);
    for i in 0..ob {
        for a in 0..vb {
            let mut acc = 0.0;
            for k in 0..n_alpha {
                acc += delta.get(k, frozen + i) * delta.get(k, n_beta + a);
            }
            singles_beta.push(acc);
        }
    }
    Ok(SpinOverlap {
        reference: sz * (sz + 1.0) + n_beta as f64 - paired,
        exact: s * (s + 1.0),
        occupied_virtual,
        virtual_occupied,
        singles_alpha,
        singles_beta,
    })
}

/// The correlated columns of one spin's coefficient matrix, row-major
/// `nbf × n`.
fn correlated_columns(coefficients: &Matrix<f64>, shape: &Shape) -> Vec<f64> {
    let n = shape.correlated();
    let mut out = vec![0.0; shape.nbf * n];
    for mu in 0..shape.nbf {
        for p in 0..n {
            out[mu * n + p] = coefficients.get(mu, shape.frozen + p);
        }
    }
    out
}

/// The three molecular-orbital integral arrays over the correlated orbitals.
struct Transformed {
    /// Correlated orbitals of each spin.
    n: usize,
    /// `(αα|αα)`.
    alpha_alpha: Vec<f64>,
    /// `(ββ|ββ)`.
    beta_beta: Vec<f64>,
    /// `(αα|ββ)`.
    alpha_beta: Vec<f64>,
}

impl Transformed {
    /// `(pq|rs)` with `p, q` of spin `bra` and `r, s` of spin `ket`.
    fn chemist(&self, bra: usize, ket: usize, [p, q, r, s]: [usize; 4]) -> f64 {
        let n = self.n;
        let at = |array: &[f64], w: usize, x: usize, y: usize, z: usize| {
            array[((w * n + x) * n + y) * n + z]
        };
        match (bra, ket) {
            (ALPHA, ALPHA) => at(&self.alpha_alpha, p, q, r, s),
            (ALPHA, _) => at(&self.alpha_beta, p, q, r, s),
            (_, ALPHA) => at(&self.alpha_beta, r, s, p, q),
            _ => at(&self.beta_beta, p, q, r, s),
        }
    }

    /// `⟨pq‖rs⟩` for spin orbitals of the given spins.
    fn antisymmetrised(&self, spins: [usize; 4], [p, q, r, s]: [usize; 4]) -> f64 {
        let mut value = 0.0;
        if spins[0] == spins[2] && spins[1] == spins[3] {
            value += self.chemist(spins[0], spins[1], [p, r, q, s]);
        }
        if spins[0] == spins[3] && spins[1] == spins[2] {
            value -= self.chemist(spins[0], spins[1], [p, s, q, r]);
        }
        value
    }

    /// The blocks `keys` of `⟨pq‖rs⟩` with each index in the space `kinds`
    /// names for it: `b'o'` correlated occupied, `b'v'` virtual.
    fn gather(&self, ctx: &Ctx, spaces: &Spaces, kinds: [u8; 4], keys: &[Key]) -> Result<Blocked> {
        let mut out = Blocked::new();
        for &key in keys {
            ctx.check_cancelled()?;
            let spins = [0, 1, 2, 3].map(|axis| spin_at(key, axis));
            let mut dims = [0; 4];
            let mut offsets = [0; 4];
            for axis in 0..4 {
                if kinds[axis] == b'o' {
                    dims[axis] = spaces.o[spins[axis]];
                } else {
                    dims[axis] = spaces.v[spins[axis]];
                    offsets[axis] = spaces.o[spins[axis]];
                }
            }
            let mut data = Vec::with_capacity(dims.iter().product());
            for w in 0..dims[0] {
                ctx.check_cancelled()?;
                for x in 0..dims[1] {
                    for y in 0..dims[2] {
                        for z in 0..dims[3] {
                            data.push(self.antisymmetrised(
                                spins,
                                [
                                    offsets[0] + w,
                                    offsets[1] + x,
                                    offsets[2] + y,
                                    offsets[3] + z,
                                ],
                            ));
                        }
                    }
                }
            }
            out.insert(key, Tensor::from_data(&dims, data)?);
        }
        Ok(out)
    }
}

/// Refuse orbitals of either spin that are not orthonormal in the supplied
/// overlap.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the spin and the deviation.
pub(super) fn check_orthonormal(reference: &Reference<'_>) -> Result<()> {
    for (name, orbitals) in SPIN_NAMES.iter().zip([reference.alpha, reference.beta]) {
        let deviation = orthonormality_error(reference.overlap, orbitals.coefficients)?;
        if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
            return Err(invalid(
                "corr.reference",
                format!(
                    "the {name} orbitals are not orthonormal in the supplied overlap: CᵀSC \
                     differs from the identity by {deviation:.3e}, above \
                     {ORTHONORMALITY_TOLERANCE:e}"
                ),
            ));
        }
    }
    Ok(())
}

/// The system of a measured mean field — both Fock matrices over the
/// correlated orbitals, row-major `n × n`, and the reference energy — with
/// the spin overlaps and no integral block yet.
///
/// # Errors
/// Returns [`QError::Numeric`] for a Fock matrix or reference energy that is
/// not finite, or a reference whose virtual orbitals do not all lie above its
/// occupied ones.
pub(super) fn from_mean_field(
    reference: &Reference<'_>,
    shape: Shape,
    fock: &[Vec<f64>; 2],
    reference_energy: f64,
) -> Result<System> {
    if !reference_energy.is_finite() || fock.iter().flatten().any(|f| !f.is_finite()) {
        return Err(QError::Numeric {
            operation: "ucc/fock".into(),
            message: "a Fock matrix or the reference energy is not finite".into(),
        });
    }
    let spaces = shape.spaces;
    let [alpha, beta] = [ALPHA, BETA].map(|spin| {
        SpinFock::split(
            &fock[spin],
            spaces.o[spin],
            spaces.v[spin],
            SPIN_NAMES[spin],
        )
    });
    let (alpha, beta) = (alpha?, beta?);
    let brillouin = alpha.f_ov.max_abs().max(beta.f_ov.max_abs());
    let off_diagonal = alpha.off_diagonal.max(beta.off_diagonal);
    let pair = |a: Tensor, b: Tensor| -> Blocked {
        let mut out = Blocked::new();
        out.insert(AA, a);
        out.insert(BB, b);
        out
    };
    let spin = spin_overlap(reference, &shape)?;

    Ok(System {
        shape,
        reference_energy,
        f_oo: pair(alpha.f_oo, beta.f_oo),
        f_ov: pair(alpha.f_ov, beta.f_ov),
        f_vv: pair(alpha.f_vv, beta.f_vv),
        eo: [alpha.eo, beta.eo],
        ev: [alpha.ev, beta.ev],
        brillouin,
        off_diagonal,
        spin,
        oovv: Blocked::new(),
        ooov: Blocked::new(),
        ovvv: Blocked::new(),
        ladder: None,
    })
}

/// Build the Fock blocks, the spin overlaps and the integral blocks for
/// `shape`.
///
/// With `with_ladder` the `⟨mn‖ij⟩`, `⟨mb‖ej⟩` and `⟨ab‖ef⟩` blocks are
/// sorted too; the triples correction does not read them and does not pay
/// for them.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for orbitals of either spin that are not
/// orthonormal in the supplied overlap, [`QError::Numeric`] for a reference
/// whose virtual orbitals do not all lie above its occupied ones or whose
/// Fock matrix is not finite, and propagates the transformation's memory and
/// cancellation failures.
pub(super) fn prepare(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
    with_ladder: bool,
) -> Result<System> {
    ctx.check_cancelled()?;
    check_orthonormal(reference)?;
    let (fock, reference_energy) = mean_field(ctx, reference, &shape)?;
    let mut sys = from_mean_field(reference, shape, &fock, reference_energy)?;
    let spaces = shape.spaces;
    if !shape.correlates() {
        // No excitation exists: nothing is correlated and no integral over
        // the correlated orbitals is needed.
        return Ok(sys);
    }

    let (nbf, n) = (shape.nbf, shape.correlated());
    let columns = [
        correlated_columns(reference.alpha.coefficients, &shape),
        correlated_columns(reference.beta.coefficients, &shape),
    ];
    let integrals = |bra: usize, ket: usize| {
        transform(ctx, reference.eri, nbf, n, &columns[bra], &columns[ket])
    };
    let mo = Transformed {
        n,
        alpha_alpha: integrals(ALPHA, ALPHA)?,
        beta_beta: integrals(BETA, BETA)?,
        alpha_beta: integrals(ALPHA, BETA)?,
    };
    let all = conserving();
    sys.oovv = mo.gather(ctx, &spaces, *b"oovv", &all)?;
    sys.ooov = mo.gather(ctx, &spaces, *b"ooov", &all)?;
    sys.ovvv = mo.gather(ctx, &spaces, *b"ovvv", &all)?;
    if with_ladder {
        sys.ladder = Some(Ladder {
            oooo: mo.gather(ctx, &spaces, *b"oooo", &all)?,
            ovvo: mo.gather(ctx, &spaces, *b"ovvo", &all)?,
            vvvv: mo.gather(ctx, &spaces, *b"vvvv", &[AAAA, ABAB, BBBB])?,
        });
    }
    Ok(sys)
}

/// Amplitudes in the three canonical doubles blocks and the two singles
/// blocks, as flat slices in the layouts the results document.
#[derive(Debug, Clone, Copy)]
pub(super) struct Amplitudes<'a> {
    /// `t_i^a` per spin, `[i·v + a]`.
    pub(super) t1: [&'a [f64]; 2],
    /// `t_ij^ab` for αα and ββ, `[((i·o + j)·v + a)·v + b]`.
    pub(super) same: [&'a [f64]; 2],
    /// `t_ij^ab` with `i, a` α and `j, b` β,
    /// `[((i·o_β + j)·v_α + a)·v_β + b]`.
    pub(super) mixed: &'a [f64],
}

/// The coupled-cluster energy functional of a set of amplitudes,
///
/// ```text
/// E = Σ f_ia t_i^a + ¼ Σ ⟨ij‖ab⟩ τ_ij^ab,   τ_ij^ab = t_ij^ab + t_i^a t_j^b − t_i^b t_j^a
/// ```
///
/// over spin orbitals, written out by spin: the αα and ββ sums keep the
/// quarter, and the four equal mixed-spin images make the αβ sum whole.
///
/// Summed serially in index order. Shared by the two methods: CCSD evaluates
/// it every iteration, and the triples correction uses it to check that the
/// amplitudes it was handed belong to the reference it was handed.
pub(super) fn correlation_energy(sys: &System, amplitudes: Amplitudes<'_>) -> f64 {
    let spaces = sys.shape.spaces;
    let mut singles = 0.0;
    for (spin, key) in [(ALPHA, AA), (BETA, BB)] {
        if let Some(f) = sys.f_ov.get(key) {
            for (f, t) in f.data().iter().zip(amplitudes.t1[spin]) {
                singles += f * t;
            }
        }
    }
    let mut same = 0.0;
    for (spin, key) in [(ALPHA, AAAA), (BETA, BBBB)] {
        let (o, v) = (spaces.o[spin], spaces.v[spin]);
        let Some(g) = sys.oovv.get(key) else {
            continue;
        };
        let (t1, t2) = (amplitudes.t1[spin], amplitudes.same[spin]);
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let tau = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b]
                            - t1[i * v + b] * t1[j * v + a];
                        same += g.at4(i, j, a, b) * tau;
                    }
                }
            }
        }
    }
    let mut mixed = 0.0;
    if let Some(g) = sys.oovv.get(ABAB) {
        let (oa, ob, va, vb) = (
            spaces.o[ALPHA],
            spaces.o[BETA],
            spaces.v[ALPHA],
            spaces.v[BETA],
        );
        let (ta, tb) = (amplitudes.t1[ALPHA], amplitudes.t1[BETA]);
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        let tau = amplitudes.mixed[((i * ob + j) * va + a) * vb + b]
                            + ta[i * va + a] * tb[j * vb + b];
                        mixed += g.at4(i, j, a, b) * tau;
                    }
                }
            }
        }
    }
    singles + 0.25 * same + mixed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ao2mo;

    /// Integrals with the eightfold symmetry of real two-electron integrals
    /// and no other structure.
    fn integrals(nbf: usize) -> Vec<f64> {
        let mut eri = vec![0.0; nbf.pow(4)];
        let pair = |p: usize, q: usize| {
            if p >= q {
                p * (p + 1) / 2 + q
            } else {
                q * (q + 1) / 2 + p
            }
        };
        for p in 0..nbf {
            for q in 0..nbf {
                for r in 0..nbf {
                    for s in 0..nbf {
                        let (pq, rs) = (pair(p, q), pair(r, s));
                        let (high, low) = if pq >= rs { (pq, rs) } else { (rs, pq) };
                        eri[((p * nbf + q) * nbf + r) * nbf + s] =
                            (0.7 + 1.3 * high as f64 + 0.31 * low as f64).sin();
                    }
                }
            }
        }
        eri
    }

    fn coefficients(nbf: usize, n: usize, seed: f64) -> Matrix<f64> {
        let mut c = Matrix::zeros(nbf, n);
        for mu in 0..nbf {
            for p in 0..n {
                c.set(mu, p, (seed + 0.9 * mu as f64 + 2.3 * p as f64).cos());
            }
        }
        c
    }

    fn row_major(c: &Matrix<f64>) -> Vec<f64> {
        let mut out = Vec::new();
        for mu in 0..c.rows() {
            for p in 0..c.cols() {
                out.push(c.get(mu, p));
            }
        }
        out
    }

    /// With one orbital set on both sides the transformation is the shared
    /// one; with two it is the sum it abbreviates, written out.
    #[test]
    fn the_two_set_transformation_is_the_four_index_sum() {
        let ctx = Ctx::new();
        let (nbf, n) = (4, 3);
        let eri = integrals(nbf);
        let (ca, cb) = (coefficients(nbf, n, 0.2), coefficients(nbf, n, 1.9));
        let (a, b) = (row_major(&ca), row_major(&cb));

        let same = transform(&ctx, &eri, nbf, n, &a, &a).expect("transform");
        let shared = ao2mo::full(&ctx, &eri, &ca).expect("shared transform");
        for (x, y) in same.iter().zip(&shared) {
            assert!((x - y).abs() < 1e-12);
        }

        let mixed = transform(&ctx, &eri, nbf, n, &a, &b).expect("transform");
        let mut worst = 0.0_f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let mut want = 0.0;
                        for mu in 0..nbf {
                            for nu in 0..nbf {
                                for la in 0..nbf {
                                    for si in 0..nbf {
                                        want += ca.get(mu, p)
                                            * ca.get(nu, q)
                                            * cb.get(la, r)
                                            * cb.get(si, s)
                                            * eri[((mu * nbf + nu) * nbf + la) * nbf + si];
                                    }
                                }
                            }
                        }
                        worst = worst.max((mixed[((p * n + q) * n + r) * n + s] - want).abs());
                    }
                }
            }
        }
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// The sorted blocks are antisymmetric in the bra pair and in the ket
    /// pair as spin-orbital quantities, and a mixed-spin element is the one
    /// chemists' integral it should be.
    #[test]
    fn the_blocks_are_antisymmetrised_integrals() {
        let ctx = Ctx::new();
        let (nbf, n) = (4, 4);
        let eri = integrals(nbf);
        let (ca, cb) = (coefficients(nbf, n, 0.2), coefficients(nbf, n, 1.9));
        let (a, b) = (row_major(&ca), row_major(&cb));
        let mo = Transformed {
            n,
            alpha_alpha: transform(&ctx, &eri, nbf, n, &a, &a).expect("aa"),
            beta_beta: transform(&ctx, &eri, nbf, n, &b, &b).expect("bb"),
            alpha_beta: transform(&ctx, &eri, nbf, n, &a, &b).expect("ab"),
        };
        let spaces = Spaces {
            o: [2, 1],
            v: [2, 3],
        };
        let oovv = mo
            .gather(&ctx, &spaces, *b"oovv", &conserving())
            .expect("blocks");
        assert_eq!(oovv.iter().count(), 6);

        // ⟨i_α j_β ‖ a_α b_β⟩ = (ia|jb) with (ia) α and (jb) β.
        let mixed = oovv.get(ABAB).expect("mixed");
        let (i, j, x, y) = (1, 0, 1, 2);
        let want = mo.alpha_beta[((i * n + (2 + x)) * n + j) * n + (1 + y)];
        assert_eq!(mixed.at4(i, j, x, y).to_bits(), want.to_bits());
        // Its image with the ket exchanged is the negative.
        let image = oovv.get(0b0110).expect("image");
        assert_eq!(image.at4(i, j, y, x).to_bits(), (-want).to_bits());
        // And with the bra exchanged too, itself.
        let image = oovv.get(0b0101).expect("image");
        assert_eq!(image.at4(j, i, y, x).to_bits(), want.to_bits());

        // Same spin: ⟨ij‖ab⟩ = (ia|jb) − (ib|ja), antisymmetric both ways.
        let same = oovv.get(AAAA).expect("same");
        let direct =
            |p: usize, q: usize, r: usize, s: usize| mo.alpha_alpha[((p * n + q) * n + r) * n + s];
        let want = direct(0, 2, 1, 3) - direct(0, 3, 1, 2);
        assert!((same.at4(0, 1, 0, 1) - want).abs() < 1e-15);
        assert!((same.at4(1, 0, 0, 1) + want).abs() < 1e-12);
        assert!((same.at4(0, 1, 1, 0) + want).abs() < 1e-15);
        assert!(want.abs() > 1e-3);
    }
}
