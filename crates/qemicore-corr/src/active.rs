//! Active-space selection and the core-embedded Hamiltonian.
//!
//! A quantum ground-state energy is exact only within its active space, so
//! the space is a decision with a cost — the qubits and the one-norm it sets —
//! and an error — the correlation left outside it. This module makes the
//! decision deterministically and produces the Hamiltonian the estimate
//! consumes:
//!
//! * [`window`] takes the `n` electrons and `m` orbitals nearest the Fermi
//!   level in the canonical orbitals: `n/2` highest occupied and `m − n/2`
//!   lowest virtual. Cheap, and what a caller means by CAS(n, m).
//! * [`window_open`] is the same window over a restricted open-shell
//!   reference: every singly occupied orbital is active, only doubly occupied
//!   ones are core, and the `(α, β)` sector is returned with the space.
//! * [`natural_orbitals`] diagonalises the unrelaxed MP2 one-particle density
//!   in its occupied and virtual blocks; [`by_occupation`] then takes the
//!   occupied naturals with the *smallest* occupation and the virtual ones
//!   with the *largest*, which are the orbitals correlation actually moves
//!   electrons between. Same `(n, m)`, better orbitals, one MP2 dearer.
//! * [`uno`] diagonalises the charge density of an unrestricted
//!   Hartree–Fock determinant and takes its fractionally occupied natural
//!   orbitals — the rule an open-shell or symmetry-broken reference can use
//!   — and judges any selection among natural orbitals by the occupations
//!   it leaves out.
//! * [`hamiltonian`] projects the full Hamiltonian onto the space: the core
//!   orbitals' mean field enters the active one-body term,
//!   `h′_pq = h_pq + Σ_c [2(pq|cc) − (pc|cq)]`, and their energy
//!   `E_core = Σ_c 2h_cc + Σ_cd [2(cc|dd) − (cd|dc)]` is reported apart, so
//!   an energy solved inside the space plus `E_core` plus the nuclear
//!   repulsion is the molecule's energy in that approximation.
//!   [`hamiltonian_symmetric`] is the same projection for a configuration
//!   solver, with the transformation's rounding removed from the
//!   permutational symmetry of the integrals where a diffuse basis makes it
//!   larger than the solver accepts.
//! * [`correlation_outside`] is the MP2 correlation the canonical window does
//!   not contain — the cheap probe of what the space leaves out, and the
//!   `ε_active-space` term of the budget.
//!
//! Everything here is a pure function of its inputs in a fixed order; the
//! natural orbitals come from the same single-threaded eigensolver the SCF
//! uses.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::ao2mo;
use crate::ao2mo::symmetry::{self, IntegralSymmetry, Symmetry};

pub mod complex;
pub mod factorized;
pub mod operators;
pub mod selector;
pub mod uno;

/// Which orbitals are core, which are active, and how many electrons the
/// active ones hold. Indices are columns of the coefficient matrix the space
/// was chosen in; the discarded virtuals are everything else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveSpace {
    /// Doubly occupied orbitals folded into the mean field, ascending.
    pub core: Vec<usize>,
    /// Active orbitals, ascending.
    pub active: Vec<usize>,
    /// Electrons in the active orbitals.
    pub electrons: usize,
}

impl ActiveSpace {
    /// Active orbital count.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.active.len()
    }
}

/// The `(electrons, orbitals)` window around the Fermi level of a closed-shell
/// reference with `n_occupied` doubly occupied orbitals out of `nmo`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an odd electron count, more active
/// electrons than the reference has, more active occupied orbitals than
/// active orbitals, or a window that runs past the orbital count.
pub fn window(
    n_occupied: usize,
    nmo: usize,
    electrons: usize,
    orbitals: usize,
) -> Result<ActiveSpace> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    };
    if !electrons.is_multiple_of(2) {
        return Err(invalid(format!(
            "{electrons} active electrons is odd; a closed-shell reference holds them in pairs"
        )));
    }
    let pairs = electrons / 2;
    if pairs > n_occupied {
        return Err(invalid(format!(
            "{electrons} active electrons but the reference has {}",
            2 * n_occupied
        )));
    }
    if orbitals < pairs {
        return Err(invalid(format!(
            "{orbitals} active orbitals cannot hold {electrons} electrons"
        )));
    }
    let first = n_occupied - pairs;
    if first + orbitals > nmo {
        return Err(invalid(format!(
            "a window of {orbitals} orbitals from orbital {first} runs past the {nmo} orbitals \
             the basis has"
        )));
    }
    Ok(ActiveSpace {
        core: (0..first).collect(),
        active: (first..first + orbitals).collect(),
        electrons,
    })
}

/// A window over a restricted open-shell reference, with the spin sector its
/// electrons are in.
///
/// [`ActiveSpace`] holds one electron count because a closed shell needs no
/// more; a high-spin reference does, and the counts here are what a solver or
/// a report must be given instead of `electrons / 2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenWindow {
    /// The doubly occupied core and the active orbitals.
    pub space: ActiveSpace,
    /// Alpha electrons in the active orbitals.
    pub alpha: usize,
    /// Beta electrons in the active orbitals.
    pub beta: usize,
}

/// The `(electrons, orbitals)` window of a restricted open-shell reference
/// whose columns are `n_double` doubly occupied orbitals, then `n_single`
/// singly occupied ones, then the virtuals.
///
/// Every singly occupied orbital is active: only a doubly occupied orbital
/// has the closed-shell mean field `2J − K` that [`hamiltonian`] folds into
/// the core, so a singly occupied one cannot be folded and may not be
/// discarded. The electrons left after the singly occupied ones are pairs,
/// held by the highest doubly occupied orbitals, and the rest of the window
/// is the lowest virtuals. With `n_single = 0` this is [`window`].
///
/// Only the *class* of a column is decided by occupation. "Highest doubly
/// occupied" and "lowest virtual" are positions in the caller's column order,
/// and for a restricted open-shell reference that order is the eigenvalue
/// order of an effective Fock operator whose doubly occupied and virtual
/// blocks depend on the convention it was built with. So a window that splits
/// either class can span a different subspace, with a different folded core
/// energy and spectrum, under another convention: it does unless the split
/// falls where neither convention mixes orbitals, as between symmetry blocks.
/// A window that takes each of the two classes whole or not at all always
/// spans the same one. This function reads no orbital energy and cannot tell
/// the conventions apart: the caller records which one its columns came from.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for fewer active electrons than the
/// singly occupied orbitals hold, a remainder that is not whole pairs, more
/// pairs than the reference has doubly occupied orbitals, too few active
/// orbitals for the occupied ones, or a window that runs past the orbital
/// count.
pub fn window_open(
    n_double: usize,
    n_single: usize,
    nmo: usize,
    electrons: usize,
    orbitals: usize,
) -> Result<OpenWindow> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    };
    let Some(paired) = electrons.checked_sub(n_single) else {
        return Err(invalid(format!(
            "{electrons} active electrons but the reference has {n_single} singly occupied \
             orbitals, every one of which is active"
        )));
    };
    if !paired.is_multiple_of(2) {
        return Err(invalid(format!(
            "{electrons} active electrons leave {paired} beside the {n_single} singly occupied \
             orbitals; doubly occupied orbitals hold them in pairs"
        )));
    }
    let pairs = paired / 2;
    if pairs > n_double {
        return Err(invalid(format!(
            "{electrons} active electrons but the reference has {}",
            2 * n_double + n_single
        )));
    }
    let occupied = pairs + n_single;
    if orbitals < occupied {
        return Err(invalid(format!(
            "{orbitals} active orbitals cannot hold {pairs} pairs and {n_single} singly \
             occupied orbitals"
        )));
    }
    let first = n_double - pairs;
    if first.checked_add(orbitals).is_none_or(|end| end > nmo) {
        return Err(invalid(format!(
            "a window of {orbitals} orbitals from orbital {first} runs past the {nmo} orbitals \
             the basis has"
        )));
    }
    Ok(OpenWindow {
        space: ActiveSpace {
            core: (0..first).collect(),
            active: (first..first + orbitals).collect(),
            electrons,
        },
        alpha: occupied,
        beta: pairs,
    })
}

/// MP2 natural orbitals of a closed-shell reference: the coefficients, and
/// the occupation of each column.
#[derive(Debug, Clone)]
pub struct NaturalOrbitals {
    /// `nbf × nmo`, occupied naturals first (occupations descending within
    /// the block), then virtual naturals (occupations descending).
    pub coefficients: Matrix<f64>,
    /// Occupation of each column, in `[0, 2]`.
    pub occupations: Vec<f64>,
    /// Occupied natural count — the reference's occupied count.
    pub n_occupied: usize,
    /// The virtual naturals in canonical-virtual coordinates, one per column
    /// in the same order as the virtual columns of `coefficients`: what a
    /// frozen-natural-orbital truncation rotates the Fock operator with.
    pub virtual_rotation: Matrix<f64>,
}

/// An active space of canonical orbitals named one by one.
#[derive(Debug, Clone, PartialEq)]
pub struct Picked {
    /// The reference's own orbitals with their columns reordered: core,
    /// picked occupied, picked virtual, the remaining virtuals — each block in
    /// the reference's order. No orbital is rotated.
    pub coefficients: Matrix<f64>,
    /// The space over those columns: the window pattern.
    pub space: ActiveSpace,
    /// The reference column each column of `coefficients` is.
    pub order: Vec<usize>,
}

/// The active space of the canonical orbitals `orbitals` (columns of
/// `coefficients`, in any order) of a closed-shell reference.
///
/// Every consumer of an [`ActiveSpace`] below the selection reads a contiguous
/// core, then a contiguous active block, then the externals, which is the
/// pattern [`window`] returns. A pick that skips an orbital is put into that
/// pattern by moving columns, never by rotating them: the occupied orbitals
/// that were not picked come first, in the reference's order, then the picked
/// occupied ones, the picked virtual ones, and the remaining virtuals. The
/// determinant is the reference's, since the occupied block is permuted within
/// itself, and the active electron count is twice the picked occupied count.
///
/// A pick that is the window of its own size returns the reference's
/// coefficients unchanged, bit for bit.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty pick, a column listed twice or out
/// of range, a pick with no occupied orbital (no active electron), or a
/// reference with no occupied or no virtual orbital.
pub fn picked(coefficients: &Matrix<f64>, n_occupied: usize, orbitals: &[usize]) -> Result<Picked> {
    let nmo = coefficients.cols();
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space.picked_orbitals".into(),
        message,
    };
    if n_occupied == 0 || n_occupied > nmo {
        return Err(invalid(format!(
            "a pick is made from a reference with occupied orbitals among its {nmo}; this one              has {n_occupied}"
        )));
    }
    if orbitals.is_empty() {
        return Err(invalid(
            "a pick names at least one orbital, e.g. [4, 6]".into(),
        ));
    }
    let mut chosen = orbitals.to_vec();
    chosen.sort_unstable();
    if let Some(pair) = chosen.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(invalid(format!("orbital {} is listed twice", pair[0] + 1)));
    }
    if let Some(&beyond) = chosen.iter().find(|&&k| k >= nmo) {
        return Err(invalid(format!(
            "orbital {} is past the {nmo} orbitals the basis has",
            beyond + 1
        )));
    }
    let active_occupied = chosen.iter().filter(|&&k| k < n_occupied).count();
    if active_occupied == 0 {
        return Err(invalid(format!(
            "every picked orbital is empty (the reference's occupied orbitals are 1 to              {n_occupied}): a multireference method needs at least one active electron"
        )));
    }
    let is_picked = |k: usize| chosen.binary_search(&k).is_ok();
    let mut order: Vec<usize> = (0..n_occupied).filter(|&k| !is_picked(k)).collect();
    order.extend(chosen.iter().copied());
    order.extend((n_occupied..nmo).filter(|&k| !is_picked(k)));
    let space = window(n_occupied, nmo, 2 * active_occupied, chosen.len())?;
    let coefficients = if order.iter().enumerate().all(|(column, &k)| column == k) {
        coefficients.clone()
    } else {
        let nbf = coefficients.rows();
        let mut moved = Matrix::zeros(nbf, nmo);
        for (column, &k) in order.iter().enumerate() {
            for mu in 0..nbf {
                moved.set(mu, column, coefficients.get(mu, k));
            }
        }
        moved
    };
    Ok(Picked {
        coefficients,
        space,
        order,
    })
}

/// An active space chosen by projection onto atomic orbitals (AVAS).
#[derive(Debug, Clone)]
pub struct Avas {
    /// The rotated orbitals: core, active occupied, active virtual, inactive
    /// virtual, in that order — the occupied and virtual blocks each rotated
    /// among themselves, so the reference is unchanged.
    pub coefficients: Matrix<f64>,
    /// The space over those columns.
    pub space: ActiveSpace,
    /// Each active orbital's overlap with the span of the chosen atomic
    /// orbitals, in `[0, 1]`, in the order of `space.active`.
    pub projections: Vec<f64>,
    /// The threshold that decided.
    pub threshold: f64,
}

/// AVAS: the orbitals that overlap the span of chosen atomic orbitals
/// (Sayfutyarova, Sun, Chan and Knizia 2017).
///
/// With `P` the projector onto the span of the atomic functions `functions`
/// — `S_{:,A} S_{A,A}⁻¹ S_{A,:}` in the non-orthogonal basis — the occupied
/// block `C_occᵀ P C_occ` and the virtual block `C_virᵀ P C_vir` are each
/// diagonalised; an eigenvalue is that rotated orbital's overlap with the
/// chosen span, and every orbital above `threshold` is active. The rotation
/// stays within each block, so the determinant is unchanged; the active
/// electron count is twice the active occupied count.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty or out-of-range function set, a
/// threshold outside `(0, 1)`, or a threshold no orbital reaches; the
/// eigensolver's failures; [`QError::Numeric`] for a linearly dependent
/// atomic set.
pub fn avas(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    functions: &[usize],
    threshold: f64,
) -> Result<Avas> {
    let ctx = ctx.child("corr/avas");
    let nbf = overlap.rows();
    let nmo = coefficients.cols();
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    };
    if functions.is_empty() || functions.iter().any(|&f| f >= nbf) {
        return Err(invalid(format!(
            "AVAS needs atomic orbitals to project on, each one of the {nbf} functions"
        )));
    }
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(invalid(format!(
            "an AVAS threshold is an overlap strictly between 0 and 1; got {threshold}"
        )));
    }
    if coefficients.rows() != nbf || n_occupied == 0 || n_occupied >= nmo {
        return Err(invalid(format!(
            "{n_occupied} occupied of a {}×{nmo} coefficient matrix over {nbf} functions",
            coefficients.rows()
        )));
    }
    let (sc, isc) = projected_orbitals(&ctx, overlap, coefficients, functions)?;
    by_projection(&ctx, coefficients, n_occupied, threshold, &sc, &isc)
}

/// AVAS against a reference set of atomic orbitals that is not the working
/// basis: the minimal set of the published method.
///
/// `reference_overlap` is the overlap `S_AA` of the `m` reference functions
/// among themselves and `cross` their overlap `S_A,:` with the working basis
/// (`m × nbf`). The projector onto their span is `S_{:,A} S_{AA}⁻¹ S_{A,:}`
/// as in [`avas`]; only where `A` comes from differs. Projecting on working
/// functions takes every shell of an angular momentum the basis has, so the
/// space grows with the basis (`N p` in cc-pVDZ is 2p and the polarising 3p);
/// a minimal reference names `N 2p` and the same space in every basis.
///
/// # Errors
/// As [`avas`]; [`QError::InvalidInput`] when the two overlaps do not fit the
/// coefficients.
pub fn avas_reference(
    ctx: &Ctx,
    reference_overlap: &Matrix<f64>,
    cross: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    threshold: f64,
) -> Result<Avas> {
    let ctx = ctx.child("corr/avas");
    let nbf = coefficients.rows();
    let nmo = coefficients.cols();
    let m = reference_overlap.rows();
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    };
    if m == 0 || reference_overlap.cols() != m || cross.rows() != m || cross.cols() != nbf {
        return Err(invalid(format!(
            "AVAS needs reference atomic orbitals to project on: a {}×{} overlap and a {}×{} \
             cross overlap do not fit {nbf} functions",
            reference_overlap.rows(),
            reference_overlap.cols(),
            cross.rows(),
            cross.cols()
        )));
    }
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(invalid(format!(
            "an AVAS threshold is an overlap strictly between 0 and 1; got {threshold}"
        )));
    }
    if n_occupied == 0 || n_occupied >= nmo {
        return Err(invalid(format!(
            "{n_occupied} occupied of a {nbf}×{nmo} coefficient matrix"
        )));
    }
    let inverse = inverse_metric(&ctx, reference_overlap)?;
    let mut sc = Matrix::zeros(m, nmo);
    for p in 0..m {
        for k in 0..nmo {
            let mut acc = 0.0;
            for nu in 0..nbf {
                acc += cross.get(p, nu) * coefficients.get(nu, k);
            }
            sc.set(p, k, acc);
        }
    }
    let isc = inverse.matmul(&sc)?;
    by_projection(&ctx, coefficients, n_occupied, threshold, &sc, &isc)
}

/// The selection both AVAS forms share, from the two factors `S_{A,:} C` and
/// `S_{A,A}⁻¹ S_{A,:} C` of every block of `Cᵀ P C`.
fn by_projection(
    ctx: &Ctx,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    threshold: f64,
    sc: &Matrix<f64>,
    isc: &Matrix<f64>,
) -> Result<Avas> {
    let nbf = coefficients.rows();
    let nmo = coefficients.cols();
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    };
    let m = sc.rows();
    // The block matrices `C_bᵀ P C_b = (S_{A,:} C_b)ᵀ S_{A,A}⁻¹ (S_{A,:} C_b)`.
    let block = |range: std::ops::Range<usize>| -> Matrix<f64> {
        let n = range.len();
        let mut out = Matrix::zeros(n, n);
        for (i, ki) in range.clone().enumerate() {
            for (j, kj) in range.clone().enumerate() {
                let mut acc = 0.0;
                for p in 0..m {
                    acc += sc.get(p, ki) * isc.get(p, kj);
                }
                out.set(i, j, acc);
            }
        }
        out
    };
    let (occ_values, occ_vectors) = linalg::eigh(ctx, &block(0..n_occupied))?;
    let (vir_values, vir_vectors) = linalg::eigh(ctx, &block(n_occupied..nmo))?;
    let nvir = nmo - n_occupied;
    // `eigh` sorts ascending: the occupied block goes core (small) then
    // active (large, descending); the virtual block active (large,
    // descending) then inactive.
    let active_occ = occ_values.iter().filter(|&&v| v > threshold).count();
    let active_vir = vir_values.iter().filter(|&&v| v > threshold).count();
    if active_occ + active_vir == 0 {
        return Err(invalid(format!(
            "no orbital overlaps the chosen atomic orbitals above {threshold}; the largest \
             overlaps are {:.3} (occupied) and {:.3} (virtual)",
            occ_values.last().copied().unwrap_or(0.0),
            vir_values.last().copied().unwrap_or(0.0)
        )));
    }
    let n_core = n_occupied - active_occ;
    let mut out = Matrix::zeros(nbf, nmo);
    let mut projections = Vec::with_capacity(active_occ + active_vir);
    let mut column = 0;
    let place = |source_offset: usize,
                 vectors: &Matrix<f64>,
                 k: usize,
                 out: &mut Matrix<f64>,
                 column: &mut usize| {
        let n = vectors.rows();
        for mu in 0..nbf {
            let mut acc = 0.0;
            for a in 0..n {
                acc += coefficients.get(mu, source_offset + a) * vectors.get(a, k);
            }
            out.set(mu, *column, acc);
        }
        *column += 1;
    };
    for k in 0..n_core {
        place(0, &occ_vectors, k, &mut out, &mut column);
    }
    for k in (n_core..n_occupied).rev() {
        place(0, &occ_vectors, k, &mut out, &mut column);
        projections.push(occ_values[k]);
    }
    for k in (nvir - active_vir..nvir).rev() {
        place(n_occupied, &vir_vectors, k, &mut out, &mut column);
        projections.push(vir_values[k]);
    }
    for k in 0..nvir - active_vir {
        place(n_occupied, &vir_vectors, k, &mut out, &mut column);
    }
    Ok(Avas {
        coefficients: out,
        space: ActiveSpace {
            core: (0..n_core).collect(),
            active: (n_core..n_core + active_occ + active_vir).collect(),
            electrons: 2 * active_occ,
        },
        projections,
        threshold,
    })
}

/// `S_{A,:} C` and `S_{A,A}⁻¹ S_{A,:} C` over the chosen functions `A`, the
/// two factors every block of `Cᵀ P C` is a product of; the inverse is taken
/// through the spectrum of `S_{A,A}` and refused when it is singular.
fn projected_orbitals(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    functions: &[usize],
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let nbf = overlap.rows();
    let nmo = coefficients.cols();
    let m = functions.len();
    let mut s_aa = Matrix::zeros(m, m);
    for (p, &mu) in functions.iter().enumerate() {
        for (q, &nu) in functions.iter().enumerate() {
            s_aa.set(p, q, overlap.get(mu, nu));
        }
    }
    let inverse = inverse_metric(ctx, &s_aa)?;
    let mut sc = Matrix::zeros(m, nmo);
    for (p, &mu) in functions.iter().enumerate() {
        for k in 0..nmo {
            let mut acc = 0.0;
            for nu in 0..nbf {
                acc += overlap.get(mu, nu) * coefficients.get(nu, k);
            }
            sc.set(p, k, acc);
        }
    }
    let isc = inverse.matmul(&sc)?;
    Ok((sc, isc))
}

/// `S_{A,A}⁻¹` through the spectrum of `S_{A,A}`, refused when it is singular.
fn inverse_metric(ctx: &Ctx, s_aa: &Matrix<f64>) -> Result<Matrix<f64>> {
    let m = s_aa.rows();
    let (values, vectors) = linalg::eigh(ctx, s_aa)?;
    if values.iter().any(|&v| v < 1e-10) {
        return Err(QError::Numeric {
            operation: "active::avas".into(),
            message: "the chosen atomic orbitals are linearly dependent".into(),
        });
    }
    let mut inverse = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            let mut acc = 0.0;
            for (k, &value) in values.iter().enumerate() {
                acc += vectors.get(p, k) * vectors.get(q, k) / value;
            }
            inverse.set(p, q, acc);
        }
    }
    Ok(inverse)
}

/// The MP2 natural orbitals from the unrelaxed one-particle density.
///
/// With `t_ij^ab = (ia|jb)/Δ`, the occupied and virtual blocks of the
/// spin-summed density are
///
/// ```text
/// P_ij = 2δ_ij − 2 Σ_kab t_ik^ab (2 t_jk^ab − t_jk^ba)
/// P_ab =        2 Σ_ijc t_ij^ac (2 t_ij^bc − t_ij^cb)
/// ```
///
/// whose traces cancel against each other so the total stays at the electron
/// count. Each block is diagonalised on its own, which keeps the
/// occupied–virtual separation a reference needs; the naturals are the
/// canonical orbitals rotated within each block.
///
/// # Errors
/// As the MP2 transform: an inconsistent reference, an inverted gap, or an
/// intermediate over the memory budget.
pub fn natural_orbitals(
    ctx: &Ctx,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    n_occupied: usize,
) -> Result<NaturalOrbitals> {
    let ctx = ctx.child("corr/natural");
    let nmo = coefficients.cols();
    if orbital_energies.len() != nmo || n_occupied == 0 || n_occupied >= nmo {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "{n_occupied} occupied of {nmo} orbitals with {} energies is not a reference \
                 the natural orbitals can be built from",
                orbital_energies.len()
            ),
        });
    }
    let g = ao2mo::occupied_virtual(&ctx, eri, coefficients, n_occupied, 0)?;
    natural_orbitals_from(&ctx, &g, coefficients, orbital_energies, n_occupied, 0)
}

/// [`natural_orbitals`] from an already transformed `(ia|jb)` block, exact or
/// fitted, with `frozen` core orbitals left out of the correlation and kept
/// as they are at the front of the result with occupation two.
///
/// # Errors
/// As [`natural_orbitals`].
pub fn natural_orbitals_from(
    ctx: &Ctx,
    g: &ao2mo::OvOv,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    n_occupied: usize,
    frozen: usize,
) -> Result<NaturalOrbitals> {
    let nmo = coefficients.cols();
    let (nocc, nvir) = (g.nocc, g.nvir);
    if frozen.checked_add(nocc) != Some(n_occupied)
        || n_occupied.checked_add(nvir) != Some(nmo)
        || orbital_energies.len() != nmo
        || g.nocc_ket != nocc
        || g.nvir_ket != nvir
        || nocc.checked_mul(nvir).and_then(|n| n.checked_mul(n)) != Some(g.data.len())
    {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "a {nocc}×{nvir} transform with {frozen} frozen does not match {n_occupied} \
                 occupied of {nmo} orbitals"
            ),
        });
    }
    natural_orbitals_with(
        ctx,
        coefficients,
        orbital_energies,
        n_occupied,
        frozen,
        |i, a, j, b| g.get(i, a, j, b),
    )
}

/// Build the same MP2 density from an integral accessor, so a factorized
/// reference need not allocate even the occupied/virtual integral block.
#[allow(
    clippy::too_many_lines,
    reason = "the density blocks and rotation are one derivation"
)]
fn natural_orbitals_with(
    ctx: &Ctx,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    n_occupied: usize,
    frozen: usize,
    integral: impl Fn(usize, usize, usize, usize) -> f64,
) -> Result<NaturalOrbitals> {
    let nmo = coefficients.cols();
    if frozen > n_occupied || n_occupied > nmo || orbital_energies.len() != nmo {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: "inconsistent occupied/virtual reference dimensions".into(),
        });
    }
    ctx.check_cancelled()?;
    let (nocc, nvir) = (n_occupied - frozen, nmo - n_occupied);
    let (occ_e, vir_e) = (
        &orbital_energies[frozen..n_occupied],
        &orbital_energies[n_occupied..],
    );
    // Amplitudes, `t[((i·nocc + j)·nvir + a)·nvir + b]`.
    let amplitudes = nocc
        .checked_mul(nvir)
        .and_then(|n| n.checked_mul(n))
        .ok_or_else(|| QError::InvalidInput {
            field: "corr.reference".into(),
            message: "amplitude dimensions overflow".into(),
        })?;
    let bytes = (amplitudes as u64).saturating_mul(8);
    ctx.memory().check(bytes)?;
    let _memory = qemicore_tensor::workspace::Reservation::new(ctx, bytes)?;
    let mut t = vec![0.0; amplitudes];
    for i in 0..nocc {
        ctx.check_cancelled()?;
        for j in 0..nocc {
            ctx.check_cancelled()?;
            for a in 0..nvir {
                for b in 0..nvir {
                    let denominator = occ_e[i] + occ_e[j] - vir_e[a] - vir_e[b];
                    if !denominator.is_finite() || denominator >= 0.0 {
                        return Err(QError::Numeric {
                            operation: "natural_orbitals".into(),
                            message: format!(
                                "orbital energy denominator {denominator:.6e} is not negative for \
                                 (i={i}, j={j}, a={a}, b={b}); the reference is not a ground state"
                            ),
                        });
                    }
                    t[((i * nocc + j) * nvir + a) * nvir + b] = integral(i, a, j, b) / denominator;
                }
            }
        }
    }
    let amp = |i: usize, j: usize, a: usize, b: usize| t[((i * nocc + j) * nvir + a) * nvir + b];

    // Virtual block.
    let mut p_vir = Matrix::zeros(nvir, nvir);
    for a in 0..nvir {
        ctx.check_cancelled()?;
        for b in 0..=a {
            let mut acc = 0.0;
            for i in 0..nocc {
                for j in 0..nocc {
                    for c in 0..nvir {
                        acc += amp(i, j, a, c) * (2.0 * amp(i, j, b, c) - amp(i, j, c, b));
                    }
                }
            }
            p_vir.set(a, b, 2.0 * acc);
            p_vir.set(b, a, 2.0 * acc);
        }
    }
    // Occupied block.
    let mut p_occ = Matrix::zeros(nocc, nocc);
    for i in 0..nocc {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let mut acc = 0.0;
            for k in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        acc += amp(i, k, a, b) * (2.0 * amp(j, k, a, b) - amp(j, k, b, a));
                    }
                }
            }
            let value = if i == j { 2.0 } else { 0.0 } - 2.0 * acc;
            p_occ.set(i, j, value);
            p_occ.set(j, i, value);
        }
    }

    // Diagonalise each block; `eigh` sorts ascending, and the naturals are
    // wanted with occupation descending.
    let (occ_values, occ_vectors) = linalg::eigh(ctx, &p_occ)?;
    let (vir_values, vir_vectors) = linalg::eigh(ctx, &p_vir)?;
    let nbf = coefficients.rows();
    let mut out = Matrix::zeros(nbf, nmo);
    let mut occupations = Vec::with_capacity(nmo);
    for c in 0..frozen {
        for mu in 0..nbf {
            out.set(mu, c, coefficients.get(mu, c));
        }
        occupations.push(2.0);
    }
    for (slot, k) in (0..nocc).rev().enumerate() {
        for mu in 0..nbf {
            let mut acc = 0.0;
            for i in 0..nocc {
                acc += coefficients.get(mu, frozen + i) * occ_vectors.get(i, k);
            }
            out.set(mu, frozen + slot, acc);
        }
        occupations.push(occ_values[k]);
    }
    let mut virtual_rotation = Matrix::zeros(nvir, nvir);
    for (slot, k) in (0..nvir).rev().enumerate() {
        for a in 0..nvir {
            virtual_rotation.set(a, slot, vir_vectors.get(a, k));
        }
        for mu in 0..nbf {
            let mut acc = 0.0;
            for a in 0..nvir {
                acc += coefficients.get(mu, n_occupied + a) * vir_vectors.get(a, k);
            }
            out.set(mu, n_occupied + slot, acc);
        }
        occupations.push(vir_values[k]);
    }
    Ok(NaturalOrbitals {
        coefficients: out,
        occupations,
        n_occupied,
        virtual_rotation,
    })
}

/// The `(electrons, orbitals)` space among natural orbitals: the `n/2`
/// occupied naturals with the smallest occupation and the `m − n/2` virtual
/// naturals with the largest. Indices refer to [`NaturalOrbitals::coefficients`].
///
/// # Errors
/// As [`window`].
pub fn by_occupation(
    natural: &NaturalOrbitals,
    electrons: usize,
    orbitals: usize,
) -> Result<ActiveSpace> {
    // The naturals are ordered occupied-descending then virtual-descending,
    // so the wanted ones are the last `n/2` occupied and the first `m − n/2`
    // virtual: exactly the canonical window's index pattern.
    window(
        natural.n_occupied,
        natural.coefficients.cols(),
        electrons,
        orbitals,
    )
}

/// Single-orbital entropies from natural occupations.
///
/// The von Neumann entropy of one spatial orbital's reduced state, whose four
/// configurations — empty, spin-up, spin-down, doubly occupied — are given
/// the weights an uncorrelated pair of spins with occupation `p = n/2` each
/// would have: `(1−p)²`, `p(1−p)`, `p(1−p)`, `p²`. That is the approximation
/// natural occupations can support; the entropies Stein and Reiher select
/// with (J. Chem. Theory Comput. 12, 1760 (2016)) come from a DMRG wave
/// function and carry the correlation between spins that this form drops.
/// Zero for an orbital that is empty or full, `ln 4` at half filling.
#[must_use]
pub fn single_orbital_entropies(occupations: &[f64]) -> Vec<f64> {
    occupations
        .iter()
        .map(|&n| {
            let p = (n / 2.0).clamp(0.0, 1.0);
            let weights = [(1.0 - p) * (1.0 - p), p * (1.0 - p), p * (1.0 - p), p * p];
            -weights
                .iter()
                .filter(|&&w| w > 0.0)
                .map(|&w| w * w.ln())
                .sum::<f64>()
        })
        .collect()
}

/// The space of every natural orbital whose single-orbital entropy is at
/// least `fraction` of the largest — Stein and Reiher's selection rule, with
/// the entropies of [`single_orbital_entropies`]. The electron count is twice
/// the occupied naturals chosen; the occupied naturals left out are the core.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a fraction outside `(0, 1)`, and
/// [`QError::Numeric`] if no orbital carries any entropy, which no correlated
/// density gives and which would otherwise select every orbital.
pub fn by_entropy(natural: &NaturalOrbitals, fraction: f64) -> Result<(ActiveSpace, Vec<f64>)> {
    if !(fraction > 0.0 && fraction < 1.0) {
        return Err(QError::InvalidInput {
            field: "task.active_space.threshold".into(),
            message: format!(
                "an entropy threshold is a fraction of the largest single-orbital entropy, strictly between 0 and 1; got {fraction}"
            ),
        });
    }
    let entropies = single_orbital_entropies(&natural.occupations);
    let largest = entropies.iter().copied().fold(0.0_f64, f64::max);
    if largest <= 0.0 || largest.is_nan() {
        return Err(QError::Numeric {
            operation: "active space by entropy".into(),
            message: "every natural orbital is exactly empty or full, so no orbital is entangled and the rule would select all or none".into(),
        });
    }
    let cutoff = fraction * largest;
    let active: Vec<usize> = (0..entropies.len())
        .filter(|&k| entropies[k] >= cutoff)
        .collect();
    let core: Vec<usize> = (0..natural.n_occupied)
        .filter(|k| !active.contains(k))
        .collect();
    let electrons = 2 * active.iter().filter(|&&k| k < natural.n_occupied).count();
    let chosen = active.iter().map(|&k| entropies[k]).collect();
    Ok((
        ActiveSpace {
            core,
            active,
            electrons,
        },
        chosen,
    ))
}

/// The Hamiltonian over an active space, with the core folded in.
#[derive(Debug, Clone)]
pub struct ActiveHamiltonian {
    /// `h′_pq` over the active orbitals, `m × m`.
    pub one_body: Matrix<f64>,
    /// `(pq|rs)` over the active orbitals, `m⁴` flat, chemists' notation.
    pub two_body: Vec<f64>,
    /// The core orbitals' electronic energy: `Σ_c 2h_cc + Σ_cd [2(cc|dd) − (cd|dc)]`.
    pub core_energy: f64,
}

/// Project the Hamiltonian onto `space`, in the orbitals of `coefficients`.
///
/// Only the core and active columns are transformed — `(c + m)⁴` integrals
/// rather than `nmo⁴` — which is where the saving of a small space begins.
///
/// The arrays are what the transformation computed. In a basis with diffuse
/// functions its rounding leaves the permutation images of an integral
/// unequal by more than [`crate::casci`] accepts; a caller that hands the
/// result to a configuration solver wants [`hamiltonian_symmetric`].
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the space names an orbital the matrix
/// does not have, and propagates the transform's failures.
pub fn hamiltonian(
    ctx: &Ctx,
    h_core: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<ActiveHamiltonian> {
    let sub = occupied_columns(coefficients, space)?;
    let full = ao2mo::full(ctx, eri, &sub)?;
    let h = ao2mo::one_electron(h_core, &sub)?;
    Ok(fold_core(&h, &full, space.core.len(), space.active.len()))
}

/// The core then the active columns of `coefficients`, as one matrix.
fn occupied_columns(coefficients: &Matrix<f64>, space: &ActiveSpace) -> Result<Matrix<f64>> {
    let nmo = coefficients.cols();
    if space.core.iter().chain(&space.active).any(|&k| k >= nmo) {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: format!("the space names an orbital beyond the {nmo} available"),
        });
    }
    let nbf = coefficients.rows();
    let columns: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
    let mut sub = Matrix::zeros(nbf, columns.len());
    for (slot, &k) in columns.iter().enumerate() {
        for mu in 0..nbf {
            sub.set(mu, slot, coefficients.get(mu, k));
        }
    }
    Ok(sub)
}

/// Fold `nc` core orbitals into the `m` active ones that follow them, from
/// integrals over both.
fn fold_core(h: &Matrix<f64>, full: &[f64], nc: usize, m: usize) -> ActiveHamiltonian {
    let n = nc + m;
    let at = |p: usize, q: usize, r: usize, s: usize| full[((p * n + q) * n + r) * n + s];

    let mut core_energy = 0.0;
    for c in 0..nc {
        core_energy += 2.0 * h.get(c, c);
        for d in 0..nc {
            core_energy += 2.0 * at(c, c, d, d) - at(c, d, d, c);
        }
    }
    let mut one_body = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            let (pp, qq) = (nc + p, nc + q);
            let mut value = h.get(pp, qq);
            for c in 0..nc {
                value += 2.0 * at(pp, qq, c, c) - at(pp, c, c, qq);
            }
            one_body.set(p, q, value);
        }
    }
    let mut two_body = vec![0.0; m * m * m * m];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    two_body[((p * m + q) * m + r) * m + s] = at(nc + p, nc + q, nc + r, nc + s);
                }
            }
        }
    }
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    }
}

/// [`hamiltonian`] for a configuration solver: the same projection, with the
/// transformation's rounding removed from the permutational symmetry of the
/// result when — and only when — the solver would otherwise refuse it.
///
/// [`crate::casci::run`], [`crate::sci::run`] and everything built on them
/// require `h′_pq = h′_qp` and the eight images of `(pq|rs)` equal to
/// [`ao2mo::symmetry::TOLERANCE`] of the largest element. If the projection
/// satisfies that, it is returned exactly as [`hamiltonian`] returns it, bit
/// for bit. If it does not, both transformed arrays are tested against the
/// derived rounding bound of the transformation ([`ao2mo::symmetry`]) and,
/// when the source integrals are themselves symmetric and every difference
/// is within the bound, replaced by the mean of their images before the core
/// is folded: the result is then exactly symmetric and within that bound of
/// the unsymmetrised one. Otherwise the projection is returned untouched and
/// the solver refuses it by name, as before. The record says which happened;
/// its defects are those of the active two-electron block and of the folded
/// one-electron matrix as the transformation left them.
///
/// # Errors
/// As [`hamiltonian`], and the failures of the symmetry scan.
pub fn hamiltonian_symmetric(
    ctx: &Ctx,
    h_core: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<(ActiveHamiltonian, IntegralSymmetry)> {
    let sub = occupied_columns(coefficients, space)?;
    let (nc, m) = (space.core.len(), space.active.len());
    let mut full = ao2mo::full(ctx, eri, &sub)?;
    let mut h = ao2mo::one_electron(h_core, &sub)?;
    let plain = fold_core(&h, &full, nc, m);
    let one = symmetry::defect_one(&plain.one_body);
    let two = symmetry::defect(ctx, &plain.two_body, m, 0..m)?;
    if one.accepted() && two.accepted() {
        let record = IntegralSymmetry {
            one_body: Symmetry::untouched(one),
            two_body: Symmetry::untouched(two),
        };
        return Ok((plain, record));
    }
    let one_outcome = symmetry::symmetrise_one(h_core, &sub, &mut h)?;
    let two_outcome = symmetry::symmetrise(ctx, eri, &sub, &mut full)?;
    let mut record = IntegralSymmetry {
        one_body: Symmetry::of(one, one_outcome),
        two_body: Symmetry::of(two, two_outcome),
    };
    if record.one_body.symmetrised && record.two_body.symmetrised {
        return Ok((fold_core(&h, &full, nc, m), record));
    }
    // Whole or not at all: one array that is not roundoff leaves both as
    // the transformation made them.
    record.one_body.symmetrised = false;
    record.two_body.symmetrised = false;
    Ok((plain, record))
}

/// The MP2 correlation energy outside a canonical window: the whole MP2
/// correlation minus the part with all four indices active.
///
/// The cheap probe of what the space leaves out, for the `ε_active-space`
/// term. Defined for the canonical orbitals the amplitudes are built in; for a
/// rotated space of the same `(n, m)` it is only the diagnostic for the
/// canonical window of that size. It is not a truncation bound or a guarantee
/// that natural orbitals capture at least as much correlation.
///
/// # Errors
/// Refuses inconsistent reference dimensions, nonfinite inputs, nonnegative
/// or nonfinite denominators and nonfinite diagnostic arithmetic. Propagates
/// transform, memory and cancellation failures.
pub fn correlation_outside(
    ctx: &Ctx,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    n_occupied: usize,
    space: &ActiveSpace,
) -> Result<f64> {
    let ctx = ctx.child("corr/outside");
    ctx.check_cancelled()?;
    if orbital_energies.len() != coefficients.cols()
        || n_occupied > coefficients.cols()
        || orbital_energies.iter().any(|x| !x.is_finite())
        || !coefficients.all_finite()
        || eri.iter().any(|x| !x.is_finite())
    {
        return Err(QError::InvalidInput {
            field: "active.correlation_outside".into(),
            message: "require finite integrals, coefficients and matching canonical energies, with an occupied count within the orbital dimension".into(),
        });
    }
    let g = ao2mo::occupied_virtual(&ctx, eri, coefficients, n_occupied, 0)?;
    let (nocc, nvir) = (g.nocc, g.nvir);
    let (occ_e, vir_e) = (
        &orbital_energies[..n_occupied],
        &orbital_energies[n_occupied..],
    );
    let active_occ = |i: usize| space.active.contains(&i);
    let active_vir = |a: usize| space.active.contains(&(n_occupied + a));
    let mut total = 0.0;
    let mut inside = 0.0;
    for i in 0..nocc {
        ctx.check_cancelled()?;
        for j in 0..nocc {
            ctx.check_cancelled()?;
            for a in 0..nvir {
                for b in 0..nvir {
                    let denominator = occ_e[i] + occ_e[j] - vir_e[a] - vir_e[b];
                    if !denominator.is_finite() || denominator >= 0.0 {
                        return Err(QError::Numeric {
                            operation: "correlation_outside".into(),
                            message: "the reference is not a finite, gapped ground state".into(),
                        });
                    }
                    let direct = g.get(i, a, j, b);
                    let term =
                        finite_outside(direct * (2.0 * direct - g.get(i, b, j, a)) / denominator)?;
                    total = finite_outside(total + term)?;
                    if active_occ(i) && active_occ(j) && active_vir(a) && active_vir(b) {
                        inside = finite_outside(inside + term)?;
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    finite_outside(total - inside)
}

fn finite_outside(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "correlation_outside".into(),
            message: "nonfinite MP2 diagnostic arithmetic".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mp2;
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::{ScfSettings, rhf};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    fn reference(
        basis_name: &str,
    ) -> (
        Ctx,
        Molecule,
        BasisSet,
        Vec<f64>,
        Matrix<f64>,
        rhf::RhfResult,
    ) {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        let engine = MdEngine::new();
        let eri = engine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let kinetic = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .expect("t");
        let nuclear = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .expect("v");
        let h_core = kinetic.axpy(1.0, &nuclear).expect("h");
        let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
        (ctx, mol, basis, eri, h_core, scf)
    }

    /// The window's bookkeeping, and its refusals by field.
    #[test]
    fn the_window_is_what_cas_means() {
        let space = window(5, 7, 4, 4).expect("window");
        assert_eq!(space.core, vec![0, 1, 2]);
        assert_eq!(space.active, vec![3, 4, 5, 6]);
        assert_eq!(space.electrons, 4);
        for (electrons, orbitals) in [(3, 4), (12, 6), (4, 1), (4, 5)] {
            let err = window(5, 7, electrons, orbitals).expect_err("refused");
            assert_eq!(err.code(), "INVALID_INPUT", "({electrons}, {orbitals})");
        }
    }

    /// A pick is the reference's orbitals with columns moved into the window
    /// pattern: unpicked occupied, picked occupied, picked virtual, the rest.
    ///
    /// Seven orbitals, five occupied. Picking orbitals 2 and 6 (zero-based 1
    /// and 5) makes the other four occupied the core, in their own order, and
    /// puts the pair in the window `CAS(2,2)` would take.
    #[test]
    fn a_pick_moves_columns_into_the_window_pattern() {
        let (nbf, nmo) = (3, 7);
        let mut c = Matrix::zeros(nbf, nmo);
        for mu in 0..nbf {
            for k in 0..nmo {
                // Every entry names its own row and column.
                c.set(mu, k, (10 * (mu + 1) + k) as f64);
            }
        }
        let chosen = picked(&c, 5, &[5, 1]).expect("pick");
        assert_eq!(chosen.order, vec![0, 2, 3, 4, 1, 5, 6]);
        assert_eq!(chosen.space, window(5, 7, 2, 2).expect("window"));
        for (column, &k) in chosen.order.iter().enumerate() {
            for mu in 0..nbf {
                assert_eq!(
                    chosen.coefficients.get(mu, column).to_bits(),
                    c.get(mu, k).to_bits()
                );
            }
        }
        // Two occupied and one virtual: four electrons in three orbitals.
        let chosen = picked(&c, 5, &[6, 0, 3]).expect("pick");
        assert_eq!(chosen.order, vec![1, 2, 4, 0, 3, 6, 5]);
        assert_eq!(chosen.space, window(5, 7, 4, 3).expect("window"));
        // Occupied orbitals only: a full shell, as the window allows.
        let chosen = picked(&c, 5, &[2, 4]).expect("pick");
        assert_eq!(chosen.order, vec![0, 1, 3, 2, 4, 5, 6]);
        assert_eq!(chosen.space.electrons, 4);
    }

    /// A pick that is the window of its size is the reference, to the bit:
    /// the job it starts is the window job.
    #[test]
    fn a_pick_that_is_the_window_changes_nothing() {
        let (_, _, _, _, _, scf) = reference("STO-3G");
        let nmo = scf.coefficients.cols();
        for (electrons, orbitals) in [(2, 2), (4, 4), (6, 5), (2, 1)] {
            let space = window(scf.n_occupied, nmo, electrons, orbitals).expect("window");
            // In any order: the pick is a set.
            let mut listed = space.active.clone();
            listed.reverse();
            let chosen = picked(&scf.coefficients, scf.n_occupied, &listed).expect("pick");
            assert_eq!(chosen.space, space, "({electrons}, {orbitals})");
            assert_eq!(chosen.order, (0..nmo).collect::<Vec<_>>());
            assert_eq!(chosen.coefficients.as_slice(), scf.coefficients.as_slice());
        }
    }

    /// The reference determinant is in the space whatever is picked: the
    /// core and the picked occupied orbitals are the occupied orbitals, so the
    /// determinant's energy in the folded Hamiltonian is the SCF's own.
    #[test]
    fn the_reference_determinant_survives_a_pick() {
        let (ctx, _, _, eri, h_core, scf) = reference("STO-3G");
        for listed in [vec![3, 5], vec![1, 4, 6], vec![2, 5, 6], vec![0, 6]] {
            let chosen = picked(&scf.coefficients, scf.n_occupied, &listed).expect("pick");
            let h = hamiltonian(&ctx, &h_core, &eri, &chosen.coefficients, &chosen.space)
                .expect("hamiltonian");
            let pairs = chosen.space.electrons / 2;
            let m = chosen.space.orbitals();
            let mut energy = h.core_energy;
            for i in 0..pairs {
                energy += 2.0 * h.one_body.get(i, i);
                for j in 0..pairs {
                    let coulomb = h.two_body[((i * m + i) * m + j) * m + j];
                    let exchange = h.two_body[((i * m + j) * m + j) * m + i];
                    energy += 2.0 * coulomb - exchange;
                }
            }
            assert!(
                (energy - scf.energy_electronic).abs() < 1e-10,
                "{listed:?}: {energy} against the SCF's {}",
                scf.energy_electronic
            );
        }
    }

    /// What is not a pick is refused, naming the orbital as the job spells it.
    #[test]
    fn a_pick_is_refused_by_what_is_wrong_with_it() {
        let c = Matrix::zeros(3, 7);
        for (listed, needle) in [
            (vec![], "at least one orbital"),
            (vec![3, 3], "orbital 4 is listed twice"),
            (vec![3, 7], "orbital 8 is past the 7 orbitals"),
            (vec![5, 6], "every picked orbital is empty"),
        ] {
            let err = picked(&c, 5, &listed).expect_err("refused");
            assert_eq!(err.code(), "INVALID_INPUT", "{listed:?}");
            assert!(err.to_string().contains(needle), "{listed:?}: {err}");
        }
    }

    /// With no singly occupied orbital the open-shell window is the
    /// closed-shell one, for every admissible size; with some, they are all
    /// active, the pairs come from the top of the doubly occupied block, and
    /// the sector is counted rather than halved.
    #[test]
    fn the_open_window_keeps_every_singly_occupied_orbital() {
        for (electrons, orbitals) in [(2, 1), (2, 2), (4, 4), (10, 5), (10, 7), (6, 5)] {
            let open = window_open(5, 0, 7, electrons, orbitals).expect("open");
            assert_eq!(
                open.space,
                window(5, 7, electrons, orbitals).expect("closed")
            );
            assert_eq!([open.alpha, open.beta], [electrons / 2; 2]);
        }
        // Three doubly occupied, two singly occupied, three virtual.
        let open = window_open(3, 2, 8, 4, 4).expect("triplet");
        assert_eq!(open.space.core, vec![0, 1]);
        assert_eq!(open.space.active, vec![2, 3, 4, 5]);
        assert_eq!((open.space.electrons, open.alpha, open.beta), (4, 3, 1));
        // An odd count is a sector, not an error: one pair and one spin.
        let open = window_open(4, 1, 7, 3, 3).expect("doublet");
        assert_eq!(open.space.core, vec![0, 1, 2]);
        assert_eq!(open.space.active, vec![3, 4, 5]);
        assert_eq!((open.alpha, open.beta), (2, 1));
        // Only the open shell: nothing paired, every doubly occupied one core.
        let open = window_open(3, 2, 8, 2, 2).expect("open shell alone");
        assert_eq!(open.space.core, vec![0, 1, 2]);
        assert_eq!(open.space.active, vec![3, 4]);
        assert_eq!((open.alpha, open.beta), (2, 0));
        for (electrons, orbitals) in [(1, 4), (3, 4), (10, 6), (4, 2), (4, 7), (2, 6)] {
            let err = window_open(3, 2, 8, electrons, orbitals).expect_err("refused");
            assert_eq!(err.code(), "INVALID_INPUT", "({electrons}, {orbitals})");
        }
        assert!(window_open(3, 2, 8, 2, usize::MAX).is_err());
    }

    /// The high-spin determinant's energy over an active operator: alpha in
    /// the first `alpha` orbitals, beta in the first `beta`, written out from
    /// the Slater–Condon rules.
    fn determinant_energy(h: &ActiveHamiltonian, alpha: usize, beta: usize) -> f64 {
        let m = h.one_body.rows();
        let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
        let mut energy = 0.0;
        for occupied in [alpha, beta] {
            for p in 0..occupied {
                energy += h.one_body.get(p, p);
                for q in 0..occupied {
                    energy += 0.5 * (g(p, p, q, q) - g(p, q, q, p));
                }
            }
        }
        for p in 0..alpha {
            for q in 0..beta {
                energy += g(p, p, q, q);
            }
        }
        energy
    }

    /// **The open window is the ROHF determinant's own Hamiltonian**: for a
    /// doublet and a triplet, in both effective-Fock conventions, the folded
    /// core energy plus the high-spin determinant's expectation in the
    /// active operator plus the nuclear repulsion is the ROHF energy — for
    /// the open shell alone, for a window with a pair and a virtual, and for
    /// the whole space, where nothing is folded.
    #[test]
    fn the_open_window_reproduces_the_rohf_energy() {
        use qemicore_scf::rohf;
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        for (charge, multiplicity) in [(1, 2), (0, 3)] {
            let mol = Molecule::new(water().atoms, charge, multiplicity).expect("open shell");
            let basis = BasisSet::build("STO-3G", &mol).expect("basis");
            let eri = engine
                .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("eri");
            let one = |operator| {
                engine
                    .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                    .expect("one-electron")
            };
            let h_core = one(OneElectronOperator::Kinetic)
                .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
                .expect("h");
            for convention in [rohf::Convention::Roothaan, rohf::Convention::Davidson] {
                let scf = rohf::run_with(
                    &ctx,
                    &mol,
                    &basis,
                    &engine,
                    ScfSettings::default(),
                    convention,
                )
                .expect("rohf");
                let (n_double, n_single) = (
                    scf.occupation.beta,
                    scf.occupation.alpha - scf.occupation.beta,
                );
                let nmo = basis.n_functions();
                let all = 2 * n_double + n_single;
                for (electrons, orbitals) in [
                    (n_single, n_single),
                    (n_single + 2, n_single + 2),
                    (all, nmo),
                ] {
                    let open =
                        window_open(n_double, n_single, nmo, electrons, orbitals).expect("window");
                    assert_eq!(open.alpha - open.beta, n_single);
                    assert_eq!(open.alpha + open.beta, electrons);
                    let projected =
                        hamiltonian(&ctx, &h_core, &eri, &scf.coefficients, &open.space)
                            .expect("h");
                    let total = projected.core_energy
                        + determinant_energy(&projected, open.alpha, open.beta)
                        + mol.nuclear_repulsion().expect("nuc");
                    assert!(
                        (total - scf.energy_total).abs() < 1e-9,
                        "mult {multiplicity} {convention:?} ({electrons}, {orbitals}): \
                         {total:.12} vs ROHF {:.12}",
                        scf.energy_total
                    );
                }
            }
        }
    }

    /// **With every orbital active the projection is the identity**: the
    /// one-body term is `h`, the core energy is zero, and the two-body block
    /// is the full transform bit for bit.
    #[test]
    fn an_all_active_space_is_the_full_hamiltonian() {
        let (ctx, _, basis, eri, h_core, scf) = reference("STO-3G");
        let nmo = basis.n_functions();
        let space = window(scf.n_occupied, nmo, 2 * scf.n_occupied, nmo).expect("all");
        assert!(space.core.is_empty());
        let projected = hamiltonian(&ctx, &h_core, &eri, &scf.coefficients, &space).expect("h");
        let full = ao2mo::full(&ctx, &eri, &scf.coefficients).expect("full");
        let h = ao2mo::one_electron(&h_core, &scf.coefficients).expect("h1");
        assert_eq!(projected.core_energy.to_bits(), 0.0_f64.to_bits());
        assert_eq!(projected.two_body, full);
        assert_eq!(projected.one_body.as_slice(), h.as_slice());
    }

    /// **The core energy is the energy of the core**: with every occupied
    /// orbital core and nothing active, `E_core` plus the nuclear repulsion is
    /// the Hartree–Fock energy; and folding orbitals into the core one at a
    /// time never changes what the whole would give.
    #[test]
    fn the_core_energy_is_the_hartree_fock_energy_of_the_core() {
        let (ctx, mol, basis, eri, h_core, scf) = reference("STO-3G");
        let space = ActiveSpace {
            core: (0..scf.n_occupied).collect(),
            active: Vec::new(),
            electrons: 0,
        };
        let projected = hamiltonian(&ctx, &h_core, &eri, &scf.coefficients, &space).expect("h");
        let total = projected.core_energy + mol.nuclear_repulsion().expect("nuc");
        assert!(
            (total - scf.energy_total).abs() < 1e-9,
            "core energy {total:.10} vs HF {:.10}",
            scf.energy_total
        );
        // A one-orbital active space holding two electrons: the active
        // Hamiltonian's `2h′_pp + (pp|pp)` plus `E_core` is again the HF energy.
        let space = window(scf.n_occupied, basis.n_functions(), 2, 1).expect("window");
        let projected = hamiltonian(&ctx, &h_core, &eri, &scf.coefficients, &space).expect("h");
        let active = 2.0 * projected.one_body.get(0, 0) + projected.two_body[0];
        let total = projected.core_energy + active + mol.nuclear_repulsion().expect("nuc");
        assert!(
            (total - scf.energy_total).abs() < 1e-9,
            "{total:.10} vs {:.10}",
            scf.energy_total
        );
    }

    /// **The natural orbitals conserve the electron count**, their occupations
    /// lie in `[0, 2]` descending within each block, they stay orthonormal in
    /// the overlap metric, and the natural window of every size contains at
    /// least as much MP2 correlation as the canonical one.
    #[test]
    fn natural_orbitals_are_a_density_worth_the_name() {
        let (ctx, mol, basis, eri, _, scf) = reference("6-31G");
        let natural = natural_orbitals(
            &ctx,
            &eri,
            &scf.coefficients,
            &scf.orbital_energies,
            scf.n_occupied,
        )
        .expect("naturals");
        let n_electrons = f64::from(mol.n_electrons().expect("electrons"));
        let trace: f64 = natural.occupations.iter().sum();
        assert!(
            (trace - n_electrons).abs() < 1e-8,
            "trace {trace} vs {n_electrons}"
        );
        for (k, &occ) in natural.occupations.iter().enumerate() {
            assert!(
                (-1e-10..=2.0 + 1e-10).contains(&occ),
                "occupation {occ} at {k}"
            );
        }
        let (occ, vir) = natural.occupations.split_at(natural.n_occupied);
        assert!(occ.windows(2).all(|w| w[0] >= w[1]) && vir.windows(2).all(|w| w[0] >= w[1]));
        assert!(occ.iter().all(|&o| o > 1.9) && vir.iter().all(|&o| o < 0.1));
        // Orthonormal: Cᵀ S C = 1.
        let engine = MdEngine::new();
        let s = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        let csc = natural
            .coefficients
            .transpose()
            .matmul(&s)
            .expect("m")
            .matmul(&natural.coefficients)
            .expect("m");
        let identity = Matrix::<f64>::identity(natural.coefficients.cols());
        assert!(csc.axpy(-1.0, &identity).expect("axpy").max_abs() < 1e-10);
        // The whole MP2 energy is the sum inside plus outside any window.
        let full = mp2::run(
            &ctx,
            &eri,
            &scf.coefficients,
            &scf.orbital_energies,
            scf.n_occupied,
            mp2::Mp2Settings::default(),
        )
        .expect("mp2");
        let all = window(
            scf.n_occupied,
            basis.n_functions(),
            2 * scf.n_occupied,
            basis.n_functions(),
        )
        .expect("all");
        let outside = correlation_outside(
            &ctx,
            &eri,
            &scf.coefficients,
            &scf.orbital_energies,
            scf.n_occupied,
            &all,
        )
        .expect("outside");
        assert!(
            outside.abs() < 1e-12,
            "nothing is outside the full space: {outside:.2e}"
        );
        let small = window(scf.n_occupied, basis.n_functions(), 2, 2).expect("window");
        let outside = correlation_outside(
            &ctx,
            &eri,
            &scf.coefficients,
            &scf.orbital_energies,
            scf.n_occupied,
            &small,
        )
        .expect("outside");
        assert!(
            outside < 0.0 && outside > full.correlation,
            "outside {outside} of {}",
            full.correlation
        );
    }
}

#[cfg(test)]
mod entropy_tests {
    use super::*;

    /// Zero when empty or full, `ln 4` at half filling, and symmetric about
    /// it: the shape the four-configuration weights give.
    #[test]
    fn the_entropy_has_the_shape_of_its_weights() {
        let s = single_orbital_entropies(&[0.0, 2.0, 1.0, 0.4, 1.6]);
        assert!(s[0].abs() < 1e-15 && s[1].abs() < 1e-15);
        assert!((s[2] - 4.0_f64.ln()).abs() < 1e-12, "{}", s[2]);
        assert!((s[3] - s[4]).abs() < 1e-12, "n and 2 − n are one state");
        assert!(s[3] > 0.0 && s[3] < s[2]);
    }

    fn naturals(occupations: &[f64], n_occupied: usize) -> NaturalOrbitals {
        let n = occupations.len();
        NaturalOrbitals {
            coefficients: Matrix::identity(n),
            occupations: occupations.to_vec(),
            n_occupied,
            virtual_rotation: Matrix::identity(n - n_occupied),
        }
    }

    /// The rule keeps every orbital at or above the fraction of the largest
    /// entropy, counts the electrons from the occupied ones it kept, and
    /// leaves the rest of the occupied ones as core.
    #[test]
    fn the_space_follows_the_rule() {
        // Two occupied (one nearly full, one partly emptied), three virtual
        // (one partly filled, two nearly empty).
        let natural = naturals(&[1.999, 1.8, 0.2, 0.01, 0.001], 2);
        let (space, chosen) = by_entropy(&natural, 0.1).expect("space");
        assert_eq!(space.active, vec![1, 2]);
        assert_eq!(space.core, vec![0]);
        assert_eq!(space.electrons, 2);
        assert_eq!(chosen.len(), 2);
        assert!(
            (chosen[0] - chosen[1]).abs() < 1e-12,
            "1.8 and 0.2 are one state"
        );

        let (looser, _) = by_entropy(&natural, 0.01).expect("space");
        assert!(looser.active.len() >= space.active.len());
        for bad in [0.0, 1.0, -0.5] {
            assert_eq!(
                by_entropy(&natural, bad).expect_err("refused").code(),
                "INVALID_INPUT"
            );
        }
        let flat = naturals(&[2.0, 2.0, 0.0], 2);
        assert_eq!(
            by_entropy(&flat, 0.1)
                .expect_err("nothing entangled")
                .code(),
            "NUMERIC"
        );
    }
}
