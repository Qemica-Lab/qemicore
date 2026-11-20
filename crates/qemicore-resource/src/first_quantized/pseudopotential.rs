//! First-quantized plane-wave qubitization with the Goedecker–Teter–Hutter
//! pseudopotential on a general Bravais lattice: the one-norms that are
//! definitions, the source's leading-order block-encoding cost, and the
//! phase-estimation total.
//!
//! A pseudopotential removes the core electrons and the plane waves that
//! resolve them, and replaces the bare nuclear potential of
//! [`super`] by a local part and a non-local, separable part whose data — a
//! few numbers per species — has to be loaded into the circuit. This is the
//! route by which first quantization reaches real materials.
//!
//! # The source, and what was transcribed from where
//!
//! Berry, Rubin, Elnabawy, Ahlers, `DePrince`, Lee, Gogolin and Babbush,
//! "Quantum simulation of realistic materials in first quantization using
//! non-local pseudopotentials", npj Quantum Information 10, 130 (2024), read
//! as arXiv:2312.07654v2 on 2026-10-14. Equation, section and table numbers
//! below are that version's.
//!
//! - Eq. (60): `λ_T = (η/8) max ‖(N_x − 1)g⁽¹⁾ ± (N_y − 1)g⁽²⁾ ±
//!   (N_z − 1)g⁽³⁾‖²` over the two independent signs. [`lambda_kinetic`].
//! - Eq. (66): `λ_V = (2π/Ω) η(η − 1) Σ_ν 1/‖ν_x g⁽¹⁾ + ν_y g⁽²⁾ + ν_z g⁽³⁾‖²`,
//!   a definition and so computed, by explicit summation. [`lambda_electron`].
//! - Tables X and XI (captions): the phase-estimation Toffoli count is the
//!   block-encoding cost times `⌈λπ/(2ε)⌉`, `λ` the sum of the four parts.
//!   [`qpe_toffolis`].
//! - Section VI D, steps 1–16, and Section VII D, items (i)–(ix): the
//!   block-encoding cost, which the source gives at leading order.
//!   [`block_encoding`].
//! - Eq. (24): `μ_max = max(n_x + δ_x, n_y + δ_y, n_z + δ_z) + 1` nested
//!   boxes, of which the preparation iterates over `μ_max − 1`.
//! - Eqs. (C5), (C15): the worst-case cost of a squared norm and of a dot
//!   product through the Gramian. [`worst_case_norm_toffolis`],
//!   [`worst_case_dot_toffolis`].
//!
//! # This is not Theorem 4 of Su *et al.* with a term added
//!
//! The algorithm keeps the structure of [`super`] and re-costs it "using the
//! same lines as" Su *et al.*'s Table II, but three of those lines change: the
//! `1/‖k_ν‖` preparation computes a norm through the Gramian instead of a sum
//! of three squares, the kinetic term is an inequality test on a computed
//! `‖k_q‖²` instead of a sum of bit products, and the nuclear term is replaced
//! outright. So nothing here calls [`super::step_toffolis`], and the fact that
//! Su *et al.*'s Table VII is not reproduced there is not inherited through
//! shared code. Two things do carry over and are worth knowing:
//!
//! - Item (iv) costs the controlled swaps of the momentum registers at
//!   `12ηn + 4η − 8`, "unchanged". That is Su *et al.*'s Table II and
//!   Eq. (72); their Eq. (125), which [`super`] transcribes, has `12ηn_p`
//!   only. This source sides with the table.
//! - The source prints the widths behind its own tables — `b = 20` bits for
//!   all coherent arithmetic, 256 interpolation points, `b_r = 7` — but those
//!   are widths of *this* algorithm, whose tables carry no error budget. Su
//!   *et al.*'s `n_M`, `n_R`, `n_T` do not appear, and `b = 20` handed to
//!   [`super::run`] for all three does not reproduce their Table VII: it is
//!   refused, because at 20 bits the errors of their Eqs. (132)–(134) already
//!   exceed chemical accuracy on every row
//!   (`tests/pseudopotential_tables.rs`).
//!
//! # What reproduces, and what does not
//!
//! **`λ_T`** reproduces Tables X and XI to the figures the printed reciprocal
//! vectors of Table XVI allow (seven or more) on all thirteen rows tested.
//!
//! **`λ_V` reproduces only over a larger set than the source defines.**
//! Section II defines `G₀` as `[−(N_x − 1), N_x − 1] ⊗ …` (Eq. (8)) without the
//! origin.
//! Summed over that set, Eq. (66) is 1.3–3.3% *below* the tables. Summed over
//! `ν_i ∈ [−N_i, N_i]` it matches them to seven figures on every row tested.
//! The paper's own bound integrates over `[−N_i, N_i]` (Eq. (67)), which is
//! presumably where the tables' range comes from. [`DifferenceSet::Defined`]
//! is the paper's definition and [`DifferenceSet::Tabulated`] the range its
//! tables use; an estimate says which it was given.
//!
//! **The phase-estimation totals** of Tables X and XI follow from their
//! printed `λ` and Table IX's block-encoding cost by the caption's rule, to
//! one unit in the fifth printed figure.
//!
//! **Table IX, the block-encoding cost, is not reproduced.** The source calls
//! its costing approximate ("we ignore `O(1)` complexities, and linear
//! complexities in the number of bits for the arithmetic involving
//! multiplications"), costs the norm through the Gramian case by case in
//! prose (Appendix C), and its table comes from an evaluation it does not
//! print. [`block_encoding`] adds up what *is* printed and lands 0.1–5.5%
//! *below* the table on the thirteen rows tested (23,552 against 23,576 for
//! diamond; 19,561 against 20,697 for Pt(111) with CO). Between 32% and 78%
//! of each total is the controlled swaps of item (iv), a closed form, which
//! is why it is that close. Every result carries [`TABLE_CHECK`].
//!
//! # Inconsistencies inside the source
//!
//! **The arithmetic total.** Section VI D lists the steps and then states "a
//! maximum cost of `11¼b² + 14b` for all these operations". The listed steps
//! add to `12¼b² + 16b`: `2b²` (8b), `b²` (8c), `3b²/2` (8f), `11b²/4` (9),
//! `14b` (10), `2b` (11), `3b²` (12), `b²` (13) and `b²` (14). The stated
//! total, with the four savings listed under it, is what is used; the missing
//! `b²` is consistent with step 14's multiplication by `‖k_ν‖²` being the one
//! already paid for in the preparation for `V` (end of Section V).
//!
//! **Linear interpolation** is `(3/4)b² + 256` in Section VI C and
//! `(7/4)b² + 256` in step 9 of Section VI D; the latter is what the stated
//! total and its "saving of `b²`" imply.
//!
//! **Table XVI** lists its vectors as columns: `a_i · g_j = 2πδ_ij` holds only
//! when each printed column, not row, is read as one vector.
//!
//! # What is not here
//!
//! `λ_loc` (Eq. (77)) and `λ_nonloc` (Eq. (80)) are **inputs**. Both are
//! sums over the nested boxes of maxima of the pseudopotential's radial
//! functions, and the non-local one a maximum over every pair of momenta; they
//! were not transcribed. The Gramian-dependent norm and dot-product costs are
//! inputs too, because Appendix C gives them lattice by lattice in prose; the
//! worst case is offered. The source gives **no expression for the logical
//! qubits** (it mentions "around 8000" ancillas for one system), so an
//! estimate has the system register and no qubit total, and does not convert
//! to [`crate::encoding::Cost`].

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

/// Bits `b` for all coherent arithmetic: "for each system we set the bits of
/// precision for coherent arithmetic to be 20" (Table IX, caption).
pub const DEFAULT_ARITHMETIC_BITS: u32 = 20;

/// Interpolation points: "we use first order interpolation with 256 points"
/// (Table IX, caption).
pub const DEFAULT_INTERPOLATION_POINTS: u64 = 256;

/// `b_r`: "it is typically reasonable to take `b_r = 7`" (Section VII D).
pub const DEFAULT_ROTATION_BITS: u32 = 7;

/// Fewest bits per momentum component: three plane waves on an axis.
pub const MIN_COMPONENT_BITS: u32 = 2;

/// Most points of the momentum-difference set this build sums over: enough
/// for eight bits on every axis, `511³`.
pub const MAX_DIFFERENCE_POINTS: u64 = 1 << 27;

/// Widest arithmetic accepted.
pub const MAX_ARITHMETIC_BITS: u32 = 64;

/// Largest angular momentum the source's costing covers: "for the nuclei we
/// are considering, `l ≤ 2`" (Section VI B).
pub const MAX_ANGULAR_MOMENTUM: u32 = 2;

/// Carried by every estimate of this module.
pub const TABLE_CHECK: &str = "lambda_T reproduces Berry et al. Tables X and XI from the reciprocal vectors of Table XVI; lambda_V reproduces them only over nu_i in [-N_i, N_i] and is 1.3-3.3% lower over the G_0 that Section II defines; the QPE totals follow the tables' rule from their printed lambda and block-encoding cost; UNVERIFIED AGAINST TABLE: the block-encoding cost is the source's own leading-order costing and is 0.1-5.5% below Table IX on the thirteen rows tested, lambda_loc and lambda_nonloc are inputs and are not computed, and the source gives no expression for the logical qubits";

/// The simulation cell in reciprocal space and its plane-wave grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lattice {
    /// `g⁽¹⁾`, `g⁽²⁾`, `g⁽³⁾`, one Cartesian vector per entry, in inverse
    /// bohr. The cell volume is `Ω = (2π)³/|det g|`.
    pub reciprocal: [[f64; 3]; 3],
    /// `[n_x, n_y, n_z]`: `N_i = 2^{n_i} − 1` plane waves on axis `i`
    /// (Eq. (7)).
    pub bits: [u32; 3],
}

impl Lattice {
    /// `[N_x, N_y, N_z]`, `N_i = 2^{n_i} − 1`.
    #[must_use]
    pub fn points(&self) -> [u64; 3] {
        self.bits.map(|n| (1_u64 << n.min(40)) - 1)
    }

    /// `Ω = (2π)³/|det[g⁽¹⁾, g⁽²⁾, g⁽³⁾]|`, in cubic bohr.
    #[must_use]
    pub fn volume(&self) -> f64 {
        std::f64::consts::TAU.powi(3) / self.determinant().abs()
    }

    fn determinant(&self) -> f64 {
        let [a, b, c] = self.reciprocal;
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    }

    /// The Gramian `g_ij = g⁽ⁱ⁾ · g⁽ʲ⁾` (Eq. (4)).
    #[must_use]
    pub fn gramian(&self) -> [[f64; 3]; 3] {
        let g = &self.reciprocal;
        let mut out = [[0.0; 3]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2];
            }
        }
        out
    }

    /// Refuse a lattice outside the supported domain.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite or coplanar set of
    /// reciprocal vectors, or fewer than [`MIN_COMPONENT_BITS`] bits on an
    /// axis, or a grid whose difference set exceeds
    /// [`MAX_DIFFERENCE_POINTS`].
    pub fn validate(&self) -> Result<()> {
        let finite = self.reciprocal.iter().flatten().all(|x| x.is_finite());
        let scale: f64 = self
            .reciprocal
            .iter()
            .map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
            .product();
        let independent = scale > 0.0 && self.determinant().abs() > 1e-12 * scale;
        if !(finite && independent) {
            return Err(invalid(
                "reciprocal",
                format!(
                    "reciprocal vectors {:?} are not three finite, linearly independent vectors",
                    self.reciprocal
                ),
            ));
        }
        if self
            .bits
            .iter()
            .any(|n| !(MIN_COMPONENT_BITS..=20).contains(n))
        {
            return Err(invalid(
                "bits",
                format!(
                    "{:?} bits per momentum component; each axis needs at least \
                     {MIN_COMPONENT_BITS}",
                    self.bits
                ),
            ));
        }
        let points: u64 = self.points().iter().map(|n| 2 * n + 1).product();
        if points > MAX_DIFFERENCE_POINTS {
            return Err(invalid(
                "bits",
                format!(
                    "{:?} bits per component give {points} momentum differences; this build \
                     sums the reciprocal lattice for at most {MAX_DIFFERENCE_POINTS}",
                    self.bits
                ),
            ));
        }
        Ok(())
    }
}

/// Which momentum differences `ν` Eq. (66) is summed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferenceSet {
    /// `G₀` as Section II defines it: `ν_i ∈ [−(N_i − 1), N_i − 1]`, `ν ≠ 0`.
    Defined,
    /// `ν_i ∈ [−N_i, N_i]`, `ν ≠ 0`: the range that reproduces the `λ_V`
    /// column of Tables X and XI, and the range of the bound in Eq. (67).
    Tabulated,
}

/// One nuclear species, as the costing of Section VI A counts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Species {
    /// `L_α`: nuclei of this species in the cell.
    pub nuclei: u64,
    /// Parts of `U_loc`: the `1/‖k_ν‖²` term and one per nonzero `C_j^α`
    /// (three for C, N, O; two for Al; one for Mn, Ni).
    pub local_terms: u32,
    /// Parts of `U_nonloc`: independent `E_{lα}^{ij}` with `i ≤ j` (one for
    /// C, N, O; four for Al; ten for Mn, Ni).
    pub nonlocal_terms: u32,
    /// `l_max^α`, at most [`MAX_ANGULAR_MOMENTUM`].
    pub max_angular_momentum: u32,
    /// The largest projector index `i`, `j` with a nonzero `E_{lα}^{ij}`:
    /// one, two or three.
    pub max_projectors: u32,
}

/// How the negative exponential is interpolated (Section VI C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// First order: `(7/4)b²` of arithmetic.
    Linear,
    /// Second order: `(11/4)b²` of arithmetic.
    Quadratic,
}

/// The widths and Gramian-dependent costs the block encoding needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arithmetic {
    /// `b`. See [`DEFAULT_ARITHMETIC_BITS`].
    pub bits: u32,
    /// The interpolation order.
    pub interpolation: Interpolation,
    /// Interpolation points, a power of two: the Toffolis of that QROM. See
    /// [`DEFAULT_INTERPOLATION_POINTS`].
    pub interpolation_points: u64,
    /// `b_r`. See [`DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
    /// Toffolis of one `‖k_ν‖²` through the Gramian. Appendix C gives it
    /// lattice by lattice; [`worst_case_norm_toffolis`] is Eq. (C5).
    pub norm_toffolis: u64,
    /// Toffolis of one `k_p · k_q`. [`worst_case_dot_toffolis`] is Eq. (C15).
    pub dot_toffolis: u64,
    /// `δ_x, δ_y, δ_z` of Eq. (24): the shifts of the nested boxes for
    /// reciprocal vectors of unequal length. Zero for vectors of similar
    /// length.
    pub box_shifts: [u32; 3],
}

/// The block-encoding cost, part by part (Sections VI D and VII D).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockEncoding {
    /// Item (ii): equal superpositions over the electrons,
    /// `14n_η + 8b_r − 36`.
    pub electron_selection: u64,
    /// Item (iv): controlled swaps of the momentum registers,
    /// `4η(n_x + n_y + n_z) + 4η − 8`.
    pub momentum_swaps: u64,
    /// Item (v): the inequality test selecting `T`, `b`.
    pub kinetic_selection: u64,
    /// Item (vi): the `1/‖k_ν‖` state, three norms and three multiplications.
    pub electron_preparation: u64,
    /// Item (viii): adding and subtracting `ν`, `8(n_x + n_y + n_z)`.
    pub momentum_arithmetic: u64,
    /// Item (ix), Eq. (53): the phase `e^{−ik_ν·R_ℓ}`.
    pub phase: u64,
    /// Section VI D, steps 1–7: the pseudopotential's preparations, with
    /// steps 1–4 doubled for their inverses.
    pub pseudopotential_preparation: u64,
    /// Section VI D, steps 8–14: the norm and dot product, the stated
    /// arithmetic total less its savings, and the interpolation QROM.
    pub pseudopotential_arithmetic: u64,
    /// The sum.
    pub total: u64,
}

/// What a run asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Valence electrons, `η`.
    pub electrons: u64,
    /// The cell and grid.
    pub lattice: Lattice,
    /// Every nuclear species in the cell.
    pub species: Vec<Species>,
    /// Widths and Gramian-dependent costs.
    pub arithmetic: Arithmetic,
    /// The range Eq. (66) is summed over.
    pub difference_set: DifferenceSet,
    /// `λ_loc`, Eq. (77), in Hartree. An input: not computed here.
    pub lambda_local: f64,
    /// `λ_nonloc`, Eq. (80), in Hartree. An input: not computed here.
    pub lambda_nonlocal: f64,
    /// Phase-estimation precision `ε`, in Hartree.
    pub precision: f64,
}

/// The estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// Plane waves, `N_x N_y N_z`.
    pub plane_waves: u64,
    /// The system register, `η(n_x + n_y + n_z)` qubits.
    pub system_qubits: u64,
    /// Cell volume `Ω`, in cubic bohr.
    pub volume: f64,
    /// `λ_T`, Eq. (60).
    pub lambda_kinetic: f64,
    /// `λ_V`, Eq. (66), over [`Settings::difference_set`].
    pub lambda_electron: f64,
    /// `λ_loc`, as given.
    pub lambda_local: f64,
    /// `λ_nonloc`, as given.
    pub lambda_nonlocal: f64,
    /// Their sum.
    pub lambda: f64,
    /// The block-encoding cost.
    pub block_encoding: BlockEncoding,
    /// Steps, `⌈λπ/(2ε)⌉`.
    pub steps: u64,
    /// Toffolis in total.
    pub toffolis: u64,
    /// What this estimate was and was not held to.
    pub table_check: &'static str,
    /// The formulas, constants and source.
    pub model: String,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("pseudopotential.{field}"),
        message,
    }
}

fn overflow(what: &str) -> QError {
    QError::Numeric {
        operation: "pseudopotential cost".into(),
        message: format!(
            "{what} exceeds the range this build holds; no saturated count is reported"
        ),
    }
}

fn check_electrons(electrons: u64) -> Result<()> {
    if (2..1 << 40).contains(&electrons) {
        Ok(())
    } else {
        Err(invalid(
            "electrons",
            format!(
                "{electrons} electrons; lambda_V carries eta(eta - 1) and the block encoding \
                 selects two distinct electrons, so eta is at least two and below 2^40"
            ),
        ))
    }
}

/// `⌈log₂ x⌉` for a positive integer.
fn ceil_log2(x: u64) -> u64 {
    if x <= 1 {
        0
    } else {
        u64::from(u64::BITS - (x - 1).leading_zeros())
    }
}

/// Eq. (60): `λ_T = (η/8) max ‖(N_x − 1)g⁽¹⁾ ± (N_y − 1)g⁽²⁾ ± (N_z − 1)g⁽³⁾‖²`
/// over the two independent signs — `η/2` times the largest `‖k_q‖²` on the
/// grid.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two electrons or a lattice
/// [`Lattice::validate`] refuses.
pub fn lambda_kinetic(electrons: u64, lattice: &Lattice) -> Result<f64> {
    check_electrons(electrons)?;
    lattice.validate()?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "grid sizes are below 2^21 and electron numbers below 2^40"
    )]
    let (reach, eta) = (lattice.points().map(|n| (n - 1) as f64), electrons as f64);
    let g = &lattice.reciprocal;
    let mut largest: f64 = 0.0;
    for second in [1.0, -1.0] {
        for third in [1.0, -1.0] {
            let norm: f64 = (0..3)
                .map(|axis| {
                    let component = reach[0] * g[0][axis]
                        + second * reach[1] * g[1][axis]
                        + third * reach[2] * g[2][axis];
                    component * component
                })
                .sum();
            largest = largest.max(norm);
        }
    }
    Ok(eta / 8.0 * largest)
}

/// Eq. (66): `λ_V = (2π/Ω) η(η − 1) Σ_ν 1/‖k_ν‖²`, by explicit summation over
/// the chosen [`DifferenceSet`].
///
/// The sum runs serially over the half of the set with a positive leading
/// component and is doubled, `k_{−ν} = −k_ν`; it allocates nothing.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two electrons or a lattice
/// [`Lattice::validate`] refuses; [`QError::Cancelled`] if `ctx` is
/// cancelled.
pub fn lambda_electron(
    ctx: &Ctx,
    electrons: u64,
    lattice: &Lattice,
    set: DifferenceSet,
) -> Result<f64> {
    check_electrons(electrons)?;
    lattice.validate()?;
    let extra = match set {
        DifferenceSet::Defined => 1,
        DifferenceSet::Tabulated => 0,
    };
    let reach = lattice.points().map(|n| (n - extra).cast_signed());
    let g = lattice.gramian();
    let mut sum = 0.0;
    for x in 0..=reach[0] {
        ctx.check_cancelled()?;
        let y_from = if x == 0 { 0 } else { -reach[1] };
        for y in y_from..=reach[1] {
            let z_from = if x == 0 && y == 0 { 1 } else { -reach[2] };
            #[expect(
                clippy::cast_precision_loss,
                reason = "momentum differences are below 2^21"
            )]
            let (xf, yf) = (x as f64, y as f64);
            // The part of ‖k_ν‖² that does not involve ν_z, and the
            // coefficient of ν_z.
            let plane = g[0][0] * xf * xf + g[1][1] * yf * yf + 2.0 * g[0][1] * xf * yf;
            let slope = 2.0 * (g[0][2] * xf + g[1][2] * yf);
            for z in z_from..=reach[2] {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "momentum differences are below 2^21"
                )]
                let zf = z as f64;
                sum += 1.0 / (plane + slope * zf + g[2][2] * zf * zf);
            }
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "electron numbers are below 2^40"
    )]
    let eta = electrons as f64;
    Ok(std::f64::consts::TAU / lattice.volume() * eta * (eta - 1.0) * 2.0 * sum)
}

/// Eq. (C5): the worst-case Toffolis of `‖k_ν‖²` through a full Gramian,
/// `(5/2)(n_x² + n_y² + n_z²) + 2(n_x + n_y + n_z)² + 4b(n_x + n_y + n_z)`,
/// rounded up.
///
/// # Errors
/// [`QError::InvalidInput`] unless `b` exceeds twice the widest component:
/// Eq. (C3), behind this, assumes "`b` is larger than the numbers of bits in
/// the integers", which are up to `2n`.
pub fn worst_case_norm_toffolis(bits: [u32; 3], arithmetic_bits: u32) -> Result<u64> {
    worst_case(bits, arithmetic_bits, 2)
}

/// Eq. (C15): the worst-case Toffolis of `k_p · k_q` through a full Gramian,
/// Eq. (C5) with `3(n_x + n_y + n_z)²` for `2(…)²`.
///
/// # Errors
/// As [`worst_case_norm_toffolis`].
pub fn worst_case_dot_toffolis(bits: [u32; 3], arithmetic_bits: u32) -> Result<u64> {
    worst_case(bits, arithmetic_bits, 3)
}

fn worst_case(bits: [u32; 3], arithmetic_bits: u32, products: u64) -> Result<u64> {
    let widest = bits.iter().copied().max().unwrap_or(0);
    if bits.contains(&0) || widest > 20 || arithmetic_bits > MAX_ARITHMETIC_BITS {
        return Err(invalid(
            "bits",
            format!("{bits:?} component bits with b = {arithmetic_bits}"),
        ));
    }
    if arithmetic_bits <= 2 * widest {
        return Err(invalid(
            "arithmetic_bits",
            format!(
                "b = {arithmetic_bits} with components of up to {widest} bits; Eq. (C3) of Berry \
                 et al. assumes b exceeds the integers' bits, which reach {}",
                2 * widest
            ),
        ));
    }
    let [x, y, z] = bits.map(u64::from);
    let (squares, sum) = (x * x + y * y + z * z, x + y + z);
    Ok((5 * squares).div_ceil(2) + products * sum * sum + 4 * u64::from(arithmetic_bits) * sum)
}

/// The Toffoli count of phase estimation as Tables X and XI form it: the
/// block-encoding cost times `⌈λπ/(2ε)⌉`. Returns `(steps, toffolis)`.
///
/// # Errors
/// [`QError::InvalidInput`] for a one-norm or precision that is not positive
/// and finite; [`QError::Numeric`] if a count leaves the range this build
/// holds.
pub fn qpe_toffolis(block_encoding: u64, lambda: f64, precision: f64) -> Result<(u64, u64)> {
    for (name, value) in [("lambda", lambda), ("precision", precision)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                name,
                format!("{name} {value} must be positive and finite"),
            ));
        }
    }
    let raw = (lambda * std::f64::consts::PI / (2.0 * precision)).ceil();
    if !raw.is_finite() || raw >= 2f64.powi(62) {
        return Err(overflow("the number of walk steps"));
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite, positive and below 2^62 on the lines above"
    )]
    let steps = raw.max(1.0) as u64;
    let toffolis = steps
        .checked_mul(block_encoding)
        .ok_or_else(|| overflow("the Toffoli count"))?;
    Ok((steps, toffolis))
}

fn check_species(species: &[Species]) -> Result<()> {
    if species.is_empty() {
        return Err(invalid(
            "species",
            "no nuclear species; the pseudopotential terms need at least one".into(),
        ));
    }
    for (index, s) in species.iter().enumerate() {
        let ok = (1..1 << 30).contains(&s.nuclei)
            // The 1/‖k‖² term and up to four C_j.
            && (1..=5).contains(&s.local_terms)
            // Six independent E^{ij} with i ≤ j ≤ 3 for each of l = 0, 1, 2.
            && (1..=18).contains(&s.nonlocal_terms)
            && s.max_angular_momentum <= MAX_ANGULAR_MOMENTUM
            && (1..=3).contains(&s.max_projectors);
        if !ok {
            return Err(invalid(
                "species",
                format!(
                    "species {index} is {s:?}; the costing of Berry et al. covers 1-5 local \
                     terms, 1-18 nonlocal terms, l <= {MAX_ANGULAR_MOMENTUM} and one to three \
                     projectors"
                ),
            ));
        }
    }
    Ok(())
}

fn check_arithmetic(lattice: &Lattice, arithmetic: &Arithmetic) -> Result<()> {
    let widest = lattice.bits.iter().copied().max().unwrap_or(0);
    if !(widest + 1..=MAX_ARITHMETIC_BITS).contains(&arithmetic.bits) {
        return Err(invalid(
            "arithmetic.bits",
            format!(
                "b = {}; the arithmetic holds the {widest}-bit momentum components, so b is \
                 {}..={MAX_ARITHMETIC_BITS}",
                arithmetic.bits,
                widest + 1
            ),
        ));
    }
    if !(1..=MAX_ARITHMETIC_BITS).contains(&arithmetic.rotation_bits) {
        return Err(invalid(
            "arithmetic.rotation_bits",
            format!("b_r = {}", arithmetic.rotation_bits),
        ));
    }
    let points = arithmetic.interpolation_points;
    if !(2..=1 << 20).contains(&points) || !points.is_power_of_two() {
        return Err(invalid(
            "arithmetic.interpolation_points",
            format!(
                "{points} interpolation points; the QROM is on the leading fractional bits of \
                 the argument, so the count is a power of two from 2 to 2^20"
            ),
        ));
    }
    if arithmetic.norm_toffolis == 0
        || arithmetic.dot_toffolis < arithmetic.norm_toffolis
        || arithmetic.dot_toffolis >= 1 << 40
    {
        return Err(invalid(
            "arithmetic.norm_toffolis",
            format!(
                "a norm at {} Toffolis and a dot product at {}; a norm through the Gramian \
                 costs at least its squarings, and a dot product at least a norm (Appendix C)",
                arithmetic.norm_toffolis, arithmetic.dot_toffolis
            ),
        ));
    }
    if arithmetic.box_shifts.iter().any(|&d| d > 8) {
        return Err(invalid(
            "arithmetic.box_shifts",
            format!("box shifts {:?}; expected 0..=8", arithmetic.box_shifts),
        ));
    }
    Ok(())
}

/// The block-encoding cost of the whole Hamiltonian at the order the source
/// gives it: Section VII D, items (ii), (iv)–(vi), (viii) and (ix), and
/// Section VI D for the pseudopotential.
///
/// Not included, as the source does not include them: item (i), the
/// preparation selecting between `T`, `V` and `U` ("will be ignored"); item
/// (iii), the superposition for `T` ("negligible"); and every complexity the
/// source calls `O(1)` or linear in the bits of a multiplication.
///
/// # Errors
/// [`QError::InvalidInput`] for electrons, a lattice, species or widths
/// outside the stated domain; [`QError::Numeric`] if a count leaves the range
/// this build holds.
pub fn block_encoding(
    electrons: u64,
    lattice: &Lattice,
    species: &[Species],
    arithmetic: &Arithmetic,
) -> Result<BlockEncoding> {
    check_electrons(electrons)?;
    lattice.validate()?;
    check_species(species)?;
    check_arithmetic(lattice, arithmetic)?;
    let s = |x: u64| i128::from(x);
    let eta = s(electrons);
    let [n_x, n_y, n_z] = lattice.bits.map(u64::from);
    let sum_bits = s(n_x + n_y + n_z);
    let b = s(u64::from(arithmetic.bits));
    let b_r = s(u64::from(arithmetic.rotation_bits));
    let norm = s(arithmetic.norm_toffolis);
    let dot = s(arithmetic.dot_toffolis);

    // (ii): 14n_η + 8b_r − 36.
    let electron_selection = 14 * s(ceil_log2(electrons)) + 8 * b_r - 36;
    // (iv): 4η(n_x + n_y + n_z) + 4η − 8.
    let momentum_swaps = 4 * eta * sum_bits + 4 * eta - 8;
    // (v): "the select cost for T is now just b for an inequality test".
    let kinetic_selection = b;
    // (vi): "approximately triple the cost of computing ‖k_ν‖² plus 3b² for
    // three multiplications".
    let electron_preparation = 3 * norm + 3 * b * b;
    // (viii): 8(n_x + n_y + n_z).
    let momentum_arithmetic = 8 * sum_bits;
    // (ix), Eq. (53): n_x² + n_y² + n_z² + 2(n_x + n_y + n_z)b.
    let phase = s(n_x * n_x + n_y * n_y + n_z * n_z) + 2 * sum_bits * b;

    // 𝓔: "the total number of values … summed over all nuclei" species,
    // times the μ_max − 1 boxes of Eq. (24).
    let values: u64 = species
        .iter()
        .map(|sp| u64::from(sp.local_terms + sp.nonlocal_terms))
        .sum();
    let boxes = (0..3)
        .map(|i| u64::from(lattice.bits[i] + arithmetic.box_shifts[i]))
        .max()
        .unwrap_or(0);
    let register = s(values * boxes);
    let nuclei: u64 = species.iter().map(|sp| sp.nuclei).sum();
    // Step 1: 𝓔n + 5 log(𝓔n) + b. Step 2: 𝓔n. Step 3: 30n + 2b.
    // Step 4: 7⌈log L⌉ + 2b_r − 6. All four are doubled for the inverse
    // preparation (Section VI A, last sentence).
    let prepared = (register + 5 * s(ceil_log2(values * boxes)) + b)
        + register
        + (30 * s(boxes) + 2 * b)
        + (7 * s(ceil_log2(nuclei)) + 2 * b_r - 6);
    // Step 5: the QROM on ℓ, L. Steps 6 and 7: the controlled copy of q and
    // p = q − ν, n_x + n_y + n_z each.
    let pseudopotential_preparation = 2 * prepared + s(nuclei) + 2 * sum_bits;

    let l_max = species
        .iter()
        .map(|sp| sp.max_angular_momentum)
        .max()
        .unwrap_or(0);
    let projectors = species
        .iter()
        .map(|sp| sp.max_projectors)
        .max()
        .unwrap_or(1);
    // "A maximum cost of 11¼b² + 14b for all these operations", in quarter
    // Toffolis, less the savings listed under it.
    let mut quarters = 45 * b * b + 56 * b;
    if arithmetic.interpolation == Interpolation::Linear {
        // "a saving of b² if linear interpolation is used instead of quadratic"
        quarters -= 4 * b * b;
    }
    if l_max < 2 {
        // "a saving of 3b²/2 if l_max < 2"
        quarters -= 6 * b * b;
    }
    if projectors <= 2 {
        // "a saving of b² + 10b if the maximum of i, j is 2 instead of 3"
        quarters -= 4 * b * b + 40 * b;
    }
    if projectors == 1 {
        // "a further saving of 4b if the maximum of i, j is 1"
        quarters -= 16 * b;
    }
    // Step 8(a) and (e): "one norm and one dot product, rather than two
    // norms". Step 9's QROM: one Toffoli per interpolation point.
    let pseudopotential_arithmetic =
        norm + dot + (quarters + 3) / 4 + s(arithmetic.interpolation_points);

    let total = electron_selection
        + momentum_swaps
        + kinetic_selection
        + electron_preparation
        + momentum_arithmetic
        + phase
        + pseudopotential_preparation
        + pseudopotential_arithmetic;
    let count = |x: i128, what: &str| -> Result<u64> {
        u64::try_from(x).map_err(|_| QError::Numeric {
            operation: "pseudopotential cost".into(),
            message: format!("{what} came out as {x}, which is not a count"),
        })
    };
    Ok(BlockEncoding {
        electron_selection: count(electron_selection, "item (ii)")?,
        momentum_swaps: count(momentum_swaps, "item (iv)")?,
        kinetic_selection: count(kinetic_selection, "item (v)")?,
        electron_preparation: count(electron_preparation, "item (vi)")?,
        momentum_arithmetic: count(momentum_arithmetic, "item (viii)")?,
        phase: count(phase, "item (ix)")?,
        pseudopotential_preparation: count(pseudopotential_preparation, "steps 1-7")?,
        pseudopotential_arithmetic: count(pseudopotential_arithmetic, "steps 8-14")?,
        total: count(total, "the block-encoding cost")?,
    })
}

/// Estimate qubitized phase estimation of a first-quantized plane-wave
/// Hamiltonian with GTH pseudopotentials to precision `settings.precision`.
///
/// # Errors
/// [`QError::InvalidInput`] for inputs outside the stated domain, including a
/// `λ_loc` or `λ_nonloc` that is not positive and finite;
/// [`QError::Numeric`] if a count leaves the range this build holds;
/// [`QError::Cancelled`] if `ctx` is cancelled.
pub fn run(ctx: &Ctx, settings: &Settings) -> Result<Estimate> {
    let lattice = &settings.lattice;
    let cost = block_encoding(
        settings.electrons,
        lattice,
        &settings.species,
        &settings.arithmetic,
    )?;
    for (name, value) in [
        ("lambda_local", settings.lambda_local),
        ("lambda_nonlocal", settings.lambda_nonlocal),
        ("precision", settings.precision),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                name,
                format!(
                    "{name} = {value} must be positive and finite; lambda_loc (Eq. (77)) and \
                     lambda_nonloc (Eq. (80)) of Berry et al. are inputs this module does not \
                     compute"
                ),
            ));
        }
    }
    let lambda_kinetic = lambda_kinetic(settings.electrons, lattice)?;
    let lambda_electron =
        lambda_electron(ctx, settings.electrons, lattice, settings.difference_set)?;
    let lambda =
        lambda_kinetic + lambda_electron + settings.lambda_local + settings.lambda_nonlocal;
    let (steps, toffolis) = qpe_toffolis(cost.total, lambda, settings.precision)?;
    let points = lattice.points();
    let bits: u64 = lattice.bits.iter().map(|&n| u64::from(n)).sum();
    let model = format!(
        "first-quantized plane-wave qubitization with GTH pseudopotentials after Berry et al., \
         npj Quantum Inf. 10, 130 (2024), arXiv:2312.07654v2: eta = {eta} electrons, {kinds} \
         nuclear species, n = {n:?} bits per momentum component, Omega = {omega:.6} bohr^3, \
         eps = {eps} Ha. lambda = lambda_T + lambda_V + lambda_loc + lambda_nonloc = {lambda:.6} \
         Ha with lambda_T = {lt:.6} (Eq. (60)), lambda_V = {lv:.6} (Eq. (66), summed over \
         {set}), lambda_loc = {ll:.6} and lambda_nonloc = {ln:.6} AS GIVEN (Eqs. (77), (80) are \
         not computed here). LEADING ORDER block encoding = {be} Toffolis: items (ii) {ii}, (iv) \
         {iv}, (v) {v}, (vi) {vi}, (viii) {viii}, (ix) {ix} of Section VII D and {prep} + \
         {arith} for the pseudopotential's preparation and arithmetic (Section VI D, the stated \
         total 11.25 b^2 + 14 b less its savings, b = {b}, {order} interpolation on {points} \
         points, b_r = {b_r}, norm = {norm} and dot product = {dot} Toffolis as given); items \
         (i) and (iii) and every complexity the source calls O(1) or linear in b are NOT \
         included. steps = ceil(lambda pi/(2 eps)) = {steps}. No logical-qubit total: the source \
         gives no expression; the system register is {system} qubits. {TABLE_CHECK}.",
        eta = settings.electrons,
        kinds = settings.species.len(),
        n = lattice.bits,
        omega = lattice.volume(),
        eps = settings.precision,
        lt = lambda_kinetic,
        lv = lambda_electron,
        set = match settings.difference_set {
            DifferenceSet::Defined => "G_0 as Section II defines it",
            DifferenceSet::Tabulated => "nu_i in [-N_i, N_i], the range of the source's tables",
        },
        ll = settings.lambda_local,
        ln = settings.lambda_nonlocal,
        be = cost.total,
        ii = cost.electron_selection,
        iv = cost.momentum_swaps,
        v = cost.kinetic_selection,
        vi = cost.electron_preparation,
        viii = cost.momentum_arithmetic,
        ix = cost.phase,
        prep = cost.pseudopotential_preparation,
        arith = cost.pseudopotential_arithmetic,
        b = settings.arithmetic.bits,
        order = match settings.arithmetic.interpolation {
            Interpolation::Linear => "linear",
            Interpolation::Quadratic => "quadratic",
        },
        points = settings.arithmetic.interpolation_points,
        b_r = settings.arithmetic.rotation_bits,
        norm = settings.arithmetic.norm_toffolis,
        dot = settings.arithmetic.dot_toffolis,
        system = settings.electrons * bits,
    );
    Ok(Estimate {
        plane_waves: points.iter().product(),
        system_qubits: settings.electrons * bits,
        volume: lattice.volume(),
        lambda_kinetic,
        lambda_electron,
        lambda_local: settings.lambda_local,
        lambda_nonlocal: settings.lambda_nonlocal,
        lambda,
        block_encoding: cost,
        steps,
        toffolis,
        table_check: TABLE_CHECK,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worst_case_costs_are_eqs_c5_and_c15_by_hand() {
        // n = (5, 5, 5), b = 20: (5/2)·75 = 187.5 → 188; 2·225 = 450;
        // 4·20·15 = 1200.
        assert_eq!(worst_case_norm_toffolis([5, 5, 5], 20).unwrap(), 1838);
        assert_eq!(worst_case_dot_toffolis([5, 5, 5], 20).unwrap(), 2063);
        // Eq. (C3) assumes b above the integers' bits.
        assert_eq!(
            worst_case_norm_toffolis([6, 6, 7], 14).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn the_cubic_cell_has_the_volume_and_gramian_of_its_side() {
        let side = 7.5_f64;
        let g = std::f64::consts::TAU / side;
        let lattice = Lattice {
            reciprocal: [[g, 0.0, 0.0], [0.0, g, 0.0], [0.0, 0.0, g]],
            bits: [3, 3, 3],
        };
        assert!((lattice.volume() - side.powi(3)).abs() < 1e-10);
        assert_eq!(lattice.points(), [7, 7, 7]);
        let gram = lattice.gramian();
        assert!((gram[1][1] - g * g).abs() < 1e-15 && gram[0][2].abs() < 1e-15);
    }
}
