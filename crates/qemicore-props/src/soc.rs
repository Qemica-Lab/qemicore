//! Spin–orbit coupling by state interaction: matrix elements between
//! spin-free states, the spin–orbit-coupled states, and phosphorescence.
//!
//! The spin-free states are computed elsewhere and handed in as data — a
//! closed-shell reference with its TDA/CIS singlet and triplet excitations
//! ([`States::Tda`]), or determinant expansions from a CASCI/CASSCF
//! ([`States::Determinants`]) — together with an effective one-electron
//! spin–orbit operator in the same orbitals ([`Operator`]): the bare
//! one-electron Breit–Pauli operator, its mean-field (SOMF) form or the
//! one-centre (AMFI-style) form of
//! `qemicore_ints::relativistic::soc::mean_field`, each also with the
//! one-electron term picture-changed by the spin-free X2C-1e decoupling
//! (`qemicore_ints::relativistic::soc::x2c`); [`ao_operator`] builds any of
//! the six by name. The X2C operators belong with spin-free X2C-1e states —
//! an X2C RHF reference and CIS or CASCI states built over its X2C core
//! (see [`ao_operator`]). Nothing here is
//! two-component: the spin–orbit Hamiltonian is diagonalised in the basis of
//! every `M_S` component of the spin-free states (quasi-degenerate
//! perturbation theory over that basis).
//!
//! # Conventions
//!
//! - **Operator.** `H_SO = −i (α²/2) Σ_k Σ_pq Z^k_pq Σ_στ (s_k)_στ a†_pσ a_qτ`
//!   with `Z^k` real antisymmetric in the orbitals of the states (so
//!   `−i Z^k` is Hermitian) and `α = 1/c`, `c` = [`SPEED_OF_LIGHT_AU`]. An
//!   effective one-electron operator acts exactly in second quantisation;
//!   with the mean-field operator this *is* the SOMF state interaction, with
//!   no further approximation.
//! - **Components.** Each spin-free state of spin `S` contributes `2S + 1`
//!   components, `M = S, S − 1, …, −S`, related by the Condon–Shortley
//!   ladders `S_±|S, M⟩ = √(S(S+1) − M(M±1)) |S, M ± 1⟩`. TDA triplets are
//!   built in that convention directly (`|T, +1⟩ = −a†_{aα} a_{iβ}|0⟩`, the
//!   M = 0 component `(a†_{aα} a_{iα} − a†_{aβ} a_{iβ})/√2`); determinant
//!   states are taken at the projection they are given in and the other
//!   components generated with the ladders.
//! - **Matrix elements** are `⟨S M|H_SO|S′ M′⟩`, reported in cm⁻¹
//!   ([`WAVENUMBERS_PER_HARTREE`]) as complex numbers, with the overall
//!   phase of each spin-free state whatever its solver returned. The
//!   phase-free summary of a pair is the root sum of squares over all
//!   `(M, M′)`, [`PairCoupling::root_sum_square`] — for a singlet and a
//!   triplet, `√(Σ_M |⟨S|H_SO|T_M⟩|²)`, the figure usually quoted.
//! - **Wigner–Eckart.** Within one pair of spin-free states every element is
//!   fixed by three numbers: `⟨S M|H_SO|S′ M′⟩ = ⟨S′ M′; 1 q|S M⟩ V_q`,
//!   `q = M − M′`, with the Condon–Shortley Clebsch–Gordan coefficient
//!   ([`clebsch_gordan`]). [`PairCoupling::reduced`] is `V_q` for
//!   `q = +1, 0, −1`, read from the first element with a nonzero coefficient;
//!   [`PairCoupling::wigner_eckart_residual`] is the largest deviation of the
//!   other elements from it (zero to rounding unless a state is not a spin
//!   eigenfunction). Singlet–singlet elements vanish identically.
//! - **Dipoles** are electronic, `μ = −r`, in the length gauge, in atomic
//!   units, from the position matrices of [`Operator::position`]. Constant
//!   shifts (nuclear charges, a frozen core, the origin) change only the
//!   diagonal and cannot change a transition dipole between orthogonal
//!   states, so none is added.
//! - **Rates.** The spontaneous emission rate of mixed state `k` to the mixed
//!   ground state is the Einstein coefficient `A = 4 ω³ |μ|² / (3 c³)` in
//!   atomic units (`ω` the energy gap, `|μ|²` summed over the three complex
//!   components), converted to s⁻¹ with [`FS_PER_ATOMIC_TIME`]. The thermal
//!   phosphorescence rate averages the three sublevels of the lowest triplet
//!   with Boltzmann weights over their coupled energies at
//!   [`Settings::temperature`].
//!
//! # What is not here
//!
//! - **Zero-field splitting** as a `D`/`E` tensor ([`OutOfScope::ZeroFieldSplitting`]):
//!   the coupled sublevel energies are reported, which is the spin–orbit
//!   second-order splitting within this state space; the spin–spin part and
//!   the effective-Hamiltonian fit to `D`, `E` are not.
//! - **Response-theory SOC for full TDDFT**: states with de-excitation
//!   amplitudes enter, if at all, as the caller's normalised excitation
//!   vector — a pseudo-wavefunction approximation the caller must name.
//!   Quadratic-response spin–orbit couplings are not here
//!   ([`OutOfScope::QuadraticResponse`]).
//! - **Open-shell TDA references** (only a closed-shell reference with
//!   spin-adapted singlets and triplets), **spin-orbit coupled SCF**, and the
//!   **picture change** of the two-electron terms (`qemicore_ints`'s
//!   refusals; the one-electron term has one, [`ao_operator::Kind`]).

use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, FS_PER_ATOMIC_TIME, SPEED_OF_LIGHT_AU, WAVENUMBERS_PER_HARTREE,
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

pub mod ao_operator;
mod determinant;
mod spin;
mod tda;

pub use spin::clebsch_gordan;

use determinant::Expansion;
use spin::SpinMatrix;

/// Default temperature of the thermal phosphorescence average, kelvin.
pub const DEFAULT_TEMPERATURE: f64 = 298.15;

/// Largest deviation of a state's squared norm from one, and of an overlap
/// between distinct states from zero, that is accepted.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// Largest deviation of `⟨S²⟩` from `S(S + 1)` for a determinant state to be
/// taken as a spin eigenfunction.
pub const SPIN_TOLERANCE: f64 = 1e-6;

/// Largest antisymmetry defect of `Z^k`, and symmetry defect of a position
/// matrix, relative to its largest element.
pub const OPERATOR_SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Largest `|H_ab − conj(H_ba)|` of the assembled spin–orbit matrix, relative
/// to its largest element, before it is averaged with its adjoint.
pub const HERMITICITY_TOLERANCE: f64 = 1e-10;

/// Capabilities outside this module, each refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfScope {
    /// The zero-field-splitting tensor (`D`, `E`).
    ZeroFieldSplitting,
    /// Quadratic-response spin–orbit couplings of full TDDFT states.
    QuadraticResponse,
    /// A TDA/TDDFT state interaction on an open-shell reference.
    OpenShellReference,
}

impl OutOfScope {
    /// The refusal a caller returns for this capability.
    #[must_use]
    pub fn refusal(self) -> QError {
        let (what, hint) = match self {
            Self::ZeroFieldSplitting => (
                "the zero-field-splitting tensor (D, E)",
                "the spin-orbit-coupled sublevel energies are reported; the spin-spin term and \
                 the fit of an effective spin Hamiltonian are not implemented",
            ),
            Self::QuadraticResponse => (
                "quadratic-response spin-orbit couplings of TDDFT states",
                "state interaction uses normalised excitation vectors (TDA, CIS, or a named \
                 pseudo-wavefunction approximation for full TDDFT)",
            ),
            Self::OpenShellReference => (
                "spin-orbit state interaction on an open-shell TDA/TDDFT reference",
                "only a closed-shell reference with spin-adapted singlet and triplet \
                 excitations, or determinant-expanded states, are accepted",
            ),
        };
        QError::Unsupported {
            what: what.into(),
            hint: Some(hint.into()),
        }
    }
}

/// The spatial operators, in the orthonormal orbitals the states are written in.
#[derive(Debug, Clone, Copy)]
pub struct Operator<'a> {
    /// `Z^k`, `k = x, y, z`, real antisymmetric, orbitals × orbitals:
    /// `H_SO = −i (α²/2) Σ_k Z^k ⊗ s_k`.
    pub spatial: [&'a Matrix<f64>; 3],
    /// Position matrices `⟨p|r_k|q⟩`, real symmetric, in the same orbitals.
    pub position: [&'a Matrix<f64>; 3],
}

/// One excited state of a closed-shell reference.
#[derive(Debug, Clone, Copy)]
pub struct Excitation<'a> {
    /// Excitation energy above the reference, Hartree.
    pub energy: f64,
    /// Unit-norm amplitudes `X_ia`, indexed `i · n_virtual + a`, orbitals
    /// occupied first: for TDA/CIS the eigenvector itself.
    pub amplitudes: &'a [f64],
}

/// A closed-shell reference and its spin-adapted single excitations.
#[derive(Debug, Clone)]
pub struct Tda<'a> {
    /// Doubly occupied orbitals (the first columns of the orbital basis).
    pub occupied: usize,
    /// Virtual orbitals.
    pub virtuals: usize,
    /// Singlet excitations, ascending.
    pub singlets: Vec<Excitation<'a>>,
    /// Triplet excitations (their `M = 0` vectors), ascending.
    pub triplets: Vec<Excitation<'a>>,
}

/// One determinant-expanded state, in the occupation strings of
/// `qemicore_corr::casci` (spin orbital `2p` = `p α`, `2p + 1` = `p β`).
#[derive(Debug, Clone, Copy)]
pub struct Configuration<'a> {
    /// Total energy, Hartree; only differences are used.
    pub energy: f64,
    /// Ascending occupation strings, all of one `M_S`.
    pub determinants: &'a [u64],
    /// Real unit-norm amplitudes.
    pub coefficients: &'a [f64],
}

/// The spin-free states.
#[derive(Debug, Clone)]
pub enum States<'a> {
    /// A closed-shell reference (energy zero) and its TDA/CIS excitations.
    Tda(Tda<'a>),
    /// Spin eigenfunctions over `orbitals` active orbitals; a frozen core,
    /// doubly occupied, contributes nothing to a one-electron spin–orbit
    /// element (`tr s_k = 0`) and is not represented.
    Determinants {
        /// Spatial orbitals the strings run over (at most 32).
        orbitals: usize,
        /// The states, any order and multiplicity.
        states: Vec<Configuration<'a>>,
    },
}

/// What [`run`] computes from.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    /// The operators, over all orbitals of the states.
    pub operator: Operator<'a>,
    /// The spin-free states.
    pub states: States<'a>,
}

/// Controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Temperature of the thermal phosphorescence average, kelvin; zero is
    /// the lowest sublevel alone.
    pub temperature: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
        }
    }
}

/// One spin-free state.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// `S0`, `S1`, …, `T1`, `T2`, … in energy order per multiplicity (`2S+1`
    /// for others, e.g. `5-1`).
    pub label: String,
    /// `2S + 1`.
    pub multiplicity: usize,
    /// Energy above the lowest spin-free state, Hartree.
    pub energy: f64,
    /// Index of its `M = S` component in the coupled basis; the others follow.
    pub first_component: usize,
}

/// One element `⟨S M|H_SO|S′ M′⟩`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Element {
    /// `2M` of the bra.
    pub bra_twice_m: i64,
    /// `2M′` of the ket.
    pub ket_twice_m: i64,
    /// The element, cm⁻¹.
    pub value: Complex,
}

/// Every element between two spin-free states (`bra < ket`, excluding pairs
/// of singlets, which vanish).
#[derive(Debug, Clone, PartialEq)]
pub struct PairCoupling {
    /// Bra level index.
    pub bra: usize,
    /// Ket level index.
    pub ket: usize,
    /// All `(2S+1)(2S′+1)` elements.
    pub elements: Vec<Element>,
    /// `√(Σ |⟨S M|H_SO|S′ M′⟩|²)`, cm⁻¹.
    pub root_sum_square: f64,
    /// `V_q`, `q = +1, 0, −1`, cm⁻¹ (module docs).
    pub reduced: [Complex; 3],
    /// Largest `|element − CG · V_q|`, cm⁻¹.
    pub wigner_eckart_residual: f64,
}

/// One eigenstate of `H = E + H_SO`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mixed {
    /// Energy, Hartree, on the scale of [`Level::energy`].
    pub energy: f64,
    /// Weight of each spin-free level (summed over its components).
    pub weights: Vec<f64>,
    /// The level with the largest weight.
    pub dominant: usize,
    /// `⟨Ψ_0|μ|Ψ_k⟩` to the mixed ground state, atomic units.
    pub transition_dipole: [Complex; 3],
    /// `f = (2/3) ω |μ|²`.
    pub oscillator_strength: f64,
    /// Einstein `A` to the mixed ground state, s⁻¹.
    pub emission_rate: f64,
}

/// One sublevel of the lowest triplet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sublevel {
    /// Index into [`Coupling::mixed`].
    pub mixed: usize,
    /// Its weight on the triplet.
    pub weight: f64,
    /// Energy above the lowest of the three, cm⁻¹.
    pub splitting: f64,
    /// Einstein `A` to the mixed ground state, s⁻¹.
    pub rate: f64,
}

/// Radiative decay of the lowest triplet.
#[derive(Debug, Clone, PartialEq)]
pub struct Phosphorescence {
    /// The triplet's level index.
    pub triplet: usize,
    /// Its three sublevels, ascending in energy.
    pub sublevels: [Sublevel; 3],
    /// Temperature of the average, kelvin.
    pub temperature: f64,
    /// Boltzmann-averaged rate, s⁻¹.
    pub thermal_rate: f64,
    /// `1 / thermal_rate`, s (infinite for a zero rate).
    pub radiative_lifetime: f64,
}

/// The state interaction.
#[derive(Debug, Clone)]
pub struct Coupling {
    /// Spin-free states.
    pub levels: Vec<Level>,
    /// `(level, 2M)` of every basis function, in order.
    pub basis: Vec<(usize, i64)>,
    /// Couplings between pairs of levels.
    pub pairs: Vec<PairCoupling>,
    /// `E + H_SO` in the basis, Hartree (Hermitian).
    pub hamiltonian: Matrix<Complex>,
    /// Measured `max |H_ab − conj(H_ba)|` before averaging, relative.
    pub hermiticity_error: f64,
    /// Eigenstates, ascending.
    pub mixed: Vec<Mixed>,
    /// The lowest triplet's decay, when there is a triplet.
    pub phosphorescence: Option<Phosphorescence>,
    /// The convention statement, for provenance.
    pub convention: &'static str,
}

/// The convention every element follows, as recorded.
pub const CONVENTION: &str = "<S M|H_SO|S' M'> in cm^-1 with H_SO = -i (alpha^2/2) sum_k Z^k s_k, \
    alpha = 1/c; components M = S..-S with Condon-Shortley ladders; Wigner-Eckart \
    <S M|H|S' M'> = <S' M'; 1 q|S M> V_q, q = M - M'; dipoles electronic, length gauge";

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("soc.{field}"),
        message,
    }
}

/// `Cᵀ Z C` for each component: an AO operator in orbitals `coefficients`
/// (functions × orbitals).
///
/// # Errors
/// Propagates shape mismatches and cancellation.
pub fn to_orbitals(
    ctx: &Ctx,
    ao: &[Matrix<f64>; 3],
    coefficients: &Matrix<f64>,
) -> Result<[Matrix<f64>; 3]> {
    let mut out = Vec::with_capacity(3);
    for m in ao {
        ctx.check_cancelled()?;
        out.push(coefficients.transpose().matmul(m)?.matmul(coefficients)?);
    }
    out.try_into().map_err(|_| QError::Internal {
        location: "soc.to_orbitals".into(),
        message: "three matrices were expected".into(),
    })
}

fn check_operator(operator: &Operator<'_>, orbitals: usize) -> Result<()> {
    for (name, matrices, sign) in [
        ("operator.spatial", operator.spatial, 1.0),
        ("operator.position", operator.position, -1.0),
    ] {
        for (k, m) in matrices.iter().enumerate() {
            if m.rows() != orbitals || m.cols() != orbitals || !m.all_finite() {
                return Err(invalid(
                    name,
                    format!(
                        "component {k} is {}x{} or not finite; {orbitals} orbitals expected",
                        m.rows(),
                        m.cols()
                    ),
                ));
            }
            let scale = m.max_abs().max(f64::MIN_POSITIVE);
            for p in 0..orbitals {
                for q in 0..=p {
                    let defect = (m.get(p, q) + sign * m.get(q, p)).abs();
                    if defect > OPERATOR_SYMMETRY_TOLERANCE * scale {
                        let kind = if sign > 0.0 {
                            "antisymmetric"
                        } else {
                            "symmetric"
                        };
                        return Err(invalid(
                            name,
                            format!(
                                "component {k} is not {kind}: defect {defect:.3e} at ({p}, {q})"
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// How the elements between basis functions are evaluated.
enum Engine<'a> {
    Tda {
        x: Vec<&'a [f64]>,
        components: Vec<tda::Component>,
        /// Contractions of `Z^x, Z^y, Z^z, r_x, r_y, r_z`.
        contractions: Vec<tda::Contractions>,
    },
    Determinants {
        orbitals: usize,
        components: Vec<Expansion>,
        spatial: [Matrix<f64>; 6],
    },
}

impl Engine<'_> {
    /// `⟨a|h ⊗ M|b⟩` for spatial operator `op` (0..3 spin–orbit, 3..6 position).
    fn element(&self, op: usize, spin: &SpinMatrix, a: usize, b: usize) -> Complex {
        match self {
            Self::Tda {
                x,
                components,
                contractions,
            } => tda::element(&contractions[op], x, spin, &components[a], &components[b]),
            Self::Determinants {
                orbitals,
                components,
                spatial,
            } => {
                let n = 2 * orbitals;
                let gamma = components[a].transition_density(&components[b], *orbitals);
                let h = &spatial[op];
                let mut acc = Complex::ZERO;
                for p in 0..n {
                    for q in 0..n {
                        let g = gamma[p * n + q];
                        if g == 0.0 {
                            continue;
                        }
                        let spin_factor = spin[p % 2][q % 2];
                        acc += Complex::real(g * h.get(p / 2, q / 2)) * spin_factor;
                    }
                }
                acc
            }
        }
    }
}

fn label(multiplicity: usize, ordinal: usize) -> String {
    match multiplicity {
        1 => format!("S{ordinal}"),
        3 => format!("T{}", ordinal + 1),
        m => format!("{m}-{}", ordinal + 1),
    }
}

/// Spin-free levels, basis and engine for TDA states.
fn tda_basis<'a>(
    tda: &Tda<'a>,
    operator: &Operator<'_>,
) -> Result<(Vec<Level>, Vec<(usize, i64)>, Engine<'a>)> {
    let (o, v) = (tda.occupied, tda.virtuals);
    if o == 0 || v == 0 {
        return Err(invalid(
            "states.tda",
            "a reference needs occupied and virtual orbitals".into(),
        ));
    }
    check_operator(operator, o + v)?;
    let all: Vec<&Excitation<'_>> = tda.singlets.iter().chain(&tda.triplets).collect();
    for (index, e) in all.iter().enumerate() {
        if e.amplitudes.len() != o * v || e.amplitudes.iter().any(|a| !a.is_finite()) {
            return Err(invalid(
                "states.tda",
                format!(
                    "excitation {index} has {} amplitudes; {} expected, all finite",
                    e.amplitudes.len(),
                    o * v
                ),
            ));
        }
        if !e.energy.is_finite() {
            return Err(invalid("states.tda", format!("excitation {index} energy")));
        }
    }
    for (name, set) in [("singlets", &tda.singlets), ("triplets", &tda.triplets)] {
        for (i, a) in set.iter().enumerate() {
            for (j, b) in set.iter().enumerate().take(i + 1) {
                let dot: f64 = a
                    .amplitudes
                    .iter()
                    .zip(b.amplitudes)
                    .map(|(x, y)| x * y)
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > ORTHONORMALITY_TOLERANCE {
                    return Err(invalid(
                        "states.tda",
                        format!(
                            "{name} {j} and {i} overlap {dot:.3e}; orthonormal amplitudes are \
                             required (a full-TDDFT state enters as its normalised X)"
                        ),
                    ));
                }
            }
        }
    }
    let x: Vec<&[f64]> = all.iter().map(|e| e.amplitudes).collect();
    let mut levels = vec![Level {
        label: "S0".into(),
        multiplicity: 1,
        energy: 0.0,
        first_component: 0,
    }];
    let mut basis = vec![(0, 0)];
    let mut components = vec![tda::Component::Ground];
    for (n, s) in tda.singlets.iter().enumerate() {
        levels.push(Level {
            label: label(1, n + 1),
            multiplicity: 1,
            energy: s.energy,
            first_component: basis.len(),
        });
        basis.push((levels.len() - 1, 0));
        components.push(tda::Component::Excited {
            state: n,
            pattern: tda::singlet(),
        });
    }
    for (n, t) in tda.triplets.iter().enumerate() {
        levels.push(Level {
            label: label(3, n),
            multiplicity: 3,
            energy: t.energy,
            first_component: basis.len(),
        });
        for m in [1, 0, -1] {
            basis.push((levels.len() - 1, 2 * m));
            components.push(tda::Component::Excited {
                state: tda.singlets.len() + n,
                pattern: tda::triplet(m),
            });
        }
    }
    let contractions = operator
        .spatial
        .iter()
        .chain(&operator.position)
        .map(|h| tda::Contractions::new(h, o, v, &x))
        .collect();
    Ok((
        levels,
        basis,
        Engine::Tda {
            x,
            components,
            contractions,
        },
    ))
}

/// Spin-free levels, basis and engine for determinant states.
#[allow(clippy::too_many_lines)]
fn determinant_basis<'a>(
    ctx: &Ctx,
    orbitals: usize,
    states: &[Configuration<'_>],
    operator: &Operator<'_>,
) -> Result<(Vec<Level>, Vec<(usize, i64)>, Engine<'a>)> {
    if orbitals == 0 || orbitals > 32 || states.is_empty() {
        return Err(invalid(
            "states.determinants",
            format!(
                "{orbitals} orbitals and {} states; 1..=32 orbitals and a state are required",
                states.len()
            ),
        ));
    }
    check_operator(operator, orbitals)?;
    let limit = if orbitals == 32 {
        u64::MAX
    } else {
        (1_u64 << (2 * orbitals)) - 1
    };
    // Validate, measure the spin, and generate every component.
    let mut spins = Vec::with_capacity(states.len());
    let mut multiplets: Vec<Vec<Expansion>> = Vec::with_capacity(states.len());
    for (index, state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        let field = "states.determinants";
        if state.determinants.len() != state.coefficients.len()
            || state.determinants.is_empty()
            || !state.energy.is_finite()
            || state.coefficients.iter().any(|c| !c.is_finite())
            || state.determinants.windows(2).any(|w| w[0] >= w[1])
            || state.determinants.iter().any(|&d| d & !limit != 0)
        {
            return Err(invalid(
                field,
                format!(
                    "state {index}: strings must be ascending, within {orbitals} orbitals, one \
                     per finite amplitude, with a finite energy"
                ),
            ));
        }
        let twice_m = determinant::twice_projection(state.determinants[0]);
        if state
            .determinants
            .iter()
            .any(|&d| determinant::twice_projection(d) != twice_m)
        {
            return Err(invalid(field, format!("state {index} mixes M_S sectors")));
        }
        let expansion = Expansion {
            determinants: state.determinants.to_vec(),
            coefficients: state.coefficients.to_vec(),
        };
        let norm = expansion.dot(&expansion);
        if (norm - 1.0).abs() > ORTHONORMALITY_TOLERANCE {
            return Err(invalid(
                field,
                format!("state {index} has squared norm {norm}"),
            ));
        }
        let s2 = expansion.spin_squared(orbitals, twice_m);
        // The 2S whose S(S + 1) is nearest ⟨S²⟩; at most every electron unpaired.
        let twice_s = (0..=2 * i64::from(u8::try_from(orbitals).unwrap_or(32)))
            .min_by(|&a, &b| {
                let gap = |t: i64| (t as f64 / 2.0 * (t as f64 / 2.0 + 1.0) - s2).abs();
                gap(a).total_cmp(&gap(b))
            })
            .unwrap_or(0);
        let s = twice_s as f64 / 2.0;
        if (s * (s + 1.0) - s2).abs() > SPIN_TOLERANCE || twice_m.abs() > twice_s {
            return Err(invalid(
                field,
                format!(
                    "state {index} has <S^2> = {s2:.8}, not a spin eigenvalue within \
                     {SPIN_TOLERANCE:e} (a spin-contaminated or degenerate mixture)"
                ),
            ));
        }
        spins.push(twice_s);
        // Ladder up to M = S, then down to M = −S.
        let mut up = vec![expansion.clone()];
        let mut m = twice_m;
        while m < twice_s {
            let (sh, mh) = (twice_s as f64 / 2.0, m as f64 / 2.0);
            let mut next = up
                .last()
                .map(|v| v.ladder_spin(orbitals, true))
                .unwrap_or_default();
            next.scale(1.0 / (sh * (sh + 1.0) - mh * (mh + 1.0)).sqrt());
            up.push(next);
            m += 2;
        }
        let mut components: Vec<Expansion> = up.into_iter().rev().collect();
        let mut m = twice_m;
        let mut current = expansion;
        while m > -twice_s {
            let (sh, mh) = (twice_s as f64 / 2.0, m as f64 / 2.0);
            let mut next = current.ladder_spin(orbitals, false);
            next.scale(1.0 / (sh * (sh + 1.0) - mh * (mh - 1.0)).sqrt());
            components.push(next.clone());
            current = next;
            m -= 2;
        }
        multiplets.push(components);
    }
    // Orthonormality of every pair of components with one projection.
    for i in 0..states.len() {
        for j in 0..=i {
            if spins[i] != spins[j] {
                continue;
            }
            for (a, b) in multiplets[i].iter().zip(&multiplets[j]) {
                let dot = a.dot(b);
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > ORTHONORMALITY_TOLERANCE {
                    return Err(invalid(
                        "states.determinants",
                        format!(
                            "states {j} and {i} overlap {dot:.3e}; orthonormal states are required"
                        ),
                    ));
                }
            }
        }
    }
    // Levels in energy order within each multiplicity; ordinals per multiplicity.
    let lowest = states
        .iter()
        .map(|s| s.energy)
        .fold(f64::INFINITY, f64::min);
    let mut order: Vec<usize> = (0..states.len()).collect();
    order.sort_by(|&a, &b| {
        states[a]
            .energy
            .total_cmp(&states[b].energy)
            .then(a.cmp(&b))
    });
    let mut levels = Vec::new();
    let mut basis = Vec::new();
    let mut components = Vec::new();
    let mut seen: Vec<(i64, usize)> = Vec::new();
    for &i in &order {
        let multiplicity = usize::try_from(spins[i] + 1).unwrap_or(1);
        let ordinal = if let Some((_, count)) = seen.iter_mut().find(|(s, _)| *s == spins[i]) {
            *count += 1;
            *count - 1
        } else {
            seen.push((spins[i], 1));
            0
        };
        levels.push(Level {
            label: label(multiplicity, ordinal),
            multiplicity,
            energy: states[i].energy - lowest,
            first_component: basis.len(),
        });
        let mut m = spins[i];
        for c in &multiplets[i] {
            basis.push((levels.len() - 1, m));
            components.push(c.clone());
            m -= 2;
        }
    }
    let spatial: [Matrix<f64>; 6] = std::array::from_fn(|k| {
        if k < 3 {
            operator.spatial[k].clone()
        } else {
            operator.position[k - 3].clone()
        }
    });
    Ok((
        levels,
        basis,
        Engine::Determinants {
            orbitals,
            components,
            spatial,
        },
    ))
}

/// `2S` of a multiplicity `2S + 1`.
fn twice_spin(multiplicity: usize) -> i64 {
    i64::try_from(multiplicity).map_or(0, |m| m - 1)
}

/// `2M` for `M = S, S − 1, …, −S`.
fn projections(twice_s: i64) -> impl Iterator<Item = i64> {
    (0..=twice_s).map(move |i| twice_s - 2 * i)
}

fn to_wavenumbers(z: Complex) -> Complex {
    z.scale(WAVENUMBERS_PER_HARTREE)
}

/// The spin–orbit state interaction of `input`.
///
/// # Errors
/// [`QError::InvalidInput`] for operators of the wrong shape or symmetry,
/// amplitudes that are not orthonormal, determinant states that are not spin
/// eigenfunctions or not orthonormal, or a non-finite temperature;
/// [`QError::Numeric`] when the assembled matrix is not Hermitian to
/// [`HERMITICITY_TOLERANCE`]; the eigensolver's refusals and cancellation.
#[allow(clippy::too_many_lines)]
pub fn run(ctx: &Ctx, input: &Input<'_>, settings: Settings) -> Result<Coupling> {
    let ctx = &ctx.child("soc");
    ctx.check_cancelled()?;
    if !settings.temperature.is_finite() || settings.temperature < 0.0 {
        return Err(invalid(
            "settings.temperature",
            format!("{} K is not a temperature", settings.temperature),
        ));
    }
    let (levels, basis, engine) = match &input.states {
        States::Tda(tda) => tda_basis(tda, &input.operator)?,
        States::Determinants { orbitals, states } => {
            determinant_basis(ctx, *orbitals, states, &input.operator)?
        }
    };
    let dim = basis.len();
    let kappa = 0.5 / (SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
    let s = spin::components();
    let one = spin::identity();
    let minus_i_kappa = Complex::new(0.0, -kappa);

    // H_SO and the three dipole matrices, every ordered pair on its own.
    let mut soc = Matrix::<Complex>::zeros(dim, dim);
    let mut dipole: [Matrix<Complex>; 3] = std::array::from_fn(|_| Matrix::zeros(dim, dim));
    for a in 0..dim {
        ctx.check_cancelled()?;
        for b in 0..dim {
            let mut h = Complex::ZERO;
            for (k, sk) in s.iter().enumerate() {
                h += engine.element(k, sk, a, b);
            }
            soc.set(a, b, minus_i_kappa * h);
            // Spin-free: only between components of one multiplicity and M.
            let (la, ma) = basis[a];
            let (lb, mb) = basis[b];
            if ma == mb && levels[la].multiplicity == levels[lb].multiplicity {
                for (k, d) in dipole.iter_mut().enumerate() {
                    d.set(
                        a,
                        b,
                        Complex::real(-1.0) * engine.element(3 + k, &one, a, b),
                    );
                }
            }
        }
    }
    let scale = soc
        .as_slice()
        .iter()
        .fold(f64::MIN_POSITIVE, |m, z| m.max(z.abs()));
    let mut defect = 0.0_f64;
    for a in 0..dim {
        for b in 0..=a {
            defect = defect.max((soc.get(a, b) - soc.get(b, a).conj()).abs());
        }
    }
    let hermiticity_error = defect / scale;
    if hermiticity_error > HERMITICITY_TOLERANCE {
        return Err(QError::Numeric {
            operation: "spin-orbit state interaction".into(),
            message: format!(
                "the spin-orbit matrix is not Hermitian: relative defect {hermiticity_error:.3e}"
            ),
        });
    }
    // Exactly Hermitian, then the spin-free energies on the diagonal.
    let mut hamiltonian = Matrix::<Complex>::zeros(dim, dim);
    for a in 0..dim {
        for b in 0..dim {
            let z = soc.get(a, b) + soc.get(b, a).conj();
            let mut value = Complex::new(0.5 * z.re, 0.5 * z.im);
            if a == b {
                value = Complex::real(value.re + levels[basis[a].0].energy);
            }
            hamiltonian.set(a, b, value);
        }
    }
    for a in 0..dim {
        for b in 0..a {
            hamiltonian.set(a, b, hamiltonian.get(b, a).conj());
        }
        for d in &mut dipole {
            let z = d.get(a, a);
            d.set(a, a, Complex::real(z.re));
        }
    }

    // Pair couplings, in cm^-1.
    let mut pairs = Vec::new();
    for bra in 0..levels.len() {
        for ket in bra + 1..levels.len() {
            let (lb, lk) = (&levels[bra], &levels[ket]);
            if lb.multiplicity == 1 && lk.multiplicity == 1 {
                continue;
            }
            let (sb, sk) = (twice_spin(lb.multiplicity), twice_spin(lk.multiplicity));
            let mut elements = Vec::new();
            let mut reduced: [Option<Complex>; 3] = [None; 3];
            let mut sum = 0.0;
            for (ib, mb) in projections(sb).enumerate() {
                for (ik, mk) in projections(sk).enumerate() {
                    let value = to_wavenumbers(
                        hamiltonian.get(lb.first_component + ib, lk.first_component + ik),
                    );
                    sum += value.norm_sqr();
                    elements.push(Element {
                        bra_twice_m: mb,
                        ket_twice_m: mk,
                        value,
                    });
                    let q = mb - mk;
                    if q.abs() <= 2 {
                        let cg = clebsch_gordan(sk, mk, 2, q, sb, mb);
                        let slot = usize::try_from(1 - q / 2).unwrap_or(0);
                        if cg.abs() > 1e-12 && reduced[slot].is_none() {
                            reduced[slot] = Some(value.scale(1.0 / cg));
                        }
                    }
                }
            }
            let reduced = reduced.map(|v| v.unwrap_or(Complex::ZERO));
            let mut residual = 0.0_f64;
            for e in &elements {
                let q = e.bra_twice_m - e.ket_twice_m;
                let predicted = if q.abs() <= 2 {
                    let slot = usize::try_from(1 - q / 2).unwrap_or(0);
                    reduced[slot].scale(clebsch_gordan(sk, e.ket_twice_m, 2, q, sb, e.bra_twice_m))
                } else {
                    Complex::ZERO
                };
                residual = residual.max((e.value - predicted).abs());
            }
            pairs.push(PairCoupling {
                bra,
                ket,
                elements,
                root_sum_square: sum.sqrt(),
                reduced,
                wigner_eckart_residual: residual,
            });
        }
    }

    // Coupled states and their emission to the coupled ground state.
    let (values, vectors) = hermitian::eigh(ctx, &hamiltonian)?;
    let column = |k: usize| -> Vec<Complex> { (0..dim).map(|a| vectors.get(a, k)).collect() };
    let ground = column(0);
    let au_per_second = 1.0 / (FS_PER_ATOMIC_TIME * 1e-15);
    let mut mixed = Vec::with_capacity(dim);
    for (k, &energy) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        let u = column(k);
        let mut weights = vec![0.0; levels.len()];
        for (a, z) in u.iter().enumerate() {
            weights[basis[a].0] += z.norm_sqr();
        }
        let dominant = (0..levels.len()).fold(
            0,
            |best, l| if weights[l] > weights[best] { l } else { best },
        );
        let transition_dipole: [Complex; 3] = std::array::from_fn(|axis| {
            let mut acc = Complex::ZERO;
            for (a, ga) in ground.iter().enumerate() {
                for (b, ub) in u.iter().enumerate() {
                    let d = dipole[axis].get(a, b);
                    if d != Complex::ZERO {
                        acc += ga.conj() * d * *ub;
                    }
                }
            }
            acc
        });
        let mu2: f64 = transition_dipole.iter().map(|z| z.norm_sqr()).sum();
        let omega = energy - values[0];
        let (oscillator_strength, emission_rate) = if k == 0 {
            (0.0, 0.0)
        } else {
            (
                2.0 / 3.0 * omega * mu2,
                4.0 * omega.powi(3) * mu2 / (3.0 * SPEED_OF_LIGHT_AU.powi(3)) * au_per_second,
            )
        };
        mixed.push(Mixed {
            energy,
            weights,
            dominant,
            transition_dipole,
            oscillator_strength,
            emission_rate,
        });
    }

    // The lowest triplet's three sublevels, when a singlet is the lowest
    // spin-free state for it to decay to.
    let singlet_ground = levels
        .iter()
        .min_by(|a, b| a.energy.total_cmp(&b.energy))
        .is_some_and(|l| l.multiplicity == 1);
    let phosphorescence = levels
        .iter()
        .filter(|_| singlet_ground)
        .enumerate()
        .filter(|(_, l)| l.multiplicity == 3)
        .min_by(|a, b| a.1.energy.total_cmp(&b.1.energy))
        .map(|(t, _)| {
            let mut by_weight: Vec<usize> = (1..dim).collect();
            by_weight.sort_by(|&a, &b| {
                mixed[b].weights[t]
                    .total_cmp(&mixed[a].weights[t])
                    .then(a.cmp(&b))
            });
            let mut chosen: Vec<usize> = by_weight.into_iter().take(3).collect();
            chosen.sort_unstable();
            let base = mixed[chosen[0]].energy;
            let sublevels: [Sublevel; 3] = std::array::from_fn(|i| Sublevel {
                mixed: chosen[i],
                weight: mixed[chosen[i]].weights[t],
                splitting: (mixed[chosen[i]].energy - base) * WAVENUMBERS_PER_HARTREE,
                rate: mixed[chosen[i]].emission_rate,
            });
            let kt = settings.temperature * BOLTZMANN_HARTREE_PER_KELVIN;
            let boltzmann: Vec<f64> = chosen
                .iter()
                .map(|&k| {
                    let gap = mixed[k].energy - base;
                    if kt > 0.0 {
                        (-gap / kt).exp()
                    } else if gap == 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let z: f64 = boltzmann.iter().sum();
            let thermal_rate = sublevels
                .iter()
                .zip(&boltzmann)
                .map(|(s, w)| s.rate * w)
                .sum::<f64>()
                / z;
            Phosphorescence {
                triplet: t,
                sublevels,
                temperature: settings.temperature,
                thermal_rate,
                radiative_lifetime: 1.0 / thermal_rate,
            }
        });
    Ok(Coupling {
        levels,
        basis,
        pairs,
        hamiltonian,
        hermiticity_error,
        mixed,
        phosphorescence,
        convention: CONVENTION,
    })
}

#[cfg(test)]
mod tests;
