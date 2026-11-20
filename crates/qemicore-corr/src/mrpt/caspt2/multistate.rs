//! Multi-state CASPT2: an effective Hamiltonian over several states of one
//! active space, each corrected to second order and coupled to the others
//! through its first-order function.
//!
//! The model space is the `d` lowest states of the spin the sector is
//! high-spin for — the states of a state average. With references `|α⟩`
//! spanning it, each solves its own first-order equations
//!
//! `P_SD (F^α − E_0^α) P_SD Ψ₁^α = −P_SD H|α⟩`, `E_0^α = ⟨α|F^α|α⟩`,
//!
//! in the internally contracted functions generated from `|α⟩` alone (the
//! single-state, single-reference contraction), and the effective
//! Hamiltonian is
//!
//! `H_αβ = ⟨α|H|β⟩ + ⟨α|H|Ψ₁^β⟩`,
//!
//! the second-order effective Hamiltonian `P H Ω⁽¹⁾ P` of quasi-degenerate
//! perturbation theory. It is not symmetric. Its symmetric part
//! `½(H + Hᵀ)` is what is diagonalised here — the choice this crate's
//! QD-NEVPT2 makes too — and the largest difference `|H_αβ − H_βα|` is
//! reported beside the energies, so that a case where the choice matters
//! is visible. Three choices of references and Fock operators, in the
//! formulation of Battaglia and Lindh, J. Chem. Theory Comput. 16, 1555
//! (2020), §2:
//!
//! - [`Variant::Ms`] — the CAS eigenstates, each with the Fock operator of
//!   its own density. The diagonal is state-specific CASPT2 on each state,
//!   bit for bit what [`super::run_report_root`] returns in the frame.
//! - [`Variant::Xms`] — the Fock operator `F^sa` of the equal-weight
//!   average of the model states' densities, for every state, and
//!   references rotated within the model space to diagonalise it there,
//!   `⟨α̃|F^sa|β̃⟩ = 0`. The references are then no longer eigenstates and
//!   `⟨α̃|H|β̃⟩` is not diagonal.
//! - [`Variant::Xdw`] — the rotated references of `Xms`, each with the Fock
//!   operator of a dynamically weighted density `D̄^α = Σ_β ω_α^β D̃^β`,
//!   `ω_α^β = exp(−ζ Δ_αβ²) / Σ_γ exp(−ζ Δ_αγ²)`,
//!   `Δ_αβ = |⟨α̃|H|α̃⟩ − ⟨β̃|H|β̃⟩|`. `ζ = 0` is `Xms`; `ζ → ∞` is
//!   state-specific Fock operators on the rotated references.
//!
//! # What is and is not invariant
//!
//! The rotated references of `Xms` and `Xdw` are fixed by the model space
//! and not by the basis it is given in, as long as the eigenvalues of
//! `F^sa` in the model space are distinct: the energies are then the same
//! from any orthonormal basis of the model space, which `Ms` is not. Two
//! eigenvalues within [`FOCK_DEGENERACY`] are refused, since which
//! references a calculation took would be the eigensolver's choice and,
//! with functions contracted on one reference at a time, the energies
//! depend on it. This contraction is also why the method is not invariant
//! in the stronger sense of a theory contracted on the whole model space.
//!
//! # Shifts and regularisers
//!
//! A level shift or a regulariser of [`Settings`] acts on each state's
//! equations as in the single-state theory. The diagonal of the effective
//! Hamiltonian is each state's reported total — the Hylleraas functional
//! of the unshifted operator, so the corrected energy — and the couplings
//! are `⟨α|H|Ψ̃₁^β⟩` at the amplitudes found, uncorrected: no correction of
//! a coupling is defined here. The IPEA shift is accepted with `Ms`, where
//! it is each state's own; with `Xms` and `Xdw` it is refused, because its
//! definition on a Fock operator that is not the reference's own is not
//! one this module has a check for.
//!
//! # Evaluation
//!
//! In the determinant frame, whatever [`Settings::evaluation`] says, with
//! the frame's ceilings. The factored evaluation agrees with the frame on
//! the diagonal to the convergence of its iteration, but holds no
//! first-order function to couple through.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

use super::{Caspt2Result, Settings, checked_shape, extra_bytes, on_frame};
use crate::mrpt::Reference;
use crate::mrpt::frame::{self, Source, dot, invalid, numeric, occupied};
use crate::{
    casci::{self, ladder},
    dyall,
};

/// The exponent `ζ` of [`Variant::Xdw`] Battaglia and Lindh use, in
/// `Eh⁻²`.
pub const XDW_EXPONENT: f64 = 50.0;

/// Difference of two eigenvalues of the state-averaged Fock operator in
/// the model space, in Hartree, at or under which the rotated references
/// of [`Variant::Xms`] and [`Variant::Xdw`] are not defined and the
/// calculation is refused.
pub const FOCK_DEGENERACY: f64 = 1e-8;

/// Largest deviation from orthonormality of a supplied basis of the model
/// space.
const ORTHOGONALITY: f64 = 1e-10;

/// Which multi-state CASPT2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Variant {
    /// MS-CASPT2: CAS eigenstates, state-specific Fock operators.
    Ms,
    /// XMS-CASPT2: the state-averaged Fock operator and the references
    /// that diagonalise it in the model space.
    Xms,
    /// XDW-CASPT2: the references of [`Self::Xms`] with Fock operators of
    /// dynamically weighted densities.
    Xdw {
        /// The exponent `ζ` of the weights, in `Eh⁻²`; [`XDW_EXPONENT`]
        /// is the published choice.
        exponent: f64,
    },
}

/// Multi-state CASPT2 over the lowest states of one spin
/// ([`run_multistate`]). Energies are electronic, the supplied constant
/// included once.
#[derive(Debug, Clone)]
pub struct MultiState {
    /// The variant evaluated.
    pub variant: Variant,
    /// CAS energies of the model space's eigenstates, ascending.
    pub cas_energies: Vec<f64>,
    /// The references in columns over those eigenstates: the identity for
    /// [`Variant::Ms`], the rotation that diagonalises the state-averaged
    /// Fock operator otherwise.
    pub rotation: Matrix<f64>,
    /// The weights `ω_α^β` of [`Variant::Xdw`], row `α` the mixture state
    /// `α`'s Fock operator is built from; `None` for the other variants.
    pub weights: Option<Matrix<f64>>,
    /// CASPT2 on each reference, in the order of [`Self::rotation`]'s
    /// columns: its `total` is the diagonal of [`Self::effective`].
    pub states: Vec<Caspt2Result>,
    /// The effective Hamiltonian over the references, symmetrised.
    pub effective: Matrix<f64>,
    /// Largest `|H_αβ − H_βα|` before it was symmetrised.
    pub asymmetry: f64,
    /// Its eigenvalues, ascending: the multi-state energies.
    pub energies: Vec<f64>,
    /// Its eigenvectors in columns over the CAS eigenstates: each
    /// multi-state function's zeroth-order part.
    pub mixing: Matrix<f64>,
}

impl MultiState {
    /// The method with the options that define its numbers.
    #[must_use]
    pub fn label(&self) -> String {
        let name = match self.variant {
            Variant::Ms => "MS-CASPT2".to_owned(),
            Variant::Xms => "XMS-CASPT2".to_owned(),
            Variant::Xdw { exponent } => format!("XDW-CASPT2 (exponent {exponent})"),
        };
        match self
            .states
            .first()
            .map(Caspt2Result::label)
            .as_deref()
            .and_then(|label| label.strip_prefix("CASPT2 "))
        {
            Some(options) => format!("{name} {options}"),
            None => name,
        }
    }
}

/// `Σ_tu f_tu E_tu` applied to a vector over a sector's determinants,
/// ascending; `f` over the active orbitals.
fn apply_one_body(f: &Matrix<f64>, determinants: &[u64], x: &[f64]) -> Vec<f64> {
    let m = f.rows();
    let mut out = vec![0.0; x.len()];
    for (&state, &amplitude) in determinants.iter().zip(x) {
        if amplitude == 0.0 {
            continue;
        }
        for q in occupied(state) {
            let (without, first) = ladder(state, q, false).expect("occupied");
            for t in 0..m {
                if let Some((target, second)) = ladder(without, 2 * t + q % 2, true)
                    && let Ok(at) = determinants.binary_search(&target)
                {
                    out[at] += first * second * f.get(t, q / 2) * amplitude;
                }
            }
        }
    }
    out
}

/// `Σ_k columns[k] · weights[(k, j)]`.
fn combine(columns: &[Vec<f64>], weights: &Matrix<f64>, j: usize) -> Vec<f64> {
    let mut out = vec![0.0; columns[0].len()];
    for (k, column) in columns.iter().enumerate() {
        let weight = weights.get(k, j);
        if weight != 0.0 {
            for (target, &value) in out.iter_mut().zip(column) {
                *target += weight * value;
            }
        }
    }
    out
}

/// `a · b` for square matrices of one size.
fn product(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let n = a.rows();
    let mut out = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            let mut value = 0.0;
            for k in 0..n {
                value += a.get(i, k) * b.get(k, j);
            }
            out.set(i, j, value);
        }
    }
    out
}

/// Multi-state CASPT2 over the `count` lowest states of the spin the
/// sector is high-spin for, in the orbitals supplied — for a
/// state-averaged CASSCF, its states (module documentation for the three
/// variants, the symmetrisation and what the shifts do).
///
/// # Errors
/// As [`super::run`] in the frame evaluation, and the refusals of
/// [`casci::lowest_of_spin`] for the model space;
/// [`QError::InvalidInput`] for fewer than two states and an exponent that
/// is negative or not finite; [`QError::Unsupported`] for an IPEA shift
/// with [`Variant::Xms`] or [`Variant::Xdw`], and for two eigenvalues of
/// the state-averaged Fock operator in the model space within
/// [`FOCK_DEGENERACY`].
pub fn run_multistate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    count: usize,
    variant: Variant,
    settings: &Settings,
) -> Result<MultiState> {
    multistate(ctx, reference, count, variant, settings, None)
}

/// [`run_multistate`] from another orthonormal basis of the same model
/// space: column `α` of `start` is a starting state over the CAS
/// eigenstates. [`Variant::Xms`] and [`Variant::Xdw`] return the energies
/// of [`run_multistate`] from any such basis; [`Variant::Ms`] takes the
/// columns as its references and does not. For the tests of exactly that.
///
/// # Errors
/// As [`run_multistate`], and [`QError::InvalidInput`] for a `start` that
/// is not a `count × count` orthogonal matrix.
#[doc(hidden)]
pub fn run_multistate_from(
    ctx: &Ctx,
    reference: &Reference<'_>,
    count: usize,
    variant: Variant,
    settings: &Settings,
    start: &Matrix<f64>,
) -> Result<MultiState> {
    multistate(ctx, reference, count, variant, settings, Some(start))
}

fn checked_start(count: usize, start: &Matrix<f64>) -> Result<()> {
    let square = start.rows() == count && start.cols() == count;
    let orthonormal = square
        && (0..count).all(|i| {
            (0..count).all(|j| {
                let overlap = dot(start.column(i), start.column(j));
                (overlap - f64::from(u8::from(i == j))).abs() <= ORTHOGONALITY
            })
        });
    if orthonormal {
        Ok(())
    } else {
        Err(invalid(
            "corr.mrpt.caspt2.multistate.start",
            format!("the starting basis must be a {count} x {count} orthogonal matrix"),
        ))
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "the model space, its references, their Fock operators and the effective \
              Hamiltonian read in order"
)]
fn multistate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    count: usize,
    variant: Variant,
    settings: &Settings,
    start: Option<&Matrix<f64>>,
) -> Result<MultiState> {
    let ctx = ctx.child("corr/mrpt/ms-caspt2");
    ctx.check_cancelled()?;
    if count < 2 {
        return Err(invalid(
            "corr.mrpt.caspt2.multistate.states",
            format!("a multi-state treatment couples two or more states; got {count}"),
        ));
    }
    if let Variant::Xdw { exponent } = variant
        && !(exponent.is_finite() && exponent >= 0.0)
    {
        return Err(invalid(
            "corr.mrpt.caspt2.multistate.exponent",
            format!("the exponent of the weights must be finite and not negative, not {exponent}"),
        ));
    }
    if let Some(start) = start {
        checked_start(count, start)?;
    }
    let h = reference.hamiltonian;
    let space = reference.space;
    let sector = reference.sector;
    let shape = checked_shape(h.one_body.rows(), space, sector, settings)?;
    if settings.ipea != 0.0 && variant != Variant::Ms {
        return Err(QError::Unsupported {
            what: "an IPEA shift with XMS- or XDW-CASPT2: the shift is defined on the \
                   quasi-canonical orbitals and occupations of a reference's own Fock operator, \
                   and these variants use another"
                .into(),
            hint: Some("use MS-CASPT2 with the IPEA shift, or no IPEA shift".into()),
        });
    }
    let extra = extra_bytes(&shape, settings);
    let vectors = (count as u64)
        .checked_mul(shape.support as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| {
            invalid(
                "corr.mrpt.caspt2.multistate.states",
                "coupling vectors overflow".into(),
            )
        })?;
    ctx.memory()
        .check(shape.frame_bytes(space, sector)? + extra + vectors)?;
    let _extra = Reservation::new(&ctx, extra + vectors)?;

    // The model space: the eigenstates, and the basis of it to start from.
    let first = casci::Root::OfSpin { index: 0, count };
    let operator = dyall::run_root(&ctx, h, space, sector, first)?;
    let active = operator.active_hamiltonian();
    let m = space.active.len();
    let roots = casci::lowest_of_spin(&ctx, active, sector, count)?;
    let determinants = &roots[0].reference.determinants;
    let eigen: Vec<Vec<f64>> = roots
        .iter()
        .map(|root| root.reference.coefficients.clone())
        .collect();
    let cas_energies: Vec<f64> = roots.iter().map(|root| root.reference.energy).collect();
    let eigenstates = variant == Variant::Ms && start.is_none();
    let mut rotation = start.map_or_else(|| Matrix::identity(count), Clone::clone);
    let density = |coefficients: &[f64]| -> Result<Matrix<f64>> {
        let found = casci::one_particle_density(
            &ctx,
            m,
            sector,
            &casci::Reference {
                active_energy: 0.0,
                energy: 0.0,
                determinants: determinants.clone(),
                coefficients: coefficients.to_vec(),
                residual_norm: 0.0,
                norm_error: 0.0,
            },
        )?;
        found.alpha.axpy(1.0, &found.beta)
    };
    let vectors_of = |rotation: &Matrix<f64>| -> Vec<Vec<f64>> {
        (0..count).map(|j| combine(&eigen, rotation, j)).collect()
    };

    // The references: for XMS and XDW, the rotation of the starting basis
    // that diagonalises the state-averaged Fock operator among them.
    let mut averaged = None;
    if variant != Variant::Ms {
        let starting = vectors_of(&rotation);
        let mut mean: Matrix<f64> = Matrix::square(m);
        for vector in &starting {
            mean = mean.axpy(1.0 / count as f64, &density(vector)?)?;
        }
        let fock = dyall::fock_of_density(&ctx, h, space, &mean)?;
        let mut block = Matrix::square(m);
        for (t, &p) in space.active.iter().enumerate() {
            for (u, &q) in space.active.iter().enumerate() {
                block.set(t, u, 0.5 * (fock.get(p, q) + fock.get(q, p)));
            }
        }
        // The core part of the operator is one constant on the diagonal.
        let mut model = Matrix::square(count);
        for (j, ket) in starting.iter().enumerate() {
            let image = apply_one_body(&block, determinants, ket);
            for (i, bra) in starting.iter().enumerate() {
                model.set(i, j, dot(bra, &image));
            }
        }
        for i in 0..count {
            for j in 0..i {
                let value = 0.5 * (model.get(i, j) + model.get(j, i));
                model.set(i, j, value);
                model.set(j, i, value);
            }
        }
        let (values, vectors) = linalg::eigh(&ctx, &model)?;
        if let Some(pair) = values
            .windows(2)
            .find(|pair| pair[1] - pair[0] <= FOCK_DEGENERACY)
        {
            return Err(QError::Unsupported {
                what: format!(
                    "rotated references for a model space in which the state-averaged Fock \
                     operator has two eigenvalues {:.3e} Eh apart: within {FOCK_DEGENERACY:e} Eh \
                     which references are taken would be the eigensolver's choice",
                    pair[1] - pair[0]
                ),
                hint: Some("MS-CASPT2 keeps the CAS eigenstates as references".into()),
            });
        }
        rotation = product(&rotation, &vectors);
        averaged = Some(fock);
    }
    let references = if eigenstates {
        eigen.clone()
    } else {
        vectors_of(&rotation)
    };
    let densities: Vec<Matrix<f64>> = references
        .iter()
        .map(|vector| density(vector))
        .collect::<Result<_>>()?;
    // `⟨α|H|β⟩` among the references, electronic with the constant.
    let bare = |i: usize, j: usize, energies: &[f64]| -> f64 {
        (0..count).fold(0.0, |sum, k| {
            sum + rotation.get(k, i) * energies[k] * rotation.get(k, j)
        })
    };
    let active_energies: Vec<f64> = roots
        .iter()
        .map(|root| root.reference.active_energy)
        .collect();

    let weights = match variant {
        Variant::Xdw { exponent } => {
            let mut weights = Matrix::square(count);
            for a in 0..count {
                let terms: Vec<f64> = (0..count)
                    .map(|b| {
                        let gap = bare(a, a, &cas_energies) - bare(b, b, &cas_energies);
                        (-exponent * gap * gap).exp()
                    })
                    .collect();
                let sum: f64 = terms.iter().sum();
                for (b, term) in terms.iter().enumerate() {
                    weights.set(a, b, term / sum);
                }
            }
            Some(weights)
        }
        Variant::Ms | Variant::Xms => None,
    };

    let mut states = Vec::with_capacity(count);
    // `raw[(i, j)] = ⟨I|H|J⟩ + ⟨I|H|Ψ₁ᴶ⟩`, from state `J`'s frame.
    let mut raw: Matrix<f64> = Matrix::square(count);
    for j in 0..count {
        ctx.check_cancelled()?;
        let own;
        let fock = match (&averaged, &weights) {
            (Some(fock), None) => fock,
            (_, Some(weights)) => {
                let mut mixed: Matrix<f64> = Matrix::square(m);
                for (b, density) in densities.iter().enumerate() {
                    mixed = mixed.axpy(weights.get(j, b), density)?;
                }
                own = dyall::fock_of_density(&ctx, h, space, &mixed)?;
                &own
            }
            (None, None) => {
                own = dyall::fock_of_density(&ctx, h, space, &densities[j])?;
                &own
            }
        };
        let memory = Reservation::new(&ctx, shape.retained_bytes())?;
        let built = frame::assemble(
            &ctx,
            reference,
            &shape,
            memory,
            &Source {
                fock,
                active,
                determinants,
                coefficients: &references[j],
                active_energy: if eigenstates {
                    active_energies[j]
                } else {
                    bare(j, j, &active_energies)
                },
                energy: if eigenstates {
                    cas_energies[j]
                } else {
                    bare(j, j, &cas_energies)
                },
                density: densities[j].clone(),
                model: (!eigenstates).then_some(eigen.as_slice()),
            },
        )?;
        let others: Vec<usize> = (0..count).filter(|&i| i != j).collect();
        let actions: Vec<Vec<f64>> = others
            .iter()
            .map(|&i| built.action(&ctx, determinants, &references[i]))
            .collect::<Result<_>>()?;
        let (result, couplings) = on_frame(
            &ctx,
            &built.frame,
            shape.functions,
            settings,
            true,
            &actions,
        )?;
        raw.set(j, j, result.total);
        for (&i, coupling) in others.iter().zip(couplings) {
            let direct = if eigenstates {
                0.0
            } else {
                bare(i, j, &cas_energies)
            };
            raw.set(i, j, direct + coupling);
        }
        states.push(result);
    }

    let mut effective = Matrix::square(count);
    let mut asymmetry = 0.0_f64;
    for i in 0..count {
        effective.set(i, i, raw.get(i, i));
        for j in 0..i {
            asymmetry = asymmetry.max((raw.get(i, j) - raw.get(j, i)).abs());
            let value = 0.5 * (raw.get(i, j) + raw.get(j, i));
            effective.set(i, j, value);
            effective.set(j, i, value);
        }
    }
    if !effective.all_finite() {
        return Err(numeric(
            "corr/mrpt/ms-caspt2",
            "nonfinite effective Hamiltonian".into(),
        ));
    }
    let (energies, vectors) = linalg::eigh(&ctx, &effective)?;
    let mixing = product(&rotation, &vectors);
    ctx.check_cancelled()?;
    Ok(MultiState {
        variant,
        cas_energies,
        rotation,
        weights,
        states,
        effective,
        asymmetry,
        energies,
        mixing,
    })
}
