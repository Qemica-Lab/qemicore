//! `ActiveSpaceSelector`: the trait an active-space predictor implements,
//! with the five deterministic rules as its default.
//!
//! The rules themselves are [`super::window`], [`super::by_occupation`] over
//! [`super::natural_orbitals`], [`super::avas`], [`super::by_entropy`] and
//! [`super::picked`];
//! [`Deterministic`] is the dispatch over them that the workflow used to hold,
//! moved here unchanged so the trait, its default and the functions it calls
//! live in one crate. The workflow's selection is [`Deterministic::select`]
//! bit for bit.
//!
//! A provider of any other kind goes through [`recorded`], which applies the
//! never-worse check below and falls back to the deterministic rule the job
//! asked for.
//!
//! # The never-worse check
//!
//! What an active space costs and what it misses are only known once the
//! solver has run, so the check holds a proposal to what *can* be known
//! before, and to the deterministic choice beside it:
//!
//! - **Same size.** The proposal has the default's active electrons and
//!   orbitals. A different size is a different calculation — another qubit
//!   count, another one-norm — and not a better choice of the same one.
//! - **Well formed.** The coefficients have the reference's shape and are
//!   orthonormal in the AO metric to [`ORTHONORMALITY_TOLERANCE`]; the core
//!   and active indices are ascending, distinct and in range; the core holds
//!   the electrons the active space does not.
//! - **The reference determinant is inside.** Every core orbital lies in the
//!   reference's occupied space, and the core and active orbitals together
//!   span it, each to [`ORTHONORMALITY_TOLERANCE`]. Then the reference
//!   determinant is a configuration of the space, and a variational solver
//!   in it cannot return an energy above the reference's. Every
//!   deterministic rule here has this property by construction.
//!
//! The check does not show that a proposal's correlation energy is at least
//! the default's; that needs both spaces solved, which costs what the
//! selector exists to avoid.
//!
//! # What is not here
//!
//! - **An open-shell selector.** [`super::window_open`] is not behind the
//!   trait: no open-shell job selects by any rule but the window.
//! - **A learned selector.** [`Deterministic`] is the selector in this
//!   crate. `qemicore-ai` held a learned one until 2026-11-18, when it was
//!   removed as dominated by the deterministic rules; the trait stays for
//!   selectors an entry point injects.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{
    Boundary, Compare, DecisionSite, InputHash, Judge, ProviderIdentity, Recorded, Value, Verdict,
    decide, json,
};
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_scf::rhf::RhfResult;
use qemicore_tensor::dense::Matrix;

use super::ActiveSpace;

/// How far `Cᵀ S C` and the occupied-span overlaps may sit from exact.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// Provider id of the deterministic rules.
pub const DETERMINISTIC_ID: &str = "qemicore.corr.active.rules";

/// The two-electron integrals the natural-orbital rules read.
#[derive(Clone, Copy)]
pub enum Integrals<'a> {
    /// The dense `nbf⁴` AO array.
    Dense(&'a [f64]),
    /// Cholesky or density-fitting factors of it.
    Factors(&'a [Matrix<f64>]),
}

impl Integrals<'_> {
    /// MP2 natural orbitals of `reference`, from whichever form is held.
    ///
    /// # Errors
    /// As [`super::natural_orbitals`] and [`super::factorized::natural_orbitals`].
    pub fn natural(&self, ctx: &Ctx, reference: &RhfResult) -> Result<super::NaturalOrbitals> {
        match self {
            Self::Dense(eri) => super::natural_orbitals(
                ctx,
                eri,
                &reference.coefficients,
                &reference.orbital_energies,
                reference.n_occupied,
            ),
            Self::Factors(vectors) => super::factorized::natural_orbitals(
                ctx,
                vectors,
                &reference.coefficients,
                &reference.orbital_energies,
                reference.n_occupied,
            ),
        }
    }
}

/// A selection rule and its parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum Rule {
    /// The canonical window around the Fermi level.
    Window,
    /// MP2 natural orbitals, by occupation.
    Natural,
    /// Projection onto chosen atomic orbitals.
    Avas {
        /// The basis functions projected onto.
        functions: Vec<usize>,
        /// The overlap an orbital must reach.
        threshold: f64,
    },
    /// Projection onto atomic orbitals of a minimal reference basis.
    AvasMinimal {
        /// The reference basis the atomic orbitals are taken from.
        basis: String,
        /// The functions of that basis projected onto.
        functions: Vec<usize>,
        /// The overlap an orbital must reach.
        threshold: f64,
    },
    /// MP2 natural orbitals, by single-orbital entropy.
    Entropy {
        /// The fraction of the largest entropy an orbital must reach.
        fraction: f64,
    },
    /// Canonical orbitals named one by one.
    Picked {
        /// The reference columns picked, ascending.
        orbitals: Vec<usize>,
    },
}

impl Rule {
    /// The rule's spelling in a job.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Natural => "natural",
            Self::Avas { .. } | Self::AvasMinimal { .. } => "avas",
            Self::Entropy { .. } => "entropy",
            Self::Picked { .. } => "picked",
        }
    }
}

/// What the job asked for: a size and a rule. AVAS and the entropy rule
/// choose their own size and read neither count; a pick's size is its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// Active electrons.
    pub electrons: usize,
    /// Active orbitals.
    pub orbitals: usize,
    /// The rule.
    pub rule: Rule,
}

/// What a selection is made from.
#[derive(Clone, Copy)]
pub struct SelectionInputs<'a> {
    /// The molecule.
    pub mol: &'a Molecule,
    /// Its basis.
    pub basis: &'a BasisSet,
    /// The integral engine, for the AO overlap AVAS and the check read.
    pub engine: &'a dyn IntegralEngine,
    /// The two-electron integrals.
    pub integrals: Integrals<'a>,
    /// The closed-shell reference.
    pub reference: &'a RhfResult,
}

/// An active space and the orbitals it is a space of.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// `nbf × nmo`: canonical for the window, canonical with columns moved
    /// for a pick, rotated for the other rules.
    pub coefficients: Matrix<f64>,
    /// The space, over the columns of `coefficients`.
    pub space: ActiveSpace,
    /// The natural occupation of each active orbital, for the natural and
    /// entropy rules.
    pub occupations: Option<Vec<f64>>,
    /// Each active orbital's AVAS projection.
    pub projections: Option<Vec<f64>>,
    /// The single-orbital entropies the entropy rule chose by.
    pub entropies: Option<Vec<f64>>,
}

/// Something that chooses an active space.
pub trait ActiveSpaceSelector: Send + Sync {
    /// Who this is; fixed for the selector's lifetime.
    fn identity(&self) -> &ProviderIdentity;

    /// Choose the space. Callers outside the workflow's default path should
    /// use [`recorded`], which checks and records the choice.
    ///
    /// # Errors
    /// Whatever stopped the choice; [`recorded`] falls back on any error but
    /// a cancellation.
    fn select(
        &self,
        ctx: &Ctx,
        inputs: &SelectionInputs<'_>,
        request: &Request,
    ) -> Result<Selection>;
}

/// The five deterministic rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deterministic {
    identity: ProviderIdentity,
}

impl Default for Deterministic {
    fn default() -> Self {
        Self {
            identity: ProviderIdentity::deterministic(DETERMINISTIC_ID),
        }
    }
}

impl ActiveSpaceSelector for Deterministic {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn select(
        &self,
        ctx: &Ctx,
        inputs: &SelectionInputs<'_>,
        request: &Request,
    ) -> Result<Selection> {
        let reference = inputs.reference;
        let nmo = reference.coefficients.cols();
        let mut projections = None;
        let mut entropies = None;
        let (coefficients, space, occupations) = match &request.rule {
            Rule::Avas {
                functions,
                threshold,
            } => {
                let overlap = ao_overlap(ctx, inputs)?;
                let chosen = super::avas(
                    ctx,
                    &overlap,
                    &reference.coefficients,
                    reference.n_occupied,
                    functions,
                    *threshold,
                )?;
                projections = Some(chosen.projections);
                (chosen.coefficients, chosen.space, None)
            }
            Rule::AvasMinimal {
                basis,
                functions,
                threshold,
            } => {
                let (reference_overlap, cross) = reference_overlaps(ctx, inputs, basis, functions)?;
                let chosen = super::avas_reference(
                    ctx,
                    &reference_overlap,
                    &cross,
                    &reference.coefficients,
                    reference.n_occupied,
                    *threshold,
                )?;
                projections = Some(chosen.projections);
                (chosen.coefficients, chosen.space, None)
            }
            Rule::Natural => {
                let natural = inputs.integrals.natural(ctx, reference)?;
                let space = super::by_occupation(&natural, request.electrons, request.orbitals)?;
                let occupations = space
                    .active
                    .iter()
                    .map(|&k| natural.occupations[k])
                    .collect::<Vec<_>>();
                (natural.coefficients, space, Some(occupations))
            }
            Rule::Entropy { fraction } => {
                let natural = inputs.integrals.natural(ctx, reference)?;
                let (space, chosen) = super::by_entropy(&natural, *fraction)?;
                let occupations = space
                    .active
                    .iter()
                    .map(|&k| natural.occupations[k])
                    .collect::<Vec<_>>();
                entropies = Some(chosen);
                (natural.coefficients, space, Some(occupations))
            }
            Rule::Window => {
                let canonical = super::window(
                    reference.n_occupied,
                    nmo,
                    request.electrons,
                    request.orbitals,
                )?;
                (reference.coefficients.clone(), canonical, None)
            }
            Rule::Picked { orbitals } => {
                let chosen =
                    super::picked(&reference.coefficients, reference.n_occupied, orbitals)?;
                (chosen.coefficients, chosen.space, None)
            }
        };
        Ok(Selection {
            coefficients,
            space,
            occupations,
            projections,
            entropies,
        })
    }
}

fn ao_overlap(ctx: &Ctx, inputs: &SelectionInputs<'_>) -> Result<Matrix<f64>> {
    inputs.engine.one_electron(
        ctx,
        inputs.mol,
        inputs.basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )
}

/// The overlap of the chosen functions of a reference basis among themselves
/// (`m × m`) and with the working basis (`m × nbf`): one overlap over the union
/// of the two shell lists, sliced.
fn reference_overlaps(
    ctx: &Ctx,
    inputs: &SelectionInputs<'_>,
    basis: &str,
    functions: &[usize],
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let reference = BasisSet::build(basis, inputs.mol)?;
    let nbf = inputs.basis.n_functions();
    let available = reference.n_functions();
    if functions.is_empty() || functions.iter().any(|&f| f >= available) {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: format!(
                "AVAS needs atomic orbitals to project on, each one of the {available} \
                 functions of {basis}"
            ),
        });
    }
    let mut shells = inputs.basis.shells.clone();
    shells.extend(reference.shells.iter().cloned());
    let union = BasisSet {
        shells,
        name: format!("{}+{basis}", inputs.basis.name),
    };
    let overlap = inputs.engine.one_electron(
        ctx,
        inputs.mol,
        &union,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let m = functions.len();
    let mut reference_overlap = Matrix::zeros(m, m);
    let mut cross = Matrix::zeros(m, nbf);
    for (p, &fp) in functions.iter().enumerate() {
        for (q, &fq) in functions.iter().enumerate() {
            reference_overlap.set(p, q, overlap.get(nbf + fp, nbf + fq));
        }
        for nu in 0..nbf {
            cross.set(p, nu, overlap.get(nbf + fp, nu));
        }
    }
    Ok((reference_overlap, cross))
}

/// Run `selector` under the never-worse check of this module, falling back
/// to the deterministic rule `request` names, and record the decision.
///
/// # Errors
/// A cancellation, or the deterministic rule's own failure when it runs.
pub fn recorded(
    ctx: &Ctx,
    selector: &dyn ActiveSpaceSelector,
    inputs: &SelectionInputs<'_>,
    request: &Request,
) -> Result<Recorded<Selection>> {
    let default = Deterministic::default();
    let judge = Check { ctx, inputs };
    decide(
        ctx,
        &Boundary {
            site: DecisionSite::ActiveSpace,
            provider: selector.identity(),
            default: default.identity(),
            input_hash: input_hash(inputs, request),
        },
        &judge,
        |ctx| selector.select(ctx, inputs, request),
        |ctx| default.select(ctx, inputs, request),
    )
}

fn input_hash(
    inputs: &SelectionInputs<'_>,
    request: &Request,
) -> qemicore_common::hash::ContentHash {
    let reference = inputs.reference;
    let mut hash = InputHash::new(DecisionSite::ActiveSpace)
        .text(&inputs.basis.name)
        .count(inputs.mol.atoms.len());
    for atom in &inputs.mol.atoms {
        let p = atom.position;
        hash = hash.floats(&[f64::from(atom.z), p.x, p.y, p.z]);
    }
    hash = hash
        .count(reference.n_occupied)
        .floats(reference.coefficients.as_slice())
        .floats(&reference.orbital_energies)
        .count(request.electrons)
        .count(request.orbitals)
        .text(request.rule.name());
    hash = match &request.rule {
        Rule::Avas {
            functions,
            threshold,
        } => {
            let mut hash = hash.count(functions.len());
            for &f in functions {
                hash = hash.count(f);
            }
            hash.floats(&[*threshold])
        }
        Rule::AvasMinimal {
            basis,
            functions,
            threshold,
        } => {
            let mut hash = hash.text(basis).count(functions.len());
            for &f in functions {
                hash = hash.count(f);
            }
            hash.floats(&[*threshold])
        }
        Rule::Entropy { fraction } => hash.floats(&[*fraction]),
        Rule::Picked { orbitals } => {
            let mut hash = hash.count(orbitals.len());
            for &k in orbitals {
                hash = hash.count(k);
            }
            hash
        }
        Rule::Window | Rule::Natural => hash,
    };
    // The integrals are named by their form and size: they are the AO
    // integrals of the molecule and basis already hashed.
    match inputs.integrals {
        Integrals::Dense(eri) => hash.text("dense").count(eri.len()),
        Integrals::Factors(vectors) => hash.text("factors").count(vectors.len()),
    }
    .finish()
}

struct Check<'a> {
    ctx: &'a Ctx,
    inputs: &'a SelectionInputs<'a>,
}

/// `Σ_ij (Aᵀ S B)_ij²` over the columns `a` of `left` and `b` of `right`.
fn captured(left: &Matrix<f64>, a: &[usize], sx: &Matrix<f64>, b: &[usize]) -> f64 {
    let nbf = left.rows();
    let mut sum = 0.0;
    for &i in a {
        for &j in b {
            let mut dot = 0.0;
            for mu in 0..nbf {
                dot += left.get(mu, i) * sx.get(mu, j);
            }
            sum += dot * dot;
        }
    }
    sum
}

impl Check<'_> {
    fn well_formed(&self, proposal: &Selection, wanted_core: usize) -> Result<Option<String>> {
        let reference = &self.inputs.reference.coefficients;
        let c = &proposal.coefficients;
        let (nbf, nmo) = (reference.rows(), reference.cols());
        if c.rows() != nbf || c.cols() != nmo {
            return Ok(Some(format!(
                "the coefficients are {}×{}, not the reference's {nbf}×{nmo}",
                c.rows(),
                c.cols()
            )));
        }
        if !c.all_finite() {
            return Ok(Some("the coefficients are not finite".into()));
        }
        let space = &proposal.space;
        let ascending = |v: &[usize]| v.windows(2).all(|w| w[0] < w[1]);
        if !ascending(&space.core)
            || !ascending(&space.active)
            || space.core.iter().chain(&space.active).any(|&k| k >= nmo)
            || space
                .core
                .iter()
                .any(|k| space.active.binary_search(k).is_ok())
        {
            return Ok(Some(
                "the core and active indices are not ascending, distinct and in range".into(),
            ));
        }
        if space.core.len() != wanted_core {
            return Ok(Some(format!(
                "{} core orbitals with {} active electrons; the reference's {} occupied \
                 orbitals leave {wanted_core}",
                space.core.len(),
                space.electrons,
                self.inputs.reference.n_occupied
            )));
        }
        let s = ao_overlap(self.ctx, self.inputs)?;
        let used: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
        let sc = s.matmul(c)?;
        for (n, &i) in used.iter().enumerate() {
            for &j in &used[..=n] {
                let mut dot = 0.0;
                for mu in 0..nbf {
                    dot += c.get(mu, i) * sc.get(mu, j);
                }
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > ORTHONORMALITY_TOLERANCE {
                    return Ok(Some(format!(
                        "orbitals {i} and {j} have metric overlap {dot}, not {want}"
                    )));
                }
            }
        }
        let occupied: Vec<usize> = (0..self.inputs.reference.n_occupied).collect();
        let core_inside = captured(reference, &occupied, &sc, &space.core);
        if (core_inside - space.core.len() as f64).abs() > ORTHONORMALITY_TOLERANCE {
            return Ok(Some(format!(
                "the core orbitals lie {:e} outside the reference's occupied space",
                space.core.len() as f64 - core_inside
            )));
        }
        let spanned = captured(reference, &occupied, &sc, &used);
        if (spanned - occupied.len() as f64).abs() > ORTHONORMALITY_TOLERANCE {
            return Ok(Some(format!(
                "the core and active orbitals miss {:e} of the reference's occupied space, \
                 so the reference determinant is not in the space",
                occupied.len() as f64 - spanned
            )));
        }
        Ok(None)
    }
}

impl Judge<Selection> for Check<'_> {
    fn compare(&self) -> Compare {
        Compare::Always
    }

    fn never_worse(
        &self,
        proposal: &Selection,
        deterministic: Option<&Selection>,
    ) -> Result<Verdict> {
        let Some(default) = deterministic else {
            return Ok(Verdict::Refuse(
                "no deterministic space to compare with".into(),
            ));
        };
        let (want_e, want_m) = (default.space.electrons, default.space.orbitals());
        if proposal.space.electrons != want_e || proposal.space.orbitals() != want_m {
            return Ok(Verdict::Refuse(format!(
                "({}, {}) is not the deterministic rule's ({want_e}, {want_m})",
                proposal.space.electrons,
                proposal.space.orbitals()
            )));
        }
        if !want_e.is_multiple_of(2) || want_e / 2 > self.inputs.reference.n_occupied {
            return Err(QError::Internal {
                location: "active::selector::never_worse".into(),
                message: format!("the deterministic rule chose {want_e} active electrons"),
            });
        }
        let wanted_core = self.inputs.reference.n_occupied - want_e / 2;
        Ok(match self.well_formed(proposal, wanted_core)? {
            Some(reason) => Verdict::Refuse(reason),
            None => Verdict::Accept,
        })
    }

    fn summary(&self, value: &Selection) -> Value {
        json!({
            "electrons": value.space.electrons,
            "core": value.space.core,
            "active": value.space.active,
            "coefficients_hash": InputHash::new(DecisionSite::ActiveSpace)
                .floats(value.coefficients.as_slice())
                .finish()
                .to_hex(),
        })
    }
}

#[cfg(test)]
mod tests;
