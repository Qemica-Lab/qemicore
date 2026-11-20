//! **Research track: learned basis functions.** STO-3G whose exponents are
//! scaled shell by shell, atom by atom, by factors a Gaussian process
//! predicts from the atom's surroundings. A result, not a production basis.
//!
//! # The form
//!
//! Every shell of STO-3G keeps its contraction and its number of functions;
//! its primitive exponents are multiplied by one factor `e^{x}`, so the
//! contracted function is dilated (`x < 0`) or compressed (`x > 0`) as a
//! whole: the old idea of scaled Slater exponents, one per shell, applied to
//! the Gaussian expansion. The 2s and 2p shells of an atom, which STO-3G
//! ties to one exponent set, scale independently. Within this form the
//! energy is variational: every choice of the factors is a basis, the RHF
//! energy in it lies above the per-molecule optimum of the form
//! ([`optimise`]), and the optimum lies at or below plain STO-3G (`x = 0`).
//!
//! # What is learned
//!
//! 1. [`optimise`] minimises the converged RHF energy of a training
//!    molecule over all its log-scale factors `x` by BFGS, with central
//!    finite-difference gradients (step [`STEP`]) and a backtracking line
//!    search, from `x = 0`. Each energy is a plain DIIS loop
//!    ([`crate::training::iterate`]) started from the current point's
//!    converged density.
//! 2. The optimal `x` of every shell is an example of its kind
//!    ([`ShellKind`]: hydrogen 1s, core 1s, valence 2s, valence 2p) with the
//!    features of [`features`]: `Z`, `Σ_B Z_B e^{−r/w}` and `Σ_B e^{−r/w}`
//!    ([`super::environment`]), and the distance and `Z` of the nearest
//!    atom ([`super::nearest`]). The **element mean** of each kind, over the
//!    training-side groups of the split only, is the model's baseline; a
//!    Gaussian process per kind ([`crate::model`]) learns the remainder.
//! 3. A shell whose query falls outside its regressor's envelope is given
//!    the element mean: the environment correction is withheld, and the
//!    count of withheld shells is reported.
//!
//! The element means alone — a re-optimised STO-3G with no environment
//! dependence — are measured beside the learned scales as the ablation, so
//! that what the environment adds is attributed to it only where it adds.
//!
//! # What was measured (committed weights, 2026-10-19)
//!
//! 44 per-molecule optima (eleven families at four scalings; 20,633 SCF
//! energies, every gradient below 1.2e-6 Ha) train four regressors; the
//! hydrogen one predicts the optimal log-scale to 0.021 on held-out
//! geometries, against a spread of 0.136. On held-out molecules, as
//! lowering below STO-3G (mean, mHa) and as the share of the STO-3G → 6-31G
//! gap recovered (mean, without H2, whose gap is a few mHa):
//!
//! | held out | element means | learned | optimum of the form |
//! |---|---|---|---|
//! | 33 family geometries | 8.49 mHa, 0.86% | 18.18 mHa, 1.81% | 18.36 mHa, 1.83% |
//! | CO, N2, C2H4, CH3OH | −1.06 mHa, 0.01% | 3.72 mHa, 0.29% | 11.35 mHa, 0.90% |
//!
//! Inside the training families the learned scales reach 99% of what this
//! form can give and beat the element means on all 33; on molecules of no
//! training family they reach a third of it, and on CO (three of six
//! shells outside the envelope) they *raise* the energy 7.7 mHa above plain
//! STO-3G. The form itself is the limit: its optimum recovers under 2% of a
//! gap that averages 1.27 Ha, because that gap is contraction and split
//! valence, not exponents. The number of functions never changes.
//!
//! # What is not here
//!
//! - **Contraction coefficients, new functions, polarisation.** Only
//!   exponent scales; the number of functions is STO-3G's. The gap to 6-31G
//!   is mostly a contraction and a split-valence gap this form cannot close.
//! - **Another basis or element.** Anything but STO-3G on neutral
//!   closed-shell molecules of H, C, N, O is refused.
//! - **Gradients with respect to the scales, or nuclear gradients in the
//!   scaled basis.** The optimiser differentiates energies numerically; a
//!   geometry optimisation in a predicted basis would also have to
//!   differentiate the prediction, which is not done.
//! - **Selection by a job.** Nothing in the workflow or the facade can ask
//!   for this basis.

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_basis::shell::{Shell, double_factorial_odd};
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::model_card::ModelCard;
use qemicore_common::{QError, Result};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::prepare;
use qemicore_scf::guess::sad;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use super::{
    BASIS, BENCHMARK_SCALES, ELEMENTS, FAMILIES, TRAINING_SCALES, UNSEEN, WIDTH, check_basis,
    check_domain, environment, nearest, refused_molecules, training_molecules, unseen_molecules,
};
use crate::model::{self, CardText, Domain, Example, Regressor, Settings};
use crate::training::iterate;

/// Schema of the weights file.
pub const SCHEMA: &str = "qemicore.ai.research.basis/1";
/// Versioned model identifier.
pub const MODEL_ID: &str = "qemicore.ai.research.learned-basis/0";
/// Name given to a basis with scaled exponents.
pub const SCALED_NAME: &str = "STO-3G (research: learned exponent scales)";
/// Central-difference step in a log-scale factor.
pub const STEP: f64 = 1e-4;
/// The optimiser stops when every gradient component is below this, Hartree.
pub const GRADIENT_TOLERANCE: f64 = 1e-6;
/// The optimiser's step limit.
pub const MAX_STEPS: u32 = 200;
/// Largest change of any log-scale factor in one step.
pub const MAX_STEP_LENGTH: f64 = 0.25;
/// Larger standard basis the gap is measured against.
pub const LARGER: &str = "6-31G";

/// The committed weights.
pub const COMMITTED: &str = include_str!("../../models/research/basis.json");

/// Which regressor a shell belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShellKind {
    /// The 1s shell of hydrogen.
    Hydrogen,
    /// The first s shell of an atom past helium.
    Core,
    /// A later s shell of an atom past helium.
    ValenceS,
    /// A p shell.
    ValenceP,
}

impl ShellKind {
    /// Every kind, in regressor order.
    pub const ALL: [Self; 4] = [Self::Hydrogen, Self::Core, Self::ValenceS, Self::ValenceP];

    /// Short name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Hydrogen => "hydrogen-1s",
            Self::Core => "core-1s",
            Self::ValenceS => "valence-2s",
            Self::ValenceP => "valence-2p",
        }
    }
}

/// The kind of every shell of `basis` on `mol`.
///
/// # Errors
/// [`QError::Unsupported`] for a shell above p.
pub fn shell_kinds(basis: &BasisSet, mol: &Molecule) -> Result<Vec<ShellKind>> {
    let mut seen_s = vec![false; mol.atoms.len()];
    let mut out = Vec::with_capacity(basis.shells.len());
    for shell in &basis.shells {
        let a = shell.atom;
        let kind = match shell.l {
            0 if mol.atoms[a].z == 1 => ShellKind::Hydrogen,
            0 if !seen_s[a] => ShellKind::Core,
            0 => ShellKind::ValenceS,
            1 => ShellKind::ValenceP,
            l => {
                return Err(model::out_of_distribution(format!(
                    "a shell of angular momentum {l}; the research basis scales s and p shells"
                )));
            }
        };
        if shell.l == 0 {
            seen_s[a] = true;
        }
        out.push(kind);
    }
    Ok(out)
}

/// `basis` with the exponents of shell `k` multiplied by `e^{x_k}`, each
/// shell renormalised; the contraction and the function count unchanged.
///
/// # Errors
/// [`QError::InvalidInput`] for a length mismatch or a non-finite factor.
pub fn scaled(basis: &BasisSet, log_scales: &[f64]) -> Result<BasisSet> {
    if log_scales.len() != basis.shells.len() || !log_scales.iter().all(|x| x.is_finite()) {
        return Err(model::invalid(
            "research.basis.scales",
            format!(
                "{} finite log-scale factors for {} shells",
                log_scales.len(),
                basis.shells.len()
            ),
        ));
    }
    let mut shells = Vec::with_capacity(basis.shells.len());
    for (shell, &x) in basis.shells.iter().zip(log_scales) {
        // Undo the primitive normalisation `Shell::new` folded in; the
        // contraction's overall factor does not matter, it renormalises.
        let lf = f64::from(shell.l);
        let raw: Vec<f64> = shell
            .exponents
            .iter()
            .zip(&shell.coefficients)
            .map(|(&a, &c)| {
                c / ((2.0 * a / std::f64::consts::PI).powf(0.75)
                    * ((4.0 * a).powf(lf / 2.0) / double_factorial_odd(shell.l).sqrt()))
            })
            .collect();
        let factor = x.exp();
        let exponents: Vec<f64> = shell.exponents.iter().map(|a| a * factor).collect();
        let new = if shell.pure {
            Shell::new_pure(shell.l, exponents, &raw, shell.center, shell.atom)?
        } else {
            Shell::new(shell.l, exponents, &raw, shell.center, shell.atom)?
        };
        shells.push(new);
    }
    Ok(BasisSet {
        shells,
        name: SCALED_NAME.to_owned(),
    })
}

/// Converged RHF energies of one molecule in scaled STO-3G.
struct Evaluator<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    reference: BasisSet,
    engine: MdEngine,
    n_occ: usize,
    evaluations: u32,
}

impl<'a> Evaluator<'a> {
    fn new(ctx: &'a Ctx, mol: &'a Molecule) -> Result<Self> {
        check_domain(mol, "basis")?;
        Ok(Self {
            ctx,
            mol,
            reference: BasisSet::build(BASIS, mol)?,
            engine: MdEngine::new(),
            n_occ: mol.n_occupied_closed_shell()?,
            evaluations: 0,
        })
    }

    /// The SAD density of plain STO-3G: the first start.
    fn sad(&self) -> Result<Matrix<f64>> {
        sad::build(self.ctx, self.mol, &self.reference, &self.engine)
    }

    /// Energy and converged density at `x`, started from `start`.
    fn energy(&mut self, x: &[f64], start: &Matrix<f64>) -> Result<(f64, Matrix<f64>)> {
        self.evaluations += 1;
        let basis = scaled(&self.reference, x)?;
        let prep = prepare(
            self.ctx,
            self.mol,
            &basis,
            &self.engine,
            ScfSettings::default(),
            self.n_occ,
        )?;
        let (energy, _, density) = iterate(self.ctx, &prep, self.n_occ, start)?;
        Ok((energy, density))
    }

    /// Central-difference gradient at `x`, every energy started from the
    /// point's converged density.
    fn gradient(&mut self, x: &[f64], start: &Matrix<f64>) -> Result<Vec<f64>> {
        let mut g = vec![0.0; x.len()];
        let mut point = x.to_vec();
        for k in 0..x.len() {
            point[k] = x[k] + STEP;
            let (up, _) = self.energy(&point, start)?;
            point[k] = x[k] - STEP;
            let (down, _) = self.energy(&point, start)?;
            point[k] = x[k];
            g[k] = (up - down) / (2.0 * STEP);
        }
        Ok(g)
    }
}

/// A per-molecule optimum of the scale factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Optimum {
    /// Molecule and scaling.
    pub id: String,
    /// Optimal log-scale factor of every shell, in shell order.
    pub log_scales: Vec<f64>,
    /// RHF energy in plain STO-3G, Hartree.
    pub standard_energy: f64,
    /// RHF energy at the optimum, Hartree.
    pub energy: f64,
    /// Largest gradient component at the optimum, Hartree.
    pub gradient: f64,
    /// BFGS steps taken.
    pub steps: u32,
    /// SCF energies evaluated.
    pub evaluations: u32,
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Minimise the RHF energy of `mol` over the log-scale factors of its
/// STO-3G shells, from `x = 0`; see the module documentation.
///
/// # Errors
/// [`QError::Unsupported`] outside the domain; SCF and integral failures;
/// cancellation.
pub fn optimise(ctx: &Ctx, id: &str, mol: &Molecule) -> Result<Optimum> {
    let mut eval = Evaluator::new(ctx, mol)?;
    let n = eval.reference.shells.len();
    let mut x = vec![0.0; n];
    let (mut energy, mut density) = {
        let sad = eval.sad()?;
        eval.energy(&x, &sad)?
    };
    let standard_energy = energy;
    let mut g = eval.gradient(&x, &density)?;
    // Inverse-Hessian estimate, row-major; scaled after the first step.
    let mut h: Vec<f64> = (0..n * n)
        .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let mut first = true;
    let mut steps = 0;
    while max_abs(&g) >= GRADIENT_TOLERANCE && steps < MAX_STEPS {
        ctx.check_cancelled()?;
        let mut p: Vec<f64> = (0..n)
            .map(|i| -(0..n).map(|j| h[i * n + j] * g[j]).sum::<f64>())
            .collect();
        let mut slope = dot(&g, &p);
        if slope >= 0.0 {
            // Not a descent direction: restart from steepest descent.
            h = (0..n * n)
                .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 })
                .collect();
            first = true;
            p = g.iter().map(|v| -v).collect();
            slope = dot(&g, &p);
        }
        let longest = max_abs(&p);
        if longest > MAX_STEP_LENGTH {
            for v in &mut p {
                *v *= MAX_STEP_LENGTH / longest;
            }
            slope = dot(&g, &p);
        }
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let trial: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + alpha * b).collect();
            let (e, d) = eval.energy(&trial, &density)?;
            if e <= energy + 1e-4 * alpha * slope {
                accepted = Some((trial, e, d));
                break;
            }
            alpha *= 0.5;
        }
        let Some((trial, e, d)) = accepted else {
            // No decrease along the direction at any step down to 2^-40: the
            // gradient is at the finite-difference noise; stop here.
            break;
        };
        let g_new = eval.gradient(&trial, &d)?;
        let s: Vec<f64> = trial.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        if sy > 1e-14 {
            if first {
                let scale = sy / dot(&y, &y);
                for (i, v) in h.iter_mut().enumerate() {
                    *v = if i % (n + 1) == 0 { scale } else { 0.0 };
                }
                first = false;
            }
            // H ← (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ.
            let rho = 1.0 / sy;
            let hy: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| h[i * n + j] * y[j]).sum::<f64>())
                .collect();
            let yhy = dot(&y, &hy);
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] +=
                        rho * ((1.0 + rho * yhy) * s[i] * s[j] - hy[i] * s[j] - s[i] * hy[j]);
                }
            }
        }
        x = trial;
        energy = e;
        density = d;
        g = g_new;
        steps += 1;
    }
    Ok(Optimum {
        id: id.to_owned(),
        log_scales: x,
        standard_energy,
        energy,
        gradient: max_abs(&g),
        steps,
        evaluations: eval.evaluations,
    })
}

/// RHF energy of `mol` in STO-3G scaled by `log_scales`, from SAD.
///
/// # Errors
/// As [`optimise`].
pub fn energy(ctx: &Ctx, mol: &Molecule, log_scales: &[f64]) -> Result<f64> {
    let mut eval = Evaluator::new(ctx, mol)?;
    let sad = eval.sad()?;
    Ok(eval.energy(log_scales, &sad)?.0)
}

/// RHF energy of `mol` in a standard library basis, from SAD.
///
/// # Errors
/// SCF and integral failures; cancellation.
pub fn standard_energy(ctx: &Ctx, mol: &Molecule, basis_name: &str) -> Result<f64> {
    let basis = BasisSet::build(basis_name, mol)?;
    let engine = MdEngine::new();
    let n_occ = mol.n_occupied_closed_shell()?;
    let prep = prepare(ctx, mol, &basis, &engine, ScfSettings::default(), n_occ)?;
    let start = sad::build(ctx, mol, &basis, &engine as &dyn IntegralEngine)?;
    Ok(iterate(ctx, &prep, n_occ, &start)?.0)
}

/// One kind's regressor, its element means and its examples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KindModel {
    /// The kind.
    pub kind: ShellKind,
    /// Mean optimal log-scale of each element over the training-side groups.
    pub means: Vec<(u32, f64)>,
    /// One example per shell: target the optimal log-scale minus the mean.
    pub examples: Vec<Example>,
    /// The fitted regressor.
    pub regressor: Regressor,
}

impl KindModel {
    fn mean(&self, z: u32) -> Option<f64> {
        self.means.iter().find(|(e, _)| *e == z).map(|(_, m)| *m)
    }
}

/// One held-out molecule's energies, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    /// Molecule (and scaling).
    pub id: String,
    /// Whether a training family contains it.
    pub seen_family: bool,
    /// Plain STO-3G.
    pub standard: f64,
    /// STO-3G with the element-mean scales (the ablation).
    pub element_mean: f64,
    /// STO-3G with the learned scales.
    pub learned: f64,
    /// The per-molecule optimum of the form.
    pub optimum: f64,
    /// The larger standard basis, [`LARGER`].
    pub larger: f64,
    /// Shells whose environment correction was withheld (outside the
    /// envelope), and the number of shells.
    pub withheld: (usize, usize),
}

impl Comparison {
    /// Share of the STO-3G → 6-31G gap a variant recovers.
    #[must_use]
    pub fn recovered(&self, energy: f64) -> f64 {
        (self.standard - energy) / (self.standard - self.larger)
    }
}

/// One molecule the model should refuse, and whether it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// What was probed.
    pub id: String,
    /// Whether it was refused.
    pub refused: bool,
}

/// The weights file's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasisModel {
    /// [`MODEL_ID`].
    pub implementation: String,
    /// [`BASIS`].
    pub basis: String,
    /// [`WIDTH`].
    pub width: f64,
    /// Atomic numbers trained.
    pub elements: Vec<u32>,
    /// The per-molecule optima the examples come from.
    pub optima: Vec<Optimum>,
    /// One regressor per kind, in [`ShellKind::ALL`] order.
    pub kinds: Vec<KindModel>,
    /// Held-out molecules.
    pub benchmark: Vec<Comparison>,
    /// Refusal probes.
    pub probes: Vec<Probe>,
}

/// Predicted scales of one molecule.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// Log-scale factor of every shell, in shell order.
    pub log_scales: Vec<f64>,
    /// The element-mean factors alone.
    pub element_mean: Vec<f64>,
    /// Whether each shell's environment correction was applied (inside the
    /// envelope) or withheld.
    pub learned: Vec<bool>,
}

impl BasisModel {
    fn kind(&self, kind: ShellKind) -> Result<&KindModel> {
        self.kinds
            .iter()
            .find(|k| k.kind == kind)
            .ok_or_else(|| model::invalid("research.basis", "a shell kind has no regressor"))
    }

    /// Predicted log-scale factors for every STO-3G shell of `mol`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for an element, charge or spin outside the
    /// training set; GP failures.
    pub fn predict(&self, mol: &Molecule) -> Result<Prediction> {
        check_domain(mol, "basis")?;
        let basis = BasisSet::build(&self.basis, mol)?;
        let kinds = shell_kinds(&basis, mol)?;
        let mut out = Prediction {
            log_scales: Vec::with_capacity(kinds.len()),
            element_mean: Vec::with_capacity(kinds.len()),
            learned: Vec::with_capacity(kinds.len()),
        };
        for (shell, kind) in basis.shells.iter().zip(kinds) {
            let z = mol.atoms[shell.atom].z;
            let model = self.kind(kind)?;
            let Some(mean) = model.mean(z) else {
                return Err(model::out_of_distribution(format!(
                    "no {} shell of Z = {z} was trained",
                    kind.name()
                )));
            };
            let answer = model.regressor.answer(&features(mol, shell.atom))?;
            let inside = answer.in_distribution();
            out.element_mean.push(mean);
            out.log_scales
                .push(if inside { mean + answer.centre } else { mean });
            out.learned.push(inside);
        }
        Ok(out)
    }
}

/// The features of an atom: `Z`, its [`environment`], and the distance and
/// `Z` of its [`nearest`] neighbour. The environment sums alone confound a
/// partner's charge with its distance (an O–H and a C–H hydrogen can share
/// them while their optimal scales differ by 0.1); the nearest neighbour
/// separates the two.
#[must_use]
pub fn features(mol: &Molecule, a: usize) -> Vec<f64> {
    let [q, c] = environment(mol, a);
    let [r, z] = nearest(mol, a);
    vec![f64::from(mol.atoms[a].z), q, c, r, z]
}

/// The learned basis over sealed weights, with its card.
#[derive(Debug, Clone)]
pub struct ResearchBasis {
    card: ModelCard,
    model: BasisModel,
}

impl ResearchBasis {
    /// Over the committed weights.
    ///
    /// # Errors
    /// As [`ResearchBasis::from_json`].
    pub fn committed(ctx: &Ctx) -> Result<Self> {
        Self::from_json(ctx, COMMITTED)
    }

    /// Over a weights file: hash checked, every calibration replayed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a file that is not a sealed basis model
    /// or does not replay.
    pub fn from_json(ctx: &Ctx, text: &str) -> Result<Self> {
        let (model, hash): (BasisModel, String) = model::open(text, SCHEMA)?;
        if model.implementation != MODEL_ID || !model.basis.eq_ignore_ascii_case(BASIS) {
            return Err(model::invalid(
                "research.basis.implementation",
                format!("{:?} is not {MODEL_ID:?} on {BASIS}", model.implementation),
            ));
        }
        check_kinds(&model)?;
        for kind in &model.kinds {
            kind.regressor.replay(ctx)?;
        }
        let card = card(&model, &hash);
        Ok(Self { card, model })
    }

    /// The model card.
    #[must_use]
    pub fn card(&self) -> &ModelCard {
        &self.card
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &BasisModel {
        &self.model
    }

    /// The scaled STO-3G of `mol` and the prediction behind it.
    ///
    /// # Errors
    /// As [`BasisModel::predict`].
    pub fn basis(&self, mol: &Molecule) -> Result<(BasisSet, Prediction)> {
        let prediction = self.model.predict(mol)?;
        let reference = BasisSet::build(&self.model.basis, mol)?;
        Ok((scaled(&reference, &prediction.log_scales)?, prediction))
    }

    /// The scaled basis of `mol` for a requested basis name: refused unless
    /// it is STO-3G.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for another basis; as [`Self::basis`].
    pub fn basis_for(&self, mol: &Molecule, requested: &str) -> Result<(BasisSet, Prediction)> {
        check_basis(requested, "basis")?;
        self.basis(mol)
    }
}

fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

fn card(model: &BasisModel, hash: &str) -> ModelCard {
    let mut training = Vec::new();
    for kind in &model.kinds {
        training.push(model::calibration_statement(
            kind.kind.name(),
            &kind.regressor,
        ));
    }
    let summary = |seen: bool| -> String {
        let rows: Vec<&Comparison> = model
            .benchmark
            .iter()
            .filter(|c| c.seen_family == seen)
            .collect();
        let gather = |f: &dyn Fn(&Comparison) -> f64| -> f64 {
            mean_of(&rows.iter().map(|c| f(c)).collect::<Vec<_>>())
        };
        let withheld: usize = rows.iter().map(|c| c.withheld.0).sum();
        let shells: usize = rows.iter().map(|c| c.withheld.1).sum();
        format!(
            "{} {} molecules: mean lowering below STO-3G {:.2} mHa element-mean, {:.2} mHa \
             learned, {:.2} mHa per-molecule optimum; mean share of the STO-3G to {LARGER} gap \
             recovered {:.4} element-mean, {:.4} learned, {:.4} optimum; {withheld} of \
             {shells} shell corrections withheld outside the envelope",
            rows.len(),
            if seen {
                "held-out training-family"
            } else {
                "unseen-family"
            },
            1e3 * gather(&|c| c.standard - c.element_mean),
            1e3 * gather(&|c| c.standard - c.learned),
            1e3 * gather(&|c| c.standard - c.optimum),
            gather(&|c| c.recovered(c.element_mean)),
            gather(&|c| c.recovered(c.learned)),
            gather(&|c| c.recovered(c.optimum)),
        )
    };
    training.push(summary(true));
    training.push(summary(false));
    let refused = model.probes.iter().filter(|p| p.refused).count();
    CardText {
        model_id: MODEL_ID.to_owned(),
        weights_hash: hash.to_owned(),
        training_data: format!(
            "research track. Per-molecule variational optima of one exponent scale per STO-3G \
             shell (RHF, BFGS on central differences) of {} at bond-length scalings \
             {TRAINING_SCALES:?}, computed by this engine; held out: the same families at \
             {BENCHMARK_SCALES:?} and {}. {}",
            FAMILIES.join(", "),
            UNSEEN.join(", "),
            training.join("; ")
        ),
        validity_domain: vec![
            "research use only: no job selects this basis".to_owned(),
            format!("{BASIS} on neutral closed-shell molecules of Z in {ELEMENTS:?}"),
            format!(
                "features (Z, sum Z exp(-r/{WIDTH}), sum exp(-r/{WIDTH}), nearest distance, \
                 nearest Z) inside each kind's envelope; outside it the element mean is used"
            ),
        ],
        out_of_distribution: format!(
            "{refused} of {} probes refused ({})",
            model.probes.len(),
            model
                .probes
                .iter()
                .map(|p| format!("{} {}", p.id, if p.refused { "refused" } else { "kept" }))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        fallback_conditions: vec![
            "an element, charge or spin outside the training set: refused".into(),
            "a basis other than STO-3G: refused".into(),
            "a shell outside its regressor's envelope: the element-mean scale".into(),
        ],
        deterministic_default: "STO-3G with its published exponents".to_owned(),
    }
    .card()
}

// ---------------------------------------------------------------- training

/// The domain of one kind's regressor.
#[must_use]
pub fn domain(kind: ShellKind) -> Domain {
    Domain {
        dataset: "qemicore-ai research learned-basis optima".into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        method: MODEL_ID.into(),
        level: format!("RHF/{BASIS}, {} shells", kind.name()),
        reference: "per-molecule variational optimum of the log-scale factor".into(),
        quantity: "optimal log exponent scale minus the element mean".into(),
        system_class: "neutral closed-shell H, C, N, O molecules".into(),
        hartree: false,
    }
}

/// Fit one kind's regressor.
///
/// # Errors
/// As [`model::train`].
pub fn fit(ctx: &Ctx, kind: ShellKind, examples: &[Example]) -> Result<Regressor> {
    model::train(ctx, examples, &domain(kind), &Settings::default())
}

/// Raw examples of one kind (target: the optimal log-scale itself).
fn raw_examples(optima: &[(Molecule, Optimum)], kind: ShellKind) -> Result<Vec<Example>> {
    let mut out = Vec::new();
    for (mol, optimum) in optima {
        let basis = BasisSet::build(BASIS, mol)?;
        let kinds = shell_kinds(&basis, mol)?;
        for (index, (shell, k)) in basis.shells.iter().zip(kinds).enumerate() {
            if k != kind {
                continue;
            }
            out.push(Example {
                id: format!("{}#{}:{}", optimum.id, shell.atom, index),
                group: optimum.id.clone(),
                features: features(mol, shell.atom),
                target: optimum.log_scales[index],
            });
        }
    }
    Ok(out)
}

/// Element means over the training-side groups of `split`.
fn element_means(raw: &[Example], training: &[String]) -> Vec<(u32, f64)> {
    let mut sums: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
    for example in raw.iter().filter(|e| training.contains(&e.group)) {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the first feature is an atomic number, a small positive integer"
        )]
        let z = example.features[0] as u32;
        let entry = sums.entry(z).or_insert((0.0, 0));
        entry.0 += example.target;
        entry.1 += 1;
    }
    sums.into_iter()
        .map(|(z, (sum, n))| (z, sum / n as f64))
        .collect()
}

/// The kind models from the optima: split by a first fit on the raw
/// targets, element means over its training side, then the residual fit.
///
/// # Errors
/// As [`fit`].
pub fn kind_models(ctx: &Ctx, optima: &[(Molecule, Optimum)]) -> Result<Vec<KindModel>> {
    let mut out = Vec::new();
    for kind in ShellKind::ALL {
        let raw = raw_examples(optima, kind)?;
        let split = fit(ctx, kind, &raw)?.split;
        let means = element_means(&raw, &split.training);
        let examples: Vec<Example> = raw
            .into_iter()
            .map(|mut e| {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "the first feature is an atomic number, a small positive integer"
                )]
                let z = e.features[0] as u32;
                let mean = means.iter().find(|(m, _)| *m == z).map_or(0.0, |(_, v)| *v);
                e.target -= mean;
                e
            })
            .collect();
        let regressor = fit(ctx, kind, &examples)?;
        out.push(KindModel {
            kind,
            means,
            examples,
            regressor,
        });
    }
    Ok(out)
}

/// One held-out molecule through every variant.
///
/// # Errors
/// SCF failures; a molecule the model refuses.
pub fn compare(
    ctx: &Ctx,
    model: &BasisModel,
    id: &str,
    mol: &Molecule,
    seen_family: bool,
) -> Result<Comparison> {
    let prediction = model.predict(mol)?;
    let optimum = optimise(ctx, id, mol)?;
    Ok(Comparison {
        id: id.to_owned(),
        seen_family,
        standard: optimum.standard_energy,
        element_mean: energy(ctx, mol, &prediction.element_mean)?,
        learned: energy(ctx, mol, &prediction.log_scales)?,
        optimum: optimum.energy,
        larger: standard_energy(ctx, mol, LARGER)?,
        withheld: (
            prediction.learned.iter().filter(|l| !**l).count(),
            prediction.learned.len(),
        ),
    })
}

/// Optimise the training molecules, fit, benchmark and probe: the content of
/// `models/research/basis.json`.
///
/// # Errors
/// SCF, integral, fit and calibration failures; cancellation.
pub fn train(ctx: &Ctx) -> Result<BasisModel> {
    let mut optima = Vec::new();
    for scale in TRAINING_SCALES {
        for (name, mol) in training_molecules(scale)? {
            let optimum = optimise(ctx, &name, &mol)?;
            optima.push((mol, optimum));
        }
    }
    let kinds = kind_models(ctx, &optima)?;
    let mut model = BasisModel {
        implementation: MODEL_ID.to_owned(),
        basis: BASIS.to_owned(),
        width: WIDTH,
        elements: ELEMENTS.to_vec(),
        optima: optima.into_iter().map(|(_, o)| o).collect(),
        kinds,
        benchmark: Vec::new(),
        probes: Vec::new(),
    };
    let mut benchmark = Vec::new();
    for scale in BENCHMARK_SCALES {
        for (name, mol) in training_molecules(scale)? {
            benchmark.push(compare(ctx, &model, &name, &mol, true)?);
        }
    }
    for (name, mol) in unseen_molecules()? {
        benchmark.push(compare(ctx, &model, &name, &mol, false)?);
    }
    let mut probes = Vec::new();
    for (name, mol) in refused_molecules()? {
        probes.push(Probe {
            id: name,
            refused: model.predict(&mol).is_err(),
        });
    }
    model.benchmark = benchmark;
    model.probes = probes;
    Ok(model)
}

/// Reject a model whose kinds are not [`ShellKind::ALL`] in order.
fn check_kinds(model: &BasisModel) -> Result<()> {
    let found: Vec<ShellKind> = model.kinds.iter().map(|k| k.kind).collect();
    if found == ShellKind::ALL {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: "ai.research.basis.kinds".into(),
            message: format!("{found:?}"),
        })
    }
}
