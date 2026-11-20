//! Logical and physical resource estimation.
//!
//! The last link of the chain molecule → factorized Hamiltonian →
//! resource estimate. What is a definition is computed; what is a published
//! circuit is transcribed with its source beside it; what is neither is named
//! as missing rather than filled in.
//!
//! # What is here
//!
//! [`hamiltonian::lambda`] computes `λ`, the one-norm of the Hamiltonian's
//! coefficients. Every qubitization-based estimate is dominated by it, because a
//! block encoding encodes `H/λ` and phase estimation pays for the compression.
//! It is a *definition* — a sum of absolute values — so it can be computed
//! exactly and checked by hand, and it is the part of the estimate that depends
//! on the chemistry rather than on a circuit-construction choice.
//!
//! [`qec`] turns logical counts into physical ones behind a trait, with the
//! surface code as one implementation. The design requires that abstraction from the
//! first version precisely so published numbers move with the field instead of
//! aging into wrongness. The bivariate bicycle qLDPC codes are a second, costed
//! as memories only; a scheme chosen at run time flows through every factory
//! scenario; and the surface code's law can be measured against, and fitted
//! to, a simulated memory experiment.
//!
//! [`encoding`] holds the Toffoli count and the logical qubits of two specific
//! block encodings — the single factorization of Berry *et al.* and the double
//! factorization of von Burg *et al.* — transcribed from the step-by-step
//! costing in Lee *et al.* (2021) by way of the authors' own implementation,
//! and held to the published FeMoCo table to the Toffoli. Each cost carries
//! its sources and constants in its model string, which is what the design asks
//! of a cost model; the module docs there say what was transcribed from where,
//! and name the two places the transcription deliberately departs.
//!
//! [`hubbard`], [`first_quantized`] and [`bloch`] are the materials cost
//! models: Trotterised and qubitized phase estimation of the
//! square-lattice Hubbard model (Kivlichan *et al.* 2020; Campbell 2022;
//! Babbush *et al.* 2018), first-quantized plane-wave qubitization (Su *et
//! al.* 2021) with its pseudopotential form on a general Bravais lattice
//! (Berry *et al.* 2024), and the symmetry-adapted second-quantized block
//! encodings in Bloch orbitals (Rubin *et al.* 2023). Each is transcribed
//! equation by equation from the arXiv version its module names, returns the
//! same [`Cost`] shape as the molecular encodings where its source gives a
//! qubit count, and says in its result which of its source's tables it
//! reproduces and which it does not.
//!
//! [`materials`] holds the materials terms of the error budget that the
//! periodic calculation behind such a Hamiltonian carries: the pseudopotential
//! term, calibrated once on the ACWF all-electron equations of state with this
//! repository's plane-wave engine, and cutoff, k-mesh and supercell terms
//! extrapolated from a short sequence of the user's own runs, and the
//! downfolding term as far as it is the downfolded model's parameter errors
//! propagated through a one-band model solver; its module docs say what it
//! leaves out.
//!
//! [`bosonic`] costs the vibrational quantum solvers: product-formula steps
//! and T gates for an encoded bosonic Hamiltonian, and the photonic device and
//! sample count for a vibronic profile by Gaussian boson sampling.
//! [`trotter_check`] runs what [`dynamics`] costs: it emits the circuit the
//! Trotter bound licenses, executes it on the native statevector and measures
//! its error against exact evolution, and checks any compiler's step count
//! against the bound.
//!
//! [`symmetry_shift`] lowers `λ` before any of this is costed: it subtracts
//! from the Hamiltonian an operator that vanishes on the sector of one
//! electron number — multiples of `N̂` and `N̂²` on the integrals, or a
//! multiple of the identity from each factor of a factorized encoding — and
//! returns coefficients the existing norms and cost models take unchanged,
//! with the energy offset that restores the spectrum. It is off unless asked
//! for.
//!
//! # What is not here, and why it is not
//!
//! **Tensor hypercontraction.** [`thc`] supplies a native factor-space local
//! least-squares fitter, reconstruction and J/K contractions. [`encoding::thc`]
//! adds published logical costs and fitted-operator normalization/restoration.
//! Native workflow integration and allowance-driven rank selection are available.
//! [`encoding::alias`] builds finite comparator tables and measures their ideal
//! LCU replacement error; complete circuit finite-register certificates remain open.
//! [`factory`] adds an explicitly serial
//! 15-to-1 distillation scenario, separate from the legacy data-only counts,
//! and magic-state cultivation from its paper's printed table, which reports
//! errors and attempts but refuses volume, footprint and time (plotted only).
//! Lattice-surgery routing and hardware-certified noise/latency remain absent;
//! every factory scenario records those omissions and its heuristic assumptions.
//! [`counts`] reports the T-count, two labelled T-depth figures and an
//! Azure-named export from a row's counts alone; a compiled T-depth is absent.
//!
//! **Bloch-orbital tensor hypercontraction.** [`bloch`] holds the k-point
//! sparse, single-factorization and double-factorization costs of Rubin *et
//! al.* (2023). The same paper's THC appendix itemises costs without a total
//! and with multiplicities unstated, and its tables give nothing to check an
//! assembled total against, so that representation is refused by name
//! ([`bloch::tensor_hypercontraction_refusal`]).
//!
//! **The pseudopotential one-norms and qubits.**
//! [`first_quantized::pseudopotential`] transcribes the kinetic and
//! electron–electron one-norms, the leading-order block-encoding cost and the
//! phase-estimation total of Berry *et al.* (2024). The local and non-local
//! pseudopotential one-norms are inputs there, not computed, and the source
//! gives no logical-qubit expression, so none is reported.

pub mod bloch;
pub mod bosonic;
pub mod budget;
pub mod counts;
pub mod dynamics;
pub mod encoding;
pub mod factory;
pub mod first_quantized;
pub mod hamiltonian;
pub mod hubbard;
pub mod materials;
pub mod qec;
pub mod sparsity;
pub mod symmetry_shift;
pub mod thc;
pub mod trotter_check;

use qemicore_common::{QError, Result};

pub use encoding::{BlockEncoding, Cost, DoubleFactorization, Inputs, SingleFactorization};
pub use hamiltonian::Lambda;
pub use qec::{Device, Physical, QecScheme, Relations, SurfaceCode};

/// A logical resource estimate for ground-state phase estimation.
#[derive(Debug, Clone)]
pub struct Estimate {
    /// Hamiltonian one-norm.
    pub lambda: Lambda,
    /// Target energy precision, in Hartree.
    pub precision: f64,
    /// Applications of the walk operator phase estimation requires.
    pub queries: f64,
    /// Qubits holding the electronic state: one per spin orbital.
    ///
    /// The *system* register only. A block encoding needs ancillas for its
    /// state preparation, and how many is a property of the encoding: see
    /// [`encoding::Cost::logical_qubits`] for the whole register set of one.
    pub system_qubits: u64,
    /// The formulas that produced these numbers.
    pub model: String,
    /// The error budget of the energy this estimate is *for*.
    ///
    /// Not the budget of anything this engine computed — see
    /// [`budget`]. A resource estimate quoted without it answers
    /// a question about the algorithm rather than about the chemistry, which is
    /// the failure the budget exists to prevent.
    pub budget: budget::Projected,
}

impl Estimate {
    /// Physical resources under a given code and device.
    #[must_use]
    pub fn physical(
        &self,
        scheme: &dyn QecScheme,
        device: Device,
        target_failure: f64,
    ) -> Physical {
        scheme.physical(device, self.system_qubits, self.queries, target_failure)
    }
}

/// Estimate ground-state phase estimation for a Hamiltonian of one-norm
/// `lambda`, to `precision` Hartree.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite precision.
pub fn estimate(lambda: Lambda, precision: f64) -> Result<Estimate> {
    estimate_with(lambda, precision, None, None)
}

/// Estimate, carrying the factorization error term when one applies.
///
/// Separate from [`estimate`] rather than an `Option` parameter on it, because
/// the common call has no factorization and should not have to say so.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite precision.
pub fn estimate_with(
    lambda: Lambda,
    precision: f64,
    factorization: Option<qemicore_common::schema::error_term::ErrorTerm>,
    active_space: Option<qemicore_common::schema::error_term::ErrorTerm>,
) -> Result<Estimate> {
    estimate_composed(
        lambda,
        precision,
        factorization,
        active_space,
        budget::BasisComposition::Omitted(budget::BASIS_NOT_COMPOSED),
    )
}

/// [`estimate_with`], with the basis-set part of the budget stated by the
/// caller: a ladder's term from [`budget::basis_incompleteness`], or the
/// omission to name in its place.
///
/// Only the budget changes. `λ`, the query count and the registers belong to
/// the Hamiltonian that was built, which is the largest rung's whether or not
/// its basis error is estimated.
///
/// # Errors
/// As [`estimate_with`], and [`QError::InvalidInput`] for a basis composition
/// [`budget::project_with`] refuses.
pub fn estimate_composed(
    lambda: Lambda,
    precision: f64,
    factorization: Option<qemicore_common::schema::error_term::ErrorTerm>,
    active_space: Option<qemicore_common::schema::error_term::ErrorTerm>,
    basis: budget::BasisComposition,
) -> Result<Estimate> {
    if !precision.is_finite() || precision <= 0.0 {
        return Err(QError::InvalidInput {
            field: "resource.precision".into(),
            message: format!("target precision {precision} must be positive and finite"),
        });
    }

    // Qubitization phase estimation: the walk operator's eigenphases are
    // arcsin-related to E/λ, so resolving energy to ε needs the phase to
    // ε/λ, and standard phase estimation needs ~π/(2δ) applications for phase
    // precision δ. Stated in `model` rather than only here, so a reader who
    // disagrees can see which relation produced the number.
    let queries = std::f64::consts::PI * lambda.total() / (2.0 * precision);

    Ok(Estimate {
        budget: budget::project_with(precision, factorization, active_space, basis)?,
        precision,
        queries,
        system_qubits: lambda.spin_orbitals() as u64,
        model: format!(
            "qubitization QPE: queries = π·λ/(2ε) with λ = {:.6} Ha and ε = {:.2e} Ha; \
             system register = one qubit per spin orbital ({}). Block-encoding \
             ancillas and the per-query Toffoli cost are NOT included here — both \
             are properties of a specific encoding, and are reported per encoding \
             where a factorization was computed.",
            lambda.total(),
            precision,
            lambda.spin_orbitals()
        ),
        lambda,
    })
}

/// [`estimate_composed`], with the active-space part of the budget stated by
/// the caller too: a truncated space that has no diagnostic names why it has
/// none, instead of being reported as a full space or given a zero term.
///
/// Only the budget changes, as in [`estimate_composed`].
///
/// # Errors
/// As [`estimate_composed`], and [`QError::InvalidInput`] for an active-space
/// composition [`budget::project_stated`] refuses.
pub fn estimate_stated(
    lambda: Lambda,
    precision: f64,
    factorization: Option<qemicore_common::schema::error_term::ErrorTerm>,
    active_space: budget::ActiveSpaceComposition,
    basis: budget::BasisComposition,
) -> Result<Estimate> {
    let mut estimate = estimate_composed(
        lambda,
        precision,
        factorization.clone(),
        None,
        basis.clone(),
    )?;
    estimate.budget = budget::project_stated(precision, factorization, active_space, basis)?;
    Ok(estimate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dense::Matrix;

    fn lambda_of(scale: f64) -> Lambda {
        let mut h = Matrix::zeros(2, 2);
        for p in 0..2 {
            for q in 0..2 {
                h.set(p, q, scale);
            }
        }
        hamiltonian::lambda(&h, &[0.0; 16]).expect("lambda")
    }

    /// Queries scale linearly in `λ` and inversely in the precision.
    ///
    /// Both are the whole content of the relation, and both are the kind of
    /// thing an off-by-one in an exponent would break while leaving a
    /// plausible-looking number.
    #[test]
    fn queries_scale_with_lambda_over_precision() {
        let base = estimate(lambda_of(0.5), 1e-3).expect("estimate");
        let twice_lambda = estimate(lambda_of(1.0), 1e-3).expect("estimate");
        let half_precision = estimate(lambda_of(0.5), 5e-4).expect("estimate");

        assert!(
            (twice_lambda.queries / base.queries - 2.0).abs() < 1e-12,
            "doubling λ must double the queries"
        );
        assert!(
            (half_precision.queries / base.queries - 2.0).abs() < 1e-12,
            "halving ε must double the queries"
        );
    }

    /// The system register is one qubit per spin orbital, and says what it omits.
    #[test]
    fn the_system_register_is_one_qubit_per_spin_orbital() {
        let out = estimate(lambda_of(0.5), 1e-3).expect("estimate");
        assert_eq!(
            out.system_qubits, 4,
            "two spatial orbitals are four spin orbitals"
        );
        assert!(out.model.contains("ancillas"), "{}", out.model);
        assert!(out.model.contains("NOT included"), "{}", out.model);
    }

    /// A physical estimate reaches through the scheme and carries its model.
    #[test]
    fn a_physical_estimate_carries_the_scheme_that_made_it() {
        let out = estimate(lambda_of(0.5), 1e-3).expect("estimate");
        let physical = out.physical(&SurfaceCode::default(), Device::default(), 0.01);
        assert!(physical.distance >= 3 && physical.distance % 2 == 1);
        assert!(physical.data_qubits >= out.system_qubits);
        assert!(physical.seconds > 0.0);
        assert!(
            physical.model.contains("surface code"),
            "{}",
            physical.model
        );
    }

    /// **The estimate carries its own uncertainty, and names what it omits.**
    ///
    /// The error budget's point in one assertion: a resource estimate whose interval
    /// silently excludes the active-space term reads as complete and is not.
    /// The omissions travel in the value so a renderer cannot lose them.
    #[test]
    fn an_estimate_carries_a_budget_that_states_its_omissions() {
        let out = estimate(lambda_of(0.5), 1.6e-3).expect("estimate");
        assert!(
            !out.budget.budget.terms.is_empty(),
            "an estimate with no budget is forbidden"
        );
        assert!(
            out.budget
                .missing
                .iter()
                .any(|m| m.contains("active-space")),
            "{:?}",
            out.budget.missing
        );
        // With nothing but the precision term, precision is what dominates —
        // which is the "your money is well spent" answer.
        assert!(out.budget.precision_is_dominant());
    }

    /// A factorization error above the precision changes the verdict.
    ///
    /// This is what makes the budget actionable rather than decorative: it says
    /// that buying more QPE precision is wasted until the factorization rank
    /// improves.
    #[test]
    fn a_coarse_factorization_outweighs_the_precision() {
        let mut factorized = vec![0.0; 16];
        factorized[3] = 0.75;
        let term = budget::factorization(&[0.0; 16], &factorized, 2).expect("term");
        let out = estimate_with(lambda_of(0.5), 1e-6, Some(term), None).expect("estimate");
        assert!(
            !out.budget.precision_is_dominant(),
            "1 µHa of precision against a 1.5 Ha factorization bound must not \
             report the precision as dominant"
        );
    }

    /// A ladder's term changes the budget and nothing else about the estimate.
    #[test]
    fn a_basis_term_reaches_the_budget_and_leaves_the_cost_alone() {
        let plain = estimate(lambda_of(0.5), 1e-3).expect("estimate");
        let term = budget::basis_incompleteness(3e-3, 1e-3, 1e-3, 2, "cc-pVTZ").expect("term");
        let composed = estimate_composed(
            lambda_of(0.5),
            1e-3,
            None,
            None,
            budget::BasisComposition::Term(Box::new(term.clone())),
        )
        .expect("estimate");
        assert_eq!(composed.queries.to_bits(), plain.queries.to_bits());
        assert_eq!(composed.system_qubits, plain.system_qubits);
        assert_eq!(composed.model, plain.model);
        assert_eq!(composed.budget.budget.terms.last(), Some(&term));
        assert!(plain.budget.precision_is_dominant());
        assert!(!composed.budget.precision_is_dominant());
        assert!(plain.budget.missing.contains(&budget::BASIS_NOT_COMPOSED));
        assert!(
            !composed
                .budget
                .missing
                .iter()
                .any(|m| m.starts_with(budget::BASIS_OMISSION_PREFIX))
        );
        assert_eq!(
            estimate_composed(
                lambda_of(0.5),
                1e-3,
                None,
                None,
                budget::BasisComposition::Omitted("not about the basis set"),
            )
            .expect_err("refused")
            .code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_non_positive_precision_is_refused() {
        for bad in [0.0, -1e-3, f64::NAN] {
            assert_eq!(
                estimate(lambda_of(0.5), bad).expect_err("refused").code(),
                "INVALID_INPUT"
            );
        }
    }
}
