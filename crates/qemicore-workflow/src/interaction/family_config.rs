//! Canonical, basis-checked family controls before any native source evaluation.
//! Directly tested before automatic request dispatch is connected.
use qemicore_common::{
    QError, Result,
    schema::{
        interaction::InteractionSpec,
        interaction_family::{Candidate, FitObjective, MAX_CANDIDATES, Spec, ThcSettings},
    },
};
use qemicore_resource::thc;

/// Immutable canonical controls, sharing the existing native local-fit defaults.
#[derive(Debug)]
pub(crate) struct Resolved {
    spec: Spec,
    fit: Option<thc::Settings>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family".into(),
        message: message.into(),
    }
}

pub(crate) fn resolve(spec: &Spec) -> Result<Resolved> {
    if !spec.cholesky_threshold.is_finite()
        || spec.cholesky_threshold <= 0.
        || !spec.replacement_target_ha.as_hartree().is_finite()
        || spec.replacement_target_ha.as_hartree() <= 0.
        || spec.candidates.is_empty()
        || spec.candidates.len() > MAX_CANDIDATES
    {
        return Err(invalid(
            "positive finite source threshold/allowance and 1..=128 candidates required",
        ));
    }
    let mut candidates = Vec::with_capacity(spec.candidates.len());
    for &candidate in &spec.candidates {
        let candidate = match candidate {
            Candidate::Spectral { spectral_threshold } => {
                if !spectral_threshold.is_finite() || spectral_threshold < 0. {
                    return Err(invalid("finite nonnegative spectral threshold required"));
                }
                Candidate::Spectral {
                    spectral_threshold: if spectral_threshold == 0. {
                        0.
                    } else {
                        spectral_threshold
                    },
                }
            }
            Candidate::Thc { rank } => {
                if rank == 0 || rank > 128 * 129 / 2 {
                    return Err(invalid("THC rank outside bounded source domain"));
                }
                candidate
            }
        };
        if candidates.contains(&candidate) {
            return Err(invalid("duplicate family candidate"));
        }
        candidates.push(candidate);
    }
    let has_thc = candidates
        .iter()
        .any(|c| matches!(c, Candidate::Thc { .. }));
    if !has_thc && spec.thc.is_some() {
        return Err(invalid("shared THC controls require a THC candidate"));
    }
    let fit = if has_thc {
        Some(fit_settings(spec.thc.as_ref())?)
    } else {
        None
    };
    Ok(Resolved {
        spec: Spec {
            cholesky_threshold: spec.cholesky_threshold,
            replacement_target_ha: spec.replacement_target_ha,
            objective: spec.objective,
            candidates,
            thc: fit.map(wire_fit),
        },
        fit,
    })
}

fn fit_settings(spec: Option<&ThcSettings>) -> Result<thc::Settings> {
    let omitted = ThcSettings::default();
    let spec = spec.unwrap_or(&omitted);
    let d = thc::Settings::default();
    let mut fit = thc::Settings {
        objective: match spec.objective.unwrap_or(FitObjective::Factors) {
            FitObjective::Factors => thc::Objective::Factors,
            FitObjective::Integrals => thc::Objective::Integrals,
        },
        max_iterations: spec.max_iterations.unwrap_or(d.max_iterations),
        residual_target: spec.residual_target.unwrap_or(d.residual_target),
        gradient_tolerance: spec.gradient_tolerance.unwrap_or(d.gradient_tolerance),
        metric_cutoff: spec.metric_cutoff.unwrap_or(d.metric_cutoff),
    }
    .validate()?;
    if fit.residual_target == 0. {
        fit.residual_target = 0.;
    }
    Ok(fit)
}

fn wire_fit(fit: thc::Settings) -> ThcSettings {
    ThcSettings {
        objective: Some(match fit.objective {
            thc::Objective::Factors => FitObjective::Factors,
            thc::Objective::Integrals => FitObjective::Integrals,
        }),
        max_iterations: Some(fit.max_iterations),
        residual_target: Some(fit.residual_target),
        gradient_tolerance: Some(fit.gradient_tolerance),
        metric_cutoff: Some(fit.metric_cutoff),
    }
}

impl Resolved {
    pub(crate) fn spec(&self) -> &Spec {
        &self.spec
    }

    pub(crate) fn fit(&self) -> Option<thc::Settings> {
        self.fit
    }

    /// Must pass before integrals/cache lookup. Native pricing validates local
    /// fit domains without allocating leaves or constructing candidate operators.
    pub(crate) fn check_shape(&self, n: usize) -> Result<()> {
        if !(2..=128).contains(&n) {
            return Err(invalid(
                "resource family requires 2..=128 full spatial orbitals",
            ));
        }
        for candidate in &self.spec.candidates {
            if let Candidate::Thc { rank } = *candidate {
                if rank < n || rank > n * (n + 1) / 2 {
                    return Err(invalid("THC rank must lie between n and n(n+1)/2"));
                }
                thc::fit_workspace_bytes(n, rank, 1, self.fit.expect("resolved THC controls"))?;
            }
        }
        Ok(())
    }

    /// Fixed controls for candidate provenance, not a standalone AO-fit request
    /// to send through legacy dispatch. The family generator must fit in the
    /// common canonical frame and carry that frame's separate provenance.
    pub(crate) fn request(&self, index: usize) -> Result<InteractionSpec> {
        let threshold = self.spec.cholesky_threshold;
        match self
            .spec
            .candidates
            .get(index)
            .ok_or_else(|| invalid("candidate index out of range"))?
        {
            Candidate::Spectral { spectral_threshold } => Ok(InteractionSpec::Spectral {
                cholesky_threshold: threshold,
                spectral_threshold: *spectral_threshold,
            }),
            Candidate::Thc { rank } => {
                let fit = wire_fit(self.fit.expect("resolved THC controls"));
                Ok(InteractionSpec::Thc {
                    cholesky_threshold: threshold,
                    rank: *rank,
                    replacement_target_ha: None,
                    objective: fit.objective.map(|o| {
                        match o {
                            FitObjective::Factors => "factors",
                            FitObjective::Integrals => "integrals",
                        }
                        .into()
                    }),
                    max_iterations: fit.max_iterations,
                    residual_target: fit.residual_target,
                    gradient_tolerance: fit.gradient_tolerance,
                    metric_cutoff: fit.metric_cutoff,
                })
            }
        }
    }
}
