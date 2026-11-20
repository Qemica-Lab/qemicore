//! Keep rigid and genuinely relaxed source evidence distinct.
use super::{Energy, joint, scan};

pub(super) enum Native {
    Rigid(Box<joint::Refinement<scan::Scan>>),
    Relaxed(Box<joint::Refinement<scan::relaxed::audit::Audit>>),
}

impl Native {
    pub(super) fn replacement(
        &self,
        mode: Option<usize>,
    ) -> super::Result<super::replacement::Replacement<'_>> {
        Ok(super::replacement::Replacement {
            mode: mode.ok_or_else(|| super::invalid("unassigned scan mode"))?,
            spectrum: &self
                .history()
                .last()
                .and_then(|step| step.spectral.as_ref())
                .ok_or_else(|| super::invalid("converged scan lacks final spectrum"))?
                .quantization
                .spectrum,
        })
    }

    pub(super) fn history(&self) -> &[joint::Step] {
        match self {
            Self::Rigid(r) => &r.history,
            Self::Relaxed(r) => &r.history,
        }
    }

    pub(super) fn model(&self) -> Option<&scan::model::Model> {
        match self {
            Self::Rigid(r) => r.construction.model.as_ref(),
            Self::Relaxed(r) => r.construction.model.as_ref(),
        }
    }

    pub(super) fn initial_reference(&self) -> Energy {
        match self {
            Self::Rigid(r) => r.initial_reference_energy,
            Self::Relaxed(r) => r.initial_reference_energy,
        }
    }

    pub(super) fn final_reference(&self) -> Energy {
        match self {
            Self::Rigid(r) => r.construction.source.reference_energy,
            Self::Relaxed(r) => r.construction.source.reference_energy,
        }
    }

    pub(super) fn inertia_reference(&self) -> Option<joint::InertiaReference> {
        match self {
            Self::Rigid(r) => r.inertia_reference,
            Self::Relaxed(r) => r.inertia_reference,
        }
    }
}
