//! Automatic-symmetry wire contracts for native and ordinary periodic diagnostics.
//!
//! Requests reject unknown fields recursively; result-setting views accept
//! additive fields at every level. Deserialization does not validate numerical
//! domains or promise that discovery will finish. Native adapters must check
//! every size conversion and the original numerical/work controls before use.
use crate::units::Length;
use serde::{Deserialize, Serialize};

pub mod report;

#[cfg(test)]
mod tests;

/// Explicit workspace capacity and complete scientific search/fitting policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "AutomaticSymmetrySpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Positive parent-funded workspace quota, not scientific identity or RSS.
    /// Report storage needs a separate retained allowance in the adapter.
    pub workspace_bytes: u64,
    /// Every physical bound and all six native stage policies, without defaults.
    pub policy: Policy,
}

// Generate paired wire types from one field list so strictness does not leak
// into result readers and the typed conversion cannot omit a declared field.
macro_rules! controls {
    ($(#[$doc:meta])* $request:ident => $settings:ident {
        $($(#[$field_doc:meta])* $field:ident: $input:ty => $output:ty),* $(,)?
    }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        #[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
        #[serde(deny_unknown_fields)]
        pub struct $request {
            $($(#[$field_doc])* pub $field: $input),*
        }
        #[doc = concat!("Additive result-setting view of [`", stringify!($request), "`].")]
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        #[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
        pub struct $settings {
            $($(#[$field_doc])* pub $field: $output),*
        }
        impl From<$request> for $settings {
            fn from(input: $request) -> Self {
                Self { $($field: setting(input.$field)),* }
            }
        }
    };
}

fn setting<T, U: From<T>>(value: T) -> U {
    U::from(value)
}

controls! {
    /// Original physical bounds and explicit controls for the six native stages.
    Policy => Settings {
        /// Largest absolute principal strain, finite and in 0..=0.25.
        max_principal_strain: f64 => f64,
        /// Nonnegative finite all-original-site displacement bound, in Bohr.
        max_site_displacement_bohr: Length => Length,
        /// Positive finite independent physical-validation tolerance, in Bohr.
        validation_tolerance_bohr: Length => Length,
        /// Stage 1: complete identity-rotation action/group discovery.
        translations: TranslationLimits => TranslationSettings,
        /// Stage 2: exact translation-frame family construction.
        frames: FrameLimits => FrameSettings,
        /// Stage 3: aggregate all-frame primitive action/group discovery.
        searches: SearchLimits => SearchSettings,
        /// Stage 4: complete original-source fitting family.
        fitting: FittingLimits => FittingSettings,
        /// Stage 5: every original fitted donor checked against every target.
        cross_validation: CrossLimits => CrossSettings,
        /// Stage 6: exact containment and common-witness selection.
        selection: SelectionLimits => SelectionSettings,
    }
}

controls! {
    /// Positive whole-search guarded rotation enumeration ceilings.
    RotationLimits => RotationSettings {
        /// Integer-vector visits, including rejected vectors.
        vector_trials: u64 => u64,
        /// Candidate rotation triples, including rejected triples.
        rotation_trials: u64 => u64,
    }
}

controls! {
    /// Positive aggregate action/group ceilings, never reset per anchor or frame.
    ActionLimits => ActionSettings {
        /// Guarded rotation enumeration, aggregated over accepted frames.
        rotations: RotationLimits => RotationSettings,
        /// Ordered site-pair visits across all eligible edge pools.
        site_pairs: u64 => u64,
        /// Integer-image box visits across all edge pools.
        image_trials: u64 => u64,
        /// Retrieved assignment edges, including used-target rejections.
        bijection_trials: u64 => u64,
        /// Retained action assignments, including distinct image branches.
        actions: u64 => u64,
        /// Subgroup/action visits, including existing generators.
        extension_trials: u64 => u64,
        /// Weighted ordered-product work, including early rejections.
        product_work: u64 => u64,
        /// Retained candidate groups, including nonmaximal groups.
        groups: u64 => u64,
    }
}

controls! {
    /// Positive translation-search ceilings; no unused rotation-pool policy.
    TranslationLimits => TranslationSettings {
        /// Ordered source/target site-pair visits.
        site_pairs: u64 => u64,
        /// Integer-image box visits.
        image_trials: u64 => u64,
        /// Retrieved assignment edges across all anchored searches.
        bijection_trials: u64 => u64,
        /// Retained identity-rotation action assignments.
        actions: u64 => u64,
        /// Subgroup/action extension visits.
        extension_trials: u64 => u64,
        /// Weighted ordered-product work.
        product_work: u64 => u64,
        /// All retained translation groups, including nonmaximal groups.
        groups: u64 => u64,
    }
}

controls! {
    /// Positive complete translation-frame family ceilings.
    FrameLimits => FrameSettings {
        /// Original translation groups, including exact rejected frames.
        max_groups: u64 => u64,
        /// Aggregate exact lifted-resolution products over the family.
        max_products: u64 => u64,
    }
}

controls! {
    /// Positive all-frame primitive search ceilings.
    SearchLimits => SearchSettings {
        /// Every frame, including exact rejections.
        max_frames: u64 => u64,
        /// Componentwise aggregate work/output ceilings, not reset per frame.
        search: ActionLimits => ActionSettings,
    }
}

controls! {
    /// Positive per-projector dimension ceilings; no rank truncation.
    ProjectorLimits => ProjectorSettings {
        /// Original source scalar coordinates, three per site.
        max_coordinates: u64 => u64,
        /// Complete exact constraint rank, without discarding directions.
        max_rank: u64 => u64,
    }
}

controls! {
    /// Positive complete-family original-source fitting ceilings.
    FittingLimits => FittingSettings {
        /// Original frames, including exact rejections.
        max_frames: u64 => u64,
        /// All candidate groups, including exact affine collisions.
        max_groups: u64 => u64,
        /// Maximum affine candidates checked in each single group attempt.
        iterations_per_group: u32 => u32,
        /// Aggregate checked affine candidates across the complete family.
        max_iterations: u64 => u64,
        /// All classification, canonicalization and fitting resolver products.
        max_products: u64 => u64,
        /// Aggregate canonical operation-pair separation tests.
        max_pair_tests: u64 => u64,
        /// Generated scalar equations, including zero/dependent equations.
        max_rows: u64 => u64,
        /// Actual nonzero forward/backward exact row eliminations.
        max_reductions: u64 => u64,
        /// Explicit dimension policy for every individual projector.
        projector: ProjectorLimits => ProjectorSettings,
    }
}

controls! {
    /// Positive complete donor-by-target physical-evidence ceilings.
    CrossLimits => CrossSettings {
        /// Original frames, including exact rejections.
        max_frames: u64 => u64,
        /// Original groups, including exact affine collisions.
        max_groups: u64 => u64,
        /// Original fitted donor geometries, without deduplication.
        max_donors: u64 => u64,
        /// Every donor-by-faithful-target check, including non-validation.
        max_checks: u64 => u64,
        /// Aggregate canonicalization and validation resolver work.
        max_products: u64 => u64,
        /// Canonical operation-pair comparisons over targets.
        max_pair_tests: u64 => u64,
    }
}

controls! {
    /// Positive preparation/matrix ceilings and explicit per-comparison policy.
    SelectionLimits => SelectionSettings {
        /// Original frames, including exact rejections.
        max_frames: u64 => u64,
        /// Original groups, including exact affine collisions.
        max_groups: u64 => u64,
        /// Aggregate canonical resolver products across all candidates.
        max_products: u64 => u64,
        /// Aggregate canonical operation-separation pairs.
        max_pair_tests: u64 => u64,
        /// Complete ordered comparison matrix, including the diagonal.
        max_comparisons: u64 => u64,
        /// Ceilings for EACH containment comparison, not a shared total.
        per_comparison: ContainmentLimits => ContainmentSettings,
    }
}

controls! {
    /// Positive ceilings for one exact directional group-containment comparison.
    ContainmentLimits => ContainmentSettings {
        /// Source/target point-rotation pairs visited.
        max_rotation_tests: u64 => u64,
        /// Complete target translation quotient in the supplied source lattice.
        max_cosets: u64 => u64,
        /// Existing-coset equality comparisons during complete closure.
        max_coset_pair_tests: u64 => u64,
        /// All matched-point/coset operations emitted for exact inclusion.
        max_expanded_operations: u64 => u64,
        /// Exact-origin controls shared within this comparison only.
        origin: OriginLimits => OriginSettings,
    }
}

controls! {
    /// Positive operation-count and exact-origin search ceilings.
    OriginLimits => OriginSettings {
        /// Maximum supplied source operation count.
        max_source_operations: u64 => u64,
        /// Maximum supplied target count, including extra alternatives.
        max_target_operations: u64 => u64,
        /// Complete origin candidates, including zero/repeated candidates.
        max_candidates: u64 => u64,
        /// All input-separation and matching pair visits in this comparison.
        max_pair_tests: u64 => u64,
    }
}
