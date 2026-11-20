//! Schema version strings.
//!
//! `0.x` makes no compatibility promise; `1.0` begins the additive-only
//! guarantee. Qemica pins the version it understands.

/// Version of the job-spec schema.
pub const JOB_SCHEMA: &str = "job/0.1";

/// Schema of the published error-code artifact.
///
/// Versioned separately from `job`/`result`: it describes the *code list*, and
/// adding an error code should not imply a result-schema change.
pub const CODES_SCHEMA: &str = "codes/0.1";
/// Version of the result schema.
pub const RESULT_SCHEMA: &str = "result/0.1";

/// Schema identifier of the plan document `qemicore plan` serves.
pub const PLAN_SCHEMA: &str = "plan/0.1";
