//! Deterministic `basis = auto`: selection over the vendored library
//! driven by target accuracy and system composition. Deterministic first; the
//! ML predictor is an optional upgrade behind the same trait.
pub mod ladder;
pub mod select;
