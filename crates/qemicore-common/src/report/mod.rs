//! Report renderers.
//!
//! Every renderer here depends on nothing but [`crate::schema`] types, which is
//! what makes each one *provably a view*: a number can only reach a report by
//! coming from a field. Deriving numbers by parsing a rendered report is the
//! failure this design exists to eliminate.

pub mod campaign;
pub mod crossover;
pub mod jsonl;
pub mod markdown;
pub mod plain;
pub mod tsv;
