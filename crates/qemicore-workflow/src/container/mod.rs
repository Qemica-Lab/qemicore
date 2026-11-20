//! Job containers.
//!
//! The first principle: the struct is canonical and every container is a view.
//! TOML, JSON and SQLite are three renderings of one schema, never three
//! parsers — which is why nothing here defines a field, and why a round-trip
//! test between containers is a single generic test over the schema rather than
//! one test per format.
//!
//! JSON is [`qemicore_common::schema::job::JobSpec::from_json`] and TOML is
//! [`qemicore_common::schema::job::JobSpec::from_toml`]; each is one `serde`
//! call on the struct and needs no module. SQLite is here.

pub(crate) mod index;
pub mod sqlite;
