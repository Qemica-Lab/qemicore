//! One calculation spread over worker processes (`engine.workers`): the
//! request's timeouts and the record of who computed what.
//!
//! The worker list and the timeouts change when a result arrives, never its
//! bits, so neither is in the identity: the canonical document drops both,
//! and the record lives under `run`, beside the wall time, outside the cache
//! audit's comparison. The tile length (`engine.tile_tasks`) does change the
//! bits beyond one task per tile, and is in the identity when it does.

use serde::{Deserialize, Serialize};

/// Timeouts of a distributed build (`engine.worker_timeouts`). Absent
/// members take the coordinator's defaults. Like the worker list, never in
/// the identity: they change when a worker is given up on, not a number.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WorkerTimeoutsSpec {
    /// TCP connect and handshake, per worker, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_seconds: Option<f64>,
    /// Interval at which a computing worker sends heartbeats, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heartbeat_seconds: Option<f64>,
    /// Silence after which a worker is declared lost, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silence_seconds: Option<f64>,
}

/// Who computed a distributed Fock build (`run.distributed`): provenance
/// of an invocation, like the wall time — absent from the identity and from
/// the cache audit's comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DistributedRunInfo {
    /// The worker addresses the job named.
    pub workers: Vec<String>,
    /// Consecutive direct-build tasks per tile.
    pub tile_tasks: u32,
    /// Distributed `J`/`K` builds executed.
    pub builds: u64,
    /// Tiles the coordinator computed itself.
    pub tiles_local: u64,
    /// Tiles each worker returned, in connection order.
    pub tiles_remote: Vec<WorkerTiles>,
    /// Workers dropped from the session, with the reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lost: Vec<String>,
}

/// Tiles one worker returned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WorkerTiles {
    /// Its address.
    pub address: String,
    /// Tiles it returned.
    pub tiles: u64,
}
