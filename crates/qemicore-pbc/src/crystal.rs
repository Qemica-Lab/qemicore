//! Ordered fractional sites, per-lattice-axis periodicity and structure identity.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::hash::{ContentHash, content_hash};
use qemicore_common::units::Length;
use qemicore_mol::{Atom, element};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

use crate::Lattice;
use crate::lattice::invalid;

/// Versioned structure document, separate from molecular job/result schemas.
pub const CRYSTAL_SCHEMA: &str = "crystal/0.1";

/// A nucleus and fractional coordinates in the stored lattice basis.
/// Site validity is checked by [`Crystal::new`], not by field assignment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Site {
    /// Atomic number; the current molecular element table limits this to H–Rn.
    pub z: u32,
    /// Dimensionless fractional position; may lie outside the representative cell.
    pub fractional: [f64; 3],
}

/// Validated periodic structure. No electronic charge, spin or Hamiltonian is implied.
///
/// Atom order, unwrapped fractional positions, lattice basis and periodic flags
/// are representation identity. Equivalent supercells, rotations, permutations
/// and lattice translations are not silently canonicalized.
#[derive(Debug, PartialEq)]
pub struct Crystal {
    lattice: Lattice,
    periodic: [bool; 3],
    sites: Vec<Site>,
}

#[derive(Serialize)]
struct Document<'a> {
    schema: &'static str,
    vectors_bohr: [[f64; 3]; 3],
    periodic: [bool; 3],
    sites: &'a [Site],
}

#[derive(Deserialize)]
struct Input {
    schema: String,
    vectors_bohr: [[f64; 3]; 3],
    periodic: [bool; 3],
    sites: Vec<Site>,
}

impl Crystal {
    /// Validate and take ownership of caller-allocated sites, without cloning.
    /// A full 3D cell is required even when fewer than three axes are periodic.
    ///
    /// # Errors
    /// Refuses empty sites, unsupported elements or non-finite/unrepresentable
    /// coordinates; checks cancellation throughout validation.
    pub fn new(ctx: &Ctx, lattice: Lattice, periodic: [bool; 3], sites: Vec<Site>) -> Result<Self> {
        ctx.check_cancelled()?;
        if sites.is_empty() {
            return Err(invalid("cell.sites", "at least one site is required"));
        }
        for site in &sites {
            ctx.check_cancelled()?;
            element::symbol(site.z)?;
            lattice.cartesian(site.fractional)?;
        }
        Ok(Self {
            lattice,
            periodic,
            sites,
        })
    }

    /// Stored, validated lattice.
    #[must_use]
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }
    /// Periodicity along the ordered lattice vectors, not Cartesian axes.
    #[must_use]
    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }
    /// Sites in input order, with no implicit wrapping or reordering.
    #[must_use]
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    /// Cartesian atoms at the stored (possibly unwrapped) sites, without replication.
    /// The returned array is caller-owned after temporary admission is released.
    ///
    /// # Errors
    /// Propagates memory admission, coordinate conversion and cancellation errors.
    pub fn cartesian_atoms(&self, ctx: &Ctx) -> Result<Vec<Atom>> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.sites.len(), 128)?;
        self.sites
            .iter()
            .map(|site| {
                ctx.check_cancelled()?;
                Ok(Atom {
                    z: site.z,
                    position: self.lattice.cartesian(site.fractional)?,
                })
            })
            .collect()
    }

    /// Produce a wrapped copy, leaving nonperiodic coordinates and atom order alone.
    /// This is representative-cell wrapping, not a minimum-image distance search.
    ///
    /// # Errors
    /// Propagates wrapping, memory admission and cancellation errors.
    pub fn wrapped(&self, ctx: &Ctx) -> Result<Self> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.sites.len(), 128)?;
        let sites = self
            .sites
            .iter()
            .map(|site| {
                ctx.check_cancelled()?;
                Ok(Site {
                    z: site.z,
                    fractional: Lattice::wrap(site.fractional, self.periodic)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(ctx, self.lattice, self.periodic, sites)
    }

    fn document(&self) -> Document<'_> {
        Document {
            schema: CRYSTAL_SCHEMA,
            vectors_bohr: self.lattice.vectors_bohr(),
            periodic: self.periodic,
            sites: &self.sites,
        }
    }

    /// Canonical hash of this exact structure representation under `crystal/0.1`.
    /// Uses the common hash construction, including signed-zero normalization.
    ///
    /// # Errors
    /// Propagates cancellation, memory admission and canonical serialization errors.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.sites.len(), 2048)?;
        let hash = content_hash(&self.document(), CRYSTAL_SCHEMA)?;
        ctx.check_cancelled()?;
        Ok(hash)
    }

    /// Serialize a self-contained native structure document, not a molecular job.
    ///
    /// # Errors
    /// Propagates cancellation and memory admission; refuses serialization failures.
    pub fn to_json(&self, ctx: &Ctx) -> Result<String> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, self.sites.len(), 2048)?;
        let json =
            serde_json::to_string(&self.document()).map_err(|e| invalid("cell", &e.to_string()))?;
        ctx.check_cancelled()?;
        Ok(json)
    }

    /// Read and validate a `crystal/0.1` document; all defining fields are required.
    /// Unknown additive fields are ignored. Scratch is admitted before parsing;
    /// the caller retains ownership of the input text and returned structure.
    ///
    /// # Errors
    /// Refuses invalid JSON, schema versions, lattices and sites, and propagates
    /// cancellation and memory-admission errors.
    pub fn from_json(ctx: &Ctx, json: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, json.len(), 64)?;
        let input: Input =
            serde_json::from_str(json).map_err(|e| invalid("cell", &e.to_string()))?;
        ctx.check_cancelled()?;
        if input.schema != CRYSTAL_SCHEMA {
            return Err(invalid("cell.schema", "expected crystal/0.1"));
        }
        let lattice = Lattice::new(input.vectors_bohr.map(|v| v.map(Length::bohr)))?;
        Self::new(ctx, lattice, input.periodic, input.sites)
    }
}

pub(crate) fn admit(ctx: &Ctx, count: usize, per_item: u64) -> Result<Reservation<'_>> {
    let bytes = u64::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(per_item))
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(|| invalid("cell", "workspace size overflow"))?;
    Reservation::new(ctx, bytes)
}
