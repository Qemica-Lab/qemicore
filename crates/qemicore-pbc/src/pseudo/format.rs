use std::collections::BTreeMap;

use qemicore_common::{Result, ctx::Ctx, hash::content_hash};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

use super::{admit, invalid};

/// Native format and radial/operator convention version.
pub const SCHEMA: &str = "qemicore-pseudo/0.1";

/// Published upstream evidence, not native validation or an error guarantee.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validation {
    /// Exact catalog URL (pin a revision where available).
    pub source_url: String,
    /// BLAKE3 of the bundled catalog bytes (one final newline is normalized).
    pub source_hash: String,
    /// Published rounded Delta in meV/atom; retained as text, not exact zero.
    pub delta_mev: String,
    /// Published rounded renormalized Delta1 in meV/atom.
    pub delta1_mev: String,
    /// Published rounded GBRV lattice error in percent, if reported.
    pub gbrv_percent: Option<String>,
    /// Low, normal, high kinetic-energy cutoff hints in Hartree.
    pub cutoff_hints_ha: [f64; 3],
}

/// Attribution and source identity supplied by the offline data curator.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Collection name including release, functional and relativity.
    pub collection: String,
    /// Exact uncompressed source identity, checked during import.
    pub source_hash: String,
    /// Download location; metadata only, never fetched at runtime.
    pub source_url: String,
    /// Retrieval date, YYYY-MM-DD.
    pub retrieved: String,
    /// Data license, not the generator software's license.
    pub license: String,
    /// Legal terms URL.
    pub license_url: String,
    /// Upstream evidence distinguishing data from software licensing.
    pub license_evidence_url: String,
    /// Creator attribution; does not imply endorsement.
    pub attribution: String,
    /// Scientific citations.
    pub citations: Vec<String>,
    /// Optional upstream physical validation record.
    pub validation: Option<Validation>,
}

/// One physical array, with all original UPF attributes preserved.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Array {
    /// Attributes in original UPF units, including indices and angular momenta.
    #[serde(deserialize_with = "unique_map")]
    pub attributes: BTreeMap<String, String>,
    /// Samples in the conventions documented by [`super`].
    pub values: Vec<f64>,
}

/// Authoritative native data included in the canonical hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Payload {
    /// Must equal [`SCHEMA`]; fixes units and projector/density conventions.
    pub schema: String,
    /// Original header attributes, in original UPF units.
    #[serde(deserialize_with = "unique_map")]
    pub header: BTreeMap<String, String>,
    /// Original radial mesh attributes.
    #[serde(deserialize_with = "unique_map")]
    pub mesh_attributes: BTreeMap<String, String>,
    /// Complete opaque human-readable generation/input/license section.
    pub info: String,
    /// Physical arrays keyed by original tag, e.g. `PP_R`, `PP_BETA.1`.
    #[serde(deserialize_with = "unique_map")]
    pub arrays: BTreeMap<String, Array>,
    /// Source identity, license and upstream validation.
    pub provenance: Provenance,
}

/// Self-verifying native document. Use [`Loaded::parse`] to validate it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    /// Data and provenance covered by the hash.
    pub payload: Payload,
    /// Canonical Qemicore BLAKE3 identity of `payload`, under [`SCHEMA`].
    pub recorded_hash: String,
}

pub(super) fn unique_map<'de, D, V>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Visitor<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> serde::de::Visitor<'de> for Visitor<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with unique keys")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<Self::Value, M::Error> {
            let mut result = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, V>()? {
                if result.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate object key"));
                }
            }
            Ok(result)
        }
    }
    deserializer.deserialize_map(Visitor(std::marker::PhantomData))
}

/// Validated immutable data with retained context memory admission.
pub struct Loaded<'ctx> {
    document: Document,
    _memory: Reservation<'ctx>,
}

impl<'ctx> Loaded<'ctx> {
    /// Parse, validate conventions and refuse a missing or mismatched hash.
    ///
    /// # Errors
    /// Refuses malformed/unsupported data, memory exhaustion or cancellation.
    pub fn parse(ctx: &'ctx Ctx, text: &str) -> Result<Self> {
        let memory = admit(ctx, text.len())?;
        let document: Document = serde_json::from_str(text).map_err(|e| invalid(e.to_string()))?;
        super::upf::validate(ctx, &document.payload)?;
        ctx.check_cancelled()?;
        if content_hash(&document.payload, SCHEMA)?.to_hex() != document.recorded_hash {
            return Err(invalid("native content hash mismatch"));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            document,
            _memory: memory,
        })
    }

    pub(super) fn stamped(
        ctx: &'ctx Ctx,
        payload: Payload,
        memory: Reservation<'ctx>,
    ) -> Result<Self> {
        super::upf::validate(ctx, &payload)?;
        let recorded_hash = content_hash(&payload, SCHEMA)?.to_hex();
        ctx.check_cancelled()?;
        Ok(Self {
            document: Document {
                payload,
                recorded_hash,
            },
            _memory: memory,
        })
    }

    /// Borrow the verified document; mutation requires another parse/verification.
    pub fn document(&self) -> &Document {
        &self.document
    }

    /// Serialize the verified document. Returned text is caller-owned.
    ///
    /// # Errors
    /// Propagates cancellation or serialization failure.
    pub fn to_json(&self, ctx: &Ctx) -> Result<String> {
        ctx.check_cancelled()?;
        let text = serde_json::to_string(&self.document).map_err(|e| invalid(e.to_string()))?;
        ctx.check_cancelled()?;
        Ok(text)
    }
}
