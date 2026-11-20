//! The model card every adaptive component carries.
//!
//! The same six things are asked of every model, whatever it does: its
//! identity and content-hashed weights, a description of its training data,
//! its validity domain, its *measured* out-of-distribution behaviour, the
//! conditions that trigger fallback, and the deterministic default it
//! replaces. [`ModelCard`] is those six and nothing else, so a card for an
//! SCF guess, an active-space predictor and a learned rung read alike.
//!
//! A kind of model with more to say keeps its own, richer card and converts:
//! the learned rung's `qemicore_uq::learned::model_card::ModelCard` reduces
//! to this one through its `general` method, and the record of a decision
//! ([`super::record`]) refers to a card by [`ModelCardRef`], the card's
//! content hash, rather than copying it into every record.
//!
//! # What is not here
//!
//! No registry. Where cards and weights live, and how a card is looked up
//! from its reference, is the job of the reserved `qemicore-ai` crate;
//! nothing in this build loads a model by reference.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::hash::content_hash;

/// Schema of a [`ModelCard`].
pub const MODEL_CARD_SCHEMA: &str = "qemicore.model-card.general/1";

/// The six statements asked of every model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelCard {
    /// [`MODEL_CARD_SCHEMA`].
    pub schema: String,
    /// Versioned identifier of the model class.
    pub model_id: String,
    /// Content hash of the weights and everything else fitted.
    pub weights_hash: String,
    /// What evaluates the model.
    pub runtime: String,
    /// What the model was fitted to, in words, with its record hash.
    pub training_data: String,
    /// Where the model may be used, one statement each.
    pub validity_domain: Vec<String>,
    /// What was *measured* outside the training distribution, or the plain
    /// statement that nothing was.
    pub out_of_distribution: String,
    /// When the deterministic default runs instead.
    pub fallback_conditions: Vec<String>,
    /// The deterministic default it replaces.
    pub deterministic_default: String,
    /// The schema of the richer card it was reduced from, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail_schema: Option<String>,
}

/// A reference to a model card from a decision record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelCardRef {
    /// The card's schema.
    pub schema: String,
    /// The model it describes.
    pub model_id: String,
    /// The weights it describes.
    pub weights_hash: String,
    /// Content hash of the whole card.
    pub card_hash: String,
}

impl ModelCard {
    /// The reference a decision record carries.
    ///
    /// # Errors
    /// As [`content_hash`].
    pub fn reference(&self) -> Result<ModelCardRef> {
        Ok(ModelCardRef {
            schema: self.schema.clone(),
            model_id: self.model_id.clone(),
            weights_hash: self.weights_hash.clone(),
            card_hash: content_hash(self, MODEL_CARD_SCHEMA)?.to_hex(),
        })
    }
}
