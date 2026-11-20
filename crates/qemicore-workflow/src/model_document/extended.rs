//! Canonical extended coverage, native dispatch controls and result provenance.
use super::{Output, Quadrature, projector, spin::Reference};
use crate::model::extended::{Controls, Family, State};
use qemicore_common::Result;
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_mol::Molecule;
use qemicore_scf::{model::extended::Evaluation, rohf::Convention};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Envelope {
    exponent_ratio: u32,
    scaled_displacement: u32,
}
impl Default for Envelope {
    fn default() -> Self {
        Self::from_native(analytic::extended::Envelope::default())
    }
}
pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Envelope>, D::Error> {
    map_only(deserializer).map(Some)
}

// Serde's derived struct visitor also accepts sequences; coverage controls and
// cached provenance are explicitly JSON objects, never positional arrays.
fn map_only<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<T, D::Error> {
    struct Object<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("an envelope object")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            map: M,
        ) -> std::result::Result<T, M::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    deserializer.deserialize_map(Object(std::marker::PhantomData))
}
impl Envelope {
    pub(super) fn from_native(e: analytic::extended::Envelope) -> Self {
        Self {
            exponent_ratio: e.exponent_ratio,
            scaled_displacement: e.scaled_displacement,
        }
    }
    pub(super) fn native(self) -> analytic::extended::Envelope {
        analytic::extended::Envelope {
            exponent_ratio: self.exponent_ratio,
            scaled_displacement: self.scaled_displacement,
        }
    }
    pub(super) fn validate(self) -> Result<()> {
        self.native().validate()
    }
    pub(super) fn controls(self, q: Quadrature) -> Controls {
        Controls {
            envelope: self.native(),
            radial: analytic::DirectionalSettings {
                value: analytic::Settings {
                    tolerance: q.tolerance,
                    max_rounds: q.max_rounds,
                },
                derivative_tolerance: q.derivative_tolerance,
            },
        }
    }
}
pub(super) fn family(reference: Reference) -> Family {
    match reference {
        Reference::Rhf => Family::Rhf,
        Reference::Uhf => Family::Uhf,
        Reference::RohfRoothaan => Family::Rohf(Convention::Roothaan),
        Reference::RohfDavidson => Family::Rohf(Convention::Davidson),
    }
}
pub(super) fn output(
    state: Evaluation<State<'_>>,
    molecule: Molecule,
    optimization: Option<Value>,
) -> Output {
    let mut output = match state.result {
        State::Rhf(g) => projector::State::Analytic(g).output(molecule, optimization),
        State::Spin(g) => super::spin::output(g, molecule, optimization),
    };
    output.envelope = Some(Envelope::from_native(state.envelope));
    output
}

pub(super) fn validate_cached(data: &str, expected: Envelope) -> Result<()> {
    #[derive(Deserialize)]
    struct Header {
        #[serde(deserialize_with = "map_only")]
        envelope: RequiredEnvelope,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RequiredEnvelope {
        exponent_ratio: u32,
        scaled_displacement: u32,
    }
    let header: Header = serde_json::from_str(data)
        .map_err(|e| super::invalid(format!("invalid cached extended model data: {e}")))?;
    let actual = Envelope {
        exponent_ratio: header.envelope.exponent_ratio,
        scaled_displacement: header.envelope.scaled_displacement,
    };
    if actual != expected {
        return Err(super::invalid("cached model data envelope mismatch"));
    }
    actual.validate()
}
