//! Error-correcting codes, behind a trait.
//!
//! A logical resource count — qubits and operations — is a property of the
//! algorithm. Turning it into physical qubits and wall-clock time is a property
//! of the **code**, and that landscape moves: magic-state cultivation and qLDPC
//! families have already shifted published overheads substantially. Baking
//! surface-code assumptions into the estimator would make every number it emits
//! age into wrongness rather than move with the field.
//!
//! So the code is a trait from the first version, with the surface code as one
//! implementation rather than as the implementation. Swapping it is how an
//! estimate is re-costed when the field's numbers change.
//!
//! # What the trait owns, and what it does not
//!
//! Two consumers cost through it. The legacy data-only count asks one question,
//! [`QecScheme::physical`]. The factory scenarios in [`crate::factory`] ask the
//! law piecewise, because they search distances themselves: the error of one
//! tile in one code cycle, the qubits in a tile, the cycles a logical step
//! lasts, which distances exist at all, and whether the device is below
//! threshold. A scenario that inlined any one of those would still be a
//! surface-code scenario whatever scheme it was handed, so all five are trait
//! methods and the scenarios hold none of them.
//!
//! What the trait does **not** own is the distillation protocol. The factory
//! scenarios are 15-to-1 scenarios: eleven tiles for eleven steps per block,
//! fifteen stored outputs per non-leaf level, four states and one ancilla per
//! Toffoli. Those are facts about one protocol laid out in one code's tiles,
//! and they stay fixed in [`crate::factory`] whichever scheme is passed. A
//! scheme whose factory is not that block needs a different factory model, not
//! a different implementation of this trait.
//!
//! # Every number here carries the model that produced it
//!
//! The requirement is that cost models cite their formulas. The
//! formulas below are the standard threshold-scaling relations for the surface
//! code, and they are **stated in the output**, not merely applied — see
//! [`QecScheme::model`]. A reader who disagrees with a relation can see which one
//! produced the number, which is the difference between a reproducible estimate
//! and a figure.
//!
//! # Held to a published table
//!
//! The per-tile law — the default constants are Litinski's Eq. (10),
//! `p_L = 0.1(100p)^((d+1)/2)` per tile per code cycle, with `2d²` qubits per
//! tile and `d` cycles per step — reproduces the distances, failure
//! probabilities, qubits and times of Litinski (2019), §4.3 Eqs. (11)–(12) and
//! Table 2 (`tests/published_tables.rs`). Both consumers read it: the factory
//! scenarios piecewise, and the data-only [`QecScheme::physical`] count by the
//! paper's own composition, charging every tile in every one of the `d` code
//! cycles of every logical operation. Given the paper's tile and step counts,
//! the data-only count picks the printed d = 13 and 27 and the printed 55,400
//! and 306,000 qubits.
//!
//! # Beyond the surface code
//!
//! [`bivariate_bicycle`] holds the five bivariate bicycle qLDPC codes of
//! Bravyi *et al.* (2024) as schemes costed as memories: they have no
//! lattice-surgery gate set, so they answer [`QecScheme::logical_operations`]
//! with a refusal and every factory scenario refuses them. Magic-state
//! cultivation is a factory model ([`crate::factory::cultivation`]), not a
//! scheme. [`simulated`] measures the surface code's per-cycle error on the
//! native Pauli-frame simulator and fits the law's two constants to it.
//!
//! It charges only the tiles it is given. A caller passing logical qubits
//! gets those qubits' tiles: the routing and factory tiles of a
//! lattice-surgery layout — Litinski's 164-tile minimal setup computes on 100
//! logical qubits — are neither counted nor charged unless the caller
//! includes them, so on the same computation the data-only count is the
//! smaller machine and may pick a smaller distance.
//!
//! [`surgery`] supplies that layout: Litinski's compact, intermediate and
//! fast data blocks beside distillation blocks, with the steps per `T` gate
//! they allow, costed by handing the layout's tiles and steps to
//! [`QecScheme::physical`]. From the layouts alone it reproduces the
//! paper's 164-, 210-, 226-, 363- and 700-tile machines, their distances,
//! qubits and times. A scheme states whether it can be laid out through
//! [`QecScheme::lattice_surgery`]; only the surface code can.

pub mod bivariate_bicycle;

pub mod simulated;

pub mod surgery;

/// The distance reported when no achievable code distance meets the target.
///
/// Two situations produce it — a device above threshold, where larger
/// distances make matters worse, and a target so tight that the required
/// distance overflows a `u32` (or its `2d²` qubits per tile overflow a `u64`,
/// which happens first). Both mean the same thing to a caller, which is
/// that the machine implied by the estimate cannot be built, so both report the
/// same sentinel rather than a large-but-finite number that would read as an
/// ordinary answer.
pub const UNACHIEVABLE: u32 = u32::MAX;

/// Physical resources for a logical computation.
#[derive(Debug, Clone, PartialEq)]
pub struct Physical {
    /// Code distance chosen to meet the target logical error rate.
    pub distance: u32,
    /// Physical qubits for the data registers.
    pub data_qubits: u64,
    /// Wall-clock seconds, from the logical operation count.
    pub seconds: f64,
    /// The formula set that produced these numbers.
    pub model: String,
}

/// Parameters of the physical device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Device {
    /// Physical error rate per operation.
    pub error_rate: f64,
    /// Syndrome-extraction cycle time, in seconds.
    pub cycle_seconds: f64,
}

impl Default for Device {
    fn default() -> Self {
        Self {
            // A superconducting device at the error rate the surface-code
            // literature conventionally assumes. Stated rather than hidden:
            // every physical number below moves with it.
            error_rate: 1e-3,
            cycle_seconds: 1e-6,
        }
    }
}

/// A scheme's relations as they read in a factory model line.
///
/// A factory estimate carries the formulas that produced it, so the words in
/// that line have to be the scheme's own: a line that printed `2d^2` beside
/// numbers computed from some other tile size would state a model that was not
/// the one applied. Every fragment here is therefore supplied by the scheme and
/// none is written into the factory code.
///
/// Only wording lives here. No number in this struct reaches the arithmetic,
/// which reads [`QecScheme::tile_cycle_error`] and its neighbours directly, so
/// the two can disagree only if an implementation describes a law it does not
/// apply. For the surface code a test holds the two together.
#[derive(Debug, Clone, PartialEq)]
pub struct Relations {
    /// The error of one tile in one code cycle, as a formula with the constants
    /// in use: `p_L=0.1*(p/0.01)^((d+1)/2)` for the default surface code.
    ///
    /// The parallel line names the law nowhere else, so a scheme that is not
    /// the conventionally assumed one should write a formula that identifies
    /// itself.
    pub tile_cycle_error: String,
    /// Where the relation is stated. The serial line prints it directly after
    /// its Litinski (2019) sentence, so the surface code's bare `Eq. (10)`
    /// reads as that paper's; any other scheme must name its source in full.
    pub source: &'static str,
    /// Physical qubits in one tile, as a formula in `d`: `2d^2`.
    pub tile_qubits: &'static str,
    /// The length of one logical time step as a compound adjective for
    /// "steps": `d-cycle`.
    pub step: &'static str,
    /// The admissible distances as an adjective: `odd`.
    pub distances: &'static str,
}

/// An error-correcting code, costed.
///
/// # A tile
///
/// The factory methods below speak of *tiles*: one patch of the code holding
/// one logical qubit, which is the unit the 15-to-1 protocol in
/// [`crate::factory`] is laid out in. A scheme states what a tile costs and how
/// it fails; how many tiles a factory block needs is the protocol's fact, not
/// the scheme's.
///
/// # How a scheme is passed
///
/// [`QecScheme::physical`] is called through `&dyn QecScheme`, and every method
/// here keeps the trait usable that way. The factory scenarios instead take
/// `S: QecScheme + Copy` by value, because their requests and retained
/// controls own the scheme and are themselves `Copy` and comparable. A scheme
/// is a handful of constants, so that costs nothing. A scheme chosen at run
/// time reaches them either as a reference — `&T` is a scheme for every
/// scheme `T`, `dyn QecScheme` included — or as the comparable value
/// [`Scheme`], built from the serializable selector [`QecSchemeId`].
pub trait QecScheme {
    /// Name, for the provenance record.
    fn name(&self) -> &'static str;

    /// The formulas this scheme applies, stated so an estimate can carry them.
    fn model(&self) -> String;

    /// Physical resources for `logical_qubits` held through
    /// `logical_operations`, with a total failure probability at most
    /// `target_failure`.
    fn physical(
        &self,
        device: Device,
        logical_qubits: u64,
        logical_operations: f64,
        target_failure: f64,
    ) -> Physical;

    /// Refuse parameters outside the scheme's own domain.
    ///
    /// # Errors
    /// What is wrong, in words. The caller puts its own field name on it,
    /// because the same scheme is validated from more than one entry point.
    fn validate(&self) -> std::result::Result<(), &'static str>;

    /// Whether more distance lowers the logical error on this device.
    ///
    /// False is not a bad input. It is a device the scheme cannot help, and
    /// every factory scenario reports it as such instead of returning counts.
    fn below_threshold(&self, device: Device) -> bool;

    /// The logical error of one tile during one code cycle at `distance`.
    ///
    /// `None` when the relation does not apply: a device that is not
    /// [below threshold](QecScheme::below_threshold), or a distance the scheme
    /// does not [admit](QecScheme::admissible_distance). A search over a common
    /// distance treats `None` as a distance that does not meet the target; an
    /// explicit lane machine, which has no other distance to try, is refused.
    /// Neither reads it as zero error.
    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64>;

    /// Physical qubits in one tile at `distance`, measurement qubits included.
    ///
    /// `None` when the count does not fit a `u64`.
    fn tile_qubits(&self, distance: u32) -> Option<u64>;

    /// Code cycles one logical time step lasts at `distance`.
    ///
    /// The factory recurrences count *steps*: eleven per 15-to-1 block, and an
    /// assumed number per Toffoli. This is the only conversion from those to
    /// code cycles, and so to seconds and to the exposure every tile's error
    /// accrues over. Must be positive and finite for an admissible distance;
    /// the estimators refuse a duration that is not.
    fn cycles_per_step(&self, distance: u32) -> f64;

    /// Whether the code exists at `distance`.
    ///
    /// This is the enumeration rule of every factory search: a search visits
    /// exactly the admissible distances in its window, ascending, and a window
    /// endpoint or ceiling that is not admissible is refused.
    fn admissible_distance(&self, distance: u32) -> bool;

    /// The relations above in words, for a factory model line.
    fn relations(&self) -> Relations;

    /// This scheme as the surface-code law, when it is exactly that.
    ///
    /// The typed optimization records store a threshold and a prefactor and
    /// replay through [`SurfaceCode`]. A scheme with any other law cannot be
    /// written into one without the record replaying as something it was not,
    /// so the record builders ask here and refuse on `None`, which is the
    /// default.
    fn as_surface_code(&self) -> Option<SurfaceCode> {
        None
    }

    /// Whether this scheme can cost logical operations at all.
    ///
    /// Every factory scenario consumes magic states by lattice surgery
    /// between tiles, and [`QecScheme::physical`] charges logical steps. A
    /// code that is costed here only as a memory has neither, and its
    /// [`QecScheme::cycles_per_step`] is a memory round rather than the length
    /// of a logical operation. Such a scheme answers `Err` with the reason,
    /// and every factory scenario refuses it as `Unsupported` before reading
    /// any of its relations. The default, and the surface code, answer `Ok`.
    ///
    /// # Errors
    /// The reason, in words, for a scheme without a logical gate set.
    fn logical_operations(&self) -> std::result::Result<(), &'static str> {
        Ok(())
    }

    /// The lattice-surgery rules this scheme's logical operations follow,
    /// which [`surgery::Layout`] lays a computation out by.
    ///
    /// The detail behind [`QecScheme::logical_operations`]: a scheme that has
    /// logical operations may still have no tile layout modelled. The default
    /// refuses with the reason [`QecScheme::logical_operations`] gives, or
    /// says that no layout is modelled; the surface code answers Litinski's
    /// rules ([`surgery::LITINSKI`]).
    ///
    /// # Errors
    /// The reason, in words, for a scheme without a modelled layout.
    fn lattice_surgery(&self) -> std::result::Result<surgery::SurgeryRules, &'static str> {
        self.logical_operations()?;
        Err("no lattice-surgery layout is modelled for this scheme")
    }
}

/// A reference to a scheme is that scheme.
///
/// This is what lets a scheme chosen at run time — a `&dyn QecScheme`, or a
/// reference into a `Box<dyn QecScheme>` — flow through the factory
/// scenarios, which take `S: QecScheme + Copy` by value: a shared reference
/// is `Copy` whatever it points at. Every method forwards, the defaulted ones
/// included, so a reference never answers differently from its referent.
/// The owned request and control types of the factory are generic in `S`;
/// with a reference they borrow the scheme for their lifetime, and they are
/// comparable only when the referent is (`&dyn QecScheme` is not; use
/// [`Scheme`] where a comparable run-time choice is needed).
impl<T: QecScheme + ?Sized> QecScheme for &T {
    fn name(&self) -> &'static str {
        (**self).name()
    }
    fn model(&self) -> String {
        (**self).model()
    }
    fn physical(
        &self,
        device: Device,
        logical_qubits: u64,
        logical_operations: f64,
        target_failure: f64,
    ) -> Physical {
        (**self).physical(device, logical_qubits, logical_operations, target_failure)
    }
    fn validate(&self) -> std::result::Result<(), &'static str> {
        (**self).validate()
    }
    fn below_threshold(&self, device: Device) -> bool {
        (**self).below_threshold(device)
    }
    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64> {
        (**self).tile_cycle_error(device, distance)
    }
    fn tile_qubits(&self, distance: u32) -> Option<u64> {
        (**self).tile_qubits(distance)
    }
    fn cycles_per_step(&self, distance: u32) -> f64 {
        (**self).cycles_per_step(distance)
    }
    fn admissible_distance(&self, distance: u32) -> bool {
        (**self).admissible_distance(distance)
    }
    fn relations(&self) -> Relations {
        (**self).relations()
    }
    fn as_surface_code(&self) -> Option<SurfaceCode> {
        (**self).as_surface_code()
    }
    fn logical_operations(&self) -> std::result::Result<(), &'static str> {
        (**self).logical_operations()
    }
    fn lattice_surgery(&self) -> std::result::Result<surgery::SurgeryRules, &'static str> {
        (**self).lattice_surgery()
    }
}

/// Which code a job costs under: the selector a job field names.
///
/// The serialized names are the stable spelling a future `resource.qec_scheme`
/// field takes; omission means [`QecSchemeId::SurfaceCode`], the scheme every
/// estimate has always used. Each bivariate bicycle variant is one row of
/// Bravyi *et al.* (2024), Table 1, with the fitted constants of their
/// Table 4 (see [`bivariate_bicycle`]). A selector carries no constants of its
/// own: [`QecSchemeId::scheme`] builds the scheme with its documented defaults.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum QecSchemeId {
    /// [`SurfaceCode::default`]: Litinski's Eq. (10) constants.
    #[default]
    #[serde(rename = "surface_code")]
    SurfaceCode,
    /// The `[[72,12,6]]` bivariate bicycle code.
    #[serde(rename = "bb_72_12_6")]
    Bb72,
    /// The `[[90,8,10]]` bivariate bicycle code.
    #[serde(rename = "bb_90_8_10")]
    Bb90,
    /// The `[[108,8,10]]` bivariate bicycle code.
    #[serde(rename = "bb_108_8_10")]
    Bb108,
    /// The `[[144,12,12]]` "gross" code.
    #[serde(rename = "bb_144_12_12")]
    Gross,
    /// The `[[288,12,18]]` bivariate bicycle code.
    #[serde(rename = "bb_288_12_18")]
    Bb288,
}

impl QecSchemeId {
    /// Every selector, in declaration order.
    pub const ALL: [Self; 6] = [
        Self::SurfaceCode,
        Self::Bb72,
        Self::Bb90,
        Self::Bb108,
        Self::Gross,
        Self::Bb288,
    ];

    /// The scheme this selector names, with its documented defaults.
    #[must_use]
    pub fn scheme(self) -> Scheme {
        use bivariate_bicycle::{BB_72, BB_90, BB_108, BB_288, BivariateBicycle, GROSS};
        match self {
            Self::SurfaceCode => Scheme::SurfaceCode(SurfaceCode::default()),
            Self::Bb72 => Scheme::BivariateBicycle(BivariateBicycle { code: BB_72 }),
            Self::Bb90 => Scheme::BivariateBicycle(BivariateBicycle { code: BB_90 }),
            Self::Bb108 => Scheme::BivariateBicycle(BivariateBicycle { code: BB_108 }),
            Self::Gross => Scheme::BivariateBicycle(BivariateBicycle { code: GROSS }),
            Self::Bb288 => Scheme::BivariateBicycle(BivariateBicycle { code: BB_288 }),
        }
    }
}

/// A scheme chosen at run time, as a value.
///
/// `Copy` and comparable, so the owned factory requests and controls built
/// from it are too, which a `&dyn QecScheme` cannot give. Every method
/// dispatches to the variant's own implementation and adds nothing, so a
/// `Scheme::SurfaceCode(code)` costs bit for bit what `code` costs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scheme {
    /// The surface code, with whatever constants it carries.
    SurfaceCode(SurfaceCode),
    /// One bivariate bicycle code, costed as a memory.
    BivariateBicycle(bivariate_bicycle::BivariateBicycle),
}

impl Default for Scheme {
    fn default() -> Self {
        Self::SurfaceCode(SurfaceCode::default())
    }
}

impl Scheme {
    fn get(&self) -> &dyn QecScheme {
        match self {
            Self::SurfaceCode(code) => code,
            Self::BivariateBicycle(code) => code,
        }
    }
}

impl QecScheme for Scheme {
    fn name(&self) -> &'static str {
        self.get().name()
    }
    fn model(&self) -> String {
        self.get().model()
    }
    fn physical(
        &self,
        device: Device,
        logical_qubits: u64,
        logical_operations: f64,
        target_failure: f64,
    ) -> Physical {
        self.get()
            .physical(device, logical_qubits, logical_operations, target_failure)
    }
    fn validate(&self) -> std::result::Result<(), &'static str> {
        self.get().validate()
    }
    fn below_threshold(&self, device: Device) -> bool {
        self.get().below_threshold(device)
    }
    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64> {
        self.get().tile_cycle_error(device, distance)
    }
    fn tile_qubits(&self, distance: u32) -> Option<u64> {
        self.get().tile_qubits(distance)
    }
    fn cycles_per_step(&self, distance: u32) -> f64 {
        self.get().cycles_per_step(distance)
    }
    fn admissible_distance(&self, distance: u32) -> bool {
        self.get().admissible_distance(distance)
    }
    fn relations(&self) -> Relations {
        self.get().relations()
    }
    fn as_surface_code(&self) -> Option<SurfaceCode> {
        self.get().as_surface_code()
    }
    fn logical_operations(&self) -> std::result::Result<(), &'static str> {
        self.get().logical_operations()
    }
    fn lattice_surgery(&self) -> std::result::Result<surgery::SurgeryRules, &'static str> {
        self.get().lattice_surgery()
    }
}

/// The surface code, with the standard threshold-scaling relations.
///
/// # Both constants are fields, and that is the point
///
/// The block-encoding costs in [`crate::encoding`] carry a dozen constants
/// each, and every one was transcribed from its source with the source named
/// beside it, because a constant recalled and buried in code is one nobody can
/// check. The scaling law below has the same character in miniature: `0.1` and
/// `10⁻²` are the conventionally quoted numbers, and quoting them from memory
/// inside a function body would be the same failure at smaller scale.
///
/// So they are fields with documented defaults rather than literals. A caller
/// who has the paper open can set both; a caller who does not can at least read
/// what was assumed, because [`QecScheme::model`] prints them. That is the
/// difference between an assumption and a hidden one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceCode {
    /// Threshold error rate. Below this, increasing the distance helps; above
    /// it, it makes matters worse, which is why [`SurfaceCode::physical`]
    /// refuses to pick a distance for a device that is over threshold.
    pub threshold: f64,
    /// Prefactor of the logical error rate, the `0.1` in
    /// `p_L ≈ 0.1·(p/p_th)^((d+1)/2)`.
    ///
    /// A fitted number, not a derived one, and the least certain thing in this
    /// struct. It moves the required distance by only a few, since it competes
    /// against an exponential, but it is stated because a number recalled and
    /// hidden is worse than one recalled and shown.
    pub prefactor: f64,
}

impl Default for SurfaceCode {
    fn default() -> Self {
        Self {
            threshold: 1e-2,
            prefactor: 0.1,
        }
    }
}

impl SurfaceCode {
    /// The smallest admissible distance at which `tiles` tiles held through
    /// `operations` logical steps fail with probability at most `target`, or
    /// `None` when no distance below the sentinel does.
    ///
    /// The failure is Litinski's (2019) composition in Eqs. (11)–(12): every
    /// tile accrues [`QecScheme::tile_cycle_error`] in every one of the
    /// [`QecScheme::cycles_per_step`] code cycles of every step, union-bounded,
    /// so `tiles · (steps · d) · p_L(d)` — the same product, in the same
    /// order, as the serial factory search. Nothing of the law is restated
    /// here: the error, the step length and the distance rule are the scheme's
    /// own per-tile methods, so this count and the factory scenarios cannot
    /// describe different codes under one name.
    ///
    /// The `d` cycles per step make the requirement transcendental in `d`, so
    /// it is searched rather than inverted. On the odd distances from 3 the
    /// failure `C·d·r^((d+1)/2)`, `r = p/p_th < 1`, is log-concave with one
    /// maximum. So either it is already within the target at `d = 3`, which is
    /// then the smallest distance, or it exceeds the target at 3 and, being
    /// unimodal, falls within it on exactly one final interval — and the
    /// predicate is monotone there, which a bisection over the odd distances
    /// up to `UNACHIEVABLE − 2` resolves in about 32 evaluations however close
    /// to threshold the device sits.
    fn smallest_distance(
        &self,
        device: Device,
        tiles: u64,
        operations: f64,
        target: f64,
    ) -> Option<u32> {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a tile count enters a failure probability, not a count"
        )]
        let tiles = tiles as f64;
        let meets = |distance: u32| {
            let Some(per_cycle) = self.tile_cycle_error(device, distance) else {
                return false;
            };
            // An error that underflowed to zero meets any target, even where
            // an overflowed exposure would make the product NaN.
            let failure = tiles * (operations * self.cycles_per_step(distance)) * per_cycle;
            per_cycle == 0.0 || failure <= target
        };
        // Odd distances as 2k + 3, k in 0..=last; the largest is one odd
        // integer below the sentinel, so a distance and "unachievable" stay
        // distinct.
        let odd = |k: u32| 2 * k + 3;
        if meets(3) {
            return Some(3);
        }
        let last = (UNACHIEVABLE - 2 - 3) / 2;
        if !meets(odd(last)) {
            return None;
        }
        // Invariant: odd(low) fails, odd(high) meets.
        let (mut low, mut high) = (0_u32, last);
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if meets(odd(mid)) {
                high = mid;
            } else {
                low = mid;
            }
        }
        Some(odd(high))
    }
}

impl QecScheme for SurfaceCode {
    fn name(&self) -> &'static str {
        "surface-code"
    }

    fn model(&self) -> String {
        format!(
            "surface code: per-tile, per-code-cycle logical error p_L ≈ \
             {}·(p/p_th)^((d+1)/2) with p_th = {:.0e} (Litinski 2019, Eq. (10)); \
             2d² physical qubits per logical-qubit tile; d syndrome cycles per \
             logical operation. Distance is the smallest odd d at which tiles × \
             operations × d × p_L stays within the target, a union bound over \
             every tile and code cycle. Only the logical-qubit tiles are counted: \
             routing space is not. Both constants are the conventionally quoted \
             ones and are fields, not literals — set them to match whichever \
             source you are costing against. \
             Magic-state factories are NOT included: that is a \
             distillation-strategy question this scheme does not model, and it \
             usually dominates the physical footprint, so this is an \
             underestimate.",
            self.prefactor, self.threshold
        )
    }

    fn physical(
        &self,
        device: Device,
        logical_qubits: u64,
        logical_operations: f64,
        target_failure: f64,
    ) -> Physical {
        // Above threshold no distance helps: the relation would return a
        // *smaller* distance for a worse device, reporting an impossible
        // machine as a cheap one. See [`UNACHIEVABLE`].
        if !self.below_threshold(device) {
            return unachievable(self.model());
        }
        let Some(distance) = self.smallest_distance(
            device,
            logical_qubits,
            logical_operations.max(1.0),
            target_failure,
        ) else {
            return unachievable(self.model());
        };
        // A distance under the `u32` ceiling can still need more qubits per
        // tile than a `u64` counts (2d² passes it near d = 3.04e9). That is
        // the same unbuildable machine, so it gets the same sentinel rather
        // than a wrapped count beside a finite distance.
        let Some(tile) = self.tile_qubits(distance) else {
            return unachievable(self.model());
        };
        Physical {
            distance,
            data_qubits: logical_qubits.saturating_mul(tile),
            seconds: logical_operations * self.cycles_per_step(distance) * device.cycle_seconds,
            model: self.model(),
        }
    }

    fn validate(&self) -> std::result::Result<(), &'static str> {
        if !self.threshold.is_finite()
            || self.threshold <= 0.0
            || self.threshold > 1.0
            || !self.prefactor.is_finite()
            || self.prefactor <= 0.0
            || self.prefactor > 1.0
        {
            return Err("threshold and prefactor must be finite in (0, 1]");
        }
        Ok(())
    }

    fn below_threshold(&self, device: Device) -> bool {
        device.error_rate < self.threshold
    }

    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64> {
        if !self.below_threshold(device) || !self.admissible_distance(distance) {
            return None;
        }
        // Litinski (2019), Eq. (10), per tile per code cycle. The expression
        // and its evaluation order are a bitwise contract: every factory
        // result that predates this method was computed by exactly this line,
        // inlined at each call site.
        Some(
            self.prefactor
                * (device.error_rate / self.threshold).powf(f64::from(distance + 1) / 2.0),
        )
    }

    fn tile_qubits(&self, distance: u32) -> Option<u64> {
        let d = u64::from(distance);
        // d² data qubits and, to within one, as many measurement qubits.
        d.checked_mul(d)?.checked_mul(2)
    }

    fn cycles_per_step(&self, distance: u32) -> f64 {
        // One logical step is d rounds of syndrome extraction.
        f64::from(distance)
    }

    fn admissible_distance(&self, distance: u32) -> bool {
        // Odd, because an even distance corrects no more errors than the odd
        // one below it and costs more qubits; at least 3, the smallest
        // distance that corrects an error; and never the sentinel, which is
        // odd but is not a distance.
        distance >= 3 && !distance.is_multiple_of(2) && distance != UNACHIEVABLE
    }

    fn relations(&self) -> Relations {
        Relations {
            tile_cycle_error: format!("p_L={}*(p/{})^((d+1)/2)", self.prefactor, self.threshold),
            source: "Eq. (10)",
            tile_qubits: "2d^2",
            step: "d-cycle",
            distances: "odd",
        }
    }

    fn as_surface_code(&self) -> Option<SurfaceCode> {
        Some(*self)
    }

    fn lattice_surgery(&self) -> std::result::Result<surgery::SurgeryRules, &'static str> {
        Ok(surgery::LITINSKI)
    }
}

/// The "no such machine" answer, shared by every route that reaches it.
fn unachievable(model: String) -> Physical {
    Physical {
        distance: UNACHIEVABLE,
        data_qubits: u64::MAX,
        seconds: f64::INFINITY,
        model,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chosen distance actually meets the error target it was chosen for.
    ///
    /// Checked by substituting back into the relation rather than by asserting a
    /// number, so the test does not restate the formula's arithmetic — it checks
    /// the property the formula was solved for.
    #[test]
    #[allow(
        clippy::manual_midpoint,
        reason = "(d ± 1) / 2 is the exponent as the model line writes it; \
                  f64::midpoint(d, -1.0) would obscure the comparison"
    )]
    fn the_chosen_distance_meets_the_target() {
        let code = SurfaceCode::default();
        let device = Device::default();
        #[expect(clippy::cast_precision_loss, reason = "small qubit counts")]
        for (qubits, operations, target) in [
            (100_u64, 1e9, 0.01),
            (1_000, 1e12, 0.01),
            (10_000, 1e15, 0.001),
        ] {
            let out = code.physical(device, qubits, operations, target);
            // Every tile, every code cycle: qubits · operations · d · p_L(d).
            let failure = |d: f64| {
                qubits as f64
                    * operations
                    * d
                    * code.prefactor
                    * (device.error_rate / code.threshold).powf((d + 1.0) / 2.0)
            };
            let d = f64::from(out.distance);
            assert!(
                failure(d) <= target,
                "d = {} fails with {:.3e}, above the target {target:.3e}",
                out.distance,
                failure(d)
            );
            // ...and it is not needlessly large: two smaller would miss.
            assert!(
                failure(d - 2.0) > target || out.distance == 3,
                "d = {} is larger than necessary",
                out.distance
            );
            assert_eq!(out.distance % 2, 1, "surface-code distances are odd");
        }
    }

    /// Hand-worked distances, at p/p_th = 0.1 where `p_L(d) = 10^(−(d+3)/2)`.
    ///
    /// 100 qubits through 10⁹ operations at a 1% target need
    /// `10¹¹ · d · 10^(−(d+3)/2) ≤ 10⁻²`, i.e. `d · 10^(−(d+1)/2) ≤ 10⁻¹²`:
    /// 25 gives `2.5 × 10⁻¹²` and misses, 27 gives `2.7 × 10⁻¹³` and meets.
    /// One qubit through one operation at 10⁻²: `d · 10^(−(d+3)/2) ≤ 10⁻²`
    /// holds at 3 (`3 × 10⁻³`). The tile count and the `d` cycles both move
    /// the answer: at 10⁶ tiles the same operations need d = 35
    /// (`35 · 10⁻¹⁹ ≤ 10⁻¹⁷` at 35, `33 · 10⁻¹⁸` misses at 33).
    #[test]
    fn the_distance_charges_every_tile_and_every_cycle() {
        let code = SurfaceCode::default();
        let device = Device::default();
        assert_eq!(code.physical(device, 100, 1e9, 0.01).distance, 27);
        assert_eq!(code.physical(device, 1, 1.0, 0.01).distance, 3);
        assert_eq!(code.physical(device, 1_000_000, 1e9, 0.01).distance, 35);
        let out = code.physical(device, 100, 1e9, 0.01);
        assert_eq!(out.data_qubits, 100 * 2 * 27 * 27);
        assert!((out.seconds - 1e9 * 27.0 * 1e-6).abs() < 1e-6);
    }

    /// A harder target costs more, monotonically, in every dimension.
    #[test]
    fn a_harder_target_costs_more() {
        let code = SurfaceCode::default();
        let device = Device::default();
        let easy = code.physical(device, 100, 1e9, 1e-1);
        let hard = code.physical(device, 100, 1e9, 1e-6);
        assert!(hard.distance >= easy.distance);
        assert!(hard.data_qubits >= easy.data_qubits);
        assert!(hard.seconds >= easy.seconds);
    }

    /// A noisier device costs more, and above threshold nothing helps.
    ///
    /// The second half is the one worth asserting: the relation is only valid
    /// below threshold, and applied above it, it would return a *smaller*
    /// distance for a worse device — a physically impossible machine reported as
    /// a cheap one.
    #[test]
    fn above_threshold_no_distance_suffices() {
        let code = SurfaceCode::default();
        let clean = code.physical(
            Device {
                error_rate: 1e-4,
                cycle_seconds: 1e-6,
            },
            100,
            1e9,
            0.01,
        );
        let noisy = code.physical(
            Device {
                error_rate: 1e-3,
                cycle_seconds: 1e-6,
            },
            100,
            1e9,
            0.01,
        );
        assert!(
            noisy.distance > clean.distance,
            "a noisier device needs more distance"
        );

        let hopeless = code.physical(
            Device {
                error_rate: 2e-2, // above the 1e-2 threshold
                cycle_seconds: 1e-6,
            },
            100,
            1e9,
            0.01,
        );
        assert_eq!(hopeless.distance, UNACHIEVABLE);
        assert!(hopeless.seconds.is_infinite());
    }

    /// Just below threshold, the required distance explodes past any machine.
    ///
    /// This is the second route to [`UNACHIEVABLE`] and the less obvious one: the
    /// device *is* below threshold, so the relation applies and returns a finite
    /// answer — but `ln(ratio) → 0⁻` as the ratio approaches one, so the answer
    /// grows without bound. At one part in `10⁸` below threshold, for 100
    /// tiles through 10⁹ operations, it is about `10¹⁰`: no `u32` holds it and
    /// no fabricator will build it. Reported truncated, or wrapped, it would be
    /// a plausible-looking distance for a machine that cannot exist.
    ///
    /// The first draft of this test sat one digit further from threshold and
    /// got a real distance, under the ceiling. The boundary is sharp and the
    /// exponent is easy to misjudge, which is the reason to pin it.
    #[test]
    fn barely_below_threshold_is_also_unachievable() {
        let code = SurfaceCode::default();
        let out = code.physical(
            Device {
                // Below 1e-2, but by one part in a hundred million.
                error_rate: 9.999_999_9e-3,
                cycle_seconds: 1e-6,
            },
            100,
            1e9,
            0.01,
        );
        assert_eq!(out.distance, UNACHIEVABLE, "distance {}", out.distance);
        assert!(out.seconds.is_infinite());

        // ...while a device further below threshold still gets a real answer,
        // which is what makes the case above a boundary rather than a blanket
        // refusal.
        let ordinary = code.physical(Device::default(), 100, 1e9, 0.01);
        assert!(ordinary.distance < 100, "distance {}", ordinary.distance);
    }

    /// A distance that fits a `u32` but whose tile does not fit a `u64`.
    ///
    /// Between the two cases above sits a window the ceiling does not cover:
    /// about `3.5 × 10⁹` is under `u32::MAX − 2`, yet `2d²` is past `u64::MAX`
    /// from `3.04 × 10⁹` on. Computed unchecked it overflowed: a panic in a debug
    /// build, a wrapped tile count beside a finite distance and a finite runtime
    /// in release. It is the same unbuildable machine and reports the same
    /// sentinel.
    #[test]
    fn a_tile_past_u64_is_unachievable_not_wrapped() {
        let code = SurfaceCode::default();
        let device = Device {
            // 2.8 parts in a hundred million below threshold.
            error_rate: 9.999_999_72e-3,
            cycle_seconds: 1e-6,
        };
        // The window is real for this device: the distance search finds a
        // distance under the ceiling whose tile does not fit.
        let d = code
            .smallest_distance(device, 100, 1e9, 0.01)
            .expect("under the u32 ceiling");
        assert!(d > 3_040_000_000, "d = {d}");
        assert_eq!(code.tile_qubits(d), None);
        let out = code.physical(device, 100, 1e9, 0.01);
        assert_eq!(out.distance, UNACHIEVABLE, "distance {}", out.distance);
        assert_eq!(out.data_qubits, u64::MAX);
        assert!(out.seconds.is_infinite());
    }

    /// Both constants reach the answer, and both reach the model line.
    ///
    /// A "configurable" constant that the arithmetic ignores is worse than a
    /// hard-coded one: it invites a caller to set it and believe the result
    /// changed. So each is moved on its own and the distance is required to
    /// respond, and each is required to appear in the string an estimate carries.
    #[test]
    fn the_stated_constants_are_the_ones_used() {
        let device = Device::default();
        let base = SurfaceCode::default();

        // A worse prefactor means more distance. It competes against an
        // exponential, so the move is small — hence a factor of 10^4, not 2.
        let worse = SurfaceCode {
            prefactor: 1e3,
            ..base
        };
        assert!(
            worse.physical(device, 100, 1e9, 0.01).distance
                > base.physical(device, 100, 1e9, 0.01).distance,
            "the prefactor must reach the arithmetic, not just the model line"
        );

        // A higher threshold means a better code: the same device sits further
        // below it, so fewer rounds of distance are needed.
        let better = SurfaceCode {
            threshold: 1e-1,
            ..base
        };
        assert!(
            better.physical(device, 100, 1e9, 0.01).distance
                < base.physical(device, 100, 1e9, 0.01).distance,
            "the threshold must reach the arithmetic"
        );

        let model = SurfaceCode {
            threshold: 5e-3,
            prefactor: 0.25,
        }
        .model();
        assert!(
            model.contains("0.25"),
            "the prefactor in use must be stated: {model}"
        );
        assert!(
            model.contains("5e-3"),
            "the threshold in use must be stated: {model}"
        );
    }

    /// The piecewise law the factory scenarios read is the law `physical` inverts.
    ///
    /// `physical` bisects for its distance and the factory scenarios search
    /// distance by distance, through different code paths. If the two
    /// ever described different codes, a job's data-only row and its factory
    /// row would be costed under different laws with the same name on both.
    /// So the distance `physical` chooses is substituted into the piecewise
    /// methods, against values worked by hand rather than against `physical`.
    #[test]
    fn the_piecewise_law_is_the_one_physical_inverts() {
        let code = SurfaceCode::default();
        let device = Device::default();
        // p/p_th = 0.1, so the error is 0.1·0.1^((d+1)/2): 1e-3, 1e-4, 1e-5.
        for (distance, expected) in [(3_u32, 1e-3), (5, 1e-4), (7, 1e-5)] {
            let got = code.tile_cycle_error(device, distance).expect("below");
            assert!(
                (got - expected).abs() <= 1e-13 * expected,
                "d = {distance}: {got:e} against {expected:e}"
            );
        }
        // 2d²: 18, 50, and the ceiling of the factory search.
        assert_eq!(code.tile_qubits(3), Some(18));
        assert_eq!(code.tile_qubits(5), Some(50));
        assert_eq!(code.tile_qubits(255), Some(130_050));
        // 2·(2³²−1)² is just under 2⁶⁵: it does not fit, and says so.
        assert_eq!(code.tile_qubits(u32::MAX), None);
        // d cycles per step, so `physical`'s seconds are operations × this.
        assert_eq!(code.cycles_per_step(7).to_bits(), 7_f64.to_bits());

        // 100 tiles through 1e9 steps of d cycles each at a 1% target: the
        // chosen distance meets it through the piecewise methods, and the odd
        // distance below does not.
        let out = code.physical(device, 100, 1e9, 0.01);
        let failure = |d: u32| {
            100.0 * 1e9 * code.cycles_per_step(d) * code.tile_cycle_error(device, d).expect("below")
        };
        assert!(failure(out.distance) <= 0.01, "d = {}", out.distance);
        assert!(failure(out.distance - 2) > 0.01, "d = {}", out.distance);
        assert_eq!(
            out.data_qubits,
            100 * code.tile_qubits(out.distance).expect("fits")
        );
        assert!(code.admissible_distance(out.distance));
    }

    /// The distance rule and the threshold comparison, at their boundaries.
    #[test]
    fn inadmissible_distances_and_hopeless_devices_have_no_error_rate() {
        let code = SurfaceCode::default();
        let device = Device::default();
        for distance in [0, 1, 2, 4, 254, UNACHIEVABLE] {
            assert!(!code.admissible_distance(distance), "d = {distance}");
            assert_eq!(code.tile_cycle_error(device, distance), None);
        }
        for distance in [3, 5, 255, UNACHIEVABLE - 2] {
            assert!(code.admissible_distance(distance), "d = {distance}");
        }
        // At threshold exactly, distance stops helping: the comparison is
        // strict, as it is in `physical`.
        let at = Device {
            error_rate: code.threshold,
            ..device
        };
        assert!(!code.below_threshold(at));
        assert_eq!(code.tile_cycle_error(at, 3), None);
        assert!(code.below_threshold(device));
    }

    /// The words a factory line prints carry the constants in use.
    #[test]
    fn the_relations_state_the_constants_in_use() {
        let code = SurfaceCode {
            threshold: 5e-3,
            prefactor: 0.25,
        };
        let relations = code.relations();
        assert_eq!(relations.tile_cycle_error, "p_L=0.25*(p/0.005)^((d+1)/2)");
        assert_eq!(relations.tile_qubits, "2d^2");
        assert_eq!(code.as_surface_code(), Some(code));
        assert_eq!(code.validate(), Ok(()));
        for broken in [
            SurfaceCode {
                threshold: 0.0,
                ..code
            },
            SurfaceCode {
                threshold: f64::NAN,
                ..code
            },
            SurfaceCode {
                prefactor: 1.5,
                ..code
            },
        ] {
            assert!(broken.validate().is_err(), "{broken:?}");
        }
    }

    /// The scheme states what it does not model.
    ///
    /// Magic-state factories usually dominate the physical footprint of a
    /// chemistry algorithm, so an estimate omitting them is an underestimate,
    /// and one that did not *say* it omitted them would be a misleading one.
    #[test]
    fn the_model_declares_what_it_leaves_out() {
        let model = SurfaceCode::default().model();
        assert!(
            model.contains("Magic-state factories are NOT included"),
            "{model}"
        );
        assert!(
            model.contains("p_th"),
            "the threshold must be in the model line"
        );
    }
}
