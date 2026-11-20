//! `resource.qec_scheme` and `resource.factory_model`: which error-correcting
//! code and which magic-state source a `task.prop = "resource"` estimate is
//! costed under.
//!
//! Both select from the run-time choices of `qemicore_resource`:
//! [`QecSchemeId`] builds a [`Scheme`], and [`FactoryModelId`] names the
//! factory model. The job's names are mirrored in
//! `qemicore_common::schema::costing` (that crate sits below this one) and
//! mapped here exhaustively; a test holds the two spellings equal.
//!
//! # What each choice does
//!
//! - **`qec_scheme`** is the code the logical counts are costed under. The
//!   default, `surface_code`, is `SurfaceCode::default()`, which every
//!   estimate has always used, so a job without the member — or spelling
//!   it — is the job it was, bit for bit and run id for run id. The five
//!   bivariate bicycle codes of Bravyi *et al.* (2024) are costed by the
//!   library as memories only: they answer
//!   `QecScheme::logical_operations` with a refusal. Every resource estimate
//!   charges logical operations — the physical data-qubit count of the
//!   estimate and of every encoding, and the magic-state factory — so a job
//!   naming one is refused at the door, by name, with the library's reason
//!   and the way through ([`validate_request`]). A scheme that has logical
//!   operations but is not the default surface code (none is named today)
//!   costs every encoding row — distance, physical qubits, seconds and the
//!   serial 15-to-1 scenario — under itself ([`apply`]); it is refused only
//!   beside the 15-to-1-only factory controls and the force cost, which are
//!   costed under the surface code's constants.
//! - **`factory_model`** is the magic-state source of every encoding's
//!   `factory` scenario. The default, `fifteen_to_one`, is the serial 15-to-1
//!   scenario every estimate already reports. `cultivation` replaces it, on
//!   every encoding row, with `qemicore_resource::factory::cultivation::estimate`
//!   from the printed table of Gidney, Shutty and Jones (2024): the per-state
//!   error, the discard rate and the expected attempts for four `T` states
//!   per Toffoli at the default device, and no physical qubits or time (the
//!   paper plots those; the model line names them as refused). The
//!   15-to-1-only controls — `task.encoding.parallel_factory`,
//!   `factory_optimization` and `heterogeneous_optimization` — are refused
//!   beside it, by name.
//! - **`layout`** lays every encoding row out by lattice surgery
//!   (`qemicore_resource::qec::surgery`, Litinski 2019): `4 × Toffolis`
//!   sequential `T` gates on a compact, intermediate or fast data block
//!   beside `factories` 15-to-1 blocks, every tile charged in every code
//!   cycle. Reported under `resource.layout`, beside the rows' data-only
//!   figures, which it does not change.
//! - **`refine`** simulates the rotated surface-code memory the law stands
//!   for (`qemicore_resource::qec::simulated`) at the default device's
//!   error rate: one distance, compared with the law's `tile_cycle_error`
//!   (`compare_with`), or two, the law's threshold and prefactor fitted
//!   through both (`calibrate_with`), under the noise model and decoder
//!   named. Reported under `resource.refinement`; every other figure stays
//!   costed under the quoted law. Two distances that admit no fit are
//!   reported without one, the reason stated.
//!
//! # Identity
//!
//! A member that spells its default is dropped from the canonical document
//! ([`canonical`]), and an empty block with it, so `resource = {qec_scheme =
//! "surface_code"}` and no block are one run id. A member that changes the
//! answer stays in the identity.
//!
//! # What is not here
//!
//! - **No memory-only estimate.** A bivariate bicycle code's
//!   `cheapest_memory` (blocks and physical qubits to hold logical qubits
//!   for a number of cycles) is a library entry no job reaches yet.
//! - **No route but the molecular one.** The periodic, ECP, X2C,
//!   retained-interaction and fragmentation routes refuse the block by name,
//!   defaults spelled out included (their canonical documents would otherwise
//!   carry it into the run id); their estimates are the default code and
//!   factory.
//! - **No physical estimate under cultivation.** The encoding rows'
//!   `physical_qubits` and `seconds` stay the data-only surface-code figures;
//!   cultivation adds no footprint or time to them.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::costing::{
    CostingSpec, CultivationResources, DataBlockName, DecoderName, FactoryModelName, FittedLaw,
    LayoutInfo, LayoutRowInfo, LayoutSpec, QecSchemeName, RefineNoiseName, RefineSpec,
    RefinementInfo, RefinementRow,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{EncodingInfo, FactoryInfo, ResourceInfo};
use qemicore_common::{QError, Result};
use qemicore_resource::factory::{self, FactoryModelId, cultivation};
use qemicore_resource::qec::simulated::{self, Comparison, NoiseModel, Refinement};
use qemicore_resource::qec::surgery::{DataBlock, DistillationBlock, Layout};
use qemicore_resource::qec::{QecSchemeId, Scheme};
use qemicore_resource::{Device, QecScheme, SurfaceCode};

use crate::execute::DEFAULT_TARGET_FAILURE;

/// What a resource job is costed under, resolved. The default is the
/// surface code and the 15-to-1 scenario.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Costing {
    /// The code the logical counts are costed under.
    pub scheme: Scheme,
    /// The magic-state source of every encoding's factory scenario.
    pub factory: FactoryModelId,
    /// The lattice-surgery layout every encoding row is also laid out on,
    /// its defaults filled in.
    pub layout: Option<LayoutSpec>,
}

/// Default 15-to-1 blocks, storage tiles per block and connecting tiles of a
/// layout.
const LAYOUT_FACTORIES: u32 = 1;
const LAYOUT_STORAGE: u64 = 0;
const LAYOUT_EXTRA: u64 = 0;

/// A layout block with every default written in.
fn filled(layout: LayoutSpec) -> LayoutSpec {
    LayoutSpec {
        block: layout.block,
        factories: Some(layout.factories.unwrap_or(LAYOUT_FACTORIES)),
        storage_per_factory: Some(layout.storage_per_factory.unwrap_or(LAYOUT_STORAGE)),
        extra_tiles: Some(layout.extra_tiles.unwrap_or(LAYOUT_EXTRA)),
    }
}

/// The library's data block a job's name stands for.
const fn data_block(name: DataBlockName) -> DataBlock {
    match name {
        DataBlockName::Compact => DataBlock::Compact,
        DataBlockName::Intermediate => DataBlock::Intermediate,
        DataBlockName::Fast => DataBlock::Fast,
    }
}

/// The library selector a job's scheme name stands for.
pub(crate) const fn scheme_id(name: QecSchemeName) -> QecSchemeId {
    match name {
        QecSchemeName::SurfaceCode => QecSchemeId::SurfaceCode,
        QecSchemeName::Bb72 => QecSchemeId::Bb72,
        QecSchemeName::Bb90 => QecSchemeId::Bb90,
        QecSchemeName::Bb108 => QecSchemeId::Bb108,
        QecSchemeName::Gross => QecSchemeId::Gross,
        QecSchemeName::Bb288 => QecSchemeId::Bb288,
    }
}

/// The library selector a job's factory-model name stands for.
pub(crate) const fn factory_id(name: FactoryModelName) -> FactoryModelId {
    match name {
        FactoryModelName::FifteenToOne => FactoryModelId::FifteenToOne,
        FactoryModelName::Cultivation => FactoryModelId::Cultivation,
    }
}

/// The block as given, its defaults left out; `None` when nothing is left.
fn effective(spec: &JobSpec) -> Option<CostingSpec> {
    let block = spec.resource.as_ref()?;
    let out = CostingSpec {
        qec_scheme: block
            .qec_scheme
            .filter(|name| scheme_id(*name) != QecSchemeId::default()),
        factory_model: block
            .factory_model
            .filter(|name| factory_id(*name) != FactoryModelId::default()),
        layout: block.layout.map(filled),
        refine: block.refine.as_ref().map(refine_filled),
    };
    (!out.is_empty()).then_some(out)
}

/// The block as the identity-bearing document carries it: only the members
/// that change the answer.
pub(crate) fn canonical(spec: &JobSpec) -> Option<CostingSpec> {
    effective(spec)
}

/// The costing a validated job resolves to; the default when it names none.
pub(crate) fn costing(spec: &JobSpec) -> Costing {
    let block = spec.resource.clone().unwrap_or_default();
    Costing {
        scheme: block
            .qec_scheme
            .map_or_else(Scheme::default, |name| scheme_id(name).scheme()),
        factory: block
            .factory_model
            .map_or_else(FactoryModelId::default, factory_id),
        layout: block.layout.map(filled),
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "resource".into(),
        message,
    }
}

/// The refusal of a code without logical operations on a resource estimate.
fn memory_only(name: QecSchemeName, scheme: &Scheme, reason: &str) -> QError {
    QError::Unsupported {
        what: format!(
            "resource.qec_scheme = \"{}\" ({}) on a resource estimate",
            name.as_str(),
            scheme.name()
        ),
        hint: Some(format!(
            "{reason}. Every resource estimate charges logical operations: the physical \
             data qubits of the estimate and of each encoding, and the magic-state factory. \
             Drop resource.qec_scheme to cost under the surface code (the default); a \
             bivariate bicycle code is costed by this build as a memory only \
             (qemicore_resource::qec::bivariate_bicycle), which no job reaches yet"
        )),
    }
}

/// Refuse a `resource` block on every job that cannot answer it.
///
/// # Errors
/// [`QError::InvalidInput`] on a job that is not `task.prop = "resource"`;
/// [`QError::Unsupported`] for a code without logical operations, for a
/// non-default choice on a route it is not wired for, and for
/// `factory_model = "cultivation"` beside a 15-to-1-only control.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.resource.is_none() {
        return Ok(());
    }
    if !spec.task.prop.eq_ignore_ascii_case("resource") {
        return Err(invalid(format!(
            "the resource block chooses the error-correcting code and the magic-state source \
             of a fault-tolerant estimate, task.prop = \"resource\"; task.prop is {:?}, which \
             reads neither. Drop the block",
            spec.task.prop
        )));
    }
    for (route, taken) in [
        ("a periodic cell", crate::periodic::requested(spec)),
        (
            "an effective core potential (ECP method or method.ecp)",
            crate::ecp::requested(spec),
        ),
        (
            "an X2C Hamiltonian or an explicit nuclear model",
            crate::x2c::requested(spec),
        ),
        (
            "a retained interaction (engine.interaction)",
            crate::interaction::requested(spec),
        ),
        (
            "a fragmentation block",
            crate::fragmentation::requested(spec),
        ),
    ] {
        if taken {
            return Err(QError::Unsupported {
                what: format!("the resource block with {route}"),
                hint: Some(
                    "resource.qec_scheme and resource.factory_model are wired on the \
                     molecular resource route only; this route's estimate is costed under \
                     the defaults. Drop the block, defaults spelled out included"
                        .into(),
                ),
            });
        }
    }
    let Some(block) = effective(spec) else {
        return Ok(());
    };
    if let Some(name) = block.qec_scheme {
        let scheme = scheme_id(name).scheme();
        scheme
            .logical_operations()
            .map_err(|reason| memory_only(name, &scheme, reason))?;
        if scheme.as_surface_code() != Some(SurfaceCode::default()) {
            refuse_beside_scheme(spec, name, &scheme)?;
        }
    }
    if let Some(layout) = block.layout {
        validate_layout(spec, &block, layout)?;
    }
    if let Some(refine) = block.refine.as_ref() {
        validate_refine(&block, refine)?;
    }
    if block.factory_model == Some(FactoryModelName::Cultivation) {
        let encoding = spec.task.encoding.as_ref();
        for (control, taken) in [
            (
                "task.encoding.parallel_factory",
                encoding.is_some_and(|e| e.parallel_factory.is_some()),
            ),
            (
                "task.encoding.factory_optimization",
                encoding.is_some_and(|e| e.factory_optimization.is_some()),
            ),
            (
                "task.encoding.heterogeneous_optimization",
                encoding.is_some_and(|e| e.heterogeneous_optimization.is_some()),
            ),
        ] {
            if taken {
                return Err(QError::Unsupported {
                    what: format!("{control} with resource.factory_model = \"cultivation\""),
                    hint: Some(format!(
                        "{control} costs 15-to-1 distillation factories, and magic-state \
                         cultivation reports no physical qubits or time to schedule; drop \
                         one of the two"
                    )),
                });
            }
        }
    }
    Ok(())
}

/// A scheme other than the default surface code beside what still reads the
/// default's constants: the encoding rows and their serial 15-to-1 scenario
/// are re-costed under the scheme ([`apply`]); the 15-to-1-only controls and
/// the force cost are not.
fn refuse_beside_scheme(spec: &JobSpec, name: QecSchemeName, scheme: &Scheme) -> Result<()> {
    let encoding = spec.task.encoding.as_ref();
    for (control, taken) in [
        (
            "task.encoding.parallel_factory",
            encoding.is_some_and(|e| e.parallel_factory.is_some()),
        ),
        (
            "task.encoding.factory_optimization",
            encoding.is_some_and(|e| e.factory_optimization.is_some()),
        ),
        (
            "task.encoding.heterogeneous_optimization",
            encoding.is_some_and(|e| e.heterogeneous_optimization.is_some()),
        ),
        ("task.force_cost", crate::force_cost::requested(spec)),
    ] {
        if taken {
            return Err(QError::Unsupported {
                what: format!(
                    "resource.qec_scheme = \"{}\" ({}) with {control}",
                    name.as_str(),
                    scheme.name()
                ),
                hint: Some(format!(
                    "{control} is costed under the default surface code's constants; drop one \
                     of the two"
                )),
            });
        }
    }
    Ok(())
}

/// Refuse a layout no estimate can be laid out on.
fn validate_layout(spec: &JobSpec, block: &CostingSpec, layout: LayoutSpec) -> Result<()> {
    if layout.factories == Some(0) {
        return Err(QError::InvalidInput {
            field: "resource.layout.factories".into(),
            message: "at least one 15-to-1 distillation block; drop the member for one".into(),
        });
    }
    if block.factory_model == Some(FactoryModelName::Cultivation) {
        return Err(QError::Unsupported {
            what: "resource.layout with resource.factory_model = \"cultivation\"".into(),
            hint: Some(
                "the layout's distillation blocks are Litinski's 15-to-1 blocks, and \
                 cultivation reports no tiles or time to lay out; drop one of the two"
                    .into(),
            ),
        });
    }
    let scheme = block
        .qec_scheme
        .map_or_else(Scheme::default, |name| scheme_id(name).scheme());
    if let Err(reason) = scheme.lattice_surgery() {
        return Err(QError::Unsupported {
            what: format!("resource.layout under {}", scheme.name()),
            hint: Some(format!(
                "{reason}; drop resource.layout or resource.qec_scheme"
            )),
        });
    }
    if spec.engine.cholesky_threshold.is_none() {
        return Err(QError::Unsupported {
            what: "resource.layout without engine.cholesky_threshold".into(),
            hint: Some(
                "the layout lays out each encoding row's T gates (four per Toffoli), and \
                 encoding rows are costed over a Cholesky factorization only; set \
                 engine.cholesky_threshold (for example 1e-6)"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// Shots per basis of a refinement that names none.
pub(crate) const REFINE_SHOTS: u64 = 20_000;
/// The largest distance a refinement simulates: `d` rounds of a distance-`d`
/// memory in both bases, per shot.
pub(crate) const REFINE_MAX_DISTANCE: u32 = 11;
/// The most shots per basis a refinement takes.
pub(crate) const REFINE_MAX_SHOTS: u64 = 1_000_000;

/// A refinement with every default written in.
fn refine_filled(refine: &RefineSpec) -> RefineSpec {
    RefineSpec {
        noise: Some(refine.noise.unwrap_or(RefineNoiseName::Uniform)),
        decoder: Some(refine.decoder.unwrap_or(DecoderName::UnionFind)),
        distances: refine.distances.clone(),
        shots: Some(refine.shots.unwrap_or(REFINE_SHOTS)),
        seed: Some(refine.seed.unwrap_or(0)),
    }
}

/// Refuse a refinement no simulation answers.
fn validate_refine(block: &CostingSpec, refine: &RefineSpec) -> Result<()> {
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: format!("resource.refine.{field}"),
        message,
    };
    let distances = &refine.distances;
    let odd = |d: &u32| *d >= 3 && d % 2 == 1 && *d <= REFINE_MAX_DISTANCE;
    if !(1..=2).contains(&distances.len())
        || !distances.iter().all(odd)
        || distances.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid(
            "distances",
            format!(
                "one odd distance from 3 to {REFINE_MAX_DISTANCE} (compared with the law), or \
                 two ascending (the law fitted to both); got {distances:?}"
            ),
        ));
    }
    if refine.shots.is_some_and(|n| n == 0 || n > REFINE_MAX_SHOTS) {
        return Err(invalid(
            "shots",
            format!("from 1 to {REFINE_MAX_SHOTS} shots per basis"),
        ));
    }
    let scheme = block
        .qec_scheme
        .map_or_else(Scheme::default, |name| scheme_id(name).scheme());
    if scheme.as_surface_code().is_none() {
        return Err(QError::Unsupported {
            what: format!("resource.refine under {}", scheme.name()),
            hint: Some(
                "the simulated memory is the rotated surface code; drop resource.refine or \
                 resource.qec_scheme"
                    .into(),
            ),
        });
    }
    Ok(())
}

fn row(comparison: &Comparison) -> RefinementRow {
    RefinementRow {
        distance: comparison.distance,
        rounds: comparison.rounds,
        per_round: comparison.simulated,
        interval: [comparison.interval.0, comparison.interval.1],
        tile_cycle_error: comparison.law,
        ratio: comparison.ratio,
        failures: [comparison.z.failures as u64, comparison.x.failures as u64],
    }
}

/// Simulate the surface-code memory `resource.refine` asks for at the
/// default device, and report it under `resource.refinement`; a no-op
/// without the member. Two distances whose simulation admits no fit (no
/// failure seen, or no improvement with distance) are reported without one,
/// the reason in the model line.
///
/// # Errors
/// As `qemicore_resource::qec::simulated::compare_with`, and cancellation.
pub(crate) fn refine(ctx: &Ctx, spec: &JobSpec, resource: &mut ResourceInfo) -> Result<()> {
    let Some(refine) = spec.resource.as_ref().and_then(|b| b.refine.as_ref()) else {
        return Ok(());
    };
    let refine = refine_filled(refine);
    let scheme = costing(spec).scheme;
    let code = scheme.as_surface_code().ok_or_else(|| QError::Internal {
        location: "resource_scheme::refine".into(),
        message: "a refinement under a scheme validate_request refuses".into(),
    })?;
    let noise = refine.noise.unwrap_or(RefineNoiseName::Uniform);
    let decoder = refine.decoder.unwrap_or(DecoderName::UnionFind);
    let shots = refine.shots.unwrap_or(REFINE_SHOTS);
    let seed = refine.seed.unwrap_or(0);
    let setting = Refinement {
        noise: match noise {
            RefineNoiseName::Uniform => NoiseModel::Uniform,
            RefineNoiseName::Sd6 => NoiseModel::Sd6,
            RefineNoiseName::Si1000 => NoiseModel::Si1000,
        },
        decoding: match decoder {
            DecoderName::UnionFind => qemicore_sim::memory::Decoding::Unweighted,
            DecoderName::Weighted => qemicore_sim::memory::Decoding::Weighted,
            DecoderName::Matching => qemicore_sim::memory::Decoding::Matching,
        },
        shots: usize::try_from(shots).unwrap_or(usize::MAX),
        seed,
    };
    let device = Device::default();
    let (rows, fitted, note) = match refine.distances[..] {
        [d] => {
            let c = simulated::compare_with(ctx, code, device, d, d, setting)?;
            (vec![row(&c)], None, c.model)
        }
        [d1, d2] => match simulated::calibrate_with(ctx, code, device, [d1, d2], setting) {
            Ok((law, [low, high])) => (
                vec![row(&low), row(&high)],
                Some(FittedLaw {
                    threshold: law.threshold,
                    prefactor: law.prefactor,
                }),
                format!(
                    "{}; fitted through d = {d1} and {d2} (calibrate_with; a calibration from \
                     two points, not a validation of the law's form)",
                    low.model
                ),
            ),
            Err(QError::Numeric { message, .. }) => {
                // The same two simulations calibrate_with ran, at its seeds.
                let low = simulated::compare_with(ctx, code, device, d1, d1, setting)?;
                let high = simulated::compare_with(
                    ctx,
                    code,
                    device,
                    d2,
                    d2,
                    Refinement {
                        seed: seed.wrapping_add(2),
                        ..setting
                    },
                )?;
                (
                    vec![row(&low), row(&high)],
                    None,
                    format!("{}; no law fitted: {message}", low.model),
                )
            }
            Err(other) => return Err(other),
        },
        _ => {
            return Err(QError::Internal {
                location: "resource_scheme::refine".into(),
                message: "distances validate_request refuses".into(),
            });
        }
    };
    resource.refinement = Some(RefinementInfo {
        noise: noise.as_str().into(),
        decoder: decoder.as_str().into(),
        error_rate: device.error_rate,
        shots,
        seed,
        distances: rows,
        fitted,
        model: note,
    });
    Ok(())
}

/// The factory scenario a row of `spec` carries for `qubits` logical qubits
/// and `toffolis` Toffolis: the serial 15-to-1 scenario by default, the
/// cultivation table's figures when the job names it.
///
/// # Errors
/// As `factory::estimate` and [`cultivated`].
pub(crate) fn expected_factory(
    ctx: &Ctx,
    spec: &JobSpec,
    qubits: u64,
    toffolis: u64,
) -> Result<FactoryInfo> {
    match costing(spec).factory {
        FactoryModelId::FifteenToOne => factory::estimate(
            ctx,
            SurfaceCode::default(),
            Device::default(),
            qubits,
            toffolis,
            factory::Settings::default(),
        ),
        FactoryModelId::Cultivation => cultivated(ctx, toffolis),
    }
}

/// Magic-state cultivation for the four `T` states of each of `toffolis`
/// Toffolis, at the default device and the 15-to-1 scenario's default
/// failure target.
///
/// # Errors
/// As `cultivation::estimate`: the default device's noise is a printed row,
/// so only cancellation reaches here in practice.
pub(crate) fn cultivated(ctx: &Ctx, toffolis: u64) -> Result<FactoryInfo> {
    let t_states = toffolis.saturating_mul(4);
    let settings = cultivation::Settings {
        target_failure: factory::Settings::default().target_failure,
        fault_distance: None,
    };
    let note = "T states = 4 per Toffoli (Jones 2013), the 15-to-1 scenario's own count; \
                device = qemicore_resource::Device::default(); target = the 15-to-1 \
                scenario's default modeled failure";
    Ok(
        match cultivation::estimate(ctx, Device::default(), t_states, settings)? {
            cultivation::Estimate::Estimated {
                resources: r,
                model,
            } => FactoryInfo::Cultivated {
                resources: CultivationResources {
                    noise: r.row.noise,
                    fault_distance: r.row.fault_distance,
                    final_distance: cultivation::FINAL_DISTANCE,
                    t_states: r.t_states,
                    t_state_error: r.t_state_error,
                    discard_rate: r.discard_rate,
                    attempts_per_state: r.attempts_per_state,
                    expected_attempts: r.expected_attempts,
                    magic_state_failure: r.magic_state_failure,
                    target_failure: r.target_failure,
                },
                model: format!("{model} {note}."),
            },
            cultivation::Estimate::Unavailable { reason, model } => FactoryInfo::Unavailable {
                reason,
                model: format!("{model} {note}."),
            },
        },
    )
}

/// Cost every encoding row under the job's scheme, replace its factory
/// scenario with the job's factory model, and lay the rows out when the job
/// asks; a no-op under the defaults.
///
/// Every row's physical figures are the data-only
/// `QecScheme::physical(device, logical_qubits, toffolis, target)`, which
/// the row builders evaluate under the default surface code. Under another
/// scheme each row is re-costed here with the same arguments, its model
/// line's default physical model replaced by the scheme's, and its serial
/// 15-to-1 scenario re-estimated under the scheme. Under the default
/// nothing is touched, so the rows are the builders' to the bit.
///
/// # Errors
/// As [`cultivated`], `factory::estimate` and `Layout::estimate`.
pub(crate) fn apply(ctx: &Ctx, costing: Costing, resource: &mut ResourceInfo) -> Result<()> {
    if costing.scheme != Scheme::default() {
        rescheme(
            ctx,
            &costing.scheme,
            costing.factory,
            &mut resource.encodings,
        )?;
    }
    if costing.factory == FactoryModelId::Cultivation {
        for row in &mut resource.encodings {
            row.factory = Some(cultivated(ctx, row.toffolis)?);
        }
    }
    if let Some(layout) = costing.layout {
        resource.layout = Some(lay_out(ctx, &costing.scheme, layout, resource)?);
    }
    Ok(())
}

/// Every encoding row's physical figures and 15-to-1 scenario under `scheme`.
#[expect(
    clippy::cast_precision_loss,
    reason = "the logical Toffoli count handed to the physical model, as the row builders do"
)]
fn rescheme(
    ctx: &Ctx,
    scheme: &Scheme,
    model: FactoryModelId,
    rows: &mut [EncodingInfo],
) -> Result<()> {
    let device = Device::default();
    for row in rows {
        ctx.check_cancelled()?;
        let toffolis = row.toffolis as f64;
        let legacy = SurfaceCode::default().physical(
            device,
            row.logical_qubits,
            toffolis,
            DEFAULT_TARGET_FAILURE,
        );
        let chosen = scheme.physical(device, row.logical_qubits, toffolis, DEFAULT_TARGET_FAILURE);
        row.code_distance = chosen.distance;
        row.physical_qubits = chosen.data_qubits;
        row.seconds = chosen.seconds;
        row.model = if row.model.contains(&legacy.model) {
            row.model.replacen(&legacy.model, &chosen.model, 1)
        } else {
            format!(
                "{}\nRe-costed under {}: {}",
                row.model,
                scheme.name(),
                chosen.model
            )
        };
        if model == FactoryModelId::FifteenToOne && row.factory.is_some() {
            row.factory = Some(factory::estimate(
                ctx,
                *scheme,
                device,
                row.logical_qubits,
                row.toffolis,
                factory::Settings::default(),
            )?);
        }
    }
    Ok(())
}

/// Every encoding row laid out on `layout`: `4 × Toffolis` sequential `T`
/// gates on the row's logical qubits, Litinski's 15-to-1 block at the
/// default injection error's exact acceptance, the default device and
/// failure target.
fn lay_out(
    ctx: &Ctx,
    scheme: &Scheme,
    layout: LayoutSpec,
    resource: &ResourceInfo,
) -> Result<LayoutInfo> {
    let layout = filled(layout);
    let factories = layout.factories.unwrap_or(LAYOUT_FACTORIES);
    let storage = layout.storage_per_factory.unwrap_or(LAYOUT_STORAGE);
    let extra = layout.extra_tiles.unwrap_or(LAYOUT_EXTRA);
    let acceptance =
        factory::fifteen_to_one(ctx, factory::Settings::default().injection_error)?.acceptance;
    let distillation = DistillationBlock::fifteen_to_one(acceptance);
    let mut rows = Vec::with_capacity(resource.encodings.len());
    for row in &resource.encodings {
        ctx.check_cancelled()?;
        let machine = Layout {
            block: data_block(layout.block),
            qubits: row.logical_qubits,
            distillation,
            factories,
            storage_per_factory: storage,
            extra_tiles: extra,
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "a T count far below 2^53 handed to the layout as the library takes it"
        )]
        let t_count = 4.0 * row.toffolis as f64;
        let estimate = machine
            .estimate(scheme, Device::default(), t_count, DEFAULT_TARGET_FAILURE)
            .map_err(|error| match error {
                QError::InvalidInput { field, message } => QError::InvalidInput {
                    field: format!("resource.layout ({field})"),
                    message,
                },
                other => other,
            })?;
        rows.push(LayoutRowInfo {
            encoding: row.encoding.clone(),
            logical_qubits: row.logical_qubits,
            t_count,
            data_tiles: estimate.data_tiles,
            routing_tiles: estimate.routing_tiles,
            distillation_tiles: estimate.distillation_tiles,
            tiles: estimate.tiles,
            steps_per_t: estimate.steps_per_t,
            steps: estimate.steps,
            code_distance: estimate.physical.distance,
            physical_qubits: estimate.physical.data_qubits,
            seconds: estimate.physical.seconds,
            model: format!(
                "{}. T count = 4 per Toffoli (Jones 2013); device = \
                 qemicore_resource::Device::default(); target failure {DEFAULT_TARGET_FAILURE}",
                estimate.model
            ),
        });
    }
    Ok(LayoutInfo {
        block: layout.block.as_str().into(),
        factories,
        storage_per_factory: storage,
        extra_tiles: extra,
        distillation: distillation.name.into(),
        acceptance,
        rows,
    })
}

/// What the capabilities document says of the block.
pub(crate) fn capabilities() -> serde_json::Value {
    let memory_only: Vec<&str> = QecSchemeName::ALL
        .into_iter()
        .filter(|name| scheme_id(*name).scheme().logical_operations().is_err())
        .map(QecSchemeName::as_str)
        .collect();
    serde_json::json!({
        "request": "the top-level resource block on task.prop = \"resource\" (molecular route)",
        "qec_scheme": {
            "names": QecSchemeName::ALL.map(QecSchemeName::as_str),
            "default": QecSchemeName::SurfaceCode.as_str(),
            "memory_only": memory_only,
            "memory_only_refusal": "every resource estimate charges logical operations, so a \
                                    code without them is refused by name with the library's \
                                    reason",
            "library": "qemicore_resource::qec::{QecSchemeId, Scheme, QecScheme::logical_operations}",
        },
        "factory_model": {
            "names": FactoryModelName::ALL.map(FactoryModelName::as_str),
            "default": FactoryModelName::FifteenToOne.as_str(),
            "cultivation": {
                "method": cultivation::METHOD,
                "reports": "resource.encodings[].factory with status \"cultivated\": the printed \
                            row's noise and fault distance, T states (4 per Toffoli), error \
                            per state, discard rate, expected attempts and modeled failure",
                "refused": cultivation::REFUSED,
                "not_with": ["task.encoding.parallel_factory",
                             "task.encoding.factory_optimization",
                             "task.encoding.heterogeneous_optimization"],
            },
        },
        "per_row_scheme": "every encoding row's code distance, physical qubits, seconds and serial 15-to-1 scenario are costed under the selected scheme; the default surface code leaves the rows as built, bit for bit",
        "layout": {
            "request": "resource.layout = {block = \"compact\" | \"intermediate\" | \"fast\", factories = 1, storage_per_factory = 0, extra_tiles = 0}",
            "blocks": DataBlockName::ALL.map(DataBlockName::as_str),
            "reports": "resource.layout: per encoding row, T = 4 per Toffoli laid out on the data block beside 15-to-1 blocks (11 tiles, 11 steps, exact acceptance at the default injection error): data, routing and distillation tiles, steps per T, code distance, physical qubits of every tile and seconds",
            "library": "qemicore_resource::qec::surgery::Layout::estimate (Litinski 2019)",
            "requires": "engine.cholesky_threshold (encoding rows)",
            "refused": ["resource.factory_model = \"cultivation\"", "a scheme without a lattice-surgery layout", "factories = 0"],
        },
        "refine": {
            "request": "resource.refine = {noise = \"uniform\" | \"sd6\" | \"si1000\", decoder = \"union_find\" | \"weighted\" | \"matching\", distances = [3] | [3, 5], shots = 20000, seed = 0}",
            "noises": RefineNoiseName::ALL.map(RefineNoiseName::as_str),
            "decoders": DecoderName::ALL.map(DecoderName::as_str),
            "reports": "resource.refinement: per distance, the simulated per-round logical error (either basis), its 95% Wilson interval, the law's tile_cycle_error and their ratio, failures per basis; with two distances the law's threshold and prefactor fitted through both",
            "library": "qemicore_resource::qec::simulated::{compare_with, calibrate_with} at qemicore_resource::Device::default()",
            "max_distance": REFINE_MAX_DISTANCE,
            "max_shots": REFINE_MAX_SHOTS,
            "default_shots": REFINE_SHOTS,
            "changes": "nothing else: the estimate stays costed under the quoted law",
            "refused": ["a scheme other than the surface code", "distances that are not one or two ascending odd values from 3", "shots outside 1..max_shots"],
        },
        "identity": "a member spelling its default is dropped from the canonical document; a layout and a refinement are written back with their defaults filled in",
        "routes_refused": ["periodic", "ecp", "x2c", "interaction", "fragmentation"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The job's spellings are the library selectors' serde names, every one,
    /// and no library selector is without a job name.
    #[test]
    fn the_job_names_are_the_library_spellings() {
        for name in QecSchemeName::ALL {
            assert_eq!(
                serde_json::to_value(name).unwrap(),
                serde_json::to_value(scheme_id(name)).unwrap()
            );
            assert_eq!(serde_json::to_value(name).unwrap(), name.as_str());
        }
        assert_eq!(QecSchemeName::ALL.len(), QecSchemeId::ALL.len());
        for (name, id) in QecSchemeName::ALL.into_iter().zip(QecSchemeId::ALL) {
            assert_eq!(scheme_id(name), id);
        }
        for name in FactoryModelName::ALL {
            assert_eq!(
                serde_json::to_value(name).unwrap(),
                serde_json::to_value(factory_id(name)).unwrap()
            );
            assert_eq!(serde_json::to_value(name).unwrap(), name.as_str());
        }
        assert_eq!(
            scheme_id(QecSchemeName::SurfaceCode),
            QecSchemeId::default()
        );
        assert_eq!(
            factory_id(FactoryModelName::FifteenToOne),
            FactoryModelId::default()
        );
    }

    fn row() -> EncodingInfo {
        use qemicore_resource::encoding::{
            BlockEncoding, EncodingLambda, Inputs, PrecisionSettings, SingleFactorization,
        };
        let bits = PrecisionSettings::default();
        let cost = SingleFactorization { rank: 4 }
            .cost(&Inputs {
                spin_orbitals: 8,
                lambda: 2.0,
                precision: 1e-3,
                coefficient_bits: bits.coefficient_bits,
            })
            .unwrap();
        let mut row = crate::execute::encoding_cost_info(
            &cost,
            EncodingLambda {
                one_body: 0.5,
                two_body: 1.5,
            },
            4,
            None,
            qemicore_common::schema::error_term::Budget::new(),
            bits,
        );
        row.factory = Some(
            factory::estimate(
                &Ctx::new(),
                SurfaceCode::default(),
                Device::default(),
                row.logical_qubits,
                row.toffolis,
                factory::Settings::default(),
            )
            .unwrap(),
        );
        row
    }

    /// A row costed under another surface code is that code's figures, its
    /// model line naming them; under the default it is untouched.
    #[test]
    fn rows_are_costed_under_the_selected_scheme() {
        let ctx = Ctx::new();
        let built = row();
        let mut same = vec![built.clone()];
        rescheme(
            &ctx,
            &Scheme::default(),
            FactoryModelId::FifteenToOne,
            &mut same,
        )
        .unwrap();
        assert_eq!(same[0], built, "the default re-costs to the bit");
        let code = SurfaceCode {
            threshold: 5e-3,
            prefactor: 0.1,
        };
        let scheme = Scheme::SurfaceCode(code);
        let mut rows = vec![built.clone()];
        rescheme(&ctx, &scheme, FactoryModelId::FifteenToOne, &mut rows).unwrap();
        #[allow(clippy::cast_precision_loss, reason = "a small count")]
        let expected = code.physical(
            Device::default(),
            built.logical_qubits,
            built.toffolis as f64,
            DEFAULT_TARGET_FAILURE,
        );
        let row = &rows[0];
        assert!(row.code_distance > built.code_distance, "a worse code");
        assert_eq!(
            (
                row.code_distance,
                row.physical_qubits,
                row.seconds.to_bits()
            ),
            (
                expected.distance,
                expected.data_qubits,
                expected.seconds.to_bits()
            )
        );
        assert!(row.model.contains(&expected.model));
        assert_ne!(row.factory, built.factory);
        assert_eq!(
            row.factory,
            Some(
                factory::estimate(
                    &ctx,
                    code,
                    Device::default(),
                    row.logical_qubits,
                    row.toffolis,
                    factory::Settings::default()
                )
                .unwrap()
            )
        );
    }

    /// The default costing is the surface code every estimate always used.
    #[test]
    fn the_default_costing_is_the_legacy_one() {
        let costing = Costing::default();
        assert_eq!(
            costing.scheme.as_surface_code(),
            Some(SurfaceCode::default())
        );
        assert_eq!(costing.factory, FactoryModelId::FifteenToOne);
    }

    fn h2_resource(refine: Option<serde_json::Value>) -> JobSpec {
        let mut value = serde_json::json!({
            "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
            "method": {"method": "RHF", "basis": "STO-3G"},
            "task": {"prop": "resource"},
        });
        if let Some(refine) = refine {
            value["resource"] = serde_json::json!({ "refine": refine });
        }
        JobSpec::from_json(&value.to_string()).expect("spec")
    }

    /// `resource.refine` simulates the memory beside the law and changes
    /// nothing else; absent, the job is the job it was. Tiny: d = 3, 4,000
    /// shots per basis.
    #[test]
    fn a_refinement_reports_the_simulated_memory_beside_the_law() {
        let ctx = Ctx::new();
        let plain = crate::execute(&ctx, &h2_resource(None)).expect("plain");
        let refine = serde_json::json!({"distances": [3], "shots": 4000, "seed": 7});
        let refined = crate::execute(&ctx, &h2_resource(Some(refine.clone()))).expect("refined");
        let block = refined.resource.as_ref().expect("resource");
        assert!(
            plain
                .resource
                .as_ref()
                .expect("resource")
                .refinement
                .is_none()
        );
        let info = block.refinement.as_ref().expect("refinement");
        assert_eq!(
            (info.noise.as_str(), info.decoder.as_str()),
            ("uniform", "union_find")
        );
        assert_eq!((info.shots, info.seed, info.distances.len()), (4000, 7, 1));
        let row = &info.distances[0];
        let law = SurfaceCode::default()
            .tile_cycle_error(Device::default(), 3)
            .expect("law");
        assert_eq!(row.tile_cycle_error.to_bits(), law.to_bits());
        assert!(row.interval[0] <= row.per_round && row.per_round <= row.interval[1]);
        assert!(info.fitted.is_none());
        // Nothing else moved.
        let mut stripped = block.clone();
        stripped.refinement = None;
        assert_eq!(&stripped, plain.resource.as_ref().unwrap());
        // The defaults are written into the identity.
        let canonical = canonical(&h2_resource(Some(refine))).expect("block");
        let written = canonical.refine.expect("refine");
        assert_eq!(written.noise, Some(RefineNoiseName::Uniform));
        assert_eq!(written.decoder, Some(DecoderName::UnionFind));
        assert_ne!(refined.run.id, plain.run.id);
    }

    #[test]
    fn a_refinement_no_simulation_answers_is_refused_by_name() {
        for (refine, field) in [
            (serde_json::json!({"distances": [4]}), "distances"),
            (serde_json::json!({"distances": [5, 3]}), "distances"),
            (serde_json::json!({"distances": [3, 5, 7]}), "distances"),
            (serde_json::json!({"distances": [3], "shots": 0}), "shots"),
        ] {
            let error = validate_request(&h2_resource(Some(refine))).expect_err(field);
            assert!(
                matches!(&error, QError::InvalidInput { field: f, .. } if f.ends_with(field)),
                "{error:?}"
            );
        }
    }
}
