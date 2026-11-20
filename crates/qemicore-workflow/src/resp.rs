//! Two-stage RESP request, result and cache contracts.
pub(crate) mod ensemble;
pub(crate) mod mapped;
pub(crate) mod owned;
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::{RespSpec, RespTopologySpec},
        result::{RespBlock, RespResult, RespStage, RespTopologyBlock},
    },
};
use qemicore_mol::{
    Molecule,
    topology::{Bond, DEFAULT_SEARCH_NODES, ORBIT_METHOD, Topology},
};
use qemicore_props::esp::resp::{self, Settings};
use qemicore_tensor::dense::Matrix;

const DENSITY: &str = "scf-spin-summed";

pub(crate) fn import(
    spec: &qemicore_common::schema::job::JobSpec,
) -> Result<Option<RespTopologySpec>> {
    let Some(request) = &spec.task.resp_import else {
        return Ok(None);
    };
    if spec.task.resp.is_some()
        || spec.task.resp_topology.is_some()
        || !spec
            .task
            .charges
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("resp-two-stage"))
    {
        return Err(qemicore_common::QError::InvalidInput {
            field: "task.resp_import".into(),
            message: "resp_import requires resp-two-stage and excludes resp and resp_topology"
                .into(),
        });
    }
    let format = match spec.mol.format.as_deref() {
        Some(name) => qemicore_mol::io::Format::from_name(name)?,
        None => qemicore_mol::io::Format::classify(&spec.mol.geom)?,
    };
    let imported = qemicore_mol::io::topology::parse(
        &spec.mol.geom,
        format,
        spec.mol.charge,
        spec.mol.mult,
        &request.formal_charges,
        &request.isotopes,
    )?;
    let input = RespTopologySpec {
        bonds: imported
            .topology
            .bonds()
            .iter()
            .map(|b| [b.atoms[0], b.atoms[1], usize::from(b.order)])
            .collect(),
        formal_charges: imported.topology.formal_charges().to_vec(),
        isotopes: imported.topology.isotopes().to_vec(),
        max_search_nodes: request.max_search_nodes,
    };
    canonical_topology(&input, &imported.molecule).map(Some)
}

fn settings(s: &RespSpec) -> Settings {
    Settings {
        stage_one_equivalences: s.stage_one_equivalences.clone(),
        stage_two_free: s.stage_two_free.clone(),
        stage_two_equivalences: s.stage_two_equivalences.clone(),
    }
}
fn spec(s: Settings) -> RespSpec {
    RespSpec {
        stage_one_equivalences: s.stage_one_equivalences,
        stage_two_free: s.stage_two_free,
        stage_two_equivalences: s.stage_two_equivalences,
    }
}
pub(crate) fn canonical(request: &RespSpec, mol: &Molecule) -> Result<RespSpec> {
    if request.stage_two_free.is_empty() {
        return Err(qemicore_common::QError::InvalidInput {
            field: "task.resp.stage_two_free".into(),
            message: "manual constraints require a nonempty free list; automatic topology handles a skipped second stage".into(),
        });
    }
    settings(request).canonical(mol).map(spec)
}

pub(crate) fn canonical_topology(
    request: &RespTopologySpec,
    mol: &Molecule,
) -> Result<RespTopologySpec> {
    let graph = graph(request, mol)?;
    let maximum = request.max_search_nodes.unwrap_or(DEFAULT_SEARCH_NODES);
    if !(1..=10_000_000).contains(&maximum) {
        return Err(invalid("max_search_nodes must be in 1..=10000000"));
    }
    Ok(RespTopologySpec {
        bonds: graph
            .bonds()
            .iter()
            .map(|b| [b.atoms[0], b.atoms[1], usize::from(b.order)])
            .collect(),
        formal_charges: graph.formal_charges().to_vec(),
        isotopes: graph.isotopes().to_vec(),
        max_search_nodes: Some(maximum),
    })
}
fn graph(request: &RespTopologySpec, mol: &Molecule) -> Result<Topology> {
    if mol.atoms.len() > qemicore_mol::topology::MAX_ATOMS || request.bonds.len() > 32_640 {
        return Err(invalid("topology exceeds the 256-atom dense graph domain"));
    }
    let bonds = request
        .bonds
        .iter()
        .map(|b| {
            Ok(Bond {
                atoms: [b[0], b[1]],
                order: u8::try_from(b[2])
                    .map_err(|_| invalid("bond order must be 1, 2, 3 or 4"))?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Topology::new(mol, &bonds, &request.formal_charges, &request.isotopes)
}

fn prepare(
    ctx: &Ctx,
    mol: &Molecule,
    manual: Option<&RespSpec>,
    topology: Option<&RespTopologySpec>,
) -> Result<(Settings, Option<RespTopologyBlock>)> {
    match (manual, topology) {
        (Some(request), None) => Ok((settings(&canonical(request, mol)?), None)),
        (None, Some(request)) => {
            let _workspace = qemicore_tensor::workspace::Reservation::new(
                ctx,
                (1 << 20) + 64 * (mol.atoms.len() as u64).pow(2),
            )?;
            let input = canonical_topology(request, mol)?;
            let assignment = resp::assign_topology(
                ctx,
                mol,
                &graph(&input, mol)?,
                input.max_search_nodes.unwrap_or(DEFAULT_SEARCH_NODES),
            )?;
            Ok((
                assignment.settings,
                Some(RespTopologyBlock {
                    input,
                    orbit_method: ORBIT_METHOD.into(),
                    orbits: assignment.orbits.classes,
                    search_nodes: assignment.orbits.search_nodes,
                }),
            ))
        }
        _ => Err(invalid(
            "supply exactly one of task.resp or task.resp_topology",
        )),
    }
}
pub(crate) fn requested(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    task: &qemicore_common::schema::job::TaskSpec,
) -> Option<RespResult> {
    (task.resp.is_some() || task.resp_topology.is_some()).then(|| {
        analyze(
            ctx,
            mol,
            basis,
            density,
            task.resp.as_ref(),
            task.resp_topology.as_ref(),
        )
    })
}

fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    manual: Option<&RespSpec>,
    topology: Option<&RespTopologySpec>,
) -> RespResult {
    let calculate = || {
        let (settings, topology) = prepare(ctx, mol, manual, topology)?;
        let fit = resp::fit_resp(ctx, mol, basis, density, &settings)?;
        Ok::<_, qemicore_common::QError>((fit, topology))
    };
    match calculate() {
        Ok((fit, topology)) => RespResult::Computed {
            data: Box::new(RespBlock {
                method: if topology.is_some() {
                    resp::TOPOLOGICAL_METHOD
                } else {
                    resp::METHOD
                }
                .into(),
                density: DENSITY.into(),
                settings: spec(fit.settings),
                points: fit.points,
                stage_one: stage(fit.stage_one, resp::STAGE_ONE_STRENGTH),
                stage_two: stage(fit.stage_two, resp::STAGE_TWO_STRENGTH),
                stage_two_skipped: fit.stage_two_skipped,
                topology,
                ensemble: None,
                dipole_au: fit.dipole_au,
            }),
        },
        Err(error) => RespResult::Unavailable { error },
    }
}
fn stage(s: resp::Stage, strength: f64) -> RespStage {
    RespStage {
        charges: s.charges,
        iterations: s.iterations,
        strength,
        width: resp::WIDTH,
        conditioning: s.conditioning,
        rms: s.rms,
        relative_rms: s.relative_rms,
        stationarity: s.stationarity,
        charge_residual: s.charge_residual,
    }
}

pub(crate) fn is_current(
    ctx: &Ctx,
    result: Option<&RespResult>,
    task: &qemicore_common::schema::job::TaskSpec,
    mol: &Molecule,
    basis: &str,
) -> bool {
    if mapped::requested(task) {
        return mapped::is_current(ctx, result, task, mol, basis);
    }
    let Some(RespResult::Computed { data }) = result else {
        return false;
    };
    let Ok((settings, topology)) =
        prepare(ctx, mol, task.resp.as_ref(), task.resp_topology.as_ref())
    else {
        return false;
    };
    let request = spec(settings);
    let skipped = request.stage_two_free.is_empty();
    let n = mol.atoms.len();
    data.method
        == if task.resp_ensemble.is_some() {
            resp::ensemble::METHOD
        } else if topology.is_some() {
            resp::TOPOLOGICAL_METHOD
        } else {
            resp::METHOD
        }
        && data.density == DENSITY
        && data.settings == request
        && data.topology == topology
        && ensemble::is_current(data, task.resp_ensemble.as_ref(), mol, basis)
        && data.stage_two_skipped == skipped
        && data.points > 0
        && n > 0
        && n <= resp::MAX_ATOMS
        && data.dipole_au.iter().all(|v| v.is_finite())
        && valid_stage(
            &data.stage_one,
            n,
            mol.charge,
            resp::STAGE_ONE_STRENGTH,
            false,
        )
        && valid_stage(
            &data.stage_two,
            n,
            mol.charge,
            resp::STAGE_TWO_STRENGTH,
            skipped,
        )
        && equalities(&data.stage_one.charges, &request.stage_one_equivalences)
        && equalities(&data.stage_two.charges, &request.stage_two_equivalences)
        && (0..n).all(|i| {
            request.stage_two_free.binary_search(&i).is_ok()
                || data.stage_one.charges[i].to_bits() == data.stage_two.charges[i].to_bits()
        })
}
fn valid_stage(s: &RespStage, n: usize, charge: i32, strength: f64, skipped: bool) -> bool {
    s.charges.len() == n
        && s.charges.iter().all(|v| v.is_finite())
        && if skipped {
            s.iterations == 0
                && s.conditioning.is_none()
                && s.stationarity.to_bits() == 0.0_f64.to_bits()
        } else {
            (2..=100).contains(&s.iterations)
                && s.conditioning.is_some_and(|v| v.is_finite() && v >= 1.0)
        }
        && s.strength.to_bits() == strength.to_bits()
        && s.width.to_bits() == resp::WIDTH.to_bits()
        && [s.rms, s.relative_rms, s.stationarity]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
        && s.stationarity <= 1e-9
        && s.charge_residual.is_finite()
        && s.charge_residual.abs() <= 1e-9 * (1.0 + f64::from(charge).abs())
        && (qemicore_tensor::reduce::sum(&s.charges) - f64::from(charge)).to_bits()
            == s.charge_residual.to_bits()
}

fn invalid(message: &str) -> qemicore_common::QError {
    qemicore_common::QError::InvalidInput {
        field: "task.resp_topology".into(),
        message: message.into(),
    }
}
fn equalities(q: &[f64], groups: &[Vec<usize>]) -> bool {
    groups.iter().all(|g| {
        g.len() >= 2
            && g.iter()
                .all(|&i| i < q.len() && g[0] < q.len() && q[i].to_bits() == q[g[0]].to_bits())
    })
}
