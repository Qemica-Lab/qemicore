//! Mode correspondence for explicit rigid or freshly differentiated relaxed paths.
//!
//! Derivatives and modes must describe the same geometry/electronic reference.
//! This supplied-data API audits local path character, not that provenance or
//! global branches, statistical counting, or physical independent-rotor validity.
use super::{
    Correspondence, Ctx, MAX_CANDIDATES, Molecule, NormalMode, Result, Settings, Topology, basis,
    classify, geometry, invalid,
};
use crate::thermo::rotor::path;
use qemicore_common::{QError, units::Angle};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Four MiB retained evidence plus the serial eight-MiB native path peak.
/// Inputs and returned evidence after the call are caller-owned.
pub const WORKSPACE_BYTES: u64 = (4 << 20) + path::WORKSPACE_BYTES;

/// The explicit source of one candidate's primary-geometry tangent.
#[derive(Debug, Clone, Copy)]
pub enum Motion {
    /// Existing zero-momentum rigid-fragment motion on this oriented bridge.
    Rigid([usize; 2]),
    /// Differentiate constrained stationarity at a resolved local minimum.
    Relaxed {
        /// Distinct bonded atoms defining the held absolute dihedral.
        torsion: [usize; 4],
        /// Explicit native path/curvature consistency gates.
        settings: path::Settings,
    },
}

impl Motion {
    /// Oriented bridge axis, in the unchanged input atom order.
    #[must_use]
    pub const fn axis(self) -> [usize; 2] {
        match self {
            Self::Rigid(axis) => axis,
            Self::Relaxed { torsion, .. } => [torsion[1], torsion[2]],
        }
    }
}

/// Common-geometry raw electronic derivatives, not fitted scan derivatives.
#[derive(Clone, Copy)]
pub struct Derivatives<'a> {
    /// Atom-ordered gradient, Hartree/Bohr.
    pub gradient: &'a [[f64; 3]],
    /// Cartesian Hessian, Hartree/Bohr squared.
    pub hessian: &'a Matrix<f64>,
}

/// Full native source evidence, including unresolved or negative relaxed paths.
#[derive(Debug, Clone)]
pub enum Source {
    /// Native rigid geometry at zero displacement.
    Rigid {
        /// Original oriented bridge axis.
        axis: [usize; 2],
        /// Zero-momentum atom-ordered tangent, Bohr/radian.
        tangent: Vec<[f64; 3]>,
        /// Electron-mass Bohr squared.
        inertia_au: f64,
    },
    /// Fresh local analysis; a nonminimum has no metric and no surrogate.
    Relaxed(Box<path::Analysis>),
}

impl Source {
    /// Original oriented bridge axis.
    #[must_use]
    pub fn axis(&self) -> [usize; 2] {
        match self {
            Self::Rigid { axis, .. } => *axis,
            Self::Relaxed(a) => [a.torsion[1], a.torsion[2]],
        }
    }

    /// Native tangent and inertia, absent for an unresolved/nonminimum path.
    #[must_use]
    pub fn metric(&self) -> Option<(&[[f64; 3]], f64)> {
        match self {
            Self::Rigid {
                tangent,
                inertia_au,
                ..
            } => Some((tangent, *inertia_au)),
            Self::Relaxed(a) => a
                .metric
                .as_ref()
                .map(|m| (m.tangent.as_slice(), m.inertia_au)),
        }
    }
}

/// Complete source evidence and, only when all metrics exist, mode comparisons.
#[derive(Debug, Clone)]
pub struct Assessment {
    /// One source per original motion; no difficult candidate is discarded.
    pub sources: Vec<Source>,
    /// Absent if any relaxed path lacks a resolved minimum metric.
    /// Valid mode ambiguities remain explicit inside a present correspondence.
    pub correspondence: Option<Correspondence>,
}

impl Assessment {
    /// Every path is resolved and every local/global mode gate passes.
    #[must_use]
    pub fn all_assigned(&self) -> bool {
        self.correspondence
            .as_ref()
            .is_some_and(Correspondence::all_assigned)
    }

    /// Adopt only a complete resolved and unambiguous correspondence.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` for unresolved paths or matching refusals.
    pub fn into_assigned(self) -> Result<Self> {
        if self.all_assigned() {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "resolved model paths and unambiguous independent mode correspondence"
                    .into(),
                achieved: format!(
                    "{} unresolved paths; {} unassigned modes",
                    self.sources.iter().filter(|s| s.metric().is_none()).count(),
                    self.correspondence
                        .as_ref()
                        .map_or(self.sources.len(), |c| {
                            c.candidates
                                .iter()
                                .filter(|candidate| candidate.mode.is_none())
                                .count()
                        }),
                ),
            })
        }
    }
}

/// Compare explicit mixed model paths with the complete supplied harmonic basis.
/// Relaxed paths use the supplied primary-frame derivatives, not an approximately
/// realigned final scan tangent. The existing mass-basis, grouping, support,
/// margin, collision and coupling rules are unchanged. Derivatives are required
/// exactly when at least one motion is relaxed; all-rigid calls pass `None`.
///
/// # Errors
/// Refuses malformed controls, topology, derivatives, modes or masses, duplicate
/// axes, invalid native path/geometry domains, resource failure and cancellation.
/// Valid negative/soft paths retain all analyses without a correspondence.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    motions: &[Motion],
    masses_u: &[f64],
    wavenumbers: &[f64],
    modes: &[NormalMode],
    derivatives: Option<Derivatives<'_>>,
    settings: Settings,
) -> Result<Assessment> {
    ctx.check_cancelled()?;
    validate_motions(molecule, topology, motions, derivatives.is_some())?;
    let workspace = ctx
        .reserve_memory(WORKSPACE_BYTES)?
        .child("model_path_correspondence");
    let _owner = Reservation::new(&workspace, super::OWNED_BYTES)?;
    let axes: Vec<_> = motions.iter().map(|m| m.axis()).collect();
    super::validate(
        molecule,
        topology,
        &axes,
        masses_u,
        wavenumbers,
        modes,
        settings,
    )?;
    let vectors = basis::build(&workspace, molecule, masses_u, modes)?;
    let mut sources = Vec::with_capacity(motions.len());
    for (i, motion) in motions.iter().enumerate() {
        let source = match *motion {
            Motion::Rigid(axis) => {
                let g = geometry::run(
                    &workspace,
                    molecule,
                    topology,
                    axis,
                    masses_u,
                    Angle::radians(0.),
                )?;
                Source::Rigid {
                    axis,
                    tangent: g.tangent,
                    inertia_au: g.inertia_au,
                }
            }
            Motion::Relaxed { torsion, settings } => {
                // Keep the same connected single-bridge domain as rigid sources.
                // The shape validator above does not audit graph partitions.
                // This serial geometry check is not the adopted path metric.
                geometry::run(
                    &workspace,
                    molecule,
                    topology,
                    [torsion[1], torsion[2]],
                    masses_u,
                    Angle::radians(0.),
                )?;
                let d = derivatives.ok_or_else(|| invalid("missing common path derivatives"))?;
                Source::Relaxed(Box::new(path::run(
                    &workspace, molecule, torsion, masses_u, d.gradient, d.hessian, settings,
                )?))
            }
        };
        sources.push(source);
        workspace.progress(Some((i + 1) as u64), None, None);
        workspace.check_cancelled()?;
    }
    let correspondence = compare(
        &workspace,
        &sources,
        masses_u,
        wavenumbers,
        &vectors,
        settings,
    )?;
    workspace.progress(None, None, Some(1.));
    workspace.check_cancelled()?;
    Ok(Assessment {
        sources,
        correspondence,
    })
}

fn validate_motions(
    molecule: &Molecule,
    topology: &Topology,
    motions: &[Motion],
    has_derivatives: bool,
) -> Result<()> {
    let relaxed = motions.iter().any(|m| matches!(m, Motion::Relaxed { .. }));
    if motions.is_empty() || motions.len() > MAX_CANDIDATES || relaxed != has_derivatives {
        return Err(invalid(
            "bounded model paths need derivatives exactly when relaxation is requested",
        ));
    }
    for motion in motions {
        if let Motion::Relaxed { torsion, settings } = motion {
            settings.validate()?;
            if !(4..=crate::internal::MAX_ATOMS).contains(&molecule.len())
                || torsion.iter().any(|&a| a >= molecule.len())
                || (0..4).any(|i| torsion[i + 1..].contains(&torsion[i]))
                || torsion.windows(2).any(|p| {
                    !topology
                        .bonds()
                        .iter()
                        .any(|b| b.atoms == [p[0], p[1]] || b.atoms == [p[1], p[0]])
                })
            {
                return Err(invalid(
                    "relaxed model paths require 4..=32 atoms and distinct bonded torsions",
                ));
            }
        }
    }
    Ok(())
}

fn compare(
    ctx: &Ctx,
    sources: &[Source],
    masses: &[f64],
    waves: &[f64],
    vectors: &[Vec<f64>],
    settings: Settings,
) -> Result<Option<Correspondence>> {
    if sources.iter().any(|s| s.metric().is_none()) {
        return Ok(None);
    }
    let groups = classify::groups(waves, settings.degeneracy_tolerance_cm1);
    let mut candidates = Vec::with_capacity(sources.len());
    let mut tangents = Vec::with_capacity(sources.len());
    for source in sources {
        ctx.check_cancelled()?;
        let (tangent, inertia) = source
            .metric()
            .ok_or_else(|| invalid("missing resolved path metric"))?;
        let tangent = basis::weighted_unit(tangent, masses)?;
        candidates.push(classify::candidate(
            source.axis(),
            inertia,
            &tangent,
            vectors,
            &groups,
            waves,
            settings,
        )?);
        tangents.push(tangent);
    }
    let couplings = classify::global(ctx, &mut candidates, &tangents, settings)?;
    Ok(Some(Correspondence {
        settings,
        groups,
        candidates,
        couplings,
    }))
}
