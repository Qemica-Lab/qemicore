//! Correlated energies on the ECP valence reference: `ECP-MP2`, `ECP-CCSD`
//! and `ECP-CCSD(T)`, on the def2-SVP/TZVP pairs (since 2026-10-27) and on
//! the LANL2DZ and LANL2DZ+6-31G pairs (since 2026-10-27).
//!
//! The reference is the route's own valence Hartree–Fock determinant
//! ([`super::general`] for def2, the paired route's enveloped model for
//! LANL2DZ, [`Reference`]): ECP-RHF on a closed shell, ECP-UHF on an open
//! one, the choice the all-electron route makes for `MP2`, `CCSD` and
//! `CCSD(T)`. The correlation methods are the all-electron ones, unchanged:
//! closed-shell and unrestricted MP2 ([`qemicore_corr::mp2::run`],
//! [`qemicore_corr::mp2::run_unrestricted`]), closed-shell CCSD and `(T)`
//! ([`qemicore_corr::cc::ccsd`], [`qemicore_corr::cc::triples`]) and UCCSD
//! and `(T)` ([`qemicore_corr::cc::unrestricted`]), the last two through the
//! all-electron route's own solvers
//! ([`crate::coupled_cluster::solve_dense`],
//! [`crate::coupled_cluster::solve_unrestricted`]). What differs is the
//! Hamiltonian they are handed ([`hamiltonian`], shared with the
//! multireference methods of [`super::multireference`]):
//!
//! - the one-electron operator is the kinetic matrix plus the reference's
//!   retained model attraction (`−Σ Z_eff/r` plus the semilocal projectors:
//!   s–f on def2, the paired route's refined channels on LANL2DZ), the
//!   operator the orbitals were converged in; coupled cluster rebuilds the
//!   determinant's energy from it and refuses a disagreement with the SCF's
//!   above 1e-6 Eh;
//! - the two-electron integrals are the dense native ones over the pair's
//!   valence basis, rebuilt after the SCF at its screening;
//! - only the explicit (valence) electrons exist, and the ion repulsion is
//!   the effective-charge one the reference already reports;
//! - the frozen core is counted in explicit orbitals. By default it is the
//!   conventional core of ORCA's Table 7.15 less the electrons each atom's
//!   ECP replaces ([`qemicore_corr::mp2::conventional_frozen_core_with_ecp`]:
//!   with def2, iodine and xenon 4, lead 4, silver 0; with LANL2DZ, sodium,
//!   chlorine and iron 0, their ECP replacing exactly the 1s2s2p core the
//!   table freezes; all-electron atoms their ordinary counts). Where that
//!   rule is undefined (the def2 ECP replaces more than the table's core:
//!   Rb, Sr, Cs, Ba, La, Hf–Hg) the job is refused unless
//!   `method.frozen_core` names `"none"` or a count. The canonical job
//!   records the count; the plan's `ecp.plan.correlation` block records the
//!   count, whether it is the conventional one, and the conventional count
//!   where defined.
//!
//! Results use the all-electron route's blocks: `energy.correlation`, the
//! `correlation` block (MP2: same- and opposite-spin parts, smallest
//! denominator) and the `coupled_cluster` block (CCSD/(T): components, T1
//! diagnostic, iterations, and for an open shell the spin diagnostics).
//! Validated against PySCF 2.13 fed this repository's basis and ECP numbers
//! (`tests/fixtures/def2-ecp-corr` for def2, `tests/fixtures/ecp-mr` for
//! LANL2DZ).
//!
//! # Numerical gradients
//!
//! `task.prop = "gradient"` (since 2026-11-07) takes the nuclear gradient of
//! the correlated total energy by central differences
//! (`qemicore_scf::grad::numerical`, `task.step`, default 1e-3 bohr): the
//! ECP reference re-converged from the core guess and re-correlated with the
//! job's own pair, level and frozen core at each of the `6N` displaced
//! geometries, as the all-electron route's numerical correlated gradient
//! does ([`crate::numerical_derivatives`]). The result carries the
//! undisplaced energy in its usual blocks, the gradient as
//! `finite-difference` with its step, and a `NUMERICAL_GRADIENT` warning.
//! Against PySCF 2.13 (`tests/fixtures/ecp-corr-gradient`): HI (MP2, CCSD,
//! CCSD(T)), AgH (MP2), the SrH doublet (UMP2) on def2-SVP and NaH (MP2,
//! CCSD) on LANL2DZ+6-31G agree within 5.8e-8 Eh/bohr — PySCF's analytic
//! MP2 and CCSD gradients, and for CCSD(T) PySCF's own central differences
//! (its analytic CCSD(T) gradient disagrees with them by 7e-5 on HI).
//! Optimizations and frequencies on the correlated surface (since
//! 2026-11-07) are [`super::numerical`]'s, which takes the gradient too.
//!
//! # What is not here
//!
//! Density-fitted (RI) correlation: no def2 auxiliary set covering Rb–Rn is
//! vendored (the cc-pVXZ-RIFIT and def2-universal-JKFIT sets stop at Kr), and
//! none is paired with LANL2DZ, so `engine.fock = "df"`,
//! `engine.auxiliary_correlation` and the Cholesky route are refused by name.
//! Also refused by name: frozen natural orbitals, ROHF-based MP2 and coupled
//! cluster, PNO/local coupled cluster, MP2-F12, EOM-CCSD and other excited
//! states, GW/BSE, factorised coupled cluster, analytic correlated
//! gradients, higher moments and hyperpolarizabilities (the dipole,
//! polarizability and vibrational intensities are [`super::numerical`]'s,
//! by finite field), stability
//! analysis and cube/Molden files of a correlated job. The electrons each
//! ECP replaces contribute no core or core–valence correlation, and the
//! method error terms are the library's heuristics, not calibrated on ECP
//! references. The multireference methods are [`super::multireference`]'s.

use super::{invalid, solve};
use crate::coupled_cluster::{self, Level as CcLevel, Outcome};
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        ecp::{EcpCorrelationPlan, EcpPlan},
        job::{FrozenCoreSpec, JobSpec},
        result::{CalcResult, CorrelationInfo},
    },
};
use qemicore_corr::{cc, mp2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Molecule, io};
use qemicore_scf::{
    model::{self as scf_model, extended, general as model},
    rhf::analytic_model::ModelRhfResult,
    rohf::Convention,
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// The correlated methods of the def2 route.
pub(crate) const METHODS: [&str; 3] = ["ECP-MP2", "ECP-CCSD", "ECP-CCSD(T)"];
/// Numerical-route identity of a correlated def2 job.
pub(crate) const CONVENTION: &str = "native-general-ecp-correlation/1";
/// Numerical-route identity of a correlated LANL2DZ job.
pub(crate) const PAIRED_CONVENTION: &str = "native-paired-ecp-correlation/1";
/// Engine label of a correlated def2 job.
pub(crate) const ENGINE: &str = "native-md/general-ecp-correlation";
/// Engine label of a correlated LANL2DZ job.
pub(crate) const PAIRED_ENGINE: &str = "native-md/paired-ecp-correlation";
/// What the frozen-core default is, in words.
pub(crate) const FROZEN_CORE_RULE: &str = "conventional: per atom, the core of ORCA's Table 7.15 (the all-electron conventional core) less the electrons the atom's ECP replaces, in explicit spatial orbitals (qemicore_corr::mp2::conventional_frozen_core_with_ecp: def2 I, Xe, Pb 4, Ag 0; LANL2DZ Na, Cl, Fe 0); refused where the ECP replaces more than that core (Rb, Sr, Cs, Ba, La, Hf-Hg with def2) unless method.frozen_core is \"none\" or a count";
/// What every correlated def2 job publishes in `unc.omitted`.
pub(crate) const OMISSION: &str = "def2 ECP correlation correlates the explicit valence electrons of the ECP-HF reference only: the electrons each def2 potential replaces contribute no core or core-valence correlation, and no core-polarization potential is included; frozen-core and basis-set (def2-SVP/TZVP, no diffuse functions) errors are not estimated; the MP2 and coupled-cluster method terms are the library's heuristics, not calibrated on ECP references.";
/// What every correlated LANL2DZ job publishes in `unc.omitted`.
pub(crate) const PAIRED_OMISSION: &str = "LANL2DZ ECP correlation correlates the explicit valence electrons of the paired ECP-HF reference only: the electrons each LANL2DZ potential replaces contribute no core or core-valence correlation (the Na, Cl and Fe potentials replace the whole [Ne] core), and no core-polarization potential is included; frozen-core and basis-set (LANL2DZ double zeta, 6-31G on H/He, no polarization or diffuse functions) errors are not estimated; the MP2 and coupled-cluster method terms are the library's heuristics, not calibrated on ECP references.";
pub(super) const RATIONALE: &str = "Pinned def2 basis with the def2 (Stuttgart-Koeln) ECP on Rb-La and Hf-Rn, all-electron H-Kr; dense valence HF reference (RHF closed shell, UHF open shell) on the general s-f projector model; conventional MP2 or CCSD/CCSD(T) over dense native ERIs with the model attraction in the one-electron operator; frozen core counted in explicit orbitals (conventional core less ECP core by default); no core correlation, density fitting or physical accuracy certificate";
pub(super) const PAIRED_RATIONALE: &str = "Pinned LANL2DZ Na/Cl/Fe pair (with all-electron 6-31G H/He for LANL2DZ+6-31G); dense valence HF reference (RHF closed shell, UHF open shell) on the paired route's refined model; conventional MP2 or CCSD/CCSD(T) over dense native ERIs with the model attraction in the one-electron operator; frozen core counted in explicit orbitals (conventional core less ECP core by default, zero for Na, Cl and Fe); no core correlation, density fitting or physical accuracy certificate";
/// Reference labels.
const RESTRICTED: &str = "ECP-RHF";
const UNRESTRICTED: &str = "ECP-UHF";

/// The refusal of density-fitted correlation on either ECP route.
pub(super) const DENSE_ONLY: &str = "density-fitted (RI) correlation on the ECP routes is refused: no def2 auxiliary set covering Rb-Rn is vendored (the cc-pVXZ-RIFIT and def2-universal-JKFIT sets stop at Kr) and none is paired with LANL2DZ, so the correlated ECP methods run on the exact dense integrals; omit engine.fock or set it to \"dense\"";

/// Correlated method names a caller may try on an ECP basis that this build
/// does not answer to, each refused by name with what to use instead.
const REFUSED: [(&str, &str); 13] = [
    (
        "ECP-RMP2",
        "name ECP-MP2: the reference follows the multiplicity (ECP-RHF on a closed shell, ECP-UHF on an open one)",
    ),
    (
        "ECP-UMP2",
        "name ECP-MP2: the reference follows the multiplicity (ECP-RHF on a closed shell, ECP-UHF on an open one)",
    ),
    (
        "ECP-ROMP2",
        "ROHF-based MP2 is not implemented on any route; ECP-MP2 runs on ECP-UHF for an open shell",
    ),
    (
        "ECP-RI-MP2",
        "density-fitted correlation needs a def2 auxiliary set covering Rb-Rn, which is not vendored (cc-pVXZ-RIFIT and def2-universal-JKFIT stop at Kr); name ECP-MP2, which runs on the exact dense integrals",
    ),
    (
        "ECP-DF-MP2",
        "density-fitted correlation needs a def2 auxiliary set covering Rb-Rn, which is not vendored (cc-pVXZ-RIFIT and def2-universal-JKFIT stop at Kr); name ECP-MP2, which runs on the exact dense integrals",
    ),
    (
        "ECP-UCCSD",
        "name ECP-CCSD: the reference follows the multiplicity",
    ),
    (
        "ECP-UCCSD(T)",
        "name ECP-CCSD(T): the reference follows the multiplicity",
    ),
    (
        "ECP-PNO-CCSD",
        "pair-natural-orbital (local) coupled cluster is not implemented on an ECP reference; name ECP-CCSD",
    ),
    (
        "ECP-PNO-CCSD(T)",
        "pair-natural-orbital (local) coupled cluster is not implemented on an ECP reference; name ECP-CCSD(T)",
    ),
    (
        "ECP-DLPNO-CCSD(T)",
        "local coupled cluster is not implemented on an ECP reference; name ECP-CCSD(T)",
    ),
    (
        "ECP-MP2-F12",
        "explicitly correlated MP2 is not implemented on an ECP reference; name ECP-MP2",
    ),
    (
        "ECP-EOM-CCSD",
        "excited states of an ECP reference are not implemented",
    ),
    (
        "ECP-SCI",
        "selected CI is not wired on the ECP routes; name ECP-CASCI or ECP-CASSCF in a task.active_space",
    ),
];

/// Which correlated method a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Mp2,
    Cluster(CcLevel),
}

fn level(spec: &JobSpec) -> Option<Level> {
    let is = |name: &str| spec.method.method.eq_ignore_ascii_case(name);
    if is(METHODS[0]) {
        Some(Level::Mp2)
    } else if is(METHODS[1]) {
        Some(Level::Cluster(CcLevel::Ccsd))
    } else if is(METHODS[2]) {
        Some(Level::Cluster(CcLevel::CcsdT))
    } else {
        None
    }
}

/// Whether a job names one of [`METHODS`].
pub(crate) fn requested(spec: &JobSpec) -> bool {
    level(spec).is_some()
}

/// Whether a job names a correlated method on an ECP basis this build
/// refuses by name ([`refuse_name`]).
pub(crate) fn refused(spec: &JobSpec) -> bool {
    REFUSED
        .iter()
        .any(|(name, _)| spec.method.method.eq_ignore_ascii_case(name))
}

/// The named refusal of a [`refused`] method.
pub(super) fn refuse_name(spec: &JobSpec) -> Result<()> {
    if let Some((name, hint)) = REFUSED
        .iter()
        .find(|(name, _)| spec.method.method.eq_ignore_ascii_case(name))
    {
        return Err(QError::Unsupported {
            what: format!("method {name} on an ECP basis"),
            hint: Some(format!(
                "{hint}. The def2 and LANL2DZ pairs answer ECP-MP2, ECP-CCSD, ECP-CCSD(T), ECP-CASCI, ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2 energies"
            )),
        });
    }
    Ok(())
}

/// The canonical spelling of a correlated method.
pub(super) fn canonical_name(spec: &JobSpec) -> Option<&'static str> {
    METHODS
        .iter()
        .find(|m| spec.method.method.eq_ignore_ascii_case(m))
        .copied()
}

/// Refuse, by name, every part of a correlated request this route does not
/// do: called from [`super::general::validate`] before anything is built.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    // The properties, the step and the derivative controls, in the numerical
    // route's words.
    super::numerical::validate(spec)?;
    let e = &spec.engine;
    if e.fock
        .as_deref()
        .is_some_and(|f| !f.eq_ignore_ascii_case("dense"))
        || e.auxiliary_correlation.is_some()
        || e.auxiliary.is_some()
    {
        return Err(invalid("engine.fock", DENSE_ONLY));
    }
    if e.cholesky_threshold.is_some() {
        return Err(invalid(
            "engine.cholesky_threshold",
            "factorised (Cholesky) coupled cluster is not wired on the ECP routes; ECP-CCSD and ECP-CCSD(T) run on the exact dense integrals",
        ));
    }
    if e.stability.is_some() {
        return Err(invalid(
            "engine.stability",
            "the stability analysis is offered on the ECP-RHF/UHF/ROHF single points, not on a correlated job; run it on the reference method",
        ));
    }
    if e.rohf_convention.is_some() {
        return Err(invalid(
            "engine.rohf_convention",
            "ROHF-based MP2 and coupled cluster are not implemented; ECP-MP2/CCSD/CCSD(T) run on ECP-UHF for an open shell",
        ));
    }
    if spec.task.molden || !spec.task.cubes.is_empty() {
        return Err(invalid(
            "task.cubes",
            "cube and Molden files of a correlated ECP job are not written (they would be the reference's, not the correlated density's); request them on ECP-RHF/UHF",
        ));
    }
    if spec.method.fno_threshold.is_some() {
        return Err(invalid(
            "method.fno_threshold",
            "frozen natural orbitals are not wired on the ECP routes; drop method.fno_threshold",
        ));
    }
    if spec.method.pno.is_some() || spec.method.multireference.is_some() {
        return Err(invalid(
            "method",
            "PNO and multireference controls do not apply to ECP-MP2/CCSD/CCSD(T); the multireference methods are ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2",
        ));
    }
    Ok(())
}

fn molecule(spec: &JobSpec) -> Result<Molecule> {
    let format = match spec.mol.format.as_deref() {
        Some(f) => io::Format::from_name(f)?,
        None => io::Format::classify(&spec.mol.geom)?,
    };
    io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
}

/// The explicit electrons each atom's ECP replaces, in atom order.
fn ecp_cores(pair: &PairedBasis) -> Vec<u32> {
    pair.molecule()
        .atoms
        .iter()
        .zip(pair.potentials())
        .map(|(atom, potential)| atom.z.saturating_sub(potential.local().effective_charge()))
        .collect()
}

/// The conventional frozen core of the pair's molecule, in explicit
/// orbitals: per atom, [`mp2::conventional_frozen_core_with_ecp`], summed.
pub(super) fn conventional(pair: &PairedBasis) -> Result<usize> {
    let mut count = 0;
    for (atom, core) in pair.molecule().atoms.iter().zip(ecp_cores(pair)) {
        count += mp2::conventional_frozen_core_with_ecp(atom.z, core)?;
    }
    Ok(count)
}

/// The frozen-core count a correlated job runs with, written back as a
/// count: `None` and `"conventional"` resolve to [`conventional`], `"none"`
/// to zero, and a count is kept. Two spellings of one count are one job.
pub(super) fn canonical_frozen_core(spec: &JobSpec) -> Result<Option<FrozenCoreSpec>> {
    if !requested(spec) {
        return Ok(None);
    }
    let count = match spec.method.frozen_core.as_ref() {
        Some(FrozenCoreSpec::Count(n)) => *n,
        Some(FrozenCoreSpec::Named(name)) if name.eq_ignore_ascii_case("none") => 0,
        None => conventional_count(spec)?,
        Some(FrozenCoreSpec::Named(name)) if name.eq_ignore_ascii_case("conventional") => {
            conventional_count(spec)?
        }
        Some(FrozenCoreSpec::Named(name)) => {
            return Err(invalid(
                "method.frozen_core",
                &format!("expected \"none\", \"conventional\" or a count; got {name:?}"),
            ));
        }
    };
    Ok(Some(FrozenCoreSpec::Count(count)))
}

/// The conventional count of a job's molecule, refused by field where the
/// rule is undefined; shared with [`super::multireference`].
pub(super) fn conventional_count(spec: &JobSpec) -> Result<u32> {
    let mol = molecule(spec)?;
    let pair = ecp_library::build(&Ctx::new(), &spec.method.basis, &mol)?;
    let count = conventional(&pair).map_err(|error| {
        invalid(
            "method.frozen_core",
            &format!(
                "the default frozen core of a correlated ECP job is the conventional core less the ECP core, which is undefined here ({error}); give method.frozen_core as \"none\" or an explicit count of the lowest valence orbitals"
            ),
        )
    })?;
    u32::try_from(count).map_err(|_| invalid("method.frozen_core", "frozen-core count overflow"))
}

/// The canonical count of a correlated job.
fn frozen_core(spec: &JobSpec) -> Result<usize> {
    match spec.method.frozen_core {
        Some(FrozenCoreSpec::Count(n)) => Ok(n as usize),
        _ => Err(invalid(
            "method.frozen_core",
            "a correlated job reached its plan without a resolved frozen-core count",
        )),
    }
}

/// The method label that runs on the pair's occupation.
fn label(level: Level, closed_shell: bool) -> &'static str {
    match (level, closed_shell) {
        (Level::Mp2, true) => "RMP2",
        (Level::Mp2, false) => "UMP2",
        (Level::Cluster(CcLevel::CcsdT), true) => "RCCSD(T)",
        (Level::Cluster(CcLevel::CcsdT), false) => "UCCSD(T)",
        (Level::Cluster(_), true) => "RCCSD",
        (Level::Cluster(_), false) => "UCCSD",
    }
}

/// The plan's correlation block, with the size refusals of the methods:
/// `None` for an HF/KS job.
pub(super) fn plan(spec: &JobSpec, pair: &PairedBasis) -> Result<Option<EcpCorrelationPlan>> {
    let Some(level) = level(spec) else {
        return Ok(None);
    };
    let frozen = frozen_core(spec)?;
    let occupation = pair.occupation();
    let beta = occupation.alpha.min(occupation.beta);
    if frozen > beta {
        return Err(invalid(
            "method.frozen_core",
            &format!(
                "{frozen} frozen orbitals exceed the {beta} doubly or beta occupied valence orbitals; one count applies to both spins"
            ),
        ));
    }
    if let Level::Cluster(cc_level) = level {
        coupled_cluster::admit_size(
            cc_level,
            None,
            None,
            pair.basis().n_functions(),
            [occupation.alpha, occupation.beta],
            frozen,
            None,
        )?;
    }
    let conventional = conventional(pair).ok();
    let closed = occupation.is_closed_shell();
    Ok(Some(EcpCorrelationPlan {
        method: label(level, closed).into(),
        reference: if closed { RESTRICTED } else { UNRESTRICTED }.into(),
        frozen_core: frozen,
        frozen_core_rule: if conventional == Some(frozen) {
            "conventional"
        } else {
            "explicit"
        }
        .into(),
        conventional_frozen_core: conventional,
    }))
}

fn overflow() -> QError {
    invalid("resource", "correlation workspace overflow")
}

/// The correlation stage's allowance beyond the reference, priced into the
/// plan: the kinetic, overlap and core matrices, the rebuilt dense integrals
/// (each admitted by the stage as it is built), the integral
/// transformation's intermediates (two `nbf⁴` arrays, an upper bound) and the
/// method's own reservation. Zero for an HF/KS job.
pub(super) fn workspace_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let Some(level) = level(spec) else {
        return Ok(0);
    };
    let basis = pair.basis();
    let n = basis.n_functions();
    let frozen = frozen_core(spec)?;
    let occupation = pair.occupation();
    let n4 = (n as u128).pow(4) * 8;
    let matrices = (n as u128).pow(2) * 8 * 4;
    let method = match level {
        Level::Mp2 => {
            let v = n.saturating_sub(occupation.beta) as u128;
            let o = occupation.alpha.saturating_sub(frozen) as u128;
            u128::from(3_u8) * o * o * v * v * 8
        }
        Level::Cluster(cc_level) => u128::from(coupled_cluster::workspace_bytes(
            cc_level,
            None,
            None,
            n,
            [occupation.alpha, occupation.beta],
            frozen,
            None,
        )?),
    };
    let total = (1 << 20)
        + matrices
        + 2 * n4
        + method
        + u128::from(MdEngine::eri_dense_workspace_bytes(ctx, basis)?)
        + 2 * u128::from(MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?);
    u64::try_from(total)
        .ok()
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(overflow)
}

/// The operators of the correlation stage: the one-electron operator the
/// reference was converged in (kinetic plus the retained model attraction),
/// the overlap and the dense integrals, admitted while they live.
pub(super) struct Hamiltonian<'ctx> {
    pub(super) core: Matrix<f64>,
    pub(super) overlap: Matrix<f64>,
    pub(super) eri: Vec<f64>,
    _integrals: Reservation<'ctx>,
}

fn one_electron(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &qemicore_basis::BasisSet,
    operator: OneElectronOperator,
) -> Result<Matrix<f64>> {
    let quoted = MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?;
    let _memory = Reservation::new(ctx, quoted)?;
    let scratch = ctx.child("one-electron").with_memory_limit(quoted);
    MdEngine.one_electron(&scratch, mol, basis, operator, Derivative::Value)
}

/// The [`Hamiltonian`] of a converged reference whose retained model
/// attraction is `attraction`, over the pair's valence basis.
pub(super) fn hamiltonian<'ctx>(
    ctx: &'ctx Ctx,
    pair: &PairedBasis,
    attraction: &Matrix<f64>,
) -> Result<Hamiltonian<'ctx>> {
    let (mol, basis) = (pair.molecule(), pair.basis());
    let n = basis.n_functions();
    if attraction.rows() != n || attraction.cols() != n {
        return Err(QError::Internal {
            location: "ecp::correlation".into(),
            message: "the retained model attraction is not in the pair's valence basis".into(),
        });
    }
    let core = one_electron(ctx, mol, basis, OneElectronOperator::Kinetic)?.axpy(1., attraction)?;
    let overlap = one_electron(ctx, mol, basis, OneElectronOperator::Overlap)?;
    let quoted = MdEngine::eri_dense_workspace_bytes(ctx, basis)?;
    let integrals = Reservation::new(ctx, quoted)?;
    let scratch = ctx.child("integrals").with_memory_limit(quoted);
    let eri = MdEngine.eri_dense(&scratch, basis, Screening::default(), Derivative::Value)?;
    ctx.check_cancelled()?;
    Ok(Hamiltonian {
        core,
        overlap,
        eri,
        _integrals: integrals,
    })
}

/// The reference solver of the route a correlated job runs on: the def2
/// pairs' general evaluator or the LANL2DZ pairs' enveloped one. Both return
/// the same model references, carrying the attraction the orbitals were
/// converged in.
#[derive(Debug, Clone, Copy)]
pub(super) enum Reference {
    /// def2-SVP/TZVP: [`model`] (s–f projectors, no envelope).
    General(model::Settings),
    /// LANL2DZ and LANL2DZ+6-31G: [`extended`] (the paired route's refined
    /// projectors).
    Paired(extended::Settings),
}

impl Reference {
    /// The closed-shell valence reference in the uniform field `field`
    /// (atomic units, potential from the coordinate origin, the effective
    /// ions in it): the attraction it carries holds the field, so the
    /// correlated stage built from it does too.
    pub(super) fn rhf_in(
        self,
        ctx: &Ctx,
        pair: &PairedBasis,
        field: [f64; 3],
    ) -> Result<ModelRhfResult> {
        let sites = super::sites(pair);
        let (mol, basis) = (pair.molecule(), pair.basis());
        match self {
            Self::General(settings) => {
                model::run_rhf_in_field(ctx, mol, basis, &sites, settings, field)
            }
            Self::Paired(settings) => {
                Ok(extended::run_rhf_in_field(ctx, mol, basis, &sites, settings, field)?.result)
            }
        }
    }

    /// The unrestricted valence reference in a uniform field, as
    /// [`Self::rhf_in`].
    pub(super) fn uhf_in<'ctx>(
        self,
        ctx: &'ctx Ctx,
        pair: &PairedBasis,
        field: [f64; 3],
    ) -> Result<scf_model::Uhf<'ctx>> {
        let sites = super::sites(pair);
        let (mol, basis) = (pair.molecule(), pair.basis());
        match self {
            Self::General(settings) => {
                model::run_uhf_in_field(ctx, mol, basis, &sites, settings, field)
            }
            Self::Paired(settings) => {
                Ok(extended::run_uhf_in_field(ctx, mol, basis, &sites, settings, field)?.result)
            }
        }
    }

    /// The restricted open-shell valence reference in a uniform field, as
    /// [`Self::rhf_in`].
    pub(super) fn rohf_in<'ctx>(
        self,
        ctx: &'ctx Ctx,
        pair: &PairedBasis,
        convention: Convention,
        field: [f64; 3],
    ) -> Result<scf_model::Rohf<'ctx>> {
        let sites = super::sites(pair);
        let (mol, basis) = (pair.molecule(), pair.basis());
        match self {
            Self::General(settings) => {
                model::run_rohf_in_field(ctx, mol, basis, &sites, settings, convention, field)
            }
            Self::Paired(settings) => Ok(extended::run_rohf_in_field(
                ctx, mol, basis, &sites, settings, convention, field,
            )?
            .result),
        }
    }

    /// What every job on this route publishes in `unc.omitted`.
    fn omission(self) -> &'static str {
        match self {
            Self::General(_) => OMISSION,
            Self::Paired(_) => PAIRED_OMISSION,
        }
    }
}

/// What the correlation stage produced, in the shapes the result reads.
enum Correlated {
    Mp2(Box<mp2::Mp2Result>),
    Cluster(Box<Outcome>),
}

impl Correlated {
    fn energy(&self) -> f64 {
        match self {
            Self::Mp2(m) => m.correlation,
            Self::Cluster(c) => c.correlation,
        }
    }
}

fn mp2_settings(frozen: usize) -> mp2::Mp2Settings {
    mp2::Mp2Settings {
        frozen_core: (frozen > 0).then_some(frozen),
        fno_threshold: None,
    }
}

/// Converge the valence reference, record it as the HF job would, then
/// correlate it and publish the correlated energy in the all-electron
/// route's blocks. Returns nothing to export.
pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: Reference,
    result: &mut CalcResult,
) -> Result<()> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "ecp::correlation".into(),
        message: "a job without a correlated method was routed here".into(),
    })?;
    let frozen = plan
        .correlation
        .as_ref()
        .map(|c| c.frozen_core)
        .ok_or_else(|| QError::Internal {
            location: "ecp::correlation".into(),
            message: "a correlated job's plan carries no correlation block".into(),
        })?;
    let mut warnings = Vec::new();
    let (_, correlated) = correlate(
        ctx,
        pair,
        reference,
        level,
        frozen,
        [0.0; 3],
        Some((plan, &mut *result)),
        &mut warnings,
    )?;
    publish(result, correlated, warnings, reference.omission());
    ctx.check_cancelled()
}

/// The correlated total energy of a job at `pair`'s geometry, the reference
/// re-converged and re-correlated there and nothing recorded: what a
/// numerical derivative ([`super::numerical`]) differences. The sum is
/// formed as [`publish`] forms the reported total, so the two agree to the
/// bit at the same geometry.
pub(super) fn energy_at(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: Reference,
) -> Result<f64> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "ecp::correlation".into(),
        message: "a job without a correlated method was routed here".into(),
    })?;
    let frozen = plan
        .correlation
        .as_ref()
        .map(|c| c.frozen_core)
        .ok_or_else(|| QError::Internal {
            location: "ecp::correlation".into(),
            message: "a correlated job's plan carries no correlation block".into(),
        })?;
    let (total, correlated) = correlate(
        ctx,
        pair,
        reference,
        level,
        frozen,
        [0.0; 3],
        None,
        &mut Vec::new(),
    )?;
    Ok(total + correlated.energy())
}

/// The correlated total energy at `pair`'s geometry in the uniform field
/// `field`, nothing recorded: what a finite-field property
/// ([`super::numerical`]) differences.
pub(super) fn energy_in_field(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: Reference,
    field: [f64; 3],
) -> Result<f64> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "ecp::correlation".into(),
        message: "a job without a correlated method was routed here".into(),
    })?;
    let frozen = plan
        .correlation
        .as_ref()
        .map(|c| c.frozen_core)
        .ok_or_else(|| QError::Internal {
            location: "ecp::correlation".into(),
            message: "a correlated job's plan carries no correlation block".into(),
        })?;
    let (total, correlated) = correlate(
        ctx,
        pair,
        reference,
        level,
        frozen,
        field,
        None,
        &mut Vec::new(),
    )?;
    Ok(total + correlated.energy())
}

/// Converge the valence reference at the pair's geometry and correlate it:
/// the reference's total energy and the correlated result. `record`, when
/// given, records the reference as the HF job would; a displaced geometry
/// of a numerical gradient records nothing.
#[allow(clippy::too_many_arguments)] // The job's level, core and field, unpacked.
fn correlate(
    ctx: &Ctx,
    pair: &PairedBasis,
    reference: Reference,
    level: Level,
    frozen: usize,
    field: [f64; 3],
    mut record: Option<(&EcpPlan, &mut CalcResult)>,
    warnings: &mut Vec<Warning>,
) -> Result<(f64, Correlated)> {
    let (total, correlated) = if pair.occupation().is_closed_shell() {
        let state = reference.rhf_in(ctx, pair, field)?;
        if let Some((plan, result)) = record.as_mut() {
            solve::record_rhf(plan, result, &state)?;
        }
        let total = state.scf.energy_total;
        let operators = hamiltonian(ctx, pair, &state.model.hamiltonian.attraction)?;
        let scf = &state.scf;
        let correlated = match level {
            Level::Mp2 => Correlated::Mp2(Box::new(mp2::run(
                ctx,
                &operators.eri,
                &scf.coefficients,
                &scf.orbital_energies,
                scf.n_occupied,
                mp2_settings(frozen),
            )?)),
            Level::Cluster(cc_level) => {
                let determinant = cc::Reference {
                    core_hamiltonian: &operators.core,
                    overlap: &operators.overlap,
                    eri: &operators.eri,
                    coefficients: &scf.coefficients,
                    alpha: scf.n_occupied,
                    beta: scf.n_occupied,
                };
                Correlated::Cluster(Box::new(coupled_cluster::solve_dense(
                    ctx,
                    &determinant,
                    scf.energy_electronic,
                    cc_level,
                    frozen,
                    warnings,
                    |_, _| Ok(()),
                )?))
            }
        };
        (total, correlated)
    } else {
        let state = reference.uhf_in(ctx, pair, field)?;
        if let Some((plan, result)) = record.as_mut() {
            solve::record_uhf(plan, result, &state)?;
        }
        let total = state.energy_total();
        let operators = hamiltonian(ctx, pair, &state.model().hamiltonian.attraction)?;
        let (alpha, beta) = (state.alpha(), state.beta());
        let correlated = match level {
            Level::Mp2 => Correlated::Mp2(Box::new(mp2::run_unrestricted(
                ctx,
                &operators.eri,
                mp2::Reference {
                    coefficients: &alpha.coefficients,
                    orbital_energies: &alpha.orbital_energies,
                    occupied: alpha.n_occupied,
                },
                mp2::Reference {
                    coefficients: &beta.coefficients,
                    orbital_energies: &beta.orbital_energies,
                    occupied: beta.n_occupied,
                },
                mp2_settings(frozen),
            )?)),
            Level::Cluster(cc_level) => {
                let determinant = cc::unrestricted::Reference {
                    core_hamiltonian: &operators.core,
                    overlap: &operators.overlap,
                    eri: &operators.eri,
                    alpha: cc::unrestricted::SpinOrbitals {
                        coefficients: &alpha.coefficients,
                        occupied: alpha.n_occupied,
                    },
                    beta: cc::unrestricted::SpinOrbitals {
                        coefficients: &beta.coefficients,
                        occupied: beta.n_occupied,
                    },
                };
                Correlated::Cluster(Box::new(coupled_cluster::solve_unrestricted(
                    ctx,
                    &determinant,
                    state.energy_electronic(),
                    cc_level,
                    frozen,
                    warnings,
                )?))
            }
        };
        (total, correlated)
    };
    Ok((total, correlated))
}

/// Write the correlated energy into the all-electron route's blocks: the
/// total, `energy.correlation`, the method's block and its error terms.
fn publish(
    result: &mut CalcResult,
    correlated: Correlated,
    warnings: Vec<Warning>,
    omission: &str,
) {
    let correlation = correlated.energy();
    result.energy.total = result.energy.scf + correlation;
    result.energy.correlation = Some(correlation);
    result.warnings.extend(warnings);
    match correlated {
        Correlated::Mp2(out) => {
            if out.small_gap().is_some() {
                result.warnings.push(Warning {
                    code: "MP2_SMALL_GAP".into(),
                    severity: Severity::Warning,
                    stage: "corr".into(),
                    message: format!(
                        "the smallest orbital-energy denominator is {:.4e} Ha; second-order perturbation theory assumes this gap is large, and overshoots when it is not",
                        out.smallest_denominator
                    ),
                });
            }
            for term in out.budget.terms.iter().cloned() {
                result.unc.push(term);
            }
            result.correlation = Some(CorrelationInfo {
                frozen_core: out.frozen_core,
                same_spin: out.same_spin,
                opposite_spin: out.opposite_spin,
                smallest_denominator: out.smallest_denominator,
                no_pairs: !out.has_pairs,
                fno: None,
                f12: None,
                variant: None,
                double_hybrid: None,
            });
        }
        Correlated::Cluster(out) => {
            for term in out.budget.terms.iter().cloned() {
                result.unc.push(term);
            }
            result.coupled_cluster = Some(out.info);
        }
    }
    result.unc.omitted.push(omission.into());
}

/// What `capabilities` publishes for the routes' correlated energies.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": METHODS,
        "pairs": ["def2-SVP", "def2-TZVP", "LANL2DZ", "LANL2DZ+6-31G"],
        "references": {"closed_shell": "ECP-RHF", "open_shell": "ECP-UHF"},
        "runs": {"ECP-MP2": ["RMP2", "UMP2"], "ECP-CCSD": ["RCCSD", "UCCSD"], "ECP-CCSD(T)": ["RCCSD(T)", "UCCSD(T)"]},
        "properties": ["energy", "gradient", "optimize", "frequencies", "dipole", "polarizability"],
        "derived_properties": "optimize and frequencies run on the numerical gradient below, and dipole and polarizability are finite-field derivatives of the correlated energy; see ecp.def2.numerical_derivatives",
        "gradient": {
            "method": "central differences of the correlated total energy (qemicore_scf::grad::numerical), the ECP reference re-converged and re-correlated at each of 6N displaced geometries",
            "step": "task.step, default 1e-3 bohr; inside the job's identity",
            "reported": "gradient.method = finite-difference, gradient.step; warning NUMERICAL_GRADIENT (Info)",
            "validation": "tests/fixtures/ecp-corr-gradient: PySCF 2.13 analytic MP2/UMP2/CCSD gradients and central differences of its CCSD(T) energy (HI, AgH, SrH def2-SVP; NaH LANL2DZ+6-31G), within 5.8e-8 Eh/bohr"
        },
        "conventions": {"def2": CONVENTION, "lanl2dz": PAIRED_CONVENTION},
        "engines": {"def2": ENGINE, "lanl2dz": PAIRED_ENGINE},
        "convention": CONVENTION,
        "engine": ENGINE,
        "integrals": "exact dense native ERIs over the pair's valence basis; the one-electron operator is the kinetic matrix plus the reference's model attraction (local plus s-f projectors on def2, the paired route's refined channels on LANL2DZ); effective-ion repulsion",
        "frozen_core": {
            "control": "method.frozen_core: \"conventional\" (default), \"none\" or a count of the lowest valence spatial orbitals (both spins alike)",
            "default": FROZEN_CORE_RULE,
            "recorded": "the canonical job carries the count; ecp.plan.correlation carries the count, its rule (conventional or explicit) and the conventional count where defined"
        },
        "results": ["energy.correlation", "correlation (MP2)", "coupled_cluster (CCSD, CCSD(T))", "ecp.plan.correlation"],
        "density_fitting": false,
        "density_fitting_refusal": "no def2 auxiliary set covering Rb-Rn is vendored (cc-pVXZ-RIFIT and def2-universal-JKFIT stop at Kr) and none is paired with LANL2DZ",
        "refused_names": REFUSED.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        "multireference": "ECP-CASCI, ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2 (ecp.def2.multireference)",
        "unsupported": ["density fitting and Cholesky factorisation", "frozen natural orbitals", "ROHF-based MP2 and coupled cluster", "PNO/local coupled cluster", "MP2-F12", "EOM-CCSD and excited states", "GW/BSE", "selected CI (ECP-SCI)", "analytic correlated gradients, Hessians and response properties", "saddle searches and reaction paths", "multipole moments other than the finite-field dipole", "stability analysis and cube/Molden files of a correlated job"],
        "uncertainty_omission": OMISSION,
        "paired_uncertainty_omission": PAIRED_OMISSION,
        "validation": "tests/fixtures/def2-ecp-corr: PySCF 2.13 MP2/UMP2/CCSD/CCSD(T) on qemicore's def2 basis/ECP numbers with the same frozen core; tests/fixtures/ecp-mr: the same on the LANL2DZ pairs (NaCl, Cl2, HCl, NaH, Fe3+)",
        "physical_accuracy_certified": false
    })
}
